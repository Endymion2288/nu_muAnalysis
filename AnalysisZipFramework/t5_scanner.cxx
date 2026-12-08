#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"
#include "ScannerIoUtils.h"
#include "AuxReducedChargeLoader.h"
#include "GRLUtils.h"
#include "ConfigUtils.h"
#include "MessageService.hpp"

#include <ROOT/RDataFrame.hxx>
#include <ROOT/RVec.hxx>
#include <TChain.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TH3D.h>
#include <TLeaf.h>
#include <TROOT.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <glob.h>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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
using RawInputArray = std::array<TimingCalib::RawChannelInput, kNumChannels>;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();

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
            std::abs(evt.channels[evt.anchorChannel].t1Ns) > TimingCalib::kQuarterClockPeriodNs) {
            unwrapAnom = true;
        }
        for (int c = 2; c < kNumChannels; ++c) {
            if (evt.channels[c].unwrapFailed) unwrapAnom = true;
            if (down.valid && evt.channels[c].valid &&
                std::abs(evt.channels[c].tCalNs - down.t0Ns) > TimingCalib::kQuarterClockPeriodNs) {
                unwrapAnom = true;
            }
        }
        d.unwrap_anomaly = unwrapAnom ? 1 : 0;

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
constexpr double kDistLosMm = 480000.0;
constexpr double kLosYShiftMm = 12.3;
constexpr double kConeRadiusMm = 75.0;
constexpr double kChargeRef01LG = 0.07129999995231628;
constexpr double kChargeRef03LG = 0.07569999992847443;
constexpr double kScale03Over01 = kChargeRef03LG / kChargeRef01LG;
constexpr uint64_t kWaveInvalidMask = (8ULL | 128ULL | 256ULL);
constexpr uint64_t kCaloFitInvalidMask = (kWaveInvalidMask | 16ULL | 32ULL | 4ULL);

// Disjoint 4-station masks for zero-covariance split ABCD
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

enum T5Region : uint8_t {
    REG_KIN_SR = 1,
    REG_CR_GEOM_OUTER = 2,
    REG_CR_GEOM_HITHETA = 3,
    REG_CR_EDGE_VN = 4,
    REG_NONCOLL_B1 = 5,
    REG_NONCOLL_UNPAIRED = 6,
    REG_NONCOLL_EMPTY = 7,
    REG_RELAXED_SR_ONLY = 9,
};

constexpr uint16_t kFlagHasRedQ = 1u << 0;
constexpr uint16_t kFlagPassPhysTrig = 1u << 1;
constexpr uint16_t kFlagDownOk = 1u << 2;
constexpr uint16_t kFlagDownAValid = 1u << 3;
constexpr uint16_t kFlagDownBValid = 1u << 4;
constexpr uint16_t kFlagDownAGE2 = 1u << 5;
constexpr uint16_t kFlagDownBGE2 = 1u << 6;
constexpr uint16_t kFlagVn0Valid = 1u << 7;
constexpr uint16_t kFlagVn1Valid = 1u << 8;
constexpr uint16_t kFlagZoneARed = 1u << 9;
constexpr uint16_t kFlagZoneARaw = 1u << 10;
constexpr uint16_t kFlagZoneAEra = 1u << 11;
constexpr uint16_t kFlagVn0ActiveEra = 1u << 12;
constexpr uint16_t kFlagVn1ActiveEra = 1u << 13;
constexpr uint16_t kFlagPassLeadTrk = 1u << 14;
constexpr uint16_t kFlagPassNominalSR = 1u << 15;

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

double deterministicStdNormal(int32_t run, int64_t eventID, uint64_t salt) {
    const double u1 = std::max(1e-12, 1.0 - deterministicUniform01(run, eventID, salt));
    const double u2 = deterministicUniform01(run, eventID, salt ^ 0x517cc1b727220a95ULL);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

double defaultMcCrossingAngleUrad(int run) {
    // 2022-2023 MC runs: -160 urad; 2024 MC runs: +150/+160 urad
    if ((run >= 200080 && run <= 200090) || (run >= 200104 && run <= 200115)) {
        return -160.0;
    }
    return 150.0;
}

int rapidityBin5(double y) {
    if (!std::isfinite(y) || y < 8.5) return -1;
    if (y < 9.0) return 0;
    if (y < 9.25) return 1;
    if (y < 9.5) return 2;
    if (y < 10.0) return 3;
    return 4;
}

int invEnergyBin6(double qOverE) {
    // q_lep / E_GeV in GeV^-1: [-1/100, -1/300, -1/600, -1/1000, +1/1000, +1/300, +1/100]
    if (!std::isfinite(qOverE)) return -1;
    constexpr double b0 = -1.0 / 100.0;
    constexpr double b1 = -1.0 / 300.0;
    constexpr double b2 = -1.0 / 600.0;
    constexpr double b3 = -1.0 / 1000.0;
    constexpr double b4 = +1.0 / 1000.0;
    constexpr double b5 = +1.0 / 300.0;
    constexpr double b6 = +1.0 / 100.0;
    if (qOverE < b0 || qOverE > b6) return -1;
    if (qOverE < b1) return 0;
    if (qOverE < b2) return 1;
    if (qOverE < b3) return 2;
    if (qOverE < b4) return 3;
    if (qOverE < b5) return 4;
    return 5;
}

int computeBin30(double y, double qOverE) {
    const int iy = rapidityBin5(y);
    const int ie = invEnergyBin6(qOverE);
    if (iy < 0 || ie < 0) return -1;
    return iy * 6 + ie;
}

double computeRapidityLOS(double xMm, double yMm, double caUrad, double losOffsetSignMm) {
    if (!std::isfinite(xMm) || !std::isfinite(yMm)) return kNaN;
    const double yLos = kDistLosMm * std::tan(caUrad * 1e-6) + losOffsetSignMm;
    const double rRel = std::hypot(xMm, yMm - yLos);
    if (rRel <= 0.0) return 20.0;
    const double theta = std::atan2(rRel, kDistLosMm);
    return -std::log(std::tan(0.5 * theta));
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

std::vector<std::string> expandLocalGlob(const std::string& pattern) {
    glob_t gbuf{};
    std::vector<std::string> out;
    if (::glob(pattern.c_str(), GLOB_TILDE, nullptr, &gbuf) == 0) {
        out.reserve(gbuf.gl_pathc);
        for (size_t i = 0; i < gbuf.gl_pathc; ++i) {
            out.emplace_back(gbuf.gl_pathv[i]);
        }
    }
    ::globfree(&gbuf);
    std::sort(out.begin(), out.end());
    return out;
}

struct T5PreStats {
    uint64_t nTotal{0};
    uint64_t nGrlFail{0};
    uint64_t nNoOffsets{0};
    uint64_t nColliding{0};
    uint64_t nBeam1{0};
    uint64_t nUnpaired{0};
    uint64_t nEmpty{0};
    uint64_t nAccDenomBeam1{0};
    uint64_t nAccDenomUnpaired{0};
    uint64_t nAccDenomEmpty{0};
    uint64_t nFidBox{0};
    uint64_t nFidLead{0};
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
    bool hasCrossingAngle{false};
    bool hasMlFull{false};
    double calo01LgScale{1.0};
    std::string eventIDType{"Int_t"};
    std::string bcidType{""};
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
               (hasTruth ? "1" : "0") +
               (hasCrossingAngle ? "1" : "0") +
               (hasMlFull ? "1" : "0") + "|" +
               eventIDType + "|" + bcidType + "|" + eventTimeType + "|" + nLayersType + "|" +
               (calo01LgScale > 1.01 ? "C03" : "C01");
    }
};

bool probeFileSchema(const std::string& fpath, bool isGenie, SchemaSignature& sigOut, int* firstRunOut = nullptr) {
    const std::string openPath = ScannerIo::normalizeEosToXrootd(fpath);
    std::unique_ptr<TFile> tf(TFile::Open(openPath.c_str(), "READ"));
    if (!tf || tf->IsZombie()) {
        throw std::runtime_error("Cannot open ROOT file: " + fpath);
    }
    auto* tree = tf->Get<TTree>("nt");
    if (!tree) {
        throw std::runtime_error("Missing 'nt' tree in file: " + fpath);
    }
    const Long64_t nEnt = tree->GetEntries();
    if (nEnt <= 0) {
        return false;
    }
    const auto probe = ScannerIo::probeSchemaFast(tree, {"eventID", "BCID", "eventTime", "Track_nLayers"});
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
    sig.hasCrossingAngle = probe.has("crossingAngle");
    sig.hasMlFull = isGenie &&
        probe.has("Track_PropagationError") &&
        probe.has("Track_module_eta0") &&
        probe.has("SpacePoint_x") &&
        probe.has("Calo0_E_EM");

    sig.eventIDType = probe.has("eventID") ? probe.typeOf("eventID", "Int_t") : "Int_t";
    sig.bcidType = probe.has("BCID") ? probe.typeOf("BCID", "") : "";
    sig.eventTimeType = probe.has("eventTime") ? probe.typeOf("eventTime", "UInt_t") : "UInt_t";
    sig.nLayersType = probe.typeOf("Track_nLayers", "ROOT::VecOps::RVec<unsigned int>");

    int firstRunVal = 0;
    if ((firstRunOut || isGenie) && probe.has("run")) {
        firstRunVal = ScannerIo::readFirstPositiveRunFast(tree, 2048);
    }
    if (firstRunOut) {
        *firstRunOut = firstRunVal;
        if (*firstRunOut <= 0) {
            const auto pos = fpath.find("Faser-Physics-");
            if (pos != std::string::npos && pos + 20 <= fpath.size()) {
                try {
                    *firstRunOut = std::stoi(fpath.substr(pos + 14, 6));
                } catch (...) {}
            }
        }
    }

    if (isGenie && probe.has("Calo0_charge") && probe.has("Calo0_E_EM") && probe.has("Calo0_status") && probe.has("run")) {
        TBranch* brQ = tree->GetBranch("Calo0_charge");
        TBranch* brE = tree->GetBranch("Calo0_E_EM");
        TBranch* brS = tree->GetBranch("Calo0_status");
        const std::string qType = ScannerIo::getBranchTypeNameFast(tree, "Calo0_charge", "Float_t");
        const std::string eType = ScannerIo::getBranchTypeNameFast(tree, "Calo0_E_EM", "Float_t");
        const bool qIsD = (qType == "Double_t" || qType == "double");
        const bool eIsD = (eType == "Double_t" || eType == "double");
        Float_t qF = 0.0f, eF = 0.0f;
        Double_t qD = 0.0, eD = 0.0;
        Int_t sVal = -1;
        if (brQ) { if (qIsD) brQ->SetAddress(&qD); else brQ->SetAddress(&qF); }
        if (brE) { if (eIsD) brE->SetAddress(&eD); else brE->SetAddress(&eF); }
        if (brS) brS->SetAddress(&sVal);

        bool detected = false;
        const Long64_t nChk = std::min<Long64_t>(nEnt, 1500);
        const double r01 = 330.0 / kChargeRef01LG;
        const double r03 = 330.0 / kChargeRef03LG;
        for (Long64_t i = 0; i < nChk; ++i) {
            if (!brQ || !brE || !brS) break;
            if (brS->GetEntry(i) <= 0 || sVal != 0) continue;
            if (brQ->GetEntry(i) <= 0 || brE->GetEntry(i) <= 0) continue;
            const double qVal = qIsD ? qD : static_cast<double>(qF);
            const double eVal = eIsD ? eD : static_cast<double>(eF);
            if (std::isfinite(qVal) && std::isfinite(eVal) && std::abs(qVal) > 1.0) {
                const double ratio = eVal / qVal;
                if (std::abs(ratio - r01) / r01 < 1e-4) {
                    sig.calo01LgScale = 1.0;
                    detected = true;
                    break;
                } else if (std::abs(ratio - r03) / r03 < 1e-4) {
                    sig.calo01LgScale = kScale03Over01;
                    detected = true;
                    break;
                }
            }
        }
        if (brQ) brQ->ResetAddress();
        if (brE) brE->ResetAddress();
        if (brS) brS->ResetAddress();
        if (!detected) {
            sig.calo01LgScale = (firstRunVal >= 200080 && firstRunVal <= 200090) ? 1.0 : kScale03Over01;
        }
    }

    sigOut = sig;
    return true;
}

std::vector<std::string> collectT5ActiveBranches(const SchemaSignature& sig, bool isMC, bool isGenie) {
    // IMPORTANT (Trap C3): For GENIE, SpacePoint_x and SpacePoint_y are intentionally OMITTED
    // from TTreeCache so ROOT does NOT prefetch their huge baskets for the ~97% rejected events!
    std::vector<std::string> branches = {
        "run", "eventID", "distanceToCollidingBCID", "inputBits", "longTracks",
        "Track_pz0", "Track_p0", "Track_px0", "Track_py0", "Track_nLayers", "Track_nDoF", "Track_Chi2", "Track_r_atMaxRadius",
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
    if (!isMC) {
        branches.emplace_back("eventTime");
        if (!sig.bcidType.empty()) branches.emplace_back("BCID");
    }
    if (sig.hasInboundB1) branches.emplace_back("distanceToInboundB1");
    if (sig.hasUnpairedB1) branches.emplace_back("distanceToUnpairedB1");
    if (sig.hasUnpairedB2) branches.emplace_back("distanceToUnpairedB2");
    if (isGenie) {
        branches.insert(branches.end(), {
            "crossingAngle", "truth_pdg", "truth_px", "truth_py", "truth_pz", "truth_m",
            "truth_prod_x", "truth_prod_y", "truth_prod_z",
            "truth_dec_x", "truth_dec_y", "truth_dec_z",
            "Track_charge", "Track_x0", "Track_y0", "Track_z0",
            "Track_X_atCalo", "Track_Y_atCalo",
            "Track_p1", "Track_px1", "Track_py1", "Track_pz1",
            "Track_x1", "Track_y1", "Track_z1",
            "Track_module_eta0", "Track_module_phi0", "Track_z_atMaxRadius"
        });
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

// Fine bins for differential B1/B2 ABCD closure on (r_VN, Q, |u| or z)
constexpr int kNRvnFine = 6;
constexpr std::array<double, kNRvnFine + 1> kRvnFineEdges = {{0.0, 60.0, 90.0, 105.0, 115.0, 120.0, 180.0}};
constexpr int kNQFine = 5;
constexpr std::array<double, kNQFine + 1> kQFineEdges = {{0.0, 55.0, 130.0, 150.0, 180.0, 1e9}};

// 66 differential time bins (67 exact edges) covering [0.0, 25.0] ns:
//   0.25 ns steps on [0.0, 8.0] (33 edges) + 0.50 ns steps on (8.0, 25.0] (34 edges)
constexpr int kNTEdges = 67;
constexpr std::array<double, kNTEdges> kTEdges = {{
    0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75,
    2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75,
    4.00, 4.25, 4.50, 4.75, 5.00, 5.25, 5.50, 5.75,
    6.00, 6.25, 6.50, 6.75, 7.00, 7.25, 7.50, 7.75,
    8.00, 8.50, 9.00, 9.50, 10.00, 10.50, 11.00, 11.50,
    12.00, 12.50, 13.00, 13.50, 14.00, 14.50, 15.00, 15.50,
    16.00, 16.50, 17.00, 17.50, 18.00, 18.50, 19.00, 19.50,
    20.00, 20.50, 21.00, 21.50, 22.00, 22.50, 23.00, 23.50,
    24.00, 24.50, 25.00
}};

// 29 differential pull edges [2.0 .. 12.0]
constexpr int kNZEdges = 29;
constexpr std::array<double, kNZEdges> kZEdges = {{
    2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75,
    4.00, 4.25, 4.50, 4.75, 5.00, 5.25, 5.50, 5.75,
    6.00, 6.25, 6.50, 6.75, 7.00, 7.25, 7.50, 7.75,
    8.00, 8.50, 9.00, 10.00, 12.00
}};

constexpr int kNWCap = 4; // 0: <19.5 ns, 1: <16.0 ns, 2: <12.0 ns, 3: <10.0 ns
constexpr std::array<double, kNWCap> kWCaps = {{19.5, 16.0, 12.0, 10.0}};
constexpr std::array<const char*, kNWCap> kWCapNames = {{"w19p5", "w16p0", "w12p0", "w10p0"}};

struct FastGrid3D {
    int nx{0}, ny{0}, nz{0};
    std::vector<double> xEdges, yEdges, zEdges;
    std::vector<uint64_t> data;

    void init(std::vector<double> xe, std::vector<double> ye, std::vector<double> ze) {
        xEdges = std::move(xe);
        yEdges = std::move(ye);
        zEdges = std::move(ze);
        nx = static_cast<int>(xEdges.size()) - 1;
        ny = static_cast<int>(yEdges.size()) - 1;
        nz = static_cast<int>(zEdges.size()) - 1;
        data.assign(static_cast<size_t>(nx * ny * nz), 0ULL);
    }

    static int findBin(const std::vector<double>& edges, double val) {
        if (!std::isfinite(val) || val < edges.front() || val >= edges.back()) return -1;
        auto it = std::upper_bound(edges.begin(), edges.end(), val);
        int b = static_cast<int>(it - edges.begin()) - 1;
        if (b < 0 || b >= static_cast<int>(edges.size()) - 1) return -1;
        return b;
    }

    void fill(double x, double y, double z) {
        const int ix = findBin(xEdges, x);
        const int iy = findBin(yEdges, y);
        const int iz = findBin(zEdges, z);
        if (ix < 0 || iy < 0 || iz < 0) return;
        ++data[static_cast<size_t>((ix * ny + iy) * nz + iz)];
    }

    void addFrom(const FastGrid3D& o) {
        if (data.empty()) { *this = o; return; }
        for (size_t i = 0; i < data.size(); ++i) data[i] += o.data[i];
    }

    std::unique_ptr<TH3D> toTH3D(const std::string& name, const std::string& title) const {
        auto h = std::make_unique<TH3D>(
            name.c_str(), title.c_str(),
            nx, xEdges.data(), ny, yEdges.data(), nz, zEdges.data());
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int iz = 0; iz < nz; ++iz) {
                    const uint64_t v = data[static_cast<size_t>((ix * ny + iy) * nz + iz)];
                    if (v > 0) h->SetBinContent(ix + 1, iy + 1, iz + 1, static_cast<double>(v));
                }
            }
        }
        return h;
    }
};

struct FastGrid2D {
    int nx{0}, ny{0};
    std::vector<double> xEdges, yEdges;
    std::vector<uint64_t> data;

    void init(std::vector<double> xe, std::vector<double> ye) {
        xEdges = std::move(xe);
        yEdges = std::move(ye);
        nx = static_cast<int>(xEdges.size()) - 1;
        ny = static_cast<int>(yEdges.size()) - 1;
        data.assign(static_cast<size_t>(nx * ny), 0ULL);
    }

    void fill(double x, double y) {
        const int ix = FastGrid3D::findBin(xEdges, x);
        const int iy = FastGrid3D::findBin(yEdges, y);
        if (ix < 0 || iy < 0) return;
        ++data[static_cast<size_t>(ix * ny + iy)];
    }

    void addFrom(const FastGrid2D& o) {
        if (data.empty()) { *this = o; return; }
        for (size_t i = 0; i < data.size(); ++i) data[i] += o.data[i];
    }

    std::unique_ptr<TH2D> toTH2D(const std::string& name, const std::string& title) const {
        auto h = std::make_unique<TH2D>(
            name.c_str(), title.c_str(), nx, xEdges.data(), ny, yEdges.data());
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                const uint64_t v = data[static_cast<size_t>(ix * ny + iy)];
                if (v > 0) h->SetBinContent(ix + 1, iy + 1, static_cast<double>(v));
            }
        }
        return h;
    }
};

struct T5RunStats {
    bool initialized{false};
    int run{0};
    bool isMC{false};
    bool hasReducedCharge{false};
    uint64_t nTotal{0};
    uint64_t nGrlFail{0};
    uint64_t nBlinded{0};
    uint64_t nNoOffsets{0};
    uint64_t nColliding{0};
    uint64_t nBeam1{0};
    uint64_t nUnpaired{0};
    uint64_t nEmpty{0};
    uint64_t nAccDenomBeam1{0};
    uint64_t nAccDenomUnpaired{0};
    uint64_t nAccDenomEmpty{0};
    uint64_t nSrZoneARed30{0};
    uint64_t nSrZoneARaw40{0};
    uint64_t nSrZoneAEra{0};
    uint64_t nSrPrompt2HitU1p0{0};
    uint64_t nSrPrompt2HitDt1p0{0};
    uint64_t nSr1Hit0Era{0};
    uint64_t nSr1Hit1Era{0};
    uint64_t nGeomAll{0};
    uint64_t nGeomZoneAEra{0};
    uint64_t nGeomPrompt2HitU1p0{0};
    uint64_t nGeomPrompt2HitDt1p0{0};
    uint64_t nEdgeVnAll{0};
    uint64_t nEdgeVnZoneAEra{0};
    uint64_t nEdgeVnZoneBEra{0};
    uint64_t nFidBox{0};
    uint64_t nFidLead{0};

    void init(int r, bool mc, bool redQ) {
        if (initialized) return;
        initialized = true;
        run = r;
        isMC = mc;
        hasReducedCharge = redQ;
    }

    void mergeFrom(const T5RunStats& o) {
        if (!initialized) init(o.run, o.isMC, o.hasReducedCharge);
        hasReducedCharge = hasReducedCharge || o.hasReducedCharge;
        nTotal += o.nTotal;
        nGrlFail += o.nGrlFail;
        nBlinded += o.nBlinded;
        nNoOffsets += o.nNoOffsets;
        nColliding += o.nColliding;
        nBeam1 += o.nBeam1;
        nUnpaired += o.nUnpaired;
        nEmpty += o.nEmpty;
        nAccDenomBeam1 += o.nAccDenomBeam1;
        nAccDenomUnpaired += o.nAccDenomUnpaired;
        nAccDenomEmpty += o.nAccDenomEmpty;
        nSrZoneARed30 += o.nSrZoneARed30;
        nSrZoneARaw40 += o.nSrZoneARaw40;
        nSrZoneAEra += o.nSrZoneAEra;
        nSrPrompt2HitU1p0 += o.nSrPrompt2HitU1p0;
        nSrPrompt2HitDt1p0 += o.nSrPrompt2HitDt1p0;
        nSr1Hit0Era += o.nSr1Hit0Era;
        nSr1Hit1Era += o.nSr1Hit1Era;
        nGeomAll += o.nGeomAll;
        nGeomZoneAEra += o.nGeomZoneAEra;
        nGeomPrompt2HitU1p0 += o.nGeomPrompt2HitU1p0;
        nGeomPrompt2HitDt1p0 += o.nGeomPrompt2HitDt1p0;
        nEdgeVnAll += o.nEdgeVnAll;
        nEdgeVnZoneAEra += o.nEdgeVnZoneAEra;
        nEdgeVnZoneBEra += o.nEdgeVnZoneBEra;
        nFidBox += o.nFidBox;
        nFidLead += o.nFidLead;
    }
};

struct T5PeriodGrid {
    bool initialized{false};
    std::string period;

    std::array<FastGrid2D, kNWCap> denSrU, denSrDt, denGeomU, denGeomDt;
    std::array<FastGrid3D, kNWCap> tailGeomU0Pos, tailGeomU1Pos, tailGeomDt0Pos, tailGeomDt1Pos;
    std::array<FastGrid3D, kNWCap> tailGeomZu0Pos, tailGeomZu1Pos;
    std::array<FastGrid3D, kNWCap> tailSrU0Neg, tailSrU1Neg, tailSrDt0Neg, tailSrDt1Neg;
    std::array<FastGrid3D, kNWCap> tailSrZu0Neg, tailSrZu1Neg;
    std::array<FastGrid2D, kNWCap> accBeam1Vn0, accBeam1Vn1, accEmpUnpVn0, accEmpUnpVn1;

    void init(const std::string& p) {
        if (initialized) return;
        initialized = true;
        period = p;
        std::vector<double> rvnE(kRvnFineEdges.begin(), kRvnFineEdges.end());
        std::vector<double> qE(kQFineEdges.begin(), kQFineEdges.end());
        std::vector<double> tE(kTEdges.begin(), kTEdges.end());
        std::vector<double> zE(kZEdges.begin(), kZEdges.end());
        std::vector<double> wAccE = {1.5, 8.0, 10.0, 12.0, 14.0, 16.0, 19.5, 25.0};
        for (int wi = 0; wi < kNWCap; ++wi) {
            denSrU[wi].init(rvnE, qE);
            denSrDt[wi].init(rvnE, qE);
            denGeomU[wi].init(rvnE, qE);
            denGeomDt[wi].init(rvnE, qE);
            tailGeomU0Pos[wi].init(rvnE, qE, tE);
            tailGeomU1Pos[wi].init(rvnE, qE, tE);
            tailGeomDt0Pos[wi].init(rvnE, qE, tE);
            tailGeomDt1Pos[wi].init(rvnE, qE, tE);
            tailGeomZu0Pos[wi].init(rvnE, qE, zE);
            tailGeomZu1Pos[wi].init(rvnE, qE, zE);
            tailSrU0Neg[wi].init(rvnE, qE, tE);
            tailSrU1Neg[wi].init(rvnE, qE, tE);
            tailSrDt0Neg[wi].init(rvnE, qE, tE);
            tailSrDt1Neg[wi].init(rvnE, qE, tE);
            tailSrZu0Neg[wi].init(rvnE, qE, zE);
            tailSrZu1Neg[wi].init(rvnE, qE, zE);
            accBeam1Vn0[wi].init(tE, qE);
            accBeam1Vn1[wi].init(tE, qE);
            accEmpUnpVn0[wi].init(tE, qE);
            accEmpUnpVn1[wi].init(tE, qE);
        }
        (void)wAccE;
    }

    void mergeFrom(const T5PeriodGrid& o) {
        if (!initialized) init(o.period);
        for (int wi = 0; wi < kNWCap; ++wi) {
            denSrU[wi].addFrom(o.denSrU[wi]);
            denSrDt[wi].addFrom(o.denSrDt[wi]);
            denGeomU[wi].addFrom(o.denGeomU[wi]);
            denGeomDt[wi].addFrom(o.denGeomDt[wi]);
            tailGeomU0Pos[wi].addFrom(o.tailGeomU0Pos[wi]);
            tailGeomU1Pos[wi].addFrom(o.tailGeomU1Pos[wi]);
            tailGeomDt0Pos[wi].addFrom(o.tailGeomDt0Pos[wi]);
            tailGeomDt1Pos[wi].addFrom(o.tailGeomDt1Pos[wi]);
            tailGeomZu0Pos[wi].addFrom(o.tailGeomZu0Pos[wi]);
            tailGeomZu1Pos[wi].addFrom(o.tailGeomZu1Pos[wi]);
            tailSrU0Neg[wi].addFrom(o.tailSrU0Neg[wi]);
            tailSrU1Neg[wi].addFrom(o.tailSrU1Neg[wi]);
            tailSrDt0Neg[wi].addFrom(o.tailSrDt0Neg[wi]);
            tailSrDt1Neg[wi].addFrom(o.tailSrDt1Neg[wi]);
            tailSrZu0Neg[wi].addFrom(o.tailSrZu0Neg[wi]);
            tailSrZu1Neg[wi].addFrom(o.tailSrZu1Neg[wi]);
            accBeam1Vn0[wi].addFrom(o.accBeam1Vn0[wi]);
            accBeam1Vn1[wi].addFrom(o.accBeam1Vn1[wi]);
            accEmpUnpVn0[wi].addFrom(o.accEmpUnpVn0[wi]);
            accEmpUnpVn1[wi].addFrom(o.accEmpUnpVn1[wi]);
        }
    }
};

struct T5TruthHists {
    bool initialized{false};
    int run{0};
    std::array<double, 30> bin30BoxM12{};
    std::array<double, 30> bin30LeadM12{};
    std::array<double, 30> bin30BoxP12{};
    std::array<double, 30> bin30LeadP12{};
    // 6D marginals matching Stage T3: E_nu(24), pz_mu(24), y_inel(20), z_vtx(30), r_vtx(20), q_mu(2)
    std::array<double, 24> fidEnu{};
    std::array<double, 24> fidPzMu{};
    std::array<double, 20> fidYInel{};
    std::array<double, 30> fidZVtx{};
    std::array<double, 20> fidRVtx{};
    std::array<double, 2> fidQMu{};

    void init(int r) {
        if (initialized) return;
        initialized = true;
        run = r;
        bin30BoxM12.fill(0.0);
        bin30LeadM12.fill(0.0);
        bin30BoxP12.fill(0.0);
        bin30LeadP12.fill(0.0);
        fidEnu.fill(0.0);
        fidPzMu.fill(0.0);
        fidYInel.fill(0.0);
        fidZVtx.fill(0.0);
        fidRVtx.fill(0.0);
        fidQMu.fill(0.0);
    }

    void mergeFrom(const T5TruthHists& o) {
        if (!initialized) init(o.run);
        for (int i = 0; i < 30; ++i) {
            bin30BoxM12[i] += o.bin30BoxM12[i];
            bin30LeadM12[i] += o.bin30LeadM12[i];
            bin30BoxP12[i] += o.bin30BoxP12[i];
            bin30LeadP12[i] += o.bin30LeadP12[i];
            fidZVtx[i] += o.fidZVtx[i];
        }
        for (int i = 0; i < 24; ++i) {
            fidEnu[i] += o.fidEnu[i];
            fidPzMu[i] += o.fidPzMu[i];
        }
        for (int i = 0; i < 20; ++i) {
            fidYInel[i] += o.fidYInel[i];
            fidRVtx[i] += o.fidRVtx[i];
        }
        fidQMu[0] += o.fidQMu[0];
        fidQMu[1] += o.fidQMu[1];
    }
};

struct T5BkgRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t region{0};
    uint8_t is_prompt_sub{0};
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
    float dt0{0.0f};
    float dt1{0.0f};
    float sig_dt0{0.0f};
    float sig_dt1{0.0f};
    float w0{0.0f};
    float w1{0.0f};
    float chi2_ndof_down{0.0f};
    float t0_down{0.0f};
    float sig_t0_down{0.0f};
    float pull0{0.0f};
    float pull1{0.0f};
    float u0{0.0f};
    float u1{0.0f};
    float zu0{0.0f};
    float zu1{0.0f};
    float dchi2_back{0.0f};
    float z_comb{0.0f};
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
    int32_t vn0_status{-1};
    int32_t vn1_status{-1};
    uint8_t vn0_sat{0};
    uint8_t vn1_sat{0};
    uint8_t v2_sat_flag{0};
    uint8_t unwrap_anomaly{0};
};

struct T5McRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t region{0};
    uint8_t genie_class{0};
    uint8_t in_lead_block{0};
    uint8_t primary_valid{0};
    uint8_t confirmed{0};
    uint16_t flags{0};
    int16_t truth_pdg{0};
    int16_t truth_bin30_m12{-1};
    int16_t truth_bin30_p12{-1};
    float incoming_px_mev{0.0f};
    float incoming_py_mev{0.0f};
    float incoming_pz_mev{0.0f};
    float truth_E_gev{0.0f};
    float truth_pz_mu_gev{0.0f};
    float truth_y_inel{0.0f};
    float truth_x_mm{0.0f};
    float truth_y_mm{0.0f};
    float truth_z_mm{0.0f};
    float truth_r_mm{0.0f};
    float crossing_angle_urad{0.0f};
    float pz0_gev{0.0f};
    float p0_gev{0.0f};
    float lead_q{0.0f};
    float theta_mrad{0.0f};
    float r_max{0.0f};
    float r_ift{0.0f};
    float r_vn{0.0f};
    float chi2_ndf{0.0f};
    float x_vn_mm{0.0f};
    float y_vn_mm{0.0f};
    float x_v1_mm{0.0f};
    float y_v1_mm{0.0f};
    float v20_q{0.0f};
    float v21_q{0.0f};
    float tim_q_match{0.0f};
    float ps0_q{0.0f};
    float ps1_q{0.0f};
    float q0_raw{0.0f};
    float q1_raw{0.0f};
    float q0_red{0.0f};
    float q1_red{0.0f};
    float w0{0.0f};
    float w1{0.0f};
    float dt0{0.0f};
    float dt1{0.0f};
    float sig_dt0{0.0f};
    float sig_dt1{0.0f};
    float dt0_unsmeared{0.0f};
    float dt1_unsmeared{0.0f};
    float dt0_cone75{0.0f};
    float dt1_cone75{0.0f};
    float sig_dt0_cone75{0.0f};
    float sig_dt1_cone75{0.0f};
    float u0{0.0f};
    float u1{0.0f};
    float pull0{0.0f};
    float pull1{0.0f};
    float zu0{0.0f};
    float zu1{0.0f};
    float t0_down{0.0f};
    float sig_t0_down{0.0f};
    float chi2_ndof_down{0.0f};
    float dchi2_back{0.0f};
    float z_comb{0.0f};
    float z_misalign{0.0f};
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
    int32_t vn0_status{-1};
    int32_t vn1_status{-1};
    uint8_t vn0_sat{0};
    uint8_t vn1_sat{0};
    uint8_t v2_sat_flag{0};
    uint8_t unwrap_anomaly{0};
    std::array<float, 62> x_ml{};
};

struct ScannerTrackData {
    int nTracks{0};
    int leadIdx{-1};
    double leadPz0GeV{kNaN};
    double leadP0GeV{kNaN};
    double leadPx0GeV{kNaN};
    double leadPy0GeV{kNaN};
    double leadCharge{kNaN};
    uint32_t leadNLayers{0};
    double leadNDoF{kNaN};
    double leadChi2NDF{kNaN};
    double leadRMax{kNaN};
    double leadThetaMrad{kNaN};
    std::array<double, 8> x{};
    std::array<double, 8> y{};
    std::array<bool, 8> validPos{};
    // Full ML track fields (populated if isGenie)
    double x0{kNaN}, y0{kNaN}, z0{kNaN};
    double xCalo{kNaN}, yCalo{kNaN};
    double px1GeV{kNaN}, py1GeV{kNaN}, pz1GeV{kNaN}, p1GeV{kNaN};
    double x1{kNaN}, y1{kNaN}, z1{kNaN};
    double moduleEta0{kNaN}, modulePhi0{kNaN}, zAtMaxRadius{kNaN};
};

struct ScannerGenieInfo {
    uint8_t genieClass{0}; // 1=fid numu CC, 2=nonfid numu CC, 3=nue CC, 4=nutau CC, 5=NC
    bool vetoCaloNuPmt{false};
    bool inLeadBlock{false};
    bool primaryValid{false};
    bool confirmed{false};
    int16_t pdg{0};
    int16_t primaryLepPdg{0};
    double pxMeV{kNaN}, pyMeV{kNaN}, pzMeV{kNaN}, massMeV{kNaN};
    double truthEGeV{kNaN}, truthPzMuGeV{kNaN}, truthYInel{kNaN};
    double xMm{kNaN}, yMm{kNaN}, zMm{kNaN}, rMm{kNaN};
    double crossingAngleUrad{0.0};
    int16_t bin30M12{-1}, bin30P12{-1};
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
    int32_t vn0Status{0};
    int32_t vn1Status{0};
    int32_t v20Status{0};
    int32_t v21Status{0};
    int32_t ps0Status{0};
    int32_t ps1Status{0};
    int32_t t0Status{0};
    int32_t t1Status{0};
    int32_t t2Status{0};
    int32_t t3Status{0};
    std::array<float, 62> xMl{};
    ScannerGenieInfo genie;
};

constexpr std::array<int, kNumChannels> kChannelPlaneIdx = {{
    0, 0, // VetoNu0, VetoNu1
    1, 1, // Veto10, Veto11
    2, 2, // Veto20, Veto21
    3, 3, // Timing01, Timing23
    4, 5, // Preshower0, Preshower1
    4, 5, // Preshower2, Preshower3
    6, 7  // Muon0, Muon1
}};

double sanitizeSentinel(double v, double sent = 999999.0) {
    if (!std::isfinite(v) || v == sent) return kNaN;
    return v;
}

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

template <typename TBcid>
ROOT::RDF::RNode attachBcidColumn(ROOT::RDF::RNode node) {
    return node.Define("_bcid_i32", [](TBcid b) -> Int_t { return static_cast<Int_t>(b); }, {"BCID"});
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
ROOT::RDF::RNode attachTrackDataColumn(ROOT::RDF::RNode node, bool isGenie) {
    if (!isGenie) {
        return node.Define("_tk",
            [](const ROOT::VecOps::RVec<double>& pz0,
               const ROOT::VecOps::RVec<double>& p0,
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
                td.leadIdx = i0;
                td.leadPz0GeV = pz0[i0] * 1e-3;
                td.leadP0GeV = (i0 < static_cast<int>(p0.size())) ? (p0[i0] * 1e-3) : kNaN;
                td.leadPx0GeV = (i0 < static_cast<int>(px0.size())) ? (px0[i0] * 1e-3) : kNaN;
                td.leadPy0GeV = (i0 < static_cast<int>(py0.size())) ? (py0[i0] * 1e-3) : kNaN;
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
            {"Track_pz0", "Track_p0", "Track_px0", "Track_py0", "Track_nLayers", "Track_nDoF", "Track_Chi2", "Track_r_atMaxRadius",
             "Track_X_atVetoNu", "Track_Y_atVetoNu",
             "Track_X_atVetoStation1", "Track_Y_atVetoStation1",
             "Track_X_atVetoStation2", "Track_Y_atVetoStation2",
             "Track_X_atTrig", "Track_Y_atTrig",
             "Track_X_atPreshower1", "Track_Y_atPreshower1",
             "Track_X_atPreshower2", "Track_Y_atPreshower2",
             "Track_X_atMuon1", "Track_Y_atMuon1",
             "Track_X_atMuon2", "Track_Y_atMuon2"});
    }

    return node.Define("_tk",
        [](const ROOT::VecOps::RVec<double>& pz0,
           const ROOT::VecOps::RVec<double>& p0,
           const ROOT::VecOps::RVec<double>& px0,
           const ROOT::VecOps::RVec<double>& py0,
           const ROOT::VecOps::RVec<int>& charge,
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
           const ROOT::VecOps::RVec<double>& xM2, const ROOT::VecOps::RVec<double>& yM2,
           const ROOT::VecOps::RVec<double>& tx0, const ROOT::VecOps::RVec<double>& ty0, const ROOT::VecOps::RVec<double>& tz0,
           const ROOT::VecOps::RVec<double>& xCa, const ROOT::VecOps::RVec<double>& yCa,
           const ROOT::VecOps::RVec<double>& p1, const ROOT::VecOps::RVec<double>& px1,
           const ROOT::VecOps::RVec<double>& py1, const ROOT::VecOps::RVec<double>& pz1,
           const ROOT::VecOps::RVec<double>& tx1, const ROOT::VecOps::RVec<double>& ty1, const ROOT::VecOps::RVec<double>& tz1,
           const ROOT::VecOps::RVec<int>& eta0, const ROOT::VecOps::RVec<int>& phi0,
           const ROOT::VecOps::RVec<double>& zMaxR) -> ScannerTrackData {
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
            td.leadIdx = i0;
            td.leadCharge = (i0 < static_cast<int>(charge.size())) ? static_cast<double>(charge[i0]) : kNaN;
            td.leadNLayers = (i0 < static_cast<int>(nLayers.size())) ? static_cast<uint32_t>(nLayers[i0]) : 0u;
            td.leadNDoF = (i0 < static_cast<int>(ndof.size())) ? ndof[i0] : kNaN;
            td.leadChi2NDF = (i0 < static_cast<int>(chi2.size()) && td.leadNDoF > 0.0) ? (chi2[i0] / td.leadNDoF) : kNaN;
            td.leadRMax = (i0 < static_cast<int>(rmax.size())) ? rmax[i0] : kNaN;

            auto atD = [&](const ROOT::VecOps::RVec<double>& v) -> double {
                return (i0 < static_cast<int>(v.size())) ? sanitizeSentinel(v[i0]) : kNaN;
            };
            td.leadPz0GeV = atD(pz0) * 1e-3;
            td.leadP0GeV = atD(p0) * 1e-3;
            td.leadPx0GeV = atD(px0) * 1e-3;
            td.leadPy0GeV = atD(py0) * 1e-3;
            td.leadThetaMrad = (std::isfinite(td.leadPz0GeV) && std::isfinite(td.leadPx0GeV) && std::isfinite(td.leadPy0GeV))
                ? std::atan2(std::hypot(td.leadPx0GeV, td.leadPy0GeV), td.leadPz0GeV) * 1000.0 : kNaN;
            td.x0 = atD(tx0); td.y0 = atD(ty0); td.z0 = atD(tz0);
            td.xCalo = atD(xCa); td.yCalo = atD(yCa);
            td.p1GeV = atD(p1) * 1e-3;
            td.px1GeV = atD(px1) * 1e-3;
            td.py1GeV = atD(py1) * 1e-3;
            td.pz1GeV = atD(pz1) * 1e-3;
            td.x1 = atD(tx1); td.y1 = atD(ty1); td.z1 = atD(tz1);
            td.moduleEta0 = (i0 < static_cast<int>(eta0.size()) && eta0[i0] != 999999) ? static_cast<double>(eta0[i0]) : kNaN;
            td.modulePhi0 = (i0 < static_cast<int>(phi0.size()) && phi0[i0] != 999999) ? static_cast<double>(phi0[i0]) : kNaN;
            td.zAtMaxRadius = atD(zMaxR);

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
        {"Track_pz0", "Track_p0", "Track_px0", "Track_py0", "Track_charge",
         "Track_nLayers", "Track_nDoF", "Track_Chi2", "Track_r_atMaxRadius",
         "Track_X_atVetoNu", "Track_Y_atVetoNu",
         "Track_X_atVetoStation1", "Track_Y_atVetoStation1",
         "Track_X_atVetoStation2", "Track_Y_atVetoStation2",
         "Track_X_atTrig", "Track_Y_atTrig",
         "Track_X_atPreshower1", "Track_Y_atPreshower1",
         "Track_X_atPreshower2", "Track_Y_atPreshower2",
         "Track_X_atMuon1", "Track_Y_atMuon1",
         "Track_X_atMuon2", "Track_Y_atMuon2",
         "Track_x0", "Track_y0", "Track_z0",
         "Track_X_atCalo", "Track_Y_atCalo",
         "Track_p1", "Track_px1", "Track_py1", "Track_pz1",
         "Track_x1", "Track_y1", "Track_z1",
         "Track_module_eta0", "Track_module_phi0", "Track_z_atMaxRadius"});
}

ROOT::RDF::RNode prepareBaseNode(
    TChain& chain,
    const SchemaSignature& sig,
    const std::shared_ptr<const GRLUtils::GRLTimes>& grl,
    bool bypassGrl,
    bool isGenie) {

    ROOT::RDF::RNode df = ROOT::RDataFrame(chain);
    const auto allCols = df.GetColumnNames();
    std::unordered_set<std::string> colSet(allCols.begin(), allCols.end());
    auto hasCol = [&](const std::string& name) { return colSet.count(name) > 0; };

    if (sig.hasVetoSt) {
        for (const auto& c : allCols) {
            if (c.rfind("VetoSt", 0) != 0) continue;
            const std::string alias = "Veto" + c.substr(6);
            if (!hasCol(alias)) {
                df = df.Alias(alias, c);
                colSet.insert(alias);
            }
        }
    }
    if (sig.hasTimeNotLocaltime) {
        for (const char* p : {"VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
                              "Timing0", "Timing1", "Timing2", "Timing3",
                              "Preshower0", "Preshower1", "Preshower2", "Preshower3",
                              "Muon0", "Muon1"}) {
            const std::string loc = std::string(p) + "_localtime";
            const std::string tm = std::string(p) + "_time";
            if (!hasCol(loc) && hasCol(tm)) {
                df = df.Alias(loc, tm);
                colSet.insert(loc);
            }
        }
    }

    auto ensureInt = [&](const std::string& name, Int_t val) {
        if (!hasCol(name)) {
            df = df.Define(name, [val]() -> Int_t { return val; }, {});
            colSet.insert(name);
        }
    };
    auto ensureFloat = [&](const std::string& name, Float_t val) {
        if (!hasCol(name)) {
            df = df.Define(name, [val]() -> Float_t { return val; }, {});
            colSet.insert(name);
        }
    };
    auto ensureRVecD = [&](const std::string& name) {
        if (!hasCol(name)) {
            df = df.Define(name, []() { return ROOT::VecOps::RVec<double>{}; }, {});
            colSet.insert(name);
        }
    };

    for (const char* p : {"VetoNu0", "VetoNu1", "Veto10", "Veto11", "Veto20", "Veto21",
                          "Timing0", "Timing1", "Timing2", "Timing3",
                          "Preshower0", "Preshower1", "Preshower2", "Preshower3", "Muon0", "Muon1"}) {
        const std::string sp(p);
        ensureInt(sp + "_status", -1);
        ensureFloat(sp + "_bcidtime", 0.0f);
        ensureFloat(sp + "_triggertime", 0.0f);
        ensureFloat(sp + "_localtime", 0.0f);
        ensureFloat(sp + "_raw_charge", 0.0f);
        ensureFloat(sp + "_width", 0.0f);
        ensureFloat(sp + "_charge", 0.0f);
    }

    ensureInt("distanceToCollidingBCID", 0);
    ensureInt("distanceToInboundB1", -9999);
    ensureInt("distanceToUnpairedB1", -9999);
    ensureInt("distanceToUnpairedB2", -9999);
    ensureInt("inputBits", 0);
    ensureFloat("VetoNu0_reduced_charge", -1.0f);
    ensureFloat("VetoNu1_reduced_charge", -1.0f);
    ensureRVecD("Track_X_atMuon1"); ensureRVecD("Track_Y_atMuon1");
    ensureRVecD("Track_X_atMuon2"); ensureRVecD("Track_Y_atMuon2");
    if (isGenie) {
        ensureFloat("crossingAngle", 0.0f);
        ensureInt("truthBarcode", -1);
    }

    if (sig.eventTimeType == "Int_t" || sig.eventTimeType == "int") {
        df = attachGrlGoodColumn<Int_t>(df, grl, bypassGrl);
    } else if (sig.eventTimeType == "UInt_t" || sig.eventTimeType == "unsigned int") {
        df = attachGrlGoodColumn<UInt_t>(df, grl, bypassGrl);
    } else if (sig.eventTimeType == "Long64_t" || sig.eventTimeType == "long long") {
        df = attachGrlGoodColumn<Long64_t>(df, grl, bypassGrl);
    } else {
        df = attachGrlGoodColumn<ULong64_t>(df, grl, bypassGrl);
    }

    if (isGenie) {
        df = df.Define("_genie_truth",
            [sig](Int_t run,
                  Float_t crossingAngle,
                  const ROOT::VecOps::RVec<int>& tpdg,
                  const ROOT::VecOps::RVec<double>& tpx,
                  const ROOT::VecOps::RVec<double>& tpy,
                  const ROOT::VecOps::RVec<double>& tpz,
                  const ROOT::VecOps::RVec<double>& tm,
                  const ROOT::VecOps::RVec<double>& tpxVtx,
                  const ROOT::VecOps::RVec<double>& tpyVtx,
                  const ROOT::VecOps::RVec<double>& tpzVtx,
                  const ROOT::VecOps::RVec<double>& tdx,
                  const ROOT::VecOps::RVec<double>& tdy,
                  const ROOT::VecOps::RVec<double>& tdz) -> ScannerGenieInfo {
                ScannerGenieInfo g;
                g.crossingAngleUrad = (sig.hasCrossingAngle && std::isfinite(crossingAngle) && std::abs(crossingAngle) > 1.0f)
                    ? static_cast<double>(crossingAngle) : defaultMcCrossingAngleUrad(run);
                if (!sig.hasTruth || tpdg.empty() || tdx.empty() || tdy.empty() || tdz.empty() || tpz.empty()) {
                    return g;
                }
                const int pdg0 = tpdg[0];
                g.pdg = static_cast<int16_t>(pdg0);
                g.pxMeV = tpx[0];
                g.pyMeV = tpy[0];
                g.pzMeV = tpz[0];
                g.massMeV = (!tm.empty()) ? tm[0] : 0.0;
                g.xMm = tdx[0];
                g.yMm = tdy[0];
                g.zMm = tdz[0];
                g.rMm = std::hypot(g.xMm, g.yMm);
                g.truthEGeV = std::sqrt(g.pxMeV * g.pxMeV + g.pyMeV * g.pyMeV + g.pzMeV * g.pzMeV + g.massMeV * g.massMeV) * 1e-3;

                bool isCC = false;
                for (int p : tpdg) {
                    const int ap = std::abs(p);
                    if (ap == 11 || ap == 13 || ap == 15) { isCC = true; break; }
                }
                g.vetoCaloNuPmt = isGenieCaloNuRun(run) && inCaloNuPMTExact(g.zMm);
                const bool inBox = inFaserNuBoxExact(g.xMm, g.yMm, g.zMm);
                const bool inLead = inLeadBlockExact(g.xMm, g.yMm, g.zMm);
                g.inLeadBlock = inLead;
                const double pzGeV = g.pzMeV * 1e-3;
                const int ap0 = std::abs(pdg0);

                if (isCC && ap0 == 14 && (inBox || inLead) && g.rMm < 100.0 && pzGeV > 100.0) {
                    g.genieClass = 1;
                } else if (isCC && ap0 == 14) {
                    g.genieClass = 2;
                } else if (isCC && ap0 == 12) {
                    g.genieClass = 3;
                } else if (isCC && ap0 == 16) {
                    g.genieClass = 4;
                } else {
                    g.genieClass = 5;
                }

                const int targetLepPdg = (pdg0 > 0) ? (pdg0 - 1) : (pdg0 + 1);
                int candIdx = -1;
                int nCand = 0;
                for (size_t i = 0; i < tpdg.size(); ++i) {
                    if (tpdg[i] != targetLepPdg) continue;
                    if (i < tpxVtx.size() && i < tpyVtx.size() && i < tpzVtx.size() &&
                        std::abs(tpxVtx[i] - g.xMm) <= 1e-4 &&
                        std::abs(tpyVtx[i] - g.yMm) <= 1e-4 &&
                        std::abs(tpzVtx[i] - g.zMm) <= 1e-4) {
                        candIdx = static_cast<int>(i);
                        ++nCand;
                    }
                }
                if (nCand == 1 && candIdx >= 0) {
                    g.primaryValid = true;
                    g.primaryLepPdg = static_cast<int16_t>(tpdg[candIdx]);
                    const double lpx = tpx[candIdx], lpy = tpy[candIdx], lpz = tpz[candIdx];
                    const double lm = (candIdx < static_cast<int>(tm.size())) ? tm[candIdx] : 105.658;
                    const double le = std::sqrt(lpx * lpx + lpy * lpy + lpz * lpz + lm * lm) * 1e-3;
                    g.truthPzMuGeV = lpz * 1e-3;
                    g.truthYInel = 1.0 - le / std::max(g.truthEGeV, 1e-6);
                }

                if (g.genieClass == 1 && std::isfinite(g.truthEGeV) && g.truthEGeV > 0.0) {
                    const double qLep = (pdg0 > 0) ? -1.0 : +1.0;
                    const double qOverE = qLep / g.truthEGeV;
                    const double yM12 = computeRapidityLOS(g.xMm, g.yMm, g.crossingAngleUrad, -kLosYShiftMm);
                    const double yP12 = computeRapidityLOS(g.xMm, g.yMm, g.crossingAngleUrad, +kLosYShiftMm);
                    g.bin30M12 = static_cast<int16_t>(computeBin30(yM12, qOverE));
                    g.bin30P12 = static_cast<int16_t>(computeBin30(yP12, qOverE));
                }
                return g;
            },
            {"run", "crossingAngle",
             "truth_pdg", "truth_px", "truth_py", "truth_pz", "truth_m",
             "truth_prod_x", "truth_prod_y", "truth_prod_z",
             "truth_dec_x", "truth_dec_y", "truth_dec_z"});
    }

    return df;
}

ROOT::RDF::RNode attachTrackAndRawColumns(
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

    if (sig.bcidType.empty()) {
        df = df.Define("_bcid_i32", []() -> Int_t { return -1; }, {});
    } else if (sig.bcidType == "UInt_t" || sig.bcidType == "unsigned int") {
        df = attachBcidColumn<UInt_t>(df);
    } else if (sig.bcidType == "UShort_t" || sig.bcidType == "unsigned short") {
        df = attachBcidColumn<UShort_t>(df);
    } else if (sig.bcidType == "Long64_t" || sig.bcidType == "long long") {
        df = attachBcidColumn<Long64_t>(df);
    } else {
        df = attachBcidColumn<Int_t>(df);
    }

    if (ScannerIo::isUnsignedTypeName(sig.nLayersType)) {
        df = attachTrackDataColumn<unsigned int>(df, isGenie);
    } else {
        df = attachTrackDataColumn<int>(df, isGenie);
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

    if (!isGenie) {
        df = df.Define("_aux",
            [sig](Float_t v20, Float_t v21,
                  Float_t t0, Float_t t1, Float_t t2, Float_t t3,
                  Float_t p0, Float_t p1,
                  Float_t vn0red, Float_t vn1red,
                  Int_t vn0st, Int_t vn1st, Int_t v20st, Int_t v21st,
                  Int_t ps0st, Int_t ps1st,
                  Int_t t0st, Int_t t1st, Int_t t2st, Int_t t3st) -> ScannerEventAux {
                ScannerEventAux a;
                a.veto20Charge = v20;
                a.veto21Charge = v21;
                a.timingBottomCharge = t0 + t1;
                a.timingTopCharge = t2 + t3;
                a.preshower0Charge = p0;
                a.preshower1Charge = p1;
                a.vetoNu0ReducedCharge = sig.hasReducedCharge ? vn0red : -1.0f;
                a.vetoNu1ReducedCharge = sig.hasReducedCharge ? vn1red : -1.0f;
                a.vn0Status = vn0st;
                a.vn1Status = vn1st;
                a.v20Status = v20st;
                a.v21Status = v21st;
                a.ps0Status = ps0st;
                a.ps1Status = ps1st;
                a.t0Status = t0st;
                a.t1Status = t1st;
                a.t2Status = t2st;
                a.t3Status = t3st;
                a.xMl.fill(kNaNF);
                return a;
            },
            {"Veto20_charge", "Veto21_charge",
             "Timing0_charge", "Timing1_charge", "Timing2_charge", "Timing3_charge",
             "Preshower0_charge", "Preshower1_charge",
             "VetoNu0_reduced_charge", "VetoNu1_reduced_charge",
             "VetoNu0_status", "VetoNu1_status", "Veto20_status", "Veto21_status",
             "Preshower0_status", "Preshower1_status",
             "Timing0_status", "Timing1_status", "Timing2_status", "Timing3_status"});
        return df;
    }

    // GENIE Stage-2: lightweight scintillator charges for relaxed-SR filter BEFORE SpacePoint_x/y (Trap C3)
    df = df.Define("_scint_aux",
        [sig](Float_t v20, Float_t v21,
              Float_t t0, Float_t t1, Float_t t2, Float_t t3,
              Float_t p0, Float_t p1,
              Float_t vn0red, Float_t vn1red,
              Int_t vn0st, Int_t vn1st, Int_t v20st, Int_t v21st,
              Int_t ps0st, Int_t ps1st,
              Int_t t0st, Int_t t1st, Int_t t2st, Int_t t3st) -> ScannerEventAux {
            ScannerEventAux a;
            a.veto20Charge = v20;
            a.veto21Charge = v21;
            a.timingBottomCharge = t0 + t1;
            a.timingTopCharge = t2 + t3;
            a.preshower0Charge = p0;
            a.preshower1Charge = p1;
            a.vetoNu0ReducedCharge = sig.hasReducedCharge ? vn0red : -1.0f;
            a.vetoNu1ReducedCharge = sig.hasReducedCharge ? vn1red : -1.0f;
            a.vn0Status = vn0st;
            a.vn1Status = vn1st;
            a.v20Status = v20st;
            a.v21Status = v21st;
            a.ps0Status = ps0st;
            a.ps1Status = ps1st;
            a.t0Status = t0st;
            a.t1Status = t1st;
            a.t2Status = t2st;
            a.t3Status = t3st;
            a.xMl.fill(kNaNF);
            return a;
        },
        {"Veto20_charge", "Veto21_charge",
         "Timing0_charge", "Timing1_charge", "Timing2_charge", "Timing3_charge",
         "Preshower0_charge", "Preshower1_charge",
         "VetoNu0_reduced_charge", "VetoNu1_reduced_charge",
         "VetoNu0_status", "VetoNu1_status", "Veto20_status", "Veto21_status",
         "Preshower0_status", "Preshower1_status",
         "Timing0_status", "Timing1_status", "Timing2_status", "Timing3_status"});
    return df;
}

ROOT::RDF::RNode attachGenieStage3MlColumns(ROOT::RDF::RNode df, const SchemaSignature& sig) {
    df = df.Define("_ml_ev",
        [sig](const ScannerTrackData& tk,
              Int_t nC0, Int_t nC1, Int_t nC2, Int_t nC3,
              Int_t sp, Int_t tseg, Int_t ltrk, Int_t propErr,
              const ROOT::VecOps::RVec<double>& spX, const ROOT::VecOps::RVec<double>& spY,
              Float_t c0E, Float_t c1E, Float_t c2E, Float_t c3E,
              Int_t c0S, Int_t c1S, Int_t c2S, Int_t c3S) -> std::array<float, 62> {
            std::array<float, 62> x{};
            x.fill(kNaNF);
            auto setPos = [&](int idx, double v) { x[idx] = (std::isfinite(v) && v > 0.0) ? static_cast<float>(v) : kNaNF; };
            auto setNonNeg = [&](int idx, double v) { x[idx] = (std::isfinite(v) && v >= 0.0) ? static_cast<float>(v) : kNaNF; };
            auto setSigned = [&](int idx, double v) { x[idx] = std::isfinite(v) ? static_cast<float>(v) : kNaNF; };
            auto setSent = [&](int idx, double v) {
                const double s = sanitizeSentinel(v);
                x[idx] = std::isfinite(s) ? static_cast<float>(s) : kNaNF;
            };
            auto setCount = [&](int idx, Int_t v) {
                x[idx] = (v >= 0) ? static_cast<float>(v) : kNaNF;
            };

            setPos(0, tk.leadPz0GeV);
            setSigned(1, tk.leadPx0GeV);
            setSigned(2, tk.leadPy0GeV);
            x[3] = (tk.leadCharge == -1.0 || tk.leadCharge == 1.0) ? static_cast<float>(tk.leadCharge) : kNaNF;
            setNonNeg(4, tk.leadThetaMrad);
            setNonNeg(5, tk.leadChi2NDF);
            setNonNeg(6, (std::isfinite(tk.leadNDoF) && tk.leadNDoF == std::floor(tk.leadNDoF)) ? tk.leadNDoF : kNaN);
            x[7] = (tk.nTracks > 0) ? static_cast<float>(tk.leadNLayers) : kNaNF;
            setNonNeg(8, tk.leadRMax);
            const double rVn = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0])
                : ((tk.nTracks > 0 && std::isfinite(tk.x[0]) && std::isfinite(tk.y[0])) ? std::hypot(tk.x[0], tk.y[0]) : kNaN);
            setNonNeg(9, rVn);
            setSent(10, tk.x0);
            setSent(11, tk.y0);
            setSent(12, tk.z0);
            setSent(13, tk.x[0]);
            setSent(14, tk.y[0]);
            setSent(15, tk.xCalo);
            setSent(16, tk.yCalo);

            setCount(17, nC0);
            setCount(18, nC1);
            setCount(19, nC2);
            setCount(20, nC3);
            setCount(21, sp);
            setCount(22, tseg);
            setCount(23, ltrk);

            // Scintillators [24..36] populated in _aux
            // Calo [37..41] scaled to WAVE-Calibration-01-LG and masked with kCaloFitInvalidMask
            auto calVal = [&](Double_t e, Int_t st) -> double {
                if (!std::isfinite(e) || (static_cast<uint64_t>(st) & kCaloFitInvalidMask) != 0ULL) return kNaN;
                return (e * 1e-3) * sig.calo01LgScale;
            };
            const double ce0 = calVal(c0E, c0S), ce1 = calVal(c1E, c1S), ce2 = calVal(c2E, c2S), ce3 = calVal(c3E, c3S);
            setSigned(37, ce0);
            setSigned(38, ce1);
            setSigned(39, ce2);
            setSigned(40, ce3);
            setSigned(41, ce0 + ce1 + ce2 + ce3); // NaN if any module is NaN

            // SpacePoints [42..45] (100% preserved on all surviving GENIE events!)
            if (!spX.empty()) {
                double sx = 0.0, sxx = 0.0;
                for (double v : spX) { sx += v; sxx += v * v; }
                const double mx = sx / static_cast<double>(spX.size());
                const double rx = std::sqrt(std::max(0.0, sxx / static_cast<double>(spX.size()) - mx * mx));
                setSent(42, mx);
                setNonNeg(43, rx);
            }
            if (!spY.empty()) {
                double sy = 0.0, syy = 0.0;
                for (double v : spY) { sy += v; syy += v * v; }
                const double my = sy / static_cast<double>(spY.size());
                const double ry = std::sqrt(std::max(0.0, syy / static_cast<double>(spY.size()) - my * my));
                setSent(44, my);
                setNonNeg(45, ry);
            }

            // Track station-1 and bends [46..61]
            setSigned(46, tk.px1GeV);
            setSigned(47, tk.py1GeV);
            const double x0c = sanitizeSentinel(tk.x0), y0c = sanitizeSentinel(tk.y0), z0c = sanitizeSentinel(tk.z0);
            const double x1c = sanitizeSentinel(tk.x1), y1c = sanitizeSentinel(tk.y1), z1c = sanitizeSentinel(tk.z1);
            setSigned(48, x1c);
            setSigned(49, y1c);
            setSigned(50, z1c);
            const bool goodQ = (tk.leadCharge == -1.0 || tk.leadCharge == 1.0);
            if (goodQ && std::isfinite(tk.leadP0GeV) && tk.leadP0GeV > 0.0) {
                setSigned(51, tk.leadCharge / tk.leadP0GeV);
            }
            if (goodQ && std::isfinite(tk.p1GeV) && tk.p1GeV > 0.0) {
                setSigned(52, tk.leadCharge / tk.p1GeV);
            }
            const double dz = z1c - z0c;
            if (std::isfinite(dz) && dz > 0.0) {
                setPos(53, dz);
                setSigned(56, (x1c - x0c) / dz);
                setSigned(57, (y1c - y0c) / dz);
            }
            if (std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 0.0 && std::isfinite(tk.pz1GeV) && tk.pz1GeV > 0.0) {
                setSigned(54, tk.px1GeV / tk.pz1GeV - tk.leadPx0GeV / tk.leadPz0GeV);
                setSigned(55, tk.py1GeV / tk.pz1GeV - tk.leadPy0GeV / tk.leadPz0GeV);
            }
            if (tk.moduleEta0 == -1.0 || tk.moduleEta0 == 1.0) x[58] = static_cast<float>(tk.moduleEta0);
            if (tk.modulePhi0 == 0.0 || tk.modulePhi0 == 1.0 || tk.modulePhi0 == 2.0 || tk.modulePhi0 == 3.0) {
                x[59] = static_cast<float>(tk.modulePhi0);
            }
            setSent(60, tk.zAtMaxRadius);
            if (propErr == 0 || propErr == 1) x[61] = static_cast<float>(propErr);
            return x;
        },
        {"_tk",
         "nClusters0", "nClusters1", "nClusters2", "nClusters3",
         "SpacePoints", "TrackSegments", "longTracks", "Track_PropagationError",
         "SpacePoint_x", "SpacePoint_y",
         "Calo0_E_EM", "Calo1_E_EM", "Calo2_E_EM", "Calo3_E_EM",
         "Calo0_status", "Calo1_status", "Calo2_status", "Calo3_status"});

    df = df.Define("_aux",
        [](const ScannerEventAux& baseAux,
           ScannerGenieInfo g,
           const ScannerTrackData& tk,
           std::array<float, 62> xMl,
           Float_t vn0r, Float_t vn1r, Float_t v10r, Float_t v20r, Float_t v21r,
           Float_t t0r, Float_t t1r, Float_t t2r, Float_t t3r, Float_t p0r, Float_t p1r,
           Int_t v10s,
           Float_t vn0red, Float_t vn1red,
           const ROOT::VecOps::RVec<int>& tkTpdg,
           const ROOT::VecOps::RVec<int>& tkTpdgPar,
           const ROOT::VecOps::RVec<int>& tkTbPar,
           Int_t truthBarcode) -> ScannerEventAux {
            ScannerEventAux a = baseAux;
            if (g.primaryValid) {
                const int i0 = tk.leadIdx;
                if (i0 >= 0 &&
                    i0 < static_cast<int>(tkTpdg.size()) &&
                    i0 < static_cast<int>(tkTpdgPar.size()) &&
                    i0 < static_cast<int>(tkTbPar.size())) {
                    g.confirmed = (tkTpdg[i0] == static_cast<int>(g.primaryLepPdg)) &&
                                  (tkTpdgPar[i0] == static_cast<int>(g.pdg)) &&
                                  (truthBarcode < 0 || tkTbPar[i0] == truthBarcode);
                }
            }
            a.genie = g;

            auto rawVal = [](Float_t q, Int_t st) -> float {
                if (!std::isfinite(q) || (static_cast<uint64_t>(st) & kWaveInvalidMask) != 0ULL) return kNaNF;
                return q;
            };
            xMl[24] = rawVal(vn0r, a.vn0Status);
            xMl[25] = rawVal(vn1r, a.vn1Status);
            xMl[26] = rawVal(v10r, v10s);
            xMl[27] = rawVal(v20r, a.v20Status);
            xMl[28] = rawVal(v21r, a.v21Status);
            xMl[29] = rawVal(t0r, a.t0Status);
            xMl[30] = rawVal(t1r, a.t1Status);
            xMl[31] = rawVal(t2r, a.t2Status);
            xMl[32] = rawVal(t3r, a.t3Status);
            xMl[33] = rawVal(p0r, a.ps0Status);
            xMl[34] = rawVal(p1r, a.ps1Status);
            xMl[35] = rawVal(vn0red, a.vn0Status);
            xMl[36] = rawVal(vn1red, a.vn1Status);
            a.xMl = xMl;
            return a;
        },
        {"_scint_aux", "_genie_truth", "_tk", "_ml_ev",
         "VetoNu0_raw_charge", "VetoNu1_raw_charge", "Veto10_raw_charge", "Veto20_raw_charge", "Veto21_raw_charge",
         "Timing0_raw_charge", "Timing1_raw_charge", "Timing2_raw_charge", "Timing3_raw_charge",
         "Preshower0_raw_charge", "Preshower1_raw_charge",
         "Veto10_status",
         "VetoNu0_reduced_charge", "VetoNu1_reduced_charge",
         "t_pdg", "t_pdg_parent", "t_barcode_parent", "truthBarcode"});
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

void writeOutput(
    const std::string& outputPath,
    bool isGenie,
    const std::map<int, T5RunStats>& runStats,
    const std::map<std::string, T5PeriodGrid>& perGrids,
    const std::map<int, T5TruthHists>& truthHists,
    std::vector<T5BkgRecord>& bkgRecs,
    std::vector<T5McRecord>& mcRecs) {

    std::unique_ptr<TFile> outFile = ScannerIo::openOutputRootZstd3(outputPath);

    TTree* st = new TTree("t5_run_summary", "Stage T5 per-run summary and blinding telemetry");
    T5RunStats row;
    std::string period;
    st->Branch("run", &row.run);
    st->Branch("period", &period);
    st->Branch("is_mc", &row.isMC);
    st->Branch("has_reduced_charge", &row.hasReducedCharge);
    st->Branch("n_total", &row.nTotal);
    st->Branch("n_grl_fail", &row.nGrlFail);
    st->Branch("n_blinded", &row.nBlinded);
    st->Branch("n_no_offsets", &row.nNoOffsets);
    st->Branch("n_colliding", &row.nColliding);
    st->Branch("n_beam1", &row.nBeam1);
    st->Branch("n_unpaired", &row.nUnpaired);
    st->Branch("n_empty", &row.nEmpty);
    st->Branch("n_acc_denom_beam1", &row.nAccDenomBeam1);
    st->Branch("n_acc_denom_unpaired", &row.nAccDenomUnpaired);
    st->Branch("n_acc_denom_empty", &row.nAccDenomEmpty);
    st->Branch("n_sr_zonea_red30", &row.nSrZoneARed30);
    st->Branch("n_sr_zonea_raw40", &row.nSrZoneARaw40);
    st->Branch("n_sr_zonea_era", &row.nSrZoneAEra);
    st->Branch("n_sr_prompt_2hit_u1p0", &row.nSrPrompt2HitU1p0);
    st->Branch("n_sr_prompt_2hit_dt1p0", &row.nSrPrompt2HitDt1p0);
    st->Branch("n_sr_1hit0_era", &row.nSr1Hit0Era);
    st->Branch("n_sr_1hit1_era", &row.nSr1Hit1Era);
    st->Branch("n_geom_all", &row.nGeomAll);
    st->Branch("n_geom_zonea_era", &row.nGeomZoneAEra);
    st->Branch("n_geom_prompt_2hit_u1p0", &row.nGeomPrompt2HitU1p0);
    st->Branch("n_geom_prompt_2hit_dt1p0", &row.nGeomPrompt2HitDt1p0);
    st->Branch("n_edge_vn_all", &row.nEdgeVnAll);
    st->Branch("n_edge_vn_zonea_era", &row.nEdgeVnZoneAEra);
    st->Branch("n_edge_vn_zoneb_era", &row.nEdgeVnZoneBEra);
    st->Branch("n_fid_box", &row.nFidBox);
    st->Branch("n_fid_lead", &row.nFidLead);
    for (const auto& [r, s] : runStats) {
        row = s;
        period = s.isMC ? TimingCalibrator::mcFamilyForRun(r) : canonicalPeriodForDataRun(r);
        st->Fill();
    }
    st->Write();

    if (!isGenie) {
        std::sort(bkgRecs.begin(), bkgRecs.end(), [](const T5BkgRecord& a, const T5BkgRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            return a.eventID < b.eventID;
        });
        TTree* bt = new TTree("t5_bkg_events", "Stage T5 unblinded Zone-B/tail events for WP & S3 optimization");
        T5BkgRecord rec;
        bt->Branch("run", &rec.run);
        bt->Branch("eventID", &rec.eventID);
        bt->Branch("region", &rec.region);
        bt->Branch("is_prompt_sub", &rec.is_prompt_sub);
        bt->Branch("flags", &rec.flags);
        bt->Branch("pz0_gev", &rec.pz0_gev);
        bt->Branch("r_max", &rec.r_max);
        bt->Branch("r_ift", &rec.r_ift);
        bt->Branch("r_vn", &rec.r_vn);
        bt->Branch("theta_mrad", &rec.theta_mrad);
        bt->Branch("q0_raw", &rec.q0_raw);
        bt->Branch("q1_raw", &rec.q1_raw);
        bt->Branch("q0_red", &rec.q0_red);
        bt->Branch("q1_red", &rec.q1_red);
        bt->Branch("dt0", &rec.dt0);
        bt->Branch("dt1", &rec.dt1);
        bt->Branch("sig_dt0", &rec.sig_dt0);
        bt->Branch("sig_dt1", &rec.sig_dt1);
        bt->Branch("w0", &rec.w0);
        bt->Branch("w1", &rec.w1);
        bt->Branch("chi2_ndof_down", &rec.chi2_ndof_down);
        bt->Branch("t0_down", &rec.t0_down);
        bt->Branch("sig_t0_down", &rec.sig_t0_down);
        bt->Branch("pull0", &rec.pull0);
        bt->Branch("pull1", &rec.pull1);
        bt->Branch("u0", &rec.u0);
        bt->Branch("u1", &rec.u1);
        bt->Branch("zu0", &rec.zu0);
        bt->Branch("zu1", &rec.zu1);
        bt->Branch("dchi2_back", &rec.dchi2_back);
        bt->Branch("z_comb", &rec.z_comb);
        bt->Branch("n_down_used", &rec.n_down_used);
        bt->Branch("n_down_stations", &rec.n_down_stations);
        bt->Branch("t0_down_untrimmed", &rec.t0_down_untrimmed);
        bt->Branch("chi2_down_untrimmed", &rec.chi2_down_untrimmed);
        bt->Branch("n_down_trimmed", &rec.n_down_trimmed);
        bt->Branch("trim_shift_ns", &rec.trim_shift_ns);
        bt->Branch("max_station_spread", &rec.max_station_spread);
        bt->Branch("split_valid", &rec.split_valid);
        bt->Branch("split_station_dt", &rec.split_station_dt);
        bt->Branch("split_station_pull", &rec.split_station_pull);
        bt->Branch("passes_station_guard", &rec.passes_station_guard);
        bt->Branch("vn0_status", &rec.vn0_status);
        bt->Branch("vn1_status", &rec.vn1_status);
        bt->Branch("vn0_sat", &rec.vn0_sat);
        bt->Branch("vn1_sat", &rec.vn1_sat);
        bt->Branch("v2_sat_flag", &rec.v2_sat_flag);
        bt->Branch("unwrap_anomaly", &rec.unwrap_anomaly);
        for (const auto& item : bkgRecs) {
            rec = item;
            bt->Fill();
        }
        bt->Write();

        for (const auto& [per, g] : perGrids) {
            TDirectory* pdir = outFile->mkdir(("period_" + per).c_str());
            pdir->cd();
            for (int wi = 0; wi < kNWCap; ++wi) {
                const std::string wn(kWCapNames[wi]);
                g.denSrU[wi].toTH2D("h_den_sr_u_" + wn, "SR prompt u;r_VN;Q_max")->Write();
                g.denSrDt[wi].toTH2D("h_den_sr_dt_" + wn, "SR prompt dt;r_VN;Q_max")->Write();
                g.denGeomU[wi].toTH2D("h_den_geom_u_" + wn, "CR-Geom prompt u;r_VN;Q_max")->Write();
                g.denGeomDt[wi].toTH2D("h_den_geom_dt_" + wn, "CR-Geom prompt dt;r_VN;Q_max")->Write();
                g.tailGeomU0Pos[wi].toTH3D("h_tail_geom_u0_pos_" + wn, "CR-Geom u0+;r_VN;Q_max;u0")->Write();
                g.tailGeomU1Pos[wi].toTH3D("h_tail_geom_u1_pos_" + wn, "CR-Geom u1+;r_VN;Q_max;u1")->Write();
                g.tailGeomDt0Pos[wi].toTH3D("h_tail_geom_dt0_pos_" + wn, "CR-Geom dt0+;r_VN;Q_max;dt0")->Write();
                g.tailGeomDt1Pos[wi].toTH3D("h_tail_geom_dt1_pos_" + wn, "CR-Geom dt1+;r_VN;Q_max;dt1")->Write();
                g.tailGeomZu0Pos[wi].toTH3D("h_tail_geom_zu0_pos_" + wn, "CR-Geom zu0+;r_VN;Q_max;zu0")->Write();
                g.tailGeomZu1Pos[wi].toTH3D("h_tail_geom_zu1_pos_" + wn, "CR-Geom zu1+;r_VN;Q_max;zu1")->Write();
                g.tailSrU0Neg[wi].toTH3D("h_tail_sr_u0_neg_" + wn, "SR u0-;r_VN;Q_max;|u0|")->Write();
                g.tailSrU1Neg[wi].toTH3D("h_tail_sr_u1_neg_" + wn, "SR u1-;r_VN;Q_max;|u1|")->Write();
                g.tailSrDt0Neg[wi].toTH3D("h_tail_sr_dt0_neg_" + wn, "SR dt0-;r_VN;Q_max;|dt0|")->Write();
                g.tailSrDt1Neg[wi].toTH3D("h_tail_sr_dt1_neg_" + wn, "SR dt1-;r_VN;Q_max;|dt1|")->Write();
                g.tailSrZu0Neg[wi].toTH3D("h_tail_sr_zu0_neg_" + wn, "SR zu0-;r_VN;Q_max;|zu0|")->Write();
                g.tailSrZu1Neg[wi].toTH3D("h_tail_sr_zu1_neg_" + wn, "SR zu1-;r_VN;Q_max;|zu1|")->Write();
                g.accBeam1Vn0[wi].toTH2D("h_acc_b1_vn0_" + wn, "Beam1 VN0 accidental;dt;q0_raw")->Write();
                g.accBeam1Vn1[wi].toTH2D("h_acc_b1_vn1_" + wn, "Beam1 VN1 accidental;dt;q1_raw")->Write();
                g.accEmpUnpVn0[wi].toTH2D("h_acc_eu_vn0_" + wn, "Emp/Unp VN0 accidental;dt;q0_raw")->Write();
                g.accEmpUnpVn1[wi].toTH2D("h_acc_eu_vn1_" + wn, "Emp/Unp VN1 accidental;dt;q1_raw")->Write();
            }
            outFile->cd();
        }
    } else {
        std::sort(mcRecs.begin(), mcRecs.end(), [](const T5McRecord& a, const T5McRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            return a.eventID < b.eventID;
        });
        TTree* mt = new TTree("t5_mc_events", "Stage T5 GENIE relaxed-SR & CR-Geom events + 62 F7 ML features");
        T5McRecord rec;
        mt->Branch("run", &rec.run);
        mt->Branch("eventID", &rec.eventID);
        mt->Branch("region", &rec.region);
        mt->Branch("genie_class", &rec.genie_class);
        mt->Branch("in_lead_block", &rec.in_lead_block);
        mt->Branch("primary_valid", &rec.primary_valid);
        mt->Branch("confirmed", &rec.confirmed);
        mt->Branch("flags", &rec.flags);
        mt->Branch("truth_pdg", &rec.truth_pdg);
        mt->Branch("truth_bin30_m12", &rec.truth_bin30_m12);
        mt->Branch("truth_bin30_p12", &rec.truth_bin30_p12);
        mt->Branch("incoming_px_mev", &rec.incoming_px_mev);
        mt->Branch("incoming_py_mev", &rec.incoming_py_mev);
        mt->Branch("incoming_pz_mev", &rec.incoming_pz_mev);
        mt->Branch("truth_E_gev", &rec.truth_E_gev);
        mt->Branch("truth_pz_mu_gev", &rec.truth_pz_mu_gev);
        mt->Branch("truth_y_inel", &rec.truth_y_inel);
        mt->Branch("truth_x_mm", &rec.truth_x_mm);
        mt->Branch("truth_y_mm", &rec.truth_y_mm);
        mt->Branch("truth_z_mm", &rec.truth_z_mm);
        mt->Branch("truth_r_mm", &rec.truth_r_mm);
        mt->Branch("crossing_angle_urad", &rec.crossing_angle_urad);
        mt->Branch("pz0_gev", &rec.pz0_gev);
        mt->Branch("p0_gev", &rec.p0_gev);
        mt->Branch("lead_q", &rec.lead_q);
        mt->Branch("theta_mrad", &rec.theta_mrad);
        mt->Branch("r_max", &rec.r_max);
        mt->Branch("r_ift", &rec.r_ift);
        mt->Branch("r_vn", &rec.r_vn);
        mt->Branch("chi2_ndf", &rec.chi2_ndf);
        mt->Branch("x_vn_mm", &rec.x_vn_mm);
        mt->Branch("y_vn_mm", &rec.y_vn_mm);
        mt->Branch("x_v1_mm", &rec.x_v1_mm);
        mt->Branch("y_v1_mm", &rec.y_v1_mm);
        mt->Branch("v20_q", &rec.v20_q);
        mt->Branch("v21_q", &rec.v21_q);
        mt->Branch("tim_q_match", &rec.tim_q_match);
        mt->Branch("ps0_q", &rec.ps0_q);
        mt->Branch("ps1_q", &rec.ps1_q);
        mt->Branch("q0_raw", &rec.q0_raw);
        mt->Branch("q1_raw", &rec.q1_raw);
        mt->Branch("q0_red", &rec.q0_red);
        mt->Branch("q1_red", &rec.q1_red);
        mt->Branch("w0", &rec.w0);
        mt->Branch("w1", &rec.w1);
        mt->Branch("dt0", &rec.dt0);
        mt->Branch("dt1", &rec.dt1);
        mt->Branch("sig_dt0", &rec.sig_dt0);
        mt->Branch("sig_dt1", &rec.sig_dt1);
        mt->Branch("dt0_unsmeared", &rec.dt0_unsmeared);
        mt->Branch("dt1_unsmeared", &rec.dt1_unsmeared);
        mt->Branch("dt0_cone75", &rec.dt0_cone75);
        mt->Branch("dt1_cone75", &rec.dt1_cone75);
        mt->Branch("sig_dt0_cone75", &rec.sig_dt0_cone75);
        mt->Branch("sig_dt1_cone75", &rec.sig_dt1_cone75);
        mt->Branch("u0", &rec.u0);
        mt->Branch("u1", &rec.u1);
        mt->Branch("pull0", &rec.pull0);
        mt->Branch("pull1", &rec.pull1);
        mt->Branch("zu0", &rec.zu0);
        mt->Branch("zu1", &rec.zu1);
        mt->Branch("t0_down", &rec.t0_down);
        mt->Branch("sig_t0_down", &rec.sig_t0_down);
        mt->Branch("chi2_ndof_down", &rec.chi2_ndof_down);
        mt->Branch("dchi2_back", &rec.dchi2_back);
        mt->Branch("z_comb", &rec.z_comb);
        mt->Branch("z_misalign", &rec.z_misalign);
        mt->Branch("n_down_used", &rec.n_down_used);
        mt->Branch("n_down_stations", &rec.n_down_stations);
        mt->Branch("t0_down_untrimmed", &rec.t0_down_untrimmed);
        mt->Branch("chi2_down_untrimmed", &rec.chi2_down_untrimmed);
        mt->Branch("n_down_trimmed", &rec.n_down_trimmed);
        mt->Branch("trim_shift_ns", &rec.trim_shift_ns);
        mt->Branch("max_station_spread", &rec.max_station_spread);
        mt->Branch("split_valid", &rec.split_valid);
        mt->Branch("split_station_dt", &rec.split_station_dt);
        mt->Branch("split_station_pull", &rec.split_station_pull);
        mt->Branch("passes_station_guard", &rec.passes_station_guard);
        mt->Branch("vn0_status", &rec.vn0_status);
        mt->Branch("vn1_status", &rec.vn1_status);
        mt->Branch("vn0_sat", &rec.vn0_sat);
        mt->Branch("vn1_sat", &rec.vn1_sat);
        mt->Branch("v2_sat_flag", &rec.v2_sat_flag);
        mt->Branch("unwrap_anomaly", &rec.unwrap_anomaly);
        mt->Branch("x_ml", rec.x_ml.data(), "x_ml[62]/F");
        for (const auto& item : mcRecs) {
            rec = item;
            mt->Fill();
        }
        mt->Write();

        TTree* tt = new TTree("t5_truth_denoms", "Stage T5 per-run fiducial 30-bin & 6D truth denominators");
        int trRun = 0;
        std::array<double, 30> bBoxM{}, bLeadM{}, bBoxP{}, bLeadP{};
        std::array<double, 24> fEnu{}, fPzMu{};
        std::array<double, 20> fYInel{}, fRVtx{};
        std::array<double, 30> fZVtx{};
        std::array<double, 2> fQMu{};
        tt->Branch("run", &trRun);
        tt->Branch("bin30_box_m12", bBoxM.data(), "bin30_box_m12[30]/D");
        tt->Branch("bin30_lead_m12", bLeadM.data(), "bin30_lead_m12[30]/D");
        tt->Branch("bin30_box_p12", bBoxP.data(), "bin30_box_p12[30]/D");
        tt->Branch("bin30_lead_p12", bLeadP.data(), "bin30_lead_p12[30]/D");
        tt->Branch("fid_E_nu", fEnu.data(), "fid_E_nu[24]/D");
        tt->Branch("fid_pz_mu", fPzMu.data(), "fid_pz_mu[24]/D");
        tt->Branch("fid_y_inel", fYInel.data(), "fid_y_inel[20]/D");
        tt->Branch("fid_z_vtx", fZVtx.data(), "fid_z_vtx[30]/D");
        tt->Branch("fid_r_vtx", fRVtx.data(), "fid_r_vtx[20]/D");
        tt->Branch("fid_q_mu", fQMu.data(), "fid_q_mu[2]/D");
        for (const auto& [r, th] : truthHists) {
            trRun = r;
            bBoxM = th.bin30BoxM12;
            bLeadM = th.bin30LeadM12;
            bBoxP = th.bin30BoxP12;
            bLeadP = th.bin30LeadP12;
            fEnu = th.fidEnu;
            fPzMu = th.fidPzMu;
            fYInel = th.fidYInel;
            fRVtx = th.fidRVtx;
            fZVtx = th.fidZVtx;
            fQMu = th.fidQMu;
            tt->Fill();
        }
        tt->Write();
    }

    outFile->Close();
}

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --mode data|fluka|genie --output <out.root> --timing-calib <dir>"
              << " [(--task-ids <id1,id2,...> --manifest <json>) | --input-list <list.txt> | --input-files <f1,f2,...>]"
              << " [--aux-list <list.txt> | --aux-files <f1,f2,...>]"
              << " [--grl-config <yaml>] [--threads <n>] [--max-events <n>] [--summary-json <path>] [--strict-aux]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    ROOT::EnableThreadSafety();
    ScannerIo::configureOptimalXrootdIo();
    TH1::AddDirectory(false);

    std::string mode;
    std::string outputPath;
    std::string summaryJsonPath;
    std::string calibDir = "AnalysisZipFramework/config/timing_calib";
    std::string manifestPath = "AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json";
    std::string grlConfigPath = "AnalysisZipFramework/config/grl_config_run3_full.yaml";
    std::string taskIdsArg;
    std::string inputFilesArg;
    std::string inputListArg;
    std::string auxFilesArg;
    std::string auxListArg;
    int threads = 1;
    Long64_t maxEvents = -1;
    bool strictAux = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--mode") mode = needVal(arg);
        else if (arg == "--output" || arg == "-o") outputPath = needVal(arg);
        else if (arg == "--summary-json") summaryJsonPath = needVal(arg);
        else if (arg == "--timing-calib") calibDir = needVal(arg);
        else if (arg == "--manifest") manifestPath = needVal(arg);
        else if (arg == "--grl-config") grlConfigPath = needVal(arg);
        else if (arg == "--task-ids") taskIdsArg = needVal(arg);
        else if (arg == "--input-files") inputFilesArg = needVal(arg);
        else if (arg == "--input-list") inputListArg = needVal(arg);
        else if (arg == "--aux-files") auxFilesArg = needVal(arg);
        else if (arg == "--aux-list") auxListArg = needVal(arg);
        else if (arg == "--threads" || arg == "-j") threads = std::stoi(needVal(arg));
        else if (arg == "--max-events") maxEvents = std::stoll(needVal(arg));
        else if (arg == "--strict-aux") strictAux = true;
        else { printUsage(argv[0]); return 1; }
    }

    if ((mode != "data" && mode != "fluka" && mode != "genie") || outputPath.empty() ||
        (taskIdsArg.empty() && inputFilesArg.empty() && inputListArg.empty())) {
        printUsage(argv[0]);
        return 1;
    }

    const bool isMC = (mode != "data");
    const bool isGenie = (mode == "genie");
    const auto wallStart = std::chrono::steady_clock::now();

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

    std::unordered_set<int> brokenPsP0013Runs;
    std::unordered_map<int, std::string> runWaveformGlobs;
    json manifestJson;
    bool hasManifestJson = false;
    if (!manifestPath.empty() && std::filesystem::exists(manifestPath)) {
        std::ifstream mifs(manifestPath);
        if (!mifs.is_open()) throw std::runtime_error("Cannot open manifest: " + manifestPath);
        manifestJson = json::parse(mifs);
        hasManifestJson = true;
        if (manifestJson.contains("runs")) {
            for (auto itR = manifestJson.at("runs").begin(); itR != manifestJson.at("runs").end(); ++itR) {
                const int r = std::stoi(itR.key());
                const auto& meta = itR.value();
                if (meta.value("broken_ps_p0013", false)) brokenPsP0013Runs.insert(r);
                const std::string wg = meta.value("waveform_glob", std::string(""));
                if (!wg.empty()) runWaveformGlobs[r] = wg;
            }
        }
    }

    std::shared_ptr<const GRLUtils::GRLTimes> grlTimes;
    if (!isMC) {
        const auto grlCfg = ConfigUtils::readGRLConfig(grlConfigPath);
        grlTimes = std::make_shared<const GRLUtils::GRLTimes>(
            GRLUtils::readGRLTimes(GRLUtils::toTStringVector(grlCfg.grlJsons)));
    }

    std::vector<std::string> files;
    std::set<int> autoAuxRuns;
    if (!inputFilesArg.empty()) {
        auto s = splitCommaList(inputFilesArg);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!inputListArg.empty()) {
        auto s = readListFile(inputListArg);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!taskIdsArg.empty()) {
        if (!hasManifestJson) throw std::runtime_error("Cannot open manifest: " + manifestPath);
        const std::string dqPath = manifestJson.at("source_dq_manifest").get<std::string>();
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
            if (dqTasks.at(tid).contains("run")) autoAuxRuns.insert(dqTasks.at(tid).at("run").get<int>());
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
        int firstRun = 0;
        if (!probeFileSchema(f, isGenie, sig, &firstRun)) {
            ++nSkippedEmpty;
            continue;
        }
        if (firstRun > 0) autoAuxRuns.insert(firstRun);
        auto& g = groups[sig.key()];
        g.sig = sig;
        g.files.push_back(f);
    }

    std::vector<std::string> auxFilesRaw;
    if (!auxFilesArg.empty()) {
        auto s = splitCommaList(auxFilesArg);
        auxFilesRaw.insert(auxFilesRaw.end(), s.begin(), s.end());
    }
    if (!auxListArg.empty()) {
        auto s = readListFile(auxListArg);
        auxFilesRaw.insert(auxFilesRaw.end(), s.begin(), s.end());
    }
    if (!isMC && auxFilesRaw.empty()) {
        for (int r : autoAuxRuns) {
            auto itWg = runWaveformGlobs.find(r);
            if (itWg == runWaveformGlobs.end()) continue;
            for (const auto& matched : expandLocalGlob(itWg->second)) {
                auxFilesRaw.push_back(ScannerIo::normalizeEosToXrootd(matched));
            }
        }
    }
    std::vector<std::string> auxFiles;
    {
        std::unordered_set<std::string> seenAux;
        for (const auto& af : auxFilesRaw) {
            if (seenAux.insert(af).second) auxFiles.push_back(af);
        }
    }
    bool anyMissingNativeRedQ = false;
    for (const auto& [sk, grp] : groups) {
        (void)sk;
        if (!grp.sig.hasReducedCharge) { anyMissingNativeRedQ = true; break; }
    }
    if (!isMC && anyMissingNativeRedQ && auxFiles.empty()) {
        throw std::runtime_error(
            "Data mode without native reduced charge requires aux reduced-charge files (--aux-files, --aux-list, or waveform_glob in manifest).");
    }

    const auto auxLoadStart = std::chrono::steady_clock::now();
    const auto auxTable = groups.empty()
        ? AuxReducedCharge::AuxLookupTable{}
        : AuxReducedCharge::AuxLookupTable::load(auxFiles, threads);
    const double auxLoadS = std::chrono::duration<double>(std::chrono::steady_clock::now() - auxLoadStart).count();
    if (!auxFiles.empty()) {
        INFO("Loaded ", auxTable.size(), " aux reduced-charge rows from ", auxFiles.size(),
             " files in ", auxLoadS, " s (duplicates=", auxTable.nDuplicateKeys, ")");
    }
    const bool hasAux = !auxTable.empty();
    std::unordered_set<uint32_t> auxRunsPresent;
    auxRunsPresent.reserve(512);
    for (const auto& ar : auxTable.rows) auxRunsPresent.insert(ar.run);
    std::atomic<uint64_t> nMissingAux{0};
    std::mutex missingAuxMtx;
    std::string firstMissingAuxMsg;

    if (threads > 1 && maxEvents <= 0) {
        ROOT::EnableImplicitMT(static_cast<unsigned int>(threads));
    } else if (threads > 1 && maxEvents > 0) {
        threads = 1;
    }
    const unsigned int nSlots = std::max(1u, ROOT::GetThreadPoolSize());

    std::map<int, T5RunStats> mergedRuns;
    std::map<std::string, T5PeriodGrid> mergedGrids;
    std::map<int, T5TruthHists> mergedTruth;
    std::vector<T5BkgRecord> mergedBkg;
    std::vector<T5McRecord> mergedMc;

    const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
    const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
    const int iPS0 = static_cast<int>(TimingChannel::Preshower0);
    const int iPS1 = static_cast<int>(TimingChannel::Preshower1);

    const std::array<double, 25> eEdges = {{
        100, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1250, 1500,
        1800, 2200, 2600, 3000, 3600, 4200, 5000, 6000, 7500, 9000, 11000, 15000, 20000
    }};
    const std::array<double, 25> pzEdges = {{
        100, 140, 180, 230, 300, 380, 480, 600, 750, 950, 1200, 1500,
        1900, 2400, 3000, 3800, 4800, 6000, 7500, 9500, 12000, 15000, 18000, 22000, 30000
    }};

    for (const auto& [skey, grp] : groups) {
        const bool effectiveHasRedQ = grp.sig.hasReducedCharge || hasAux;
        TChain chain("nt");
        for (const auto& f : grp.files) chain.Add(ScannerIo::normalizeEosToXrootd(f).c_str());
        ScannerIo::configureTreeCache(&chain, collectT5ActiveBranches(grp.sig, isMC, isGenie));
        INFO("T5 mode=", mode, " group (", skey, "): ", grp.files.size(), " files, slots=", nSlots);

        ROOT::RDF::RNode df = prepareBaseNode(chain, grp.sig, grlTimes, isMC, isGenie);
        if (maxEvents > 0) df = df.Range(static_cast<ULong64_t>(maxEvents));

        std::vector<std::unordered_map<int, T5PreStats>> slotPre(nSlots);
        std::vector<std::unordered_map<int, T5RunStats>> slotRuns(nSlots);
        std::vector<std::unordered_map<std::string, T5PeriodGrid>> slotGrids(nSlots);
        std::vector<std::unordered_map<int, T5TruthHists>> slotTruth(nSlots);
        std::vector<std::vector<T5BkgRecord>> slotBkg(nSlots);
        std::vector<std::vector<T5McRecord>> slotMc(nSlots);

        if (!isGenie) {
            // 3-path Stage-1 scalar pre-filter BEFORE heavy _tk/_raw/_aux branches (Trap C4)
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
                    Float_t vn0RawQ,
                    Float_t vn1RawQ) -> bool {
                    auto& ps = slotPre[slot][run];
                    ++ps.nTotal;
                    if (!isMC && !grlGood) {
                        ++ps.nGrlFail;
                        return false;
                    }
                    const bool hasRunOffsets = isMC || (calibratedDataRuns.count(run) > 0);
                    if (!hasRunOffsets) ++ps.nNoOffsets;

                    const bool passPhysTrig = isMC ||
                        ((inputBits & 0x8) != 0) || ((inputBits & 0x10) != 0) ||
                        ((inputBits & 0x20) != 0) || ((inputBits & 0x40) != 0);

                    const bool isColl = isMC || (distColl == 0);
                    const bool isNonColl = !isMC && (std::abs(distColl) > 1);
                    const bool isBeam1 = isNonColl && grp.sig.hasInboundB1 && (distInB1 == 0);
                    const bool isUnpaired = isNonColl && !isBeam1 &&
                        ((grp.sig.hasUnpairedB1 && distUnpB1 == 0) || (grp.sig.hasUnpairedB2 && distUnpB2 == 0));
                    const bool isEmpty = isNonColl && !isBeam1 && !isUnpaired;

                    if (isColl) ++ps.nColliding;
                    else if (isBeam1) ++ps.nBeam1;
                    else if (isUnpaired) ++ps.nUnpaired;
                    else if (isEmpty) ++ps.nEmpty;

                    bool nonCollVnHit = false;
                    if (isNonColl) {
                        if (isBeam1) ++ps.nAccDenomBeam1;
                        else if (isUnpaired) ++ps.nAccDenomUnpaired;
                        else ++ps.nAccDenomEmpty;
                        const bool q0_ge30 = std::isfinite(vn0RawQ) && vn0RawQ >= 30.0f;
                        const bool q1_ge30 = std::isfinite(vn1RawQ) && vn1RawQ >= 30.0f;
                        nonCollVnHit = hasRunOffsets && (q0_ge30 || q1_ge30);
                    }

                    if (longTracks <= 0) {
                        return isNonColl && nonCollVnHit;
                    }
                    return isNonColl || (isColl && passPhysTrig);
                },
                {"rdfslot_", "run", "distanceToCollidingBCID", "distanceToInboundB1",
                 "distanceToUnpairedB1", "distanceToUnpairedB2", "inputBits", "longTracks",
                 "_grl_good", "VetoNu0_raw_charge", "VetoNu1_raw_charge"},
                "t5_stage1_pre");
            df = attachTrackAndRawColumns(df, grp.sig, calib, isMC, false);
        } else {
            // GENIE 3-stage pipeline (Trap C3):
            //   Stage 1: book T5TruthHists on ALL events, then reject vetoCaloNuPmt || longTracks <= 0
            //   Stage 2: attach _tk/_raw/_scint_aux, filter passDownScintRelax && passLeadTrkRelax && region != 0
            //   Stage 3: attach _ml_ev (SpacePoint_x/y, Calo*, nClusters*) ONLY on surviving ~3%!
            df = df.Filter(
                [&](unsigned int slot, Int_t run, Int_t longTracks, const ScannerGenieInfo& g) -> bool {
                    auto& ps = slotPre[slot][run];
                    ++ps.nTotal;
                    if (g.vetoCaloNuPmt) return false;

                    if (g.genieClass == 1) {
                        if (g.inLeadBlock) ++ps.nFidLead;
                        else ++ps.nFidBox;

                        auto& th = slotTruth[slot][run];
                        if (!th.initialized) th.init(run);
                        if (g.bin30M12 >= 0 && g.bin30M12 < 30) {
                            if (g.inLeadBlock) th.bin30LeadM12[g.bin30M12] += 1.0;
                            else th.bin30BoxM12[g.bin30M12] += 1.0;
                        }
                        if (g.bin30P12 >= 0 && g.bin30P12 < 30) {
                            if (g.inLeadBlock) th.bin30LeadP12[g.bin30P12] += 1.0;
                            else th.bin30BoxP12[g.bin30P12] += 1.0;
                        }
                        auto binIdx = [](double val, const auto& edges) -> int {
                            if (!std::isfinite(val) || val < edges.front() || val >= edges.back()) return -1;
                            auto it = std::upper_bound(edges.begin(), edges.end(), val);
                            int b = static_cast<int>(it - edges.begin()) - 1;
                            return (b >= 0 && b < static_cast<int>(edges.size()) - 1) ? b : -1;
                        };
                        const int ibE = binIdx(g.truthEGeV, eEdges);
                        if (ibE >= 0) th.fidEnu[ibE] += 1.0;
                        const int ibPz = binIdx(g.truthPzMuGeV, pzEdges);
                        if (ibPz >= 0) th.fidPzMu[ibPz] += 1.0;
                        if (g.primaryValid && std::isfinite(g.truthYInel) &&
                            g.truthYInel >= 0.0 && g.truthYInel < 1.0) {
                            const int ibY = std::min(19, static_cast<int>(g.truthYInel * 20.0));
                            th.fidYInel[ibY] += 1.0;
                        }
                        if (std::isfinite(g.zMm) && g.zMm >= -3100.0 && g.zMm < -1600.0) {
                            const int ibZ = std::min(29, static_cast<int>((g.zMm + 3100.0) / 50.0));
                            th.fidZVtx[ibZ] += 1.0;
                        }
                        if (std::isfinite(g.rMm) && g.rMm >= 0.0 && g.rMm < 100.0) {
                            const int ibR = std::min(19, static_cast<int>(g.rMm / 5.0));
                            th.fidRVtx[ibR] += 1.0;
                        }
                        th.fidQMu[g.pdg > 0 ? 0 : 1] += 1.0;
                    }

                    ++ps.nColliding;
                    return longTracks > 0;
                },
                {"rdfslot_", "run", "longTracks", "_genie_truth"},
                "t5_genie_stage1");

            df = attachTrackAndRawColumns(df, grp.sig, calib, true, true);

            df = df.Filter(
                [](Int_t longTracks, const ScannerTrackData& tk, const ScannerEventAux& aux) -> bool {
                    if (longTracks <= 0) return false;
                    const bool hitsTimingRelax = tk.validPos[3] && std::isfinite(tk.y[3]) && (
                        (tk.y[3] > 20.0 && std::isfinite(aux.timingTopCharge) && aux.timingTopCharge > 15.0f) ||
                        (tk.y[3] < -20.0 && std::isfinite(aux.timingBottomCharge) && aux.timingBottomCharge > 15.0f) ||
                        (std::abs(tk.y[3]) <= 20.0 &&
                         std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
                         (aux.timingTopCharge + aux.timingBottomCharge) > 15.0f));
                    const bool passDownScintRelax =
                        std::isfinite(aux.veto20Charge) && aux.veto20Charge > 30.0f &&
                        std::isfinite(aux.veto21Charge) && aux.veto21Charge > 30.0f &&
                        hitsTimingRelax &&
                        std::isfinite(aux.preshower0Charge) && aux.preshower0Charge > 1.8f &&
                        std::isfinite(aux.preshower1Charge) && aux.preshower1Charge > 1.8f;
                    const bool passLeadTrkRelax =
                        std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 80.0 &&
                        tk.leadNLayers >= 7 &&
                        std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                        std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 18.0;
                    if (!passDownScintRelax || !passLeadTrkRelax) return false;

                    const double rMax = tk.leadRMax;
                    const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
                    const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
                    const double theta = tk.leadThetaMrad;
                    if (!std::isfinite(rMax) || !std::isfinite(rIFT) || !std::isfinite(rVN) || !std::isfinite(theta)) {
                        return false;
                    }
                    const bool passRelaxGeom = (rMax < 98.0 && rIFT < 100.0 && rVN < 128.0 && theta < 27.0);
                    if (passRelaxGeom) return true;
                    const bool isGeomOuter = (rVN < 120.0 && theta < 25.0 && rMax < 135.0 && rIFT < 135.0 &&
                                              ((rMax >= 95.0 && rMax < 135.0) || (rIFT >= 95.0 && rIFT < 135.0)));
                    const bool isGeomHiTheta = (rVN < 120.0 && rMax < 135.0 && rIFT < 135.0 &&
                                                theta >= 25.0 && theta < 55.0);
                    const bool isEdgeVn = (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 && rVN >= 120.0 && rVN < 180.0);
                    return isGeomOuter || isGeomHiTheta || isEdgeVn;
                },
                {"longTracks", "_tk", "_scint_aux"},
                "t5_genie_stage2");

            df = attachGenieStage3MlColumns(df, grp.sig);
        }

        df.ForeachSlot(
            [&](unsigned int slot,
                Int_t run,
                uint64_t eventID_u64,
                Int_t physBcid,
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
                    rs.init(run, isMC, effectiveHasRedQ);
                }

                const bool hasRunOffsets = isMC || (calibratedDataRuns.count(run) > 0);
                const bool passPhysTrig = isMC ||
                    ((inputBits & 0x8) != 0) || ((inputBits & 0x10) != 0) ||
                    ((inputBits & 0x20) != 0) || ((inputBits & 0x40) != 0);

                const bool isColl = isMC || (distColl == 0);
                const bool isNonColl = !isMC && (std::abs(distColl) > 1);
                const bool isBeam1 = isNonColl && grp.sig.hasInboundB1 && (distInB1 == 0);
                const bool isUnpaired = isNonColl && !isBeam1 &&
                    ((grp.sig.hasUnpairedB1 && distUnpB1 == 0) || (grp.sig.hasUnpairedB2 && distUnpB2 == 0));

                const std::string per = isMC
                    ? TimingCalibrator::targetDataPeriodForMC(run, eventID)
                    : canonicalPeriodForDataRun(run);

                // Quick non-colliding accidental rate book before track cut
                TimingCalib::EventTimingOutput evt;
                bool evtCalibrated = false;
                auto ensureCalib = [&]() {
                    if (evtCalibrated) return;
                    evtCalibrated = true;
                    evt = isMC
                        ? calib->calibrateMCEvent(run, eventID, raw, true, true)
                        : (hasRunOffsets
                            ? calib->calibrateDataEvent(run, raw, calib->hasTofMaps(), true)
                            : TimingCalib::EventTimingOutput{});
                };

                if (isNonColl) {
                    const bool q0_ge30 = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                    const bool q1_ge30 = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                    if (q0_ge30 || q1_ge30) {
                        ensureCalib();
                        auto& pg = slotGrids[slot][per];
                        if (!pg.initialized) pg.init(per);
                        for (int wi = 0; wi < kNWCap; ++wi) {
                            const double wm = kWCaps[wi];
                            if (q0_ge30 && evt.channels[iVN0].valid && std::isfinite(raw[iVN0].width) &&
                                raw[iVN0].width > 1.5 && raw[iVN0].width < wm &&
                                std::isfinite(evt.channels[iVN0].tCalNs)) {
                                if (isBeam1) pg.accBeam1Vn0[wi].fill(evt.channels[iVN0].tCalNs, raw[iVN0].rawCharge);
                                else pg.accEmpUnpVn0[wi].fill(evt.channels[iVN0].tCalNs, raw[iVN0].rawCharge);
                            }
                            if (q1_ge30 && evt.channels[iVN1].valid && std::isfinite(raw[iVN1].width) &&
                                raw[iVN1].width > 1.5 && raw[iVN1].width < wm &&
                                std::isfinite(evt.channels[iVN1].tCalNs)) {
                                if (isBeam1) pg.accBeam1Vn1[wi].fill(evt.channels[iVN1].tCalNs, raw[iVN1].rawCharge);
                                else pg.accEmpUnpVn1[wi].fill(evt.channels[iVN1].tCalNs, raw[iVN1].rawCharge);
                            }
                        }
                    }
                    // Path 2 exit: non-colliding lt==0 NEVER enters downstream reference fits or aux lookup
                    if (longTracks <= 0) return;
                }

                // MANDATORY ENTRY-GATE BLINDING GUARD FOR COLLISION DATA BEFORE FULL DOWNSTREAM SELECTION
                // First fast reject events failing relaxed track/scintillator cuts to maximize throughput!
                const bool passCaloNuClean = isMC ||
                    !(15821 <= run && run <= 16924) ||
                    (!(aux.v20Status == 528 || aux.v21Status == 528) &&
                     (((aux.vn0Status == 0 || aux.vn0Status == 1) && (aux.vn1Status == 0 || aux.vn1Status == 1)) ||
                      (aux.vn0Status == 0 && aux.vn1Status == 16)));

                const bool hitsTimingNom = tk.validPos[3] && std::isfinite(tk.y[3]) && (
                    (tk.y[3] > 20.0 && std::isfinite(aux.timingTopCharge) && aux.timingTopCharge > 20.0f) ||
                    (tk.y[3] < -20.0 && std::isfinite(aux.timingBottomCharge) && aux.timingBottomCharge > 20.0f) ||
                    (std::abs(tk.y[3]) <= 20.0 &&
                     std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
                     (aux.timingTopCharge + aux.timingBottomCharge) > 20.0f));

                const bool hitsTimingRelax = tk.validPos[3] && std::isfinite(tk.y[3]) && (
                    (tk.y[3] > 20.0 && std::isfinite(aux.timingTopCharge) && aux.timingTopCharge > 15.0f) ||
                    (tk.y[3] < -20.0 && std::isfinite(aux.timingBottomCharge) && aux.timingBottomCharge > 15.0f) ||
                    (std::abs(tk.y[3]) <= 20.0 &&
                     std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
                     (aux.timingTopCharge + aux.timingBottomCharge) > 15.0f));

                const bool isBrokenPsP0013Run = !isMC && !grp.sig.hasReducedCharge &&
                    ((run >= 19413 && run <= 20142) || (brokenPsP0013Runs.count(run) > 0));
                const float ps0Eff = computeEffectivePreshowerChargeUnified(
                    isBrokenPsP0013Run, aux.preshower0Charge, static_cast<float>(raw[iPS0].rawCharge));
                const float ps1Eff = computeEffectivePreshowerChargeUnified(
                    isBrokenPsP0013Run, aux.preshower1Charge, static_cast<float>(raw[iPS1].rawCharge));

                const bool passDownScintNom =
                    std::isfinite(aux.veto20Charge) && aux.veto20Charge > 40.0f &&
                    std::isfinite(aux.veto21Charge) && aux.veto21Charge > 40.0f &&
                    hitsTimingNom &&
                    std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                    std::isfinite(ps1Eff) && ps1Eff > 2.5f;

                const bool passDownScintRelax =
                    std::isfinite(aux.veto20Charge) && aux.veto20Charge > 30.0f &&
                    std::isfinite(aux.veto21Charge) && aux.veto21Charge > 30.0f &&
                    hitsTimingRelax &&
                    std::isfinite(ps0Eff) && ps0Eff > 1.8f &&
                    std::isfinite(ps1Eff) && ps1Eff > 1.8f;

                const bool passLeadTrkNom =
                    longTracks > 0 &&
                    std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 100.0 &&
                    tk.leadNLayers >= 7 &&
                    std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                    std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;

                const bool passLeadTrkRelax =
                    longTracks > 0 &&
                    std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 80.0 &&
                    tk.leadNLayers >= 7 &&
                    std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                    std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 18.0;

                if (!passCaloNuClean) return;
                if (!isGenie && (!passDownScintNom || !passLeadTrkNom)) return;
                if (isGenie && (!passDownScintRelax || !passLeadTrkRelax)) return;

                const double rMax = tk.leadRMax;
                const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
                const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
                const double theta = tk.leadThetaMrad;
                if (!std::isfinite(rMax) || !std::isfinite(rIFT) || !std::isfinite(rVN) || !std::isfinite(theta)) {
                    return;
                }

                const bool passNomGeom = passDownScintNom && passLeadTrkNom &&
                    (rMax < 95.0 && rIFT < 95.0 && rVN < 120.0 && theta < 25.0);
                const bool passRelaxGeom = passDownScintRelax && passLeadTrkRelax &&
                    (rMax < 98.0 && rIFT < 100.0 && rVN < 128.0 && theta < 27.0);

                uint8_t region = 0;
                if (isNonColl) {
                    if (isBeam1) region = REG_NONCOLL_B1;
                    else if (isUnpaired) region = REG_NONCOLL_UNPAIRED;
                    else region = REG_NONCOLL_EMPTY;
                } else if (isColl && passPhysTrig) {
                    if (passNomGeom) {
                        region = REG_KIN_SR;
                    } else if (passDownScintNom && passLeadTrkNom) {
                        const bool isGeomOuter = (rVN < 120.0 && theta < 25.0 && rMax < 135.0 && rIFT < 135.0 &&
                                                  ((rMax >= 95.0 && rMax < 135.0) || (rIFT >= 95.0 && rIFT < 135.0)));
                        const bool isGeomHiTheta = (rVN < 120.0 && rMax < 135.0 && rIFT < 135.0 &&
                                                    theta >= 25.0 && theta < 55.0);
                        const bool isEdgeVn = (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 && rVN >= 120.0 && rVN < 180.0);
                        if (isGeomOuter) region = REG_CR_GEOM_OUTER;
                        else if (isGeomHiTheta) region = REG_CR_GEOM_HITHETA;
                        else if (isEdgeVn) region = REG_CR_EDGE_VN;
                    }
                    if (region == 0 && isGenie && passRelaxGeom) {
                        region = REG_RELAXED_SR_ONLY;
                    }
                }
                if (region == 0) return;

                // Now calibrate full timing using WP1 EventCovCache
                ensureCalib();
                const std::string covPer = !evt.resolvedTargetPeriod.empty() ? evt.resolvedTargetPeriod : per;
                const auto covModel = calib->periodCovarianceModel(covPer);
                const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);
                const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
                const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw,
                    TimingCalibrator::defaultDownstreamMask(), 0u);

                const double dt0 = (down.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - down.t0Ns) : kNaN;
                const double dt1 = (down.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - down.t0Ns) : kNaN;

                // Resolve unified #12 reduced-charge state machine (ALL eras 2022-2026, Aux & Native) BEFORE blinding
                const bool useAuxForGroup = !isMC && hasAux &&
                    (!grp.sig.hasReducedCharge ||
                     auxRunsPresent.count(static_cast<uint32_t>(run)) > 0 ||
                     run >= 18500);
                const bool evtHasRedQ = grp.sig.hasReducedCharge || useAuxForGroup;
                UnifiedRcInput rcIn0;
                rcIn0.useReducedCharge = evtHasRedQ;
                rcIn0.isAuxSource = useAuxForGroup;
                rcIn0.isMC = isMC;
                rcIn0.longTracks = longTracks;
                rcIn0.vnStatus = aux.vn0Status;
                rcIn0.qRedIn = aux.vetoNu0ReducedCharge;
                rcIn0.qRaw = static_cast<float>(raw[iVN0].rawCharge);

                UnifiedRcInput rcIn1 = rcIn0;
                rcIn1.vnStatus = aux.vn1Status;
                rcIn1.qRedIn = aux.vetoNu1ReducedCharge;
                rcIn1.qRaw = static_cast<float>(raw[iVN1].rawCharge);

                bool missingAuxThisEvent = false;
                if (useAuxForGroup) {
                    const auto* auxRow = auxTable.find(static_cast<uint32_t>(run), eventID_u64);
                    if (!auxRow) {
                        rcIn0.auxFound = false;
                        rcIn1.auxFound = false;
                        missingAuxThisEvent = true;
                    } else {
                        const bool v20Good = isGoodTimingStatusUnified(aux.v20Status);
                        const bool v21Good = isGoodTimingStatusUnified(aux.v21Status);
                        const bool ps0Good = isGoodTimingStatusUnified(aux.ps0Status);
                        const bool ps1Good = isGoodTimingStatusUnified(aux.ps1Status);
                        const bool trigGood = isGoodTimingStatusUnified(aux.t0Status) ||
                                              isGoodTimingStatusUnified(aux.t1Status) ||
                                              isGoodTimingStatusUnified(aux.t2Status) ||
                                              isGoodTimingStatusUnified(aux.t3Status);
                        const bool timingOK = AuxReducedCharge::AuxLookupTable::evaluateTimingOK(
                            static_cast<uint32_t>(run), isBrokenPsP0013Run,
                            v20Good, v21Good, ps0Good, ps1Good, trigGood);
                        const bool bcidMis = AuxReducedCharge::AuxLookupTable::isBcidMismatch(physBcid, *auxRow);

                        rcIn0.auxFound = true;
                        rcIn0.auxDuplicateConflict = auxRow->duplicateConflict;
                        rcIn0.auxBcidMismatch = bcidMis;
                        rcIn0.hasAuxMetaFlags = auxRow->hasMetaFlags;
                        rcIn0.auxMetaFlags = auxRow->flags0;
                        rcIn0.timingOK = timingOK;
                        rcIn0.qRedIn = auxRow->q0;

                        rcIn1.auxFound = true;
                        rcIn1.auxDuplicateConflict = auxRow->duplicateConflict;
                        rcIn1.auxBcidMismatch = bcidMis;
                        rcIn1.hasAuxMetaFlags = auxRow->hasMetaFlags;
                        rcIn1.auxMetaFlags = auxRow->flags1;
                        rcIn1.timingOK = timingOK;
                        rcIn1.qRedIn = auxRow->q1;
                    }
                }

                const UnifiedRcEval eval0 = evaluateReducedChargeLayer(rcIn0);
                const UnifiedRcEval eval1 = evaluateReducedChargeLayer(rcIn1);
                const float recQ0Red = (eval0.valid && rcIn0.qRedIn < 0.0f)
                    ? ((std::abs(rcIn0.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : rcIn0.qRedIn)
                    : eval0.effectiveRedQ;
                const float recQ1Red = (eval1.valid && rcIn1.qRedIn < 0.0f)
                    ? ((std::abs(rcIn1.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : rcIn1.qRedIn)
                    : eval1.effectiveRedQ;
                ScannerEventAux auxCal = aux;
                auxCal.vetoNu0ReducedCharge = eval0.effectiveRedQ;
                auxCal.vetoNu1ReducedCharge = eval1.effectiveRedQ;

                // MANDATORY COLLISION DATA BLINDING CHECK
                const auto blindEv = buildBlindStruct(
                    isMC, distColl, longTracks, tk, raw, auxCal,
                    ps0Eff, ps1Eff, eval0.effectiveRedQ, eval1.effectiveRedQ, eval0.zoneA, eval1.zoneA);
                if (TimingBlinding::isBlindedSRZoneB(
                        blindEv, true, down.valid,
                        evt.channels[iVN0].valid, dt0,
                        evt.channels[iVN1].valid, dt1)) {
                    ++rs.nBlinded;
                    return;
                }

                // Guard era-consistent Zone-B in DATA REG_KIN_SR
                const bool za0Red = eval0.zoneA;
                const bool za1Red = eval1.zoneA;
                const bool za0Raw = std::isfinite(raw[iVN0].rawCharge) && (raw[iVN0].rawCharge < 40.0);
                const bool za1Raw = std::isfinite(raw[iVN1].rawCharge) && (raw[iVN1].rawCharge < 40.0);
                const bool zoneARed = za0Red && za1Red;
                const bool zoneARaw = za0Raw && za1Raw;
                const bool za0Era = eval0.zoneA;
                const bool za1Era = eval1.zoneA;
                const bool zoneAEra = za0Era && za1Era;

                if (region == REG_KIN_SR && !isMC) {
                    const bool bAct0 = !std::isfinite(raw[iVN0].rawCharge) || !std::isfinite(eval0.effectiveRedQ) || !za0Era ||
                        TimingBlinding::isVetoNuZoneBActive(static_cast<float>(raw[iVN0].rawCharge), auxCal.vetoNu0ReducedCharge);
                    const bool bAct1 = !std::isfinite(raw[iVN1].rawCharge) || !std::isfinite(eval1.effectiveRedQ) || !za1Era ||
                        TimingBlinding::isVetoNuZoneBActive(static_cast<float>(raw[iVN1].rawCharge), auxCal.vetoNu1ReducedCharge);
                    if ((bAct0 && (!evt.channels[iVN0].valid || !down.valid || !std::isfinite(dt0) || dt0 > 1.5)) ||
                        (bAct1 && (!evt.channels[iVN1].valid || !down.valid || !std::isfinite(dt1) || dt1 > 1.5))) {
                        throw std::logic_error("TimingBlinding violation in T5 REG_KIN_SR!");
                    }
                    if (!zoneAEra && ((!down.valid) || !evt.channels[iVN0].valid || !evt.channels[iVN1].valid ||
                                      !std::isfinite(dt0) || !std::isfinite(dt1) || dt0 > 1.5 || dt1 > 1.5)) {
                        ++rs.nBlinded;
                        return;
                    }
                }

                // Only track missing-aux telemetry AFTER mandatory blinding exits cleanly
                if (missingAuxThisEvent && longTracks > 0) {
                    const uint64_t prevMiss = nMissingAux.fetch_add(1, std::memory_order_relaxed);
                    if (prevMiss == 0) {
                        std::lock_guard<std::mutex> lk(missingAuxMtx);
                        firstMissingAuxMsg = "run=" + std::to_string(run) + ", eventID=" + std::to_string(eventID_u64);
                    }
                }

                // Split-station GLS fits computed ONLY after mandatory blinding guard passes
                const auto downA = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownA, 0u);
                const auto downB = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownB, 0u);
                const double u0 = (downA.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - downA.t0Ns) : kNaN;
                const double u1 = (downB.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - downB.t0Ns) : kNaN;

                const auto diag = computeDownstreamDiagnostics(
                    evt, down, leadYTrig, raw, TimingCalibrator::defaultDownstreamMask(), covModel);
                const bool downGuardOk = (diag.passes_station_guard != 0) && (diag.unwrap_anomaly == 0) &&
                    std::isfinite(down.t0Ns) && (std::abs(down.t0Ns) < 2.5);
                const double c2nd = down.valid ? (down.chi2 / static_cast<double>(std::max(1, down.ndof))) : kNaN;
                const bool downOk = down.valid && down.nUsed >= 2 && downGuardOk && (down.ndof <= 0 || c2nd < 10.0);
                const bool downOk5 = down.valid && down.nUsed >= 2 && downGuardOk && (down.ndof <= 0 || c2nd < 5.0);
                const double c2ndA = downA.valid ? (downA.chi2 / static_cast<double>(std::max(1, downA.ndof))) : kNaN;
                const double c2ndB = downB.valid ? (downB.chi2 / static_cast<double>(std::max(1, downB.ndof))) : kNaN;
                const bool downAOk = downA.valid && downA.nUsed >= 1 && (downA.ndof <= 0 || c2ndA < 5.0);
                const bool downBOk = downB.valid && downB.nUsed >= 1 && (downB.ndof <= 0 || c2ndB < 5.0);

                const double sig0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN0);
                const double sig1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN1);
                const double sigA0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, downA, iVN0);
                const double sigB1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, downB, iVN1);
                const double pull0Val = (std::isfinite(sig0) && sig0 > 0.0) ? (dt0 / sig0) : kNaN;
                const double pull1Val = (std::isfinite(sig1) && sig1 > 0.0) ? (dt1 / sig1) : kNaN;
                const double zu0Val = (std::isfinite(sigA0) && sigA0 > 0.0) ? (u0 / sigA0) : kNaN;
                const double zu1Val = (std::isfinite(sigB1) && sigB1 > 0.0) ? (u1 / sigB1) : kNaN;
                const double qMax = (std::isfinite(raw[iVN0].rawCharge) && std::isfinite(raw[iVN1].rawCharge))
                    ? std::max(raw[iVN0].rawCharge, raw[iVN1].rawCharge) : kNaN;

                const auto back = TimingCalibrator::evaluateBackwardHypothesisCached(evt, covCache, down, !za0Era, !za1Era);

                if (region == REG_KIN_SR) {
                    if (zoneARed) ++rs.nSrZoneARed30;
                    if (zoneARaw) ++rs.nSrZoneARaw40;
                    if (zoneAEra) ++rs.nSrZoneAEra;

                    const bool q0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                    const bool q1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                    const bool v0Ok = evt.channels[iVN0].valid && std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && q0Mip;
                    const bool v1Ok = evt.channels[iVN1].valid && std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && q1Mip;

                    if (downOk5 && v0Ok && v1Ok && raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                        std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) {
                        ++rs.nSrPrompt2HitDt1p0;
                    }
                    if (downAOk && downBOk && v0Ok && v1Ok && raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                        std::abs(u0) < 1.0 && std::abs(u1) < 1.0) {
                        ++rs.nSrPrompt2HitU1p0;
                    }
                    if (!za0Era && za1Era && downOk && evt.channels[iVN0].valid && std::isfinite(dt0) && std::abs(dt0) <= 1.0) {
                        ++rs.nSr1Hit0Era;
                    }
                    if (za0Era && !za1Era && downOk && evt.channels[iVN1].valid && std::isfinite(dt1) && std::abs(dt1) <= 1.0) {
                        ++rs.nSr1Hit1Era;
                    }

                    if (!isGenie && v0Ok && v1Ok) {
                        auto& pg = slotGrids[slot][per];
                        if (!pg.initialized) pg.init(per);
                        for (int wi = 0; wi < kNWCap; ++wi) {
                            const double wm = kWCaps[wi];
                            if (raw[iVN0].width >= wm || raw[iVN1].width >= wm) continue;
                            if (downAOk && downBOk && std::abs(u0) < 1.0 && std::abs(u1) < 1.0) pg.denSrU[wi].fill(rVN, qMax);
                            if (downOk5 && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) pg.denSrDt[wi].fill(rVN, qMax);
                            if (downAOk && downBOk) {
                                if (u0 < -1.0 && std::abs(u1) < 1.0) {
                                    pg.tailSrU0Neg[wi].fill(rVN, qMax, -u0);
                                    if (std::isfinite(zu0Val) && zu0Val < -2.0) pg.tailSrZu0Neg[wi].fill(rVN, qMax, -zu0Val);
                                }
                                if (u1 < -1.0 && std::abs(u0) < 1.0) {
                                    pg.tailSrU1Neg[wi].fill(rVN, qMax, -u1);
                                    if (std::isfinite(zu1Val) && zu1Val < -2.0) pg.tailSrZu1Neg[wi].fill(rVN, qMax, -zu1Val);
                                }
                            }
                            if (downOk5) {
                                if (dt0 < -1.0 && std::abs(dt1) < 1.0) pg.tailSrDt0Neg[wi].fill(rVN, qMax, -dt0);
                                if (dt1 < -1.0 && std::abs(dt0) < 1.0) pg.tailSrDt1Neg[wi].fill(rVN, qMax, -dt1);
                            }
                        }
                    }
                } else if (region == REG_CR_GEOM_OUTER || region == REG_CR_GEOM_HITHETA) {
                    ++rs.nGeomAll;
                    if (zoneAEra) ++rs.nGeomZoneAEra;

                    const bool q0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                    const bool q1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                    const bool v0Ok = evt.channels[iVN0].valid && std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && q0Mip;
                    const bool v1Ok = evt.channels[iVN1].valid && std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && q1Mip;

                    if (downOk5 && v0Ok && v1Ok && raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                        std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) {
                        ++rs.nGeomPrompt2HitDt1p0;
                    }
                    if (downAOk && downBOk && v0Ok && v1Ok && raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                        std::abs(u0) < 1.0 && std::abs(u1) < 1.0) {
                        ++rs.nGeomPrompt2HitU1p0;
                    }

                    if (!isGenie && v0Ok && v1Ok) {
                        auto& pg = slotGrids[slot][per];
                        if (!pg.initialized) pg.init(per);
                        for (int wi = 0; wi < kNWCap; ++wi) {
                            const double wm = kWCaps[wi];
                            if (raw[iVN0].width >= wm || raw[iVN1].width >= wm) continue;
                            if (downAOk && downBOk && std::abs(u0) < 1.0 && std::abs(u1) < 1.0) pg.denGeomU[wi].fill(rVN, qMax);
                            if (downOk5 && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) pg.denGeomDt[wi].fill(rVN, qMax);
                            if (downAOk && downBOk) {
                                if (u0 > 1.0 && std::abs(u1) < 1.0) {
                                    pg.tailGeomU0Pos[wi].fill(rVN, qMax, u0);
                                    if (std::isfinite(zu0Val) && zu0Val > 2.0) pg.tailGeomZu0Pos[wi].fill(rVN, qMax, zu0Val);
                                }
                                if (u1 > 1.0 && std::abs(u0) < 1.0) {
                                    pg.tailGeomU1Pos[wi].fill(rVN, qMax, u1);
                                    if (std::isfinite(zu1Val) && zu1Val > 2.0) pg.tailGeomZu1Pos[wi].fill(rVN, qMax, zu1Val);
                                }
                            }
                            if (downOk5) {
                                if (dt0 > 1.0 && std::abs(dt1) < 1.0) pg.tailGeomDt0Pos[wi].fill(rVN, qMax, dt0);
                                if (dt1 > 1.0 && std::abs(dt0) < 1.0) pg.tailGeomDt1Pos[wi].fill(rVN, qMax, dt1);
                            }
                        }
                    }
                } else if (region == REG_CR_EDGE_VN) {
                    ++rs.nEdgeVnAll;
                    if (zoneAEra) ++rs.nEdgeVnZoneAEra;
                    else ++rs.nEdgeVnZoneBEra;
                }

                uint16_t fl = 0;
                if (effectiveHasRedQ) fl |= kFlagHasRedQ;
                if (passPhysTrig) fl |= kFlagPassPhysTrig;
                if (downOk) fl |= kFlagDownOk;
                if (downAOk) fl |= kFlagDownAValid;
                if (downBOk) fl |= kFlagDownBValid;
                if (downA.valid && downA.nUsed >= 2) fl |= kFlagDownAGE2;
                if (downB.valid && downB.nUsed >= 2) fl |= kFlagDownBGE2;
                if (evt.channels[iVN0].valid) fl |= kFlagVn0Valid;
                if (evt.channels[iVN1].valid) fl |= kFlagVn1Valid;
                if (zoneARed) fl |= kFlagZoneARed;
                if (zoneARaw) fl |= kFlagZoneARaw;
                if (zoneAEra) fl |= kFlagZoneAEra;
                if (!za0Era) fl |= kFlagVn0ActiveEra;
                if (!za1Era) fl |= kFlagVn1ActiveEra;
                if (passLeadTrkNom) fl |= kFlagPassLeadTrk;
                if (passNomGeom) fl |= kFlagPassNominalSR;

                const bool v2SatFlag = ((aux.v20Status >= 0) && ((static_cast<uint32_t>(aux.v20Status) & 4u) != 0u)) ||
                                       ((aux.v21Status >= 0) && ((static_cast<uint32_t>(aux.v21Status) & 4u) != 0u));

                if (!isGenie) {
                    // Save ONLY Zone-B positive 2-hit tails (>=1.6 ns or >=2.5 pull both or dchi2>16), 1-hit events, tiny CR-EdgeVN, extreme neg-SR, & lean prompt subsample
                    const bool oneHitAny = (za0Era != za1Era) || (za0Red != za1Red);
                    const bool pos2Tail =
                        (evt.channels[iVN0].valid && evt.channels[iVN1].valid &&
                         ((dt0 > 1.6 && dt1 > 1.6) || (u0 > 1.6 && u1 > 1.6) ||
                          (pull0Val > 2.5 && pull1Val > 2.5) || (zu0Val > 2.5 && zu1Val > 2.5))) ||
                        (back.valid && back.deltaChi2Back > 16.0);
                    const bool extNegSr =
                        (evt.channels[iVN0].valid && evt.channels[iVN1].valid &&
                         ((dt0 < -2.2 && dt1 < -2.2) || (u0 < -2.2 && u1 < -2.2) ||
                          (pull0Val < -3.0 && pull1Val < -3.0) || (zu0Val < -3.0 && zu1Val < -3.0)));
                    const bool inGeomCR = (region == REG_CR_GEOM_OUTER || region == REG_CR_GEOM_HITHETA);
                    const double pPrompt = isMC ? 0.01 : 0.0005;
                    const bool isPromptSub = (!zoneAEra && inGeomCR && !pos2Tail && !oneHitAny) &&
                        (deterministicUniform01(run, eventID, 0x5435cafe99887766ULL) < pPrompt);
                    const bool keepFlukaSr = (mode == "fluka" && region == REG_KIN_SR && (pos2Tail || oneHitAny || (back.valid && back.deltaChi2Back > 4.0)));
                    const bool keepBkg =
                        keepFlukaSr ||
                        (region == REG_CR_EDGE_VN) ||
                        (region == REG_NONCOLL_B1 && passNomGeom && (!zoneAEra || oneHitAny || pos2Tail)) ||
                        (region == REG_KIN_SR && !isMC && (extNegSr || oneHitAny)) ||
                        (inGeomCR && (pos2Tail || oneHitAny || isPromptSub)) ||
                        ((region == REG_NONCOLL_UNPAIRED || region == REG_NONCOLL_EMPTY) && passNomGeom && (!za0Era || !za1Era) && (pos2Tail || oneHitAny));
                    if (keepBkg) {
                        T5BkgRecord rec;
                        rec.run = run;
                        rec.eventID = eventID;
                        rec.region = region;
                        rec.is_prompt_sub = isPromptSub ? 1 : 0;
                        rec.flags = fl;
                        rec.pz0_gev = static_cast<float>(tk.leadPz0GeV);
                        rec.r_max = static_cast<float>(rMax);
                        rec.r_ift = static_cast<float>(rIFT);
                        rec.r_vn = static_cast<float>(rVN);
                        rec.theta_mrad = static_cast<float>(theta);
                        rec.q0_raw = static_cast<float>(raw[iVN0].rawCharge);
                        rec.q1_raw = static_cast<float>(raw[iVN1].rawCharge);
                        rec.q0_red = recQ0Red;
                        rec.q1_red = recQ1Red;
                        rec.dt0 = static_cast<float>(dt0);
                        rec.dt1 = static_cast<float>(dt1);
                        rec.sig_dt0 = static_cast<float>(sig0);
                        rec.sig_dt1 = static_cast<float>(sig1);
                        rec.w0 = static_cast<float>(raw[iVN0].width);
                        rec.w1 = static_cast<float>(raw[iVN1].width);
                        rec.chi2_ndof_down = static_cast<float>(c2nd);
                        rec.t0_down = down.valid ? static_cast<float>(down.t0Ns) : kNaNF;
                        rec.sig_t0_down = down.valid ? static_cast<float>(down.sigmaT0Ns) : kNaNF;
                        rec.pull0 = static_cast<float>(pull0Val);
                        rec.pull1 = static_cast<float>(pull1Val);
                        rec.u0 = static_cast<float>(u0);
                        rec.u1 = static_cast<float>(u1);
                        rec.zu0 = static_cast<float>(zu0Val);
                        rec.zu1 = static_cast<float>(zu1Val);
                        rec.dchi2_back = back.valid ? static_cast<float>(back.deltaChi2Back) : kNaNF;
                        rec.z_comb = back.valid ? static_cast<float>(back.zComb) : kNaNF;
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
                        rec.vn0_status = aux.vn0Status;
                        rec.vn1_status = aux.vn1Status;
                        rec.vn0_sat = eval0.saturated ? 1 : 0;
                        rec.vn1_sat = eval1.saturated ? 1 : 0;
                        rec.v2_sat_flag = v2SatFlag ? 1 : 0;
                        rec.unwrap_anomaly = diag.unwrap_anomaly;
                        slotBkg[slot].push_back(rec);
                    }
                    return;
                }

                // GENIE MC event: compute unsmeared + circular-cone timing lookup
                const auto evtUnsm = calib->calibrateMCEvent(run, eventID, raw, false, true);
                const auto covCacheUnsm = TimingCalibrator::buildEventCovarianceCache(evtUnsm, covModel);
                const auto downUnsm = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evtUnsm, covCacheUnsm, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw,
                    TimingCalibrator::defaultDownstreamMask(), 0u);
                const double dt0Unsm = (downUnsm.valid && evtUnsm.channels[iVN0].valid)
                    ? (evtUnsm.channels[iVN0].tCalNs - downUnsm.t0Ns) : kNaN;
                const double dt1Unsm = (downUnsm.valid && evtUnsm.channels[iVN1].valid)
                    ? (evtUnsm.channels[iVN1].tCalNs - downUnsm.t0Ns) : kNaN;

                double dt0Cone = dt0, dt1Cone = dt1, sig0Cone = sig0, sig1Cone = sig1;
                if (down.valid && evt.channels[iVN0].valid && raw[iVN0].validPos) {
                    const auto reg0 = calib->calibrateCircularRegion(
                        per, iVN0, evt.channels[iVN0].t2Ns, raw[iVN0].rawCharge, raw[iVN0].xMm, raw[iVN0].yMm, kConeRadiusMm);
                    if (reg0.valid) {
                        double tb0 = 0.0, tw0 = 0.0, sPt0 = evt.channels[iVN0].sigmaCalNs;
                        calib->lookupPoint(per, iVN0, raw[iVN0].xMm, raw[iVN0].yMm, raw[iVN0].rawCharge, tb0, tw0, sPt0);
                        // Preserve MC smeared shift wrt t0_mc (already in evt.channels[iVN0].tCalNs) plus cone-vs-point spatial delta & sigma
                        dt0Cone = evt.channels[iVN0].tCalNs - (reg0.tBarEffNs - tb0) - down.t0Ns;
                        sig0Cone = std::hypot(reg0.sigmaCalNs, down.sigmaT0Ns);
                    }
                }
                if (down.valid && evt.channels[iVN1].valid && raw[iVN1].validPos) {
                    const auto reg1 = calib->calibrateCircularRegion(
                        per, iVN1, evt.channels[iVN1].t2Ns, raw[iVN1].rawCharge, raw[iVN1].xMm, raw[iVN1].yMm, kConeRadiusMm);
                    if (reg1.valid) {
                        double tb1 = 0.0, tw1 = 0.0, sPt1 = evt.channels[iVN1].sigmaCalNs;
                        calib->lookupPoint(per, iVN1, raw[iVN1].xMm, raw[iVN1].yMm, raw[iVN1].rawCharge, tb1, tw1, sPt1);
                        dt1Cone = evt.channels[iVN1].tCalNs - (reg1.tBarEffNs - tb1) - down.t0Ns;
                        sig1Cone = std::hypot(reg1.sigmaCalNs, down.sigmaT0Ns);
                    }
                }

                T5McRecord rec;
                rec.run = run;
                rec.eventID = eventID;
                rec.region = region;
                rec.genie_class = aux.genie.genieClass;
                rec.in_lead_block = aux.genie.inLeadBlock ? 1 : 0;
                rec.primary_valid = aux.genie.primaryValid ? 1 : 0;
                rec.confirmed = aux.genie.confirmed ? 1 : 0;
                rec.flags = fl;
                rec.truth_pdg = aux.genie.pdg;
                rec.truth_bin30_m12 = aux.genie.bin30M12;
                rec.truth_bin30_p12 = aux.genie.bin30P12;
                rec.incoming_px_mev = static_cast<float>(aux.genie.pxMeV);
                rec.incoming_py_mev = static_cast<float>(aux.genie.pyMeV);
                rec.incoming_pz_mev = static_cast<float>(aux.genie.pzMeV);
                rec.truth_E_gev = static_cast<float>(aux.genie.truthEGeV);
                rec.truth_pz_mu_gev = static_cast<float>(aux.genie.truthPzMuGeV);
                rec.truth_y_inel = static_cast<float>(aux.genie.truthYInel);
                rec.truth_x_mm = static_cast<float>(aux.genie.xMm);
                rec.truth_y_mm = static_cast<float>(aux.genie.yMm);
                rec.truth_z_mm = static_cast<float>(aux.genie.zMm);
                rec.truth_r_mm = static_cast<float>(aux.genie.rMm);
                rec.crossing_angle_urad = static_cast<float>(aux.genie.crossingAngleUrad);
                rec.pz0_gev = static_cast<float>(tk.leadPz0GeV);
                rec.p0_gev = static_cast<float>(tk.leadP0GeV);
                rec.lead_q = static_cast<float>(tk.leadCharge);
                rec.theta_mrad = static_cast<float>(theta);
                rec.r_max = static_cast<float>(rMax);
                rec.r_ift = static_cast<float>(rIFT);
                rec.r_vn = static_cast<float>(rVN);
                rec.chi2_ndf = static_cast<float>(tk.leadChi2NDF);
                rec.x_vn_mm = static_cast<float>(tk.x[0]);
                rec.y_vn_mm = static_cast<float>(tk.y[0]);
                rec.x_v1_mm = static_cast<float>(tk.x[1]);
                rec.y_v1_mm = static_cast<float>(tk.y[1]);
                rec.v20_q = aux.veto20Charge;
                rec.v21_q = aux.veto21Charge;
                rec.tim_q_match = (tk.y[3] > 20.0) ? aux.timingTopCharge
                    : ((tk.y[3] < -20.0) ? aux.timingBottomCharge
                                           : (aux.timingTopCharge + aux.timingBottomCharge));
                rec.ps0_q = ps0Eff;
                rec.ps1_q = ps1Eff;
                rec.q0_raw = static_cast<float>(raw[iVN0].rawCharge);
                rec.q1_raw = static_cast<float>(raw[iVN1].rawCharge);
                rec.q0_red = recQ0Red;
                rec.q1_red = recQ1Red;
                rec.w0 = static_cast<float>(raw[iVN0].width);
                rec.w1 = static_cast<float>(raw[iVN1].width);
                rec.dt0 = static_cast<float>(dt0);
                rec.dt1 = static_cast<float>(dt1);
                rec.sig_dt0 = static_cast<float>(sig0);
                rec.sig_dt1 = static_cast<float>(sig1);
                rec.dt0_unsmeared = static_cast<float>(dt0Unsm);
                rec.dt1_unsmeared = static_cast<float>(dt1Unsm);
                rec.dt0_cone75 = static_cast<float>(dt0Cone);
                rec.dt1_cone75 = static_cast<float>(dt1Cone);
                rec.sig_dt0_cone75 = static_cast<float>(sig0Cone);
                rec.sig_dt1_cone75 = static_cast<float>(sig1Cone);
                rec.u0 = static_cast<float>(u0);
                rec.u1 = static_cast<float>(u1);
                rec.pull0 = static_cast<float>(pull0Val);
                rec.pull1 = static_cast<float>(pull1Val);
                rec.zu0 = static_cast<float>(zu0Val);
                rec.zu1 = static_cast<float>(zu1Val);
                rec.t0_down = down.valid ? static_cast<float>(down.t0Ns) : kNaNF;
                rec.sig_t0_down = down.valid ? static_cast<float>(down.sigmaT0Ns) : kNaNF;
                rec.chi2_ndof_down = static_cast<float>(c2nd);
                rec.dchi2_back = back.valid ? static_cast<float>(back.deltaChi2Back) : kNaNF;
                rec.z_comb = back.valid ? static_cast<float>(back.zComb) : kNaNF;
                rec.z_misalign = static_cast<float>(deterministicStdNormal(run, eventID, 0xd1cefa3411223344ULL));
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
                rec.vn0_status = aux.vn0Status;
                rec.vn1_status = aux.vn1Status;
                rec.vn0_sat = eval0.saturated ? 1 : 0;
                rec.vn1_sat = eval1.saturated ? 1 : 0;
                rec.v2_sat_flag = v2SatFlag ? 1 : 0;
                rec.unwrap_anomaly = diag.unwrap_anomaly;
                rec.x_ml = aux.xMl;
                slotMc[slot].push_back(rec);
            },
            {"run", "_eventID_u64", "_bcid_i32", "distanceToCollidingBCID", "distanceToInboundB1",
             "distanceToUnpairedB1", "distanceToUnpairedB2", "inputBits",
             "longTracks", "_tk", "_raw", "_aux"});

        for (unsigned int s = 0; s < nSlots; ++s) {
            for (const auto& [r, ps] : slotPre[s]) {
                auto& dst = mergedRuns[r];
                if (!dst.initialized) dst.init(r, isMC, effectiveHasRedQ);
                dst.nTotal += ps.nTotal;
                dst.nGrlFail += ps.nGrlFail;
                dst.nNoOffsets += ps.nNoOffsets;
                dst.nColliding += ps.nColliding;
                dst.nBeam1 += ps.nBeam1;
                dst.nUnpaired += ps.nUnpaired;
                dst.nEmpty += ps.nEmpty;
                dst.nAccDenomBeam1 += ps.nAccDenomBeam1;
                dst.nAccDenomUnpaired += ps.nAccDenomUnpaired;
                dst.nAccDenomEmpty += ps.nAccDenomEmpty;
                dst.nFidBox += ps.nFidBox;
                dst.nFidLead += ps.nFidLead;
            }
            for (const auto& [r, stItem] : slotRuns[s]) mergedRuns[r].mergeFrom(stItem);
            for (const auto& [p, gItem] : slotGrids[s]) mergedGrids[p].mergeFrom(gItem);
            for (const auto& [r, thItem] : slotTruth[s]) mergedTruth[r].mergeFrom(thItem);
            mergedBkg.insert(mergedBkg.end(), slotBkg[s].begin(), slotBkg[s].end());
            mergedMc.insert(mergedMc.end(), slotMc[s].begin(), slotMc[s].end());
        }
    }

    const uint64_t missingAuxCount = nMissingAux.load();
    if (missingAuxCount > 0) {
        WARNING("Unblinded missing aux reduced charge for ", missingAuxCount,
                " longTracks>0 events (fail-closed zoneA=false, qRed=-99999; first: ", firstMissingAuxMsg, ")");
        if (strictAux) {
            throw std::runtime_error("Missing aux reduced-charge rows for unblinded longTracks>0 events (--strict-aux).");
        }
    }

    uint64_t totEvents = 0, totBlinded = 0, totSrZaRed = 0, totSrZaEra = 0;
    for (const auto& [r, stItem] : mergedRuns) {
        totEvents += stItem.nTotal;
        totBlinded += stItem.nBlinded;
        totSrZaRed += stItem.nSrZoneARed30;
        totSrZaEra += stItem.nSrZoneAEra;
    }

    writeOutput(outputPath, isGenie, mergedRuns, mergedGrids, mergedTruth, mergedBkg, mergedMc);

    const double wallS = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    INFO("Completed T5 scan (", mode, "): files=", files.size(), " (skipped_empty=", nSkippedEmpty,
         "), aux_rows=", auxTable.size(), ", missing_aux=", missingAuxCount,
         ", total_events=", totEvents, ", blinded_sr_zoneb_skipped=", totBlinded,
         ", sr_za_era=", totSrZaEra, ", bkg_recs=", mergedBkg.size(), ", mc_recs=", mergedMc.size(),
         ", wall=", wallS, " s (", (wallS > 0 ? totEvents / wallS / 1e6 : 0.0), " Mevt/s)");

    if (!summaryJsonPath.empty()) {
        json sj;
        sj["mode"] = mode;
        sj["threads"] = threads;
        sj["n_slots"] = nSlots;
        sj["n_files"] = files.size();
        sj["n_skipped_empty"] = nSkippedEmpty;
        sj["n_aux_files"] = auxFiles.size();
        sj["n_aux_rows"] = auxTable.size();
        sj["n_missing_aux"] = missingAuxCount;
        sj["n_total"] = totEvents;
        sj["n_blinded_sr_zoneb_skipped"] = totBlinded;
        sj["n_sr_zonea_red30"] = totSrZaRed;
        sj["n_sr_zonea_era"] = totSrZaEra;
        sj["n_bkg_records"] = mergedBkg.size();
        sj["n_mc_records"] = mergedMc.size();
        sj["wall_s"] = wallS;
        sj["mevt_per_s"] = (wallS > 0 ? totEvents / wallS / 1e6 : 0.0);
        std::ofstream ofs(summaryJsonPath);
        ofs << sj.dump(2) << "\n";
    }
    return 0;
}
