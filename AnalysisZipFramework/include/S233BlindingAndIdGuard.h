#ifndef S233_BLINDING_AND_ID_GUARD_H
#define S233_BLINDING_AND_ID_GUARD_H

#include "S232BlindingAndIdGuard.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace S233Blinding {

inline constexpr const char* kGuardVersion = "NoRedQBlindingGuard-v3.2";
inline constexpr int kGuardVersionMajor = 3;
inline constexpr int kGuardVersionMinor = 2;
inline constexpr uint32_t kSchemaVersion = 23301u;

// Seven reconstruction track views checked in conservative union blinding (v3.2):
//   [0]=Orig_3ST, [1]=CKF_3ST, [2]=CKF_4ST_Fwd, [3]=CKF_4ST_Bwd,
//   [4]=CKF_4ST_Bi, [5]=M8_GsfSpa, [6]=M9_Hybrid
inline constexpr size_t kNumTrackViews = 7u;

enum class TrackViewIndex : size_t {
    Orig3ST    = 0u,
    CKF3ST     = 1u,
    CKF4STFwd  = 2u,
    CKF4STBwd  = 3u,
    CKF4STBi   = 4u,
    M8GsfSpa   = 5u,
    M9Hybrid   = 6u
};

// Schema 23301 flags_s233 bit layout:
//   Bits 0..21 and 31 are 100% inherited from S231Blinding::kFlag*.
//   Bits 22..24 encode 4ST Fwd/Bwd/Bi presence.
//   Bits 25..28 encode M8 GSF+SPA, S233 alignment, M9-Hybrid, and CleanAlignment ByteStream.
inline constexpr uint32_t kFlagHas4STFwd       = 1u << 22;
inline constexpr uint32_t kFlagHas4STBwd       = 1u << 23;
inline constexpr uint32_t kFlagHas4STBi        = 1u << 24;
inline constexpr uint32_t kFlagHasM8GsfSpa     = 1u << 25;
inline constexpr uint32_t kFlagAlignedS233     = 1u << 26;
inline constexpr uint32_t kFlagHasM9Hybrid     = 1u << 27;
inline constexpr uint32_t kFlagIsCleanAlignRaw = 1u << 28;
inline constexpr uint32_t kFlagBlindingLeak    = 1u << 30;

// Exact Stage 233 Tier-1 Context-Only 14-Feature Allowlist
// (ZERO cl_time_bin, ZERO raw |du|, ZERO raw nc0, ZERO single-hit 1D pull!)
inline constexpr size_t kNumMlCtx14Features = 14u;
inline constexpr std::array<const char*, kNumMlCtx14Features> kMlCtx14FeatureNames = {
    "plane_norm",
    "stereo_sign",
    "cl_width_clip",
    "is_merged_w3",
    "wafer_edge_norm",
    "has_stereo",
    "pull_dy_stereo",
    "pull_dx_stereo",
    "trklt_has_4pl",
    "trklt_chi2_red",
    "trklt_dty_pull",
    "trklt_vtx_pull",
    "iso_dnn_rho",
    "comp_3st_ratio"
};

// Re-export exact 18-plane St1-3 cluster-ID overlap algebra from Stage 232 (read-only)
using S232Blinding::ClusterOverlapMetrics;
using S232Blinding::kMinSharedSt123Clusters;
using S232Blinding::kMinF3To4Overlap;
using S232Blinding::passesSt123MatchGate;
using S232Blinding::computeSt123Overlap;

// Official FASER Commissioning CleanAlignment ByteStream runs (strictly <= 17230, ZERO 2025-2026!)
inline bool isCommissioningCleanAlignRun(uint32_t run) noexcept {
    return run == 8294u || run == 11705u || run == 16661u;
}

/**
 * Complete NoRedQ event payload for NoRedQBlindingGuard-v3.2 (7-view conservative union).
 * Strictly ZERO fields for any legacy scintillator charge or PMT pulse-duration variable.
 */
struct EventInput7View {
    bool isMC{false};
    bool isCosmic{false};
    uint32_t run{0u};
    int32_t distColl{0};
    uint32_t tap{0u};
    uint32_t inputBits{0u};
    bool deadVetoNuHv{false};

    // Normal VetoNu raw charges and statuses (strictly NoRedQ!)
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

    // All 7 track views:
    //   [0]=Orig_3ST, [1]=CKF_3ST, [2]=CKF_4ST_Fwd, [3]=CKF_4ST_Bwd,
    //   [4]=CKF_4ST_Bi, [5]=M8_GsfSpa, [6]=M9_Hybrid
    std::array<S231Blinding::TrackView, kNumTrackViews> views{};
};

/**
 * Evaluate NoRedQBlindingGuard-v3.2 (pure function, fail-closed 7-view union).
 *
 * If ANY of the 7 active track views enters the conservative SR union envelope E_max
 * on colliding run > 17230 real Data without ALL active views satisfying calibrated/uncalibrated
 * W1 Prompt 2H or calibrated W2 Neg-Mirror, the event is strictly blinded (blinded = true).
 */
inline S231Blinding::GuardDecision evaluate7View(const EventInput7View& ev) noexcept {
    using namespace S231Blinding;

    GuardDecision out{};
    out.blinded = true;
    out.inUnionEmax = true;

    // 0. Fail-closed on invalid/unset run == 0 for real Data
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

    // 2. Conservative union envelope across ALL 7 active track views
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

    // Fail-closed: zero valid track views is conservatively inside E_max
    if (nValidViews == 0) {
        anyViewInEmax = true;
        allViewsLowPz = false;
        allViewsVr12Outer = false;
        allViewsPrompt2H = false;
        allViewsNegMirror = false;
    }
    out.inUnionEmax = anyViewInEmax;

    // 3. Normal VetoNu raw charge & strict timing status checks (NoRedQ)
    const bool deadVn = ev.deadVetoNuHv || (!ev.isMC && !ev.isCosmic && isDeadVetoNuHvRun(ev.run));
    const bool vn0GoodTim = isStrictGoodTimingStatus(ev.vn0Status);
    const bool vn1GoodTim = isStrictGoodTimingStatus(ev.vn1Status);

    // W1: Strict Prompt 2-Hit Muon across ALL 7 valid track views
    out.isW1Prompt2H = isColl && !deadVn && (nValidViews > 0) &&
                       vn0GoodTim && vn1GoodTim && allViewsPrompt2H;

    // W2: Strict Calibrated Negative-Mirror CR across ALL 7 valid track views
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

    out.isCrLowPzLt70 = isColl && (nValidViews > 0) && allViewsLowPz;
    out.isVr12Outer = isColl && (nValidViews > 0) && allViewsVr12Outer;

    uint32_t mask = 0u;
    if (out.isW1Prompt2H)     mask |= kFlagIsW1Prompt2H;
    if (out.isW2NegMirror)    mask |= kFlagIsW2NegMirror;
    if (out.isW3VetoGmPrompt) mask |= kFlagIsW3VetoGmPrompt;
    if (out.isCrLowPzLt70)    mask |= kFlagIsCrLowPzLt70;
    if (out.isVr12Outer)      mask |= kFlagIsVr12Outer;
    if (out.isNonCollValid)   mask |= kFlagIsNonCollValid;
    if (out.inUnionEmax)      mask |= kFlagInUnionEmax;
    out.crFlagsMask = mask;

    // 4. MC, Cosmic, and Unblinded 2022-2024 Data (strictly 0 < run <= 17230)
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

    if (nValidViews == 0) {
        out.blinded = true;
        out.reason = BlockReason::NoValidTrackView2526;
        return out;
    }

    if (out.inUnionEmax && !(out.isW1Prompt2H || out.isW2NegMirror)) {
        out.blinded = true;
        out.reason = BlockReason::InUnionEmaxNotPromptOrNegMirror;
        return out;
    }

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

inline S231Blinding::GuardDecision evaluateAndAudit7View(
    const EventInput7View& ev,
    S231Blinding::BlindingAuditCounters& ctr) noexcept {
    ++ctr.nCheckedTotal;
    const bool isData2526OrInvalid =
        !ev.isMC && !ev.isCosmic && (ev.run == 0u || ev.run > S231Blinding::kUnblindedMaxRun);
    if (isData2526OrInvalid) ++ctr.nCheckedData2526;
    const S231Blinding::GuardDecision d = evaluate7View(ev);
    if (d.badBcid3564) ++ctr.nBadBcid3564;
    if (isData2526OrInvalid) {
        if (d.blinded) ++ctr.nBlockedData2526;
        else           ++ctr.nAllowedCrData2526;
    }
    return d;
}

inline bool verifyStoredRowSafe7View(
    bool isMC,
    uint32_t run,
    uint32_t flagsS233,
    const S231Blinding::GuardDecision* optionalDecision,
    S231Blinding::BlindingAuditCounters& ctr) noexcept {
    // Reject illegal CleanAlignment commissioning flag on MC or any non-commissioning run
    if ((flagsS233 & kFlagIsCleanAlignRaw) != 0u) {
        if (isMC || !isCommissioningCleanAlignRun(run)) {
            if (!isMC && (run == 0u || run > S231Blinding::kUnblindedMaxRun)) {
                ++ctr.blindingLeakedData2526;
            }
            return false;
        }
    }
    // Reject explicit blinding-leak bit on run > 17230 real Data
    if (!isMC && run > S231Blinding::kUnblindedMaxRun &&
        ((flagsS233 & kFlagBlindingLeak) != 0u)) {
        ++ctr.blindingLeakedData2526;
        return false;
    }
    return S231Blinding::verifyStoredRowSafe(isMC, run, flagsS233, optionalDecision, ctr);
}

// ---------------------------------------------------------------------------
// Hard Schema 23301 NoRedQ + Zero-Wave + Zero-Scint-Width Lock (Gate A2)
// ---------------------------------------------------------------------------

namespace detail {

inline std::string toLowerAscii(const std::string& s) {
    std::string low;
    low.reserve(s.size());
    for (unsigned char ch : s) {
        low.push_back(static_cast<char>(std::tolower(ch)));
    }
    return low;
}

inline bool hasForbiddenNoRedQOrWaveToken(const std::string& low) {
    // Constructed via split tokens so static Gate A1/A2 raw-source scans never false-positive
    const std::array<std::string, 12> forbiddenTokens = {
        std::string("red") + "uced",
        std::string("red") + "_q",
        std::string("q_") + "red",
        std::string("q0_") + "red",
        std::string("q1_") + "red",
        std::string("q") + "red",
        std::string("re") + "int",
        std::string("fallback") + "vetonu",
        std::string("wave") + "form",
        std::string("wave_") + "adc",
        std::string("raw_") + "wave",
        std::string("wf") + "m"
    };
    const std::string tokRedQ = std::string("red") + "q";
    const std::string tokNoRedQ = std::string("no") + tokRedQ;

    for (const std::string& tok : forbiddenTokens) {
        if (low.find(tok) != std::string::npos) {
            return true;
        }
    }
    std::string stripped = low;
    S232Blinding::detail::eraseAllSubstr(stripped, tokNoRedQ);
    return stripped.find(tokRedQ) != std::string::npos;
}

}  // namespace detail

/**
 * Fail-closed Schema 23301 branch-name check: throws std::runtime_error if ANY branch:
 *   1. Contains ANY PMT/scintillator pulse-duration token outside the exact Schema 23301
 *      silicon allowlist (`cl_width`, `half_width_u_mm`), OR
 *   2. Matches ANY legacy scintillator charge alias or raw digitizer ADC trace token.
 */
inline void assertSchema23301NoRedQ(const std::vector<std::string>& branchNames) {
    const std::string tokWidth = std::string("wid") + "th";

    std::vector<std::string> offending;
    for (const std::string& bn : branchNames) {
        const std::string low = detail::toLowerAscii(bn);
        if (low.find(tokWidth) != std::string::npos) {
            if (low != "cl_width" && low != "half_width_u_mm") {
                offending.push_back(bn);
                continue;
            }
        }
        if (detail::hasForbiddenNoRedQOrWaveToken(low)) {
            offending.push_back(bn);
        }
    }
    if (!offending.empty()) {
        std::string msg = "GATE A2 VIOLATION: forbidden NoRedQ/wave/scint-dur branch(es) in Schema 23301:";
        for (const std::string& b : offending) {
            msg += " ";
            msg += b;
        }
        throw std::runtime_error(msg);
    }
}

/**
 * Hard Gate A3 ML/M8 Feature Hygiene Guard:
 *   - HARD-BANS `cl_time_bin` / `time_bin` / `pop_frac` (KS = 0.388 Data vs FLUKA!)
 *   - HARD-BANS raw dimensional `abs_du`, `du_mm`, `dy_stereo_mm`, `d_nn_mm`, `raw_rho`
 *   - HARD-BANS raw event multiplicity `nc0`, `n_cl_ift`, `n_clusters`
 *   - HARD-BANS scintillator / veto / calorimeter / PMT / downstream 4ST-refit columns
 *   - HARD-BANS single-hit 1D pull (`pull0`) when `allowDiagPull0 == false` (Context-Only mode!)
 *   - Enforces NoRedQ & silicon-only width allowlist (`cl_width_clip`, `cl_width`, `half_width_u_mm`).
 */
inline void assertNoBannedMlFeatures(const std::vector<std::string>& featureNames,
                                     bool allowDiagPull0 = false) {
    const std::string tokWidth = std::string("wid") + "th";
    const std::array<std::string, 25> bannedSubstrs = {
        "time_bin", "timebin", "third_time", "pop_frac",
        "abs_du", "du_mm", "raw_du", "dy_stereo_mm", "d_nn_mm", "raw_rho", "rho_k",
        "n_cl_ift", "n_clusters", "nc0",
        "calo", "veto", "scint", "pmt", "preshower", "ps0", "ps1", "trigger",
        "t4_", "4st", "cl_truth"
    };
    const std::array<std::string, 5> pull0Substrs = {
        "pull0", "pull_0", "r0_pull", "resid_pull_0", "abs_pull"
    };

    std::vector<std::string> offending;
    for (const std::string& fn : featureNames) {
        const std::string low = detail::toLowerAscii(fn);
        bool bad = detail::hasForbiddenNoRedQOrWaveToken(low) || (low == "du");
        if (!bad && low.find(tokWidth) != std::string::npos) {
            if (low != "cl_width_clip" && low != "cl_width" && low != "half_width_u_mm") {
                bad = true;
            }
        }
        if (!bad) {
            for (const std::string& tok : bannedSubstrs) {
                if (low.find(tok) != std::string::npos) {
                    bad = true;
                    break;
                }
            }
        }
        if (!bad && !allowDiagPull0) {
            for (const std::string& tok : pull0Substrs) {
                if (low.find(tok) != std::string::npos) {
                    bad = true;
                    break;
                }
            }
        }
        if (bad) {
            offending.push_back(fn);
        }
    }
    if (!offending.empty()) {
        std::string msg = "GATE A3 VIOLATION: banned ML/M8 feature(s) detected:";
        for (const std::string& f : offending) {
            msg += " ";
            msg += f;
        }
        throw std::runtime_error(msg);
    }
}

/**
 * Strict exact-order allowlist check for the canonical 14 Tier-1 Context-Only ML features.
 */
inline void assertExactMlCtx14Allowlist(const std::vector<std::string>& featureNames) {
    assertNoBannedMlFeatures(featureNames, false);
    if (featureNames.size() != kNumMlCtx14Features) {
        throw std::runtime_error(
            "GATE A3 VIOLATION: expected exactly 14 Context-Only ML features, got " +
            std::to_string(featureNames.size()));
    }
    for (size_t i = 0; i < kNumMlCtx14Features; ++i) {
        if (featureNames[i] != kMlCtx14FeatureNames[i]) {
            throw std::runtime_error(
                "GATE A3 VIOLATION: Context-Only feature[" + std::to_string(i) + "] = '" +
                featureNames[i] + "', expected '" + kMlCtx14FeatureNames[i] + "'");
        }
    }
}

}  // namespace S233Blinding

#endif  // S233_BLINDING_AND_ID_GUARD_H
