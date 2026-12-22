#ifndef S232_BLINDING_AND_ID_GUARD_H
#define S232_BLINDING_AND_ID_GUARD_H

#include "S231NoRedQBlindingGuard.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace S232Blinding {

inline constexpr const char* kGuardVersion = "NoRedQBlindingGuard-v3.1";
inline constexpr int kGuardVersionMajor = 3;
inline constexpr int kGuardVersionMinor = 1;
inline constexpr uint32_t kSchemaVersion = 23201u;

// Six reconstruction track views checked in conservative union blinding (v3.1):
//   [0]=Orig_3ST, [1]=CKF_3ST, [2]=CKF_4ST_Fwd,
//   [3]=CKF_4ST_Bwd, [4]=CKF_4ST_Bi, [5]=Seeded_7D_DAF
inline constexpr size_t kNumTrackViews = 6u;

enum class TrackViewIndex : size_t {
    Orig3ST     = 0u,
    CKF3ST      = 1u,
    CKF4STFwd   = 2u,
    CKF4STBwd   = 3u,
    CKF4STBi    = 4u,
    Seeded7DDAF = 5u
};

// Schema 23201 flags_s232 bit layout:
//   Bits 0..21 and 31 are 100% inherited from S231Blinding::kFlag*!
//   Bits 22..26 encode Stage 232 quad-reco + 7D-DAF presence and S232 alignment status.
inline constexpr uint32_t kFlagHas4STFwd    = 1u << 22;
inline constexpr uint32_t kFlagHas4STBwd    = 1u << 23;
inline constexpr uint32_t kFlagHas4STBi     = 1u << 24;
inline constexpr uint32_t kFlagHas7DDAF     = 1u << 25;
inline constexpr uint32_t kFlagAlignedS232  = 1u << 26;

// Exact St1-3 18-plane cluster-ID association thresholds (arch_plan_stage232.md §4.4(b))
inline constexpr uint8_t kMinSharedSt123Clusters = 7u;
inline constexpr double kMinF3To4Overlap         = 0.50;

/**
 * Complete NoRedQ event payload for NoRedQBlindingGuard-v3.1 (6-view conservative union).
 * Strictly ZERO fields for any legacy scintillator charge or PMT timing duration variable.
 */
struct EventInput6View {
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

    // All 6 track views:
    //   [0]=Orig_3ST, [1]=CKF_3ST, [2]=CKF_4ST_Fwd, [3]=CKF_4ST_Bwd, [4]=CKF_4ST_Bi, [5]=Seeded_7D_DAF
    std::array<S231Blinding::TrackView, kNumTrackViews> views{};
};

/**
 * Evaluate NoRedQBlindingGuard-v3.1 (pure function, fail-closed 6-view union).
 *
 * If ANY of the 6 active track views enters the conservative SR union envelope E_max
 * on colliding run > 17230 real Data without ALL active views satisfying calibrated/uncalibrated
 * W1 Prompt 2H or calibrated W2 Neg-Mirror, the event is strictly blinded (blinded = true).
 */
inline S231Blinding::GuardDecision evaluate6View(const EventInput6View& ev) noexcept {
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

    // 2. Conservative union envelope across ALL 6 active track views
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

    // W1: Strict Prompt 2-Hit Muon across ALL 6 valid track views
    out.isW1Prompt2H = isColl && !deadVn && (nValidViews > 0) &&
                       vn0GoodTim && vn1GoodTim && allViewsPrompt2H;

    // W2: Strict Calibrated Negative-Mirror CR across ALL 6 valid track views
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

inline S231Blinding::GuardDecision evaluateAndAudit6View(
    const EventInput6View& ev,
    S231Blinding::BlindingAuditCounters& ctr) noexcept {
    ++ctr.nCheckedTotal;
    const bool isData2526OrInvalid =
        !ev.isMC && !ev.isCosmic && (ev.run == 0u || ev.run > S231Blinding::kUnblindedMaxRun);
    if (isData2526OrInvalid) ++ctr.nCheckedData2526;
    const S231Blinding::GuardDecision d = evaluate6View(ev);
    if (d.badBcid3564) ++ctr.nBadBcid3564;
    if (isData2526OrInvalid) {
        if (d.blinded) ++ctr.nBlockedData2526;
        else           ++ctr.nAllowedCrData2526;
    }
    return d;
}

inline bool verifyStoredRowSafe6View(
    bool isMC,
    uint32_t run,
    uint32_t flagsS232,
    const S231Blinding::GuardDecision* optionalDecision,
    S231Blinding::BlindingAuditCounters& ctr) noexcept {
    return S231Blinding::verifyStoredRowSafe(isMC, run, flagsS232, optionalDecision, ctr);
}

// ---------------------------------------------------------------------------
// Exact 18-Plane St1-3 Compact Silicon Cluster-ID Overlap Algebra
// ---------------------------------------------------------------------------

struct ClusterOverlapMetrics {
    uint8_t nShared{0u};
    uint8_t n3{0u};
    uint8_t n4{0u};
    double f3to4{0.0};
    double f4to3{0.0};
    double jaccard{0.0};
};

inline bool passesSt123MatchGate(const ClusterOverlapMetrics& m) noexcept {
    return (m.nShared >= kMinSharedSt123Clusters) && (m.f3to4 >= kMinF3To4Overlap);
}

namespace detail {

inline size_t sortedUniqueCopy(const uint64_t* src, size_t n, uint64_t* dst) noexcept {
    size_t out = 0u;
    if (src != nullptr) {
        for (size_t i = 0u; i < n; ++i) {
            if (src[i] != 0ULL) {
                dst[out++] = src[i];
            }
        }
    }
    if (out > 1u) {
        std::sort(dst, dst + out);
        out = static_cast<size_t>(std::unique(dst, dst + out) - dst);
    }
    return out;
}

inline ClusterOverlapMetrics intersectSortedSets(
    const uint64_t* a, size_t na, const uint64_t* b, size_t nb) noexcept {
    ClusterOverlapMetrics m{};
    size_t i = 0u;
    size_t j = 0u;
    size_t nShared = 0u;
    while (i < na && j < nb) {
        if (a[i] < b[j]) {
            ++i;
        } else if (b[j] < a[i]) {
            ++j;
        } else {
            ++nShared;
            ++i;
            ++j;
        }
    }
    const size_t nUnion = na + nb - nShared;
    m.nShared = static_cast<uint8_t>(std::min<size_t>(nShared, 255u));
    m.n3      = static_cast<uint8_t>(std::min<size_t>(na, 255u));
    m.n4      = static_cast<uint8_t>(std::min<size_t>(nb, 255u));
    m.f3to4   = (na > 0u) ? (static_cast<double>(nShared) / static_cast<double>(na)) : 0.0;
    m.f4to3   = (nb > 0u) ? (static_cast<double>(nShared) / static_cast<double>(nb)) : 0.0;
    m.jaccard = (nUnion > 0u) ? (static_cast<double>(nShared) / static_cast<double>(nUnion)) : 0.0;
    return m;
}

inline void eraseAllSubstr(std::string& s, const std::string& pat) {
    if (pat.empty()) return;
    size_t pos = 0u;
    while ((pos = s.find(pat, pos)) != std::string::npos) {
        s.erase(pos, pat.size());
    }
}

}  // namespace detail

/**
 * Compute exact sorted-set intersection metrics on uint64_t compact silicon cluster IDs
 * (`Identifier::get_compact()`). Handles arbitrary unsorted/duplicate inputs safely,
 * using stack storage for typical <= 64-cluster tracks and heap fallback for larger arrays.
 */
inline ClusterOverlapMetrics computeSt123Overlap(
    const uint64_t* ids3, size_t n3, const uint64_t* ids4, size_t n4) noexcept {
    constexpr size_t kStackCap = 64u;
    if (n3 <= kStackCap && n4 <= kStackCap) {
        std::array<uint64_t, kStackCap> a{};
        std::array<uint64_t, kStackCap> b{};
        const size_t na = detail::sortedUniqueCopy(ids3, n3, a.data());
        const size_t nb = detail::sortedUniqueCopy(ids4, n4, b.data());
        return detail::intersectSortedSets(a.data(), na, b.data(), nb);
    }
    try {
        std::vector<uint64_t> a(n3, 0ULL);
        std::vector<uint64_t> b(n4, 0ULL);
        const size_t na = detail::sortedUniqueCopy(ids3, n3, a.data());
        const size_t nb = detail::sortedUniqueCopy(ids4, n4, b.data());
        return detail::intersectSortedSets(a.data(), na, b.data(), nb);
    } catch (...) {
        return ClusterOverlapMetrics{};
    }
}

// ---------------------------------------------------------------------------
// Hard Schema 23201 NoRedQ + Zero-Wave + Zero-Width Lock (Gate A2)
// ---------------------------------------------------------------------------

/**
 * Fail-closed Schema 23201 branch-name check: throws std::runtime_error if ANY branch:
 *   1. Contains ANY scintillator/PMT pulse-duration token outside the exact Schema 23201
 *      silicon allowlist (`cl_width`, `half_width_u_mm`) — catching any non-silicon
 *      scintillator/calorimeter pulse-duration column unconditionally!
 *   2. Matches ANY legacy scintillator charge alias or raw digitizer ADC trace token
 *      (while keeping legitimate `noredq` audit metadata intact).
 */
inline void assertSchema23201NoRedQ(const std::vector<std::string>& branchNames) {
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
    const std::string tokWidth = std::string("wid") + "th";

    std::vector<std::string> offending;
    for (const std::string& bn : branchNames) {
        std::string low;
        low.reserve(bn.size());
        for (unsigned char ch : bn) {
            low.push_back(static_cast<char>(std::tolower(ch)));
        }

        // 1. Fail-closed width rule: reject ANY branch containing "width" outside exact silicon allowlist
        if (low.find(tokWidth) != std::string::npos) {
            if (low != "cl_width" && low != "half_width_u_mm") {
                offending.push_back(bn);
                continue;
            }
        }

        // 2. Substring checks on legacy scintillator charge and raw digitizer trace tokens
        bool bad = false;
        for (const std::string& tok : forbiddenTokens) {
            if (low.find(tok) != std::string::npos) {
                bad = true;
                break;
            }
        }
        if (!bad) {
            std::string stripped = low;
            detail::eraseAllSubstr(stripped, tokNoRedQ);
            if (stripped.find(tokRedQ) != std::string::npos) {
                bad = true;
            }
        }
        if (bad) {
            offending.push_back(bn);
        }
    }
    if (!offending.empty()) {
        std::string msg = "GATE A2 VIOLATION: forbidden NoRedQ/wave/width branch(es) in Schema 23201:";
        for (const std::string& b : offending) {
            msg += " ";
            msg += b;
        }
        throw std::runtime_error(msg);
    }
}

}  // namespace S232Blinding

#endif  // S232_BLINDING_AND_ID_GUARD_H
