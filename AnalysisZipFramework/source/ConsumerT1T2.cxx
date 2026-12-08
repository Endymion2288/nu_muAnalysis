#include "UnifiedConsumers.h"

#include "MessageService.hpp"

#include <TDirectory.h>
#include <TFile.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TProfile.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace UnifiedTiming {

namespace {

using json = nlohmann::json;
using TimingCalib::DownstreamMode;
using TimingCalib::TimingCalibrator;
using TimingCalib::TimingChannel;
using TimingCalib::kHalfClockPeriodNs;
using TimingCalib::kLhcClockPeriodNs;
using TimingCalib::kMaxAnchorStationMismatchNs;
using TimingCalib::kMaxDig2ShiftNs;
using TimingCalib::kMaxUnwrapResidualNs;
using TimingCalib::kNumChannels;
using TimingCalib::kNumStations;

// ═════════════════════════════════════════════════════════════════════════════
// CONSUMER T1 — Exact 100% Schema-Compatible Pass 1 + Pass 2 Implementation
// ═════════════════════════════════════════════════════════════════════════════

struct T1RunOffsets {
    std::string period;
    std::array<bool, kNumChannels> hasBcidRef{};
    std::array<double, kNumChannels> tRefBcid{};
    std::array<bool, kNumChannels> hasTrigRef{};
    std::array<double, kNumChannels> tTrigRelRef{};
};

std::unordered_map<int, T1RunOffsets> loadT1RunOffsets(const std::string& path) {
    std::unordered_map<int, T1RunOffsets> out;
    if (path.empty() || !std::filesystem::exists(path)) return out;
    std::ifstream ifs(path);
    if (!ifs.is_open()) throw std::runtime_error("Cannot open ref offsets JSON: " + path);
    const json root = json::parse(ifs);
    const auto& meta = TimingCalibrator::channelMetadata();
    if (!root.contains("runs")) return out;
    const auto& runs = root.at("runs");
    for (auto it = runs.begin(); it != runs.end(); ++it) {
        const int run = std::stoi(it.key());
        const auto& rObj = it.value();
        T1RunOffsets ro;
        ro.period = rObj.value("period", TimingCalibrator::periodForDataRun(run));
        const auto& chs = rObj.at("channels");
        for (int c = 0; c < kNumChannels; ++c) {
            const char* cname = meta[c].name;
            if (!chs.contains(cname)) continue;
            const auto& cObj = chs.at(cname);
            if (cObj.contains("t_ref_bcid") && !cObj.at("t_ref_bcid").is_null()) {
                ro.hasBcidRef[c] = true;
                ro.tRefBcid[c] = cObj.at("t_ref_bcid").get<double>();
            }
            if (cObj.contains("t_trig_rel_ref") && !cObj.at("t_trig_rel_ref").is_null()) {
                ro.hasTrigRef[c] = true;
                ro.tTrigRelRef[c] = cObj.at("t_trig_rel_ref").get<double>();
            }
        }
        out.emplace(run, std::move(ro));
    }
    return out;
}

std::pair<double, double> t1PeriodPrescaleProbs(const std::string& period) {
    if (period == "2022") return {0.0025, 0.0125};
    if (period == "2023") return {0.0030, 0.0150};
    if (period == "2024_preCaloNu") return {0.0008, 0.0040};
    if (period == "2024_CaloNu") return {0.0004, 0.0020};
    if (period == "2024_postCaloNu") return {0.0025, 0.0125};
    if (period == "2025") return {0.0005, 0.0025};
    return {0.0018, 0.0090};
}

struct T1Pass1RunData {
    bool initialized{false};
    int run{0};
    uint64_t nTotal{0};
    uint64_t nGrlFail{0};
    uint64_t nNonColliding{0};
    uint64_t nBlinded{0};
    uint64_t nSingleMuon{0};
    bool hasVeto11{false};
    bool hasPreshower23{false};
    bool hasMuon{false};
    uint64_t nV20RefEvents{0};
    uint64_t nV10RefEvents{0};

    std::array<uint64_t, kNumChannels> chNGood{};
    std::array<uint64_t, kNumChannels> chNSt512{};
    std::array<uint64_t, kNumChannels> chNSt16{};
    std::array<uint64_t, kNumChannels> chNSt4{};
    std::array<uint64_t, kNumChannels> chNBcidR50{};
    std::array<uint64_t, kNumChannels> chNBcidAll{};
    std::array<uint64_t, kNumChannels> chNDtrigV20{};
    std::array<uint64_t, kNumChannels> chNDtrigV10{};

    std::array<FastHist1D, kNumChannels> hBcidR50;
    std::array<FastHist1D, kNumChannels> hBcidAll;
    std::array<FastHist1D, kNumChannels> hDtrigV20;
    std::array<FastHist1D, kNumChannels> hDtrigV10;
    std::array<FastHist1D, kNumChannels> hDtrigDig1St0;
    std::array<FastHist1D, kNumChannels> hDtrigDig1St512;
    std::array<FastHist1D, kNumChannels> hDlocDig1St0;
    std::array<FastHist1D, kNumChannels> hDlocDig1St512;
    std::array<FastHist1D, kNumChannels> hRawCharge;
    FastHist1D hDtrigT23T01;

    void init(int runNum) {
        if (initialized) return;
        initialized = true;
        run = runNum;
        for (int c = 0; c < kNumChannels; ++c) {
            hBcidR50[c].init(500, 0.0, kLhcClockPeriodNs);
            hBcidAll[c].init(500, 0.0, kLhcClockPeriodNs);
            hDtrigV20[c].init(5000, -250.0, 250.0);
            hDtrigV10[c].init(5000, -250.0, 250.0);
            hDtrigDig1St0[c].init(5000, -250.0, 250.0);
            hDtrigDig1St512[c].init(5000, -250.0, 250.0);
            hDlocDig1St0[c].init(5000, -250.0, 250.0);
            hDlocDig1St512[c].init(5000, -250.0, 250.0);
            const bool isPs = (c >= static_cast<int>(TimingChannel::Preshower0) &&
                               c <= static_cast<int>(TimingChannel::Preshower3));
            hRawCharge[c].init(400, 0.0, isPs ? 20.0 : 400.0);
        }
        hDtrigT23T01.init(1200, -60.0, 60.0);
    }

    void mergeFrom(const T1Pass1RunData& o) {
        if (!initialized) init(o.run);
        nTotal += o.nTotal;
        nGrlFail += o.nGrlFail;
        nNonColliding += o.nNonColliding;
        nBlinded += o.nBlinded;
        nSingleMuon += o.nSingleMuon;
        hasVeto11 = hasVeto11 || o.hasVeto11;
        hasPreshower23 = hasPreshower23 || o.hasPreshower23;
        hasMuon = hasMuon || o.hasMuon;
        nV20RefEvents += o.nV20RefEvents;
        nV10RefEvents += o.nV10RefEvents;
        for (int c = 0; c < kNumChannels; ++c) {
            chNGood[c] += o.chNGood[c];
            chNSt512[c] += o.chNSt512[c];
            chNSt16[c] += o.chNSt16[c];
            chNSt4[c] += o.chNSt4[c];
            chNBcidR50[c] += o.chNBcidR50[c];
            chNBcidAll[c] += o.chNBcidAll[c];
            chNDtrigV20[c] += o.chNDtrigV20[c];
            chNDtrigV10[c] += o.chNDtrigV10[c];
            hBcidR50[c].addFrom(o.hBcidR50[c]);
            hBcidAll[c].addFrom(o.hBcidAll[c]);
            hDtrigV20[c].addFrom(o.hDtrigV20[c]);
            hDtrigV10[c].addFrom(o.hDtrigV10[c]);
            hDtrigDig1St0[c].addFrom(o.hDtrigDig1St0[c]);
            hDtrigDig1St512[c].addFrom(o.hDtrigDig1St512[c]);
            hDlocDig1St0[c].addFrom(o.hDlocDig1St0[c]);
            hDlocDig1St512[c].addFrom(o.hDlocDig1St512[c]);
            hRawCharge[c].addFrom(o.hRawCharge[c]);
        }
        hDtrigT23T01.addFrom(o.hDtrigT23T01);
    }
};

struct T1Pass2RunData {
    bool initialized{false};
    int run{0};
    uint64_t nTotal{0};
    uint64_t nGrlFail{0};
    uint64_t nNonColliding{0};
    uint64_t nBlinded{0};
    uint64_t nClean1Trk{0};
    uint64_t nClean2Trk{0};
    uint64_t nClean3Trk{0};
    uint64_t nAnchorReassigned{0};
    uint64_t nUnwrapInterStationAnomaly{0};
    uint64_t nDig2ShiftAnomaly{0};
    uint64_t nSuspect16NsShift{0};
    std::array<uint64_t, kNumChannels> chNUnwrapPass{};
    std::array<uint64_t, kNumChannels> chNUnwrapFail{};
    std::array<uint64_t, kNumChannels> anchorCounts{};
    std::array<FastHist1D, kNumChannels> hRUnwrap;

    void init(int runNum) {
        if (initialized) return;
        initialized = true;
        run = runNum;
        for (int c = 0; c < kNumChannels; ++c) {
            hRUnwrap[c].init(125, 0.0, kHalfClockPeriodNs);
        }
    }

    void mergeFrom(const T1Pass2RunData& o) {
        if (!initialized) init(o.run);
        nTotal += o.nTotal;
        nGrlFail += o.nGrlFail;
        nNonColliding += o.nNonColliding;
        nBlinded += o.nBlinded;
        nClean1Trk += o.nClean1Trk;
        nClean2Trk += o.nClean2Trk;
        nClean3Trk += o.nClean3Trk;
        nAnchorReassigned += o.nAnchorReassigned;
        nUnwrapInterStationAnomaly += o.nUnwrapInterStationAnomaly;
        nDig2ShiftAnomaly += o.nDig2ShiftAnomaly;
        nSuspect16NsShift += o.nSuspect16NsShift;
        for (int c = 0; c < kNumChannels; ++c) {
            chNUnwrapPass[c] += o.chNUnwrapPass[c];
            chNUnwrapFail[c] += o.chNUnwrapFail[c];
            anchorCounts[c] += o.anchorCounts[c];
            hRUnwrap[c].addFrom(o.hRUnwrap[c]);
        }
    }
};

struct T1CompactCalibRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t is_cat0{0};
    uint8_t is_cat1{0};
    uint8_t is_cat2{0};
    uint8_t is_cat3{0};
    float w0{1.0f};
    float w1{1.0f};
    float w2{1.0f};
    int32_t anchor_ch{-1};
    uint16_t valid_mask{0};
    uint16_t above_mip_mask{0};
    uint16_t unwrap_fail_mask{0};
    uint16_t dig2_mask{0};
    uint8_t unwrap_anomaly_flags{0};
    int32_t n_long_tracks{0};
    float pz0_lead_gev{0.0f};
    float pz0_sub_gev{0.0f};
    float d12_trig_mm{0.0f};
    float d12_vn_mm{0.0f};
    float d12_ps1_mm{0.0f};
    float trk_x[8]{};
    float trk_y[8]{};
    float sub_x_trig{0.0f};
    float sub_y_trig{0.0f};
    float sub_x_vn{0.0f};
    float sub_y_vn{0.0f};
    float t2[kNumChannels]{};
    float q_raw[kNumChannels]{};
    float r_unwrap[kNumChannels]{};
    float Timing0_bcidtime{kNaNF};
    float Timing1_bcidtime{kNaNF};
    float Timing2_bcidtime{kNaNF};
    float Timing3_bcidtime{kNaNF};
    int32_t Timing0_status{-1};
    int32_t Timing1_status{-1};
    int32_t Timing2_status{-1};
    int32_t Timing3_status{-1};
    float x_at_Timing{kNaNF};
};

void runStep12UnwrapT1(const RawInputArray& raw,
                       const T1RunOffsets& ro,
                       T1Pass2RunData& rd,
                       bool is1TrkClean,
                       const std::array<bool, 8>& validPos,
                       int& ancOut,
                       uint16_t& validMaskOut,
                       uint16_t& aboveMipMaskOut,
                       uint16_t& unwrapFailMaskOut,
                       uint16_t& dig2MaskOut,
                       uint8_t& unwrapAnomalyFlagsOut,
                       std::array<float, kNumChannels>& t2Arr,
                       std::array<float, kNumChannels>& qRawArr,
                       std::array<float, kNumChannels>& rUnwrapArr) {
    const auto& meta = TimingCalibrator::channelMetadata();
    std::array<bool, kNumChannels> eligibleStep1{};
    std::array<bool, kNumChannels> aboveMip{};
    std::array<double, kNumChannels> t1{};
    std::array<double, kNumChannels> tTrigRel{};

    for (int c = 0; c < kNumChannels; ++c) {
        const auto& in = raw[c];
        if (!in.present || !in.goodStatus) continue;
        if (!ro.hasBcidRef[c] || !ro.hasTrigRef[c]) continue;
        if (!std::isfinite(in.bcidTime) || !std::isfinite(in.triggerTime) || !std::isfinite(in.rawCharge)) continue;
        const bool isPs = (c >= static_cast<int>(TimingChannel::Preshower0) &&
                           c <= static_cast<int>(TimingChannel::Preshower3));
        const double minProbeQ = isPs ? 0.5 : 10.0;
        if (in.rawCharge <= minProbeQ) continue;
        eligibleStep1[c] = true;
        aboveMip[c] = (in.rawCharge > meta[c].mipThresholdPC);
        t1[c] = TimingCalibrator::wrapLhcClock(in.bcidTime - ro.tRefBcid[c]);
        tTrigRel[c] = in.triggerTime - ro.tTrigRelRef[c];
    }

    auto calcMedian = [](std::vector<double>& v) -> double {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };

    std::vector<double> stTrigMeds, dig1Trigs, dig2Trigs;
    dig2MaskOut = 0;
    for (int c = 0; c < kNumChannels; ++c) {
        if (raw[c].present && raw[c].isDigitizer2) dig2MaskOut |= static_cast<uint16_t>(1u << c);
    }
    for (int s = 1; s < kNumStations; ++s) {
        std::vector<double> sv;
        for (int c = 2; c < kNumChannels; ++c) {
            if (!eligibleStep1[c] || !aboveMip[c]) continue;
            if (static_cast<int>(meta[c].station) != s) continue;
            sv.push_back(tTrigRel[c]);
            if (raw[c].isDigitizer2) dig2Trigs.push_back(tTrigRel[c]);
            else                     dig1Trigs.push_back(tTrigRel[c]);
        }
        if (!sv.empty()) stTrigMeds.push_back(calcMedian(sv));
    }

    const int nDownSt = static_cast<int>(stTrigMeds.size());
    double stMedianTrig = 0.0;
    unwrapAnomalyFlagsOut = 0;
    if (!stTrigMeds.empty()) {
        std::sort(stTrigMeds.begin(), stTrigMeds.end());
        const double stSpread = stTrigMeds.back() - stTrigMeds.front();
        stMedianTrig = calcMedian(stTrigMeds);
        if (nDownSt >= 2 && stSpread > kMaxAnchorStationMismatchNs) {
            unwrapAnomalyFlagsOut |= 1u;
            ++rd.nUnwrapInterStationAnomaly;
            if (std::abs(stSpread - 16.0) < 2.5) {
                unwrapAnomalyFlagsOut |= 8u;
                ++rd.nSuspect16NsShift;
            }
        }
    }
    if (!dig1Trigs.empty() && !dig2Trigs.empty()) {
        const double dDig = calcMedian(dig2Trigs) - calcMedian(dig1Trigs);
        if (std::abs(dDig) > kMaxDig2ShiftNs) {
            unwrapAnomalyFlagsOut |= 2u;
            ++rd.nDig2ShiftAnomaly;
            if (std::abs(std::abs(dDig) - 16.0) < 2.5) {
                unwrapAnomalyFlagsOut |= 8u;
                ++rd.nSuspect16NsShift;
            }
        }
    }

    auto pickAnchor = [&](const std::array<bool, kNumChannels>& maskElig) -> int {
        int a = -1;
        const int iT01 = static_cast<int>(TimingChannel::Timing01);
        const int iT23 = static_cast<int>(TimingChannel::Timing23);
        if (maskElig[iT01] || maskElig[iT23]) {
            if (maskElig[iT01] && maskElig[iT23]) {
                a = (raw[iT23].rawCharge >= raw[iT01].rawCharge) ? iT23 : iT01;
            } else {
                a = maskElig[iT23] ? iT23 : iT01;
            }
        } else {
            double bestQ = -1.0;
            for (int c : {static_cast<int>(TimingChannel::Veto20),
                          static_cast<int>(TimingChannel::Veto21),
                          static_cast<int>(TimingChannel::Veto10),
                          static_cast<int>(TimingChannel::Veto11),
                          static_cast<int>(TimingChannel::Muon0),
                          static_cast<int>(TimingChannel::Muon1),
                          static_cast<int>(TimingChannel::Preshower0),
                          static_cast<int>(TimingChannel::Preshower1),
                          static_cast<int>(TimingChannel::Preshower2),
                          static_cast<int>(TimingChannel::Preshower3)}) {
                if (maskElig[c] && raw[c].rawCharge > bestQ) {
                    bestQ = raw[c].rawCharge;
                    a = c;
                }
            }
        }
        return a;
    };

    std::array<bool, kNumChannels> ancElig{};
    for (int c = 2; c < kNumChannels; ++c) ancElig[c] = eligibleStep1[c] && aboveMip[c];
    int anc = pickAnchor(ancElig);
    if (anc < 0) {
        ancOut = -1;
        return;
    }
    if (nDownSt >= 3 && std::abs(tTrigRel[anc] - stMedianTrig) > kMaxAnchorStationMismatchNs) {
        std::array<bool, kNumChannels> consElig{};
        for (int c = 2; c < kNumChannels; ++c) {
            consElig[c] = ancElig[c] && (std::abs(tTrigRel[c] - stMedianTrig) <= kMaxAnchorStationMismatchNs);
        }
        const int newAnc = pickAnchor(consElig);
        if (newAnc >= 0 && newAnc != anc) {
            anc = newAnc;
            unwrapAnomalyFlagsOut |= 4u;
            ++rd.nAnchorReassigned;
        }
    }
    ancOut = anc;

    validMaskOut = 0;
    aboveMipMaskOut = 0;
    unwrapFailMaskOut = 0;
    t2Arr.fill(kNaNF);
    qRawArr.fill(kNaNF);
    rUnwrapArr.fill(kNaNF);

    for (int c = 0; c < kNumChannels; ++c) {
        if (raw[c].present && std::isfinite(raw[c].rawCharge)) {
            qRawArr[c] = static_cast<float>(raw[c].rawCharge);
        }
        if (!eligibleStep1[c]) continue;
        if (aboveMip[c]) aboveMipMaskOut |= static_cast<uint16_t>(1u << c);

        const double dTrig = tTrigRel[c] - tTrigRel[anc];
        const double dt = TimingCalibrator::wrapLhcClock(t1[c] - t1[anc]);
        const long long nShift = std::llround((dTrig - dt) / kLhcClockPeriodNs);
        const double rUnwrap = std::abs(dTrig - (dt + kLhcClockPeriodNs * static_cast<double>(nShift)));
        const double t2Val = t1[anc] + dt + kLhcClockPeriodNs * static_cast<double>(nShift);
        rUnwrapArr[c] = static_cast<float>(rUnwrap);

        if (rUnwrap > kMaxUnwrapResidualNs || !std::isfinite(t2Val)) {
            unwrapFailMaskOut |= static_cast<uint16_t>(1u << c);
        } else {
            validMaskOut |= static_cast<uint16_t>(1u << c);
            t2Arr[c] = static_cast<float>(t2Val);
        }
    }

    if (is1TrkClean) {
        ++rd.anchorCounts[anc];
        for (int c = 0; c < kNumChannels; ++c) {
            if (!eligibleStep1[c] || !aboveMip[c]) continue;
            const int pIdx = kChannelPlaneIdx[c];
            if (!channelFiducialOk(c, raw[c].xMm, raw[c].yMm, validPos[pIdx])) continue;
            rd.hRUnwrap[c].fill(static_cast<double>(rUnwrapArr[c]));
            if (unwrapFailMaskOut & (1u << c)) ++rd.chNUnwrapFail[c];
            else ++rd.chNUnwrapPass[c];
        }
    }
}

class ConsumerT1 final : public IEventConsumer {
public:
    ConsumerT1(const EngineConfig& cfg, unsigned int nSlots)
        : m_doPass1(cfg.t1Mode == "pass1" || cfg.t1Mode == "both"),
          m_doPass2(cfg.t1Mode == "pass2" || cfg.t1Mode == "both"),
          m_slotP1(nSlots),
          m_slotP2(nSlots),
          m_slotRecs(nSlots) {
        std::string offPath = cfg.refOffsetsPath;
        if (offPath.empty() && !cfg.calibDir.empty()) {
            offPath = (std::filesystem::path(cfg.calibDir) / "ref_offsets_run3.json").string();
        }
        if (m_doPass2 && !offPath.empty() && std::filesystem::exists(offPath)) {
            m_runOffsets = loadT1RunOffsets(offPath);
        }
        for (auto& v : m_slotRecs) v.reserve(2048);
    }

    std::string name() const override { return "t1"; }

    void onStage1(unsigned int slot, const SharedEventContext& ctx) override {
        if (ctx.isMC || ctx.isCosmic) return;
        if (m_doPass1) {
            auto& d = m_slotP1[slot][ctx.run];
            if (!d.initialized) {
                d.init(ctx.run);
                d.hasVeto11 = ctx.schema.hasNativeVeto11;
                d.hasPreshower23 = ctx.schema.hasPreshower23;
                d.hasMuon = ctx.schema.hasMuon;
            }
            ++d.nTotal;
            if (!ctx.grlGood) ++d.nGrlFail;
            else if (ctx.distColl != 0) ++d.nNonColliding;
        }
        if (m_doPass2) {
            auto& d = m_slotP2[slot][ctx.run];
            if (!d.initialized) d.init(ctx.run);
            ++d.nTotal;
            if (!ctx.grlGood) ++d.nGrlFail;
            else if (ctx.distColl != 0) ++d.nNonColliding;
        }
    }

    void onBlinded(unsigned int slot, const SharedEventContext& ctx) override {
        if (ctx.isMC || ctx.isCosmic || !ctx.grlGood || ctx.distColl != 0) return;
        if (m_doPass1) {
            auto& d = m_slotP1[slot][ctx.run];
            if (!d.initialized) d.init(ctx.run);
            ++d.nBlinded;
        }
        if (m_doPass2) {
            auto& d = m_slotP2[slot][ctx.run];
            if (!d.initialized) d.init(ctx.run);
            ++d.nBlinded;
        }
    }

    void onUnblindedEvent(unsigned int slot, SharedEventContext& ctx) override {
        if (ctx.isMC || ctx.isCosmic || !ctx.grlGood || ctx.distColl != 0 || ctx.longTracks < 1) return;

        // T1 enforces conservative pre-calibration blinding (matching standalone timing_calib_scanner.cxx)
        if (ctx.blindedConservative) {
            onBlinded(slot, ctx);
            return;
        }

        const auto& meta = TimingCalibrator::channelMetadata();
        const auto& tk = ctx.tk;
        // Re-combine Timing01/Timing23 with pairCal=nullptr to match standalone timing_calib_scanner.cxx
        // without post-calibration circularity even when --timing-calib is loaded for other consumers.
        RawInputArray raw = ctx.raw;
        raw[6] = TimingCalibrator::combineTimingPairWithStatus(
            ctx.tpmts.status[0], ctx.tpmts.bcid[0], ctx.tpmts.trig[0], ctx.tpmts.loc[0], ctx.tpmts.qRaw[0], ctx.tpmts.width[0],
            ctx.tpmts.status[1], ctx.tpmts.bcid[1], ctx.tpmts.trig[1], ctx.tpmts.loc[1], ctx.tpmts.qRaw[1], ctx.tpmts.width[1],
            tk.x[3], tk.y[3], tk.validPos[3], nullptr);
        raw[7] = TimingCalibrator::combineTimingPairWithStatus(
            ctx.tpmts.status[2], ctx.tpmts.bcid[2], ctx.tpmts.trig[2], ctx.tpmts.loc[2], ctx.tpmts.qRaw[2], ctx.tpmts.width[2],
            ctx.tpmts.status[3], ctx.tpmts.bcid[3], ctx.tpmts.trig[3], ctx.tpmts.loc[3], ctx.tpmts.qRaw[3], ctx.tpmts.width[3],
            tk.x[3], tk.y[3], tk.validPos[3], nullptr);

        if (m_doPass1) {
            auto& rd = m_slotP1[slot][ctx.run];
            if (!rd.initialized) {
                rd.init(ctx.run);
                rd.hasVeto11 = ctx.schema.hasNativeVeto11;
                rd.hasPreshower23 = ctx.schema.hasPreshower23;
                rd.hasMuon = ctx.schema.hasMuon;
            }
            if (ctx.longTracks == 1 &&
                std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 30.0 &&
                tk.leadNLayers >= 6 &&
                std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
                tk.validPos[3] && std::abs(tk.x[3]) < 120.0 && std::abs(tk.y[3]) < 120.0) {
                ++rd.nSingleMuon;
                const int iV20 = static_cast<int>(TimingChannel::Veto20);
                const int iV10 = static_cast<int>(TimingChannel::Veto10);
                const int iVn0 = static_cast<int>(TimingChannel::VetoNu0);
                const uint16_t m512 = ctx.rawStatusMasks[0];
                const uint16_t m16 = ctx.rawStatusMasks[1];
                const uint16_t m4 = ctx.rawStatusMasks[2];

                const bool v20Ok = raw[iV20].present && raw[iV20].goodStatus &&
                                   ((m4 & (1u << iV20)) == 0) &&
                                   raw[iV20].rawCharge > meta[iV20].mipThresholdPC &&
                                   std::isfinite(raw[iV20].triggerTime);
                const bool v10Ok = raw[iV10].present && raw[iV10].goodStatus &&
                                   ((m4 & (1u << iV10)) == 0) &&
                                   raw[iV10].rawCharge > meta[iV10].mipThresholdPC &&
                                   std::isfinite(raw[iV10].triggerTime);
                const bool dig1Ok = raw[iVn0].present && raw[iVn0].goodStatus &&
                                    ((m512 & (1u << iVn0)) == 0) &&
                                    ((m4 & (1u << iVn0)) == 0) &&
                                    raw[iVn0].rawCharge > meta[iVn0].mipThresholdPC &&
                                    std::isfinite(raw[iVn0].triggerTime);
                if (v20Ok) ++rd.nV20RefEvents;
                if (v10Ok) ++rd.nV10RefEvents;

                for (int c = 0; c < kNumChannels; ++c) {
                    const auto& in = raw[c];
                    if (!in.present) continue;
                    const uint16_t bit = static_cast<uint16_t>(1u << c);
                    if (m512 & bit) ++rd.chNSt512[c];
                    if (m16 & bit)  ++rd.chNSt16[c];
                    if (m4 & bit)   ++rd.chNSt4[c];
                    if (!in.goodStatus) continue;
                    ++rd.chNGood[c];

                    const int pIdx = kChannelPlaneIdx[c];
                    const bool fidOk = channelFiducialOk(c, in.xMm, in.yMm, tk.validPos[pIdx]);
                    if (fidOk && std::isfinite(in.rawCharge)) rd.hRawCharge[c].fill(in.rawCharge);
                    if (!fidOk || !(in.rawCharge > meta[c].mipThresholdPC)) continue;

                    if (std::isfinite(in.bcidTime)) {
                        double bcidMod = std::fmod(in.bcidTime, kLhcClockPeriodNs);
                        if (bcidMod < 0.0) bcidMod += kLhcClockPeriodNs;
                        rd.hBcidAll[c].fill(bcidMod);
                        ++rd.chNBcidAll[c];
                        const double rMm = std::hypot(in.xMm, in.yMm);
                        const bool coreR = (c == static_cast<int>(TimingChannel::Timing01) ||
                                            c == static_cast<int>(TimingChannel::Timing23))
                                               ? (rMm < 60.0)
                                               : (rMm < 50.0);
                        if (coreR) {
                            rd.hBcidR50[c].fill(bcidMod);
                            ++rd.chNBcidR50[c];
                        }
                    }
                    if (v20Ok && std::isfinite(in.triggerTime)) {
                        rd.hDtrigV20[c].fill(in.triggerTime - raw[iV20].triggerTime);
                        ++rd.chNDtrigV20[c];
                    }
                    if (v10Ok && std::isfinite(in.triggerTime)) {
                        rd.hDtrigV10[c].fill(in.triggerTime - raw[iV10].triggerTime);
                        ++rd.chNDtrigV10[c];
                    }
                    if (dig1Ok && std::isfinite(in.triggerTime)) {
                        const double dTrigDig1 = in.triggerTime - raw[iVn0].triggerTime;
                        if ((m512 & bit) != 0) {
                            rd.hDtrigDig1St512[c].fill(dTrigDig1);
                            if (std::isfinite(in.localTime) && std::isfinite(raw[iVn0].localTime)) {
                                rd.hDlocDig1St512[c].fill(in.localTime - raw[iVn0].localTime);
                            }
                        } else {
                            rd.hDtrigDig1St0[c].fill(dTrigDig1);
                            if (std::isfinite(in.localTime) && std::isfinite(raw[iVn0].localTime)) {
                                rd.hDlocDig1St0[c].fill(in.localTime - raw[iVn0].localTime);
                            }
                        }
                    }
                }
                const int iT01 = static_cast<int>(TimingChannel::Timing01);
                const int iT23 = static_cast<int>(TimingChannel::Timing23);
                if (raw[iT01].present && raw[iT01].goodStatus && raw[iT01].rawCharge > meta[iT01].mipThresholdPC &&
                    raw[iT23].present && raw[iT23].goodStatus && raw[iT23].rawCharge > meta[iT23].mipThresholdPC) {
                    rd.hDtrigT23T01.fill(raw[iT23].triggerTime - raw[iT01].triggerTime);
                }
            }
        }

        if (m_doPass2 && !m_runOffsets.empty()) {
            const auto offIt = m_runOffsets.find(ctx.run);
            if (offIt == m_runOffsets.end()) return;
            const T1RunOffsets& ro = offIt->second;
            auto& rd = m_slotP2[slot][ctx.run];
            if (!rd.initialized) rd.init(ctx.run);

            const bool is1TrkClean =
                (ctx.longTracks == 1) &&
                std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 30.0 &&
                tk.leadNLayers >= 6 &&
                std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
                tk.validPos[3];
            const bool is2TrkClean = (ctx.longTracks == 2) && tk.clean2Trk && tk.validPos[3];
            const bool is3TrkClean = (ctx.longTracks == 3) && tk.clean3Trk && tk.validPos[3];
            if (!is1TrkClean && !is2TrkClean && !is3TrkClean) return;
            if (is1TrkClean) ++rd.nClean1Trk;
            if (is2TrkClean) ++rd.nClean2Trk;
            if (is3TrkClean) ++rd.nClean3Trk;

            int anc = -1;
            uint16_t validMask = 0, aboveMipMask = 0, unwrapFailMask = 0, dig2Mask = 0;
            uint8_t unwrapAnomalyFlags = 0;
            std::array<float, kNumChannels> t2Arr{}, qRawArr{}, rUnwrapArr{};
            runStep12UnwrapT1(raw, ro, rd, is1TrkClean, tk.validPos,
                              anc, validMask, aboveMipMask, unwrapFailMask, dig2Mask, unwrapAnomalyFlags,
                              t2Arr, qRawArr, rUnwrapArr);
            if (anc < 0) return;

            uint8_t isCat0 = 0, isCat1 = 0, isCat2 = 0, isCat3 = 0;
            float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f;

            if (is1TrkClean && std::abs(tk.x[3]) < 150.0 && std::abs(tk.y[3]) < 150.0) {
                const auto [pCore, pEdge] = t1PeriodPrescaleProbs(ro.period);
                const bool isEdge = (std::abs(tk.x[3]) > 85.0 || std::abs(tk.y[3]) > 85.0 ||
                                     (tk.validPos[0] && (std::abs(tk.x[0]) > 85.0 || std::abs(tk.y[0]) > 85.0)));
                const double p0 = isEdge ? pEdge : pCore;
                if (deterministicUniform01(ctx.run, ctx.eventID, 0x1111222233334444ULL) < p0) {
                    isCat0 = 1;
                    w0 = static_cast<float>(1.0 / p0);
                }
                bool hasLowQProbe = false;
                for (int c = 0; c < kNumChannels; ++c) {
                    if (!(validMask & (1u << c)) || (aboveMipMask & (1u << c))) continue;
                    const int pIdx = kChannelPlaneIdx[c];
                    if (!tk.validPos[pIdx] || std::abs(tk.x[pIdx]) >= 140.0 || std::abs(tk.y[pIdx]) >= 140.0) continue;
                    const double q = qRawArr[c];
                    const bool isPs = (c >= static_cast<int>(TimingChannel::Preshower0) &&
                                       c <= static_cast<int>(TimingChannel::Preshower3));
                    if ((isPs && q >= 0.6) || (!isPs && q >= 12.0)) {
                        hasLowQProbe = true;
                        break;
                    }
                }
                if (hasLowQProbe) {
                    const double p1 = (ro.period == "2024_postCaloNu") ? 0.15 : 0.05;
                    if (deterministicUniform01(ctx.run, ctx.eventID, 0x5555666677778888ULL) < p1) {
                        isCat1 = 1;
                        w1 = static_cast<float>(1.0 / p1);
                    }
                }
            }
            if (is2TrkClean && std::abs(tk.x[3]) < 150.0 && std::abs(tk.y[3]) < 150.0) {
                const double p2 = (ro.period == "2025") ? 0.08 : ((ro.period == "2024_postCaloNu") ? 0.35 : 0.15);
                if (deterministicUniform01(ctx.run, ctx.eventID, 0x9999aaaabbbbccccULL) < p2) {
                    isCat2 = 1;
                    w2 = static_cast<float>(1.0 / p2);
                }
            }
            if (is3TrkClean && std::abs(tk.x[3]) < 150.0 && std::abs(tk.y[3]) < 150.0) {
                isCat3 = 1;
            }
            if (!isCat0 && !isCat1 && !isCat2 && !isCat3) return;

            T1CompactCalibRecord rec;
            rec.run = ctx.run;
            rec.eventID = ctx.eventID;
            rec.is_cat0 = isCat0;
            rec.is_cat1 = isCat1;
            rec.is_cat2 = isCat2;
            rec.is_cat3 = isCat3;
            rec.w0 = w0;
            rec.w1 = w1;
            rec.w2 = w2;
            rec.anchor_ch = static_cast<int32_t>(anc);
            rec.valid_mask = validMask;
            rec.above_mip_mask = aboveMipMask;
            rec.unwrap_fail_mask = unwrapFailMask;
            rec.dig2_mask = dig2Mask;
            rec.unwrap_anomaly_flags = unwrapAnomalyFlags;
            rec.n_long_tracks = ctx.longTracks;
            rec.pz0_lead_gev = static_cast<float>(tk.leadPz0GeV);
            rec.pz0_sub_gev = static_cast<float>(tk.subPz0GeV);
            rec.d12_trig_mm = static_cast<float>(tk.d12TrigMm);
            rec.d12_vn_mm = static_cast<float>(tk.d12VnMm);
            rec.d12_ps1_mm = static_cast<float>(tk.d12Ps1Mm);
            for (int p = 0; p < 8; ++p) {
                rec.trk_x[p] = static_cast<float>(tk.x[p]);
                rec.trk_y[p] = static_cast<float>(tk.y[p]);
            }
            rec.sub_x_trig = static_cast<float>(tk.subXTrig);
            rec.sub_y_trig = static_cast<float>(tk.subYTrig);
            rec.sub_x_vn = static_cast<float>(tk.subXVN);
            rec.sub_y_vn = static_cast<float>(tk.subYVN);
            for (int c = 0; c < kNumChannels; ++c) {
                rec.t2[c] = t2Arr[c];
                rec.q_raw[c] = qRawArr[c];
                rec.r_unwrap[c] = rUnwrapArr[c];
            }
            rec.Timing0_bcidtime = std::isfinite(ctx.tpmts.bcid[0]) ? ctx.tpmts.bcid[0] : kNaNF;
            rec.Timing1_bcidtime = std::isfinite(ctx.tpmts.bcid[1]) ? ctx.tpmts.bcid[1] : kNaNF;
            rec.Timing2_bcidtime = std::isfinite(ctx.tpmts.bcid[2]) ? ctx.tpmts.bcid[2] : kNaNF;
            rec.Timing3_bcidtime = std::isfinite(ctx.tpmts.bcid[3]) ? ctx.tpmts.bcid[3] : kNaNF;
            rec.Timing0_status = ctx.tpmts.status[0];
            rec.Timing1_status = ctx.tpmts.status[1];
            rec.Timing2_status = ctx.tpmts.status[2];
            rec.Timing3_status = ctx.tpmts.status[3];
            rec.x_at_Timing = tk.validPos[3] ? static_cast<float>(tk.x[3]) : kNaNF;
            m_slotRecs[slot].push_back(rec);
        }
    }

    void onReplayRunLedger(const VaultV1RunLedgerRow& r) override {
        if (r.is_mc || r.is_cosmic) return;
        if (m_doPass2) {
            auto& d = m_mergedP2[r.run];
            if (!d.initialized) d.init(r.run);
            d.nTotal += r.n_total;
            d.nGrlFail += r.n_grl_fail;
            d.nNonColliding += r.n_non_colliding;
            d.nBlinded += r.n_blinded_sr_zoneb;
        }
    }

    void onReplayV2CalibRecord(unsigned int slot, const VaultV2CalibRecord& v2) override {
        if (!m_doPass2 || m_runOffsets.empty()) return;
        const auto offIt = m_runOffsets.find(v2.run);
        if (offIt == m_runOffsets.end()) return;
        const T1RunOffsets& ro = offIt->second;

        RawInputArray raw{};
        std::array<bool, 8> validPos{};
        for (int p = 0; p < 8; ++p) validPos[p] = ((v2.valid_pos_mask & (1u << p)) != 0u);
        for (int c = 0; c < kNumChannels; ++c) {
            const bool pres = ((v2.present_mask & (1u << c)) != 0u);
            const int pIdx = kChannelPlaneIdx[c];
            raw[c].present = pres;
            raw[c].rawStatus = pres ? v2.ch_status[c] : -1;
            raw[c].isDigitizer2 = pres && TimingCalibrator::isDigitizer2Status(v2.ch_status[c]);
            raw[c].goodStatus = pres && TimingCalibrator::isGoodTimingWaveformStatus(v2.ch_status[c]);
            raw[c].bcidTime = v2.bcid_time[c];
            raw[c].triggerTime = v2.trig_time[c];
            raw[c].localTime = v2.loc_time[c];
            raw[c].rawCharge = v2.q_raw[c];
            raw[c].width = v2.width[c];
            raw[c].xMm = v2.trk_x[pIdx];
            raw[c].yMm = v2.trk_y[pIdx];
            raw[c].validPos = validPos[pIdx];
        }

        auto& rd = m_slotP2[slot][v2.run];
        if (!rd.initialized) rd.init(v2.run);
        const bool is1Trk = (v2.n_long_tracks == 1);
        if (is1Trk) ++rd.nClean1Trk;
        else if (v2.n_long_tracks == 2) ++rd.nClean2Trk;
        else if (v2.n_long_tracks == 3) ++rd.nClean3Trk;

        int anc = -1;
        uint16_t validMask = 0, aboveMipMask = 0, unwrapFailMask = 0, dig2Mask = 0;
        uint8_t unwrapAnomalyFlags = 0;
        std::array<float, kNumChannels> t2Arr{}, qRawArr{}, rUnwrapArr{};
        runStep12UnwrapT1(raw, ro, rd, is1Trk, validPos,
                          anc, validMask, aboveMipMask, unwrapFailMask, dig2Mask, unwrapAnomalyFlags,
                          t2Arr, qRawArr, rUnwrapArr);
        if (anc < 0) return;

        T1CompactCalibRecord rec;
        rec.run = v2.run;
        rec.eventID = v2.eventID;
        rec.is_cat0 = v2.is_cat0;
        rec.is_cat1 = v2.is_cat1;
        rec.is_cat2 = v2.is_cat2;
        rec.is_cat3 = v2.is_cat3;
        rec.w0 = v2.w0;
        rec.w1 = v2.w1;
        rec.w2 = v2.w2;
        rec.anchor_ch = static_cast<int32_t>(anc);
        rec.valid_mask = validMask;
        rec.above_mip_mask = aboveMipMask;
        rec.unwrap_fail_mask = unwrapFailMask;
        rec.dig2_mask = dig2Mask;
        rec.unwrap_anomaly_flags = unwrapAnomalyFlags;
        rec.n_long_tracks = v2.n_long_tracks;
        rec.pz0_lead_gev = v2.pz0_lead_gev;
        rec.pz0_sub_gev = v2.pz0_sub_gev;
        rec.d12_trig_mm = v2.d12_trig_mm;
        rec.d12_vn_mm = v2.d12_vn_mm;
        rec.d12_ps1_mm = v2.d12_ps1_mm;
        for (int p = 0; p < 8; ++p) {
            rec.trk_x[p] = v2.trk_x[p];
            rec.trk_y[p] = v2.trk_y[p];
        }
        rec.sub_x_trig = v2.sub_x_trig;
        rec.sub_y_trig = v2.sub_y_trig;
        rec.sub_x_vn = v2.sub_x_vn;
        rec.sub_y_vn = v2.sub_y_vn;
        for (int c = 0; c < kNumChannels; ++c) {
            rec.t2[c] = t2Arr[c];
            rec.q_raw[c] = qRawArr[c];
            rec.r_unwrap[c] = rUnwrapArr[c];
        }
        rec.Timing0_bcidtime = v2.tpmt_bcid[0];
        rec.Timing1_bcidtime = v2.tpmt_bcid[1];
        rec.Timing2_bcidtime = v2.tpmt_bcid[2];
        rec.Timing3_bcidtime = v2.tpmt_bcid[3];
        rec.Timing0_status = v2.tpmt_status[0];
        rec.Timing1_status = v2.tpmt_status[1];
        rec.Timing2_status = v2.tpmt_status[2];
        rec.Timing3_status = v2.tpmt_status[3];
        rec.x_at_Timing = validPos[3] ? v2.trk_x[3] : kNaNF;
        m_slotRecs[slot].push_back(rec);
    }

    void mergeSlots() override {
        for (size_t s = 0; s < m_slotP1.size(); ++s) {
            for (const auto& [r, d] : m_slotP1[s]) m_mergedP1[r].mergeFrom(d);
            for (const auto& [r, d] : m_slotP2[s]) m_mergedP2[r].mergeFrom(d);
            m_mergedRecs.insert(m_mergedRecs.end(), m_slotRecs[s].begin(), m_slotRecs[s].end());
        }
        std::sort(m_mergedRecs.begin(), m_mergedRecs.end(), [](const T1CompactCalibRecord& a, const T1CompactCalibRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            return a.eventID < b.eventID;
        });
    }

    void writeOutputs(const EngineConfig& cfg) override {
        const auto& meta = TimingCalibrator::channelMetadata();
        if (m_doPass1 && !m_mergedP1.empty()) {
            std::string p1Path = cfg.outT1Pass1;
            if (p1Path.empty() && !cfg.outputDir.empty()) {
                p1Path = (std::filesystem::path(cfg.outputDir) / "t1_pass1.root").string();
            }
            if (!p1Path.empty()) {
                const auto parent = std::filesystem::path(p1Path).parent_path();
                if (!parent.empty()) std::filesystem::create_directories(parent);
                auto outFile = ScannerIo::openOutputRootZstd3(p1Path);
                TTree* summary = new TTree("pass1_summary", "Pass 1 per-run scintillator summary");
                int run = 0;
                std::string period;
                uint64_t nTotal = 0, nGrlFail = 0, nNonColl = 0, nBlinded = 0, nSingleMuon = 0;
                bool hasVeto11 = false, hasPreshower23 = false, hasMuon = false;
                uint64_t nV20Ref = 0, nV10Ref = 0;
                uint64_t chNGood[kNumChannels]{}, chNSt512[kNumChannels]{}, chNSt16[kNumChannels]{}, chNSt4[kNumChannels]{};
                uint64_t chNBcidR50[kNumChannels]{}, chNBcidAll[kNumChannels]{}, chNDtrigV20[kNumChannels]{}, chNDtrigV10[kNumChannels]{};
                summary->Branch("run", &run);
                summary->Branch("period", &period);
                summary->Branch("n_total", &nTotal);
                summary->Branch("n_grl_fail", &nGrlFail);
                summary->Branch("n_non_colliding", &nNonColl);
                summary->Branch("n_blinded", &nBlinded);
                summary->Branch("n_single_muon", &nSingleMuon);
                summary->Branch("has_veto11", &hasVeto11);
                summary->Branch("has_preshower23", &hasPreshower23);
                summary->Branch("has_muon", &hasMuon);
                summary->Branch("n_v20_ref_events", &nV20Ref);
                summary->Branch("n_v10_ref_events", &nV10Ref);
                summary->Branch("ch_n_good", chNGood, "ch_n_good[14]/l");
                summary->Branch("ch_n_st512", chNSt512, "ch_n_st512[14]/l");
                summary->Branch("ch_n_st16", chNSt16, "ch_n_st16[14]/l");
                summary->Branch("ch_n_st4", chNSt4, "ch_n_st4[14]/l");
                summary->Branch("ch_n_bcid_r50", chNBcidR50, "ch_n_bcid_r50[14]/l");
                summary->Branch("ch_n_bcid_all", chNBcidAll, "ch_n_bcid_all[14]/l");
                summary->Branch("ch_n_dtrig_v20", chNDtrigV20, "ch_n_dtrig_v20[14]/l");
                summary->Branch("ch_n_dtrig_v10", chNDtrigV10, "ch_n_dtrig_v10[14]/l");
                for (const auto& [r, d] : m_mergedP1) {
                    run = r;
                    period = TimingCalibrator::periodForDataRun(r);
                    nTotal = d.nTotal; nGrlFail = d.nGrlFail; nNonColl = d.nNonColliding;
                    nBlinded = d.nBlinded; nSingleMuon = d.nSingleMuon;
                    hasVeto11 = d.hasVeto11; hasPreshower23 = d.hasPreshower23; hasMuon = d.hasMuon;
                    nV20Ref = d.nV20RefEvents; nV10Ref = d.nV10RefEvents;
                    for (int c = 0; c < kNumChannels; ++c) {
                        chNGood[c] = d.chNGood[c]; chNSt512[c] = d.chNSt512[c];
                        chNSt16[c] = d.chNSt16[c]; chNSt4[c] = d.chNSt4[c];
                        chNBcidR50[c] = d.chNBcidR50[c]; chNBcidAll[c] = d.chNBcidAll[c];
                        chNDtrigV20[c] = d.chNDtrigV20[c]; chNDtrigV10[c] = d.chNDtrigV10[c];
                    }
                    summary->Fill();
                    TDirectory* rdir = outFile->mkdir(("run_" + std::to_string(r)).c_str());
                    rdir->cd();
                    for (int c = 0; c < kNumChannels; ++c) {
                        if (c == static_cast<int>(TimingChannel::Veto11) && !d.hasVeto11) continue;
                        if ((c == static_cast<int>(TimingChannel::Preshower2) || c == static_cast<int>(TimingChannel::Preshower3)) && !d.hasPreshower23) continue;
                        if ((c == static_cast<int>(TimingChannel::Muon0) || c == static_cast<int>(TimingChannel::Muon1)) && !d.hasMuon) continue;
                        const std::string cname = meta[c].name;
                        auto writeIf = [&](const FastHist1D& fh, const std::string& hn, const std::string& ht) {
                            TH1D h = fh.toTH1D(hn, ht);
                            if (h.GetEntries() > 0 || hn.rfind("h_bcid_r50_", 0) == 0 || hn.rfind("h_dtrig_v20_", 0) == 0) {
                                h.Write();
                            }
                        };
                        writeIf(d.hBcidR50[c], "h_bcid_r50_" + cname, cname + " bcidtime (r<50 mm);ns;Events");
                        writeIf(d.hBcidAll[c], "h_bcid_all_" + cname, cname + " bcidtime (all);ns;Events");
                        writeIf(d.hDtrigV20[c], "h_dtrig_v20_" + cname, cname + " - Veto20 triggertime;ns;Events");
                        writeIf(d.hDtrigV10[c], "h_dtrig_v10_" + cname, cname + " - Veto10 triggertime;ns;Events");
                        if (d.chNSt512[c] > 0) {
                            writeIf(d.hDtrigDig1St0[c], "h_dtrig_dig1_st0_" + cname, cname + " - VetoNu0 dtrig (st512==0);ns;Events");
                            writeIf(d.hDtrigDig1St512[c], "h_dtrig_dig1_st512_" + cname, cname + " - VetoNu0 dtrig (st512!=0);ns;Events");
                            writeIf(d.hDlocDig1St0[c], "h_dloc_dig1_st0_" + cname, cname + " - VetoNu0 dloc (st512==0);ns;Events");
                            writeIf(d.hDlocDig1St512[c], "h_dloc_dig1_st512_" + cname, cname + " - VetoNu0 dloc (st512!=0);ns;Events");
                        }
                        writeIf(d.hRawCharge[c], "h_raw_charge_" + cname, cname + " raw_charge;pC;Events");
                    }
                    if (!d.hDtrigT23T01.bins.empty()) {
                        d.hDtrigT23T01.toTH1D("h_dtrig_T23_T01", "Timing23 - Timing01 triggertime;ns;Events").Write();
                    }
                    outFile->cd();
                }
                summary->Write();
                outFile->Close();
            }
        }

        if (m_doPass2 && !m_mergedP2.empty()) {
            std::string p2Path = cfg.outT1Pass2;
            if (p2Path.empty() && !cfg.outputDir.empty()) {
                p2Path = (std::filesystem::path(cfg.outputDir) / "t1_pass2.root").string();
            }
            if (!p2Path.empty()) {
                const auto parent = std::filesystem::path(p2Path).parent_path();
                if (!parent.empty()) std::filesystem::create_directories(parent);
                auto outFile = ScannerIo::openOutputRootZstd3(p2Path);
                TTree* summary = new TTree("pass2_summary", "Pass 2 per-run unwrap summary");
                int run = 0;
                std::string period;
                uint64_t nTotal = 0, nGrlFail = 0, nNonColl = 0, nBlinded = 0, n1Trk = 0, n2Trk = 0, n3Trk = 0;
                uint64_t nAncRe = 0, nInterSt = 0, nDig2 = 0, nSusp16 = 0;
                uint64_t chPass[kNumChannels]{}, chFail[kNumChannels]{}, ancCounts[kNumChannels]{};
                summary->Branch("run", &run);
                summary->Branch("period", &period);
                summary->Branch("n_total", &nTotal);
                summary->Branch("n_grl_fail", &nGrlFail);
                summary->Branch("n_non_colliding", &nNonColl);
                summary->Branch("n_blinded", &nBlinded);
                summary->Branch("n_clean_1trk", &n1Trk);
                summary->Branch("n_clean_2trk", &n2Trk);
                summary->Branch("n_clean_3trk", &n3Trk);
                summary->Branch("n_anchor_reassigned", &nAncRe);
                summary->Branch("n_unwrap_interstation_anomaly", &nInterSt);
                summary->Branch("n_dig2_shift_anomaly", &nDig2);
                summary->Branch("n_suspect_16ns_shift", &nSusp16);
                summary->Branch("ch_n_unwrap_pass", chPass, "ch_n_unwrap_pass[14]/l");
                summary->Branch("ch_n_unwrap_fail", chFail, "ch_n_unwrap_fail[14]/l");
                summary->Branch("anchor_counts", ancCounts, "anchor_counts[14]/l");
                for (const auto& [r, d] : m_mergedP2) {
                    run = r;
                    period = TimingCalibrator::periodForDataRun(r);
                    nTotal = d.nTotal; nGrlFail = d.nGrlFail; nNonColl = d.nNonColliding;
                    nBlinded = d.nBlinded; n1Trk = d.nClean1Trk; n2Trk = d.nClean2Trk; n3Trk = d.nClean3Trk;
                    nAncRe = d.nAnchorReassigned; nInterSt = d.nUnwrapInterStationAnomaly;
                    nDig2 = d.nDig2ShiftAnomaly; nSusp16 = d.nSuspect16NsShift;
                    for (int c = 0; c < kNumChannels; ++c) {
                        chPass[c] = d.chNUnwrapPass[c];
                        chFail[c] = d.chNUnwrapFail[c];
                        ancCounts[c] = d.anchorCounts[c];
                    }
                    summary->Fill();
                    TDirectory* rdir = outFile->mkdir(("run_" + std::to_string(r)).c_str());
                    rdir->cd();
                    for (int c = 0; c < kNumChannels; ++c) {
                        if (d.chNUnwrapPass[c] + d.chNUnwrapFail[c] > 0) {
                            const std::string cname = meta[c].name;
                            d.hRUnwrap[c].toTH1D("h_r_unwrap_" + cname, cname + " r_unwrap;ns;Events").Write();
                        }
                    }
                    outFile->cd();
                }
                summary->Write();

                TTree* evTree = new TTree("calib_events", "Pass 2 stratified calibration events");
                T1CompactCalibRecord rec;
                evTree->Branch("run", &rec.run);
                evTree->Branch("eventID", &rec.eventID);
                evTree->Branch("is_cat0", &rec.is_cat0);
                evTree->Branch("is_cat1", &rec.is_cat1);
                evTree->Branch("is_cat2", &rec.is_cat2);
                evTree->Branch("is_cat3", &rec.is_cat3);
                evTree->Branch("w0", &rec.w0);
                evTree->Branch("w1", &rec.w1);
                evTree->Branch("w2", &rec.w2);
                evTree->Branch("anchor_ch", &rec.anchor_ch);
                evTree->Branch("valid_mask", &rec.valid_mask);
                evTree->Branch("above_mip_mask", &rec.above_mip_mask);
                evTree->Branch("unwrap_fail_mask", &rec.unwrap_fail_mask);
                evTree->Branch("dig2_mask", &rec.dig2_mask);
                evTree->Branch("unwrap_anomaly_flags", &rec.unwrap_anomaly_flags);
                evTree->Branch("n_long_tracks", &rec.n_long_tracks);
                evTree->Branch("pz0_lead_gev", &rec.pz0_lead_gev);
                evTree->Branch("pz0_sub_gev", &rec.pz0_sub_gev);
                evTree->Branch("d12_trig_mm", &rec.d12_trig_mm);
                evTree->Branch("d12_vn_mm", &rec.d12_vn_mm);
                evTree->Branch("d12_ps1_mm", &rec.d12_ps1_mm);
                evTree->Branch("trk_x", rec.trk_x, "trk_x[8]/F");
                evTree->Branch("trk_y", rec.trk_y, "trk_y[8]/F");
                evTree->Branch("sub_x_trig", &rec.sub_x_trig);
                evTree->Branch("sub_y_trig", &rec.sub_y_trig);
                evTree->Branch("sub_x_vn", &rec.sub_x_vn);
                evTree->Branch("sub_y_vn", &rec.sub_y_vn);
                evTree->Branch("t2", rec.t2, "t2[14]/F");
                evTree->Branch("q_raw", rec.q_raw, "q_raw[14]/F");
                evTree->Branch("r_unwrap", rec.r_unwrap, "r_unwrap[14]/F");
                evTree->Branch("Timing0_bcidtime", &rec.Timing0_bcidtime);
                evTree->Branch("Timing1_bcidtime", &rec.Timing1_bcidtime);
                evTree->Branch("Timing2_bcidtime", &rec.Timing2_bcidtime);
                evTree->Branch("Timing3_bcidtime", &rec.Timing3_bcidtime);
                evTree->Branch("Timing0_status", &rec.Timing0_status);
                evTree->Branch("Timing1_status", &rec.Timing1_status);
                evTree->Branch("Timing2_status", &rec.Timing2_status);
                evTree->Branch("Timing3_status", &rec.Timing3_status);
                evTree->Branch("x_at_Timing", &rec.x_at_Timing);
                for (const auto& item : m_mergedRecs) {
                    rec = item;
                    evTree->Fill();
                }
                evTree->Write();
                outFile->Close();
            }
        }
    }

    uint64_t totalBlinded() const override {
        uint64_t b = 0;
        if (m_doPass2 && !m_mergedP2.empty()) {
            for (const auto& [r, d] : m_mergedP2) b += d.nBlinded;
        } else {
            for (const auto& [r, d] : m_mergedP1) b += d.nBlinded;
        }
        return b;
    }

    uint64_t totalRecordsWritten() const override { return m_mergedRecs.size(); }

private:
    bool m_doPass1{true};
    bool m_doPass2{true};
    std::unordered_map<int, T1RunOffsets> m_runOffsets;
    std::vector<std::unordered_map<int, T1Pass1RunData>> m_slotP1;
    std::vector<std::unordered_map<int, T1Pass2RunData>> m_slotP2;
    std::vector<std::vector<T1CompactCalibRecord>> m_slotRecs;
    std::map<int, T1Pass1RunData> m_mergedP1;
    std::map<int, T1Pass2RunData> m_mergedP2;
    std::vector<T1CompactCalibRecord> m_mergedRecs;
};

// ═════════════════════════════════════════════════════════════════════════════
// CONSUMER T2 — Exact 100% Schema-Compatible mc-scan + closure-eval + DCTR
// ═════════════════════════════════════════════════════════════════════════════

struct T2McScanRunData {
    bool initialized{false};
    int run{0};
    uint64_t nTotal{0}, nLt1{0}, nCleanMuon{0}, nKinSr{0};
    bool hasVeto11{false}, hasPreshower23{false}, hasMuon{false}, hasReducedCharge{false};
    std::array<FastHist1D, kNumChannels> hLoc;
    std::array<FastHist1D, 4> hTimingPmtLoc;

    void init(int r) {
        if (initialized) return;
        initialized = true;
        run = r;
        for (int c = 0; c < kNumChannels; ++c) hLoc[c].init(9000, 770.0, 860.0);
        for (int p = 0; p < 4; ++p) hTimingPmtLoc[p].init(9000, 770.0, 860.0);
    }

    void mergeFrom(const T2McScanRunData& o) {
        if (!initialized) init(o.run);
        nTotal += o.nTotal; nLt1 += o.nLt1; nCleanMuon += o.nCleanMuon; nKinSr += o.nKinSr;
        hasVeto11 = hasVeto11 || o.hasVeto11;
        hasPreshower23 = hasPreshower23 || o.hasPreshower23;
        hasMuon = hasMuon || o.hasMuon;
        hasReducedCharge = hasReducedCharge || o.hasReducedCharge;
        for (int c = 0; c < kNumChannels; ++c) hLoc[c].addFrom(o.hLoc[c]);
        for (int p = 0; p < 4; ++p) hTimingPmtLoc[p].addFrom(o.hTimingPmtLoc[p]);
    }
};

struct T2McMuonRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t is_kin_sr{0};
    float pz0_lead_gev{0.0f}, r_max_mm{0.0f}, r_vn_mm{0.0f}, theta_mrad{0.0f};
    float trk_x[8]{}, trk_y[8]{};
    float loc[kNumChannels]{}, q_raw[kNumChannels]{}, width[kNumChannels]{};
    uint8_t good_st[kNumChannels]{};
    float tpmt_loc[4]{}, tpmt_q[4]{};
    uint8_t tpmt_good[4]{};
    int32_t tpmt_status[4]{-1, -1, -1, -1};
};

struct T2DctrRecord {
    int32_t run{0};
    int64_t eventID{0};
    float t0_down{kNaNF}, chi2_ndof{kNaNF}, split_dt{kNaNF};
    float vn0_dt{kNaNF}, vn1_dt{kNaNF}, dt10{kNaNF};
    float q_vn0{kNaNF}, q_vn1{kNaNF}, r_vn{kNaNF}, pz{kNaNF};
    float weight{1.0f};
    uint8_t is_blinded{0}, is_kin_sr{0};
    float q0_red{-1.0f}, q1_red{-1.0f};
};

struct T2ClosureSummaryStats {
    bool initialized{false};
    int run{0};
    bool isMC{false};
    uint64_t nTotal{0}, nGrlFail{0}, nNonColliding{0}, nBlinded{0}, nClean1Trk{0};
    uint64_t nKinSr{0}, nKinSrValidT0Down{0}, nKinSrPassStationGuard{0}, nKinSrValidVeto2Only{0};
    uint64_t nKinSrPostTrimUnwrapAnom{0}, nKinSrPostTrimSuspect16Ns{0};
    uint64_t nTiming01Valid{0}, nTiming23Valid{0}, nTiming01Rescued{0}, nTiming23Rescued{0};
    uint64_t nDirectPass{0}, nEmuPass{0}, nEmuBothPass{0}, nEmuCompared{0};
    double maxAbsDiffNs{0.0};
    uint64_t stationStatusCounts[kNumStations][6]{};

    void init(int r, bool mc) {
        if (initialized) return;
        initialized = true; run = r; isMC = mc;
    }

    void mergeFrom(const T2ClosureSummaryStats& o) {
        if (!initialized) init(o.run, o.isMC);
        nTotal += o.nTotal; nGrlFail += o.nGrlFail; nNonColliding += o.nNonColliding;
        nBlinded += o.nBlinded; nClean1Trk += o.nClean1Trk;
        nKinSr += o.nKinSr; nKinSrValidT0Down += o.nKinSrValidT0Down;
        nKinSrPassStationGuard += o.nKinSrPassStationGuard;
        nKinSrValidVeto2Only += o.nKinSrValidVeto2Only;
        nKinSrPostTrimUnwrapAnom += o.nKinSrPostTrimUnwrapAnom;
        nKinSrPostTrimSuspect16Ns += o.nKinSrPostTrimSuspect16Ns;
        nTiming01Valid += o.nTiming01Valid; nTiming23Valid += o.nTiming23Valid;
        nTiming01Rescued += o.nTiming01Rescued; nTiming23Rescued += o.nTiming23Rescued;
        nDirectPass += o.nDirectPass; nEmuPass += o.nEmuPass;
        nEmuBothPass += o.nEmuBothPass; nEmuCompared += o.nEmuCompared;
        if (o.maxAbsDiffNs > maxAbsDiffNs) maxAbsDiffNs = o.maxAbsDiffNs;
        for (int s = 0; s < kNumStations; ++s) {
            for (int b = 0; b < 6; ++b) stationStatusCounts[s][b] += o.stationStatusCounts[s][b];
        }
    }
};

struct T2ClosurePeriodHists {
    bool initialized{false};
    std::string period;
    FastHist1D hT0DownAll, hT0DownPrompt, hT0DownUntrimmedPrompt, hSigmaT0Down;
    FastHist1D hNDownUsed, hNDownStations, hSplitDiffPrompt, hSplitPullPrompt;
    FastHist1D hTrimShiftAll, hPs23AbDt0, hChi2NdofAll, hChi2NdofPrompt;
    FastHist1D hChi2NdofGeomSb, hChi2NdofShowerSb;
    FastHist1D hVn0DtPrompt, hVn1DtPrompt, hVn0DtGeom, hVn1DtGeom;
    FastHist1D hVn0PullPrompt, hVn1PullPrompt, hVn0PullGeom, hVn1PullGeom;
    FastHist1D hBeta;
    std::array<FastHist1D, kNumChannels> hLooRes, hLooPull;
    std::array<FastHist1D, 4> hLowPzVn0Dt, hLowPzVn1Dt, hLowPzVnDt10, hLowPzChi2Ndof, hLowPzT0Down;
    std::array<uint64_t, 7> lowPzVnJointCounts{};
    FastProfile1D pTiming01DiffVsX, pTiming23DiffVsX;
    std::array<FastHist1D, kNumChannels> hEmuMinusDirect, hEmuMinusDirectWide;
    FastHist1D hEmuZoneBRes, hEmuZoneBResWide, hEmuT0DownRes;
    uint64_t nEmuDirectPass{0}, nEmuEmuPass{0}, nEmuCompared{0};
    double maxAbsEmuDiffNs{0.0};
    uint64_t stationStatusCounts[kNumStations][6]{};

    void init(const std::string& p) {
        if (initialized) return;
        initialized = true;
        period = p;
        hT0DownAll.init(400, -4.0, 4.0);
        hT0DownPrompt.init(400, -4.0, 4.0);
        hT0DownUntrimmedPrompt.init(400, -4.0, 4.0);
        hSigmaT0Down.init(200, 0.0, 1.0);
        hNDownUsed.init(12, -0.5, 11.5);
        hNDownStations.init(7, -0.5, 6.5);
        hSplitDiffPrompt.init(400, -4.0, 4.0);
        hSplitPullPrompt.init(240, -6.0, 6.0);
        hTrimShiftAll.init(400, -4.0, 4.0);
        hPs23AbDt0.init(200, -1.0, 1.0);
        hChi2NdofAll.init(500, 0.0, 10.0);
        hChi2NdofPrompt.init(500, 0.0, 10.0);
        hChi2NdofGeomSb.init(500, 0.0, 10.0);
        hChi2NdofShowerSb.init(500, 0.0, 10.0);
        hVn0DtPrompt.init(400, -4.0, 4.0);
        hVn1DtPrompt.init(400, -4.0, 4.0);
        hVn0DtGeom.init(400, -4.0, 4.0);
        hVn1DtGeom.init(400, -4.0, 4.0);
        hVn0PullPrompt.init(240, -6.0, 6.0);
        hVn1PullPrompt.init(240, -6.0, 6.0);
        hVn0PullGeom.init(240, -6.0, 6.0);
        hVn1PullGeom.init(240, -6.0, 6.0);
        hBeta.init(200, 0.9, 1.1);
        for (int c = 0; c < kNumChannels; ++c) {
            hLooRes[c].init(400, -4.0, 4.0);
            hLooPull[c].init(240, -6.0, 6.0);
            hEmuMinusDirect[c].init(200, -0.01, 0.01);
            hEmuMinusDirectWide[c].init(400, -2.0, 2.0);
        }
        for (int b = 0; b < 4; ++b) {
            hLowPzVn0Dt[b].init(600, -10.0, 20.0);
            hLowPzVn1Dt[b].init(600, -10.0, 20.0);
            hLowPzVnDt10[b].init(400, -10.0, 10.0);
            hLowPzChi2Ndof[b].init(500, 0.0, 10.0);
            hLowPzT0Down[b].init(400, -4.0, 4.0);
        }
        pTiming01DiffVsX.init(24, -120.0, 120.0);
        pTiming23DiffVsX.init(24, -120.0, 120.0);
        hEmuZoneBRes.init(200, -0.01, 0.01);
        hEmuZoneBResWide.init(400, -2.0, 2.0);
        hEmuT0DownRes.init(200, -0.01, 0.01);
    }

    void mergeFrom(const T2ClosurePeriodHists& o) {
        if (!initialized) init(o.period);
        hT0DownAll.addFrom(o.hT0DownAll);
        hT0DownPrompt.addFrom(o.hT0DownPrompt);
        hT0DownUntrimmedPrompt.addFrom(o.hT0DownUntrimmedPrompt);
        hSigmaT0Down.addFrom(o.hSigmaT0Down);
        hNDownUsed.addFrom(o.hNDownUsed);
        hNDownStations.addFrom(o.hNDownStations);
        hSplitDiffPrompt.addFrom(o.hSplitDiffPrompt);
        hSplitPullPrompt.addFrom(o.hSplitPullPrompt);
        hTrimShiftAll.addFrom(o.hTrimShiftAll);
        hPs23AbDt0.addFrom(o.hPs23AbDt0);
        hChi2NdofAll.addFrom(o.hChi2NdofAll);
        hChi2NdofPrompt.addFrom(o.hChi2NdofPrompt);
        hChi2NdofGeomSb.addFrom(o.hChi2NdofGeomSb);
        hChi2NdofShowerSb.addFrom(o.hChi2NdofShowerSb);
        hVn0DtPrompt.addFrom(o.hVn0DtPrompt);
        hVn1DtPrompt.addFrom(o.hVn1DtPrompt);
        hVn0DtGeom.addFrom(o.hVn0DtGeom);
        hVn1DtGeom.addFrom(o.hVn1DtGeom);
        hVn0PullPrompt.addFrom(o.hVn0PullPrompt);
        hVn1PullPrompt.addFrom(o.hVn1PullPrompt);
        hVn0PullGeom.addFrom(o.hVn0PullGeom);
        hVn1PullGeom.addFrom(o.hVn1PullGeom);
        hBeta.addFrom(o.hBeta);
        for (int c = 0; c < kNumChannels; ++c) {
            hLooRes[c].addFrom(o.hLooRes[c]);
            hLooPull[c].addFrom(o.hLooPull[c]);
            hEmuMinusDirect[c].addFrom(o.hEmuMinusDirect[c]);
            hEmuMinusDirectWide[c].addFrom(o.hEmuMinusDirectWide[c]);
        }
        for (int b = 0; b < 4; ++b) {
            hLowPzVn0Dt[b].addFrom(o.hLowPzVn0Dt[b]);
            hLowPzVn1Dt[b].addFrom(o.hLowPzVn1Dt[b]);
            hLowPzVnDt10[b].addFrom(o.hLowPzVnDt10[b]);
            hLowPzChi2Ndof[b].addFrom(o.hLowPzChi2Ndof[b]);
            hLowPzT0Down[b].addFrom(o.hLowPzT0Down[b]);
        }
        for (size_t k = 0; k < lowPzVnJointCounts.size(); ++k) lowPzVnJointCounts[k] += o.lowPzVnJointCounts[k];
        pTiming01DiffVsX.addFrom(o.pTiming01DiffVsX);
        pTiming23DiffVsX.addFrom(o.pTiming23DiffVsX);
        hEmuZoneBRes.addFrom(o.hEmuZoneBRes);
        hEmuZoneBResWide.addFrom(o.hEmuZoneBResWide);
        hEmuT0DownRes.addFrom(o.hEmuT0DownRes);
        nEmuDirectPass += o.nEmuDirectPass;
        nEmuEmuPass += o.nEmuEmuPass;
        nEmuCompared += o.nEmuCompared;
        if (o.maxAbsEmuDiffNs > maxAbsEmuDiffNs) maxAbsEmuDiffNs = o.maxAbsEmuDiffNs;
        for (int s = 0; s < kNumStations; ++s) {
            for (int b = 0; b < 6; ++b) stationStatusCounts[s][b] += o.stationStatusCounts[s][b];
        }
    }
};

void accumulateT2StationStatusCounts(uint64_t counts[kNumStations][6],
                                     const RawInputArray& raw,
                                     const TimingPmtsRaw& tpmts,
                                     uint64_t wi = 1) noexcept {
    const auto& meta = TimingCalibrator::channelMetadata();
    for (int c = 0; c < kNumChannels; ++c) {
        if (c == static_cast<int>(TimingChannel::Timing01) ||
            c == static_cast<int>(TimingChannel::Timing23)) continue;
        if (!raw[c].present) continue;
        counts[static_cast<int>(meta[c].station)][waveformStatusBucket(raw[c].rawStatus)] += wi;
    }
    const int sTim = static_cast<int>(TimingCalib::TimingStation::Timing);
    for (int p = 0; p < 4; ++p) counts[sTim][waveformStatusBucket(tpmts.status[p])] += wi;
}

void writeT2DctrTree(TFile* targetFile, const std::string& treeName, std::vector<T2DctrRecord>& recs) {
    std::sort(recs.begin(), recs.end(), [](const T2DctrRecord& a, const T2DctrRecord& b) {
        if (a.run != b.run) return a.run < b.run;
        return a.eventID < b.eventID;
    });
    targetFile->cd();
    TTree* t = new TTree(treeName.c_str(), "Unblinded CR-LowPz DCTR timing closure features (pz < 90 GeV)");
    T2DctrRecord rec;
    t->Branch("t0_down", &rec.t0_down);
    t->Branch("chi2_ndof", &rec.chi2_ndof);
    t->Branch("split_dt", &rec.split_dt);
    t->Branch("vn0_dt", &rec.vn0_dt);
    t->Branch("vn1_dt", &rec.vn1_dt);
    t->Branch("dt10", &rec.dt10);
    t->Branch("q_vn0", &rec.q_vn0);
    t->Branch("q_vn1", &rec.q_vn1);
    t->Branch("r_vn", &rec.r_vn);
    t->Branch("pz", &rec.pz);
    t->Branch("run", &rec.run);
    t->Branch("eventID", &rec.eventID);
    t->Branch("weight", &rec.weight);
    t->Branch("is_blinded", &rec.is_blinded);
    t->Branch("is_kin_sr", &rec.is_kin_sr);
    t->Branch("q0_red", &rec.q0_red);
    t->Branch("q1_red", &rec.q1_red);
    for (const auto& item : recs) {
        rec = item;
        t->Fill();
    }
    t->Write();
}

class ConsumerT2 final : public IEventConsumer {
public:
    ConsumerT2(const EngineConfig& cfg,
               unsigned int nSlots,
               const std::shared_ptr<const TimingCalibrator>& calib)
        : m_doMcScan(cfg.isMC() && (cfg.t2Mode == "mc-scan" || cfg.t2Mode == "both")),
          m_doClosure(cfg.t2Mode == "closure-eval" || cfg.t2Mode == "both"),
          m_applySmearing(cfg.applySmearing),
          m_applyCommonMode(cfg.applyCommonMode),
          m_useDiagCov(cfg.useDiagCov),
          m_emulateDataHw(cfg.emulateDataHw && cfg.isMC()),
          m_exportDctr(cfg.exportDctrTree),
          m_recordProb(cfg.t2RecordProb),
          m_eraPolicy(cfg.eraPolicy),
          m_calib(calib),
          m_slotMc(nSlots),
          m_slotMcRecs(nSlots),
          m_slotClosureRuns(nSlots),
          m_slotClosurePers(nSlots),
          m_slotDctr(nSlots),
          m_slotDctrEmu(nSlots) {}

    std::string name() const override { return "t2"; }

    void onStage1(unsigned int slot, const SharedEventContext& ctx) override {
        if (ctx.isCosmic) return;
        if (m_doMcScan && ctx.isMC) {
            auto& d = m_slotMc[slot][ctx.run];
            if (!d.initialized) {
                d.init(ctx.run);
                d.hasVeto11 = ctx.schema.hasNativeVeto11;
                d.hasPreshower23 = ctx.schema.hasPreshower23;
                d.hasMuon = ctx.schema.hasMuon;
                d.hasReducedCharge = ctx.schema.hasReducedCharge;
            }
            ++d.nTotal;
        }
        if (m_doClosure) {
            auto& s = m_slotClosureRuns[slot][ctx.run];
            if (!s.initialized) s.init(ctx.run, ctx.isMC);
            ++s.nTotal;
            if (!ctx.isMC && !ctx.grlGood) ++s.nGrlFail;
            else if (!ctx.isMC && ctx.distColl != 0) ++s.nNonColliding;
        }
    }

    void onBlinded(unsigned int slot, const SharedEventContext& ctx) override {
        if (ctx.isCosmic || !m_doClosure) return;
        if (!ctx.isMC && (!ctx.grlGood || ctx.distColl != 0)) return;
        auto& s = m_slotClosureRuns[slot][ctx.run];
        if (!s.initialized) s.init(ctx.run, ctx.isMC);
        ++s.nBlinded;
    }

    void onUnblindedEvent(unsigned int slot, SharedEventContext& ctx) override {
        if (ctx.isCosmic || ctx.longTracks < 1) return;
        if (!ctx.isMC && (!ctx.grlGood || ctx.distColl != 0)) return;

        const auto& tk = ctx.tk;
        const auto& raw = ctx.raw;
        const auto& meta = TimingCalibrator::channelMetadata();
        const int i0 = static_cast<int>(TimingChannel::VetoNu0);
        const int i1 = static_cast<int>(TimingChannel::VetoNu1);
        const bool isKinSr = ctx.isKinematicSR;
        const bool isClean1Trk =
            (ctx.longTracks == 1) &&
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 30.0 &&
            tk.leadNLayers >= 6 &&
            std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
            std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
            tk.validPos[3];
        const bool isCrLowPz =
            (ctx.longTracks == 1) &&
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 25.0 && tk.leadPz0GeV < 90.0 &&
            tk.leadNLayers >= 6 &&
            std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
            std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
            tk.validPos[3] && !isKinSr;

        if (m_doMcScan && ctx.isMC) {
            auto& rd = m_slotMc[slot][ctx.run];
            if (!rd.initialized) {
                rd.init(ctx.run);
                rd.hasVeto11 = ctx.schema.hasNativeVeto11;
                rd.hasPreshower23 = ctx.schema.hasPreshower23;
                rd.hasMuon = ctx.schema.hasMuon;
                rd.hasReducedCharge = ctx.schema.hasReducedCharge;
            }
            if (ctx.longTracks == 1) ++rd.nLt1;
            if (isKinSr) ++rd.nKinSr;

            if (isClean1Trk) {
                ++rd.nCleanMuon;
                for (int c = 0; c < kNumChannels; ++c) {
                    const auto& in = raw[c];
                    if (!in.present || !in.goodStatus) continue;
                    const int pIdx = kChannelPlaneIdx[c];
                    if (!tk.validPos[pIdx] || std::abs(in.xMm) >= 120.0 || std::abs(in.yMm) >= 120.0) continue;
                    if (in.rawCharge <= meta[c].mipThresholdPC || !std::isfinite(in.localTime) || in.localTime <= 20.0) continue;
                    if (c == static_cast<int>(TimingChannel::Timing01) && in.yMm >= -5.0) continue;
                    if (c == static_cast<int>(TimingChannel::Timing23) && in.yMm <= 5.0) continue;
                    rd.hLoc[c].fill(in.localTime);
                }
                for (int p = 0; p < 4; ++p) {
                    if (!TimingCalibrator::isGoodTimingWaveformStatus(ctx.tpmts.status[p])) continue;
                    if (!std::isfinite(ctx.tpmts.loc[p]) || ctx.tpmts.loc[p] <= 20.0 || ctx.tpmts.qRaw[p] <= 20.0) continue;
                    if (std::abs(tk.x[3]) >= 120.0 || std::abs(tk.y[3]) >= 120.0) continue;
                    if (p < 2 && tk.y[3] >= -5.0) continue;
                    if (p >= 2 && tk.y[3] <= 5.0) continue;
                    rd.hTimingPmtLoc[p].fill(ctx.tpmts.loc[p]);
                }
                const bool skipPrescale = ctx.isReplay && (ctx.replayWeight > 1.0f);
                if (skipPrescale || !(m_recordProb < 1.0 && deterministicUniform01(ctx.run, ctx.eventID, 0x2468ace13579bdf0ULL) >= m_recordProb)) {
                    T2McMuonRecord rec;
                    rec.run = ctx.run;
                    rec.eventID = ctx.eventID;
                    rec.is_kin_sr = isKinSr ? 1 : 0;
                    rec.pz0_lead_gev = static_cast<float>(tk.leadPz0GeV);
                    rec.r_max_mm = static_cast<float>(tk.leadRMax);
                    rec.r_vn_mm = tk.validPos[0] ? static_cast<float>(std::hypot(tk.x[0], tk.y[0])) : kNaNF;
                    rec.theta_mrad = static_cast<float>(tk.leadThetaMrad);
                    for (int p = 0; p < 8; ++p) {
                        rec.trk_x[p] = static_cast<float>(tk.x[p]);
                        rec.trk_y[p] = static_cast<float>(tk.y[p]);
                    }
                    for (int c = 0; c < kNumChannels; ++c) {
                        rec.loc[c] = raw[c].present ? static_cast<float>(raw[c].localTime) : kNaNF;
                        rec.q_raw[c] = raw[c].present ? static_cast<float>(raw[c].rawCharge) : kNaNF;
                        rec.width[c] = raw[c].present ? static_cast<float>(raw[c].width) : kNaNF;
                        rec.good_st[c] = (raw[c].present && raw[c].goodStatus) ? 1 : 0;
                    }
                    for (int p = 0; p < 4; ++p) {
                        rec.tpmt_loc[p] = ctx.tpmts.loc[p];
                        rec.tpmt_q[p] = ctx.tpmts.qRaw[p];
                        rec.tpmt_good[p] = TimingCalibrator::isGoodTimingWaveformStatus(ctx.tpmts.status[p]) ? 1 : 0;
                        rec.tpmt_status[p] = ctx.tpmts.status[p];
                    }
                    m_slotMcRecs[slot].push_back(rec);
                }
            }
        }

        if (!m_doClosure || !m_calib) return;

        auto& rs = m_slotClosureRuns[slot][ctx.run];
        if (!rs.initialized) rs.init(ctx.run, ctx.isMC);

        const auto& evt = ctx.evt;
        const auto& covCache = ctx.covCache;
        const auto& down = ctx.down;
        ctx.ensureDownNoPS23();
        const bool pairedBothValid = down.valid && ctx.downNoPS23.valid;
        const double pairedDeltaT0 = pairedBothValid ? (down.t0Ns - ctx.downNoPS23.t0Ns) : kNaN;

        const double w = ctx.isReplay ? static_cast<double>(ctx.replayWeight) : 1.0;
        const uint64_t wi = static_cast<uint64_t>(std::llround(std::max(1.0, w)));

        if (isKinSr) {
            rs.nKinSr += wi;
            if (down.valid && down.nUsed >= 2) rs.nKinSrValidT0Down += wi;
            if (down.passesStationGuard) rs.nKinSrPassStationGuard += wi;
            if (down.postTrimUnwrapAnomaly) rs.nKinSrPostTrimUnwrapAnom += wi;
            if (down.postTrimSuspect16Ns) rs.nKinSrPostTrimSuspect16Ns += wi;
            const int iV20 = static_cast<int>(TimingChannel::Veto20);
            const int iV21 = static_cast<int>(TimingChannel::Veto21);
            if (evt.channels[iV20].valid || evt.channels[iV21].valid) rs.nKinSrValidVeto2Only += wi;
        }

        if (!isClean1Trk && !isCrLowPz) return;

        const std::string per = ctx.covPeriod;
        auto& ph = m_slotClosurePers[slot][per];
        if (!ph.initialized) ph.init(per);

        accumulateT2StationStatusCounts(rs.stationStatusCounts, raw, ctx.tpmts, wi);
        accumulateT2StationStatusCounts(ph.stationStatusCounts, raw, ctx.tpmts, wi);

        const int iT01 = static_cast<int>(TimingChannel::Timing01);
        const int iT23 = static_cast<int>(TimingChannel::Timing23);
        if (raw[iT01].present && raw[iT01].goodStatus) {
            rs.nTiming01Valid += wi;
            if (raw[iT01].singlePmtRescued) rs.nTiming01Rescued += wi;
        }
        if (raw[iT23].present && raw[iT23].goodStatus) {
            rs.nTiming23Valid += wi;
            if (raw[iT23].singlePmtRescued) rs.nTiming23Rescued += wi;
        }

        if (tk.validPos[3] && std::abs(tk.x[3]) < 120.0 && std::abs(tk.y[3]) < 120.0) {
            const bool g0 = TimingCalibrator::isGoodTimingWaveformStatus(ctx.tpmts.status[0]);
            const bool g1 = TimingCalibrator::isGoodTimingWaveformStatus(ctx.tpmts.status[1]);
            const bool g2 = TimingCalibrator::isGoodTimingWaveformStatus(ctx.tpmts.status[2]);
            const bool g3 = TimingCalibrator::isGoodTimingWaveformStatus(ctx.tpmts.status[3]);
            const bool same01 = TimingCalibrator::isDigitizer2Status(ctx.tpmts.status[0]) ==
                                TimingCalibrator::isDigitizer2Status(ctx.tpmts.status[1]);
            const bool same23 = TimingCalibrator::isDigitizer2Status(ctx.tpmts.status[2]) ==
                                TimingCalibrator::isDigitizer2Status(ctx.tpmts.status[3]);
            if (tk.y[3] < -5.0 && g0 && g1 && same01 && ctx.tpmts.qRaw[0] > 20.0f && ctx.tpmts.qRaw[1] > 20.0f) {
                if (ctx.isMC) {
                    if (std::isfinite(ctx.tpmts.loc[0]) && std::isfinite(ctx.tpmts.loc[1]) &&
                        ctx.tpmts.loc[0] > 20.0f && ctx.tpmts.loc[1] > 20.0f) {
                        const double d = static_cast<double>(ctx.tpmts.loc[1]) - static_cast<double>(ctx.tpmts.loc[0]);
                        if (std::abs(d) < 10.0) ph.pTiming01DiffVsX.fill(tk.x[3], d, w);
                    }
                } else if (std::isfinite(ctx.tpmts.bcid[0]) && std::isfinite(ctx.tpmts.bcid[1])) {
                    const double d = TimingCalibrator::wrapLhcClock(
                        static_cast<double>(ctx.tpmts.bcid[1]) - static_cast<double>(ctx.tpmts.bcid[0]));
                    if (std::abs(d) < 10.0) ph.pTiming01DiffVsX.fill(tk.x[3], d, w);
                }
            }
            if (tk.y[3] > 5.0 && g2 && g3 && same23 && ctx.tpmts.qRaw[2] > 20.0f && ctx.tpmts.qRaw[3] > 20.0f) {
                if (ctx.isMC) {
                    if (std::isfinite(ctx.tpmts.loc[2]) && std::isfinite(ctx.tpmts.loc[3]) &&
                        ctx.tpmts.loc[2] > 20.0f && ctx.tpmts.loc[3] > 20.0f) {
                        const double d = static_cast<double>(ctx.tpmts.loc[3]) - static_cast<double>(ctx.tpmts.loc[2]);
                        if (std::abs(d) < 10.0) ph.pTiming23DiffVsX.fill(tk.x[3], d, w);
                    }
                } else if (std::isfinite(ctx.tpmts.bcid[2]) && std::isfinite(ctx.tpmts.bcid[3])) {
                    const double d = TimingCalibrator::wrapLhcClock(
                        static_cast<double>(ctx.tpmts.bcid[3]) - static_cast<double>(ctx.tpmts.bcid[2]));
                    if (std::abs(d) < 10.0) ph.pTiming23DiffVsX.fill(tk.x[3], d, w);
                }
            }
        }

        const bool inVnFid = tk.validPos[0] && std::abs(tk.x[0]) < 120.0 && std::abs(tk.y[0]) < 120.0;
        const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;

        TimingCalib::EventTimingOutput evtEmu;
        TimingCalib::DownstreamRefResult downEmu;
        bool hasEmu = false;
        if (m_emulateDataHw && ctx.isMC) {
            int repRun = -1;
            TimingCalib::McHardwareEmulationOptions emuOpts;
            emuOpts.applySmearing = m_applySmearing;
            emuOpts.applyCommonMode = m_applyCommonMode;
            emuOpts.applyDataTofAndTimeWalk = m_calib->hasTofMaps();
            emuOpts.applyDig2StatusBit = true;
            const auto emuRaw = m_calib->emulateDataHardwareTimingOnMC(
                ctx.run, ctx.eventID, raw, repRun, emuOpts, m_eraPolicy);
            if (repRun > 0) {
                hasEmu = true;
                evtEmu = m_calib->calibrateDataEvent(repRun, emuRaw, m_calib->hasTofMaps(), true);
                const std::string perEmu = !evtEmu.resolvedTargetPeriod.empty() ? evtEmu.resolvedTargetPeriod : per;
                const auto covModelEmu = m_useDiagCov
                    ? TimingCalib::TimingCovarianceModel::diagonal()
                    : m_calib->periodCovarianceModel(perEmu);
                const auto covCacheEmu = TimingCalibrator::buildEventCovarianceCache(evtEmu, covModelEmu);
                downEmu = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evtEmu, covCacheEmu, DownstreamMode::Trimmed3Sigma, leadYTrig, &emuRaw,
                    kMaskDownWithPS23, 0u);
                const bool dirPass = down.valid && down.passesStationGuard && !down.postTrimUnwrapAnomaly;
                const bool emuPass = downEmu.valid && downEmu.passesStationGuard && !downEmu.postTrimUnwrapAnomaly;
                if (dirPass) { ++rs.nDirectPass; ++ph.nEmuDirectPass; }
                if (emuPass) { ++rs.nEmuPass; ++ph.nEmuEmuPass; }
                if (dirPass && emuPass) ++rs.nEmuBothPass;
                if (dirPass) {
                    if (downEmu.valid) ph.hEmuT0DownRes.fill(downEmu.t0Ns - down.t0Ns);
                    for (int c = 0; c < kNumChannels; ++c) {
                        if (evt.channels[c].valid && evtEmu.channels[c].valid &&
                            std::isfinite(evt.channels[c].tCalNs) && std::isfinite(evtEmu.channels[c].tCalNs)) {
                            const double diff = evtEmu.channels[c].tCalNs - evt.channels[c].tCalNs;
                            ph.hEmuMinusDirect[c].fill(diff);
                            ph.hEmuMinusDirectWide[c].fill(diff);
                            ++rs.nEmuCompared;
                            ++ph.nEmuCompared;
                            const double ad = std::abs(diff);
                            if (ad > rs.maxAbsDiffNs) rs.maxAbsDiffNs = ad;
                            if (ad > ph.maxAbsEmuDiffNs) ph.maxAbsEmuDiffNs = ad;
                        }
                    }
                    const double dt0Emu = (downEmu.valid && evtEmu.channels[i0].valid) ? (evtEmu.channels[i0].tCalNs - downEmu.t0Ns) : kNaN;
                    const double dt1Emu = (downEmu.valid && evtEmu.channels[i1].valid) ? (evtEmu.channels[i1].tCalNs - downEmu.t0Ns) : kNaN;
                    if (std::isfinite(ctx.dt0) && std::isfinite(dt0Emu) && ctx.dt0 > 1.5) {
                        ph.hEmuZoneBRes.fill(dt0Emu - ctx.dt0);
                        ph.hEmuZoneBResWide.fill(dt0Emu - ctx.dt0);
                    }
                    if (std::isfinite(ctx.dt1) && std::isfinite(dt1Emu) && ctx.dt1 > 1.5) {
                        ph.hEmuZoneBRes.fill(dt1Emu - ctx.dt1);
                        ph.hEmuZoneBResWide.fill(dt1Emu - ctx.dt1);
                    }
                }
            }
        }

        if (isCrLowPz) {
            if (!ctx.isMC && (!(tk.leadPz0GeV < 90.0) || isKinSr)) {
                throw std::logic_error("TimingBlinding violation in ConsumerT2 CR-LowPz!");
            }
            const int pBin = (tk.leadPz0GeV < 45.0) ? 0 : ((tk.leadPz0GeV < 68.0) ? 1 : 2);
            const bool downClean = down.valid && down.passesStationGuard && !down.postTrimUnwrapAnomaly;
            if (downClean) {
                ph.hLowPzT0Down[pBin].fill(down.t0Ns, w);
                ph.hLowPzT0Down[3].fill(down.t0Ns, w);
                if (down.ndof >= 1) {
                    const double c2nd = down.chi2 / static_cast<double>(down.ndof);
                    ph.hLowPzChi2Ndof[pBin].fill(c2nd, w);
                    ph.hLowPzChi2Ndof[3].fill(c2nd, w);
                }
                if (inVnFid) {
                    const bool v0Ok = evt.channels[i0].valid && std::isfinite(ctx.dt0) &&
                                      std::isfinite(raw[i0].rawCharge) && raw[i0].rawCharge >= 30.0;
                    const bool v1Ok = evt.channels[i1].valid && std::isfinite(ctx.dt1) &&
                                      std::isfinite(raw[i1].rawCharge) && raw[i1].rawCharge >= 30.0;
                    if (v0Ok) { ph.hLowPzVn0Dt[pBin].fill(ctx.dt0, w); ph.hLowPzVn0Dt[3].fill(ctx.dt0, w); }
                    if (v1Ok) { ph.hLowPzVn1Dt[pBin].fill(ctx.dt1, w); ph.hLowPzVn1Dt[3].fill(ctx.dt1, w); }
                    if (v0Ok && v1Ok) {
                        const double dt10 = ctx.dt1 - ctx.dt0;
                        ph.hLowPzVnDt10[pBin].fill(dt10, w);
                        ph.hLowPzVnDt10[3].fill(dt10, w);
                        ph.lowPzVnJointCounts[0] += wi;
                        if (ctx.dt0 > 1.5) ph.lowPzVnJointCounts[1] += wi;
                        if (ctx.dt1 > 1.5) ph.lowPzVnJointCounts[2] += wi;
                        if (ctx.dt0 > 1.5 && ctx.dt1 > 1.5) ph.lowPzVnJointCounts[3] += wi;
                        if (ctx.dt0 > 2.5) ph.lowPzVnJointCounts[4] += wi;
                        if (ctx.dt1 > 2.5) ph.lowPzVnJointCounts[5] += wi;
                        if (ctx.dt0 > 2.5 && ctx.dt1 > 2.5) ph.lowPzVnJointCounts[6] += wi;
                    }
                    if (m_exportDctr) {
                        T2DctrRecord drec;
                        drec.run = ctx.run;
                        drec.eventID = ctx.eventID;
                        drec.t0_down = static_cast<float>(down.t0Ns);
                        drec.chi2_ndof = (down.ndof >= 1) ? static_cast<float>(down.chi2 / static_cast<double>(down.ndof)) : kNaNF;
                        drec.split_dt = down.splitValid ? static_cast<float>(down.splitDiffNs) : kNaNF;
                        drec.vn0_dt = static_cast<float>(ctx.dt0);
                        drec.vn1_dt = static_cast<float>(ctx.dt1);
                        drec.dt10 = (std::isfinite(ctx.dt0) && std::isfinite(ctx.dt1)) ? static_cast<float>(ctx.dt1 - ctx.dt0) : kNaNF;
                        drec.q_vn0 = static_cast<float>(raw[i0].rawCharge);
                        drec.q_vn1 = static_cast<float>(raw[i1].rawCharge);
                        drec.r_vn = static_cast<float>(std::hypot(tk.x[0], tk.y[0]));
                        drec.pz = static_cast<float>(tk.leadPz0GeV);
                        drec.weight = ctx.replayWeight;
                        drec.is_blinded = 0;
                        drec.is_kin_sr = 0;
                        drec.q0_red = ctx.eval0.effectiveRedQ;
                        drec.q1_red = ctx.eval1.effectiveRedQ;
                        m_slotDctr[slot].push_back(drec);
                    }
                }
            }
            if (m_exportDctr && hasEmu && inVnFid &&
                downEmu.valid && downEmu.passesStationGuard && !downEmu.postTrimUnwrapAnomaly) {
                const double dt0Emu = evtEmu.channels[i0].valid ? (evtEmu.channels[i0].tCalNs - downEmu.t0Ns) : kNaN;
                const double dt1Emu = evtEmu.channels[i1].valid ? (evtEmu.channels[i1].tCalNs - downEmu.t0Ns) : kNaN;
                T2DctrRecord drec;
                drec.run = ctx.run;
                drec.eventID = ctx.eventID;
                drec.t0_down = static_cast<float>(downEmu.t0Ns);
                drec.chi2_ndof = (downEmu.ndof >= 1) ? static_cast<float>(downEmu.chi2 / static_cast<double>(downEmu.ndof)) : kNaNF;
                drec.split_dt = downEmu.splitValid ? static_cast<float>(downEmu.splitDiffNs) : kNaNF;
                drec.vn0_dt = static_cast<float>(dt0Emu);
                drec.vn1_dt = static_cast<float>(dt1Emu);
                drec.dt10 = (std::isfinite(dt0Emu) && std::isfinite(dt1Emu)) ? static_cast<float>(dt1Emu - dt0Emu) : kNaNF;
                drec.q_vn0 = static_cast<float>(raw[i0].rawCharge);
                drec.q_vn1 = static_cast<float>(raw[i1].rawCharge);
                drec.r_vn = static_cast<float>(std::hypot(tk.x[0], tk.y[0]));
                drec.pz = static_cast<float>(tk.leadPz0GeV);
                drec.weight = ctx.replayWeight;
                drec.is_blinded = 0;
                drec.is_kin_sr = 0;
                drec.q0_red = ctx.eval0.effectiveRedQ;
                drec.q1_red = ctx.eval1.effectiveRedQ;
                m_slotDctrEmu[slot].push_back(drec);
            }
        }

        if (!isClean1Trk) return;
        rs.nClean1Trk += static_cast<uint64_t>(std::llround(std::max(1.0, w)));

        const auto speed = TimingCalibrator::fitSpeedAndArrivalCached(
            evt, covCache, TimingCalibrator::defaultPrimaryMask());

        if (down.valid) {
            ph.hT0DownAll.fill(down.t0Ns, w);
            ph.hSigmaT0Down.fill(down.sigmaT0Ns, w);
            ph.hNDownUsed.fill(static_cast<double>(down.nUsed), w);
            ph.hNDownStations.fill(static_cast<double>(down.nStationsUsed), w);
            ph.hTrimShiftAll.fill(down.trimShiftNs, w);
            if (pairedBothValid) ph.hPs23AbDt0.fill(pairedDeltaT0, w);
            if (down.ndof >= 1) {
                const double c2nd = down.chi2 / static_cast<double>(down.ndof);
                ph.hChi2NdofAll.fill(c2nd, w);
                if (raw[8].present && raw[9].present && (raw[8].rawCharge + raw[9].rawCharge > 20.0)) {
                    ph.hChi2NdofShowerSb.fill(c2nd, w);
                }
            }
        }
        if (speed.valid) ph.hBeta.fill(speed.beta, w);

        const bool isCrGeom =
            std::isfinite(tk.leadRMax) && std::isfinite(tk.leadThetaMrad) &&
            ((tk.leadRMax >= 95.0 && tk.leadRMax < 130.0) || (tk.leadThetaMrad >= 25.0 && tk.leadThetaMrad < 55.0)) &&
            tk.validPos[0] && std::abs(tk.x[0]) < 120.0 && std::abs(tk.y[0]) < 120.0;

        if (isCrGeom && down.valid) {
            if (down.ndof >= 1) ph.hChi2NdofGeomSb.fill(down.chi2 / static_cast<double>(down.ndof), w);
            if (evt.channels[i0].valid && evt.channels[i0].aboveMip) {
                ph.hVn0DtGeom.fill(ctx.dt0, w);
                if (std::isfinite(ctx.pull0)) ph.hVn0PullGeom.fill(ctx.pull0, w);
            }
            if (evt.channels[i1].valid && evt.channels[i1].aboveMip) {
                ph.hVn1DtGeom.fill(ctx.dt1, w);
                if (std::isfinite(ctx.pull1)) ph.hVn1PullGeom.fill(ctx.pull1, w);
            }
        }

        if (down.valid && inVnFid) {
            const bool p0Ok = evt.channels[i0].valid && evt.channels[i0].aboveMip && std::abs(ctx.dt0) <= 1.5;
            const bool p1Ok = evt.channels[i1].valid && evt.channels[i1].aboveMip && std::abs(ctx.dt1) <= 1.5;
            if (p0Ok && p1Ok) {
                ph.hT0DownPrompt.fill(down.t0Ns, w);
                ph.hT0DownUntrimmedPrompt.fill(down.t0UntrimmedNs, w);
                if (down.splitValid) {
                    ph.hSplitDiffPrompt.fill(down.splitDiffNs, w);
                    ph.hSplitPullPrompt.fill(down.splitPull, w);
                }
                if (down.ndof >= 1) ph.hChi2NdofPrompt.fill(down.chi2 / static_cast<double>(down.ndof), w);
            }
            if (p0Ok) {
                ph.hVn0DtPrompt.fill(ctx.dt0, w);
                if (std::isfinite(ctx.pull0)) ph.hVn0PullPrompt.fill(ctx.pull0, w);
            }
            if (p1Ok) {
                ph.hVn1DtPrompt.fill(ctx.dt1, w);
                if (std::isfinite(ctx.pull1)) ph.hVn1PullPrompt.fill(ctx.pull1, w);
            }
        }

        const auto allLoo = TimingCalibrator::fitAllLeaveOneOutPullsCached(
            evt, covCache, TimingCalibrator::defaultPrimaryMask());
        for (int c = 2; c < kNumChannels; ++c) {
            const auto& cr = evt.channels[c];
            if (!cr.valid || !cr.aboveMip) continue;
            const int pIdx = kChannelPlaneIdx[c];
            if (!tk.validPos[pIdx] || std::abs(raw[c].xMm) >= 120.0 || std::abs(raw[c].yMm) >= 120.0) continue;
            if (c == static_cast<int>(TimingChannel::Timing01) && raw[c].yMm >= -5.0) continue;
            if (c == static_cast<int>(TimingChannel::Timing23) && raw[c].yMm <= 5.0) continue;
            const auto& loo = allLoo[c];
            if (!loo.valid || loo.nUsed < 2) continue;
            ph.hLooRes[c].fill(loo.residualNs, w);
            if (std::isfinite(loo.sigmaDiffNs) && loo.sigmaDiffNs > 0.0) ph.hLooPull[c].fill(loo.pull, w);
        }
    }

    void onReplayRunLedger(const VaultV1RunLedgerRow& r) override {
        if (r.is_cosmic) return;
        if (m_doMcScan && r.is_mc) {
            auto& d = m_mergedMc[r.run];
            if (!d.initialized) {
                d.init(r.run);
                d.hasVeto11 = (r.has_veto11 != 0);
                d.hasPreshower23 = (r.has_ps23 != 0);
                d.hasMuon = (r.has_muon != 0);
                d.hasReducedCharge = (r.has_reduced_charge != 0);
            }
            d.nTotal += r.n_total;
        }
        if (m_doClosure) {
            auto& s = m_mergedClosureRuns[r.run];
            if (!s.initialized) s.init(r.run, r.is_mc != 0);
            s.nTotal += r.n_total;
            s.nGrlFail += r.n_grl_fail;
            s.nNonColliding += r.n_non_colliding;
            s.nBlinded += r.n_blinded_sr_zoneb;
        }
    }

    void mergeSlots() override {
        for (size_t s = 0; s < m_slotMc.size(); ++s) {
            for (const auto& [r, d] : m_slotMc[s]) m_mergedMc[r].mergeFrom(d);
            m_mergedMcRecs.insert(m_mergedMcRecs.end(), m_slotMcRecs[s].begin(), m_slotMcRecs[s].end());
            for (const auto& [r, d] : m_slotClosureRuns[s]) m_mergedClosureRuns[r].mergeFrom(d);
            for (const auto& [p, d] : m_slotClosurePers[s]) m_mergedClosurePers[p].mergeFrom(d);
            m_mergedDctr.insert(m_mergedDctr.end(), m_slotDctr[s].begin(), m_slotDctr[s].end());
            m_mergedDctrEmu.insert(m_mergedDctrEmu.end(), m_slotDctrEmu[s].begin(), m_slotDctrEmu[s].end());
        }
        std::sort(m_mergedMcRecs.begin(), m_mergedMcRecs.end(), [](const T2McMuonRecord& a, const T2McMuonRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            return a.eventID < b.eventID;
        });
        auto cmpDctr = [](const T2DctrRecord& a, const T2DctrRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            return a.eventID < b.eventID;
        };
        std::sort(m_mergedDctr.begin(), m_mergedDctr.end(), cmpDctr);
        std::sort(m_mergedDctrEmu.begin(), m_mergedDctrEmu.end(), cmpDctr);
    }

    void writeOutputs(const EngineConfig& cfg) override {
        const auto& meta = TimingCalibrator::channelMetadata();

        if (m_doMcScan) {
            std::string outPath = cfg.outT2McScan;
            if (outPath.empty() && !cfg.outputDir.empty()) {
                outPath = (std::filesystem::path(cfg.outputDir) / "t2_mc_scan.root").string();
            }
            if (!outPath.empty()) {
                const auto parent = std::filesystem::path(outPath).parent_path();
                if (!parent.empty()) std::filesystem::create_directories(parent);
                auto outFile = ScannerIo::openOutputRootZstd3(outPath);
                TTree* sum = new TTree("mc_summary", "MC timing scan per-run summary");
                int run = 0;
                uint64_t nTotal = 0, nLt1 = 0, nCleanMuon = 0, nKinSr = 0;
                bool hasV11 = false, hasPs23 = false, hasMu = false, hasRedQ = false;
                sum->Branch("run", &run);
                sum->Branch("n_total", &nTotal);
                sum->Branch("n_lt1", &nLt1);
                sum->Branch("n_clean_muon", &nCleanMuon);
                sum->Branch("n_kin_sr", &nKinSr);
                sum->Branch("has_veto11", &hasV11);
                sum->Branch("has_preshower23", &hasPs23);
                sum->Branch("has_muon", &hasMu);
                sum->Branch("has_reduced_charge", &hasRedQ);
                for (const auto& [r, d] : m_mergedMc) {
                    run = r; nTotal = d.nTotal; nLt1 = d.nLt1; nCleanMuon = d.nCleanMuon; nKinSr = d.nKinSr;
                    hasV11 = d.hasVeto11; hasPs23 = d.hasPreshower23; hasMu = d.hasMuon; hasRedQ = d.hasReducedCharge;
                    sum->Fill();
                    TDirectory* rdir = outFile->mkdir(("run_" + std::to_string(r)).c_str());
                    rdir->cd();
                    for (int c = 0; c < kNumChannels; ++c) {
                        TH1D h = d.hLoc[c].toTH1D(std::string("h_loc_") + meta[c].name, std::string(meta[c].name) + " localtime;ns;Events");
                        if (h.GetEntries() > 0) h.Write();
                    }
                    for (int p = 0; p < 4; ++p) {
                        TH1D h = d.hTimingPmtLoc[p].toTH1D("h_loc_Timing" + std::to_string(p), "Timing" + std::to_string(p) + " localtime;ns;Events");
                        if (h.GetEntries() > 0) h.Write();
                    }
                    outFile->cd();
                }
                sum->Write();

                TTree* ev = new TTree("mc_muons", "Clean MC 1-track muons for slope/resolution calibration");
                T2McMuonRecord rec;
                ev->Branch("run", &rec.run);
                ev->Branch("eventID", &rec.eventID);
                ev->Branch("is_kin_sr", &rec.is_kin_sr);
                ev->Branch("pz0_lead_gev", &rec.pz0_lead_gev);
                ev->Branch("r_max_mm", &rec.r_max_mm);
                ev->Branch("r_vn_mm", &rec.r_vn_mm);
                ev->Branch("theta_mrad", &rec.theta_mrad);
                ev->Branch("trk_x", rec.trk_x, "trk_x[8]/F");
                ev->Branch("trk_y", rec.trk_y, "trk_y[8]/F");
                ev->Branch("loc", rec.loc, "loc[14]/F");
                ev->Branch("q_raw", rec.q_raw, "q_raw[14]/F");
                ev->Branch("width", rec.width, "width[14]/F");
                ev->Branch("good_st", rec.good_st, "good_st[14]/b");
                ev->Branch("tpmt_loc", rec.tpmt_loc, "tpmt_loc[4]/F");
                ev->Branch("tpmt_q", rec.tpmt_q, "tpmt_q[4]/F");
                ev->Branch("tpmt_good", rec.tpmt_good, "tpmt_good[4]/b");
                ev->Branch("tpmt_status", rec.tpmt_status, "tpmt_status[4]/I");
                for (const auto& item : m_mergedMcRecs) {
                    rec = item;
                    ev->Fill();
                }
                ev->Write();
                outFile->Close();
            }
        }

        if (m_doClosure) {
            std::string outPath = cfg.outT2Closure;
            if (outPath.empty() && !cfg.outputDir.empty()) {
                outPath = (std::filesystem::path(cfg.outputDir) / "t2_closure.root").string();
            }
            if (!outPath.empty()) {
                const auto parent = std::filesystem::path(outPath).parent_path();
                if (!parent.empty()) std::filesystem::create_directories(parent);
                auto outFile = ScannerIo::openOutputRootZstd3(outPath);

                TTree* sum = new TTree("closure_summary", "Data/MC closure scan summary");
                int run = 0;
                bool isMC = false;
                uint64_t nTotal = 0, nGrlFail = 0, nNonColl = 0, nBlinded = 0, nClean1Trk = 0;
                uint64_t nKinSr = 0, nKinSrValidT0Down = 0, nKinSrPassGuard = 0, nKinSrValidVeto2Only = 0;
                uint64_t nKinSrPostTrimUnwrapAnom = 0, nKinSrPostTrimSuspect16Ns = 0;
                uint64_t nTiming01Valid = 0, nTiming23Valid = 0, nTiming01Rescued = 0, nTiming23Rescued = 0;
                uint64_t nDirectPass = 0, nEmuPass = 0, nEmuBothPass = 0, nEmuCompared = 0;
                double maxAbsEmuDiffNs = 0.0;
                uint64_t stationStatusCounts[kNumStations][6]{};
                sum->Branch("run", &run);
                sum->Branch("is_mc", &isMC);
                sum->Branch("n_total", &nTotal);
                sum->Branch("n_grl_fail", &nGrlFail);
                sum->Branch("n_non_colliding", &nNonColl);
                sum->Branch("n_blinded", &nBlinded);
                sum->Branch("n_clean_1trk", &nClean1Trk);
                sum->Branch("n_kin_sr", &nKinSr);
                sum->Branch("n_kin_sr_valid_t0down", &nKinSrValidT0Down);
                sum->Branch("n_kin_sr_pass_station_guard", &nKinSrPassGuard);
                sum->Branch("n_kin_sr_valid_veto2only", &nKinSrValidVeto2Only);
                sum->Branch("n_kin_sr_post_trim_unwrap_anom", &nKinSrPostTrimUnwrapAnom);
                sum->Branch("n_kin_sr_post_trim_suspect_16ns", &nKinSrPostTrimSuspect16Ns);
                sum->Branch("n_timing01_valid", &nTiming01Valid);
                sum->Branch("n_timing23_valid", &nTiming23Valid);
                sum->Branch("n_timing01_rescued", &nTiming01Rescued);
                sum->Branch("n_timing23_rescued", &nTiming23Rescued);
                sum->Branch("n_direct_pass", &nDirectPass);
                sum->Branch("n_emu_pass", &nEmuPass);
                sum->Branch("n_emu_both_pass", &nEmuBothPass);
                sum->Branch("n_emu_compared", &nEmuCompared);
                sum->Branch("max_abs_emu_diff_ns", &maxAbsEmuDiffNs);
                sum->Branch("station_status_counts", stationStatusCounts, "station_status_counts[6][6]/l");
                for (const auto& [r, s] : m_mergedClosureRuns) {
                    run = r; isMC = s.isMC; nTotal = s.nTotal; nGrlFail = s.nGrlFail;
                    nNonColl = s.nNonColliding; nBlinded = s.nBlinded; nClean1Trk = s.nClean1Trk;
                    nKinSr = s.nKinSr; nKinSrValidT0Down = s.nKinSrValidT0Down;
                    nKinSrPassGuard = s.nKinSrPassStationGuard; nKinSrValidVeto2Only = s.nKinSrValidVeto2Only;
                    nKinSrPostTrimUnwrapAnom = s.nKinSrPostTrimUnwrapAnom;
                    nKinSrPostTrimSuspect16Ns = s.nKinSrPostTrimSuspect16Ns;
                    nTiming01Valid = s.nTiming01Valid; nTiming23Valid = s.nTiming23Valid;
                    nTiming01Rescued = s.nTiming01Rescued; nTiming23Rescued = s.nTiming23Rescued;
                    nDirectPass = s.nDirectPass; nEmuPass = s.nEmuPass;
                    nEmuBothPass = s.nEmuBothPass; nEmuCompared = s.nEmuCompared;
                    maxAbsEmuDiffNs = s.maxAbsDiffNs;
                    for (int st = 0; st < kNumStations; ++st) {
                        for (int b = 0; b < 6; ++b) stationStatusCounts[st][b] = s.stationStatusCounts[st][b];
                    }
                    sum->Fill();
                }
                sum->Write();

                constexpr std::array<const char*, 4> kLowPzLabels = {{"25_45", "45_68", "68_90", "all"}};
                constexpr std::array<const char*, kNumStations> kStationNames = {{
                    "VetoNu", "Veto1", "Veto2", "Timing", "Preshower", "Muon"
                }};
                constexpr std::array<const char*, 6> kStatusBucketNames = {{
                    "status_0", "status_512", "bit4_overflow", "bit16_gfit", "bit2_secondary", "other"
                }};

                for (const auto& [per, h] : m_mergedClosurePers) {
                    TDirectory* pdir = outFile->mkdir(("period_" + per).c_str());
                    pdir->cd();
                    h.hT0DownAll.toTH1D("h_t0_down_all", "t0_down (all);ns;Events").Write();
                    h.hT0DownPrompt.toTH1D("h_t0_down_prompt", "t0_down (CR-Prompt);ns;Events").Write();
                    h.hT0DownUntrimmedPrompt.toTH1D("h_t0_down_untrimmed_prompt", "t0_down untrimmed (CR-Prompt);ns;Events").Write();
                    h.hSigmaT0Down.toTH1D("h_sigma_t0_down", "sigma(t0_down);ns;Events").Write();
                    h.hNDownUsed.toTH1D("h_n_down_used", "n_down_used;N;Events").Write();
                    h.hNDownStations.toTH1D("h_n_down_stations", "n_down_stations;N;Events").Write();
                    h.hSplitDiffPrompt.toTH1D("h_split_diff_prompt", "t0_front - t0_back (CR-Prompt);ns;Events").Write();
                    h.hSplitPullPrompt.toTH1D("h_split_pull_prompt", "split pull (CR-Prompt);pull;Events").Write();
                    h.hTrimShiftAll.toTH1D("h_trim_shift_all", "t0_trimmed - t0_untrimmed;ns;Events").Write();
                    h.hPs23AbDt0.toTH1D("h_ps23_ab_dt0", "t0_down(with PS2/3) - t0_down(legacy);ns;Events").Write();
                    h.hChi2NdofAll.toTH1D("h_chi2_ndof_all", "chi2_down/ndof (all);chi2/ndof;Events").Write();
                    h.hChi2NdofPrompt.toTH1D("h_chi2_ndof_prompt", "chi2_down/ndof (prompt);chi2/ndof;Events").Write();
                    h.hChi2NdofGeomSb.toTH1D("h_chi2_ndof_geom_sb", "chi2_down/ndof (CR-Geom);chi2/ndof;Events").Write();
                    h.hChi2NdofShowerSb.toTH1D("h_chi2_ndof_shower_sb", "chi2_down/ndof (shower SB);chi2/ndof;Events").Write();
                    h.hVn0DtPrompt.toTH1D("h_vn0_dt_prompt", "VetoNu0 dt (sym prompt);ns;Events").Write();
                    h.hVn1DtPrompt.toTH1D("h_vn1_dt_prompt", "VetoNu1 dt (sym prompt);ns;Events").Write();
                    h.hVn0DtGeom.toTH1D("h_vn0_dt_geom", "VetoNu0 dt (CR-Geom unblinded);ns;Events").Write();
                    h.hVn1DtGeom.toTH1D("h_vn1_dt_geom", "VetoNu1 dt (CR-Geom unblinded);ns;Events").Write();
                    h.hVn0PullPrompt.toTH1D("h_vn0_pull_prompt", "VetoNu0 pull (sym prompt);pull;Events").Write();
                    h.hVn1PullPrompt.toTH1D("h_vn1_pull_prompt", "VetoNu1 pull (sym prompt);pull;Events").Write();
                    h.hVn0PullGeom.toTH1D("h_vn0_pull_geom", "VetoNu0 pull (CR-Geom);pull;Events").Write();
                    h.hVn1PullGeom.toTH1D("h_vn1_pull_geom", "VetoNu1 pull (CR-Geom);pull;Events").Write();
                    h.hBeta.toTH1D("h_beta", "beta = v/c;beta;Events").Write();
                    for (int c = 0; c < kNumChannels; ++c) {
                        TH1D hl = h.hLooRes[c].toTH1D(std::string("h_loo_res_") + meta[c].name, std::string(meta[c].name) + " LOO residual;ns;Events");
                        if (hl.GetEntries() > 0) hl.Write();
                        TH1D hp = h.hLooPull[c].toTH1D(std::string("h_loo_pull_") + meta[c].name, std::string(meta[c].name) + " LOO pull;pull;Events");
                        if (hp.GetEntries() > 0) hp.Write();
                    }
                    for (int b = 0; b < 4; ++b) {
                        const std::string suf = kLowPzLabels[b];
                        h.hLowPzVn0Dt[b].toTH1D("h_lowpz_vn0_dt_" + suf, "CR-LowPz (" + suf + ") VetoNu0 dt;ns;Events").Write();
                        h.hLowPzVn1Dt[b].toTH1D("h_lowpz_vn1_dt_" + suf, "CR-LowPz (" + suf + ") VetoNu1 dt;ns;Events").Write();
                        h.hLowPzVnDt10[b].toTH1D("h_lowpz_vn_dt10_" + suf, "CR-LowPz (" + suf + ") VetoNu dt1 - dt0;ns;Events").Write();
                        h.hLowPzChi2Ndof[b].toTH1D("h_lowpz_chi2_ndof_" + suf, "CR-LowPz (" + suf + ") chi2_down/ndof;chi2/ndof;Events").Write();
                        h.hLowPzT0Down[b].toTH1D("h_lowpz_t0_down_" + suf, "CR-LowPz (" + suf + ") t0_down;ns;Events").Write();
                    }
                    {
                        TH1D hJoint("h_lowpz_vn_joint_counts", "CR-LowPz VetoNu joint tail counts;;Events", 7, 0.5, 7.5);
                        const std::array<const char*, 7> jLabels = {{
                            "n_both_valid", "n_vn0_gt1p5", "n_vn1_gt1p5", "n_both_gt1p5",
                            "n_vn0_gt2p5", "n_vn1_gt2p5", "n_both_gt2p5"
                        }};
                        for (int k = 0; k < 7; ++k) {
                            hJoint.GetXaxis()->SetBinLabel(k + 1, jLabels[k]);
                            hJoint.SetBinContent(k + 1, static_cast<double>(h.lowPzVnJointCounts[k]));
                        }
                        hJoint.Write();
                    }
                    h.pTiming01DiffVsX.toTProfile("p_timing01_diff_vs_x", "Timing1 - Timing0 vs x_Timing;x_Timing [mm];dt [ns]").Write();
                    h.pTiming23DiffVsX.toTProfile("p_timing23_diff_vs_x", "Timing3 - Timing2 vs x_Timing;x_Timing [mm];dt [ns]").Write();
                    {
                        TH2D hSt("h2_station_status_breakdown", "Per-station waveform status breakdown;Station;Status Bucket",
                                 kNumStations, 0.5, static_cast<double>(kNumStations) + 0.5, 6, 0.5, 6.5);
                        for (int st = 0; st < kNumStations; ++st) {
                            hSt.GetXaxis()->SetBinLabel(st + 1, kStationNames[st]);
                            for (int b = 0; b < 6; ++b) {
                                if (st == 0) hSt.GetYaxis()->SetBinLabel(b + 1, kStatusBucketNames[b]);
                                hSt.SetBinContent(st + 1, b + 1, static_cast<double>(h.stationStatusCounts[st][b]));
                            }
                        }
                        hSt.Write();
                    }
                    if (m_emulateDataHw) {
                        for (int c = 0; c < kNumChannels; ++c) {
                            TH1D hf = h.hEmuMinusDirect[c].toTH1D(
                                std::string("h_emu_minus_direct_") + meta[c].name,
                                std::string(meta[c].name) + " t_cal(emu) - t_cal(direct);ns;Events");
                            if (hf.GetEntries() > 0) hf.Write();
                            TH1D hw = h.hEmuMinusDirectWide[c].toTH1D(
                                std::string("h_emu_minus_direct_wide_") + meta[c].name,
                                std::string(meta[c].name) + " t_cal(emu) - t_cal(direct) (wide);ns;Events");
                            if (hw.GetEntries() > 0) hw.Write();
                        }
                        h.hEmuZoneBRes.toTH1D("h_emu_zoneb_res", "Zone-B dt(emu) - dt(direct);ns;Events").Write();
                        h.hEmuZoneBResWide.toTH1D("h_emu_zoneb_res_wide", "Zone-B dt(emu) - dt(direct) (wide);ns;Events").Write();
                        h.hEmuT0DownRes.toTH1D("h_emu_t0_down_res", "t0_down(emu) - t0_down(direct);ns;Events").Write();
                    }
                    outFile->cd();
                }

                if (m_exportDctr) {
                    if (cfg.outT2Dctr.empty()) {
                        writeT2DctrTree(outFile.get(), "dctr_tree", m_mergedDctr);
                        if (m_emulateDataHw && !m_mergedDctrEmu.empty()) {
                            writeT2DctrTree(outFile.get(), "dctr_tree_emu", m_mergedDctrEmu);
                        }
                    } else {
                        const auto dParent = std::filesystem::path(cfg.outT2Dctr).parent_path();
                        if (!dParent.empty()) std::filesystem::create_directories(dParent);
                        auto dfOut = ScannerIo::openOutputRootZstd3(cfg.outT2Dctr);
                        writeT2DctrTree(dfOut.get(), "dctr_tree", m_mergedDctr);
                        if (m_emulateDataHw && !m_mergedDctrEmu.empty()) {
                            writeT2DctrTree(dfOut.get(), "dctr_tree_emu", m_mergedDctrEmu);
                        }
                        dfOut->Close();
                    }
                }
                outFile->Close();
            }
        }
    }

    uint64_t totalBlinded() const override {
        uint64_t b = 0;
        for (const auto& [r, s] : m_mergedClosureRuns) b += s.nBlinded;
        return b;
    }

    uint64_t totalRecordsWritten() const override {
        return m_mergedMcRecs.size() + m_mergedDctr.size();
    }

private:
    bool m_doMcScan{false};
    bool m_doClosure{true};
    bool m_applySmearing{true};
    bool m_applyCommonMode{true};
    bool m_useDiagCov{false};
    bool m_emulateDataHw{false};
    bool m_exportDctr{false};
    double m_recordProb{1.0};
    TimingCalib::McTargetEraPolicy m_eraPolicy{TimingCalib::McTargetEraPolicy::MatchedGeometryOnly};
    std::shared_ptr<const TimingCalibrator> m_calib;

    std::vector<std::unordered_map<int, T2McScanRunData>> m_slotMc;
    std::vector<std::vector<T2McMuonRecord>> m_slotMcRecs;
    std::vector<std::unordered_map<int, T2ClosureSummaryStats>> m_slotClosureRuns;
    std::vector<std::unordered_map<std::string, T2ClosurePeriodHists>> m_slotClosurePers;
    std::vector<std::vector<T2DctrRecord>> m_slotDctr;
    std::vector<std::vector<T2DctrRecord>> m_slotDctrEmu;

    std::map<int, T2McScanRunData> m_mergedMc;
    std::vector<T2McMuonRecord> m_mergedMcRecs;
    std::map<int, T2ClosureSummaryStats> m_mergedClosureRuns;
    std::map<std::string, T2ClosurePeriodHists> m_mergedClosurePers;
    std::vector<T2DctrRecord> m_mergedDctr;
    std::vector<T2DctrRecord> m_mergedDctrEmu;
};

} // namespace

std::unique_ptr<IEventConsumer> createConsumerT1(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalibrator>& /*calib*/) {
    return std::make_unique<ConsumerT1>(cfg, nSlots);
}

std::unique_ptr<IEventConsumer> createConsumerT2(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalibrator>& calib) {
    return std::make_unique<ConsumerT2>(cfg, nSlots, calib);
}

EngineRunReport runFlukaAllModesVaultReplay(const EngineConfig& baseCfg) {
    const auto wallStart = std::chrono::steady_clock::now();
    EngineRunReport report;

    auto calib = std::make_shared<TimingCalibrator>();
    if (!baseCfg.calibDir.empty()) calib->loadFromDirectory(baseCfg.calibDir);

    const std::filesystem::path outDir = baseCfg.outputDir.empty() ? std::filesystem::path(".") : std::filesystem::path(baseCfg.outputDir);
    std::filesystem::create_directories(outDir);

    // Build 4 sub-configs representing ALL 4 FLUKA T2 modes in ONE single pass over Vault V6:
    //   1) mc-scan       -> t2_fluka_mc_scan.root
    //   2) fluka-s219    -> t2_fluka_s219.root (smearing + common-mode)
    //   3) fluka-bare    -> t2_fluka_bare.root (--no-smear --no-common-mode)
    //   4) fluka-final   -> t2_fluka_final_emu.root (smearing + common-mode + --emulate-data-hw + DCTR)
    EngineConfig cScan = baseCfg;
    cScan.sample = "fluka"; cScan.t2Mode = "mc-scan";
    cScan.outT2McScan = (outDir / "t2_fluka_mc_scan.root").string();

    EngineConfig cS219 = baseCfg;
    cS219.sample = "fluka"; cS219.t2Mode = "closure-eval";
    cS219.applySmearing = true; cS219.applyCommonMode = true; cS219.emulateDataHw = false;
    cS219.outT2Closure = (outDir / "t2_fluka_s219.root").string();

    EngineConfig cBare = baseCfg;
    cBare.sample = "fluka"; cBare.t2Mode = "closure-eval";
    cBare.applySmearing = false; cBare.applyCommonMode = false; cBare.emulateDataHw = false;
    cBare.outT2Closure = (outDir / "t2_fluka_bare.root").string();

    EngineConfig cFinal = baseCfg;
    cFinal.sample = "fluka"; cFinal.t2Mode = "closure-eval";
    cFinal.applySmearing = true; cFinal.applyCommonMode = true; cFinal.emulateDataHw = true;
    cFinal.exportDctrTree = true;
    cFinal.outT2Closure = (outDir / "t2_fluka_final_emu.root").string();

    auto consScan = createConsumerT2(cScan, 1, calib);
    auto consS219 = createConsumerT2(cS219, 1, calib);
    auto consBare = createConsumerT2(cBare, 1, calib);
    auto consFinal = createConsumerT2(cFinal, 1, calib);

    std::vector<std::string> vaultFiles;
    auto pushList = [&](const std::string& s) {
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) vaultFiles.push_back(item);
        }
    };
    if (!baseCfg.vaultInputArg.empty()) pushList(baseCfg.vaultInputArg);
    if (!baseCfg.inputFilesArg.empty()) pushList(baseCfg.inputFilesArg);
    if (vaultFiles.empty()) {
        throw std::runtime_error("--replay-fluka-all-modes requires --vault-input <V6.root>");
    }

    const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
    const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);

    uint64_t nRead = 0;
    for (const auto& vfPath : vaultFiles) {
        const std::string openPath = ScannerIo::normalizeEosToXrootd(vfPath);
        std::unique_ptr<TFile> vf(TFile::Open(openPath.c_str(), "READ"));
        if (!vf || vf->IsZombie()) throw std::runtime_error("Cannot open V6 Vault file: " + vfPath);

        if (auto* tV1 = vf->Get<TTree>("vault_v1_run_ledger")) {
            VaultV1RunLedgerRow r{};
            std::string pBuf;
            std::string fhBuf;
            std::string* pPtr = &pBuf;
            std::string* fhPtr = &fhBuf;
            attachVaultV1LedgerBranchesRead(tV1, r, pPtr, fhPtr);
            for (Long64_t i = 0; i < tV1->GetEntries(); ++i) {
                if (tV1->GetEntry(i) <= 0) continue;
                r.period = pBuf;
                r.fill_hist = fhBuf;
                consScan->onReplayRunLedger(r);
                consS219->onReplayRunLedger(r);
                consBare->onReplayRunLedger(r);
                consFinal->onReplayRunLedger(r);
            }
            tV1->ResetBranchAddresses();
        }

        auto* tV6 = vf->Get<TTree>("vault_v6_fluka_mc");
        if (!tV6) continue;
        VaultPhysicsEvent v{};
        attachVaultPhysicsBranchesRead(tV6, v);
        const Long64_t nEnt = tV6->GetEntries();
        const Long64_t nLim = (baseCfg.maxEvents > 0 && nEnt > baseCfg.maxEvents) ? baseCfg.maxEvents : nEnt;

        for (Long64_t i = 0; i < nLim; ++i) {
            if (tV6->GetEntry(i) <= 0) continue;
            ++nRead;

            SharedEventContext ctxBase;
            ctxBase.run = v.run;
            ctxBase.eventID_u64 = static_cast<uint64_t>(v.eventID);
            ctxBase.eventID = v.eventID;
            ctxBase.distColl = 0;
            ctxBase.longTracks = v.long_tracks;
            ctxBase.isMC = true;
            ctxBase.isReplay = true;
            ctxBase.grlGood = true;
            ctxBase.hasRunOffsets = true;
            ctxBase.passPhysTrig = true;
            ctxBase.isColl = true;
            ctxBase.schema.hasNativeVeto11 = (v.vault_flags & kVaultFlagHasNativeV11) != 0;
            ctxBase.schema.hasPreshower23 = (v.vault_flags & kVaultFlagHasPs23) != 0;
            ctxBase.schema.hasMuon = (v.vault_flags & kVaultFlagHasMuon) != 0;
            ctxBase.schema.hasReducedCharge = (v.vault_flags & kVaultFlagHasNativeRedQ) != 0;

            ctxBase.tk.nTracks = v.long_tracks;
            ctxBase.tk.leadPz0GeV = v.lead_pz0_gev;
            ctxBase.tk.leadNLayers = v.lead_n_layers;
            ctxBase.tk.leadNDoF = v.lead_ndof;
            ctxBase.tk.leadChi2NDF = v.lead_chi2_ndf;
            ctxBase.tk.leadRMax = v.lead_r_max;
            ctxBase.tk.leadThetaMrad = v.lead_theta_mrad;
            for (int p = 0; p < 8; ++p) {
                ctxBase.tk.x[p] = v.trk_x[p];
                ctxBase.tk.y[p] = v.trk_y[p];
                ctxBase.tk.validPos[p] = ((v.valid_pos_mask & (1u << p)) != 0u);
            }
            ctxBase.aux.veto20Charge = v.v20_charge;
            ctxBase.aux.veto21Charge = v.v21_charge;
            ctxBase.aux.timingBottomCharge = v.tim_bot_charge;
            ctxBase.aux.timingTopCharge = v.tim_top_charge;
            ctxBase.aux.preshower0Charge = v.ps0_charge;
            ctxBase.aux.preshower1Charge = v.ps1_charge;
            ctxBase.aux.vetoNu0ReducedChargeIn = v.vn0_red_q_in;
            ctxBase.aux.vetoNu1ReducedChargeIn = v.vn1_red_q_in;
            ctxBase.aux.vn0Status = v.pmt_status[0];
            ctxBase.aux.vn1Status = v.pmt_status[1];
            ReducedChargePolicy::LayerInput rcIn0{};
            rcIn0.useReducedCharge = ctxBase.schema.hasReducedCharge;
            rcIn0.isAuxSource = false;
            rcIn0.isMC = true;
            rcIn0.longTracks = ctxBase.longTracks;
            rcIn0.vnStatus = v.pmt_status[0];
            rcIn0.qRedIn = v.vn0_red_q_in;
            rcIn0.qRaw = v.pmt_q_raw[0];
            ReducedChargePolicy::LayerInput rcIn1 = rcIn0;
            rcIn1.vnStatus = v.pmt_status[1];
            rcIn1.qRedIn = v.vn1_red_q_in;
            rcIn1.qRaw = v.pmt_q_raw[1];
            ctxBase.eval0 = ReducedChargePolicy::evaluateLayer(rcIn0);
            ctxBase.eval1 = ReducedChargePolicy::evaluateLayer(rcIn1);
            ctxBase.recQ0Red = ctxBase.eval0.effectiveRedQ;
            ctxBase.recQ1Red = ctxBase.eval1.effectiveRedQ;

            auto fillMcSlot = [&](int chIdx, bool present, int planeIdx, int pmtIdx) {
                auto& s = ctxBase.raw[chIdx];
                s.present = present;
                s.rawStatus = present ? v.pmt_status[pmtIdx] : -1;
                s.isDigitizer2 = present && TimingCalibrator::isDigitizer2Status(v.pmt_status[pmtIdx]);
                s.goodStatus = present && TimingCalibrator::isGoodTimingWaveformStatus(v.pmt_status[pmtIdx]);
                s.localTime = v.pmt_loc[pmtIdx];
                s.rawCharge = v.pmt_q_raw[pmtIdx];
                s.width = v.pmt_width[pmtIdx];
                s.xMm = ctxBase.tk.x[planeIdx];
                s.yMm = ctxBase.tk.y[planeIdx];
                s.validPos = ctxBase.tk.validPos[planeIdx];
            };
            fillMcSlot(0, true, 0, 0); fillMcSlot(1, true, 0, 1);
            fillMcSlot(2, true, 1, 2); fillMcSlot(3, ctxBase.schema.hasNativeVeto11, 1, 3);
            fillMcSlot(4, true, 2, 4); fillMcSlot(5, true, 2, 5);
            fillMcSlot(8, true, 4, 10); fillMcSlot(9, true, 5, 11);
            fillMcSlot(10, ctxBase.schema.hasPreshower23, 4, 12);
            fillMcSlot(11, ctxBase.schema.hasPreshower23, 5, 13);
            fillMcSlot(12, ctxBase.schema.hasMuon, 6, 14);
            fillMcSlot(13, ctxBase.schema.hasMuon, 7, 15);
            for (int p = 0; p < 4; ++p) {
                ctxBase.tpmts.loc[p] = v.pmt_loc[6 + p];
                ctxBase.tpmts.qRaw[p] = v.pmt_q_raw[6 + p];
                ctxBase.tpmts.width[p] = v.pmt_width[6 + p];
                ctxBase.tpmts.status[p] = v.pmt_status[6 + p];
            }
            // Mode 1: mc-scan uses pre-calibration pairCal=nullptr (no post-calib circularity!)
            ctxBase.raw[6] = TimingCalibrator::combineTimingPairMCWithStatus(
                ctxBase.tpmts.status[0], ctxBase.tpmts.loc[0], ctxBase.tpmts.qRaw[0], ctxBase.tpmts.width[0],
                ctxBase.tpmts.status[1], ctxBase.tpmts.loc[1], ctxBase.tpmts.qRaw[1], ctxBase.tpmts.width[1],
                ctxBase.tk.x[3], ctxBase.tk.y[3], ctxBase.tk.validPos[3], nullptr);
            ctxBase.raw[7] = TimingCalibrator::combineTimingPairMCWithStatus(
                ctxBase.tpmts.status[2], ctxBase.tpmts.loc[2], ctxBase.tpmts.qRaw[2], ctxBase.tpmts.width[2],
                ctxBase.tpmts.status[3], ctxBase.tpmts.loc[3], ctxBase.tpmts.qRaw[3], ctxBase.tpmts.width[3],
                ctxBase.tk.x[3], ctxBase.tk.y[3], ctxBase.tk.validPos[3], nullptr);

            populateBlindStructFailClosed(
                ctxBase.blindEv, true, 0, ctxBase.longTracks, ctxBase.tk, ctxBase.raw, ctxBase.aux,
                ctxBase.aux.preshower0Charge, ctxBase.aux.preshower1Charge,
                ctxBase.eval0.effectiveRedQ, ctxBase.eval1.effectiveRedQ,
                ctxBase.eval0.zoneA, ctxBase.eval1.zoneA);
            ctxBase.isKinematicSR = TimingBlinding::isKinematicSignalRegion(ctxBase.blindEv);

            consScan->onUnblindedEvent(0, ctxBase);

            // Modes 2-4: apply calibrated MC timing pair offsets for closure evaluation
            const auto* pair01 = calib->getMcTimingPairCalib(v.run, 0);
            const auto* pair23 = calib->getMcTimingPairCalib(v.run, 1);
            ctxBase.raw[6] = TimingCalibrator::combineTimingPairMCWithStatus(
                ctxBase.tpmts.status[0], ctxBase.tpmts.loc[0], ctxBase.tpmts.qRaw[0], ctxBase.tpmts.width[0],
                ctxBase.tpmts.status[1], ctxBase.tpmts.loc[1], ctxBase.tpmts.qRaw[1], ctxBase.tpmts.width[1],
                ctxBase.tk.x[3], ctxBase.tk.y[3], ctxBase.tk.validPos[3], pair01);
            ctxBase.raw[7] = TimingCalibrator::combineTimingPairMCWithStatus(
                ctxBase.tpmts.status[2], ctxBase.tpmts.loc[2], ctxBase.tpmts.qRaw[2], ctxBase.tpmts.width[2],
                ctxBase.tpmts.status[3], ctxBase.tpmts.loc[3], ctxBase.tpmts.qRaw[3], ctxBase.tpmts.width[3],
                ctxBase.tk.x[3], ctxBase.tk.y[3], ctxBase.tk.validPos[3], pair23);

            // Modes 2 & 4 share identical smeared+common-mode calibration!
            auto fillCalibAndDown = [&](SharedEventContext& ctx, bool smear, bool cm) {
                ctx.evt = calib->calibrateMCEvent(ctx.run, ctx.eventID, ctx.raw, smear, true, baseCfg.eraPolicy, cm);
                ctx.covPeriod = !ctx.evt.resolvedTargetPeriod.empty()
                    ? ctx.evt.resolvedTargetPeriod
                    : TimingCalibrator::targetDataPeriodInfoForMC(ctx.run, ctx.eventID, baseCfg.eraPolicy).period;
                ctx.covModel = baseCfg.useDiagCov
                    ? TimingCalib::TimingCovarianceModel::diagonal()
                    : calib->periodCovarianceModel(ctx.covPeriod);
                ctx.covCache = TimingCalibrator::buildEventCovarianceCache(ctx.evt, ctx.covModel);
                const double leadYTrig = ctx.tk.validPos[3] ? ctx.tk.y[3] : kNaN;
                ctx.down = TimingCalibrator::fitDownstreamReferenceModeCached(
                    ctx.evt, ctx.covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &ctx.raw,
                    kMaskDownWithPS23, 0u);
                ctx.diagDown = buildDownstreamDiagnostics(ctx.evt, ctx.down);
                ctx.dt0 = (ctx.down.valid && ctx.evt.channels[iVN0].valid) ? (ctx.evt.channels[iVN0].tCalNs - ctx.down.t0Ns) : kNaN;
                ctx.dt1 = (ctx.down.valid && ctx.evt.channels[iVN1].valid) ? (ctx.evt.channels[iVN1].tCalNs - ctx.down.t0Ns) : kNaN;
                ctx.sig0 = TimingCalibrator::computeDeltaTSigmaCached(ctx.evt, ctx.covCache, ctx.down, iVN0);
                ctx.sig1 = TimingCalibrator::computeDeltaTSigmaCached(ctx.evt, ctx.covCache, ctx.down, iVN1);
                ctx.pull0 = (std::isfinite(ctx.sig0) && ctx.sig0 > 0.0) ? (ctx.dt0 / ctx.sig0) : kNaN;
                ctx.pull1 = (std::isfinite(ctx.sig1) && ctx.sig1 > 0.0) ? (ctx.dt1 / ctx.sig1) : kNaN;
                ctx.hasDownNoPS23 = false;
            };

            SharedEventContext ctxSmeared = ctxBase;
            fillCalibAndDown(ctxSmeared, true, true);
            consS219->onUnblindedEvent(0, ctxSmeared);
            consFinal->onUnblindedEvent(0, ctxSmeared);

            SharedEventContext ctxBare = ctxBase;
            fillCalibAndDown(ctxBare, false, false);
            consBare->onUnblindedEvent(0, ctxBare);
        }
        tV6->ResetBranchAddresses();
    }

    consScan->mergeSlots();  consScan->writeOutputs(cScan);
    consS219->mergeSlots();  consS219->writeOutputs(cS219);
    consBare->mergeSlots();  consBare->writeOutputs(cBare);
    consFinal->mergeSlots(); consFinal->writeOutputs(cFinal);

    report.totalEventsRead = nRead;
    report.totalStage2Events = nRead;
    report.totalUnblindedDispatched = nRead;
    report.consumerRecords["t2_mc_scan"] = consScan->totalRecordsWritten();
    report.consumerRecords["t2_fluka_s219"] = consS219->totalRecordsWritten();
    report.consumerRecords["t2_fluka_bare"] = consBare->totalRecordsWritten();
    report.consumerRecords["t2_fluka_final_emu"] = consFinal->totalRecordsWritten();
    report.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    INFO("Completed 4-mode FLUKA Vault replay over ", nRead, " events in ", report.wallSeconds, " s");
    return report;
}

} // namespace UnifiedTiming
