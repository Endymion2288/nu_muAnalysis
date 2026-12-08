#include "UnifiedConsumers.h"

#include <TDirectory.h>
#include <TFile.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TH3D.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace UnifiedTiming {

namespace {

using TimingCalib::DownstreamMode;
using TimingCalib::TimingCalibrator;
using TimingCalib::TimingChannel;
using TimingCalib::kHalfClockPeriodNs;
using TimingCalib::kLhcClockPeriodNs;
using TimingCalib::kNumChannels;
using TimingCalib::kNumStations;
using TimingCalib::kQuarterClockPeriodNs;

// ═════════════════════════════════════════════════════════════════════════════
// CONSUMER T4 — Exact 100% Schema-Compatible Background ABCD & Tails
// ═════════════════════════════════════════════════════════════════════════════

enum T4Region : uint8_t {
    T4_REG_KIN_SR = 1,
    T4_REG_CR_GEOM_OUTER = 2,
    T4_REG_CR_GEOM_HITHETA = 3,
    T4_REG_CR_EDGE_VN = 4,
    T4_REG_NONCOLL_B1 = 5,
    T4_REG_NONCOLL_UNPAIRED = 6,
    T4_REG_NONCOLL_EMPTY = 7,
    T4_REG_COSMIC = 8,
};

constexpr uint16_t kT4FlagHasRedQ = 1u << 0;
constexpr uint16_t kT4FlagPassPhysTrig = 1u << 1;
constexpr uint16_t kT4FlagDownOk = 1u << 2;
constexpr uint16_t kT4FlagDownAValid = 1u << 3;
constexpr uint16_t kT4FlagDownBValid = 1u << 4;
constexpr uint16_t kT4FlagDownAGE2 = 1u << 5;
constexpr uint16_t kT4FlagDownBGE2 = 1u << 6;
constexpr uint16_t kT4FlagVn0Valid = 1u << 7;
constexpr uint16_t kT4FlagVn1Valid = 1u << 8;
constexpr uint16_t kT4FlagV20St512 = 1u << 9;
constexpr uint16_t kT4FlagPromptSub = 1u << 10;
constexpr uint16_t kT4FlagPassLeadTrk = 1u << 11;

void accumulateT4StationStatus(uint64_t counts[kNumStations][6],
                               const RawInputArray& raw,
                               const std::array<int32_t, 4>& timingSt,
                               uint64_t wi = 1) noexcept {
    const auto& meta = TimingCalibrator::channelMetadata();
    for (int c = 0; c < kNumChannels; ++c) {
        if (c == static_cast<int>(TimingChannel::Timing01) ||
            c == static_cast<int>(TimingChannel::Timing23)) continue;
        if (!raw[c].present) continue;
        counts[static_cast<int>(meta[c].station)][waveformStatusBucket(raw[c].rawStatus)] += wi;
    }
    const int sTim = static_cast<int>(TimingCalib::TimingStation::Timing);
    for (int p = 0; p < 4; ++p) counts[sTim][waveformStatusBucket(timingSt[p])] += wi;
}

struct T4RunStats {
    bool initialized{false};
    int run{0};
    bool isMC{false}, isCosmic{false}, hasReducedCharge{false}, hasVetoGm{false};

    uint64_t nTotal{0}, nGrlFail{0}, nNoRunOffsets{0};
    uint64_t nColliding{0}, nCollidingPhysTrig{0};
    uint64_t nBeam1{0}, nBeam1PhysTrig{0};
    uint64_t nUnpaired{0}, nUnpairedPhysTrig{0};
    uint64_t nEmptyBcid{0}, nEmptyBcidPhysTrig{0};
    uint64_t nAccDenomNonColl{0}, nAccVn0Q30{0}, nAccVn1Q30{0}, nAccVnBothQ30{0};
    uint64_t nAccVn0Q40{0}, nAccVn1Q40{0}, nAccVn0DelayedT1{0}, nAccVn1DelayedT1{0};
    uint64_t nBlinded{0}, nCosmicLongTrk{0}, nCosmicDownScintTrk20{0};
    uint64_t nCosmicDownTrk{0}, nCosmicDownTrkNoOff{0};

    uint64_t nSrZoneARed30{0}, nSrZoneARaw40{0};
    uint64_t nSrPrompt2HitDt1p0{0}, nSrPrompt2HitDt1p5{0};
    uint64_t nSrPrompt2HitU1p0{0}, nSrPrompt2HitU1p5{0};
    uint64_t nSrPrompt1Hit0Red30{0}, nSrPrompt1Hit1Red30{0};
    uint64_t nSrPrompt1Hit0Raw40{0}, nSrPrompt1Hit1Raw40{0};

    uint64_t nGeomAll{0}, nGeomZoneARed30{0}, nGeomZoneARaw40{0};
    uint64_t nGeomPrompt2HitU1p0{0}, nGeomPrompt2HitDt1p0{0};
    uint64_t nGeomPrompt1Hit0Red30{0}, nGeomPrompt1Hit1Red30{0};
    uint64_t nGeomPrompt1Hit0Raw40{0}, nGeomPrompt1Hit1Raw40{0};

    uint64_t nEdgeVnAll{0}, nEdgeVnZoneARed30{0}, nEdgeVnZoneBRed30{0};
    uint64_t nNonCollB1DownTrk{0}, nNonCollUnpDownTrk{0}, nNonCollEmptyDownTrk{0};

    uint64_t nNonCollB1DownOkNom{0}, nNonCollB1DownOkPhaseFree{0};
    uint64_t nNonCollUnpDownOkNom{0}, nNonCollUnpDownOkPhaseFree{0};
    uint64_t nNonCollEmptyDownOkNom{0}, nNonCollEmptyDownOkPhaseFree{0};
    uint64_t nCosmicDownOkNom{0}, nCosmicDownOkPhaseFree{0};
    uint64_t nNonCollEmptyZoneBDelayedNom{0}, nNonCollEmptyZoneBDelayedPhaseFree{0};
    uint64_t nCosmicZoneBDelayedNom{0}, nCosmicZoneBDelayedPhaseFree{0};
    uint64_t nSrPreTrimUnwrapAnom{0}, nSrPostTrimUnwrapAnom{0};

    uint64_t nLowPzAll[3]{}, nLowPzDownOk[3]{}, nLowPz2HitPrompt[3]{};
    uint64_t nLowPzTailGt1p5[3]{}, nLowPzTailGt3p5[3]{}, nLowPzTailGt3p5Dt10Cut[3]{};
    uint64_t stationStatusCountsLowPz[kNumStations][6]{};
    uint64_t stationStatusCountsSr[kNumStations][6]{};

    CovAccum covSrU1p0, covSrDt1p0, covSrU1p5, covSrDt1p5;
    CovAccum covGeomU1p0, covGeomDt1p0, covGeomU1p5, covGeomDt1p5;
    CovAccum covSrU1p0St512, covSrDt1p0St512;

    void init(int r, bool mc, bool cos, bool redQ, bool vgm) {
        if (initialized) return;
        initialized = true; run = r; isMC = mc; isCosmic = cos;
        hasReducedCharge = redQ; hasVetoGm = vgm;
    }

    void mergeFrom(const T4RunStats& o) {
        if (!initialized) init(o.run, o.isMC, o.isCosmic, o.hasReducedCharge, o.hasVetoGm);
        hasReducedCharge = hasReducedCharge || o.hasReducedCharge;
        hasVetoGm = hasVetoGm || o.hasVetoGm;
        nTotal += o.nTotal; nGrlFail += o.nGrlFail; nNoRunOffsets += o.nNoRunOffsets;
        nColliding += o.nColliding; nCollidingPhysTrig += o.nCollidingPhysTrig;
        nBeam1 += o.nBeam1; nBeam1PhysTrig += o.nBeam1PhysTrig;
        nUnpaired += o.nUnpaired; nUnpairedPhysTrig += o.nUnpairedPhysTrig;
        nEmptyBcid += o.nEmptyBcid; nEmptyBcidPhysTrig += o.nEmptyBcidPhysTrig;
        nAccDenomNonColl += o.nAccDenomNonColl;
        nAccVn0Q30 += o.nAccVn0Q30; nAccVn1Q30 += o.nAccVn1Q30; nAccVnBothQ30 += o.nAccVnBothQ30;
        nAccVn0Q40 += o.nAccVn0Q40; nAccVn1Q40 += o.nAccVn1Q40;
        nAccVn0DelayedT1 += o.nAccVn0DelayedT1; nAccVn1DelayedT1 += o.nAccVn1DelayedT1;
        nBlinded += o.nBlinded; nCosmicLongTrk += o.nCosmicLongTrk;
        nCosmicDownScintTrk20 += o.nCosmicDownScintTrk20;
        nCosmicDownTrk += o.nCosmicDownTrk; nCosmicDownTrkNoOff += o.nCosmicDownTrkNoOff;
        nSrZoneARed30 += o.nSrZoneARed30; nSrZoneARaw40 += o.nSrZoneARaw40;
        nSrPrompt2HitDt1p0 += o.nSrPrompt2HitDt1p0; nSrPrompt2HitDt1p5 += o.nSrPrompt2HitDt1p5;
        nSrPrompt2HitU1p0 += o.nSrPrompt2HitU1p0; nSrPrompt2HitU1p5 += o.nSrPrompt2HitU1p5;
        nSrPrompt1Hit0Red30 += o.nSrPrompt1Hit0Red30; nSrPrompt1Hit1Red30 += o.nSrPrompt1Hit1Red30;
        nSrPrompt1Hit0Raw40 += o.nSrPrompt1Hit0Raw40; nSrPrompt1Hit1Raw40 += o.nSrPrompt1Hit1Raw40;
        nGeomAll += o.nGeomAll; nGeomZoneARed30 += o.nGeomZoneARed30; nGeomZoneARaw40 += o.nGeomZoneARaw40;
        nGeomPrompt2HitU1p0 += o.nGeomPrompt2HitU1p0; nGeomPrompt2HitDt1p0 += o.nGeomPrompt2HitDt1p0;
        nGeomPrompt1Hit0Red30 += o.nGeomPrompt1Hit0Red30; nGeomPrompt1Hit1Red30 += o.nGeomPrompt1Hit1Red30;
        nGeomPrompt1Hit0Raw40 += o.nGeomPrompt1Hit0Raw40; nGeomPrompt1Hit1Raw40 += o.nGeomPrompt1Hit1Raw40;
        nEdgeVnAll += o.nEdgeVnAll; nEdgeVnZoneARed30 += o.nEdgeVnZoneARed30; nEdgeVnZoneBRed30 += o.nEdgeVnZoneBRed30;
        nNonCollB1DownTrk += o.nNonCollB1DownTrk; nNonCollUnpDownTrk += o.nNonCollUnpDownTrk;
        nNonCollEmptyDownTrk += o.nNonCollEmptyDownTrk;
        nNonCollB1DownOkNom += o.nNonCollB1DownOkNom; nNonCollB1DownOkPhaseFree += o.nNonCollB1DownOkPhaseFree;
        nNonCollUnpDownOkNom += o.nNonCollUnpDownOkNom; nNonCollUnpDownOkPhaseFree += o.nNonCollUnpDownOkPhaseFree;
        nNonCollEmptyDownOkNom += o.nNonCollEmptyDownOkNom; nNonCollEmptyDownOkPhaseFree += o.nNonCollEmptyDownOkPhaseFree;
        nCosmicDownOkNom += o.nCosmicDownOkNom; nCosmicDownOkPhaseFree += o.nCosmicDownOkPhaseFree;
        nNonCollEmptyZoneBDelayedNom += o.nNonCollEmptyZoneBDelayedNom;
        nNonCollEmptyZoneBDelayedPhaseFree += o.nNonCollEmptyZoneBDelayedPhaseFree;
        nCosmicZoneBDelayedNom += o.nCosmicZoneBDelayedNom;
        nCosmicZoneBDelayedPhaseFree += o.nCosmicZoneBDelayedPhaseFree;
        nSrPreTrimUnwrapAnom += o.nSrPreTrimUnwrapAnom;
        nSrPostTrimUnwrapAnom += o.nSrPostTrimUnwrapAnom;
        for (int b = 0; b < 3; ++b) {
            nLowPzAll[b] += o.nLowPzAll[b]; nLowPzDownOk[b] += o.nLowPzDownOk[b];
            nLowPz2HitPrompt[b] += o.nLowPz2HitPrompt[b]; nLowPzTailGt1p5[b] += o.nLowPzTailGt1p5[b];
            nLowPzTailGt3p5[b] += o.nLowPzTailGt3p5[b]; nLowPzTailGt3p5Dt10Cut[b] += o.nLowPzTailGt3p5Dt10Cut[b];
        }
        for (int s = 0; s < kNumStations; ++s) {
            for (int b = 0; b < 6; ++b) {
                stationStatusCountsLowPz[s][b] += o.stationStatusCountsLowPz[s][b];
                stationStatusCountsSr[s][b] += o.stationStatusCountsSr[s][b];
            }
        }
        covSrU1p0.addFrom(o.covSrU1p0); covSrDt1p0.addFrom(o.covSrDt1p0);
        covSrU1p5.addFrom(o.covSrU1p5); covSrDt1p5.addFrom(o.covSrDt1p5);
        covGeomU1p0.addFrom(o.covGeomU1p0); covGeomDt1p0.addFrom(o.covGeomDt1p0);
        covGeomU1p5.addFrom(o.covGeomU1p5); covGeomDt1p5.addFrom(o.covGeomDt1p5);
        covSrU1p0St512.addFrom(o.covSrU1p0St512); covSrDt1p0St512.addFrom(o.covSrDt1p0St512);
    }
};

struct T4PeriodHists {
    bool initialized{false};
    std::string period;
    FastHist1D hSrU0Prompt, hSrU1Prompt, hSrDt0Prompt, hSrDt1Prompt;
    FastHist1D hGeomU0, hGeomU1, hGeomDt0, hGeomDt1;
    FastHist1D hSrRvn2Hit, hSrRvn1Hit0, hSrRvn1Hit1, hSrRvn1Hit0Raw40, hSrRvn1Hit1Raw40;
    FastHist1D hGeomRvn2Hit, hGeomRvn1Hit0, hGeomRvn1Hit1;
    FastHist1D hSrQ0Prompt, hSrQ1Prompt, hGeomQ0Prompt, hGeomQ1Prompt;
    FastHist1D hGeomDt0HiQ, hGeomDt1HiQ, hGeomDt0W12, hGeomDt1W12;
    FastHist1D hGeomWidthPrompt, hGeomWidthPosTail, hDownT1Sat;
    FastHist1D hNonCollT0DownPhaseFree, hNonCollDt0PhaseFree, hNonCollDt1PhaseFree;
    std::array<FastHist1D, 3> hLowPzDt0, hLowPzDt1, hLowPzDt10, hLowPzDt0Dt10Cut, hLowPzDt1Dt10Cut;
    FastHist1D hGeomDt10, hGeomDt0Dt10Cut, hGeomDt1Dt10Cut, hSrDt10Prompt;

    void init(const std::string& p) {
        if (initialized) return;
        initialized = true; period = p;
        hSrU0Prompt.init(600, -25.0, 35.0); hSrU1Prompt.init(600, -25.0, 35.0);
        hSrDt0Prompt.init(600, -25.0, 35.0); hSrDt1Prompt.init(600, -25.0, 35.0);
        hGeomU0.init(600, -25.0, 35.0); hGeomU1.init(600, -25.0, 35.0);
        hGeomDt0.init(600, -25.0, 35.0); hGeomDt1.init(600, -25.0, 35.0);
        hSrRvn2Hit.init(36, 0.0, 180.0); hSrRvn1Hit0.init(36, 0.0, 180.0); hSrRvn1Hit1.init(36, 0.0, 180.0);
        hSrRvn1Hit0Raw40.init(36, 0.0, 180.0); hSrRvn1Hit1Raw40.init(36, 0.0, 180.0);
        hGeomRvn2Hit.init(36, 0.0, 180.0); hGeomRvn1Hit0.init(36, 0.0, 180.0); hGeomRvn1Hit1.init(36, 0.0, 180.0);
        hSrQ0Prompt.init(100, 0.0, 500.0); hSrQ1Prompt.init(100, 0.0, 500.0);
        hGeomQ0Prompt.init(100, 0.0, 500.0); hGeomQ1Prompt.init(100, 0.0, 500.0);
        hGeomDt0HiQ.init(600, -25.0, 35.0); hGeomDt1HiQ.init(600, -25.0, 35.0);
        hGeomDt0W12.init(600, -25.0, 35.0); hGeomDt1W12.init(600, -25.0, 35.0);
        hGeomWidthPrompt.init(100, 0.0, 25.0); hGeomWidthPosTail.init(100, 0.0, 25.0);
        hDownT1Sat.init(500, -kHalfClockPeriodNs, kHalfClockPeriodNs);
        hNonCollT0DownPhaseFree.init(500, -kHalfClockPeriodNs, kHalfClockPeriodNs);
        hNonCollDt0PhaseFree.init(600, -25.0, 35.0); hNonCollDt1PhaseFree.init(600, -25.0, 35.0);
        for (int b = 0; b < 3; ++b) {
            hLowPzDt0[b].init(600, -25.0, 35.0); hLowPzDt1[b].init(600, -25.0, 35.0);
            hLowPzDt10[b].init(400, -10.0, 10.0);
            hLowPzDt0Dt10Cut[b].init(600, -25.0, 35.0); hLowPzDt1Dt10Cut[b].init(600, -25.0, 35.0);
        }
        hGeomDt10.init(400, -10.0, 10.0);
        hGeomDt0Dt10Cut.init(600, -25.0, 35.0); hGeomDt1Dt10Cut.init(600, -25.0, 35.0);
        hSrDt10Prompt.init(400, -10.0, 10.0);
    }

    void mergeFrom(const T4PeriodHists& o) {
        if (!initialized) init(o.period);
        hSrU0Prompt.addFrom(o.hSrU0Prompt); hSrU1Prompt.addFrom(o.hSrU1Prompt);
        hSrDt0Prompt.addFrom(o.hSrDt0Prompt); hSrDt1Prompt.addFrom(o.hSrDt1Prompt);
        hGeomU0.addFrom(o.hGeomU0); hGeomU1.addFrom(o.hGeomU1);
        hGeomDt0.addFrom(o.hGeomDt0); hGeomDt1.addFrom(o.hGeomDt1);
        hSrRvn2Hit.addFrom(o.hSrRvn2Hit); hSrRvn1Hit0.addFrom(o.hSrRvn1Hit0); hSrRvn1Hit1.addFrom(o.hSrRvn1Hit1);
        hSrRvn1Hit0Raw40.addFrom(o.hSrRvn1Hit0Raw40); hSrRvn1Hit1Raw40.addFrom(o.hSrRvn1Hit1Raw40);
        hGeomRvn2Hit.addFrom(o.hGeomRvn2Hit); hGeomRvn1Hit0.addFrom(o.hGeomRvn1Hit0); hGeomRvn1Hit1.addFrom(o.hGeomRvn1Hit1);
        hSrQ0Prompt.addFrom(o.hSrQ0Prompt); hSrQ1Prompt.addFrom(o.hSrQ1Prompt);
        hGeomQ0Prompt.addFrom(o.hGeomQ0Prompt); hGeomQ1Prompt.addFrom(o.hGeomQ1Prompt);
        hGeomDt0HiQ.addFrom(o.hGeomDt0HiQ); hGeomDt1HiQ.addFrom(o.hGeomDt1HiQ);
        hGeomDt0W12.addFrom(o.hGeomDt0W12); hGeomDt1W12.addFrom(o.hGeomDt1W12);
        hGeomWidthPrompt.addFrom(o.hGeomWidthPrompt); hGeomWidthPosTail.addFrom(o.hGeomWidthPosTail);
        hDownT1Sat.addFrom(o.hDownT1Sat);
        hNonCollT0DownPhaseFree.addFrom(o.hNonCollT0DownPhaseFree);
        hNonCollDt0PhaseFree.addFrom(o.hNonCollDt0PhaseFree); hNonCollDt1PhaseFree.addFrom(o.hNonCollDt1PhaseFree);
        for (int b = 0; b < 3; ++b) {
            hLowPzDt0[b].addFrom(o.hLowPzDt0[b]); hLowPzDt1[b].addFrom(o.hLowPzDt1[b]);
            hLowPzDt10[b].addFrom(o.hLowPzDt10[b]);
            hLowPzDt0Dt10Cut[b].addFrom(o.hLowPzDt0Dt10Cut[b]); hLowPzDt1Dt10Cut[b].addFrom(o.hLowPzDt1Dt10Cut[b]);
        }
        hGeomDt10.addFrom(o.hGeomDt10);
        hGeomDt0Dt10Cut.addFrom(o.hGeomDt0Dt10Cut); hGeomDt1Dt10Cut.addFrom(o.hGeomDt1Dt10Cut);
        hSrDt10Prompt.addFrom(o.hSrDt10Prompt);
    }
};

struct T4TailRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t region{0}, genie_class{0};
    uint16_t flags{0};
    float pz0_gev{0.0f}, r_max{0.0f}, r_ift{0.0f}, r_vn{0.0f}, theta_mrad{0.0f};
    float q0_raw{0.0f}, q1_raw{0.0f}, q0_red{0.0f}, q1_red{0.0f}, w0{0.0f}, w1{0.0f};
    float dt0{0.0f}, dt1{0.0f}, pull0{0.0f}, pull1{0.0f};
    float u0{0.0f}, u1{0.0f}, zu0{0.0f}, zu1{0.0f};
    float t0_down{0.0f}, sig_t0_down{0.0f}, chi2_ndof_down{0.0f};
    float dchi2_back{0.0f}, dchi2_back_cone{kNaNF}, z_comb_cone{kNaNF}, vgm_max_q{-1.0f};
    int32_t n_down_used{0}, n_down_stations{0};
    float t0_down_untrimmed{kNaNF}, chi2_down_untrimmed{kNaNF};
    int32_t n_down_trimmed{0};
    float trim_shift_ns{kNaNF}, max_station_spread{kNaNF};
    uint8_t split_valid{0};
    float split_station_dt{kNaNF}, split_station_pull{kNaNF};
    uint8_t passes_station_guard{0}, passes_phase_free_guard{0};
    int32_t vn0_status{-1}, vn1_status{-1};
    uint8_t vn0_sat{0}, vn1_sat{0}, v2_sat_flag{0}, unwrap_anomaly{0};
    float ev_w{1.0f};
};

void writeT4CovBranches(TTree* t, CovAccum& c, const std::string& pfx) {
    t->Branch((pfx + "_n").c_str(), &c.n);
    t->Branch((pfx + "_sx").c_str(), &c.sx);
    t->Branch((pfx + "_sy").c_str(), &c.sy);
    t->Branch((pfx + "_sxx").c_str(), &c.sxx);
    t->Branch((pfx + "_syy").c_str(), &c.syy);
    t->Branch((pfx + "_sxy").c_str(), &c.sxy);
}

class ConsumerT4 final : public IEventConsumer {
public:
    ConsumerT4(const EngineConfig& cfg,
               unsigned int nSlots,
               const std::shared_ptr<const TimingCalibrator>& calib)
        : m_calib(calib),
          m_slotRuns(nSlots),
          m_slotPers(nSlots),
          m_slotRecs(nSlots),
          m_slotAnyReplay(nSlots, 0u),
          m_anyReplay(cfg.mode == "replay-vault") {}

    std::string name() const override { return "t4"; }

    void onStage1(unsigned int slot, const SharedEventContext& ctx) override {
        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) rs.init(ctx.run, ctx.isMC, ctx.isCosmic, ctx.schema.hasReducedCharge, ctx.schema.hasVetoGm);
        ++rs.nTotal;
        if (!ctx.isMC && !ctx.isCosmic && !ctx.grlGood) { ++rs.nGrlFail; return; }
        if (ctx.isGenie && ctx.genie.vetoCaloNuPmt) return;
        if (!ctx.hasRunOffsets) ++rs.nNoRunOffsets;
        if (ctx.isColl) {
            ++rs.nColliding;
            if (ctx.passPhysTrig) ++rs.nCollidingPhysTrig;
        } else if (ctx.isBeam1) {
            ++rs.nBeam1;
            if (ctx.passPhysTrig) ++rs.nBeam1PhysTrig;
        } else if (ctx.isUnpaired) {
            ++rs.nUnpaired;
            if (ctx.passPhysTrig) ++rs.nUnpairedPhysTrig;
        } else if (ctx.isEmpty) {
            ++rs.nEmptyBcid;
            if (ctx.passPhysTrig) ++rs.nEmptyBcidPhysTrig;
        }
    }

    void onStage1bNonCollNoTrack(unsigned int slot, const SharedEventContext& ctx) override {
        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) rs.init(ctx.run, ctx.isMC, ctx.isCosmic, ctx.schema.hasReducedCharge, ctx.schema.hasVetoGm);
        ++rs.nAccDenomNonColl;
        const float q0 = ctx.stage1bVn.rawCharge[0];
        const float q1 = ctx.stage1bVn.rawCharge[1];
        const bool q0_30 = std::isfinite(q0) && q0 >= 30.0f;
        const bool q1_30 = std::isfinite(q1) && q1 >= 30.0f;
        if (q0_30) ++rs.nAccVn0Q30;
        if (q1_30) ++rs.nAccVn1Q30;
        if (q0_30 && q1_30) ++rs.nAccVnBothQ30;
        if (std::isfinite(q0) && q0 >= 40.0f) ++rs.nAccVn0Q40;
        if (std::isfinite(q1) && q1 >= 40.0f) ++rs.nAccVn1Q40;
        if (ctx.nonCollVnCalibrated) {
            const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
            const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
            if (q0_30 && ctx.evt.channels[iVN0].valid && std::isfinite(ctx.evt.channels[iVN0].tCalNs) &&
                ctx.evt.channels[iVN0].tCalNs > 2.2) ++rs.nAccVn0DelayedT1;
            if (q1_30 && ctx.evt.channels[iVN1].valid && std::isfinite(ctx.evt.channels[iVN1].tCalNs) &&
                ctx.evt.channels[iVN1].tCalNs > 2.2) ++rs.nAccVn1DelayedT1;
        }
    }

    void onBlinded(unsigned int slot, const SharedEventContext& ctx) override {
        auto& rs = m_slotRuns[slot][ctx.run];
        const bool t4HasRedQ = (ctx.isReplay && ctx.useAuxForEvent) ? ctx.effectiveHasRedQ : ctx.schema.hasReducedCharge;
        if (!rs.initialized) rs.init(ctx.run, ctx.isMC, ctx.isCosmic, t4HasRedQ, ctx.schema.hasVetoGm);
        ++rs.nBlinded;
    }

    void onUnblindedEvent(unsigned int slot, SharedEventContext& ctx) override {
        if (!m_calib || ctx.longTracks <= 0) return;
        auto& rs = m_slotRuns[slot][ctx.run];
        const bool t4HasRedQInit = (ctx.isReplay && ctx.useAuxForEvent) ? ctx.effectiveHasRedQ : ctx.schema.hasReducedCharge;
        if (!rs.initialized) rs.init(ctx.run, ctx.isMC, ctx.isCosmic, t4HasRedQInit, ctx.schema.hasVetoGm);

        const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
        const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
        const int iV20 = static_cast<int>(TimingChannel::Veto20);
        const int iT23 = static_cast<int>(TimingChannel::Timing23);
        const auto& tk = ctx.tk;
        const auto& raw = ctx.raw;
        const auto& aux = ctx.aux;
        const auto& evt = ctx.evt;
        const auto& down = ctx.down;
        const auto& diag = ctx.diagDown;

        // Non-colliding lt >= 1 accidental monitors (complements onStage1bNonCollNoTrack)
        if (ctx.isNonColl && !ctx.isReplay) {
            ++rs.nAccDenomNonColl;
            const bool q0_30 = std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
            const bool q1_30 = std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
            if (q0_30) ++rs.nAccVn0Q30;
            if (q1_30) ++rs.nAccVn1Q30;
            if (q0_30 && q1_30) ++rs.nAccVnBothQ30;
            if (std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 40.0) ++rs.nAccVn0Q40;
            if (std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 40.0) ++rs.nAccVn1Q40;
            if (q0_30 && evt.channels[iVN0].valid && std::isfinite(evt.channels[iVN0].tCalNs) && evt.channels[iVN0].tCalNs > 2.2) ++rs.nAccVn0DelayedT1;
            if (q1_30 && evt.channels[iVN1].valid && std::isfinite(evt.channels[iVN1].tCalNs) && evt.channels[iVN1].tCalNs > 2.2) ++rs.nAccVn1DelayedT1;
        }

        if (!ctx.isColl && !ctx.isNonColl && !ctx.isCosmic) return;

        const bool passCaloNuClean = ctx.isMC || ctx.isCosmic ||
            !(15821 <= ctx.run && ctx.run <= 16924) ||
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
            std::isfinite(ctx.ps0Eff) && ctx.ps0Eff > 2.5f &&
            std::isfinite(ctx.ps1Eff) && ctx.ps1Eff > 2.5f;

        if (ctx.isCosmic && ctx.longTracks > 0) ++rs.nCosmicLongTrk;

        const bool passLeadTrk =
            ctx.longTracks > 0 &&
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 100.0 &&
            tk.leadNLayers >= 7 &&
            std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
            std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;

        // Strictly unblinded CR-LowPz ([25,45), [45,68), [68,90) GeV; disjoint from pz > 100 GeV SR!)
        const bool passLowPzTrk =
            ctx.isColl && ctx.passPhysTrig && passCaloNuClean && passDownScint &&
            ctx.longTracks > 0 &&
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 25.0 && tk.leadPz0GeV < 90.0 &&
            tk.leadNLayers >= 7 &&
            std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
            std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;
        if (passLowPzTrk) {
            if (!ctx.isMC && !(tk.leadPz0GeV < 90.0)) {
                throw std::logic_error("TimingBlinding violation in ConsumerT4 CR-LowPz!");
            }
            const double rMaxLp = tk.leadRMax;
            const double rIFTLp = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
            const double rVNLp = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
            const double thetaLp = tk.leadThetaMrad;
            if (std::isfinite(rMaxLp) && std::isfinite(rIFTLp) && std::isfinite(rVNLp) && std::isfinite(thetaLp) &&
                rMaxLp < 95.0 && rIFTLp < 95.0 && rVNLp < 120.0 && thetaLp < 25.0) {
                const double wLp = ctx.isReplay ? static_cast<double>(ctx.replayWeight) : 1.0;
                const uint64_t wiLp = static_cast<uint64_t>(std::llround(std::max(1.0, wLp)));
                const int pBin = (tk.leadPz0GeV < 45.0) ? 0 : ((tk.leadPz0GeV < 68.0) ? 1 : 2);
                rs.nLowPzAll[pBin] += wiLp;
                accumulateT4StationStatus(rs.stationStatusCountsLowPz, raw, aux.timingStatus, wiLp);
                const double c2ndLp = down.valid ? (down.chi2 / static_cast<double>(std::max(1, down.ndof))) : kNaN;
                const bool downOkLp = down.valid && down.nUsed >= 2 &&
                    (diag.passes_station_guard != 0) && (diag.unwrap_anomaly == 0) &&
                    std::isfinite(down.t0Ns) && (std::abs(down.t0Ns) < 2.5) &&
                    (down.ndof <= 0 || c2ndLp < 5.0);
                if (downOkLp) {
                    rs.nLowPzDownOk[pBin] += wiLp;
                    const std::string perLp = ctx.isMC
                        ? TimingCalibrator::targetDataPeriodForMC(ctx.run, ctx.eventID)
                        : canonicalPeriodForDataRun(ctx.run);
                    auto& phLp = m_slotPers[slot][perLp];
                    if (!phLp.initialized) phLp.init(perLp);
                    const bool q0Lp = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                    const bool q1Lp = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                    const bool w0Lp = evt.channels[iVN0].valid && std::isfinite(ctx.dt0) &&
                        std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && raw[iVN0].width < 19.5 && q0Lp;
                    const bool w1Lp = evt.channels[iVN1].valid && std::isfinite(ctx.dt1) &&
                        std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && raw[iVN1].width < 19.5 && q1Lp;
                    if (w0Lp) phLp.hLowPzDt0[pBin].fill(ctx.dt0, wLp);
                    if (w1Lp) phLp.hLowPzDt1[pBin].fill(ctx.dt1, wLp);
                    if (w0Lp && w1Lp) {
                        const double dt10Lp = ctx.dt1 - ctx.dt0;
                        phLp.hLowPzDt10[pBin].fill(dt10Lp, wLp);
                        const bool passDt10 = std::abs(dt10Lp) < 2.5;
                        if (passDt10) {
                            phLp.hLowPzDt0Dt10Cut[pBin].fill(ctx.dt0, wLp);
                            phLp.hLowPzDt1Dt10Cut[pBin].fill(ctx.dt1, wLp);
                        }
                        if (std::abs(ctx.dt0) < 1.0 && std::abs(ctx.dt1) < 1.0) rs.nLowPz2HitPrompt[pBin] += wiLp;
                        if (ctx.dt0 > 1.5 && ctx.dt1 > 1.5) rs.nLowPzTailGt1p5[pBin] += wiLp;
                        if (ctx.dt0 > 3.5 && ctx.dt1 > 3.5) {
                            rs.nLowPzTailGt3p5[pBin] += wiLp;
                            if (passDt10) rs.nLowPzTailGt3p5Dt10Cut[pBin] += wiLp;
                        }
                    }
                }
            }
            return;
        }

        const bool passRelaxedCosmic =
            ctx.isCosmic && passDownScint && ctx.longTracks > 0 &&
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 20.0 &&
            tk.leadNLayers >= 6 &&
            std::isfinite(tk.leadThetaMrad) && tk.leadThetaMrad < 150.0;
        if (passRelaxedCosmic) ++rs.nCosmicDownScintTrk20;
        if (!passCaloNuClean || !passDownScint || (!passLeadTrk && !passRelaxedCosmic)) return;

        const double rMax = tk.leadRMax;
        const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
        const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
        const double theta = tk.leadThetaMrad;
        if (!std::isfinite(rMax) || !std::isfinite(rIFT) || !std::isfinite(rVN) || !std::isfinite(theta)) return;

        uint8_t region = 0;
        if (ctx.isCosmic) {
            if (passLeadTrk) {
                ++rs.nCosmicDownTrk;
                if (!ctx.hasRunOffsets) ++rs.nCosmicDownTrkNoOff;
            }
            region = T4_REG_COSMIC;
        } else if (ctx.isNonColl) {
            if (ctx.isBeam1) { region = T4_REG_NONCOLL_B1; ++rs.nNonCollB1DownTrk; }
            else if (ctx.isUnpaired) { region = T4_REG_NONCOLL_UNPAIRED; ++rs.nNonCollUnpDownTrk; }
            else { region = T4_REG_NONCOLL_EMPTY; ++rs.nNonCollEmptyDownTrk; }
        } else if (ctx.isColl && ctx.passPhysTrig) {
            const bool isKinSr = (rMax < 95.0 && rIFT < 95.0 && rVN < 120.0 && theta < 25.0);
            const bool isGeomOuter = !isKinSr && (rVN < 120.0 && theta < 25.0 && rMax < 135.0 && rIFT < 135.0 &&
                                      ((rMax >= 95.0 && rMax < 135.0) || (rIFT >= 95.0 && rIFT < 135.0)));
            const bool isGeomHiTheta = !isKinSr && (rVN < 120.0 && rMax < 135.0 && rIFT < 135.0 &&
                                        theta >= 25.0 && theta < 55.0);
            const bool isEdgeVn = (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 && rVN >= 120.0 && rVN < 180.0);
            if (isKinSr) region = T4_REG_KIN_SR;
            else if (isGeomOuter) region = T4_REG_CR_GEOM_OUTER;
            else if (isGeomHiTheta) region = T4_REG_CR_GEOM_HITHETA;
            else if (isEdgeVn) region = T4_REG_CR_EDGE_VN;
        }
        if (region == 0) return;

        // Compute split-station ABCD lazily (reused by T5 if enabled!)
        ctx.ensureDownAB();
        const auto& downA = ctx.downA;
        const auto& downB = ctx.downB;
        const double u0 = ctx.u0, u1 = ctx.u1;
        const double dt0 = ctx.dt0, dt1 = ctx.dt1;

        // Cold-scan & MC/non-Aux replay use native-only reduced charge matching standalone t4_bkg_scanner.cxx.
        // Aux-backed Data Vault replay reuses ctx.eval{0,1} & ctx.recQ{0,1}Red (already evaluated with full
        // Aux flags: auxFound, auxTimingOK, auxDuplicateConflict, auxBcidMismatch, auxMetaFlags).
        const bool t4UseReplayAux = ctx.isReplay && ctx.useAuxForEvent;
        const bool t4HasRedQ = t4UseReplayAux ? ctx.effectiveHasRedQ : ctx.schema.hasReducedCharge;
        ReducedChargePolicy::LayerInput t4RcIn0{};
        ReducedChargePolicy::LayerInput t4RcIn1{};
        ReducedChargePolicy::LayerEvaluation t4Eval0{};
        ReducedChargePolicy::LayerEvaluation t4Eval1{};
        if (t4UseReplayAux) {
            t4Eval0 = ctx.eval0;
            t4Eval1 = ctx.eval1;
        } else {
            t4RcIn0.useReducedCharge = ctx.schema.hasReducedCharge;
            t4RcIn0.isAuxSource = false;
            t4RcIn0.isMC = ctx.isMC;
            t4RcIn0.longTracks = ctx.longTracks;
            t4RcIn0.vnStatus = aux.vn0Status;
            t4RcIn0.qRedIn = ctx.schema.hasReducedCharge ? ctx.rawScint16.vn0RedCharge : -1.0f;
            t4RcIn0.qRaw = static_cast<float>(raw[iVN0].rawCharge);
            t4RcIn1 = t4RcIn0;
            t4RcIn1.vnStatus = aux.vn1Status;
            t4RcIn1.qRedIn = ctx.schema.hasReducedCharge ? ctx.rawScint16.vn1RedCharge : -1.0f;
            t4RcIn1.qRaw = static_cast<float>(raw[iVN1].rawCharge);
            t4Eval0 = ReducedChargePolicy::evaluateLayer(t4RcIn0);
            t4Eval1 = ReducedChargePolicy::evaluateLayer(t4RcIn1);
        }

        const bool za0Red = t4Eval0.zoneA;
        const bool za1Red = t4Eval1.zoneA;
        const bool za0Raw = std::isfinite(raw[iVN0].rawCharge) && (raw[iVN0].rawCharge < 40.0);
        const bool za1Raw = std::isfinite(raw[iVN1].rawCharge) && (raw[iVN1].rawCharge < 40.0);
        const bool zoneARed = za0Red && za1Red;
        const bool zoneARaw = za0Raw && za1Raw;

        const bool downGuardOk = (diag.passes_station_guard != 0) && (diag.unwrap_anomaly == 0) &&
            std::isfinite(down.t0Ns) && (std::abs(down.t0Ns) < 2.5);
        const double c2nd = down.valid ? (down.chi2 / static_cast<double>(std::max(1, down.ndof))) : kNaN;
        const bool downOk = down.valid && down.nUsed >= 2 && downGuardOk && (down.ndof <= 0 || c2nd < 5.0);
        const double c2ndA = downA.valid ? (downA.chi2 / static_cast<double>(std::max(1, downA.ndof))) : kNaN;
        const double c2ndB = downB.valid ? (downB.chi2 / static_cast<double>(std::max(1, downB.ndof))) : kNaN;
        const bool downAOk = downA.valid && downA.nUsed >= 1 && (downA.ndof <= 0 || c2ndA < 5.0);
        const bool downBOk = downB.valid && downB.nUsed >= 1 && (downB.ndof <= 0 || c2ndB < 5.0);

        bool passPhaseFreeGuard = false;
        bool downOkPhaseFree = false;
        if (!ctx.isMC && (ctx.isCosmic || ctx.isNonColl) && (ctx.isCosmic || ctx.distColl != 0)) {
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

        // Native-only SR blinding gate: if an Aux-Zone-A SR event is native-Zone-B delayed (or missing
        // calibrated time), blind it cleanly inside ConsumerT4 to match standalone t4_bkg_scanner.cxx!
        if (region == T4_REG_KIN_SR && !ctx.isMC) {
            const bool bAct0 = !std::isfinite(raw[iVN0].rawCharge) || !std::isfinite(t4Eval0.effectiveRedQ) || !za0Red ||
                TimingBlinding::isVetoNuZoneBActive(static_cast<float>(raw[iVN0].rawCharge), t4Eval0.effectiveRedQ);
            const bool bAct1 = !std::isfinite(raw[iVN1].rawCharge) || !std::isfinite(t4Eval1.effectiveRedQ) || !za1Red ||
                TimingBlinding::isVetoNuZoneBActive(static_cast<float>(raw[iVN1].rawCharge), t4Eval1.effectiveRedQ);
            if ((bAct0 && (!evt.channels[iVN0].valid || !down.valid || !std::isfinite(dt0) || dt0 > 1.5)) ||
                (bAct1 && (!evt.channels[iVN1].valid || !down.valid || !std::isfinite(dt1) || dt1 > 1.5))) {
                ++rs.nBlinded;
                return;
            }
        }

        const std::string per = ctx.isCosmic
            ? std::string("2024_cos")
            : (ctx.isMC ? TimingCalibrator::targetDataPeriodForMC(ctx.run, ctx.eventID)
                        : canonicalPeriodForDataRun(ctx.run));
        auto& ph = m_slotPers[slot][per];
        if (!ph.initialized) ph.init(per);
        const bool v20St512 = (aux.v20Status >= 0) && ((aux.v20Status & 512) != 0);

        const double w = ctx.isReplay ? static_cast<double>(ctx.replayWeight) : 1.0;
        const uint64_t wi = static_cast<uint64_t>(std::llround(std::max(1.0, w)));

        if (region == T4_REG_KIN_SR) {
            accumulateT4StationStatus(rs.stationStatusCountsSr, raw, aux.timingStatus, wi);
            if (diag.pretrim_unwrap_anomaly != 0) rs.nSrPreTrimUnwrapAnom += wi;
            if (diag.unwrap_anomaly != 0) rs.nSrPostTrimUnwrapAnom += wi;
            if (zoneARed) rs.nSrZoneARed30 += wi;
            if (zoneARaw) rs.nSrZoneARaw40 += wi;

            const bool q0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
            const bool q1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
            const bool promptDt1p0 = downOk && w0Ok && w1Ok && q0Mip && q1Mip && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0;
            const bool promptDt1p5 = downOk && w0Ok && w1Ok && q0Mip && q1Mip && std::abs(dt0) <= 1.5 && std::abs(dt1) <= 1.5;
            const bool promptU1p0 = downAOk && downBOk && w0uOk && w1uOk && q0Mip && q1Mip && std::abs(u0) < 1.0 && std::abs(u1) < 1.0;
            const bool promptU1p5 = downAOk && downBOk && w0uOk && w1uOk && q0Mip && q1Mip && std::abs(u0) <= 1.5 && std::abs(u1) <= 1.5;

            if (promptDt1p0) {
                rs.nSrPrompt2HitDt1p0 += wi;
                rs.covSrDt1p0.fill(dt0, dt1, w);
                if (v20St512) rs.covSrDt1p0St512.fill(dt0, dt1, w);
                ph.hSrRvn2Hit.fill(rVN, w);
                ph.hSrQ0Prompt.fill(raw[iVN0].rawCharge, w);
                ph.hSrQ1Prompt.fill(raw[iVN1].rawCharge, w);
                if (evt.channels[iT23].valid) ph.hDownT1Sat.fill(evt.channels[iT23].t1Ns, w);
                else if (evt.channels[iV20].valid) ph.hDownT1Sat.fill(evt.channels[iV20].t1Ns, w);
            }
            if (promptDt1p5) { rs.nSrPrompt2HitDt1p5 += wi; rs.covSrDt1p5.fill(dt0, dt1, w); }
            if (promptU1p0) {
                rs.nSrPrompt2HitU1p0 += wi;
                rs.covSrU1p0.fill(u0, u1, w);
                if (v20St512) rs.covSrU1p0St512.fill(u0, u1, w);
            }
            if (promptU1p5) { rs.nSrPrompt2HitU1p5 += wi; rs.covSrU1p5.fill(u0, u1, w); }

            if (!za0Red && za1Red && downOk && w0Ok && std::abs(dt0) <= 1.0) { rs.nSrPrompt1Hit0Red30 += wi; ph.hSrRvn1Hit0.fill(rVN, w); }
            if (za0Red && !za1Red && downOk && w1Ok && std::abs(dt1) <= 1.0) { rs.nSrPrompt1Hit1Red30 += wi; ph.hSrRvn1Hit1.fill(rVN, w); }
            if (!za0Raw && za1Raw && downOk && w0Ok && std::abs(dt0) <= 1.0) { rs.nSrPrompt1Hit0Raw40 += wi; ph.hSrRvn1Hit0Raw40.fill(rVN, w); }
            if (za0Raw && !za1Raw && downOk && w1Ok && std::abs(dt1) <= 1.0) { rs.nSrPrompt1Hit1Raw40 += wi; ph.hSrRvn1Hit1Raw40.fill(rVN, w); }

            if (downOk && w0Ok && q0Mip && (ctx.isMC || dt0 <= 1.5)) ph.hSrDt0Prompt.fill(dt0, w);
            if (downOk && w1Ok && q1Mip && (ctx.isMC || dt1 <= 1.5)) ph.hSrDt1Prompt.fill(dt1, w);
            if (downOk && w0Ok && w1Ok && q0Mip && q1Mip && (ctx.isMC || (dt0 <= 1.5 && dt1 <= 1.5))) ph.hSrDt10Prompt.fill(dt1 - dt0, w);
            if (downAOk && w0uOk && q0Mip && (ctx.isMC || dt0 <= 1.5)) ph.hSrU0Prompt.fill(u0, w);
            if (downBOk && w1uOk && q1Mip && (ctx.isMC || dt1 <= 1.5)) ph.hSrU1Prompt.fill(u1, w);
        } else if (region == T4_REG_CR_GEOM_OUTER || region == T4_REG_CR_GEOM_HITHETA) {
            rs.nGeomAll += wi;
            if (zoneARed) rs.nGeomZoneARed30 += wi;
            if (zoneARaw) rs.nGeomZoneARaw40 += wi;
            const bool q0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
            const bool q1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
            if (downOk && w0Ok && q0Mip) ph.hGeomDt0.fill(dt0, w);
            if (downOk && w1Ok && q1Mip) ph.hGeomDt1.fill(dt1, w);
            if (downOk && w0Ok && w1Ok && q0Mip && q1Mip) {
                const double dt10G = dt1 - dt0;
                ph.hGeomDt10.fill(dt10G, w);
                if (std::abs(dt10G) < 2.5) { ph.hGeomDt0Dt10Cut.fill(dt0, w); ph.hGeomDt1Dt10Cut.fill(dt1, w); }
            }
            if (downAOk && w0uOk && q0Mip) ph.hGeomU0.fill(u0, w);
            if (downBOk && w1uOk && q1Mip) ph.hGeomU1.fill(u1, w);
            if (downOk && w0Ok && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge > 200.0) ph.hGeomDt0HiQ.fill(dt0, w);
            if (downOk && w1Ok && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge > 200.0) ph.hGeomDt1HiQ.fill(dt1, w);
            if (downOk && w0Ok && q0Mip && std::isfinite(raw[iVN0].width) && raw[iVN0].width < 12.0) ph.hGeomDt0W12.fill(dt0, w);
            if (downOk && w1Ok && q1Mip && std::isfinite(raw[iVN1].width) && raw[iVN1].width < 12.0) ph.hGeomDt1W12.fill(dt1, w);
            if (downOk && evt.channels[iVN0].valid && std::isfinite(dt0) && q0Mip) {
                if (std::abs(dt0) <= 1.0) ph.hGeomWidthPrompt.fill(raw[iVN0].width, w);
                else if (dt0 > 1.5) ph.hGeomWidthPosTail.fill(raw[iVN0].width, w);
            }
            if (downOk && evt.channels[iVN1].valid && std::isfinite(dt1) && q1Mip) {
                if (std::abs(dt1) <= 1.0) ph.hGeomWidthPrompt.fill(raw[iVN1].width, w);
                else if (dt1 > 1.5) ph.hGeomWidthPosTail.fill(raw[iVN1].width, w);
            }
            if (downOk && w0Ok && w1Ok && q0Mip && q1Mip && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) {
                rs.nGeomPrompt2HitDt1p0 += wi;
                rs.covGeomDt1p0.fill(dt0, dt1, w);
                ph.hGeomRvn2Hit.fill(rVN, w);
                ph.hGeomQ0Prompt.fill(raw[iVN0].rawCharge, w);
                ph.hGeomQ1Prompt.fill(raw[iVN1].rawCharge, w);
            }
            if (downOk && w0Ok && w1Ok && q0Mip && q1Mip && std::abs(dt0) <= 1.5 && std::abs(dt1) <= 1.5) rs.covGeomDt1p5.fill(dt0, dt1, w);
            if (downAOk && downBOk && w0uOk && w1uOk && q0Mip && q1Mip && std::abs(u0) < 1.0 && std::abs(u1) < 1.0) {
                rs.nGeomPrompt2HitU1p0 += wi;
                rs.covGeomU1p0.fill(u0, u1, w);
            }
            if (downAOk && downBOk && w0uOk && w1uOk && q0Mip && q1Mip && std::abs(u0) <= 1.5 && std::abs(u1) <= 1.5) rs.covGeomU1p5.fill(u0, u1, w);
            if (!za0Red && za1Red && downOk && w0Ok && std::abs(dt0) <= 1.0) { rs.nGeomPrompt1Hit0Red30 += wi; ph.hGeomRvn1Hit0.fill(rVN, w); }
            if (za0Red && !za1Red && downOk && w1Ok && std::abs(dt1) <= 1.0) { rs.nGeomPrompt1Hit1Red30 += wi; ph.hGeomRvn1Hit1.fill(rVN, w); }
            if (!za0Raw && za1Raw && downOk && w0Ok && std::abs(dt0) <= 1.0) rs.nGeomPrompt1Hit0Raw40 += wi;
            if (za0Raw && !za1Raw && downOk && w1Ok && std::abs(dt1) <= 1.0) rs.nGeomPrompt1Hit1Raw40 += wi;
        } else if (region == T4_REG_CR_EDGE_VN) {
            rs.nEdgeVnAll += wi;
            if (zoneARed) rs.nEdgeVnZoneARed30 += wi;
            else rs.nEdgeVnZoneBRed30 += wi;
        } else if (!ctx.isMC && (region == T4_REG_NONCOLL_B1 || region == T4_REG_NONCOLL_UNPAIRED ||
                                 region == T4_REG_NONCOLL_EMPTY || region == T4_REG_COSMIC)) {
            if (region == T4_REG_NONCOLL_B1) { if (downOk) rs.nNonCollB1DownOkNom += wi; if (downOkPhaseFree) rs.nNonCollB1DownOkPhaseFree += wi; }
            else if (region == T4_REG_NONCOLL_UNPAIRED) { if (downOk) rs.nNonCollUnpDownOkNom += wi; if (downOkPhaseFree) rs.nNonCollUnpDownOkPhaseFree += wi; }
            else if (region == T4_REG_NONCOLL_EMPTY) { if (downOk) rs.nNonCollEmptyDownOkNom += wi; if (downOkPhaseFree) rs.nNonCollEmptyDownOkPhaseFree += wi; }
            else if (region == T4_REG_COSMIC) { if (downOk) rs.nCosmicDownOkNom += wi; if (downOkPhaseFree) rs.nCosmicDownOkPhaseFree += wi; }
            const bool hasDelayedZb = !zoneARed &&
                ((!za0Red && w0Ok && dt0 > 3.5 && dt0 < 18.0) || (!za1Red && w1Ok && dt1 > 3.5 && dt1 < 18.0));
            if (region == T4_REG_NONCOLL_EMPTY && hasDelayedZb) {
                if (downOk) rs.nNonCollEmptyZoneBDelayedNom += wi;
                if (downOkPhaseFree) rs.nNonCollEmptyZoneBDelayedPhaseFree += wi;
            }
            if (region == T4_REG_COSMIC && hasDelayedZb) {
                if (downOk) rs.nCosmicZoneBDelayedNom += wi;
                if (downOkPhaseFree) rs.nCosmicZoneBDelayedPhaseFree += wi;
            }
            if (downOkPhaseFree) {
                ph.hNonCollT0DownPhaseFree.fill(down.t0Ns, w);
                if (w0Ok) ph.hNonCollDt0PhaseFree.fill(dt0, w);
                if (w1Ok) ph.hNonCollDt1PhaseFree.fill(dt1, w);
            }
        }

        const bool oneHitAny = (za0Red != za1Red) || (za0Raw != za1Raw);
        const bool hasTail =
            (evt.channels[iVN0].valid && (std::abs(dt0) > 1.45 || std::abs(u0) > 1.45 || std::abs(ctx.pull0) > 2.45 || std::abs(ctx.zu0) > 2.45)) ||
            (evt.channels[iVN1].valid && (std::abs(dt1) > 1.45 || std::abs(u1) > 1.45 || std::abs(ctx.pull1) > 2.45 || std::abs(ctx.zu1) > 2.45));
        const double pSub = (region == T4_REG_KIN_SR) ? 0.002 : 0.01;
        // On Vault replay of already-prescaled prompt anchors (replayWeight > 1), do NOT double-prescale!
        const bool isPromptSub = (!ctx.isMC && region <= T4_REG_CR_GEOM_HITHETA)
            ? ((ctx.isReplay && ctx.replayWeight > 1.0f)
                   ? true
                   : (deterministicUniform01(ctx.run, ctx.eventID, 0x5434cafe1234abcdULL) < pSub))
            : false;

        bool keepRec = false;
        if (ctx.isCosmic || region >= T4_REG_CR_EDGE_VN || ctx.isGenie) keepRec = true;
        else if (ctx.isMC) {
            keepRec = (region == T4_REG_KIN_SR) || oneHitAny || hasTail ||
                      (deterministicUniform01(ctx.run, ctx.eventID, 0x9988776655443322ULL) < 0.05);
        } else {
            keepRec = oneHitAny || hasTail || isPromptSub;
        }
        if (!keepRec) return;

        const auto back = TimingCalibrator::evaluateBackwardHypothesisCached(evt, ctx.covCache, down, !za0Red, !za1Red);
        const auto backCone = m_calib->evaluateBackwardHypothesisCone(
            evt, down, ctx.covPeriod,
            raw[iVN0].rawCharge, raw[iVN0].xMm, raw[iVN0].yMm,
            raw[iVN1].rawCharge, raw[iVN1].xMm, raw[iVN1].yMm,
            30.0, !za0Red, !za1Red, ctx.covModel);
        const bool v2SatFlag = ((aux.v20Status >= 0) && ((static_cast<uint32_t>(aux.v20Status) & 4u) != 0u)) ||
                               ((aux.v21Status >= 0) && ((static_cast<uint32_t>(aux.v21Status) & 4u) != 0u));

        uint16_t fl = 0;
        if (t4HasRedQ) fl |= kT4FlagHasRedQ;
        if (ctx.passPhysTrig) fl |= kT4FlagPassPhysTrig;
        if (downOk) fl |= kT4FlagDownOk;
        if (downAOk) fl |= kT4FlagDownAValid;
        if (downBOk) fl |= kT4FlagDownBValid;
        if (downA.valid && downA.nUsed >= 2) fl |= kT4FlagDownAGE2;
        if (downB.valid && downB.nUsed >= 2) fl |= kT4FlagDownBGE2;
        if (evt.channels[iVN0].valid) fl |= kT4FlagVn0Valid;
        if (evt.channels[iVN1].valid) fl |= kT4FlagVn1Valid;
        if (v20St512) fl |= kT4FlagV20St512;
        if (isPromptSub) fl |= kT4FlagPromptSub;
        if (passLeadTrk) fl |= kT4FlagPassLeadTrk;

        T4TailRecord rec;
        rec.run = ctx.run;
        rec.eventID = ctx.eventID;
        rec.region = region;
        rec.genie_class = ctx.isGenie ? (ctx.genie.genieClass == 1 ? 1 : 2) : 0;
        rec.flags = fl;
        rec.pz0_gev = static_cast<float>(tk.leadPz0GeV);
        rec.r_max = static_cast<float>(rMax);
        rec.r_ift = static_cast<float>(rIFT);
        rec.r_vn = static_cast<float>(rVN);
        rec.theta_mrad = static_cast<float>(theta);
        rec.q0_raw = static_cast<float>(raw[iVN0].rawCharge);
        rec.q1_raw = static_cast<float>(raw[iVN1].rawCharge);
        if (t4UseReplayAux) {
            rec.q0_red = t4HasRedQ ? ctx.recQ0Red : -1.0f;
            rec.q1_red = t4HasRedQ ? ctx.recQ1Red : -1.0f;
        } else {
            rec.q0_red = ctx.schema.hasReducedCharge
                ? ((t4Eval0.valid && t4RcIn0.qRedIn < 0.0f)
                       ? ((std::abs(t4RcIn0.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : t4RcIn0.qRedIn)
                       : t4Eval0.effectiveRedQ)
                : -1.0f;
            rec.q1_red = ctx.schema.hasReducedCharge
                ? ((t4Eval1.valid && t4RcIn1.qRedIn < 0.0f)
                       ? ((std::abs(t4RcIn1.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : t4RcIn1.qRedIn)
                       : t4Eval1.effectiveRedQ)
                : -1.0f;
        }
        rec.w0 = static_cast<float>(raw[iVN0].width);
        rec.w1 = static_cast<float>(raw[iVN1].width);
        rec.dt0 = static_cast<float>(dt0);
        rec.dt1 = static_cast<float>(dt1);
        rec.pull0 = static_cast<float>(ctx.pull0);
        rec.pull1 = static_cast<float>(ctx.pull1);
        rec.u0 = static_cast<float>(u0);
        rec.u1 = static_cast<float>(u1);
        rec.zu0 = static_cast<float>(ctx.zu0);
        rec.zu1 = static_cast<float>(ctx.zu1);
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
        rec.vn0_sat = t4Eval0.saturated ? 1 : 0;
        rec.vn1_sat = t4Eval1.saturated ? 1 : 0;
        rec.v2_sat_flag = v2SatFlag ? 1 : 0;
        rec.unwrap_anomaly = diag.unwrap_anomaly;
        const bool t4DidSubsample =
            !ctx.isMC && !ctx.isCosmic && region <= T4_REG_CR_GEOM_HITHETA &&
            !oneHitAny && !hasTail && isPromptSub &&
            !(ctx.isReplay && ctx.replayWeight > 1.0f);
        rec.ev_w = (ctx.isReplay ? ctx.replayWeight : 1.0f) *
                   (t4DidSubsample ? static_cast<float>(1.0 / pSub) : 1.0f);
        if (ctx.isReplay) m_slotAnyReplay[slot] = 1u;
        m_slotRecs[slot].push_back(rec);
    }

    void onReplayRunLedger(const VaultV1RunLedgerRow& r) override {
        auto& rs = m_mergedRuns[r.run];
        if (!rs.initialized) {
            rs.init(r.run, r.is_mc != 0, r.is_cosmic != 0,
                    (r.effective_has_reduced_charge != 0) || (r.has_reduced_charge != 0),
                    r.has_vetogm != 0);
        }
        rs.nTotal += r.n_total; rs.nGrlFail += r.n_grl_fail; rs.nNoRunOffsets += r.n_no_offsets;
        rs.nColliding += r.n_colliding; rs.nCollidingPhysTrig += r.n_colliding_phys_trig;
        rs.nBeam1 += r.n_beam1; rs.nBeam1PhysTrig += r.n_beam1_phys_trig;
        rs.nUnpaired += r.n_unpaired; rs.nUnpairedPhysTrig += r.n_unpaired_phys_trig;
        rs.nEmptyBcid += r.n_empty; rs.nEmptyBcidPhysTrig += r.n_empty_phys_trig;
        rs.nAccDenomNonColl += r.n_acc_denom_noncoll;
        rs.nAccVn0Q30 += r.n_acc_vn0_q30; rs.nAccVn1Q30 += r.n_acc_vn1_q30;
        rs.nAccVn0DelayedT1 += r.n_acc_vn0_delayed_t1; rs.nAccVn1DelayedT1 += r.n_acc_vn1_delayed_t1;
        rs.nAccVnBothQ30 += r.n_acc_vnboth_q30; rs.nAccVn0Q40 += r.n_acc_vn0_q40; rs.nAccVn1Q40 += r.n_acc_vn1_q40;
        rs.nBlinded += r.n_blinded_sr_zoneb;
    }

    void mergeSlots() override {
        for (size_t s = 0; s < m_slotRuns.size(); ++s) {
            if (m_slotAnyReplay[s] != 0u) m_anyReplay = true;
            for (const auto& [r, d] : m_slotRuns[s]) m_mergedRuns[r].mergeFrom(d);
            for (const auto& [p, d] : m_slotPers[s]) m_mergedPers[p].mergeFrom(d);
            m_mergedRecs.insert(m_mergedRecs.end(), m_slotRecs[s].begin(), m_slotRecs[s].end());
        }
        std::sort(m_mergedRecs.begin(), m_mergedRecs.end(), [](const T4TailRecord& a, const T4TailRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            if (a.eventID != b.eventID) return a.eventID < b.eventID;
            return a.region < b.region;
        });
    }

    void writeOutputs(const EngineConfig& cfg) override {
        std::string outPath = cfg.outT4;
        if (outPath.empty() && !cfg.outputDir.empty()) {
            outPath = (std::filesystem::path(cfg.outputDir) / "t4.root").string();
        }
        if (outPath.empty()) return;
        const auto parent = std::filesystem::path(outPath).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        auto outFile = ScannerIo::openOutputRootZstd3(outPath);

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
        constexpr std::array<const char*, 3> kLp = {{"25_45", "45_68", "68_90"}};
        for (int b = 0; b < 3; ++b) {
            const std::string suf = kLp[b];
            st->Branch(("n_lowpz_all_" + suf).c_str(), &row.nLowPzAll[b]);
            st->Branch(("n_lowpz_downok_" + suf).c_str(), &row.nLowPzDownOk[b]);
            st->Branch(("n_lowpz_2hit_prompt_" + suf).c_str(), &row.nLowPz2HitPrompt[b]);
            st->Branch(("n_lowpz_tail_gt1p5_" + suf).c_str(), &row.nLowPzTailGt1p5[b]);
            st->Branch(("n_lowpz_tail_gt3p5_" + suf).c_str(), &row.nLowPzTailGt3p5[b]);
            st->Branch(("n_lowpz_tail_gt3p5_dt10cut_" + suf).c_str(), &row.nLowPzTailGt3p5Dt10Cut[b]);
        }
        writeT4CovBranches(st, row.covSrU1p0, "cov_sr_u_1p0");
        writeT4CovBranches(st, row.covSrDt1p0, "cov_sr_dt_1p0");
        writeT4CovBranches(st, row.covSrU1p5, "cov_sr_u_1p5");
        writeT4CovBranches(st, row.covSrDt1p5, "cov_sr_dt_1p5");
        writeT4CovBranches(st, row.covGeomU1p0, "cov_geom_u_1p0");
        writeT4CovBranches(st, row.covGeomDt1p0, "cov_geom_dt_1p0");
        writeT4CovBranches(st, row.covGeomU1p5, "cov_geom_u_1p5");
        writeT4CovBranches(st, row.covGeomDt1p5, "cov_geom_dt_1p5");
        writeT4CovBranches(st, row.covSrU1p0St512, "cov_sr_u_1p0_st512");
        writeT4CovBranches(st, row.covSrDt1p0St512, "cov_sr_dt_1p0_st512");
        for (const auto& [r, s] : m_mergedRuns) {
            row = s;
            period = s.isCosmic ? "2024_cos" : (s.isMC ? TimingCalibrator::mcFamilyForRun(r) : canonicalPeriodForDataRun(r));
            st->Fill();
        }
        st->Write();

        TTree* stStatus = new TTree("t4_station_status", "Per-run per-station waveform status breakdown");
        stStatus->Branch("run", &row.run);
        stStatus->Branch("period", &period);
        stStatus->Branch("is_mc", &row.isMC);
        stStatus->Branch("is_cosmic", &row.isCosmic);
        stStatus->Branch("counts_lowpz", row.stationStatusCountsLowPz, "counts_lowpz[6][6]/l");
        stStatus->Branch("counts_sr", row.stationStatusCountsSr, "counts_sr[6][6]/l");
        for (const auto& [r, s] : m_mergedRuns) {
            row = s;
            period = s.isCosmic ? "2024_cos" : (s.isMC ? TimingCalibrator::mcFamilyForRun(r) : canonicalPeriodForDataRun(r));
            stStatus->Fill();
        }
        stStatus->Write();

        TTree* ev = new TTree("t4_tail_events", "Stage T4 unblinded tails, 1-hit events, sidebands, non-colliding, cosmics & MC");
        T4TailRecord rec;
        ev->Branch("run", &rec.run); ev->Branch("eventID", &rec.eventID);
        ev->Branch("region", &rec.region); ev->Branch("genie_class", &rec.genie_class);
        ev->Branch("flags", &rec.flags);
        ev->Branch("pz0_gev", &rec.pz0_gev); ev->Branch("r_max", &rec.r_max);
        ev->Branch("r_ift", &rec.r_ift); ev->Branch("r_vn", &rec.r_vn); ev->Branch("theta_mrad", &rec.theta_mrad);
        ev->Branch("q0_raw", &rec.q0_raw); ev->Branch("q1_raw", &rec.q1_raw);
        ev->Branch("q0_red", &rec.q0_red); ev->Branch("q1_red", &rec.q1_red);
        ev->Branch("w0", &rec.w0); ev->Branch("w1", &rec.w1);
        ev->Branch("dt0", &rec.dt0); ev->Branch("dt1", &rec.dt1);
        ev->Branch("pull0", &rec.pull0); ev->Branch("pull1", &rec.pull1);
        ev->Branch("u0", &rec.u0); ev->Branch("u1", &rec.u1);
        ev->Branch("zu0", &rec.zu0); ev->Branch("zu1", &rec.zu1);
        ev->Branch("t0_down", &rec.t0_down); ev->Branch("sig_t0_down", &rec.sig_t0_down);
        ev->Branch("chi2_ndof_down", &rec.chi2_ndof_down);
        ev->Branch("dchi2_back", &rec.dchi2_back);
        ev->Branch("dchi2_back_cone", &rec.dchi2_back_cone);
        ev->Branch("z_comb_cone", &rec.z_comb_cone);
        ev->Branch("vgm_max_q", &rec.vgm_max_q);
        ev->Branch("n_down_used", &rec.n_down_used); ev->Branch("n_down_stations", &rec.n_down_stations);
        ev->Branch("t0_down_untrimmed", &rec.t0_down_untrimmed); ev->Branch("chi2_down_untrimmed", &rec.chi2_down_untrimmed);
        ev->Branch("n_down_trimmed", &rec.n_down_trimmed); ev->Branch("trim_shift_ns", &rec.trim_shift_ns);
        ev->Branch("max_station_spread", &rec.max_station_spread);
        ev->Branch("split_valid", &rec.split_valid);
        ev->Branch("split_station_dt", &rec.split_station_dt); ev->Branch("split_station_pull", &rec.split_station_pull);
        ev->Branch("passes_station_guard", &rec.passes_station_guard);
        ev->Branch("passes_phase_free_guard", &rec.passes_phase_free_guard);
        ev->Branch("vn0_status", &rec.vn0_status); ev->Branch("vn1_status", &rec.vn1_status);
        ev->Branch("vn0_sat", &rec.vn0_sat); ev->Branch("vn1_sat", &rec.vn1_sat);
        ev->Branch("v2_sat_flag", &rec.v2_sat_flag); ev->Branch("unwrap_anomaly", &rec.unwrap_anomaly);
        if (m_anyReplay) ev->Branch("ev_w", &rec.ev_w);
        for (const auto& item : m_mergedRecs) { rec = item; ev->Fill(); }
        ev->Write();

        for (const auto& [per, h] : m_mergedPers) {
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
            for (int b = 0; b < 3; ++b) {
                const std::string suf = kLp[b];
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

    uint64_t totalBlinded() const override {
        uint64_t b = 0;
        for (const auto& [r, s] : m_mergedRuns) b += s.nBlinded;
        return b;
    }

    uint64_t totalRecordsWritten() const override { return m_mergedRecs.size(); }

private:
    std::shared_ptr<const TimingCalibrator> m_calib;
    std::vector<std::unordered_map<int, T4RunStats>> m_slotRuns;
    std::vector<std::unordered_map<std::string, T4PeriodHists>> m_slotPers;
    std::vector<std::vector<T4TailRecord>> m_slotRecs;
    std::vector<uint8_t> m_slotAnyReplay;
    bool m_anyReplay{false};
    std::map<int, T4RunStats> m_mergedRuns;
    std::map<std::string, T4PeriodHists> m_mergedPers;
    std::vector<T4TailRecord> m_mergedRecs;
};

// ═════════════════════════════════════════════════════════════════════════════
// CONSUMER T5 — Exact 100% Schema-Compatible Grids, Bkg/MC Events & Truth Denoms
// ═════════════════════════════════════════════════════════════════════════════

constexpr int kNRvnFine = 6;
constexpr std::array<double, kNRvnFine + 1> kRvnFineEdges = {{0.0, 60.0, 90.0, 105.0, 115.0, 120.0, 180.0}};
constexpr int kNQFine = 5;
constexpr std::array<double, kNQFine + 1> kQFineEdges = {{0.0, 55.0, 130.0, 150.0, 180.0, 1e9}};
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
constexpr int kNZEdges = 29;
constexpr std::array<double, kNZEdges> kZEdges = {{
    2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75,
    4.00, 4.25, 4.50, 4.75, 5.00, 5.25, 5.50, 5.75,
    6.00, 6.25, 6.50, 6.75, 7.00, 7.25, 7.50, 7.75,
    8.00, 8.50, 9.00, 10.00, 12.00
}};
constexpr int kNWCap = 4;
constexpr std::array<double, kNWCap> kWCaps = {{19.5, 16.0, 12.0, 10.0}};
constexpr std::array<const char*, kNWCap> kWCapNames = {{"w19p5", "w16p0", "w12p0", "w10p0"}};

enum T5Region : uint8_t {
    T5_REG_KIN_SR = 1,
    T5_REG_CR_GEOM_OUTER = 2,
    T5_REG_CR_GEOM_HITHETA = 3,
    T5_REG_CR_EDGE_VN = 4,
    T5_REG_NONCOLL_B1 = 5,
    T5_REG_NONCOLL_UNPAIRED = 6,
    T5_REG_NONCOLL_EMPTY = 7,
    T5_REG_RELAXED_SR_ONLY = 9,
};

constexpr uint16_t kT5FlagHasRedQ = 1u << 0;
constexpr uint16_t kT5FlagPassPhysTrig = 1u << 1;
constexpr uint16_t kT5FlagDownOk = 1u << 2;
constexpr uint16_t kT5FlagDownAValid = 1u << 3;
constexpr uint16_t kT5FlagDownBValid = 1u << 4;
constexpr uint16_t kT5FlagDownAGE2 = 1u << 5;
constexpr uint16_t kT5FlagDownBGE2 = 1u << 6;
constexpr uint16_t kT5FlagVn0Valid = 1u << 7;
constexpr uint16_t kT5FlagVn1Valid = 1u << 8;
constexpr uint16_t kT5FlagZoneARed = 1u << 9;
constexpr uint16_t kT5FlagZoneARaw = 1u << 10;
constexpr uint16_t kT5FlagZoneAEra = 1u << 11;
constexpr uint16_t kT5FlagVn0ActiveEra = 1u << 12;
constexpr uint16_t kT5FlagVn1ActiveEra = 1u << 13;
constexpr uint16_t kT5FlagPassLeadTrk = 1u << 14;
constexpr uint16_t kT5FlagPassNominalSR = 1u << 15;

struct T5RunStats {
    bool initialized{false};
    int run{0};
    bool isMC{false}, hasReducedCharge{false};
    uint64_t nTotal{0}, nGrlFail{0}, nBlinded{0}, nNoOffsets{0};
    uint64_t nColliding{0}, nBeam1{0}, nUnpaired{0}, nEmpty{0};
    uint64_t nAccDenomBeam1{0}, nAccDenomUnpaired{0}, nAccDenomEmpty{0};
    uint64_t nSrZoneARed30{0}, nSrZoneARaw40{0}, nSrZoneAEra{0};
    uint64_t nSrPrompt2HitU1p0{0}, nSrPrompt2HitDt1p0{0};
    uint64_t nSr1Hit0Era{0}, nSr1Hit1Era{0};
    uint64_t nGeomAll{0}, nGeomZoneAEra{0}, nGeomPrompt2HitU1p0{0}, nGeomPrompt2HitDt1p0{0};
    uint64_t nEdgeVnAll{0}, nEdgeVnZoneAEra{0}, nEdgeVnZoneBEra{0};
    uint64_t nFidBox{0}, nFidLead{0};

    void init(int r, bool mc, bool redQ) {
        if (initialized) return;
        initialized = true; run = r; isMC = mc; hasReducedCharge = redQ;
    }

    void mergeFrom(const T5RunStats& o) {
        if (!initialized) init(o.run, o.isMC, o.hasReducedCharge);
        hasReducedCharge = hasReducedCharge || o.hasReducedCharge;
        nTotal += o.nTotal; nGrlFail += o.nGrlFail; nBlinded += o.nBlinded; nNoOffsets += o.nNoOffsets;
        nColliding += o.nColliding; nBeam1 += o.nBeam1; nUnpaired += o.nUnpaired; nEmpty += o.nEmpty;
        nAccDenomBeam1 += o.nAccDenomBeam1; nAccDenomUnpaired += o.nAccDenomUnpaired; nAccDenomEmpty += o.nAccDenomEmpty;
        nSrZoneARed30 += o.nSrZoneARed30; nSrZoneARaw40 += o.nSrZoneARaw40; nSrZoneAEra += o.nSrZoneAEra;
        nSrPrompt2HitU1p0 += o.nSrPrompt2HitU1p0; nSrPrompt2HitDt1p0 += o.nSrPrompt2HitDt1p0;
        nSr1Hit0Era += o.nSr1Hit0Era; nSr1Hit1Era += o.nSr1Hit1Era;
        nGeomAll += o.nGeomAll; nGeomZoneAEra += o.nGeomZoneAEra;
        nGeomPrompt2HitU1p0 += o.nGeomPrompt2HitU1p0; nGeomPrompt2HitDt1p0 += o.nGeomPrompt2HitDt1p0;
        nEdgeVnAll += o.nEdgeVnAll; nEdgeVnZoneAEra += o.nEdgeVnZoneAEra; nEdgeVnZoneBEra += o.nEdgeVnZoneBEra;
        nFidBox += o.nFidBox; nFidLead += o.nFidLead;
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
        initialized = true; period = p;
        std::vector<double> rvnE(kRvnFineEdges.begin(), kRvnFineEdges.end());
        std::vector<double> qE(kQFineEdges.begin(), kQFineEdges.end());
        std::vector<double> tE(kTEdges.begin(), kTEdges.end());
        std::vector<double> zE(kZEdges.begin(), kZEdges.end());
        for (int wi = 0; wi < kNWCap; ++wi) {
            denSrU[wi].init(rvnE, qE); denSrDt[wi].init(rvnE, qE);
            denGeomU[wi].init(rvnE, qE); denGeomDt[wi].init(rvnE, qE);
            tailGeomU0Pos[wi].init(rvnE, qE, tE); tailGeomU1Pos[wi].init(rvnE, qE, tE);
            tailGeomDt0Pos[wi].init(rvnE, qE, tE); tailGeomDt1Pos[wi].init(rvnE, qE, tE);
            tailGeomZu0Pos[wi].init(rvnE, qE, zE); tailGeomZu1Pos[wi].init(rvnE, qE, zE);
            tailSrU0Neg[wi].init(rvnE, qE, tE); tailSrU1Neg[wi].init(rvnE, qE, tE);
            tailSrDt0Neg[wi].init(rvnE, qE, tE); tailSrDt1Neg[wi].init(rvnE, qE, tE);
            tailSrZu0Neg[wi].init(rvnE, qE, zE); tailSrZu1Neg[wi].init(rvnE, qE, zE);
            accBeam1Vn0[wi].init(tE, qE); accBeam1Vn1[wi].init(tE, qE);
            accEmpUnpVn0[wi].init(tE, qE); accEmpUnpVn1[wi].init(tE, qE);
        }
    }

    void mergeFrom(const T5PeriodGrid& o) {
        if (!initialized) init(o.period);
        for (int wi = 0; wi < kNWCap; ++wi) {
            denSrU[wi].addFrom(o.denSrU[wi]); denSrDt[wi].addFrom(o.denSrDt[wi]);
            denGeomU[wi].addFrom(o.denGeomU[wi]); denGeomDt[wi].addFrom(o.denGeomDt[wi]);
            tailGeomU0Pos[wi].addFrom(o.tailGeomU0Pos[wi]); tailGeomU1Pos[wi].addFrom(o.tailGeomU1Pos[wi]);
            tailGeomDt0Pos[wi].addFrom(o.tailGeomDt0Pos[wi]); tailGeomDt1Pos[wi].addFrom(o.tailGeomDt1Pos[wi]);
            tailGeomZu0Pos[wi].addFrom(o.tailGeomZu0Pos[wi]); tailGeomZu1Pos[wi].addFrom(o.tailGeomZu1Pos[wi]);
            tailSrU0Neg[wi].addFrom(o.tailSrU0Neg[wi]); tailSrU1Neg[wi].addFrom(o.tailSrU1Neg[wi]);
            tailSrDt0Neg[wi].addFrom(o.tailSrDt0Neg[wi]); tailSrDt1Neg[wi].addFrom(o.tailSrDt1Neg[wi]);
            tailSrZu0Neg[wi].addFrom(o.tailSrZu0Neg[wi]); tailSrZu1Neg[wi].addFrom(o.tailSrZu1Neg[wi]);
            accBeam1Vn0[wi].addFrom(o.accBeam1Vn0[wi]); accBeam1Vn1[wi].addFrom(o.accBeam1Vn1[wi]);
            accEmpUnpVn0[wi].addFrom(o.accEmpUnpVn0[wi]); accEmpUnpVn1[wi].addFrom(o.accEmpUnpVn1[wi]);
        }
    }
};

struct T5BkgRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t region{0}, is_prompt_sub{0};
    uint16_t flags{0};
    float pz0_gev{0.0f}, r_max{0.0f}, r_ift{0.0f}, r_vn{0.0f}, theta_mrad{0.0f};
    float q0_raw{0.0f}, q1_raw{0.0f}, q0_red{0.0f}, q1_red{0.0f};
    float dt0{0.0f}, dt1{0.0f}, sig_dt0{0.0f}, sig_dt1{0.0f}, w0{0.0f}, w1{0.0f};
    float chi2_ndof_down{0.0f}, t0_down{0.0f}, sig_t0_down{0.0f};
    float pull0{0.0f}, pull1{0.0f}, u0{0.0f}, u1{0.0f}, zu0{0.0f}, zu1{0.0f};
    float dchi2_back{0.0f}, z_comb{0.0f};
    int32_t n_down_used{0}, n_down_stations{0};
    float t0_down_untrimmed{kNaNF}, chi2_down_untrimmed{kNaNF};
    int32_t n_down_trimmed{0};
    float trim_shift_ns{kNaNF}, max_station_spread{kNaNF};
    uint8_t split_valid{0};
    float split_station_dt{kNaNF}, split_station_pull{kNaNF};
    uint8_t passes_station_guard{0};
    int32_t vn0_status{-1}, vn1_status{-1};
    uint8_t vn0_sat{0}, vn1_sat{0}, v2_sat_flag{0}, unwrap_anomaly{0};
};

struct T5McRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t region{0}, genie_class{0}, in_lead_block{0}, primary_valid{0}, confirmed{0};
    uint16_t flags{0};
    int16_t truth_pdg{0}, truth_bin30_m12{-1}, truth_bin30_p12{-1};
    float incoming_px_mev{0.0f}, incoming_py_mev{0.0f}, incoming_pz_mev{0.0f};
    float truth_E_gev{0.0f}, truth_pz_mu_gev{0.0f}, truth_y_inel{0.0f};
    float truth_x_mm{0.0f}, truth_y_mm{0.0f}, truth_z_mm{0.0f}, truth_r_mm{0.0f};
    float crossing_angle_urad{0.0f};
    float pz0_gev{0.0f}, p0_gev{0.0f}, lead_q{0.0f}, theta_mrad{0.0f};
    float r_max{0.0f}, r_ift{0.0f}, r_vn{0.0f}, chi2_ndf{0.0f};
    float x_vn_mm{0.0f}, y_vn_mm{0.0f}, x_v1_mm{0.0f}, y_v1_mm{0.0f};
    float v20_q{0.0f}, v21_q{0.0f}, tim_q_match{0.0f}, ps0_q{0.0f}, ps1_q{0.0f};
    float q0_raw{0.0f}, q1_raw{0.0f}, q0_red{0.0f}, q1_red{0.0f}, w0{0.0f}, w1{0.0f};
    float dt0{0.0f}, dt1{0.0f}, sig_dt0{0.0f}, sig_dt1{0.0f};
    float dt0_unsmeared{0.0f}, dt1_unsmeared{0.0f};
    float dt0_cone75{0.0f}, dt1_cone75{0.0f}, sig_dt0_cone75{0.0f}, sig_dt1_cone75{0.0f};
    float u0{0.0f}, u1{0.0f}, pull0{0.0f}, pull1{0.0f}, zu0{0.0f}, zu1{0.0f};
    float t0_down{0.0f}, sig_t0_down{0.0f}, chi2_ndof_down{0.0f};
    float dchi2_back{0.0f}, z_comb{0.0f}, z_misalign{0.0f};
    int32_t n_down_used{0}, n_down_stations{0};
    float t0_down_untrimmed{kNaNF}, chi2_down_untrimmed{kNaNF};
    int32_t n_down_trimmed{0};
    float trim_shift_ns{kNaNF}, max_station_spread{kNaNF};
    uint8_t split_valid{0};
    float split_station_dt{kNaNF}, split_station_pull{kNaNF};
    uint8_t passes_station_guard{0};
    int32_t vn0_status{-1}, vn1_status{-1};
    uint8_t vn0_sat{0}, vn1_sat{0}, v2_sat_flag{0}, unwrap_anomaly{0};
    std::array<float, 62> x_ml{};
};

class ConsumerT5 final : public IEventConsumer {
public:
    ConsumerT5(const EngineConfig& cfg,
               unsigned int nSlots,
               const std::shared_ptr<const TimingCalibrator>& calib)
        : m_sample(cfg.sample),
          m_isGenie(cfg.isGenie()),
          m_calib(calib),
          m_slotRuns(nSlots),
          m_slotGrids(nSlots),
          m_slotTruth(nSlots),
          m_slotBkg(nSlots),
          m_slotMc(nSlots) {}

    std::string name() const override { return "t5"; }

    void onStage1(unsigned int slot, const SharedEventContext& ctx) override {
        if (ctx.isCosmic) return;
        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) rs.init(ctx.run, ctx.isMC, ctx.effectiveHasRedQ);
        ++rs.nTotal;
        if (!ctx.isMC && !ctx.grlGood) { ++rs.nGrlFail; return; }
        if (ctx.isGenie) return; // GENIE denominators tallied in onGenieTruth
        if (!ctx.hasRunOffsets) ++rs.nNoOffsets;
        if (ctx.isColl) ++rs.nColliding;
        else if (ctx.isBeam1) ++rs.nBeam1;
        else if (ctx.isUnpaired) ++rs.nUnpaired;
        else if (ctx.isEmpty) ++rs.nEmpty;
        if (ctx.isNonColl) {
            if (ctx.isBeam1) ++rs.nAccDenomBeam1;
            else if (ctx.isUnpaired) ++rs.nAccDenomUnpaired;
            else ++rs.nAccDenomEmpty;
        }
    }

    void onGenieTruth(unsigned int slot, const SharedEventContext& ctx) override {
        if (!ctx.isGenie || ctx.genie.vetoCaloNuPmt) return;
        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) rs.init(ctx.run, true, ctx.effectiveHasRedQ);
        ++rs.nColliding;

        const auto& g = ctx.genie;
        if (g.genieClass == 1) {
            if (g.inLeadBlock) ++rs.nFidLead;
            else ++rs.nFidBox;

            auto& th = m_slotTruth[slot][ctx.run];
            th.run = ctx.run;
            if (g.bin30M12 >= 0 && g.bin30M12 < 30) {
                if (g.inLeadBlock) th.bin30LeadM12[g.bin30M12] += 1.0;
                else th.bin30BoxM12[g.bin30M12] += 1.0;
            }
            if (g.bin30P12 >= 0 && g.bin30P12 < 30) {
                if (g.inLeadBlock) th.bin30LeadP12[g.bin30P12] += 1.0;
                else th.bin30BoxP12[g.bin30P12] += 1.0;
            }
            static constexpr std::array<double, 25> kEEdges = {{
                100, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1250, 1500,
                1800, 2200, 2600, 3000, 3600, 4200, 5000, 6000, 7500, 9000, 11000, 15000, 20000
            }};
            static constexpr std::array<double, 25> kPzEdges = {{
                100, 140, 180, 230, 300, 380, 480, 600, 750, 950, 1200, 1500,
                1900, 2400, 3000, 3800, 4800, 6000, 7500, 9500, 12000, 15000, 18000, 22000, 30000
            }};
            auto binIdx = [](double val, const auto& edges) -> int {
                if (!std::isfinite(val) || val < edges.front() || val >= edges.back()) return -1;
                auto it = std::upper_bound(edges.begin(), edges.end(), val);
                int b = static_cast<int>(it - edges.begin()) - 1;
                return (b >= 0 && b < static_cast<int>(edges.size()) - 1) ? b : -1;
            };
            const int ibE = binIdx(g.truthEGeV, kEEdges);
            if (ibE >= 0) th.fidEnu[ibE] += 1.0;
            const int ibPz = binIdx(g.truthPzMuGeV, kPzEdges);
            if (ibPz >= 0) th.fidPzMu[ibPz] += 1.0;
            if (g.primaryValid && std::isfinite(g.truthYInel) && g.truthYInel >= 0.0 && g.truthYInel < 1.0) {
                th.fidYInel[std::min(19, static_cast<int>(g.truthYInel * 20.0))] += 1.0;
            }
            if (std::isfinite(g.zMm) && g.zMm >= -3100.0 && g.zMm < -1600.0) {
                th.fidZVtx[std::min(29, static_cast<int>((g.zMm + 3100.0) / 50.0))] += 1.0;
            }
            if (std::isfinite(g.rMm) && g.rMm >= 0.0 && g.rMm < 100.0) {
                th.fidRVtx[std::min(19, static_cast<int>(g.rMm / 5.0))] += 1.0;
            }
            th.fidQMu[g.pdg > 0 ? 0 : 1] += 1.0;
        }
    }

    void onStage1bNonCollNoTrack(unsigned int slot, const SharedEventContext& ctx) override {
        if (!ctx.nonCollVnCalibrated || ctx.isGenie || ctx.isCosmic) return;
        const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
        const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
        const std::string per = canonicalPeriodForDataRun(ctx.run);
        auto& pg = m_slotGrids[slot][per];
        if (!pg.initialized) pg.init(per);
        const float q0 = ctx.stage1bVn.rawCharge[0], q1 = ctx.stage1bVn.rawCharge[1];
        const float w0 = ctx.stage1bVn.width[0], w1 = ctx.stage1bVn.width[1];
        const bool q0_30 = std::isfinite(q0) && q0 >= 30.0f;
        const bool q1_30 = std::isfinite(q1) && q1 >= 30.0f;
        for (int wi = 0; wi < kNWCap; ++wi) {
            const double wm = kWCaps[wi];
            if (q0_30 && ctx.evt.channels[iVN0].valid && std::isfinite(w0) && w0 > 1.5f && w0 < wm &&
                std::isfinite(ctx.evt.channels[iVN0].tCalNs)) {
                if (ctx.isBeam1) pg.accBeam1Vn0[wi].fill(ctx.evt.channels[iVN0].tCalNs, q0);
                else pg.accEmpUnpVn0[wi].fill(ctx.evt.channels[iVN0].tCalNs, q0);
            }
            if (q1_30 && ctx.evt.channels[iVN1].valid && std::isfinite(w1) && w1 > 1.5f && w1 < wm &&
                std::isfinite(ctx.evt.channels[iVN1].tCalNs)) {
                if (ctx.isBeam1) pg.accBeam1Vn1[wi].fill(ctx.evt.channels[iVN1].tCalNs, q1);
                else pg.accEmpUnpVn1[wi].fill(ctx.evt.channels[iVN1].tCalNs, q1);
            }
        }
    }

    void onBlinded(unsigned int slot, const SharedEventContext& ctx) override {
        if (ctx.isCosmic) return;
        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) rs.init(ctx.run, ctx.isMC, ctx.effectiveHasRedQ);
        ++rs.nBlinded;
    }

    void onUnblindedEvent(unsigned int slot, SharedEventContext& ctx) override {
        if (!m_calib || ctx.isCosmic || ctx.longTracks <= 0) return;
        if (!ctx.isMC && !ctx.grlGood) return;

        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) rs.init(ctx.run, ctx.isMC, ctx.effectiveHasRedQ);

        const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
        const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
        const auto& tk = ctx.tk;
        const auto& raw = ctx.raw;
        const auto& aux = ctx.aux;
        const auto& evt = ctx.evt;
        const auto& down = ctx.down;
        const auto& diag = ctx.diagDown;

        const std::string per = ctx.isMC
            ? TimingCalibrator::targetDataPeriodForMC(ctx.run, ctx.eventID)
            : canonicalPeriodForDataRun(ctx.run);

        if (ctx.isNonColl && !ctx.isGenie && !ctx.isReplay) {
            const bool q0_ge30 = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
            const bool q1_ge30 = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
            if (q0_ge30 || q1_ge30) {
                auto& pg = m_slotGrids[slot][per];
                if (!pg.initialized) pg.init(per);
                for (int wi = 0; wi < kNWCap; ++wi) {
                    const double wm = kWCaps[wi];
                    if (q0_ge30 && evt.channels[iVN0].valid && std::isfinite(raw[iVN0].width) &&
                        raw[iVN0].width > 1.5 && raw[iVN0].width < wm && std::isfinite(evt.channels[iVN0].tCalNs)) {
                        if (ctx.isBeam1) pg.accBeam1Vn0[wi].fill(evt.channels[iVN0].tCalNs, raw[iVN0].rawCharge);
                        else pg.accEmpUnpVn0[wi].fill(evt.channels[iVN0].tCalNs, raw[iVN0].rawCharge);
                    }
                    if (q1_ge30 && evt.channels[iVN1].valid && std::isfinite(raw[iVN1].width) &&
                        raw[iVN1].width > 1.5 && raw[iVN1].width < wm && std::isfinite(evt.channels[iVN1].tCalNs)) {
                        if (ctx.isBeam1) pg.accBeam1Vn1[wi].fill(evt.channels[iVN1].tCalNs, raw[iVN1].rawCharge);
                        else pg.accEmpUnpVn1[wi].fill(evt.channels[iVN1].tCalNs, raw[iVN1].rawCharge);
                    }
                }
            }
        }

        if (!ctx.isNonColl && !(ctx.isColl && ctx.passPhysTrig)) return;

        const bool passCaloNuClean = ctx.isMC ||
            !(15821 <= ctx.run && ctx.run <= 16924) ||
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

        const bool passDownScintNom =
            std::isfinite(aux.veto20Charge) && aux.veto20Charge > 40.0f &&
            std::isfinite(aux.veto21Charge) && aux.veto21Charge > 40.0f &&
            hitsTimingNom &&
            std::isfinite(ctx.ps0Eff) && ctx.ps0Eff > 2.5f &&
            std::isfinite(ctx.ps1Eff) && ctx.ps1Eff > 2.5f;
        const bool passDownScintRelax =
            std::isfinite(aux.veto20Charge) && aux.veto20Charge > 30.0f &&
            std::isfinite(aux.veto21Charge) && aux.veto21Charge > 30.0f &&
            hitsTimingRelax &&
            std::isfinite(ctx.ps0Eff) && ctx.ps0Eff > 1.8f &&
            std::isfinite(ctx.ps1Eff) && ctx.ps1Eff > 1.8f;

        const bool passLeadTrkNom =
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 100.0 &&
            tk.leadNLayers >= 7 &&
            std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
            std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;
        const bool passLeadTrkRelax =
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 80.0 &&
            tk.leadNLayers >= 7 &&
            std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
            std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 18.0;

        if (!passCaloNuClean) return;
        if (!ctx.isGenie && (!passDownScintNom || !passLeadTrkNom)) return;
        if (ctx.isGenie && (!passDownScintRelax || !passLeadTrkRelax)) return;

        const double rMax = tk.leadRMax;
        const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
        const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
        const double theta = tk.leadThetaMrad;
        if (!std::isfinite(rMax) || !std::isfinite(rIFT) || !std::isfinite(rVN) || !std::isfinite(theta)) return;

        const bool passNomGeom = passDownScintNom && passLeadTrkNom &&
            (rMax < 95.0 && rIFT < 95.0 && rVN < 120.0 && theta < 25.0);
        const bool passRelaxGeom = passDownScintRelax && passLeadTrkRelax &&
            (rMax < 98.0 && rIFT < 100.0 && rVN < 128.0 && theta < 27.0);

        uint8_t region = 0;
        if (ctx.isNonColl) {
            if (ctx.isBeam1) region = T5_REG_NONCOLL_B1;
            else if (ctx.isUnpaired) region = T5_REG_NONCOLL_UNPAIRED;
            else region = T5_REG_NONCOLL_EMPTY;
        } else if (ctx.isColl && ctx.passPhysTrig) {
            if (passNomGeom) region = T5_REG_KIN_SR;
            else if (passDownScintNom && passLeadTrkNom) {
                const bool isGeomOuter = (rVN < 120.0 && theta < 25.0 && rMax < 135.0 && rIFT < 135.0 &&
                                          ((rMax >= 95.0 && rMax < 135.0) || (rIFT >= 95.0 && rIFT < 135.0)));
                const bool isGeomHiTheta = (rVN < 120.0 && rMax < 135.0 && rIFT < 135.0 &&
                                            theta >= 25.0 && theta < 55.0);
                const bool isEdgeVn = (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 && rVN >= 120.0 && rVN < 180.0);
                if (isGeomOuter) region = T5_REG_CR_GEOM_OUTER;
                else if (isGeomHiTheta) region = T5_REG_CR_GEOM_HITHETA;
                else if (isEdgeVn) region = T5_REG_CR_EDGE_VN;
            }
            if (region == 0 && ctx.isGenie && passRelaxGeom) region = T5_REG_RELAXED_SR_ONLY;
        }
        if (region == 0) return;

        const bool za0Era = ctx.eval0.zoneA;
        const bool za1Era = ctx.eval1.zoneA;
        const bool zoneAEra = za0Era && za1Era;
        const bool za0Raw = std::isfinite(raw[iVN0].rawCharge) && (raw[iVN0].rawCharge < 40.0);
        const bool za1Raw = std::isfinite(raw[iVN1].rawCharge) && (raw[iVN1].rawCharge < 40.0);
        const bool zoneARaw = za0Raw && za1Raw;

        // T5 strict extra guard on Data REG_KIN_SR (matches standalone t5_scanner.cxx:3292-3306)
        if (region == T5_REG_KIN_SR && !ctx.isMC) {
            const bool bAct0 = !std::isfinite(raw[iVN0].rawCharge) || !std::isfinite(ctx.eval0.effectiveRedQ) || !za0Era ||
                TimingBlinding::isVetoNuZoneBActive(static_cast<float>(raw[iVN0].rawCharge), ctx.eval0.effectiveRedQ);
            const bool bAct1 = !std::isfinite(raw[iVN1].rawCharge) || !std::isfinite(ctx.eval1.effectiveRedQ) || !za1Era ||
                TimingBlinding::isVetoNuZoneBActive(static_cast<float>(raw[iVN1].rawCharge), ctx.eval1.effectiveRedQ);
            if ((bAct0 && (!evt.channels[iVN0].valid || !down.valid || !std::isfinite(ctx.dt0) || ctx.dt0 > 1.5)) ||
                (bAct1 && (!evt.channels[iVN1].valid || !down.valid || !std::isfinite(ctx.dt1) || ctx.dt1 > 1.5))) {
                throw std::logic_error("TimingBlinding violation in ConsumerT5 REG_KIN_SR!");
            }
            if (!zoneAEra && ((!down.valid) || !evt.channels[iVN0].valid || !evt.channels[iVN1].valid ||
                              !std::isfinite(ctx.dt0) || !std::isfinite(ctx.dt1) || ctx.dt0 > 1.5 || ctx.dt1 > 1.5)) {
                ++rs.nBlinded;
                return;
            }
        }

        ctx.ensureDownAB();
        const auto& downA = ctx.downA;
        const auto& downB = ctx.downB;
        const double dt0 = ctx.dt0, dt1 = ctx.dt1;
        const double u0 = ctx.u0, u1 = ctx.u1;
        const double pull0Val = ctx.pull0, pull1Val = ctx.pull1;
        const double zu0Val = ctx.zu0, zu1Val = ctx.zu1;

        const bool downGuardOk = (diag.passes_station_guard != 0) && (diag.unwrap_anomaly == 0) &&
            std::isfinite(down.t0Ns) && (std::abs(down.t0Ns) < 2.5);
        const double c2nd = down.valid ? (down.chi2 / static_cast<double>(std::max(1, down.ndof))) : kNaN;
        const bool downOk = down.valid && down.nUsed >= 2 && downGuardOk && (down.ndof <= 0 || c2nd < 10.0);
        const bool downOk5 = down.valid && down.nUsed >= 2 && downGuardOk && (down.ndof <= 0 || c2nd < 5.0);
        const double c2ndA = downA.valid ? (downA.chi2 / static_cast<double>(std::max(1, downA.ndof))) : kNaN;
        const double c2ndB = downB.valid ? (downB.chi2 / static_cast<double>(std::max(1, downB.ndof))) : kNaN;
        const bool downAOk = downA.valid && downA.nUsed >= 1 && (downA.ndof <= 0 || c2ndA < 5.0);
        const bool downBOk = downB.valid && downB.nUsed >= 1 && (downB.ndof <= 0 || c2ndB < 5.0);
        const double qMax = (std::isfinite(raw[iVN0].rawCharge) && std::isfinite(raw[iVN1].rawCharge))
            ? std::max(raw[iVN0].rawCharge, raw[iVN1].rawCharge) : kNaN;

        const auto back = TimingCalibrator::evaluateBackwardHypothesisCached(evt, ctx.covCache, down, !za0Era, !za1Era);

        const double w = ctx.isReplay ? static_cast<double>(ctx.replayWeight) : 1.0;
        const uint64_t wiCnt = static_cast<uint64_t>(std::llround(std::max(1.0, w)));

        if (region == T5_REG_KIN_SR) {
            if (zoneAEra) { rs.nSrZoneARed30 += wiCnt; rs.nSrZoneAEra += wiCnt; }
            if (zoneARaw) rs.nSrZoneARaw40 += wiCnt;
            const bool q0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
            const bool q1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
            const bool v0Ok = evt.channels[iVN0].valid && std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && q0Mip;
            const bool v1Ok = evt.channels[iVN1].valid && std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && q1Mip;
            if (downOk5 && v0Ok && v1Ok && raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) rs.nSrPrompt2HitDt1p0 += wiCnt;
            if (downAOk && downBOk && v0Ok && v1Ok && raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                std::abs(u0) < 1.0 && std::abs(u1) < 1.0) rs.nSrPrompt2HitU1p0 += wiCnt;
            if (!za0Era && za1Era && downOk && evt.channels[iVN0].valid && std::isfinite(dt0) && std::abs(dt0) <= 1.0) rs.nSr1Hit0Era += wiCnt;
            if (za0Era && !za1Era && downOk && evt.channels[iVN1].valid && std::isfinite(dt1) && std::abs(dt1) <= 1.0) rs.nSr1Hit1Era += wiCnt;

            if (!ctx.isGenie && v0Ok && v1Ok) {
                auto& pg = m_slotGrids[slot][per];
                if (!pg.initialized) pg.init(per);
                for (int wi = 0; wi < kNWCap; ++wi) {
                    const double wm = kWCaps[wi];
                    if (raw[iVN0].width >= wm || raw[iVN1].width >= wm) continue;
                    if (downAOk && downBOk && std::abs(u0) < 1.0 && std::abs(u1) < 1.0) pg.denSrU[wi].fill(rVN, qMax, w);
                    if (downOk5 && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) pg.denSrDt[wi].fill(rVN, qMax, w);
                    if (downAOk && downBOk) {
                        if (u0 < -1.0 && std::abs(u1) < 1.0) {
                            pg.tailSrU0Neg[wi].fill(rVN, qMax, -u0, w);
                            if (std::isfinite(zu0Val) && zu0Val < -2.0) pg.tailSrZu0Neg[wi].fill(rVN, qMax, -zu0Val, w);
                        }
                        if (u1 < -1.0 && std::abs(u0) < 1.0) {
                            pg.tailSrU1Neg[wi].fill(rVN, qMax, -u1, w);
                            if (std::isfinite(zu1Val) && zu1Val < -2.0) pg.tailSrZu1Neg[wi].fill(rVN, qMax, -zu1Val, w);
                        }
                    }
                    if (downOk5) {
                        if (dt0 < -1.0 && std::abs(dt1) < 1.0) pg.tailSrDt0Neg[wi].fill(rVN, qMax, -dt0, w);
                        if (dt1 < -1.0 && std::abs(dt0) < 1.0) pg.tailSrDt1Neg[wi].fill(rVN, qMax, -dt1, w);
                    }
                }
            }
        } else if (region == T5_REG_CR_GEOM_OUTER || region == T5_REG_CR_GEOM_HITHETA) {
            rs.nGeomAll += wiCnt;
            if (zoneAEra) rs.nGeomZoneAEra += wiCnt;
            const bool q0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
            const bool q1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
            const bool v0Ok = evt.channels[iVN0].valid && std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && q0Mip;
            const bool v1Ok = evt.channels[iVN1].valid && std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && q1Mip;
            if (downOk5 && v0Ok && v1Ok && raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) rs.nGeomPrompt2HitDt1p0 += wiCnt;
            if (downAOk && downBOk && v0Ok && v1Ok && raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                std::abs(u0) < 1.0 && std::abs(u1) < 1.0) rs.nGeomPrompt2HitU1p0 += wiCnt;
            if (!ctx.isGenie && v0Ok && v1Ok) {
                auto& pg = m_slotGrids[slot][per];
                if (!pg.initialized) pg.init(per);
                for (int wi = 0; wi < kNWCap; ++wi) {
                    const double wm = kWCaps[wi];
                    if (raw[iVN0].width >= wm || raw[iVN1].width >= wm) continue;
                    if (downAOk && downBOk && std::abs(u0) < 1.0 && std::abs(u1) < 1.0) pg.denGeomU[wi].fill(rVN, qMax, w);
                    if (downOk5 && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) pg.denGeomDt[wi].fill(rVN, qMax, w);
                    if (downAOk && downBOk) {
                        if (u0 > 1.0 && std::abs(u1) < 1.0) {
                            pg.tailGeomU0Pos[wi].fill(rVN, qMax, u0, w);
                            if (std::isfinite(zu0Val) && zu0Val > 2.0) pg.tailGeomZu0Pos[wi].fill(rVN, qMax, zu0Val, w);
                        }
                        if (u1 > 1.0 && std::abs(u0) < 1.0) {
                            pg.tailGeomU1Pos[wi].fill(rVN, qMax, u1, w);
                            if (std::isfinite(zu1Val) && zu1Val > 2.0) pg.tailGeomZu1Pos[wi].fill(rVN, qMax, zu1Val, w);
                        }
                    }
                    if (downOk5) {
                        if (dt0 > 1.0 && std::abs(dt1) < 1.0) pg.tailGeomDt0Pos[wi].fill(rVN, qMax, dt0, w);
                        if (dt1 > 1.0 && std::abs(dt0) < 1.0) pg.tailGeomDt1Pos[wi].fill(rVN, qMax, dt1, w);
                    }
                }
            }
        } else if (region == T5_REG_CR_EDGE_VN) {
            rs.nEdgeVnAll += wiCnt;
            if (zoneAEra) rs.nEdgeVnZoneAEra += wiCnt;
            else rs.nEdgeVnZoneBEra += wiCnt;
        }

        uint16_t fl = 0;
        if (ctx.effectiveHasRedQ) fl |= kT5FlagHasRedQ;
        if (ctx.passPhysTrig) fl |= kT5FlagPassPhysTrig;
        if (downOk) fl |= kT5FlagDownOk;
        if (downAOk) fl |= kT5FlagDownAValid;
        if (downBOk) fl |= kT5FlagDownBValid;
        if (downA.valid && downA.nUsed >= 2) fl |= kT5FlagDownAGE2;
        if (downB.valid && downB.nUsed >= 2) fl |= kT5FlagDownBGE2;
        if (evt.channels[iVN0].valid) fl |= kT5FlagVn0Valid;
        if (evt.channels[iVN1].valid) fl |= kT5FlagVn1Valid;
        if (zoneAEra) { fl |= kT5FlagZoneARed; fl |= kT5FlagZoneAEra; }
        if (zoneARaw) fl |= kT5FlagZoneARaw;
        if (!za0Era) fl |= kT5FlagVn0ActiveEra;
        if (!za1Era) fl |= kT5FlagVn1ActiveEra;
        if (passLeadTrkNom) fl |= kT5FlagPassLeadTrk;
        if (passNomGeom) fl |= kT5FlagPassNominalSR;

        const bool v2SatFlag = ((aux.v20Status >= 0) && ((static_cast<uint32_t>(aux.v20Status) & 4u) != 0u)) ||
                               ((aux.v21Status >= 0) && ((static_cast<uint32_t>(aux.v21Status) & 4u) != 0u));

        if (!ctx.isGenie) {
            const bool oneHitAny = (za0Era != za1Era);
            const bool pos2Tail =
                (evt.channels[iVN0].valid && evt.channels[iVN1].valid &&
                 ((dt0 > 1.6 && dt1 > 1.6) || (u0 > 1.6 && u1 > 1.6) ||
                  (pull0Val > 2.5 && pull1Val > 2.5) || (zu0Val > 2.5 && zu1Val > 2.5))) ||
                (back.valid && back.deltaChi2Back > 16.0);
            const bool extNegSr =
                (evt.channels[iVN0].valid && evt.channels[iVN1].valid &&
                 ((dt0 < -2.2 && dt1 < -2.2) || (u0 < -2.2 && u1 < -2.2) ||
                  (pull0Val < -3.0 && pull1Val < -3.0) || (zu0Val < -3.0 && zu1Val < -3.0)));
            const bool inGeomCR = (region == T5_REG_CR_GEOM_OUTER || region == T5_REG_CR_GEOM_HITHETA);
            const double pPrompt = ctx.isMC ? 0.01 : 0.0005;
            // On Vault replay of V4 prompt anchors (replayWeight = 100), conditionally sub-sample at
            // pCond = min(1.0, pPrompt * replayWeight) so net rate equals exact pPrompt = 0.0005 (1/2000)!
            const double pEff = (ctx.isReplay && ctx.replayWeight > 1.0f)
                ? std::min(1.0, pPrompt * static_cast<double>(ctx.replayWeight))
                : pPrompt;
            const bool isPromptSub = (!zoneAEra && inGeomCR && !pos2Tail && !oneHitAny) &&
                (deterministicUniform01(ctx.run, ctx.eventID, 0x5435cafe99887766ULL) < pEff);
            const bool keepFlukaSr = (m_sample == "fluka" && region == T5_REG_KIN_SR &&
                (pos2Tail || oneHitAny || (back.valid && back.deltaChi2Back > 4.0)));
            const bool keepBkg =
                keepFlukaSr ||
                (region == T5_REG_CR_EDGE_VN) ||
                (region == T5_REG_NONCOLL_B1 && passNomGeom && (!zoneAEra || oneHitAny || pos2Tail)) ||
                (region == T5_REG_KIN_SR && !ctx.isMC && (extNegSr || oneHitAny)) ||
                (inGeomCR && (pos2Tail || oneHitAny || isPromptSub)) ||
                ((region == T5_REG_NONCOLL_UNPAIRED || region == T5_REG_NONCOLL_EMPTY) && passNomGeom && (!za0Era || !za1Era) && (pos2Tail || oneHitAny));
            if (keepBkg) {
                T5BkgRecord rec;
                rec.run = ctx.run; rec.eventID = ctx.eventID;
                rec.region = region; rec.is_prompt_sub = isPromptSub ? 1 : 0; rec.flags = fl;
                rec.pz0_gev = static_cast<float>(tk.leadPz0GeV);
                rec.r_max = static_cast<float>(rMax); rec.r_ift = static_cast<float>(rIFT);
                rec.r_vn = static_cast<float>(rVN); rec.theta_mrad = static_cast<float>(theta);
                rec.q0_raw = static_cast<float>(raw[iVN0].rawCharge); rec.q1_raw = static_cast<float>(raw[iVN1].rawCharge);
                rec.q0_red = ctx.recQ0Red; rec.q1_red = ctx.recQ1Red;
                rec.dt0 = static_cast<float>(dt0); rec.dt1 = static_cast<float>(dt1);
                rec.sig_dt0 = static_cast<float>(ctx.sig0); rec.sig_dt1 = static_cast<float>(ctx.sig1);
                rec.w0 = static_cast<float>(raw[iVN0].width); rec.w1 = static_cast<float>(raw[iVN1].width);
                rec.chi2_ndof_down = static_cast<float>(c2nd);
                rec.t0_down = down.valid ? static_cast<float>(down.t0Ns) : kNaNF;
                rec.sig_t0_down = down.valid ? static_cast<float>(down.sigmaT0Ns) : kNaNF;
                rec.pull0 = static_cast<float>(pull0Val); rec.pull1 = static_cast<float>(pull1Val);
                rec.u0 = static_cast<float>(u0); rec.u1 = static_cast<float>(u1);
                rec.zu0 = static_cast<float>(zu0Val); rec.zu1 = static_cast<float>(zu1Val);
                rec.dchi2_back = back.valid ? static_cast<float>(back.deltaChi2Back) : kNaNF;
                rec.z_comb = back.valid ? static_cast<float>(back.zComb) : kNaNF;
                rec.n_down_used = diag.n_down_used; rec.n_down_stations = diag.n_down_stations;
                rec.t0_down_untrimmed = diag.t0_down_untrimmed; rec.chi2_down_untrimmed = diag.chi2_down_untrimmed;
                rec.n_down_trimmed = diag.n_down_trimmed; rec.trim_shift_ns = diag.trim_shift_ns;
                rec.max_station_spread = diag.max_station_spread;
                rec.split_valid = diag.split_valid;
                rec.split_station_dt = diag.split_station_dt; rec.split_station_pull = diag.split_station_pull;
                rec.passes_station_guard = diag.passes_station_guard;
                rec.vn0_status = aux.vn0Status; rec.vn1_status = aux.vn1Status;
                rec.vn0_sat = ctx.eval0.saturated ? 1 : 0; rec.vn1_sat = ctx.eval1.saturated ? 1 : 0;
                rec.v2_sat_flag = v2SatFlag ? 1 : 0; rec.unwrap_anomaly = diag.unwrap_anomaly;
                m_slotBkg[slot].push_back(rec);
            }
            return;
        }

        // GENIE MC event: unsmeared + circular-cone lookup + 62 F7 ML features
        const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
        const auto evtUnsm = m_calib->calibrateMCEvent(ctx.run, ctx.eventID, raw, false, true);
        const auto covCacheUnsm = TimingCalibrator::buildEventCovarianceCache(evtUnsm, ctx.covModel);
        const auto downUnsm = TimingCalibrator::fitDownstreamReferenceModeCached(
            evtUnsm, covCacheUnsm, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownWithPS23, 0u);
        const double dt0Unsm = (downUnsm.valid && evtUnsm.channels[iVN0].valid) ? (evtUnsm.channels[iVN0].tCalNs - downUnsm.t0Ns) : kNaN;
        const double dt1Unsm = (downUnsm.valid && evtUnsm.channels[iVN1].valid) ? (evtUnsm.channels[iVN1].tCalNs - downUnsm.t0Ns) : kNaN;

        double dt0Cone = dt0, dt1Cone = dt1, sig0Cone = ctx.sig0, sig1Cone = ctx.sig1;
        if (down.valid && evt.channels[iVN0].valid && raw[iVN0].validPos) {
            const auto reg0 = m_calib->calibrateCircularRegion(
                per, iVN0, evt.channels[iVN0].t2Ns, raw[iVN0].rawCharge, raw[iVN0].xMm, raw[iVN0].yMm, kConeRadiusMm);
            if (reg0.valid) {
                double tb0 = 0.0, tw0 = 0.0, sPt0 = evt.channels[iVN0].sigmaCalNs;
                m_calib->lookupPoint(per, iVN0, raw[iVN0].xMm, raw[iVN0].yMm, raw[iVN0].rawCharge, tb0, tw0, sPt0);
                dt0Cone = evt.channels[iVN0].tCalNs - (reg0.tBarEffNs - tb0) - down.t0Ns;
                sig0Cone = std::hypot(reg0.sigmaCalNs, down.sigmaT0Ns);
            }
        }
        if (down.valid && evt.channels[iVN1].valid && raw[iVN1].validPos) {
            const auto reg1 = m_calib->calibrateCircularRegion(
                per, iVN1, evt.channels[iVN1].t2Ns, raw[iVN1].rawCharge, raw[iVN1].xMm, raw[iVN1].yMm, kConeRadiusMm);
            if (reg1.valid) {
                double tb1 = 0.0, tw1 = 0.0, sPt1 = evt.channels[iVN1].sigmaCalNs;
                m_calib->lookupPoint(per, iVN1, raw[iVN1].xMm, raw[iVN1].yMm, raw[iVN1].rawCharge, tb1, tw1, sPt1);
                dt1Cone = evt.channels[iVN1].tCalNs - (reg1.tBarEffNs - tb1) - down.t0Ns;
                sig1Cone = std::hypot(reg1.sigmaCalNs, down.sigmaT0Ns);
            }
        }

        T5McRecord rec;
        rec.run = ctx.run; rec.eventID = ctx.eventID;
        rec.region = region; rec.genie_class = ctx.genie.genieClass;
        rec.in_lead_block = ctx.genie.inLeadBlock ? 1 : 0;
        rec.primary_valid = ctx.genie.primaryValid ? 1 : 0;
        rec.confirmed = ctx.genie.confirmed ? 1 : 0;
        rec.flags = fl;
        rec.truth_pdg = ctx.genie.pdg;
        rec.truth_bin30_m12 = ctx.genie.bin30M12; rec.truth_bin30_p12 = ctx.genie.bin30P12;
        rec.incoming_px_mev = static_cast<float>(ctx.genie.pxMeV);
        rec.incoming_py_mev = static_cast<float>(ctx.genie.pyMeV);
        rec.incoming_pz_mev = static_cast<float>(ctx.genie.pzMeV);
        rec.truth_E_gev = static_cast<float>(ctx.genie.truthEGeV);
        rec.truth_pz_mu_gev = static_cast<float>(ctx.genie.truthPzMuGeV);
        rec.truth_y_inel = static_cast<float>(ctx.genie.truthYInel);
        rec.truth_x_mm = static_cast<float>(ctx.genie.xMm);
        rec.truth_y_mm = static_cast<float>(ctx.genie.yMm);
        rec.truth_z_mm = static_cast<float>(ctx.genie.zMm);
        rec.truth_r_mm = static_cast<float>(ctx.genie.rMm);
        rec.crossing_angle_urad = static_cast<float>(ctx.genie.crossingAngleUrad);
        rec.pz0_gev = static_cast<float>(tk.leadPz0GeV); rec.p0_gev = static_cast<float>(tk.leadP0GeV);
        rec.lead_q = static_cast<float>(tk.leadCharge); rec.theta_mrad = static_cast<float>(theta);
        rec.r_max = static_cast<float>(rMax); rec.r_ift = static_cast<float>(rIFT);
        rec.r_vn = static_cast<float>(rVN); rec.chi2_ndf = static_cast<float>(tk.leadChi2NDF);
        rec.x_vn_mm = static_cast<float>(tk.x[0]); rec.y_vn_mm = static_cast<float>(tk.y[0]);
        rec.x_v1_mm = static_cast<float>(tk.x[1]); rec.y_v1_mm = static_cast<float>(tk.y[1]);
        rec.v20_q = aux.veto20Charge; rec.v21_q = aux.veto21Charge;
        rec.tim_q_match = (tk.y[3] > 20.0) ? aux.timingTopCharge
            : ((tk.y[3] < -20.0) ? aux.timingBottomCharge : (aux.timingTopCharge + aux.timingBottomCharge));
        rec.ps0_q = ctx.ps0Eff; rec.ps1_q = ctx.ps1Eff;
        rec.q0_raw = static_cast<float>(raw[iVN0].rawCharge); rec.q1_raw = static_cast<float>(raw[iVN1].rawCharge);
        rec.q0_red = ctx.recQ0Red; rec.q1_red = ctx.recQ1Red;
        rec.w0 = static_cast<float>(raw[iVN0].width); rec.w1 = static_cast<float>(raw[iVN1].width);
        rec.dt0 = static_cast<float>(dt0); rec.dt1 = static_cast<float>(dt1);
        rec.sig_dt0 = static_cast<float>(ctx.sig0); rec.sig_dt1 = static_cast<float>(ctx.sig1);
        rec.dt0_unsmeared = static_cast<float>(dt0Unsm); rec.dt1_unsmeared = static_cast<float>(dt1Unsm);
        rec.dt0_cone75 = static_cast<float>(dt0Cone); rec.dt1_cone75 = static_cast<float>(dt1Cone);
        rec.sig_dt0_cone75 = static_cast<float>(sig0Cone); rec.sig_dt1_cone75 = static_cast<float>(sig1Cone);
        rec.u0 = static_cast<float>(u0); rec.u1 = static_cast<float>(u1);
        rec.pull0 = static_cast<float>(pull0Val); rec.pull1 = static_cast<float>(pull1Val);
        rec.zu0 = static_cast<float>(zu0Val); rec.zu1 = static_cast<float>(zu1Val);
        rec.t0_down = down.valid ? static_cast<float>(down.t0Ns) : kNaNF;
        rec.sig_t0_down = down.valid ? static_cast<float>(down.sigmaT0Ns) : kNaNF;
        rec.chi2_ndof_down = static_cast<float>(c2nd);
        rec.dchi2_back = back.valid ? static_cast<float>(back.deltaChi2Back) : kNaNF;
        rec.z_comb = back.valid ? static_cast<float>(back.zComb) : kNaNF;
        rec.z_misalign = static_cast<float>(deterministicStdNormal(ctx.run, ctx.eventID, 0xd1cefa3411223344ULL));
        rec.n_down_used = diag.n_down_used; rec.n_down_stations = diag.n_down_stations;
        rec.t0_down_untrimmed = diag.t0_down_untrimmed; rec.chi2_down_untrimmed = diag.chi2_down_untrimmed;
        rec.n_down_trimmed = diag.n_down_trimmed; rec.trim_shift_ns = diag.trim_shift_ns;
        rec.max_station_spread = diag.max_station_spread;
        rec.split_valid = diag.split_valid;
        rec.split_station_dt = diag.split_station_dt; rec.split_station_pull = diag.split_station_pull;
        rec.passes_station_guard = diag.passes_station_guard;
        rec.vn0_status = aux.vn0Status; rec.vn1_status = aux.vn1Status;
        rec.vn0_sat = ctx.eval0.saturated ? 1 : 0; rec.vn1_sat = ctx.eval1.saturated ? 1 : 0;
        rec.v2_sat_flag = v2SatFlag ? 1 : 0; rec.unwrap_anomaly = diag.unwrap_anomaly;
        rec.x_ml = ctx.xMl;
        m_slotMc[slot].push_back(rec);
    }

    void onReplayRunLedger(const VaultV1RunLedgerRow& r) override {
        if (r.is_cosmic) return;
        auto& rs = m_mergedRuns[r.run];
        if (!rs.initialized) {
            rs.init(r.run, r.is_mc != 0, (r.effective_has_reduced_charge != 0) || (r.has_reduced_charge != 0));
        }
        rs.nTotal += r.n_total; rs.nGrlFail += r.n_grl_fail; rs.nBlinded += r.n_blinded_sr_zoneb;
        rs.nNoOffsets += r.n_no_offsets; rs.nColliding += r.n_colliding;
        rs.nBeam1 += r.n_beam1; rs.nUnpaired += r.n_unpaired; rs.nEmpty += r.n_empty;
        rs.nAccDenomBeam1 += r.n_acc_denom_beam1; rs.nAccDenomUnpaired += r.n_acc_denom_unpaired;
        rs.nAccDenomEmpty += r.n_acc_denom_empty;
        rs.nFidBox += r.n_fid_box; rs.nFidLead += r.n_fid_lead;
    }

    void onReplayB5AccGrids(const std::string& period, int wi,
                            const TH2D* beam1Vn0, const TH2D* beam1Vn1,
                            const TH2D* empUnpVn0, const TH2D* empUnpVn1) override {
        if (m_sample == "genie" || wi < 0 || wi >= kNWCap) return;
        auto& pg = m_mergedGrids[period];
        if (!pg.initialized) pg.init(period);
        pg.accBeam1Vn0[wi].addFromTH2D(beam1Vn0);
        pg.accBeam1Vn1[wi].addFromTH2D(beam1Vn1);
        pg.accEmpUnpVn0[wi].addFromTH2D(empUnpVn0);
        pg.accEmpUnpVn1[wi].addFromTH2D(empUnpVn1);
    }

    void onReplayTruthDenom(const TruthDenomRow& row) override {
        auto& dst = m_mergedTruth[row.run];
        dst.run = row.run;
        dst.mergeFrom(row);
    }

    void mergeSlots() override {
        for (size_t s = 0; s < m_slotRuns.size(); ++s) {
            for (const auto& [r, d] : m_slotRuns[s]) m_mergedRuns[r].mergeFrom(d);
            for (const auto& [p, g] : m_slotGrids[s]) m_mergedGrids[p].mergeFrom(g);
            for (const auto& [r, th] : m_slotTruth[s]) {
                m_mergedTruth[r].run = r;
                m_mergedTruth[r].mergeFrom(th);
            }
            m_mergedBkg.insert(m_mergedBkg.end(), m_slotBkg[s].begin(), m_slotBkg[s].end());
            m_mergedMc.insert(m_mergedMc.end(), m_slotMc[s].begin(), m_slotMc[s].end());
        }
        std::sort(m_mergedBkg.begin(), m_mergedBkg.end(), [](const T5BkgRecord& a, const T5BkgRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            return a.eventID < b.eventID;
        });
        std::sort(m_mergedMc.begin(), m_mergedMc.end(), [](const T5McRecord& a, const T5McRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            return a.eventID < b.eventID;
        });
    }

    void writeOutputs(const EngineConfig& cfg) override {
        std::string outPath = cfg.outT5;
        if (outPath.empty() && !cfg.outputDir.empty()) {
            outPath = (std::filesystem::path(cfg.outputDir) / "t5.root").string();
        }
        if (outPath.empty()) return;
        const auto parent = std::filesystem::path(outPath).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        auto outFile = ScannerIo::openOutputRootZstd3(outPath);

        TTree* st = new TTree("t5_run_summary", "Stage T5 per-run summary and blinding telemetry");
        T5RunStats row;
        std::string period;
        st->Branch("run", &row.run); st->Branch("period", &period);
        st->Branch("is_mc", &row.isMC); st->Branch("has_reduced_charge", &row.hasReducedCharge);
        st->Branch("n_total", &row.nTotal); st->Branch("n_grl_fail", &row.nGrlFail);
        st->Branch("n_blinded", &row.nBlinded); st->Branch("n_no_offsets", &row.nNoOffsets);
        st->Branch("n_colliding", &row.nColliding); st->Branch("n_beam1", &row.nBeam1);
        st->Branch("n_unpaired", &row.nUnpaired); st->Branch("n_empty", &row.nEmpty);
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
        for (const auto& [r, s] : m_mergedRuns) {
            row = s;
            period = s.isMC ? TimingCalibrator::mcFamilyForRun(r) : canonicalPeriodForDataRun(r);
            st->Fill();
        }
        st->Write();

        if (!m_isGenie) {
            TTree* bt = new TTree("t5_bkg_events", "Stage T5 unblinded Zone-B/tail events for WP & S3 optimization");
            T5BkgRecord rec;
            bt->Branch("run", &rec.run); bt->Branch("eventID", &rec.eventID);
            bt->Branch("region", &rec.region); bt->Branch("is_prompt_sub", &rec.is_prompt_sub);
            bt->Branch("flags", &rec.flags);
            bt->Branch("pz0_gev", &rec.pz0_gev); bt->Branch("r_max", &rec.r_max);
            bt->Branch("r_ift", &rec.r_ift); bt->Branch("r_vn", &rec.r_vn); bt->Branch("theta_mrad", &rec.theta_mrad);
            bt->Branch("q0_raw", &rec.q0_raw); bt->Branch("q1_raw", &rec.q1_raw);
            bt->Branch("q0_red", &rec.q0_red); bt->Branch("q1_red", &rec.q1_red);
            bt->Branch("dt0", &rec.dt0); bt->Branch("dt1", &rec.dt1);
            bt->Branch("sig_dt0", &rec.sig_dt0); bt->Branch("sig_dt1", &rec.sig_dt1);
            bt->Branch("w0", &rec.w0); bt->Branch("w1", &rec.w1);
            bt->Branch("chi2_ndof_down", &rec.chi2_ndof_down);
            bt->Branch("t0_down", &rec.t0_down); bt->Branch("sig_t0_down", &rec.sig_t0_down);
            bt->Branch("pull0", &rec.pull0); bt->Branch("pull1", &rec.pull1);
            bt->Branch("u0", &rec.u0); bt->Branch("u1", &rec.u1);
            bt->Branch("zu0", &rec.zu0); bt->Branch("zu1", &rec.zu1);
            bt->Branch("dchi2_back", &rec.dchi2_back); bt->Branch("z_comb", &rec.z_comb);
            bt->Branch("n_down_used", &rec.n_down_used); bt->Branch("n_down_stations", &rec.n_down_stations);
            bt->Branch("t0_down_untrimmed", &rec.t0_down_untrimmed); bt->Branch("chi2_down_untrimmed", &rec.chi2_down_untrimmed);
            bt->Branch("n_down_trimmed", &rec.n_down_trimmed); bt->Branch("trim_shift_ns", &rec.trim_shift_ns);
            bt->Branch("max_station_spread", &rec.max_station_spread);
            bt->Branch("split_valid", &rec.split_valid);
            bt->Branch("split_station_dt", &rec.split_station_dt); bt->Branch("split_station_pull", &rec.split_station_pull);
            bt->Branch("passes_station_guard", &rec.passes_station_guard);
            bt->Branch("vn0_status", &rec.vn0_status); bt->Branch("vn1_status", &rec.vn1_status);
            bt->Branch("vn0_sat", &rec.vn0_sat); bt->Branch("vn1_sat", &rec.vn1_sat);
            bt->Branch("v2_sat_flag", &rec.v2_sat_flag); bt->Branch("unwrap_anomaly", &rec.unwrap_anomaly);
            for (const auto& item : m_mergedBkg) { rec = item; bt->Fill(); }
            bt->Write();

            for (const auto& [per, g] : m_mergedGrids) {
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
            TTree* mt = new TTree("t5_mc_events", "Stage T5 GENIE relaxed-SR & CR-Geom events + 62 F7 ML features");
            T5McRecord rec;
            mt->Branch("run", &rec.run); mt->Branch("eventID", &rec.eventID);
            mt->Branch("region", &rec.region); mt->Branch("genie_class", &rec.genie_class);
            mt->Branch("in_lead_block", &rec.in_lead_block); mt->Branch("primary_valid", &rec.primary_valid);
            mt->Branch("confirmed", &rec.confirmed); mt->Branch("flags", &rec.flags);
            mt->Branch("truth_pdg", &rec.truth_pdg);
            mt->Branch("truth_bin30_m12", &rec.truth_bin30_m12); mt->Branch("truth_bin30_p12", &rec.truth_bin30_p12);
            mt->Branch("incoming_px_mev", &rec.incoming_px_mev);
            mt->Branch("incoming_py_mev", &rec.incoming_py_mev);
            mt->Branch("incoming_pz_mev", &rec.incoming_pz_mev);
            mt->Branch("truth_E_gev", &rec.truth_E_gev); mt->Branch("truth_pz_mu_gev", &rec.truth_pz_mu_gev);
            mt->Branch("truth_y_inel", &rec.truth_y_inel);
            mt->Branch("truth_x_mm", &rec.truth_x_mm); mt->Branch("truth_y_mm", &rec.truth_y_mm);
            mt->Branch("truth_z_mm", &rec.truth_z_mm); mt->Branch("truth_r_mm", &rec.truth_r_mm);
            mt->Branch("crossing_angle_urad", &rec.crossing_angle_urad);
            mt->Branch("pz0_gev", &rec.pz0_gev); mt->Branch("p0_gev", &rec.p0_gev);
            mt->Branch("lead_q", &rec.lead_q); mt->Branch("theta_mrad", &rec.theta_mrad);
            mt->Branch("r_max", &rec.r_max); mt->Branch("r_ift", &rec.r_ift);
            mt->Branch("r_vn", &rec.r_vn); mt->Branch("chi2_ndf", &rec.chi2_ndf);
            mt->Branch("x_vn_mm", &rec.x_vn_mm); mt->Branch("y_vn_mm", &rec.y_vn_mm);
            mt->Branch("x_v1_mm", &rec.x_v1_mm); mt->Branch("y_v1_mm", &rec.y_v1_mm);
            mt->Branch("v20_q", &rec.v20_q); mt->Branch("v21_q", &rec.v21_q);
            mt->Branch("tim_q_match", &rec.tim_q_match);
            mt->Branch("ps0_q", &rec.ps0_q); mt->Branch("ps1_q", &rec.ps1_q);
            mt->Branch("q0_raw", &rec.q0_raw); mt->Branch("q1_raw", &rec.q1_raw);
            mt->Branch("q0_red", &rec.q0_red); mt->Branch("q1_red", &rec.q1_red);
            mt->Branch("w0", &rec.w0); mt->Branch("w1", &rec.w1);
            mt->Branch("dt0", &rec.dt0); mt->Branch("dt1", &rec.dt1);
            mt->Branch("sig_dt0", &rec.sig_dt0); mt->Branch("sig_dt1", &rec.sig_dt1);
            mt->Branch("dt0_unsmeared", &rec.dt0_unsmeared); mt->Branch("dt1_unsmeared", &rec.dt1_unsmeared);
            mt->Branch("dt0_cone75", &rec.dt0_cone75); mt->Branch("dt1_cone75", &rec.dt1_cone75);
            mt->Branch("sig_dt0_cone75", &rec.sig_dt0_cone75); mt->Branch("sig_dt1_cone75", &rec.sig_dt1_cone75);
            mt->Branch("u0", &rec.u0); mt->Branch("u1", &rec.u1);
            mt->Branch("pull0", &rec.pull0); mt->Branch("pull1", &rec.pull1);
            mt->Branch("zu0", &rec.zu0); mt->Branch("zu1", &rec.zu1);
            mt->Branch("t0_down", &rec.t0_down); mt->Branch("sig_t0_down", &rec.sig_t0_down);
            mt->Branch("chi2_ndof_down", &rec.chi2_ndof_down);
            mt->Branch("dchi2_back", &rec.dchi2_back); mt->Branch("z_comb", &rec.z_comb);
            mt->Branch("z_misalign", &rec.z_misalign);
            mt->Branch("n_down_used", &rec.n_down_used); mt->Branch("n_down_stations", &rec.n_down_stations);
            mt->Branch("t0_down_untrimmed", &rec.t0_down_untrimmed); mt->Branch("chi2_down_untrimmed", &rec.chi2_down_untrimmed);
            mt->Branch("n_down_trimmed", &rec.n_down_trimmed); mt->Branch("trim_shift_ns", &rec.trim_shift_ns);
            mt->Branch("max_station_spread", &rec.max_station_spread);
            mt->Branch("split_valid", &rec.split_valid);
            mt->Branch("split_station_dt", &rec.split_station_dt); mt->Branch("split_station_pull", &rec.split_station_pull);
            mt->Branch("passes_station_guard", &rec.passes_station_guard);
            mt->Branch("vn0_status", &rec.vn0_status); mt->Branch("vn1_status", &rec.vn1_status);
            mt->Branch("vn0_sat", &rec.vn0_sat); mt->Branch("vn1_sat", &rec.vn1_sat);
            mt->Branch("v2_sat_flag", &rec.v2_sat_flag); mt->Branch("unwrap_anomaly", &rec.unwrap_anomaly);
            mt->Branch("x_ml", rec.x_ml.data(), "x_ml[62]/F");
            for (const auto& item : m_mergedMc) { rec = item; mt->Fill(); }
            mt->Write();

            TTree* tt = new TTree("t5_truth_denoms", "Stage T5 per-run fiducial 30-bin & 6D truth denominators");
            TruthDenomRow tr{};
            tt->Branch("run", &tr.run);
            tt->Branch("bin30_box_m12", tr.bin30BoxM12.data(), "bin30_box_m12[30]/D");
            tt->Branch("bin30_lead_m12", tr.bin30LeadM12.data(), "bin30_lead_m12[30]/D");
            tt->Branch("bin30_box_p12", tr.bin30BoxP12.data(), "bin30_box_p12[30]/D");
            tt->Branch("bin30_lead_p12", tr.bin30LeadP12.data(), "bin30_lead_p12[30]/D");
            tt->Branch("fid_E_nu", tr.fidEnu.data(), "fid_E_nu[24]/D");
            tt->Branch("fid_pz_mu", tr.fidPzMu.data(), "fid_pz_mu[24]/D");
            tt->Branch("fid_y_inel", tr.fidYInel.data(), "fid_y_inel[20]/D");
            tt->Branch("fid_z_vtx", tr.fidZVtx.data(), "fid_z_vtx[30]/D");
            tt->Branch("fid_r_vtx", tr.fidRVtx.data(), "fid_r_vtx[20]/D");
            tt->Branch("fid_q_mu", tr.fidQMu.data(), "fid_q_mu[2]/D");
            for (const auto& [r, th] : m_mergedTruth) { tr = th; tr.run = r; tt->Fill(); }
            tt->Write();
        }
        outFile->Close();
    }

    uint64_t totalBlinded() const override {
        uint64_t b = 0;
        for (const auto& [r, s] : m_mergedRuns) b += s.nBlinded;
        return b;
    }

    uint64_t totalRecordsWritten() const override {
        return m_isGenie ? m_mergedMc.size() : m_mergedBkg.size();
    }

private:
    std::string m_sample;
    bool m_isGenie{false};
    std::shared_ptr<const TimingCalibrator> m_calib;
    std::vector<std::unordered_map<int, T5RunStats>> m_slotRuns;
    std::vector<std::unordered_map<std::string, T5PeriodGrid>> m_slotGrids;
    std::vector<std::unordered_map<int, TruthDenomRow>> m_slotTruth;
    std::vector<std::vector<T5BkgRecord>> m_slotBkg;
    std::vector<std::vector<T5McRecord>> m_slotMc;
    std::map<int, T5RunStats> m_mergedRuns;
    std::map<std::string, T5PeriodGrid> m_mergedGrids;
    std::map<int, TruthDenomRow> m_mergedTruth;
    std::vector<T5BkgRecord> m_mergedBkg;
    std::vector<T5McRecord> m_mergedMc;
};

// ═════════════════════════════════════════════════════════════════════════════
// CONSUMER T6 — Exact 100% Schema-Compatible Run Stability, PS2/3 & VetoGm
// ═════════════════════════════════════════════════════════════════════════════

enum T6Region : uint8_t {
    T6_REG_KIN_SR = 1,
    T6_REG_CR_GEOM_OUTER = 2,
    T6_REG_CR_GEOM_HITHETA = 3,
    T6_REG_CR_EDGE_VN = 4,
    T6_REG_CR_HALO_VN = 8,
};

constexpr int kNPsStrata = 4;
constexpr std::array<const char*, kNPsStrata> kPsStrataNames = {{"all", "v2sat", "nomuon", "v2sat_nomuon"}};

struct T6RunPreStats {
    bool initialized{false};
    int run{0};
    uint64_t nTotal{0}, nGrlPass{0}, nColliding{0}, nPhysTrig{0}, nLongTrk{0};
    uint64_t nTrigBit8{0}, nTrigBit16{0}, nTrigBit32{0}, nTrigBit64{0};
    double caSum{0.0}, caSum2{0.0};
    uint64_t caCnt{0};
    std::unordered_map<int32_t, uint64_t> fillCounts;

    void mergeFrom(const T6RunPreStats& o) {
        if (!initialized && o.initialized) { initialized = true; run = o.run; }
        nTotal += o.nTotal; nGrlPass += o.nGrlPass; nColliding += o.nColliding;
        nPhysTrig += o.nPhysTrig; nLongTrk += o.nLongTrk;
        nTrigBit8 += o.nTrigBit8; nTrigBit16 += o.nTrigBit16;
        nTrigBit32 += o.nTrigBit32; nTrigBit64 += o.nTrigBit64;
        caSum += o.caSum; caSum2 += o.caSum2; caCnt += o.caCnt;
        for (const auto& [fl, cnt] : o.fillCounts) fillCounts[fl] += cnt;
    }
};

struct T6RunStats {
    bool initialized{false};
    int run{0};
    bool isMC{false}, hasReducedCharge{false}, hasPs23{false}, hasVetoGm{false};
    bool brokenPsP0013{false}, deadVetoNuHv{false};
    T6RunPreStats pre;
    uint64_t nBlinded{0}, nNoOffsets{0};
    uint64_t nClean1TrkNom{0}, nClean1TrkEff{0};
    uint64_t nCrPromptAllNom{0}, nCrPrompt2HitNom{0}, nCrPromptU1p0Nom{0};
    uint64_t nCrPromptAllEff{0}, nCrPrompt2HitEff{0};
    uint64_t nSrZoneARed30Nom{0}, nSrZoneARaw40Nom{0}, nSrZoneAEraNom{0};
    uint64_t nSrZoneARed30Eff{0}, nSrZoneAEraEff{0};
    uint64_t nCrGeomAllNom{0}, nCrGeomPromptNom{0}, nCrGeomZoneANom{0};
    uint64_t nCrGeomWpPrimaryWithNom{0}, nCrGeomWpPrimaryNoNom{0};
    uint64_t nCrGeomAllEff{0}, nCrGeomPromptEff{0}, nCrGeomWpPrimaryEff{0};
    uint64_t nCrEdgeVnAllNom{0}, nCrEdgeVnZoneANom{0}, nCrEdgeVnZoneBNom{0}, nCrEdgeVnWpPrimaryNom{0};
    uint64_t nCrEdgeVnAllEff{0};
    uint64_t dt0WithCnt{0}, dt1WithCnt{0}, dt0NoCnt{0}, dt1NoCnt{0};
    double dt0WithSum{0.0}, dt0WithSum2{0.0}, dt1WithSum{0.0}, dt1WithSum2{0.0};
    double dt0NoSum{0.0}, dt0NoSum2{0.0}, dt1NoSum{0.0}, dt1NoSum2{0.0};
    uint64_t downWithCnt{0}, downNoCnt{0}, downWithGe2{0}, downWithGe3{0}, downNoGe2{0}, downNoGe3{0};
    double sigT0WithSum{0.0}, sigT0WithSum2{0.0}, sigT0NoSum{0.0}, sigT0NoSum2{0.0};
    uint64_t shiftCnt{0};
    double shiftT0Sum{0.0}, shiftT0Sum2{0.0};
    uint64_t nV2Sat{0}, nV2SatDownWith{0}, nV2SatDownNo{0};
    uint64_t nNoMuon{0}, nNoMuonDownWith{0}, nNoMuonDownNo{0};
    uint64_t nDownBWithGe1{0}, nDownBWithGe2{0}, nDownBNoGe1{0}, nDownBNoGe2{0};
    uint64_t nGmDenom{0}, nGm0Q10{0}, nGm0Q20{0}, nGm1Q10{0}, nGm1Q20{0};
    double gm0QMax{-999.0}, gm1QMax{-999.0};

    void init(int r, bool mc, bool redQ, bool ps23, bool gm, bool bps, bool dvn) {
        if (initialized) return;
        initialized = true; run = r; isMC = mc; hasReducedCharge = redQ;
        hasPs23 = ps23; hasVetoGm = gm; brokenPsP0013 = bps; deadVetoNuHv = dvn;
        pre.initialized = true; pre.run = r;
    }

    void mergeFrom(const T6RunStats& o) {
        if (!initialized) init(o.run, o.isMC, o.hasReducedCharge, o.hasPs23, o.hasVetoGm, o.brokenPsP0013, o.deadVetoNuHv);
        hasReducedCharge = hasReducedCharge || o.hasReducedCharge;
        hasPs23 = hasPs23 || o.hasPs23; hasVetoGm = hasVetoGm || o.hasVetoGm;
        brokenPsP0013 = brokenPsP0013 || o.brokenPsP0013; deadVetoNuHv = deadVetoNuHv || o.deadVetoNuHv;
        pre.mergeFrom(o.pre);
        nBlinded += o.nBlinded; nNoOffsets += o.nNoOffsets;
        nClean1TrkNom += o.nClean1TrkNom; nClean1TrkEff += o.nClean1TrkEff;
        nCrPromptAllNom += o.nCrPromptAllNom; nCrPrompt2HitNom += o.nCrPrompt2HitNom; nCrPromptU1p0Nom += o.nCrPromptU1p0Nom;
        nCrPromptAllEff += o.nCrPromptAllEff; nCrPrompt2HitEff += o.nCrPrompt2HitEff;
        nSrZoneARed30Nom += o.nSrZoneARed30Nom; nSrZoneARaw40Nom += o.nSrZoneARaw40Nom; nSrZoneAEraNom += o.nSrZoneAEraNom;
        nSrZoneARed30Eff += o.nSrZoneARed30Eff; nSrZoneAEraEff += o.nSrZoneAEraEff;
        nCrGeomAllNom += o.nCrGeomAllNom; nCrGeomPromptNom += o.nCrGeomPromptNom; nCrGeomZoneANom += o.nCrGeomZoneANom;
        nCrGeomWpPrimaryWithNom += o.nCrGeomWpPrimaryWithNom; nCrGeomWpPrimaryNoNom += o.nCrGeomWpPrimaryNoNom;
        nCrGeomAllEff += o.nCrGeomAllEff; nCrGeomPromptEff += o.nCrGeomPromptEff; nCrGeomWpPrimaryEff += o.nCrGeomWpPrimaryEff;
        nCrEdgeVnAllNom += o.nCrEdgeVnAllNom; nCrEdgeVnZoneANom += o.nCrEdgeVnZoneANom;
        nCrEdgeVnZoneBNom += o.nCrEdgeVnZoneBNom; nCrEdgeVnWpPrimaryNom += o.nCrEdgeVnWpPrimaryNom;
        nCrEdgeVnAllEff += o.nCrEdgeVnAllEff;
        dt0WithCnt += o.dt0WithCnt; dt1WithCnt += o.dt1WithCnt; dt0NoCnt += o.dt0NoCnt; dt1NoCnt += o.dt1NoCnt;
        dt0WithSum += o.dt0WithSum; dt0WithSum2 += o.dt0WithSum2; dt1WithSum += o.dt1WithSum; dt1WithSum2 += o.dt1WithSum2;
        dt0NoSum += o.dt0NoSum; dt0NoSum2 += o.dt0NoSum2; dt1NoSum += o.dt1NoSum; dt1NoSum2 += o.dt1NoSum2;
        downWithCnt += o.downWithCnt; downNoCnt += o.downNoCnt;
        downWithGe2 += o.downWithGe2; downWithGe3 += o.downWithGe3;
        downNoGe2 += o.downNoGe2; downNoGe3 += o.downNoGe3;
        sigT0WithSum += o.sigT0WithSum; sigT0WithSum2 += o.sigT0WithSum2;
        sigT0NoSum += o.sigT0NoSum; sigT0NoSum2 += o.sigT0NoSum2;
        shiftCnt += o.shiftCnt; shiftT0Sum += o.shiftT0Sum; shiftT0Sum2 += o.shiftT0Sum2;
        nV2Sat += o.nV2Sat; nV2SatDownWith += o.nV2SatDownWith; nV2SatDownNo += o.nV2SatDownNo;
        nNoMuon += o.nNoMuon; nNoMuonDownWith += o.nNoMuonDownWith; nNoMuonDownNo += o.nNoMuonDownNo;
        nDownBWithGe1 += o.nDownBWithGe1; nDownBWithGe2 += o.nDownBWithGe2;
        nDownBNoGe1 += o.nDownBNoGe1; nDownBNoGe2 += o.nDownBNoGe2;
        nGmDenom += o.nGmDenom; nGm0Q10 += o.nGm0Q10; nGm0Q20 += o.nGm0Q20;
        nGm1Q10 += o.nGm1Q10; nGm1Q20 += o.nGm1Q20;
        gm0QMax = std::max(gm0QMax, o.gm0QMax); gm1QMax = std::max(gm1QMax, o.gm1QMax);
    }
};

struct T6Ps23Group {
    bool initialized{false};
    std::string groupName;
    std::array<FastHist1D, kNPsStrata> hSigt0No, hSigt0With, hNdownNo, hNdownWith, hShiftT0;
    std::array<FastHist1D, kNPsStrata> hTim01LooNo, hTim01LooWith;
    std::array<FastHist1D, kNPsStrata> hDt0PromptNo, hDt0PromptWith, hDt1PromptNo, hDt1PromptWith;
    std::array<FastHist1D, kNPsStrata> hDt0CrNo, hDt0CrWith, hDt1CrNo, hDt1CrWith;
    std::array<FastHist1D, kNPsStrata> hU1DownBNo, hU1DownBWith;

    void init(const std::string& g) {
        if (initialized) return;
        initialized = true; groupName = g;
        for (int s = 0; s < kNPsStrata; ++s) {
            hSigt0No[s].init(200, 0.0, 1.0); hSigt0With[s].init(200, 0.0, 1.0);
            hNdownNo[s].init(12, 0.0, 12.0); hNdownWith[s].init(12, 0.0, 12.0);
            hShiftT0[s].init(200, -2.0, 2.0);
            hTim01LooNo[s].init(320, -4.0, 4.0); hTim01LooWith[s].init(320, -4.0, 4.0);
            hDt0PromptNo[s].init(200, -2.5, 2.5); hDt0PromptWith[s].init(200, -2.5, 2.5);
            hDt1PromptNo[s].init(200, -2.5, 2.5); hDt1PromptWith[s].init(200, -2.5, 2.5);
            hDt0CrNo[s].init(320, -8.0, 8.0); hDt0CrWith[s].init(320, -8.0, 8.0);
            hDt1CrNo[s].init(320, -8.0, 8.0); hDt1CrWith[s].init(320, -8.0, 8.0);
            hU1DownBNo[s].init(320, -8.0, 8.0); hU1DownBWith[s].init(320, -8.0, 8.0);
        }
    }

    void mergeFrom(const T6Ps23Group& o) {
        if (!initialized) init(o.groupName);
        for (int s = 0; s < kNPsStrata; ++s) {
            hSigt0No[s].addFrom(o.hSigt0No[s]); hSigt0With[s].addFrom(o.hSigt0With[s]);
            hNdownNo[s].addFrom(o.hNdownNo[s]); hNdownWith[s].addFrom(o.hNdownWith[s]);
            hShiftT0[s].addFrom(o.hShiftT0[s]);
            hTim01LooNo[s].addFrom(o.hTim01LooNo[s]); hTim01LooWith[s].addFrom(o.hTim01LooWith[s]);
            hDt0PromptNo[s].addFrom(o.hDt0PromptNo[s]); hDt0PromptWith[s].addFrom(o.hDt0PromptWith[s]);
            hDt1PromptNo[s].addFrom(o.hDt1PromptNo[s]); hDt1PromptWith[s].addFrom(o.hDt1PromptWith[s]);
            hDt0CrNo[s].addFrom(o.hDt0CrNo[s]); hDt0CrWith[s].addFrom(o.hDt0CrWith[s]);
            hDt1CrNo[s].addFrom(o.hDt1CrNo[s]); hDt1CrWith[s].addFrom(o.hDt1CrWith[s]);
            hU1DownBNo[s].addFrom(o.hU1DownBNo[s]); hU1DownBWith[s].addFrom(o.hU1DownBWith[s]);
        }
    }
};

struct T6VetoGmMaps {
    bool initialized{false};
    std::string eraName;
    FastHist2D h2VnDenom, h2VnGm0Q20, h2VnGm1Q20, h2VnGmAnyQ20;
    FastHist2D h2V1Denom, h2V1Gm0Q20, h2V1Gm1Q20;
    FastHist1D h1Gm0RawQ, h1Gm1RawQ, h1Gm0DtVsDown, h1Gm1DtVsDown;
    FastHist1D h1Gm0LocMinusTim0, h1Gm1LocMinusTim0;
    FastHist1D h1RvnAllDenom, h1RvnGm0Q20, h1RvnGm1Q20, h1RvnGmAnyQ20;

    void init(const std::string& e) {
        if (initialized) return;
        initialized = true; eraName = e;
        h2VnDenom.init(104, -260.0, 260.0, 104, -260.0, 260.0);
        h2VnGm0Q20.init(104, -260.0, 260.0, 104, -260.0, 260.0);
        h2VnGm1Q20.init(104, -260.0, 260.0, 104, -260.0, 260.0);
        h2VnGmAnyQ20.init(104, -260.0, 260.0, 104, -260.0, 260.0);
        h2V1Denom.init(104, -260.0, 260.0, 104, -260.0, 260.0);
        h2V1Gm0Q20.init(104, -260.0, 260.0, 104, -260.0, 260.0);
        h2V1Gm1Q20.init(104, -260.0, 260.0, 104, -260.0, 260.0);
        h1Gm0RawQ.init(300, -5.0, 595.0); h1Gm1RawQ.init(300, -5.0, 595.0);
        h1Gm0DtVsDown.init(720, -120.0, 60.0); h1Gm1DtVsDown.init(720, -120.0, 60.0);
        h1Gm0LocMinusTim0.init(400, -100.0, 100.0); h1Gm1LocMinusTim0.init(400, -100.0, 100.0);
        h1RvnAllDenom.init(56, 0.0, 280.0); h1RvnGm0Q20.init(56, 0.0, 280.0);
        h1RvnGm1Q20.init(56, 0.0, 280.0); h1RvnGmAnyQ20.init(56, 0.0, 280.0);
    }

    void mergeFrom(const T6VetoGmMaps& o) {
        if (!initialized) init(o.eraName);
        h2VnDenom.addFrom(o.h2VnDenom); h2VnGm0Q20.addFrom(o.h2VnGm0Q20);
        h2VnGm1Q20.addFrom(o.h2VnGm1Q20); h2VnGmAnyQ20.addFrom(o.h2VnGmAnyQ20);
        h2V1Denom.addFrom(o.h2V1Denom); h2V1Gm0Q20.addFrom(o.h2V1Gm0Q20); h2V1Gm1Q20.addFrom(o.h2V1Gm1Q20);
        h1Gm0RawQ.addFrom(o.h1Gm0RawQ); h1Gm1RawQ.addFrom(o.h1Gm1RawQ);
        h1Gm0DtVsDown.addFrom(o.h1Gm0DtVsDown); h1Gm1DtVsDown.addFrom(o.h1Gm1DtVsDown);
        h1Gm0LocMinusTim0.addFrom(o.h1Gm0LocMinusTim0); h1Gm1LocMinusTim0.addFrom(o.h1Gm1LocMinusTim0);
        h1RvnAllDenom.addFrom(o.h1RvnAllDenom); h1RvnGm0Q20.addFrom(o.h1RvnGm0Q20);
        h1RvnGm1Q20.addFrom(o.h1RvnGm1Q20); h1RvnGmAnyQ20.addFrom(o.h1RvnGmAnyQ20);
    }
};

struct T6VetoGmRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t region{0}, is_prescaled_prompt{0}, zone_a_era{0}, pass_wp_primary{0};
    float sample_weight{1.0f};
    float pz0_gev{0.0f}, r_max{0.0f}, r_ift{0.0f}, r_vn{0.0f}, theta_mrad{0.0f};
    float x_vn{0.0f}, y_vn{0.0f}, x_v1{0.0f}, y_v1{0.0f};
    float q0_raw{0.0f}, q1_raw{0.0f}, q0_red{0.0f}, q1_red{0.0f}, dt0{0.0f}, dt1{0.0f}, w0{0.0f}, w1{0.0f};
    float gm0_q_raw{0.0f}, gm1_q_raw{0.0f}, gm0_q_chg{0.0f}, gm1_q_chg{0.0f};
    float gm0_width{0.0f}, gm1_width{0.0f}, gm0_dt_down{kNaNF}, gm1_dt_down{kNaNF};
    float gm0_loc_tim0{kNaNF}, gm1_loc_tim0{kNaNF};
    int32_t gm0_status{-1}, gm1_status{-1};
    int32_t n_down_used{0}, n_down_stations{0};
    float t0_down_untrimmed{kNaNF}, chi2_down_untrimmed{kNaNF};
    int32_t n_down_trimmed{0};
    float trim_shift_ns{kNaNF}, max_station_spread{kNaNF};
    uint8_t split_valid{0};
    float split_station_dt{kNaNF}, split_station_pull{kNaNF};
    uint8_t passes_station_guard{0};
    int32_t vn0_status{-1}, vn1_status{-1};
    uint8_t vn0_sat{0}, vn1_sat{0}, v2_sat_flag{0}, unwrap_anomaly{0};
};

class ConsumerT6 final : public IEventConsumer {
public:
    ConsumerT6(const EngineConfig& /*cfg*/,
               unsigned int nSlots,
               const std::shared_ptr<const TimingCalibrator>& calib)
        : m_calib(calib), m_slotRuns(nSlots), m_slotPs(nSlots), m_slotGmMaps(nSlots), m_slotGmRecs(nSlots) {}

    std::string name() const override { return "t6"; }

    void onStage1(unsigned int slot, const SharedEventContext& ctx) override {
        if (ctx.isCosmic) return;
        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) {
            rs.init(ctx.run, ctx.isMC, ctx.effectiveHasRedQ, ctx.schema.hasPreshower23,
                    ctx.schema.hasVetoGm, ctx.isBrokenPsP0013, ctx.isDeadVetoNuHv);
        }
        auto& ps = rs.pre;
        ++ps.nTotal;
        if (!ctx.isMC && !ctx.grlGood) return;
        ++ps.nGrlPass;
        if (ctx.isColl) {
            ++ps.nColliding;
            if (std::isfinite(ctx.crossingAngle) && std::abs(ctx.crossingAngle) > 1.0f && std::abs(ctx.crossingAngle) < 1000.0f) {
                ps.caSum += ctx.crossingAngle;
                ps.caSum2 += static_cast<double>(ctx.crossingAngle) * ctx.crossingAngle;
                ++ps.caCnt;
            }
            if (ctx.fillNumber > 0) ++ps.fillCounts[ctx.fillNumber];
        }
        if (ctx.isColl && ctx.passPhysTrig) {
            ++ps.nPhysTrig;
            if ((ctx.inputBits & 0x8) != 0) ++ps.nTrigBit8;
            if ((ctx.inputBits & 0x10) != 0) ++ps.nTrigBit16;
            if ((ctx.inputBits & 0x20) != 0) ++ps.nTrigBit32;
            if ((ctx.inputBits & 0x40) != 0) ++ps.nTrigBit64;
            if (ctx.longTracks > 0) ++ps.nLongTrk;
        }
    }

    void onBlinded(unsigned int slot, const SharedEventContext& ctx) override {
        if (ctx.isCosmic) return;
        if (!ctx.isMC && (!ctx.grlGood || !ctx.isColl || !ctx.passPhysTrig)) return;
        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) {
            rs.init(ctx.run, ctx.isMC, ctx.effectiveHasRedQ, ctx.schema.hasPreshower23,
                    ctx.schema.hasVetoGm, ctx.isBrokenPsP0013, ctx.isDeadVetoNuHv);
        }
        ++rs.nBlinded;
    }

    void onUnblindedEvent(unsigned int slot, SharedEventContext& ctx) override {
        if (!m_calib || ctx.isCosmic || ctx.longTracks <= 0) return;
        if (!ctx.isMC && (!ctx.grlGood || !ctx.isColl || !ctx.passPhysTrig)) return;
        if (ctx.isGenie && ctx.genie.vetoCaloNuPmt) return;

        auto& rs = m_slotRuns[slot][ctx.run];
        if (!rs.initialized) {
            rs.init(ctx.run, ctx.isMC, ctx.effectiveHasRedQ, ctx.schema.hasPreshower23,
                    ctx.schema.hasVetoGm, ctx.isBrokenPsP0013, ctx.isDeadVetoNuHv);
        }
        if (!ctx.hasRunOffsets) ++rs.nNoOffsets;

        const auto& tk = ctx.tk;
        const auto& raw = ctx.raw;
        const auto& aux = ctx.aux;
        const auto& gm = ctx.gm;
        const auto& evt = ctx.evt;

        const bool passCaloNuClean = ctx.isMC ||
            !(15821 <= ctx.run && ctx.run <= 16924) ||
            (!(aux.v20Status == 528 || aux.v21Status == 528) &&
             (((aux.vn0Status == 0 || aux.vn0Status == 1) && (aux.vn1Status == 0 || aux.vn1Status == 1)) ||
              (aux.vn0Status == 0 && aux.vn1Status == 16)));
        if (!passCaloNuClean) return;

        const bool hitsTimingNom = tk.validPos[3] && std::isfinite(tk.y[3]) && (
            (tk.y[3] > 20.0 && std::isfinite(aux.timingTopCharge) && aux.timingTopCharge > 20.0f) ||
            (tk.y[3] < -20.0 && std::isfinite(aux.timingBottomCharge) && aux.timingBottomCharge > 20.0f) ||
            (std::abs(tk.y[3]) <= 20.0 &&
             std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
             (aux.timingTopCharge + aux.timingBottomCharge) > 20.0f));
        if (!hitsTimingNom) return;

        if (!std::isfinite(aux.veto20Charge) || aux.veto20Charge <= 40.0f ||
            !std::isfinite(aux.veto21Charge) || aux.veto21Charge <= 40.0f) return;

        const bool passPsNom = std::isfinite(aux.preshower0Charge) && aux.preshower0Charge > 2.5f &&
                               std::isfinite(aux.preshower1Charge) && aux.preshower1Charge > 2.5f;
        const bool passPsEff = std::isfinite(ctx.ps0Eff) && ctx.ps0Eff > 2.5f &&
                               std::isfinite(ctx.ps1Eff) && ctx.ps1Eff > 2.5f;
        if (!passPsNom && !passPsEff) return;

        const bool passLeadTrk =
            tk.nTracks > 0 &&
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 100.0 &&
            tk.leadNLayers >= 7 &&
            std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
            std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;
        if (!passLeadTrk) return;

        const double rMax = tk.leadRMax;
        const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
        const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
        const double theta = tk.leadThetaMrad;
        if (!std::isfinite(rMax) || !std::isfinite(rIFT) || !std::isfinite(rVN) || !std::isfinite(theta)) return;

        uint8_t region = 0;
        if (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 && rVN < 120.0) region = T6_REG_KIN_SR;
        else if (rVN < 120.0 && theta < 25.0 && rMax < 135.0 && rIFT < 135.0 &&
                 ((rMax >= 95.0 && rMax < 135.0) || (rIFT >= 95.0 && rIFT < 135.0))) region = T6_REG_CR_GEOM_OUTER;
        else if (rVN < 120.0 && rMax < 135.0 && rIFT < 135.0 && theta >= 25.0 && theta < 55.0) region = T6_REG_CR_GEOM_HITHETA;
        else if (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 && rVN >= 120.0 && rVN < 180.0) region = T6_REG_CR_EDGE_VN;
        else if (ctx.schema.hasVetoGm && rMax < 135.0 && rIFT < 135.0 && theta < 55.0 && rVN >= 120.0 && rVN < 280.0) region = T6_REG_CR_HALO_VN;
        if (region == 0) return;

        const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
        const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
        const int iTim01 = static_cast<int>(TimingChannel::Timing01);
        const int iPS3 = static_cast<int>(TimingChannel::Preshower3);
        const int iMuon0 = static_cast<int>(TimingChannel::Muon0);
        const int iMuon1 = static_cast<int>(TimingChannel::Muon1);

        ctx.ensureDownNoPS23();
        const auto& downW = ctx.down;
        const auto& downN = ctx.downNoPS23;
        const auto& diagW = ctx.diagDown;
        const auto& diagN = ctx.diagDownNoPS23;
        const bool c0V = evt.channels[iVN0].valid;
        const bool c1V = evt.channels[iVN1].valid;
        const double dt0W = ctx.dt0, dt1W = ctx.dt1;
        const double dt0N = ctx.dt0NoPS23, dt1N = ctx.dt1NoPS23;

        // T6 superset orthogonal blinding check across BOTH withPS23 and noPS23
        if (!ctx.isMC && TimingBlinding::isBlindedSRZoneB(ctx.blindEv, true, downN.valid, c0V, dt0N, c1V, dt1N)) {
            ++rs.nBlinded;
            return;
        }

        const bool za0Era = ctx.eval0.zoneA;
        const bool za1Era = ctx.eval1.zoneA;
        const bool zoneAEra = za0Era && za1Era;
        const bool za0Raw = std::isfinite(raw[iVN0].rawCharge) && (raw[iVN0].rawCharge < 40.0);
        const bool za1Raw = std::isfinite(raw[iVN1].rawCharge) && (raw[iVN1].rawCharge < 40.0);
        const bool zoneARaw = za0Raw && za1Raw;

        if (region == T6_REG_KIN_SR && !ctx.isMC) {
            if (!zoneAEra && (!downW.valid || !downN.valid || !c0V || !c1V ||
                              !std::isfinite(dt0W) || !std::isfinite(dt1W) || !std::isfinite(dt0N) || !std::isfinite(dt1N) ||
                              dt0W > 1.5 || dt1W > 1.5 || dt0N > 1.5 || dt1N > 1.5)) {
                ++rs.nBlinded;
                return;
            }
        }

        auto evalDownOk = [](const TimingCalib::DownstreamRefResult& d, const DownstreamDiagnostics& dg) -> bool {
            const double c2nd = d.valid ? (d.chi2 / static_cast<double>(std::max(1, d.ndof))) : kNaN;
            return d.valid && d.nUsed >= 2 && (dg.passes_station_guard != 0) && (dg.unwrap_anomaly == 0) &&
                   std::isfinite(d.t0Ns) && std::abs(d.t0Ns) < 2.5 && (d.ndof <= 0 || c2nd < 10.0);
        };
        const bool downOkW = evalDownOk(downW, diagW);
        const bool downOkN = evalDownOk(downN, diagN);

        const double qMaxVn = (std::isfinite(raw[iVN0].rawCharge) && std::isfinite(raw[iVN1].rawCharge))
            ? std::max(raw[iVN0].rawCharge, raw[iVN1].rawCharge) : kNaN;
        auto waveOk10 = [&](int idx, double dtVal) -> bool {
            return evt.channels[idx].valid && std::isfinite(dtVal) &&
                   std::isfinite(raw[idx].width) && raw[idx].width > 1.5 && raw[idx].width < 10.0;
        };
        auto passWpPrimary = [&](bool downOkFlag, double dt0Val, double dt1Val) -> bool {
            if (zoneAEra) return true;
            if (!downOkFlag) return false;
            const bool actWaveOk = (za0Era || waveOk10(iVN0, dt0Val)) && (za1Era || waveOk10(iVN1, dt1Val));
            if (!actWaveOk) return false;
            const int nAct = (za0Era ? 0 : 1) + (za1Era ? 0 : 1);
            if (nAct == 2) return std::isfinite(qMaxVn) && (qMaxVn < 180.0) && (dt0Val > 3.5 && dt0Val < 18.0) && (dt1Val > 3.5 && dt1Val < 18.0);
            if (nAct == 1) { const double dtAct = (!za0Era) ? dt0Val : dt1Val; return (dtAct > 4.0 && dtAct < 18.0); }
            return false;
        };
        const bool wpPrimWith = passWpPrimary(downOkW, dt0W, dt1W);
        const bool wpPrimNo = passWpPrimary(downOkN, dt0N, dt1N);

        const bool isPromptMuonLike = passPsEff &&
            (region == T6_REG_KIN_SR || region == T6_REG_CR_GEOM_OUTER || region == T6_REG_CR_GEOM_HITHETA || region == T6_REG_CR_EDGE_VN) &&
            !zoneAEra;
        const bool v0Mip = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
        const bool v1Mip = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
        const bool needDownA = (region == T6_REG_KIN_SR && passPsNom && c0V && c1V && v0Mip && v1Mip);
        const bool needDownB = isPromptMuonLike || needDownA;

        TimingCalib::DownstreamRefResult downA{}, downBn{}, downBw{};
        const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
        const bool hasValidPs23 = evt.channels[static_cast<int>(TimingChannel::Preshower2)].valid ||
                                  evt.channels[static_cast<int>(TimingChannel::Preshower3)].valid;
        if (needDownA || needDownB) {
            ctx.ensureDownAB();
            downA = ctx.downA;
            downBn = ctx.downB;
            downBw = hasValidPs23
                ? TimingCalibrator::fitDownstreamReferenceModeCached(
                      evt, ctx.covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownBWithPS23, 0u)
                : downBn;
        }
        const bool downAOk = downA.valid && downA.nUsed >= 1 && (downA.ndof <= 0 || (downA.chi2 / std::max(1, downA.ndof)) < 5.0);
        const bool downBnOk = downBn.valid && downBn.nUsed >= 1 && (downBn.ndof <= 0 || (downBn.chi2 / std::max(1, downBn.ndof)) < 5.0);
        const bool downBwOk = downBw.valid && downBw.nUsed >= 1 && (downBw.ndof <= 0 || (downBw.chi2 / std::max(1, downBw.ndof)) < 5.0);
        const double u0 = (downA.valid && c0V) ? (evt.channels[iVN0].tCalNs - downA.t0Ns) : kNaN;
        const double u1No = (downBn.valid && c1V) ? (evt.channels[iVN1].tCalNs - downBn.t0Ns) : kNaN;
        const double u1With = (downBw.valid && c1V) ? (evt.channels[iVN1].tCalNs - downBw.t0Ns) : kNaN;

        const double wT6 = ctx.isReplay ? static_cast<double>(ctx.replayWeight) : 1.0;
        const uint64_t wiT6 = static_cast<uint64_t>(std::llround(std::max(1.0, wT6)));

        if (region == T6_REG_KIN_SR || region == T6_REG_CR_GEOM_OUTER || region == T6_REG_CR_GEOM_HITHETA) {
            if (passPsNom) rs.nClean1TrkNom += wiT6;
            if (passPsEff) rs.nClean1TrkEff += wiT6;
        }

        if (region == T6_REG_KIN_SR) {
            if (passPsNom) {
                if (zoneAEra) { rs.nSrZoneARed30Nom += wiT6; rs.nSrZoneAEraNom += wiT6; }
                if (zoneARaw) rs.nSrZoneARaw40Nom += wiT6;
                if (!zoneAEra && downOkW && ((c0V && std::abs(dt0W) <= 1.5) || (c1V && std::abs(dt1W) <= 1.5))) rs.nCrPromptAllNom += wiT6;
                if (downOkW && c0V && c1V && v0Mip && v1Mip &&
                    std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && raw[iVN0].width < 19.5 &&
                    std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && raw[iVN1].width < 19.5 &&
                    std::abs(dt0W) < 1.5 && std::abs(dt1W) < 1.5) rs.nCrPrompt2HitNom += wiT6;
                if (downAOk && downBwOk && c0V && c1V && v0Mip && v1Mip && std::abs(u0) < 1.0 && std::abs(u1With) < 1.0) rs.nCrPromptU1p0Nom += wiT6;
            }
            if (passPsEff) {
                if (zoneAEra) { rs.nSrZoneARed30Eff += wiT6; rs.nSrZoneAEraEff += wiT6; }
                if (!zoneAEra && downOkW && ((c0V && std::abs(dt0W) <= 1.5) || (c1V && std::abs(dt1W) <= 1.5))) rs.nCrPromptAllEff += wiT6;
                if (downOkW && c0V && c1V && v0Mip && v1Mip &&
                    std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5 && raw[iVN0].width < 19.5 &&
                    std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5 && raw[iVN1].width < 19.5 &&
                    std::abs(dt0W) < 1.5 && std::abs(dt1W) < 1.5) rs.nCrPrompt2HitEff += wiT6;
            }
        } else if (region == T6_REG_CR_GEOM_OUTER || region == T6_REG_CR_GEOM_HITHETA) {
            if (passPsNom) {
                rs.nCrGeomAllNom += wiT6;
                if (zoneAEra) rs.nCrGeomZoneANom += wiT6;
                if (downOkW && c0V && c1V && v0Mip && v1Mip && std::abs(dt0W) < 1.5 && std::abs(dt1W) < 1.5) rs.nCrGeomPromptNom += wiT6;
                if (!zoneAEra && wpPrimWith) rs.nCrGeomWpPrimaryWithNom += wiT6;
                if (!zoneAEra && wpPrimNo) rs.nCrGeomWpPrimaryNoNom += wiT6;
            }
            if (passPsEff) {
                rs.nCrGeomAllEff += wiT6;
                if (downOkW && c0V && c1V && v0Mip && v1Mip && std::abs(dt0W) < 1.5 && std::abs(dt1W) < 1.5) rs.nCrGeomPromptEff += wiT6;
                if (!zoneAEra && wpPrimWith) rs.nCrGeomWpPrimaryEff += wiT6;
            }
        } else if (region == T6_REG_CR_EDGE_VN) {
            if (passPsNom) {
                rs.nCrEdgeVnAllNom += wiT6;
                if (zoneAEra) rs.nCrEdgeVnZoneANom += wiT6;
                else rs.nCrEdgeVnZoneBNom += wiT6;
                if (!zoneAEra && wpPrimWith) rs.nCrEdgeVnWpPrimaryNom += wiT6;
            }
            if (passPsEff) rs.nCrEdgeVnAllEff += wiT6;
        }

        const bool isV2Sat = ((aux.v20Status >= 0) && ((static_cast<uint32_t>(aux.v20Status) & 4u) != 0u)) ||
                             ((aux.v21Status >= 0) && ((static_cast<uint32_t>(aux.v21Status) & 4u) != 0u));
        const bool isNoMuon = (!evt.channels[iMuon0].valid) && (!evt.channels[iMuon1].valid);

        if (isPromptMuonLike) {
            if (downOkW) {
                rs.downWithCnt += wiT6;
                if (downW.nUsed >= 2) rs.downWithGe2 += wiT6;
                if (downW.nUsed >= 3) rs.downWithGe3 += wiT6;
                if (std::isfinite(downW.sigmaT0Ns)) { rs.sigT0WithSum += wT6 * downW.sigmaT0Ns; rs.sigT0WithSum2 += wT6 * downW.sigmaT0Ns * downW.sigmaT0Ns; }
            }
            if (downOkN) {
                rs.downNoCnt += wiT6;
                if (downN.nUsed >= 2) rs.downNoGe2 += wiT6;
                if (downN.nUsed >= 3) rs.downNoGe3 += wiT6;
                if (std::isfinite(downN.sigmaT0Ns)) { rs.sigT0NoSum += wT6 * downN.sigmaT0Ns; rs.sigT0NoSum2 += wT6 * downN.sigmaT0Ns * downN.sigmaT0Ns; }
            }
            if (downOkW && downOkN && std::isfinite(downW.t0Ns) && std::isfinite(downN.t0Ns)) {
                const double sh = downW.t0Ns - downN.t0Ns;
                if (std::abs(sh) < 3.0) { rs.shiftCnt += wiT6; rs.shiftT0Sum += wT6 * sh; rs.shiftT0Sum2 += wT6 * sh * sh; }
            }
            if (isV2Sat) { rs.nV2Sat += wiT6; if (downOkW) rs.nV2SatDownWith += wiT6; if (downOkN) rs.nV2SatDownNo += wiT6; }
            if (isNoMuon) { rs.nNoMuon += wiT6; if (downOkW) rs.nNoMuonDownWith += wiT6; if (downOkN) rs.nNoMuonDownNo += wiT6; }
            if (downBw.valid && downBw.nUsed >= 1) rs.nDownBWithGe1 += wiT6;
            if (downBw.valid && downBw.nUsed >= 2) rs.nDownBWithGe2 += wiT6;
            if (downBn.valid && downBn.nUsed >= 1) rs.nDownBNoGe1 += wiT6;
            if (downBn.valid && downBn.nUsed >= 2) rs.nDownBNoGe2 += wiT6;

            if (downOkW && c0V && std::abs(dt0W) < 2.5) { rs.dt0WithCnt += wiT6; rs.dt0WithSum += wT6 * dt0W; rs.dt0WithSum2 += wT6 * dt0W * dt0W; }
            if (downOkW && c1V && std::abs(dt1W) < 2.5) { rs.dt1WithCnt += wiT6; rs.dt1WithSum += wT6 * dt1W; rs.dt1WithSum2 += wT6 * dt1W * dt1W; }
            if (downOkN && c0V && std::abs(dt0N) < 2.5) { rs.dt0NoCnt += wiT6; rs.dt0NoSum += wT6 * dt0N; rs.dt0NoSum2 += wT6 * dt0N * dt0N; }
            if (downOkN && c1V && std::abs(dt1N) < 2.5) { rs.dt1NoCnt += wiT6; rs.dt1NoSum += wT6 * dt1N; rs.dt1NoSum2 += wT6 * dt1N * dt1N; }

            std::string psGrp;
            if (!ctx.isMC) {
                if (ctx.run >= 18500 && ctx.run < 21500) {
                    if (ctx.schema.hasReducedCharge) psGrp = "y2025_p0014";
                    else if (ctx.isBrokenPsP0013) psGrp = "y2025_p0013_brokenPS";
                    else psGrp = "y2025_p0013_healthy";
                } else if (ctx.run >= 21500) {
                    double dB = 0.0, dT = 0.0;
                    psGrp = m_calib->getChannelRunOffsets(ctx.run, iPS3, dB, dT)
                        ? "y2026_p0015_earlyPS3" : "y2026_p0015_lateNoPS3";
                }
            } else {
                psGrp = ctx.isGenie ? "genie_mc24" : "fluka_mc24";
            }

            if (!psGrp.empty()) {
                auto& pg = m_slotPs[slot][psGrp];
                if (!pg.initialized) pg.init(psGrp);
                const bool tim01V = evt.channels[iTim01].valid;
                TimingCalib::DownstreamRefResult downLooNo{}, downLooWith{};
                if (tim01V) {
                    downLooNo = TimingCalibrator::fitDownstreamReferenceModeCached(
                        evt, ctx.covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownNoPS23, (1u << iTim01));
                    downLooWith = hasValidPs23
                        ? TimingCalibrator::fitDownstreamReferenceModeCached(
                              evt, ctx.covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownWithPS23, (1u << iTim01))
                        : downLooNo;
                }
                auto fillStratum = [&](int si) {
                    if (downN.valid) { pg.hSigt0No[si].fill(downN.sigmaT0Ns, wT6); pg.hNdownNo[si].fill(static_cast<double>(downN.nUsed) + 0.5, wT6); }
                    else pg.hNdownNo[si].fill(0.5, wT6);
                    if (downW.valid) { pg.hSigt0With[si].fill(downW.sigmaT0Ns, wT6); pg.hNdownWith[si].fill(static_cast<double>(downW.nUsed) + 0.5, wT6); }
                    else pg.hNdownWith[si].fill(0.5, wT6);
                    if (downW.valid && downN.valid) pg.hShiftT0[si].fill(downW.t0Ns - downN.t0Ns, wT6);
                    if (tim01V && downLooNo.valid && downLooNo.nUsed >= 2) pg.hTim01LooNo[si].fill(evt.channels[iTim01].tCalNs - downLooNo.t0Ns, wT6);
                    if (tim01V && downLooWith.valid && downLooWith.nUsed >= 2) pg.hTim01LooWith[si].fill(evt.channels[iTim01].tCalNs - downLooWith.t0Ns, wT6);
                    if (region == T6_REG_KIN_SR && c0V && c1V) {
                        if (downOkN) { pg.hDt0PromptNo[si].fill(dt0N, wT6); pg.hDt1PromptNo[si].fill(dt1N, wT6); }
                        if (downOkW) { pg.hDt0PromptWith[si].fill(dt0W, wT6); pg.hDt1PromptWith[si].fill(dt1W, wT6); }
                    } else if (region == T6_REG_CR_GEOM_OUTER || region == T6_REG_CR_GEOM_HITHETA || region == T6_REG_CR_EDGE_VN) {
                        if (c0V && downOkN) pg.hDt0CrNo[si].fill(dt0N, wT6);
                        if (c0V && downOkW) pg.hDt0CrWith[si].fill(dt0W, wT6);
                        if (c1V && downOkN) pg.hDt1CrNo[si].fill(dt1N, wT6);
                        if (c1V && downOkW) pg.hDt1CrWith[si].fill(dt1W, wT6);
                        if (c1V && downBnOk) pg.hU1DownBNo[si].fill(u1No, wT6);
                        if (c1V && downBwOk) pg.hU1DownBWith[si].fill(u1With, wT6);
                    }
                };
                fillStratum(0);
                if (isV2Sat) fillStratum(1);
                if (isNoMuon) fillStratum(2);
                if (isV2Sat && isNoMuon) fillStratum(3);
            }
        }

        if (!ctx.isMC && ctx.schema.hasVetoGm && !ctx.isDeadVetoNuHv && passPsEff) {
            const double wGm = ctx.isReplay ? static_cast<double>(ctx.replayWeight) : 1.0;
            const uint64_t wiGm = static_cast<uint64_t>(std::llround(std::max(1.0, wGm)));
            const bool g0ChgValid = TimingCalibrator::isGoodChargeWaveformStatus(gm.status0, true);
            const bool g1ChgValid = TimingCalibrator::isGoodChargeWaveformStatus(gm.status1, true);
            if (rVN >= 120.0 && rVN < 240.0) {
                rs.nGmDenom += wiGm;
                if (g0ChgValid && std::isfinite(gm.qRaw0)) {
                    rs.gm0QMax = std::max(rs.gm0QMax, static_cast<double>(gm.qRaw0));
                    if (gm.qRaw0 > 10.0f) rs.nGm0Q10 += wiGm;
                    if (gm.qRaw0 > 20.0f) rs.nGm0Q20 += wiGm;
                }
                if (g1ChgValid && std::isfinite(gm.qRaw1)) {
                    rs.gm1QMax = std::max(rs.gm1QMax, static_cast<double>(gm.qRaw1));
                    if (gm.qRaw1 > 10.0f) rs.nGm1Q10 += wiGm;
                    if (gm.qRaw1 > 20.0f) rs.nGm1Q20 += wiGm;
                }
            }
            const std::string gmEra = (ctx.run < 21500)
                ? (ctx.isVetoGmActiveRun ? "live_2025_p0014" : "inactive_2025_p0014")
                : "hv_off_2026_p0015";
            auto& gmm = m_slotGmMaps[slot][gmEra];
            if (!gmm.initialized) gmm.init(gmEra);

            const bool g0Hit = g0ChgValid && std::isfinite(gm.qRaw0) && gm.qRaw0 > 20.0f;
            const bool g1Hit = g1ChgValid && std::isfinite(gm.qRaw1) && gm.qRaw1 > 20.0f;
            const bool gAnyHit = g0Hit || g1Hit;
            if (g0ChgValid && std::isfinite(gm.qRaw0)) gmm.h1Gm0RawQ.fill(gm.qRaw0, wGm);
            if (g1ChgValid && std::isfinite(gm.qRaw1)) gmm.h1Gm1RawQ.fill(gm.qRaw1, wGm);
            if (rMax < 135.0 && rIFT < 135.0 && theta < 55.0) {
                gmm.h1RvnAllDenom.fill(rVN, wGm);
                if (g0Hit) gmm.h1RvnGm0Q20.fill(rVN, wGm);
                if (g1Hit) gmm.h1RvnGm1Q20.fill(rVN, wGm);
                if (gAnyHit) gmm.h1RvnGmAnyQ20.fill(rVN, wGm);
            }
            if (tk.validPos[0]) {
                gmm.h2VnDenom.fill(tk.x[0], tk.y[0], wGm);
                if (g0Hit) gmm.h2VnGm0Q20.fill(tk.x[0], tk.y[0], wGm);
                if (g1Hit) gmm.h2VnGm1Q20.fill(tk.x[0], tk.y[0], wGm);
                if (gAnyHit) gmm.h2VnGmAnyQ20.fill(tk.x[0], tk.y[0], wGm);
            }
            if (tk.validPos[1]) {
                gmm.h2V1Denom.fill(tk.x[1], tk.y[1], wGm);
                if (g0Hit) gmm.h2V1Gm0Q20.fill(tk.x[1], tk.y[1], wGm);
                if (g1Hit) gmm.h2V1Gm1Q20.fill(tk.x[1], tk.y[1], wGm);
            }

            float gm0DtDown = kNaNF, gm1DtDown = kNaNF, gm0LocTim0 = kNaNF, gm1LocTim0 = kNaNF;
            if (TimingCalibrator::isGoodTimingWaveformStatus(gm.status0) && raw[iTim01].present &&
                std::isfinite(gm.loc0) && std::isfinite(raw[iTim01].localTime)) {
                gm0LocTim0 = gm.loc0 - static_cast<float>(raw[iTim01].localTime);
            }
            if (TimingCalibrator::isGoodTimingWaveformStatus(gm.status1) && raw[iTim01].present &&
                std::isfinite(gm.loc1) && std::isfinite(raw[iTim01].localTime)) {
                gm1LocTim0 = gm.loc1 - static_cast<float>(raw[iTim01].localTime);
            }
            const int anc = evt.anchorChannel;
            if (downW.valid && anc >= 0 && evt.channels[anc].valid && std::isfinite(raw[anc].triggerTime)) {
                const double t1Anc = evt.channels[anc].t1Ns;
                const double tTrigRawAnc = raw[anc].triggerTime;
                auto computeGmDt = [&](int32_t st, float bc, float tr, float qr) -> float {
                    if (!TimingCalibrator::isGoodTimingWaveformStatus(st) || !std::isfinite(qr) || qr <= 10.0f) return kNaNF;
                    if (!std::isfinite(bc) || !std::isfinite(tr)) return kNaNF;
                    const double shift2 = ((st & 512) != 0) ? 16.0 : 0.0;
                    const double t1Gm = TimingCalibrator::wrapLhcClock(static_cast<double>(bc) + shift2);
                    const double dTrig = (static_cast<double>(tr) + shift2) - tTrigRawAnc;
                    const double dMod = TimingCalibrator::wrapLhcClock(t1Gm - t1Anc);
                    const long long nShift = std::llround((dTrig - dMod) / kLhcClockPeriodNs);
                    const double rUnw = std::abs(dTrig - (dMod + kLhcClockPeriodNs * static_cast<double>(nShift)));
                    if (rUnw > kQuarterClockPeriodNs) return kNaNF;
                    const double t2Gm = t1Anc + dMod + kLhcClockPeriodNs * static_cast<double>(nShift);
                    return static_cast<float>(t2Gm - downW.t0Ns);
                };
                gm0DtDown = computeGmDt(gm.status0, gm.bcid0, gm.trig0, gm.qRaw0);
                gm1DtDown = computeGmDt(gm.status1, gm.bcid1, gm.trig1, gm.qRaw1);
            }
            if (std::isfinite(gm0DtDown)) gmm.h1Gm0DtVsDown.fill(gm0DtDown, wGm);
            if (std::isfinite(gm1DtDown)) gmm.h1Gm1DtVsDown.fill(gm1DtDown, wGm);
            if (g0Hit && std::isfinite(gm0LocTim0)) gmm.h1Gm0LocMinusTim0.fill(gm0LocTim0, wGm);
            if (g1Hit && std::isfinite(gm1LocTim0)) gmm.h1Gm1LocMinusTim0.fill(gm1LocTim0, wGm);

            const bool isDelayedSideband = (!zoneAEra) && downOkW &&
                ((c0V && std::isfinite(dt0W) && dt0W > 1.5) || (c1V && std::isfinite(dt1W) && dt1W > 1.5));
            bool keepRec = false, isPrescaledPrompt = false;
            float sampleWt = 1.0f;
            if (zoneAEra) {
                if (region == T6_REG_KIN_SR || region == T6_REG_CR_GEOM_OUTER ||
                    region == T6_REG_CR_GEOM_HITHETA || region == T6_REG_CR_EDGE_VN) keepRec = true;
                else if (region == T6_REG_CR_HALO_VN) {
                    if (ctx.isReplay && ctx.replayWeight > 1.0f) {
                        keepRec = true; isPrescaledPrompt = true; sampleWt = ctx.replayWeight;
                    } else if (deterministicUniform01(ctx.run, ctx.eventID, 0x6162c0de00998877ULL) < 0.02) {
                        keepRec = true; isPrescaledPrompt = true; sampleWt = 50.0f;
                    }
                }
            } else if (region != T6_REG_KIN_SR && isDelayedSideband) {
                keepRec = true;
            } else if (ctx.isReplay && ctx.replayWeight > 1.0f) {
                keepRec = true; isPrescaledPrompt = true; sampleWt = ctx.replayWeight;
            } else if (region == T6_REG_CR_EDGE_VN || region == T6_REG_CR_HALO_VN) {
                if (deterministicUniform01(ctx.run, ctx.eventID, 0x6162c0de00112233ULL) < 0.01) {
                    keepRec = true; isPrescaledPrompt = true; sampleWt = 100.0f;
                }
            } else if (deterministicUniform01(ctx.run, ctx.eventID, 0x6162c0de44556677ULL) < 0.0025) {
                keepRec = true; isPrescaledPrompt = true; sampleWt = 400.0f;
            }

            if (keepRec) {
                T6VetoGmRecord rec;
                rec.run = ctx.run; rec.eventID = ctx.eventID;
                rec.region = region; rec.is_prescaled_prompt = isPrescaledPrompt ? 1 : 0;
                rec.zone_a_era = zoneAEra ? 1 : 0; rec.pass_wp_primary = wpPrimWith ? 1 : 0;
                rec.sample_weight = sampleWt;
                rec.pz0_gev = static_cast<float>(tk.leadPz0GeV);
                rec.r_max = static_cast<float>(rMax); rec.r_ift = static_cast<float>(rIFT);
                rec.r_vn = static_cast<float>(rVN); rec.theta_mrad = static_cast<float>(theta);
                rec.x_vn = static_cast<float>(tk.x[0]); rec.y_vn = static_cast<float>(tk.y[0]);
                rec.x_v1 = static_cast<float>(tk.x[1]); rec.y_v1 = static_cast<float>(tk.y[1]);
                rec.q0_raw = static_cast<float>(raw[iVN0].rawCharge); rec.q1_raw = static_cast<float>(raw[iVN1].rawCharge);
                rec.q0_red = ctx.eval0.effectiveRedQ; rec.q1_red = ctx.eval1.effectiveRedQ;
                rec.dt0 = static_cast<float>(dt0W); rec.dt1 = static_cast<float>(dt1W);
                rec.w0 = static_cast<float>(raw[iVN0].width); rec.w1 = static_cast<float>(raw[iVN1].width);
                rec.gm0_q_raw = gm.qRaw0; rec.gm1_q_raw = gm.qRaw1;
                rec.gm0_q_chg = gm.qChg0; rec.gm1_q_chg = gm.qChg1;
                rec.gm0_width = gm.w0; rec.gm1_width = gm.w1;
                rec.gm0_dt_down = gm0DtDown; rec.gm1_dt_down = gm1DtDown;
                rec.gm0_loc_tim0 = gm0LocTim0; rec.gm1_loc_tim0 = gm1LocTim0;
                rec.gm0_status = gm.status0; rec.gm1_status = gm.status1;
                rec.n_down_used = diagW.n_down_used; rec.n_down_stations = diagW.n_down_stations;
                rec.t0_down_untrimmed = diagW.t0_down_untrimmed; rec.chi2_down_untrimmed = diagW.chi2_down_untrimmed;
                rec.n_down_trimmed = diagW.n_down_trimmed; rec.trim_shift_ns = diagW.trim_shift_ns;
                rec.max_station_spread = diagW.max_station_spread;
                rec.split_valid = diagW.split_valid;
                rec.split_station_dt = diagW.split_station_dt; rec.split_station_pull = diagW.split_station_pull;
                rec.passes_station_guard = diagW.passes_station_guard;
                rec.vn0_status = aux.vn0Status; rec.vn1_status = aux.vn1Status;
                rec.vn0_sat = ctx.eval0.saturated ? 1 : 0; rec.vn1_sat = ctx.eval1.saturated ? 1 : 0;
                rec.v2_sat_flag = isV2Sat ? 1 : 0; rec.unwrap_anomaly = diagW.unwrap_anomaly;
                m_slotGmRecs[slot].push_back(rec);
            }
        }
    }

    void onReplayRunLedger(const VaultV1RunLedgerRow& r) override {
        if (r.is_cosmic) return;
        auto& rs = m_mergedRuns[r.run];
        if (!rs.initialized) {
            rs.init(r.run, r.is_mc != 0,
                    (r.effective_has_reduced_charge != 0) || (r.has_reduced_charge != 0),
                    r.has_ps23 != 0,
                    r.has_vetogm != 0, r.broken_ps_p0013 != 0, r.dead_vetonu_hv != 0);
        }
        rs.pre.nTotal += r.n_total;
        rs.pre.nGrlPass += (r.n_total >= r.n_grl_fail) ? (r.n_total - r.n_grl_fail) : 0;
        rs.pre.nColliding += r.n_colliding;
        rs.pre.nPhysTrig += r.n_colliding_phys_trig;
        rs.pre.nLongTrk += r.n_long_trk_coll_trig;
        rs.pre.nTrigBit8 += r.n_trig_bit8;
        rs.pre.nTrigBit16 += r.n_trig_bit16;
        rs.pre.nTrigBit32 += r.n_trig_bit32;
        rs.pre.nTrigBit64 += r.n_trig_bit64;
        rs.pre.caSum += r.ca_sum;
        rs.pre.caSum2 += r.ca_sum2;
        rs.pre.caCnt += r.ca_cnt;
        rs.nBlinded += r.n_blinded_sr_zoneb;
        rs.nNoOffsets += r.n_no_offsets;
        if (!r.fill_hist.empty()) {
            std::stringstream ss(r.fill_hist);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                const auto colon = tok.find(':');
                if (colon != std::string::npos) {
                    try {
                        rs.pre.fillCounts[std::stoi(tok.substr(0, colon))] += std::stoull(tok.substr(colon + 1));
                    } catch (...) {}
                }
            }
        }
    }

    void mergeSlots() override {
        for (size_t s = 0; s < m_slotRuns.size(); ++s) {
            for (const auto& [r, d] : m_slotRuns[s]) m_mergedRuns[r].mergeFrom(d);
            for (const auto& [gn, g] : m_slotPs[s]) m_mergedPs[gn].mergeFrom(g);
            for (const auto& [en, m] : m_slotGmMaps[s]) m_mergedGmMaps[en].mergeFrom(m);
            m_mergedGmRecs.insert(m_mergedGmRecs.end(), m_slotGmRecs[s].begin(), m_slotGmRecs[s].end());
        }
        std::sort(m_mergedGmRecs.begin(), m_mergedGmRecs.end(), [](const T6VetoGmRecord& a, const T6VetoGmRecord& b) {
            if (a.run != b.run) return a.run < b.run;
            return a.eventID < b.eventID;
        });
    }

    void writeOutputs(const EngineConfig& cfg) override {
        std::string outPath = cfg.outT6;
        if (outPath.empty() && !cfg.outputDir.empty()) {
            outPath = (std::filesystem::path(cfg.outputDir) / "t6.root").string();
        }
        if (outPath.empty()) return;
        const auto parent = std::filesystem::path(outPath).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        auto outFile = ScannerIo::openOutputRootZstd3(outPath);

        TTree* st = new TTree("t6_run_summary", "Stage T6 per-run yield, timing resolution, PS2/3 & VetoGm telemetry");
        T6RunStats row;
        std::string period, fillHist;
        int32_t fillMode = -1;
        uint64_t fillModeCnt = 0;
        st->Branch("run", &row.run); st->Branch("period", &period);
        st->Branch("is_mc", &row.isMC); st->Branch("has_reduced_charge", &row.hasReducedCharge);
        st->Branch("has_ps23", &row.hasPs23); st->Branch("has_vetogm", &row.hasVetoGm);
        st->Branch("broken_ps_p0013", &row.brokenPsP0013); st->Branch("dead_vetonu_hv", &row.deadVetoNuHv);
        st->Branch("fill_mode", &fillMode); st->Branch("fill_mode_cnt", &fillModeCnt); st->Branch("fill_hist", &fillHist);
        st->Branch("ca_sum", &row.pre.caSum); st->Branch("ca_sum2", &row.pre.caSum2); st->Branch("ca_cnt", &row.pre.caCnt);
        st->Branch("n_total", &row.pre.nTotal); st->Branch("n_grl_pass", &row.pre.nGrlPass);
        st->Branch("n_colliding", &row.pre.nColliding); st->Branch("n_phys_trig", &row.pre.nPhysTrig);
        st->Branch("n_long_trk", &row.pre.nLongTrk);
        st->Branch("n_trig_bit8", &row.pre.nTrigBit8); st->Branch("n_trig_bit16", &row.pre.nTrigBit16);
        st->Branch("n_trig_bit32", &row.pre.nTrigBit32); st->Branch("n_trig_bit64", &row.pre.nTrigBit64);
        st->Branch("n_blinded", &row.nBlinded); st->Branch("n_no_offsets", &row.nNoOffsets);
        st->Branch("n_clean_1trk_nom", &row.nClean1TrkNom); st->Branch("n_clean_1trk_eff", &row.nClean1TrkEff);
        st->Branch("n_cr_prompt_all_nom", &row.nCrPromptAllNom); st->Branch("n_cr_prompt_2hit_nom", &row.nCrPrompt2HitNom);
        st->Branch("n_cr_prompt_u1p0_nom", &row.nCrPromptU1p0Nom);
        st->Branch("n_cr_prompt_all_eff", &row.nCrPromptAllEff); st->Branch("n_cr_prompt_2hit_eff", &row.nCrPrompt2HitEff);
        st->Branch("n_sr_zonea_red30_nom", &row.nSrZoneARed30Nom); st->Branch("n_sr_zonea_raw40_nom", &row.nSrZoneARaw40Nom);
        st->Branch("n_sr_zonea_era_nom", &row.nSrZoneAEraNom);
        st->Branch("n_sr_zonea_red30_eff", &row.nSrZoneARed30Eff); st->Branch("n_sr_zonea_era_eff", &row.nSrZoneAEraEff);
        st->Branch("n_cr_geom_all_nom", &row.nCrGeomAllNom); st->Branch("n_cr_geom_prompt_nom", &row.nCrGeomPromptNom);
        st->Branch("n_cr_geom_zonea_nom", &row.nCrGeomZoneANom);
        st->Branch("n_cr_geom_wp_primary_with_nom", &row.nCrGeomWpPrimaryWithNom);
        st->Branch("n_cr_geom_wp_primary_no_nom", &row.nCrGeomWpPrimaryNoNom);
        st->Branch("n_cr_geom_all_eff", &row.nCrGeomAllEff); st->Branch("n_cr_geom_prompt_eff", &row.nCrGeomPromptEff);
        st->Branch("n_cr_geom_wp_primary_eff", &row.nCrGeomWpPrimaryEff);
        st->Branch("n_cr_edge_vn_all_nom", &row.nCrEdgeVnAllNom); st->Branch("n_cr_edge_vn_zonea_nom", &row.nCrEdgeVnZoneANom);
        st->Branch("n_cr_edge_vn_zoneb_nom", &row.nCrEdgeVnZoneBNom); st->Branch("n_cr_edge_vn_wp_primary_nom", &row.nCrEdgeVnWpPrimaryNom);
        st->Branch("n_cr_edge_vn_all_eff", &row.nCrEdgeVnAllEff);
        st->Branch("dt0_with_cnt", &row.dt0WithCnt); st->Branch("dt1_with_cnt", &row.dt1WithCnt);
        st->Branch("dt0_no_cnt", &row.dt0NoCnt); st->Branch("dt1_no_cnt", &row.dt1NoCnt);
        st->Branch("dt0_with_sum", &row.dt0WithSum); st->Branch("dt0_with_sum2", &row.dt0WithSum2);
        st->Branch("dt1_with_sum", &row.dt1WithSum); st->Branch("dt1_with_sum2", &row.dt1WithSum2);
        st->Branch("dt0_no_sum", &row.dt0NoSum); st->Branch("dt0_no_sum2", &row.dt0NoSum2);
        st->Branch("dt1_no_sum", &row.dt1NoSum); st->Branch("dt1_no_sum2", &row.dt1NoSum2);
        st->Branch("down_with_cnt", &row.downWithCnt); st->Branch("down_no_cnt", &row.downNoCnt);
        st->Branch("down_with_ge2", &row.downWithGe2); st->Branch("down_with_ge3", &row.downWithGe3);
        st->Branch("down_no_ge2", &row.downNoGe2); st->Branch("down_no_ge3", &row.downNoGe3);
        st->Branch("sigt0_with_sum", &row.sigT0WithSum); st->Branch("sigt0_with_sum2", &row.sigT0WithSum2);
        st->Branch("sigt0_no_sum", &row.sigT0NoSum); st->Branch("sigt0_no_sum2", &row.sigT0NoSum2);
        st->Branch("shift_cnt", &row.shiftCnt); st->Branch("shift_t0_sum", &row.shiftT0Sum); st->Branch("shift_t0_sum2", &row.shiftT0Sum2);
        st->Branch("n_v2_sat", &row.nV2Sat); st->Branch("n_v2_sat_down_with", &row.nV2SatDownWith); st->Branch("n_v2_sat_down_no", &row.nV2SatDownNo);
        st->Branch("n_no_muon", &row.nNoMuon); st->Branch("n_no_muon_down_with", &row.nNoMuonDownWith); st->Branch("n_no_muon_down_no", &row.nNoMuonDownNo);
        st->Branch("n_downb_with_ge1", &row.nDownBWithGe1); st->Branch("n_downb_with_ge2", &row.nDownBWithGe2);
        st->Branch("n_downb_no_ge1", &row.nDownBNoGe1); st->Branch("n_downb_no_ge2", &row.nDownBNoGe2);
        st->Branch("n_gm_denom", &row.nGmDenom); st->Branch("n_gm0_q10", &row.nGm0Q10); st->Branch("n_gm0_q20", &row.nGm0Q20);
        st->Branch("n_gm1_q10", &row.nGm1Q10); st->Branch("n_gm1_q20", &row.nGm1Q20);
        st->Branch("gm0_qmax", &row.gm0QMax); st->Branch("gm1_qmax", &row.gm1QMax);
        for (const auto& [r, s] : m_mergedRuns) {
            row = s;
            period = s.isMC ? TimingCalibrator::mcFamilyForRun(r) : canonicalPeriodForDataRun(r);
            fillMode = -1; fillModeCnt = 0;
            std::vector<std::pair<int32_t, uint64_t>> fvec(s.pre.fillCounts.begin(), s.pre.fillCounts.end());
            std::sort(fvec.begin(), fvec.end());
            std::ostringstream fss;
            for (size_t i = 0; i < fvec.size(); ++i) {
                if (i > 0) fss << ',';
                fss << fvec[i].first << ':' << fvec[i].second;
                if (fvec[i].second > fillModeCnt) { fillMode = fvec[i].first; fillModeCnt = fvec[i].second; }
            }
            fillHist = fss.str();
            st->Fill();
        }
        st->Write();

        TDirectory* psRoot = outFile->mkdir("preshower23_study");
        for (const auto& [gname, grp] : m_mergedPs) {
            TDirectory* gdir = psRoot->mkdir(gname.c_str());
            gdir->cd();
            for (int s = 0; s < kNPsStrata; ++s) {
                const std::string sn(kPsStrataNames[s]);
                grp.hSigt0No[s].toTH1D("h_sigt0_no_" + sn, "sigma(t0_down) noPS23;ns").Write();
                grp.hSigt0With[s].toTH1D("h_sigt0_with_" + sn, "sigma(t0_down) withPS23;ns").Write();
                grp.hNdownNo[s].toTH1D("h_ndown_no_" + sn, "n_down_used noPS23;N").Write();
                grp.hNdownWith[s].toTH1D("h_ndown_with_" + sn, "n_down_used withPS23;N").Write();
                grp.hShiftT0[s].toTH1D("h_shift_t0_" + sn, "t0_with - t0_no;ns").Write();
                grp.hTim01LooNo[s].toTH1D("h_tim01_loo_no_" + sn, "Timing01 LOO noPS23;ns").Write();
                grp.hTim01LooWith[s].toTH1D("h_tim01_loo_with_" + sn, "Timing01 LOO withPS23;ns").Write();
                grp.hDt0PromptNo[s].toTH1D("h_dt0_prompt_no_" + sn, "dt0 prompt noPS23;ns").Write();
                grp.hDt0PromptWith[s].toTH1D("h_dt0_prompt_with_" + sn, "dt0 prompt withPS23;ns").Write();
                grp.hDt1PromptNo[s].toTH1D("h_dt1_prompt_no_" + sn, "dt1 prompt noPS23;ns").Write();
                grp.hDt1PromptWith[s].toTH1D("h_dt1_prompt_with_" + sn, "dt1 prompt withPS23;ns").Write();
                grp.hDt0CrNo[s].toTH1D("h_dt0_cr_no_" + sn, "dt0 CR noPS23;ns").Write();
                grp.hDt0CrWith[s].toTH1D("h_dt0_cr_with_" + sn, "dt0 CR withPS23;ns").Write();
                grp.hDt1CrNo[s].toTH1D("h_dt1_cr_no_" + sn, "dt1 CR noPS23;ns").Write();
                grp.hDt1CrWith[s].toTH1D("h_dt1_cr_with_" + sn, "dt1 CR withPS23;ns").Write();
                grp.hU1DownBNo[s].toTH1D("h_u1_downb_no_" + sn, "u1(DownB) noPS23;ns").Write();
                grp.hU1DownBWith[s].toTH1D("h_u1_downb_with_" + sn, "u1(DownB) withPS23;ns").Write();
            }
            outFile->cd();
        }

        TDirectory* gmRoot = outFile->mkdir("vetogm_study");
        for (const auto& [ename, gm] : m_mergedGmMaps) {
            TDirectory* edir = gmRoot->mkdir(ename.c_str());
            edir->cd();
            gm.h2VnDenom.toTH2D("h2_vn_denom", "Denom (xVN,yVN);x [mm];y [mm]")->Write();
            gm.h2VnGm0Q20.toTH2D("h2_vn_gm0_q20", "VetoGm0 rawQ>20;x [mm];y [mm]")->Write();
            gm.h2VnGm1Q20.toTH2D("h2_vn_gm1_q20", "VetoGm1 rawQ>20;x [mm];y [mm]")->Write();
            gm.h2VnGmAnyQ20.toTH2D("h2_vn_gmany_q20", "VetoGm0|1 rawQ>20;x [mm];y [mm]")->Write();
            gm.h2V1Denom.toTH2D("h2_v1_denom", "Denom (xV1,yV1);x [mm];y [mm]")->Write();
            gm.h2V1Gm0Q20.toTH2D("h2_v1_gm0_q20", "VetoGm0 rawQ>20 at V1;x [mm];y [mm]")->Write();
            gm.h2V1Gm1Q20.toTH2D("h2_v1_gm1_q20", "VetoGm1 rawQ>20 at V1;x [mm];y [mm]")->Write();
            gm.h1Gm0RawQ.toTH1D("h1_gm0_raw_q", "VetoGm0 raw charge;pC").Write();
            gm.h1Gm1RawQ.toTH1D("h1_gm1_raw_q", "VetoGm1 raw charge;pC").Write();
            gm.h1Gm0DtVsDown.toTH1D("h1_gm0_dt_down", "VetoGm0 t2 - t0_down;ns").Write();
            gm.h1Gm1DtVsDown.toTH1D("h1_gm1_dt_down", "VetoGm1 t2 - t0_down;ns").Write();
            gm.h1Gm0LocMinusTim0.toTH1D("h1_gm0_loc_tim0", "VetoGm0 loc - Timing0 loc;ns").Write();
            gm.h1Gm1LocMinusTim0.toTH1D("h1_gm1_loc_tim0", "VetoGm1 loc - Timing0 loc;ns").Write();
            gm.h1RvnAllDenom.toTH1D("h1_rvn_denom", "rVN denom;mm").Write();
            gm.h1RvnGm0Q20.toTH1D("h1_rvn_gm0_q20", "rVN VetoGm0 rawQ>20;mm").Write();
            gm.h1RvnGm1Q20.toTH1D("h1_rvn_gm1_q20", "rVN VetoGm1 rawQ>20;mm").Write();
            gm.h1RvnGmAnyQ20.toTH1D("h1_rvn_gmany_q20", "rVN VetoGm0|1 rawQ>20;mm").Write();
            outFile->cd();
        }

        if (!m_mergedGmRecs.empty()) {
            TTree* gt = new TTree("t6_vetogm_events", "Stage T6 unblinded SR-ZoneA / CR / EdgeVN VetoGm audit records");
            T6VetoGmRecord r{};
            gt->Branch("run", &r.run); gt->Branch("eventID", &r.eventID);
            gt->Branch("region", &r.region); gt->Branch("is_prescaled_prompt", &r.is_prescaled_prompt);
            gt->Branch("zone_a_era", &r.zone_a_era); gt->Branch("pass_wp_primary", &r.pass_wp_primary);
            gt->Branch("sample_weight", &r.sample_weight);
            gt->Branch("pz0_gev", &r.pz0_gev); gt->Branch("r_max", &r.r_max);
            gt->Branch("r_ift", &r.r_ift); gt->Branch("r_vn", &r.r_vn); gt->Branch("theta_mrad", &r.theta_mrad);
            gt->Branch("x_vn", &r.x_vn); gt->Branch("y_vn", &r.y_vn);
            gt->Branch("x_v1", &r.x_v1); gt->Branch("y_v1", &r.y_v1);
            gt->Branch("q0_raw", &r.q0_raw); gt->Branch("q1_raw", &r.q1_raw);
            gt->Branch("q0_red", &r.q0_red); gt->Branch("q1_red", &r.q1_red);
            gt->Branch("dt0", &r.dt0); gt->Branch("dt1", &r.dt1);
            gt->Branch("w0", &r.w0); gt->Branch("w1", &r.w1);
            gt->Branch("gm0_q_raw", &r.gm0_q_raw); gt->Branch("gm1_q_raw", &r.gm1_q_raw);
            gt->Branch("gm0_q_chg", &r.gm0_q_chg); gt->Branch("gm1_q_chg", &r.gm1_q_chg);
            gt->Branch("gm0_width", &r.gm0_width); gt->Branch("gm1_width", &r.gm1_width);
            gt->Branch("gm0_dt_down", &r.gm0_dt_down); gt->Branch("gm1_dt_down", &r.gm1_dt_down);
            gt->Branch("gm0_loc_tim0", &r.gm0_loc_tim0); gt->Branch("gm1_loc_tim0", &r.gm1_loc_tim0);
            gt->Branch("gm0_status", &r.gm0_status); gt->Branch("gm1_status", &r.gm1_status);
            gt->Branch("n_down_used", &r.n_down_used); gt->Branch("n_down_stations", &r.n_down_stations);
            gt->Branch("t0_down_untrimmed", &r.t0_down_untrimmed); gt->Branch("chi2_down_untrimmed", &r.chi2_down_untrimmed);
            gt->Branch("n_down_trimmed", &r.n_down_trimmed); gt->Branch("trim_shift_ns", &r.trim_shift_ns);
            gt->Branch("max_station_spread", &r.max_station_spread);
            gt->Branch("split_valid", &r.split_valid);
            gt->Branch("split_station_dt", &r.split_station_dt); gt->Branch("split_station_pull", &r.split_station_pull);
            gt->Branch("passes_station_guard", &r.passes_station_guard);
            gt->Branch("vn0_status", &r.vn0_status); gt->Branch("vn1_status", &r.vn1_status);
            gt->Branch("vn0_sat", &r.vn0_sat); gt->Branch("vn1_sat", &r.vn1_sat);
            gt->Branch("v2_sat_flag", &r.v2_sat_flag); gt->Branch("unwrap_anomaly", &r.unwrap_anomaly);
            for (const auto& item : m_mergedGmRecs) { r = item; gt->Fill(); }
            gt->Write();
        }
        outFile->Close();
    }

    uint64_t totalBlinded() const override {
        uint64_t b = 0;
        for (const auto& [r, s] : m_mergedRuns) b += s.nBlinded;
        return b;
    }

    uint64_t totalRecordsWritten() const override { return m_mergedGmRecs.size(); }

private:
    std::shared_ptr<const TimingCalibrator> m_calib;
    std::vector<std::unordered_map<int, T6RunStats>> m_slotRuns;
    std::vector<std::unordered_map<std::string, T6Ps23Group>> m_slotPs;
    std::vector<std::unordered_map<std::string, T6VetoGmMaps>> m_slotGmMaps;
    std::vector<std::vector<T6VetoGmRecord>> m_slotGmRecs;
    std::map<int, T6RunStats> m_mergedRuns;
    std::map<std::string, T6Ps23Group> m_mergedPs;
    std::map<std::string, T6VetoGmMaps> m_mergedGmMaps;
    std::vector<T6VetoGmRecord> m_mergedGmRecs;
};

} // namespace

std::unique_ptr<IEventConsumer> createConsumerT4(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalibrator>& calib) {
    return std::make_unique<ConsumerT4>(cfg, nSlots, calib);
}

std::unique_ptr<IEventConsumer> createConsumerT5(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalibrator>& calib) {
    return std::make_unique<ConsumerT5>(cfg, nSlots, calib);
}

std::unique_ptr<IEventConsumer> createConsumerT6(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalibrator>& calib) {
    return std::make_unique<ConsumerT6>(cfg, nSlots, calib);
}

} // namespace UnifiedTiming
