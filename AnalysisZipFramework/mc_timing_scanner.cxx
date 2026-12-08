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
#include <TH2D.h>
#include <TProfile.h>
#include <TROOT.h>
#include <TTree.h>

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
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using TimingCalib::TimingChannel;
using TimingCalib::TimingCalibrator;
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
        if (pos == std::string::npos) continue;
        if (line[pos] == '#') continue;
        const auto end = line.find_last_not_of(" \t\r\n");
        out.push_back(line.substr(pos, end - pos + 1));
    }
    return out;
}

struct SchemaSignature {
    bool hasVetoSt{false};
    bool hasTimeNotLocaltime{false};
    bool hasNativeVeto11{false};
    bool hasPreshower23{false};
    bool hasMuon{false};
    bool hasBcidTrig{false};
    bool hasReducedCharge{false};
    std::string eventTimeType{"UInt_t"};
    std::string nLayersType{"ROOT::VecOps::RVec<unsigned int>"};

    std::string key() const {
        return std::string(hasVetoSt ? "1" : "0") +
               (hasTimeNotLocaltime ? "1" : "0") +
               (hasNativeVeto11 ? "1" : "0") +
               (hasPreshower23 ? "1" : "0") +
               (hasMuon ? "1" : "0") +
               (hasBcidTrig ? "1" : "0") +
               (hasReducedCharge ? "1" : "0") + "|" +
               eventTimeType + "|" + nLayersType;
    }
};

SchemaSignature probeFileSchema(const std::string& fpath) {
    const std::string openPath = ScannerIo::normalizeEosToXrootd(fpath);
    std::unique_ptr<TFile> tf(TFile::Open(openPath.c_str(), "READ"));
    if (!tf || tf->IsZombie()) {
        throw std::runtime_error("Cannot open ROOT file: " + fpath);
    }
    auto* tree = tf->Get<TTree>("nt");
    if (!tree) {
        throw std::runtime_error("Missing 'nt' tree in file: " + fpath);
    }
    const auto probe = ScannerIo::probeSchemaFast(tree, {"eventTime", "Track_nLayers"});
    SchemaSignature sig;
    sig.hasVetoSt = probe.has("VetoSt10_raw_charge");
    sig.hasTimeNotLocaltime = !probe.has("VetoNu0_localtime") && probe.has("VetoNu0_time");
    sig.hasNativeVeto11 = probe.has("Veto11_raw_charge") || probe.has("VetoSt11_raw_charge");
    sig.hasPreshower23 = probe.has("Preshower2_raw_charge") && probe.has("Preshower3_raw_charge");
    sig.hasMuon = probe.has("Muon0_raw_charge") && probe.has("Muon1_raw_charge") &&
                  probe.has("Track_X_atMuon1") && probe.has("Track_X_atMuon2");
    sig.hasBcidTrig = probe.has("VetoNu0_bcidtime") && probe.has("VetoNu0_triggertime");
    sig.hasReducedCharge = probe.has("VetoNu0_reduced_charge") && probe.has("VetoNu1_reduced_charge");
    sig.eventTimeType = probe.has("eventTime") ? probe.typeOf("eventTime", "UInt_t") : "UInt_t";
    sig.nLayersType = probe.typeOf("Track_nLayers", "ROOT::VecOps::RVec<unsigned int>");
    return sig;
}

std::vector<std::string> collectMcScannerActiveBranches(const SchemaSignature& sig, bool isMC) {
    std::vector<std::string> branches = {
        "run", "eventID", "distanceToCollidingBCID", "longTracks",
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
    if (!isMC) branches.emplace_back("eventTime");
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

struct T2PreStats {
    uint64_t nTotal{0};
    uint64_t nGrlFail{0};
    uint64_t nNonColliding{0};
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

struct ScannerBlindCharges {
    float veto20Charge{0.0f};
    float veto21Charge{0.0f};
    float timingTopCharge{0.0f};
    float timingBottomCharge{0.0f};
    float preshower0Charge{0.0f};
    float preshower1Charge{0.0f};
    float vetoNu0ReducedCharge{-1.0f};
    float vetoNu1ReducedCharge{-1.0f};
};

struct TimingPmtsRaw {
    std::array<float, 4> bcid{};
    std::array<float, 4> loc{};
    std::array<float, 4> qRaw{};
    std::array<float, 4> width{};
    std::array<int32_t, 4> status{};
};

inline void accumulateStationStatusCounts(
    uint64_t counts[kNumStations][6],
    const RawInputArray& raw,
    const TimingPmtsRaw& tpmts) noexcept {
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
        ++counts[sTim][waveformStatusBucket(tpmts.status[p])];
    }
}

struct FastProfile1D {
    int nBins{0};
    double xMin{0.0};
    double xMax{1.0};
    double invWidth{1.0};
    std::vector<uint64_t> counts;
    std::vector<double> sumY;
    std::vector<double> sumY2;

    void init(int nb, double xmin, double xmax) {
        nBins = nb;
        xMin = xmin;
        xMax = xmax;
        invWidth = static_cast<double>(nb) / (xmax - xmin);
        counts.assign(static_cast<size_t>(nb), 0ULL);
        sumY.assign(static_cast<size_t>(nb), 0.0);
        sumY2.assign(static_cast<size_t>(nb), 0.0);
    }

    void fill(double x, double y) {
        if (!std::isfinite(x) || !std::isfinite(y)) return;
        if (x < xMin || x >= xMax) return;
        int b = static_cast<int>((x - xMin) * invWidth);
        if (b < 0) b = 0;
        if (b >= nBins) b = nBins - 1;
        const size_t idx = static_cast<size_t>(b);
        ++counts[idx];
        sumY[idx] += y;
        sumY2[idx] += y * y;
    }

    void addFrom(const FastProfile1D& o) {
        if (counts.empty()) { *this = o; return; }
        for (size_t i = 0; i < counts.size(); ++i) {
            counts[i] += o.counts[i];
            sumY[i] += o.sumY[i];
            sumY2[i] += o.sumY2[i];
        }
    }

    TProfile toTProfile(const std::string& name, const std::string& title) const {
        TProfile p(name.c_str(), title.c_str(), nBins, xMin, xMax);
        uint64_t totalN = 0;
        for (int b = 0; b < nBins; ++b) {
            const size_t idx = static_cast<size_t>(b);
            if (counts[idx] == 0) continue;
            p.SetBinEntries(b + 1, static_cast<double>(counts[idx]));
            p.SetBinContent(b + 1, sumY[idx]);
            p.SetBinError(b + 1, std::sqrt(std::max(0.0, sumY2[idx])));
            totalN += counts[idx];
        }
        p.SetEntries(static_cast<double>(totalN));
        return p;
    }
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

struct McScanRunData {
    bool initialized{false};
    int run{0};
    uint64_t nTotal{0};
    uint64_t nLt1{0};
    uint64_t nCleanMuon{0};
    uint64_t nKinSr{0};
    bool hasVeto11{false};
    bool hasPreshower23{false};
    bool hasMuon{false};
    bool hasReducedCharge{false};

    std::array<FastHist1D, kNumChannels> hLoc;
    std::array<FastHist1D, 4> hTimingPmtLoc;

    void init(int r) {
        if (initialized) return;
        initialized = true;
        run = r;
        for (int c = 0; c < kNumChannels; ++c) {
            hLoc[c].init(9000, 770.0, 860.0);
        }
        for (int p = 0; p < 4; ++p) {
            hTimingPmtLoc[p].init(9000, 770.0, 860.0);
        }
    }

    void mergeFrom(const McScanRunData& other) {
        if (!initialized) init(other.run);
        nTotal += other.nTotal;
        nLt1 += other.nLt1;
        nCleanMuon += other.nCleanMuon;
        nKinSr += other.nKinSr;
        hasVeto11 = hasVeto11 || other.hasVeto11;
        hasPreshower23 = hasPreshower23 || other.hasPreshower23;
        hasMuon = hasMuon || other.hasMuon;
        hasReducedCharge = hasReducedCharge || other.hasReducedCharge;
        for (int c = 0; c < kNumChannels; ++c) hLoc[c].addFrom(other.hLoc[c]);
        for (int p = 0; p < 4; ++p) hTimingPmtLoc[p].addFrom(other.hTimingPmtLoc[p]);
    }
};

struct McMuonRecord {
    int32_t run{0};
    int64_t eventID{0};
    uint8_t is_kin_sr{0};
    float pz0_lead_gev{0.0f};
    float r_max_mm{0.0f};
    float r_vn_mm{0.0f};
    float theta_mrad{0.0f};
    float trk_x[8]{};
    float trk_y[8]{};
    float loc[kNumChannels]{};
    float q_raw[kNumChannels]{};
    float width[kNumChannels]{};
    uint8_t good_st[kNumChannels]{};
    float tpmt_loc[4]{};
    float tpmt_q[4]{};
    uint8_t tpmt_good[4]{};
    int32_t tpmt_status[4]{-1, -1, -1, -1};
};

struct DctrRecord {
    int32_t run{0};
    int64_t eventID{0};
    float t0_down{kNaNF};
    float chi2_ndof{kNaNF};
    float split_dt{kNaNF};
    float vn0_dt{kNaNF};
    float vn1_dt{kNaNF};
    float dt10{kNaNF};
    float q_vn0{kNaNF};
    float q_vn1{kNaNF};
    float r_vn{kNaNF};
    float pz{kNaNF};
    float weight{1.0f};
    uint8_t is_blinded{0};
    uint8_t is_kin_sr{0};
    float q0_red{-1.0f};
    float q1_red{-1.0f};
};

struct ClosureSummaryStats {
    bool initialized{false};
    int run{0};
    bool isMC{false};
    uint64_t nTotal{0};
    uint64_t nGrlFail{0};
    uint64_t nNonColliding{0};
    uint64_t nBlinded{0};
    uint64_t nClean1Trk{0};
    uint64_t nKinSr{0};
    uint64_t nKinSrValidT0Down{0};
    uint64_t nKinSrPassStationGuard{0};
    uint64_t nKinSrValidVeto2Only{0};
    uint64_t nKinSrPostTrimUnwrapAnom{0};
    uint64_t nKinSrPostTrimSuspect16Ns{0};
    uint64_t nTiming01Valid{0};
    uint64_t nTiming23Valid{0};
    uint64_t nTiming01Rescued{0};
    uint64_t nTiming23Rescued{0};
    uint64_t nDirectPass{0};
    uint64_t nEmuPass{0};
    uint64_t nEmuBothPass{0};
    uint64_t nEmuCompared{0};
    double maxAbsDiffNs{0.0};
    uint64_t stationStatusCounts[kNumStations][6]{};

    void init(int r, bool mc) {
        if (initialized) return;
        initialized = true;
        run = r;
        isMC = mc;
    }

    void mergeFrom(const ClosureSummaryStats& o) {
        if (!initialized) init(o.run, o.isMC);
        nTotal += o.nTotal;
        nGrlFail += o.nGrlFail;
        nNonColliding += o.nNonColliding;
        nBlinded += o.nBlinded;
        nClean1Trk += o.nClean1Trk;
        nKinSr += o.nKinSr;
        nKinSrValidT0Down += o.nKinSrValidT0Down;
        nKinSrPassStationGuard += o.nKinSrPassStationGuard;
        nKinSrValidVeto2Only += o.nKinSrValidVeto2Only;
        nKinSrPostTrimUnwrapAnom += o.nKinSrPostTrimUnwrapAnom;
        nKinSrPostTrimSuspect16Ns += o.nKinSrPostTrimSuspect16Ns;
        nTiming01Valid += o.nTiming01Valid;
        nTiming23Valid += o.nTiming23Valid;
        nTiming01Rescued += o.nTiming01Rescued;
        nTiming23Rescued += o.nTiming23Rescued;
        nDirectPass += o.nDirectPass;
        nEmuPass += o.nEmuPass;
        nEmuBothPass += o.nEmuBothPass;
        nEmuCompared += o.nEmuCompared;
        if (o.maxAbsDiffNs > maxAbsDiffNs) maxAbsDiffNs = o.maxAbsDiffNs;
        for (int s = 0; s < kNumStations; ++s) {
            for (int b = 0; b < 6; ++b) {
                stationStatusCounts[s][b] += o.stationStatusCounts[s][b];
            }
        }
    }
};

struct ClosurePeriodHists {
    bool initialized{false};
    std::string period;
    FastHist1D hT0DownAll;
    FastHist1D hT0DownPrompt;
    FastHist1D hT0DownUntrimmedPrompt;
    FastHist1D hSigmaT0Down;
    FastHist1D hNDownUsed;
    FastHist1D hNDownStations;
    FastHist1D hSplitDiffPrompt;
    FastHist1D hSplitPullPrompt;
    FastHist1D hTrimShiftAll;
    FastHist1D hPs23AbDt0;
    FastHist1D hChi2NdofAll;
    FastHist1D hChi2NdofPrompt;
    FastHist1D hChi2NdofGeomSb;
    FastHist1D hChi2NdofShowerSb;
    FastHist1D hVn0DtPrompt;
    FastHist1D hVn1DtPrompt;
    FastHist1D hVn0DtGeom;
    FastHist1D hVn1DtGeom;
    FastHist1D hVn0PullPrompt;
    FastHist1D hVn1PullPrompt;
    FastHist1D hVn0PullGeom;
    FastHist1D hVn1PullGeom;
    FastHist1D hBeta;
    std::array<FastHist1D, kNumChannels> hLooRes;
    std::array<FastHist1D, kNumChannels> hLooPull;

    // Stage 220 (P1-2): Unblinded CR-LowPz momentum-binned histograms (0:[25,45), 1:[45,68), 2:[68,90), 3:all [25,90) GeV)
    std::array<FastHist1D, 4> hLowPzVn0Dt;
    std::array<FastHist1D, 4> hLowPzVn1Dt;
    std::array<FastHist1D, 4> hLowPzVnDt10;
    std::array<FastHist1D, 4> hLowPzChi2Ndof;
    std::array<FastHist1D, 4> hLowPzT0Down;
    std::array<uint64_t, 7> lowPzVnJointCounts{};

    // Stage 220 (P1-4): Timing0..3 PMT difference vs x_Timing profiles
    FastProfile1D pTiming01DiffVsX;
    FastProfile1D pTiming23DiffVsX;

    // Stage 220 (P1-1): Hardware emulator closure histograms
    std::array<FastHist1D, kNumChannels> hEmuMinusDirect;
    std::array<FastHist1D, kNumChannels> hEmuMinusDirectWide;
    FastHist1D hEmuZoneBRes;
    FastHist1D hEmuZoneBResWide;
    FastHist1D hEmuT0DownRes;
    uint64_t nEmuDirectPass{0};
    uint64_t nEmuEmuPass{0};
    uint64_t nEmuCompared{0};
    double maxAbsEmuDiffNs{0.0};

    // Stage 220 (P0-2c): Per-station waveform status breakdown counters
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

    void mergeFrom(const ClosurePeriodHists& o) {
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
        for (size_t k = 0; k < lowPzVnJointCounts.size(); ++k) {
            lowPzVnJointCounts[k] += o.lowPzVnJointCounts[k];
        }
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
            for (int b = 0; b < 6; ++b) {
                stationStatusCounts[s][b] += o.stationStatusCounts[s][b];
            }
        }
    }
};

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

TimingBlinding::EventKinematicsAndVeto buildBlindStruct(
    bool isMC,
    int run,
    bool hasReducedCharge,
    int distBCID,
    int longTracks,
    const ScannerTrackData& tk,
    const RawInputArray& raw,
    const ScannerBlindCharges& chg) {
    TimingBlinding::EventKinematicsAndVeto ev;
    ev.isMC = isMC;
    ev.distanceToCollidingBCID = distBCID;
    ev.longTracks = longTracks;
    ev.veto20Charge = chg.veto20Charge;
    ev.veto21Charge = chg.veto21Charge;
    ev.timingChargeTop = chg.timingTopCharge;
    ev.timingChargeBottom = chg.timingBottomCharge;
    ev.preshower0Charge = chg.preshower0Charge;
    ev.preshower1Charge = chg.preshower1Charge;
    const bool isBrokenPsP0013Run = !isMC && !hasReducedCharge && (run >= 19413 && run <= 20142);
    ev.preshower0ChargeEff = ReducedChargePolicy::computeEffectivePreshowerCharge(
        isBrokenPsP0013Run, chg.preshower0Charge, static_cast<float>(raw[8].rawCharge));
    ev.preshower1ChargeEff = ReducedChargePolicy::computeEffectivePreshowerCharge(
        isBrokenPsP0013Run, chg.preshower1Charge, static_cast<float>(raw[9].rawCharge));
    ev.leadYatTrig = tk.validPos[3] ? tk.y[3] : kNaN;
    ev.leadPz0GeV = tk.leadPz0GeV;
    ev.leadNLayers = tk.leadNLayers;
    ev.leadNDoF = tk.leadNDoF;
    ev.leadChi2NDF = tk.leadChi2NDF;
    ev.leadRMax = tk.leadRMax;
    ev.leadRIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
    ev.leadRVetoNu = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
    ev.leadThetaMrad = tk.leadThetaMrad;
    ev.vetoNu0RawCharge = static_cast<float>(raw[0].rawCharge);
    ev.vetoNu1RawCharge = static_cast<float>(raw[1].rawCharge);
    ev.vetoNu0ReducedCharge = chg.vetoNu0ReducedCharge;
    ev.vetoNu1ReducedCharge = chg.vetoNu1ReducedCharge;
    return ev;
}

ROOT::RDF::RNode prepareBaseNode(
    TChain& chain,
    const SchemaSignature& sig,
    const std::shared_ptr<const GRLUtils::GRLTimes>& grl,
    bool isMC) {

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
    ensureFloat("VetoNu0_reduced_charge", -1.0f);
    ensureFloat("VetoNu1_reduced_charge", -1.0f);
    ensureRVecD("Track_X_atMuon1");
    ensureRVecD("Track_Y_atMuon1");
    ensureRVecD("Track_X_atMuon2");
    ensureRVecD("Track_Y_atMuon2");

    if (sig.eventTimeType == "Int_t" || sig.eventTimeType == "int") {
        df = attachGrlGoodColumn<Int_t>(df, grl, isMC);
    } else if (sig.eventTimeType == "UInt_t" || sig.eventTimeType == "unsigned int") {
        df = attachGrlGoodColumn<UInt_t>(df, grl, isMC);
    } else if (sig.eventTimeType == "Long64_t" || sig.eventTimeType == "long long") {
        df = attachGrlGoodColumn<Long64_t>(df, grl, isMC);
    } else {
        df = attachGrlGoodColumn<ULong64_t>(df, grl, isMC);
    }

    return df;
}

ROOT::RDF::RNode attachEventColumns(
    ROOT::RDF::RNode df,
    const SchemaSignature& sig,
    const std::shared_ptr<const TimingCalibrator>& calib,
    bool isMC) {

    if (ScannerIo::isUnsignedTypeName(sig.nLayersType)) {
        df = attachTrackDataColumn<unsigned int>(df);
    } else {
        df = attachTrackDataColumn<int>(df);
    }

    auto fillSlot = [](TimingCalib::RawChannelInput& slot,
                       bool present, int planeIdx, const ScannerTrackData& tk,
                       Int_t st, Float_t bcid, Float_t trig, Float_t loc, Float_t qRaw, Float_t w) {
        slot.present = present;
        slot.rawStatus = present ? static_cast<int>(st) : -1;
        slot.isDigitizer2 = present && TimingCalibrator::isDigitizer2Status(st);
        slot.goodStatus = present && TimingCalibrator::isGoodTimingWaveformStatus(st);
        slot.bcidTime = bcid;
        slot.triggerTime = trig;
        slot.localTime = loc;
        slot.rawCharge = qRaw;
        slot.width = w;
        slot.xMm = tk.x[planeIdx];
        slot.yMm = tk.y[planeIdx];
        slot.validPos = tk.validPos[planeIdx];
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
                    const std::string per = TimingCalibrator::periodForDataRun(run);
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

    df = df.Define("_tpmts",
        [](Int_t t0_st, Float_t t0_b, Float_t t0_l, Float_t t0_q, Float_t t0_w,
           Int_t t1_st, Float_t t1_b, Float_t t1_l, Float_t t1_q, Float_t t1_w,
           Int_t t2_st, Float_t t2_b, Float_t t2_l, Float_t t2_q, Float_t t2_w,
           Int_t t3_st, Float_t t3_b, Float_t t3_l, Float_t t3_q, Float_t t3_w) -> TimingPmtsRaw {
            TimingPmtsRaw r;
            r.bcid = {{t0_b, t1_b, t2_b, t3_b}};
            r.loc = {{t0_l, t1_l, t2_l, t3_l}};
            r.qRaw = {{t0_q, t1_q, t2_q, t3_q}};
            r.width = {{t0_w, t1_w, t2_w, t3_w}};
            r.status = {{t0_st, t1_st, t2_st, t3_st}};
            return r;
        },
        {"Timing0_status", "Timing0_bcidtime", "Timing0_localtime", "Timing0_raw_charge", "Timing0_width",
         "Timing1_status", "Timing1_bcidtime", "Timing1_localtime", "Timing1_raw_charge", "Timing1_width",
         "Timing2_status", "Timing2_bcidtime", "Timing2_localtime", "Timing2_raw_charge", "Timing2_width",
         "Timing3_status", "Timing3_bcidtime", "Timing3_localtime", "Timing3_raw_charge", "Timing3_width"});

    df = df.Define("_chg",
        [sig](Float_t v20, Float_t v21,
              Float_t t0, Float_t t1, Float_t t2, Float_t t3,
              Float_t p0, Float_t p1,
              Float_t vn0red, Float_t vn1red) -> ScannerBlindCharges {
            ScannerBlindCharges c;
            c.veto20Charge = v20;
            c.veto21Charge = v21;
            c.timingBottomCharge = t0 + t1;
            c.timingTopCharge = t2 + t3;
            c.preshower0Charge = p0;
            c.preshower1Charge = p1;
            c.vetoNu0ReducedCharge = sig.hasReducedCharge ? vn0red : -1.0f;
            c.vetoNu1ReducedCharge = sig.hasReducedCharge ? vn1red : -1.0f;
            return c;
        },
        {"Veto20_charge", "Veto21_charge",
         "Timing0_charge", "Timing1_charge", "Timing2_charge", "Timing3_charge",
         "Preshower0_charge", "Preshower1_charge",
         "VetoNu0_reduced_charge", "VetoNu1_reduced_charge"});

    return df;
}

void writeDctrTreeToFile(TFile* targetFile,
                         const std::string& treeName,
                         std::vector<DctrRecord>& recs) {
    std::sort(recs.begin(), recs.end(), [](const DctrRecord& a, const DctrRecord& b) {
        if (a.run != b.run) return a.run < b.run;
        return a.eventID < b.eventID;
    });
    targetFile->cd();
    TTree* t = new TTree(treeName.c_str(), "Unblinded CR-LowPz DCTR timing closure features (pz < 90 GeV)");
    DctrRecord rec;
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

void writeMcScanOutput(const std::string& outputPath,
                       const std::map<int, McScanRunData>& byRun,
                       std::vector<McMuonRecord>& records,
                       const std::map<std::string, ClosurePeriodHists>* emuPerHists = nullptr,
                       bool exportDctrTree = false,
                       const std::string& dctrOutputPath = "",
                       std::vector<DctrRecord>* dctrRecs = nullptr,
                       std::vector<DctrRecord>* dctrEmuRecs = nullptr) {
    std::sort(records.begin(), records.end(), [](const McMuonRecord& a, const McMuonRecord& b) {
        if (a.run != b.run) return a.run < b.run;
        return a.eventID < b.eventID;
    });

    std::unique_ptr<TFile> outFile = ScannerIo::openOutputRootZstd3(outputPath);

    TTree* sum = new TTree("mc_summary", "MC timing scan per-run summary");
    int run = 0;
    uint64_t nTotal = 0, nLt1 = 0, nCleanMuon = 0, nKinSr = 0;
    bool hasVeto11 = false, hasPreshower23 = false, hasMuon = false, hasRedQ = false;
    sum->Branch("run", &run);
    sum->Branch("n_total", &nTotal);
    sum->Branch("n_lt1", &nLt1);
    sum->Branch("n_clean_muon", &nCleanMuon);
    sum->Branch("n_kin_sr", &nKinSr);
    sum->Branch("has_veto11", &hasVeto11);
    sum->Branch("has_preshower23", &hasPreshower23);
    sum->Branch("has_muon", &hasMuon);
    sum->Branch("has_reduced_charge", &hasRedQ);

    const auto& meta = TimingCalibrator::channelMetadata();
    for (const auto& [r, d] : byRun) {
        run = r;
        nTotal = d.nTotal;
        nLt1 = d.nLt1;
        nCleanMuon = d.nCleanMuon;
        nKinSr = d.nKinSr;
        hasVeto11 = d.hasVeto11;
        hasPreshower23 = d.hasPreshower23;
        hasMuon = d.hasMuon;
        hasRedQ = d.hasReducedCharge;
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
    McMuonRecord rec;
    ev->Branch("run", &rec.run);
    ev->Branch("eventID", &rec.eventID);
    ev->Branch("is_kin_sr", &rec.is_kin_sr);
    ev->Branch("pz0_lead_gev", &rec.pz0_lead_gev);
    ev->Branch("r_max_mm", &rec.r_max_mm);
    ev->Branch("r_vn_mm", &rec.r_vn_mm);
    ev->Branch("theta_mrad", &rec.theta_mrad);
    ev->Branch("trk_x", rec.trk_x, "trk_x[8]/F");
    ev->Branch("trk_y", rec.trk_y, "trk_y[8]/F");
    ev->Branch("loc", rec.loc, ("loc[" + std::to_string(kNumChannels) + "]/F").c_str());
    ev->Branch("q_raw", rec.q_raw, ("q_raw[" + std::to_string(kNumChannels) + "]/F").c_str());
    ev->Branch("width", rec.width, ("width[" + std::to_string(kNumChannels) + "]/F").c_str());
    ev->Branch("good_st", rec.good_st, ("good_st[" + std::to_string(kNumChannels) + "]/b").c_str());
    ev->Branch("tpmt_loc", rec.tpmt_loc, "tpmt_loc[4]/F");
    ev->Branch("tpmt_q", rec.tpmt_q, "tpmt_q[4]/F");
    ev->Branch("tpmt_good", rec.tpmt_good, "tpmt_good[4]/b");
    ev->Branch("tpmt_status", rec.tpmt_status, "tpmt_status[4]/I");
    for (const auto& item : records) {
        rec = item;
        ev->Fill();
    }
    ev->Write();

    if (emuPerHists && !emuPerHists->empty()) {
        for (const auto& [per, h] : *emuPerHists) {
            TDirectory* pdir = outFile->mkdir(("emu_period_" + per).c_str());
            pdir->cd();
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
            outFile->cd();
        }
    }

    if (exportDctrTree && dctrRecs) {
        if (dctrOutputPath.empty()) {
            writeDctrTreeToFile(outFile.get(), "dctr_tree", *dctrRecs);
            if (dctrEmuRecs && !dctrEmuRecs->empty()) {
                writeDctrTreeToFile(outFile.get(), "dctr_tree_emu", *dctrEmuRecs);
            }
        } else {
            const auto dParent = std::filesystem::path(dctrOutputPath).parent_path();
            if (!dParent.empty()) std::filesystem::create_directories(dParent);
            std::unique_ptr<TFile> dfOut = ScannerIo::openOutputRootZstd3(dctrOutputPath);
            writeDctrTreeToFile(dfOut.get(), "dctr_tree", *dctrRecs);
            if (dctrEmuRecs && !dctrEmuRecs->empty()) {
                writeDctrTreeToFile(dfOut.get(), "dctr_tree_emu", *dctrEmuRecs);
            }
            dfOut->Close();
        }
    }
    outFile->Close();
}

void writeClosureOutput(const std::string& outputPath,
                        const std::map<int, ClosureSummaryStats>& runStats,
                        const std::map<std::string, ClosurePeriodHists>& perHists,
                        bool emulateDataHw,
                        bool exportDctrTree,
                        const std::string& dctrOutputPath,
                        std::vector<DctrRecord>& dctrRecs,
                        std::vector<DctrRecord>& dctrEmuRecs) {
    std::unique_ptr<TFile> outFile = ScannerIo::openOutputRootZstd3(outputPath);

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
    sum->Branch("station_status_counts", stationStatusCounts,
                ("station_status_counts[" + std::to_string(kNumStations) + "][6]/l").c_str());

    for (const auto& [r, s] : runStats) {
        run = r;
        isMC = s.isMC;
        nTotal = s.nTotal;
        nGrlFail = s.nGrlFail;
        nNonColl = s.nNonColliding;
        nBlinded = s.nBlinded;
        nClean1Trk = s.nClean1Trk;
        nKinSr = s.nKinSr;
        nKinSrValidT0Down = s.nKinSrValidT0Down;
        nKinSrPassGuard = s.nKinSrPassStationGuard;
        nKinSrValidVeto2Only = s.nKinSrValidVeto2Only;
        nKinSrPostTrimUnwrapAnom = s.nKinSrPostTrimUnwrapAnom;
        nKinSrPostTrimSuspect16Ns = s.nKinSrPostTrimSuspect16Ns;
        nTiming01Valid = s.nTiming01Valid;
        nTiming23Valid = s.nTiming23Valid;
        nTiming01Rescued = s.nTiming01Rescued;
        nTiming23Rescued = s.nTiming23Rescued;
        nDirectPass = s.nDirectPass;
        nEmuPass = s.nEmuPass;
        nEmuBothPass = s.nEmuBothPass;
        nEmuCompared = s.nEmuCompared;
        maxAbsEmuDiffNs = s.maxAbsDiffNs;
        for (int st = 0; st < kNumStations; ++st) {
            for (int b = 0; b < 6; ++b) {
                stationStatusCounts[st][b] = s.stationStatusCounts[st][b];
            }
        }
        sum->Fill();
    }
    sum->Write();

    const auto& meta = TimingCalibrator::channelMetadata();
    constexpr std::array<const char*, 4> kLowPzLabels = {{"25_45", "45_68", "68_90", "all"}};
    constexpr std::array<const char*, kNumStations> kStationNames = {{
        "VetoNu", "Veto1", "Veto2", "Timing", "Preshower", "Muon"
    }};
    constexpr std::array<const char*, 6> kStatusBucketNames = {{
        "status_0", "status_512", "bit4_overflow", "bit16_gfit", "bit2_secondary", "other"
    }};

    for (const auto& [per, h] : perHists) {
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
        // CR-LowPz momentum-binned histograms (strictly pz < 90 GeV, unblinded)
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
        // Timing0..3 PMT difference vs x_Timing profiles
        h.pTiming01DiffVsX.toTProfile("p_timing01_diff_vs_x", "Timing1 - Timing0 vs x_Timing;x_Timing [mm];dt [ns]").Write();
        h.pTiming23DiffVsX.toTProfile("p_timing23_diff_vs_x", "Timing3 - Timing2 vs x_Timing;x_Timing [mm];dt [ns]").Write();
        // Per-station waveform status breakdown (h2_ prefix so 1D h_* readers do not unpack TH2D)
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
        // Hardware emulator closure histograms
        if (emulateDataHw) {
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

    if (exportDctrTree) {
        if (dctrOutputPath.empty()) {
            writeDctrTreeToFile(outFile.get(), "dctr_tree", dctrRecs);
            if (emulateDataHw && !dctrEmuRecs.empty()) {
                writeDctrTreeToFile(outFile.get(), "dctr_tree_emu", dctrEmuRecs);
            }
        } else {
            const auto dParent = std::filesystem::path(dctrOutputPath).parent_path();
            if (!dParent.empty()) std::filesystem::create_directories(dParent);
            std::unique_ptr<TFile> dfOut = ScannerIo::openOutputRootZstd3(dctrOutputPath);
            writeDctrTreeToFile(dfOut.get(), "dctr_tree", dctrRecs);
            if (emulateDataHw && !dctrEmuRecs.empty()) {
                writeDctrTreeToFile(dfOut.get(), "dctr_tree_emu", dctrEmuRecs);
            }
            dfOut->Close();
        }
    }
    outFile->Close();
}

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --mode <mc-scan|closure-eval> --output <out.root>"
              << " (--input-files <f1,f2,...> | --input-list <list.txt>)"
              << " [--is-mc] [--timing-calib <dir>] [--grl-config <yaml>]"
              << " [--record-prob <p>] [--threads <n>] [--max-events <n>]"
              << " [--no-smear] [--no-common-mode] [--diag-cov] [--era-policy <matched|bridge2526>]"
              << " [--emulate-data-hw] [--export-dctr-tree [<out.root>]]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    ROOT::EnableThreadSafety();
    ScannerIo::configureOptimalXrootdIo();
    TH1::AddDirectory(false);

    std::string mode;
    std::string outputPath;
    std::string inputFilesArg;
    std::string inputListArg;
    std::string calibDir;
    std::string grlConfigPath = "AnalysisZipFramework/config/grl_config_run3_full.yaml";
    bool isMC = false;
    bool applySmearing = true;
    bool applyCommonMode = true;
    bool useDiagCov = false;
    bool emulateDataHw = false;
    bool exportDctrTree = false;
    std::string dctrOutputPath;
    TimingCalib::McTargetEraPolicy eraPolicy = TimingCalib::McTargetEraPolicy::MatchedGeometryOnly;
    double recordProb = 1.0;
    int threads = 1;
    Long64_t maxEvents = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--mode") mode = needVal(arg);
        else if (arg == "--output" || arg == "-o") outputPath = needVal(arg);
        else if (arg == "--input-files") inputFilesArg = needVal(arg);
        else if (arg == "--input-list") inputListArg = needVal(arg);
        else if (arg == "--timing-calib") calibDir = needVal(arg);
        else if (arg == "--grl-config") grlConfigPath = needVal(arg);
        else if (arg == "--is-mc") isMC = true;
        else if (arg == "--no-smear") applySmearing = false;
        else if (arg == "--no-common-mode") applyCommonMode = false;
        else if (arg == "--diag-cov") useDiagCov = true;
        else if (arg == "--emulate-data-hw") emulateDataHw = true;
        else if (arg == "--export-dctr-tree") {
            exportDctrTree = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                dctrOutputPath = argv[++i];
            }
        }
        else if (arg == "--era-policy") {
            const std::string ep = needVal(arg);
            if (ep == "matched") eraPolicy = TimingCalib::McTargetEraPolicy::MatchedGeometryOnly;
            else if (ep == "bridge2526") eraPolicy = TimingCalib::McTargetEraPolicy::Explicit2025_2026Bridge;
            else throw std::runtime_error("Unsupported --era-policy: " + ep);
        }
        else if (arg == "--record-prob") recordProb = std::stod(needVal(arg));
        else if (arg == "--threads" || arg == "-j") threads = std::stoi(needVal(arg));
        else if (arg == "--max-events") maxEvents = std::stoll(needVal(arg));
        else {
            printUsage(argv[0]);
            return 1;
        }
    }

    if ((mode != "mc-scan" && mode != "closure-eval") || outputPath.empty() ||
        (inputFilesArg.empty() && inputListArg.empty())) {
        printUsage(argv[0]);
        return 1;
    }
    if (mode == "mc-scan") isMC = true;
    if ((mode == "closure-eval" || emulateDataHw) && calibDir.empty()) {
        ERROR("--mode closure-eval and --emulate-data-hw require --timing-calib <dir>");
        return 1;
    }
    if (emulateDataHw && !isMC) {
        WARNING("Ignoring --emulate-data-hw on collision Data (MC-only flag).");
        emulateDataHw = false;
    }

    const auto wallStart = std::chrono::steady_clock::now();
    if (threads > 1 && maxEvents <= 0) {
        ROOT::EnableImplicitMT(static_cast<unsigned int>(threads));
    } else if (threads > 1 && maxEvents > 0) {
        threads = 1;
    }
    const unsigned int nSlots = std::max(1u, ROOT::GetThreadPoolSize());

    std::vector<std::string> files;
    if (!inputFilesArg.empty()) {
        auto s = splitCommaList(inputFilesArg);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!inputListArg.empty()) {
        auto s = readListFile(inputListArg);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (files.empty()) {
        ERROR("No input files resolved.");
        return 1;
    }

    std::shared_ptr<const GRLUtils::GRLTimes> grlTimes;
    if (!isMC) {
        const auto grlCfg = ConfigUtils::readGRLConfig(grlConfigPath);
        grlTimes = std::make_shared<const GRLUtils::GRLTimes>(
            GRLUtils::readGRLTimes(GRLUtils::toTStringVector(grlCfg.grlJsons)));
    }

    std::shared_ptr<const TimingCalibrator> calib;
    if (!calibDir.empty()) {
        auto c = std::make_shared<TimingCalibrator>();
        c->loadFromDirectory(calibDir);
        calib = std::move(c);
    }

    // Group files by exact TTree schema signature
    struct Group {
        SchemaSignature sig;
        std::vector<std::string> files;
    };
    std::map<std::string, Group> groups;
    for (const auto& f : files) {
        const SchemaSignature sig = probeFileSchema(f);
        auto& g = groups[sig.key()];
        g.sig = sig;
        g.files.push_back(f);
    }

    std::map<int, McScanRunData> mergedMc;
    std::vector<McMuonRecord> mergedMcRecs;
    std::map<int, ClosureSummaryStats> mergedClosureRuns;
    std::map<std::string, ClosurePeriodHists> mergedClosurePers;
    std::vector<DctrRecord> mergedDctrRecs;
    std::vector<DctrRecord> mergedDctrEmuRecs;
    uint64_t totalLoops = 0;

    for (const auto& [skey, grp] : groups) {
        TChain chain("nt");
        for (const auto& f : grp.files) chain.Add(ScannerIo::normalizeEosToXrootd(f).c_str());
        ScannerIo::configureTreeCache(&chain, collectMcScannerActiveBranches(grp.sig, isMC));
        INFO("MC/Closure scanner group (", skey, "): ", grp.files.size(), " files, slots=", nSlots, ", mode=", mode);

        ROOT::RDF::RNode df = prepareBaseNode(chain, grp.sig, grlTimes, isMC);
        if (maxEvents > 0) df = df.Range(static_cast<ULong64_t>(maxEvents));

        std::vector<std::unordered_map<int, T2PreStats>> slotPre(nSlots);

        if (mode == "mc-scan") {
            df = df.Filter(
                [&](unsigned int slot, Int_t run, Int_t longTracks) -> bool {
                    auto& ps = slotPre[slot][run];
                    ++ps.nTotal;
                    return longTracks >= 1;
                },
                {"rdfslot_", "run", "longTracks"}, "t2_pre_mc");
            df = attachEventColumns(df, grp.sig, calib, isMC);

            std::vector<std::unordered_map<int, McScanRunData>> slotMaps(nSlots);
            std::vector<std::vector<McMuonRecord>> slotRecs(nSlots);
            std::vector<std::unordered_map<std::string, ClosurePeriodHists>> slotEmuPers(nSlots);
            std::vector<std::vector<DctrRecord>> slotDctr(nSlots);
            std::vector<std::vector<DctrRecord>> slotDctrEmu(nSlots);

            df.ForeachSlot(
                [&](unsigned int slot,
                    Int_t run,
                    Int_t eventID,
                    Int_t distBCID,
                    Int_t longTracks,
                    const ScannerTrackData& tk,
                    const RawInputArray& raw,
                    const ScannerBlindCharges& chg,
                    const TimingPmtsRaw& tpmts) {
                    auto& rd = slotMaps[slot][run];
                    if (!rd.initialized) {
                        rd.init(run);
                        rd.hasVeto11 = grp.sig.hasNativeVeto11;
                        rd.hasPreshower23 = grp.sig.hasPreshower23;
                        rd.hasMuon = grp.sig.hasMuon;
                        rd.hasReducedCharge = grp.sig.hasReducedCharge;
                    }
                    if (longTracks == 1) ++rd.nLt1;

                    const auto blindEv = buildBlindStruct(true, run, grp.sig.hasReducedCharge, distBCID, longTracks, tk, raw, chg);
                    const bool isKinSr = TimingBlinding::isKinematicSignalRegion(blindEv);
                    if (isKinSr) ++rd.nKinSr;

                    const bool isClean1Trk =
                        (longTracks == 1) &&
                        std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 30.0 &&
                        tk.leadNLayers >= 6 &&
                        std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                        std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
                        tk.validPos[3];
                    const bool isCrLowPz =
                        (longTracks == 1) &&
                        std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 25.0 && tk.leadPz0GeV < 90.0 &&
                        tk.leadNLayers >= 6 &&
                        std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                        std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
                        tk.validPos[3] && !isKinSr;
                    if (!isClean1Trk && !isCrLowPz) return;

                    if (isClean1Trk) {
                        ++rd.nCleanMuon;

                        const auto& meta = TimingCalibrator::channelMetadata();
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
                            if (!TimingCalibrator::isGoodTimingWaveformStatus(tpmts.status[p])) continue;
                            if (!std::isfinite(tpmts.loc[p]) || tpmts.loc[p] <= 20.0 || tpmts.qRaw[p] <= 20.0) continue;
                            if (std::abs(tk.x[3]) >= 120.0 || std::abs(tk.y[3]) >= 120.0) continue;
                            if (p < 2 && tk.y[3] >= -5.0) continue;
                            if (p >= 2 && tk.y[3] <= 5.0) continue;
                            rd.hTimingPmtLoc[p].fill(tpmts.loc[p]);
                        }
                    }

                    if ((emulateDataHw || exportDctrTree) && calib) {
                        const auto evt = calib->calibrateMCEvent(
                            run, static_cast<int64_t>(eventID), raw, applySmearing, true, eraPolicy, applyCommonMode);
                        const std::string per = !evt.resolvedTargetPeriod.empty()
                            ? evt.resolvedTargetPeriod
                            : TimingCalibrator::targetDataPeriodInfoForMC(run, static_cast<int64_t>(eventID), eraPolicy).period;
                        const auto covModel = useDiagCov
                            ? TimingCalib::TimingCovarianceModel::diagonal()
                            : calib->periodCovarianceModel(per);
                        const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);
                        const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
                        const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
                            evt, covCache, TimingCalib::DownstreamMode::Trimmed3Sigma, leadYTrig, &raw,
                            TimingCalibrator::defaultDownstreamMask(), 0u);
                        const int i0 = static_cast<int>(TimingChannel::VetoNu0);
                        const int i1 = static_cast<int>(TimingChannel::VetoNu1);
                        const double dt0 = (down.valid && evt.channels[i0].valid) ? (evt.channels[i0].tCalNs - down.t0Ns) : kNaN;
                        const double dt1 = (down.valid && evt.channels[i1].valid) ? (evt.channels[i1].tCalNs - down.t0Ns) : kNaN;
                        const bool inVnFid = tk.validPos[0] && std::abs(tk.x[0]) < 120.0 && std::abs(tk.y[0]) < 120.0;

                        if (exportDctrTree && isCrLowPz && inVnFid &&
                            down.valid && down.passesStationGuard && !down.postTrimUnwrapAnomaly) {
                            DctrRecord drec;
                            drec.run = run;
                            drec.eventID = static_cast<int64_t>(eventID);
                            drec.t0_down = static_cast<float>(down.t0Ns);
                            drec.chi2_ndof = (down.ndof >= 1) ? static_cast<float>(down.chi2 / static_cast<double>(down.ndof)) : kNaNF;
                            drec.split_dt = down.splitValid ? static_cast<float>(down.splitDiffNs) : kNaNF;
                            drec.vn0_dt = static_cast<float>(dt0);
                            drec.vn1_dt = static_cast<float>(dt1);
                            drec.dt10 = (std::isfinite(dt0) && std::isfinite(dt1)) ? static_cast<float>(dt1 - dt0) : kNaNF;
                            drec.q_vn0 = static_cast<float>(raw[i0].rawCharge);
                            drec.q_vn1 = static_cast<float>(raw[i1].rawCharge);
                            drec.r_vn = static_cast<float>(std::hypot(tk.x[0], tk.y[0]));
                            drec.pz = static_cast<float>(tk.leadPz0GeV);
                            drec.weight = 1.0f;
                            drec.is_blinded = 0;
                            drec.is_kin_sr = 0;
                            drec.q0_red = chg.vetoNu0ReducedCharge;
                            drec.q1_red = chg.vetoNu1ReducedCharge;
                            slotDctr[slot].push_back(drec);
                        }

                        if (emulateDataHw) {
                            int repRun = -1;
                            TimingCalib::McHardwareEmulationOptions emuOpts;
                            emuOpts.applySmearing = applySmearing;
                            emuOpts.applyCommonMode = applyCommonMode;
                            emuOpts.applyDataTofAndTimeWalk = calib->hasTofMaps();
                            emuOpts.applyDig2StatusBit = true;
                            const auto emuRaw = calib->emulateDataHardwareTimingOnMC(
                                run, static_cast<int64_t>(eventID), raw, repRun, emuOpts, eraPolicy);
                            if (repRun > 0) {
                                const auto evtEmu = calib->calibrateDataEvent(repRun, emuRaw, calib->hasTofMaps(), true);
                                const std::string perEmu = !evtEmu.resolvedTargetPeriod.empty() ? evtEmu.resolvedTargetPeriod : per;
                                const auto covModelEmu = useDiagCov
                                    ? TimingCalib::TimingCovarianceModel::diagonal()
                                    : calib->periodCovarianceModel(perEmu);
                                const auto covCacheEmu = TimingCalibrator::buildEventCovarianceCache(evtEmu, covModelEmu);
                                const auto downEmu = TimingCalibrator::fitDownstreamReferenceModeCached(
                                    evtEmu, covCacheEmu, TimingCalib::DownstreamMode::Trimmed3Sigma, leadYTrig, &emuRaw,
                                    TimingCalibrator::defaultDownstreamMask(), 0u);
                                auto& eh = slotEmuPers[slot][per];
                                if (!eh.initialized) eh.init(per);
                                const bool dirPass = down.valid && down.passesStationGuard && !down.postTrimUnwrapAnomaly;
                                const bool emuPass = downEmu.valid && downEmu.passesStationGuard && !downEmu.postTrimUnwrapAnomaly;
                                if (dirPass) ++eh.nEmuDirectPass;
                                if (emuPass) ++eh.nEmuEmuPass;
                                const double dt0Emu = (downEmu.valid && evtEmu.channels[i0].valid) ? (evtEmu.channels[i0].tCalNs - downEmu.t0Ns) : kNaN;
                                const double dt1Emu = (downEmu.valid && evtEmu.channels[i1].valid) ? (evtEmu.channels[i1].tCalNs - downEmu.t0Ns) : kNaN;
                                if (dirPass) {
                                    if (downEmu.valid) {
                                        eh.hEmuT0DownRes.fill(downEmu.t0Ns - down.t0Ns);
                                    }
                                    for (int c = 0; c < kNumChannels; ++c) {
                                        if (evt.channels[c].valid && evtEmu.channels[c].valid &&
                                            std::isfinite(evt.channels[c].tCalNs) && std::isfinite(evtEmu.channels[c].tCalNs)) {
                                            const double d = evtEmu.channels[c].tCalNs - evt.channels[c].tCalNs;
                                            eh.hEmuMinusDirect[c].fill(d);
                                            eh.hEmuMinusDirectWide[c].fill(d);
                                            ++eh.nEmuCompared;
                                            if (std::abs(d) > eh.maxAbsEmuDiffNs) eh.maxAbsEmuDiffNs = std::abs(d);
                                        }
                                    }
                                    if (std::isfinite(dt0) && std::isfinite(dt0Emu) && dt0 > 1.5) {
                                        eh.hEmuZoneBRes.fill(dt0Emu - dt0);
                                        eh.hEmuZoneBResWide.fill(dt0Emu - dt0);
                                    }
                                    if (std::isfinite(dt1) && std::isfinite(dt1Emu) && dt1 > 1.5) {
                                        eh.hEmuZoneBRes.fill(dt1Emu - dt1);
                                        eh.hEmuZoneBResWide.fill(dt1Emu - dt1);
                                    }
                                }
                                if (exportDctrTree && isCrLowPz && inVnFid &&
                                    downEmu.valid && downEmu.passesStationGuard && !downEmu.postTrimUnwrapAnomaly) {
                                    DctrRecord drec;
                                    drec.run = run;
                                    drec.eventID = static_cast<int64_t>(eventID);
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
                                    drec.weight = 1.0f;
                                    drec.is_blinded = 0;
                                    drec.is_kin_sr = 0;
                                    drec.q0_red = chg.vetoNu0ReducedCharge;
                                    drec.q1_red = chg.vetoNu1ReducedCharge;
                                    slotDctrEmu[slot].push_back(drec);
                                }
                            }
                        }
                    }

                    if (!isClean1Trk) return;
                    if (recordProb < 1.0 && deterministicUniform01(run, eventID, 0x2468ace13579bdf0ULL) >= recordProb) {
                        return;
                    }

                    McMuonRecord rec;
                    rec.run = run;
                    rec.eventID = static_cast<int64_t>(eventID);
                    rec.is_kin_sr = isKinSr ? 1 : 0;
                    rec.pz0_lead_gev = static_cast<float>(tk.leadPz0GeV);
                    rec.r_max_mm = static_cast<float>(tk.leadRMax);
                    rec.r_vn_mm = tk.validPos[0] ? static_cast<float>(std::hypot(tk.x[0], tk.y[0])) : static_cast<float>(kNaN);
                    rec.theta_mrad = static_cast<float>(tk.leadThetaMrad);
                    for (int p = 0; p < 8; ++p) {
                        rec.trk_x[p] = static_cast<float>(tk.x[p]);
                        rec.trk_y[p] = static_cast<float>(tk.y[p]);
                    }
                    for (int c = 0; c < kNumChannels; ++c) {
                        rec.loc[c] = raw[c].present ? static_cast<float>(raw[c].localTime) : static_cast<float>(kNaN);
                        rec.q_raw[c] = raw[c].present ? static_cast<float>(raw[c].rawCharge) : static_cast<float>(kNaN);
                        rec.width[c] = raw[c].present ? static_cast<float>(raw[c].width) : static_cast<float>(kNaN);
                        rec.good_st[c] = (raw[c].present && raw[c].goodStatus) ? 1 : 0;
                    }
                    for (int p = 0; p < 4; ++p) {
                        rec.tpmt_loc[p] = tpmts.loc[p];
                        rec.tpmt_q[p] = tpmts.qRaw[p];
                        rec.tpmt_good[p] = TimingCalibrator::isGoodTimingWaveformStatus(tpmts.status[p]) ? 1 : 0;
                        rec.tpmt_status[p] = tpmts.status[p];
                    }
                    slotRecs[slot].push_back(rec);
                },
                {"run", "eventID", "distanceToCollidingBCID", "longTracks", "_tk", "_raw", "_chg", "_tpmts"});

            totalLoops += df.GetNRuns();
            for (unsigned int s = 0; s < nSlots; ++s) {
                for (const auto& [r, ps] : slotPre[s]) {
                    auto& dst = mergedMc[r];
                    if (!dst.initialized) {
                        dst.init(r);
                        dst.hasVeto11 = grp.sig.hasNativeVeto11;
                        dst.hasPreshower23 = grp.sig.hasPreshower23;
                        dst.hasMuon = grp.sig.hasMuon;
                        dst.hasReducedCharge = grp.sig.hasReducedCharge;
                    }
                    dst.nTotal += ps.nTotal;
                }
                for (const auto& [r, sd] : slotMaps[s]) mergedMc[r].mergeFrom(sd);
                mergedMcRecs.insert(mergedMcRecs.end(), slotRecs[s].begin(), slotRecs[s].end());
                for (const auto& [p, pd] : slotEmuPers[s]) mergedClosurePers[p].mergeFrom(pd);
                mergedDctrRecs.insert(mergedDctrRecs.end(), slotDctr[s].begin(), slotDctr[s].end());
                mergedDctrEmuRecs.insert(mergedDctrEmuRecs.end(), slotDctrEmu[s].begin(), slotDctrEmu[s].end());
            }
        } else {
            // closure-eval: Stage-1 scalar pre-filter BEFORE heavy track/waveform branches
            df = df.Filter(
                [&](unsigned int slot, Int_t run, Int_t distBCID, Int_t longTracks, bool grlGood) -> bool {
                    auto& ps = slotPre[slot][run];
                    ++ps.nTotal;
                    if (!grlGood) { ++ps.nGrlFail; return false; }
                    if (!isMC && distBCID != 0) { ++ps.nNonColliding; return false; }
                    return longTracks >= 1;
                },
                {"rdfslot_", "run", "distanceToCollidingBCID", "longTracks", "_grl_good"}, "t2_pre_closure");
            df = attachEventColumns(df, grp.sig, calib, isMC);

            std::vector<std::unordered_map<int, ClosureSummaryStats>> slotRuns(nSlots);
            std::vector<std::unordered_map<std::string, ClosurePeriodHists>> slotPers(nSlots);
            std::vector<std::vector<DctrRecord>> slotDctr(nSlots);
            std::vector<std::vector<DctrRecord>> slotDctrEmu(nSlots);

            df.ForeachSlot(
                [&](unsigned int slot,
                    Int_t run,
                    Int_t eventID,
                    Int_t distBCID,
                    Int_t longTracks,
                    const ScannerTrackData& tk,
                    const RawInputArray& raw,
                    const ScannerBlindCharges& chg,
                    const TimingPmtsRaw& tpmts) {
                    auto& rs = slotRuns[slot][run];
                    if (!rs.initialized) rs.init(run, isMC);

                    const auto evt = isMC
                        ? calib->calibrateMCEvent(run, static_cast<int64_t>(eventID), raw, applySmearing, true, eraPolicy, applyCommonMode)
                        : calib->calibrateDataEvent(run, raw, calib->hasTofMaps(), true);
                    const std::string per = !evt.resolvedTargetPeriod.empty()
                        ? evt.resolvedTargetPeriod
                        : (isMC ? TimingCalibrator::targetDataPeriodInfoForMC(run, static_cast<int64_t>(eventID), eraPolicy).period
                                : TimingCalibrator::periodForDataRun(run));
                    const auto covModel = useDiagCov
                        ? TimingCalib::TimingCovarianceModel::diagonal()
                        : calib->periodCovarianceModel(per);
                    const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);

                    const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
                    const auto pairedAB = TimingCalibrator::fitDownstreamReferencePairedABCached(
                        evt, covCache, TimingCalib::DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, 0u);
                    const auto& down = pairedAB.withPS23;

                    const int i0 = static_cast<int>(TimingChannel::VetoNu0);
                    const int i1 = static_cast<int>(TimingChannel::VetoNu1);
                    const double dt0 = (down.valid && evt.channels[i0].valid) ? (evt.channels[i0].tCalNs - down.t0Ns) : kNaN;
                    const double dt1 = (down.valid && evt.channels[i1].valid) ? (evt.channels[i1].tCalNs - down.t0Ns) : kNaN;

                    const auto blindEv = buildBlindStruct(isMC, run, grp.sig.hasReducedCharge, distBCID, longTracks, tk, raw, chg);
                    if (TimingBlinding::isBlindedSRZoneB(
                            blindEv, true, down.valid,
                            evt.channels[i0].valid, dt0,
                            evt.channels[i1].valid, dt1)) {
                        ++rs.nBlinded;
                        return;
                    }

                    const bool isKinSr = TimingBlinding::isKinematicSignalRegion(blindEv);
                    if (isKinSr) {
                        ++rs.nKinSr;
                        if (down.valid && down.nUsed >= 2) ++rs.nKinSrValidT0Down;
                        if (down.passesStationGuard) ++rs.nKinSrPassStationGuard;
                        if (down.postTrimUnwrapAnomaly) ++rs.nKinSrPostTrimUnwrapAnom;
                        if (down.postTrimSuspect16Ns) ++rs.nKinSrPostTrimSuspect16Ns;
                        const int iV20 = static_cast<int>(TimingChannel::Veto20);
                        const int iV21 = static_cast<int>(TimingChannel::Veto21);
                        if (evt.channels[iV20].valid || evt.channels[iV21].valid) ++rs.nKinSrValidVeto2Only;
                    }

                    const bool isClean1Trk =
                        (longTracks == 1) &&
                        std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 30.0 &&
                        tk.leadNLayers >= 6 &&
                        std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                        std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
                        tk.validPos[3];
                    const bool isCrLowPz =
                        (longTracks == 1) &&
                        std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 25.0 && tk.leadPz0GeV < 90.0 &&
                        tk.leadNLayers >= 6 &&
                        std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                        std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
                        tk.validPos[3] && !isKinSr;
                    if (!isClean1Trk && !isCrLowPz) return;

                    auto& ph = slotPers[slot][per];
                    if (!ph.initialized) ph.init(per);

                    // Per-station waveform status audit & Timing single-PMT WaveOverflow rescue counters
                    accumulateStationStatusCounts(rs.stationStatusCounts, raw, tpmts);
                    accumulateStationStatusCounts(ph.stationStatusCounts, raw, tpmts);
                    const int iT01 = static_cast<int>(TimingChannel::Timing01);
                    const int iT23 = static_cast<int>(TimingChannel::Timing23);
                    if (raw[iT01].present && raw[iT01].goodStatus) {
                        ++rs.nTiming01Valid;
                        if (raw[iT01].singlePmtRescued) ++rs.nTiming01Rescued;
                    }
                    if (raw[iT23].present && raw[iT23].goodStatus) {
                        ++rs.nTiming23Valid;
                        if (raw[iT23].singlePmtRescued) ++rs.nTiming23Rescued;
                    }

                    // Timing0..3 PMT difference vs x_Timing profiles (MC loc1-loc0 vs Data wrapLhcClock(bcid1-bcid0))
                    if (tk.validPos[3] && std::abs(tk.x[3]) < 120.0 && std::abs(tk.y[3]) < 120.0) {
                        const bool g0 = TimingCalibrator::isGoodTimingWaveformStatus(tpmts.status[0]);
                        const bool g1 = TimingCalibrator::isGoodTimingWaveformStatus(tpmts.status[1]);
                        const bool g2 = TimingCalibrator::isGoodTimingWaveformStatus(tpmts.status[2]);
                        const bool g3 = TimingCalibrator::isGoodTimingWaveformStatus(tpmts.status[3]);
                        const bool sameDig01 = TimingCalibrator::isDigitizer2Status(tpmts.status[0]) ==
                                               TimingCalibrator::isDigitizer2Status(tpmts.status[1]);
                        const bool sameDig23 = TimingCalibrator::isDigitizer2Status(tpmts.status[2]) ==
                                               TimingCalibrator::isDigitizer2Status(tpmts.status[3]);
                        if (tk.y[3] < -5.0 && g0 && g1 && sameDig01 && tpmts.qRaw[0] > 20.0f && tpmts.qRaw[1] > 20.0f) {
                            if (isMC) {
                                if (std::isfinite(tpmts.loc[0]) && std::isfinite(tpmts.loc[1]) &&
                                    tpmts.loc[0] > 20.0f && tpmts.loc[1] > 20.0f) {
                                    const double diff = static_cast<double>(tpmts.loc[1]) - static_cast<double>(tpmts.loc[0]);
                                    if (std::abs(diff) < 10.0) ph.pTiming01DiffVsX.fill(tk.x[3], diff);
                                }
                            } else if (std::isfinite(tpmts.bcid[0]) && std::isfinite(tpmts.bcid[1])) {
                                const double diff = TimingCalibrator::wrapLhcClock(
                                    static_cast<double>(tpmts.bcid[1]) - static_cast<double>(tpmts.bcid[0]));
                                if (std::abs(diff) < 10.0) ph.pTiming01DiffVsX.fill(tk.x[3], diff);
                            }
                        }
                        if (tk.y[3] > 5.0 && g2 && g3 && sameDig23 && tpmts.qRaw[2] > 20.0f && tpmts.qRaw[3] > 20.0f) {
                            if (isMC) {
                                if (std::isfinite(tpmts.loc[2]) && std::isfinite(tpmts.loc[3]) &&
                                    tpmts.loc[2] > 20.0f && tpmts.loc[3] > 20.0f) {
                                    const double diff = static_cast<double>(tpmts.loc[3]) - static_cast<double>(tpmts.loc[2]);
                                    if (std::abs(diff) < 10.0) ph.pTiming23DiffVsX.fill(tk.x[3], diff);
                                }
                            } else if (std::isfinite(tpmts.bcid[2]) && std::isfinite(tpmts.bcid[3])) {
                                const double diff = TimingCalibrator::wrapLhcClock(
                                    static_cast<double>(tpmts.bcid[3]) - static_cast<double>(tpmts.bcid[2]));
                                if (std::abs(diff) < 10.0) ph.pTiming23DiffVsX.fill(tk.x[3], diff);
                            }
                        }
                    }

                    const bool inVnFid = tk.validPos[0] && std::abs(tk.x[0]) < 120.0 && std::abs(tk.y[0]) < 120.0;

                    // Hardware emulator parallel closure (P1-1, MC only)
                    TimingCalib::EventTimingOutput evtEmu;
                    TimingCalib::DownstreamRefResult downEmu;
                    bool hasEmu = false;
                    if (emulateDataHw && isMC) {
                        int repRun = -1;
                        TimingCalib::McHardwareEmulationOptions emuOpts;
                        emuOpts.applySmearing = applySmearing;
                        emuOpts.applyCommonMode = applyCommonMode;
                        emuOpts.applyDataTofAndTimeWalk = calib->hasTofMaps();
                        emuOpts.applyDig2StatusBit = true;
                        const auto emuRaw = calib->emulateDataHardwareTimingOnMC(
                            run, static_cast<int64_t>(eventID), raw, repRun, emuOpts, eraPolicy);
                        if (repRun > 0) {
                            hasEmu = true;
                            evtEmu = calib->calibrateDataEvent(repRun, emuRaw, calib->hasTofMaps(), true);
                            const std::string perEmu = !evtEmu.resolvedTargetPeriod.empty() ? evtEmu.resolvedTargetPeriod : per;
                            const auto covModelEmu = useDiagCov
                                ? TimingCalib::TimingCovarianceModel::diagonal()
                                : calib->periodCovarianceModel(perEmu);
                            const auto covCacheEmu = TimingCalibrator::buildEventCovarianceCache(evtEmu, covModelEmu);
                            downEmu = TimingCalibrator::fitDownstreamReferenceModeCached(
                                evtEmu, covCacheEmu, TimingCalib::DownstreamMode::Trimmed3Sigma, leadYTrig, &emuRaw,
                                TimingCalibrator::defaultDownstreamMask(), 0u);
                            const bool dirPass = down.valid && down.passesStationGuard && !down.postTrimUnwrapAnomaly;
                            const bool emuPass = downEmu.valid && downEmu.passesStationGuard && !downEmu.postTrimUnwrapAnomaly;
                            if (dirPass) { ++rs.nDirectPass; ++ph.nEmuDirectPass; }
                            if (emuPass) { ++rs.nEmuPass; ++ph.nEmuEmuPass; }
                            if (dirPass && emuPass) ++rs.nEmuBothPass;
                            if (dirPass) {
                                if (downEmu.valid) {
                                    ph.hEmuT0DownRes.fill(downEmu.t0Ns - down.t0Ns);
                                }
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
                                if (std::isfinite(dt0) && std::isfinite(dt0Emu) && dt0 > 1.5) {
                                    ph.hEmuZoneBRes.fill(dt0Emu - dt0);
                                    ph.hEmuZoneBResWide.fill(dt0Emu - dt0);
                                }
                                if (std::isfinite(dt1) && std::isfinite(dt1Emu) && dt1 > 1.5) {
                                    ph.hEmuZoneBRes.fill(dt1Emu - dt1);
                                    ph.hEmuZoneBResWide.fill(dt1Emu - dt1);
                                }
                            }
                        }
                    }

                    // Strictly unblinded CR-LowPz (pz in [25,45), [45,68), [68,90) GeV; NEVER >= 90 GeV or isKinSr!)
                    if (isCrLowPz) {
                        if (!isMC && (!(tk.leadPz0GeV < 90.0) || isKinSr)) {
                            throw std::logic_error("TimingBlinding violation in mc_timing_scanner CR-LowPz!");
                        }
                        const int pBin = (tk.leadPz0GeV < 45.0) ? 0 : ((tk.leadPz0GeV < 68.0) ? 1 : 2);
                        const bool downClean = down.valid && down.passesStationGuard && !down.postTrimUnwrapAnomaly;
                        if (downClean) {
                            ph.hLowPzT0Down[pBin].fill(down.t0Ns);
                            ph.hLowPzT0Down[3].fill(down.t0Ns);
                            if (down.ndof >= 1) {
                                const double c2nd = down.chi2 / static_cast<double>(down.ndof);
                                ph.hLowPzChi2Ndof[pBin].fill(c2nd);
                                ph.hLowPzChi2Ndof[3].fill(c2nd);
                            }
                            if (inVnFid) {
                                const bool v0Ok = evt.channels[i0].valid && std::isfinite(dt0) &&
                                                  std::isfinite(raw[i0].rawCharge) && raw[i0].rawCharge >= 30.0;
                                const bool v1Ok = evt.channels[i1].valid && std::isfinite(dt1) &&
                                                  std::isfinite(raw[i1].rawCharge) && raw[i1].rawCharge >= 30.0;
                                if (v0Ok) {
                                    ph.hLowPzVn0Dt[pBin].fill(dt0);
                                    ph.hLowPzVn0Dt[3].fill(dt0);
                                }
                                if (v1Ok) {
                                    ph.hLowPzVn1Dt[pBin].fill(dt1);
                                    ph.hLowPzVn1Dt[3].fill(dt1);
                                }
                                if (v0Ok && v1Ok) {
                                    const double dt10 = dt1 - dt0;
                                    ph.hLowPzVnDt10[pBin].fill(dt10);
                                    ph.hLowPzVnDt10[3].fill(dt10);
                                    ++ph.lowPzVnJointCounts[0];
                                    if (dt0 > 1.5) ++ph.lowPzVnJointCounts[1];
                                    if (dt1 > 1.5) ++ph.lowPzVnJointCounts[2];
                                    if (dt0 > 1.5 && dt1 > 1.5) ++ph.lowPzVnJointCounts[3];
                                    if (dt0 > 2.5) ++ph.lowPzVnJointCounts[4];
                                    if (dt1 > 2.5) ++ph.lowPzVnJointCounts[5];
                                    if (dt0 > 2.5 && dt1 > 2.5) ++ph.lowPzVnJointCounts[6];
                                }
                                if (exportDctrTree) {
                                    DctrRecord drec;
                                    drec.run = run;
                                    drec.eventID = static_cast<int64_t>(eventID);
                                    drec.t0_down = static_cast<float>(down.t0Ns);
                                    drec.chi2_ndof = (down.ndof >= 1) ? static_cast<float>(down.chi2 / static_cast<double>(down.ndof)) : kNaNF;
                                    drec.split_dt = down.splitValid ? static_cast<float>(down.splitDiffNs) : kNaNF;
                                    drec.vn0_dt = static_cast<float>(dt0);
                                    drec.vn1_dt = static_cast<float>(dt1);
                                    drec.dt10 = (std::isfinite(dt0) && std::isfinite(dt1)) ? static_cast<float>(dt1 - dt0) : kNaNF;
                                    drec.q_vn0 = static_cast<float>(raw[i0].rawCharge);
                                    drec.q_vn1 = static_cast<float>(raw[i1].rawCharge);
                                    drec.r_vn = static_cast<float>(std::hypot(tk.x[0], tk.y[0]));
                                    drec.pz = static_cast<float>(tk.leadPz0GeV);
                                    drec.weight = 1.0f;
                                    drec.is_blinded = 0;
                                    drec.is_kin_sr = 0;
                                    drec.q0_red = chg.vetoNu0ReducedCharge;
                                    drec.q1_red = chg.vetoNu1ReducedCharge;
                                    slotDctr[slot].push_back(drec);
                                }
                            }
                        }
                        if (exportDctrTree && hasEmu && inVnFid &&
                            downEmu.valid && downEmu.passesStationGuard && !downEmu.postTrimUnwrapAnomaly) {
                            const double dt0Emu = evtEmu.channels[i0].valid ? (evtEmu.channels[i0].tCalNs - downEmu.t0Ns) : kNaN;
                            const double dt1Emu = evtEmu.channels[i1].valid ? (evtEmu.channels[i1].tCalNs - downEmu.t0Ns) : kNaN;
                            DctrRecord drec;
                            drec.run = run;
                            drec.eventID = static_cast<int64_t>(eventID);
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
                            drec.weight = 1.0f;
                            drec.is_blinded = 0;
                            drec.is_kin_sr = 0;
                            drec.q0_red = chg.vetoNu0ReducedCharge;
                            drec.q1_red = chg.vetoNu1ReducedCharge;
                            slotDctrEmu[slot].push_back(drec);
                        }
                    }

                    if (!isClean1Trk) return;
                    ++rs.nClean1Trk;

                    const auto speed = TimingCalibrator::fitSpeedAndArrivalCached(
                        evt, covCache, TimingCalibrator::defaultPrimaryMask());

                    if (down.valid) {
                        ph.hT0DownAll.fill(down.t0Ns);
                        ph.hSigmaT0Down.fill(down.sigmaT0Ns);
                        ph.hNDownUsed.fill(static_cast<double>(down.nUsed));
                        ph.hNDownStations.fill(static_cast<double>(down.nStationsUsed));
                        ph.hTrimShiftAll.fill(down.trimShiftNs);
                        if (pairedAB.bothValid) {
                            ph.hPs23AbDt0.fill(pairedAB.deltaT0Ns);
                        }
                        if (down.ndof >= 1) {
                            const double c2nd = down.chi2 / static_cast<double>(down.ndof);
                            ph.hChi2NdofAll.fill(c2nd);
                            if (raw[8].present && raw[9].present &&
                                (raw[8].rawCharge + raw[9].rawCharge > 20.0)) {
                                ph.hChi2NdofShowerSb.fill(c2nd);
                            }
                        }
                    }
                    if (speed.valid) ph.hBeta.fill(speed.beta);

                    // CR-Geom unblinded sideband (full [-4, +4] ns range open in both Data and MC)
                    const bool isCrGeom =
                        std::isfinite(tk.leadRMax) && std::isfinite(tk.leadThetaMrad) &&
                        ((tk.leadRMax >= 95.0 && tk.leadRMax < 130.0) || (tk.leadThetaMrad >= 25.0 && tk.leadThetaMrad < 55.0)) &&
                        tk.validPos[0] && std::abs(tk.x[0]) < 120.0 && std::abs(tk.y[0]) < 120.0;

                    if (isCrGeom && down.valid) {
                        if (down.ndof >= 1) ph.hChi2NdofGeomSb.fill(down.chi2 / static_cast<double>(down.ndof));
                        if (evt.channels[i0].valid && evt.channels[i0].aboveMip) {
                            ph.hVn0DtGeom.fill(dt0);
                            const double s0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, i0);
                            if (std::isfinite(s0) && s0 > 0.0) ph.hVn0PullGeom.fill(dt0 / s0);
                        }
                        if (evt.channels[i1].valid && evt.channels[i1].aboveMip) {
                            ph.hVn1DtGeom.fill(dt1);
                            const double s1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, i1);
                            if (std::isfinite(s1) && s1 > 0.0) ph.hVn1PullGeom.fill(dt1 / s1);
                        }
                    }

                    // Symmetric core CR-Prompt (above MIP VetoNu hits with |dt| <= 1.5 ns in both Data & MC)
                    if (down.valid && inVnFid) {
                        const bool p0Ok = evt.channels[i0].valid && evt.channels[i0].aboveMip && std::abs(dt0) <= 1.5;
                        const bool p1Ok = evt.channels[i1].valid && evt.channels[i1].aboveMip && std::abs(dt1) <= 1.5;
                        if (p0Ok && p1Ok) {
                            ph.hT0DownPrompt.fill(down.t0Ns);
                            ph.hT0DownUntrimmedPrompt.fill(down.t0UntrimmedNs);
                            if (down.splitValid) {
                                ph.hSplitDiffPrompt.fill(down.splitDiffNs);
                                ph.hSplitPullPrompt.fill(down.splitPull);
                            }
                            if (down.ndof >= 1) ph.hChi2NdofPrompt.fill(down.chi2 / static_cast<double>(down.ndof));
                        }
                        if (p0Ok) {
                            ph.hVn0DtPrompt.fill(dt0);
                            const double s0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, i0);
                            if (std::isfinite(s0) && s0 > 0.0) ph.hVn0PullPrompt.fill(dt0 / s0);
                        }
                        if (p1Ok) {
                            ph.hVn1DtPrompt.fill(dt1);
                            const double s1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, i1);
                            if (std::isfinite(s1) && s1 > 0.0) ph.hVn1PullPrompt.fill(dt1 / s1);
                        }
                    }

                    // Downstream LOO residuals across all valid MIP hits (single Schur-complement factorization)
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
                        ph.hLooRes[c].fill(loo.residualNs);
                        if (std::isfinite(loo.sigmaDiffNs) && loo.sigmaDiffNs > 0.0) ph.hLooPull[c].fill(loo.pull);
                    }
                },
                {"run", "eventID", "distanceToCollidingBCID", "longTracks", "_tk", "_raw", "_chg", "_tpmts"});

            totalLoops += df.GetNRuns();
            for (unsigned int s = 0; s < nSlots; ++s) {
                for (const auto& [r, ps] : slotPre[s]) {
                    auto& dst = mergedClosureRuns[r];
                    if (!dst.initialized) dst.init(r, isMC);
                    dst.nTotal += ps.nTotal;
                    dst.nGrlFail += ps.nGrlFail;
                    dst.nNonColliding += ps.nNonColliding;
                }
                for (const auto& [r, sd] : slotRuns[s]) mergedClosureRuns[r].mergeFrom(sd);
                for (const auto& [p, pd] : slotPers[s]) mergedClosurePers[p].mergeFrom(pd);
                mergedDctrRecs.insert(mergedDctrRecs.end(), slotDctr[s].begin(), slotDctr[s].end());
                mergedDctrEmuRecs.insert(mergedDctrEmuRecs.end(), slotDctrEmu[s].begin(), slotDctrEmu[s].end());
            }
        }
    }

    const auto parentDir = std::filesystem::path(outputPath).parent_path();
    if (!parentDir.empty()) std::filesystem::create_directories(parentDir);

    if (mode == "mc-scan") {
        writeMcScanOutput(outputPath, mergedMc, mergedMcRecs,
                          emulateDataHw ? &mergedClosurePers : nullptr,
                          exportDctrTree, dctrOutputPath,
                          exportDctrTree ? &mergedDctrRecs : nullptr,
                          (exportDctrTree && emulateDataHw) ? &mergedDctrEmuRecs : nullptr);
    } else {
        writeClosureOutput(outputPath, mergedClosureRuns, mergedClosurePers,
                           emulateDataHw, exportDctrTree, dctrOutputPath,
                           mergedDctrRecs, mergedDctrEmuRecs);
    }

    const double wallS = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    uint64_t nTot = 0;
    uint64_t totDirPass = 0, totEmuPass = 0, totEmuCmp = 0;
    double totMaxAbsDiff = 0.0;
    if (mode == "mc-scan") {
        for (const auto& [r, d] : mergedMc) nTot += d.nTotal;
        for (const auto& [p, h] : mergedClosurePers) {
            totDirPass += h.nEmuDirectPass;
            totEmuPass += h.nEmuEmuPass;
            totEmuCmp += h.nEmuCompared;
            if (h.maxAbsEmuDiffNs > totMaxAbsDiff) totMaxAbsDiff = h.maxAbsEmuDiffNs;
        }
    } else {
        for (const auto& [r, d] : mergedClosureRuns) {
            nTot += d.nTotal;
            totDirPass += d.nDirectPass;
            totEmuPass += d.nEmuPass;
            totEmuCmp += d.nEmuCompared;
            if (d.maxAbsDiffNs > totMaxAbsDiff) totMaxAbsDiff = d.maxAbsDiffNs;
        }
    }
    INFO("[STAT] mode=", mode, " threads=", threads, " slots=", nSlots,
         " event_loops=", totalLoops, " wall_s=", wallS,
         " n_total=", nTot, " n_mc_recs=", mergedMcRecs.size(),
         " n_dctr_recs=", mergedDctrRecs.size(), " output=", outputPath);
    if (emulateDataHw) {
        INFO("[EMU] n_direct_pass=", totDirPass, " n_emu_pass=", totEmuPass,
             " n_compared=", totEmuCmp, " max_abs_diff_ns=", totMaxAbsDiff);
    }
    return 0;
}
