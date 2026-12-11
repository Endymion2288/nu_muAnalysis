/**
 * Stage 223 Component BDT-2: Compact Tier-2 Full-PHYS Ntuple Pilot Extractor.
 *
 * Extracts raw-PHYS-only features (inputBitsNext, distanceToPreviousColliding,
 * distanceToTrainStart, clockPhase, schema-unified Calo vs CaloLo/Hi, VetoNu
 * pulse shape peak/raw_peak/charge/baseline_rms, nClusters0..3, SpacePoints &
 * lazy SpacePoint_{x,y,z} RMS, TrackSegments, vertex_z/chi2, sublead_pz0,
 * Track_InStation0, Station0-vs-Station1 lead_kink_mrad) keyed by (run, eventID)
 * for exact 1:1 join against Tier-1 s223_events.
 *
 * CRITICAL GUARANTEES:
 *   1. ZERO Cling JIT: Pure TBranch::GetEntry via FlexIntBranch / FlexFloatBranch /
 *      VecBranch<T>, with SpacePoint_{x,y,z} strictly omitted from TTreeCache and
 *      read lazily ONLY on selected unblinded events.
 *   2. STRICT BLINDING FIREWALL BEFORE TIER-2 READS:
 *      Evaluates untouched TimingBlinding::isBlindedSRZoneB on EVERY Data event
 *      with BOTH conservative & calibrated modes AND BOTH (rawQ, redQ) &
 *      (rawQ, -1.0f) (fail-closed logical OR), across primary & no-PS2/3 fits,
 *      BEFORE reading any Tier-2 payload branch.
 *      For Data, skips ALL Kin-SR events and writes ONLY strictly unblinded CRs
 *      (CR-Geom, CR-LowPz, CR-EdgeVN, NonColl). Hard std::logic_error throw on
 *      any violation; logs blinding_leaked_data: 0 and n_kin_sr_data_saved: 0.
 *   3. Full schema robustness across 2022..2026 Data, FLUKA mc22/mc24, GENIE mc24,
 *      and Cosmic: handles Calo vs CaloLo/Hi (with kScale03Over01 probe),
 *      VetoSt10/20/21 vs Veto10/20/21, _time vs _localtime, polymorphic
 *      Track_nLayers & Track_InStation0, and missing optional branches.
 */

#include "ConfigUtils.h"
#include "GRLUtils.h"
#include "ScannerIoUtils.h"
#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"
#include "TwoStagePhysReader.h"
#include "UnifiedConsumers.h"

#include <TFile.h>
#include <TH1.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <glob.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using json = nlohmann::json;
using TimingCalib::DownstreamMode;
using TimingCalib::TimingCalibrator;
using TimingCalib::TimingChannel;
using TimingCalib::kNumChannels;
using UnifiedTiming::EventChargesAux;
using UnifiedTiming::FlexFloatBranch;
using UnifiedTiming::FlexIntBranch;
using UnifiedTiming::RawInputArray;
using UnifiedTiming::Stage2RawScint;
using UnifiedTiming::TrackSummary;
using UnifiedTiming::VecBranch;
using UnifiedTiming::canonicalPeriodForDataRun;
using UnifiedTiming::computeConservativeRawDelayMax;
using UnifiedTiming::deterministicUniform01;
using UnifiedTiming::inCaloNuPMTExact;
using UnifiedTiming::isGenieCaloNuRun;
using UnifiedTiming::kCaloFitInvalidMask;
using UnifiedTiming::kChargeRef01LG;
using UnifiedTiming::kChargeRef03LG;
using UnifiedTiming::kMaskDownA;
using UnifiedTiming::kMaskDownBNoPS23;
using UnifiedTiming::kMaskDownNoPS23;
using UnifiedTiming::kMaskDownWithPS23;
using UnifiedTiming::kNaN;
using UnifiedTiming::kNaNF;
using UnifiedTiming::kScale03Over01;
using UnifiedTiming::kWaveInvalidMask;
using UnifiedTiming::populateBlindStructFailClosed;
using UnifiedTiming::sanitizeSentinel;

enum S223Region : int8_t {
    REG_NONE = 0,
    REG_KIN_SR = 1,
    REG_CR_GEOM_OUTER = 2,
    REG_CR_GEOM_HITHETA = 3,
    REG_CR_EDGE_VN = 4,
    REG_NONCOLL_B1 = 5,
    REG_NONCOLL_UNP = 6,
    REG_NONCOLL_EMP = 7,
    REG_CR_LOWPZ = 8,
    REG_RELAXED_SR_ONLY = 9,
    REG_COSMIC = 10,
};

int8_t periodNameToId(const std::string& p) noexcept {
    if (p == "2022") return 0;
    if (p == "2023") return 1;
    if (p == "2024_preCaloNu") return 2;
    if (p == "2024_CaloNu") return 3;
    if (p == "2024_postCaloNu") return 4;
    if (p == "2025") return 5;
    if (p == "2026") return 6;
    return -1;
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
        throw std::runtime_error("Cannot open input list file: " + path);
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

struct ManifestMeta {
    std::unordered_set<int> brokenPsP0013Runs;
    std::unordered_set<int> deadVetoNuHvRuns = {20667, 20668, 20675, 20677};
    json manifestJson;
    bool loaded{false};
};

ManifestMeta loadManifestMeta(const std::string& path) {
    ManifestMeta m;
    if (path.empty() || !std::filesystem::exists(path)) return m;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open manifest JSON: " + path);
    }
    m.manifestJson = json::parse(ifs);
    m.loaded = true;
    if (m.manifestJson.contains("runs")) {
        for (auto it = m.manifestJson.at("runs").begin(); it != m.manifestJson.at("runs").end(); ++it) {
            const int r = std::stoi(it.key());
            const auto& v = it.value();
            if (v.value("broken_ps_p0013", false)) m.brokenPsP0013Runs.insert(r);
            if (v.value("dead_vetonu_hv", false)) m.deadVetoNuHvRuns.insert(r);
        }
    }
    return m;
}

std::unordered_set<int> loadCalibratedDataRuns(const std::string& calibDir) {
    std::unordered_set<int> runs;
    const std::string p = (std::filesystem::path(calibDir) / "ref_offsets_run3.json").string();
    if (!std::filesystem::exists(p)) return runs;
    std::ifstream ifs(p);
    if (!ifs.is_open()) return runs;
    const json j = json::parse(ifs);
    if (j.contains("runs")) {
        for (auto it = j.at("runs").begin(); it != j.at("runs").end(); ++it) {
            runs.insert(std::stoi(it.key()));
        }
    }
    return runs;
}

// Output row for s223_tier2 TTree (exact §3.2 schema, keyed by (run, eventID))
struct S223Tier2Row {
    // Identity & Join
    Int_t run{0};
    Long64_t eventID{0};
    Char_t sample_id{0};
    Char_t period_id{-1};
    Char_t region{0};
    Float_t pilot_weight{1.0f};

    // BCID / Hardware Pileup
    Int_t inputBitsNext{-1};
    Int_t distanceToPreviousColliding{-9999};
    Int_t distanceToTrainStart{-9999};
    Float_t clockPhase{kNaNF};

    // Unified Calorimeter (GeV)
    Float_t calo_e_em_unified{kNaNF};
    Float_t calo_e_dep_unified{kNaNF};
    Char_t calo_n_ovf{0};
    Char_t calo_hi_used{0};

    // VetoNu Pulse Shape
    Float_t vn0_charge_fit{kNaNF}, vn1_charge_fit{kNaNF};
    Float_t vn0_peak{kNaNF}, vn1_peak{kNaNF};
    Float_t vn0_raw_peak{kNaNF}, vn1_raw_peak{kNaNF};
    Float_t vn0_baseline_rms{kNaNF}, vn1_baseline_rms{kNaNF};
    Float_t vn0_peak_over_qraw{kNaNF}, vn1_peak_over_qraw{kNaNF};

    // Upstream Tracker, SpacePoints, Vertex & Multi-Track
    Int_t nClusters0{-1}, nClusters1{-1}, nClusters2{-1}, nClusters3{-1};
    Float_t nClus0_over_1{kNaNF};
    Int_t SpacePoints{-1};
    Float_t sp_rms_x{kNaNF}, sp_rms_y{kNaNF}, sp_rms_z{kNaNF};
    Int_t TrackSegments{-1};
    Float_t vertex_z{kNaNF}, vertex_chi2{kNaNF};
    Bool_t vertex_valid{false};
    Int_t n_long_tracks{0};
    Float_t sublead_pz0_gev{kNaNF};
    Int_t lead_in_station0{-1};
    Float_t lead_kink_mrad{kNaNF};
};

void attachS223Tier2Branches(TTree* t, S223Tier2Row& r) {
    t->Branch("run", &r.run, "run/I");
    t->Branch("eventID", &r.eventID, "eventID/L");
    t->Branch("sample_id", &r.sample_id, "sample_id/B");
    t->Branch("period_id", &r.period_id, "period_id/B");
    t->Branch("region", &r.region, "region/B");
    t->Branch("pilot_weight", &r.pilot_weight, "pilot_weight/F");

    t->Branch("inputBitsNext", &r.inputBitsNext, "inputBitsNext/I");
    t->Branch("distanceToPreviousColliding", &r.distanceToPreviousColliding, "distanceToPreviousColliding/I");
    t->Branch("distanceToTrainStart", &r.distanceToTrainStart, "distanceToTrainStart/I");
    t->Branch("clockPhase", &r.clockPhase, "clockPhase/F");

    t->Branch("calo_e_em_unified", &r.calo_e_em_unified, "calo_e_em_unified/F");
    t->Branch("calo_e_dep_unified", &r.calo_e_dep_unified, "calo_e_dep_unified/F");
    t->Branch("calo_n_ovf", &r.calo_n_ovf, "calo_n_ovf/B");
    t->Branch("calo_hi_used", &r.calo_hi_used, "calo_hi_used/B");

    t->Branch("vn0_charge_fit", &r.vn0_charge_fit, "vn0_charge_fit/F");
    t->Branch("vn1_charge_fit", &r.vn1_charge_fit, "vn1_charge_fit/F");
    t->Branch("vn0_peak", &r.vn0_peak, "vn0_peak/F");
    t->Branch("vn1_peak", &r.vn1_peak, "vn1_peak/F");
    t->Branch("vn0_raw_peak", &r.vn0_raw_peak, "vn0_raw_peak/F");
    t->Branch("vn1_raw_peak", &r.vn1_raw_peak, "vn1_raw_peak/F");
    t->Branch("vn0_baseline_rms", &r.vn0_baseline_rms, "vn0_baseline_rms/F");
    t->Branch("vn1_baseline_rms", &r.vn1_baseline_rms, "vn1_baseline_rms/F");
    t->Branch("vn0_peak_over_qraw", &r.vn0_peak_over_qraw, "vn0_peak_over_qraw/F");
    t->Branch("vn1_peak_over_qraw", &r.vn1_peak_over_qraw, "vn1_peak_over_qraw/F");

    t->Branch("nClusters0", &r.nClusters0, "nClusters0/I");
    t->Branch("nClusters1", &r.nClusters1, "nClusters1/I");
    t->Branch("nClusters2", &r.nClusters2, "nClusters2/I");
    t->Branch("nClusters3", &r.nClusters3, "nClusters3/I");
    t->Branch("nClus0_over_1", &r.nClus0_over_1, "nClus0_over_1/F");
    t->Branch("SpacePoints", &r.SpacePoints, "SpacePoints/I");
    t->Branch("sp_rms_x", &r.sp_rms_x, "sp_rms_x/F");
    t->Branch("sp_rms_y", &r.sp_rms_y, "sp_rms_y/F");
    t->Branch("sp_rms_z", &r.sp_rms_z, "sp_rms_z/F");
    t->Branch("TrackSegments", &r.TrackSegments, "TrackSegments/I");
    t->Branch("vertex_z", &r.vertex_z, "vertex_z/F");
    t->Branch("vertex_chi2", &r.vertex_chi2, "vertex_chi2/F");
    t->Branch("vertex_valid", &r.vertex_valid, "vertex_valid/O");
    t->Branch("n_long_tracks", &r.n_long_tracks, "n_long_tracks/I");
    t->Branch("sublead_pz0_gev", &r.sublead_pz0_gev, "sublead_pz0_gev/F");
    t->Branch("lead_in_station0", &r.lead_in_station0, "lead_in_station0/I");
    t->Branch("lead_kink_mrad", &r.lead_kink_mrad, "lead_kink_mrad/F");
}

struct Tier2SchemaCaps {
    bool hasVetoSt{false};
    bool hasTimeNotLocaltime{false};
    bool hasNativeVeto11{false};
    bool hasPreshower23{false};
    bool hasMuon{false};
    bool hasBcidTrig{false};
    bool hasReducedCharge{false};
    bool hasInboundB1{false};
    bool hasUnpairedB1{false};
    bool hasUnpairedB2{false};
    bool hasTruthDecZ{false};
    bool hasCaloSingle{false};
    bool hasCaloDual{false};
    bool nLayersIsUnsigned{true};
    bool inStation0IsUnsigned{true};
    double caloLgScale{1.0};
};

// Pure TBranch::GetEntry three-stage reader for Tier-2 PHYS pilot (ZERO Cling JIT)
class Tier2PhysReader {
public:
    Tier2PhysReader() = default;
    ~Tier2PhysReader() { close(); }

    Tier2PhysReader(const Tier2PhysReader&) = delete;
    Tier2PhysReader& operator=(const Tier2PhysReader&) = delete;

    void open(const std::string& fpath,
              bool isMC,
              bool isGenie,
              Long64_t firstEntry = 0,
              Long64_t lastEntry = -1,
              Long64_t cacheBytes = ScannerIo::kDefaultTreeCacheBytes) {
        close();
        const std::string openPath = ScannerIo::normalizeEosToXrootd(fpath);
        m_file.reset(TFile::Open(openPath.c_str(), "READ"));
        if (!m_file || m_file->IsZombie()) {
            throw std::runtime_error("Tier2PhysReader cannot open ROOT file: " + fpath);
        }
        m_tree = m_file->Get<TTree>("nt");
        if (!m_tree) {
            throw std::runtime_error("Tier2PhysReader missing 'nt' tree in: " + fpath);
        }
        m_nEntries = m_tree->GetEntries();
        if (m_nEntries <= 0) return;

        const auto probe = ScannerIo::probeSchemaFast(
            m_tree, {"Track_nLayers", "Track_InStation0"});
        m_caps = Tier2SchemaCaps{};
        m_caps.hasVetoSt = probe.has("VetoSt10_raw_charge");
        m_caps.hasTimeNotLocaltime = !probe.has("VetoNu0_localtime") && probe.has("VetoNu0_time");
        m_caps.hasNativeVeto11 = probe.has("Veto11_raw_charge") || probe.has("VetoSt11_raw_charge");
        m_caps.hasPreshower23 = probe.has("Preshower2_raw_charge") && probe.has("Preshower3_raw_charge");
        m_caps.hasMuon = probe.has("Muon0_raw_charge") && probe.has("Muon1_raw_charge") &&
                         probe.has("Track_X_atMuon1") && probe.has("Track_X_atMuon2");
        m_caps.hasBcidTrig = probe.has("VetoNu0_bcidtime") && probe.has("VetoNu0_triggertime");
        m_caps.hasReducedCharge = probe.has("VetoNu0_reduced_charge") && probe.has("VetoNu1_reduced_charge");
        m_caps.hasInboundB1 = probe.has("distanceToInboundB1");
        m_caps.hasUnpairedB1 = probe.has("distanceToUnpairedB1");
        m_caps.hasUnpairedB2 = probe.has("distanceToUnpairedB2");
        m_caps.hasTruthDecZ = isGenie && probe.has("truth_dec_z");
        m_caps.hasCaloDual = probe.has("CaloLo0_E_EM") && probe.has("CaloHi0_E_EM");
        m_caps.hasCaloSingle = !m_caps.hasCaloDual && probe.has("Calo0_E_EM");
        m_caps.nLayersIsUnsigned = ScannerIo::isUnsignedTypeName(
            probe.typeOf("Track_nLayers", "vector<unsigned int>"));
        m_caps.inStation0IsUnsigned = ScannerIo::isUnsignedTypeName(
            probe.typeOf("Track_InStation0", "vector<unsigned int>"));

        // Detect Calo WAVE-Calibration-01-LG vs 03-LG scaling (matching TwoStagePhysReader.h:556-589)
        const std::string calProbePfx = m_caps.hasCaloDual ? "CaloLo0" : (m_caps.hasCaloSingle ? "Calo0" : "");
        if (!calProbePfx.empty() && probe.has(calProbePfx + "_charge") &&
            probe.has(calProbePfx + "_E_EM") && probe.has(calProbePfx + "_status")) {
            const int firstRunVal = ScannerIo::readFirstPositiveRunFast(m_tree, 2048);
            FlexFloatBranch brQ, brE;
            FlexIntBranch brS;
            brQ.bind(m_tree, calProbePfx + "_charge");
            brE.bind(m_tree, calProbePfx + "_E_EM");
            brS.bind(m_tree, calProbePfx + "_status");
            bool detected = false;
            const Long64_t nChk = std::min<Long64_t>(m_nEntries, 1500);
            const double r01 = 330.0 / kChargeRef01LG;
            const double r03 = 330.0 / kChargeRef03LG;
            for (Long64_t i = 0; i < nChk; ++i) {
                if (!brS.getEntry(i) || brS.asI32(-1) != 0) continue;
                if (!brQ.getEntry(i) || !brE.getEntry(i)) continue;
                const double qVal = brQ.asDouble(0.0);
                const double eVal = brE.asDouble(0.0);
                if (std::isfinite(qVal) && std::isfinite(eVal) && std::abs(qVal) > 1.0) {
                    const double ratio = eVal / qVal;
                    if (std::abs(ratio - r01) / r01 < 1e-4) {
                        m_caps.caloLgScale = 1.0;
                        detected = true;
                        break;
                    } else if (std::abs(ratio - r03) / r03 < 1e-4) {
                        m_caps.caloLgScale = kScale03Over01;
                        detected = true;
                        break;
                    }
                }
            }
            m_tree->ResetBranchAddresses();
            if (!detected && isGenie) {
                m_caps.caloLgScale = (firstRunVal >= 200080 && firstRunVal <= 200090) ? 1.0 : kScale03Over01;
            }
        }

        // Disable all branches; enable strictly required Stage-1, Stage-2, and lazy Stage-3 branches
        m_tree->SetBranchStatus("*", 0);
        std::vector<std::string> cachedBranches;
        cachedBranches.reserve(160);

        auto enableAndCache = [&](const std::string& bname, bool addToCache) -> bool {
            if (!m_tree->GetBranch(bname.c_str())) return false;
            m_tree->SetBranchStatus(bname.c_str(), 1);
            if (addToCache) cachedBranches.push_back(bname);
            return true;
        };
        auto bindInt = [&](FlexIntBranch& br, const std::string& bname, bool addToCache) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };
        auto bindFlt = [&](FlexFloatBranch& br, const std::string& bname, bool addToCache) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };
        auto bindVecD = [&](VecBranch<double>& br, const std::string& bname, bool addToCache) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };
        auto bindVecI = [&](VecBranch<int>& br, const std::string& bname, bool addToCache) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };
        auto bindVecU = [&](VecBranch<unsigned int>& br, const std::string& bname, bool addToCache) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };

        // ── Stage-1 PREWHERE scalars (cached) ─────────────────────────────────
        bindInt(m_brRun, "run", true);
        bindInt(m_brEventID, "eventID", true);
        if (!isMC) bindInt(m_brEventTime, "eventTime", true);
        bindInt(m_brDistColl, "distanceToCollidingBCID", true);
        if (m_caps.hasInboundB1) bindInt(m_brDistInB1, "distanceToInboundB1", true);
        if (m_caps.hasUnpairedB1) bindInt(m_brDistUnpB1, "distanceToUnpairedB1", true);
        if (m_caps.hasUnpairedB2) bindInt(m_brDistUnpB2, "distanceToUnpairedB2", true);
        bindInt(m_brInputBits, "inputBits", true);
        bindInt(m_brLongTracks, "longTracks", true);
        if (m_caps.hasTruthDecZ) bindVecD(m_brTruthDecZ, "truth_dec_z", true);

        // ── Stage-2 Core Track + 16-PMT Scintillator branches (cached) ────────
        bindVecD(m_brTrkPz0, "Track_pz0", true);
        bindVecD(m_brTrkP0, "Track_p0", true);
        bindVecD(m_brTrkPx0, "Track_px0", true);
        bindVecD(m_brTrkPy0, "Track_py0", true);
        if (m_caps.nLayersIsUnsigned) bindVecU(m_brTrkNLayersU, "Track_nLayers", true);
        else                          bindVecI(m_brTrkNLayersI, "Track_nLayers", true);
        bindVecD(m_brTrkNDof, "Track_nDoF", true);
        bindVecD(m_brTrkChi2, "Track_Chi2", true);
        bindVecD(m_brTrkRMax, "Track_r_atMaxRadius", true);

        constexpr std::array<const char*, 8> kPlaneSuf = {{
            "VetoNu", "VetoStation1", "VetoStation2", "Trig",
            "Preshower1", "Preshower2", "Muon1", "Muon2"
        }};
        for (int p = 0; p < 8; ++p) {
            bindVecD(m_brTrkX[p], std::string("Track_X_at") + kPlaneSuf[p], true);
            bindVecD(m_brTrkY[p], std::string("Track_Y_at") + kPlaneSuf[p], true);
        }

        const std::string vPfx = m_caps.hasVetoSt ? "VetoSt" : "Veto";
        const std::string timeSuf = m_caps.hasTimeNotLocaltime ? "_time" : "_localtime";
        const std::array<std::string, 16> pmtPfxs = {{
            "VetoNu0", "VetoNu1",
            vPfx + "10", vPfx + "11",
            vPfx + "20", vPfx + "21",
            "Timing0", "Timing1", "Timing2", "Timing3",
            "Preshower0", "Preshower1", "Preshower2", "Preshower3",
            "Muon0", "Muon1"
        }};
        for (int i = 0; i < 16; ++i) {
            const std::string& p = pmtPfxs[i];
            bindInt(m_brPmtStatus[i], p + "_status", true);
            if (m_caps.hasBcidTrig) {
                bindFlt(m_brPmtBcid[i], p + "_bcidtime", true);
                bindFlt(m_brPmtTrig[i], p + "_triggertime", true);
            }
            bindFlt(m_brPmtLoc[i], p + timeSuf, true);
            bindFlt(m_brPmtRawQ[i], p + "_raw_charge", true);
            bindFlt(m_brPmtWidth[i], p + "_width", true);
            bindFlt(m_brPmtChg[i], p + "_charge", true);
        }
        if (m_caps.hasReducedCharge) {
            bindFlt(m_brVn0RedQ, "VetoNu0_reduced_charge", true);
            bindFlt(m_brVn1RedQ, "VetoNu1_reduced_charge", true);
        }

        // ── Stage-3 Lazy Tier-2 Payload branches (strictly NOT in TTreeCache!) ─
        // Read ONLY AFTER passing blinding firewall and CR/MC selection!
        bindInt(m_brInputBitsNext, "inputBitsNext", false);
        bindInt(m_brDistPrevColl, "distanceToPreviousColliding", false);
        bindInt(m_brDistTrainStart, "distanceToTrainStart", false);
        bindFlt(m_brClockPhase, "clockPhase", false);

        if (m_caps.hasCaloSingle) {
            for (int c = 0; c < 4; ++c) {
                const std::string cp = "Calo" + std::to_string(c);
                bindFlt(m_brCaloEEm[c], cp + "_E_EM", false);
                bindFlt(m_brCaloEDep[c], cp + "_E_dep", false);
                bindInt(m_brCaloSt[c], cp + "_status", false);
            }
        } else if (m_caps.hasCaloDual) {
            for (int c = 0; c < 4; ++c) {
                const std::string lo = "CaloLo" + std::to_string(c);
                const std::string hi = "CaloHi" + std::to_string(c);
                bindFlt(m_brCaloEEm[c], lo + "_E_EM", false);
                bindFlt(m_brCaloEDep[c], lo + "_E_dep", false);
                bindInt(m_brCaloSt[c], lo + "_status", false);
                bindFlt(m_brCaloHiEEm[c], hi + "_E_EM", false);
                bindFlt(m_brCaloHiEDep[c], hi + "_E_dep", false);
                bindInt(m_brCaloHiSt[c], hi + "_status", false);
            }
        }

        for (int l = 0; l < 2; ++l) {
            const std::string vp = "VetoNu" + std::to_string(l);
            bindFlt(m_brVnPeak[l], vp + "_peak", false);
            bindFlt(m_brVnRawPeak[l], vp + "_raw_peak", false);
            bindFlt(m_brVnBaseRms[l], vp + "_baseline_rms", false);
        }

        for (int c = 0; c < 4; ++c) {
            bindInt(m_brNClust[c], "nClusters" + std::to_string(c), false);
        }
        bindInt(m_brSpacePoints, "SpacePoints", false);
        bindInt(m_brTrackSegments, "TrackSegments", false);
        bindFlt(m_brVtxZ, "vertex_z", false);
        bindFlt(m_brVtxChi2, "vertex_chi2", false);
        if (m_caps.inStation0IsUnsigned) bindVecU(m_brTrkInSt0U, "Track_InStation0", false);
        else                             bindVecI(m_brTrkInSt0I, "Track_InStation0", false);
        bindVecD(m_brTrkPx1, "Track_px1", false);
        bindVecD(m_brTrkPy1, "Track_py1", false);
        bindVecD(m_brTrkPz1, "Track_pz1", false);

        // SpacePoint_{x,y,z} strictly omitted from TTreeCache (lazy read only on selected rows!)
        bindVecD(m_brSpX, "SpacePoint_x", false);
        bindVecD(m_brSpY, "SpacePoint_y", false);
        bindVecD(m_brSpZ, "SpacePoint_z", false);

        const Long64_t lo = std::max<Long64_t>(0, firstEntry);
        const Long64_t hi = (lastEntry >= 0 && lastEntry < m_nEntries) ? lastEntry : m_nEntries;
        ScannerIo::configureTreeCache(m_tree, cachedBranches, cacheBytes);
        if (lo < hi) {
            m_tree->SetCacheEntryRange(lo, hi - 1);
        }
    }

    void close() {
        m_brRun.reset(); m_brEventID.reset(); m_brEventTime.reset();
        m_brDistColl.reset(); m_brDistInB1.reset(); m_brDistUnpB1.reset(); m_brDistUnpB2.reset();
        m_brInputBits.reset(); m_brLongTracks.reset();
        m_brTruthDecZ.reset();
        m_brTrkPz0.reset(); m_brTrkP0.reset(); m_brTrkPx0.reset(); m_brTrkPy0.reset();
        m_brTrkNLayersU.reset(); m_brTrkNLayersI.reset();
        m_brTrkNDof.reset(); m_brTrkChi2.reset(); m_brTrkRMax.reset();
        for (int p = 0; p < 8; ++p) { m_brTrkX[p].reset(); m_brTrkY[p].reset(); }
        for (int i = 0; i < 16; ++i) {
            m_brPmtStatus[i].reset(); m_brPmtBcid[i].reset(); m_brPmtTrig[i].reset();
            m_brPmtLoc[i].reset(); m_brPmtRawQ[i].reset(); m_brPmtWidth[i].reset(); m_brPmtChg[i].reset();
        }
        m_brVn0RedQ.reset(); m_brVn1RedQ.reset();
        m_brInputBitsNext.reset(); m_brDistPrevColl.reset(); m_brDistTrainStart.reset(); m_brClockPhase.reset();
        for (int c = 0; c < 4; ++c) {
            m_brCaloEEm[c].reset(); m_brCaloEDep[c].reset(); m_brCaloSt[c].reset();
            m_brCaloHiEEm[c].reset(); m_brCaloHiEDep[c].reset(); m_brCaloHiSt[c].reset();
            m_brNClust[c].reset();
        }
        for (int l = 0; l < 2; ++l) {
            m_brVnPeak[l].reset(); m_brVnRawPeak[l].reset(); m_brVnBaseRms[l].reset();
        }
        m_brSpacePoints.reset(); m_brTrackSegments.reset();
        m_brVtxZ.reset(); m_brVtxChi2.reset();
        m_brTrkInSt0U.reset(); m_brTrkInSt0I.reset();
        m_brTrkPx1.reset(); m_brTrkPy1.reset(); m_brTrkPz1.reset();
        m_brSpX.reset(); m_brSpY.reset(); m_brSpZ.reset();
        if (m_tree) {
            m_tree->ResetBranchAddresses();
            m_tree = nullptr;
        }
        m_file.reset();
        m_nEntries = 0;
    }

    Long64_t numEntries() const noexcept { return m_nEntries; }
    const Tier2SchemaCaps& caps() const noexcept { return m_caps; }

    struct Stage1Out {
        int32_t run{0};
        uint64_t eventID_u64{0ull};
        int64_t eventTime{0ll};
        int32_t distColl{0};
        int32_t distInB1{-9999};
        int32_t distUnpB1{-9999};
        int32_t distUnpB2{-9999};
        int32_t inputBits{0};
        int32_t longTracks{0};
        bool genieCaloNuVeto{false};
    };

    void readStage1(Long64_t entry, bool isGenie, Stage1Out& out) {
        m_brRun.getEntry(entry);
        m_brEventID.getEntry(entry);
        if (m_brEventTime.bound()) m_brEventTime.getEntry(entry);
        if (m_brDistColl.bound()) m_brDistColl.getEntry(entry);
        if (m_brDistInB1.bound()) m_brDistInB1.getEntry(entry);
        if (m_brDistUnpB1.bound()) m_brDistUnpB1.getEntry(entry);
        if (m_brDistUnpB2.bound()) m_brDistUnpB2.getEntry(entry);
        if (m_brInputBits.bound()) m_brInputBits.getEntry(entry);
        if (m_brLongTracks.bound()) m_brLongTracks.getEntry(entry);

        out.run = m_brRun.asI32(0);
        out.eventID_u64 = m_brEventID.asEventIdU64(0ull);
        out.eventTime = m_brEventTime.asI64(0ll);
        out.distColl = m_brDistColl.asI32(0);
        out.distInB1 = m_brDistInB1.asI32(-9999);
        out.distUnpB1 = m_brDistUnpB1.asI32(-9999);
        out.distUnpB2 = m_brDistUnpB2.asI32(-9999);
        out.inputBits = m_brInputBits.asI32(0);
        out.longTracks = m_brLongTracks.asI32(0);
        out.genieCaloNuVeto = false;

        if (isGenie && m_brTruthDecZ.bound() && isGenieCaloNuRun(out.run)) {
            const auto* dz = m_brTruthDecZ.getEntry(entry);
            if (dz && !dz->empty() && inCaloNuPMTExact((*dz)[0])) {
                out.genieCaloNuVeto = true;
            }
        }
    }

    void readStage2Core(Long64_t entry,
                        bool isGenie,
                        TrackSummary& tk,
                        double& subleadPz0GeV,
                        Stage2RawScint& sc) {
        tk = TrackSummary{};
        tk.x.fill(kNaN);
        tk.y.fill(kNaN);
        subleadPz0GeV = kNaN;

        const auto* pz0 = m_brTrkPz0.getEntry(entry);
        const auto* p0 = m_brTrkP0.getEntry(entry);
        const auto* px0 = m_brTrkPx0.getEntry(entry);
        const auto* py0 = m_brTrkPy0.getEntry(entry);
        const auto* nlU = m_caps.nLayersIsUnsigned ? m_brTrkNLayersU.getEntry(entry) : nullptr;
        const auto* nlI = m_caps.nLayersIsUnsigned ? nullptr : m_brTrkNLayersI.getEntry(entry);
        const auto* ndof = m_brTrkNDof.getEntry(entry);
        const auto* chi2 = m_brTrkChi2.getEntry(entry);
        const auto* rmax = m_brTrkRMax.getEntry(entry);
        std::array<const std::vector<double>*, 8> tx{}, ty{};
        for (int p = 0; p < 8; ++p) {
            tx[p] = m_brTrkX[p].getEntry(entry);
            ty[p] = m_brTrkY[p].getEntry(entry);
        }

        if (pz0 && !pz0->empty()) {
            const int n = static_cast<int>(pz0->size());
            tk.nTracks = n;
            int i0 = 0;
            int i1 = -1;
            for (int i = 1; i < n; ++i) {
                if ((*pz0)[static_cast<size_t>(i)] > (*pz0)[static_cast<size_t>(i0)]) {
                    i1 = i0;
                    i0 = i;
                } else if (i1 < 0 || (*pz0)[static_cast<size_t>(i)] > (*pz0)[static_cast<size_t>(i1)]) {
                    i1 = i;
                }
            }
            tk.leadIdx = i0;
            if (i1 >= 0) {
                const double sPz = (*pz0)[static_cast<size_t>(i1)];
                subleadPz0GeV = std::isfinite(sPz) ? (sPz * 1e-3) : kNaN;
            }
            auto atD = [](const std::vector<double>* vec, int idx, bool san) -> double {
                if (!vec || idx < 0 || static_cast<size_t>(idx) >= vec->size()) return kNaN;
                const double val = (*vec)[static_cast<size_t>(idx)];
                return san ? sanitizeSentinel(val) : val;
            };
            tk.leadPz0GeV = atD(pz0, i0, isGenie) * 1e-3;
            tk.leadP0GeV = atD(p0, i0, isGenie) * 1e-3;
            tk.leadPx0GeV = atD(px0, i0, isGenie) * 1e-3;
            tk.leadPy0GeV = atD(py0, i0, isGenie) * 1e-3;
            if (std::isfinite(tk.leadPz0GeV) && std::isfinite(tk.leadPx0GeV) && std::isfinite(tk.leadPy0GeV)) {
                tk.leadThetaMrad = std::atan2(std::hypot(tk.leadPx0GeV, tk.leadPy0GeV), tk.leadPz0GeV) * 1000.0;
            }
            if (m_caps.nLayersIsUnsigned) {
                tk.leadNLayers = (nlU && static_cast<size_t>(i0) < nlU->size())
                    ? static_cast<uint32_t>((*nlU)[static_cast<size_t>(i0)]) : 0u;
            } else {
                tk.leadNLayers = (nlI && static_cast<size_t>(i0) < nlI->size())
                    ? static_cast<uint32_t>((*nlI)[static_cast<size_t>(i0)]) : 0u;
            }
            tk.leadNDoF = atD(ndof, i0, false);
            const double c2 = atD(chi2, i0, false);
            tk.leadChi2NDF = (std::isfinite(c2) && tk.leadNDoF > 0.0) ? (c2 / tk.leadNDoF) : kNaN;
            tk.leadRMax = atD(rmax, i0, false);
            for (int p = 0; p < 8; ++p) {
                if (tx[p] && ty[p] &&
                    static_cast<size_t>(i0) < tx[p]->size() &&
                    static_cast<size_t>(i0) < ty[p]->size()) {
                    const double xx = (*tx[p])[static_cast<size_t>(i0)];
                    const double yy = (*ty[p])[static_cast<size_t>(i0)];
                    if (std::isfinite(xx) && std::isfinite(yy) && std::abs(xx) < 1000.0 && std::abs(yy) < 1000.0) {
                        tk.x[p] = xx;
                        tk.y[p] = yy;
                        tk.validPos[p] = true;
                    }
                }
            }
        }

        for (int i = 0; i < 16; ++i) {
            if (m_brPmtStatus[i].bound()) m_brPmtStatus[i].getEntry(entry);
            if (m_brPmtBcid[i].bound()) m_brPmtBcid[i].getEntry(entry);
            if (m_brPmtTrig[i].bound()) m_brPmtTrig[i].getEntry(entry);
            if (m_brPmtLoc[i].bound()) m_brPmtLoc[i].getEntry(entry);
            if (m_brPmtRawQ[i].bound()) m_brPmtRawQ[i].getEntry(entry);
            if (m_brPmtWidth[i].bound()) m_brPmtWidth[i].getEntry(entry);
            if (m_brPmtChg[i].bound()) m_brPmtChg[i].getEntry(entry);

            sc.status[i] = m_brPmtStatus[i].asI32(-1);
            sc.bcidTime[i] = m_brPmtBcid[i].asFloat(0.0f);
            sc.trigTime[i] = m_brPmtTrig[i].asFloat(0.0f);
            sc.locTime[i] = m_brPmtLoc[i].asFloat(0.0f);
            sc.rawCharge[i] = m_brPmtRawQ[i].asFloat(0.0f);
            sc.width[i] = m_brPmtWidth[i].asFloat(0.0f);
            sc.charge[i] = m_brPmtChg[i].asFloat(0.0f);
        }
        if (m_caps.hasReducedCharge) {
            m_brVn0RedQ.getEntry(entry);
            m_brVn1RedQ.getEntry(entry);
            sc.vn0RedCharge = m_brVn0RedQ.asFloat(-1.0f);
            sc.vn1RedCharge = m_brVn1RedQ.asFloat(-1.0f);
        } else {
            sc.vn0RedCharge = -1.0f;
            sc.vn1RedCharge = -1.0f;
        }
    }

    // Stage-3 Lazy Tier-2 Payload read — ONLY called on strictly unblinded, selected events!
    void readStage3Tier2Payload(Long64_t entry,
                                const TrackSummary& tk,
                                const Stage2RawScint& sc,
                                S223Tier2Row& row) {
        // 1) BCID / Hardware pileup
        if (m_brInputBitsNext.bound()) m_brInputBitsNext.getEntry(entry);
        if (m_brDistPrevColl.bound()) m_brDistPrevColl.getEntry(entry);
        if (m_brDistTrainStart.bound()) m_brDistTrainStart.getEntry(entry);
        if (m_brClockPhase.bound()) m_brClockPhase.getEntry(entry);
        row.inputBitsNext = m_brInputBitsNext.asI32(-1);
        row.distanceToPreviousColliding = m_brDistPrevColl.asI32(-9999);
        row.distanceToTrainStart = m_brDistTrainStart.asI32(-9999);
        row.clockPhase = m_brClockPhase.asFloat(kNaNF);

        // 2) Schema-unified Calorimeter (Calo vs CaloLo/Hi, GeV)
        double sumEEm = 0.0, sumEDep = 0.0;
        int nValidEm = 0, nValidDep = 0;
        int nOvf = 0, nHiUsed = 0;
        if (m_caps.hasCaloSingle) {
            for (int c = 0; c < 4; ++c) {
                if (m_brCaloEEm[c].bound()) m_brCaloEEm[c].getEntry(entry);
                if (m_brCaloEDep[c].bound()) m_brCaloEDep[c].getEntry(entry);
                if (m_brCaloSt[c].bound()) m_brCaloSt[c].getEntry(entry);
                const int32_t st = m_brCaloSt[c].asI32(-1);
                if (st >= 0 && ((static_cast<uint32_t>(st) & 4u) != 0u)) ++nOvf;
                const bool okWave = (st >= 0) && ((static_cast<uint64_t>(st) & kWaveInvalidMask) == 0ULL);
                if (okWave) {
                    const double eEm = m_brCaloEEm[c].asDouble(kNaN);
                    const double eDep = m_brCaloEDep[c].asDouble(kNaN);
                    if (std::isfinite(eEm)) {
                        sumEEm += (eEm * 1e-3) * m_caps.caloLgScale;
                        ++nValidEm;
                    }
                    if (std::isfinite(eDep)) {
                        sumEDep += (eDep * 1e-3) * m_caps.caloLgScale;
                        ++nValidDep;
                    }
                }
            }
        } else if (m_caps.hasCaloDual) {
            for (int c = 0; c < 4; ++c) {
                if (m_brCaloEEm[c].bound()) m_brCaloEEm[c].getEntry(entry);
                if (m_brCaloEDep[c].bound()) m_brCaloEDep[c].getEntry(entry);
                if (m_brCaloSt[c].bound()) m_brCaloSt[c].getEntry(entry);
                if (m_brCaloHiEEm[c].bound()) m_brCaloHiEEm[c].getEntry(entry);
                if (m_brCaloHiEDep[c].bound()) m_brCaloHiEDep[c].getEntry(entry);
                if (m_brCaloHiSt[c].bound()) m_brCaloHiSt[c].getEntry(entry);

                const int32_t stHi = m_brCaloHiSt[c].asI32(-1);
                const int32_t stLo = m_brCaloSt[c].asI32(-1);
                const double eEmHi = m_brCaloHiEEm[c].asDouble(kNaN);
                const double eDepHi = m_brCaloHiEDep[c].asDouble(kNaN);
                const double eEmLo = m_brCaloEEm[c].asDouble(kNaN);
                const double eDepLo = m_brCaloEDep[c].asDouble(kNaN);

                const bool hiClean = (stHi >= 0) && ((static_cast<uint64_t>(stHi) & kCaloFitInvalidMask) == 0ULL) &&
                                     std::isfinite(eEmHi);
                if (hiClean) {
                    sumEEm += eEmHi * 1e-3;
                    ++nValidEm;
                    if (std::isfinite(eDepHi)) {
                        sumEDep += eDepHi * 1e-3;
                        ++nValidDep;
                    }
                    ++nHiUsed;
                } else {
                    if (stLo >= 0 && ((static_cast<uint32_t>(stLo) & 4u) != 0u)) ++nOvf;
                    const bool loWaveOk = (stLo >= 0) && ((static_cast<uint64_t>(stLo) & kWaveInvalidMask) == 0ULL);
                    if (loWaveOk) {
                        if (std::isfinite(eEmLo)) {
                            sumEEm += (eEmLo * 1e-3) * m_caps.caloLgScale;
                            ++nValidEm;
                        }
                        if (std::isfinite(eDepLo)) {
                            sumEDep += (eDepLo * 1e-3) * m_caps.caloLgScale;
                            ++nValidDep;
                        }
                    }
                }
            }
        }
        row.calo_e_em_unified = (nValidEm > 0) ? static_cast<float>(sumEEm) : kNaNF;
        row.calo_e_dep_unified = (nValidDep > 0) ? static_cast<float>(sumEDep) : kNaNF;
        row.calo_n_ovf = static_cast<Char_t>(nOvf);
        row.calo_hi_used = static_cast<Char_t>(nHiUsed);

        // 3) VetoNu Pulse Shape
        for (int l = 0; l < 2; ++l) {
            if (m_brVnPeak[l].bound()) m_brVnPeak[l].getEntry(entry);
            if (m_brVnRawPeak[l].bound()) m_brVnRawPeak[l].getEntry(entry);
            if (m_brVnBaseRms[l].bound()) m_brVnBaseRms[l].getEntry(entry);
        }
        row.vn0_charge_fit = sc.charge[0];
        row.vn1_charge_fit = sc.charge[1];
        row.vn0_peak = m_brVnPeak[0].asFloat(kNaNF);
        row.vn1_peak = m_brVnPeak[1].asFloat(kNaNF);
        row.vn0_raw_peak = m_brVnRawPeak[0].asFloat(kNaNF);
        row.vn1_raw_peak = m_brVnRawPeak[1].asFloat(kNaNF);
        row.vn0_baseline_rms = m_brVnBaseRms[0].asFloat(kNaNF);
        row.vn1_baseline_rms = m_brVnBaseRms[1].asFloat(kNaNF);
        row.vn0_peak_over_qraw = (std::isfinite(row.vn0_raw_peak) && std::isfinite(sc.rawCharge[0]) && sc.rawCharge[0] > 1.0f)
            ? (row.vn0_raw_peak / sc.rawCharge[0]) : kNaNF;
        row.vn1_peak_over_qraw = (std::isfinite(row.vn1_raw_peak) && std::isfinite(sc.rawCharge[1]) && sc.rawCharge[1] > 1.0f)
            ? (row.vn1_raw_peak / sc.rawCharge[1]) : kNaNF;

        // 4) Upstream Tracker, SpacePoints (lazy!), Vertex & Multi-Track
        for (int c = 0; c < 4; ++c) {
            if (m_brNClust[c].bound()) m_brNClust[c].getEntry(entry);
        }
        row.nClusters0 = m_brNClust[0].asI32(-1);
        row.nClusters1 = m_brNClust[1].asI32(-1);
        row.nClusters2 = m_brNClust[2].asI32(-1);
        row.nClusters3 = m_brNClust[3].asI32(-1);
        row.nClus0_over_1 = (row.nClusters0 >= 0 && row.nClusters1 >= 0)
            ? (static_cast<float>(row.nClusters0) / std::max(1.0f, static_cast<float>(row.nClusters1))) : kNaNF;

        if (m_brSpacePoints.bound()) m_brSpacePoints.getEntry(entry);
        if (m_brTrackSegments.bound()) m_brTrackSegments.getEntry(entry);
        row.SpacePoints = m_brSpacePoints.asI32(-1);
        row.TrackSegments = m_brTrackSegments.asI32(-1);

        auto computeVecRms = [](const std::vector<double>* vec) -> float {
            if (!vec || vec->empty()) return kNaNF;
            double s = 0.0, s2 = 0.0;
            size_t cnt = 0;
            for (double v : *vec) {
                if (!std::isfinite(v)) continue;
                s += v;
                s2 += v * v;
                ++cnt;
            }
            if (cnt == 0) return kNaNF;
            const double m = s / static_cast<double>(cnt);
            return static_cast<float>(std::sqrt(std::max(0.0, s2 / static_cast<double>(cnt) - m * m)));
        };
        if (m_brSpX.bound()) row.sp_rms_x = computeVecRms(m_brSpX.getEntry(entry));
        if (m_brSpY.bound()) row.sp_rms_y = computeVecRms(m_brSpY.getEntry(entry));
        if (m_brSpZ.bound()) row.sp_rms_z = computeVecRms(m_brSpZ.getEntry(entry));

        // Vertex (gracefully absent in FLUKA mc22)
        if (m_brVtxZ.bound()) m_brVtxZ.getEntry(entry);
        if (m_brVtxChi2.bound()) m_brVtxChi2.getEntry(entry);
        const double vz = m_brVtxZ.asDouble(kNaN);
        const double vc2 = m_brVtxChi2.asDouble(kNaN);
        const bool vOk = m_brVtxZ.bound() && m_brVtxChi2.bound() &&
            std::isfinite(vz) && std::isfinite(vc2) &&
            vc2 >= 0.0 && std::abs(vz) < 1e5 && std::abs(vz - 999999.0) > 1.0;
        row.vertex_valid = vOk;
        row.vertex_z = vOk ? static_cast<float>(vz) : kNaNF;
        row.vertex_chi2 = vOk ? static_cast<float>(vc2) : kNaNF;

        // Lead track InStation0 & Station-0 vs Station-1 kink
        const int i0 = tk.leadIdx;
        row.lead_in_station0 = -1;
        if (i0 >= 0) {
            if (m_caps.inStation0IsUnsigned && m_brTrkInSt0U.bound()) {
                const auto* vU = m_brTrkInSt0U.getEntry(entry);
                if (vU && static_cast<size_t>(i0) < vU->size()) {
                    row.lead_in_station0 = static_cast<Int_t>((*vU)[static_cast<size_t>(i0)]);
                }
            } else if (!m_caps.inStation0IsUnsigned && m_brTrkInSt0I.bound()) {
                const auto* vI = m_brTrkInSt0I.getEntry(entry);
                if (vI && static_cast<size_t>(i0) < vI->size()) {
                    row.lead_in_station0 = static_cast<Int_t>((*vI)[static_cast<size_t>(i0)]);
                }
            }

            if (m_brTrkPx1.bound() && m_brTrkPy1.bound() && m_brTrkPz1.bound()) {
                const auto* vPx1 = m_brTrkPx1.getEntry(entry);
                const auto* vPy1 = m_brTrkPy1.getEntry(entry);
                const auto* vPz1 = m_brTrkPz1.getEntry(entry);
                if (vPx1 && vPy1 && vPz1 &&
                    static_cast<size_t>(i0) < vPx1->size() &&
                    static_cast<size_t>(i0) < vPy1->size() &&
                    static_cast<size_t>(i0) < vPz1->size()) {
                    const double px1 = sanitizeSentinel((*vPx1)[static_cast<size_t>(i0)]) * 1e-3;
                    const double py1 = sanitizeSentinel((*vPy1)[static_cast<size_t>(i0)]) * 1e-3;
                    const double pz1 = sanitizeSentinel((*vPz1)[static_cast<size_t>(i0)]) * 1e-3;
                    if (std::isfinite(px1) && std::isfinite(py1) && std::isfinite(pz1) && pz1 > 0.0 &&
                        std::isfinite(tk.leadPx0GeV) && std::isfinite(tk.leadPy0GeV) &&
                        std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 0.0) {
                        const double dtx = (px1 / pz1) - (tk.leadPx0GeV / tk.leadPz0GeV);
                        const double dty = (py1 / pz1) - (tk.leadPy0GeV / tk.leadPz0GeV);
                        row.lead_kink_mrad = static_cast<float>(std::hypot(dtx, dty) * 1000.0);
                    }
                }
            }
        }
    }

private:
    std::unique_ptr<TFile> m_file;
    TTree* m_tree{nullptr};
    Long64_t m_nEntries{0};
    Tier2SchemaCaps m_caps;

    // Stage 1
    FlexIntBranch m_brRun, m_brEventID, m_brEventTime;
    FlexIntBranch m_brDistColl, m_brDistInB1, m_brDistUnpB1, m_brDistUnpB2;
    FlexIntBranch m_brInputBits, m_brLongTracks;
    VecBranch<double> m_brTruthDecZ;

    // Stage 2 core
    VecBranch<double> m_brTrkPz0, m_brTrkP0, m_brTrkPx0, m_brTrkPy0;
    VecBranch<unsigned int> m_brTrkNLayersU;
    VecBranch<int> m_brTrkNLayersI;
    VecBranch<double> m_brTrkNDof, m_brTrkChi2, m_brTrkRMax;
    std::array<VecBranch<double>, 8> m_brTrkX, m_brTrkY;
    std::array<FlexIntBranch, 16> m_brPmtStatus;
    std::array<FlexFloatBranch, 16> m_brPmtBcid, m_brPmtTrig, m_brPmtLoc;
    std::array<FlexFloatBranch, 16> m_brPmtRawQ, m_brPmtWidth, m_brPmtChg;
    FlexFloatBranch m_brVn0RedQ, m_brVn1RedQ;

    // Stage 3 lazy Tier-2 payload
    FlexIntBranch m_brInputBitsNext, m_brDistPrevColl, m_brDistTrainStart;
    FlexFloatBranch m_brClockPhase;
    std::array<FlexFloatBranch, 4> m_brCaloEEm, m_brCaloEDep, m_brCaloHiEEm, m_brCaloHiEDep;
    std::array<FlexIntBranch, 4> m_brCaloSt, m_brCaloHiSt;
    std::array<FlexFloatBranch, 2> m_brVnPeak, m_brVnRawPeak, m_brVnBaseRms;
    std::array<FlexIntBranch, 4> m_brNClust;
    FlexIntBranch m_brSpacePoints, m_brTrackSegments;
    FlexFloatBranch m_brVtxZ, m_brVtxChi2;
    VecBranch<unsigned int> m_brTrkInSt0U;
    VecBranch<int> m_brTrkInSt0I;
    VecBranch<double> m_brTrkPx1, m_brTrkPy1, m_brTrkPz1;
    VecBranch<double> m_brSpX, m_brSpY, m_brSpZ;
};

void buildRawChannelsStage2(int run,
                            bool isMC,
                            const Tier2SchemaCaps& caps,
                            const TrackSummary& tk,
                            const Stage2RawScint& sc,
                            const TimingCalibrator& calib,
                            RawInputArray& raw) {
    auto fillSlot = [&](int chIdx, bool present, int planeIdx, int pmtIdx) {
        auto& slot = raw[chIdx];
        const int st = sc.status[pmtIdx];
        slot = TimingCalib::RawChannelInput{};
        slot.present = present;
        slot.rawStatus = present ? st : -1;
        slot.isDigitizer2 = present && TimingCalibrator::isDigitizer2Status(st);
        slot.goodStatus = present && TimingCalibrator::isGoodTimingWaveformStatus(st);
        slot.bcidTime = sc.bcidTime[pmtIdx];
        slot.triggerTime = sc.trigTime[pmtIdx];
        slot.localTime = sc.locTime[pmtIdx];
        slot.rawCharge = sc.rawCharge[pmtIdx];
        slot.width = sc.width[pmtIdx];
        slot.xMm = tk.x[planeIdx];
        slot.yMm = tk.y[planeIdx];
        slot.validPos = tk.validPos[planeIdx];
    };

    fillSlot(0, true, 0, 0);
    fillSlot(1, true, 0, 1);
    fillSlot(2, true, 1, 2);
    fillSlot(3, caps.hasNativeVeto11, 1, 3);
    fillSlot(4, true, 2, 4);
    fillSlot(5, true, 2, 5);
    fillSlot(8, true, 4, 10);
    fillSlot(9, true, 5, 11);
    fillSlot(10, caps.hasPreshower23, 4, 12);
    fillSlot(11, caps.hasPreshower23, 5, 13);
    fillSlot(12, caps.hasMuon, 6, 14);
    fillSlot(13, caps.hasMuon, 7, 15);

    if (!isMC) {
        const std::string per = canonicalPeriodForDataRun(run);
        const auto* pair01 = calib.getDataTimingPairCalib(per, 0);
        const auto* pair23 = calib.getDataTimingPairCalib(per, 1);
        raw[6] = TimingCalibrator::combineTimingPairWithStatus(
            sc.status[6], sc.bcidTime[6], sc.trigTime[6], sc.locTime[6], sc.rawCharge[6], sc.width[6],
            sc.status[7], sc.bcidTime[7], sc.trigTime[7], sc.locTime[7], sc.rawCharge[7], sc.width[7],
            tk.x[3], tk.y[3], tk.validPos[3], pair01);
        raw[7] = TimingCalibrator::combineTimingPairWithStatus(
            sc.status[8], sc.bcidTime[8], sc.trigTime[8], sc.locTime[8], sc.rawCharge[8], sc.width[8],
            sc.status[9], sc.bcidTime[9], sc.trigTime[9], sc.locTime[9], sc.rawCharge[9], sc.width[9],
            tk.x[3], tk.y[3], tk.validPos[3], pair23);
    } else {
        const auto* pair01 = calib.getMcTimingPairCalib(run, 0);
        const auto* pair23 = calib.getMcTimingPairCalib(run, 1);
        raw[6] = TimingCalibrator::combineTimingPairMCWithStatus(
            sc.status[6], sc.locTime[6], sc.rawCharge[6], sc.width[6],
            sc.status[7], sc.locTime[7], sc.rawCharge[7], sc.width[7],
            tk.x[3], tk.y[3], tk.validPos[3], pair01);
        raw[7] = TimingCalibrator::combineTimingPairMCWithStatus(
            sc.status[8], sc.locTime[8], sc.rawCharge[8], sc.width[8],
            sc.status[9], sc.locTime[9], sc.rawCharge[9], sc.width[9],
            tk.x[3], tk.y[3], tk.validPos[3], pair23);
    }
}

struct CliArgs {
    std::string sample{"data"};
    std::string inputFiles;
    std::string inputList;
    std::string runsArg;
    std::string timingCalibDir{"AnalysisZipFramework/config/timing_calib"};
    std::string manifestPath{"AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"};
    std::string grlConfigPath{"AnalysisZipFramework/config/grl_config_run3_full.yaml"};
    std::string outputPath;
    std::string summaryJsonPath;
    Long64_t firstEntry{0};
    Long64_t lastEntry{-1};
    Long64_t maxEvents{-1};
};

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --sample <data|fluka|genie|cosmic>"
              << " (--input-files <f1,f2> | --input-list <list.txt> | --runs <r1,r2>)"
              << " --output <out.root>"
              << " [--timing-calib <dir>] [--manifest <json>] [--grl-config <yaml>]"
              << " [--summary-json <summary.json>] [--first-entry <N>] [--last-entry <N>]"
              << " [--max-events <N>]\n";
}

CliArgs parseArgs(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--sample") a.sample = needVal(arg);
        else if (arg == "--input-files") a.inputFiles = needVal(arg);
        else if (arg == "--input-list") a.inputList = needVal(arg);
        else if (arg == "--runs") a.runsArg = needVal(arg);
        else if (arg == "--timing-calib") a.timingCalibDir = needVal(arg);
        else if (arg == "--manifest") a.manifestPath = needVal(arg);
        else if (arg == "--grl-config") a.grlConfigPath = needVal(arg);
        else if (arg == "--output" || arg == "-o") a.outputPath = needVal(arg);
        else if (arg == "--summary-json") a.summaryJsonPath = needVal(arg);
        else if (arg == "--first-entry") a.firstEntry = std::stoll(needVal(arg));
        else if (arg == "--last-entry") a.lastEntry = std::stoll(needVal(arg));
        else if (arg == "--max-events") a.maxEvents = std::stoll(needVal(arg));
        else if (arg == "--help" || arg == "-h") { printUsage(argv[0]); std::exit(0); }
        else throw std::invalid_argument("Unknown argument: " + arg);
    }
    if (a.sample != "data" && a.sample != "fluka" && a.sample != "genie" && a.sample != "cosmic") {
        throw std::invalid_argument("Invalid --sample: " + a.sample);
    }
    if (a.outputPath.empty()) {
        throw std::invalid_argument("Missing required --output path");
    }
    if (a.inputFiles.empty() && a.inputList.empty() && a.runsArg.empty()) {
        throw std::invalid_argument("Must provide --input-files, --input-list, or --runs");
    }
    return a;
}

std::vector<std::string> resolveInputFiles(const CliArgs& args, const ManifestMeta& manifestMeta) {
    std::vector<std::string> files;
    if (!args.inputFiles.empty()) {
        auto s = splitCommaList(args.inputFiles);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!args.inputList.empty()) {
        auto s = readListFile(args.inputList);
        files.insert(files.end(), s.begin(), s.end());
    }
    if (!args.runsArg.empty()) {
        std::unordered_set<int> wantRuns;
        for (const auto& rs : splitCommaList(args.runsArg)) wantRuns.insert(std::stoi(rs));
        if (args.sample == "data") {
            if (!manifestMeta.loaded) {
                throw std::runtime_error("--runs for data requires --manifest");
            }
            const std::string dqPath = manifestMeta.manifestJson.at("source_dq_manifest").get<std::string>();
            std::ifstream dqifs(dqPath);
            if (!dqifs.is_open()) throw std::runtime_error("Cannot open source_dq_manifest: " + dqPath);
            const json dqJson = json::parse(dqifs);
            std::unordered_set<std::string> unavail;
            if (dqJson.contains("config") && dqJson.at("config").contains("unavailable_inputs")) {
                for (auto it = dqJson.at("config").at("unavailable_inputs").begin();
                     it != dqJson.at("config").at("unavailable_inputs").end(); ++it) {
                    unavail.insert(it.key());
                }
            }
            for (auto it = dqJson.at("tasks").begin(); it != dqJson.at("tasks").end(); ++it) {
                const int rNum = it.value().value("run", 0);
                if (wantRuns.count(rNum) == 0) continue;
                for (const auto& fp : it.value().at("files").get<std::vector<std::string>>()) {
                    if (unavail.count(fp) == 0) files.push_back(fp);
                }
            }
        } else if (args.sample == "genie") {
            if (!manifestMeta.loaded) throw std::runtime_error("--runs for genie requires --manifest");
            const auto& gruns = manifestMeta.manifestJson.at("genie_mc_runs");
            for (int r : wantRuns) {
                const std::string rstr = std::to_string(r);
                if (!gruns.contains(rstr)) continue;
                std::string pat = gruns.at(rstr).at("glob").get<std::string>();
                const std::string xrdPfx = "root://eospublic.cern.ch/";
                if (pat.rfind(xrdPfx, 0) == 0) pat = pat.substr(xrdPfx.size());
                auto matched = expandLocalGlob(pat);
                files.insert(files.end(), matched.begin(), matched.end());
            }
        } else if (args.sample == "fluka") {
            if (!manifestMeta.loaded) throw std::runtime_error("--runs for fluka requires --manifest");
            const auto& fds = manifestMeta.manifestJson.at("fluka_mc_datasets");
            for (auto it = fds.begin(); it != fds.end(); ++it) {
                const std::string key = it.key(); // e.g. mc24_fluka_210020
                const auto u1 = key.find('_');
                const auto u2 = key.rfind('_');
                if (u1 == std::string::npos || u2 == std::string::npos || u1 == u2) continue;
                const std::string mcEra = key.substr(0, u1);
                const std::string rstr = key.substr(u2 + 1);
                if (wantRuns.count(std::stoi(rstr)) == 0) continue;
                const std::string pat = "/eos/experiment/faser/sim/" + mcEra + "/fluka/" + rstr + "/bck/s001*-r0019/*-PHYS.root";
                auto matched = expandLocalGlob(pat);
                files.insert(files.end(), matched.begin(), matched.end());
            }
        } else if (args.sample == "cosmic") {
            for (int r : wantRuns) {
                std::ostringstream oss;
                oss << "/eos/experiment/faser/data0/phys/2024_cos/r0022-r0023/"
                    << std::setw(6) << std::setfill('0') << r << "/*-PHYS.root";
                auto matched = expandLocalGlob(oss.str());
                files.insert(files.end(), matched.begin(), matched.end());
            }
        }
    }
    return files;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto tStart = std::chrono::steady_clock::now();
        const CliArgs args = parseArgs(argc, argv);

        ScannerIo::configureOptimalXrootdIo();
        TH1::AddDirectory(false);

        const bool isDataSample = (args.sample == "data");
        const bool isFlukaSample = (args.sample == "fluka");
        const bool isGenieSample = (args.sample == "genie");
        const bool isCosmicSample = (args.sample == "cosmic");
        const bool isMC = isFlukaSample || isGenieSample;
        const bool bypassGrl = isMC || isCosmicSample;
        const int8_t sampleId = isDataSample ? 0 : (isFlukaSample ? 1 : (isGenieSample ? 2 : 3));

        TimingCalibrator calib;
        calib.loadFromDirectory(args.timingCalibDir);
        const auto calibratedDataRuns = loadCalibratedDataRuns(args.timingCalibDir);
        const auto manifestMeta = loadManifestMeta(args.manifestPath);

        std::unique_ptr<GRLUtils::GRLTimes> grlTimes;
        if (!bypassGrl) {
            if (args.grlConfigPath.empty() || !std::filesystem::exists(args.grlConfigPath)) {
                throw std::runtime_error(
                    "Data mode requires an existing --grl-config file (fail-closed): '" +
                    args.grlConfigPath + "'");
            }
            const auto grlCfg = ConfigUtils::readGRLConfig(args.grlConfigPath);
            grlTimes = std::make_unique<GRLUtils::GRLTimes>(
                GRLUtils::readGRLTimes(GRLUtils::toTStringVector(grlCfg.grlJsons)));
        }

        const auto inputFiles = resolveInputFiles(args, manifestMeta);
        if (inputFiles.empty()) {
            throw std::runtime_error("No PHYS input files resolved.");
        }
        if ((args.firstEntry > 0 || args.lastEntry >= 0) && inputFiles.size() > 1) {
            throw std::invalid_argument("--first-entry/--last-entry require a single input file.");
        }

        const auto outParent = std::filesystem::path(args.outputPath).parent_path();
        if (!outParent.empty()) std::filesystem::create_directories(outParent);
        auto outFile = ScannerIo::openOutputRootZstd3(args.outputPath);

        TTree* outTree = new TTree("s223_tier2", "Stage 223 Tier-2 full-PHYS pilot features");
        S223Tier2Row outRow{};
        attachS223Tier2Branches(outTree, outRow);

        constexpr int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
        constexpr int iVN1 = static_cast<int>(TimingChannel::VetoNu1);

        uint64_t nEntriesRead = 0;
        uint64_t nGrlFail = 0;
        uint64_t nLongTrkPass = 0;
        uint64_t nBlindedSkipped = 0;
        uint64_t nKinSrDataSkipped = 0;
        uint64_t nKinSrDataSaved = 0;
        uint64_t blindingLeakedData = 0;
        uint64_t nTier2Saved = 0;
        uint64_t nCrGeomSaved = 0, nCrLowPzSaved = 0, nCrEdgeSaved = 0, nNonCollSaved = 0, nMcSrSaved = 0;
        uint64_t nFiniteInputBitsNext = 0, nFiniteCalo = 0, nFiniteNClus0 = 0, nFiniteVertex = 0, nFiniteSpRms = 0;

        Tier2PhysReader reader;
        Tier2PhysReader::Stage1Out s1{};
        TrackSummary tk{};
        Stage2RawScint sc{};
        RawInputArray raw{};

        for (const auto& fpath : inputFiles) {
            if (args.maxEvents > 0 && static_cast<Long64_t>(nEntriesRead) >= args.maxEvents) break;

            reader.open(fpath, isMC, isGenieSample, args.firstEntry, args.lastEntry, ScannerIo::kDefaultTreeCacheBytes);
            const Long64_t nEnt = reader.numEntries();
            if (nEnt <= 0) continue;
            const auto& caps = reader.caps();

            Long64_t lo = (inputFiles.size() == 1 && args.firstEntry > 0) ? std::min(args.firstEntry, nEnt) : 0;
            Long64_t hi = (inputFiles.size() == 1 && args.lastEntry >= 0 && args.lastEntry < nEnt) ? args.lastEntry : nEnt;
            if (args.maxEvents > 0) {
                const Long64_t rem = args.maxEvents - static_cast<Long64_t>(nEntriesRead);
                if (rem <= 0) break;
                if (hi - lo > rem) hi = lo + rem;
            }

            for (Long64_t entry = lo; entry < hi; ++entry) {
                reader.readStage1(entry, isGenieSample, s1);
                ++nEntriesRead;

                if (isGenieSample && s1.genieCaloNuVeto) continue;
                if (!bypassGrl && grlTimes) {
                    const bool grlOk = grlTimes->stable.contains(s1.run, s1.eventTime) &&
                                       !grlTimes->excluded.contains(s1.run, s1.eventTime);
                    if (!grlOk) {
                        ++nGrlFail;
                        continue;
                    }
                }
                if (s1.longTracks <= 0) continue;
                ++nLongTrkPass;

                const bool isColl = !isCosmicSample && (isMC || s1.distColl == 0);
                const bool isNonColl = !isMC && !isCosmicSample && (std::abs(s1.distColl) > 1);
                const bool isBeam1 = isNonColl && caps.hasInboundB1 && (s1.distInB1 == 0);
                const bool isUnpaired = isNonColl && !isBeam1 &&
                    ((caps.hasUnpairedB1 && s1.distUnpB1 == 0) || (caps.hasUnpairedB2 && s1.distUnpB2 == 0));
                const bool passPhysTrig = isMC || isCosmicSample ||
                    ((s1.inputBits & 0x8) != 0) || ((s1.inputBits & 0x10) != 0) ||
                    ((s1.inputBits & 0x20) != 0) || ((s1.inputBits & 0x40) != 0);

                if (!isCosmicSample && !isNonColl && !(isColl && passPhysTrig)) continue;

                // Read Stage-2 core kinematics & timing ONLY (NO Tier-2 payload read yet!)
                double subleadPz0GeV = kNaN;
                reader.readStage2Core(entry, isGenieSample, tk, subleadPz0GeV, sc);

                const bool isBrokenPsP0013 = !isMC && !isCosmicSample && !caps.hasReducedCharge &&
                    ((s1.run >= 19413 && s1.run <= 20142) || (manifestMeta.brokenPsP0013Runs.count(s1.run) > 0));
                const bool hasRunOffsets = isMC || (calibratedDataRuns.count(s1.run) > 0);

                EventChargesAux aux{};
                aux.veto20Charge = sc.charge[4];
                aux.veto21Charge = sc.charge[5];
                aux.timingBottomCharge = sc.charge[6] + sc.charge[7];
                aux.timingTopCharge = sc.charge[8] + sc.charge[9];
                aux.preshower0Charge = sc.charge[10];
                aux.preshower1Charge = sc.charge[11];
                aux.vetoNu0ReducedChargeIn = caps.hasReducedCharge ? sc.vn0RedCharge : -1.0f;
                aux.vetoNu1ReducedChargeIn = caps.hasReducedCharge ? sc.vn1RedCharge : -1.0f;
                aux.vn0Status = sc.status[0];
                aux.vn1Status = sc.status[1];
                aux.v20Status = sc.status[4];
                aux.v21Status = sc.status[5];
                aux.ps0Status = sc.status[10];
                aux.ps1Status = sc.status[11];
                aux.timingStatus = {{sc.status[6], sc.status[7], sc.status[8], sc.status[9]}};

                buildRawChannelsStage2(s1.run, isMC, caps, tk, sc, calib, raw);

                const float ps0Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(
                    isBrokenPsP0013, aux.preshower0Charge, static_cast<float>(raw[static_cast<int>(TimingChannel::Preshower0)].rawCharge));
                const float ps1Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(
                    isBrokenPsP0013, aux.preshower1Charge, static_cast<float>(raw[static_cast<int>(TimingChannel::Preshower1)].rawCharge));

                ReducedChargePolicy::LayerInput rcIn0{};
                rcIn0.useReducedCharge = caps.hasReducedCharge;
                rcIn0.isAuxSource = false;
                rcIn0.isMC = isMC;
                rcIn0.longTracks = s1.longTracks;
                rcIn0.vnStatus = aux.vn0Status;
                rcIn0.qRedIn = aux.vetoNu0ReducedChargeIn;
                rcIn0.qRaw = static_cast<float>(raw[iVN0].rawCharge);
                ReducedChargePolicy::LayerInput rcIn1 = rcIn0;
                rcIn1.vnStatus = aux.vn1Status;
                rcIn1.qRedIn = aux.vetoNu1ReducedChargeIn;
                rcIn1.qRaw = static_cast<float>(raw[iVN1].rawCharge);
                const auto eval0 = ReducedChargePolicy::evaluateLayer(rcIn0);
                const auto eval1 = ReducedChargePolicy::evaluateLayer(rcIn1);

                // Calibrate event timing
                TimingCalib::EventTimingOutput evt{};
                if (isMC) {
                    evt = calib.calibrateMCEvent(
                        s1.run, static_cast<int64_t>(s1.eventID_u64), raw, true, true,
                        TimingCalib::McTargetEraPolicy::MatchedGeometryOnly, true);
                } else if (hasRunOffsets) {
                    evt = calib.calibrateDataEvent(s1.run, raw, calib.hasTofMaps(), true);
                }

                const std::string covPeriod = !evt.resolvedTargetPeriod.empty()
                    ? evt.resolvedTargetPeriod
                    : (isMC ? TimingCalibrator::targetDataPeriodForMC(s1.run, static_cast<int64_t>(s1.eventID_u64))
                            : (isCosmicSample ? std::string("2024_cos") : canonicalPeriodForDataRun(s1.run)));
                const auto covModel = calib.periodCovarianceModel(covPeriod);
                const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);
                const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
                const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownWithPS23, 0u);

                const double dt0 = (down.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - down.t0Ns) : kNaN;
                const double dt1 = (down.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - down.t0Ns) : kNaN;
                const double sig0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN0);
                const double sig1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN1);
                const double pull0 = (std::isfinite(sig0) && sig0 > 0.0) ? (dt0 / sig0) : kNaN;
                const double pull1 = (std::isfinite(sig1) && sig1 > 0.0) ? (dt1 / sig1) : kNaN;

                // ── MANDATORY BLINDING FIREWALL BEFORE ANY TIER-2 PAYLOAD READS ──────────
                TimingBlinding::EventKinematicsAndVeto blindEvRed{};
                populateBlindStructFailClosed(
                    blindEvRed, isMC, isCosmicSample ? 9999 : s1.distColl, s1.longTracks,
                    tk, raw, aux, ps0Eff, ps1Eff,
                    eval0.effectiveRedQ, eval1.effectiveRedQ, eval0.zoneA, eval1.zoneA);
                TimingBlinding::EventKinematicsAndVeto blindEvNoRedQ = blindEvRed;
                blindEvNoRedQ.vetoNu0ReducedCharge = -1.0f;
                blindEvNoRedQ.vetoNu1ReducedCharge = -1.0f;

                const bool isKinSrBlind = TimingBlinding::isKinematicSignalRegion(blindEvRed);
                if (!isMC && !isCosmicSample) {
                    const double rawDelayMax = computeConservativeRawDelayMax(raw);
                    const bool bConsRed = TimingBlinding::isBlindedSRZoneB(
                        blindEvRed, false, false, false, 0.0, false, 0.0, rawDelayMax);
                    const bool bConsNoRed = TimingBlinding::isBlindedSRZoneB(
                        blindEvNoRedQ, false, false, false, 0.0, false, 0.0, rawDelayMax);
                    const bool bCalRed = TimingBlinding::isBlindedSRZoneB(
                        blindEvRed, true, down.valid,
                        evt.channels[iVN0].valid, dt0,
                        evt.channels[iVN1].valid, dt1);
                    const bool bCalNoRed = TimingBlinding::isBlindedSRZoneB(
                        blindEvNoRedQ, true, down.valid,
                        evt.channels[iVN0].valid, dt0,
                        evt.channels[iVN1].valid, dt1);

                    bool isBlinded = bConsRed || bConsNoRed || bCalRed || bCalNoRed;
                    if (!isBlinded && isKinSrBlind) {
                        const bool hasValidPs23 =
                            evt.channels[static_cast<int>(TimingChannel::Preshower2)].valid ||
                            evt.channels[static_cast<int>(TimingChannel::Preshower3)].valid;
                        if (hasValidPs23) {
                            const auto downNp = TimingCalibrator::fitDownstreamReferenceModeCached(
                                evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownNoPS23, 0u);
                            const double dt0Np = (downNp.valid && evt.channels[iVN0].valid)
                                ? (evt.channels[iVN0].tCalNs - downNp.t0Ns) : kNaN;
                            const double dt1Np = (downNp.valid && evt.channels[iVN1].valid)
                                ? (evt.channels[iVN1].tCalNs - downNp.t0Ns) : kNaN;
                            if (TimingBlinding::isBlindedSRZoneB(
                                    blindEvRed, true, downNp.valid, evt.channels[iVN0].valid, dt0Np, evt.channels[iVN1].valid, dt1Np) ||
                                TimingBlinding::isBlindedSRZoneB(
                                    blindEvNoRedQ, true, downNp.valid, evt.channels[iVN0].valid, dt0Np, evt.channels[iVN1].valid, dt1Np)) {
                                isBlinded = true;
                            }
                        }
                    }
                    if (isBlinded) {
                        ++nBlindedSkipped;
                        continue; // NEVER read Tier-2 payload branches for blinded events!
                    }
                    // Tier-2 Data pilot writes strictly unblinded CRs ONLY (skip ALL colliding Kin-SR Data!)
                    // Guard with s1.distColl == 0 so unblinded SR-fiducial NonColl (|distColl| > 1) is preserved!
                    if (s1.distColl == 0 && isKinSrBlind) {
                        ++nKinSrDataSkipped;
                        continue;
                    }
                }

                // ── Region classification ────────────────────────────────────────────────
                const bool passCaloNuClean = isMC || isCosmicSample ||
                    !(15821 <= s1.run && s1.run <= 16924) ||
                    (!(aux.v20Status == 528 || aux.v21Status == 528) &&
                     (((aux.vn0Status == 0 || aux.vn0Status == 1) && (aux.vn1Status == 0 || aux.vn1Status == 1)) ||
                      (aux.vn0Status == 0 && aux.vn1Status == 16)));
                if (!passCaloNuClean) continue;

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
                    std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                    std::isfinite(ps1Eff) && ps1Eff > 2.5f;
                const bool passDownScintRelax =
                    std::isfinite(aux.veto20Charge) && aux.veto20Charge > 30.0f &&
                    std::isfinite(aux.veto21Charge) && aux.veto21Charge > 30.0f &&
                    hitsTimingRelax &&
                    std::isfinite(ps0Eff) && ps0Eff > 1.8f &&
                    std::isfinite(ps1Eff) && ps1Eff > 1.8f;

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

                const double rMax = tk.leadRMax;
                const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
                const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
                const double theta = tk.leadThetaMrad;
                if (!std::isfinite(rMax) || !std::isfinite(rIFT) || !std::isfinite(rVN) || !std::isfinite(theta)) continue;

                const bool passNomGeom = passDownScintNom && passLeadTrkNom &&
                    (rMax < 95.0 && rIFT < 95.0 && rVN < 120.0 && theta < 25.0);
                const bool passRelaxGeom = passDownScintRelax && passLeadTrkRelax &&
                    (rMax < 98.0 && rIFT < 100.0 && rVN < 128.0 && theta < 27.0);

                int8_t region = REG_NONE;
                if (isCosmicSample) {
                    if (passDownScintNom && std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 20.0 &&
                        tk.leadNLayers >= 6 && theta < 150.0) {
                        region = REG_COSMIC;
                    }
                } else if (isNonColl) {
                    if (passDownScintNom && passLeadTrkNom) {
                        if (isBeam1) region = REG_NONCOLL_B1;
                        else if (isUnpaired) region = REG_NONCOLL_UNP;
                        else region = REG_NONCOLL_EMP;
                    }
                } else if (isColl && passPhysTrig) {
                    if (passNomGeom) {
                        region = REG_KIN_SR;
                    } else if (passDownScintNom && passLeadTrkNom) {
                        const bool isGeomOuter = (rVN < 120.0 && theta < 25.0 && rMax < 135.0 && rIFT < 135.0 &&
                                                  ((rMax >= 95.0 && rMax < 135.0) || (rIFT >= 95.0 && rIFT < 135.0)));
                        const bool isGeomHiTheta = (rVN < 120.0 && rMax < 135.0 && rIFT < 135.0 &&
                                                    theta >= 25.0 && theta < 55.0);
                        const bool isEdgeVn = (rMax < 95.0 && rIFT < 95.0 && theta < 25.0 &&
                                               rVN >= 120.0 && rVN < 180.0);
                        if (isGeomOuter) region = REG_CR_GEOM_OUTER;
                        else if (isGeomHiTheta) region = REG_CR_GEOM_HITHETA;
                        else if (isEdgeVn) region = REG_CR_EDGE_VN;
                    }
                    if (region == REG_NONE && isGenieSample && passRelaxGeom) {
                        region = REG_RELAXED_SR_ONLY;
                    }
                    if (region == REG_NONE && passDownScintNom &&
                        std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 25.0 && tk.leadPz0GeV < 100.0 &&
                        tk.leadNLayers >= 6 &&
                        std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                        std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
                        rMax < 95.0 && rIFT < 95.0 && rVN < 120.0 && theta < 25.0) {
                        region = REG_CR_LOWPZ;
                    }
                }
                if (region == REG_NONE) continue;

                // Defense-in-depth hard blinding assertion for Data BEFORE reading Tier-2 payload!
                if (!isMC && !isCosmicSample) {
                    if (region == REG_KIN_SR || (s1.distColl == 0 && isKinSrBlind)) {
                        ++blindingLeakedData;
                        throw std::logic_error(
                            "CRITICAL BLINDING VIOLATION: Colliding Kin-SR Data event reached Tier-2 payload stage!");
                    }
                    if (region == REG_CR_LOWPZ && !(tk.leadPz0GeV < 100.0)) {
                        ++blindingLeakedData;
                        throw std::logic_error(
                            "CRITICAL BLINDING VIOLATION: pz0>=100 Data event in CR-LowPz!");
                    }
                }

                // ── Pilot Retention Policy (§3.2 line 381, exact Vault V4/V5 salt & Tier-4A parity!) ──
                // Data: CR-Geom (w=1 Zone-A/1-hit/V4-Tier4A tails, 1:100 prompt with exact V4 salt),
                //       CR-LowPz (w=1 tails/1-hit, 1:200 prompt with exact V5 salt),
                //       CR-EdgeVN (w=1), NonColl (w=1).
                // MC & Cosmic: 100% (w=1.0).
                float pilotWeight = 1.0f;
                if (!isMC && !isCosmicSample) {
                    const bool za0Raw = std::isfinite(raw[iVN0].rawCharge) && (raw[iVN0].rawCharge < 40.0);
                    const bool za1Raw = std::isfinite(raw[iVN1].rawCharge) && (raw[iVN1].rawCharge < 40.0);
                    const bool isOneHitAny = (eval0.zoneA != eval1.zoneA) || (za0Raw != za1Raw);
                    const bool isZoneAAny = (eval0.zoneA && eval1.zoneA) || (za0Raw && za1Raw);

                    if (region == REG_CR_GEOM_OUTER || region == REG_CR_GEOM_HITHETA) {
                        bool isTail =
                            (std::isfinite(dt0) && std::isfinite(dt1) &&
                             ((dt0 > 1.30 && dt1 > 1.30) || (dt0 < -1.90 && dt1 < -1.90))) ||
                            (std::isfinite(pull0) && std::isfinite(pull1) &&
                             ((pull0 > 2.20 && pull1 > 2.20) || (pull0 < -2.70 && pull1 < -2.70))) ||
                            (std::isfinite(dt0) && std::abs(dt0) > 2.00) ||
                            (std::isfinite(dt1) && std::abs(dt1) > 2.00) ||
                            (std::isfinite(pull0) && std::abs(pull0) > 3.50) ||
                            (std::isfinite(pull1) && std::abs(pull1) > 3.50);
                        // Lazy exact V4 Tier-4A u/zu & dchi2_back > 14.0 check for 100% Tier-1 join parity
                        if (!isZoneAAny && !isOneHitAny && !isTail) {
                            const auto downA = TimingCalibrator::fitDownstreamReferenceModeCached(
                                evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownA, 0u);
                            const auto downB = TimingCalibrator::fitDownstreamReferenceModeCached(
                                evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownBNoPS23, 0u);
                            const double u0 = (downA.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - downA.t0Ns) : kNaN;
                            const double u1 = (downB.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - downB.t0Ns) : kNaN;
                            const double sigA0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, downA, iVN0);
                            const double sigB1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, downB, iVN1);
                            const double zu0 = (std::isfinite(sigA0) && sigA0 > 0.0) ? (u0 / sigA0) : kNaN;
                            const double zu1 = (std::isfinite(sigB1) && sigB1 > 0.0) ? (u1 / sigB1) : kNaN;
                            isTail =
                                (std::isfinite(u0) && std::isfinite(u1) &&
                                 ((u0 > 1.30 && u1 > 1.30) || (u0 < -1.90 && u1 < -1.90))) ||
                                (std::isfinite(zu0) && std::isfinite(zu1) &&
                                 ((zu0 > 2.20 && zu1 > 2.20) || (zu0 < -2.70 && zu1 < -2.70))) ||
                                (std::isfinite(u0) && std::abs(u0) > 2.00) ||
                                (std::isfinite(u1) && std::abs(u1) > 2.00) ||
                                (std::isfinite(zu0) && std::abs(zu0) > 3.50) ||
                                (std::isfinite(zu1) && std::abs(zu1) > 3.50);
                            if (!isTail && down.valid) {
                                const bool act0Era = !eval0.zoneA;
                                const bool act1Era = !eval1.zoneA;
                                if (act0Era || act1Era) {
                                    const auto bkEra = TimingCalibrator::evaluateBackwardHypothesisCached(
                                        evt, covCache, down, act0Era, act1Era);
                                    if (bkEra.valid && bkEra.deltaChi2Back > 14.0) isTail = true;
                                }
                                if (!isTail && (!za0Raw || !za1Raw)) {
                                    const auto bkRaw = TimingCalibrator::evaluateBackwardHypothesisCached(
                                        evt, covCache, down, !za0Raw, !za1Raw);
                                    if (bkRaw.valid && bkRaw.deltaChi2Back > 14.0) isTail = true;
                                }
                            }
                        }
                        if (!isZoneAAny && !isOneHitAny && !isTail) {
                            constexpr double kProbGeom = 0.01;
                            // Exact ConsumerVaultAndS0.cxx:758 salt for 100% Tier-1<->Tier-2 prompt join overlap!
                            if (deterministicUniform01(s1.run, static_cast<int64_t>(s1.eventID_u64), 0x76345f637247656fULL) >= kProbGeom) {
                                continue;
                            }
                            pilotWeight = static_cast<float>(1.0 / kProbGeom);
                        }
                    } else if (region == REG_CR_LOWPZ) {
                        const bool isLowPzTail =
                            (std::isfinite(dt0) && std::isfinite(dt1) && dt0 > 1.40 && dt1 > 1.40) ||
                            (std::isfinite(dt0) && std::abs(dt0) > 2.00) ||
                            (std::isfinite(dt1) && std::abs(dt1) > 2.00) ||
                            isOneHitAny;
                        if (!isLowPzTail) {
                            constexpr double kProbLowPz = 0.005;
                            // Exact ConsumerVaultAndS0.cxx:785 salt for 100% Tier-1<->Tier-2 prompt join overlap!
                            if (deterministicUniform01(s1.run, static_cast<int64_t>(s1.eventID_u64), 0x76355f6c6f77507aULL) >= kProbLowPz) {
                                continue;
                            }
                            pilotWeight = static_cast<float>(1.0 / kProbLowPz);
                        }
                    }
                }

                // ── Lazy Stage-3 Tier-2 Payload Read (SpacePoint_{x,y,z} ONLY here!) ─────
                outRow = S223Tier2Row{};
                outRow.run = s1.run;
                outRow.eventID = static_cast<Long64_t>(s1.eventID_u64);
                outRow.sample_id = sampleId;
                outRow.period_id = periodNameToId(covPeriod);
                outRow.region = region;
                outRow.pilot_weight = pilotWeight;
                outRow.n_long_tracks = s1.longTracks;
                outRow.sublead_pz0_gev = static_cast<float>(subleadPz0GeV);

                reader.readStage3Tier2Payload(entry, tk, sc, outRow);

                // Final defense-in-depth assertion immediately before Fill()
                if (!isMC && !isCosmicSample && (outRow.region == REG_KIN_SR || (s1.distColl == 0 && isKinSrBlind))) {
                    ++blindingLeakedData;
                    throw std::logic_error(
                        "CRITICAL BLINDING VIOLATION: Colliding Kin-SR Data event attempted output in s223_tier2_phys_pilot!");
                }

                outTree->Fill();
                ++nTier2Saved;
                if (region == REG_KIN_SR && isMC) ++nMcSrSaved;
                else if (region == REG_CR_GEOM_OUTER || region == REG_CR_GEOM_HITHETA) ++nCrGeomSaved;
                else if (region == REG_CR_LOWPZ) ++nCrLowPzSaved;
                else if (region == REG_CR_EDGE_VN) ++nCrEdgeSaved;
                else if (region == REG_NONCOLL_B1 || region == REG_NONCOLL_UNP || region == REG_NONCOLL_EMP) ++nNonCollSaved;

                if (outRow.inputBitsNext >= 0) ++nFiniteInputBitsNext;
                if (std::isfinite(outRow.calo_e_em_unified)) ++nFiniteCalo;
                if (outRow.nClusters0 >= 0) ++nFiniteNClus0;
                if (outRow.vertex_valid) ++nFiniteVertex;
                if (std::isfinite(outRow.sp_rms_x)) ++nFiniteSpRms;
            }
            reader.close();
        }

        outFile->cd();
        outTree->Write();
        outFile->Close();

        const double wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

        json summary;
        summary["tool"] = "s223_tier2_phys_pilot";
        summary["guard_version"] = TimingBlinding::kGuardVersion;
        summary["sample"] = args.sample;
        summary["n_input_files"] = inputFiles.size();
        summary["output_root"] = args.outputPath;
        summary["n_entries_read"] = nEntriesRead;
        summary["n_grl_fail"] = nGrlFail;
        summary["n_long_trk_pass"] = nLongTrkPass;
        summary["n_blinded_skipped"] = nBlindedSkipped;
        summary["n_kin_sr_data_skipped"] = nKinSrDataSkipped;
        summary["n_kin_sr_data_saved"] = nKinSrDataSaved;
        summary["blinding_leaked_data"] = blindingLeakedData;
        summary["n_tier2_saved"] = nTier2Saved;
        summary["n_mc_sr_saved"] = nMcSrSaved;
        summary["n_cr_geom_saved"] = nCrGeomSaved;
        summary["n_cr_lowpz_saved"] = nCrLowPzSaved;
        summary["n_cr_edge_saved"] = nCrEdgeSaved;
        summary["n_noncoll_saved"] = nNonCollSaved;
        summary["n_finite_inputBitsNext"] = nFiniteInputBitsNext;
        summary["n_finite_calo"] = nFiniteCalo;
        summary["n_finite_nClusters0"] = nFiniteNClus0;
        summary["n_finite_vertex"] = nFiniteVertex;
        summary["n_finite_sp_rms_x"] = nFiniteSpRms;
        summary["wall_seconds"] = wallSec;

        if (!args.summaryJsonPath.empty()) {
            const auto sp = std::filesystem::path(args.summaryJsonPath).parent_path();
            if (!sp.empty()) std::filesystem::create_directories(sp);
            std::ofstream ofs(args.summaryJsonPath);
            ofs << summary.dump(2) << "\n";
        }

        std::cout << "[s223_tier2_phys_pilot] sample=" << args.sample
                  << " files=" << inputFiles.size()
                  << " read=" << nEntriesRead
                  << " saved=" << nTier2Saved
                  << " (CRGeom=" << nCrGeomSaved << ",CRLowPz=" << nCrLowPzSaved
                  << ",CREdge=" << nCrEdgeSaved << ",NonColl=" << nNonCollSaved
                  << ",MCSR=" << nMcSrSaved << ")"
                  << " blinded_skipped=" << nBlindedSkipped
                  << " kin_sr_data_saved=" << nKinSrDataSaved
                  << " blinding_leaked_data=" << blindingLeakedData
                  << " wall=" << wallSec << "s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[s223_tier2_phys_pilot] FATAL: " << e.what() << "\n";
        return 1;
    }
}
