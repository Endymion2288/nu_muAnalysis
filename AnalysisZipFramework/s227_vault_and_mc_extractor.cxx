/**
 * Stage 227 WP1 — Unified Blinded Vault, Raw PHYS (Tier-2A/2B), & Unused EOS MC Extractor
 * (`s227_vault_and_mc_extractor.cxx`, Schema 22701)
 *
 * Modes (`--mode`):
 *   - `vault`       : Reads `Run3PhysicsVault` v1 (`data, fluka, genie, cosmic`)
 *   - `mc_phys`     : Reads unused official EOS MC (`100084-85, 100116-17, 100120, 100123-24,
 *                     100049-50, 100090-101, 100110-12, 100130-31, 210007, 200078-79, 200190-212`)
 *   - `data_vetogm` : Tier-2A branch-pruned 2025/p0014 `vetogm_active` wide-angle PHYS (L1-L4 blinded)
 *   - `data_wide`   : Tier-2B stratified non-2025-`vetogm_active` wide-angle + NonColl PHYS (L1-L4 blinded)
 *
 * STRICT INVARIANTS:
 *   1. Strict IEEE-754 FP64 build (NO -ffast-math, Env A: LCG_109 gcc15):
 *        source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
 *        g++ -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math \
 *            -IAnalysisZipFramework/include $(root-config --cflags) \
 *            AnalysisZipFramework/s227_vault_and_mc_extractor.cxx \
 *            AnalysisZipFramework/source/TimingCalibration.cxx \
 *            $(root-config --libs) -lpthread -o build_s227/s227_vault_and_mc_extractor
 *   2. Single-threaded ROOT I/O (NO ROOT::EnableImplicitMT).
 *   3. Exact 5-layer fail-closed blinding firewall (L1 TimingBlindingGuard v2.0 + kMaskDownNoPS23 +
 *      tim_q_match + ps_maxraw; L2 [9.6,30) pC delayed; L3 A_prom; L4 A_atlas_new + 2025-26 SR Zone-A +
 *      [45,100) non-W1..W4; L5 region bounds) evaluated BEFORE any histogram fill or TTree::Fill().
 *   4. Built-in `--self-test-blinding` executing all 20 cases (12 core + 5 R2 regressions + 3 NCs).
 *   5. Branch-pruned raw PHYS reader (`SetBranchStatus("*", 0)`, NEVER reading `SpacePoint_*`),
 *      handling ALL 3 Veto naming schemas (`VetoSt10/20/21`, `Veto0/1/2`, `Veto10/(11)/20/21`),
 *      `Track_Chi2` capital C, MeV -> GeV (`* 1e-3`), `Track_rIFT = hypot(VetoStation2)`,
 *      `999999.0` extrapolation sentinel -> NaN, optional `VetoNu*_reduced_charge`, 0-entry `nt`
 *      skip, and XRootD -> POSIX fallback for `/eos/experiment/fasernu-data0/...`.
 *   6. Zstd-9 compressed output shards (`CompressionSettings(kZSTD, 9)`).
 */

#include "PhysicsVaultSchema.h"
#include "ScannerIoUtils.h"
#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"
#include "TwoStagePhysReader.h"
#include "UnifiedConsumers.h"

#include <Compression.h>
#include <TBranch.h>
#include <TCollection.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TH1.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TKey.h>
#include <TObject.h>
#include <TROOT.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;
using TimingCalib::DownstreamMode;
using TimingCalib::TimingCalibrator;
using TimingCalib::TimingChannel;
using TimingCalib::kNumChannels;
using UnifiedTiming::EventChargesAux;
using UnifiedTiming::FastGrid2D;
using UnifiedTiming::FastHist1D;
using UnifiedTiming::FastHist2D;
using UnifiedTiming::FlexFloatBranch;
using UnifiedTiming::FlexIntBranch;
using UnifiedTiming::RawInputArray;
using UnifiedTiming::TrackSummary;
using UnifiedTiming::TruthDenomRow;
using UnifiedTiming::VaultGenieEvent;
using UnifiedTiming::VaultPhysicsEvent;
using UnifiedTiming::VaultV1RunLedgerRow;
using UnifiedTiming::VecBranch;
using UnifiedTiming::buildDownstreamDiagnostics;
using UnifiedTiming::canonicalPeriodForDataRun;
using UnifiedTiming::computeBin30;
using UnifiedTiming::computeConservativeRawDelayMax;
using UnifiedTiming::computeRapidityLOS;
using UnifiedTiming::defaultMcCrossingAngleUrad;
using UnifiedTiming::deterministicUniform01;
using UnifiedTiming::inCaloNuPMTExact;
using UnifiedTiming::inFaserNuBoxExact;
using UnifiedTiming::inLeadBlockExact;
using UnifiedTiming::isGenieCaloNuRun;
using UnifiedTiming::kMaskDownNoPS23;
using UnifiedTiming::kMaskDownWithPS23;
using UnifiedTiming::kNaN;
using UnifiedTiming::kNaNF;
using UnifiedTiming::kVaultFlagBrokenPsP0013;
using UnifiedTiming::kVaultFlagHasMuon;
using UnifiedTiming::kVaultFlagHasNativeRedQ;
using UnifiedTiming::kVaultFlagHasNativeV11;
using UnifiedTiming::kVaultFlagHasPs23;
using UnifiedTiming::kVaultFlagHasVetoGm;

constexpr int kSchemaVersion = 22701;
constexpr const char* kBlindingGuardVersion = "v2.0-stage219-strict+s227-atlas-L5";

// Exact Stage 226 Timing split-line constants & PS raw scale
constexpr double kTimMidDataY0Mm = 11.90;
constexpr double kTimMidDataSlope = -0.00687;
constexpr double kTimMidMcY0Mm = -5.00;
constexpr float kPsMaxRawScale = 0.928f;
constexpr double kNomTofPsMinusV2Ns = 14.07; // (2.618 - (-1.610)) m / c

// Stage 227 region_s227 enum (1..13 aligned with Stage 226; 14..17 new Stage 227)
enum S227Region : uint8_t {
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
    REG_CR_LOWPZ_OUTER = 11,
    REG_CR_HALO_VN = 12,
    REG_CR_LOWPZ_EDGE = 13,
    REG_CR_ULTRALOWPZ = 14,
    REG_VR_OUTER_ATLAS = 15,
    REG_ATLAS_WHITELIST = 16,
    REG_MC_TRUTH_NO_TRACK = 17,
};

// Stage 227 source_id enum (matches Contract 1 streams 0..9)
enum S227SourceId : uint8_t {
    SRC_DATA_VAULT = 0,
    SRC_DATA_VETOGM = 1,
    SRC_DATA_WIDE = 2,
    SRC_FLUKA_V6 = 3,
    SRC_MC_MUON_EOS = 4,
    SRC_MC_NH_EOS = 5,
    SRC_GENIE_V7 = 6,
    SRC_GENIE_DOWN100 = 7,
    SRC_MC_PILOT = 8,
    SRC_COSMIC_VAULT = 9,
};

// Exact Contract-1 flags_s227 bitmask (bits 0..30 per Canonical Contract Lock)
constexpr uint32_t kFlagIsMc             = 1u << 0;
constexpr uint32_t kFlagIsColl           = 1u << 1;
constexpr uint32_t kFlagHasRed           = 1u << 2;
constexpr uint32_t kFlagDownValid        = 1u << 3;
constexpr uint32_t kFlagVn0Valid         = 1u << 4;
constexpr uint32_t kFlagVn1Valid         = 1u << 5;
constexpr uint32_t kFlagPromptBothFits   = 1u << 6;
constexpr uint32_t kFlagHasVetoGm        = 1u << 7;
constexpr uint32_t kFlagVetoGmActive     = 1u << 8;
constexpr uint32_t kFlagDeadVnHv         = 1u << 9;
constexpr uint32_t kFlagPassDownScintNom = 1u << 10;
constexpr uint32_t kFlagPassKinSrNom     = 1u << 11;
constexpr uint32_t kFlagInEmax           = 1u << 12;
constexpr uint32_t kFlagInEAtlas         = 1u << 13;
constexpr uint32_t kFlagIsCaloNuRun      = 1u << 14;
constexpr uint32_t kFlagIsP0013          = 1u << 15;
constexpr uint32_t kFlagBlindL2          = 1u << 16;
constexpr uint32_t kFlagBlindL3          = 1u << 17;
constexpr uint32_t kFlagBlindL4          = 1u << 18;
constexpr uint32_t kFlagIsW1Prompt2H     = 1u << 19;
constexpr uint32_t kFlagIsW2NegMirror    = 1u << 20;
constexpr uint32_t kFlagIsW3VetoGmPrompt = 1u << 21;
constexpr uint32_t kFlagIsW4OneHitPrompt = 1u << 22;
constexpr uint32_t kFlagIsW5LegacyCr     = 1u << 23;
constexpr uint32_t kFlagIsEmptyBcid      = 1u << 24;
constexpr uint32_t kFlagIsUnpB1          = 1u << 25;
constexpr uint32_t kFlagIsUnpB2          = 1u << 26;
constexpr uint32_t kFlagIsBckTracking    = 1u << 27;
constexpr uint32_t kFlagDownNoPs23Valid  = 1u << 28;
constexpr uint32_t kFlagBlindedNoPs23    = 1u << 29;
constexpr uint32_t kFlagHasCalibratedTime = 1u << 30;

// Packed vn_status bitmask (u8)
constexpr uint8_t kVnSt0GoodTiming = 1u << 0;
constexpr uint8_t kVnSt1GoodTiming = 1u << 1;
constexpr uint8_t kVnSt0Overflow   = 1u << 2;
constexpr uint8_t kVnSt1Overflow   = 1u << 3;
constexpr uint8_t kVnSt0GFitFailed = 1u << 4;
constexpr uint8_t kVnSt1GFitFailed = 1u << 5;
constexpr uint8_t kVnSt0GoodCharge = 1u << 6;
constexpr uint8_t kVnSt1GoodCharge = 1u << 7;

// Contract-1 period_id encoding:
//   0=2022, 1=2023, 2=2024_preCaloNu, 3=2024_CaloNu, 4=2024_postCaloNu,
//   5=2025_p0013, 6=2025_p0014, 7=2026
uint8_t resolvePeriodId(int run, const std::string& periodStr, bool isP0013, bool isMc) noexcept {
    if (!isMc) {
        if (periodStr == "2022") return 0;
        if (periodStr == "2023") return 1;
        if (periodStr == "2024_preCaloNu") return 2;
        if (periodStr == "2024_CaloNu") return 3;
        if (periodStr == "2024_postCaloNu") return 4;
        if (periodStr == "2025") return isP0013 ? 5 : 6;
        if (periodStr == "2026") return 7;
        const std::string p = canonicalPeriodForDataRun(run);
        if (p == "2022") return 0;
        if (p == "2023") return 1;
        if (p == "2024_preCaloNu") return 2;
        if (p == "2024_CaloNu") return 3;
        if (p == "2024_postCaloNu") return 4;
        if (p == "2025") return isP0013 ? 5 : 6;
        if (p == "2026") return 7;
        return 255;
    }
    // MC period_id: map known MC runs to matched detector geometry era
    if (isGenieCaloNuRun(run) || run == 100049 || run == 100050 || run == 200079) return 3;
    if ((run >= 200080 && run <= 200090) || (run >= 200104 && run <= 200115) ||
        (run >= 200205 && run <= 200212) || run == 210005 || run == 210006 ||
        run == 210007 || run == 210008 || run == 210013) return 0;
    if (run == 100123 || (run >= 210010 && run <= 210025)) return 1;
    if (run == 100124 || (run >= 200091 && run <= 200101) || (run >= 200160 && run <= 200171) ||
        (run >= 200190 && run <= 200204) || run == 200078) return 2;
    return 1; // default Run-3 nominal geometry
}

std::string periodNameFromId(uint8_t pid) {
    switch (pid) {
        case 0: return "2022";
        case 1: return "2023";
        case 2: return "2024_preCaloNu";
        case 3: return "2024_CaloNu";
        case 4: return "2024_postCaloNu";
        case 5: return "2025_p0013";
        case 6: return "2025_p0014";
        case 7: return "2026";
        default: return "unknown";
    }
}

uint8_t packVnStatus(int st0, int st1) noexcept {
    uint8_t out = 0u;
    if (TimingCalibrator::isGoodTimingWaveformStatus(st0)) out |= kVnSt0GoodTiming;
    if (TimingCalibrator::isGoodTimingWaveformStatus(st1)) out |= kVnSt1GoodTiming;
    if (ReducedChargePolicy::isWaveOverflowStatus(st0)) out |= kVnSt0Overflow;
    if (ReducedChargePolicy::isWaveOverflowStatus(st1)) out |= kVnSt1Overflow;
    if (st0 >= 0 && ((static_cast<uint32_t>(st0) & ReducedChargePolicy::kWaveBitGFitFailed) != 0u)) out |= kVnSt0GFitFailed;
    if (st1 >= 0 && ((static_cast<uint32_t>(st1) & ReducedChargePolicy::kWaveBitGFitFailed) != 0u)) out |= kVnSt1GFitFailed;
    if (TimingCalibrator::isGoodChargeWaveformStatus(st0, true)) out |= kVnSt0GoodCharge;
    if (TimingCalibrator::isGoodChargeWaveformStatus(st1, true)) out |= kVnSt1GoodCharge;
    return out;
}

inline double cleanExtrapCoord(double v) noexcept {
    if (!std::isfinite(v)) return kNaN;
    if (std::abs(v - 999999.0) < 1.0 || std::abs(v) > 1.0e5) return kNaN;
    return v;
}

inline float computePsMaxRaw(float qFit, float qRaw) noexcept {
    const bool fFit = std::isfinite(qFit);
    const bool fRaw = std::isfinite(qRaw);
    if (fFit && fRaw) return std::max(qFit, kPsMaxRawScale * qRaw);
    if (fFit) return qFit;
    if (fRaw) return kPsMaxRawScale * qRaw;
    return kNaNF;
}

inline int16_t clampI16(int32_t v) noexcept {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}

inline float computeTimQMatch(bool validY, double yTrig, float topQ, float botQ) noexcept {
    if (validY && std::isfinite(yTrig)) {
        if (yTrig > 20.0) return topQ;
        if (yTrig < -20.0) return botQ;
    }
    // |yTrig| <= 20 or invalid/NaN yTrig -> fallback top + bot (matching s226_vault_extractor.cxx:2130-2131)
    return topQ + botQ;
}

// ── Simple Header-Only GRL Loader (FAIL-CLOSED; checks official CVMFS + grl/<name> bundle fallback) ──
struct SimpleGrl {
    std::unordered_map<int, std::vector<std::pair<long long, long long>>> stable;
    std::unordered_map<int, std::vector<std::pair<long long, long long>>> excluded;
    bool loaded{false};
    size_t nFilesLoaded{0};

    void loadJsonFiles(const std::vector<std::string>& paths) {
        for (const auto& p : paths) {
            if (p.empty()) continue;
            std::string resolved;
            if (std::filesystem::exists(p)) {
                resolved = p;
            } else {
                const std::string base = std::filesystem::path(p).filename().string();
                const std::array<std::string, 3> candidates = {{
                    std::string("grl/") + base,
                    std::string("AnalysisZipFramework/config/grl/") + base,
                    base
                }};
                for (const auto& cand : candidates) {
                    if (!cand.empty() && std::filesystem::exists(cand)) {
                        resolved = cand;
                        break;
                    }
                }
            }
            if (resolved.empty()) continue;
            std::ifstream ifs(resolved);
            if (!ifs.is_open()) continue;
            const json j = json::parse(ifs);
            if (!j.is_object()) continue;
            for (auto it = j.begin(); it != j.end(); ++it) {
                int rn = 0;
                try { rn = std::stoi(it.key()); } catch (...) { continue; }
                const auto& obj = it.value();
                if (!obj.is_object()) continue;
                if (obj.contains("stable_list") && obj.at("stable_list").is_array()) {
                    auto& vec = stable[rn];
                    for (const auto& seg : obj.at("stable_list")) {
                        if (!seg.is_object()) continue;
                        const double t0 = seg.value("start_utime", 0.0);
                        const double t1 = seg.value("stop_utime", 0.0);
                        if (t1 >= t0 && t0 > 0.0) {
                            vec.emplace_back(static_cast<long long>(std::floor(t0)),
                                             static_cast<long long>(std::ceil(t1)));
                        }
                    }
                }
                if (obj.contains("excluded_list") && obj.at("excluded_list").is_array()) {
                    auto& vec = excluded[rn];
                    for (const auto& seg : obj.at("excluded_list")) {
                        if (!seg.is_object()) continue;
                        const double t0 = seg.value("start_utime", 0.0);
                        const double t1 = seg.value("stop_utime", 0.0);
                        if (t1 >= t0 && t0 > 0.0) {
                            vec.emplace_back(static_cast<long long>(std::floor(t0)),
                                             static_cast<long long>(std::ceil(t1)));
                        }
                    }
                }
            }
            loaded = true;
            ++nFilesLoaded;
        }
    }

    bool isGood(int run, long long eventTime) const noexcept {
        if (!loaded) return false; // FAIL-CLOSED if no GRL loaded!
        auto itS = stable.find(run);
        if (itS == stable.end() || itS->second.empty()) return false;
        bool inStable = false;
        for (const auto& [a, b] : itS->second) {
            if (eventTime >= a && eventTime <= b) { inStable = true; break; }
        }
        if (!inStable) return false;
        auto itE = excluded.find(run);
        if (itE != excluded.end()) {
            for (const auto& [a, b] : itE->second) {
                if (eventTime >= a && eventTime <= b) return false;
            }
        }
        return true;
    }
};

struct PreVetoGmRunOffset {
    bool valid0{false};
    double t0_0{0.0};
    bool valid1{false};
    double t0_1{0.0};
};

std::unordered_map<int, PreVetoGmRunOffset> loadPreVetoGmOffsets(const std::string& path) {
    std::unordered_map<int, PreVetoGmRunOffset> out;
    if (path.empty()) return out;
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Pre-VetoGm offsets JSON not found: " + path);
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open pre-vetogm offsets JSON: " + path);
    }
    const json j = json::parse(ifs);
    const json* runsNode = nullptr;
    if (j.contains("runs") && j.at("runs").is_object()) runsNode = &j.at("runs");
    else if (j.contains("vetogm_calib") && j.at("vetogm_calib").is_object() &&
             j.at("vetogm_calib").contains("runs") && j.at("vetogm_calib").at("runs").is_object()) {
        runsNode = &j.at("vetogm_calib").at("runs");
    }
    if (!runsNode) return out;
    for (auto it = runsNode->begin(); it != runsNode->end(); ++it) {
        int rn = 0;
        try { rn = std::stoi(it.key()); } catch (...) { continue; }
        const auto& v = it.value();
        if (!v.is_object()) continue;
        PreVetoGmRunOffset off;
        // Fail-closed: missing or non-boolean "valid" defaults to false (consistent with submit/soa_builder/calib)
        const bool runValid = v.contains("valid") && v.at("valid").is_boolean() && v.at("valid").get<bool>();
        if (runValid && v.contains("gm0_t0_ns") && v.at("gm0_t0_ns").is_number()) {
            const double val = v.at("gm0_t0_ns").get<double>();
            const bool g0v = (!v.contains("gm0_valid")) ||
                             (v.at("gm0_valid").is_boolean() && v.at("gm0_valid").get<bool>());
            if (std::isfinite(val) && g0v) { off.valid0 = true; off.t0_0 = val; }
        }
        if (runValid && v.contains("gm1_t0_ns") && v.at("gm1_t0_ns").is_number()) {
            const double val = v.at("gm1_t0_ns").get<double>();
            const bool g1v = (!v.contains("gm1_valid")) ||
                             (v.at("gm1_valid").is_boolean() && v.at("gm1_valid").get<bool>());
            if (std::isfinite(val) && g1v) { off.valid1 = true; off.t0_1 = val; }
        }
        if (off.valid0 || off.valid1) out[rn] = off;
    }
    return out;
}

struct ManifestMeta {
    std::unordered_set<int> brokenPsP0013Runs;
    std::unordered_set<int> recoTagP0013Runs;
    std::unordered_set<int> deadVetoNuHvRuns = {20667, 20668, 20675, 20677};
    std::unordered_set<int> vetoGmActiveRuns;
    std::unordered_set<int> caloNuRuns;
    std::unordered_map<int, std::string> runPeriod;
    std::unordered_map<int, double> runLumiPb;
    std::vector<std::string> grlJsons;
};

ManifestMeta loadManifestMeta(const std::string& path) {
    ManifestMeta m;
    if (path.empty()) return m;
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Manifest JSON not found: " + path);
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open manifest JSON: " + path);
    }
    const json j = json::parse(ifs);
    if (j.contains("grl_jsons") && j.at("grl_jsons").is_array()) {
        for (const auto& s : j.at("grl_jsons")) {
            if (s.is_string()) m.grlJsons.push_back(s.get<std::string>());
        }
    }
    if (j.contains("runs") && j.at("runs").is_object()) {
        for (auto it = j.at("runs").begin(); it != j.at("runs").end(); ++it) {
            int r = 0;
            try { r = std::stoi(it.key()); } catch (...) { continue; }
            const auto& v = it.value();
            if (v.value("broken_ps_p0013", false)) m.brokenPsP0013Runs.insert(r);
            if (v.value("reco_tag", std::string("")) == "2025/p0013") m.recoTagP0013Runs.insert(r);
            if (v.value("dead_vetonu_hv", false)) m.deadVetoNuHvRuns.insert(r);
            if (v.value("vetogm_active", false)) m.vetoGmActiveRuns.insert(r);
            if (v.value("is_calonu", false)) m.caloNuRuns.insert(r);
            if (v.contains("period") && v.at("period").is_string()) {
                m.runPeriod[r] = v.at("period").get<std::string>();
            }
            if (v.contains("lumi_pb_inverse") && v.at("lumi_pb_inverse").is_number()) {
                m.runLumiPb[r] = v.at("lumi_pb_inverse").get<double>();
            }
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
    if (j.contains("runs") && j.at("runs").is_object()) {
        for (auto it = j.at("runs").begin(); it != j.at("runs").end(); ++it) {
            try { runs.insert(std::stoi(it.key())); } catch (...) {}
        }
    }
    return runs;
}

// ── Exact 5-Layer Fail-Closed Blinding Firewall (Layers 1–5) ──────────────────

struct BlindingEvalInput {
    bool isMC{false};
    bool isTier2RawPhys{false}; // true for data_vetogm / data_wide; false for vault
    bool isVaultV5LowPz{false}; // true only for Vault V5 prescaled low-pz rows
    int32_t run{0};
    uint8_t periodId{255};
    int32_t distColl{0};
    int32_t longTracks{0};
    uint8_t regionS227{REG_NONE};

    // Downstream scintillators
    float v20Charge{0.0f};
    float v21Charge{0.0f};
    double leadYatTrig{kNaN};
    float timTopCharge{0.0f};
    float timBotCharge{0.0f};
    float timQMatch{0.0f};
    float ps0ChargeEff{0.0f};
    float ps1ChargeEff{0.0f};
    float ps0ChargeMaxRaw{0.0f};
    float ps1ChargeMaxRaw{0.0f};

    // Lead track kinematics & geometry
    double pz0GeV{kNaN};
    uint32_t nLayers{0};
    double ndof{kNaN};
    double chi2Ndf{kNaN};
    double rMax{kNaN};
    double rIft{kNaN};
    double rVn{kNaN};
    double thetaMrad{kNaN};

    // VetoNu charges & timing
    bool hasRed{false};
    float q0Raw{kNaNF};
    float q1Raw{kNaNF};
    float q0Red{-1.0f}; // NaN if missing/invalid when hasRed==true; -1.0f when !hasRed
    float q1Red{-1.0f};
    bool hasCalibratedTime{false};
    bool downValid{false};
    bool downNoPs23Valid{false};
    bool vn0Valid{false};
    bool vn1Valid{false};
    double dt0{kNaN};
    double dt1{kNaN};
    double dt0NoPs23{kNaN};
    double dt1NoPs23{kNaN};
    double rawDelayMax{kNaN};

    // VetoGm (Pass-0 calibrated only!)
    bool hasVetoGm{false};
    bool vetoGmActive{false};
    bool deadVnHv{false};
    bool gm0OffsetValid{false};
    bool gm1OffsetValid{false};
    float gm0QRaw{kNaNF};
    float gm1QRaw{kNaNF};
    double gm0DtCal{kNaN};
    double gm1DtCal{kNaN};
};

struct BlindingEvalResult {
    bool inKinSrSuperset{false};
    bool inEmax{false};
    bool inAProm{false};
    bool inEAtlas{false};
    bool isW1Prompt2H{false};
    bool isW2NegMirror{false};
    bool isW3VetoGmPrompt{false};
    bool isW4OneHitPrompt{false};
    bool isW5LegacyCr{false};
    bool blindedNoPs23{false};

    bool dropL1{false};
    bool blindL2{false};
    bool blindL3{false};
    bool blindL4{false};
    bool violationL5{false};

    bool shouldHardDropInTier2() const noexcept {
        return dropL1 || blindL2 || blindL3 || blindL4 || violationL5;
    }
    bool anyBlindMask() const noexcept {
        return dropL1 || blindL2 || blindL3 || blindL4 || violationL5;
    }
};

BlindingEvalResult evaluateBlindingFirewall(const BlindingEvalInput& in) noexcept {
    BlindingEvalResult out{};

    // Layer-5 region-tag boundary check applies even before MC exemption on tagged data rows
    if (!in.isMC) {
        if (in.regionS227 == REG_CR_ULTRALOWPZ &&
            !(std::isfinite(in.pz0GeV) && in.pz0GeV >= 12.0 && in.pz0GeV <= 40.0)) {
            out.violationL5 = true;
        }
        if ((in.regionS227 == REG_CR_LOWPZ || in.regionS227 == REG_CR_LOWPZ_OUTER ||
             in.regionS227 == REG_CR_LOWPZ_EDGE) &&
            !(std::isfinite(in.pz0GeV) && in.pz0GeV < 100.0)) {
            out.violationL5 = true;
        }
    }

    // Kinematics & geometry envelopes (computed for both MC and Data to set flags_s227 uniformly)
    const bool finKin = std::isfinite(in.pz0GeV) && std::isfinite(in.ndof) &&
                        std::isfinite(in.chi2Ndf) && std::isfinite(in.rMax) &&
                        std::isfinite(in.rIft) && std::isfinite(in.rVn) &&
                        std::isfinite(in.thetaMrad);

    // Build TimingBlinding::EventKinematicsAndVeto structs (redQ & no-redQ; nomTim & tim_q_match; ps_eff | ps_maxraw)
    TimingBlinding::EventKinematicsAndVeto evRed{};
    evRed.isMC = in.isMC;
    evRed.distanceToCollidingBCID = in.distColl;
    evRed.longTracks = in.longTracks;
    evRed.veto20Charge = in.v20Charge;
    evRed.veto21Charge = in.v21Charge;
    evRed.leadYatTrig = in.leadYatTrig;
    evRed.timingChargeTop = in.timTopCharge;
    evRed.timingChargeBottom = in.timBotCharge;
    // Superset of ps_eff and ps_maxraw: isKinematicSignalRegion ORs preshowerCharge > 2.5 and preshowerChargeEff > 2.5
    evRed.preshower0Charge = in.ps0ChargeEff;
    evRed.preshower1Charge = in.ps1ChargeEff;
    evRed.preshower0ChargeEff = in.ps0ChargeMaxRaw;
    evRed.preshower1ChargeEff = in.ps1ChargeMaxRaw;
    evRed.leadPz0GeV = in.pz0GeV;
    evRed.leadNLayers = in.nLayers;
    evRed.leadNDoF = in.ndof;
    evRed.leadChi2NDF = in.chi2Ndf;
    evRed.leadRMax = in.rMax;
    evRed.leadRIFT = in.rIft;
    evRed.leadRVetoNu = in.rVn;
    evRed.leadThetaMrad = in.thetaMrad;
    evRed.vetoNu0RawCharge = in.q0Raw;
    evRed.vetoNu1RawCharge = in.q1Raw;
    evRed.vetoNu0ReducedCharge = in.hasRed
        ? ((!std::isfinite(in.q0Red) || in.q0Red <= -50000.0f) ? kNaNF : in.q0Red)
        : -1.0f;
    evRed.vetoNu1ReducedCharge = in.hasRed
        ? ((!std::isfinite(in.q1Red) || in.q1Red <= -50000.0f) ? kNaNF : in.q1Red)
        : -1.0f;

    TimingBlinding::EventKinematicsAndVeto evNoRed = evRed;
    evNoRed.vetoNu0ReducedCharge = -1.0f;
    evNoRed.vetoNu1ReducedCharge = -1.0f;

    TimingBlinding::EventKinematicsAndVeto evRedMatch = evRed;
    evRedMatch.leadYatTrig = 0.0;
    evRedMatch.timingChargeTop = in.timQMatch;
    evRedMatch.timingChargeBottom = 0.0f;

    TimingBlinding::EventKinematicsAndVeto evNoRedMatch = evRedMatch;
    evNoRedMatch.vetoNu0ReducedCharge = -1.0f;
    evNoRedMatch.vetoNu1ReducedCharge = -1.0f;

    out.inKinSrSuperset =
        TimingBlinding::isKinematicSignalRegion(evRed) ||
        TimingBlinding::isKinematicSignalRegion(evRedMatch) ||
        (in.regionS227 == REG_KIN_SR);

    out.inEmax = finKin &&
        (in.pz0GeV > 100.0) && (in.nLayers >= 7u) && (in.ndof >= 9.0) && (in.chi2Ndf < 15.0) &&
        (in.rMax < 125.0) && (in.rIft < 118.0) && (in.rVn < 120.0) && (in.thetaMrad < 45.0);
    out.inAProm = out.inEmax && !out.inKinSrSuperset;

    // Expanded Atlas envelope E_atlas (NO downstream scintillator requirement -> fail-closed! pz0 >= 45.0 inclusive!)
    out.inEAtlas = finKin &&
        (in.pz0GeV >= 45.0) && (in.nLayers >= 6u) && (in.ndof >= 6.0) && (in.chi2Ndf < 20.0) &&
        (in.rMax < 165.0) && (in.rIft < 155.0) && (in.rVn < 165.0) && (in.thetaMrad < 85.0);

    // Whitelisted orthogonal streams W1–W5
    if (in.hasCalibratedTime) {
        const bool qRaw30 = std::isfinite(in.q0Raw) && in.q0Raw >= 30.0f &&
                            std::isfinite(in.q1Raw) && in.q1Raw >= 30.0f;
        const bool qRed30 = !in.hasRed ||
            (std::isfinite(evRed.vetoNu0ReducedCharge) && evRed.vetoNu0ReducedCharge >= 30.0f &&
             std::isfinite(evRed.vetoNu1ReducedCharge) && evRed.vetoNu1ReducedCharge >= 30.0f);
        const bool fitsBoth = in.downValid && in.downNoPs23Valid && in.vn0Valid && in.vn1Valid &&
            std::isfinite(in.dt0) && std::isfinite(in.dt1) &&
            std::isfinite(in.dt0NoPs23) && std::isfinite(in.dt1NoPs23) &&
            in.dt0 <= 1.5 && in.dt1 <= 1.5 &&
            in.dt0NoPs23 <= 1.5 && in.dt1NoPs23 <= 1.5;
        out.isW1Prompt2H = qRaw30 && qRed30 && fitsBoth;

        const bool anyQRaw30 = (std::isfinite(in.q0Raw) && in.q0Raw >= 30.0f) ||
                               (std::isfinite(in.q1Raw) && in.q1Raw >= 30.0f);
        out.isW2NegMirror = anyQRaw30 && in.downValid && in.downNoPs23Valid &&
            in.vn0Valid && in.vn1Valid &&
            std::isfinite(in.dt0) && std::isfinite(in.dt1) &&
            std::isfinite(in.dt0NoPs23) && std::isfinite(in.dt1NoPs23) &&
            (std::min(in.dt0, in.dt1) < -1.8) && (std::max(in.dt0, in.dt1) <= 1.5) &&
            (std::max(in.dt0NoPs23, in.dt1NoPs23) <= 1.5);
    } else {
        out.isW1Prompt2H = std::isfinite(in.q0Raw) && in.q0Raw >= 40.0f &&
            std::isfinite(in.q1Raw) && in.q1Raw >= 40.0f &&
            std::isfinite(in.rawDelayMax) && in.rawDelayMax <= 0.5;
        out.isW2NegMirror = false;
    }

    // W3: VetoGm-Prompt (STRICTLY requires Pass-0 offset -> fail-closed false if missing!)
    if (in.vetoGmActive && !in.deadVnHv) {
        const bool gm0Prompt = in.gm0OffsetValid &&
            std::isfinite(in.gm0QRaw) && in.gm0QRaw >= 30.0f &&
            std::isfinite(in.gm0DtCal) && std::abs(in.gm0DtCal) < 4.5;
        const bool gm1Prompt = in.gm1OffsetValid &&
            std::isfinite(in.gm1QRaw) && in.gm1QRaw >= 30.0f &&
            std::isfinite(in.gm1DtCal) && std::abs(in.gm1DtCal) < 4.5;
        out.isW3VetoGmPrompt = gm0Prompt || gm1Prompt;
    }

    // W4: 1-Hit-Prompt (strictly outside Kin-SR_nom and A_prom)
    if (!out.inKinSrSuperset && !out.inAProm && in.hasCalibratedTime && in.downValid) {
        const bool tag0 = std::isfinite(in.q0Raw) && in.q0Raw >= 60.0f &&
            in.vn0Valid && std::isfinite(in.dt0) && std::abs(in.dt0) <= 1.2 &&
            std::isfinite(in.q1Raw) && in.q1Raw < 30.0f;
        const bool tag1 = std::isfinite(in.q1Raw) && in.q1Raw >= 60.0f &&
            in.vn1Valid && std::isfinite(in.dt1) && std::abs(in.dt1) <= 1.2 &&
            std::isfinite(in.q0Raw) && in.q0Raw < 30.0f;
        out.isW4OneHitPrompt = (tag0 != tag1);
    }

    // W5: Legacy-unblinded Stage 226 & PRD CRs
    if (finKin) {
        const bool crGeomFar = (in.pz0GeV > 100.0) &&
            (in.rVn < 120.0 && in.rMax < 135.0 && in.rIft < 135.0 && in.thetaMrad < 55.0) &&
            (in.rMax >= 125.0 || in.rIft >= 118.0 || in.thetaMrad >= 45.0);
        const bool crEdgeVn = (in.pz0GeV > 100.0) &&
            ((in.rVn >= 120.0 && in.rMax < 95.0 && in.rIft < 95.0 && in.thetaMrad < 25.0) ||
             (in.rVn > 120.0 && in.thetaMrad > 25.0));
        const bool crHaloVn = (in.pz0GeV > 100.0) && in.hasVetoGm &&
            (in.rVn >= 120.0 && in.rVn < 280.0 && in.rMax < 135.0 && in.rIft < 135.0 && in.thetaMrad < 55.0);
        const bool crUltraLowPz = (in.pz0GeV >= 12.0 && in.pz0GeV <= 40.0);
        const bool vaultV5LowPz = (!in.isTier2RawPhys && in.isVaultV5LowPz &&
            in.pz0GeV >= 25.0 && in.pz0GeV < 100.0);
        out.isW5LegacyCr = crGeomFar || crEdgeVn || crHaloVn || crUltraLowPz || vaultV5LowPz;
    }

    // MC and non-colliding Data are exempt from Layers 1–4
    if (in.isMC || in.distColl != 0) {
        return out;
    }

    // ── LAYER 1: Frozen v2.0-stage219-strict (logical OR over red/noRed, nomTim/matchTim, WithPS23/NoPS23) ──
    // Fail-closed: non-finite VetoNu raw/reduced charge invalidates layer timing even if vnValid=true & dt=0!
    const bool effVn0Valid = in.vn0Valid && std::isfinite(in.q0Raw) &&
        (!in.hasRed || std::isfinite(evRed.vetoNu0ReducedCharge));
    const bool effVn1Valid = in.vn1Valid && std::isfinite(in.q1Raw) &&
        (!in.hasRed || std::isfinite(evRed.vetoNu1ReducedCharge));
    bool l1 = false;
    if (in.hasCalibratedTime) {
        const bool bWith =
            TimingBlinding::isBlindedSRZoneB(evRed, true, in.downValid, effVn0Valid, in.dt0, effVn1Valid, in.dt1) ||
            TimingBlinding::isBlindedSRZoneB(evNoRed, true, in.downValid, effVn0Valid, in.dt0, effVn1Valid, in.dt1) ||
            TimingBlinding::isBlindedSRZoneB(evRedMatch, true, in.downValid, effVn0Valid, in.dt0, effVn1Valid, in.dt1) ||
            TimingBlinding::isBlindedSRZoneB(evNoRedMatch, true, in.downValid, effVn0Valid, in.dt0, effVn1Valid, in.dt1);
        const bool bNoPs =
            TimingBlinding::isBlindedSRZoneB(evRed, true, in.downNoPs23Valid, effVn0Valid, in.dt0NoPs23, effVn1Valid, in.dt1NoPs23) ||
            TimingBlinding::isBlindedSRZoneB(evNoRed, true, in.downNoPs23Valid, effVn0Valid, in.dt0NoPs23, effVn1Valid, in.dt1NoPs23) ||
            TimingBlinding::isBlindedSRZoneB(evRedMatch, true, in.downNoPs23Valid, effVn0Valid, in.dt0NoPs23, effVn1Valid, in.dt1NoPs23) ||
            TimingBlinding::isBlindedSRZoneB(evNoRedMatch, true, in.downNoPs23Valid, effVn0Valid, in.dt0NoPs23, effVn1Valid, in.dt1NoPs23);
        out.blindedNoPs23 = bNoPs;
        l1 = bWith || bNoPs;
    } else {
        l1 = TimingBlinding::isBlindedSRZoneB(evRed, false, false, false, kNaN, false, kNaN, in.rawDelayMax) ||
             TimingBlinding::isBlindedSRZoneB(evNoRed, false, false, false, kNaN, false, kNaN, in.rawDelayMax) ||
             TimingBlinding::isBlindedSRZoneB(evRedMatch, false, false, false, kNaN, false, kNaN, in.rawDelayMax) ||
             TimingBlinding::isBlindedSRZoneB(evNoRedMatch, false, false, false, kNaN, false, kNaN, in.rawDelayMax);
    }

    // Explicit defense-in-depth for regionS227 == REG_KIN_SR
    if (!l1 && out.inKinSrSuperset) {
        const bool act0 = TimingBlinding::isVetoNuZoneBActive(evRed.vetoNu0RawCharge, evRed.vetoNu0ReducedCharge) ||
                          TimingBlinding::isVetoNuZoneBActive(evNoRed.vetoNu0RawCharge, evNoRed.vetoNu0ReducedCharge);
        const bool act1 = TimingBlinding::isVetoNuZoneBActive(evRed.vetoNu1RawCharge, evRed.vetoNu1ReducedCharge) ||
                          TimingBlinding::isVetoNuZoneBActive(evNoRed.vetoNu1RawCharge, evNoRed.vetoNu1ReducedCharge);
        if (act0 || act1) {
            if (in.hasCalibratedTime) {
                if (!in.downValid || !in.downNoPs23Valid) l1 = true;
                if (act0 && (!effVn0Valid || !std::isfinite(in.dt0) || in.dt0 > 1.5 ||
                             !std::isfinite(in.dt0NoPs23) || in.dt0NoPs23 > 1.5)) l1 = true;
                if (act1 && (!effVn1Valid || !std::isfinite(in.dt1) || in.dt1 > 1.5 ||
                             !std::isfinite(in.dt1NoPs23) || in.dt1NoPs23 > 1.5)) l1 = true;
            } else {
                if (!std::isfinite(in.rawDelayMax) || in.rawDelayMax > 0.5) l1 = true;
            }
        }
    }
    out.dropL1 = l1;

    // ── LAYER 2: Kin-SR_nom [9.6, 30) pC delayed ──
    if (out.inKinSrSuperset) {
        const bool q0Band = !std::isfinite(in.q0Raw) || (in.q0Raw >= 9.6f && in.q0Raw < 30.0f) ||
            (in.hasRed && (!std::isfinite(evRed.vetoNu0ReducedCharge) ||
                           (evRed.vetoNu0ReducedCharge >= 9.6f && evRed.vetoNu0ReducedCharge < 30.0f)));
        const bool q1Band = !std::isfinite(in.q1Raw) || (in.q1Raw >= 9.6f && in.q1Raw < 30.0f) ||
            (in.hasRed && (!std::isfinite(evRed.vetoNu1ReducedCharge) ||
                           (evRed.vetoNu1ReducedCharge >= 9.6f && evRed.vetoNu1ReducedCharge < 30.0f)));
        if (q0Band || q1Band) {
            if (in.hasCalibratedTime) {
                const bool bad0 = q0Band && (!effVn0Valid || !std::isfinite(in.dt0) || in.dt0 > 1.5 ||
                                             !std::isfinite(in.dt0NoPs23) || in.dt0NoPs23 > 1.5);
                const bool bad1 = q1Band && (!effVn1Valid || !std::isfinite(in.dt1) || in.dt1 > 1.5 ||
                                             !std::isfinite(in.dt1NoPs23) || in.dt1NoPs23 > 1.5);
                if (!in.downValid || !in.downNoPs23Valid || bad0 || bad1) {
                    out.blindL2 = true;
                }
            } else {
                if (!std::isfinite(in.rawDelayMax) || in.rawDelayMax > 0.5) {
                    out.blindL2 = true;
                }
            }
        }
    }

    // ── LAYER 3: Stage 226 A_prom = E_max \ Kin-SR_nom, non-Prompt-2H ──
    if (out.inAProm && !out.isW1Prompt2H) {
        out.blindL3 = true;
    }

    // ── LAYER 4: Stage 227 A_atlas_new relaxed-cut firewall ──
    // 1) Inside Tier-2A/2B, 2025-2026 (or unknown periodId >= 5, fail-closed!) Kin-SR_nom Zone A (non-W1/W2) is strictly blinded & dropped!
    if (in.isTier2RawPhys && out.inKinSrSuperset && (in.periodId >= 5)) {
        if (!out.isW1Prompt2H && !out.isW2NegMirror) {
            out.blindL4 = true;
        }
    }
    // 2) Dead-zone buffer pz0 in (40, 45) GeV in Tier-2A/2B (fail-closed unless W1..W4!)
    if (in.isTier2RawPhys && std::isfinite(in.pz0GeV) && in.pz0GeV > 40.0 && in.pz0GeV < 45.0) {
        if (!(out.isW1Prompt2H || out.isW2NegMirror || out.isW3VetoGmPrompt || out.isW4OneHitPrompt)) {
            out.blindL4 = true;
        }
    }
    // 3) Inside E_atlas \ (Kin-SR_nom U A_prom):
    if (out.inEAtlas && !out.inKinSrSuperset && !out.inAProm) {
        if (in.isTier2RawPhys) {
            // In Tier-2A/2B, [45, 100] GeV is kept ONLY if W1..W4 (never W5!).
            // For pz0 > 100 GeV, W1..W5 are allowed.
            const bool allowedW5 = (std::isfinite(in.pz0GeV) && in.pz0GeV > 100.0) && out.isW5LegacyCr;
            if (!(out.isW1Prompt2H || out.isW2NegMirror || out.isW3VetoGmPrompt ||
                  out.isW4OneHitPrompt || allowedW5)) {
                out.blindL4 = true;
            }
        } else {
            // Vault mode: W1..W5 (including V5 prescaled low-pz) are unblinded
            if (!(out.isW1Prompt2H || out.isW2NegMirror || out.isW3VetoGmPrompt ||
                  out.isW4OneHitPrompt || out.isW5LegacyCr)) {
                out.blindL4 = true;
            }
        }
    }

    return out;
}

// ── Mandatory 20-Case Synthetic Blinding-Injection Self-Test (12 Core + 5 R2 + 3 NC) ──
int runSelfTestBlinding() {
    auto makeBaseKinSr = []() {
        BlindingEvalInput b{};
        b.isMC = false;
        b.isTier2RawPhys = true;
        b.run = 20170;
        b.periodId = 6; // 2025_p0014
        b.distColl = 0;
        b.longTracks = 1;
        b.regionS227 = REG_KIN_SR;
        b.v20Charge = 80.0f;
        b.v21Charge = 80.0f;
        b.leadYatTrig = 50.0;
        b.timTopCharge = 80.0f;
        b.timBotCharge = 0.0f;
        b.timQMatch = 80.0f;
        b.ps0ChargeEff = 10.0f;
        b.ps1ChargeEff = 10.0f;
        b.ps0ChargeMaxRaw = 10.0f;
        b.ps1ChargeMaxRaw = 10.0f;
        b.pz0GeV = 150.0;
        b.nLayers = 8;
        b.ndof = 12.0;
        b.chi2Ndf = 2.0;
        b.rMax = 50.0;
        b.rIft = 50.0;
        b.rVn = 50.0;
        b.thetaMrad = 10.0;
        b.hasRed = true;
        b.q0Raw = 80.0f;
        b.q1Raw = 80.0f;
        b.q0Red = 80.0f;
        b.q1Red = 80.0f;
        b.hasCalibratedTime = true;
        b.downValid = true;
        b.downNoPs23Valid = true;
        b.vn0Valid = true;
        b.vn1Valid = true;
        b.dt0 = 0.2;
        b.dt1 = 0.2;
        b.dt0NoPs23 = 0.2;
        b.dt1NoPs23 = 0.2;
        b.rawDelayMax = 0.1;
        return b;
    };

    int nFail = 0;
    auto checkCase = [&](int idx, const char* desc, bool got, bool expected) {
        const bool ok = (got == expected);
        std::cout << "[self-test-blinding] Case " << idx << " (" << desc << "): "
                  << (ok ? "PASS" : "FAIL")
                  << " (got=" << (got ? "BLOCKED" : "PASSED")
                  << ", expected=" << (expected ? "BLOCKED" : "PASSED") << ")\n";
        if (!ok) ++nFail;
    };

    // Case 1: L1 Kin-SR_nom, q0_raw=45, dt0=+1.51 ns -> DROP
    { auto c = makeBaseKinSr(); c.q0Raw = 45.0f; c.q0Red = 45.0f; c.dt0 = 1.51; c.dt0NoPs23 = 1.51;
      auto r = evaluateBlindingFirewall(c); checkCase(1, "L1 q0_raw=45 dt0=+1.51", r.dropL1, true); }
    // Case 2: L1 Kin-SR_nom, q0_raw=10, q0_red=31, dt0=+2.0 ns -> DROP
    { auto c = makeBaseKinSr(); c.q0Raw = 10.0f; c.q0Red = 31.0f; c.dt0 = 2.0; c.dt0NoPs23 = 2.0;
      auto r = evaluateBlindingFirewall(c); checkCase(2, "L1 q0_raw=10 q0_red=31 dt0=+2.0", r.dropL1, true); }
    // Case 3: L1 Kin-SR_nom, q0_raw=NaN, dt0=0.0 ns -> DROP (fail-closed even if vn0Valid=true!)
    { auto c = makeBaseKinSr(); c.q0Raw = kNaNF; c.vn0Valid = true; c.dt0 = 0.0; c.dt0NoPs23 = 0.0;
      auto r = evaluateBlindingFirewall(c); checkCase(3, "L1 q0_raw=NaN dt0=0.0 fail-closed", r.dropL1, true); }
    // Case 4: L1 Kin-SR_nom, dt0_withPS23=+0.2 ns, dt0_noPS23=+1.8 ns -> DROP
    { auto c = makeBaseKinSr(); c.dt0 = 0.2; c.dt0NoPs23 = 1.8;
      auto r = evaluateBlindingFirewall(c); checkCase(4, "L1 dt0_withPS23=+0.2 dt0_noPS23=+1.8", r.dropL1 && r.blindedNoPs23, true); }
    // Case 5: L1 Kin-SR_nom, ps0_eff=2.4, ps0_maxraw=3.0, q0_raw=50, dt0=+2.0 ns -> DROP
    { auto c = makeBaseKinSr(); c.regionS227 = REG_NONE; c.ps0ChargeEff = 2.4f; c.ps0ChargeMaxRaw = 3.0f;
      c.q0Raw = 50.0f; c.q0Red = 50.0f; c.dt0 = 2.0; c.dt0NoPs23 = 2.0;
      auto r = evaluateBlindingFirewall(c); checkCase(5, "L1 ps0_eff=2.4 ps0_maxraw=3.0 dt0=+2.0", r.dropL1, true); }
    // Case 6: L1 Kin-SR_nom, uncalibrated, q0_raw=50, rawDelayMax=+0.51 ns -> DROP
    { auto c = makeBaseKinSr(); c.hasCalibratedTime = false; c.q0Raw = 50.0f; c.rawDelayMax = 0.51;
      auto r = evaluateBlindingFirewall(c); checkCase(6, "L1 uncalibrated rawDelayMax=+0.51", r.dropL1, true); }
    // Case 7: L2 Kin-SR_nom, q0_raw=9.7, dt0=+1.6 ns -> DROP
    { auto c = makeBaseKinSr(); c.hasRed = false; c.q0Raw = 9.7f; c.q1Raw = 1.0f; c.q0Red = -1.0f; c.q1Red = -1.0f;
      c.dt0 = 1.6; c.dt0NoPs23 = 1.6;
      auto r = evaluateBlindingFirewall(c); checkCase(7, "L2 Kin-SR q0_raw=9.7 dt0=+1.6", r.blindL2, true); }
    // Case 8: L3 A_prom (r_max=110, pz0=150), Zone A (q0_raw=1, q1_raw=1) -> DROP
    { auto c = makeBaseKinSr(); c.regionS227 = REG_CR_GEOM_OUTER; c.rMax = 110.0; c.pz0GeV = 150.0;
      c.q0Raw = 1.0f; c.q1Raw = 1.0f; c.q0Red = 1.0f; c.q1Red = 1.0f;
      auto r = evaluateBlindingFirewall(c); checkCase(8, "L3 A_prom r_max=110 Zone A", r.blindL3, true); }
    // Case 9: L4 A_atlas_new (r_max=150, pz0=150), Zone A (q=0), VetoGm off -> DROP
    { auto c = makeBaseKinSr(); c.regionS227 = REG_NONE; c.rMax = 150.0; c.pz0GeV = 150.0;
      c.q0Raw = 0.0f; c.q1Raw = 0.0f; c.q0Red = 0.0f; c.q1Red = 0.0f; c.vetoGmActive = false;
      auto r = evaluateBlindingFirewall(c); checkCase(9, "L4 A_atlas_new r_max=150 VetoGm off", r.blindL4, true); }
    // Case 10: L4 A_atlas_new (r_max=150, pz0=150), VetoGm hit +38 ns late -> DROP
    { auto c = makeBaseKinSr(); c.regionS227 = REG_NONE; c.rMax = 150.0; c.pz0GeV = 150.0;
      c.q0Raw = 0.0f; c.q1Raw = 0.0f; c.q0Red = 0.0f; c.q1Red = 0.0f;
      c.vetoGmActive = true; c.gm0OffsetValid = true; c.gm0QRaw = 80.0f; c.gm0DtCal = 38.0;
      auto r = evaluateBlindingFirewall(c); checkCase(10, "L4 A_atlas_new VetoGm +38 ns late", r.blindL4, true); }
    // Case 11: L4 pz0=50.0 GeV ([45,100)), r_max=80, Zone A (non-W1..W4) -> DROP
    { auto c = makeBaseKinSr(); c.regionS227 = REG_NONE; c.pz0GeV = 50.0; c.rMax = 80.0;
      c.q0Raw = 1.0f; c.q1Raw = 1.0f; c.q0Red = 1.0f; c.q1Red = 1.0f;
      auto r = evaluateBlindingFirewall(c); checkCase(11, "L4 pz0=50.0 Zone A Tier-2", r.blindL4, true); }
    // Case 12: L5 REG_CR_ULTRALOWPZ with pz0=40.5 OR REG_CR_LOWPZ with pz0=100.01 -> ABORT
    { auto c1 = makeBaseKinSr(); c1.regionS227 = REG_CR_ULTRALOWPZ; c1.pz0GeV = 40.5;
      auto c2 = makeBaseKinSr(); c2.regionS227 = REG_CR_LOWPZ; c2.pz0GeV = 100.01;
      auto r1 = evaluateBlindingFirewall(c1);
      auto r2 = evaluateBlindingFirewall(c2);
      checkCase(12, "L5 REG_CR_ULTRALOWPZ(40.5) & REG_CR_LOWPZ(100.01)", r1.violationL5 && r2.violationL5, true); }

    // 3 Negative Controls: MC, NonColliding, Prompt-2H -> PASS
    { auto c = makeBaseKinSr(); c.isMC = true; c.dt0 = 5.0; c.dt0NoPs23 = 5.0;
      auto r = evaluateBlindingFirewall(c); checkCase(13, "NC1 isMC=true dt0=+5.0", r.anyBlindMask(), false); }
    { auto c = makeBaseKinSr(); c.distColl = 5; c.dt0 = 5.0; c.dt0NoPs23 = 5.0;
      auto r = evaluateBlindingFirewall(c); checkCase(14, "NC2 NonColl dist_coll=5", r.anyBlindMask(), false); }
    { auto c = makeBaseKinSr(); c.dt0 = 0.3; c.dt1 = 0.2; c.dt0NoPs23 = 0.3; c.dt1NoPs23 = 0.2;
      auto r = evaluateBlindingFirewall(c); checkCase(15, "NC3 Prompt-2H dt=+0.3", r.anyBlindMask(), false); }

    // Additional R2 hardening regressions (dead-zone 42.5 / 45.0, periodId=255, unthresholded W2, cal downValid=false)
    { auto c = makeBaseKinSr(); c.regionS227 = REG_NONE; c.pz0GeV = 42.5; c.rMax = 80.0; c.q0Raw = 1.0f; c.q1Raw = 1.0f; c.q0Red = 1.0f; c.q1Red = 1.0f;
      auto r = evaluateBlindingFirewall(c); checkCase(16, "R2 L4 dead-zone pz0=42.5 Tier-2", r.blindL4, true); }
    { auto c = makeBaseKinSr(); c.regionS227 = REG_NONE; c.pz0GeV = 45.0; c.rMax = 80.0; c.q0Raw = 1.0f; c.q1Raw = 1.0f; c.q0Red = 1.0f; c.q1Red = 1.0f;
      auto r = evaluateBlindingFirewall(c); checkCase(17, "R2 L4 boundary pz0=45.0 E_atlas", r.inEAtlas && r.blindL4, true); }
    { auto c = makeBaseKinSr(); c.periodId = 255; c.q0Raw = 1.0f; c.q1Raw = 1.0f; c.q0Red = 1.0f; c.q1Red = 1.0f;
      auto r = evaluateBlindingFirewall(c); checkCase(18, "R2 L4 unknown periodId=255 fail-closed", r.blindL4, true); }
    { auto c = makeBaseKinSr(); c.q0Raw = 1.0f; c.q1Raw = 1.0f; c.q0Red = 1.0f; c.q1Red = 1.0f; c.dt0 = -3.0; c.dt1 = 0.2; c.dt0NoPs23 = -3.0; c.dt1NoPs23 = 0.2;
      auto r = evaluateBlindingFirewall(c); checkCase(19, "R2 L4 W2 requires q>=30", !r.isW2NegMirror && r.blindL4, true); }
    { auto c = makeBaseKinSr(); c.hasCalibratedTime = true; c.downValid = false; c.dt0 = kNaN; c.dt1 = kNaN; c.rawDelayMax = 0.1;
      auto r = evaluateBlindingFirewall(c); checkCase(20, "R2 L1 calibrated downValid=false fail-closed", r.dropL1, true); }

    std::cout << "[self-test-blinding] Summary: " << (20 - nFail) << "/20 passed.\n";
    return (nFail == 0) ? 0 : 2;
}

// ── Schema 22701 Output Row (62 Base + 16 MC Truth Columns) ───────────────────

struct S227EventRow {
    // Identity / Meta (8)
    Int_t run{0};
    ULong64_t event_id{0};
    UChar_t period_id{255};
    UChar_t region_s227{0};
    UChar_t source_id{0};
    UInt_t flags_s227{0};
    Short_t dist_coll{0};
    Short_t dist_unp_min{9999};

    // Weights (2) — strict FP64
    Double_t weight{1.0};
    Double_t weight_raw{1.0};

    // VetoNu (10)
    Float_t q0_raw{kNaNF};
    Float_t q1_raw{kNaNF};
    Float_t q0_red{-1.0f};
    Float_t q1_red{-1.0f};
    Float_t dt0{kNaNF};
    Float_t dt1{kNaNF};
    Float_t dt0_nops23{kNaNF};
    Float_t dt1_nops23{kNaNF};
    Float_t raw_delay_max{kNaNF};
    UChar_t vn_status{0};

    // VetoGm (4)
    Float_t gm0_q_raw{kNaNF};
    Float_t gm1_q_raw{kNaNF};
    Float_t gm0_dt_raw{kNaNF};
    Float_t gm1_dt_raw{kNaNF};

    // Downstream Scint & Calo (13)
    Float_t v10_q_raw{kNaNF};
    Float_t v11_q_raw{kNaNF};
    Float_t v20_q{kNaNF};
    Float_t v21_q{kNaNF};
    Float_t tim_q_match{kNaNF};
    Float_t dy_tim_mm{kNaNF};
    Float_t ps0_q{kNaNF};
    Float_t ps1_q{kNaNF};
    Float_t ps0_q_maxraw{kNaNF};
    Float_t ps1_q_maxraw{kNaNF};
    Float_t ps2_q_raw{kNaNF};
    Float_t ps3_q_raw{kNaNF};
    Float_t calo_q_sum{kNaNF};

    // Muon / Calo / Cluster / TOF (6)
    Float_t mu0_q_raw{kNaNF};
    Float_t mu1_q_raw{kNaNF};
    Float_t calo_e_em_gev{kNaNF};
    Short_t n_clusters0{-1};
    UChar_t in_station0{255};
    Float_t dt_tof_ps_v2{kNaNF};

    // Lead Track Kinematics & Geometry (19)
    Float_t p0_gev{kNaNF};
    Float_t pz0_gev{kNaNF};
    Float_t px0_gev{kNaNF};
    Float_t py0_gev{kNaNF};
    Char_t charge{0};
    UChar_t n_layers{0};
    Float_t ndof{kNaNF};
    Float_t chi2_ndf{kNaNF};
    Float_t theta_mrad{kNaNF};
    Float_t r_max{kNaNF};
    Float_t r_ift{kNaNF};
    Float_t x_ift{kNaNF};
    Float_t y_ift{kNaNF};
    Float_t r_vn{kNaNF};
    Float_t x_vn{kNaNF};
    Float_t y_vn{kNaNF};
    Float_t x_v1{kNaNF};
    Float_t y_v1{kNaNF};
    Float_t y_nu_reco{kNaNF};

    // MC Truth Extension (16, MC streams only)
    Int_t truth_pdg{0};
    Int_t truth_nu_pdg{0};
    Float_t truth_e_gev{kNaNF};
    Float_t truth_px_gev{kNaNF};
    Float_t truth_py_gev{kNaNF};
    Float_t truth_pz_gev{kNaNF};
    Float_t truth_vx_mm{kNaNF};
    Float_t truth_vy_mm{kNaNF};
    Float_t truth_vz_mm{kNaNF};
    Float_t truth_mu_p_gev{kNaNF};
    UChar_t truth_is_cc{0};
    UChar_t truth_is_fid{0};
    UChar_t genie_class{0};
    UChar_t stratum_id{0};
    Double_t w_gen{1.0};
    Double_t q_proposal{1.0};
};

void attachS227EventBranches(TTree* t, S227EventRow& r, bool isMc) {
    t->Branch("run", &r.run, "run/I");
    t->Branch("event_id", &r.event_id, "event_id/l");
    t->Branch("period_id", &r.period_id, "period_id/b");
    t->Branch("region_s227", &r.region_s227, "region_s227/b");
    t->Branch("source_id", &r.source_id, "source_id/b");
    t->Branch("flags_s227", &r.flags_s227, "flags_s227/i");
    t->Branch("dist_coll", &r.dist_coll, "dist_coll/S");
    t->Branch("dist_unp_min", &r.dist_unp_min, "dist_unp_min/S");

    t->Branch("weight", &r.weight, "weight/D");
    t->Branch("weight_raw", &r.weight_raw, "weight_raw/D");

    t->Branch("q0_raw", &r.q0_raw, "q0_raw/F");
    t->Branch("q1_raw", &r.q1_raw, "q1_raw/F");
    t->Branch("q0_red", &r.q0_red, "q0_red/F");
    t->Branch("q1_red", &r.q1_red, "q1_red/F");
    t->Branch("dt0", &r.dt0, "dt0/F");
    t->Branch("dt1", &r.dt1, "dt1/F");
    t->Branch("dt0_nops23", &r.dt0_nops23, "dt0_nops23/F");
    t->Branch("dt1_nops23", &r.dt1_nops23, "dt1_nops23/F");
    t->Branch("raw_delay_max", &r.raw_delay_max, "raw_delay_max/F");
    t->Branch("vn_status", &r.vn_status, "vn_status/b");

    t->Branch("gm0_q_raw", &r.gm0_q_raw, "gm0_q_raw/F");
    t->Branch("gm1_q_raw", &r.gm1_q_raw, "gm1_q_raw/F");
    t->Branch("gm0_dt_raw", &r.gm0_dt_raw, "gm0_dt_raw/F");
    t->Branch("gm1_dt_raw", &r.gm1_dt_raw, "gm1_dt_raw/F");

    t->Branch("v10_q_raw", &r.v10_q_raw, "v10_q_raw/F");
    t->Branch("v11_q_raw", &r.v11_q_raw, "v11_q_raw/F");
    t->Branch("v20_q", &r.v20_q, "v20_q/F");
    t->Branch("v21_q", &r.v21_q, "v21_q/F");
    t->Branch("tim_q_match", &r.tim_q_match, "tim_q_match/F");
    t->Branch("dy_tim_mm", &r.dy_tim_mm, "dy_tim_mm/F");
    t->Branch("ps0_q", &r.ps0_q, "ps0_q/F");
    t->Branch("ps1_q", &r.ps1_q, "ps1_q/F");
    t->Branch("ps0_q_maxraw", &r.ps0_q_maxraw, "ps0_q_maxraw/F");
    t->Branch("ps1_q_maxraw", &r.ps1_q_maxraw, "ps1_q_maxraw/F");
    t->Branch("ps2_q_raw", &r.ps2_q_raw, "ps2_q_raw/F");
    t->Branch("ps3_q_raw", &r.ps3_q_raw, "ps3_q_raw/F");
    t->Branch("calo_q_sum", &r.calo_q_sum, "calo_q_sum/F");

    t->Branch("mu0_q_raw", &r.mu0_q_raw, "mu0_q_raw/F");
    t->Branch("mu1_q_raw", &r.mu1_q_raw, "mu1_q_raw/F");
    t->Branch("calo_e_em_gev", &r.calo_e_em_gev, "calo_e_em_gev/F");
    t->Branch("n_clusters0", &r.n_clusters0, "n_clusters0/S");
    t->Branch("in_station0", &r.in_station0, "in_station0/b");
    t->Branch("dt_tof_ps_v2", &r.dt_tof_ps_v2, "dt_tof_ps_v2/F");

    t->Branch("p0_gev", &r.p0_gev, "p0_gev/F");
    t->Branch("pz0_gev", &r.pz0_gev, "pz0_gev/F");
    t->Branch("px0_gev", &r.px0_gev, "px0_gev/F");
    t->Branch("py0_gev", &r.py0_gev, "py0_gev/F");
    t->Branch("charge", &r.charge, "charge/B");
    t->Branch("n_layers", &r.n_layers, "n_layers/b");
    t->Branch("ndof", &r.ndof, "ndof/F");
    t->Branch("chi2_ndf", &r.chi2_ndf, "chi2_ndf/F");
    t->Branch("theta_mrad", &r.theta_mrad, "theta_mrad/F");
    t->Branch("r_max", &r.r_max, "r_max/F");
    t->Branch("r_ift", &r.r_ift, "r_ift/F");
    t->Branch("x_ift", &r.x_ift, "x_ift/F");
    t->Branch("y_ift", &r.y_ift, "y_ift/F");
    t->Branch("r_vn", &r.r_vn, "r_vn/F");
    t->Branch("x_vn", &r.x_vn, "x_vn/F");
    t->Branch("y_vn", &r.y_vn, "y_vn/F");
    t->Branch("x_v1", &r.x_v1, "x_v1/F");
    t->Branch("y_v1", &r.y_v1, "y_v1/F");
    t->Branch("y_nu_reco", &r.y_nu_reco, "y_nu_reco/F");

    if (isMc) {
        t->Branch("truth_pdg", &r.truth_pdg, "truth_pdg/I");
        t->Branch("truth_nu_pdg", &r.truth_nu_pdg, "truth_nu_pdg/I");
        t->Branch("truth_e_gev", &r.truth_e_gev, "truth_e_gev/F");
        t->Branch("truth_px_gev", &r.truth_px_gev, "truth_px_gev/F");
        t->Branch("truth_py_gev", &r.truth_py_gev, "truth_py_gev/F");
        t->Branch("truth_pz_gev", &r.truth_pz_gev, "truth_pz_gev/F");
        t->Branch("truth_vx_mm", &r.truth_vx_mm, "truth_vx_mm/F");
        t->Branch("truth_vy_mm", &r.truth_vy_mm, "truth_vy_mm/F");
        t->Branch("truth_vz_mm", &r.truth_vz_mm, "truth_vz_mm/F");
        t->Branch("truth_mu_p_gev", &r.truth_mu_p_gev, "truth_mu_p_gev/F");
        t->Branch("truth_is_cc", &r.truth_is_cc, "truth_is_cc/b");
        t->Branch("truth_is_fid", &r.truth_is_fid, "truth_is_fid/b");
        t->Branch("genie_class", &r.genie_class, "genie_class/b");
        t->Branch("stratum_id", &r.stratum_id, "stratum_id/b");
        t->Branch("w_gen", &r.w_gen, "w_gen/D");
        t->Branch("q_proposal", &r.q_proposal, "q_proposal/D");
    }
}

struct S227RunLedgerRow {
    Int_t run{0};
    UChar_t period_id{255};
    UChar_t is_mc{0};
    UChar_t is_genie{0};
    UChar_t source_id{0};
    Double_t lumi_pb{0.0};
    Double_t stride_weight{1.0};
    ULong64_t n_total{0};
    ULong64_t n_grl_fail{0};
    ULong64_t n_coll{0};
    ULong64_t n_empty{0};
    ULong64_t n_beam1{0};
    ULong64_t n_unpaired_tot{0};
    ULong64_t n_unp_b1{0};
    ULong64_t n_unp_b2{0};
    ULong64_t n_long_trk{0};
    ULong64_t n_drop_l1{0};
    ULong64_t n_drop_l2{0};
    ULong64_t n_drop_l3{0};
    ULong64_t n_drop_l4{0};
    ULong64_t n_saved{0};
};

void attachS227RunLedgerBranches(TTree* t, S227RunLedgerRow& r) {
    t->Branch("run", &r.run, "run/I");
    t->Branch("period_id", &r.period_id, "period_id/b");
    t->Branch("is_mc", &r.is_mc, "is_mc/b");
    t->Branch("is_genie", &r.is_genie, "is_genie/b");
    t->Branch("source_id", &r.source_id, "source_id/b");
    t->Branch("lumi_pb", &r.lumi_pb, "lumi_pb/D");
    t->Branch("stride_weight", &r.stride_weight, "stride_weight/D");
    t->Branch("n_total", &r.n_total, "n_total/l");
    t->Branch("n_grl_fail", &r.n_grl_fail, "n_grl_fail/l");
    t->Branch("n_coll", &r.n_coll, "n_coll/l");
    t->Branch("n_empty", &r.n_empty, "n_empty/l");
    t->Branch("n_beam1", &r.n_beam1, "n_beam1/l");
    t->Branch("n_unpaired_tot", &r.n_unpaired_tot, "n_unpaired_tot/l");
    t->Branch("n_unp_b1", &r.n_unp_b1, "n_unp_b1/l");
    t->Branch("n_unp_b2", &r.n_unp_b2, "n_unp_b2/l");
    t->Branch("n_long_trk", &r.n_long_trk, "n_long_trk/l");
    t->Branch("n_drop_l1", &r.n_drop_l1, "n_drop_l1/l");
    t->Branch("n_drop_l2", &r.n_drop_l2, "n_drop_l2/l");
    t->Branch("n_drop_l3", &r.n_drop_l3, "n_drop_l3/l");
    t->Branch("n_drop_l4", &r.n_drop_l4, "n_drop_l4/l");
    t->Branch("n_saved", &r.n_saved, "n_saved/l");
}

// ── VetoNu 4-Edge Tomography Accumulator (2D + 1D strips, strict _w2 companions) ──
struct PeriodVnTomo {
    bool initialized{false};
    // 2D maps: 112 x 112 over [-280, +280] mm (5 mm bins) for probes {0=vn0, 1=vn1, 2=vnor}
    std::array<FastHist2D, 3> map2dPass;
    std::array<FastHist2D, 3> map2dTot;
    std::array<FastHist2D, 3> map2dPassW2;
    std::array<FastHist2D, 3> map2dTotW2;
    // 1D edge strips: 280 bins over [-280, +280] mm (2 mm bins) for axis {0=x, 1=y} x probe {0=vn0, 1=vn1, 2=vnor}
    std::array<std::array<FastHist1D, 3>, 2> strip1dPass;
    std::array<std::array<FastHist1D, 3>, 2> strip1dTot;
    std::array<std::array<FastHist1D, 3>, 2> strip1dPassW2;
    std::array<std::array<FastHist1D, 3>, 2> strip1dTotW2;

    void init() {
        if (initialized) return;
        initialized = true;
        for (int pr = 0; pr < 3; ++pr) {
            map2dPass[pr].init(112, -280.0, 280.0, 112, -280.0, 280.0);
            map2dTot[pr].init(112, -280.0, 280.0, 112, -280.0, 280.0);
            map2dPassW2[pr].init(112, -280.0, 280.0, 112, -280.0, 280.0);
            map2dTotW2[pr].init(112, -280.0, 280.0, 112, -280.0, 280.0);
            for (int ax = 0; ax < 2; ++ax) {
                strip1dPass[ax][pr].init(280, -280.0, 280.0);
                strip1dTot[ax][pr].init(280, -280.0, 280.0);
                strip1dPassW2[ax][pr].init(280, -280.0, 280.0);
                strip1dTotW2[ax][pr].init(280, -280.0, 280.0);
            }
        }
    }

    void fill(double xVn, double yVn, bool vn0Pass, bool vn1Pass, double w) noexcept {
        if (!std::isfinite(xVn) || !std::isfinite(yVn) || !std::isfinite(w) || w <= 0.0) return;
        if (std::abs(xVn) >= 280.0 || std::abs(yVn) >= 280.0) return;
        const double w2 = w * w;
        const std::array<bool, 3> pArr = {{vn0Pass, vn1Pass, vn0Pass || vn1Pass}};
        for (int pr = 0; pr < 3; ++pr) {
            map2dTot[pr].fill(xVn, yVn, w);
            map2dTotW2[pr].fill(xVn, yVn, w2);
            if (pArr[pr]) {
                map2dPass[pr].fill(xVn, yVn, w);
                map2dPassW2[pr].fill(xVn, yVn, w2);
            }
        }
        // Central strips centered on geomDB VetoNu center (x=+10, y=-21 mm), half-width +-90 mm inside interior
        const bool inXStrip = (yVn >= -120.0 && yVn <= 80.0);
        const bool inYStrip = (xVn >= -80.0 && xVn <= 100.0);
        if (inXStrip) {
            for (int pr = 0; pr < 3; ++pr) {
                strip1dTot[0][pr].fill(xVn, w);
                strip1dTotW2[0][pr].fill(xVn, w2);
                if (pArr[pr]) {
                    strip1dPass[0][pr].fill(xVn, w);
                    strip1dPassW2[0][pr].fill(xVn, w2);
                }
            }
        }
        if (inYStrip) {
            for (int pr = 0; pr < 3; ++pr) {
                strip1dTot[1][pr].fill(yVn, w);
                strip1dTotW2[1][pr].fill(yVn, w2);
                if (pArr[pr]) {
                    strip1dPass[1][pr].fill(yVn, w);
                    strip1dPassW2[1][pr].fill(yVn, w2);
                }
            }
        }
    }
};

// ── Helper: Open ROOT file with XRootD -> POSIX fallback for /eos/experiment/... ──
std::unique_ptr<TFile> openRootWithFallback(const std::string& rawPath) {
    const std::string xrdPath = ScannerIo::normalizeEosToXrootd(rawPath);
    std::unique_ptr<TFile> tf(TFile::Open(xrdPath.c_str(), "READ"));
    if (tf && !tf->IsZombie()) return tf;
    if (xrdPath != rawPath && std::filesystem::exists(rawPath)) {
        std::unique_ptr<TFile> tfPosix(TFile::Open(rawPath.c_str(), "READ"));
        if (tfPosix && !tfPosix->IsZombie()) return tfPosix;
    }
    // Also check stripping root://eospublic.cern.ch/ or root://eoshome-x.cern.ch/ prefix to local POSIX path
    const std::array<std::string, 2> prefixes = {{
        "root://eospublic.cern.ch/",
        "root://eoshome-x.cern.ch/"
    }};
    for (const auto& pfx : prefixes) {
        if (rawPath.rfind(pfx, 0) == 0) {
            const std::string posixPath = rawPath.substr(pfx.size());
            if (std::filesystem::exists(posixPath)) {
                std::unique_ptr<TFile> tfPosix(TFile::Open(posixPath.c_str(), "READ"));
                if (tfPosix && !tfPosix->IsZombie()) return tfPosix;
            }
        }
    }
    throw std::runtime_error("Cannot open ROOT file via XRootD or POSIX: " + rawPath);
}

// ── Anchor-referenced VetoGm raw dt (cancels event-by-event trigger latency & anchor switching!) ──
float computeVetoGmDtRaw(int run,
                         int gmStatus,
                         float gmTrig,
                         float gmLoc,
                         const TimingCalib::EventTimingOutput& evt,
                         const TimingCalib::DownstreamRefResult& down,
                         const RawInputArray& raw,
                         const TimingCalibrator& calib) noexcept {
    if (!TimingCalibrator::isGoodTimingWaveformStatus(gmStatus)) return kNaNF;
    if (!down.valid || !std::isfinite(down.t0Ns)) return kNaNF;
    const int anc = evt.anchorChannel;
    if (anc >= 0 && anc < kNumChannels && evt.channels[anc].valid &&
        std::isfinite(gmTrig) && std::isfinite(raw[anc].triggerTime)) {
        double tRefBcid = 0.0, tTrigRelRef = 0.0;
        if (calib.getChannelRunOffsets(run, anc, tRefBcid, tTrigRelRef) && std::isfinite(tTrigRelRef)) {
            const double dtRaw = (static_cast<double>(gmTrig) - (raw[anc].triggerTime - tTrigRelRef)) +
                                 (evt.channels[anc].tCalNs - down.t0Ns);
            if (std::isfinite(dtRaw)) return static_cast<float>(dtRaw);
        }
    }
    if (std::isfinite(gmLoc)) {
        return static_cast<float>(static_cast<double>(gmLoc) - down.t0Ns);
    }
    return kNaNF;
}

// ── Compute dt_tof_ps_v2 = t_PS - t_Veto2 (negative ~ -20 ns for backward splash!) ──
float computeDtTofPsV2(const TimingCalib::EventTimingOutput& evt, const RawInputArray& raw) noexcept {
    auto pairMean = [](bool v0, double t0, bool v1, double t1) -> double {
        if (v0 && v1 && std::isfinite(t0) && std::isfinite(t1)) return 0.5 * (t0 + t1);
        if (v0 && std::isfinite(t0)) return t0;
        if (v1 && std::isfinite(t1)) return t1;
        return kNaN;
    };
    const int iV20 = static_cast<int>(TimingChannel::Veto20);
    const int iV21 = static_cast<int>(TimingChannel::Veto21);
    const int iPS0 = static_cast<int>(TimingChannel::Preshower0);
    const int iPS1 = static_cast<int>(TimingChannel::Preshower1);

    const double tPsCal = pairMean(evt.channels[iPS0].valid, evt.channels[iPS0].tCalNs,
                                   evt.channels[iPS1].valid, evt.channels[iPS1].tCalNs);
    const double tV2Cal = pairMean(evt.channels[iV20].valid, evt.channels[iV20].tCalNs,
                                   evt.channels[iV21].valid, evt.channels[iV21].tCalNs);
    if (std::isfinite(tPsCal) && std::isfinite(tV2Cal)) {
        return static_cast<float>(tPsCal - tV2Cal);
    }
    // Raw localtime fallback for uncalibrated runs/MC
    const double tPsLoc = pairMean(raw[iPS0].present && raw[iPS0].goodStatus, raw[iPS0].localTime,
                                   raw[iPS1].present && raw[iPS1].goodStatus, raw[iPS1].localTime);
    const double tV2Loc = pairMean(raw[iV20].present && raw[iV20].goodStatus, raw[iV20].localTime,
                                   raw[iV21].present && raw[iV21].goodStatus, raw[iV21].localTime);
    if (std::isfinite(tPsLoc) && std::isfinite(tV2Loc)) {
        return static_cast<float>((tPsLoc - tV2Loc) - kNomTofPsMinusV2Ns);
    }
    return kNaNF;
}

// ── Build RawInputArray from VaultPhysicsEvent ────────────────────────────────
void buildRawChannelsFromVault(int run,
                               bool isMC,
                               bool hasNativeV11,
                               bool hasPs23,
                               bool hasMuon,
                               const TrackSummary& tk,
                               const VaultPhysicsEvent& v,
                               const TimingCalibrator& calib,
                               RawInputArray& raw) {
    auto fillSlot = [&](int chIdx, bool present, int planeIdx, int pmtIdx) {
        auto& slot = raw[chIdx];
        const int st = v.pmt_status[pmtIdx];
        slot = TimingCalib::RawChannelInput{};
        slot.present = present;
        slot.rawStatus = present ? st : -1;
        slot.isDigitizer2 = present && TimingCalibrator::isDigitizer2Status(st);
        slot.goodStatus = present && TimingCalibrator::isGoodTimingWaveformStatus(st);
        slot.bcidTime = v.pmt_bcid[pmtIdx];
        slot.triggerTime = v.pmt_trig[pmtIdx];
        slot.localTime = v.pmt_loc[pmtIdx];
        slot.rawCharge = v.pmt_q_raw[pmtIdx];
        slot.width = v.pmt_width[pmtIdx];
        slot.xMm = tk.x[planeIdx];
        slot.yMm = tk.y[planeIdx];
        slot.validPos = tk.validPos[planeIdx];
    };

    fillSlot(0, true, 0, 0);
    fillSlot(1, true, 0, 1);
    fillSlot(2, true, 1, 2);
    fillSlot(3, hasNativeV11, 1, 3);
    fillSlot(4, true, 2, 4);
    fillSlot(5, true, 2, 5);
    fillSlot(8, true, 4, 10);
    fillSlot(9, true, 5, 11);
    fillSlot(10, hasPs23, 4, 12);
    fillSlot(11, hasPs23, 5, 13);
    fillSlot(12, hasMuon, 6, 14);
    fillSlot(13, hasMuon, 7, 15);

    if (!isMC) {
        const std::string per = canonicalPeriodForDataRun(run);
        const auto* pair01 = calib.getDataTimingPairCalib(per, 0);
        const auto* pair23 = calib.getDataTimingPairCalib(per, 1);
        raw[6] = TimingCalibrator::combineTimingPairWithStatus(
            v.pmt_status[6], v.pmt_bcid[6], v.pmt_trig[6], v.pmt_loc[6], v.pmt_q_raw[6], v.pmt_width[6],
            v.pmt_status[7], v.pmt_bcid[7], v.pmt_trig[7], v.pmt_loc[7], v.pmt_q_raw[7], v.pmt_width[7],
            tk.x[3], tk.y[3], tk.validPos[3], pair01);
        raw[7] = TimingCalibrator::combineTimingPairWithStatus(
            v.pmt_status[8], v.pmt_bcid[8], v.pmt_trig[8], v.pmt_loc[8], v.pmt_q_raw[8], v.pmt_width[8],
            v.pmt_status[9], v.pmt_bcid[9], v.pmt_trig[9], v.pmt_loc[9], v.pmt_q_raw[9], v.pmt_width[9],
            tk.x[3], tk.y[3], tk.validPos[3], pair23);
    } else {
        const auto* pair01 = calib.getMcTimingPairCalib(run, 0);
        const auto* pair23 = calib.getMcTimingPairCalib(run, 1);
        raw[6] = TimingCalibrator::combineTimingPairMCWithStatus(
            v.pmt_status[6], v.pmt_loc[6], v.pmt_q_raw[6], v.pmt_width[6],
            v.pmt_status[7], v.pmt_loc[7], v.pmt_q_raw[7], v.pmt_width[7],
            tk.x[3], tk.y[3], tk.validPos[3], pair01);
        raw[7] = TimingCalibrator::combineTimingPairMCWithStatus(
            v.pmt_status[8], v.pmt_loc[8], v.pmt_q_raw[8], v.pmt_width[8],
            v.pmt_status[9], v.pmt_loc[9], v.pmt_q_raw[9], v.pmt_width[9],
            tk.x[3], tk.y[3], tk.validPos[3], pair23);
    }
}

// ── Branch-Pruned Raw PHYS Reader Supporting All 3 Veto Schemas (ZERO SpacePoint_*) ──
class PrunedPhysReader {
public:
    enum class VetoSchema { Veto10_20_21, VetoSt10_20_21, Veto0_1_2 };

    VetoSchema vetoSchema{VetoSchema::Veto10_20_21};
    bool hasNativeV11{false};
    bool hasPs23{false};
    bool hasMuon{false};
    bool hasVetoGm{false};
    bool hasBcidTrig{false};
    bool hasReducedCharge{false};
    bool hasTruth{false};
    bool hasInStation0{false};
    bool inStation0Unsigned{true};
    bool nLayersUnsigned{true};
    bool chargeIsDouble{false};
    bool hasCaloHi{false};
    bool hasCaloLo{false};
    bool hasCaloSingle{false};
    bool hasCaloTotE{false};
    bool isBckTracking{false};

    std::unique_ptr<TFile> file;
    TTree* tree{nullptr};
    Long64_t nEntries{0};

    // Stage-1 scalars
    FlexIntBranch brRun, brEventId, brEventTime, brDistColl, brDistInB1, brDistUnpB1, brDistUnpB2;
    FlexIntBranch brInputBits, brLongTracks, brNClusters0;
    FlexFloatBranch brCrossingAngle;

    // Stage-2 tracks
    VecBranch<double> brPz0, brP0, brPx0, brPy0, brNdof, brChi2, brRMax;
    VecBranch<unsigned int> brNLayersU, brInSt0U;
    VecBranch<int> brNLayersI, brInSt0I, brChargeI;
    VecBranch<double> brChargeD;
    std::array<VecBranch<double>, 8> brTrkX, brTrkY;

    // Stage-2 scintillators (16 PMT slots)
    std::array<FlexIntBranch, 16> brPmtSt;
    std::array<FlexFloatBranch, 16> brPmtBcid, brPmtTrig, brPmtLoc, brPmtQRaw, brPmtQChg, brPmtWidth;
    FlexFloatBranch brVn0RedQ, brVn1RedQ;
    std::array<FlexIntBranch, 2> brGmSt;
    std::array<FlexFloatBranch, 2> brGmBcid, brGmTrig, brGmLoc, brGmQRaw;

    // Stage-2 Calo (sum of raw charges + optional E_EM)
    std::array<FlexFloatBranch, 4> brCaloQRaw, brCaloEEm;
    FlexFloatBranch brCaloTotEEm;

    // Stage-2 MC truth
    VecBranch<int> brTruthPdg;
    VecBranch<double> brTruthPx, brTruthPy, brTruthPz, brTruthM, brTruthProdX, brTruthProdY, brTruthProdZ;
    VecBranch<double> brTruthDecX, brTruthDecY, brTruthDecZ;

    void close() {
        if (tree) {
            tree->ResetBranchAddresses();
            tree = nullptr;
        }
        file.reset();
        nEntries = 0;
    }

    bool open(const std::string& path, bool readTruth) {
        close();
        file = openRootWithFallback(path);
        tree = file->Get<TTree>("nt");
        if (!tree) {
            close();
            return false;
        }
        nEntries = tree->GetEntries();
        if (nEntries <= 0) {
            close();
            return false;
        }

        // Probe schema without JIT
        const auto probe = ScannerIo::probeSchemaFast(
            tree, {"Track_nLayers", "Track_charge", "Track_InStation0"});

        if (probe.has("VetoSt10_raw_charge") || probe.has("VetoSt10_charge")) {
            vetoSchema = VetoSchema::VetoSt10_20_21;
        } else if ((probe.has("Veto0_raw_charge") || probe.has("Veto0_charge")) &&
                   !probe.has("Veto10_raw_charge") && !probe.has("Veto10_charge")) {
            vetoSchema = VetoSchema::Veto0_1_2;
        } else {
            vetoSchema = VetoSchema::Veto10_20_21;
        }

        const bool useTimeNotLoc = !probe.has("VetoNu0_localtime") && probe.has("VetoNu0_time");
        const std::string timeSuf = useTimeNotLoc ? "_time" : "_localtime";

        hasNativeV11 = (vetoSchema == VetoSchema::Veto10_20_21 && probe.has("Veto11_raw_charge")) ||
                       (vetoSchema == VetoSchema::VetoSt10_20_21 && probe.has("VetoSt11_raw_charge"));
        hasPs23 = probe.has("Preshower2_raw_charge") && probe.has("Preshower3_raw_charge");
        hasMuon = probe.has("Muon0_raw_charge") && probe.has("Muon1_raw_charge");
        hasVetoGm = probe.has("VetoGm0_raw_charge") && probe.has("VetoGm1_raw_charge");
        hasBcidTrig = probe.has("VetoNu0_bcidtime") && probe.has("VetoNu0_triggertime");
        hasReducedCharge = probe.has("VetoNu0_reduced_charge") && probe.has("VetoNu1_reduced_charge");
        hasTruth = readTruth && probe.has("truth_pdg") && probe.has("truth_pz");
        hasInStation0 = probe.has("Track_InStation0");
        inStation0Unsigned = ScannerIo::isUnsignedTypeName(probe.typeOf("Track_InStation0", "vector<unsigned int>"));
        nLayersUnsigned = ScannerIo::isUnsignedTypeName(probe.typeOf("Track_nLayers", "vector<unsigned int>"));
        {
            const std::string ct = probe.typeOf("Track_charge", "vector<int>");
            chargeIsDouble = (ct.find("double") != std::string::npos || ct.find("Double") != std::string::npos);
        }
        hasCaloHi = probe.has("CaloHi0_raw_charge");
        hasCaloLo = probe.has("CaloLo0_raw_charge");
        hasCaloSingle = probe.has("Calo0_raw_charge");
        hasCaloTotE = probe.has("Calo_total_E_EM") || probe.has("CaloLo_total_E_EM") || probe.has("CaloHi_total_E_EM");
        isBckTracking = (path.find("/bck/") != std::string::npos);

        // STRICT branch pruning: disable EVERYTHING first (NEVER read SpacePoint_*!)
        tree->SetBranchStatus("*", 0);
        std::vector<std::string> activeBranches;
        activeBranches.reserve(140);

        auto enable = [&](const std::string& b) -> bool {
            if (b.empty() || !tree->GetBranch(b.c_str())) return false;
            tree->SetBranchStatus(b.c_str(), 1);
            activeBranches.push_back(b);
            return true;
        };
        auto bI = [&](FlexIntBranch& br, const std::string& b) { if (enable(b)) br.bind(tree, b); };
        auto bF = [&](FlexFloatBranch& br, const std::string& b) { if (enable(b)) br.bind(tree, b); };
        auto bVD = [&](VecBranch<double>& br, const std::string& b) { if (enable(b)) br.bind(tree, b); };
        auto bVI = [&](VecBranch<int>& br, const std::string& b) { if (enable(b)) br.bind(tree, b); };
        auto bVU = [&](VecBranch<unsigned int>& br, const std::string& b) { if (enable(b)) br.bind(tree, b); };

        // Stage-1 scalars
        bI(brRun, "run");
        bI(brEventId, "eventID");
        bI(brEventTime, "eventTime");
        bI(brDistColl, "distanceToCollidingBCID");
        bI(brDistInB1, "distanceToInboundB1");
        bI(brDistUnpB1, "distanceToUnpairedB1");
        bI(brDistUnpB2, "distanceToUnpairedB2");
        bI(brInputBits, "inputBits");
        bI(brLongTracks, "longTracks");
        bI(brNClusters0, "nClusters0");
        bF(brCrossingAngle, "crossingAngle");

        // Stage-2 track vectors (Track_Chi2 capital C!)
        bVD(brPz0, "Track_pz0");
        bVD(brP0, "Track_p0");
        bVD(brPx0, "Track_px0");
        bVD(brPy0, "Track_py0");
        if (nLayersUnsigned) bVU(brNLayersU, "Track_nLayers");
        else                 bVI(brNLayersI, "Track_nLayers");
        if (hasInStation0) {
            if (inStation0Unsigned) bVU(brInSt0U, "Track_InStation0");
            else                    bVI(brInSt0I, "Track_InStation0");
        }
        if (chargeIsDouble) bVD(brChargeD, "Track_charge");
        else                bVI(brChargeI, "Track_charge");
        bVD(brNdof, "Track_nDoF");
        bVD(brChi2, "Track_Chi2");
        bVD(brRMax, "Track_r_atMaxRadius");

        constexpr std::array<const char*, 8> kPlanes = {{
            "VetoNu", "VetoStation1", "VetoStation2", "Trig",
            "Preshower1", "Preshower2", "Muon1", "Muon2"
        }};
        for (int p = 0; p < 8; ++p) {
            bVD(brTrkX[p], std::string("Track_X_at") + kPlanes[p]);
            bVD(brTrkY[p], std::string("Track_Y_at") + kPlanes[p]);
        }

        // Stage-2 scintillators across ALL 3 Veto naming schemas
        std::array<std::string, 16> pmtNames;
        pmtNames[0] = "VetoNu0";
        pmtNames[1] = "VetoNu1";
        if (vetoSchema == VetoSchema::VetoSt10_20_21) {
            pmtNames[2] = "VetoSt10";
            pmtNames[3] = hasNativeV11 ? "VetoSt11" : "";
            pmtNames[4] = "VetoSt20";
            pmtNames[5] = "VetoSt21";
        } else if (vetoSchema == VetoSchema::Veto0_1_2) {
            // Live-verified on r0020 (100120, 100130-31): Veto2=Veto10 (z=-1780), Veto0=Veto20 (z=-1620), Veto1=Veto21 (z=-1599)
            pmtNames[2] = "Veto2";
            pmtNames[3] = "";
            pmtNames[4] = "Veto0";
            pmtNames[5] = "Veto1";
        } else {
            pmtNames[2] = "Veto10";
            pmtNames[3] = hasNativeV11 ? "Veto11" : "";
            pmtNames[4] = "Veto20";
            pmtNames[5] = "Veto21";
        }
        pmtNames[6] = "Timing0";
        pmtNames[7] = "Timing1";
        pmtNames[8] = "Timing2";
        pmtNames[9] = "Timing3";
        pmtNames[10] = "Preshower0";
        pmtNames[11] = "Preshower1";
        pmtNames[12] = hasPs23 ? "Preshower2" : "";
        pmtNames[13] = hasPs23 ? "Preshower3" : "";
        pmtNames[14] = hasMuon ? "Muon0" : "";
        pmtNames[15] = hasMuon ? "Muon1" : "";

        for (int i = 0; i < 16; ++i) {
            if (pmtNames[i].empty()) continue;
            bI(brPmtSt[i], pmtNames[i] + "_status");
            if (hasBcidTrig) {
                bF(brPmtBcid[i], pmtNames[i] + "_bcidtime");
                bF(brPmtTrig[i], pmtNames[i] + "_triggertime");
            }
            bF(brPmtLoc[i], pmtNames[i] + timeSuf);
            bF(brPmtQRaw[i], pmtNames[i] + "_raw_charge");
            bF(brPmtQChg[i], pmtNames[i] + "_charge");
            bF(brPmtWidth[i], pmtNames[i] + "_width");
        }
        if (hasReducedCharge) {
            bF(brVn0RedQ, "VetoNu0_reduced_charge");
            bF(brVn1RedQ, "VetoNu1_reduced_charge");
        }
        if (hasVetoGm) {
            for (int g = 0; g < 2; ++g) {
                const std::string gp = "VetoGm" + std::to_string(g);
                bI(brGmSt[g], gp + "_status");
                if (hasBcidTrig) {
                    bF(brGmBcid[g], gp + "_bcidtime");
                    bF(brGmTrig[g], gp + "_triggertime");
                }
                bF(brGmLoc[g], gp + timeSuf);
                bF(brGmQRaw[g], gp + "_raw_charge");
            }
        }

        // Calo raw charge sum + optional E_EM (prefer CaloLo low-gain non-saturating readout per definitions.yaml)
        const std::string caloQPfx = hasCaloLo ? "CaloLo" : (hasCaloSingle ? "Calo" : (hasCaloHi ? "CaloHi" : ""));
        if (!caloQPfx.empty()) {
            for (int c = 0; c < 4; ++c) {
                bF(brCaloQRaw[c], caloQPfx + std::to_string(c) + "_raw_charge");
            }
        }
        if (probe.has("CaloLo_total_E_EM")) {
            bF(brCaloTotEEm, "CaloLo_total_E_EM");
        } else if (probe.has("Calo_total_E_EM")) {
            bF(brCaloTotEEm, "Calo_total_E_EM");
        } else if (probe.has("CaloHi_total_E_EM")) {
            bF(brCaloTotEEm, "CaloHi_total_E_EM");
        } else {
            const std::string caloEPfx = probe.has("CaloLo0_E_EM") ? "CaloLo" : (probe.has("Calo0_E_EM") ? "Calo" : (probe.has("CaloHi0_E_EM") ? "CaloHi" : ""));
            if (!caloEPfx.empty()) {
                for (int c = 0; c < 4; ++c) {
                    bF(brCaloEEm[c], caloEPfx + std::to_string(c) + "_E_EM");
                }
            }
        }

        if (hasTruth) {
            bVI(brTruthPdg, "truth_pdg");
            bVD(brTruthPx, "truth_px");
            bVD(brTruthPy, "truth_py");
            bVD(brTruthPz, "truth_pz");
            bVD(brTruthM, "truth_m");
            bVD(brTruthProdX, "truth_prod_x");
            bVD(brTruthProdY, "truth_prod_y");
            bVD(brTruthProdZ, "truth_prod_z");
            bVD(brTruthDecX, "truth_dec_x");
            bVD(brTruthDecY, "truth_dec_y");
            bVD(brTruthDecZ, "truth_dec_z");
        }

        ScannerIo::configureTreeCache(tree, activeBranches, ScannerIo::kDefaultTreeCacheBytes);
        return true;
    }
};

// ── CLI Parsing ───────────────────────────────────────────────────────────────

struct CliArgs {
    std::string mode{"vault"}; // vault | mc_phys | data_vetogm | data_wide
    std::string sample{"data"};
    std::string input;
    std::string inputList;
    std::string timingCalibDir{"AnalysisZipFramework/config/timing_calib"};
    std::string manifestPath{"AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"};
    std::string preVetoGmOffsetsPath;
    std::string outputPath;
    std::string summaryJsonPath;
    double strideWeight{1.0};
    int sourceId{-1};
    int stratumId{0};
    Long64_t maxEvents{-1};
    bool selfTestBlinding{false};
    bool allowNoVetoGmOffsets{false};
};

std::vector<std::string> splitComma(const std::string& s) {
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
    if (!ifs.is_open()) throw std::runtime_error("Cannot open input list file: " + path);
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

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--self-test-blinding]"
              << " --mode {vault|mc_phys|data_vetogm|data_wide}"
              << " --sample <name> (--input <csv> | --input-list <file>)"
              << " --output <out.root> [--summary-json <out.json>]"
              << " [--timing-calib <dir>] [--manifest <json>]"
              << " [--pre-vetogm-offsets <json>] [--stride-weight <w>]"
              << " [--source-id <id>] [--stratum-id <id>] [--max-events <N>]\n";
}

CliArgs parseArgs(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const std::string& f) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + f);
            return argv[++i];
        };
        if (arg == "--self-test-blinding") a.selfTestBlinding = true;
        else if (arg == "--mode") a.mode = needVal(arg);
        else if (arg == "--sample") a.sample = needVal(arg);
        else if (arg == "--input" || arg == "--vault-input") a.input = needVal(arg);
        else if (arg == "--input-list") a.inputList = needVal(arg);
        else if (arg == "--timing-calib") a.timingCalibDir = needVal(arg);
        else if (arg == "--manifest") a.manifestPath = needVal(arg);
        else if (arg == "--pre-vetogm-offsets") a.preVetoGmOffsetsPath = needVal(arg);
        else if (arg == "--output" || arg == "-o") a.outputPath = needVal(arg);
        else if (arg == "--summary-json") a.summaryJsonPath = needVal(arg);
        else if (arg == "--stride-weight") a.strideWeight = std::stod(needVal(arg));
        else if (arg == "--source-id") a.sourceId = std::stoi(needVal(arg));
        else if (arg == "--stratum-id") a.stratumId = std::stoi(needVal(arg));
        else if (arg == "--max-events") a.maxEvents = std::stoll(needVal(arg));
        else if (arg == "--allow-no-vetogm-offsets") a.allowNoVetoGmOffsets = true;
        else if (arg == "--help" || arg == "-h") { printUsage(argv[0]); std::exit(0); }
        else throw std::invalid_argument("Unknown argument: " + arg);
    }
    if (!a.selfTestBlinding) {
        if (a.mode != "vault" && a.mode != "mc_phys" &&
            a.mode != "data_vetogm" && a.mode != "data_wide") {
            throw std::invalid_argument("Invalid --mode: " + a.mode);
        }
        if (a.outputPath.empty()) throw std::invalid_argument("Missing required --output");
        if (a.input.empty() && a.inputList.empty()) {
            throw std::invalid_argument("Must provide --input and/or --input-list");
        }
    }
    return a;
}

uint8_t defaultSourceId(const std::string& mode, const std::string& sample) noexcept {
    if (mode == "vault") {
        if (sample == "fluka") return SRC_FLUKA_V6;
        if (sample == "genie") return SRC_GENIE_V7;
        if (sample == "cosmic" || sample == "cosmic_vault") return SRC_COSMIC_VAULT;
        return SRC_DATA_VAULT;
    }
    if (mode == "data_vetogm") return SRC_DATA_VETOGM;
    if (mode == "data_wide") return SRC_DATA_WIDE;
    if (sample == "fluka_210007" || sample == "fluka_v6") return SRC_FLUKA_V6;
    if (sample == "mc_nh_eos") return SRC_MC_NH_EOS;
    if (sample == "genie_down100" || sample == "mc_genie_down") return SRC_GENIE_DOWN100;
    if (sample == "mc_pilot") return SRC_MC_PILOT;
    if (sample == "cosmic" || sample == "cosmic_vault") return SRC_COSMIC_VAULT;
    return SRC_MC_MUON_EOS;
}

// ── Shared region classification helper ───────────────────────────────────────
uint8_t classifyRegionS227(bool isMC,
                           bool isCosmic,
                           bool isTier2RawPhys,
                           bool isColl,
                           bool isNonColl,
                           bool isBeam1,
                           bool isUnpaired,
                           bool passPhysTrig,
                           bool passDownScintNom,
                           bool passLeadTrkNom,
                           bool passLeadTrkLowPz,
                           bool hasVetoGm,
                           double pz0GeV,
                           double rMax,
                           double rIft,
                           double rVn,
                           double thetaMrad,
                           const BlindingEvalResult& bl) noexcept {
    if (isCosmic) return REG_COSMIC;
    if (isNonColl) {
        if (isBeam1) return REG_NONCOLL_B1;
        if (isUnpaired) return REG_NONCOLL_UNP;
        return REG_NONCOLL_EMP;
    }
    if (!(isColl && passPhysTrig)) return REG_NONE;
    if (bl.inKinSrSuperset && passDownScintNom && passLeadTrkNom) return REG_KIN_SR;

    if (passDownScintNom && passLeadTrkNom) {
        if (rVn < 120.0 && thetaMrad < 25.0 && rMax < 135.0 && rIft < 135.0 &&
            (rMax >= 95.0 || rIft >= 95.0)) {
            return REG_CR_GEOM_OUTER;
        }
        if (rVn < 120.0 && rMax < 135.0 && rIft < 135.0 && thetaMrad >= 25.0 && thetaMrad < 55.0) {
            return REG_CR_GEOM_HITHETA;
        }
        if (rMax < 95.0 && rIft < 95.0 && thetaMrad < 25.0 && rVn >= 120.0 && rVn < 180.0) {
            return REG_CR_EDGE_VN;
        }
        if (hasVetoGm && rMax < 135.0 && rIft < 135.0 && thetaMrad < 55.0 && rVn >= 120.0 && rVn < 280.0) {
            return REG_CR_HALO_VN;
        }
    }

    // UltraLowPz [12, 40] GeV (5 GeV dead-zone buffer below 45 GeV E_atlas!)
    if (std::isfinite(pz0GeV) && pz0GeV >= 12.0 && pz0GeV <= 40.0) {
        return REG_CR_ULTRALOWPZ;
    }

    // Legacy CR-LowPz [25, 100) GeV (ONLY for Vault V5 and MC; NEVER in Tier-2 Data!)
    if (!isTier2RawPhys && passLeadTrkLowPz && std::isfinite(pz0GeV) && pz0GeV >= 25.0 && pz0GeV < 100.0) {
        if (rMax < 95.0 && rIft < 95.0 && rVn < 120.0 && thetaMrad < 25.0) return REG_CR_LOWPZ;
        if (rMax < 150.0 && rIft < 150.0 && rVn < 180.0 && thetaMrad < 65.0) return REG_CR_LOWPZ_OUTER;
        if (rMax < 150.0 && rIft < 150.0 && rVn >= 180.0 && rVn < 280.0 && thetaMrad < 65.0) return REG_CR_LOWPZ_EDGE;
    }

    // Outside E_atlas -> VR-Outer-Atlas
    if (!bl.inEAtlas && std::isfinite(pz0GeV) && pz0GeV >= 12.0 &&
        !(isTier2RawPhys && pz0GeV > 40.0 && pz0GeV < 45.0) &&
        (rMax >= 165.0 || rIft >= 155.0 || thetaMrad >= 85.0 || rVn >= 165.0)) {
        return REG_VR_OUTER_ATLAS;
    }

    // Inside E_atlas (or Tier-2 dead-zone with W1..W4) and whitelisted orthogonal stream W1..W4
    if ((bl.inEAtlas || (isTier2RawPhys && std::isfinite(pz0GeV) && pz0GeV > 40.0 && pz0GeV < 45.0)) &&
        (bl.isW1Prompt2H || bl.isW2NegMirror || bl.isW3VetoGmPrompt || bl.isW4OneHitPrompt)) {
        return REG_ATLAS_WHITELIST;
    }

    // MC relaxed events (kept unconditionally for MC!)
    if (isMC && std::isfinite(pz0GeV) && pz0GeV >= 12.0) {
        return REG_RELAXED_SR_ONLY;
    }
    return REG_NONE;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto tStart = std::chrono::steady_clock::now();
        const CliArgs args = parseArgs(argc, argv);

        if (args.selfTestBlinding) {
            return runSelfTestBlinding();
        }

        // Strict single-threaded ROOT I/O (NO ROOT::EnableImplicitMT)
        ScannerIo::configureOptimalXrootdIo();
        TH1::AddDirectory(false);

        const bool isVaultMode = (args.mode == "vault");
        const bool isMcPhysMode = (args.mode == "mc_phys");
        const bool isTier2DataMode = (args.mode == "data_vetogm" || args.mode == "data_wide");
        const bool isMcSample = isMcPhysMode || (isVaultMode && (args.sample == "fluka" || args.sample == "genie"));
        const bool isGenieSample = (args.sample == "genie" || args.sample == "genie_v7" ||
                                    args.sample == "genie_down100" || args.sample == "mc_genie_down");
        const bool isCosmicSample = isVaultMode && (args.sample == "cosmic" || args.sample == "cosmic_vault");
        const uint8_t srcId = (args.sourceId >= 0)
            ? static_cast<uint8_t>(args.sourceId)
            : defaultSourceId(args.mode, args.sample);

        TimingCalibrator calib;
        if (!args.timingCalibDir.empty() && std::filesystem::exists(args.timingCalibDir)) {
            calib.loadFromDirectory(args.timingCalibDir);
        }
        const auto calibratedDataRuns = loadCalibratedDataRuns(args.timingCalibDir);
        const auto manifestMeta = loadManifestMeta(args.manifestPath);
        const auto preVetoGmOffsets = loadPreVetoGmOffsets(args.preVetoGmOffsetsPath);

        if (args.mode == "data_vetogm" && !args.allowNoVetoGmOffsets) {
            if (args.preVetoGmOffsetsPath.empty() || preVetoGmOffsets.empty()) {
                throw std::runtime_error(
                    "BLINDING GATE: --mode data_vetogm requires valid non-empty --pre-vetogm-offsets JSON "
                    "(or explicit --allow-no-vetogm-offsets override)!");
            }
        }

        SimpleGrl grl;
        if (isTier2DataMode) {
            if (!manifestMeta.grlJsons.empty()) {
                grl.loadJsonFiles(manifestMeta.grlJsons);
            }
            if (!grl.loaded) {
                throw std::runtime_error(
                    "GRL FAIL-CLOSED: No GRL JSON files could be loaded for Tier-2 Data mode! "
                    "Verify manifest grl_jsons or worker grl/<name> bundle.");
            }
        }

        std::vector<std::string> inputFiles;
        if (!args.input.empty()) {
            for (const auto& p : splitComma(args.input)) inputFiles.push_back(p);
        }
        if (!args.inputList.empty()) {
            for (const auto& p : readListFile(args.inputList)) inputFiles.push_back(p);
        }
        if (inputFiles.empty()) {
            throw std::runtime_error("No input files provided.");
        }

        const auto outParent = std::filesystem::path(args.outputPath).parent_path();
        if (!outParent.empty()) std::filesystem::create_directories(outParent);
        const int zstd9 = ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kZSTD, 9);
        std::unique_ptr<TFile> outFile(TFile::Open(args.outputPath.c_str(), "RECREATE", "", zstd9));
        if (!outFile || outFile->IsZombie()) {
            throw std::runtime_error("Cannot create ZSTD-9 output ROOT file: " + args.outputPath);
        }

        TTree* outTree = new TTree("s227_events", "Stage 227 Schema 22701 unified events");
        S227EventRow outRow{};
        attachS227EventBranches(outTree, outRow, isMcSample);

        std::map<int, S227RunLedgerRow> runLedgers;
        std::map<uint8_t, PeriodVnTomo> tomoVn4Edge;
        std::map<std::string, std::map<std::string, std::unique_ptr<TH2D>>> mergedV1AccB5;
        std::map<int, TruthDenomRow> mergedTruthDenoms;

        uint64_t nFilesOpened = 0;
        uint64_t nZeroEntryFiles = 0;
        uint64_t nEventsRead = 0;
        uint64_t nEventsSaved = 0;
        uint64_t nDropL1 = 0, nDropL2 = 0, nDropL3 = 0, nDropL4 = 0;
        uint64_t nFlagBlindL2 = 0, nFlagBlindL3 = 0, nFlagBlindL4 = 0;
        uint64_t nTomoVn4eFilled = 0;
        uint64_t blindingLeakedData = 0;

        constexpr int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
        constexpr int iVN1 = static_cast<int>(TimingChannel::VetoNu1);

        auto getLedger = [&](int run, uint8_t pid) -> S227RunLedgerRow& {
            auto& l = runLedgers[run];
            if (l.run == 0) {
                l.run = run;
                l.period_id = pid;
                l.is_mc = isMcSample ? 1 : 0;
                l.is_genie = isGenieSample ? 1 : 0;
                l.source_id = srcId;
                l.stride_weight = args.strideWeight;
                auto itL = manifestMeta.runLumiPb.find(run);
                if (itL != manifestMeta.runLumiPb.end()) l.lumi_pb = itL->second;
            }
            return l;
        };

        // ══════════════════════════════════════════════════════════════════════
        // MODE 1: VAULT EXTRACTION
        // ══════════════════════════════════════════════════════════════════════
        if (isVaultMode) {
            auto processVaultEvent = [&](const VaultPhysicsEvent& v,
                                         const VaultGenieEvent* gevPtr,
                                         int srcPart) {
                ++nEventsRead;
                if (!isMcSample && !isCosmicSample && v.is_mc != 0) {
                    throw std::logic_error("BLINDING VIOLATION: Vault data row has is_mc!=0!");
                }
                if (v.long_tracks <= 0) return;

                const bool isBrokenP0013 = ((v.vault_flags & kVaultFlagBrokenPsP0013) != 0u) ||
                    (manifestMeta.brokenPsP0013Runs.count(v.run) > 0);
                const bool isP0013Reco = isBrokenP0013 || (manifestMeta.recoTagP0013Runs.count(v.run) > 0);
                const bool isDeadVn = (manifestMeta.deadVetoNuHvRuns.count(v.run) > 0);
                const bool isVetoGmAct = (!isMcSample && !isCosmicSample) &&
                    (manifestMeta.vetoGmActiveRuns.count(v.run) > 0) && !isDeadVn;
                const bool isCaloNu = (!isMcSample && !isCosmicSample &&
                    ((15821 <= v.run && v.run <= 16924) || manifestMeta.caloNuRuns.count(v.run) > 0)) ||
                    (isMcSample && isGenieCaloNuRun(v.run));
                const bool hasNativeV11 = (v.vault_flags & kVaultFlagHasNativeV11) != 0u;
                const bool hasPs23 = (v.vault_flags & kVaultFlagHasPs23) != 0u;
                const bool hasMuon = (v.vault_flags & kVaultFlagHasMuon) != 0u;
                const bool hasVetoGm = (v.vault_flags & kVaultFlagHasVetoGm) != 0u;
                const bool hasNativeRedQ = (v.vault_flags & kVaultFlagHasNativeRedQ) != 0u;
                const bool hasRunOff = isMcSample || (calibratedDataRuns.count(v.run) > 0);

                std::string perStr;
                auto itP = manifestMeta.runPeriod.find(v.run);
                if (itP != manifestMeta.runPeriod.end()) perStr = itP->second;
                const uint8_t pid = resolvePeriodId(v.run, perStr, isP0013Reco, isMcSample);

                const bool passPhysTrig = isMcSample || isCosmicSample ||
                    ((v.input_bits & (0x8 | 0x10 | 0x20 | 0x40)) != 0);
                const bool isColl = !isCosmicSample && (isMcSample || v.dist_coll == 0);
                const bool isNonColl = !isMcSample && !isCosmicSample && (std::abs(v.dist_coll) > 1);
                const bool isBeam1 = isNonColl && (v.dist_in_b1 == 0);
                const bool isUnpB1 = isNonColl && !isBeam1 && (v.dist_unp_b1 == 0);
                const bool isUnpB2 = isNonColl && !isBeam1 && (v.dist_unp_b2 == 0);
                const bool isUnpaired = isUnpB1 || isUnpB2;
                const bool isEmpty = isNonColl && !isBeam1 && !isUnpaired;

                TrackSummary tk{};
                tk.nTracks = v.long_tracks;
                tk.leadPz0GeV = v.lead_pz0_gev;
                tk.leadP0GeV = v.lead_p0_gev;
                tk.leadPx0GeV = v.lead_px0_gev;
                tk.leadPy0GeV = v.lead_py0_gev;
                tk.leadCharge = v.lead_charge;
                tk.leadNLayers = v.lead_n_layers;
                tk.leadNDoF = v.lead_ndof;
                tk.leadChi2NDF = v.lead_chi2_ndf;
                tk.leadRMax = v.lead_r_max;
                tk.leadThetaMrad = v.lead_theta_mrad;
                for (int p = 0; p < 8; ++p) {
                    const double cx = cleanExtrapCoord(v.trk_x[p]);
                    const double cy = cleanExtrapCoord(v.trk_y[p]);
                    tk.x[p] = cx;
                    tk.y[p] = cy;
                    tk.validPos[p] = ((v.valid_pos_mask & (1u << p)) != 0u) && std::isfinite(cx) && std::isfinite(cy);
                }

                RawInputArray raw{};
                buildRawChannelsFromVault(v.run, isMcSample, hasNativeV11, hasPs23, hasMuon, tk, v, calib, raw);

                const float ps0Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(
                    isBrokenP0013, v.ps0_charge, v.pmt_q_raw[10]);
                const float ps1Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(
                    isBrokenP0013, v.ps1_charge, v.pmt_q_raw[11]);
                const float ps0MaxRaw = computePsMaxRaw(v.ps0_charge, v.pmt_q_raw[10]);
                const float ps1MaxRaw = computePsMaxRaw(v.ps1_charge, v.pmt_q_raw[11]);

                const bool useAux = (v.aux_state_bits & (1u << 0)) != 0;
                const bool evtHasRedQ = hasNativeRedQ || useAux;
                ReducedChargePolicy::LayerInput rcIn0{};
                rcIn0.useReducedCharge = evtHasRedQ;
                rcIn0.isAuxSource = useAux;
                rcIn0.isMC = isMcSample;
                rcIn0.auxFound = (v.aux_state_bits & (1u << 1)) != 0;
                rcIn0.auxDuplicateConflict = (v.aux_state_bits & (1u << 2)) != 0;
                rcIn0.auxBcidMismatch = (v.aux_state_bits & (1u << 3)) != 0;
                rcIn0.hasAuxMetaFlags = (v.aux_state_bits & (1u << 4)) != 0;
                rcIn0.auxMetaFlags = v.vn0_aux_flags;
                rcIn0.timingOK = (v.aux_state_bits & (1u << 5)) != 0;
                rcIn0.longTracks = v.long_tracks;
                rcIn0.vnStatus = v.pmt_status[0];
                rcIn0.qRedIn = v.vn0_red_q_in;
                rcIn0.qRaw = v.pmt_q_raw[0];

                ReducedChargePolicy::LayerInput rcIn1 = rcIn0;
                rcIn1.auxMetaFlags = v.vn1_aux_flags;
                rcIn1.vnStatus = v.pmt_status[1];
                rcIn1.qRedIn = v.vn1_red_q_in;
                rcIn1.qRaw = v.pmt_q_raw[1];

                const auto eval0 = ReducedChargePolicy::evaluateLayer(rcIn0);
                const auto eval1 = ReducedChargePolicy::evaluateLayer(rcIn1);

                TimingCalib::EventTimingOutput evt{};
                if (isMcSample) {
                    evt = calib.calibrateMCEvent(
                        v.run, v.eventID, raw, true, true,
                        TimingCalib::McTargetEraPolicy::MatchedGeometryOnly, true);
                } else if (hasRunOff) {
                    evt = calib.calibrateDataEvent(v.run, raw, calib.hasTofMaps(), true);
                }

                const std::string covPeriod = !evt.resolvedTargetPeriod.empty()
                    ? evt.resolvedTargetPeriod
                    : (isMcSample ? TimingCalibrator::targetDataPeriodForMC(v.run, v.eventID)
                                  : canonicalPeriodForDataRun(v.run));
                const auto covModel = calib.periodCovarianceModel(covPeriod);
                const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);
                const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
                const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownWithPS23, 0u);
                const bool hasValidPs23 =
                    evt.channels[static_cast<int>(TimingChannel::Preshower2)].valid ||
                    evt.channels[static_cast<int>(TimingChannel::Preshower3)].valid;
                const auto downNoPs = hasValidPs23
                    ? TimingCalibrator::fitDownstreamReferenceModeCached(
                          evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownNoPS23, 0u)
                    : down;

                const double dt0 = (down.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - down.t0Ns) : kNaN;
                const double dt1 = (down.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - down.t0Ns) : kNaN;
                const double dt0Np = (downNoPs.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - downNoPs.t0Ns) : kNaN;
                const double dt1Np = (downNoPs.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - downNoPs.t0Ns) : kNaN;
                const double rawDelayMax = computeConservativeRawDelayMax(raw);

                const float gm0DtRaw = hasVetoGm
                    ? computeVetoGmDtRaw(v.run, v.gm_status[0], v.gm_trig[0], v.gm_loc[0], evt, down, raw, calib)
                    : kNaNF;
                const float gm1DtRaw = hasVetoGm
                    ? computeVetoGmDtRaw(v.run, v.gm_status[1], v.gm_trig[1], v.gm_loc[1], evt, down, raw, calib)
                    : kNaNF;

                bool gm0OffOk = false, gm1OffOk = false;
                double gm0DtCal = kNaN, gm1DtCal = kNaN;
                auto itGm = preVetoGmOffsets.find(v.run);
                if (itGm != preVetoGmOffsets.end()) {
                    if (itGm->second.valid0 && std::isfinite(gm0DtRaw)) {
                        gm0OffOk = true;
                        gm0DtCal = static_cast<double>(gm0DtRaw) - itGm->second.t0_0;
                    }
                    if (itGm->second.valid1 && std::isfinite(gm1DtRaw)) {
                        gm1OffOk = true;
                        gm1DtCal = static_cast<double>(gm1DtRaw) - itGm->second.t0_1;
                    }
                }

                const double rMax = tk.leadRMax;
                const double rIft = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
                const double rVn = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
                const double theta = tk.leadThetaMrad;
                const float timQMatch = computeTimQMatch(tk.validPos[3], tk.y[3], v.tim_top_charge, v.tim_bot_charge);

                // Evaluate Layers 1–5 blinding firewall BEFORE ANY histogram fill or TTree::Fill()!
                BlindingEvalInput bIn{};
                bIn.isMC = isMcSample;
                bIn.isTier2RawPhys = false;
                bIn.isVaultV5LowPz = (srcPart == 5);
                bIn.run = v.run;
                bIn.periodId = pid;
                bIn.distColl = isCosmicSample ? 9999 : v.dist_coll;
                bIn.longTracks = v.long_tracks;
                bIn.v20Charge = v.v20_charge;
                bIn.v21Charge = v.v21_charge;
                bIn.leadYatTrig = leadYTrig;
                bIn.timTopCharge = v.tim_top_charge;
                bIn.timBotCharge = v.tim_bot_charge;
                bIn.timQMatch = timQMatch;
                bIn.ps0ChargeEff = ps0Eff;
                bIn.ps1ChargeEff = ps1Eff;
                bIn.ps0ChargeMaxRaw = ps0MaxRaw;
                bIn.ps1ChargeMaxRaw = ps1MaxRaw;
                // Quantize float32-stored fields BEFORE firewall evaluation so extractor -> soa_builder -> calib
                // agree bit-for-bit on all boundary cuts (-1.8, 1.2, 1.5, 40.0, 45.0, 100.0)!
                auto qF32 = [](double x) noexcept -> double {
                    return static_cast<double>(static_cast<float>(x));
                };
                bIn.pz0GeV = qF32(tk.leadPz0GeV);
                bIn.nLayers = tk.leadNLayers;
                bIn.ndof = qF32(tk.leadNDoF);
                bIn.chi2Ndf = qF32(tk.leadChi2NDF);
                bIn.rMax = qF32(rMax);
                bIn.rIft = qF32(rIft);
                bIn.rVn = qF32(rVn);
                bIn.thetaMrad = qF32(theta);
                bIn.hasRed = evtHasRedQ;
                bIn.q0Raw = v.pmt_q_raw[0];
                bIn.q1Raw = v.pmt_q_raw[1];
                bIn.q0Red = evtHasRedQ
                    ? ((!eval0.zoneA && (!std::isfinite(eval0.effectiveRedQ) || eval0.effectiveRedQ < 30.0f))
                       ? kNaNF : eval0.effectiveRedQ)
                    : -1.0f;
                bIn.q1Red = evtHasRedQ
                    ? ((!eval1.zoneA && (!std::isfinite(eval1.effectiveRedQ) || eval1.effectiveRedQ < 30.0f))
                       ? kNaNF : eval1.effectiveRedQ)
                    : -1.0f;
                bIn.hasCalibratedTime = hasRunOff;
                bIn.downValid = down.valid;
                bIn.downNoPs23Valid = downNoPs.valid;
                bIn.vn0Valid = evt.channels[iVN0].valid;
                bIn.vn1Valid = evt.channels[iVN1].valid;
                bIn.dt0 = qF32(dt0);
                bIn.dt1 = qF32(dt1);
                bIn.dt0NoPs23 = qF32(dt0Np);
                bIn.dt1NoPs23 = qF32(dt1Np);
                bIn.rawDelayMax = qF32(rawDelayMax);
                bIn.hasVetoGm = hasVetoGm;
                bIn.vetoGmActive = isVetoGmAct;
                bIn.deadVnHv = isDeadVn;
                bIn.gm0OffsetValid = gm0OffOk;
                bIn.gm1OffsetValid = gm1OffOk;
                bIn.gm0QRaw = hasVetoGm ? v.gm_q_raw[0] : kNaNF;
                bIn.gm1QRaw = hasVetoGm ? v.gm_q_raw[1] : kNaNF;
                bIn.gm0DtCal = (gm0OffOk && std::isfinite(gm0DtRaw)) ? (static_cast<double>(gm0DtRaw) - itGm->second.t0_0) : kNaN;
                bIn.gm1DtCal = (gm1OffOk && std::isfinite(gm1DtRaw)) ? (static_cast<double>(gm1DtRaw) - itGm->second.t0_1) : kNaN;

                const auto bl = evaluateBlindingFirewall(bIn);
                auto& rl = getLedger(v.run, pid);
                if (bl.dropL1) {
                    ++nDropL1;
                    ++rl.n_drop_l1;
                    return; // HARD DROP before ANY fill!
                }

                const bool hitsTimNom = tk.validPos[3] && std::isfinite(tk.y[3]) && (
                    (tk.y[3] > 20.0 && std::isfinite(v.tim_top_charge) && v.tim_top_charge > 20.0f) ||
                    (tk.y[3] < -20.0 && std::isfinite(v.tim_bot_charge) && v.tim_bot_charge > 20.0f) ||
                    (std::abs(tk.y[3]) <= 20.0 && std::isfinite(v.tim_top_charge) && std::isfinite(v.tim_bot_charge) &&
                     (v.tim_top_charge + v.tim_bot_charge) > 20.0f));
                const bool passDownScintNom =
                    std::isfinite(v.v20_charge) && v.v20_charge > 40.0f &&
                    std::isfinite(v.v21_charge) && v.v21_charge > 40.0f &&
                    hitsTimNom &&
                    std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                    std::isfinite(ps1Eff) && ps1Eff > 2.5f;
                const bool passLeadTrkNom = std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 100.0 &&
                    tk.leadNLayers >= 7u && std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                    std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;
                const bool passLeadTrkLowPz = std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 25.0 &&
                    tk.leadPz0GeV < 100.0 && tk.leadNLayers >= 6u &&
                    std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                    std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;

                const uint8_t reg = classifyRegionS227(
                    isMcSample, isCosmicSample, false, isColl, isNonColl, isBeam1, isUnpaired,
                    passPhysTrig, passDownScintNom, passLeadTrkNom, passLeadTrkLowPz,
                    hasVetoGm, tk.leadPz0GeV, rMax, rIft, rVn, theta, bl);
                if (reg == REG_NONE && !isMcSample) return;

                // Defense-in-depth L5 check on assigned region
                if (!isMcSample && !isCosmicSample) {
                    if (reg == REG_CR_ULTRALOWPZ && !(std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 12.0 && tk.leadPz0GeV <= 40.0)) {
                        ++blindingLeakedData;
                        throw std::logic_error("BLINDING VIOLATION L5: REG_CR_ULTRALOWPZ outside [12, 40]!");
                    }
                    if ((reg == REG_CR_LOWPZ || reg == REG_CR_LOWPZ_OUTER || reg == REG_CR_LOWPZ_EDGE) &&
                        !(std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV < 100.0)) {
                        ++blindingLeakedData;
                        throw std::logic_error("BLINDING VIOLATION L5: REG_CR_LOWPZ with pz0 >= 100!");
                    }
                }

                const double w = static_cast<double>(v.vault_weight) * args.strideWeight;

                // VetoNu 4-edge tomography: strictly symmetric Data vs MC downstream-tagged unblinded tracks
                // (ZERO VetoNu self-tag, ZERO A_prom/E_max, exact Vault V5 pz0 in [25,100) + symmetric hi-pz edges!)
                if (!isGenieSample && !isCosmicSample && !isDeadVn && isColl && passPhysTrig &&
                    passDownScintNom && !bl.anyBlindMask() && !bl.inEmax &&
                    tk.validPos[0] && std::isfinite(tk.x[0]) && std::isfinite(tk.y[0])) {
                    const bool symCartGeom = (rMax < 135.0 && rIft < 135.0 && theta < 55.0);
                    const bool isLowPzCart = passLeadTrkLowPz && (tk.leadPz0GeV >= 25.0 && tk.leadPz0GeV < 100.0) &&
                        symCartGeom && (isMcSample || srcPart == 5);
                    const bool isHiPzCart = passLeadTrkNom && symCartGeom && (rVn >= 120.0 && rVn < 280.0) &&
                        (((rMax < 95.0 && rIft < 95.0 && theta < 25.0) || (theta > 25.0)) || !bl.inEAtlas);
                    if (isLowPzCart || isHiPzCart) {
                        auto& tm = tomoVn4Edge[pid];
                        tm.init();
                        const bool vn0Pass = std::isfinite(v.pmt_q_raw[0]) && v.pmt_q_raw[0] >= 40.0f;
                        const bool vn1Pass = std::isfinite(v.pmt_q_raw[1]) && v.pmt_q_raw[1] >= 40.0f;
                        tm.fill(tk.x[0], tk.y[0], vn0Pass, vn1Pass, w);
                        ++nTomoVn4eFilled;
                    }
                }

                // Populate Schema 22701 row
                outRow = S227EventRow{};
                outRow.run = v.run;
                outRow.event_id = static_cast<ULong64_t>(v.eventID);
                outRow.period_id = pid;
                outRow.region_s227 = reg;
                outRow.source_id = srcId;
                outRow.dist_coll = clampI16(isCosmicSample ? 9999 : v.dist_coll);
                {
                    int32_t du = 9999;
                    if (v.dist_unp_b1 > -9000) du = std::min(du, std::abs(v.dist_unp_b1));
                    if (v.dist_unp_b2 > -9000) du = std::min(du, std::abs(v.dist_unp_b2));
                    outRow.dist_unp_min = clampI16(du);
                }

                uint32_t fl = 0u;
                if (isMcSample) fl |= kFlagIsMc;
                if (isColl) fl |= kFlagIsColl;
                if (evtHasRedQ) fl |= kFlagHasRed;
                if (down.valid) fl |= kFlagDownValid;
                if (evt.channels[iVN0].valid) fl |= kFlagVn0Valid;
                if (evt.channels[iVN1].valid) fl |= kFlagVn1Valid;
                if (bl.isW1Prompt2H) fl |= kFlagPromptBothFits;
                if (hasVetoGm) fl |= kFlagHasVetoGm;
                if (isVetoGmAct) fl |= kFlagVetoGmActive;
                if (isDeadVn) fl |= kFlagDeadVnHv;
                if (passDownScintNom) fl |= kFlagPassDownScintNom;
                if (bl.inKinSrSuperset) fl |= kFlagPassKinSrNom;
                if (bl.inEmax) fl |= kFlagInEmax;
                if (bl.inEAtlas) fl |= kFlagInEAtlas;
                if (isCaloNu) fl |= kFlagIsCaloNuRun;
                if (isP0013Reco) fl |= kFlagIsP0013;
                if (bl.blindL2) { fl |= kFlagBlindL2; ++nFlagBlindL2; }
                if (bl.blindL3) { fl |= kFlagBlindL3; ++nFlagBlindL3; }
                if (bl.blindL4) { fl |= kFlagBlindL4; ++nFlagBlindL4; }
                if (bl.isW1Prompt2H) fl |= kFlagIsW1Prompt2H;
                if (bl.isW2NegMirror) fl |= kFlagIsW2NegMirror;
                if (bl.isW3VetoGmPrompt) fl |= kFlagIsW3VetoGmPrompt;
                if (bl.isW4OneHitPrompt) fl |= kFlagIsW4OneHitPrompt;
                if (bl.isW5LegacyCr) fl |= kFlagIsW5LegacyCr;
                if (isEmpty) fl |= kFlagIsEmptyBcid;
                if (isUnpB1) fl |= kFlagIsUnpB1;
                if (isUnpB2) fl |= kFlagIsUnpB2;
                if (downNoPs.valid) fl |= kFlagDownNoPs23Valid;
                if (bl.blindedNoPs23) fl |= kFlagBlindedNoPs23;
                if (hasRunOff) fl |= kFlagHasCalibratedTime;
                outRow.flags_s227 = fl;

                outRow.weight = w;
                outRow.weight_raw = static_cast<double>(v.vault_weight);

                outRow.q0_raw = v.pmt_q_raw[0];
                outRow.q1_raw = v.pmt_q_raw[1];
                outRow.q0_red = bIn.q0Red;
                outRow.q1_red = bIn.q1Red;
                outRow.dt0 = static_cast<float>(dt0);
                outRow.dt1 = static_cast<float>(dt1);
                outRow.dt0_nops23 = static_cast<float>(dt0Np);
                outRow.dt1_nops23 = static_cast<float>(dt1Np);
                outRow.raw_delay_max = static_cast<float>(rawDelayMax);
                outRow.vn_status = packVnStatus(v.pmt_status[0], v.pmt_status[1]);

                outRow.gm0_q_raw = hasVetoGm ? v.gm_q_raw[0] : kNaNF;
                outRow.gm1_q_raw = hasVetoGm ? v.gm_q_raw[1] : kNaNF;
                outRow.gm0_dt_raw = gm0DtRaw;
                outRow.gm1_dt_raw = gm1DtRaw;

                outRow.v10_q_raw = v.pmt_q_raw[2];
                outRow.v11_q_raw = hasNativeV11 ? v.pmt_q_raw[3] : kNaNF;
                outRow.v20_q = v.v20_charge;
                outRow.v21_q = v.v21_charge;
                outRow.tim_q_match = timQMatch;
                if (tk.validPos[3]) {
                    const double yMid = isMcSample ? kTimMidMcY0Mm : (kTimMidDataY0Mm + kTimMidDataSlope * tk.x[3]);
                    outRow.dy_tim_mm = static_cast<float>(tk.y[3] - yMid);
                }
                outRow.ps0_q = ps0Eff;
                outRow.ps1_q = ps1Eff;
                outRow.ps0_q_maxraw = ps0MaxRaw;
                outRow.ps1_q_maxraw = ps1MaxRaw;
                outRow.ps2_q_raw = hasPs23 ? v.pmt_q_raw[12] : kNaNF;
                outRow.ps3_q_raw = hasPs23 ? v.pmt_q_raw[13] : kNaNF;
                outRow.calo_q_sum = kNaNF; // not stored in Vault V3-V6

                outRow.mu0_q_raw = hasMuon ? v.pmt_q_raw[14] : kNaNF;
                outRow.mu1_q_raw = hasMuon ? v.pmt_q_raw[15] : kNaNF;
                outRow.calo_e_em_gev = (gevPtr && gevPtr->has_x_ml) ? gevPtr->x_ml[41] : kNaNF;
                outRow.n_clusters0 = (gevPtr && gevPtr->has_x_ml && std::isfinite(gevPtr->x_ml[17]))
                    ? clampI16(static_cast<int32_t>(std::llround(gevPtr->x_ml[17]))) : static_cast<Short_t>(-1);
                outRow.in_station0 = 255;
                outRow.dt_tof_ps_v2 = computeDtTofPsV2(evt, raw);

                outRow.p0_gev = v.lead_p0_gev;
                outRow.pz0_gev = v.lead_pz0_gev;
                outRow.px0_gev = v.lead_px0_gev;
                outRow.py0_gev = v.lead_py0_gev;
                outRow.charge = std::isfinite(v.lead_charge)
                    ? static_cast<Char_t>(v.lead_charge > 0.0f ? 1 : (v.lead_charge < 0.0f ? -1 : 0))
                    : static_cast<Char_t>(0);
                outRow.n_layers = static_cast<UChar_t>(std::min<uint32_t>(255u, v.lead_n_layers));
                outRow.ndof = v.lead_ndof;
                outRow.chi2_ndf = v.lead_chi2_ndf;
                outRow.theta_mrad = v.lead_theta_mrad;
                outRow.r_max = v.lead_r_max;
                outRow.r_ift = static_cast<float>(rIft);
                outRow.x_ift = tk.validPos[2] ? static_cast<float>(tk.x[2]) : kNaNF;
                outRow.y_ift = tk.validPos[2] ? static_cast<float>(tk.y[2]) : kNaNF;
                outRow.r_vn = static_cast<float>(rVn);
                outRow.x_vn = tk.validPos[0] ? static_cast<float>(tk.x[0]) : kNaNF;
                outRow.y_vn = tk.validPos[0] ? static_cast<float>(tk.y[0]) : kNaNF;
                outRow.x_v1 = tk.validPos[1] ? static_cast<float>(tk.x[1]) : kNaNF;
                outRow.y_v1 = tk.validPos[1] ? static_cast<float>(tk.y[1]) : kNaNF;
                const double ca = (std::isfinite(v.crossing_angle) && std::abs(v.crossing_angle) > 1e-6f)
                    ? static_cast<double>(v.crossing_angle)
                    : (isMcSample ? defaultMcCrossingAngleUrad(v.run) : 0.0);
                outRow.y_nu_reco = tk.validPos[2]
                    ? static_cast<float>(computeRapidityLOS(tk.x[2], tk.y[2], ca, -12.3))
                    : kNaNF;

                if (isMcSample) {
                    outRow.stratum_id = static_cast<UChar_t>(args.stratumId);
                    outRow.w_gen = 1.0;
                    outRow.q_proposal = 1.0;
                    if (gevPtr) {
                        outRow.truth_nu_pdg = static_cast<Int_t>(gevPtr->truth_pdg);
                        outRow.truth_pdg = (gevPtr->genie_class == 1 || gevPtr->genie_class == 2)
                            ? (gevPtr->truth_pdg > 0 ? 13 : -13)
                            : static_cast<Int_t>(gevPtr->truth_pdg);
                        outRow.truth_e_gev = gevPtr->truth_E_gev;
                        outRow.truth_px_gev = gevPtr->incoming_px_mev * 1e-3f;
                        outRow.truth_py_gev = gevPtr->incoming_py_mev * 1e-3f;
                        outRow.truth_pz_gev = gevPtr->incoming_pz_mev * 1e-3f;
                        outRow.truth_vx_mm = gevPtr->truth_x_mm;
                        outRow.truth_vy_mm = gevPtr->truth_y_mm;
                        outRow.truth_vz_mm = gevPtr->truth_z_mm;
                        outRow.truth_mu_p_gev = gevPtr->truth_pz_mu_gev;
                        outRow.truth_is_cc = (gevPtr->genie_class >= 1 && gevPtr->genie_class <= 4) ? 1 : 0;
                        outRow.truth_is_fid = (gevPtr->genie_class == 1) ? 1 : 0;
                        outRow.genie_class = gevPtr->genie_class;
                    }
                }

                outTree->Fill();
                ++nEventsSaved;
                ++rl.n_saved;
            };

            for (const auto& vfPath : inputFiles) {
                auto vf = openRootWithFallback(vfPath);
                ++nFilesOpened;

                // 1) V1 run ledger (bind stack std::string buffers to prevent ROOT leaks)
                if (auto* tV1 = vf->Get<TTree>("vault_v1_run_ledger")) {
                    VaultV1RunLedgerRow r1{};
                    std::string perBuf, fhBuf;
                    std::string* perPtr = &perBuf;
                    std::string* fhPtr = &fhBuf;
                    UnifiedTiming::attachVaultV1LedgerBranchesRead(tV1, r1, perPtr, fhPtr);
                    const Long64_t n1 = tV1->GetEntries();
                    for (Long64_t i = 0; i < n1; ++i) {
                        if (tV1->GetEntry(i) <= 0) continue;
                        const bool r1P0013 = (r1.broken_ps_p0013 != 0) ||
                            (manifestMeta.recoTagP0013Runs.count(r1.run) > 0);
                        const uint8_t pid = resolvePeriodId(r1.run, perBuf, r1P0013, r1.is_mc != 0);
                        auto& rl = getLedger(r1.run, pid);
                        rl.n_total += r1.n_total;
                        rl.n_grl_fail += r1.n_grl_fail;
                        rl.n_coll += r1.n_colliding;
                        rl.n_empty += r1.n_empty;
                        rl.n_beam1 += r1.n_beam1;
                        rl.n_unpaired_tot += r1.n_unpaired;
                        rl.n_long_trk += r1.n_long_trk_coll_trig;
                        rl.n_drop_l1 += r1.n_blinded_sr_zoneb;
                    }
                    tV1->ResetBranchAddresses();
                }

                // 2) V1 accidental B5 2D histograms (recurse into v1_acc_b5/<period>/ subdirs; cycle-dedup; 0 leaks)
                if (auto* b5Dir = vf->GetDirectory("v1_acc_b5")) {
                    auto mergeTh2 = [&](const std::string& subName, TH2D* hRaw) {
                        std::unique_ptr<TH2D> h(hRaw);
                        if (!h) return;
                        h->SetDirectory(nullptr);
                        const std::string hn = h->GetName();
                        auto& subMap = mergedV1AccB5[subName];
                        auto it = subMap.find(hn);
                        if (it == subMap.end()) {
                            subMap.emplace(hn, std::move(h));
                        } else {
                            it->second->Add(h.get());
                        }
                    };
                    std::unordered_set<std::string> seenTop;
                    TIter nextK(b5Dir->GetListOfKeys());
                    while (auto* key = static_cast<TKey*>(nextK())) {
                        const std::string kname = key->GetName();
                        if (!seenTop.insert(kname).second) continue;
                        std::unique_ptr<TObject> obj(key->ReadObj());
                        if (!obj) continue;
                        if (auto* subDir = dynamic_cast<TDirectory*>(obj.get())) {
                            std::unordered_set<std::string> seenSub;
                            TIter nextSub(subDir->GetListOfKeys());
                            while (auto* sk = static_cast<TKey*>(nextSub())) {
                                const std::string sname = sk->GetName();
                                if (!seenSub.insert(sname).second) continue;
                                std::unique_ptr<TObject> sobj(sk->ReadObj());
                                if (auto* h = dynamic_cast<TH2D*>(sobj.get())) {
                                    sobj.release();
                                    mergeTh2(kname, h);
                                }
                            }
                        } else if (auto* h = dynamic_cast<TH2D*>(obj.get())) {
                            obj.release();
                            mergeTh2("", h);
                        }
                    }
                }

                // 3) V7 truth denominators (exact Vault branch names: fid_E_nu, fid_pz_mu, fid_y_inel, fid_z_vtx, fid_r_vtx, fid_q_mu)
                if (isGenieSample) {
                    if (auto* tTd = vf->Get<TTree>("vault_v7_truth_denoms")) {
                        TruthDenomRow td{};
                        if (tTd->GetBranch("run")) tTd->SetBranchAddress("run", &td.run);
                        if (tTd->GetBranch("bin30_box_m12")) tTd->SetBranchAddress("bin30_box_m12", td.bin30BoxM12.data());
                        if (tTd->GetBranch("bin30_lead_m12")) tTd->SetBranchAddress("bin30_lead_m12", td.bin30LeadM12.data());
                        if (tTd->GetBranch("bin30_box_p12")) tTd->SetBranchAddress("bin30_box_p12", td.bin30BoxP12.data());
                        if (tTd->GetBranch("bin30_lead_p12")) tTd->SetBranchAddress("bin30_lead_p12", td.bin30LeadP12.data());
                        if (tTd->GetBranch("fid_E_nu")) tTd->SetBranchAddress("fid_E_nu", td.fidEnu.data());
                        else if (tTd->GetBranch("fid_Enu")) tTd->SetBranchAddress("fid_Enu", td.fidEnu.data());
                        if (tTd->GetBranch("fid_pz_mu")) tTd->SetBranchAddress("fid_pz_mu", td.fidPzMu.data());
                        else if (tTd->GetBranch("fid_pzMu")) tTd->SetBranchAddress("fid_pzMu", td.fidPzMu.data());
                        if (tTd->GetBranch("fid_y_inel")) tTd->SetBranchAddress("fid_y_inel", td.fidYInel.data());
                        else if (tTd->GetBranch("fid_yInel")) tTd->SetBranchAddress("fid_yInel", td.fidYInel.data());
                        if (tTd->GetBranch("fid_z_vtx")) tTd->SetBranchAddress("fid_z_vtx", td.fidZVtx.data());
                        else if (tTd->GetBranch("fid_zVtx")) tTd->SetBranchAddress("fid_zVtx", td.fidZVtx.data());
                        if (tTd->GetBranch("fid_r_vtx")) tTd->SetBranchAddress("fid_r_vtx", td.fidRVtx.data());
                        else if (tTd->GetBranch("fid_rVtx")) tTd->SetBranchAddress("fid_rVtx", td.fidRVtx.data());
                        if (tTd->GetBranch("fid_q_mu")) tTd->SetBranchAddress("fid_q_mu", td.fidQMu.data());
                        else if (tTd->GetBranch("fid_qMu")) tTd->SetBranchAddress("fid_qMu", td.fidQMu.data());
                        const Long64_t nTd = tTd->GetEntries();
                        for (Long64_t i = 0; i < nTd; ++i) {
                            if (tTd->GetEntry(i) <= 0) continue;
                            auto& dst = mergedTruthDenoms[td.run];
                            if (dst.run == 0) dst.run = td.run;
                            dst.mergeFrom(td);
                        }
                        tTd->ResetBranchAddresses();
                    }
                }

                // 4) Event trees (V3/V4/V5 for data/cosmic, V6 for fluka, V7 for genie) — global maxEvents cap
                auto readPhysTree = [&](const char* tname, int partTag) {
                    if (args.maxEvents > 0 && static_cast<Long64_t>(nEventsRead) >= args.maxEvents) return;
                    auto* t = vf->Get<TTree>(tname);
                    if (!t) return;
                    const Long64_t n = t->GetEntries();
                    if (n <= 0) return;
                    VaultPhysicsEvent ev{};
                    UnifiedTiming::attachVaultPhysicsBranchesRead(t, ev);
                    for (Long64_t i = 0; i < n; ++i) {
                        if (args.maxEvents > 0 && static_cast<Long64_t>(nEventsRead) >= args.maxEvents) break;
                        if (t->GetEntry(i) <= 0) continue;
                        processVaultEvent(ev, nullptr, partTag);
                    }
                    t->ResetBranchAddresses();
                };

                if (args.sample == "data" || args.sample == "cosmic" || args.sample == "cosmic_vault") {
                    readPhysTree("vault_v3_data_disjoint", 3);
                    readPhysTree("vault_v4_data_tails_and_prompt", 4);
                    readPhysTree("vault_v5_dctr_lowpz", 5);
                } else if (args.sample == "fluka") {
                    readPhysTree("vault_v6_fluka_mc", 6);
                } else if (args.sample == "genie") {
                    if (args.maxEvents <= 0 || static_cast<Long64_t>(nEventsRead) < args.maxEvents) {
                        if (auto* t = vf->Get<TTree>("vault_v7_genie_mc")) {
                            const Long64_t n = t->GetEntries();
                            if (n > 0) {
                                VaultGenieEvent gev{};
                                UnifiedTiming::attachVaultGenieBranchesRead(t, gev);
                                for (Long64_t i = 0; i < n; ++i) {
                                    if (args.maxEvents > 0 && static_cast<Long64_t>(nEventsRead) >= args.maxEvents) break;
                                    if (t->GetEntry(i) <= 0) continue;
                                    processVaultEvent(gev.base, &gev, 7);
                                }
                                t->ResetBranchAddresses();
                            }
                        }
                    }
                }
                if (args.maxEvents > 0 && static_cast<Long64_t>(nEventsRead) >= args.maxEvents) break;
            }
        }
        // ══════════════════════════════════════════════════════════════════════
        // MODE 2: RAW PHYS EXTRACTION (`mc_phys`, `data_vetogm`, `data_wide`)
        // ══════════════════════════════════════════════════════════════════════
        else {
            PrunedPhysReader reader;
            for (const auto& fpath : inputFiles) {
                if (args.maxEvents > 0 && static_cast<Long64_t>(nEventsRead) >= args.maxEvents) break;
                if (!reader.open(fpath, isMcSample)) {
                    ++nZeroEntryFiles;
                    std::cerr << "[s227_extractor] Skipping 0-entry or missing-nt file: " << fpath << "\n";
                    continue;
                }
                ++nFilesOpened;
                const Long64_t nEnt = reader.nEntries;

                for (Long64_t entry = 0; entry < nEnt; ++entry) {
                    if (args.maxEvents > 0 && static_cast<Long64_t>(nEventsRead) >= args.maxEvents) break;
                    ++nEventsRead;
                    reader.brRun.getEntry(entry);
                    reader.brEventId.getEntry(entry);
                    if (reader.brEventTime.bound()) reader.brEventTime.getEntry(entry);
                    if (reader.brDistColl.bound()) reader.brDistColl.getEntry(entry);
                    if (reader.brDistInB1.bound()) reader.brDistInB1.getEntry(entry);
                    if (reader.brDistUnpB1.bound()) reader.brDistUnpB1.getEntry(entry);
                    if (reader.brDistUnpB2.bound()) reader.brDistUnpB2.getEntry(entry);
                    if (reader.brInputBits.bound()) reader.brInputBits.getEntry(entry);
                    if (reader.brLongTracks.bound()) reader.brLongTracks.getEntry(entry);

                    const int32_t run = reader.brRun.asI32(0);
                    const uint64_t eventId = reader.brEventId.asEventIdU64(0ull);
                    const int64_t eventTime = reader.brEventTime.asI64(0ll);
                    const int32_t distColl = isMcSample ? 0 : reader.brDistColl.asI32(0);
                    const int32_t distInB1 = reader.brDistInB1.asI32(-9999);
                    const int32_t distUnpB1 = reader.brDistUnpB1.asI32(-9999);
                    const int32_t distUnpB2 = reader.brDistUnpB2.asI32(-9999);
                    const int32_t inputBits = reader.brInputBits.asI32(0);
                    const int32_t longTracks = reader.brLongTracks.asI32(0);

                    const bool isBrokenP0013 = !isMcSample && (manifestMeta.brokenPsP0013Runs.count(run) > 0);
                    const bool isP0013Reco = !isMcSample && (isBrokenP0013 || (manifestMeta.recoTagP0013Runs.count(run) > 0));
                    const bool isDeadVn = !isMcSample && (manifestMeta.deadVetoNuHvRuns.count(run) > 0);
                    const bool isVetoGmAct = !isMcSample && (manifestMeta.vetoGmActiveRuns.count(run) > 0) && !isDeadVn;
                    const bool isCaloNu = (!isMcSample && ((15821 <= run && run <= 16924) || manifestMeta.caloNuRuns.count(run) > 0)) ||
                                          (isMcSample && (isGenieCaloNuRun(run) || run == 100049 || run == 100050 || run == 200079));

                    std::string perStr;
                    auto itP = manifestMeta.runPeriod.find(run);
                    if (itP != manifestMeta.runPeriod.end()) perStr = itP->second;
                    const uint8_t pid = resolvePeriodId(run, perStr, isP0013Reco, isMcSample);

                    auto& rl = getLedger(run, pid);
                    ++rl.n_total;

                    // GRL gate for Data PHYS
                    if (isTier2DataMode && !grl.isGood(run, eventTime)) {
                        ++rl.n_grl_fail;
                        continue;
                    }

                    const bool isColl = isMcSample || (distColl == 0);
                    const bool isNonColl = !isMcSample && (std::abs(distColl) > 1);
                    const bool isBeam1 = isNonColl && (distInB1 == 0);
                    const bool isUnpB1 = isNonColl && !isBeam1 && (distUnpB1 == 0);
                    const bool isUnpB2 = isNonColl && !isBeam1 && (distUnpB2 == 0);
                    const bool isUnpaired = isUnpB1 || isUnpB2;
                    const bool isEmpty = isNonColl && !isBeam1 && !isUnpaired;

                    if (isColl) ++rl.n_coll;
                    if (isEmpty) ++rl.n_empty;
                    if (isBeam1) ++rl.n_beam1;
                    if (isUnpaired) ++rl.n_unpaired_tot;
                    if (isUnpB1) ++rl.n_unp_b1;
                    if (isUnpB2) ++rl.n_unp_b2;

                    // Accumulate GENIE truth denominators for 100 ab^-1 downstream runs even if longTracks==0
                    int32_t truthPdg = 0, truthNuPdg = 0;
                    float truthEGeV = kNaNF, truthPxGeV = kNaNF, truthPyGeV = kNaNF, truthPzGeV = kNaNF;
                    float truthVxMm = kNaNF, truthVyMm = kNaNF, truthVzMm = kNaNF, truthMuPGeV = kNaNF;
                    uint8_t truthIsCc = 0, truthIsFid = 0, genieClass = 0;

                    if (isMcSample && reader.hasTruth && (isGenieSample || longTracks >= 1)) {
                        const auto* pdgs = reader.brTruthPdg.getEntry(entry);
                        const auto* tpx = reader.brTruthPx.getEntry(entry);
                        const auto* tpy = reader.brTruthPy.getEntry(entry);
                        const auto* tpz = reader.brTruthPz.getEntry(entry);
                        const auto* tm = reader.brTruthM.getEntry(entry);
                        const auto* vpx = reader.brTruthProdX.getEntry(entry);
                        const auto* vpy = reader.brTruthProdY.getEntry(entry);
                        const auto* vpz = reader.brTruthProdZ.getEntry(entry);
                        const auto* vdx = reader.brTruthDecX.getEntry(entry);
                        const auto* vdy = reader.brTruthDecY.getEntry(entry);
                        const auto* vdz = reader.brTruthDecZ.getEntry(entry);

                        if (pdgs && !pdgs->empty()) {
                            const int p0 = (*pdgs)[0];
                            const double px0 = (tpx && !tpx->empty()) ? (*tpx)[0] * 1e-3 : kNaN;
                            const double py0 = (tpy && !tpy->empty()) ? (*tpy)[0] * 1e-3 : kNaN;
                            const double pz0 = (tpz && !tpz->empty()) ? (*tpz)[0] * 1e-3 : kNaN;
                            const double m0 = (tm && !tm->empty()) ? (*tm)[0] * 1e-3 : 0.0;
                            const double e0 = (std::isfinite(px0) && std::isfinite(py0) && std::isfinite(pz0))
                                ? std::sqrt(px0 * px0 + py0 * py0 + pz0 * pz0 + m0 * m0) : kNaN;

                            truthPxGeV = static_cast<float>(px0);
                            truthPyGeV = static_cast<float>(py0);
                            truthPzGeV = static_cast<float>(pz0);
                            truthEGeV = static_cast<float>(e0);

                            if (isGenieSample) {
                                truthNuPdg = p0;
                                truthPdg = p0;
                                const double vx = (vdx && !vdx->empty()) ? (*vdx)[0] : kNaN;
                                const double vy = (vdy && !vdy->empty()) ? (*vdy)[0] : kNaN;
                                const double vz = (vdz && !vdz->empty()) ? (*vdz)[0] : kNaN;
                                truthVxMm = static_cast<float>(vx);
                                truthVyMm = static_cast<float>(vy);
                                truthVzMm = static_cast<float>(vz);
                                if (isCaloNu && inCaloNuPMTExact(vz)) continue;

                                bool hasMu = false, hasE = false, hasTau = false;
                                double bestMuP = -1.0;
                                double bestMuPz = kNaN;
                                for (size_t k = 1; k < pdgs->size(); ++k) {
                                    const int ap = std::abs((*pdgs)[k]);
                                    if (ap == 13) {
                                        hasMu = true;
                                        if (tpx && tpy && tpz && k < tpz->size()) {
                                            const double pm = std::sqrt((*tpx)[k]*(*tpx)[k] + (*tpy)[k]*(*tpy)[k] + (*tpz)[k]*(*tpz)[k]) * 1e-3;
                                            if (pm > bestMuP) {
                                                bestMuP = pm;
                                                bestMuPz = (*tpz)[k] * 1e-3;
                                                truthPdg = (*pdgs)[k];
                                            }
                                        }
                                    } else if (ap == 11) hasE = true;
                                    else if (ap == 15) hasTau = true;
                                }
                                if (std::isfinite(bestMuPz) && bestMuPz > 0.0) truthMuPGeV = static_cast<float>(bestMuPz);
                                else if (bestMuP > 0.0) truthMuPGeV = static_cast<float>(bestMuP);
                                const bool inBox = std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz) &&
                                                   inFaserNuBoxExact(vx, vy, vz);
                                const bool inLead = std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz) &&
                                                    inLeadBlockExact(vx, vy, vz);
                                const double rVtxMm = (std::isfinite(vx) && std::isfinite(vy)) ? std::hypot(vx, vy) : kNaN;
                                const int aNu = std::abs(p0);
                                truthIsCc = (hasMu || hasE || hasTau) ? 1 : 0;
                                // Exact Vault fiducial definition (UnifiedEngineCore.cxx:181 & ConsumerVaultAndS0.cxx:456):
                                // numu CC in (inBox || inLead) with rMm < 100.0 && truth_pz > 100.0 GeV
                                const bool isFidNumuCc = (aNu == 14) && hasMu && (inBox || inLead) &&
                                    std::isfinite(rVtxMm) && (rVtxMm < 100.0) && std::isfinite(pz0) && (pz0 > 100.0);
                                truthIsFid = isFidNumuCc ? 1 : 0;
                                if (isFidNumuCc) genieClass = 1;
                                else if (aNu == 14 && hasMu) genieClass = 2;
                                else if (aNu == 12 && hasE) genieClass = 3;
                                else if (aNu == 16 && hasTau) genieClass = 4;
                                else genieClass = 5;

                                // Fill truth denominator row strictly for genieClass == 1 (exact match to ConsumerVaultAndS0.cxx:456!)
                                if (isFidNumuCc && std::isfinite(e0) && e0 > 0.0) {
                                    auto& td = mergedTruthDenoms[run];
                                    if (td.run == 0) td.run = run;
                                    const double ca = defaultMcCrossingAngleUrad(run);
                                    const double qSign = (p0 > 0) ? -1.0 : +1.0; // nu_mu -> mu-, nubar_mu -> mu+
                                    const double qOverE = qSign / e0;
                                    const double yM12 = computeRapidityLOS(vx, vy, ca, -12.3);
                                    const double yP12 = computeRapidityLOS(vx, vy, ca, +12.3);
                                    const int bM = computeBin30(yM12, qOverE);
                                    const int bP = computeBin30(yP12, qOverE);
                                    if (inBox) {
                                        if (bM >= 0 && bM < 30) td.bin30BoxM12[bM] += 1.0;
                                        if (bP >= 0 && bP < 30) td.bin30BoxP12[bP] += 1.0;
                                    } else if (inLead) {
                                        if (bM >= 0 && bM < 30) td.bin30LeadM12[bM] += 1.0;
                                        if (bP >= 0 && bP < 30) td.bin30LeadP12[bP] += 1.0;
                                    }
                                    static constexpr std::array<double, 25> kEEdges = {{
                                        100, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1250, 1500,
                                        1800, 2200, 2600, 3000, 3600, 4200, 5000, 6000, 7500, 9000, 11000, 15000, 20000
                                    }};
                                    static constexpr std::array<double, 25> kPzEdges = {{
                                        100, 140, 180, 230, 300, 380, 480, 600, 750, 950, 1200, 1500,
                                        1900, 2400, 3000, 3800, 4800, 6000, 7500, 9500, 12000, 15000, 18000, 22000, 30000
                                    }};
                                    auto findNonUnif = [](double val, const std::array<double, 25>& ed) -> int {
                                        if (!std::isfinite(val) || val < ed.front() || val >= ed.back()) return -1;
                                        auto it = std::upper_bound(ed.begin(), ed.end(), val);
                                        const int idx = static_cast<int>(it - ed.begin()) - 1;
                                        return (idx >= 0 && idx < 24) ? idx : -1;
                                    };
                                    auto findUnif = [](double val, double lo, double hi, int nb) -> int {
                                        if (!std::isfinite(val) || val < lo || val >= hi) return -1;
                                        const int idx = static_cast<int>(std::floor((val - lo) / (hi - lo) * nb));
                                        return (idx >= 0 && idx < nb) ? idx : -1;
                                    };
                                    int fb = findNonUnif(e0, kEEdges);
                                    if (fb >= 0) td.fidEnu[fb] += 1.0;
                                    if (bestMuP > 0.0 && std::isfinite(bestMuPz)) {
                                        fb = findNonUnif(bestMuPz, kPzEdges);
                                        if (fb >= 0) td.fidPzMu[fb] += 1.0;
                                        const double eMu = std::hypot(bestMuP, 0.105658);
                                        const double yInel = 1.0 - (eMu / e0);
                                        fb = findUnif(yInel, 0.0, 1.0, 20);
                                        if (fb >= 0) td.fidYInel[fb] += 1.0;
                                    }
                                    fb = findUnif(vz, -3100.0, -1600.0, 30);
                                    if (fb >= 0) td.fidZVtx[fb] += 1.0;
                                    fb = findUnif(std::hypot(vx, vy), 0.0, 100.0, 20);
                                    if (fb >= 0) td.fidRVtx[fb] += 1.0;
                                    if (p0 == 14) td.fidQMu[0] += 1.0;
                                    else if (p0 == -14) td.fidQMu[1] += 1.0;
                                }
                            } else {
                                // Particle gun / FLUKA / NH MC: [0] is the primary particle
                                truthPdg = p0;
                                truthNuPdg = 0;
                                truthVxMm = (vpx && !vpx->empty()) ? static_cast<float>((*vpx)[0]) : kNaNF;
                                truthVyMm = (vpy && !vpy->empty()) ? static_cast<float>((*vpy)[0]) : kNaNF;
                                truthVzMm = (vpz && !vpz->empty()) ? static_cast<float>((*vpz)[0]) : kNaNF;
                                if (std::abs(p0) == 13 && std::isfinite(e0)) truthMuPGeV = static_cast<float>(e0);
                            }
                        }
                    }

                    // Stage-1 PREWHERE gate: skip longTracks == 0 (unprescaled denominators already counted!)
                    if (longTracks <= 0) continue;
                    ++rl.n_long_trk;

                    // Stage-2 Track vectors
                    const auto* vPz0 = reader.brPz0.getEntry(entry);
                    if (!vPz0 || vPz0->empty()) continue;
                    int leadIdx = -1;
                    double bestPzMeV = -1.0;
                    for (size_t k = 0; k < vPz0->size(); ++k) {
                        const double val = (*vPz0)[k];
                        if (std::isfinite(val) && val > bestPzMeV) {
                            bestPzMeV = val;
                            leadIdx = static_cast<int>(k);
                        }
                    }
                    if (leadIdx < 0) continue;

                    const auto* vP0 = reader.brP0.getEntry(entry);
                    const auto* vPx0 = reader.brPx0.getEntry(entry);
                    const auto* vPy0 = reader.brPy0.getEntry(entry);
                    const auto* vNdof = reader.brNdof.getEntry(entry);
                    const auto* vChi2 = reader.brChi2.getEntry(entry);
                    const auto* vRMax = reader.brRMax.getEntry(entry);

                    auto safeD = [&](const std::vector<double>* v) -> double {
                        return (v && static_cast<size_t>(leadIdx) < v->size()) ? (*v)[static_cast<size_t>(leadIdx)] : kNaN;
                    };

                    // MeV -> GeV (* 1e-3)
                    const double pz0GeV = safeD(vPz0) * 1e-3;
                    const double p0GeV  = safeD(vP0)  * 1e-3;
                    const double px0GeV = safeD(vPx0) * 1e-3;
                    const double py0GeV = safeD(vPy0) * 1e-3;
                    const double ndof = safeD(vNdof);
                    const double chi2 = safeD(vChi2);
                    const double chi2Ndf = (std::isfinite(chi2) && std::isfinite(ndof) && ndof > 0.0)
                        ? (chi2 / ndof) : kNaN;
                    const double rMax = cleanExtrapCoord(safeD(vRMax));
                    const double thetaMrad = (std::isfinite(px0GeV) && std::isfinite(py0GeV) &&
                                              std::isfinite(pz0GeV) && pz0GeV > 0.0)
                        ? (std::atan2(std::hypot(px0GeV, py0GeV), pz0GeV) * 1000.0) : kNaN;

                    uint32_t nLayers = 0u;
                    if (reader.nLayersUnsigned) {
                        const auto* v = reader.brNLayersU.getEntry(entry);
                        if (v && static_cast<size_t>(leadIdx) < v->size()) nLayers = (*v)[static_cast<size_t>(leadIdx)];
                    } else {
                        const auto* v = reader.brNLayersI.getEntry(entry);
                        if (v && static_cast<size_t>(leadIdx) < v->size() && (*v)[static_cast<size_t>(leadIdx)] > 0) {
                            nLayers = static_cast<uint32_t>((*v)[static_cast<size_t>(leadIdx)]);
                        }
                    }

                    uint8_t inStation0 = 255;
                    if (reader.hasInStation0) {
                        if (reader.inStation0Unsigned) {
                            const auto* v = reader.brInSt0U.getEntry(entry);
                            if (v && static_cast<size_t>(leadIdx) < v->size()) {
                                inStation0 = ((*v)[static_cast<size_t>(leadIdx)] != 0u) ? 1 : 0;
                            }
                        } else {
                            const auto* v = reader.brInSt0I.getEntry(entry);
                            if (v && static_cast<size_t>(leadIdx) < v->size()) {
                                inStation0 = ((*v)[static_cast<size_t>(leadIdx)] != 0) ? 1 : 0;
                            }
                        }
                    }

                    int8_t trkCharge = 0;
                    if (reader.chargeIsDouble) {
                        const auto* v = reader.brChargeD.getEntry(entry);
                        if (v && static_cast<size_t>(leadIdx) < v->size()) {
                            const double q = (*v)[static_cast<size_t>(leadIdx)];
                            trkCharge = (q > 0.0) ? 1 : ((q < 0.0) ? -1 : 0);
                        }
                    } else {
                        const auto* v = reader.brChargeI.getEntry(entry);
                        if (v && static_cast<size_t>(leadIdx) < v->size()) {
                            const int q = (*v)[static_cast<size_t>(leadIdx)];
                            trkCharge = (q > 0) ? 1 : ((q < 0) ? -1 : 0);
                        }
                    }

                    TrackSummary tk{};
                    tk.nTracks = longTracks;
                    tk.leadPz0GeV = pz0GeV;
                    tk.leadP0GeV = p0GeV;
                    tk.leadPx0GeV = px0GeV;
                    tk.leadPy0GeV = py0GeV;
                    tk.leadCharge = static_cast<double>(trkCharge);
                    tk.leadNLayers = nLayers;
                    tk.leadNDoF = ndof;
                    tk.leadChi2NDF = chi2Ndf;
                    tk.leadRMax = rMax;
                    tk.leadThetaMrad = thetaMrad;
                    for (int p = 0; p < 8; ++p) {
                        const double cx = cleanExtrapCoord(safeD(reader.brTrkX[p].getEntry(entry)));
                        const double cy = cleanExtrapCoord(safeD(reader.brTrkY[p].getEntry(entry)));
                        tk.x[p] = cx;
                        tk.y[p] = cy;
                        tk.validPos[p] = std::isfinite(cx) && std::isfinite(cy);
                    }
                    // Official Track_rIFT = hypot(Track_X_atVetoStation2, Track_Y_atVetoStation2) (plane 2!)
                    const double rIft = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
                    const double rVn = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;

                    // Stage-2 Scintillators
                    std::array<int32_t, 16> pmtSt;
                    pmtSt.fill(-1);
                    std::array<float, 16> pmtBcid{}, pmtTrig{}, pmtLoc{}, pmtQRaw{}, pmtQChg{}, pmtW{};
                    pmtBcid.fill(kNaNF); pmtTrig.fill(kNaNF); pmtLoc.fill(kNaNF);
                    pmtQRaw.fill(kNaNF); pmtQChg.fill(kNaNF); pmtW.fill(kNaNF);
                    for (int i = 0; i < 16; ++i) {
                        if (reader.brPmtSt[i].bound()) { reader.brPmtSt[i].getEntry(entry); pmtSt[i] = reader.brPmtSt[i].asI32(-1); }
                        if (reader.brPmtBcid[i].bound()) { reader.brPmtBcid[i].getEntry(entry); pmtBcid[i] = reader.brPmtBcid[i].asFloat(kNaNF); }
                        if (reader.brPmtTrig[i].bound()) { reader.brPmtTrig[i].getEntry(entry); pmtTrig[i] = reader.brPmtTrig[i].asFloat(kNaNF); }
                        if (reader.brPmtLoc[i].bound()) { reader.brPmtLoc[i].getEntry(entry); pmtLoc[i] = reader.brPmtLoc[i].asFloat(kNaNF); }
                        if (reader.brPmtQRaw[i].bound()) { reader.brPmtQRaw[i].getEntry(entry); pmtQRaw[i] = reader.brPmtQRaw[i].asFloat(kNaNF); }
                        if (reader.brPmtQChg[i].bound()) { reader.brPmtQChg[i].getEntry(entry); pmtQChg[i] = reader.brPmtQChg[i].asFloat(kNaNF); }
                        if (reader.brPmtWidth[i].bound()) { reader.brPmtWidth[i].getEntry(entry); pmtW[i] = reader.brPmtWidth[i].asFloat(kNaNF); }
                    }

                    float vn0RedIn = -1.0f, vn1RedIn = -1.0f;
                    if (reader.hasReducedCharge) {
                        reader.brVn0RedQ.getEntry(entry);
                        reader.brVn1RedQ.getEntry(entry);
                        vn0RedIn = reader.brVn0RedQ.asFloat(-1.0f);
                        vn1RedIn = reader.brVn1RedQ.asFloat(-1.0f);
                    }

                    std::array<int32_t, 2> gmSt{{-1, -1}};
                    std::array<float, 2> gmBcid{{kNaNF, kNaNF}}, gmTrig{{kNaNF, kNaNF}}, gmLoc{{kNaNF, kNaNF}}, gmQRaw{{kNaNF, kNaNF}};
                    if (reader.hasVetoGm) {
                        for (int g = 0; g < 2; ++g) {
                            if (reader.brGmSt[g].bound()) { reader.brGmSt[g].getEntry(entry); gmSt[g] = reader.brGmSt[g].asI32(-1); }
                            if (reader.brGmBcid[g].bound()) { reader.brGmBcid[g].getEntry(entry); gmBcid[g] = reader.brGmBcid[g].asFloat(kNaNF); }
                            if (reader.brGmTrig[g].bound()) { reader.brGmTrig[g].getEntry(entry); gmTrig[g] = reader.brGmTrig[g].asFloat(kNaNF); }
                            if (reader.brGmLoc[g].bound()) { reader.brGmLoc[g].getEntry(entry); gmLoc[g] = reader.brGmLoc[g].asFloat(kNaNF); }
                            if (reader.brGmQRaw[g].bound()) { reader.brGmQRaw[g].getEntry(entry); gmQRaw[g] = reader.brGmQRaw[g].asFloat(kNaNF); }
                        }
                    }

                    // Calo raw charge sum + optional E_EM (MeV -> GeV)
                    float caloQSum = kNaNF;
                    {
                        double sum = 0.0;
                        int nOk = 0;
                        for (int c = 0; c < 4; ++c) {
                            if (reader.brCaloQRaw[c].bound()) {
                                reader.brCaloQRaw[c].getEntry(entry);
                                const double q = reader.brCaloQRaw[c].asDouble(kNaN);
                                if (std::isfinite(q)) { sum += q; ++nOk; }
                            }
                        }
                        if (nOk > 0) caloQSum = static_cast<float>(sum);
                    }
                    float caloEEmGeV = kNaNF;
                    if (reader.brCaloTotEEm.bound()) {
                        reader.brCaloTotEEm.getEntry(entry);
                        const double e = reader.brCaloTotEEm.asDouble(kNaN);
                        // Live Calo*_total_E_EM is unconditionally in MeV -> GeV (* 1e-3, no cliff!)
                        if (std::isfinite(e)) caloEEmGeV = static_cast<float>(e * 1e-3);
                    } else {
                        double sum = 0.0;
                        int nOk = 0;
                        for (int c = 0; c < 4; ++c) {
                            if (reader.brCaloEEm[c].bound()) {
                                reader.brCaloEEm[c].getEntry(entry);
                                const double e = reader.brCaloEEm[c].asDouble(kNaN);
                                if (std::isfinite(e)) { sum += e * 1e-3; ++nOk; }
                            }
                        }
                        if (nOk > 0) caloEEmGeV = static_cast<float>(sum);
                    }

                    // Build RawInputArray + run TimingCalibrator
                    VaultPhysicsEvent tmpV{};
                    tmpV.run = run;
                    tmpV.eventID = static_cast<Long64_t>(eventId);
                    for (int i = 0; i < 16; ++i) {
                        tmpV.pmt_status[i] = pmtSt[i];
                        tmpV.pmt_bcid[i] = pmtBcid[i];
                        tmpV.pmt_trig[i] = pmtTrig[i];
                        tmpV.pmt_loc[i] = pmtLoc[i];
                        tmpV.pmt_q_raw[i] = pmtQRaw[i];
                        tmpV.pmt_width[i] = pmtW[i];
                    }
                    RawInputArray raw{};
                    buildRawChannelsFromVault(run, isMcSample, reader.hasNativeV11, reader.hasPs23, reader.hasMuon,
                                              tk, tmpV, calib, raw);

                    const float v20Q = std::isfinite(pmtQChg[4]) ? pmtQChg[4] : pmtQRaw[4];
                    const float v21Q = std::isfinite(pmtQChg[5]) ? pmtQChg[5] : pmtQRaw[5];
                    const float timBotQ = (std::isfinite(pmtQChg[6]) && std::isfinite(pmtQChg[7]))
                        ? (pmtQChg[6] + pmtQChg[7]) : (pmtQRaw[6] + pmtQRaw[7]);
                    const float timTopQ = (std::isfinite(pmtQChg[8]) && std::isfinite(pmtQChg[9]))
                        ? (pmtQChg[8] + pmtQChg[9]) : (pmtQRaw[8] + pmtQRaw[9]);
                    const float ps0Fit = std::isfinite(pmtQChg[10]) ? pmtQChg[10] : pmtQRaw[10];
                    const float ps1Fit = std::isfinite(pmtQChg[11]) ? pmtQChg[11] : pmtQRaw[11];
                    const float ps0Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(isBrokenP0013, ps0Fit, pmtQRaw[10]);
                    const float ps1Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(isBrokenP0013, ps1Fit, pmtQRaw[11]);
                    const float ps0MaxRaw = computePsMaxRaw(ps0Fit, pmtQRaw[10]);
                    const float ps1MaxRaw = computePsMaxRaw(ps1Fit, pmtQRaw[11]);

                    ReducedChargePolicy::LayerInput rcIn0{};
                    rcIn0.useReducedCharge = reader.hasReducedCharge;
                    rcIn0.isMC = isMcSample;
                    rcIn0.longTracks = longTracks;
                    rcIn0.vnStatus = pmtSt[0];
                    rcIn0.qRedIn = vn0RedIn;
                    rcIn0.qRaw = pmtQRaw[0];
                    ReducedChargePolicy::LayerInput rcIn1 = rcIn0;
                    rcIn1.vnStatus = pmtSt[1];
                    rcIn1.qRedIn = vn1RedIn;
                    rcIn1.qRaw = pmtQRaw[1];
                    const auto eval0 = ReducedChargePolicy::evaluateLayer(rcIn0);
                    const auto eval1 = ReducedChargePolicy::evaluateLayer(rcIn1);

                    const bool hasRunOff = isMcSample || (calibratedDataRuns.count(run) > 0);
                    TimingCalib::EventTimingOutput evt{};
                    if (isMcSample && calib.hasMcCalib()) {
                        evt = calib.calibrateMCEvent(
                            run, static_cast<int64_t>(eventId), raw, true, true,
                            TimingCalib::McTargetEraPolicy::MatchedGeometryOnly, true);
                    } else if (!isMcSample && hasRunOff && calib.hasOffsets()) {
                        evt = calib.calibrateDataEvent(run, raw, calib.hasTofMaps(), true);
                    }

                    const std::string covPeriod = !evt.resolvedTargetPeriod.empty()
                        ? evt.resolvedTargetPeriod
                        : (isMcSample ? TimingCalibrator::targetDataPeriodForMC(run, static_cast<int64_t>(eventId))
                                      : canonicalPeriodForDataRun(run));
                    const auto covModel = calib.periodCovarianceModel(covPeriod);
                    const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);
                    const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
                    const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
                        evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownWithPS23, 0u);
                    const bool hasValidPs23 =
                        evt.channels[static_cast<int>(TimingChannel::Preshower2)].valid ||
                        evt.channels[static_cast<int>(TimingChannel::Preshower3)].valid;
                    const auto downNoPs = hasValidPs23
                        ? TimingCalibrator::fitDownstreamReferenceModeCached(
                              evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownNoPS23, 0u)
                        : down;

                    const double dt0 = (down.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - down.t0Ns) : kNaN;
                    const double dt1 = (down.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - down.t0Ns) : kNaN;
                    const double dt0Np = (downNoPs.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - downNoPs.t0Ns) : kNaN;
                    const double dt1Np = (downNoPs.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - downNoPs.t0Ns) : kNaN;
                    const double rawDelayMax = computeConservativeRawDelayMax(raw);

                    const float gm0DtRaw = reader.hasVetoGm
                        ? computeVetoGmDtRaw(run, gmSt[0], gmTrig[0], gmLoc[0], evt, down, raw, calib) : kNaNF;
                    const float gm1DtRaw = reader.hasVetoGm
                        ? computeVetoGmDtRaw(run, gmSt[1], gmTrig[1], gmLoc[1], evt, down, raw, calib) : kNaNF;

                    bool gm0OffOk = false, gm1OffOk = false;
                    double gm0DtCal = kNaN, gm1DtCal = kNaN;
                    auto itGm = preVetoGmOffsets.find(run);
                    if (itGm != preVetoGmOffsets.end()) {
                        if (itGm->second.valid0 && std::isfinite(gm0DtRaw)) {
                            gm0OffOk = true;
                            gm0DtCal = static_cast<double>(gm0DtRaw) - itGm->second.t0_0;
                        }
                        if (itGm->second.valid1 && std::isfinite(gm1DtRaw)) {
                            gm1OffOk = true;
                            gm1DtCal = static_cast<double>(gm1DtRaw) - itGm->second.t0_1;
                        }
                    }

                    const float timQMatch = computeTimQMatch(tk.validPos[3], tk.y[3], timTopQ, timBotQ);

                    // ── LAYERS 1–5 FAIL-CLOSED BLINDING FIREWALL (BEFORE ANY HISTOGRAM OR TREE FILL!) ──
                    BlindingEvalInput bIn{};
                    bIn.isMC = isMcSample;
                    bIn.isTier2RawPhys = isTier2DataMode;
                    bIn.isVaultV5LowPz = false;
                    bIn.run = run;
                    bIn.periodId = pid;
                    bIn.distColl = distColl;
                    bIn.longTracks = longTracks;
                    bIn.v20Charge = v20Q;
                    bIn.v21Charge = v21Q;
                    bIn.leadYatTrig = leadYTrig;
                    bIn.timTopCharge = timTopQ;
                    bIn.timBotCharge = timBotQ;
                    bIn.timQMatch = timQMatch;
                    bIn.ps0ChargeEff = ps0Eff;
                    bIn.ps1ChargeEff = ps1Eff;
                    bIn.ps0ChargeMaxRaw = ps0MaxRaw;
                    bIn.ps1ChargeMaxRaw = ps1MaxRaw;
                    // Quantize float32-stored fields BEFORE firewall evaluation so extractor -> soa_builder -> calib
                    // agree bit-for-bit on all boundary cuts (-1.8, 1.2, 1.5, 40.0, 45.0, 100.0)!
                    auto qF32 = [](double x) noexcept -> double {
                        return static_cast<double>(static_cast<float>(x));
                    };
                    bIn.pz0GeV = qF32(pz0GeV);
                    bIn.nLayers = nLayers;
                    bIn.ndof = qF32(ndof);
                    bIn.chi2Ndf = qF32(chi2Ndf);
                    bIn.rMax = qF32(rMax);
                    bIn.rIft = qF32(rIft);
                    bIn.rVn = qF32(rVn);
                    bIn.thetaMrad = qF32(thetaMrad);
                    bIn.hasRed = reader.hasReducedCharge;
                    bIn.q0Raw = pmtQRaw[0];
                    bIn.q1Raw = pmtQRaw[1];
                    bIn.q0Red = reader.hasReducedCharge
                        ? ((!eval0.zoneA && (!std::isfinite(eval0.effectiveRedQ) || eval0.effectiveRedQ < 30.0f))
                           ? kNaNF : eval0.effectiveRedQ)
                        : -1.0f;
                    bIn.q1Red = reader.hasReducedCharge
                        ? ((!eval1.zoneA && (!std::isfinite(eval1.effectiveRedQ) || eval1.effectiveRedQ < 30.0f))
                           ? kNaNF : eval1.effectiveRedQ)
                        : -1.0f;
                    bIn.hasCalibratedTime = hasRunOff;
                    bIn.downValid = down.valid;
                    bIn.downNoPs23Valid = downNoPs.valid;
                    bIn.vn0Valid = evt.channels[iVN0].valid;
                    bIn.vn1Valid = evt.channels[iVN1].valid;
                    bIn.dt0 = qF32(dt0);
                    bIn.dt1 = qF32(dt1);
                    bIn.dt0NoPs23 = qF32(dt0Np);
                    bIn.dt1NoPs23 = qF32(dt1Np);
                    bIn.rawDelayMax = qF32(rawDelayMax);
                    bIn.hasVetoGm = reader.hasVetoGm;
                    bIn.vetoGmActive = isVetoGmAct;
                    bIn.deadVnHv = isDeadVn;
                    bIn.gm0OffsetValid = gm0OffOk;
                    bIn.gm1OffsetValid = gm1OffOk;
                    bIn.gm0QRaw = reader.hasVetoGm ? gmQRaw[0] : kNaNF;
                    bIn.gm1QRaw = reader.hasVetoGm ? gmQRaw[1] : kNaNF;
                    bIn.gm0DtCal = (gm0OffOk && std::isfinite(gm0DtRaw)) ? (static_cast<double>(gm0DtRaw) - itGm->second.t0_0) : kNaN;
                    bIn.gm1DtCal = (gm1OffOk && std::isfinite(gm1DtRaw)) ? (static_cast<double>(gm1DtRaw) - itGm->second.t0_1) : kNaN;

                    const auto bl = evaluateBlindingFirewall(bIn);
                    if (isTier2DataMode && bl.shouldHardDropInTier2()) {
                        if (bl.dropL1) { ++nDropL1; ++rl.n_drop_l1; }
                        else if (bl.blindL2) { ++nDropL2; ++rl.n_drop_l2; }
                        else if (bl.blindL3) { ++nDropL3; ++rl.n_drop_l3; }
                        else if (bl.blindL4) { ++nDropL4; ++rl.n_drop_l4; }
                        continue; // HARD DROP BEFORE SHARD WRITE!
                    }

                    const bool passPhysTrig = isMcSample || ((inputBits & (0x8 | 0x10 | 0x20 | 0x40)) != 0);
                    const bool hitsTimNom = tk.validPos[3] && std::isfinite(tk.y[3]) && (
                        (tk.y[3] > 20.0 && std::isfinite(timTopQ) && timTopQ > 20.0f) ||
                        (tk.y[3] < -20.0 && std::isfinite(timBotQ) && timBotQ > 20.0f) ||
                        (std::abs(tk.y[3]) <= 20.0 && std::isfinite(timTopQ) && std::isfinite(timBotQ) &&
                         (timTopQ + timBotQ) > 20.0f));
                    const bool passDownScintNom =
                        std::isfinite(v20Q) && v20Q > 40.0f &&
                        std::isfinite(v21Q) && v21Q > 40.0f &&
                        hitsTimNom &&
                        std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                        std::isfinite(ps1Eff) && ps1Eff > 2.5f;
                    const bool passLeadTrkNom = std::isfinite(pz0GeV) && pz0GeV > 100.0 &&
                        nLayers >= 7u && std::isfinite(ndof) && ndof >= 9.0 &&
                        std::isfinite(chi2Ndf) && chi2Ndf < 15.0;
                    const bool passLeadTrkLowPz = std::isfinite(pz0GeV) && pz0GeV >= 25.0 &&
                        pz0GeV < 100.0 && nLayers >= 6u &&
                        std::isfinite(ndof) && ndof >= 9.0 &&
                        std::isfinite(chi2Ndf) && chi2Ndf < 15.0;

                    // Pre-thinning VetoNu 4-edge tomography: strictly symmetric Data vs MC acceptance
                    // (ZERO VetoNu self-tag, ZERO hasVetoGm asymmetry, ZERO A_prom/E_max, excludes dead-zone (40, 45)!)
                    if (!isGenieSample && !isDeadVn && isColl && passPhysTrig &&
                        passDownScintNom && !bl.anyBlindMask() && !bl.inEmax &&
                        tk.validPos[0] && std::isfinite(tk.x[0]) && std::isfinite(tk.y[0])) {
                        const bool inDeadZone40_45 = std::isfinite(pz0GeV) && pz0GeV > 40.0 && pz0GeV < 45.0;
                        const bool symUltraLow = std::isfinite(pz0GeV) && pz0GeV >= 12.0 && pz0GeV <= 40.0;
                        const bool symOuterAtlas = !bl.inEAtlas && !inDeadZone40_45 &&
                            std::isfinite(pz0GeV) && pz0GeV >= 12.0;
                        const bool symHiPzNoGm = std::isfinite(pz0GeV) && pz0GeV > 100.0 && (
                            (rVn >= 120.0 && rMax < 95.0 && rIft < 95.0 && thetaMrad < 25.0) ||
                            (rVn > 120.0 && thetaMrad > 25.0) ||
                            (rVn < 120.0 && rMax < 135.0 && rIft < 135.0 && thetaMrad < 55.0 &&
                             (rMax >= 125.0 || rIft >= 118.0 || thetaMrad >= 45.0)));
                        if (symUltraLow || symOuterAtlas || symHiPzNoGm) {
                            auto& tm = tomoVn4Edge[pid];
                            tm.init();
                            const bool vn0Pass = std::isfinite(pmtQRaw[0]) && pmtQRaw[0] >= 40.0f;
                            const bool vn1Pass = std::isfinite(pmtQRaw[1]) && pmtQRaw[1] >= 40.0f;
                            tm.fill(tk.x[0], tk.y[0], vn0Pass, vn1Pass, args.strideWeight);
                            ++nTomoVn4eFilled;
                        }
                    }

                    // Tier-2A/2B skim & core prescaling to stay well under ~0.6 GB/batch
                    double evtWeight = args.strideWeight;
                    if (isTier2DataMode) {
                        if (!std::isfinite(pz0GeV) || pz0GeV < 12.0 || !std::isfinite(thetaMrad) || thetaMrad >= 130.0) {
                            continue;
                        }
                        if (isColl) {
                            if (!passPhysTrig) continue;
                            // Inside nominal core (already 100% in Vault), prescale W1 Prompt-2H by 1/20 unless VetoGm-tagged
                            const bool isRedundantCorePrompt = bl.inEmax && bl.isW1Prompt2H && !bl.isW3VetoGmPrompt && !bl.isW2NegMirror;
                            if (isRedundantCorePrompt) {
                                if (deterministicUniform01(run, static_cast<int64_t>(eventId), 0x5227c0de12345678ULL) >= 0.05) {
                                    continue;
                                }
                                evtWeight *= 20.0;
                            }
                        } else if (!isNonColl) {
                            continue;
                        }
                    }

                    const uint8_t reg = classifyRegionS227(
                        isMcSample, false, isTier2DataMode, isColl, isNonColl, isBeam1, isUnpaired,
                        passPhysTrig, passDownScintNom, passLeadTrkNom, passLeadTrkLowPz,
                        reader.hasVetoGm, pz0GeV, rMax, rIft, rVn, thetaMrad, bl);

                    if (isTier2DataMode && reg == REG_NONE) continue;

                    // Defense-in-depth L5 check
                    if (isTier2DataMode) {
                        if (reg == REG_CR_ULTRALOWPZ && !(std::isfinite(pz0GeV) && pz0GeV >= 12.0 && pz0GeV <= 40.0)) {
                            ++blindingLeakedData;
                            throw std::logic_error("BLINDING VIOLATION L5: Tier-2 REG_CR_ULTRALOWPZ boundary!");
                        }
                        if ((reg == REG_CR_LOWPZ || reg == REG_CR_LOWPZ_OUTER || reg == REG_CR_LOWPZ_EDGE) &&
                            !(std::isfinite(pz0GeV) && pz0GeV < 100.0)) {
                            ++blindingLeakedData;
                            throw std::logic_error("BLINDING VIOLATION L5: Tier-2 REG_CR_LOWPZ boundary!");
                        }
                    }

                    int16_t nClust0 = -1;
                    if (reader.brNClusters0.bound()) {
                        reader.brNClusters0.getEntry(entry);
                        nClust0 = clampI16(reader.brNClusters0.asI32(-1));
                    }
                    double ca = isMcSample ? defaultMcCrossingAngleUrad(run) : 0.0;
                    if (reader.brCrossingAngle.bound()) {
                        reader.brCrossingAngle.getEntry(entry);
                        const double vca = reader.brCrossingAngle.asDouble(kNaN);
                        if (std::isfinite(vca) && std::abs(vca) > 1e-6) ca = vca;
                    }

                    // Fill Schema 22701 output row
                    outRow = S227EventRow{};
                    outRow.run = run;
                    outRow.event_id = static_cast<ULong64_t>(eventId);
                    outRow.period_id = pid;
                    outRow.region_s227 = reg;
                    outRow.source_id = srcId;
                    outRow.dist_coll = clampI16(distColl);
                    {
                        int32_t du = 9999;
                        if (distUnpB1 > -9000) du = std::min(du, std::abs(distUnpB1));
                        if (distUnpB2 > -9000) du = std::min(du, std::abs(distUnpB2));
                        outRow.dist_unp_min = clampI16(du);
                    }

                    uint32_t fl = 0u;
                    if (isMcSample) fl |= kFlagIsMc;
                    if (isColl) fl |= kFlagIsColl;
                    if (reader.hasReducedCharge) fl |= kFlagHasRed;
                    if (down.valid) fl |= kFlagDownValid;
                    if (evt.channels[iVN0].valid) fl |= kFlagVn0Valid;
                    if (evt.channels[iVN1].valid) fl |= kFlagVn1Valid;
                    if (bl.isW1Prompt2H) fl |= kFlagPromptBothFits;
                    if (reader.hasVetoGm) fl |= kFlagHasVetoGm;
                    if (isVetoGmAct) fl |= kFlagVetoGmActive;
                    if (isDeadVn) fl |= kFlagDeadVnHv;
                    if (passDownScintNom) fl |= kFlagPassDownScintNom;
                    if (bl.inKinSrSuperset) fl |= kFlagPassKinSrNom;
                    if (bl.inEmax) fl |= kFlagInEmax;
                    if (bl.inEAtlas) fl |= kFlagInEAtlas;
                    if (isCaloNu) fl |= kFlagIsCaloNuRun;
                    if (isP0013Reco) fl |= kFlagIsP0013;
                    if (bl.isW1Prompt2H) fl |= kFlagIsW1Prompt2H;
                    if (bl.isW2NegMirror) fl |= kFlagIsW2NegMirror;
                    if (bl.isW3VetoGmPrompt) fl |= kFlagIsW3VetoGmPrompt;
                    if (bl.isW4OneHitPrompt) fl |= kFlagIsW4OneHitPrompt;
                    if (bl.isW5LegacyCr) fl |= kFlagIsW5LegacyCr;
                    if (isEmpty) fl |= kFlagIsEmptyBcid;
                    if (isUnpB1) fl |= kFlagIsUnpB1;
                    if (isUnpB2) fl |= kFlagIsUnpB2;
                    if (reader.isBckTracking) fl |= kFlagIsBckTracking;
                    if (downNoPs.valid) fl |= kFlagDownNoPs23Valid;
                    if (bl.blindedNoPs23) fl |= kFlagBlindedNoPs23;
                    if (hasRunOff) fl |= kFlagHasCalibratedTime;
                    outRow.flags_s227 = fl;

                    outRow.weight = evtWeight;
                    outRow.weight_raw = args.strideWeight;

                    outRow.q0_raw = pmtQRaw[0];
                    outRow.q1_raw = pmtQRaw[1];
                    outRow.q0_red = bIn.q0Red;
                    outRow.q1_red = bIn.q1Red;
                    outRow.dt0 = static_cast<float>(dt0);
                    outRow.dt1 = static_cast<float>(dt1);
                    outRow.dt0_nops23 = static_cast<float>(dt0Np);
                    outRow.dt1_nops23 = static_cast<float>(dt1Np);
                    outRow.raw_delay_max = static_cast<float>(rawDelayMax);
                    outRow.vn_status = packVnStatus(pmtSt[0], pmtSt[1]);

                    outRow.gm0_q_raw = reader.hasVetoGm ? gmQRaw[0] : kNaNF;
                    outRow.gm1_q_raw = reader.hasVetoGm ? gmQRaw[1] : kNaNF;
                    outRow.gm0_dt_raw = gm0DtRaw;
                    outRow.gm1_dt_raw = gm1DtRaw;

                    outRow.v10_q_raw = pmtQRaw[2];
                    outRow.v11_q_raw = reader.hasNativeV11 ? pmtQRaw[3] : kNaNF;
                    outRow.v20_q = v20Q;
                    outRow.v21_q = v21Q;
                    outRow.tim_q_match = timQMatch;
                    if (tk.validPos[3]) {
                        const double yMid = isMcSample ? kTimMidMcY0Mm : (kTimMidDataY0Mm + kTimMidDataSlope * tk.x[3]);
                        outRow.dy_tim_mm = static_cast<float>(tk.y[3] - yMid);
                    }
                    outRow.ps0_q = ps0Eff;
                    outRow.ps1_q = ps1Eff;
                    outRow.ps0_q_maxraw = ps0MaxRaw;
                    outRow.ps1_q_maxraw = ps1MaxRaw;
                    outRow.ps2_q_raw = reader.hasPs23 ? pmtQRaw[12] : kNaNF;
                    outRow.ps3_q_raw = reader.hasPs23 ? pmtQRaw[13] : kNaNF;
                    outRow.calo_q_sum = caloQSum;

                    outRow.mu0_q_raw = reader.hasMuon ? pmtQRaw[14] : kNaNF;
                    outRow.mu1_q_raw = reader.hasMuon ? pmtQRaw[15] : kNaNF;
                    outRow.calo_e_em_gev = caloEEmGeV;
                    outRow.n_clusters0 = nClust0;
                    outRow.in_station0 = inStation0;
                    outRow.dt_tof_ps_v2 = computeDtTofPsV2(evt, raw);

                    outRow.p0_gev = static_cast<float>(p0GeV);
                    outRow.pz0_gev = static_cast<float>(pz0GeV);
                    outRow.px0_gev = static_cast<float>(px0GeV);
                    outRow.py0_gev = static_cast<float>(py0GeV);
                    outRow.charge = trkCharge;
                    outRow.n_layers = static_cast<UChar_t>(std::min<uint32_t>(255u, nLayers));
                    outRow.ndof = static_cast<float>(ndof);
                    outRow.chi2_ndf = static_cast<float>(chi2Ndf);
                    outRow.theta_mrad = static_cast<float>(thetaMrad);
                    outRow.r_max = static_cast<float>(rMax);
                    outRow.r_ift = static_cast<float>(rIft);
                    outRow.x_ift = tk.validPos[2] ? static_cast<float>(tk.x[2]) : kNaNF;
                    outRow.y_ift = tk.validPos[2] ? static_cast<float>(tk.y[2]) : kNaNF;
                    outRow.r_vn = static_cast<float>(rVn);
                    outRow.x_vn = tk.validPos[0] ? static_cast<float>(tk.x[0]) : kNaNF;
                    outRow.y_vn = tk.validPos[0] ? static_cast<float>(tk.y[0]) : kNaNF;
                    outRow.x_v1 = tk.validPos[1] ? static_cast<float>(tk.x[1]) : kNaNF;
                    outRow.y_v1 = tk.validPos[1] ? static_cast<float>(tk.y[1]) : kNaNF;
                    outRow.y_nu_reco = tk.validPos[2]
                        ? static_cast<float>(computeRapidityLOS(tk.x[2], tk.y[2], ca, -12.3))
                        : kNaNF;

                    if (isMcSample) {
                        outRow.truth_pdg = truthPdg;
                        outRow.truth_nu_pdg = truthNuPdg;
                        outRow.truth_e_gev = truthEGeV;
                        outRow.truth_px_gev = truthPxGeV;
                        outRow.truth_py_gev = truthPyGeV;
                        outRow.truth_pz_gev = truthPzGeV;
                        outRow.truth_vx_mm = truthVxMm;
                        outRow.truth_vy_mm = truthVyMm;
                        outRow.truth_vz_mm = truthVzMm;
                        outRow.truth_mu_p_gev = truthMuPGeV;
                        outRow.truth_is_cc = truthIsCc;
                        outRow.truth_is_fid = truthIsFid;
                        outRow.genie_class = genieClass;
                        outRow.stratum_id = static_cast<UChar_t>(args.stratumId);
                        outRow.w_gen = 1.0;
                        outRow.q_proposal = 1.0;
                    }

                    outTree->Fill();
                    ++nEventsSaved;
                    ++rl.n_saved;
                }
                reader.close();
            }
        }

        // ── Write output ROOT objects (TTrees + directories) ──────────────────
        outFile->cd();
        outTree->Write();

        TTree* ledgerTree = new TTree("s227_run_ledger", "Stage 227 per-run exposure & blinding counters");
        S227RunLedgerRow lRow{};
        attachS227RunLedgerBranches(ledgerTree, lRow);
        for (const auto& [rn, val] : runLedgers) {
            lRow = val;
            ledgerTree->Fill();
        }
        ledgerTree->Write();

        if (!mergedTruthDenoms.empty()) {
            TTree* tdTree = new TTree("s227_truth_denoms", "Stage 227 GENIE truth denominators");
            TruthDenomRow td{};
            tdTree->Branch("run", &td.run, "run/I");
            tdTree->Branch("bin30_box_m12", td.bin30BoxM12.data(), "bin30_box_m12[30]/D");
            tdTree->Branch("bin30_lead_m12", td.bin30LeadM12.data(), "bin30_lead_m12[30]/D");
            tdTree->Branch("bin30_box_p12", td.bin30BoxP12.data(), "bin30_box_p12[30]/D");
            tdTree->Branch("bin30_lead_p12", td.bin30LeadP12.data(), "bin30_lead_p12[30]/D");
            tdTree->Branch("fid_E_nu", td.fidEnu.data(), "fid_E_nu[24]/D");
            tdTree->Branch("fid_pz_mu", td.fidPzMu.data(), "fid_pz_mu[24]/D");
            tdTree->Branch("fid_y_inel", td.fidYInel.data(), "fid_y_inel[20]/D");
            tdTree->Branch("fid_z_vtx", td.fidZVtx.data(), "fid_z_vtx[30]/D");
            tdTree->Branch("fid_r_vtx", td.fidRVtx.data(), "fid_r_vtx[20]/D");
            tdTree->Branch("fid_q_mu", td.fidQMu.data(), "fid_q_mu[2]/D");
            for (const auto& [rn, row] : mergedTruthDenoms) {
                td = row;
                tdTree->Fill();
            }
            tdTree->Write();
        }

        if (!mergedV1AccB5.empty()) {
            TDirectory* b5Out = outFile->mkdir("v1_acc_b5");
            for (auto& [subName, hmap] : mergedV1AccB5) {
                TDirectory* targetDir = subName.empty() ? b5Out : b5Out->mkdir(subName.c_str());
                targetDir->cd();
                for (auto& [hn, hptr] : hmap) {
                    if (hptr) hptr->Write(hn.c_str());
                }
            }
        }

        if (!tomoVn4Edge.empty()) {
            TDirectory* tomoRoot = outFile->mkdir("tomo_vn_4edge");
            constexpr std::array<const char*, 3> kProbes = {{"vn0", "vn1", "vnor"}};
            constexpr std::array<const char*, 2> kAxes = {{"x", "y"}};
            for (const auto& [pid, tm] : tomoVn4Edge) {
                if (!tm.initialized) continue;
                TDirectory* pdir = tomoRoot->mkdir(periodNameFromId(pid).c_str());
                pdir->cd();
                for (int pr = 0; pr < 3; ++pr) {
                    const std::string pfx2 = std::string("h_vn4e_2d_") + kProbes[pr];
                    tm.map2dPass[pr].toTH2D(pfx2 + "_pass", pfx2 + "_pass")->Write();
                    tm.map2dTot[pr].toTH2D(pfx2 + "_tot", pfx2 + "_tot")->Write();
                    tm.map2dPassW2[pr].toTH2D(pfx2 + "_pass_w2", pfx2 + "_pass_w2")->Write();
                    tm.map2dTotW2[pr].toTH2D(pfx2 + "_tot_w2", pfx2 + "_tot_w2")->Write();
                    for (int ax = 0; ax < 2; ++ax) {
                        const std::string pfx1 = std::string("h_vn4e_1d_") + kAxes[ax] + "_" + kProbes[pr];
                        tm.strip1dPass[ax][pr].toTH1D(pfx1 + "_pass", pfx1 + "_pass").Write();
                        tm.strip1dTot[ax][pr].toTH1D(pfx1 + "_tot", pfx1 + "_tot").Write();
                        tm.strip1dPassW2[ax][pr].toTH1D(pfx1 + "_pass_w2", pfx1 + "_pass_w2").Write();
                        tm.strip1dTotW2[ax][pr].toTH1D(pfx1 + "_tot_w2", pfx1 + "_tot_w2").Write();
                    }
                }
            }
        }

        outFile->Close();

        const double wallSec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tStart).count();

        if (blindingLeakedData != 0) {
            throw std::logic_error("BLINDING VIOLATION: blinding_leaked_data != 0!");
        }

        json summary = {
            {"tool", "s227_vault_and_mc_extractor"},
            {"schema_version", kSchemaVersion},
            {"blinding_guard_version", kBlindingGuardVersion},
            {"mode", args.mode},
            {"sample", args.sample},
            {"source_id", static_cast<int>(srcId)},
            {"stratum_id", args.stratumId},
            {"stride_weight", args.strideWeight},
            {"n_input_files", inputFiles.size()},
            {"n_files_opened", nFilesOpened},
            {"n_zero_entry_files", nZeroEntryFiles},
            {"n_events_read", nEventsRead},
            {"n_events_saved", nEventsSaved},
            {"n_runs_ledger", runLedgers.size()},
            {"n_tomo_vn4e_filled", nTomoVn4eFilled},
            {"n_drop_l1", nDropL1},
            {"n_drop_l2", nDropL2},
            {"n_drop_l3", nDropL3},
            {"n_drop_l4", nDropL4},
            {"n_flag_blind_l2", nFlagBlindL2},
            {"n_flag_blind_l3", nFlagBlindL3},
            {"n_flag_blind_l4", nFlagBlindL4},
            {"blinding_leaked_data", blindingLeakedData},
            {"output_root", args.outputPath},
            {"wall_s", wallSec},
        };

        if (!args.summaryJsonPath.empty()) {
            const auto jp = std::filesystem::path(args.summaryJsonPath).parent_path();
            if (!jp.empty()) std::filesystem::create_directories(jp);
            std::ofstream ofs(args.summaryJsonPath);
            ofs << summary.dump(2) << "\n";
        }
        std::cout << "[s227_extractor] OK mode=" << args.mode << " sample=" << args.sample
                  << " files=" << nFilesOpened << " (zero=" << nZeroEntryFiles << ")"
                  << " saved=" << nEventsSaved
                  << " dropL1=" << nDropL1 << " dropL2=" << nDropL2
                  << " dropL3=" << nDropL3 << " dropL4=" << nDropL4
                  << " leaked=" << blindingLeakedData
                  << " wall=" << wallSec << "s\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[s227_extractor] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
