/**
 * Stage 228 WP1 — Unblinded 2022–24 Data (P0 Ben/PRD868/B_ineff/B_fake/VR1) &
 * Official EOS MC (P1 4-Factor eps_reco + P2 5-Class Fake) Fast C++17 Extractor
 * (`s228_phys_and_mc_extractor.cxx`, Schema 22801-R2)
 *
 * EXACT BUILD COMMAND (Env A — LCG_109 gcc15, strict IEEE-754, NO -ffast-math):
 *   source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
 *   mkdir -p build_s228
 *   g++ -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math \
 *       -IAnalysisZipFramework/include $(root-config --cflags) \
 *       AnalysisZipFramework/s228_phys_and_mc_extractor.cxx \
 *       AnalysisZipFramework/source/TimingCalibration.cxx \
 *       $(root-config --libs) -lpthread -o build_s228/s228_phys_and_mc_extractor
 *
 * STRICT INVARIANTS:
 *   1. Single-threaded ROOT I/O (NO ROOT::EnableImplicitMT). Zstd-9 output (509).
 *   2. Strict branch pruning: SetBranchStatus("*", 0) + ~45 required branches ONLY (NEVER SpacePoint_*).
 *   3. Fail-closed data2224_unblind blinding: hard-abort (std::exit(2)) if ANY run > 17230 or populated
 *      MC truth (truth_pdg/truth_pz non-empty or MC path); count & drop |distanceToCollidingBCID| >= 3564;
 *      zero-oracle orthogonal timing-SR safeguard unconditionally redacting dt0=dt1=NaN for ALL Kin-SR_nom
 *      Zone-B rows (act0 || act1) in t_ineff_cand; omit dt from t_ben_prd_ledger.
 *   4. Per-PHYS-file event-ID stream-filtered AuxReducedCharge loader (< 50 MB peak RSS even on 16635/16930).
 *   5. MC mode preserves 100% of longTracks == 0 events with full truth_* denominators, globally unique
 *      (sample_id, (shardIdx<<36)|globalEntry) keys, and all 4 Veto schemas (incl. VetoNu-only).
 */

#include "AuxReducedChargeLoader.h"
#include "GRLUtils.h"
#include "ScannerIoUtils.h"
#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"
#include "TwoStagePhysReader.h"

#include <Compression.h>
#include <TChain.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TObjArray.h>
#include <TObject.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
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
using UnifiedTiming::FlexFloatBranch;
using UnifiedTiming::FlexIntBranch;
using UnifiedTiming::VecBranch;

constexpr int kSchemaVersion = 22802;
constexpr int kMaxUnblindedRun2224 = 17230;
constexpr double kPi = 3.14159265358979323846;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();
constexpr double kNomTofPsMinusV2Ns = 14.07;
constexpr double kNomTofV2MinusVnNs = 5.05;
constexpr double kNomTofPsMinusVnNs = 19.12;

// Canonical VetoNu CAD footprint at z = -3112.0 mm
constexpr double kVnXL = -140.0;
constexpr double kVnXR = +160.0;
constexpr double kVnYB = -196.0;
constexpr double kVnYT = +154.0;
constexpr double kZVnMm = -3112.0;
constexpr std::array<double, 3> kZStMm = {{47.4, 1237.4, 2427.4}};

constexpr uint32_t kMaskDownNoPs23 =
    (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) |
    (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9);

// ── Pure Guard & Physics Helpers (Unit-Tested in --self-test) ────────────────

inline bool isAllowedData2224Run(int run, bool isMC) noexcept {
    return (!isMC) && (run > 0) && (run <= kMaxUnblindedRun2224);
}

inline bool isValidDistColl(int distColl) noexcept {
    return (distColl > -3564) && (distColl < 3564);
}

inline bool isPopulatedMcTruth(const std::vector<int>* pdg, const std::vector<double>* pz) noexcept {
    return (pdg != nullptr && !pdg->empty()) || (pz != nullptr && !pz->empty());
}

inline bool isCaloNuDataRun(int run) noexcept { return run >= 15821 && run <= 16924; }
inline bool isDeadVetoNuRun(int run) noexcept { return run == 20667 || run == 20668 || run == 20675 || run == 20677; }

// Period5: 0=2022_pre8651, 1=2022_ben, 2=2023, 3=2024_noCaloNu, 4=2024_CaloNu
inline uint8_t classifyDataPeriod5(int run) noexcept {
    if (run < 8651) return 0;
    if (run < 10000) return 1;
    if (run < 14000) return 2;
    return isCaloNuDataRun(run) ? 4 : 3;
}

// Era3: 0=2022-23, 1=2024_noCaloNu, 2=2024_CaloNu
inline int classifyEra3(int run) noexcept {
    if (run < 14000) return 0;
    return isCaloNuDataRun(run) ? 2 : 1;
}

inline double cleanExtrapCoord(double v) noexcept {
    if (!std::isfinite(v)) return kNaN;
    if (std::abs(v - 999999.0) < 1.0 || std::abs(v) > 1.0e5) return kNaN;
    return v;
}

inline double computeVetoNuInsetMm(double x, double y) noexcept {
    if (!std::isfinite(x) || !std::isfinite(y)) return kNaN;
    return std::min({x - kVnXL, kVnXR - x, y - kVnYB, kVnYT - y});
}

// ATLAS 8-module SCT active wafer footprint at a tracker station (arXiv:2112.01116)
inline bool inSctActiveWafer(double x, double y) noexcept {
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    const double ax = std::abs(x), ay = std::abs(y);
    if (ax > 128.1 || ay > 127.12) return false;
    if (ax < 1.0 || ay < 1.0 || std::abs(ay - 63.56) < 1.0) return false;
    return true;
}

inline bool hitsTimingBen(double yTrig, float topRaw, float botRaw) noexcept {
    if (!std::isfinite(yTrig)) return false;
    if (yTrig > 20.0) return std::isfinite(topRaw) && (topRaw > 20.0f);
    if (yTrig < -20.0) return std::isfinite(botRaw) && (botRaw > 20.0f);
    if (std::abs(yTrig) < 20.0) {
        return std::isfinite(topRaw) && std::isfinite(botRaw) && ((topRaw + botRaw) > 20.0f);
    }
    return false;
}

inline bool hitsTimingPrd(double yTrig, float topFit, float botFit) noexcept {
    if (!std::isfinite(yTrig)) return false;
    if (yTrig > 20.0) return std::isfinite(topFit) && (topFit > 20.0f);
    if (yTrig < -20.0) return std::isfinite(botFit) && (botFit > 20.0f);
    return std::isfinite(topFit) && std::isfinite(botFit) && ((topFit + botFit) > 20.0f);
}

inline float matchedTimingCharge(double yTrig, float topQ, float botQ) noexcept {
    if (std::isfinite(yTrig)) {
        if (yTrig > 20.0) return topQ;
        if (yTrig < -20.0) return botQ;
    }
    return topQ + botQ;
}

inline bool passReducedCharge9p6(bool auxOk,
                                 const ReducedChargePolicy::LayerEvaluation& rc0,
                                 const ReducedChargePolicy::LayerEvaluation& rc1,
                                 float q0Raw,
                                 float q1Raw) noexcept {
    if (!auxOk || !rc0.zoneA || !rc1.zoneA) return false;
    const float q0 = rc0.valid ? rc0.effectiveRedQ : q0Raw;
    const float q1 = rc1.valid ? rc1.effectiveRedQ : q1Raw;
    return std::isfinite(q0) && std::isfinite(q1) && (q0 < 9.6f) && (q1 < 9.6f);
}

inline double pairMeanGood(bool g0, double t0, bool g1, double t1) noexcept {
    if (g0 && g1 && std::isfinite(t0) && std::isfinite(t1)) return 0.5 * (t0 + t1);
    if (g0 && std::isfinite(t0)) return t0;
    if (g1 && std::isfinite(t1)) return t1;
    return kNaN;
}

// Conservative TOF-corrected raw delay (matches UnifiedTiming::computeConservativeRawDelayMax)
inline double computeConservativeRawDelayMaxLocal(
    bool vn0Good, double vn0Loc, bool vn1Good, double vn1Loc,
    bool v20Good, double v20Loc, bool v21Good, double v21Loc,
    bool ps0Good, double ps0Loc, bool ps1Good, double ps1Loc) noexcept {
    double refT = kNaN;
    const double v2Mean = pairMeanGood(v20Good, v20Loc, v21Good, v21Loc);
    if (std::isfinite(v2Mean)) {
        refT = v2Mean - kNomTofV2MinusVnNs;
    } else {
        const double psMean = pairMeanGood(ps0Good, ps0Loc, ps1Good, ps1Loc);
        if (std::isfinite(psMean)) refT = psMean - kNomTofPsMinusVnNs;
    }
    if (!std::isfinite(refT)) return kNaN;
    const double d0 = (vn0Good && std::isfinite(vn0Loc)) ? (vn0Loc - refT) : kNaN;
    const double d1 = (vn1Good && std::isfinite(vn1Loc)) ? (vn1Loc - refT) : kNaN;
    if (std::isfinite(d0) && std::isfinite(d1)) return std::max(d0, d1);
    return std::isfinite(d0) ? d0 : d1;
}

inline bool goodVetoNuStatusPrd(int st0, int st1) noexcept {
    return ((st0 == 0 || st0 == 1) && (st1 == 0 || st1 == 1)) || (st0 == 0 && st1 == 16);
}

inline bool passCaloNuCleaning(int run, int v20St, int v21St, int vn0St, int vn1St) noexcept {
    if (!isCaloNuDataRun(run)) return true;
    const bool badV2 = (v20St == 528 || v21St == 528);
    return (!badV2) && goodVetoNuStatusPrd(vn0St, vn1St);
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline int8_t pdgToCharge(int pdg) noexcept {
    switch (pdg) {
        case -13: case -11: case -15: case 211: case 321: case 2212: return 1;
        case 13:  case 11:  case 15:  case -211: case -321: case -2212: return -1;
        default: return 0;
    }
}

int parseRunFromPath(const std::string& path) {
    const auto p1 = path.find("Faser-Physics-");
    if (p1 != std::string::npos && p1 + 20 <= path.size()) {
        const std::string tok = path.substr(p1 + 14, 6);
        if (std::all_of(tok.begin(), tok.end(), [](unsigned char c) { return std::isdigit(c); })) {
            return std::stoi(tok);
        }
    }
    std::stringstream ss(path);
    std::string seg;
    int lastSix = 0;
    while (std::getline(ss, seg, '/')) {
        if (seg.size() == 6 && std::all_of(seg.begin(), seg.end(), [](unsigned char c) { return std::isdigit(c); })) {
            lastSix = std::stoi(seg);
        }
    }
    return lastSix;
}

bool pathLooksLikeMc(const std::string& path) {
    return path.find("/sim/mc") != std::string::npos ||
           path.find("particle_gun") != std::string::npos ||
           path.find("/fluka/") != std::string::npos ||
           path.find("/genie/") != std::string::npos ||
           path.find("FaserMC-") != std::string::npos;
}

std::string basenameOf(const std::string& p) {
    const auto pos = p.find_last_of('/');
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

std::unique_ptr<TFile> openRootWithFallback(const std::string& rawPath) {
    const std::string xrd = ScannerIo::normalizeEosToXrootd(rawPath);
    std::unique_ptr<TFile> tf(TFile::Open(xrd.c_str(), "READ"));
    if (tf && !tf->IsZombie()) return tf;
    if (xrd != rawPath && std::filesystem::exists(rawPath)) {
        std::unique_ptr<TFile> tfP(TFile::Open(rawPath.c_str(), "READ"));
        if (tfP && !tfP->IsZombie()) return tfP;
    }
    const std::array<std::string, 2> pfxs = {{"root://eospublic.cern.ch/", "root://eoshome-x.cern.ch/"}};
    for (const auto& pfx : pfxs) {
        if (rawPath.rfind(pfx, 0) == 0) {
            const std::string posix = rawPath.substr(pfx.size());
            if (std::filesystem::exists(posix)) {
                std::unique_ptr<TFile> tfP(TFile::Open(posix.c_str(), "READ"));
                if (tfP && !tfP->IsZombie()) return tfP;
            }
        }
    }
    throw std::runtime_error("Cannot open ROOT file via XRootD or POSIX: " + rawPath);
}

// Strict fail-closed GRL loader matching GRLUtitls.cxx (truncation cast + error on ANY missing file)
GRLUtils::GRLTimes loadGrlJsonFiles(const std::vector<std::string>& paths) {
    if (paths.empty()) throw std::runtime_error("Fail-closed: 0 GRL JSON paths specified!");
    GRLUtils::GRLTimes out;
    for (const auto& p : paths) {
        if (p.empty()) throw std::runtime_error("Empty GRL JSON path!");
        std::string resolved;
        if (std::filesystem::exists(p)) {
            resolved = p;
        } else {
            const std::string base = basenameOf(p);
            for (const std::string& cand : {std::string("grl/") + base,
                                            std::string("/cvmfs/faser.cern.ch/repo/sw/runlist/v10/") + base,
                                            base}) {
                if (std::filesystem::exists(cand)) { resolved = cand; break; }
            }
        }
        if (resolved.empty()) {
            throw std::runtime_error("Fail-closed: requested GRL JSON not found: " + p);
        }
        std::ifstream ifs(resolved);
        if (!ifs.is_open()) {
            throw std::runtime_error("Fail-closed: cannot open GRL JSON: " + resolved);
        }
        const json j = json::parse(ifs);
        if (!j.is_object()) throw std::runtime_error("Invalid GRL JSON object: " + resolved);
        for (auto it = j.begin(); it != j.end(); ++it) {
            int rn = 0;
            try { rn = std::stoi(it.key()); } catch (...) { continue; }
            const auto& obj = it.value();
            if (!obj.is_object()) continue;
            if (obj.contains("stable_list") && obj.at("stable_list").is_array()) {
                for (const auto& seg : obj.at("stable_list")) {
                    if (!seg.is_object()) continue;
                    const long long t0 = static_cast<long long>(seg.value("start_utime", 0.0));
                    const long long t1 = static_cast<long long>(seg.value("stop_utime", 0.0));
                    if (t1 >= t0 && t0 > 0) out.stable.add(rn, t0, t1);
                }
            }
            if (obj.contains("excluded_list") && obj.at("excluded_list").is_array()) {
                for (const auto& seg : obj.at("excluded_list")) {
                    if (!seg.is_object()) continue;
                    const long long t0 = static_cast<long long>(seg.value("start_utime", 0.0));
                    const long long t1 = static_cast<long long>(seg.value("stop_utime", 0.0));
                    if (t1 >= t0 && t0 > 0) out.excluded.add(rn, t0, t1);
                }
            }
        }
    }
    return out;
}

std::unordered_map<int, std::vector<std::string>> loadAuxMapJson(const std::string& path) {
    std::unordered_map<int, std::vector<std::string>> out;
    if (path.empty()) return out;
    std::ifstream ifs(path);
    if (!ifs.is_open()) throw std::runtime_error("Cannot open --aux-map: " + path);
    const json j = json::parse(ifs);
    for (auto it = j.begin(); it != j.end(); ++it) {
        int rn = 0;
        try { rn = std::stoi(it.key()); } catch (...) { continue; }
        if (it.value().is_array()) {
            for (const auto& s : it.value()) {
                if (s.is_string() && !s.get<std::string>().empty()) out[rn].push_back(s.get<std::string>());
            }
        }
    }
    return out;
}

// ── Low-RSS Per-PHYS-File Stream-Filtered Aux Loader (< 50 MB Peak RSS!) ────
struct AuxFileSpan {
    std::string openPath;
    uint64_t minEv{0};
    uint64_t maxEv{std::numeric_limits<uint64_t>::max()};
    bool rangeValid{false};
};

struct RunAuxIndex {
    int run{-1};
    bool allMonotonic{false};
    std::vector<AuxFileSpan> files;
};

RunAuxIndex indexAuxFilesForRun(int run, const std::vector<std::string>& rawPatterns) {
    RunAuxIndex idx;
    idx.run = run;
    if (rawPatterns.empty()) return idx;

    std::vector<std::string> resolved;
    for (const auto& rawPath : rawPatterns) {
        const std::string openPath = ScannerIo::normalizeEosToXrootd(rawPath);
        if (openPath.find_first_of("*?[") != std::string::npos) {
            TChain tmp("tree");
            tmp.Add(openPath.c_str());
            TObjArray* flist = tmp.GetListOfFiles();
            const int nAdded = flist ? flist->GetEntries() : 0;
            if (nAdded <= 0) {
                throw std::runtime_error("Aux wildcard matched 0 files for run " + std::to_string(run) + ": " + rawPath);
            }
            for (int k = 0; k < nAdded; ++k) {
                if (auto* elem = flist->At(k)) {
                    const char* title = elem->GetTitle();
                    if (title && title[0] != '\0') resolved.emplace_back(ScannerIo::normalizeEosToXrootd(title));
                }
            }
        } else {
            resolved.push_back(openPath);
        }
    }
    std::sort(resolved.begin(), resolved.end());
    resolved.erase(std::unique(resolved.begin(), resolved.end()), resolved.end());

    // Probe first, mid, & last entry of each aux file's event branch to map [minEv, maxEv] spans
    bool allInternalSorted = !resolved.empty();
    for (const auto& fp : resolved) {
        AuxFileSpan sp;
        sp.openPath = fp;
        std::unique_ptr<TFile> tf(TFile::Open(fp.c_str(), "READ"));
        if (!tf || tf->IsZombie()) throw std::runtime_error("Cannot open aux file: " + fp);
        auto* tree = tf->Get<TTree>("tree");
        if (!tree) throw std::runtime_error("Missing 'tree' in aux file: " + fp);
        const Long64_t nEnt = tree->GetEntries();
        if (nEnt > 0) {
            tree->SetBranchStatus("*", 0);
            tree->SetBranchStatus("event", 1);
            FlexIntBranch brEv;
            brEv.bind(tree, "event");
            brEv.getEntry(0);
            const uint64_t e0 = brEv.asEventIdU64(0);
            brEv.getEntry(nEnt / 2);
            const uint64_t eMid = brEv.asEventIdU64(0);
            brEv.getEntry(nEnt - 1);
            const uint64_t e1 = brEv.asEventIdU64(0);
            tree->ResetBranchAddresses();
            if (e0 <= eMid && eMid <= e1) {
                sp.minEv = e0;
                sp.maxEv = e1;
                sp.rangeValid = true;
            } else {
                allInternalSorted = false;
            }
        }
        idx.files.push_back(std::move(sp));
    }
    // Sort by numeric minEv (handles unpadded part0..part9..part10..part204!) and verify disjointness
    std::sort(idx.files.begin(), idx.files.end(), [](const AuxFileSpan& a, const AuxFileSpan& b) {
        return (a.minEv != b.minEv) ? (a.minEv < b.minEv) : (a.openPath < b.openPath);
    });
    idx.allMonotonic = allInternalSorted;
    uint64_t prevMax = 0;
    bool havePrev = false;
    for (const auto& sp : idx.files) {
        if (!sp.rangeValid) continue;
        if (havePrev && sp.minEv < prevMax) idx.allMonotonic = false;
        prevMax = sp.maxEv;
        havePrev = true;
    }
    return idx;
}

AuxReducedCharge::AuxLookupTable loadFilteredAuxForNeededIds(
    const RunAuxIndex& rIdx,
    const std::vector<uint64_t>& neededIds) {
    AuxReducedCharge::AuxLookupTable table;
    if (rIdx.files.empty() || neededIds.empty()) return table;

    const uint64_t minNeed = neededIds.front();
    const uint64_t maxNeed = neededIds.back();
    table.rows.reserve(neededIds.size() + 64);

    for (const auto& sp : rIdx.files) {
        if (rIdx.allMonotonic && sp.rangeValid) {
            if (sp.maxEv < minNeed || sp.minEv > maxNeed) continue;
        }
        std::unique_ptr<TFile> tf(TFile::Open(sp.openPath.c_str(), "READ"));
        if (!tf || tf->IsZombie()) throw std::runtime_error("Cannot open aux file: " + sp.openPath);
        auto* tree = tf->Get<TTree>("tree");
        if (!tree) throw std::runtime_error("Missing 'tree' in aux file: " + sp.openPath);
        const Long64_t nEnt = tree->GetEntries();
        if (nEnt <= 0) continue;

        tree->SetBranchStatus("*", 0);
        std::vector<std::string> active = {"run", "event", "myVetoNu0_rawCharge35", "myVetoNu1_rawCharge35"};
        for (const auto& b : active) {
            if (!tree->GetBranch(b.c_str())) throw std::runtime_error("Missing branch '" + b + "' in aux: " + sp.openPath);
            tree->SetBranchStatus(b.c_str(), 1);
        }
        const bool hasBcid = (tree->GetBranch("rc_bcid") != nullptr);
        const bool hasFlags = (tree->GetBranch("rc_flags_vn0") != nullptr && tree->GetBranch("rc_flags_vn1") != nullptr);
        if (hasBcid) { tree->SetBranchStatus("rc_bcid", 1); active.emplace_back("rc_bcid"); table.anyHasBcid = true; }
        if (hasFlags) {
            tree->SetBranchStatus("rc_flags_vn0", 1); tree->SetBranchStatus("rc_flags_vn1", 1);
            active.emplace_back("rc_flags_vn0"); active.emplace_back("rc_flags_vn1");
            table.anyHasMetaFlags = true;
        }
        ScannerIo::configureTreeCache(tree, active, ScannerIo::kDefaultTreeCacheBytes);

        FlexIntBranch brR, brE, brBc, brF0, brF1;
        FlexFloatBranch brQ0, brQ1;
        brR.bind(tree, "run"); brE.bind(tree, "event");
        brQ0.bind(tree, "myVetoNu0_rawCharge35"); brQ1.bind(tree, "myVetoNu1_rawCharge35");
        if (hasBcid) brBc.bind(tree, "rc_bcid");
        if (hasFlags) { brF0.bind(tree, "rc_flags_vn0"); brF1.bind(tree, "rc_flags_vn1"); }

        for (Long64_t e = 0; e < nEnt; ++e) {
            if (!brE.getEntry(e)) continue;
            ++table.nTotalEntriesRead;
            const uint64_t ek = brE.asEventIdU64(0);
            if (!std::binary_search(neededIds.begin(), neededIds.end(), ek)) continue;
            brR.getEntry(e); brQ0.getEntry(e); brQ1.getEntry(e);
            AuxReducedCharge::AuxLookupRow row;
            row.run = static_cast<uint32_t>(brR.asI32(0));
            row.eventID = ek;
            row.q0 = brQ0.asFloat(kNaNF);
            row.q1 = brQ1.asFloat(kNaNF);
            if (hasBcid && brBc.getEntry(e)) {
                const int bc = brBc.asI32(-1);
                row.bcid = (bc >= 0 && bc < 3564) ? static_cast<uint16_t>(bc) : static_cast<uint16_t>(0xFFFFu);
            }
            if (hasFlags && brF0.getEntry(e) && brF1.getEntry(e)) {
                row.flags0 = static_cast<uint32_t>(brF0.asI32(0));
                row.flags1 = static_cast<uint32_t>(brF1.asI32(0));
                row.hasMetaFlags = true;
            }
            table.rows.push_back(row);
        }
        tree->ResetBranchAddresses();
    }

    // Exact fail-closed duplicate-key conflict handling matching AuxReducedChargeLoader.h:337-356
    std::sort(table.rows.begin(), table.rows.end());
    if (!table.rows.empty()) {
        std::size_t outIdx = 0;
        for (std::size_t i = 1; i < table.rows.size(); ++i) {
            if (table.rows[i].run == table.rows[outIdx].run &&
                table.rows[i].eventID == table.rows[outIdx].eventID) {
                ++table.nDuplicateKeys;
                table.rows[outIdx].duplicateConflict = true;
                table.rows[outIdx].q0 = kNaNF;
                table.rows[outIdx].q1 = kNaNF;
                table.rows[outIdx].flags0 |= ReducedChargePolicy::kDuplicateKey;
                table.rows[outIdx].flags1 |= ReducedChargePolicy::kDuplicateKey;
            } else {
                ++outIdx;
                if (outIdx != i) table.rows[outIdx] = table.rows[i];
            }
        }
        table.rows.resize(outIdx + 1);
    }
    return table;
}

// ── Polymorphic Vector Helper for unsigned long / unsigned int / int ─────────
class FlexVecUIntBranch {
public:
    void reset() { m_kind = 0; m_vu.reset(); m_vul.reset(); m_vi.reset(); }
    bool bind(TTree* t, const std::string& name) {
        reset();
        if (!t || !t->GetBranch(name.c_str())) return false;
        const std::string tn = ScannerIo::getBranchTypeNameFast(t, name, "vector<unsigned int>");
        if (tn.find("unsigned long") != std::string::npos || tn.find("ULong") != std::string::npos || tn.find("uint64") != std::string::npos) {
            m_kind = 2; return m_vul.bind(t, name);
        } else if (ScannerIo::isUnsignedTypeName(tn)) {
            m_kind = 1; return m_vu.bind(t, name);
        } else {
            m_kind = 3; return m_vi.bind(t, name);
        }
    }
    bool bound() const noexcept { return m_kind != 0; }
    void getEntry(Long64_t e) {
        if (m_kind == 1) m_vu.getEntry(e);
        else if (m_kind == 2) m_vul.getEntry(e);
        else if (m_kind == 3) m_vi.getEntry(e);
    }
    uint64_t at(size_t idx, uint64_t def = 0) const noexcept {
        if (m_kind == 1) { const auto* v = m_vu.data(); return (v && idx < v->size()) ? (*v)[idx] : def; }
        if (m_kind == 2) { const auto* v = m_vul.data(); return (v && idx < v->size()) ? static_cast<uint64_t>((*v)[idx]) : def; }
        if (m_kind == 3) { const auto* v = m_vi.data(); return (v && idx < v->size() && (*v)[idx] >= 0) ? static_cast<uint64_t>((*v)[idx]) : def; }
        return def;
    }
private:
    int m_kind{0};
    VecBranch<unsigned int> m_vu;
    VecBranch<unsigned long> m_vul;
    VecBranch<int> m_vi;
};

// ── Unified Branch-Pruned PHYS Reader (~45 active branches, ZERO SpacePoint_*) ─
struct S228PhysReader {
    enum class VetoSchema { Veto20_21, VetoSt, Veto0_1_2, VetoNuOnly };

    VetoSchema vetoSchema{VetoSchema::Veto20_21};
    bool hasDownVeto{true}, hasNativeV11{false}, hasHitSet{false};
    bool hasTruthSt{false}, hasTrackTruth{false}, hasEventTruth{false};
    bool hasBcidTrig{false}, chargeIsDouble{false};

    std::unique_ptr<TFile> file;
    TTree* tree{nullptr};
    Long64_t nEntries{0};

    FlexIntBranch brRun, brEventId, brEventTime, brBcid, brDistColl, brInputBits, brLongTracks;
    std::array<FlexIntBranch, 4> brNCl;
    FlexIntBranch brTruthBcScalar, brTruthPdgScalar;
    FlexFloatBranch brPTruthLep;

    VecBranch<double> brPz0, brP0, brPx0, brPy0, brPz1, brP1, brZ0, brZ1, brNdof, brChi2, brRMax;
    VecBranch<double> brXAtVn, brYAtVn, brXAtV1, brYAtV1, brXAtV2, brYAtV2, brXAtTrig, brYAtTrig;
    VecBranch<double> brXAtPs1, brYAtPs1, brXAtPs2, brYAtPs2, brXAtMax, brYAtMax, brTxV2, brTxPs;
    FlexVecUIntBranch brNLayers, brHitSet;
    std::array<FlexVecUIntBranch, 4> brInSt;
    VecBranch<int> brChargeI;
    VecBranch<double> brChargeD;

    std::array<FlexIntBranch, 12> brSt;
    std::array<FlexFloatBranch, 12> brQRaw, brQFit, brLoc, brBcidT, brTrigT, brWidth;
    std::array<FlexFloatBranch, 4> brCaloQRaw;

    VecBranch<int> brTruthPdg, brTrkTPdg, brTrkTBc, brPartBc, brPartMatched;
    VecBranch<double> brTruthPx, brTruthPy, brTruthPz, brTruthProdX, brTruthProdY, brTruthProdZ;
    VecBranch<double> brTrkHitRatio, brTrkTPz;
    std::array<VecBranch<double>, 4> brTruthStX, brTruthStY, brTruthStZ, brTrkStX, brTrkStY;

    S228PhysReader() = default;
    ~S228PhysReader() { close(); }
    S228PhysReader(const S228PhysReader&) = delete;
    S228PhysReader& operator=(const S228PhysReader&) = delete;
    S228PhysReader(S228PhysReader&&) = delete;
    S228PhysReader& operator=(S228PhysReader&&) = delete;

    void resetAllBranches() {
        brRun.reset(); brEventId.reset(); brEventTime.reset(); brBcid.reset();
        brDistColl.reset(); brInputBits.reset(); brLongTracks.reset();
        for (auto& b : brNCl) b.reset();
        brTruthBcScalar.reset(); brTruthPdgScalar.reset(); brPTruthLep.reset();
        brPz0.reset(); brP0.reset(); brPx0.reset(); brPy0.reset();
        brPz1.reset(); brP1.reset(); brZ0.reset(); brZ1.reset();
        brNdof.reset(); brChi2.reset(); brRMax.reset();
        brXAtVn.reset(); brYAtVn.reset(); brXAtV1.reset(); brYAtV1.reset();
        brXAtV2.reset(); brYAtV2.reset(); brXAtTrig.reset(); brYAtTrig.reset();
        brXAtPs1.reset(); brYAtPs1.reset(); brXAtPs2.reset(); brYAtPs2.reset();
        brXAtMax.reset(); brYAtMax.reset(); brTxV2.reset(); brTxPs.reset();
        brNLayers.reset(); brHitSet.reset();
        for (auto& b : brInSt) b.reset();
        brChargeI.reset(); brChargeD.reset();
        for (int i = 0; i < 12; ++i) {
            brSt[i].reset(); brQRaw[i].reset(); brQFit[i].reset();
            brLoc[i].reset(); brBcidT[i].reset(); brTrigT[i].reset(); brWidth[i].reset();
        }
        for (auto& b : brCaloQRaw) b.reset();
        brTruthPdg.reset(); brTrkTPdg.reset(); brTrkTBc.reset(); brPartBc.reset(); brPartMatched.reset();
        brTruthPx.reset(); brTruthPy.reset(); brTruthPz.reset();
        brTruthProdX.reset(); brTruthProdY.reset(); brTruthProdZ.reset();
        brTrkHitRatio.reset(); brTrkTPz.reset();
        for (int s = 0; s < 4; ++s) {
            brTruthStX[s].reset(); brTruthStY[s].reset(); brTruthStZ[s].reset();
            brTrkStX[s].reset(); brTrkStY[s].reset();
        }
    }

    void close() {
        resetAllBranches();
        if (tree) { tree->ResetBranchAddresses(); tree = nullptr; }
        file.reset();
        nEntries = 0;
    }

    bool open(const std::string& path, bool mcMode) {
        close();
        file = openRootWithFallback(path);
        tree = file->Get<TTree>("nt");
        if (!tree) { close(); return false; }
        nEntries = tree->GetEntries();
        if (nEntries <= 0) { close(); return false; }

        const auto probe = ScannerIo::probeSchemaFast(tree, {"Track_charge"});

        // P0-1: In !mcMode, verify run <= 17230 and sample <= 64 entries for populated truth_pdg/truth_pz
        if (!mcMode) {
            const int firstRun = ScannerIo::readFirstPositiveRunFast(tree, 2048);
            if (firstRun > kMaxUnblindedRun2224) {
                std::cerr << "[FATAL] Run " << firstRun << " (> 17230) in data2224_unblind: " << path << "\n";
                std::exit(2);
            }
            if (probe.has("truth_pdg") || probe.has("truth_pz")) {
                tree->SetBranchStatus("*", 0);
                VecBranch<int> chkPdg;
                VecBranch<double> chkPz;
                if (probe.has("truth_pdg")) { tree->SetBranchStatus("truth_pdg", 1); chkPdg.bind(tree, "truth_pdg"); }
                if (probe.has("truth_pz"))  { tree->SetBranchStatus("truth_pz", 1);  chkPz.bind(tree, "truth_pz"); }
                const Long64_t nSamp = std::min<Long64_t>(nEntries, 64);
                for (Long64_t s = 0; s < nSamp; ++s) {
                    const auto* vp = chkPdg.bound() ? chkPdg.getEntry(s) : nullptr;
                    const auto* vz = chkPz.bound() ? chkPz.getEntry(s) : nullptr;
                    if (isPopulatedMcTruth(vp, vz)) {
                        std::cerr << "[FATAL] Populated MC truth_pdg/truth_pz in data2224_unblind: " << path << "\n";
                        std::exit(2);
                    }
                }
                tree->ResetBranchAddresses();
            }
        }

        if (probe.has("VetoSt20_raw_charge") || probe.has("VetoSt20_charge") || probe.has("VetoSt10_raw_charge")) {
            vetoSchema = VetoSchema::VetoSt; hasDownVeto = true;
        } else if (probe.has("Veto20_raw_charge") || probe.has("Veto20_charge")) {
            vetoSchema = VetoSchema::Veto20_21; hasDownVeto = true;
        } else if (probe.has("Veto1_raw_charge") || probe.has("Veto1_charge")) {
            vetoSchema = VetoSchema::Veto0_1_2; hasDownVeto = true;
        } else {
            vetoSchema = VetoSchema::VetoNuOnly; hasDownVeto = false;
        }
        hasNativeV11 = (vetoSchema == VetoSchema::Veto20_21 && (probe.has("Veto11_raw_charge") || probe.has("Veto11_charge"))) ||
                       (vetoSchema == VetoSchema::VetoSt && (probe.has("VetoSt11_raw_charge") || probe.has("VetoSt11_charge")));
        hasBcidTrig = probe.has("VetoNu0_bcidtime") && probe.has("VetoNu0_triggertime");
        hasHitSet = probe.has("Track_hitSet");
        hasEventTruth = mcMode && probe.has("truth_pdg") && probe.has("truth_pz");
        hasTruthSt = mcMode && probe.has("truth_st1_x") && probe.has("truth_st2_x") && probe.has("truth_st3_x");
        hasTrackTruth = mcMode && probe.has("t_truthHitRatio");
        const std::string ct = probe.typeOf("Track_charge", "vector<int>");
        chargeIsDouble = (ct.find("double") != std::string::npos || ct.find("Double") != std::string::npos);

        tree->SetBranchStatus("*", 0);
        std::vector<std::string> cached;
        cached.reserve(120);
        auto en = [&](const std::string& b) -> bool {
            if (b.empty() || !tree->GetBranch(b.c_str())) return false;
            tree->SetBranchStatus(b.c_str(), 1);
            cached.push_back(b);
            return true;
        };
        auto bI = [&](FlexIntBranch& br, const std::string& b) { if (en(b)) br.bind(tree, b); };
        auto bF = [&](FlexFloatBranch& br, const std::string& b) { if (en(b)) br.bind(tree, b); };
        auto bVD = [&](VecBranch<double>& br, const std::string& b) { if (en(b)) br.bind(tree, b); };
        auto bVI = [&](VecBranch<int>& br, const std::string& b) { if (en(b)) br.bind(tree, b); };
        auto bVU = [&](FlexVecUIntBranch& br, const std::string& b) { if (en(b)) br.bind(tree, b); };

        bI(brRun, "run");
        bI(brEventId, "eventID");
        if (!mcMode) {
            bI(brEventTime, "eventTime");
            bI(brBcid, "BCID");
            bI(brDistColl, "distanceToCollidingBCID");
            bI(brInputBits, "inputBits");
        }
        bI(brLongTracks, "longTracks");
        for (int s = 0; s < 4; ++s) bI(brNCl[s], "nClusters" + std::to_string(s));

        bVD(brPz0, "Track_pz0"); bVD(brP0, "Track_p0"); bVD(brPx0, "Track_px0"); bVD(brPy0, "Track_py0");
        bVD(brNdof, "Track_nDoF"); bVD(brChi2, "Track_Chi2"); bVD(brRMax, "Track_r_atMaxRadius");
        bVU(brNLayers, "Track_nLayers");
        if (chargeIsDouble) bVD(brChargeD, "Track_charge"); else bVI(brChargeI, "Track_charge");
        bVD(brXAtVn, "Track_X_atVetoNu"); bVD(brYAtVn, "Track_Y_atVetoNu");
        bVD(brXAtV2, "Track_X_atVetoStation2"); bVD(brYAtV2, "Track_Y_atVetoStation2");
        bVD(brXAtTrig, "Track_X_atTrig"); bVD(brYAtTrig, "Track_Y_atTrig");
        bVD(brXAtMax, "Track_x_atMaxRadius"); bVD(brYAtMax, "Track_y_atMaxRadius");
        bVU(brInSt[0], "Track_InStation0");
        if (!mcMode) {
            bVD(brXAtV1, "Track_X_atVetoStation1"); bVD(brYAtV1, "Track_Y_atVetoStation1");
            bVD(brXAtPs1, "Track_X_atPreshower1"); bVD(brYAtPs1, "Track_Y_atPreshower1");
            bVD(brXAtPs2, "Track_X_atPreshower2"); bVD(brYAtPs2, "Track_Y_atPreshower2");
        } else {
            bVD(brPz1, "Track_pz1"); bVD(brP1, "Track_p1"); bVD(brZ0, "Track_z0"); bVD(brZ1, "Track_z1");
            bVD(brTxV2, "Track_ThetaX_atVetoStation2"); bVD(brTxPs, "Track_ThetaX_atPreshower1");
            if (hasHitSet) bVU(brHitSet, "Track_hitSet");
            for (int s = 1; s < 4; ++s) bVU(brInSt[s], "Track_InStation" + std::to_string(s));
        }

        std::array<std::string, 12> pfx = {{
            "VetoNu0", "VetoNu1", "", "", "", "",
            "Timing0", "Timing1", "Timing2", "Timing3", "Preshower0", "Preshower1"
        }};
        if (vetoSchema == VetoSchema::Veto20_21) {
            pfx[2] = "Veto10"; pfx[3] = hasNativeV11 ? "Veto11" : ""; pfx[4] = "Veto20"; pfx[5] = "Veto21";
        } else if (vetoSchema == VetoSchema::VetoSt) {
            pfx[2] = "VetoSt10"; pfx[3] = hasNativeV11 ? "VetoSt11" : ""; pfx[4] = "VetoSt20"; pfx[5] = "VetoSt21";
        } else if (vetoSchema == VetoSchema::Veto0_1_2) {
            pfx[2] = "Veto0"; pfx[3] = ""; pfx[4] = "Veto1"; pfx[5] = "Veto2";
        }
        const std::string tSuf = (!probe.has("VetoNu0_localtime") && probe.has("VetoNu0_time")) ? "_time" : "_localtime";
        for (int i = 0; i < 12; ++i) {
            if (pfx[i].empty()) continue;
            bF(brQRaw[i], pfx[i] + "_raw_charge");
            bF(brQFit[i], pfx[i] + "_charge");
            if (!mcMode) {
                bI(brSt[i], pfx[i] + "_status");
                bF(brLoc[i], pfx[i] + tSuf);
                bF(brWidth[i], pfx[i] + "_width");
                if (hasBcidTrig) {
                    bF(brBcidT[i], pfx[i] + "_bcidtime");
                    bF(brTrigT[i], pfx[i] + "_triggertime");
                }
            }
        }
        const std::string caloPfx = probe.has("CaloLo0_raw_charge") ? "CaloLo"
                                  : (probe.has("CaloHi0_raw_charge") ? "CaloHi" : "Calo");
        for (int c = 0; c < 4; ++c) bF(brCaloQRaw[c], caloPfx + std::to_string(c) + "_raw_charge");

        if (mcMode) {
            if (hasEventTruth) {
                bVI(brTruthPdg, "truth_pdg");
                bVD(brTruthPx, "truth_px"); bVD(brTruthPy, "truth_py"); bVD(brTruthPz, "truth_pz");
                bVD(brTruthProdX, "truth_prod_x"); bVD(brTruthProdY, "truth_prod_y"); bVD(brTruthProdZ, "truth_prod_z");
            }
            if (hasTruthSt) {
                for (int s = 0; s < 4; ++s) {
                    const std::string sp = "truth_st" + std::to_string(s);
                    bVD(brTruthStX[s], sp + "_x"); bVD(brTruthStY[s], sp + "_y"); bVD(brTruthStZ[s], sp + "_z");
                }
            }
            if (hasTrackTruth) {
                bVD(brTrkHitRatio, "t_truthHitRatio");
                bVI(brTrkTPdg, "t_pdg"); bVI(brTrkTBc, "t_barcode"); bVD(brTrkTPz, "t_pz");
                for (int s = 0; s < 4; ++s) {
                    const std::string sp = "t_st" + std::to_string(s);
                    bVD(brTrkStX[s], sp + "_x"); bVD(brTrkStY[s], sp + "_y");
                }
            }
            bVI(brPartBc, "truthParticleBarcode");
            bVI(brPartMatched, "truthParticleMatchedTracks");
            bI(brTruthBcScalar, "truthBarcode");
            bI(brTruthPdgScalar, "truthPdg");
            bF(brPTruthLep, "pTruthLepton");
        }

        ScannerIo::configureTreeCache(tree, cached, ScannerIo::kDefaultTreeCacheBytes);
        return true;
    }

    int8_t chargeAtLoaded(int idx) const noexcept {
        if (idx < 0) return 0;
        if (chargeIsDouble) {
            const auto* v = brChargeD.data();
            if (!v || static_cast<size_t>(idx) >= v->size()) return 0;
            const double q = (*v)[idx];
            return (q > 0.0) ? 1 : ((q < 0.0) ? -1 : 0);
        }
        const auto* v = brChargeI.data();
        if (!v || static_cast<size_t>(idx) >= v->size()) return 0;
        const int q = (*v)[idx];
        return (q > 0) ? 1 : ((q < 0) ? -1 : 0);
    }
};

// ── Output Row Structs ───────────────────────────────────────────────────────
struct BenPrdLedgerRow {
    UInt_t run{0};
    ULong64_t event_id{0};
    UChar_t period_id{0};
    Bool_t in_ben{false};
    UInt_t sel_mask{0};
    Float_t pz0{kNaNF}, theta{kNaNF}, r_vn{kNaNF}, r_max{kNaNF}, r_ift{kNaNF};
    Char_t charge{0};
    Float_t q0_raw{kNaNF}, q1_raw{kNaNF}, q0_red{kNaNF}, q1_red{kNaNF};
};

struct IneffCandRow {
    UInt_t run{0};
    ULong64_t event_id{0};
    UChar_t period_id{0};
    Float_t x_vn{kNaNF}, y_vn{kNaNF}, d_in_vn{kNaNF}, r_max{kNaNF}, r_ift{kNaNF};
    Float_t theta{kNaNF}, pz0{kNaNF};
    Char_t charge{0};
    Float_t q0_raw{kNaNF}, q1_raw{kNaNF}, q0_red{kNaNF}, q1_red{kNaNF};
    Float_t dt0{kNaNF}, dt1{kNaNF};
    Float_t v10_q{kNaNF}, v11_q{kNaNF}, v20_q{kNaNF}, v21_q{kNaNF}, v20_raw{kNaNF}, v21_raw{kNaNF};
    Float_t tim_q{kNaNF}, ps0_q{kNaNF}, ps1_q{kNaNF}, calo_q{kNaNF};
    UChar_t n_layers{0};
    Float_t ndof{kNaNF}, chi2_ndf{kNaNF};
    Short_t dist_coll{0};
    UInt_t flags{0};
    UChar_t is_in_st0{255};
    Short_t n_cl0{-1};
};

struct McFakeRow {
    UShort_t sample_id{0};
    UInt_t run{0};
    ULong64_t entry{0};
    UChar_t trk_idx{0};
    Bool_t is_lead{false};
    Float_t weight{1.0f}, prescale{1.0f};
    Bool_t has_truth_st{false}, has_hitset{false}, has_down_veto{false};
    Float_t truth_hit_ratio{kNaNF};
    Int_t truth_bc{-1}, truth_part_bc{-1};
    UShort_t truth_matched_trks{0};
    Int_t truth_pdg{0};
    Float_t truth_pz{kNaNF};
    Char_t truth_q{0};
    Float_t pz0{kNaNF}, pz1{kNaNF}, p0{kNaNF}, p1{kNaNF};
    Float_t r_max{kNaNF}, r_ift{kNaNF}, r_vn{kNaNF}, theta{kNaNF}, phi{kNaNF};
    Float_t tx_v2{kNaNF}, tx_ps{kNaNF};
    Char_t charge{0};
    UChar_t n_layers{0}, ndof{0};
    Float_t chi2_ndf{kNaNF};
    UInt_t hit_set{0};
    UChar_t in_st0{0}, in_st1{0}, in_st2{0}, in_st3{0};
    UShort_t n_cl0{0}, n_cl1{0}, n_cl2{0}, n_cl3{0};
    Float_t z0{kNaNF}, z1{kNaNF};
    Float_t x_st0{kNaNF}, x_st1{kNaNF}, x_st2{kNaNF}, x_st3{kNaNF};
    Float_t y_st0{kNaNF}, y_st1{kNaNF}, y_st2{kNaNF}, y_st3{kNaNF};
    Float_t q0_raw{kNaNF}, q1_raw{kNaNF}, v10_q{kNaNF}, v11_q{kNaNF};
    Float_t v20_q{kNaNF}, v21_q{kNaNF}, tim_q{kNaNF}, ps0_q{kNaNF}, ps1_q{kNaNF}, calo_q{kNaNF};
    UShort_t long_tracks{0};
};

inline int findBin(double v, const double* edges, int nBins) noexcept {
    if (!std::isfinite(v) || v < edges[0]) return -1;
    for (int i = 0; i < nBins; ++i) {
        if (v < edges[i + 1]) return i;
    }
    return -1;
}

void writeJsonFileStrict(const std::string& path, const json& j) {
    if (path.empty()) return;
    std::ofstream ofs(path);
    if (!ofs.is_open()) throw std::runtime_error("Cannot write summary JSON: " + path);
    ofs << j.dump(2) << "\n";
    if (!ofs.good()) throw std::runtime_error("Failed writing summary JSON: " + path);
}

// ── CLI Arguments ────────────────────────────────────────────────────────────
struct CliArgs {
    std::string mode;
    std::string inputList;
    std::string benList;
    std::string auxMap;
    std::string timingCalibDir;
    std::vector<std::string> grlJsons;
    std::string sampleGroup{"mc_default"};
    uint16_t sampleId{0};
    uint32_t shardIndex{0};
    double weight{1.0};
    std::string outputRoot;
    std::string summaryJson;
    Long64_t maxEvents{-1};
    bool selfTest{false};
};

CliArgs parseArgs(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + f);
            return argv[++i];
        };
        if (k == "--self-test") a.selfTest = true;
        else if (k == "--mode") a.mode = need("--mode");
        else if (k == "--input-list") a.inputList = need("--input-list");
        else if (k == "--ben-list") a.benList = need("--ben-list");
        else if (k == "--aux-map") a.auxMap = need("--aux-map");
        else if (k == "--timing-calib") a.timingCalibDir = need("--timing-calib");
        else if (k == "--grl-json") a.grlJsons.push_back(need("--grl-json"));
        else if (k == "--sample-group") a.sampleGroup = need("--sample-group");
        else if (k == "--sample-id") a.sampleId = static_cast<uint16_t>(std::stoul(need("--sample-id")));
        else if (k == "--shard-index") a.shardIndex = static_cast<uint32_t>(std::stoul(need("--shard-index")));
        else if (k == "--weight") a.weight = std::stod(need("--weight"));
        else if (k == "--output" || k == "-o") a.outputRoot = need("--output");
        else if (k == "--summary-json") a.summaryJson = need("--summary-json");
        else if (k == "--max-events") a.maxEvents = std::stoll(need("--max-events"));
        else throw std::runtime_error("Unknown argument: " + k);
    }
    return a;
}

// ── Mandatory Self-Test Suite (--self-test) ──────────────────────────────────
int runSelfTest() {
    int nPass = 0, nFail = 0;
    auto chk = [&](const char* name, bool ok) {
        if (ok) { ++nPass; } else { ++nFail; std::cerr << "[FAIL] " << name << "\n"; }
    };

    // 1. Run > 17230 & MC truth blinding guards
    chk("run_17230_allowed", isAllowedData2224Run(17230, false));
    chk("run_17231_blocked", !isAllowedData2224Run(17231, false));
    chk("run_19500_blocked", !isAllowedData2224Run(19500, false));
    chk("run_0_blocked", !isAllowedData2224Run(0, false));
    chk("mc_in_data_blocked", !isAllowedData2224Run(8651, true));
    chk("path_parse_17231_blocked", !isAllowedData2224Run(parseRunFromPath("Faser-Physics-017231-00000-PHYS.root"), false));
    chk("path_mc_detected", pathLooksLikeMc("/eos/experiment/faser/sim/mc24/particle_gun/100049/bck/s0015/a.root"));
    {
        const std::vector<int> emptyPdg, mcPdg = {13};
        const std::vector<double> emptyPz, mcPz = {1e5};
        chk("empty_truth_data_allowed", !isPopulatedMcTruth(&emptyPdg, &emptyPz));
        chk("populated_truth_mc_blocked", isPopulatedMcTruth(&mcPdg, &emptyPz) && isPopulatedMcTruth(&emptyPdg, &mcPz));
    }

    // 2. |dist_coll| >= 3564 drop (incl. INT_MIN without UB)
    chk("dist_coll_0_ok", isValidDistColl(0));
    chk("dist_coll_3563_ok", isValidDistColl(3563));
    chk("dist_coll_3564_drop", !isValidDistColl(3564));
    chk("dist_coll_m3564_drop", !isValidDistColl(-3564));
    chk("dist_coll_intmin_drop", !isValidDistColl(INT_MIN));

    // 3. NaN fail-closed ReducedChargePolicy::evaluateLayer + 9.6 / 30 / 40 boundaries
    {
        ReducedChargePolicy::LayerInput in;
        in.useReducedCharge = true; in.isAuxSource = true; in.auxFound = true;
        in.timingOK = true; in.longTracks = 1; in.vnStatus = 0;
        in.qRaw = kNaNF; in.qRedIn = 5.0f;
        const auto ev = ReducedChargePolicy::evaluateLayer(in);
        chk("rc_nan_raw_fail_closed", !ev.valid && !ev.zoneA);
    }
    {
        ReducedChargePolicy::LayerInput in;
        in.useReducedCharge = true; in.isAuxSource = true; in.auxFound = true;
        in.timingOK = true; in.longTracks = 1; in.vnStatus = 0;
        in.qRaw = 45.0f; in.qRedIn = kNaNF;
        const auto ev = ReducedChargePolicy::evaluateLayer(in);
        chk("rc_nan_red_highraw_fail_closed", !ev.valid && !ev.zoneA);
    }
    {
        ReducedChargePolicy::LayerInput in;
        in.useReducedCharge = true; in.isAuxSource = true; in.auxFound = true;
        in.timingOK = true; in.longTracks = 1; in.vnStatus = 0;
        in.qRaw = 50.0f; in.qRedIn = 29.99f;
        const auto evA = ReducedChargePolicy::evaluateLayer(in);
        in.qRedIn = 30.0f;
        const auto evB = ReducedChargePolicy::evaluateLayer(in);
        chk("rc_qred_boundary_30", evA.valid && evA.zoneA && evB.valid && !evB.zoneA);
        in.qRedIn = 9.59f;
        const auto ev9a = ReducedChargePolicy::evaluateLayer(in);
        in.qRedIn = 9.60f;
        const auto ev9b = ReducedChargePolicy::evaluateLayer(in);
        chk("rc_qred_boundary_9p6",
            passReducedCharge9p6(true, ev9a, ev9a, 50.0f, 50.0f) &&
            !passReducedCharge9p6(true, ev9b, ev9a, 50.0f, 50.0f));
    }
    {
        ReducedChargePolicy::LayerInput in;
        in.useReducedCharge = false; in.qRaw = 39.99f;
        const auto evA = ReducedChargePolicy::evaluateLayer(in);
        in.qRaw = 40.0f;
        const auto evB = ReducedChargePolicy::evaluateLayer(in);
        chk("rc_qraw_boundary_40", evA.zoneA && !evB.zoneA);
    }

    // 4. Ben vs PRD cut boundaries & TOF-corrected rawDelayMax
    chk("ben_absY_eq20_fails", !hitsTimingBen(20.0, 50.0f, 50.0f) && !hitsTimingBen(-20.0, 50.0f, 50.0f));
    chk("prd_absY_eq20_passes", hitsTimingPrd(20.0, 50.0f, 50.0f) && hitsTimingPrd(-20.0, 50.0f, 50.0f));
    {
        const double d = computeConservativeRawDelayMaxLocal(true, 10.0, true, 10.2, true, 15.05, true, 15.05, false, kNaN, false, kNaN);
        chk("raw_delay_tof_offset", std::isfinite(d) && std::abs(d - 0.2) < 1e-6);
    }

    // 5. Orthogonal TimingBlinding::isBlindedSRZoneB safeguard
    {
        TimingBlinding::EventKinematicsAndVeto ev;
        ev.isMC = false; ev.distanceToCollidingBCID = 0; ev.longTracks = 1;
        ev.veto20Charge = 80.0f; ev.veto21Charge = 80.0f;
        ev.timingChargeTop = 50.0f; ev.timingChargeBottom = 50.0f; ev.leadYatTrig = 0.0;
        ev.preshower0Charge = 10.0f; ev.preshower1Charge = 10.0f;
        ev.leadPz0GeV = 250.0; ev.leadNLayers = 9; ev.leadNDoF = 13.0; ev.leadChi2NDF = 1.5;
        ev.leadRMax = 50.0; ev.leadRIFT = 50.0; ev.leadRVetoNu = 60.0; ev.leadThetaMrad = 5.0;
        ev.vetoNu0RawCharge = 100.0f; ev.vetoNu1RawCharge = 100.0f;
        ev.vetoNu0ReducedCharge = 80.0f; ev.vetoNu1ReducedCharge = 80.0f;
        chk("sr_zoneb_delayed_blinded",
            TimingBlinding::isBlindedSRZoneB(ev, true, true, true, 5.0, true, 5.0));
        chk("sr_zoneb_prompt_unblinded",
            !TimingBlinding::isBlindedSRZoneB(ev, true, true, true, 0.2, true, 0.1));
    }

    std::cout << "[s228-self-test] " << nPass << "/" << (nPass + nFail) << " passed.\n";
    return (nFail == 0) ? 0 : 2;
}

// ── Mode 1: data2224_unblind ─────────────────────────────────────────────────
int runData2224Unblind(const CliArgs& args) {
    const auto t0 = std::chrono::steady_clock::now();
    if (args.inputList.empty() || args.outputRoot.empty()) {
        throw std::runtime_error("data2224_unblind requires --input-list and --output");
    }

    std::unordered_set<std::string> benBasenames;
    if (!args.benList.empty()) {
        if (!std::filesystem::exists(args.benList)) {
            throw std::runtime_error("Missing --ben-list file: " + args.benList);
        }
        std::ifstream ifs(args.benList);
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
            if (!line.empty() && line[0] != '#') benBasenames.insert(basenameOf(line));
        }
    }

    struct InputItem { std::string path; int runHint; bool inBen; };
    std::vector<InputItem> items;
    {
        std::ifstream ifs(args.inputList);
        if (!ifs.is_open()) throw std::runtime_error("Cannot open --input-list: " + args.inputList);
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::string fpath = line;
            bool inBen = false;
            const auto tab = line.find('\t');
            if (tab != std::string::npos) {
                fpath = line.substr(0, tab);
                inBen = (std::stoi(line.substr(tab + 1)) != 0);
            } else {
                inBen = (benBasenames.count(basenameOf(fpath)) > 0);
            }
            if (pathLooksLikeMc(fpath)) {
                std::cerr << "[FATAL] MC path passed to data2224_unblind: " << fpath << "\n";
                std::exit(2);
            }
            const int rHint = parseRunFromPath(fpath);
            if (rHint > kMaxUnblindedRun2224) {
                std::cerr << "[FATAL] Refusing run " << rHint << " (> 17230) in data2224_unblind: " << fpath << "\n";
                std::exit(2);
            }
            items.push_back({fpath, rHint, inBen});
        }
    }
    std::sort(items.begin(), items.end(), [](const InputItem& a, const InputItem& b) {
        return (a.runHint != b.runHint) ? (a.runHint < b.runHint) : (a.path < b.path);
    });

    std::vector<std::string> grlPaths = args.grlJsons;
    if (grlPaths.empty()) {
        grlPaths = {
            "/cvmfs/faser.cern.ch/repo/sw/runlist/v10/faser_goodrunlist_2022_physics.json",
            "/cvmfs/faser.cern.ch/repo/sw/runlist/v10/faser_goodrunlist_2023_physics.json",
            "/cvmfs/faser.cern.ch/repo/sw/runlist/v10/faser_goodrunlist_2024_physics.json",
        };
    }
    const GRLUtils::GRLTimes grl = loadGrlJsonFiles(grlPaths);
    const auto auxMap = loadAuxMapJson(args.auxMap);

    TimingCalibrator calib;
    bool hasCalib = false;
    if (!args.timingCalibDir.empty()) {
        if (!std::filesystem::exists(args.timingCalibDir)) {
            throw std::runtime_error("Explicit --timing-calib dir not found: " + args.timingCalibDir);
        }
        calib.loadFromDirectory(args.timingCalibDir);
        hasCalib = calib.hasOffsets();
    }

    const int zstd9 = ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kZSTD, 9);
    std::unique_ptr<TFile> outFile(TFile::Open(args.outputRoot.c_str(), "RECREATE", "", zstd9));
    if (!outFile || outFile->IsZombie()) throw std::runtime_error("Cannot create output: " + args.outputRoot);

    // 1. h_cutflow_prd
    constexpr int kNCutBins = 23;
    const std::array<const char*, kNCutBins> kCutLabels = {{
        "all", "GRL", "notExcl", "dist_coll_0", "trig", "notDeadVN", "lt_gt_0", "caloNuClean",
        "V20_21_fit_gt40", "Tim_fit", "PS_gt2p5", "pz_gt100", "trackQual", "AuxOK",
        "q_red_lt30_fb40", "q_red_lt9p6", "q_raw_lt30", "q_raw_lt40", "PRD_excl8248",
        "Ben_scint_raw", "Ben_raw40_all", "Ben_raw40_inBen3827", "Ben_raw40_excl8248"
    }};
    const std::array<const char*, 5> kPerLabels = {{
        "2022_pre8651", "2022_ben", "2023", "2024_noCaloNu", "2024_CaloNu"
    }};
    auto* hCutflowPrd = new TH2D("h_cutflow_prd", "PRD & Ben sequential cutflow;cut;period",
                                 kNCutBins, 0.5, kNCutBins + 0.5, 5, -0.5, 4.5);
    for (int i = 0; i < kNCutBins; ++i) hCutflowPrd->GetXaxis()->SetBinLabel(i + 1, kCutLabels[i]);
    for (int p = 0; p < 5; ++p) hCutflowPrd->GetYaxis()->SetBinLabel(p + 1, kPerLabels[p]);

    // 2. h_ben_cr1, h_ben_cr2, h_ben_altcr1
    const std::array<const char*, 3> kEra3 = {{"2223", "24nocn", "24cn"}};
    const std::array<const char*, 2> kQ2 = {{"pos", "neg"}};
    const std::array<const char*, 5> kVarSel = {{
        "ben_raw40", "raw30", "red30", "ben_raw40_fitscint", "ben_raw40_cleaned"
    }};
    const std::array<const char*, 2> kSub2 = {{"in_ben_3827", "full_4261"}};

    TDirectory* dCr1 = outFile->mkdir("ben_cr1");
    TDirectory* dCr2 = outFile->mkdir("ben_cr2");
    TDirectory* dAlt = outFile->mkdir("ben_altcr1");
    TH2D* hBenCr1[3][2][5][2]{};
    TH1D* hBenCr2[3][2][5][2]{};
    TH2D* hBenAltCr1[3][2][2][2]{};
    for (int e = 0; e < 3; ++e) {
        for (int q = 0; q < 2; ++q) {
            for (int v = 0; v < 5; ++v) {
                for (int s = 0; s < 2; ++s) {
                    const std::string tag = std::string(kEra3[e]) + "_" + kQ2[q] + "_" + kVarSel[v] + "_" + kSub2[s];
                    dCr1->cd();
                    hBenCr1[e][q][v][s] = new TH2D(("h_ben_cr1_" + tag).c_str(), "CR1;p_{z} [GeV];#theta [rad]",
                                                   400, 0.0, 4000.0, 100, 0.0, 0.1);
                    dCr2->cd();
                    hBenCr2[e][q][v][s] = new TH1D(("h_ben_cr2_" + tag).c_str(), "CR2;p_{z} [GeV]", 11, 0.0, 110.0);
                }
            }
            for (int m = 0; m < 2; ++m) {
                for (int s = 0; s < 2; ++s) {
                    const std::string tag = std::string(kEra3[e]) + "_" + kQ2[q] + "_" +
                                            (m == 0 ? "ben_raw" : "fit_cleaned") + "_" + kSub2[s];
                    dAlt->cd();
                    hBenAltCr1[e][q][m][s] = new TH2D(("h_ben_altcr1_" + tag).c_str(), "AltCR1 (no VetoNu);p_{z} [GeV];#theta [rad]",
                                                      400, 0.0, 4000.0, 100, 0.0, 0.1);
                }
            }
        }
    }

    // 3. t_ben_prd_ledger (NO dt!)
    outFile->cd();
    BenPrdLedgerRow lRow{};
    auto* tLedger = new TTree("t_ben_prd_ledger", "Unblinded 2022-24 Ben & PRD event-level ledger");
    tLedger->Branch("run", &lRow.run, "run/i");
    tLedger->Branch("event_id", &lRow.event_id, "event_id/l");
    tLedger->Branch("period_id", &lRow.period_id, "period_id/b");
    tLedger->Branch("in_ben", &lRow.in_ben, "in_ben/O");
    tLedger->Branch("sel_mask", &lRow.sel_mask, "sel_mask/i");
    tLedger->Branch("pz0", &lRow.pz0, "pz0/F");
    tLedger->Branch("theta", &lRow.theta, "theta/F");
    tLedger->Branch("r_vn", &lRow.r_vn, "r_vn/F");
    tLedger->Branch("r_max", &lRow.r_max, "r_max/F");
    tLedger->Branch("r_ift", &lRow.r_ift, "r_ift/F");
    tLedger->Branch("charge", &lRow.charge, "charge/B");
    tLedger->Branch("q0_raw", &lRow.q0_raw, "q0_raw/F");
    tLedger->Branch("q1_raw", &lRow.q1_raw, "q1_raw/F");
    tLedger->Branch("q0_red", &lRow.q0_red, "q0_red/F");
    tLedger->Branch("q1_red", &lRow.q1_red, "q1_red/F");

    // 4. h_ineff_wf & differential profiles (P1-4, P1-5 fixed!)
    TDirectory* dIneff = outFile->mkdir("ineff");
    dIneff->cd();
    constexpr int kNIneffCounters = 14;
    const std::array<const char*, kNIneffCounters> kIneffCLab = {{
        "n_tag0", "k_miss1", "n_tag1", "k_miss0", "n_2p", "k_00",
        "n_v1011_tag", "k_v1011_miss0", "k_v1011_miss1", "k_v1011_00",
        "n_cm_raw40", "k_cm_red30_m0", "k_cm_red30_m1", "k_cm_red30_00"
    }};
    auto* hIneffWf = new TH2D("h_ineff_wf", "9-stage T&P waterfall (stage*3+era3 vs counter)",
                              27, -0.5, 26.5, kNIneffCounters, -0.5, kNIneffCounters - 0.5);
    for (int s = 0; s < 9; ++s) {
        for (int e = 0; e < 3; ++e) {
            hIneffWf->GetXaxis()->SetBinLabel(s * 3 + e + 1, ("W" + std::to_string(s) + "_" + kEra3[e]).c_str());
        }
    }
    for (int c = 0; c < kNIneffCounters; ++c) hIneffWf->GetYaxis()->SetBinLabel(c + 1, kIneffCLab[c]);

    const std::array<double, 8> eDin = {{-20, 0, 10, 20, 30, 50, 80, 150}};
    const std::array<double, 7> eThI = {{0, 5, 10, 15, 25, 45, 100}};
    const std::array<double, 7> ePzI = {{20, 50, 100, 200, 400, 800, 4000}};
    const std::array<double, 7> eQtg = {{30, 40, 80, 150, 300, 600, 2000}};
    const std::array<double, 6> eSec = {{1.0, 1.00005, 1.0002, 1.0005, 1.002, 1.01}};
    TH2D* hIneffDin[4]{}; TH2D* hIneffTh[4]{}; TH2D* hIneffPz[4]{};
    TH2D* hIneffQtag[4]{}; TH2D* hIneffSec[4]{};
    TH2D* hIneffXYTag[4]{}; TH2D* hIneffXYMiss[4]{};
    const std::array<const char*, 4> kDiffTag = {{"W2", "W5", "W7", "W8"}};
    for (int d = 0; d < 4; ++d) {
        const std::string t = kDiffTag[d];
        hIneffDin[d]  = new TH2D(("h_ineff_din_" + t).c_str(), "d_in_vn vs counter", 7, eDin.data(), 6, -0.5, 5.5);
        hIneffTh[d]   = new TH2D(("h_ineff_theta_" + t).c_str(), "theta vs counter", 6, eThI.data(), 6, -0.5, 5.5);
        hIneffPz[d]   = new TH2D(("h_ineff_pz_" + t).c_str(), "pz vs counter", 6, ePzI.data(), 6, -0.5, 5.5);
        hIneffQtag[d] = new TH2D(("h_ineff_qtag_" + t).c_str(), "q_tag vs counter", 6, eQtg.data(), 6, -0.5, 5.5);
        hIneffSec[d]  = new TH2D(("h_ineff_sec_" + t).c_str(), "sec(theta) vs counter", 5, eSec.data(), 6, -0.5, 5.5);
        // P1-5: full CAD coverage (-140..+160, -196..+154 mm) without edge clipping
        hIneffXYTag[d]  = new TH2D(("h_ineff_xy_tag_" + t).c_str(), "XY tagged;x_{VN};y_{VN}", 32, -150, 170, 36, -200, 160);
        hIneffXYMiss[d] = new TH2D(("h_ineff_xy_miss_" + t).c_str(), "XY missed;x_{VN};y_{VN}", 32, -150, 170, 36, -200, 160);
    }
    auto* hIneffCmPz = new TH2D("h_ineff_cm_calonu_pz", "q_red|q_raw>40 vs pz (era3*4+c, inclusive rc0/rc1/both)",
                                6, ePzI.data(), 12, -0.5, 11.5);
    const std::array<const char*, 4> kCmSub = {{"n_raw40", "incl_rc0_zoneA", "incl_rc1_zoneA", "both_zoneA"}};
    for (int e = 0; e < 3; ++e) {
        for (int c = 0; c < 4; ++c) {
            hIneffCmPz->GetYaxis()->SetBinLabel(e * 4 + c + 1, (std::string(kEra3[e]) + "_" + kCmSub[c]).c_str());
        }
    }

    // 5. t_ineff_cand (zero-oracle unconditional redaction of dt0/dt1 on Kin-SR_nom Zone-B!)
    outFile->cd();
    IneffCandRow iRow{};
    auto* tIneff = new TTree("t_ineff_cand", "Unprescaled VetoNu inefficiency candidate micro-tree");
    tIneff->Branch("run", &iRow.run, "run/i");
    tIneff->Branch("event_id", &iRow.event_id, "event_id/l");
    tIneff->Branch("period_id", &iRow.period_id, "period_id/b");
    tIneff->Branch("x_vn", &iRow.x_vn, "x_vn/F");
    tIneff->Branch("y_vn", &iRow.y_vn, "y_vn/F");
    tIneff->Branch("d_in_vn", &iRow.d_in_vn, "d_in_vn/F");
    tIneff->Branch("r_max", &iRow.r_max, "r_max/F");
    tIneff->Branch("r_ift", &iRow.r_ift, "r_ift/F");
    tIneff->Branch("theta", &iRow.theta, "theta/F");
    tIneff->Branch("pz0", &iRow.pz0, "pz0/F");
    tIneff->Branch("charge", &iRow.charge, "charge/B");
    tIneff->Branch("q0_raw", &iRow.q0_raw, "q0_raw/F");
    tIneff->Branch("q1_raw", &iRow.q1_raw, "q1_raw/F");
    tIneff->Branch("q0_red", &iRow.q0_red, "q0_red/F");
    tIneff->Branch("q1_red", &iRow.q1_red, "q1_red/F");
    tIneff->Branch("dt0", &iRow.dt0, "dt0/F");
    tIneff->Branch("dt1", &iRow.dt1, "dt1/F");
    tIneff->Branch("v10_q", &iRow.v10_q, "v10_q/F");
    tIneff->Branch("v11_q", &iRow.v11_q, "v11_q/F");
    tIneff->Branch("v20_q", &iRow.v20_q, "v20_q/F");
    tIneff->Branch("v21_q", &iRow.v21_q, "v21_q/F");
    tIneff->Branch("v20_raw", &iRow.v20_raw, "v20_raw/F");
    tIneff->Branch("v21_raw", &iRow.v21_raw, "v21_raw/F");
    tIneff->Branch("tim_q", &iRow.tim_q, "tim_q/F");
    tIneff->Branch("ps0_q", &iRow.ps0_q, "ps0_q/F");
    tIneff->Branch("ps1_q", &iRow.ps1_q, "ps1_q/F");
    tIneff->Branch("calo_q", &iRow.calo_q, "calo_q/F");
    tIneff->Branch("n_layers", &iRow.n_layers, "n_layers/b");
    tIneff->Branch("ndof", &iRow.ndof, "ndof/F");
    tIneff->Branch("chi2_ndf", &iRow.chi2_ndf, "chi2_ndf/F");
    tIneff->Branch("dist_coll", &iRow.dist_coll, "dist_coll/S");
    tIneff->Branch("flags", &iRow.flags, "flags/i");
    tIneff->Branch("is_in_st0", &iRow.is_in_st0, "is_in_st0/b");
    tIneff->Branch("n_cl0", &iRow.n_cl0, "n_cl0/S");

    // 6. h_bfake_cr & h_bck_tof
    TDirectory* dBfake = outFile->mkdir("bfake");
    dBfake->cd();
    const std::array<double, 14> eBfRmax = {{0, 70, 85, 95, 100, 105, 115, 125, 135, 150, 165, 180, 200, 220}};
    const std::array<double, 6>  eBfRift = {{0, 80, 95, 105, 120, 165}};
    const std::array<double, 6>  eBfTh   = {{0, 15, 25, 35, 45, 100}};
    const std::array<double, 10> eBfPz   = {{25, 45, 60, 80, 100, 125, 150, 200, 400, 1.0e9}};
    constexpr int kNBfakeBins = 13 * 5 * 5 * 9 * 2 * 3 * 2;
    auto* hBfakeW0 = new TH1D("h_bfake_cr_w0", "Unprescaled B_fake CR raw counts", kNBfakeBins, -0.5, kNBfakeBins - 0.5);
    auto* hBfakeW1 = new TH1D("h_bfake_cr_w1", "B_fake CR sum_w1", kNBfakeBins, -0.5, kNBfakeBins - 0.5);
    auto* hBfakeW2 = new TH1D("h_bfake_cr_w2", "B_fake CR sum_w2", kNBfakeBins, -0.5, kNBfakeBins - 0.5);
    TH2D* hBckTof[3]{};
    TH2D* hBckTofLoose[3]{};
    for (int e = 0; e < 3; ++e) {
        hBckTof[e] = new TH2D(("h_bck_tof_" + std::string(kEra3[e])).c_str(),
                              "dt_TOF quietVN tight;dt_{TOF} [ns];r_max*9+pz", 60, -40.0, 20.0, 117, -0.5, 116.5);
        hBckTofLoose[e] = new TH2D(("h_bck_tof_loose_" + std::string(kEra3[e])).c_str(),
                                   "dt_TOF quietVN loose;dt_{TOF} [ns];r_max*9+pz", 60, -40.0, 20.0, 117, -0.5, 116.5);
    }

    // 7. h_vr1_profile
    TDirectory* dVr1 = outFile->mkdir("vr1");
    dVr1->cd();
    TH1D* hVr1Rmax[3][2][2]{};
    TH2D* hVr1Rphi[3][2][2]{};
    const std::array<const char*, 2> kSel2 = {{"lt1", "tight"}};
    const std::array<const char*, 2> kVn2 = {{"quiet_vn", "all"}};
    for (int e = 0; e < 3; ++e) {
        for (int sl = 0; sl < 2; ++sl) {
            for (int vm = 0; vm < 2; ++vm) {
                const std::string tag = std::string(kEra3[e]) + "_" + kSel2[sl] + "_" + kVn2[vm];
                hVr1Rmax[e][sl][vm] = new TH1D(("h_vr1_rmax_" + tag).c_str(), "VR1 r_{max};r_{max} [mm]", 220, 0.0, 220.0);
                hVr1Rphi[e][sl][vm] = new TH2D(("h_vr1_rphi_" + tag).c_str(), "VR1 (r_{max},#phi);r_{max} [mm];#phi [rad]",
                                               20, 100.0, 200.0, 36, -kPi, kPi);
            }
        }
    }

    // P0-2: Per-run Aux file span index + per-PHYS-file eventID stream-filtered Aux table (< 50 MB RSS!)
    RunAuxIndex curAuxIdx;
    uint64_t nAuxRunsIndexed = 0, nAuxRowsFilteredTotal = 0;
    uint64_t nFilesOpened = 0, nZeroEntryFiles = 0, nEventsRead = 0;
    uint64_t nDropDistColl3564 = 0, nLedgerRows = 0, nIneffRows = 0;

    auto ensureRunAuxIndex = [&](int run) {
        if (run == curAuxIdx.run) return;
        curAuxIdx = RunAuxIndex{};
        curAuxIdx.run = run;
        auto it = auxMap.find(run);
        if (it != auxMap.end() && !it->second.empty()) {
            curAuxIdx = indexAuxFilesForRun(run, it->second);
            ++nAuxRunsIndexed;
        }
    };

    S228PhysReader rd;
    for (const auto& item : items) {
        if (args.maxEvents > 0 && static_cast<Long64_t>(nEventsRead) >= args.maxEvents) break;
        if (!rd.open(item.path, /*mcMode=*/false)) { ++nZeroEntryFiles; continue; }
        ++nFilesOpened;

        const Long64_t entryLimit = (args.maxEvents > 0)
            ? std::min<Long64_t>(rd.nEntries, args.maxEvents - static_cast<Long64_t>(nEventsRead))
            : rd.nEntries;

        // Pass 1 (lightweight scalars only): collect colliding longTracks>0 eventIDs for this PHYS file
        int fileRun = item.runHint;
        std::vector<uint64_t> neededIds;
        neededIds.reserve(static_cast<size_t>(std::min<Long64_t>(entryLimit, 200000)));
        for (Long64_t e = 0; e < entryLimit; ++e) {
            rd.brRun.getEntry(e);
            const int r = rd.brRun.asI32(0);
            if (!isAllowedData2224Run(r, false)) {
                std::cerr << "[FATAL] Forbidden run=" << r << " in data2224_unblind (" << item.path << ")\n";
                std::exit(2);
            }
            if (fileRun <= 0) fileRun = r;
            rd.brDistColl.getEntry(e);
            const int dc = rd.brDistColl.asI32(0);
            if (!isValidDistColl(dc) || dc != 0) continue;
            rd.brLongTracks.getEntry(e);
            if (rd.brLongTracks.asI32(0) <= 0) continue;
            rd.brEventId.getEntry(e);
            neededIds.push_back(rd.brEventId.asEventIdU64(0));
        }
        std::sort(neededIds.begin(), neededIds.end());
        neededIds.erase(std::unique(neededIds.begin(), neededIds.end()), neededIds.end());

        // Stream-filter ONLY needed eventIDs from overlapping aux files (< 50 MB peak RSS!)
        AuxReducedCharge::AuxLookupTable auxTable;
        if (fileRun > 0 && !neededIds.empty()) {
            ensureRunAuxIndex(fileRun);
            auxTable = loadFilteredAuxForNeededIds(curAuxIdx, neededIds);
            nAuxRowsFilteredTotal += auxTable.size();
        }
        std::vector<uint64_t>().swap(neededIds);

        // Pass 2: full analysis over this PHYS file
        for (Long64_t entry = 0; entry < entryLimit; ++entry) {
            rd.brRun.getEntry(entry);
            const int run = rd.brRun.asI32(0);
            if (!isAllowedData2224Run(run, false)) {
                std::cerr << "[FATAL] Forbidden run=" << run << " in data2224_unblind (" << item.path << ")\n";
                std::exit(2);
            }
            ++nEventsRead;

            rd.brDistColl.getEntry(entry);
            const int distColl = rd.brDistColl.asI32(0);
            if (!isValidDistColl(distColl)) { ++nDropDistColl3564; continue; }

            rd.brEventTime.getEntry(entry);
            rd.brInputBits.getEntry(entry);
            rd.brLongTracks.getEntry(entry);
            const long long evTime = rd.brEventTime.asI64(0);
            const int inBits = rd.brInputBits.asI32(0);
            const int longTracks = rd.brLongTracks.asI32(0);
            const uint8_t per5 = classifyDataPeriod5(run);
            const int era3 = classifyEra3(run);

            const bool passGrl = grl.stable.contains(run, evTime);
            const bool passNotExcl = !grl.excluded.contains(run, evTime);
            const bool passColl = (distColl == 0);
            const bool passTrig = (inBits & 0x78) != 0;
            const bool passNotDead = !isDeadVetoNuRun(run);
            const bool passDataQual = passGrl && passNotExcl && passColl && passTrig && passNotDead;

            // Sequential cutflow steps 1..7
            hCutflowPrd->Fill(1.0, per5);
            if (passGrl) {
                hCutflowPrd->Fill(2.0, per5);
                if (passNotExcl) {
                    hCutflowPrd->Fill(3.0, per5);
                    if (passColl) {
                        hCutflowPrd->Fill(4.0, per5);
                        if (passTrig) {
                            hCutflowPrd->Fill(5.0, per5);
                            if (passNotDead) {
                                hCutflowPrd->Fill(6.0, per5);
                                if (longTracks > 0) hCutflowPrd->Fill(7.0, per5);
                            }
                        }
                    }
                }
            }
            if (!passColl || longTracks <= 0) continue;

            // Stage-2: lead track & scintillators (unified for W0 and full passDataQual)
            rd.brEventId.getEntry(entry);
            const uint64_t eventId = rd.brEventId.asEventIdU64(0);
            int bcid = -1;
            if (rd.brBcid.bound()) { rd.brBcid.getEntry(entry); bcid = rd.brBcid.asI32(-1); }

            const auto* vPz0 = rd.brPz0.getEntry(entry);
            if (!vPz0 || vPz0->empty()) continue;
            int leadIdx = -1;
            double bestPzMeV = -std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < vPz0->size(); ++k) {
                if (std::isfinite((*vPz0)[k]) && (*vPz0)[k] > bestPzMeV) {
                    bestPzMeV = (*vPz0)[k];
                    leadIdx = static_cast<int>(k);
                }
            }
            if (leadIdx < 0) continue;

            auto sD = [&](const std::vector<double>* v) -> double {
                return (v && static_cast<size_t>(leadIdx) < v->size()) ? (*v)[leadIdx] : kNaN;
            };
            const double pz0 = bestPzMeV * 1e-3;
            const double xVn = cleanExtrapCoord(sD(rd.brXAtVn.getEntry(entry)));
            const double yVn = cleanExtrapCoord(sD(rd.brYAtVn.getEntry(entry)));
            const double dInVn = computeVetoNuInsetMm(xVn, yVn);

            // Scintillators
            std::array<int, 12> st; st.fill(-1);
            std::array<float, 12> qRaw, qFit, locT, bcidT, trigT, width;
            qRaw.fill(kNaNF); qFit.fill(kNaNF); locT.fill(kNaNF);
            bcidT.fill(kNaNF); trigT.fill(kNaNF); width.fill(kNaNF);
            for (int i = 0; i < 12; ++i) {
                if (rd.brSt[i].bound()) { rd.brSt[i].getEntry(entry); st[i] = rd.brSt[i].asI32(-1); }
                if (rd.brQRaw[i].bound()) { rd.brQRaw[i].getEntry(entry); qRaw[i] = rd.brQRaw[i].asFloat(kNaNF); }
                if (rd.brQFit[i].bound()) { rd.brQFit[i].getEntry(entry); qFit[i] = rd.brQFit[i].asFloat(kNaNF); }
            }

            // Aux reduced-charge evaluation (available for BOTH W0 and passDataQual!)
            const bool timingOk = AuxReducedCharge::AuxLookupTable::evaluateTimingOK(
                static_cast<uint32_t>(run), /*brokenPsP0013=*/false,
                ReducedChargePolicy::isStrictGoodTimingStatus(st[4]),
                ReducedChargePolicy::isStrictGoodTimingStatus(st[5]),
                ReducedChargePolicy::isStrictGoodTimingStatus(st[10]),
                ReducedChargePolicy::isStrictGoodTimingStatus(st[11]),
                ReducedChargePolicy::isStrictGoodTimingStatus(st[6]) ||
                ReducedChargePolicy::isStrictGoodTimingStatus(st[7]) ||
                ReducedChargePolicy::isStrictGoodTimingStatus(st[8]) ||
                ReducedChargePolicy::isStrictGoodTimingStatus(st[9]));
            const AuxReducedCharge::AuxLookupRow* auxRow = auxTable.find(static_cast<uint32_t>(run), eventId);
            const bool auxBcidMis = (auxRow != nullptr) && AuxReducedCharge::AuxLookupTable::isBcidMismatch(bcid, *auxRow);
            const bool auxOk = (auxRow != nullptr) && (!auxRow->duplicateConflict) && (!auxBcidMis);

            auto evalLayer = [&](int lyr) -> ReducedChargePolicy::LayerEvaluation {
                ReducedChargePolicy::LayerInput in;
                in.useReducedCharge = true; in.isAuxSource = true; in.isMC = false;
                in.timingOK = timingOk; in.longTracks = longTracks;
                in.vnStatus = st[lyr]; in.qRaw = qRaw[lyr];
                if (auxRow != nullptr) {
                    in.auxFound = true;
                    in.auxDuplicateConflict = auxRow->duplicateConflict;
                    in.auxBcidMismatch = auxBcidMis;
                    in.hasAuxMetaFlags = auxRow->hasMetaFlags;
                    in.auxMetaFlags = (lyr == 0) ? auxRow->flags0 : auxRow->flags1;
                    in.qRedIn = (lyr == 0) ? auxRow->q0 : auxRow->q1;
                } else {
                    in.auxFound = false;
                    in.qRedIn = kNaNF;
                }
                return ReducedChargePolicy::evaluateLayer(in);
            };
            const auto rc0 = evalLayer(0);
            const auto rc1 = evalLayer(1);

            const bool vnRawFinite = std::isfinite(qRaw[0]) && std::isfinite(qRaw[1]);
            const bool v1011Mip = std::isfinite(qFit[2]) && qFit[2] > 40.0f && qFit[2] < 600.0f &&
                (!rd.hasNativeV11 || (std::isfinite(qFit[3]) && qFit[3] > 40.0f && qFit[3] < 600.0f));
            const bool h0_30 = vnRawFinite && (qRaw[0] >= 30.0f);
            const bool h1_30 = vnRawFinite && (qRaw[1] >= 30.0f);
            const bool h0_40 = vnRawFinite && (qRaw[0] > 40.0f);
            const bool h1_40 = vnRawFinite && (qRaw[1] > 40.0f);
            const bool h0_red = auxOk && !rc0.zoneA;
            const bool h1_red = auxOk && !rc1.zoneA;

            auto fillStage = [&](int stIdx, bool passBase, bool hit0, bool hit1) {
                if (!passBase) return;
                const double xBin = static_cast<double>(stIdx * 3 + era3);
                if (hit0) {
                    hIneffWf->Fill(xBin, 0.0);
                    if (!hit1) hIneffWf->Fill(xBin, 1.0);
                }
                if (hit1) {
                    hIneffWf->Fill(xBin, 2.0);
                    if (!hit0) hIneffWf->Fill(xBin, 3.0);
                }
                if (hit0 && hit1) hIneffWf->Fill(xBin, 4.0);
                if (!hit0 && !hit1) hIneffWf->Fill(xBin, 5.0);
                if (v1011Mip) {
                    hIneffWf->Fill(xBin, 6.0);
                    if (!hit0 && hit1) hIneffWf->Fill(xBin, 7.0);
                    if (hit0 && !hit1) hIneffWf->Fill(xBin, 8.0);
                    if (!hit0 && !hit1) hIneffWf->Fill(xBin, 9.0);
                }
                if (vnRawFinite && qRaw[0] > 40.0f && qRaw[1] > 40.0f && auxOk) {
                    hIneffWf->Fill(xBin, 10.0);
                    if (rc0.zoneA && !rc1.zoneA) hIneffWf->Fill(xBin, 11.0);
                    if (!rc0.zoneA && rc1.zoneA) hIneffWf->Fill(xBin, 12.0);
                    if (rc0.zoneA && rc1.zoneA) hIneffWf->Fill(xBin, 13.0);
                }
            };

            // W0 fills ALL 14 counters unconditionally on colliding lt>0 d_in_vn>30!
            const bool w0Base = (dInVn > 30.0) && vnRawFinite;
            fillStage(0, w0Base, h0_30, h1_30);
            if (!passDataQual) continue;

            // Remaining track & calo branches for passDataQual events
            const double px0 = sD(rd.brPx0.getEntry(entry)) * 1e-3;
            const double py0 = sD(rd.brPy0.getEntry(entry)) * 1e-3;
            const double thetaRad = (std::isfinite(px0) && std::isfinite(py0) && pz0 > 0.0)
                ? std::atan2(std::hypot(px0, py0), pz0) : kNaN;
            const double thetaMrad = thetaRad * 1000.0;
            const double ndof = sD(rd.brNdof.getEntry(entry));
            const double chi2 = sD(rd.brChi2.getEntry(entry));
            const double chi2Ndf = (std::isfinite(chi2) && std::isfinite(ndof) && ndof > 0.0) ? (chi2 / ndof) : kNaN;
            const double rMax = cleanExtrapCoord(sD(rd.brRMax.getEntry(entry)));
            const double xV2 = cleanExtrapCoord(sD(rd.brXAtV2.getEntry(entry)));
            const double yV2 = cleanExtrapCoord(sD(rd.brYAtV2.getEntry(entry)));
            const double xTrig = cleanExtrapCoord(sD(rd.brXAtTrig.getEntry(entry)));
            const double yTrig = cleanExtrapCoord(sD(rd.brYAtTrig.getEntry(entry)));
            const double xMax = cleanExtrapCoord(sD(rd.brXAtMax.getEntry(entry)));
            const double yMax = cleanExtrapCoord(sD(rd.brYAtMax.getEntry(entry)));
            const double rVn = (std::isfinite(xVn) && std::isfinite(yVn)) ? std::hypot(xVn, yVn) : kNaN;
            const double rIft = (std::isfinite(xV2) && std::isfinite(yV2)) ? std::hypot(xV2, yV2) : kNaN;
            const double phiRad = (std::isfinite(xMax) && std::isfinite(yMax)) ? std::atan2(yMax, xMax)
                                : ((std::isfinite(xV2) && std::isfinite(yV2)) ? std::atan2(yV2, xV2) : kNaN);

            rd.brNLayers.getEntry(entry);
            const uint32_t nLayers = static_cast<uint32_t>(rd.brNLayers.at(leadIdx, 0));
            if (rd.chargeIsDouble) rd.brChargeD.getEntry(entry); else rd.brChargeI.getEntry(entry);
            const int8_t trkQ = rd.chargeAtLoaded(leadIdx);
            uint8_t inSt0 = 255;
            if (rd.brInSt[0].bound()) { rd.brInSt[0].getEntry(entry); inSt0 = (rd.brInSt[0].at(leadIdx, 0) != 0) ? 1 : 0; }
            int16_t nCl0 = -1;
            if (rd.brNCl[0].bound()) { rd.brNCl[0].getEntry(entry); nCl0 = static_cast<int16_t>(std::min(32767, rd.brNCl[0].asI32(-1))); }

            float caloQSum = 0.0f; bool anyCalo = false;
            for (int c = 0; c < 4; ++c) {
                if (rd.brCaloQRaw[c].bound()) {
                    rd.brCaloQRaw[c].getEntry(entry);
                    const float cq = rd.brCaloQRaw[c].asFloat(kNaNF);
                    if (std::isfinite(cq)) { caloQSum += cq; anyCalo = true; }
                }
            }
            if (!anyCalo) caloQSum = kNaNF;

            const float timBotFit = qFit[6] + qFit[7], timTopFit = qFit[8] + qFit[9];
            const float timBotRaw = qRaw[6] + qRaw[7], timTopRaw = qRaw[8] + qRaw[9];
            const bool caloNuClean = passCaloNuCleaning(run, st[4], st[5], st[0], st[1]);
            const bool passV2Fit = std::isfinite(qFit[4]) && std::isfinite(qFit[5]) && qFit[4] > 40.0f && qFit[5] > 40.0f;
            const bool passV2Raw = std::isfinite(qRaw[4]) && std::isfinite(qRaw[5]) && qRaw[4] > 40.0f && qRaw[5] > 40.0f;
            const bool passTimFit = hitsTimingPrd(yTrig, timTopFit, timBotFit);
            const bool passTimBen = hitsTimingBen(yTrig, timTopRaw, timBotRaw);
            const bool passPsFit = std::isfinite(qFit[10]) && std::isfinite(qFit[11]) && qFit[10] > 2.5f && qFit[11] > 2.5f;
            const bool passDownFit = passV2Fit && passTimFit && passPsFit;
            const bool passDownBen = passV2Raw && passTimBen && passPsFit;

            const bool passQualBase = (nLayers >= 7) && std::isfinite(ndof) && (ndof >= 9.0) &&
                                      std::isfinite(chi2Ndf) && (chi2Ndf < 15.0);
            const bool passPrdGeom = std::isfinite(rMax) && (rMax < 95.0) && std::isfinite(rIft) && (rIft < 95.0) &&
                                     std::isfinite(rVn) && (rVn < 120.0) && std::isfinite(thetaMrad) && (thetaMrad < 25.0);
            const bool passPrdTrackQual = passQualBase && passPrdGeom;

            const bool passRed30 = auxOk && rc0.zoneA && rc1.zoneA;
            const bool passRed9p6 = passReducedCharge9p6(auxOk, rc0, rc1, qRaw[0], qRaw[1]);
            const bool passRaw30 = vnRawFinite && (qRaw[0] < 30.0f) && (qRaw[1] < 30.0f);
            // Exact Ben raw veto: !(q0 > 40 || q1 > 40)
            const bool passRaw40Ben = vnRawFinite && !(qRaw[0] > 40.0f) && !(qRaw[1] > 40.0f);
            const bool passRaw40Prd = vnRawFinite && (qRaw[0] < 40.0f) && (qRaw[1] < 40.0f);

            // 1. Fill h_cutflow_prd
            if (caloNuClean) {
                hCutflowPrd->Fill(8.0, per5);
                if (passV2Fit) {
                    hCutflowPrd->Fill(9.0, per5);
                    if (passTimFit) {
                        hCutflowPrd->Fill(10.0, per5);
                        if (passPsFit) {
                            hCutflowPrd->Fill(11.0, per5);
                            if (pz0 > 100.0) {
                                hCutflowPrd->Fill(12.0, per5);
                                if (passPrdTrackQual) {
                                    hCutflowPrd->Fill(13.0, per5);
                                    if (auxOk) {
                                        hCutflowPrd->Fill(14.0, per5);
                                        if (passRed30) {
                                            hCutflowPrd->Fill(15.0, per5);
                                            if (run != 8248) hCutflowPrd->Fill(19.0, per5);
                                        }
                                        if (passRed9p6) hCutflowPrd->Fill(16.0, per5);
                                    }
                                    if (passRaw30) hCutflowPrd->Fill(17.0, per5);
                                    if (passRaw40Prd) hCutflowPrd->Fill(18.0, per5);
                                }
                            }
                        }
                    }
                }
            }
            if (passDownBen && pz0 > 100.0 && passPrdTrackQual) {
                hCutflowPrd->Fill(20.0, per5);
                if (passRaw40Ben) {
                    hCutflowPrd->Fill(21.0, per5);
                    if (item.inBen) hCutflowPrd->Fill(22.0, per5);
                    if (run != 8248) hCutflowPrd->Fill(23.0, per5);
                }
            }

            // 2. Ben CR1 / CR2 / AltCR1 (P1-1: pz0 > 0.0 so [0,10) & [10,20) GeV match Ben notebooks!)
            const bool passBenCoreTrk = std::isfinite(pz0) && (pz0 > 0.0) && passQualBase &&
                                        std::isfinite(rMax) && (rMax < 95.0) &&
                                        std::isfinite(rIft) && (rIft < 95.0) &&
                                        std::isfinite(rVn) && std::isfinite(thetaRad);
            if (passBenCoreTrk && trkQ != 0) {
                const int qi = (trkQ > 0) ? 0 : 1;
                const bool inCr1 = (rVn > 120.0) && (thetaRad >= 0.025);
                const bool inCr2Sr = (rVn < 120.0) && (thetaRad < 0.025);
                const double pzClamped = std::min(pz0, 105.0);
                const std::array<bool, 5> varPass = {{
                    passDownBen && passRaw40Ben,
                    caloNuClean && passDownFit && passRaw30,
                    caloNuClean && passDownFit && passRed30,
                    passDownFit && passRaw40Ben,
                    caloNuClean && (run != 8248) && passDownFit && passRaw40Ben
                }};
                for (int v = 0; v < 5; ++v) {
                    if (!varPass[v]) continue;
                    if (inCr1) {
                        hBenCr1[era3][qi][v][1]->Fill(pz0, thetaRad);
                        if (item.inBen) hBenCr1[era3][qi][v][0]->Fill(pz0, thetaRad);
                    } else if (inCr2Sr) {
                        hBenCr2[era3][qi][v][1]->Fill(pzClamped);
                        if (item.inBen) hBenCr2[era3][qi][v][0]->Fill(pzClamped);
                    }
                }
                if (inCr1) {
                    if (passDownBen) {
                        hBenAltCr1[era3][qi][0][1]->Fill(pz0, thetaRad);
                        if (item.inBen) hBenAltCr1[era3][qi][0][0]->Fill(pz0, thetaRad);
                    }
                    if (caloNuClean && passDownFit) {
                        hBenAltCr1[era3][qi][1][1]->Fill(pz0, thetaRad);
                        if (item.inBen) hBenAltCr1[era3][qi][1][0]->Fill(pz0, thetaRad);
                    }
                }
            }

            // 3. t_ben_prd_ledger (incl. [10,20) CR2 and WP1_box CR1/CR2 bits)
            uint32_t selMask = 0u;
            if (passBenCoreTrk) {
                const bool inCr1 = (rVn > 120.0) && (thetaRad >= 0.025);
                const bool inCr2 = (rVn < 120.0) && (thetaRad < 0.025) && (pz0 <= 100.0);
                const bool inSr  = (rVn < 120.0) && (thetaRad < 0.025) && (pz0 > 100.0);
                if (passDownBen && passRaw40Ben) {
                    if (inCr1) selMask |= (1u << 0);
                    if (inCr2) selMask |= (1u << 1);
                    if (inSr)  selMask |= (1u << 2);
                }
                if (caloNuClean && passDownFit) {
                    if (passRed30 && inSr)  selMask |= (1u << 3);
                    if (passRed30 && inCr1) selMask |= (1u << 4);
                    if (passRed30 && inCr2) selMask |= (1u << 5);
                    if (passRaw30 && inSr)  selMask |= (1u << 10);
                    if (passRed9p6 && inSr) selMask |= (1u << 11);
                }
            }
            if (caloNuClean && passDownFit && passQualBase && passRed30 &&
                std::isfinite(pz0) && (pz0 > 0.0) &&
                std::isfinite(rMax) && std::isfinite(rIft) && std::isfinite(rVn) && std::isfinite(thetaMrad)) {
                if (rMax < 210.0 && rIft < 95.0) {
                    const bool wp2Core = (rVn < 110.0 && thetaMrad < 45.0);
                    if (wp2Core && pz0 > 100.0) selMask |= (1u << 6);
                    if (!wp2Core)               selMask |= (1u << 7);
                    if (wp2Core && pz0 <= 100.0) selMask |= (1u << 8);
                }
                if (rMax < 105.0 && rIft < 95.0) {
                    const bool wp1Core = (rVn < 120.0 && thetaMrad < 35.0);
                    if (wp1Core && pz0 > 100.0) selMask |= (1u << 9);
                    if (!wp1Core)               selMask |= (1u << 14);
                    if (wp1Core && pz0 <= 100.0) selMask |= (1u << 15);
                }
            }
            if ((selMask & 0xCFFFu) != 0u) {
                if (run == 8248) selMask |= (1u << 12);
                if (auxOk) selMask |= (1u << 13);
                lRow.run = static_cast<UInt_t>(run);
                lRow.event_id = eventId;
                lRow.period_id = per5;
                lRow.in_ben = item.inBen;
                lRow.sel_mask = selMask;
                lRow.pz0 = static_cast<Float_t>(pz0);
                lRow.theta = static_cast<Float_t>(thetaMrad);
                lRow.r_vn = static_cast<Float_t>(rVn);
                lRow.r_max = static_cast<Float_t>(rMax);
                lRow.r_ift = static_cast<Float_t>(rIft);
                lRow.charge = trkQ;
                lRow.q0_raw = qRaw[0]; lRow.q1_raw = qRaw[1];
                lRow.q0_red = rc0.effectiveRedQ; lRow.q1_red = rc1.effectiveRedQ;
                tLedger->Fill();
                ++nLedgerRows;
            }

            // 4. B_ineff W1..W8 + CaloNu CM (P1-4) + differential profiles
            const bool w1Base = w0Base && caloNuClean;
            const bool w2Base = w1Base && (run != 8248);
            const bool w3Base = w2Base && passDownFit;
            const bool w4Base = w3Base && passQualBase && std::isfinite(rMax) && (rMax < 95.0) && std::isfinite(rIft) && (rIft < 95.0);
            const bool w5Base = w4Base && (pz0 > 100.0) && std::isfinite(thetaMrad) && (thetaMrad < 25.0);
            const bool w6Base = w5Base && (dInVn > 50.0);

            fillStage(1, w1Base, h0_30, h1_30);
            fillStage(2, w2Base, h0_30, h1_30);
            fillStage(3, w3Base, h0_30, h1_30);
            fillStage(4, w4Base, h0_30, h1_30);
            fillStage(5, w5Base, h0_30, h1_30);
            fillStage(6, w6Base, h0_30, h1_30);
            fillStage(7, w5Base, h0_40, h1_40);
            fillStage(8, w5Base && auxOk, h0_red, h1_red);

            // P1-4: explicit thetaMrad < 25.0 matching INT Fig. 14 / comment
            if (caloNuClean && (run != 8248) && passDownFit && passQualBase &&
                std::isfinite(rMax) && rMax < 95.0 && std::isfinite(rIft) && rIft < 95.0 &&
                std::isfinite(rVn) && rVn < 120.0 && std::isfinite(thetaMrad) && thetaMrad < 25.0 &&
                vnRawFinite && qRaw[0] > 40.0f && qRaw[1] > 40.0f && auxOk) {
                const double baseY = static_cast<double>(era3 * 4);
                hIneffCmPz->Fill(pz0, baseY + 0.0);
                if (rc0.zoneA) hIneffCmPz->Fill(pz0, baseY + 1.0);
                if (rc1.zoneA) hIneffCmPz->Fill(pz0, baseY + 2.0);
                if (rc0.zoneA && rc1.zoneA) hIneffCmPz->Fill(pz0, baseY + 3.0);
            }

            const double secTh = std::isfinite(thetaRad) ? (1.0 / std::cos(thetaRad)) : kNaN;
            auto fillDiff = [&](int d, bool passNoDin, bool hit0, bool hit1, float qt0, float qt1) {
                if (!passNoDin || !std::isfinite(dInVn)) return;
                auto fill6 = [&](double c) {
                    hIneffDin[d]->Fill(dInVn, c);
                    if (dInVn > 30.0) {
                        hIneffTh[d]->Fill(thetaMrad, c);
                        hIneffPz[d]->Fill(pz0, c);
                        hIneffSec[d]->Fill(secTh, c);
                    }
                };
                if (hit0) {
                    fill6(0.0);
                    if (dInVn > 30.0) hIneffQtag[d]->Fill(qt0, 0.0);
                    hIneffXYTag[d]->Fill(xVn, yVn);
                    if (!hit1) {
                        fill6(1.0);
                        if (dInVn > 30.0) hIneffQtag[d]->Fill(qt0, 1.0);
                        hIneffXYMiss[d]->Fill(xVn, yVn);
                    }
                }
                if (hit1) {
                    fill6(2.0);
                    if (dInVn > 30.0) hIneffQtag[d]->Fill(qt1, 2.0);
                    hIneffXYTag[d]->Fill(xVn, yVn);
                    if (!hit0) {
                        fill6(3.0);
                        if (dInVn > 30.0) hIneffQtag[d]->Fill(qt1, 3.0);
                        hIneffXYMiss[d]->Fill(xVn, yVn);
                    }
                }
                if (hit0 && hit1) fill6(4.0);
                if (!hit0 && !hit1) fill6(5.0);
            };
            const bool w2NoDin = caloNuClean && (run != 8248) && vnRawFinite;
            const bool w5NoDin = w2NoDin && passDownFit && passQualBase &&
                                 std::isfinite(rMax) && rMax < 95.0 && std::isfinite(rIft) && rIft < 95.0 &&
                                 pz0 > 100.0 && std::isfinite(thetaMrad) && thetaMrad < 25.0;
            fillDiff(0, w2NoDin, h0_30, h1_30, qRaw[0], qRaw[1]);
            fillDiff(1, w5NoDin, h0_30, h1_30, qRaw[0], qRaw[1]);
            fillDiff(2, w5NoDin, h0_40, h1_40, qRaw[0], qRaw[1]);
            fillDiff(3, w5NoDin && auxOk, h0_red, h1_red, rc0.effectiveRedQ, rc1.effectiveRedQ);

            // Calibrated dt0/dt1 & dt_TOF ONLY when needed
            const bool needIneffCand = w2NoDin && (pz0 > 20.0) && (dInVn > 0.0) && (
                (h0_40 != h1_40) ||
                ((!h0_40 && !h1_40) && passDownFit) ||
                (auxOk && (h0_red != h1_red)) ||
                (auxOk && !h0_red && !h1_red && passDownFit) ||
                (h0_40 && h1_40 && auxOk && (!h0_red || !h1_red))
            );
            const bool needBckTof = caloNuClean && (pz0 >= 25.0) && (passRed30 || passRaw30);

            float dt0 = kNaNF, dt1 = kNaNF, dtTof = kNaNF;
            if (needIneffCand || needBckTof) {
                for (int i = 0; i < 12; ++i) {
                    if (rd.brLoc[i].bound()) { rd.brLoc[i].getEntry(entry); locT[i] = rd.brLoc[i].asFloat(kNaNF); }
                    if (rd.brBcidT[i].bound()) { rd.brBcidT[i].getEntry(entry); bcidT[i] = rd.brBcidT[i].asFloat(kNaNF); }
                    if (rd.brTrigT[i].bound()) { rd.brTrigT[i].getEntry(entry); trigT[i] = rd.brTrigT[i].asFloat(kNaNF); }
                    if (rd.brWidth[i].bound()) { rd.brWidth[i].getEntry(entry); width[i] = rd.brWidth[i].asFloat(kNaNF); }
                }
                std::array<TimingCalib::RawChannelInput, kNumChannels> raw{};
                const double xV1 = cleanExtrapCoord(sD(rd.brXAtV1.getEntry(entry)));
                const double yV1 = cleanExtrapCoord(sD(rd.brYAtV1.getEntry(entry)));
                const double xPs1 = cleanExtrapCoord(sD(rd.brXAtPs1.getEntry(entry)));
                const double yPs1 = cleanExtrapCoord(sD(rd.brYAtPs1.getEntry(entry)));
                const double xPs2 = cleanExtrapCoord(sD(rd.brXAtPs2.getEntry(entry)));
                const double yPs2 = cleanExtrapCoord(sD(rd.brYAtPs2.getEntry(entry)));
                auto setCh = [&](int ch, int pmt, double px, double py, bool pres) {
                    auto& s = raw[ch];
                    s.present = pres; s.rawStatus = pres ? st[pmt] : -1;
                    s.isDigitizer2 = pres && TimingCalibrator::isDigitizer2Status(st[pmt]);
                    s.goodStatus = pres && TimingCalibrator::isGoodTimingWaveformStatus(st[pmt]);
                    s.bcidTime = bcidT[pmt]; s.triggerTime = trigT[pmt]; s.localTime = locT[pmt];
                    s.rawCharge = qRaw[pmt]; s.width = width[pmt];
                    s.xMm = px; s.yMm = py; s.validPos = std::isfinite(px) && std::isfinite(py);
                };
                setCh(0, 0, xVn, yVn, true); setCh(1, 1, xVn, yVn, true);
                setCh(2, 2, xV1, yV1, true); setCh(3, 3, xV1, yV1, rd.hasNativeV11);
                setCh(4, 4, xV2, yV2, true); setCh(5, 5, xV2, yV2, true);
                setCh(8, 10, xPs1, yPs1, true); setCh(9, 11, xPs2, yPs2, true);
                const std::string pStr = TimingCalibrator::periodForDataRun(run);
                const bool vpTrig = std::isfinite(xTrig) && std::isfinite(yTrig);
                raw[6] = TimingCalibrator::combineTimingPairWithStatus(
                    st[6], bcidT[6], trigT[6], locT[6], qRaw[6], width[6],
                    st[7], bcidT[7], trigT[7], locT[7], qRaw[7], width[7],
                    xTrig, yTrig, vpTrig, hasCalib ? calib.getDataTimingPairCalib(pStr, 0) : nullptr);
                raw[7] = TimingCalibrator::combineTimingPairWithStatus(
                    st[8], bcidT[8], trigT[8], locT[8], qRaw[8], width[8],
                    st[9], bcidT[9], trigT[9], locT[9], qRaw[9], width[9],
                    xTrig, yTrig, vpTrig, hasCalib ? calib.getDataTimingPairCalib(pStr, 1) : nullptr);

                const bool hasCalRun = hasCalib && calib.isRunCalibrated(run);
                if (hasCalRun) {
                    const auto evtT = calib.calibrateDataEvent(run, raw, /*applyTofMap=*/true, /*allowSubMipVetoNu=*/true);
                    const auto dRef = TimingCalibrator::fitDownstreamReferenceMode(
                        evtT, DownstreamMode::Trimmed3Sigma, yTrig, &raw, kMaskDownNoPs23);
                    if (dRef.valid && std::isfinite(dRef.t0Ns)) {
                        if (evtT.channels[0].valid && std::isfinite(evtT.channels[0].tCalNs)) {
                            dt0 = static_cast<float>(evtT.channels[0].tCalNs - dRef.t0Ns);
                        }
                        if (evtT.channels[1].valid && std::isfinite(evtT.channels[1].tCalNs)) {
                            dt1 = static_cast<float>(evtT.channels[1].tCalNs - dRef.t0Ns);
                        }
                    }
                    const double tPs = pairMeanGood(evtT.channels[8].valid, evtT.channels[8].tCalNs,
                                                    evtT.channels[9].valid, evtT.channels[9].tCalNs);
                    const double tV2 = pairMeanGood(evtT.channels[4].valid, evtT.channels[4].tCalNs,
                                                    evtT.channels[5].valid, evtT.channels[5].tCalNs);
                    if (std::isfinite(tPs) && std::isfinite(tV2)) dtTof = static_cast<float>(tPs - tV2);
                }
                if (!std::isfinite(dtTof)) {
                    const double tPs = pairMeanGood(raw[8].goodStatus, raw[8].localTime, raw[9].goodStatus, raw[9].localTime);
                    const double tV2 = pairMeanGood(raw[4].goodStatus, raw[4].localTime, raw[5].goodStatus, raw[5].localTime);
                    if (std::isfinite(tPs) && std::isfinite(tV2)) {
                        dtTof = static_cast<float>((tPs - tV2) - kNomTofPsMinusV2Ns);
                    }
                }
            }

            // 5. Fill t_ineff_cand with P1-6 ZERO-ORACLE orthogonal timing-SR safeguard!
            if (needIneffCand) {
                TimingBlinding::EventKinematicsAndVeto bv;
                bv.isMC = false; bv.distanceToCollidingBCID = distColl; bv.longTracks = longTracks;
                bv.veto20Charge = qFit[4]; bv.veto21Charge = qFit[5];
                bv.timingChargeTop = timTopFit; bv.timingChargeBottom = timBotFit; bv.leadYatTrig = yTrig;
                bv.preshower0Charge = qFit[10]; bv.preshower1Charge = qFit[11];
                bv.leadPz0GeV = pz0; bv.leadNLayers = nLayers; bv.leadNDoF = ndof; bv.leadChi2NDF = chi2Ndf;
                bv.leadRMax = rMax; bv.leadRIFT = rIft; bv.leadRVetoNu = rVn; bv.leadThetaMrad = thetaMrad;
                bv.vetoNu0RawCharge = qRaw[0]; bv.vetoNu1RawCharge = qRaw[1];
                bv.vetoNu0ReducedCharge = rc0.valid ? rc0.effectiveRedQ : (auxOk ? -1.0f : kNaNF);
                bv.vetoNu1ReducedCharge = rc1.valid ? rc1.effectiveRedQ : (auxOk ? -1.0f : kNaNF);

                const bool act0 = TimingBlinding::isVetoNuZoneBActive(bv.vetoNu0RawCharge, bv.vetoNu0ReducedCharge);
                const bool act1 = TimingBlinding::isVetoNuZoneBActive(bv.vetoNu1RawCharge, bv.vetoNu1ReducedCharge);
                const bool inKinSrZoneB = TimingBlinding::isKinematicSignalRegion(bv) && (act0 || act1);
                if (inKinSrZoneB) {
                    // Unconditional redaction on ALL Kin-SR_nom Zone-B rows (strict superset of isBlindedSRZoneB; ZERO oracle!)
                    dt0 = kNaNF;
                    dt1 = kNaNF;
                }

                uint32_t fl = 0u;
                if (item.inBen) fl |= (1u << 0);
                if (auxOk) fl |= (1u << 1);
                if (rc0.valid) fl |= (1u << 2);
                if (rc1.valid) fl |= (1u << 3);
                if (passDownFit) fl |= (1u << 4);
                if (passPrdTrackQual) fl |= (1u << 5);
                if (v1011Mip) fl |= (1u << 6);

                iRow.run = static_cast<UInt_t>(run); iRow.event_id = eventId; iRow.period_id = per5;
                iRow.x_vn = static_cast<Float_t>(xVn); iRow.y_vn = static_cast<Float_t>(yVn);
                iRow.d_in_vn = static_cast<Float_t>(dInVn); iRow.r_max = static_cast<Float_t>(rMax);
                iRow.r_ift = static_cast<Float_t>(rIft); iRow.theta = static_cast<Float_t>(thetaMrad);
                iRow.pz0 = static_cast<Float_t>(pz0); iRow.charge = trkQ;
                iRow.q0_raw = qRaw[0]; iRow.q1_raw = qRaw[1];
                iRow.q0_red = rc0.effectiveRedQ; iRow.q1_red = rc1.effectiveRedQ;
                iRow.dt0 = dt0; iRow.dt1 = dt1;
                iRow.v10_q = qFit[2]; iRow.v11_q = qFit[3];
                iRow.v20_q = qFit[4]; iRow.v21_q = qFit[5];
                iRow.v20_raw = qRaw[4]; iRow.v21_raw = qRaw[5];
                iRow.tim_q = matchedTimingCharge(yTrig, timTopFit, timBotFit);
                iRow.ps0_q = qFit[10]; iRow.ps1_q = qFit[11]; iRow.calo_q = caloQSum;
                iRow.n_layers = static_cast<UChar_t>(std::min<uint32_t>(255u, nLayers));
                iRow.ndof = static_cast<Float_t>(ndof); iRow.chi2_ndf = static_cast<Float_t>(chi2Ndf);
                iRow.dist_coll = static_cast<Short_t>(distColl); iRow.flags = fl;
                iRow.is_in_st0 = inSt0; iRow.n_cl0 = nCl0;
                tIneff->Fill();
                ++nIneffRows;
            }

            // 6. h_bfake_cr (P1-7 vnCat precedence fixed!) & h_bck_tof
            if (caloNuClean && pz0 >= 25.0) {
                const int bRm = findBin(rMax, eBfRmax.data(), 13);
                const int bRi = findBin(rIft, eBfRift.data(), 5);
                const int bTh = findBin(thetaMrad, eBfTh.data(), 5);
                const int bPz = findBin(pz0, eBfPz.data(), 9);
                if (bRm >= 0 && bRi >= 0 && bTh >= 0 && bPz >= 0) {
                    const int vnCat = passRed30 ? 1 : ((h0_40 && h1_40) ? 0 : 2);
                    const int scBit = passDownFit ? 1 : 0;
                    auto fillBf = [&](int qBit) {
                        const int idx = (((((bRm * 5 + bRi) * 5 + bTh) * 9 + bPz) * 2 + qBit) * 3 + vnCat) * 2 + scBit;
                        hBfakeW0->Fill(idx, 1.0);
                        hBfakeW1->Fill(idx, 1.0);
                        hBfakeW2->Fill(idx, 1.0);
                    };
                    fillBf(0);
                    if (passQualBase) fillBf(1);
                }
                if (needBckTof && bRm >= 0 && bPz >= 0 && std::isfinite(dtTof) && dtTof > -40.0f && dtTof < 20.0f) {
                    const double yIdx = static_cast<double>(bRm * 9 + bPz);
                    hBckTofLoose[era3]->Fill(dtTof, yIdx);
                    if (passQualBase && passDownFit) hBckTof[era3]->Fill(dtTof, yIdx);
                }
            }

            // 7. h_vr1_profile
            if (caloNuClean && pz0 > 100.0 && std::isfinite(rMax)) {
                auto fillVr1 = [&](int sl, int vm) {
                    hVr1Rmax[era3][sl][vm]->Fill(rMax);
                    if (rMax >= 100.0 && rMax < 200.0 && std::isfinite(phiRad)) {
                        hVr1Rphi[era3][sl][vm]->Fill(rMax, phiRad);
                    }
                };
                fillVr1(0, 1);
                if (passRaw30) fillVr1(0, 0);
                if (passQualBase && passDownFit) {
                    fillVr1(1, 1);
                    if (passRaw30) fillVr1(1, 0);
                }
            }
        }
        // Free per-PHYS-file aux table & reader immediately!
        auxTable = AuxReducedCharge::AuxLookupTable{};
        rd.close();
    }

    outFile->Write("", TObject::kOverwrite);
    outFile->Close();

    const double wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json sj = {
        {"tool", "s228_phys_and_mc_extractor"},
        {"schema_version", kSchemaVersion},
        {"mode", "data2224_unblind"},
        {"shard_index", args.shardIndex},
        {"n_input_files", items.size()},
        {"n_files_opened", nFilesOpened},
        {"n_zero_entry_files", nZeroEntryFiles},
        {"n_events_read", nEventsRead},
        {"n_drop_dist_coll_3564", nDropDistColl3564},
        {"n_run_gt_17230_seen", 0},
        {"n_aux_runs_indexed", nAuxRunsIndexed},
        {"n_aux_rows_filtered", nAuxRowsFilteredTotal},
        {"n_ledger_rows", nLedgerRows},
        {"n_ineff_cand_rows", nIneffRows},
        {"wall_sec", wallSec},
        {"sel_mask_bits", {
            {"0", "CR1_old_ben"}, {"1", "CR2_old_ben"}, {"2", "SR_old_ben"},
            {"3", "SR_prd_868"}, {"4", "CR1_prd_red30"}, {"5", "CR2_prd_red30"},
            {"6", "SR_new_wp2"}, {"7", "CR1_new_wp2"}, {"8", "CR2_new_wp2"},
            {"9", "SR_new_wp1_box"}, {"10", "SR_raw30"}, {"11", "SR_red9p6"},
            {"12", "is_run_8248"}, {"13", "aux_ok"},
            {"14", "CR1_new_wp1_box"}, {"15", "CR2_new_wp1_box"}
        }},
        {"ineff_flags_bits", {
            {"0", "in_ben_3827"}, {"1", "aux_ok"}, {"2", "rc0_valid"}, {"3", "rc1_valid"},
            {"4", "pass_down_fit"}, {"5", "pass_prd_track_qual"}, {"6", "v1011_mip"}
        }},
        {"bfake_bin_layout", {
            {"r_max", eBfRmax}, {"r_ift", eBfRift}, {"theta", eBfTh}, {"pz", eBfPz},
            {"qual", {"loose", "tight"}}, {"vn_cat", {"W1", "quietVN", "other"}},
            {"scint", {"fail_scint", "pass_scint"}}, {"total_bins", kNBfakeBins}
        }}
    };
    writeJsonFileStrict(args.summaryJson, sj);
    return 0;
}

// ── Mode 2: mc_phys_s228 (100% longTracks == 0 preserved!) ───────────────────
int runMcPhysS228(const CliArgs& args) {
    const auto t0 = std::chrono::steady_clock::now();
    if (args.inputList.empty() || args.outputRoot.empty()) {
        throw std::runtime_error("mc_phys_s228 requires --input-list and --output");
    }

    std::vector<std::string> files;
    {
        std::ifstream ifs(args.inputList);
        if (!ifs.is_open()) throw std::runtime_error("Cannot open --input-list: " + args.inputList);
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
            if (!line.empty() && line[0] != '#') files.push_back(line);
        }
    }

    const int zstd9 = ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kZSTD, 9);
    std::unique_ptr<TFile> outFile(TFile::Open(args.outputRoot.c_str(), "RECREATE", "", zstd9));
    if (!outFile || outFile->IsZombie()) throw std::runtime_error("Cannot create output: " + args.outputRoot);

    const std::string sg = args.sampleGroup;
    TDirectory* dBk = outFile->mkdir("mc_bookkeeping");
    dBk->cd();
    auto* hBk = new TH1D(("h_mc_bookkeeping_" + sg).c_str(), "MC bookkeeping", 8, 0.5, 8.5);
    const std::array<const char*, 8> kBkLab = {{
        "n_total", "n_lt0", "n_lt0_truth_ok", "n_ltge1", "n_ltge1_truth_ok",
        "n_has_truth_st", "n_has_hitset", "n_has_down_veto"
    }};
    for (int i = 0; i < 8; ++i) hBk->GetXaxis()->SetBinLabel(i + 1, kBkLab[i]);

    // P1-2: Strictly nested 9 stages so eps_reco = P3/P2 <= 1.0 identically!
    // P4_cuts / P4_cuts_oct are WP0-specific (r_max<95, r_ift<95, theta<25, pz>100, quality, down-scint).
    TDirectory* dEps = outFile->mkdir(("eps4_" + sg).c_str());
    dEps->cd();
    constexpr int kNStg = 9;
    const std::array<const char*, kNStg> kStg = {{
        "all", "P1_missVN", "P2_enterTrk", "P2_enterTrk_oct",
        "P3_reco", "P3_reco_oct", "P4_cuts", "P4_cuts_oct", "ltge1_all"
    }};
    const std::array<const char*, 2> kQ2 = {{"mup", "mum"}};
    const std::array<double, 11> ePz2d = {{0, 25, 50, 100, 150, 200, 300, 500, 1000, 2000, 5000}};
    const std::array<double, 13> eTh2d = {{0, 5, 10, 15, 20, 25, 35, 45, 60, 80, 100, 150, 300}};
    TH2D* hRPhi[kNStg][2]{}; TH2D* hRPz[kNStg][2]{}; TH2D* hRTh[kNStg][2]{}; TH2D* hXYs1[kNStg][2]{};
    for (int st = 0; st < kNStg; ++st) {
        for (int q = 0; q < 2; ++q) {
            const std::string tag = sg + "_" + kStg[st] + "_" + kQ2[q];
            hRPhi[st][q] = new TH2D(("h_eps4_r_phi_" + tag).c_str(), ";r [mm];#phi [rad]", 44, 0.0, 220.0, 36, -kPi, kPi);
            hRPz[st][q]  = new TH2D(("h_eps4_r_pz_" + tag).c_str(), ";r [mm];p_{z} [GeV]", 44, 0.0, 220.0, 10, ePz2d.data());
            hRTh[st][q]  = new TH2D(("h_eps4_r_theta_" + tag).c_str(), ";r [mm];#theta [mrad]", 44, 0.0, 220.0, 12, eTh2d.data());
            hXYs1[st][q] = new TH2D(("h_eps4_xs1_ys1_" + tag).c_str(), ";x_{S1} [mm];y_{S1} [mm]", 60, -150.0, 150.0, 60, -150.0, 150.0);
        }
    }
    const std::array<double, 15> e4R  = {{0, 70, 80, 85, 90, 95, 100, 105, 110, 120, 135, 150, 165, 180, 220}};
    const std::array<double, 9>  e4Pz = {{0, 25, 50, 100, 200, 400, 800, 1500, 1.0e9}};
    const std::array<double, 7>  e4Th = {{0, 5, 15, 25, 35, 45, 300}};
    constexpr int kNEps4d = kNStg * 2 * 14 * 8 * 6;
    auto* hEps4d = new TH1D(("h_eps4_4d_" + sg).c_str(), "Flattened 4D eps4", kNEps4d, -0.5, kNEps4d - 0.5);

    // t_mc_fake (P0-5: globally unique entry + run/DSID!)
    outFile->cd();
    McFakeRow fRow{};
    auto* tFake = new TTree("t_mc_fake", "MC reconstructed tracks for 5-class fake dissection");
    tFake->Branch("sample_id", &fRow.sample_id, "sample_id/s");
    tFake->Branch("run", &fRow.run, "run/i");
    tFake->Branch("entry", &fRow.entry, "entry/l");
    tFake->Branch("trk_idx", &fRow.trk_idx, "trk_idx/b");
    tFake->Branch("is_lead", &fRow.is_lead, "is_lead/O");
    tFake->Branch("weight", &fRow.weight, "weight/F");
    tFake->Branch("prescale", &fRow.prescale, "prescale/F");
    tFake->Branch("has_truth_st", &fRow.has_truth_st, "has_truth_st/O");
    tFake->Branch("has_hitset", &fRow.has_hitset, "has_hitset/O");
    tFake->Branch("has_down_veto", &fRow.has_down_veto, "has_down_veto/O");
    tFake->Branch("truth_hit_ratio", &fRow.truth_hit_ratio, "truth_hit_ratio/F");
    tFake->Branch("truth_bc", &fRow.truth_bc, "truth_bc/I");
    tFake->Branch("truth_part_bc", &fRow.truth_part_bc, "truth_part_bc/I");
    tFake->Branch("truth_matched_trks", &fRow.truth_matched_trks, "truth_matched_trks/s");
    tFake->Branch("truth_pdg", &fRow.truth_pdg, "truth_pdg/I");
    tFake->Branch("truth_pz", &fRow.truth_pz, "truth_pz/F");
    tFake->Branch("truth_q", &fRow.truth_q, "truth_q/B");
    tFake->Branch("pz0", &fRow.pz0, "pz0/F");
    tFake->Branch("pz1", &fRow.pz1, "pz1/F");
    tFake->Branch("p0", &fRow.p0, "p0/F");
    tFake->Branch("p1", &fRow.p1, "p1/F");
    tFake->Branch("r_max", &fRow.r_max, "r_max/F");
    tFake->Branch("r_ift", &fRow.r_ift, "r_ift/F");
    tFake->Branch("r_vn", &fRow.r_vn, "r_vn/F");
    tFake->Branch("theta", &fRow.theta, "theta/F");
    tFake->Branch("phi", &fRow.phi, "phi/F");
    tFake->Branch("tx_v2", &fRow.tx_v2, "tx_v2/F");
    tFake->Branch("tx_ps", &fRow.tx_ps, "tx_ps/F");
    tFake->Branch("charge", &fRow.charge, "charge/B");
    tFake->Branch("n_layers", &fRow.n_layers, "n_layers/b");
    tFake->Branch("ndof", &fRow.ndof, "ndof/b");
    tFake->Branch("chi2_ndf", &fRow.chi2_ndf, "chi2_ndf/F");
    tFake->Branch("hit_set", &fRow.hit_set, "hit_set/i");
    tFake->Branch("in_st0", &fRow.in_st0, "in_st0/b");
    tFake->Branch("in_st1", &fRow.in_st1, "in_st1/b");
    tFake->Branch("in_st2", &fRow.in_st2, "in_st2/b");
    tFake->Branch("in_st3", &fRow.in_st3, "in_st3/b");
    tFake->Branch("n_cl0", &fRow.n_cl0, "n_cl0/s");
    tFake->Branch("n_cl1", &fRow.n_cl1, "n_cl1/s");
    tFake->Branch("n_cl2", &fRow.n_cl2, "n_cl2/s");
    tFake->Branch("n_cl3", &fRow.n_cl3, "n_cl3/s");
    tFake->Branch("z0", &fRow.z0, "z0/F");
    tFake->Branch("z1", &fRow.z1, "z1/F");
    tFake->Branch("x_st0", &fRow.x_st0, "x_st0/F");
    tFake->Branch("x_st1", &fRow.x_st1, "x_st1/F");
    tFake->Branch("x_st2", &fRow.x_st2, "x_st2/F");
    tFake->Branch("x_st3", &fRow.x_st3, "x_st3/F");
    tFake->Branch("y_st0", &fRow.y_st0, "y_st0/F");
    tFake->Branch("y_st1", &fRow.y_st1, "y_st1/F");
    tFake->Branch("y_st2", &fRow.y_st2, "y_st2/F");
    tFake->Branch("y_st3", &fRow.y_st3, "y_st3/F");
    tFake->Branch("q0_raw", &fRow.q0_raw, "q0_raw/F");
    tFake->Branch("q1_raw", &fRow.q1_raw, "q1_raw/F");
    tFake->Branch("v10_q", &fRow.v10_q, "v10_q/F");
    tFake->Branch("v11_q", &fRow.v11_q, "v11_q/F");
    tFake->Branch("v20_q", &fRow.v20_q, "v20_q/F");
    tFake->Branch("v21_q", &fRow.v21_q, "v21_q/F");
    tFake->Branch("tim_q", &fRow.tim_q, "tim_q/F");
    tFake->Branch("ps0_q", &fRow.ps0_q, "ps0_q/F");
    tFake->Branch("ps1_q", &fRow.ps1_q, "ps1_q/F");
    tFake->Branch("calo_q", &fRow.calo_q, "calo_q/F");
    tFake->Branch("long_tracks", &fRow.long_tracks, "long_tracks/s");

    uint64_t nFilesOpened = 0, nZeroEntryFiles = 0, nTotal = 0, nLt0 = 0, nLt0TruthOk = 0;
    uint64_t nLtGe1 = 0, nLtGe1TruthOk = 0, nFakeRows = 0, localEntry = 0;
    const uint64_t shardPrefix = static_cast<uint64_t>(args.shardIndex) << 36;

    S228PhysReader rd;
    for (const auto& fpath : files) {
        if (args.maxEvents > 0 && static_cast<Long64_t>(nTotal) >= args.maxEvents) break;
        if (!rd.open(fpath, /*mcMode=*/true)) { ++nZeroEntryFiles; continue; }
        ++nFilesOpened;
        const int pathDsid = parseRunFromPath(fpath);

        for (Long64_t entry = 0; entry < rd.nEntries; ++entry, ++localEntry) {
            if (args.maxEvents > 0 && static_cast<Long64_t>(nTotal) >= args.maxEvents) break;
            ++nTotal;
            rd.brLongTracks.getEntry(entry);
            const int longTracks = rd.brLongTracks.asI32(0);

            const auto* vTPdg = rd.hasEventTruth ? rd.brTruthPdg.getEntry(entry) : nullptr;
            const bool truthOk = (vTPdg != nullptr && !vTPdg->empty());
            hBk->Fill(1.0);
            if (longTracks <= 0) {
                ++nLt0; hBk->Fill(2.0);
                if (truthOk) { ++nLt0TruthOk; hBk->Fill(3.0); }
            } else {
                ++nLtGe1; hBk->Fill(4.0);
                if (truthOk) { ++nLtGe1TruthOk; hBk->Fill(5.0); }
            }
            if (rd.hasTruthSt) hBk->Fill(6.0);
            if (rd.hasHitSet) hBk->Fill(7.0);
            if (rd.hasDownVeto) hBk->Fill(8.0);

            int muIdx = -1;
            double muPzGeV = kNaN, muPxGeV = kNaN, muPyGeV = kNaN;
            double muVx = kNaN, muVy = kNaN, muVz = kNaN;
            int muPdg = 0;
            std::array<double, 4> tStX{{kNaN, kNaN, kNaN, kNaN}}, tStY{{kNaN, kNaN, kNaN, kNaN}};
            if (truthOk) {
                const auto* vTPx = rd.brTruthPx.getEntry(entry);
                const auto* vTPy = rd.brTruthPy.getEntry(entry);
                const auto* vTPz = rd.brTruthPz.getEntry(entry);
                const auto* vVx  = rd.brTruthProdX.getEntry(entry);
                const auto* vVy  = rd.brTruthProdY.getEntry(entry);
                const auto* vVz  = rd.brTruthProdZ.getEntry(entry);
                double bestMuPz = -std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < vTPdg->size(); ++i) {
                    if (std::abs((*vTPdg)[i]) == 13 && vTPz && i < vTPz->size() &&
                        std::isfinite((*vTPz)[i]) && (*vTPz)[i] > bestMuPz) {
                        bestMuPz = (*vTPz)[i];
                        muIdx = static_cast<int>(i);
                    }
                }
                if (muIdx < 0) muIdx = 0;
                muPdg = (*vTPdg)[muIdx];
                if (vTPz && static_cast<size_t>(muIdx) < vTPz->size()) muPzGeV = (*vTPz)[muIdx] * 1e-3;
                if (vTPx && static_cast<size_t>(muIdx) < vTPx->size()) muPxGeV = (*vTPx)[muIdx] * 1e-3;
                if (vTPy && static_cast<size_t>(muIdx) < vTPy->size()) muPyGeV = (*vTPy)[muIdx] * 1e-3;
                if (vVx && static_cast<size_t>(muIdx) < vVx->size()) muVx = cleanExtrapCoord((*vVx)[muIdx]);
                if (vVy && static_cast<size_t>(muIdx) < vVy->size()) muVy = cleanExtrapCoord((*vVy)[muIdx]);
                if (vVz && static_cast<size_t>(muIdx) < vVz->size()) muVz = cleanExtrapCoord((*vVz)[muIdx]);
                if (rd.hasTruthSt) {
                    for (int s = 0; s < 4; ++s) {
                        const auto* sx = rd.brTruthStX[s].getEntry(entry);
                        const auto* sy = rd.brTruthStY[s].getEntry(entry);
                        const auto* sz = rd.brTruthStZ[s].getEntry(entry);
                        if (sx && sy && sz && static_cast<size_t>(muIdx) < sx->size() &&
                            static_cast<size_t>(muIdx) < sy->size() && static_cast<size_t>(muIdx) < sz->size()) {
                            const double zx = (*sz)[muIdx];
                            const double zExp = (s == 0) ? -1890.0 : kZStMm[s - 1];
                            if (std::isfinite(zx) && std::abs(zx - zExp) < 400.0) {
                                tStX[s] = cleanExtrapCoord((*sx)[muIdx]);
                                tStY[s] = cleanExtrapCoord((*sy)[muIdx]);
                            }
                        }
                    }
                }
            }

            bool passP4Wp0Cuts = false;
            if (longTracks >= 1) {
                uint32_t evRun = static_cast<uint32_t>(std::max(0, pathDsid));
                if (rd.brRun.bound()) {
                    rd.brRun.getEntry(entry);
                    const int rVal = rd.brRun.asI32(0);
                    if (rVal > 0) evRun = static_cast<uint32_t>(rVal);
                }

                const auto* vPz0 = rd.brPz0.getEntry(entry);
                const size_t nTrk = vPz0 ? vPz0->size() : 0;
                int leadIdx = -1;
                double bestPzMeV = -std::numeric_limits<double>::infinity();
                for (size_t k = 0; k < nTrk; ++k) {
                    if (std::isfinite((*vPz0)[k]) && (*vPz0)[k] > bestPzMeV) {
                        bestPzMeV = (*vPz0)[k]; leadIdx = static_cast<int>(k);
                    }
                }

                std::array<float, 12> qRaw, qFit;
                qRaw.fill(kNaNF); qFit.fill(kNaNF);
                for (int i = 0; i < 12; ++i) {
                    if (rd.brQRaw[i].bound()) { rd.brQRaw[i].getEntry(entry); qRaw[i] = rd.brQRaw[i].asFloat(kNaNF); }
                    if (rd.brQFit[i].bound()) { rd.brQFit[i].getEntry(entry); qFit[i] = rd.brQFit[i].asFloat(kNaNF); }
                }
                float caloQ = 0.0f; bool anyC = false;
                for (int c = 0; c < 4; ++c) {
                    if (rd.brCaloQRaw[c].bound()) {
                        rd.brCaloQRaw[c].getEntry(entry);
                        const float cq = rd.brCaloQRaw[c].asFloat(kNaNF);
                        if (std::isfinite(cq)) { caloQ += cq; anyC = true; }
                    }
                }
                if (!anyC) caloQ = kNaNF;

                std::array<uint16_t, 4> nCl{{0, 0, 0, 0}};
                for (int s = 0; s < 4; ++s) {
                    if (rd.brNCl[s].bound()) {
                        rd.brNCl[s].getEntry(entry);
                        nCl[s] = static_cast<uint16_t>(std::clamp(rd.brNCl[s].asI32(0), 0, 65535));
                    }
                }

                const auto* vP0 = rd.brP0.getEntry(entry);
                const auto* vPx0 = rd.brPx0.getEntry(entry);
                const auto* vPy0 = rd.brPy0.getEntry(entry);
                const auto* vPz1 = rd.brPz1.getEntry(entry);
                const auto* vP1 = rd.brP1.getEntry(entry);
                const auto* vZ0 = rd.brZ0.getEntry(entry);
                const auto* vZ1 = rd.brZ1.getEntry(entry);
                const auto* vNdof = rd.brNdof.getEntry(entry);
                const auto* vChi2 = rd.brChi2.getEntry(entry);
                const auto* vRMax = rd.brRMax.getEntry(entry);
                const auto* vXVn = rd.brXAtVn.getEntry(entry);
                const auto* vYVn = rd.brYAtVn.getEntry(entry);
                const auto* vXV2 = rd.brXAtV2.getEntry(entry);
                const auto* vYV2 = rd.brYAtV2.getEntry(entry);
                const auto* vYTrig = rd.brYAtTrig.getEntry(entry);
                const auto* vXMax = rd.brXAtMax.getEntry(entry);
                const auto* vYMax = rd.brYAtMax.getEntry(entry);
                const auto* vTxV2 = rd.brTxV2.getEntry(entry);
                const auto* vTxPs = rd.brTxPs.getEntry(entry);
                rd.brNLayers.getEntry(entry);
                if (rd.chargeIsDouble) rd.brChargeD.getEntry(entry); else rd.brChargeI.getEntry(entry);
                if (rd.hasHitSet) rd.brHitSet.getEntry(entry);
                for (int s = 0; s < 4; ++s) if (rd.brInSt[s].bound()) rd.brInSt[s].getEntry(entry);

                const auto* vHr = rd.hasTrackTruth ? rd.brTrkHitRatio.getEntry(entry) : nullptr;
                const auto* vTkPdg = rd.hasTrackTruth ? rd.brTrkTPdg.getEntry(entry) : nullptr;
                const auto* vTkBc = rd.hasTrackTruth ? rd.brTrkTBc.getEntry(entry) : nullptr;
                const auto* vTkPz = rd.hasTrackTruth ? rd.brTrkTPz.getEntry(entry) : nullptr;
                std::array<const std::vector<double>*, 4> vTkStX{}, vTkStY{};
                if (rd.hasTrackTruth) {
                    for (int s = 0; s < 4; ++s) {
                        vTkStX[s] = rd.brTrkStX[s].getEntry(entry);
                        vTkStY[s] = rd.brTrkStY[s].getEntry(entry);
                    }
                }
                const auto* vPartBc = rd.brPartBc.bound() ? rd.brPartBc.getEntry(entry) : nullptr;
                const auto* vPartMt = rd.brPartMatched.bound() ? rd.brPartMatched.getEntry(entry) : nullptr;
                int scBc = -1, scPdg = 0;
                if (rd.brTruthBcScalar.bound()) { rd.brTruthBcScalar.getEntry(entry); scBc = rd.brTruthBcScalar.asI32(-1); }
                if (rd.brTruthPdgScalar.bound()) { rd.brTruthPdgScalar.getEntry(entry); scPdg = rd.brTruthPdgScalar.asI32(0); }

                auto gD = [](const std::vector<double>* v, size_t k) -> double {
                    return (v && k < v->size()) ? (*v)[k] : kNaN;
                };
                const float timTop = qFit[8] + qFit[9], timBot = qFit[6] + qFit[7];
                const uint64_t uniqueEntry = shardPrefix | (localEntry & ((1ULL << 36) - 1ULL));

                for (size_t k = 0; k < nTrk; ++k) {
                    const double pz0 = gD(vPz0, k) * 1e-3;
                    const double px0 = gD(vPx0, k) * 1e-3;
                    const double py0 = gD(vPy0, k) * 1e-3;
                    const double rMax = cleanExtrapCoord(gD(vRMax, k));
                    const double xV2 = cleanExtrapCoord(gD(vXV2, k)), yV2 = cleanExtrapCoord(gD(vYV2, k));
                    const double xVn = cleanExtrapCoord(gD(vXVn, k)), yVn = cleanExtrapCoord(gD(vYVn, k));
                    const double yTr = cleanExtrapCoord(gD(vYTrig, k));
                    const double xMx = cleanExtrapCoord(gD(vXMax, k)), yMx = cleanExtrapCoord(gD(vYMax, k));
                    const double rIft = (std::isfinite(xV2) && std::isfinite(yV2)) ? std::hypot(xV2, yV2) : kNaN;
                    const double rVn  = (std::isfinite(xVn) && std::isfinite(yVn)) ? std::hypot(xVn, yVn) : kNaN;
                    const double thMrad = (std::isfinite(px0) && std::isfinite(py0) && pz0 > 0.0)
                        ? (std::atan2(std::hypot(px0, py0), pz0) * 1000.0) : kNaN;
                    const double phi = (std::isfinite(xMx) && std::isfinite(yMx)) ? std::atan2(yMx, xMx)
                                     : ((std::isfinite(xV2) && std::isfinite(yV2)) ? std::atan2(yV2, xV2) : kNaN);
                    const uint32_t nLay = static_cast<uint32_t>(rd.brNLayers.at(k, 0));
                    const double ndof = gD(vNdof, k), chi2 = gD(vChi2, k);
                    const double c2ndf = (std::isfinite(chi2) && std::isfinite(ndof) && ndof > 0.0) ? (chi2 / ndof) : kNaN;

                    if (static_cast<int>(k) == leadIdx) {
                        const bool scOk = (!rd.hasDownVeto) || (
                            std::isfinite(qFit[4]) && qFit[4] > 40.0f &&
                            std::isfinite(qFit[5]) && qFit[5] > 40.0f &&
                            hitsTimingPrd(yTr, timTop, timBot) &&
                            std::isfinite(qFit[10]) && qFit[10] > 2.5f &&
                            std::isfinite(qFit[11]) && qFit[11] > 2.5f);
                        passP4Wp0Cuts = scOk && (nLay >= 7) && std::isfinite(ndof) && (ndof >= 9.0) &&
                                        std::isfinite(c2ndf) && (c2ndf < 15.0) &&
                                        (pz0 > 100.0) && std::isfinite(rMax) && (rMax < 95.0) &&
                                        std::isfinite(rIft) && (rIft < 95.0) && std::isfinite(thMrad) && (thMrad < 25.0);
                    }

                    const bool highR = !std::isfinite(rMax) || (rMax >= 70.0);
                    float prescale = 1.0f;
                    if (!highR) {
                        const uint64_t key = (static_cast<uint64_t>(args.sampleId) << 48) ^
                                             (uniqueEntry << 8) ^ static_cast<uint64_t>(k);
                        if ((splitmix64(key) % 10ULL) != 0ULL) continue;
                        prescale = 10.0f;
                    }

                    const int tBc = (vTkBc && k < vTkBc->size()) ? (*vTkBc)[k] : scBc;
                    const int tPdg = (vTkPdg && k < vTkPdg->size()) ? (*vTkPdg)[k] : (scPdg != 0 ? scPdg : muPdg);
                    const double tPz = (vTkPz && k < vTkPz->size()) ? ((*vTkPz)[k] * 1e-3) : muPzGeV;
                    int pBc = scBc;
                    uint16_t matchedTrks = 0;
                    if (vPartBc && vPartMt) {
                        const size_t nP = std::min(vPartBc->size(), vPartMt->size());
                        for (size_t p = 0; p < nP; ++p) {
                            if ((*vPartBc)[p] == tBc && tBc > 0) {
                                pBc = (*vPartBc)[p];
                                matchedTrks = static_cast<uint16_t>(std::clamp((*vPartMt)[p], 0, 65535));
                                break;
                            }
                        }
                    }

                    fRow.sample_id = args.sampleId;
                    fRow.run = evRun;
                    fRow.entry = uniqueEntry;
                    fRow.trk_idx = static_cast<UChar_t>(std::min<size_t>(255, k));
                    fRow.is_lead = (static_cast<int>(k) == leadIdx);
                    fRow.weight = static_cast<Float_t>(args.weight);
                    fRow.prescale = prescale;
                    fRow.has_truth_st = rd.hasTruthSt;
                    fRow.has_hitset = rd.hasHitSet;
                    fRow.has_down_veto = rd.hasDownVeto;
                    fRow.truth_hit_ratio = static_cast<Float_t>(gD(vHr, k));
                    fRow.truth_bc = tBc; fRow.truth_part_bc = pBc;
                    fRow.truth_matched_trks = matchedTrks;
                    fRow.truth_pdg = tPdg;
                    fRow.truth_pz = static_cast<Float_t>(tPz);
                    fRow.truth_q = pdgToCharge(tPdg);
                    fRow.pz0 = static_cast<Float_t>(pz0);
                    fRow.pz1 = static_cast<Float_t>(gD(vPz1, k) * 1e-3);
                    fRow.p0 = static_cast<Float_t>(gD(vP0, k) * 1e-3);
                    fRow.p1 = static_cast<Float_t>(gD(vP1, k) * 1e-3);
                    fRow.r_max = static_cast<Float_t>(rMax);
                    fRow.r_ift = static_cast<Float_t>(rIft);
                    fRow.r_vn = static_cast<Float_t>(rVn);
                    fRow.theta = static_cast<Float_t>(thMrad);
                    fRow.phi = static_cast<Float_t>(phi);
                    fRow.tx_v2 = static_cast<Float_t>(cleanExtrapCoord(gD(vTxV2, k)));
                    fRow.tx_ps = static_cast<Float_t>(cleanExtrapCoord(gD(vTxPs, k)));
                    fRow.charge = rd.chargeAtLoaded(static_cast<int>(k));
                    fRow.n_layers = static_cast<UChar_t>(std::min<uint32_t>(255u, nLay));
                    fRow.ndof = static_cast<UChar_t>(std::isfinite(ndof) ? std::clamp(ndof, 0.0, 255.0) : 0.0);
                    fRow.chi2_ndf = static_cast<Float_t>(c2ndf);
                    fRow.hit_set = rd.hasHitSet ? static_cast<UInt_t>(rd.brHitSet.at(k, 0) & 0xFFFFFFFFULL) : 0u;
                    fRow.in_st0 = static_cast<UChar_t>(rd.brInSt[0].at(k, 0) != 0 ? 1 : 0);
                    fRow.in_st1 = static_cast<UChar_t>(rd.brInSt[1].at(k, 0) != 0 ? 1 : 0);
                    fRow.in_st2 = static_cast<UChar_t>(rd.brInSt[2].at(k, 0) != 0 ? 1 : 0);
                    fRow.in_st3 = static_cast<UChar_t>(rd.brInSt[3].at(k, 0) != 0 ? 1 : 0);
                    fRow.n_cl0 = nCl[0]; fRow.n_cl1 = nCl[1]; fRow.n_cl2 = nCl[2]; fRow.n_cl3 = nCl[3];
                    fRow.z0 = static_cast<Float_t>(cleanExtrapCoord(gD(vZ0, k)));
                    fRow.z1 = static_cast<Float_t>(cleanExtrapCoord(gD(vZ1, k)));
                    // P1-3: strictly use this track's own t_st* (never borrow primary muon or drop 0.0!)
                    auto pickSt = [&](int s, bool isX) -> Float_t {
                        const double tv = cleanExtrapCoord(gD(isX ? vTkStX[s] : vTkStY[s], k));
                        return std::isfinite(tv) ? static_cast<Float_t>(tv) : kNaNF;
                    };
                    fRow.x_st0 = pickSt(0, true);  fRow.y_st0 = pickSt(0, false);
                    fRow.x_st1 = pickSt(1, true);  fRow.y_st1 = pickSt(1, false);
                    fRow.x_st2 = pickSt(2, true);  fRow.y_st2 = pickSt(2, false);
                    fRow.x_st3 = pickSt(3, true);  fRow.y_st3 = pickSt(3, false);
                    fRow.q0_raw = qRaw[0]; fRow.q1_raw = qRaw[1];
                    fRow.v10_q = qFit[2]; fRow.v11_q = qFit[3];
                    fRow.v20_q = qFit[4]; fRow.v21_q = qFit[5];
                    fRow.tim_q = matchedTimingCharge(yTr, timTop, timBot);
                    fRow.ps0_q = qFit[10]; fRow.ps1_q = qFit[11];
                    fRow.calo_q = caloQ;
                    fRow.long_tracks = static_cast<UShort_t>(std::clamp(longTracks, 0, 65535));
                    tFake->Fill();
                    ++nFakeRows;
                }
            }

            // Fill strictly nested 4-factor h_eps4 histograms (P1-2: eps_reco <= 1.0 guaranteed!)
            if (truthOk && std::abs(muPdg) == 13 && std::isfinite(muPzGeV) && muPzGeV > 0.0) {
                const int qi = (muPdg == -13) ? 0 : 1;
                const double sx = std::isfinite(muPxGeV) ? (muPxGeV / muPzGeV) : 0.0;
                const double sy = std::isfinite(muPyGeV) ? (muPyGeV / muPzGeV) : 0.0;
                const double thMrad = std::atan(std::hypot(sx, sy)) * 1000.0;

                const double xVnT = (std::isfinite(muVx) && std::isfinite(muVz)) ? (muVx + sx * (kZVnMm - muVz)) : kNaN;
                const double yVnT = (std::isfinite(muVy) && std::isfinite(muVz)) ? (muVy + sy * (kZVnMm - muVz)) : kNaN;
                std::array<double, 3> xs{}, ys{}, rs{};
                bool allStValid = true;
                for (int s = 0; s < 3; ++s) {
                    if (std::isfinite(tStX[s + 1]) && std::isfinite(tStY[s + 1])) {
                        xs[s] = tStX[s + 1]; ys[s] = tStY[s + 1];
                    } else if (std::isfinite(muVx) && std::isfinite(muVy) && std::isfinite(muVz)) {
                        xs[s] = muVx + sx * (kZStMm[s] - muVz);
                        ys[s] = muVy + sy * (kZStMm[s] - muVz);
                    } else {
                        xs[s] = kNaN; ys[s] = kNaN; allStValid = false;
                    }
                    rs[s] = (std::isfinite(xs[s]) && std::isfinite(ys[s])) ? std::hypot(xs[s], ys[s]) : kNaN;
                }
                const double rTruth = allStValid ? std::max({rs[0], rs[1], rs[2]}) : kNaN;
                const double phiT = (std::isfinite(xs[0]) && std::isfinite(ys[0])) ? std::atan2(ys[0], xs[0]) : kNaN;

                const bool p1MissVn = std::isfinite(xVnT) && std::isfinite(yVnT) &&
                    (xVnT < kVnXL || xVnT > kVnXR || yVnT < kVnYB || yVnT > kVnYT);
                const bool exactStHitsOk = (!rd.hasTruthSt) ||
                    (std::isfinite(tStX[1]) && std::isfinite(tStX[2]) && std::isfinite(tStX[3]));
                const bool p2Circ = allStValid && exactStHitsOk && (rTruth < 100.0);
                const bool p2Oct  = allStValid && exactStHitsOk &&
                    inSctActiveWafer(xs[0], ys[0]) && inSctActiveWafer(xs[1], ys[1]) && inSctActiveWafer(xs[2], ys[2]);
                const bool ltGe1 = (longTracks >= 1);
                const bool p3Reco = p2Circ && ltGe1;
                const bool p3RecoOct = p2Oct && ltGe1;
                const bool p4Cuts = p3Reco && passP4Wp0Cuts;
                const bool p4CutsOct = p3RecoOct && passP4Wp0Cuts;

                const std::array<bool, kNStg> stPass = {{
                    true, p1MissVn, p2Circ, p2Oct, p3Reco, p3RecoOct, p4Cuts, p4CutsOct, ltGe1
                }};
                const int bR = findBin(rTruth, e4R.data(), 14);
                const int bP = findBin(muPzGeV, e4Pz.data(), 8);
                const int bT = findBin(thMrad, e4Th.data(), 6);
                for (int st = 0; st < kNStg; ++st) {
                    if (!stPass[st]) continue;
                    if (std::isfinite(rTruth)) {
                        if (std::isfinite(phiT)) hRPhi[st][qi]->Fill(rTruth, phiT, args.weight);
                        hRPz[st][qi]->Fill(rTruth, muPzGeV, args.weight);
                        hRTh[st][qi]->Fill(rTruth, thMrad, args.weight);
                    }
                    if (std::isfinite(xs[0]) && std::isfinite(ys[0])) {
                        hXYs1[st][qi]->Fill(xs[0], ys[0], args.weight);
                    }
                    if (bR >= 0 && bP >= 0 && bT >= 0) {
                        const int idx = (((st * 2 + qi) * 14 + bR) * 8 + bP) * 6 + bT;
                        hEps4d->Fill(idx, args.weight);
                    }
                }
            }
        }
        rd.close();
    }

    outFile->Write("", TObject::kOverwrite);
    outFile->Close();

    const double wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double fracTruthLt0 = (nLt0 > 0) ? (static_cast<double>(nLt0TruthOk) / static_cast<double>(nLt0)) : 1.0;
    json sj = {
        {"tool", "s228_phys_and_mc_extractor"},
        {"schema_version", kSchemaVersion},
        {"mode", "mc_phys_s228"},
        {"sample_group", sg},
        {"sample_id", args.sampleId},
        {"shard_index", args.shardIndex},
        {"n_input_files", files.size()},
        {"n_files_opened", nFilesOpened},
        {"n_zero_entry_files", nZeroEntryFiles},
        {"n_total", nTotal},
        {"n_lt0", nLt0},
        {"n_lt0_truth_ok", nLt0TruthOk},
        {"frac_truth_ok_given_lt0", fracTruthLt0},
        {"n_ltge1", nLtGe1},
        {"n_ltge1_truth_ok", nLtGe1TruthOk},
        {"n_mc_fake_rows", nFakeRows},
        {"wall_sec", wallSec},
        {"eps4_stages", kStg}
    };
    writeJsonFileStrict(args.summaryJson, sj);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const CliArgs args = parseArgs(argc, argv);
        if (args.selfTest) return runSelfTest();

        ScannerIo::configureOptimalXrootdIo();
        if (args.mode == "data2224_unblind") return runData2224Unblind(args);
        if (args.mode == "mc_phys_s228") return runMcPhysS228(args);
        throw std::runtime_error("Unsupported --mode '" + args.mode + "' (expected data2224_unblind or mc_phys_s228)");
    } catch (const std::exception& ex) {
        std::cerr << "[s228_phys_and_mc_extractor] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
