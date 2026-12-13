/**
 * Stage 225 WP1 — Full-Geometry Run3PhysicsVault Extractor
 * (`s225_vault_fullgeom_extractor.cxx`)
 *
 * Reads 100% of `ntuples/run3_physics_vault_v1/{data,fluka,genie,cosmic}`
 * (ZERO raw EOS PHYS scans!) on a single CPU core and produces compact
 * Tier-1 ROOT shards with:
 *   1. Exact Layer-1 fail-closed blinding firewall invoking untouched
 *      `TimingBlinding::isBlindedSRZoneB` with logical OR over BOTH
 *      `(rawQ, redQ)` and `(rawQ, -1.0f)` AND over BOTH `kMaskDownWithPS23`
 *      and `kMaskDownNoPS23` BEFORE any histogram fill or tree write.
 *   2. Cached `kExtPromptBothFits = 1u << 12` in `flags_ext` (strict 2-hit
 *      prompt-muon whitelist across both downstream fits and both rawQ/redQ).
 *   3. Exact Stage 223/224 region parity (`REG 1..8, 10` bit-identical for
 *      Data & FLUKA), widened MC `REG_RELAXED_SR_ONLY = 9`, plus
 *      `REG_CR_LOWPZ_OUTER = 11` and `REG_CR_HALO_VN = 12`.
 *   4. Full Contract-1 `s225_events` schema (superset of `s223_events` with
 *      8-plane track coordinates, `valid_pos_mask`, `lead_px0/py0`, individual
 *      Timing PMTs + `tim_q_offhem`, 2025-2026 `PS2/3 + Muon0/1 + VetoGm0/1`,
 *      and 4 compact GENIE `F7` scalars replacing raw `x_ml[62]`).
 *   5. 8 unprescaled pre-thinning `tomo_<period>/h_tomo_*` tomography
 *      histograms filled strictly after Layer-1/2/3 blinding on signal-free
 *      prompt muons (`S/B < 2e-8`) for Data and FLUKA.
 *
 * Strict IEEE-754 FP64/FP32 build (NO -ffast-math, LCG_109 gcc15):
 *   source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
 *   g++ -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math \
 *       -IAnalysisZipFramework/include $(root-config --cflags) \
 *       AnalysisZipFramework/s225_vault_fullgeom_extractor.cxx \
 *       AnalysisZipFramework/source/TimingCalibration.cxx \
 *       $(root-config --libs) -lpthread \
 *       -o build_s225/s225_vault_fullgeom_extractor
 */

#include "PhysicsVaultSchema.h"
#include "ScannerIoUtils.h"
#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"
#include "UnifiedConsumers.h"

#include <TDirectory.h>
#include <TFile.h>
#include <TH1.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TH3D.h>
#include <TKey.h>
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
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using json = nlohmann::json;
using TimingCalib::DownstreamMode;
using TimingCalib::TimingCalibrator;
using TimingCalib::TimingChannel;
using TimingCalib::kLhcClockPeriodNs;
using TimingCalib::kNumChannels;
using UnifiedTiming::DownstreamDiagnostics;
using UnifiedTiming::EventChargesAux;
using UnifiedTiming::FastGrid2D;
using UnifiedTiming::FastGrid3D;
using UnifiedTiming::FastHist1D;
using UnifiedTiming::FastHist2D;
using UnifiedTiming::RawInputArray;
using UnifiedTiming::TrackSummary;
using UnifiedTiming::TruthDenomRow;
using UnifiedTiming::VaultGenieEvent;
using UnifiedTiming::VaultPhysicsEvent;
using UnifiedTiming::VaultV1RunLedgerRow;
using UnifiedTiming::buildDownstreamDiagnostics;
using UnifiedTiming::canonicalPeriodForDataRun;
using UnifiedTiming::deterministicStdNormal;
using UnifiedTiming::deterministicUniform01;
using UnifiedTiming::kMaskDownA;
using UnifiedTiming::kMaskDownBNoPS23;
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
using UnifiedTiming::kVaultFlagPromptAnchor;
using UnifiedTiming::populateBlindStructFailClosed;

// Exact Stage 223 region IDs (1..8, 10 verbatim) + Stage 225 extensions (9 widened MC, 11, 12)
enum S225Region : int8_t {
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
};

// Exact T5 16-bit flags (matching ConsumerT4T5T6.cxx:1145-1160 verbatim)
constexpr uint16_t kFlagHasRedQ       = 1u << 0;
constexpr uint16_t kFlagPassPhysTrig  = 1u << 1;
constexpr uint16_t kFlagDownOk        = 1u << 2;
constexpr uint16_t kFlagDownAValid    = 1u << 3;
constexpr uint16_t kFlagDownBValid    = 1u << 4;
constexpr uint16_t kFlagDownAGE2      = 1u << 5;
constexpr uint16_t kFlagDownBGE2      = 1u << 6;
constexpr uint16_t kFlagVn0Valid      = 1u << 7;
constexpr uint16_t kFlagVn1Valid      = 1u << 8;
constexpr uint16_t kFlagZoneARed      = 1u << 9;
constexpr uint16_t kFlagZoneARaw      = 1u << 10;
constexpr uint16_t kFlagZoneAEra      = 1u << 11;
constexpr uint16_t kFlagVn0ActiveEra  = 1u << 12;
constexpr uint16_t kFlagVn1ActiveEra  = 1u << 13;
constexpr uint16_t kFlagPassLeadTrk   = 1u << 14;
constexpr uint16_t kFlagPassNominalSR = 1u << 15;

// Extended 16-bit diagnostic flags (bits 0..11 verbatim + bit 12 Stage 225 prompt-both-fits)
constexpr uint16_t kExtV2Sat            = 1u << 0;
constexpr uint16_t kExtUnwrapAnom       = 1u << 1;
constexpr uint16_t kExtSuspect16Ns      = 1u << 2;
constexpr uint16_t kExtPassesStGuard    = 1u << 3;
constexpr uint16_t kExtIsPromptSub      = 1u << 4;
constexpr uint16_t kExtDownOk5          = 1u << 5;
constexpr uint16_t kExtPassCaloNuClean  = 1u << 6;
constexpr uint16_t kExtPreTrimUnwrap    = 1u << 7;
constexpr uint16_t kExtSplitValid       = 1u << 8;
constexpr uint16_t kExtVn0ActRaw40      = 1u << 9;
constexpr uint16_t kExtVn1ActRaw40      = 1u << 10;
constexpr uint16_t kExtHasVetoGm        = 1u << 11;
constexpr uint16_t kExtPromptBothFits   = 1u << 12;

// Exact ConsumerT5 grid binnings (ConsumerT4T5T6.cxx:1107-1132)
constexpr int kNWCap = 4;
constexpr std::array<double, kNWCap> kWCaps = {{19.5, 16.0, 12.0, 10.0}};
constexpr std::array<const char*, kNWCap> kWCapNames = {{"w19p5", "w16p0", "w12p0", "w10p0"}};
constexpr std::array<double, 7> kRvnFineEdges = {{0.0, 60.0, 90.0, 105.0, 115.0, 120.0, 180.0}};
constexpr std::array<double, 6> kQFineEdges = {{0.0, 55.0, 130.0, 150.0, 180.0, 1e9}};
constexpr std::array<double, 67> kTEdges = {{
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
constexpr std::array<double, 82> kTEdgesExt = {{
    0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75,
    2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75,
    4.00, 4.25, 4.50, 4.75, 5.00, 5.25, 5.50, 5.75,
    6.00, 6.25, 6.50, 6.75, 7.00, 7.25, 7.50, 7.75,
    8.00, 8.50, 9.00, 9.50, 10.00, 10.50, 11.00, 11.50,
    12.00, 12.50, 13.00, 13.50, 14.00, 14.50, 15.00, 15.50,
    16.00, 16.50, 17.00, 17.50, 18.00, 18.50, 19.00, 19.50,
    20.00, 20.50, 21.00, 21.50, 22.00, 22.50, 23.00, 23.50,
    24.00, 24.50, 25.00,
    30.00, 35.00, 40.00, 45.00, 50.00, 55.00, 60.00, 65.00,
    70.00, 75.00, 80.00, 85.00, 90.00, 95.00, 100.00
}};
constexpr std::array<double, 29> kZEdges = {{
    2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75,
    4.00, 4.25, 4.50, 4.75, 5.00, 5.25, 5.50, 5.75,
    6.00, 6.25, 6.50, 6.75, 7.00, 7.25, 7.50, 7.75,
    8.00, 8.50, 9.00, 10.00, 12.00
}};

// Stage 225 unprescaled pre-thinning tomography histogram binnings
constexpr double kPi = 3.14159265358979323846;
constexpr std::array<double, 5> kTomoP0Edges = {{100.0, 200.0, 400.0, 1000.0, 1e6}};
constexpr std::array<double, 3> kTomoChargeEdges = {{-2.0, 0.0, 2.0}};
constexpr std::array<double, 4> kTomoNLayersEdges = {{6.5, 7.5, 8.5, 9.5}};
constexpr std::array<double, 8> kTomoRMaxBins = {{0.0, 50.0, 75.0, 95.0, 105.0, 115.0, 125.0, 135.0}};

std::vector<double> makeLinearEdges(int nBins, double lo, double hi) {
    std::vector<double> e(static_cast<size_t>(nBins + 1));
    const double step = (hi - lo) / static_cast<double>(nBins);
    for (int i = 0; i <= nBins; ++i) {
        e[static_cast<size_t>(i)] = lo + step * static_cast<double>(i);
    }
    e.back() = hi;
    return e;
}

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

float computeRfCombDist(double dt) noexcept {
    if (!std::isfinite(dt)) return kNaNF;
    double best = std::numeric_limits<double>::infinity();
    for (int k = 1; k <= 4; ++k) {
        const double d = std::abs(dt - kLhcClockPeriodNs * static_cast<double>(k));
        if (d < best) best = d;
    }
    return static_cast<float>(best);
}

float computeBcidPhase(double dt) noexcept {
    if (!std::isfinite(dt)) return kNaNF;
    double ph = std::fmod(dt, kLhcClockPeriodNs);
    if (ph < 0.0) ph += kLhcClockPeriodNs;
    return static_cast<float>(ph);
}

float safeDiffF(float a, float b) noexcept {
    return (std::isfinite(a) && std::isfinite(b)) ? (a - b) : kNaNF;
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

struct ManifestMeta {
    std::unordered_set<int> brokenPsP0013Runs;
    std::unordered_set<int> deadVetoNuHvRuns = {20667, 20668, 20675, 20677};
    std::unordered_set<int> vetoGmActiveRuns;
};

ManifestMeta loadManifestMeta(const std::string& path) {
    ManifestMeta m;
    if (path.empty() || !std::filesystem::exists(path)) return m;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open manifest JSON: " + path);
    }
    const json j = json::parse(ifs);
    if (j.contains("runs")) {
        for (auto it = j.at("runs").begin(); it != j.at("runs").end(); ++it) {
            const int r = std::stoi(it.key());
            const auto& v = it.value();
            if (v.value("broken_ps_p0013", false)) m.brokenPsP0013Runs.insert(r);
            if (v.value("dead_vetonu_hv", false)) m.deadVetoNuHvRuns.insert(r);
            if (v.value("vetogm_active", false)) m.vetoGmActiveRuns.insert(r);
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

// Per-run merged V1 ledger + exact T5/NoRedQ denominators
struct MergedRunLedger {
    bool initialized{false};
    VaultV1RunLedgerRow v1{};
    ULong64_t n_blinded_extractor{0};
    ULong64_t n_sr_zonea_red30{0};
    ULong64_t n_sr_zonea_raw40{0};
    ULong64_t n_sr_zonea_era{0};
    ULong64_t n_sr_prompt_2hit_u1p0{0};
    ULong64_t n_sr_prompt_2hit_dt1p0{0};
    ULong64_t n_sr_1hit0_era{0};
    ULong64_t n_sr_1hit1_era{0};
    ULong64_t n_sr_1hit0_raw40{0};
    ULong64_t n_sr_1hit1_raw40{0};
    ULong64_t n_geom_all{0};
    ULong64_t n_geom_zonea_era{0};
    ULong64_t n_geom_zonea_raw40{0};
    ULong64_t n_geom_prompt_2hit_u1p0{0};
    ULong64_t n_geom_prompt_2hit_dt1p0{0};
    ULong64_t n_edge_vn_all{0};
    ULong64_t n_edge_vn_zonea_era{0};
    ULong64_t n_edge_vn_zoneb_era{0};
    ULong64_t n_edge_vn_zonea_raw40{0};
    ULong64_t n_edge_vn_zoneb_raw40{0};

    void mergeV1(const VaultV1RunLedgerRow& o) {
        if (!initialized) {
            initialized = true;
            v1 = o;
            return;
        }
        v1.has_veto11 = std::max(v1.has_veto11, o.has_veto11);
        v1.has_ps23 = std::max(v1.has_ps23, o.has_ps23);
        v1.has_muon = std::max(v1.has_muon, o.has_muon);
        v1.has_reduced_charge = std::max(v1.has_reduced_charge, o.has_reduced_charge);
        v1.effective_has_reduced_charge = std::max(v1.effective_has_reduced_charge, o.effective_has_reduced_charge);
        v1.has_vetogm = std::max(v1.has_vetogm, o.has_vetogm);
        v1.broken_ps_p0013 = std::max(v1.broken_ps_p0013, o.broken_ps_p0013);
        v1.dead_vetonu_hv = std::max(v1.dead_vetonu_hv, o.dead_vetonu_hv);
        v1.n_total += o.n_total;
        v1.n_grl_fail += o.n_grl_fail;
        v1.n_no_offsets += o.n_no_offsets;
        v1.n_colliding += o.n_colliding;
        v1.n_non_colliding += o.n_non_colliding;
        v1.n_colliding_phys_trig += o.n_colliding_phys_trig;
        v1.n_beam1 += o.n_beam1;
        v1.n_beam1_phys_trig += o.n_beam1_phys_trig;
        v1.n_unpaired += o.n_unpaired;
        v1.n_unpaired_phys_trig += o.n_unpaired_phys_trig;
        v1.n_empty += o.n_empty;
        v1.n_empty_phys_trig += o.n_empty_phys_trig;
        v1.n_long_trk_coll_trig += o.n_long_trk_coll_trig;
        v1.n_trig_bit8 += o.n_trig_bit8;
        v1.n_trig_bit16 += o.n_trig_bit16;
        v1.n_trig_bit32 += o.n_trig_bit32;
        v1.n_trig_bit64 += o.n_trig_bit64;
        v1.n_acc_denom_noncoll += o.n_acc_denom_noncoll;
        v1.n_acc_denom_beam1 += o.n_acc_denom_beam1;
        v1.n_acc_denom_unpaired += o.n_acc_denom_unpaired;
        v1.n_acc_denom_empty += o.n_acc_denom_empty;
        v1.n_acc_vn0_q30 += o.n_acc_vn0_q30;
        v1.n_acc_vn1_q30 += o.n_acc_vn1_q30;
        v1.n_acc_vnboth_q30 += o.n_acc_vnboth_q30;
        v1.n_acc_vn0_q40 += o.n_acc_vn0_q40;
        v1.n_acc_vn1_q40 += o.n_acc_vn1_q40;
        v1.n_acc_vn0_delayed_t1 += o.n_acc_vn0_delayed_t1;
        v1.n_acc_vn1_delayed_t1 += o.n_acc_vn1_delayed_t1;
        v1.n_blinded_sr_zoneb += o.n_blinded_sr_zoneb;
        v1.n_fid_box += o.n_fid_box;
        v1.n_fid_lead += o.n_fid_lead;
        v1.ca_sum += o.ca_sum;
        v1.ca_sum2 += o.ca_sum2;
        v1.ca_cnt += o.ca_cnt;
        if (o.fill_mode_cnt > v1.fill_mode_cnt) {
            v1.fill_mode = o.fill_mode;
            v1.fill_mode_cnt = o.fill_mode_cnt;
        }
        if (v1.period.empty() && !o.period.empty()) v1.period = o.period;
        if (v1.fill_hist.empty() && !o.fill_hist.empty()) v1.fill_hist = o.fill_hist;
    }
};

// Exact unprescaled ABCD 2D/3D histograms for BOTH red30 (q>=30) and raw40 (q>=40)
struct PeriodAbcdGrids {
    bool initialized{false};
    std::string period;
    std::array<FastGrid2D, kNWCap> denSrU, denSrDt, denGeomU, denGeomDt;
    std::array<FastGrid3D, kNWCap> tailGeomU0Pos, tailGeomU1Pos, tailGeomDt0Pos, tailGeomDt1Pos;
    std::array<FastGrid3D, kNWCap> tailGeomZu0Pos, tailGeomZu1Pos;
    std::array<FastGrid3D, kNWCap> tailSrU0Neg, tailSrU1Neg, tailSrDt0Neg, tailSrDt1Neg;
    std::array<FastGrid3D, kNWCap> tailSrZu0Neg, tailSrZu1Neg;
    std::array<FastGrid2D, kNWCap> raw40DenSrU, raw40DenSrDt, raw40DenGeomU, raw40DenGeomDt;
    std::array<FastGrid3D, kNWCap> raw40TailGeomU0Pos, raw40TailGeomU1Pos, raw40TailGeomDt0Pos, raw40TailGeomDt1Pos;
    std::array<FastGrid3D, kNWCap> raw40TailGeomZu0Pos, raw40TailGeomZu1Pos;
    std::array<FastGrid3D, kNWCap> raw40TailSrU0Neg, raw40TailSrU1Neg, raw40TailSrDt0Neg, raw40TailSrDt1Neg;
    std::array<FastGrid3D, kNWCap> raw40TailSrZu0Neg, raw40TailSrZu1Neg;

    void init(const std::string& p) {
        if (initialized) return;
        initialized = true;
        period = p;
        std::vector<double> rvnE(kRvnFineEdges.begin(), kRvnFineEdges.end());
        std::vector<double> qE(kQFineEdges.begin(), kQFineEdges.end());
        std::vector<double> tE(kTEdges.begin(), kTEdges.end());
        std::vector<double> tEExt(kTEdgesExt.begin(), kTEdgesExt.end());
        std::vector<double> zE(kZEdges.begin(), kZEdges.end());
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

            raw40DenSrU[wi].init(rvnE, qE);
            raw40DenSrDt[wi].init(rvnE, qE);
            raw40DenGeomU[wi].init(rvnE, qE);
            raw40DenGeomDt[wi].init(rvnE, qE);
            raw40TailGeomU0Pos[wi].init(rvnE, qE, tEExt);
            raw40TailGeomU1Pos[wi].init(rvnE, qE, tEExt);
            raw40TailGeomDt0Pos[wi].init(rvnE, qE, tEExt);
            raw40TailGeomDt1Pos[wi].init(rvnE, qE, tEExt);
            raw40TailGeomZu0Pos[wi].init(rvnE, qE, zE);
            raw40TailGeomZu1Pos[wi].init(rvnE, qE, zE);
            raw40TailSrU0Neg[wi].init(rvnE, qE, tEExt);
            raw40TailSrU1Neg[wi].init(rvnE, qE, tEExt);
            raw40TailSrDt0Neg[wi].init(rvnE, qE, tEExt);
            raw40TailSrDt1Neg[wi].init(rvnE, qE, tEExt);
            raw40TailSrZu0Neg[wi].init(rvnE, qE, zE);
            raw40TailSrZu1Neg[wi].init(rvnE, qE, zE);
        }
    }
};

struct PeriodB5Grids {
    bool initialized{false};
    std::array<FastGrid2D, kNWCap> accBeam1Vn0, accBeam1Vn1, accEmpUnpVn0, accEmpUnpVn1;

    void init() {
        if (initialized) return;
        initialized = true;
        std::vector<double> tE(kTEdges.begin(), kTEdges.end());
        std::vector<double> qE(kQFineEdges.begin(), kQFineEdges.end());
        for (int wi = 0; wi < kNWCap; ++wi) {
            accBeam1Vn0[wi].init(tE, qE);
            accBeam1Vn1[wi].init(tE, qE);
            accEmpUnpVn0[wi].init(tE, qE);
            accEmpUnpVn1[wi].init(tE, qE);
        }
    }
};

// Stage 225 unprescaled pre-thinning tomography histograms (per period, Data & FLUKA only)
struct PeriodTomoHists {
    bool initialized{false};
    std::string period;

    // 1. h_tomo_ift_oct_r (& _w2): 8 octants [-pi, pi] x 140 r_ift bins [0, 140] mm
    FastHist2D iftOctR;
    FastHist2D iftOctRW2;
    // 2. h_tomo_ift_xy: 120x120 in [-150, +150] mm
    FastHist2D iftXy;
    // 3. h_tomo_tim_split_y: 200 y_trig bins [-50, +50] mm x 2 cols [sum(tim_top), sum(tim_top+tim_bot)]
    FastHist2D timSplitY;
    // 4. h_tomo_rmax_halbach: 140 r_max bins [0,140] x 4 p0 bins x 2 charges {-1,+1}
    FastGrid3D rmaxHalbach;
    // 5. h_tomo_vn_oct_r_pass & _tot (& _pass_w2, _tot_w2): 8 octants [-pi, pi] x 180 r_vn bins [0, 180] mm
    FastHist2D vnOctRPass;
    FastHist2D vnOctRTot;
    FastHist2D vnOctRPassW2;
    FastHist2D vnOctRTotW2;
    // 6. h_tomo_nlayers_r_p: 3 n_layers {7,8,9} x 7 r_max bins x 4 p0 bins
    FastGrid3D nlayersRP;
    // 7. h_tomo_q_asymm_invp: 2 charges {-1,+1} x 8 1/p0 bins [0, 0.01] x 8 additive moment slices:
    //    0: sum_w, 1: sum_w*y_ift, 2: sum_w*y_vn, 3: sum_w*(y_ps0-y_ift),
    //    4: sum_w*y_ift^2, 5: sum_w*y_vn^2, 6: sum_w*(y_ps0-y_ift)^2, 7: sum_w2
    FastGrid3D qAsymmInvP;
    // 8. h_tomo_bridge_2526: 12 tag-and-probe counter bins for 2025/2026 PS2/3+Muon0/1 bridge & p0013 audit
    //    0: lowpz_tag_all, 1: lowpz_tag_probe_nom, 2: lowpz_tag_probe_eff,
    //    3: lowpz_tag_v2, 4: lowpz_tag_tim, 5: lowpz_tag_ps_eff,
    //    6: hipz_tag_all, 7: hipz_tag_probe_nom, 8: hipz_tag_probe_eff,
    //    9: p0013_tag_all, 10: p0013_tag_probe_nom, 11: p0013_tag_probe_eff
    FastHist1D bridge2526;

    void init(const std::string& p) {
        if (initialized) return;
        initialized = true;
        period = p;
        iftOctR.init(8, -kPi, kPi, 140, 0.0, 140.0);
        iftOctRW2.init(8, -kPi, kPi, 140, 0.0, 140.0);
        iftXy.init(120, -150.0, 150.0, 120, -150.0, 150.0);
        timSplitY.init(200, -50.0, 50.0, 2, 0.0, 2.0);
        rmaxHalbach.init(
            makeLinearEdges(140, 0.0, 140.0),
            std::vector<double>(kTomoP0Edges.begin(), kTomoP0Edges.end()),
            std::vector<double>(kTomoChargeEdges.begin(), kTomoChargeEdges.end()));
        vnOctRPass.init(8, -kPi, kPi, 180, 0.0, 180.0);
        vnOctRTot.init(8, -kPi, kPi, 180, 0.0, 180.0);
        vnOctRPassW2.init(8, -kPi, kPi, 180, 0.0, 180.0);
        vnOctRTotW2.init(8, -kPi, kPi, 180, 0.0, 180.0);
        nlayersRP.init(
            std::vector<double>(kTomoNLayersEdges.begin(), kTomoNLayersEdges.end()),
            std::vector<double>(kTomoRMaxBins.begin(), kTomoRMaxBins.end()),
            std::vector<double>(kTomoP0Edges.begin(), kTomoP0Edges.end()));
        qAsymmInvP.init(
            std::vector<double>(kTomoChargeEdges.begin(), kTomoChargeEdges.end()),
            makeLinearEdges(8, 0.0, 0.01),
            makeLinearEdges(8, 0.0, 8.0));
        bridge2526.init(12, 0.0, 12.0);
    }
};

// Full Contract-1 output row for s225_events TTree (100% superset of s223_events minus raw x_ml[62])
struct S225EventRow {
    // Meta & Region
    Int_t run{0};
    Long64_t eventID{0};
    Char_t period_id{-1};
    Char_t sample_id{0};
    Char_t region{0};
    Float_t vault_weight{1.0f};
    UShort_t flags{0};
    UShort_t flags_ext{0};
    Bool_t is_dead_vn_run{false};
    Bool_t is_prompt_sub{false};
    Bool_t v2_sat{false};
    Bool_t unwrap_anom{false};
    Bool_t suspect_16ns{false};
    Bool_t passes_station_guard{false};

    // Timing & ABCD Axes
    Float_t dt0{kNaNF}, dt1{kNaNF};
    Float_t sig_dt0{kNaNF}, sig_dt1{kNaNF};
    Float_t pull0{kNaNF}, pull1{kNaNF};
    Float_t u0{kNaNF}, u1{kNaNF};
    Float_t zu0{kNaNF}, zu1{kNaNF};
    Float_t dt_comb{kNaNF}, z_comb{kNaNF}, dt10{kNaNF}, dchi2_back{kNaNF};
    Float_t dt_comb_raw40{kNaNF}, z_comb_raw40{kNaNF}, dchi2_back_raw40{kNaNF};
    Float_t t0_down{kNaNF}, sig_t0_down{kNaNF}, chi2_ndof_down{kNaNF};
    Char_t n_down_used{0}, n_down_stations{0};
    Float_t trim_shift_ns{kNaNF}, max_station_spread{kNaNF};
    Float_t split_station_dt{kNaNF}, split_station_pull{kNaNF};
    Float_t r_lr_tim{kNaNF};
    Float_t dt0_unsm{kNaNF}, dt1_unsm{kNaNF};
    Float_t t_tw0_no2d{kNaNF}, t_tw1_no2d{kNaNF};

    // RF Harmonic Comb
    Float_t rf_comb_dist0{kNaNF}, rf_comb_dist1{kNaNF};
    Float_t bcid_phase0{kNaNF}, bcid_phase1{kNaNF};

    // VetoNu Charges & Width
    Float_t q0_raw{kNaNF}, q1_raw{kNaNF};
    Float_t q0_red{-1.0f}, q1_red{-1.0f};
    Float_t w0{kNaNF}, w1{kNaNF};
    Int_t vn0_status{-1}, vn1_status{-1};
    Bool_t vn0_sat{false}, vn1_sat{false};

    // Vault-Native Downstream Pileup (q_raw - q_fit)
    Float_t dq_pileup_v20{kNaNF};
    Float_t dq_pileup_v21{kNaNF};
    Float_t dq_pileup_tim_bot{kNaNF};
    Float_t dq_pileup_tim_top{kNaNF};
    Float_t dq_pileup_ps0{kNaNF};
    Float_t dq_pileup_ps1{kNaNF};

    // Downstream Hadronic Shower & Track Features
    Float_t v10_q_raw{kNaNF}, v11_q_raw{kNaNF};
    Int_t v10_st{-1}, v11_st{-1};
    Float_t v20_q_raw{kNaNF}, v21_q_raw{kNaNF};
    Float_t v20_q_fit{kNaNF}, v21_q_fit{kNaNF};
    Float_t ps0_q_raw{kNaNF}, ps1_q_raw{kNaNF};
    Float_t ps0_q_eff{kNaNF}, ps1_q_eff{kNaNF};
    Float_t tim_q_match{kNaNF};
    Int_t long_tracks{0};
    Float_t lead_pz0_gev{kNaNF}, lead_p0_gev{kNaNF}, lead_q{kNaNF};
    Float_t lead_chi2_ndf{kNaNF};
    Char_t lead_n_layers{0};
    Float_t lead_ndof{kNaNF};

    // Legacy Geometry
    Float_t trk_x_vn{kNaNF}, trk_y_vn{kNaNF};
    Float_t x_v1{kNaNF}, y_v1{kNaNF};
    Float_t r_max{kNaNF}, r_ift{kNaNF}, r_vn{kNaNF};
    Float_t theta_mrad{kNaNF}, crossing_angle{kNaNF};

    // Stage 225 Full-Geometry Contract-1 Additions:
    // 1) 8-Plane Track Coordinates (planes 2..7) + valid_pos_mask
    UChar_t valid_pos_mask{0};
    Float_t trk_x_ift{kNaNF}, trk_y_ift{kNaNF};
    Float_t trk_x_trig{kNaNF}, trk_y_trig{kNaNF};
    Float_t trk_x_ps0{kNaNF}, trk_y_ps0{kNaNF};
    Float_t trk_x_ps1{kNaNF}, trk_y_ps1{kNaNF};
    Float_t trk_x_mu0{kNaNF}, trk_y_mu0{kNaNF};
    Float_t trk_x_mu1{kNaNF}, trk_y_mu1{kNaNF};

    // 2) 3D Initial Momentum
    Float_t lead_px0_gev{kNaNF}, lead_py0_gev{kNaNF};

    // 3) Individual Timing PMTs & Off-Hemisphere Shower Tag
    Float_t tim_bot_q_fit{kNaNF}, tim_top_q_fit{kNaNF};
    Float_t tim0_q_raw{kNaNF}, tim1_q_raw{kNaNF}, tim2_q_raw{kNaNF}, tim3_q_raw{kNaNF};
    Float_t tim_q_offhem{kNaNF};

    // 4) 2025-2026 Upgrade Channels (PS2/3, Muon0/1, VetoGm0/1)
    Float_t ps2_q_raw{kNaNF}, ps3_q_raw{kNaNF};
    Float_t mu0_q_raw{kNaNF}, mu1_q_raw{kNaNF};
    Float_t gm0_q_raw{kNaNF}, gm1_q_raw{kNaNF};
    Int_t gm0_status{-1}, gm1_status{-1};
    Float_t gm0_dt{kNaNF}, gm1_dt{kNaNF};

    // GENIE Truth & 30-Bin Unfolding Columns + 4 Compact F7 Scalars (GENIE only)
    Char_t genie_class{0}, in_lead_block{0}, primary_valid{0}, confirmed{0};
    Short_t truth_pdg{0}, truth_bin30_m12{-1}, truth_bin30_p12{-1};
    Float_t incoming_px_mev{kNaNF}, incoming_py_mev{kNaNF}, incoming_pz_mev{kNaNF};
    Float_t truth_E_gev{kNaNF}, truth_pz_mu_gev{kNaNF}, truth_y_inel{kNaNF};
    Float_t truth_x_mm{kNaNF}, truth_y_mm{kNaNF}, truth_z_mm{kNaNF}, truth_r_mm{kNaNF};
    Float_t z_misalign{kNaNF};
    Char_t has_x_ml{0};
    Float_t f7_calo_e_tot_gev{kNaNF};
    Float_t f7_n_clusters_tot{kNaNF};
    Float_t f7_z_at_max_r_mm{kNaNF};
};

void attachS225EventBranches(TTree* t, S225EventRow& r, bool isGenie) {
    t->Branch("run", &r.run, "run/I");
    t->Branch("eventID", &r.eventID, "eventID/L");
    t->Branch("period_id", &r.period_id, "period_id/B");
    t->Branch("sample_id", &r.sample_id, "sample_id/B");
    t->Branch("region", &r.region, "region/B");
    t->Branch("vault_weight", &r.vault_weight, "vault_weight/F");
    t->Branch("flags", &r.flags, "flags/s");
    t->Branch("flags_ext", &r.flags_ext, "flags_ext/s");
    t->Branch("is_dead_vn_run", &r.is_dead_vn_run, "is_dead_vn_run/O");
    t->Branch("is_prompt_sub", &r.is_prompt_sub, "is_prompt_sub/O");
    t->Branch("v2_sat", &r.v2_sat, "v2_sat/O");
    t->Branch("unwrap_anom", &r.unwrap_anom, "unwrap_anom/O");
    t->Branch("suspect_16ns", &r.suspect_16ns, "suspect_16ns/O");
    t->Branch("passes_station_guard", &r.passes_station_guard, "passes_station_guard/O");

    t->Branch("dt0", &r.dt0, "dt0/F");
    t->Branch("dt1", &r.dt1, "dt1/F");
    t->Branch("sig_dt0", &r.sig_dt0, "sig_dt0/F");
    t->Branch("sig_dt1", &r.sig_dt1, "sig_dt1/F");
    t->Branch("pull0", &r.pull0, "pull0/F");
    t->Branch("pull1", &r.pull1, "pull1/F");
    t->Branch("u0", &r.u0, "u0/F");
    t->Branch("u1", &r.u1, "u1/F");
    t->Branch("zu0", &r.zu0, "zu0/F");
    t->Branch("zu1", &r.zu1, "zu1/F");
    t->Branch("dt_comb", &r.dt_comb, "dt_comb/F");
    t->Branch("z_comb", &r.z_comb, "z_comb/F");
    t->Branch("dt10", &r.dt10, "dt10/F");
    t->Branch("dchi2_back", &r.dchi2_back, "dchi2_back/F");
    t->Branch("dt_comb_raw40", &r.dt_comb_raw40, "dt_comb_raw40/F");
    t->Branch("z_comb_raw40", &r.z_comb_raw40, "z_comb_raw40/F");
    t->Branch("dchi2_back_raw40", &r.dchi2_back_raw40, "dchi2_back_raw40/F");
    t->Branch("t0_down", &r.t0_down, "t0_down/F");
    t->Branch("sig_t0_down", &r.sig_t0_down, "sig_t0_down/F");
    t->Branch("chi2_ndof_down", &r.chi2_ndof_down, "chi2_ndof_down/F");
    t->Branch("n_down_used", &r.n_down_used, "n_down_used/B");
    t->Branch("n_down_stations", &r.n_down_stations, "n_down_stations/B");
    t->Branch("trim_shift_ns", &r.trim_shift_ns, "trim_shift_ns/F");
    t->Branch("max_station_spread", &r.max_station_spread, "max_station_spread/F");
    t->Branch("split_station_dt", &r.split_station_dt, "split_station_dt/F");
    t->Branch("split_station_pull", &r.split_station_pull, "split_station_pull/F");
    t->Branch("r_lr_tim", &r.r_lr_tim, "r_lr_tim/F");
    t->Branch("dt0_unsm", &r.dt0_unsm, "dt0_unsm/F");
    t->Branch("dt1_unsm", &r.dt1_unsm, "dt1_unsm/F");
    t->Branch("t_tw0_no2d", &r.t_tw0_no2d, "t_tw0_no2d/F");
    t->Branch("t_tw1_no2d", &r.t_tw1_no2d, "t_tw1_no2d/F");

    t->Branch("rf_comb_dist0", &r.rf_comb_dist0, "rf_comb_dist0/F");
    t->Branch("rf_comb_dist1", &r.rf_comb_dist1, "rf_comb_dist1/F");
    t->Branch("bcid_phase0", &r.bcid_phase0, "bcid_phase0/F");
    t->Branch("bcid_phase1", &r.bcid_phase1, "bcid_phase1/F");

    t->Branch("q0_raw", &r.q0_raw, "q0_raw/F");
    t->Branch("q1_raw", &r.q1_raw, "q1_raw/F");
    t->Branch("q0_red", &r.q0_red, "q0_red/F");
    t->Branch("q1_red", &r.q1_red, "q1_red/F");
    t->Branch("w0", &r.w0, "w0/F");
    t->Branch("w1", &r.w1, "w1/F");
    t->Branch("vn0_status", &r.vn0_status, "vn0_status/I");
    t->Branch("vn1_status", &r.vn1_status, "vn1_status/I");
    t->Branch("vn0_sat", &r.vn0_sat, "vn0_sat/O");
    t->Branch("vn1_sat", &r.vn1_sat, "vn1_sat/O");

    t->Branch("dq_pileup_v20", &r.dq_pileup_v20, "dq_pileup_v20/F");
    t->Branch("dq_pileup_v21", &r.dq_pileup_v21, "dq_pileup_v21/F");
    t->Branch("dq_pileup_tim_bot", &r.dq_pileup_tim_bot, "dq_pileup_tim_bot/F");
    t->Branch("dq_pileup_tim_top", &r.dq_pileup_tim_top, "dq_pileup_tim_top/F");
    t->Branch("dq_pileup_ps0", &r.dq_pileup_ps0, "dq_pileup_ps0/F");
    t->Branch("dq_pileup_ps1", &r.dq_pileup_ps1, "dq_pileup_ps1/F");

    t->Branch("v10_q_raw", &r.v10_q_raw, "v10_q_raw/F");
    t->Branch("v11_q_raw", &r.v11_q_raw, "v11_q_raw/F");
    t->Branch("v10_st", &r.v10_st, "v10_st/I");
    t->Branch("v11_st", &r.v11_st, "v11_st/I");
    t->Branch("v20_q_raw", &r.v20_q_raw, "v20_q_raw/F");
    t->Branch("v21_q_raw", &r.v21_q_raw, "v21_q_raw/F");
    t->Branch("v20_q_fit", &r.v20_q_fit, "v20_q_fit/F");
    t->Branch("v21_q_fit", &r.v21_q_fit, "v21_q_fit/F");
    t->Branch("ps0_q_raw", &r.ps0_q_raw, "ps0_q_raw/F");
    t->Branch("ps1_q_raw", &r.ps1_q_raw, "ps1_q_raw/F");
    t->Branch("ps0_q_eff", &r.ps0_q_eff, "ps0_q_eff/F");
    t->Branch("ps1_q_eff", &r.ps1_q_eff, "ps1_q_eff/F");
    t->Branch("tim_q_match", &r.tim_q_match, "tim_q_match/F");
    t->Branch("long_tracks", &r.long_tracks, "long_tracks/I");
    t->Branch("lead_pz0_gev", &r.lead_pz0_gev, "lead_pz0_gev/F");
    t->Branch("lead_p0_gev", &r.lead_p0_gev, "lead_p0_gev/F");
    t->Branch("lead_q", &r.lead_q, "lead_q/F");
    t->Branch("lead_chi2_ndf", &r.lead_chi2_ndf, "lead_chi2_ndf/F");
    t->Branch("lead_n_layers", &r.lead_n_layers, "lead_n_layers/B");
    t->Branch("lead_ndof", &r.lead_ndof, "lead_ndof/F");

    t->Branch("trk_x_vn", &r.trk_x_vn, "trk_x_vn/F");
    t->Branch("trk_y_vn", &r.trk_y_vn, "trk_y_vn/F");
    t->Branch("x_v1", &r.x_v1, "x_v1/F");
    t->Branch("y_v1", &r.y_v1, "y_v1/F");
    t->Branch("r_max", &r.r_max, "r_max/F");
    t->Branch("r_ift", &r.r_ift, "r_ift/F");
    t->Branch("r_vn", &r.r_vn, "r_vn/F");
    t->Branch("theta_mrad", &r.theta_mrad, "theta_mrad/F");
    t->Branch("crossing_angle", &r.crossing_angle, "crossing_angle/F");

    // Stage 225 Contract-1 additions
    t->Branch("valid_pos_mask", &r.valid_pos_mask, "valid_pos_mask/b");
    t->Branch("trk_x_ift", &r.trk_x_ift, "trk_x_ift/F");
    t->Branch("trk_y_ift", &r.trk_y_ift, "trk_y_ift/F");
    t->Branch("trk_x_trig", &r.trk_x_trig, "trk_x_trig/F");
    t->Branch("trk_y_trig", &r.trk_y_trig, "trk_y_trig/F");
    t->Branch("trk_x_ps0", &r.trk_x_ps0, "trk_x_ps0/F");
    t->Branch("trk_y_ps0", &r.trk_y_ps0, "trk_y_ps0/F");
    t->Branch("trk_x_ps1", &r.trk_x_ps1, "trk_x_ps1/F");
    t->Branch("trk_y_ps1", &r.trk_y_ps1, "trk_y_ps1/F");
    t->Branch("trk_x_mu0", &r.trk_x_mu0, "trk_x_mu0/F");
    t->Branch("trk_y_mu0", &r.trk_y_mu0, "trk_y_mu0/F");
    t->Branch("trk_x_mu1", &r.trk_x_mu1, "trk_x_mu1/F");
    t->Branch("trk_y_mu1", &r.trk_y_mu1, "trk_y_mu1/F");
    t->Branch("lead_px0_gev", &r.lead_px0_gev, "lead_px0_gev/F");
    t->Branch("lead_py0_gev", &r.lead_py0_gev, "lead_py0_gev/F");
    t->Branch("tim_bot_q_fit", &r.tim_bot_q_fit, "tim_bot_q_fit/F");
    t->Branch("tim_top_q_fit", &r.tim_top_q_fit, "tim_top_q_fit/F");
    t->Branch("tim0_q_raw", &r.tim0_q_raw, "tim0_q_raw/F");
    t->Branch("tim1_q_raw", &r.tim1_q_raw, "tim1_q_raw/F");
    t->Branch("tim2_q_raw", &r.tim2_q_raw, "tim2_q_raw/F");
    t->Branch("tim3_q_raw", &r.tim3_q_raw, "tim3_q_raw/F");
    t->Branch("tim_q_offhem", &r.tim_q_offhem, "tim_q_offhem/F");
    t->Branch("ps2_q_raw", &r.ps2_q_raw, "ps2_q_raw/F");
    t->Branch("ps3_q_raw", &r.ps3_q_raw, "ps3_q_raw/F");
    t->Branch("mu0_q_raw", &r.mu0_q_raw, "mu0_q_raw/F");
    t->Branch("mu1_q_raw", &r.mu1_q_raw, "mu1_q_raw/F");
    t->Branch("gm0_q_raw", &r.gm0_q_raw, "gm0_q_raw/F");
    t->Branch("gm1_q_raw", &r.gm1_q_raw, "gm1_q_raw/F");
    t->Branch("gm0_status", &r.gm0_status, "gm0_status/I");
    t->Branch("gm1_status", &r.gm1_status, "gm1_status/I");
    t->Branch("gm0_dt", &r.gm0_dt, "gm0_dt/F");
    t->Branch("gm1_dt", &r.gm1_dt, "gm1_dt/F");

    if (isGenie) {
        t->Branch("genie_class", &r.genie_class, "genie_class/B");
        t->Branch("in_lead_block", &r.in_lead_block, "in_lead_block/B");
        t->Branch("primary_valid", &r.primary_valid, "primary_valid/B");
        t->Branch("confirmed", &r.confirmed, "confirmed/B");
        t->Branch("truth_pdg", &r.truth_pdg, "truth_pdg/S");
        t->Branch("truth_bin30_m12", &r.truth_bin30_m12, "truth_bin30_m12/S");
        t->Branch("truth_bin30_p12", &r.truth_bin30_p12, "truth_bin30_p12/S");
        t->Branch("incoming_px_mev", &r.incoming_px_mev, "incoming_px_mev/F");
        t->Branch("incoming_py_mev", &r.incoming_py_mev, "incoming_py_mev/F");
        t->Branch("incoming_pz_mev", &r.incoming_pz_mev, "incoming_pz_mev/F");
        t->Branch("truth_E_gev", &r.truth_E_gev, "truth_E_gev/F");
        t->Branch("truth_pz_mu_gev", &r.truth_pz_mu_gev, "truth_pz_mu_gev/F");
        t->Branch("truth_y_inel", &r.truth_y_inel, "truth_y_inel/F");
        t->Branch("truth_x_mm", &r.truth_x_mm, "truth_x_mm/F");
        t->Branch("truth_y_mm", &r.truth_y_mm, "truth_y_mm/F");
        t->Branch("truth_z_mm", &r.truth_z_mm, "truth_z_mm/F");
        t->Branch("truth_r_mm", &r.truth_r_mm, "truth_r_mm/F");
        t->Branch("z_misalign", &r.z_misalign, "z_misalign/F");
        t->Branch("has_x_ml", &r.has_x_ml, "has_x_ml/B");
        t->Branch("f7_calo_e_tot_gev", &r.f7_calo_e_tot_gev, "f7_calo_e_tot_gev/F");
        t->Branch("f7_n_clusters_tot", &r.f7_n_clusters_tot, "f7_n_clusters_tot/F");
        t->Branch("f7_z_at_max_r_mm", &r.f7_z_at_max_r_mm, "f7_z_at_max_r_mm/F");
    }
}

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

    // Exact 16-PMT ordering from TwoStagePhysReader.h:104-107 & 843-850
    fillSlot(0, true, 0, 0);          // VetoNu0
    fillSlot(1, true, 0, 1);          // VetoNu1
    fillSlot(2, true, 1, 2);          // Veto10
    fillSlot(3, hasNativeV11, 1, 3);  // Veto11
    fillSlot(4, true, 2, 4);          // Veto20
    fillSlot(5, true, 2, 5);          // Veto21
    fillSlot(8, true, 4, 10);         // Preshower0
    fillSlot(9, true, 5, 11);         // Preshower1
    fillSlot(10, hasPs23, 4, 12);     // Preshower2
    fillSlot(11, hasPs23, 5, 13);     // Preshower3
    fillSlot(12, hasMuon, 6, 14);     // Muon0
    fillSlot(13, hasMuon, 7, 15);     // Muon1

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

struct CliArgs {
    std::string sample{"data"};
    std::string vaultInput;
    std::string inputList;
    std::string timingCalibDir{"AnalysisZipFramework/config/timing_calib"};
    std::string manifestPath{"AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"};
    std::string outputPath;
    std::string summaryJsonPath;
    Long64_t maxEvents{-1};
};

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --sample <data|fluka|genie|cosmic>"
              << " (--vault-input <f1,f2,...> | --input-list <list.txt>)"
              << " --output <out.root>"
              << " [--timing-calib <dir>] [--manifest <json>]"
              << " [--summary-json <summary.json>] [--max-events <N (per tree per file)>]\n";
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
        else if (arg == "--vault-input") a.vaultInput = needVal(arg);
        else if (arg == "--input-list") a.inputList = needVal(arg);
        else if (arg == "--timing-calib") a.timingCalibDir = needVal(arg);
        else if (arg == "--manifest") a.manifestPath = needVal(arg);
        else if (arg == "--output" || arg == "-o") a.outputPath = needVal(arg);
        else if (arg == "--summary-json") a.summaryJsonPath = needVal(arg);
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
    if (a.vaultInput.empty() && a.inputList.empty()) {
        throw std::invalid_argument("Must provide --vault-input and/or --input-list");
    }
    return a;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto tStart = std::chrono::steady_clock::now();
        const CliArgs args = parseArgs(argc, argv);

        // Strictly single-threaded ROOT IO (no ROOT::EnableImplicitMT)
        ScannerIo::configureOptimalXrootdIo();
        TH1::AddDirectory(false);

        const bool isDataSample = (args.sample == "data");
        const bool isFlukaSample = (args.sample == "fluka");
        const bool isGenieSample = (args.sample == "genie");
        const bool isCosmicSample = (args.sample == "cosmic");
        const bool isMcSample = isFlukaSample || isGenieSample;
        const int8_t sampleId = isDataSample ? 0 : (isFlukaSample ? 1 : (isGenieSample ? 2 : 3));

        TimingCalibrator calib;
        calib.loadFromDirectory(args.timingCalibDir);
        const auto calibratedDataRuns = loadCalibratedDataRuns(args.timingCalibDir);
        const auto manifestMeta = loadManifestMeta(args.manifestPath);

        std::vector<std::string> vaultFiles;
        if (!args.vaultInput.empty()) {
            for (const auto& p : splitCommaList(args.vaultInput)) vaultFiles.push_back(p);
        }
        if (!args.inputList.empty()) {
            for (const auto& p : readListFile(args.inputList)) vaultFiles.push_back(p);
        }
        if (vaultFiles.empty()) {
            throw std::runtime_error("No Vault input files resolved.");
        }

        const auto outParent = std::filesystem::path(args.outputPath).parent_path();
        if (!outParent.empty()) std::filesystem::create_directories(outParent);
        auto outFile = ScannerIo::openOutputRootZstd3(args.outputPath);

        TTree* outTree = new TTree("s225_events", "Stage 225 Tier-1 Vault Full-Geometry events");
        S225EventRow outRow{};
        attachS225EventBranches(outTree, outRow, isGenieSample);

        std::map<int, MergedRunLedger> mergedLedger;
        std::map<std::string, PeriodAbcdGrids> mergedAbcd;
        std::map<std::string, PeriodB5Grids> mergedB5;
        std::map<std::string, PeriodTomoHists> mergedTomo;
        std::map<int, TruthDenomRow> mergedTruth;

        uint64_t nV1RowsRead = 0;
        uint64_t nV3Read = 0, nV4Read = 0, nV5Read = 0, nV6Read = 0, nV7Read = 0;
        uint64_t nV3Saved = 0, nV4Saved = 0, nV5Saved = 0, nV6Saved = 0, nV7Saved = 0;
        uint64_t nEventsSaved = 0;
        uint64_t nSrZoneASaved = 0, nCrGeomSaved = 0, nCrLowPzSaved = 0, nCrLowPzOuterSaved = 0;
        uint64_t nCrEdgeSaved = 0, nCrHaloVnSaved = 0, nNonCollSaved = 0, nRelaxedSrSaved = 0;
        uint64_t nTomoPromptFilled = 0;
        uint64_t nBlindedSkipped = 0;
        uint64_t blindingLeakedData = 0;
        uint64_t nFiniteDqV20 = 0, nFiniteTTw0No2d = 0;

        constexpr int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
        constexpr int iVN1 = static_cast<int>(TimingChannel::VetoNu1);

        auto processEvent = [&](const VaultPhysicsEvent& v,
                                const VaultGenieEvent* gevPtr,
                                int srcPartitionTag) {
            // SECURITY INVARIANT: Never trust file-level is_mc to bypass Data blinding!
            if (isDataSample && v.is_mc != 0) {
                throw std::logic_error(
                    "CRITICAL BLINDING VIOLATION: Vault row has is_mc!=0 under --sample data!");
            }
            const bool isMC = isMcSample;
            const bool isGenie = isGenieSample;
            const bool isCosmic = isCosmicSample || (!isMC && v.is_cosmic != 0);
            if (isDataSample && isCosmic) return;
            if (isCosmicSample && !isCosmic) return;

            const bool hasNativeV11 = (v.vault_flags & kVaultFlagHasNativeV11) != 0;
            const bool hasPs23 = (v.vault_flags & kVaultFlagHasPs23) != 0;
            const bool hasMuon = (v.vault_flags & kVaultFlagHasMuon) != 0;
            const bool hasNativeRedQ = (v.vault_flags & kVaultFlagHasNativeRedQ) != 0;
            const bool hasVetoGm = (v.vault_flags & kVaultFlagHasVetoGm) != 0;
            const bool isBrokenPsP0013 = (v.vault_flags & kVaultFlagBrokenPsP0013) != 0 ||
                (!isMC && !isCosmic && (manifestMeta.brokenPsP0013Runs.count(v.run) > 0));
            const bool isDeadVnRun = !isMC && !isCosmic && (manifestMeta.deadVetoNuHvRuns.count(v.run) > 0);
            const bool hasRunOffsets = isMC || (calibratedDataRuns.count(v.run) > 0);

            const bool hasInboundB1 = (v.dist_in_b1 != -9999);
            const bool hasUnpB1 = (v.dist_unp_b1 != -9999);
            const bool hasUnpB2 = (v.dist_unp_b2 != -9999);

            const bool passPhysTrig = isMC || isCosmic ||
                ((v.input_bits & 0x8) != 0) || ((v.input_bits & 0x10) != 0) ||
                ((v.input_bits & 0x20) != 0) || ((v.input_bits & 0x40) != 0);
            const bool isColl = !isCosmic && (isMC || v.dist_coll == 0);
            const bool isNonColl = !isMC && !isCosmic && (std::abs(v.dist_coll) > 1);
            const bool isBeam1 = isNonColl && hasInboundB1 && (v.dist_in_b1 == 0);
            const bool isUnpaired = isNonColl && !isBeam1 &&
                ((hasUnpB1 && v.dist_unp_b1 == 0) || (hasUnpB2 && v.dist_unp_b2 == 0));

            if (v.long_tracks <= 0) return;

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
                tk.x[p] = v.trk_x[p];
                tk.y[p] = v.trk_y[p];
                tk.validPos[p] = ((v.valid_pos_mask & (1u << p)) != 0u);
            }

            EventChargesAux aux{};
            aux.veto20Charge = v.v20_charge;
            aux.veto21Charge = v.v21_charge;
            aux.timingBottomCharge = v.tim_bot_charge;
            aux.timingTopCharge = v.tim_top_charge;
            aux.preshower0Charge = v.ps0_charge;
            aux.preshower1Charge = v.ps1_charge;
            aux.vetoNu0ReducedChargeIn = v.vn0_red_q_in;
            aux.vetoNu1ReducedChargeIn = v.vn1_red_q_in;
            aux.vn0Status = v.pmt_status[0];
            aux.vn1Status = v.pmt_status[1];
            aux.v20Status = v.pmt_status[4];
            aux.v21Status = v.pmt_status[5];
            aux.ps0Status = v.pmt_status[10];
            aux.ps1Status = v.pmt_status[11];
            aux.timingStatus = {{v.pmt_status[6], v.pmt_status[7], v.pmt_status[8], v.pmt_status[9]}};

            RawInputArray raw{};
            buildRawChannelsFromVault(v.run, isMC, hasNativeV11, hasPs23, hasMuon, tk, v, calib, raw);

            const float ps0Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(
                isBrokenPsP0013, aux.preshower0Charge, static_cast<float>(raw[static_cast<int>(TimingChannel::Preshower0)].rawCharge));
            const float ps1Eff = ReducedChargePolicy::computeEffectivePreshowerCharge(
                isBrokenPsP0013, aux.preshower1Charge, static_cast<float>(raw[static_cast<int>(TimingChannel::Preshower1)].rawCharge));

            // Reconstruct exact ReducedChargePolicy evaluation (for S0/WP_Primary benchmark parity & blinding)
            const bool useAux = (v.aux_state_bits & (1u << 0)) != 0;
            const bool auxFound = (v.aux_state_bits & (1u << 1)) != 0;
            const bool auxDup = (v.aux_state_bits & (1u << 2)) != 0;
            const bool auxBcidMis = (v.aux_state_bits & (1u << 3)) != 0;
            const bool auxHasMeta = (v.aux_state_bits & (1u << 4)) != 0;
            const bool auxTimingOk = (v.aux_state_bits & (1u << 5)) != 0;
            const bool evtHasRedQ = hasNativeRedQ || useAux;

            ReducedChargePolicy::LayerInput rcIn0{};
            rcIn0.useReducedCharge = evtHasRedQ;
            rcIn0.isAuxSource = useAux;
            rcIn0.isMC = isMC;
            rcIn0.auxFound = auxFound;
            rcIn0.auxDuplicateConflict = auxDup;
            rcIn0.auxBcidMismatch = auxBcidMis;
            rcIn0.hasAuxMetaFlags = auxHasMeta;
            rcIn0.auxMetaFlags = v.vn0_aux_flags;
            rcIn0.timingOK = auxTimingOk;
            rcIn0.longTracks = v.long_tracks;
            rcIn0.vnStatus = aux.vn0Status;
            rcIn0.qRedIn = v.vn0_red_q_in;
            rcIn0.qRaw = static_cast<float>(raw[iVN0].rawCharge);

            ReducedChargePolicy::LayerInput rcIn1 = rcIn0;
            rcIn1.auxMetaFlags = v.vn1_aux_flags;
            rcIn1.vnStatus = aux.vn1Status;
            rcIn1.qRedIn = v.vn1_red_q_in;
            rcIn1.qRaw = static_cast<float>(raw[iVN1].rawCharge);

            const auto eval0 = ReducedChargePolicy::evaluateLayer(rcIn0);
            const auto eval1 = ReducedChargePolicy::evaluateLayer(rcIn1);
            const float recQ0Red = (eval0.valid && rcIn0.qRedIn < 0.0f)
                ? ((std::abs(rcIn0.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : rcIn0.qRedIn)
                : eval0.effectiveRedQ;
            const float recQ1Red = (eval1.valid && rcIn1.qRedIn < 0.0f)
                ? ((std::abs(rcIn1.qRedIn + 1.0f) < 1e-6f) ? -1.0001f : rcIn1.qRedIn)
                : eval1.effectiveRedQ;

            // Run timing calibration + SPD covariance cache + Trimmed3Sigma downstream fit
            TimingCalib::EventTimingOutput evt{};
            if (isMC) {
                evt = calib.calibrateMCEvent(
                    v.run, v.eventID, raw, true, true,
                    TimingCalib::McTargetEraPolicy::MatchedGeometryOnly, true);
            } else if (hasRunOffsets) {
                evt = calib.calibrateDataEvent(v.run, raw, calib.hasTofMaps(), true);
            }

            const std::string covPeriod = !evt.resolvedTargetPeriod.empty()
                ? evt.resolvedTargetPeriod
                : (isMC ? TimingCalibrator::targetDataPeriodForMC(v.run, v.eventID)
                        : (isCosmic ? std::string("2024_cos") : canonicalPeriodForDataRun(v.run)));
            const auto covModel = calib.periodCovarianceModel(covPeriod);
            const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);
            const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
            const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
                evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownWithPS23, 0u);
            const auto diag = buildDownstreamDiagnostics(evt, down);

            const double dt0 = (down.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - down.t0Ns) : kNaN;
            const double dt1 = (down.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - down.t0Ns) : kNaN;
            const double sig0 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN0);
            const double sig1 = TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN1);
            const double pull0 = (std::isfinite(sig0) && sig0 > 0.0) ? (dt0 / sig0) : kNaN;
            const double pull1 = (std::isfinite(sig1) && sig1 > 0.0) ? (dt1 / sig1) : kNaN;

            // Lazy-cached no-PS2/3 downstream fit (reused by Layer-1 blinding & kExtPromptBothFits)
            const bool hasValidPs23 =
                evt.channels[static_cast<int>(TimingChannel::Preshower2)].valid ||
                evt.channels[static_cast<int>(TimingChannel::Preshower3)].valid;
            bool computedNoPs23 = false;
            TimingCalib::DownstreamRefResult downNoPs{};
            double dt0Np = kNaN;
            double dt1Np = kNaN;
            auto ensureNoPs23Fit = [&]() {
                if (computedNoPs23) return;
                computedNoPs23 = true;
                downNoPs = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownNoPS23, 0u);
                dt0Np = (downNoPs.valid && evt.channels[iVN0].valid)
                    ? (evt.channels[iVN0].tCalNs - downNoPs.t0Ns) : kNaN;
                dt1Np = (downNoPs.valid && evt.channels[iVN1].valid)
                    ? (evt.channels[iVN1].tCalNs - downNoPs.t0Ns) : kNaN;
            };

            // ── LAYER-1 HARD BLINDING FIREWALL (BOTH actual redQ AND redQ=-1.0f, BOTH fits) ──
            TimingBlinding::EventKinematicsAndVeto blindEvRed{};
            populateBlindStructFailClosed(
                blindEvRed, isMC, isCosmic ? 9999 : v.dist_coll, v.long_tracks,
                tk, raw, aux, ps0Eff, ps1Eff,
                eval0.effectiveRedQ, eval1.effectiveRedQ, eval0.zoneA, eval1.zoneA);

            TimingBlinding::EventKinematicsAndVeto blindEvNoRedQ = blindEvRed;
            blindEvNoRedQ.vetoNu0ReducedCharge = -1.0f;
            blindEvNoRedQ.vetoNu1ReducedCharge = -1.0f;

            const bool isKinSrBlind = TimingBlinding::isKinematicSignalRegion(blindEvRed);
            if (!isMC) {
                const bool bRed = TimingBlinding::isBlindedSRZoneB(
                    blindEvRed, true, down.valid,
                    evt.channels[iVN0].valid, dt0,
                    evt.channels[iVN1].valid, dt1);
                const bool bNoRed = TimingBlinding::isBlindedSRZoneB(
                    blindEvNoRedQ, true, down.valid,
                    evt.channels[iVN0].valid, dt0,
                    evt.channels[iVN1].valid, dt1);
                bool isBlinded = bRed || bNoRed;

                // Superset check against legacy no-PS2/3 downstream fit on Kin-SR Data
                if (!isBlinded && isKinSrBlind && hasValidPs23) {
                    ensureNoPs23Fit();
                    const bool bRedNp = TimingBlinding::isBlindedSRZoneB(
                        blindEvRed, true, downNoPs.valid,
                        evt.channels[iVN0].valid, dt0Np,
                        evt.channels[iVN1].valid, dt1Np);
                    const bool bNoRedNp = TimingBlinding::isBlindedSRZoneB(
                        blindEvNoRedQ, true, downNoPs.valid,
                        evt.channels[iVN0].valid, dt0Np,
                        evt.channels[iVN1].valid, dt1Np);
                    if (bRedNp || bNoRedNp) isBlinded = true;
                }
                if (isBlinded) {
                    ++nBlindedSkipped;
                    ++mergedLedger[v.run].n_blinded_extractor;
                    return;
                }
            }

            // Compute kExtPromptBothFits (Stage 225 §1.2 & §2.1C: strict 2-hit prompt-muon whitelist)
            bool isPromptBothFits =
                down.valid && evt.channels[iVN0].valid && evt.channels[iVN1].valid &&
                std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0 &&
                std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0 &&
                (!evtHasRedQ || (eval0.valid && eval1.valid &&
                                 std::isfinite(eval0.effectiveRedQ) && eval0.effectiveRedQ >= 30.0f &&
                                 std::isfinite(eval1.effectiveRedQ) && eval1.effectiveRedQ >= 30.0f &&
                                 std::isfinite(recQ0Red) && recQ0Red >= 30.0f &&
                                 std::isfinite(recQ1Red) && recQ1Red >= 30.0f)) &&
                std::isfinite(dt0) && std::isfinite(dt1) &&
                dt0 <= 1.5 && dt1 <= 1.5;
            if (isPromptBothFits && hasValidPs23) {
                ensureNoPs23Fit();
                if (!downNoPs.valid || !std::isfinite(dt0Np) || !std::isfinite(dt1Np) ||
                    dt0Np > 1.5 || dt1Np > 1.5) {
                    isPromptBothFits = false;
                }
            }

            // ── Region classification (REG 1..8, 10 bit-identical to s223 + S225 extensions) ──
            if (!isCosmic && !isNonColl && !(isColl && passPhysTrig)) return;

            const bool passCaloNuClean = isMC || isCosmic ||
                !(15821 <= v.run && v.run <= 16924) ||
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
            const bool hitsTimingRelax14 = tk.validPos[3] && std::isfinite(tk.y[3]) && (
                (tk.y[3] > 20.0 && std::isfinite(aux.timingTopCharge) && aux.timingTopCharge > 14.0f) ||
                (tk.y[3] < -20.0 && std::isfinite(aux.timingBottomCharge) && aux.timingBottomCharge > 14.0f) ||
                (std::abs(tk.y[3]) <= 20.0 &&
                 std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
                 (aux.timingTopCharge + aux.timingBottomCharge) > 14.0f));

            const bool passDownScintNom =
                std::isfinite(aux.veto20Charge) && aux.veto20Charge > 40.0f &&
                std::isfinite(aux.veto21Charge) && aux.veto21Charge > 40.0f &&
                hitsTimingNom &&
                std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                std::isfinite(ps1Eff) && ps1Eff > 2.5f;
            const bool passDownScintFittedNom =
                std::isfinite(aux.veto20Charge) && aux.veto20Charge > 40.0f &&
                std::isfinite(aux.veto21Charge) && aux.veto21Charge > 40.0f &&
                hitsTimingNom &&
                std::isfinite(aux.preshower0Charge) && aux.preshower0Charge > 2.5f &&
                std::isfinite(aux.preshower1Charge) && aux.preshower1Charge > 2.5f;
            // Widened Stage 225 MC relaxed downstream scintillator gate (§2.1C)
            const bool passDownScintMcRelax =
                std::isfinite(aux.veto20Charge) && aux.veto20Charge > 28.0f &&
                std::isfinite(aux.veto21Charge) && aux.veto21Charge > 28.0f &&
                hitsTimingRelax14 &&
                std::isfinite(ps0Eff) && ps0Eff > 1.6f &&
                std::isfinite(ps1Eff) && ps1Eff > 1.6f;

            const bool passLeadTrkNom =
                std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 100.0 &&
                tk.leadNLayers >= 7 &&
                std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;
            const bool passLeadTrkLowPz =
                std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV >= 25.0 && tk.leadPz0GeV < 100.0 &&
                tk.leadNLayers >= 6 &&
                std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
                std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0;
            // Widened Stage 225 MC relaxed track gate (§2.1C)
            const bool passLeadTrkMcRelax =
                std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 40.0 &&
                tk.leadNLayers >= 6 &&
                std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 6.0 &&
                std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 20.0;

            const double rMax = tk.leadRMax;
            const double rIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
            const double rVN = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
            const double theta = tk.leadThetaMrad;
            const bool finiteGeom = std::isfinite(rMax) && std::isfinite(rIFT) && std::isfinite(rVN) && std::isfinite(theta);
            if (!finiteGeom) return;

            const bool passNomGeom = passDownScintNom && passLeadTrkNom &&
                (rMax < 95.0 && rIFT < 95.0 && rVN < 120.0 && theta < 25.0);
            const bool passMcRelaxGeom = isMC && passCaloNuClean && passDownScintMcRelax && passLeadTrkMcRelax &&
                (rMax < 150.0 && rIFT < 150.0 && rVN < 185.0 && theta < 65.0);

            const bool downGuardOk = (diag.passes_station_guard != 0) && (diag.unwrap_anomaly == 0) &&
                std::isfinite(down.t0Ns) && (std::abs(down.t0Ns) < 2.5);
            const double c2nd = down.valid ? (down.chi2 / static_cast<double>(std::max(1, down.ndof))) : kNaN;
            const bool downOk = down.valid && down.nUsed >= 2 && downGuardOk && (down.ndof <= 0 || c2nd < 10.0);
            const bool downOk5 = down.valid && down.nUsed >= 2 && downGuardOk && (down.ndof <= 0 || c2nd < 5.0);

            // Unambiguous signal-free 2-hit prompt muon predicate for tomography (S/B < 2e-8)
            const bool isTomoPrompt2Hit =
                isPromptBothFits && downOk &&
                evt.channels[iVN0].valid && evt.channels[iVN1].valid &&
                std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 40.0 &&
                std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 40.0 &&
                std::isfinite(dt0) && std::isfinite(dt1) &&
                std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0;

            const double w = static_cast<double>(v.vault_weight);

            // ── 2025-2026 PS2/3 + Muon0/1 Bridge Tag-and-Probe (BEFORE passDownScint filter!) ──
            // Uses V5 (no Vault passDownScint cut!) for unbiased low-pz tag-and-probe AND high-pz p0013 check.
            // Strictly post Layer-1 blinding and restricted to unambiguous 2-hit prompt muons (S/B < 2e-8).
            if (!isGenie && !isCosmic && !isDeadVnRun && isColl && passPhysTrig &&
                isTomoPrompt2Hit && hasPs23 && hasMuon &&
                (covPeriod == "2025" || covPeriod == "2026") &&
                rMax < 135.0 && rIFT < 135.0 && rVN < 120.0 && theta < 55.0) {
                const bool tagPs23Mu =
                    std::isfinite(v.pmt_q_raw[12]) && v.pmt_q_raw[12] > 2.5f &&
                    std::isfinite(v.pmt_q_raw[13]) && v.pmt_q_raw[13] > 2.5f &&
                    std::isfinite(v.pmt_q_raw[14]) && v.pmt_q_raw[14] > 20.0f &&
                    std::isfinite(v.pmt_q_raw[15]) && v.pmt_q_raw[15] > 20.0f;
                if (tagPs23Mu && (passLeadTrkLowPz || passLeadTrkNom)) {
                    auto& tm = mergedTomo[covPeriod];
                    if (!tm.initialized) tm.init(covPeriod);
                    const bool probeV2 = std::isfinite(aux.veto20Charge) && aux.veto20Charge > 40.0f &&
                                         std::isfinite(aux.veto21Charge) && aux.veto21Charge > 40.0f;
                    const bool probePsEff = std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                                            std::isfinite(ps1Eff) && ps1Eff > 2.5f;
                    if (passLeadTrkLowPz) {
                        tm.bridge2526.fill(0.5, w);
                        if (passDownScintFittedNom) tm.bridge2526.fill(1.5, w);
                        if (passDownScintNom) tm.bridge2526.fill(2.5, w);
                        if (probeV2) tm.bridge2526.fill(3.5, w);
                        if (hitsTimingNom) tm.bridge2526.fill(4.5, w);
                        if (probePsEff) tm.bridge2526.fill(5.5, w);
                        // Unbiased V5-only p0013 broken-PS recovery (never mixed with Vault-gated V4!)
                        if (isBrokenPsP0013) {
                            tm.bridge2526.fill(9.5, w);
                            if (passDownScintFittedNom) tm.bridge2526.fill(10.5, w);
                            if (passDownScintNom) tm.bridge2526.fill(11.5, w);
                        }
                    } else if (passLeadTrkNom) {
                        tm.bridge2526.fill(6.5, w);
                        if (passDownScintFittedNom) tm.bridge2526.fill(7.5, w);
                        if (passDownScintNom) tm.bridge2526.fill(8.5, w);
                    }
                }
            }

            int8_t region = REG_NONE;
            if (isCosmic) {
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
                    const bool isHaloVn = (rMax < 135.0 && rIFT < 135.0 && theta < 55.0 &&
                                           rVN >= 120.0 && rVN < 280.0);
                    if (isGeomOuter) region = REG_CR_GEOM_OUTER;
                    else if (isGeomHiTheta) region = REG_CR_GEOM_HITHETA;
                    else if (isEdgeVn) region = REG_CR_EDGE_VN;
                    else if (isHaloVn) region = REG_CR_HALO_VN;
                }
                // Check REG_CR_LOWPZ (8) and REG_CR_LOWPZ_OUTER (11) BEFORE widened MC REG_RELAXED_SR_ONLY (9)
                // so FLUKA/Data REG 1..8, 10 remain 100% bit-identical to Stage 223!
                if (region == REG_NONE && passDownScintNom && passLeadTrkLowPz) {
                    if (rMax < 95.0 && rIFT < 95.0 && rVN < 120.0 && theta < 25.0) {
                        region = REG_CR_LOWPZ;
                    } else if (rMax < 150.0 && rIFT < 150.0 && rVN < 180.0 && theta < 65.0) {
                        region = REG_CR_LOWPZ_OUTER;
                    }
                }
                if (region == REG_NONE && passMcRelaxGeom) {
                    region = REG_RELAXED_SR_ONLY;
                }
            }
            if (region == REG_NONE) return;

            // ── Defense-in-depth blinding assertion on Data before ANY output or hist fill ──
            if (!isMC && !isCosmic) {
                if ((region == REG_CR_LOWPZ || region == REG_CR_LOWPZ_OUTER) && !(tk.leadPz0GeV < 100.0)) {
                    ++blindingLeakedData;
                    throw std::logic_error("CRITICAL BLINDING VIOLATION: pz0>=100 in CR-LowPz!");
                }
                if (v.dist_coll == 0 && (region == REG_KIN_SR || isKinSrBlind)) {
                    const bool rawAct0 = !std::isfinite(raw[iVN0].rawCharge) || raw[iVN0].rawCharge >= 30.0;
                    const bool rawAct1 = !std::isfinite(raw[iVN1].rawCharge) || raw[iVN1].rawCharge >= 30.0;
                    const bool redAct0 = !std::isfinite(blindEvRed.vetoNu0ReducedCharge) || blindEvRed.vetoNu0ReducedCharge >= 30.0f;
                    const bool redAct1 = !std::isfinite(blindEvRed.vetoNu1ReducedCharge) || blindEvRed.vetoNu1ReducedCharge >= 30.0f;
                    const bool act0Any = rawAct0 || redAct0;
                    const bool act1Any = rawAct1 || redAct1;
                    if (act0Any || act1Any) {
                        const bool bad0 = act0Any && (!evt.channels[iVN0].valid || !std::isfinite(dt0) || dt0 > 1.5);
                        const bool bad1 = act1Any && (!evt.channels[iVN1].valid || !std::isfinite(dt1) || dt1 > 1.5);
                        if (!down.valid || bad0 || bad1) {
                            ++blindingLeakedData;
                            throw std::logic_error(
                                "CRITICAL BLINDING INVARIANT VIOLATION: Blinded colliding Kin-SR Data event attempted output!");
                        }
                    }
                }
            }

            // Layer-2 & Layer-3 synthetic blinding masks (used to keep ALL tomo_* hists 100% blind-clean)
            const bool inEmax = isColl && passPhysTrig && passDownScintNom && passLeadTrkNom &&
                (rMax < 125.0 && rIFT < 118.0 && rVN < 120.0 && theta < 45.0);
            const bool inAProm = inEmax && !passNomGeom;
            const bool isSynBlindEnvelope = (!isMC && !isCosmic && isColl) && inAProm && !isPromptBothFits;
            bool isSynBlindSr12_30 = false;
            if (!isMC && !isCosmic && isColl && region == REG_KIN_SR) {
                const bool q0Band = !std::isfinite(raw[iVN0].rawCharge) || (raw[iVN0].rawCharge >= 9.6 && raw[iVN0].rawCharge < 30.0);
                const bool q1Band = !std::isfinite(raw[iVN1].rawCharge) || (raw[iVN1].rawCharge >= 9.6 && raw[iVN1].rawCharge < 30.0);
                const bool bad0 = q0Band && (!evt.channels[iVN0].valid || !std::isfinite(dt0) || dt0 > 1.5);
                const bool bad1 = q1Band && (!evt.channels[iVN1].valid || !std::isfinite(dt1) || dt1 > 1.5);
                if ((q0Band || q1Band) && (!down.valid || bad0 || bad1)) {
                    isSynBlindSr12_30 = true;
                }
            }

            // ── 4-station split ABCD (u0, u1) matching ConsumerT5 (kMaskDownA, kMaskDownBNoPS23) ──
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

            const bool za0Era = eval0.zoneA;
            const bool za1Era = eval1.zoneA;
            const bool zoneAEra = za0Era && za1Era;
            const bool za0Raw = std::isfinite(raw[iVN0].rawCharge) && (raw[iVN0].rawCharge < 40.0);
            const bool za1Raw = std::isfinite(raw[iVN1].rawCharge) && (raw[iVN1].rawCharge < 40.0);
            const bool zoneARaw = za0Raw && za1Raw;

            const double c2ndA = downA.valid ? (downA.chi2 / static_cast<double>(std::max(1, downA.ndof))) : kNaN;
            const double c2ndB = downB.valid ? (downB.chi2 / static_cast<double>(std::max(1, downB.ndof))) : kNaN;
            const bool downAOk = downA.valid && downA.nUsed >= 1 && (downA.ndof <= 0 || c2ndA < 5.0);
            const bool downBOk = downB.valid && downB.nUsed >= 1 && (downB.ndof <= 0 || c2ndB < 5.0);

            const double qMax = (std::isfinite(raw[iVN0].rawCharge) && std::isfinite(raw[iVN1].rawCharge))
                ? std::max(raw[iVN0].rawCharge, raw[iVN1].rawCharge) : kNaN;

            const auto backEra = TimingCalibrator::evaluateBackwardHypothesisCached(
                evt, covCache, down, !za0Era, !za1Era);
            const auto backRaw = TimingCalibrator::evaluateBackwardHypothesisCached(
                evt, covCache, down, !za0Raw, !za1Raw);

            const ULong64_t wiCnt = static_cast<ULong64_t>(std::llround(std::max(1.0, w)));
            auto& rl = mergedLedger[v.run];
            if (!rl.initialized) {
                rl.initialized = true;
                rl.v1.run = v.run;
                rl.v1.is_mc = isMC ? 1 : 0;
                rl.v1.is_genie = isGenie ? 1 : 0;
                rl.v1.is_cosmic = isCosmic ? 1 : 0;
                rl.v1.period = isMC ? TimingCalibrator::mcFamilyForRun(v.run) : covPeriod;
            }

            // ── Unprescaled Pre-Thinning Stage 225 Tomography Histograms (Data & FLUKA only) ──
            if (!isGenie && !isCosmic && !isDeadVnRun && isColl && passPhysTrig &&
                passDownScintNom && passLeadTrkNom && !isSynBlindSr12_30 && !isSynBlindEnvelope) {
                auto& tm = mergedTomo[covPeriod];
                if (!tm.initialized) tm.init(covPeriod);

                // 5) VetoNu 8-octant edge efficiency (tag-and-probe across CR-Prompt + CR-EdgeVN + CR-HaloVN)
                // Symmetric !inAProm guard for BOTH Data and FLUKA prevents asymmetric blinding drop of 1-hit failures
                if (downOk && !inAProm && tk.validPos[0] && std::isfinite(tk.x[0]) && std::isfinite(tk.y[0]) &&
                    rMax < 135.0 && rIFT < 135.0 && theta < 55.0 && rVN < 180.0) {
                    const double phiVn = std::atan2(tk.y[0], tk.x[0]);
                    const double w2 = w * w;
                    const bool tag0 = evt.channels[iVN0].valid &&
                        std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 40.0 &&
                        std::isfinite(dt0) && std::abs(dt0) < 1.0;
                    const bool tag1 = evt.channels[iVN1].valid &&
                        std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 40.0 &&
                        std::isfinite(dt1) && std::abs(dt1) < 1.0;
                    const bool probe1 = std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 40.0;
                    const bool probe0 = std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 40.0;
                    if (tag0) {
                        tm.vnOctRTot.fill(phiVn, rVN, w);
                        tm.vnOctRTotW2.fill(phiVn, rVN, w2);
                        if (probe1) {
                            tm.vnOctRPass.fill(phiVn, rVN, w);
                            tm.vnOctRPassW2.fill(phiVn, rVN, w2);
                        }
                    }
                    if (tag1) {
                        tm.vnOctRTot.fill(phiVn, rVN, w);
                        tm.vnOctRTotW2.fill(phiVn, rVN, w2);
                        if (probe0) {
                            tm.vnOctRPass.fill(phiVn, rVN, w);
                            tm.vnOctRPassW2.fill(phiVn, rVN, w2);
                        }
                    }
                }

                // 1..4, 6, 7) Strictly 2-hit unambiguous prompt muons (S/B < 2e-8)
                // Symmetric rMax < 135 && rIFT < 135 matching Data Vault V4 envelope identically for Data & FLUKA
                if (isTomoPrompt2Hit && rVN < 120.0 && theta < 55.0 && rMax < 135.0 && rIFT < 135.0) {
                    ++nTomoPromptFilled;
                    // 1 & 2) IFT R=100mm bore shadow octants (& sum_w2) + 2D x-y map
                    if (tk.validPos[2] && std::isfinite(tk.x[2]) && std::isfinite(tk.y[2])) {
                        const double phiIft = std::atan2(tk.y[2], tk.x[2]);
                        tm.iftOctR.fill(phiIft, rIFT, w);
                        tm.iftOctRW2.fill(phiIft, rIFT, w * w);
                        tm.iftXy.fill(tk.x[2], tk.y[2], w);
                    }
                    // 3) Timing split-line turn-on vs y_trig
                    if (tk.validPos[3] && std::isfinite(tk.y[3]) &&
                        std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
                        rMax < 135.0 && rIFT < 135.0) {
                        const double qTop = std::max(0.0, static_cast<double>(aux.timingTopCharge));
                        const double qBot = std::max(0.0, static_cast<double>(aux.timingBottomCharge));
                        const double qTot = qTop + qBot;
                        if (qTot > 20.0) {
                            tm.timSplitY.fill(tk.y[3], 0.5, w * qTop);
                            tm.timSplitY.fill(tk.y[3], 1.5, w * qTot);
                        }
                    }
                    // 4) Station-3 Halbach r_max vs (p0, charge) closure (symmetric rMax < 135)
                    if (rIFT < 118.0 && theta < 45.0 && rMax < 135.0 &&
                        std::isfinite(tk.leadP0GeV) && tk.leadP0GeV >= 100.0 &&
                        std::isfinite(tk.leadCharge) && std::abs(tk.leadCharge) > 0.5) {
                        const double qSign = (tk.leadCharge > 0.0) ? 1.0 : -1.0;
                        tm.rmaxHalbach.fill(rMax, tk.leadP0GeV, qSign, w);
                    }
                    // 6) SCT n_layers {7,8,9} vs (r_max, p0) binomial hit-efficiency audit
                    if (rIFT < 135.0 && rMax < 135.0 &&
                        tk.leadNLayers >= 7u && tk.leadNLayers <= 9u &&
                        std::isfinite(tk.leadP0GeV) && tk.leadP0GeV >= 100.0) {
                        tm.nlayersRP.fill(static_cast<double>(tk.leadNLayers), rMax, tk.leadP0GeV, w);
                    }
                    // 7) mu+/mu- vs 1/p0 backward-extrapolation lever test
                    if (rMax < 125.0 && rIFT < 118.0 && theta < 45.0 &&
                        tk.validPos[0] && tk.validPos[2] && tk.validPos[4] &&
                        std::isfinite(tk.y[0]) && std::isfinite(tk.y[2]) && std::isfinite(tk.y[4]) &&
                        std::isfinite(tk.leadP0GeV) && tk.leadP0GeV > 100.0 &&
                        std::isfinite(tk.leadCharge) && std::abs(tk.leadCharge) > 0.5) {
                        const double qSign = (tk.leadCharge > 0.0) ? 1.0 : -1.0;
                        const double invP = 1.0 / tk.leadP0GeV;
                        if (invP >= 0.0 && invP < 0.01) {
                            const double yIft = tk.y[2];
                            const double yVn = tk.y[0];
                            const double dyPsIft = tk.y[4] - tk.y[2];
                            tm.qAsymmInvP.fill(qSign, invP, 0.5, w);
                            tm.qAsymmInvP.fill(qSign, invP, 1.5, w * yIft);
                            tm.qAsymmInvP.fill(qSign, invP, 2.5, w * yVn);
                            tm.qAsymmInvP.fill(qSign, invP, 3.5, w * dyPsIft);
                            tm.qAsymmInvP.fill(qSign, invP, 4.5, w * yIft * yIft);
                            tm.qAsymmInvP.fill(qSign, invP, 5.5, w * yVn * yVn);
                            tm.qAsymmInvP.fill(qSign, invP, 6.5, w * dyPsIft * dyPsIft);
                            tm.qAsymmInvP.fill(qSign, invP, 7.5, w * w);
                        }
                    }
                }
            }

            // ── Exact unprescaled ABCD 2D/3D histograms & run counters (100% verbatim Stage 223!) ──
            if (region == REG_KIN_SR) {
                if (zoneAEra) { rl.n_sr_zonea_red30 += wiCnt; rl.n_sr_zonea_era += wiCnt; }
                if (zoneARaw) rl.n_sr_zonea_raw40 += wiCnt;
                const bool q0_30 = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                const bool q1_30 = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                const bool q0_40 = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 40.0;
                const bool q1_40 = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 40.0;
                const bool v0Base = evt.channels[iVN0].valid && std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5;
                const bool v1Base = evt.channels[iVN1].valid && std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5;

                if (downOk5 && v0Base && v1Base && q0_30 && q1_30 &&
                    raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                    std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) rl.n_sr_prompt_2hit_dt1p0 += wiCnt;
                if (downAOk && downBOk && v0Base && v1Base && q0_30 && q1_30 &&
                    raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                    std::abs(u0) < 1.0 && std::abs(u1) < 1.0) rl.n_sr_prompt_2hit_u1p0 += wiCnt;
                if (!za0Era && za1Era && downOk && evt.channels[iVN0].valid && std::isfinite(dt0) && std::abs(dt0) <= 1.0) rl.n_sr_1hit0_era += wiCnt;
                if (za0Era && !za1Era && downOk && evt.channels[iVN1].valid && std::isfinite(dt1) && std::abs(dt1) <= 1.0) rl.n_sr_1hit1_era += wiCnt;
                if (!za0Raw && za1Raw && downOk && evt.channels[iVN0].valid && std::isfinite(dt0) && std::abs(dt0) <= 1.0) rl.n_sr_1hit0_raw40 += wiCnt;
                if (za0Raw && !za1Raw && downOk && evt.channels[iVN1].valid && std::isfinite(dt1) && std::abs(dt1) <= 1.0) rl.n_sr_1hit1_raw40 += wiCnt;

                if (!isGenie && !isCosmic && v0Base && v1Base && (q0_30 && q1_30)) {
                    auto& pg = mergedAbcd[covPeriod];
                    if (!pg.initialized) pg.init(covPeriod);
                    for (int wi = 0; wi < kNWCap; ++wi) {
                        const double wm = kWCaps[wi];
                        if (raw[iVN0].width >= wm || raw[iVN1].width >= wm) continue;
                        if (downAOk && downBOk && std::abs(u0) < 1.0 && std::abs(u1) < 1.0) {
                            pg.denSrU[wi].fill(rVN, qMax, w);
                            if (q0_40 && q1_40) pg.raw40DenSrU[wi].fill(rVN, qMax, w);
                        }
                        if (downOk5 && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) {
                            pg.denSrDt[wi].fill(rVN, qMax, w);
                            if (q0_40 && q1_40) pg.raw40DenSrDt[wi].fill(rVN, qMax, w);
                        }
                        if (downAOk && downBOk) {
                            if (u0 < -1.0 && std::abs(u1) < 1.0) {
                                pg.tailSrU0Neg[wi].fill(rVN, qMax, -u0, w);
                                if (q0_40 && q1_40) pg.raw40TailSrU0Neg[wi].fill(rVN, qMax, -u0, w);
                                if (std::isfinite(zu0) && zu0 < -2.0) {
                                    pg.tailSrZu0Neg[wi].fill(rVN, qMax, -zu0, w);
                                    if (q0_40 && q1_40) pg.raw40TailSrZu0Neg[wi].fill(rVN, qMax, -zu0, w);
                                }
                            }
                            if (u1 < -1.0 && std::abs(u0) < 1.0) {
                                pg.tailSrU1Neg[wi].fill(rVN, qMax, -u1, w);
                                if (q0_40 && q1_40) pg.raw40TailSrU1Neg[wi].fill(rVN, qMax, -u1, w);
                                if (std::isfinite(zu1) && zu1 < -2.0) {
                                    pg.tailSrZu1Neg[wi].fill(rVN, qMax, -zu1, w);
                                    if (q0_40 && q1_40) pg.raw40TailSrZu1Neg[wi].fill(rVN, qMax, -zu1, w);
                                }
                            }
                        }
                        if (downOk5) {
                            if (dt0 < -1.0 && std::abs(dt1) < 1.0) {
                                pg.tailSrDt0Neg[wi].fill(rVN, qMax, -dt0, w);
                                if (q0_40 && q1_40) pg.raw40TailSrDt0Neg[wi].fill(rVN, qMax, -dt0, w);
                            }
                            if (dt1 < -1.0 && std::abs(dt0) < 1.0) {
                                pg.tailSrDt1Neg[wi].fill(rVN, qMax, -dt1, w);
                                if (q0_40 && q1_40) pg.raw40TailSrDt1Neg[wi].fill(rVN, qMax, -dt1, w);
                            }
                        }
                    }
                }
            } else if (region == REG_CR_GEOM_OUTER || region == REG_CR_GEOM_HITHETA) {
                rl.n_geom_all += wiCnt;
                if (zoneAEra) rl.n_geom_zonea_era += wiCnt;
                if (zoneARaw) rl.n_geom_zonea_raw40 += wiCnt;
                const bool q0_30 = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 30.0;
                const bool q1_30 = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 30.0;
                const bool q0_40 = raw[iVN0].present && std::isfinite(raw[iVN0].rawCharge) && raw[iVN0].rawCharge >= 40.0;
                const bool q1_40 = raw[iVN1].present && std::isfinite(raw[iVN1].rawCharge) && raw[iVN1].rawCharge >= 40.0;
                const bool v0Base = evt.channels[iVN0].valid && std::isfinite(raw[iVN0].width) && raw[iVN0].width > 1.5;
                const bool v1Base = evt.channels[iVN1].valid && std::isfinite(raw[iVN1].width) && raw[iVN1].width > 1.5;

                if (downOk5 && v0Base && v1Base && q0_30 && q1_30 &&
                    raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                    std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) rl.n_geom_prompt_2hit_dt1p0 += wiCnt;
                if (downAOk && downBOk && v0Base && v1Base && q0_30 && q1_30 &&
                    raw[iVN0].width < 19.5 && raw[iVN1].width < 19.5 &&
                    std::abs(u0) < 1.0 && std::abs(u1) < 1.0) rl.n_geom_prompt_2hit_u1p0 += wiCnt;

                if (!isGenie && !isCosmic && v0Base && v1Base && (q0_30 && q1_30)) {
                    auto& pg = mergedAbcd[covPeriod];
                    if (!pg.initialized) pg.init(covPeriod);
                    for (int wi = 0; wi < kNWCap; ++wi) {
                        const double wm = kWCaps[wi];
                        if (raw[iVN0].width >= wm || raw[iVN1].width >= wm) continue;
                        if (downAOk && downBOk && std::abs(u0) < 1.0 && std::abs(u1) < 1.0) {
                            pg.denGeomU[wi].fill(rVN, qMax, w);
                            if (q0_40 && q1_40) pg.raw40DenGeomU[wi].fill(rVN, qMax, w);
                        }
                        if (downOk5 && std::abs(dt0) < 1.0 && std::abs(dt1) < 1.0) {
                            pg.denGeomDt[wi].fill(rVN, qMax, w);
                            if (q0_40 && q1_40) pg.raw40DenGeomDt[wi].fill(rVN, qMax, w);
                        }
                        if (downAOk && downBOk) {
                            if (u0 > 1.0 && std::abs(u1) < 1.0) {
                                pg.tailGeomU0Pos[wi].fill(rVN, qMax, u0, w);
                                if (q0_40 && q1_40) pg.raw40TailGeomU0Pos[wi].fill(rVN, qMax, u0, w);
                                if (std::isfinite(zu0) && zu0 > 2.0) {
                                    pg.tailGeomZu0Pos[wi].fill(rVN, qMax, zu0, w);
                                    if (q0_40 && q1_40) pg.raw40TailGeomZu0Pos[wi].fill(rVN, qMax, zu0, w);
                                }
                            }
                            if (u1 > 1.0 && std::abs(u0) < 1.0) {
                                pg.tailGeomU1Pos[wi].fill(rVN, qMax, u1, w);
                                if (q0_40 && q1_40) pg.raw40TailGeomU1Pos[wi].fill(rVN, qMax, u1, w);
                                if (std::isfinite(zu1) && zu1 > 2.0) {
                                    pg.tailGeomZu1Pos[wi].fill(rVN, qMax, zu1, w);
                                    if (q0_40 && q1_40) pg.raw40TailGeomZu1Pos[wi].fill(rVN, qMax, zu1, w);
                                }
                            }
                        }
                        if (downOk5) {
                            if (dt0 > 1.0 && std::abs(dt1) < 1.0) {
                                pg.tailGeomDt0Pos[wi].fill(rVN, qMax, dt0, w);
                                if (q0_40 && q1_40) pg.raw40TailGeomDt0Pos[wi].fill(rVN, qMax, dt0, w);
                            }
                            if (dt1 > 1.0 && std::abs(dt0) < 1.0) {
                                pg.tailGeomDt1Pos[wi].fill(rVN, qMax, dt1, w);
                                if (q0_40 && q1_40) pg.raw40TailGeomDt1Pos[wi].fill(rVN, qMax, dt1, w);
                            }
                        }
                    }
                }
            } else if (region == REG_CR_EDGE_VN) {
                rl.n_edge_vn_all += wiCnt;
                if (zoneAEra) rl.n_edge_vn_zonea_era += wiCnt;
                else rl.n_edge_vn_zoneb_era += wiCnt;
                if (zoneARaw) rl.n_edge_vn_zonea_raw40 += wiCnt;
                else rl.n_edge_vn_zoneb_raw40 += wiCnt;
            }

            // ── Compact Data Tree Retention Policy (§2.1C: V4 CR-Geom-Prompt at w=500!) ──
            float outWeight = v.vault_weight;
            bool isPromptSub = false;
            if (!isMC && !isCosmic) {
                const bool isVaultPromptAnchor = (v.vault_flags & kVaultFlagPromptAnchor) != 0;
                const bool inGeomCr = (region == REG_CR_GEOM_OUTER || region == REG_CR_GEOM_HITHETA);
                if (srcPartitionTag == 4 && inGeomCr && isVaultPromptAnchor && v.vault_weight > 1.0f) {
                    const double pCond = std::min(1.0, 0.002 * static_cast<double>(v.vault_weight));
                    if (deterministicUniform01(v.run, v.eventID, 0x7332323563727072ULL) >= pCond) {
                        return;
                    }
                    outWeight = static_cast<float>(static_cast<double>(v.vault_weight) / pCond);
                    isPromptSub = true;
                } else if (srcPartitionTag == 4 && (region == REG_KIN_SR || region == REG_CR_HALO_VN) &&
                           isVaultPromptAnchor && v.vault_weight > 1.0f) {
                    isPromptSub = true;
                } else if (srcPartitionTag == 5 && v.vault_weight > 1.0f) {
                    isPromptSub = true;
                }
            }

            // ── Populate s225_events row ─────────────────────────────────────────────────
            outRow = S225EventRow{};
            outRow.run = v.run;
            outRow.eventID = v.eventID;
            outRow.period_id = periodNameToId(covPeriod);
            outRow.sample_id = sampleId;
            outRow.region = region;
            outRow.vault_weight = outWeight;
            outRow.is_dead_vn_run = isDeadVnRun;
            outRow.is_prompt_sub = isPromptSub;

            const bool v2SatFlag = ((aux.v20Status >= 0) && ((static_cast<uint32_t>(aux.v20Status) & 4u) != 0u)) ||
                                   ((aux.v21Status >= 0) && ((static_cast<uint32_t>(aux.v21Status) & 4u) != 0u));
            outRow.v2_sat = v2SatFlag;
            outRow.unwrap_anom = (diag.unwrap_anomaly != 0);
            outRow.suspect_16ns = down.postTrimSuspect16Ns;
            outRow.passes_station_guard = (diag.passes_station_guard != 0);

            uint16_t fl = 0u;
            if (evtHasRedQ) fl |= kFlagHasRedQ;
            if (passPhysTrig) fl |= kFlagPassPhysTrig;
            if (downOk) fl |= kFlagDownOk;
            if (downAOk) fl |= kFlagDownAValid;
            if (downBOk) fl |= kFlagDownBValid;
            if (downA.valid && downA.nUsed >= 2) fl |= kFlagDownAGE2;
            if (downB.valid && downB.nUsed >= 2) fl |= kFlagDownBGE2;
            if (evt.channels[iVN0].valid) fl |= kFlagVn0Valid;
            if (evt.channels[iVN1].valid) fl |= kFlagVn1Valid;
            if (zoneAEra) { fl |= kFlagZoneARed; fl |= kFlagZoneAEra; }
            if (zoneARaw) fl |= kFlagZoneARaw;
            if (!za0Era) fl |= kFlagVn0ActiveEra;
            if (!za1Era) fl |= kFlagVn1ActiveEra;
            if (passLeadTrkNom) fl |= kFlagPassLeadTrk;
            if (passNomGeom) fl |= kFlagPassNominalSR;
            outRow.flags = fl;

            uint16_t fle = 0u;
            if (v2SatFlag) fle |= kExtV2Sat;
            if (outRow.unwrap_anom) fle |= kExtUnwrapAnom;
            if (outRow.suspect_16ns) fle |= kExtSuspect16Ns;
            if (outRow.passes_station_guard) fle |= kExtPassesStGuard;
            if (isPromptSub) fle |= kExtIsPromptSub;
            if (downOk5) fle |= kExtDownOk5;
            if (passCaloNuClean) fle |= kExtPassCaloNuClean;
            if (diag.pretrim_unwrap_anomaly != 0) fle |= kExtPreTrimUnwrap;
            if (diag.split_valid != 0) fle |= kExtSplitValid;
            if (!za0Raw) fle |= kExtVn0ActRaw40;
            if (!za1Raw) fle |= kExtVn1ActRaw40;
            if (hasVetoGm) fle |= kExtHasVetoGm;
            if (isPromptBothFits) fle |= kExtPromptBothFits;
            outRow.flags_ext = fle;

            outRow.dt0 = static_cast<float>(dt0);
            outRow.dt1 = static_cast<float>(dt1);
            outRow.sig_dt0 = static_cast<float>(sig0);
            outRow.sig_dt1 = static_cast<float>(sig1);
            outRow.pull0 = static_cast<float>(pull0);
            outRow.pull1 = static_cast<float>(pull1);
            outRow.u0 = static_cast<float>(u0);
            outRow.u1 = static_cast<float>(u1);
            outRow.zu0 = static_cast<float>(zu0);
            outRow.zu1 = static_cast<float>(zu1);
            outRow.dt_comb = backEra.valid ? static_cast<float>(backEra.dtCombNs) : kNaNF;
            outRow.z_comb = backEra.valid ? static_cast<float>(backEra.zComb) : kNaNF;
            outRow.dt10 = (std::isfinite(dt0) && std::isfinite(dt1)) ? static_cast<float>(dt1 - dt0) : kNaNF;
            outRow.dchi2_back = backEra.valid ? static_cast<float>(backEra.deltaChi2Back) : kNaNF;
            outRow.dt_comb_raw40 = backRaw.valid ? static_cast<float>(backRaw.dtCombNs) : kNaNF;
            outRow.z_comb_raw40 = backRaw.valid ? static_cast<float>(backRaw.zComb) : kNaNF;
            outRow.dchi2_back_raw40 = backRaw.valid ? static_cast<float>(backRaw.deltaChi2Back) : kNaNF;
            outRow.t0_down = down.valid ? static_cast<float>(down.t0Ns) : kNaNF;
            outRow.sig_t0_down = down.valid ? static_cast<float>(down.sigmaT0Ns) : kNaNF;
            outRow.chi2_ndof_down = static_cast<float>(c2nd);
            outRow.n_down_used = static_cast<Char_t>(std::clamp(diag.n_down_used, 0, 127));
            outRow.n_down_stations = static_cast<Char_t>(std::clamp(diag.n_down_stations, 0, 127));
            outRow.trim_shift_ns = diag.trim_shift_ns;
            outRow.max_station_spread = diag.max_station_spread;
            outRow.split_station_dt = diag.split_station_dt;
            outRow.split_station_pull = diag.split_station_pull;

            if (tk.validPos[3] && std::isfinite(tk.y[3])) {
                const double r01 = raw[static_cast<int>(TimingChannel::Timing01)].pairDiffResidNs;
                const double r23 = raw[static_cast<int>(TimingChannel::Timing23)].pairDiffResidNs;
                if (tk.y[3] > 20.0) outRow.r_lr_tim = static_cast<float>(r23);
                else if (tk.y[3] < -20.0) outRow.r_lr_tim = static_cast<float>(r01);
                else if (std::isfinite(r01) && std::isfinite(r23)) outRow.r_lr_tim = static_cast<float>((tk.y[3] >= 0.0) ? r23 : r01);
                else outRow.r_lr_tim = std::isfinite(r23) ? static_cast<float>(r23) : static_cast<float>(r01);
            }

            if (isMC) {
                const auto evtUnsm = calib.calibrateMCEvent(
                    v.run, v.eventID, raw, false, true,
                    TimingCalib::McTargetEraPolicy::MatchedGeometryOnly, false);
                const auto covCacheUnsm = TimingCalibrator::buildEventCovarianceCache(evtUnsm, covModel);
                const auto downUnsm = TimingCalibrator::fitDownstreamReferenceModeCached(
                    evtUnsm, covCacheUnsm, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownWithPS23, 0u);
                if (downUnsm.valid && evtUnsm.channels[iVN0].valid) {
                    outRow.dt0_unsm = static_cast<float>(evtUnsm.channels[iVN0].tCalNs - downUnsm.t0Ns);
                }
                if (downUnsm.valid && evtUnsm.channels[iVN1].valid) {
                    outRow.dt1_unsm = static_cast<float>(evtUnsm.channels[iVN1].tCalNs - downUnsm.t0Ns);
                }
            }

            if (!isMC) {
                if (evt.channels[iVN0].valid && std::isfinite(evt.channels[iVN0].t2Ns)) {
                    double tb = 0.0, tw = 0.0, sg = 0.0;
                    if (calib.hasTofMaps() && raw[iVN0].validPos) {
                        calib.lookupPoint(covPeriod, iVN0, raw[iVN0].xMm, raw[iVN0].yMm, raw[iVN0].rawCharge, tb, tw, sg);
                    }
                    outRow.t_tw0_no2d = static_cast<float>(evt.channels[iVN0].t2Ns - tw);
                }
                if (evt.channels[iVN1].valid && std::isfinite(evt.channels[iVN1].t2Ns)) {
                    double tb = 0.0, tw = 0.0, sg = 0.0;
                    if (calib.hasTofMaps() && raw[iVN1].validPos) {
                        calib.lookupPoint(covPeriod, iVN1, raw[iVN1].xMm, raw[iVN1].yMm, raw[iVN1].rawCharge, tb, tw, sg);
                    }
                    outRow.t_tw1_no2d = static_cast<float>(evt.channels[iVN1].t2Ns - tw);
                }
            } else {
                if (evt.channels[iVN0].valid && std::isfinite(evt.channels[iVN0].tCalNs)) {
                    outRow.t_tw0_no2d = static_cast<float>(evt.channels[iVN0].tCalNs);
                }
                if (evt.channels[iVN1].valid && std::isfinite(evt.channels[iVN1].tCalNs)) {
                    outRow.t_tw1_no2d = static_cast<float>(evt.channels[iVN1].tCalNs);
                }
            }
            if (std::isfinite(outRow.t_tw0_no2d)) ++nFiniteTTw0No2d;

            outRow.rf_comb_dist0 = computeRfCombDist(dt0);
            outRow.rf_comb_dist1 = computeRfCombDist(dt1);
            outRow.bcid_phase0 = computeBcidPhase(dt0);
            outRow.bcid_phase1 = computeBcidPhase(dt1);

            outRow.q0_raw = static_cast<float>(raw[iVN0].rawCharge);
            outRow.q1_raw = static_cast<float>(raw[iVN1].rawCharge);
            outRow.q0_red = recQ0Red;
            outRow.q1_red = recQ1Red;
            outRow.w0 = static_cast<float>(raw[iVN0].width);
            outRow.w1 = static_cast<float>(raw[iVN1].width);
            outRow.vn0_status = aux.vn0Status;
            outRow.vn1_status = aux.vn1Status;
            outRow.vn0_sat = eval0.saturated;
            outRow.vn1_sat = eval1.saturated;

            outRow.dq_pileup_v20 = safeDiffF(v.pmt_q_raw[4], v.v20_charge);
            outRow.dq_pileup_v21 = safeDiffF(v.pmt_q_raw[5], v.v21_charge);
            outRow.dq_pileup_tim_bot = (std::isfinite(v.pmt_q_raw[6]) && std::isfinite(v.pmt_q_raw[7]) && std::isfinite(v.tim_bot_charge))
                ? ((v.pmt_q_raw[6] + v.pmt_q_raw[7]) - v.tim_bot_charge) : kNaNF;
            outRow.dq_pileup_tim_top = (std::isfinite(v.pmt_q_raw[8]) && std::isfinite(v.pmt_q_raw[9]) && std::isfinite(v.tim_top_charge))
                ? ((v.pmt_q_raw[8] + v.pmt_q_raw[9]) - v.tim_top_charge) : kNaNF;
            outRow.dq_pileup_ps0 = isBrokenPsP0013 ? kNaNF : safeDiffF(v.pmt_q_raw[10], v.ps0_charge);
            outRow.dq_pileup_ps1 = isBrokenPsP0013 ? kNaNF : safeDiffF(v.pmt_q_raw[11], v.ps1_charge);
            if (std::isfinite(outRow.dq_pileup_v20)) ++nFiniteDqV20;

            outRow.v10_q_raw = v.pmt_q_raw[2];
            outRow.v11_q_raw = hasNativeV11 ? v.pmt_q_raw[3] : kNaNF;
            outRow.v10_st = v.pmt_status[2];
            outRow.v11_st = hasNativeV11 ? v.pmt_status[3] : -1;
            outRow.v20_q_raw = v.pmt_q_raw[4];
            outRow.v21_q_raw = v.pmt_q_raw[5];
            outRow.v20_q_fit = v.v20_charge;
            outRow.v21_q_fit = v.v21_charge;
            outRow.ps0_q_raw = v.pmt_q_raw[10];
            outRow.ps1_q_raw = v.pmt_q_raw[11];
            outRow.ps0_q_eff = ps0Eff;
            outRow.ps1_q_eff = ps1Eff;
            outRow.tim_q_match = (tk.y[3] > 20.0) ? aux.timingTopCharge
                : ((tk.y[3] < -20.0) ? aux.timingBottomCharge : (aux.timingTopCharge + aux.timingBottomCharge));
            outRow.long_tracks = v.long_tracks;
            outRow.lead_pz0_gev = v.lead_pz0_gev;
            outRow.lead_p0_gev = v.lead_p0_gev;
            outRow.lead_q = v.lead_charge;
            outRow.lead_chi2_ndf = v.lead_chi2_ndf;
            outRow.lead_n_layers = static_cast<Char_t>(std::min<uint32_t>(127u, v.lead_n_layers));
            outRow.lead_ndof = v.lead_ndof;

            outRow.trk_x_vn = static_cast<float>(tk.x[0]);
            outRow.trk_y_vn = static_cast<float>(tk.y[0]);
            outRow.x_v1 = static_cast<float>(tk.x[1]);
            outRow.y_v1 = static_cast<float>(tk.y[1]);
            outRow.r_max = static_cast<float>(rMax);
            outRow.r_ift = static_cast<float>(rIFT);
            outRow.r_vn = static_cast<float>(rVN);
            outRow.theta_mrad = static_cast<float>(theta);
            outRow.crossing_angle = v.crossing_angle;

            // Stage 225 Contract-1 Full-Geometry Additions
            outRow.valid_pos_mask = static_cast<UChar_t>(v.valid_pos_mask);
            outRow.trk_x_ift  = tk.validPos[2] ? static_cast<float>(tk.x[2]) : kNaNF;
            outRow.trk_y_ift  = tk.validPos[2] ? static_cast<float>(tk.y[2]) : kNaNF;
            outRow.trk_x_trig = tk.validPos[3] ? static_cast<float>(tk.x[3]) : kNaNF;
            outRow.trk_y_trig = tk.validPos[3] ? static_cast<float>(tk.y[3]) : kNaNF;
            outRow.trk_x_ps0  = tk.validPos[4] ? static_cast<float>(tk.x[4]) : kNaNF;
            outRow.trk_y_ps0  = tk.validPos[4] ? static_cast<float>(tk.y[4]) : kNaNF;
            outRow.trk_x_ps1  = tk.validPos[5] ? static_cast<float>(tk.x[5]) : kNaNF;
            outRow.trk_y_ps1  = tk.validPos[5] ? static_cast<float>(tk.y[5]) : kNaNF;
            outRow.trk_x_mu0  = tk.validPos[6] ? static_cast<float>(tk.x[6]) : kNaNF;
            outRow.trk_y_mu0  = tk.validPos[6] ? static_cast<float>(tk.y[6]) : kNaNF;
            outRow.trk_x_mu1  = tk.validPos[7] ? static_cast<float>(tk.x[7]) : kNaNF;
            outRow.trk_y_mu1  = tk.validPos[7] ? static_cast<float>(tk.y[7]) : kNaNF;

            outRow.lead_px0_gev = v.lead_px0_gev;
            outRow.lead_py0_gev = v.lead_py0_gev;

            outRow.tim_bot_q_fit = v.tim_bot_charge;
            outRow.tim_top_q_fit = v.tim_top_charge;
            outRow.tim0_q_raw = v.pmt_q_raw[6];
            outRow.tim1_q_raw = v.pmt_q_raw[7];
            outRow.tim2_q_raw = v.pmt_q_raw[8];
            outRow.tim3_q_raw = v.pmt_q_raw[9];
            if (tk.validPos[3] && std::isfinite(tk.y[3])) {
                if (tk.y[3] > 20.0) {
                    outRow.tim_q_offhem = v.tim_bot_charge;
                } else if (tk.y[3] < -20.0) {
                    outRow.tim_q_offhem = v.tim_top_charge;
                } else if (std::isfinite(v.tim_bot_charge) && std::isfinite(v.tim_top_charge)) {
                    outRow.tim_q_offhem = std::min(v.tim_bot_charge, v.tim_top_charge);
                } else {
                    outRow.tim_q_offhem = kNaNF;
                }
            }

            outRow.ps2_q_raw = hasPs23 ? v.pmt_q_raw[12] : kNaNF;
            outRow.ps3_q_raw = hasPs23 ? v.pmt_q_raw[13] : kNaNF;
            outRow.mu0_q_raw = hasMuon ? v.pmt_q_raw[14] : kNaNF;
            outRow.mu1_q_raw = hasMuon ? v.pmt_q_raw[15] : kNaNF;
            outRow.gm0_q_raw = hasVetoGm ? v.gm_q_raw[0] : kNaNF;
            outRow.gm1_q_raw = hasVetoGm ? v.gm_q_raw[1] : kNaNF;
            outRow.gm0_status = hasVetoGm ? v.gm_status[0] : -1;
            outRow.gm1_status = hasVetoGm ? v.gm_status[1] : -1;
            if (hasVetoGm && down.valid) {
                if (TimingCalibrator::isGoodTimingWaveformStatus(v.gm_status[0]) && std::isfinite(v.gm_loc[0])) {
                    outRow.gm0_dt = static_cast<float>(static_cast<double>(v.gm_loc[0]) - down.t0Ns);
                }
                if (TimingCalibrator::isGoodTimingWaveformStatus(v.gm_status[1]) && std::isfinite(v.gm_loc[1])) {
                    outRow.gm1_dt = static_cast<float>(static_cast<double>(v.gm_loc[1]) - down.t0Ns);
                }
            }

            // GENIE truth & compact F7 scalars (indices verified against ml/configs/audited_features.json)
            if (isGenie && gevPtr) {
                const auto& g = *gevPtr;
                outRow.genie_class = static_cast<Char_t>(g.genie_class);
                outRow.in_lead_block = static_cast<Char_t>(g.in_lead_block);
                outRow.primary_valid = static_cast<Char_t>(g.primary_valid);
                outRow.confirmed = static_cast<Char_t>(g.confirmed);
                outRow.truth_pdg = g.truth_pdg;
                outRow.truth_bin30_m12 = g.truth_bin30_m12;
                outRow.truth_bin30_p12 = g.truth_bin30_p12;
                outRow.incoming_px_mev = g.incoming_px_mev;
                outRow.incoming_py_mev = g.incoming_py_mev;
                outRow.incoming_pz_mev = g.incoming_pz_mev;
                outRow.truth_E_gev = g.truth_E_gev;
                outRow.truth_pz_mu_gev = g.truth_pz_mu_gev;
                outRow.truth_y_inel = g.truth_y_inel;
                outRow.truth_x_mm = g.truth_x_mm;
                outRow.truth_y_mm = g.truth_y_mm;
                outRow.truth_z_mm = g.truth_z_mm;
                outRow.truth_r_mm = g.truth_r_mm;
                // Exact ConsumerT5 z_misalign seed (ConsumerT4T5T6.cxx:1831)
                outRow.z_misalign = static_cast<float>(
                    deterministicStdNormal(v.run, v.eventID, 0xd1cefa3411223344ULL));
                outRow.has_x_ml = static_cast<Char_t>(g.has_x_ml ? 1 : 0);
                if (g.has_x_ml != 0) {
                    // audited_features.json:
                    //   idx 17..20 = nClusters0..3
                    //   idx 41     = ML_calo_total_E_EM_GeV
                    //   idx 60     = ML_track_z_atMaxRadius_mm (sentinel 999999)
                    outRow.f7_calo_e_tot_gev = std::isfinite(g.x_ml[41]) ? g.x_ml[41] : kNaNF;
                    if (std::isfinite(g.x_ml[17]) && std::isfinite(g.x_ml[18]) &&
                        std::isfinite(g.x_ml[19]) && std::isfinite(g.x_ml[20])) {
                        outRow.f7_n_clusters_tot = g.x_ml[17] + g.x_ml[18] + g.x_ml[19] + g.x_ml[20];
                    }
                    outRow.f7_z_at_max_r_mm =
                        (std::isfinite(g.x_ml[60]) && g.x_ml[60] != 999999.0f) ? g.x_ml[60] : kNaNF;
                }
            }

            outTree->Fill();
            ++nEventsSaved;
            if (srcPartitionTag == 3) ++nV3Saved;
            else if (srcPartitionTag == 4) ++nV4Saved;
            else if (srcPartitionTag == 5) ++nV5Saved;
            else if (srcPartitionTag == 6) ++nV6Saved;
            else if (srcPartitionTag == 7) ++nV7Saved;

            if (region == REG_KIN_SR && zoneAEra) ++nSrZoneASaved;
            else if (region == REG_CR_GEOM_OUTER || region == REG_CR_GEOM_HITHETA) ++nCrGeomSaved;
            else if (region == REG_CR_LOWPZ) ++nCrLowPzSaved;
            else if (region == REG_CR_LOWPZ_OUTER) ++nCrLowPzOuterSaved;
            else if (region == REG_CR_EDGE_VN) ++nCrEdgeSaved;
            else if (region == REG_CR_HALO_VN) ++nCrHaloVnSaved;
            else if (region == REG_RELAXED_SR_ONLY) ++nRelaxedSrSaved;
            else if (region == REG_NONCOLL_B1 || region == REG_NONCOLL_UNP || region == REG_NONCOLL_EMP) ++nNonCollSaved;
        };

        // ── Process all input Vault files ─────────────────────────────────────────
        for (const auto& vfPath : vaultFiles) {
            const std::string openPath = ScannerIo::normalizeEosToXrootd(vfPath);
            std::unique_ptr<TFile> vf(TFile::Open(openPath.c_str(), "READ"));
            if (!vf || vf->IsZombie()) {
                throw std::runtime_error("Cannot open Vault ROOT file: " + vfPath);
            }

            // 1) V1 Run Ledger
            if (auto* tV1 = vf->Get<TTree>("vault_v1_run_ledger")) {
                VaultV1RunLedgerRow r{};
                std::string perBuf, fhBuf;
                std::string* perPtr = &perBuf;
                std::string* fhPtr = &fhBuf;
                UnifiedTiming::attachVaultV1LedgerBranchesRead(tV1, r, perPtr, fhPtr);
                const Long64_t nEnt = tV1->GetEntries();
                for (Long64_t i = 0; i < nEnt; ++i) {
                    if (tV1->GetEntry(i) <= 0) continue;
                    r.period = perBuf;
                    r.fill_hist = fhBuf;
                    mergedLedger[r.run].mergeV1(r);
                    ++nV1RowsRead;
                }
                tV1->ResetBranchAddresses();
            }

            // 2) V1 B5 Accidental 2D Grids (verbatim)
            if (!isGenieSample) {
                if (auto* dB5 = vf->GetDirectory("v1_acc_b5")) {
                    TIter nextKey(dB5->GetListOfKeys());
                    while (auto* key = static_cast<TKey*>(nextKey())) {
                        auto* dPer = dynamic_cast<TDirectory*>(dB5->Get(key->GetName()));
                        if (!dPer) continue;
                        const std::string perName(dPer->GetName());
                        auto& bg = mergedB5[perName];
                        bg.init();
                        for (int wi = 0; wi < kNWCap; ++wi) {
                            const std::string suf(kWCapNames[wi]);
                            std::unique_ptr<TH2D> hB1_0(dPer->Get<TH2D>(("h_acc_beam1_vn0_" + suf).c_str()));
                            std::unique_ptr<TH2D> hB1_1(dPer->Get<TH2D>(("h_acc_beam1_vn1_" + suf).c_str()));
                            std::unique_ptr<TH2D> hEU_0(dPer->Get<TH2D>(("h_acc_empunp_vn0_" + suf).c_str()));
                            std::unique_ptr<TH2D> hEU_1(dPer->Get<TH2D>(("h_acc_empunp_vn1_" + suf).c_str()));
                            bg.accBeam1Vn0[wi].addFromTH2D(hB1_0.get());
                            bg.accBeam1Vn1[wi].addFromTH2D(hB1_1.get());
                            bg.accEmpUnpVn0[wi].addFromTH2D(hEU_0.get());
                            bg.accEmpUnpVn1[wi].addFromTH2D(hEU_1.get());
                        }
                    }
                }
            }

            // 3) V7 GENIE Truth Denominators (verbatim)
            if (isGenieSample) {
                if (auto* tTr = vf->Get<TTree>("vault_v7_truth_denoms")) {
                    TruthDenomRow tr{};
                    if (tTr->GetBranch("run")) tTr->SetBranchAddress("run", &tr.run);
                    if (tTr->GetBranch("bin30_box_m12")) tTr->SetBranchAddress("bin30_box_m12", tr.bin30BoxM12.data());
                    if (tTr->GetBranch("bin30_lead_m12")) tTr->SetBranchAddress("bin30_lead_m12", tr.bin30LeadM12.data());
                    if (tTr->GetBranch("bin30_box_p12")) tTr->SetBranchAddress("bin30_box_p12", tr.bin30BoxP12.data());
                    if (tTr->GetBranch("bin30_lead_p12")) tTr->SetBranchAddress("bin30_lead_p12", tr.bin30LeadP12.data());
                    if (tTr->GetBranch("fid_E_nu")) tTr->SetBranchAddress("fid_E_nu", tr.fidEnu.data());
                    if (tTr->GetBranch("fid_pz_mu")) tTr->SetBranchAddress("fid_pz_mu", tr.fidPzMu.data());
                    if (tTr->GetBranch("fid_y_inel")) tTr->SetBranchAddress("fid_y_inel", tr.fidYInel.data());
                    if (tTr->GetBranch("fid_z_vtx")) tTr->SetBranchAddress("fid_z_vtx", tr.fidZVtx.data());
                    if (tTr->GetBranch("fid_r_vtx")) tTr->SetBranchAddress("fid_r_vtx", tr.fidRVtx.data());
                    if (tTr->GetBranch("fid_q_mu")) tTr->SetBranchAddress("fid_q_mu", tr.fidQMu.data());
                    const Long64_t nEnt = tTr->GetEntries();
                    for (Long64_t i = 0; i < nEnt; ++i) {
                        if (tTr->GetEntry(i) <= 0) continue;
                        auto& dst = mergedTruth[tr.run];
                        dst.run = tr.run;
                        dst.mergeFrom(tr);
                    }
                    tTr->ResetBranchAddresses();
                }
            }

            // 4) Physics Trees: V3 + V4 + V5 (Data), V3 (Cosmic), V6 (FLUKA), V7 (GENIE)
            if (isDataSample || isCosmicSample) {
                const std::vector<std::pair<const char*, int>> trees = isDataSample
                    ? std::vector<std::pair<const char*, int>>{
                          {"vault_v3_data_disjoint", 3},
                          {"vault_v4_data_tails_and_prompt", 4},
                          {"vault_v5_dctr_lowpz", 5}}
                    : std::vector<std::pair<const char*, int>>{
                          {"vault_v3_data_disjoint", 3}};
                for (const auto& [tname, ptag] : trees) {
                    auto* tree = vf->Get<TTree>(tname);
                    if (!tree) continue;
                    VaultPhysicsEvent ev{};
                    UnifiedTiming::attachVaultPhysicsBranchesRead(tree, ev);
                    const Long64_t nEnt = tree->GetEntries();
                    const Long64_t nLim = (args.maxEvents > 0 && nEnt > args.maxEvents) ? args.maxEvents : nEnt;
                    for (Long64_t i = 0; i < nLim; ++i) {
                        if (tree->GetEntry(i) <= 0) continue;
                        if (ptag == 3) ++nV3Read;
                        else if (ptag == 4) ++nV4Read;
                        else if (ptag == 5) ++nV5Read;
                        processEvent(ev, nullptr, ptag);
                    }
                    tree->ResetBranchAddresses();
                }
            } else if (isFlukaSample) {
                if (auto* tree = vf->Get<TTree>("vault_v6_fluka_mc")) {
                    VaultPhysicsEvent ev{};
                    UnifiedTiming::attachVaultPhysicsBranchesRead(tree, ev);
                    const Long64_t nEnt = tree->GetEntries();
                    const Long64_t nLim = (args.maxEvents > 0 && nEnt > args.maxEvents) ? args.maxEvents : nEnt;
                    for (Long64_t i = 0; i < nLim; ++i) {
                        if (tree->GetEntry(i) <= 0) continue;
                        ++nV6Read;
                        processEvent(ev, nullptr, 6);
                    }
                    tree->ResetBranchAddresses();
                }
            } else if (isGenieSample) {
                if (auto* tree = vf->Get<TTree>("vault_v7_genie_mc")) {
                    VaultGenieEvent gev{};
                    UnifiedTiming::attachVaultGenieBranchesRead(tree, gev);
                    const Long64_t nEnt = tree->GetEntries();
                    const Long64_t nLim = (args.maxEvents > 0 && nEnt > args.maxEvents) ? args.maxEvents : nEnt;
                    for (Long64_t i = 0; i < nLim; ++i) {
                        if (tree->GetEntry(i) <= 0) continue;
                        ++nV7Read;
                        processEvent(gev.base, &gev, 7);
                    }
                    tree->ResetBranchAddresses();
                }
            }
        }

        // ── Write all output trees & histograms to outFile ────────────────────────
        outFile->cd();
        outTree->Write();

        // Write merged run_ledger tree (verbatim)
        TTree* ledgerTree = new TTree("run_ledger", "Stage 225 merged V1 ledger and unprescaled T5/NoRedQ denominators");
        MergedRunLedger lr{};
        UnifiedTiming::attachVaultV1LedgerBranchesWrite(ledgerTree, lr.v1);
        ledgerTree->Branch("n_blinded_extractor", &lr.n_blinded_extractor);
        ledgerTree->Branch("n_sr_zonea_red30", &lr.n_sr_zonea_red30);
        ledgerTree->Branch("n_sr_zonea_raw40", &lr.n_sr_zonea_raw40);
        ledgerTree->Branch("n_sr_zonea_era", &lr.n_sr_zonea_era);
        ledgerTree->Branch("n_sr_prompt_2hit_u1p0", &lr.n_sr_prompt_2hit_u1p0);
        ledgerTree->Branch("n_sr_prompt_2hit_dt1p0", &lr.n_sr_prompt_2hit_dt1p0);
        ledgerTree->Branch("n_sr_1hit0_era", &lr.n_sr_1hit0_era);
        ledgerTree->Branch("n_sr_1hit1_era", &lr.n_sr_1hit1_era);
        ledgerTree->Branch("n_sr_1hit0_raw40", &lr.n_sr_1hit0_raw40);
        ledgerTree->Branch("n_sr_1hit1_raw40", &lr.n_sr_1hit1_raw40);
        ledgerTree->Branch("n_geom_all", &lr.n_geom_all);
        ledgerTree->Branch("n_geom_zonea_era", &lr.n_geom_zonea_era);
        ledgerTree->Branch("n_geom_zonea_raw40", &lr.n_geom_zonea_raw40);
        ledgerTree->Branch("n_geom_prompt_2hit_u1p0", &lr.n_geom_prompt_2hit_u1p0);
        ledgerTree->Branch("n_geom_prompt_2hit_dt1p0", &lr.n_geom_prompt_2hit_dt1p0);
        ledgerTree->Branch("n_edge_vn_all", &lr.n_edge_vn_all);
        ledgerTree->Branch("n_edge_vn_zonea_era", &lr.n_edge_vn_zonea_era);
        ledgerTree->Branch("n_edge_vn_zoneb_era", &lr.n_edge_vn_zoneb_era);
        ledgerTree->Branch("n_edge_vn_zonea_raw40", &lr.n_edge_vn_zonea_raw40);
        ledgerTree->Branch("n_edge_vn_zoneb_raw40", &lr.n_edge_vn_zoneb_raw40);
        for (const auto& [r, st] : mergedLedger) {
            lr = st;
            ledgerTree->Fill();
        }
        ledgerTree->Write();

        // Write exact unprescaled ABCD 2D/3D grids, v1_acc_b5, and Stage 225 tomo_<period>/ histograms
        if (!isGenieSample) {
            for (const auto& [per, g] : mergedAbcd) {
                TDirectory* pdir = outFile->mkdir(("period_" + per).c_str());
                pdir->cd();
                for (int wi = 0; wi < kNWCap; ++wi) {
                    const std::string wn(kWCapNames[wi]);
                    g.denSrU[wi].toTH2D("h_den_sr_u_" + wn, "SR prompt u (q>=30);r_VN;Q_max")->Write();
                    g.denSrDt[wi].toTH2D("h_den_sr_dt_" + wn, "SR prompt dt (q>=30);r_VN;Q_max")->Write();
                    g.denGeomU[wi].toTH2D("h_den_geom_u_" + wn, "CR-Geom prompt u (q>=30);r_VN;Q_max")->Write();
                    g.denGeomDt[wi].toTH2D("h_den_geom_dt_" + wn, "CR-Geom prompt dt (q>=30);r_VN;Q_max")->Write();
                    g.tailGeomU0Pos[wi].toTH3D("h_tail_geom_u0_pos_" + wn, "CR-Geom u0+ (q>=30);r_VN;Q_max;u0")->Write();
                    g.tailGeomU1Pos[wi].toTH3D("h_tail_geom_u1_pos_" + wn, "CR-Geom u1+ (q>=30);r_VN;Q_max;u1")->Write();
                    g.tailGeomDt0Pos[wi].toTH3D("h_tail_geom_dt0_pos_" + wn, "CR-Geom dt0+ (q>=30);r_VN;Q_max;dt0")->Write();
                    g.tailGeomDt1Pos[wi].toTH3D("h_tail_geom_dt1_pos_" + wn, "CR-Geom dt1+ (q>=30);r_VN;Q_max;dt1")->Write();
                    g.tailGeomZu0Pos[wi].toTH3D("h_tail_geom_zu0_pos_" + wn, "CR-Geom zu0+ (q>=30);r_VN;Q_max;zu0")->Write();
                    g.tailGeomZu1Pos[wi].toTH3D("h_tail_geom_zu1_pos_" + wn, "CR-Geom zu1+ (q>=30);r_VN;Q_max;zu1")->Write();
                    g.tailSrU0Neg[wi].toTH3D("h_tail_sr_u0_neg_" + wn, "SR u0- (q>=30);r_VN;Q_max;|u0|")->Write();
                    g.tailSrU1Neg[wi].toTH3D("h_tail_sr_u1_neg_" + wn, "SR u1- (q>=30);r_VN;Q_max;|u1|")->Write();
                    g.tailSrDt0Neg[wi].toTH3D("h_tail_sr_dt0_neg_" + wn, "SR dt0- (q>=30);r_VN;Q_max;|dt0|")->Write();
                    g.tailSrDt1Neg[wi].toTH3D("h_tail_sr_dt1_neg_" + wn, "SR dt1- (q>=30);r_VN;Q_max;|dt1|")->Write();
                    g.tailSrZu0Neg[wi].toTH3D("h_tail_sr_zu0_neg_" + wn, "SR zu0- (q>=30);r_VN;Q_max;|zu0|")->Write();
                    g.tailSrZu1Neg[wi].toTH3D("h_tail_sr_zu1_neg_" + wn, "SR zu1- (q>=30);r_VN;Q_max;|zu1|")->Write();

                    g.raw40DenSrU[wi].toTH2D("h_raw40_den_sr_u_" + wn, "SR prompt u (raw40);r_VN;Q_max")->Write();
                    g.raw40DenSrDt[wi].toTH2D("h_raw40_den_sr_dt_" + wn, "SR prompt dt (raw40);r_VN;Q_max")->Write();
                    g.raw40DenGeomU[wi].toTH2D("h_raw40_den_geom_u_" + wn, "CR-Geom prompt u (raw40);r_VN;Q_max")->Write();
                    g.raw40DenGeomDt[wi].toTH2D("h_raw40_den_geom_dt_" + wn, "CR-Geom prompt dt (raw40);r_VN;Q_max")->Write();
                    g.raw40TailGeomU0Pos[wi].toTH3D("h_raw40_tail_geom_u0_pos_" + wn, "CR-Geom u0+ (raw40);r_VN;Q_max;u0")->Write();
                    g.raw40TailGeomU1Pos[wi].toTH3D("h_raw40_tail_geom_u1_pos_" + wn, "CR-Geom u1+ (raw40);r_VN;Q_max;u1")->Write();
                    g.raw40TailGeomDt0Pos[wi].toTH3D("h_raw40_tail_geom_dt0_pos_" + wn, "CR-Geom dt0+ (raw40);r_VN;Q_max;dt0")->Write();
                    g.raw40TailGeomDt1Pos[wi].toTH3D("h_raw40_tail_geom_dt1_pos_" + wn, "CR-Geom dt1+ (raw40);r_VN;Q_max;dt1")->Write();
                    g.raw40TailGeomZu0Pos[wi].toTH3D("h_raw40_tail_geom_zu0_pos_" + wn, "CR-Geom zu0+ (raw40);r_VN;Q_max;zu0")->Write();
                    g.raw40TailGeomZu1Pos[wi].toTH3D("h_raw40_tail_geom_zu1_pos_" + wn, "CR-Geom zu1+ (raw40);r_VN;Q_max;zu1")->Write();
                    g.raw40TailSrU0Neg[wi].toTH3D("h_raw40_tail_sr_u0_neg_" + wn, "SR u0- (raw40);r_VN;Q_max;|u0|")->Write();
                    g.raw40TailSrU1Neg[wi].toTH3D("h_raw40_tail_sr_u1_neg_" + wn, "SR u1- (raw40);r_VN;Q_max;|u1|")->Write();
                    g.raw40TailSrDt0Neg[wi].toTH3D("h_raw40_tail_sr_dt0_neg_" + wn, "SR dt0- (raw40);r_VN;Q_max;|dt0|")->Write();
                    g.raw40TailSrDt1Neg[wi].toTH3D("h_raw40_tail_sr_dt1_neg_" + wn, "SR dt1- (raw40);r_VN;Q_max;|dt1|")->Write();
                    g.raw40TailSrZu0Neg[wi].toTH3D("h_raw40_tail_sr_zu0_neg_" + wn, "SR zu0- (raw40);r_VN;Q_max;|zu0|")->Write();
                    g.raw40TailSrZu1Neg[wi].toTH3D("h_raw40_tail_sr_zu1_neg_" + wn, "SR zu1- (raw40);r_VN;Q_max;|zu1|")->Write();
                }
                outFile->cd();
            }

            if (!mergedB5.empty()) {
                TDirectory* dB5 = outFile->mkdir("v1_acc_b5");
                for (const auto& [per, bg] : mergedB5) {
                    TDirectory* dp = dB5->mkdir(per.c_str());
                    dp->cd();
                    for (int wi = 0; wi < kNWCap; ++wi) {
                        const std::string wn(kWCapNames[wi]);
                        bg.accBeam1Vn0[wi].toTH2D("h_acc_beam1_vn0_" + wn, "Beam1 VN0 accidental;dt;q0_raw")->Write();
                        bg.accBeam1Vn1[wi].toTH2D("h_acc_beam1_vn1_" + wn, "Beam1 VN1 accidental;dt;q1_raw")->Write();
                        bg.accEmpUnpVn0[wi].toTH2D("h_acc_empunp_vn0_" + wn, "Emp/Unp VN0 accidental;dt;q0_raw")->Write();
                        bg.accEmpUnpVn1[wi].toTH2D("h_acc_empunp_vn1_" + wn, "Emp/Unp VN1 accidental;dt;q1_raw")->Write();
                    }
                }
                outFile->cd();
            }

            // Write Stage 225 unprescaled pre-thinning tomography histograms under tomo_<period>/
            if (!isCosmicSample) {
                for (const auto& [per, tm] : mergedTomo) {
                    TDirectory* tdir = outFile->mkdir(("tomo_" + per).c_str());
                    tdir->cd();
                    tm.iftOctR.toTH2D("h_tomo_ift_oct_r", "IFT 8-octant bore tomography;phi_IFT [rad];r_IFT [mm]")->Write();
                    tm.iftOctRW2.toTH2D("h_tomo_ift_oct_r_w2", "IFT 8-octant bore tomography sum_w2;phi_IFT [rad];r_IFT [mm]")->Write();
                    tm.iftXy.toTH2D("h_tomo_ift_xy", "IFT 2D XY prompt map;x_IFT [mm];y_IFT [mm]")->Write();
                    tm.timSplitY.toTH2D("h_tomo_tim_split_y", "Timing split-line vs y_trig;y_trig [mm];col")->Write();
                    tm.rmaxHalbach.toTH3D("h_tomo_rmax_halbach", "Halbach r_max vs (p0,q);r_max [mm];p0 [GeV];q")->Write();
                    tm.vnOctRPass.toTH2D("h_tomo_vn_oct_r_pass", "VetoNu 8-octant edge pass;phi_VN [rad];r_VN [mm]")->Write();
                    tm.vnOctRTot.toTH2D("h_tomo_vn_oct_r_tot", "VetoNu 8-octant edge tot;phi_VN [rad];r_VN [mm]")->Write();
                    tm.vnOctRPassW2.toTH2D("h_tomo_vn_oct_r_pass_w2", "VetoNu 8-octant edge pass sum_w2;phi_VN [rad];r_VN [mm]")->Write();
                    tm.vnOctRTotW2.toTH2D("h_tomo_vn_oct_r_tot_w2", "VetoNu 8-octant edge tot sum_w2;phi_VN [rad];r_VN [mm]")->Write();
                    tm.nlayersRP.toTH3D("h_tomo_nlayers_r_p", "SCT n_layers vs (r_max,p0);n_layers;r_max [mm];p0 [GeV]")->Write();
                    tm.qAsymmInvP.toTH3D("h_tomo_q_asymm_invp", "mu+/mu- vs 1/p0 moments;q;1/p0 [GeV^-1];slice")->Write();
                    tm.bridge2526.toTH1D("h_tomo_bridge_2526", "2025-2026 PS2/3+Muon0/1 bridge & p0013 audit;bin").Write();
                    outFile->cd();
                }
            }
        }

        // Write verbatim merged v7_truth_denoms
        if (isGenieSample) {
            TTree* tt = new TTree("v7_truth_denoms", "Stage 225 merged GENIE 30-bin & 6D fiducial truth denominators");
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
            for (const auto& [r, th] : mergedTruth) {
                tr = th;
                tr.run = r;
                tt->Fill();
            }
            tt->Write();
        }

        outFile->Close();

        const double wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

        json summary;
        summary["tool"] = "s225_vault_fullgeom_extractor";
        summary["guard_version"] = TimingBlinding::kGuardVersion;
        summary["sample"] = args.sample;
        summary["n_input_files"] = vaultFiles.size();
        summary["output_root"] = args.outputPath;
        summary["n_v1_rows_read"] = nV1RowsRead;
        summary["n_runs_ledger"] = mergedLedger.size();
        summary["n_v3_read"] = nV3Read;
        summary["n_v4_read"] = nV4Read;
        summary["n_v5_read"] = nV5Read;
        summary["n_v6_read"] = nV6Read;
        summary["n_v7_read"] = nV7Read;
        summary["n_v3_saved"] = nV3Saved;
        summary["n_v4_saved"] = nV4Saved;
        summary["n_v5_saved"] = nV5Saved;
        summary["n_v6_saved"] = nV6Saved;
        summary["n_v7_saved"] = nV7Saved;
        summary["n_events_saved"] = nEventsSaved;
        summary["n_sr_zonea_saved"] = nSrZoneASaved;
        summary["n_cr_geom_saved"] = nCrGeomSaved;
        summary["n_cr_lowpz_saved"] = nCrLowPzSaved;
        summary["n_cr_lowpz_outer_saved"] = nCrLowPzOuterSaved;
        summary["n_cr_edge_saved"] = nCrEdgeSaved;
        summary["n_cr_halo_vn_saved"] = nCrHaloVnSaved;
        summary["n_relaxed_sr_saved"] = nRelaxedSrSaved;
        summary["n_noncoll_saved"] = nNonCollSaved;
        summary["n_tomo_prompt_filled"] = nTomoPromptFilled;
        summary["n_blinded_skipped"] = nBlindedSkipped;
        summary["blinding_leaked_data"] = blindingLeakedData;
        summary["n_finite_dq_pileup_v20"] = nFiniteDqV20;
        summary["n_finite_t_tw0_no2d"] = nFiniteTTw0No2d;
        summary["wall_seconds"] = wallSec;

        if (!args.summaryJsonPath.empty()) {
            const auto sp = std::filesystem::path(args.summaryJsonPath).parent_path();
            if (!sp.empty()) std::filesystem::create_directories(sp);
            std::ofstream ofs(args.summaryJsonPath);
            ofs << summary.dump(2) << "\n";
        }

        std::cout << "[s225_vault_fullgeom_extractor] sample=" << args.sample
                  << " files=" << vaultFiles.size()
                  << " saved=" << nEventsSaved
                  << " (V3=" << nV3Saved << ",V4=" << nV4Saved << ",V5=" << nV5Saved
                  << ",V6=" << nV6Saved << ",V7=" << nV7Saved
                  << ",LowPzOut=" << nCrLowPzOuterSaved << ",HaloVN=" << nCrHaloVnSaved
                  << ",RelaxMC=" << nRelaxedSrSaved << ",Tomo=" << nTomoPromptFilled << ")"
                  << " blinded_skipped=" << nBlindedSkipped
                  << " blinding_leaked_data=" << blindingLeakedData
                  << " wall=" << wallSec << "s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[s225_vault_fullgeom_extractor] FATAL: " << e.what() << "\n";
        return 1;
    }
}
