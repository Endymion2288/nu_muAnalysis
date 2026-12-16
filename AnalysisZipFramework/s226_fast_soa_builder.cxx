/**
 * Stage 226 WP1 — Compiled C++17 Bulk Tier-1 ROOT -> 64-Byte-Aligned SoA Cache Packer
 * (`s226_fast_soa_builder.cxx`, Schema 22601)
 *
 * Reads merged Tier-1 Vault ROOT files (`s226_vault_tier1_{data,fluka,genie}.root`)
 * on a single CPU core and emits:
 *   - `<out-dir>/s226_soa_{data,fluka,genie}.bin` : 64-byte-aligned Structure-of-Arrays
 *   - `<out-dir>/s226_soa_meta.bin`               : 64-byte-aligned float64 ABCD/B5/truth/tomo arrays
 *   - `<out-dir>/s226_soa_manifest.json`          : schema_version=22601, layouts, ledgers, edges, audit
 *
 * STRICT INVARIANTS:
 *   1. Strict IEEE-754 FP64/FP32 compilation (NO -ffast-math, Env B: LCG_109_cuda gcc13):
 *        source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
 *        g++ -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math \
 *            -IAnalysisZipFramework/include $(root-config --cflags) \
 *            AnalysisZipFramework/s226_fast_soa_builder.cxx \
 *            $(root-config --libs) -o build_s226/s226_fast_soa_builder
 *   2. Fail-closed Layer-1 Blinding Firewall on 100% of raw Data rows BEFORE any retention filter:
 *      invokes untouched `TimingBlinding::isBlindedSRZoneB` with BOTH `(rawQ, redQ)` AND
 *      `(rawQ, -1.0f)` plus no-PS2/3 sentinel, `down_valid`, `VN0/1`, and `CR-LowPz` (REG 8/11/13) checks.
 *      Immediately aborts (non-zero exit, prints "BLINDING VIOLATION" on stderr, NO manifest)
 *      on ANY leak!
 *   3. Exact 132 base / 154 GENIE columns (Schema 22601), lossless Data retention (including
 *      `REG_CR_LOWPZ_EDGE = 13`), 100% FLUKA & GENIE retention, and ALL `tomo_*` histograms
 *      (including `_w2` companions) packed under `samples.{data,fluka}.tomo_hists.<period>.<hname>`.
 *   4. Single CPU core execution (no ROOT::EnableImplicitMT).
 */

#include "PhysicsVaultSchema.h"
#include "TimingBlindingGuard.h"

#include <TDirectory.h>
#include <TFile.h>
#include <TH1.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TH3D.h>
#include <TKey.h>
#include <TLeaf.h>
#include <TROOT.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using json = nlohmann::json;

constexpr uint64_t kAlignBytes = 64ULL;
constexpr int kSchemaVersion = 22601;

constexpr int8_t kRegKinSR = 1;
constexpr int8_t kRegCrGeomOuter = 2;
constexpr int8_t kRegCrGeomHiTheta = 3;
constexpr int8_t kRegCrEdgeVn = 4;
constexpr int8_t kRegNonCollB1 = 5;
constexpr int8_t kRegNonCollUnp = 6;
constexpr int8_t kRegNonCollEmp = 7;
constexpr int8_t kRegCrLowPz = 8;
constexpr int8_t kRegRelaxedSrOnly = 9;
constexpr int8_t kRegCosmic = 10;
constexpr int8_t kRegCrLowPzOuter = 11;
constexpr int8_t kRegCrHaloVn = 12;
constexpr int8_t kRegCrLowPzEdge = 13;

constexpr uint16_t kFlagHasRedQ = 1u << 0;
constexpr uint16_t kFlagVn0Valid = 1u << 7;
constexpr uint16_t kFlagVn1Valid = 1u << 8;
constexpr uint16_t kFlagZoneARaw = 1u << 10;
constexpr uint16_t kFlagZoneAEra = 1u << 11;
constexpr uint16_t kFlagVn0ActiveEra = 1u << 12;
constexpr uint16_t kFlagVn1ActiveEra = 1u << 13;

constexpr uint16_t kExtBlindedNoPs23 = 1u << 13;

constexpr uint32_t kWaveBitOverflow = 1u << 2;
constexpr uint32_t kWaveBitGFitFailed = 1u << 4;

const std::unordered_set<int> kDeadVetoNuRuns = {20667, 20668, 20675, 20677};

// Standalone POD matching UnifiedConsumers.h:885-917 (zero extra link dependencies)
struct LocalTruthDenomRow {
    Int_t run{0};
    std::array<double, 30> bin30BoxM12{};
    std::array<double, 30> bin30LeadM12{};
    std::array<double, 30> bin30BoxP12{};
    std::array<double, 30> bin30LeadP12{};
    std::array<double, 24> fidEnu{};
    std::array<double, 24> fidPzMu{};
    std::array<double, 20> fidYInel{};
    std::array<double, 30> fidZVtx{};
    std::array<double, 20> fidRVtx{};
    std::array<double, 2> fidQMu{};

    void mergeFrom(const LocalTruthDenomRow& o) {
        auto addArr = [](auto& dst, const auto& src) {
            for (size_t i = 0; i < dst.size(); ++i) dst[i] += src[i];
        };
        addArr(bin30BoxM12, o.bin30BoxM12);
        addArr(bin30LeadM12, o.bin30LeadM12);
        addArr(bin30BoxP12, o.bin30BoxP12);
        addArr(bin30LeadP12, o.bin30LeadP12);
        addArr(fidEnu, o.fidEnu);
        addArr(fidPzMu, o.fidPzMu);
        addArr(fidYInel, o.fidYInel);
        addArr(fidZVtx, o.fidZVtx);
        addArr(fidRVtx, o.fidRVtx);
        addArr(fidQMu, o.fidQMu);
    }
};

struct NonCollBandCounts {
    uint64_t inc_q12_30{0}, inc_q30_40{0}, inc_q30_inf{0}, inc_q40_inf{0};
    uint64_t del_q12_30{0}, del_q30_40{0}, del_q30_inf{0}, del_q40_inf{0};

    void accumulate(const float q0, const float q1, const float dt0, const float dt1) noexcept {
        auto accumLayer = [&](float q, float dt) {
            if (!std::isfinite(q) || q < 12.0f) return;
            const bool del = std::isfinite(dt) && (dt > 1.4f);
            if (q < 30.0f) {
                ++inc_q12_30;
                if (del) ++del_q12_30;
            } else {
                ++inc_q30_inf;
                if (del) ++del_q30_inf;
                if (q < 40.0f) {
                    ++inc_q30_40;
                    if (del) ++del_q30_40;
                } else {
                    ++inc_q40_inf;
                    if (del) ++del_q40_inf;
                }
            }
        };
        accumLayer(q0, dt0);
        accumLayer(q1, dt1);
    }

    json toJson() const {
        return {
            {"inc_q12_30", inc_q12_30},
            {"inc_q30_40", inc_q30_40},
            {"inc_q30_inf", inc_q30_inf},
            {"inc_q40_inf", inc_q40_inf},
            {"del_q12_30", del_q12_30},
            {"del_q30_40", del_q30_40},
            {"del_q30_inf", del_q30_inf},
            {"del_q40_inf", del_q40_inf},
        };
    }
};

struct CliArgs {
    std::string inputDir{"/tmp/xcheng_s226_cache"};
    std::string outDir{"/tmp/xcheng_s226_cache"};
    std::string dataPath;
    std::string flukaPath;
    std::string geniePath;
    std::string manifestPath{"AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"};
    std::vector<std::string> samples{"data", "fluka", "genie"};
    int64_t maxEvents{-1};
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

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--input-dir <dir>] [--out-dir <dir>]"
              << " [--data <file>] [--fluka <file>] [--genie <file>]"
              << " [--manifest <run3_timing_manifest.json>]"
              << " [--samples data,fluka,genie] [--max-events <N>]\n";
}

CliArgs parseArgs(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--input-dir") a.inputDir = needVal(arg);
        else if (arg == "--out-dir") a.outDir = needVal(arg);
        else if (arg == "--data") a.dataPath = needVal(arg);
        else if (arg == "--fluka") a.flukaPath = needVal(arg);
        else if (arg == "--genie") a.geniePath = needVal(arg);
        else if (arg == "--manifest") a.manifestPath = needVal(arg);
        else if (arg == "--samples") a.samples = splitComma(needVal(arg));
        else if (arg == "--max-events") a.maxEvents = std::stoll(needVal(arg));
        else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    return a;
}

struct RunManifestInfo {
    bool present{false};
    bool timingValid{true};
    bool deadVetoNuHv{false};
    std::string period;
};

std::unordered_map<int, RunManifestInfo> loadManifestRuns(const std::string& path) {
    std::unordered_map<int, RunManifestInfo> out;
    if (path.empty() || !std::filesystem::exists(path)) return out;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open manifest JSON: " + path);
    }
    const json j = json::parse(ifs);
    if (j.contains("runs") && j.at("runs").is_object()) {
        for (auto it = j.at("runs").begin(); it != j.at("runs").end(); ++it) {
            const int rn = std::stoi(it.key());
            const auto& v = it.value();
            RunManifestInfo info;
            info.present = true;
            info.timingValid = v.value("timing_valid", true);
            info.deadVetoNuHv = v.value("dead_vetonu_hv", false);
            if (v.contains("period") && v.at("period").is_string()) {
                info.period = v.at("period").get<std::string>();
            }
            out[rn] = std::move(info);
        }
    }
    return out;
}

// Type-erased Structure-of-Arrays column container
struct SoaColumnBase {
    std::string name;
    std::string numpyDtype;
    size_t elemSize{0};
    virtual ~SoaColumnBase() = default;
    virtual void reserve(size_t n) = 0;
    virtual void pushFromInput() = 0;
    virtual size_t size() const = 0;
    virtual const void* dataPtr() const = 0;
    virtual void bindBranch(TTree* t) = 0;
};

template <typename T>
struct SoaColumn final : public SoaColumnBase {
    T* inPtr{nullptr};
    std::vector<T> buf;

    SoaColumn(std::string colName, std::string npDtype, T* inputSlot) : inPtr(inputSlot) {
        name = std::move(colName);
        numpyDtype = std::move(npDtype);
        elemSize = sizeof(T);
    }

    void reserve(size_t n) override { buf.reserve(n); }
    void pushFromInput() override { buf.push_back(*inPtr); }
    size_t size() const override { return buf.size(); }
    const void* dataPtr() const override { return buf.empty() ? nullptr : static_cast<const void*>(buf.data()); }

    void bindBranch(TTree* t) override {
        if (!t->GetBranch(name.c_str())) {
            throw std::runtime_error("Missing required branch in s226_events: " + name);
        }
        t->SetBranchStatus(name.c_str(), 1);
        const Int_t rc = t->SetBranchAddress(name.c_str(), inPtr);
        if (rc < 0) {
            throw std::runtime_error("SetBranchAddress failed for branch '" + name + "' (rc=" + std::to_string(rc) + ")");
        }
    }
};

// Specialization for Bool_t -> uint8_t storage (exact 1-byte NumPy bool layout)
struct SoaBoolColumn final : public SoaColumnBase {
    Bool_t* inPtr{nullptr};
    std::vector<uint8_t> buf;

    SoaBoolColumn(std::string colName, Bool_t* inputSlot) : inPtr(inputSlot) {
        name = std::move(colName);
        numpyDtype = "|b1";
        elemSize = 1;
    }

    void reserve(size_t n) override { buf.reserve(n); }
    void pushFromInput() override { buf.push_back((*inPtr) ? uint8_t{1} : uint8_t{0}); }
    size_t size() const override { return buf.size(); }
    const void* dataPtr() const override { return buf.empty() ? nullptr : static_cast<const void*>(buf.data()); }

    void bindBranch(TTree* t) override {
        if (!t->GetBranch(name.c_str())) {
            throw std::runtime_error("Missing required Bool branch in s226_events: " + name);
        }
        t->SetBranchStatus(name.c_str(), 1);
        const Int_t rc = t->SetBranchAddress(name.c_str(), inPtr);
        if (rc < 0) {
            throw std::runtime_error("SetBranchAddress failed for Bool branch '" + name + "' (rc=" + std::to_string(rc) + ")");
        }
    }
};

struct S226InputRow {
    // Meta & Region (14)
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

    // Timing & ABCD Axes (31)
    Float_t dt0{0.0f}, dt1{0.0f};
    Float_t sig_dt0{0.0f}, sig_dt1{0.0f};
    Float_t pull0{0.0f}, pull1{0.0f};
    Float_t u0{0.0f}, u1{0.0f};
    Float_t zu0{0.0f}, zu1{0.0f};
    Float_t dt_comb{0.0f}, z_comb{0.0f}, dt10{0.0f}, dchi2_back{0.0f};
    Float_t dt_comb_raw40{0.0f}, z_comb_raw40{0.0f}, dchi2_back_raw40{0.0f};
    Float_t t0_down{0.0f}, sig_t0_down{0.0f}, chi2_ndof_down{0.0f};
    Char_t n_down_used{0}, n_down_stations{0};
    Float_t trim_shift_ns{0.0f}, max_station_spread{0.0f};
    Float_t split_station_dt{0.0f}, split_station_pull{0.0f};
    Float_t r_lr_tim{0.0f};
    Float_t dt0_unsm{0.0f}, dt1_unsm{0.0f};
    Float_t t_tw0_no2d{0.0f}, t_tw1_no2d{0.0f};

    // RF Harmonic Comb (4)
    Float_t rf_comb_dist0{0.0f}, rf_comb_dist1{0.0f};
    Float_t bcid_phase0{0.0f}, bcid_phase1{0.0f};

    // VetoNu Charges & Width (10)
    Float_t q0_raw{0.0f}, q1_raw{0.0f};
    Float_t q0_red{-1.0f}, q1_red{-1.0f};
    Float_t w0{0.0f}, w1{0.0f};
    Int_t vn0_status{-1}, vn1_status{-1};
    Bool_t vn0_sat{false}, vn1_sat{false};

    // Vault-Native Downstream Pileup (6)
    Float_t dq_pileup_v20{0.0f};
    Float_t dq_pileup_v21{0.0f};
    Float_t dq_pileup_tim_bot{0.0f};
    Float_t dq_pileup_tim_top{0.0f};
    Float_t dq_pileup_ps0{0.0f};
    Float_t dq_pileup_ps1{0.0f};

    // Downstream Hadronic Shower & Track Features (20)
    Float_t v10_q_raw{0.0f}, v11_q_raw{0.0f};
    Int_t v10_st{-1}, v11_st{-1};
    Float_t v20_q_raw{0.0f}, v21_q_raw{0.0f};
    Float_t v20_q_fit{0.0f}, v21_q_fit{0.0f};
    Float_t ps0_q_raw{0.0f}, ps1_q_raw{0.0f};
    Float_t ps0_q_eff{0.0f}, ps1_q_eff{0.0f};
    Float_t tim_q_match{0.0f};
    Int_t long_tracks{0};
    Float_t lead_pz0_gev{0.0f}, lead_p0_gev{0.0f}, lead_q{0.0f};
    Float_t lead_chi2_ndf{0.0f};
    Char_t lead_n_layers{0};
    Float_t lead_ndof{0.0f};

    // Legacy Geometry (9)
    Float_t trk_x_vn{0.0f}, trk_y_vn{0.0f};
    Float_t x_v1{0.0f}, y_v1{0.0f};
    Float_t r_max{0.0f}, r_ift{0.0f}, r_vn{0.0f};
    Float_t theta_mrad{0.0f}, crossing_angle{0.0f};

    // Stage 225 Full-Geometry Contract-1 Additions (32 -> subtotal 126)
    UChar_t valid_pos_mask{0};
    Float_t trk_x_ift{0.0f}, trk_y_ift{0.0f};
    Float_t trk_x_trig{0.0f}, trk_y_trig{0.0f};
    Float_t trk_x_ps0{0.0f}, trk_y_ps0{0.0f};
    Float_t trk_x_ps1{0.0f}, trk_y_ps1{0.0f};
    Float_t trk_x_mu0{0.0f}, trk_y_mu0{0.0f};
    Float_t trk_x_mu1{0.0f}, trk_y_mu1{0.0f};
    Float_t lead_px0_gev{0.0f}, lead_py0_gev{0.0f};
    Float_t tim_bot_q_fit{0.0f}, tim_top_q_fit{0.0f};
    Float_t tim0_q_raw{0.0f}, tim1_q_raw{0.0f}, tim2_q_raw{0.0f}, tim3_q_raw{0.0f};
    Float_t tim_q_offhem{0.0f};
    Float_t ps2_q_raw{0.0f}, ps3_q_raw{0.0f};
    Float_t mu0_q_raw{0.0f}, mu1_q_raw{0.0f};
    Float_t gm0_q_raw{0.0f}, gm1_q_raw{0.0f};
    Int_t gm0_status{-1}, gm1_status{-1};
    Float_t gm0_dt{0.0f}, gm1_dt{0.0f};

    // Stage 226 Schema 22601 Additions (6 -> 132 base columns total)
    Float_t dy_tim_mm{0.0f};
    Bool_t is_tim_overlap{false};
    Float_t tim_q_offhem_phys{0.0f};
    Float_t tim_q_onhem_phys{0.0f};
    Float_t ps0_q_maxraw{0.0f};
    Float_t ps1_q_maxraw{0.0f};

    // GENIE Truth, 30-Bin Unfolding, & Compact F7 Scalars (22 -> 154 GENIE total)
    Char_t genie_class{0}, in_lead_block{0}, primary_valid{0}, confirmed{0};
    Short_t truth_pdg{0}, truth_bin30_m12{-1}, truth_bin30_p12{-1};
    Float_t incoming_px_mev{0.0f}, incoming_py_mev{0.0f}, incoming_pz_mev{0.0f};
    Float_t truth_E_gev{0.0f}, truth_pz_mu_gev{0.0f}, truth_y_inel{0.0f};
    Float_t truth_x_mm{0.0f}, truth_y_mm{0.0f}, truth_z_mm{0.0f}, truth_r_mm{0.0f};
    Float_t z_misalign{0.0f};
    Char_t has_x_ml{0};
    Float_t f7_calo_e_tot_gev{0.0f};
    Float_t f7_n_clusters_tot{0.0f};
    Float_t f7_z_at_max_r_mm{0.0f};
};

std::vector<std::unique_ptr<SoaColumnBase>> buildColumns(S226InputRow& r, bool isGenie) {
    std::vector<std::unique_ptr<SoaColumnBase>> cols;
    cols.reserve(isGenie ? 156 : 134);

    auto addI32 = [&](const char* n, Int_t* p) { cols.push_back(std::make_unique<SoaColumn<Int_t>>(n, "<i4", p)); };
    auto addI64 = [&](const char* n, Long64_t* p) { cols.push_back(std::make_unique<SoaColumn<Long64_t>>(n, "<i8", p)); };
    auto addI8  = [&](const char* n, Char_t* p) { cols.push_back(std::make_unique<SoaColumn<Char_t>>(n, "|i1", p)); };
    auto addU8  = [&](const char* n, UChar_t* p) { cols.push_back(std::make_unique<SoaColumn<UChar_t>>(n, "|u1", p)); };
    auto addI16 = [&](const char* n, Short_t* p) { cols.push_back(std::make_unique<SoaColumn<Short_t>>(n, "<i2", p)); };
    auto addU16 = [&](const char* n, UShort_t* p) { cols.push_back(std::make_unique<SoaColumn<UShort_t>>(n, "<u2", p)); };
    auto addF32 = [&](const char* n, Float_t* p) { cols.push_back(std::make_unique<SoaColumn<Float_t>>(n, "<f4", p)); };
    auto addBool = [&](const char* n, Bool_t* p) { cols.push_back(std::make_unique<SoaBoolColumn>(n, p)); };

    addI32("run", &r.run);
    addI64("eventID", &r.eventID);
    addI8("period_id", &r.period_id);
    addI8("sample_id", &r.sample_id);
    addI8("region", &r.region);
    addF32("vault_weight", &r.vault_weight);
    addU16("flags", &r.flags);
    addU16("flags_ext", &r.flags_ext);
    addBool("is_dead_vn_run", &r.is_dead_vn_run);
    addBool("is_prompt_sub", &r.is_prompt_sub);
    addBool("v2_sat", &r.v2_sat);
    addBool("unwrap_anom", &r.unwrap_anom);
    addBool("suspect_16ns", &r.suspect_16ns);
    addBool("passes_station_guard", &r.passes_station_guard);

    addF32("dt0", &r.dt0);
    addF32("dt1", &r.dt1);
    addF32("sig_dt0", &r.sig_dt0);
    addF32("sig_dt1", &r.sig_dt1);
    addF32("pull0", &r.pull0);
    addF32("pull1", &r.pull1);
    addF32("u0", &r.u0);
    addF32("u1", &r.u1);
    addF32("zu0", &r.zu0);
    addF32("zu1", &r.zu1);
    addF32("dt_comb", &r.dt_comb);
    addF32("z_comb", &r.z_comb);
    addF32("dt10", &r.dt10);
    addF32("dchi2_back", &r.dchi2_back);
    addF32("dt_comb_raw40", &r.dt_comb_raw40);
    addF32("z_comb_raw40", &r.z_comb_raw40);
    addF32("dchi2_back_raw40", &r.dchi2_back_raw40);
    addF32("t0_down", &r.t0_down);
    addF32("sig_t0_down", &r.sig_t0_down);
    addF32("chi2_ndof_down", &r.chi2_ndof_down);
    addI8("n_down_used", &r.n_down_used);
    addI8("n_down_stations", &r.n_down_stations);
    addF32("trim_shift_ns", &r.trim_shift_ns);
    addF32("max_station_spread", &r.max_station_spread);
    addF32("split_station_dt", &r.split_station_dt);
    addF32("split_station_pull", &r.split_station_pull);
    addF32("r_lr_tim", &r.r_lr_tim);
    addF32("dt0_unsm", &r.dt0_unsm);
    addF32("dt1_unsm", &r.dt1_unsm);
    addF32("t_tw0_no2d", &r.t_tw0_no2d);
    addF32("t_tw1_no2d", &r.t_tw1_no2d);

    addF32("rf_comb_dist0", &r.rf_comb_dist0);
    addF32("rf_comb_dist1", &r.rf_comb_dist1);
    addF32("bcid_phase0", &r.bcid_phase0);
    addF32("bcid_phase1", &r.bcid_phase1);

    addF32("q0_raw", &r.q0_raw);
    addF32("q1_raw", &r.q1_raw);
    addF32("q0_red", &r.q0_red);
    addF32("q1_red", &r.q1_red);
    addF32("w0", &r.w0);
    addF32("w1", &r.w1);
    addI32("vn0_status", &r.vn0_status);
    addI32("vn1_status", &r.vn1_status);
    addBool("vn0_sat", &r.vn0_sat);
    addBool("vn1_sat", &r.vn1_sat);

    addF32("dq_pileup_v20", &r.dq_pileup_v20);
    addF32("dq_pileup_v21", &r.dq_pileup_v21);
    addF32("dq_pileup_tim_bot", &r.dq_pileup_tim_bot);
    addF32("dq_pileup_tim_top", &r.dq_pileup_tim_top);
    addF32("dq_pileup_ps0", &r.dq_pileup_ps0);
    addF32("dq_pileup_ps1", &r.dq_pileup_ps1);

    addF32("v10_q_raw", &r.v10_q_raw);
    addF32("v11_q_raw", &r.v11_q_raw);
    addI32("v10_st", &r.v10_st);
    addI32("v11_st", &r.v11_st);
    addF32("v20_q_raw", &r.v20_q_raw);
    addF32("v21_q_raw", &r.v21_q_raw);
    addF32("v20_q_fit", &r.v20_q_fit);
    addF32("v21_q_fit", &r.v21_q_fit);
    addF32("ps0_q_raw", &r.ps0_q_raw);
    addF32("ps1_q_raw", &r.ps1_q_raw);
    addF32("ps0_q_eff", &r.ps0_q_eff);
    addF32("ps1_q_eff", &r.ps1_q_eff);
    addF32("tim_q_match", &r.tim_q_match);
    addI32("long_tracks", &r.long_tracks);
    addF32("lead_pz0_gev", &r.lead_pz0_gev);
    addF32("lead_p0_gev", &r.lead_p0_gev);
    addF32("lead_q", &r.lead_q);
    addF32("lead_chi2_ndf", &r.lead_chi2_ndf);
    addI8("lead_n_layers", &r.lead_n_layers);
    addF32("lead_ndof", &r.lead_ndof);

    addF32("trk_x_vn", &r.trk_x_vn);
    addF32("trk_y_vn", &r.trk_y_vn);
    addF32("x_v1", &r.x_v1);
    addF32("y_v1", &r.y_v1);
    addF32("r_max", &r.r_max);
    addF32("r_ift", &r.r_ift);
    addF32("r_vn", &r.r_vn);
    addF32("theta_mrad", &r.theta_mrad);
    addF32("crossing_angle", &r.crossing_angle);

    // Stage 225 Full-Geometry Contract-1 Additions
    addU8("valid_pos_mask", &r.valid_pos_mask);
    addF32("trk_x_ift", &r.trk_x_ift);
    addF32("trk_y_ift", &r.trk_y_ift);
    addF32("trk_x_trig", &r.trk_x_trig);
    addF32("trk_y_trig", &r.trk_y_trig);
    addF32("trk_x_ps0", &r.trk_x_ps0);
    addF32("trk_y_ps0", &r.trk_y_ps0);
    addF32("trk_x_ps1", &r.trk_x_ps1);
    addF32("trk_y_ps1", &r.trk_y_ps1);
    addF32("trk_x_mu0", &r.trk_x_mu0);
    addF32("trk_y_mu0", &r.trk_y_mu0);
    addF32("trk_x_mu1", &r.trk_x_mu1);
    addF32("trk_y_mu1", &r.trk_y_mu1);
    addF32("lead_px0_gev", &r.lead_px0_gev);
    addF32("lead_py0_gev", &r.lead_py0_gev);
    addF32("tim_bot_q_fit", &r.tim_bot_q_fit);
    addF32("tim_top_q_fit", &r.tim_top_q_fit);
    addF32("tim0_q_raw", &r.tim0_q_raw);
    addF32("tim1_q_raw", &r.tim1_q_raw);
    addF32("tim2_q_raw", &r.tim2_q_raw);
    addF32("tim3_q_raw", &r.tim3_q_raw);
    addF32("tim_q_offhem", &r.tim_q_offhem);
    addF32("ps2_q_raw", &r.ps2_q_raw);
    addF32("ps3_q_raw", &r.ps3_q_raw);
    addF32("mu0_q_raw", &r.mu0_q_raw);
    addF32("mu1_q_raw", &r.mu1_q_raw);
    addF32("gm0_q_raw", &r.gm0_q_raw);
    addF32("gm1_q_raw", &r.gm1_q_raw);
    addI32("gm0_status", &r.gm0_status);
    addI32("gm1_status", &r.gm1_status);
    addF32("gm0_dt", &r.gm0_dt);
    addF32("gm1_dt", &r.gm1_dt);

    // Stage 226 Schema 22601 Additions (6 base cols -> 132 base total)
    addF32("dy_tim_mm", &r.dy_tim_mm);
    addBool("is_tim_overlap", &r.is_tim_overlap);
    addF32("tim_q_offhem_phys", &r.tim_q_offhem_phys);
    addF32("tim_q_onhem_phys", &r.tim_q_onhem_phys);
    addF32("ps0_q_maxraw", &r.ps0_q_maxraw);
    addF32("ps1_q_maxraw", &r.ps1_q_maxraw);

    if (isGenie) {
        addI8("genie_class", &r.genie_class);
        addI8("in_lead_block", &r.in_lead_block);
        addI8("primary_valid", &r.primary_valid);
        addI8("confirmed", &r.confirmed);
        addI16("truth_pdg", &r.truth_pdg);
        addI16("truth_bin30_m12", &r.truth_bin30_m12);
        addI16("truth_bin30_p12", &r.truth_bin30_p12);
        addF32("incoming_px_mev", &r.incoming_px_mev);
        addF32("incoming_py_mev", &r.incoming_py_mev);
        addF32("incoming_pz_mev", &r.incoming_pz_mev);
        addF32("truth_E_gev", &r.truth_E_gev);
        addF32("truth_pz_mu_gev", &r.truth_pz_mu_gev);
        addF32("truth_y_inel", &r.truth_y_inel);
        addF32("truth_x_mm", &r.truth_x_mm);
        addF32("truth_y_mm", &r.truth_y_mm);
        addF32("truth_z_mm", &r.truth_z_mm);
        addF32("truth_r_mm", &r.truth_r_mm);
        addF32("z_misalign", &r.z_misalign);
        addI8("has_x_ml", &r.has_x_ml);
        addF32("f7_calo_e_tot_gev", &r.f7_calo_e_tot_gev);
        addF32("f7_n_clusters_tot", &r.f7_n_clusters_tot);
        addF32("f7_z_at_max_r_mm", &r.f7_z_at_max_r_mm);
    }

    return cols;
}

/**
 * Fail-closed Layer-1 Data blinding check invoking untouched `TimingBlinding::isBlindedSRZoneB`
 * (with BOTH `(rawQ, redQ)` and `(rawQ, -1.0f)` AND no-PS2/3 sentinel) PLUS defense-in-depth
 * region/validity checks (`REG_KIN_SR` and `REG_CR_LOWPZ / OUTER / EDGE`).
 * Returns true if the Data row is BLINDED (must immediately abort!).
 */
inline bool checkDataRowBlindedFailClosed(const S226InputRow& r) noexcept {
    // Non-colliding / cosmic regions are unblinded
    const bool isNonColl = (r.region == kRegNonCollB1 || r.region == kRegNonCollUnp ||
                            r.region == kRegNonCollEmp || r.region == kRegCosmic);
    if (isNonColl) return false;

    // Defense-in-depth CR-LowPz separation (nominal, outer, AND Stage 226 edge REG 13)
    if ((r.region == kRegCrLowPz || r.region == kRegCrLowPzOuter || r.region == kRegCrLowPzEdge) &&
        !(std::isfinite(r.lead_pz0_gev) && r.lead_pz0_gev < 100.0f)) {
        return true;
    }

    const bool downValid = std::isfinite(r.t0_down);
    const bool downValidNoPs = downValid && ((r.flags_ext & kExtBlindedNoPs23) == 0u);
    const bool vn0Valid = (r.flags & kFlagVn0Valid) != 0u;
    const bool vn1Valid = (r.flags & kFlagVn1Valid) != 0u;
    const bool hasRed = (r.flags & kFlagHasRedQ) != 0u;

    TimingBlinding::EventKinematicsAndVeto evRed{};
    evRed.isMC = false;
    evRed.distanceToCollidingBCID = 0;
    evRed.longTracks = r.long_tracks;
    evRed.veto20Charge = r.v20_q_fit;
    evRed.veto21Charge = r.v21_q_fit;
    evRed.leadYatTrig = std::isfinite(r.trk_y_trig) ? static_cast<double>(r.trk_y_trig) : 0.0;
    evRed.timingChargeTop = std::isfinite(r.trk_y_trig) ? r.tim_top_q_fit : r.tim_q_match;
    evRed.timingChargeBottom = std::isfinite(r.trk_y_trig) ? r.tim_bot_q_fit : 0.0f;
    evRed.preshower0Charge = r.ps0_q_eff;
    evRed.preshower1Charge = r.ps1_q_eff;
    evRed.preshower0ChargeEff = r.ps0_q_eff;
    evRed.preshower1ChargeEff = r.ps1_q_eff;
    evRed.leadPz0GeV = static_cast<double>(r.lead_pz0_gev);
    evRed.leadNLayers = (r.lead_n_layers > 0) ? static_cast<uint32_t>(r.lead_n_layers) : 0u;
    evRed.leadNDoF = static_cast<double>(r.lead_ndof);
    evRed.leadChi2NDF = static_cast<double>(r.lead_chi2_ndf);
    evRed.leadRMax = static_cast<double>(r.r_max);
    evRed.leadRIFT = static_cast<double>(r.r_ift);
    evRed.leadRVetoNu = static_cast<double>(r.r_vn);
    evRed.leadThetaMrad = static_cast<double>(r.theta_mrad);
    evRed.vetoNu0RawCharge = r.q0_raw;
    evRed.vetoNu1RawCharge = r.q1_raw;
    evRed.vetoNu0ReducedCharge = (hasRed && (!std::isfinite(r.q0_red) || r.q0_red <= -50000.0f))
        ? std::numeric_limits<float>::quiet_NaN()
        : r.q0_red;
    evRed.vetoNu1ReducedCharge = (hasRed && (!std::isfinite(r.q1_red) || r.q1_red <= -50000.0f))
        ? std::numeric_limits<float>::quiet_NaN()
        : r.q1_red;

    TimingBlinding::EventKinematicsAndVeto evNoRed = evRed;
    evNoRed.vetoNu0ReducedCharge = -1.0f;
    evNoRed.vetoNu1ReducedCharge = -1.0f;

    const double dt0 = static_cast<double>(r.dt0);
    const double dt1 = static_cast<double>(r.dt1);

    if (TimingBlinding::isBlindedSRZoneB(evRed, true, downValidNoPs, vn0Valid, dt0, vn1Valid, dt1)) {
        return true;
    }
    if (TimingBlinding::isBlindedSRZoneB(evNoRed, true, downValidNoPs, vn0Valid, dt0, vn1Valid, dt1)) {
        return true;
    }

    // Fail-closed superset check using tim_q_match
    TimingBlinding::EventKinematicsAndVeto evRedMatch = evRed;
    evRedMatch.leadYatTrig = 0.0;
    evRedMatch.timingChargeTop = r.tim_q_match;
    evRedMatch.timingChargeBottom = 0.0f;
    TimingBlinding::EventKinematicsAndVeto evNoRedMatch = evRedMatch;
    evNoRedMatch.vetoNu0ReducedCharge = -1.0f;
    evNoRedMatch.vetoNu1ReducedCharge = -1.0f;
    if (TimingBlinding::isBlindedSRZoneB(evRedMatch, true, downValidNoPs, vn0Valid, dt0, vn1Valid, dt1)) {
        return true;
    }
    if (TimingBlinding::isBlindedSRZoneB(evNoRedMatch, true, downValidNoPs, vn0Valid, dt0, vn1Valid, dt1)) {
        return true;
    }

    // Explicit region == REG_KIN_SR fail-closed check
    if (r.region == kRegKinSR) {
        const bool act0Raw = !std::isfinite(r.q0_raw) || (r.q0_raw >= 30.0f);
        const bool act1Raw = !std::isfinite(r.q1_raw) || (r.q1_raw >= 30.0f);
        const bool act0Red = (std::isfinite(r.q0_red) && r.q0_red >= 30.0f) ||
                             (hasRed && (!std::isfinite(r.q0_red) || r.q0_red <= -50000.0f));
        const bool act1Red = (std::isfinite(r.q1_red) && r.q1_red >= 30.0f) ||
                             (hasRed && (!std::isfinite(r.q1_red) || r.q1_red <= -50000.0f));
        const bool act0 = act0Raw || act0Red;
        const bool act1 = act1Raw || act1Red;
        if (act0 || act1) {
            if (!downValidNoPs) return true;
            if (act0 && (!vn0Valid || !std::isfinite(r.dt0) || r.dt0 > 1.5f)) return true;
            if (act1 && (!vn1Valid || !std::isfinite(r.dt1) || r.dt1 > 1.5f)) return true;
        }
    }
    return false;
}

/**
 * Lossless physics-relevant Data filter applied STRICTLY AFTER the 100% blinding check.
 * Preserves 100% of rows needed for Stage 222-226 (including REG_CR_LOWPZ_EDGE = 13).
 */
inline bool selectPhysicsRelevantDataRow(const S226InputRow& r) noexcept {
    if (r.is_dead_vn_run || kDeadVetoNuRuns.count(r.run) > 0) return false;

    const int8_t reg = r.region;
    if (reg == kRegCrGeomHiTheta || reg == kRegCrEdgeVn ||
        reg == kRegNonCollB1 || reg == kRegNonCollUnp ||
        reg == kRegCrLowPz || reg == kRegCrLowPzOuter || reg == kRegCrLowPzEdge ||
        reg == kRegCrHaloVn) {
        return true;
    }

    const bool q0Fin = std::isfinite(r.q0_raw);
    const bool q1Fin = std::isfinite(r.q1_raw);
    const bool act0_12 = q0Fin && (r.q0_raw >= 12.0f);
    const bool act1_12 = q1Fin && (r.q1_raw >= 12.0f);
    const bool act0_30 = q0Fin && (r.q0_raw >= 30.0f);
    const bool act1_30 = q1Fin && (r.q1_raw >= 30.0f);
    const bool act0_40 = q0Fin && (r.q0_raw >= 40.0f);
    const bool act1_40 = q1Fin && (r.q1_raw >= 40.0f);

    const bool d0Pos = std::isfinite(r.dt0) && (r.dt0 > 1.4f);
    const bool d1Pos = std::isfinite(r.dt1) && (r.dt1 > 1.4f);

    if (reg == kRegNonCollEmp) {
        const bool u0Pos = std::isfinite(r.u0) && (r.u0 > 1.4f);
        const bool u1Pos = std::isfinite(r.u1) && (r.u1 > 1.4f);
        return (act0_12 && (d0Pos || u0Pos)) || (act1_12 && (d1Pos || u1Pos));
    }

    const int n12 = static_cast<int>(act0_12) + static_cast<int>(act1_12);
    const int n40 = static_cast<int>(act0_40) + static_cast<int>(act1_40);
    const int nEra = static_cast<int>((r.flags & kFlagVn0ActiveEra) != 0u) +
                     static_cast<int>((r.flags & kFlagVn1ActiveEra) != 0u);
    const bool anyBelow30 = (!act0_30) || (!act1_30);

    if (reg == kRegKinSR) {
        return r.is_prompt_sub ||
               ((r.flags & kFlagZoneAEra) != 0u) ||
               ((r.flags & kFlagZoneARaw) != 0u) ||
               anyBelow30 ||
               (nEra == 1) || (n40 == 1) || (n12 == 1) ||
               (std::isfinite(r.u0) && r.u0 < -1.9f) ||
               (std::isfinite(r.u1) && r.u1 < -1.9f) ||
               (std::isfinite(r.dt0) && r.dt0 < -1.9f) ||
               (std::isfinite(r.dt1) && r.dt1 < -1.9f);
    }

    if (reg == kRegCrGeomOuter) {
        const bool u0Pos = std::isfinite(r.u0) && (r.u0 > 1.4f);
        const bool u1Pos = std::isfinite(r.u1) && (r.u1 > 1.4f);
        const bool pos2Hit =
            (d0Pos && d1Pos) ||
            (std::isfinite(r.dt0) && std::isfinite(r.dt1) && (r.dt0 + r.dt1) > 2.8f) ||
            (u0Pos && u1Pos) ||
            (std::isfinite(r.pull0) && r.pull0 > 2.4f && std::isfinite(r.pull1) && r.pull1 > 2.4f) ||
            (std::isfinite(r.zu0) && r.zu0 > 2.4f && std::isfinite(r.zu1) && r.zu1 > 2.4f) ||
            (std::isfinite(r.dchi2_back) && r.dchi2_back > 12.0f) ||
            (std::isfinite(r.dchi2_back_raw40) && r.dchi2_back_raw40 > 12.0f);
        const bool ovfOrGfit =
            r.vn0_sat || r.vn1_sat ||
            (r.vn0_status >= 0 && ((static_cast<uint32_t>(r.vn0_status) & (kWaveBitOverflow | kWaveBitGFitFailed)) != 0u)) ||
            (r.vn1_status >= 0 && ((static_cast<uint32_t>(r.vn1_status) & (kWaveBitOverflow | kWaveBitGFitFailed)) != 0u));
        return r.is_prompt_sub ||
               anyBelow30 ||
               (nEra <= 1) || (n40 <= 1) || (n12 <= 1) ||
               pos2Hit ||
               (d0Pos && !std::isfinite(r.dt1)) ||
               (d1Pos && !std::isfinite(r.dt0)) ||
               ((d0Pos || d1Pos) && ovfOrGfit) ||
               (std::isfinite(r.u0) && r.u0 > 1.75f) ||
               (std::isfinite(r.u1) && r.u1 > 1.75f) ||
               (std::isfinite(r.dt0) && r.dt0 > 15.0f) ||
               (std::isfinite(r.dt1) && r.dt1 > 15.0f);
    }

    return false;
}

class AlignedBinaryWriter {
public:
    explicit AlignedBinaryWriter(const std::filesystem::path& path)
        : path_(path), ofs_(path, std::ios::binary | std::ios::trunc) {
        if (!ofs_.is_open()) {
            throw std::runtime_error("Cannot open binary output file: " + path.string());
        }
    }

    uint64_t writeAligned(const void* data, uint64_t nbytes) {
        const uint64_t rem = pos_ % kAlignBytes;
        if (rem != 0ULL) {
            const uint64_t pad = kAlignBytes - rem;
            static constexpr char kZero[kAlignBytes] = {};
            ofs_.write(kZero, static_cast<std::streamsize>(pad));
            pos_ += pad;
        }
        const uint64_t startOffset = pos_;
        if (nbytes > 0ULL && data != nullptr) {
            ofs_.write(static_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
            pos_ += nbytes;
        }
        if (!ofs_) {
            throw std::runtime_error("Write error on binary output file: " + path_.string());
        }
        return startOffset;
    }

    uint64_t finalize() {
        const uint64_t rem = pos_ % kAlignBytes;
        if (rem != 0ULL) {
            const uint64_t pad = kAlignBytes - rem;
            static constexpr char kZero[kAlignBytes] = {};
            ofs_.write(kZero, static_cast<std::streamsize>(pad));
            pos_ += pad;
        }
        ofs_.flush();
        if (!ofs_) {
            throw std::runtime_error("Flush error on binary output file: " + path_.string());
        }
        ofs_.close();
        return pos_;
    }

private:
    std::filesystem::path path_;
    std::ofstream ofs_;
    uint64_t pos_{0ULL};
};

std::vector<double> extractAxisEdges(const TAxis* ax) {
    const int n = ax->GetNbins();
    std::vector<double> edges(static_cast<size_t>(n + 1));
    for (int i = 0; i < n; ++i) {
        edges[static_cast<size_t>(i)] = ax->GetBinLowEdge(i + 1);
    }
    edges[static_cast<size_t>(n)] = ax->GetBinUpEdge(n);
    return edges;
}

void dumpHistToMeta(
    const TH1* hObj,
    const std::string& hName,
    AlignedBinaryWriter& metaWriter,
    json& perHistMeta,
    std::map<std::string, std::vector<std::vector<double>>>& edgesMap) {
    if (const auto* h3 = dynamic_cast<const TH3D*>(hObj)) {
        const int nx = h3->GetNbinsX();
        const int ny = h3->GetNbinsY();
        const int nz = h3->GetNbinsZ();
        std::vector<double> arr(static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz), 0.0);
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int iz = 0; iz < nz; ++iz) {
                    const size_t idx =
                        (static_cast<size_t>(ix) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) *
                            static_cast<size_t>(nz) +
                        static_cast<size_t>(iz);
                    arr[idx] = h3->GetBinContent(ix + 1, iy + 1, iz + 1);
                }
            }
        }
        const uint64_t nbytes = arr.size() * sizeof(double);
        const uint64_t offset = metaWriter.writeAligned(arr.data(), nbytes);
        perHistMeta[hName] = {
            {"offset", offset},
            {"nbytes", nbytes},
            {"shape", {nx, ny, nz}},
            {"dtype", "<f8"},
        };
        if (edgesMap.find(hName) == edgesMap.end()) {
            edgesMap[hName] = {
                extractAxisEdges(h3->GetXaxis()),
                extractAxisEdges(h3->GetYaxis()),
                extractAxisEdges(h3->GetZaxis()),
            };
        }
    } else if (const auto* h2 = dynamic_cast<const TH2D*>(hObj)) {
        const int nx = h2->GetNbinsX();
        const int ny = h2->GetNbinsY();
        std::vector<double> arr(static_cast<size_t>(nx) * static_cast<size_t>(ny), 0.0);
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                arr[static_cast<size_t>(ix) * static_cast<size_t>(ny) + static_cast<size_t>(iy)] =
                    h2->GetBinContent(ix + 1, iy + 1);
            }
        }
        const uint64_t nbytes = arr.size() * sizeof(double);
        const uint64_t offset = metaWriter.writeAligned(arr.data(), nbytes);
        perHistMeta[hName] = {
            {"offset", offset},
            {"nbytes", nbytes},
            {"shape", {nx, ny}},
            {"dtype", "<f8"},
        };
        if (edgesMap.find(hName) == edgesMap.end()) {
            edgesMap[hName] = {extractAxisEdges(h2->GetXaxis()), extractAxisEdges(h2->GetYaxis())};
        }
    } else if (const auto* h1 = dynamic_cast<const TH1D*>(hObj)) {
        const int nx = h1->GetNbinsX();
        std::vector<double> arr(static_cast<size_t>(nx), 0.0);
        for (int ix = 0; ix < nx; ++ix) {
            arr[static_cast<size_t>(ix)] = h1->GetBinContent(ix + 1);
        }
        const uint64_t nbytes = arr.size() * sizeof(double);
        const uint64_t offset = metaWriter.writeAligned(arr.data(), nbytes);
        perHistMeta[hName] = {
            {"offset", offset},
            {"nbytes", nbytes},
            {"shape", {nx}},
            {"dtype", "<f8"},
        };
        if (edgesMap.find(hName) == edgesMap.end()) {
            edgesMap[hName] = {extractAxisEdges(h1->GetXaxis())};
        }
    }
}

struct SamplePackResult {
    std::string sampleName;
    std::string inputRoot;
    std::string outputBin;
    uint64_t nRawRows{0};
    uint64_t nRetainedRows{0};
    uint64_t nBlindChecked{0};
    uint64_t blindingLeakedData{0};
    uint64_t binBytes{0};
    double wallSec{0.0};
    json columnsMeta = json::array();
    json perAgg = json::object();
    json uniqueRuns = json::array();
    json histsMeta = json::object();
    json edgesMeta = json::object();
    json tomoHistsMeta = json::object();
    json tomoEdgesMeta = json::object();
    json truthMeta = json::object();
    json noncollChargeCounts = json::object();
};

SamplePackResult packOneSample(
    const std::string& sampleName,
    const std::string& rootPath,
    const std::filesystem::path& outDir,
    const std::unordered_map<int, RunManifestInfo>& manifestRuns,
    AlignedBinaryWriter& metaWriter,
    int64_t maxEvents) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!std::filesystem::exists(rootPath)) {
        throw std::runtime_error("Missing Tier-1 ROOT file for sample '" + sampleName + "': " + rootPath);
    }

    const bool isData = (sampleName == "data");
    const bool isGenie = (sampleName == "genie");

    std::unique_ptr<TFile> f(TFile::Open(rootPath.c_str(), "READ"));
    if (!f || f->IsZombie()) {
        throw std::runtime_error("Failed to open Tier-1 ROOT file: " + rootPath);
    }

    auto* tEv = f->Get<TTree>("s226_events");
    if (!tEv) {
        throw std::runtime_error("Missing 's226_events' TTree in: " + rootPath);
    }

    S226InputRow row{};
    auto cols = buildColumns(row, isGenie);
    const size_t expectedCols = isGenie ? 154u : 132u;
    if (cols.size() != expectedCols) {
        throw std::logic_error(
            "Schema 22601 column count mismatch for " + sampleName + ": got " +
            std::to_string(cols.size()) + ", expected " + std::to_string(expectedCols));
    }

    // Disable all branches first, then enable & cache ONLY bound columns
    tEv->SetBranchStatus("*", 0);
    tEv->SetCacheSize(64 * 1024 * 1024);
    for (auto& c : cols) {
        c->bindBranch(tEv);
        tEv->AddBranchToCache(c->name.c_str(), kTRUE);
    }
    tEv->StopCacheLearningPhase();

    const Long64_t nEntTotal = tEv->GetEntries();
    const Long64_t nLim = (maxEvents > 0 && nEntTotal > maxEvents) ? maxEvents : nEntTotal;
    const size_t estRetain = isData ? static_cast<size_t>(std::min<Long64_t>(nLim, 14000000LL))
                                    : static_cast<size_t>(nLim);
    for (auto& c : cols) {
        c->reserve(estRetain);
    }

    uint64_t nBlindChecked = 0;
    uint64_t nRetained = 0;
    NonCollBandCounts ncB1{}, ncUnp{}, ncEmp{};

    for (Long64_t i = 0; i < nLim; ++i) {
        if (tEv->GetEntry(i) <= 0) continue;
        if (isData) {
            ++nBlindChecked;
            if (checkDataRowBlindedFailClosed(row)) {
                std::cerr << "[s226_fast_soa_builder] BLINDING VIOLATION in " << rootPath
                          << " at entry=" << i << " run=" << row.run << " eventID=" << row.eventID
                          << " region=" << static_cast<int>(row.region)
                          << " q0_raw=" << row.q0_raw << " q1_raw=" << row.q1_raw
                          << " q0_red=" << row.q0_red << " q1_red=" << row.q1_red
                          << " dt0=" << row.dt0 << " dt1=" << row.dt1
                          << " t0_down=" << row.t0_down << " flags=" << row.flags
                          << " flags_ext=" << row.flags_ext << "\n";
                throw std::logic_error(
                    "BLINDING VIOLATION: Blinded Kin-SR Zone-B Data row detected! Aborting fail-closed without manifest.");
            }
            // Exact pre-filter non-colliding charge band counts (BEFORE selectPhysicsRelevantDataRow!)
            if (!row.is_dead_vn_run && kDeadVetoNuRuns.count(row.run) == 0) {
                if (row.region == kRegNonCollB1) ncB1.accumulate(row.q0_raw, row.q1_raw, row.dt0, row.dt1);
                else if (row.region == kRegNonCollUnp) ncUnp.accumulate(row.q0_raw, row.q1_raw, row.dt0, row.dt1);
                else if (row.region == kRegNonCollEmp) ncEmp.accumulate(row.q0_raw, row.q1_raw, row.dt0, row.dt1);
            }
            if (!selectPhysicsRelevantDataRow(row)) continue;
        }
        for (auto& c : cols) {
            c->pushFromInput();
        }
        ++nRetained;
    }
    tEv->ResetBranchAddresses();

    // Write 64-byte-aligned SoA binary file (ONLY reached after 100% Data rows pass Layer-1 blinding!)
    const auto binPath = outDir / ("s226_soa_" + sampleName + ".bin");
    AlignedBinaryWriter soaWriter(binPath);

    SamplePackResult res;
    res.sampleName = sampleName;
    res.inputRoot = rootPath;
    res.outputBin = binPath.string();
    res.nRawRows = static_cast<uint64_t>(nLim);
    res.nRetainedRows = nRetained;
    res.nBlindChecked = nBlindChecked;
    res.blindingLeakedData = 0;
    if (isData) {
        res.noncollChargeCounts = {
            {"B1", ncB1.toJson()},
            {"Unp", ncUnp.toJson()},
            {"Emp", ncEmp.toJson()},
        };
    }

    for (const auto& c : cols) {
        const uint64_t nbytes = static_cast<uint64_t>(c->size()) * static_cast<uint64_t>(c->elemSize);
        const uint64_t offset = soaWriter.writeAligned(c->dataPtr(), nbytes);
        res.columnsMeta.push_back({
            {"name", c->name},
            {"dtype", c->numpyDtype},
            {"offset", offset},
            {"nbytes", nbytes},
            {"count", static_cast<uint64_t>(c->size())},
        });
    }
    res.binBytes = soaWriter.finalize();

    // ── Extract run_ledger aggregated by period ───────────────────────────────
    if (auto* tRl = f->Get<TTree>("run_ledger")) {
        UnifiedTiming::VaultV1RunLedgerRow v1{};
        std::string perBuf, fhBuf;
        std::string* perPtr = &perBuf;
        std::string* fhPtr = &fhBuf;
        UnifiedTiming::attachVaultV1LedgerBranchesRead(tRl, v1, perPtr, fhPtr);

        ULong64_t n_blinded_extractor = 0;
        ULong64_t n_sr_zonea_red30 = 0, n_sr_zonea_raw40 = 0, n_sr_zonea_era = 0;
        ULong64_t n_sr_prompt_2hit_u1p0 = 0, n_sr_prompt_2hit_dt1p0 = 0;
        ULong64_t n_sr_1hit0_era = 0, n_sr_1hit1_era = 0;
        ULong64_t n_sr_1hit0_raw40 = 0, n_sr_1hit1_raw40 = 0;
        ULong64_t n_geom_all = 0, n_geom_zonea_era = 0, n_geom_zonea_raw40 = 0;
        ULong64_t n_geom_prompt_2hit_u1p0 = 0, n_geom_prompt_2hit_dt1p0 = 0;
        ULong64_t n_edge_vn_all = 0, n_edge_vn_zonea_era = 0, n_edge_vn_zoneb_era = 0;
        ULong64_t n_edge_vn_zonea_raw40 = 0, n_edge_vn_zoneb_raw40 = 0;

        auto bindOpt = [&](const char* bname, ULong64_t* ptr) {
            if (tRl->GetBranch(bname)) tRl->SetBranchAddress(bname, ptr);
        };
        bindOpt("n_blinded_extractor", &n_blinded_extractor);
        bindOpt("n_sr_zonea_red30", &n_sr_zonea_red30);
        bindOpt("n_sr_zonea_raw40", &n_sr_zonea_raw40);
        bindOpt("n_sr_zonea_era", &n_sr_zonea_era);
        bindOpt("n_sr_prompt_2hit_u1p0", &n_sr_prompt_2hit_u1p0);
        bindOpt("n_sr_prompt_2hit_dt1p0", &n_sr_prompt_2hit_dt1p0);
        bindOpt("n_sr_1hit0_era", &n_sr_1hit0_era);
        bindOpt("n_sr_1hit1_era", &n_sr_1hit1_era);
        bindOpt("n_sr_1hit0_raw40", &n_sr_1hit0_raw40);
        bindOpt("n_sr_1hit1_raw40", &n_sr_1hit1_raw40);
        bindOpt("n_geom_all", &n_geom_all);
        bindOpt("n_geom_zonea_era", &n_geom_zonea_era);
        bindOpt("n_geom_zonea_raw40", &n_geom_zonea_raw40);
        bindOpt("n_geom_prompt_2hit_u1p0", &n_geom_prompt_2hit_u1p0);
        bindOpt("n_geom_prompt_2hit_dt1p0", &n_geom_prompt_2hit_dt1p0);
        bindOpt("n_edge_vn_all", &n_edge_vn_all);
        bindOpt("n_edge_vn_zonea_era", &n_edge_vn_zonea_era);
        bindOpt("n_edge_vn_zoneb_era", &n_edge_vn_zoneb_era);
        bindOpt("n_edge_vn_zonea_raw40", &n_edge_vn_zonea_raw40);
        bindOpt("n_edge_vn_zoneb_raw40", &n_edge_vn_zoneb_raw40);

        std::map<std::string, std::map<std::string, double>> perAgg;
        std::set<int> uniqRuns;

        const Long64_t nRl = tRl->GetEntries();
        for (Long64_t i = 0; i < nRl; ++i) {
            if (tRl->GetEntry(i) <= 0) continue;
            const int rn = v1.run;
            const std::string perRaw = (perPtr != nullptr) ? *perPtr : std::string{};
            std::string per;
            if (isData) {
                if (kDeadVetoNuRuns.count(rn) > 0) continue;
                if (v1.dead_vetonu_hv != 0) continue;
                auto mit = manifestRuns.find(rn);
                if (mit != manifestRuns.end()) {
                    if (!mit->second.timingValid || mit->second.deadVetoNuHv) continue;
                    per = !mit->second.period.empty() ? mit->second.period : (!perRaw.empty() ? perRaw : "unknown");
                } else {
                    per = !perRaw.empty() ? perRaw : "unknown";
                }
            } else {
                per = !perRaw.empty() ? perRaw : "mc";
            }
            uniqRuns.insert(rn);
            auto& pa = perAgg[per];
            pa["n_total"] += static_cast<double>(v1.n_total);
            pa["n_grl_fail"] += static_cast<double>(v1.n_grl_fail);
            pa["n_no_offsets"] += static_cast<double>(v1.n_no_offsets);
            pa["n_colliding"] += static_cast<double>(v1.n_colliding);
            pa["n_non_colliding"] += static_cast<double>(v1.n_non_colliding);
            pa["n_colliding_phys_trig"] += static_cast<double>(v1.n_colliding_phys_trig);
            pa["n_beam1"] += static_cast<double>(v1.n_beam1);
            pa["n_beam1_phys_trig"] += static_cast<double>(v1.n_beam1_phys_trig);
            pa["n_unpaired"] += static_cast<double>(v1.n_unpaired);
            pa["n_unpaired_phys_trig"] += static_cast<double>(v1.n_unpaired_phys_trig);
            pa["n_empty"] += static_cast<double>(v1.n_empty);
            pa["n_empty_phys_trig"] += static_cast<double>(v1.n_empty_phys_trig);
            pa["n_long_trk_coll_trig"] += static_cast<double>(v1.n_long_trk_coll_trig);
            pa["n_trig_bit8"] += static_cast<double>(v1.n_trig_bit8);
            pa["n_trig_bit16"] += static_cast<double>(v1.n_trig_bit16);
            pa["n_trig_bit32"] += static_cast<double>(v1.n_trig_bit32);
            pa["n_trig_bit64"] += static_cast<double>(v1.n_trig_bit64);
            pa["n_acc_denom_noncoll"] += static_cast<double>(v1.n_acc_denom_noncoll);
            pa["n_acc_denom_beam1"] += static_cast<double>(v1.n_acc_denom_beam1);
            pa["n_acc_denom_unpaired"] += static_cast<double>(v1.n_acc_denom_unpaired);
            pa["n_acc_denom_empty"] += static_cast<double>(v1.n_acc_denom_empty);
            pa["n_acc_vn0_q30"] += static_cast<double>(v1.n_acc_vn0_q30);
            pa["n_acc_vn1_q30"] += static_cast<double>(v1.n_acc_vn1_q30);
            pa["n_acc_vnboth_q30"] += static_cast<double>(v1.n_acc_vnboth_q30);
            pa["n_acc_vn0_q40"] += static_cast<double>(v1.n_acc_vn0_q40);
            pa["n_acc_vn1_q40"] += static_cast<double>(v1.n_acc_vn1_q40);
            pa["n_acc_vn0_delayed_t1"] += static_cast<double>(v1.n_acc_vn0_delayed_t1);
            pa["n_acc_vn1_delayed_t1"] += static_cast<double>(v1.n_acc_vn1_delayed_t1);
            pa["n_blinded_sr_zoneb"] += static_cast<double>(v1.n_blinded_sr_zoneb);
            pa["n_fid_box"] += static_cast<double>(v1.n_fid_box);
            pa["n_fid_lead"] += static_cast<double>(v1.n_fid_lead);
            pa["ca_sum"] += v1.ca_sum;
            pa["ca_sum2"] += v1.ca_sum2;
            pa["ca_cnt"] += static_cast<double>(v1.ca_cnt);

            pa["n_blinded_extractor"] += static_cast<double>(n_blinded_extractor);
            pa["n_sr_zonea_red30"] += static_cast<double>(n_sr_zonea_red30);
            pa["n_sr_zonea_raw40"] += static_cast<double>(n_sr_zonea_raw40);
            pa["n_sr_zonea_era"] += static_cast<double>(n_sr_zonea_era);
            pa["n_sr_prompt_2hit_u1p0"] += static_cast<double>(n_sr_prompt_2hit_u1p0);
            pa["n_sr_prompt_2hit_dt1p0"] += static_cast<double>(n_sr_prompt_2hit_dt1p0);
            pa["n_sr_1hit0_era"] += static_cast<double>(n_sr_1hit0_era);
            pa["n_sr_1hit1_era"] += static_cast<double>(n_sr_1hit1_era);
            pa["n_sr_1hit0_raw40"] += static_cast<double>(n_sr_1hit0_raw40);
            pa["n_sr_1hit1_raw40"] += static_cast<double>(n_sr_1hit1_raw40);
            pa["n_geom_all"] += static_cast<double>(n_geom_all);
            pa["n_geom_zonea_era"] += static_cast<double>(n_geom_zonea_era);
            pa["n_geom_zonea_raw40"] += static_cast<double>(n_geom_zonea_raw40);
            pa["n_geom_prompt_2hit_u1p0"] += static_cast<double>(n_geom_prompt_2hit_u1p0);
            pa["n_geom_prompt_2hit_dt1p0"] += static_cast<double>(n_geom_prompt_2hit_dt1p0);
            pa["n_edge_vn_all"] += static_cast<double>(n_edge_vn_all);
            pa["n_edge_vn_zonea_era"] += static_cast<double>(n_edge_vn_zonea_era);
            pa["n_edge_vn_zoneb_era"] += static_cast<double>(n_edge_vn_zoneb_era);
            pa["n_edge_vn_zonea_raw40"] += static_cast<double>(n_edge_vn_zonea_raw40);
            pa["n_edge_vn_zoneb_raw40"] += static_cast<double>(n_edge_vn_zoneb_raw40);
        }
        tRl->ResetBranchAddresses();

        for (const auto& [per, kmap] : perAgg) {
            res.perAgg[per] = kmap;
        }
        for (int rn : uniqRuns) {
            res.uniqueRuns.push_back(rn);
        }
    }

    // ── Extract unprescaled ABCD (period_*), v1_acc_b5, & ALL Stage 225+226 tomo_* grids (incl. _w2) ──
    if (!isGenie) {
        std::map<std::string, std::vector<std::vector<double>>> edgesMap;
        std::map<std::string, std::vector<std::vector<double>>> tomoEdgesMap;
        TIter nextTop(f->GetListOfKeys());
        std::set<std::string> seenTopDirs;
        while (auto* key = static_cast<TKey*>(nextTop())) {
            const std::string kName(key->GetName());
            if (!seenTopDirs.insert(kName).second) continue;

            if (kName.rfind("period_", 0) == 0) {
                const std::string per = kName.substr(7);
                auto* pdir = dynamic_cast<TDirectory*>(f->Get(kName.c_str()));
                if (!pdir) continue;
                auto& hm = res.histsMeta[per];
                if (!hm.is_object()) hm = json::object();
                TIter nextH(pdir->GetListOfKeys());
                std::set<std::string> seenH;
                while (auto* hk = static_cast<TKey*>(nextH())) {
                    const std::string hName(hk->GetName());
                    if (!seenH.insert(hName).second) continue;
                    std::unique_ptr<TH1> hObj(dynamic_cast<TH1*>(pdir->Get(hName.c_str())));
                    if (hObj) dumpHistToMeta(hObj.get(), hName, metaWriter, hm, edgesMap);
                }
            } else if (kName == "v1_acc_b5") {
                auto* b5dir = dynamic_cast<TDirectory*>(f->Get(kName.c_str()));
                if (!b5dir) continue;
                TIter nextP(b5dir->GetListOfKeys());
                std::set<std::string> seenP;
                while (auto* pk = static_cast<TKey*>(nextP())) {
                    const std::string per(pk->GetName());
                    if (!seenP.insert(per).second) continue;
                    auto* pdir = dynamic_cast<TDirectory*>(b5dir->Get(per.c_str()));
                    if (!pdir) continue;
                    auto& hm = res.histsMeta[per];
                    if (!hm.is_object()) hm = json::object();
                    TIter nextH(pdir->GetListOfKeys());
                    std::set<std::string> seenH;
                    while (auto* hk = static_cast<TKey*>(nextH())) {
                        const std::string hName(hk->GetName());
                        if (!seenH.insert(hName).second) continue;
                        std::unique_ptr<TH1> hObj(dynamic_cast<TH1*>(pdir->Get(hName.c_str())));
                        if (hObj) dumpHistToMeta(hObj.get(), hName, metaWriter, hm, edgesMap);
                    }
                }
            } else if (kName.rfind("tomo_", 0) == 0) {
                const std::string per = kName.substr(5);
                auto* tdir = dynamic_cast<TDirectory*>(f->Get(kName.c_str()));
                if (!tdir) continue;
                auto& thm = res.tomoHistsMeta[per];
                if (!thm.is_object()) thm = json::object();
                TIter nextH(tdir->GetListOfKeys());
                std::set<std::string> seenH;
                while (auto* hk = static_cast<TKey*>(nextH())) {
                    const std::string hName(hk->GetName());
                    if (!seenH.insert(hName).second) continue;
                    std::unique_ptr<TH1> hObj(dynamic_cast<TH1*>(tdir->Get(hName.c_str())));
                    if (hObj) dumpHistToMeta(hObj.get(), hName, metaWriter, thm, tomoEdgesMap);
                }
            }
        }
        for (const auto& [hName, axVec] : edgesMap) {
            res.edgesMeta[hName] = axVec;
        }
        for (const auto& [hName, axVec] : tomoEdgesMap) {
            res.tomoEdgesMeta[hName] = axVec;
        }
    }

    // ── Extract GENIE v7_truth_denoms ─────────────────────────────────────────
    if (isGenie) {
        TTree* tTr = f->Get<TTree>("v7_truth_denoms");
        if (!tTr) tTr = f->Get<TTree>("vault_v7_truth_denoms");
        if (tTr) {
            LocalTruthDenomRow tr{};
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

            std::map<int, LocalTruthDenomRow> truthByRun;
            const Long64_t nTr = tTr->GetEntries();
            for (Long64_t i = 0; i < nTr; ++i) {
                if (tTr->GetEntry(i) <= 0) continue;
                auto& dst = truthByRun[tr.run];
                dst.run = tr.run;
                dst.mergeFrom(tr);
            }
            tTr->ResetBranchAddresses();

            for (const auto& [rn, th] : truthByRun) {
                json rObj = json::object();
                auto writeArr = [&](const char* key, const double* ptr, size_t len) {
                    const uint64_t nb = len * sizeof(double);
                    const uint64_t off = metaWriter.writeAligned(ptr, nb);
                    rObj[key] = {{"offset", off}, {"nbytes", nb}, {"shape", {len}}, {"dtype", "<f8"}};
                };
                writeArr("bin30_box_m12", th.bin30BoxM12.data(), th.bin30BoxM12.size());
                writeArr("bin30_lead_m12", th.bin30LeadM12.data(), th.bin30LeadM12.size());
                writeArr("bin30_box_p12", th.bin30BoxP12.data(), th.bin30BoxP12.size());
                writeArr("bin30_lead_p12", th.bin30LeadP12.data(), th.bin30LeadP12.size());
                writeArr("fid_E_nu", th.fidEnu.data(), th.fidEnu.size());
                writeArr("fid_pz_mu", th.fidPzMu.data(), th.fidPzMu.size());
                writeArr("fid_y_inel", th.fidYInel.data(), th.fidYInel.size());
                writeArr("fid_z_vtx", th.fidZVtx.data(), th.fidZVtx.size());
                writeArr("fid_r_vtx", th.fidRVtx.data(), th.fidRVtx.size());
                writeArr("fid_q_mu", th.fidQMu.data(), th.fidQMu.size());
                res.truthMeta[std::to_string(rn)] = std::move(rObj);
            }
        }
    }

    f->Close();
    res.wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[s226_fast_soa_builder] sample=" << sampleName
              << " retained=" << res.nRetainedRows << "/" << res.nRawRows
              << " blind_checked=" << res.nBlindChecked
              << " blinding_leaked_data=" << res.blindingLeakedData
              << " cols=" << res.columnsMeta.size()
              << " bin_mb=" << (static_cast<double>(res.binBytes) / (1024.0 * 1024.0))
              << " wall=" << res.wallSec << "s\n";
    return res;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto tStart = std::chrono::steady_clock::now();
        const CliArgs args = parseArgs(argc, argv);

        // Strictly single-threaded ROOT IO (no ROOT::EnableImplicitMT)
        TH1::AddDirectory(false);

        const std::filesystem::path outDir(args.outDir);
        std::filesystem::create_directories(outDir);

        const auto manifestRuns = loadManifestRuns(args.manifestPath);
        const auto metaBinPath = outDir / "s226_soa_meta.bin";
        AlignedBinaryWriter metaWriter(metaBinPath);

        auto resolvePath = [&](const std::string& sample) -> std::string {
            if (sample == "data" && !args.dataPath.empty()) return args.dataPath;
            if (sample == "fluka" && !args.flukaPath.empty()) return args.flukaPath;
            if (sample == "genie" && !args.geniePath.empty()) return args.geniePath;
            return (std::filesystem::path(args.inputDir) / ("s226_vault_tier1_" + sample + ".root")).string();
        };

        json manifestJson;
        manifestJson["tool"] = "s226_fast_soa_builder";
        manifestJson["schema_version"] = kSchemaVersion;
        manifestJson["align_bytes"] = kAlignBytes;
        manifestJson["guard_version"] = TimingBlinding::kGuardVersion;
        manifestJson["meta_bin"] = metaBinPath.filename().string();
        manifestJson["samples"] = json::object();

        uint64_t totalBlindChecked = 0;
        uint64_t totalBlindingLeaked = 0;

        for (const auto& samp : args.samples) {
            if (samp != "data" && samp != "fluka" && samp != "genie") {
                throw std::invalid_argument("Unsupported sample: " + samp);
            }
            const std::string rp = resolvePath(samp);
            auto pr = packOneSample(samp, rp, outDir, manifestRuns, metaWriter, args.maxEvents);
            totalBlindChecked += pr.nBlindChecked;
            totalBlindingLeaked += pr.blindingLeakedData;

            manifestJson["samples"][samp] = {
                {"input_root", pr.inputRoot},
                {"bin_file", std::filesystem::path(pr.outputBin).filename().string()},
                {"n_rows", pr.nRetainedRows},
                {"n_raw_rows", pr.nRawRows},
                {"n_retained_rows", pr.nRetainedRows},
                {"n_blind_checked", pr.nBlindChecked},
                {"blinding_leaked_data", pr.blindingLeakedData},
                {"bin_bytes", pr.binBytes},
                {"wall_seconds", pr.wallSec},
                {"columns", pr.columnsMeta},
                {"per_agg", pr.perAgg},
                {"unique_runs", pr.uniqueRuns},
                {"hists", pr.histsMeta},
                {"edges", pr.edgesMeta},
                {"tomo_hists", pr.tomoHistsMeta},
                {"tomo_edges", pr.tomoEdgesMeta},
                {"truth", pr.truthMeta},
                {"noncoll_charge_counts", pr.noncollChargeCounts},
            };
        }

        if (totalBlindingLeaked != 0ULL) {
            std::cerr << "[s226_fast_soa_builder] BLINDING VIOLATION: totalBlindingLeaked="
                      << totalBlindingLeaked << "\n";
            return 2;
        }

        const uint64_t metaBytes = metaWriter.finalize();
        const double totalWallSec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

        manifestJson["meta_bytes"] = metaBytes;
        manifestJson["n_blind_checked_total"] = totalBlindChecked;
        manifestJson["blinding_leaked_data"] = totalBlindingLeaked;
        manifestJson["total_wall_seconds"] = totalWallSec;

        // Atomic write of manifest JSON (ONLY reached if ZERO blinding violations!)
        const auto tmpManifest = outDir / ".tmp_s226_soa_manifest.json";
        const auto finalManifest = outDir / "s226_soa_manifest.json";
        {
            std::ofstream ofs(tmpManifest, std::ios::trunc);
            if (!ofs.is_open()) {
                throw std::runtime_error("Cannot write manifest JSON: " + tmpManifest.string());
            }
            ofs << manifestJson.dump(2) << "\n";
            ofs.flush();
            if (!ofs) {
                throw std::runtime_error("Flush error writing manifest JSON");
            }
        }
        std::filesystem::rename(tmpManifest, finalManifest);

        std::cout << "[s226_fast_soa_builder] DONE: manifest=" << finalManifest.string()
                  << " schema_version=" << kSchemaVersion
                  << " meta_mb=" << (static_cast<double>(metaBytes) / (1024.0 * 1024.0))
                  << " blind_checked=" << totalBlindChecked
                  << " blinding_leaked_data=" << totalBlindingLeaked
                  << " total_wall=" << totalWallSec << "s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[s226_fast_soa_builder] FATAL: " << e.what() << "\n";
        return 1;
    }
}
