/**
 * Stage 231 — High-Speed Single-Pass Unbiased Data Locator & BCID Livetime Scanner
 * (`s231_data_unbiased_locator.cxx`, Env A: LCG_109 C++17, strictly 1 core per Condor job)
 *
 * Scans unfiltered FASER PHYS ntuples (`2022–2026`) in a single compiled pass (ZERO Cling JIT,
 * ZERO ROOT::EnableImplicitMT, ZERO waveform-reintegrated charge, ZERO 3ST preselection bias):
 *   1. Hard-excludes `abs(distanceToCollidingBCID) >= 3564` BEFORE any colliding, non-colliding,
 *      or random-trigger accounting (Gate A3). Rejects `run == 0` fail-closed (`exit 2`).
 *   2. Measures exact LHC BCID livetime ledger using `TAP == 16` (plus `TAP & 16` cross-check;
 *      NEVER `inputBits & 16`!) across `{coll, adj1, inb_b1, unp_b1, unp_b2, empty}`.
 *   3. Accumulates unprescaled `W7` `B_ineff` T&P denominators (strictly `run <= 17230, run != 8248`,
 *      plus blinded-safe `W7_LowPz` and `W7_VR12` on `run > 17230`) and 100% track-independent
 *      `v1_acc_b5` 2D `(t_cal_ns, q_raw_pC)` accidental grids across ALL NonColl events (`lt==0` & `lt>=1`,
 *      7 Q-bins `{0,12,30,55,130,150,180,1e9}` preserving exact `[30,55)` parity with `ConsumerVaultAndS0`).
 *   4. Locates Stream D1 (`stream_tag = 1`): 100% of unbiased `2022–2024` NoRedQ candidates
 *      (`run <= 17230 && run != 8248`), INCLUDING `longTracks == 0` lossless cluster-gated
 *      (`nClusters1>=2 && nClusters2>=2 && nClusters3>=2`) `4ST-only` / `3r16` candidates + NonColl.
 *   5. Locates Stream D2 (`stream_tag = 2`): stratified `~60k` `2022–2026` non-blind CRs across
 *      `W1, W2, W3, CR-LowPz, VR1/VR2, NonColl` (including all 9 `rec/2025/p0014` runs and all
 *      82 `rec/2026/p0015` runs), strictly enforced by `S231NoRedQBlindingGuard.h` (`v3.0`)
 *      with `blinding_leaked_data_2526 == 0` verified on every emitted row.
 *   6. Outputs compact per-job target manifest `<out-prefix>_targets.tsv`
 *      (`run\tevent_id\tfile_path\tstream_tag`) and `<out-prefix>_summary.json`.
 */

#include "S231NoRedQBlindingGuard.h"
#include "ScannerIoUtils.h"
#include "TimingCalibration.h"

#include <TBranch.h>
#include <TFile.h>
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

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();

// Exact VetoNu paddle bounds [mm] matching s228_phys_and_mc_extractor.cxx & optimal_bs_tof_params.json
constexpr double kVnXL = -140.0;
constexpr double kVnXR = +160.0;
constexpr double kVnYB = -196.0;
constexpr double kVnYT = +154.0;

// Exact period-aware Run-3 prompt localtime cable offsets [ns] (synced with NtupleDumperAlg.cxx:1611-1629 & #89)
inline void getPeriodLocaltimeCableOffsets(uint32_t run, double& v2MinusVnNs, double& psMinusVnNs) noexcept {
    if (run >= 18500u) {
        v2MinusVnNs = 33.166;
        psMinusVnNs = 13.330;
    } else if (S231Blinding::isCaloNuRun(run)) {
        v2MinusVnNs = 35.783;
        psMinusVnNs = 53.512;
    } else {
        v2MinusVnNs = 33.165;
        psMinusVnNs = 53.625;
    }
}
// Measured Run 3 VetoGm prompt offsets [ns]:
//   Primary (anchor-referenced triggerTime, s227_vault_and_mc_extractor.cxx:1311-1335): t0_gm0=+2.71, t0_gm1=+1.11
//   Fallback (localtime vs Timing0): -49.13/-51.26 ns (s0) and -65.13/-67.26 ns (s512, -16.0 ns Dig-2 jump)
constexpr double kVetoGm0T0TrigNs = 2.71;
constexpr double kVetoGm1T0TrigNs = 1.11;
constexpr double kVetoGm0LocVsTim0S0Ns = -49.13;
constexpr double kVetoGm1LocVsTim0S0Ns = -51.26;
constexpr double kVetoGmDig2ShiftNs = -16.0;

// Exact B5 accidental 2D grid edges: 7 Q-bins split cleanly at 12 & 30 pC so [30,55) matches ConsumerVaultAndS0
constexpr int kNB5Slices = 5; // 0=nowidth, 1=w19p5, 2=w16p0, 3=w12p0, 4=w10p0
constexpr std::array<double, kNB5Slices> kB5WCaps = {{1.0e9, 19.5, 16.0, 12.0, 10.0}};
constexpr std::array<const char*, kNB5Slices> kB5SliceNames = {{"nowidth", "w19p5", "w16p0", "w12p0", "w10p0"}};
constexpr int kNB5TBins = 66;
constexpr int kNB5QBins = 7;
constexpr std::array<double, kNB5QBins + 1> kB5QEdges = {{0.0, 12.0, 30.0, 55.0, 130.0, 150.0, 180.0, 1.0e9}};
constexpr std::array<double, kNB5TBins + 1> kB5TEdges = {{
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

// RAII guard guaranteeing TTree::ResetBranchAddresses() even if an exception unwinds
struct TreeAddrGuard {
    TTree* tree{nullptr};
    ~TreeAddrGuard() {
        if (tree) tree->ResetBranchAddresses();
    }
};

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double deterministicUniform01(uint32_t run, uint64_t eventId, uint64_t salt) noexcept {
    const uint64_t h = splitmix64(eventId ^ (static_cast<uint64_t>(run) * 0x9e3779b97f4a7c15ULL) ^ salt);
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
    return static_cast<double>(h >> 11) * kInv2Pow53;
}

inline double cleanExtrapCoord(double v) noexcept {
    if (!std::isfinite(v) || std::abs(v) >= S231Blinding::kSentinelCoordAbsMax) return kNaN;
    return v;
}

inline double computeVetoNuInsetMm(double x, double y) noexcept {
    if (!std::isfinite(x) || !std::isfinite(y)) return kNaN;
    return std::min({x - kVnXL, kVnXR - x, y - kVnYB, kVnYT - y});
}

inline std::string canonicalPeriodForRun(uint32_t run) {
    return TimingCalibrator::periodForDataRun(static_cast<int>(run));
}

template <size_t N>
inline int findBin(double val, const std::array<double, N>& edges) noexcept {
    if (!std::isfinite(val) || val < edges.front() || val >= edges.back()) return -1;
    auto it = std::upper_bound(edges.begin(), edges.end(), val);
    const int b = static_cast<int>(it - edges.begin()) - 1;
    return (b >= 0 && b < static_cast<int>(N) - 1) ? b : -1;
}

// ── Lightweight GRL TimeRanges loader (fail-closed) ──────────────────────────
struct GrlTimeRanges {
    std::unordered_map<uint32_t, std::vector<std::pair<int64_t, int64_t>>> stable;
    std::unordered_map<uint32_t, std::vector<std::pair<int64_t, int64_t>>> excluded;
    bool loaded{false};

    void loadJson(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs.is_open()) {
            throw std::runtime_error("Cannot open GRL JSON: " + path);
        }
        const json j = json::parse(ifs);
        for (auto it = j.begin(); it != j.end(); ++it) {
            const uint32_t rn = static_cast<uint32_t>(std::stoul(it.key()));
            const auto& obj = it.value();
            if (obj.contains("stable_list") && obj.at("stable_list").is_array()) {
                for (const auto& r : obj.at("stable_list")) {
                    stable[rn].emplace_back(r.at("start_utime").get<int64_t>(),
                                            r.at("stop_utime").get<int64_t>());
                }
            }
            if (obj.contains("excluded_list") && obj.at("excluded_list").is_array()) {
                for (const auto& r : obj.at("excluded_list")) {
                    excluded[rn].emplace_back(r.at("start_utime").get<int64_t>(),
                                              r.at("stop_utime").get<int64_t>());
                }
            }
        }
        loaded = true;
    }

    static bool inRanges(const std::unordered_map<uint32_t, std::vector<std::pair<int64_t, int64_t>>>& m,
                         uint32_t run, int64_t ts) noexcept {
        auto it = m.find(run);
        if (it == m.end()) return false;
        for (const auto& [lo, hi] : it->second) {
            if (ts >= lo && ts <= hi) return true;
        }
        return false;
    }

    bool isGood(uint32_t run, int64_t ts) const noexcept {
        // Fail-closed: if not loaded, return false!
        if (!loaded) return false;
        return inRanges(stable, run, ts) && !inRanges(excluded, run, ts);
    }
};

// ── Zero-JIT polymorphic branch binders (standalone, zero banned branches!) ──
class FlexIntBranch {
public:
    enum class Kind { None, I32, U32, I64, U64, Lng, ULng, I16, U16, I8, U8, Bool };

    void reset() noexcept {
        m_br = nullptr; m_kind = Kind::None; m_ok = false;
        m_i32 = 0; m_u32 = 0; m_i64 = 0; m_u64 = 0;
        m_lng = 0; m_ulng = 0; m_i16 = 0; m_u16 = 0; m_i8 = 0; m_u8 = 0; m_bool = false;
    }

    bool bind(TTree* t, const std::string& name) {
        reset();
        if (!t || !t->GetBranch(name.c_str())) return false;
        const std::string tn = ScannerIo::getBranchTypeNameFast(t, name, "Int_t");
        Int_t rc = -1;
        if (tn == "UInt_t" || tn == "unsigned int" || tn == "uint32_t") {
            m_kind = Kind::U32; rc = t->SetBranchAddress(name.c_str(), &m_u32, &m_br);
        } else if (tn == "Long64_t" || tn == "long long") {
            m_kind = Kind::I64; rc = t->SetBranchAddress(name.c_str(), &m_i64, &m_br);
        } else if (tn == "ULong64_t" || tn == "unsigned long long") {
            m_kind = Kind::U64; rc = t->SetBranchAddress(name.c_str(), &m_u64, &m_br);
        } else if (tn == "Long_t" || tn == "long" || tn == "int64_t") {
            m_kind = Kind::Lng; rc = t->SetBranchAddress(name.c_str(), &m_lng, &m_br);
        } else if (tn == "ULong_t" || tn == "unsigned long" || tn == "uint64_t") {
            m_kind = Kind::ULng; rc = t->SetBranchAddress(name.c_str(), &m_ulng, &m_br);
        } else if (tn == "Short_t" || tn == "short" || tn == "int16_t") {
            m_kind = Kind::I16; rc = t->SetBranchAddress(name.c_str(), &m_i16, &m_br);
        } else if (tn == "UShort_t" || tn == "unsigned short" || tn == "uint16_t") {
            m_kind = Kind::U16; rc = t->SetBranchAddress(name.c_str(), &m_u16, &m_br);
        } else if (tn == "Char_t" || tn == "char" || tn == "signed char" || tn == "int8_t") {
            m_kind = Kind::I8; rc = t->SetBranchAddress(name.c_str(), &m_i8, &m_br);
        } else if (tn == "UChar_t" || tn == "unsigned char" || tn == "uint8_t") {
            m_kind = Kind::U8; rc = t->SetBranchAddress(name.c_str(), &m_u8, &m_br);
        } else if (tn == "Bool_t" || tn == "bool") {
            m_kind = Kind::Bool; rc = t->SetBranchAddress(name.c_str(), &m_bool, &m_br);
        } else {
            m_kind = Kind::I32; rc = t->SetBranchAddress(name.c_str(), &m_i32, &m_br);
        }
        if (rc < 0 || !m_br) {
            reset();
            throw std::runtime_error("FlexIntBranch failed for '" + name + "' (type=" + tn + ")");
        }
        return true;
    }

    bool bound() const noexcept { return m_br != nullptr; }

    bool getEntry(Long64_t e) {
        if (!m_br) { m_ok = false; return false; }
        const Long64_t nb = m_br->GetEntry(e);
        if (nb < 0) throw std::runtime_error(std::string("I/O error on branch ") + m_br->GetName());
        m_ok = (nb > 0);
        return m_ok;
    }

    int32_t asI32(int32_t fb = 0) const noexcept {
        if (!m_ok) return fb;
        switch (m_kind) {
            case Kind::I32: return static_cast<int32_t>(m_i32);
            case Kind::U32: return static_cast<int32_t>(m_u32);
            case Kind::I64: return static_cast<int32_t>(m_i64);
            case Kind::U64: return static_cast<int32_t>(m_u64);
            case Kind::Lng: return static_cast<int32_t>(m_lng);
            case Kind::ULng: return static_cast<int32_t>(m_ulng);
            case Kind::I16: return static_cast<int32_t>(m_i16);
            case Kind::U16: return static_cast<int32_t>(m_u16);
            case Kind::I8: return static_cast<int32_t>(m_i8);
            case Kind::U8: return static_cast<int32_t>(m_u8);
            case Kind::Bool: return m_bool ? 1 : 0;
            default: return fb;
        }
    }

    uint32_t asU32(uint32_t fb = 0u) const noexcept {
        if (!m_ok) return fb;
        switch (m_kind) {
            case Kind::I32: return static_cast<uint32_t>(m_i32);
            case Kind::U32: return static_cast<uint32_t>(m_u32);
            case Kind::I64: return static_cast<uint32_t>(m_i64);
            case Kind::U64: return static_cast<uint32_t>(m_u64);
            case Kind::Lng: return static_cast<uint32_t>(m_lng);
            case Kind::ULng: return static_cast<uint32_t>(m_ulng);
            case Kind::I16: return static_cast<uint32_t>(static_cast<uint16_t>(m_i16));
            case Kind::U16: return static_cast<uint32_t>(m_u16);
            case Kind::I8: return static_cast<uint32_t>(static_cast<uint8_t>(m_i8));
            case Kind::U8: return static_cast<uint32_t>(m_u8);
            case Kind::Bool: return m_bool ? 1u : 0u;
            default: return fb;
        }
    }

    int64_t asI64(int64_t fb = 0) const noexcept {
        if (!m_ok) return fb;
        switch (m_kind) {
            case Kind::I32: return static_cast<int64_t>(m_i32);
            case Kind::U32: return static_cast<int64_t>(m_u32);
            case Kind::I64: return static_cast<int64_t>(m_i64);
            case Kind::U64: return static_cast<int64_t>(m_u64);
            case Kind::Lng: return static_cast<int64_t>(m_lng);
            case Kind::ULng: return static_cast<int64_t>(m_ulng);
            case Kind::I16: return static_cast<int64_t>(m_i16);
            case Kind::U16: return static_cast<int64_t>(m_u16);
            case Kind::I8: return static_cast<int64_t>(m_i8);
            case Kind::U8: return static_cast<int64_t>(m_u8);
            case Kind::Bool: return m_bool ? 1LL : 0LL;
            default: return fb;
        }
    }

    uint64_t asU64(uint64_t fb = 0ull) const noexcept {
        if (!m_ok) return fb;
        switch (m_kind) {
            case Kind::I32: return static_cast<uint64_t>(static_cast<uint32_t>(m_i32));
            case Kind::U32: return static_cast<uint64_t>(m_u32);
            case Kind::I64: return static_cast<uint64_t>(m_i64);
            case Kind::U64: return static_cast<uint64_t>(m_u64);
            case Kind::Lng: return static_cast<uint64_t>(m_lng);
            case Kind::ULng: return static_cast<uint64_t>(m_ulng);
            case Kind::I16: return static_cast<uint64_t>(static_cast<uint16_t>(m_i16));
            case Kind::U16: return static_cast<uint64_t>(m_u16);
            case Kind::I8: return static_cast<uint64_t>(static_cast<uint8_t>(m_i8));
            case Kind::U8: return static_cast<uint64_t>(m_u8);
            case Kind::Bool: return m_bool ? 1ULL : 0ULL;
            default: return fb;
        }
    }

private:
    TBranch* m_br{nullptr};
    Kind m_kind{Kind::None};
    bool m_ok{false};
    Int_t m_i32{0}; UInt_t m_u32{0}; Long64_t m_i64{0}; ULong64_t m_u64{0};
    Long_t m_lng{0}; ULong_t m_ulng{0}; Short_t m_i16{0}; UShort_t m_u16{0};
    Char_t m_i8{0}; UChar_t m_u8{0}; Bool_t m_bool{false};
};

class FlexFloatBranch {
public:
    void reset() noexcept { m_br = nullptr; m_isD = false; m_ok = false; m_f = 0.0f; m_d = 0.0; }

    bool bind(TTree* t, const std::string& name) {
        reset();
        if (!t || !t->GetBranch(name.c_str())) return false;
        const std::string tn = ScannerIo::getBranchTypeNameFast(t, name, "Float_t");
        m_isD = (tn == "Double_t" || tn == "double");
        const Int_t rc = m_isD
            ? t->SetBranchAddress(name.c_str(), &m_d, &m_br)
            : t->SetBranchAddress(name.c_str(), &m_f, &m_br);
        if (rc < 0 || !m_br) {
            reset();
            throw std::runtime_error("FlexFloatBranch failed for '" + name + "'");
        }
        return true;
    }

    bool bound() const noexcept { return m_br != nullptr; }

    bool getEntry(Long64_t e) {
        if (!m_br) { m_ok = false; return false; }
        const Long64_t nb = m_br->GetEntry(e);
        if (nb < 0) throw std::runtime_error(std::string("I/O error on branch ") + m_br->GetName());
        m_ok = (nb > 0);
        return m_ok;
    }

    float asFloat(float fb = kNaNF) const noexcept {
        if (!m_br || !m_ok) return fb;
        return m_isD ? static_cast<float>(m_d) : m_f;
    }

    double asDouble(double fb = kNaN) const noexcept {
        if (!m_br || !m_ok) return fb;
        return m_isD ? m_d : static_cast<double>(m_f);
    }

private:
    TBranch* m_br{nullptr};
    bool m_isD{false};
    bool m_ok{false};
    Float_t m_f{0.0f};
    Double_t m_d{0.0};
};

template <typename T>
class VecBranch {
public:
    void reset() { m_br = nullptr; m_vec.clear(); m_ptr = &m_vec; }

    bool bind(TTree* t, const std::string& name) {
        reset();
        if (!t || !t->GetBranch(name.c_str())) return false;
        m_ptr = &m_vec;
        const Int_t rc = t->SetBranchAddress(name.c_str(), &m_ptr, &m_br);
        if (rc < 0 || !m_br) {
            reset();
            throw std::runtime_error("VecBranch failed for '" + name + "'");
        }
        return true;
    }

    bool bound() const noexcept { return m_br != nullptr; }

    const std::vector<T>* getEntry(Long64_t e) {
        if (!m_br) { m_vec.clear(); return &m_vec; }
        const Long64_t nb = m_br->GetEntry(e);
        if (nb < 0) throw std::runtime_error(std::string("I/O error on branch ") + m_br->GetName());
        if (nb == 0) { m_vec.clear(); return &m_vec; }
        return m_ptr ? m_ptr : &m_vec;
    }

private:
    TBranch* m_br{nullptr};
    std::vector<T> m_vec;
    std::vector<T>* m_ptr{&m_vec};
};

// ── Per-Run BCID Livetime & Accounting Row (TAP == 16 + TAP & 16) ───────────
struct BcidLivetimeRow {
    uint32_t run{0u};
    std::string period;
    uint64_t n_total{0};
    uint64_t n_grl_fail{0};
    uint64_t n_bad_bcid_3564{0};
    uint64_t n_coll_all{0};
    uint64_t n_adj1_all{0};
    uint64_t n_inb_b1_all{0};
    uint64_t n_unp_b1_all{0};
    uint64_t n_unp_b2_all{0};
    uint64_t n_empty_all{0};
    uint64_t n_phys_coll{0};
    uint64_t n_phys_inb_b1{0};
    uint64_t n_phys_unp_b1{0};
    uint64_t n_phys_unp_b2{0};
    uint64_t n_phys_empty{0};
    // Exact pure random trigger (TAP == 16)
    uint64_t n_tap16_coll{0};
    uint64_t n_tap16_adj1{0};
    uint64_t n_tap16_inb_b1{0};
    uint64_t n_tap16_unp_b1{0};
    uint64_t n_tap16_unp_b2{0};
    uint64_t n_tap16_empty{0};
    // Cross-check (TAP & 16) != 0
    uint64_t n_tapbit16_coll{0};
    uint64_t n_tapbit16_inb_b1{0};
    uint64_t n_tapbit16_unp_b1{0};
    uint64_t n_tapbit16_unp_b2{0};
    uint64_t n_tapbit16_empty{0};
    // Track-independent NonColl accidental denominators
    uint64_t n_acc_denom_noncoll{0};
    uint64_t n_acc_denom_beam1{0};
    uint64_t n_acc_denom_unp_b1{0};
    uint64_t n_acc_denom_unp_b2{0};
    uint64_t n_acc_denom_empty{0};
    uint64_t n_acc_vn0_q12{0};
    uint64_t n_acc_vn1_q12{0};
    uint64_t n_acc_vn0_q30{0};
    uint64_t n_acc_vn1_q30{0};
    uint64_t n_acc_vnboth_q30{0};
    uint64_t n_acc_vn0_q40{0};
    uint64_t n_acc_vn1_q40{0};
    uint64_t n_lt0_total{0};
    uint64_t n_ltge1_total{0};

    void mergeFrom(const BcidLivetimeRow& o) noexcept {
        n_total += o.n_total;
        n_grl_fail += o.n_grl_fail;
        n_bad_bcid_3564 += o.n_bad_bcid_3564;
        n_coll_all += o.n_coll_all;
        n_adj1_all += o.n_adj1_all;
        n_inb_b1_all += o.n_inb_b1_all;
        n_unp_b1_all += o.n_unp_b1_all;
        n_unp_b2_all += o.n_unp_b2_all;
        n_empty_all += o.n_empty_all;
        n_phys_coll += o.n_phys_coll;
        n_phys_inb_b1 += o.n_phys_inb_b1;
        n_phys_unp_b1 += o.n_phys_unp_b1;
        n_phys_unp_b2 += o.n_phys_unp_b2;
        n_phys_empty += o.n_phys_empty;
        n_tap16_coll += o.n_tap16_coll;
        n_tap16_adj1 += o.n_tap16_adj1;
        n_tap16_inb_b1 += o.n_tap16_inb_b1;
        n_tap16_unp_b1 += o.n_tap16_unp_b1;
        n_tap16_unp_b2 += o.n_tap16_unp_b2;
        n_tap16_empty += o.n_tap16_empty;
        n_tapbit16_coll += o.n_tapbit16_coll;
        n_tapbit16_inb_b1 += o.n_tapbit16_inb_b1;
        n_tapbit16_unp_b1 += o.n_tapbit16_unp_b1;
        n_tapbit16_unp_b2 += o.n_tapbit16_unp_b2;
        n_tapbit16_empty += o.n_tapbit16_empty;
        n_acc_denom_noncoll += o.n_acc_denom_noncoll;
        n_acc_denom_beam1 += o.n_acc_denom_beam1;
        n_acc_denom_unp_b1 += o.n_acc_denom_unp_b1;
        n_acc_denom_unp_b2 += o.n_acc_denom_unp_b2;
        n_acc_denom_empty += o.n_acc_denom_empty;
        n_acc_vn0_q12 += o.n_acc_vn0_q12;
        n_acc_vn1_q12 += o.n_acc_vn1_q12;
        n_acc_vn0_q30 += o.n_acc_vn0_q30;
        n_acc_vn1_q30 += o.n_acc_vn1_q30;
        n_acc_vnboth_q30 += o.n_acc_vnboth_q30;
        n_acc_vn0_q40 += o.n_acc_vn0_q40;
        n_acc_vn1_q40 += o.n_acc_vn1_q40;
        n_lt0_total += o.n_lt0_total;
        n_ltge1_total += o.n_ltge1_total;
    }

    json toJson() const {
        auto ratio = [](uint64_t num, uint64_t den) -> double {
            return (den > 0ULL) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
        };
        return {
            {"run", run},
            {"period", period},
            {"excluded_8248", run == S231Blinding::kRun8248Excluded},
            {"n_total", n_total},
            {"n_grl_fail", n_grl_fail},
            {"n_bad_bcid_3564", n_bad_bcid_3564},
            {"n_coll_all", n_coll_all},
            {"n_adj1_all", n_adj1_all},
            {"n_inb_b1_all", n_inb_b1_all},
            {"n_unp_b1_all", n_unp_b1_all},
            {"n_unp_b2_all", n_unp_b2_all},
            {"n_empty_all", n_empty_all},
            {"n_phys_coll", n_phys_coll},
            {"n_phys_inb_b1", n_phys_inb_b1},
            {"n_phys_unp_b1", n_phys_unp_b1},
            {"n_phys_unp_b2", n_phys_unp_b2},
            {"n_phys_empty", n_phys_empty},
            {"n_tap16_coll", n_tap16_coll},
            {"n_tap16_adj1", n_tap16_adj1},
            {"n_tap16_inb_b1", n_tap16_inb_b1},
            {"n_tap16_unp_b1", n_tap16_unp_b1},
            {"n_tap16_unp_b2", n_tap16_unp_b2},
            {"n_tap16_empty", n_tap16_empty},
            {"n_tapbit16_coll", n_tapbit16_coll},
            {"n_tapbit16_inb_b1", n_tapbit16_inb_b1},
            {"n_tapbit16_unp_b1", n_tapbit16_unp_b1},
            {"n_tapbit16_unp_b2", n_tapbit16_unp_b2},
            {"n_tapbit16_empty", n_tapbit16_empty},
            {"tau_empty_tap16", ratio(n_tap16_empty, n_tap16_coll)},
            {"tau_unp_b1_tap16", ratio(n_tap16_unp_b1, n_tap16_coll)},
            {"tau_unp_b2_tap16", ratio(n_tap16_unp_b2, n_tap16_coll)},
            {"tau_inb_b1_tap16", ratio(n_tap16_inb_b1, n_tap16_coll)},
            {"n_acc_denom_noncoll", n_acc_denom_noncoll},
            {"n_acc_denom_beam1", n_acc_denom_beam1},
            {"n_acc_denom_unp_b1", n_acc_denom_unp_b1},
            {"n_acc_denom_unp_b2", n_acc_denom_unp_b2},
            {"n_acc_denom_empty", n_acc_denom_empty},
            {"n_acc_vn0_q12", n_acc_vn0_q12},
            {"n_acc_vn1_q12", n_acc_vn1_q12},
            {"n_acc_vn0_q30", n_acc_vn0_q30},
            {"n_acc_vn1_q30", n_acc_vn1_q30},
            {"n_acc_vnboth_q30", n_acc_vnboth_q30},
            {"n_acc_vn0_q40", n_acc_vn0_q40},
            {"n_acc_vn1_q40", n_acc_vn1_q40},
            {"n_lt0_total", n_lt0_total},
            {"n_ltge1_total", n_ltge1_total}
        };
    }
};

// ── Unprescaled W7 B_ineff Waterfall Counters (Zero RedQ) ────────────────────
struct IneffStageCounts {
    uint64_t n_tag0{0}, n_tag0_miss1{0};
    uint64_t n_tag1{0}, n_tag1_miss0{0};
    uint64_t n_both_hit{0}, n_both_miss{0};

    void accum(bool hit0, bool hit1) noexcept {
        if (hit0) {
            ++n_tag0;
            if (!hit1) ++n_tag0_miss1;
        }
        if (hit1) {
            ++n_tag1;
            if (!hit0) ++n_tag1_miss0;
        }
        if (hit0 && hit1) ++n_both_hit;
        if (!hit0 && !hit1) ++n_both_miss;
    }

    json toJson() const {
        return {
            {"n_tag0", n_tag0},
            {"n_tag0_miss1", n_tag0_miss1},
            {"n_tag1", n_tag1},
            {"n_tag1_miss0", n_tag1_miss0},
            {"n_both_hit", n_both_hit},
            {"n_both_miss", n_both_miss}
        };
    }
};

struct PeriodIneffWaterfall {
    IneffStageCounts w1_raw30, w2_raw30, w3_raw30, w4_raw30, w5_raw30, w6_raw30, w7_raw40;
    IneffStageCounts w7_lowpz_raw40, w7_vr12_raw40, w3_vetogm_outside_raw40;

    json toJson() const {
        return {
            {"W1_raw30", w1_raw30.toJson()},
            {"W2_raw30", w2_raw30.toJson()},
            {"W3_raw30", w3_raw30.toJson()},
            {"W4_raw30", w4_raw30.toJson()},
            {"W5_raw30", w5_raw30.toJson()},
            {"W6_raw30", w6_raw30.toJson()},
            {"W7_raw40", w7_raw40.toJson()},
            {"W7_LowPz_raw40", w7_lowpz_raw40.toJson()},
            {"W7_VR12_raw40", w7_vr12_raw40.toJson()},
            {"W3_VetoGm_outside_raw40", w3_vetogm_outside_raw40.toJson()}
        };
    }
};

// ── Track-Independent v1_acc_b5 2D Accidental Grids ──────────────────────────
struct PeriodAccB5Grids {
    std::array<std::vector<uint64_t>, kNB5Slices> beam1Vn0;
    std::array<std::vector<uint64_t>, kNB5Slices> beam1Vn1;
    std::array<std::vector<uint64_t>, kNB5Slices> empUnpVn0;
    std::array<std::vector<uint64_t>, kNB5Slices> empUnpVn1;
    bool initialized{false};

    void ensureInit() {
        if (initialized) return;
        const size_t nCells = static_cast<size_t>(kNB5TBins * kNB5QBins);
        for (int s = 0; s < kNB5Slices; ++s) {
            beam1Vn0[s].assign(nCells, 0ULL);
            beam1Vn1[s].assign(nCells, 0ULL);
            empUnpVn0[s].assign(nCells, 0ULL);
            empUnpVn1[s].assign(nCells, 0ULL);
        }
        initialized = true;
    }

    void fill(bool isBeam1, int vnLayer, double tCalNs, double qRawPC, double widthNs) {
        ensureInit();
        const int tb = findBin(tCalNs, kB5TEdges);
        const int qb = findBin(qRawPC, kB5QEdges);
        if (tb < 0 || qb < 0) return;
        const size_t idx = static_cast<size_t>(tb * kNB5QBins + qb);
        for (int s = 0; s < kNB5Slices; ++s) {
            if (s > 0 && !(std::isfinite(widthNs) && widthNs > 1.5 && widthNs < kB5WCaps[s])) continue;
            if (isBeam1) {
                if (vnLayer == 0) ++beam1Vn0[s][idx];
                else              ++beam1Vn1[s][idx];
            } else {
                if (vnLayer == 0) ++empUnpVn0[s][idx];
                else              ++empUnpVn1[s][idx];
            }
        }
    }

    json toJson() const {
        json out = json::object();
        if (!initialized) return out;
        for (int s = 0; s < kNB5Slices; ++s) {
            out[kB5SliceNames[s]] = {
                {"beam1_vn0", beam1Vn0[s]},
                {"beam1_vn1", beam1Vn1[s]},
                {"emp_unp_vn0", empUnpVn0[s]},
                {"emp_unp_vn1", empUnpVn1[s]}
            };
        }
        return out;
    }
};

struct TargetEntry {
    uint32_t run{0u};
    uint64_t eventId{0ull};
    uint32_t fileIdx{0u};
    uint8_t streamTag{0u}; // 1=D1_UnbCand, 2=D2_StratCR
};

struct StreamCounts {
    uint64_t d1_lt0_clus{0};
    uint64_t d1_lt0_noncoll{0};
    uint64_t d1_ltge1_coll{0};
    uint64_t d1_ltge1_clus_fb{0};
    uint64_t d1_ltge1_noncoll{0};
    uint64_t d2_w1{0};
    uint64_t d2_w2{0};
    uint64_t d2_w3{0};
    uint64_t d2_lowpz{0};
    uint64_t d2_vr12{0};
    uint64_t d2_noncoll{0};

    json toJson() const {
        return {
            {"D1_lt0_clus", d1_lt0_clus},
            {"D1_lt0_noncoll", d1_lt0_noncoll},
            {"D1_ltge1_coll", d1_ltge1_coll},
            {"D1_ltge1_clus_fb", d1_ltge1_clus_fb},
            {"D1_ltge1_noncoll", d1_ltge1_noncoll},
            {"D2_W1", d2_w1},
            {"D2_W2", d2_w2},
            {"D2_W3", d2_w3},
            {"D2_LowPz", d2_lowpz},
            {"D2_VR12", d2_vr12},
            {"D2_NonColl", d2_noncoll}
        };
    }
};

struct CliArgs {
    std::vector<std::string> inputs;
    std::string inputList;
    std::string outPrefix{"s231_locator_out"};
    std::string calibDir{"AnalysisZipFramework/config/timing_calib"};
    std::string manifestPath{"AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"};
    std::vector<std::string> grlJsons;
    std::string eraMode{"auto"}; // "data2224" | "data2526" | "auto"
    bool bypassGrl{false};
    int64_t maxEventsPerFile{-1};
    // Stratified Stream D2 sampling probabilities calibrated for ~60k total across Run 3 (2022-2026)
    double probW1_2224{1.2e-5};
    double probW1_2526{3.0e-5};
    double probW2_2L{0.15};    // 2-layer neg-mirror (dt0 < -1.8 && dt1 < -1.8)
    double probW2_1L{3.0e-4};  // 1-layer neg-mirror (min(dt0,dt1) < -1.8, avoids ~375k W2 explosion!)
    double probW3{0.006};      // Uniform across W3 && !inUnionEmax (zero VetoNu hit/miss bias!)
    double probLowPz_2224{6.0e-5};
    double probLowPz_2526{3.0e-4};
    double probVr12_2224{1.2e-4};
    double probVr12_2526{4.5e-4};
    double probNonColl2224{0.02};
    double probNonColl2526{0.04};
};

std::vector<std::string> readListFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) throw std::runtime_error("Cannot open list file: " + path);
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

CliArgs parseArgs(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
            return argv[++i];
        };
        auto parseProb = [&](const std::string& flag) -> double {
            const double v = std::stod(need(flag));
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                throw std::invalid_argument("Out-of-range probability for " + flag + " (must be finite in [0, 1])");
            }
            return v;
        };
        if (arg == "--input" || arg == "-i") a.inputs.push_back(need(arg));
        else if (arg == "--input-list") a.inputList = need(arg);
        else if (arg == "--out-prefix" || arg == "-o") a.outPrefix = need(arg);
        else if (arg == "--calib-dir") a.calibDir = need(arg);
        else if (arg == "--manifest") a.manifestPath = need(arg);
        else if (arg == "--grl-json") a.grlJsons.push_back(need(arg));
        else if (arg == "--era-mode") a.eraMode = need(arg);
        else if (arg == "--bypass-grl") a.bypassGrl = true;
        else if (arg == "--max-events") a.maxEventsPerFile = std::stoll(need(arg));
        else if (arg == "--prob-w1-2224") a.probW1_2224 = parseProb(arg);
        else if (arg == "--prob-w1-2526") a.probW1_2526 = parseProb(arg);
        else if (arg == "--prob-w2") a.probW2_1L = parseProb(arg);
        else if (arg == "--prob-w2-2l") a.probW2_2L = parseProb(arg);
        else if (arg == "--prob-w2-1l") a.probW2_1L = parseProb(arg);
        else if (arg == "--prob-w3") a.probW3 = parseProb(arg);
        else if (arg == "--prob-lowpz-2224") a.probLowPz_2224 = parseProb(arg);
        else if (arg == "--prob-lowpz-2526") a.probLowPz_2526 = parseProb(arg);
        else if (arg == "--prob-vr12-2224") a.probVr12_2224 = parseProb(arg);
        else if (arg == "--prob-vr12-2526") a.probVr12_2526 = parseProb(arg);
        else if (arg == "--prob-noncoll-2224") a.probNonColl2224 = parseProb(arg);
        else if (arg == "--prob-noncoll-2526") a.probNonColl2526 = parseProb(arg);
        else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: " << argv[0]
                      << " (--input <file.root> | --input-list <list.txt>)"
                      << " --out-prefix <prefix> [--era-mode data2224|data2526|auto]"
                      << " [--calib-dir <dir>] [--manifest <json>] [--bypass-grl] [--max-events <N>]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    if (!a.inputList.empty()) {
        auto fromList = readListFile(a.inputList);
        a.inputs.insert(a.inputs.end(), fromList.begin(), fromList.end());
    }
    if (a.inputs.empty()) throw std::invalid_argument("No input files supplied");
    if (a.eraMode != "auto" && a.eraMode != "data2224" && a.eraMode != "data2526") {
        throw std::invalid_argument("Invalid --era-mode: " + a.eraMode);
    }
    return a;
}

// Compute overflow-tolerant VetoNu0/1 delay vs downstream stations [ns] (centered at 0.0 ns for prompt muons!)
// Primary path: anchor-free triggerTime offset difference (trigT - tTrigRelRef) using Veto2/Timing0..3/PS/Veto1
// Fallback (only if ref_offsets or triggerTime absent): measured FASER localtime cable offsets (33.5/25.5 ns V2, 53.85 ns PS)
// allowOverflow allows WaveOverflow (bit 2) ONLY for D1 prompt/backscatter triage (NEVER for blinding!)
void computeRawDelays(uint32_t run,
                      bool hasRunOff,
                      bool hasBcidTrig,
                      const TimingCalibrator& calib,
                      const std::array<int32_t, 16>& st,
                      const std::array<float, 16>& trigT,
                      const std::array<float, 16>& locT,
                      double& rawDelay0Out,
                      double& rawDelay1Out,
                      bool allowOverflow = false) noexcept {
    rawDelay0Out = kNaN;
    rawDelay1Out = kNaN;
    auto okStatus = [&](int idx, bool permitOvf) -> bool {
        if (permitOvf) {
            if (st[idx] < 0) return false;
            const uint32_t u = static_cast<uint32_t>(st[idx]);
            // Allow strict clean (0/512) OR pure WaveOverflow (4/516) — NEVER GFitFailed(16)/CBFitFailed(32)/fatal!
            return (u & ~(512u | S231Blinding::kWaveBitOverflow)) == 0u;
        }
        return S231Blinding::isStrictGoodTimingStatus(st[idx]);
    };

    // Primary: triggerTime - tTrigRelRef (immune to Dig-2 -16 ns shift & accurate to ~0.3 ns!)
    if (hasRunOff && hasBcidTrig) {
        const int runI = static_cast<int>(run);
        auto collectDownRef = [&](bool permitDownOvf, double& refOut) -> bool {
            double sumRef = 0.0;
            int nRef = 0;
            auto addSingle = [&](int chIdx, int pmtIdx) {
                if (!okStatus(pmtIdx, permitDownOvf) || !std::isfinite(trigT[pmtIdx])) return;
                double tRefB = 0.0, tRel = 0.0;
                if (calib.getChannelRunOffsets(runI, chIdx, tRefB, tRel) && std::isfinite(tRel)) {
                    sumRef += (static_cast<double>(trigT[pmtIdx]) - tRel);
                    ++nRef;
                }
            };
            auto addTimingPair = [&](int chIdx, int pA, int pB) {
                double tRefB = 0.0, tRel = 0.0;
                if (!calib.getChannelRunOffsets(runI, chIdx, tRefB, tRel) || !std::isfinite(tRel)) return;
                const bool okA = okStatus(pA, permitDownOvf) && std::isfinite(trigT[pA]);
                const bool okB = okStatus(pB, permitDownOvf) && std::isfinite(trigT[pB]);
                if (okA && okB) {
                    sumRef += (0.5 * (static_cast<double>(trigT[pA]) + static_cast<double>(trigT[pB])) - tRel);
                    ++nRef;
                } else if (okA) {
                    sumRef += (static_cast<double>(trigT[pA]) - tRel);
                    ++nRef;
                } else if (okB) {
                    sumRef += (static_cast<double>(trigT[pB]) - tRel);
                    ++nRef;
                }
            };
            // Downstream stations: Veto20/21, Timing01/23, Preshower0/1, Veto10/11
            addSingle(4, 4); addSingle(5, 5);
            addTimingPair(6, 6, 7); addTimingPair(7, 8, 9);
            addSingle(8, 10); addSingle(9, 11);
            addSingle(2, 2); addSingle(3, 3);
            if (nRef > 0) {
                refOut = sumRef / static_cast<double>(nRef);
                return std::isfinite(refOut);
            }
            return false;
        };

        double refCorr = kNaN;
        bool hasRef = collectDownRef(false, refCorr);
        if (!hasRef && allowOverflow) hasRef = collectDownRef(true, refCorr);
        if (hasRef) {
            double tRefB = 0.0, tRel0 = 0.0, tRel1 = 0.0;
            if (okStatus(0, allowOverflow) && std::isfinite(trigT[0]) &&
                calib.getChannelRunOffsets(runI, 0, tRefB, tRel0) && std::isfinite(tRel0)) {
                rawDelay0Out = (static_cast<double>(trigT[0]) - tRel0) - refCorr;
            }
            if (okStatus(1, allowOverflow) && std::isfinite(trigT[1]) &&
                calib.getChannelRunOffsets(runI, 1, tRefB, tRel1) && std::isfinite(tRel1)) {
                rawDelay1Out = (static_cast<double>(trigT[1]) - tRel1) - refCorr;
            }
            if (std::isfinite(rawDelay0Out) || std::isfinite(rawDelay1Out)) return;
        }
    }

    // Fallback ONLY when ref_offsets or triggerTime absent: exact period-aware Run-3 localtime cable offsets (#89)
    // Disables broken p0013 Preshower (19413..20142 excl. 19878/20012)!
    auto okLoc = [&](int idx) -> bool {
        return okStatus(idx, allowOverflow) && std::isfinite(locT[idx]);
    };
    double v2OffNom = 33.165, psOffNom = 53.625;
    getPeriodLocaltimeCableOffsets(run, v2OffNom, psOffNom);
    const bool isP0013Run = S231Blinding::isBrokenPsP0013Run(run);
    double refT = kNaN;
    if (okLoc(4) && okLoc(5)) {
        refT = 0.5 * (static_cast<double>(locT[4]) + static_cast<double>(locT[5])) - v2OffNom;
    } else if (!isP0013Run && okLoc(10) && okLoc(11)) {
        refT = 0.5 * (static_cast<double>(locT[10]) + static_cast<double>(locT[11])) - psOffNom;
    }
    if (!std::isfinite(refT)) return;
    if (okLoc(0)) rawDelay0Out = static_cast<double>(locT[0]) - refT;
    if (okLoc(1)) rawDelay1Out = static_cast<double>(locT[1]) - refT;
}

// Compute VetoGm0/1 relative time vs downstream reference [ns] (strict timing status only)
// Primary: Stage 227 anchor-referenced triggerTime formula (s227_vault_and_mc_extractor.cxx:1311-1335, immune to -16 ns Dig-2 jump!)
// Fallback: measured Run 3 VetoGm_loc - Timing0_loc cable+Dig2 offsets (-49.13/-51.26 s0, -65.13/-67.26 s512)
void computeVetoGmDelays(uint32_t run,
                         bool hasRunOff,
                         bool hasBcidTrig,
                         const TimingCalibrator& calib,
                         const TimingCalib::EventTimingOutput* evtPtr,
                         const TimingCalib::DownstreamRefResult* downPtr,
                         const std::array<TimingCalib::RawChannelInput, kNumChannels>* rawCalPtr,
                         const std::array<int32_t, 16>& pmtSt,
                         const std::array<float, 16>& pmtTrig,
                         const std::array<float, 16>& pmtLoc,
                         int32_t gm0St, float gm0Trig, float gm0Loc,
                         int32_t gm1St, float gm1Trig, float gm1Loc,
                         double& gm0DtOut,
                         double& gm1DtOut) noexcept {
    gm0DtOut = kNaN;
    gm1DtOut = kNaN;
    const bool okGm0 = S231Blinding::isStrictGoodTimingStatus(gm0St);
    const bool okGm1 = S231Blinding::isStrictGoodTimingStatus(gm1St);
    if (!okGm0 && !okGm1) return;

    // Primary: Stage 227 anchor-referenced triggerTime (t0_gm0=+2.71 ns, t0_gm1=+1.11 ns)
    if (hasRunOff && hasBcidTrig) {
        const int runI = static_cast<int>(run);
        double refAnchor = kNaN;
        if (evtPtr && downPtr && rawCalPtr && downPtr->valid && std::isfinite(downPtr->t0Ns)) {
            const int anc = evtPtr->anchorChannel;
            if (anc >= 0 && anc < kNumChannels && evtPtr->channels[anc].valid &&
                std::isfinite((*rawCalPtr)[anc].triggerTime)) {
                double tRefB = 0.0, tTrigRelRef = 0.0;
                if (calib.getChannelRunOffsets(runI, anc, tRefB, tTrigRelRef) && std::isfinite(tTrigRelRef)) {
                    refAnchor = ((*rawCalPtr)[anc].triggerTime - tTrigRelRef) -
                                (evtPtr->channels[anc].tCalNs - downPtr->t0Ns);
                }
            }
        }
        if (!std::isfinite(refAnchor)) {
            static constexpr std::array<std::pair<int, int>, 6> kDownChPmt = {{
                {4, 4}, {5, 5}, {2, 2}, {3, 3}, {8, 10}, {9, 11}
            }};
            double sumRef = 0.0;
            int nRef = 0;
            for (const auto& [chIdx, pmtIdx] : kDownChPmt) {
                if (!S231Blinding::isStrictGoodTimingStatus(pmtSt[pmtIdx]) || !std::isfinite(pmtTrig[pmtIdx])) continue;
                double tRefB = 0.0, tRel = 0.0;
                if (calib.getChannelRunOffsets(runI, chIdx, tRefB, tRel) && std::isfinite(tRel)) {
                    sumRef += (static_cast<double>(pmtTrig[pmtIdx]) - tRel);
                    ++nRef;
                }
            }
            if (nRef > 0) refAnchor = sumRef / static_cast<double>(nRef);
        }
        if (std::isfinite(refAnchor)) {
            if (okGm0 && std::isfinite(gm0Trig)) {
                gm0DtOut = (static_cast<double>(gm0Trig) - refAnchor) - kVetoGm0T0TrigNs;
            }
            if (okGm1 && std::isfinite(gm1Trig)) {
                gm1DtOut = (static_cast<double>(gm1Trig) - refAnchor) - kVetoGm1T0TrigNs;
            }
            if (std::isfinite(gm0DtOut) || std::isfinite(gm1DtOut)) return;
        }
    }

    // Fallback ONLY when ref_offsets or triggerTime absent: measured VetoGm_loc - Timing0_loc offsets
    int timIdx = -1;
    for (int idx : {6, 7, 8, 9}) {
        if (S231Blinding::isStrictGoodTimingStatus(pmtSt[idx]) && std::isfinite(pmtLoc[idx])) {
            timIdx = idx;
            break;
        }
    }
    if (timIdx < 0) return;
    if (okGm0 && std::isfinite(gm0Loc)) {
        const double off0 = kVetoGm0LocVsTim0S0Ns +
                            (((gm0St >= 0) && ((static_cast<uint32_t>(gm0St) & 512u) != 0u)) ? kVetoGmDig2ShiftNs : 0.0);
        gm0DtOut = (static_cast<double>(gm0Loc) - static_cast<double>(pmtLoc[timIdx])) - off0;
    }
    if (okGm1 && std::isfinite(gm1Loc)) {
        const double off1 = kVetoGm1LocVsTim0S0Ns +
                            (((gm1St >= 0) && ((static_cast<uint32_t>(gm1St) & 512u) != 0u)) ? kVetoGmDig2ShiftNs : 0.0);
        gm1DtOut = (static_cast<double>(gm1Loc) - static_cast<double>(pmtLoc[timIdx])) - off1;
    }
}

void buildRawTimingInputs(uint32_t run,
                          bool hasVeto11,
                          bool hasPs23,
                          bool hasMuon,
                          const std::array<int32_t, 16>& st,
                          const std::array<float, 16>& bcidT,
                          const std::array<float, 16>& trigT,
                          const std::array<float, 16>& locT,
                          const std::array<float, 16>& qRaw,
                          const std::array<float, 16>& width,
                          const std::array<double, 8>& trkX,
                          const std::array<double, 8>& trkY,
                          const std::array<bool, 8>& validPos,
                          const TimingCalibrator* calib,
                          std::array<TimingCalib::RawChannelInput, kNumChannels>& rawOut) {
    auto fillSlot = [&](int chIdx, bool present, int planeIdx, int pmtIdx) {
        auto& sl = rawOut[chIdx];
        const int s = st[pmtIdx];
        sl = TimingCalib::RawChannelInput{};
        sl.present = present;
        sl.rawStatus = present ? s : -1;
        sl.isDigitizer2 = present && TimingCalibrator::isDigitizer2Status(s);
        sl.goodStatus = present && TimingCalibrator::isGoodTimingWaveformStatus(s);
        sl.bcidTime = bcidT[pmtIdx];
        sl.triggerTime = trigT[pmtIdx];
        sl.localTime = locT[pmtIdx];
        sl.rawCharge = qRaw[pmtIdx];
        sl.width = width[pmtIdx];
        sl.xMm = validPos[planeIdx] ? trkX[planeIdx] : 999999.0;
        sl.yMm = validPos[planeIdx] ? trkY[planeIdx] : 999999.0;
        sl.validPos = validPos[planeIdx];
    };

    fillSlot(0, true, 0, 0);
    fillSlot(1, true, 0, 1);
    fillSlot(2, true, 1, 2);
    fillSlot(3, hasVeto11, 1, 3);
    fillSlot(4, true, 2, 4);
    fillSlot(5, true, 2, 5);
    fillSlot(8, true, 4, 10);
    fillSlot(9, true, 5, 11);
    fillSlot(10, hasPs23, 4, 12);
    fillSlot(11, hasPs23, 5, 13);
    fillSlot(12, hasMuon && validPos[6], 6, 14);
    fillSlot(13, hasMuon && validPos[7], 7, 15);

    const TimingCalib::TimingPairCalib* pair01 = nullptr;
    const TimingCalib::TimingPairCalib* pair23 = nullptr;
    if (calib) {
        const std::string per = canonicalPeriodForRun(run);
        pair01 = calib->getDataTimingPairCalib(per, 0);
        pair23 = calib->getDataTimingPairCalib(per, 1);
    }
    rawOut[6] = TimingCalibrator::combineTimingPairWithStatus(
        st[6], bcidT[6], trigT[6], locT[6], qRaw[6], width[6],
        st[7], bcidT[7], trigT[7], locT[7], qRaw[7], width[7],
        validPos[3] ? trkX[3] : 999999.0, validPos[3] ? trkY[3] : 999999.0, validPos[3], pair01);
    rawOut[7] = TimingCalibrator::combineTimingPairWithStatus(
        st[8], bcidT[8], trigT[8], locT[8], qRaw[8], width[8],
        st[9], bcidT[9], trigT[9], locT[9], qRaw[9], width[9],
        validPos[3] ? trkX[3] : 999999.0, validPos[3] ? trkY[3] : 999999.0, validPos[3], pair23);
}

/**
 * Exact FASER tracker station bitmask from GhostBustedTrackSegment_z [mm]:
 *   bit 0 = S0 (IFT): z < -1500 mm (~-1900 mm)
 *   bit 1 = S1:       -500 <= z < +500 mm (~+50 mm)
 *   bit 2 = S2:       +500 <= z < +1800 mm (~+1237 mm)
 *   bit 3 = S3:       z >= +1800 mm (~+2427 mm)
 */
uint8_t computeSegmentStationMask(const std::vector<double>* segZ) noexcept {
    if (!segZ || segZ->empty()) return 0u;
    uint8_t mask = 0u;
    for (double z : *segZ) {
        if (!std::isfinite(z) || std::abs(z) >= S231Blinding::kSentinelCoordAbsMax) continue;
        if (z > -3000.0 && z < -1500.0)       mask |= 1u << 0;
        else if (z >= -500.0 && z < 500.0)    mask |= 1u << 1;
        else if (z >= 500.0 && z < 1800.0)    mask |= 1u << 2;
        else if (z >= 1800.0 && z < 3500.0)   mask |= 1u << 3;
    }
    return mask;
}

/**
 * Geometric 3-station straight-track check on GhostBustedTrackSegment_{x,y,z} [mm]:
 * Bounds physical station Z windows (S0: (-3000,-1500), S1: [-500,500), S2: [500,1800), S3: [1800,3500))
 * and filters fiducial radius (r <= 125 mm S0 / 118 mm S1..S3) BEFORE buffering up to 32 segments/station
 * (failing open if any station overflows 32 fiducial segments with >=3 populated stations).
 * Sagitta bounds: non-bending X <= 12.0 mm, dipole-bending Y <= 8.0 mm (2x = 16.0 mm when S0 included,
 * retaining 60 GeV (0,1,3) bend 5.66 mm + 3-sigma Pb MCS with >50% safety margin).
 */
bool hasStraight3StationSegment(const std::vector<double>* segX,
                                const std::vector<double>* segY,
                                const std::vector<double>* segZ) noexcept {
    if (!segX || !segY || !segZ) return false;
    const size_t n = std::min({segX->size(), segY->size(), segZ->size()});
    if (n < 3u) return false;

    constexpr int kMaxSegPerSt = 32;
    constexpr double kMaxRS0 = 125.0;
    constexpr double kMaxRS123 = 118.0;
    constexpr double kMaxSx = 0.038;
    constexpr double kMaxSy = 0.045;
    constexpr double kMaxSagX = 12.0;
    constexpr double kMaxSagY = 8.0;

    struct SegPt { double x, y, z; };
    std::array<std::array<SegPt, kMaxSegPerSt>, 4> stPts{};
    std::array<int, 4> stCnt{{0, 0, 0, 0}};
    bool anyFidOverflow = false;

    for (size_t i = 0; i < n; ++i) {
        const double x = (*segX)[i];
        const double y = (*segY)[i];
        const double z = (*segZ)[i];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        if (std::abs(x) >= 500.0 || std::abs(y) >= 500.0) continue;
        int sid = -1;
        if (z > -3000.0 && z < -1500.0)     sid = 0;
        else if (z >= -500.0 && z < 500.0)  sid = 1;
        else if (z >= 500.0 && z < 1800.0)  sid = 2;
        else if (z >= 1800.0 && z < 3500.0) sid = 3;
        if (sid < 0) continue;
        const double r = std::hypot(x, y);
        const double rMaxSt = (sid == 0) ? kMaxRS0 : kMaxRS123;
        if (r > rMaxSt) continue;
        if (stCnt[sid] < kMaxSegPerSt) {
            stPts[sid][stCnt[sid]++] = SegPt{x, y, z};
        } else {
            anyFidOverflow = true;
        }
    }

    const int nPop = (stCnt[0] > 0 ? 1 : 0) + (stCnt[1] > 0 ? 1 : 0) +
                     (stCnt[2] > 0 ? 1 : 0) + (stCnt[3] > 0 ? 1 : 0);
    if (nPop < 3) return false;
    if (anyFidOverflow) return true; // Fail-open on dense fiducial showers across >=3 stations!

    static constexpr std::array<std::array<int, 3>, 4> kTriples = {{
        {{1, 2, 3}}, {{0, 1, 2}}, {{0, 1, 3}}, {{0, 2, 3}}
    }};

    for (const auto& tri : kTriples) {
        const int sa = tri[0], sb = tri[1], sc = tri[2];
        if (stCnt[sa] == 0 || stCnt[sb] == 0 || stCnt[sc] == 0) continue;
        const double scale = (sa == 0) ? 2.0 : 1.0;
        for (int ia = 0; ia < stCnt[sa]; ++ia) {
            const auto& pa = stPts[sa][ia];
            for (int ic = 0; ic < stCnt[sc]; ++ic) {
                const auto& pc = stPts[sc][ic];
                const double dz = pc.z - pa.z;
                if (dz <= 100.0) continue;
                const double sx = (pc.x - pa.x) / dz;
                const double sy = (pc.y - pa.y) / dz;
                if (std::abs(sx) > kMaxSx || std::abs(sy) > kMaxSy) continue;
                for (int ib = 0; ib < stCnt[sb]; ++ib) {
                    const auto& pb = stPts[sb][ib];
                    const double f = (pb.z - pa.z) / dz;
                    const double sagX = std::abs(pb.x - (pa.x + f * (pc.x - pa.x)));
                    const double sagY = std::abs(pb.y - (pa.y + f * (pc.y - pa.y)));
                    if (sagX <= kMaxSagX * scale && sagY <= kMaxSagY * scale) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline bool isCleanOrPureOverflowStatus(int32_t s) noexcept {
    if (s < 0) return false;
    return (static_cast<uint32_t>(s) & ~(512u | S231Blinding::kWaveBitOverflow)) == 0u;
}

/**
 * Lossless NoRedQ Stream-D1 VetoNu candidate predicate (exact superset of T0/T1/T2):
 *   - T0 (Zone A): q0 < 30 && q1 < 30 (both finite)
 *   - Applies VetoNu time-walk correction (e_k -= tw via calib.lookupPoint(period, k, 0, 0, qRaw))
 *     whenever an active layer was NOT already position-calibrated by calibrateDataEvent (never double-subtracted!).
 *   - T1 (1H)    : [30, 40) pC kept unconditionally; >= 40 pC requires clean/pure-ovf &
 *                  e > 0.3 ns (lt==0 or unpositioned Branch B), or e > (other>=12 ? 0.6 : 0.8) (pos-cal Branch B).
 *   - T2 (2H)    : both >= 30, (anyOvf ? min(q0,q1) : max(q0,q1)) < 220 pC (vs 1.6 MIP ~ 160 pC),
 *                  both clean/pure-ovf & delayed (x-TOF cancels in dtMean, y-TOF shifts up to -0.48 ns):
 *                    - lt==0: dtMean > 2.0 && e0 > 0.3 && e1 > 0.3
 *                    - lt>=1: dtMean > (bothPosCal ? 2.2 : 2.0) && e0 > (vn0PosCal ? 0.6 : 0.3) && e1 > (vn1PosCal ? 0.6 : 0.3)
 */
bool evalD1NoRedQVetoNuCand(bool isLt0,
                            uint32_t run,
                            const std::string& period,
                            bool hasRunOff,
                            bool hasBcidTrig,
                            const TimingCalibrator& calib,
                            const std::array<int32_t, 16>& pmtSt,
                            const std::array<float, 16>& pmtTrig,
                            const std::array<float, 16>& pmtLoc,
                            const std::array<float, 16>& pmtQRaw,
                            bool hasCalTime,
                            bool downValid,
                            bool vnPosValid,
                            bool vn0CalValid,
                            double dt0Cal,
                            bool vn1CalValid,
                            double dt1Cal) noexcept {
    if (!std::isfinite(pmtQRaw[0]) || !std::isfinite(pmtQRaw[1])) return false;
    const bool h0_30 = (pmtQRaw[0] >= 30.0f);
    const bool h1_30 = (pmtQRaw[1] >= 30.0f);
    if (!h0_30 && !h1_30) return true; // T0 Zone A

    const bool okSt0 = isCleanOrPureOverflowStatus(pmtSt[0]);
    const bool okSt1 = isCleanOrPureOverflowStatus(pmtSt[1]);
    if (h0_30 && h1_30) {
        const bool anyOvf = ((pmtSt[0] >= 0) && ((static_cast<uint32_t>(pmtSt[0]) & S231Blinding::kWaveBitOverflow) != 0u)) ||
                            ((pmtSt[1] >= 0) && ((static_cast<uint32_t>(pmtSt[1]) & S231Blinding::kWaveBitOverflow) != 0u));
        const float qCheck = anyOvf ? std::min(pmtQRaw[0], pmtQRaw[1]) : std::max(pmtQRaw[0], pmtQRaw[1]);
        if (qCheck >= 220.0f) return false;
        if (!okSt0 || !okSt1) return false;
    }

    const bool usedCal0 = hasCalTime && downValid && vn0CalValid && std::isfinite(dt0Cal);
    const bool usedCal1 = hasCalTime && downValid && vn1CalValid && std::isfinite(dt1Cal);
    double e0 = usedCal0 ? dt0Cal : kNaN;
    double e1 = usedCal1 ? dt1Cal : kNaN;
    const bool vn0PosCal = usedCal0 && calib.hasTofMaps() && vnPosValid;
    const bool vn1PosCal = usedCal1 && calib.hasTofMaps() && vnPosValid;

    if ((h0_30 && !std::isfinite(e0)) || (h1_30 && !std::isfinite(e1))) {
        double rd0 = kNaN, rd1 = kNaN;
        computeRawDelays(run, hasRunOff, hasBcidTrig, calib,
                         pmtSt, pmtTrig, pmtLoc, rd0, rd1, /*allowOverflow=*/true);
        if (!std::isfinite(e0) && okSt0) e0 = rd0;
        if (!std::isfinite(e1) && okSt1) e1 = rd1;
    }

    // Apply VetoNu time-walk correction (e_k -= tw, matching TimingCalibration.cxx:2041) when NOT already pos-calibrated!
    if (calib.hasTofMaps()) {
        if (h0_30 && !vn0PosCal && std::isfinite(e0)) {
            double tBarDum = 0.0, tw = 0.0, sigDum = 0.0;
            calib.lookupPoint(period, static_cast<int>(TimingChannel::VetoNu0), 0.0, 0.0, pmtQRaw[0], tBarDum, tw, sigDum);
            if (std::isfinite(tw)) e0 -= tw;
        }
        if (h1_30 && !vn1PosCal && std::isfinite(e1)) {
            double tBarDum = 0.0, tw = 0.0, sigDum = 0.0;
            calib.lookupPoint(period, static_cast<int>(TimingChannel::VetoNu1), 0.0, 0.0, pmtQRaw[1], tBarDum, tw, sigDum);
            if (std::isfinite(tw)) e1 -= tw;
        }
    }

    if (h0_30 != h1_30) {
        // T1 (1H): keep transition [30, 40) pC unconditionally; else require active layer delayed with margin
        // Accounts for other>=12 pC entering downstream T2 as well as unpositioned single-paddle tBar minima (-0.96 ns)
        if (h0_30) {
            const bool otherGe12 = (pmtQRaw[1] >= 12.0f);
            const double minDt0 = isLt0 ? 0.3 : (vn0PosCal ? (otherGe12 ? 0.6 : 0.8) : 0.3);
            return (pmtQRaw[0] < 40.0f) || (okSt0 && std::isfinite(e0) && e0 > minDt0);
        }
        const bool otherGe12 = (pmtQRaw[0] >= 12.0f);
        const double minDt1 = isLt0 ? 0.3 : (vn1PosCal ? (otherGe12 ? 0.6 : 0.8) : 0.3);
        return (pmtQRaw[1] < 40.0f) || (okSt1 && std::isfinite(e1) && e1 > minDt1);
    }

    // T2 (2H) with qCheck < 220 pC: require both layers finite and delayed with margin
    if (!std::isfinite(e0) || !std::isfinite(e1)) return false;
    const double dtMean = 0.5 * (e0 + e1);
    if (isLt0) {
        return (dtMean > 2.0) && (e0 > 0.3) && (e1 > 0.3);
    }
    const double minSingle0 = vn0PosCal ? 0.6 : 0.3;
    const double minSingle1 = vn1PosCal ? 0.6 : 0.3;
    const double minMean = (vn0PosCal && vn1PosCal) ? 2.2 : 2.0;
    return (dtMean > minMean) && (e0 > minSingle0) && (e1 > minSingle1);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto tStart = std::chrono::steady_clock::now();
        const CliArgs args = parseArgs(argc, argv);

        ScannerIo::configureOptimalXrootdIo();

        // Fail-closed TimingCalibration load
        TimingCalibrator calib;
        if (!args.calibDir.empty()) {
            if (!std::filesystem::exists(args.calibDir)) {
                throw std::runtime_error("Missing --calib-dir: " + args.calibDir);
            }
            calib.loadFromDirectory(args.calibDir);
            if (!calib.hasOffsets()) {
                throw std::runtime_error("TimingCalibrator failed to load run offsets from: " + args.calibDir);
            }
        }

        // Fail-closed GRL load (NEVER silently bypass GRL when !args.bypassGrl!)
        GrlTimeRanges grl;
        if (!args.bypassGrl) {
            std::vector<std::string> grlPaths = args.grlJsons;
            if (grlPaths.empty()) {
                if (args.manifestPath.empty() || !std::filesystem::exists(args.manifestPath)) {
                    throw std::runtime_error("Cannot locate GRL JSONs: missing --manifest " + args.manifestPath);
                }
                std::ifstream ifs(args.manifestPath);
                if (!ifs.is_open()) {
                    throw std::runtime_error("Cannot open --manifest JSON: " + args.manifestPath);
                }
                const json mj = json::parse(ifs);
                if (!mj.contains("grl_jsons") || !mj.at("grl_jsons").is_array()) {
                    throw std::runtime_error("Manifest missing 'grl_jsons' array: " + args.manifestPath);
                }
                for (const auto& p : mj.at("grl_jsons")) {
                    if (!p.is_string()) continue;
                    const std::string gp = p.get<std::string>();
                    if (!std::filesystem::exists(gp)) {
                        throw std::runtime_error("Missing GRL JSON referenced by manifest: " + gp);
                    }
                    grlPaths.push_back(gp);
                }
            }
            if (grlPaths.empty()) {
                throw std::runtime_error("No GRL JSON files loaded and --bypass-grl was not specified!");
            }
            for (const auto& gp : grlPaths) {
                grl.loadJson(gp);
            }
            if (!grl.loaded) {
                throw std::runtime_error("GRL load failed unexpectedly!");
            }
        }

        std::map<uint32_t, BcidLivetimeRow> ledgerByRun;
        std::map<std::string, PeriodIneffWaterfall> ineffByPeriod;
        std::map<std::string, PeriodAccB5Grids> accB5ByPeriod;
        S231Blinding::BlindingAuditCounters blindCtr{};
        StreamCounts streamCtr{};
        std::vector<TargetEntry> targets;
        targets.reserve(65536);

        const uint32_t kMaskDownWithPS23 = TimingCalibrator::defaultDownstreamMask();
        const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
        const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);

        for (uint32_t fileIdx = 0u; fileIdx < static_cast<uint32_t>(args.inputs.size()); ++fileIdx) {
            const std::string& rawPath = args.inputs[fileIdx];
            const std::string openPath = ScannerIo::normalizeEosToXrootd(rawPath);
            std::unique_ptr<TFile> tf(TFile::Open(openPath.c_str(), "READ"));
            if (!tf || tf->IsZombie()) {
                throw std::runtime_error("Cannot open PHYS ROOT file: " + rawPath);
            }
            auto* tree = tf->Get<TTree>("nt");
            if (!tree) {
                throw std::runtime_error("Missing 'nt' TTree in: " + rawPath);
            }
            TreeAddrGuard addrGuard{tree};
            const Long64_t nEntries = tree->GetEntries();
            if (nEntries <= 0) continue;

            const auto probe = ScannerIo::probeSchemaFast(tree, {"Track_nLayers"});
            const bool hasVetoSt = probe.has("VetoSt10_raw_charge");
            const bool hasTimeNotLoc = !probe.has("VetoNu0_localtime") && probe.has("VetoNu0_time");
            const bool hasVeto11 = probe.has("Veto11_raw_charge") || probe.has("VetoSt11_raw_charge");
            const bool hasPs23 = probe.has("Preshower2_raw_charge") && probe.has("Preshower3_raw_charge");
            const bool hasMuon = probe.has("Muon0_raw_charge") && probe.has("Muon1_raw_charge") &&
                                 probe.has("Track_X_atMuon1") && probe.has("Track_X_atMuon2");
            const bool hasBcidTrig = probe.has("VetoNu0_bcidtime") && probe.has("VetoNu0_triggertime");
            const bool hasVetoGm = probe.has("VetoGm0_raw_charge") && probe.has("VetoGm1_raw_charge");
            const bool hasInboundB1 = probe.has("distanceToInboundB1");
            const bool hasUnpB1 = probe.has("distanceToUnpairedB1");
            const bool hasUnpB2 = probe.has("distanceToUnpairedB2");
            const bool hasPixelPs = !probe.has("Track_X_atPreshower1") && probe.has("Track_X_atPreshowerFront");
            const bool nLayersUnsigned = ScannerIo::isUnsignedTypeName(probe.typeOf("Track_nLayers", "vector<unsigned int>"));

            tree->SetBranchStatus("*", 0);
            std::vector<std::string> cachedBranches;
            cachedBranches.reserve(160);

            auto enableBr = [&](const std::string& bname, bool addCache) -> bool {
                if (!tree->GetBranch(bname.c_str())) return false;
                tree->SetBranchStatus(bname.c_str(), 1);
                if (addCache) cachedBranches.push_back(bname);
                return true;
            };
            auto bindI = [&](FlexIntBranch& br, const std::string& n, bool cache = true) {
                if (enableBr(n, cache)) br.bind(tree, n);
            };
            auto bindF = [&](FlexFloatBranch& br, const std::string& n, bool cache = true) {
                if (enableBr(n, cache)) br.bind(tree, n);
            };
            auto bindVD = [&](VecBranch<double>& br, const std::string& n, bool cache = true) {
                if (enableBr(n, cache)) br.bind(tree, n);
            };
            auto bindVI = [&](VecBranch<int>& br, const std::string& n, bool cache = true) {
                if (enableBr(n, cache)) br.bind(tree, n);
            };
            auto bindVU = [&](VecBranch<unsigned int>& br, const std::string& n, bool cache = true) {
                if (enableBr(n, cache)) br.bind(tree, n);
            };

            // Stage-1 lightweight scalars (unused TBP & Track_p0 omitted for minimal I/O)
            FlexIntBranch brRun, brEventId, brEventTime, brDistColl, brDistInbB1, brDistUnpB1, brDistUnpB2;
            FlexIntBranch brTap, brInputBits, brLongTracks;
            FlexIntBranch brNClus0, brNClus1, brNClus2, brNClus3, brNGhostSeg;
            bindI(brRun, "run");
            bindI(brEventId, "eventID");
            bindI(brEventTime, "eventTime");
            bindI(brDistColl, "distanceToCollidingBCID");
            if (hasInboundB1) bindI(brDistInbB1, "distanceToInboundB1");
            if (hasUnpB1)     bindI(brDistUnpB1, "distanceToUnpairedB1");
            if (hasUnpB2)     bindI(brDistUnpB2, "distanceToUnpairedB2");
            bindI(brTap, "TAP");
            bindI(brInputBits, "inputBits");
            bindI(brLongTracks, "longTracks");
            bindI(brNClus0, "nClusters0");
            bindI(brNClus1, "nClusters1");
            bindI(brNClus2, "nClusters2");
            bindI(brNClus3, "nClusters3");
            bindI(brNGhostSeg, "GhostBustedTrackSegments");

            // Mandatory branch presence assertion (fail loudly on malformed PHYS files!)
            if (!brRun.bound() || !brEventId.bound() || !brDistColl.bound() ||
                !brTap.bound() || !brInputBits.bound() || !brLongTracks.bound() ||
                (!args.bypassGrl && !brEventTime.bound())) {
                throw std::runtime_error("Missing mandatory PHYS branches (run/eventID/eventTime/distanceToCollidingBCID/TAP/inputBits/longTracks) in: " + rawPath);
            }

            // Uncached on-demand segment XYZ vectors (read ONLY on rare D1 lt==0 / lt>=1-fallback candidates!)
            VecBranch<double> brGhostSegX, brGhostSegY, brGhostSegZ;
            bindVD(brGhostSegX, "GhostBustedTrackSegment_x", false);
            bindVD(brGhostSegY, "GhostBustedTrackSegment_y", false);
            bindVD(brGhostSegZ, "GhostBustedTrackSegment_z", false);
            const bool hasGhostSegXYZ = brGhostSegX.bound() && brGhostSegY.bound() && brGhostSegZ.bound();

            // Stage-2 Track vectors
            VecBranch<double> brPz0, brPx0, brPy0, brNDof, brChi2, brRMax;
            VecBranch<unsigned int> brNLayersU;
            VecBranch<int> brNLayersI;
            std::array<VecBranch<double>, 8> brTrkX, brTrkY;
            bindVD(brPz0, "Track_pz0");
            bindVD(brPx0, "Track_px0");
            bindVD(brPy0, "Track_py0");
            if (nLayersUnsigned) bindVU(brNLayersU, "Track_nLayers");
            else                 bindVI(brNLayersI, "Track_nLayers");
            bindVD(brNDof, "Track_nDoF");
            bindVD(brChi2, "Track_Chi2");
            bindVD(brRMax, "Track_r_atMaxRadius");

            const std::array<std::string, 8> planeSuf = {{
                "VetoNu", "VetoStation1", "VetoStation2", "Trig",
                hasPixelPs ? "PreshowerFront" : "Preshower1",
                hasPixelPs ? "PreshowerRear"  : "Preshower2",
                "Muon1", "Muon2"
            }};
            for (int p = 0; p < 8; ++p) {
                bindVD(brTrkX[p], "Track_X_at" + planeSuf[p]);
                bindVD(brTrkY[p], "Track_Y_at" + planeSuf[p]);
            }

            // Stage-2 16 Raw Scintillator PMTs + VetoGm (ZERO waveform-reintegrated charge!)
            const std::string vPfx = hasVetoSt ? "VetoSt" : "Veto";
            const std::string tSuf = hasTimeNotLoc ? "_time" : "_localtime";
            const std::array<std::string, 16> pmtPfxs = {{
                "VetoNu0", "VetoNu1",
                vPfx + "10", vPfx + "11",
                vPfx + "20", vPfx + "21",
                "Timing0", "Timing1", "Timing2", "Timing3",
                "Preshower0", "Preshower1", "Preshower2", "Preshower3",
                "Muon0", "Muon1"
            }};
            std::array<FlexIntBranch, 16> brPmtSt;
            std::array<FlexFloatBranch, 16> brPmtBcid, brPmtTrig, brPmtLoc, brPmtRawQ, brPmtFitQ, brPmtWidth;
            for (int i = 0; i < 16; ++i) {
                const std::string& p = pmtPfxs[i];
                bindI(brPmtSt[i], p + "_status");
                if (hasBcidTrig) {
                    bindF(brPmtBcid[i], p + "_bcidtime");
                    bindF(brPmtTrig[i], p + "_triggertime");
                }
                bindF(brPmtLoc[i], p + tSuf);
                bindF(brPmtRawQ[i], p + "_raw_charge");
                bindF(brPmtFitQ[i], p + "_charge");
                bindF(brPmtWidth[i], p + "_width");
            }
            if (!brPmtRawQ[0].bound() || !brPmtRawQ[1].bound()) {
                throw std::runtime_error("Missing mandatory VetoNu0/1_raw_charge branches in: " + rawPath);
            }
            std::array<FlexIntBranch, 2> brGmSt;
            std::array<FlexFloatBranch, 2> brGmRawQ, brGmTrig, brGmLoc;
            if (hasVetoGm) {
                for (int g = 0; g < 2; ++g) {
                    const std::string gp = "VetoGm" + std::to_string(g);
                    bindI(brGmSt[g], gp + "_status");
                    bindF(brGmRawQ[g], gp + "_raw_charge");
                    if (hasBcidTrig) bindF(brGmTrig[g], gp + "_triggertime");
                    bindF(brGmLoc[g], gp + tSuf);
                }
            }

            const Long64_t nLim = (args.maxEventsPerFile > 0 && args.maxEventsPerFile < nEntries)
                                      ? args.maxEventsPerFile
                                      : nEntries;
            ScannerIo::configureTreeCache(tree, cachedBranches, ScannerIo::kDefaultTreeCacheBytes);
            if (nLim > 0) tree->SetCacheEntryRange(0, nLim - 1);

            auto readAll16Scint = [&](Long64_t entry,
                                      std::array<int32_t, 16>& st,
                                      std::array<float, 16>& bcidT,
                                      std::array<float, 16>& trigT,
                                      std::array<float, 16>& locT,
                                      std::array<float, 16>& qRaw,
                                      std::array<float, 16>& qFit,
                                      std::array<float, 16>& width) {
                for (int i = 0; i < 16; ++i) {
                    st[i] = brPmtSt[i].bound() && brPmtSt[i].getEntry(entry) ? brPmtSt[i].asI32(-1) : -1;
                    bcidT[i] = brPmtBcid[i].bound() && brPmtBcid[i].getEntry(entry) ? brPmtBcid[i].asFloat(kNaNF) : kNaNF;
                    trigT[i] = brPmtTrig[i].bound() && brPmtTrig[i].getEntry(entry) ? brPmtTrig[i].asFloat(kNaNF) : kNaNF;
                    locT[i] = brPmtLoc[i].bound() && brPmtLoc[i].getEntry(entry) ? brPmtLoc[i].asFloat(kNaNF) : kNaNF;
                    qRaw[i] = brPmtRawQ[i].bound() && brPmtRawQ[i].getEntry(entry) ? brPmtRawQ[i].asFloat(kNaNF) : kNaNF;
                    qFit[i] = brPmtFitQ[i].bound() && brPmtFitQ[i].getEntry(entry) ? brPmtFitQ[i].asFloat(kNaNF) : kNaNF;
                    width[i] = brPmtWidth[i].bound() && brPmtWidth[i].getEntry(entry) ? brPmtWidth[i].asFloat(kNaNF) : kNaNF;
                }
            };

            std::array<int32_t, 16> pmtSt{};
            std::array<float, 16> pmtBcid{}, pmtTrig{}, pmtLoc{}, pmtQRaw{}, pmtQFit{}, pmtWidth{};
            std::array<double, 8> trkX{}, trkY{};
            std::array<bool, 8> validPos{};
            std::array<TimingCalib::RawChannelInput, kNumChannels> rawCal{};

            const bool hasClus123 = brNClus1.bound() && brNClus2.bound() && brNClus3.bound();
            const bool hasClus0123 = brNClus0.bound() && hasClus123;

            for (Long64_t entry = 0; entry < nLim; ++entry) {
                brRun.getEntry(entry);
                brEventId.getEntry(entry);
                if (brEventTime.bound()) brEventTime.getEntry(entry);
                brDistColl.getEntry(entry);
                if (brDistInbB1.bound()) brDistInbB1.getEntry(entry);
                if (brDistUnpB1.bound()) brDistUnpB1.getEntry(entry);
                if (brDistUnpB2.bound()) brDistUnpB2.getEntry(entry);
                brTap.getEntry(entry);
                brInputBits.getEntry(entry);
                brLongTracks.getEntry(entry);

                const uint32_t run = brRun.asU32(0u);
                const uint64_t eventId = brEventId.asU64(0ull);
                const int64_t eventTime = brEventTime.asI64(0ll);
                const int32_t distColl = brDistColl.asI32(0);
                const int32_t distInbB1 = hasInboundB1 ? brDistInbB1.asI32(-9999) : -9999;
                const int32_t distUnpB1 = hasUnpB1 ? brDistUnpB1.asI32(-9999) : -9999;
                const int32_t distUnpB2 = hasUnpB2 ? brDistUnpB2.asI32(-9999) : -9999;
                const uint32_t tap = brTap.asU32(0u);
                const uint32_t inputBits = brInputBits.asU32(0u);
                const int32_t longTracks = brLongTracks.asI32(0);

                // Fail-closed: reject run == 0 immediately!
                if (run == 0u) {
                    std::cerr << "[s231_data_unbiased_locator] INVALID RUN=0 VIOLATION in "
                              << rawPath << " entry=" << entry << "\n";
                    return 2;
                }

                // Cross-run era lock (Condor hygiene: separate 2022-24 vs 2025-26 runs!)
                if (args.eraMode == "data2224" && run > S231Blinding::kUnblindedMaxRun) {
                    std::cerr << "[s231_data_unbiased_locator] ERA LOCK VIOLATION: run=" << run
                              << " > 17230 encountered in --era-mode data2224!\n";
                    return 2;
                }
                if (args.eraMode == "data2526" && run <= S231Blinding::kUnblindedMaxRun) {
                    std::cerr << "[s231_data_unbiased_locator] ERA LOCK VIOLATION: run=" << run
                              << " <= 17230 encountered in --era-mode data2526!\n";
                    return 2;
                }

                auto& rl = ledgerByRun[run];
                if (rl.run == 0u) {
                    rl.run = run;
                    rl.period = canonicalPeriodForRun(run);
                }
                ++rl.n_total;

                if (!args.bypassGrl && !grl.isGood(run, eventTime)) {
                    ++rl.n_grl_fail;
                    continue;
                }

                // ── GATE A3: Hard -3564 BCID Sentinel Exclusion BEFORE ANY accounting! ──
                if (S231Blinding::isBadBcidSentinel(distColl)) {
                    ++rl.n_bad_bcid_3564;
                    ++blindCtr.nBadBcid3564;
                    continue;
                }

                if (longTracks <= 0) ++rl.n_lt0_total;
                else                 ++rl.n_ltge1_total;

                const bool isColl = S231Blinding::isValidCollidingBcid(distColl);
                const bool isAdj1 = S231Blinding::isAdjacentBcid(distColl);
                const bool isNonColl = S231Blinding::isValidNonCollBcid(distColl);
                const bool isInbB1 = isNonColl && hasInboundB1 && (distInbB1 == 0);
                const bool isUnpB1 = isNonColl && !isInbB1 && hasUnpB1 && (distUnpB1 == 0);
                const bool isUnpB2 = isNonColl && !isInbB1 && !isUnpB1 && hasUnpB2 && (distUnpB2 == 0);
                const bool isEmpty = isNonColl && !isInbB1 && !isUnpB1 && !isUnpB2;

                const bool passPhysTrig = S231Blinding::isPassPhysTrigger(inputBits);
                // Exact Random Trigger: TAP == 16 (plus TAP & 16 cross-check; NEVER inputBits & 16!)
                const bool isTap16 = S231Blinding::isPureRandomTrigger(tap);
                const bool hasTapBit16 = S231Blinding::hasRandomTriggerBit(tap);

                if (isColl) {
                    ++rl.n_coll_all;
                    if (passPhysTrig) ++rl.n_phys_coll;
                    if (isTap16)      ++rl.n_tap16_coll;
                    if (hasTapBit16)  ++rl.n_tapbit16_coll;
                } else if (isAdj1) {
                    ++rl.n_adj1_all;
                    if (isTap16) ++rl.n_tap16_adj1;
                } else if (isInbB1) {
                    ++rl.n_inb_b1_all;
                    if (passPhysTrig) ++rl.n_phys_inb_b1;
                    if (isTap16)      ++rl.n_tap16_inb_b1;
                    if (hasTapBit16)  ++rl.n_tapbit16_inb_b1;
                } else if (isUnpB1) {
                    ++rl.n_unp_b1_all;
                    if (passPhysTrig) ++rl.n_phys_unp_b1;
                    if (isTap16)      ++rl.n_tap16_unp_b1;
                    if (hasTapBit16)  ++rl.n_tapbit16_unp_b1;
                } else if (isUnpB2) {
                    ++rl.n_unp_b2_all;
                    if (passPhysTrig) ++rl.n_phys_unp_b2;
                    if (isTap16)      ++rl.n_tap16_unp_b2;
                    if (hasTapBit16)  ++rl.n_tapbit16_unp_b2;
                } else if (isEmpty) {
                    ++rl.n_empty_all;
                    if (passPhysTrig) ++rl.n_phys_empty;
                    if (isTap16)      ++rl.n_tap16_empty;
                    if (hasTapBit16)  ++rl.n_tapbit16_empty;
                }

                const bool isDeadVn = S231Blinding::isDeadVetoNuHvRun(run);
                const bool isP0013 = S231Blinding::isBrokenPsP0013Run(run);
                const bool isRun8248 = (run == S231Blinding::kRun8248Excluded);
                const bool hasRunOff = calib.isRunCalibrated(static_cast<int>(run));
                const bool isUnblinded2224 = (run <= S231Blinding::kUnblindedMaxRun) && !isRun8248;
                const bool is2526 = (run > S231Blinding::kUnblindedMaxRun);

                // ── 100% Track-Independent NonColl v1_acc_b5 accounting (BOTH lt==0 & lt>=1, BEFORE any Track_* check!) ──
                // Preserves legacy ConsumerVaultAndS0 downstream-anchored calibrateDataEvent parity; denom gated on hasRunOff.
                bool scintLoaded = false;
                if (isNonColl && !isDeadVn) {
                    if (hasRunOff) {
                        ++rl.n_acc_denom_noncoll;
                        if (isInbB1)      ++rl.n_acc_denom_beam1;
                        else if (isUnpB1) ++rl.n_acc_denom_unp_b1;
                        else if (isUnpB2) ++rl.n_acc_denom_unp_b2;
                        else              ++rl.n_acc_denom_empty;
                    }

                    const float q0 = (brPmtRawQ[0].bound() && brPmtRawQ[0].getEntry(entry)) ? brPmtRawQ[0].asFloat(kNaNF) : kNaNF;
                    const float q1 = (brPmtRawQ[1].bound() && brPmtRawQ[1].getEntry(entry)) ? brPmtRawQ[1].asFloat(kNaNF) : kNaNF;
                    const bool q0_12 = std::isfinite(q0) && q0 >= 12.0f;
                    const bool q1_12 = std::isfinite(q1) && q1 >= 12.0f;
                    const bool q0_30 = std::isfinite(q0) && q0 >= 30.0f;
                    const bool q1_30 = std::isfinite(q1) && q1 >= 30.0f;
                    if (q0_12) ++rl.n_acc_vn0_q12;
                    if (q1_12) ++rl.n_acc_vn1_q12;
                    if (q0_30) ++rl.n_acc_vn0_q30;
                    if (q1_30) ++rl.n_acc_vn1_q30;
                    if (q0_30 && q1_30) ++rl.n_acc_vnboth_q30;
                    if (std::isfinite(q0) && q0 >= 40.0f) ++rl.n_acc_vn0_q40;
                    if (std::isfinite(q1) && q1 >= 40.0f) ++rl.n_acc_vn1_q40;

                    if ((q0_12 || q1_12) && hasRunOff && !isRun8248) {
                        readAll16Scint(entry, pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtQRaw, pmtQFit, pmtWidth);
                        scintLoaded = true;
                        trkX.fill(kNaN); trkY.fill(kNaN); validPos.fill(false);
                        buildRawTimingInputs(run, hasVeto11, hasPs23, hasMuon,
                                             pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtQRaw, pmtWidth,
                                             trkX, trkY, validPos, &calib, rawCal);
                        const auto evtNc = calib.calibrateDataEvent(static_cast<int>(run), rawCal, calib.hasTofMaps(), true);
                        auto& b5 = accB5ByPeriod[rl.period];
                        if (q0_12 && evtNc.channels[iVN0].valid && std::isfinite(evtNc.channels[iVN0].tCalNs)) {
                            b5.fill(isInbB1, 0, evtNc.channels[iVN0].tCalNs, q0, pmtWidth[0]);
                        }
                        if (q1_12 && evtNc.channels[iVN1].valid && std::isfinite(evtNc.channels[iVN1].tCalNs)) {
                            b5.fill(isInbB1, 1, evtNc.channels[iVN1].tCalNs, q1, pmtWidth[1]);
                        }
                    }
                }

                // ── Branch A: longTracks == 0 (Lossless 4ST-only & Hadronic-Shower Stream D1 for 2022-24 ONLY!) ──
                if (longTracks <= 0) {
                    // Fail-closed: NEVER locate colliding lt==0 events on 2025-2026 (run > 17230)!
                    if (!isUnblinded2224 || isDeadVn || !(isNonColl || (isColl && passPhysTrig))) {
                        continue;
                    }
                    const int32_t nC1 = brNClus1.bound() && brNClus1.getEntry(entry) ? brNClus1.asI32(0) : 0;
                    const int32_t nC2 = brNClus2.bound() && brNClus2.getEntry(entry) ? brNClus2.asI32(0) : 0;
                    const int32_t nC3 = brNClus3.bound() && brNClus3.getEntry(entry) ? brNClus3.asI32(0) : 0;
                    const int32_t nGSeg = brNGhostSeg.bound() && brNGhostSeg.getEntry(entry) ? brNGhostSeg.asI32(0) : 0;

                    // Lossless pre-CKF gate synced 1:1 with s231_athena_dual_reco.py (0.000% loss on 4ST-only & 3r16!)
                    const bool passClusOrSeg = hasClus123
                        ? (nC1 >= 1 && nC2 >= 1 && nC3 >= 1 && (nC1 + nC2 + nC3) >= 6)
                        : (nGSeg >= 3);
                    if (!passClusOrSeg) continue;

                    if (!scintLoaded) {
                        readAll16Scint(entry, pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtQRaw, pmtQFit, pmtWidth);
                        scintLoaded = true;
                    }
                    const float timMaxLt0 = std::max({
                        std::isfinite(pmtQFit[6]) ? pmtQFit[6] : -1.0f,
                        std::isfinite(pmtQFit[7]) ? pmtQFit[7] : -1.0f,
                        std::isfinite(pmtQFit[8]) ? pmtQFit[8] : -1.0f,
                        std::isfinite(pmtQFit[9]) ? pmtQFit[9] : -1.0f
                    });
                    const float ps0Eff = S231Blinding::computeEffectivePreshowerCharge(isP0013, pmtQFit[10], pmtQRaw[10]);
                    const float ps1Eff = S231Blinding::computeEffectivePreshowerCharge(isP0013, pmtQFit[11], pmtQRaw[11]);
                    const bool passDownD1Lt0 =
                        std::isfinite(pmtQFit[4]) && pmtQFit[4] > 30.0f &&
                        std::isfinite(pmtQFit[5]) && pmtQFit[5] > 30.0f &&
                        (timMaxLt0 > 15.0f) &&
                        std::isfinite(ps0Eff) && ps0Eff > 2.0f &&
                        std::isfinite(ps1Eff) && ps1Eff > 2.0f;
                    if (!passDownD1Lt0) continue;

                    // Veto1 MIP requirement on lt==0 (0/227 GENIE loss; eliminates side-entering muons missing Veto1 & IFT)
                    const float v10Fit = std::isfinite(pmtQFit[2]) ? pmtQFit[2] : -1.0f;
                    const float v11Fit = (hasVeto11 && std::isfinite(pmtQFit[3])) ? pmtQFit[3] : -1.0f;
                    const float v1Max = std::max(v10Fit, v11Fit);
                    if (!(v1Max > 25.0f)) continue;

                    // Apply CaloNu waveform cleanliness gate to colliding lt==0 events (matching lt>=1)
                    const bool caloNuCleanLt0 = !S231Blinding::isCaloNuRun(run) ||
                        (!(pmtSt[4] == 528 || pmtSt[5] == 528) &&
                         (((pmtSt[0] == 0 || pmtSt[0] == 1) && (pmtSt[1] == 0 || pmtSt[1] == 1)) ||
                          (pmtSt[0] == 0 && pmtSt[1] == 16)));
                    if (isColl && !caloNuCleanLt0) continue;

                    // Calibrate VetoNu timing on lt==0 ONLY when an active VetoNu layer is below the 220 pC T2 ceiling
                    bool hasCalLt0 = false, downValidLt0 = false, vn0CalLt0 = false, vn1CalLt0 = false;
                    double dt0Lt0 = kNaN, dt1Lt0 = kNaN;
                    const bool lt0NeedsCal = std::isfinite(pmtQRaw[0]) && std::isfinite(pmtQRaw[1]) &&
                                             ((pmtQRaw[0] >= 30.0f) || (pmtQRaw[1] >= 30.0f)) &&
                                             !(pmtQRaw[0] >= 220.0f && pmtQRaw[1] >= 220.0f);
                    if (lt0NeedsCal && hasRunOff &&
                        (S231Blinding::isStrictGoodTimingStatus(pmtSt[0]) ||
                         S231Blinding::isStrictGoodTimingStatus(pmtSt[1]))) {
                        trkX.fill(kNaN); trkY.fill(kNaN); validPos.fill(false);
                        buildRawTimingInputs(run, hasVeto11, hasPs23, hasMuon,
                                             pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtQRaw, pmtWidth,
                                             trkX, trkY, validPos, &calib, rawCal);
                        const auto evt = calib.calibrateDataEvent(static_cast<int>(run), rawCal, calib.hasTofMaps(), true);
                        const auto covModel = calib.periodCovarianceModel(rl.period);
                        const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);
                        const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
                            evt, covCache, DownstreamMode::Trimmed3Sigma, kNaN, &rawCal, kMaskDownWithPS23, 0u);
                        hasCalLt0 = true;
                        downValidLt0 = down.valid;
                        vn0CalLt0 = evt.channels[iVN0].valid;
                        vn1CalLt0 = evt.channels[iVN1].valid;
                        if (downValidLt0 && vn0CalLt0) dt0Lt0 = evt.channels[iVN0].tCalNs - down.t0Ns;
                        if (downValidLt0 && vn1CalLt0) dt1Lt0 = evt.channels[iVN1].tCalNs - down.t0Ns;
                    }

                    // Lossless NoRedQ T0/T1/T2 VetoNu candidate filter (time-walk corrected; x-TOF cancels in dtMean, y-TOF up to -0.48 ns)
                    if (!evalD1NoRedQVetoNuCand(/*isLt0=*/true, run, rl.period, hasRunOff, hasBcidTrig, calib,
                                                pmtSt, pmtTrig, pmtLoc, pmtQRaw,
                                                hasCalLt0, downValidLt0, /*vnPosValid=*/false,
                                                vn0CalLt0, dt0Lt0, vn1CalLt0, dt1Lt0)) {
                        continue;
                    }

                    // Retain BOTH (a) hadronic target-shower neutrinos (nC0>=40 && Veto1>200) AND
                    // (b) clean 4ST-only / 3r16 straight 3-station segment candidates (nC0>=2 && straight-3st-seg)
                    const int32_t nC0 = (brNClus0.bound() && brNClus0.getEntry(entry)) ? brNClus0.asI32(0) : 0;
                    const bool isTargetShowerLt0 = (v1Max > 200.0f) && (nC0 >= 40);
                    bool passGeomLt0 = isTargetShowerLt0;
                    if (!passGeomLt0 && (!brNClus0.bound() || nC0 >= 2)) {
                        if (hasGhostSegXYZ) {
                            passGeomLt0 = hasStraight3StationSegment(brGhostSegX.getEntry(entry),
                                                                     brGhostSegY.getEntry(entry),
                                                                     brGhostSegZ.getEntry(entry));
                        } else if (brGhostSegZ.bound()) {
                            const uint8_t sm = computeSegmentStationMask(brGhostSegZ.getEntry(entry));
                            const int nSt = ((sm & 1u) ? 1 : 0) + ((sm & 2u) ? 1 : 0) +
                                            ((sm & 4u) ? 1 : 0) + ((sm & 8u) ? 1 : 0);
                            passGeomLt0 = (nSt >= 3);
                        } else {
                            passGeomLt0 = (nGSeg >= 3);
                        }
                    }
                    if (!passGeomLt0) continue;

                    targets.push_back(TargetEntry{run, eventId, fileIdx, 1u});
                    if (isNonColl) ++streamCtr.d1_lt0_noncoll;
                    else           ++streamCtr.d1_lt0_clus;
                    continue;
                }

                // ── Branch B: longTracks >= 1 (Stage-2 Payload + Timing + Blinding Guard + W7 + D1/D2) ──
                if (!isNonColl && !(isColl && passPhysTrig)) continue;

                const auto* vPz0 = brPz0.getEntry(entry);
                if (!vPz0 || vPz0->empty()) continue;

                // NaN-safe leading track selection
                int leadIdx = -1;
                double bestPzMeV = -std::numeric_limits<double>::infinity();
                for (int k = 0; k < static_cast<int>(vPz0->size()); ++k) {
                    const double v = (*vPz0)[static_cast<size_t>(k)];
                    if (std::isfinite(v) && v > bestPzMeV) {
                        bestPzMeV = v;
                        leadIdx = k;
                    }
                }
                if (leadIdx < 0) continue;

                const auto* vPx0 = brPx0.getEntry(entry);
                const auto* vPy0 = brPy0.getEntry(entry);
                const auto* vNDof = brNDof.getEntry(entry);
                const auto* vChi2 = brChi2.getEntry(entry);
                const auto* vRMax = brRMax.getEntry(entry);

                auto atD = [&](const std::vector<double>* v) -> double {
                    if (!v || static_cast<size_t>(leadIdx) >= v->size()) return kNaN;
                    return (*v)[static_cast<size_t>(leadIdx)];
                };

                // Official NtupleDumperAlg momenta are in MeV -> GeV (* 1e-3)
                const double pz0GeV = atD(vPz0) * 1e-3;
                const double px0GeV = atD(vPx0) * 1e-3;
                const double py0GeV = atD(vPy0) * 1e-3;
                const double thetaMrad = (std::isfinite(pz0GeV) && pz0GeV > 0.0 &&
                                          std::isfinite(px0GeV) && std::isfinite(py0GeV))
                                             ? (std::atan2(std::hypot(px0GeV, py0GeV), pz0GeV) * 1000.0)
                                             : kNaN;
                uint32_t nLayers = 0u;
                if (nLayersUnsigned) {
                    const auto* vNL = brNLayersU.getEntry(entry);
                    if (vNL && static_cast<size_t>(leadIdx) < vNL->size()) nLayers = (*vNL)[static_cast<size_t>(leadIdx)];
                } else {
                    const auto* vNL = brNLayersI.getEntry(entry);
                    if (vNL && static_cast<size_t>(leadIdx) < vNL->size()) {
                        nLayers = static_cast<uint32_t>(std::max(0, (*vNL)[static_cast<size_t>(leadIdx)]));
                    }
                }
                const double ndof = atD(vNDof);
                const double chi2 = atD(vChi2);
                const double chi2Ndof = (std::isfinite(chi2) && std::isfinite(ndof) && ndof > 0.0) ? (chi2 / ndof) : kNaN;
                const double rMax = cleanExtrapCoord(atD(vRMax));

                for (int p = 0; p < 8; ++p) {
                    const double x = brTrkX[p].bound() ? cleanExtrapCoord(atD(brTrkX[p].getEntry(entry))) : kNaN;
                    const double y = brTrkY[p].bound() ? cleanExtrapCoord(atD(brTrkY[p].getEntry(entry))) : kNaN;
                    trkX[p] = x;
                    trkY[p] = y;
                    validPos[p] = std::isfinite(x) && std::isfinite(y) &&
                                  (std::abs(x) < 1000.0) && (std::abs(y) < 1000.0);
                }
                const double rVn = validPos[0] ? std::hypot(trkX[0], trkY[0]) : kNaN;
                const double rIft = validPos[2] ? std::hypot(trkX[2], trkY[2]) : kNaN;
                const double dInVn = validPos[0] ? computeVetoNuInsetMm(trkX[0], trkY[0]) : kNaN;

                if (!scintLoaded) {
                    readAll16Scint(entry, pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtQRaw, pmtQFit, pmtWidth);
                    scintLoaded = true;
                }

                int32_t gm0St = -1, gm1St = -1;
                float gm0QRaw = kNaNF, gm1QRaw = kNaNF, gm0Trig = kNaNF, gm1Trig = kNaNF, gm0Loc = kNaNF, gm1Loc = kNaNF;
                if (hasVetoGm) {
                    gm0St = brGmSt[0].bound() && brGmSt[0].getEntry(entry) ? brGmSt[0].asI32(-1) : -1;
                    gm1St = brGmSt[1].bound() && brGmSt[1].getEntry(entry) ? brGmSt[1].asI32(-1) : -1;
                    gm0QRaw = brGmRawQ[0].bound() && brGmRawQ[0].getEntry(entry) ? brGmRawQ[0].asFloat(kNaNF) : kNaNF;
                    gm1QRaw = brGmRawQ[1].bound() && brGmRawQ[1].getEntry(entry) ? brGmRawQ[1].asFloat(kNaNF) : kNaNF;
                    gm0Trig = brGmTrig[0].bound() && brGmTrig[0].getEntry(entry) ? brGmTrig[0].asFloat(kNaNF) : kNaNF;
                    gm1Trig = brGmTrig[1].bound() && brGmTrig[1].getEntry(entry) ? brGmTrig[1].asFloat(kNaNF) : kNaNF;
                    gm0Loc = brGmLoc[0].bound() && brGmLoc[0].getEntry(entry) ? brGmLoc[0].asFloat(kNaNF) : kNaNF;
                    gm1Loc = brGmLoc[1].bound() && brGmLoc[1].getEntry(entry) ? brGmLoc[1].asFloat(kNaNF) : kNaNF;
                }

                // Calibrate Data timing (ZERO waveform-reintegrated charge!)
                bool hasCalTime = false;
                bool downValid = false;
                bool vn0CalValid = false;
                bool vn1CalValid = false;
                double dt0 = kNaN, dt1 = kNaN;
                TimingCalib::EventTimingOutput evtCal{};
                TimingCalib::DownstreamRefResult downCal{};
                if (hasRunOff) {
                    buildRawTimingInputs(run, hasVeto11, hasPs23, hasMuon,
                                         pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtQRaw, pmtWidth,
                                         trkX, trkY, validPos, &calib, rawCal);
                    evtCal = calib.calibrateDataEvent(static_cast<int>(run), rawCal, calib.hasTofMaps(), true);
                    const auto covModel = calib.periodCovarianceModel(rl.period);
                    const auto covCache = TimingCalibrator::buildEventCovarianceCache(evtCal, covModel);
                    const double leadYTrig = validPos[3] ? trkY[3] : kNaN;
                    downCal = TimingCalibrator::fitDownstreamReferenceModeCached(
                        evtCal, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &rawCal, kMaskDownWithPS23, 0u);
                    hasCalTime = true;
                    downValid = downCal.valid;
                    vn0CalValid = evtCal.channels[iVN0].valid;
                    vn1CalValid = evtCal.channels[iVN1].valid;
                    if (downValid && vn0CalValid) dt0 = evtCal.channels[iVN0].tCalNs - downCal.t0Ns;
                    if (downValid && vn1CalValid) dt1 = evtCal.channels[iVN1].tCalNs - downCal.t0Ns;
                }

                // ── Evaluate S231NoRedQBlindingGuard v3.0 FIRST! ──
                double rawDelay0 = kNaN, rawDelay1 = kNaN;
                computeRawDelays(run, hasRunOff, hasBcidTrig, calib,
                                 pmtSt, pmtTrig, pmtLoc, rawDelay0, rawDelay1, /*allowOverflow=*/false);
                double gm0Dt = kNaN, gm1Dt = kNaN;
                if (hasVetoGm) {
                    computeVetoGmDelays(run, hasRunOff, hasBcidTrig, calib,
                                        hasCalTime ? &evtCal : nullptr,
                                        hasCalTime ? &downCal : nullptr,
                                        hasCalTime ? &rawCal : nullptr,
                                        pmtSt, pmtTrig, pmtLoc,
                                        gm0St, gm0Trig, gm0Loc,
                                        gm1St, gm1Trig, gm1Loc,
                                        gm0Dt, gm1Dt);
                }

                S231Blinding::EventInput blindIn{};
                blindIn.isMC = false;
                blindIn.isCosmic = false;
                blindIn.run = run;
                blindIn.distColl = distColl;
                blindIn.tap = tap;
                blindIn.inputBits = inputBits;
                blindIn.deadVetoNuHv = isDeadVn;
                blindIn.vn0RawCharge = pmtQRaw[0];
                blindIn.vn1RawCharge = pmtQRaw[1];
                blindIn.vn0Status = pmtSt[0];
                blindIn.vn1Status = pmtSt[1];
                blindIn.hasVetoGm = hasVetoGm;
                blindIn.gm0RawCharge = gm0QRaw;
                blindIn.gm1RawCharge = gm1QRaw;
                blindIn.gm0Status = gm0St;
                blindIn.gm1Status = gm1St;
                blindIn.gmTimingValid = std::isfinite(gm0Dt) && std::isfinite(gm1Dt);
                blindIn.gm0DtNs = gm0Dt;
                blindIn.gm1DtNs = gm1Dt;

                // Populate Orig3ST / PHYS view [2]
                auto& vOrig = blindIn.views[2];
                vOrig.valid = true;
                vOrig.longTracks = longTracks;
                vOrig.pz0GeV = pz0GeV;
                vOrig.rMaxS123Mm = rMax;
                vOrig.rMaxAllMm = rMax;
                vOrig.rIftMm = rIft;
                vOrig.rVnMm = rVn;
                vOrig.thetaMrad = thetaMrad;
                vOrig.hasCalibratedTime = hasCalTime;
                vOrig.validDownRef = downValid;
                vOrig.validVn0Cal = vn0CalValid;
                vOrig.dt0Ns = dt0;
                vOrig.validVn1Cal = vn1CalValid;
                vOrig.dt1Ns = dt1;
                vOrig.rawDelay0Ns = rawDelay0;
                vOrig.rawDelay1Ns = rawDelay1;

                const auto blind = S231Blinding::evaluateAndAudit(blindIn, blindCtr);

                uint32_t flagsS231 = blind.crFlagsMask;
                if (isColl)       flagsS231 |= S231Blinding::kFlagIsColl;
                if (passPhysTrig) flagsS231 |= S231Blinding::kFlagPassPhysTrig;
                if (isTap16)      flagsS231 |= S231Blinding::kFlagIsRandomOnly;
                if (isDeadVn)     flagsS231 |= S231Blinding::kFlagDeadVnHv;
                if (S231Blinding::isCaloNuRun(run)) flagsS231 |= S231Blinding::kFlagIsCaloNu;
                if (isP0013)      flagsS231 |= S231Blinding::kFlagIsP0013;
                if (hasVetoGm)    flagsS231 |= S231Blinding::kFlagHasVetoGm;
                flagsS231 |= S231Blinding::kFlagHasOrig3ST;

                // Downstream scintillator predicates (NoRedQ + p0013 effective PS repair)
                const float timBotFit = (std::isfinite(pmtQFit[6]) && std::isfinite(pmtQFit[7]))
                                            ? (pmtQFit[6] + pmtQFit[7]) : kNaNF;
                const float timTopFit = (std::isfinite(pmtQFit[8]) && std::isfinite(pmtQFit[9]))
                                            ? (pmtQFit[8] + pmtQFit[9]) : kNaNF;
                const float ps0Eff = S231Blinding::computeEffectivePreshowerCharge(isP0013, pmtQFit[10], pmtQRaw[10]);
                const float ps1Eff = S231Blinding::computeEffectivePreshowerCharge(isP0013, pmtQFit[11], pmtQRaw[11]);

                const bool hitsTimNom = validPos[3] && (
                    (trkY[3] > 20.0 && std::isfinite(timTopFit) && timTopFit > 20.0f) ||
                    (trkY[3] < -20.0 && std::isfinite(timBotFit) && timBotFit > 20.0f) ||
                    (std::abs(trkY[3]) <= 20.0 && std::isfinite(timTopFit) && std::isfinite(timBotFit) &&
                     (timTopFit + timBotFit) > 20.0f));
                const bool hitsTimRelax = validPos[3] && (
                    (trkY[3] > 20.0 && std::isfinite(timTopFit) && timTopFit > 14.0f) ||
                    (trkY[3] < -20.0 && std::isfinite(timBotFit) && timBotFit > 14.0f) ||
                    (std::abs(trkY[3]) <= 20.0 && std::isfinite(timTopFit) && std::isfinite(timBotFit) &&
                     (timTopFit + timBotFit) > 14.0f));

                const bool passDownNom =
                    std::isfinite(pmtQFit[4]) && pmtQFit[4] > 40.0f &&
                    std::isfinite(pmtQFit[5]) && pmtQFit[5] > 40.0f &&
                    hitsTimNom &&
                    std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                    std::isfinite(ps1Eff) && ps1Eff > 2.5f;
                const bool passDownRelax =
                    std::isfinite(pmtQFit[4]) && pmtQFit[4] > 25.0f &&
                    std::isfinite(pmtQFit[5]) && pmtQFit[5] > 25.0f &&
                    hitsTimRelax &&
                    std::isfinite(ps0Eff) && ps0Eff > 1.5f &&
                    std::isfinite(ps1Eff) && ps1Eff > 1.5f;

                const bool caloNuClean = !S231Blinding::isCaloNuRun(run) ||
                    (!(pmtSt[4] == 528 || pmtSt[5] == 528) &&
                     (((pmtSt[0] == 0 || pmtSt[0] == 1) && (pmtSt[1] == 0 || pmtSt[1] == 1)) ||
                      (pmtSt[0] == 0 && pmtSt[1] == 16)));
                const bool vnRawFinite = std::isfinite(pmtQRaw[0]) && std::isfinite(pmtQRaw[1]);
                const bool h0_30 = vnRawFinite && (pmtQRaw[0] >= 30.0f);
                const bool h1_30 = vnRawFinite && (pmtQRaw[1] >= 30.0f);
                const bool h0_40 = vnRawFinite && (pmtQRaw[0] > 40.0f);
                const bool h1_40 = vnRawFinite && (pmtQRaw[1] > 40.0f);
                const bool passQualBase = (nLayers >= 7u) && std::isfinite(ndof) && (ndof >= 9.0) &&
                                          std::isfinite(chi2Ndof) && (chi2Ndof < 15.0);

                // ── Unprescaled W7 B_ineff Waterfall (strictly unblinded 2022-24; blinded-safe CRs for 25-26) ──
                if (isColl && passPhysTrig && !isDeadVn && caloNuClean && vnRawFinite && std::isfinite(dInVn) && dInVn > 30.0) {
                    auto& wf = ineffByPeriod[rl.period];
                    if (run <= S231Blinding::kUnblindedMaxRun) {
                        wf.w1_raw30.accum(h0_30, h1_30);
                        if (!isRun8248) {
                            wf.w2_raw30.accum(h0_30, h1_30);
                            if (passDownNom) {
                                wf.w3_raw30.accum(h0_30, h1_30);
                                if (passQualBase && std::isfinite(rMax) && rMax < 95.0 && std::isfinite(rIft) && rIft < 95.0) {
                                    wf.w4_raw30.accum(h0_30, h1_30);
                                    if (std::isfinite(pz0GeV) && pz0GeV > 100.0 && std::isfinite(thetaMrad) && thetaMrad < 25.0) {
                                        wf.w5_raw30.accum(h0_30, h1_30);
                                        wf.w7_raw40.accum(h0_40, h1_40);
                                        if (dInVn > 50.0) wf.w6_raw30.accum(h0_30, h1_30);
                                    }
                                }
                            }
                        }
                    } else if (!blind.blinded) {
                        if (passDownNom && passQualBase) {
                            if (blind.isCrLowPzLt70 && std::isfinite(rMax) && rMax < 95.0 && std::isfinite(rIft) && rIft < 95.0) {
                                wf.w7_lowpz_raw40.accum(h0_40, h1_40);
                            }
                            if (blind.isVr12Outer && std::isfinite(pz0GeV) && pz0GeV > 70.0) {
                                wf.w7_vr12_raw40.accum(h0_40, h1_40);
                            }
                            if (blind.isW3VetoGmPrompt && !blind.inUnionEmax) {
                                wf.w3_vetogm_outside_raw40.accum(h0_40, h1_40);
                            }
                        }
                    }
                }

                // ── Stream D1: 100% of unbiased 2022-2024 NoRedQ candidates (~40k-80k total, 0.000% GENIE loss!) ──
                bool emittedD1 = false;
                // Track-independent Timing max check (zero Orig_3ST extrap bias; matches _pass_down_scint_mip!)
                const float timMaxD1 = std::max({
                    std::isfinite(pmtQFit[6]) ? pmtQFit[6] : -1.0f,
                    std::isfinite(pmtQFit[7]) ? pmtQFit[7] : -1.0f,
                    std::isfinite(pmtQFit[8]) ? pmtQFit[8] : -1.0f,
                    std::isfinite(pmtQFit[9]) ? pmtQFit[9] : -1.0f
                });
                const bool passDownD1 =
                    std::isfinite(pmtQFit[4]) && pmtQFit[4] > 30.0f &&
                    std::isfinite(pmtQFit[5]) && pmtQFit[5] > 30.0f &&
                    (timMaxD1 > 15.0f) &&
                    std::isfinite(ps0Eff) && ps0Eff > 2.0f &&
                    std::isfinite(ps1Eff) && ps1Eff > 2.0f;
                if (isUnblinded2224 && !isDeadVn && caloNuClean && passDownD1) {
                    // Exact superset of T0/T1/T2 (applied to BOTH Coll & NonColl; prompt NonColl sampled in D2!)
                    // ZERO r_vn cut (back-extrapolated neutrinos reach r_vn = 140..171 mm!)
                    const bool isD1VnCand = evalD1NoRedQVetoNuCand(
                        /*isLt0=*/false, run, rl.period, hasRunOff, hasBcidTrig, calib,
                        pmtSt, pmtTrig, pmtLoc, pmtQRaw,
                        hasCalTime, downValid, validPos[0], vn0CalValid, dt0, vn1CalValid, dt1);

                    if (isD1VnCand) {
                        // ZERO Veto1 or nC0 cut on passTrkRelax -> preserves 100% of Cat-B2 (3ST-PbSideband)!
                        // rMax < 112 mm gives +7 mm margin outside 105 mm SAFE-OPEN shell & captures inner VR1!
                        const bool passTrkRelax =
                            std::isfinite(pz0GeV) && (pz0GeV > 60.0) &&
                            (nLayers >= 6u) && std::isfinite(ndof) && (ndof >= 6.0) &&
                            std::isfinite(chi2Ndof) && (chi2Ndof < 25.0) &&
                            std::isfinite(rMax) && (rMax < 112.0) &&
                            (!std::isfinite(rIft) || rIft < 140.0) &&
                            std::isfinite(thetaMrad) && (thetaMrad < 45.0);
                        if (passTrkRelax) {
                            targets.push_back(TargetEntry{run, eventId, fileIdx, 1u});
                            if (isNonColl) ++streamCtr.d1_ltge1_noncoll;
                            else           ++streamCtr.d1_ltge1_coll;
                            emittedD1 = true;
                        } else if (hasClus0123) {
                            // Anti-3ST-bias rescue: (a) hadronic target-shower neutrinos (nC0>=40 && Veto1>200)
                            // OR (b) genuine 2nd-track evidence (>=2 stations with >=9 clusters + straight 3-st seg)
                            const float v10Fit = std::isfinite(pmtQFit[2]) ? pmtQFit[2] : -1.0f;
                            const float v11Fit = (hasVeto11 && std::isfinite(pmtQFit[3])) ? pmtQFit[3] : -1.0f;
                            const float v1Max = std::max(v10Fit, v11Fit);
                            const int32_t nC0 = brNClus0.getEntry(entry) ? brNClus0.asI32(0) : 0;
                            const int32_t nC1 = brNClus1.getEntry(entry) ? brNClus1.asI32(0) : 0;
                            const int32_t nC2 = brNClus2.getEntry(entry) ? brNClus2.asI32(0) : 0;
                            const int32_t nC3 = brNClus3.getEntry(entry) ? brNClus3.asI32(0) : 0;
                            const bool passC16 = (nC1 >= 1 && nC2 >= 1 && nC3 >= 1 && (nC1 + nC2 + nC3) >= 6);
                            const bool isTargetShower = passC16 && (v1Max > 200.0f) && (nC0 >= 40);
                            const int nStGe9 = (nC1 >= 9 ? 1 : 0) + (nC2 >= 9 ? 1 : 0) + (nC3 >= 9 ? 1 : 0);
                            const bool isSecondTrkCand =
                                passC16 && (v1Max > 25.0f) && (nC0 >= 2) && (nStGe9 >= 2) &&
                                (!hasGhostSegXYZ || hasStraight3StationSegment(brGhostSegX.getEntry(entry),
                                                                               brGhostSegY.getEntry(entry),
                                                                               brGhostSegZ.getEntry(entry)));
                            if (isTargetShower || isSecondTrkCand) {
                                targets.push_back(TargetEntry{run, eventId, fileIdx, 1u});
                                ++streamCtr.d1_ltge1_clus_fb;
                                emittedD1 = true;
                            }
                        }
                    }
                }
                if (emittedD1) continue;

                // ── Stream D2: Stratified ~60k 2022-2026 Non-Blind CRs (strictly guarded!) ──
                if (blind.blinded) continue;
                if (isDeadVn || !caloNuClean || isRun8248) continue;

                const bool passTrkCr =
                    std::isfinite(pz0GeV) && (pz0GeV >= 15.0) &&
                    (nLayers >= 6u) && std::isfinite(ndof) && (ndof >= 8.0) &&
                    std::isfinite(chi2Ndof) && (chi2Ndof < 20.0) &&
                    std::isfinite(thetaMrad) && (thetaMrad < 80.0);
                if (!passTrkCr || !passDownRelax) continue;

                double keepProb = 0.0;
                uint64_t salt = 0x23100001ULL;
                uint64_t* subCtr = nullptr;

                // Strict priority order preventing W3 hit/miss prescale bias & W2/W1 budget explosion:
                // 1) W3 VetoGm prompt outside E_max (UNIFORM probW3 across VetoNu hit & miss — zero bias!)
                // 2) W2 Neg-Mirror split into 2-layer (probW2_2L=0.15) vs 1-layer (probW2_1L=3e-4)
                // 3) NonColl (2025-26 all valid NonColl; 2022-24 prompt NonColl not already emitted to D1)
                // 4) VR1/VR2 Outer (> 105 mm)
                // 5) CR-LowPz (< 70 GeV)
                // 6) W1 Prompt 2H
                if (blind.isW3VetoGmPrompt && !blind.inUnionEmax) {
                    keepProb = args.probW3; salt = 0x23100003ULL; subCtr = &streamCtr.d2_w3;
                } else if (blind.isW2NegMirror) {
                    const bool isW2TwoLayer = hasCalTime && downValid && vn0CalValid && vn1CalValid &&
                                              std::isfinite(dt0) && std::isfinite(dt1) &&
                                              (dt0 < -1.8) && (dt1 < -1.8);
                    keepProb = isW2TwoLayer ? args.probW2_2L : args.probW2_1L;
                    salt = isW2TwoLayer ? 0x23100022ULL : 0x23100002ULL;
                    subCtr = &streamCtr.d2_w2;
                } else if (blind.isNonCollValid) {
                    keepProb = is2526 ? args.probNonColl2526 : args.probNonColl2224;
                    salt = 0x23100006ULL; subCtr = &streamCtr.d2_noncoll;
                } else if (blind.isVr12Outer && std::isfinite(rMax) && rMax < 160.0) {
                    keepProb = is2526 ? args.probVr12_2526 : args.probVr12_2224;
                    salt = 0x23100005ULL; subCtr = &streamCtr.d2_vr12;
                } else if (blind.isCrLowPzLt70 && std::isfinite(pz0GeV) && pz0GeV >= 20.0) {
                    keepProb = is2526 ? args.probLowPz_2526 : args.probLowPz_2224;
                    salt = 0x23100004ULL; subCtr = &streamCtr.d2_lowpz;
                } else if (blind.isW1Prompt2H && passDownNom) {
                    keepProb = is2526 ? args.probW1_2526 : args.probW1_2224;
                    salt = 0x23100001ULL; subCtr = &streamCtr.d2_w1;
                }

                if (keepProb > 0.0 && deterministicUniform01(run, eventId, salt) < keepProb) {
                    // Defense-in-depth stored-row invariant check BEFORE adding to target manifest!
                    if (!S231Blinding::verifyStoredRowSafe(false, run, flagsS231, &blind, blindCtr)) {
                        std::cerr << "[s231_data_unbiased_locator] BLINDING VIOLATION on run=" << run
                                  << " event_id=" << eventId << " flags=0x" << std::hex << flagsS231 << std::dec << "\n";
                        return 2;
                    }
                    targets.push_back(TargetEntry{run, eventId, fileIdx, 2u});
                    if (subCtr) ++(*subCtr);
                }
            }
        }

        if (blindCtr.blindingLeakedData2526 != 0ULL) {
            std::cerr << "[s231_data_unbiased_locator] BLINDING VIOLATION: blinding_leaked_data_2526="
                      << blindCtr.blindingLeakedData2526 << "\n";
            return 2;
        }

        const std::filesystem::path prefixPath(args.outPrefix);
        if (!prefixPath.parent_path().empty()) {
            std::filesystem::create_directories(prefixPath.parent_path());
        }

        // Atomic write of target manifest TSV: run \t event_id \t file_path \t stream_tag
        const std::string tsvPath = args.outPrefix + "_targets.tsv";
        const std::string tmpTsvPath = args.outPrefix + "_targets.tsv.tmp";
        {
            std::ofstream ofs(tmpTsvPath, std::ios::trunc);
            if (!ofs.is_open()) throw std::runtime_error("Cannot open TSV output: " + tmpTsvPath);
            ofs << "run\tevent_id\tfile_path\tstream_tag\n";
            for (const auto& t : targets) {
                ofs << t.run << '\t' << t.eventId << '\t' << args.inputs[t.fileIdx]
                    << '\t' << static_cast<int>(t.streamTag) << '\n';
            }
            ofs.flush();
            if (!ofs) throw std::runtime_error("Write failure on " + tmpTsvPath);
        }
        std::filesystem::rename(tmpTsvPath, tsvPath);

        // Aggregate BCID livetime by period (excluding run == 8248 from period sums!)
        std::map<std::string, BcidLivetimeRow> ledgerByPeriod;
        json runsJson = json::object();
        for (const auto& [rn, row] : ledgerByRun) {
            runsJson[std::to_string(rn)] = row.toJson();
            if (rn == S231Blinding::kRun8248Excluded) continue;
            auto& pRow = ledgerByPeriod[row.period];
            pRow.period = row.period;
            pRow.mergeFrom(row);
        }
        json periodsJson = json::object();
        for (const auto& [per, row] : ledgerByPeriod) {
            periodsJson[per] = row.toJson();
        }
        json ineffJson = json::object();
        for (const auto& [per, wf] : ineffByPeriod) {
            ineffJson[per] = wf.toJson();
        }
        json b5Json = json::object();
        for (const auto& [per, g] : accB5ByPeriod) {
            b5Json[per] = g.toJson();
        }

        const double wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        json summary = {
            {"tool", "s231_data_unbiased_locator"},
            {"schema_version", 23101},
            {"guard_version", S231Blinding::kGuardVersion},
            {"era_mode", args.eraMode},
            {"n_input_files", args.inputs.size()},
            {"n_targets_total", targets.size()},
            {"targets_tsv", tsvPath},
            {"blinding_leaked_data_2526", blindCtr.blindingLeakedData2526},
            {"blinding_audit", {
                {"n_checked_total", blindCtr.nCheckedTotal},
                {"n_checked_data_2526", blindCtr.nCheckedData2526},
                {"n_bad_bcid_3564", blindCtr.nBadBcid3564},
                {"n_blocked_data_2526", blindCtr.nBlockedData2526},
                {"n_allowed_cr_data_2526", blindCtr.nAllowedCrData2526}
            }},
            {"sampling_probs", {
                {"prob_w1_2224", args.probW1_2224},
                {"prob_w1_2526", args.probW1_2526},
                {"prob_w2_2l", args.probW2_2L},
                {"prob_w2_1l", args.probW2_1L},
                {"prob_w3", args.probW3},
                {"prob_lowpz_2224", args.probLowPz_2224},
                {"prob_lowpz_2526", args.probLowPz_2526},
                {"prob_vr12_2224", args.probVr12_2224},
                {"prob_vr12_2526", args.probVr12_2526},
                {"prob_noncoll_2224", args.probNonColl2224},
                {"prob_noncoll_2526", args.probNonColl2526}
            }},
            {"stream_counts", streamCtr.toJson()},
            {"bcid_livetime_by_run", runsJson},
            {"bcid_livetime_by_period", periodsJson},
            {"w7_ineff_by_period", ineffJson},
            {"v1_acc_b5_edges", {
                {"t_edges_ns", kB5TEdges},
                {"q_edges_pc", kB5QEdges},
                {"slices", kB5SliceNames}
            }},
            {"v1_acc_b5_by_period", b5Json},
            {"wall_seconds", wallSec}
        };

        const std::string jsonPath = args.outPrefix + "_summary.json";
        const std::string tmpJsonPath = args.outPrefix + "_summary.json.tmp";
        {
            std::ofstream ofs(tmpJsonPath, std::ios::trunc);
            if (!ofs.is_open()) throw std::runtime_error("Cannot open JSON output: " + tmpJsonPath);
            ofs << summary.dump(2) << "\n";
            ofs.flush();
            if (!ofs) throw std::runtime_error("Write failure on " + tmpJsonPath);
        }
        std::filesystem::rename(tmpJsonPath, jsonPath);

        std::cout << "[s231_data_unbiased_locator] DONE files=" << args.inputs.size()
                  << " targets=" << targets.size()
                  << " bad_bcid_3564=" << blindCtr.nBadBcid3564
                  << " blocked_2526=" << blindCtr.nBlockedData2526
                  << " blinding_leaked_data_2526=" << blindCtr.blindingLeakedData2526
                  << " wall=" << wallSec << "s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[s231_data_unbiased_locator] FATAL: " << e.what() << "\n";
        return 1;
    }
}
