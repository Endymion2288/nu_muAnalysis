/**
 * Stage 231 — Single-Core Env A C++17 Fast 64-Byte-Aligned SoA Cache Builder
 * (`s231_fast_soa_builder.cxx`, Schema 23101)
 *
 * Scans all compact ZSTD-9 ROOT vault files under `--input-dir` (or explicit lists),
 * demultiplexes rows strictly by `sample_kind` (`0->data`, `1..5->genie`, `6->fluka`,
 * `{7,10}->nh`, `8->muongun`, `9->mfis`), and writes 64-byte-aligned `memmap` binary SoA
 * caches under `/tmp/xcheng_s231_cache/`:
 *   - `s231_soa_{data,genie,fluka,nh,muongun,mfis}.bin`
 *   - `s231_soa_manifest.json` (64B offsets, shapes, dtypes, uint64 + string uid64 checksums, audit)
 *   - `s231_truth_denoms.json` (all 13 branches incl. `flux4d_flat[1440]` + `totals`)
 *   - `s231_bcid_livetime_ledger.json` (all 21 vault ledger branches + merged locator summaries)
 *
 * STRICT INVARIANTS (Gate Sets A & B):
 *   1. ZERO waveform-reintegrated charge: runtime branch scan aborts if any forbidden branch exists.
 *   2. Fail-closed `is_mc` vs `sample_kind` & `--data` cross-check: aborts (`exit 2`) on any mismatch.
 *   3. On-the-fly `TimingCalibration.cxx` (`calibrateDataEvent` / `calibrateMCEvent`, using canonical
 *      MC calibration run mapping + collision-free `uid64` seed, exact `VetoNuTofSurface::evalOmega`
 *      BS-TOF applied strictly to Data & prompt-muon MC `{0,6,8,9}` — zero Trap S224-1 on GENIE!)
 *      evaluated on BOTH `4r16` (`_4st`) and `3r16` (`_3st`) (plus `orig` for blinding!).
 *   4. Fail-closed `S231NoRedQBlindingGuard.h` (`v3.0`) enforced on 100% of Data rows across
 *      `{4ST, Rot3ST, Orig3ST}` union: aborts (`exit 2`, NO `.bin` / NO manifest) if
 *      `blinding_leaked_data_2526 != 0`!
 *   5. `p0013` `ps0_q_eff`/`ps1_q_eff` (`0.928 * raw`, excluding `19878/20012`) verified/enforced.
 *   6. Strictly single-core execution (NO ROOT::EnableImplicitMT), strict IEEE-754 FP64/FP32.
 */

#include "S231NoRedQBlindingGuard.h"
#include "ScannerIoUtils.h"
#include "TimingCalibration.h"

#include <TBranch.h>
#include <TFile.h>
#include <TLeaf.h>
#include <TObjArray.h>
#include <TTree.h>

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
#include <system_error>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;
using TimingCalib::DownstreamMode;
using TimingCalib::TimingCalibrator;
using TimingCalib::TimingChannel;
using TimingCalib::kGridMinMm;
using TimingCalib::kGridN;
using TimingCalib::kGridStepMm;
using TimingCalib::kLhcClockPeriodNs;
using TimingCalib::kNumChannels;

constexpr int kSchemaVersion = 23101;
constexpr uint64_t kAlignBytes = 64ULL;
constexpr uint64_t kStreamChunkRows = 131072ULL; // ~240 MB/active bucket -> <1.5 GiB peak RSS on 18.7M muongun
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();

static_assert(sizeof(off_t) >= 8, "64-bit off_t required for >4 GiB SoA binary files");

inline uint64_t alignUp64(uint64_t v) noexcept {
    return (v + (kAlignBytes - 1ULL)) & ~(kAlignBytes - 1ULL);
}

void pwriteAll(int fd, const void* buf, uint64_t nbytes, uint64_t offset, const std::string& path) {
    if (nbytes == 0ULL) return;
    if (!buf) {
        throw std::runtime_error("Null buffer in pwriteAll for: " + path);
    }
    const uint64_t maxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (offset > maxOff || nbytes > maxOff - offset) {
        throw std::runtime_error("off_t overflow in pwriteAll for: " + path);
    }
    const auto* ptr = static_cast<const char*>(buf);
    uint64_t done = 0ULL;
    while (done < nbytes) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(nbytes - done, 1ULL << 29));
        const ssize_t rc = ::pwrite(fd, ptr + done, chunk, static_cast<off_t>(offset + done));
        if (rc < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("pwrite failed on " + path + ": " + std::strerror(errno));
        }
        if (rc == 0) {
            throw std::runtime_error("Unexpected 0-byte pwrite on " + path);
        }
        done += static_cast<uint64_t>(rc);
    }
}

// Exact VetoNu Omega bounds & 12x12 grid centers matching bs_hits_xy_extractor.cxx:295-335
constexpr double kOmegaVnXMin = -140.0;
constexpr double kOmegaVnXMax = +160.0;
constexpr double kOmegaVnYMin = -196.0;
constexpr double kOmegaVnYMax = +154.0;
constexpr double kCenterMinMm = kGridMinMm + 0.5 * kGridStepMm; // -137.5 mm
constexpr double kCenterMaxMm = kCenterMinMm + (kGridN - 1) * kGridStepMm; // +137.5 mm

// Exact 4-station split ABCD masks matching UnifiedConsumers.h:51-62
constexpr uint32_t kMaskDownWithPS23 = TimingCalibrator::defaultDownstreamMask();
constexpr uint32_t kMaskDownA =
    (1u << static_cast<int>(TimingChannel::Veto10)) |
    (1u << static_cast<int>(TimingChannel::Veto11)) |
    (1u << static_cast<int>(TimingChannel::Veto20)) |
    (1u << static_cast<int>(TimingChannel::Veto21));
constexpr uint32_t kMaskDownBNoPS23 =
    (1u << static_cast<int>(TimingChannel::Timing01)) |
    (1u << static_cast<int>(TimingChannel::Timing23)) |
    (1u << static_cast<int>(TimingChannel::Preshower0)) |
    (1u << static_cast<int>(TimingChannel::Preshower1));

struct BlindingViolationError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TreeAddrGuard {
    TTree* tree{nullptr};
    ~TreeAddrGuard() {
        if (tree) tree->ResetBranchAddresses();
    }
};

// Map Schema 23101 sample_kind (0..10) -> canonical SoA sample bucket
std::string sampleNameForKind(uint8_t sampleKind) {
    switch (sampleKind) {
        case 0u: return "data";
        case 1u:
        case 2u:
        case 3u:
        case 4u:
        case 5u: return "genie";
        case 6u: return "fluka";
        case 7u:
        case 10u: return "nh";
        case 8u: return "muongun";
        case 9u: return "mfis";
        default:
            throw std::runtime_error("Unsupported Schema 23101 sample_kind=" +
                                     std::to_string(static_cast<int>(sampleKind)) + " (valid: 0..10)");
    }
}

// Canonical MC run number for TimingCalibration::mcFamilyForRun()
int resolveCanonicalMcCalibRun(uint32_t rawRun, uint8_t eraId, bool isCaloNu, uint8_t sampleKind) noexcept {
    // 1. Preserve native calibrated FLUKA MC22/MC24 runs (210000..210099)
    if (rawRun >= 210000u && rawRun < 210100u) {
        return static_cast<int>(rawRun);
    }
    // 2. Preserve ALL native calibrated GENIE runs (including CaloNu per-run overrides 200139/140/146/175/176)
    if ((rawRun >= 200080u && rawRun <= 200101u) ||
        (rawRun >= 200104u && rawRun <= 200115u) ||
        (rawRun >= 200137u && rawRun <= 200147u) ||
        (rawRun >= 200160u && rawRun <= 200183u)) {
        return static_cast<int>(rawRun);
    }
    // 3. MC22 s0010 NH particle guns (100090..100101) -> fluka_mc22_s0010 (avoids +25..30 ns s0014 shift!)
    if (rawRun >= 100090u && rawRun <= 100101u) {
        return 210005;
    }
    // 4. Uncalibrated CaloNu MC (e.g. CaloNu NH gun or custom CaloNu) -> genie_2024_CaloNu family mean
    if (isCaloNu || eraId == 2u || sampleKind == 10u) {
        return 200137;
    }
    // 5. Prompt-muon background MC (FLUKA / MuonGun / MFIS) -> fluka_mc24
    if (sampleKind == 6u || sampleKind == 8u || sampleKind == 9u) {
        return 210012;
    }
    // 6. Era-based uncalibrated GENIE / NH routing -> family means (no per-run override)
    if (eraId == 0u) return 200080; // genie_2022_2023 family mean
    return 200091;                  // genie_2024_noCaloNu family mean
}

// ── 64-Byte-Aligned Chunked-pwrite Streaming Binary Writer (O(1) RAM, RAII-safe) ──
class StreamedSoaWriter {
public:
    StreamedSoaWriter(const std::filesystem::path& tmpPath,
                      const std::filesystem::path& finalPath,
                      uint64_t totalBinBytes)
        : m_tmpPath(tmpPath), m_finalPath(finalPath), m_totalBytes(totalBinBytes) {
        const uint64_t maxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
        if (totalBinBytes > maxOff) {
            throw std::runtime_error("SoA binary exceeds off_t max: " + tmpPath.string());
        }
        m_fd = ::open(m_tmpPath.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (m_fd < 0) {
            throw std::runtime_error("Cannot open SoA temp binary " + m_tmpPath.string() +
                                     ": " + std::strerror(errno));
        }
        while (::ftruncate(m_fd, static_cast<off_t>(totalBinBytes)) != 0) {
            if (errno == EINTR) continue;
            const int saved = errno;
            ::close(m_fd);
            m_fd = -1;
            std::error_code ec;
            std::filesystem::remove(m_tmpPath, ec);
            throw std::runtime_error("ftruncate(" + std::to_string(totalBinBytes) + ") failed on " +
                                     m_tmpPath.string() + ": " + std::strerror(saved));
        }
    }

    StreamedSoaWriter(const StreamedSoaWriter&) = delete;
    StreamedSoaWriter& operator=(const StreamedSoaWriter&) = delete;

    ~StreamedSoaWriter() {
        if (m_fd >= 0) {
            ::close(m_fd);
            m_fd = -1;
        }
        if (!m_committed) {
            std::error_code ec;
            std::filesystem::remove(m_tmpPath, ec);
        }
    }

    void writeAt(uint64_t byteOffset, const void* data, uint64_t nbytes) {
        if (m_fd < 0) {
            throw std::runtime_error("StreamedSoaWriter already closed: " + m_tmpPath.string());
        }
        if (byteOffset > m_totalBytes || nbytes > m_totalBytes - byteOffset) {
            throw std::runtime_error("Out-of-bounds pwrite in " + m_tmpPath.string());
        }
        pwriteAll(m_fd, data, nbytes, byteOffset, m_tmpPath.string());
    }

    uint64_t commit() {
        if (m_fd >= 0) {
            const int fd = m_fd;
            m_fd = -1;
            if (::close(fd) != 0) {
                throw std::runtime_error("close() failed on SoA temp binary " + m_tmpPath.string() +
                                         ": " + std::strerror(errno));
            }
        }
        std::filesystem::rename(m_tmpPath, m_finalPath);
        m_committed = true;
        return m_totalBytes;
    }

    uint64_t totalBytes() const noexcept { return m_totalBytes; }

private:
    std::filesystem::path m_tmpPath;
    std::filesystem::path m_finalPath;
    uint64_t m_totalBytes{0ULL};
    int m_fd{-1};
    bool m_committed{false};
};

// ── Runtime Forbidden-Column Guard (Gate A1) ─────────────────────────────────
void assertZeroForbiddenBranches(TTree* tree, const std::string& filePath) {
    const std::array<std::string, 5> forbidden = {{
        std::string("red") + "uced_charge",
        std::string("q0_") + "red",
        std::string("q1_") + "red",
        std::string("vn0_") + "red_q",
        std::string("vn1_") + "red_q"
    }};
    TObjArray* blist = tree ? tree->GetListOfBranches() : nullptr;
    if (!blist) return;
    const int nB = blist->GetEntries();
    for (int i = 0; i < nB; ++i) {
        auto* obj = blist->At(i);
        if (!obj) continue;
        std::string bname(obj->GetName());
        std::string lower = bname;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        for (const auto& tok : forbidden) {
            if (lower.find(tok) != std::string::npos) {
                throw std::runtime_error("FORBIDDEN COLUMN VIOLATION (Gate A1): branch '" + bname +
                                         "' in " + filePath);
            }
        }
    }
}

// ── Exact VetoNuTofSurface::evalOmega & evalLegacyClamp150 (bs_hits_xy_extractor.cxx:295-335) ──
struct VetoNuTofSurface {
    std::array<double, kGridN * kGridN> tBar{};
    bool valid{false};

    static double eval1DExtrap(const double vals[kGridN], double uMm) noexcept {
        if (uMm <= kCenterMinMm) {
            const double slopeLo = (vals[2] - vals[0]) / (2.0 * kGridStepMm);
            return vals[0] + slopeLo * (uMm - kCenterMinMm);
        }
        if (uMm >= kCenterMaxMm) {
            const double slopeHi = (vals[kGridN - 1] - vals[kGridN - 3]) / (2.0 * kGridStepMm);
            return vals[kGridN - 1] + slopeHi * (uMm - kCenterMaxMm);
        }
        const double fIdx = (uMm - kCenterMinMm) / kGridStepMm;
        const int i0 = std::clamp(static_cast<int>(std::floor(fIdx)), 0, kGridN - 2);
        const double frac = std::clamp(fIdx - static_cast<double>(i0), 0.0, 1.0);
        return vals[i0] * (1.0 - frac) + vals[i0 + 1] * frac;
    }

    double evalOmega(double xMm, double yMm) const noexcept {
        if (!valid || !std::isfinite(xMm) || !std::isfinite(yMm)) return 0.0;
        const double x = std::clamp(xMm, kOmegaVnXMin, kOmegaVnXMax);
        const double y = std::clamp(yMm, kOmegaVnYMin, kOmegaVnYMax);
        double colAtY[kGridN];
        for (int ix = 0; ix < kGridN; ++ix) {
            colAtY[ix] = eval1DExtrap(&tBar[static_cast<size_t>(ix * kGridN)], y);
        }
        return eval1DExtrap(colAtY, x);
    }

    double evalLegacyClamp150(double xMm, double yMm) const noexcept {
        if (!valid || !std::isfinite(xMm) || !std::isfinite(yMm)) return 0.0;
        const int ix = std::clamp(static_cast<int>(std::floor((xMm - kGridMinMm) / kGridStepMm)), 0, kGridN - 1);
        const int iy = std::clamp(static_cast<int>(std::floor((yMm - kGridMinMm) / kGridStepMm)), 0, kGridN - 1);
        return tBar[static_cast<size_t>(ix * kGridN + iy)];
    }
};

// ── Stage 223 Optimal Backscatter-TOF Parameters (`F_dual_D2fixed_E2`) ───────
struct BsTofPeriodParams {
    double s00{0.030};
    double s01{-0.0025};
    double s11{0.033};
};

struct BsTofConfig {
    double rWx{10.0};
    double rWy{-21.0};
    double alphaX{0.44};
    double alphaY{0.35};
    BsTofPeriodParams fallback{};
    std::unordered_map<std::string, BsTofPeriodParams> perPeriod;
    std::unordered_map<std::string, std::array<VetoNuTofSurface, 2>> vnSurfaces;

    void loadJson(const std::string& path) {
        if (path.empty() || !std::filesystem::exists(path)) {
            throw std::runtime_error("Missing required --bs-tof-json: " + path);
        }
        std::ifstream ifs(path);
        if (!ifs.is_open()) throw std::runtime_error("Cannot open BS-TOF JSON: " + path);
        const json j = json::parse(ifs);
        if (j.contains("r_center_mm") && j.at("r_center_mm").is_array() && j.at("r_center_mm").size() == 2) {
            rWx = j.at("r_center_mm")[0].get<double>();
            rWy = j.at("r_center_mm")[1].get<double>();
        }
        if (j.contains("alpha_x") && j.at("alpha_x").is_number()) alphaX = j.at("alpha_x").get<double>();
        if (j.contains("alpha_y") && j.at("alpha_y").is_number()) alphaY = j.at("alpha_y").get<double>();
        if (!j.contains("per_period") || !j.at("per_period").is_object()) {
            throw std::runtime_error("BS-TOF JSON missing 'per_period' object: " + path);
        }
        for (auto it = j.at("per_period").begin(); it != j.at("per_period").end(); ++it) {
            const auto& pObj = it.value();
            if (!pObj.contains("sigma_spat_2x2_ns2")) continue;
            const auto& m = pObj.at("sigma_spat_2x2_ns2");
            if (m.is_array() && m.size() == 2 && m[0].is_array() && m[1].is_array() &&
                m[0].size() == 2 && m[1].size() == 2) {
                BsTofPeriodParams pp;
                pp.s00 = m[0][0].get<double>();
                pp.s01 = m[0][1].get<double>();
                pp.s11 = m[1][1].get<double>();
                const double det = pp.s00 * pp.s11 - pp.s01 * pp.s01;
                if (!std::isfinite(pp.s00) || !std::isfinite(pp.s11) || !std::isfinite(pp.s01) ||
                    pp.s00 <= 0.0 || pp.s11 <= 0.0 || det <= 1e-12) {
                    throw std::runtime_error("Non-SPD sigma_spat_2x2_ns2 for period '" + it.key() + "' in " + path);
                }
                perPeriod[it.key()] = pp;
            }
        }
        if (perPeriod.empty()) {
            throw std::runtime_error("No valid per_period SPD matrices loaded from: " + path);
        }
    }

    void loadTofSurfaces(const std::string& tofMapsJsonPath) {
        if (!std::filesystem::exists(tofMapsJsonPath)) {
            throw std::runtime_error("Missing tof_maps_run3.json: " + tofMapsJsonPath);
        }
        std::ifstream ifs(tofMapsJsonPath);
        if (!ifs.is_open()) throw std::runtime_error("Cannot open tof_maps_run3.json: " + tofMapsJsonPath);
        const json root = json::parse(ifs);
        const auto& periods = root.at("periods");
        for (auto it = periods.begin(); it != periods.end(); ++it) {
            const std::string per = it.key();
            const auto& chs = it.value().at("channels");
            std::array<VetoNuTofSurface, 2> pairSurf{};
            const std::array<const char*, 2> names = {{"VetoNu0", "VetoNu1"}};
            for (int p = 0; p < 2; ++p) {
                if (!chs.contains(names[p])) continue;
                const auto& tb = chs.at(names[p]).at("t_bar");
                if (tb.size() != static_cast<size_t>(kGridN * kGridN)) {
                    throw std::runtime_error("Invalid t_bar size for " + per + "/" + names[p]);
                }
                for (size_t k = 0; k < static_cast<size_t>(kGridN * kGridN); ++k) {
                    const double v = tb.at(k).get<double>();
                    if (!std::isfinite(v)) {
                        throw std::runtime_error("Non-finite t_bar entry for " + per + "/" + names[p]);
                    }
                    pairSurf[p].tBar[k] = v;
                }
                pairSurf[p].valid = true;
            }
            vnSurfaces[per] = pairSurf;
        }
        if (vnSurfaces.empty()) {
            throw std::runtime_error("Empty VetoNu TOF surface table in: " + tofMapsJsonPath);
        }
    }

    BsTofPeriodParams paramsForPeriod(const std::string& per) const {
        auto it = perPeriod.find(per);
        return (it != perPeriod.end()) ? it->second : fallback;
    }

    const std::array<VetoNuTofSurface, 2>* surfacesForPeriod(const std::string& per) const {
        auto it = vnSurfaces.find(per);
        return (it != vnSurfaces.end()) ? &it->second : nullptr;
    }
};

// ── Polymorphic Scalar & Fixed-Array Branch Readers (Safe vs uproot/ROOT dtypes) ──
class AnyScalarReader {
public:
    enum class Kind { None, I8, U8, I16, U16, I32, U32, I64, U64, Lng, ULng, F32, F64, Bool };

    bool bind(TTree* t, const std::string& name) {
        m_br = nullptr; m_kind = Kind::None; m_ok = false;
        if (!t || !t->GetBranch(name.c_str())) return false;
        const std::string tn = ScannerIo::getBranchTypeNameFast(t, name, "");
        Int_t rc = -1;
        if (tn == "ULong64_t" || tn == "unsigned long long") {
            m_kind = Kind::U64; rc = t->SetBranchAddress(name.c_str(), &m_u64, &m_br);
        } else if (tn == "Long64_t" || tn == "long long") {
            m_kind = Kind::I64; rc = t->SetBranchAddress(name.c_str(), &m_i64, &m_br);
        } else if (tn == "ULong_t" || tn == "unsigned long" || tn == "uint64_t") {
            m_kind = Kind::ULng; rc = t->SetBranchAddress(name.c_str(), &m_ulng, &m_br);
        } else if (tn == "Long_t" || tn == "long" || tn == "int64_t") {
            m_kind = Kind::Lng; rc = t->SetBranchAddress(name.c_str(), &m_lng, &m_br);
        } else if (tn == "UInt_t" || tn == "unsigned int" || tn == "uint32_t") {
            m_kind = Kind::U32; rc = t->SetBranchAddress(name.c_str(), &m_u32, &m_br);
        } else if (tn == "Int_t" || tn == "int" || tn == "int32_t") {
            m_kind = Kind::I32; rc = t->SetBranchAddress(name.c_str(), &m_i32, &m_br);
        } else if (tn == "UShort_t" || tn == "unsigned short" || tn == "uint16_t") {
            m_kind = Kind::U16; rc = t->SetBranchAddress(name.c_str(), &m_u16, &m_br);
        } else if (tn == "Short_t" || tn == "short" || tn == "int16_t") {
            m_kind = Kind::I16; rc = t->SetBranchAddress(name.c_str(), &m_i16, &m_br);
        } else if (tn == "UChar_t" || tn == "unsigned char" || tn == "uint8_t") {
            m_kind = Kind::U8; rc = t->SetBranchAddress(name.c_str(), &m_u8, &m_br);
        } else if (tn == "Char_t" || tn == "char" || tn == "signed char" || tn == "int8_t") {
            m_kind = Kind::I8; rc = t->SetBranchAddress(name.c_str(), &m_i8, &m_br);
        } else if (tn == "Bool_t" || tn == "bool") {
            m_kind = Kind::Bool; rc = t->SetBranchAddress(name.c_str(), &m_bool, &m_br);
        } else if (tn == "Double_t" || tn == "double") {
            m_kind = Kind::F64; rc = t->SetBranchAddress(name.c_str(), &m_f64, &m_br);
        } else if (tn == "Float_t" || tn == "float") {
            m_kind = Kind::F32; rc = t->SetBranchAddress(name.c_str(), &m_f32, &m_br);
        } else {
            throw std::runtime_error("Unsupported scalar leaf type '" + tn + "' for branch '" + name + "'");
        }
        if (rc < 0 || !m_br) {
            throw std::runtime_error("SetBranchAddress failed for '" + name + "' (type=" + tn + ")");
        }
        return true;
    }

    bool bound() const noexcept { return m_br != nullptr; }

    void read(Long64_t e) {
        if (!m_br) { m_ok = false; return; }
        const Long64_t nb = m_br->GetEntry(e);
        if (nb < 0) throw std::runtime_error(std::string("I/O error on ") + m_br->GetName());
        m_ok = (nb > 0);
    }

    template <typename OutT>
    OutT get(OutT fallback) const noexcept {
        if (!m_ok) return fallback;
        switch (m_kind) {
            case Kind::I8:   return static_cast<OutT>(m_i8);
            case Kind::U8:   return static_cast<OutT>(m_u8);
            case Kind::I16:  return static_cast<OutT>(m_i16);
            case Kind::U16:  return static_cast<OutT>(m_u16);
            case Kind::I32:  return static_cast<OutT>(m_i32);
            case Kind::U32:  return static_cast<OutT>(m_u32);
            case Kind::I64:  return static_cast<OutT>(m_i64);
            case Kind::U64:  return static_cast<OutT>(m_u64);
            case Kind::Lng:  return static_cast<OutT>(m_lng);
            case Kind::ULng: return static_cast<OutT>(m_ulng);
            case Kind::F32:  return static_cast<OutT>(m_f32);
            case Kind::F64:  return static_cast<OutT>(m_f64);
            case Kind::Bool: return static_cast<OutT>(m_bool ? 1 : 0);
            default:         return fallback;
        }
    }

private:
    TBranch* m_br{nullptr};
    Kind m_kind{Kind::None};
    bool m_ok{false};
    Char_t m_i8{0}; UChar_t m_u8{0}; Short_t m_i16{0}; UShort_t m_u16{0};
    Int_t m_i32{0}; UInt_t m_u32{0}; Long64_t m_i64{0}; ULong64_t m_u64{0};
    Long_t m_lng{0}; ULong_t m_ulng{0};
    Float_t m_f32{0.0f}; Double_t m_f64{0.0}; Bool_t m_bool{false};
};

template <typename T, size_t N>
class FixedArrayReader {
public:
    bool bind(TTree* t, const std::string& name) {
        m_br = nullptr; m_isAlt = false;
        if (!t) return false;
        TBranch* br = t->GetBranch(name.c_str());
        if (!br) return false;
        // Validate static leaf array length to prevent buffer overrun on schema mismatch!
        TLeaf* leaf = br->GetLeaf(name.c_str());
        if (!leaf && br->GetListOfLeaves() && br->GetListOfLeaves()->GetEntries() > 0) {
            leaf = static_cast<TLeaf*>(br->GetListOfLeaves()->At(0));
        }
        if (!leaf) {
            throw std::runtime_error("FixedArrayReader: missing leaf descriptor on branch '" + name + "'");
        }
        const Int_t lenStatic = leaf->GetLenStatic();
        if (lenStatic != static_cast<Int_t>(N)) {
            throw std::runtime_error("FixedArrayReader length mismatch on '" + name +
                                     "': expected " + std::to_string(N) +
                                     ", found " + std::to_string(lenStatic));
        }
        const std::string tn = ScannerIo::getBranchTypeNameFast(t, name, "");
        Int_t rc = -1;
        if constexpr (std::is_same_v<T, float>) {
            if (tn == "Double_t" || tn == "double") {
                m_isAlt = true;
                rc = t->SetBranchAddress(name.c_str(), m_altD.data(), &m_br);
            } else {
                rc = t->SetBranchAddress(name.c_str(), m_buf.data(), &m_br);
            }
        } else if constexpr (std::is_same_v<T, double>) {
            if (tn == "Float_t" || tn == "float") {
                m_isAlt = true;
                rc = t->SetBranchAddress(name.c_str(), m_altF.data(), &m_br);
            } else {
                rc = t->SetBranchAddress(name.c_str(), m_buf.data(), &m_br);
            }
        } else if constexpr (std::is_same_v<T, int32_t>) {
            if (tn == "Long64_t" || tn == "long long") {
                m_isAlt = true;
                rc = t->SetBranchAddress(name.c_str(), m_altI64.data(), &m_br);
            } else {
                rc = t->SetBranchAddress(name.c_str(), m_buf.data(), &m_br);
            }
        } else {
            rc = t->SetBranchAddress(name.c_str(), m_buf.data(), &m_br);
        }
        if (rc < 0 || !m_br) {
            throw std::runtime_error("FixedArrayReader failed for '" + name + "' (type=" + tn + ")");
        }
        return true;
    }

    bool bound() const noexcept { return m_br != nullptr; }

    void read(Long64_t e, std::array<T, N>& out, T fallback) {
        if (!m_br) {
            out.fill(fallback);
            return;
        }
        const Long64_t nb = m_br->GetEntry(e);
        if (nb < 0) throw std::runtime_error(std::string("I/O error on array ") + m_br->GetName());
        if (nb == 0) {
            out.fill(fallback);
            return;
        }
        if constexpr (std::is_same_v<T, float>) {
            if (m_isAlt) {
                for (size_t i = 0; i < N; ++i) out[i] = static_cast<float>(m_altD[i]);
            } else {
                out = m_buf;
            }
        } else if constexpr (std::is_same_v<T, double>) {
            if (m_isAlt) {
                for (size_t i = 0; i < N; ++i) out[i] = static_cast<double>(m_altF[i]);
            } else {
                out = m_buf;
            }
        } else if constexpr (std::is_same_v<T, int32_t>) {
            if (m_isAlt) {
                for (size_t i = 0; i < N; ++i) out[i] = static_cast<int32_t>(m_altI64[i]);
            } else {
                out = m_buf;
            }
        } else {
            out = m_buf;
        }
    }

private:
    TBranch* m_br{nullptr};
    bool m_isAlt{false};
    std::array<T, N> m_buf{};
    std::array<Float_t, N> m_altF{};
    std::array<Double_t, N> m_altD{};
    std::array<Long64_t, N> m_altI64{};
};

// ── SoA Column Abstraction (Scalar & Fixed-Dim 2D) ───────────────────────────
struct SoaColBase {
    std::string name;
    std::string dtype;
    size_t elemSize{0};
    size_t innerDim{1};
    virtual ~SoaColBase() = default;
    uint64_t rowStrideBytes() const noexcept {
        return static_cast<uint64_t>(elemSize) * static_cast<uint64_t>(innerDim);
    }
    virtual size_t nRows() const = 0;
    virtual uint64_t nBytes() const = 0;
    virtual const void* data() const = 0;
    virtual void clear() = 0;
    virtual void reserveRows(size_t n) = 0;
};

template <typename T>
struct SoaScalarCol final : public SoaColBase {
    std::vector<T> buf;
    SoaScalarCol(std::string n, std::string dt) {
        name = std::move(n); dtype = std::move(dt); elemSize = sizeof(T); innerDim = 1;
    }
    void push(T v) { buf.push_back(v); }
    size_t nRows() const override { return buf.size(); }
    uint64_t nBytes() const override { return static_cast<uint64_t>(buf.size()) * sizeof(T); }
    const void* data() const override { return buf.empty() ? nullptr : static_cast<const void*>(buf.data()); }
    void clear() override { buf.clear(); }
    void reserveRows(size_t n) override { buf.reserve(n); }
};

template <typename T, size_t D>
struct SoaArrayCol final : public SoaColBase {
    std::vector<T> buf; // flat C-contiguous [n_rows, D]
    SoaArrayCol(std::string n, std::string dt) {
        name = std::move(n); dtype = std::move(dt); elemSize = sizeof(T); innerDim = D;
    }
    void push(const std::array<T, D>& a) { buf.insert(buf.end(), a.begin(), a.end()); }
    size_t nRows() const override { return buf.size() / D; }
    uint64_t nBytes() const override { return static_cast<uint64_t>(buf.size()) * sizeof(T); }
    const void* data() const override { return buf.empty() ? nullptr : static_cast<const void*>(buf.data()); }
    void clear() override { buf.clear(); }
    void reserveRows(size_t n) override { buf.reserve(n * D); }
};

// ── Track Block Storage (t4_, t3_, orig_) ────────────────────────────────────
struct TrackBlockReaders {
    bool hasS0Cov{false};
    AnyScalarReader long_tracks, valid, charge;
    AnyScalarReader p0, px0, py0, pz0, p1, px1, py1, pz1;
    AnyScalarReader x0, y0, z0, x1, y1, z1;
    AnyScalarReader chi2, ndof, n_layers, n_meas, is_fwd, hit_set, n_hits_st0, n_planes_st0;
    AnyScalarReader r_max_s123, r_max_all, x_max, y_max, z_max;
    AnyScalarReader x_vn, y_vn, x_v1, y_v1, x_v2, y_v2, x_trig, y_trig;
    AnyScalarReader x_ps1, y_ps1, x_ps2, y_ps2, x_calo, y_calo;
    AnyScalarReader x_mu1, y_mu1, x_mu2, y_mu2;
    AnyScalarReader cov_pd;
    FixedArrayReader<float, 15> cov15_s0, cov15_s1;
    FixedArrayReader<float, 6> pos6_s0, pos6_s1, basis6_s0, basis6_s1;

    void bind(TTree* t, const std::string& pfx, bool withS0) {
        hasS0Cov = withS0;
        long_tracks.bind(t, pfx + "long_tracks");
        valid.bind(t, pfx + "valid");
        charge.bind(t, pfx + "charge");
        p0.bind(t, pfx + "p0"); px0.bind(t, pfx + "px0"); py0.bind(t, pfx + "py0"); pz0.bind(t, pfx + "pz0");
        p1.bind(t, pfx + "p1"); px1.bind(t, pfx + "px1"); py1.bind(t, pfx + "py1"); pz1.bind(t, pfx + "pz1");
        x0.bind(t, pfx + "x0"); y0.bind(t, pfx + "y0"); z0.bind(t, pfx + "z0");
        x1.bind(t, pfx + "x1"); y1.bind(t, pfx + "y1"); z1.bind(t, pfx + "z1");
        chi2.bind(t, pfx + "chi2"); ndof.bind(t, pfx + "ndof");
        n_layers.bind(t, pfx + "n_layers"); n_meas.bind(t, pfx + "n_meas");
        is_fwd.bind(t, pfx + "is_fwd"); hit_set.bind(t, pfx + "hit_set");
        n_hits_st0.bind(t, pfx + "n_hits_st0"); n_planes_st0.bind(t, pfx + "n_planes_st0");
        r_max_s123.bind(t, pfx + "r_max_s123"); r_max_all.bind(t, pfx + "r_max_all");
        x_max.bind(t, pfx + "x_max"); y_max.bind(t, pfx + "y_max"); z_max.bind(t, pfx + "z_max");
        x_vn.bind(t, pfx + "x_vn"); y_vn.bind(t, pfx + "y_vn");
        x_v1.bind(t, pfx + "x_v1"); y_v1.bind(t, pfx + "y_v1");
        x_v2.bind(t, pfx + "x_v2"); y_v2.bind(t, pfx + "y_v2");
        x_trig.bind(t, pfx + "x_trig"); y_trig.bind(t, pfx + "y_trig");
        x_ps1.bind(t, pfx + "x_ps1"); y_ps1.bind(t, pfx + "y_ps1");
        x_ps2.bind(t, pfx + "x_ps2"); y_ps2.bind(t, pfx + "y_ps2");
        x_calo.bind(t, pfx + "x_calo"); y_calo.bind(t, pfx + "y_calo");
        x_mu1.bind(t, pfx + "x_mu1"); y_mu1.bind(t, pfx + "y_mu1");
        x_mu2.bind(t, pfx + "x_mu2"); y_mu2.bind(t, pfx + "y_mu2");
        cov_pd.bind(t, pfx + "cov_pd");
        if (withS0) {
            cov15_s0.bind(t, pfx + "cov15_s0");
            pos6_s0.bind(t, pfx + "pos6_s0");
            basis6_s0.bind(t, pfx + "basis6_s0");
        }
        cov15_s1.bind(t, pfx + "cov15_s1");
        pos6_s1.bind(t, pfx + "pos6_s1");
        basis6_s1.bind(t, pfx + "basis6_s1");
    }
};

struct TrackBlockRow {
    int16_t long_tracks{0};
    uint8_t valid{0};
    int8_t charge{0};
    float p0{kNaNF}, px0{kNaNF}, py0{kNaNF}, pz0{kNaNF};
    float p1{kNaNF}, px1{kNaNF}, py1{kNaNF}, pz1{kNaNF};
    float x0{kNaNF}, y0{kNaNF}, z0{kNaNF}, x1{kNaNF}, y1{kNaNF}, z1{kNaNF};
    float chi2{kNaNF}, ndof{kNaNF};
    uint8_t n_layers{0};
    int16_t n_meas{-1};
    int8_t is_fwd{-1};
    uint32_t hit_set{0};
    int8_t n_hits_st0{-1}, n_planes_st0{-1};
    float r_max_s123{kNaNF}, r_max_all{kNaNF}, x_max{kNaNF}, y_max{kNaNF}, z_max{kNaNF};
    float x_vn{kNaNF}, y_vn{kNaNF}, x_v1{kNaNF}, y_v1{kNaNF}, x_v2{kNaNF}, y_v2{kNaNF};
    float x_trig{kNaNF}, y_trig{kNaNF}, x_ps1{kNaNF}, y_ps1{kNaNF}, x_ps2{kNaNF}, y_ps2{kNaNF};
    float x_calo{kNaNF}, y_calo{kNaNF};
    float x_mu1{kNaNF}, y_mu1{kNaNF}, x_mu2{kNaNF}, y_mu2{kNaNF};
    uint8_t cov_pd{0};
    std::array<float, 15> cov15_s0{}, cov15_s1{};
    std::array<float, 6> pos6_s0{}, pos6_s1{}, basis6_s0{}, basis6_s1{};

    void readFrom(TrackBlockReaders& r, Long64_t e) {
        // Momenta [GeV]: finite check ONLY (NEVER clip >= 1e5 GeV ultra-straight tracks to NaN!)
        auto rdP = [&](AnyScalarReader& ar) -> float {
            ar.read(e);
            const float v = ar.get<float>(kNaNF);
            return std::isfinite(v) ? v : kNaNF;
        };
        // Spatial coordinates [mm]: map NtupleDumperAlg 999999.0 sentinel (|v| >= 1e5) -> NaN
        auto rdF = [&](AnyScalarReader& ar) -> float {
            ar.read(e);
            const float v = ar.get<float>(kNaNF);
            return (std::isfinite(v) && std::abs(v) < 1.0e5f) ? v : kNaNF;
        };
        r.long_tracks.read(e); long_tracks = r.long_tracks.get<int16_t>(0);
        r.valid.read(e);       valid = r.valid.get<uint8_t>(0);
        r.charge.read(e);      charge = r.charge.get<int8_t>(0);
        p0 = rdP(r.p0); px0 = rdP(r.px0); py0 = rdP(r.py0); pz0 = rdP(r.pz0);
        p1 = rdP(r.p1); px1 = rdP(r.px1); py1 = rdP(r.py1); pz1 = rdP(r.pz1);
        x0 = rdF(r.x0); y0 = rdF(r.y0); z0 = rdF(r.z0);
        x1 = rdF(r.x1); y1 = rdF(r.y1); z1 = rdF(r.z1);
        r.chi2.read(e); chi2 = r.chi2.get<float>(kNaNF);
        r.ndof.read(e); ndof = r.ndof.get<float>(kNaNF);
        r.n_layers.read(e);     n_layers = r.n_layers.get<uint8_t>(0);
        r.n_meas.read(e);       n_meas = r.n_meas.get<int16_t>(-1);
        r.is_fwd.read(e);       is_fwd = r.is_fwd.get<int8_t>(-1);
        r.hit_set.read(e);      hit_set = r.hit_set.get<uint32_t>(0u);
        r.n_hits_st0.read(e);   n_hits_st0 = r.n_hits_st0.get<int8_t>(-1);
        r.n_planes_st0.read(e); n_planes_st0 = r.n_planes_st0.get<int8_t>(-1);
        r_max_s123 = rdF(r.r_max_s123); r_max_all = rdF(r.r_max_all);
        x_max = rdF(r.x_max); y_max = rdF(r.y_max); z_max = rdF(r.z_max);
        x_vn = rdF(r.x_vn); y_vn = rdF(r.y_vn);
        x_v1 = rdF(r.x_v1); y_v1 = rdF(r.y_v1);
        x_v2 = rdF(r.x_v2); y_v2 = rdF(r.y_v2);
        x_trig = rdF(r.x_trig); y_trig = rdF(r.y_trig);
        x_ps1 = rdF(r.x_ps1); y_ps1 = rdF(r.y_ps1);
        x_ps2 = rdF(r.x_ps2); y_ps2 = rdF(r.y_ps2);
        x_calo = rdF(r.x_calo); y_calo = rdF(r.y_calo);
        x_mu1 = rdF(r.x_mu1); y_mu1 = rdF(r.y_mu1);
        x_mu2 = rdF(r.x_mu2); y_mu2 = rdF(r.y_mu2);
        r.cov_pd.read(e); cov_pd = r.cov_pd.get<uint8_t>(0);
        if (r.hasS0Cov) {
            r.cov15_s0.read(e, cov15_s0, kNaNF);
            r.pos6_s0.read(e, pos6_s0, kNaNF);
            r.basis6_s0.read(e, basis6_s0, kNaNF);
        } else {
            cov15_s0.fill(kNaNF); pos6_s0.fill(kNaNF); basis6_s0.fill(kNaNF);
        }
        r.cov15_s1.read(e, cov15_s1, kNaNF);
        r.pos6_s1.read(e, pos6_s1, kNaNF);
        r.basis6_s1.read(e, basis6_s1, kNaNF);
    }
};

struct TrackBlockCols {
    bool withS0{false};
    SoaScalarCol<int16_t>* long_tracks{nullptr};
    SoaScalarCol<uint8_t>* valid{nullptr};
    SoaScalarCol<int8_t>* charge{nullptr};
    SoaScalarCol<float>* p0{nullptr}; SoaScalarCol<float>* px0{nullptr};
    SoaScalarCol<float>* py0{nullptr}; SoaScalarCol<float>* pz0{nullptr};
    SoaScalarCol<float>* p1{nullptr}; SoaScalarCol<float>* px1{nullptr};
    SoaScalarCol<float>* py1{nullptr}; SoaScalarCol<float>* pz1{nullptr};
    SoaScalarCol<float>* x0{nullptr}; SoaScalarCol<float>* y0{nullptr}; SoaScalarCol<float>* z0{nullptr};
    SoaScalarCol<float>* x1{nullptr}; SoaScalarCol<float>* y1{nullptr}; SoaScalarCol<float>* z1{nullptr};
    SoaScalarCol<float>* chi2{nullptr}; SoaScalarCol<float>* ndof{nullptr};
    SoaScalarCol<uint8_t>* n_layers{nullptr};
    SoaScalarCol<int16_t>* n_meas{nullptr};
    SoaScalarCol<int8_t>* is_fwd{nullptr};
    SoaScalarCol<uint32_t>* hit_set{nullptr};
    SoaScalarCol<int8_t>* n_hits_st0{nullptr}; SoaScalarCol<int8_t>* n_planes_st0{nullptr};
    SoaScalarCol<float>* r_max_s123{nullptr}; SoaScalarCol<float>* r_max_all{nullptr};
    SoaScalarCol<float>* x_max{nullptr}; SoaScalarCol<float>* y_max{nullptr}; SoaScalarCol<float>* z_max{nullptr};
    SoaScalarCol<float>* x_vn{nullptr}; SoaScalarCol<float>* y_vn{nullptr};
    SoaScalarCol<float>* x_v1{nullptr}; SoaScalarCol<float>* y_v1{nullptr};
    SoaScalarCol<float>* x_v2{nullptr}; SoaScalarCol<float>* y_v2{nullptr};
    SoaScalarCol<float>* x_trig{nullptr}; SoaScalarCol<float>* y_trig{nullptr};
    SoaScalarCol<float>* x_ps1{nullptr}; SoaScalarCol<float>* y_ps1{nullptr};
    SoaScalarCol<float>* x_ps2{nullptr}; SoaScalarCol<float>* y_ps2{nullptr};
    SoaScalarCol<float>* x_calo{nullptr}; SoaScalarCol<float>* y_calo{nullptr};
    SoaScalarCol<uint8_t>* cov_pd{nullptr};
    SoaArrayCol<float, 15>* cov15_s0{nullptr};
    SoaArrayCol<float, 15>* cov15_s1{nullptr};
    SoaArrayCol<float, 6>* pos6_s0{nullptr};
    SoaArrayCol<float, 6>* pos6_s1{nullptr};
    SoaArrayCol<float, 6>* basis6_s0{nullptr};
    SoaArrayCol<float, 6>* basis6_s1{nullptr};

    void init(std::vector<std::unique_ptr<SoaColBase>>& cols, const std::string& pfx, bool hasS0) {
        withS0 = hasS0;
        auto addS = [&](auto** ptr, const std::string& suf, const std::string& dt) {
            using ColT = std::remove_pointer_t<std::remove_reference_t<decltype(*ptr)>>;
            auto up = std::make_unique<ColT>(pfx + suf, dt);
            *ptr = up.get();
            cols.push_back(std::move(up));
        };
        addS(&long_tracks, "long_tracks", "<i2");
        addS(&valid, "valid", "|u1");
        addS(&charge, "charge", "|i1");
        addS(&p0, "p0", "<f4"); addS(&px0, "px0", "<f4"); addS(&py0, "py0", "<f4"); addS(&pz0, "pz0", "<f4");
        addS(&p1, "p1", "<f4"); addS(&px1, "px1", "<f4"); addS(&py1, "py1", "<f4"); addS(&pz1, "pz1", "<f4");
        addS(&x0, "x0", "<f4"); addS(&y0, "y0", "<f4"); addS(&z0, "z0", "<f4");
        addS(&x1, "x1", "<f4"); addS(&y1, "y1", "<f4"); addS(&z1, "z1", "<f4");
        addS(&chi2, "chi2", "<f4"); addS(&ndof, "ndof", "<f4");
        addS(&n_layers, "n_layers", "|u1");
        addS(&n_meas, "n_meas", "<i2");
        addS(&is_fwd, "is_fwd", "|i1");
        addS(&hit_set, "hit_set", "<u4");
        addS(&n_hits_st0, "n_hits_st0", "|i1"); addS(&n_planes_st0, "n_planes_st0", "|i1");
        addS(&r_max_s123, "r_max_s123", "<f4"); addS(&r_max_all, "r_max_all", "<f4");
        addS(&x_max, "x_max", "<f4"); addS(&y_max, "y_max", "<f4"); addS(&z_max, "z_max", "<f4");
        addS(&x_vn, "x_vn", "<f4"); addS(&y_vn, "y_vn", "<f4");
        addS(&x_v1, "x_v1", "<f4"); addS(&y_v1, "y_v1", "<f4");
        addS(&x_v2, "x_v2", "<f4"); addS(&y_v2, "y_v2", "<f4");
        addS(&x_trig, "x_trig", "<f4"); addS(&y_trig, "y_trig", "<f4");
        addS(&x_ps1, "x_ps1", "<f4"); addS(&y_ps1, "y_ps1", "<f4");
        addS(&x_ps2, "x_ps2", "<f4"); addS(&y_ps2, "y_ps2", "<f4");
        addS(&x_calo, "x_calo", "<f4"); addS(&y_calo, "y_calo", "<f4");
        addS(&cov_pd, "cov_pd", "|u1");
        if (hasS0) addS(&cov15_s0, "cov15_s0", "<f4");
        addS(&cov15_s1, "cov15_s1", "<f4");
        if (hasS0) addS(&pos6_s0, "pos6_s0", "<f4");
        addS(&pos6_s1, "pos6_s1", "<f4");
        if (hasS0) addS(&basis6_s0, "basis6_s0", "<f4");
        addS(&basis6_s1, "basis6_s1", "<f4");
    }

    void push(const TrackBlockRow& r) {
        long_tracks->push(r.long_tracks); valid->push(r.valid); charge->push(r.charge);
        p0->push(r.p0); px0->push(r.px0); py0->push(r.py0); pz0->push(r.pz0);
        p1->push(r.p1); px1->push(r.px1); py1->push(r.py1); pz1->push(r.pz1);
        x0->push(r.x0); y0->push(r.y0); z0->push(r.z0);
        x1->push(r.x1); y1->push(r.y1); z1->push(r.z1);
        chi2->push(r.chi2); ndof->push(r.ndof);
        n_layers->push(r.n_layers); n_meas->push(r.n_meas); is_fwd->push(r.is_fwd);
        hit_set->push(r.hit_set); n_hits_st0->push(r.n_hits_st0); n_planes_st0->push(r.n_planes_st0);
        r_max_s123->push(r.r_max_s123); r_max_all->push(r.r_max_all);
        x_max->push(r.x_max); y_max->push(r.y_max); z_max->push(r.z_max);
        x_vn->push(r.x_vn); y_vn->push(r.y_vn);
        x_v1->push(r.x_v1); y_v1->push(r.y_v1);
        x_v2->push(r.x_v2); y_v2->push(r.y_v2);
        x_trig->push(r.x_trig); y_trig->push(r.y_trig);
        x_ps1->push(r.x_ps1); y_ps1->push(r.y_ps1);
        x_ps2->push(r.x_ps2); y_ps2->push(r.y_ps2);
        x_calo->push(r.x_calo); y_calo->push(r.y_calo);
        cov_pd->push(r.cov_pd);
        if (withS0) cov15_s0->push(r.cov15_s0);
        cov15_s1->push(r.cov15_s1);
        if (withS0) pos6_s0->push(r.pos6_s0);
        pos6_s1->push(r.pos6_s1);
        if (withS0) basis6_s0->push(r.basis6_s0);
        basis6_s1->push(r.basis6_s1);
    }
};

// ── On-the-Fly Timing Calibration Output Per Track View (_4st and _3st) ──────
struct ViewTimingResult {
    bool hasCalibratedTime{false};
    bool downValid{false};
    bool vn0CalValid{false};
    bool vn1CalValid{false};
    float t0_down{kNaNF};
    float sig_t0_down{kNaNF};
    float chi2_ndof_down{kNaNF};
    float dt0{kNaNF};
    float dt1{kNaNF};
    float sig_dt0{kNaNF};
    float sig_dt1{kNaNF};
    float dt0_bs{kNaNF};
    float dt1_bs{kNaNF};
    float dt_comb_bs{kNaNF};
    float dchi2_back_2x2{kNaNF};
    float rf_comb_dist_k6{kNaNF};
    float u0{kNaNF};
    float u1{kNaNF};
    int8_t n_down_used{0};
    int8_t n_down_st{0};
    uint8_t down_guard_ok{0};
    uint8_t unwrap_anom{0};
};

struct ViewTimingCols {
    SoaScalarCol<float>* t0_down{nullptr};
    SoaScalarCol<float>* sig_t0_down{nullptr};
    SoaScalarCol<float>* chi2_ndof_down{nullptr};
    SoaScalarCol<float>* dt0{nullptr};
    SoaScalarCol<float>* dt1{nullptr};
    SoaScalarCol<float>* sig_dt0{nullptr};
    SoaScalarCol<float>* sig_dt1{nullptr};
    SoaScalarCol<float>* dt0_bs{nullptr};
    SoaScalarCol<float>* dt1_bs{nullptr};
    SoaScalarCol<float>* dt_comb_bs{nullptr};
    SoaScalarCol<float>* dchi2_back_2x2{nullptr};
    SoaScalarCol<float>* rf_comb_dist_k6{nullptr};
    SoaScalarCol<float>* u0{nullptr};
    SoaScalarCol<float>* u1{nullptr};
    SoaScalarCol<int8_t>* n_down_used{nullptr};
    SoaScalarCol<int8_t>* n_down_st{nullptr};
    SoaScalarCol<uint8_t>* down_guard_ok{nullptr};
    SoaScalarCol<uint8_t>* unwrap_anom{nullptr};

    void init(std::vector<std::unique_ptr<SoaColBase>>& cols, const std::string& sfx) {
        auto addS = [&](auto** ptr, const std::string& base, const std::string& dt) {
            using ColT = std::remove_pointer_t<std::remove_reference_t<decltype(*ptr)>>;
            auto up = std::make_unique<ColT>(base + sfx, dt);
            *ptr = up.get();
            cols.push_back(std::move(up));
        };
        addS(&t0_down, "t0_down", "<f4");
        addS(&sig_t0_down, "sig_t0_down", "<f4");
        addS(&chi2_ndof_down, "chi2_ndof_down", "<f4");
        addS(&dt0, "dt0", "<f4");
        addS(&dt1, "dt1", "<f4");
        addS(&sig_dt0, "sig_dt0", "<f4");
        addS(&sig_dt1, "sig_dt1", "<f4");
        addS(&dt0_bs, "dt0_bs", "<f4");
        addS(&dt1_bs, "dt1_bs", "<f4");
        addS(&dt_comb_bs, "dt_comb_bs", "<f4");
        addS(&dchi2_back_2x2, "dchi2_back_2x2", "<f4");
        addS(&rf_comb_dist_k6, "rf_comb_dist_k6", "<f4");
        addS(&u0, "u0", "<f4");
        addS(&u1, "u1", "<f4");
        addS(&n_down_used, "n_down_used", "|i1");
        addS(&n_down_st, "n_down_st", "|i1");
        addS(&down_guard_ok, "down_guard_ok", "|u1");
        addS(&unwrap_anom, "unwrap_anom", "|u1");
    }

    void push(const ViewTimingResult& r) {
        t0_down->push(r.t0_down); sig_t0_down->push(r.sig_t0_down); chi2_ndof_down->push(r.chi2_ndof_down);
        dt0->push(r.dt0); dt1->push(r.dt1); sig_dt0->push(r.sig_dt0); sig_dt1->push(r.sig_dt1);
        dt0_bs->push(r.dt0_bs); dt1_bs->push(r.dt1_bs);
        dt_comb_bs->push(r.dt_comb_bs); dchi2_back_2x2->push(r.dchi2_back_2x2);
        rf_comb_dist_k6->push(r.rf_comb_dist_k6);
        u0->push(r.u0); u1->push(r.u1);
        n_down_used->push(r.n_down_used); n_down_st->push(r.n_down_st);
        down_guard_ok->push(r.down_guard_ok); unwrap_anom->push(r.unwrap_anom);
    }
};

double computeRfCombDistK6(double dt) noexcept {
    if (!std::isfinite(dt)) return kNaN;
    double best = std::numeric_limits<double>::infinity();
    for (int k = 1; k <= 6; ++k) {
        const double d = std::abs(dt - kLhcClockPeriodNs * static_cast<double>(k));
        if (d < best) best = d;
    }
    return best;
}

/**
 * Evaluate full TimingCalibration.cxx + F_dual_D2fixed_E2 2x2 GLS BS-TOF on a track view.
 * - Uses canonical MC run mapping (`resolveCanonicalMcCalibRun`) + collision-free `seedId = uid64 & 0x7FFF...`.
 * - Applies `+(evalLegacyClamp150 - evalOmega)` ONLY on Data & prompt-muon MC `{0, 6, 8, 9}`
 *   (keeps `dt0Bs = dt0, dt1Bs = dt1` on GENIE `{1..5}` & NH `{7,10}`, eliminating Trap S224-1!).
 * - Requires valid extrapolated `(x_mu, y_mu)` before feeding Muon0/1 into `t0_down`.
 */
ViewTimingResult evaluateViewTiming(bool isMC,
                                    bool isNonColl,
                                    bool isCaloNu,
                                    uint8_t eraId,
                                    uint8_t sampleKind,
                                    uint32_t run,
                                    uint64_t uid64,
                                    const TrackBlockRow& trk,
                                    const std::array<float, 16>& qRaw,
                                    const std::array<int32_t, 16>& pmtSt,
                                    const std::array<float, 16>& pmtBcid,
                                    const std::array<float, 16>& pmtTrig,
                                    const std::array<float, 16>& pmtLoc,
                                    const std::array<float, 16>& pmtWidth,
                                    const TimingCalibrator& calib,
                                    const BsTofConfig& bsCfg) {
    ViewTimingResult out{};
    if (trk.valid == 0u) return out;
    if (!isMC && !calib.isRunCalibrated(static_cast<int>(run))) return out;

    const std::array<double, 8> tx = {{
        trk.x_vn, trk.x_v1, trk.x_v2, trk.x_trig, trk.x_ps1, trk.x_ps2, trk.x_mu1, trk.x_mu2
    }};
    const std::array<double, 8> ty = {{
        trk.y_vn, trk.y_v1, trk.y_v2, trk.y_trig, trk.y_ps1, trk.y_ps2, trk.y_mu1, trk.y_mu2
    }};
    std::array<bool, 8> vp{};
    for (int p = 0; p < 8; ++p) {
        vp[p] = std::isfinite(tx[p]) && std::isfinite(ty[p]) &&
                std::abs(tx[p]) < 1000.0 && std::abs(ty[p]) < 1000.0;
    }

    const bool hasVeto11 = (pmtSt[3] >= 0);
    const bool hasPs2 = (pmtSt[12] >= 0);
    const bool hasPs3 = (pmtSt[13] >= 0);
    const bool hasMuon0 = (pmtSt[14] >= 0) && vp[6];
    const bool hasMuon1 = (pmtSt[15] >= 0) && vp[7];

    std::array<TimingCalib::RawChannelInput, kNumChannels> raw{};
    auto fillSlot = [&](int chIdx, bool present, int planeIdx, int pmtIdx) {
        auto& sl = raw[chIdx];
        const int s = pmtSt[pmtIdx];
        sl = TimingCalib::RawChannelInput{};
        sl.present = present;
        sl.rawStatus = present ? s : -1;
        sl.isDigitizer2 = present && TimingCalibrator::isDigitizer2Status(s);
        sl.goodStatus = present && TimingCalibrator::isGoodTimingWaveformStatus(s);
        sl.bcidTime = pmtBcid[pmtIdx];
        sl.triggerTime = pmtTrig[pmtIdx];
        sl.localTime = pmtLoc[pmtIdx];
        sl.rawCharge = qRaw[pmtIdx];
        sl.width = pmtWidth[pmtIdx];
        sl.xMm = vp[planeIdx] ? tx[planeIdx] : 999999.0;
        sl.yMm = vp[planeIdx] ? ty[planeIdx] : 999999.0;
        sl.validPos = vp[planeIdx];
    };

    fillSlot(0, true, 0, 0);
    fillSlot(1, true, 0, 1);
    fillSlot(2, true, 1, 2);
    fillSlot(3, hasVeto11, 1, 3);
    fillSlot(4, true, 2, 4);
    fillSlot(5, true, 2, 5);
    fillSlot(8, true, 4, 10);
    fillSlot(9, true, 5, 11);
    fillSlot(10, hasPs2, 4, 12);
    fillSlot(11, hasPs3, 5, 13);
    fillSlot(12, hasMuon0, 6, 14);
    fillSlot(13, hasMuon1, 7, 15);

    const int calibRun = isMC ? resolveCanonicalMcCalibRun(run, eraId, isCaloNu, sampleKind)
                              : static_cast<int>(run);

    if (!isMC) {
        const std::string per = TimingCalibrator::periodForDataRun(calibRun);
        const auto* p01 = calib.getDataTimingPairCalib(per, 0);
        const auto* p23 = calib.getDataTimingPairCalib(per, 1);
        raw[6] = TimingCalibrator::combineTimingPairWithStatus(
            pmtSt[6], pmtBcid[6], pmtTrig[6], pmtLoc[6], qRaw[6], pmtWidth[6],
            pmtSt[7], pmtBcid[7], pmtTrig[7], pmtLoc[7], qRaw[7], pmtWidth[7],
            vp[3] ? tx[3] : 999999.0, vp[3] ? ty[3] : 999999.0, vp[3], p01);
        raw[7] = TimingCalibrator::combineTimingPairWithStatus(
            pmtSt[8], pmtBcid[8], pmtTrig[8], pmtLoc[8], qRaw[8], pmtWidth[8],
            pmtSt[9], pmtBcid[9], pmtTrig[9], pmtLoc[9], qRaw[9], pmtWidth[9],
            vp[3] ? tx[3] : 999999.0, vp[3] ? ty[3] : 999999.0, vp[3], p23);
    } else {
        const auto* p01 = calib.getMcTimingPairCalib(calibRun, 0);
        const auto* p23 = calib.getMcTimingPairCalib(calibRun, 1);
        raw[6] = TimingCalibrator::combineTimingPairMCWithStatus(
            pmtSt[6], pmtLoc[6], qRaw[6], pmtWidth[6],
            pmtSt[7], pmtLoc[7], qRaw[7], pmtWidth[7],
            vp[3] ? tx[3] : 999999.0, vp[3] ? ty[3] : 999999.0, vp[3], p01);
        raw[7] = TimingCalibrator::combineTimingPairMCWithStatus(
            pmtSt[8], pmtLoc[8], qRaw[8], pmtWidth[8],
            pmtSt[9], pmtLoc[9], qRaw[9], pmtWidth[9],
            vp[3] ? tx[3] : 999999.0, vp[3] ? ty[3] : 999999.0, vp[3], p23);
    }

    const int64_t seedId = static_cast<int64_t>(uid64 & 0x7FFFFFFFFFFFFFFFULL);
    const auto evt = isMC
        ? calib.calibrateMCEvent(calibRun, seedId, raw, true, true,
                                 TimingCalib::McTargetEraPolicy::MatchedGeometryOnly, true)
        : calib.calibrateDataEvent(calibRun, raw, calib.hasTofMaps(), true);

    const std::string covPeriod = !evt.resolvedTargetPeriod.empty()
        ? evt.resolvedTargetPeriod
        : (isMC ? TimingCalibrator::targetDataPeriodForMC(calibRun, seedId)
                : TimingCalibrator::periodForDataRun(calibRun));
    const auto covModel = calib.periodCovarianceModel(covPeriod);
    const auto covCache = TimingCalibrator::buildEventCovarianceCache(evt, covModel);
    const double leadYTrig = vp[3] ? ty[3] : kNaN;

    const auto down = TimingCalibrator::fitDownstreamReferenceModeCached(
        evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownWithPS23, 0u);
    const auto guardCfg = isNonColl
        ? TimingCalib::DownstreamRefGuardConfig::nonCollidingPhaseFree()
        : TimingCalib::DownstreamRefGuardConfig{};
    const bool guardOk = TimingCalibrator::passesDownstreamRefGuard(down, &evt, guardCfg);
    const bool unwrapAnom = isNonColl ? down.postTrimUnwrapAnomalyPhaseFree : down.postTrimUnwrapAnomaly;

    const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
    const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);

    out.hasCalibratedTime = true;
    out.downValid = down.valid;
    out.vn0CalValid = evt.channels[iVN0].valid;
    out.vn1CalValid = evt.channels[iVN1].valid;
    out.t0_down = down.valid ? static_cast<float>(down.t0Ns) : kNaNF;
    out.sig_t0_down = down.valid ? static_cast<float>(down.sigmaT0Ns) : kNaNF;
    out.chi2_ndof_down = (down.valid && down.ndof > 0)
                             ? static_cast<float>(down.chi2 / static_cast<double>(down.ndof))
                             : kNaNF;
    out.n_down_used = static_cast<int8_t>(std::clamp(down.nUsed, 0, 127));
    out.n_down_st = static_cast<int8_t>(std::clamp(down.nStationsUsed, 0, 127));
    out.down_guard_ok = guardOk ? 1u : 0u;
    out.unwrap_anom = unwrapAnom ? 1u : 0u;

    const double dt0 = (down.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - down.t0Ns) : kNaN;
    const double dt1 = (down.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - down.t0Ns) : kNaN;
    const double sig0 = (down.valid && evt.channels[iVN0].valid)
                            ? TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN0) : kNaN;
    const double sig1 = (down.valid && evt.channels[iVN1].valid)
                            ? TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, down, iVN1) : kNaN;
    out.dt0 = static_cast<float>(dt0);
    out.dt1 = static_cast<float>(dt1);
    out.sig_dt0 = static_cast<float>(sig0);
    out.sig_dt1 = static_cast<float>(sig1);

    // Split-station ABCD (u0, u1)
    const auto downA = TimingCalibrator::fitDownstreamReferenceModeCached(
        evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownA, 0u);
    const auto downB = TimingCalibrator::fitDownstreamReferenceModeCached(
        evt, covCache, DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownBNoPS23, 0u);
    if (downA.valid && evt.channels[iVN0].valid) out.u0 = static_cast<float>(evt.channels[iVN0].tCalNs - downA.t0Ns);
    if (downB.valid && evt.channels[iVN1].valid) out.u1 = static_cast<float>(evt.channels[iVN1].tCalNs - downB.t0Ns);

    // k=1..6 RF harmonic comb distance over NoRedQ active VetoNu layers (q_raw >= 12 pC)
    const bool act0 = std::isfinite(qRaw[0]) && (qRaw[0] >= 12.0f) && std::isfinite(dt0);
    const bool act1 = std::isfinite(qRaw[1]) && (qRaw[1] >= 12.0f) && std::isfinite(dt1);
    const double rf0 = computeRfCombDistK6(dt0);
    const double rf1 = computeRfCombDistK6(dt1);
    if (act0 && act1)      out.rf_comb_dist_k6 = static_cast<float>(std::min(rf0, rf1));
    else if (act0)         out.rf_comb_dist_k6 = static_cast<float>(rf0);
    else if (act1)         out.rf_comb_dist_k6 = static_cast<float>(rf1);
    else if (std::isfinite(rf0) || std::isfinite(rf1)) {
        out.rf_comb_dist_k6 = static_cast<float>(std::fmin(rf0, rf1));
    }

    // Stage 223 F_dual_D2fixed_E2 Backscatter-TOF shift via exact VetoNuTofSurface::evalOmega:
    // Strictly applied ONLY to Data (0) and prompt-muon MC (6=FLUKA, 8=MuonGun, 9=MFIS)!
    // GENIE (1..5) and NH (7,10) keep dt0Bs=dt0, dt1Bs=dt1 (zero Trap S224-1 track-position bias!).
    double dt0Bs = dt0;
    double dt1Bs = dt1;
    const bool applyPromptBsShift = (sampleKind == 0u || sampleKind == 6u || sampleKind == 8u || sampleKind == 9u);
    if (applyPromptBsShift && vp[0]) {
        if (const auto* surfs = bsCfg.surfacesForPeriod(covPeriod)) {
            const double xD2 = (1.0 - bsCfg.alphaX) * tx[0] + bsCfg.alphaX * bsCfg.rWx;
            const double yD2 = (1.0 - bsCfg.alphaY) * ty[0] + bsCfg.alphaY * bsCfg.rWy;
            if (std::isfinite(dt0) && (*surfs)[0].valid) {
                dt0Bs = dt0 + ((*surfs)[0].evalLegacyClamp150(tx[0], ty[0]) - (*surfs)[0].evalOmega(xD2, yD2));
            }
            if (std::isfinite(dt1) && (*surfs)[1].valid) {
                dt1Bs = dt1 + ((*surfs)[1].evalLegacyClamp150(tx[0], ty[0]) - (*surfs)[1].evalOmega(xD2, yD2));
            }
        }
    }
    out.dt0_bs = static_cast<float>(dt0Bs);
    out.dt1_bs = static_cast<float>(dt1Bs);

    // Full 2x2 GLS (C_meas_2x2 + Sigma_spat_2x2(period)) for dt_comb_bs & dchi2_back_2x2
    const auto sp = bsCfg.paramsForPeriod(covPeriod);
    if (act0 && act1 && std::isfinite(sig0) && sig0 > 0.0 && std::isfinite(sig1) && sig1 > 0.0 && down.valid) {
        double aCaa = 0.0, c0Da = 0.0, c1Da = 0.0;
        for (int i = 0; i < kNumChannels; ++i) {
            if ((down.usedMask & (1u << i)) == 0u) continue;
            const double ai = down.glsWeights[static_cast<size_t>(i)];
            c0Da += covCache.at(iVN0, i) * ai;
            c1Da += covCache.at(iVN1, i) * ai;
            for (int j = 0; j < kNumChannels; ++j) {
                if ((down.usedMask & (1u << j)) == 0u) continue;
                aCaa += ai * down.glsWeights[static_cast<size_t>(j)] * covCache.at(i, j);
            }
        }
        const double covMeas01 = covCache.at(iVN0, iVN1) + aCaa - c0Da - c1Da;
        const double S00 = sig0 * sig0 + sp.s00;
        const double S11 = sig1 * sig1 + sp.s11;
        const double S01 = covMeas01 + sp.s01;
        const double det = S00 * S11 - S01 * S01;
        if (std::isfinite(S00) && S00 > 1e-14 && std::isfinite(S11) && S11 > 1e-14 &&
            std::isfinite(det) && det > 1e-14) {
            const double inv00 = S11 / det;
            const double inv11 = S00 / det;
            const double inv01 = -S01 / det;
            const double w0 = inv00 + inv01;
            const double w1 = inv11 + inv01;
            const double W = w0 + w1;
            if (W > 1e-14 && std::isfinite(W)) {
                const double tHat = (w0 * dt0Bs + w1 * dt1Bs) / W;
                const double tPos = std::max(0.0, tHat);
                out.dt_comb_bs = static_cast<float>(tHat);
                out.dchi2_back_2x2 = static_cast<float>(tPos * tPos * W);
            }
        }
    } else if (act0 && std::isfinite(sig0) && sig0 > 0.0) {
        const double S00 = sig0 * sig0 + sp.s00;
        if (std::isfinite(S00) && S00 > 1e-14) {
            const double tPos = std::max(0.0, dt0Bs);
            out.dt_comb_bs = static_cast<float>(dt0Bs);
            out.dchi2_back_2x2 = static_cast<float>((tPos * tPos) / S00);
        }
    } else if (act1 && std::isfinite(sig1) && sig1 > 0.0) {
        const double S11 = sig1 * sig1 + sp.s11;
        if (std::isfinite(S11) && S11 > 1e-14) {
            const double tPos = std::max(0.0, dt1Bs);
            out.dt_comb_bs = static_cast<float>(dt1Bs);
            out.dchi2_back_2x2 = static_cast<float>((tPos * tPos) / S11);
        }
    }

    return out;
}

// ── Per-Sample In-Memory SoA Bucket (Demultiplexed strictly by sample_kind) ──
struct SampleSoaBucket {
    std::string name;
    std::vector<std::unique_ptr<SoaColBase>> cols;
    std::set<std::string> sourceFiles;

    // Block 1-2
    SoaScalarCol<uint64_t>* c_uid64{nullptr};
    SoaScalarCol<uint32_t>* c_run{nullptr};
    SoaScalarCol<uint64_t>* c_event_id{nullptr};
    SoaScalarCol<int64_t>*  c_event_time{nullptr};
    SoaScalarCol<int32_t>*  c_bcid{nullptr};
    SoaScalarCol<int32_t>*  c_dist_coll{nullptr};
    SoaScalarCol<int32_t>*  c_dist_unp_b1{nullptr};
    SoaScalarCol<int32_t>*  c_dist_unp_b2{nullptr};
    SoaScalarCol<int32_t>*  c_dist_inb_b1{nullptr};
    SoaScalarCol<uint32_t>* c_tap{nullptr};
    SoaScalarCol<uint32_t>* c_tbp{nullptr};
    SoaScalarCol<uint32_t>* c_input_bits{nullptr};
    SoaScalarCol<uint32_t>* c_input_bits_next{nullptr};
    SoaScalarCol<float>*    c_crossing_angle{nullptr};
    SoaScalarCol<uint8_t>*  c_is_mc{nullptr};
    SoaScalarCol<uint8_t>*  c_sample_kind{nullptr};
    SoaScalarCol<uint16_t>* c_dataset_id{nullptr};
    SoaScalarCol<uint8_t>*  c_period_id{nullptr};
    SoaScalarCol<uint8_t>*  c_era_id{nullptr};
    SoaScalarCol<uint8_t>*  c_stream_tag{nullptr};
    SoaScalarCol<double>*   c_sample_weight{nullptr};
    SoaScalarCol<uint32_t>* c_flags_s231{nullptr};

    // Block 3
    TrackBlockCols c_t4, c_t3, c_orig;
    SoaScalarCol<float>*  c_t4_sub_pz0{nullptr};
    SoaScalarCol<float>*  c_t4_sub_rmax{nullptr};
    SoaScalarCol<int8_t>* c_t4_sub_q{nullptr};

    // Block 4
    SoaScalarCol<int32_t>* c_n_clusters0{nullptr};
    SoaScalarCol<int32_t>* c_n_clusters1{nullptr};
    SoaScalarCol<int32_t>* c_n_clusters2{nullptr};
    SoaScalarCol<int32_t>* c_n_clusters3{nullptr};
    SoaScalarCol<int32_t>* c_n_spacepoints{nullptr};
    SoaScalarCol<int16_t>* c_n_sp_st0_cone15{nullptr};
    SoaScalarCol<int16_t>* c_n_sp_st0_ann15_50{nullptr};
    SoaScalarCol<float>*   c_min_dr_unassoc_sp_st0{nullptr};
    SoaScalarCol<float>*   c_calo_e_em_gev{nullptr};
    SoaScalarCol<float>*   c_calo_hi_e_em_gev{nullptr};
    SoaScalarCol<float>*   c_calo_lo_e_em_gev{nullptr};
    SoaScalarCol<float>*   c_calo_q_sum{nullptr};

    // Block 5
    SoaArrayCol<float, 16>*   c_pmt_q_raw{nullptr};
    SoaArrayCol<float, 16>*   c_pmt_q_fit{nullptr};
    SoaArrayCol<int32_t, 16>* c_pmt_status{nullptr};
    SoaArrayCol<float, 16>*   c_pmt_bcid{nullptr};
    SoaArrayCol<float, 16>*   c_pmt_trig{nullptr};
    SoaArrayCol<float, 16>*   c_pmt_loc{nullptr};
    SoaArrayCol<float, 16>*   c_pmt_width{nullptr};
    SoaArrayCol<float, 2>*    c_gm_q_raw{nullptr};
    SoaArrayCol<float, 2>*    c_gm_loc{nullptr};
    SoaArrayCol<float, 2>*    c_gm_bcid{nullptr};
    SoaArrayCol<float, 2>*    c_gm_trig{nullptr};
    SoaArrayCol<int32_t, 2>*  c_gm_status{nullptr};
    SoaScalarCol<float>*      c_ps0_q_eff{nullptr};
    SoaScalarCol<float>*      c_ps1_q_eff{nullptr};
    ViewTimingCols c_tim4, c_tim3;

    // Block 6
    SoaScalarCol<int32_t>* c_truth_pdg{nullptr};
    SoaScalarCol<int32_t>* c_truth_nu_pdg{nullptr};
    SoaScalarCol<float>*   c_truth_E_nu_gev{nullptr};
    SoaScalarCol<float>*   c_truth_p_lep_gev{nullptr};
    SoaScalarCol<float>*   c_truth_px_lep{nullptr};
    SoaScalarCol<float>*   c_truth_py_lep{nullptr};
    SoaScalarCol<float>*   c_truth_pz_lep{nullptr};
    SoaScalarCol<float>*   c_truth_y_inel{nullptr};
    SoaScalarCol<float>*   c_truth_vx_mm{nullptr};
    SoaScalarCol<float>*   c_truth_vy_mm{nullptr};
    SoaScalarCol<float>*   c_truth_vz_mm{nullptr};
    SoaScalarCol<float>*   c_truth_vr_mm{nullptr};
    SoaScalarCol<uint8_t>* c_genie_class_2comp{nullptr};
    SoaScalarCol<int8_t>*  c_truth_bin30{nullptr};
    SoaScalarCol<int8_t>*  c_truth_bin35{nullptr};
    SoaScalarCol<int32_t>* c_t4_t_pdg{nullptr};
    SoaScalarCol<float>*   c_t4_thr{nullptr};
    SoaScalarCol<double>*  c_gen_weight{nullptr};
    SoaScalarCol<int16_t>* c_mfis_stratum_id{nullptr};
    SoaScalarCol<double>*  c_mfis_log_q_slope{nullptr};

    uint64_t nRows{0ULL};
    uint64_t uidFirst{0ULL}, uidLast{0ULL}, uidSum{0ULL};

    // Streaming O(1)-RAM state (initialized from Pass-0 exact row count)
    uint64_t expectedRows{0ULL};
    uint64_t flushedRows{0ULL};
    uint64_t bufferedRows{0ULL};
    double streamWriteSec{0.0};
    std::vector<uint64_t> colOffsets;
    std::vector<uint64_t> colTotalBytes;
    std::unique_ptr<StreamedSoaWriter> streamWriter;

    void init(const std::string& sampleName) {
        name = sampleName;
        cols.reserve(260);
        auto addS = [&](auto** ptr, const std::string& n, const std::string& dt) {
            using ColT = std::remove_pointer_t<std::remove_reference_t<decltype(*ptr)>>;
            auto up = std::make_unique<ColT>(n, dt);
            *ptr = up.get();
            cols.push_back(std::move(up));
        };

        addS(&c_uid64, "uid64", "<u8");
        addS(&c_run, "run", "<u4");
        addS(&c_event_id, "event_id", "<u8");
        addS(&c_event_time, "event_time", "<i8");
        addS(&c_bcid, "bcid", "<i4");
        addS(&c_dist_coll, "dist_coll", "<i4");
        addS(&c_dist_unp_b1, "dist_unp_b1", "<i4");
        addS(&c_dist_unp_b2, "dist_unp_b2", "<i4");
        addS(&c_dist_inb_b1, "dist_inb_b1", "<i4");
        addS(&c_tap, "tap", "<u4");
        addS(&c_tbp, "tbp", "<u4");
        addS(&c_input_bits, "input_bits", "<u4");
        addS(&c_input_bits_next, "input_bits_next", "<u4");
        addS(&c_crossing_angle, "crossing_angle", "<f4");
        addS(&c_is_mc, "is_mc", "|u1");
        addS(&c_sample_kind, "sample_kind", "|u1");
        addS(&c_dataset_id, "dataset_id", "<u2");
        addS(&c_period_id, "period_id", "|u1");
        addS(&c_era_id, "era_id", "|u1");
        addS(&c_stream_tag, "stream_tag", "|u1");
        addS(&c_sample_weight, "sample_weight", "<f8");
        addS(&c_flags_s231, "flags_s231", "<u4");

        c_t4.init(cols, "t4_", true);
        addS(&c_t4_sub_pz0, "t4_sub_pz0", "<f4");
        addS(&c_t4_sub_rmax, "t4_sub_rmax", "<f4");
        addS(&c_t4_sub_q, "t4_sub_q", "|i1");
        c_t3.init(cols, "t3_", false);
        c_orig.init(cols, "orig_", false);

        addS(&c_n_clusters0, "n_clusters0", "<i4");
        addS(&c_n_clusters1, "n_clusters1", "<i4");
        addS(&c_n_clusters2, "n_clusters2", "<i4");
        addS(&c_n_clusters3, "n_clusters3", "<i4");
        addS(&c_n_spacepoints, "n_spacepoints", "<i4");
        addS(&c_n_sp_st0_cone15, "n_sp_st0_cone15", "<i2");
        addS(&c_n_sp_st0_ann15_50, "n_sp_st0_ann15_50", "<i2");
        addS(&c_min_dr_unassoc_sp_st0, "min_dr_unassoc_sp_st0", "<f4");
        addS(&c_calo_e_em_gev, "calo_e_em_gev", "<f4");
        addS(&c_calo_hi_e_em_gev, "calo_hi_e_em_gev", "<f4");
        addS(&c_calo_lo_e_em_gev, "calo_lo_e_em_gev", "<f4");
        addS(&c_calo_q_sum, "calo_q_sum", "<f4");

        addS(&c_pmt_q_raw, "pmt_q_raw", "<f4");
        addS(&c_pmt_q_fit, "pmt_q_fit", "<f4");
        addS(&c_pmt_status, "pmt_status", "<i4");
        addS(&c_pmt_bcid, "pmt_bcid", "<f4");
        addS(&c_pmt_trig, "pmt_trig", "<f4");
        addS(&c_pmt_loc, "pmt_loc", "<f4");
        addS(&c_pmt_width, "pmt_width", "<f4");
        addS(&c_gm_q_raw, "gm_q_raw", "<f4");
        addS(&c_gm_loc, "gm_loc", "<f4");
        addS(&c_gm_bcid, "gm_bcid", "<f4");
        addS(&c_gm_trig, "gm_trig", "<f4");
        addS(&c_gm_status, "gm_status", "<i4");
        addS(&c_ps0_q_eff, "ps0_q_eff", "<f4");
        addS(&c_ps1_q_eff, "ps1_q_eff", "<f4");
        c_tim4.init(cols, "_4st");
        c_tim3.init(cols, "_3st");

        addS(&c_truth_pdg, "truth_pdg", "<i4");
        addS(&c_truth_nu_pdg, "truth_nu_pdg", "<i4");
        addS(&c_truth_E_nu_gev, "truth_E_nu_gev", "<f4");
        addS(&c_truth_p_lep_gev, "truth_p_lep_gev", "<f4");
        addS(&c_truth_px_lep, "truth_px_lep", "<f4");
        addS(&c_truth_py_lep, "truth_py_lep", "<f4");
        addS(&c_truth_pz_lep, "truth_pz_lep", "<f4");
        addS(&c_truth_y_inel, "truth_y_inel", "<f4");
        addS(&c_truth_vx_mm, "truth_vx_mm", "<f4");
        addS(&c_truth_vy_mm, "truth_vy_mm", "<f4");
        addS(&c_truth_vz_mm, "truth_vz_mm", "<f4");
        addS(&c_truth_vr_mm, "truth_vr_mm", "<f4");
        addS(&c_genie_class_2comp, "genie_class_2comp", "|u1");
        addS(&c_truth_bin30, "truth_bin30", "|i1");
        addS(&c_truth_bin35, "truth_bin35", "|i1");
        addS(&c_t4_t_pdg, "t4_t_pdg", "<i4");
        addS(&c_t4_thr, "t4_thr", "<f4");
        addS(&c_gen_weight, "gen_weight", "<f8");
        addS(&c_mfis_stratum_id, "mfis_stratum_id", "<i2");
        addS(&c_mfis_log_q_slope, "mfis_log_q_slope", "<f8");
    }

    void beginStream(const std::filesystem::path& outDir, uint64_t totalExpectedRows) {
        expectedRows = totalExpectedRows;
        flushedRows = 0ULL;
        bufferedRows = 0ULL;
        streamWriteSec = 0.0;
        if (expectedRows == 0ULL) return;

        colOffsets.resize(cols.size(), 0ULL);
        colTotalBytes.resize(cols.size(), 0ULL);
        uint64_t pos = 0ULL;
        const uint64_t u64Max = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < cols.size(); ++i) {
            if (pos > u64Max - (kAlignBytes - 1ULL)) {
                throw std::runtime_error("SoA binary alignment offset overflow on " + cols[i]->name);
            }
            pos = alignUp64(pos);
            colOffsets[i] = pos;
            const uint64_t stride = cols[i]->rowStrideBytes();
            if (stride > 0ULL && expectedRows > u64Max / stride) {
                throw std::runtime_error("Column byte-size overflow on " + cols[i]->name);
            }
            const uint64_t nb = expectedRows * stride;
            if (nb > u64Max - pos) {
                throw std::runtime_error("SoA binary total size overflow on " + cols[i]->name);
            }
            colTotalBytes[i] = nb;
            pos += nb;
        }
        if (pos > u64Max - (kAlignBytes - 1ULL)) {
            throw std::runtime_error("SoA binary final alignment overflow on sample=" + name);
        }
        const uint64_t totalBinBytes = alignUp64(pos);

        const std::string binName = "s231_soa_" + name + ".bin";
        const auto binPath = outDir / binName;
        const auto tmpBinPath = outDir / (".tmp_" + std::to_string(static_cast<long>(::getpid())) + "_" + binName);
        streamWriter = std::make_unique<StreamedSoaWriter>(tmpBinPath, binPath, totalBinBytes);

        const size_t cap = static_cast<size_t>(std::min<uint64_t>(expectedRows, kStreamChunkRows));
        for (auto& c : cols) {
            c->reserveRows(cap);
        }
    }

    void flushChunk() {
        if (bufferedRows == 0ULL) return;
        if (!streamWriter) {
            throw std::runtime_error("flushChunk called without active streamWriter on sample=" + name);
        }
        if (flushedRows + bufferedRows > expectedRows) {
            throw std::runtime_error("Row count exceeded Pass-0 expectation on sample=" + name);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < cols.size(); ++i) {
            const auto& c = cols[i];
            if (c->nRows() != bufferedRows) {
                throw std::runtime_error("Internal chunk row count mismatch on column " + c->name);
            }
            const uint64_t byteOff = colOffsets[i] + flushedRows * c->rowStrideBytes();
            streamWriter->writeAt(byteOff, c->data(), c->nBytes());
            c->clear();
        }
        flushedRows += bufferedRows;
        bufferedRows = 0ULL;
        streamWriteSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    json finalizeBinAndMeta() {
        flushChunk();
        if (flushedRows != nRows || nRows != expectedRows || !streamWriter) {
            throw std::runtime_error("Final row count mismatch on sample=" + name +
                                     " (nRows=" + std::to_string(nRows) +
                                     ", flushed=" + std::to_string(flushedRows) +
                                     ", expected=" + std::to_string(expectedRows) + ")");
        }
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t binBytes = streamWriter->commit();
        streamWriteSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        json columnsMeta = json::array();
        columnsMeta.get_ref<json::array_t&>().reserve(cols.size());
        for (size_t i = 0; i < cols.size(); ++i) {
            const auto& c = cols[i];
            json shape = (c->innerDim > 1)
                             ? json::array({nRows, static_cast<uint64_t>(c->innerDim)})
                             : json::array({nRows});
            columnsMeta.push_back({
                {"name", c->name},
                {"dtype", c->dtype},
                {"offset", colOffsets[i]},
                {"nbytes", colTotalBytes[i]},
                {"shape", shape}
            });
        }

        const std::string binName = "s231_soa_" + name + ".bin";
        std::vector<std::string> srcVec(sourceFiles.begin(), sourceFiles.end());
        std::cout << "[s231_fast_soa_builder] sample=" << name
                  << " n_rows=" << nRows
                  << " cols=" << columnsMeta.size()
                  << " bin_mb=" << (static_cast<double>(binBytes) / (1024.0 * 1024.0))
                  << " uid64_sum=" << uidSum
                  << " write_wall=" << streamWriteSec << "s\n";

        return {
            {"input_files", srcVec},
            {"bin_file", binName},
            {"n_rows", nRows},
            {"bin_bytes", binBytes},
            {"uid64_first", uidFirst},
            {"uid64_last", uidLast},
            {"uid64_sum", uidSum},
            {"uid64_first_str", std::to_string(uidFirst)},
            {"uid64_last_str", std::to_string(uidLast)},
            {"uid64_sum_str", std::to_string(uidSum)},
            {"write_seconds", streamWriteSec},
            {"columns", columnsMeta}
        };
    }
};

// ── Complete Companion Tree Accumulators (ALL 13 truth + ALL 21 BCID branches!) ──
struct TruthDenomAccum {
    uint32_t run{0u};
    uint16_t dataset_id{0u};
    uint8_t sample_kind{0u};
    uint8_t era_id{0u};
    uint64_t n_events_input{0ULL};
    uint64_t n_events_passed_gate{0ULL};
    uint64_t n_fid_cc_numu{0ULL};
    uint64_t n_nf_radw{0ULL};
    uint64_t n_nf_pbmag{0ULL};
    uint64_t n_nu_ot{0ULL};
    std::array<double, 30> bin30{};
    std::array<double, 35> bin35{};
    std::array<double, 1440> flux4d_flat{};

    void merge(const TruthDenomAccum& o) noexcept {
        n_events_input += o.n_events_input;
        n_events_passed_gate += o.n_events_passed_gate;
        n_fid_cc_numu += o.n_fid_cc_numu;
        n_nf_radw += o.n_nf_radw;
        n_nf_pbmag += o.n_nf_pbmag;
        n_nu_ot += o.n_nu_ot;
        for (size_t i = 0; i < 30; ++i) bin30[i] += o.bin30[i];
        for (size_t i = 0; i < 35; ++i) bin35[i] += o.bin35[i];
        for (size_t i = 0; i < 1440; ++i) flux4d_flat[i] += o.flux4d_flat[i];
    }

    json toJson() const {
        return {
            {"run", run},
            {"dataset_id", dataset_id},
            {"sample_kind", sample_kind},
            {"era_id", era_id},
            {"n_events_input", n_events_input},
            {"n_events_passed_gate", n_events_passed_gate},
            {"n_fid_cc_numu", n_fid_cc_numu},
            {"n_nf_radw", n_nf_radw},
            {"n_nf_pbmag", n_nf_pbmag},
            {"n_nu_ot", n_nu_ot},
            {"bin30", bin30},
            {"bin35", bin35},
            {"flux4d_flat", flux4d_flat}
        };
    }
};

struct BcidLedgerAccum {
    uint32_t run{0u};
    uint8_t period_id{0u};
    uint8_t era_id{0u};
    uint64_t n_total{0}, n_bad_3564{0}, n_coll{0}, n_empty{0}, n_unp_b1{0}, n_unp_b2{0}, n_inb_b1{0};
    uint64_t n_tap16_coll{0}, n_tap16_empty{0}, n_tap16_unp_b1{0}, n_tap16_unp_b2{0}, n_tap16_inb_b1{0}, n_tap16_bad3564{0};
    uint64_t n_tap_and16_coll{0}, n_tap_and16_empty{0}, n_tap_and16_unp_b1{0}, n_tap_and16_unp_b2{0}, n_tap_and16_inb_b1{0}, n_tap_and16_bad3564{0};

    void merge(const BcidLedgerAccum& o) noexcept {
        n_total += o.n_total; n_bad_3564 += o.n_bad_3564;
        n_coll += o.n_coll; n_empty += o.n_empty;
        n_unp_b1 += o.n_unp_b1; n_unp_b2 += o.n_unp_b2; n_inb_b1 += o.n_inb_b1;
        n_tap16_coll += o.n_tap16_coll; n_tap16_empty += o.n_tap16_empty;
        n_tap16_unp_b1 += o.n_tap16_unp_b1; n_tap16_unp_b2 += o.n_tap16_unp_b2;
        n_tap16_inb_b1 += o.n_tap16_inb_b1; n_tap16_bad3564 += o.n_tap16_bad3564;
        n_tap_and16_coll += o.n_tap_and16_coll; n_tap_and16_empty += o.n_tap_and16_empty;
        n_tap_and16_unp_b1 += o.n_tap_and16_unp_b1; n_tap_and16_unp_b2 += o.n_tap_and16_unp_b2;
        n_tap_and16_inb_b1 += o.n_tap_and16_inb_b1; n_tap_and16_bad3564 += o.n_tap_and16_bad3564;
    }

    json toJson() const {
        return {
            {"run", run},
            {"period_id", period_id},
            {"era_id", era_id},
            {"n_total", n_total},
            {"n_bad_3564", n_bad_3564},
            {"n_coll", n_coll},
            {"n_empty", n_empty},
            {"n_unp_b1", n_unp_b1},
            {"n_unp_b2", n_unp_b2},
            {"n_inb_b1", n_inb_b1},
            {"n_tap16_coll", n_tap16_coll},
            {"n_tap16_empty", n_tap16_empty},
            {"n_tap16_unp_b1", n_tap16_unp_b1},
            {"n_tap16_unp_b2", n_tap16_unp_b2},
            {"n_tap16_inb_b1", n_tap16_inb_b1},
            {"n_tap16_bad3564", n_tap16_bad3564},
            {"n_tap_and16_coll", n_tap_and16_coll},
            {"n_tap_and16_empty", n_tap_and16_empty},
            {"n_tap_and16_unp_b1", n_tap_and16_unp_b1},
            {"n_tap_and16_unp_b2", n_tap_and16_unp_b2},
            {"n_tap_and16_inb_b1", n_tap_and16_inb_b1},
            {"n_tap_and16_bad3564", n_tap_and16_bad3564}
        };
    }
};

void readCompanionTrees(TFile* f,
                        std::map<std::tuple<uint8_t, uint16_t, uint32_t>, TruthDenomAccum>& truthMap,
                        std::map<uint32_t, BcidLedgerAccum>& bcidMap) {
    if (auto* tTr = f->Get<TTree>("s231_truth_denoms")) {
        TreeAddrGuard tg{tTr};
        AnyScalarReader brRun, brDs, brSk, brEra, brNIn, brNPass, brNFid, brNRad, brNPb, brNOt;
        FixedArrayReader<double, 30> brB30;
        FixedArrayReader<double, 35> brB35;
        FixedArrayReader<double, 1440> brF4d;
        brRun.bind(tTr, "run"); brDs.bind(tTr, "dataset_id");
        brSk.bind(tTr, "sample_kind"); brEra.bind(tTr, "era_id");
        brNIn.bind(tTr, "n_events_input"); brNPass.bind(tTr, "n_events_passed_gate");
        brNFid.bind(tTr, "n_fid_cc_numu"); brNRad.bind(tTr, "n_nf_radw");
        brNPb.bind(tTr, "n_nf_pbmag"); brNOt.bind(tTr, "n_nu_ot");
        brB30.bind(tTr, "bin30"); brB35.bind(tTr, "bin35"); brF4d.bind(tTr, "flux4d_flat");
        const Long64_t n = tTr->GetEntries();
        for (Long64_t i = 0; i < n; ++i) {
            TruthDenomAccum row{};
            brRun.read(i);   row.run = brRun.get<uint32_t>(0u);
            brDs.read(i);    row.dataset_id = brDs.get<uint16_t>(0u);
            brSk.read(i);    row.sample_kind = brSk.get<uint8_t>(0u);
            brEra.read(i);   row.era_id = brEra.get<uint8_t>(0u);
            brNIn.read(i);   row.n_events_input = brNIn.get<uint64_t>(0ULL);
            brNPass.read(i); row.n_events_passed_gate = brNPass.get<uint64_t>(0ULL);
            brNFid.read(i);  row.n_fid_cc_numu = brNFid.get<uint64_t>(0ULL);
            brNRad.read(i);  row.n_nf_radw = brNRad.get<uint64_t>(0ULL);
            brNPb.read(i);   row.n_nf_pbmag = brNPb.get<uint64_t>(0ULL);
            brNOt.read(i);   row.n_nu_ot = brNOt.get<uint64_t>(0ULL);
            brB30.read(i, row.bin30, 0.0);
            brB35.read(i, row.bin35, 0.0);
            brF4d.read(i, row.flux4d_flat, 0.0);
            const auto key = std::make_tuple(row.sample_kind, row.dataset_id, row.run);
            auto& dst = truthMap[key];
            dst.run = row.run; dst.dataset_id = row.dataset_id;
            dst.sample_kind = row.sample_kind; dst.era_id = row.era_id;
            dst.merge(row);
        }
    }

    if (auto* tBc = f->Get<TTree>("s231_bcid_livetime_ledger")) {
        TreeAddrGuard tg{tBc};
        AnyScalarReader rRun, rPer, rEra, rTot, rBad, rColl, rEmp, rUb1, rUb2, rIb1;
        AnyScalarReader rTColl, rTEmp, rTUb1, rTUb2, rTIb1, rTBad;
        AnyScalarReader rAColl, rAEmp, rAUb1, rAUb2, rAIb1, rABad;
        rRun.bind(tBc, "run"); rPer.bind(tBc, "period_id"); rEra.bind(tBc, "era_id");
        rTot.bind(tBc, "n_total"); rBad.bind(tBc, "n_bad_3564");
        rColl.bind(tBc, "n_coll"); rEmp.bind(tBc, "n_empty");
        rUb1.bind(tBc, "n_unp_b1"); rUb2.bind(tBc, "n_unp_b2"); rIb1.bind(tBc, "n_inb_b1");
        rTColl.bind(tBc, "n_tap16_coll"); rTEmp.bind(tBc, "n_tap16_empty");
        rTUb1.bind(tBc, "n_tap16_unp_b1"); rTUb2.bind(tBc, "n_tap16_unp_b2");
        rTIb1.bind(tBc, "n_tap16_inb_b1"); rTBad.bind(tBc, "n_tap16_bad3564");
        rAColl.bind(tBc, "n_tap_and16_coll"); rAEmp.bind(tBc, "n_tap_and16_empty");
        rAUb1.bind(tBc, "n_tap_and16_unp_b1"); rAUb2.bind(tBc, "n_tap_and16_unp_b2");
        rAIb1.bind(tBc, "n_tap_and16_inb_b1"); rABad.bind(tBc, "n_tap_and16_bad3564");
        const Long64_t n = tBc->GetEntries();
        for (Long64_t i = 0; i < n; ++i) {
            BcidLedgerAccum row{};
            rRun.read(i);   row.run = rRun.get<uint32_t>(0u);
            rPer.read(i);   row.period_id = rPer.get<uint8_t>(0u);
            rEra.read(i);   row.era_id = rEra.get<uint8_t>(0u);
            rTot.read(i);   row.n_total = rTot.get<uint64_t>(0ULL);
            rBad.read(i);   row.n_bad_3564 = rBad.get<uint64_t>(0ULL);
            rColl.read(i);  row.n_coll = rColl.get<uint64_t>(0ULL);
            rEmp.read(i);   row.n_empty = rEmp.get<uint64_t>(0ULL);
            rUb1.read(i);   row.n_unp_b1 = rUb1.get<uint64_t>(0ULL);
            rUb2.read(i);   row.n_unp_b2 = rUb2.get<uint64_t>(0ULL);
            rIb1.read(i);   row.n_inb_b1 = rIb1.get<uint64_t>(0ULL);
            rTColl.read(i); row.n_tap16_coll = rTColl.get<uint64_t>(0ULL);
            rTEmp.read(i);  row.n_tap16_empty = rTEmp.get<uint64_t>(0ULL);
            rTUb1.read(i);  row.n_tap16_unp_b1 = rTUb1.get<uint64_t>(0ULL);
            rTUb2.read(i);  row.n_tap16_unp_b2 = rTUb2.get<uint64_t>(0ULL);
            rTIb1.read(i);  row.n_tap16_inb_b1 = rTIb1.get<uint64_t>(0ULL);
            rTBad.read(i);  row.n_tap16_bad3564 = rTBad.get<uint64_t>(0ULL);
            rAColl.read(i); row.n_tap_and16_coll = rAColl.get<uint64_t>(0ULL);
            rAEmp.read(i);  row.n_tap_and16_empty = rAEmp.get<uint64_t>(0ULL);
            rAUb1.read(i);  row.n_tap_and16_unp_b1 = rAUb1.get<uint64_t>(0ULL);
            rAUb2.read(i);  row.n_tap_and16_unp_b2 = rAUb2.get<uint64_t>(0ULL);
            rAIb1.read(i);  row.n_tap_and16_inb_b1 = rAIb1.get<uint64_t>(0ULL);
            rABad.read(i);  row.n_tap_and16_bad3564 = rABad.get<uint64_t>(0ULL);
            auto& dst = bcidMap[row.run];
            dst.run = row.run; dst.period_id = row.period_id; dst.era_id = row.era_id;
            dst.merge(row);
        }
    }
}

// Element-wise recursive JSON integer/vector merger for locator summaries
void mergeAdditiveJson(json& dst, const json& src) {
    if (src.is_object()) {
        if (!dst.is_object()) dst = json::object();
        for (auto it = src.begin(); it != src.end(); ++it) {
            const std::string& k = it.key();
            if (k == "run" || k == "period" || k == "excluded_8248") {
                if (!dst.contains(k)) dst[k] = it.value();
                continue;
            }
            if (k.rfind("tau_", 0) == 0) continue; // recomputed from summed numerators/denominators!
            if (!dst.contains(k)) {
                dst[k] = it.value();
            } else {
                mergeAdditiveJson(dst[k], it.value());
            }
        }
    } else if (src.is_array() && dst.is_array()) {
        if (src.size() != dst.size()) {
            throw std::runtime_error("mergeAdditiveJson: array size mismatch (" +
                                     std::to_string(dst.size()) + " vs " + std::to_string(src.size()) + ")");
        }
        for (size_t i = 0; i < src.size(); ++i) {
            if (src[i].is_number_unsigned() && dst[i].is_number_unsigned()) {
                dst[i] = dst[i].get<uint64_t>() + src[i].get<uint64_t>();
            } else if (src[i].is_number() && dst[i].is_number()) {
                dst[i] = dst[i].get<double>() + src[i].get<double>();
            }
        }
    } else if (src.is_number_unsigned() && dst.is_number_unsigned()) {
        dst = dst.get<uint64_t>() + src.get<uint64_t>();
    } else if (src.is_number() && dst.is_number()) {
        dst = dst.get<double>() + src.get<double>();
    }
}

void recomputeLivetimeRatios(json& tableObj) {
    if (!tableObj.is_object()) return;
    auto ratio = [](uint64_t num, uint64_t den) -> double {
        return (den > 0ULL) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    };
    for (auto it = tableObj.begin(); it != tableObj.end(); ++it) {
        auto& r = it.value();
        if (!r.is_object()) continue;
        const uint64_t coll = r.value("n_tap16_coll", 0ULL);
        r["tau_empty_tap16"] = ratio(r.value("n_tap16_empty", 0ULL), coll);
        r["tau_unp_b1_tap16"] = ratio(r.value("n_tap16_unp_b1", 0ULL), coll);
        r["tau_unp_b2_tap16"] = ratio(r.value("n_tap16_unp_b2", 0ULL), coll);
        r["tau_inb_b1_tap16"] = ratio(r.value("n_tap16_inb_b1", 0ULL), coll);
    }
}

// ── CLI Arguments ────────────────────────────────────────────────────────────
struct InputSpec {
    std::string path;
    bool strictDataOnly{false};
};

struct CliArgs {
    std::string inputDir{"ntuples/s231_noredq_43st_vault_v1"};
    std::string outDir{"/tmp/xcheng_s231_cache"};
    std::string calibDir{"AnalysisZipFramework/config/timing_calib"};
    std::string bsTofJson{"workbook/stage223_study/backscatter_tof/optimal_bs_tof_params.json"};
    std::vector<std::string> samples{"data", "genie", "fluka", "nh", "muongun", "mfis"};
    std::vector<InputSpec> explicitInputs;
    std::vector<std::string> locatorSummaryJsons;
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

CliArgs parseArgs(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const std::string& f) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + f);
            return argv[++i];
        };
        auto addExp = [&](const std::string& csv, bool dataOnly) {
            for (const auto& p : splitComma(csv)) a.explicitInputs.push_back(InputSpec{p, dataOnly});
        };
        if (arg == "--input-dir") a.inputDir = need(arg);
        else if (arg == "--out-dir") a.outDir = need(arg);
        else if (arg == "--calib-dir") a.calibDir = need(arg);
        else if (arg == "--bs-tof-json") a.bsTofJson = need(arg);
        else if (arg == "--samples") a.samples = splitComma(need(arg));
        else if (arg == "--input" || arg == "-i") addExp(need(arg), false);
        else if (arg == "--data") addExp(need(arg), true);
        else if (arg == "--genie" || arg == "--fluka" || arg == "--nh" ||
                 arg == "--muongun" || arg == "--mfis") addExp(need(arg), false);
        else if (arg == "--locator-summary") {
            auto v = splitComma(need(arg));
            a.locatorSummaryJsons.insert(a.locatorSummaryJsons.end(), v.begin(), v.end());
        } else if (arg == "--max-events") a.maxEvents = std::stoll(need(arg));
        else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: " << argv[0]
                      << " [--input-dir <dir>] [--input <a.root,b.root>] [--out-dir <dir>]"
                      << " [--samples data,genie,fluka,nh,muongun,mfis]"
                      << " [--data/--genie/--fluka/--nh/--muongun/--mfis <files>]"
                      << " [--calib-dir <dir>] [--bs-tof-json <json>]"
                      << " [--locator-summary <loc1.json,...>] [--max-events <N>]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    return a;
}

void writeJsonAtomic(const std::filesystem::path& path, const json& obj) {
    const auto tmp = path.parent_path() /
                     (".tmp_" + std::to_string(static_cast<long>(::getpid())) + "_" + path.filename().string());
    struct TmpCleanup {
        std::filesystem::path p;
        bool active{true};
        ~TmpCleanup() {
            if (active) {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        }
    } cleanup{tmp, true};
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs.is_open()) throw std::runtime_error("Cannot open JSON for write: " + tmp.string());
        ofs << obj.dump(2) << "\n";
        ofs.flush();
        ofs.close();
        if (!ofs) throw std::runtime_error("Write/close failure on JSON: " + tmp.string());
    }
    std::filesystem::rename(tmp, path);
    cleanup.active = false;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto tStart = std::chrono::steady_clock::now();
        const CliArgs args = parseArgs(argc, argv);

        ScannerIo::configureOptimalXrootdIo();
        const std::filesystem::path outDir(args.outDir);
        std::filesystem::create_directories(outDir);

        // Fail-closed TimingCalibration & BS-TOF config loads
        if (args.calibDir.empty() || !std::filesystem::exists(args.calibDir)) {
            throw std::runtime_error("Missing required --calib-dir: " + args.calibDir);
        }
        TimingCalibrator calib;
        calib.loadFromDirectory(args.calibDir);
        if (!calib.hasOffsets() || !calib.hasTofMaps() || !calib.hasMcCalib()) {
            throw std::runtime_error("Incomplete TimingCalibration tables in: " + args.calibDir);
        }
        BsTofConfig bsCfg;
        bsCfg.loadJson(args.bsTofJson);
        bsCfg.loadTofSurfaces((std::filesystem::path(args.calibDir) / "tof_maps_run3.json").string());

        // Validate & deduplicate requested sample buckets (preserving order)
        std::unordered_set<std::string> requestedSamples;
        std::vector<std::string> uniqueSamples;
        for (const auto& s : args.samples) {
            if (s != "data" && s != "genie" && s != "fluka" &&
                s != "nh" && s != "muongun" && s != "mfis") {
                throw std::invalid_argument("Unsupported sample name: " + s);
            }
            if (requestedSamples.insert(s).second) {
                uniqueSamples.push_back(s);
            }
        }

        // Collect & deduplicate input ROOT files (scan *.root in --input-dir when no explicit files given)
        std::vector<InputSpec> rawSpecs = args.explicitInputs;
        if (rawSpecs.empty()) {
            if (!std::filesystem::exists(args.inputDir) || !std::filesystem::is_directory(args.inputDir)) {
                throw std::runtime_error("Missing input vault directory: " + args.inputDir);
            }
            std::vector<std::string> discovered;
            for (const auto& ent : std::filesystem::directory_iterator(args.inputDir)) {
                if (ent.is_regular_file() && ent.path().extension() == ".root") {
                    discovered.push_back(ent.path().string());
                }
            }
            std::sort(discovered.begin(), discovered.end());
            for (const auto& p : discovered) rawSpecs.push_back(InputSpec{p, false});
        }
        if (rawSpecs.empty()) {
            throw std::runtime_error("Zero input ROOT files found to build Stage 231 SoA!");
        }

        std::vector<InputSpec> inputSpecs;
        std::unordered_map<std::string, size_t> seenCanonical;
        for (const auto& sp : rawSpecs) {
            std::string canon = sp.path;
            if (sp.path.rfind("root://", 0) != 0) {
                std::error_code ec;
                const auto wp = std::filesystem::weakly_canonical(sp.path, ec);
                if (!ec) canon = wp.string();
            }
            auto it = seenCanonical.find(canon);
            if (it != seenCanonical.end()) {
                // Preserve strictDataOnly if either specification marked it --data
                if (sp.strictDataOnly) inputSpecs[it->second].strictDataOnly = true;
                continue;
            }
            seenCanonical[canon] = inputSpecs.size();
            inputSpecs.push_back(sp);
        }

        // ── Pass 0: Fast 2-branch row pre-count (0-RAM exact layout pre-allocation) ──
        // Reads ONLY `is_mc` and `sample_kind` (1 byte each) + verifies Gate A1/A2 before
        // allocating any `.tmp` binary files so Pass 1 can stream in O(1) RAM (<1.5 GiB peak RSS).
        std::map<std::string, uint64_t> expectedRowsBySample;
        for (const auto& s : uniqueSamples) expectedRowsBySample[s] = 0ULL;
        uint64_t pass0TotalEvents = 0ULL;
        for (const auto& spec : inputSpecs) {
            if (args.maxEvents > 0 && static_cast<int64_t>(pass0TotalEvents) >= args.maxEvents) {
                break;
            }
            const std::string& rawPath = spec.path;
            const std::string openPath = ScannerIo::normalizeEosToXrootd(rawPath);
            std::unique_ptr<TFile> f(TFile::Open(openPath.c_str(), "READ"));
            if (!f || f->IsZombie()) {
                throw std::runtime_error("Cannot open vault ROOT file: " + rawPath);
            }
            auto* t = f->Get<TTree>("s231_events");
            if (!t) {
                throw std::runtime_error("Missing 's231_events' TTree in: " + rawPath);
            }
            TreeAddrGuard tg{t};
            assertZeroForbiddenBranches(t, rawPath);

            const Long64_t nEnt = t->GetEntries();
            if (nEnt <= 0) continue;
            const Long64_t nLim = (args.maxEvents > 0 && static_cast<int64_t>(pass0TotalEvents) + nEnt > args.maxEvents)
                                      ? std::max<Long64_t>(0, args.maxEvents - static_cast<int64_t>(pass0TotalEvents))
                                      : nEnt;
            if (nLim <= 0) break;

            AnyScalarReader r_is_mc, r_sample_kind;
            r_is_mc.bind(t, "is_mc");
            r_sample_kind.bind(t, "sample_kind");
            if (!r_is_mc.bound() || !r_sample_kind.bound()) {
                throw std::runtime_error("Missing required Schema 23101 branches (is_mc/sample_kind) in: " + rawPath);
            }
            ScannerIo::configureTreeCache(t, {"is_mc", "sample_kind"}, 16LL * 1024LL * 1024LL);
            t->SetCacheEntryRange(0, nLim - 1);

            for (Long64_t e = 0; e < nLim; ++e) {
                r_is_mc.read(e);       const uint8_t isMcU8 = r_is_mc.get<uint8_t>(255u);
                r_sample_kind.read(e); const uint8_t sampleKind = r_sample_kind.get<uint8_t>(255u);
                const std::string targetSample = sampleNameForKind(sampleKind);
                if (spec.strictDataOnly && (sampleKind != 0u || isMcU8 != 0u)) {
                    throw BlindingViolationError("BLINDING VIOLATION: --data file '" + rawPath +
                                                 "' entry=" + std::to_string(e) +
                                                 " has sample_kind=" + std::to_string(sampleKind) +
                                                 " is_mc=" + std::to_string(isMcU8));
                }
                if (sampleKind == 0u && isMcU8 != 0u) {
                    throw BlindingViolationError("BLINDING VIOLATION: sample_kind==0 (Data) has is_mc=" +
                                                 std::to_string(isMcU8) + " in " + rawPath);
                }
                if (sampleKind != 0u && isMcU8 != 1u) {
                    throw BlindingViolationError("BLINDING VIOLATION: MC sample_kind=" +
                                                 std::to_string(sampleKind) + " has is_mc=" +
                                                 std::to_string(isMcU8) + " in " + rawPath);
                }
                if (requestedSamples.count(targetSample) == 0u) continue;
                ++expectedRowsBySample[targetSample];
                ++pass0TotalEvents;
            }
        }

        // Initialize active SoA buckets & pre-allocate 64B-aligned streaming temp binaries
        std::map<std::string, SampleSoaBucket> buckets;
        for (const auto& s : uniqueSamples) {
            buckets[s].init(s);
            buckets[s].beginStream(outDir, expectedRowsBySample.at(s));
        }

        S231Blinding::BlindingAuditCounters blindCtr{};
        std::map<std::tuple<uint8_t, uint16_t, uint32_t>, TruthDenomAccum> truthMap;
        std::map<uint32_t, BcidLedgerAccum> bcidMap;
        uint64_t totalEventsProcessed = 0ULL;

        for (const auto& spec : inputSpecs) {
            if (args.maxEvents > 0 && static_cast<int64_t>(totalEventsProcessed) >= args.maxEvents) {
                break;
            }
            const std::string& rawPath = spec.path;
            const std::string openPath = ScannerIo::normalizeEosToXrootd(rawPath);
            std::unique_ptr<TFile> f(TFile::Open(openPath.c_str(), "READ"));
            if (!f || f->IsZombie()) {
                throw std::runtime_error("Cannot open vault ROOT file: " + rawPath);
            }
            readCompanionTrees(f.get(), truthMap, bcidMap);

            auto* t = f->Get<TTree>("s231_events");
            if (!t) {
                throw std::runtime_error("Missing 's231_events' TTree in: " + rawPath);
            }
            TreeAddrGuard tg{t};
            assertZeroForbiddenBranches(t, rawPath);

            const Long64_t nEnt = t->GetEntries();
            if (nEnt <= 0) continue;
            const Long64_t nLim = (args.maxEvents > 0 && static_cast<int64_t>(totalEventsProcessed) + nEnt > args.maxEvents)
                                      ? std::max<Long64_t>(0, args.maxEvents - static_cast<int64_t>(totalEventsProcessed))
                                      : nEnt;
            if (nLim <= 0) break;

            // Bind readers (zero dead branches!)
            AnyScalarReader r_uid64, r_run, r_event_id, r_event_time, r_bcid;
            AnyScalarReader r_dist_coll, r_dist_unp_b1, r_dist_unp_b2, r_dist_inb_b1;
            AnyScalarReader r_tap, r_tbp, r_input_bits, r_input_bits_next, r_crossing_angle;
            AnyScalarReader r_is_mc, r_sample_kind, r_dataset_id, r_period_id, r_era_id, r_stream_tag, r_sample_weight;
            AnyScalarReader r_flags_s231;
            AnyScalarReader r_t4_sub_pz0, r_t4_sub_rmax, r_t4_sub_q;
            AnyScalarReader r_nc0, r_nc1, r_nc2, r_nc3, r_nsp, r_sp_cone, r_sp_ann, r_min_dr;
            AnyScalarReader r_calo_e, r_calo_hi, r_calo_lo, r_calo_q;
            FixedArrayReader<float, 16> r_pmt_q_raw, r_pmt_q_fit, r_pmt_bcid, r_pmt_trig, r_pmt_loc, r_pmt_width;
            FixedArrayReader<int32_t, 16> r_pmt_status;
            FixedArrayReader<float, 2> r_gm_q_raw, r_gm_loc, r_gm_bcid, r_gm_trig;
            FixedArrayReader<int32_t, 2> r_gm_status;
            AnyScalarReader r_t_pdg, r_t_nu_pdg, r_t_enu, r_t_plep, r_t_pxl, r_t_pyl, r_t_pzl, r_t_y;
            AnyScalarReader r_t_vx, r_t_vy, r_t_vz, r_t_vr, r_gclass, r_b30, r_b35, r_t4tpdg, r_t4thr;
            AnyScalarReader r_gw, r_mfis_st, r_mfis_sl;

            r_uid64.bind(t, "uid64"); r_run.bind(t, "run"); r_event_id.bind(t, "event_id");
            r_is_mc.bind(t, "is_mc"); r_sample_kind.bind(t, "sample_kind");
            if (!r_uid64.bound() || !r_run.bound() || !r_event_id.bound() ||
                !r_is_mc.bound() || !r_sample_kind.bound()) {
                throw std::runtime_error("Missing required Schema 23101 identity branches (uid64/run/event_id/is_mc/sample_kind) in: " + rawPath);
            }
            r_event_time.bind(t, "event_time"); r_bcid.bind(t, "bcid");
            r_dist_coll.bind(t, "dist_coll"); r_dist_unp_b1.bind(t, "dist_unp_b1");
            r_dist_unp_b2.bind(t, "dist_unp_b2"); r_dist_inb_b1.bind(t, "dist_inb_b1");
            r_tap.bind(t, "tap"); r_tbp.bind(t, "tbp");
            r_input_bits.bind(t, "input_bits"); r_input_bits_next.bind(t, "input_bits_next");
            r_crossing_angle.bind(t, "crossing_angle");
            r_dataset_id.bind(t, "dataset_id"); r_period_id.bind(t, "period_id");
            r_era_id.bind(t, "era_id"); r_stream_tag.bind(t, "stream_tag");
            r_sample_weight.bind(t, "sample_weight");
            r_flags_s231.bind(t, "flags_s231");

            TrackBlockReaders r_t4, r_t3, r_orig;
            r_t4.bind(t, "t4_", true);
            r_t4_sub_pz0.bind(t, "t4_sub_pz0"); r_t4_sub_rmax.bind(t, "t4_sub_rmax"); r_t4_sub_q.bind(t, "t4_sub_q");
            r_t3.bind(t, "t3_", false);
            r_orig.bind(t, "orig_", false);

            r_nc0.bind(t, "n_clusters0"); r_nc1.bind(t, "n_clusters1");
            r_nc2.bind(t, "n_clusters2"); r_nc3.bind(t, "n_clusters3");
            r_nsp.bind(t, "n_spacepoints");
            r_sp_cone.bind(t, "n_sp_st0_cone15"); r_sp_ann.bind(t, "n_sp_st0_ann15_50");
            r_min_dr.bind(t, "min_dr_unassoc_sp_st0");
            r_calo_e.bind(t, "calo_e_em_gev"); r_calo_hi.bind(t, "calo_hi_e_em_gev");
            r_calo_lo.bind(t, "calo_lo_e_em_gev"); r_calo_q.bind(t, "calo_q_sum");

            r_pmt_q_raw.bind(t, "pmt_q_raw"); r_pmt_q_fit.bind(t, "pmt_q_fit");
            if (!r_pmt_q_raw.bound() || (!r_t4.valid.bound() && !r_t3.valid.bound())) {
                throw std::runtime_error("Missing required Schema 23101 track/PMT branches in: " + rawPath);
            }
            r_pmt_status.bind(t, "pmt_status"); r_pmt_bcid.bind(t, "pmt_bcid");
            r_pmt_trig.bind(t, "pmt_trig"); r_pmt_loc.bind(t, "pmt_loc"); r_pmt_width.bind(t, "pmt_width");
            r_gm_q_raw.bind(t, "gm_q_raw"); r_gm_loc.bind(t, "gm_loc");
            r_gm_bcid.bind(t, "gm_bcid"); r_gm_trig.bind(t, "gm_trig"); r_gm_status.bind(t, "gm_status");

            r_t_pdg.bind(t, "truth_pdg"); r_t_nu_pdg.bind(t, "truth_nu_pdg");
            r_t_enu.bind(t, "truth_E_nu_gev"); r_t_plep.bind(t, "truth_p_lep_gev");
            r_t_pxl.bind(t, "truth_px_lep"); r_t_pyl.bind(t, "truth_py_lep"); r_t_pzl.bind(t, "truth_pz_lep");
            r_t_y.bind(t, "truth_y_inel");
            r_t_vx.bind(t, "truth_vx_mm"); r_t_vy.bind(t, "truth_vy_mm");
            r_t_vz.bind(t, "truth_vz_mm"); r_t_vr.bind(t, "truth_vr_mm");
            r_gclass.bind(t, "genie_class_2comp"); r_b30.bind(t, "truth_bin30"); r_b35.bind(t, "truth_bin35");
            r_t4tpdg.bind(t, "t4_t_pdg"); r_t4thr.bind(t, "t4_thr");
            r_gw.bind(t, "gen_weight"); r_mfis_st.bind(t, "mfis_stratum_id"); r_mfis_sl.bind(t, "mfis_log_q_slope");

            ScannerIo::configureTreeCache(t, {}, ScannerIo::kDefaultTreeCacheBytes);
            t->SetCacheEntryRange(0, nLim - 1);

            std::array<float, 16> pmtQRaw{}, pmtQFit{}, pmtBcid{}, pmtTrig{}, pmtLoc{}, pmtWidth{};
            std::array<int32_t, 16> pmtSt{};
            std::array<float, 2> gmQRaw{}, gmLoc{}, gmBcid{}, gmTrig{};
            std::array<int32_t, 2> gmSt{};

            for (Long64_t e = 0; e < nLim; ++e) {
                r_is_mc.read(e);       const uint8_t isMcU8 = r_is_mc.get<uint8_t>(255u);
                r_sample_kind.read(e); const uint8_t sampleKind = r_sample_kind.get<uint8_t>(255u);

                // FAIL-CLOSED GATE A2: Strictly validate is_mc vs sample_kind & --data!
                const std::string targetSample = sampleNameForKind(sampleKind);
                if (spec.strictDataOnly && (sampleKind != 0u || isMcU8 != 0u)) {
                    throw BlindingViolationError("BLINDING VIOLATION: --data file '" + rawPath +
                                                 "' entry=" + std::to_string(e) +
                                                 " has sample_kind=" + std::to_string(sampleKind) +
                                                 " is_mc=" + std::to_string(isMcU8));
                }
                if (sampleKind == 0u && isMcU8 != 0u) {
                    throw BlindingViolationError("BLINDING VIOLATION: sample_kind==0 (Data) has is_mc=" +
                                                 std::to_string(isMcU8) + " in " + rawPath);
                }
                if (sampleKind != 0u && isMcU8 != 1u) {
                    throw BlindingViolationError("BLINDING VIOLATION: MC sample_kind=" +
                                                 std::to_string(sampleKind) + " has is_mc=" +
                                                 std::to_string(isMcU8) + " in " + rawPath);
                }
                if (requestedSamples.count(targetSample) == 0u) continue;
                const bool isMC = (sampleKind != 0u);

                r_uid64.read(e); const uint64_t uid64 = r_uid64.get<uint64_t>(0ULL);
                r_run.read(e);   const uint32_t run = r_run.get<uint32_t>(0u);
                r_event_id.read(e); const uint64_t eventId = r_event_id.get<uint64_t>(0ULL);
                r_event_time.read(e); const int64_t eventTime = r_event_time.get<int64_t>(0LL);
                r_bcid.read(e);  const int32_t bcid = r_bcid.get<int32_t>(-1);
                r_dist_coll.read(e); const int32_t distColl = r_dist_coll.get<int32_t>(0);
                r_dist_unp_b1.read(e); const int32_t distUnpB1 = r_dist_unp_b1.get<int32_t>(-9999);
                r_dist_unp_b2.read(e); const int32_t distUnpB2 = r_dist_unp_b2.get<int32_t>(-9999);
                r_dist_inb_b1.read(e); const int32_t distInbB1 = r_dist_inb_b1.get<int32_t>(-9999);
                r_tap.read(e); const uint32_t tap = r_tap.get<uint32_t>(0u);
                r_tbp.read(e); const uint32_t tbp = r_tbp.get<uint32_t>(0u);
                r_input_bits.read(e); const uint32_t inputBits = r_input_bits.get<uint32_t>(0u);
                r_input_bits_next.read(e); const uint32_t inputBitsNext = r_input_bits_next.get<uint32_t>(0u);
                r_crossing_angle.read(e); const float crossingAngle = r_crossing_angle.get<float>(0.0f);
                r_dataset_id.read(e); const uint16_t datasetId = r_dataset_id.get<uint16_t>(0u);
                r_period_id.read(e); const uint8_t periodId = r_period_id.get<uint8_t>(0u);
                r_era_id.read(e); const uint8_t eraId = r_era_id.get<uint8_t>(0u);
                r_stream_tag.read(e); const uint8_t streamTag = r_stream_tag.get<uint8_t>(0u);
                r_sample_weight.read(e); const double sampleWeight = r_sample_weight.get<double>(1.0);
                r_flags_s231.read(e); const uint32_t flagsIn = r_flags_s231.get<uint32_t>(0u);

                TrackBlockRow t4, t3, orig;
                t4.readFrom(r_t4, e);
                r_t4_sub_pz0.read(e);  const float t4SubPz0 = r_t4_sub_pz0.get<float>(kNaNF);
                r_t4_sub_rmax.read(e); const float t4SubRmax = r_t4_sub_rmax.get<float>(kNaNF);
                r_t4_sub_q.read(e);    const int8_t t4SubQ = r_t4_sub_q.get<int8_t>(0);
                t3.readFrom(r_t3, e);
                orig.readFrom(r_orig, e);

                r_pmt_q_raw.read(e, pmtQRaw, kNaNF);
                r_pmt_q_fit.read(e, pmtQFit, kNaNF);
                r_pmt_status.read(e, pmtSt, -1);
                r_pmt_bcid.read(e, pmtBcid, kNaNF);
                r_pmt_trig.read(e, pmtTrig, kNaNF);
                r_pmt_loc.read(e, pmtLoc, kNaNF);
                r_pmt_width.read(e, pmtWidth, kNaNF);
                r_gm_q_raw.read(e, gmQRaw, kNaNF);
                r_gm_loc.read(e, gmLoc, kNaNF);
                r_gm_bcid.read(e, gmBcid, kNaNF);
                r_gm_trig.read(e, gmTrig, kNaNF);
                r_gm_status.read(e, gmSt, -1);

                // Preserve kFlagIsCaloNu on BOTH Data and MC (2024_CaloNu GENIE / CaloNuNH)!
                const bool isCaloNuEvt = isMC
                    ? (eraId == 2u || sampleKind == 10u ||
                       (run >= 200137u && run <= 200147u) ||
                       (run >= 200172u && run <= 200183u) ||
                       ((flagsIn & S231Blinding::kFlagIsCaloNu) != 0u))
                    : S231Blinding::isCaloNuRun(run);

                // Recompute/verify p0013 effective Preshower charge repair (0.928 * raw, excl. 19878/20012)
                const bool isP0013 = !isMC && S231Blinding::isBrokenPsP0013Run(run);
                const float ps0Eff = S231Blinding::computeEffectivePreshowerCharge(isP0013, pmtQFit[10], pmtQRaw[10]);
                const float ps1Eff = S231Blinding::computeEffectivePreshowerCharge(isP0013, pmtQFit[11], pmtQRaw[11]);

                const bool isNonColl = !isMC && S231Blinding::isValidNonCollBcid(distColl);

                // On-the-fly TimingCalibration.cxx on 4r16 (_4st), 3r16 (_3st), and Orig3ST (for blinding!)
                const auto tim4 = evaluateViewTiming(
                    isMC, isNonColl, isCaloNuEvt, eraId, sampleKind, run, uid64, t4,
                    pmtQRaw, pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtWidth, calib, bsCfg);
                const auto tim3 = evaluateViewTiming(
                    isMC, isNonColl, isCaloNuEvt, eraId, sampleKind, run, uid64, t3,
                    pmtQRaw, pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtWidth, calib, bsCfg);
                const auto timOrig = (orig.valid != 0u)
                    ? evaluateViewTiming(isMC, isNonColl, isCaloNuEvt, eraId, sampleKind, run, uid64, orig,
                                         pmtQRaw, pmtSt, pmtBcid, pmtTrig, pmtLoc, pmtWidth, calib, bsCfg)
                    : ViewTimingResult{};

                // Compute VetoGm relative timing vs downstream reference (exact Stage 227 anchor-referenced triggerTime
                // formula with t0_gm0=+2.71, t0_gm1=+1.11 ns; fallback to measured VetoGm_loc - Timing0_loc offsets!)
                double gm0Dt = kNaN, gm1Dt = kNaN;
                const bool hasGm = (gmSt[0] >= 0) && (gmSt[1] >= 0);
                if (hasGm && !isMC) {
                    const bool okGm0 = S231Blinding::isStrictGoodTimingStatus(gmSt[0]);
                    const bool okGm1 = S231Blinding::isStrictGoodTimingStatus(gmSt[1]);
                    const int runI = static_cast<int>(run);
                    if ((okGm0 || okGm1) && calib.isRunCalibrated(runI)) {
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
                        if (nRef > 0) {
                            const double refAnchor = sumRef / static_cast<double>(nRef);
                            if (okGm0 && std::isfinite(gmTrig[0])) gm0Dt = (static_cast<double>(gmTrig[0]) - refAnchor) - 2.71;
                            if (okGm1 && std::isfinite(gmTrig[1])) gm1Dt = (static_cast<double>(gmTrig[1]) - refAnchor) - 1.11;
                        }
                    }
                    if (!std::isfinite(gm0Dt) && !std::isfinite(gm1Dt) && (okGm0 || okGm1)) {
                        int timIdx = -1;
                        for (int idx : {6, 7, 8, 9}) {
                            if (S231Blinding::isStrictGoodTimingStatus(pmtSt[idx]) && std::isfinite(pmtLoc[idx])) {
                                timIdx = idx;
                                break;
                            }
                        }
                        if (timIdx >= 0) {
                            if (okGm0 && std::isfinite(gmLoc[0])) {
                                const double off0 = -49.13 + (((gmSt[0] >= 0) && ((static_cast<uint32_t>(gmSt[0]) & 512u) != 0u)) ? -16.0 : 0.0);
                                gm0Dt = (static_cast<double>(gmLoc[0]) - static_cast<double>(pmtLoc[timIdx])) - off0;
                            }
                            if (okGm1 && std::isfinite(gmLoc[1])) {
                                const double off1 = -51.26 + (((gmSt[1] >= 0) && ((static_cast<uint32_t>(gmSt[1]) & 512u) != 0u)) ? -16.0 : 0.0);
                                gm1Dt = (static_cast<double>(gmLoc[1]) - static_cast<double>(pmtLoc[timIdx])) - off1;
                            }
                        }
                    }
                }

                // ── Evaluate S231NoRedQBlindingGuard v3.0 across {4ST, Rot3ST, Orig3ST} union! ──
                auto fillView = [&](S231Blinding::TrackView& dst, const TrackBlockRow& src, const ViewTimingResult& tim) {
                    dst.valid = (src.valid != 0u);
                    dst.longTracks = src.long_tracks;
                    dst.pz0GeV = src.pz0;
                    dst.rMaxS123Mm = src.r_max_s123;
                    dst.rMaxAllMm = src.r_max_all;
                    dst.rIftMm = (std::isfinite(src.x_v2) && std::isfinite(src.y_v2)) ? std::hypot(src.x_v2, src.y_v2) : kNaN;
                    dst.rVnMm = (std::isfinite(src.x_vn) && std::isfinite(src.y_vn)) ? std::hypot(src.x_vn, src.y_vn) : kNaN;
                    dst.thetaMrad = (std::isfinite(src.pz0) && src.pz0 > 0.0f &&
                                     std::isfinite(src.px0) && std::isfinite(src.py0))
                                        ? (std::atan2(std::hypot(src.px0, src.py0), src.pz0) * 1000.0) : kNaN;
                    dst.hasCalibratedTime = tim.hasCalibratedTime;
                    dst.validDownRef = tim.downValid;
                    dst.validVn0Cal = tim.vn0CalValid;
                    dst.dt0Ns = tim.dt0;
                    dst.validVn1Cal = tim.vn1CalValid;
                    dst.dt1Ns = tim.dt1;
                    if (!tim.hasCalibratedTime && !isMC) {
                        // Exact period-aware Run-3 localtime cable offsets (#89; disables broken p0013 PS!)
                        auto goodLoc = [&](int idx) {
                            return S231Blinding::isStrictGoodTimingStatus(pmtSt[idx]) && std::isfinite(pmtLoc[idx]);
                        };
                        double v2Off = 33.165, psOff = 53.625;
                        if (run >= 18500u) {
                            v2Off = 33.166; psOff = 13.330;
                        } else if (S231Blinding::isCaloNuRun(run)) {
                            v2Off = 35.783; psOff = 53.512;
                        }
                        double refT = kNaN;
                        if (goodLoc(4) && goodLoc(5)) {
                            refT = 0.5 * (static_cast<double>(pmtLoc[4]) + static_cast<double>(pmtLoc[5])) - v2Off;
                        } else if (!isP0013 && goodLoc(10) && goodLoc(11)) {
                            refT = 0.5 * (static_cast<double>(pmtLoc[10]) + static_cast<double>(pmtLoc[11])) - psOff;
                        }
                        if (std::isfinite(refT)) {
                            if (goodLoc(0)) dst.rawDelay0Ns = static_cast<double>(pmtLoc[0]) - refT;
                            if (goodLoc(1)) dst.rawDelay1Ns = static_cast<double>(pmtLoc[1]) - refT;
                        }
                    }
                };

                S231Blinding::EventInput blindIn{};
                blindIn.isMC = isMC;
                blindIn.isCosmic = false;
                blindIn.run = run;
                blindIn.distColl = distColl;
                blindIn.tap = tap;
                blindIn.inputBits = inputBits;
                blindIn.deadVetoNuHv = !isMC && S231Blinding::isDeadVetoNuHvRun(run);
                blindIn.vn0RawCharge = pmtQRaw[0];
                blindIn.vn1RawCharge = pmtQRaw[1];
                blindIn.vn0Status = pmtSt[0];
                blindIn.vn1Status = pmtSt[1];
                blindIn.hasVetoGm = hasGm;
                blindIn.gm0RawCharge = gmQRaw[0];
                blindIn.gm1RawCharge = gmQRaw[1];
                blindIn.gm0Status = gmSt[0];
                blindIn.gm1Status = gmSt[1];
                blindIn.gmTimingValid = std::isfinite(gm0Dt) && std::isfinite(gm1Dt);
                blindIn.gm0DtNs = gm0Dt;
                blindIn.gm1DtNs = gm1Dt;
                fillView(blindIn.views[0], t4, tim4);
                fillView(blindIn.views[1], t3, tim3);
                fillView(blindIn.views[2], orig, timOrig);

                const auto dec = S231Blinding::evaluateAndAudit(blindIn, blindCtr);

                uint32_t flagsS231 = 0u;
                if (isMC)                                               flagsS231 |= S231Blinding::kFlagIsMC;
                if (dec.isColl)                                         flagsS231 |= S231Blinding::kFlagIsColl;
                if (isMC || S231Blinding::isPassPhysTrigger(inputBits)) flagsS231 |= S231Blinding::kFlagPassPhysTrig;
                if (!isMC && S231Blinding::isPureRandomTrigger(tap))    flagsS231 |= S231Blinding::kFlagIsRandomOnly;
                if (blindIn.deadVetoNuHv)                               flagsS231 |= S231Blinding::kFlagDeadVnHv;
                if (isCaloNuEvt)                                        flagsS231 |= S231Blinding::kFlagIsCaloNu;
                if (isP0013)                                            flagsS231 |= S231Blinding::kFlagIsP0013;
                if (blindIn.hasVetoGm)                                  flagsS231 |= S231Blinding::kFlagHasVetoGm;
                if (orig.valid != 0u)                                   flagsS231 |= S231Blinding::kFlagHasOrig3ST;
                if (t4.valid != 0u)                                     flagsS231 |= S231Blinding::kFlagHas4R16;
                if (t3.valid != 0u)                                     flagsS231 |= S231Blinding::kFlagHas3R16;
                if (tim4.downValid)                                     flagsS231 |= S231Blinding::kFlagDownValid4ST;
                if (tim3.downValid)                                     flagsS231 |= S231Blinding::kFlagDownValid3ST;
                if (tim4.vn0CalValid)                                   flagsS231 |= S231Blinding::kFlagVn0CalValid4ST;
                if (tim4.vn1CalValid)                                   flagsS231 |= S231Blinding::kFlagVn1CalValid4ST;
                flagsS231 |= dec.crFlagsMask;

                // FAIL-CLOSED GATE A2: Clean RAII abort on ANY 2025-2026 SR blinding leak!
                if (!S231Blinding::verifyStoredRowSafe(isMC, run, flagsS231, &dec, blindCtr)) {
                    std::ostringstream oss;
                    oss << "BLINDING VIOLATION in sample=" << targetSample
                        << " file=" << rawPath << " entry=" << e
                        << " run=" << run << " event_id=" << eventId
                        << " flags_s231=0x" << std::hex << flagsS231 << std::dec;
                    throw BlindingViolationError(oss.str());
                }

                auto& bk = buckets.at(targetSample);
                bk.sourceFiles.insert(rawPath);

                // Push Block 1-2
                bk.c_uid64->push(uid64); bk.c_run->push(run); bk.c_event_id->push(eventId);
                bk.c_event_time->push(eventTime); bk.c_bcid->push(bcid);
                bk.c_dist_coll->push(distColl); bk.c_dist_unp_b1->push(distUnpB1);
                bk.c_dist_unp_b2->push(distUnpB2); bk.c_dist_inb_b1->push(distInbB1);
                bk.c_tap->push(tap); bk.c_tbp->push(tbp);
                bk.c_input_bits->push(inputBits); bk.c_input_bits_next->push(inputBitsNext);
                bk.c_crossing_angle->push(crossingAngle);
                bk.c_is_mc->push(isMcU8); bk.c_sample_kind->push(sampleKind);
                bk.c_dataset_id->push(datasetId); bk.c_period_id->push(periodId);
                bk.c_era_id->push(eraId); bk.c_stream_tag->push(streamTag);
                bk.c_sample_weight->push(sampleWeight);
                bk.c_flags_s231->push(flagsS231);

                // Push Block 3
                bk.c_t4.push(t4);
                bk.c_t4_sub_pz0->push(t4SubPz0); bk.c_t4_sub_rmax->push(t4SubRmax); bk.c_t4_sub_q->push(t4SubQ);
                bk.c_t3.push(t3);
                bk.c_orig.push(orig);

                // Push Block 4
                r_nc0.read(e); bk.c_n_clusters0->push(r_nc0.get<int32_t>(-1));
                r_nc1.read(e); bk.c_n_clusters1->push(r_nc1.get<int32_t>(-1));
                r_nc2.read(e); bk.c_n_clusters2->push(r_nc2.get<int32_t>(-1));
                r_nc3.read(e); bk.c_n_clusters3->push(r_nc3.get<int32_t>(-1));
                r_nsp.read(e); bk.c_n_spacepoints->push(r_nsp.get<int32_t>(-1));
                r_sp_cone.read(e); bk.c_n_sp_st0_cone15->push(r_sp_cone.get<int16_t>(-1));
                r_sp_ann.read(e);  bk.c_n_sp_st0_ann15_50->push(r_sp_ann.get<int16_t>(-1));
                r_min_dr.read(e);  bk.c_min_dr_unassoc_sp_st0->push(r_min_dr.get<float>(kNaNF));
                r_calo_e.read(e);  bk.c_calo_e_em_gev->push(r_calo_e.get<float>(kNaNF));
                r_calo_hi.read(e); bk.c_calo_hi_e_em_gev->push(r_calo_hi.get<float>(kNaNF));
                r_calo_lo.read(e); bk.c_calo_lo_e_em_gev->push(r_calo_lo.get<float>(kNaNF));
                r_calo_q.read(e);  bk.c_calo_q_sum->push(r_calo_q.get<float>(kNaNF));

                // Push Block 5
                bk.c_pmt_q_raw->push(pmtQRaw); bk.c_pmt_q_fit->push(pmtQFit);
                bk.c_pmt_status->push(pmtSt); bk.c_pmt_bcid->push(pmtBcid);
                bk.c_pmt_trig->push(pmtTrig); bk.c_pmt_loc->push(pmtLoc); bk.c_pmt_width->push(pmtWidth);
                bk.c_gm_q_raw->push(gmQRaw); bk.c_gm_loc->push(gmLoc);
                bk.c_gm_bcid->push(gmBcid); bk.c_gm_trig->push(gmTrig); bk.c_gm_status->push(gmSt);
                bk.c_ps0_q_eff->push(ps0Eff); bk.c_ps1_q_eff->push(ps1Eff);
                bk.c_tim4.push(tim4);
                bk.c_tim3.push(tim3);

                // Push Block 6
                r_t_pdg.read(e);    bk.c_truth_pdg->push(r_t_pdg.get<int32_t>(0));
                r_t_nu_pdg.read(e); bk.c_truth_nu_pdg->push(r_t_nu_pdg.get<int32_t>(0));
                r_t_enu.read(e);    bk.c_truth_E_nu_gev->push(r_t_enu.get<float>(kNaNF));
                r_t_plep.read(e);   bk.c_truth_p_lep_gev->push(r_t_plep.get<float>(kNaNF));
                r_t_pxl.read(e);    bk.c_truth_px_lep->push(r_t_pxl.get<float>(kNaNF));
                r_t_pyl.read(e);    bk.c_truth_py_lep->push(r_t_pyl.get<float>(kNaNF));
                r_t_pzl.read(e);    bk.c_truth_pz_lep->push(r_t_pzl.get<float>(kNaNF));
                r_t_y.read(e);      bk.c_truth_y_inel->push(r_t_y.get<float>(kNaNF));
                r_t_vx.read(e);     bk.c_truth_vx_mm->push(r_t_vx.get<float>(kNaNF));
                r_t_vy.read(e);     bk.c_truth_vy_mm->push(r_t_vy.get<float>(kNaNF));
                r_t_vz.read(e);     bk.c_truth_vz_mm->push(r_t_vz.get<float>(kNaNF));
                r_t_vr.read(e);     bk.c_truth_vr_mm->push(r_t_vr.get<float>(kNaNF));
                r_gclass.read(e);   bk.c_genie_class_2comp->push(r_gclass.get<uint8_t>(0u));
                r_b30.read(e);      bk.c_truth_bin30->push(r_b30.get<int8_t>(-1));
                r_b35.read(e);      bk.c_truth_bin35->push(r_b35.get<int8_t>(-1));
                r_t4tpdg.read(e);   bk.c_t4_t_pdg->push(r_t4tpdg.get<int32_t>(0));
                r_t4thr.read(e);    bk.c_t4_thr->push(r_t4thr.get<float>(kNaNF));
                r_gw.read(e);       bk.c_gen_weight->push(r_gw.get<double>(1.0));
                r_mfis_st.read(e);  bk.c_mfis_stratum_id->push(r_mfis_st.get<int16_t>(-1));
                r_mfis_sl.read(e);  bk.c_mfis_log_q_slope->push(r_mfis_sl.get<double>(kNaN));

                if (bk.nRows == 0ULL) bk.uidFirst = uid64;
                bk.uidLast = uid64;
                bk.uidSum += uid64;
                ++bk.nRows;
                ++bk.bufferedRows;
                if (bk.bufferedRows >= kStreamChunkRows) {
                    bk.flushChunk();
                }
                ++totalEventsProcessed;
            }
        }

        if (blindCtr.blindingLeakedData2526 != 0ULL) {
            throw BlindingViolationError("BLINDING VIOLATION: blinding_leaked_data_2526=" +
                                         std::to_string(blindCtr.blindingLeakedData2526));
        }

        // Validate, deduplicate & merge locator summaries STRICTLY BEFORE writing any .bin or JSON!
        json mergedLocByRun = json::object();
        json mergedLocByPeriod = json::object();
        json mergedW7ByPeriod = json::object();
        json mergedB5ByPeriod = json::object();
        json b5Edges = json::object();
        std::unordered_set<std::string> seenLocatorCanon;
        for (const auto& locPath : args.locatorSummaryJsons) {
            std::string canon = locPath;
            {
                std::error_code ec;
                const auto wp = std::filesystem::weakly_canonical(locPath, ec);
                if (!ec) canon = wp.string();
            }
            if (!seenLocatorCanon.insert(canon).second) continue;

            std::ifstream ifs(locPath);
            if (!ifs.is_open()) throw std::runtime_error("Cannot open locator summary JSON: " + locPath);
            const json lj = json::parse(ifs);
            if (lj.value("blinding_leaked_data_2526", 1ULL) != 0ULL) {
                throw BlindingViolationError("BLINDING VIOLATION in locator summary: " + locPath);
            }
            if (lj.contains("v1_acc_b5_edges")) {
                if (b5Edges.empty()) {
                    b5Edges = lj.at("v1_acc_b5_edges");
                } else if (b5Edges != lj.at("v1_acc_b5_edges")) {
                    throw std::runtime_error("Mismatched v1_acc_b5_edges across locator summaries: " + locPath);
                }
            }
            if (lj.contains("bcid_livetime_by_run")) mergeAdditiveJson(mergedLocByRun, lj.at("bcid_livetime_by_run"));
            if (lj.contains("bcid_livetime_by_period")) mergeAdditiveJson(mergedLocByPeriod, lj.at("bcid_livetime_by_period"));
            if (lj.contains("w7_ineff_by_period")) mergeAdditiveJson(mergedW7ByPeriod, lj.at("w7_ineff_by_period"));
            if (lj.contains("v1_acc_b5_by_period")) mergeAdditiveJson(mergedB5ByPeriod, lj.at("v1_acc_b5_by_period"));
        }
        recomputeLivetimeRatios(mergedLocByRun);
        recomputeLivetimeRatios(mergedLocByPeriod);

        json manifest = {
            {"tool", "s231_fast_soa_builder"},
            {"schema_version", kSchemaVersion},
            {"align_bytes", kAlignBytes},
            {"guard_version", S231Blinding::kGuardVersion},
            {"zero_forbidden_charge_verified", true},
            {"samples", json::object()}
        };

        for (const auto& s : uniqueSamples) {
            auto& bk = buckets.at(s);
            if (bk.nRows == 0ULL) continue;
            manifest["samples"][s] = bk.finalizeBinAndMeta();
        }

        // Write s231_truth_denoms.json (by_dataset_run, by_run, and top-level totals incl. flux4d_flat[1440]!)
        json truthJson = {
            {"schema_version", kSchemaVersion},
            {"by_dataset_run", json::object()},
            {"by_run", json::object()},
            {"totals", json::object()}
        };
        std::map<uint32_t, TruthDenomAccum> truthByRun;
        TruthDenomAccum truthTotals{};
        for (const auto& [key, td] : truthMap) {
            const std::string skDsRun = std::to_string(std::get<0>(key)) + ":" +
                                        std::to_string(std::get<1>(key)) + ":" +
                                        std::to_string(std::get<2>(key));
            truthJson["by_dataset_run"][skDsRun] = td.toJson();
            auto& dst = truthByRun[td.run];
            dst.run = td.run; dst.dataset_id = td.dataset_id;
            dst.sample_kind = td.sample_kind; dst.era_id = td.era_id;
            dst.merge(td);
            truthTotals.merge(td);
        }
        for (const auto& [rn, td] : truthByRun) {
            truthJson["by_run"][std::to_string(rn)] = td.toJson();
        }
        truthJson["totals"] = truthTotals.toJson();
        writeJsonAtomic(outDir / "s231_truth_denoms.json", truthJson);

        json bcidJson = {
            {"schema_version", kSchemaVersion},
            {"guard_version", S231Blinding::kGuardVersion},
            {"blinding_leaked_data_2526", blindCtr.blindingLeakedData2526},
            {"from_vault_by_run", json::object()},
            {"bcid_livetime_by_run", mergedLocByRun},
            {"bcid_livetime_by_period", mergedLocByPeriod},
            {"w7_ineff_by_period", mergedW7ByPeriod},
            {"v1_acc_b5_edges", b5Edges},
            {"v1_acc_b5_by_period", mergedB5ByPeriod}
        };
        for (const auto& [rn, bl] : bcidMap) {
            bcidJson["from_vault_by_run"][std::to_string(rn)] = bl.toJson();
        }
        writeJsonAtomic(outDir / "s231_bcid_livetime_ledger.json", bcidJson);

        const double totalWall = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        manifest["truth_denoms_json"] = "s231_truth_denoms.json";
        manifest["bcid_livetime_ledger_json"] = "s231_bcid_livetime_ledger.json";
        manifest["blinding_leaked_data_2526"] = blindCtr.blindingLeakedData2526;
        manifest["blinding_audit"] = {
            {"n_checked_total", blindCtr.nCheckedTotal},
            {"n_checked_data_2526", blindCtr.nCheckedData2526},
            {"n_bad_bcid_3564", blindCtr.nBadBcid3564},
            {"n_blocked_data_2526", blindCtr.nBlockedData2526},
            {"n_allowed_cr_data_2526", blindCtr.nAllowedCrData2526}
        };
        manifest["total_events_processed"] = totalEventsProcessed;
        manifest["total_wall_seconds"] = totalWall;

        writeJsonAtomic(outDir / "s231_soa_manifest.json", manifest);

        std::cout << "[s231_fast_soa_builder] DONE manifest=" << (outDir / "s231_soa_manifest.json").string()
                  << " schema_version=" << kSchemaVersion
                  << " total_events=" << totalEventsProcessed
                  << " blinding_leaked_data_2526=" << blindCtr.blindingLeakedData2526
                  << " total_wall=" << totalWall << "s\n";
        return 0;
    } catch (const BlindingViolationError& e) {
        std::cerr << "[s231_fast_soa_builder] " << e.what() << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "[s231_fast_soa_builder] FATAL: " << e.what() << "\n";
        return 1;
    }
}
