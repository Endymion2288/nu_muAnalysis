/**
 * Stage 227 WP1 — Compiled C++17 Schema-22701 64-Byte-Aligned SoA & Meta Packer
 * (`s227_fast_soa_builder.cxx`, Schema 22701)
 *
 * Converts merged Stage 227 ingest ROOT files + `neutral_hadrons_xin.root` +
 * 2025/2023 FLUKA `fort.30` scoring-plane ASCII files into Contract 1:
 *   - `<out-dir>/s227_soa_<stream>.bin`    : 64-byte-aligned SoA (62 base / 78 MC cols)
 *   - `<out-dir>/s227_soa_meta.npz`        : standard uncompressed NumPy `.npz` archive
 *   - `<out-dir>/neutral_hadrons_xin.json` : Env-B ROOT-free 6-species NH spectra
 *   - `<out-dir>/s227_soa_manifest.json`   : Schema 22701 layout, ledgers, & blinding audit
 *
 * STRICT INVARIANTS:
 *   1. Strict IEEE-754 FP64 build (NO -ffast-math, Env A: LCG_109 gcc15):
 *        source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
 *        g++ -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -fno-math-errno -fno-trapping-math \
 *            -IAnalysisZipFramework/include $(root-config --cflags) \
 *            AnalysisZipFramework/s227_fast_soa_builder.cxx \
 *            $(root-config --libs) -o build_s227/s227_fast_soa_builder
 *   2. Independently re-verifies Layers 1–5 fail-closed blinding on 100% of Data rows
 *      BEFORE writing any binary output; ABORTS non-zero (NO manifest written!) on ANY leak.
 *   3. Built-in `--self-test-blinding` passing all 20 cases (12 core + 5 R2 regressions + 3 NCs).
 *   4. Single CPU core execution (NO ROOT::EnableImplicitMT).
 */

#include "TimingBlindingGuard.h"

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
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;

constexpr uint64_t kAlignBytes = 64ULL;
constexpr int kSchemaVersion = 22701;
constexpr const char* kBlindingGuardVersion = "v2.0-stage219-strict+s227-atlas-L5";
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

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
        // Fail-closed: missing or non-boolean "valid" defaults to false (unified across WP1)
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

// ── Zero-Dependency Standard Uncompressed `.npz` (ZIP + NPY v1.0) Writer ─────
class NpzWriter {
public:
    explicit NpzWriter(const std::string& path) : m_path(path), m_ofs(path, std::ios::binary) {
        if (!m_ofs.is_open()) throw std::runtime_error("Cannot open NPZ for writing: " + path);
        initCrcTable();
    }

    ~NpzWriter() {
        if (!m_closed) {
            try { close(); } catch (...) {}
        }
    }

    template <typename T>
    void addArray(const std::string& key,
                  const std::string& descr,
                  const std::vector<size_t>& shape,
                  const T* dataPtr,
                  size_t nElems) {
        const std::string npyBytes = buildNpyBytes(descr, shape, dataPtr, nElems * sizeof(T));
        addStoredZipEntry(key + ".npy", npyBytes);
        m_keys.push_back(key);
    }

    const std::vector<std::string>& keys() const noexcept { return m_keys; }

    void abortAndDelete() noexcept {
        m_closed = true;
        if (m_ofs.is_open()) {
            try { m_ofs.close(); } catch (...) {}
        }
        std::error_code ec;
        std::filesystem::remove(m_path, ec);
    }

    void close() {
        if (m_closed) return;
        m_closed = true;
        if (m_entries.size() > 0xffffu) {
            throw std::overflow_error("NPZ ZIP32 entry count overflow (>65535): " + m_path);
        }
        const auto cdOffPos = static_cast<uint64_t>(m_ofs.tellp());
        if (cdOffPos > 0xffffffffULL) {
            throw std::overflow_error("NPZ ZIP32 central directory offset overflow (>4GB): " + m_path);
        }
        const uint32_t cdOffset = static_cast<uint32_t>(cdOffPos);
        uint64_t cdSize64 = 0;
        for (const auto& e : m_entries) {
            // Central directory file header
            writeU32(0x02014b50u);
            writeU16(20u); // version made by
            writeU16(20u); // version needed
            writeU16(0u);  // flags
            writeU16(0u);  // method = STORE (0)
            writeU16(0u);  // mod time
            writeU16(0u);  // mod date
            writeU32(e.crc32);
            writeU32(e.size);
            writeU32(e.size);
            writeU16(static_cast<uint16_t>(e.name.size()));
            writeU16(0u); // extra len
            writeU16(0u); // comment len
            writeU16(0u); // disk start
            writeU16(0u); // int attr
            writeU32(0u); // ext attr
            writeU32(e.localOffset);
            m_ofs.write(e.name.data(), static_cast<std::streamsize>(e.name.size()));
            cdSize64 += 46ULL + static_cast<uint64_t>(e.name.size());
        }
        if (cdSize64 > 0xffffffffULL) {
            throw std::overflow_error("NPZ ZIP32 central directory size overflow (>4GB): " + m_path);
        }
        const uint32_t cdSize = static_cast<uint32_t>(cdSize64);
        // End of central directory record
        writeU32(0x06054b50u);
        writeU16(0u);
        writeU16(0u);
        writeU16(static_cast<uint16_t>(m_entries.size()));
        writeU16(static_cast<uint16_t>(m_entries.size()));
        writeU32(cdSize);
        writeU32(cdOffset);
        writeU16(0u);
        m_ofs.flush();
        if (!m_ofs.good()) throw std::runtime_error("I/O error finalizing NPZ: " + m_path);
        m_ofs.close();
    }

private:
    struct Entry {
        std::string name;
        uint32_t crc32{0};
        uint32_t size{0};
        uint32_t localOffset{0};
    };

    std::string m_path;
    std::ofstream m_ofs;
    bool m_closed{false};
    std::vector<Entry> m_entries;
    std::vector<std::string> m_keys;
    std::array<uint32_t, 256> m_crcTable{};

    void initCrcTable() noexcept {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            }
            m_crcTable[i] = c;
        }
    }

    uint32_t computeCrc32(const char* data, size_t len) const noexcept {
        uint32_t c = 0xffffffffu;
        for (size_t i = 0; i < len; ++i) {
            c = m_crcTable[(c ^ static_cast<uint8_t>(data[i])) & 0xffu] ^ (c >> 8);
        }
        return c ^ 0xffffffffu;
    }

    static std::string buildNpyBytes(const std::string& descr,
                                     const std::vector<size_t>& shape,
                                     const void* dataPtr,
                                     size_t nBytes) {
        std::ostringstream hdr;
        hdr << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
        for (size_t i = 0; i < shape.size(); ++i) {
            hdr << shape[i];
            if (shape.size() == 1 || i + 1 < shape.size()) hdr << ", ";
        }
        hdr << "), }";
        std::string dict = hdr.str();
        // NPY v1.0 header: 6 magic + 2 version + 2 header_len + dict + padding + '\n' -> multiple of 64 bytes
        size_t totalHdr = 10 + dict.size() + 1;
        size_t pad = (64 - (totalHdr % 64)) % 64;
        dict.append(pad, ' ');
        dict.push_back('\n');
        if (dict.size() > 0xffffu) {
            throw std::overflow_error("NPY v1.0 header length overflow (>65535)");
        }
        const uint16_t hlen = static_cast<uint16_t>(dict.size());

        std::string out;
        out.reserve(10 + dict.size() + nBytes);
        const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
        out.append(magic, 8);
        out.push_back(static_cast<char>(hlen & 0xffu));
        out.push_back(static_cast<char>((hlen >> 8) & 0xffu));
        out.append(dict);
        if (nBytes > 0 && dataPtr != nullptr) {
            out.append(static_cast<const char*>(dataPtr), nBytes);
        }
        return out;
    }

    void writeU16(uint16_t v) {
        char b[2] = {static_cast<char>(v & 0xffu), static_cast<char>((v >> 8) & 0xffu)};
        m_ofs.write(b, 2);
    }
    void writeU32(uint32_t v) {
        char b[4] = {
            static_cast<char>(v & 0xffu),
            static_cast<char>((v >> 8) & 0xffu),
            static_cast<char>((v >> 16) & 0xffu),
            static_cast<char>((v >> 24) & 0xffu)
        };
        m_ofs.write(b, 4);
    }

    void addStoredZipEntry(const std::string& name, const std::string& bytes) {
        if (name.size() > 0xffffu) {
            throw std::overflow_error("NPZ ZIP32 entry name length overflow (>65535): " + name);
        }
        if (bytes.size() > 0xffffffffULL) {
            throw std::overflow_error("NPZ ZIP32 entry payload overflow (>4GB): " + name);
        }
        const auto pos = static_cast<uint64_t>(m_ofs.tellp());
        if (pos > 0xffffffffULL || (pos + 30ULL + name.size() + bytes.size()) > 0xffffffffULL) {
            throw std::overflow_error("NPZ ZIP32 local header offset overflow (>4GB): " + name);
        }
        Entry e;
        e.name = name;
        e.crc32 = computeCrc32(bytes.data(), bytes.size());
        e.size = static_cast<uint32_t>(bytes.size());
        e.localOffset = static_cast<uint32_t>(pos);

        writeU32(0x04034b50u);
        writeU16(20u);
        writeU16(0u);
        writeU16(0u); // STORE
        writeU16(0u);
        writeU16(0u);
        writeU32(e.crc32);
        writeU32(e.size);
        writeU32(e.size);
        writeU16(static_cast<uint16_t>(e.name.size()));
        writeU16(0u);
        m_ofs.write(e.name.data(), static_cast<std::streamsize>(e.name.size()));
        m_ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        m_entries.push_back(std::move(e));
    }
};

// ── Schema 22701 Input Row (62 base + 16 MC truth) ────────────────────────────
struct S227Row {
    // Identity / Meta (8)
    Int_t run{0};
    ULong64_t event_id{0};
    UChar_t period_id{255};
    UChar_t region_s227{0};
    UChar_t source_id{0};
    UInt_t flags_s227{0};
    Short_t dist_coll{0};
    Short_t dist_unp_min{9999};

    // Weights (2)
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

    // MC Truth Extension (16)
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

// ── Independent Layers 1–5 Blinding Verifier on S227Row ──────────────────────
struct BlindingAuditCounts {
    uint64_t leakedL1{0};
    uint64_t leakedL2{0};
    uint64_t leakedL3{0};
    uint64_t leakedL4{0};
    uint64_t leakedL5{0};
    uint64_t maskedVaultL2{0};
    uint64_t maskedVaultL3{0};
    uint64_t maskedVaultL4{0};

    uint64_t totalLeaked() const noexcept {
        return leakedL1 + leakedL2 + leakedL3 + leakedL4 + leakedL5;
    }
};

struct RowBlindStatus {
    bool l1{false};
    bool l2{false};
    bool l3{false};
    bool l4{false};
    bool l5{false};
    bool any() const noexcept { return l1 || l2 || l3 || l4 || l5; }
};

RowBlindStatus auditDataRowBlinding(
    const S227Row& r,
    bool isTier2RawPhys,
    const std::unordered_map<int, PreVetoGmRunOffset>* preVetoGmOffsets = nullptr,
    bool allowCalibFallback = true,
    bool isMcStream = false) noexcept {
    RowBlindStatus st{};
    if (isMcStream) return st;
    // Fail-closed: a Data stream row MUST NEVER carry kFlagIsMc!
    if ((r.flags_s227 & kFlagIsMc) != 0u) {
        st.l5 = true;
        return st;
    }

    const double pz0d = static_cast<double>(r.pz0_gev);
    const double ndofd = static_cast<double>(r.ndof);
    const double chi2d = static_cast<double>(r.chi2_ndf);
    const double rMaxd = static_cast<double>(r.r_max);
    const double rIftd = static_cast<double>(r.r_ift);
    const double rVnd = static_cast<double>(r.r_vn);
    const double thetad = static_cast<double>(r.theta_mrad);
    const double dt0d = static_cast<double>(r.dt0);
    const double dt1d = static_cast<double>(r.dt1);
    const double dt0Npd = static_cast<double>(r.dt0_nops23);
    const double dt1Npd = static_cast<double>(r.dt1_nops23);
    const double rawDeld = static_cast<double>(r.raw_delay_max);

    // L5: Region bounds
    if (r.region_s227 == REG_CR_ULTRALOWPZ &&
        !(std::isfinite(pz0d) && pz0d >= 12.0 && pz0d <= 40.0)) {
        st.l5 = true;
    }
    if ((r.region_s227 == REG_CR_LOWPZ || r.region_s227 == REG_CR_LOWPZ_OUTER ||
         r.region_s227 == REG_CR_LOWPZ_EDGE) &&
        !(std::isfinite(pz0d) && pz0d < 100.0)) {
        st.l5 = true;
    }

    // Non-colliding & cosmic rows are exempt from L1–L4 STRICTLY via dist_coll != 0 (never trust region_s227 alone!)
    if (r.dist_coll != 0) return st;

    const bool hasRed = (r.flags_s227 & kFlagHasRed) != 0u;
    const bool downValid = (r.flags_s227 & kFlagDownValid) != 0u;
    const bool downNoPsValid = ((r.flags_s227 & kFlagDownNoPs23Valid) != 0u) &&
                               ((r.flags_s227 & kFlagBlindedNoPs23) == 0u);
    const bool hasCalTime = ((r.flags_s227 & kFlagHasCalibratedTime) != 0u) || (!allowCalibFallback);
    const float q0RedChk = hasRed
        ? ((!std::isfinite(r.q0_red) || r.q0_red <= -50000.0f) ? kNaNF : r.q0_red) : -1.0f;
    const float q1RedChk = hasRed
        ? ((!std::isfinite(r.q1_red) || r.q1_red <= -50000.0f) ? kNaNF : r.q1_red) : -1.0f;
    const bool vn0Valid = (r.flags_s227 & kFlagVn0Valid) != 0u;
    const bool vn1Valid = (r.flags_s227 & kFlagVn1Valid) != 0u;
    const bool effVn0Valid = vn0Valid && std::isfinite(r.q0_raw) &&
                             (!hasRed || std::isfinite(q0RedChk));
    const bool effVn1Valid = vn1Valid && std::isfinite(r.q1_raw) &&
                             (!hasRed || std::isfinite(q1RedChk));

    TimingBlinding::EventKinematicsAndVeto evRed{};
    evRed.isMC = false;
    evRed.distanceToCollidingBCID = 0;
    evRed.longTracks = 1;
    evRed.veto20Charge = r.v20_q;
    evRed.veto21Charge = r.v21_q;
    evRed.leadYatTrig = 0.0;
    evRed.timingChargeTop = r.tim_q_match;
    evRed.timingChargeBottom = 0.0f;
    evRed.preshower0Charge = r.ps0_q;
    evRed.preshower1Charge = r.ps1_q;
    evRed.preshower0ChargeEff = r.ps0_q_maxraw;
    evRed.preshower1ChargeEff = r.ps1_q_maxraw;
    evRed.leadPz0GeV = pz0d;
    evRed.leadNLayers = static_cast<uint32_t>(r.n_layers);
    evRed.leadNDoF = ndofd;
    evRed.leadChi2NDF = chi2d;
    evRed.leadRMax = rMaxd;
    evRed.leadRIFT = rIftd;
    evRed.leadRVetoNu = rVnd;
    evRed.leadThetaMrad = thetad;
    evRed.vetoNu0RawCharge = r.q0_raw;
    evRed.vetoNu1RawCharge = r.q1_raw;
    evRed.vetoNu0ReducedCharge = q0RedChk;
    evRed.vetoNu1ReducedCharge = q1RedChk;

    TimingBlinding::EventKinematicsAndVeto evNoRed = evRed;
    evNoRed.vetoNu0ReducedCharge = -1.0f;
    evNoRed.vetoNu1ReducedCharge = -1.0f;

    const bool inKinSr = TimingBlinding::isKinematicSignalRegion(evRed) ||
                         (r.region_s227 == REG_KIN_SR) ||
                         ((r.flags_s227 & kFlagPassKinSrNom) != 0u);

    // L1: Frozen v2.0-stage219-strict (WithPS23 || NoPS23, red || noRed, calibrated || rawDelayMax)
    const bool useCal = hasCalTime;
    if (useCal) {
        const bool bWith =
            TimingBlinding::isBlindedSRZoneB(evRed, true, downValid, effVn0Valid, dt0d, effVn1Valid, dt1d) ||
            TimingBlinding::isBlindedSRZoneB(evNoRed, true, downValid, effVn0Valid, dt0d, effVn1Valid, dt1d);
        const bool bNoPs =
            TimingBlinding::isBlindedSRZoneB(evRed, true, downNoPsValid, effVn0Valid, dt0Npd, effVn1Valid, dt1Npd) ||
            TimingBlinding::isBlindedSRZoneB(evNoRed, true, downNoPsValid, effVn0Valid, dt0Npd, effVn1Valid, dt1Npd);
        st.l1 = bWith || bNoPs || ((r.flags_s227 & kFlagBlindedNoPs23) != 0u && inKinSr);
    } else {
        st.l1 = TimingBlinding::isBlindedSRZoneB(evRed, false, false, false, kNaN, false, kNaN, rawDeld) ||
                TimingBlinding::isBlindedSRZoneB(evNoRed, false, false, false, kNaN, false, kNaN, rawDeld);
    }

    if (!st.l1 && inKinSr) {
        const bool act0 = TimingBlinding::isVetoNuZoneBActive(r.q0_raw, q0RedChk) ||
                          TimingBlinding::isVetoNuZoneBActive(r.q0_raw, -1.0f);
        const bool act1 = TimingBlinding::isVetoNuZoneBActive(r.q1_raw, q1RedChk) ||
                          TimingBlinding::isVetoNuZoneBActive(r.q1_raw, -1.0f);
        if (act0 || act1) {
            if (useCal) {
                if (!downValid || !downNoPsValid) st.l1 = true;
                if (act0 && (!effVn0Valid || !std::isfinite(dt0d) || dt0d > 1.5 ||
                             !std::isfinite(dt0Npd) || dt0Npd > 1.5)) st.l1 = true;
                if (act1 && (!effVn1Valid || !std::isfinite(dt1d) || dt1d > 1.5 ||
                             !std::isfinite(dt1Npd) || dt1Npd > 1.5)) st.l1 = true;
            } else if (!std::isfinite(rawDeld) || rawDeld > 0.5) {
                st.l1 = true;
            }
        }
    }

    // L2: Kin-SR_nom [9.6, 30) pC delayed
    if (inKinSr) {
        const bool q0Band = !std::isfinite(r.q0_raw) || (r.q0_raw >= 9.6f && r.q0_raw < 30.0f) ||
                            (hasRed && (!std::isfinite(q0RedChk) || (q0RedChk >= 9.6f && q0RedChk < 30.0f)));
        const bool q1Band = !std::isfinite(r.q1_raw) || (r.q1_raw >= 9.6f && r.q1_raw < 30.0f) ||
                            (hasRed && (!std::isfinite(q1RedChk) || (q1RedChk >= 9.6f && q1RedChk < 30.0f)));
        if (q0Band || q1Band) {
            if (useCal) {
                const bool bad0 = q0Band && (!effVn0Valid || !std::isfinite(dt0d) || dt0d > 1.5 ||
                                             !std::isfinite(dt0Npd) || dt0Npd > 1.5);
                const bool bad1 = q1Band && (!effVn1Valid || !std::isfinite(dt1d) || dt1d > 1.5 ||
                                             !std::isfinite(dt1Npd) || dt1Npd > 1.5);
                if (!downValid || !downNoPsValid || bad0 || bad1) st.l2 = true;
            } else if (!std::isfinite(rawDeld) || rawDeld > 0.5) {
                st.l2 = true;
            }
        }
    }

    const bool finKin = std::isfinite(pz0d) && std::isfinite(ndofd) &&
                        std::isfinite(chi2d) && std::isfinite(rMaxd) &&
                        std::isfinite(rIftd) && std::isfinite(rVnd) && std::isfinite(thetad);
    const bool inEmax = finKin &&
        (pz0d > 100.0) && (r.n_layers >= 7u) && (ndofd >= 9.0) && (chi2d < 15.0) &&
        (rMaxd < 125.0) && (rIftd < 118.0) && (rVnd < 120.0) && (thetad < 45.0);
    const bool inAProm = inEmax && !inKinSr;
    const bool inEAtlas = finKin &&
        (pz0d >= 45.0) && (r.n_layers >= 6u) && (ndofd >= 6.0) && (chi2d < 20.0) &&
        (rMaxd < 165.0) && (rIftd < 155.0) && (rVnd < 165.0) && (thetad < 85.0);

    // Independently recompute W1..W5 from raw columns + preVetoGmOffsets (NEVER blindly trust kFlagIsW*!)
    bool isW1 = false;
    bool isW2 = false;
    if (useCal) {
        const bool qRaw30 = std::isfinite(r.q0_raw) && r.q0_raw >= 30.0f &&
                            std::isfinite(r.q1_raw) && r.q1_raw >= 30.0f;
        const bool qRed30 = !hasRed ||
            (std::isfinite(q0RedChk) && q0RedChk >= 30.0f &&
             std::isfinite(q1RedChk) && q1RedChk >= 30.0f);
        const bool fitsBoth = downValid && downNoPsValid && vn0Valid && vn1Valid &&
            std::isfinite(dt0d) && std::isfinite(dt1d) &&
            std::isfinite(dt0Npd) && std::isfinite(dt1Npd) &&
            dt0d <= 1.5 && dt1d <= 1.5 &&
            dt0Npd <= 1.5 && dt1Npd <= 1.5;
        isW1 = qRaw30 && qRed30 && fitsBoth;

        const bool anyQRaw30 = (std::isfinite(r.q0_raw) && r.q0_raw >= 30.0f) ||
                               (std::isfinite(r.q1_raw) && r.q1_raw >= 30.0f);
        isW2 = anyQRaw30 && downValid && downNoPsValid && vn0Valid && vn1Valid &&
            std::isfinite(dt0d) && std::isfinite(dt1d) &&
            std::isfinite(dt0Npd) && std::isfinite(dt1Npd) &&
            (std::min(dt0d, dt1d) < -1.8) && (std::max(dt0d, dt1d) <= 1.5) &&
            (std::max(dt0Npd, dt1Npd) <= 1.5);
    } else {
        isW1 = std::isfinite(r.q0_raw) && r.q0_raw >= 40.0f &&
               std::isfinite(r.q1_raw) && r.q1_raw >= 40.0f &&
               std::isfinite(rawDeld) && rawDeld <= 0.5;
        isW2 = false;
    }

    bool isW3 = false;
    const bool vetoGmAct = (r.flags_s227 & kFlagVetoGmActive) != 0u;
    const bool deadVnHv = (r.flags_s227 & kFlagDeadVnHv) != 0u;
    if (vetoGmAct && !deadVnHv && preVetoGmOffsets != nullptr) {
        auto itGm = preVetoGmOffsets->find(r.run);
        if (itGm != preVetoGmOffsets->end()) {
            const auto& off = itGm->second;
            const bool gm0Ok = off.valid0 && std::isfinite(r.gm0_q_raw) && r.gm0_q_raw >= 30.0f &&
                std::isfinite(r.gm0_dt_raw) && std::abs(static_cast<double>(r.gm0_dt_raw) - off.t0_0) < 4.5;
            const bool gm1Ok = off.valid1 && std::isfinite(r.gm1_q_raw) && r.gm1_q_raw >= 30.0f &&
                std::isfinite(r.gm1_dt_raw) && std::abs(static_cast<double>(r.gm1_dt_raw) - off.t0_1) < 4.5;
            isW3 = gm0Ok || gm1Ok;
        }
    }

    bool isW4 = false;
    if (!inKinSr && !inAProm && useCal && downValid) {
        const bool tag0 = std::isfinite(r.q0_raw) && r.q0_raw >= 60.0f &&
            vn0Valid && std::isfinite(dt0d) && std::abs(dt0d) <= 1.2 &&
            std::isfinite(r.q1_raw) && r.q1_raw < 30.0f;
        const bool tag1 = std::isfinite(r.q1_raw) && r.q1_raw >= 60.0f &&
            vn1Valid && std::isfinite(dt1d) && std::abs(dt1d) <= 1.2 &&
            std::isfinite(r.q0_raw) && r.q0_raw < 30.0f;
        isW4 = (tag0 != tag1);
    }

    bool isW5 = false;
    if (finKin) {
        const bool hasVetoGm = (r.flags_s227 & kFlagHasVetoGm) != 0u;
        const bool crGeomFar = (pz0d > 100.0) &&
            (rVnd < 120.0 && rMaxd < 135.0 && rIftd < 135.0 && thetad < 55.0) &&
            (rMaxd >= 125.0 || rIftd >= 118.0 || thetad >= 45.0);
        const bool crEdgeVn = (pz0d > 100.0) &&
            ((rVnd >= 120.0 && rMaxd < 95.0 && rIftd < 95.0 && thetad < 25.0) ||
             (rVnd > 120.0 && thetad > 25.0));
        const bool crHaloVn = (pz0d > 100.0) && hasVetoGm &&
            (rVnd >= 120.0 && rVnd < 280.0 && rMaxd < 135.0 && rIftd < 135.0 && thetad < 55.0);
        const bool crUltraLowPz = (pz0d >= 12.0 && pz0d <= 40.0);
        const bool isVaultLowPzReg = (r.region_s227 == REG_CR_LOWPZ ||
            r.region_s227 == REG_CR_LOWPZ_OUTER || r.region_s227 == REG_CR_LOWPZ_EDGE);
        const bool vaultV5LowPz = (!isTier2RawPhys && isVaultLowPzReg &&
            pz0d >= 25.0 && pz0d < 100.0);
        isW5 = crGeomFar || crEdgeVn || crHaloVn || crUltraLowPz || vaultV5LowPz;
    }

    // L3: A_prom non-W1
    if (inAProm && !isW1) st.l3 = true;

    // L4: Tier-2A/2B 2025-26 (or unknown period_id >= 5, fail-closed!) Kin-SR Zone A,
    //     dead-zone (40, 45), [45, 100] non-W1..W4, and A_atlas_new non-whitelisted
    if (isTier2RawPhys && inKinSr && (r.period_id >= 5) && !isW1 && !isW2) {
        st.l4 = true;
    }
    if (isTier2RawPhys && std::isfinite(pz0d) && pz0d > 40.0 && pz0d < 45.0) {
        if (!(isW1 || isW2 || isW3 || isW4)) st.l4 = true;
    }
    if (inEAtlas && !inKinSr && !inAProm) {
        if (isTier2RawPhys) {
            const bool allowW5 = (std::isfinite(pz0d) && pz0d > 100.0) && isW5;
            if (!(isW1 || isW2 || isW3 || isW4 || allowW5)) st.l4 = true;
        } else {
            if (!(isW1 || isW2 || isW3 || isW4 || isW5)) st.l4 = true;
        }
    }

    return st;
}

int runSelfTestBlinding() {
    std::unordered_map<int, PreVetoGmRunOffset> synOff;
    synOff[20170] = PreVetoGmRunOffset{true, 2.0, true, 2.0};

    auto makeBase = []() {
        S227Row r{};
        r.run = 20170;
        r.period_id = 6;
        r.region_s227 = REG_KIN_SR;
        r.dist_coll = 0;
        r.flags_s227 = kFlagIsColl | kFlagHasRed | kFlagDownValid | kFlagDownNoPs23Valid |
                       kFlagVn0Valid | kFlagVn1Valid | kFlagPromptBothFits | kFlagIsW1Prompt2H |
                       kFlagPassDownScintNom | kFlagPassKinSrNom | kFlagInEmax | kFlagInEAtlas |
                       kFlagHasCalibratedTime;
        r.v20_q = 80.0f; r.v21_q = 80.0f;
        r.tim_q_match = 80.0f;
        r.ps0_q = 10.0f; r.ps1_q = 10.0f;
        r.ps0_q_maxraw = 10.0f; r.ps1_q_maxraw = 10.0f;
        r.pz0_gev = 150.0f; r.n_layers = 8; r.ndof = 12.0f; r.chi2_ndf = 2.0f;
        r.r_max = 50.0f; r.r_ift = 50.0f; r.r_vn = 50.0f; r.theta_mrad = 10.0f;
        r.q0_raw = 80.0f; r.q1_raw = 80.0f;
        r.q0_red = 80.0f; r.q1_red = 80.0f;
        r.dt0 = 0.2f; r.dt1 = 0.2f;
        r.dt0_nops23 = 0.2f; r.dt1_nops23 = 0.2f;
        r.raw_delay_max = 0.1f;
        return r;
    };

    int nFail = 0;
    auto check = [&](int idx, const char* desc, bool got, bool exp) {
        const bool ok = (got == exp);
        std::cout << "[soa-self-test-blinding] Case " << idx << " (" << desc << "): "
                  << (ok ? "PASS" : "FAIL") << "\n";
        if (!ok) ++nFail;
    };

    { auto r = makeBase(); r.q0_raw = 45.0f; r.q0_red = 45.0f; r.dt0 = 1.51f; r.dt0_nops23 = 1.51f;
      check(1, "L1 q0_raw=45 dt0=+1.51", auditDataRowBlinding(r, true, &synOff).l1, true); }
    { auto r = makeBase(); r.q0_raw = 10.0f; r.q0_red = 31.0f; r.dt0 = 2.0f; r.dt0_nops23 = 2.0f;
      check(2, "L1 q0_raw=10 q0_red=31 dt0=+2.0", auditDataRowBlinding(r, true, &synOff).l1, true); }
    { auto r = makeBase(); r.q0_raw = kNaNF; r.dt0 = 0.0f; r.dt0_nops23 = 0.0f;
      check(3, "L1 q0_raw=NaN dt0=0.0", auditDataRowBlinding(r, true, &synOff).l1, true); }
    { auto r = makeBase(); r.dt0 = 0.2f; r.dt0_nops23 = 1.8f;
      check(4, "L1 dt0=+0.2 dt0_nops23=+1.8", auditDataRowBlinding(r, true, &synOff).l1, true); }
    { auto r = makeBase(); r.region_s227 = REG_NONE; r.flags_s227 &= ~kFlagPassKinSrNom;
      r.ps0_q = 2.4f; r.ps0_q_maxraw = 3.0f; r.q0_raw = 50.0f; r.q0_red = 50.0f; r.dt0 = 2.0f; r.dt0_nops23 = 2.0f;
      check(5, "L1 ps0_eff=2.4 ps0_maxraw=3.0 dt0=+2.0", auditDataRowBlinding(r, true, &synOff).l1, true); }
    { auto r = makeBase(); r.flags_s227 &= ~(kFlagHasCalibratedTime | kFlagDownValid | kFlagDownNoPs23Valid | kFlagVn0Valid | kFlagVn1Valid);
      r.dt0 = kNaNF; r.dt1 = kNaNF; r.q0_raw = 50.0f; r.raw_delay_max = 0.51f;
      check(6, "L1 uncalibrated rawDelayMax=+0.51", auditDataRowBlinding(r, true, &synOff).l1, true); }
    { auto r = makeBase(); r.flags_s227 &= ~(kFlagHasRed | kFlagIsW1Prompt2H);
      r.q0_raw = 9.7f; r.q1_raw = 1.0f; r.q0_red = -1.0f; r.q1_red = -1.0f; r.dt0 = 1.6f; r.dt0_nops23 = 1.6f;
      check(7, "L2 Kin-SR q0_raw=9.7 dt0=+1.6", auditDataRowBlinding(r, true, &synOff).l2, true); }
    { auto r = makeBase(); r.region_s227 = REG_CR_GEOM_OUTER;
      r.flags_s227 &= ~(kFlagPassKinSrNom | kFlagIsW1Prompt2H);
      r.r_max = 110.0f; r.q0_raw = 1.0f; r.q1_raw = 1.0f; r.q0_red = 1.0f; r.q1_red = 1.0f;
      check(8, "L3 A_prom r_max=110 Zone A", auditDataRowBlinding(r, true, &synOff).l3, true); }
    { auto r = makeBase(); r.region_s227 = REG_NONE;
      r.flags_s227 &= ~(kFlagPassKinSrNom | kFlagInEmax | kFlagIsW1Prompt2H | kFlagIsW3VetoGmPrompt);
      r.r_max = 150.0f; r.q0_raw = 0.0f; r.q1_raw = 0.0f;
      check(9, "L4 A_atlas_new r_max=150 VetoGm off", auditDataRowBlinding(r, true, &synOff).l4, true); }
    { auto r = makeBase(); r.region_s227 = REG_NONE;
      r.flags_s227 &= ~(kFlagPassKinSrNom | kFlagInEmax | kFlagIsW1Prompt2H);
      r.flags_s227 |= (kFlagVetoGmActive | kFlagIsW3VetoGmPrompt); // forged W3 flag MUST be caught by raw recomputation!
      r.r_max = 150.0f; r.q0_raw = 0.0f; r.q1_raw = 0.0f;
      r.gm0_q_raw = 80.0f; r.gm0_dt_raw = 40.0f; // dtCal = 40 - 2 = +38 ns late!
      check(10, "L4 A_atlas_new VetoGm +38 ns late (ignores forged W3)", auditDataRowBlinding(r, true, &synOff).l4, true); }
    { auto r = makeBase(); r.region_s227 = REG_NONE;
      r.flags_s227 &= ~(kFlagPassKinSrNom | kFlagInEmax | kFlagIsW1Prompt2H);
      r.pz0_gev = 50.0f; r.r_max = 80.0f; r.q0_raw = 1.0f; r.q1_raw = 1.0f;
      check(11, "L4 pz0=50 Zone A Tier-2", auditDataRowBlinding(r, true, &synOff).l4, true); }
    { auto r1 = makeBase(); r1.region_s227 = REG_CR_ULTRALOWPZ; r1.pz0_gev = 40.5f;
      auto r2 = makeBase(); r2.region_s227 = REG_CR_LOWPZ; r2.pz0_gev = 100.01f;
      check(12, "L5 REG_CR_ULTRALOWPZ(40.5) & REG_CR_LOWPZ(100.01)",
            auditDataRowBlinding(r1, true, &synOff).l5 && auditDataRowBlinding(r2, true, &synOff).l5, true); }

    // 3 Negative Controls (NC1 passes isMcStream=true; forged kFlagIsMc in Data stream is verified blocked!)
    { auto r = makeBase(); r.flags_s227 |= kFlagIsMc; r.dt0 = 5.0f; r.dt0_nops23 = 5.0f;
      check(13, "NC1 isMC=true (MC stream) & fail-closed on Data stream",
            (!auditDataRowBlinding(r, true, &synOff, true, true).any()) &&
            auditDataRowBlinding(r, true, &synOff, true, false).l5, true); }
    { auto r = makeBase(); r.dist_coll = 5; r.dt0 = 5.0f; r.dt0_nops23 = 5.0f;
      check(14, "NC2 NonColl dist_coll=5", auditDataRowBlinding(r, true, &synOff).any(), false); }
    { auto r = makeBase(); r.dt0 = 0.3f; r.dt1 = 0.2f; r.dt0_nops23 = 0.3f; r.dt1_nops23 = 0.2f;
      check(15, "NC3 Prompt-2H dt=+0.3", auditDataRowBlinding(r, true, &synOff).any(), false); }

    // 5 R2 hardening regressions
    { auto r = makeBase(); r.flags_s227 &= ~(kFlagDownValid | kFlagDownNoPs23Valid); r.dt0 = kNaNF; r.dt1 = kNaNF; r.raw_delay_max = 0.1f;
      check(16, "R2 L1 calibrated downValid=false does NOT flip to uncal", auditDataRowBlinding(r, true, &synOff).l1, true); }
    { auto r = makeBase(); r.region_s227 = REG_NONE; r.flags_s227 &= ~(kFlagPassKinSrNom | kFlagInEmax | kFlagIsW1Prompt2H);
      r.pz0_gev = 42.5f; r.r_max = 80.0f; r.q0_raw = 1.0f; r.q1_raw = 1.0f; r.q0_red = 1.0f; r.q1_red = 1.0f;
      check(17, "R2 L4 Tier-2 dead-zone pz0=42.5", auditDataRowBlinding(r, true, &synOff).l4, true); }
    { auto r = makeBase(); r.region_s227 = REG_NONE; r.flags_s227 &= ~(kFlagPassKinSrNom | kFlagInEmax | kFlagIsW1Prompt2H);
      r.pz0_gev = 45.0f; r.r_max = 80.0f; r.q0_raw = 1.0f; r.q1_raw = 1.0f; r.q0_red = 1.0f; r.q1_red = 1.0f;
      check(18, "R2 L4 boundary pz0=45.0", auditDataRowBlinding(r, true, &synOff).l4, true); }
    { auto r = makeBase(); r.period_id = 255; r.q0_raw = 1.0f; r.q1_raw = 1.0f; r.q0_red = 1.0f; r.q1_red = 1.0f;
      check(19, "R2 L4 unknown period_id=255 fail-closed", auditDataRowBlinding(r, true, &synOff).l4, true); }
    { auto r = makeBase(); r.q0_raw = 1.0f; r.q1_raw = 1.0f; r.q0_red = 1.0f; r.q1_red = 1.0f;
      r.dt0 = -3.0f; r.dt1 = 0.2f; r.dt0_nops23 = -3.0f; r.dt1_nops23 = 0.2f;
      r.flags_s227 |= kFlagIsW2NegMirror; // forged W2 without q>=30!
      check(20, "R2 L4 W2 requires q>=30 (ignores forged W2)", auditDataRowBlinding(r, true, &synOff).l4, true); }

    std::cout << "[soa-self-test-blinding] Summary: " << (20 - nFail) << "/20 passed.\n";
    return (nFail == 0) ? 0 : 2;
}

// ── Type-Erased 64B-Aligned SoA Column ────────────────────────────────────────
struct SoaColBase {
    std::string name;
    std::string dtype;
    size_t elemSize{0};
    virtual ~SoaColBase() = default;
    virtual void reserve(size_t n) = 0;
    virtual void push() = 0;
    virtual size_t size() const = 0;
    virtual const void* data() const = 0;
    virtual void bind(TTree* t) = 0;
};

template <typename T>
struct SoaCol final : public SoaColBase {
    T* slot{nullptr};
    std::vector<T> buf;
    SoaCol(std::string n, std::string dt, T* p) : slot(p) {
        name = std::move(n);
        dtype = std::move(dt);
        elemSize = sizeof(T);
    }
    void reserve(size_t n) override { buf.reserve(n); }
    void push() override { buf.push_back(*slot); }
    size_t size() const override { return buf.size(); }
    const void* data() const override { return buf.empty() ? nullptr : buf.data(); }
    void bind(TTree* t) override {
        if (!t->GetBranch(name.c_str())) {
            throw std::runtime_error("Missing required branch in s227_events: " + name);
        }
        t->SetBranchStatus(name.c_str(), 1);
        const Int_t rc = t->SetBranchAddress(name.c_str(), slot);
        if (rc < 0) throw std::runtime_error("SetBranchAddress failed for " + name);
    }
};

std::vector<std::unique_ptr<SoaColBase>> buildS227Columns(S227Row& r, bool isMc) {
    std::vector<std::unique_ptr<SoaColBase>> cols;
    cols.reserve(isMc ? 78 : 62);

    auto aI32 = [&](const char* n, Int_t* p)     { cols.push_back(std::make_unique<SoaCol<Int_t>>(n, "<i4", p)); };
    auto aU32 = [&](const char* n, UInt_t* p)    { cols.push_back(std::make_unique<SoaCol<UInt_t>>(n, "<u4", p)); };
    auto aU64 = [&](const char* n, ULong64_t* p) { cols.push_back(std::make_unique<SoaCol<ULong64_t>>(n, "<u8", p)); };
    auto aI16 = [&](const char* n, Short_t* p)   { cols.push_back(std::make_unique<SoaCol<Short_t>>(n, "<i2", p)); };
    auto aI8  = [&](const char* n, Char_t* p)    { cols.push_back(std::make_unique<SoaCol<Char_t>>(n, "|i1", p)); };
    auto aU8  = [&](const char* n, UChar_t* p)   { cols.push_back(std::make_unique<SoaCol<UChar_t>>(n, "|u1", p)); };
    auto aF32 = [&](const char* n, Float_t* p)   { cols.push_back(std::make_unique<SoaCol<Float_t>>(n, "<f4", p)); };
    auto aF64 = [&](const char* n, Double_t* p)  { cols.push_back(std::make_unique<SoaCol<Double_t>>(n, "<f8", p)); };

    // Identity/Meta (8)
    aI32("run", &r.run);
    aU64("event_id", &r.event_id);
    aU8("period_id", &r.period_id);
    aU8("region_s227", &r.region_s227);
    aU8("source_id", &r.source_id);
    aU32("flags_s227", &r.flags_s227);
    aI16("dist_coll", &r.dist_coll);
    aI16("dist_unp_min", &r.dist_unp_min);

    // Weights (2)
    aF64("weight", &r.weight);
    aF64("weight_raw", &r.weight_raw);

    // VetoNu (10)
    aF32("q0_raw", &r.q0_raw);
    aF32("q1_raw", &r.q1_raw);
    aF32("q0_red", &r.q0_red);
    aF32("q1_red", &r.q1_red);
    aF32("dt0", &r.dt0);
    aF32("dt1", &r.dt1);
    aF32("dt0_nops23", &r.dt0_nops23);
    aF32("dt1_nops23", &r.dt1_nops23);
    aF32("raw_delay_max", &r.raw_delay_max);
    aU8("vn_status", &r.vn_status);

    // VetoGm (4)
    aF32("gm0_q_raw", &r.gm0_q_raw);
    aF32("gm1_q_raw", &r.gm1_q_raw);
    aF32("gm0_dt_raw", &r.gm0_dt_raw);
    aF32("gm1_dt_raw", &r.gm1_dt_raw);

    // Downstream Scint & Calo (13)
    aF32("v10_q_raw", &r.v10_q_raw);
    aF32("v11_q_raw", &r.v11_q_raw);
    aF32("v20_q", &r.v20_q);
    aF32("v21_q", &r.v21_q);
    aF32("tim_q_match", &r.tim_q_match);
    aF32("dy_tim_mm", &r.dy_tim_mm);
    aF32("ps0_q", &r.ps0_q);
    aF32("ps1_q", &r.ps1_q);
    aF32("ps0_q_maxraw", &r.ps0_q_maxraw);
    aF32("ps1_q_maxraw", &r.ps1_q_maxraw);
    aF32("ps2_q_raw", &r.ps2_q_raw);
    aF32("ps3_q_raw", &r.ps3_q_raw);
    aF32("calo_q_sum", &r.calo_q_sum);

    // Muon / Calo / Cluster / TOF (6)
    aF32("mu0_q_raw", &r.mu0_q_raw);
    aF32("mu1_q_raw", &r.mu1_q_raw);
    aF32("calo_e_em_gev", &r.calo_e_em_gev);
    aI16("n_clusters0", &r.n_clusters0);
    aU8("in_station0", &r.in_station0);
    aF32("dt_tof_ps_v2", &r.dt_tof_ps_v2);

    // Lead Track Kinematics & Geometry (19)
    aF32("p0_gev", &r.p0_gev);
    aF32("pz0_gev", &r.pz0_gev);
    aF32("px0_gev", &r.px0_gev);
    aF32("py0_gev", &r.py0_gev);
    aI8("charge", &r.charge);
    aU8("n_layers", &r.n_layers);
    aF32("ndof", &r.ndof);
    aF32("chi2_ndf", &r.chi2_ndf);
    aF32("theta_mrad", &r.theta_mrad);
    aF32("r_max", &r.r_max);
    aF32("r_ift", &r.r_ift);
    aF32("x_ift", &r.x_ift);
    aF32("y_ift", &r.y_ift);
    aF32("r_vn", &r.r_vn);
    aF32("x_vn", &r.x_vn);
    aF32("y_vn", &r.y_vn);
    aF32("x_v1", &r.x_v1);
    aF32("y_v1", &r.y_v1);
    aF32("y_nu_reco", &r.y_nu_reco);

    if (isMc) {
        aI32("truth_pdg", &r.truth_pdg);
        aI32("truth_nu_pdg", &r.truth_nu_pdg);
        aF32("truth_e_gev", &r.truth_e_gev);
        aF32("truth_px_gev", &r.truth_px_gev);
        aF32("truth_py_gev", &r.truth_py_gev);
        aF32("truth_pz_gev", &r.truth_pz_gev);
        aF32("truth_vx_mm", &r.truth_vx_mm);
        aF32("truth_vy_mm", &r.truth_vy_mm);
        aF32("truth_vz_mm", &r.truth_vz_mm);
        aF32("truth_mu_p_gev", &r.truth_mu_p_gev);
        aU8("truth_is_cc", &r.truth_is_cc);
        aU8("truth_is_fid", &r.truth_is_fid);
        aU8("genie_class", &r.genie_class);
        aU8("stratum_id", &r.stratum_id);
        aF64("w_gen", &r.w_gen);
        aF64("q_proposal", &r.q_proposal);
    }
    return cols;
}

// ── Streaming C++ Parser for 2025 & 2023 FLUKA `fort.30` 5D Generator Tensors ──
struct Fort30Tensor5D {
    // Shape: (2 [mu-, mu+], 12 [x], 12 [y], 10 [tx], 10 [ty], 12 [ln_p])
    static constexpr size_t kQ = 2, kX = 12, kY = 12, kTx = 10, kTy = 10, kP = 12;
    static constexpr size_t kTotal = kQ * kX * kY * kTx * kTy * kP;
    std::vector<double> sumW;
    std::vector<double> sumW2;
    uint64_t nLines{0};
    uint64_t nMuons{0};
    uint64_t nMuonsInAcc{0};
    uint64_t nDistinctRuns{0};
    long maxEvtInRun{0};
    double nPrimaries{0.0};
    double wSumMuMinus{0.0};
    double wSumMuPlus{0.0};
    double wSumInAccRaw{0.0};
    double wSumInAccPerPrim{0.0};
    double zMeanCm{0.0};
    double zTargetCm{48000.0};

    static std::vector<double> linEdges(size_t n, double lo, double hi) {
        std::vector<double> e(n + 1);
        const double step = (hi - lo) / static_cast<double>(n);
        for (size_t i = 0; i <= n; ++i) e[i] = lo + step * static_cast<double>(i);
        e.back() = hi;
        return e;
    }

    static int binIdx(double v, double lo, double hi, size_t n) noexcept {
        if (!std::isfinite(v) || v < lo || v >= hi) return -1;
        int b = static_cast<int>((v - lo) * static_cast<double>(n) / (hi - lo));
        if (b < 0 || b >= static_cast<int>(n)) return -1;
        return b;
    }

    bool parseFile(const std::string& path, double nPrimariesOverride, bool applyXFlip = true) {
        if (path.empty() || !std::filesystem::exists(path)) return false;
        std::ifstream ifs(path);
        if (!ifs.is_open()) return false;
        sumW.assign(kTotal, 0.0);
        sumW2.assign(kTotal, 0.0);

        constexpr double xLo = -300.0, xHi = 300.0; // mm
        constexpr double yLo = -300.0, yHi = 300.0; // mm
        constexpr double tLo = -0.10, tHi = 0.10;   // rad slopes
        const double lnpLo = std::log(10.0);
        const double lnpHi = std::log(4000.0);

        std::unordered_set<long> seenRuns;
        std::string line;
        double zAcc = 0.0;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            const char* p = line.c_str();
            char* endp = nullptr;
            // Col 1: run, Col 2: evt, Col 3: fluka_id, Col 4: gen
            const long runId = std::strtol(p, &endp, 10); if (endp == p) continue; p = endp;
            const long evtId = std::strtol(p, &endp, 10); if (endp == p) continue; p = endp;
            const long fid = std::strtol(p, &endp, 10); if (endp == p) continue; p = endp;
            std::strtol(p, &endp, 10); if (endp == p) continue; p = endp;
            ++nLines;
            seenRuns.insert(runId);
            if (evtId > maxEvtInRun) maxEvtInRun = evtId;
            if (fid != 10 && fid != 11) continue; // 10=mu+, 11=mu-
            // Col 5: E_kin [GeV], Col 6: weight, Col 7: x[cm], Col 8: y[cm], Col 9: cosX, Col 10: cosY, Col 11: z[cm]
            const double eKin = std::strtod(p, &endp); if (endp == p) continue; p = endp;
            const double w    = std::strtod(p, &endp); if (endp == p) continue; p = endp;
            const double xCm  = std::strtod(p, &endp); if (endp == p) continue; p = endp;
            const double yCm  = std::strtod(p, &endp); if (endp == p) continue; p = endp;
            const double cx   = std::strtod(p, &endp); if (endp == p) continue; p = endp;
            const double cy   = std::strtod(p, &endp); if (endp == p) continue; p = endp;
            const double zCm  = std::strtod(p, &endp); if (endp == p) continue;

            if (!std::isfinite(eKin) || !std::isfinite(w) || w <= 0.0) continue;
            const double cz2 = 1.0 - cx * cx - cy * cy;
            if (cz2 <= 1e-12) continue;
            const double cz = std::sqrt(cz2);
            // Propagate from FLUKA scoring plane (z ~ 448.66 m) through rock to FASER plane (z = 480.0 m)
            // matching FlukaReaderAlg.py (xflip + linear displacement zcorr*cosX + PDG standard rock energy loss)
            const double xF = applyXFlip ? -xCm : xCm;
            const double cxF = applyXFlip ? -cx : cx;
            const double distCm = std::max(0.0, zTargetCm - zCm);
            const double zCorrCm = distCm / cz;
            const double xMm = 10.0 * (xF + zCorrCm * cxF);
            const double yMm = 10.0 * (yCm + zCorrCm * cy);
            const double tx = cxF / cz;
            const double ty = cy / cz;
            // Standard rock (rho = 2.65 g/cm^3): a = 2e-3*2.65 GeV/cm, b = 4e-6*2.65 cm^-1, eps = 500 GeV
            constexpr double kRockB = 1.06e-5;
            constexpr double kRockEps = 500.0;
            const double eKinOut = (distCm > 0.0)
                ? ((eKin + kRockEps) * std::exp(-kRockB * zCorrCm) - kRockEps)
                : eKin;
            if (eKinOut <= 0.0) continue; // stopped in rock before FASER
            constexpr double kMuMassGeV = 0.1056583755;
            const double pGeV = std::sqrt(eKinOut * (eKinOut + 2.0 * kMuMassGeV));
            if (!std::isfinite(pGeV) || pGeV <= 0.0) continue;
            const double lnp = std::log(pGeV);

            const size_t iq = (fid == 10) ? 1u : 0u; // 0=mu-, 1=mu+
            ++nMuons;
            zAcc += zCm;
            if (iq == 0u) wSumMuMinus += w; else wSumMuPlus += w;

            const int ix = binIdx(xMm, xLo, xHi, kX);
            const int iy = binIdx(yMm, yLo, yHi, kY);
            const int itx = binIdx(tx, tLo, tHi, kTx);
            const int ity = binIdx(ty, tLo, tHi, kTy);
            const int ip = binIdx(lnp, lnpLo, lnpHi, kP);
            if (ix < 0 || iy < 0 || itx < 0 || ity < 0 || ip < 0) continue;

            ++nMuonsInAcc;
            wSumInAccRaw += w;
            const size_t idx = (((((iq * kX + static_cast<size_t>(ix)) * kY + static_cast<size_t>(iy))
                                   * kTx + static_cast<size_t>(itx)) * kTy + static_cast<size_t>(ity))
                                  * kP + static_cast<size_t>(ip));
            sumW[idx] += w;
            sumW2[idx] += w * w;
        }
        if (nMuons > 0) zMeanCm = zAcc / static_cast<double>(nMuons);
        nDistinctRuns = seenRuns.size();
        if (nPrimariesOverride > 0.0) {
            nPrimaries = nPrimariesOverride;
        } else {
            // Round maxEvtInRun up to nearest 50,000 primaries/run (live: 500k for 2025, 250k for 2023)
            const double evPerRun = std::max(50000.0, std::ceil(static_cast<double>(maxEvtInRun) / 50000.0) * 50000.0);
            nPrimaries = std::max(1.0, static_cast<double>(nDistinctRuns) * evPerRun);
        }
        // Normalize sumW by 1/N_prim and sumW2 by 1/N_prim^2 (preserves Kish N_eff identically!)
        const double invN = 1.0 / nPrimaries;
        const double invN2 = invN * invN;
        for (size_t i = 0; i < kTotal; ++i) {
            sumW[i] *= invN;
            sumW2[i] *= invN2;
        }
        wSumInAccPerPrim = wSumInAccRaw * invN;
        return true;
    }
};

struct LedgerAccum {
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

struct TruthDenomAccum {
    Int_t run{0};
    std::array<double, 30> boxM12{}, leadM12{}, boxP12{}, leadP12{};
    std::array<double, 24> fidEnu{}, fidPzMu{};
    std::array<double, 20> fidYInel{}, fidRVtx{};
    std::array<double, 30> fidZVtx{};
    std::array<double, 2> fidQMu{};
};

struct CliArgs {
    std::string inputDir{"/tmp/xcheng_s227_cache"};
    std::string outDir{"/tmp/xcheng_s227_cache"};
    std::string manifestPath{"AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"};
    std::string preVetoGmOffsetsPath;
    std::string nhXinRoot{"/eos/experiment/faser/sim/mc22/fluka/neutral_hadrons_xin.root"};
    std::string fort30_2025{"/eos/experiment/faser/gen/MC22/Fluka/ALL_lhc_ir1_coll_2025_1p6mm_xrp_exp001_fort.30"};
    std::string fort30_2023{"/eos/experiment/faser/gen/MC22/Fluka/ALL_lhc_ir1_coll_2023_exp_largescoplane001_fort.30"};
    double fort30_2025_primaries{5.0e8}; // 1,000 runs x 500,000 primaries/run (live-verified!)
    double fort30_2023_primaries{1.0e8}; // 400 runs x 250,000 primaries/run (live-verified!)
    std::vector<std::string> streams{
        "data_vault", "data_vetogm", "data_wide", "cosmic_vault",
        "fluka_v6", "mc_muon_eos", "mc_nh_eos",
        "genie_v7", "genie_down100"
    };
    int64_t maxEvents{-1};
    bool skipFort30{false};
    bool selfTestBlinding{false};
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
        auto needVal = [&](const std::string& f) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + f);
            return argv[++i];
        };
        if (arg == "--self-test-blinding") a.selfTestBlinding = true;
        else if (arg == "--input-dir") a.inputDir = needVal(arg);
        else if (arg == "--out-dir") a.outDir = needVal(arg);
        else if (arg == "--manifest") a.manifestPath = needVal(arg);
        else if (arg == "--pre-vetogm-offsets") a.preVetoGmOffsetsPath = needVal(arg);
        else if (arg == "--nh-xin-root") a.nhXinRoot = needVal(arg);
        else if (arg == "--fort30-2025") a.fort30_2025 = needVal(arg);
        else if (arg == "--fort30-2023") a.fort30_2023 = needVal(arg);
        else if (arg == "--fort30-2025-primaries") a.fort30_2025_primaries = std::stod(needVal(arg));
        else if (arg == "--fort30-2023-primaries") a.fort30_2023_primaries = std::stod(needVal(arg));
        else if (arg == "--streams") a.streams = splitComma(needVal(arg));
        else if (arg == "--max-events") a.maxEvents = std::stoll(needVal(arg));
        else if (arg == "--skip-fort30") a.skipFort30 = true;
        else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: " << argv[0]
                      << " [--self-test-blinding] [--input-dir <dir>] [--out-dir <dir>]"
                      << " [--pre-vetogm-offsets <json>] [--streams <csv>] [--nh-xin-root <file>]"
                      << " [--fort30-2025 <file>] [--fort30-2023 <file>]"
                      << " [--fort30-2025-primaries <N>] [--fort30-2023-primaries <N>] [--skip-fort30]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    return a;
}

bool isMcStream(const std::string& s) noexcept {
    return (s == "fluka_v6" || s == "mc_muon_eos" || s == "mc_nh_eos" ||
            s == "genie_v7" || s == "genie_down100" || s == "mc_pilot");
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::pair<std::string, std::string>> pendingBinRenames;
    std::unique_ptr<NpzWriter> npzPtr;
    auto cleanupTmpOutputs = [&]() noexcept {
        if (npzPtr) npzPtr->abortAndDelete();
        for (const auto& [tmpP, finP] : pendingBinRenames) {
            std::error_code ec;
            std::filesystem::remove(tmpP, ec);
        }
    };
    try {
        const auto tStart = std::chrono::steady_clock::now();
        const CliArgs args = parseArgs(argc, argv);

        if (args.selfTestBlinding) {
            return runSelfTestBlinding();
        }

        TH1::AddDirectory(false);
        std::filesystem::create_directories(args.outDir);

        // Auto-discover pre_vetogm_offsets.json in inputDir / outDir if --pre-vetogm-offsets not passed
        std::string resolvedPreVgPath = args.preVetoGmOffsetsPath;
        if (resolvedPreVgPath.empty()) {
            const auto candIn = std::filesystem::path(args.inputDir) / "pre_vetogm_offsets.json";
            const auto candOut = std::filesystem::path(args.outDir) / "pre_vetogm_offsets.json";
            if (std::filesystem::exists(candIn)) resolvedPreVgPath = candIn.string();
            else if (std::filesystem::exists(candOut)) resolvedPreVgPath = candOut.string();
        }
        const auto preVetoGmOffsets = loadPreVetoGmOffsets(resolvedPreVgPath);

        const std::string npzTmpPath = (std::filesystem::path(args.outDir) / ".tmp_s227_soa_meta.npz").string();
        const std::string npzFinalPath = (std::filesystem::path(args.outDir) / "s227_soa_meta.npz").string();
        npzPtr = std::make_unique<NpzWriter>(npzTmpPath);
        auto& npz = *npzPtr;

        json manifest;
        manifest["schema_version"] = kSchemaVersion;
        manifest["blinding_guard_version"] = kBlindingGuardVersion;
        manifest["zero_reduced_charge_global_enforced"] = true;
        manifest["q_proposal_units"] = "mm^-2 GeV^-1";
        manifest["meta_npz_file"] = "s227_soa_meta.npz";
        manifest["nh_xin_json_file"] = "neutral_hadrons_xin.json";
        manifest["period_id_enum"] = {
            {"0", "2022"}, {"1", "2023"}, {"2", "2024_preCaloNu"}, {"3", "2024_CaloNu"},
            {"4", "2024_postCaloNu"}, {"5", "2025_p0013"}, {"6", "2025_p0014"}, {"7", "2026"}
        };
        manifest["region_s227_enum"] = {
            {"0", "REG_NONE"}, {"1", "REG_KIN_SR"}, {"2", "REG_CR_GEOM_OUTER"},
            {"3", "REG_CR_GEOM_HITHETA"}, {"4", "REG_CR_EDGE_VN"}, {"5", "REG_NONCOLL_B1"},
            {"6", "REG_NONCOLL_UNP"}, {"7", "REG_NONCOLL_EMP"}, {"8", "REG_CR_LOWPZ"},
            {"9", "REG_RELAXED_SR_ONLY"}, {"10", "REG_COSMIC"}, {"11", "REG_CR_LOWPZ_OUTER"},
            {"12", "REG_CR_HALO_VN"}, {"13", "REG_CR_LOWPZ_EDGE"}, {"14", "REG_CR_ULTRALOWPZ"},
            {"15", "REG_VR_OUTER_ATLAS"}, {"16", "REG_ATLAS_WHITELIST"}, {"17", "REG_MC_TRUTH_NO_TRACK"}
        };
        manifest["samples"] = json::object();

        BlindingAuditCounts globalAudit{};
        std::map<std::pair<int32_t, uint8_t>, LedgerAccum> mergedLedgers;
        std::map<std::string, std::map<std::string, std::unique_ptr<TH2D>>> globalV1AccB5;

        // ── Pack every requested stream ────────────────────────────────────────
        for (const auto& stream : args.streams) {
            std::vector<std::string> rootPaths;
            const std::string primaryPath = (std::filesystem::path(args.inputDir) /
                ("s227_ingest_" + stream + ".root")).string();
            if (std::filesystem::exists(primaryPath)) rootPaths.push_back(primaryPath);
            // Automatically join wide SND FLUKA 210007 into `fluka_v6` stream per §3.2
            if (stream == "fluka_v6") {
                const std::string p210007 = (std::filesystem::path(args.inputDir) /
                    "s227_ingest_fluka_210007.root").string();
                if (std::filesystem::exists(p210007)) rootPaths.push_back(p210007);
            }
            if (rootPaths.empty()) {
                std::cout << "[s227_soa_builder] Stream '" << stream << "' input not found (skipping): "
                          << primaryPath << "\n";
                continue;
            }

            const bool isMc = isMcStream(stream);
            const bool isTier2 = (stream == "data_vetogm" || stream == "data_wide");
            if (stream == "data_vetogm" && preVetoGmOffsets.empty()) {
                cleanupTmpOutputs();
                throw std::runtime_error(
                    "BLINDING GATE: packing 'data_vetogm' requires valid non-empty --pre-vetogm-offsets "
                    "(or auto-discovered pre_vetogm_offsets.json in inputDir/outDir) to audit W3 VetoGm-Prompt!");
            }
            S227Row row{};
            auto cols = buildS227Columns(row, isMc);

            BlindingAuditCounts streamAudit{};
            std::set<int32_t> streamUniqueRuns;
            std::map<std::string, std::map<std::string, std::vector<double>>> tomoArrays;
            std::map<std::string, std::vector<size_t>> tomoShapes;
            std::map<int, TruthDenomAccum> truthDenoms;

            for (const auto& rp : rootPaths) {
                std::unique_ptr<TFile> tf(TFile::Open(rp.c_str(), "READ"));
                if (!tf || tf->IsZombie()) {
                    cleanupTmpOutputs();
                    throw std::runtime_error("Cannot open ingest ROOT file: " + rp);
                }

                // 1) Events tree
                if (auto* tEv = tf->Get<TTree>("s227_events")) {
                    const Long64_t nEnt = tEv->GetEntries();
                    const Long64_t nLim = (args.maxEvents > 0 && nEnt > args.maxEvents) ? args.maxEvents : nEnt;
                    tEv->SetBranchStatus("*", 0);
                    for (auto& c : cols) {
                        c->bind(tEv);
                        c->reserve(c->size() + static_cast<size_t>(std::max<Long64_t>(0, nLim)));
                    }

                    for (Long64_t i = 0; i < nLim; ++i) {
                        if (tEv->GetEntry(i) <= 0) continue;
                        if (!isMc) {
                            const auto bs = auditDataRowBlinding(
                                row, isTier2, preVetoGmOffsets.empty() ? nullptr : &preVetoGmOffsets);
                            if (bs.l1) ++streamAudit.leakedL1;
                            if (bs.l5) ++streamAudit.leakedL5;
                            if (isTier2) {
                                if (bs.l2) ++streamAudit.leakedL2;
                                if (bs.l3) ++streamAudit.leakedL3;
                                if (bs.l4) ++streamAudit.leakedL4;
                            } else {
                                // Vault: L2/L3/L4 rows MUST carry explicit mask flags!
                                if (bs.l2) {
                                    if ((row.flags_s227 & kFlagBlindL2) == 0u) ++streamAudit.leakedL2;
                                    else ++streamAudit.maskedVaultL2;
                                }
                                if (bs.l3) {
                                    if ((row.flags_s227 & kFlagBlindL3) == 0u) ++streamAudit.leakedL3;
                                    else ++streamAudit.maskedVaultL3;
                                }
                                if (bs.l4) {
                                    if ((row.flags_s227 & kFlagBlindL4) == 0u) ++streamAudit.leakedL4;
                                    else ++streamAudit.maskedVaultL4;
                                }
                            }
                            if (streamAudit.totalLeaked() > 0) {
                                std::cerr << "BLINDING VIOLATION in stream '" << stream
                                          << "' at entry " << i << " (run=" << row.run
                                          << ", event_id=" << row.event_id
                                          << ", L1=" << bs.l1 << ", L2=" << bs.l2
                                          << ", L3=" << bs.l3 << ", L4=" << bs.l4
                                          << ", L5=" << bs.l5 << ")! ABORTING!\n";
                                cleanupTmpOutputs();
                                return 2;
                            }
                        }
                        if (row.run > 0) streamUniqueRuns.insert(row.run);
                        for (auto& c : cols) c->push();
                    }
                    tEv->ResetBranchAddresses();
                }

                // 2) Run ledger tree (merge by (run, source_id) across shards)
                if (auto* tL = tf->Get<TTree>("s227_run_ledger")) {
                    LedgerAccum l{};
                    auto bindL = [&](const char* nm, auto* ptr) {
                        if (tL->GetBranch(nm)) tL->SetBranchAddress(nm, ptr);
                    };
                    bindL("run", &l.run);
                    bindL("period_id", &l.period_id);
                    bindL("is_mc", &l.is_mc);
                    bindL("is_genie", &l.is_genie);
                    bindL("source_id", &l.source_id);
                    bindL("lumi_pb", &l.lumi_pb);
                    bindL("stride_weight", &l.stride_weight);
                    bindL("n_total", &l.n_total);
                    bindL("n_grl_fail", &l.n_grl_fail);
                    bindL("n_coll", &l.n_coll);
                    bindL("n_empty", &l.n_empty);
                    bindL("n_beam1", &l.n_beam1);
                    bindL("n_unpaired_tot", &l.n_unpaired_tot);
                    bindL("n_unp_b1", &l.n_unp_b1);
                    bindL("n_unp_b2", &l.n_unp_b2);
                    bindL("n_long_trk", &l.n_long_trk);
                    bindL("n_drop_l1", &l.n_drop_l1);
                    bindL("n_drop_l2", &l.n_drop_l2);
                    bindL("n_drop_l3", &l.n_drop_l3);
                    bindL("n_drop_l4", &l.n_drop_l4);
                    bindL("n_saved", &l.n_saved);
                    for (Long64_t i = 0; i < tL->GetEntries(); ++i) {
                        if (tL->GetEntry(i) <= 0) continue;
                        const auto key = std::make_pair(l.run, l.source_id);
                        auto it = mergedLedgers.find(key);
                        if (it == mergedLedgers.end()) {
                            mergedLedgers.emplace(key, l);
                        } else {
                            auto& dst = it->second;
                            dst.n_total += l.n_total;
                            dst.n_grl_fail += l.n_grl_fail;
                            dst.n_coll += l.n_coll;
                            dst.n_empty += l.n_empty;
                            dst.n_beam1 += l.n_beam1;
                            dst.n_unpaired_tot += l.n_unpaired_tot;
                            dst.n_unp_b1 += l.n_unp_b1;
                            dst.n_unp_b2 += l.n_unp_b2;
                            dst.n_long_trk += l.n_long_trk;
                            dst.n_drop_l1 += l.n_drop_l1;
                            dst.n_drop_l2 += l.n_drop_l2;
                            dst.n_drop_l3 += l.n_drop_l3;
                            dst.n_drop_l4 += l.n_drop_l4;
                            dst.n_saved += l.n_saved;
                            if (dst.lumi_pb <= 0.0 && l.lumi_pb > 0.0) dst.lumi_pb = l.lumi_pb;
                        }
                    }
                    tL->ResetBranchAddresses();
                }

                // 3) V1 accidental B5 histograms (recurse over <period>/ subdirs; cycle-dedup; 0 leaks)
                if (auto* b5Dir = tf->GetDirectory("v1_acc_b5")) {
                    auto mergeTh2 = [&](const std::string& subName, TH2D* hRaw) {
                        std::unique_ptr<TH2D> h(hRaw);
                        if (!h) return;
                        h->SetDirectory(nullptr);
                        const std::string hn = h->GetName();
                        auto& subMap = globalV1AccB5[subName];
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

                // 4) VetoNu 4-edge tomography histograms (cycle-dedup + RAII ownership)
                if (auto* tomoRoot = tf->GetDirectory("tomo_vn_4edge")) {
                    std::unordered_set<std::string> seenPer;
                    TIter nextP(tomoRoot->GetListOfKeys());
                    while (auto* pKey = static_cast<TKey*>(nextP())) {
                        const std::string per = pKey->GetName();
                        if (!seenPer.insert(per).second) continue;
                        std::unique_ptr<TObject> pObj(pKey->ReadObj());
                        auto* pDir = dynamic_cast<TDirectory*>(pObj.get());
                        if (!pDir) continue;
                        std::unordered_set<std::string> seenH;
                        TIter nextH(pDir->GetListOfKeys());
                        while (auto* hKey = static_cast<TKey*>(nextH())) {
                            const std::string hn = hKey->GetName();
                            if (!seenH.insert(hn).second) continue;
                            std::unique_ptr<TObject> obj(hKey->ReadObj());
                            if (!obj) continue;
                            if (auto* h2 = dynamic_cast<TH2D*>(obj.get())) {
                                const int nx = h2->GetNbinsX();
                                const int ny = h2->GetNbinsY();
                                auto& vec = tomoArrays[per][hn];
                                if (vec.empty()) vec.assign(static_cast<size_t>(nx * ny), 0.0);
                                for (int ix = 0; ix < nx; ++ix) {
                                    for (int iy = 0; iy < ny; ++iy) {
                                        vec[static_cast<size_t>(ix * ny + iy)] += h2->GetBinContent(ix + 1, iy + 1);
                                    }
                                }
                                tomoShapes[hn] = {static_cast<size_t>(nx), static_cast<size_t>(ny)};
                            } else if (auto* h1 = dynamic_cast<TH1D*>(obj.get())) {
                                const int nx = h1->GetNbinsX();
                                auto& vec = tomoArrays[per][hn];
                                if (vec.empty()) vec.assign(static_cast<size_t>(nx), 0.0);
                                for (int ix = 0; ix < nx; ++ix) {
                                    vec[static_cast<size_t>(ix)] += h1->GetBinContent(ix + 1);
                                }
                                tomoShapes[hn] = {static_cast<size_t>(nx)};
                            }
                        }
                    }
                }

                // 5) GENIE truth denominators (exact Vault branch names: fid_E_nu, fid_pz_mu, fid_y_inel, fid_z_vtx, fid_r_vtx, fid_q_mu)
                if (auto* tTd = tf->Get<TTree>("s227_truth_denoms")) {
                    TruthDenomAccum td{};
                    if (tTd->GetBranch("run")) tTd->SetBranchAddress("run", &td.run);
                    if (tTd->GetBranch("bin30_box_m12")) tTd->SetBranchAddress("bin30_box_m12", td.boxM12.data());
                    if (tTd->GetBranch("bin30_lead_m12")) tTd->SetBranchAddress("bin30_lead_m12", td.leadM12.data());
                    if (tTd->GetBranch("bin30_box_p12")) tTd->SetBranchAddress("bin30_box_p12", td.boxP12.data());
                    if (tTd->GetBranch("bin30_lead_p12")) tTd->SetBranchAddress("bin30_lead_p12", td.leadP12.data());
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
                    for (Long64_t i = 0; i < tTd->GetEntries(); ++i) {
                        if (tTd->GetEntry(i) <= 0) continue;
                        auto& dst = truthDenoms[td.run];
                        dst.run = td.run;
                        for (size_t k = 0; k < 30; ++k) {
                            dst.boxM12[k] += td.boxM12[k]; dst.leadM12[k] += td.leadM12[k];
                            dst.boxP12[k] += td.boxP12[k]; dst.leadP12[k] += td.leadP12[k];
                            dst.fidZVtx[k] += td.fidZVtx[k];
                        }
                        for (size_t k = 0; k < 24; ++k) { dst.fidEnu[k] += td.fidEnu[k]; dst.fidPzMu[k] += td.fidPzMu[k]; }
                        for (size_t k = 0; k < 20; ++k) { dst.fidYInel[k] += td.fidYInel[k]; dst.fidRVtx[k] += td.fidRVtx[k]; }
                        for (size_t k = 0; k < 2; ++k) { dst.fidQMu[k] += td.fidQMu[k]; }
                    }
                    tTd->ResetBranchAddresses();
                }
            }

            // Write 64B-aligned SoA binary to .tmp (atomic rename deferred until ALL streams pass blinding!)
            const std::string binName = "s227_soa_" + stream + ".bin";
            const std::string binTmp = (std::filesystem::path(args.outDir) / (".tmp_" + binName)).string();
            const std::string binFinal = (std::filesystem::path(args.outDir) / binName).string();
            pendingBinRenames.emplace_back(binTmp, binFinal);
            std::ofstream bofs(binTmp, std::ios::binary);
            if (!bofs.is_open()) {
                cleanupTmpOutputs();
                throw std::runtime_error("Cannot open SoA bin for writing: " + binTmp);
            }

            const size_t nRows = cols.empty() ? 0u : cols[0]->size();
            json colEntries = json::array();
            uint64_t offset = 0ULL;
            const std::array<char, kAlignBytes> zeroPad{};
            for (const auto& c : cols) {
                const uint64_t pad = (kAlignBytes - (offset % kAlignBytes)) % kAlignBytes;
                if (pad > 0) {
                    bofs.write(zeroPad.data(), static_cast<std::streamsize>(pad));
                    offset += pad;
                }
                const uint64_t nBytes = static_cast<uint64_t>(c->size()) * static_cast<uint64_t>(c->elemSize);
                if (nBytes > 0 && c->data() != nullptr) {
                    bofs.write(static_cast<const char*>(c->data()), static_cast<std::streamsize>(nBytes));
                }
                colEntries.push_back({
                    {"name", c->name},
                    {"dtype", c->dtype},
                    {"offset", offset},
                    {"count", c->size()},
                    {"nbytes", nBytes},
                });
                offset += nBytes;
            }
            bofs.flush();
            if (!bofs.good()) {
                cleanupTmpOutputs();
                throw std::runtime_error("I/O error writing SoA binary: " + binTmp);
            }
            bofs.close();

            // Pack stream tomography histograms into NPZ
            for (const auto& [per, hmap] : tomoArrays) {
                for (const auto& [hn, vec] : hmap) {
                    const std::string key = "tomo_vn4e__" + stream + "__" + per + "__" + hn;
                    npz.addArray(key, "<f8", tomoShapes[hn], vec.data(), vec.size());
                }
            }

            // Pack GENIE truth denominators into NPZ
            if (!truthDenoms.empty()) {
                const std::string pfx = (stream == "genie_v7") ? "v7_truth_" : (stream + "_truth_");
                const size_t nr = truthDenoms.size();
                std::vector<int32_t> runs; runs.reserve(nr);
                std::vector<double> boxM12, leadM12, boxP12, leadP12, fidEnu, fidPzMu, fidY, fidZ, fidR, fidQ;
                boxM12.reserve(nr * 30); leadM12.reserve(nr * 30); boxP12.reserve(nr * 30); leadP12.reserve(nr * 30);
                fidEnu.reserve(nr * 24); fidPzMu.reserve(nr * 24); fidY.reserve(nr * 20);
                fidZ.reserve(nr * 30); fidR.reserve(nr * 20); fidQ.reserve(nr * 2);
                for (const auto& [rn, td] : truthDenoms) {
                    runs.push_back(rn);
                    boxM12.insert(boxM12.end(), td.boxM12.begin(), td.boxM12.end());
                    leadM12.insert(leadM12.end(), td.leadM12.begin(), td.leadM12.end());
                    boxP12.insert(boxP12.end(), td.boxP12.begin(), td.boxP12.end());
                    leadP12.insert(leadP12.end(), td.leadP12.begin(), td.leadP12.end());
                    fidEnu.insert(fidEnu.end(), td.fidEnu.begin(), td.fidEnu.end());
                    fidPzMu.insert(fidPzMu.end(), td.fidPzMu.begin(), td.fidPzMu.end());
                    fidY.insert(fidY.end(), td.fidYInel.begin(), td.fidYInel.end());
                    fidZ.insert(fidZ.end(), td.fidZVtx.begin(), td.fidZVtx.end());
                    fidR.insert(fidR.end(), td.fidRVtx.begin(), td.fidRVtx.end());
                    fidQ.insert(fidQ.end(), td.fidQMu.begin(), td.fidQMu.end());
                }
                npz.addArray(pfx + "run", "<i4", {nr}, runs.data(), runs.size());
                npz.addArray(pfx + "bin30_box_m12", "<f8", {nr, 30}, boxM12.data(), boxM12.size());
                npz.addArray(pfx + "bin30_lead_m12", "<f8", {nr, 30}, leadM12.data(), leadM12.size());
                npz.addArray(pfx + "bin30_box_p12", "<f8", {nr, 30}, boxP12.data(), boxP12.size());
                npz.addArray(pfx + "bin30_lead_p12", "<f8", {nr, 30}, leadP12.data(), leadP12.size());
                npz.addArray(pfx + "fid_E_nu", "<f8", {nr, 24}, fidEnu.data(), fidEnu.size());
                npz.addArray(pfx + "fid_pz_mu", "<f8", {nr, 24}, fidPzMu.data(), fidPzMu.size());
                npz.addArray(pfx + "fid_y_inel", "<f8", {nr, 20}, fidY.data(), fidY.size());
                npz.addArray(pfx + "fid_z_vtx", "<f8", {nr, 30}, fidZ.data(), fidZ.size());
                npz.addArray(pfx + "fid_r_vtx", "<f8", {nr, 20}, fidR.data(), fidR.size());
                npz.addArray(pfx + "fid_q_mu", "<f8", {nr, 2}, fidQ.data(), fidQ.size());
            }

            globalAudit.leakedL1 += streamAudit.leakedL1;
            globalAudit.leakedL2 += streamAudit.leakedL2;
            globalAudit.leakedL3 += streamAudit.leakedL3;
            globalAudit.leakedL4 += streamAudit.leakedL4;
            globalAudit.leakedL5 += streamAudit.leakedL5;
            globalAudit.maskedVaultL2 += streamAudit.maskedVaultL2;
            globalAudit.maskedVaultL3 += streamAudit.maskedVaultL3;
            globalAudit.maskedVaultL4 += streamAudit.maskedVaultL4;

            std::vector<int32_t> uniqRunsVec(streamUniqueRuns.begin(), streamUniqueRuns.end());
            manifest["samples"][stream] = {
                {"bin_file", binName},
                {"file", binName},
                {"n_rows", nRows},
                {"n_cols", cols.size()},
                {"n_bytes", offset},
                {"is_mc", isMc},
                {"unique_runs", uniqRunsVec},
                {"blinding_leaked_data", streamAudit.totalLeaked()},
                {"n_masked_vault_l2", streamAudit.maskedVaultL2},
                {"n_masked_vault_l3", streamAudit.maskedVaultL3},
                {"n_masked_vault_l4", streamAudit.maskedVaultL4},
                {"columns", colEntries},
            };

            std::cout << "[s227_soa_builder] Packed stream '" << stream
                      << "': rows=" << nRows << ", cols=" << cols.size()
                      << ", runs=" << uniqRunsVec.size()
                      << ", MB=" << (static_cast<double>(offset) / (1024.0 * 1024.0))
                      << ", leaked=" << streamAudit.totalLeaked() << "\n";
        }

        // ── Pack tomography coordinate edges ───────────────────────────────────
        {
            auto e2d = Fort30Tensor5D::linEdges(112, -280.0, 280.0);
            auto e1d = Fort30Tensor5D::linEdges(280, -280.0, 280.0);
            npz.addArray("tomo_vn4e_edges_2d", "<f8", {e2d.size()}, e2d.data(), e2d.size());
            npz.addArray("tomo_vn4e_edges_1d", "<f8", {e1d.size()}, e1d.data(), e1d.size());
        }

        // ── Pack merged per-(run, source_id) unprescaled ledgers (21/21 arrays) ──
        {
            const size_t nl = mergedLedgers.size();
            std::vector<int32_t> lRun; lRun.reserve(nl);
            std::vector<uint8_t> lPid, lSrc, lMc, lGenie;
            lPid.reserve(nl); lSrc.reserve(nl); lMc.reserve(nl); lGenie.reserve(nl);
            std::vector<double> lLumi, lStride;
            lLumi.reserve(nl); lStride.reserve(nl);
            std::vector<uint64_t> lTot, lGrl, lColl, lEmp, lBeam1, lUnpTot, lB1, lB2;
            std::vector<uint64_t> lLtrk, lD1, lD2, lD3, lD4, lSav;
            lTot.reserve(nl); lGrl.reserve(nl); lColl.reserve(nl); lEmp.reserve(nl);
            lBeam1.reserve(nl); lUnpTot.reserve(nl); lB1.reserve(nl); lB2.reserve(nl);
            lLtrk.reserve(nl); lD1.reserve(nl); lD2.reserve(nl); lD3.reserve(nl); lD4.reserve(nl); lSav.reserve(nl);
            for (const auto& [kpair, l] : mergedLedgers) {
                lRun.push_back(l.run);
                lPid.push_back(l.period_id);
                lSrc.push_back(l.source_id);
                lMc.push_back(l.is_mc);
                lGenie.push_back(l.is_genie);
                lLumi.push_back(l.lumi_pb);
                lStride.push_back(l.stride_weight);
                lTot.push_back(l.n_total);
                lGrl.push_back(l.n_grl_fail);
                lColl.push_back(l.n_coll);
                lEmp.push_back(l.n_empty);
                lBeam1.push_back(l.n_beam1);
                lUnpTot.push_back(l.n_unpaired_tot);
                lB1.push_back(l.n_unp_b1);
                lB2.push_back(l.n_unp_b2);
                lLtrk.push_back(l.n_long_trk);
                lD1.push_back(l.n_drop_l1);
                lD2.push_back(l.n_drop_l2);
                lD3.push_back(l.n_drop_l3);
                lD4.push_back(l.n_drop_l4);
                lSav.push_back(l.n_saved);
            }
            npz.addArray("ledger_run", "<i4", {nl}, lRun.data(), nl);
            npz.addArray("ledger_period_id", "|u1", {nl}, lPid.data(), nl);
            npz.addArray("ledger_source_id", "|u1", {nl}, lSrc.data(), nl);
            npz.addArray("ledger_is_mc", "|u1", {nl}, lMc.data(), nl);
            npz.addArray("ledger_is_genie", "|u1", {nl}, lGenie.data(), nl);
            npz.addArray("ledger_lumi_pb", "<f8", {nl}, lLumi.data(), nl);
            npz.addArray("ledger_stride_weight", "<f8", {nl}, lStride.data(), nl);
            npz.addArray("ledger_n_total", "<u8", {nl}, lTot.data(), nl);
            npz.addArray("ledger_n_grl_fail", "<u8", {nl}, lGrl.data(), nl);
            npz.addArray("ledger_n_coll", "<u8", {nl}, lColl.data(), nl);
            npz.addArray("ledger_n_empty", "<u8", {nl}, lEmp.data(), nl);
            npz.addArray("ledger_n_beam1", "<u8", {nl}, lBeam1.data(), nl);
            npz.addArray("ledger_n_unpaired_tot", "<u8", {nl}, lUnpTot.data(), nl);
            npz.addArray("ledger_n_unp_b1", "<u8", {nl}, lB1.data(), nl);
            npz.addArray("ledger_n_unp_b2", "<u8", {nl}, lB2.data(), nl);
            npz.addArray("ledger_n_long_trk", "<u8", {nl}, lLtrk.data(), nl);
            npz.addArray("ledger_n_drop_l1", "<u8", {nl}, lD1.data(), nl);
            npz.addArray("ledger_n_drop_l2", "<u8", {nl}, lD2.data(), nl);
            npz.addArray("ledger_n_drop_l3", "<u8", {nl}, lD3.data(), nl);
            npz.addArray("ledger_n_drop_l4", "<u8", {nl}, lD4.data(), nl);
            npz.addArray("ledger_n_saved", "<u8", {nl}, lSav.data(), nl);
        }

        // ── Pack V1 accidental B5 2D grids (canonical key: v1_acc_b5__<period>__<hist>) ──
        for (const auto& [subName, hmap] : globalV1AccB5) {
            for (const auto& [hn, hptr] : hmap) {
                if (!hptr) continue;
                const int nx = hptr->GetNbinsX();
                const int ny = hptr->GetNbinsY();
                std::vector<double> vals(static_cast<size_t>(nx * ny), 0.0);
                std::vector<double> xe(static_cast<size_t>(nx + 1), 0.0);
                std::vector<double> ye(static_cast<size_t>(ny + 1), 0.0);
                for (int ix = 0; ix < nx; ++ix) {
                    xe[static_cast<size_t>(ix)] = hptr->GetXaxis()->GetBinLowEdge(ix + 1);
                    for (int iy = 0; iy < ny; ++iy) {
                        vals[static_cast<size_t>(ix * ny + iy)] = hptr->GetBinContent(ix + 1, iy + 1);
                    }
                }
                xe[static_cast<size_t>(nx)] = hptr->GetXaxis()->GetBinUpEdge(nx);
                for (int iy = 0; iy < ny; ++iy) ye[static_cast<size_t>(iy)] = hptr->GetYaxis()->GetBinLowEdge(iy + 1);
                ye[static_cast<size_t>(ny)] = hptr->GetYaxis()->GetBinUpEdge(ny);
                const std::string keyBase = subName.empty()
                    ? ("v1_acc_b5__" + hn)
                    : ("v1_acc_b5__" + subName + "__" + hn);
                npz.addArray(keyBase, "<f8", {static_cast<size_t>(nx), static_cast<size_t>(ny)}, vals.data(), vals.size());
                npz.addArray(keyBase + "__xedges", "<f8", {xe.size()}, xe.data(), xe.size());
                npz.addArray(keyBase + "__yedges", "<f8", {ye.size()}, ye.data(), ye.size());
            }
        }

        // ── Parse `neutral_hadrons_xin.root` into BOTH NPZ and standalone JSON (cycle-dedup!) ──
        json nhXinJson = {
            {"source_file", args.nhXinRoot},
            {"histograms", json::object()},
            {"species_map", json::object()},
        };
        if (!args.nhXinRoot.empty() && std::filesystem::exists(args.nhXinRoot)) {
            std::unique_ptr<TFile> nf(TFile::Open(args.nhXinRoot.c_str(), "READ"));
            if (nf && !nf->IsZombie()) {
                std::unordered_set<std::string> seenNh;
                TIter nextK(nf->GetListOfKeys());
                while (auto* key = static_cast<TKey*>(nextK())) {
                    const std::string kname = key->GetName();
                    if (!seenNh.insert(kname).second) continue;
                    std::unique_ptr<TObject> obj(key->ReadObj());
                    auto* h = dynamic_cast<TH1*>(obj.get());
                    if (!h) continue;
                    const std::string hn = h->GetName();
                    const int nb = h->GetNbinsX();
                    std::vector<double> vals(static_cast<size_t>(nb), 0.0);
                    std::vector<double> errs(static_cast<size_t>(nb), 0.0);
                    std::vector<double> edges(static_cast<size_t>(nb + 1), 0.0);
                    double integral = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        vals[static_cast<size_t>(b)] = h->GetBinContent(b + 1);
                        errs[static_cast<size_t>(b)] = h->GetBinError(b + 1);
                        edges[static_cast<size_t>(b)] = h->GetXaxis()->GetBinLowEdge(b + 1);
                        integral += vals[static_cast<size_t>(b)];
                    }
                    edges[static_cast<size_t>(nb)] = h->GetXaxis()->GetBinUpEdge(nb);
                    npz.addArray("nh_xin__" + hn + "__vals", "<f8", {vals.size()}, vals.data(), vals.size());
                    npz.addArray("nh_xin__" + hn + "__edges", "<f8", {edges.size()}, edges.data(), edges.size());
                    nhXinJson["histograms"][hn] = {
                        {"n_bins", nb},
                        {"integral", integral},
                        {"edges", edges},
                        {"vals", vals},
                        {"errs", errs},
                    };
                }
                // Canonical 6-species mapping (m2112 -> -2112, m3122 -> -3122)
                const std::vector<std::pair<std::string, std::string>> spMap = {
                    {"130", "130"}, {"310", "310"}, {"2112", "2112"},
                    {"-2112", "m2112"}, {"3122", "3122"}, {"-3122", "m3122"}
                };
                for (const auto& [pdgStr, rootPfx] : spMap) {
                    json spObj = json::object();
                    for (const char* ch : {"plus", "minus"}) {
                        const std::string k = rootPfx + "_" + ch;
                        if (nhXinJson["histograms"].contains(k)) {
                            spObj[ch] = nhXinJson["histograms"][k];
                        }
                    }
                    nhXinJson["species_map"][pdgStr] = spObj;
                }
            }
        }
        {
            const std::string nhPath = (std::filesystem::path(args.outDir) / "neutral_hadrons_xin.json").string();
            const std::string nhTmp = (std::filesystem::path(args.outDir) / ".tmp_neutral_hadrons_xin.json").string();
            std::ofstream ofs(nhTmp);
            ofs << nhXinJson.dump(2) << "\n";
            ofs.close();
            std::filesystem::rename(nhTmp, nhPath);
        }

        // ── Parse 2025 & 2023 FLUKA `fort.30` 5D generator flux tensors (propagated to FASER z=480 m) ──
        json fort30Meta = json::object();
        if (!args.skipFort30) {
            auto xE = Fort30Tensor5D::linEdges(Fort30Tensor5D::kX, -300.0, 300.0);
            auto yE = Fort30Tensor5D::linEdges(Fort30Tensor5D::kY, -300.0, 300.0);
            auto txE = Fort30Tensor5D::linEdges(Fort30Tensor5D::kTx, -0.10, 0.10);
            auto tyE = Fort30Tensor5D::linEdges(Fort30Tensor5D::kTy, -0.10, 0.10);
            auto lnpE = Fort30Tensor5D::linEdges(Fort30Tensor5D::kP, std::log(10.0), std::log(4000.0));
            npz.addArray("fort30_x_edges_mm", "<f8", {xE.size()}, xE.data(), xE.size());
            npz.addArray("fort30_y_edges_mm", "<f8", {yE.size()}, yE.data(), yE.size());
            npz.addArray("fort30_tx_edges", "<f8", {txE.size()}, txE.data(), txE.size());
            npz.addArray("fort30_ty_edges", "<f8", {tyE.size()}, tyE.data(), tyE.size());
            npz.addArray("fort30_lnp_edges", "<f8", {lnpE.size()}, lnpE.data(), lnpE.size());

            const std::vector<size_t> tShape = {
                Fort30Tensor5D::kQ, Fort30Tensor5D::kX, Fort30Tensor5D::kY,
                Fort30Tensor5D::kTx, Fort30Tensor5D::kTy, Fort30Tensor5D::kP
            };
            struct FortSpec { std::string tag; std::string path; double nPrim; };
            for (const auto& sp : std::vector<FortSpec>{
                     {"fluka_2025_fort30", args.fort30_2025, args.fort30_2025_primaries},
                     {"fluka_2023_largescoplane", args.fort30_2023, args.fort30_2023_primaries}}) {
                Fort30Tensor5D ten;
                if (ten.parseFile(sp.path, sp.nPrim, true)) {
                    npz.addArray(sp.tag + "__sum_w", "<f8", tShape, ten.sumW.data(), ten.sumW.size());
                    npz.addArray(sp.tag + "__sum_w2", "<f8", tShape, ten.sumW2.data(), ten.sumW2.size());
                    const double nPrimVal = ten.nPrimaries;
                    const double rawSumVal = ten.wSumInAccRaw;
                    npz.addArray(sp.tag + "__n_primaries", "<f8", {1}, &nPrimVal, 1);
                    npz.addArray(sp.tag + "__raw_sum_w_in_acc", "<f8", {1}, &rawSumVal, 1);
                    fort30Meta[sp.tag] = {
                        {"source_file", sp.path},
                        {"n_lines", ten.nLines},
                        {"n_muons", ten.nMuons},
                        {"n_muons_in_acc", ten.nMuonsInAcc},
                        {"n_distinct_runs", ten.nDistinctRuns},
                        {"max_evt_in_run", ten.maxEvtInRun},
                        {"n_primaries", ten.nPrimaries},
                        {"sum_w_normalization", "per_primary (sum_w / N_primaries, sum_w2 / N_primaries^2)"},
                        {"w_sum_mu_minus_raw", ten.wSumMuMinus},
                        {"w_sum_mu_plus_raw", ten.wSumMuPlus},
                        {"w_sum_in_acc_raw", ten.wSumInAccRaw},
                        {"w_sum_in_acc_per_primary", ten.wSumInAccPerPrim},
                        {"z_mean_cm", ten.zMeanCm},
                        {"propagated_to_z_cm", ten.zTargetCm},
                        {"xflip_applied", true},
                    };
                    std::cout << "[s227_soa_builder] Parsed " << sp.tag << ": lines=" << ten.nLines
                              << ", muons=" << ten.nMuons << ", in_acc=" << ten.nMuonsInAcc
                              << ", n_prim=" << ten.nPrimaries
                              << ", w_in_acc/prim=" << ten.wSumInAccPerPrim
                              << ", z_mean_cm=" << ten.zMeanCm << " -> " << ten.zTargetCm << " cm\n";
                }
            }
        }
        manifest["fort30_flux_tensors"] = fort30Meta;

        if (globalAudit.totalLeaked() != 0) {
            std::cerr << "BLINDING VIOLATION: globalAudit.totalLeaked=" << globalAudit.totalLeaked() << "\n";
            cleanupTmpOutputs();
            return 2;
        }

        // Finalize NPZ and atomically rename ALL .bin + .npz + manifest ONLY AFTER ALL streams passed blinding!
        const auto npzKeys = npz.keys();
        npz.close();
        for (const auto& [tmpP, finP] : pendingBinRenames) {
            std::filesystem::rename(tmpP, finP);
        }
        std::filesystem::rename(npzTmpPath, npzFinalPath);

        const double wallSec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tStart).count();

        manifest["blinding_leaked_data"] = 0;
        manifest["n_leaked_l1"] = globalAudit.leakedL1;
        manifest["n_leaked_l2"] = globalAudit.leakedL2;
        manifest["n_leaked_l3"] = globalAudit.leakedL3;
        manifest["n_leaked_l4"] = globalAudit.leakedL4;
        manifest["n_leaked_l5"] = globalAudit.leakedL5;
        manifest["n_masked_vault_l2"] = globalAudit.maskedVaultL2;
        manifest["n_masked_vault_l3"] = globalAudit.maskedVaultL3;
        manifest["n_masked_vault_l4"] = globalAudit.maskedVaultL4;
        manifest["meta_npz_keys"] = npzKeys;
        manifest["wall_s"] = wallSec;

        const std::string manTmp = (std::filesystem::path(args.outDir) / ".tmp_s227_soa_manifest.json").string();
        const std::string manFinal = (std::filesystem::path(args.outDir) / "s227_soa_manifest.json").string();
        {
            std::ofstream mofs(manTmp);
            mofs << manifest.dump(2) << "\n";
        }
        std::filesystem::rename(manTmp, manFinal);

        std::cout << "[s227_soa_builder] OK: manifest=" << manFinal
                  << ", npz_keys=" << npzKeys.size()
                  << ", blinding_leaked_data=0, wall=" << wallSec << "s\n";
        return 0;
    } catch (const std::exception& ex) {
        cleanupTmpOutputs();
        std::cerr << "[s227_soa_builder] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
