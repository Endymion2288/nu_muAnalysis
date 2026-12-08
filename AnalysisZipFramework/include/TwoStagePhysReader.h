#ifndef TWO_STAGE_PHYS_READER_H
#define TWO_STAGE_PHYS_READER_H

#include "ScannerIoUtils.h"
#include "TimingCalibration.h"

#include <TBranch.h>
#include <TFile.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace UnifiedTiming {

constexpr double kChargeRef01LG = 0.07129999995231628;
constexpr double kChargeRef03LG = 0.07569999992847443;
constexpr double kScale03Over01 = kChargeRef03LG / kChargeRef01LG;

/**
 * Schema capabilities probed directly from TTree branches (zero Cling JIT).
 */
struct PhysSchema {
    bool hasVetoSt{false};
    bool hasTimeNotLocaltime{false};
    bool hasNativeVeto11{false};
    bool hasPreshower23{false};
    bool hasMuon{false};
    bool hasBcidTrig{false};
    bool hasReducedCharge{false};
    bool hasVetoGm{false};
    bool hasInboundB1{false};
    bool hasUnpairedB1{false};
    bool hasUnpairedB2{false};
    bool hasTruth{false};
    bool hasCrossingAngle{false};
    bool hasFillNumber{false};
    bool hasMlFull{false};
    double calo01LgScale{1.0};
    std::string eventIDType{"Int_t"};
    std::string bcidType{""};
    std::string eventTimeType{"UInt_t"};
    std::string nLayersType{"vector<unsigned int>"};
};

/**
 * Stage-1 PREWHERE scalars (10-12 lightweight scalar branches, ~0.18% of tree zip).
 */
struct Stage1Scalars {
    int32_t run{0};
    uint64_t eventID_u64{0ull};
    int64_t eventTime{0ll};
    int32_t bcid{-1};
    int32_t distColl{0};
    int32_t distInB1{-9999};
    int32_t distUnpB1{-9999};
    int32_t distUnpB2{-9999};
    int32_t inputBits{0};
    int32_t longTracks{0};
    float crossingAngle{0.0f};
    int32_t fillNumber{-1};
};

/**
 * Stage-1b VetoNu-only raw scalars for (isNonColl && longTracks == 0) Data events.
 */
struct Stage1bVetoNu {
    std::array<int32_t, 2> status{{-1, -1}};
    std::array<float, 2> bcidTime{{0.0f, 0.0f}};
    std::array<float, 2> trigTime{{0.0f, 0.0f}};
    std::array<float, 2> locTime{{0.0f, 0.0f}};
    std::array<float, 2> rawCharge{{0.0f, 0.0f}};
    std::array<float, 2> width{{0.0f, 0.0f}};
};

/**
 * Stage-1c lightweight GENIE truth vectors (no Track_*, no scintillators, no SpacePoint_*).
 */
struct Stage1cGenieTruth {
    const std::vector<int>* pdg{nullptr};
    const std::vector<double>* px{nullptr};
    const std::vector<double>* py{nullptr};
    const std::vector<double>* pz{nullptr};
    const std::vector<double>* m{nullptr};
    const std::vector<double>* prodX{nullptr};
    const std::vector<double>* prodY{nullptr};
    const std::vector<double>* prodZ{nullptr};
    const std::vector<double>* decX{nullptr};
    const std::vector<double>* decY{nullptr};
    const std::vector<double>* decZ{nullptr};
};

/**
 * Raw 16-PMT scintillator payload + VetoGm0/1 + charges read in Stage-2 (longTracks >= 1).
 * Channel ordering for the 16 raw PMT slots:
 *   0:VetoNu0, 1:VetoNu1, 2:Veto10, 3:Veto11, 4:Veto20, 5:Veto21,
 *   6:Timing0, 7:Timing1, 8:Timing2, 9:Timing3,
 *   10:Preshower0, 11:Preshower1, 12:Preshower2, 13:Preshower3,
 *   14:Muon0, 15:Muon1
 */
struct Stage2RawScint {
    std::array<int32_t, 16> status{};
    std::array<float, 16> bcidTime{};
    std::array<float, 16> trigTime{};
    std::array<float, 16> locTime{};
    std::array<float, 16> rawCharge{};
    std::array<float, 16> width{};
    std::array<float, 16> charge{};

    float vn0RedCharge{-1.0f};
    float vn1RedCharge{-1.0f};

    std::array<int32_t, 2> gmStatus{{-1, -1}};
    std::array<float, 2> gmBcidTime{{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()}};
    std::array<float, 2> gmTrigTime{{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()}};
    std::array<float, 2> gmLocTime{{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()}};
    std::array<float, 2> gmRawCharge{{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()}};
    std::array<float, 2> gmCharge{{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()}};
    std::array<float, 2> gmWidth{{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()}};
};

/**
 * Non-owning view into Stage-2 track vectors owned by TwoStagePhysReader.
 */
struct Stage2TracksView {
    const std::vector<double>* pz0{nullptr};
    const std::vector<double>* p0{nullptr};
    const std::vector<double>* px0{nullptr};
    const std::vector<double>* py0{nullptr};
    const std::vector<unsigned int>* nLayersU{nullptr};
    const std::vector<int>* nLayersI{nullptr};
    bool nLayersIsUnsigned{true};
    const std::vector<double>* ndof{nullptr};
    const std::vector<double>* chi2{nullptr};
    const std::vector<double>* rmax{nullptr};
    std::array<const std::vector<double>*, 8> trkX{};
    std::array<const std::vector<double>*, 8> trkY{};

    // Polymorphic Track_charge (bound unconditionally for Data, FLUKA, and GENIE!)
    const std::vector<int>* chargeI{nullptr};
    const std::vector<double>* chargeD{nullptr};
    bool chargeIsDouble{false};
    // Extra GENIE ML & truth-matching track branches (only bound when isGenie == true)
    const std::vector<double>* x0{nullptr};
    const std::vector<double>* y0{nullptr};
    const std::vector<double>* z0{nullptr};
    const std::vector<double>* xCalo{nullptr};
    const std::vector<double>* yCalo{nullptr};
    const std::vector<double>* p1{nullptr};
    const std::vector<double>* px1{nullptr};
    const std::vector<double>* py1{nullptr};
    const std::vector<double>* pz1{nullptr};
    const std::vector<double>* x1{nullptr};
    const std::vector<double>* y1{nullptr};
    const std::vector<double>* z1{nullptr};
    const std::vector<int>* moduleEta0{nullptr};
    const std::vector<int>* modulePhi0{nullptr};
    const std::vector<double>* zAtMaxRadius{nullptr};
    const std::vector<int>* tkTruthPdg{nullptr};
    const std::vector<int>* tkTruthPdgParent{nullptr};
    const std::vector<int>* tkTruthBarcodeParent{nullptr};
    int32_t truthBarcode{-1};

    double chargeAt(int idx) const noexcept {
        if (idx < 0) return std::numeric_limits<double>::quiet_NaN();
        if (chargeIsDouble) {
            return (chargeD && static_cast<size_t>(idx) < chargeD->size())
                ? (*chargeD)[static_cast<size_t>(idx)]
                : std::numeric_limits<double>::quiet_NaN();
        }
        return (chargeI && static_cast<size_t>(idx) < chargeI->size())
            ? static_cast<double>((*chargeI)[static_cast<size_t>(idx)])
            : std::numeric_limits<double>::quiet_NaN();
    }

    uint32_t nLayersAt(int idx) const noexcept {
        if (idx < 0) return 0u;
        if (nLayersIsUnsigned) {
            return (nLayersU && static_cast<size_t>(idx) < nLayersU->size())
                ? static_cast<uint32_t>((*nLayersU)[static_cast<size_t>(idx)]) : 0u;
        }
        return (nLayersI && static_cast<size_t>(idx) < nLayersI->size())
            ? static_cast<uint32_t>((*nLayersI)[static_cast<size_t>(idx)]) : 0u;
    }
};

/**
 * Stage-3 GENIE-only heavy branches (SpacePoint_x/y + Calo + cluster counts),
 * read ONLY for the ~3% of GENIE events passing relaxed downstream/track cuts!
 */
struct Stage3GenieMl {
    int32_t nClusters0{-1};
    int32_t nClusters1{-1};
    int32_t nClusters2{-1};
    int32_t nClusters3{-1};
    int32_t spacePoints{-1};
    int32_t trackSegments{-1};
    int32_t propError{-1};
    std::array<double, 4> caloE{{0.0, 0.0, 0.0, 0.0}};
    std::array<int32_t, 4> caloStatus{{-1, -1, -1, -1}};
    const std::vector<double>* spacePointX{nullptr};
    const std::vector<double>* spacePointY{nullptr};
};

/**
 * Polymorphic scalar integer branch binder supporting Int_t, UInt_t, Long64_t,
 * ULong64_t, Long_t, ULong_t, Short_t, UShort_t, Char_t, UChar_t, Bool_t
 * using ROOT's typed SetBranchAddress with return-code verification.
 */
class FlexIntBranch {
public:
    enum class Kind { None, I32, U32, I64, U64, Lng, ULng, I16, U16, I8, U8, Bool };

    void reset() noexcept {
        m_branch = nullptr;
        m_kind = Kind::None;
        m_valid = false;
        m_i32 = 0; m_u32 = 0; m_i64 = 0; m_u64 = 0;
        m_lng = 0; m_ulng = 0; m_i16 = 0; m_u16 = 0;
        m_i8 = 0; m_u8 = 0; m_bool = false;
    }

    bool bind(TTree* tree, const std::string& name) {
        reset();
        if (!tree || !tree->GetBranch(name.c_str())) return false;
        const std::string tn = ScannerIo::getBranchTypeNameFast(tree, name, "Int_t");
        Int_t rc = -1;
        if (tn == "UInt_t" || tn == "unsigned int" || tn == "uint32_t") {
            m_kind = Kind::U32;
            rc = tree->SetBranchAddress(name.c_str(), &m_u32, &m_branch);
        } else if (tn == "Long64_t" || tn == "long long") {
            m_kind = Kind::I64;
            rc = tree->SetBranchAddress(name.c_str(), &m_i64, &m_branch);
        } else if (tn == "ULong64_t" || tn == "unsigned long long") {
            m_kind = Kind::U64;
            rc = tree->SetBranchAddress(name.c_str(), &m_u64, &m_branch);
        } else if (tn == "Long_t" || tn == "long" || tn == "int64_t") {
            m_kind = Kind::Lng;
            rc = tree->SetBranchAddress(name.c_str(), &m_lng, &m_branch);
        } else if (tn == "ULong_t" || tn == "unsigned long" || tn == "uint64_t") {
            m_kind = Kind::ULng;
            rc = tree->SetBranchAddress(name.c_str(), &m_ulng, &m_branch);
        } else if (tn == "Short_t" || tn == "short" || tn == "int16_t") {
            m_kind = Kind::I16;
            rc = tree->SetBranchAddress(name.c_str(), &m_i16, &m_branch);
        } else if (tn == "UShort_t" || tn == "unsigned short" || tn == "uint16_t") {
            m_kind = Kind::U16;
            rc = tree->SetBranchAddress(name.c_str(), &m_u16, &m_branch);
        } else if (tn == "Char_t" || tn == "char" || tn == "signed char" || tn == "int8_t") {
            m_kind = Kind::I8;
            rc = tree->SetBranchAddress(name.c_str(), &m_i8, &m_branch);
        } else if (tn == "UChar_t" || tn == "unsigned char" || tn == "uint8_t") {
            m_kind = Kind::U8;
            rc = tree->SetBranchAddress(name.c_str(), &m_u8, &m_branch);
        } else if (tn == "Bool_t" || tn == "bool") {
            m_kind = Kind::Bool;
            rc = tree->SetBranchAddress(name.c_str(), &m_bool, &m_branch);
        } else {
            m_kind = Kind::I32;
            rc = tree->SetBranchAddress(name.c_str(), &m_i32, &m_branch);
        }
        if (rc < 0 || !m_branch) {
            reset();
            throw std::runtime_error("FlexIntBranch: SetBranchAddress failed for '" + name +
                                     "' (type='" + tn + "', rc=" + std::to_string(rc) + ")");
        }
        return true;
    }

    bool bound() const noexcept { return m_branch != nullptr; }

    bool getEntry(Long64_t entry) {
        if (!m_branch) {
            m_valid = false;
            return false;
        }
        const Long64_t nb = m_branch->GetEntry(entry);
        if (nb < 0) {
            throw std::runtime_error(std::string("FlexIntBranch: I/O error reading branch '") +
                                     m_branch->GetName() + "' at entry " + std::to_string(entry));
        }
        m_valid = (nb > 0);
        return m_valid;
    }

    int32_t asI32(int32_t fallback = 0) const noexcept {
        if (!m_valid) return fallback;
        switch (m_kind) {
            case Kind::I32:  return static_cast<int32_t>(m_i32);
            case Kind::U32:  return static_cast<int32_t>(m_u32);
            case Kind::I64:  return static_cast<int32_t>(m_i64);
            case Kind::U64:  return static_cast<int32_t>(m_u64);
            case Kind::Lng:  return static_cast<int32_t>(m_lng);
            case Kind::ULng: return static_cast<int32_t>(m_ulng);
            case Kind::I16:  return static_cast<int32_t>(m_i16);
            case Kind::U16:  return static_cast<int32_t>(m_u16);
            case Kind::I8:   return static_cast<int32_t>(m_i8);
            case Kind::U8:   return static_cast<int32_t>(m_u8);
            case Kind::Bool: return m_bool ? 1 : 0;
            default:         return fallback;
        }
    }

    int64_t asI64(int64_t fallback = 0) const noexcept {
        if (!m_valid) return fallback;
        switch (m_kind) {
            case Kind::I32:  return static_cast<int64_t>(m_i32);
            case Kind::U32:  return static_cast<int64_t>(m_u32);
            case Kind::I64:  return static_cast<int64_t>(m_i64);
            case Kind::U64:  return static_cast<int64_t>(m_u64);
            case Kind::Lng:  return static_cast<int64_t>(m_lng);
            case Kind::ULng: return static_cast<int64_t>(m_ulng);
            case Kind::I16:  return static_cast<int64_t>(m_i16);
            case Kind::U16:  return static_cast<int64_t>(m_u16);
            case Kind::I8:   return static_cast<int64_t>(m_i8);
            case Kind::U8:   return static_cast<int64_t>(m_u8);
            case Kind::Bool: return m_bool ? 1LL : 0LL;
            default:         return fallback;
        }
    }

    uint64_t asEventIdU64(uint64_t fallback = 0ull) const noexcept {
        if (!m_valid) return fallback;
        switch (m_kind) {
            case Kind::I32:  return static_cast<uint64_t>(static_cast<uint32_t>(m_i32));
            case Kind::U32:  return static_cast<uint64_t>(m_u32);
            case Kind::I64:  return static_cast<uint64_t>(m_i64);
            case Kind::U64:  return static_cast<uint64_t>(m_u64);
            case Kind::Lng:  return static_cast<uint64_t>(m_lng);
            case Kind::ULng: return static_cast<uint64_t>(m_ulng);
            case Kind::I16:  return static_cast<uint64_t>(static_cast<uint16_t>(m_i16));
            case Kind::U16:  return static_cast<uint64_t>(m_u16);
            case Kind::I8:   return static_cast<uint64_t>(static_cast<uint8_t>(m_i8));
            case Kind::U8:   return static_cast<uint64_t>(m_u8);
            case Kind::Bool: return m_bool ? 1ULL : 0ULL;
            default:         return fallback;
        }
    }

private:
    TBranch* m_branch{nullptr};
    Kind m_kind{Kind::None};
    bool m_valid{false};
    Int_t m_i32{0};
    UInt_t m_u32{0};
    Long64_t m_i64{0};
    ULong64_t m_u64{0};
    Long_t m_lng{0};
    ULong_t m_ulng{0};
    Short_t m_i16{0};
    UShort_t m_u16{0};
    Char_t m_i8{0};
    UChar_t m_u8{0};
    Bool_t m_bool{false};
};

/**
 * Polymorphic Float_t / Double_t scalar branch binder with typed SetBranchAddress.
 */
class FlexFloatBranch {
public:
    void reset() noexcept {
        m_branch = nullptr;
        m_isDouble = false;
        m_valid = false;
        m_f = 0.0f;
        m_d = 0.0;
    }

    bool bind(TTree* tree, const std::string& name) {
        reset();
        if (!tree || !tree->GetBranch(name.c_str())) return false;
        const std::string tn = ScannerIo::getBranchTypeNameFast(tree, name, "Float_t");
        m_isDouble = (tn == "Double_t" || tn == "double");
        const Int_t rc = m_isDouble
            ? tree->SetBranchAddress(name.c_str(), &m_d, &m_branch)
            : tree->SetBranchAddress(name.c_str(), &m_f, &m_branch);
        if (rc < 0 || !m_branch) {
            reset();
            throw std::runtime_error("FlexFloatBranch: SetBranchAddress failed for '" + name +
                                     "' (type='" + tn + "', rc=" + std::to_string(rc) + ")");
        }
        return true;
    }

    bool bound() const noexcept { return m_branch != nullptr; }

    bool getEntry(Long64_t entry) {
        if (!m_branch) {
            m_valid = false;
            return false;
        }
        const Long64_t nb = m_branch->GetEntry(entry);
        if (nb < 0) {
            throw std::runtime_error(std::string("FlexFloatBranch: I/O error reading branch '") +
                                     m_branch->GetName() + "' at entry " + std::to_string(entry));
        }
        m_valid = (nb > 0);
        return m_valid;
    }

    float asFloat(float fallback = 0.0f) const noexcept {
        if (!m_branch || !m_valid) return fallback;
        return m_isDouble ? static_cast<float>(m_d) : static_cast<float>(m_f);
    }

    double asDouble(double fallback = 0.0) const noexcept {
        if (!m_branch || !m_valid) return fallback;
        return m_isDouble ? static_cast<double>(m_d) : static_cast<double>(m_f);
    }

private:
    TBranch* m_branch{nullptr};
    bool m_isDouble{false};
    bool m_valid{false};
    Float_t m_f{0.0f};
    Double_t m_d{0.0};
};

/**
 * Safe std::vector<T> branch binder using typed TTree::SetBranchAddress
 * and clearing buffers on empty/unbound reads so stale data never leaks.
 */
template <typename T>
class VecBranch {
public:
    void reset() {
        m_branch = nullptr;
        m_vec.clear();
        m_ptr = &m_vec;
    }

    bool bind(TTree* tree, const std::string& name) {
        reset();
        if (!tree || !tree->GetBranch(name.c_str())) return false;
        m_ptr = &m_vec;
        const Int_t rc = tree->SetBranchAddress(name.c_str(), &m_ptr, &m_branch);
        if (rc < 0 || !m_branch) {
            reset();
            throw std::runtime_error("VecBranch: SetBranchAddress failed for '" + name +
                                     "' (rc=" + std::to_string(rc) + ")");
        }
        return true;
    }

    bool bound() const noexcept { return m_branch != nullptr; }

    const std::vector<T>* getEntry(Long64_t entry) {
        if (!m_branch) {
            m_vec.clear();
            return &m_vec;
        }
        const Long64_t nb = m_branch->GetEntry(entry);
        if (nb < 0) {
            throw std::runtime_error(std::string("VecBranch: I/O error reading branch '") +
                                     m_branch->GetName() + "' at entry " + std::to_string(entry));
        }
        if (nb == 0) {
            m_vec.clear();
            return &m_vec;
        }
        return m_ptr ? m_ptr : &m_vec;
    }

    const std::vector<T>* data() const noexcept { return m_ptr ? m_ptr : &m_vec; }

private:
    TBranch* m_branch{nullptr};
    std::vector<T> m_vec;
    std::vector<T>* m_ptr{&m_vec};
};

/**
 * Pure compiled two/three-stage TTree reader using raw TBranch::GetEntry.
 * Eliminates Cling JIT and RDataFrame overhead, strictly honors TTreeCache (64 MB)
 * over active Stage-1+2 branches while omitting GENIE SpacePoint_x/y from pre-cache.
 */
class TwoStagePhysReader {
public:
    TwoStagePhysReader() = default;
    ~TwoStagePhysReader() { close(); }

    TwoStagePhysReader(const TwoStagePhysReader&) = delete;
    TwoStagePhysReader& operator=(const TwoStagePhysReader&) = delete;

    static bool probeFile(const std::string& fpath,
                          bool isGenie,
                          PhysSchema& sigOut,
                          int* firstRunOut = nullptr,
                          Long64_t* nEntriesOut = nullptr) {
        const std::string openPath = ScannerIo::normalizeEosToXrootd(fpath);
        std::unique_ptr<TFile> tf(TFile::Open(openPath.c_str(), "READ"));
        if (!tf || tf->IsZombie()) {
            throw std::runtime_error("Cannot open ROOT file: " + fpath);
        }
        auto* tree = tf->Get<TTree>("nt");
        if (!tree) {
            throw std::runtime_error("Missing 'nt' tree in file: " + fpath);
        }
        const Long64_t nEnt = tree->GetEntries();
        if (nEntriesOut) *nEntriesOut = nEnt;
        if (nEnt <= 0) return false;

        const auto probe = ScannerIo::probeSchemaFast(
            tree, {"eventID", "BCID", "eventTime", "Track_nLayers"});
        PhysSchema sig;
        sig.hasVetoSt = probe.has("VetoSt10_raw_charge");
        sig.hasTimeNotLocaltime = !probe.has("VetoNu0_localtime") && probe.has("VetoNu0_time");
        sig.hasNativeVeto11 = probe.has("Veto11_raw_charge") || probe.has("VetoSt11_raw_charge");
        sig.hasPreshower23 = probe.has("Preshower2_raw_charge") && probe.has("Preshower3_raw_charge");
        sig.hasMuon = probe.has("Muon0_raw_charge") && probe.has("Muon1_raw_charge") &&
                      probe.has("Track_X_atMuon1") && probe.has("Track_X_atMuon2");
        sig.hasBcidTrig = probe.has("VetoNu0_bcidtime") && probe.has("VetoNu0_triggertime");
        sig.hasReducedCharge = probe.has("VetoNu0_reduced_charge") && probe.has("VetoNu1_reduced_charge");
        sig.hasVetoGm = probe.has("VetoGm0_raw_charge") && probe.has("VetoGm1_raw_charge");
        sig.hasInboundB1 = probe.has("distanceToInboundB1");
        sig.hasUnpairedB1 = probe.has("distanceToUnpairedB1");
        sig.hasUnpairedB2 = probe.has("distanceToUnpairedB2");
        sig.hasTruth = probe.has("truth_pdg") && probe.has("truth_dec_z") && probe.has("truth_pz");
        sig.hasCrossingAngle = probe.has("crossingAngle");
        sig.hasFillNumber = probe.has("fillNumber");
        sig.hasMlFull = isGenie &&
            probe.has("Track_PropagationError") &&
            probe.has("Track_module_eta0") &&
            probe.has("SpacePoint_x") &&
            probe.has("Calo0_E_EM");
        sig.eventIDType = probe.has("eventID") ? probe.typeOf("eventID", "Int_t") : "Int_t";
        sig.bcidType = probe.has("BCID") ? probe.typeOf("BCID", "") : "";
        sig.eventTimeType = probe.has("eventTime") ? probe.typeOf("eventTime", "UInt_t") : "UInt_t";
        sig.nLayersType = probe.typeOf("Track_nLayers", "vector<unsigned int>");

        int firstRunVal = 0;
        if ((firstRunOut || isGenie) && probe.has("run")) {
            firstRunVal = ScannerIo::readFirstPositiveRunFast(tree, 2048);
        }
        if (firstRunOut) {
            *firstRunOut = firstRunVal;
            if (*firstRunOut <= 0) {
                const auto pos = fpath.find("Faser-Physics-");
                if (pos != std::string::npos && pos + 20 <= fpath.size()) {
                    try {
                        *firstRunOut = std::stoi(fpath.substr(pos + 14, 6));
                    } catch (...) {}
                }
            }
        }

        if (isGenie && probe.has("Calo0_charge") && probe.has("Calo0_E_EM") &&
            probe.has("Calo0_status") && probe.has("run")) {
            FlexFloatBranch brQ, brE;
            FlexIntBranch brS;
            brQ.bind(tree, "Calo0_charge");
            brE.bind(tree, "Calo0_E_EM");
            brS.bind(tree, "Calo0_status");
            bool detected = false;
            const Long64_t nChk = std::min<Long64_t>(nEnt, 1500);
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
                        sig.calo01LgScale = 1.0;
                        detected = true;
                        break;
                    } else if (std::abs(ratio - r03) / r03 < 1e-4) {
                        sig.calo01LgScale = kScale03Over01;
                        detected = true;
                        break;
                    }
                }
            }
            tree->ResetBranchAddresses();
            if (!detected) {
                sig.calo01LgScale = (firstRunVal >= 200080 && firstRunVal <= 200090) ? 1.0 : kScale03Over01;
            }
        }
        sigOut = sig;
        return true;
    }

    /**
     * Computes cluster-aligned [start, end) slices over [firstEntry, lastEntry) using
     * TTree::GetClusterIterator so no upstream TBasket is decompressed twice across threads.
     */
    static std::vector<std::pair<Long64_t, Long64_t>> computeClusterRanges(
        const std::string& fpath,
        Long64_t firstEntry,
        Long64_t lastEntry,
        int targetChunks) {
        const std::string openPath = ScannerIo::normalizeEosToXrootd(fpath);
        std::unique_ptr<TFile> tf(TFile::Open(openPath.c_str(), "READ"));
        if (!tf || tf->IsZombie()) {
            throw std::runtime_error("Cannot open ROOT file for cluster scan: " + fpath);
        }
        auto* tree = tf->Get<TTree>("nt");
        if (!tree) {
            throw std::runtime_error("Missing 'nt' tree in file: " + fpath);
        }
        const Long64_t nEnt = tree->GetEntries();
        const Long64_t lo = std::max<Long64_t>(0, firstEntry);
        const Long64_t hi = (lastEntry >= 0 && lastEntry < nEnt) ? lastEntry : nEnt;
        if (lo >= hi) return {};

        const int nChunks = std::max(1, targetChunks);
        if (nChunks == 1) return {{lo, hi}};

        std::vector<Long64_t> boundaries;
        boundaries.push_back(lo);
        auto iter = tree->GetClusterIterator(lo);
        Long64_t cur = iter.Next();
        while (cur < hi && cur >= 0) {
            if (cur > boundaries.back()) boundaries.push_back(cur);
            const Long64_t nxt = iter.Next();
            if (nxt <= cur) break;
            cur = nxt;
        }
        if (boundaries.back() < hi) boundaries.push_back(hi);

        const Long64_t total = hi - lo;
        const Long64_t targetSpan = std::max<Long64_t>(1, (total + nChunks - 1) / nChunks);
        std::vector<std::pair<Long64_t, Long64_t>> out;
        Long64_t segStart = lo;
        for (size_t i = 1; i < boundaries.size(); ++i) {
            const Long64_t b = boundaries[i];
            if ((b - segStart) >= targetSpan || i + 1 == boundaries.size()) {
                out.emplace_back(segStart, b);
                segStart = b;
            }
        }
        if (segStart < hi) out.emplace_back(segStart, hi);
        return out;
    }

    void open(const std::string& fpath,
              bool isMC,
              bool isGenie,
              Long64_t firstEntry = 0,
              Long64_t lastEntry = -1,
              Long64_t cacheBytes = ScannerIo::kDefaultTreeCacheBytes) {
        close();
        m_isMC = isMC;
        m_isGenie = isGenie;
        const std::string openPath = ScannerIo::normalizeEosToXrootd(fpath);
        m_file.reset(TFile::Open(openPath.c_str(), "READ"));
        if (!m_file || m_file->IsZombie()) {
            throw std::runtime_error("TwoStagePhysReader cannot open ROOT file: " + fpath);
        }
        m_tree = m_file->Get<TTree>("nt");
        if (!m_tree) {
            throw std::runtime_error("TwoStagePhysReader missing 'nt' tree in: " + fpath);
        }
        m_nEntries = m_tree->GetEntries();
        if (m_nEntries <= 0) return;

        // Fast zero-JIT schema probe on the already-open tree
        const auto probe = ScannerIo::probeSchemaFast(
            m_tree, {"eventID", "BCID", "eventTime", "Track_nLayers"});
        m_schema = PhysSchema{};
        m_schema.hasVetoSt = probe.has("VetoSt10_raw_charge");
        m_schema.hasTimeNotLocaltime = !probe.has("VetoNu0_localtime") && probe.has("VetoNu0_time");
        m_schema.hasNativeVeto11 = probe.has("Veto11_raw_charge") || probe.has("VetoSt11_raw_charge");
        m_schema.hasPreshower23 = probe.has("Preshower2_raw_charge") && probe.has("Preshower3_raw_charge");
        m_schema.hasMuon = probe.has("Muon0_raw_charge") && probe.has("Muon1_raw_charge") &&
                           probe.has("Track_X_atMuon1") && probe.has("Track_X_atMuon2");
        m_schema.hasBcidTrig = probe.has("VetoNu0_bcidtime") && probe.has("VetoNu0_triggertime");
        m_schema.hasReducedCharge = probe.has("VetoNu0_reduced_charge") && probe.has("VetoNu1_reduced_charge");
        m_schema.hasVetoGm = probe.has("VetoGm0_raw_charge") && probe.has("VetoGm1_raw_charge");
        m_schema.hasInboundB1 = probe.has("distanceToInboundB1");
        m_schema.hasUnpairedB1 = probe.has("distanceToUnpairedB1");
        m_schema.hasUnpairedB2 = probe.has("distanceToUnpairedB2");
        m_schema.hasTruth = probe.has("truth_pdg") && probe.has("truth_dec_z") && probe.has("truth_pz");
        m_schema.hasCrossingAngle = probe.has("crossingAngle");
        m_schema.hasFillNumber = probe.has("fillNumber");
        m_schema.hasMlFull = isGenie &&
            probe.has("Track_PropagationError") &&
            probe.has("Track_module_eta0") &&
            probe.has("SpacePoint_x") &&
            probe.has("Calo0_E_EM");
        m_schema.eventIDType = probe.has("eventID") ? probe.typeOf("eventID", "Int_t") : "Int_t";
        m_schema.bcidType = probe.has("BCID") ? probe.typeOf("BCID", "") : "";
        m_schema.eventTimeType = probe.has("eventTime") ? probe.typeOf("eventTime", "UInt_t") : "UInt_t";
        m_schema.nLayersType = probe.typeOf("Track_nLayers", "vector<unsigned int>");

        if (isGenie && probe.has("Calo0_charge") && probe.has("Calo0_E_EM") && probe.has("Calo0_status")) {
            const int firstRunVal = ScannerIo::readFirstPositiveRunFast(m_tree, 2048);
            FlexFloatBranch brQ, brE;
            FlexIntBranch brS;
            brQ.bind(m_tree, "Calo0_charge");
            brE.bind(m_tree, "Calo0_E_EM");
            brS.bind(m_tree, "Calo0_status");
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
                        m_schema.calo01LgScale = 1.0;
                        detected = true;
                        break;
                    } else if (std::abs(ratio - r03) / r03 < 1e-4) {
                        m_schema.calo01LgScale = kScale03Over01;
                        detected = true;
                        break;
                    }
                }
            }
            m_tree->ResetBranchAddresses();
            if (!detected) {
                m_schema.calo01LgScale = (firstRunVal >= 200080 && firstRunVal <= 200090) ? 1.0 : kScale03Over01;
            }
        }

        // Disable all branches first; bind strictly active Stage-1, Stage-1c, Stage-2, Stage-3 branches
        m_tree->SetBranchStatus("*", 0);
        std::vector<std::string> cachedBranches;
        cachedBranches.reserve(180);

        auto enableAndCache = [&](const std::string& bname, bool addToCache) -> bool {
            if (!m_tree->GetBranch(bname.c_str())) return false;
            m_tree->SetBranchStatus(bname.c_str(), 1);
            if (addToCache) cachedBranches.push_back(bname);
            return true;
        };

        auto bindInt = [&](FlexIntBranch& br, const std::string& bname, bool addToCache = true) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };
        auto bindFlt = [&](FlexFloatBranch& br, const std::string& bname, bool addToCache = true) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };
        auto bindVecD = [&](VecBranch<double>& br, const std::string& bname, bool addToCache = true) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };
        auto bindVecI = [&](VecBranch<int>& br, const std::string& bname, bool addToCache = true) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };
        auto bindVecU = [&](VecBranch<unsigned int>& br, const std::string& bname, bool addToCache = true) {
            if (enableAndCache(bname, addToCache)) br.bind(m_tree, bname);
        };

        // ── Stage-1 PREWHERE scalars ──────────────────────────────────────────
        bindInt(m_brRun, "run");
        bindInt(m_brEventID, "eventID");
        if (!isMC) bindInt(m_brEventTime, "eventTime");
        if (!m_schema.bcidType.empty()) bindInt(m_brBcid, "BCID");
        bindInt(m_brDistColl, "distanceToCollidingBCID");
        if (m_schema.hasInboundB1) bindInt(m_brDistInB1, "distanceToInboundB1");
        if (m_schema.hasUnpairedB1) bindInt(m_brDistUnpB1, "distanceToUnpairedB1");
        if (m_schema.hasUnpairedB2) bindInt(m_brDistUnpB2, "distanceToUnpairedB2");
        bindInt(m_brInputBits, "inputBits");
        bindInt(m_brLongTracks, "longTracks");
        if (m_schema.hasCrossingAngle) bindFlt(m_brCrossingAngle, "crossingAngle");
        if (m_schema.hasFillNumber) bindInt(m_brFillNumber, "fillNumber");

        // ── Stage-1c GENIE truth ──────────────────────────────────────────────
        if (isGenie && m_schema.hasTruth) {
            bindVecI(m_brTruthPdg, "truth_pdg");
            bindVecD(m_brTruthPx, "truth_px");
            bindVecD(m_brTruthPy, "truth_py");
            bindVecD(m_brTruthPz, "truth_pz");
            bindVecD(m_brTruthM, "truth_m");
            bindVecD(m_brTruthProdX, "truth_prod_x");
            bindVecD(m_brTruthProdY, "truth_prod_y");
            bindVecD(m_brTruthProdZ, "truth_prod_z");
            bindVecD(m_brTruthDecX, "truth_dec_x");
            bindVecD(m_brTruthDecY, "truth_dec_y");
            bindVecD(m_brTruthDecZ, "truth_dec_z");
        }

        // ── Stage-2 Track vectors ─────────────────────────────────────────────
        bindVecD(m_brTrkPz0, "Track_pz0");
        bindVecD(m_brTrkP0, "Track_p0");
        bindVecD(m_brTrkPx0, "Track_px0");
        bindVecD(m_brTrkPy0, "Track_py0");
        m_nLayersIsUnsigned = ScannerIo::isUnsignedTypeName(m_schema.nLayersType);
        if (m_nLayersIsUnsigned) bindVecU(m_brTrkNLayersU, "Track_nLayers");
        else                     bindVecI(m_brTrkNLayersI, "Track_nLayers");
        bindVecD(m_brTrkNDof, "Track_nDoF");
        bindVecD(m_brTrkChi2, "Track_Chi2");
        bindVecD(m_brTrkRMax, "Track_r_atMaxRadius");

        constexpr std::array<const char*, 8> kPlaneSuf = {{
            "VetoNu", "VetoStation1", "VetoStation2", "Trig",
            "Preshower1", "Preshower2", "Muon1", "Muon2"
        }};
        for (int p = 0; p < 8; ++p) {
            bindVecD(m_brTrkX[p], std::string("Track_X_at") + kPlaneSuf[p]);
            bindVecD(m_brTrkY[p], std::string("Track_Y_at") + kPlaneSuf[p]);
        }

        // Bind Track_charge unconditionally for Data, FLUKA, and GENIE (polymorphic int/double)
        if (m_tree->GetBranch("Track_charge")) {
            const std::string ctn = ScannerIo::getBranchTypeNameFast(m_tree, "Track_charge", "vector<int>");
            m_chargeIsDouble = (ctn.find("double") != std::string::npos || ctn.find("Double") != std::string::npos);
            if (m_chargeIsDouble) bindVecD(m_brTrkChargeD, "Track_charge");
            else                  bindVecI(m_brTrkChargeI, "Track_charge");
        }

        if (isGenie) {
            bindVecD(m_brTrkX0, "Track_x0");
            bindVecD(m_brTrkY0, "Track_y0");
            bindVecD(m_brTrkZ0, "Track_z0");
            bindVecD(m_brTrkXCalo, "Track_X_atCalo");
            bindVecD(m_brTrkYCalo, "Track_Y_atCalo");
            bindVecD(m_brTrkP1, "Track_p1");
            bindVecD(m_brTrkPx1, "Track_px1");
            bindVecD(m_brTrkPy1, "Track_py1");
            bindVecD(m_brTrkPz1, "Track_pz1");
            bindVecD(m_brTrkX1, "Track_x1");
            bindVecD(m_brTrkY1, "Track_y1");
            bindVecD(m_brTrkZ1, "Track_z1");
            bindVecI(m_brTrkModEta0, "Track_module_eta0");
            bindVecI(m_brTrkModPhi0, "Track_module_phi0");
            bindVecD(m_brTrkZMaxR, "Track_z_atMaxRadius");
            bindVecI(m_brTkTPdg, "t_pdg");
            bindVecI(m_brTkTPdgPar, "t_pdg_parent");
            bindVecI(m_brTkTBPar, "t_barcode_parent");
            bindInt(m_brTruthBarcode, "truthBarcode");
        }

        // ── Stage-2 Scintillators (16 raw PMTs + reduced charge + VetoGm) ────
        const std::string vPfx = m_schema.hasVetoSt ? "VetoSt" : "Veto";
        const std::string timeSuf = m_schema.hasTimeNotLocaltime ? "_time" : "_localtime";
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
            bindInt(m_brPmtStatus[i], p + "_status");
            if (m_schema.hasBcidTrig) {
                bindFlt(m_brPmtBcid[i], p + "_bcidtime");
                bindFlt(m_brPmtTrig[i], p + "_triggertime");
            }
            bindFlt(m_brPmtLoc[i], p + timeSuf);
            bindFlt(m_brPmtRawQ[i], p + "_raw_charge");
            bindFlt(m_brPmtWidth[i], p + "_width");
            bindFlt(m_brPmtChg[i], p + "_charge");
        }
        if (m_schema.hasReducedCharge) {
            bindFlt(m_brVn0RedQ, "VetoNu0_reduced_charge");
            bindFlt(m_brVn1RedQ, "VetoNu1_reduced_charge");
        }
        if (m_schema.hasVetoGm) {
            for (int g = 0; g < 2; ++g) {
                const std::string gp = "VetoGm" + std::to_string(g);
                bindInt(m_brGmStatus[g], gp + "_status");
                if (m_schema.hasBcidTrig) {
                    bindFlt(m_brGmBcid[g], gp + "_bcidtime");
                    bindFlt(m_brGmTrig[g], gp + "_triggertime");
                }
                bindFlt(m_brGmLoc[g], gp + timeSuf);
                bindFlt(m_brGmRawQ[g], gp + "_raw_charge");
                bindFlt(m_brGmChg[g], gp + "_charge");
                bindFlt(m_brGmWidth[g], gp + "_width");
            }
        }

        // ── Stage-3 GENIE heavy ML branches (OMITTED from TTreeCache! Trap C3) ─
        if (isGenie) {
            bindInt(m_brNClust[0], "nClusters0", false);
            bindInt(m_brNClust[1], "nClusters1", false);
            bindInt(m_brNClust[2], "nClusters2", false);
            bindInt(m_brNClust[3], "nClusters3", false);
            bindInt(m_brSpacePoints, "SpacePoints", false);
            bindInt(m_brTrackSegments, "TrackSegments", false);
            bindInt(m_brPropErr, "Track_PropagationError", false);
            for (int c = 0; c < 4; ++c) {
                const std::string cp = "Calo" + std::to_string(c);
                bindFlt(m_brCaloE[c], cp + "_E_EM", false);
                bindInt(m_brCaloStatus[c], cp + "_status", false);
            }
            // SpacePoint_x/y strictly NOT added to TTreeCache (skips ~73.7% of baskets!)
            bindVecD(m_brSpX, "SpacePoint_x", false);
            bindVecD(m_brSpY, "SpacePoint_y", false);
        }

        const Long64_t lo = std::max<Long64_t>(0, firstEntry);
        const Long64_t hi = (lastEntry >= 0 && lastEntry < m_nEntries) ? lastEntry : m_nEntries;
        // CRITICAL: configureTreeCache creates TTreeCache FIRST; SetCacheEntryRange is inclusive on emax!
        ScannerIo::configureTreeCache(m_tree, cachedBranches, cacheBytes);
        if (lo < hi) {
            m_tree->SetCacheEntryRange(lo, hi - 1);
        }
    }

    void resetAllBranches() {
        m_brRun.reset(); m_brEventID.reset(); m_brEventTime.reset(); m_brBcid.reset();
        m_brDistColl.reset(); m_brDistInB1.reset(); m_brDistUnpB1.reset(); m_brDistUnpB2.reset();
        m_brInputBits.reset(); m_brLongTracks.reset(); m_brFillNumber.reset(); m_brCrossingAngle.reset();

        m_brTruthPdg.reset();
        m_brTruthPx.reset(); m_brTruthPy.reset(); m_brTruthPz.reset(); m_brTruthM.reset();
        m_brTruthProdX.reset(); m_brTruthProdY.reset(); m_brTruthProdZ.reset();
        m_brTruthDecX.reset(); m_brTruthDecY.reset(); m_brTruthDecZ.reset();

        m_brTrkPz0.reset(); m_brTrkP0.reset(); m_brTrkPx0.reset(); m_brTrkPy0.reset();
        m_brTrkNLayersU.reset(); m_brTrkNLayersI.reset();
        m_brTrkNDof.reset(); m_brTrkChi2.reset(); m_brTrkRMax.reset();
        for (int p = 0; p < 8; ++p) { m_brTrkX[p].reset(); m_brTrkY[p].reset(); }
        m_brTrkChargeI.reset(); m_brTrkChargeD.reset();
        m_chargeIsDouble = false;
        m_brTrkModEta0.reset(); m_brTrkModPhi0.reset();
        m_brTrkX0.reset(); m_brTrkY0.reset(); m_brTrkZ0.reset();
        m_brTrkXCalo.reset(); m_brTrkYCalo.reset();
        m_brTrkP1.reset(); m_brTrkPx1.reset(); m_brTrkPy1.reset(); m_brTrkPz1.reset();
        m_brTrkX1.reset(); m_brTrkY1.reset(); m_brTrkZ1.reset(); m_brTrkZMaxR.reset();
        m_brTkTPdg.reset(); m_brTkTPdgPar.reset(); m_brTkTBPar.reset();
        m_brTruthBarcode.reset();

        for (int i = 0; i < 16; ++i) {
            m_brPmtStatus[i].reset();
            m_brPmtBcid[i].reset(); m_brPmtTrig[i].reset(); m_brPmtLoc[i].reset();
            m_brPmtRawQ[i].reset(); m_brPmtWidth[i].reset(); m_brPmtChg[i].reset();
        }
        m_brVn0RedQ.reset(); m_brVn1RedQ.reset();
        for (int g = 0; g < 2; ++g) {
            m_brGmStatus[g].reset();
            m_brGmBcid[g].reset(); m_brGmTrig[g].reset(); m_brGmLoc[g].reset();
            m_brGmRawQ[g].reset(); m_brGmChg[g].reset(); m_brGmWidth[g].reset();
        }
        for (int c = 0; c < 4; ++c) {
            m_brNClust[c].reset();
            m_brCaloE[c].reset();
            m_brCaloStatus[c].reset();
        }
        m_brSpacePoints.reset(); m_brTrackSegments.reset(); m_brPropErr.reset();
        m_brSpX.reset(); m_brSpY.reset();
    }

    void close() {
        resetAllBranches();
        if (m_tree) {
            m_tree->ResetBranchAddresses();
            m_tree = nullptr;
        }
        m_file.reset();
        m_nEntries = 0;
    }

    Long64_t numEntries() const noexcept { return m_nEntries; }
    const PhysSchema& schema() const noexcept { return m_schema; }

    void readStage1(Long64_t entry, Stage1Scalars& out) {
        m_brRun.getEntry(entry);
        m_brEventID.getEntry(entry);
        if (m_brEventTime.bound()) m_brEventTime.getEntry(entry);
        if (m_brBcid.bound()) m_brBcid.getEntry(entry);
        if (m_brDistColl.bound()) m_brDistColl.getEntry(entry);
        if (m_brDistInB1.bound()) m_brDistInB1.getEntry(entry);
        if (m_brDistUnpB1.bound()) m_brDistUnpB1.getEntry(entry);
        if (m_brDistUnpB2.bound()) m_brDistUnpB2.getEntry(entry);
        if (m_brInputBits.bound()) m_brInputBits.getEntry(entry);
        if (m_brLongTracks.bound()) m_brLongTracks.getEntry(entry);
        if (m_brCrossingAngle.bound()) m_brCrossingAngle.getEntry(entry);
        if (m_brFillNumber.bound()) m_brFillNumber.getEntry(entry);

        out.run = m_brRun.asI32(0);
        out.eventID_u64 = m_brEventID.asEventIdU64(0ull);
        out.eventTime = m_brEventTime.asI64(0ll);
        out.bcid = m_brBcid.asI32(-1);
        out.distColl = m_brDistColl.asI32(0);
        out.distInB1 = m_brDistInB1.asI32(-9999);
        out.distUnpB1 = m_brDistUnpB1.asI32(-9999);
        out.distUnpB2 = m_brDistUnpB2.asI32(-9999);
        out.inputBits = m_brInputBits.asI32(0);
        out.longTracks = m_brLongTracks.asI32(0);
        out.crossingAngle = m_brCrossingAngle.asFloat(0.0f);
        out.fillNumber = m_brFillNumber.asI32(-1);
    }

    void readStage1bVetoNu(Long64_t entry, Stage1bVetoNu& out) {
        for (int i = 0; i < 2; ++i) {
            m_brPmtStatus[i].getEntry(entry);
            m_brPmtRawQ[i].getEntry(entry);
            m_brPmtWidth[i].getEntry(entry);
            if (m_brPmtBcid[i].bound()) m_brPmtBcid[i].getEntry(entry);
            if (m_brPmtTrig[i].bound()) m_brPmtTrig[i].getEntry(entry);
            if (m_brPmtLoc[i].bound()) m_brPmtLoc[i].getEntry(entry);

            out.status[i] = m_brPmtStatus[i].asI32(-1);
            out.rawCharge[i] = m_brPmtRawQ[i].asFloat(0.0f);
            out.width[i] = m_brPmtWidth[i].asFloat(0.0f);
            out.bcidTime[i] = m_brPmtBcid[i].asFloat(0.0f);
            out.trigTime[i] = m_brPmtTrig[i].asFloat(0.0f);
            out.locTime[i] = m_brPmtLoc[i].asFloat(0.0f);
        }
    }

    /**
     * For the <0.5% NonColl longTracks==0 events with VetoNu raw_charge >= 30 pC,
     * read all 16 raw scintillator PMT branches (skipping Track_* vectors) so
     * calibrateDataEvent has downstream anchors for exact B5 accidental timing!
     */
    void readStage1bAllScint(Long64_t entry, Stage2RawScint& scintOut) {
        for (int i = 0; i < 16; ++i) {
            if (m_brPmtStatus[i].bound()) m_brPmtStatus[i].getEntry(entry);
            if (m_brPmtBcid[i].bound()) m_brPmtBcid[i].getEntry(entry);
            if (m_brPmtTrig[i].bound()) m_brPmtTrig[i].getEntry(entry);
            if (m_brPmtLoc[i].bound()) m_brPmtLoc[i].getEntry(entry);
            if (m_brPmtRawQ[i].bound()) m_brPmtRawQ[i].getEntry(entry);
            if (m_brPmtWidth[i].bound()) m_brPmtWidth[i].getEntry(entry);
            if (m_brPmtChg[i].bound()) m_brPmtChg[i].getEntry(entry);

            scintOut.status[i] = m_brPmtStatus[i].asI32(-1);
            scintOut.bcidTime[i] = m_brPmtBcid[i].asFloat(0.0f);
            scintOut.trigTime[i] = m_brPmtTrig[i].asFloat(0.0f);
            scintOut.locTime[i] = m_brPmtLoc[i].asFloat(0.0f);
            scintOut.rawCharge[i] = m_brPmtRawQ[i].asFloat(0.0f);
            scintOut.width[i] = m_brPmtWidth[i].asFloat(0.0f);
            scintOut.charge[i] = m_brPmtChg[i].asFloat(0.0f);
        }
        scintOut.vn0RedCharge = -1.0f;
        scintOut.vn1RedCharge = -1.0f;
    }

    void readStage1cGenieTruth(Long64_t entry, Stage1cGenieTruth& out) {
        out.pdg = m_brTruthPdg.getEntry(entry);
        out.px = m_brTruthPx.getEntry(entry);
        out.py = m_brTruthPy.getEntry(entry);
        out.pz = m_brTruthPz.getEntry(entry);
        out.m = m_brTruthM.getEntry(entry);
        out.prodX = m_brTruthProdX.getEntry(entry);
        out.prodY = m_brTruthProdY.getEntry(entry);
        out.prodZ = m_brTruthProdZ.getEntry(entry);
        out.decX = m_brTruthDecX.getEntry(entry);
        out.decY = m_brTruthDecY.getEntry(entry);
        out.decZ = m_brTruthDecZ.getEntry(entry);
    }

    void readStage2Payload(Long64_t entry, Stage2TracksView& trkOut, Stage2RawScint& scintOut) {
        trkOut.pz0 = m_brTrkPz0.getEntry(entry);
        trkOut.p0 = m_brTrkP0.getEntry(entry);
        trkOut.px0 = m_brTrkPx0.getEntry(entry);
        trkOut.py0 = m_brTrkPy0.getEntry(entry);
        trkOut.nLayersIsUnsigned = m_nLayersIsUnsigned;
        if (m_nLayersIsUnsigned) {
            trkOut.nLayersU = m_brTrkNLayersU.getEntry(entry);
            trkOut.nLayersI = nullptr;
        } else {
            trkOut.nLayersI = m_brTrkNLayersI.getEntry(entry);
            trkOut.nLayersU = nullptr;
        }
        trkOut.ndof = m_brTrkNDof.getEntry(entry);
        trkOut.chi2 = m_brTrkChi2.getEntry(entry);
        trkOut.rmax = m_brTrkRMax.getEntry(entry);
        for (int p = 0; p < 8; ++p) {
            trkOut.trkX[p] = m_brTrkX[p].getEntry(entry);
            trkOut.trkY[p] = m_brTrkY[p].getEntry(entry);
        }

        trkOut.chargeIsDouble = m_chargeIsDouble;
        if (m_chargeIsDouble) {
            trkOut.chargeD = m_brTrkChargeD.bound() ? m_brTrkChargeD.getEntry(entry) : nullptr;
            trkOut.chargeI = nullptr;
        } else {
            trkOut.chargeI = m_brTrkChargeI.bound() ? m_brTrkChargeI.getEntry(entry) : nullptr;
            trkOut.chargeD = nullptr;
        }

        if (m_isGenie) {
            trkOut.x0 = m_brTrkX0.getEntry(entry);
            trkOut.y0 = m_brTrkY0.getEntry(entry);
            trkOut.z0 = m_brTrkZ0.getEntry(entry);
            trkOut.xCalo = m_brTrkXCalo.getEntry(entry);
            trkOut.yCalo = m_brTrkYCalo.getEntry(entry);
            trkOut.p1 = m_brTrkP1.getEntry(entry);
            trkOut.px1 = m_brTrkPx1.getEntry(entry);
            trkOut.py1 = m_brTrkPy1.getEntry(entry);
            trkOut.pz1 = m_brTrkPz1.getEntry(entry);
            trkOut.x1 = m_brTrkX1.getEntry(entry);
            trkOut.y1 = m_brTrkY1.getEntry(entry);
            trkOut.z1 = m_brTrkZ1.getEntry(entry);
            trkOut.moduleEta0 = m_brTrkModEta0.getEntry(entry);
            trkOut.modulePhi0 = m_brTrkModPhi0.getEntry(entry);
            trkOut.zAtMaxRadius = m_brTrkZMaxR.getEntry(entry);
            trkOut.tkTruthPdg = m_brTkTPdg.getEntry(entry);
            trkOut.tkTruthPdgParent = m_brTkTPdgPar.getEntry(entry);
            trkOut.tkTruthBarcodeParent = m_brTkTBPar.getEntry(entry);
            m_brTruthBarcode.getEntry(entry);
            trkOut.truthBarcode = m_brTruthBarcode.asI32(-1);
        }

        for (int i = 0; i < 16; ++i) {
            m_brPmtStatus[i].getEntry(entry);
            if (m_brPmtBcid[i].bound()) m_brPmtBcid[i].getEntry(entry);
            if (m_brPmtTrig[i].bound()) m_brPmtTrig[i].getEntry(entry);
            m_brPmtLoc[i].getEntry(entry);
            m_brPmtRawQ[i].getEntry(entry);
            m_brPmtWidth[i].getEntry(entry);
            m_brPmtChg[i].getEntry(entry);

            scintOut.status[i] = m_brPmtStatus[i].asI32(-1);
            scintOut.bcidTime[i] = m_brPmtBcid[i].asFloat(0.0f);
            scintOut.trigTime[i] = m_brPmtTrig[i].asFloat(0.0f);
            scintOut.locTime[i] = m_brPmtLoc[i].asFloat(0.0f);
            scintOut.rawCharge[i] = m_brPmtRawQ[i].asFloat(0.0f);
            scintOut.width[i] = m_brPmtWidth[i].asFloat(0.0f);
            scintOut.charge[i] = m_brPmtChg[i].asFloat(0.0f);
        }

        if (m_schema.hasReducedCharge) {
            m_brVn0RedQ.getEntry(entry);
            m_brVn1RedQ.getEntry(entry);
            scintOut.vn0RedCharge = m_brVn0RedQ.asFloat(-1.0f);
            scintOut.vn1RedCharge = m_brVn1RedQ.asFloat(-1.0f);
        } else {
            scintOut.vn0RedCharge = -1.0f;
            scintOut.vn1RedCharge = -1.0f;
        }

        const float kNaNF = std::numeric_limits<float>::quiet_NaN();
        if (m_schema.hasVetoGm) {
            for (int g = 0; g < 2; ++g) {
                m_brGmStatus[g].getEntry(entry);
                if (m_brGmBcid[g].bound()) m_brGmBcid[g].getEntry(entry);
                if (m_brGmTrig[g].bound()) m_brGmTrig[g].getEntry(entry);
                m_brGmLoc[g].getEntry(entry);
                m_brGmRawQ[g].getEntry(entry);
                m_brGmChg[g].getEntry(entry);
                m_brGmWidth[g].getEntry(entry);

                scintOut.gmStatus[g] = m_brGmStatus[g].asI32(-1);
                scintOut.gmBcidTime[g] = m_brGmBcid[g].asFloat(kNaNF);
                scintOut.gmTrigTime[g] = m_brGmTrig[g].asFloat(kNaNF);
                scintOut.gmLocTime[g] = m_brGmLoc[g].asFloat(kNaNF);
                scintOut.gmRawCharge[g] = m_brGmRawQ[g].asFloat(kNaNF);
                scintOut.gmCharge[g] = m_brGmChg[g].asFloat(kNaNF);
                scintOut.gmWidth[g] = m_brGmWidth[g].asFloat(kNaNF);
            }
        } else {
            scintOut.gmStatus = {{-1, -1}};
            scintOut.gmBcidTime = {{kNaNF, kNaNF}};
            scintOut.gmTrigTime = {{kNaNF, kNaNF}};
            scintOut.gmLocTime = {{kNaNF, kNaNF}};
            scintOut.gmRawCharge = {{kNaNF, kNaNF}};
            scintOut.gmCharge = {{kNaNF, kNaNF}};
            scintOut.gmWidth = {{kNaNF, kNaNF}};
        }
    }

    void readStage3GenieMl(Long64_t entry, Stage3GenieMl& out) {
        for (int c = 0; c < 4; ++c) m_brNClust[c].getEntry(entry);
        m_brSpacePoints.getEntry(entry);
        m_brTrackSegments.getEntry(entry);
        m_brPropErr.getEntry(entry);
        for (int c = 0; c < 4; ++c) {
            m_brCaloE[c].getEntry(entry);
            m_brCaloStatus[c].getEntry(entry);
        }
        out.nClusters0 = m_brNClust[0].asI32(-1);
        out.nClusters1 = m_brNClust[1].asI32(-1);
        out.nClusters2 = m_brNClust[2].asI32(-1);
        out.nClusters3 = m_brNClust[3].asI32(-1);
        out.spacePoints = m_brSpacePoints.asI32(-1);
        out.trackSegments = m_brTrackSegments.asI32(-1);
        out.propError = m_brPropErr.asI32(-1);
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        for (int c = 0; c < 4; ++c) {
            out.caloE[c] = m_brCaloE[c].asDouble(kNaN);
            out.caloStatus[c] = m_brCaloStatus[c].asI32(-1);
        }
        out.spacePointX = m_brSpX.getEntry(entry);
        out.spacePointY = m_brSpY.getEntry(entry);
    }

private:
    std::unique_ptr<TFile> m_file;
    TTree* m_tree{nullptr};
    Long64_t m_nEntries{0};
    bool m_isMC{false};
    bool m_isGenie{false};
    bool m_nLayersIsUnsigned{true};
    bool m_chargeIsDouble{false};
    PhysSchema m_schema;

    // Stage 1
    FlexIntBranch m_brRun, m_brEventID, m_brEventTime, m_brBcid;
    FlexIntBranch m_brDistColl, m_brDistInB1, m_brDistUnpB1, m_brDistUnpB2;
    FlexIntBranch m_brInputBits, m_brLongTracks, m_brFillNumber;
    FlexFloatBranch m_brCrossingAngle;

    // Stage 1c GENIE truth
    VecBranch<int> m_brTruthPdg;
    VecBranch<double> m_brTruthPx, m_brTruthPy, m_brTruthPz, m_brTruthM;
    VecBranch<double> m_brTruthProdX, m_brTruthProdY, m_brTruthProdZ;
    VecBranch<double> m_brTruthDecX, m_brTruthDecY, m_brTruthDecZ;

    // Stage 2 tracks
    VecBranch<double> m_brTrkPz0, m_brTrkP0, m_brTrkPx0, m_brTrkPy0;
    VecBranch<unsigned int> m_brTrkNLayersU;
    VecBranch<int> m_brTrkNLayersI;
    VecBranch<double> m_brTrkNDof, m_brTrkChi2, m_brTrkRMax;
    std::array<VecBranch<double>, 8> m_brTrkX, m_brTrkY;
    VecBranch<int> m_brTrkChargeI, m_brTrkModEta0, m_brTrkModPhi0;
    VecBranch<double> m_brTrkChargeD;
    VecBranch<double> m_brTrkX0, m_brTrkY0, m_brTrkZ0, m_brTrkXCalo, m_brTrkYCalo;
    VecBranch<double> m_brTrkP1, m_brTrkPx1, m_brTrkPy1, m_brTrkPz1;
    VecBranch<double> m_brTrkX1, m_brTrkY1, m_brTrkZ1, m_brTrkZMaxR;
    VecBranch<int> m_brTkTPdg, m_brTkTPdgPar, m_brTkTBPar;
    FlexIntBranch m_brTruthBarcode;

    // Stage 2 scintillators
    std::array<FlexIntBranch, 16> m_brPmtStatus;
    std::array<FlexFloatBranch, 16> m_brPmtBcid, m_brPmtTrig, m_brPmtLoc;
    std::array<FlexFloatBranch, 16> m_brPmtRawQ, m_brPmtWidth, m_brPmtChg;
    FlexFloatBranch m_brVn0RedQ, m_brVn1RedQ;
    std::array<FlexIntBranch, 2> m_brGmStatus;
    std::array<FlexFloatBranch, 2> m_brGmBcid, m_brGmTrig, m_brGmLoc;
    std::array<FlexFloatBranch, 2> m_brGmRawQ, m_brGmChg, m_brGmWidth;

    // Stage 3 GENIE ML
    std::array<FlexIntBranch, 4> m_brNClust;
    FlexIntBranch m_brSpacePoints, m_brTrackSegments, m_brPropErr;
    std::array<FlexFloatBranch, 4> m_brCaloE;
    std::array<FlexIntBranch, 4> m_brCaloStatus;
    VecBranch<double> m_brSpX, m_brSpY;
};

} // namespace UnifiedTiming

#endif // TWO_STAGE_PHYS_READER_H
