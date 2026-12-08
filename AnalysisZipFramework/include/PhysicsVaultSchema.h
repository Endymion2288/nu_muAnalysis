#ifndef PHYSICS_VAULT_SCHEMA_H
#define PHYSICS_VAULT_SCHEMA_H

#include "ScannerIoUtils.h"
#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"

#include <TFile.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace UnifiedTiming {

inline constexpr int kVaultFormatVersion = 1;

/**
 * Vault partition tags stored in VaultPhysicsEvent::vault_partition.
 */
enum VaultPartitionId : uint8_t {
    VAULT_V1_LEDGER = 1,
    VAULT_V2_T1_CALIB = 2,
    VAULT_V3_DATA_DISJOINT = 3,
    VAULT_V4_DATA_TAILS_PROMPT = 4,
    VAULT_V5_DCTR_LOWPZ = 5,
    VAULT_V6_FLUKA_MC = 6,
    VAULT_V7_GENIE_MC = 7,
};

/**
 * Bitmask tags describing why a Data row entered V3/V4/V5.
 */
inline constexpr uint16_t kVaultFlagSrZoneA        = 1u << 0;
inline constexpr uint16_t kVaultFlagCrEdgeVn       = 1u << 1;
inline constexpr uint16_t kVaultFlagCrHaloVn       = 1u << 2;
inline constexpr uint16_t kVaultFlagNonColl        = 1u << 3;
inline constexpr uint16_t kVaultFlagCosmic         = 1u << 4;
inline constexpr uint16_t kVaultFlagOneHit         = 1u << 5;
inline constexpr uint16_t kVaultFlagTimingTail     = 1u << 6;
inline constexpr uint16_t kVaultFlagPromptAnchor   = 1u << 7;
inline constexpr uint16_t kVaultFlagCrLowPz        = 1u << 8;
inline constexpr uint16_t kVaultFlagHasAuxRedQ     = 1u << 9;
inline constexpr uint16_t kVaultFlagBrokenPsP0013  = 1u << 10;
inline constexpr uint16_t kVaultFlagHasVetoGm      = 1u << 11;
inline constexpr uint16_t kVaultFlagHasNativeV11   = 1u << 12;
inline constexpr uint16_t kVaultFlagHasPs23        = 1u << 13;
inline constexpr uint16_t kVaultFlagHasMuon        = 1u << 14;
inline constexpr uint16_t kVaultFlagHasNativeRedQ  = 1u << 15;

/**
 * V1: Run/period ledger & exposure denominators (post-blinding aggregates ONLY).
 */
struct VaultV1RunLedgerRow {
    int32_t run{0};
    uint8_t is_mc{0};
    uint8_t is_genie{0};
    uint8_t is_cosmic{0};
    uint8_t has_veto11{0};
    uint8_t has_ps23{0};
    uint8_t has_muon{0};
    uint8_t has_reduced_charge{0};
    uint8_t effective_has_reduced_charge{0};
    uint8_t has_vetogm{0};
    uint8_t broken_ps_p0013{0};
    uint8_t dead_vetonu_hv{0};

    ULong64_t n_total{0};
    ULong64_t n_grl_fail{0};
    ULong64_t n_no_offsets{0};
    ULong64_t n_colliding{0};
    ULong64_t n_non_colliding{0};
    ULong64_t n_colliding_phys_trig{0};
    ULong64_t n_beam1{0};
    ULong64_t n_beam1_phys_trig{0};
    ULong64_t n_unpaired{0};
    ULong64_t n_unpaired_phys_trig{0};
    ULong64_t n_empty{0};
    ULong64_t n_empty_phys_trig{0};
    ULong64_t n_long_trk_coll_trig{0};
    ULong64_t n_trig_bit8{0};
    ULong64_t n_trig_bit16{0};
    ULong64_t n_trig_bit32{0};
    ULong64_t n_trig_bit64{0};
    ULong64_t n_acc_denom_noncoll{0};
    ULong64_t n_acc_denom_beam1{0};
    ULong64_t n_acc_denom_unpaired{0};
    ULong64_t n_acc_denom_empty{0};
    ULong64_t n_acc_vn0_q30{0};
    ULong64_t n_acc_vn1_q30{0};
    ULong64_t n_acc_vnboth_q30{0};
    ULong64_t n_acc_vn0_q40{0};
    ULong64_t n_acc_vn1_q40{0};
    ULong64_t n_acc_vn0_delayed_t1{0};
    ULong64_t n_acc_vn1_delayed_t1{0};
    ULong64_t n_blinded_sr_zoneb{0};
    ULong64_t n_fid_box{0};
    ULong64_t n_fid_lead{0};

    double ca_sum{0.0};
    double ca_sum2{0.0};
    ULong64_t ca_cnt{0};
    int32_t fill_mode{-1};
    ULong64_t fill_mode_cnt{0};
    std::string fill_hist;
    std::string period;
};

/**
 * V2: T1 prescaled 1/2/3-track calibration muons storing RAW uncalibrated timing
 * (strictly post conservative isBlindedSRZoneB(..., hasCalibratedTime=false) == false).
 */
struct VaultV2CalibRecord {
    int32_t run{0};
    Long64_t eventID{0};
    uint8_t is_cat0{0};
    uint8_t is_cat1{0};
    uint8_t is_cat2{0};
    uint8_t is_cat3{0};
    float w0{1.0f};
    float w1{1.0f};
    float w2{1.0f};
    int32_t n_long_tracks{0};
    uint16_t present_mask{0};
    uint8_t valid_pos_mask{0};
    float pz0_lead_gev{0.0f};
    float pz0_sub_gev{0.0f};
    float d12_trig_mm{std::numeric_limits<float>::quiet_NaN()};
    float d12_vn_mm{std::numeric_limits<float>::quiet_NaN()};
    float d12_ps1_mm{std::numeric_limits<float>::quiet_NaN()};
    float trk_x[8]{};
    float trk_y[8]{};
    float sub_x_trig{std::numeric_limits<float>::quiet_NaN()};
    float sub_y_trig{std::numeric_limits<float>::quiet_NaN()};
    float sub_x_vn{std::numeric_limits<float>::quiet_NaN()};
    float sub_y_vn{std::numeric_limits<float>::quiet_NaN()};
    // Raw uncalibrated 14-channel timing (re-unwrappable with ANY new ref_offsets_run3.json)
    float bcid_time[TimingCalib::kNumChannels]{};
    float trig_time[TimingCalib::kNumChannels]{};
    float loc_time[TimingCalib::kNumChannels]{};
    float q_raw[TimingCalib::kNumChannels]{};
    float width[TimingCalib::kNumChannels]{};
    int32_t ch_status[TimingCalib::kNumChannels]{};
    // Raw Timing0..3 individual PMTs for L-R pair slope calibration
    float tpmt_bcid[4]{};
    float tpmt_trig[4]{};
    float tpmt_loc[4]{};
    float tpmt_q[4]{};
    float tpmt_w[4]{};
    int32_t tpmt_status[4]{-1, -1, -1, -1};
};

/**
 * Unified raw-timing physics event stored in V3 (disjoint Data), V4 (Data 1-hit + tails +
 * stratified prompt), V5 (DCTR CR-LowPz), V6 (all lt>=1 FLUKA MC), and V7 (all lt>=1 GENIE MC).
 *
 * ZERO calibration parameters baked in: stores raw 16-PMT timing + Aux reduced charge +
 * track kinematics + VetoGm so warm replay with any new timing_calib/*.json is exact!
 */
struct VaultPhysicsEvent {
    int32_t run{0};
    Long64_t eventID{0};
    Long64_t eventTime{0};
    int32_t bcid{-1};
    int32_t dist_coll{0};
    int32_t dist_in_b1{-9999};
    int32_t dist_unp_b1{-9999};
    int32_t dist_unp_b2{-9999};
    int32_t input_bits{0};
    int32_t long_tracks{0};
    int32_t fill_number{-1};
    float crossing_angle{0.0f};

    uint8_t vault_partition{0};
    uint8_t is_mc{0};
    uint8_t is_genie{0};
    uint8_t is_cosmic{0};
    uint16_t vault_flags{0};
    float vault_weight{1.0f};

    // Lead track kinematics & 8-plane positions
    float lead_pz0_gev{std::numeric_limits<float>::quiet_NaN()};
    float lead_p0_gev{std::numeric_limits<float>::quiet_NaN()};
    float lead_px0_gev{std::numeric_limits<float>::quiet_NaN()};
    float lead_py0_gev{std::numeric_limits<float>::quiet_NaN()};
    float lead_charge{std::numeric_limits<float>::quiet_NaN()};
    uint32_t lead_n_layers{0};
    float lead_ndof{std::numeric_limits<float>::quiet_NaN()};
    float lead_chi2_ndf{std::numeric_limits<float>::quiet_NaN()};
    float lead_r_max{std::numeric_limits<float>::quiet_NaN()};
    float lead_theta_mrad{std::numeric_limits<float>::quiet_NaN()};
    uint8_t valid_pos_mask{0};
    float trk_x[8]{};
    float trk_y[8]{};

    // Downstream charges & pre-resolved Aux/Native VetoNu reduced charge
    float v20_charge{0.0f};
    float v21_charge{0.0f};
    float tim_bot_charge{0.0f};
    float tim_top_charge{0.0f};
    float ps0_charge{0.0f};
    float ps1_charge{0.0f};
    float vn0_red_q_in{-1.0f};
    float vn1_red_q_in{-1.0f};
    uint32_t vn0_aux_flags{0u};
    uint32_t vn1_aux_flags{0u};
    uint8_t aux_state_bits{0u}; // bit0:useAux, bit1:auxFound, bit2:dupConflict, bit3:bcidMis, bit4:hasMeta, bit5:timingOK

    // Raw 16 PMT channels (VetoNu0..1, Veto10..11, Veto20..21, Timing0..3, PS0..3, Muon0..1)
    int32_t pmt_status[16]{};
    float pmt_bcid[16]{};
    float pmt_trig[16]{};
    float pmt_loc[16]{};
    float pmt_q_raw[16]{};
    float pmt_width[16]{};

    // Raw VetoGm0/1 (2025-2026)
    int32_t gm_status[2]{-1, -1};
    float gm_bcid[2]{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    float gm_trig[2]{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    float gm_loc[2]{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    float gm_q_raw[2]{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    float gm_q_chg[2]{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    float gm_width[2]{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
};

/**
 * Optional static Geant4 HITS truth entry joined by (run, eventID) for fast T3 replay.
 */
struct HitsTruthEntry {
    uint32_t run{0u};
    uint64_t eventID{0ull};
    int32_t vn0_lead_pdg{0};
    int32_t vn1_lead_pdg{0};
    int32_t vn0_ancestry{0};
    int32_t vn1_ancestry{0};
    float vn0_quenched_e_mev{std::numeric_limits<float>::quiet_NaN()};
    float vn1_quenched_e_mev{std::numeric_limits<float>::quiet_NaN()};
    float vn0_t_first_ns{std::numeric_limits<float>::quiet_NaN()};
    float vn1_t_first_ns{std::numeric_limits<float>::quiet_NaN()};

    bool operator<(const HitsTruthEntry& o) const noexcept {
        return (run != o.run) ? (run < o.run) : (eventID < o.eventID);
    }
};

struct HitsTruthTable {
    std::vector<HitsTruthEntry> rows;

    const HitsTruthEntry* find(uint32_t run, uint64_t eventID) const noexcept {
        HitsTruthEntry key;
        key.run = run;
        key.eventID = eventID;
        const auto it = std::lower_bound(rows.begin(), rows.end(), key);
        if (it != rows.end() && it->run == run && it->eventID == eventID) {
            return &(*it);
        }
        return nullptr;
    }

    static HitsTruthTable loadFromRoot(const std::string& path, const std::string& treeName = "hits_truth") {
        HitsTruthTable tbl;
        if (path.empty()) return tbl;
        const std::string openPath = ScannerIo::normalizeEosToXrootd(path);
        std::unique_ptr<TFile> tf(TFile::Open(openPath.c_str(), "READ"));
        if (!tf || tf->IsZombie()) {
            throw std::runtime_error("Cannot open HITS truth table: " + path);
        }
        auto* tree = tf->Get<TTree>(treeName.c_str());
        if (!tree) {
            throw std::runtime_error("Missing '" + treeName + "' in HITS truth file: " + path);
        }
        auto bindChecked = [&](const char* name, auto* addr) {
            if (!tree->GetBranch(name)) return;
            const Int_t rc = tree->SetBranchAddress(name, addr);
            if (rc < 0) {
                throw std::runtime_error(std::string("HitsTruthTable: SetBranchAddress failed for '") +
                                         name + "' (rc=" + std::to_string(rc) + ")");
            }
        };

        // Polymorphic run and eventID binding (supports Int_t/UInt_t/Long64_t/ULong64_t/Long_t/ULong_t)
        Int_t rI32 = 0; UInt_t rU32 = 0; Long64_t rI64 = 0; ULong64_t rU64 = 0;
        const std::string rType = ScannerIo::getBranchTypeNameFast(tree, "run", "Int_t");
        int rKind = 0;
        if (tree->GetBranch("run")) {
            if (rType == "UInt_t" || rType == "unsigned int") { rKind = 1; bindChecked("run", &rU32); }
            else if (rType == "Long64_t" || rType == "long long") { rKind = 2; bindChecked("run", &rI64); }
            else if (rType == "ULong64_t" || rType == "unsigned long long") { rKind = 3; bindChecked("run", &rU64); }
            else { rKind = 0; bindChecked("run", &rI32); }
        }

        Int_t eI32 = 0; UInt_t eU32 = 0; Long64_t eI64 = 0; ULong64_t eU64 = 0;
        Long_t eLng = 0; ULong_t eULng = 0;
        const std::string eType = ScannerIo::getBranchTypeNameFast(tree, "eventID", "Long64_t");
        int eKind = 2;
        if (tree->GetBranch("eventID")) {
            if (eType == "Int_t" || eType == "int") { eKind = 0; bindChecked("eventID", &eI32); }
            else if (eType == "UInt_t" || eType == "unsigned int") { eKind = 1; bindChecked("eventID", &eU32); }
            else if (eType == "ULong64_t" || eType == "unsigned long long") { eKind = 3; bindChecked("eventID", &eU64); }
            else if (eType == "Long_t" || eType == "long") { eKind = 4; bindChecked("eventID", &eLng); }
            else if (eType == "ULong_t" || eType == "unsigned long") { eKind = 5; bindChecked("eventID", &eULng); }
            else { eKind = 2; bindChecked("eventID", &eI64); }
        }

        HitsTruthEntry row{};
        bindChecked("vn0_lead_pdg", &row.vn0_lead_pdg);
        bindChecked("vn1_lead_pdg", &row.vn1_lead_pdg);
        bindChecked("vn0_ancestry", &row.vn0_ancestry);
        bindChecked("vn1_ancestry", &row.vn1_ancestry);
        bindChecked("vn0_quenched_e_mev", &row.vn0_quenched_e_mev);
        bindChecked("vn1_quenched_e_mev", &row.vn1_quenched_e_mev);
        bindChecked("vn0_t_first_ns", &row.vn0_t_first_ns);
        bindChecked("vn1_t_first_ns", &row.vn1_t_first_ns);

        const Long64_t nEnt = tree->GetEntries();
        tbl.rows.reserve(static_cast<size_t>(std::max<Long64_t>(0, nEnt)));
        for (Long64_t i = 0; i < nEnt; ++i) {
            if (tree->GetEntry(i) <= 0) continue;
            if (rKind == 1) row.run = static_cast<uint32_t>(rU32);
            else if (rKind == 2) row.run = static_cast<uint32_t>(rI64);
            else if (rKind == 3) row.run = static_cast<uint32_t>(rU64);
            else row.run = static_cast<uint32_t>(rI32);

            if (eKind == 0) row.eventID = static_cast<uint64_t>(static_cast<uint32_t>(eI32));
            else if (eKind == 1) row.eventID = static_cast<uint64_t>(eU32);
            else if (eKind == 3) row.eventID = static_cast<uint64_t>(eU64);
            else if (eKind == 4) row.eventID = static_cast<uint64_t>(eLng);
            else if (eKind == 5) row.eventID = static_cast<uint64_t>(eULng);
            else row.eventID = static_cast<uint64_t>(eI64);
            tbl.rows.push_back(row);
        }
        tree->ResetBranchAddresses();
        std::sort(tbl.rows.begin(), tbl.rows.end());
        return tbl;
    }
};

/**
 * V7: Reconstructed GENIE event extending VaultPhysicsEvent with truth kinematics,
 * all 62 F7 ML features x_ml[62] (eliminating SpacePoint_x/y reads forever!),
 * and optional joined static HITS truth fields.
 */
struct VaultGenieEvent {
    VaultPhysicsEvent base;
    uint8_t genie_class{0};
    uint8_t in_lead_block{0};
    uint8_t primary_valid{0};
    uint8_t confirmed{0};
    uint8_t has_x_ml{0};
    int16_t truth_pdg{0};
    int16_t truth_bin30_m12{-1};
    int16_t truth_bin30_p12{-1};
    float incoming_px_mev{std::numeric_limits<float>::quiet_NaN()};
    float incoming_py_mev{std::numeric_limits<float>::quiet_NaN()};
    float incoming_pz_mev{std::numeric_limits<float>::quiet_NaN()};
    float truth_E_gev{std::numeric_limits<float>::quiet_NaN()};
    float truth_pz_mu_gev{std::numeric_limits<float>::quiet_NaN()};
    float truth_y_inel{std::numeric_limits<float>::quiet_NaN()};
    float truth_x_mm{std::numeric_limits<float>::quiet_NaN()};
    float truth_y_mm{std::numeric_limits<float>::quiet_NaN()};
    float truth_z_mm{std::numeric_limits<float>::quiet_NaN()};
    float truth_r_mm{std::numeric_limits<float>::quiet_NaN()};
    float x_ml[62]{};
    // Optional joined HITS truth fields (0 / NaN when --hits-truth not provided)
    uint8_t has_hits_truth{0};
    int32_t hits_vn0_pdg{0};
    int32_t hits_vn1_pdg{0};
    int32_t hits_vn0_ancestry{0};
    int32_t hits_vn1_ancestry{0};
    float hits_vn0_quenched_e_mev{std::numeric_limits<float>::quiet_NaN()};
    float hits_vn1_quenched_e_mev{std::numeric_limits<float>::quiet_NaN()};
    float hits_vn0_t_first_ns{std::numeric_limits<float>::quiet_NaN()};
    float hits_vn1_t_first_ns{std::numeric_limits<float>::quiet_NaN()};
};

/**
 * Exact S0 SR-ZoneA event record matching ./analysis nt output schema for SR-ZoneA.
 */
struct S0EventRecord {
    int32_t run{0};
    Long64_t eventID{0};
    Long64_t eventTime{0};
    int32_t BCID{-1};
    int32_t fillNumber{-1};
    float crossingAngle{0.0f};
    int32_t distanceToCollidingBCID{0};
    int32_t inputBits{0};
    int32_t longTracks{0};
    double LeadTrack_pz0{0.0};
    double LeadTrack_p0{0.0};
    double LeadTrack_charge{0.0};
    double LeadTrack_qop{0.0};
    uint32_t LeadTrack_nLayers{0};
    double LeadTrack_nDoF{0.0};
    double LeadTrack_Chi2_NDF{0.0};
    double LeadTrack_r_atMaxRadius{0.0};
    double LeadTrack_rIFT{0.0};
    double LeadTrack_rVetoNu{0.0};
    double LeadTrack_Theta{0.0};
    double Lead_Track_Y_atTrig{0.0};
    float Veto20_charge{0.0f};
    float Veto21_charge{0.0f};
    float Timing_charge_bottom{0.0f};
    float Timing_charge_top{0.0f};
    float Timing_charge_total{0.0f};
    float Preshower0_charge{0.0f};
    float Preshower1_charge{0.0f};
    float Preshower0_charge_eff{0.0f};
    float Preshower1_charge_eff{0.0f};
    float VetoNu0_raw_charge{0.0f};
    float VetoNu1_raw_charge{0.0f};
    float VetoNu0_reduced_charge{-1.0f};
    float VetoNu1_reduced_charge{-1.0f};
    int32_t VetoNu0_status{-1};
    int32_t VetoNu1_status{-1};
    double t0_down{std::numeric_limits<double>::quiet_NaN()};
    double sigma_t0_down{std::numeric_limits<double>::quiet_NaN()};
    double VetoNu0_dt{std::numeric_limits<double>::quiet_NaN()};
    double VetoNu1_dt{std::numeric_limits<double>::quiet_NaN()};
    int32_t n_down_used{0};
    int32_t n_down_stations{0};
    uint8_t validReducedVetoNu0Charge{0};
    uint8_t validReducedVetoNu1Charge{0};
    uint8_t AuxLookupSuccess{1};
};

// ── TTree(kZSTD-3) branch binding helpers for VaultPhysicsEvent & VaultGenieEvent ──

inline void attachVaultPhysicsBranchesWrite(TTree* t, VaultPhysicsEvent& ev) {
    t->Branch("run", &ev.run);
    t->Branch("eventID", &ev.eventID);
    t->Branch("eventTime", &ev.eventTime);
    t->Branch("bcid", &ev.bcid);
    t->Branch("dist_coll", &ev.dist_coll);
    t->Branch("dist_in_b1", &ev.dist_in_b1);
    t->Branch("dist_unp_b1", &ev.dist_unp_b1);
    t->Branch("dist_unp_b2", &ev.dist_unp_b2);
    t->Branch("input_bits", &ev.input_bits);
    t->Branch("long_tracks", &ev.long_tracks);
    t->Branch("fill_number", &ev.fill_number);
    t->Branch("crossing_angle", &ev.crossing_angle);
    t->Branch("vault_partition", &ev.vault_partition);
    t->Branch("is_mc", &ev.is_mc);
    t->Branch("is_genie", &ev.is_genie);
    t->Branch("is_cosmic", &ev.is_cosmic);
    t->Branch("vault_flags", &ev.vault_flags);
    t->Branch("vault_weight", &ev.vault_weight);
    t->Branch("lead_pz0_gev", &ev.lead_pz0_gev);
    t->Branch("lead_p0_gev", &ev.lead_p0_gev);
    t->Branch("lead_px0_gev", &ev.lead_px0_gev);
    t->Branch("lead_py0_gev", &ev.lead_py0_gev);
    t->Branch("lead_charge", &ev.lead_charge);
    t->Branch("lead_n_layers", &ev.lead_n_layers);
    t->Branch("lead_ndof", &ev.lead_ndof);
    t->Branch("lead_chi2_ndf", &ev.lead_chi2_ndf);
    t->Branch("lead_r_max", &ev.lead_r_max);
    t->Branch("lead_theta_mrad", &ev.lead_theta_mrad);
    t->Branch("valid_pos_mask", &ev.valid_pos_mask);
    t->Branch("trk_x", ev.trk_x, "trk_x[8]/F");
    t->Branch("trk_y", ev.trk_y, "trk_y[8]/F");
    t->Branch("v20_charge", &ev.v20_charge);
    t->Branch("v21_charge", &ev.v21_charge);
    t->Branch("tim_bot_charge", &ev.tim_bot_charge);
    t->Branch("tim_top_charge", &ev.tim_top_charge);
    t->Branch("ps0_charge", &ev.ps0_charge);
    t->Branch("ps1_charge", &ev.ps1_charge);
    t->Branch("vn0_red_q_in", &ev.vn0_red_q_in);
    t->Branch("vn1_red_q_in", &ev.vn1_red_q_in);
    t->Branch("vn0_aux_flags", &ev.vn0_aux_flags);
    t->Branch("vn1_aux_flags", &ev.vn1_aux_flags);
    t->Branch("aux_state_bits", &ev.aux_state_bits);
    t->Branch("pmt_status", ev.pmt_status, "pmt_status[16]/I");
    t->Branch("pmt_bcid", ev.pmt_bcid, "pmt_bcid[16]/F");
    t->Branch("pmt_trig", ev.pmt_trig, "pmt_trig[16]/F");
    t->Branch("pmt_loc", ev.pmt_loc, "pmt_loc[16]/F");
    t->Branch("pmt_q_raw", ev.pmt_q_raw, "pmt_q_raw[16]/F");
    t->Branch("pmt_width", ev.pmt_width, "pmt_width[16]/F");
    t->Branch("gm_status", ev.gm_status, "gm_status[2]/I");
    t->Branch("gm_bcid", ev.gm_bcid, "gm_bcid[2]/F");
    t->Branch("gm_trig", ev.gm_trig, "gm_trig[2]/F");
    t->Branch("gm_loc", ev.gm_loc, "gm_loc[2]/F");
    t->Branch("gm_q_raw", ev.gm_q_raw, "gm_q_raw[2]/F");
    t->Branch("gm_q_chg", ev.gm_q_chg, "gm_q_chg[2]/F");
    t->Branch("gm_width", ev.gm_width, "gm_width[2]/F");
}

inline void attachVaultPhysicsBranchesRead(TTree* t, VaultPhysicsEvent& ev) {
    auto bind = [&](const char* name, auto* addr) {
        if (!t->GetBranch(name)) return;
        const Int_t rc = t->SetBranchAddress(name, addr);
        if (rc < 0) {
            throw std::runtime_error(std::string("VaultPhysicsEvent: SetBranchAddress failed for '") +
                                     name + "' (rc=" + std::to_string(rc) + ")");
        }
    };
    bind("run", &ev.run);
    bind("eventID", &ev.eventID);
    bind("eventTime", &ev.eventTime);
    bind("bcid", &ev.bcid);
    bind("dist_coll", &ev.dist_coll);
    bind("dist_in_b1", &ev.dist_in_b1);
    bind("dist_unp_b1", &ev.dist_unp_b1);
    bind("dist_unp_b2", &ev.dist_unp_b2);
    bind("input_bits", &ev.input_bits);
    bind("long_tracks", &ev.long_tracks);
    bind("fill_number", &ev.fill_number);
    bind("crossing_angle", &ev.crossing_angle);
    bind("vault_partition", &ev.vault_partition);
    bind("is_mc", &ev.is_mc);
    bind("is_genie", &ev.is_genie);
    bind("is_cosmic", &ev.is_cosmic);
    bind("vault_flags", &ev.vault_flags);
    bind("vault_weight", &ev.vault_weight);
    bind("lead_pz0_gev", &ev.lead_pz0_gev);
    bind("lead_p0_gev", &ev.lead_p0_gev);
    bind("lead_px0_gev", &ev.lead_px0_gev);
    bind("lead_py0_gev", &ev.lead_py0_gev);
    bind("lead_charge", &ev.lead_charge);
    bind("lead_n_layers", &ev.lead_n_layers);
    bind("lead_ndof", &ev.lead_ndof);
    bind("lead_chi2_ndf", &ev.lead_chi2_ndf);
    bind("lead_r_max", &ev.lead_r_max);
    bind("lead_theta_mrad", &ev.lead_theta_mrad);
    bind("valid_pos_mask", &ev.valid_pos_mask);
    bind("trk_x", ev.trk_x);
    bind("trk_y", ev.trk_y);
    bind("v20_charge", &ev.v20_charge);
    bind("v21_charge", &ev.v21_charge);
    bind("tim_bot_charge", &ev.tim_bot_charge);
    bind("tim_top_charge", &ev.tim_top_charge);
    bind("ps0_charge", &ev.ps0_charge);
    bind("ps1_charge", &ev.ps1_charge);
    bind("vn0_red_q_in", &ev.vn0_red_q_in);
    bind("vn1_red_q_in", &ev.vn1_red_q_in);
    bind("vn0_aux_flags", &ev.vn0_aux_flags);
    bind("vn1_aux_flags", &ev.vn1_aux_flags);
    bind("aux_state_bits", &ev.aux_state_bits);
    bind("pmt_status", ev.pmt_status);
    bind("pmt_bcid", ev.pmt_bcid);
    bind("pmt_trig", ev.pmt_trig);
    bind("pmt_loc", ev.pmt_loc);
    bind("pmt_q_raw", ev.pmt_q_raw);
    bind("pmt_width", ev.pmt_width);
    bind("gm_status", ev.gm_status);
    bind("gm_bcid", ev.gm_bcid);
    bind("gm_trig", ev.gm_trig);
    bind("gm_loc", ev.gm_loc);
    bind("gm_q_raw", ev.gm_q_raw);
    bind("gm_q_chg", ev.gm_q_chg);
    bind("gm_width", ev.gm_width);
}

inline void attachVaultGenieBranchesWrite(TTree* t, VaultGenieEvent& ev) {
    attachVaultPhysicsBranchesWrite(t, ev.base);
    t->Branch("genie_class", &ev.genie_class);
    t->Branch("in_lead_block", &ev.in_lead_block);
    t->Branch("primary_valid", &ev.primary_valid);
    t->Branch("confirmed", &ev.confirmed);
    t->Branch("has_x_ml", &ev.has_x_ml);
    t->Branch("truth_pdg", &ev.truth_pdg);
    t->Branch("truth_bin30_m12", &ev.truth_bin30_m12);
    t->Branch("truth_bin30_p12", &ev.truth_bin30_p12);
    t->Branch("incoming_px_mev", &ev.incoming_px_mev);
    t->Branch("incoming_py_mev", &ev.incoming_py_mev);
    t->Branch("incoming_pz_mev", &ev.incoming_pz_mev);
    t->Branch("truth_E_gev", &ev.truth_E_gev);
    t->Branch("truth_pz_mu_gev", &ev.truth_pz_mu_gev);
    t->Branch("truth_y_inel", &ev.truth_y_inel);
    t->Branch("truth_x_mm", &ev.truth_x_mm);
    t->Branch("truth_y_mm", &ev.truth_y_mm);
    t->Branch("truth_z_mm", &ev.truth_z_mm);
    t->Branch("truth_r_mm", &ev.truth_r_mm);
    t->Branch("x_ml", ev.x_ml, "x_ml[62]/F");
    t->Branch("has_hits_truth", &ev.has_hits_truth);
    t->Branch("hits_vn0_pdg", &ev.hits_vn0_pdg);
    t->Branch("hits_vn1_pdg", &ev.hits_vn1_pdg);
    t->Branch("hits_vn0_ancestry", &ev.hits_vn0_ancestry);
    t->Branch("hits_vn1_ancestry", &ev.hits_vn1_ancestry);
    t->Branch("hits_vn0_quenched_e_mev", &ev.hits_vn0_quenched_e_mev);
    t->Branch("hits_vn1_quenched_e_mev", &ev.hits_vn1_quenched_e_mev);
    t->Branch("hits_vn0_t_first_ns", &ev.hits_vn0_t_first_ns);
    t->Branch("hits_vn1_t_first_ns", &ev.hits_vn1_t_first_ns);
}

inline void attachVaultGenieBranchesRead(TTree* t, VaultGenieEvent& ev) {
    attachVaultPhysicsBranchesRead(t, ev.base);
    auto bind = [&](const char* name, auto* addr) {
        if (!t->GetBranch(name)) return;
        const Int_t rc = t->SetBranchAddress(name, addr);
        if (rc < 0) {
            throw std::runtime_error(std::string("VaultGenieEvent: SetBranchAddress failed for '") +
                                     name + "' (rc=" + std::to_string(rc) + ")");
        }
    };
    bind("genie_class", &ev.genie_class);
    bind("in_lead_block", &ev.in_lead_block);
    bind("primary_valid", &ev.primary_valid);
    bind("confirmed", &ev.confirmed);
    bind("has_x_ml", &ev.has_x_ml);
    bind("truth_pdg", &ev.truth_pdg);
    bind("truth_bin30_m12", &ev.truth_bin30_m12);
    bind("truth_bin30_p12", &ev.truth_bin30_p12);
    bind("incoming_px_mev", &ev.incoming_px_mev);
    bind("incoming_py_mev", &ev.incoming_py_mev);
    bind("incoming_pz_mev", &ev.incoming_pz_mev);
    bind("truth_E_gev", &ev.truth_E_gev);
    bind("truth_pz_mu_gev", &ev.truth_pz_mu_gev);
    bind("truth_y_inel", &ev.truth_y_inel);
    bind("truth_x_mm", &ev.truth_x_mm);
    bind("truth_y_mm", &ev.truth_y_mm);
    bind("truth_z_mm", &ev.truth_z_mm);
    bind("truth_r_mm", &ev.truth_r_mm);
    bind("x_ml", ev.x_ml);
    bind("has_hits_truth", &ev.has_hits_truth);
    bind("hits_vn0_pdg", &ev.hits_vn0_pdg);
    bind("hits_vn1_pdg", &ev.hits_vn1_pdg);
    bind("hits_vn0_ancestry", &ev.hits_vn0_ancestry);
    bind("hits_vn1_ancestry", &ev.hits_vn1_ancestry);
    bind("hits_vn0_quenched_e_mev", &ev.hits_vn0_quenched_e_mev);
    bind("hits_vn1_quenched_e_mev", &ev.hits_vn1_quenched_e_mev);
    bind("hits_vn0_t_first_ns", &ev.hits_vn0_t_first_ns);
    bind("hits_vn1_t_first_ns", &ev.hits_vn1_t_first_ns);
}

inline void attachVaultV2BranchesWrite(TTree* t, VaultV2CalibRecord& rec) {
    t->Branch("run", &rec.run);
    t->Branch("eventID", &rec.eventID);
    t->Branch("is_cat0", &rec.is_cat0);
    t->Branch("is_cat1", &rec.is_cat1);
    t->Branch("is_cat2", &rec.is_cat2);
    t->Branch("is_cat3", &rec.is_cat3);
    t->Branch("w0", &rec.w0);
    t->Branch("w1", &rec.w1);
    t->Branch("w2", &rec.w2);
    t->Branch("n_long_tracks", &rec.n_long_tracks);
    t->Branch("present_mask", &rec.present_mask);
    t->Branch("valid_pos_mask", &rec.valid_pos_mask);
    t->Branch("pz0_lead_gev", &rec.pz0_lead_gev);
    t->Branch("pz0_sub_gev", &rec.pz0_sub_gev);
    t->Branch("d12_trig_mm", &rec.d12_trig_mm);
    t->Branch("d12_vn_mm", &rec.d12_vn_mm);
    t->Branch("d12_ps1_mm", &rec.d12_ps1_mm);
    t->Branch("trk_x", rec.trk_x, "trk_x[8]/F");
    t->Branch("trk_y", rec.trk_y, "trk_y[8]/F");
    t->Branch("sub_x_trig", &rec.sub_x_trig);
    t->Branch("sub_y_trig", &rec.sub_y_trig);
    t->Branch("sub_x_vn", &rec.sub_x_vn);
    t->Branch("sub_y_vn", &rec.sub_y_vn);
    t->Branch("bcid_time", rec.bcid_time, "bcid_time[14]/F");
    t->Branch("trig_time", rec.trig_time, "trig_time[14]/F");
    t->Branch("loc_time", rec.loc_time, "loc_time[14]/F");
    t->Branch("q_raw", rec.q_raw, "q_raw[14]/F");
    t->Branch("width", rec.width, "width[14]/F");
    t->Branch("ch_status", rec.ch_status, "ch_status[14]/I");
    t->Branch("tpmt_bcid", rec.tpmt_bcid, "tpmt_bcid[4]/F");
    t->Branch("tpmt_trig", rec.tpmt_trig, "tpmt_trig[4]/F");
    t->Branch("tpmt_loc", rec.tpmt_loc, "tpmt_loc[4]/F");
    t->Branch("tpmt_q", rec.tpmt_q, "tpmt_q[4]/F");
    t->Branch("tpmt_w", rec.tpmt_w, "tpmt_w[4]/F");
    t->Branch("tpmt_status", rec.tpmt_status, "tpmt_status[4]/I");
}

inline void attachVaultV2BranchesRead(TTree* t, VaultV2CalibRecord& rec) {
    auto bind = [&](const char* name, auto* addr) {
        if (!t->GetBranch(name)) return;
        const Int_t rc = t->SetBranchAddress(name, addr);
        if (rc < 0) {
            throw std::runtime_error(std::string("VaultV2CalibRecord: SetBranchAddress failed for '") +
                                     name + "' (rc=" + std::to_string(rc) + ")");
        }
    };
    bind("run", &rec.run);
    bind("eventID", &rec.eventID);
    bind("is_cat0", &rec.is_cat0);
    bind("is_cat1", &rec.is_cat1);
    bind("is_cat2", &rec.is_cat2);
    bind("is_cat3", &rec.is_cat3);
    bind("w0", &rec.w0);
    bind("w1", &rec.w1);
    bind("w2", &rec.w2);
    bind("n_long_tracks", &rec.n_long_tracks);
    bind("present_mask", &rec.present_mask);
    bind("valid_pos_mask", &rec.valid_pos_mask);
    bind("pz0_lead_gev", &rec.pz0_lead_gev);
    bind("pz0_sub_gev", &rec.pz0_sub_gev);
    bind("d12_trig_mm", &rec.d12_trig_mm);
    bind("d12_vn_mm", &rec.d12_vn_mm);
    bind("d12_ps1_mm", &rec.d12_ps1_mm);
    bind("trk_x", rec.trk_x);
    bind("trk_y", rec.trk_y);
    bind("sub_x_trig", &rec.sub_x_trig);
    bind("sub_y_trig", &rec.sub_y_trig);
    bind("sub_x_vn", &rec.sub_x_vn);
    bind("sub_y_vn", &rec.sub_y_vn);
    bind("bcid_time", rec.bcid_time);
    bind("trig_time", rec.trig_time);
    bind("loc_time", rec.loc_time);
    bind("q_raw", rec.q_raw);
    bind("width", rec.width);
    bind("ch_status", rec.ch_status);
    bind("tpmt_bcid", rec.tpmt_bcid);
    bind("tpmt_trig", rec.tpmt_trig);
    bind("tpmt_loc", rec.tpmt_loc);
    bind("tpmt_q", rec.tpmt_q);
    bind("tpmt_w", rec.tpmt_w);
    bind("tpmt_status", rec.tpmt_status);
}

inline void attachVaultV1LedgerBranchesWrite(TTree* t, VaultV1RunLedgerRow& r) {
    t->Branch("run", &r.run);
    t->Branch("period", &r.period);
    t->Branch("is_mc", &r.is_mc);
    t->Branch("is_genie", &r.is_genie);
    t->Branch("is_cosmic", &r.is_cosmic);
    t->Branch("has_veto11", &r.has_veto11);
    t->Branch("has_ps23", &r.has_ps23);
    t->Branch("has_muon", &r.has_muon);
    t->Branch("has_reduced_charge", &r.has_reduced_charge);
    t->Branch("effective_has_reduced_charge", &r.effective_has_reduced_charge);
    t->Branch("has_vetogm", &r.has_vetogm);
    t->Branch("broken_ps_p0013", &r.broken_ps_p0013);
    t->Branch("dead_vetonu_hv", &r.dead_vetonu_hv);
    t->Branch("n_total", &r.n_total);
    t->Branch("n_grl_fail", &r.n_grl_fail);
    t->Branch("n_no_offsets", &r.n_no_offsets);
    t->Branch("n_colliding", &r.n_colliding);
    t->Branch("n_non_colliding", &r.n_non_colliding);
    t->Branch("n_colliding_phys_trig", &r.n_colliding_phys_trig);
    t->Branch("n_beam1", &r.n_beam1);
    t->Branch("n_beam1_phys_trig", &r.n_beam1_phys_trig);
    t->Branch("n_unpaired", &r.n_unpaired);
    t->Branch("n_unpaired_phys_trig", &r.n_unpaired_phys_trig);
    t->Branch("n_empty", &r.n_empty);
    t->Branch("n_empty_phys_trig", &r.n_empty_phys_trig);
    t->Branch("n_long_trk_coll_trig", &r.n_long_trk_coll_trig);
    t->Branch("n_trig_bit8", &r.n_trig_bit8);
    t->Branch("n_trig_bit16", &r.n_trig_bit16);
    t->Branch("n_trig_bit32", &r.n_trig_bit32);
    t->Branch("n_trig_bit64", &r.n_trig_bit64);
    t->Branch("n_acc_denom_noncoll", &r.n_acc_denom_noncoll);
    t->Branch("n_acc_denom_beam1", &r.n_acc_denom_beam1);
    t->Branch("n_acc_denom_unpaired", &r.n_acc_denom_unpaired);
    t->Branch("n_acc_denom_empty", &r.n_acc_denom_empty);
    t->Branch("n_acc_vn0_q30", &r.n_acc_vn0_q30);
    t->Branch("n_acc_vn1_q30", &r.n_acc_vn1_q30);
    t->Branch("n_acc_vnboth_q30", &r.n_acc_vnboth_q30);
    t->Branch("n_acc_vn0_q40", &r.n_acc_vn0_q40);
    t->Branch("n_acc_vn1_q40", &r.n_acc_vn1_q40);
    t->Branch("n_acc_vn0_delayed_t1", &r.n_acc_vn0_delayed_t1);
    t->Branch("n_acc_vn1_delayed_t1", &r.n_acc_vn1_delayed_t1);
    t->Branch("n_blinded_sr_zoneb", &r.n_blinded_sr_zoneb);
    t->Branch("n_fid_box", &r.n_fid_box);
    t->Branch("n_fid_lead", &r.n_fid_lead);
    t->Branch("ca_sum", &r.ca_sum);
    t->Branch("ca_sum2", &r.ca_sum2);
    t->Branch("ca_cnt", &r.ca_cnt);
    t->Branch("fill_mode", &r.fill_mode);
    t->Branch("fill_mode_cnt", &r.fill_mode_cnt);
    t->Branch("fill_hist", &r.fill_hist);
}

inline void attachVaultV1LedgerBranchesRead(TTree* t, VaultV1RunLedgerRow& r, std::string*& periodPtr, std::string*& fillHistPtr) {
    auto bind = [&](const char* name, auto* addr) {
        if (!t->GetBranch(name)) return;
        const Int_t rc = t->SetBranchAddress(name, addr);
        if (rc < 0) {
            throw std::runtime_error(std::string("VaultV1RunLedgerRow: SetBranchAddress failed for '") +
                                     name + "' (rc=" + std::to_string(rc) + ")");
        }
    };
    bind("run", &r.run);
    bind("period", &periodPtr);
    bind("is_mc", &r.is_mc);
    bind("is_genie", &r.is_genie);
    bind("is_cosmic", &r.is_cosmic);
    bind("has_veto11", &r.has_veto11);
    bind("has_ps23", &r.has_ps23);
    bind("has_muon", &r.has_muon);
    bind("has_reduced_charge", &r.has_reduced_charge);
    bind("effective_has_reduced_charge", &r.effective_has_reduced_charge);
    bind("has_vetogm", &r.has_vetogm);
    bind("broken_ps_p0013", &r.broken_ps_p0013);
    bind("dead_vetonu_hv", &r.dead_vetonu_hv);
    bind("n_total", &r.n_total);
    bind("n_grl_fail", &r.n_grl_fail);
    bind("n_no_offsets", &r.n_no_offsets);
    bind("n_colliding", &r.n_colliding);
    bind("n_non_colliding", &r.n_non_colliding);
    bind("n_colliding_phys_trig", &r.n_colliding_phys_trig);
    bind("n_beam1", &r.n_beam1);
    bind("n_beam1_phys_trig", &r.n_beam1_phys_trig);
    bind("n_unpaired", &r.n_unpaired);
    bind("n_unpaired_phys_trig", &r.n_unpaired_phys_trig);
    bind("n_empty", &r.n_empty);
    bind("n_empty_phys_trig", &r.n_empty_phys_trig);
    bind("n_long_trk_coll_trig", &r.n_long_trk_coll_trig);
    bind("n_trig_bit8", &r.n_trig_bit8);
    bind("n_trig_bit16", &r.n_trig_bit16);
    bind("n_trig_bit32", &r.n_trig_bit32);
    bind("n_trig_bit64", &r.n_trig_bit64);
    bind("n_acc_denom_noncoll", &r.n_acc_denom_noncoll);
    bind("n_acc_denom_beam1", &r.n_acc_denom_beam1);
    bind("n_acc_denom_unpaired", &r.n_acc_denom_unpaired);
    bind("n_acc_denom_empty", &r.n_acc_denom_empty);
    bind("n_acc_vn0_q30", &r.n_acc_vn0_q30);
    bind("n_acc_vn1_q30", &r.n_acc_vn1_q30);
    bind("n_acc_vnboth_q30", &r.n_acc_vnboth_q30);
    bind("n_acc_vn0_q40", &r.n_acc_vn0_q40);
    bind("n_acc_vn1_q40", &r.n_acc_vn1_q40);
    bind("n_acc_vn0_delayed_t1", &r.n_acc_vn0_delayed_t1);
    bind("n_acc_vn1_delayed_t1", &r.n_acc_vn1_delayed_t1);
    bind("n_blinded_sr_zoneb", &r.n_blinded_sr_zoneb);
    bind("n_fid_box", &r.n_fid_box);
    bind("n_fid_lead", &r.n_fid_lead);
    bind("ca_sum", &r.ca_sum);
    bind("ca_sum2", &r.ca_sum2);
    bind("ca_cnt", &r.ca_cnt);
    bind("fill_mode", &r.fill_mode);
    bind("fill_mode_cnt", &r.fill_mode_cnt);
    bind("fill_hist", &fillHistPtr);
}

} // namespace UnifiedTiming

#endif // PHYSICS_VAULT_SCHEMA_H
