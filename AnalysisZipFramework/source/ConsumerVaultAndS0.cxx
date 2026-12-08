#include "UnifiedConsumers.h"

#include "MessageService.hpp"

#include <TDirectory.h>
#include <TFile.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace UnifiedTiming {

namespace {

using TimingCalib::TimingCalibrator;
using TimingCalib::TimingChannel;
using TimingCalib::kLhcClockPeriodNs;
using TimingCalib::kNumChannels;

std::string resolveOutPath(const std::string& explicitPath,
                           const std::string& outputDir,
                           const std::string& defaultName) {
    if (!explicitPath.empty()) return explicitPath;
    if (!outputDir.empty()) return (std::filesystem::path(outputDir) / defaultName).string();
    return defaultName;
}

void ensureParentDir(const std::string& path) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
}

int findUniformBin(double val, double lo, double hi, int nBins) noexcept {
    if (!std::isfinite(val) || val < lo || val >= hi) return -1;
    int b = static_cast<int>((val - lo) * static_cast<double>(nBins) / (hi - lo));
    if (b < 0) b = 0;
    if (b >= nBins) b = nBins - 1;
    return b;
}

template <size_t N>
int findNonUniformBin(double val, const std::array<double, N>& edges) noexcept {
    if (!std::isfinite(val) || val < edges.front() || val >= edges.back()) return -1;
    auto it = std::upper_bound(edges.begin(), edges.end(), val);
    int b = static_cast<int>(it - edges.begin()) - 1;
    if (b < 0 || b >= static_cast<int>(N) - 1) return -1;
    return b;
}

std::pair<double, double> vaultT1PeriodPrescaleProbs(const std::string& period) {
    if (period == "2022") return {0.0025, 0.0125};
    if (period == "2023") return {0.0030, 0.0150};
    if (period == "2024_preCaloNu") return {0.0008, 0.0040};
    if (period == "2024_CaloNu") return {0.0004, 0.0020};
    if (period == "2024_postCaloNu") return {0.0025, 0.0125};
    if (period == "2025") return {0.0005, 0.0025};
    return {0.0018, 0.0090};
}

bool passesDownScintCore(const TrackSummary& tk,
                         const EventChargesAux& aux,
                         float ps0Eff,
                         float ps1Eff) noexcept {
    const bool passV2 = std::isfinite(aux.veto20Charge) && aux.veto20Charge > 40.0f &&
                        std::isfinite(aux.veto21Charge) && aux.veto21Charge > 40.0f;
    const double yTrig = tk.validPos[3] ? tk.y[3] : kNaN;
    const bool passTim = std::isfinite(yTrig) &&
                         ((yTrig > 20.0 && std::isfinite(aux.timingTopCharge) && aux.timingTopCharge > 20.0f) ||
                          (yTrig < -20.0 && std::isfinite(aux.timingBottomCharge) && aux.timingBottomCharge > 20.0f) ||
                          (yTrig >= -20.0 && yTrig <= 20.0 &&
                           std::isfinite(aux.timingTopCharge) && std::isfinite(aux.timingBottomCharge) &&
                           (aux.timingTopCharge + aux.timingBottomCharge) > 20.0f));
    const bool passPs = std::isfinite(ps0Eff) && ps0Eff > 2.5f &&
                        std::isfinite(ps1Eff) && ps1Eff > 2.5f;
    return passV2 && passTim && passPs;
}

// Exact T5 B5 accidental grid binning constants (matching ConsumerT5 verbatim)
constexpr int kVaultNWCap = 4;
constexpr std::array<double, kVaultNWCap> kVaultWCaps = {{19.5, 16.0, 12.0, 10.0}};
constexpr std::array<const char*, kVaultNWCap> kVaultWCapNames = {{"w19p5", "w16p0", "w12p0", "w10p0"}};
constexpr std::array<double, 6> kVaultQFineEdges = {{0.0, 55.0, 130.0, 150.0, 180.0, 1e9}};
constexpr std::array<double, 67> kVaultTEdges = {{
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

VaultPhysicsEvent packVaultPhysicsEvent(const SharedEventContext& ctx,
                                        uint8_t partition,
                                        uint16_t flags,
                                        float weight) noexcept {
    VaultPhysicsEvent ev{};
    ev.run = ctx.run;
    ev.eventID = ctx.eventID;
    ev.eventTime = ctx.eventTime;
    ev.bcid = ctx.physBcid;
    ev.dist_coll = ctx.distColl;
    ev.dist_in_b1 = ctx.distInB1;
    ev.dist_unp_b1 = ctx.distUnpB1;
    ev.dist_unp_b2 = ctx.distUnpB2;
    ev.input_bits = ctx.inputBits;
    ev.long_tracks = ctx.longTracks;
    ev.fill_number = ctx.fillNumber;
    ev.crossing_angle = ctx.crossingAngle;

    ev.vault_partition = partition;
    ev.is_mc = ctx.isMC ? 1 : 0;
    ev.is_genie = ctx.isGenie ? 1 : 0;
    ev.is_cosmic = ctx.isCosmic ? 1 : 0;

    uint16_t f = flags;
    if (ctx.useAuxForEvent) f |= kVaultFlagHasAuxRedQ;
    if (ctx.isBrokenPsP0013) f |= kVaultFlagBrokenPsP0013;
    if (ctx.schema.hasVetoGm) f |= kVaultFlagHasVetoGm;
    if (ctx.schema.hasNativeVeto11) f |= kVaultFlagHasNativeV11;
    if (ctx.schema.hasPreshower23) f |= kVaultFlagHasPs23;
    if (ctx.schema.hasMuon) f |= kVaultFlagHasMuon;
    if (ctx.schema.hasReducedCharge) f |= kVaultFlagHasNativeRedQ;
    ev.vault_flags = f;
    ev.vault_weight = weight;

    ev.lead_pz0_gev = static_cast<float>(ctx.tk.leadPz0GeV);
    ev.lead_p0_gev = static_cast<float>(ctx.tk.leadP0GeV);
    ev.lead_px0_gev = static_cast<float>(ctx.tk.leadPx0GeV);
    ev.lead_py0_gev = static_cast<float>(ctx.tk.leadPy0GeV);
    ev.lead_charge = static_cast<float>(ctx.tk.leadCharge);
    ev.lead_n_layers = ctx.tk.leadNLayers;
    ev.lead_ndof = static_cast<float>(ctx.tk.leadNDoF);
    ev.lead_chi2_ndf = static_cast<float>(ctx.tk.leadChi2NDF);
    ev.lead_r_max = static_cast<float>(ctx.tk.leadRMax);
    ev.lead_theta_mrad = static_cast<float>(ctx.tk.leadThetaMrad);

    uint8_t vmask = 0;
    for (int p = 0; p < 8; ++p) {
        if (ctx.tk.validPos[p]) vmask |= static_cast<uint8_t>(1u << p);
        ev.trk_x[p] = static_cast<float>(ctx.tk.x[p]);
        ev.trk_y[p] = static_cast<float>(ctx.tk.y[p]);
    }
    ev.valid_pos_mask = vmask;

    ev.v20_charge = ctx.aux.veto20Charge;
    ev.v21_charge = ctx.aux.veto21Charge;
    ev.tim_bot_charge = ctx.aux.timingBottomCharge;
    ev.tim_top_charge = ctx.aux.timingTopCharge;
    ev.ps0_charge = ctx.aux.preshower0Charge;
    ev.ps1_charge = ctx.aux.preshower1Charge;
    // Store raw input reduced charge verbatim (already populated from Aux when used, else native;
    // never store -1.0001f-encoded recQ0/1Red!) so replay evaluates ReducedChargePolicy identically.
    ev.vn0_red_q_in = ctx.aux.vetoNu0ReducedChargeIn;
    ev.vn1_red_q_in = ctx.aux.vetoNu1ReducedChargeIn;
    ev.vn0_aux_flags = ctx.auxFlags0;
    ev.vn1_aux_flags = ctx.auxFlags1;

    uint8_t abits = 0u;
    if (ctx.useAuxForEvent) abits |= (1u << 0);
    if (ctx.auxFound) abits |= (1u << 1);
    if (ctx.auxDuplicateConflict) abits |= (1u << 2);
    if (ctx.auxBcidMismatch) abits |= (1u << 3);
    if (ctx.auxHasMetaFlags) abits |= (1u << 4);
    if (ctx.auxTimingOK) abits |= (1u << 5);
    ev.aux_state_bits = abits;

    // Preserve raw 16-PMT uncalibrated timing verbatim so re-calibration with any new JSON is exact
    for (int p = 0; p < 16; ++p) {
        ev.pmt_status[p] = ctx.rawScint16.status[p];
        ev.pmt_bcid[p] = ctx.rawScint16.bcidTime[p];
        ev.pmt_trig[p] = ctx.rawScint16.trigTime[p];
        ev.pmt_loc[p] = ctx.rawScint16.locTime[p];
        ev.pmt_q_raw[p] = ctx.rawScint16.rawCharge[p];
        ev.pmt_width[p] = ctx.rawScint16.width[p];
    }

    ev.gm_status[0] = ctx.gm.status0;
    ev.gm_status[1] = ctx.gm.status1;
    ev.gm_bcid[0] = ctx.gm.bcid0;
    ev.gm_bcid[1] = ctx.gm.bcid1;
    ev.gm_trig[0] = ctx.gm.trig0;
    ev.gm_trig[1] = ctx.gm.trig1;
    ev.gm_loc[0] = ctx.gm.loc0;
    ev.gm_loc[1] = ctx.gm.loc1;
    ev.gm_q_raw[0] = ctx.gm.qRaw0;
    ev.gm_q_raw[1] = ctx.gm.qRaw1;
    ev.gm_q_chg[0] = ctx.gm.qChg0;
    ev.gm_q_chg[1] = ctx.gm.qChg1;
    ev.gm_width[0] = ctx.gm.w0;
    ev.gm_width[1] = ctx.gm.w1;
    return ev;
}

// ── ConsumerVault: Blinding-Safe Run3PhysicsVault (TTree kZSTD-3, V1..V7) ────

struct VaultPass1RunHists {
    // Exact ConsumerT1 / timing_calib_scanner.cxx Pass-1 histogram binnings!
    std::array<FastHist1D, kNumChannels> bcidR50;
    std::array<FastHist1D, kNumChannels> bcidAll;
    std::array<FastHist1D, kNumChannels> dtrigV20;
    std::array<FastHist1D, kNumChannels> dtrigV10;
    std::array<FastHist1D, kNumChannels> dtrigDig1St0;
    std::array<FastHist1D, kNumChannels> dtrigDig1St512;
    std::array<FastHist1D, kNumChannels> dlocDig1St0;
    std::array<FastHist1D, kNumChannels> dlocDig1St512;
    std::array<FastHist1D, kNumChannels> rawCharge;
    FastHist1D dtrigT23T01;
    bool initialized{false};

    void ensureInit() {
        if (initialized) return;
        initialized = true;
        for (int c = 0; c < kNumChannels; ++c) {
            bcidR50[c].init(500, 0.0, kLhcClockPeriodNs);
            bcidAll[c].init(500, 0.0, kLhcClockPeriodNs);
            dtrigV20[c].init(5000, -250.0, 250.0);
            dtrigV10[c].init(5000, -250.0, 250.0);
            dtrigDig1St0[c].init(5000, -250.0, 250.0);
            dtrigDig1St512[c].init(5000, -250.0, 250.0);
            dlocDig1St0[c].init(5000, -250.0, 250.0);
            dlocDig1St512[c].init(5000, -250.0, 250.0);
            const bool isPs = (c >= static_cast<int>(TimingChannel::Preshower0) &&
                               c <= static_cast<int>(TimingChannel::Preshower3));
            rawCharge[c].init(400, 0.0, isPs ? 20.0 : 400.0);
        }
        dtrigT23T01.init(1200, -60.0, 60.0);
    }

    void addFrom(const VaultPass1RunHists& o) {
        if (!o.initialized) return;
        ensureInit();
        for (int i = 0; i < kNumChannels; ++i) {
            bcidR50[i].addFrom(o.bcidR50[i]);
            bcidAll[i].addFrom(o.bcidAll[i]);
            dtrigV20[i].addFrom(o.dtrigV20[i]);
            dtrigV10[i].addFrom(o.dtrigV10[i]);
            dtrigDig1St0[i].addFrom(o.dtrigDig1St0[i]);
            dtrigDig1St512[i].addFrom(o.dtrigDig1St512[i]);
            dlocDig1St0[i].addFrom(o.dlocDig1St0[i]);
            dlocDig1St512[i].addFrom(o.dlocDig1St512[i]);
            rawCharge[i].addFrom(o.rawCharge[i]);
        }
        dtrigT23T01.addFrom(o.dtrigT23T01);
    }
};

struct VaultB5AccPeriodGrids {
    bool initialized{false};
    std::array<FastGrid2D, kVaultNWCap> accBeam1Vn0, accBeam1Vn1, accEmpUnpVn0, accEmpUnpVn1;

    void ensureInit() {
        if (initialized) return;
        initialized = true;
        std::vector<double> tE(kVaultTEdges.begin(), kVaultTEdges.end());
        std::vector<double> qE(kVaultQFineEdges.begin(), kVaultQFineEdges.end());
        for (int wi = 0; wi < kVaultNWCap; ++wi) {
            accBeam1Vn0[wi].init(tE, qE);
            accBeam1Vn1[wi].init(tE, qE);
            accEmpUnpVn0[wi].init(tE, qE);
            accEmpUnpVn1[wi].init(tE, qE);
        }
    }

    void addFrom(const VaultB5AccPeriodGrids& o) {
        if (!o.initialized) return;
        ensureInit();
        for (int wi = 0; wi < kVaultNWCap; ++wi) {
            accBeam1Vn0[wi].addFrom(o.accBeam1Vn0[wi]);
            accBeam1Vn1[wi].addFrom(o.accBeam1Vn1[wi]);
            accEmpUnpVn0[wi].addFrom(o.accEmpUnpVn0[wi]);
            accEmpUnpVn1[wi].addFrom(o.accEmpUnpVn1[wi]);
        }
    }
};

struct VaultRunState {
    VaultV1RunLedgerRow row{};
    std::map<int32_t, uint64_t> fillCounts;
    VaultPass1RunHists pass1;

    void mergeFrom(const VaultRunState& o) {
        if (row.run == 0) {
            row = o.row;
        } else {
            row.has_veto11 = std::max(row.has_veto11, o.row.has_veto11);
            row.has_ps23 = std::max(row.has_ps23, o.row.has_ps23);
            row.has_muon = std::max(row.has_muon, o.row.has_muon);
            row.has_reduced_charge = std::max(row.has_reduced_charge, o.row.has_reduced_charge);
            row.effective_has_reduced_charge = std::max(row.effective_has_reduced_charge, o.row.effective_has_reduced_charge);
            row.has_vetogm = std::max(row.has_vetogm, o.row.has_vetogm);
            row.broken_ps_p0013 = std::max(row.broken_ps_p0013, o.row.broken_ps_p0013);
            row.dead_vetonu_hv = std::max(row.dead_vetonu_hv, o.row.dead_vetonu_hv);
            row.n_total += o.row.n_total;
            row.n_grl_fail += o.row.n_grl_fail;
            row.n_no_offsets += o.row.n_no_offsets;
            row.n_colliding += o.row.n_colliding;
            row.n_non_colliding += o.row.n_non_colliding;
            row.n_colliding_phys_trig += o.row.n_colliding_phys_trig;
            row.n_beam1 += o.row.n_beam1;
            row.n_beam1_phys_trig += o.row.n_beam1_phys_trig;
            row.n_unpaired += o.row.n_unpaired;
            row.n_unpaired_phys_trig += o.row.n_unpaired_phys_trig;
            row.n_empty += o.row.n_empty;
            row.n_empty_phys_trig += o.row.n_empty_phys_trig;
            row.n_long_trk_coll_trig += o.row.n_long_trk_coll_trig;
            row.n_trig_bit8 += o.row.n_trig_bit8;
            row.n_trig_bit16 += o.row.n_trig_bit16;
            row.n_trig_bit32 += o.row.n_trig_bit32;
            row.n_trig_bit64 += o.row.n_trig_bit64;
            row.n_acc_denom_noncoll += o.row.n_acc_denom_noncoll;
            row.n_acc_denom_beam1 += o.row.n_acc_denom_beam1;
            row.n_acc_denom_unpaired += o.row.n_acc_denom_unpaired;
            row.n_acc_denom_empty += o.row.n_acc_denom_empty;
            row.n_acc_vn0_q30 += o.row.n_acc_vn0_q30;
            row.n_acc_vn1_q30 += o.row.n_acc_vn1_q30;
            row.n_acc_vnboth_q30 += o.row.n_acc_vnboth_q30;
            row.n_acc_vn0_q40 += o.row.n_acc_vn0_q40;
            row.n_acc_vn1_q40 += o.row.n_acc_vn1_q40;
            row.n_acc_vn0_delayed_t1 += o.row.n_acc_vn0_delayed_t1;
            row.n_acc_vn1_delayed_t1 += o.row.n_acc_vn1_delayed_t1;
            row.n_blinded_sr_zoneb += o.row.n_blinded_sr_zoneb;
            row.n_fid_box += o.row.n_fid_box;
            row.n_fid_lead += o.row.n_fid_lead;
            row.ca_sum += o.row.ca_sum;
            row.ca_sum2 += o.row.ca_sum2;
            row.ca_cnt += o.row.ca_cnt;
        }
        for (const auto& [fl, cnt] : o.fillCounts) fillCounts[fl] += cnt;
        pass1.addFrom(o.pass1);
    }
};

class ConsumerVault final : public IEventConsumer {
public:
    ConsumerVault(const EngineConfig& cfg,
                  unsigned int nSlots,
                  const std::shared_ptr<const TimingCalibrator>& calib,
                  const std::shared_ptr<const HitsTruthTable>& hitsTruth)
        : cfg_(cfg), calib_(calib), hitsTruth_(hitsTruth), slots_(nSlots) {}

    std::string name() const override { return "vault"; }

    void onStage1(unsigned int slot, const SharedEventContext& ctx) override {
        auto& st = getRunState(slot, ctx);
        auto& r = st.row;
        ++r.n_total;
        if (!ctx.grlGood) {
            ++r.n_grl_fail;
            return;
        }
        if (ctx.isGenie && ctx.genie.vetoCaloNuPmt) return;
        if (!ctx.hasRunOffsets) ++r.n_no_offsets;
        if (!ctx.isMC && !ctx.isCosmic && ctx.distColl != 0) {
            ++r.n_non_colliding;
        }
        if (ctx.isColl) {
            ++r.n_colliding;
            if (ctx.passPhysTrig) {
                ++r.n_colliding_phys_trig;
                if (ctx.longTracks > 0) ++r.n_long_trk_coll_trig;
            }
            if ((ctx.inputBits & 0x8) != 0) ++r.n_trig_bit8;
            if ((ctx.inputBits & 0x10) != 0) ++r.n_trig_bit16;
            if ((ctx.inputBits & 0x20) != 0) ++r.n_trig_bit32;
            if ((ctx.inputBits & 0x40) != 0) ++r.n_trig_bit64;
            // Exact T6 crossingAngle filter (1 < |ca| < 1000, matching t6_scanner.cxx:1882)
            if (ctx.schema.hasCrossingAngle && std::isfinite(ctx.crossingAngle) &&
                std::abs(ctx.crossingAngle) > 1.0f && std::abs(ctx.crossingAngle) < 1000.0f) {
                r.ca_sum += static_cast<double>(ctx.crossingAngle);
                r.ca_sum2 += static_cast<double>(ctx.crossingAngle) * static_cast<double>(ctx.crossingAngle);
                ++r.ca_cnt;
            }
            if (ctx.schema.hasFillNumber && ctx.fillNumber > 0) {
                ++st.fillCounts[ctx.fillNumber];
            }
        } else if (ctx.isBeam1) {
            ++r.n_beam1;
            if (ctx.passPhysTrig) ++r.n_beam1_phys_trig;
        } else if (ctx.isUnpaired) {
            ++r.n_unpaired;
            if (ctx.passPhysTrig) ++r.n_unpaired_phys_trig;
        } else if (ctx.isEmpty) {
            ++r.n_empty;
            if (ctx.passPhysTrig) ++r.n_empty_phys_trig;
        }
    }

    void onStage1bNonCollNoTrack(unsigned int slot, const SharedEventContext& ctx) override {
        if (!ctx.isNonColl || ctx.isMC || ctx.isCosmic) return;
        auto& r = getRunState(slot, ctx).row;
        ++r.n_acc_denom_noncoll;
        if (ctx.isBeam1) ++r.n_acc_denom_beam1;
        else if (ctx.isUnpaired) ++r.n_acc_denom_unpaired;
        else if (ctx.isEmpty) ++r.n_acc_denom_empty;

        const float q0 = ctx.stage1bVn.rawCharge[0];
        const float q1 = ctx.stage1bVn.rawCharge[1];
        const float w0 = ctx.stage1bVn.width[0];
        const float w1 = ctx.stage1bVn.width[1];
        const bool q0_30 = std::isfinite(q0) && q0 >= 30.0f;
        const bool q1_30 = std::isfinite(q1) && q1 >= 30.0f;
        const bool q0_40 = std::isfinite(q0) && q0 >= 40.0f;
        const bool q1_40 = std::isfinite(q1) && q1 >= 40.0f;
        if (q0_30) ++r.n_acc_vn0_q30;
        if (q1_30) ++r.n_acc_vn1_q30;
        if (q0_30 && q1_30) ++r.n_acc_vnboth_q30;
        if (q0_40) ++r.n_acc_vn0_q40;
        if (q1_40) ++r.n_acc_vn1_q40;

        if (ctx.nonCollVnCalibrated) {
            const int iVN0 = static_cast<int>(TimingChannel::VetoNu0);
            const int iVN1 = static_cast<int>(TimingChannel::VetoNu1);
            if (q0_30 && ctx.evt.channels[iVN0].valid && std::isfinite(ctx.evt.channels[iVN0].tCalNs) &&
                ctx.evt.channels[iVN0].tCalNs > 2.2) ++r.n_acc_vn0_delayed_t1;
            if (q1_30 && ctx.evt.channels[iVN1].valid && std::isfinite(ctx.evt.channels[iVN1].tCalNs) &&
                ctx.evt.channels[iVN1].tCalNs > 2.2) ++r.n_acc_vn1_delayed_t1;

            // Populate exact unprescaled V1 B5 accidental 2D grids for T5 replay (incl. lt==0!)
            const std::string per = canonicalPeriodForDataRun(ctx.run);
            auto& bg = slots_[slot].accB5[per];
            bg.ensureInit();
            for (int wi = 0; wi < kVaultNWCap; ++wi) {
                const double wm = kVaultWCaps[wi];
                if (q0_30 && ctx.evt.channels[iVN0].valid && std::isfinite(w0) && w0 > 1.5f && w0 < wm &&
                    std::isfinite(ctx.evt.channels[iVN0].tCalNs)) {
                    if (ctx.isBeam1) bg.accBeam1Vn0[wi].fill(ctx.evt.channels[iVN0].tCalNs, q0);
                    else bg.accEmpUnpVn0[wi].fill(ctx.evt.channels[iVN0].tCalNs, q0);
                }
                if (q1_30 && ctx.evt.channels[iVN1].valid && std::isfinite(w1) && w1 > 1.5f && w1 < wm &&
                    std::isfinite(ctx.evt.channels[iVN1].tCalNs)) {
                    if (ctx.isBeam1) bg.accBeam1Vn1[wi].fill(ctx.evt.channels[iVN1].tCalNs, q1);
                    else bg.accEmpUnpVn1[wi].fill(ctx.evt.channels[iVN1].tCalNs, q1);
                }
            }
        }
    }

    void onGenieTruth(unsigned int slot, const SharedEventContext& ctx) override {
        if (!ctx.isGenie || ctx.genie.vetoCaloNuPmt) return;
        if (ctx.genie.genieClass != 1) return;
        auto& r = getRunState(slot, ctx).row;
        if (ctx.genie.inLeadBlock) ++r.n_fid_lead;
        else ++r.n_fid_box;

        auto& td = slots_[slot].truthDenoms[ctx.run];
        td.run = ctx.run;
        if (ctx.genie.bin30M12 >= 0 && ctx.genie.bin30M12 < 30) {
            if (ctx.genie.inLeadBlock) td.bin30LeadM12[ctx.genie.bin30M12] += 1.0;
            else td.bin30BoxM12[ctx.genie.bin30M12] += 1.0;
        }
        if (ctx.genie.bin30P12 >= 0 && ctx.genie.bin30P12 < 30) {
            if (ctx.genie.inLeadBlock) td.bin30LeadP12[ctx.genie.bin30P12] += 1.0;
            else td.bin30BoxP12[ctx.genie.bin30P12] += 1.0;
        }
        // Exact non-uniform edges & guards matching ConsumerT5::onGenieTruth (t5_scanner.cxx:2823-2845)
        static constexpr std::array<double, 25> kEEdges = {{
            100, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1250, 1500,
            1800, 2200, 2600, 3000, 3600, 4200, 5000, 6000, 7500, 9000, 11000, 15000, 20000
        }};
        static constexpr std::array<double, 25> kPzEdges = {{
            100, 140, 180, 230, 300, 380, 480, 600, 750, 950, 1200, 1500,
            1900, 2400, 3000, 3800, 4800, 6000, 7500, 9500, 12000, 15000, 18000, 22000, 30000
        }};
        int b = findNonUniformBin(ctx.genie.truthEGeV, kEEdges);
        if (b >= 0) td.fidEnu[b] += 1.0;
        if (ctx.genie.primaryValid) {
            b = findNonUniformBin(ctx.genie.truthPzMuGeV, kPzEdges);
            if (b >= 0) td.fidPzMu[b] += 1.0;
            b = findUniformBin(ctx.genie.truthYInel, 0.0, 1.0, 20);
            if (b >= 0) td.fidYInel[b] += 1.0;
        }
        b = findUniformBin(ctx.genie.zMm, -3100.0, -1600.0, 30);
        if (b >= 0) td.fidZVtx[b] += 1.0;
        b = findUniformBin(ctx.genie.rMm, 0.0, 100.0, 20);
        if (b >= 0) td.fidRVtx[b] += 1.0;
        if (ctx.genie.pdg == 14) td.fidQMu[0] += 1.0;
        else if (ctx.genie.pdg == -14) td.fidQMu[1] += 1.0;
    }

    void onBlinded(unsigned int slot, const SharedEventContext& ctx) override {
        ++slots_[slot].nBlinded;
        ++getRunState(slot, ctx).row.n_blinded_sr_zoneb;
    }

    void onUnblindedEvent(unsigned int slot, SharedEventContext& ctx) override {
        auto& sl = slots_[slot];

        // ── MC Partitions (V6 FLUKA, V7 GENIE) ───────────────────────────────
        if (ctx.isMC) {
            if (ctx.isGenie) {
                VaultGenieEvent gev{};
                gev.base = packVaultPhysicsEvent(ctx, VAULT_V7_GENIE_MC, 0u, 1.0f);
                gev.genie_class = ctx.genie.genieClass;
                gev.in_lead_block = ctx.genie.inLeadBlock ? 1 : 0;
                gev.primary_valid = ctx.genie.primaryValid ? 1 : 0;
                gev.confirmed = ctx.genie.confirmed ? 1 : 0;
                gev.has_x_ml = ctx.hasXMl ? 1 : 0;
                gev.truth_pdg = ctx.genie.pdg;
                gev.truth_bin30_m12 = ctx.genie.bin30M12;
                gev.truth_bin30_p12 = ctx.genie.bin30P12;
                gev.incoming_px_mev = static_cast<float>(ctx.genie.pxMeV);
                gev.incoming_py_mev = static_cast<float>(ctx.genie.pyMeV);
                gev.incoming_pz_mev = static_cast<float>(ctx.genie.pzMeV);
                gev.truth_E_gev = static_cast<float>(ctx.genie.truthEGeV);
                gev.truth_pz_mu_gev = static_cast<float>(ctx.genie.truthPzMuGeV);
                gev.truth_y_inel = static_cast<float>(ctx.genie.truthYInel);
                gev.truth_x_mm = static_cast<float>(ctx.genie.xMm);
                gev.truth_y_mm = static_cast<float>(ctx.genie.yMm);
                gev.truth_z_mm = static_cast<float>(ctx.genie.zMm);
                gev.truth_r_mm = static_cast<float>(ctx.genie.rMm);
                if (ctx.hasXMl) {
                    std::copy(ctx.xMl.begin(), ctx.xMl.end(), std::begin(gev.x_ml));
                } else {
                    std::fill(std::begin(gev.x_ml), std::end(gev.x_ml), kNaNF);
                }
                if (hitsTruth_) {
                    if (const auto* ht = hitsTruth_->find(static_cast<uint32_t>(ctx.run), ctx.eventID_u64)) {
                        gev.has_hits_truth = 1;
                        gev.hits_vn0_pdg = ht->vn0_lead_pdg;
                        gev.hits_vn1_pdg = ht->vn1_lead_pdg;
                        gev.hits_vn0_ancestry = ht->vn0_ancestry;
                        gev.hits_vn1_ancestry = ht->vn1_ancestry;
                        gev.hits_vn0_quenched_e_mev = ht->vn0_quenched_e_mev;
                        gev.hits_vn1_quenched_e_mev = ht->vn1_quenched_e_mev;
                        gev.hits_vn0_t_first_ns = ht->vn0_t_first_ns;
                        gev.hits_vn1_t_first_ns = ht->vn1_t_first_ns;
                    }
                }
                sl.v7Genie.push_back(gev);
            } else {
                sl.v6Fluka.push_back(packVaultPhysicsEvent(ctx, VAULT_V6_FLUKA_MC, 0u, 1.0f));
            }
            return;
        }

        // ── DATA / COSMIC: HARD DEFENSE-IN-DEPTH BLINDING ASSERTION ──────────
        if (ctx.blindedCalibrated) {
            throw std::logic_error(
                "CRITICAL BLINDING INVARIANT VIOLATION: blindedCalibrated Data event reached ConsumerVault!");
        }

        // Update NonColl accidental denominators & delayed counters for lt>=1 NonColl events too
        if (ctx.isNonColl && !ctx.isCosmic) {
            auto& r = getRunState(slot, ctx).row;
            ++r.n_acc_denom_noncoll;
            if (ctx.isBeam1) ++r.n_acc_denom_beam1;
            else if (ctx.isUnpaired) ++r.n_acc_denom_unpaired;
            else if (ctx.isEmpty) ++r.n_acc_denom_empty;
            const bool q0_30 = std::isfinite(ctx.raw[0].rawCharge) && ctx.raw[0].rawCharge >= 30.0;
            const bool q1_30 = std::isfinite(ctx.raw[1].rawCharge) && ctx.raw[1].rawCharge >= 30.0;
            const bool q0_40 = std::isfinite(ctx.raw[0].rawCharge) && ctx.raw[0].rawCharge >= 40.0;
            const bool q1_40 = std::isfinite(ctx.raw[1].rawCharge) && ctx.raw[1].rawCharge >= 40.0;
            if (q0_30) ++r.n_acc_vn0_q30;
            if (q1_30) ++r.n_acc_vn1_q30;
            if (q0_30 && q1_30) ++r.n_acc_vnboth_q30;
            if (q0_40) ++r.n_acc_vn0_q40;
            if (q1_40) ++r.n_acc_vn1_q40;
            if (q0_30 && ctx.evt.channels[0].valid && std::isfinite(ctx.evt.channels[0].tCalNs) &&
                ctx.evt.channels[0].tCalNs > 2.2) ++r.n_acc_vn0_delayed_t1;
            if (q1_30 && ctx.evt.channels[1].valid && std::isfinite(ctx.evt.channels[1].tCalNs) &&
                ctx.evt.channels[1].tCalNs > 2.2) ++r.n_acc_vn1_delayed_t1;

            // Populate exact unprescaled V1 B5 accidental 2D grids for lt>=1 NonColl events too
            // (matches ConsumerT5:1410-1430 verbatim so passNonCollV3 gating keeps 100% B5 parity!)
            const bool q0_p30 = ctx.raw[0].present && q0_30;
            const bool q1_p30 = ctx.raw[1].present && q1_30;
            if (q0_p30 || q1_p30) {
                const std::string per = canonicalPeriodForDataRun(ctx.run);
                auto& bg = slots_[slot].accB5[per];
                bg.ensureInit();
                for (int wi = 0; wi < kVaultNWCap; ++wi) {
                    const double wm = kVaultWCaps[wi];
                    if (q0_p30 && ctx.evt.channels[0].valid && std::isfinite(ctx.raw[0].width) &&
                        ctx.raw[0].width > 1.5 && ctx.raw[0].width < wm &&
                        std::isfinite(ctx.evt.channels[0].tCalNs)) {
                        if (ctx.isBeam1) bg.accBeam1Vn0[wi].fill(ctx.evt.channels[0].tCalNs, ctx.raw[0].rawCharge);
                        else bg.accEmpUnpVn0[wi].fill(ctx.evt.channels[0].tCalNs, ctx.raw[0].rawCharge);
                    }
                    if (q1_p30 && ctx.evt.channels[1].valid && std::isfinite(ctx.raw[1].width) &&
                        ctx.raw[1].width > 1.5 && ctx.raw[1].width < wm &&
                        std::isfinite(ctx.evt.channels[1].tCalNs)) {
                        if (ctx.isBeam1) bg.accBeam1Vn1[wi].fill(ctx.evt.channels[1].tCalNs, ctx.raw[1].rawCharge);
                        else bg.accEmpUnpVn1[wi].fill(ctx.evt.channels[1].tCalNs, ctx.raw[1].rawCharge);
                    }
                }
            }
        }

        // ── V1 Pass-1 Histograms & V2 T1 Calib Muons (strictly post conservative blinding!) ─
        if (!ctx.isCosmic && ctx.isColl && !ctx.blindedConservative) {
            fillV1Pass1AndV2Calib(slot, ctx);
        }

        // ── STRICTLY MUTUALLY EXCLUSIVE DATA EVENT PARTITIONS (V3 / V4 / V5) ─
        // Guarantees replaying V3 + V4 + V5 NEVER duplicates any event!
        const bool passDownScint = passesDownScintCore(ctx.tk, ctx.aux, ctx.ps0Eff, ctx.ps1Eff);
        const double rIFT = ctx.tk.validPos[2] ? std::hypot(ctx.tk.x[2], ctx.tk.y[2]) : kNaN;
        const double rVN = ctx.tk.validPos[0] ? std::hypot(ctx.tk.x[0], ctx.tk.y[0]) : kNaN;
        const bool passCaloNuClean =
            !(15821 <= ctx.run && ctx.run <= 16924) ||
            (!(ctx.aux.v20Status == 528 || ctx.aux.v21Status == 528) &&
             (((ctx.aux.vn0Status == 0 || ctx.aux.vn0Status == 1) && (ctx.aux.vn1Status == 0 || ctx.aux.vn1Status == 1)) ||
              (ctx.aux.vn0Status == 0 && ctx.aux.vn1Status == 16)));
        const bool passPsNom =
            std::isfinite(ctx.aux.preshower0Charge) && ctx.aux.preshower0Charge > 2.5f &&
            std::isfinite(ctx.aux.preshower1Charge) && ctx.aux.preshower1Charge > 2.5f;
        const bool passPsEff =
            std::isfinite(ctx.ps0Eff) && ctx.ps0Eff > 2.5f &&
            std::isfinite(ctx.ps1Eff) && ctx.ps1Eff > 2.5f;
        const bool passV2T456 =
            std::isfinite(ctx.aux.veto20Charge) && ctx.aux.veto20Charge > 40.0f &&
            std::isfinite(ctx.aux.veto21Charge) && ctx.aux.veto21Charge > 40.0f;
        const double yTrig = ctx.tk.validPos[3] ? ctx.tk.y[3] : kNaN;
        const bool passTimT456 =
            std::isfinite(yTrig) &&
            ((yTrig > 20.0 && std::isfinite(ctx.aux.timingTopCharge) && ctx.aux.timingTopCharge > 20.0f) ||
             (yTrig < -20.0 && std::isfinite(ctx.aux.timingBottomCharge) && ctx.aux.timingBottomCharge > 20.0f) ||
             (yTrig >= -20.0 && yTrig <= 20.0 &&
              std::isfinite(ctx.aux.timingTopCharge) && std::isfinite(ctx.aux.timingBottomCharge) &&
              (ctx.aux.timingTopCharge + ctx.aux.timingBottomCharge) > 20.0f));
        const bool passDownScintT456 = passV2T456 && passTimT456 && (passPsNom || passPsEff);
        const bool passLeadTrkT456 =
            std::isfinite(ctx.tk.leadPz0GeV) && ctx.tk.leadPz0GeV > 100.0 &&
            ctx.tk.leadNLayers >= 7 &&
            std::isfinite(ctx.tk.leadNDoF) && ctx.tk.leadNDoF >= 9.0 &&
            std::isfinite(ctx.tk.leadChi2NDF) && ctx.tk.leadChi2NDF < 15.0;
        const bool finiteGeomT456 =
            std::isfinite(ctx.tk.leadRMax) && std::isfinite(rIFT) &&
            std::isfinite(rVN) && std::isfinite(ctx.tk.leadThetaMrad);
        const bool passTrkQual =
            passLeadTrkT456 &&
            std::isfinite(ctx.tk.leadThetaMrad) && ctx.tk.leadThetaMrad < 25.0;
        const bool passLeadCoreNoRVN =
            passDownScint && passTrkQual &&
            std::isfinite(ctx.tk.leadRMax) && ctx.tk.leadRMax < 95.0 &&
            std::isfinite(rIFT) && rIFT < 95.0;
        const bool passCrEdgeVN = ctx.isColl && passLeadCoreNoRVN && std::isfinite(rVN) && rVN >= 120.0;

        const bool act0 = !ctx.eval0.zoneA;
        const bool act1 = !ctx.eval1.zoneA;
        const bool passNonCollV3 =
            ctx.isNonColl && passCaloNuClean && passDownScintT456 && passLeadTrkT456 && finiteGeomT456;
        const bool passSrZoneA =
            ctx.isColl && !ctx.isCosmic && !ctx.isDeadVetoNuHv && ctx.isKinematicSR && !act0 && !act1;
        const bool passCrGeomZoneA =
            ctx.isColl && !ctx.isCosmic && !ctx.isDeadVetoNuHv && passDownScint && !act0 && !act1 &&
            passLeadTrkT456 && finiteGeomT456 &&
            rVN < 120.0 && ctx.tk.leadRMax < 135.0 && rIFT < 135.0 && ctx.tk.leadThetaMrad < 55.0;

        // Priority 1 -> V3 (100% unprescaled, structurally disjoint from SR-ZoneB!)
        if (ctx.isCosmic || passNonCollV3 || passSrZoneA || passCrEdgeVN || passCrGeomZoneA) {
            uint16_t flags = 0u;
            if (ctx.isCosmic) flags |= kVaultFlagCosmic;
            if (passNonCollV3) flags |= kVaultFlagNonColl;
            if (passSrZoneA) flags |= kVaultFlagSrZoneA;
            if (passCrEdgeVN) flags |= kVaultFlagCrEdgeVn;
            if (passCrGeomZoneA) flags |= kVaultFlagCrHaloVn;
            // Defense-in-depth: colliding Data V3 must NEVER hold a Zone-B kinematic SR event!
            if (ctx.isColl && !ctx.isCosmic && ctx.isKinematicSR && (act0 || act1)) {
                throw std::logic_error("CRITICAL BLINDING VIOLATION: Colliding Zone-B SR event attempted entry into Vault V3!");
            }
            sl.v3Disjoint.push_back(packVaultPhysicsEvent(ctx, VAULT_V3_DATA_DISJOINT, flags, 1.0f));
            return;
        }

        if (!ctx.isColl) return;

        // Priority 2 -> V4 (Gated Tiered Opt A+: exact T4 ∪ T5 ∪ T6 ∪ S0 kinematic envelope)
        // Tier 4A (unprescaled w=1): 1-hit (era-reduced OR raw40), 2-layer delayed/early/backward
        // tails, single-layer far tails (|dt|,|u|>2.0 || |pull|,|zu|>3.5), & VetoGm delayed sideband.
        // Tier 4B (stratified w=500 SR / w=100 CR): prompt core + 1.45..2.00 ns single-layer shoulders.
        const bool inSrOrCrGeom =
            finiteGeomT456 && rVN < 120.0 &&
            ctx.tk.leadRMax < 135.0 && rIFT < 135.0 && ctx.tk.leadThetaMrad < 55.0;
        const bool inCrHaloVn =
            ctx.schema.hasVetoGm && finiteGeomT456 &&
            ctx.tk.leadRMax < 135.0 && rIFT < 135.0 && ctx.tk.leadThetaMrad < 55.0 &&
            rVN >= 120.0 && rVN < 280.0;
        const bool inT456Region =
            passCaloNuClean && passDownScintT456 && passLeadTrkT456 && (inSrOrCrGeom || inCrHaloVn);

        if (ctx.passPhysTrig && inT456Region) {
            ctx.ensureDownAB();
            const bool za0Raw = std::isfinite(ctx.raw[0].rawCharge) && (ctx.raw[0].rawCharge < 40.0);
            const bool za1Raw = std::isfinite(ctx.raw[1].rawCharge) && (ctx.raw[1].rawCharge < 40.0);
            const bool isOneHitAny = (act0 != act1) || (za0Raw != za1Raw);

            const bool pos2LayerTail =
                (std::isfinite(ctx.dt0) && std::isfinite(ctx.dt1) && ctx.dt0 > 1.30 && ctx.dt1 > 1.30) ||
                (std::isfinite(ctx.u0) && std::isfinite(ctx.u1) && ctx.u0 > 1.30 && ctx.u1 > 1.30) ||
                (std::isfinite(ctx.pull0) && std::isfinite(ctx.pull1) && ctx.pull0 > 2.20 && ctx.pull1 > 2.20) ||
                (std::isfinite(ctx.zu0) && std::isfinite(ctx.zu1) && ctx.zu0 > 2.20 && ctx.zu1 > 2.20);
            const bool neg2LayerTail =
                (std::isfinite(ctx.dt0) && std::isfinite(ctx.dt1) && ctx.dt0 < -1.90 && ctx.dt1 < -1.90) ||
                (std::isfinite(ctx.u0) && std::isfinite(ctx.u1) && ctx.u0 < -1.90 && ctx.u1 < -1.90) ||
                (std::isfinite(ctx.pull0) && std::isfinite(ctx.pull1) && ctx.pull0 < -2.70 && ctx.pull1 < -2.70) ||
                (std::isfinite(ctx.zu0) && std::isfinite(ctx.zu1) && ctx.zu0 < -2.70 && ctx.zu1 < -2.70);
            const bool singleLayerFarTail =
                (std::isfinite(ctx.dt0) && std::abs(ctx.dt0) > 2.00) ||
                (std::isfinite(ctx.dt1) && std::abs(ctx.dt1) > 2.00) ||
                (std::isfinite(ctx.u0) && std::abs(ctx.u0) > 2.00) ||
                (std::isfinite(ctx.u1) && std::abs(ctx.u1) > 2.00) ||
                (std::isfinite(ctx.pull0) && std::abs(ctx.pull0) > 3.50) ||
                (std::isfinite(ctx.pull1) && std::abs(ctx.pull1) > 3.50) ||
                (std::isfinite(ctx.zu0) && std::abs(ctx.zu0) > 3.50) ||
                (std::isfinite(ctx.zu1) && std::abs(ctx.zu1) > 3.50);
            const bool gmDelayedSideband =
                ctx.schema.hasVetoGm && !ctx.isDeadVetoNuHv && !ctx.isKinematicSR && (act0 || act1) &&
                ((ctx.evt.channels[0].valid && std::isfinite(ctx.dt0) && ctx.dt0 > 1.40) ||
                 (ctx.evt.channels[1].valid && std::isfinite(ctx.dt1) && ctx.dt1 > 1.40));

            bool backTail = false;
            if (!isOneHitAny && !pos2LayerTail && !neg2LayerTail && !singleLayerFarTail && !gmDelayedSideband &&
                ctx.down.valid && (act0 || act1)) {
                const auto bk = TimingCalibrator::evaluateBackwardHypothesisCached(
                    ctx.evt, ctx.covCache, ctx.down, act0, act1);
                backTail = bk.valid && (bk.deltaChi2Back > 14.0);
            }
            const bool bothLayerTail = pos2LayerTail || neg2LayerTail || backTail;
            const bool isTier4ATail = bothLayerTail || singleLayerFarTail || gmDelayedSideband;

            // Tier 4A — UNPRESCALED (w = 1.0f)
            if (isOneHitAny || isTier4ATail) {
                assertSafeForV4(ctx, act0, act1);
                uint16_t flags = 0u;
                if (isOneHitAny) flags |= kVaultFlagOneHit;
                if (isTier4ATail) flags |= kVaultFlagTimingTail;
                sl.v4TailsPrompt.push_back(packVaultPhysicsEvent(ctx, VAULT_V4_DATA_TAILS_PROMPT, flags, 1.0f));
                return;
            }

            // Tier 4B — Stratified prompt + 1.45..2.00 ns single-layer shoulders (post blinding!)
            if (ctx.isKinematicSR) {
                constexpr double kProbSrPrompt = 0.002;
                if (deterministicUniform01(ctx.run, ctx.eventID, 0x76345f737250726dULL) < kProbSrPrompt) {
                    assertSafeForV4(ctx, act0, act1);
                    sl.v4TailsPrompt.push_back(packVaultPhysicsEvent(
                        ctx, VAULT_V4_DATA_TAILS_PROMPT, kVaultFlagPromptAnchor, static_cast<float>(1.0 / kProbSrPrompt)));
                }
            } else {
                constexpr double kProbCrGeomPrompt = 0.01;
                if (deterministicUniform01(ctx.run, ctx.eventID, 0x76345f637247656fULL) < kProbCrGeomPrompt) {
                    sl.v4TailsPrompt.push_back(packVaultPhysicsEvent(
                        ctx, VAULT_V4_DATA_TAILS_PROMPT, kVaultFlagPromptAnchor, static_cast<float>(1.0 / kProbCrGeomPrompt)));
                }
            }
            return;
        }

        // Priority 3 -> V5 (CR-LowPz & low-pz muons 25 <= pz0 < 100 GeV, exact T2/T4 quality gate,
        // NOT requiring passDownScint so T2 CR-LowPz & closure-eval Data muons are preserved!)
        if (!ctx.isKinematicSR && ctx.tk.leadNLayers >= 6 &&
            std::isfinite(ctx.tk.leadNDoF) && ctx.tk.leadNDoF >= 9.0 &&
            std::isfinite(ctx.tk.leadChi2NDF) && ctx.tk.leadChi2NDF < 15.0 &&
            std::isfinite(ctx.tk.leadPz0GeV) && ctx.tk.leadPz0GeV >= 25.0 && ctx.tk.leadPz0GeV < 100.0) {
            const bool isLowPzDelayed2L =
                std::isfinite(ctx.dt0) && std::isfinite(ctx.dt1) &&
                ctx.dt0 > 1.40 && ctx.dt1 > 1.40;
            if (isLowPzDelayed2L) {
                if (ctx.isKinematicSR || ctx.tk.leadPz0GeV >= 100.0) {
                    throw std::logic_error("CRITICAL BLINDING VIOLATION: SR/high-pz event attempted entry into Vault V5!");
                }
                sl.v5LowPz.push_back(packVaultPhysicsEvent(
                    ctx, VAULT_V5_DCTR_LOWPZ,
                    static_cast<uint16_t>(kVaultFlagCrLowPz | kVaultFlagTimingTail), 1.0f));
                return;
            }
            constexpr double kProbLowPz = 0.005;
            if (deterministicUniform01(ctx.run, ctx.eventID, 0x76355f6c6f77507aULL) < kProbLowPz) {
                if (ctx.isKinematicSR || ctx.tk.leadPz0GeV >= 100.0) {
                    throw std::logic_error("CRITICAL BLINDING VIOLATION: SR/high-pz event attempted entry into Vault V5!");
                }
                sl.v5LowPz.push_back(packVaultPhysicsEvent(
                    ctx, VAULT_V5_DCTR_LOWPZ, kVaultFlagCrLowPz, static_cast<float>(1.0 / kProbLowPz)));
            }
        }
    }

    void mergeSlots() override {
        if (merged_) return;
        merged_ = true;
        for (const auto& sl : slots_) {
            totalBlinded_ += sl.nBlinded;
            for (const auto& [r, st] : sl.runs) {
                mergedRuns_[r].mergeFrom(st);
            }
            for (const auto& [per, bg] : sl.accB5) {
                mergedAccB5_[per].addFrom(bg);
            }
            for (const auto& [r, td] : sl.truthDenoms) {
                auto& dst = mergedTruthDenoms_[r];
                dst.run = r;
                dst.mergeFrom(td);
            }
            mergedV2_.insert(mergedV2_.end(), sl.v2Calib.begin(), sl.v2Calib.end());
            mergedV3_.insert(mergedV3_.end(), sl.v3Disjoint.begin(), sl.v3Disjoint.end());
            mergedV4_.insert(mergedV4_.end(), sl.v4TailsPrompt.begin(), sl.v4TailsPrompt.end());
            mergedV5_.insert(mergedV5_.end(), sl.v5LowPz.begin(), sl.v5LowPz.end());
            mergedV6_.insert(mergedV6_.end(), sl.v6Fluka.begin(), sl.v6Fluka.end());
            mergedV7_.insert(mergedV7_.end(), sl.v7Genie.begin(), sl.v7Genie.end());
        }

        // Deterministic (run, eventID) ordering for bit-reproducible Vault artifacts
        auto cmpV2 = [](const VaultV2CalibRecord& a, const VaultV2CalibRecord& b) {
            return (a.run != b.run) ? (a.run < b.run) : (a.eventID < b.eventID);
        };
        auto cmpPhys = [](const VaultPhysicsEvent& a, const VaultPhysicsEvent& b) {
            return (a.run != b.run) ? (a.run < b.run) : (a.eventID < b.eventID);
        };
        auto cmpGenie = [](const VaultGenieEvent& a, const VaultGenieEvent& b) {
            return (a.base.run != b.base.run) ? (a.base.run < b.base.run) : (a.base.eventID < b.base.eventID);
        };
        std::sort(mergedV2_.begin(), mergedV2_.end(), cmpV2);
        std::sort(mergedV3_.begin(), mergedV3_.end(), cmpPhys);
        std::sort(mergedV4_.begin(), mergedV4_.end(), cmpPhys);
        std::sort(mergedV5_.begin(), mergedV5_.end(), cmpPhys);
        std::sort(mergedV6_.begin(), mergedV6_.end(), cmpPhys);
        std::sort(mergedV7_.begin(), mergedV7_.end(), cmpGenie);

        totalWritten_ = mergedV2_.size() + mergedV3_.size() + mergedV4_.size() +
                        mergedV5_.size() + mergedV6_.size() + mergedV7_.size();
    }

    void writeOutputs(const EngineConfig& cfg) override {
        mergeSlots();
        const std::string outPath = resolveOutPath(
            cfg.outVault, cfg.outputDir, "vault_" + cfg.sample + ".root");
        ensureParentDir(outPath);

        auto tf = ScannerIo::openOutputRootZstd3(outPath);
        const auto& metaCh = TimingCalibrator::channelMetadata();

        // vault_meta
        {
            TTree meta("vault_meta", "Run3PhysicsVault metadata and blinding invariant audit");
            int format_version = kVaultFormatVersion;
            std::string blinding_guard_version = std::string(TimingBlinding::kGuardVersion) +
                (cfg.isMC() ? " (MC-unblinded)" : "");
            std::string sample = cfg.sample;
            ULong64_t blinding_leaked_data = 0;
            ULong64_t n_blinded_sr_zoneb = totalBlinded_;
            ULong64_t n_v1_runs = mergedRuns_.size();
            ULong64_t n_v2_calib = mergedV2_.size();
            ULong64_t n_v3_disjoint = mergedV3_.size();
            ULong64_t n_v4_tails_prompt = mergedV4_.size();
            ULong64_t n_v5_lowpz = mergedV5_.size();
            ULong64_t n_v6_fluka = mergedV6_.size();
            ULong64_t n_v7_genie = mergedV7_.size();
            meta.Branch("format_version", &format_version);
            meta.Branch("blinding_guard_version", &blinding_guard_version);
            meta.Branch("sample", &sample);
            meta.Branch("blinding_leaked_data", &blinding_leaked_data);
            meta.Branch("n_blinded_sr_zoneb", &n_blinded_sr_zoneb);
            meta.Branch("n_v1_runs", &n_v1_runs);
            meta.Branch("n_v2_calib", &n_v2_calib);
            meta.Branch("n_v3_disjoint", &n_v3_disjoint);
            meta.Branch("n_v4_tails_prompt", &n_v4_tails_prompt);
            meta.Branch("n_v5_lowpz", &n_v5_lowpz);
            meta.Branch("n_v6_fluka", &n_v6_fluka);
            meta.Branch("n_v7_genie", &n_v7_genie);
            meta.Fill();
            meta.Write();
        }

        // V1: Run Ledger + Pass-1 Histograms + B5 Accidental 2D Grids
        {
            TTree tV1("vault_v1_run_ledger", "Vault V1 per-run exposure and blinding ledger");
            VaultV1RunLedgerRow row{};
            attachVaultV1LedgerBranchesWrite(&tV1, row);
            for (const auto& [runNum, st] : mergedRuns_) {
                row = st.row;
                int32_t modeFill = -1;
                uint64_t modeCnt = 0;
                std::ostringstream oss;
                bool first = true;
                for (const auto& [fl, cnt] : st.fillCounts) {
                    if (cnt > modeCnt) { modeCnt = cnt; modeFill = fl; }
                    if (!first) oss << ",";
                    oss << fl << ":" << cnt;
                    first = false;
                }
                row.fill_mode = modeFill;
                row.fill_mode_cnt = static_cast<ULong64_t>(modeCnt);
                row.fill_hist = oss.str();
                tV1.Fill();
            }
            tV1.Write();

            bool anyPass1 = false;
            for (const auto& [r, st] : mergedRuns_) {
                if (st.pass1.initialized) { anyPass1 = true; break; }
            }
            if (anyPass1) {
                TDirectory* dP1 = tf->mkdir("v1_pass1");
                for (const auto& [runNum, st] : mergedRuns_) {
                    if (!st.pass1.initialized) continue;
                    TDirectory* dRun = dP1->mkdir(("run_" + std::to_string(runNum)).c_str());
                    dRun->cd();
                    for (int i = 0; i < kNumChannels; ++i) {
                        const std::string cname = metaCh[i].name;
                        st.pass1.bcidR50[i].toTH1D("h_bcid_r50_" + cname, cname + " bcidTime mod 24.95 (core)").Write();
                        st.pass1.bcidAll[i].toTH1D("h_bcid_all_" + cname, cname + " bcidTime mod 24.95 (all)").Write();
                        st.pass1.dtrigV20[i].toTH1D("h_dtrig_v20_" + cname, cname + " - Veto20 triggerTime").Write();
                        st.pass1.dtrigV10[i].toTH1D("h_dtrig_v10_" + cname, cname + " - Veto10 triggerTime").Write();
                        st.pass1.dtrigDig1St0[i].toTH1D("h_dtrig_dig1_st0_" + cname, cname + " - VetoNu0 dtrig (st0)").Write();
                        st.pass1.dtrigDig1St512[i].toTH1D("h_dtrig_dig1_st512_" + cname, cname + " - VetoNu0 dtrig (st512)").Write();
                        st.pass1.dlocDig1St0[i].toTH1D("h_dloc_dig1_st0_" + cname, cname + " - VetoNu0 dloc (st0)").Write();
                        st.pass1.dlocDig1St512[i].toTH1D("h_dloc_dig1_st512_" + cname, cname + " - VetoNu0 dloc (st512)").Write();
                        st.pass1.rawCharge[i].toTH1D("h_raw_charge_" + cname, cname + " raw_charge").Write();
                    }
                    st.pass1.dtrigT23T01.toTH1D("h_dtrig_T23_T01", "Timing23 - Timing01 triggerTime").Write();
                }
                tf->cd();
            }

            if (!mergedAccB5_.empty()) {
                TDirectory* dB5 = tf->mkdir("v1_acc_b5");
                for (const auto& [per, bg] : mergedAccB5_) {
                    if (!bg.initialized) continue;
                    TDirectory* dPer = dB5->mkdir(per.c_str());
                    dPer->cd();
                    for (int wi = 0; wi < kVaultNWCap; ++wi) {
                        const std::string suf = kVaultWCapNames[wi];
                        bg.accBeam1Vn0[wi].toTH2D("h_acc_beam1_vn0_" + suf, "B5 Beam1 VN0 " + suf)->Write();
                        bg.accBeam1Vn1[wi].toTH2D("h_acc_beam1_vn1_" + suf, "B5 Beam1 VN1 " + suf)->Write();
                        bg.accEmpUnpVn0[wi].toTH2D("h_acc_empunp_vn0_" + suf, "B5 EmpUnp VN0 " + suf)->Write();
                        bg.accEmpUnpVn1[wi].toTH2D("h_acc_empunp_vn1_" + suf, "B5 EmpUnp VN1 " + suf)->Write();
                    }
                }
                tf->cd();
            }
        }

        // V2: T1 Prescaled Calibration Muons
        if (!mergedV2_.empty()) {
            TTree tV2("vault_v2_t1_calib", "Vault V2 T1 prescaled calibration muons (raw uncalibrated timing)");
            VaultV2CalibRecord rec{};
            attachVaultV2BranchesWrite(&tV2, rec);
            for (const auto& r : mergedV2_) { rec = r; tV2.Fill(); }
            tV2.Write();
        }

        auto writePhysTree = [&](const char* name, const char* title, const std::vector<VaultPhysicsEvent>& vec) {
            if (vec.empty()) return;
            TTree t(name, title);
            VaultPhysicsEvent ev{};
            attachVaultPhysicsBranchesWrite(&t, ev);
            for (const auto& row : vec) { ev = row; t.Fill(); }
            t.Write();
        };

        writePhysTree("vault_v3_data_disjoint", "Vault V3 Data disjoint (SR-ZoneA, CR-EdgeVN, NonColl, Cosmic)", mergedV3_);
        writePhysTree("vault_v4_data_tails_and_prompt", "Vault V4 Data 1-hit + timing/back tails + stratified prompt anchors", mergedV4_);
        writePhysTree("vault_v5_dctr_lowpz", "Vault V5 Data stratified CR-LowPz & low-pz muons", mergedV5_);
        writePhysTree("vault_v6_fluka_mc", "Vault V6 FLUKA MC all longTracks>=1", mergedV6_);

        // V7: GENIE MC + Truth Denominators
        if (!mergedV7_.empty()) {
            TTree tV7("vault_v7_genie_mc", "Vault V7 GENIE MC all longTracks>=1 + 62 ML features + optional HITS truth");
            VaultGenieEvent gev{};
            attachVaultGenieBranchesWrite(&tV7, gev);
            for (const auto& row : mergedV7_) { gev = row; tV7.Fill(); }
            tV7.Write();
        }
        if (!mergedTruthDenoms_.empty()) {
            TTree tTr("vault_v7_truth_denoms", "Vault V7 GENIE per-run fiducial truth denominators");
            TruthDenomRow tr{};
            tTr.Branch("run", &tr.run);
            tTr.Branch("bin30_box_m12", tr.bin30BoxM12.data(), "bin30_box_m12[30]/D");
            tTr.Branch("bin30_lead_m12", tr.bin30LeadM12.data(), "bin30_lead_m12[30]/D");
            tTr.Branch("bin30_box_p12", tr.bin30BoxP12.data(), "bin30_box_p12[30]/D");
            tTr.Branch("bin30_lead_p12", tr.bin30LeadP12.data(), "bin30_lead_p12[30]/D");
            tTr.Branch("fid_E_nu", tr.fidEnu.data(), "fid_E_nu[24]/D");
            tTr.Branch("fid_pz_mu", tr.fidPzMu.data(), "fid_pz_mu[24]/D");
            tTr.Branch("fid_y_inel", tr.fidYInel.data(), "fid_y_inel[20]/D");
            tTr.Branch("fid_z_vtx", tr.fidZVtx.data(), "fid_z_vtx[30]/D");
            tTr.Branch("fid_r_vtx", tr.fidRVtx.data(), "fid_r_vtx[20]/D");
            tTr.Branch("fid_q_mu", tr.fidQMu.data(), "fid_q_mu[2]/D");
            for (const auto& [r, row] : mergedTruthDenoms_) { tr = row; tTr.Fill(); }
            tTr.Write();
        }

        tf->Close();
        INFO("ConsumerVault wrote ", outPath,
             " (V1_runs=", mergedRuns_.size(),
             " V2=", mergedV2_.size(),
             " V3=", mergedV3_.size(),
             " V4=", mergedV4_.size(),
             " V5=", mergedV5_.size(),
             " V6=", mergedV6_.size(),
             " V7=", mergedV7_.size(),
             " blinded=", totalBlinded_, ")");
    }

    uint64_t totalBlinded() const override { return totalBlinded_; }
    uint64_t totalRecordsWritten() const override { return totalWritten_; }

private:
    static void assertSafeForV4(const SharedEventContext& ctx, bool act0, bool act1) {
        if (ctx.blindedCalibrated) {
            throw std::logic_error("CRITICAL BLINDING VIOLATION: blindedCalibrated event attempted entry into V4!");
        }
        if (ctx.isColl && !ctx.isCosmic && ctx.isKinematicSR && (act0 || act1)) {
            // Exact match to TimingBlinding::isBlindedSRZoneB for both 1-hit and 2-hit prompt SR!
            const bool layer0Ok = !act0 || (ctx.evt.channels[0].valid && std::isfinite(ctx.dt0) && ctx.dt0 <= 1.5);
            const bool layer1Ok = !act1 || (ctx.evt.channels[1].valid && std::isfinite(ctx.dt1) && ctx.dt1 <= 1.5);
            if (!ctx.down.valid || !layer0Ok || !layer1Ok) {
                throw std::logic_error(
                    "CRITICAL BLINDING VIOLATION: Non-prompt/unfitted kinematic SR Zone-B event attempted entry into V4!");
            }
            if (ctx.hasDownNoPS23) {
                const bool l0No = !act0 || (ctx.evt.channels[0].valid && std::isfinite(ctx.dt0NoPS23) && ctx.dt0NoPS23 <= 1.5);
                const bool l1No = !act1 || (ctx.evt.channels[1].valid && std::isfinite(ctx.dt1NoPS23) && ctx.dt1NoPS23 <= 1.5);
                if (!ctx.downNoPS23.valid || !l0No || !l1No) {
                    throw std::logic_error(
                        "CRITICAL BLINDING VIOLATION: downNoPS23-blinded SR Zone-B event attempted entry into V4!");
                }
            }
        }
    }

    VaultRunState& getRunState(unsigned int slot, const SharedEventContext& ctx) {
        auto& st = slots_[slot].runs[ctx.run];
        if (st.row.run == 0) {
            st.row.run = ctx.run;
            st.row.period = ctx.isMC ? std::string(ctx.isGenie ? "GENIE" : "FLUKA")
                                     : (ctx.isCosmic ? std::string("COSMIC") : canonicalPeriodForDataRun(ctx.run));
            st.row.is_mc = ctx.isMC ? 1 : 0;
            st.row.is_genie = ctx.isGenie ? 1 : 0;
            st.row.is_cosmic = ctx.isCosmic ? 1 : 0;
            st.row.has_veto11 = ctx.schema.hasNativeVeto11 ? 1 : 0;
            st.row.has_ps23 = ctx.schema.hasPreshower23 ? 1 : 0;
            st.row.has_muon = ctx.schema.hasMuon ? 1 : 0;
            st.row.has_reduced_charge = ctx.schema.hasReducedCharge ? 1 : 0;
            st.row.effective_has_reduced_charge = ctx.effectiveHasRedQ ? 1 : 0;
            st.row.has_vetogm = ctx.schema.hasVetoGm ? 1 : 0;
            st.row.broken_ps_p0013 = ctx.isBrokenPsP0013 ? 1 : 0;
            st.row.dead_vetonu_hv = ctx.isDeadVetoNuHv ? 1 : 0;
        }
        return st;
    }

    void fillV1Pass1AndV2Calib(unsigned int slot, const SharedEventContext& ctx) {
        const auto& meta = TimingCalibrator::channelMetadata();
        const auto& tk = ctx.tk;

        // Re-combine Timing01/Timing23 with pairCal=nullptr (exact T1 standalone behavior, zero circularity!)
        RawInputArray raw = ctx.raw;
        raw[6] = TimingCalibrator::combineTimingPairWithStatus(
            ctx.tpmts.status[0], ctx.tpmts.bcid[0], ctx.tpmts.trig[0], ctx.tpmts.loc[0], ctx.tpmts.qRaw[0], ctx.tpmts.width[0],
            ctx.tpmts.status[1], ctx.tpmts.bcid[1], ctx.tpmts.trig[1], ctx.tpmts.loc[1], ctx.tpmts.qRaw[1], ctx.tpmts.width[1],
            tk.x[3], tk.y[3], tk.validPos[3], nullptr);
        raw[7] = TimingCalibrator::combineTimingPairWithStatus(
            ctx.tpmts.status[2], ctx.tpmts.bcid[2], ctx.tpmts.trig[2], ctx.tpmts.loc[2], ctx.tpmts.qRaw[2], ctx.tpmts.width[2],
            ctx.tpmts.status[3], ctx.tpmts.bcid[3], ctx.tpmts.trig[3], ctx.tpmts.loc[3], ctx.tpmts.qRaw[3], ctx.tpmts.width[3],
            tk.x[3], tk.y[3], tk.validPos[3], nullptr);

        // Exact T1 Pass-1 single-muon selection & histograms (matching ConsumerT1 verbatim!)
        const bool is1TrkClean =
            (ctx.longTracks == 1) &&
            std::isfinite(tk.leadPz0GeV) && tk.leadPz0GeV > 30.0 &&
            tk.leadNLayers >= 6 &&
            std::isfinite(tk.leadNDoF) && tk.leadNDoF >= 9.0 &&
            std::isfinite(tk.leadChi2NDF) && tk.leadChi2NDF < 15.0 &&
            tk.validPos[3];

        if (is1TrkClean && std::abs(tk.x[3]) < 120.0 && std::abs(tk.y[3]) < 120.0) {
            auto& p1 = getRunState(slot, ctx).pass1;
            p1.ensureInit();
            const int iV20 = static_cast<int>(TimingChannel::Veto20);
            const int iV10 = static_cast<int>(TimingChannel::Veto10);
            const int iVn0 = static_cast<int>(TimingChannel::VetoNu0);
            const uint16_t m512 = ctx.rawStatusMasks[0];
            const uint16_t m4 = ctx.rawStatusMasks[2];

            const bool v20Ok = raw[iV20].present && raw[iV20].goodStatus &&
                               ((m4 & (1u << iV20)) == 0) &&
                               raw[iV20].rawCharge > meta[iV20].mipThresholdPC &&
                               std::isfinite(raw[iV20].triggerTime);
            const bool v10Ok = raw[iV10].present && raw[iV10].goodStatus &&
                               ((m4 & (1u << iV10)) == 0) &&
                               raw[iV10].rawCharge > meta[iV10].mipThresholdPC &&
                               std::isfinite(raw[iV10].triggerTime);
            const bool dig1Ok = raw[iVn0].present && raw[iVn0].goodStatus &&
                                ((m512 & (1u << iVn0)) == 0) &&
                                ((m4 & (1u << iVn0)) == 0) &&
                                raw[iVn0].rawCharge > meta[iVn0].mipThresholdPC &&
                                std::isfinite(raw[iVn0].triggerTime);

            for (int c = 0; c < kNumChannels; ++c) {
                const auto& in = raw[c];
                if (!in.present || !in.goodStatus) continue;
                const uint16_t bit = static_cast<uint16_t>(1u << c);
                const int pIdx = kChannelPlaneIdx[c];
                const bool fidOk = channelFiducialOk(c, in.xMm, in.yMm, tk.validPos[pIdx]);
                if (fidOk && std::isfinite(in.rawCharge)) p1.rawCharge[c].fill(in.rawCharge);
                if (!fidOk || !(in.rawCharge > meta[c].mipThresholdPC)) continue;

                if (std::isfinite(in.bcidTime)) {
                    double bcidMod = std::fmod(in.bcidTime, kLhcClockPeriodNs);
                    if (bcidMod < 0.0) bcidMod += kLhcClockPeriodNs;
                    p1.bcidAll[c].fill(bcidMod);
                    const double rMm = std::hypot(in.xMm, in.yMm);
                    const bool coreR = (c == static_cast<int>(TimingChannel::Timing01) ||
                                        c == static_cast<int>(TimingChannel::Timing23))
                                           ? (rMm < 60.0)
                                           : (rMm < 50.0);
                    if (coreR) p1.bcidR50[c].fill(bcidMod);
                }
                if (v20Ok && std::isfinite(in.triggerTime)) {
                    p1.dtrigV20[c].fill(in.triggerTime - raw[iV20].triggerTime);
                }
                if (v10Ok && std::isfinite(in.triggerTime)) {
                    p1.dtrigV10[c].fill(in.triggerTime - raw[iV10].triggerTime);
                }
                if (dig1Ok && std::isfinite(in.triggerTime)) {
                    const double dTrigDig1 = in.triggerTime - raw[iVn0].triggerTime;
                    if ((m512 & bit) != 0) {
                        p1.dtrigDig1St512[c].fill(dTrigDig1);
                        if (std::isfinite(in.localTime) && std::isfinite(raw[iVn0].localTime)) {
                            p1.dlocDig1St512[c].fill(in.localTime - raw[iVn0].localTime);
                        }
                    } else {
                        p1.dtrigDig1St0[c].fill(dTrigDig1);
                        if (std::isfinite(in.localTime) && std::isfinite(raw[iVn0].localTime)) {
                            p1.dlocDig1St0[c].fill(in.localTime - raw[iVn0].localTime);
                        }
                    }
                }
            }
            const int iT01 = static_cast<int>(TimingChannel::Timing01);
            const int iT23 = static_cast<int>(TimingChannel::Timing23);
            if (raw[iT01].present && raw[iT01].goodStatus && raw[iT01].rawCharge > meta[iT01].mipThresholdPC &&
                raw[iT23].present && raw[iT23].goodStatus && raw[iT23].rawCharge > meta[iT23].mipThresholdPC &&
                std::isfinite(raw[iT01].triggerTime) && std::isfinite(raw[iT23].triggerTime)) {
                p1.dtrigT23T01.fill(raw[iT23].triggerTime - raw[iT01].triggerTime);
            }
        }

        // Exact T1 Pass-2 Cat0–Cat3 selection, prescales, weights & salts (matching ConsumerT1 verbatim!)
        const bool is2TrkClean = (ctx.longTracks == 2) && tk.clean2Trk && tk.validPos[3];
        const bool is3TrkClean = (ctx.longTracks == 3) && tk.clean3Trk && tk.validPos[3];
        if (!is1TrkClean && !is2TrkClean && !is3TrkClean) return;
        if (std::abs(tk.x[3]) >= 150.0 || std::abs(tk.y[3]) >= 150.0) return;

        const std::string per = TimingCalibrator::periodForDataRun(ctx.run);
        uint8_t isCat0 = 0, isCat1 = 0, isCat2 = 0, isCat3 = 0;
        float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f;

        if (is1TrkClean) {
            const auto [pCore, pEdge] = vaultT1PeriodPrescaleProbs(per);
            const bool isEdge = (std::abs(tk.x[3]) > 85.0 || std::abs(tk.y[3]) > 85.0 ||
                                 (tk.validPos[0] && (std::abs(tk.x[0]) > 85.0 || std::abs(tk.y[0]) > 85.0)));
            const double p0 = isEdge ? pEdge : pCore;
            if (deterministicUniform01(ctx.run, ctx.eventID, 0x1111222233334444ULL) < p0) {
                isCat0 = 1;
                w0 = static_cast<float>(1.0 / p0);
            }
            bool hasLowQProbe = false;
            for (int c = 0; c < kNumChannels; ++c) {
                const auto& in = raw[c];
                if (!in.present || !in.goodStatus || !std::isfinite(in.rawCharge)) continue;
                if (in.rawCharge > meta[c].mipThresholdPC) continue; // sub-MIP low-Q probe!
                const int pIdx = kChannelPlaneIdx[c];
                if (!tk.validPos[pIdx] || std::abs(tk.x[pIdx]) >= 140.0 || std::abs(tk.y[pIdx]) >= 140.0) continue;
                const bool isPs = (c >= static_cast<int>(TimingChannel::Preshower0) &&
                                   c <= static_cast<int>(TimingChannel::Preshower3));
                if ((isPs && in.rawCharge >= 0.6) || (!isPs && in.rawCharge >= 12.0)) {
                    hasLowQProbe = true;
                    break;
                }
            }
            if (hasLowQProbe) {
                const double p1 = (per == "2024_postCaloNu") ? 0.15 : 0.05;
                if (deterministicUniform01(ctx.run, ctx.eventID, 0x5555666677778888ULL) < p1) {
                    isCat1 = 1;
                    w1 = static_cast<float>(1.0 / p1);
                }
            }
        }
        if (is2TrkClean) {
            const double p2 = (per == "2025") ? 0.08 : ((per == "2024_postCaloNu") ? 0.35 : 0.15);
            if (deterministicUniform01(ctx.run, ctx.eventID, 0x9999aaaabbbbccccULL) < p2) {
                isCat2 = 1;
                w2 = static_cast<float>(1.0 / p2);
            }
        }
        if (is3TrkClean) {
            isCat3 = 1;
        }
        if (!isCat0 && !isCat1 && !isCat2 && !isCat3) return;

        VaultV2CalibRecord rec{};
        rec.run = ctx.run;
        rec.eventID = ctx.eventID;
        rec.is_cat0 = isCat0;
        rec.is_cat1 = isCat1;
        rec.is_cat2 = isCat2;
        rec.is_cat3 = isCat3;
        rec.w0 = w0;
        rec.w1 = w1;
        rec.w2 = w2;
        rec.n_long_tracks = ctx.longTracks;
        rec.pz0_lead_gev = static_cast<float>(tk.leadPz0GeV);
        rec.pz0_sub_gev = static_cast<float>(tk.subPz0GeV);
        rec.d12_trig_mm = static_cast<float>(tk.d12TrigMm);
        rec.d12_vn_mm = static_cast<float>(tk.d12VnMm);
        rec.d12_ps1_mm = static_cast<float>(tk.d12Ps1Mm);
        rec.sub_x_trig = static_cast<float>(tk.subXTrig);
        rec.sub_y_trig = static_cast<float>(tk.subYTrig);
        rec.sub_x_vn = static_cast<float>(tk.subXVN);
        rec.sub_y_vn = static_cast<float>(tk.subYVN);

        uint8_t vmask = 0;
        for (int p = 0; p < 8; ++p) {
            if (tk.validPos[p]) vmask |= static_cast<uint8_t>(1u << p);
            rec.trk_x[p] = static_cast<float>(tk.x[p]);
            rec.trk_y[p] = static_cast<float>(tk.y[p]);
        }
        rec.valid_pos_mask = vmask;

        uint16_t pmask = 0;
        for (int i = 0; i < kNumChannels; ++i) {
            if (raw[i].present) pmask |= static_cast<uint16_t>(1u << i);
            rec.bcid_time[i] = static_cast<float>(raw[i].bcidTime);
            rec.trig_time[i] = static_cast<float>(raw[i].triggerTime);
            rec.loc_time[i] = static_cast<float>(raw[i].localTime);
            rec.q_raw[i] = static_cast<float>(raw[i].rawCharge);
            rec.width[i] = static_cast<float>(raw[i].width);
            rec.ch_status[i] = raw[i].rawStatus;
        }
        rec.present_mask = pmask;

        for (int k = 0; k < 4; ++k) {
            rec.tpmt_bcid[k] = ctx.tpmts.bcid[k];
            rec.tpmt_trig[k] = ctx.tpmts.trig[k];
            rec.tpmt_loc[k] = ctx.tpmts.loc[k];
            rec.tpmt_q[k] = ctx.tpmts.qRaw[k];
            rec.tpmt_w[k] = ctx.tpmts.width[k];
            rec.tpmt_status[k] = ctx.tpmts.status[k];
        }
        slots_[slot].v2Calib.push_back(rec);
    }

    struct SlotData {
        uint64_t nBlinded{0};
        std::unordered_map<int, VaultRunState> runs;
        std::unordered_map<std::string, VaultB5AccPeriodGrids> accB5;
        std::unordered_map<int, TruthDenomRow> truthDenoms;
        std::vector<VaultV2CalibRecord> v2Calib;
        std::vector<VaultPhysicsEvent> v3Disjoint;
        std::vector<VaultPhysicsEvent> v4TailsPrompt;
        std::vector<VaultPhysicsEvent> v5LowPz;
        std::vector<VaultPhysicsEvent> v6Fluka;
        std::vector<VaultGenieEvent> v7Genie;
    };

    EngineConfig cfg_;
    std::shared_ptr<const TimingCalibrator> calib_;
    std::shared_ptr<const HitsTruthTable> hitsTruth_;
    std::vector<SlotData> slots_;

    bool merged_{false};
    uint64_t totalBlinded_{0};
    uint64_t totalWritten_{0};
    std::map<int, VaultRunState> mergedRuns_;
    std::map<std::string, VaultB5AccPeriodGrids> mergedAccB5_;
    std::map<int, TruthDenomRow> mergedTruthDenoms_;
    std::vector<VaultV2CalibRecord> mergedV2_;
    std::vector<VaultPhysicsEvent> mergedV3_;
    std::vector<VaultPhysicsEvent> mergedV4_;
    std::vector<VaultPhysicsEvent> mergedV5_;
    std::vector<VaultPhysicsEvent> mergedV6_;
    std::vector<VaultGenieEvent> mergedV7_;
};

// ── ConsumerS0: Exact SR-ZoneA Cutflow + Snapshot Matching ./analysis ────────

enum S0CutStep : int {
    S0_INPUT = 0,
    S0_GRL,
    S0_COLLIDING,
    S0_TRIGGER,
    S0_NOT_DEAD_HV,
    S0_NOT_CALONU_PMT,
    S0_LONG_TRACK,
    S0_CALONU_STATUS,
    S0_VETO2_CHARGE,
    S0_TIMING_CHARGE,
    S0_PRESHOWER_CHARGE,
    S0_TRK_PZ,
    S0_TRK_NLAYERS,
    S0_TRK_NDOF,
    S0_TRK_CHI2,
    S0_TRK_RMAX,
    S0_TRK_RIFT,
    S0_TRK_RVETONU,
    S0_TRK_THETA,
    S0_AUX_LOOKUP,
    S0_VETONU_ZONEA,
    S0_NUM_STEPS
};

inline constexpr std::array<const char*, S0_NUM_STEPS> kS0CutNames = {{
    "Input",
    "Good and non-excluded times",
    "Colliding",
    "Trigger",
    "Not dead VetoNu HV run",
    "Remove CaloNu PMT region (truth)",
    "At least one long track",
    "CaloNu status cleaning",
    "Veto20 and Veto21 charge > 40 pC",
    "Timing Station Charge > 20 pC",
    "Preshower Charge > 2.5 pC",
    "Track pz > 100 GeV",
    "Leading track has >= 7 layers",
    "Track nDoF >= 9",
    "Leading track has chi2/ndof < 15",
    "Track R at max radius < 95 mm",
    "Track R at IFT < 95 mm",
    "Track rVetoNu < 120 mm",
    "Leading track theta < 25 mrad",
    "AuxLookupSuccess",
    "VetoNu Zone A"
}};

class ConsumerS0 final : public IEventConsumer {
public:
    ConsumerS0(const EngineConfig& cfg,
               unsigned int nSlots,
               const std::shared_ptr<const TimingCalibrator>& calib)
        : cfg_(cfg), calib_(calib), slots_(nSlots) {}

    std::string name() const override { return "s0"; }

    void onStage1(unsigned int slot, const SharedEventContext& ctx) override {
        auto& sl = slots_[slot];
        sl.runsSeen.insert(ctx.run);
        auto& cf = sl.cutflow;
        ++cf[S0_INPUT];
        if (!ctx.isMC) {
            // Aligned with ConsumerVault::onStage1 (GRL gate before Colliding/Trigger)
            // so cold-scan and replay-vault cutflows match identically!
            if (!ctx.grlGood) return;
            ++cf[S0_GRL];
            if (!ctx.isColl) return;
            ++cf[S0_COLLIDING];
            if (!ctx.passPhysTrig) return;
            ++cf[S0_TRIGGER];
            if (ctx.isDeadVetoNuHv) return;
            ++cf[S0_NOT_DEAD_HV];
            ++cf[S0_NOT_CALONU_PMT];
        } else {
            ++cf[S0_GRL];
            ++cf[S0_COLLIDING];
            ++cf[S0_TRIGGER];
            ++cf[S0_NOT_DEAD_HV];
            if (ctx.isGenie && ctx.genie.vetoCaloNuPmt) return;
            ++cf[S0_NOT_CALONU_PMT];
        }
        if (ctx.longTracks > 0) {
            ++cf[S0_LONG_TRACK];
        }
    }

    void onBlinded(unsigned int slot, const SharedEventContext& ctx) override {
        auto& sl = slots_[slot];
        ++sl.nBlinded;
        // Maintain strictly post-blinding-guard cutflow (ZERO blinding side-channel, matching Analyis.cxx:642-647!)
        if (!ctx.isMC && !ctx.isReplay) {
            auto& sub = sl.blindedSub;
            ++sub[S0_INPUT];
            if (ctx.grlGood) {
                ++sub[S0_GRL];
                if (ctx.isColl) {
                    ++sub[S0_COLLIDING];
                    if (ctx.passPhysTrig) {
                        ++sub[S0_TRIGGER];
                        if (!ctx.isDeadVetoNuHv) {
                            ++sub[S0_NOT_DEAD_HV];
                            ++sub[S0_NOT_CALONU_PMT];
                            if (ctx.longTracks > 0) ++sub[S0_LONG_TRACK];
                        }
                    }
                }
            }
        }
    }

    void onReplayRunLedger(const VaultV1RunLedgerRow& row) override {
        auto& sl = slots_[0];
        sl.runsSeen.insert(row.run);
        auto& cf = sl.cutflow;
        const uint64_t b = (row.is_mc == 0) ? row.n_blinded_sr_zoneb : 0ULL;
        const uint64_t postTotal = (row.n_total >= b) ? (row.n_total - b) : 0ULL;
        cf[S0_INPUT] += postTotal;
        if (row.is_mc == 0) {
            const uint64_t grlPass = (row.n_total >= row.n_grl_fail) ? (row.n_total - row.n_grl_fail) : 0ULL;
            const uint64_t postGrl = (grlPass >= b) ? (grlPass - b) : 0ULL;
            const uint64_t postColl = (row.n_colliding >= b) ? (row.n_colliding - b) : 0ULL;
            const uint64_t postTrig = (row.n_colliding_phys_trig >= b) ? (row.n_colliding_phys_trig - b) : 0ULL;
            cf[S0_GRL] += postGrl;
            cf[S0_COLLIDING] += postColl;
            cf[S0_TRIGGER] += postTrig;
            if (row.dead_vetonu_hv == 0) {
                const uint64_t postLt = (row.n_long_trk_coll_trig >= b) ? (row.n_long_trk_coll_trig - b) : 0ULL;
                cf[S0_NOT_DEAD_HV] += postTrig;
                cf[S0_NOT_CALONU_PMT] += postTrig;
                cf[S0_LONG_TRACK] += postLt;
            }
        } else {
            cf[S0_GRL] += row.n_total;
            cf[S0_COLLIDING] += row.n_total;
            cf[S0_TRIGGER] += row.n_total;
            cf[S0_NOT_DEAD_HV] += row.n_total;
            cf[S0_NOT_CALONU_PMT] += row.n_colliding;
            cf[S0_LONG_TRACK] += row.n_long_trk_coll_trig;
        }
        sl.nBlinded += b;
    }

    void onUnblindedEvent(unsigned int slot, SharedEventContext& ctx) override {
        if (!ctx.isMC) {
            if (ctx.isCosmic || !ctx.isColl || !ctx.passPhysTrig || !ctx.grlGood || ctx.isDeadVetoNuHv) {
                return;
            }
        } else if (ctx.isGenie && ctx.genie.vetoCaloNuPmt) {
            return;
        }
        if (ctx.longTracks <= 0) return;

        auto& sl = slots_[slot];
        sl.runsSeen.insert(ctx.run);
        auto& cf = sl.cutflow;
        const uint64_t wi = ctx.isReplay ? static_cast<uint64_t>(std::llround(std::max(1.0f, ctx.replayWeight))) : 1ULL;

        // Exact CaloNu period scintillator status cleaning matching Analyis.cxx:536,597-598 & definitions.yaml:79-89
        if (!ctx.isMC) {
            const bool isCaloNuPeriod = (ctx.run >= 15821 && ctx.run <= 16924);
            if (isCaloNuPeriod) {
                const bool badVeto2 = (ctx.aux.v20Status == 528 || ctx.aux.v21Status == 528);
                const bool goodVn =
                    ((ctx.aux.vn0Status == 0 || ctx.aux.vn0Status == 1) &&
                     (ctx.aux.vn1Status == 0 || ctx.aux.vn1Status == 1)) ||
                    (ctx.aux.vn0Status == 0 && ctx.aux.vn1Status == 16);
                if (badVeto2 || !goodVn) return;
            }
        }
        cf[S0_CALONU_STATUS] += wi;

        if (!(std::isfinite(ctx.aux.veto20Charge) && ctx.aux.veto20Charge > 40.0f &&
              std::isfinite(ctx.aux.veto21Charge) && ctx.aux.veto21Charge > 40.0f)) return;
        cf[S0_VETO2_CHARGE] += wi;

        const double yTrig = ctx.tk.validPos[3] ? ctx.tk.y[3] : kNaN;
        const bool hitsTiming = std::isfinite(yTrig) &&
            ((yTrig > 20.0 && std::isfinite(ctx.aux.timingTopCharge) && ctx.aux.timingTopCharge > 20.0f) ||
             (yTrig < -20.0 && std::isfinite(ctx.aux.timingBottomCharge) && ctx.aux.timingBottomCharge > 20.0f) ||
             (yTrig >= -20.0 && yTrig <= 20.0 &&
              std::isfinite(ctx.aux.timingTopCharge) && std::isfinite(ctx.aux.timingBottomCharge) &&
              (ctx.aux.timingTopCharge + ctx.aux.timingBottomCharge) > 20.0f));
        if (!hitsTiming) return;
        cf[S0_TIMING_CHARGE] += wi;

        if (!(std::isfinite(ctx.ps0Eff) && ctx.ps0Eff > 2.5f &&
              std::isfinite(ctx.ps1Eff) && ctx.ps1Eff > 2.5f)) return;
        cf[S0_PRESHOWER_CHARGE] += wi;

        if (!(std::isfinite(ctx.tk.leadPz0GeV) && ctx.tk.leadPz0GeV > 100.0)) return;
        cf[S0_TRK_PZ] += wi;
        if (ctx.tk.leadNLayers < 7) return;
        cf[S0_TRK_NLAYERS] += wi;
        if (!(std::isfinite(ctx.tk.leadNDoF) && ctx.tk.leadNDoF >= 9.0)) return;
        cf[S0_TRK_NDOF] += wi;
        if (!(std::isfinite(ctx.tk.leadChi2NDF) && ctx.tk.leadChi2NDF < 15.0)) return;
        cf[S0_TRK_CHI2] += wi;
        if (!(std::isfinite(ctx.tk.leadRMax) && ctx.tk.leadRMax < 95.0)) return;
        cf[S0_TRK_RMAX] += wi;

        const double rIFT = ctx.tk.validPos[2] ? std::hypot(ctx.tk.x[2], ctx.tk.y[2]) : kNaN;
        if (!(std::isfinite(rIFT) && rIFT < 95.0)) return;
        cf[S0_TRK_RIFT] += wi;

        const double rVN = ctx.tk.validPos[0] ? std::hypot(ctx.tk.x[0], ctx.tk.y[0]) : kNaN;
        if (!(std::isfinite(rVN) && rVN < 120.0)) return;
        cf[S0_TRK_RVETONU] += wi;

        if (!(std::isfinite(ctx.tk.leadThetaMrad) && ctx.tk.leadThetaMrad < 25.0)) return;
        cf[S0_TRK_THETA] += wi;

        // Exact AuxLookupSuccess matching Analyis.cxx:782-791
        const bool auxOk = !ctx.useAuxForEvent ||
            (ctx.auxFound && !ctx.auxDuplicateConflict && !ctx.auxBcidMismatch);
        if (!auxOk) return;
        cf[S0_AUX_LOOKUP] += wi;

        // Exact SR-ZoneA (both VetoNu layers in Zone A)
        if (!(ctx.eval0.zoneA && ctx.eval1.zoneA)) return;
        cf[S0_VETONU_ZONEA] += wi;

        // HARD DEFENSE-IN-DEPTH BLINDING ASSERTION FOR DATA
        if (!ctx.isMC && (ctx.blindedCalibrated || !ctx.eval0.zoneA || !ctx.eval1.zoneA)) {
            throw std::logic_error("CRITICAL BLINDING VIOLATION: Non-ZoneA/blinded Data event reached ConsumerS0!");
        }

        S0EventRecord rec{};
        rec.run = ctx.run;
        rec.eventID = ctx.eventID;
        rec.eventTime = ctx.eventTime;
        rec.BCID = ctx.physBcid;
        rec.fillNumber = ctx.fillNumber;
        rec.crossingAngle = ctx.crossingAngle;
        rec.distanceToCollidingBCID = ctx.distColl;
        rec.inputBits = ctx.inputBits;
        rec.longTracks = ctx.longTracks;
        rec.LeadTrack_pz0 = ctx.tk.leadPz0GeV;
        rec.LeadTrack_p0 = ctx.tk.leadP0GeV;
        rec.LeadTrack_charge = ctx.tk.leadCharge;
        // Exact definitions.yaml:167: LeadTrack_charge / Track_pz0 (in e/MeV!)
        rec.LeadTrack_qop = (std::isfinite(ctx.tk.leadCharge) && std::isfinite(ctx.tk.leadPz0GeV) && ctx.tk.leadPz0GeV != 0.0)
            ? (ctx.tk.leadCharge / (ctx.tk.leadPz0GeV * 1000.0))
            : kNaN;
        rec.LeadTrack_nLayers = ctx.tk.leadNLayers;
        rec.LeadTrack_nDoF = ctx.tk.leadNDoF;
        rec.LeadTrack_Chi2_NDF = ctx.tk.leadChi2NDF;
        rec.LeadTrack_r_atMaxRadius = ctx.tk.leadRMax;
        rec.LeadTrack_rIFT = rIFT;
        rec.LeadTrack_rVetoNu = rVN;
        rec.LeadTrack_Theta = ctx.tk.leadThetaMrad;
        rec.Lead_Track_Y_atTrig = yTrig;
        rec.Veto20_charge = ctx.aux.veto20Charge;
        rec.Veto21_charge = ctx.aux.veto21Charge;
        rec.Timing_charge_bottom = ctx.aux.timingBottomCharge;
        rec.Timing_charge_top = ctx.aux.timingTopCharge;
        rec.Timing_charge_total = ctx.aux.timingTopCharge + ctx.aux.timingBottomCharge;
        rec.Preshower0_charge = ctx.aux.preshower0Charge;
        rec.Preshower1_charge = ctx.aux.preshower1Charge;
        rec.Preshower0_charge_eff = ctx.ps0Eff;
        rec.Preshower1_charge_eff = ctx.ps1Eff;
        rec.VetoNu0_raw_charge = static_cast<float>(ctx.raw[0].rawCharge);
        rec.VetoNu1_raw_charge = static_cast<float>(ctx.raw[1].rawCharge);
        // Clamped effectiveRedQ matching Analyis.cxx:776,878
        rec.VetoNu0_reduced_charge = ctx.eval0.effectiveRedQ;
        rec.VetoNu1_reduced_charge = ctx.eval1.effectiveRedQ;
        rec.VetoNu0_status = ctx.aux.vn0Status;
        rec.VetoNu1_status = ctx.aux.vn1Status;
        rec.t0_down = ctx.down.valid ? ctx.down.t0Ns : kNaN;
        rec.sigma_t0_down = ctx.down.valid ? ctx.down.sigmaT0Ns : kNaN;
        rec.VetoNu0_dt = ctx.dt0;
        rec.VetoNu1_dt = ctx.dt1;
        rec.n_down_used = ctx.down.valid ? ctx.down.nUsed : 0;
        rec.n_down_stations = ctx.down.valid ? ctx.down.nStationsUsed : 0;
        rec.validReducedVetoNu0Charge = ctx.eval0.valid ? 1 : 0;
        rec.validReducedVetoNu1Charge = ctx.eval1.valid ? 1 : 0;
        rec.AuxLookupSuccess = auxOk ? 1 : 0;
        sl.records.push_back(rec);
    }

    void mergeSlots() override {
        if (merged_) return;
        merged_ = true;
        mergedCutflow_.fill(0ULL);
        std::array<uint64_t, S0_NUM_STEPS> totSub{};
        for (const auto& sl : slots_) {
            totalBlinded_ += sl.nBlinded;
            mergedRunsSeen_.insert(sl.runsSeen.begin(), sl.runsSeen.end());
            for (int i = 0; i < S0_NUM_STEPS; ++i) {
                mergedCutflow_[i] += sl.cutflow[i];
                totSub[i] += sl.blindedSub[i];
            }
            mergedRecords_.insert(mergedRecords_.end(), sl.records.begin(), sl.records.end());
        }
        // Strictly post-blinding-guard cutflow (zero blinding side-channel in S0 output!)
        for (int i = 0; i < S0_NUM_STEPS; ++i) {
            mergedCutflow_[i] = (mergedCutflow_[i] >= totSub[i]) ? (mergedCutflow_[i] - totSub[i]) : 0ULL;
        }
        std::sort(mergedRecords_.begin(), mergedRecords_.end(),
                  [](const S0EventRecord& a, const S0EventRecord& b) {
                      return (a.run != b.run) ? (a.run < b.run) : (a.eventID < b.eventID);
                  });
    }

    void writeOutputs(const EngineConfig& cfg) override {
        mergeSlots();
        const std::string outPath = resolveOutPath(
            cfg.outS0, cfg.outputDir, "s0_zonea_" + cfg.sample + ".root");
        ensureParentDir(outPath);

        auto tf = ScannerIo::openOutputRootZstd3(outPath);

        // Exact Analyis.cxx:2315-2324 meta schema (strictly post-blinding, ZERO n_blinded_sr_zoneb side-channel!)
        {
            TTree meta("meta", "S0 SR-ZoneA output metadata");
            std::vector<int> run_number(mergedRunsSeen_.begin(), mergedRunsSeen_.end());
            std::vector<float> lumi(run_number.size(), 0.0f);
            std::string blinding_guard_version = std::string(TimingBlinding::kGuardVersion) +
                (cfg.isMC() ? " (MC-unblinded)" : "");
            ULong64_t blinding_leaked_data = 0;
            ULong64_t n_events_input = mergedCutflow_[S0_INPUT];
            ULong64_t n_events_zonea = mergedRecords_.size();
            std::string sample = cfg.sample;
            meta.Branch("run_number", &run_number);
            meta.Branch("lumi", &lumi);
            meta.Branch("blinding_guard_version", &blinding_guard_version);
            meta.Branch("blinding_leaked_data", &blinding_leaked_data);
            meta.Branch("n_events_input", &n_events_input);
            meta.Branch("n_events_zonea", &n_events_zonea);
            meta.Branch("sample", &sample);
            meta.Fill();
            meta.Write();
        }

        // Exact Analyis.cxx:2342 cutflow schema (efficiency as percentage [0, 100]!)
        {
            TTree cf("cutflow", "S0 SR-ZoneA cutflow");
            std::string cut_name;
            ULong64_t all_cnt = 0;
            ULong64_t passed_cnt = 0;
            double eff = 0.0;
            cf.Branch("cut_name", &cut_name);
            cf.Branch("all", &all_cnt);
            cf.Branch("passed", &passed_cnt);
            cf.Branch("efficiency", &eff);
            for (int i = 0; i < S0_NUM_STEPS; ++i) {
                cut_name = kS0CutNames[i];
                all_cnt = (i == 0) ? mergedCutflow_[0] : mergedCutflow_[i - 1];
                passed_cnt = mergedCutflow_[i];
                eff = (all_cnt > 0) ? (100.0 * static_cast<double>(passed_cnt) / static_cast<double>(all_cnt)) : 0.0;
                cf.Fill();
            }
            cf.Write();
        }

        {
            TTree nt("nt", "S0 SR-ZoneA selected events");
            S0EventRecord rec{};
            nt.Branch("run", &rec.run);
            nt.Branch("eventID", &rec.eventID);
            nt.Branch("eventTime", &rec.eventTime);
            nt.Branch("BCID", &rec.BCID);
            nt.Branch("fillNumber", &rec.fillNumber);
            nt.Branch("crossingAngle", &rec.crossingAngle);
            nt.Branch("distanceToCollidingBCID", &rec.distanceToCollidingBCID);
            nt.Branch("inputBits", &rec.inputBits);
            nt.Branch("longTracks", &rec.longTracks);
            nt.Branch("LeadTrack_pz0", &rec.LeadTrack_pz0);
            nt.Branch("LeadTrack_p0", &rec.LeadTrack_p0);
            nt.Branch("LeadTrack_charge", &rec.LeadTrack_charge);
            nt.Branch("LeadTrack_qop", &rec.LeadTrack_qop);
            nt.Branch("LeadTrack_nLayers", &rec.LeadTrack_nLayers);
            nt.Branch("LeadTrack_nDoF", &rec.LeadTrack_nDoF);
            nt.Branch("LeadTrack_Chi2_NDF", &rec.LeadTrack_Chi2_NDF);
            nt.Branch("LeadTrack_r_atMaxRadius", &rec.LeadTrack_r_atMaxRadius);
            nt.Branch("LeadTrack_rIFT", &rec.LeadTrack_rIFT);
            nt.Branch("LeadTrack_rVetoNu", &rec.LeadTrack_rVetoNu);
            nt.Branch("LeadTrack_Theta", &rec.LeadTrack_Theta);
            nt.Branch("Lead_Track_Y_atTrig", &rec.Lead_Track_Y_atTrig);
            nt.Branch("Veto20_charge", &rec.Veto20_charge);
            nt.Branch("Veto21_charge", &rec.Veto21_charge);
            nt.Branch("Timing_charge_bottom", &rec.Timing_charge_bottom);
            nt.Branch("Timing_charge_top", &rec.Timing_charge_top);
            nt.Branch("Timing_charge_total", &rec.Timing_charge_total);
            nt.Branch("Preshower0_charge", &rec.Preshower0_charge);
            nt.Branch("Preshower1_charge", &rec.Preshower1_charge);
            nt.Branch("Preshower0_charge_eff", &rec.Preshower0_charge_eff);
            nt.Branch("Preshower1_charge_eff", &rec.Preshower1_charge_eff);
            nt.Branch("VetoNu0_raw_charge", &rec.VetoNu0_raw_charge);
            nt.Branch("VetoNu1_raw_charge", &rec.VetoNu1_raw_charge);
            nt.Branch("VetoNu0_reduced_charge", &rec.VetoNu0_reduced_charge);
            nt.Branch("VetoNu1_reduced_charge", &rec.VetoNu1_reduced_charge);
            nt.Branch("VetoNu0_status", &rec.VetoNu0_status);
            nt.Branch("VetoNu1_status", &rec.VetoNu1_status);
            nt.Branch("t0_down", &rec.t0_down);
            nt.Branch("sigma_t0_down", &rec.sigma_t0_down);
            nt.Branch("VetoNu0_dt", &rec.VetoNu0_dt);
            nt.Branch("VetoNu1_dt", &rec.VetoNu1_dt);
            nt.Branch("n_down_used", &rec.n_down_used);
            nt.Branch("n_down_stations", &rec.n_down_stations);
            nt.Branch("validReducedVetoNu0Charge", &rec.validReducedVetoNu0Charge);
            nt.Branch("validReducedVetoNu1Charge", &rec.validReducedVetoNu1Charge);
            nt.Branch("AuxLookupSuccess", &rec.AuxLookupSuccess);
            for (const auto& r : mergedRecords_) { rec = r; nt.Fill(); }
            nt.Write();
        }

        tf->Close();
        INFO("ConsumerS0 wrote ", outPath, " (zoneA=", mergedRecords_.size(), ")");
    }

    uint64_t totalBlinded() const override { return totalBlinded_; }
    uint64_t totalRecordsWritten() const override { return mergedRecords_.size(); }

private:
    struct SlotData {
        uint64_t nBlinded{0};
        std::set<int> runsSeen;
        std::array<uint64_t, S0_NUM_STEPS> cutflow{};
        std::array<uint64_t, S0_NUM_STEPS> blindedSub{};
        std::vector<S0EventRecord> records;
    };

    EngineConfig cfg_;
    std::shared_ptr<const TimingCalibrator> calib_;
    std::vector<SlotData> slots_;
    bool merged_{false};
    uint64_t totalBlinded_{0};
    std::set<int> mergedRunsSeen_;
    std::array<uint64_t, S0_NUM_STEPS> mergedCutflow_{};
    std::vector<S0EventRecord> mergedRecords_;
};

} // namespace

std::unique_ptr<IEventConsumer> createConsumerVault(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalibrator>& calib,
    const std::shared_ptr<const HitsTruthTable>& hitsTruth) {
    return std::make_unique<ConsumerVault>(cfg, nSlots, calib, hitsTruth);
}

std::unique_ptr<IEventConsumer> createConsumerS0(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalibrator>& calib) {
    return std::make_unique<ConsumerS0>(cfg, nSlots, calib);
}

} // namespace UnifiedTiming
