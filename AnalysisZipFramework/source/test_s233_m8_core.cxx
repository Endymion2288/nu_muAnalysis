// =============================================================================
// Stage 233 Module 2A Standalone Unit Test: test_s233_m8_core.cxx
//   - Guarded by #ifdef S233_BUILD_STANDALONE so root CMakeLists.txt GLOB_RECURSE
//     over source/*.cxx never encounters a duplicate main().
//   - Pure C++17 Eigen3 FP64, ZERO ROOT dependency!
//   - Exhaustively verifies:
//       1. NoRedQBlindingGuard-v3.2 (7-view union, Gate A2 Schema 23301, Gate A3
//          cl_time_bin hard ban & exact 14-feature allowlist)
//       2. M8a 3-Component Moliere + Radiative GSF exact marginal log-evidence
//          (< 1e-12 vs explicit multivariate normal), moment-matching, SPD cov,
//          6-sigma Moliere tail rescue, & exact P_GSF(q=+1) (< 1e-14)
//       3. M8b Single-MIP width-decoupled gate rejecting fat w=10 EM blobs while
//          accepting straddling w=4 merged clusters
//       4. M8b 2-centroid sub-cluster splitting for straddling merged clusters
//       5. M8b Marked-Poisson normalized PMFs & ln_BF_ift non-saturation at nc0=400
//       6. M8b 6-sweep 2-slot SPA-BP convergence, exact single-track DAF limit,
//          exclusive 1-slot narrow competition, 2-slot wide sharing, & 3-track crowding
//       7. M8c 3-layer straight-tracklet finder + 3x3 Schur common tungsten-vertex
//          Gx2 recovery (< 0.2 mm) + crossing DIS hadron subtraction + L4-L5 albedo
//       8. Exact 14-feature Context-Only Tier-1 extractor & 0-ULP cl_time_bin invariance
//       9. Exact 0-ULP bit-for-bit degeneracy of M9-Hybrid(gamma=0.0) vs Pure-Math M8
//          + monotonic gamma-homotopy & +/-deltaMax clipping
//      10. Level-B 6-DOF wafer-frame perturbation & GSF_Moliere_Shape presets
// =============================================================================

#ifdef S233_BUILD_STANDALONE

#include "S233BlindingAndIdGuard.h"
#include "S233M8GsfSpaCore.h"

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace S233M8;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        throw std::runtime_error("Unit test failed: " + msg);
    }
    std::cout << "[PASS] " << msg << "\n";
}

bool bitsEqualDouble(double a, double b) noexcept {
    uint64_t ba = 0ULL, bb = 0ULL;
    std::memcpy(&ba, &a, sizeof(double));
    std::memcpy(&bb, &b, sizeof(double));
    return ba == bb;
}

bool bitsEqualFloat(float a, float b) noexcept {
    uint32_t ba = 0u, bb = 0u;
    std::memcpy(&ba, &a, sizeof(float));
    std::memcpy(&bb, &b, sizeof(float));
    return ba == bb;
}

// Realistic 6-plane FASER IFT wafer geometry (+/-20 mrad stereo, z = -1886.7 .. -1820.5 mm)
std::vector<WaferFrame> makeSyntheticIftWafers() {
    static constexpr double kPlaneZ[6] = {
        -1886.7, -1883.5, -1855.2, -1852.0, -1823.7, -1820.5
    };
    std::vector<WaferFrame> wafers;
    wafers.reserve(6);
    for (int k = 0; k < 6; ++k) {
        WaferFrame wf;
        wf.waferHash = static_cast<uint16_t>(200 + k);
        wf.layer = static_cast<uint8_t>(k / 2);
        wf.side = static_cast<uint8_t>(k % 2);
        wf.plane6 = static_cast<uint8_t>(k);
        wf.phiMod = 0u;
        wf.etaMod = 0;
        wf.center = Vec3d(0.0, 0.0, kPlaneZ[k]);
        const double alpha = (wf.side == 0) ? 0.020 : -0.020;
        wf.uHat = Vec3d(-std::sin(alpha), std::cos(alpha), 0.0);
        wf.vHat = Vec3d(std::cos(alpha), std::sin(alpha), 0.0);
        wf.nHat = Vec3d(0.0, 0.0, 1.0);
        wf.halfWidthU = 95.0;
        wf.halfLengthV = 95.0;
        wf.pitchMm = kStripPitchMm;
        wafers.push_back(wf);
    }
    return wafers;
}

Track3StInput makeSynthetic3StTrack(double xS1, double yS1, double txS1, double tyS1,
                                    double kappaS1, double sigmaX = 0.08,
                                    double sigmaY = 0.02, double sigmaTx = 0.35e-3,
                                    double sigmaTy = 0.05e-3, double sigmaKap = 3.5e-4,
                                    double rhoTyKap = 0.85, uint8_t rank = 0u) {
    Track3StInput trk;
    trk.valid = true;
    trk.rank = rank;
    trk.charge = (kappaS1 >= 0.0) ? int8_t{1} : int8_t{-1};
    trk.zPbRefMm = kZPbPlusMm;
    trk.s1State5 << xS1, yS1, txS1, tyS1, kappaS1;

    const double dz = kZPbPlusMm - kZS1AnchorMm;
    const double dtyDkap = 0.2556;
    const double dyDkap = -210.8;

    Mat5d J = Mat5d::Identity();
    J(0, 2) = dz;
    J(1, 3) = dz;
    J(1, 4) = dyDkap;
    J(3, 4) = dtyDkap;
    trk.pbJac5 = J;
    trk.pbState5 = J * trk.s1State5;

    Mat5d C = Mat5d::Zero();
    C(0, 0) = sigmaX * sigmaX;
    C(1, 1) = sigmaY * sigmaY;
    C(2, 2) = sigmaTx * sigmaTx;
    C(3, 3) = sigmaTy * sigmaTy;
    C(4, 4) = sigmaKap * sigmaKap;
    C(1, 3) = C(3, 1) = 0.2 * sigmaY * sigmaTy;
    C(3, 4) = C(4, 3) = rhoTyKap * sigmaTy * sigmaKap;
    trk.s1Cov5 = C;
    trk.pbQpre5 = Mat5d::Zero();
    trk.hitSetS123 = 0x0003FFFFu;
    return trk;
}

// -----------------------------------------------------------------------------
// Test 1: NoRedQBlindingGuard-v3.2 (7-View Union, Gate A2, Gate A3 ML Ban)
// -----------------------------------------------------------------------------
void testNoRedQBlindingGuardV32() {
    using namespace S233Blinding;

    auto makeSafeOuterView = []() {
        S231Blinding::TrackView v{};
        v.valid = true;
        v.longTracks = 1;
        v.pz0GeV = 50.0;       // < 70 GeV (outside E_max)
        v.rMaxS123Mm = 115.0;  // > 105 mm (outside E_max)
        v.rMaxAllMm = 115.0;
        v.rIftMm = 140.0;
        v.rVnMm = 160.0;
        v.thetaMrad = 60.0;
        return v;
    };
    auto makeInEmaxSrView = []() {
        S231Blinding::TrackView v{};
        v.valid = true;
        v.longTracks = 1;
        v.pz0GeV = 350.0;
        v.rMaxS123Mm = 45.0;
        v.rMaxAllMm = 48.0;
        v.rIftMm = 48.0;
        v.rVnMm = 50.0;
        v.thetaMrad = 5.0;
        return v;
    };

    // Base 2025 colliding non-W1/W2 event where views 0..4 are safely outside E_max
    EventInput7View ev{};
    ev.isMC = false;
    ev.isCosmic = false;
    ev.run = 19650u;
    ev.distColl = 0;
    ev.vn0RawCharge = 0.0f;
    ev.vn1RawCharge = 0.0f;
    ev.vn0Status = 0;
    ev.vn1Status = 0;
    for (size_t i = 0; i < kNumTrackViews; ++i) ev.views[i] = makeSafeOuterView();

    const auto dSafe = evaluate7View(ev);
    require(!dSafe.blinded && !dSafe.inUnionEmax,
            "v3.2: all 7 views outside E_max on 2025 colliding CR -> allowed");

    // View 5 (M8_GsfSpa) ALONE enters E_max -> MUST be blinded!
    EventInput7View evM8 = ev;
    evM8.views[static_cast<size_t>(TrackViewIndex::M8GsfSpa)] = makeInEmaxSrView();
    const auto dM8 = evaluate7View(evM8);
    require(dM8.blinded && dM8.inUnionEmax,
            "v3.2: view [5]=M8_GsfSpa alone inside E_max on 2025 non-W1/W2 -> BLINDED");

    // View 6 (M9_Hybrid) ALONE enters E_max -> MUST be blinded!
    EventInput7View evM9 = ev;
    evM9.views[static_cast<size_t>(TrackViewIndex::M9Hybrid)] = makeInEmaxSrView();
    const auto dM9 = evaluate7View(evM9);
    require(dM9.blinded && dM9.inUnionEmax,
            "v3.2: view [6]=M9_Hybrid alone inside E_max on 2025 non-W1/W2 -> BLINDED");

    // Fail-closed on run==0, dist_coll==-3564, adjacent BCID, and CleanAlign flag on run > 17230
    EventInput7View evRun0 = ev;
    evRun0.run = 0u;
    require(evaluate7View(evRun0).blinded, "v3.2: real Data run == 0 fails closed");

    EventInput7View evBadBcid = ev;
    evBadBcid.distColl = -3564;
    require(evaluate7View(evBadBcid).blinded && evaluate7View(evBadBcid).badBcid3564,
            "v3.2: dist_coll == -3564 fails closed");

    EventInput7View evAdj = ev;
    evAdj.distColl = 1;
    require(evaluate7View(evAdj).blinded, "v3.2: adjacent BCID dist_coll == 1 fails closed");

    // Dead VetoNu HV run 20667: W1 prompt cannot unblind an E_max event!
    EventInput7View evDeadHv = ev;
    evDeadHv.run = 20667u;
    evDeadHv.vn0RawCharge = 120.0f;
    evDeadHv.vn1RawCharge = 120.0f;
    for (size_t i = 0; i < kNumTrackViews; ++i) {
        evDeadHv.views[i] = makeInEmaxSrView();
        evDeadHv.views[i].rawDelay0Ns = -0.5;
        evDeadHv.views[i].rawDelay1Ns = -0.5;
    }
    require(evaluate7View(evDeadHv).blinded,
            "v3.2: dead VetoNu HV run 20667 blocks W1 unblinding in E_max");

    // W1 single-view mismatch on view 5 (M8) and view 6 (M9) -> MUST remain blinded!
    for (TrackViewIndex vi : {TrackViewIndex::M8GsfSpa, TrackViewIndex::M9Hybrid}) {
        EventInput7View evW1Mis = evDeadHv;
        evW1Mis.run = 19650u;
        evW1Mis.views[static_cast<size_t>(vi)].rawDelay0Ns = +5.0; // outside [-2.5, +0.5] ns
        require(evaluate7View(evW1Mis).blinded,
                "v3.2: W1 single-view timing mismatch on view " +
                    std::to_string(static_cast<size_t>(vi)) + " fails closed");
    }

    // NaN kinematics in view 5 or view 6 -> MUST fail closed!
    for (TrackViewIndex vi : {TrackViewIndex::M8GsfSpa, TrackViewIndex::M9Hybrid}) {
        EventInput7View evNan = ev;
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        auto& vw = evNan.views[static_cast<size_t>(vi)];
        vw.pz0GeV = qnan;
        vw.rMaxS123Mm = qnan;
        vw.rMaxAllMm = qnan;
        vw.rIftMm = qnan;
        vw.rVnMm = qnan;
        vw.thetaMrad = qnan;
        const auto dNan = evaluate7View(evNan);
        require(dNan.blinded && dNan.inUnionEmax,
                "v3.2: NaN kinematics on view " + std::to_string(static_cast<size_t>(vi)) +
                    " fails closed into E_max");
    }

    // Zero active views -> MUST fail closed!
    EventInput7View evZeroViews = ev;
    for (size_t i = 0; i < kNumTrackViews; ++i) {
        evZeroViews.views[i].valid = false;
        evZeroViews.views[i].longTracks = 0;
    }
    const auto dZero = evaluate7View(evZeroViews);
    require(dZero.blinded && dZero.inUnionEmax,
            "v3.2: 0 active views fails closed into E_max");

    S231Blinding::BlindingAuditCounters ctr{};
    const bool badCleanFlag = verifyStoredRowSafe7View(
        false, 19650u, S231Blinding::kFlagIsColl | kFlagIsCleanAlignRaw, nullptr, ctr);
    require(!badCleanFlag && ctr.blindingLeakedData2526 == 1ULL,
            "v3.2: CleanAlignment flag on run > 17230 rejected as blinding violation");

    const bool badLeakFlag = verifyStoredRowSafe7View(
        false, 19650u, S231Blinding::kFlagIsColl | kFlagBlindingLeak, nullptr, ctr);
    require(!badLeakFlag && ctr.blindingLeakedData2526 == 2ULL,
            "v3.2: kFlagBlindingLeak on run > 17230 rejected as blinding violation");

    const bool badCleanMc = verifyStoredRowSafe7View(
        true, 8294u, kFlagIsCleanAlignRaw, nullptr, ctr);
    const bool badCleanEraA = verifyStoredRowSafe7View(
        false, 15000u, kFlagIsCleanAlignRaw, nullptr, ctr);
    require(!badCleanMc && !badCleanEraA && ctr.blindingLeakedData2526 == 2ULL,
            "v3.2: CleanAlignment flag rejected on MC and non-commissioning Era-A run 15000");

    // Gate A2 Schema 23301 NoRedQ check
    assertSchema23301NoRedQ({"uid64", "flags_s233", "cl_width", "half_width_u_mm", "cl_truth_origin"});
    bool threwA2 = false;
    try {
        assertSchema23301NoRedQ({"uid64", std::string("vetonu_") + "wid" + "th"});
    } catch (const std::runtime_error&) {
        threwA2 = true;
    }
    require(threwA2, "Gate A2: non-silicon PMT pulse-duration branch rejected");

    bool threwRed = false;
    try {
        assertSchema23301NoRedQ({"uid64", std::string("vetonu_red") + "uced_charge"});
    } catch (const std::runtime_error&) {
        threwRed = true;
    }
    require(threwRed, "Gate A2: legacy scintillator charge branch rejected");

    // Gate A3 ML feature hygiene & cl_time_bin hard ban
    std::vector<std::string> ctx14Names;
    for (const char* s : kMlCtx14FeatureNames) ctx14Names.emplace_back(s);
    assertExactMlCtx14Allowlist(ctx14Names);

    for (const std::string& banned : {std::string("cl_time_bin"), std::string("abs_du_mm"),
                                      std::string("nc0"), std::string("pull0_diag"),
                                      std::string("calo_e_em_gev")}) {
        bool threw = false;
        try {
            assertNoBannedMlFeatures({banned}, false);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "Gate A3: banned ML feature rejected -> " + banned);
    }
    require(isCommissioningCleanAlignRun(8294u) && isCommissioningCleanAlignRun(11705u) &&
            isCommissioningCleanAlignRun(16661u) && !isCommissioningCleanAlignRun(19650u),
            "CleanAlignment run allowlist strictly matches {8294, 11705, 16661}");
}

// -----------------------------------------------------------------------------
// Test 2: M8a 3-Comp Moliere + Radiative GSF Exact Evidence, Moments, & P_GSF(q)
// -----------------------------------------------------------------------------
void testGsf3CompExactEvidenceAndMoments() {
    auto wafers = makeSyntheticIftWafers();
    const Track3StInput trk = makeSynthetic3StTrack(
        0.0, 0.0, 0.002, -0.001, -1.0 / 60.0,
        0.08, 0.02, 0.30e-3, 0.08e-3, 6.0e-4, 0.80);

    M8EngineConfig cfg;
    cfg.computeAblations = false;
    cfg.trklt.enableTrackletSubtractor = false;
    const LinearizedPbTransport lt = S232Daf::buildPbTransport(trk, cfg.baseCfg);
    Vec7d th0 = Vec7d::Zero();
    th0.head<5>() = trk.s1State5;
    Mat5d s1Inv;
    require(S232Daf::invertSpd5(trk.s1Cov5, s1Inv), "3ST 5x5 covariance inverted");

    // 2a. Direct analytical verification of Cholesky marginal log-evidence vs explicit
    //     6x6 multivariate Gaussian log-density ln N(y; 0, R_c + H C_{0,c} H^T) (< 1e-12)!
    const double sigKinkY = std::sqrt(lt.qThetaPb(1, 1));
    Vec7d thKink = th0;
    thKink[6] = 2.0 * sigKinkY;

    std::array<std::vector<GsfPlaneCand>, kNumIftPlanes> cands;
    std::array<double, kNumIftPlanes> pNull{0, 0, 0, 0, 0, 0};
    std::array<double, kNumIftPlanes> epsEff{0.985, 0.985, 0.985, 0.985, 0.985, 0.985};

    Eigen::Matrix<double, 6, 7> H6 = Eigen::Matrix<double, 6, 7>::Zero();
    Eigen::Matrix<double, 6, 1> y6 = Eigen::Matrix<double, 6, 1>::Zero();

    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi0 = S232Daf::intersectWafer(lt, th0, wafers[static_cast<size_t>(k)]);
        const WaferIntersection wiK = S232Daf::intersectWafer(lt, thKink, wafers[static_cast<size_t>(k)]);
        GsfPlaneCand pc;
        pc.cIdx = k;
        pc.waferIdx = k;
        pc.width = 1u;
        pc.uLoc = wiK.uPred;
        pc.uLin = wi0.uPred;
        pc.yObs = wiK.uPred - wi0.uPred;
        pc.varNoSlab = detail::computeNoSlabVar(wi0, lt, cfg.baseCfg.sigmaW1Mm, cfg.baseCfg);
        pc.varInt = cfg.baseCfg.sigmaW1Mm * cfg.baseCfg.sigmaW1Mm;
        pc.weight = 1.0;
        pc.rhoEff = 0.005;
        pc.hU = wi0.hU;
        pc.aPerp = Vec2d(wi0.aU[0], wi0.aU[1]);
        pc.wi = wi0;
        cands[static_cast<size_t>(k)].push_back(pc);
        H6.row(k) = wi0.hU;
        y6[k] = pc.yObs;
    }

    const GsfSolveOutput gExact = solveGsfComponents(
        trk, lt, th0, s1Inv, Vec7d::Zero(), cands, pNull, epsEff, wafers, cfg, true);
    require(gExact.valid && gExact.nComp == 3, "3-comp GSF solve succeeded");

    double maxEvidErr = 0.0;
    for (int c = 0; c < 3; ++c) {
        const auto& cf = gExact.comp[static_cast<size_t>(c)];
        Mat7d C0c = Mat7d::Zero();
        C0c.topLeftCorner<5, 5>() = trk.s1Cov5;
        C0c.bottomRightCorner<2, 2>() = cf.qThetaC;
        Eigen::Matrix<double, 6, 6> Rc = Eigen::Matrix<double, 6, 6>::Zero();
        for (int k = 0; k < 6; ++k) {
            Rc(k, k) = cands[static_cast<size_t>(k)][0].varForComponent(cf.qThetaC);
        }
        Eigen::Matrix<double, 6, 6> Sc = Rc + H6 * C0c * H6.transpose();
        Eigen::LLT<Eigen::Matrix<double, 6, 6>> lltS(0.5 * (Sc + Sc.transpose()));
        require(lltS.info() == Eigen::Success,
                "M8a direct 6x6 marginal covariance SPD for component " + std::to_string(c));
        double lnDetS = 0.0;
        for (int k = 0; k < 6; ++k) lnDetS += 2.0 * std::log(lltS.matrixL()(k, k));
        const double quadS = (y6.transpose() * lltS.solve(y6))(0, 0);
        const double lnLDirect = -0.5 * (quadS + lnDetS);
        require(std::isfinite(cf.lnEvidence) && std::isfinite(lnLDirect),
                "M8a GSF log-evidence finite for component " + std::to_string(c));
        maxEvidErr = std::max(maxEvidErr, std::abs(cf.lnEvidence - lnLDirect));
    }
    require(std::isfinite(maxEvidErr) && maxEvidErr < 1.0e-12,
            "M8a GSF Cholesky marginal log-evidence matches direct 6x6 Gaussian (< 1e-12)");

    // Verify exact SPD covariance and exact P_GSF(q=+1) identity (< 1e-14)
    Eigen::LLT<Mat7d> lltGsf(gExact.covGsfPdaf);
    require(gExact.covGsfPdaf.allFinite() && lltGsf.info() == Eigen::Success,
            "M8a GSF total-variance covariance is finite and strictly SPD");

    double pCondManual = 0.0;
    for (int c = 0; c < 3; ++c) {
        const auto& cf = gExact.comp[static_cast<size_t>(c)];
        pCondManual += cf.postAlpha * S232Daf::normalCdf(cf.theta[4] / std::sqrt(cf.covPdaf(4, 4)));
    }
    const double p3Manual = S232Daf::normalCdf(trk.s1State5[4] / std::sqrt(trk.s1Cov5(4, 4)));
    const double pGsfManual = gExact.pIftGsf * pCondManual + (1.0 - gExact.pIftGsf) * p3Manual;
    require(std::isfinite(gExact.pGsfQpos) && std::abs(gExact.pGsfQpos - pGsfManual) < 1.0e-14,
            "M8a exact non-Gaussian P_GSF(q=+1) formula holds to < 1e-14");

    // Verify high-momentum radiative energy-loss shift activates for p > 300 GeV (p = 500 GeV)
    {
        const Track3StInput trkHiP = makeSynthetic3StTrack(
            0.0, 0.0, 0.002, -0.001, -1.0 / 500.0,
            0.04, 0.01, 0.15e-3, 0.02e-3, 1.0e-4, 0.80);
        const LinearizedPbTransport ltHiP = S232Daf::buildPbTransport(trkHiP, cfg.baseCfg);
        Vec7d thHi0 = Vec7d::Zero();
        thHi0.head<5>() = trkHiP.s1State5;
        Mat5d s1InvHi;
        require(S232Daf::invertSpd5(trkHiP.s1Cov5, s1InvHi), "High-p 3ST 5x5 covariance inverted");
        std::array<std::vector<GsfPlaneCand>, kNumIftPlanes> candsHi;
        for (int k = 0; k < 6; ++k) {
            const WaferIntersection wi0 = S232Daf::intersectWafer(ltHiP, thHi0, wafers[static_cast<size_t>(k)]);
            GsfPlaneCand pc;
            pc.cIdx = k; pc.waferIdx = k; pc.width = 1u;
            pc.uLoc = wi0.uPred; pc.uLin = wi0.uPred; pc.yObs = 0.0;
            pc.varNoSlab = detail::computeNoSlabVar(wi0, ltHiP, cfg.baseCfg.sigmaW1Mm, cfg.baseCfg);
            pc.varInt = cfg.baseCfg.sigmaW1Mm * cfg.baseCfg.sigmaW1Mm;
            pc.weight = 1.0; pc.rhoEff = 0.005;
            pc.hU = wi0.hU; pc.aPerp = Vec2d(wi0.aU[0], wi0.aU[1]); pc.wi = wi0;
            candsHi[static_cast<size_t>(k)].push_back(pc);
        }
        const GsfSolveOutput gRad = solveGsfComponents(
            trkHiP, ltHiP, thHi0, s1InvHi, Vec7d::Zero(), candsHi, pNull, epsEff, wafers, cfg, false);
        require(gRad.valid && gRad.comp[2].deltaEGeV > 0.0 && gRad.deltaEGsfGeV > 0.0,
                "M8a high-p (500 GeV > 300 GeV) radiative energy-loss shift activates in tail component");
    }

    // 2b. Zero-kink Occam check, 4.2-sigma GSF vs Gaussian bias & exact chi2_kink_gsf formula,
    //     tight-3ST 5.8-sigma rescue, and 12-sigma tail dominance check!
    auto runKinkEventFor = [&](const Track3StInput& tIn, const LinearizedPbTransport& ltIn,
                               double nSigKink, const M8EngineConfig& cRun) {
        Vec7d thT = Vec7d::Zero();
        thT.head<5>() = tIn.s1State5;
        thT[6] = nSigKink * std::sqrt(ltIn.qThetaPb(1, 1));
        std::vector<IftCluster233> cls;
        for (int k = 0; k < 6; ++k) {
            const WaferIntersection wi = S232Daf::intersectWafer(ltIn, thT, wafers[static_cast<size_t>(k)]);
            IftCluster233 cl;
            cl.compactId = static_cast<uint64_t>(2000 + k);
            cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
            cl.plane6 = static_cast<uint8_t>(k);
            cl.width = 1u;
            cl.uLoc = wi.uPred;
            cls.push_back(cl);
        }
        return solveEventM8({tIn}, wafers, cls, cRun).tracks[0];
    };

    const auto rZero = runKinkEventFor(trk, lt, 0.0, cfg);
    require(rZero.valid && rZero.gsfCoreProb > cfg.gsf.alpha[0] && rZero.chi2KinkGsf < 1.0e-6,
            "M8a zero-kink event: Occam factor boosts tight core weight > prior 0.895");

    M8EngineConfig cfgGauss = cfg;
    cfgGauss.gsf.enableGsf = false;
    cfgGauss.baseCfg.pbNu = 1.0e9;

    // 4.2-sigma scatter: verify exact closed-form chi2KinkGsf (< 1e-12), core depletion, & lower curvature bias
    const auto rMidKink = runKinkEventFor(trk, lt, 4.2, cfg);
    const auto rMidGauss = runKinkEventFor(trk, lt, 4.2, cfgGauss);
    double expectedChi2KinkGsf = 0.0;
    {
        const double d0Sq = std::max(rMidKink.base.chi2KinkPb, 0.0);
        std::array<double, 3> numT{}, denT{};
        for (int c = 0; c < 3; ++c) {
            const double s2 = cfg.gsf.scale[static_cast<size_t>(c)] * cfg.gsf.scale[static_cast<size_t>(c)];
            const double lnW = std::log(cfg.gsf.alpha[static_cast<size_t>(c)]) - std::log(s2);
            denT[static_cast<size_t>(c)] = lnW;
            numT[static_cast<size_t>(c)] = lnW - 0.5 * (d0Sq / s2);
        }
        expectedChi2KinkGsf = std::max(0.0, -2.0 * (logSumExpN(numT.data(), 3) - logSumExpN(denT.data(), 3)));
    }
    require(rMidKink.valid && rMidGauss.valid &&
            rMidKink.base.nEff > 5.5 && rMidGauss.base.nEff > 5.5 &&
            std::isfinite(rMidKink.chi2KinkGsf) &&
            std::abs(rMidKink.chi2KinkGsf - expectedChi2KinkGsf) < 1.0e-12 &&
            rMidKink.gsfCoreProb < cfg.gsf.alpha[0] &&
            rMidKink.chi2KinkGsf < rMidKink.base.chi2KinkPb &&
            std::abs(rMidKink.gsfKappa - trk.s1State5[4]) <
                std::abs(rMidGauss.gsfKappa - trk.s1State5[4]),
            "M8a 4.2-sigma Moliere Pb scatter: exact chi2_kink_gsf (<1e-12), core depleted & smaller curvature bias");

    // Tight-3ST 5.8-sigma scatter: single-Gaussian drops track (d^2 > 25), while 3-comp GSF rescues 6/6 hits!
    const Track3StInput trkTight = makeSynthetic3StTrack(
        0.0, 0.0, 0.002, -0.001, -1.0 / 60.0,
        0.04, 0.01, 0.15e-3, 0.01e-3, 5.0e-5, 0.80);
    const LinearizedPbTransport ltTight = S232Daf::buildPbTransport(trkTight, cfg.baseCfg);
    const auto rBigKink = runKinkEventFor(trkTight, ltTight, 5.8, cfg);
    const auto rBigGauss = runKinkEventFor(trkTight, ltTight, 5.8, cfgGauss);
    require(rBigKink.valid && rBigKink.base.nEff > 5.5 &&
            (1.0 - rBigKink.gsfCoreProb) > 0.95 &&
            rBigKink.chi2KinkGsf < 0.65 * rBigKink.base.chi2KinkPb &&
            rBigGauss.base.nEff < 1.0,
            "M8a 5.8-sigma tight-3ST Moliere Pb scatter RESCUED (nEff > 5.5, non-core > 0.95) where Gaussian drops track");

    // 12-sigma extreme Moliere/bremsstrahlung kink via solveGsfComponents -> outer tail c=2 dominates (> 0.50)!
    {
        Vec7d thTight0 = Vec7d::Zero();
        thTight0.head<5>() = trkTight.s1State5;
        Vec7d thTight12 = thTight0;
        thTight12[6] = 12.0 * std::sqrt(ltTight.qThetaPb(1, 1));
        Mat5d s1InvTight;
        require(S232Daf::invertSpd5(trkTight.s1Cov5, s1InvTight), "Tight-3ST 5x5 covariance inverted");
        std::array<std::vector<GsfPlaneCand>, kNumIftPlanes> cands12;
        for (int k = 0; k < 6; ++k) {
            const WaferIntersection wi0 = S232Daf::intersectWafer(ltTight, thTight0, wafers[static_cast<size_t>(k)]);
            const WaferIntersection wiK = S232Daf::intersectWafer(ltTight, thTight12, wafers[static_cast<size_t>(k)]);
            GsfPlaneCand pc;
            pc.cIdx = k; pc.waferIdx = k; pc.width = 1u;
            pc.uLoc = wiK.uPred; pc.uLin = wi0.uPred; pc.yObs = wiK.uPred - wi0.uPred;
            pc.varNoSlab = detail::computeNoSlabVar(wi0, ltTight, cfg.baseCfg.sigmaW1Mm, cfg.baseCfg);
            pc.varInt = cfg.baseCfg.sigmaW1Mm * cfg.baseCfg.sigmaW1Mm;
            pc.weight = 1.0; pc.rhoEff = 0.005;
            pc.hU = wi0.hU; pc.aPerp = Vec2d(wi0.aU[0], wi0.aU[1]); pc.wi = wi0;
            cands12[static_cast<size_t>(k)].push_back(pc);
        }
        const GsfSolveOutput gTail = solveGsfComponents(
            trkTight, ltTight, thTight0, s1InvTight, Vec7d::Zero(), cands12, pNull, epsEff, wafers, cfg, false);
        require(gTail.valid && gTail.comp[2].postAlpha > 0.50,
                "M8a 12-sigma extreme Moliere scatter shifts posterior into outer tail (gsfTailProb > 0.50)");
    }
}

// -----------------------------------------------------------------------------
// Test 3: M8b Single-MIP Width-Decoupled Gate Blocks Fat w=10 EM Blob
// -----------------------------------------------------------------------------
void testWidthDecoupledGateBlocksFatEmBlob() {
    M8EngineConfig cfg;
    const double varGate1 = 0.095 * 0.095; // ~95 um single-MIP + transport
    const double varPred = 0.030 * 0.030;  // total single-MIP sigma ~ 0.10 mm
    // Fat w=10 EM blob at 0.85 mm off-track:
    //   M7 gate: sigma_cl(10) = 1.15 * 0.80 / sqrt(12) = 0.2656 mm -> S = 0.0805 -> d^2 = 8.97 <= 25 (PASSES!)
    //   M8b gate: deltaOverlap = min(4.5*0.08, 0.16) = 0.16 mm -> r_gate = 0.69 mm -> d^2 = 47.6 > 25 (BLOCKED!)
    M8EngineConfig cfgM7Gate = cfg;
    cfgM7Gate.marked.enableWidthDecoupledGate = false;

    const bool m7Accepts = passesWidthDecoupledGate(0.85, 0.0, 10u, varGate1, varPred, kStripPitchMm, cfgM7Gate);
    const bool m8bRejects = !passesWidthDecoupledGate(0.85, 0.0, 10u, varGate1, varPred, kStripPitchMm, cfg);
    const bool m8bAcceptsMerged = passesWidthDecoupledGate(0.14, 0.0, 4u, varGate1, varPred, kStripPitchMm, cfg);

    require(m7Accepts && m8bRejects && m8bAcceptsMerged,
            "M8b width-decoupled gate blocks fat w=10 EM blob (0.85 mm) that fools M7, keeps straddling w=4");
}

// -----------------------------------------------------------------------------
// Test 4: M8b 2-Centroid Sub-Cluster Splitting for Straddling w>=3 Merged Clusters
// -----------------------------------------------------------------------------
void testSubCentroidSplittingMergedCluster() {
    M8EngineConfig cfg;
    double uEffA = 0.0, sigA = 0.0, uEffB = 0.0, sigB = 0.0;
    // w=4 merged cluster centered at u=0.0 (span 0.32 mm), two tracks at -0.09 mm and +0.09 mm
    const bool splitA = computeSubCentroidForStraddlingCluster(
        0.0, 4u, kStripPitchMm, -0.09, +0.09, true, cfg, uEffA, sigA);
    const bool splitB = computeSubCentroidForStraddlingCluster(
        0.0, 4u, kStripPitchMm, +0.09, -0.09, true, cfg, uEffB, sigB);
    const double expectedShift = 0.25 * 3.0 * kStripPitchMm; // 0.060 mm
    const double expectedSig = (4.0 * kStripPitchMm) / (2.0 * std::sqrt(12.0));
    require(splitA && splitB &&
            std::abs(uEffA - (-expectedShift)) < 1.0e-12 &&
            std::abs(uEffB - (+expectedShift)) < 1.0e-12 &&
            std::abs(sigA - expectedSig) < 1.0e-12 &&
            std::abs(sigB - expectedSig) < 1.0e-12,
            "M8b 2-centroid splitting places straddling w=4 sub-centroids at +/-0.060 mm with exact sigA & sigB");

    // Unshared wide cluster does NOT split
    double uUnshared = 0.0, sigUnshared = 0.0;
    const bool splitNo = computeSubCentroidForStraddlingCluster(
        0.0, 4u, kStripPitchMm, -0.09, 0.0, false, cfg, uUnshared, sigUnshared);
    require(!splitNo && std::abs(uUnshared) < 1.0e-12 &&
            std::abs(sigUnshared - S232Daf::clusterSigmaMm(4u, cfg.baseCfg)) < 1.0e-12,
            "M8b unshared w=4 cluster keeps original centroid and exact conservative merged sigma");
}

// -----------------------------------------------------------------------------
// Test 5: M8b Marked-Poisson Non-Saturation at nc0 = 400
// -----------------------------------------------------------------------------
void testMarkedPoissonNonSaturationAtNc0_400() {
    // Verify PMF normalization
    MarkedPoissonConfig mc;
    const double sumSw = std::accumulate(mc.pSigW.begin(), mc.pSigW.end(), 0.0);
    const double sumBw = std::accumulate(mc.pBkgW.begin(), mc.pBkgW.end(), 0.0);
    const double sumSz = std::accumulate(mc.pSigZSt.begin(), mc.pSigZSt.end(), 0.0);
    const double sumBz = std::accumulate(mc.pBkgZSt.begin(), mc.pBkgZSt.end(), 0.0);
    require(std::abs(sumSw - 1.0) < 1.0e-12 && std::abs(sumBw - 1.0) < 1.0e-12 &&
            std::abs(sumSz - 1.0) < 1.0e-12 && std::abs(sumBz - 1.0) < 1.0e-12,
            "Marked-Poisson width and stereo PMFs sum exactly to 1.0");

    auto wafers = makeSyntheticIftWafers();
    const Track3StInput trk = makeSynthetic3StTrack(
        -5.0, 8.0, 0.003, -0.004, -1.0 / 300.0,
        0.09, 0.02, 0.35e-3, 0.06e-3, 3.0e-4, 0.85);
    M8EngineConfig cfg;
    cfg.computeAblations = true;
    cfg.trklt.enableTrackletSubtractor = false;
    const LinearizedPbTransport lt = S232Daf::buildPbTransport(trk, cfg.baseCfg);

    Vec7d thTrue = Vec7d::Zero();
    thTrue.head<5>() = trk.s1State5;

    std::mt19937_64 rng(233400ULL);
    std::normal_distribution<double> hitNoise(0.0, 0.012);
    std::uniform_real_distribution<double> clutterU(-10.0, 10.0);

    std::vector<IftCluster233> clusters;
    std::array<uint64_t, 6> trueIds{};
    uint64_t nextId = 90000;

    // Exact nc0 = 400: 6 true w=1 stereo-matched hits + 394 dense shower hits within +/-10 mm!
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = S232Daf::intersectWafer(lt, thTrue, wafers[static_cast<size_t>(k)]);
        IftCluster233 clTrue;
        clTrue.compactId = nextId++;
        trueIds[static_cast<size_t>(k)] = clTrue.compactId;
        clTrue.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        clTrue.plane6 = static_cast<uint8_t>(k);
        clTrue.width = 1u;
        clTrue.uLoc = wi.uPred + hitNoise(rng);
        clTrue.truthBc = 1001;
        clTrue.truthPdg = -13;
        clTrue.truthOrigin = 1u;
        clusters.push_back(clTrue);

        const int nFakePlane = (k < 4) ? 66 : 65; // 4*66 + 2*65 = 394 -> total 400!
        for (int f = 0; f < nFakePlane; ++f) {
            IftCluster233 clF;
            clF.compactId = nextId++;
            clF.waferHash = wafers[static_cast<size_t>(k)].waferHash;
            clF.plane6 = static_cast<uint8_t>(k);
            clF.width = static_cast<uint8_t>(2 + (f % 5)); // Realistic mix of shower widths
            double uF = wi.uPred + clutterU(rng);
            if (std::abs(uF - clTrue.uLoc) < 0.22) uF += (uF >= clTrue.uLoc ? 0.35 : -0.35);
            clF.uLoc = uF;
            clF.truthBc = 5000 + f;
            clF.truthPdg = 11;
            clF.truthOrigin = 3u;
            clusters.push_back(clF);
        }
    }
    require(clusters.size() == 400u, "Constructed exact nc0 = 400 ultra-dense DIS shower event");

    const auto out = solveEventM8({trk}, wafers, clusters, cfg, false, true, 1001);
    const auto& r = out.tracks[0];
    int nTrueM8 = 0;
    for (int k = 0; k < 6; ++k) {
        if (r.base.bestClusterId[static_cast<size_t>(k)] == trueIds[static_cast<size_t>(k)]) {
            ++nTrueM8;
        }
    }
    require(nTrueM8 == 6, "M8b recovers 6/6 true muon hits at nc0 = 400");
    require(r.lnBfGsf > r.m7LnBfIft + 6.0 && r.lnBfGsf > 10.0 && r.pIftGsf > 0.999,
            "M8b Marked-Poisson boosts ln_BF_ift by > +6 nats over M7 at nc0 = 400 (cures saturation!)");
}

// -----------------------------------------------------------------------------
// Test 6: M8b 6-Sweep 2-Slot SPA-BP Convergence & Capacity Laws
// -----------------------------------------------------------------------------
void testSpaBpConvergenceAnd2SlotCapacity() {
    // 6a. Single-track exact reduction to Bayesian DAF (< 1e-13)
    {
        const std::vector<std::vector<double>> beta = {{12.5, 3.2, 0.4}};
        const std::vector<double> beta0 = {0.02};
        const std::vector<uint8_t> w = {1u, 3u, 1u};
        const auto spa = runSpaBpPlane(beta, beta0, w, 6, 0.15);
        const double norm = 0.02 + 12.5 + 3.2 + 0.4;
        require(std::abs(spa.weights[0][0] - 12.5 / norm) < 1.0e-13 &&
                std::abs(spa.weights[0][1] - 3.2 / norm) < 1.0e-13 &&
                std::abs(spa.pNull[0] - 0.02 / norm) < 1.0e-13,
                "SPA-BP single-track limit reduces exactly to Bayesian DAF (< 1e-13)");
    }

    // 6b. 2-track exclusive 1-slot competition on narrow (w=1) vs harmonious 2-slot sharing on wide (w=4)
    {
        const std::vector<std::vector<double>> beta = {
            {50.0, 0.0},
            {50.0, 20.0}
        };
        const std::vector<double> beta0 = {0.02, 0.02};

        const auto spaNarrow = runSpaBpPlane(beta, beta0, {1u, 1u}, 12, 0.15);
        require(spaNarrow.maxDelta < 1.0e-3 &&
                spaNarrow.weights[0][0] > 0.95 &&
                spaNarrow.weights[1][1] > 0.85,
                "SPA-BP 1-slot narrow (w=1) resolves 2-track conflict cleanly (track 0 -> cl0, track 1 -> cl1)");

        const auto spaWide = runSpaBpPlane(beta, beta0, {4u, 1u}, 6, 0.15);
        require(std::abs(spaWide.nu[0][0] - 1.0) < 1.0e-13 &&
                std::abs(spaWide.nu[0][1] - 1.0) < 1.0e-13 &&
                spaWide.weights[0][0] > 0.99 &&
                spaWide.weights[1][0] > 0.70,
                "SPA-BP 2-slot wide (w=4) allows 2 tracks to share with exact nu === 1.0");
    }

    // 6c. 3-track crowding on a 2-slot wide cluster penalizes nu < 1.0
    {
        const std::vector<std::vector<double>> beta = {{30.0}, {30.0}, {30.0}};
        const std::vector<double> beta0 = {0.02, 0.02, 0.02};
        const auto spa3 = runSpaBpPlane(beta, beta0, {4u}, 10, 0.15);
        require(spa3.nu[0][0] < 0.05 && spa3.nu[0][1] < 0.05 && spa3.nu[0][2] < 0.05,
                "SPA-BP 2-slot capacity penalizes 3rd crowding track (nu << 1)");
    }
}

// -----------------------------------------------------------------------------
// Test 7: M8c 3-Layer Straight-Tracklet + 3x3 Schur Common-Vertex Gx2 & Albedo
// -----------------------------------------------------------------------------
void testTrackletFinderAndSchurCommonVertexGx2() {
    auto wafers = makeSyntheticIftWafers();

    // True tungsten vertex at (x_v, y_v, z_v) = (3.5, -2.0, -2420.0 mm)
    const Vec3d vTrue(3.5, -2.0, -2420.0);
    const double txMu = 0.002, tyMu = -0.001;
    const double dzVToPb = kZPbCenterMm - vTrue[2];
    const double xPbMu = vTrue[0] + dzVToPb * txMu;
    const double yPbMu = vTrue[1] + dzVToPb * tyMu;

    // Construct lead 3ST track whose Pb-center ray passes exactly through vTrue
    const double kapMu = -1.0 / 350.0;
    const double dzS1ToPb = kZPbPlusMm - kZS1AnchorMm;
    const double dzPlusToCtr = kZPbCenterMm - kZPbPlusMm;
    const double xPlus = xPbMu - dzPlusToCtr * txMu;
    const double yPlus = yPbMu - dzPlusToCtr * tyMu;
    const double dtyDkap = 0.2556;
    const double dyDkap = -210.8;
    const double tyS1 = tyMu - dtyDkap * kapMu;
    const double yS1 = yPlus - dzS1ToPb * tyS1 - dyDkap * kapMu;
    const double xS1 = xPlus - dzS1ToPb * txMu;

    const Track3StInput trk = makeSynthetic3StTrack(
        xS1, yS1, txMu, tyS1, kapMu,
        0.05, 0.015, 0.20e-3, 0.04e-3, 2.5e-4, 0.85);

    M8EngineConfig cfg;
    cfg.computeAblations = false;
    const LinearizedPbTransport lt = S232Daf::buildPbTransport(trk, cfg.baseCfg);
    Vec7d thMu = Vec7d::Zero();
    thMu.head<5>() = trk.s1State5;

    // Add 2 competing straight DIS hadron tracklets emerging from the SAME tungsten vertex vTrue
    // with oblique slopes (+0.022, +0.018) and (-0.015, -0.020) (|dty| >> 5 mrad!)
    std::vector<IftCluster233> clusters;
    uint64_t nextId = 30000;
    uint64_t trueMuId4 = 0ULL;
    Vec3d rMuPlane4 = Vec3d::Zero();

    // Muon true hits on all 6 planes
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = S232Daf::intersectWafer(lt, thMu, wafers[static_cast<size_t>(k)]);
        IftCluster233 cl;
        cl.compactId = nextId++;
        if (k == 4) {
            trueMuId4 = cl.compactId;
            rMuPlane4 = wi.rStar;
        }
        cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 1u;
        cl.uLoc = wi.uPred;
        cl.truthBc = 101;
        cl.truthPdg = -13;
        cl.truthOrigin = 1u;
        clusters.push_back(cl);
    }

    // Two oblique DIS hadrons from vTrue (common tungsten vertex recovery)
    const std::array<Vec2d, 2> hadSlopes = {Vec2d(0.022, 0.018), Vec2d(-0.015, -0.020)};
    for (size_t h = 0; h < 2; ++h) {
        const Vec3d tH(hadSlopes[h][0], hadSlopes[h][1], 1.0);
        for (int k = 0; k < 6; ++k) {
            const auto& wf = wafers[static_cast<size_t>(k)];
            const double s = (wf.center - vTrue).dot(wf.nHat) / tH.dot(wf.nHat);
            const Vec3d rStar = vTrue + s * tH;
            IftCluster233 cl;
            cl.compactId = nextId++;
            cl.waferHash = wf.waferHash;
            cl.plane6 = static_cast<uint8_t>(k);
            cl.width = 1u;
            cl.uLoc = (rStar - wf.center).dot(wf.uHat);
            cl.truthBc = static_cast<int32_t>(200 + h);
            cl.truthPdg = 211;
            cl.truthOrigin = 2u;
            clusters.push_back(cl);
        }
    }

    // Add an asymmetric L4-L5 downstream Pb-albedo burst (10 unpaired wide hits on plane 4/5 inside +/-25 mm)
    for (int a = 0; a < 10; ++a) {
        const int k = (a < 5) ? 4 : 5;
        const auto& wf = wafers[static_cast<size_t>(k)];
        IftCluster233 cl;
        cl.compactId = nextId++;
        cl.waferHash = wf.waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 4u;
        cl.uLoc = 4.0 + 1.4 * a; // Inside corridor, far from vertex pointing
        cl.truthBc = 900 + a;
        cl.truthPdg = 11;
        cl.truthOrigin = 5u;
        clusters.push_back(cl);
    }

    const auto out = solveEventM8({trk}, wafers, clusters, cfg, true, true, 101);
    require(out.tracks[0].valid && out.tracks[0].base.nEff > 5.5 &&
            out.tracks[0].base.bestClusterId[4] == trueMuId4,
            "M8c preserves valid 6-plane muon track alongside oblique DIS hadrons and Pb-albedo");
    require(out.tracks[0].nCompHadronTrklts >= 2u,
            "M8c reconstructs both oblique DIS hadron tracklets (|dty| >> 5 mrad)");
    require(out.vertex.valid && out.vertex.nHadronTrkltsCompat >= 2u,
            "M8c 3x3 Schur common tungsten-vertex Gx2 converges with both hadron tracklets compatible");
    const double errXY = std::hypot(out.vertex.vtx[0] - vTrue[0], out.vertex.vtx[1] - vTrue[1]);
    const double errZ = std::abs(out.vertex.vtx[2] - vTrue[2]);
    require(std::isfinite(errXY) && std::isfinite(errZ) && errXY < 0.10 && errZ < 10.0,
            "M8c 3x3 Schur common-vertex recovers tungsten vertex within <0.10 mm (xy) and <10 mm (z)");
    require(out.tracks[0].nAlbedoPenalized > 0u,
            "M8c flags non-pointing downstream L4-L5 Pb-albedo stubs");

    // 7b. Add a 3rd crossing oblique DIS hadron passing within 0.09 mm of the muon on Plane 4!
    //     SPA-BP must assign the crossing hadron's Plane-4 hit to the hadron tracklet so the muon keeps trueMuId4.
    std::vector<IftCluster233> clustersCross = clusters;
    {
        const Vec3d rCross4 = rMuPlane4 + 0.09 * wafers[4].uHat;
        const Vec3d tCross(0.025, 0.028, 1.0);
        for (int k = 0; k < 6; ++k) {
            const auto& wf = wafers[static_cast<size_t>(k)];
            const double s = (wf.center - rCross4).dot(wf.nHat) / tCross.dot(wf.nHat);
            const Vec3d rStar = rCross4 + s * tCross;
            IftCluster233 cl;
            cl.compactId = nextId++;
            cl.waferHash = wf.waferHash;
            cl.plane6 = static_cast<uint8_t>(k);
            cl.width = 1u;
            cl.uLoc = (rStar - wf.center).dot(wf.uHat);
            cl.truthBc = 299;
            cl.truthPdg = 211;
            cl.truthOrigin = 2u;
            clustersCross.push_back(cl);
        }
    }
    const auto outCross = solveEventM8({trk}, wafers, clustersCross, cfg, false, true, 101);
    require(outCross.tracks[0].valid && outCross.tracks[0].base.nEff > 5.5 &&
            outCross.tracks[0].nCompHadronTrklts >= 3u &&
            outCross.tracks[0].base.bestClusterId[4] == trueMuId4,
            "M8c+SPA-BP subtracts 3rd crossing DIS hadron (90 um on Plane 4) so muon keeps true Plane-4 hit");
}

// -----------------------------------------------------------------------------
// Test 8: 14-Feature Context-Only Tier-1 Hygiene & 0-ULP cl_time_bin Invariance
// -----------------------------------------------------------------------------
void testMlCtx14HygieneAndTimeBinInvariance() {
    auto wafers = makeSyntheticIftWafers();
    const Track3StInput trk = makeSynthetic3StTrack(2.0, -4.0, 0.001, -0.002, -1.0 / 250.0);
    M8EngineConfig cfg;
    const LinearizedPbTransport lt = S232Daf::buildPbTransport(trk, cfg.baseCfg);
    Vec7d th0 = Vec7d::Zero();
    th0.head<5>() = trk.s1State5;

    std::vector<IftCluster233> clsA;
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = S232Daf::intersectWafer(lt, th0, wafers[static_cast<size_t>(k)]);
        IftCluster233 cl;
        cl.compactId = static_cast<uint64_t>(40000 + k);
        cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 1u;
        cl.uLoc = wi.uPred;
        cl.timeBinAuditOnly = 0u;
        cl.truthBc = 777;
        cl.truthPdg = 13;
        cl.truthOrigin = 1u;
        clsA.push_back(cl);
    }

    // Perturb timeBinAuditOnly dramatically on every cluster
    std::vector<IftCluster233> clsB = clsA;
    for (size_t i = 0; i < clsB.size(); ++i) {
        clsB[i].timeBinAuditOnly = static_cast<uint16_t>(7u - (i % 7u));
    }

    const auto outA = solveEventM8({trk}, wafers, clsA, cfg, true, true, 777);
    const auto outB = solveEventM8({trk}, wafers, clsB, cfg, true, true, 777);

    require(outA.tracks[0].valid && outB.tracks[0].valid &&
            outA.tracks[0].base.nEff > 5.5 &&
            outA.mlCtx.clusters.size() == 6u && outB.mlCtx.clusters.size() == 6u,
            "14-feature ML context extractor emits all 6 corridor muon clusters on valid track");

    bool allFinite = true;
    bool allIdentical = true;
    for (size_t i = 0; i < outA.mlCtx.clusters.size(); ++i) {
        if (outA.mlCtx.clusters[i].label5 != 0 || outB.mlCtx.clusters[i].label5 != 0) {
            allIdentical = false;
        }
        for (size_t f = 0; f < S233Blinding::kNumMlCtx14Features; ++f) {
            const float fa = outA.mlCtx.clusters[i].ctx14[f];
            const float fb = outB.mlCtx.clusters[i].ctx14[f];
            if (!std::isfinite(fa) || !std::isfinite(fb)) allFinite = false;
            if (!bitsEqualFloat(fa, fb)) allIdentical = false;
        }
    }
    require(allFinite && allIdentical &&
            std::isfinite(outA.tracks[0].gsfKappaBma) &&
            std::isfinite(outA.tracks[0].lnBfGsf) &&
            bitsEqualDouble(outA.tracks[0].gsfKappaBma, outB.tracks[0].gsfKappaBma) &&
            bitsEqualDouble(outA.tracks[0].lnBfGsf, outB.tracks[0].lnBfGsf),
            "0-ULP bit-exact cl_time_bin invariance across all 14 Tier-1 Context-Only features and M8 physics");
}

// -----------------------------------------------------------------------------
// Test 9: Exact 0-ULP Degeneracy at gamma == 0.0 & Monotonic M9-Hybrid Homotopy
// -----------------------------------------------------------------------------
void testZeroUlpGammaZeroAndHomotopy() {
    auto wafers = makeSyntheticIftWafers();
    const Track3StInput trk = makeSynthetic3StTrack(
        -3.0, 5.0, 0.002, 0.003, -1.0 / 400.0,
        0.08, 0.02, 0.30e-3, 0.05e-3, 3.0e-4, 0.85);
    M8EngineConfig cfgBase;
    cfgBase.computeAblations = false;
    cfgBase.ml.gamma = 0.0;
    const LinearizedPbTransport lt = S232Daf::buildPbTransport(trk, cfgBase.baseCfg);
    Vec7d thTrue = Vec7d::Zero();
    thTrue.head<5>() = trk.s1State5;

    // Build ambiguous plane-5 pair: true hit at 0.0 vs decoy at +0.06 mm
    std::vector<IftCluster233> clsNoMl;
    uint64_t nextId = 60000;
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = S232Daf::intersectWafer(lt, thTrue, wafers[static_cast<size_t>(k)]);
        IftCluster233 cl;
        cl.compactId = nextId++;
        cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 1u;
        cl.uLoc = wi.uPred;
        clsNoMl.push_back(cl);
        if (k == 5) {
            IftCluster233 decoy = cl;
            decoy.compactId = nextId++;
            decoy.uLoc = wi.uPred + 0.055;
            clsNoMl.push_back(decoy);
        }
    }

    // Attach extreme ML log-odds (+12.0 on true hit, -12.0 on decoy — exceeds +/-deltaMax=3.5!)
    std::vector<IftCluster233> clsWithMl = clsNoMl;
    for (size_t i = 0; i < clsWithMl.size(); ++i) {
        clsWithMl[i].hasMlLogOdds = true;
        clsWithMl[i].mlLogOdds = (i == clsWithMl.size() - 1u) ? -12.0 : +12.0;
    }

    const auto rPure = solveEventM8({trk}, wafers, clsNoMl, cfgBase).tracks[0];
    const auto rGamma0 = solveEventM8({trk}, wafers, clsWithMl, cfgBase).tracks[0];

    require(rPure.valid && rGamma0.valid && rPure.base.nEff > 5.5 &&
            std::isfinite(rPure.gsfKappa) && std::isfinite(rPure.gsfSigmaKappaPdaf) &&
            std::isfinite(rPure.gsfKappaBma) && std::isfinite(rPure.pGsfQpos) &&
            std::isfinite(rPure.lnBfGsf) && std::isfinite(rPure.pIftGsf) &&
            std::isfinite(rPure.chi2KinkGsf) && std::isfinite(rPure.base.nEff) &&
            std::isfinite(rPure.base.xIftMm) && std::isfinite(rPure.base.yIftMm) &&
            bitsEqualDouble(rPure.gsfKappa, rGamma0.gsfKappa) &&
            bitsEqualDouble(rPure.gsfSigmaKappaPdaf, rGamma0.gsfSigmaKappaPdaf) &&
            bitsEqualDouble(rPure.gsfKappaBma, rGamma0.gsfKappaBma) &&
            bitsEqualDouble(rPure.pGsfQpos, rGamma0.pGsfQpos) &&
            bitsEqualDouble(rPure.lnBfGsf, rGamma0.lnBfGsf) &&
            bitsEqualDouble(rPure.pIftGsf, rGamma0.pIftGsf) &&
            bitsEqualDouble(rPure.chi2KinkGsf, rGamma0.chi2KinkGsf) &&
            bitsEqualDouble(rPure.base.nEff, rGamma0.base.nEff) &&
            bitsEqualDouble(rPure.base.xIftMm, rGamma0.base.xIftMm) &&
            bitsEqualDouble(rPure.base.yIftMm, rGamma0.base.yIftMm),
            "EXACT 0-ULP bit-for-bit identity between M9-Hybrid(gamma=0.0) and Pure-Math M8!");

    // Verify smooth monotonic homotopy for gamma = 0.0 -> 0.5 -> 1.0 and exact +/-3.5 clipping!
    M8EngineConfig cfgG05 = cfgBase; cfgG05.ml.gamma = 0.5;
    M8EngineConfig cfgG10 = cfgBase; cfgG10.ml.gamma = 1.0;

    std::vector<IftCluster233> clsClipped = clsWithMl;
    for (auto& cl : clsClipped) {
        cl.mlLogOdds = std::clamp(cl.mlLogOdds, -cfgBase.ml.deltaMax, cfgBase.ml.deltaMax);
    }

    const auto rG05 = solveEventM8({trk}, wafers, clsWithMl, cfgG05).tracks[0];
    const auto rG10 = solveEventM8({trk}, wafers, clsWithMl, cfgG10).tracks[0];
    const auto rG10Clip = solveEventM8({trk}, wafers, clsClipped, cfgG10).tracks[0];

    require(rG05.valid && rG10.valid && rG10Clip.valid &&
            std::isfinite(rG10.lnBfGsf) && std::isfinite(rG05.lnBfGsf) && std::isfinite(rGamma0.lnBfGsf) &&
            rG10.lnBfGsf > rG05.lnBfGsf && rG05.lnBfGsf > rGamma0.lnBfGsf,
            "M9-Hybrid gamma-homotopy increases finite ln_BF_gsf monotonically for gamma = 0.0 -> 0.5 -> 1.0");
    require(std::isfinite(rG10.gsfKappaBma) &&
            bitsEqualDouble(rG10.lnBfGsf, rG10Clip.lnBfGsf) &&
            bitsEqualDouble(rG10.gsfKappaBma, rG10Clip.gsfKappaBma),
            "M9-Hybrid symmetric clipping at +/-deltaMax (+/-3.5) is 0-ULP exact");
}

// -----------------------------------------------------------------------------
// Test 10: Level-B 6-DOF Perturbation Hook & GSF_Moliere_Shape Presets
// -----------------------------------------------------------------------------
void testLevelBPerturbationAndGsfPresets() {
    auto baseWafers = makeSyntheticIftWafers();
    Vec6d delta;
    delta << 0.4, -0.35, -2.5, 0.002, -0.003, 0.0015;

    std::vector<WaferFrame> shiftedWafers(baseWafers.size());
    for (size_t i = 0; i < baseWafers.size(); ++i) {
        shiftedWafers[i] = S232Daf::applyLevelBPerturbation(baseWafers[i], delta);
    }

    const Track3StInput trk = makeSynthetic3StTrack(4.0, -6.0, 0.005, -0.004, -1.0 / 200.0);
    M8EngineConfig cfgShift;
    cfgShift.computeAblations = false;
    cfgShift.baseCfg.alignDelta = delta;

    const LinearizedPbTransport lt = S232Daf::buildPbTransport(trk, cfgShift.baseCfg);
    Vec7d th0 = Vec7d::Zero();
    th0.head<5>() = trk.s1State5;

    std::vector<IftCluster233> cls;
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = S232Daf::intersectWafer(lt, th0, shiftedWafers[static_cast<size_t>(k)]);
        IftCluster233 cl;
        cl.compactId = static_cast<uint64_t>(80000 + k);
        cl.waferHash = baseWafers[static_cast<size_t>(k)].waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 1u;
        cl.uLoc = wi.uPred;
        cls.push_back(cl);
    }

    const auto rShifted = solveEventM8({trk}, baseWafers, cls, cfgShift).tracks[0];
    require(rShifted.valid && rShifted.base.nEff > 5.8 &&
            std::abs(rShifted.gsfKappa - trk.s1State5[4]) < 1.0e-7,
            "Level-B 6-DOF perturbation hook aligns shifted wafers cleanly to < 1e-7 curvature error");

    M8EngineConfig cfgUnshifted = cfgShift;
    cfgUnshifted.baseCfg.alignDelta.setZero();
    const auto rUnshifted = solveEventM8({trk}, baseWafers, cls, cfgUnshifted).tracks[0];
    require(rUnshifted.valid &&
            (rUnshifted.base.nEff < 5.0 ||
             std::abs(rUnshifted.gsfKappa - trk.s1State5[4]) > 1.0e-5),
            "Level-B 6-DOF unaligned wafers degrade hit efficiency or curvature vs aligned hook");

    M8EngineConfig cfg2c = cfgShift;
    cfg2c.gsf.applyShapePreset("2comp");
    M8EngineConfig cfgT6 = cfgShift;
    cfgT6.gsf.applyShapePreset("student_t6");
    require(cfg2c.gsf.enableGsf && cfg2c.gsf.nComponents == 2 &&
            !cfgT6.gsf.enableGsf && cfgT6.gsf.nComponents == 1,
            "GSF_Moliere_Shape presets configure exact nComponents and enableGsf flags");

    bool threwInvalidPreset = false;
    try {
        M8EngineConfig cfgBad = cfgShift;
        cfgBad.gsf.applyShapePreset("invalid_preset_xyz");
    } catch (const std::invalid_argument&) {
        threwInvalidPreset = true;
    }
    require(threwInvalidPreset, "GSF_Moliere_Shape rejects invalid preset with std::invalid_argument");

    const auto r2c = solveEventM8({trk}, baseWafers, cls, cfg2c).tracks[0];
    const auto rT6 = solveEventM8({trk}, baseWafers, cls, cfgT6).tracks[0];
    require(r2c.valid && rT6.valid && r2c.base.nEff > 5.8 && rT6.base.nEff > 5.8,
            "GSF_Moliere_Shape presets (2comp & student_t6) execute cleanly");
}

}  // namespace

int main() {
    try {
        testNoRedQBlindingGuardV32();
        testGsf3CompExactEvidenceAndMoments();
        testWidthDecoupledGateBlocksFatEmBlob();
        testSubCentroidSplittingMergedCluster();
        testMarkedPoissonNonSaturationAtNc0_400();
        testSpaBpConvergenceAnd2SlotCapacity();
        testTrackletFinderAndSchurCommonVertexGx2();
        testMlCtx14HygieneAndTimeBinInvariance();
        testZeroUlpGammaZeroAndHomotopy();
        testLevelBPerturbationAndGsfPresets();

        std::cout << "[test_s233_m8_core] ALL STAGE 233 MODULE 2A UNIT TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[test_s233_m8_core][ERROR] " << ex.what() << "\n";
        return 1;
    }
}

#endif  // S233_BUILD_STANDALONE
