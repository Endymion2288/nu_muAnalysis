// =============================================================================
// Stage 232 Module 2A Standalone Unit Test: test_s232_daf_core.cxx
//   - Guarded by #ifdef S232_BUILD_STANDALONE so root CMakeLists.txt GLOB_RECURSE
//     over source/*.cxx never encounters a duplicate main().
//   - Verifies ALL Gate C3 mathematical, geometric, and algorithmic identities of
//     AnalysisZipFramework/include/S232PbDafCore.h (pure C++17 Eigen3 FP64, 0 ROOT).
// =============================================================================

#ifdef S232_BUILD_STANDALONE

#include "S232PbDafCore.h"

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace S232Daf;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        throw std::runtime_error("Unit test failed: " + msg);
    }
    std::cout << "[PASS] " << msg << "\n";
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
        wf.waferHash = static_cast<uint16_t>(100 + k);
        wf.layer = static_cast<uint8_t>(k / 2);
        wf.side = static_cast<uint8_t>(k % 2);
        wf.plane6 = static_cast<uint8_t>(k);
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

// Realistic Dipole-0 backward transport & FASER 3ST spectrometer covariance
// (same-polarity Bx = -0.568 T across Dipole 0/1/2 -> positive Corr(ty_S1, kappa) = +0.85!)
Track3StInput makeSynthetic3StTrack(double xS1, double yS1, double txS1, double tyS1,
                                    double kappaS1, double sigmaX = 0.08,
                                    double sigmaY = 0.02, double sigmaTx = 0.35e-3,
                                    double sigmaTy = 0.05e-3, double sigmaKap = 3.5e-4,
                                    double rhoTyKap = 0.85) {
    Track3StInput trk;
    trk.valid = true;
    trk.rank = 0;
    trk.charge = (kappaS1 >= 0.0) ? int8_t{1} : int8_t{-1};
    trk.zPbRefMm = kZPbPlusMm;
    trk.s1State5 << xS1, yS1, txS1, tyS1, kappaS1;

    const double dz = kZPbPlusMm - kZS1AnchorMm; // -1649.36 mm
    const double dtyDkap = 0.2556;               // Dipole-0 backward bend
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
    return trk;
}

// -----------------------------------------------------------------------------
// Test 1: Legendre Thick-Slab Pb Factorization (< 1e-15)
// -----------------------------------------------------------------------------
void testLegendreThickSlabPb() {
    const double pGeV = 150.0;
    const double tx = 0.012, ty = -0.008;
    const Mat2d qTheta = computeScatteringQTheta(pGeV, kPbRadLenNom, tx, ty);
    const double zEval = -1853.6;
    const ThickSlabLegendreCov lc = computeThickSlabPbLegendreCov(
        kLPbMm, zEval, kZPbCenterMm, qTheta);

    static constexpr double kNodes[8] = {
        -0.96028985649753623, -0.79666647741362674,
        -0.52553240991632899, -0.18343464249564980,
         0.18343464249564980,  0.52553240991632899,
         0.79666647741362674,  0.96028985649753623
    };
    static constexpr double kWeights[8] = {
        0.10122853629037626, 0.22238103445337447,
        0.31370664587788729, 0.36268378337836198,
        0.36268378337836198, 0.31370664587788729,
        0.22238103445337447, 0.10122853629037626
    };
    const double halfL = 0.5 * kLPbMm;
    const double d = kZPbCenterMm - zEval;
    const Mat2d kappaS = qTheta / kLPbMm;

    Mat2d numOmega = Mat2d::Zero();
    Mat2d numOmegaEta = Mat2d::Zero();
    Mat2d numEta = Mat2d::Zero();
    Mat2d numPos = Mat2d::Zero();
    for (int i = 0; i < 8; ++i) {
        const double s = halfL * kNodes[i];
        const double w = halfL * kWeights[i];
        numOmega += w * kappaS;
        numOmegaEta += -w * s * kappaS;
        numEta += w * (s * s) * kappaS;
        numPos += w * ((d + s) * (d + s)) * kappaS;
    }

    require((lc.covOmegaEta - numOmegaEta).cwiseAbs().maxCoeff() < 1.0e-15 &&
            numOmegaEta.cwiseAbs().maxCoeff() < 1.0e-15,
            "Legendre thick-slab Cov(omega_Pb, eta_Pb) === 0 (< 1e-15)");
    require((lc.covEta - numEta).cwiseAbs().maxCoeff() < 1.0e-15 &&
            (lc.covOmega - numOmega).cwiseAbs().maxCoeff() < 1.0e-15 &&
            (lc.covPosAtZ - numPos).cwiseAbs().maxCoeff() < 1.0e-15,
            "Legendre thick-slab Cov(eta) == (L^2/12)Q & Billoir total pos cov (< 1e-15)");
}

// -----------------------------------------------------------------------------
// Test 2: Level-B 6-DOF SE(3) Sign Conventions & Analytic 1x6 Alignment Jacobian
// -----------------------------------------------------------------------------
void testLevelB6DofSignsAndJacobian() {
    WaferFrame wfBase;
    wfBase.center = Vec3d(0.0, 0.0, kPivotZMm);
    wfBase.uHat = Vec3d(0.0, 1.0, 0.0);
    wfBase.vHat = Vec3d(1.0, 0.0, 0.0);
    wfBase.nHat = Vec3d(0.0, 0.0, 1.0);

    const double x0 = 40.0, y0 = -30.0, tx = 0.015, ty = 0.020;
    const double dzPb = kZPbCenterMm - kPivotZMm;
    Track3StInput trk;
    trk.valid = true;
    trk.zPbRefMm = kZPbCenterMm;
    trk.s1State5 << x0 + tx * dzPb, y0 + ty * dzPb, tx, ty, 1.0 / 200.0;
    trk.pbState5 = trk.s1State5;
    trk.pbJac5 = Mat5d::Identity();
    trk.s1Cov5 = Mat5d::Identity();
    EngineConfig cfg;
    const LinearizedPbTransport lt = buildPbTransport(trk, cfg);
    Vec7d th = Vec7d::Zero();
    th.head<5>() = trk.s1State5;

    const double eps = 1.0e-5;
    const WaferIntersection wi0 = intersectWafer(lt, th, wfBase);
    require(wi0.ok && std::abs(wi0.uPred - y0) < 1.0e-12, "Base wafer intersection uPred == y0");

    auto fdAlpha = [&](const WaferFrame& wf, int idx) {
        Vec6d ap = Vec6d::Zero(), am = Vec6d::Zero();
        ap[idx] = eps;
        am[idx] = -eps;
        const WaferIntersection wip = intersectWafer(lt, th, applyLevelBPerturbation(wf, ap));
        const WaferIntersection wim = intersectWafer(lt, th, applyLevelBPerturbation(wf, am));
        require(wip.ok && wim.ok, "FD alignment wafer intersections succeeded");
        return (wip.uPred - wim.uPred) / (2.0 * eps);
    };

    require(std::abs(fdAlpha(wfBase, 1) - (-1.0)) < 1.0e-8, "Sign check dy0: du/ddy0 == -1");
    require(std::abs(fdAlpha(wfBase, 2) - (+ty)) < 1.0e-8, "Sign check dz0: du/ddz0 == +ty");
    require(std::abs(fdAlpha(wfBase, 3) - (+y0 * ty)) < 1.0e-8, "Sign check drx: du/ddrx == +y*ty");
    require(std::abs(fdAlpha(wfBase, 4) - (-x0 * ty)) < 1.0e-8, "Sign check dry: du/ddry == -x*ty");
    require(std::abs(fdAlpha(wfBase, 5) - (-x0)) < 1.0e-8, "Sign check drz: du/ddrz == -x");

    WaferFrame wfX = wfBase;
    wfX.uHat = Vec3d(1.0, 0.0, 0.0);
    wfX.vHat = Vec3d(0.0, -1.0, 0.0);
    require(std::abs(fdAlpha(wfX, 0) - (-1.0)) < 1.0e-8, "Sign check dx0: dx/ddx0 == -1");
    require(std::abs(fdAlpha(wfX, 5) - (+y0)) < 1.0e-8, "Sign check drz on x: dx/ddrz == +y");

    Vec6d bigTilt;
    bigTilt << 1.2, -0.8, -25.4, 0.05, -0.075, 0.032;
    const WaferFrame wfTilted = applyLevelBPerturbation(wfBase, bigTilt);
    const WaferIntersection wiTilt = intersectWafer(lt, th, wfTilted);
    double maxRelErr = 0.0;
    for (int i = 0; i < 6; ++i) {
        const double fd = fdAlpha(wfTilted, i);
        const double err = std::abs(wiTilt.jAlphaU[i] - fd) / std::max(1.0, std::abs(fd));
        maxRelErr = std::max(maxRelErr, err);
    }
    require(maxRelErr < 1.0e-8,
            "Analytic 1x6 Level-B alignment Jacobian matches FD on tilted wafer (< 1e-8 rel)");

    Vec6d aSingle;
    aSingle << 0.0, 0.0, 0.0, 0.0, -0.0747, 0.0;
    const WaferFrame wfRt = applyLevelBPerturbation(applyLevelBPerturbation(wfBase, aSingle), -aSingle);
    require((wfRt.center - wfBase.center).norm() < 1.0e-12 &&
            (wfRt.uHat - wfBase.uHat).norm() < 1.0e-12 &&
            (wfRt.nHat - wfBase.nHat).norm() < 1.0e-12,
            "Level-B SE(3) round-trip identity (< 1e-12)");
}

// -----------------------------------------------------------------------------
// Test 3: Non-Paraxial Tilted-Wafer Ray Intersection & Analytic 1x7 Jacobian
// -----------------------------------------------------------------------------
void testNonParaxialIntersectionAndJacobian7() {
    auto wafers = makeSyntheticIftWafers();
    Vec6d tilt;
    tilt << 0.5, -0.4, -25.5, 0.06, -0.075, 0.025;
    const WaferFrame wf = applyLevelBPerturbation(wafers[4], tilt);

    const Track3StInput trk = makeSynthetic3StTrack(12.0, -18.0, 0.028, -0.022, 1.0 / 180.0);
    EngineConfig cfg;
    const LinearizedPbTransport lt = buildPbTransport(trk, cfg);
    Vec7d th;
    th.head<5>() = trk.s1State5;
    th[5] = 0.0012;
    th[6] = -0.0009;

    const WaferIntersection wi = intersectWafer(lt, th, wf);
    require(wi.ok, "Non-paraxial ray-wafer intersection succeeds");
    require(std::abs((wi.rStar - wf.center).dot(wf.nHat)) < 1.0e-12,
            "Intersection point lies strictly on tilted wafer plane (< 1e-12 mm)");

    const double eps = 1.0e-5;
    double maxRelU = 0.0;
    double maxRelV = 0.0;
    for (int i = 0; i < 7; ++i) {
        Vec7d tp = th, tm = th;
        tp[i] += eps;
        tm[i] -= eps;
        const WaferIntersection wip = intersectWafer(lt, tp, wf);
        const WaferIntersection wim = intersectWafer(lt, tm, wf);
        require(wip.ok && wim.ok, "FD 7D perturbed wafer intersections succeeded");
        const double fdU = (wip.uPred - wim.uPred) / (2.0 * eps);
        const double fdV = (wip.vPred - wim.vPred) / (2.0 * eps);
        maxRelU = std::max(maxRelU, std::abs(wi.hU[i] - fdU) / std::max(1.0, std::abs(fdU)));
        maxRelV = std::max(maxRelV, std::abs(wi.hV[i] - fdV) / std::max(1.0, std::abs(fdV)));
    }
    require(maxRelU < 1.0e-8 && maxRelV < 1.0e-8,
            "Analytic 1x7 Jacobians hU & hV match FD on strongly tilted wafer (< 1e-8 rel)");
}

// -----------------------------------------------------------------------------
// Test 4: Rank-1 Sherman-Morrison LOPO vs Explicit Matrix Inverse (< 1e-13)
// -----------------------------------------------------------------------------
void testShermanMorrisonLopo() {
    auto wafers = makeSyntheticIftWafers();
    const Track3StInput trk = makeSynthetic3StTrack(5.0, -8.0, 0.004, -0.006, 1.0 / 350.0);
    EngineConfig cfg;
    const LinearizedPbTransport lt = buildPbTransport(trk, cfg);
    Vec7d th0;
    th0.head<5>() = trk.s1State5;
    th0.tail<2>().setZero();
    const Mat7d cov0 = buildPriorCov7(trk, lt);
    Mat7d lam0;
    require(invertSpd7(cov0, lam0), "Prior 7x7 covariance invertible");

    std::array<RowVec7d, 6> hArr;
    std::array<double, 6> uLinArr{}, uMeasArr{}, qArr{};
    std::mt19937_64 rng(23201ULL);
    std::normal_distribution<double> gaus(0.0, 0.025);

    Mat7d lamFull = lam0;
    Vec7d rhsFull = Vec7d::Zero();
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = intersectWafer(lt, th0, wafers[static_cast<size_t>(k)]);
        hArr[static_cast<size_t>(k)] = wi.hU;
        uLinArr[static_cast<size_t>(k)] = wi.uPred;
        uMeasArr[static_cast<size_t>(k)] = wi.uPred + gaus(rng);
        const double var = 0.021 * 0.021;
        const double w = 0.85 - 0.05 * k;
        qArr[static_cast<size_t>(k)] = w / var;
        const double yObs = uMeasArr[static_cast<size_t>(k)] - wi.uPred;
        lamFull += qArr[static_cast<size_t>(k)] * (wi.hU.transpose() * wi.hU);
        rhsFull += (qArr[static_cast<size_t>(k)] * yObs) * wi.hU.transpose();
    }

    Mat7d covFull;
    require(invertSpd7(lamFull, covFull), "Full 7x7 precision invertible");
    const Vec7d dThetaFull = covFull * rhsFull;

    double maxErrU = 0.0;
    double maxErrVar = 0.0;
    for (int k = 0; k < 6; ++k) {
        const RowVec7d& hk = hArr[static_cast<size_t>(k)];
        const double qk = qArr[static_cast<size_t>(k)];
        const double uPost = uLinArr[static_cast<size_t>(k)] + (hk * dThetaFull)(0, 0);
        const LopoPrediction sm = computeShermanMorrisonLopo(
            th0 + dThetaFull, covFull, hk, uPost, qk, uMeasArr[static_cast<size_t>(k)]);

        const double yObs = uMeasArr[static_cast<size_t>(k)] - uLinArr[static_cast<size_t>(k)];
        const Mat7d lamMk = lamFull - qk * (hk.transpose() * hk);
        const Vec7d rhsMk = rhsFull - (qk * yObs) * hk.transpose();
        Mat7d covMk;
        require(invertSpd7(lamMk, covMk), "Explicit LOPO 7x7 precision invertible");
        const Vec7d dThetaMk = covMk * rhsMk;
        const double uExp = uLinArr[static_cast<size_t>(k)] + (hk * dThetaMk)(0, 0);
        const double varExp = (hk * covMk * hk.transpose())(0, 0);

        maxErrU = std::max(maxErrU, std::abs(sm.uPredLopo - uExp));
        maxErrVar = std::max(maxErrVar, std::abs(sm.varPredLopo - varExp));
    }

    require(maxErrU < 1.0e-13 && maxErrVar < 1.0e-13,
            "Rank-1 Sherman-Morrison LOPO matches explicit inverse across all 6 planes (< 1e-13)");
}

// -----------------------------------------------------------------------------
// Test 5: Single-Strip +/-20 mrad 13 um Stereo Physics & Partial-IFT Fisher Gain
// -----------------------------------------------------------------------------
void testSingleStripStereoAndPartialIft() {
    auto wafers = makeSyntheticIftWafers();
    // 1 TeV muon with realistic FASER 3ST cov: sigma(x_IFT) ~ 0.65 mm, sigma(y_IFT) ~ 0.17 mm
    const Track3StInput trk = makeSynthetic3StTrack(
        10.0, -5.0, 0.002, -0.003, -1.0 / 1000.0,
        0.10, 0.02, 0.35e-3, 0.05e-3, 3.5e-4, 0.85);
    EngineConfig cfg;
    const LinearizedPbTransport lt = buildPbTransport(trk, cfg);
    Vec7d thTrue;
    thTrue.head<5>() = trk.s1State5;
    thTrue.tail<2>().setZero();

    const WaferIntersection wi5 = intersectWafer(lt, thTrue, wafers[5]);
    const Mat7d cov0 = buildPriorCov7(trk, lt);
    const double sigX3 = std::sqrt((wi5.hV * cov0 * wi5.hV.transpose())(0, 0));
    const double stereoXBlur = 0.020 * sigX3;
    require(sigX3 > 0.55 && sigX3 < 0.78 && stereoXBlur > 0.011 && stereoXBlur < 0.016,
            "3ST x_IFT uncertainty ~0.65 mm -> +/-20 mrad stereo cross-term ~13 um");

    std::vector<IftCluster> all6;
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = intersectWafer(lt, thTrue, wafers[static_cast<size_t>(k)]);
        IftCluster cl;
        cl.compactId = static_cast<uint64_t>(1000 + k);
        cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 1u;
        cl.uLoc = wi.uPred;
        all6.push_back(cl);
    }

    auto runSubset = [&](const std::vector<int>& keepPlanes) {
        std::vector<IftCluster> sub;
        for (int k : keepPlanes) sub.push_back(all6[static_cast<size_t>(k)]);
        return solveEvent({trk}, wafers, sub, cfg)[0];
    };

    const auto r0 = runSubset({});
    const auto r1 = runSubset({5});               // Single unpaired strip!
    const auto r2 = runSubset({4, 5});            // 1 stereo pair
    const auto r3 = runSubset({2, 4, 5});         // 3 planes across 2 layers
    const auto r6 = runSubset({0, 1, 2, 3, 4, 5});

    // Verify 0-hit track on 6 live planes gets pIft ~ 0 (live-silicon miss penalty!)
    require(r0.lnBfIft < -15.0 && r0.pIft < 1.0e-5,
            "0-hit track on 6 live silicon planes gets ln_BF < -15 & pIft < 1e-5");

    // Project r1.covPdaf onto TRUE physical y_IFT = u*uHat.y + v*vHat.y (NOT just strip u!)
    const RowVec7d hYTrue = wafers[5].uHat[1] * wi5.hU + wafers[5].vHat[1] * wi5.hV;
    const double sigYPrior = std::sqrt((hYTrue * cov0 * hYTrue.transpose())(0, 0));
    const double sigYPost1 = std::sqrt((hYTrue * r1.covPdaf * hYTrue.transpose())(0, 0));
    require(sigYPrior > 0.12 && sigYPost1 < 0.030,
            "Single unpaired +/-20 mrad strip sharpens physical y_IFT from >120 um to <30 um");

    require(r0.fInfo < 1.0e-6 && r1.fInfo > 0.50 && r2.fInfo >= r1.fInfo - 1.0e-6 &&
            r3.fInfo >= r2.fInfo - 1.0e-6 && r6.fInfo >= r3.fInfo - 1.0e-6,
            "Partial-IFT Fisher gain f_info increases monotonically for n_IFT = 0,1,2,3,6");
    require(r1.nEff > 0.90 && r2.nEff > 1.85 && r6.nEff > 5.85,
            "Effective hit count N_eff tracks partial-IFT planes accurately");

    // Verify canonical 24-bit Track_hitSet layout: St1-3 bits 0..17 preserved, IFT in bits 18..23 (23 - k)!
    Track3StInput trkHs = trk;
    trkHs.hitSetS123 = 0x0003FFFFu; // All 18 downstream St1-3 planes active (bits 0..17)
    const auto rHs1 = solveEvent({trkHs}, wafers, {all6[5]}, cfg)[0];
    const auto rHs6 = solveEvent({trkHs}, wafers, all6, cfg)[0];
    require((rHs1.hitSet4St & 0x0003FFFFu) == 0x0003FFFFu &&
            ((rHs1.hitSet4St >> 18u) & 0x3Fu) == (1u << (23u - 5u - 18u)),
            "Canonical hitSet4St preserves St1-3 bits 0..17 and maps IFT plane k=5 -> bit 18 (23-k)");
    require(rHs6.hitSet4St == 0x00FFFFFFu,
            "Canonical hitSet4St maps all 6 IFT planes into bits 18..23 alongside St1-3 bits 0..17");
}

// -----------------------------------------------------------------------------
// Test 6: 6-Plane Beam TOMHT Under Heavy DIS Clutter (exact nc0 = 200!)
// -----------------------------------------------------------------------------
void testTomhtDenseClutter200() {
    auto wafers = makeSyntheticIftWafers();
    const Track3StInput trk = makeSynthetic3StTrack(
        -8.0, 12.0, -0.005, 0.008, -1.0 / 400.0,
        0.10, 0.03, 0.35e-3, 0.08e-3, 3.0e-4, 0.80);
    EngineConfig cfg;
    const LinearizedPbTransport lt = buildPbTransport(trk, cfg);

    // True muon displaced ~0.16 mm (~8 sigma of strip res, ~0.9 sigma of prior) from prior at plane 5
    Vec7d thPrior = Vec7d::Zero();
    thPrior.head<5>() = trk.s1State5;
    Vec7d thTrue = thPrior;
    thTrue[4] += 2.5e-4;
    thTrue[5] = 0.0;
    thTrue[6] = +0.0006;

    const WaferIntersection wi5Prior = intersectWafer(lt, thPrior, wafers[5]);
    const WaferIntersection wi5True = intersectWafer(lt, thTrue, wafers[5]);
    require(std::abs(wi5True.uPred - wi5Prior.uPred) > 0.10,
            "Plane-5 decoy cleanly separated (> 100 um) from true muon hit");

    std::mt19937_64 rng(424242ULL);
    std::normal_distribution<double> hitNoise(0.0, 0.015);
    std::uniform_real_distribution<double> clutterWide(-20.0, 20.0);

    std::vector<IftCluster> clusters;
    std::array<uint64_t, 6> trueIds{};

    // Exact nc0 = 200: 6 true + 1 decoy(p5) + {32, 32, 32, 33, 33, 31} random fakes = 200
    static constexpr int kFakeCounts[6] = {32, 32, 32, 33, 33, 31};
    uint64_t nextId = 50000;
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wiTrue = intersectWafer(lt, thTrue, wafers[static_cast<size_t>(k)]);
        IftCluster clTrue;
        clTrue.compactId = nextId++;
        trueIds[static_cast<size_t>(k)] = clTrue.compactId;
        clTrue.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        clTrue.plane6 = static_cast<uint8_t>(k);
        clTrue.width = 1u;
        clTrue.uLoc = wiTrue.uPred + hitNoise(rng);
        clusters.push_back(clTrue);

        if (k == 5) {
            IftCluster decoy;
            decoy.compactId = nextId++;
            decoy.waferHash = wafers[5].waferHash;
            decoy.plane6 = 5u;
            decoy.width = 1u;
            decoy.uLoc = wi5Prior.uPred; // Exact prior mean -> fools greedy!
            clusters.push_back(decoy);
        }

        for (int f = 0; f < kFakeCounts[k]; ++f) {
            IftCluster clFake;
            clFake.compactId = nextId++;
            clFake.waferHash = wafers[static_cast<size_t>(k)].waferHash;
            clFake.plane6 = static_cast<uint8_t>(k);
            clFake.width = 1u;
            double uFake = wiTrue.uPred + clutterWide(rng);
            if (std::abs(uFake - clTrue.uLoc) < 0.30) uFake += (uFake >= clTrue.uLoc ? 0.45 : -0.45);
            clFake.uLoc = uFake;
            clusters.push_back(clFake);
        }
    }
    require(clusters.size() == 200u, "Constructed exact nc0 = 200 dense DIS clutter event");

    const auto res = solveEvent({trk}, wafers, clusters, cfg)[0];
    int nTrueRecovered = 0;
    for (int k = 0; k < 6; ++k) {
        if (res.bestClusterId[static_cast<size_t>(k)] == trueIds[static_cast<size_t>(k)]) {
            ++nTrueRecovered;
        }
    }
    require(nTrueRecovered == 6 && res.m4NHits == 6,
            "Beam TOMHT + DAF recovers 6/6 true muon hits at nc0 = 200 despite plane-5 decoy");
    require(res.m4NHits > res.m3NHits || std::abs(res.m4Kappa - thTrue[4]) < std::abs(res.m3Kappa - thTrue[4]),
            "Beam TOMHT outperforms greedy nearest-neighbor on plane-5 decoy event");
    require(res.lnBfIft > 10.0 && res.dlnL12 > 5.0 && res.pIft > 0.999,
            "High Bayes factor ln_BF_ift & ambiguity margin dlnL_12 at nc0 = 200");
    require(std::abs(res.m7KappaBma - thTrue[4]) < 3.0 * res.m7SigmaKappaBma,
            "Recovered BMA curvature consistent with truth within 3 sigma at nc0 = 200");
}

// -----------------------------------------------------------------------------
// Test 7: Jonker-Volgenant LAPJV Global Optimality + Merged-Strip (w >= 3) Sharing
// -----------------------------------------------------------------------------
void testLapJvOptimalityAndMergedSharing() {
    std::mt19937_64 rng(77777ULL);
    std::uniform_real_distribution<double> udist(-10.0, 20.0);
    for (int trial = 0; trial < 50; ++trial) {
        const int M = 2 + (trial % 4);
        const int N = M + (trial % 4);
        std::vector<std::vector<double>> C(static_cast<size_t>(M),
                                           std::vector<double>(static_cast<size_t>(N), 0.0));
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j)
                C[static_cast<size_t>(i)][static_cast<size_t>(j)] = udist(rng);

        const std::vector<int> sol = solveLapJv(C);
        if (sol.size() != static_cast<size_t>(M)) {
            throw std::runtime_error("LAPJV returned wrong assignment size!");
        }
        double lapCost = 0.0;
        std::vector<bool> usedCol(static_cast<size_t>(N), false);
        for (int i = 0; i < M; ++i) {
            const int col = sol[static_cast<size_t>(i)];
            if (col < 0 || col >= N || usedCol[static_cast<size_t>(col)]) {
                throw std::runtime_error("LAPJV returned invalid/duplicate column!");
            }
            usedCol[static_cast<size_t>(col)] = true;
            lapCost += C[static_cast<size_t>(i)][static_cast<size_t>(col)];
        }

        std::vector<int> cols(static_cast<size_t>(N));
        std::iota(cols.begin(), cols.end(), 0);
        double bestBrute = std::numeric_limits<double>::infinity();
        do {
            double csum = 0.0;
            for (int i = 0; i < M; ++i) {
                csum += C[static_cast<size_t>(i)][static_cast<size_t>(cols[static_cast<size_t>(i)])];
            }
            if (csum < bestBrute) bestBrute = csum;
            std::reverse(cols.begin() + M, cols.end());
        } while (std::next_permutation(cols.begin(), cols.end()));

        if (!std::isfinite(lapCost) || !std::isfinite(bestBrute) ||
            !(std::abs(lapCost - bestBrute) < 1.0e-11)) {
            throw std::runtime_error("LAPJV failed global optimality check!");
        }
    }
    std::cout << "[PASS] Jonker-Volgenant LAPJV matches brute-force global optimum on 50/50 matrices (< 1e-11)\n";

    require(clusterSlotCount(1u) == 1 && clusterSlotCount(2u) == 1 &&
            clusterSlotCount(3u) == 2 && clusterSlotCount(4u) == 2 && clusterSlotCount(6u) == 2,
            "Merged-strip slot count: w<=2 -> 1 slot, w>=3 -> min(2, (w+1)/2) == 2 slots");

    auto wafers = makeSyntheticIftWafers();
    const Track3StInput tA = makeSynthetic3StTrack(0.0, 0.0, 0.0, 0.0, -1.0 / 300.0);
    const Track3StInput tB = makeSynthetic3StTrack(0.0, 0.04, 0.0, 0.0, -1.0 / 300.0);
    EngineConfig cfg;
    const LinearizedPbTransport ltA = buildPbTransport(tA, cfg);
    const LinearizedPbTransport ltB = buildPbTransport(tB, cfg);
    Vec7d thA = Vec7d::Zero(); thA.head<5>() = tA.s1State5;
    Vec7d thB = Vec7d::Zero(); thB.head<5>() = tB.s1State5;

    std::vector<IftCluster> narrowClusters;
    for (int k = 0; k < 6; ++k) {
        const double uMid = 0.5 * (intersectWafer(ltA, thA, wafers[static_cast<size_t>(k)]).uPred +
                                   intersectWafer(ltB, thB, wafers[static_cast<size_t>(k)]).uPred);
        IftCluster cl;
        cl.compactId = static_cast<uint64_t>(7000 + k);
        cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 1u;
        cl.uLoc = uMid;
        narrowClusters.push_back(cl);
    }
    const auto resNarrow = solveEvent({tA, tB}, wafers, narrowClusters, cfg);
    for (int k = 0; k < 6; ++k) {
        const bool bothClaimed = (resNarrow[0].m5HitIdx[static_cast<size_t>(k)] >= 0) &&
                                 (resNarrow[0].m5HitIdx[static_cast<size_t>(k)] ==
                                  resNarrow[1].m5HitIdx[static_cast<size_t>(k)]);
        require(!bothClaimed, "LAPJV enforces exclusive 1-slot ownership on narrow (w=1) strip");
    }

    std::vector<IftCluster> wideClusters = narrowClusters;
    for (auto& cl : wideClusters) cl.width = 4u;
    const auto resWide = solveEvent({tA, tB}, wafers, wideClusters, cfg);
    int nSharedWide = 0;
    for (int k = 0; k < 6; ++k) {
        if (resWide[0].m5HitIdx[static_cast<size_t>(k)] >= 0 &&
            resWide[0].m5HitIdx[static_cast<size_t>(k)] ==
                resWide[1].m5HitIdx[static_cast<size_t>(k)]) {
            ++nSharedWide;
        }
    }
    require(nSharedWide == 6 && resWide[0].fMerged > 0.95 && resWide[1].fMerged > 0.95,
            "LAPJV allows 2 collimated tracks to share wide merged (w=4) clusters on all 6 planes");
}

// -----------------------------------------------------------------------------
// Test 8: Student-t_6 Moliere Pb Kink Preservation & Decoupled chi2_int
//   Uses p = 60 GeV (VR2_bore CR regime where sigKinkY = 1.06 mrad >> sigma_ty_IFT!)
// -----------------------------------------------------------------------------
void testStudentT6MolierePbKink() {
    auto wafers = makeSyntheticIftWafers();
    const Track3StInput trk = makeSynthetic3StTrack(
        0.0, 0.0, 0.002, -0.001, -1.0 / 60.0,
        0.08, 0.02, 0.30e-3, 0.08e-3, 6.0e-4, 0.80);
    EngineConfig cfgT6;
    cfgT6.pbNu = 6.0;
    EngineConfig cfgGauss = cfgT6;
    cfgGauss.pbNu = 1.0e9;

    const LinearizedPbTransport lt = buildPbTransport(trk, cfgT6);
    const double sigKinkY = std::sqrt(lt.qThetaPb(1, 1));

    // Inject a 4.0-sigma Moliere scatter in Pb with pristine straight 6-hit IFT track!
    Vec7d thTrue;
    thTrue.head<5>() = trk.s1State5;
    thTrue[5] = 0.0;
    thTrue[6] = 4.0 * sigKinkY;

    std::vector<IftCluster> clusters;
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = intersectWafer(lt, thTrue, wafers[static_cast<size_t>(k)]);
        IftCluster cl;
        cl.compactId = static_cast<uint64_t>(8000 + k);
        cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 1u;
        cl.uLoc = wi.uPred;
        clusters.push_back(cl);
    }

    const auto rT6 = solveEvent({trk}, wafers, clusters, cfgT6)[0];
    const auto rGauss = solveEvent({trk}, wafers, clusters, cfgGauss)[0];

    require(rT6.gammaPb > 0.15 && rT6.gammaPb < 0.70,
            "Student-t6 Moliere kink relaxes gamma_Pb < 0.70 on 4.0-sigma 60 GeV Pb scatter");
    require(std::abs(rGauss.gammaPb - 1.0) < 1.0e-12,
            "Gaussian limit keeps gamma_Pb === 1.0");
    require(rT6.nEff > 5.7 && rT6.chi2IntRed < 1.5 && rT6.pInt > 0.10,
            "Pristine IFT straight line preserved (nEff > 5.7, low chi2_int) under 4.0-sigma Pb kink");
    require(std::abs(rT6.m6Kappa - thTrue[4]) < std::abs(rGauss.m6Kappa - thTrue[4]),
            "Student-t6 Pb kink produces strictly smaller curvature pull than Gaussian prior");
}

// -----------------------------------------------------------------------------
// Test 9: PDAF Spread-of-Innovations SPD Covariance, Non-Vacuous BMA Identity,
//         & Composite 8-Panel 2D Gaussian Active Coverage P_active
// -----------------------------------------------------------------------------
void testPdafSpdAndBmaTotalVariance() {
    auto wafers = makeSyntheticIftWafers();
    const Track3StInput trk = makeSynthetic3StTrack(
        2.0, -3.0, 0.001, 0.002, -1.0 / 500.0,
        0.08, 0.02, 0.30e-3, 0.05e-3, 3.0e-4, 0.85);
    EngineConfig cfg;
    const LinearizedPbTransport lt = buildPbTransport(trk, cfg);
    Vec7d thTrue = Vec7d::Zero();
    thTrue.head<5>() = trk.s1State5;

    // 9a. Competing clusters (+/- 0.045 mm) on plane k=5 -> SPD covPdaf & positive spread
    std::vector<IftCluster> clusters;
    uint64_t cid = 9000;
    for (int k = 0; k < 6; ++k) {
        const WaferIntersection wi = intersectWafer(lt, thTrue, wafers[static_cast<size_t>(k)]);
        if (k == 5) {
            for (double shift : {-0.045, +0.045}) {
                IftCluster cl;
                cl.compactId = cid++;
                cl.waferHash = wafers[5].waferHash;
                cl.plane6 = 5u;
                cl.width = 1u;
                cl.uLoc = wi.uPred + shift;
                clusters.push_back(cl);
            }
        } else {
            IftCluster cl;
            cl.compactId = cid++;
            cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
            cl.plane6 = static_cast<uint8_t>(k);
            cl.width = 1u;
            cl.uLoc = wi.uPred;
            clusters.push_back(cl);
        }
    }

    const auto res = solveEvent({trk}, wafers, clusters, cfg)[0];
    Eigen::LLT<Mat7d> lltPdaf(res.covPdaf);
    require(lltPdaf.info() == Eigen::Success, "PDAF 7x7 covariance is strictly SPD");
    require(res.m6SigmaKappaSpread > 1.0e-7 && res.m6SigmaKappaPdaf > res.m6SigmaKappaDaf &&
            res.fInfo > 0.50,
            "Competing hits inflate PDAF spread without Bar-Shalom gain explosion (f_info > 0.50)");
    require(res.lnBfIft > 15.0 && res.pIft > 0.999,
            "Double-hit competing plane sequential lnBfIft stays high (no stale-residual overshoot)");

    // 9b. Non-vacuous BMA law-of-total-variance test (0.05 < pIft < 0.95 AND k4 != k3!)
    // Use 3 hits with curvature shifted by +2.0e-4 and realistic dense DIS clutter floor
    // rhoMinMmInv = 0.25 mm^-1 so 3 hits + 3 live misses yields interior pIft ~ 0.5!
    Vec7d thShift = thTrue;
    thShift[4] += 2.0e-4;
    EngineConfig cfgBma = cfg;
    cfgBma.rhoMinMmInv = 0.25;
    std::vector<IftCluster> partialCl;
    for (int k : {3, 4, 5}) {
        const WaferIntersection wi = intersectWafer(lt, thShift, wafers[static_cast<size_t>(k)]);
        IftCluster cl;
        cl.compactId = cid++;
        cl.waferHash = wafers[static_cast<size_t>(k)].waferHash;
        cl.plane6 = static_cast<uint8_t>(k);
        cl.width = 1u;
        cl.uLoc = wi.uPred;
        partialCl.push_back(cl);
    }
    const auto rBma = solveEvent({trk}, wafers, partialCl, cfgBma)[0];
    const double var3 = trk.s1Cov5(4, 4);
    const double varPdaf = rBma.covPdaf(4, 4);
    const double k3 = trk.s1State5[4];
    const double k4 = rBma.m6Kappa;
    const double p = rBma.pIft;
    const double betweenTerm = p * (1.0 - p) * (k4 - k3) * (k4 - k3);
    const double expectedVarBma = p * varPdaf + (1.0 - p) * var3 + betweenTerm;
    const double actualVarBma = rBma.m7SigmaKappaBma * rBma.m7SigmaKappaBma;
    require(p > 0.05 && p < 0.95 && betweenTerm > 1.0e-11,
            "Constructed non-vacuous partial-evidence BMA case (0.05 < pIft < 0.95, betweenTerm > 0)");
    require(std::abs(actualVarBma - expectedVarBma) < 1.0e-14,
            "Non-vacuous BMA law-of-total-variance identity holds to < 1e-14");

    // 9c. Composite 8-panel 2D correlated Gaussian active coverage P_active (< 1e-12 accuracy!)
    const double pCenter = bivariateNormalRectProb(0.0, 0.0, 0.04, 0.64, 0.02, 31.0, 32.0);
    const double pCorner = bivariateNormalRectProb(31.0, 32.0, 1.0, 1.0, 0.0, 31.0, 32.0);
    const double pCorrCorner = bivariateNormalRectProb(31.0, 32.0, 1.0, 1.0, 0.7, 31.0, 32.0);
    const double pOutside = bivariateNormalRectProb(60.0, 60.0, 0.25, 0.25, 0.0, 31.0, 32.0);
    // Exact quadrant probability for correlated bivariate normal with rho=0.7: 0.25 + asin(0.7)/(2*pi)
    const double expectedCorrCorner = 0.25 + std::asin(0.7) / kTwoPi;
    require(pCenter > 0.9999999999 && std::abs(pCorner - 0.25) < 1.0e-10 &&
            std::abs(pCorrCorner - expectedCorrCorner) < 1.0e-10 && pOutside < 1.0e-12,
            "Composite 8-panel 2D correlated Gaussian P_active accurate to < 1e-10 (center/corner/corr/out)");
}

} // namespace

int main() {
    testLegendreThickSlabPb();
    testLevelB6DofSignsAndJacobian();
    testNonParaxialIntersectionAndJacobian7();
    testShermanMorrisonLopo();
    testSingleStripStereoAndPartialIft();
    testTomhtDenseClutter200();
    testLapJvOptimalityAndMergedSharing();
    testStudentT6MolierePbKink();
    testPdafSpdAndBmaTotalVariance();

    std::cout << "[test_s232_daf_core] ALL GATE C3 UNIT TESTS PASSED!\n";
    return 0;
}

#endif // S232_BUILD_STANDALONE
