#ifndef S232_PB_DAF_CORE_H
#define S232_PB_DAF_CORE_H

// =============================================================================
// Stage 232 Module 2A: Pure Header-Only C++17 Eigen3 FP64 Physics Core
//   - Zero ROOT dependency, strict IEEE-754 FP64, single-thread safe
//   - Level-B exact SE(3) wafer-frame rigid perturbation (pivot (0, 0, -1860.15 mm))
//   - Non-paraxial 3D ray-wafer intersection + exact 1x7 Jacobian + 2D active P_active
//     (8-panel composite 8-point Gauss-Legendre, < 1e-13 accuracy across peak & tails!)
//   - Exact 7D Legendre-orthogonal thick-slab Pb-kink factorization (L_Pb = 100 mm)
//   - Hollow-annulus Empirical-Bayes local clutter density rho_hat_k
//   - 6-plane stereo-collapse Beam TOMHT (K=12) + runner-up dlnL_12
//   - Exact rectangular Jonker-Volgenant LAPJV with merged-strip (w >= 3) slot splitting
//   - TOMHT/LAPJV-seeded Rank-1 Sherman-Morrison LOPO 7D DAF (beta = 1/T convention!)
//     + Student-t_nu (nu = 6) Moliere Pb kink + exact Bar-Shalom PDAF spread-of-innovations
//     (exact gain K_k = covDaf * h^T / (vUnit + (1 - sumW)*hS), per-wafer innovation space!)
//   - Adaptive Partial-IFT (n_IFT = 1..6) Fisher gain, exact sequential H_1/H_0 Bayes factor
//     ln_BF_ift (including live-silicon miss penalties), BMA, & 7 orthogonal variables
//   - Exact M3 (greedy), M4 (TOMHT), M5 (LAPJV), M6 (DAF/PDAF), M7 (Partial-IFT BMA)
// =============================================================================

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace S232Daf {

// -----------------------------------------------------------------------------
// Physical & Geometric Constants (FASER Run-3, mm / rad / GeV units)
// -----------------------------------------------------------------------------
inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kTwoPi = 2.0 * kPi;
inline constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
inline constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934381868;

inline constexpr double kPivotZMm = -1860.15;       // Canonical IFT 6-DOF rigid pivot z_0 [mm]
inline constexpr double kZS1AnchorMm = 9.36;        // Station-1 L0 reference plane [mm]
inline constexpr double kZPbPlusMm = -1640.0;       // Downstream pre-Pb ACTS plane [mm]
inline constexpr double kZPbCenterMm = -1694.65;    // 100 mm Pb VetoRadiator center [mm]
inline constexpr double kZPbMinusMm = -1750.0;      // Upstream post-Pb plane [mm]
inline constexpr double kLPbMm = 100.0;             // Thick-slab Pb thickness [mm]
inline constexpr double kPbRadLenNom = 17.820;      // Normal-incidence Pb thickness in X_0
inline constexpr double kZVeto1Mm = -1779.65;       // Veto1 scintillator plane [mm]
inline constexpr double kV1RadLenNom = 0.116;       // Veto1 material in X_0
inline constexpr double kZVetoNuMm = -3112.0;       // VetoNu center z [mm]
inline constexpr double kZVeto2Mm = -1609.65;       // Veto2 center z [mm]
inline constexpr double kZTrigMm = -29.20;          // Trigger/Timing scintillator center z [mm] (TimingCalibration.cxx:1085-1086)

inline constexpr double kHighlandConstGeV = 0.0136; // 13.6 MeV in GeV
inline constexpr double kHighlandLogCoeff = 0.038;
inline constexpr double kStripPitchMm = 0.080;      // ATLAS SCT 80 um pitch [mm]
inline constexpr double kSigmaW1NomMm = 0.021;      // CR-calibrated single-strip resolution [mm]
inline constexpr double kSigmaW2NomMm = 0.017;      // CR-calibrated 2-strip doublet resolution [mm]
inline constexpr double kCMergeNom = 1.15;          // Merged cluster (w >= 3) inflation scale
inline constexpr double kPbMipDedxGeV = 0.190;      // Mean MIP energy loss in 100 mm Pb [GeV]
inline constexpr double kPbRadLossSlope = 0.00055;  // Radiative dE/E slope in 100 mm Pb

inline constexpr int kNumIftPlanes = 6;
inline constexpr int kMaxWafersPerPlane = 8;
inline constexpr int kBeamWidthDefault = 12;
inline constexpr double kBigCost = 1.0e9;

using Vec2d = Eigen::Matrix<double, 2, 1>;
using Vec3d = Eigen::Matrix<double, 3, 1>;
using Vec4d = Eigen::Matrix<double, 4, 1>;
using Vec5d = Eigen::Matrix<double, 5, 1>;
using Vec6d = Eigen::Matrix<double, 6, 1>;
using Vec7d = Eigen::Matrix<double, 7, 1>;
using RowVec7d = Eigen::Matrix<double, 1, 7>;
using RowVec6d = Eigen::Matrix<double, 1, 6>;
using Mat2d = Eigen::Matrix<double, 2, 2>;
using Mat3d = Eigen::Matrix<double, 3, 3>;
using Mat4d = Eigen::Matrix<double, 4, 4>;
using Mat5d = Eigen::Matrix<double, 5, 5>;
using Mat6d = Eigen::Matrix<double, 6, 6>;
using Mat7d = Eigen::Matrix<double, 7, 7>;

// -----------------------------------------------------------------------------
// Data Structures
// -----------------------------------------------------------------------------
struct WaferFrame {
    uint16_t waferHash{0};
    uint8_t layer{0};       // 0..2
    uint8_t side{0};        // 0..1
    uint8_t plane6{0};      // 2*layer + side in 0..5
    uint8_t phiMod{0};
    int8_t etaMod{0};
    Vec3d center{Vec3d::Zero()};
    Vec3d uHat{Vec3d(0.0, 1.0, 0.0)}; // Precision strip-normal unit vector
    Vec3d vHat{Vec3d(1.0, 0.0, 0.0)}; // Strip-length unit vector
    Vec3d nHat{Vec3d(0.0, 0.0, 1.0)}; // Wafer normal unit vector
    double halfWidthU{31.0};          // Active half-width along u [mm]
    double halfLengthV{32.0};         // Active half-length along v [mm]
    double pitchMm{kStripPitchMm};
};

struct IftCluster {
    uint64_t compactId{0};
    uint16_t waferHash{0};
    uint8_t plane6{0};      // 0..5
    uint16_t strip{0};
    uint8_t width{1};       // rdoList().size() >= 1
    uint16_t timeBin{0};
    double uLoc{0.0};       // Local precision coordinate [mm]
    int32_t waferIdx{-1};   // Resolved index in event wafer table
    int32_t truthBc{0};
    int32_t truthPdg{0};
    double truthPGeV{0.0};
};

struct Track3StInput {
    uint8_t rank{0};
    int8_t charge{0};
    double zPbRefMm{kZPbPlusMm};        // Reference z where pbState5/pbJac25/pbQpre are given
    Vec5d s1State5{Vec5d::Zero()};      // (x, y, tx, ty, q/p_GeV) at z_S1
    Mat5d s1Cov5{Mat5d::Identity()};    // Exact SPD 5x5 covariance at z_S1
    Vec5d pbState5{Vec5d::Zero()};      // ACTS backward-propagated state at zPbRefMm
    Mat5d pbJac5{Mat5d::Identity()};    // Exact 5x5 Dipole-0 Jacobian d(x_PbRef)/d(x_S1)
    Mat5d pbQpre5{Mat5d::Zero()};       // ACTS pre-Pb process noise covariance at zPbRefMm
    double rMaxS123{0.0};
    double chi2{0.0};
    double ndof{0.0};
    uint8_t nLayers{0};
    uint32_t hitSetS123{0u};
    bool valid{false};
};

struct EngineConfig {
    // Level-B 6-DOF perturbation (dx0, dy0, dz0 [mm], drx, dry, drz [rad]) around (0, 0, -1860.15)
    Vec6d alignDelta{Vec6d::Zero()};
    Mat6d alignCov6{Mat6d::Zero()};     // CR-measured 6x6 alignment covariance
    double pbX0Scale{1.0};              // Systematic multiplier on Pb radiation-length thickness
    double pbNu{6.0};                   // Student-t Moliere DOF (<= 0 or >= 1e5 -> Gaussian limit)
    double rhoScale{1.0};               // Systematic multiplier on local clutter density rho_hat_k
    double cMerge{kCMergeNom};          // Merged-cluster (w >= 3) sigma_cl scale
    double sigmaW1Mm{kSigmaW1NomMm};
    double sigmaW2Mm{kSigmaW2NomMm};
    double sigmaFloorMm{0.0};           // Optional per-plane alignment floor [mm]
    std::array<double, kNumIftPlanes> effTp{0.985, 0.985, 0.985, 0.985, 0.985, 0.985};
    double effShift{0.0};               // Systematic shift added to effTp (clamped to [0.05, 0.9999])
    double gateChi2{25.0};              // 5-sigma validation gate g^2
    double annulusRMinMm{0.25};         // Minimum hollow-annulus inner radius [mm]
    double annulusRMaxMm{10.0};         // Hollow-annulus outer radius [mm]
    double annulusAlpha0Mm{4.0};        // Empirical-Bayes prior length [mm]
    double rhoMinMmInv{1.0e-4};         // Lower clutter density floor [mm^-1]
    double dafTMin{1.0};                // Final DAF temperature T_min (beta = 1/T; 1.0 or 0.5)
    double bmaPriorPi0{0.93};           // Prior probability of true IFT attachment
    int beamWidth{kBeamWidthDefault};   // TOMHT beam width K
    bool enableMultiTrackLapJv{true};   // Enable global LAPJV when M >= 2
};

struct TrackDafResult {
    bool valid{false};

    // --- M3: Locked-3ST + 7D Greedy Nearest-Neighbor ---
    double m3Kappa{0.0};
    double m3SigmaKappa{0.0};
    uint8_t m3NHits{0};

    // --- M4: + 6-Plane Local-Clutter Beam TOMHT (K=12) ---
    double m4Kappa{0.0};
    double m4SigmaKappa{0.0};
    double m4Llr{0.0};
    uint8_t m4NHits{0};
    std::array<int32_t, kNumIftPlanes> m4HitIdx{-1, -1, -1, -1, -1, -1};

    // --- M5: + Multi-Track Jonker-Volgenant LAPJV + Merged-Strip Sharing ---
    double m5Kappa{0.0};
    double m5SigmaKappa{0.0};
    uint8_t m5NHits{0};
    std::array<int32_t, kNumIftPlanes> m5HitIdx{-1, -1, -1, -1, -1, -1};

    // --- M6: + LOPO 7D DAF + Student-t_nu Pb Kink + PDAF Spread Covariance ---
    Vec7d thetaDaf{Vec7d::Zero()};      // (x_S1, y_S1, tx_S1, ty_S1, kappa_S1, dtx_Pb, dty_Pb)
    Mat7d covDaf{Mat7d::Zero()};        // Pure DAF posterior covariance at T_min
    Mat7d covPdaf{Mat7d::Zero()};       // PDAF spread-of-innovations inflated covariance
    double m6Kappa{0.0};
    double m6SigmaKappaDaf{0.0};
    double m6SigmaKappaPdaf{0.0};
    double m6SigmaKappaSpread{0.0};
    double gammaPb{1.0};

    // --- M7: + Adaptive Partial-IFT Fisher Gain, BMA, & 7 Orthogonal Variables ---
    double m7KappaBma{0.0};
    double m7SigmaKappaBma{0.0};
    double deltaIKappa{0.0};            // 0.5 * ln(sigma_3st^2 / sigma_pdaf^2)
    double fInfo{0.0};                  // 1 - sigma_pdaf^2 / sigma_3st^2 = dI_lin / (I_3 + dI_lin)

    // All 7 Orthogonal IFT Consistency Variables:
    double chi2IntRed{0.0};             // (1a) Reduced internal B=0 straight-line chi2
    double pInt{1.0};                   // (1b) Internal straight-line p-value
    double ndofInt{0.0};                // (1c) Internal effective ndof
    double zKappaExact{0.0};            // (2)  Exact Hausman bending consistency pull
    double zNonbend{0.0};               // (3a) 4.3 m non-bending stereo x continuity pull
    uint8_t hasStereoNonbend{0};        // (3b) 1 iff >=1 +20mrad & >=1 -20mrad plane active
    double chi2KinkPb{0.0};             // (4)  2-DOF Pb scattering kink chi2
    double nEff{0.0};                   // (5a) Sum of DAF assignment weights across 6 planes
    double sumEffActive{0.0};           // (5b) Sum of eps_{k,eff} across 6 planes
    double fActive{0.0};                // (5c) nEff / sumEffActive
    double lnBfIft{0.0};                // (6a) Exact sequential H_1/H_0 log Bayes factor
    double pIft{0.0};                   // (6b) BMA posterior attachment probability
    double dlnL12{0.0};                 // (7a) TOMHT ambiguity margin LLR(H_1) - LLR(H_2)
    double fMerged{0.0};                // (7b) Fraction of N_eff from merged w >= 3 strips

    // Per-plane diagnostics
    std::array<double, kNumIftPlanes> pActive{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, kNumIftPlanes> epsEff{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, kNumIftPlanes> rhoHat{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, kNumIftPlanes> planeWeightSum{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<int32_t, kNumIftPlanes> bestClusterIdx{-1, -1, -1, -1, -1, -1};
    std::array<uint64_t, kNumIftPlanes> bestClusterId{0, 0, 0, 0, 0, 0};
    uint8_t nPlanesActive{0};           // Count of planes with sum_j p_{kj} > 0.25
    uint8_t nLayersActive{0};           // Count of double-sided layers (0..2) with weight > 0.25
    uint32_t hitSet4St{0u};             // Combined 24-bit hit set (bits 18..23 IFT [23-k] + bits 0..17 S1-3)

    // Reconstructed upstream 4ST BMA kinematics at z_IFT = -1860.15 mm & extrapolations
    int8_t chargeBma{0};
    double p0BmaGeV{0.0};
    double px0BmaGeV{0.0};
    double py0BmaGeV{0.0};
    double pz0BmaGeV{0.0};
    double xIftMm{0.0};
    double yIftMm{0.0};
    double zIftMm{kPivotZMm};
    double txIft{0.0};
    double tyIft{0.0};
    double xVnMm{0.0};
    double yVnMm{0.0};
    double xV1Mm{0.0};
    double yV1Mm{0.0};
    double xV2Mm{0.0};
    double yV2Mm{0.0};
    double xTrigMm{0.0};
    double yTrigMm{0.0};
    double rIftMm{0.0};
    double rVnMm{0.0};
    double thetaMrad{0.0};
};

// -----------------------------------------------------------------------------
// Utility Math: Unpack Upper Triangle, Safe Sigmoid, Chi2 Upper Tail p-value
// -----------------------------------------------------------------------------
inline Mat5d unpackSym5(const double tri15[15]) noexcept {
    Mat5d m = Mat5d::Zero();
    int idx = 0;
    for (int i = 0; i < 5; ++i) {
        for (int j = i; j < 5; ++j) {
            const double v = tri15[idx++];
            m(i, j) = v;
            m(j, i) = v;
        }
    }
    return m;
}

inline Mat5d unpackRowMajor5(const double mat25[25]) noexcept {
    Mat5d m;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            m(i, j) = mat25[5 * i + j];
        }
    }
    return m;
}

inline double safeSigmoid(double x) noexcept {
    if (x >= 0.0) {
        const double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(x);
    return z / (1.0 + z);
}

inline double normalCdf(double z) noexcept {
    return 0.5 * std::erfc(-z / kSqrt2);
}

inline double chi2GateProb1D(double gateChi2) noexcept {
    if (gateChi2 <= 0.0) return 0.0;
    return std::erf(std::sqrt(0.5 * gateChi2));
}

// Regularized upper incomplete gamma Q(a, x) for chi2 survival p-value P(chi2_k >= x)
inline double regularizedGammaQ(double a, double x) noexcept {
    if (!std::isfinite(a) || !std::isfinite(x) || a <= 0.0) return 1.0;
    if (x <= 0.0) return 1.0;
    const double lga = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a;
        double term = 1.0 / a;
        double sum = term;
        for (int iter = 0; iter < 200; ++iter) {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if (std::abs(term) <= std::abs(sum) * 1.0e-15) break;
        }
        const double p = sum * std::exp(-x + a * std::log(x) - lga);
        return std::clamp(1.0 - p, 0.0, 1.0);
    }
    constexpr double kTiny = 1.0e-30;
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 200; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < kTiny) d = kTiny;
        c = b + an / c;
        if (std::abs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) <= 1.0e-15) break;
    }
    const double q = std::exp(-x + a * std::log(x) - lga) * h;
    return std::clamp(q, 0.0, 1.0);
}

inline double chi2SurvivalPValue(double chi2, double ndof) noexcept {
    if (ndof <= 0.0) return 1.0;
    if (chi2 <= 0.0) return 1.0;
    return regularizedGammaQ(0.5 * ndof, 0.5 * chi2);
}

// -----------------------------------------------------------------------------
// 1. Exact Level-B SE(3) Wafer-Frame Rigid Perturbation (arch_plan §2.2)
//    G(alpha) = T(p0) * T(dx0, dy0, dz0) * Rz(drz) * Ry(dry) * Rx(drx) * T(-p0)
// -----------------------------------------------------------------------------
inline Mat3d rotationXYZ(double rx, double ry, double rz) noexcept {
    const double cx = std::cos(rx), sx = std::sin(rx);
    const double cy = std::cos(ry), sy = std::sin(ry);
    const double cz = std::cos(rz), sz = std::sin(rz);
    Mat3d Rx, Ry, Rz;
    Rx << 1.0, 0.0, 0.0,
          0.0, cx, -sx,
          0.0, sx,  cx;
    Ry <<  cy, 0.0, sy,
          0.0, 1.0, 0.0,
          -sy, 0.0, cy;
    Rz << cz, -sz, 0.0,
          sz,  cz, 0.0,
          0.0, 0.0, 1.0;
    return Rz * Ry * Rx;
}

inline WaferFrame applyLevelBPerturbation(const WaferFrame& base,
                                          const Vec6d& alpha,
                                          const Vec3d& pivot = Vec3d(0.0, 0.0, kPivotZMm)) noexcept {
    WaferFrame out = base;
    if (alpha.squaredNorm() == 0.0) return out;
    const Vec3d t(alpha[0], alpha[1], alpha[2]);
    const Mat3d R = rotationXYZ(alpha[3], alpha[4], alpha[5]);
    out.center = pivot + t + R * (base.center - pivot);
    out.uHat = (R * base.uHat).normalized();
    out.vHat = (R * base.vHat).normalized();
    out.nHat = (R * base.nHat).normalized();
    return out;
}

// -----------------------------------------------------------------------------
// 2. Thick-Slab Pb Highland-Lynch-Dahl Scattering & Exact Legendre Factorization
// -----------------------------------------------------------------------------
inline double pbMeanEnergyLossGeV(double pGeV) noexcept {
    const double pEff = std::max(std::abs(pGeV), 1.0);
    return kPbMipDedxGeV + kPbRadLossSlope * pEff;
}

inline double highlandTheta0Rad(double pGeV, double radLenNormal, double tx, double ty) noexcept {
    const double pEff = std::max(std::abs(pGeV), 0.5);
    const double secTheta = std::sqrt(1.0 + tx * tx + ty * ty);
    const double xi = std::max(radLenNormal * secTheta, 1.0e-6);
    const double logTerm = 1.0 + kHighlandLogCoeff * std::log(xi);
    return (kHighlandConstGeV / pEff) * std::sqrt(xi) * std::max(logTerm, 0.1);
}

// Exact non-paraxial angular covariance Q_theta in (tx, ty) (lit_review §2.2.2)
inline Mat2d computeScatteringQTheta(double pGeV, double radLenNormal, double tx, double ty) noexcept {
    const double th0 = highlandTheta0Rad(pGeV, radLenNormal, tx, ty);
    const double s2 = 1.0 + tx * tx + ty * ty;
    const double pref = th0 * th0 * s2;
    Mat2d q;
    q(0, 0) = pref * (1.0 + tx * tx);
    q(0, 1) = pref * (tx * ty);
    q(1, 0) = pref * (tx * ty);
    q(1, 1) = pref * (1.0 + ty * ty);
    return q;
}

struct ThickSlabLegendreCov {
    Mat2d covOmega;      // Cov(omega_Pb) = Q_theta
    Mat2d covEta;        // Cov(eta_Pb) = (L_Pb^2 / 12) * Q_theta
    Mat2d covOmegaEta;   // Cov(omega_Pb, eta_Pb) === 0 (Legendre orthogonality!)
    Mat2d covPosAtZ;     // Total position covariance at z_eval = (d^2 + L_Pb^2/12) * Q_theta
};

inline ThickSlabLegendreCov computeThickSlabPbLegendreCov(
    double L_mm, double zEvalMm, double zCenterMm, const Mat2d& qTheta) noexcept {
    ThickSlabLegendreCov out;
    const double d = zCenterMm - zEvalMm;
    const double slabLatVar = (L_mm * L_mm) / 12.0;
    out.covOmega = qTheta;
    out.covEta = slabLatVar * qTheta;
    out.covOmegaEta = Mat2d::Zero();
    out.covPosAtZ = (d * d + slabLatVar) * qTheta;
    return out;
}

// Strip-width adapted 1D cluster measurement resolution sigma_cl(w) [mm]
inline double clusterSigmaMm(uint8_t width, const EngineConfig& cfg) noexcept {
    if (width <= 1u) return cfg.sigmaW1Mm;
    if (width == 2u) return cfg.sigmaW2Mm;
    return cfg.cMerge * (static_cast<double>(width) * kStripPitchMm / std::sqrt(12.0));
}

// -----------------------------------------------------------------------------
// 3. Exact Non-Paraxial 3D Ray-Wafer Intersection + 1x7 & 1x6 Analytic Jacobians
// -----------------------------------------------------------------------------
struct LinearizedPbTransport {
    Vec5d xS1Ref{Vec5d::Zero()};        // Reference 3ST state at z_S1
    Vec5d xPbCenterRef{Vec5d::Zero()};  // Reference state drifted to z_PbCenter
    Mat5d jacS1ToPbCenter{Mat5d::Identity()};
    Mat5d qPrePbCenter{Mat5d::Zero()};  // Pre-Pb process noise drifted to z_PbCenter
    Mat2d qThetaPb{Mat2d::Identity()};  // 2x2 Pb scattering angular covariance
    Mat2d qThetaPbInv{Mat2d::Identity()};
    Mat2d qThetaV1{Mat2d::Zero()};      // 2x2 Veto1 thin-scatterer angular covariance
    double pPbMidGeV{100.0};
};

inline Mat5d makeDriftMatrix5(double dzMm) noexcept {
    Mat5d F = Mat5d::Identity();
    F(0, 2) = dzMm;
    F(1, 3) = dzMm;
    return F;
}

inline LinearizedPbTransport buildPbTransport(const Track3StInput& trk,
                                              const EngineConfig& cfg) noexcept {
    LinearizedPbTransport lt;
    lt.xS1Ref = trk.s1State5;
    const double dzToCenter = kZPbCenterMm - trk.zPbRefMm;
    const Mat5d Fdrift = makeDriftMatrix5(dzToCenter);
    lt.xPbCenterRef = Fdrift * trk.pbState5;
    lt.jacS1ToPbCenter = Fdrift * trk.pbJac5;
    lt.qPrePbCenter = Fdrift * trk.pbQpre5 * Fdrift.transpose();

    const double qopPb = lt.xPbCenterRef[4];
    const double pPre = (std::abs(qopPb) > 1.0e-9) ? (1.0 / std::abs(qopPb)) : 1.0e4;
    lt.pPbMidGeV = pPre + 0.5 * pbMeanEnergyLossGeV(pPre);
    const double tx = lt.xPbCenterRef[2];
    const double ty = lt.xPbCenterRef[3];

    lt.qThetaPb = computeScatteringQTheta(
        lt.pPbMidGeV, kPbRadLenNom * std::max(cfg.pbX0Scale, 1.0e-3), tx, ty);
    lt.qThetaPbInv = lt.qThetaPb.inverse();
    lt.qThetaV1 = computeScatteringQTheta(
        pPre + pbMeanEnergyLossGeV(pPre), kV1RadLenNom, tx, ty);
    return lt;
}

// Compute ray origin at z_PbCenter and IFT straight-line direction (tx_IFT, ty_IFT, 1)
inline void evalIftRayFromTheta(const LinearizedPbTransport& lt,
                                const Vec7d& theta,
                                Vec3d& rPbOut,
                                Vec3d& tIftOut) noexcept {
    const Vec5d dx1 = theta.head<5>() - lt.xS1Ref;
    const Vec5d xPb = lt.xPbCenterRef + lt.jacS1ToPbCenter * dx1;
    rPbOut = Vec3d(xPb[0], xPb[1], kZPbCenterMm);
    tIftOut = Vec3d(xPb[2] + theta[5], xPb[3] + theta[6], 1.0);
}

struct WaferIntersection {
    bool ok{false};
    double zStar{0.0};
    double sParam{0.0};         // zStar - z_PbCenter
    Vec3d rStar{Vec3d::Zero()};
    double uPred{0.0};
    double vPred{0.0};
    Vec3d aU{Vec3d::Zero()};    // Oblique projection vector for u
    Vec3d aV{Vec3d::Zero()};    // Oblique projection vector for v
    RowVec7d hU{RowVec7d::Zero()};  // Exact du_pred / dTheta (1x7)
    RowVec7d hV{RowVec7d::Zero()};  // Exact dv_pred / dTheta (1x7)
    RowVec6d jAlphaU{RowVec6d::Zero()}; // Exact du_pred / dalpha (1x6, Level-B align Jacobian)
};

inline WaferIntersection intersectWafer(const LinearizedPbTransport& lt,
                                        const Vec7d& theta,
                                        const WaferFrame& wf,
                                        const Vec3d& alignPivot = Vec3d(0.0, 0.0, kPivotZMm)) noexcept {
    WaferIntersection wi;
    Vec3d rPb, tIft;
    evalIftRayFromTheta(lt, theta, rPb, tIft);

    const double denom = tIft.dot(wf.nHat);
    if (!std::isfinite(denom) || std::abs(denom) < 1.0e-9) {
        return wi;
    }
    const double s = (wf.center - rPb).dot(wf.nHat) / denom;
    if (!std::isfinite(s)) return wi;

    wi.ok = true;
    wi.sParam = s;
    wi.zStar = kZPbCenterMm + s;
    wi.rStar = rPb + s * tIft;
    const Vec3d rel = wi.rStar - wf.center;
    wi.uPred = rel.dot(wf.uHat);
    wi.vPred = rel.dot(wf.vHat);

    const double tDotU = tIft.dot(wf.uHat);
    const double tDotV = tIft.dot(wf.vHat);
    wi.aU = wf.uHat - (tDotU / denom) * wf.nHat;
    wi.aV = wf.vHat - (tDotV / denom) * wf.nHat;

    Eigen::Matrix<double, 1, 4> gU4, gV4;
    gU4 << wi.aU[0], wi.aU[1], s * wi.aU[0], s * wi.aU[1];
    gV4 << wi.aV[0], wi.aV[1], s * wi.aV[0], s * wi.aV[1];

    wi.hU.head<5>() = gU4 * lt.jacS1ToPbCenter.topRows<4>();
    wi.hU[5] = s * wi.aU[0];
    wi.hU[6] = s * wi.aU[1];

    wi.hV.head<5>() = gV4 * lt.jacS1ToPbCenter.topRows<4>();
    wi.hV[5] = s * wi.aV[0];
    wi.hV[6] = s * wi.aV[1];

    // Exact Level-B 1x6 alignment Jacobian jAlphaU = du_pred / dalpha
    const Vec3d wU = -wi.aU;
    const Vec3d qRot = (wi.rStar - alignPivot).cross(wU);
    wi.jAlphaU << wU[0], wU[1], wU[2], qRot[0], qRot[1], qRot[2];

    return wi;
}

// Total measurement variance V_{kj} including width, CR align cov, thick-slab eta_Pb, V1, Q_pre
inline double computeMeasurementVariance(const WaferIntersection& wi,
                                         const LinearizedPbTransport& lt,
                                         uint8_t clusterWidth,
                                         const EngineConfig& cfg) noexcept {
    const double sCl = clusterSigmaMm(clusterWidth, cfg);
    double var = sCl * sCl + cfg.sigmaFloorMm * cfg.sigmaFloorMm;

    const double vAlign = (wi.jAlphaU * cfg.alignCov6 * wi.jAlphaU.transpose())(0, 0);
    if (std::isfinite(vAlign) && vAlign > 0.0) var += vAlign;

    // Thick-slab Pb orthogonal lateral scattering noise: (L_Pb^2 / 12) * Q_theta
    const Vec2d aPerp(wi.aU[0], wi.aU[1]);
    const double vSlab = ((kLPbMm * kLPbMm) / 12.0) * (aPerp.transpose() * lt.qThetaPb * aPerp)(0, 0);
    if (std::isfinite(vSlab) && vSlab > 0.0) var += vSlab;

    // Veto1 thin-scatterer noise (only when wafer is upstream of Veto1)
    if (wi.zStar < kZVeto1Mm) {
        const double dV1 = kZVeto1Mm - wi.zStar;
        const double vV1 = (dV1 * dV1) * (aPerp.transpose() * lt.qThetaV1 * aPerp)(0, 0);
        if (std::isfinite(vV1) && vV1 > 0.0) var += vV1;
    }

    // Pre-Pb ACTS process noise (Trigger + V2 + air) projected onto wafer
    Eigen::Matrix<double, 1, 4> gU4;
    gU4 << wi.aU[0], wi.aU[1], wi.sParam * wi.aU[0], wi.sParam * wi.aU[1];
    const double vPre = (gU4 * lt.qPrePbCenter.topLeftCorner<4, 4>() * gU4.transpose())(0, 0);
    if (std::isfinite(vPre) && vPre > 0.0) var += vPre;

    return std::max(var, 1.0e-8);
}

// -----------------------------------------------------------------------------
// 4. Exact 2D Correlated Gaussian Active-Silicon Coverage Probability P_active,k
//    Uses 8-panel composite 8-point Gauss-Legendre over [-6.5, +6.5] (accuracy < 1e-13!)
// -----------------------------------------------------------------------------
inline double bivariateNormalRectProb(double muU, double muV,
                                      double varU, double varV, double covUV,
                                      double halfW, double halfL) noexcept {
    const double sigU = std::sqrt(std::max(varU, 1.0e-12));
    const double sigV = std::sqrt(std::max(varV, 1.0e-12));
    const double rho = std::clamp(covUV / (sigU * sigV), -0.9999, 0.9999);

    const double aV = (-halfL - muV) / sigV;
    const double bV = (halfL - muV) / sigV;
    const double lo = std::max(aV, -6.5);
    const double hi = std::min(bV, 6.5);
    if (hi <= lo) return 0.0;

    // Fast exact closed-form path when correlation is negligible (|rho| < 1e-12)
    if (std::abs(rho) < 1.0e-12) {
        const double pV = normalCdf(bV) - normalCdf(aV);
        const double pU = normalCdf((halfW - muU) / sigU) - normalCdf((-halfW - muU) / sigU);
        return std::clamp(pU * pV, 0.0, 1.0);
    }

    // 8-point Gauss-Legendre nodes/weights on [-1, 1]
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
    // Symmetric composite panel breakpoints resolving the central Gaussian peak & tails
    static constexpr double kPanels[9] = {
        -6.5, -3.5, -2.0, -1.0, 0.0, 1.0, 2.0, 3.5, 6.5
    };

    const double condSigU = sigU * std::sqrt(std::max(1.0 - rho * rho, 1.0e-12));
    double totalProb = 0.0;
    for (int p = 0; p < 8; ++p) {
        const double pLo = std::max(lo, kPanels[p]);
        const double pHi = std::min(hi, kPanels[p + 1]);
        if (pHi <= pLo) continue;
        const double mid = 0.5 * (pLo + pHi);
        const double half = 0.5 * (pHi - pLo);
        double panelSum = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double zv = mid + half * kNodes[i];
            const double phiV = kInvSqrt2Pi * std::exp(-0.5 * zv * zv);
            const double condMuU = muU + rho * sigU * zv;
            const double pU = normalCdf((halfW - condMuU) / condSigU) -
                              normalCdf((-halfW - condMuU) / condSigU);
            panelSum += kWeights[i] * phiV * pU;
        }
        totalProb += half * panelSum;
    }
    return std::clamp(totalProb, 0.0, 1.0);
}

inline double computePlaneActiveCoverage(const LinearizedPbTransport& lt,
                                         const Vec7d& theta,
                                         const Mat7d& cov7,
                                         const std::vector<WaferFrame>& wafers,
                                         const std::vector<int>& planeWaferIndices,
                                         int& bestWaferIdxOut) noexcept {
    double sumProb = 0.0;
    double bestProb = -1.0;
    bestWaferIdxOut = -1;
    for (int wIdx : planeWaferIndices) {
        const WaferFrame& wf = wafers[static_cast<size_t>(wIdx)];
        const WaferIntersection wi = intersectWafer(lt, theta, wf);
        if (!wi.ok) continue;
        const double varU = (wi.hU * cov7 * wi.hU.transpose())(0, 0);
        const double varV = (wi.hV * cov7 * wi.hV.transpose())(0, 0);
        const double covUV = (wi.hU * cov7 * wi.hV.transpose())(0, 0);
        const double prob = bivariateNormalRectProb(
            wi.uPred, wi.vPred, varU, varV, covUV, wf.halfWidthU, wf.halfLengthV);
        sumProb += prob;
        if (prob > bestProb) {
            bestProb = prob;
            bestWaferIdxOut = wIdx;
        }
    }
    return std::clamp(sumProb, 0.0, 1.0);
}

// -----------------------------------------------------------------------------
// 5. Hollow-Annulus Empirical-Bayes Local Clutter Density rho_hat_k
// -----------------------------------------------------------------------------
inline double estimateHollowAnnulusClutter(const LinearizedPbTransport& lt,
                                           const Vec7d& theta0,
                                           const Mat7d& cov0,
                                           const std::vector<WaferFrame>& wafers,
                                           const std::vector<int>& planeWaferIndices,
                                           int primaryWaferIdx,
                                           const std::vector<IftCluster>& clusters,
                                           const std::vector<int>& planeClusterIndices,
                                           const EngineConfig& cfg) noexcept {
    if (primaryWaferIdx < 0 || planeWaferIndices.empty()) {
        return cfg.rhoMinMmInv;
    }
    const WaferFrame& pwf = wafers[static_cast<size_t>(primaryWaferIdx)];
    const WaferIntersection pwi = intersectWafer(lt, theta0, pwf);
    if (!pwi.ok) return cfg.rhoMinMmInv;

    const double sPred0 = (pwi.hU * cov0 * pwi.hU.transpose())(0, 0) +
                          computeMeasurementVariance(pwi, lt, 1u, cfg);
    const double rOut = cfg.annulusRMaxMm;
    const double rIn = std::min(std::max(3.0 * std::sqrt(std::max(sPred0, 1.0e-8)), cfg.annulusRMinMm),
                                0.5 * rOut);

    double lengthA = 0.0;
    int nAnnulus = 0;
    int nPrimaryWafer = 0;

    for (int cIdx : planeClusterIndices) {
        if (clusters[static_cast<size_t>(cIdx)].waferIdx == primaryWaferIdx) {
            ++nPrimaryWafer;
        }
    }
    const double rhoWafer = static_cast<double>(std::max(0, nPrimaryWafer - 1)) /
                            std::max(2.0 * pwf.halfWidthU, 1.0);

    for (int wIdx : planeWaferIndices) {
        const WaferFrame& wf = wafers[static_cast<size_t>(wIdx)];
        const WaferIntersection wi = intersectWafer(lt, theta0, wf);
        if (!wi.ok) continue;
        const double sigV = std::sqrt(std::max((wi.hV * cov0 * wi.hV.transpose())(0, 0), 1.0e-8));
        if (std::abs(wi.vPred) > wf.halfLengthV + 3.5 * sigV) continue;

        const double lo1 = std::max(-wf.halfWidthU, wi.uPred - rOut);
        const double hi1 = std::min(wf.halfWidthU, wi.uPred - rIn);
        const double lo2 = std::max(-wf.halfWidthU, wi.uPred + rIn);
        const double hi2 = std::min(wf.halfWidthU, wi.uPred + rOut);
        const double lenW = std::max(0.0, hi1 - lo1) + std::max(0.0, hi2 - lo2);
        if (lenW <= 0.0) continue;
        lengthA += lenW;

        for (int cIdx : planeClusterIndices) {
            const IftCluster& cl = clusters[static_cast<size_t>(cIdx)];
            if (cl.waferIdx != wIdx) continue;
            const double du = std::abs(cl.uLoc - wi.uPred);
            if (du > rIn && du <= rOut) {
                ++nAnnulus;
            }
        }
    }

    const double rawRho = (static_cast<double>(nAnnulus) + cfg.annulusAlpha0Mm * rhoWafer) /
                          (lengthA + cfg.annulusAlpha0Mm);
    return std::max(cfg.rhoScale * rawRho, cfg.rhoMinMmInv);
}

// -----------------------------------------------------------------------------
// 6. Exact Rectangular Jonker-Volgenant LAPJV (Shortest Augmenting Paths, O(M^2 N))
// -----------------------------------------------------------------------------
inline std::vector<int> solveLapJv(const std::vector<std::vector<double>>& cost) {
    const int nRows = static_cast<int>(cost.size());
    if (nRows == 0) return {};
    const int nCols = static_cast<int>(cost[0].size());
    if (nCols < nRows) return std::vector<int>(static_cast<size_t>(nRows), -1);

    std::vector<double> u(static_cast<size_t>(nRows + 1), 0.0);
    std::vector<double> v(static_cast<size_t>(nCols + 1), 0.0);
    std::vector<int> p(static_cast<size_t>(nCols + 1), 0);
    std::vector<int> way(static_cast<size_t>(nCols + 1), 0);

    for (int i = 1; i <= nRows; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(static_cast<size_t>(nCols + 1),
                                 std::numeric_limits<double>::infinity());
        std::vector<uint8_t> used(static_cast<size_t>(nCols + 1), 0u);
        do {
            used[static_cast<size_t>(j0)] = 1u;
            const int i0 = p[static_cast<size_t>(j0)];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            const auto& rowCost = cost[static_cast<size_t>(i0 - 1)];
            for (int j = 1; j <= nCols; ++j) {
                if (used[static_cast<size_t>(j)]) continue;
                const double cur = rowCost[static_cast<size_t>(j - 1)] -
                                   u[static_cast<size_t>(i0)] - v[static_cast<size_t>(j)];
                if (cur < minv[static_cast<size_t>(j)]) {
                    minv[static_cast<size_t>(j)] = cur;
                    way[static_cast<size_t>(j)] = j0;
                }
                if (minv[static_cast<size_t>(j)] < delta) {
                    delta = minv[static_cast<size_t>(j)];
                    j1 = j;
                }
            }
            for (int j = 0; j <= nCols; ++j) {
                if (used[static_cast<size_t>(j)]) {
                    u[static_cast<size_t>(p[static_cast<size_t>(j)])] += delta;
                    v[static_cast<size_t>(j)] -= delta;
                } else {
                    minv[static_cast<size_t>(j)] -= delta;
                }
            }
            j0 = j1;
        } while (p[static_cast<size_t>(j0)] != 0);

        do {
            const int j1 = way[static_cast<size_t>(j0)];
            p[static_cast<size_t>(j0)] = p[static_cast<size_t>(j1)];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> colForRow(static_cast<size_t>(nRows), -1);
    for (int j = 1; j <= nCols; ++j) {
        if (p[static_cast<size_t>(j)] > 0) {
            colForRow[static_cast<size_t>(p[static_cast<size_t>(j)] - 1)] = j - 1;
        }
    }
    return colForRow;
}

inline int clusterSlotCount(uint8_t width) noexcept {
    if (width <= 2u) return 1;
    return std::min(2, static_cast<int>((width + 1u) / 2u));
}

// -----------------------------------------------------------------------------
// 7. Exact Joseph-Form Rank-1 7D Kalman Update & Prior Builder
// -----------------------------------------------------------------------------
inline void josephRank1Update(Vec7d& theta, Mat7d& cov,
                              const RowVec7d& h, double innov,
                              double measVar, double S) noexcept {
    const Vec7d K = (cov * h.transpose()) / S;
    theta += K * innov;
    const Mat7d IminusKH = Mat7d::Identity() - K * h;
    cov = IminusKH * cov * IminusKH.transpose() + measVar * (K * K.transpose());
    cov = 0.5 * (cov + cov.transpose());
}

inline Mat7d buildPriorCov7(const Track3StInput& trk,
                            const LinearizedPbTransport& lt) noexcept {
    Mat7d cov0 = Mat7d::Zero();
    cov0.topLeftCorner<5, 5>() = 0.5 * (trk.s1Cov5 + trk.s1Cov5.transpose());
    cov0.bottomRightCorner<2, 2>() = lt.qThetaPb;
    return cov0;
}

inline bool invertSpd5(const Mat5d& m, Mat5d& invOut) noexcept {
    Mat5d sym = 0.5 * (m + m.transpose());
    Eigen::LLT<Mat5d> llt(sym);
    if (llt.info() == Eigen::Success) {
        invOut = llt.solve(Mat5d::Identity());
        return true;
    }
    for (double eps : {1.0e-12, 1.0e-10, 1.0e-8}) {
        Eigen::LLT<Mat5d> lltReg(sym + eps * Mat5d::Identity());
        if (lltReg.info() == Eigen::Success) {
            invOut = lltReg.solve(Mat5d::Identity());
            return true;
        }
    }
    return false;
}

inline bool invertSpd7(const Mat7d& m, Mat7d& invOut) noexcept {
    Mat7d sym = 0.5 * (m + m.transpose());
    Eigen::LLT<Mat7d> llt(sym);
    if (llt.info() == Eigen::Success) {
        invOut = llt.solve(Mat7d::Identity());
        return true;
    }
    for (double eps : {1.0e-12, 1.0e-10, 1.0e-8}) {
        Eigen::LLT<Mat7d> lltReg(sym + eps * Mat7d::Identity());
        if (lltReg.info() == Eigen::Success) {
            invOut = lltReg.solve(Mat7d::Identity());
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// 8. Exact Sherman-Morrison Leave-One-Plane-Out (LOPO) 7D Predictor
// -----------------------------------------------------------------------------
struct LopoPrediction {
    double uPredLopo{0.0};
    double varPredLopo{0.0};
};

inline LopoPrediction computeShermanMorrisonLopo(const Vec7d& thetaPost,
                                                 const Mat7d& covPost,
                                                 const RowVec7d& hPlane,
                                                 double uPostPlane,
                                                 double qPlane,
                                                 double uEffPlane) noexcept {
    LopoPrediction out;
    const double hS = std::max((hPlane * covPost * hPlane.transpose())(0, 0), 0.0);
    if (qPlane <= 1.0e-15 || hS <= 1.0e-18) {
        out.uPredLopo = uPostPlane;
        out.varPredLopo = hS;
        return out;
    }
    const double denom = std::max(1.0 - qPlane * hS, 1.0e-12);
    out.varPredLopo = hS / denom;
    out.uPredLopo = (uPostPlane - qPlane * hS * uEffPlane) / denom;
    (void)thetaPost;
    return out;
}

// -----------------------------------------------------------------------------
// 9. Internal Helper Structures for Event-Level Multi-Track Solver
// -----------------------------------------------------------------------------
namespace detail {

struct TomhtBranch {
    Vec7d theta{Vec7d::Zero()};
    Mat7d cov{Mat7d::Zero()};
    double llr{0.0};
    std::array<int32_t, kNumIftPlanes> hitIdx{-1, -1, -1, -1, -1, -1};
    uint8_t nHits{0};
};

struct TrackPrep {
    bool valid{false};
    LinearizedPbTransport lt;
    Vec7d theta0{Vec7d::Zero()};
    Mat7d cov0{Mat7d::Zero()};
    Mat5d s1Cov5Inv{Mat5d::Identity()};
    std::array<double, kNumIftPlanes> pActive{};
    std::array<double, kNumIftPlanes> epsEff{};
    std::array<double, kNumIftPlanes> rhoHat{};
    std::array<int, kNumIftPlanes> primaryWaferIdx{-1, -1, -1, -1, -1, -1};
    double llrAllMiss{0.0};
    TomhtBranch greedyBest;
    TomhtBranch tomhtBest;
    double dlnL12{0.0};
    std::array<int32_t, kNumIftPlanes> lapjvHitIdx{-1, -1, -1, -1, -1, -1};
    Vec7d lapjvTheta{Vec7d::Zero()};
    Mat7d lapjvCov{Mat7d::Zero()};
    uint8_t lapjvNHits{0};
};

inline int countSharedClusters(const std::array<int32_t, kNumIftPlanes>& a,
                               const std::array<int32_t, kNumIftPlanes>& b) noexcept {
    int shared = 0;
    for (int k = 0; k < kNumIftPlanes; ++k) {
        if (a[k] >= 0 && a[k] == b[k]) ++shared;
    }
    return shared;
}

inline void runGreedyAndTomhtForTrack(const Track3StInput& /*trk*/,
                                      TrackPrep& prep,
                                      const std::vector<WaferFrame>& wafers,
                                      const std::vector<IftCluster>& clusters,
                                      const std::array<std::vector<int>, kNumIftPlanes>& planeClusters,
                                      const EngineConfig& cfg) {
    const double pg = chi2GateProb1D(cfg.gateChi2);

    // --- M3: Locked-3ST + 7D Greedy Nearest-Neighbor (k = 5 -> 0) ---
    {
        TomhtBranch br;
        br.theta = prep.theta0;
        br.cov = prep.cov0;
        br.llr = 0.0;
        for (int k = kNumIftPlanes - 1; k >= 0; --k) {
            int bestC = -1;
            double bestD2 = cfg.gateChi2;
            WaferIntersection bestWi;
            double bestVar = 1.0;
            double bestS = 1.0;
            for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
                const IftCluster& cl = clusters[static_cast<size_t>(cIdx)];
                if (cl.waferIdx < 0) continue;
                const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
                const WaferIntersection wi = intersectWafer(prep.lt, br.theta, wf);
                if (!wi.ok) continue;
                const double sigV = std::sqrt(std::max((wi.hV * br.cov * wi.hV.transpose())(0, 0), 1.0e-8));
                const double sigU = std::sqrt(std::max((wi.hU * br.cov * wi.hU.transpose())(0, 0), 1.0e-8));
                if (std::abs(wi.vPred) > wf.halfLengthV + 3.5 * sigV) continue;
                if (std::abs(wi.uPred) > wf.halfWidthU + 3.5 * sigU) continue;
                const double var = computeMeasurementVariance(wi, prep.lt, cl.width, cfg);
                const double S = var + (wi.hU * br.cov * wi.hU.transpose())(0, 0);
                if (S <= 1.0e-12) continue;
                const double r = cl.uLoc - wi.uPred;
                const double d2 = (r * r) / S;
                if (d2 <= bestD2) {
                    bestD2 = d2;
                    bestC = cIdx;
                    bestWi = wi;
                    bestVar = var;
                    bestS = S;
                }
            }
            if (bestC >= 0) {
                const double r = clusters[static_cast<size_t>(bestC)].uLoc - bestWi.uPred;
                josephRank1Update(br.theta, br.cov, bestWi.hU, r, bestVar, bestS);
                br.hitIdx[static_cast<size_t>(k)] = bestC;
                ++br.nHits;
            }
        }
        prep.greedyBest = br;
    }

    // --- M4: 6-Plane Stereo-Collapse Beam TOMHT (K = cfg.beamWidth) ---
    std::vector<TomhtBranch> beam;
    beam.reserve(static_cast<size_t>(cfg.beamWidth * 4));
    {
        TomhtBranch root;
        root.theta = prep.theta0;
        root.cov = prep.cov0;
        root.llr = 0.0;
        beam.push_back(root);
    }

    for (int k = kNumIftPlanes - 1; k >= 0; --k) {
        const double epsK = prep.epsEff[static_cast<size_t>(k)];
        const double rhoK = prep.rhoHat[static_cast<size_t>(k)];
        const double missPenalty = std::log(std::max(1.0 - epsK * pg, 1.0e-9));

        std::vector<TomhtBranch> nextBeam;
        nextBeam.reserve(beam.size() * 6);

        for (const auto& br : beam) {
            TomhtBranch missBr = br;
            missBr.llr += missPenalty;
            nextBeam.push_back(missBr);

            for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
                const IftCluster& cl = clusters[static_cast<size_t>(cIdx)];
                if (cl.waferIdx < 0) continue;
                const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
                const WaferIntersection wi = intersectWafer(prep.lt, br.theta, wf);
                if (!wi.ok) continue;
                const double varU = std::max((wi.hU * br.cov * wi.hU.transpose())(0, 0), 0.0);
                const double varV = std::max((wi.hV * br.cov * wi.hV.transpose())(0, 0), 0.0);
                if (std::abs(wi.vPred) > wf.halfLengthV + 3.5 * std::sqrt(varV + 1.0e-8)) continue;
                if (std::abs(wi.uPred) > wf.halfWidthU + 3.5 * std::sqrt(varU + 1.0e-8)) continue;

                const double var = computeMeasurementVariance(wi, prep.lt, cl.width, cfg);
                const double S = var + varU;
                if (S <= 1.0e-12) continue;
                const double r = cl.uLoc - wi.uPred;
                const double d2 = (r * r) / S;
                if (d2 > cfg.gateChi2) continue;

                const double dL = std::log(std::max(epsK, 1.0e-9) /
                                           (rhoK * std::sqrt(kTwoPi * S))) -
                                  0.5 * d2;

                TomhtBranch child = br;
                josephRank1Update(child.theta, child.cov, wi.hU, r, var, S);
                child.llr += dL;
                child.hitIdx[static_cast<size_t>(k)] = cIdx;
                ++child.nHits;
                nextBeam.push_back(child);
            }
        }

        std::sort(nextBeam.begin(), nextBeam.end(),
                  [](const TomhtBranch& a, const TomhtBranch& b) {
                      return a.llr > b.llr;
                  });
        if (static_cast<int>(nextBeam.size()) > cfg.beamWidth) {
            nextBeam.resize(static_cast<size_t>(cfg.beamWidth));
        }
        beam = std::move(nextBeam);
    }

    prep.tomhtBest = beam.front();

    double runnerUpLlr = prep.llrAllMiss;
    bool foundDistinct = false;
    for (size_t i = 1; i < beam.size(); ++i) {
        if (countSharedClusters(prep.tomhtBest.hitIdx, beam[i].hitIdx) <= 2) {
            runnerUpLlr = beam[i].llr;
            foundDistinct = true;
            break;
        }
    }
    if (!foundDistinct && prep.tomhtBest.nHits == 0) {
        runnerUpLlr = prep.tomhtBest.llr;
    }
    prep.dlnL12 = prep.tomhtBest.llr - runnerUpLlr;
}

inline void runMultiTrackLapJv(std::vector<TrackPrep>& preps,
                               const std::vector<WaferFrame>& wafers,
                               const std::vector<IftCluster>& clusters,
                               const std::array<std::vector<int>, kNumIftPlanes>& planeClusters,
                               const EngineConfig& cfg) {
    std::vector<size_t> activeTracks;
    for (size_t t = 0; t < preps.size(); ++t) {
        if (preps[t].valid) {
            activeTracks.push_back(t);
            preps[t].lapjvTheta = preps[t].theta0;
            preps[t].lapjvCov = preps[t].cov0;
            preps[t].lapjvHitIdx.fill(-1);
            preps[t].lapjvNHits = 0;
        }
    }
    const size_t M = activeTracks.size();
    if (M == 0) return;

    if (M == 1 || !cfg.enableMultiTrackLapJv) {
        for (size_t t : activeTracks) {
            preps[t].lapjvHitIdx = preps[t].tomhtBest.hitIdx;
            preps[t].lapjvTheta = preps[t].tomhtBest.theta;
            preps[t].lapjvCov = preps[t].tomhtBest.cov;
            preps[t].lapjvNHits = preps[t].tomhtBest.nHits;
        }
        return;
    }

    bool anyConflict = false;
    for (int k = 0; k < kNumIftPlanes && !anyConflict; ++k) {
        std::vector<std::pair<int32_t, int>> counts;
        for (size_t t : activeTracks) {
            const int32_t cIdx = preps[t].tomhtBest.hitIdx[static_cast<size_t>(k)];
            if (cIdx < 0) continue;
            bool found = false;
            for (auto& kv : counts) {
                if (kv.first == cIdx) {
                    ++kv.second;
                    found = true;
                    break;
                }
            }
            if (!found) counts.emplace_back(cIdx, 1);
        }
        for (const auto& kv : counts) {
            const int cap = clusterSlotCount(clusters[static_cast<size_t>(kv.first)].width);
            if (kv.second > cap) {
                anyConflict = true;
                break;
            }
        }
    }

    if (!anyConflict) {
        for (size_t t : activeTracks) {
            preps[t].lapjvHitIdx = preps[t].tomhtBest.hitIdx;
            preps[t].lapjvTheta = preps[t].tomhtBest.theta;
            preps[t].lapjvCov = preps[t].tomhtBest.cov;
            preps[t].lapjvNHits = preps[t].tomhtBest.nHits;
        }
        return;
    }

    const double pg = chi2GateProb1D(cfg.gateChi2);
    for (int k = kNumIftPlanes - 1; k >= 0; --k) {
        std::vector<int32_t> slotClusterIdx;
        for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
            const IftCluster& cl = clusters[static_cast<size_t>(cIdx)];
            if (cl.waferIdx < 0) continue;
            const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
            bool anyPass = false;
            for (size_t t : activeTracks) {
                const auto& pr = preps[t];
                const WaferIntersection wi = intersectWafer(pr.lt, pr.lapjvTheta, wf);
                if (!wi.ok) continue;
                const double varU = std::max((wi.hU * pr.lapjvCov * wi.hU.transpose())(0, 0), 0.0);
                const double varV = std::max((wi.hV * pr.lapjvCov * wi.hV.transpose())(0, 0), 0.0);
                if (std::abs(wi.vPred) > wf.halfLengthV + 3.5 * std::sqrt(varV + 1.0e-8)) continue;
                if (std::abs(wi.uPred) > wf.halfWidthU + 3.5 * std::sqrt(varU + 1.0e-8)) continue;
                const double var = computeMeasurementVariance(wi, pr.lt, cl.width, cfg);
                const double S = var + varU;
                const double r = cl.uLoc - wi.uPred;
                if (S > 1.0e-12 && (r * r) / S <= cfg.gateChi2) {
                    anyPass = true;
                    break;
                }
            }
            if (anyPass) {
                const int nSlots = clusterSlotCount(cl.width);
                for (int s = 0; s < nSlots; ++s) {
                    slotClusterIdx.push_back(cIdx);
                }
            }
        }

        const size_t nRealSlots = slotClusterIdx.size();
        const size_t nCols = nRealSlots + M;
        std::vector<std::vector<double>> cost(M, std::vector<double>(nCols, kBigCost));

        for (size_t row = 0; row < M; ++row) {
            const auto& pr = preps[activeTracks[row]];
            const double epsK = pr.epsEff[static_cast<size_t>(k)];
            const double rhoK = pr.rhoHat[static_cast<size_t>(k)];
            cost[row][nRealSlots + row] = -std::log(std::max(1.0 - epsK * pg, 1.0e-9));

            for (size_t col = 0; col < nRealSlots; ++col) {
                const int32_t cIdx = slotClusterIdx[col];
                const IftCluster& cl = clusters[static_cast<size_t>(cIdx)];
                const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
                const WaferIntersection wi = intersectWafer(pr.lt, pr.lapjvTheta, wf);
                if (!wi.ok) continue;
                const double varU = std::max((wi.hU * pr.lapjvCov * wi.hU.transpose())(0, 0), 0.0);
                const double varV = std::max((wi.hV * pr.lapjvCov * wi.hV.transpose())(0, 0), 0.0);
                if (std::abs(wi.vPred) > wf.halfLengthV + 3.5 * std::sqrt(varV + 1.0e-8)) continue;
                if (std::abs(wi.uPred) > wf.halfWidthU + 3.5 * std::sqrt(varU + 1.0e-8)) continue;
                const double var = computeMeasurementVariance(wi, pr.lt, cl.width, cfg);
                const double S = var + varU;
                if (S <= 1.0e-12) continue;
                const double r = cl.uLoc - wi.uPred;
                const double d2 = (r * r) / S;
                if (d2 > cfg.gateChi2) continue;
                const double dL = std::log(std::max(epsK, 1.0e-9) /
                                           (rhoK * std::sqrt(kTwoPi * S))) -
                                  0.5 * d2;
                cost[row][col] = -dL;
            }
        }

        const std::vector<int> assign = solveLapJv(cost);
        for (size_t row = 0; row < M; ++row) {
            const int col = assign[row];
            if (col >= 0 && static_cast<size_t>(col) < nRealSlots) {
                const int32_t cIdx = slotClusterIdx[static_cast<size_t>(col)];
                auto& pr = preps[activeTracks[row]];
                const IftCluster& cl = clusters[static_cast<size_t>(cIdx)];
                const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
                const WaferIntersection wi = intersectWafer(pr.lt, pr.lapjvTheta, wf);
                const double var = computeMeasurementVariance(wi, pr.lt, cl.width, cfg);
                const double S = var + (wi.hU * pr.lapjvCov * wi.hU.transpose())(0, 0);
                if (wi.ok && S > 1.0e-12) {
                    const double r = cl.uLoc - wi.uPred;
                    josephRank1Update(pr.lapjvTheta, pr.lapjvCov, wi.hU, r, var, S);
                    pr.lapjvHitIdx[static_cast<size_t>(k)] = cIdx;
                    ++pr.lapjvNHits;
                }
            }
        }
    }
}

struct PlaneCand {
    int32_t cIdx{-1};
    int32_t waferIdx{-1};
    uint8_t width{1};
    double uLoc{0.0};
    double uLin{0.0};       // u_pred(thetaLin)
    double yObs{0.0};       // uLoc - uLin + hU * (thetaLin - theta0)
    double var{1.0};
    double varInt{1.0};     // Pure internal cluster+floor variance (no Pb / Dipole0)
    double weight{0.0};
    RowVec7d hU{RowVec7d::Zero()};
    RowVec6d jAlphaU{RowVec6d::Zero()};
    WaferIntersection wi;
};

// Compute exact per-candidate LOPO predictions (uPred_j, varPred_j) on plane k
// with ZERO cross-wafer local-coordinate mixing!
inline void computePlaneLopoForCandidates(
    const std::vector<PlaneCand>& pk,
    const Mat7d& lambdaMat,
    const Mat7d& covPost,
    const Vec7d& dTheta,
    const Vec7d& dThetaLin,
    const Vec7d& theta0,
    std::vector<double>& uPredOut,
    std::vector<double>& varPredOut) noexcept {
    uPredOut.resize(pk.size(), 0.0);
    varPredOut.resize(pk.size(), 0.0);
    if (pk.empty()) return;

    int firstActiveWafer = -1;
    bool singleWafer = true;
    double qPlane = 0.0;
    double sumWvu = 0.0;
    RowVec7d hRef = pk.front().hU;
    double uLinRef = pk.front().uLin;

    for (const auto& c : pk) {
        if (c.weight <= 1.0e-12) continue;
        if (firstActiveWafer < 0) {
            firstActiveWafer = c.waferIdx;
            hRef = c.hU;
            uLinRef = c.uLin;
        } else if (c.waferIdx != firstActiveWafer) {
            singleWafer = false;
        }
        const double wv = c.weight / c.var;
        qPlane += wv;
        sumWvu += wv * c.uLoc;
    }

    if (firstActiveWafer < 0) {
        for (size_t j = 0; j < pk.size(); ++j) {
            uPredOut[j] = pk[j].uLin + (pk[j].hU * (dTheta - dThetaLin))(0, 0);
            varPredOut[j] = std::max((pk[j].hU * covPost * pk[j].hU.transpose())(0, 0), 0.0);
        }
        return;
    }

    if (!singleWafer) {
        Mat7d lamMinusK = lambdaMat;
        Vec7d rhsMinusK = lambdaMat * dTheta;
        for (const auto& c : pk) {
            if (c.weight <= 1.0e-12) continue;
            const double wv = c.weight / c.var;
            lamMinusK -= wv * (c.hU.transpose() * c.hU);
            rhsMinusK -= (wv * c.yObs) * c.hU.transpose();
        }
        Mat7d covMk;
        if (invertSpd7(lamMinusK, covMk)) {
            const Vec7d dThetaMk = covMk * rhsMinusK;
            for (size_t j = 0; j < pk.size(); ++j) {
                uPredOut[j] = pk[j].uLin + (pk[j].hU * (dThetaMk - dThetaLin))(0, 0);
                varPredOut[j] = std::max((pk[j].hU * covMk * pk[j].hU.transpose())(0, 0), 0.0);
            }
            return;
        }
    }

    // Exact Rank-1 Sherman-Morrison downdate for single-wafer active plane
    const double uPostRef = uLinRef + (hRef * (dTheta - dThetaLin))(0, 0);
    const double uEff = (qPlane > 1.0e-15) ? (sumWvu / qPlane) : uPostRef;
    const LopoPrediction smLopo = computeShermanMorrisonLopo(
        theta0 + dTheta, covPost, hRef, uPostRef, qPlane, uEff);

    const double hS = std::max((hRef * covPost * hRef.transpose())(0, 0), 0.0);
    const double denom = std::max(1.0 - qPlane * hS, 1.0e-12);
    const Vec7d Sh = covPost * hRef.transpose();
    const Mat7d covMinusK = covPost + (qPlane / denom) * (Sh * Sh.transpose());
    const double yEff = uEff - uLinRef + (hRef * dThetaLin)(0, 0);
    const Vec7d rhsMinusK = lambdaMat * dTheta - (qPlane * yEff) * hRef.transpose();
    const Vec7d dThetaMinusK = covMinusK * rhsMinusK;

    for (size_t j = 0; j < pk.size(); ++j) {
        if (pk[j].waferIdx == firstActiveWafer) {
            uPredOut[j] = smLopo.uPredLopo;
            varPredOut[j] = smLopo.varPredLopo;
        } else {
            uPredOut[j] = pk[j].uLin + (pk[j].hU * (dThetaMinusK - dThetaLin))(0, 0);
            varPredOut[j] = std::max((pk[j].hU * covMinusK * pk[j].hU.transpose())(0, 0), 0.0);
        }
    }
}

// Solve B=0 internal straight-line chi2_int and non-bending stereo x_IFT
inline void computeInternalStraightLineAndNonBend(
    const TrackPrep& prep,
    const std::array<std::vector<PlaneCand>, kNumIftPlanes>& cands,
    const std::vector<WaferFrame>& wafers,
    const EngineConfig& cfg,
    TrackDafResult& res) noexcept {
    Vec3d rPb0, tIft0;
    evalIftRayFromTheta(prep.lt, prep.theta0, rPb0, tIft0);
    const double dz3 = kPivotZMm - kZPbCenterMm;
    const double x3 = rPb0[0] + dz3 * tIft0[0];
    const double y3 = rPb0[1] + dz3 * tIft0[1];
    const double tx3 = tIft0[0];
    const double ty3 = tIft0[1];

    Eigen::Matrix<double, 2, 7> Jx = Eigen::Matrix<double, 2, 7>::Zero();
    Jx.row(0).head<5>() = prep.lt.jacS1ToPbCenter.row(0) + dz3 * prep.lt.jacS1ToPbCenter.row(2);
    Jx(0, 5) = dz3;
    Jx.row(1).head<5>() = prep.lt.jacS1ToPbCenter.row(2);
    Jx(1, 5) = 1.0;
    Mat2d covX3 = Jx * prep.cov0 * Jx.transpose();
    covX3(0, 0) += ((kLPbMm * kLPbMm) / 12.0) * prep.lt.qThetaPb(0, 0);
    Mat2d covX3Inv = Mat2d::Identity();
    {
        Eigen::LLT<Mat2d> llt(0.5 * (covX3 + covX3.transpose()) + 1.0e-12 * Mat2d::Identity());
        if (llt.info() == Eigen::Success) covX3Inv = llt.solve(Mat2d::Identity());
    }

    // Check physical stereo sign via uHat[0] / uHat[1] (handles flipped wafers!) and
    // pick highest-weight representative wafer whenever total plane weight > 0.25!
    bool hasPosStereo = false;
    bool hasNegStereo = false;
    std::array<bool, 3> layerHit{false, false, false};
    int nPlanes = 0;
    double sumW = 0.0;

    for (int k = 0; k < kNumIftPlanes; ++k) {
        double wk = 0.0;
        double bestW = -1.0;
        int wIdxRep = -1;
        for (const auto& c : cands[static_cast<size_t>(k)]) {
            wk += c.weight;
            if (c.weight > bestW && c.waferIdx >= 0) {
                bestW = c.weight;
                wIdxRep = c.waferIdx;
            }
        }
        sumW += wk;
        if (wk > 0.25) {
            ++nPlanes;
            layerHit[static_cast<size_t>(k / 2)] = true;
            if (wIdxRep >= 0) {
                const Vec3d& uH = wafers[static_cast<size_t>(wIdxRep)].uHat;
                if (std::abs(uH[1]) > 1.0e-6) {
                    const double stereoSlope = uH[0] / uH[1];
                    if (stereoSlope > 5.0e-3) hasPosStereo = true;
                    else if (stereoSlope < -5.0e-3) hasNegStereo = true;
                }
            }
        }
    }
    const int nLayers = (layerHit[0] ? 1 : 0) + (layerHit[1] ? 1 : 0) + (layerHit[2] ? 1 : 0);
    res.nPlanesActive = static_cast<uint8_t>(nPlanes);
    res.nLayersActive = static_cast<uint8_t>(nLayers);
    res.hasStereoNonbend = (hasPosStereo && hasNegStereo) ? 1u : 0u;

    if (nLayers >= 2 && sumW > 2.2) {
        Mat4d A = Mat4d::Zero();
        Vec4d b = Vec4d::Zero();
        A(0, 0) += covX3Inv(0, 0);
        A(0, 2) += covX3Inv(0, 1);
        A(2, 0) += covX3Inv(1, 0);
        A(2, 2) += covX3Inv(1, 1);
        A(1, 1) += 1.0e-12;
        A(3, 3) += 1.0e-12;

        struct IntHit {
            Eigen::Matrix<double, 1, 4> h4;
            double r0;
            double wOverV;
        };
        std::vector<IntHit> ihits;
        ihits.reserve(16);

        for (int k = 0; k < kNumIftPlanes; ++k) {
            for (const auto& c : cands[static_cast<size_t>(k)]) {
                if (c.weight <= 1.0e-6) continue;
                const WaferFrame& wf = wafers[static_cast<size_t>(c.waferIdx)];
                const Vec3d rRef(x3, y3, kPivotZMm);
                const Vec3d tRef(tx3, ty3, 1.0);
                const double den = tRef.dot(wf.nHat);
                if (std::abs(den) < 1.0e-9) continue;
                const double s0 = (wf.center - rRef).dot(wf.nHat) / den;
                const Vec3d rHit0 = rRef + s0 * tRef;
                const double u0 = (rHit0 - wf.center).dot(wf.uHat);
                const Vec3d aU0 = wf.uHat - (tRef.dot(wf.uHat) / den) * wf.nHat;
                Eigen::Matrix<double, 1, 4> h4;
                h4 << aU0[0], aU0[1], s0 * aU0[0], s0 * aU0[1];
                const double r0 = c.uLoc - u0;
                const double wOverV = c.weight / std::max(c.varInt, 1.0e-8);
                A += wOverV * (h4.transpose() * h4);
                b += wOverV * r0 * h4.transpose();
                ihits.push_back({h4, r0, wOverV});
            }
        }

        Eigen::LLT<Mat4d> llt4(0.5 * (A + A.transpose()));
        if (llt4.info() == Eigen::Success) {
            const Vec4d dp = llt4.solve(b);
            double chi2Int = 0.0;
            for (const auto& ih : ihits) {
                const double resid = ih.r0 - (ih.h4 * dp)(0, 0);
                chi2Int += ih.wOverV * resid * resid;
            }
            const Vec2d dxVec(dp[0], dp[2]);
            chi2Int += (dxVec.transpose() * covX3Inv * dxVec)(0, 0);
            const double ndof = std::max(sumW - 2.0, 0.0);
            res.ndofInt = ndof;
            if (ndof >= 0.5) {
                res.chi2IntRed = chi2Int / ndof;
                res.pInt = chi2SurvivalPValue(chi2Int, ndof);
            } else {
                res.chi2IntRed = 0.0;
                res.pInt = 1.0;
            }
        }
    } else {
        res.ndofInt = 0.0;
        res.chi2IntRed = 0.0;
        res.pInt = 1.0;
    }

    if (res.hasStereoNonbend) {
        Mat2d Axy = Mat2d::Zero();
        Vec2d bxy = Vec2d::Zero();
        const double txDaf = res.txIft;
        const double tyDaf = res.tyIft;
        for (int k = 0; k < kNumIftPlanes; ++k) {
            for (const auto& c : cands[static_cast<size_t>(k)]) {
                if (c.weight <= 1.0e-6) continue;
                const WaferFrame& wf = wafers[static_cast<size_t>(c.waferIdx)];
                const Vec3d rRef(x3, y3, kPivotZMm);
                const Vec3d tRef(txDaf, tyDaf, 1.0);
                const double den = tRef.dot(wf.nHat);
                if (std::abs(den) < 1.0e-9) continue;
                const double s0 = (wf.center - rRef).dot(wf.nHat) / den;
                const Vec3d rHit0 = rRef + s0 * tRef;
                const double u0 = (rHit0 - wf.center).dot(wf.uHat);
                const Vec3d aU0 = wf.uHat - (tRef.dot(wf.uHat) / den) * wf.nHat;
                const Vec2d h2(aU0[0], aU0[1]);
                const double wOverV = c.weight / std::max(c.varInt, 1.0e-8);
                Axy += wOverV * (h2 * h2.transpose());
                bxy += wOverV * (c.uLoc - u0) * h2;
            }
        }
        Eigen::LLT<Mat2d> llt2(0.5 * (Axy + Axy.transpose()));
        if (llt2.info() == Eigen::Success) {
            const Vec2d dxy = llt2.solve(bxy);
            const Mat2d covXyIft = llt2.solve(Mat2d::Identity());
            const double varXAlign = std::max(cfg.alignCov6(0, 0), 0.0);
            const double denomVar = std::max(covXyIft(0, 0) + covX3(0, 0) + varXAlign, 1.0e-8);
            res.zNonbend = dxy[0] / std::sqrt(denomVar);
        } else {
            res.hasStereoNonbend = 0u;
            res.zNonbend = 0.0;
        }
    } else {
        res.zNonbend = 0.0;
    }
}

inline void runDafPdafAndBmaForTrack(const Track3StInput& trk,
                                     const TrackPrep& prep,
                                     const std::vector<TrackPrep>& allPreps,
                                     size_t myTrackIdx,
                                     const std::vector<WaferFrame>& wafers,
                                     const std::vector<IftCluster>& clusters,
                                     const std::array<std::vector<int>, kNumIftPlanes>& planeClusters,
                                     const EngineConfig& cfg,
                                     TrackDafResult& res) {
    res.valid = true;

    res.m3Kappa = prep.greedyBest.theta[4];
    res.m3SigmaKappa = std::sqrt(std::max(prep.greedyBest.cov(4, 4), 1.0e-18));
    res.m3NHits = prep.greedyBest.nHits;

    res.m4Kappa = prep.tomhtBest.theta[4];
    res.m4SigmaKappa = std::sqrt(std::max(prep.tomhtBest.cov(4, 4), 1.0e-18));
    res.m4Llr = prep.tomhtBest.llr;
    res.m4NHits = prep.tomhtBest.nHits;
    res.m4HitIdx = prep.tomhtBest.hitIdx;

    res.m5Kappa = prep.lapjvTheta[4];
    res.m5SigmaKappa = std::sqrt(std::max(prep.lapjvCov(4, 4), 1.0e-18));
    res.m5NHits = prep.lapjvNHits;
    res.m5HitIdx = prep.lapjvHitIdx;

    res.pActive = prep.pActive;
    res.epsEff = prep.epsEff;
    res.rhoHat = prep.rhoHat;
    res.dlnL12 = prep.dlnL12;
    res.sumEffActive = std::accumulate(prep.epsEff.begin(), prep.epsEff.end(), 0.0);

    const Vec7d thetaLin = prep.lapjvTheta;
    const Vec7d dThetaLin = thetaLin - prep.theta0;
    const Mat7d covSeed = prep.lapjvCov;
    const double pg = chi2GateProb1D(cfg.gateChi2);

    std::array<std::vector<PlaneCand>, kNumIftPlanes> cands;
    for (int k = 0; k < kNumIftPlanes; ++k) {
        const int32_t seedHit = prep.lapjvHitIdx[static_cast<size_t>(k)];
        for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
            if (cIdx != seedHit) {
                int claimedByOthers = 0;
                for (size_t tOther = 0; tOther < allPreps.size(); ++tOther) {
                    if (tOther == myTrackIdx || !allPreps[tOther].valid) continue;
                    if (allPreps[tOther].lapjvHitIdx[static_cast<size_t>(k)] == cIdx) {
                        ++claimedByOthers;
                    }
                }
                const int cap = clusterSlotCount(clusters[static_cast<size_t>(cIdx)].width);
                if (claimedByOthers >= cap) continue;
            }

            const IftCluster& cl = clusters[static_cast<size_t>(cIdx)];
            if (cl.waferIdx < 0) continue;
            const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
            const WaferIntersection wi = intersectWafer(prep.lt, thetaLin, wf);
            if (!wi.ok) continue;

            const double varU0 = std::max((wi.hU * prep.cov0 * wi.hU.transpose())(0, 0), 0.0);
            const double varUSeed = std::max((wi.hU * covSeed * wi.hU.transpose())(0, 0), 0.0);
            const double varV0 = std::max((wi.hV * prep.cov0 * wi.hV.transpose())(0, 0), 0.0);
            if (cIdx != seedHit) {
                if (std::abs(wi.vPred) > wf.halfLengthV + 3.5 * std::sqrt(varV0 + 1.0e-8)) continue;
                if (std::abs(wi.uPred) > wf.halfWidthU + 3.5 * std::sqrt(varU0 + 1.0e-8)) continue;
            }
            const double var = computeMeasurementVariance(wi, prep.lt, cl.width, cfg);
            const double sGate = var + std::max(varUSeed, 0.25 * varU0);
            const double rLin = cl.uLoc - wi.uPred;
            if (cIdx != seedHit && (rLin * rLin) / std::max(sGate, 1.0e-12) > cfg.gateChi2) {
                continue;
            }

            PlaneCand pc;
            pc.cIdx = cIdx;
            pc.waferIdx = cl.waferIdx;
            pc.width = cl.width;
            pc.uLoc = cl.uLoc;
            pc.uLin = wi.uPred;
            pc.yObs = cl.uLoc - wi.uPred + (wi.hU * dThetaLin)(0, 0);
            pc.var = var;
            const double sCl = clusterSigmaMm(cl.width, cfg);
            pc.varInt = sCl * sCl + cfg.sigmaFloorMm * cfg.sigmaFloorMm;
            pc.hU = wi.hU;
            pc.jAlphaU = wi.jAlphaU;
            pc.wi = wi;
            pc.weight = (cIdx == seedHit) ? 1.0 : 0.0;
            cands[static_cast<size_t>(k)].push_back(pc);
        }
    }

    const double tMin = std::clamp(cfg.dafTMin, 0.1, 4.0);
    const std::array<double, 4> temps = {16.0, 4.0, tMin, tMin};

    double gammaPb = 1.0;
    Vec7d dTheta = dThetaLin;
    Mat7d covPost = covSeed;
    Mat7d lambdaMat = Mat7d::Identity();
    std::array<double, kNumIftPlanes> pNull{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

    auto solve7DSystem = [&](double gPb) -> bool {
        lambdaMat = Mat7d::Zero();
        lambdaMat.topLeftCorner<5, 5>() = prep.s1Cov5Inv;
        lambdaMat.bottomRightCorner<2, 2>() = gPb * prep.lt.qThetaPbInv;
        Vec7d rhs = Vec7d::Zero();

        for (int k = 0; k < kNumIftPlanes; ++k) {
            for (const auto& c : cands[static_cast<size_t>(k)]) {
                if (c.weight <= 1.0e-12) continue;
                const double wv = c.weight / c.var;
                lambdaMat += wv * (c.hU.transpose() * c.hU);
                rhs += (wv * c.yObs) * c.hU.transpose();
            }
        }
        if (!invertSpd7(lambdaMat, covPost)) return false;
        dTheta = covPost * rhs;
        return true;
    };

    solve7DSystem(gammaPb);

    std::vector<double> uPredK, varPredK;
    for (size_t iter = 0; iter < temps.size(); ++iter) {
        const double T = temps[iter];
        const double beta = 1.0 / T; // Exact Fruhwirth-Strandlie inverse temperature beta = 1/T

        const Vec2d omegaPb = dTheta.tail<2>();
        const double chi2Kink = (omegaPb.transpose() * prep.lt.qThetaPbInv * omegaPb)(0, 0);
        if (cfg.pbNu > 0.0 && cfg.pbNu < 1.0e5) {
            gammaPb = std::clamp((cfg.pbNu + 2.0) / (cfg.pbNu + std::max(chi2Kink, 0.0)),
                                 1.0e-3, 1.0);
        } else {
            gammaPb = 1.0;
        }
        if (!solve7DSystem(gammaPb)) break;

        for (int k = 0; k < kNumIftPlanes; ++k) {
            auto& pk = cands[static_cast<size_t>(k)];
            if (pk.empty()) {
                pNull[static_cast<size_t>(k)] = 1.0;
                continue;
            }

            computePlaneLopoForCandidates(
                pk, lambdaMat, covPost, dTheta, dThetaLin, prep.theta0, uPredK, varPredK);

            const double epsK = prep.epsEff[static_cast<size_t>(k)];
            const double rhoK = prep.rhoHat[static_cast<size_t>(k)];
            const double lambdaBayes = ((1.0 - epsK * pg) / std::max(epsK, 1.0e-9)) * rhoK;

            std::vector<double> phis(pk.size(), 0.0);
            double sumPhi = 0.0;
            double sNomRef = 0.0;

            for (size_t j = 0; j < pk.size(); ++j) {
                const double S_lopo = std::max(pk[j].var + varPredK[j], 1.0e-10);
                if (j == 0) sNomRef = S_lopo;
                const double resid = pk[j].uLoc - uPredK[j];
                const double chi2 = (resid * resid) / S_lopo;
                const double phi = (1.0 / std::sqrt(kTwoPi * T * S_lopo)) *
                                   std::exp(-0.5 * beta * chi2);
                phis[j] = phi;
                sumPhi += phi;
            }

            const double lambdaCap = (1.0 / std::sqrt(kTwoPi * T * std::max(sNomRef, 1.0e-10))) *
                                     std::exp(-0.5 * beta * cfg.gateChi2);
            const double lambdaK = std::max(lambdaBayes, lambdaCap);
            const double norm = lambdaK + sumPhi;
            pNull[static_cast<size_t>(k)] = (norm > 0.0) ? (lambdaK / norm) : 1.0;
            for (size_t j = 0; j < pk.size(); ++j) {
                pk[j].weight = (norm > 0.0) ? (phis[j] / norm) : 0.0;
            }
        }
    }

    // Final converged DAF solve at T_min
    {
        const Vec2d omegaPb = dTheta.tail<2>();
        const double chi2Kink = (omegaPb.transpose() * prep.lt.qThetaPbInv * omegaPb)(0, 0);
        if (cfg.pbNu > 0.0 && cfg.pbNu < 1.0e5) {
            gammaPb = std::clamp((cfg.pbNu + 2.0) / (cfg.pbNu + std::max(chi2Kink, 0.0)),
                                 1.0e-3, 1.0);
        } else {
            gammaPb = 1.0;
        }
        solve7DSystem(gammaPb);
    }

    const Vec7d thetaPost = prep.theta0 + dTheta;
    res.thetaDaf = thetaPost;
    res.covDaf = 0.5 * (covPost + covPost.transpose());
    res.gammaPb = gammaPb;

    // --- Exact Bar-Shalom PDAF Spread-of-Innovations Covariance Inflation at T_min ---
    // Uses per-wafer innovation space r_j = u_j - uPred_lopo(w_j) (zero cross-wafer mixing!)
    // and exact Bar-Shalom gain K_k = covDaf * h^T / (vUnit + (1 - sumW) * hS)!
    Mat7d covPdaf = res.covDaf;
    for (int k = 0; k < kNumIftPlanes; ++k) {
        const auto& pk = cands[static_cast<size_t>(k)];
        if (pk.empty()) continue;

        double sumW = 0.0;
        double sumWV = 0.0;
        double bestW = -1.0;
        RowVec7d hRef = RowVec7d::Zero();
        for (const auto& c : pk) {
            sumW += c.weight;
            sumWV += c.weight / c.var;
            if (c.weight > bestW) {
                bestW = c.weight;
                hRef = c.hU;
            }
        }
        if (sumW <= 1.0e-9 || sumWV <= 1.0e-15) continue;

        computePlaneLopoForCandidates(
            pk, lambdaMat, res.covDaf, dTheta, dThetaLin, prep.theta0, uPredK, varPredK);

        double rBar = 0.0;
        for (size_t j = 0; j < pk.size(); ++j) {
            const double signJ = ((pk[j].hU * hRef.transpose())(0, 0) < 0.0) ? -1.0 : 1.0;
            rBar += pk[j].weight * signJ * (pk[j].uLoc - uPredK[j]);
        }
        double spreadVar = pNull[static_cast<size_t>(k)] * rBar * rBar;
        for (size_t j = 0; j < pk.size(); ++j) {
            const double signJ = ((pk[j].hU * hRef.transpose())(0, 0) < 0.0) ? -1.0 : 1.0;
            const double diff = signJ * (pk[j].uLoc - uPredK[j]) - rBar;
            spreadVar += pk[j].weight * diff * diff;
        }
        if (spreadVar > 0.0) {
            const double vUnit = sumW / sumWV;
            const double hS = std::max((hRef * res.covDaf * hRef.transpose())(0, 0), 0.0);
            const double gainDenom = std::max(vUnit + (1.0 - sumW) * hS, 1.0e-8);
            const Vec7d Kk = (res.covDaf * hRef.transpose()) / gainDenom;
            covPdaf += spreadVar * (Kk * Kk.transpose());
        }
    }
    res.covPdaf = 0.5 * (covPdaf + covPdaf.transpose());

    res.m6Kappa = thetaPost[4];
    res.m6SigmaKappaDaf = std::sqrt(std::max(res.covDaf(4, 4), 1.0e-18));
    res.m6SigmaKappaPdaf = std::sqrt(std::max(res.covPdaf(4, 4), 1.0e-18));
    res.m6SigmaKappaSpread = std::sqrt(std::max(res.covPdaf(4, 4) - res.covDaf(4, 4), 0.0));

    // Per-plane weight sums, best cluster IDs, N_eff, f_active, f_merged, hitSet4St
    double nEff = 0.0;
    double nMergedW = 0.0;
    uint32_t st0BitMask = 0u;
    for (int k = 0; k < kNumIftPlanes; ++k) {
        double wk = 0.0;
        double bestW = 0.0;
        int32_t bestC = -1;
        for (const auto& c : cands[static_cast<size_t>(k)]) {
            wk += c.weight;
            if (c.width >= 3u) nMergedW += c.weight;
            if (c.weight > bestW) {
                bestW = c.weight;
                bestC = c.cIdx;
            }
        }
        res.planeWeightSum[static_cast<size_t>(k)] = wk;
        if (wk > 0.25) {
            // Canonical FASER Track_hitSet bit layout: Station 0 (IFT) occupies bits 18..23 (bit 23 - k)
            st0BitMask |= (1u << static_cast<unsigned>(23 - k));
        }
        if (bestC >= 0 && bestW > 0.25) {
            res.bestClusterIdx[static_cast<size_t>(k)] = bestC;
            res.bestClusterId[static_cast<size_t>(k)] =
                clusters[static_cast<size_t>(bestC)].compactId;
        }
        nEff += wk;
    }
    res.nEff = nEff;
    res.fActive = nEff / std::max(res.sumEffActive, 1.0e-6);
    res.fMerged = (nEff > 1.0e-6) ? (nMergedW / nEff) : 0.0;
    res.hitSet4St = (trk.hitSetS123 & ~(0x3Fu << 18u)) | st0BitMask;

    // --- Exact Sequential Marginal Log-Bayes-Factor ln_BF_ift (H_1 vs H_0 pure clutter) ---
    // Includes exact live-silicon miss penalty (1 - eps_{k,eff} * P_G) on EVERY plane k=5..0
    // and evaluates every hit innovation strictly on its OWN wafer (zero cross-wafer mixing)!
    {
        Vec7d seqTheta = prep.theta0;
        Mat7d seqCov = prep.cov0;
        double lnBf = 0.0;
        for (int k = kNumIftPlanes - 1; k >= 0; --k) {
            const double epsK = prep.epsEff[static_cast<size_t>(k)];
            const double rhoK = prep.rhoHat[static_cast<size_t>(k)];
            const double missProb = std::max(1.0 - epsK * pg, 1.0e-9);
            const auto& pk = cands[static_cast<size_t>(k)];

            // 1. Evaluate exact marginal plane Bayes factor BF_k = missProb + sum_j hitRatio_j
            double hitRatioSum = 0.0;
            struct SeqUpdateItem {
                RowVec7d hU;
                double resid;
                double var;
                double weight;
            };
            std::vector<SeqUpdateItem> updItems;
            updItems.reserve(pk.size());

            for (const auto& c : pk) {
                if (c.waferIdx < 0) continue;
                const WaferFrame& wf = wafers[static_cast<size_t>(c.waferIdx)];
                const WaferIntersection wi = intersectWafer(prep.lt, seqTheta, wf);
                if (!wi.ok) continue;
                const double varPred = std::max((wi.hU * seqCov * wi.hU.transpose())(0, 0), 0.0);
                const double sSeq = std::max(c.var + varPred, 1.0e-10);
                const double rSeq = c.uLoc - wi.uPred;
                const double d2Seq = (rSeq * rSeq) / sSeq;
                if (d2Seq <= cfg.gateChi2) {
                    hitRatioSum += (std::max(epsK, 1.0e-9) / (rhoK * std::sqrt(kTwoPi * sSeq))) *
                                   std::exp(-0.5 * d2Seq);
                }
                if (c.weight > 1.0e-6) {
                    updItems.push_back({wi.hU, rSeq, c.var, c.weight});
                }
            }
            lnBf += std::log(missProb + hitRatioSum);

            // 2. Advance sequential filter state using DAF-weighted hits (exact post-update residual!)
            if (!updItems.empty()) {
                const Vec7d seqTheta0 = seqTheta;
                for (const auto& it : updItems) {
                    const double rCur = it.resid - (it.hU * (seqTheta - seqTheta0))(0, 0);
                    const double vEff = it.var / it.weight;
                    const double varPred = std::max((it.hU * seqCov * it.hU.transpose())(0, 0), 0.0);
                    const double sEff = std::max(vEff + varPred, 1.0e-10);
                    josephRank1Update(seqTheta, seqCov, it.hU, rCur, vEff, sEff);
                }
            }
        }
        res.lnBfIft = lnBf;
        const double pi0 = std::clamp(cfg.bmaPriorPi0, 1.0e-6, 1.0 - 1.0e-6);
        res.pIft = safeSigmoid(lnBf + std::log(pi0 / (1.0 - pi0)));
    }

    // --- Fisher Information Gain & BMA State (M7) ---
    const double varKappa3 = std::max(trk.s1Cov5(4, 4), 1.0e-18);
    const double varKappaPdaf = std::max(res.covPdaf(4, 4), 1.0e-18);
    res.deltaIKappa = 0.5 * std::log(varKappa3 / varKappaPdaf);
    res.fInfo = 1.0 - (varKappaPdaf / varKappa3);

    const double k3 = trk.s1State5[4];
    const double k4 = res.m6Kappa;
    const double pIft = res.pIft;
    res.m7KappaBma = pIft * k4 + (1.0 - pIft) * k3;
    const double varBma = pIft * varKappaPdaf + (1.0 - pIft) * varKappa3 +
                          pIft * (1.0 - pIft) * (k4 - k3) * (k4 - k3);
    res.m7SigmaKappaBma = std::sqrt(std::max(varBma, 1.0e-18));

    // --- Variable 2: Exact Hausman Subset Pull Z_kappa_exact ---
    {
        RowVec6d kKappaAlpha = RowVec6d::Zero();
        for (int k = 0; k < kNumIftPlanes; ++k) {
            for (const auto& c : cands[static_cast<size_t>(k)]) {
                if (c.weight <= 1.0e-12) continue;
                const double gainK = (res.covDaf.row(4) * c.hU.transpose())(0, 0) * (c.weight / c.var);
                kKappaAlpha -= gainK * c.jAlphaU;
            }
        }
        const double varKappaAlign =
            std::max((kKappaAlpha * cfg.alignCov6 * kKappaAlpha.transpose())(0, 0), 0.0);
        const double hausmanBase = std::max(varKappa3 - res.covDaf(4, 4), 1.0e-14);
        const double denom = std::sqrt(hausmanBase +
                                       res.m6SigmaKappaSpread * res.m6SigmaKappaSpread +
                                       varKappaAlign);
        res.zKappaExact = (k4 - k3) / std::max(denom, 1.0e-9);
    }

    // --- Variable 4: 2-DOF Pb Kink Chi2 ---
    {
        const Vec2d omegaPb = dTheta.tail<2>();
        res.chi2KinkPb = (omegaPb.transpose() * prep.lt.qThetaPbInv * omegaPb)(0, 0);
    }

    // --- Upstream 4ST BMA Kinematics & Exact Extrapolations ---
    {
        const Vec7d thetaBma = pIft * thetaPost + (1.0 - pIft) * prep.theta0;
        Vec3d rPbBma, tIftBma;
        evalIftRayFromTheta(prep.lt, thetaBma, rPbBma, tIftBma);

        const double dzIft = kPivotZMm - kZPbCenterMm;
        res.xIftMm = rPbBma[0] + dzIft * tIftBma[0];
        res.yIftMm = rPbBma[1] + dzIft * tIftBma[1];
        res.zIftMm = kPivotZMm;
        res.txIft = tIftBma[0];
        res.tyIft = tIftBma[1];
        res.rIftMm = std::hypot(res.xIftMm, res.yIftMm);

        const double dzVn = kZVetoNuMm - kZPbCenterMm;
        res.xVnMm = rPbBma[0] + dzVn * tIftBma[0];
        res.yVnMm = rPbBma[1] + dzVn * tIftBma[1];
        res.rVnMm = std::hypot(res.xVnMm, res.yVnMm);

        const double dzV1 = kZVeto1Mm - kZPbCenterMm;
        res.xV1Mm = rPbBma[0] + dzV1 * tIftBma[0];
        res.yV1Mm = rPbBma[1] + dzV1 * tIftBma[1];

        const Vec5d dx1Bma = thetaBma.head<5>() - prep.lt.xS1Ref;
        const Vec5d xPbBma = prep.lt.xPbCenterRef + prep.lt.jacS1ToPbCenter * dx1Bma;
        const double dzV2 = kZVeto2Mm - kZPbCenterMm;
        res.xV2Mm = xPbBma[0] + dzV2 * xPbBma[2];
        res.yV2Mm = xPbBma[1] + dzV2 * xPbBma[3];
        const double dzTrig = kZTrigMm - kZS1AnchorMm;
        res.xTrigMm = thetaBma[0] + dzTrig * thetaBma[2];
        res.yTrigMm = thetaBma[1] + dzTrig * thetaBma[3];

        const double kap = res.m7KappaBma;
        res.chargeBma = (kap >= 0.0) ? int8_t{1} : int8_t{-1};
        const double pS1 = (std::abs(kap) > 1.0e-9) ? (1.0 / std::abs(kap)) : 1.0e5;
        const double pIft = pS1 + pbMeanEnergyLossGeV(pS1);
        const double normT = std::sqrt(1.0 + res.txIft * res.txIft + res.tyIft * res.tyIft);
        res.p0BmaGeV = pIft;
        res.px0BmaGeV = pIft * (res.txIft / normT);
        res.py0BmaGeV = pIft * (res.tyIft / normT);
        res.pz0BmaGeV = pIft * (1.0 / normT);
        res.thetaMrad = 1000.0 * std::atan(std::hypot(res.txIft, res.tyIft));
    }

    computeInternalStraightLineAndNonBend(prep, cands, wafers, cfg, res);
}

} // namespace detail

// -----------------------------------------------------------------------------
// 10. Public Event-Level Entry Point: solveEvent(...)
// -----------------------------------------------------------------------------
inline std::vector<TrackDafResult> solveEvent(
    const std::vector<Track3StInput>& tracks3St,
    const std::vector<WaferFrame>& baseWafers,
    const std::vector<IftCluster>& rawClusters,
    const EngineConfig& cfg) {
    const size_t nTracks = tracks3St.size();
    std::vector<TrackDafResult> results(nTracks);
    if (nTracks == 0 || baseWafers.empty()) return results;

    std::vector<WaferFrame> wafers(baseWafers.size());
    std::array<std::vector<int>, kNumIftPlanes> planeWafers;
    for (size_t i = 0; i < baseWafers.size(); ++i) {
        wafers[i] = applyLevelBPerturbation(baseWafers[i], cfg.alignDelta);
        if (wafers[i].plane6 < kNumIftPlanes) {
            planeWafers[wafers[i].plane6].push_back(static_cast<int>(i));
        }
    }

    std::vector<IftCluster> clusters = rawClusters;
    std::array<std::vector<int>, kNumIftPlanes> planeClusters;
    for (size_t i = 0; i < clusters.size(); ++i) {
        auto& cl = clusters[i];
        if (cl.waferIdx < 0 || static_cast<size_t>(cl.waferIdx) >= wafers.size()) {
            cl.waferIdx = -1;
            for (size_t w = 0; w < wafers.size(); ++w) {
                if (wafers[w].waferHash == cl.waferHash) {
                    cl.waferIdx = static_cast<int32_t>(w);
                    cl.plane6 = wafers[w].plane6;
                    break;
                }
            }
        }
        if (cl.waferIdx >= 0 && cl.plane6 < kNumIftPlanes) {
            planeClusters[cl.plane6].push_back(static_cast<int>(i));
        }
    }

    const double pg = chi2GateProb1D(cfg.gateChi2);
    std::vector<detail::TrackPrep> preps(nTracks);
    for (size_t t = 0; t < nTracks; ++t) {
        const auto& trk = tracks3St[t];
        if (!trk.valid) continue;
        auto& pr = preps[t];
        if (!invertSpd5(trk.s1Cov5, pr.s1Cov5Inv)) continue;
        pr.valid = true;
        pr.lt = buildPbTransport(trk, cfg);
        pr.theta0.head<5>() = trk.s1State5;
        pr.theta0.tail<2>().setZero();
        pr.cov0 = buildPriorCov7(trk, pr.lt);

        pr.llrAllMiss = 0.0;
        for (int k = 0; k < kNumIftPlanes; ++k) {
            int primW = -1;
            const double pAct = computePlaneActiveCoverage(
                pr.lt, pr.theta0, pr.cov0, wafers, planeWafers[static_cast<size_t>(k)], primW);
            const double epsBase = std::clamp(
                cfg.effTp[static_cast<size_t>(k)] + cfg.effShift, 0.05, 0.9999);
            const double epsEff = std::clamp(epsBase * pAct, 1.0e-4, 0.9999);
            const double rhoK = estimateHollowAnnulusClutter(
                pr.lt, pr.theta0, pr.cov0, wafers, planeWafers[static_cast<size_t>(k)],
                primW, clusters, planeClusters[static_cast<size_t>(k)], cfg);
            pr.pActive[static_cast<size_t>(k)] = pAct;
            pr.epsEff[static_cast<size_t>(k)] = epsEff;
            pr.rhoHat[static_cast<size_t>(k)] = rhoK;
            pr.primaryWaferIdx[static_cast<size_t>(k)] = primW;
            pr.llrAllMiss += std::log(std::max(1.0 - epsEff * pg, 1.0e-9));
        }

        detail::runGreedyAndTomhtForTrack(trk, pr, wafers, clusters, planeClusters, cfg);
    }

    detail::runMultiTrackLapJv(preps, wafers, clusters, planeClusters, cfg);

    for (size_t t = 0; t < nTracks; ++t) {
        if (!preps[t].valid) continue;
        detail::runDafPdafAndBmaForTrack(
            tracks3St[t], preps[t], preps, t, wafers, clusters, planeClusters, cfg, results[t]);
    }

    return results;
}

} // namespace S232Daf

#endif // S232_PB_DAF_CORE_H
