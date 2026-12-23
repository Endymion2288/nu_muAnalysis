#ifndef S233_M8_GSF_SPA_CORE_H
#define S233_M8_GSF_SPA_CORE_H

// =============================================================================
// Stage 233 Module 2A: Pure Header-Only C++17 Eigen3 FP64 Physics Core
//   - Zero ROOT dependency, strict IEEE-754 FP64, single-thread safe
//   - Reuses frozen Stage 232 geometric & transport primitives (S232PbDafCore.h)
//     read-only for exact 1:1 M7 baseline parity.
//   - M8a: Exact 3-Component Moliere + Radiative Gaussian Sum Filter (GSF)
//          across the 100 mm (17.82 X0) Pb VetoRadiator:
//          * 3 parallel 7D Cholesky solves + exact marginal log-evidence
//          * Exact moment-matched state & SPD total-variance covariance
//          * Exact GSF kink chi2_kink_gsf, ln_bf_gsf, & non-Gaussian P_GSF(q=+1)
//   - M8b: Single-MIP Width-Decoupled Gate + 2-Centroid Sub-Cluster Splitting
//          + Normalized Marked-Poisson Clutter Density rho_hat_{k,eff}(w, z_st)
//          + 6-Sweep 2-Slot Williams-Lau / Meyer SPA-BP Factor Graph (O(N_T))
//   - M8c: 3-Layer Straight-Tracklet Finder (|dty| AUC=0.996) + Block-Arrow 3x3
//          Schur-Complement Common Tungsten-Vertex Gx2 Hadron Subtractor
//          + Non-Pointing L4-L5 Pb-Albedo Stub Penalty
//   - Exact 14-Feature Context-Only Tier-1 Extractor (ZERO cl_time_bin, ZERO raw
//     |du|, ZERO raw nc0, ZERO single-hit 1D pull!)
//   - Continuous gamma-Homotopy M9-Hybrid Prior-Odds Injector:
//          * Mathematically 0-ULP bit-for-bit identical to Pure-Math M8 at gamma=0!
// =============================================================================

#include "S232PbDafCore.h"
#include "S233BlindingAndIdGuard.h"

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace S233M8 {

using S232Daf::Vec2d;
using S232Daf::Vec3d;
using S232Daf::Vec4d;
using S232Daf::Vec5d;
using S232Daf::Vec6d;
using S232Daf::Vec7d;
using S232Daf::RowVec6d;
using S232Daf::RowVec7d;
using S232Daf::Mat2d;
using S232Daf::Mat3d;
using S232Daf::Mat4d;
using S232Daf::Mat5d;
using S232Daf::Mat6d;
using S232Daf::Mat7d;
using S232Daf::WaferFrame;
using S232Daf::Track3StInput;
using S232Daf::LinearizedPbTransport;
using S232Daf::WaferIntersection;
using S232Daf::kNumIftPlanes;
using S232Daf::kPivotZMm;
using S232Daf::kZS1AnchorMm;
using S232Daf::kZPbPlusMm;
using S232Daf::kZPbCenterMm;
using S232Daf::kLPbMm;
using S232Daf::kPbRadLenNom;
using S232Daf::kZVeto1Mm;
using S232Daf::kZVeto2Mm;
using S232Daf::kZVetoNuMm;
using S232Daf::kZTrigMm;
using S232Daf::kStripPitchMm;
using S232Daf::kTwoPi;

inline constexpr int kMaxGsfComponents = 3;
inline constexpr int kNumIftLayers = 3;

// -----------------------------------------------------------------------------
// Stage 233 Cluster, Configuration, and Result Structures
// -----------------------------------------------------------------------------

struct IftCluster233 {
    uint64_t compactId{0};
    uint16_t waferHash{0};
    uint8_t plane6{0};      // 0..5
    uint16_t strip{0};
    uint16_t stripMin{0};
    uint16_t stripMax{0};
    uint8_t width{1};       // rdoList().size() >= 1
    // Retained strictly for Schema 23301 struct parity; HARD-BANNED from M8/ML logic!
    uint16_t timeBinAuditOnly{0};
    double uLoc{0.0};       // Local precision coordinate [mm]
    int32_t waferIdx{-1};   // Resolved index in event wafer table
    // MC truth (Schema 23301 6-code parent lineage)
    int32_t truthBc{0};
    int32_t truthPdg{0};
    double truthPGeV{0.0};
    uint8_t truthOrigin{0}; // 0=Noise, 1=SigMu, 2=Hadron, 3=EM/Conv, 4=DeltaRay, 5=PbAlbedo
    float truthProdVzMm{std::numeric_limits<float>::quiet_NaN()};
    uint8_t truthNPart{0};  // Distinct non-zero truth barcodes in rdoList()
    // Optional M9-Hybrid per-cluster calibrated log Bayes factor
    double mlLogOdds{0.0};
    bool hasMlLogOdds{false};

    S232Daf::IftCluster toS232Cluster() const noexcept {
        S232Daf::IftCluster c;
        c.compactId = compactId;
        c.waferHash = waferHash;
        c.plane6 = plane6;
        c.strip = strip;
        c.width = width;
        c.timeBin = 0u; // Never propagate timeBin into physics core
        c.uLoc = uLoc;
        c.waferIdx = waferIdx;
        c.truthBc = truthBc;
        c.truthPdg = truthPdg;
        c.truthPGeV = truthPGeV;
        return c;
    }
};

struct GsfPriorConfig {
    bool enableGsf{true};
    int nComponents{3}; // 1, 2, or 3
    // Geant4 100 mm Pb (17.82 X0) Moliere + radiative mixture defaults
    std::array<double, kMaxGsfComponents> alpha{0.895, 0.080, 0.025};
    std::array<double, kMaxGsfComponents> scale{0.85, 2.35, 6.80};
    std::array<double, kMaxGsfComponents> radFrac{0.0, 0.0, 0.08};
    double radPThresholdGeV{300.0};

    void applyShapePreset(const std::string& preset) {
        if (preset == "nominal" || preset == "3comp") {
            enableGsf = true;
            nComponents = 3;
            alpha = {0.895, 0.080, 0.025};
            scale = {0.85, 2.35, 6.80};
            radFrac = {0.0, 0.0, 0.08};
        } else if (preset == "2comp") {
            enableGsf = true;
            nComponents = 2;
            alpha = {0.920, 0.080, 0.0};
            scale = {0.88, 3.80, 1.0};
            radFrac = {0.0, 0.05, 0.0};
        } else if (preset == "student_t6" || preset == "1comp") {
            enableGsf = false;
            nComponents = 1;
            alpha = {1.0, 0.0, 0.0};
            scale = {1.0, 1.0, 1.0};
            radFrac = {0.0, 0.0, 0.0};
        } else {
            throw std::invalid_argument("Unknown GSF shape preset: " + preset +
                                        " (expected nominal|3comp|2comp|student_t6|1comp)");
        }
    }
};

struct MarkedPoissonConfig {
    bool enableWidthDecoupledGate{true};
    bool enableSubCentroidSplit{true};
    bool enableMarkedPoisson{true};
    bool enableSpaBp{true};
    double overlapCapMm{0.16};   // Hard cap on strip-overlap half-window [mm]
    int spaSweeps{6};            // 6-sweep Williams-Lau / Meyer SPA-BP
    double spaDamping{0.15};     // Damping factor in [0, 0.5] for guaranteed convergence

    // Properly normalized width PMFs for w in {1, 2, 3, 4, >=5} (sum == 1.0)
    std::array<double, 5> pSigW{0.620, 0.308, 0.045, 0.017, 0.010};
    std::array<double, 5> pBkgW{0.280, 0.230, 0.170, 0.120, 0.200};

    // Properly normalized stereo pull z_st = |dx_st|/sigma_x_st binned PDFs (sum == 1.0)
    std::array<double, 5> zStEdges{0.75, 1.50, 2.50, 4.00, 6.00};
    std::array<double, 6> pSigZSt{0.545, 0.320, 0.105, 0.024, 0.005, 0.001};
    std::array<double, 6> pBkgZSt{0.140, 0.170, 0.200, 0.210, 0.160, 0.120};
};

struct TrackletGx2Config {
    bool enableTrackletSubtractor{true};
    double corridorMm{25.0};          // Tracklet search corridor around lead 3ST [mm]
    int maxCandPerPlane{128};         // CPU bound on corridor clusters per plane
    int maxSpacePointsPerLayer{64};   // CPU bound on stereo spacepoints per layer
    int maxTracklets{8};              // Max non-overlapping straight tracklets
    double trackletGateSigma{3.5};    // 1D strip attachment gate for tracklets
    double maxChi2Red{3.5};           // Max reduced internal straight-line chi2
    double compDtyMinMrad{5.0};       // Min |dty| [mrad] for competing hadron tag
    double compDtySigmaMult{4.5};     // Multiplier on sigma_ty_Pb for competing tag
    double vtxZMinMm{-3100.0};        // Tungsten target upstream z bound [mm]
    double vtxZMaxMm{-1900.0};        // Tungsten target downstream z bound [mm]
    double vtxZPriorMm{-2450.0};      // Weak tungsten-target prior center [mm]
    double vtxZPriorSigmaMm{400.0};   // Weak tungsten-target prior sigma_z [mm]
    double vtxXyPriorSigmaMm{100.0};  // Weak transverse prior sigma_xy [mm]
    double albedoD0MinMm{25.0};       // Non-pointing impact parameter threshold [mm]
    double albedoPenaltyScale{2.5};   // Clutter multiplier for L4-L5 Pb-albedo stubs
};

struct MlHybridConfig {
    double gamma{0.0};                // Homotopy weight in [0, 1]; 0.0 => 0-ULP Pure-Math M8!
    double deltaMax{3.5};             // Symmetric log-odds clip [-deltaMax, +deltaMax]
    double mlCorridorMm{15.0};        // Corridor for 14-feature Tier-1 context export
    int maxExportClustersPerEvent{128};
};

struct M8EngineConfig {
    S232Daf::EngineConfig baseCfg{};
    GsfPriorConfig gsf{};
    MarkedPoissonConfig marked{};
    TrackletGx2Config trklt{};
    MlHybridConfig ml{};
    bool computeAblations{true};
};

// -----------------------------------------------------------------------------
// Pure Mathematical Utilities (GSF, Marked-Poisson, Width-Decoupled Gate, SPA)
// -----------------------------------------------------------------------------

inline double logSumExpN(const double* vals, int n) noexcept {
    if (n <= 0) return -std::numeric_limits<double>::infinity();
    double vmax = vals[0];
    for (int i = 1; i < n; ++i) {
        if (vals[i] > vmax) vmax = vals[i];
    }
    if (!std::isfinite(vmax)) return vmax;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += std::exp(vals[i] - vmax);
    }
    return vmax + std::log(std::max(sum, 1.0e-300));
}

inline int normalizedGsfPrior(const GsfPriorConfig& gsf,
                              std::array<double, kMaxGsfComponents>& alphaOut,
                              std::array<double, kMaxGsfComponents>& scaleOut,
                              std::array<double, kMaxGsfComponents>& radOut) noexcept {
    if (!gsf.enableGsf || gsf.nComponents <= 1) {
        alphaOut = {1.0, 0.0, 0.0};
        scaleOut = {1.0, 1.0, 1.0};
        radOut = {0.0, 0.0, 0.0};
        return 1;
    }
    const int nc = std::clamp(gsf.nComponents, 1, kMaxGsfComponents);
    double sumA = 0.0;
    for (int c = 0; c < nc; ++c) {
        alphaOut[static_cast<size_t>(c)] = std::max(gsf.alpha[static_cast<size_t>(c)], 1.0e-6);
        scaleOut[static_cast<size_t>(c)] = std::max(gsf.scale[static_cast<size_t>(c)], 0.1);
        radOut[static_cast<size_t>(c)] = std::max(gsf.radFrac[static_cast<size_t>(c)], 0.0);
        sumA += alphaOut[static_cast<size_t>(c)];
    }
    for (int c = 0; c < nc; ++c) {
        alphaOut[static_cast<size_t>(c)] /= sumA;
    }
    for (int c = nc; c < kMaxGsfComponents; ++c) {
        alphaOut[static_cast<size_t>(c)] = 0.0;
        scaleOut[static_cast<size_t>(c)] = 1.0;
        radOut[static_cast<size_t>(c)] = 0.0;
    }
    return nc;
}

inline double evalWidthClutterRatio(uint8_t width, const MarkedPoissonConfig& mc) noexcept {
    const size_t bin = (width <= 1u) ? 0u : std::min<size_t>(static_cast<size_t>(width - 1u), 4u);
    double sumS = 0.0, sumB = 0.0;
    for (size_t i = 0; i < 5u; ++i) {
        sumS += std::max(mc.pSigW[i], 1.0e-9);
        sumB += std::max(mc.pBkgW[i], 1.0e-9);
    }
    const double ps = std::max(mc.pSigW[bin], 1.0e-9) / sumS;
    const double pb = std::max(mc.pBkgW[bin], 1.0e-9) / sumB;
    return pb / ps;
}

inline double evalStereoClutterRatio(double zStereo, const MarkedPoissonConfig& mc) noexcept {
    if (!std::isfinite(zStereo) || zStereo < 0.0) return 1.0;
    size_t bin = 5u;
    for (size_t i = 0; i < 5u; ++i) {
        if (zStereo < mc.zStEdges[i]) {
            bin = i;
            break;
        }
    }
    double sumS = 0.0, sumB = 0.0;
    for (size_t i = 0; i < 6u; ++i) {
        sumS += std::max(mc.pSigZSt[i], 1.0e-9);
        sumB += std::max(mc.pBkgZSt[i], 1.0e-9);
    }
    const double ps = std::max(mc.pSigZSt[bin], 1.0e-9) / sumS;
    const double pb = std::max(mc.pBkgZSt[bin], 1.0e-9) / sumB;
    return pb / ps;
}

/**
 * Compute Marked-Poisson + Albedo + gamma-Homotopy effective clutter density rho_hat_{k,eff}.
 *
 * EXACT 0-ULP DEGENERACY GUARANTEE:
 *   When cfg.ml.gamma == 0.0, the ML branch is bypassed literally, executing the exact same
 *   FP64 instruction sequence as Pure-Math M8 regardless of mlLogOdds content!
 */
inline double computeEffectiveClutterRho(double rhoBase,
                                         uint8_t width,
                                         bool hasStereo,
                                         double zStereo,
                                         bool isAlbedoPenalized,
                                         double mlLogOdds,
                                         bool hasMlLogOdds,
                                         const M8EngineConfig& cfg) noexcept {
    double markRatio = 1.0;
    if (cfg.marked.enableMarkedPoisson) {
        const double rw = evalWidthClutterRatio(width, cfg.marked);
        const double rst = hasStereo ? evalStereoClutterRatio(zStereo, cfg.marked) : 1.0;
        markRatio = std::clamp(rw * rst, 1.0e-3, 1.0e3);
    }
    double rhoEff = rhoBase * markRatio;
    if (isAlbedoPenalized && cfg.trklt.enableTrackletSubtractor) {
        rhoEff *= cfg.trklt.albedoPenaltyScale;
    }

    // Exact 0-ULP degeneracy: literal branch skip when gamma <= 0.0!
    if (cfg.ml.gamma > 0.0 && hasMlLogOdds && std::isfinite(mlLogOdds)) {
        const double g = std::clamp(cfg.ml.gamma, 0.0, 1.0);
        const double dMax = std::max(cfg.ml.deltaMax, 1.0e-6);
        const double clipped = std::clamp(mlLogOdds, -dMax, dMax);
        const double markBlend = (markRatio > 0.0) ? std::pow(markRatio, 1.0 - g) : 1.0;
        rhoEff = rhoBase * markBlend * std::exp(-g * clipped);
        if (isAlbedoPenalized && cfg.trklt.enableTrackletSubtractor) {
            rhoEff *= cfg.trklt.albedoPenaltyScale;
        }
    }
    return std::max(rhoEff, 1.0e-6);
}

/**
 * Single-MIP width-decoupled validation gate (M8b):
 *   Prevents fat w >= 3 EM blobs from inflating gate variance sigma_cl(w)^2 to sneak into 5-sigma!
 */
inline bool passesWidthDecoupledGate(double uLoc,
                                     double uPred,
                                     uint8_t width,
                                     double varGateSingleMip,
                                     double varPred,
                                     double pitchMm,
                                     const M8EngineConfig& cfg) noexcept {
    if (!std::isfinite(uLoc) || !std::isfinite(uPred)) return false;
    const double pMm = (std::isfinite(pitchMm) && pitchMm > 0.0) ? pitchMm : kStripPitchMm;
    const double sGate = std::max(varGateSingleMip + varPred, 1.0e-12);
    const double du = std::abs(uLoc - uPred);
    if (!cfg.marked.enableWidthDecoupledGate) {
        const double sClW = S232Daf::clusterSigmaMm(width, cfg.baseCfg);
        const double sCl1 = S232Daf::clusterSigmaMm(1u, cfg.baseCfg);
        const double sFull = std::max(sGate + (sClW * sClW - sCl1 * sCl1), 1.0e-12);
        return (du * du) / sFull <= cfg.baseCfg.gateChi2;
    }
    const double deltaOverlap =
        (width <= 1u)
            ? 0.0
            : std::min(0.5 * static_cast<double>(width - 1u) * pMm, cfg.marked.overlapCapMm);
    const double rGate = std::max(0.0, du - deltaOverlap);
    return (rGate * rGate) / sGate <= cfg.baseCfg.gateChi2;
}

/**
 * 2-centroid sub-cluster splitting for straddling wide clusters (w >= 3) shared by two tracks.
 */
inline bool computeSubCentroidForStraddlingCluster(double uLoc,
                                                   uint8_t width,
                                                   double pitchMm,
                                                   double uPredMy,
                                                   double uPredOther,
                                                   bool hasCompetitorNear,
                                                   const M8EngineConfig& cfg,
                                                   double& uEffOut,
                                                   double& sigmaEffOut) noexcept {
    uEffOut = uLoc;
    sigmaEffOut = S232Daf::clusterSigmaMm(width, cfg.baseCfg);
    if (!cfg.marked.enableSubCentroidSplit || width < 3u || !hasCompetitorNear) {
        return false;
    }
    const double pMm = (std::isfinite(pitchMm) && pitchMm > 0.0) ? pitchMm : kStripPitchMm;
    const double fullSpan = static_cast<double>(width) * pMm;
    if (std::abs(uPredMy - uLoc) > fullSpan || std::abs(uPredOther - uLoc) > fullSpan) {
        return false;
    }
    const double subShift = 0.25 * static_cast<double>(width - 1u) * pMm;
    const double uMinus = uLoc - subShift;
    const double uPlus = uLoc + subShift;
    if (std::abs(uPredMy - uPredOther) > 1.0e-6) {
        uEffOut = (uPredMy <= uPredOther) ? uMinus : uPlus;
    } else {
        uEffOut = (std::abs(uPredMy - uMinus) <= std::abs(uPredMy - uPlus)) ? uMinus : uPlus;
    }
    sigmaEffOut = (fullSpan / (2.0 * std::sqrt(12.0)));
    return true;
}

// -----------------------------------------------------------------------------
// 6-Sweep 2-Slot Williams-Lau / Meyer SPA-BP Factor Graph Solver (O(N_T))
// -----------------------------------------------------------------------------

struct SpaBpOutput {
    std::vector<std::vector<double>> weights; // [nTracks][nClusters]
    std::vector<double> pNull;                // [nTracks]
    std::vector<std::vector<double>> nu;      // [nClusters][nTracks]
    double maxDelta{0.0};
};

/**
 * Run damped 6-sweep Sum-Product Algorithm Belief Propagation on a single IFT plane.
 *   - beta[i][j] >= 0 is track i's unnormalized association likelihood to cluster j
 *   - beta0[i]   >  0 is track i's miss / clutter likelihood floor
 *   - clWidth[j] <= 2 -> 1-slot exclusive capacity
 *   - clWidth[j] >= 3 -> 2-slot merged capacity (exact O(N_T) elementary symmetric sum!)
 */
inline SpaBpOutput runSpaBpPlane(const std::vector<std::vector<double>>& beta,
                                 const std::vector<double>& beta0,
                                 const std::vector<uint8_t>& clWidth,
                                 int nSweeps,
                                 double damping) {
    const size_t nT = beta.size();
    const size_t nM = clWidth.size();
    SpaBpOutput out;
    out.weights.assign(nT, std::vector<double>(nM, 0.0));
    out.pNull.assign(nT, 1.0);
    out.nu.assign(nM, std::vector<double>(nT, 1.0));
    out.maxDelta = 0.0;

    if (nT == 0u || nM == 0u || beta0.size() != nT) return out;
    for (size_t i = 0; i < nT; ++i) {
        if (beta[i].size() != nM) return out;
    }

    auto safeBeta = [&](size_t i, size_t j) noexcept -> double {
        const double v = beta[i][j];
        return (std::isfinite(v) && v > 0.0) ? v : 0.0;
    };
    auto safeBeta0 = [&](size_t i) noexcept -> double {
        const double v = beta0[i];
        return (std::isfinite(v) && v > 1.0e-30) ? v : 1.0e-30;
    };

    const double damp = std::clamp(damping, 0.0, 0.5);
    const int sweeps = std::max(nSweeps, 1);

    std::vector<std::vector<double>> mu(nT, std::vector<double>(nM, 0.0));
    std::vector<double> pref(nM + 1u, 0.0), suff(nM + 1u, 0.0);
    std::vector<double> prefS1(nT + 1u, 0.0), suffS1(nT + 1u, 0.0);
    std::vector<double> prefQ2(nT + 1u, 0.0), suffQ2(nT + 1u, 0.0);

    for (int sw = 0; sw < sweeps; ++sw) {
        // Step 1: Track-to-cluster messages mu_{i->j} using O(N_M) prefix/suffix sums
        // (zero catastrophic subtraction cancellation!)
        for (size_t i = 0; i < nT; ++i) {
            const double b0 = safeBeta0(i);
            pref[0] = 0.0;
            for (size_t j = 0; j < nM; ++j) {
                pref[j + 1u] = pref[j] + safeBeta(i, j) * out.nu[j][i];
            }
            suff[nM] = 0.0;
            for (size_t j = nM; j > 0u; --j) {
                suff[j - 1u] = suff[j] + safeBeta(i, j - 1u) * out.nu[j - 1u][i];
            }
            for (size_t j = 0; j < nM; ++j) {
                const double bij = safeBeta(i, j);
                if (bij <= 0.0) {
                    mu[i][j] = 0.0;
                    continue;
                }
                const double denom = b0 + pref[j] + suff[j + 1u];
                mu[i][j] = std::min(bij / std::max(denom, 1.0e-30), 1.0e12);
            }
        }

        // Step 2: Cluster-to-track messages nu_{j->i} with 1-slot (w<=2) / 2-slot (w>=3)
        double sweepMaxDelta = 0.0;
        for (size_t j = 0; j < nM; ++j) {
            prefS1[0] = 0.0;
            prefQ2[0] = 0.0;
            for (size_t i = 0; i < nT; ++i) {
                const double mij = mu[i][j];
                prefS1[i + 1u] = prefS1[i] + mij;
                prefQ2[i + 1u] = prefQ2[i] + mij * mij;
            }
            suffS1[nT] = 0.0;
            suffQ2[nT] = 0.0;
            for (size_t i = nT; i > 0u; --i) {
                const double mij = mu[i - 1u][j];
                suffS1[i - 1u] = suffS1[i] + mij;
                suffQ2[i - 1u] = suffQ2[i] + mij * mij;
            }

            const bool isTwoSlot = (clWidth[j] >= 3u);
            for (size_t i = 0; i < nT; ++i) {
                const double s1 = prefS1[i] + suffS1[i + 1u];
                double nuRaw = 1.0;
                if (!isTwoSlot) {
                    nuRaw = 1.0 / (1.0 + s1);
                } else {
                    const double q2 = prefQ2[i] + suffQ2[i + 1u];
                    const double s2 = std::max(0.0, 0.5 * (s1 * s1 - q2));
                    nuRaw = (1.0 + s1) / (1.0 + s1 + s2);
                }
                const double nuNew = (1.0 - damp) * nuRaw + damp * out.nu[j][i];
                const double diff = std::abs(nuNew - out.nu[j][i]);
                if (diff > sweepMaxDelta) sweepMaxDelta = diff;
                out.nu[j][i] = nuNew;
            }
        }
        out.maxDelta = sweepMaxDelta;
    }

    // Final exact soft marginal probabilities
    for (size_t i = 0; i < nT; ++i) {
        const double b0 = safeBeta0(i);
        double norm = b0;
        for (size_t j = 0; j < nM; ++j) {
            norm += safeBeta(i, j) * out.nu[j][i];
        }
        out.pNull[i] = b0 / norm;
        for (size_t j = 0; j < nM; ++j) {
            out.weights[i][j] = (safeBeta(i, j) * out.nu[j][i]) / norm;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Stereo Partner Matching & 3-Layer Straight-Tracklet / Schur Common-Vertex M8c
// -----------------------------------------------------------------------------

struct StereoMatchInfo {
    bool hasStereo{false};
    int32_t partnerClusterIdx{-1};
    double xStMm{0.0};
    double yStMm{0.0};
    double zStMm{kPivotZMm};
    double dxStMm{0.0};
    double dyStMm{0.0};
    double sigmaXStMm{1.0};
    double sigmaYStMm{1.0};
    double pullDxStereo{10.0};
    double pullDyStereo{10.0};
};

inline bool solveStereoPairIntersection(const WaferFrame& wf1,
                                        double u1,
                                        double sigU1,
                                        const WaferFrame& wf2,
                                        double u2,
                                        double sigU2,
                                        const Vec3d& rayCenterAtMidZ,
                                        const Vec3d& rayDir,
                                        double varXPred,
                                        double varYPred,
                                        double& xStOut,
                                        double& yStOut,
                                        double& sigXOut,
                                        double& sigYOut) noexcept {
    // Intersect nominal ray with both wafers to obtain exact oblique projection vectors
    const double den1 = rayDir.dot(wf1.nHat);
    const double den2 = rayDir.dot(wf2.nHat);
    if (std::abs(den1) < 1.0e-9 || std::abs(den2) < 1.0e-9) return false;
    const double s1 = (wf1.center - rayCenterAtMidZ).dot(wf1.nHat) / den1;
    const double s2 = (wf2.center - rayCenterAtMidZ).dot(wf2.nHat) / den2;
    const Vec3d r1 = rayCenterAtMidZ + s1 * rayDir;
    const Vec3d r2 = rayCenterAtMidZ + s2 * rayDir;
    const double uPred1 = (r1 - wf1.center).dot(wf1.uHat);
    const double uPred2 = (r2 - wf2.center).dot(wf2.uHat);
    const Vec3d aU1 = wf1.uHat - (rayDir.dot(wf1.uHat) / den1) * wf1.nHat;
    const Vec3d aU2 = wf2.uHat - (rayDir.dot(wf2.uHat) / den2) * wf2.nHat;

    Mat2d M;
    M(0, 0) = aU1[0];
    M(0, 1) = aU1[1];
    M(1, 0) = aU2[0];
    M(1, 1) = aU2[1];
    const double det = M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0);
    if (!std::isfinite(det) || std::abs(det) < 1.0e-4) return false;

    const Mat2d Minv = M.inverse();
    const Vec2d rhs(u1 - uPred1, u2 - uPred2);
    const Vec2d dxy = Minv * rhs;

    const Vec3d r1New = r1 + Vec3d(dxy[0], dxy[1], 0.0);
    const Vec3d r2New = r2 + Vec3d(dxy[0], dxy[1], 0.0);
    const double v1 = (r1New - wf1.center).dot(wf1.vHat);
    const double v2 = (r2New - wf2.center).dot(wf2.vHat);
    if (std::abs(v1) > wf1.halfLengthV + 1.5 || std::abs(v2) > wf2.halfLengthV + 1.5) {
        return false;
    }

    xStOut = rayCenterAtMidZ[0] + dxy[0];
    yStOut = rayCenterAtMidZ[1] + dxy[1];
    const double varXMeas = Minv(0, 0) * Minv(0, 0) * sigU1 * sigU1 +
                            Minv(0, 1) * Minv(0, 1) * sigU2 * sigU2;
    const double varYMeas = Minv(1, 0) * Minv(1, 0) * sigU1 * sigU1 +
                            Minv(1, 1) * Minv(1, 1) * sigU2 * sigU2;
    sigXOut = std::sqrt(std::max(varXMeas + varXPred, 1.0e-6));
    sigYOut = std::sqrt(std::max(varYMeas + varYPred, 1.0e-6));
    return std::isfinite(xStOut) && std::isfinite(yStOut);
}

inline std::vector<StereoMatchInfo> computeStereoMatchesForSeed(
    const LinearizedPbTransport& lt,
    const Vec7d& theta0,
    const Mat7d& cov0,
    const std::vector<WaferFrame>& wafers,
    const std::vector<IftCluster233>& clusters,
    const std::array<std::vector<int>, kNumIftPlanes>& planeClusters,
    const M8EngineConfig& cfg) {
    std::vector<StereoMatchInfo> out(clusters.size());
    Vec3d rPb0, tIft0;
    S232Daf::evalIftRayFromTheta(lt, theta0, rPb0, tIft0);
    const double slabFactor = (kLPbMm * kLPbMm) / 12.0;

    auto evalPairPredVars = [&](double zMid, double& varXOut, double& varYOut) noexcept {
        const double sPair = zMid - kZPbCenterMm;
        RowVec7d hx = RowVec7d::Zero();
        hx.head<5>() = lt.jacS1ToPbCenter.row(0) + sPair * lt.jacS1ToPbCenter.row(2);
        hx[5] = sPair;
        RowVec7d hy = RowVec7d::Zero();
        hy.head<5>() = lt.jacS1ToPbCenter.row(1) + sPair * lt.jacS1ToPbCenter.row(3);
        hy[6] = sPair;
        varXOut = std::max((hx * cov0 * hx.transpose())(0, 0) + slabFactor * lt.qThetaPb(0, 0), 1.0e-6);
        varYOut = std::max((hy * cov0 * hy.transpose())(0, 0) + slabFactor * lt.qThetaPb(1, 1), 1.0e-6);
    };

    for (int k = 0; k < kNumIftPlanes; ++k) {
        const int L = k / 2;
        const int kOpp = 2 * L + (1 - (k % 2));

        for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
            const auto& cl = clusters[static_cast<size_t>(cIdx)];
            if (cl.waferIdx < 0) continue;
            const WaferFrame& wf1 = wafers[static_cast<size_t>(cl.waferIdx)];
            const double sig1 = S232Daf::clusterSigmaMm(cl.width, cfg.baseCfg);

            StereoMatchInfo best;
            double bestScore = std::numeric_limits<double>::infinity();

            for (int cOpp : planeClusters[static_cast<size_t>(kOpp)]) {
                const auto& cl2 = clusters[static_cast<size_t>(cOpp)];
                if (cl2.waferIdx < 0) continue;
                const WaferFrame& wf2 = wafers[static_cast<size_t>(cl2.waferIdx)];
                // Require spatial proximity of wafers (same or adjacent module)
                if (std::abs(wf1.center[0] - wf2.center[0]) > wf1.halfLengthV + wf2.halfLengthV + 4.0) continue;
                if (std::abs(wf1.center[1] - wf2.center[1]) > wf1.halfWidthU + wf2.halfWidthU + 4.0) continue;

                // Evaluate at exact pair midpoint zMid to eliminate 12.8 mm within-layer wafer stagger bias!
                const double zMid = 0.5 * (wf1.center[2] + wf2.center[2]);
                const Vec3d posPair = rPb0 + (zMid - kZPbCenterMm) * tIft0;
                double varXPair = 1.0, varYPair = 1.0;
                evalPairPredVars(zMid, varXPair, varYPair);

                const double sig2 = S232Daf::clusterSigmaMm(cl2.width, cfg.baseCfg);
                double xSt = 0.0, ySt = 0.0, sigX = 1.0, sigY = 1.0;
                if (!solveStereoPairIntersection(
                        wf1, cl.uLoc, sig1, wf2, cl2.uLoc, sig2,
                        posPair, tIft0, varXPair, varYPair, xSt, ySt, sigX, sigY)) {
                    continue;
                }
                const double dx = xSt - posPair[0];
                const double dy = ySt - posPair[1];
                const double pullX = std::abs(dx) / sigX;
                const double denomY = std::sqrt(std::max(sig1 * sig1 + sig2 * sig2 + varYPair, 1.0e-6));
                const double pullY = std::abs(dy) / denomY;
                // Select best stereo partner primarily by non-bending x consistency!
                const double score = pullX + 0.05 * pullY;
                if (score < bestScore) {
                    bestScore = score;
                    best.hasStereo = true;
                    best.partnerClusterIdx = cOpp;
                    best.xStMm = xSt;
                    best.yStMm = ySt;
                    best.zStMm = zMid;
                    best.dxStMm = dx;
                    best.dyStMm = dy;
                    best.sigmaXStMm = sigX;
                    best.sigmaYStMm = sigY;
                    best.pullDxStereo = std::min(pullX, 25.0);
                    best.pullDyStereo = std::min(pullY, 25.0);
                }
            }
            out[static_cast<size_t>(cIdx)] = best;
        }
    }
    return out;
}

struct IftTracklet {
    Vec4d state4{Vec4d::Zero()}; // (x0, y0, tx, ty) at z_pivot = -1860.15 mm
    Mat4d cov4{Mat4d::Identity()};
    std::array<int32_t, kNumIftPlanes> hitIdx{-1, -1, -1, -1, -1, -1};
    uint8_t nPlanes{0};
    uint8_t nLayers{0};
    double chi2Int{0.0};
    double ndof{0.0};
    double chi2Red{0.0};
    bool isCompetingHadron{false};
    double dtyPull{0.0};
    double vtxD0Mm{0.0};
    double vtxPull{0.0};
};

struct CommonVertexResult {
    bool valid{false};
    Vec3d vtx{Vec3d(0.0, 0.0, -2450.0)};
    Mat3d covVtx{Mat3d::Identity()};
    double chi2{0.0};
    double ndof{0.0};
    double chi2Red{0.0};
    uint8_t nTracksUsed{0};
    uint8_t nHadronTrkltsCompat{0};
};

inline bool fitTrackletLine4D(const std::array<int32_t, kNumIftPlanes>& hitIdx,
                              const std::vector<WaferFrame>& wafers,
                              const std::vector<IftCluster233>& clusters,
                              const M8EngineConfig& cfg,
                              Vec4d& stateOut,
                              Mat4d& covOut,
                              double& chi2Out,
                              double& ndofOut) noexcept {
    Vec4d p = stateOut;
    // Weak regularization to keep 4-plane lines well-conditioned in x
    Mat4d priorPrec = Mat4d::Zero();
    priorPrec(0, 0) = 1.0 / (200.0 * 200.0);
    priorPrec(1, 1) = 1.0 / (200.0 * 200.0);
    priorPrec(2, 2) = 1.0 / (0.35 * 0.35);
    priorPrec(3, 3) = 1.0 / (0.35 * 0.35);

    int nHits = 0;
    for (int iter = 0; iter < 2; ++iter) {
        Mat4d A = priorPrec;
        Vec4d b = -priorPrec * p;
        nHits = 0;

        const Vec3d rRef(p[0], p[1], kPivotZMm);
        const Vec3d tRef(p[2], p[3], 1.0);

        for (int k = 0; k < kNumIftPlanes; ++k) {
            const int32_t cIdx = hitIdx[static_cast<size_t>(k)];
            if (cIdx < 0) continue;
            const auto& cl = clusters[static_cast<size_t>(cIdx)];
            if (cl.waferIdx < 0) continue;
            const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
            const double den = tRef.dot(wf.nHat);
            if (std::abs(den) < 1.0e-9) continue;
            const double s = (wf.center - rRef).dot(wf.nHat) / den;
            const Vec3d rStar = rRef + s * tRef;
            const double uPred = (rStar - wf.center).dot(wf.uHat);
            const Vec3d aU = wf.uHat - (tRef.dot(wf.uHat) / den) * wf.nHat;

            Eigen::Matrix<double, 1, 4> h4;
            h4 << aU[0], aU[1], s * aU[0], s * aU[1];
            const double sig = S232Daf::clusterSigmaMm(cl.width, cfg.baseCfg);
            const double invV = 1.0 / std::max(sig * sig + cfg.baseCfg.sigmaFloorMm * cfg.baseCfg.sigmaFloorMm, 1.0e-8);
            const double resid = cl.uLoc - uPred;
            A += invV * (h4.transpose() * h4);
            b += invV * resid * h4.transpose();
            ++nHits;
        }
        if (nHits < 4) return false;

        Eigen::LLT<Mat4d> llt(0.5 * (A + A.transpose()));
        if (llt.info() != Eigen::Success) return false;
        const Vec4d dp = llt.solve(b);
        p += dp;
        if (iter == 1) {
            covOut = llt.solve(Mat4d::Identity());
        }
    }

    // Evaluate internal chi2 at converged straight line
    double chi2 = 0.0;
    const Vec3d rRef(p[0], p[1], kPivotZMm);
    const Vec3d tRef(p[2], p[3], 1.0);
    for (int k = 0; k < kNumIftPlanes; ++k) {
        const int32_t cIdx = hitIdx[static_cast<size_t>(k)];
        if (cIdx < 0) continue;
        const auto& cl = clusters[static_cast<size_t>(cIdx)];
        if (cl.waferIdx < 0) continue;
        const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
        const double den = tRef.dot(wf.nHat);
        if (std::abs(den) < 1.0e-9) return false;
        const double s = (wf.center - rRef).dot(wf.nHat) / den;
        const Vec3d rStar = rRef + s * tRef;
        const double uPred = (rStar - wf.center).dot(wf.uHat);
        const double sig = S232Daf::clusterSigmaMm(cl.width, cfg.baseCfg);
        const double invV = 1.0 / std::max(sig * sig + cfg.baseCfg.sigmaFloorMm * cfg.baseCfg.sigmaFloorMm, 1.0e-8);
        const double resid = cl.uLoc - uPred;
        chi2 += invV * resid * resid;
    }

    stateOut = p;
    chi2Out = chi2;
    ndofOut = std::max(static_cast<double>(nHits - 4), 1.0);
    return p.allFinite() && covOut.allFinite();
}

/**
 * Reconstruct up to M <= 8 non-overlapping 3-layer straight IFT tracklets in the +/-25 mm corridor
 * and classify competing non-muon DIS hadron / conversion tracklets via |dty| (AUC = 0.996).
 */
inline std::vector<IftTracklet> findIftTracklets(
    const std::vector<Track3StInput>& tracks3St,
    const std::vector<LinearizedPbTransport>& lts,
    size_t leadIdx,
    const std::vector<WaferFrame>& wafers,
    const std::vector<IftCluster233>& clusters,
    const std::array<std::vector<int>, kNumIftPlanes>& planeClusters,
    const M8EngineConfig& cfg) {
    std::vector<IftTracklet> accepted;
    if (!cfg.trklt.enableTrackletSubtractor || leadIdx >= tracks3St.size() || !tracks3St[leadIdx].valid) {
        return accepted;
    }

    const auto& ltLead = lts[leadIdx];
    Vec7d thLead = Vec7d::Zero();
    thLead.head<5>() = tracks3St[leadIdx].s1State5;
    Vec3d rPbLead, tLead;
    S232Daf::evalIftRayFromTheta(ltLead, thLead, rPbLead, tLead);

    // 1. Collect corridor clusters per plane (|du| < corridorMm, capped at maxCandPerPlane)
    struct CorrClusterInfo {
        int cIdx{-1};
        double uLoc{0.0};
        double yApprox{0.0};
        double zWf{0.0};
    };
    std::array<std::vector<int>, kNumIftPlanes> corrClusters;
    std::array<std::vector<CorrClusterInfo>, kNumIftPlanes> corrInfo;
    for (int k = 0; k < kNumIftPlanes; ++k) {
        std::vector<std::pair<double, int>> scored;
        scored.reserve(planeClusters[static_cast<size_t>(k)].size());
        for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
            const auto& cl = clusters[static_cast<size_t>(cIdx)];
            if (cl.waferIdx < 0 || !std::isfinite(cl.uLoc)) continue;
            const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
            const WaferIntersection wi = S232Daf::intersectWafer(ltLead, thLead, wf);
            if (!wi.ok) continue;
            const double du = std::abs(cl.uLoc - wi.uPred);
            if (std::isfinite(du) && du <= cfg.trklt.corridorMm) {
                scored.emplace_back(du, cIdx);
            }
        }
        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        const size_t lim = std::min<size_t>(scored.size(), static_cast<size_t>(cfg.trklt.maxCandPerPlane));
        corrClusters[static_cast<size_t>(k)].reserve(lim);
        corrInfo[static_cast<size_t>(k)].reserve(lim);
        for (size_t i = 0; i < lim; ++i) {
            const int cIdx = scored[i].second;
            const auto& cl = clusters[static_cast<size_t>(cIdx)];
            const auto& wf = wafers[static_cast<size_t>(cl.waferIdx)];
            const double yApp = wf.center[1] + cl.uLoc * wf.uHat[1];
            corrClusters[static_cast<size_t>(k)].push_back(cIdx);
            corrInfo[static_cast<size_t>(k)].push_back({cIdx, cl.uLoc, yApp, wf.center[2]});
        }
    }

    // 2. Form within-wafer stereo spacepoints on Layers L = 0, 1, 2
    //    Uses exact per-pair midpoint zMid & posPair to eliminate 12.8 mm z-stagger bias!
    struct SpacePoint {
        double x{0.0}, y{0.0}, z{0.0};
        int c0{-1}, c1{-1};
        double distLeadY{0.0};
    };
    std::array<std::vector<SpacePoint>, kNumIftLayers> layerSps;

    for (int L = 0; L < kNumIftLayers; ++L) {
        const int k0 = 2 * L;
        const int k1 = 2 * L + 1;
        std::vector<SpacePoint> sps;
        for (int c0 : corrClusters[static_cast<size_t>(k0)]) {
            const auto& cl0 = clusters[static_cast<size_t>(c0)];
            const WaferFrame& wf0 = wafers[static_cast<size_t>(cl0.waferIdx)];
            const double sig0 = S232Daf::clusterSigmaMm(cl0.width, cfg.baseCfg);
            for (int c1 : corrClusters[static_cast<size_t>(k1)]) {
                const auto& cl1 = clusters[static_cast<size_t>(c1)];
                const WaferFrame& wf1 = wafers[static_cast<size_t>(cl1.waferIdx)];
                if (std::abs(wf0.center[0] - wf1.center[0]) > wf0.halfLengthV + wf1.halfLengthV + 4.0) continue;
                if (std::abs(wf0.center[1] - wf1.center[1]) > wf0.halfWidthU + wf1.halfWidthU + 4.0) continue;
                if (std::abs(cl0.uLoc - cl1.uLoc) > 6.5 && wf0.phiMod == wf1.phiMod && wf0.etaMod == wf1.etaMod) {
                    continue;
                }
                const double zMid = 0.5 * (wf0.center[2] + wf1.center[2]);
                const Vec3d posPair = rPbLead + (zMid - kZPbCenterMm) * tLead;
                const double sig1 = S232Daf::clusterSigmaMm(cl1.width, cfg.baseCfg);
                double xSt = 0.0, ySt = 0.0, sigX = 1.0, sigY = 1.0;
                if (!solveStereoPairIntersection(
                        wf0, cl0.uLoc, sig0, wf1, cl1.uLoc, sig1,
                        posPair, tLead, 1.0, 1.0, xSt, ySt, sigX, sigY)) {
                    continue;
                }
                if (std::abs(xSt - posPair[0]) > 60.0 || std::abs(ySt - posPair[1]) > cfg.trklt.corridorMm + 5.0) {
                    continue;
                }
                sps.push_back({xSt, ySt, zMid, c0, c1, std::abs(ySt - posPair[1])});
            }
        }
        std::sort(sps.begin(), sps.end(),
                  [](const SpacePoint& a, const SpacePoint& b) { return a.distLeadY < b.distLeadY; });
        if (static_cast<int>(sps.size()) > cfg.trklt.maxSpacePointsPerLayer) {
            sps.resize(static_cast<size_t>(cfg.trklt.maxSpacePointsPerLayer));
        }
        layerSps[static_cast<size_t>(L)] = std::move(sps);
    }

    // 3. Seed straight lines from layer pairs (L0, L2), then (L0, L1), (L1, L2),
    //    using fast y-window pre-filter and skipping spacepoints already covered by 6-plane (L0, L2) lines!
    static constexpr std::array<std::pair<int, int>, 3> kLayerPairs = {{{0, 2}, {0, 1}, {1, 2}}};
    std::vector<IftTracklet> candidates;
    candidates.reserve(64);
    std::vector<uint8_t> coveredBy6Pl(clusters.size(), 0u);

    for (size_t lpIdx = 0; lpIdx < kLayerPairs.size(); ++lpIdx) {
        const auto& lp = kLayerPairs[lpIdx];
        const auto& spA = layerSps[static_cast<size_t>(lp.first)];
        const auto& spB = layerSps[static_cast<size_t>(lp.second)];
        for (const auto& a : spA) {
            if (lpIdx > 0u && coveredBy6Pl[static_cast<size_t>(a.c0)] && coveredBy6Pl[static_cast<size_t>(a.c1)]) {
                continue;
            }
            for (const auto& b : spB) {
                if (lpIdx > 0u && coveredBy6Pl[static_cast<size_t>(b.c0)] && coveredBy6Pl[static_cast<size_t>(b.c1)]) {
                    continue;
                }
                const double dz = b.z - a.z;
                if (std::abs(dz) < 5.0) continue;
                const double tx = (b.x - a.x) / dz;
                const double ty = (b.y - a.y) / dz;
                if (std::abs(tx) > 0.35 || std::abs(ty) > 0.35) continue;

                const double x0 = a.x + (kPivotZMm - a.z) * tx;
                const double y0 = a.y + (kPivotZMm - a.z) * ty;
                const Vec3d rSeed(x0, y0, kPivotZMm);
                const Vec3d tSeed(tx, ty, 1.0);

                std::array<int32_t, kNumIftPlanes> hits{-1, -1, -1, -1, -1, -1};
                hits[static_cast<size_t>(2 * lp.first)] = a.c0;
                hits[static_cast<size_t>(2 * lp.first + 1)] = a.c1;
                hits[static_cast<size_t>(2 * lp.second)] = b.c0;
                hits[static_cast<size_t>(2 * lp.second + 1)] = b.c1;

                // Collect best 1D hit on remaining planes with fast yApprox pre-filter
                for (int k = 0; k < kNumIftPlanes; ++k) {
                    if (hits[static_cast<size_t>(k)] >= 0) continue;
                    int bestC = -1;
                    double bestPull = cfg.trklt.trackletGateSigma;
                    for (const auto& ci : corrInfo[static_cast<size_t>(k)]) {
                        // Fast O(1) pre-filter before full 3D ray-wafer intersection
                        const double yPredApprox = y0 + (ci.zWf - kPivotZMm) * ty;
                        if (std::abs(ci.yApprox - yPredApprox) > 3.5) continue;
                        const auto& cl = clusters[static_cast<size_t>(ci.cIdx)];
                        const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
                        const double den = tSeed.dot(wf.nHat);
                        if (std::abs(den) < 1.0e-9) continue;
                        const double s = (wf.center - rSeed).dot(wf.nHat) / den;
                        const Vec3d rStar = rSeed + s * tSeed;
                        const Vec3d rel = rStar - wf.center;
                        if (std::abs(rel.dot(wf.vHat)) > wf.halfLengthV + 2.0) continue;
                        const double uPred = rel.dot(wf.uHat);
                        const double sig = std::hypot(S232Daf::clusterSigmaMm(cl.width, cfg.baseCfg), 0.04);
                        const double pull = std::abs(cl.uLoc - uPred) / sig;
                        if (pull < bestPull) {
                            bestPull = pull;
                            bestC = ci.cIdx;
                        }
                    }
                    hits[static_cast<size_t>(k)] = bestC;
                }

                uint8_t nPl = 0u;
                std::array<bool, 3> layHit{false, false, false};
                for (int k = 0; k < kNumIftPlanes; ++k) {
                    if (hits[static_cast<size_t>(k)] >= 0) {
                        ++nPl;
                        layHit[static_cast<size_t>(k / 2)] = true;
                    }
                }
                const uint8_t nLay = static_cast<uint8_t>(
                    (layHit[0] ? 1 : 0) + (layHit[1] ? 1 : 0) + (layHit[2] ? 1 : 0));
                // Strictly require an over-constrained 3-layer tracklet (nLay == 3, nPl >= 5, ndof >= 1)
                // to eliminate 0-DOF 2-layer (4-plane) combinatoric ghost pairs!
                if (nPl < 5u || nLay < 3u) continue;

                Vec4d st(x0, y0, tx, ty);
                Mat4d cov4 = Mat4d::Identity();
                double chi2 = 0.0, ndof = 1.0;
                if (!fitTrackletLine4D(hits, wafers, clusters, cfg, st, cov4, chi2, ndof)) {
                    continue;
                }
                const double chi2Red = chi2 / std::max(ndof, 1.0);
                if (chi2Red > cfg.trklt.maxChi2Red) continue;

                IftTracklet tr;
                tr.state4 = st;
                tr.cov4 = cov4;
                tr.hitIdx = hits;
                tr.nPlanes = nPl;
                tr.nLayers = nLay;
                tr.chi2Int = chi2;
                tr.ndof = ndof;
                tr.chi2Red = chi2Red;
                candidates.push_back(tr);
                if (lpIdx == 0u && nPl == 6u && chi2Red < 2.0) {
                    for (int k = 0; k < kNumIftPlanes; ++k) {
                        if (hits[static_cast<size_t>(k)] >= 0) {
                            coveredBy6Pl[static_cast<size_t>(hits[static_cast<size_t>(k)])] = 1u;
                        }
                    }
                }
            }
        }
    }

    // 4. Greedy non-overlapping selection (max M <= 8, <= 2 shared hits)
    std::sort(candidates.begin(), candidates.end(),
              [](const IftTracklet& a, const IftTracklet& b) {
                  if (a.nPlanes != b.nPlanes) return a.nPlanes > b.nPlanes;
                  return a.chi2Red < b.chi2Red;
              });

    // Exact Dipole-0 propagated ty uncertainty at Pb center + Pb Highland scattering
    const Eigen::Matrix<double, 1, 5> jTyLead = ltLead.jacS1ToPbCenter.row(3);
    const double varTyLeadPre = (jTyLead * tracks3St[leadIdx].s1Cov5 * jTyLead.transpose())(0, 0) +
                                ltLead.qPrePbCenter(3, 3);
    const double sigTyPb = std::sqrt(std::max(ltLead.qThetaPb(1, 1) + varTyLeadPre, 1.0e-10));
    const double dtyThresh = std::max(
        cfg.trklt.compDtySigmaMult * sigTyPb, cfg.trklt.compDtyMinMrad * 1.0e-3);

    for (auto& cand : candidates) {
        if (static_cast<int>(accepted.size()) >= cfg.trklt.maxTracklets) break;
        bool overlaps = false;
        for (const auto& acc : accepted) {
            int shared = 0;
            for (int k = 0; k < kNumIftPlanes; ++k) {
                if (cand.hitIdx[static_cast<size_t>(k)] >= 0 &&
                    cand.hitIdx[static_cast<size_t>(k)] == acc.hitIdx[static_cast<size_t>(k)]) {
                    ++shared;
                }
            }
            if (shared > 2) {
                overlaps = true;
                break;
            }
        }
        if (overlaps) continue;

        // Classify competing DIS hadron / EM tracklet via |dty| vs lead 3ST
        const double dty = std::abs(cand.state4[3] - tLead[1]);
        cand.dtyPull = std::log1p(dty / sigTyPb);

        bool matchesAny3St = false;
        const double dzPiv = kPivotZMm - kZPbCenterMm;
        for (size_t t = 0; t < tracks3St.size(); ++t) {
            if (!tracks3St[t].valid) continue;
            Vec7d thT = Vec7d::Zero();
            thT.head<5>() = tracks3St[t].s1State5;
            Vec3d rPbT, tIftT;
            S232Daf::evalIftRayFromTheta(lts[t], thT, rPbT, tIftT);
            const double yT = rPbT[1] + dzPiv * tIftT[1];
            const Eigen::Matrix<double, 1, 5> jTyT = lts[t].jacS1ToPbCenter.row(3);
            const double varTyT = (jTyT * tracks3St[t].s1Cov5 * jTyT.transpose())(0, 0) +
                                  lts[t].qPrePbCenter(3, 3) + lts[t].qThetaPb(1, 1);
            const Eigen::Matrix<double, 1, 5> jYT =
                lts[t].jacS1ToPbCenter.row(1) + dzPiv * lts[t].jacS1ToPbCenter.row(3);
            const double varYT = (jYT * tracks3St[t].s1Cov5 * jYT.transpose())(0, 0) +
                                 (dzPiv * dzPiv + (kLPbMm * kLPbMm) / 12.0) * lts[t].qThetaPb(1, 1);
            const double tolTy = std::max(3.0e-3, 3.5 * std::sqrt(std::max(varTyT, 1.0e-10)));
            const double tolY = std::max(1.5, 3.5 * std::sqrt(std::max(varYT, 1.0e-6)));
            if (std::abs(cand.state4[3] - tIftT[1]) < tolTy &&
                std::abs(cand.state4[1] - yT) < tolY) {
                matchesAny3St = true;
                break;
            }
        }
        cand.isCompetingHadron = (!matchesAny3St) && (dty > dtyThresh);
        accepted.push_back(cand);
    }

    return accepted;
}

/**
 * Block-Arrow 3x3 Schur-Complement Common Tungsten-Vertex Gx2 Fit (Blobel 2006):
 *   Jointly fits the lead 3ST seed + all M accepted IFT tracklets to a common upstream vertex
 *   v = (x_v, y_v, z_v) in [-3100, -1900] mm with exact 2x2 slope Schur elimination and
 *   2 Huber IRLS steps (< 15 us/event).
 */
inline CommonVertexResult fitCommonTungstenVertexSchur(
    const Track3StInput& leadTrk,
    const LinearizedPbTransport& ltLead,
    std::vector<IftTracklet>& tracklets,
    const M8EngineConfig& cfg) noexcept {
    CommonVertexResult res;
    if (!leadTrk.valid || tracklets.empty()) return res;

    // Build unified list of 4D rays at z_pivot: [0]=lead 3ST ray, [1..M]=tracklets
    struct VtxTrack4 {
        Vec4d p{Vec4d::Zero()};
        Mat4d W{Mat4d::Identity()};
        Vec2d tau{Vec2d::Zero()};
        double huberW{1.0};
        int trackletIdx{-1};
    };

    std::vector<VtxTrack4> vtrks;
    vtrks.reserve(tracklets.size() + 1u);

    // Lead 3ST ray + covariance at z_pivot
    Vec7d th0 = Vec7d::Zero();
    th0.head<5>() = leadTrk.s1State5;
    const Mat7d cov0 = S232Daf::buildPriorCov7(leadTrk, ltLead);
    Vec3d rPb0, tIft0;
    S232Daf::evalIftRayFromTheta(ltLead, th0, rPb0, tIft0);
    const double dzPiv = kPivotZMm - kZPbCenterMm;

    Eigen::Matrix<double, 4, 7> J4 = Eigen::Matrix<double, 4, 7>::Zero();
    J4.row(0).head<5>() = ltLead.jacS1ToPbCenter.row(0) + dzPiv * ltLead.jacS1ToPbCenter.row(2);
    J4(0, 5) = dzPiv;
    J4.row(1).head<5>() = ltLead.jacS1ToPbCenter.row(1) + dzPiv * ltLead.jacS1ToPbCenter.row(3);
    J4(1, 6) = dzPiv;
    J4.row(2).head<5>() = ltLead.jacS1ToPbCenter.row(2);
    J4(2, 5) = 1.0;
    J4.row(3).head<5>() = ltLead.jacS1ToPbCenter.row(3);
    J4(3, 6) = 1.0;
    Mat4d covLead4 = 0.5 * (J4 * cov0 * J4.transpose() + (J4 * cov0 * J4.transpose()).transpose());
    covLead4.topLeftCorner<2, 2>() += ((kLPbMm * kLPbMm) / 12.0) * ltLead.qThetaPb;
    covLead4 += 1.0e-10 * Mat4d::Identity();

    Eigen::LLT<Mat4d> lltLead(covLead4);
    if (lltLead.info() != Eigen::Success) return res;

    VtxTrack4 vt0;
    vt0.p << rPb0[0] + dzPiv * tIft0[0], rPb0[1] + dzPiv * tIft0[1], tIft0[0], tIft0[1];
    vt0.W = lltLead.solve(Mat4d::Identity());
    vt0.tau = vt0.p.tail<2>();
    vt0.trackletIdx = -1;
    vtrks.push_back(vt0);

    for (size_t m = 0; m < tracklets.size(); ++m) {
        Mat4d cm = 0.5 * (tracklets[m].cov4 + tracklets[m].cov4.transpose()) + 1.0e-10 * Mat4d::Identity();
        Eigen::LLT<Mat4d> lltM(cm);
        if (lltM.info() != Eigen::Success) continue;
        VtxTrack4 vtm;
        vtm.p = tracklets[m].state4;
        vtm.W = lltM.solve(Mat4d::Identity());
        vtm.tau = vtm.p.tail<2>();
        vtm.trackletIdx = static_cast<int>(m);
        vtrks.push_back(vtm);
    }
    if (vtrks.size() < 2u) return res;

    // Initialize vertex along lead 3ST ray at tungsten-target midpoint z_prior
    const double zPrior = cfg.trklt.vtxZPriorMm;
    Vec3d vPrior(vt0.p[0] + (zPrior - kPivotZMm) * vt0.p[2],
                 vt0.p[1] + (zPrior - kPivotZMm) * vt0.p[3],
                 zPrior);
    Mat3d Cvv0Inv = Mat3d::Zero();
    Cvv0Inv(0, 0) = 1.0 / (cfg.trklt.vtxXyPriorSigmaMm * cfg.trklt.vtxXyPriorSigmaMm);
    Cvv0Inv(1, 1) = 1.0 / (cfg.trklt.vtxXyPriorSigmaMm * cfg.trklt.vtxXyPriorSigmaMm);
    Cvv0Inv(2, 2) = 1.0 / (cfg.trklt.vtxZPriorSigmaMm * cfg.trklt.vtxZPriorSigmaMm);

    Vec3d v = vPrior;
    Mat3d HSchurFinal = Cvv0Inv;

    // 3 Gauss-Newton + 2 Huber IRLS steps (5 total iterations)
    for (int iter = 0; iter < 5; ++iter) {
        const double dz = kPivotZMm - v[2];
        Mat3d HSchur = Cvv0Inv;
        Vec3d gSchur = Cvv0Inv * (vPrior - v);

        std::vector<Eigen::Matrix<double, 3, 2>> GvtList(vtrks.size());
        std::vector<Mat2d> HttInvList(vtrks.size());
        std::vector<Vec2d> btList(vtrks.size());

        for (size_t i = 0; i < vtrks.size(); ++i) {
            const auto& vt = vtrks[i];
            Vec4d hPred;
            hPred << v[0] + dz * vt.tau[0], v[1] + dz * vt.tau[1], vt.tau[0], vt.tau[1];
            const Vec4d r = vt.p - hPred;

            Eigen::Matrix<double, 4, 3> A = Eigen::Matrix<double, 4, 3>::Zero();
            A(0, 0) = 1.0;
            A(0, 2) = -vt.tau[0];
            A(1, 1) = 1.0;
            A(1, 2) = -vt.tau[1];

            Eigen::Matrix<double, 4, 2> B = Eigen::Matrix<double, 4, 2>::Zero();
            B(0, 0) = dz;
            B(1, 1) = dz;
            B(2, 0) = 1.0;
            B(3, 1) = 1.0;

            const Mat3d Gvv = A.transpose() * vt.W * A;
            const Eigen::Matrix<double, 3, 2> Gvt = A.transpose() * vt.W * B;
            const Mat2d Htt = B.transpose() * vt.W * B + 1.0e-12 * Mat2d::Identity();
            const Vec3d bv = A.transpose() * vt.W * r;
            const Vec2d bt = B.transpose() * vt.W * r;

            const Mat2d HttInv = Htt.inverse();
            GvtList[i] = Gvt;
            HttInvList[i] = HttInv;
            btList[i] = bt;

            const double w = vt.huberW;
            HSchur += w * (Gvv - Gvt * HttInv * Gvt.transpose());
            gSchur += w * (bv - Gvt * HttInv * bt);
        }

        Eigen::LLT<Mat3d> lltV(0.5 * (HSchur + HSchur.transpose()) + 1.0e-10 * Mat3d::Identity());
        if (lltV.info() != Eigen::Success) break;
        const Vec3d dv = lltV.solve(gSchur);
        const Vec3d vPrev = v;
        v += dv;
        v[2] = std::clamp(v[2], cfg.trklt.vtxZMinMm, cfg.trklt.vtxZMaxMm);
        const Vec3d dvEff = v - vPrev;
        HSchurFinal = HSchur;

        for (size_t i = 0; i < vtrks.size(); ++i) {
            const Vec2d dtau = HttInvList[i] * (btList[i] - GvtList[i].transpose() * dvEff);
            vtrks[i].tau += dtau;
        }

        // Update Huber weights on final 2 IRLS iterations (delta = 2.5 sigma)
        if (iter >= 2) {
            const double dzCur = kPivotZMm - v[2];
            for (size_t i = 0; i < vtrks.size(); ++i) {
                Vec4d hPred;
                hPred << v[0] + dzCur * vtrks[i].tau[0], v[1] + dzCur * vtrks[i].tau[1],
                    vtrks[i].tau[0], vtrks[i].tau[1];
                const Vec4d r = vtrks[i].p - hPred;
                const double chi2i = std::max((r.transpose() * vtrks[i].W * r)(0, 0), 0.0);
                const double pull = std::sqrt(chi2i);
                vtrks[i].huberW = (pull > 2.5) ? (2.5 / pull) : 1.0;
            }
        }
    }

    Eigen::LLT<Mat3d> lltFin(0.5 * (HSchurFinal + HSchurFinal.transpose()) + 1.0e-10 * Mat3d::Identity());
    if (lltFin.info() != Eigen::Success) return res;

    res.valid = true;
    res.vtx = v;
    res.covVtx = lltFin.solve(Mat3d::Identity());
    res.nTracksUsed = static_cast<uint8_t>(std::min<size_t>(vtrks.size(), 255u));

    const double dzFin = kPivotZMm - v[2];
    double totalChi2 = 0.0;
    uint8_t nHadCompat = 0u;
    for (size_t i = 0; i < vtrks.size(); ++i) {
        Vec4d hPred;
        hPred << v[0] + dzFin * vtrks[i].tau[0], v[1] + dzFin * vtrks[i].tau[1],
            vtrks[i].tau[0], vtrks[i].tau[1];
        const Vec4d r = vtrks[i].p - hPred;
        totalChi2 += vtrks[i].huberW * std::max((r.transpose() * vtrks[i].W * r)(0, 0), 0.0);

        if (vtrks[i].trackletIdx >= 0) {
            auto& tr = tracklets[static_cast<size_t>(vtrks[i].trackletIdx)];
            const double xAtV = tr.state4[0] + (v[2] - kPivotZMm) * tr.state4[2];
            const double yAtV = tr.state4[1] + (v[2] - kPivotZMm) * tr.state4[3];
            const double dxV = xAtV - v[0];
            const double dyV = yAtV - v[1];
            const double d0 = std::hypot(dxV, dyV);

            const double dZv = v[2] - kPivotZMm;
            Eigen::Matrix<double, 2, 4> Jxy;
            Jxy << 1.0, 0.0, dZv, 0.0,
                   0.0, 1.0, 0.0, dZv;
            Mat2d covD0 = Jxy * tr.cov4 * Jxy.transpose() + res.covVtx.topLeftCorner<2, 2>();
            covD0 = 0.5 * (covD0 + covD0.transpose()) + 0.04 * Mat2d::Identity();
            const Vec2d dVec(dxV, dyV);
            Eigen::LLT<Mat2d> lltD0(covD0);
            double pullRaw = d0 / std::sqrt(std::max(0.5 * (covD0(0, 0) + covD0(1, 1)), 0.04));
            if (lltD0.info() == Eigen::Success) {
                pullRaw = std::sqrt(std::max((dVec.transpose() * lltD0.solve(dVec))(0, 0), 0.0));
            }
            tr.vtxD0Mm = d0;
            tr.vtxPull = std::log1p(pullRaw);
            if (tr.isCompetingHadron && pullRaw < 5.0) {
                ++nHadCompat;
            }
        }
    }

    res.chi2 = totalChi2;
    res.ndof = std::max(2.0 * static_cast<double>(vtrks.size()) - 3.0, 1.0);
    res.chi2Red = res.chi2 / res.ndof;
    res.nHadronTrkltsCompat = nHadCompat;
    return res;
}

// -----------------------------------------------------------------------------
// Exact 3-Component Moliere + Radiative GSF Solver (M8a)
// -----------------------------------------------------------------------------

struct GsfPlaneCand {
    int32_t cIdx{-1};
    int32_t waferIdx{-1};
    uint8_t width{1};
    double uLoc{0.0};        // Possibly sub-centroid shifted for straddling w>=3
    double uLin{0.0};
    double yObs{0.0};
    double varNoSlab{1.0};   // Measurement variance EXCLUDING Pb thick-slab (L^2/12)*Q_c
    double varInt{1.0};      // Pure internal cluster+floor variance
    double weight{0.0};
    double spaNu{1.0};       // Final SPA-BP competition factor nu_{j->i} in [0, 1]
    double rhoEff{1.0e-3};
    bool usedSubCentroid{false};
    RowVec7d hU{RowVec7d::Zero()};
    RowVec6d jAlphaU{RowVec6d::Zero()};
    Vec2d aPerp{Vec2d::Zero()};
    WaferIntersection wi;

    double varForComponent(const Mat2d& qThetaC) const noexcept {
        const double vSlab = ((kLPbMm * kLPbMm) / 12.0) * (aPerp.transpose() * qThetaC * aPerp)(0, 0);
        return std::max(varNoSlab + (std::isfinite(vSlab) && vSlab > 0.0 ? vSlab : 0.0), 1.0e-8);
    }
};

struct GsfComponentFit {
    bool valid{false};
    double priorAlpha{1.0};
    double postAlpha{0.0};
    double scaleS{1.0};
    double deltaEGeV{0.190};
    double lnEvidence{-1.0e30};
    double lnBfIft{0.0};
    Vec7d theta{Vec7d::Zero()};
    Mat7d covDaf{Mat7d::Zero()};
    Mat7d covPdaf{Mat7d::Zero()};
    Mat7d lambdaMat{Mat7d::Identity()};
    Mat2d qThetaC{Mat2d::Identity()};
};

struct GsfSolveOutput {
    bool valid{false};
    int nComp{3};
    std::array<GsfComponentFit, kMaxGsfComponents> comp{};
    Vec7d thetaGsf{Vec7d::Zero()};
    Mat7d covGsfDaf{Mat7d::Zero()};
    Mat7d covGsfPdaf{Mat7d::Zero()};
    double chi2KinkGsf{0.0};
    double lnBfGsf{0.0};
    double pIftGsf{0.0};
    double pGsfQpos{0.5};
    double coreProb{1.0};
    double shoulderProb{0.0};
    double tailProb{0.0};
    double deltaEGsfGeV{0.190};
};

namespace detail {

inline double logDetFromLlt7(const Eigen::LLT<Mat7d>& llt) noexcept {
    double ld = 0.0;
    const auto& L = llt.matrixL();
    for (int i = 0; i < 7; ++i) {
        ld += std::log(std::max(L(i, i), 1.0e-300));
    }
    return 2.0 * ld;
}

inline void computeLopoForGsfCands(const std::vector<GsfPlaneCand>& pk,
                                   const Mat7d& lambdaMat,
                                   const Mat7d& covPost,
                                   const Vec7d& dTheta,
                                   const Vec7d& dThetaLin,
                                   const Mat2d& qThetaRef,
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
        const double vc = c.varForComponent(qThetaRef);
        const double wv = c.weight / vc;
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
            const double wv = c.weight / c.varForComponent(qThetaRef);
            lamMinusK -= wv * (c.hU.transpose() * c.hU);
            rhsMinusK -= (wv * c.yObs) * c.hU.transpose();
        }
        Mat7d covMk;
        if (S232Daf::invertSpd7(lamMinusK, covMk)) {
            const Vec7d dThetaMk = covMk * rhsMinusK;
            for (size_t j = 0; j < pk.size(); ++j) {
                uPredOut[j] = pk[j].uLin + (pk[j].hU * (dThetaMk - dThetaLin))(0, 0);
                varPredOut[j] = std::max((pk[j].hU * covMk * pk[j].hU.transpose())(0, 0), 0.0);
            }
            return;
        }
    }

    const double uPostRef = uLinRef + (hRef * (dTheta - dThetaLin))(0, 0);
    const double uEff = (qPlane > 1.0e-15) ? (sumWvu / qPlane) : uPostRef;
    const S232Daf::LopoPrediction smLopo = S232Daf::computeShermanMorrisonLopo(
        Vec7d::Zero(), covPost, hRef, uPostRef, qPlane, uEff);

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

}  // namespace detail

/**
 * Solve exact 3-component Moliere + Radiative GSF given converged hit weights {w_{kj}},
 * computing exact marginal log-evidence, Bar-Shalom PDAF spread per component,
 * moment-matched SPD total-variance covariance, chi2_kink_gsf, ln_bf_gsf, and P_GSF(q=+1).
 */
inline GsfSolveOutput solveGsfComponents(
    const Track3StInput& trk,
    const LinearizedPbTransport& lt,
    const Vec7d& theta0,
    const Mat5d& s1Cov5Inv,
    const Vec7d& dThetaLin,
    const std::array<std::vector<GsfPlaneCand>, kNumIftPlanes>& cands,
    const std::array<double, kNumIftPlanes>& pNull,
    const std::array<double, kNumIftPlanes>& epsEff,
    const std::vector<WaferFrame>& wafers,
    const M8EngineConfig& cfg,
    bool computeSeqBf = true,
    double studentTGammaPb = 1.0) noexcept {
    GsfSolveOutput out;
    std::array<double, kMaxGsfComponents> alpha{}, scale{}, radFrac{};
    const int nc = normalizedGsfPrior(cfg.gsf, alpha, scale, radFrac);
    out.nComp = nc;
    const bool useStudentTPrior =
        (!cfg.gsf.enableGsf && studentTGammaPb > 1.0e-6 && studentTGammaPb < 1.0);

    const double qopPb = lt.xPbCenterRef[4];
    const double pPre = (std::abs(qopPb) > 1.0e-9) ? (1.0 / std::abs(qopPb)) : 1.0e4;
    const double tx = lt.xPbCenterRef[2];
    const double ty = lt.xPbCenterRef[3];
    const double pg = S232Daf::chi2GateProb1D(cfg.baseCfg.gateChi2);

    std::array<double, kMaxGsfComponents> lnPostUnnorm{};
    int nValidComp = 0;

    std::vector<double> uPredK, varPredK;

    for (int c = 0; c < nc; ++c) {
        auto& cf = out.comp[static_cast<size_t>(c)];
        cf.priorAlpha = alpha[static_cast<size_t>(c)];
        cf.scaleS = scale[static_cast<size_t>(c)];

        const double fRadEff = (pPre > cfg.gsf.radPThresholdGeV) ? radFrac[static_cast<size_t>(c)] : 0.0;
        cf.deltaEGeV = S232Daf::pbMeanEnergyLossGeV(pPre) + fRadEff * pPre;
        const double pMidC = pPre + 0.5 * cf.deltaEGeV;

        Mat2d qBaseC = lt.qThetaPb;
        if (fRadEff > 0.0) {
            qBaseC = S232Daf::computeScatteringQTheta(
                pMidC, kPbRadLenNom * std::max(cfg.baseCfg.pbX0Scale, 1.0e-3), tx, ty);
        }
        // Keep thick-slab lateral variance at nominal Q_Pb for student_t6 while relaxing kink prior precision
        cf.qThetaC = (cf.scaleS * cf.scaleS) * qBaseC;
        const Mat2d qThetaPriorInv =
            useStudentTPrior ? Mat2d(studentTGammaPb * lt.qThetaPbInv) : Mat2d(cf.qThetaC.inverse());
        const Mat2d qThetaPriorCov =
            useStudentTPrior ? Mat2d((1.0 / studentTGammaPb) * lt.qThetaPb) : cf.qThetaC;

        // Exact prior precision Lambda_{0,c} = blockdiag(C_{S1}^{-1}, Q_{Pb,prior,c}^{-1})
        Mat7d lam0 = Mat7d::Zero();
        lam0.topLeftCorner<5, 5>() = s1Cov5Inv;
        lam0.bottomRightCorner<2, 2>() = qThetaPriorInv;
        Eigen::LLT<Mat7d> llt0(0.5 * (lam0 + lam0.transpose()));
        if (llt0.info() != Eigen::Success) continue;

        Mat7d lamC = lam0;
        Vec7d rhsC = Vec7d::Zero();
        double sumWLogV = 0.0;

        for (int k = 0; k < kNumIftPlanes; ++k) {
            for (const auto& pc : cands[static_cast<size_t>(k)]) {
                if (pc.weight <= 1.0e-12) continue;
                const double vc = pc.varForComponent(cf.qThetaC);
                const double wv = pc.weight / vc;
                lamC += wv * (pc.hU.transpose() * pc.hU);
                rhsC += (wv * pc.yObs) * pc.hU.transpose();
                sumWLogV += pc.weight * std::log(vc);
            }
        }

        Mat7d lamSym = 0.5 * (lamC + lamC.transpose());
        Eigen::LLT<Mat7d> lltC(lamSym);
        if (lltC.info() != Eigen::Success) {
            for (double eps : {1.0e-12, 1.0e-10, 1.0e-8}) {
                Mat7d lamReg = lamSym + eps * Mat7d::Identity();
                Eigen::LLT<Mat7d> lltReg(lamReg);
                if (lltReg.info() == Eigen::Success) {
                    lamSym = lamReg;
                    lltC = lltReg;
                    break;
                }
            }
        }
        if (lltC.info() != Eigen::Success) continue;

        cf.lambdaMat = lamSym;
        const Vec7d dTh = lltC.solve(rhsC);
        cf.covDaf = lltC.solve(Mat7d::Identity());
        cf.covDaf = 0.5 * (cf.covDaf + cf.covDaf.transpose());
        cf.theta = theta0 + dTh;

        // Exact marginal log-evidence:
        //   ln L_c = -0.5 * [ dTh^T * lam0 * dTh + sum w*(y - h*dTh)^2 / V_c
        //                     + ln det(lamC) - ln det(lam0) + sum w * ln(V_c) ]
        const double priorQuad = (dTh.transpose() * lam0 * dTh)(0, 0);
        double measQuad = 0.0;
        for (int k = 0; k < kNumIftPlanes; ++k) {
            for (const auto& pc : cands[static_cast<size_t>(k)]) {
                if (pc.weight <= 1.0e-12) continue;
                const double vc = pc.varForComponent(cf.qThetaC);
                const double resid = pc.yObs - (pc.hU * dTh)(0, 0);
                measQuad += (pc.weight / vc) * resid * resid;
            }
        }
        const double lnDetLamC = detail::logDetFromLlt7(lltC);
        const double lnDetLam0 = detail::logDetFromLlt7(llt0);
        cf.lnEvidence = -0.5 * (priorQuad + measQuad + (lnDetLamC - lnDetLam0) + sumWLogV);

        // Exact Bar-Shalom PDAF spread-of-innovations covariance per component
        Mat7d covPdaf = cf.covDaf;
        const Vec7d dThC = cf.theta - theta0;
        for (int k = 0; k < kNumIftPlanes; ++k) {
            const auto& pk = cands[static_cast<size_t>(k)];
            if (pk.empty()) continue;

            double sumW = 0.0;
            double sumWV = 0.0;
            double bestW = -1.0;
            RowVec7d hRef = RowVec7d::Zero();
            for (const auto& pc : pk) {
                const double vc = pc.varForComponent(cf.qThetaC);
                sumW += pc.weight;
                sumWV += pc.weight / vc;
                if (pc.weight > bestW) {
                    bestW = pc.weight;
                    hRef = pc.hU;
                }
            }
            if (sumW <= 1.0e-9 || sumWV <= 1.0e-15) continue;

            detail::computeLopoForGsfCands(
                pk, cf.lambdaMat, cf.covDaf, dThC, dThetaLin, cf.qThetaC, uPredK, varPredK);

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
                const double hS = std::max((hRef * cf.covDaf * hRef.transpose())(0, 0), 0.0);
                const double gainDenom = std::max(vUnit + (1.0 - sumW) * hS, 1.0e-8);
                const Vec7d Kk = (cf.covDaf * hRef.transpose()) / gainDenom;
                covPdaf += spreadVar * (Kk * Kk.transpose());
            }
        }
        cf.covPdaf = 0.5 * (covPdaf + covPdaf.transpose());

        // Exact component sequential log Bayes factor ln_BF_{IFT,c} (with SPA-BP competition factor spaNu!)
        if (computeSeqBf) {
            Vec7d seqTheta = theta0;
            Mat7d seqCov = Mat7d::Zero();
            seqCov.topLeftCorner<5, 5>() = 0.5 * (trk.s1Cov5 + trk.s1Cov5.transpose());
            seqCov.bottomRightCorner<2, 2>() = qThetaPriorCov;

            double lnBf = 0.0;
            for (int k = kNumIftPlanes - 1; k >= 0; --k) {
                const double epsK = epsEff[static_cast<size_t>(k)];
                const double missProb = std::max(1.0 - epsK * pg, 1.0e-9);
                const auto& pk = cands[static_cast<size_t>(k)];

                double hitRatioSum = 0.0;
                struct SeqItem {
                    RowVec7d hU;
                    double resid;
                    double var;
                    double weight;
                };
                std::vector<SeqItem> updItems;
                updItems.reserve(pk.size());

                for (const auto& pc : pk) {
                    if (pc.waferIdx < 0) continue;
                    const WaferFrame& wf = wafers[static_cast<size_t>(pc.waferIdx)];
                    const WaferIntersection wi = S232Daf::intersectWafer(lt, seqTheta, wf);
                    if (!wi.ok) continue;
                    const double vc = pc.varForComponent(cf.qThetaC);
                    const double varPred = std::max((wi.hU * seqCov * wi.hU.transpose())(0, 0), 0.0);
                    const double sSeq = std::max(vc + varPred, 1.0e-10);
                    const double rSeq = pc.uLoc - wi.uPred;
                    const double d2Seq = (rSeq * rSeq) / sSeq;
                    if (d2Seq <= cfg.baseCfg.gateChi2) {
                        const double nuComp = std::clamp(pc.spaNu, 0.0, 1.0);
                        hitRatioSum += nuComp * (std::max(epsK, 1.0e-9) /
                                                 (pc.rhoEff * std::sqrt(kTwoPi * sSeq))) *
                                       std::exp(-0.5 * d2Seq);
                    }
                    if (pc.weight > 1.0e-6) {
                        updItems.push_back({wi.hU, rSeq, vc, pc.weight});
                    }
                }
                lnBf += std::log(missProb + hitRatioSum);

                if (!updItems.empty()) {
                    const Vec7d seqTheta0 = seqTheta;
                    for (const auto& it : updItems) {
                        const double rCur = it.resid - (it.hU * (seqTheta - seqTheta0))(0, 0);
                        const double vEff = it.var / it.weight;
                        const double varPred = std::max((it.hU * seqCov * it.hU.transpose())(0, 0), 0.0);
                        const double sEff = std::max(vEff + varPred, 1.0e-10);
                        S232Daf::josephRank1Update(seqTheta, seqCov, it.hU, rCur, vEff, sEff);
                    }
                }
            }
            cf.lnBfIft = lnBf;
        }

        cf.valid = true;
        lnPostUnnorm[static_cast<size_t>(c)] = std::log(cf.priorAlpha) + cf.lnEvidence;
        ++nValidComp;
    }

    if (nValidComp == 0) return out;

    // Normalize Bayesian posterior component weights via log-sum-exp
    std::array<double, kMaxGsfComponents> validLns{};
    std::array<int, kMaxGsfComponents> validIdx{};
    int nv = 0;
    for (int c = 0; c < nc; ++c) {
        if (out.comp[static_cast<size_t>(c)].valid) {
            validLns[static_cast<size_t>(nv)] = lnPostUnnorm[static_cast<size_t>(c)];
            validIdx[static_cast<size_t>(nv)] = c;
            ++nv;
        }
    }
    const double lsePost = logSumExpN(validLns.data(), nv);
    for (int i = 0; i < nv; ++i) {
        const int c = validIdx[static_cast<size_t>(i)];
        out.comp[static_cast<size_t>(c)].postAlpha = std::exp(validLns[static_cast<size_t>(i)] - lsePost);
    }

    // Exact moment-matched state & total-variance SPD covariances (Fruhwirth 1997)
    out.thetaGsf.setZero();
    out.deltaEGsfGeV = 0.0;
    for (int c = 0; c < nc; ++c) {
        const auto& cf = out.comp[static_cast<size_t>(c)];
        if (!cf.valid) continue;
        out.thetaGsf += cf.postAlpha * cf.theta;
        out.deltaEGsfGeV += cf.postAlpha * cf.deltaEGeV;
    }

    out.covGsfDaf.setZero();
    out.covGsfPdaf.setZero();
    for (int c = 0; c < nc; ++c) {
        const auto& cf = out.comp[static_cast<size_t>(c)];
        if (!cf.valid) continue;
        const Vec7d diff = cf.theta - out.thetaGsf;
        const Mat7d spread = diff * diff.transpose();
        out.covGsfDaf += cf.postAlpha * (cf.covDaf + spread);
        out.covGsfPdaf += cf.postAlpha * (cf.covPdaf + spread);
    }
    out.covGsfDaf = 0.5 * (out.covGsfDaf + out.covGsfDaf.transpose());
    out.covGsfPdaf = 0.5 * (out.covGsfPdaf + out.covGsfPdaf.transpose());

    // Mixture sequential log Bayes factor ln_BF_gsf = ln(sum_c alpha_c * exp(ln_BF_c))
    if (computeSeqBf) {
        std::array<double, kMaxGsfComponents> bfTerms{};
        for (int i = 0; i < nv; ++i) {
            const int c = validIdx[static_cast<size_t>(i)];
            const auto& cf = out.comp[static_cast<size_t>(c)];
            bfTerms[static_cast<size_t>(i)] = std::log(cf.priorAlpha) + cf.lnBfIft;
        }
        out.lnBfGsf = logSumExpN(bfTerms.data(), nv);
        const double pi0 = std::clamp(cfg.baseCfg.bmaPriorPi0, 1.0e-6, 1.0 - 1.0e-6);
        out.pIftGsf = S232Daf::safeSigmoid(out.lnBfGsf + std::log(pi0 / (1.0 - pi0)));
    }

    // Exact GSF kink consistency variable chi2_kink_gsf
    {
        const Vec2d omegaGsf = out.thetaGsf.tail<2>();
        const double d0Sq = std::max((omegaGsf.transpose() * lt.qThetaPbInv * omegaGsf)(0, 0), 0.0);
        std::array<double, kMaxGsfComponents> numTerms{}, denTerms{};
        for (int i = 0; i < nv; ++i) {
            const int c = validIdx[static_cast<size_t>(i)];
            const auto& cf = out.comp[static_cast<size_t>(c)];
            const double s2 = cf.scaleS * cf.scaleS;
            const double lnW = std::log(cf.priorAlpha) - std::log(s2);
            denTerms[static_cast<size_t>(i)] = lnW;
            numTerms[static_cast<size_t>(i)] = lnW - 0.5 * (d0Sq / s2);
        }
        const double lnNum = logSumExpN(numTerms.data(), nv);
        const double lnDen = logSumExpN(denTerms.data(), nv);
        out.chi2KinkGsf = std::max(0.0, -2.0 * (lnNum - lnDen));
    }

    // Exact non-Gaussian charge-sign posterior P_GSF(q_true = +1)
    {
        double pGsfCond = 0.0;
        for (int c = 0; c < nc; ++c) {
            const auto& cf = out.comp[static_cast<size_t>(c)];
            if (!cf.valid) continue;
            const double sigKc = std::sqrt(std::max(cf.covPdaf(4, 4), 1.0e-18));
            pGsfCond += cf.postAlpha * S232Daf::normalCdf(cf.theta[4] / sigKc);
        }
        const double sigK3 = std::sqrt(std::max(trk.s1Cov5(4, 4), 1.0e-18));
        const double p3StPos = S232Daf::normalCdf(trk.s1State5[4] / sigK3);
        out.pGsfQpos = std::clamp(out.pIftGsf * pGsfCond + (1.0 - out.pIftGsf) * p3StPos, 0.0, 1.0);
    }

    out.coreProb = out.comp[0].valid ? out.comp[0].postAlpha : 0.0;
    out.shoulderProb = (nc >= 2 && out.comp[1].valid) ? out.comp[1].postAlpha : 0.0;
    out.tailProb = (nc >= 3 && out.comp[2].valid)
                       ? out.comp[2].postAlpha
                       : ((nc == 2 && out.comp[1].valid) ? out.comp[1].postAlpha : 0.0);
    out.valid = true;
    return out;
}

// -----------------------------------------------------------------------------
// Exact 14-Feature Context-Only Tier-1 Extractor (ZERO cl_time_bin / raw du / nc0!)
// -----------------------------------------------------------------------------

struct MlClusterContext {
    int32_t clusterIdx{-1};
    uint64_t compactId{0};
    uint8_t plane6{0};
    std::array<float, S233Blinding::kNumMlCtx14Features> ctx14{};
    float pull0Diag{0.0f};               // Diagnostic ONLY (NEVER in Context-Only M9-Hybrid!)
    std::array<float, 5> geomEdge5{};    // (z_mm, plane6, stereo_sign, u_rel_mm, y_est_mm)
    int8_t label5{-1};                   // -1 on Data; 0..4 on MC
    uint8_t truthOrigin{0};
    int32_t truthBc{0};
    uint8_t truthNPart{0};
};

struct EventMlContextExport {
    std::array<float, 4> seed4{};        // (ln(p_3st/100), |tx_3st|, |ty_3st|, n_planes_5sig/6)
    std::array<float, 3> seedSigmas{};   // (sigma_x_st_mm, sigma_ty_pb_rad, ty_3st_pb)
    std::vector<MlClusterContext> clusters;
};

inline int8_t mapClusterLabel5(const IftCluster233& cl,
                               bool isMc,
                               int32_t lead3stTruthBcS123) noexcept {
    if (!isMc) return int8_t{-1};
    // Class 0: Signal Seed Muon
    if (cl.truthBc != 0 && lead3stTruthBcS123 != 0 &&
        cl.truthBc == lead3stTruthBcS123 && std::abs(cl.truthPdg) == 13) {
        return int8_t{0};
    }
    // Use Schema 23301 6-code parent-lineage truthOrigin when populated
    if (cl.truthOrigin == 2u) return int8_t{1}; // Primary/Target DIS Charged Hadron
    if (cl.truthOrigin == 3u) return int8_t{2}; // EM Shower / Conversion e+/-
    if (cl.truthOrigin == 4u) return int8_t{3}; // Muon Knock-on delta-ray
    if (cl.truthOrigin == 5u || cl.truthOrigin == 0u) return int8_t{4}; // Pb-Albedo / Noise
    // Fallback if truthOrigin == 1 for a non-seed muon
    return int8_t{4};
}

inline EventMlContextExport extractMlContext14ForEvent(
    const std::vector<Track3StInput>& tracks3St,
    const std::vector<LinearizedPbTransport>& lts,
    size_t leadIdx,
    const std::array<double, kNumIftPlanes>& leadRhoHat,
    const std::vector<WaferFrame>& wafers,
    const std::vector<IftCluster233>& clusters,
    const std::array<std::vector<int>, kNumIftPlanes>& planeClusters,
    const std::vector<StereoMatchInfo>& stereoInfo,
    const std::vector<IftTracklet>& tracklets,
    const CommonVertexResult& vertex,
    const M8EngineConfig& cfg,
    bool isMc,
    int32_t lead3stTruthBcS123) {
    EventMlContextExport exp;
    if (leadIdx >= tracks3St.size() || !tracks3St[leadIdx].valid) return exp;

    const auto& leadTrk = tracks3St[leadIdx];
    const auto& ltLead = lts[leadIdx];
    Vec7d thLead = Vec7d::Zero();
    thLead.head<5>() = leadTrk.s1State5;
    const Mat7d covLead = S232Daf::buildPriorCov7(leadTrk, ltLead);

    Vec3d rPb0, tIft0;
    S232Daf::evalIftRayFromTheta(ltLead, thLead, rPb0, tIft0);

    const double kapLead = leadTrk.s1State5[4];
    const double p3stGeV = (std::abs(kapLead) > 1.0e-9) ? (1.0 / std::abs(kapLead)) : 1.0e4;
    const Eigen::Matrix<double, 1, 5> jTyLead = ltLead.jacS1ToPbCenter.row(3);
    const double varTyLeadPre = (jTyLead * leadTrk.s1Cov5 * jTyLead.transpose())(0, 0) +
                                ltLead.qPrePbCenter(3, 3);
    const double sigTyPb = std::sqrt(std::max(ltLead.qThetaPb(1, 1) + varTyLeadPre, 1.0e-10));
    auto safeF = [](double v, float fb = 0.0f) noexcept -> float {
        return std::isfinite(v) ? static_cast<float>(v) : fb;
    };

    // Estimate median stereo x uncertainty at z_pivot for IFT-SeedFormer edge tensor
    const double dzPiv = kPivotZMm - kZPbCenterMm;
    RowVec7d hxPiv = RowVec7d::Zero();
    hxPiv.head<5>() = ltLead.jacS1ToPbCenter.row(0) + dzPiv * ltLead.jacS1ToPbCenter.row(2);
    hxPiv[5] = dzPiv;
    const double varXPiv = (hxPiv * covLead * hxPiv.transpose())(0, 0) +
                           ((kLPbMm * kLPbMm) / 12.0) * ltLead.qThetaPb(0, 0);
    const double sigXStNom = std::sqrt(std::max(varXPiv + (0.021 * 0.021) / (2.0 * 0.020 * 0.020), 0.1));

    // Pre-build map from clusterIdx -> best matching tracklet index
    std::vector<int> clToTrklt(clusters.size(), -1);
    for (size_t m = 0; m < tracklets.size(); ++m) {
        for (int k = 0; k < kNumIftPlanes; ++k) {
            const int32_t cIdx = tracklets[m].hitIdx[static_cast<size_t>(k)];
            if (cIdx >= 0 && static_cast<size_t>(cIdx) < clToTrklt.size()) {
                if (clToTrklt[static_cast<size_t>(cIdx)] < 0) {
                    clToTrklt[static_cast<size_t>(cIdx)] = static_cast<int>(m);
                }
            }
        }
    }

    // Precompute lead and secondary 3ST prior states
    std::vector<Vec7d> secThetas;
    std::vector<Mat7d> secCovs;
    std::vector<size_t> secIdx;
    for (size_t t = 0; t < tracks3St.size(); ++t) {
        if (t == leadIdx || !tracks3St[t].valid) continue;
        Vec7d thT = Vec7d::Zero();
        thT.head<5>() = tracks3St[t].s1State5;
        secThetas.push_back(thT);
        secCovs.push_back(S232Daf::buildPriorCov7(tracks3St[t], lts[t]));
        secIdx.push_back(t);
    }

    // Gather corridor clusters (|du| < mlCorridorMm), count planes with >=1 5-sigma hit
    struct CandEntry {
        double absDu;
        int cIdx;
        WaferIntersection wi;
        double pull0;
    };
    std::vector<CandEntry> corridor;
    corridor.reserve(64);
    std::array<bool, kNumIftPlanes> planeHas5Sig{};

    for (int k = 0; k < kNumIftPlanes; ++k) {
        for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
            const auto& cl = clusters[static_cast<size_t>(cIdx)];
            if (cl.waferIdx < 0) continue;
            const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
            const WaferIntersection wi = S232Daf::intersectWafer(ltLead, thLead, wf);
            if (!wi.ok) continue;
            const double du = std::abs(cl.uLoc - wi.uPred);
            if (!std::isfinite(du) || du > cfg.ml.mlCorridorMm) continue;

            const double vMeas1 = S232Daf::computeMeasurementVariance(wi, ltLead, 1u, cfg.baseCfg);
            const double vPred0 = std::max((wi.hU * covLead * wi.hU.transpose())(0, 0), 0.0);
            const double sig0 = std::sqrt(std::max(vMeas1 + vPred0, 1.0e-8));
            const double pull0 = du / sig0;
            if (passesWidthDecoupledGate(cl.uLoc, wi.uPred, cl.width, vMeas1, vPred0, wf.pitchMm, cfg)) {
                planeHas5Sig[static_cast<size_t>(k)] = true;
            }
            corridor.push_back({du, cIdx, wi, pull0});
        }
    }

    int nPl5Sig = 0;
    for (int k = 0; k < kNumIftPlanes; ++k) {
        if (planeHas5Sig[static_cast<size_t>(k)]) ++nPl5Sig;
    }

    exp.seed4 = {
        static_cast<float>(std::log(std::max(p3stGeV, 1.0) / 100.0)),
        static_cast<float>(std::abs(leadTrk.s1State5[2])),
        static_cast<float>(std::abs(leadTrk.s1State5[3])),
        static_cast<float>(static_cast<double>(nPl5Sig) / 6.0)
    };
    exp.seedSigmas = {
        static_cast<float>(sigXStNom),
        static_cast<float>(sigTyPb),
        static_cast<float>(tIft0[1])
    };

    // Sort by |du| and cap at maxExportClustersPerEvent (128)
    std::sort(corridor.begin(), corridor.end(),
              [](const CandEntry& a, const CandEntry& b) { return a.absDu < b.absDu; });
    if (static_cast<int>(corridor.size()) > cfg.ml.maxExportClustersPerEvent) {
        corridor.resize(static_cast<size_t>(cfg.ml.maxExportClustersPerEvent));
    }

    exp.clusters.reserve(corridor.size());
    for (const auto& ce : corridor) {
        const auto& cl = clusters[static_cast<size_t>(ce.cIdx)];
        const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
        const int k = cl.plane6;

        // Feature 1: plane_norm = k / 5.0
        const double fPlaneNorm = static_cast<double>(k) / 5.0;

        // Feature 2: stereo_sign = sign(uHat.x / uHat.y) in {-1, +1}
        double fStereoSign = (k % 2 == 0) ? 1.0 : -1.0;
        if (std::abs(wf.uHat[1]) > 1.0e-6) {
            fStereoSign = ((wf.uHat[0] / wf.uHat[1]) >= 0.0) ? 1.0 : -1.0;
        }

        // Feature 3: cl_width_clip = min(w, 8) / 8.0
        const double fWidthClip = std::min(static_cast<double>(cl.width), 8.0) / 8.0;

        // Feature 4: is_merged_w3 = 1_{w >= 3}
        const double fIsMergedW3 = (cl.width >= 3u) ? 1.0 : 0.0;

        // Feature 5: wafer_edge_norm = clamp((halfWidthU - |u_loc|) / 5.0, 0.0, 1.0)
        const double fWaferEdge = std::clamp((wf.halfWidthU - std::abs(cl.uLoc)) / 5.0, 0.0, 1.0);

        // Features 6, 7, 8: has_stereo, pull_dy_stereo, pull_dx_stereo
        const auto& sm = stereoInfo[static_cast<size_t>(ce.cIdx)];
        const double fHasStereo = sm.hasStereo ? 1.0 : 0.0;
        const double fPullDyStereo = sm.hasStereo ? std::min(sm.pullDyStereo, 15.0) : 10.0;
        const double fPullDxStereo = sm.hasStereo ? std::min(sm.pullDxStereo, 15.0) : 10.0;

        // Features 9, 10, 11, 12: tracklet & common-vertex features
        // Untracked hits use high sentinel fTrkltDtyPull = 10.0 matching MONOTONE_CONSTRAINTS_CTX14[10] = -1!
        const int trkIdx = clToTrklt[static_cast<size_t>(ce.cIdx)];
        double fTrkltHas4pl = 0.0;
        double fTrkltChi2Red = 1.0;
        double fTrkltDtyPull = 10.0;
        double fTrkltVtxPull = 10.0;
        if (trkIdx >= 0) {
            const auto& tr = tracklets[static_cast<size_t>(trkIdx)];
            fTrkltHas4pl = (tr.nPlanes >= 4u) ? 1.0 : 0.0;
            fTrkltChi2Red = std::min(tr.chi2Red, 10.0) / 10.0;
            fTrkltDtyPull = std::min(tr.dtyPull, 10.0);
            fTrkltVtxPull = vertex.valid ? std::min(tr.vtxPull, 10.0) : 0.0;
        }

        // Feature 13: iso_dnn_rho = min(d_nn * rho_hat_k, 5.0) / 5.0 (multiplicity-invariant!)
        double dNn = 50.0;
        for (int otherIdx : planeClusters[static_cast<size_t>(k)]) {
            if (otherIdx == ce.cIdx) continue;
            const auto& clO = clusters[static_cast<size_t>(otherIdx)];
            if (clO.waferIdx != cl.waferIdx) continue;
            const double dd = std::abs(clO.uLoc - cl.uLoc);
            if (dd < dNn) dNn = dd;
        }
        const double rhoK = std::max(leadRhoHat[static_cast<size_t>(k)], cfg.baseCfg.rhoMinMmInv);
        const double fIsoDnnRho = std::min(dNn * rhoK, 5.0) / 5.0;

        // Feature 14: comp_3st_ratio = tanh(min_{m!=0}(pull_m) / (pull_0 + 0.5)) (1.0 if n_3st==1!)
        double fComp3stRatio = 1.0;
        if (!secIdx.empty()) {
            double minSecPull = 1.0e6;
            for (size_t s = 0; s < secIdx.size(); ++s) {
                const auto& ltS = lts[secIdx[s]];
                const WaferIntersection wiS = S232Daf::intersectWafer(ltS, secThetas[s], wf);
                if (!wiS.ok) continue;
                const double vMeasS = S232Daf::computeMeasurementVariance(wiS, ltS, 1u, cfg.baseCfg);
                const double vPredS = std::max((wiS.hU * secCovs[s] * wiS.hU.transpose())(0, 0), 0.0);
                const double pullS = std::abs(cl.uLoc - wiS.uPred) / std::sqrt(std::max(vMeasS + vPredS, 1.0e-8));
                if (pullS < minSecPull) minSecPull = pullS;
            }
            if (minSecPull < 1.0e5) {
                fComp3stRatio = std::tanh(minSecPull / (ce.pull0 + 0.5));
            }
        }

        MlClusterContext mc;
        mc.clusterIdx = ce.cIdx;
        mc.compactId = cl.compactId;
        mc.plane6 = cl.plane6;
        mc.ctx14 = {
            safeF(fPlaneNorm, 0.0f),
            safeF(fStereoSign, 1.0f),
            safeF(fWidthClip, 0.125f),
            safeF(fIsMergedW3, 0.0f),
            safeF(fWaferEdge, 0.0f),
            safeF(fHasStereo, 0.0f),
            safeF(fPullDyStereo, 10.0f),
            safeF(fPullDxStereo, 10.0f),
            safeF(fTrkltHas4pl, 0.0f),
            safeF(fTrkltChi2Red, 1.0f),
            safeF(fTrkltDtyPull, 10.0f),
            safeF(fTrkltVtxPull, 10.0f),
            safeF(fIsoDnnRho, 1.0f),
            safeF(fComp3stRatio, 1.0f)
        };
        mc.pull0Diag = safeF(std::min(ce.pull0, 50.0), 50.0f);

        // Compact 5D per-hit geometric vector at exact wafer zStar (transporting yStMm from zStMm -> zStar!)
        const double yEstMm = sm.hasStereo
                                  ? (sm.yStMm + (ce.wi.zStar - sm.zStMm) * tIft0[1])
                                  : (ce.wi.rStar[1] + (cl.uLoc - ce.wi.uPred) * wf.uHat[1]);
        mc.geomEdge5 = {
            safeF(ce.wi.zStar, static_cast<float>(kPivotZMm)),
            static_cast<float>(k),
            safeF(fStereoSign, 1.0f),
            safeF(cl.uLoc - ce.wi.uPred, 0.0f),
            safeF(yEstMm, 0.0f)
        };
        mc.label5 = mapClusterLabel5(cl, isMc, lead3stTruthBcS123);
        mc.truthOrigin = cl.truthOrigin;
        mc.truthBc = cl.truthBc;
        mc.truthNPart = cl.truthNPart;
        exp.clusters.push_back(mc);
    }

    return exp;
}

// -----------------------------------------------------------------------------
// Stage 233 Track & Event Output Structures
// -----------------------------------------------------------------------------

struct TrackM8Result {
    bool valid{false};

    // Unified Stage-232-compatible output holding the active M8 / M9-Hybrid state & kinematics
    S232Daf::TrackDafResult base{};

    // --- M8a: 3-Comp Moliere + Radiative GSF fields ---
    double gsfKappa{0.0};
    double gsfSigmaKappaDaf{0.0};
    double gsfSigmaKappaPdaf{0.0};
    double gsfSigmaKappaSpread{0.0};
    double gsfKappaBma{0.0};
    double gsfSigmaKappaBma{0.0};
    double pGsfQpos{0.5};
    double gsfCoreProb{1.0};
    double gsfShoulderProb{0.0};
    double gsfTailProb{0.0};
    double chi2KinkGsf{0.0};
    double lnBfGsf{0.0};
    double pIftGsf{0.0};

    // --- M8b: SPA-BP & Sub-Centroid diagnostics ---
    double spaMaxDelta{0.0};
    uint8_t spaNSubCentroids{0};

    // --- M8c: Tracklet & Schur Common-Vertex diagnostics ---
    uint8_t nCompHadronTrklts{0};
    uint8_t vtxNHadronTrklts{0};
    uint8_t vtxValid{0};
    double vtxXMm{0.0};
    double vtxYMm{0.0};
    double vtxZMm{0.0};
    double vtxChi2Red{0.0};
    uint8_t nAlbedoPenalized{0};

    // --- Nested Ablation Rungs (populated when cfg.computeAblations == true) ---
    double m7KappaBma{0.0};
    double m7SigmaKappaBma{0.0};
    double m7LnBfIft{0.0};
    double m7PIft{0.0};
    double m7NEff{0.0};
    std::array<int32_t, kNumIftPlanes> m7BestClusterIdx{-1, -1, -1, -1, -1, -1};
    std::array<double, kNumIftPlanes> m7PlaneWeightSum{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    double m8aKappa{0.0};
    double m8aSigmaKappa{0.0};
    double m8aPGsfQpos{0.5};

    double m8bKappa{0.0};
    double m8bSigmaKappa{0.0};
    double m8bLnBfIft{0.0};
    double m8bPIft{0.0};
    double m8bNEff{0.0};

    double m8cKappa{0.0};
    double m8cSigmaKappa{0.0};
    double m8cLnBfIft{0.0};
    double m8cPIft{0.0};
};

struct EventM8Output {
    std::vector<TrackM8Result> tracks;
    std::vector<IftTracklet> tracklets;
    CommonVertexResult vertex;
    EventMlContextExport mlCtx;
};

// -----------------------------------------------------------------------------
// Internal Core Solver: Runs Configured M8a/M8b/M8c/M9-Hybrid Pipeline
// -----------------------------------------------------------------------------

namespace detail {

inline double computeNoSlabVar(const WaferIntersection& wi,
                               const LinearizedPbTransport& lt,
                               double sigmaClusterMm,
                               const S232Daf::EngineConfig& baseCfg) noexcept {
    double var = sigmaClusterMm * sigmaClusterMm + baseCfg.sigmaFloorMm * baseCfg.sigmaFloorMm;

    const double vAlign = (wi.jAlphaU * baseCfg.alignCov6 * wi.jAlphaU.transpose())(0, 0);
    if (std::isfinite(vAlign) && vAlign > 0.0) var += vAlign;

    const Vec2d aPerp(wi.aU[0], wi.aU[1]);
    if (wi.zStar < kZVeto1Mm) {
        const double dV1 = kZVeto1Mm - wi.zStar;
        const double vV1 = (dV1 * dV1) * (aPerp.transpose() * lt.qThetaV1 * aPerp)(0, 0);
        if (std::isfinite(vV1) && vV1 > 0.0) var += vV1;
    }

    Eigen::Matrix<double, 1, 4> gU4;
    gU4 << wi.aU[0], wi.aU[1], wi.sParam * wi.aU[0], wi.sParam * wi.aU[1];
    const double vPre = (gU4 * lt.qPrePbCenter.topLeftCorner<4, 4>() * gU4.transpose())(0, 0);
    if (std::isfinite(vPre) && vPre > 0.0) var += vPre;

    return std::max(var, 1.0e-8);
}

inline Mat7d buildGsfMixtureEnvelopeCov0(const Track3StInput& trk,
                                         const LinearizedPbTransport& lt,
                                         const GsfPriorConfig& gsf) noexcept {
    std::array<double, kMaxGsfComponents> alpha{}, scale{}, rad{};
    const int nc = normalizedGsfPrior(gsf, alpha, scale, rad);
    double meanS2 = 0.0;
    for (int c = 0; c < nc; ++c) {
        meanS2 += alpha[static_cast<size_t>(c)] * scale[static_cast<size_t>(c)] * scale[static_cast<size_t>(c)];
    }
    meanS2 = std::max(meanS2, 1.0);
    Mat7d cov = Mat7d::Zero();
    cov.topLeftCorner<5, 5>() = 0.5 * (trk.s1Cov5 + trk.s1Cov5.transpose());
    cov.bottomRightCorner<2, 2>() = meanS2 * lt.qThetaPb;
    return cov;
}

inline void runCoreM8Pass(
    const std::vector<Track3StInput>& tracks3St,
    const std::vector<LinearizedPbTransport>& lts,
    size_t leadIdx,
    const std::vector<WaferFrame>& wafers,
    const std::array<std::vector<int>, kNumIftPlanes>& planeWafers,
    const std::vector<IftCluster233>& clusters,
    const std::array<std::vector<int>, kNumIftPlanes>& planeClusters,
    const std::vector<StereoMatchInfo>& leadStereoInfo,
    const std::vector<IftTracklet>& tracklets,
    const CommonVertexResult& vertex,
    const std::vector<uint8_t>& albedoFlag,
    const M8EngineConfig& cfg,
    std::vector<TrackM8Result>& outTracks) {
    const size_t nTracks = tracks3St.size();
    outTracks.assign(nTracks, TrackM8Result{});
    if (nTracks == 0u) return;

    const double pg = S232Daf::chi2GateProb1D(cfg.baseCfg.gateChi2);

    // Collect confirmed competing hadron tracklets for SPA-BP factor graph
    std::vector<size_t> compHadronIdx;
    if (cfg.trklt.enableTrackletSubtractor) {
        for (size_t m = 0; m < tracklets.size(); ++m) {
            if (tracklets[m].isCompetingHadron) {
                compHadronIdx.push_back(m);
            }
        }
    }
    const size_t nCompH = compHadronIdx.size();
    const uint8_t nAlbedoTotal = static_cast<uint8_t>(std::min<size_t>(
        std::count(albedoFlag.begin(), albedoFlag.end(), uint8_t{1}), 255u));

    // Per-3ST-track state & TOMHT seeding
    struct M8TrackState {
        bool valid{false};
        Vec7d theta0{Vec7d::Zero()};
        Mat7d cov0{Mat7d::Zero()};
        Mat7d cov0Gate{Mat7d::Zero()};
        Mat5d s1Cov5Inv{Mat5d::Identity()};
        std::array<double, kNumIftPlanes> pActive{};
        std::array<double, kNumIftPlanes> epsEff{};
        std::array<double, kNumIftPlanes> rhoHat{};
        std::array<int, kNumIftPlanes> primaryWaferIdx{-1, -1, -1, -1, -1, -1};
        Vec7d thetaLin{Vec7d::Zero()};
        Vec7d dThetaLin{Vec7d::Zero()};
        Mat7d covSeed{Mat7d::Zero()};
        std::array<int32_t, kNumIftPlanes> seedHit{-1, -1, -1, -1, -1, -1};
        double tomhtLlr{0.0};
        double dlnL12{0.0};
        uint8_t tomhtNHits{0};
        std::array<std::vector<GsfPlaneCand>, kNumIftPlanes> cands;
        std::array<double, kNumIftPlanes> pNull{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
        Vec7d thetaCur{Vec7d::Zero()};
        Mat7d covCur{Mat7d::Zero()};
        Mat7d lamCur{Mat7d::Identity()};
        GsfSolveOutput gsfCur{};
        double gammaPbCur{1.0};
        uint8_t nSubCentroids{0};
        double spaMaxDelta{0.0};
    };

    std::vector<M8TrackState> states(nTracks);
    std::vector<std::vector<StereoMatchInfo>> trackStereos(nTracks);
    std::vector<S232Daf::IftCluster> s232Clusters(clusters.size());
    for (size_t i = 0; i < clusters.size(); ++i) s232Clusters[i] = clusters[i].toS232Cluster();

    // Pass A: Compute active coverage, clutter, and M8b-enhanced Beam TOMHT for ALL 3ST tracks first
    // so Pass B candidate collection can use converged states[tO].thetaLin for 2-centroid checks!
    for (size_t t = 0; t < nTracks; ++t) {
        const auto& trk = tracks3St[t];
        if (!trk.valid) continue;
        auto& st = states[t];
        if (!S232Daf::invertSpd5(trk.s1Cov5, st.s1Cov5Inv)) continue;
        st.valid = true;
        st.theta0.head<5>() = trk.s1State5;
        st.theta0.tail<2>().setZero();
        st.cov0 = S232Daf::buildPriorCov7(trk, lts[t]);
        st.cov0Gate = cfg.gsf.enableGsf ? buildGsfMixtureEnvelopeCov0(trk, lts[t], cfg.gsf) : st.cov0;

        const std::vector<StereoMatchInfo>* stereoPtr = &leadStereoInfo;
        if (t != leadIdx) {
            trackStereos[t] = computeStereoMatchesForSeed(
                lts[t], st.theta0, st.cov0, wafers, clusters, planeClusters, cfg);
            stereoPtr = &trackStereos[t];
        }

        double llrAllMiss = 0.0;
        for (int k = 0; k < kNumIftPlanes; ++k) {
            int primW = -1;
            const double pAct = S232Daf::computePlaneActiveCoverage(
                lts[t], st.theta0, st.cov0, wafers, planeWafers[static_cast<size_t>(k)], primW);
            const double epsBase = std::clamp(
                cfg.baseCfg.effTp[static_cast<size_t>(k)] + cfg.baseCfg.effShift, 0.05, 0.9999);
            const double epsEff = std::clamp(epsBase * pAct, 1.0e-4, 0.9999);
            const double rhoK = S232Daf::estimateHollowAnnulusClutter(
                lts[t], st.theta0, st.cov0, wafers, planeWafers[static_cast<size_t>(k)],
                primW, s232Clusters, planeClusters[static_cast<size_t>(k)], cfg.baseCfg);
            st.pActive[static_cast<size_t>(k)] = pAct;
            st.epsEff[static_cast<size_t>(k)] = epsEff;
            st.rhoHat[static_cast<size_t>(k)] = rhoK;
            st.primaryWaferIdx[static_cast<size_t>(k)] = primW;
            llrAllMiss += std::log(std::max(1.0 - epsEff * pg, 1.0e-9));
        }

        // M8b-enhanced 6-plane Beam TOMHT (width-decoupled gate + Marked-Poisson/Hybrid rho_eff!)
        struct Branch {
            Vec7d theta{Vec7d::Zero()};
            Mat7d cov{Mat7d::Zero()};
            double llr{0.0};
            std::array<int32_t, kNumIftPlanes> hits{-1, -1, -1, -1, -1, -1};
            uint8_t nHits{0};
        };
        std::vector<Branch> beam;
        beam.reserve(static_cast<size_t>(cfg.baseCfg.beamWidth * 4));
        beam.push_back({st.theta0, st.cov0Gate, 0.0, {-1, -1, -1, -1, -1, -1}, 0u});

        for (int k = kNumIftPlanes - 1; k >= 0; --k) {
            const double epsK = st.epsEff[static_cast<size_t>(k)];
            const double rhoBase = st.rhoHat[static_cast<size_t>(k)];
            const double missPen = std::log(std::max(1.0 - epsK * pg, 1.0e-9));

            std::vector<Branch> nextBeam;
            nextBeam.reserve(beam.size() * 6);
            for (const auto& br : beam) {
                Branch missBr = br;
                missBr.llr += missPen;
                nextBeam.push_back(missBr);

                for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
                    const auto& cl = clusters[static_cast<size_t>(cIdx)];
                    if (cl.waferIdx < 0) continue;
                    const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
                    const WaferIntersection wi = S232Daf::intersectWafer(lts[t], br.theta, wf);
                    if (!wi.ok) continue;

                    const double varU = std::max((wi.hU * br.cov * wi.hU.transpose())(0, 0), 0.0);
                    const double varV = std::max((wi.hV * br.cov * wi.hV.transpose())(0, 0), 0.0);
                    if (std::abs(wi.vPred) > wf.halfLengthV + 3.5 * std::sqrt(varV + 1.0e-8)) continue;
                    if (std::abs(wi.uPred) > wf.halfWidthU + 3.5 * std::sqrt(varU + 1.0e-8)) continue;

                    const double varGate1 = S232Daf::computeMeasurementVariance(wi, lts[t], 1u, cfg.baseCfg);
                    if (!passesWidthDecoupledGate(cl.uLoc, wi.uPred, cl.width, varGate1, varU, wf.pitchMm, cfg)) {
                        continue;
                    }

                    const double varFit = S232Daf::computeMeasurementVariance(wi, lts[t], cl.width, cfg.baseCfg);
                    const double S = std::max(varFit + varU, 1.0e-12);
                    const double r = cl.uLoc - wi.uPred;
                    const double d2 = (r * r) / S;

                    const auto& sm = (*stereoPtr)[static_cast<size_t>(cIdx)];
                    const bool isAlb = (static_cast<size_t>(cIdx) < albedoFlag.size()) &&
                                       (albedoFlag[static_cast<size_t>(cIdx)] != 0u);
                    const double rhoEff = computeEffectiveClutterRho(
                        rhoBase, cl.width, sm.hasStereo, sm.pullDxStereo,
                        isAlb, cl.mlLogOdds, cl.hasMlLogOdds, cfg);
                    const double dL = std::log(std::max(epsK, 1.0e-9) /
                                               (rhoEff * std::sqrt(kTwoPi * S))) -
                                      0.5 * d2;

                    Branch child = br;
                    S232Daf::josephRank1Update(child.theta, child.cov, wi.hU, r, varFit, S);
                    child.llr += dL;
                    child.hits[static_cast<size_t>(k)] = cIdx;
                    ++child.nHits;
                    nextBeam.push_back(child);
                }
            }
            std::sort(nextBeam.begin(), nextBeam.end(),
                      [](const Branch& a, const Branch& b) { return a.llr > b.llr; });
            if (static_cast<int>(nextBeam.size()) > cfg.baseCfg.beamWidth) {
                nextBeam.resize(static_cast<size_t>(cfg.baseCfg.beamWidth));
            }
            beam = std::move(nextBeam);
        }

        const Branch& bestBr = beam.front();
        double runnerUp = llrAllMiss;
        bool foundDistinct = false;
        for (size_t i = 1; i < beam.size(); ++i) {
            int shared = 0;
            for (int k = 0; k < kNumIftPlanes; ++k) {
                if (bestBr.hits[static_cast<size_t>(k)] >= 0 &&
                    bestBr.hits[static_cast<size_t>(k)] == beam[i].hits[static_cast<size_t>(k)]) {
                    ++shared;
                }
            }
            if (shared <= 2) {
                runnerUp = beam[i].llr;
                foundDistinct = true;
                break;
            }
        }
        if (!foundDistinct && bestBr.nHits == 0u) runnerUp = bestBr.llr;

        st.thetaLin = bestBr.theta;
        st.dThetaLin = bestBr.theta - st.theta0;
        st.covSeed = bestBr.cov;
        st.seedHit = bestBr.hits;
        st.tomhtLlr = bestBr.llr;
        st.tomhtNHits = bestBr.nHits;
        st.dlnL12 = bestBr.llr - runnerUp;
        st.thetaCur = st.thetaLin;
        st.covCur = st.covSeed;
    }

    // Pass B: Collect gated plane candidates (with v-bounded 2-centroid sub-cluster splitting!)
    for (size_t t = 0; t < nTracks; ++t) {
        if (!states[t].valid) continue;
        auto& st = states[t];
        const std::vector<StereoMatchInfo>* stereoPtr =
            (t == leadIdx) ? &leadStereoInfo : &trackStereos[t];

        for (int k = 0; k < kNumIftPlanes; ++k) {
            const int32_t seedC = st.seedHit[static_cast<size_t>(k)];
            for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
                const auto& cl = clusters[static_cast<size_t>(cIdx)];
                if (cl.waferIdx < 0) continue;
                const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
                const WaferIntersection wi = S232Daf::intersectWafer(lts[t], st.thetaLin, wf);
                if (!wi.ok) continue;

                const double varU0 = std::max((wi.hU * st.cov0Gate * wi.hU.transpose())(0, 0), 0.0);
                const double varUSeed = std::max((wi.hU * st.covSeed * wi.hU.transpose())(0, 0), 0.0);
                const double varV0 = std::max((wi.hV * st.cov0Gate * wi.hV.transpose())(0, 0), 0.0);
                if (cIdx != seedC) {
                    if (std::abs(wi.vPred) > wf.halfLengthV + 3.5 * std::sqrt(varV0 + 1.0e-8)) continue;
                    if (std::abs(wi.uPred) > wf.halfWidthU + 3.5 * std::sqrt(varU0 + 1.0e-8)) continue;
                }

                const double varGate1 = S232Daf::computeMeasurementVariance(wi, lts[t], 1u, cfg.baseCfg);
                const double varPredGate = std::max(varUSeed, 0.25 * varU0);
                if (cIdx != seedC &&
                    !passesWidthDecoupledGate(cl.uLoc, wi.uPred, cl.width, varGate1, varPredGate, wf.pitchMm, cfg)) {
                    continue;
                }

                // Check for competing 3ST track (at states[tO].thetaLin) or hadron tracklet
                // strictly within the SAME wafer's v-bounds (|vPred| <= halfLengthV + 3.0 mm)!
                bool hasCompetitorNear = false;
                double uPredOther = wi.uPred;
                if (cl.width >= 3u && cfg.marked.enableSubCentroidSplit) {
                    const double pMm = (std::isfinite(wf.pitchMm) && wf.pitchMm > 0.0) ? wf.pitchMm : kStripPitchMm;
                    const double fullSpan = static_cast<double>(cl.width) * pMm;
                    double bestDist = fullSpan + 1.0;
                    for (size_t tO = 0; tO < nTracks; ++tO) {
                        if (tO == t || !states[tO].valid) continue;
                        const WaferIntersection wiO = S232Daf::intersectWafer(lts[tO], states[tO].thetaLin, wf);
                        if (wiO.ok &&
                            std::abs(wiO.vPred) <= wf.halfLengthV + 3.0 &&
                            std::abs(wiO.uPred - cl.uLoc) <= fullSpan) {
                            const double dd = std::abs(wiO.uPred - cl.uLoc);
                            if (dd < bestDist) {
                                bestDist = dd;
                                uPredOther = wiO.uPred;
                                hasCompetitorNear = true;
                            }
                        }
                    }
                    for (size_t mIdx : compHadronIdx) {
                        const auto& tr = tracklets[mIdx];
                        const Vec3d rH(tr.state4[0], tr.state4[1], kPivotZMm);
                        const Vec3d tH(tr.state4[2], tr.state4[3], 1.0);
                        const double denH = tH.dot(wf.nHat);
                        if (std::abs(denH) < 1.0e-9) continue;
                        const double sH = (wf.center - rH).dot(wf.nHat) / denH;
                        const Vec3d relH = rH + sH * tH - wf.center;
                        if (std::abs(relH.dot(wf.vHat)) > wf.halfLengthV + 3.0) continue;
                        const double uH = relH.dot(wf.uHat);
                        if (std::abs(uH - cl.uLoc) <= fullSpan) {
                            const double dd = std::abs(uH - cl.uLoc);
                            if (dd < bestDist) {
                                bestDist = dd;
                                uPredOther = uH;
                                hasCompetitorNear = true;
                            }
                        }
                    }
                }

                double uEff = cl.uLoc;
                double sigClEff = S232Daf::clusterSigmaMm(cl.width, cfg.baseCfg);
                const bool didSplit = computeSubCentroidForStraddlingCluster(
                    cl.uLoc, cl.width, wf.pitchMm, wi.uPred, uPredOther, hasCompetitorNear,
                    cfg, uEff, sigClEff);
                if (didSplit) ++st.nSubCentroids;

                const auto& sm = (*stereoPtr)[static_cast<size_t>(cIdx)];
                const bool isAlb = (static_cast<size_t>(cIdx) < albedoFlag.size()) &&
                                   (albedoFlag[static_cast<size_t>(cIdx)] != 0u);
                const double rhoEff = computeEffectiveClutterRho(
                    st.rhoHat[static_cast<size_t>(k)], cl.width, sm.hasStereo, sm.pullDxStereo,
                    isAlb, cl.mlLogOdds, cl.hasMlLogOdds, cfg);

                GsfPlaneCand pc;
                pc.cIdx = cIdx;
                pc.waferIdx = cl.waferIdx;
                pc.width = cl.width;
                pc.uLoc = uEff;
                pc.uLin = wi.uPred;
                pc.yObs = uEff - wi.uPred + (wi.hU * st.dThetaLin)(0, 0);
                pc.varNoSlab = computeNoSlabVar(wi, lts[t], sigClEff, cfg.baseCfg);
                pc.varInt = sigClEff * sigClEff + cfg.baseCfg.sigmaFloorMm * cfg.baseCfg.sigmaFloorMm;
                pc.weight = (cIdx == seedC) ? 1.0 : 0.0;
                pc.spaNu = 1.0;
                pc.rhoEff = rhoEff;
                pc.usedSubCentroid = didSplit;
                pc.hU = wi.hU;
                pc.jAlphaU = wi.jAlphaU;
                pc.aPerp = Vec2d(wi.aU[0], wi.aU[1]);
                pc.wi = wi;
                st.cands[static_cast<size_t>(k)].push_back(pc);
            }
        }
    }

    // Helper to update a single 3ST track's 7D state and cache exact per-component GSF state
    auto updateTrackState = [&](size_t t) {
        auto& st = states[t];
        if (!st.valid) return;
        if (cfg.gsf.enableGsf) {
            const GsfSolveOutput g = solveGsfComponents(
                tracks3St[t], lts[t], st.theta0, st.s1Cov5Inv, st.dThetaLin,
                st.cands, st.pNull, st.epsEff, wafers, cfg, false, 1.0);
            if (g.valid) {
                st.gsfCur = g;
                st.thetaCur = g.thetaGsf;
                st.covCur = g.covGsfDaf;
                Mat7d invCov;
                if (S232Daf::invertSpd7(st.covCur, invCov)) {
                    st.lamCur = invCov;
                }
            }
        } else {
            const Vec2d omegaPb = (st.thetaCur - st.theta0).tail<2>();
            const double chi2K = (omegaPb.transpose() * lts[t].qThetaPbInv * omegaPb)(0, 0);
            if (cfg.baseCfg.pbNu > 0.0 && cfg.baseCfg.pbNu < 1.0e5) {
                st.gammaPbCur = std::clamp((cfg.baseCfg.pbNu + 2.0) / (cfg.baseCfg.pbNu + std::max(chi2K, 0.0)),
                                           1.0e-3, 1.0);
            } else {
                st.gammaPbCur = 1.0;
            }
            Mat7d lam = Mat7d::Zero();
            lam.topLeftCorner<5, 5>() = st.s1Cov5Inv;
            lam.bottomRightCorner<2, 2>() = st.gammaPbCur * lts[t].qThetaPbInv;
            Vec7d rhs = Vec7d::Zero();
            for (int k = 0; k < kNumIftPlanes; ++k) {
                for (const auto& pc : st.cands[static_cast<size_t>(k)]) {
                    if (pc.weight <= 1.0e-12) continue;
                    const double vc = pc.varForComponent(lts[t].qThetaPb);
                    const double wv = pc.weight / vc;
                    lam += wv * (pc.hU.transpose() * pc.hU);
                    rhs += (wv * pc.yObs) * pc.hU.transpose();
                }
            }
            Mat7d covTmp;
            if (S232Daf::invertSpd7(lam, covTmp)) {
                st.lamCur = lam;
                st.covCur = covTmp;
                st.thetaCur = st.theta0 + covTmp * rhs;
                GsfSolveOutput g1;
                g1.valid = true;
                g1.nComp = 1;
                g1.comp[0].valid = true;
                g1.comp[0].priorAlpha = 1.0;
                g1.comp[0].postAlpha = 1.0;
                g1.comp[0].scaleS = 1.0;
                g1.comp[0].theta = st.thetaCur;
                g1.comp[0].covDaf = covTmp;
                g1.comp[0].covPdaf = covTmp;
                g1.comp[0].lambdaMat = lam;
                g1.comp[0].qThetaC = lts[t].qThetaPb;
                g1.thetaGsf = st.thetaCur;
                g1.covGsfDaf = covTmp;
                g1.covGsfPdaf = covTmp;
                st.gsfCur = g1;
            }
        }
    };

    for (size_t t = 0; t < nTracks; ++t) updateTrackState(t);

    // Helper: evaluate exact per-component GSF LOPO mixture predictive likelihoods (ZERO qPlane*hS >= 1 blowup!)
    auto evalGsfMixturePredLikes = [&](const M8TrackState& st,
                                       int k,
                                       double T,
                                       double invT,
                                       std::vector<double>& mixLikeOut,
                                       std::vector<double>& mixCapOut) {
        const auto& pk = st.cands[static_cast<size_t>(k)];
        mixLikeOut.assign(pk.size(), 0.0);
        mixCapOut.assign(pk.size(), 0.0);
        if (pk.empty() || !st.gsfCur.valid) return;

        std::vector<double> uPredC, varPredC;
        for (int c = 0; c < st.gsfCur.nComp; ++c) {
            const auto& cf = st.gsfCur.comp[static_cast<size_t>(c)];
            if (!cf.valid || cf.postAlpha <= 1.0e-12) continue;
            // Exact component-matched LOPO: mathematically guarantees 0 <= qPlane_c * hS_c < 1!
            computeLopoForGsfCands(
                pk, cf.lambdaMat, cf.covDaf, cf.theta - st.theta0, st.dThetaLin,
                cf.qThetaC, uPredC, varPredC);
            for (size_t j = 0; j < pk.size(); ++j) {
                const double vc = pk[j].varForComponent(cf.qThetaC);
                const double sLopoC = std::max(vc + varPredC[j], 1.0e-10);
                const double residC = pk[j].uLoc - uPredC[j];
                const double chi2C = (residC * residC) / sLopoC;
                const double normC = 1.0 / std::sqrt(kTwoPi * T * sLopoC);
                mixLikeOut[j] += cf.postAlpha * normC * std::exp(-0.5 * invT * chi2C);
                mixCapOut[j] += cf.postAlpha * normC * std::exp(-0.5 * invT * cfg.baseCfg.gateChi2);
            }
        }
    };

    // 4-step deterministic annealing with joint 6-sweep 2-slot SPA-BP across ALL 3ST + competing hadron tracklets
    const double tMin = std::clamp(cfg.baseCfg.dafTMin, 0.1, 4.0);
    const std::array<double, 4> temps = {16.0, 4.0, tMin, tMin};

    std::vector<double> mixLike, mixCap;

    for (size_t iter = 0; iter < temps.size(); ++iter) {
        const double T = temps[iter];
        const double invT = 1.0 / T;

        for (int k = 0; k < kNumIftPlanes; ++k) {
            std::vector<int32_t> uniqCIdx;
            std::vector<uint8_t> uniqWidth;
            for (size_t t = 0; t < nTracks; ++t) {
                if (!states[t].valid) continue;
                for (const auto& pc : states[t].cands[static_cast<size_t>(k)]) {
                    if (std::find(uniqCIdx.begin(), uniqCIdx.end(), pc.cIdx) == uniqCIdx.end()) {
                        uniqCIdx.push_back(pc.cIdx);
                        uniqWidth.push_back(pc.width);
                    }
                }
            }
            const size_t nM = uniqCIdx.size();
            if (nM == 0u) {
                for (size_t t = 0; t < nTracks; ++t) {
                    if (states[t].valid) states[t].pNull[static_cast<size_t>(k)] = 1.0;
                }
                continue;
            }

            if (cfg.marked.enableSpaBp) {
                const size_t nTotTracks = nTracks + nCompH;
                std::vector<std::vector<double>> beta(nTotTracks, std::vector<double>(nM, 0.0));
                std::vector<double> beta0(nTotTracks, 1.0);

                // Populate 3ST track rows using exact per-component GSF LOPO mixture likelihoods
                for (size_t t = 0; t < nTracks; ++t) {
                    if (!states[t].valid) continue;
                    auto& st = states[t];
                    const auto& pk = st.cands[static_cast<size_t>(k)];
                    const double epsK = st.epsEff[static_cast<size_t>(k)];
                    const double b0Base = std::max(1.0 - epsK * pg, 1.0e-9);
                    beta0[t] = b0Base;
                    if (pk.empty()) continue;

                    evalGsfMixturePredLikes(st, k, T, invT, mixLike, mixCap);

                    double maxGateCap = 0.0;
                    for (size_t j = 0; j < pk.size(); ++j) {
                        const double prefac = std::max(epsK, 1.0e-9) / pk[j].rhoEff;
                        const double bVal = prefac * mixLike[j];
                        const double capJ = prefac * mixCap[j];
                        if (capJ > maxGateCap) maxGateCap = capJ;

                        const auto itM = std::find(uniqCIdx.begin(), uniqCIdx.end(), pk[j].cIdx);
                        if (itM != uniqCIdx.end()) {
                            const size_t col = static_cast<size_t>(itM - uniqCIdx.begin());
                            beta[t][col] = bVal;
                        }
                    }
                    beta0[t] = std::max(b0Base, maxGateCap);
                }

                // Populate M8c competing hadron tracklet rows in SPA factor graph!
                for (size_t h = 0; h < nCompH; ++h) {
                    const size_t row = nTracks + h;
                    const auto& tr = tracklets[compHadronIdx[h]];
                    const Vec3d rH(tr.state4[0], tr.state4[1], kPivotZMm);
                    const Vec3d tH(tr.state4[2], tr.state4[3], 1.0);
                    const double epsH = 0.96;
                    beta0[row] = std::max(1.0 - epsH * pg, 1.0e-6);

                    for (size_t col = 0; col < nM; ++col) {
                        const int32_t cIdx = uniqCIdx[col];
                        const auto& cl = clusters[static_cast<size_t>(cIdx)];
                        if (cl.waferIdx < 0) continue;
                        const WaferFrame& wf = wafers[static_cast<size_t>(cl.waferIdx)];
                        const double den = tH.dot(wf.nHat);
                        if (std::abs(den) < 1.0e-9) continue;
                        const double s = (wf.center - rH).dot(wf.nHat) / den;
                        const Vec3d rStar = rH + s * tH;
                        const Vec3d rel = rStar - wf.center;
                        if (std::abs(rel.dot(wf.vHat)) > wf.halfLengthV + 2.0) continue;
                        const double uPredH = rel.dot(wf.uHat);
                        const double sigH = std::hypot(S232Daf::clusterSigmaMm(cl.width, cfg.baseCfg), 0.025);
                        const double varH = std::max(sigH * sigH, 1.0e-6);
                        const double r = cl.uLoc - uPredH;
                        const double d2 = (r * r) / varH;
                        if (d2 <= cfg.baseCfg.gateChi2) {
                            const double rhoH = std::max(
                                (leadIdx < states.size() && states[leadIdx].valid)
                                    ? states[leadIdx].rhoHat[static_cast<size_t>(k)]
                                    : 0.02,
                                1.0e-3);
                            beta[row][col] = (epsH / (rhoH * std::sqrt(kTwoPi * T * varH))) *
                                             std::exp(-0.5 * invT * d2);
                        }
                    }
                }

                const SpaBpOutput spa = runSpaBpPlane(
                    beta, beta0, uniqWidth, cfg.marked.spaSweeps, cfg.marked.spaDamping);

                for (size_t t = 0; t < nTracks; ++t) {
                    if (!states[t].valid) continue;
                    auto& st = states[t];
                    st.pNull[static_cast<size_t>(k)] = spa.pNull[t];
                    if (spa.maxDelta > st.spaMaxDelta) st.spaMaxDelta = spa.maxDelta;
                    for (auto& pc : st.cands[static_cast<size_t>(k)]) {
                        const auto itM = std::find(uniqCIdx.begin(), uniqCIdx.end(), pc.cIdx);
                        if (itM != uniqCIdx.end()) {
                            const size_t col = static_cast<size_t>(itM - uniqCIdx.begin());
                            pc.weight = spa.weights[t][col];
                            pc.spaNu = spa.nu[col][t];
                        }
                    }
                }
            } else {
                // Independent single-track DAF fallback (for ablation --disable-spa-bp)
                for (size_t t = 0; t < nTracks; ++t) {
                    if (!states[t].valid) continue;
                    auto& st = states[t];
                    auto& pk = st.cands[static_cast<size_t>(k)];
                    if (pk.empty()) {
                        st.pNull[static_cast<size_t>(k)] = 1.0;
                        continue;
                    }
                    evalGsfMixturePredLikes(st, k, T, invT, mixLike, mixCap);

                    const double epsK = st.epsEff[static_cast<size_t>(k)];
                    const double b0 = std::max(1.0 - epsK * pg, 1.0e-9);
                    double sumB = 0.0;
                    double maxCap = 0.0;
                    std::vector<double> bVals(pk.size(), 0.0);
                    for (size_t j = 0; j < pk.size(); ++j) {
                        const double prefac = std::max(epsK, 1.0e-9) / pk[j].rhoEff;
                        bVals[j] = prefac * mixLike[j];
                        const double capJ = prefac * mixCap[j];
                        if (capJ > maxCap) maxCap = capJ;
                        sumB += bVals[j];
                    }
                    const double b0Eff = std::max(b0, maxCap);
                    const double norm = b0Eff + sumB;
                    st.pNull[static_cast<size_t>(k)] = b0Eff / norm;
                    for (size_t j = 0; j < pk.size(); ++j) {
                        pk[j].weight = bVals[j] / norm;
                        pk[j].spaNu = 1.0;
                    }
                }
            }
        }

        for (size_t t = 0; t < nTracks; ++t) updateTrackState(t);
    }

    // Final exact GSF + PDAF + 7-orthogonal-variable extraction for each 3ST track
    for (size_t t = 0; t < nTracks; ++t) {
        if (!states[t].valid) continue;
        const auto& trk = tracks3St[t];
        const auto& lt = lts[t];
        const auto& st = states[t];
        auto& res = outTracks[t];

        const GsfSolveOutput gsf = solveGsfComponents(
            trk, lt, st.theta0, st.s1Cov5Inv, st.dThetaLin,
            st.cands, st.pNull, st.epsEff, wafers, cfg, true, st.gammaPbCur);
        if (!gsf.valid) continue;

        res.valid = true;
        res.base.valid = true;
        res.base.pActive = st.pActive;
        res.base.epsEff = st.epsEff;
        res.base.rhoHat = st.rhoHat;
        res.base.dlnL12 = st.dlnL12;
        res.base.sumEffActive = std::accumulate(st.epsEff.begin(), st.epsEff.end(), 0.0);
        res.base.m4Llr = st.tomhtLlr;
        res.base.m4NHits = st.tomhtNHits;
        res.base.m4HitIdx = st.seedHit;
        res.base.m4Kappa = st.thetaLin[4];
        res.base.m4SigmaKappa = std::sqrt(std::max(st.covSeed(4, 4), 1.0e-18));

        res.base.thetaDaf = gsf.thetaGsf;
        res.base.covDaf = gsf.covGsfDaf;
        res.base.covPdaf = gsf.covGsfPdaf;
        res.base.gammaPb = st.gammaPbCur;

        res.gsfKappa = gsf.thetaGsf[4];
        res.gsfSigmaKappaDaf = std::sqrt(std::max(gsf.covGsfDaf(4, 4), 1.0e-18));
        res.gsfSigmaKappaPdaf = std::sqrt(std::max(gsf.covGsfPdaf(4, 4), 1.0e-18));
        res.gsfSigmaKappaSpread = std::sqrt(std::max(gsf.covGsfPdaf(4, 4) - gsf.covGsfDaf(4, 4), 0.0));
        res.pGsfQpos = gsf.pGsfQpos;
        res.gsfCoreProb = gsf.coreProb;
        res.gsfShoulderProb = gsf.shoulderProb;
        res.gsfTailProb = gsf.tailProb;
        res.chi2KinkGsf = gsf.chi2KinkGsf;
        res.lnBfGsf = gsf.lnBfGsf;
        res.pIftGsf = gsf.pIftGsf;

        res.spaMaxDelta = st.spaMaxDelta;
        res.spaNSubCentroids = st.nSubCentroids;
        res.nCompHadronTrklts = static_cast<uint8_t>(std::min<size_t>(nCompH, 255u));
        res.vtxNHadronTrklts = vertex.nHadronTrkltsCompat;
        res.vtxValid = vertex.valid ? 1u : 0u;
        res.vtxXMm = vertex.vtx[0];
        res.vtxYMm = vertex.vtx[1];
        res.vtxZMm = vertex.vtx[2];
        res.vtxChi2Red = vertex.chi2Red;
        res.nAlbedoPenalized = nAlbedoTotal;

        res.base.m6Kappa = res.gsfKappa;
        res.base.m6SigmaKappaDaf = res.gsfSigmaKappaDaf;
        res.base.m6SigmaKappaPdaf = res.gsfSigmaKappaPdaf;
        res.base.m6SigmaKappaSpread = res.gsfSigmaKappaSpread;

        // Per-plane hit weights, best cluster IDs, N_eff, f_active, f_merged, hitSet4St
        double nEff = 0.0;
        double nMergedW = 0.0;
        uint32_t st0BitMask = 0u;
        bool hasPosStereo = false;
        bool hasNegStereo = false;
        std::array<bool, 3> layerHit{false, false, false};
        int nPlActive = 0;

        for (int k = 0; k < kNumIftPlanes; ++k) {
            double wk = 0.0;
            double bestW = 0.0;
            int32_t bestC = -1;
            int wIdxRep = -1;
            for (const auto& pc : st.cands[static_cast<size_t>(k)]) {
                wk += pc.weight;
                if (pc.width >= 3u) nMergedW += pc.weight;
                if (pc.weight > bestW) {
                    bestW = pc.weight;
                    bestC = pc.cIdx;
                    wIdxRep = pc.waferIdx;
                }
            }
            res.base.planeWeightSum[static_cast<size_t>(k)] = wk;
            if (wk > 0.25) {
                ++nPlActive;
                layerHit[static_cast<size_t>(k / 2)] = true;
                st0BitMask |= (1u << static_cast<unsigned>(23 - k));
                if (wIdxRep >= 0) {
                    const Vec3d& uH = wafers[static_cast<size_t>(wIdxRep)].uHat;
                    if (std::abs(uH[1]) > 1.0e-6) {
                        const double stereoSlope = uH[0] / uH[1];
                        if (stereoSlope > 5.0e-3) hasPosStereo = true;
                        else if (stereoSlope < -5.0e-3) hasNegStereo = true;
                    }
                }
            }
            if (bestC >= 0 && bestW > 0.25) {
                res.base.bestClusterIdx[static_cast<size_t>(k)] = bestC;
                res.base.bestClusterId[static_cast<size_t>(k)] =
                    clusters[static_cast<size_t>(bestC)].compactId;
            }
            nEff += wk;
        }
        res.base.nEff = nEff;
        res.base.fActive = nEff / std::max(res.base.sumEffActive, 1.0e-6);
        res.base.fMerged = (nEff > 1.0e-6) ? (nMergedW / nEff) : 0.0;
        res.base.nPlanesActive = static_cast<uint8_t>(nPlActive);
        res.base.nLayersActive = static_cast<uint8_t>(
            (layerHit[0] ? 1 : 0) + (layerHit[1] ? 1 : 0) + (layerHit[2] ? 1 : 0));
        res.base.hasStereoNonbend = (hasPosStereo && hasNegStereo) ? 1u : 0u;
        res.base.hitSet4St = (trk.hitSetS123 & ~(0x3Fu << 18u)) | st0BitMask;

        res.base.lnBfIft = gsf.lnBfGsf;
        res.base.pIft = gsf.pIftGsf;

        // Fisher information gain & BMA curvature
        const double varK3 = std::max(trk.s1Cov5(4, 4), 1.0e-18);
        const double varKPdaf = std::max(gsf.covGsfPdaf(4, 4), 1.0e-18);
        res.base.deltaIKappa = 0.5 * std::log(varK3 / varKPdaf);
        res.base.fInfo = 1.0 - (varKPdaf / varK3);

        const double k3 = trk.s1State5[4];
        const double k4 = res.gsfKappa;
        const double pIft = gsf.pIftGsf;
        res.gsfKappaBma = pIft * k4 + (1.0 - pIft) * k3;
        const double varBma = pIft * varKPdaf + (1.0 - pIft) * varK3 +
                              pIft * (1.0 - pIft) * (k4 - k3) * (k4 - k3);
        res.gsfSigmaKappaBma = std::sqrt(std::max(varBma, 1.0e-18));
        res.base.m7KappaBma = res.gsfKappaBma;
        res.base.m7SigmaKappaBma = res.gsfSigmaKappaBma;

        // Exact component-weighted Hausman Z_kappa_exact (ADDS between-component GSF spread!)
        {
            double hausBaseSum = 0.0;
            RowVec6d kKappaAlpha = RowVec6d::Zero();
            for (int c = 0; c < gsf.nComp; ++c) {
                const auto& cf = gsf.comp[static_cast<size_t>(c)];
                if (!cf.valid) continue;
                const double dKc = cf.theta[4] - gsf.thetaGsf[4];
                hausBaseSum += cf.postAlpha * (std::max(varK3 - cf.covDaf(4, 4), 0.0) + dKc * dKc);
                for (int k = 0; k < kNumIftPlanes; ++k) {
                    for (const auto& pc : st.cands[static_cast<size_t>(k)]) {
                        if (pc.weight <= 1.0e-12) continue;
                        const double vc = pc.varForComponent(cf.qThetaC);
                        const double gainKc = (cf.covDaf.row(4) * pc.hU.transpose())(0, 0) * (pc.weight / vc);
                        kKappaAlpha -= (cf.postAlpha * gainKc) * pc.jAlphaU;
                    }
                }
            }
            const double varAlign = std::max((kKappaAlpha * cfg.baseCfg.alignCov6 * kKappaAlpha.transpose())(0, 0), 0.0);
            const double hausBase = std::max(hausBaseSum, 1.0e-14);
            const double denom = std::sqrt(hausBase + res.gsfSigmaKappaSpread * res.gsfSigmaKappaSpread + varAlign);
            res.base.zKappaExact = (k4 - k3) / std::max(denom, 1.0e-9);
        }

        // Standard 2-DOF Pb kink chi2 alongside GSF chi2_kink_gsf
        {
            const Vec2d omegaPb = (gsf.thetaGsf - st.theta0).tail<2>();
            res.base.chi2KinkPb = (omegaPb.transpose() * lt.qThetaPbInv * omegaPb)(0, 0);
        }

        // Upstream 4ST BMA kinematics & extrapolations (incorporating GSF radiative energy loss!)
        {
            const Vec7d thetaBma = pIft * gsf.thetaGsf + (1.0 - pIft) * st.theta0;
            Vec3d rPbBma, tIftBma;
            S232Daf::evalIftRayFromTheta(lt, thetaBma, rPbBma, tIftBma);

            const double dzIft = kPivotZMm - kZPbCenterMm;
            res.base.xIftMm = rPbBma[0] + dzIft * tIftBma[0];
            res.base.yIftMm = rPbBma[1] + dzIft * tIftBma[1];
            res.base.zIftMm = kPivotZMm;
            res.base.txIft = tIftBma[0];
            res.base.tyIft = tIftBma[1];
            res.base.rIftMm = std::hypot(res.base.xIftMm, res.base.yIftMm);

            const double dzVn = kZVetoNuMm - kZPbCenterMm;
            res.base.xVnMm = rPbBma[0] + dzVn * tIftBma[0];
            res.base.yVnMm = rPbBma[1] + dzVn * tIftBma[1];
            res.base.rVnMm = std::hypot(res.base.xVnMm, res.base.yVnMm);

            const double dzV1 = kZVeto1Mm - kZPbCenterMm;
            res.base.xV1Mm = rPbBma[0] + dzV1 * tIftBma[0];
            res.base.yV1Mm = rPbBma[1] + dzV1 * tIftBma[1];

            const Vec5d dx1Bma = thetaBma.head<5>() - lt.xS1Ref;
            const Vec5d xPbBma = lt.xPbCenterRef + lt.jacS1ToPbCenter * dx1Bma;
            const double dzV2 = kZVeto2Mm - kZPbCenterMm;
            res.base.xV2Mm = xPbBma[0] + dzV2 * xPbBma[2];
            res.base.yV2Mm = xPbBma[1] + dzV2 * xPbBma[3];
            const double dzTrig = kZTrigMm - kZS1AnchorMm;
            res.base.xTrigMm = thetaBma[0] + dzTrig * thetaBma[2];
            res.base.yTrigMm = thetaBma[1] + dzTrig * thetaBma[3];

            const double kap = res.gsfKappaBma;
            res.base.chargeBma = (kap >= 0.0) ? int8_t{1} : int8_t{-1};
            const double pS1 = (std::abs(kap) > 1.0e-9) ? (1.0 / std::abs(kap)) : 1.0e5;
            // Evaluate Pb energy loss at refitted pS1 (NOT noisy 3ST pPre!)
            std::array<double, kMaxGsfComponents> aTmp{}, sTmp{}, rTmp{};
            const int ncTmp = normalizedGsfPrior(cfg.gsf, aTmp, sTmp, rTmp);
            double dERefit = S232Daf::pbMeanEnergyLossGeV(pS1);
            if (pS1 > cfg.gsf.radPThresholdGeV) {
                double radAdd = 0.0;
                for (int c = 0; c < ncTmp; ++c) {
                    if (gsf.comp[static_cast<size_t>(c)].valid) {
                        radAdd += gsf.comp[static_cast<size_t>(c)].postAlpha * rTmp[static_cast<size_t>(c)] * pS1;
                    }
                }
                dERefit += radAdd;
            }
            const double pIftGeV = pS1 + dERefit;
            const double normT = std::sqrt(1.0 + res.base.txIft * res.base.txIft + res.base.tyIft * res.base.tyIft);
            res.base.p0BmaGeV = pIftGeV;
            res.base.px0BmaGeV = pIftGeV * (res.base.txIft / normT);
            res.base.py0BmaGeV = pIftGeV * (res.base.tyIft / normT);
            res.base.pz0BmaGeV = pIftGeV * (1.0 / normT);
            res.base.thetaMrad = 1000.0 * std::atan(std::hypot(res.base.txIft, res.base.tyIft));
        }

        // Internal B=0 straight-line chi2_int and non-bending stereo pull z_nonbend
        {
            Vec3d rPb0, tIft0;
            S232Daf::evalIftRayFromTheta(lt, st.theta0, rPb0, tIft0);
            const double dz3 = kPivotZMm - kZPbCenterMm;
            const double x3 = rPb0[0] + dz3 * tIft0[0];
            const double y3 = rPb0[1] + dz3 * tIft0[1];
            const double tx3 = tIft0[0];
            const double ty3 = tIft0[1];

            Eigen::Matrix<double, 2, 7> Jx = Eigen::Matrix<double, 2, 7>::Zero();
            Jx.row(0).head<5>() = lt.jacS1ToPbCenter.row(0) + dz3 * lt.jacS1ToPbCenter.row(2);
            Jx(0, 5) = dz3;
            Jx.row(1).head<5>() = lt.jacS1ToPbCenter.row(2);
            Jx(1, 5) = 1.0;
            Mat2d covX3 = Jx * st.cov0 * Jx.transpose();
            covX3(0, 0) += ((kLPbMm * kLPbMm) / 12.0) * lt.qThetaPb(0, 0);
            Mat2d covX3Inv = Mat2d::Identity();
            {
                Eigen::LLT<Mat2d> llt(0.5 * (covX3 + covX3.transpose()) + 1.0e-12 * Mat2d::Identity());
                if (llt.info() == Eigen::Success) covX3Inv = llt.solve(Mat2d::Identity());
            }

            if (res.base.nLayersActive >= 2u && res.base.nEff > 2.2) {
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
                    for (const auto& pc : st.cands[static_cast<size_t>(k)]) {
                        if (pc.weight <= 1.0e-6) continue;
                        const WaferFrame& wf = wafers[static_cast<size_t>(pc.waferIdx)];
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
                        const double r0 = pc.uLoc - u0;
                        const double wOverV = pc.weight / std::max(pc.varInt, 1.0e-8);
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
                    const double ndof = std::max(res.base.nEff - 2.0, 0.0);
                    res.base.ndofInt = ndof;
                    if (ndof >= 0.5) {
                        res.base.chi2IntRed = chi2Int / ndof;
                        res.base.pInt = S232Daf::chi2SurvivalPValue(chi2Int, ndof);
                    }
                }
            }

            if (res.base.hasStereoNonbend) {
                Mat2d Axy = Mat2d::Zero();
                Vec2d bxy = Vec2d::Zero();
                for (int k = 0; k < kNumIftPlanes; ++k) {
                    for (const auto& pc : st.cands[static_cast<size_t>(k)]) {
                        if (pc.weight <= 1.0e-6) continue;
                        const WaferFrame& wf = wafers[static_cast<size_t>(pc.waferIdx)];
                        const Vec3d rRef(x3, y3, kPivotZMm);
                        const Vec3d tRef(res.base.txIft, res.base.tyIft, 1.0);
                        const double den = tRef.dot(wf.nHat);
                        if (std::abs(den) < 1.0e-9) continue;
                        const double s0 = (wf.center - rRef).dot(wf.nHat) / den;
                        const Vec3d rHit0 = rRef + s0 * tRef;
                        const double u0 = (rHit0 - wf.center).dot(wf.uHat);
                        const Vec3d aU0 = wf.uHat - (tRef.dot(wf.uHat) / den) * wf.nHat;
                        const Vec2d h2(aU0[0], aU0[1]);
                        const double wOverV = pc.weight / std::max(pc.varInt, 1.0e-8);
                        Axy += wOverV * (h2 * h2.transpose());
                        bxy += wOverV * (pc.uLoc - u0) * h2;
                    }
                }
                Eigen::LLT<Mat2d> llt2(0.5 * (Axy + Axy.transpose()));
                if (llt2.info() == Eigen::Success) {
                    const Vec2d dxy = llt2.solve(bxy);
                    const Mat2d covXyIft = llt2.solve(Mat2d::Identity());
                    const double varXAlign = std::max(cfg.baseCfg.alignCov6(0, 0), 0.0);
                    const double denomVar = std::max(covXyIft(0, 0) + covX3(0, 0) + varXAlign, 1.0e-8);
                    res.base.zNonbend = dxy[0] / std::sqrt(denomVar);
                } else {
                    res.base.hasStereoNonbend = 0u;
                    res.base.zNonbend = 0.0;
                }
            }
        }
    }
}

}  // namespace detail

// -----------------------------------------------------------------------------
// Canonical Lead Valid 3ST Track Selector (Shared by Core & Engine!)
// -----------------------------------------------------------------------------
inline bool selectLeadValidTrackIdx(const std::vector<Track3StInput>& tracks3St,
                                    size_t& leadIdxOut) noexcept {
    bool found = false;
    size_t bestIdx = 0u;
    for (size_t t = 0; t < tracks3St.size(); ++t) {
        if (!tracks3St[t].valid) continue;
        if (!found || tracks3St[t].rank == 0u) {
            bestIdx = t;
            found = true;
            if (tracks3St[t].rank == 0u) break;
        }
    }
    if (found) leadIdxOut = bestIdx;
    return found;
}

// -----------------------------------------------------------------------------
// Public Event-Level Entry Point: solveEventM8(...)
// -----------------------------------------------------------------------------

inline EventM8Output solveEventM8(
    const std::vector<Track3StInput>& tracks3St,
    const std::vector<WaferFrame>& baseWafers,
    const std::vector<IftCluster233>& rawClusters,
    const M8EngineConfig& cfg,
    bool extractMlContext = false,
    bool isMc = false,
    int32_t lead3stTruthBcS123 = 0) {
    EventM8Output out;
    const size_t nTracks = tracks3St.size();
    out.tracks.resize(nTracks);
    if (nTracks == 0u || baseWafers.empty()) return out;

    // 1. Apply Level-B 6-DOF wafer-frame perturbation once per event
    std::vector<WaferFrame> wafers(baseWafers.size());
    std::array<std::vector<int>, kNumIftPlanes> planeWafers;
    for (size_t i = 0; i < baseWafers.size(); ++i) {
        wafers[i] = S232Daf::applyLevelBPerturbation(baseWafers[i], cfg.baseCfg.alignDelta);
        if (wafers[i].plane6 < kNumIftPlanes) {
            planeWafers[wafers[i].plane6].push_back(static_cast<int>(i));
        }
    }

    // 2. Resolve cluster wafer indices
    std::vector<IftCluster233> clusters = rawClusters;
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

    // 3. Build linearized Pb transport for all 3ST tracks & locate canonical lead valid track
    std::vector<LinearizedPbTransport> lts(nTracks);
    for (size_t t = 0; t < nTracks; ++t) {
        if (tracks3St[t].valid) {
            lts[t] = S232Daf::buildPbTransport(tracks3St[t], cfg.baseCfg);
        }
    }
    size_t leadIdx = 0u;
    if (!selectLeadValidTrackIdx(tracks3St, leadIdx)) return out;

    // 4. Lead stereo matching + M8c tracklet reconstruction + Schur common-vertex Gx2
    Vec7d thLead0 = Vec7d::Zero();
    thLead0.head<5>() = tracks3St[leadIdx].s1State5;
    const Mat7d covLead0 = S232Daf::buildPriorCov7(tracks3St[leadIdx], lts[leadIdx]);
    const std::vector<StereoMatchInfo> leadStereo = computeStereoMatchesForSeed(
        lts[leadIdx], thLead0, covLead0, wafers, clusters, planeClusters, cfg);

    out.tracklets = findIftTracklets(tracks3St, lts, leadIdx, wafers, clusters, planeClusters, cfg);
    if (cfg.trklt.enableTrackletSubtractor && !out.tracklets.empty()) {
        out.vertex = fitCommonTungstenVertexSchur(
            tracks3St[leadIdx], lts[leadIdx], out.tracklets, cfg);
    }

    // Tag non-pointing L4-L5 Pb-albedo stubs when L4+L5 > 2*(L0+L1) in corridor
    // Uses post-Dipole-0 ray tLead and checks active opposite-side wafer coverage!
    std::vector<uint8_t> albedoFlag(clusters.size(), 0u);
    if (cfg.trklt.enableTrackletSubtractor) {
        Vec3d rPbLead, tLead;
        S232Daf::evalIftRayFromTheta(lts[leadIdx], thLead0, rPbLead, tLead);

        int nUp = 0, nDown = 0;
        std::vector<uint8_t> inTrklt(clusters.size(), 0u);
        for (const auto& tr : out.tracklets) {
            for (int k = 0; k < kNumIftPlanes; ++k) {
                if (tr.hitIdx[static_cast<size_t>(k)] >= 0) {
                    inTrklt[static_cast<size_t>(tr.hitIdx[static_cast<size_t>(k)])] = 1u;
                }
            }
        }
        for (int k : {0, 1, 4, 5}) {
            for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
                const auto& cl = clusters[static_cast<size_t>(cIdx)];
                if (cl.waferIdx < 0) continue;
                const WaferIntersection wi = S232Daf::intersectWafer(
                    lts[leadIdx], thLead0, wafers[static_cast<size_t>(cl.waferIdx)]);
                if (wi.ok && std::abs(cl.uLoc - wi.uPred) <= cfg.trklt.corridorMm) {
                    if (k <= 1) ++nUp;
                    else        ++nDown;
                }
            }
        }
        if (nDown > 2 * std::max(nUp, 1)) {
            std::array<double, kNumIftPlanes> oppPAct{};
            for (int k : {4, 5}) {
                int dummyW = -1;
                oppPAct[static_cast<size_t>(k)] = S232Daf::computePlaneActiveCoverage(
                    lts[leadIdx], thLead0, covLead0, wafers, planeWafers[static_cast<size_t>(k)], dummyW);
            }
            for (int k : {4, 5}) {
                const int kOpp = (k == 4) ? 5 : 4;
                const bool oppCovered = (oppPAct[static_cast<size_t>(kOpp)] > 0.25);
                for (int cIdx : planeClusters[static_cast<size_t>(k)]) {
                    if (inTrklt[static_cast<size_t>(cIdx)]) continue;
                    const auto& cl = clusters[static_cast<size_t>(cIdx)];
                    const auto& sm = leadStereo[static_cast<size_t>(cIdx)];
                    bool failsPointing = (!sm.hasStereo && oppCovered);
                    if (!failsPointing && sm.hasStereo && out.vertex.valid && cl.waferIdx >= 0) {
                        const double dzV = sm.zStMm - out.vertex.vtx[2];
                        const double yExp = out.vertex.vtx[1] + dzV * tLead[1];
                        const double xExp = out.vertex.vtx[0] + dzV * tLead[0];
                        const double d0 = std::hypot(sm.xStMm - xExp, sm.yStMm - yExp);
                        if (d0 > cfg.trklt.albedoD0MinMm) failsPointing = true;
                    }
                    if (failsPointing) {
                        albedoFlag[static_cast<size_t>(cIdx)] = 1u;
                    }
                }
            }
        }
    }

    // 5. Run main configured pass (M8 full or M9-Hybrid(gamma))
    detail::runCoreM8Pass(
        tracks3St, lts, leadIdx, wafers, planeWafers, clusters, planeClusters,
        leadStereo, out.tracklets, out.vertex, albedoFlag, cfg, out.tracks);

    // 6. Optional Context-Only 14-feature ML export (strictly zero cl_time_bin / raw du / nc0!)
    if (extractMlContext && out.tracks[leadIdx].valid) {
        out.mlCtx = extractMlContext14ForEvent(
            tracks3St, lts, leadIdx, out.tracks[leadIdx].base.rhoHat,
            wafers, clusters, planeClusters, leadStereo,
            out.tracklets, out.vertex, cfg, isMc, lead3stTruthBcS123);
    }

    // 7. Optional nested ablation rungs (M7, M8a, M8b, M8c) for transparent ladder audits
    if (cfg.computeAblations) {
        // M7 baseline (100% verbatim Stage 232 S232Daf::solveEvent)
        std::vector<S232Daf::IftCluster> s232Cl(rawClusters.size());
        for (size_t i = 0; i < rawClusters.size(); ++i) s232Cl[i] = rawClusters[i].toS232Cluster();
        const auto m7Res = S232Daf::solveEvent(tracks3St, baseWafers, s232Cl, cfg.baseCfg);

        // M8a ablation: 3-comp nominal GSF ONLY (even if main config uses student_t6!)
        M8EngineConfig cfg8a = cfg;
        cfg8a.computeAblations = false;
        cfg8a.gsf.applyShapePreset("nominal");
        cfg8a.marked.enableWidthDecoupledGate = false;
        cfg8a.marked.enableSubCentroidSplit = false;
        cfg8a.marked.enableMarkedPoisson = false;
        cfg8a.marked.enableSpaBp = false;
        cfg8a.trklt.enableTrackletSubtractor = false;
        cfg8a.ml.gamma = 0.0;
        std::vector<TrackM8Result> res8a;
        std::vector<IftTracklet> emptyTrklts;
        CommonVertexResult emptyVtx;
        std::vector<uint8_t> emptyAlb(clusters.size(), 0u);
        detail::runCoreM8Pass(
            tracks3St, lts, leadIdx, wafers, planeWafers, clusters, planeClusters,
            leadStereo, emptyTrklts, emptyVtx, emptyAlb, cfg8a, res8a);

        // M8b ablation: M8a + Width-Decoupled Gate + Marked-Poisson + SPA-BP (no tracklet, gamma=0)
        const bool anyCompHad = std::any_of(
            out.tracklets.begin(), out.tracklets.end(),
            [](const IftTracklet& tr) { return tr.isCompetingHadron; });
        const bool anyAlb = std::any_of(
            albedoFlag.begin(), albedoFlag.end(),
            [](uint8_t f) { return f != 0u; });
        const bool hasCompOrAlb = anyCompHad || anyAlb || (cfg.ml.gamma > 0.0);
        std::vector<TrackM8Result> res8b;
        if (hasCompOrAlb) {
            M8EngineConfig cfg8b = cfg;
            cfg8b.computeAblations = false;
            cfg8b.trklt.enableTrackletSubtractor = false;
            cfg8b.ml.gamma = 0.0;
            detail::runCoreM8Pass(
                tracks3St, lts, leadIdx, wafers, planeWafers, clusters, planeClusters,
                leadStereo, emptyTrklts, emptyVtx, emptyAlb, cfg8b, res8b);
        }

        // M8c pure-math reference (only needs a separate pass if cfg.ml.gamma > 0.0)
        std::vector<TrackM8Result> res8c;
        if (cfg.ml.gamma > 0.0) {
            M8EngineConfig cfg8c = cfg;
            cfg8c.computeAblations = false;
            cfg8c.ml.gamma = 0.0;
            detail::runCoreM8Pass(
                tracks3St, lts, leadIdx, wafers, planeWafers, clusters, planeClusters,
                leadStereo, out.tracklets, out.vertex, albedoFlag, cfg8c, res8c);
        }

        for (size_t t = 0; t < nTracks; ++t) {
            auto& dst = out.tracks[t];
            if (!dst.valid) continue;
            if (t < m7Res.size() && m7Res[t].valid) {
                dst.m7KappaBma = m7Res[t].m7KappaBma;
                dst.m7SigmaKappaBma = m7Res[t].m7SigmaKappaBma;
                dst.m7LnBfIft = m7Res[t].lnBfIft;
                dst.m7PIft = m7Res[t].pIft;
                dst.m7NEff = m7Res[t].nEff;
                dst.m7BestClusterIdx = m7Res[t].bestClusterIdx;
                dst.m7PlaneWeightSum = m7Res[t].planeWeightSum;
                dst.base.m3Kappa = m7Res[t].m3Kappa;
                dst.base.m3SigmaKappa = m7Res[t].m3SigmaKappa;
                dst.base.m3NHits = m7Res[t].m3NHits;
                dst.base.m5Kappa = m7Res[t].m5Kappa;
                dst.base.m5SigmaKappa = m7Res[t].m5SigmaKappa;
                dst.base.m5NHits = m7Res[t].m5NHits;
            }
            if (t < res8a.size() && res8a[t].valid) {
                dst.m8aKappa = res8a[t].gsfKappaBma;
                dst.m8aSigmaKappa = res8a[t].gsfSigmaKappaBma;
                dst.m8aPGsfQpos = res8a[t].pGsfQpos;
            }
            if (hasCompOrAlb && t < res8b.size() && res8b[t].valid) {
                dst.m8bKappa = res8b[t].gsfKappaBma;
                dst.m8bSigmaKappa = res8b[t].gsfSigmaKappaBma;
                dst.m8bLnBfIft = res8b[t].lnBfGsf;
                dst.m8bPIft = res8b[t].pIftGsf;
                dst.m8bNEff = res8b[t].base.nEff;
            } else {
                dst.m8bKappa = dst.gsfKappaBma;
                dst.m8bSigmaKappa = dst.gsfSigmaKappaBma;
                dst.m8bLnBfIft = dst.lnBfGsf;
                dst.m8bPIft = dst.pIftGsf;
                dst.m8bNEff = dst.base.nEff;
            }
            if (cfg.ml.gamma != 0.0 && t < res8c.size() && res8c[t].valid) {
                dst.m8cKappa = res8c[t].gsfKappaBma;
                dst.m8cSigmaKappa = res8c[t].gsfSigmaKappaBma;
                dst.m8cLnBfIft = res8c[t].lnBfGsf;
                dst.m8cPIft = res8c[t].pIftGsf;
            } else {
                dst.m8cKappa = dst.gsfKappaBma;
                dst.m8cSigmaKappa = dst.gsfSigmaKappaBma;
                dst.m8cLnBfIft = dst.lnBfGsf;
                dst.m8cPIft = dst.pIftGsf;
            }
        }
    } else {
        for (size_t t = 0; t < nTracks; ++t) {
            auto& dst = out.tracks[t];
            if (!dst.valid) continue;
            dst.m8cKappa = dst.gsfKappaBma;
            dst.m8cSigmaKappa = dst.gsfSigmaKappaBma;
            dst.m8cLnBfIft = dst.lnBfGsf;
            dst.m8cPIft = dst.pIftGsf;
        }
    }

    return out;
}

}  // namespace S233M8

#endif  // S233_M8_GSF_SPA_CORE_H
