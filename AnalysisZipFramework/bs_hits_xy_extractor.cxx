// Stage 223 WP-BS Part 1 — Standalone C++17 Geant4 HITS Backscatter VetoNu (x, y) Extractor.
//
// Reads compact per-run V7 Kin-SR key files (`keys_<run>.root`, sorted by `(subfile, hits_entry)`),
// opens each EOS Geant4 `HITS.root` file strictly ONCE via XRootD with only
// `ScintHitCollection_p1a_VetoNuHits` and `McEventCollection_p6_TruthEvent` enabled,
// verifies primary-vertex match (< 0.5 mm), runs exact `TimingCalibrator::calibrateMCEvent` +
// `DownstreamMode::Trimmed3Sigma`, decodes hits with exact GeoModel `VetoNuGeoTransform` +
// Birks quenching (k_B = 0.126 mm/MeV) + HepMC ancestry, and computes all 4 forward truth
// definitions (T-i..T-iv) including exact multi-hit PMT waveform peak & CFD50 convolution shifts
// on the extended active plate Omega_VN = [-140, +160] x [-196, +154] mm.
//
// Compile single-core with `source setup_env.sh --official` and `-DHEPMC3`.

#include "ScannerIoUtils.h"
#include "TimingCalibration.h"

#include "GeneratorObjectsTPCnv/McEventCollection_p6.h"
#include "ScintSimEventTPCnv/ScintHits/ScintHitCollection_p1a.h"

#include <nlohmann/json.hpp>

#include <TClass.h>
#include <TFile.h>
#include <TH1.h>
#include <TROOT.h>
#include <TSystem.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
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
using TimingCalib::kNumChannels;
using TimingCalib::kSpeedOfLightMPerNs;
using RawInputArray = std::array<TimingCalib::RawChannelInput, kNumChannels>;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();
constexpr double kBirksKbMmPerMeV = 0.126;       // EJ-200 / polystyrene Birks constant
constexpr double kLeadEdgeWinNs = 2.5;           // Leading-photocathode window [t_PMT,min, t_PMT,min + 2.5 ns]
constexpr double kWfSigmaNs = 6.0 / 2.35482;     // 2.5479654... ns (FWHM = 6.0 ns single-pulse Gaussian)
constexpr double kWfGridStepNs = 0.05;           // 50 ps convolution grid
constexpr double kWfPrePadNs = 12.0;             // Left padding before earliest 1% Birks light
constexpr double kWfPostPadNs = 20.0;            // Right padding after last hit
constexpr double kWfMaxSpanAfter1PctNs = 60.0;   // Clamped max span to prevent late-capture OOM
constexpr double kWfPrimaryRelThresh = 0.15;     // Primary leading-pulse threshold relative to global max

// Exact VetoNu physical active scintillator rectangle in world coordinates (geomDB_sqlite):
//   topPos = (+10.0, -21.0, -3112.0) mm, size = 300 (X) x 350 (Y) x 20 (Z) mm
constexpr double kOmegaVnXMin = -140.0;
constexpr double kOmegaVnXMax = +160.0;
constexpr double kOmegaVnYMin = -196.0;
constexpr double kOmegaVnYMax = +154.0;

// VaultPhysicsEvent::vault_flags bits (matching PhysicsVaultSchema.h:52-54)
constexpr uint16_t kVaultFlagHasNativeV11 = 1u << 12;
constexpr uint16_t kVaultFlagHasPs23      = 1u << 13;
constexpr uint16_t kVaultFlagHasMuon      = 1u << 14;

// Zero-overhead accessors for protected Athena persistent fields (matching t3_genie_hits_scanner.cxx)
struct GenEventAcc : public GenEvent_p6 {
    int eventNbr() const { return m_eventNbr; }
    int signalProcessId() const { return m_signalProcessId; }
    int signalProcessVtx() const { return m_signalProcessVtx; }
    unsigned int verticesBegin() const { return m_verticesBegin; }
    unsigned int verticesEnd() const { return m_verticesEnd; }
    unsigned int particlesBegin() const { return m_particlesBegin; }
    unsigned int particlesEnd() const { return m_particlesEnd; }
    void initSynthetic(int evtNbr, int sigVtxBc, unsigned int vBeg, unsigned int vEnd,
                       unsigned int pBeg, unsigned int pEnd) {
        m_eventNbr = evtNbr;
        m_signalProcessId = 1;
        m_signalProcessVtx = sigVtxBc;
        m_verticesBegin = vBeg;
        m_verticesEnd = vEnd;
        m_particlesBegin = pBeg;
        m_particlesEnd = pEnd;
    }
};

struct GenVertexAcc : public GenVertex_p6 {
    float x() const { return m_x; }
    float y() const { return m_y; }
    float z() const { return m_z; }
    float t() const { return m_t; }
    const std::vector<int>& particlesIn() const { return m_particlesIn; }
    const std::vector<int>& particlesOut() const { return m_particlesOut; }
    int barcode() const { return m_barcode; }
    void initSynthetic(int bc, float xx, float yy, float zz, float tt,
                       const std::vector<int>& pIn, const std::vector<int>& pOut) {
        m_barcode = bc;
        m_x = xx;
        m_y = yy;
        m_z = zz;
        m_t = tt;
        m_particlesIn = pIn;
        m_particlesOut = pOut;
    }
};

struct GenParticleAcc : public GenParticle_p6 {
    float px() const { return m_px; }
    float py() const { return m_py; }
    float pz() const { return m_pz; }
    float m() const { return m_m; }
    int pdgId() const { return m_pdgId; }
    int status() const { return m_status; }
    int prodVtx() const { return m_prodVtx; }
    int endVtx() const { return m_endVtx; }
    int barcode() const { return m_barcode; }
    void initSynthetic(int bc, int pdg, int st, float pxMeV, float pyMeV, float pzMeV,
                       float massMeV, int pVtx, int eVtx) {
        m_barcode = bc;
        m_pdgId = pdg;
        m_status = st;
        m_px = pxMeV;
        m_py = pyMeV;
        m_pz = pzMeV;
        m_m = massMeV;
        m_prodVtx = pVtx;
        m_endVtx = eVtx;
    }
};

struct McEventColAcc : public McEventCollection_p6 {
    const std::vector<GenEvent_p6>& genEvents() const { return m_genEvents; }
    const std::vector<GenVertex_p6>& genVertices() const { return m_genVertices; }
    const std::vector<GenParticle_p6>& genParticles() const { return m_genParticles; }
    std::vector<GenEvent_p6>& genEventsMut() { return m_genEvents; }
    std::vector<GenVertex_p6>& genVerticesMut() { return m_genVertices; }
    std::vector<GenParticle_p6>& genParticlesMut() { return m_genParticles; }
};

static_assert(sizeof(GenEvent_p6) == 344,
              "Must compile bs_hits_xy_extractor with -DHEPMC3 to match libGeneratorObjectsTPCnv");
static_assert(sizeof(GenEventAcc) == sizeof(GenEvent_p6), "GenEventAcc layout mismatch");
static_assert(sizeof(GenVertexAcc) == sizeof(GenVertex_p6), "GenVertexAcc layout mismatch");
static_assert(sizeof(GenParticleAcc) == sizeof(GenParticle_p6), "GenParticleAcc layout mismatch");
static_assert(sizeof(McEventColAcc) == sizeof(McEventCollection_p6), "McEventColAcc layout mismatch");

// Canonical Run-3 period integer IDs (consistent across Stage 223 scripts)
int periodNameToId(const std::string& p) {
    if (p == "2022") return 0;
    if (p == "2023") return 1;
    if (p == "2024_preCaloNu") return 2;
    if (p == "2024_CaloNu") return 3;
    if (p == "2024_postCaloNu") return 4;
    if (p == "2025") return 5;
    if (p == "2026") return 6;
    return -1;
}

// Exact GeoModel local-to-world transformation matching Calypso TopLevelPlacements + VetoNuStation::build
struct VetoNuGeoTransform {
    double topPosMm[3]{10.0, -21.0, -3112.0};
    double topRotDeg[3]{0.0, 0.0, 0.0};
    int rotOrder{321};
    double plateOffsetZMm[2]{-10.5, +10.5};
    double rotMat[3][3]{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    static VetoNuGeoTransform officialDefault() {
        VetoNuGeoTransform t;
        t.rebuildMatrix();
        return t;
    }

    static VetoNuGeoTransform custom(double px, double py, double pz,
                                     double rxDeg, double ryDeg, double rzDeg,
                                     int order = 321,
                                     double offZ0 = -10.5, double offZ1 = +10.5) {
        VetoNuGeoTransform t;
        t.topPosMm[0] = px;
        t.topPosMm[1] = py;
        t.topPosMm[2] = pz;
        t.topRotDeg[0] = rxDeg;
        t.topRotDeg[1] = ryDeg;
        t.topRotDeg[2] = rzDeg;
        t.rotOrder = order;
        t.plateOffsetZMm[0] = offZ0;
        t.plateOffsetZMm[1] = offZ1;
        t.rebuildMatrix();
        return t;
    }

    void rebuildMatrix() {
        double R[3][3]{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
        int ixyz[3]{rotOrder / 100 - 1, (rotOrder % 100) / 10 - 1, (rotOrder % 10) - 1};
        if (ixyz[0] < 0 || ixyz[0] > 2 || ixyz[1] < 0 || ixyz[1] > 2 || ixyz[2] < 0 || ixyz[2] > 2) {
            ixyz[0] = 0;
            ixyz[1] = 1;
            ixyz[2] = 2;
        }
        auto mulLeft = [&](const double A[3][3]) {
            double C[3][3]{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    C[r][c] = A[r][0] * R[0][c] + A[r][1] * R[1][c] + A[r][2] * R[2][c];
                }
            }
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R[r][c] = C[r][c];
        };
        constexpr double kDegToRad = M_PI / 180.0;
        for (int step = 0; step < 3; ++step) {
            const int ax = ixyz[step];
            const double ang = topRotDeg[ax] * kDegToRad;
            if (ang == 0.0) continue;
            const double ca = std::cos(ang), sa = std::sin(ang);
            if (ax == 0) {
                const double Rx[3][3]{{1.0, 0.0, 0.0}, {0.0, ca, -sa}, {0.0, sa, ca}};
                mulLeft(Rx);
            } else if (ax == 1) {
                const double Ry[3][3]{{ca, 0.0, sa}, {0.0, 1.0, 0.0}, {-sa, 0.0, ca}};
                mulLeft(Ry);
            } else {
                const double Rz[3][3]{{ca, -sa, 0.0}, {sa, ca, 0.0}, {0.0, 0.0, 1.0}};
                mulLeft(Rz);
            }
        }
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                rotMat[r][c] = R[r][c];
    }

    void localToWorld(int plate, double xLoc, double yLoc, double zLoc,
                      double& xWorld, double& yWorld, double& zWorld) const {
        const double sx = xLoc;
        const double sy = yLoc;
        const double sz = zLoc + plateOffsetZMm[(plate == 1) ? 1 : 0];
        xWorld = topPosMm[0] + rotMat[0][0] * sx + rotMat[0][1] * sy + rotMat[0][2] * sz;
        yWorld = topPosMm[1] + rotMat[1][0] * sx + rotMat[1][1] * sy + rotMat[1][2] * sz;
        zWorld = topPosMm[2] + rotMat[2][0] * sx + rotMat[2][1] * sy + rotMat[2][2] * sz;
    }

    void worldToStation(double xWorld, double yWorld, double zWorld,
                        double& sx, double& sy, double& sz) const {
        const double dx = xWorld - topPosMm[0];
        const double dy = yWorld - topPosMm[1];
        const double dz = zWorld - topPosMm[2];
        sx = rotMat[0][0] * dx + rotMat[1][0] * dy + rotMat[2][0] * dz;
        sy = rotMat[0][1] * dx + rotMat[1][1] * dy + rotMat[2][1] * dz;
        sz = rotMat[0][2] * dx + rotMat[1][2] * dy + rotMat[2][2] * dz;
    }

    void plateNormalWorld(double& nx, double& ny, double& nz) const {
        nx = rotMat[0][2];
        ny = rotMat[1][2];
        nz = rotMat[2][2];
    }

    double plateWorldCenterZ(int plate) const {
        double xw = 0.0, yw = 0.0, zw = 0.0;
        localToWorld(plate, 0.0, 0.0, 0.0, xw, yw, zw);
        return zw;
    }
};

// Extended 2D TOF map on Omega_VN = [-140, +160] x [-196, +154] mm.
// Uses exact bilinear interpolation on the 12x12 cell centers [-137.5, +137.5]^2 and
// C^0-continuous outermost-3-cell OLS linear slope extrapolation outside [-137.5, +137.5]
// (masking non-existent air x < -140 mm by clamping to Omega_VN).
struct VetoNuTofSurface {
    static constexpr double kCenterMin = kGridMinMm + 0.5 * kGridStepMm;          // -137.5 mm
    static constexpr double kCenterMax = kCenterMin + (kGridN - 1) * kGridStepMm; // +137.5 mm

    std::array<double, kGridN * kGridN> tBar{};
    bool valid{false};

    // 1D piecewise-linear interpolation on centers [-137.5, +137.5] with outermost-3-cell
    // OLS linear slope extrapolation: for 3 equally spaced points (c0, c1, c2) with spacing h=25 mm,
    // the exact OLS slope is (v[2] - v[0]) / (2 * h) = (v[2] - v[0]) / 50.0.
    static double eval1DExtrap(const double vals[kGridN], double uMm) {
        if (uMm <= kCenterMin) {
            const double slopeLo = (vals[2] - vals[0]) / (2.0 * kGridStepMm);
            return vals[0] + slopeLo * (uMm - kCenterMin);
        }
        if (uMm >= kCenterMax) {
            const double slopeHi = (vals[kGridN - 1] - vals[kGridN - 3]) / (2.0 * kGridStepMm);
            return vals[kGridN - 1] + slopeHi * (uMm - kCenterMax);
        }
        const double fIdx = (uMm - kCenterMin) / kGridStepMm;
        const int i0 = std::clamp(static_cast<int>(std::floor(fIdx)), 0, kGridN - 2);
        const double frac = std::clamp(fIdx - static_cast<double>(i0), 0.0, 1.0);
        return vals[i0] * (1.0 - frac) + vals[i0 + 1] * frac;
    }

    double evalOmega(double xMm, double yMm) const {
        if (!valid || !std::isfinite(xMm) || !std::isfinite(yMm)) return 0.0;
        const double x = std::clamp(xMm, kOmegaVnXMin, kOmegaVnXMax);
        const double y = std::clamp(yMm, kOmegaVnYMin, kOmegaVnYMax);

        // Evaluate along y for each column ix in 0..11, then along x (zero OOB risk; exact on planes)
        double colAtY[kGridN];
        for (int ix = 0; ix < kGridN; ++ix) {
            const double* colPtr = &tBar[static_cast<size_t>(ix * kGridN)];
            colAtY[ix] = eval1DExtrap(colPtr, y);
        }
        return eval1DExtrap(colAtY, x);
    }

    // Legacy [-150, +150]^2 nearest-cell clamped lookup (matching TimingCalibration::gridIndex)
    double evalLegacyClamp150(double xMm, double yMm) const {
        if (!valid || !std::isfinite(xMm) || !std::isfinite(yMm)) return 0.0;
        const int ix = std::clamp(static_cast<int>(std::floor((xMm - kGridMinMm) / kGridStepMm)), 0, kGridN - 1);
        const int iy = std::clamp(static_cast<int>(std::floor((yMm - kGridMinMm) / kGridStepMm)), 0, kGridN - 1);
        return tBar[static_cast<size_t>(ix * kGridN + iy)];
    }
};

struct VetoNuTofMapBank {
    std::unordered_map<std::string, std::array<VetoNuTofSurface, 2>> byPeriod;

    void loadFromTofMapsJson(const std::string& jsonPath) {
        std::ifstream ifs(jsonPath);
        if (!ifs.is_open()) {
            throw std::runtime_error("Cannot open tof_maps_run3.json: " + jsonPath);
        }
        const json root = json::parse(ifs);
        if (!root.contains("periods") || !root.at("periods").is_object()) {
            throw std::runtime_error("Missing 'periods' object in " + jsonPath);
        }
        const std::array<const char*, 2> chNames = {{"VetoNu0", "VetoNu1"}};
        for (auto it = root.at("periods").begin(); it != root.at("periods").end(); ++it) {
            const std::string per = it.key();
            if (!it.value().contains("channels")) continue;
            const auto& chs = it.value().at("channels");
            std::array<VetoNuTofSurface, 2> pairSurf{};
            for (int pl = 0; pl < 2; ++pl) {
                if (!chs.contains(chNames[pl])) continue;
                const auto& chObj = chs.at(chNames[pl]);
                if (!chObj.contains("t_bar") || !chObj.at("t_bar").is_array()) continue;
                const auto& arr = chObj.at("t_bar");
                if (arr.size() != static_cast<size_t>(kGridN * kGridN)) {
                    throw std::runtime_error("Unexpected t_bar length for " + per + "/" + chNames[pl]);
                }
                for (size_t k = 0; k < arr.size(); ++k) {
                    const double val = arr[k].get<double>();
                    if (!std::isfinite(val)) {
                        throw std::runtime_error("Non-finite t_bar entry at cell " + std::to_string(k) +
                                                 " for " + per + "/" + chNames[pl]);
                    }
                    pairSurf[pl].tBar[k] = val;
                }
                pairSurf[pl].valid = true;
            }
            if (pairSurf[0].valid && pairSurf[1].valid) {
                byPeriod.emplace(per, pairSurf);
            }
        }
        if (byPeriod.find("2024_preCaloNu") == byPeriod.end()) {
            throw std::runtime_error("Canonical period '2024_preCaloNu' missing in " + jsonPath);
        }
    }

    const std::array<VetoNuTofSurface, 2>& getPeriodOrCanonical(const std::string& period) const {
        auto it = byPeriod.find(period);
        if (it != byPeriod.end()) return it->second;
        return byPeriod.at("2024_preCaloNu");
    }

    const std::array<VetoNuTofSurface, 2>& canonical24Pre() const {
        return byPeriod.at("2024_preCaloNu");
    }
};

enum HitProvenance : int {
    kProvLinked = 0,
    kProvInferred = 1,
    kProvUnmatched = 2,
    kNumProvenance = 3
};

struct WaveformPulseInput {
    double tNs{0.0};
    double weightL{0.0};
};

struct WaveformMetrics {
    bool valid{false};
    double tPeakNs{kNaN};
    double tCfd50Ns{kNaN};
    size_t nGridPoints{0};
};

// Evaluate noiseless multi-hit Gaussian-convolved PMT waveform W(t) = sum_m L_m * exp(-(t - t_m)^2 / (2 sigma^2))
// and extract primary (leading) pulse quadratic-interpolated peak time and 50%-max rising-edge CFD time.
// Safe span clamping around earliest 1% Birks light guarantees <= ~1441 samples (zero OOM on late captures).
// When `guidePeakNs` is finite (used for W_2D guided by W_0's primary peak), locks onto the local maximum
// nearest `guidePeakNs` within +-3.0 ns to prevent pulse-hopping spikes near the 15% relative threshold.
WaveformMetrics evaluateNoiselessWaveform(const std::vector<WaveformPulseInput>& pulses,
                                          double tAnchor1PctNs,
                                          double guidePeakNs = kNaN) {
    WaveformMetrics res;
    if (pulses.empty() || !std::isfinite(tAnchor1PctNs)) return res;

    const double tStart = tAnchor1PctNs - kWfPrePadNs;
    const double tEndCap = tAnchor1PctNs + kWfMaxSpanAfter1PctNs;

    // Collect finite positive-weight hits overlapping the clamped window (with +-15 ns ~ 5.9 sigma support)
    std::vector<WaveformPulseInput> active;
    active.reserve(pulses.size());
    double tMaxInWin = tAnchor1PctNs;
    for (const auto& p : pulses) {
        if (!std::isfinite(p.tNs) || !std::isfinite(p.weightL) || p.weightL <= 0.0) continue;
        if (p.tNs < tStart - 15.0 || p.tNs > tEndCap + 15.0) continue;
        active.push_back(p);
        if (p.tNs <= tEndCap) {
            tMaxInWin = std::max(tMaxInWin, p.tNs);
        }
    }
    if (active.empty()) return res;

    const double tEnd = std::max(tStart + 24.0, std::min(tMaxInWin + kWfPostPadNs, tEndCap));
    const size_t nGrid = static_cast<size_t>(std::floor((tEnd - tStart) / kWfGridStepNs)) + 1;
    if (nGrid < 5 || nGrid > 4096) return res;
    res.nGridPoints = nGrid;

    constexpr double kInvTwoSig2 = 1.0 / (2.0 * kWfSigmaNs * kWfSigmaNs);
    auto evalWExact = [&](double t) -> double {
        double s = 0.0;
        for (const auto& p : active) {
            const double dt = t - p.tNs;
            if (std::abs(dt) > 18.0) continue; // exp(-18^2 / 13.0) < 1.5e-11
            s += p.weightL * std::exp(-dt * dt * kInvTwoSig2);
        }
        return s;
    };

    std::vector<double> W(nGrid, 0.0);
    double wMaxGlobal = 0.0;
    size_t kMaxGlobal = 0;
    for (size_t k = 0; k < nGrid; ++k) {
        const double t = tStart + static_cast<double>(k) * kWfGridStepNs;
        const double v = evalWExact(t);
        W[k] = v;
        if (v > wMaxGlobal) {
            wMaxGlobal = v;
            kMaxGlobal = k;
        }
    }
    if (!(wMaxGlobal > 0.0)) return res;

    // Collect all strict local maxima (W[k] > W[k-1] before any flat plateau, descending after plateau)
    std::vector<size_t> localMaxima;
    for (size_t k = 1; k + 1 < nGrid; ++k) {
        if (W[k] > W[k - 1] && W[k] >= W[k + 1]) {
            size_t kRight = k;
            while (kRight + 1 < nGrid && W[kRight + 1] == W[k]) {
                ++kRight;
            }
            if (kRight + 1 < nGrid && W[kRight] > W[kRight + 1]) {
                localMaxima.push_back((k + kRight) / 2);
            }
            k = kRight;
        }
    }

    size_t kPk = kMaxGlobal;
    bool foundPeak = false;
    if (std::isfinite(guidePeakNs)) {
        // Guided mode (W_2D): lock onto local maximum nearest W_0's primary peak within +-3.0 ns
        const double wGuideThr = 0.05 * wMaxGlobal;
        double bestDist = 3.0 + 1e-9;
        for (size_t km : localMaxima) {
            if (W[km] < wGuideThr) continue;
            const double tm = tStart + static_cast<double>(km) * kWfGridStepNs;
            const double dist = std::abs(tm - guidePeakNs);
            if (dist < bestDist) {
                bestDist = dist;
                kPk = km;
                foundPeak = true;
            }
        }
    }
    if (!foundPeak) {
        // Primary leading-pulse scan: first local maximum above kWfPrimaryRelThresh * wMaxGlobal
        const double wThr = kWfPrimaryRelThresh * wMaxGlobal;
        for (size_t km : localMaxima) {
            if (W[km] >= wThr) {
                kPk = km;
                foundPeak = true;
                break;
            }
        }
    }
    if (!foundPeak) {
        kPk = kMaxGlobal;
    }

    // 3-point parabolic interpolation around kPk for peak time & peak height
    double tPeak = tStart + static_cast<double>(kPk) * kWfGridStepNs;
    double wPeak = W[kPk];
    if (kPk > 0 && kPk + 1 < nGrid) {
        const double ym = W[kPk - 1];
        const double y0 = W[kPk];
        const double yp = W[kPk + 1];
        const double denom = ym - 2.0 * y0 + yp;
        if (denom < -1e-30) {
            const double delta = std::clamp(0.5 * (ym - yp) / denom, -0.5, 0.5);
            tPeak = tStart + (static_cast<double>(kPk) + delta) * kWfGridStepNs;
            wPeak = std::max(y0, evalWExact(tPeak));
        }
    }

    // 50%-max rising-edge CFD crossing immediately preceding kPk, refined via exact bisection (< 1e-6 ns)
    const double wHalf = 0.5 * wPeak;
    double tCfd50 = kNaN;
    for (size_t k = kPk; k >= 1; --k) {
        if (W[k - 1] < wHalf && W[k] >= wHalf) {
            double lo = tStart + static_cast<double>(k - 1) * kWfGridStepNs;
            double hi = tStart + static_cast<double>(k) * kWfGridStepNs;
            for (int iter = 0; iter < 16; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (evalWExact(mid) < wHalf) lo = mid;
                else hi = mid;
            }
            tCfd50 = 0.5 * (lo + hi);
            break;
        }
    }

    res.valid = std::isfinite(tPeak) && std::isfinite(tCfd50);
    res.tPeakNs = tPeak;
    res.tCfd50Ns = tCfd50;
    return res;
}

struct WaveformShiftPair {
    bool valid{false};
    double dtPeakNs{kNaN};
    double dtCfd50Ns{kNaN};
};

// Compute earliest 1% Birks-light anchor time from a list of positive-weight pulses
double computeEarliest1PctTime(const std::vector<WaveformPulseInput>& pulses) {
    if (pulses.empty()) return kNaN;
    std::vector<WaveformPulseInput> sorted;
    sorted.reserve(pulses.size());
    double totL = 0.0;
    for (const auto& p : pulses) {
        if (!std::isfinite(p.tNs) || !std::isfinite(p.weightL) || p.weightL <= 0.0) continue;
        sorted.push_back(p);
        totL += p.weightL;
    }
    if (sorted.empty() || !(totL > 0.0)) return kNaN;
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.tNs < b.tNs; });
    const double target = 0.01 * totL;
    double acc = 0.0;
    for (const auto& p : sorted) {
        acc += p.weightL;
        if (acc >= target) return p.tNs;
    }
    return sorted.front().tNs;
}

WaveformShiftPair computeWaveformShift(const std::vector<WaveformPulseInput>& pulses0,
                                       const std::vector<WaveformPulseInput>& pulses2D,
                                       const WaveformMetrics& baseMetrics,
                                       double tAnchor1PctNs) {
    WaveformShiftPair out;
    if (!baseMetrics.valid || pulses0.size() != pulses2D.size() || pulses2D.empty()) return out;
    const auto m2d = evaluateNoiselessWaveform(pulses2D, tAnchor1PctNs, baseMetrics.tPeakNs);
    if (!m2d.valid) return out;
    out.valid = true;
    out.dtPeakNs = m2d.tPeakNs - baseMetrics.tPeakNs;
    out.dtCfd50Ns = m2d.tCfd50Ns - baseMetrics.tCfd50Ns;
    return out;
}

struct PlateBackscatterTruth {
    int nHits{0};
    double sumEMeV{0.0};
    double sumQuenchedEMeV{0.0};
    double tSpreadNs{0.0};

    // (T-i) Raw-E centroid
    double xEw{kNaN}, yEw{kNaN}, zEw{kNaN}, tEw{kNaN};

    // (T-ii) Birks-L centroid & spatial spread
    double xQw{kNaN}, yQw{kNaN}, zQw{kNaN};
    double rmsXQw{kNaN}, rmsYQw{kNaN}, covXYQw{kNaN};
    double fOut150Qw{kNaN};

    // (T-iii) Leading-photocathode [t_PMT,min, t_PMT,min + 2.5 ns] Birks-L centroid (canonical 2024_preCaloNu)
    double xLeadPmt{kNaN}, yLeadPmt{kNaN}, tLeadPmt{kNaN}, fLeadQe{kNaN};

    // Earliest hit (minimum t_corr)
    double xFirst{kNaN}, yFirst{kNaN}, tFirst{kNaN};

    // (T-iv) Multi-hit PMT waveform convolution time shifts
    double dt2dWfPeak24Pre{kNaN}, dt2dWfPeakPer{kNaN};
    double dt2dWfCfd5024Pre{kNaN}, dt2dWfCfd50Per{kNaN};

    // Per-hit species breakdown (raw-E dominant + Birks-L dominant + fractions summing to 1.0)
    int domCat{0};
    int domCatQe{0};
    int domPdg{0};
    int domProv{-1};
    double qFracEm{0.0}, qFracPiP{0.0}, qFracNRec{0.0}, qFracUnmLo{0.0};
    double eFracEm{0.0}, eFracPiP{0.0}, eFracNRec{0.0}, eFracUnmLo{0.0};
};

struct EventBackscatterTruth {
    int mcEventNbr{-1};
    double primX{kNaN}, primY{kNaN}, primZ{kNaN};
    bool hasPrimVtx{false};
    PlateBackscatterTruth plate[2];
};

EventBackscatterTruth dissectBackscatterTruth(
    const ScintHitCollection_p1a* hitsCol,
    const McEventCollection_p6* mcCol,
    const std::array<VetoNuTofSurface, 2>& surf24Pre,
    const std::array<VetoNuTofSurface, 2>& surfPer,
    bool samePerAs24Pre,
    const VetoNuGeoTransform& geo = VetoNuGeoTransform::officialDefault()) {

    EventBackscatterTruth out;
    if (!hitsCol && !mcCol) return out;

    const auto* mc = static_cast<const McEventColAcc*>(mcCol);
    std::unordered_map<int, const GenParticleAcc*> partByBc;
    std::unordered_map<int, const GenVertexAcc*> vtxByBc;
    std::vector<const GenVertexAcc*> vnVertices;
    std::vector<const GenParticleAcc*> backParticles;
    int primVtxBc = 0;

    if (mc && !mc->genEvents().empty()) {
        const auto& ev0 = static_cast<const GenEventAcc&>(mc->genEvents()[0]);
        out.mcEventNbr = ev0.eventNbr();
        const auto& verts = mc->genVertices();
        const auto& parts = mc->genParticles();
        partByBc.reserve(parts.size() * 2 + 8);
        vtxByBc.reserve(verts.size() * 2 + 8);

        const size_t vBeg = std::min<size_t>(ev0.verticesBegin(), verts.size());
        const size_t vEnd = std::min<size_t>(ev0.verticesEnd(), verts.size());
        for (size_t iv = vBeg; iv < vEnd; ++iv) {
            const auto* gv = static_cast<const GenVertexAcc*>(&verts[iv]);
            vtxByBc[gv->barcode()] = gv;
            double sx = 0.0, sy = 0.0, sz = 0.0;
            geo.worldToStation(gv->x(), gv->y(), gv->z(), sx, sy, sz);
            if (std::abs(sz) <= 60.0 && std::abs(sx) <= 220.0 && std::abs(sy) <= 250.0) {
                vnVertices.push_back(gv);
            }
        }
        const GenVertexAcc* primV = nullptr;
        auto itSig = vtxByBc.find(ev0.signalProcessVtx());
        if (itSig != vtxByBc.end()) {
            primV = itSig->second;
        } else if (vBeg < vEnd) {
            primV = static_cast<const GenVertexAcc*>(&verts[vBeg]);
        }
        if (primV != nullptr) {
            out.primX = primV->x();
            out.primY = primV->y();
            out.primZ = primV->z();
            out.hasPrimVtx = true;
            primVtxBc = primV->barcode();
        }
        double nx = 0.0, ny = 0.0, nz = 1.0;
        geo.plateNormalWorld(nx, ny, nz);
        const size_t pBeg = std::min<size_t>(ev0.particlesBegin(), parts.size());
        const size_t pEnd = std::min<size_t>(ev0.particlesEnd(), parts.size());
        for (size_t ip = pBeg; ip < pEnd; ++ip) {
            const auto* gp = static_cast<const GenParticleAcc*>(&parts[ip]);
            partByBc[gp->barcode()] = gp;
            const double pDotNorm = gp->px() * nx + gp->py() * ny + gp->pz() * nz;
            if (pDotNorm < -1e-3) {
                auto itProd = vtxByBc.find(gp->prodVtx());
                if (itProd != vtxByBc.end()) {
                    double sx = 0.0, sy = 0.0, sz = 0.0;
                    geo.worldToStation(itProd->second->x(), itProd->second->y(), itProd->second->z(), sx, sy, sz);
                    if (sz > -40.0) {
                        backParticles.push_back(gp);
                    }
                }
            }
        }
    }

    struct DecodedHit {
        int plate{0};
        double tHit{0.0};
        double xWorld{0.0}, yWorld{0.0}, zWorld{0.0};
        double eneMeV{0.0};
        double lenMm{0.0};
        int barcode{0};
    };
    std::vector<DecodedHit> hits;
    if (hitsCol) {
        hits.reserve(hitsCol->m_hitEne_2b.size());

        // Exact ScintHitCollection_p1a decoding (matching t3_genie_hits_scanner.cxx:479-538 with OOB safety)
        constexpr double kEneUnit = 1.0e-5;
        constexpr double kLenUnit = 1.0e-5;
        constexpr double kAngUnit = 1.0e-5;
        constexpr double kHalfMax = 32768.0;
        constexpr unsigned short k2bMax = static_cast<unsigned short>(-1);

        size_t hitCount = 0, angleCount = 0;
        size_t idxBC = 0, idxId = 0, idxEne4b = 0, idxLen4b = 0;
        unsigned int endHit = 0, endBC = 0, endId = 0;

        const size_t nStrings = hitsCol->m_nHits.size();
        for (size_t i = 0; i < nStrings; ++i) {
            const unsigned int nInStr = hitsCol->m_nHits[i];
            if (!nInStr) continue;
            if (i >= hitsCol->m_hit1_meanTime.size() ||
                i >= hitsCol->m_hit1_theta.size() ||
                i >= hitsCol->m_hit1_phi.size() ||
                i >= hitsCol->m_hit1_x0.size() ||
                i >= hitsCol->m_hit1_y0.size() ||
                i >= hitsCol->m_hit1_z0.size()) {
                break;
            }
            const unsigned int start = endHit;
            endHit += nInStr;
            const double t0 = hitsCol->m_hit1_meanTime[i];
            const double th0 = hitsCol->m_hit1_theta[i];
            const double ph0 = hitsCol->m_hit1_phi[i];
            double curX = hitsCol->m_hit1_x0[i];
            double curY = hitsCol->m_hit1_y0[i];
            double curZ = hitsCol->m_hit1_z0[i];

            for (unsigned int j = start; j < endHit; ++j) {
                if (hitCount >= hitsCol->m_hitEne_2b.size() || hitCount >= hitsCol->m_hitLength_2b.size()) {
                    break;
                }
                while (idxBC + 1 < hitsCol->m_nBC.size() && j >= endBC + hitsCol->m_nBC[idxBC]) {
                    endBC += hitsCol->m_nBC[idxBC++];
                }
                while (idxId + 1 < hitsCol->m_nId.size() && j >= endId + hitsCol->m_nId[idxId]) {
                    endId += hitsCol->m_nId[idxId++];
                }
                const unsigned long hid = (idxId < hitsCol->m_id.size()) ? hitsCol->m_id[idxId] : 0UL;
                const int plate = (hid == 43 || hid == 83 || hid >= 40) ? 1 : 0;
                const int bc = (idxBC < hitsCol->m_barcode.size()) ? static_cast<int>(hitsCol->m_barcode[idxBC]) : 0;

                const unsigned short e2 = hitsCol->m_hitEne_2b[hitCount];
                const unsigned short l2 = hitsCol->m_hitLength_2b[hitCount];
                double ene = 0.0;
                if (e2 < k2bMax) {
                    ene = e2 * kEneUnit;
                } else if (idxEne4b < hitsCol->m_hitEne_4b.size()) {
                    ene = hitsCol->m_hitEne_4b[idxEne4b++];
                }
                double len = 0.0;
                if (l2 < k2bMax) {
                    len = l2 * kLenUnit;
                } else if (idxLen4b < hitsCol->m_hitLength_4b.size()) {
                    len = hitsCol->m_hitLength_4b[idxLen4b++];
                }

                double dTh = 0.0, dPh = 0.0;
                if (j > start) {
                    if (angleCount < hitsCol->m_dTheta.size() && angleCount < hitsCol->m_dPhi.size()) {
                        dTh = (static_cast<double>(hitsCol->m_dTheta[angleCount]) - kHalfMax) * kAngUnit;
                        dPh = (static_cast<double>(hitsCol->m_dPhi[angleCount]) - kHalfMax) * kAngUnit;
                    }
                }

                const double th = th0 + dTh;
                const double ph = ph0 + dPh;
                const double stepX = len * std::sin(th) * std::cos(ph);
                const double stepY = len * std::sin(th) * std::sin(ph);
                const double stepZ = len * std::cos(th);
                const double midX = curX + 0.5 * stepX;
                const double midY = curY + 0.5 * stepY;
                const double midZ = curZ + 0.5 * stepZ;

                double xW = 0.0, yW = 0.0, zW = 0.0;
                geo.localToWorld(plate, midX, midY, midZ, xW, yW, zW);
                hits.push_back({plate, t0, xW, yW, zW, ene, len, bc});

                curX += stepX;
                curY += stepY;
                curZ += stepZ;
                ++hitCount;
                if (j > start) ++angleCount;
            }
        }
    }

    double normX = 0.0, normY = 0.0, normZ = 1.0;
    geo.plateNormalWorld(normX, normY, normZ);

    auto walkLinkedAncestry = [&](const GenParticleAcc* startPart, bool& hasNeutronAnc) {
        hasNeutronAnc = (std::abs(startPart->pdgId()) == 2112);
        std::unordered_set<int> visitedVtx;
        const GenParticleAcc* cur = startPart;
        for (int depth = 0; depth < 64 && cur != nullptr; ++depth) {
            if (std::abs(cur->pdgId()) == 2112) hasNeutronAnc = true;
            const int vbc = cur->prodVtx();
            if (vbc == 0) break;
            if (out.hasPrimVtx && vbc == primVtxBc) break;
            if (!visitedVtx.insert(vbc).second) break;
            auto itV = vtxByBc.find(vbc);
            if (itV == vtxByBc.end() || itV->second->particlesIn().empty()) break;
            for (int inBc : itV->second->particlesIn()) {
                auto itIn = partByBc.find(inBc);
                if (itIn != partByBc.end() && std::abs(itIn->second->pdgId()) == 2112) {
                    hasNeutronAnc = true;
                }
            }
            auto itNext = partByBc.find(itV->second->particlesIn()[0]);
            cur = (itNext != partByBc.end()) ? itNext->second : nullptr;
        }
    };

    auto classifyHit = [&](const DecodedHit& h, int& catOut, int& pdgOut, int& provOut) {
        catOut = 0;
        pdgOut = 0;
        provOut = kProvUnmatched;

        if (h.barcode > 0) {
            auto itP = partByBc.find(h.barcode);
            if (itP != partByBc.end()) {
                provOut = kProvLinked;
                const auto* gp = itP->second;
                double pZ = 0.0;
                int momPdg = 0;
                auto itV = vtxByBc.find(gp->prodVtx());
                if (itV != vtxByBc.end()) {
                    const auto* pv = itV->second;
                    pZ = pv->z();
                    if (!pv->particlesIn().empty()) {
                        auto itM = partByBc.find(pv->particlesIn()[0]);
                        if (itM != partByBc.end()) momPdg = itM->second->pdgId();
                    }
                }
                bool hasNeutAnc = false;
                walkLinkedAncestry(gp, hasNeutAnc);

                const int pdg = gp->pdgId();
                const int apdg = std::abs(pdg);
                const int amom = std::abs(momPdg);
                pdgOut = pdg;
                if (pdg > 1000000000 || amom == 2112 || (hasNeutAnc && (apdg == 2212 || pdg > 1000000000))) {
                    catOut = 4;
                } else if (apdg == 2212) {
                    catOut = 1;
                } else if (apdg == 211) {
                    catOut = 2;
                } else if (apdg == 321) {
                    catOut = 3;
                } else if (apdg == 11) {
                    catOut = (momPdg == 22 || pZ < -3050.0) ? 5 : 6;
                } else if (apdg == 13) {
                    catOut = 7;
                } else {
                    catOut = 10;
                }
                return;
            }
        }

        // Unlinked hit: match local GenVertex inside VetoNu (30 mm sphere, |dNorm| < 25 mm, causal)
        const GenVertexAcc* bestV = nullptr;
        double bestD2 = 30.0 * 30.0;
        for (const auto* gv : vnVertices) {
            const double dx = gv->x() - h.xWorld;
            const double dy = gv->y() - h.yWorld;
            const double dz = gv->z() - h.zWorld;
            const double dNorm = dx * normX + dy * normY + dz * normZ;
            const double d2 = dx * dx + dy * dy + dz * dz;
            const double tVtxNs = static_cast<double>(gv->t()) / 299.792458;
            const bool causalOk = !std::isfinite(tVtxNs) || (h.tHit + 1.0 >= tVtxNs);
            if (causalOk && std::abs(dNorm) < 25.0 && d2 < bestD2) {
                bestD2 = d2;
                bestV = gv;
            }
        }
        if (bestV != nullptr && !bestV->particlesIn().empty()) {
            auto itIn = partByBc.find(bestV->particlesIn()[0]);
            if (itIn != partByBc.end()) {
                provOut = kProvInferred;
                const int pinPdg = itIn->second->pdgId();
                if (std::abs(pinPdg) == 2112) {
                    catOut = 4;
                    pdgOut = -2112;
                } else if (pinPdg == 22) {
                    catOut = 5;
                    pdgOut = -22;
                } else {
                    const int ap = std::abs(pinPdg);
                    catOut = (ap == 2212) ? 1 : ((ap == 211) ? 2 : ((ap == 321) ? 3 : 10));
                    pdgOut = pinPdg;
                }
                return;
            }
        }

        // Fallback: backward-exiting particle ray intersection with plate plane (25 mm radius, causal)
        const GenParticleAcc* bestBack = nullptr;
        double bestR = 25.0;
        for (const auto* gp : backParticles) {
            const double pDotNorm = gp->px() * normX + gp->py() * normY + gp->pz() * normZ;
            if (pDotNorm >= -1e-3) continue;
            auto itPv = vtxByBc.find(gp->prodVtx());
            if (itPv == vtxByBc.end()) continue;
            const auto* pv = itPv->second;
            const double tVtxNs = static_cast<double>(pv->t()) / 299.792458;
            if (std::isfinite(tVtxNs) && (h.tHit + 1.0 < tVtxNs)) continue;
            const double dPlane = (h.xWorld - pv->x()) * normX +
                                  (h.yWorld - pv->y()) * normY +
                                  (h.zWorld - pv->z()) * normZ;
            if (dPlane > 5.0) continue;
            const double sRay = dPlane / pDotNorm;
            const double xExp = pv->x() + gp->px() * sRay;
            const double yExp = pv->y() + gp->py() * sRay;
            const double zExp = pv->z() + gp->pz() * sRay;
            const double dist = std::sqrt((xExp - h.xWorld) * (xExp - h.xWorld) +
                                          (yExp - h.yWorld) * (yExp - h.yWorld) +
                                          (zExp - h.zWorld) * (zExp - h.zWorld));
            if (dist < bestR) {
                bestR = dist;
                bestBack = gp;
            }
        }
        if (bestBack != nullptr) {
            provOut = kProvInferred;
            const int ap = std::abs(bestBack->pdgId());
            if (ap == 2112) {
                catOut = 4;
                pdgOut = -2112;
            } else if (ap == 22) {
                catOut = 5;
                pdgOut = -22;
            } else {
                catOut = (ap == 2212) ? 1 : ((ap == 211) ? 2 : ((ap == 321) ? 3 : ((ap == 11) ? 6 : 10)));
                pdgOut = bestBack->pdgId();
            }
            return;
        }

        provOut = kProvUnmatched;
        const double hitDedx = h.eneMeV / std::max(0.02, h.lenMm);
        catOut = (hitDedx > 0.45) ? 8 : 9;
        pdgOut = (catOut == 8) ? 990001 : 990002;
    };

    for (int pl = 0; pl < 2; ++pl) {
        auto& info = out.plate[pl];
        const double zNomM = geo.plateWorldCenterZ(pl) * 1e-3;
        const double tOffset = zNomM / kSpeedOfLightMPerNs;

        struct PlateHitEval {
            double xW, yW, zW;
            double tCorr;
            double tPmt24Pre;
            double tBar24Pre;
            double tBarPer;
            double eneMeV;
            double qEneMeV;
        };
        std::vector<PlateHitEval> pHits;
        pHits.reserve(hits.size());

        struct SrcBucket {
            int pdg{0};
            int prov{kProvUnmatched};
            double sumE{0.0};
            double sumQE{0.0};
        };
        std::map<std::tuple<int, int, int>, SrcBucket> buckets;

        double sumE = 0.0, sumQE = 0.0;
        double wEx = 0.0, wEy = 0.0, wEz = 0.0, wEt = 0.0;
        double wQx = 0.0, wQy = 0.0, wQz = 0.0, qOut150 = 0.0;
        double tMin = 1e18, tMax = -1e18;
        double tPmtMin = 1e18;
        double bestFirstT = 1e18, bestFirstQ = -1.0;
        double firstX = kNaN, firstY = kNaN;

        double qEm = 0.0, qPiP = 0.0, qNRec = 0.0, qUnmLo = 0.0;
        double eEm = 0.0, ePiP = 0.0, eNRec = 0.0, eUnmLo = 0.0;

        for (const auto& h : hits) {
            if (h.plate != pl) continue;
            ++info.nHits;
            const double tCorr = h.tHit - tOffset;
            const double hitDedx = h.eneMeV / std::max(0.02, h.lenMm);
            const double qEne = h.eneMeV / (1.0 + kBirksKbMmPerMeV * std::max(0.0, hitDedx));
            const double tb24 = surf24Pre[pl].evalOmega(h.xWorld, h.yWorld);
            const double tbPer = samePerAs24Pre ? tb24 : surfPer[pl].evalOmega(h.xWorld, h.yWorld);
            const double tPmt24 = tCorr + tb24;

            pHits.push_back({h.xWorld, h.yWorld, h.zWorld, tCorr, tPmt24, tb24, tbPer, h.eneMeV, qEne});

            tMin = std::min(tMin, tCorr);
            tMax = std::max(tMax, tCorr);
            if (qEne > 0.0) {
                tPmtMin = std::min(tPmtMin, tPmt24);
            }
            if (tCorr < bestFirstT - 1e-9 || (std::abs(tCorr - bestFirstT) <= 1e-9 && qEne > bestFirstQ)) {
                bestFirstT = tCorr;
                bestFirstQ = qEne;
                firstX = h.xWorld;
                firstY = h.yWorld;
            }

            sumE += h.eneMeV;
            sumQE += qEne;
            wEx += h.eneMeV * h.xWorld;
            wEy += h.eneMeV * h.yWorld;
            wEz += h.eneMeV * h.zWorld;
            wEt += h.eneMeV * tCorr;

            wQx += qEne * h.xWorld;
            wQy += qEne * h.yWorld;
            wQz += qEne * h.zWorld;
            if (std::abs(h.xWorld) > 150.0 || std::abs(h.yWorld) > 150.0) {
                qOut150 += qEne;
            }

            int cat = 0, pdg = 0, prov = kProvUnmatched;
            classifyHit(h, cat, pdg, prov);

            // Exhaustive 4-bucket partition over all categories 1..10 -> exact sum == 1.0
            if (cat == 5 || cat == 6) {
                qEm += qEne;
                eEm += h.eneMeV;
            } else if (cat == 4 || cat == 8) {
                qNRec += qEne;
                eNRec += h.eneMeV;
            } else if (cat == 9) {
                qUnmLo += qEne;
                eUnmLo += h.eneMeV;
            } else {
                // cat in {1:p, 2:pi, 3:K, 7:mu, 10:other tracked hadron}
                qPiP += qEne;
                ePiP += h.eneMeV;
            }

            auto& b = buckets[{cat, pdg, prov}];
            b.pdg = pdg;
            b.prov = prov;
            b.sumE += h.eneMeV;
            b.sumQE += qEne;
        }

        info.sumEMeV = sumE;
        info.sumQuenchedEMeV = sumQE;

        if (info.nHits > 0) {
            info.tSpreadNs = std::max(0.0, tMax - tMin);
            info.tFirst = bestFirstT;
            info.xFirst = firstX;
            info.yFirst = firstY;
        }

        if (sumE > 0.0) {
            info.xEw = wEx / sumE;
            info.yEw = wEy / sumE;
            info.zEw = wEz / sumE;
            info.tEw = wEt / sumE;
            info.eFracEm = eEm / sumE;
            info.eFracPiP = ePiP / sumE;
            info.eFracNRec = eNRec / sumE;
            info.eFracUnmLo = eUnmLo / sumE;

            double bestE = -1.0;
            for (const auto& [key, b] : buckets) {
                if (b.sumE > bestE) {
                    bestE = b.sumE;
                    info.domCat = std::get<0>(key);
                    info.domPdg = b.pdg;
                    info.domProv = b.prov;
                }
            }
        }

        if (sumQE > 0.0) {
            info.xQw = wQx / sumQE;
            info.yQw = wQy / sumQE;
            info.zQw = wQz / sumQE;
            info.fOut150Qw = qOut150 / sumQE;
            info.qFracEm = qEm / sumQE;
            info.qFracPiP = qPiP / sumQE;
            info.qFracNRec = qNRec / sumQE;
            info.qFracUnmLo = qUnmLo / sumQE;

            double bestQE = -1.0;
            for (const auto& [key, b] : buckets) {
                if (b.sumQE > bestQE) {
                    bestQE = b.sumQE;
                    info.domCatQe = std::get<0>(key);
                }
            }

            // Spatial second moments around Birks-L centroid + (T-iii) leading-PMT window + (T-iv) pulses
            double varX = 0.0, varY = 0.0, covXY = 0.0;
            double leadQ = 0.0, leadQx = 0.0, leadQy = 0.0, leadQt = 0.0;

            std::vector<WaveformPulseInput> pulses0, pulses24Pre, pulsesPer;
            pulses0.reserve(pHits.size());
            pulses24Pre.reserve(pHits.size());
            if (!samePerAs24Pre) pulsesPer.reserve(pHits.size());

            for (const auto& ph : pHits) {
                if (!(ph.qEneMeV > 0.0)) continue;
                const double dx = ph.xW - info.xQw;
                const double dy = ph.yW - info.yQw;
                varX += ph.qEneMeV * dx * dx;
                varY += ph.qEneMeV * dy * dy;
                covXY += ph.qEneMeV * dx * dy;

                if (ph.tPmt24Pre <= tPmtMin + kLeadEdgeWinNs) {
                    leadQ += ph.qEneMeV;
                    leadQx += ph.qEneMeV * ph.xW;
                    leadQy += ph.qEneMeV * ph.yW;
                    leadQt += ph.qEneMeV * ph.tPmt24Pre;
                }

                pulses0.push_back({ph.tCorr, ph.qEneMeV});
                pulses24Pre.push_back({ph.tCorr + ph.tBar24Pre, ph.qEneMeV});
                if (!samePerAs24Pre) {
                    pulsesPer.push_back({ph.tCorr + ph.tBarPer, ph.qEneMeV});
                }
            }

            info.rmsXQw = std::sqrt(std::max(0.0, varX / sumQE));
            info.rmsYQw = std::sqrt(std::max(0.0, varY / sumQE));
            info.covXYQw = covXY / sumQE;

            if (leadQ > 0.0) {
                info.xLeadPmt = leadQx / leadQ;
                info.yLeadPmt = leadQy / leadQ;
                info.tLeadPmt = leadQt / leadQ;
                info.fLeadQe = leadQ / sumQE;
            }

            // (T-iv) Multi-hit PMT waveform convolution time shift
            const double t1Pct = computeEarliest1PctTime(pulses0);
            const auto baseWf = evaluateNoiselessWaveform(pulses0, t1Pct);
            const auto sh24 = computeWaveformShift(pulses0, pulses24Pre, baseWf, t1Pct);
            if (sh24.valid) {
                info.dt2dWfPeak24Pre = sh24.dtPeakNs;
                info.dt2dWfCfd5024Pre = sh24.dtCfd50Ns;
            }
            if (samePerAs24Pre) {
                info.dt2dWfPeakPer = info.dt2dWfPeak24Pre;
                info.dt2dWfCfd50Per = info.dt2dWfCfd5024Pre;
            } else {
                const auto shPer = computeWaveformShift(pulses0, pulsesPer, baseWf, t1Pct);
                if (shPer.valid) {
                    info.dt2dWfPeakPer = shPer.dtPeakNs;
                    info.dt2dWfCfd50Per = shPer.dtCfd50Ns;
                }
            }
        }
    }

    return out;
}

// Key row loaded from `keys_<run>.root` (matching prep_s223_v7_hits_keys.py schema)
struct KeyEventRow {
    Int_t run{0};
    Long64_t eventID{0};
    Int_t subfile{0};
    Int_t hitsEntry{0};
    UChar_t validPosMask{0};
    UShort_t vaultFlags{0};
    Float_t trkX[8]{};
    Float_t trkY[8]{};
    Float_t leadPz0GeV{kNaNF};
    Float_t leadQ{kNaNF};
    Float_t leadThetaMrad{kNaNF};
    Float_t truthXMm{kNaNF};
    Float_t truthYMm{kNaNF};
    Float_t truthZMm{kNaNF};
    Float_t truthEGeV{kNaNF};
    Float_t truthYInel{kNaNF};
    UChar_t inLeadBlock{0};
    Float_t vn0QRed{-1.0f};
    Float_t vn1QRed{-1.0f};
    Int_t pmtStatus[16]{};
    Float_t pmtLoc[16]{};
    Float_t pmtQRaw[16]{};
    Float_t pmtWidth[16]{};
};

// Reconstruct exact 14-channel RawInputArray matching UnifiedEngineCore::buildRawChannelsFrom16Pmts
RawInputArray buildMcRawInputsFromKey(const KeyEventRow& k,
                                      const TimingCalibrator& calib,
                                      double& leadYTrigOut) {
    RawInputArray raw{};
    auto isValidPlane = [&](int p) -> bool {
        if ((k.validPosMask & static_cast<UChar_t>(1u << p)) == 0) return false;
        const double xx = k.trkX[p];
        const double yy = k.trkY[p];
        return std::isfinite(xx) && std::isfinite(yy) && std::abs(xx) < 1000.0 && std::abs(yy) < 1000.0;
    };

    const bool okTr = isValidPlane(3);
    leadYTrigOut = okTr ? static_cast<double>(k.trkY[3]) : kNaN;

    const bool hasNativeVeto11 = (k.vaultFlags & kVaultFlagHasNativeV11) != 0;
    const bool hasPreshower23 = (k.vaultFlags & kVaultFlagHasPs23) != 0;
    const bool hasMuon = (k.vaultFlags & kVaultFlagHasMuon) != 0;

    auto fillSlot = [&](int chIdx, bool present, int planeIdx, int pmtIdx) {
        auto& slot = raw[chIdx];
        const int st = k.pmtStatus[pmtIdx];
        slot = TimingCalib::RawChannelInput{};
        slot.present = present;
        slot.rawStatus = present ? st : -1;
        slot.isDigitizer2 = present && TimingCalibrator::isDigitizer2Status(st);
        slot.goodStatus = present && TimingCalibrator::isGoodTimingWaveformStatus(st);
        slot.localTime = k.pmtLoc[pmtIdx];
        slot.rawCharge = k.pmtQRaw[pmtIdx];
        slot.width = k.pmtWidth[pmtIdx];
        const bool okP = isValidPlane(planeIdx);
        slot.xMm = okP ? static_cast<double>(k.trkX[planeIdx]) : 999999.0;
        slot.yMm = okP ? static_cast<double>(k.trkY[planeIdx]) : 999999.0;
        slot.validPos = okP;
    };

    fillSlot(0, true, 0, 0);
    fillSlot(1, true, 0, 1);
    fillSlot(2, true, 1, 2);
    fillSlot(3, hasNativeVeto11, 1, 3);
    fillSlot(4, true, 2, 4);
    fillSlot(5, true, 2, 5);
    fillSlot(8, true, 4, 10);
    fillSlot(9, true, 5, 11);
    fillSlot(10, hasPreshower23, 4, 12);
    fillSlot(11, hasPreshower23, 5, 13);
    fillSlot(12, hasMuon, 6, 14);
    fillSlot(13, hasMuon, 7, 15);

    const TimingCalib::TimingPairCalib* pair01 = calib.getMcTimingPairCalib(k.run, 0);
    const TimingCalib::TimingPairCalib* pair23 = calib.getMcTimingPairCalib(k.run, 1);
    const double xTr = okTr ? static_cast<double>(k.trkX[3]) : 999999.0;
    const double yTr = okTr ? static_cast<double>(k.trkY[3]) : 999999.0;
    raw[6] = TimingCalibrator::combineTimingPairMCWithStatus(
        k.pmtStatus[6], k.pmtLoc[6], k.pmtQRaw[6], k.pmtWidth[6],
        k.pmtStatus[7], k.pmtLoc[7], k.pmtQRaw[7], k.pmtWidth[7],
        xTr, yTr, okTr, pair01);
    raw[7] = TimingCalibrator::combineTimingPairMCWithStatus(
        k.pmtStatus[8], k.pmtLoc[8], k.pmtQRaw[8], k.pmtWidth[8],
        k.pmtStatus[9], k.pmtLoc[9], k.pmtQRaw[9], k.pmtWidth[9],
        xTr, yTr, okTr, pair23);

    return raw;
}

using RunSubKey = std::pair<int, int>;
struct RunSubKeyHash {
    size_t operator()(const RunSubKey& p) const noexcept {
        return (static_cast<size_t>(static_cast<uint32_t>(p.first)) << 24) ^
               static_cast<size_t>(static_cast<uint32_t>(p.second));
    }
};

struct HitsMapData {
    std::unordered_map<RunSubKey, std::string, RunSubKeyHash> subToPath;
    bool restrictToMapKeys{false};
};

// Load HITS map from either a job-spec TSV (`run\tsubfile\tpath` where `path` may be "MISSING")
// or `manifest_55runs.json` produced by `prep_s223_v7_hits_keys.py`.
HitsMapData loadHitsMapFile(const std::string& mapPath, bool restrictWhenTsv = true) {
    HitsMapData out;
    const std::filesystem::path p(mapPath);
    if (!std::filesystem::exists(p)) {
        throw std::runtime_error("HITS map file does not exist: " + mapPath);
    }

    if (p.extension() == ".json") {
        std::ifstream ifs(p);
        const json j = json::parse(ifs);
        if (!j.contains("runs") || !j.at("runs").is_object()) {
            throw std::runtime_error("Invalid manifest JSON (missing 'runs'): " + mapPath);
        }
        for (auto it = j.at("runs").begin(); it != j.at("runs").end(); ++it) {
            const int run = std::stoi(it.key());
            if (!it.value().contains("subfiles") || !it.value().at("subfiles").is_object()) continue;
            const auto& subs = it.value().at("subfiles");
            for (auto sit = subs.begin(); sit != subs.end(); ++sit) {
                const int sub = std::stoi(sit.key());
                out.subToPath[{run, sub}] = sit.value().get<std::string>();
            }
        }
        out.restrictToMapKeys = false;
        return out;
    }

    // TSV format: run \t subfile \t path (optional comment lines starting with #)
    std::ifstream ifs(p);
    std::string line;
    while (std::getline(ifs, line)) {
        const auto pos0 = line.find_first_not_of(" \t\r\n");
        if (pos0 == std::string::npos || line[pos0] == '#') continue;
        std::stringstream ss(line);
        std::string runTok, subTok, pathTok;
        if (!std::getline(ss, runTok, '\t')) continue;
        if (!std::getline(ss, subTok, '\t')) continue;
        std::getline(ss, pathTok, '\t');
        const auto trim = [](std::string& s) {
            const auto a = s.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) { s.clear(); return; }
            const auto b = s.find_last_not_of(" \t\r\n");
            s = s.substr(a, b - a + 1);
        };
        trim(runTok);
        trim(subTok);
        trim(pathTok);
        if (runTok == "run") continue; // optional header
        const int run = std::stoi(runTok);
        const int sub = std::stoi(subTok);
        if (pathTok == "MISSING") pathTok.clear();
        out.subToPath[{run, sub}] = pathTok;
    }
    out.restrictToMapKeys = restrictWhenTsv;
    return out;
}

// Fallback EOS discovery via run3_timing_manifest.json `/bck/<tag>` -> `/sim/<tag>`
void populateHitsMapFromTimingManifest(const std::string& timingManifestPath,
                                       int targetRun,
                                       HitsMapData& out) {
    std::ifstream ifs(timingManifestPath);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open run3_timing_manifest.json: " + timingManifestPath);
    }
    const json m = json::parse(ifs);
    const std::string rStr = std::to_string(targetRun);
    if (!m.contains("genie_mc_runs") || !m.at("genie_mc_runs").contains(rStr)) {
        throw std::runtime_error("Run " + rStr + " not found in genie_mc_runs of " + timingManifestPath);
    }
    const std::string globStr = m.at("genie_mc_runs").at(rStr).at("glob").get<std::string>();
    const auto bckPos = globStr.find("/bck/");
    if (bckPos == std::string::npos) {
        throw std::runtime_error("Cannot parse '/bck/<tag>' from glob: " + globStr);
    }
    const std::string tail = globStr.substr(bckPos + 5);
    const auto slashPos = tail.find('/');
    const std::string simTag = (slashPos == std::string::npos) ? tail : tail.substr(0, slashPos);
    const std::string dir = "/eos/experiment/fasernu-data0/faser/sim/mc24/genie/" + rStr + "/sim/" + simTag;
    if (!std::filesystem::exists(dir)) {
        throw std::runtime_error("Missing EOS HITS directory: " + dir);
    }
    for (const auto& ent : std::filesystem::directory_iterator(dir)) {
        if (!ent.is_regular_file()) continue;
        const std::string fname = ent.path().filename().string();
        if (fname.size() < 10 || fname.rfind("-HITS.root") != fname.size() - 10) continue;
        std::vector<std::string> toks;
        std::stringstream ss(fname);
        std::string tok;
        while (std::getline(ss, tok, '-')) toks.push_back(tok);
        for (size_t i = 0; i + 2 < toks.size(); ++i) {
            if (toks[i] == rStr) {
                const int sub = std::stoi(toks[i + 1]);
                out.subToPath[{targetRun, sub}] = ent.path().string();
                break;
            }
        }
    }
}

int runSelfTest(const std::string& calibDir) {
    auto require = [](bool cond, const std::string& msg) {
        if (!cond) {
            throw std::runtime_error("bs_hits_xy_extractor self-test FAILED: " + msg);
        }
    };

    // 1. ABI & TClass size verification
    require(sizeof(GenEvent_p6) == 344, "sizeof(GenEvent_p6) != 344");
    if (auto* tc = TClass::GetClass("GenEvent_p6")) {
        require(static_cast<size_t>(tc->Size()) == 344, "TClass GenEvent_p6 size != 344");
    }

    // 2. VetoNuGeoTransform::officialDefault() & rotated inverse check
    const auto geo = VetoNuGeoTransform::officialDefault();
    double xw = 0.0, yw = 0.0, zw = 0.0;
    geo.localToWorld(0, 0.0, 0.0, 0.0, xw, yw, zw);
    require(std::abs(xw - 10.0) < 1e-9 && std::abs(yw - (-21.0)) < 1e-9 && std::abs(zw - (-3122.5)) < 1e-9,
            "plate 0 center != (+10, -21, -3122.5)");
    geo.localToWorld(1, 0.0, 0.0, 0.0, xw, yw, zw);
    require(std::abs(xw - 10.0) < 1e-9 && std::abs(yw - (-21.0)) < 1e-9 && std::abs(zw - (-3101.5)) < 1e-9,
            "plate 1 center != (+10, -21, -3101.5)");

    const auto geoRot = VetoNuGeoTransform::custom(10.0, -21.0, -3112.0, 12.0, -5.0, 45.0, 321, -10.5, +10.5);
    double rxw = 0.0, ryw = 0.0, rzw = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
    geoRot.localToWorld(1, 42.0, -77.0, 3.0, rxw, ryw, rzw);
    geoRot.worldToStation(rxw, ryw, rzw, sx, sy, sz);
    require(std::abs(sx - 42.0) < 1e-9 && std::abs(sy - (-77.0)) < 1e-9 && std::abs(sz - 13.5) < 1e-9,
            "rotated GeoModel roundtrip mismatch");

    // 3. Extended Omega_VN planar extrapolation at interior (35, -60), corner (155, -180), and air clamp (-160, 0)
    VetoNuTofSurface synSurf0, synSurf1;
    synSurf0.valid = true;
    synSurf1.valid = true;
    auto plane0 = [](double x, double y) { return 0.05 + 0.00264 * x - 0.00168 * y; };
    auto plane1 = [](double x, double y) { return 0.03 - 0.00322 * x - 0.00165 * y; };
    for (int ix = 0; ix < kGridN; ++ix) {
        const double xc = kGridMinMm + (ix + 0.5) * kGridStepMm;
        for (int iy = 0; iy < kGridN; ++iy) {
            const double yc = kGridMinMm + (iy + 0.5) * kGridStepMm;
            synSurf0.tBar[static_cast<size_t>(ix * kGridN + iy)] = plane0(xc, yc);
            synSurf1.tBar[static_cast<size_t>(ix * kGridN + iy)] = plane1(xc, yc);
        }
    }
    require(std::abs(synSurf0.evalOmega(35.0, -60.0) - plane0(35.0, -60.0)) < 1e-12,
            "Omega_VN interior bilinear reproduction failed");
    const double tExtrap155 = synSurf0.evalOmega(155.0, -180.0);
    const double tExact155 = plane0(155.0, -180.0);
    const double tClamp155 = synSurf0.evalLegacyClamp150(155.0, -180.0);
    require(std::abs(tExtrap155 - tExact155) < 1e-12,
            "Omega_VN edge-3-cell planar extrapolation failed at (155, -180)");
    require(std::abs(tExtrap155 - tClamp155) > 0.10,
            "Omega_VN extrapolation at (155, -180) unexpectedly equal to legacy clamp150");
    require(std::abs(synSurf0.evalOmega(-160.0, 0.0) - plane0(-140.0, 0.0)) < 1e-12,
            "Omega_VN air-mask clamping at x=-160 -> -140 failed");

    // Optional real-JSON check if --timing-calib was provided
    if (!calibDir.empty()) {
        VetoNuTofMapBank bank;
        bank.loadFromTofMapsJson((std::filesystem::path(calibDir) / "tof_maps_run3.json").string());
        const auto& s24 = bank.canonical24Pre();
        const double vEx = s24[0].evalOmega(155.0, -180.0);
        const double vCl = s24[0].evalLegacyClamp150(155.0, -180.0);
        require(std::isfinite(vEx) && std::isfinite(vCl) && std::abs(vEx - vCl) > 0.02,
                "Real 2024_preCaloNu map check at (155, -180) failed");
    }

    // 4. Single-hit waveform convolution identity |dt2d_wf - T(x,y)| < 1e-4 ns across fractional grid phases
    for (double tHit : {0.0, 0.013, 3.727, 11.491}) {
        for (double shift : {-0.731, -0.184, +0.293, +0.618}) {
            const std::vector<WaveformPulseInput> p0{{tHit, 2.3}};
            const std::vector<WaveformPulseInput> p2{{tHit + shift, 2.3}};
            const double t1 = computeEarliest1PctTime(p0);
            const auto b = evaluateNoiselessWaveform(p0, t1);
            const auto sh = computeWaveformShift(p0, p2, b, t1);
            require(sh.valid, "single-hit waveform shift invalid");
            require(std::abs(sh.dtPeakNs - shift) < 1e-4,
                    "single-hit waveform peak identity error >= 1e-4 ns");
            require(std::abs(sh.dtCfd50Ns - shift) < 1e-4,
                    "single-hit waveform CFD50 identity error >= 1e-4 ns");
        }
    }

    // 5. Two-hit 15 ns-separated waveform lock-on to earliest hit (even when 2nd hit has larger weight!)
    {
        const double shift0 = +0.347;
        const double shift1 = -0.521;
        const std::vector<WaveformPulseInput> p0{{2.10, 1.0}, {17.10, 1.5}};
        const std::vector<WaveformPulseInput> p2{{2.10 + shift0, 1.0}, {17.10 + shift1, 1.5}};
        const double t1 = computeEarliest1PctTime(p0);
        const auto b = evaluateNoiselessWaveform(p0, t1);
        const auto sh = computeWaveformShift(p0, p2, b, t1);
        require(sh.valid, "2-hit 15ns waveform shift invalid");
        require(std::abs(sh.dtPeakNs - shift0) < 1e-4,
                "2-hit 15ns waveform peak failed to lock onto earliest hit");
        require(std::abs(sh.dtCfd50Ns - shift0) < 1e-4,
                "2-hit 15ns waveform CFD50 failed to lock onto earliest hit");
    }

    // 5b. Threshold-boundary guided lock-on check: early pulse at ~16% of later pulse must NOT hop in W_2D
    {
        const double shift0 = +0.412;
        const double shift1 = -0.388;
        const std::vector<WaveformPulseInput> p0{{1.50, 0.16}, {16.50, 1.00}};
        const std::vector<WaveformPulseInput> p2{{1.50 + shift0, 0.16}, {16.50 + shift1, 1.00}};
        const double t1 = computeEarliest1PctTime(p0);
        const auto b = evaluateNoiselessWaveform(p0, t1);
        const auto sh = computeWaveformShift(p0, p2, b, t1);
        require(sh.valid && std::abs(sh.dtPeakNs - shift0) < 1e-4 && std::abs(sh.dtCfd50Ns - shift0) < 1e-4,
                "threshold-boundary guided W_2D lock-on failed (pulse hop detected)");
    }

    // 6. Late-capture outlier safety (500 us late hit must NOT blow up memory or shift leading pulse)
    {
        const double shift0 = -0.264;
        const std::vector<WaveformPulseInput> p0{{4.0, 1.0}, {500000.0, 2.0}};
        const std::vector<WaveformPulseInput> p2{{4.0 + shift0, 1.0}, {500000.0 + 0.5, 2.0}};
        const double t1 = computeEarliest1PctTime(p0);
        const auto b = evaluateNoiselessWaveform(p0, t1);
        require(b.valid && b.nGridPoints <= 1500, "late-capture span clamp failed");
        const auto sh = computeWaveformShift(p0, p2, b, t1);
        require(sh.valid && std::abs(sh.dtPeakNs - shift0) < 1e-4 && std::abs(sh.dtCfd50Ns - shift0) < 1e-4,
                "late-capture outlier corrupted primary pulse shift");
    }

    // 7. End-to-end ScintHitCollection_p1a decoding (2b + 4b overflow + dTheta/dPhi offset 32768 + Birks + HepMC)
    {
        McEventColAcc mcSyn;
        mcSyn.genEventsMut().resize(1);
        mcSyn.genVerticesMut().resize(2);
        mcSyn.genParticlesMut().resize(3);
        static_cast<GenVertexAcc&>(mcSyn.genVerticesMut()[0]).initSynthetic(-1, 5.0f, -10.0f, -2900.0f, 0.0f, {101}, {102});
        static_cast<GenVertexAcc&>(mcSyn.genVerticesMut()[1]).initSynthetic(-2, 40.0f, -60.0f, -3122.5f, 300.0f, {102}, {103});
        static_cast<GenParticleAcc&>(mcSyn.genParticlesMut()[0]).initSynthetic(101, 14, 4, 0, 0, 500000.0f, 0, 0, -1);
        static_cast<GenParticleAcc&>(mcSyn.genParticlesMut()[1]).initSynthetic(102, 2112, 2, 0, 0, -250.0f, 939.565f, -1, -2);
        static_cast<GenParticleAcc&>(mcSyn.genParticlesMut()[2]).initSynthetic(103, 2212, 1, 0, 0, -120.0f, 938.272f, -2, 0);
        static_cast<GenEventAcc&>(mcSyn.genEventsMut()[0]).initSynthetic(7, -1, 0, 2, 0, 3);

        ScintHitCollection_p1a hitsSyn;
        constexpr unsigned short k2bMax = static_cast<unsigned short>(-1);
        // 2-step string on plate 0: step 0 uses 4b overflow, step 1 uses 2b + dTheta/dPhi
        hitsSyn.m_nHits.push_back(2UL);
        hitsSyn.m_hit1_meanTime.push_back(-5.0f);
        hitsSyn.m_hit1_x0.push_back(30.0f);   // world x = 40.0
        hitsSyn.m_hit1_y0.push_back(-39.0f);  // world y = -60.0
        hitsSyn.m_hit1_z0.push_back(0.0f);    // world z = -3122.5
        hitsSyn.m_hit1_theta.push_back(0.0f);
        hitsSyn.m_hit1_phi.push_back(0.0f);
        hitsSyn.m_hitEne_2b.push_back(k2bMax);
        hitsSyn.m_hitEne_4b.push_back(4.0f);  // 4.0 MeV over 2.0 mm -> dE/dx = 2.0 -> Birks = 4/(1+0.252)
        hitsSyn.m_hitLength_2b.push_back(k2bMax);
        hitsSyn.m_hitLength_4b.push_back(2.0f);
        hitsSyn.m_hitEne_2b.push_back(50000); // 0.5 MeV
        hitsSyn.m_hitLength_2b.push_back(50000); // 0.5 mm -> dE/dx = 1.0 -> Birks = 0.5/(1+0.126)
        hitsSyn.m_dTheta.push_back(32768);
        hitsSyn.m_dPhi.push_back(32768);
        hitsSyn.m_barcode.push_back(103UL);
        hitsSyn.m_nBC.push_back(2UL);
        hitsSyn.m_id.push_back(3UL); // plate 0
        hitsSyn.m_nId.push_back(2UL);

        const std::array<VetoNuTofSurface, 2> surfArr = {{synSurf0, synSurf1}};
        const auto dis = dissectBackscatterTruth(&hitsSyn, &mcSyn, surfArr, surfArr, true, geo);
        require(dis.hasPrimVtx && std::abs(dis.primZ - (-2900.0)) < 1e-5, "synthetic primary vtx mismatch");
        const auto& p0 = dis.plate[0];
        require(p0.nHits == 2, "expected 2 decoded hits on plate 0");
        const double expQE = 4.0 / (1.0 + 0.126 * 2.0) + 0.5 / (1.0 + 0.126 * 1.0);
        require(std::abs(p0.sumEMeV - 4.5) < 1e-5, "decoded sumE mismatch");
        require(std::abs(p0.sumQuenchedEMeV - expQE) < 1e-5, "Birks k_B=0.126 sumQE mismatch");
        require(p0.domCat == 4 && p0.domProv == kProvLinked, "linked neutron-recoil ancestry mismatch");
        const double qSum = p0.qFracEm + p0.qFracPiP + p0.qFracNRec + p0.qFracUnmLo;
        const double eSum = p0.eFracEm + p0.eFracPiP + p0.eFracNRec + p0.eFracUnmLo;
        require(std::abs(qSum - 1.0) < 1e-9 && std::abs(eSum - 1.0) < 1e-9, "species fractions != 1.0");
        require(std::abs(p0.dt2dWfPeak24Pre - plane0(40.0, -60.0)) < 1e-4,
                "dissectBackscatterTruth waveform shift mismatch");
    }

    std::cout << "[self-test] PASS: GenEvent_p6==344, VetoNuGeoTransform, Omega_VN edge-3-cell extrapolation "
              << "(155,-180) vs clamp, ScintHitCollection_p1a 2b/4b+Birks+HepMC, single-hit identity (<1e-4 ns), "
              << "2-hit 15ns earliest lock-on, and 500us late-capture clamping verified.\n";
    return 0;
}

void printUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--mode <extract|self-test>]"
              << " --keys-root <keys_<run>.root>"
              << " --timing-calib <dir>"
              << " --output <out.root>"
              << " [--hits-map <tsv_or_manifest_json>]"
              << " [--sub-min <n>] [--sub-max <n>]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    if (gSystem->Load("libScintSimEventTPCnv.so") < 0) {
        throw std::runtime_error("Failed to load libScintSimEventTPCnv.so");
    }
    if (gSystem->Load("libGeneratorObjectsTPCnv.so") < 0) {
        throw std::runtime_error("Failed to load libGeneratorObjectsTPCnv.so");
    }
    if (TClass::GetClass("ScintHitCollection_p1a") == nullptr) {
        if (gSystem->Load("libScintSimEventTPCnvDict.so") < 0) {
            throw std::runtime_error("Failed to load libScintSimEventTPCnvDict.so");
        }
    }
    if (TClass::GetClass("ScintHitCollection_p1a") == nullptr) {
        throw std::runtime_error("ROOT dictionary for ScintHitCollection_p1a not loaded");
    }
    if (TClass::GetClass("McEventCollection_p6") == nullptr) {
        throw std::runtime_error("ROOT dictionary for McEventCollection_p6 not loaded");
    }
    auto* tcGenEv = TClass::GetClass("GenEvent_p6");
    if (tcGenEv == nullptr) {
        throw std::runtime_error("ROOT dictionary for GenEvent_p6 not loaded");
    }
    if (static_cast<size_t>(tcGenEv->Size()) != sizeof(GenEvent_p6)) {
        throw std::runtime_error("GenEvent_p6 TClass size mismatch: binary ABI incompatible");
    }
    TH1::AddDirectory(false);
    ScannerIo::configureOptimalXrootdIo();

    std::string mode = "extract";
    std::string keysRootPath;
    std::string hitsMapPath;
    std::string calibDir;
    std::string outputPath;
    int subMin = -1;
    int subMax = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--mode") mode = needVal(arg);
        else if (arg == "--keys-root") keysRootPath = needVal(arg);
        else if (arg == "--hits-map") hitsMapPath = needVal(arg);
        else if (arg == "--timing-calib") calibDir = needVal(arg);
        else if (arg == "--output" || arg == "-o") outputPath = needVal(arg);
        else if (arg == "--sub-min") subMin = std::stoi(needVal(arg));
        else if (arg == "--sub-max") subMax = std::stoi(needVal(arg));
        else if (arg == "--help" || arg == "-h") { printUsage(argv[0]); return 0; }
        else { printUsage(argv[0]); return 1; }
    }

    if (mode == "self-test") {
        return runSelfTest(calibDir);
    }
    if (mode != "extract" || keysRootPath.empty() || calibDir.empty() || outputPath.empty()) {
        printUsage(argv[0]);
        return 1;
    }

    const auto wallStart = std::chrono::steady_clock::now();

    // Load TimingCalibrator & extended Omega_VN 2D TOF surfaces
    TimingCalibrator calib;
    calib.loadFromDirectory(calibDir);
    VetoNuTofMapBank tofBank;
    tofBank.loadFromTofMapsJson((std::filesystem::path(calibDir) / "tof_maps_run3.json").string());
    const auto& surf24Pre = tofBank.canonical24Pre();
    const VetoNuGeoTransform vnGeo = VetoNuGeoTransform::officialDefault();

    // Read selected Kin-SR keys from keys_<run>.root
    const std::string openKeysPath = ScannerIo::normalizeEosToXrootd(keysRootPath);
    std::unique_ptr<TFile> fKeys(TFile::Open(openKeysPath.c_str(), "READ"));
    if (!fKeys || fKeys->IsZombie()) {
        throw std::runtime_error("Cannot open --keys-root file: " + keysRootPath);
    }
    TTree* kTree = fKeys->Get<TTree>("keys");
    if (!kTree) {
        throw std::runtime_error("Missing 'keys' TTree in: " + keysRootPath);
    }

    KeyEventRow kRow{};
    auto bindKey = [&](const char* name, auto* addr) {
        if (!kTree->GetBranch(name)) {
            throw std::runtime_error(std::string("Missing required branch '") + name + "' in " + keysRootPath);
        }
        const Int_t rc = kTree->SetBranchAddress(name, addr);
        if (rc < 0) {
            throw std::runtime_error(std::string("SetBranchAddress failed for '") + name + "' (rc=" + std::to_string(rc) + ")");
        }
    };
    bindKey("run", &kRow.run);
    bindKey("eventID", &kRow.eventID);
    bindKey("subfile", &kRow.subfile);
    bindKey("hits_entry", &kRow.hitsEntry);
    bindKey("valid_pos_mask", &kRow.validPosMask);
    bindKey("vault_flags", &kRow.vaultFlags);
    bindKey("trk_x", kRow.trkX);
    bindKey("trk_y", kRow.trkY);
    bindKey("lead_pz0_gev", &kRow.leadPz0GeV);
    bindKey("lead_q", &kRow.leadQ);
    bindKey("lead_theta_mrad", &kRow.leadThetaMrad);
    bindKey("truth_x_mm", &kRow.truthXMm);
    bindKey("truth_y_mm", &kRow.truthYMm);
    bindKey("truth_z_mm", &kRow.truthZMm);
    bindKey("truth_E_gev", &kRow.truthEGeV);
    bindKey("truth_y_inel", &kRow.truthYInel);
    bindKey("in_lead_block", &kRow.inLeadBlock);
    bindKey("vn0_q_red", &kRow.vn0QRed);
    bindKey("vn1_q_red", &kRow.vn1QRed);
    bindKey("pmt_status", kRow.pmtStatus);
    bindKey("pmt_loc", kRow.pmtLoc);
    bindKey("pmt_q_raw", kRow.pmtQRaw);
    bindKey("pmt_width", kRow.pmtWidth);

    // Resolve HITS map: explicit --hits-map > sibling manifest_55runs.json > fallback timing manifest scan
    HitsMapData hitsMap;
    if (!hitsMapPath.empty()) {
        hitsMap = loadHitsMapFile(hitsMapPath, true);
    } else {
        const auto siblingManifest = std::filesystem::path(keysRootPath).parent_path() / "manifest_55runs.json";
        if (std::filesystem::exists(siblingManifest)) {
            hitsMap = loadHitsMapFile(siblingManifest.string(), false);
        }
    }

    const Long64_t nKeyEntries = kTree->GetEntries();
    std::vector<KeyEventRow> events;
    events.reserve(static_cast<size_t>(std::max<Long64_t>(0, nKeyEntries)));
    std::unordered_set<int> runsSeen;

    for (Long64_t i = 0; i < nKeyEntries; ++i) {
        if (kTree->GetEntry(i) <= 0) continue;
        if (subMin >= 0 && kRow.subfile < subMin) continue;
        if (subMax >= 0 && kRow.subfile > subMax) continue;
        if (hitsMap.restrictToMapKeys && hitsMap.subToPath.find({kRow.run, kRow.subfile}) == hitsMap.subToPath.end()) {
            continue;
        }
        events.push_back(kRow);
        runsSeen.insert(kRow.run);
    }
    fKeys->Close();

    // If neither --hits-map nor sibling manifest_55runs.json populated paths, scan EOS via run3_timing_manifest.json
    if (hitsMap.subToPath.empty() && !runsSeen.empty()) {
        const auto tManifest = std::filesystem::path(calibDir) / "run3_timing_manifest.json";
        for (int r : runsSeen) {
            populateHitsMapFromTimingManifest(tManifest.string(), r, hitsMap);
        }
    }

    // Ensure strict (run, subfile, hitsEntry) ordering so every HITS.root file is opened strictly ONCE
    std::sort(events.begin(), events.end(), [](const KeyEventRow& a, const KeyEventRow& b) {
        if (a.run != b.run) return a.run < b.run;
        if (a.subfile != b.subfile) return a.subfile < b.subfile;
        if (a.hitsEntry != b.hitsEntry) return a.hitsEntry < b.hitsEntry;
        return a.eventID < b.eventID;
    });

    const auto outParent = std::filesystem::path(outputPath).parent_path();
    if (!outParent.empty()) std::filesystem::create_directories(outParent);
    std::unique_ptr<TFile> outFile = ScannerIo::openOutputRootZstd3(outputPath);
    outFile->cd();

    // Output TTree `bs_hits_xy`
    TTree* evTree = new TTree("bs_hits_xy", "Stage 223 GENIE Kin-SR VetoNu backscatter (x,y) & 2D TOF truth");
    Int_t oRun = 0, oTargetPeriodId = -1;
    Long64_t oEventID = 0;
    Bool_t oHitsVtxMatch = false, oInLeadBlock = false, oDownOk = false;
    Float_t oHitsVtxDvMm = kNaNF;
    Float_t oTrkXVn = kNaNF, oTrkYVn = kNaNF;
    Float_t oLeadPz0 = kNaNF, oLeadQ = kNaNF, oLeadTheta = kNaNF;
    Float_t oTruthX = kNaNF, oTruthY = kNaNF, oTruthZ = kNaNF, oTruthE = kNaNF, oTruthYInel = kNaNF;
    Float_t oVnQRaw[2]{}, oVnQRed[2]{}, oVnWidth[2]{};
    Int_t oVnStatus[2]{};
    Bool_t oVnValid[2]{};
    Float_t oVnDtMc[2]{}, oVnDtMcUnsm[2]{}, oVnSigMc[2]{}, oVnSigDtMc[2]{};
    Float_t oT0Down = kNaNF, oSigT0Down = kNaNF, oChi2Down = kNaNF;

    Int_t oG4NHits[2]{};
    Float_t oG4SumE[2]{}, oG4SumQE[2]{}, oG4TSpread[2]{};
    Float_t oG4XEw[2]{}, oG4YEw[2]{}, oG4ZEw[2]{}, oG4TEw[2]{};
    Float_t oG4XQw[2]{}, oG4YQw[2]{}, oG4ZQw[2]{};
    Float_t oG4RmsXQw[2]{}, oG4RmsYQw[2]{}, oG4CovXYQw[2]{}, oG4FOut150Qw[2]{};
    Float_t oG4XLeadPmt[2]{}, oG4YLeadPmt[2]{}, oG4TLeadPmt[2]{}, oG4FLeadQe[2]{};
    Float_t oG4XFirst[2]{}, oG4YFirst[2]{}, oG4TFirst[2]{};
    Float_t oG4Dt2dWfPeak24Pre[2]{}, oG4Dt2dWfPeakPer[2]{};
    Float_t oG4Dt2dWfCfd5024Pre[2]{}, oG4Dt2dWfCfd50Per[2]{};
    Int_t oG4DomCat[2]{}, oG4DomCatQe[2]{}, oG4DomPdg[2]{}, oG4DomProv[2]{};
    Float_t oG4QFracEm[2]{}, oG4QFracPiP[2]{}, oG4QFracNRec[2]{}, oG4QFracUnmLo[2]{};
    Float_t oG4EFracEm[2]{}, oG4EFracPiP[2]{}, oG4EFracNRec[2]{}, oG4EFracUnmLo[2]{};

    evTree->Branch("run", &oRun, "run/I");
    evTree->Branch("eventID", &oEventID, "eventID/L");
    evTree->Branch("hits_vtx_match", &oHitsVtxMatch, "hits_vtx_match/O");
    evTree->Branch("hits_vtx_dv_mm", &oHitsVtxDvMm, "hits_vtx_dv_mm/F");
    evTree->Branch("target_period_id", &oTargetPeriodId, "target_period_id/I");
    evTree->Branch("in_lead_block", &oInLeadBlock, "in_lead_block/O");

    evTree->Branch("trk_x_vn", &oTrkXVn, "trk_x_vn/F");
    evTree->Branch("trk_y_vn", &oTrkYVn, "trk_y_vn/F");
    evTree->Branch("lead_pz0_gev", &oLeadPz0, "lead_pz0_gev/F");
    evTree->Branch("lead_q", &oLeadQ, "lead_q/F");
    evTree->Branch("lead_theta_mrad", &oLeadTheta, "lead_theta_mrad/F");
    evTree->Branch("truth_x_mm", &oTruthX, "truth_x_mm/F");
    evTree->Branch("truth_y_mm", &oTruthY, "truth_y_mm/F");
    evTree->Branch("truth_z_mm", &oTruthZ, "truth_z_mm/F");
    evTree->Branch("truth_E_gev", &oTruthE, "truth_E_gev/F");
    evTree->Branch("truth_y_inel", &oTruthYInel, "truth_y_inel/F");

    evTree->Branch("vn_q_raw", oVnQRaw, "vn_q_raw[2]/F");
    evTree->Branch("vn_q_red", oVnQRed, "vn_q_red[2]/F");
    evTree->Branch("vn_width", oVnWidth, "vn_width[2]/F");
    evTree->Branch("vn_status", oVnStatus, "vn_status[2]/I");
    evTree->Branch("vn_valid", oVnValid, "vn_valid[2]/O");
    evTree->Branch("vn_dt_mc", oVnDtMc, "vn_dt_mc[2]/F");
    evTree->Branch("vn_dt_mc_unsm", oVnDtMcUnsm, "vn_dt_mc_unsm[2]/F");
    evTree->Branch("vn_sig_mc", oVnSigMc, "vn_sig_mc[2]/F");
    evTree->Branch("vn_sig_dt_mc", oVnSigDtMc, "vn_sig_dt_mc[2]/F");
    evTree->Branch("t0_down", &oT0Down, "t0_down/F");
    evTree->Branch("sigma_t0_down", &oSigT0Down, "sigma_t0_down/F");
    evTree->Branch("chi2_down", &oChi2Down, "chi2_down/F");
    evTree->Branch("down_ok", &oDownOk, "down_ok/O");

    evTree->Branch("g4_nhits", oG4NHits, "g4_nhits[2]/I");
    evTree->Branch("g4_sum_e_mev", oG4SumE, "g4_sum_e_mev[2]/F");
    evTree->Branch("g4_sum_qe_mev", oG4SumQE, "g4_sum_qe_mev[2]/F");
    evTree->Branch("g4_t_spread", oG4TSpread, "g4_t_spread[2]/F");

    evTree->Branch("g4_x_ew", oG4XEw, "g4_x_ew[2]/F");
    evTree->Branch("g4_y_ew", oG4YEw, "g4_y_ew[2]/F");
    evTree->Branch("g4_z_ew", oG4ZEw, "g4_z_ew[2]/F");
    evTree->Branch("g4_t_ew", oG4TEw, "g4_t_ew[2]/F");

    evTree->Branch("g4_x_qw", oG4XQw, "g4_x_qw[2]/F");
    evTree->Branch("g4_y_qw", oG4YQw, "g4_y_qw[2]/F");
    evTree->Branch("g4_z_qw", oG4ZQw, "g4_z_qw[2]/F");
    evTree->Branch("g4_rms_x_qw", oG4RmsXQw, "g4_rms_x_qw[2]/F");
    evTree->Branch("g4_rms_y_qw", oG4RmsYQw, "g4_rms_y_qw[2]/F");
    evTree->Branch("g4_cov_xy_qw", oG4CovXYQw, "g4_cov_xy_qw[2]/F");
    evTree->Branch("g4_f_out150_qw", oG4FOut150Qw, "g4_f_out150_qw[2]/F");

    evTree->Branch("g4_x_lead_pmt", oG4XLeadPmt, "g4_x_lead_pmt[2]/F");
    evTree->Branch("g4_y_lead_pmt", oG4YLeadPmt, "g4_y_lead_pmt[2]/F");
    evTree->Branch("g4_t_lead_pmt", oG4TLeadPmt, "g4_t_lead_pmt[2]/F");
    evTree->Branch("g4_f_lead_qe", oG4FLeadQe, "g4_f_lead_qe[2]/F");

    evTree->Branch("g4_x_first", oG4XFirst, "g4_x_first[2]/F");
    evTree->Branch("g4_y_first", oG4YFirst, "g4_y_first[2]/F");
    evTree->Branch("g4_t_first", oG4TFirst, "g4_t_first[2]/F");

    evTree->Branch("g4_dt2d_wf_peak_24pre", oG4Dt2dWfPeak24Pre, "g4_dt2d_wf_peak_24pre[2]/F");
    evTree->Branch("g4_dt2d_wf_peak_per", oG4Dt2dWfPeakPer, "g4_dt2d_wf_peak_per[2]/F");
    evTree->Branch("g4_dt2d_wf_cfd50_24pre", oG4Dt2dWfCfd5024Pre, "g4_dt2d_wf_cfd50_24pre[2]/F");
    evTree->Branch("g4_dt2d_wf_cfd50_per", oG4Dt2dWfCfd50Per, "g4_dt2d_wf_cfd50_per[2]/F");

    evTree->Branch("g4_dom_cat", oG4DomCat, "g4_dom_cat[2]/I");
    evTree->Branch("g4_dom_cat_qe", oG4DomCatQe, "g4_dom_cat_qe[2]/I");
    evTree->Branch("g4_dom_pdg", oG4DomPdg, "g4_dom_pdg[2]/I");
    evTree->Branch("g4_dom_prov", oG4DomProv, "g4_dom_prov[2]/I");
    evTree->Branch("g4_qfrac_em", oG4QFracEm, "g4_qfrac_em[2]/F");
    evTree->Branch("g4_qfrac_pi_p", oG4QFracPiP, "g4_qfrac_pi_p[2]/F");
    evTree->Branch("g4_qfrac_n_rec", oG4QFracNRec, "g4_qfrac_n_rec[2]/F");
    evTree->Branch("g4_qfrac_unm_lo", oG4QFracUnmLo, "g4_qfrac_unm_lo[2]/F");
    evTree->Branch("g4_efrac_em", oG4EFracEm, "g4_efrac_em[2]/F");
    evTree->Branch("g4_efrac_pi_p", oG4EFracPiP, "g4_efrac_pi_p[2]/F");
    evTree->Branch("g4_efrac_n_rec", oG4EFracNRec, "g4_efrac_n_rec[2]/F");
    evTree->Branch("g4_efrac_unm_lo", oG4EFracUnmLo, "g4_efrac_unm_lo[2]/F");

    // Output TTree `run_summary`
    struct RunSummaryCounters {
        ULong64_t nKinSr{0};
        ULong64_t nHitsMatched{0};
        ULong64_t nSavedRows{0};
        ULong64_t nHitsFilesOpened{0};
        ULong64_t nHitsFilesMissing{0};
        ULong64_t nHitsFilesOpenFailed{0};
    };
    std::map<int, RunSummaryCounters> runSummary;

    // Stream sorted events opening each EOS HITS.root file strictly ONCE
    RunSubKey curKey{-1, -1};
    std::unique_ptr<TFile> fHit;
    TTree* colTree = nullptr;
    Long64_t colTreeEntries = 0;
    ScintHitCollection_p1a* vnHits = nullptr;
    McEventCollection_p6* mcEvt = nullptr;

    auto closeCurrentHits = [&]() {
        if (colTree) {
            colTree->ResetBranchAddresses();
        }
        colTree = nullptr;
        colTreeEntries = 0;
        fHit.reset();
    };

    for (const auto& ev : events) {
        auto& rSum = runSummary[ev.run];
        ++rSum.nKinSr;

        const RunSubKey key{ev.run, ev.subfile};
        if (key != curKey) {
            closeCurrentHits();
            curKey = key;
            auto itH = hitsMap.subToPath.find(key);
            if (itH == hitsMap.subToPath.end() || itH->second.empty()) {
                // Genuinely absent HITS subfile recorded in manifest (e.g. run 200092 missing subfiles)
                ++rSum.nHitsFilesMissing;
            } else {
                const std::string xrdPath = ScannerIo::normalizeEosToXrootd(itH->second);
                bool openedOk = false;
                const std::array<int, 3> retryDelaysSec = {{0, 1, 3}};
                for (size_t attempt = 0; attempt < retryDelaysSec.size(); ++attempt) {
                    if (retryDelaysSec[attempt] > 0) {
                        std::this_thread::sleep_for(std::chrono::seconds(retryDelaysSec[attempt]));
                    }
                    fHit.reset(TFile::Open(xrdPath.c_str(), "READ"));
                    if (!fHit || fHit->IsZombie()) {
                        fHit.reset();
                        continue;
                    }
                    colTree = fHit->Get<TTree>("CollectionTree");
                    if (!colTree) {
                        fHit.reset();
                        continue;
                    }
                    colTree->SetBranchStatus("*", 0);
                    colTree->SetBranchStatus("*VetoNuHits*", 1);
                    colTree->SetBranchStatus("*TruthEvent*", 1);
                    const Int_t rc1 = colTree->SetBranchAddress("ScintHitCollection_p1a_VetoNuHits", &vnHits);
                    const Int_t rc2 = colTree->SetBranchAddress("McEventCollection_p6_TruthEvent", &mcEvt);
                    if (rc1 < 0 || rc2 < 0) {
                        throw std::runtime_error("Failed SetBranchAddress on CollectionTree in " + xrdPath);
                    }
                    colTreeEntries = colTree->GetEntries();
                    ++rSum.nHitsFilesOpened;
                    openedOk = true;
                    break;
                }
                if (!openedOk) {
                    std::cerr << "[bs_hits_xy_extractor] ERROR: failed to open HITS file after retries: "
                              << xrdPath << "\n";
                    ++rSum.nHitsFilesOpenFailed;
                }
            }
        }

        // Calibrate MC timing (smeared + unsmeared) with Trimmed3Sigma downstream reference
        double leadYTrig = kNaN;
        const RawInputArray inputs = buildMcRawInputsFromKey(ev, calib, leadYTrig);
        const auto evtSm = calib.calibrateMCEvent(ev.run, static_cast<int64_t>(ev.eventID), inputs, true, true);
        const std::string targetPeriod = !evtSm.resolvedTargetPeriod.empty()
            ? evtSm.resolvedTargetPeriod
            : TimingCalibrator::targetDataPeriodForMC(ev.run, static_cast<int64_t>(ev.eventID));
        const auto covModel = calib.periodCovarianceModel(targetPeriod);
        const auto downTr = TimingCalibrator::fitDownstreamReferenceMode(
            evtSm, DownstreamMode::Trimmed3Sigma, leadYTrig, &inputs,
            TimingCalibrator::defaultDownstreamMask(), 0u, covModel);

        const auto evtUnsm = calib.calibrateMCEvent(ev.run, static_cast<int64_t>(ev.eventID), inputs, false, true);
        const auto downTrUnsm = TimingCalibrator::fitDownstreamReferenceMode(
            evtUnsm, DownstreamMode::Trimmed3Sigma, leadYTrig, &inputs,
            TimingCalibrator::defaultDownstreamMask(), 0u, covModel);

        const auto& surfPer = tofBank.getPeriodOrCanonical(targetPeriod);
        const bool samePerAs24Pre = (targetPeriod == "2024_preCaloNu") || (&surfPer == &surf24Pre);

        // Read single HITS entry directly and verify primary vertex < 0.5 mm
        EventBackscatterTruth dis;
        bool vtxMatch = false;
        double vtxDvMm = kNaN;
        if (colTree && ev.hitsEntry >= 0 && ev.hitsEntry < colTreeEntries) {
            if (colTree->GetEntry(ev.hitsEntry) > 0) {
                dis = dissectBackscatterTruth(vnHits, mcEvt, surf24Pre, surfPer, samePerAs24Pre, vnGeo);
                if (dis.hasPrimVtx) {
                    vtxDvMm = std::hypot(dis.primX - static_cast<double>(ev.truthXMm),
                                         std::hypot(dis.primY - static_cast<double>(ev.truthYMm),
                                                    dis.primZ - static_cast<double>(ev.truthZMm)));
                    vtxMatch = std::isfinite(vtxDvMm) && (vtxDvMm < 0.5);
                }
            }
        }
        if (vtxMatch) {
            ++rSum.nHitsMatched;
        }

        // Save row if either plate has G4 hits OR raw/reduced charge >= 20 pC
        const float qRaw0 = ev.pmtQRaw[0];
        const float qRaw1 = ev.pmtQRaw[1];
        const bool keepRow =
            (dis.plate[0].nHits > 0) || (dis.plate[1].nHits > 0) ||
            (std::isfinite(qRaw0) && qRaw0 >= 20.0f) || (std::isfinite(qRaw1) && qRaw1 >= 20.0f) ||
            (std::isfinite(ev.vn0QRed) && ev.vn0QRed >= 20.0f) || (std::isfinite(ev.vn1QRed) && ev.vn1QRed >= 20.0f);
        if (!keepRow) continue;

        oRun = ev.run;
        oEventID = ev.eventID;
        oHitsVtxMatch = vtxMatch;
        oHitsVtxDvMm = static_cast<float>(vtxDvMm);
        oTargetPeriodId = periodNameToId(targetPeriod);
        oInLeadBlock = (ev.inLeadBlock != 0);

        oTrkXVn = ev.trkX[0];
        oTrkYVn = ev.trkY[0];
        oLeadPz0 = ev.leadPz0GeV;
        oLeadQ = ev.leadQ;
        oLeadTheta = ev.leadThetaMrad;
        oTruthX = ev.truthXMm;
        oTruthY = ev.truthYMm;
        oTruthZ = ev.truthZMm;
        oTruthE = ev.truthEGeV;
        oTruthYInel = ev.truthYInel;

        oDownOk = downTr.valid;
        oT0Down = downTr.valid ? static_cast<float>(downTr.t0Ns) : kNaNF;
        oSigT0Down = downTr.valid ? static_cast<float>(downTr.sigmaT0Ns) : kNaNF;
        oChi2Down = downTr.valid ? static_cast<float>(downTr.chi2) : kNaNF;

        for (int pl = 0; pl < 2; ++pl) {
            oVnQRaw[pl] = ev.pmtQRaw[pl];
            oVnQRed[pl] = (pl == 0) ? ev.vn0QRed : ev.vn1QRed;
            oVnWidth[pl] = ev.pmtWidth[pl];
            oVnStatus[pl] = ev.pmtStatus[pl];
            oVnValid[pl] = evtSm.channels[pl].valid;

            oVnDtMc[pl] = (downTr.valid && evtSm.channels[pl].valid)
                ? static_cast<float>(evtSm.channels[pl].tCalNs - downTr.t0Ns) : kNaNF;
            oVnDtMcUnsm[pl] = (downTrUnsm.valid && evtUnsm.channels[pl].valid)
                ? static_cast<float>(evtUnsm.channels[pl].tCalNs - downTrUnsm.t0Ns) : kNaNF;
            oVnSigMc[pl] = evtSm.channels[pl].valid
                ? static_cast<float>(evtSm.channels[pl].sigmaCalNs) : kNaNF;
            oVnSigDtMc[pl] = (downTr.valid && evtSm.channels[pl].valid)
                ? static_cast<float>(TimingCalibrator::computeDeltaTSigma(evtSm, downTr, pl, covModel)) : kNaNF;

            const auto& g = dis.plate[pl];
            oG4NHits[pl] = g.nHits;
            oG4SumE[pl] = static_cast<float>(g.sumEMeV);
            oG4SumQE[pl] = static_cast<float>(g.sumQuenchedEMeV);
            oG4TSpread[pl] = static_cast<float>(g.tSpreadNs);

            oG4XEw[pl] = static_cast<float>(g.xEw);
            oG4YEw[pl] = static_cast<float>(g.yEw);
            oG4ZEw[pl] = static_cast<float>(g.zEw);
            oG4TEw[pl] = static_cast<float>(g.tEw);

            oG4XQw[pl] = static_cast<float>(g.xQw);
            oG4YQw[pl] = static_cast<float>(g.yQw);
            oG4ZQw[pl] = static_cast<float>(g.zQw);
            oG4RmsXQw[pl] = static_cast<float>(g.rmsXQw);
            oG4RmsYQw[pl] = static_cast<float>(g.rmsYQw);
            oG4CovXYQw[pl] = static_cast<float>(g.covXYQw);
            oG4FOut150Qw[pl] = static_cast<float>(g.fOut150Qw);

            oG4XLeadPmt[pl] = static_cast<float>(g.xLeadPmt);
            oG4YLeadPmt[pl] = static_cast<float>(g.yLeadPmt);
            oG4TLeadPmt[pl] = static_cast<float>(g.tLeadPmt);
            oG4FLeadQe[pl] = static_cast<float>(g.fLeadQe);

            oG4XFirst[pl] = static_cast<float>(g.xFirst);
            oG4YFirst[pl] = static_cast<float>(g.yFirst);
            oG4TFirst[pl] = static_cast<float>(g.tFirst);

            oG4Dt2dWfPeak24Pre[pl] = static_cast<float>(g.dt2dWfPeak24Pre);
            oG4Dt2dWfPeakPer[pl] = static_cast<float>(g.dt2dWfPeakPer);
            oG4Dt2dWfCfd5024Pre[pl] = static_cast<float>(g.dt2dWfCfd5024Pre);
            oG4Dt2dWfCfd50Per[pl] = static_cast<float>(g.dt2dWfCfd50Per);

            oG4DomCat[pl] = g.domCat;
            oG4DomCatQe[pl] = g.domCatQe;
            oG4DomPdg[pl] = g.domPdg;
            oG4DomProv[pl] = g.domProv;
            oG4QFracEm[pl] = static_cast<float>(g.qFracEm);
            oG4QFracPiP[pl] = static_cast<float>(g.qFracPiP);
            oG4QFracNRec[pl] = static_cast<float>(g.qFracNRec);
            oG4QFracUnmLo[pl] = static_cast<float>(g.qFracUnmLo);
            oG4EFracEm[pl] = static_cast<float>(g.eFracEm);
            oG4EFracPiP[pl] = static_cast<float>(g.eFracPiP);
            oG4EFracNRec[pl] = static_cast<float>(g.eFracNRec);
            oG4EFracUnmLo[pl] = static_cast<float>(g.eFracUnmLo);
        }

        evTree->Fill();
        ++rSum.nSavedRows;
    }

    closeCurrentHits();
    delete vnHits;
    delete mcEvt;
    vnHits = nullptr;
    mcEvt = nullptr;

    outFile->cd();
    TTree* sumTree = new TTree("run_summary", "Stage 223 per-run Kin-SR and HITS match summary");
    Int_t sRun = 0;
    ULong64_t sKinSr = 0, sHitsMatched = 0, sSavedRows = 0, sOpened = 0, sMissing = 0, sOpenFailed = 0;
    sumTree->Branch("run", &sRun, "run/I");
    sumTree->Branch("n_kin_sr", &sKinSr, "n_kin_sr/l");
    sumTree->Branch("n_hits_matched", &sHitsMatched, "n_hits_matched/l");
    sumTree->Branch("n_saved_rows", &sSavedRows, "n_saved_rows/l");
    sumTree->Branch("n_hits_files_opened", &sOpened, "n_hits_files_opened/l");
    sumTree->Branch("n_hits_files_missing", &sMissing, "n_hits_files_missing/l");
    sumTree->Branch("n_hits_files_open_failed", &sOpenFailed, "n_hits_files_open_failed/l");

    ULong64_t totKinSr = 0, totMatched = 0, totSaved = 0, totOpened = 0, totMissing = 0, totOpenFailed = 0;
    for (const auto& [r, cnt] : runSummary) {
        sRun = r;
        sKinSr = cnt.nKinSr;
        sHitsMatched = cnt.nHitsMatched;
        sSavedRows = cnt.nSavedRows;
        sOpened = cnt.nHitsFilesOpened;
        sMissing = cnt.nHitsFilesMissing;
        sOpenFailed = cnt.nHitsFilesOpenFailed;
        sumTree->Fill();
        totKinSr += cnt.nKinSr;
        totMatched += cnt.nHitsMatched;
        totSaved += cnt.nSavedRows;
        totOpened += cnt.nHitsFilesOpened;
        totMissing += cnt.nHitsFilesMissing;
        totOpenFailed += cnt.nHitsFilesOpenFailed;
    }

    outFile->cd();
    sumTree->Write("", TObject::kOverwrite);
    evTree->Write("", TObject::kOverwrite);
    outFile->Close();

    const double wallS = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    const double matchPct = (totKinSr > 0) ? (100.0 * static_cast<double>(totMatched) / static_cast<double>(totKinSr)) : 0.0;
    std::cout << "[bs_hits_xy_extractor] runs=" << runSummary.size()
              << " kin_sr=" << totKinSr
              << " hits_matched=" << totMatched
              << " (" << std::fixed << std::setprecision(4) << matchPct << "%)"
              << " saved_rows=" << totSaved
              << " hits_files_opened=" << totOpened
              << " hits_files_missing=" << totMissing
              << " hits_files_open_failed=" << totOpenFailed
              << " wall_s=" << std::setprecision(2) << wallS
              << " out=" << outputPath << "\n";
    if (totOpenFailed > 0) {
        std::cerr << "[bs_hits_xy_extractor] FAIL: " << totOpenFailed
                  << " non-missing EOS HITS file(s) failed to open after retries (exiting non-zero for Condor retry).\n";
        return 2;
    }
    return 0;
}
