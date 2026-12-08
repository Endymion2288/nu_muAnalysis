#ifndef UNIFIED_CONSUMERS_H
#define UNIFIED_CONSUMERS_H

#include "AuxReducedChargeLoader.h"
#include "PhysicsVaultSchema.h"
#include "ScannerIoUtils.h"
#include "TimingBlindingGuard.h"
#include "TimingCalibration.h"
#include "TwoStagePhysReader.h"

#include <TH1D.h>
#include <TH2D.h>
#include <TH3D.h>
#include <TProfile.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace UnifiedTiming {

inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
inline constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();

inline constexpr double kDistLosMm = 480000.0;
inline constexpr double kLosYShiftMm = 12.3;
inline constexpr double kConeRadiusMm = 75.0;
inline constexpr uint64_t kWaveInvalidMask = (8ULL | 128ULL | 256ULL);
inline constexpr uint64_t kCaloFitInvalidMask = (kWaveInvalidMask | 16ULL | 32ULL | 4ULL);

using RawInputArray = std::array<TimingCalib::RawChannelInput, TimingCalib::kNumChannels>;

inline constexpr std::array<int, TimingCalib::kNumChannels> kChannelPlaneIdx = {{
    0, 0, // VetoNu0, VetoNu1
    1, 1, // Veto10, Veto11
    2, 2, // Veto20, Veto21
    3, 3, // Timing01, Timing23
    4, 5, // Preshower0, Preshower1
    4, 5, // Preshower2, Preshower3
    6, 7  // Muon0, Muon1
}};

inline constexpr uint32_t kMaskDownWithPS23 = TimingCalib::TimingCalibrator::defaultDownstreamMask();
inline constexpr uint32_t kMaskDownNoPS23 = TimingCalib::TimingCalibrator::legacyNoPreshower23DownstreamMask();
inline constexpr uint32_t kMaskDownA =
    (1u << static_cast<int>(TimingCalib::TimingChannel::Veto10)) |
    (1u << static_cast<int>(TimingCalib::TimingChannel::Veto11)) |
    (1u << static_cast<int>(TimingCalib::TimingChannel::Veto20)) |
    (1u << static_cast<int>(TimingCalib::TimingChannel::Veto21));
inline constexpr uint32_t kMaskDownBNoPS23 =
    (1u << static_cast<int>(TimingCalib::TimingChannel::Timing01)) |
    (1u << static_cast<int>(TimingCalib::TimingChannel::Timing23)) |
    (1u << static_cast<int>(TimingCalib::TimingChannel::Preshower0)) |
    (1u << static_cast<int>(TimingCalib::TimingChannel::Preshower1));
inline constexpr uint32_t kMaskDownBWithPS23 =
    kMaskDownBNoPS23 |
    (1u << static_cast<int>(TimingCalib::TimingChannel::Preshower2)) |
    (1u << static_cast<int>(TimingCalib::TimingChannel::Preshower3));

// ── Deterministic PRNG & Exact Physics Geometry Helpers ──────────────────────

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double deterministicUniform01(int32_t run, int64_t eventID, uint64_t salt) noexcept {
    const uint64_t h = splitmix64(
        static_cast<uint64_t>(run) * 0x9e3779b97f4a7c15ULL ^
        static_cast<uint64_t>(eventID) ^ salt);
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
    return static_cast<double>(h >> 11) * kInv2Pow53;
}

inline double deterministicStdNormal(int32_t run, int64_t eventID, uint64_t salt) noexcept {
    const double u1 = std::max(1e-12, 1.0 - deterministicUniform01(run, eventID, salt));
    const double u2 = deterministicUniform01(run, eventID, salt ^ 0x517cc1b727220a95ULL);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

inline int waveformStatusBucket(int st) noexcept {
    if (st == 0) return 0;
    if (st == 512) return 1;
    if (st >= 0) {
        const uint32_t u = static_cast<uint32_t>(st);
        if ((u & static_cast<uint32_t>(TimingCalib::WaveformStatusBit::WaveOverflow)) != 0u) return 2;
        if ((u & static_cast<uint32_t>(TimingCalib::WaveformStatusBit::GFitFailed)) != 0u) return 3;
        if ((u & static_cast<uint32_t>(TimingCalib::WaveformStatusBit::Secondary)) != 0u) return 4;
    }
    return 5;
}

inline std::string canonicalPeriodForDataRun(int run) {
    if (run >= 10000 && run < 14000) return "2023";
    return TimingCalib::TimingCalibrator::periodForDataRun(run);
}

inline bool inFaserNuBoxExact(double x, double y, double z) noexcept {
    return (x > -115.0 && x < 135.0) &&
           (y > -171.0 && y < 129.0) &&
           (z > -3000.0 && z < -1950.0);
}

inline bool inLeadBlockExact(double x, double y, double z) noexcept {
    return (x > -300.0 && x < 300.0) &&
           (y > -300.0 && y < 300.0) &&
           (z > -1769.65 && z < -1619.65);
}

inline bool inCaloNuPMTExact(double z) noexcept {
    return (z >= -2928.0 && z <= -2812.0);
}

inline bool isGenieCaloNuRun(int run) noexcept {
    return (run >= 200137 && run <= 200147) || (run >= 200172 && run <= 200183);
}

inline double defaultMcCrossingAngleUrad(int run) noexcept {
    if ((run >= 200080 && run <= 200090) || (run >= 200104 && run <= 200115)) {
        return -160.0;
    }
    return 150.0;
}

inline int rapidityBin5(double y) noexcept {
    if (!std::isfinite(y) || y < 8.5) return -1;
    if (y < 9.0) return 0;
    if (y < 9.25) return 1;
    if (y < 9.5) return 2;
    if (y < 10.0) return 3;
    return 4;
}

inline int invEnergyBin6(double qOverE) noexcept {
    if (!std::isfinite(qOverE)) return -1;
    constexpr double b0 = -1.0 / 100.0;
    constexpr double b1 = -1.0 / 300.0;
    constexpr double b2 = -1.0 / 600.0;
    constexpr double b3 = -1.0 / 1000.0;
    constexpr double b4 = +1.0 / 1000.0;
    constexpr double b5 = +1.0 / 300.0;
    constexpr double b6 = +1.0 / 100.0;
    if (qOverE < b0 || qOverE > b6) return -1;
    if (qOverE < b1) return 0;
    if (qOverE < b2) return 1;
    if (qOverE < b3) return 2;
    if (qOverE < b4) return 3;
    if (qOverE < b5) return 4;
    return 5;
}

inline int computeBin30(double y, double qOverE) noexcept {
    const int iy = rapidityBin5(y);
    const int ie = invEnergyBin6(qOverE);
    if (iy < 0 || ie < 0) return -1;
    return iy * 6 + ie;
}

inline double computeRapidityLOS(double xMm, double yMm, double caUrad, double losOffsetSignMm) noexcept {
    if (!std::isfinite(xMm) || !std::isfinite(yMm)) return kNaN;
    const double yLos = kDistLosMm * std::tan(caUrad * 1e-6) + losOffsetSignMm;
    const double rRel = std::hypot(xMm, yMm - yLos);
    if (rRel <= 0.0) return 20.0;
    const double theta = std::atan2(rRel, kDistLosMm);
    return -std::log(std::tan(0.5 * theta));
}

inline double sanitizeSentinel(double v, double sent = 999999.0) noexcept {
    if (!std::isfinite(v) || v == sent) return kNaN;
    return v;
}

inline bool channelFiducialOk(int chIdx, double xMm, double yMm, bool validPos) noexcept {
    if (!validPos || !std::isfinite(xMm) || !std::isfinite(yMm)) return false;
    if (std::abs(xMm) >= 120.0 || std::abs(yMm) >= 120.0) return false;
    if (chIdx == static_cast<int>(TimingCalib::TimingChannel::Timing01)) return yMm < -5.0;
    if (chIdx == static_cast<int>(TimingCalib::TimingChannel::Timing23)) return yMm > 5.0;
    return true;
}

inline double computeConservativeRawDelayMax(const RawInputArray& raw) noexcept {
    auto finiteLoc = [&](TimingCalib::TimingChannel ch) -> double {
        const int idx = static_cast<int>(ch);
        const auto& in = raw[idx];
        return (in.present && in.goodStatus && std::isfinite(in.localTime)) ? in.localTime : kNaN;
    };
    auto pairMean = [](double a, double b) -> double {
        if (std::isfinite(a) && std::isfinite(b)) return 0.5 * (a + b);
        if (std::isfinite(a)) return a;
        if (std::isfinite(b)) return b;
        return kNaN;
    };
    const double v2Mean = pairMean(
        finiteLoc(TimingCalib::TimingChannel::Veto20),
        finiteLoc(TimingCalib::TimingChannel::Veto21));
    const double psMean = pairMean(
        finiteLoc(TimingCalib::TimingChannel::Preshower0),
        finiteLoc(TimingCalib::TimingChannel::Preshower1));
    double expLt = kNaN;
    if (std::isfinite(v2Mean)) expLt = v2Mean - 5.05;
    else if (std::isfinite(psMean)) expLt = psMean - 19.12;
    if (!std::isfinite(expLt)) return kNaN;

    const double lt0 = finiteLoc(TimingCalib::TimingChannel::VetoNu0);
    const double lt1 = finiteLoc(TimingCalib::TimingChannel::VetoNu1);
    const double d0 = std::isfinite(lt0) ? (lt0 - expLt) : kNaN;
    const double d1 = std::isfinite(lt1) ? (lt1 - expLt) : kNaN;
    if (std::isfinite(d0) && std::isfinite(d1)) return std::max(d0, d1);
    if (std::isfinite(d0)) return d0;
    if (std::isfinite(d1)) return d1;
    return kNaN;
}

// ── Lock-Free Fast Histograms, Profiles, Grids & Covariance Accumulators ─────

struct FastHist1D {
    int nBins{0};
    double xMin{0.0};
    double xMax{1.0};
    double invWidth{1.0};
    std::vector<double> bins;
    double underflow{0.0};
    double overflow{0.0};

    void init(int nb, double xmin, double xmax) {
        nBins = nb;
        xMin = xmin;
        xMax = xmax;
        invWidth = static_cast<double>(nb) / (xmax - xmin);
        bins.assign(static_cast<size_t>(nb), 0.0);
        underflow = 0.0;
        overflow = 0.0;
    }

    void fill(double x, double w = 1.0) noexcept {
        if (!std::isfinite(x) || !std::isfinite(w) || w == 0.0) return;
        if (x < xMin) { underflow += w; return; }
        if (x >= xMax) { overflow += w; return; }
        int b = static_cast<int>((x - xMin) * invWidth);
        if (b < 0) b = 0;
        if (b >= nBins) b = nBins - 1;
        bins[static_cast<size_t>(b)] += w;
    }

    void addFrom(const FastHist1D& other) {
        if (bins.empty()) { *this = other; return; }
        for (size_t i = 0; i < bins.size(); ++i) bins[i] += other.bins[i];
        underflow += other.underflow;
        overflow += other.overflow;
    }

    TH1D toTH1D(const std::string& name, const std::string& title) const {
        TH1D h(name.c_str(), title.c_str(), nBins, xMin, xMax);
        h.SetBinContent(0, underflow);
        for (int b = 0; b < nBins; ++b) {
            h.SetBinContent(b + 1, bins[static_cast<size_t>(b)]);
        }
        h.SetBinContent(nBins + 1, overflow);
        return h;
    }
};

struct FastHist2D {
    int nx{0}, ny{0};
    double xmin{0.0}, xmax{1.0}, invX{1.0};
    double ymin{0.0}, ymax{1.0}, invY{1.0};
    std::vector<double> bins;

    void init(int nxb, double xlo, double xhi, int nyb, double ylo, double yhi) {
        nx = nxb; xmin = xlo; xmax = xhi; invX = static_cast<double>(nx) / (xhi - xlo);
        ny = nyb; ymin = ylo; ymax = yhi; invY = static_cast<double>(ny) / (yhi - ylo);
        bins.assign(static_cast<size_t>(nx * ny), 0.0);
    }

    void fill(double x, double y, double w = 1.0) noexcept {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || w == 0.0) return;
        if (x < xmin || x >= xmax || y < ymin || y >= ymax) return;
        const int ix = std::min(nx - 1, std::max(0, static_cast<int>((x - xmin) * invX)));
        const int iy = std::min(ny - 1, std::max(0, static_cast<int>((y - ymin) * invY)));
        bins[static_cast<size_t>(ix * ny + iy)] += w;
    }

    void addFrom(const FastHist2D& o) {
        if (bins.empty()) { *this = o; return; }
        for (size_t i = 0; i < bins.size(); ++i) bins[i] += o.bins[i];
    }

    std::unique_ptr<TH2D> toTH2D(const std::string& name, const std::string& title) const {
        auto h = std::make_unique<TH2D>(name.c_str(), title.c_str(), nx, xmin, xmax, ny, ymin, ymax);
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                const double v = bins[static_cast<size_t>(ix * ny + iy)];
                if (v != 0.0) h->SetBinContent(ix + 1, iy + 1, v);
            }
        }
        return h;
    }
};

struct FastProfile1D {
    int nBins{0};
    double xMin{0.0}, xMax{1.0}, invWidth{1.0};
    std::vector<double> counts;
    std::vector<double> sumY;
    std::vector<double> sumY2;

    void init(int nb, double xmin, double xmax) {
        nBins = nb;
        xMin = xmin;
        xMax = xmax;
        invWidth = static_cast<double>(nb) / (xmax - xmin);
        counts.assign(static_cast<size_t>(nb), 0.0);
        sumY.assign(static_cast<size_t>(nb), 0.0);
        sumY2.assign(static_cast<size_t>(nb), 0.0);
    }

    void fill(double x, double y, double w = 1.0) noexcept {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || w <= 0.0) return;
        if (x < xMin || x >= xMax) return;
        int b = static_cast<int>((x - xMin) * invWidth);
        if (b < 0) b = 0;
        if (b >= nBins) b = nBins - 1;
        const size_t idx = static_cast<size_t>(b);
        counts[idx] += w;
        sumY[idx] += w * y;
        sumY2[idx] += w * y * y;
    }

    void addFrom(const FastProfile1D& o) {
        if (counts.empty()) { *this = o; return; }
        for (size_t i = 0; i < counts.size(); ++i) {
            counts[i] += o.counts[i];
            sumY[i] += o.sumY[i];
            sumY2[i] += o.sumY2[i];
        }
    }

    TProfile toTProfile(const std::string& name, const std::string& title) const {
        TProfile p(name.c_str(), title.c_str(), nBins, xMin, xMax);
        double totalN = 0.0;
        for (int b = 0; b < nBins; ++b) {
            const size_t idx = static_cast<size_t>(b);
            if (counts[idx] <= 0.0) continue;
            p.SetBinEntries(b + 1, counts[idx]);
            p.SetBinContent(b + 1, sumY[idx]);
            p.SetBinError(b + 1, std::sqrt(std::max(0.0, sumY2[idx])));
            totalN += counts[idx];
        }
        p.SetEntries(totalN);
        return p;
    }
};

struct FastGrid3D {
    int nx{0}, ny{0}, nz{0};
    std::vector<double> xEdges, yEdges, zEdges;
    std::vector<double> data;

    void init(std::vector<double> xe, std::vector<double> ye, std::vector<double> ze) {
        xEdges = std::move(xe);
        yEdges = std::move(ye);
        zEdges = std::move(ze);
        nx = static_cast<int>(xEdges.size()) - 1;
        ny = static_cast<int>(yEdges.size()) - 1;
        nz = static_cast<int>(zEdges.size()) - 1;
        data.assign(static_cast<size_t>(nx * ny * nz), 0.0);
    }

    static int findBin(const std::vector<double>& edges, double val) noexcept {
        if (!std::isfinite(val) || val < edges.front() || val >= edges.back()) return -1;
        auto it = std::upper_bound(edges.begin(), edges.end(), val);
        int b = static_cast<int>(it - edges.begin()) - 1;
        if (b < 0 || b >= static_cast<int>(edges.size()) - 1) return -1;
        return b;
    }

    void fill(double x, double y, double z, double w = 1.0) noexcept {
        if (!std::isfinite(w) || w == 0.0) return;
        const int ix = findBin(xEdges, x);
        const int iy = findBin(yEdges, y);
        const int iz = findBin(zEdges, z);
        if (ix < 0 || iy < 0 || iz < 0) return;
        data[static_cast<size_t>((ix * ny + iy) * nz + iz)] += w;
    }

    void addFrom(const FastGrid3D& o) {
        if (data.empty()) { *this = o; return; }
        for (size_t i = 0; i < data.size(); ++i) data[i] += o.data[i];
    }

    std::unique_ptr<TH3D> toTH3D(const std::string& name, const std::string& title) const {
        auto h = std::make_unique<TH3D>(
            name.c_str(), title.c_str(),
            nx, xEdges.data(), ny, yEdges.data(), nz, zEdges.data());
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int iz = 0; iz < nz; ++iz) {
                    const double v = data[static_cast<size_t>((ix * ny + iy) * nz + iz)];
                    if (v != 0.0) h->SetBinContent(ix + 1, iy + 1, iz + 1, v);
                }
            }
        }
        return h;
    }
};

struct FastGrid2D {
    int nx{0}, ny{0};
    std::vector<double> xEdges, yEdges;
    std::vector<double> data;

    void init(std::vector<double> xe, std::vector<double> ye) {
        xEdges = std::move(xe);
        yEdges = std::move(ye);
        nx = static_cast<int>(xEdges.size()) - 1;
        ny = static_cast<int>(yEdges.size()) - 1;
        data.assign(static_cast<size_t>(nx * ny), 0.0);
    }

    void fill(double x, double y, double w = 1.0) noexcept {
        if (!std::isfinite(w) || w == 0.0) return;
        const int ix = FastGrid3D::findBin(xEdges, x);
        const int iy = FastGrid3D::findBin(yEdges, y);
        if (ix < 0 || iy < 0) return;
        data[static_cast<size_t>(ix * ny + iy)] += w;
    }

    void addFrom(const FastGrid2D& o) {
        if (data.empty()) { *this = o; return; }
        for (size_t i = 0; i < data.size(); ++i) data[i] += o.data[i];
    }

    void addFromTH2D(const TH2D* h) {
        if (!h || data.empty()) return;
        if (h->GetNbinsX() != nx || h->GetNbinsY() != ny) return;
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                data[static_cast<size_t>(ix * ny + iy)] += h->GetBinContent(ix + 1, iy + 1);
            }
        }
    }

    std::unique_ptr<TH2D> toTH2D(const std::string& name, const std::string& title) const {
        auto h = std::make_unique<TH2D>(
            name.c_str(), title.c_str(), nx, xEdges.data(), ny, yEdges.data());
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                const double v = data[static_cast<size_t>(ix * ny + iy)];
                if (v != 0.0) h->SetBinContent(ix + 1, iy + 1, v);
            }
        }
        return h;
    }
};

struct CovAccum {
    uint64_t n{0};
    double wsum{0.0};
    double sx{0.0}, sy{0.0}, sxx{0.0}, syy{0.0}, sxy{0.0};

    void fill(double x, double y, double w = 1.0) noexcept {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || w <= 0.0) return;
        n += static_cast<uint64_t>(std::llround(std::max(1.0, w)));
        wsum += w;
        sx += w * x; sy += w * y; sxx += w * x * x; syy += w * y * y; sxy += w * x * y;
    }

    void addFrom(const CovAccum& o) noexcept {
        n += o.n; wsum += o.wsum; sx += o.sx; sy += o.sy; sxx += o.sxx; syy += o.syy; sxy += o.sxy;
    }
};

// ── Shared Event Structures & Downstream Diagnostics ─────────────────────────

struct TrackSummary {
    int nTracks{0};
    int leadIdx{-1};
    double leadPz0GeV{kNaN};
    double leadP0GeV{kNaN};
    double leadPx0GeV{kNaN};
    double leadPy0GeV{kNaN};
    double leadCharge{kNaN};
    uint32_t leadNLayers{0};
    double leadNDoF{kNaN};
    double leadChi2NDF{kNaN};
    double leadRMax{kNaN};
    double leadThetaMrad{kNaN};
    std::array<double, 8> x{};
    std::array<double, 8> y{};
    std::array<bool, 8> validPos{};

    // T1 2-track / 3-track validation fields
    bool clean2Trk{false};
    bool clean3Trk{false};
    double subPz0GeV{kNaN};
    double subXTrig{kNaN};
    double subYTrig{kNaN};
    double subXVN{kNaN};
    double subYVN{kNaN};
    double d12TrigMm{kNaN};
    double d12VnMm{kNaN};
    double d12Ps1Mm{kNaN};

    // GENIE F7 ML extra track fields
    double x0{kNaN}, y0{kNaN}, z0{kNaN};
    double xCalo{kNaN}, yCalo{kNaN};
    double px1GeV{kNaN}, py1GeV{kNaN}, pz1GeV{kNaN}, p1GeV{kNaN};
    double x1{kNaN}, y1{kNaN}, z1{kNaN};
    double moduleEta0{kNaN}, modulePhi0{kNaN}, zAtMaxRadius{kNaN};
};

struct TimingPmtsRaw {
    std::array<float, 4> bcid{{kNaNF, kNaNF, kNaNF, kNaNF}};
    std::array<float, 4> trig{{kNaNF, kNaNF, kNaNF, kNaNF}};
    std::array<float, 4> loc{{kNaNF, kNaNF, kNaNF, kNaNF}};
    std::array<float, 4> qRaw{{kNaNF, kNaNF, kNaNF, kNaNF}};
    std::array<float, 4> width{{kNaNF, kNaNF, kNaNF, kNaNF}};
    std::array<int32_t, 4> status{{-1, -1, -1, -1}};
};

struct VetoGmRaw {
    int32_t status0{-1}, status1{-1};
    float bcid0{kNaNF}, trig0{kNaNF}, loc0{kNaNF}, qRaw0{kNaNF}, qChg0{kNaNF}, w0{kNaNF};
    float bcid1{kNaNF}, trig1{kNaNF}, loc1{kNaNF}, qRaw1{kNaNF}, qChg1{kNaNF}, w1{kNaNF};
};

struct EventChargesAux {
    float veto20Charge{0.0f};
    float veto21Charge{0.0f};
    float timingTopCharge{0.0f};
    float timingBottomCharge{0.0f};
    float preshower0Charge{0.0f};
    float preshower1Charge{0.0f};
    float vetoNu0ReducedChargeIn{-1.0f};
    float vetoNu1ReducedChargeIn{-1.0f};
    float vetoGmMaxCharge{-1.0f};
    int32_t vn0Status{-1};
    int32_t vn1Status{-1};
    int32_t v20Status{-1};
    int32_t v21Status{-1};
    int32_t ps0Status{-1};
    int32_t ps1Status{-1};
    std::array<int32_t, 4> timingStatus{{-1, -1, -1, -1}};
};

struct GenieTruthInfo {
    uint8_t genieClass{0}; // 1=fid numu CC, 2=nonfid numu CC, 3=nue CC, 4=nutau CC, 5=NC
    bool vetoCaloNuPmt{false};
    bool inLeadBlock{false};
    bool primaryValid{false};
    bool confirmed{false};
    int16_t pdg{0};
    int16_t primaryLepPdg{0};
    double pxMeV{kNaN}, pyMeV{kNaN}, pzMeV{kNaN}, massMeV{kNaN};
    double truthEGeV{kNaN}, truthPzMuGeV{kNaN}, truthYInel{kNaN};
    double xMm{kNaN}, yMm{kNaN}, zMm{kNaN}, rMm{kNaN};
    double crossingAngleUrad{0.0};
    int16_t bin30M12{-1}, bin30P12{-1};
};

struct DownstreamDiagnostics {
    int32_t n_down_used{0};
    int32_t n_down_stations{0};
    float t0_down_untrimmed{kNaNF};
    float chi2_down_untrimmed{kNaNF};
    int32_t n_down_trimmed{0};
    float trim_shift_ns{kNaNF};
    float max_station_spread{kNaNF};
    uint8_t split_valid{0};
    float split_station_dt{kNaNF};
    float split_station_pull{kNaNF};
    uint8_t passes_station_guard{0};
    uint8_t unwrap_anomaly{0};
    uint8_t pretrim_unwrap_anomaly{0};
};

inline DownstreamDiagnostics buildDownstreamDiagnostics(
    const TimingCalib::EventTimingOutput& evt,
    const TimingCalib::DownstreamRefResult& down) noexcept {
    DownstreamDiagnostics d;
    d.n_down_used = down.valid ? down.nUsed : 0;
    d.n_down_stations = down.valid ? down.nStationsUsed : 0;
    d.t0_down_untrimmed = (down.nUsedUntrimmed > 0) ? static_cast<float>(down.t0UntrimmedNs) : kNaNF;
    d.chi2_down_untrimmed = (down.nUsedUntrimmed > 0) ? static_cast<float>(down.chi2Untrimmed) : kNaNF;
    d.n_down_trimmed = down.nTrimmed;
    d.trim_shift_ns = (down.valid && down.nUsedUntrimmed > 0) ? static_cast<float>(down.trimShiftNs) : kNaNF;
    d.max_station_spread = down.valid ? static_cast<float>(down.maxStationSpreadNs) : kNaNF;
    d.split_valid = down.splitValid ? 1 : 0;
    d.split_station_dt = down.splitValid ? static_cast<float>(down.splitDiffNs) : kNaNF;
    d.split_station_pull = down.splitValid ? static_cast<float>(down.splitPull) : kNaNF;
    d.passes_station_guard = TimingCalib::TimingCalibrator::passesDownstreamRefGuard(down, &evt) ? 1 : 0;
    d.unwrap_anomaly = (down.postTrimUnwrapAnomaly || down.postTrimSuspect16Ns) ? 1 : 0;
    d.pretrim_unwrap_anomaly = (evt.unwrapInterStationAnomaly || evt.hasSuspect16NsShift ||
                                evt.dig2ShiftAnomaly || evt.anchorBcidPhaseAnomaly) ? 1 : 0;
    return d;
}

inline void populateBlindStructFailClosed(
    TimingBlinding::EventKinematicsAndVeto& ev,
    bool isMC,
    int distColl,
    int longTracks,
    const TrackSummary& tk,
    const RawInputArray& raw,
    const EventChargesAux& aux,
    float ps0Eff,
    float ps1Eff,
    float vn0RedEff,
    float vn1RedEff,
    bool vn0ZoneA,
    bool vn1ZoneA) noexcept {
    ev.isMC = isMC;
    ev.distanceToCollidingBCID = distColl;
    ev.longTracks = longTracks;
    ev.veto20Charge = aux.veto20Charge;
    ev.veto21Charge = aux.veto21Charge;
    ev.timingChargeTop = aux.timingTopCharge;
    ev.timingChargeBottom = aux.timingBottomCharge;
    ev.preshower0Charge = aux.preshower0Charge;
    ev.preshower1Charge = aux.preshower1Charge;
    ev.preshower0ChargeEff = ps0Eff;
    ev.preshower1ChargeEff = ps1Eff;
    ev.leadYatTrig = tk.validPos[3] ? tk.y[3] : kNaN;
    ev.leadPz0GeV = tk.leadPz0GeV;
    ev.leadNLayers = tk.leadNLayers;
    ev.leadNDoF = tk.leadNDoF;
    ev.leadChi2NDF = tk.leadChi2NDF;
    ev.leadRMax = tk.leadRMax;
    ev.leadRIFT = tk.validPos[2] ? std::hypot(tk.x[2], tk.y[2]) : kNaN;
    ev.leadRVetoNu = tk.validPos[0] ? std::hypot(tk.x[0], tk.y[0]) : kNaN;
    ev.leadThetaMrad = tk.leadThetaMrad;
    ev.vetoNu0RawCharge = static_cast<float>(raw[0].rawCharge);
    ev.vetoNu1RawCharge = static_cast<float>(raw[1].rawCharge);
    ev.vetoNu0ReducedCharge = (!vn0ZoneA && std::isfinite(vn0RedEff) && vn0RedEff < 30.0f) ? kNaNF : vn0RedEff;
    ev.vetoNu1ReducedCharge = (!vn1ZoneA && std::isfinite(vn1RedEff) && vn1RedEff < 30.0f) ? kNaNF : vn1RedEff;
}

/**
 * Unified per-event shared context computed ONCE by UnifiedEngineCore and dispatched
 * zero-copy to all enabled consumers (T1, T2, T4, T5, T6, S0, Vault).
 */
struct SharedEventContext {
    // Stage-1 metadata
    int32_t run{0};
    uint64_t eventID_u64{0ull};
    int64_t eventID{0ll};
    int64_t eventTime{0ll};
    int32_t physBcid{-1};
    int32_t distColl{0};
    int32_t distInB1{-9999};
    int32_t distUnpB1{-9999};
    int32_t distUnpB2{-9999};
    int32_t inputBits{0};
    int32_t longTracks{0};
    float crossingAngle{0.0f};
    int32_t fillNumber{-1};

    bool isMC{false};
    bool isGenie{false};
    bool isCosmic{false};
    bool isReplay{false};
    bool grlGood{true};
    bool hasRunOffsets{false};
    bool isDeadVetoNuHv{false};
    bool isBrokenPsP0013{false};
    bool isVetoGmActiveRun{false};
    bool passPhysTrig{false};
    bool isColl{false};
    bool isNonColl{false};
    bool isBeam1{false};
    bool isUnpaired{false};
    bool isEmpty{false};

    // Schema flags of current input file or Vault row
    PhysSchema schema;
    bool effectiveHasRedQ{false};

    // Stage-1b VetoNu-only raw fields (for NonColl && lt==0)
    Stage1bVetoNu stage1bVn;
    bool nonCollVnCalibrated{false};

    // Stage-1c GENIE truth
    GenieTruthInfo genie;

    // Stage-2 payload
    TrackSummary tk;
    RawInputArray raw{};
    TimingPmtsRaw tpmts;
    VetoGmRaw gm;
    EventChargesAux aux;
    std::array<uint16_t, 3> rawStatusMasks{}; // [0]=st512, [1]=st16, [2]=st4
    Stage2RawScint rawScint16;                // Preserved verbatim for raw-timing Vault V3..V7

    // Stage-3 GENIE F7 ML features (populated ONLY for ~3% relaxed-SR/CR GENIE events)
    std::array<float, 62> xMl{};
    bool hasXMl{false};

    // Unified reduced charge state machine (evaluated ONCE)
    bool useAuxForEvent{false};
    bool evtHasRedQ{false};
    bool auxFound{true};
    bool auxDuplicateConflict{false};
    bool auxBcidMismatch{false};
    bool auxHasMetaFlags{false};
    uint32_t auxFlags0{0u};
    uint32_t auxFlags1{0u};
    bool auxTimingOK{true};
    bool missingAuxThisEvent{false};
    float ps0Eff{kNaNF};
    float ps1Eff{kNaNF};
    ReducedChargePolicy::LayerEvaluation eval0;
    ReducedChargePolicy::LayerEvaluation eval1;
    float recQ0Red{-1.0f};
    float recQ1Red{-1.0f};

    // Primary calibration + WP1 EventCovCache + Trimmed3Sigma downstream fit (evaluated ONCE)
    TimingCalib::EventTimingOutput evt;
    std::string covPeriod;
    TimingCalib::TimingCovarianceModel covModel{TimingCalib::TimingCovarianceModel::defaultGls()};
    TimingCalib::EventCovCache covCache;
    TimingCalib::DownstreamRefResult down;
    DownstreamDiagnostics diagDown;
    double dt0{kNaN};
    double dt1{kNaN};
    double sig0{kNaN};
    double sig1{kNaN};
    double pull0{kNaN};
    double pull1{kNaN};

    // Lazy split-station ABCD fits (computed at most ONCE on demand)
    bool hasDownAB{false};
    TimingCalib::DownstreamRefResult downA;
    TimingCalib::DownstreamRefResult downB;
    double u0{kNaN};
    double u1{kNaN};
    double sigA0{kNaN};
    double sigB1{kNaN};
    double zu0{kNaN};
    double zu1{kNaN};

    // Lazy legacy no-PS2/3 downstream fit (computed at most ONCE on demand)
    bool hasDownNoPS23{false};
    TimingCalib::DownstreamRefResult downNoPS23;
    DownstreamDiagnostics diagDownNoPS23;
    double dt0NoPS23{kNaN};
    double dt1NoPS23{kNaN};

    // Mandatory blinding barrier results
    TimingBlinding::EventKinematicsAndVeto blindEv;
    bool isKinematicSR{false};
    bool blindedConservative{false};
    bool blindedCalibrated{false};

    // Vault replay weight (1.0 on cold scan or unprescaled Vault partitions)
    float replayWeight{1.0f};
    uint8_t replayPartition{0};

    void ensureDownAB() {
        if (hasDownAB) return;
        hasDownAB = true;
        const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
        const int iVN0 = static_cast<int>(TimingCalib::TimingChannel::VetoNu0);
        const int iVN1 = static_cast<int>(TimingCalib::TimingChannel::VetoNu1);
        downA = TimingCalib::TimingCalibrator::fitDownstreamReferenceModeCached(
            evt, covCache, TimingCalib::DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownA, 0u);
        downB = TimingCalib::TimingCalibrator::fitDownstreamReferenceModeCached(
            evt, covCache, TimingCalib::DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownBNoPS23, 0u);
        u0 = (downA.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - downA.t0Ns) : kNaN;
        u1 = (downB.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - downB.t0Ns) : kNaN;
        sigA0 = TimingCalib::TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, downA, iVN0);
        sigB1 = TimingCalib::TimingCalibrator::computeDeltaTSigmaCached(evt, covCache, downB, iVN1);
        zu0 = (std::isfinite(sigA0) && sigA0 > 0.0) ? (u0 / sigA0) : kNaN;
        zu1 = (std::isfinite(sigB1) && sigB1 > 0.0) ? (u1 / sigB1) : kNaN;
    }

    void ensureDownNoPS23() {
        if (hasDownNoPS23) return;
        hasDownNoPS23 = true;
        const bool hasValidPs23 =
            evt.channels[static_cast<int>(TimingCalib::TimingChannel::Preshower2)].valid ||
            evt.channels[static_cast<int>(TimingCalib::TimingChannel::Preshower3)].valid;
        if (!hasValidPs23) {
            downNoPS23 = down;
            diagDownNoPS23 = diagDown;
            dt0NoPS23 = dt0;
            dt1NoPS23 = dt1;
            return;
        }
        const double leadYTrig = tk.validPos[3] ? tk.y[3] : kNaN;
        const int iVN0 = static_cast<int>(TimingCalib::TimingChannel::VetoNu0);
        const int iVN1 = static_cast<int>(TimingCalib::TimingChannel::VetoNu1);
        downNoPS23 = TimingCalib::TimingCalibrator::fitDownstreamReferenceModeCached(
            evt, covCache, TimingCalib::DownstreamMode::Trimmed3Sigma, leadYTrig, &raw, kMaskDownNoPS23, 0u);
        diagDownNoPS23 = buildDownstreamDiagnostics(evt, downNoPS23);
        dt0NoPS23 = (downNoPS23.valid && evt.channels[iVN0].valid) ? (evt.channels[iVN0].tCalNs - downNoPS23.t0Ns) : kNaN;
        dt1NoPS23 = (downNoPS23.valid && evt.channels[iVN1].valid) ? (evt.channels[iVN1].tCalNs - downNoPS23.t0Ns) : kNaN;
    }
};

// ── Engine Configuration & Consumer Bitmask ──────────────────────────────────

enum ConsumerBits : uint32_t {
    kConsumerT1    = 1u << 0,
    kConsumerT2    = 1u << 1,
    kConsumerT4    = 1u << 2,
    kConsumerT5    = 1u << 3,
    kConsumerT6    = 1u << 4,
    kConsumerS0    = 1u << 5,
    kConsumerVault = 1u << 6,
};

struct EngineConfig {
    std::string mode{"cold-scan"};    // cold-scan | replay-vault
    std::string sample{"data"};       // data | fluka | genie | cosmic
    uint32_t consumerMask{0u};

    // Sub-mode options
    std::string t1Mode{"both"};       // pass1 | pass2 | both
    std::string t2Mode{"closure-eval"}; // mc-scan | closure-eval | both
    bool replayFlukaAllModes{false};
    bool applySmearing{true};
    bool applyCommonMode{true};
    bool useDiagCov{false};
    bool emulateDataHw{false};
    bool exportDctrTree{false};
    double t2RecordProb{1.0};
    TimingCalib::McTargetEraPolicy eraPolicy{TimingCalib::McTargetEraPolicy::MatchedGeometryOnly};

    // Calibration, GRL, manifest & aux inputs
    std::string calibDir;
    std::string refOffsetsPath;
    std::string manifestPath{"AnalysisZipFramework/config/timing_calib/run3_timing_manifest.json"};
    std::string grlConfigPath{"AnalysisZipFramework/config/grl_config_run3_full.yaml"};
    std::string taskIdsArg;
    std::string runsArg;
    std::string inputFilesArg;
    std::string inputListArg;
    std::string vaultInputArg;
    std::string auxFilesArg;
    std::string auxListArg;
    std::string hitsTruthPath;
    bool strictAux{false};

    // Output paths
    std::string outputDir;
    std::string outT1Pass1;
    std::string outT1Pass2;
    std::string outT2McScan;
    std::string outT2Closure;
    std::string outT2Dctr;
    std::string outT4;
    std::string outT5;
    std::string outT6;
    std::string outS0;
    std::string outVault;
    std::string summaryJsonPath;

    // Execution slicing & threading
    Long64_t firstEntry{0};
    Long64_t lastEntry{-1};
    Long64_t maxEvents{-1};
    int threads{1};

    bool isMC() const noexcept { return sample == "fluka" || sample == "genie"; }
    bool isGenie() const noexcept { return sample == "genie"; }
    bool isFluka() const noexcept { return sample == "fluka"; }
    bool isCosmic() const noexcept { return sample == "cosmic"; }
    bool isData() const noexcept { return sample == "data"; }
    bool hasConsumer(ConsumerBits b) const noexcept { return (consumerMask & static_cast<uint32_t>(b)) != 0u; }
};

/**
 * Per-run GENIE truth denominator row shared between T5 and Vault V7.
 */
struct TruthDenomRow {
    int run{0};
    std::array<double, 30> bin30BoxM12{};
    std::array<double, 30> bin30LeadM12{};
    std::array<double, 30> bin30BoxP12{};
    std::array<double, 30> bin30LeadP12{};
    std::array<double, 24> fidEnu{};
    std::array<double, 24> fidPzMu{};
    std::array<double, 20> fidYInel{};
    std::array<double, 30> fidZVtx{};
    std::array<double, 20> fidRVtx{};
    std::array<double, 2> fidQMu{};

    void mergeFrom(const TruthDenomRow& o) noexcept {
        for (int i = 0; i < 30; ++i) {
            bin30BoxM12[i] += o.bin30BoxM12[i];
            bin30LeadM12[i] += o.bin30LeadM12[i];
            bin30BoxP12[i] += o.bin30BoxP12[i];
            bin30LeadP12[i] += o.bin30LeadP12[i];
            fidZVtx[i] += o.fidZVtx[i];
        }
        for (int i = 0; i < 24; ++i) {
            fidEnu[i] += o.fidEnu[i];
            fidPzMu[i] += o.fidPzMu[i];
        }
        for (int i = 0; i < 20; ++i) {
            fidYInel[i] += o.fidYInel[i];
            fidRVtx[i] += o.fidRVtx[i];
        }
        fidQMu[0] += o.fidQMu[0];
        fidQMu[1] += o.fidQMu[1];
    }
};

/**
 * Clean polymorphic consumer interface invoked by UnifiedEngineCore.
 * Every consumer maintains thread-local slot accumulators merged once at end-of-run.
 */
class IEventConsumer {
public:
    virtual ~IEventConsumer() = default;
    virtual std::string name() const = 0;

    virtual void onStage1(unsigned int slot, const SharedEventContext& ctx) { (void)slot; (void)ctx; }
    virtual void onStage1bNonCollNoTrack(unsigned int slot, const SharedEventContext& ctx) { (void)slot; (void)ctx; }
    virtual void onGenieTruth(unsigned int slot, const SharedEventContext& ctx) { (void)slot; (void)ctx; }
    virtual void onBlinded(unsigned int slot, const SharedEventContext& ctx) { (void)slot; (void)ctx; }
    virtual void onUnblindedEvent(unsigned int slot, SharedEventContext& ctx) = 0;

    // Optional Vault replay hooks for restoring Stage-1 aggregates, B5 grids & V2 records
    virtual void onReplayRunLedger(const VaultV1RunLedgerRow& row) { (void)row; }
    virtual void onReplayB5AccGrids(const std::string& period, int wi,
                                    const TH2D* beam1Vn0, const TH2D* beam1Vn1,
                                    const TH2D* empUnpVn0, const TH2D* empUnpVn1) {
        (void)period; (void)wi; (void)beam1Vn0; (void)beam1Vn1; (void)empUnpVn0; (void)empUnpVn1;
    }
    virtual void onReplayTruthDenom(const TruthDenomRow& row) { (void)row; }
    virtual void onReplayV2CalibRecord(unsigned int slot, const VaultV2CalibRecord& rec) { (void)slot; (void)rec; }

    virtual void mergeSlots() = 0;
    virtual void writeOutputs(const EngineConfig& cfg) = 0;
    virtual uint64_t totalBlinded() const { return 0; }
    virtual uint64_t totalRecordsWritten() const { return 0; }
};

// ── Consumer Factories & Engine Execution Entry Points ───────────────────────

std::unique_ptr<IEventConsumer> createConsumerT1(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalib::TimingCalibrator>& calib);

std::unique_ptr<IEventConsumer> createConsumerT2(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalib::TimingCalibrator>& calib);

std::unique_ptr<IEventConsumer> createConsumerT4(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalib::TimingCalibrator>& calib);

std::unique_ptr<IEventConsumer> createConsumerT5(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalib::TimingCalibrator>& calib);

std::unique_ptr<IEventConsumer> createConsumerT6(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalib::TimingCalibrator>& calib);

std::unique_ptr<IEventConsumer> createConsumerVault(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalib::TimingCalibrator>& calib,
    const std::shared_ptr<const HitsTruthTable>& hitsTruth);

std::unique_ptr<IEventConsumer> createConsumerS0(
    const EngineConfig& cfg,
    unsigned int nSlots,
    const std::shared_ptr<const TimingCalib::TimingCalibrator>& calib);

struct EngineRunReport {
    uint64_t totalEventsRead{0};
    uint64_t totalStage2Events{0};
    uint64_t totalBlindedBarrier{0};
    uint64_t totalUnblindedDispatched{0};
    uint64_t totalMissingAux{0};
    double wallSeconds{0.0};
    double auxLoadSeconds{0.0};
    std::map<std::string, uint64_t> consumerBlinded;
    std::map<std::string, uint64_t> consumerRecords;
};

EngineRunReport runUnifiedEngine(const EngineConfig& cfg);

/**
 * Replays all 4 FLUKA T2 modes (mc-scan, fluka-s219, fluka-bare, fluka-final --emulate-data-hw)
 * in a single pass directly from Vault V6 (vault_v6_fluka_mc).
 */
EngineRunReport runFlukaAllModesVaultReplay(const EngineConfig& cfg);

} // namespace UnifiedTiming

#endif // UNIFIED_CONSUMERS_H
