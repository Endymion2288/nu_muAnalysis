#include "TimingCalibration.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace TimingCalib {

using json = nlohmann::json;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

double u64ToUniform01(uint64_t x) {
    // 53-bit precision uniform in (0, 1)
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
    const uint64_t top53 = x >> 11;
    const uint64_t safe = (top53 == 0) ? 1ULL : top53;
    return static_cast<double>(safe) * kInv2Pow53;
}

double evalPiecewiseLinear(const std::vector<double>& qs,
                           const std::vector<double>& dts,
                           double qRawPC) {
    if (qs.empty() || qs.size() != dts.size() || !std::isfinite(qRawPC)) return 0.0;
    if (qRawPC <= qs.front()) return dts.front();
    if (qRawPC >= qs.back()) return dts.back();
    auto it = std::upper_bound(qs.begin(), qs.end(), qRawPC);
    const std::size_t idx = static_cast<std::size_t>(it - qs.begin());
    const double q0 = qs[idx - 1], q1 = qs[idx];
    const double frac = (q1 > q0) ? ((qRawPC - q0) / (q1 - q0)) : 0.0;
    return dts[idx - 1] + frac * (dts[idx] - dts[idx - 1]);
}

double computeMedian(std::vector<double>& vals) {
    if (vals.empty()) return kNaN;
    std::sort(vals.begin(), vals.end());
    const std::size_t n = vals.size();
    if ((n & 1u) != 0u) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

int selectAnchorChannel(const std::array<bool, TimingCalib::kNumChannels>& eligible,
                        const std::array<TimingCalib::RawChannelInput, TimingCalib::kNumChannels>& inputs) {
    using TimingCalib::TimingChannel;
    const int iT01 = static_cast<int>(TimingChannel::Timing01);
    const int iT23 = static_cast<int>(TimingChannel::Timing23);
    if (eligible[iT01] || eligible[iT23]) {
        if (eligible[iT01] && eligible[iT23]) {
            return (inputs[iT23].rawCharge >= inputs[iT01].rawCharge) ? iT23 : iT01;
        }
        return eligible[iT23] ? iT23 : iT01;
    }
    int anc = -1;
    double bestQ = -1.0;
    for (int c : {static_cast<int>(TimingChannel::Veto20),
                  static_cast<int>(TimingChannel::Veto21),
                  static_cast<int>(TimingChannel::Veto10),
                  static_cast<int>(TimingChannel::Veto11),
                  static_cast<int>(TimingChannel::Muon0),
                  static_cast<int>(TimingChannel::Muon1),
                  static_cast<int>(TimingChannel::Preshower0),
                  static_cast<int>(TimingChannel::Preshower1),
                  static_cast<int>(TimingChannel::Preshower2),
                  static_cast<int>(TimingChannel::Preshower3)}) {
        if (eligible[c] && inputs[c].rawCharge > bestQ) {
            bestQ = inputs[c].rawCharge;
            anc = c;
        }
    }
    return anc;
}

bool choleskyDecompose(int m,
                       const std::array<double, kNumChannels * kNumChannels>& A,
                       std::array<double, kNumChannels * kNumChannels>& L) {
    L.fill(0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[static_cast<std::size_t>(i * m + j)];
            for (int k = 0; k < j; ++k) {
                sum -= L[static_cast<std::size_t>(i * m + k)] * L[static_cast<std::size_t>(j * m + k)];
            }
            if (i == j) {
                if (!(sum > 1e-18) || !std::isfinite(sum)) return false;
                L[static_cast<std::size_t>(i * m + j)] = std::sqrt(sum);
            } else {
                L[static_cast<std::size_t>(i * m + j)] = sum / L[static_cast<std::size_t>(j * m + j)];
            }
        }
    }
    return true;
}

void choleskyForward(int m,
                     const std::array<double, kNumChannels * kNumChannels>& L,
                     const std::array<double, kNumChannels>& b,
                     std::array<double, kNumChannels>& y) {
    for (int i = 0; i < m; ++i) {
        double sum = b[static_cast<std::size_t>(i)];
        for (int k = 0; k < i; ++k) {
            sum -= L[static_cast<std::size_t>(i * m + k)] * y[static_cast<std::size_t>(k)];
        }
        y[static_cast<std::size_t>(i)] = sum / L[static_cast<std::size_t>(i * m + i)];
    }
}

void choleskyBackward(int m,
                      const std::array<double, kNumChannels * kNumChannels>& L,
                      const std::array<double, kNumChannels>& y,
                      std::array<double, kNumChannels>& x) {
    for (int i = m - 1; i >= 0; --i) {
        double sum = y[static_cast<std::size_t>(i)];
        for (int k = i + 1; k < m; ++k) {
            sum -= L[static_cast<std::size_t>(k * m + i)] * x[static_cast<std::size_t>(k)];
        }
        x[static_cast<std::size_t>(i)] = sum / L[static_cast<std::size_t>(i * m + i)];
    }
}

struct GlsCoreFit {
    bool valid{false};
    int nUsed{0};
    double t0Ns{0.0};
    double sigmaT0Ns{0.0};
    double chi2{0.0};
    int ndof{0};
    uint32_t usedMask{0};
    bool usedGls{false};
    std::array<double, kNumChannels> weights{};
};

GlsCoreFit solveGlsSubset(const EventTimingOutput& evt,
                          uint32_t mask,
                          const TimingCovarianceModel& cov) {
    GlsCoreFit out;
    std::array<int, kNumChannels> idx{};
    int m = 0;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((mask & (1u << c)) == 0u) continue;
        const auto& cr = evt.channels[c];
        if (!cr.valid || !std::isfinite(cr.tCalNs) || !std::isfinite(cr.sigmaCalNs) || cr.sigmaCalNs <= 0.0) {
            continue;
        }
        idx[static_cast<std::size_t>(m++)] = c;
        out.usedMask |= (1u << c);
    }
    out.nUsed = m;
    if (m == 0) return out;

    if (m == 1) {
        const int c0 = idx[0];
        const double var0 = TimingCalibrator::computeChannelCovariance(c0, c0, evt, cov);
        out.valid = true;
        out.t0Ns = evt.channels[c0].tCalNs;
        out.sigmaT0Ns = std::sqrt(std::max(1e-12, var0));
        out.chi2 = 0.0;
        out.ndof = 0;
        out.usedGls = !cov.isDiagonal();
        out.weights[static_cast<std::size_t>(c0)] = 1.0;
        return out;
    }

    if (cov.isDiagonal()) {
        double sumW = 0.0;
        double sumWT = 0.0;
        for (int i = 0; i < m; ++i) {
            const int c = idx[static_cast<std::size_t>(i)];
            const double s = evt.channels[c].sigmaCalNs;
            const double w = 1.0 / (s * s);
            sumW += w;
            sumWT += w * evt.channels[c].tCalNs;
        }
        if (!(sumW > 0.0)) return out;
        const double t0 = sumWT / sumW;
        double chi2 = 0.0;
        for (int i = 0; i < m; ++i) {
            const int c = idx[static_cast<std::size_t>(i)];
            const double s = evt.channels[c].sigmaCalNs;
            const double w = 1.0 / (s * s);
            out.weights[static_cast<std::size_t>(c)] = w / sumW;
            const double r = (evt.channels[c].tCalNs - t0) / s;
            chi2 += r * r;
        }
        out.valid = true;
        out.t0Ns = t0;
        out.sigmaT0Ns = 1.0 / std::sqrt(sumW);
        out.chi2 = chi2;
        out.ndof = m - 1;
        out.usedGls = false;
        return out;
    }

    std::array<double, kNumChannels * kNumChannels> C{};
    std::array<double, kNumChannels * kNumChannels> L{};
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            C[static_cast<std::size_t>(i * m + j)] =
                TimingCalibrator::computeChannelCovariance(idx[static_cast<std::size_t>(i)],
                                                           idx[static_cast<std::size_t>(j)],
                                                           evt, cov);
        }
    }

    if (!choleskyDecompose(m, C, L)) {
        // Fallback to diagonal only if degenerate inputs somehow broke SPD
        return solveGlsSubset(evt, mask, TimingCovarianceModel::diagonal());
    }

    std::array<double, kNumChannels> ones{};
    std::array<double, kNumChannels> y1{};
    std::array<double, kNumChannels> u{};
    for (int i = 0; i < m; ++i) ones[static_cast<std::size_t>(i)] = 1.0;
    choleskyForward(m, L, ones, y1);
    choleskyBackward(m, L, y1, u);

    double W = 0.0;
    for (int i = 0; i < m; ++i) W += y1[static_cast<std::size_t>(i)] * y1[static_cast<std::size_t>(i)];
    if (!(W > 0.0) || !std::isfinite(W)) {
        return solveGlsSubset(evt, mask, TimingCovarianceModel::diagonal());
    }

    double t0 = 0.0;
    for (int i = 0; i < m; ++i) {
        const double alpha = u[static_cast<std::size_t>(i)] / W;
        const int c = idx[static_cast<std::size_t>(i)];
        out.weights[static_cast<std::size_t>(c)] = alpha;
        t0 += alpha * evt.channels[c].tCalNs;
    }

    std::array<double, kNumChannels> r{};
    std::array<double, kNumChannels> yr{};
    for (int i = 0; i < m; ++i) {
        r[static_cast<std::size_t>(i)] = evt.channels[idx[static_cast<std::size_t>(i)]].tCalNs - t0;
    }
    choleskyForward(m, L, r, yr);
    double chi2 = 0.0;
    for (int i = 0; i < m; ++i) {
        chi2 += yr[static_cast<std::size_t>(i)] * yr[static_cast<std::size_t>(i)];
    }

    out.valid = true;
    out.t0Ns = t0;
    out.sigmaT0Ns = 1.0 / std::sqrt(W);
    out.chi2 = chi2;
    out.ndof = m - 1;
    out.usedGls = true;
    return out;
}

double computeWeightedDiffVariance(const EventTimingOutput& evt,
                                   uint32_t maskA,
                                   const std::array<double, kNumChannels>& wA,
                                   uint32_t maskB,
                                   const std::array<double, kNumChannels>& wB,
                                   const TimingCovarianceModel& cov) {
    // Exact Var(wA^T t - wB^T t) = wA^T C wA + wB^T C wB - 2 wA^T C wB
    std::array<double, kNumChannels> d{};
    const uint32_t unionMask = maskA | maskB;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((unionMask & (1u << c)) == 0u) continue;
        const double a = ((maskA & (1u << c)) != 0u) ? wA[static_cast<std::size_t>(c)] : 0.0;
        const double b = ((maskB & (1u << c)) != 0u) ? wB[static_cast<std::size_t>(c)] : 0.0;
        d[static_cast<std::size_t>(c)] = a - b;
    }
    double var = 0.0;
    for (int i = 0; i < kNumChannels; ++i) {
        if ((unionMask & (1u << i)) == 0u) continue;
        const double di = d[static_cast<std::size_t>(i)];
        if (di == 0.0) continue;
        for (int j = 0; j < kNumChannels; ++j) {
            if ((unionMask & (1u << j)) == 0u) continue;
            const double dj = d[static_cast<std::size_t>(j)];
            if (dj == 0.0) continue;
            var += di * dj * TimingCalibrator::computeChannelCovariance(i, j, evt, cov);
        }
    }
    return std::max(1e-12, var);
}

void computeSpreads(const EventTimingOutput& evt,
                    uint32_t usedMask,
                    const TimingCovarianceModel& cov,
                    double& maxStationSpreadOut,
                    double& maxChannelSpreadOut) {
    maxStationSpreadOut = 0.0;
    maxChannelSpreadOut = 0.0;
    if (usedMask == 0u) return;

    double minCh = std::numeric_limits<double>::infinity();
    double maxCh = -std::numeric_limits<double>::infinity();
    int nCh = 0;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((usedMask & (1u << c)) == 0u) continue;
        const double t = evt.channels[c].tCalNs;
        if (!std::isfinite(t)) continue;
        minCh = std::min(minCh, t);
        maxCh = std::max(maxCh, t);
        ++nCh;
    }
    if (nCh >= 2) {
        maxChannelSpreadOut = maxCh - minCh;
    }

    const auto& meta = TimingCalibrator::channelMetadata();
    double minSt = std::numeric_limits<double>::infinity();
    double maxSt = -std::numeric_limits<double>::infinity();
    int nSt = 0;
    for (int s = 0; s < kNumStations; ++s) {
        uint32_t stChMask = 0u;
        for (int c = 0; c < kNumChannels; ++c) {
            if ((usedMask & (1u << c)) != 0u && static_cast<int>(meta[c].station) == s) {
                stChMask |= (1u << c);
            }
        }
        if (stChMask == 0u) continue;
        const auto sfit = solveGlsSubset(evt, stChMask, cov);
        if (!sfit.valid) continue;
        minSt = std::min(minSt, sfit.t0Ns);
        maxSt = std::max(maxSt, sfit.t0Ns);
        ++nSt;
    }
    if (nSt >= 2) {
        maxStationSpreadOut = maxSt - minSt;
    }
}

PeriodCommonModeModel defaultPeriodCommonMode(const std::string& period) {
    // Derived from Stage T2 Data-vs-FLUKA CR-Prompt t0_down closure (t2_data_vs_fluka_closure.tsv):
    // sigma_common = sqrt(sigma_data(t0_down)^2 - sigma_fluka_indep(t0_down)^2)
    if (period == "2022" || period == "2023") {
        // Data: mu=-0.1267, sigma=0.3177 ns; FLUKA indep: sigma=0.1115 ns -> sigma_common=0.2975 ns
        return PeriodCommonModeModel{-0.1267, 0.2975, 0.0};
    }
    if (period == "2024_preCaloNu" || period == "2024_CaloNu" || period == "2024_postCaloNu") {
        // Data: mu=-0.1646, sigma=0.3372 ns; FLUKA indep: sigma=0.1167 ns -> sigma_common=0.3164 ns
        return PeriodCommonModeModel{-0.1646, 0.3164, 0.0};
    }
    // 2025 / 2026 default from Run3 2022-2024 aggregate: mu=-0.1620, sigma=0.3359 vs 0.1162 -> 0.3152 ns
    return PeriodCommonModeModel{-0.1620, 0.3152, 0.0};
}

} // namespace

const std::array<ChannelMeta, kNumChannels>& TimingCalibrator::channelMetadata() {
    static const std::array<ChannelMeta, kNumChannels> kMeta = {{
        {TimingChannel::VetoNu0,    "VetoNu0",    -3.123, 63.3,  0.53, TimingStation::VetoNu,    0,  false, false},
        {TimingChannel::VetoNu1,    "VetoNu1",    -3.102, 64.1,  0.54, TimingStation::VetoNu,    1,  false, false},
        {TimingChannel::Veto10,     "Veto10",     -1.790, 61.2,  0.23, TimingStation::Veto1,     2,  true,  false},
        {TimingChannel::Veto11,     "Veto11",     -1.770, 59.0,  0.23, TimingStation::Veto1,     3,  true,  false},
        {TimingChannel::Veto20,     "Veto20",     -1.620, 59.2,  0.23, TimingStation::Veto2,     4,  true,  false},
        {TimingChannel::Veto21,     "Veto21",     -1.599, 57.0,  0.24, TimingStation::Veto2,     5,  true,  false},
        {TimingChannel::Timing01,   "Timing01",   -0.022, 35.0,  0.35, TimingStation::Timing,    6,  true,  false},
        {TimingChannel::Timing23,   "Timing23",   -0.037, 35.0,  0.35, TimingStation::Timing,    7,  true,  false},
        {TimingChannel::Preshower0, "Preshower0",  2.583, 3.50,  0.28, TimingStation::Preshower, 8,  false, true},
        {TimingChannel::Preshower1, "Preshower1",  2.658, 3.12,  0.28, TimingStation::Preshower, 9,  false, true},
        {TimingChannel::Preshower2, "Preshower2",  2.583, 0.90,  0.30, TimingStation::Preshower, 8,  false, true},
        {TimingChannel::Preshower3, "Preshower3",  2.658, 0.60,  0.32, TimingStation::Preshower, 9,  false, true},
        {TimingChannel::Muon0,      "Muon0",       3.825, 35.0,  0.35, TimingStation::Muon,      10, false, true},
        {TimingChannel::Muon1,      "Muon1",       4.005, 35.0,  0.35, TimingStation::Muon,      11, false, true},
    }};
    return kMeta;
}

TimingStation TimingCalibrator::stationForChannel(int chIdx) {
    if (chIdx < 0 || chIdx >= kNumChannels) return TimingStation::kNumStations;
    return channelMetadata()[static_cast<std::size_t>(chIdx)].station;
}

uint32_t TimingCalibrator::stationMaskFromChannelMask(uint32_t chMask) {
    const auto& meta = channelMetadata();
    uint32_t sm = 0u;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((chMask & (1u << c)) != 0u) {
            sm |= (1u << static_cast<int>(meta[c].station));
        }
    }
    return sm;
}

int TimingCalibrator::countDistinctStations(uint32_t chMask) {
    return __builtin_popcount(stationMaskFromChannelMask(chMask));
}

WaveformValidityReason TimingCalibrator::classifyWaveformStatus(int status) {
    if (status < 0) return WaveformValidityReason::NegativeSentinel;
    const uint32_t u = static_cast<uint32_t>(status);
    if ((u & (static_cast<uint32_t>(WaveformStatusBit::WaveformMissing) |
              static_cast<uint32_t>(WaveformStatusBit::WaveformInvalid))) != 0u) {
        return WaveformValidityReason::MissingOrInvalid;
    }
    if ((u & static_cast<uint32_t>(WaveformStatusBit::ClockInvalid)) != 0u) {
        return WaveformValidityReason::ClockInvalid;
    }
    if ((u & static_cast<uint32_t>(WaveformStatusBit::BaselineFailed)) != 0u) {
        return WaveformValidityReason::BaselineFailed;
    }
    if ((u & static_cast<uint32_t>(WaveformStatusBit::ThresholdFailed)) != 0u) {
        return WaveformValidityReason::ThresholdFailed;
    }
    if ((u & static_cast<uint32_t>(WaveformStatusBit::WaveOverflow)) != 0u) {
        return WaveformValidityReason::WaveOverflow;
    }
    if ((u & (static_cast<uint32_t>(WaveformStatusBit::GFitFailed) |
              static_cast<uint32_t>(WaveformStatusBit::CBFitFailed))) != 0u) {
        return WaveformValidityReason::FitFailed;
    }
    if ((u & static_cast<uint32_t>(WaveformStatusBit::Secondary)) != 0u) {
        return WaveformValidityReason::SecondaryPulse;
    }
    if ((u & ~kWaveformKnownBitsMask) != 0u) {
        return WaveformValidityReason::UnknownFlag;
    }
    return WaveformValidityReason::Ok;
}

const char* TimingCalibrator::waveformValidityReasonName(WaveformValidityReason reason) {
    switch (reason) {
        case WaveformValidityReason::Ok:               return "Ok";
        case WaveformValidityReason::NegativeSentinel: return "NegativeSentinel";
        case WaveformValidityReason::MissingOrInvalid: return "MissingOrInvalid";
        case WaveformValidityReason::ClockInvalid:     return "ClockInvalid";
        case WaveformValidityReason::BaselineFailed:   return "BaselineFailed";
        case WaveformValidityReason::ThresholdFailed:  return "ThresholdFailed";
        case WaveformValidityReason::WaveOverflow:     return "WaveOverflow";
        case WaveformValidityReason::FitFailed:        return "FitFailed";
        case WaveformValidityReason::SecondaryPulse:   return "SecondaryPulse";
        case WaveformValidityReason::UnknownFlag:      return "UnknownFlag";
    }
    return "UnknownFlag";
}

std::string TimingCalibrator::periodForDataRun(int run) {
    if (run < kRunBoundary2022_2023) return "2022";
    if (run < kRunBoundary2023_2024) return "2023";
    if (run < kRunCaloNuStart)       return "2024_preCaloNu";
    if (run <= kRunCaloNuEnd)        return "2024_CaloNu";
    if (run < kRunBoundary2024_2025) return "2024_postCaloNu";
    if (run < kRunBoundary2025_2026) return "2025";
    return "2026";
}

std::string TimingCalibrator::mcFamilyForRun(int run) {
    if ((run >= 200080 && run <= 200090) || (run >= 200104 && run <= 200115)) {
        return "genie_2022_2023";
    }
    if ((run >= 200091 && run <= 200101) || (run >= 200160 && run <= 200171)) {
        return "genie_2024_noCaloNu";
    }
    if ((run >= 200137 && run <= 200147) || (run >= 200172 && run <= 200183)) {
        return "genie_2024_CaloNu";
    }
    if (run >= 200200 && run <= 200299) {
        return "genie_2025";
    }
    if (run >= 200300 && run <= 200399) {
        return "genie_2026";
    }
    if (run >= 210000 && run <= 210007) {
        return "fluka_mc22_s0010";
    }
    if (run == 210008 || run == 210009) {
        return "fluka_mc22_s0012";
    }
    if (run >= 210010 && run < 210100) {
        return "fluka_mc24";
    }
    if (run >= 210100 && run < 210200) {
        return "fluka_mc25";
    }
    if (run >= 210200) {
        return "fluka_mc26";
    }
    return "genie_2024_noCaloNu";
}

McTargetPeriodInfo TimingCalibrator::targetDataPeriodInfoForMC(
    int run,
    int64_t eventID,
    McTargetEraPolicy policy) {

    const std::string fam = mcFamilyForRun(run);
    if (fam == "genie_2024_CaloNu") {
        return {"2024_CaloNu", false, "matched_geometry"};
    }
    if (fam == "genie_2025" || fam == "fluka_mc25") {
        return {"2025", false, "matched_mc25_upgrade"};
    }
    if (fam == "genie_2026" || fam == "fluka_mc26") {
        return {"2026", false, "matched_mc26_upgrade"};
    }

    const uint64_t h = splitmix64(
        static_cast<uint64_t>(run) * 0x9e3779b97f4a7c15ULL ^
        static_cast<uint64_t>(eventID) ^
        0xa0761d6478bd642fULL);
    const double u = u64ToUniform01(h);

    if (fam == "genie_2024_noCaloNu" || fam == "fluka_mc24") {
        // Exact timing-valid manifest luminosities (fb^-1):
        // 2024_preCaloNu = 38.743464, 2024_postCaloNu = 11.353521,
        // 2025 (excl empty runs 20009/20270) = 117.785763, 2026 = 31.898091
        if (policy == McTargetEraPolicy::Explicit2025_2026Bridge) {
            constexpr double l24Pre = 38.743464;
            constexpr double l24Post = 11.353521;
            constexpr double l25 = 117.785763;
            constexpr double l26 = 31.898091;
            constexpr double lTot = l24Pre + l24Post + l25 + l26;
            const double p1 = l24Pre / lTot;
            const double p2 = (l24Pre + l24Post) / lTot;
            const double p3 = (l24Pre + l24Post + l25) / lTot;
            if (u < p1) return {"2024_preCaloNu", false, "matched_geometry"};
            if (u < p2) return {"2024_postCaloNu", false, "matched_geometry"};
            if (u < p3) return {"2025", true, "explicit_mc24_to_2025_bridge"};
            return {"2026", true, "explicit_mc24_to_2026_bridge"};
        }
        // MatchedGeometryOnly: never silently extrapolate mc24 into 2025/2026 upgrade era
        constexpr double fracPre = 38.743464 / (38.743464 + 11.353521);
        return {(u < fracPre) ? "2024_preCaloNu" : "2024_postCaloNu", false, "matched_geometry"};
    }

    // 2022-2023 geometry (2022: 36.346986 fb^-1 vs 2023: 29.698153 fb^-1)
    constexpr double frac22 = 36.346986 / (36.346986 + 29.698153);
    return {(u < frac22) ? "2022" : "2023", false, "matched_geometry"};
}

std::string TimingCalibrator::targetDataPeriodForMC(int run, int64_t eventID) {
    return targetDataPeriodInfoForMC(run, eventID, McTargetEraPolicy::MatchedGeometryOnly).period;
}

double TimingCalibrator::wrap25(double dtNs) {
    return dtNs - kBunchSpacingNs * std::round(dtNs / kBunchSpacingNs);
}

RawChannelInput TimingCalibrator::combineTimingPair(
    bool good0, double bcid0, double trig0, double loc0, double qRaw0, double width0,
    bool good1, double bcid1, double trig1, double loc1, double qRaw1, double width1,
    double xMm, double yMm, bool validPos,
    bool isDig2) {

    RawChannelInput out;
    out.xMm = xMm;
    out.yMm = yMm;
    out.validPos = validPos;
    out.isDigitizer2 = isDig2;
    out.present = good0 && good1;
    if (!out.present) return out;
    if (!std::isfinite(bcid0) || !std::isfinite(bcid1) ||
        !std::isfinite(trig0) || !std::isfinite(trig1) ||
        !std::isfinite(qRaw0) || !std::isfinite(qRaw1)) {
        return out;
    }

    const double deltaBA = wrap25(bcid1 - bcid0);
    if (std::abs(deltaBA) > 8.5 || std::abs(trig1 - trig0) > 10.0) {
        return out;
    }

    double avgBcid = std::fmod(bcid0 + 0.5 * deltaBA + 10.0 * kBunchSpacingNs, kBunchSpacingNs);
    if (avgBcid < 0.0) avgBcid += kBunchSpacingNs;

    out.goodStatus = true;
    out.bcidTime = avgBcid;
    out.triggerTime = 0.5 * (trig0 + trig1);
    out.localTime = 0.5 * (loc0 + loc1);
    out.rawCharge = qRaw0 + qRaw1;
    out.width = 0.5 * (width0 + width1);
    return out;
}

RawChannelInput TimingCalibrator::combineTimingPairMC(
    bool good0, double loc0, double qRaw0, double width0,
    bool good1, double loc1, double qRaw1, double width1,
    double xMm, double yMm, bool validPos) {

    RawChannelInput out;
    out.xMm = xMm;
    out.yMm = yMm;
    out.validPos = validPos;
    out.present = good0 && good1;
    if (!out.present) return out;
    if (!std::isfinite(loc0) || !std::isfinite(loc1) ||
        loc0 <= 100.0 || loc1 <= 100.0 ||
        !std::isfinite(qRaw0) || !std::isfinite(qRaw1)) {
        return out;
    }
    if (std::abs(loc1 - loc0) > 10.0) {
        return out;
    }

    out.goodStatus = true;
    out.localTime = 0.5 * (loc0 + loc1);
    out.rawCharge = qRaw0 + qRaw1;
    out.width = 0.5 * (width0 + width1);
    return out;
}

void TimingCalibrator::loadFromDirectory(const std::string& calibDir) {
    namespace fs = std::filesystem;
    const fs::path dir(calibDir);
    const fs::path offsetsPath = dir / "ref_offsets_run3.json";
    const fs::path tofPath = dir / "tof_maps_run3.json";
    const fs::path mcPath = dir / "mc_timing_calib.json";
    if (fs::exists(offsetsPath)) {
        loadOffsetsJson(offsetsPath.string());
    } else {
        throw std::runtime_error("TimingCalibrator: missing " + offsetsPath.string());
    }
    if (fs::exists(tofPath)) {
        loadTofMapsJson(tofPath.string());
    }
    if (fs::exists(mcPath)) {
        loadMcCalibJson(mcPath.string());
    }
}

void TimingCalibrator::loadOffsetsJson(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("TimingCalibrator: could not open offsets file " + path);
    }
    const json root = json::parse(ifs);
    const auto& runsNode = root.at("runs");
    const auto& meta = channelMetadata();

    m_runOffsets.clear();
    for (auto it = runsNode.begin(); it != runsNode.end(); ++it) {
        const int run = std::stoi(it.key());
        const json& rObj = it.value();
        RunOffsets ro;
        ro.run = run;
        ro.period = rObj.value("period", periodForDataRun(run));

        const json& chs = rObj.at("channels");
        for (int c = 0; c < kNumChannels; ++c) {
            const char* cname = meta[c].name;
            if (!chs.contains(cname)) continue;
            const json& cObj = chs.at(cname);
            if (cObj.contains("t_ref_bcid") && !cObj.at("t_ref_bcid").is_null()) {
                ro.hasBcidRef[c] = true;
                ro.tRefBcid[c] = cObj.at("t_ref_bcid").get<double>();
            }
            if (cObj.contains("t_trig_rel_ref") && !cObj.at("t_trig_rel_ref").is_null()) {
                ro.hasTrigRef[c] = true;
                ro.tTrigRelRef[c] = cObj.at("t_trig_rel_ref").get<double>();
            }
        }
        m_runOffsets.emplace(run, std::move(ro));
    }

    m_excludedRuns.clear();
    if (root.contains("excluded_runs") && root.at("excluded_runs").is_object()) {
        const auto& exclNode = root.at("excluded_runs");
        for (auto it = exclNode.begin(); it != exclNode.end(); ++it) {
            const int run = std::stoi(it.key());
            const json& eObj = it.value();
            ExcludedRunInfo info;
            info.run = run;
            info.period = eObj.value("period", periodForDataRun(run));
            info.reason = eObj.value("reason", std::string("excluded"));
            info.lumiPbInverse = eObj.value("lumi_pb_inverse", 0.0);
            m_excludedRuns.emplace(run, std::move(info));
        }
    }
}

void TimingCalibrator::loadTofMapsJson(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("TimingCalibrator: could not open TOF maps file " + path);
    }
    const json root = json::parse(ifs);
    const auto& periodsNode = root.at("periods");
    const auto& meta = channelMetadata();

    m_periodMaps.clear();
    for (auto it = periodsNode.begin(); it != periodsNode.end(); ++it) {
        const std::string per = it.key();
        const json& pObj = it.value();
        PeriodTofMap pmap;
        pmap.period = per;

        for (int c = 0; c < kNumChannels; ++c) {
            pmap.tBar[c].fill(0.0);
            pmap.sigma2D[c].fill(meta[c].defaultSigmaNs);
            pmap.ampA[c].fill(0.0);
            pmap.powerA[c].fill(0.0);
            pmap.floorC[c].fill(meta[c].defaultSigmaNs);
            pmap.hasPowerLaw[c].fill(false);

            const char* cname = meta[c].name;
            if (!pObj.contains("channels") || !pObj.at("channels").contains(cname)) continue;
            const json& cObj = pObj.at("channels").at(cname);

            const auto& tb = cObj.at("t_bar");
            const auto& sg = cObj.at("sigma_2d");
            const int nCells = kGridN * kGridN;
            for (int k = 0; k < nCells; ++k) {
                pmap.tBar[c][k] = tb.at(k).get<double>();
                pmap.sigma2D[c][k] = sg.at(k).get<double>();
            }
            if (cObj.contains("amp_a") && cObj.contains("power_a") && cObj.contains("floor_c")) {
                const auto& aa = cObj.at("amp_a");
                const auto& pa = cObj.at("power_a");
                const auto& fc = cObj.at("floor_c");
                const auto& hpl = cObj.at("has_power_law");
                for (int k = 0; k < nCells; ++k) {
                    pmap.ampA[c][k] = aa.at(k).get<double>();
                    pmap.powerA[c][k] = pa.at(k).get<double>();
                    pmap.floorC[c][k] = fc.at(k).get<double>();
                    pmap.hasPowerLaw[c][k] = hpl.at(k).get<bool>();
                }
            }
            if (cObj.contains("time_walk_q") && cObj.contains("time_walk_dt")) {
                pmap.timeWalkQ[c] = cObj.at("time_walk_q").get<std::vector<double>>();
                pmap.timeWalkDt[c] = cObj.at("time_walk_dt").get<std::vector<double>>();
            }
        }
        m_periodMaps.emplace(per, std::move(pmap));
    }
}

std::string TimingCalibrator::runExclusionReason(int run) const {
    auto it = m_excludedRuns.find(run);
    return (it != m_excludedRuns.end()) ? it->second.reason : std::string{};
}

const RunOffsets* TimingCalibrator::findRunOffsets(int run) const {
    auto it = m_runOffsets.find(run);
    if (it != m_runOffsets.end()) return &it->second;
    return nullptr;
}

bool TimingCalibrator::getChannelRunOffsets(int run, int chIdx, double& tRefBcidOut, double& tTrigRelOut) const {
    if (chIdx < 0 || chIdx >= kNumChannels) return false;
    const RunOffsets* ro = findRunOffsets(run);
    if (!ro || !ro->hasBcidRef[chIdx] || !ro->hasTrigRef[chIdx]) return false;
    tRefBcidOut = ro->tRefBcid[chIdx];
    tTrigRelOut = ro->tTrigRelRef[chIdx];
    return true;
}

PeriodCommonModeModel TimingCalibrator::periodCommonMode(const std::string& period) const {
    auto it = m_periodCommonMode.find(period);
    if (it != m_periodCommonMode.end()) return it->second;
    return defaultPeriodCommonMode(period);
}

void TimingCalibrator::setPeriodCommonMode(const std::string& period, const PeriodCommonModeModel& model) {
    m_periodCommonMode[period] = model;
}

const PeriodTofMap* TimingCalibrator::findPeriodMap(const std::string& period) const {
    auto it = m_periodMaps.find(period);
    if (it != m_periodMaps.end()) return &it->second;
    return nullptr;
}

const McFamilyModel* TimingCalibrator::findMcFamily(const std::string& family) const {
    auto it = m_mcFamilies.find(family);
    if (it != m_mcFamilies.end()) return &it->second;
    return nullptr;
}

const McRunOverride* TimingCalibrator::findMcRunOverride(int run) const {
    auto it = m_mcRunOverrides.find(run);
    if (it != m_mcRunOverrides.end()) return &it->second;
    return nullptr;
}

void TimingCalibrator::loadMcCalibJson(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("TimingCalibrator: could not open MC timing calib file " + path);
    }
    const json root = json::parse(ifs);
    const auto& meta = channelMetadata();

    m_mcFamilies.clear();
    const auto& famNode = root.at("families");
    for (auto it = famNode.begin(); it != famNode.end(); ++it) {
        McFamilyModel fm;
        fm.name = it.key();
        const json& fObj = it.value();
        if (fObj.contains("channels")) {
            const json& chs = fObj.at("channels");
            for (int c = 0; c < kNumChannels; ++c) {
                const char* cname = meta[c].name;
                if (!chs.contains(cname)) continue;
                const json& cObj = chs.at(cname);
                auto& mc = fm.channels[c];
                if (cObj.contains("t_mc_ref") && !cObj.at("t_mc_ref").is_null()) {
                    mc.valid = true;
                    mc.tMcRefNs = cObj.at("t_mc_ref").get<double>();
                }
                mc.slopeXNsPerMm = cObj.value("slope_x_ns_per_mm", 0.0);
                mc.slopeYNsPerMm = cObj.value("slope_y_ns_per_mm", 0.0);
                mc.ampA = cObj.value("amp_a", 0.0);
                mc.powerA = cObj.value("power_a", 0.5);
                mc.floorC = cObj.value("floor_c", 0.025);
                mc.hasPowerLaw = cObj.value("has_power_law", false);
                if (cObj.contains("time_walk_q") && cObj.contains("time_walk_dt")) {
                    mc.timeWalkQ = cObj.at("time_walk_q").get<std::vector<double>>();
                    mc.timeWalkDt = cObj.at("time_walk_dt").get<std::vector<double>>();
                }
            }
        }
        m_mcFamilies.emplace(fm.name, std::move(fm));
    }

    m_mcRunOverrides.clear();
    if (root.contains("runs")) {
        const auto& runsNode = root.at("runs");
        for (auto it = runsNode.begin(); it != runsNode.end(); ++it) {
            const int run = std::stoi(it.key());
            const json& rObj = it.value();
            McRunOverride ro;
            ro.run = run;
            ro.family = rObj.value("family", mcFamilyForRun(run));
            if (rObj.contains("channels")) {
                const json& chs = rObj.at("channels");
                for (int c = 0; c < kNumChannels; ++c) {
                    const char* cname = meta[c].name;
                    if (!chs.contains(cname)) continue;
                    const json& cObj = chs.at(cname);
                    if (cObj.contains("t_mc_ref") && !cObj.at("t_mc_ref").is_null()) {
                        ro.hasTRef[c] = true;
                        ro.tRefNs[c] = cObj.at("t_mc_ref").get<double>();
                    }
                }
            }
            m_mcRunOverrides.emplace(run, std::move(ro));
        }
    }

    m_periodCommonMode.clear();
    if (root.contains("period_common_mode") && root.at("period_common_mode").is_object()) {
        const auto& cmNode = root.at("period_common_mode");
        for (auto it = cmNode.begin(); it != cmNode.end(); ++it) {
            const json& cObj = it.value();
            PeriodCommonModeModel cm;
            cm.muCommonNs = cObj.value("mu_common_ns", 0.0);
            cm.sigmaCommonNs = cObj.value("sigma_common_ns", 0.315);
            cm.rhoStationSmear = std::clamp(cObj.value("rho_station_smear", 0.0), 0.0, 0.90);
            m_periodCommonMode.emplace(it.key(), cm);
        }
    }
}

int TimingCalibrator::gridIndex(double xMm, double yMm) {
    int ix = static_cast<int>(std::floor((xMm - kGridMinMm) / kGridStepMm));
    int iy = static_cast<int>(std::floor((yMm - kGridMinMm) / kGridStepMm));
    ix = std::clamp(ix, 0, kGridN - 1);
    iy = std::clamp(iy, 0, kGridN - 1);
    return ix * kGridN + iy;
}

double TimingCalibrator::evalTimeWalk(const PeriodTofMap& pmap, int chIdx, double qRawPC) {
    return evalPiecewiseLinear(pmap.timeWalkQ[chIdx], pmap.timeWalkDt[chIdx], qRawPC);
}

double TimingCalibrator::evalMcTimeWalk(const McChannelCalib& mc, double qRawPC) {
    return evalPiecewiseLinear(mc.timeWalkQ, mc.timeWalkDt, qRawPC);
}

double TimingCalibrator::evalMcSigma(const McChannelCalib& mc, double qRawPC) {
    if (!mc.hasPowerLaw || qRawPC <= 1.0 || !std::isfinite(qRawPC)) {
        return std::max(0.015, mc.floorC);
    }
    const double pl = mc.ampA * std::pow(qRawPC, -mc.powerA);
    const double sig = std::sqrt(pl * pl + mc.floorC * mc.floorC);
    return std::isfinite(sig) ? std::max(0.015, sig) : std::max(0.015, mc.floorC);
}

void TimingCalibrator::lookupPoint(
    const std::string& period,
    int chIdx,
    double xMm,
    double yMm,
    double qRawPC,
    double& tBarOut,
    double& timeWalkOut,
    double& sigmaOut) const {

    const auto& meta = channelMetadata();
    tBarOut = 0.0;
    timeWalkOut = 0.0;
    sigmaOut = meta[chIdx].defaultSigmaNs;

    const PeriodTofMap* pmap = findPeriodMap(period);
    if (!pmap) return;

    const int cell = gridIndex(xMm, yMm);
    tBarOut = pmap->tBar[chIdx][cell];
    timeWalkOut = evalTimeWalk(*pmap, chIdx, qRawPC);
    const bool isVetoNu = (chIdx == static_cast<int>(TimingChannel::VetoNu0) ||
                           chIdx == static_cast<int>(TimingChannel::VetoNu1));
    if (pmap->hasPowerLaw[chIdx][cell] && qRawPC > 1.0 && std::isfinite(qRawPC)) {
        const double pl = pmap->ampA[chIdx][cell] * std::pow(qRawPC, -pmap->powerA[chIdx][cell]);
        const double fl = pmap->floorC[chIdx][cell];
        sigmaOut = std::sqrt(pl * pl + fl * fl);
    } else {
        sigmaOut = pmap->sigma2D[chIdx][cell];
    }
    if (isVetoNu && std::isfinite(pmap->sigma2D[chIdx][cell])) {
        // Guard high-Q Landau extrapolation against collapsing below PMT transit-time floor (~0.82 * sigma_2d)
        sigmaOut = std::max(sigmaOut, 0.82 * pmap->sigma2D[chIdx][cell]);
    }
    if (!std::isfinite(sigmaOut) || sigmaOut < 0.05) {
        sigmaOut = meta[chIdx].defaultSigmaNs;
    }
}

EventTimingOutput TimingCalibrator::calibrateDataEvent(
    int run,
    const std::array<RawChannelInput, kNumChannels>& inputs,
    bool applyTofMap,
    bool allowSubMipVetoNu) const {

    EventTimingOutput out;
    const RunOffsets* ro = findRunOffsets(run);
    if (!ro) return out;
    out.resolvedTargetPeriod = ro->period;
    const auto& meta = channelMetadata();

    std::array<bool, kNumChannels> eligibleForStep1{};
    std::array<bool, kNumChannels> eligibleForAnchor{};
    std::array<bool, kNumChannels> aboveMipArr{};
    std::array<double, kNumChannels> tTrigRel{};

    for (int c = 0; c < kNumChannels; ++c) {
        const auto& in = inputs[c];
        out.channels[c].isDigitizer2 = in.isDigitizer2 || isDigitizer2Status(in.rawStatus);
        if (!in.present || !in.goodStatus) continue;
        if (in.rawStatus != 0 && !isGoodTimingWaveformStatus(in.rawStatus)) continue;
        if (!ro->hasBcidRef[c] || !ro->hasTrigRef[c]) continue;
        if (!std::isfinite(in.bcidTime) || !std::isfinite(in.triggerTime) || !std::isfinite(in.rawCharge)) continue;
        const bool isVetoNu = (c == static_cast<int>(TimingChannel::VetoNu0) || c == static_cast<int>(TimingChannel::VetoNu1));
        const bool aboveMip = (in.rawCharge > meta[c].mipThresholdPC);
        const double minQ = (isVetoNu && allowSubMipVetoNu) ? 10.0 : meta[c].mipThresholdPC;
        if (in.rawCharge <= minQ) continue;

        eligibleForStep1[c] = true;
        eligibleForAnchor[c] = aboveMip && !isVetoNu;
        aboveMipArr[c] = aboveMip;
        out.channels[c].t1Ns = wrap25(in.bcidTime - ro->tRefBcid[c]);
        tTrigRel[c] = in.triggerTime - ro->tTrigRelRef[c];
    }

    // Multi-station trigger consensus across eligible above-MIP downstream stations
    std::vector<double> stationTrigMedians;
    stationTrigMedians.reserve(kNumStations);
    std::vector<double> dig1Trigs;
    std::vector<double> dig2Trigs;
    for (int s = 1; s < kNumStations; ++s) {
        std::vector<double> stVals;
        for (int c = 2; c < kNumChannels; ++c) {
            if (!eligibleForAnchor[c] || static_cast<int>(meta[c].station) != s) continue;
            stVals.push_back(tTrigRel[c]);
            if (out.channels[c].isDigitizer2) dig2Trigs.push_back(tTrigRel[c]);
            else                              dig1Trigs.push_back(tTrigRel[c]);
        }
        if (!stVals.empty()) {
            stationTrigMedians.push_back(computeMedian(stVals));
        }
    }

    out.nEligibleDownStations = static_cast<int>(stationTrigMedians.size());
    double stationMedianTrig = 0.0;
    if (!stationTrigMedians.empty()) {
        std::sort(stationTrigMedians.begin(), stationTrigMedians.end());
        out.maxDownstreamTrigSpreadNs = stationTrigMedians.back() - stationTrigMedians.front();
        stationMedianTrig = computeMedian(stationTrigMedians);
        if (out.nEligibleDownStations >= 2 && out.maxDownstreamTrigSpreadNs > kMaxAnchorStationMismatchNs) {
            out.unwrapInterStationAnomaly = true;
            if (std::abs(out.maxDownstreamTrigSpreadNs - 16.0) < 2.5) {
                out.hasSuspect16NsShift = true;
            }
        }
    }

    if (!dig1Trigs.empty() && !dig2Trigs.empty()) {
        out.dig2MinusDig1TrigNs = computeMedian(dig2Trigs) - computeMedian(dig1Trigs);
        if (std::abs(out.dig2MinusDig1TrigNs) > kMaxDig2ShiftNs) {
            out.dig2ShiftAnomaly = true;
            if (std::abs(std::abs(out.dig2MinusDig1TrigNs) - 16.0) < 2.5) {
                out.hasSuspect16NsShift = true;
            }
        }
    }

    int anc = selectAnchorChannel(eligibleForAnchor, inputs);
    if (anc < 0) return out;

    // If >=3 downstream stations are present and the nominal anchor disagrees with station consensus
    // (e.g. anchor suffered a +-16 ns or +-25 ns slip), reassign anchor to consensus subset.
    if (out.nEligibleDownStations >= 3 && std::abs(tTrigRel[anc] - stationMedianTrig) > kMaxAnchorStationMismatchNs) {
        std::array<bool, kNumChannels> consensusEligible{};
        for (int c = 2; c < kNumChannels; ++c) {
            if (eligibleForAnchor[c] && std::abs(tTrigRel[c] - stationMedianTrig) <= kMaxAnchorStationMismatchNs) {
                consensusEligible[c] = true;
            }
        }
        const int newAnc = selectAnchorChannel(consensusEligible, inputs);
        if (newAnc >= 0 && newAnc != anc) {
            anc = newAnc;
            out.anchorReassigned = true;
        }
    }

    out.anchorChannel = anc;
    if (std::abs(out.channels[anc].t1Ns) > kMaxAnchorStationMismatchNs) {
        out.anchorBcidPhaseAnomaly = true;
        // wrap25(+-16 ns) = -+9 ns -> global +-16 ns shift lands at |t1_anc| ~ 9 ns
        if (std::abs(std::abs(out.channels[anc].t1Ns) - 9.0) < 2.5) {
            out.hasSuspect16NsShift = true;
        }
    }

    const std::string& period = ro->period;
    for (int c = 0; c < kNumChannels; ++c) {
        if (!eligibleForStep1[c]) continue;
        auto& cres = out.channels[c];
        const double dTrig = tTrigRel[c] - tTrigRel[anc];
        const double dt = wrap25(cres.t1Ns - out.channels[anc].t1Ns);
        const long long nShift = std::llround((dTrig - dt) / kBunchSpacingNs);
        const double rUnwrap = std::abs(dTrig - (dt + kBunchSpacingNs * static_cast<double>(nShift)));
        cres.rUnwrapNs = rUnwrap;
        cres.nBunchShift = static_cast<int>(nShift);
        cres.dTrigAnchorNs = dTrig;
        cres.near16NsShift = (std::abs(std::abs(dTrig) - 16.0) < 2.5);
        cres.t2Ns = out.channels[anc].t1Ns + dt + kBunchSpacingNs * static_cast<double>(nShift);

        const bool isDownstream = (c >= 2);
        if (isDownstream && out.nEligibleDownStations >= 2 &&
            std::abs(tTrigRel[c] - stationMedianTrig) > kMaxAnchorStationMismatchNs) {
            cres.stationUnwrapAnomaly = true;
        }
        if (cres.near16NsShift && (isDownstream || cres.isDigitizer2)) {
            out.hasSuspect16NsShift = true;
        }

        if (rUnwrap > kMaxUnwrapResidualNs || !std::isfinite(cres.t2Ns)) {
            cres.unwrapFailed = true;
            cres.valid = false;
            continue;
        }

        cres.valid = true;
        cres.aboveMip = aboveMipArr[c];
        if (applyTofMap && inputs[c].validPos) {
            double tBar = 0.0, tw = 0.0, sig = meta[c].defaultSigmaNs;
            lookupPoint(period, c, inputs[c].xMm, inputs[c].yMm, inputs[c].rawCharge, tBar, tw, sig);
            cres.tCalNs = cres.t2Ns - tBar - tw;
            cres.sigmaCalNs = sig;
        } else {
            cres.tCalNs = cres.t2Ns;
            cres.sigmaCalNs = meta[c].defaultSigmaNs;
        }
    }
    return out;
}

EventTimingOutput TimingCalibrator::calibrateMCEvent(
    int run,
    int64_t eventID,
    const std::array<RawChannelInput, kNumChannels>& inputs,
    bool applySmearing,
    bool allowSubMipVetoNu,
    McTargetEraPolicy eraPolicy,
    bool applyCommonModeSmearing) const {

    EventTimingOutput out;
    const McRunOverride* rOv = findMcRunOverride(run);
    const std::string famName = (rOv && !rOv->family.empty()) ? rOv->family : mcFamilyForRun(run);
    const McFamilyModel* fm = findMcFamily(famName);
    if (!fm) fm = findMcFamily("genie_2024_noCaloNu");
    if (!fm) fm = findMcFamily("fluka_mc24");
    if (!fm) return out;

    const auto& meta = channelMetadata();
    const McTargetPeriodInfo targetInfo = targetDataPeriodInfoForMC(run, eventID, eraPolicy);
    const std::string& targetPeriod = targetInfo.period;
    out.resolvedTargetPeriod = targetPeriod;
    out.isUpgradeEraExtrapolated = targetInfo.isUpgradeEraExtrapolated;

    // Hierarchical common-mode + station-correlated + per-channel MC smearing
    PeriodCommonModeModel cm{0.0, 0.0, 0.0};
    double deltaCommonNs = 0.0;
    std::array<double, kNumStations> zStation{};
    if (applySmearing && applyCommonModeSmearing) {
        cm = periodCommonMode(targetPeriod);
        deltaCommonNs = cm.muCommonNs + deterministicNormal(run, eventID, 200, cm.sigmaCommonNs);
        if (cm.rhoStationSmear > 0.0) {
            for (int s = 0; s < kNumStations; ++s) {
                zStation[static_cast<std::size_t>(s)] = deterministicNormal(run, eventID, 100 + s, 1.0);
            }
        }
    }

    std::array<bool, kNumChannels> validAboveMip{};
    for (int c = 0; c < kNumChannels; ++c) {
        const auto& in = inputs[c];
        out.channels[c].isDigitizer2 = in.isDigitizer2 || isDigitizer2Status(in.rawStatus);
        if (!in.present || !in.goodStatus) continue;
        if (in.rawStatus != 0 && !isGoodTimingWaveformStatus(in.rawStatus)) continue;
        if (!std::isfinite(in.localTime) || in.localTime <= 100.0 || !std::isfinite(in.rawCharge)) continue;
        const auto& mc = fm->channels[c];
        const bool hasOverrideRef = (rOv && rOv->hasTRef[c]);
        if (!mc.valid && !hasOverrideRef) continue;

        const bool isVetoNu = (c == static_cast<int>(TimingChannel::VetoNu0) || c == static_cast<int>(TimingChannel::VetoNu1));
        const bool aboveMip = (in.rawCharge > meta[c].mipThresholdPC);
        const double minQ = (isVetoNu && allowSubMipVetoNu) ? 10.0 : meta[c].mipThresholdPC;
        if (in.rawCharge <= minQ) continue;

        const double tRef = hasOverrideRef ? rOv->tRefNs[c] : mc.tMcRefNs;
        const double slopeTerm = in.validPos ? (mc.slopeXNsPerMm * in.xMm + mc.slopeYNsPerMm * in.yMm) : 0.0;
        const double twMc = evalMcTimeWalk(mc, in.rawCharge);
        const double t0Mc = in.localTime - tRef - slopeTerm - twMc;
        if (!std::isfinite(t0Mc)) continue;

        const double sigmaMc = evalMcSigma(mc, in.rawCharge);
        double tBarDummy = 0.0, twDummy = 0.0, sigmaData = meta[c].defaultSigmaNs;
        const double xEff = in.validPos ? in.xMm : 0.0;
        const double yEff = in.validPos ? in.yMm : 0.0;
        lookupPoint(targetPeriod, c, xEff, yEff, in.rawCharge, tBarDummy, twDummy, sigmaData);
        const double sigmaSmear = std::sqrt(std::max(0.0, sigmaData * sigmaData - sigmaMc * sigmaMc));

        double tCal = t0Mc;
        if (applySmearing) {
            const double rhoSt = std::clamp(cm.rhoStationSmear, 0.0, 0.90);
            const double sigStat = std::sqrt(rhoSt) * sigmaSmear;
            const double sigIndep = std::sqrt(std::max(0.0, 1.0 - rhoSt)) * sigmaSmear;
            const int stIdx = static_cast<int>(meta[c].station);
            const double deltaStat = (sigStat > 0.0) ? (zStation[static_cast<std::size_t>(stIdx)] * sigStat) : 0.0;
            const double deltaIndep = deterministicNormal(run, eventID, c, sigIndep);
            tCal = t0Mc + deltaCommonNs + deltaStat + deltaIndep;
        }

        auto& cres = out.channels[c];
        cres.valid = true;
        cres.unwrapFailed = false;
        cres.aboveMip = aboveMip;
        cres.t2Ns = t0Mc;
        cres.t1Ns = sigmaSmear;
        cres.rUnwrapNs = 0.0;
        cres.tCalNs = tCal;
        cres.sigmaCalNs = applySmearing ? sigmaData : sigmaMc;
        validAboveMip[c] = aboveMip && !isVetoNu;
    }

    out.anchorChannel = selectAnchorChannel(validAboveMip, inputs);
    return out;
}

RegionCalibResult TimingCalibrator::calibrateCircularRegion(
    const std::string& period,
    int chIdx,
    double t2Ns,
    double qRawPC,
    double xCenterMm,
    double yCenterMm,
    double radiusMm) const {

    RegionCalibResult res;
    if (!std::isfinite(t2Ns) || !std::isfinite(xCenterMm) || !std::isfinite(yCenterMm) || radiusMm <= 0.0) {
        return res;
    }
    const PeriodTofMap* pmap = findPeriodMap(period);
    if (!pmap) return res;

    // 25x25 sub-cell quadrature over each 25x25 mm calibration bin overlapping the disk
    constexpr int kSubN = 5;
    const double subStep = kGridStepMm / kSubN;
    const double r2 = radiusMm * radiusMm;

    std::vector<double> binAreas(kGridN * kGridN, 0.0);
    double totalArea = 0.0;

    for (int ix = 0; ix < kGridN; ++ix) {
        const double bx0 = kGridMinMm + ix * kGridStepMm;
        const double bx1 = bx0 + kGridStepMm;
        if (bx1 < xCenterMm - radiusMm || bx0 > xCenterMm + radiusMm) continue;
        for (int iy = 0; iy < kGridN; ++iy) {
            const double by0 = kGridMinMm + iy * kGridStepMm;
            const double by1 = by0 + kGridStepMm;
            if (by1 < yCenterMm - radiusMm || by0 > yCenterMm + radiusMm) continue;

            int insideCount = 0;
            for (int sx = 0; sx < kSubN; ++sx) {
                const double px = bx0 + (sx + 0.5) * subStep;
                const double dx = px - xCenterMm;
                for (int sy = 0; sy < kSubN; ++sy) {
                    const double py = by0 + (sy + 0.5) * subStep;
                    const double dy = py - yCenterMm;
                    if (dx * dx + dy * dy <= r2) {
                        ++insideCount;
                    }
                }
            }
            if (insideCount > 0) {
                const double a = static_cast<double>(insideCount) * subStep * subStep;
                binAreas[ix * kGridN + iy] = a;
                totalArea += a;
            }
        }
    }

    if (totalArea <= 0.0) {
        double tBar = 0.0, tw = 0.0, sig = 0.53;
        lookupPoint(period, chIdx, xCenterMm, yCenterMm, qRawPC, tBar, tw, sig);
        res.valid = true;
        res.tBarEffNs = tBar;
        res.sigmaSpatialNs = 0.0;
        res.tCalNs = t2Ns - tBar - tw;
        res.sigmaCalNs = sig;
        return res;
    }

    const bool isVetoNu = (chIdx == static_cast<int>(TimingChannel::VetoNu0) ||
                           chIdx == static_cast<int>(TimingChannel::VetoNu1));
    double tBarEff = 0.0;
    double sigEff = 0.0;
    for (int k = 0; k < kGridN * kGridN; ++k) {
        if (binAreas[k] <= 0.0) continue;
        const double f = binAreas[k] / totalArea;
        tBarEff += f * pmap->tBar[chIdx][k];
        double sigK = pmap->sigma2D[chIdx][k];
        if (pmap->hasPowerLaw[chIdx][k] && qRawPC > 1.0 && std::isfinite(qRawPC)) {
            const double pl = pmap->ampA[chIdx][k] * std::pow(qRawPC, -pmap->powerA[chIdx][k]);
            const double fl = pmap->floorC[chIdx][k];
            sigK = std::sqrt(pl * pl + fl * fl);
        }
        if (isVetoNu && std::isfinite(pmap->sigma2D[chIdx][k])) {
            sigK = std::max(sigK, 0.82 * pmap->sigma2D[chIdx][k]);
        }
        sigEff += f * sigK;
    }

    double varSpatial = 0.0;
    for (int k = 0; k < kGridN * kGridN; ++k) {
        if (binAreas[k] <= 0.0) continue;
        const double f = binAreas[k] / totalArea;
        const double diff = pmap->tBar[chIdx][k] - tBarEff;
        varSpatial += f * diff * diff;
    }

    const double tw = evalTimeWalk(*pmap, chIdx, qRawPC);
    res.valid = true;
    res.tBarEffNs = tBarEff;
    res.sigmaSpatialNs = std::sqrt(varSpatial);
    res.tCalNs = t2Ns - tBarEff - tw;
    res.sigmaCalNs = std::sqrt(sigEff * sigEff + varSpatial);
    return res;
}

double TimingCalibrator::computeChannelCovariance(
    int chA,
    int chB,
    const EventTimingOutput& evt,
    const TimingCovarianceModel& cov) {

    if (chA < 0 || chA >= kNumChannels || chB < 0 || chB >= kNumChannels) return 0.0;
    const double sA = evt.channels[chA].sigmaCalNs;
    const double sB = evt.channels[chB].sigmaCalNs;
    if (!std::isfinite(sA) || !std::isfinite(sB) || sA <= 0.0 || sB <= 0.0) return 0.0;

    if (cov.isDiagonal()) {
        return (chA == chB) ? (sA * sA) : 0.0;
    }

    const auto& meta = channelMetadata();
    const double rhoSt = std::clamp(cov.rhoSameStation, 0.0, 0.95);
    const double rhoPl = std::clamp(cov.rhoSamePlate, rhoSt, 0.98);

    double c = 0.0;
    // Guaranteed-SPD decomposition:
    // diag((1 - rhoPl) * s_i^2) + station_block(rhoSt * s_i * s_j) + plate_block((rhoPl - rhoSt) * s_i * s_j)
    if (chA == chB) {
        c += (1.0 - rhoPl) * sA * sA;
    }
    if (meta[chA].station == meta[chB].station) {
        c += rhoSt * sA * sB;
    }
    if (meta[chA].plateGroup == meta[chB].plateGroup) {
        c += (rhoPl - rhoSt) * sA * sB;
    }

    // Additive PSD terms: shared digitizer board, Ornstein-Uhlenbeck longitudinal track/shower kernel, global common mode
    if (cov.sigmaSharedBoardNs > 0.0) {
        const int boardA = evt.channels[chA].isDigitizer2 ? 1 : 0;
        const int boardB = evt.channels[chB].isDigitizer2 ? 1 : 0;
        if (boardA == boardB) {
            c += cov.sigmaSharedBoardNs * cov.sigmaSharedBoardNs;
        }
    }
    if (cov.sigmaTrackExtrapNs > 0.0) {
        const double Lz = std::max(0.05, cov.trackCorrLengthM);
        const double dz = std::abs(meta[chA].zMeters - meta[chB].zMeters);
        c += (cov.sigmaTrackExtrapNs * cov.sigmaTrackExtrapNs) * std::exp(-dz / Lz);
    }
    if (cov.sigmaGlobalCommonNs > 0.0) {
        c += cov.sigmaGlobalCommonNs * cov.sigmaGlobalCommonNs;
    }
    return c;
}

double TimingCalibrator::computeDeltaTSigma(
    const EventTimingOutput& evt,
    const DownstreamRefResult& down,
    int targetCh,
    const TimingCovarianceModel& cov) {

    if (!down.valid || targetCh < 0 || targetCh >= kNumChannels) return kNaN;
    if (!evt.channels[targetCh].valid || !(evt.channels[targetCh].sigmaCalNs > 0.0)) return kNaN;

    std::array<double, kNumChannels> wTarget{};
    wTarget[static_cast<std::size_t>(targetCh)] = 1.0;
    const double varDt = computeWeightedDiffVariance(
        evt, (1u << targetCh), wTarget, down.usedMask, down.glsWeights, cov);
    return std::sqrt(varDt);
}

DownstreamRefResult TimingCalibrator::fitDownstreamReference(
    const EventTimingOutput& evt,
    uint32_t allowedMask,
    uint32_t excludeMask,
    const TimingCovarianceModel& cov) {

    DownstreamRefResult res;
    const uint32_t effMask = allowedMask & ~excludeMask;
    const GlsCoreFit core = solveGlsSubset(evt, effMask, cov);
    if (!core.valid) return res;

    res.valid = true;
    res.nUsed = core.nUsed;
    res.t0Ns = core.t0Ns;
    res.sigmaT0Ns = core.sigmaT0Ns;
    res.chi2 = core.chi2;
    res.ndof = core.ndof;
    res.usedMask = core.usedMask;
    res.stationUsedMask = stationMaskFromChannelMask(core.usedMask);
    res.nStationsUsed = __builtin_popcount(res.stationUsedMask);
    res.usedGls = core.usedGls;
    res.glsWeights = core.weights;

    // Untrimmed fields equal self for single-pass fit
    res.nUsedUntrimmed = res.nUsed;
    res.nStationsUntrimmed = res.nStationsUsed;
    res.nTrimmed = 0;
    res.untrimmedMask = res.usedMask;
    res.trimmedMask = 0u;
    res.t0UntrimmedNs = res.t0Ns;
    res.sigmaT0UntrimmedNs = res.sigmaT0Ns;
    res.chi2Untrimmed = res.chi2;
    res.ndofUntrimmed = res.ndof;
    res.trimShiftNs = 0.0;

    computeSpreads(evt, res.usedMask, cov, res.maxStationSpreadNs, res.maxChannelSpreadNs);
    res.maxStationSpreadUntrimmedNs = res.maxStationSpreadNs;

    // Independent Front ({Veto1,Veto2,Timing}) vs Back ({Preshower,Muon}) split-station diagnostic
    const uint32_t frontMask = res.usedMask & frontDownstreamMask();
    const uint32_t backMask = res.usedMask & backDownstreamMask(true);
    const GlsCoreFit frontFit = solveGlsSubset(evt, frontMask, cov);
    const GlsCoreFit backFit = solveGlsSubset(evt, backMask, cov);
    if (frontFit.valid) {
        res.t0FrontNs = frontFit.t0Ns;
        res.sigmaT0FrontNs = frontFit.sigmaT0Ns;
    }
    if (backFit.valid) {
        res.t0BackNs = backFit.t0Ns;
        res.sigmaT0BackNs = backFit.sigmaT0Ns;
    }
    if (frontFit.valid && backFit.valid) {
        res.splitValid = true;
        res.splitDiffNs = frontFit.t0Ns - backFit.t0Ns;
        const double varSplit = computeWeightedDiffVariance(
            evt, frontFit.usedMask, frontFit.weights, backFit.usedMask, backFit.weights, cov);
        res.splitSigmaNs = std::sqrt(varSplit);
        res.splitPull = std::abs(res.splitDiffNs) / res.splitSigmaNs;
    }
    res.splitUntrimmedValid = res.splitValid;
    res.splitDiffUntrimmedNs = res.splitDiffNs;
    res.splitPullUntrimmed = res.splitPull;

    res.passesStationGuard = passesDownstreamRefGuard(res, &evt);
    return res;
}

DownstreamRefResult TimingCalibrator::fitDownstreamReferenceMode(
    const EventTimingOutput& evt,
    DownstreamMode mode,
    double leadYAtTrigMm,
    const std::array<RawChannelInput, kNumChannels>* inputs,
    uint32_t allowedMask,
    uint32_t excludeMask,
    const TimingCovarianceModel& cov) {

    uint32_t effExclude = excludeMask;
    const int iT01 = static_cast<int>(TimingChannel::Timing01);
    const int iT23 = static_cast<int>(TimingChannel::Timing23);
    if (mode != DownstreamMode::AllValid) {
        const bool has01 = evt.channels[iT01].valid && ((allowedMask & (1u << iT01)) != 0u);
        const bool has23 = evt.channels[iT23].valid && ((allowedMask & (1u << iT23)) != 0u);
        if (has01 && has23) {
            if (std::isfinite(leadYAtTrigMm) && leadYAtTrigMm > 20.0) {
                effExclude |= (1u << iT01);
            } else if (std::isfinite(leadYAtTrigMm) && leadYAtTrigMm < -20.0) {
                effExclude |= (1u << iT23);
            } else if (inputs != nullptr) {
                if ((*inputs)[iT23].rawCharge >= (*inputs)[iT01].rawCharge) {
                    effExclude |= (1u << iT01);
                } else {
                    effExclude |= (1u << iT23);
                }
            }
        }
    }

    const DownstreamRefResult untrimmed = fitDownstreamReference(evt, allowedMask, effExclude, cov);
    if (mode != DownstreamMode::Trimmed3Sigma || !untrimmed.valid ||
        untrimmed.nUsed < 3 || untrimmed.nStationsUsed < 2) {
        return untrimmed;
    }

    // Iterative single-worst > 3.5 sigma GLS LOO outlier removal with strict
    // station-independence preservation (NEVER trims below 2 distinct physical stations).
    DownstreamRefResult cur = untrimmed;
    uint32_t trimmedMask = 0u;
    int nTrimmed = 0;

    for (int step = 0; step < 3 && cur.nUsed >= 3; ++step) {
        int worstC = -1;
        double worstPull = 3.5;
        for (int c = 0; c < kNumChannels; ++c) {
            if ((cur.usedMask & (1u << c)) == 0u) continue;
            const uint32_t remMask = cur.usedMask & ~(1u << c);
            // Station-preserving invariant: never collapse multi-station reference to 1 station
            if (countDistinctStations(remMask) < 2) continue;

            const auto loo = fitDownstreamReference(evt, allowedMask, effExclude | (1u << c), cov);
            if (!loo.valid) continue;
            const double sigLoo = computeDeltaTSigma(evt, loo, c, cov);
            if (!(sigLoo > 0.0) || !std::isfinite(sigLoo)) continue;
            const double pull = std::abs(evt.channels[c].tCalNs - loo.t0Ns) / sigLoo;
            if (pull > worstPull) {
                worstPull = pull;
                worstC = c;
            }
        }
        if (worstC < 0) break;
        effExclude |= (1u << worstC);
        trimmedMask |= (1u << worstC);
        ++nTrimmed;
        cur = fitDownstreamReference(evt, allowedMask, effExclude, cov);
    }

    // Preserve full untrimmed diagnostics alongside final trimmed fit
    cur.nUsedUntrimmed = untrimmed.nUsed;
    cur.nStationsUntrimmed = untrimmed.nStationsUsed;
    cur.nTrimmed = nTrimmed;
    cur.untrimmedMask = untrimmed.usedMask;
    cur.trimmedMask = trimmedMask;
    cur.t0UntrimmedNs = untrimmed.t0Ns;
    cur.sigmaT0UntrimmedNs = untrimmed.sigmaT0Ns;
    cur.chi2Untrimmed = untrimmed.chi2;
    cur.ndofUntrimmed = untrimmed.ndof;
    cur.trimShiftNs = cur.t0Ns - untrimmed.t0Ns;
    cur.maxStationSpreadUntrimmedNs = untrimmed.maxStationSpreadNs;
    cur.splitUntrimmedValid = untrimmed.splitValid;
    cur.splitDiffUntrimmedNs = untrimmed.splitDiffNs;
    cur.splitPullUntrimmed = untrimmed.splitPull;
    cur.passesStationGuard = passesDownstreamRefGuard(cur, &evt);
    return cur;
}

PairedDownstreamAB TimingCalibrator::fitDownstreamReferencePairedAB(
    const EventTimingOutput& evt,
    DownstreamMode mode,
    double leadYAtTrigMm,
    const std::array<RawChannelInput, kNumChannels>* inputs,
    uint32_t excludeMask,
    const TimingCovarianceModel& cov) {

    PairedDownstreamAB ab;
    ab.withPS23 = fitDownstreamReferenceMode(
        evt, mode, leadYAtTrigMm, inputs, defaultDownstreamMask(), excludeMask, cov);
    ab.legacyNoPS23 = fitDownstreamReferenceMode(
        evt, mode, leadYAtTrigMm, inputs, legacyNoPreshower23DownstreamMask(), excludeMask, cov);
    ab.bothValid = ab.withPS23.valid && ab.legacyNoPS23.valid;
    ab.deltaNUsed = ab.withPS23.nUsed - ab.legacyNoPS23.nUsed;
    ab.deltaNStations = ab.withPS23.nStationsUsed - ab.legacyNoPS23.nStationsUsed;
    if (ab.bothValid) {
        ab.deltaT0Ns = ab.withPS23.t0Ns - ab.legacyNoPS23.t0Ns;
        ab.deltaSigmaT0Ns = ab.withPS23.sigmaT0Ns - ab.legacyNoPS23.sigmaT0Ns;
    }
    return ab;
}

bool TimingCalibrator::passesDownstreamRefGuard(
    const DownstreamRefResult& down,
    const EventTimingOutput* evt,
    const DownstreamRefGuardConfig& cfg) {

    if (!down.valid) return false;
    if (down.nUsed < cfg.minChannels) return false;
    if (down.nStationsUsed < cfg.minStations) return false;
    if (!std::isfinite(down.t0Ns) || std::abs(down.t0Ns) >= cfg.maxAbsT0Ns) return false;
    if (down.ndof <= 0 || !std::isfinite(down.chi2) ||
        (down.chi2 / static_cast<double>(down.ndof)) >= cfg.maxChi2Ndof) {
        return false;
    }
    if (!std::isfinite(down.maxStationSpreadNs) || down.maxStationSpreadNs > cfg.maxStationSpreadNs) {
        return false;
    }

    if (down.splitValid) {
        if (!std::isfinite(down.splitDiffNs) || std::abs(down.splitDiffNs) > cfg.maxSplitDiffNs) {
            return false;
        }
        if (!std::isfinite(down.splitPull) || down.splitPull > cfg.maxSplitPull) {
            return false;
        }
    } else {
        if (cfg.requireIndependentSplit) return false;
        // Without Front-vs-Back cross-magnet confirmation, require >=3 distinct physical stations
        // so two adjacent same-half coherent channels cannot pass.
        if (down.nStationsUsed < 3) return false;
    }

    if (down.nTrimmed > 0) {
        // Reject aggressive LOO trimming that deleted a discordant independent spectrometer half
        if (cfg.rejectTrimmedSplitCollapse && down.splitUntrimmedValid && !down.splitValid) {
            if (!std::isfinite(down.splitDiffUntrimmedNs) ||
                std::abs(down.splitDiffUntrimmedNs) > cfg.maxSplitDiffNs) {
                return false;
            }
        }
        // Reject heavy trimming (>1/3 of untrimmed channels) or low-multiplicity large trim shifts.
        // High-multiplicity events (>=4 surviving channels, >=3 stations, independent Front+Back
        // confirmation) may cleanly reject an isolated single-channel noise spike without false failure.
        const bool highMultCorroborated =
            (down.nUsed >= 4) && (down.nStationsUsed >= 3) && down.splitValid &&
            (down.nTrimmed * 3 <= down.nUsedUntrimmed);
        if (!highMultCorroborated) {
            if (!std::isfinite(down.trimShiftNs) || std::abs(down.trimShiftNs) > cfg.maxTrimShiftNs) {
                return false;
            }
        }
    }

    if (cfg.rejectEventUnwrapAnomaly && evt != nullptr) {
        if (evt->anchorBcidPhaseAnomaly || evt->unwrapInterStationAnomaly || evt->dig2ShiftAnomaly) {
            return false;
        }
    }
    return true;
}

BackwardHypoResult TimingCalibrator::evaluateBackwardHypothesis(
    const EventTimingOutput& evt,
    const DownstreamRefResult& down,
    bool active0,
    bool active1,
    const TimingCovarianceModel& cov) {

    BackwardHypoResult res;
    res.dtCombNs = kNaN;
    res.zComb = kNaN;
    res.dt10Ns = kNaN;
    res.sigmaDtCombNs = kNaN;
    res.sigmaDt0Ns = kNaN;
    res.sigmaDt1Ns = kNaN;

    const int i0 = static_cast<int>(TimingChannel::VetoNu0);
    const int i1 = static_cast<int>(TimingChannel::VetoNu1);
    const auto& c0 = evt.channels[i0];
    const auto& c1 = evt.channels[i1];
    if (c0.valid && c1.valid && std::isfinite(c0.tCalNs) && std::isfinite(c1.tCalNs)) {
        res.dt10Ns = c1.tCalNs - c0.tCalNs;
    }
    if (down.valid && c0.valid) res.sigmaDt0Ns = computeDeltaTSigma(evt, down, i0, cov);
    if (down.valid && c1.valid) res.sigmaDt1Ns = computeDeltaTSigma(evt, down, i1, cov);

    res.nActiveLayers = (active0 ? 1 : 0) + (active1 ? 1 : 0);
    if (!down.valid || down.sigmaT0Ns <= 0.0 || res.nActiveLayers == 0) {
        return res;
    }

    const bool use0 = active0 && c0.valid && std::isfinite(c0.tCalNs) && c0.sigmaCalNs > 0.0;
    const bool use1 = active1 && c1.valid && std::isfinite(c1.tCalNs) && c1.sigmaCalNs > 0.0;
    res.nValidLayers = (use0 ? 1 : 0) + (use1 ? 1 : 0);
    if (res.nValidLayers == 0) {
        return res;
    }

    uint32_t vnMask = 0u;
    if (use0) vnMask |= (1u << i0);
    if (use1) vnMask |= (1u << i1);
    const GlsCoreFit vnFit = solveGlsSubset(evt, vnMask, cov);
    if (!vnFit.valid) return res;

    const double dtComb = vnFit.t0Ns - down.t0Ns;
    const double varComb = computeWeightedDiffVariance(
        evt, vnFit.usedMask, vnFit.weights, down.usedMask, down.glsWeights, cov);
    const double sigComb = std::sqrt(varComb);
    const double zComb = dtComb / sigComb;

    const double chi2IntV = vnFit.chi2;
    const double chi2Mu = down.chi2 + chi2IntV + zComb * zComb;
    const double chi2NuBack = (dtComb > 0.0) ? (down.chi2 + chi2IntV) : chi2Mu;

    res.valid = true;
    res.dtCombNs = dtComb;
    res.sigmaDtCombNs = sigComb;
    res.zComb = zComb;
    res.chi2Mu = chi2Mu;
    res.chi2NuBack = chi2NuBack;
    res.deltaChi2Back = std::max(0.0, chi2Mu - chi2NuBack);
    return res;
}

DownstreamRefResult TimingCalibrator::fitLeaveOneOutArrival(
    const EventTimingOutput& evt,
    int targetCh,
    uint32_t allowedMask,
    const TimingCovarianceModel& cov) {
    return fitDownstreamReference(evt, allowedMask, (1u << targetCh), cov);
}

SpeedFitResult TimingCalibrator::fitSpeedAndArrival(
    const EventTimingOutput& evt,
    uint32_t allowedMask) {

    SpeedFitResult res;
    const auto& meta = channelMetadata();
    double S = 0.0, Sd = 0.0, St = 0.0, Sdd = 0.0, Sdt = 0.0;
    int nUsed = 0;

    for (int c = 0; c < kNumChannels; ++c) {
        if ((allowedMask & (1u << c)) == 0u) continue;
        const auto& cr = evt.channels[c];
        if (!cr.valid || !cr.aboveMip || !std::isfinite(cr.tCalNs) || !std::isfinite(cr.sigmaCalNs) || cr.sigmaCalNs <= 0.0) continue;
        const double w = 1.0 / (cr.sigmaCalNs * cr.sigmaCalNs);
        const double d = meta[c].zMeters;
        const double t = cr.tCalNs;
        S += w;
        Sd += w * d;
        St += w * t;
        Sdd += w * d * d;
        Sdt += w * d * t;
        ++nUsed;
    }

    if (nUsed < 3 || S <= 0.0) return res;
    const double det = S * Sdd - Sd * Sd;
    if (det <= 1e-12) return res;

    const double t0 = (Sdd * St - Sd * Sdt) / det;
    const double sRel = (S * Sdt - Sd * St) / det;
    const double invC = 1.0 / kSpeedOfLightMPerNs;
    const double invV = sRel + invC;
    const double beta = (invV > 1e-9) ? (invC / invV) : 99.0;
    const double varT0 = Sdd / det;
    const double varS = S / det;

    double chi2 = 0.0;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((allowedMask & (1u << c)) == 0u) continue;
        const auto& cr = evt.channels[c];
        if (!cr.valid || !cr.aboveMip) continue;
        const double pred = t0 + sRel * meta[c].zMeters;
        const double r = (cr.tCalNs - pred) / cr.sigmaCalNs;
        chi2 += r * r;
    }

    res.valid = true;
    res.nUsed = nUsed;
    res.t0Ns = t0;
    res.sigmaT0Ns = std::sqrt(varT0);
    res.sRelNsPerM = sRel;
    res.beta = beta;
    res.sigmaBeta = (invV > 1e-9) ? (beta * beta / invC) * std::sqrt(varS) : 0.0;
    res.chi2 = chi2;
    res.ndof = nUsed - 2;
    return res;
}

double TimingCalibrator::deterministicNormal(int run, int64_t eventID, int chIdx, double sigmaNs) {
    if (sigmaNs <= 0.0 || !std::isfinite(sigmaNs)) return 0.0;
    const uint64_t seedBase =
        splitmix64(static_cast<uint64_t>(run) * 0x9e3779b97f4a7c15ULL ^
                   static_cast<uint64_t>(eventID) ^
                   (static_cast<uint64_t>(chIdx + 17) << 48));
    const double u1 = u64ToUniform01(splitmix64(seedBase));
    const double u2 = u64ToUniform01(splitmix64(seedBase ^ 0x517cc1b727220a95ULL));
    constexpr double kTwoPi = 6.28318530717958647692;
    const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    return z * sigmaNs;
}

} // namespace TimingCalib
