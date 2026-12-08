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

double computeMedianInPlace(double* vals, int n) {
    if (n <= 0) return kNaN;
    if (n == 1) return vals[0];
    if (n == 2) return 0.5 * (vals[0] + vals[1]);
    std::sort(vals, vals + n);
    if ((n & 1) != 0) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

struct OuTableCache {
    bool initialized{false};
    double lz{-1.0};
    double sigTrkSq{-1.0};
    std::array<double, kNumChannels * kNumChannels> table{};
};

inline const std::array<double, kNumChannels * kNumChannels>& getOuTable(
    const TimingCovarianceModel& cov) {
    thread_local OuTableCache cache;
    const double Lz = std::max(0.05, cov.trackCorrLengthM);
    const double sig2 = (cov.sigmaTrackExtrapNs > 0.0)
                            ? (cov.sigmaTrackExtrapNs * cov.sigmaTrackExtrapNs)
                            : 0.0;
    if (!cache.initialized || cache.lz != Lz || cache.sigTrkSq != sig2) {
        if (sig2 > 0.0) {
            const auto& meta = TimingCalibrator::channelMetadata();
            for (int i = 0; i < kNumChannels; ++i) {
                cache.table[static_cast<std::size_t>(i * kNumChannels + i)] = sig2;
                for (int j = i + 1; j < kNumChannels; ++j) {
                    const double dz = std::abs(meta[i].zMeters - meta[j].zMeters);
                    const double v = sig2 * std::exp(-dz / Lz);
                    cache.table[static_cast<std::size_t>(i * kNumChannels + j)] = v;
                    cache.table[static_cast<std::size_t>(j * kNumChannels + i)] = v;
                }
            }
        } else {
            cache.table.fill(0.0);
        }
        cache.lz = Lz;
        cache.sigTrkSq = sig2;
        cache.initialized = true;
    }
    return cache.table;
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

// Compute lower-triangular inverse factor Linv = L^{-1} from lower-triangular Cholesky L.
void computeCholeskyInverseFactor(int m,
                                  const std::array<double, kNumChannels * kNumChannels>& L,
                                  std::array<double, kNumChannels * kNumChannels>& Linv) {
    for (int j = 0; j < m; ++j) {
        const double invDiag = 1.0 / L[static_cast<std::size_t>(j * m + j)];
        Linv[static_cast<std::size_t>(j * m + j)] = invDiag;
        for (int i = j + 1; i < m; ++i) {
            double sum = 0.0;
            for (int k = j; k < i; ++k) {
                sum -= L[static_cast<std::size_t>(i * m + k)] *
                       Linv[static_cast<std::size_t>(k * m + j)];
            }
            Linv[static_cast<std::size_t>(i * m + j)] = sum / L[static_cast<std::size_t>(i * m + i)];
        }
    }
}

// Compute exact cancellation-free diagonal P_aa = (L^{-T} L^{-1})_aa = sum_{k=a}^{m-1} Linv_{ka}^2.
void computePrecisionDiagFromLinv(int m,
                                  const std::array<double, kNumChannels * kNumChannels>& Linv,
                                  std::array<double, kNumChannels>& pDiag) {
    for (int a = 0; a < m; ++a) {
        double sum = 0.0;
        for (int k = a; k < m; ++k) {
            const double v = Linv[static_cast<std::size_t>(k * m + a)];
            sum += v * v;
        }
        pDiag[static_cast<std::size_t>(a)] = sum;
    }
}

// Materialize full symmetric precision matrix P = L^{-T} L^{-1} from Linv = L^{-1}.
void computePrecisionFromLinv(int m,
                              const std::array<double, kNumChannels * kNumChannels>& Linv,
                              std::array<double, kNumChannels * kNumChannels>& P) {
    for (int i = 0; i < m; ++i) {
        for (int j = i; j < m; ++j) {
            double sum = 0.0;
            for (int k = j; k < m; ++k) {
                sum += Linv[static_cast<std::size_t>(k * m + i)] *
                       Linv[static_cast<std::size_t>(k * m + j)];
            }
            P[static_cast<std::size_t>(i * m + j)] = sum;
            P[static_cast<std::size_t>(j * m + i)] = sum;
        }
    }
}

struct GlsCholeskyState {
    double W{0.0};
    std::array<double, kNumChannels> u{}; // P * 1 = L^{-T} L^{-1} 1
    std::array<double, kNumChannels> r{}; // t - t0 * 1
    std::array<double, kNumChannels> g{}; // P * r = L^{-T} L^{-1} r
};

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

GlsCoreFit solveDiagonalSubset(const EventTimingOutput& evt,
                               const std::array<int, kNumChannels>& idx,
                               int m,
                               uint32_t usedMask) {
    GlsCoreFit out;
    out.nUsed = m;
    out.usedMask = usedMask;
    if (m <= 0) return out;
    if (m == 1) {
        const int c0 = idx[0];
        const double s0 = evt.channels[c0].sigmaCalNs;
        out.valid = true;
        out.t0Ns = evt.channels[c0].tCalNs;
        out.sigmaT0Ns = std::sqrt(std::max(1e-12, s0 * s0));
        out.chi2 = 0.0;
        out.ndof = 0;
        out.usedGls = false;
        out.weights[static_cast<std::size_t>(c0)] = 1.0;
        return out;
    }

    double sumW = 0.0;
    double sumWT = 0.0;
    for (int i = 0; i < m; ++i) {
        const int c = idx[static_cast<std::size_t>(i)];
        const double s = evt.channels[c].sigmaCalNs;
        const double w = 1.0 / (s * s);
        sumW += w;
        sumWT += w * evt.channels[c].tCalNs;
    }
    if (!(sumW > 0.0) || !std::isfinite(sumW)) return out;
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

bool solveGlsFromCholeskyFactor(const EventTimingOutput& evt,
                                const std::array<int, kNumChannels>& idx,
                                int m,
                                uint32_t usedMask,
                                const std::array<double, kNumChannels * kNumChannels>& L,
                                GlsCoreFit& out,
                                GlsCholeskyState* stateOut = nullptr) {
    std::array<double, kNumChannels> ones{};
    std::array<double, kNumChannels> y1{};
    std::array<double, kNumChannels> u{};
    for (int i = 0; i < m; ++i) ones[static_cast<std::size_t>(i)] = 1.0;
    choleskyForward(m, L, ones, y1);
    choleskyBackward(m, L, y1, u);

    double W = 0.0;
    for (int i = 0; i < m; ++i) {
        W += y1[static_cast<std::size_t>(i)] * y1[static_cast<std::size_t>(i)];
    }
    if (!(W > 0.0) || !std::isfinite(W)) return false;

    out = GlsCoreFit{};
    out.nUsed = m;
    out.usedMask = usedMask;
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

    if (stateOut != nullptr) {
        stateOut->W = W;
        stateOut->u = u;
        stateOut->r = r;
        choleskyBackward(m, L, yr, stateOut->g);
    }
    return true;
}

GlsCoreFit solveGlsSubsetFromCov(const EventTimingOutput& evt,
                                 uint32_t mask,
                                 const EventCovCache& cache) {
    GlsCoreFit out;
    std::array<int, kNumChannels> idx{};
    int m = 0;
    const uint32_t candMask = mask & cache.validMask;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((candMask & (1u << c)) == 0u) continue;
        const auto& cr = evt.channels[c];
        if (!cr.valid || !std::isfinite(cr.tCalNs)) continue;
        idx[static_cast<std::size_t>(m++)] = c;
        out.usedMask |= (1u << c);
    }
    out.nUsed = m;
    if (m == 0) return out;

    if (m == 1) {
        const int c0 = idx[0];
        const double var0 = cache.at(c0, c0);
        out.valid = true;
        out.t0Ns = evt.channels[c0].tCalNs;
        out.sigmaT0Ns = std::sqrt(std::max(1e-12, var0));
        out.chi2 = 0.0;
        out.ndof = 0;
        out.usedGls = cache.useCov;
        out.weights[static_cast<std::size_t>(c0)] = 1.0;
        return out;
    }

    if (!cache.useCov) {
        return solveDiagonalSubset(evt, idx, m, out.usedMask);
    }

    // Analytic 2x2 GLS (zero Cholesky; cancellation-safe under large global common-mode)
    if (m == 2) {
        const int c0 = idx[0];
        const int c1 = idx[1];
        const double c00 = cache.at(c0, c0);
        const double c01 = cache.at(c0, c1);
        const double c11 = cache.at(c1, c1);
        const double d0 = c00 - c01;
        const double d1 = c11 - c01;
        const double D = d0 + d1;
        const double det = d0 * c11 + c01 * d1;
        if (c00 > 1e-18 && std::isfinite(c00) &&
            std::isfinite(det) && (det / c00) > 1e-18 &&
            D > 0.0 && std::isfinite(D)) {
            const double W = D / det;
            if (W > 0.0 && std::isfinite(W)) {
                const double a0 = d1 / D;
                const double a1 = d0 / D;
                const double t0Val = evt.channels[c0].tCalNs;
                const double t1Val = evt.channels[c1].tCalNs;
                const double dt = t0Val - t1Val;
                out.valid = true;
                out.t0Ns = a0 * t0Val + a1 * t1Val;
                out.sigmaT0Ns = std::sqrt(det / D);
                out.chi2 = (dt * dt) / D;
                out.ndof = 1;
                out.usedGls = true;
                out.weights[static_cast<std::size_t>(c0)] = a0;
                out.weights[static_cast<std::size_t>(c1)] = a1;
                return out;
            }
        }
        return solveDiagonalSubset(evt, idx, m, out.usedMask);
    }

    std::array<double, kNumChannels * kNumChannels> C{};
    std::array<double, kNumChannels * kNumChannels> L{};
    for (int i = 0; i < m; ++i) {
        const int ci = idx[static_cast<std::size_t>(i)];
        C[static_cast<std::size_t>(i * m + i)] = cache.at(ci, ci);
        for (int j = i + 1; j < m; ++j) {
            const int cj = idx[static_cast<std::size_t>(j)];
            const double v = cache.at(ci, cj);
            C[static_cast<std::size_t>(i * m + j)] = v;
            C[static_cast<std::size_t>(j * m + i)] = v;
        }
    }

    if (!choleskyDecompose(m, C, L)) {
        return solveDiagonalSubset(evt, idx, m, out.usedMask);
    }
    if (!solveGlsFromCholeskyFactor(evt, idx, m, out.usedMask, L, out)) {
        return solveDiagonalSubset(evt, idx, m, out.usedMask);
    }
    return out;
}

double computeWeightedDiffVarianceFromCov(uint32_t maskA,
                                          const std::array<double, kNumChannels>& wA,
                                          uint32_t maskB,
                                          const std::array<double, kNumChannels>& wB,
                                          const EventCovCache& cache) {
    std::array<int, kNumChannels> active{};
    std::array<double, kNumChannels> d{};
    int nAct = 0;
    const uint32_t unionMask = (maskA | maskB) & cache.validMask;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((unionMask & (1u << c)) == 0u) continue;
        const double a = ((maskA & (1u << c)) != 0u) ? wA[static_cast<std::size_t>(c)] : 0.0;
        const double b = ((maskB & (1u << c)) != 0u) ? wB[static_cast<std::size_t>(c)] : 0.0;
        const double dc = a - b;
        if (dc != 0.0) {
            active[static_cast<std::size_t>(nAct)] = c;
            d[static_cast<std::size_t>(nAct)] = dc;
            ++nAct;
        }
    }
    double var = 0.0;
    if (!cache.useCov) {
        for (int a = 0; a < nAct; ++a) {
            const double da = d[static_cast<std::size_t>(a)];
            const int ci = active[static_cast<std::size_t>(a)];
            var += da * da * cache.at(ci, ci);
        }
    } else {
        for (int a = 0; a < nAct; ++a) {
            const double da = d[static_cast<std::size_t>(a)];
            const int ci = active[static_cast<std::size_t>(a)];
            var += da * da * cache.at(ci, ci);
            double off = 0.0;
            for (int b = a + 1; b < nAct; ++b) {
                const int cj = active[static_cast<std::size_t>(b)];
                off += d[static_cast<std::size_t>(b)] * cache.at(ci, cj);
            }
            var += 2.0 * da * off;
        }
    }
    return std::max(1e-12, var);
}

void computeSpreadsFromCov(const EventTimingOutput& evt,
                           uint32_t usedMask,
                           const EventCovCache& cache,
                           double& maxStationSpreadOut,
                           double& maxChannelSpreadOut) {
    maxStationSpreadOut = 0.0;
    maxChannelSpreadOut = 0.0;
    if (usedMask == 0u) return;

    const auto& meta = TimingCalibrator::channelMetadata();
    std::array<uint32_t, kNumStations> stMasks{};
    double minCh = std::numeric_limits<double>::infinity();
    double maxCh = -std::numeric_limits<double>::infinity();
    int nCh = 0;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((usedMask & (1u << c)) == 0u) continue;
        stMasks[static_cast<std::size_t>(meta[c].station)] |= (1u << c);
        const double t = evt.channels[c].tCalNs;
        if (!std::isfinite(t)) continue;
        minCh = std::min(minCh, t);
        maxCh = std::max(maxCh, t);
        ++nCh;
    }
    if (nCh >= 2) {
        maxChannelSpreadOut = maxCh - minCh;
    }

    double minSt = std::numeric_limits<double>::infinity();
    double maxSt = -std::numeric_limits<double>::infinity();
    int nSt = 0;
    for (int s = 0; s < kNumStations; ++s) {
        const uint32_t stChMask = stMasks[static_cast<std::size_t>(s)];
        if (stChMask == 0u) continue;
        const auto sfit = solveGlsSubsetFromCov(evt, stChMask, cache);
        if (!sfit.valid) continue;
        minSt = std::min(minSt, sfit.t0Ns);
        maxSt = std::max(maxSt, sfit.t0Ns);
        ++nSt;
    }
    if (nSt >= 2) {
        maxStationSpreadOut = maxSt - minSt;
    }
}

double computeExactLooPullFromCov(const EventTimingOutput& evt,
                                  uint32_t remMask,
                                  int c,
                                  const EventCovCache& cache) {
    const GlsCoreFit loo = solveGlsSubsetFromCov(evt, remMask, cache);
    if (!loo.valid) return kNaN;
    std::array<double, kNumChannels> wTarget{};
    wTarget[static_cast<std::size_t>(c)] = 1.0;
    const double varLoo = computeWeightedDiffVarianceFromCov(
        (1u << c), wTarget, loo.usedMask, loo.weights, cache);
    const double sigLoo = std::sqrt(varLoo);
    if (!(sigLoo > 0.0) || !std::isfinite(sigLoo)) return kNaN;
    return std::abs(evt.channels[c].tCalNs - loo.t0Ns) / sigLoo;
}

uint32_t computeEffectiveExcludeMask(const EventTimingOutput& evt,
                                     DownstreamMode mode,
                                     double leadYAtTrigMm,
                                     const std::array<RawChannelInput, kNumChannels>* inputs,
                                     uint32_t allowedMask,
                                     uint32_t excludeMask) {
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
    return effExclude;
}

// Direct-exp brute-force reference helpers (used exclusively by fitDownstreamReferenceModeBruteForceForTest)
double computeChannelCovarianceDirectExp(int chA,
                                         int chB,
                                         const EventTimingOutput& evt,
                                         const TimingCovarianceModel& cov) {
    if (chA < 0 || chA >= kNumChannels || chB < 0 || chB >= kNumChannels) return 0.0;
    const double sA = evt.channels[chA].sigmaCalNs;
    const double sB = evt.channels[chB].sigmaCalNs;
    if (!std::isfinite(sA) || !std::isfinite(sB) || sA <= 0.0 || sB <= 0.0) return 0.0;
    if (cov.isDiagonal()) return (chA == chB) ? (sA * sA) : 0.0;

    const auto& meta = TimingCalibrator::channelMetadata();
    const double rhoSt = std::clamp(cov.rhoSameStation, 0.0, 0.95);
    const double rhoPl = std::clamp(cov.rhoSamePlate, rhoSt, 0.98);
    double c = 0.0;
    if (chA == chB) c += (1.0 - rhoPl) * sA * sA;
    if (meta[chA].station == meta[chB].station) c += rhoSt * sA * sB;
    if (meta[chA].plateGroup == meta[chB].plateGroup) c += (rhoPl - rhoSt) * sA * sB;
    if (cov.sigmaSharedBoardNs > 0.0) {
        const int boardA = evt.channels[chA].isDigitizer2 ? 1 : 0;
        const int boardB = evt.channels[chB].isDigitizer2 ? 1 : 0;
        if (boardA == boardB) c += cov.sigmaSharedBoardNs * cov.sigmaSharedBoardNs;
    }
    if (cov.sigmaTrackExtrapNs > 0.0) {
        const double Lz = std::max(0.05, cov.trackCorrLengthM);
        const double dz = std::abs(meta[chA].zMeters - meta[chB].zMeters);
        c += (cov.sigmaTrackExtrapNs * cov.sigmaTrackExtrapNs) * std::exp(-dz / Lz);
    }
    if (cov.sigmaGlobalCommonNs > 0.0) c += cov.sigmaGlobalCommonNs * cov.sigmaGlobalCommonNs;
    return c;
}

GlsCoreFit solveGlsSubsetBruteForce(const EventTimingOutput& evt,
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
        const double var0 = computeChannelCovarianceDirectExp(c0, c0, evt, cov);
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
        return solveDiagonalSubset(evt, idx, m, out.usedMask);
    }

    std::array<double, kNumChannels * kNumChannels> C{};
    std::array<double, kNumChannels * kNumChannels> L{};
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            C[static_cast<std::size_t>(i * m + j)] = computeChannelCovarianceDirectExp(
                idx[static_cast<std::size_t>(i)], idx[static_cast<std::size_t>(j)], evt, cov);
        }
    }
    if (!choleskyDecompose(m, C, L)) {
        return solveDiagonalSubset(evt, idx, m, out.usedMask);
    }
    if (!solveGlsFromCholeskyFactor(evt, idx, m, out.usedMask, L, out)) {
        return solveDiagonalSubset(evt, idx, m, out.usedMask);
    }
    return out;
}

double computeWeightedDiffVarianceBruteForce(const EventTimingOutput& evt,
                                             uint32_t maskA,
                                             const std::array<double, kNumChannels>& wA,
                                             uint32_t maskB,
                                             const std::array<double, kNumChannels>& wB,
                                             const TimingCovarianceModel& cov) {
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
            var += di * dj * computeChannelCovarianceDirectExp(i, j, evt, cov);
        }
    }
    return std::max(1e-12, var);
}

void computeSpreadsBruteForce(const EventTimingOutput& evt,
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
    if (nCh >= 2) maxChannelSpreadOut = maxCh - minCh;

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
        const auto sfit = solveGlsSubsetBruteForce(evt, stChMask, cov);
        if (!sfit.valid) continue;
        minSt = std::min(minSt, sfit.t0Ns);
        maxSt = std::max(maxSt, sfit.t0Ns);
        ++nSt;
    }
    if (nSt >= 2) maxStationSpreadOut = maxSt - minSt;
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

double wrapPositiveLhcClock(double tNs) {
    double w = std::fmod(tNs, kLhcClockPeriodNs);
    if (w < 0.0) w += kLhcClockPeriodNs;
    if (w >= kLhcClockPeriodNs) w -= kLhcClockPeriodNs;
    return w;
}

double jsonNumberOr(const json& obj, const char* key, double fallback) {
    auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) return fallback;
    const double val = it->get<double>();
    return std::isfinite(val) ? val : fallback;
}

bool jsonBoolOr(const json& obj, const char* key, bool fallback) {
    auto it = obj.find(key);
    if (it == obj.end() || !it->is_boolean()) return fallback;
    return it->get<bool>();
}

TimingCovarianceModel parseCovarianceModelJson(const json& cmObj) {
    TimingCovarianceModel cov = TimingCovarianceModel::defaultGls();
    cov.rhoSamePlate = std::clamp(jsonNumberOr(cmObj, "rho_same_plate", cov.rhoSamePlate), 0.0, 0.98);
    cov.rhoSameStation = std::clamp(jsonNumberOr(cmObj, "rho_same_station", cov.rhoSameStation), 0.0, 0.95);
    cov.sigmaSharedBoardNs = std::max(0.0, jsonNumberOr(cmObj, "sigma_shared_board_ns", cov.sigmaSharedBoardNs));
    cov.sigmaTrackExtrapNs = std::max(0.0, jsonNumberOr(cmObj, "sigma_track_extrap_ns", cov.sigmaTrackExtrapNs));
    cov.trackCorrLengthM = std::max(0.05, jsonNumberOr(cmObj, "track_corr_length_m", cov.trackCorrLengthM));
    cov.sigmaGlobalCommonNs = std::max(0.0, jsonNumberOr(cmObj, "sigma_global_common_ns", 0.0));
    return cov;
}

void parseTimingPairCalibJson(const json& parentObj, std::array<TimingPairCalib, 2>& outPairs) {
    if (!parentObj.contains("timing_pair_calib") || !parentObj.at("timing_pair_calib").is_object()) {
        return;
    }
    const json& tpNode = parentObj.at("timing_pair_calib");
    const std::array<const char*, 2> pairNames = {{"Timing01", "Timing23"}};
    for (int idx = 0; idx < 2; ++idx) {
        if (!tpNode.contains(pairNames[idx]) || !tpNode.at(pairNames[idx]).is_object()) continue;
        const json& pObj = tpNode.at(pairNames[idx]);
        TimingPairCalib tc;
        const auto itRef = pObj.find("dt_ref_ns");
        const bool refIsNull = (itRef != pObj.end() && itRef->is_null());
        const bool hasFiniteRef = (itRef != pObj.end() && itRef->is_number() && std::isfinite(itRef->get<double>()));
        const auto itSlope = pObj.find("slope_lr_ns_per_mm");
        const bool slopeIsNull = (itSlope != pObj.end() && itSlope->is_null());
        tc.valid = jsonBoolOr(pObj, "valid", hasFiniteRef);
        if (refIsNull || slopeIsNull) {
            tc.valid = false;
        }
        tc.dtRefNs = jsonNumberOr(pObj, "dt_ref_ns", 0.0);
        tc.slopeLRNsPerMm = jsonNumberOr(pObj, "slope_lr_ns_per_mm", 0.0);
        tc.maxAbsResidNs = jsonNumberOr(pObj, "max_abs_resid_ns", 3.5);
        tc.enableSinglePmtRescue = jsonBoolOr(pObj, "enable_single_pmt_rescue", true);
        if (!std::isfinite(tc.dtRefNs) || !std::isfinite(tc.slopeLRNsPerMm) ||
            !std::isfinite(tc.maxAbsResidNs) || tc.maxAbsResidNs <= 0.0) {
            tc.valid = false;
        }
        outPairs[static_cast<std::size_t>(idx)] = tc;
    }
}

double circleHalfStripPrimitive(double u, double r) {
    const double r2 = r * r;
    const double arg = std::clamp(u / r, -1.0, 1.0);
    return 0.5 * (u * std::sqrt(std::max(0.0, r2 - u * u)) + r2 * std::asin(arg));
}

double circleCapIntegral(double u0, double u1, double h, double r) {
    if (!(r > 0.0) || !(h > 0.0)) return 0.0;
    const double p = std::max(u0, -r);
    const double q = std::min(u1, r);
    if (!(p < q)) return 0.0;
    if (h >= r) {
        return circleHalfStripPrimitive(q, r) - circleHalfStripPrimitive(p, r);
    }
    const double c = std::sqrt(std::max(0.0, r * r - h * h));
    double area = 0.0;
    const double qLeft = std::min(q, -c);
    if (p < qLeft) {
        area += circleHalfStripPrimitive(qLeft, r) - circleHalfStripPrimitive(p, r);
    }
    const double pMid = std::max(p, -c);
    const double qMid = std::min(q, c);
    if (pMid < qMid) {
        area += h * (qMid - pMid);
    }
    const double pRight = std::max(p, c);
    if (pRight < q) {
        area += circleHalfStripPrimitive(q, r) - circleHalfStripPrimitive(pRight, r);
    }
    return area;
}

double circleRectIntersectionArea(double u0, double u1, double v0, double v1, double r) {
    if (!(r > 0.0) || !(u0 < u1) || !(v0 < v1)) return 0.0;
    double total = 0.0;
    // Upper half-plane (v >= 0)
    if (v1 > 0.0) {
        const double a = std::max(0.0, v0);
        const double b = v1;
        if (b > a) {
            total += std::max(0.0, circleCapIntegral(u0, u1, b, r) - circleCapIntegral(u0, u1, a, r));
        }
    }
    // Lower half-plane (v <= 0), reflected to [-v1, -v0] >= 0
    if (v0 < 0.0) {
        const double a = std::max(0.0, -v1);
        const double b = -v0;
        if (b > a) {
            total += std::max(0.0, circleCapIntegral(u0, u1, b, r) - circleCapIntegral(u0, u1, a, r));
        }
    }
    return std::max(0.0, total);
}

struct PostTrimUnwrapFlags {
    bool coherentBoard16Ns{false};
    bool survAnom{false};
    bool surv16{false};
    double survTrigSpreadNs{0.0};
    bool postTrimSuspect16Ns{false};
    bool postTrimUnwrapAnomaly{false};
    bool postTrimUnwrapAnomalyPhaseFree{false};
};

PostTrimUnwrapFlags computePostTrimUnwrapFlags(const EventTimingOutput& evt, uint32_t usedMask) {
    PostTrimUnwrapFlags flags;
    int nDig1Pos16 = 0;
    int nDig1Neg16 = 0;
    int nDig2Pos16 = 0;
    int nDig2Neg16 = 0;
    for (int c = 2; c < kNumChannels; ++c) {
        const auto& cr = evt.channels[c];
        if (!cr.valid || !cr.near16NsShift) continue;
        const bool pos = (cr.dTrigAnchorNs >= 0.0);
        if (cr.isDigitizer2) {
            if (pos) ++nDig2Pos16;
            else     ++nDig2Neg16;
        } else {
            if (pos) ++nDig1Pos16;
            else     ++nDig1Neg16;
        }
    }
    flags.coherentBoard16Ns =
        (nDig1Pos16 >= 2 || nDig1Neg16 >= 2 || nDig2Pos16 >= 2 || nDig2Neg16 >= 2);

    const auto& meta = TimingCalibrator::channelMetadata();
    double minStTrig = std::numeric_limits<double>::infinity();
    double maxStTrig = -std::numeric_limits<double>::infinity();
    int nSurvStationsWithTrig = 0;

    for (int s = 1; s < kNumStations; ++s) {
        std::array<double, kNumChannels> stTrigs{};
        int nStTrigs = 0;
        for (int c = 2; c < kNumChannels; ++c) {
            if ((usedMask & (1u << c)) == 0u) continue;
            if (static_cast<int>(meta[c].station) != s) continue;
            const auto& cr = evt.channels[c];
            if (!cr.valid) continue;
            if (cr.stationUnwrapAnomaly) flags.survAnom = true;
            if (cr.near16NsShift) flags.surv16 = true;
            if (std::isfinite(cr.dTrigAnchorNs)) {
                stTrigs[static_cast<std::size_t>(nStTrigs++)] = cr.dTrigAnchorNs;
            }
        }
        if (nStTrigs > 0) {
            const double med = computeMedianInPlace(stTrigs.data(), nStTrigs);
            minStTrig = std::min(minStTrig, med);
            maxStTrig = std::max(maxStTrig, med);
            ++nSurvStationsWithTrig;
        }
    }
    for (int c = 0; c < 2; ++c) {
        if ((usedMask & (1u << c)) == 0u) continue;
        const auto& cr = evt.channels[c];
        if (!cr.valid) continue;
        if (cr.stationUnwrapAnomaly) flags.survAnom = true;
        if (cr.near16NsShift) flags.surv16 = true;
    }

    if (nSurvStationsWithTrig >= 2 && std::isfinite(minStTrig) && std::isfinite(maxStTrig)) {
        flags.survTrigSpreadNs = maxStTrig - minStTrig;
    }

    const bool phaseFreeUnwrap =
        evt.dig2ShiftAnomaly || flags.coherentBoard16Ns ||
        flags.survAnom || flags.surv16 ||
        (flags.survTrigSpreadNs > kMaxAnchorStationMismatchNs);

    flags.postTrimSuspect16Ns =
        evt.anchorBcidPhaseAnomaly || evt.dig2ShiftAnomaly ||
        flags.coherentBoard16Ns || flags.surv16;
    flags.postTrimUnwrapAnomaly = evt.anchorBcidPhaseAnomaly || phaseFreeUnwrap;
    flags.postTrimUnwrapAnomalyPhaseFree = phaseFreeUnwrap;
    return flags;
}

DownstreamRefResult buildDownstreamRefFromCore(const EventTimingOutput& evt,
                                               const GlsCoreFit& core,
                                               const EventCovCache& cache,
                                               bool evalGuard = true) {
    DownstreamRefResult res;
    if (!core.valid) return res;

    res.valid = true;
    res.nUsed = core.nUsed;
    res.t0Ns = core.t0Ns;
    res.sigmaT0Ns = core.sigmaT0Ns;
    res.chi2 = core.chi2;
    res.ndof = core.ndof;
    res.usedMask = core.usedMask;
    res.stationUsedMask = TimingCalibrator::stationMaskFromChannelMask(core.usedMask);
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

    computeSpreadsFromCov(evt, res.usedMask, cache, res.maxStationSpreadNs, res.maxChannelSpreadNs);
    res.maxStationSpreadUntrimmedNs = res.maxStationSpreadNs;

    // Independent Front ({Veto1,Veto2,Timing}) vs Back ({Preshower,Muon}) split-station diagnostic
    const uint32_t frontMask = res.usedMask & TimingCalibrator::frontDownstreamMask();
    const uint32_t backMask = res.usedMask & TimingCalibrator::backDownstreamMask(true);
    const GlsCoreFit frontFit = solveGlsSubsetFromCov(evt, frontMask, cache);
    const GlsCoreFit backFit = solveGlsSubsetFromCov(evt, backMask, cache);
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
        const double varSplit = computeWeightedDiffVarianceFromCov(
            frontFit.usedMask, frontFit.weights, backFit.usedMask, backFit.weights, cache);
        res.splitSigmaNs = std::sqrt(varSplit);
        res.splitPull = std::abs(res.splitDiffNs) / res.splitSigmaNs;
    }
    res.splitUntrimmedValid = res.splitValid;
    res.splitDiffUntrimmedNs = res.splitDiffNs;
    res.splitPullUntrimmed = res.splitPull;

    const PostTrimUnwrapFlags ptFlags = computePostTrimUnwrapFlags(evt, res.usedMask);
    res.postTrimUnwrapAnomaly = ptFlags.postTrimUnwrapAnomaly;
    res.postTrimSuspect16Ns = ptFlags.postTrimSuspect16Ns;
    res.postTrimUnwrapAnomalyPhaseFree = ptFlags.postTrimUnwrapAnomalyPhaseFree;

    if (evalGuard) {
        res.passesStationGuard = TimingCalibrator::passesDownstreamRefGuard(res, &evt);
    }
    return res;
}

DownstreamRefResult fitDownstreamReferenceBruteForce(const EventTimingOutput& evt,
                                                     uint32_t allowedMask,
                                                     uint32_t excludeMask,
                                                     const TimingCovarianceModel& cov) {
    DownstreamRefResult res;
    const uint32_t effMask = allowedMask & ~excludeMask;
    const GlsCoreFit core = solveGlsSubsetBruteForce(evt, effMask, cov);
    if (!core.valid) return res;

    res.valid = true;
    res.nUsed = core.nUsed;
    res.t0Ns = core.t0Ns;
    res.sigmaT0Ns = core.sigmaT0Ns;
    res.chi2 = core.chi2;
    res.ndof = core.ndof;
    res.usedMask = core.usedMask;
    res.stationUsedMask = TimingCalibrator::stationMaskFromChannelMask(core.usedMask);
    res.nStationsUsed = __builtin_popcount(res.stationUsedMask);
    res.usedGls = core.usedGls;
    res.glsWeights = core.weights;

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

    computeSpreadsBruteForce(evt, res.usedMask, cov, res.maxStationSpreadNs, res.maxChannelSpreadNs);
    res.maxStationSpreadUntrimmedNs = res.maxStationSpreadNs;

    const uint32_t frontMask = res.usedMask & TimingCalibrator::frontDownstreamMask();
    const uint32_t backMask = res.usedMask & TimingCalibrator::backDownstreamMask(true);
    const GlsCoreFit frontFit = solveGlsSubsetBruteForce(evt, frontMask, cov);
    const GlsCoreFit backFit = solveGlsSubsetBruteForce(evt, backMask, cov);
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
        const double varSplit = computeWeightedDiffVarianceBruteForce(
            evt, frontFit.usedMask, frontFit.weights, backFit.usedMask, backFit.weights, cov);
        res.splitSigmaNs = std::sqrt(varSplit);
        res.splitPull = std::abs(res.splitDiffNs) / res.splitSigmaNs;
    }
    res.splitUntrimmedValid = res.splitValid;
    res.splitDiffUntrimmedNs = res.splitDiffNs;
    res.splitPullUntrimmed = res.splitPull;

    const PostTrimUnwrapFlags ptFlags = computePostTrimUnwrapFlags(evt, res.usedMask);
    res.postTrimUnwrapAnomaly = ptFlags.postTrimUnwrapAnomaly;
    res.postTrimSuspect16Ns = ptFlags.postTrimSuspect16Ns;
    res.postTrimUnwrapAnomalyPhaseFree = ptFlags.postTrimUnwrapAnomalyPhaseFree;

    res.passesStationGuard = TimingCalibrator::passesDownstreamRefGuard(res, &evt);
    return res;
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
    uint32_t sm = 0u;
    if ((chMask & 0x0003u) != 0u) sm |= (1u << 0); // VetoNu:    ch 0, 1
    if ((chMask & 0x000Cu) != 0u) sm |= (1u << 1); // Veto1:     ch 2, 3
    if ((chMask & 0x0030u) != 0u) sm |= (1u << 2); // Veto2:     ch 4, 5
    if ((chMask & 0x00C0u) != 0u) sm |= (1u << 3); // Timing:    ch 6, 7
    if ((chMask & 0x0F00u) != 0u) sm |= (1u << 4); // Preshower: ch 8, 9, 10, 11
    if ((chMask & 0x3000u) != 0u) sm |= (1u << 5); // Muon:      ch 12, 13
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

double TimingCalibrator::wrapLhcClock(double dtNs) {
    if (!std::isfinite(dtNs)) return kNaN;
    return dtNs - kLhcClockPeriodNs * std::round(dtNs / kLhcClockPeriodNs);
}

RawChannelInput TimingCalibrator::combineTimingPairWithStatus(
    int st0, double bcid0, double trig0, double loc0, double qRaw0, double width0,
    int st1, double bcid1, double trig1, double loc1, double qRaw1, double width1,
    double xMm, double yMm, bool validPos,
    const TimingPairCalib* pairCal) {

    RawChannelInput out;
    out.xMm = xMm;
    out.yMm = yMm;
    out.validPos = validPos;

    const bool g0 = isGoodTimingWaveformStatus(st0);
    const bool g1 = isGoodTimingWaveformStatus(st1);
    const bool d0 = isDigitizer2Status(st0);
    const bool d1 = isDigitizer2Status(st1);

    if (g0 && g1) {
        if (d0 != d1) return out;
        out.isDigitizer2 = d0;
        out.rawStatus = d0 ? static_cast<int>(WaveformStatusBit::TimingShifted) : 0;
        out.present = true;
        if (!std::isfinite(bcid0) || !std::isfinite(bcid1) ||
            !std::isfinite(trig0) || !std::isfinite(trig1) ||
            !std::isfinite(qRaw0) || !std::isfinite(qRaw1)) {
            return out;
        }

        const double deltaBA = wrapLhcClock(bcid1 - bcid0);
        if (!std::isfinite(deltaBA)) return out;
        if (pairCal != nullptr && pairCal->valid && validPos && std::isfinite(xMm)) {
            const double rLR = wrapLhcClock(deltaBA - pairCal->dtRefNs - pairCal->slopeLRNsPerMm * xMm);
            out.pairDiffResidNs = rLR;
            if (!std::isfinite(rLR) || std::abs(rLR) > pairCal->maxAbsResidNs ||
                std::abs(trig1 - trig0) > 10.0) {
                return out;
            }
        } else {
            if (std::abs(deltaBA) > 8.5 || std::abs(trig1 - trig0) > 10.0) {
                return out;
            }
        }

        out.goodStatus = true;
        out.bcidTime = wrapPositiveLhcClock(bcid0 + 0.5 * deltaBA);
        out.triggerTime = 0.5 * (trig0 + trig1);
        out.localTime = 0.5 * (loc0 + loc1);
        out.rawCharge = qRaw0 + qRaw1;
        out.width = 0.5 * (width0 + width1);
        return out;
    }

    // Single-PMT saturation rescue (strictly WaveOverflow on the bad end only, same digitizer board)
    if (g0 != g1) {
        if (pairCal == nullptr || !pairCal->valid || !pairCal->enableSinglePmtRescue ||
            !validPos || !std::isfinite(xMm) || d0 != d1) {
            return out;
        }
        const int stBad = g0 ? st1 : st0;
        if (stBad < 0) return out;
        const uint32_t uBad = static_cast<uint32_t>(stBad);
        constexpr uint32_t kOvBit = static_cast<uint32_t>(WaveformStatusBit::WaveOverflow);
        if ((uBad & kOvBit) == 0u) return out;
        if ((uBad & ~(kOvBit | kTimingAllowedStatusMask)) != 0u) return out;

        const double bcidGood = g0 ? bcid0 : bcid1;
        const double trigGood = g0 ? trig0 : trig1;
        const double locGood = g0 ? loc0 : loc1;
        const double qGood = g0 ? qRaw0 : qRaw1;
        const double wGood = g0 ? width0 : width1;
        if (!std::isfinite(bcidGood) || !std::isfinite(trigGood) || !std::isfinite(qGood)) {
            return out;
        }

        const double dExp = pairCal->dtRefNs + pairCal->slopeLRNsPerMm * xMm;
        const double halfShift = g0 ? (+0.5 * dExp) : (-0.5 * dExp);

        out.present = true;
        out.goodStatus = true;
        out.singlePmtRescued = true;
        out.sigmaScale = std::sqrt(2.0);
        out.bcidTime = wrapPositiveLhcClock(bcidGood + halfShift);
        out.triggerTime = trigGood + halfShift;
        out.localTime = std::isfinite(locGood) ? (locGood + halfShift) : locGood;
        out.rawCharge = 2.0 * qGood;
        out.width = wGood;
        out.isDigitizer2 = d0;
        out.rawStatus = d0 ? static_cast<int>(WaveformStatusBit::TimingShifted) : 0;
        return out;
    }

    return out;
}

RawChannelInput TimingCalibrator::combineTimingPairMCWithStatus(
    int st0, double loc0, double qRaw0, double width0,
    int st1, double loc1, double qRaw1, double width1,
    double xMm, double yMm, bool validPos,
    const TimingPairCalib* pairCal) {

    RawChannelInput out;
    out.xMm = xMm;
    out.yMm = yMm;
    out.validPos = validPos;

    const bool g0 = isGoodTimingWaveformStatus(st0);
    const bool g1 = isGoodTimingWaveformStatus(st1);
    const bool d0 = isDigitizer2Status(st0);
    const bool d1 = isDigitizer2Status(st1);

    if (g0 && g1) {
        if (d0 != d1) return out;
        out.isDigitizer2 = d0;
        out.rawStatus = d0 ? static_cast<int>(WaveformStatusBit::TimingShifted) : 0;
        out.present = true;
        if (!std::isfinite(loc0) || !std::isfinite(loc1) ||
            loc0 <= 20.0 || loc1 <= 20.0 ||
            !std::isfinite(qRaw0) || !std::isfinite(qRaw1)) {
            return out;
        }

        const double diff10 = loc1 - loc0;
        if (pairCal != nullptr && pairCal->valid && validPos && std::isfinite(xMm)) {
            const double rLR = diff10 - pairCal->dtRefNs - pairCal->slopeLRNsPerMm * xMm;
            out.pairDiffResidNs = rLR;
            if (!std::isfinite(rLR) || std::abs(rLR) > pairCal->maxAbsResidNs) {
                return out;
            }
        } else {
            if (std::abs(diff10) > 10.0) {
                return out;
            }
        }

        out.goodStatus = true;
        out.localTime = 0.5 * (loc0 + loc1);
        out.rawCharge = qRaw0 + qRaw1;
        out.width = 0.5 * (width0 + width1);
        return out;
    }

    // Single-PMT saturation rescue for MC
    if (g0 != g1) {
        if (pairCal == nullptr || !pairCal->valid || !pairCal->enableSinglePmtRescue ||
            !validPos || !std::isfinite(xMm) || d0 != d1) {
            return out;
        }
        const int stBad = g0 ? st1 : st0;
        if (stBad < 0) return out;
        const uint32_t uBad = static_cast<uint32_t>(stBad);
        constexpr uint32_t kOvBit = static_cast<uint32_t>(WaveformStatusBit::WaveOverflow);
        if ((uBad & kOvBit) == 0u) return out;
        if ((uBad & ~(kOvBit | kTimingAllowedStatusMask)) != 0u) return out;

        const double locGood = g0 ? loc0 : loc1;
        const double qGood = g0 ? qRaw0 : qRaw1;
        const double wGood = g0 ? width0 : width1;
        if (!std::isfinite(locGood) || locGood <= 20.0 || !std::isfinite(qGood)) {
            return out;
        }

        const double dExp = pairCal->dtRefNs + pairCal->slopeLRNsPerMm * xMm;
        const double halfShift = g0 ? (+0.5 * dExp) : (-0.5 * dExp);

        out.present = true;
        out.goodStatus = true;
        out.singlePmtRescued = true;
        out.sigmaScale = std::sqrt(2.0);
        out.localTime = locGood + halfShift;
        out.rawCharge = 2.0 * qGood;
        out.width = wGood;
        out.isDigitizer2 = d0;
        out.rawStatus = d0 ? static_cast<int>(WaveformStatusBit::TimingShifted) : 0;
        return out;
    }

    return out;
}

RawChannelInput TimingCalibrator::combineTimingPair(
    bool good0, double bcid0, double trig0, double loc0, double qRaw0, double width0,
    bool good1, double bcid1, double trig1, double loc1, double qRaw1, double width1,
    double xMm, double yMm, bool validPos,
    bool isDig2) {

    const int okSt = isDig2 ? static_cast<int>(WaveformStatusBit::TimingShifted) : 0;
    const int st0 = good0 ? okSt : -1;
    const int st1 = good1 ? okSt : -1;
    RawChannelInput out = combineTimingPairWithStatus(
        st0, bcid0, trig0, loc0, qRaw0, width0,
        st1, bcid1, trig1, loc1, qRaw1, width1,
        xMm, yMm, validPos, nullptr);
    out.isDigitizer2 = isDig2;
    return out;
}

RawChannelInput TimingCalibrator::combineTimingPairMC(
    bool good0, double loc0, double qRaw0, double width0,
    bool good1, double loc1, double qRaw1, double width1,
    double xMm, double yMm, bool validPos) {

    return combineTimingPairMCWithStatus(
        good0 ? 0 : -1, loc0, qRaw0, width0,
        good1 ? 0 : -1, loc1, qRaw1, width1,
        xMm, yMm, validPos, nullptr);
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

    // Precompute deterministic representative calibrated Data run per period (O(1) emulator lookup)
    m_periodRepRun.clear();
    m_fallbackRepRun = -1;
    std::unordered_map<std::string, int> bestPeriodChCount;
    int bestFallbackChCount = -1;
    for (const auto& kv : m_runOffsets) {
        const int run = kv.first;
        const RunOffsets& ro = kv.second;
        int nCalCh = 0;
        for (int c = 0; c < kNumChannels; ++c) {
            if (ro.hasBcidRef[c] && ro.hasTrigRef[c]) ++nCalCh;
        }
        auto itCnt = bestPeriodChCount.find(ro.period);
        if (itCnt == bestPeriodChCount.end() || nCalCh > itCnt->second ||
            (nCalCh == itCnt->second && run < m_periodRepRun[ro.period])) {
            bestPeriodChCount[ro.period] = nCalCh;
            m_periodRepRun[ro.period] = run;
        }
        if (nCalCh > bestFallbackChCount || (nCalCh == bestFallbackChCount && run < m_fallbackRepRun)) {
            bestFallbackChCount = nCalCh;
            m_fallbackRepRun = run;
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
        if (pObj.contains("covariance_model") && pObj.at("covariance_model").is_object()) {
            pmap.covModel = parseCovarianceModelJson(pObj.at("covariance_model"));
            pmap.hasCovModel = true;
        }
        parseTimingPairCalibJson(pObj, pmap.timingPairCalib);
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

TimingCovarianceModel TimingCalibrator::periodCovarianceModel(const std::string& period) const {
    auto itOv = m_periodCovOverrides.find(period);
    if (itOv != m_periodCovOverrides.end()) return itOv->second;
    const PeriodTofMap* pmap = findPeriodMap(period);
    if (pmap != nullptr && pmap->hasCovModel) return pmap->covModel;
    auto itMc = m_mcPeriodCovModel.find(period);
    if (itMc != m_mcPeriodCovModel.end()) return itMc->second;
    return TimingCovarianceModel::defaultGls();
}

void TimingCalibrator::setPeriodCovarianceModel(const std::string& period, const TimingCovarianceModel& model) {
    m_periodCovOverrides[period] = model;
}

VetoNuTailModel TimingCalibrator::periodVetoNuTailModel(const std::string& period) const {
    auto it = m_periodVetoNuTail.find(period);
    if (it != m_periodVetoNuTail.end()) return it->second;
    return VetoNuTailModel{};
}

void TimingCalibrator::setPeriodVetoNuTailModel(const std::string& period, const VetoNuTailModel& model) {
    m_periodVetoNuTail[period] = model;
}

const TimingPairCalib* TimingCalibrator::getDataTimingPairCalib(const std::string& period, int pairIdx) const {
    if (pairIdx < 0 || pairIdx >= 2) return nullptr;
    const PeriodTofMap* pmap = findPeriodMap(period);
    if (!pmap || !pmap->timingPairCalib[static_cast<std::size_t>(pairIdx)].valid) return nullptr;
    return &pmap->timingPairCalib[static_cast<std::size_t>(pairIdx)];
}

const TimingPairCalib* TimingCalibrator::getMcTimingPairCalib(int run, int pairIdx) const {
    if (pairIdx < 0 || pairIdx >= 2) return nullptr;
    const McRunOverride* rOv = findMcRunOverride(run);
    const std::string famName = (rOv && !rOv->family.empty()) ? rOv->family : mcFamilyForRun(run);
    const McFamilyModel* fm = findMcFamily(famName);
    if (!fm) fm = findMcFamily("genie_2024_noCaloNu");
    if (!fm) fm = findMcFamily("fluka_mc24");
    if (!fm || !fm->timingPairCalib[static_cast<std::size_t>(pairIdx)].valid) return nullptr;
    return &fm->timingPairCalib[static_cast<std::size_t>(pairIdx)];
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
                mc.slopeXNsPerMm = jsonNumberOr(cObj, "slope_x_ns_per_mm", 0.0);
                mc.slopeYNsPerMm = jsonNumberOr(cObj, "slope_y_ns_per_mm", 0.0);
                mc.ampA = jsonNumberOr(cObj, "amp_a", 0.0);
                mc.powerA = jsonNumberOr(cObj, "power_a", 0.5);
                mc.floorC = jsonNumberOr(cObj, "floor_c", 0.025);
                mc.hasPowerLaw = jsonBoolOr(cObj, "has_power_law", false);
                if (cObj.contains("time_walk_q") && cObj.contains("time_walk_dt")) {
                    mc.timeWalkQ = cObj.at("time_walk_q").get<std::vector<double>>();
                    mc.timeWalkDt = cObj.at("time_walk_dt").get<std::vector<double>>();
                }
            }
        }
        parseTimingPairCalibJson(fObj, fm.timingPairCalib);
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
            if (!it.value().is_object()) continue;
            const json& cObj = it.value();
            PeriodCommonModeModel cm;
            cm.muCommonNs = jsonNumberOr(cObj, "mu_common_ns", 0.0);
            cm.sigmaCommonNs = std::max(0.0, jsonNumberOr(cObj, "sigma_common_ns", 0.315));
            cm.rhoStationSmear = std::clamp(jsonNumberOr(cObj, "rho_station_smear", 0.0), 0.0, 0.90);
            m_periodCommonMode.emplace(it.key(), cm);
        }
    }

    m_mcPeriodCovModel.clear();
    const char* covKey = root.contains("covariance_model")
                             ? "covariance_model"
                             : (root.contains("period_covariance_model") ? "period_covariance_model" : nullptr);
    if (covKey != nullptr && root.at(covKey).is_object()) {
        const auto& covNode = root.at(covKey);
        for (auto it = covNode.begin(); it != covNode.end(); ++it) {
            if (!it.value().is_object()) continue;
            m_mcPeriodCovModel.emplace(it.key(), parseCovarianceModelJson(it.value()));
        }
    }

    m_periodVetoNuTail.clear();
    if (root.contains("vetonu_tail_model") && root.at("vetonu_tail_model").is_object()) {
        const auto& tmNode = root.at("vetonu_tail_model");
        for (auto it = tmNode.begin(); it != tmNode.end(); ++it) {
            if (!it.value().is_object()) continue;
            const json& tObj = it.value();
            VetoNuTailModel tm;
            tm.enabled = jsonBoolOr(tObj, "enabled", false);
            tm.tailFrac0 = std::clamp(jsonNumberOr(tObj, "tail_frac_0", 0.0), 0.0, 0.5);
            tm.tailScaleNs0 = std::max(0.0, jsonNumberOr(tObj, "tail_scale_ns_0", 1.5));
            tm.tailShiftNs0 = std::max(0.0, jsonNumberOr(tObj, "tail_shift_ns_0", 0.5));
            tm.tailFrac1 = std::clamp(jsonNumberOr(tObj, "tail_frac_1", 0.0), 0.0, 0.5);
            tm.tailScaleNs1 = std::max(0.0, jsonNumberOr(tObj, "tail_scale_ns_1", 1.5));
            tm.tailShiftNs1 = std::max(0.0, jsonNumberOr(tObj, "tail_shift_ns_1", 0.5));
            tm.copulaRho = std::clamp(jsonNumberOr(tObj, "copula_rho", 0.35), -0.99, 0.99);
            m_periodVetoNuTail.emplace(it.key(), tm);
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
        out.channels[c].t1Ns = wrapLhcClock(in.bcidTime - ro->tRefBcid[c]);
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
    // (e.g. anchor suffered a +-16 ns or +-1 BCID slip), reassign anchor to consensus subset.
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
        // wrapLhcClock(+-16 ns) = -+kDig2AliasPhaseNs -> global +-16 ns shift lands at |t1_anc| ~ 8.95 ns
        if (std::abs(std::abs(out.channels[anc].t1Ns) - kDig2AliasPhaseNs) < 2.5) {
            out.hasSuspect16NsShift = true;
        }
    }

    const std::string& period = ro->period;
    for (int c = 0; c < kNumChannels; ++c) {
        if (!eligibleForStep1[c]) continue;
        auto& cres = out.channels[c];
        const double dTrig = tTrigRel[c] - tTrigRel[anc];
        const double dt = wrapLhcClock(cres.t1Ns - out.channels[anc].t1Ns);
        const long long nShift = std::llround((dTrig - dt) / kLhcClockPeriodNs);
        const double rUnwrap = std::abs(dTrig - (dt + kLhcClockPeriodNs * static_cast<double>(nShift)));
        cres.rUnwrapNs = rUnwrap;
        cres.nBunchShift = static_cast<int>(nShift);
        cres.dTrigAnchorNs = dTrig;
        cres.near16NsShift = (std::abs(std::abs(dTrig) - 16.0) < 2.5);
        cres.t2Ns = out.channels[anc].t1Ns + dt + kLhcClockPeriodNs * static_cast<double>(nShift);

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

        const double sigmaScale =
            (std::isfinite(inputs[c].sigmaScale) && inputs[c].sigmaScale > 0.0) ? inputs[c].sigmaScale : 1.0;
        cres.valid = true;
        cres.aboveMip = aboveMipArr[c];
        cres.sigmaSmearNs = 0.0;
        if (applyTofMap && inputs[c].validPos) {
            double tBar = 0.0, tw = 0.0, sig = meta[c].defaultSigmaNs;
            lookupPoint(period, c, inputs[c].xMm, inputs[c].yMm, inputs[c].rawCharge, tBar, tw, sig);
            cres.tCalNs = cres.t2Ns - tBar - tw;
            cres.sigmaCalNs = sig * sigmaScale;
        } else {
            cres.tCalNs = cres.t2Ns;
            cres.sigmaCalNs = meta[c].defaultSigmaNs * sigmaScale;
        }
        cres.tCalNoSmearNs = cres.tCalNs;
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

    // Event-level common-mode arrival spread (LHC bunch length + clock phase)
    PeriodCommonModeModel cm{0.0, 0.0, 0.0};
    double deltaCommonNs = 0.0;
    if (applySmearing && applyCommonModeSmearing) {
        cm = periodCommonMode(targetPeriod);
        deltaCommonNs = cm.muCommonNs + deterministicNormal(run, eventID, 200, cm.sigmaCommonNs);
    }

    // Pass 1: Calibrate all valid MC channels and compute residual smearing widths
    std::array<bool, kNumChannels> validAboveMip{};
    std::array<int, kNumChannels> actIdx{};
    int mAct = 0;

    for (int c = 0; c < kNumChannels; ++c) {
        const auto& in = inputs[c];
        out.channels[c].isDigitizer2 = in.isDigitizer2 || isDigitizer2Status(in.rawStatus);
        if (!in.present || !in.goodStatus) continue;
        if (in.rawStatus != 0 && !isGoodTimingWaveformStatus(in.rawStatus)) continue;
        if (!std::isfinite(in.localTime) || in.localTime <= 20.0 || !std::isfinite(in.rawCharge)) continue;
        const auto& mc = fm->channels[c];
        const bool hasOverrideRef = (rOv && rOv->hasTRef[c]);
        if (!mc.valid && !hasOverrideRef) continue;

        const bool isVetoNu = (c == static_cast<int>(TimingChannel::VetoNu0) || c == static_cast<int>(TimingChannel::VetoNu1));
        const bool aboveMip = (in.rawCharge > meta[c].mipThresholdPC);
        const double minQ = (isVetoNu && allowSubMipVetoNu) ? 10.0 : meta[c].mipThresholdPC;
        if (in.rawCharge <= minQ) continue;

        const double tRef = hasOverrideRef ? rOv->tRefNs[c] : mc.tMcRefNs;
        if (std::abs(in.localTime - tRef) >= 150.0) continue;

        const double slopeTerm = in.validPos ? (mc.slopeXNsPerMm * in.xMm + mc.slopeYNsPerMm * in.yMm) : 0.0;
        const double twMc = evalMcTimeWalk(mc, in.rawCharge);
        const double t0Mc = in.localTime - tRef - slopeTerm - twMc;
        if (!std::isfinite(t0Mc)) continue;

        const double sigmaScale =
            (std::isfinite(in.sigmaScale) && in.sigmaScale > 0.0) ? in.sigmaScale : 1.0;
        const double sigmaMc = evalMcSigma(mc, in.rawCharge) * sigmaScale;
        double tBarDummy = 0.0, twDummy = 0.0, sigmaData = meta[c].defaultSigmaNs;
        const double xEff = in.validPos ? in.xMm : 0.0;
        const double yEff = in.validPos ? in.yMm : 0.0;
        lookupPoint(targetPeriod, c, xEff, yEff, in.rawCharge, tBarDummy, twDummy, sigmaData);
        sigmaData *= sigmaScale;
        const double sigmaSmear = std::sqrt(std::max(0.0, sigmaData * sigmaData - sigmaMc * sigmaMc));

        auto& cres = out.channels[c];
        cres.valid = true;
        cres.unwrapFailed = false;
        cres.aboveMip = aboveMip;
        cres.t2Ns = t0Mc;
        cres.t1Ns = kNaN;
        cres.rUnwrapNs = 0.0;
        cres.sigmaSmearNs = sigmaSmear;
        cres.tCalNoSmearNs = t0Mc;
        cres.tCalNs = applySmearing ? (t0Mc + deltaCommonNs) : t0Mc;
        cres.sigmaCalNs = applySmearing ? sigmaData : sigmaMc;
        validAboveMip[c] = aboveMip && !isVetoNu;
        if (applySmearing && sigmaSmear > 0.0) {
            actIdx[static_cast<std::size_t>(mAct++)] = c;
        }
    }

    // Pass 2: Exact correlated 14x14 Cholesky SPD residual smearing matching Data covariance
    if (applySmearing && mAct > 0) {
        TimingCovarianceModel covForSmear = periodCovarianceModel(targetPeriod);
        const PeriodTofMap* pmapTarget = findPeriodMap(targetPeriod);
        const bool hasExplicitCov =
            (m_periodCovOverrides.find(targetPeriod) != m_periodCovOverrides.end()) ||
            (pmapTarget != nullptr && pmapTarget->hasCovModel) ||
            (m_mcPeriodCovModel.find(targetPeriod) != m_mcPeriodCovModel.end());
        if (!hasExplicitCov && applyCommonModeSmearing && cm.rhoStationSmear > 0.0) {
            covForSmear = TimingCovarianceModel::diagonal();
            covForSmear.rhoSameStation = std::clamp(cm.rhoStationSmear, 0.0, 0.90);
            covForSmear.rhoSamePlate = covForSmear.rhoSameStation;
        }
        // Global common-mode jitter is already applied via deltaCommonNs above
        covForSmear.sigmaGlobalCommonNs = 0.0;

        std::array<double, kNumChannels * kNumChannels> C{};
        std::array<double, kNumChannels * kNumChannels> L{};
        for (int a = 0; a < mAct; ++a) {
            const int ca = actIdx[static_cast<std::size_t>(a)];
            const double sa = out.channels[ca].sigmaSmearNs;
            C[static_cast<std::size_t>(a * mAct + a)] = sa * sa;
            for (int b = a + 1; b < mAct; ++b) {
                const int cb = actIdx[static_cast<std::size_t>(b)];
                const double sb = out.channels[cb].sigmaSmearNs;
                const double cData = computeChannelCovariance(ca, cb, out, covForSmear);
                const double maxOff = 0.95 * sa * sb;
                const double cOff = std::clamp(cData, -maxOff, maxOff);
                C[static_cast<std::size_t>(a * mAct + b)] = cOff;
                C[static_cast<std::size_t>(b * mAct + a)] = cOff;
            }
        }

        bool cholOk = choleskyDecompose(mAct, C, L);
        if (!cholOk) {
            std::array<double, kNumChannels * kNumChannels> Creg = C;
            for (int a = 0; a < mAct; ++a) {
                Creg[static_cast<std::size_t>(a * mAct + a)] += 1e-9;
            }
            cholOk = choleskyDecompose(mAct, Creg, L);
        }
        if (!cholOk) {
            const std::array<double, 6> gammas = {{0.95, 0.85, 0.70, 0.50, 0.25, 0.0}};
            for (double gamma : gammas) {
                std::array<double, kNumChannels * kNumChannels> Cshr{};
                for (int a = 0; a < mAct; ++a) {
                    Cshr[static_cast<std::size_t>(a * mAct + a)] =
                        C[static_cast<std::size_t>(a * mAct + a)];
                    for (int b = a + 1; b < mAct; ++b) {
                        const double v = gamma * C[static_cast<std::size_t>(a * mAct + b)];
                        Cshr[static_cast<std::size_t>(a * mAct + b)] = v;
                        Cshr[static_cast<std::size_t>(b * mAct + a)] = v;
                    }
                }
                if (choleskyDecompose(mAct, Cshr, L)) {
                    cholOk = true;
                    break;
                }
            }
        }

        // Channel-indexed deterministic standard normals so adding/dropping a channel preserves seeds
        std::array<double, kNumChannels> zNorm{};
        for (int a = 0; a < mAct; ++a) {
            zNorm[static_cast<std::size_t>(a)] =
                deterministicNormal(run, eventID, actIdx[static_cast<std::size_t>(a)], 1.0);
        }
        if (cholOk) {
            for (int a = 0; a < mAct; ++a) {
                double delta = 0.0;
                for (int b = 0; b <= a; ++b) {
                    delta += L[static_cast<std::size_t>(a * mAct + b)] *
                             zNorm[static_cast<std::size_t>(b)];
                }
                out.channels[actIdx[static_cast<std::size_t>(a)]].tCalNs += delta;
            }
        } else {
            for (int a = 0; a < mAct; ++a) {
                const int ca = actIdx[static_cast<std::size_t>(a)];
                out.channels[ca].tCalNs += out.channels[ca].sigmaSmearNs * zNorm[static_cast<std::size_t>(a)];
            }
        }
    }

    // Pass 3: Optional deterministic VetoNu0/1 positive heavy-tail bivariate Gaussian copula
    if (applySmearing) {
        const VetoNuTailModel tailModel = periodVetoNuTailModel(targetPeriod);
        if (tailModel.enabled) {
            const double g0 = deterministicNormal(run, eventID, 300, 1.0);
            const double g1 = deterministicNormal(run, eventID, 301, 1.0);
            const double rho = std::clamp(tailModel.copulaRho, -0.99, 0.99);
            const double z0 = g0;
            const double z1 = rho * g0 + std::sqrt(std::max(0.0, 1.0 - rho * rho)) * g1;
            constexpr double kInvSqrt2 = 0.70710678118654752440;
            const std::array<double, 2> u = {{
                0.5 * std::erfc(-z0 * kInvSqrt2),
                0.5 * std::erfc(-z1 * kInvSqrt2)
            }};
            const std::array<double, 2> frac = {{
                std::clamp(tailModel.tailFrac0, 0.0, 0.99),
                std::clamp(tailModel.tailFrac1, 0.0, 0.99)
            }};
            const std::array<double, 2> scale = {{
                std::max(0.0, tailModel.tailScaleNs0),
                std::max(0.0, tailModel.tailScaleNs1)
            }};
            const std::array<double, 2> shift = {{
                std::max(0.0, tailModel.tailShiftNs0),
                std::max(0.0, tailModel.tailShiftNs1)
            }};
            for (int l = 0; l < 2; ++l) {
                if (!out.channels[l].valid) continue;
                const std::size_t ul = static_cast<std::size_t>(l);
                if (frac[ul] <= 0.0) continue;
                const double thresh = 1.0 - frac[ul];
                if (u[ul] > thresh) {
                    const double w = (u[ul] - thresh) / frac[ul];
                    const double oneMinusW = std::clamp(1.0 - w, 1e-12, 1.0);
                    const double tailDt = shift[ul] - scale[ul] * std::log(oneMinusW);
                    out.channels[l].tCalNs += tailDt;
                }
            }
        }
    }

    out.anchorChannel = selectAnchorChannel(validAboveMip, inputs);
    return out;
}

std::array<RawChannelInput, kNumChannels> TimingCalibrator::emulateDataHardwareTimingOnMC(
    int mcRun,
    int64_t eventID,
    const std::array<RawChannelInput, kNumChannels>& mcInputs,
    int& resolvedDataRunOut,
    const McHardwareEmulationOptions& opts,
    McTargetEraPolicy eraPolicy) const {

    std::array<RawChannelInput, kNumChannels> synInputs{};
    resolvedDataRunOut = -1;

    const EventTimingOutput evtMc = calibrateMCEvent(
        mcRun, eventID, mcInputs, opts.applySmearing, true, eraPolicy, opts.applyCommonMode);
    if (evtMc.resolvedTargetPeriod.empty()) return synInputs;

    int repRun = -1;
    if (opts.representativeDataRun > 0 && isRunCalibrated(opts.representativeDataRun)) {
        repRun = opts.representativeDataRun;
    } else {
        auto itRep = m_periodRepRun.find(evtMc.resolvedTargetPeriod);
        if (itRep != m_periodRepRun.end()) {
            repRun = itRep->second;
        } else {
            repRun = m_fallbackRepRun;
        }
    }
    const RunOffsets* ro = findRunOffsets(repRun);
    if (!ro) return synInputs;
    resolvedDataRunOut = repRun;

    const std::string& dataPeriod = ro->period;
    const double pShift16 = std::clamp(opts.injectShift16NsProb, 0.0, 1.0);

    for (int c = 0; c < kNumChannels; ++c) {
        if (!evtMc.channels[c].valid || !std::isfinite(evtMc.channels[c].tCalNs)) continue;
        double tRefBcid = 0.0;
        double tTrigRelRef = 0.0;
        if (!getChannelRunOffsets(repRun, c, tRefBcid, tTrigRelRef)) continue;

        RawChannelInput& syn = synInputs[c];
        syn.present = true;
        syn.goodStatus = true;
        syn.rawCharge = mcInputs[c].rawCharge;
        syn.width = mcInputs[c].width;
        syn.xMm = mcInputs[c].xMm;
        syn.yMm = mcInputs[c].yMm;
        syn.validPos = mcInputs[c].validPos;
        syn.localTime = mcInputs[c].localTime;
        syn.sigmaScale = mcInputs[c].sigmaScale;
        syn.singlePmtRescued = mcInputs[c].singlePmtRescued;
        syn.pairDiffResidNs = mcInputs[c].pairDiffResidNs;
        syn.isDigitizer2 = opts.applyDig2StatusBit && (c >= 8);
        syn.rawStatus = syn.isDigitizer2 ? static_cast<int>(WaveformStatusBit::TimingShifted) : 0;

        double tBar = 0.0;
        double tw = 0.0;
        double sigDummy = 0.0;
        if (opts.applyDataTofAndTimeWalk && syn.validPos) {
            lookupPoint(dataPeriod, c, syn.xMm, syn.yMm, syn.rawCharge, tBar, tw, sigDummy);
        }

        double t2Syn = evtMc.channels[c].tCalNs + tBar + tw;
        if (pShift16 > 0.0) {
            const uint64_t hProb = splitmix64(
                static_cast<uint64_t>(mcRun) * 0x9e3779b97f4a7c15ULL ^
                static_cast<uint64_t>(eventID) ^
                (static_cast<uint64_t>(c + 400) << 48));
            if (u64ToUniform01(hProb) < pShift16) {
                const uint64_t hSign = splitmix64(hProb ^ 0x517cc1b727220a95ULL);
                t2Syn += ((hSign & 1ULL) != 0ULL) ? +16.0 : -16.0;
            }
        }

        syn.bcidTime = wrapPositiveLhcClock(tRefBcid + t2Syn);
        syn.triggerTime = tTrigRelRef + t2Syn;
    }

    return synInputs;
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
    if (chIdx < 0 || chIdx >= kNumChannels || !std::isfinite(t2Ns) ||
        !std::isfinite(xCenterMm) || !std::isfinite(yCenterMm) ||
        !std::isfinite(radiusMm) || radiusMm <= 0.0) {
        return res;
    }
    const PeriodTofMap* pmap = findPeriodMap(period);
    if (!pmap) return res;

    // Exact closed-form analytical circle-rectangle intersection area over overlapping bounding-box bins only
    const int ixMin = std::max(0, static_cast<int>(std::floor((xCenterMm - radiusMm - kGridMinMm) / kGridStepMm)));
    const int ixMax = std::min(kGridN - 1, static_cast<int>(std::floor((xCenterMm + radiusMm - kGridMinMm) / kGridStepMm)));
    const int iyMin = std::max(0, static_cast<int>(std::floor((yCenterMm - radiusMm - kGridMinMm) / kGridStepMm)));
    const int iyMax = std::min(kGridN - 1, static_cast<int>(std::floor((yCenterMm + radiusMm - kGridMinMm) / kGridStepMm)));

    std::array<double, kGridN * kGridN> binAreas{};
    double totalArea = 0.0;

    if (ixMin <= ixMax && iyMin <= iyMax) {
        for (int ix = ixMin; ix <= ixMax; ++ix) {
            const double u0 = (kGridMinMm + ix * kGridStepMm) - xCenterMm;
            const double u1 = u0 + kGridStepMm;
            for (int iy = iyMin; iy <= iyMax; ++iy) {
                const double v0 = (kGridMinMm + iy * kGridStepMm) - yCenterMm;
                const double v1 = v0 + kGridStepMm;
                const double a = circleRectIntersectionArea(u0, u1, v0, v1, radiusMm);
                if (a > 0.0) {
                    binAreas[static_cast<std::size_t>(ix * kGridN + iy)] = a;
                    totalArea += a;
                }
            }
        }
    }

    if (totalArea <= 0.0) {
        double tBar = 0.0, tw = 0.0, sig = channelMetadata()[chIdx].defaultSigmaNs;
        lookupPoint(period, chIdx, xCenterMm, yCenterMm, qRawPC, tBar, tw, sig);
        res.valid = true;
        res.tBarEffNs = tBar;
        res.sigmaSpatialNs = 0.0;
        res.tCalNs = t2Ns - tBar - tw;
        res.sigmaCalNs = sig;
        return res;
    }

    const auto& meta = channelMetadata();
    const bool isVetoNu = (chIdx == static_cast<int>(TimingChannel::VetoNu0) ||
                           chIdx == static_cast<int>(TimingChannel::VetoNu1));
    double tBarEff = 0.0;
    double sigEff = 0.0;
    for (int ix = ixMin; ix <= ixMax; ++ix) {
        for (int iy = iyMin; iy <= iyMax; ++iy) {
            const int k = ix * kGridN + iy;
            const double area = binAreas[static_cast<std::size_t>(k)];
            if (area <= 0.0) continue;
            const double f = area / totalArea;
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
            if (!std::isfinite(sigK) || sigK < 0.05) {
                sigK = meta[chIdx].defaultSigmaNs;
            }
            sigEff += f * sigK;
        }
    }

    double varSpatial = 0.0;
    for (int ix = ixMin; ix <= ixMax; ++ix) {
        for (int iy = iyMin; iy <= iyMax; ++iy) {
            const int k = ix * kGridN + iy;
            const double area = binAreas[static_cast<std::size_t>(k)];
            if (area <= 0.0) continue;
            const double f = area / totalArea;
            const double diff = pmap->tBar[chIdx][k] - tBarEff;
            varSpatial += f * diff * diff;
        }
    }

    const double tw = evalTimeWalk(*pmap, chIdx, qRawPC);
    res.valid = true;
    res.tBarEffNs = tBarEff;
    res.sigmaSpatialNs = std::sqrt(std::max(0.0, varSpatial));
    res.tCalNs = t2Ns - tBarEff - tw;
    res.sigmaCalNs = std::sqrt(sigEff * sigEff + std::max(0.0, varSpatial));
    return res;
}

EventCovCache TimingCalibrator::buildEventCovarianceCache(
    const EventTimingOutput& evt,
    const TimingCovarianceModel& cov) {

    EventCovCache cache;
    std::array<int, kNumChannels> act{};
    int nAct = 0;
    for (int c = 0; c < kNumChannels; ++c) {
        const double s = evt.channels[c].sigmaCalNs;
        if (std::isfinite(s) && s > 0.0) {
            act[static_cast<std::size_t>(nAct++)] = c;
            cache.validMask |= (1u << c);
        }
    }

    if (cov.isDiagonal()) {
        cache.useCov = false;
        for (int a = 0; a < nAct; ++a) {
            const int c = act[static_cast<std::size_t>(a)];
            const double s = evt.channels[c].sigmaCalNs;
            cache.cov[static_cast<std::size_t>(c * kNumChannels + c)] = s * s;
        }
        return cache;
    }

    cache.useCov = true;
    const auto& meta = channelMetadata();
    const double rhoSt = std::clamp(cov.rhoSameStation, 0.0, 0.95);
    const double rhoPl = std::clamp(cov.rhoSamePlate, rhoSt, 0.98);
    const double oneMinusRhoPl = 1.0 - rhoPl;
    const double rhoPlMinusSt = rhoPl - rhoSt;
    const bool hasBoard = (cov.sigmaSharedBoardNs > 0.0);
    const double sigBoardSq = hasBoard ? (cov.sigmaSharedBoardNs * cov.sigmaSharedBoardNs) : 0.0;
    const bool hasTrack = (cov.sigmaTrackExtrapNs > 0.0);
    const auto* ouPtr = hasTrack ? &getOuTable(cov) : nullptr;
    const bool hasGlobal = (cov.sigmaGlobalCommonNs > 0.0);
    const double sigGlobalSq = hasGlobal ? (cov.sigmaGlobalCommonNs * cov.sigmaGlobalCommonNs) : 0.0;

    for (int a = 0; a < nAct; ++a) {
        const int i = act[static_cast<std::size_t>(a)];
        const double sA = evt.channels[i].sigmaCalNs;
        const int boardA = evt.channels[i].isDigitizer2 ? 1 : 0;
        const TimingStation stA = meta[i].station;
        const int pgA = meta[i].plateGroup;

        for (int b = a; b < nAct; ++b) {
            const int j = act[static_cast<std::size_t>(b)];
            const double sB = evt.channels[j].sigmaCalNs;
            double cVal = 0.0;
            if (i == j) {
                cVal += oneMinusRhoPl * sA * sA;
            }
            if (stA == meta[j].station) {
                cVal += rhoSt * sA * sB;
            }
            if (pgA == meta[j].plateGroup) {
                cVal += rhoPlMinusSt * sA * sB;
            }
            if (hasBoard) {
                const int boardB = evt.channels[j].isDigitizer2 ? 1 : 0;
                if (boardA == boardB) {
                    cVal += sigBoardSq;
                }
            }
            if (hasTrack) {
                cVal += (*ouPtr)[static_cast<std::size_t>(i * kNumChannels + j)];
            }
            if (hasGlobal) {
                cVal += sigGlobalSq;
            }
            cache.cov[static_cast<std::size_t>(i * kNumChannels + j)] = cVal;
            cache.cov[static_cast<std::size_t>(j * kNumChannels + i)] = cVal;
        }
    }
    return cache;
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
        const auto& ou = getOuTable(cov);
        c += ou[static_cast<std::size_t>(chA * kNumChannels + chB)];
    }
    if (cov.sigmaGlobalCommonNs > 0.0) {
        c += cov.sigmaGlobalCommonNs * cov.sigmaGlobalCommonNs;
    }
    return c;
}

double TimingCalibrator::computeDeltaTSigmaCached(
    const EventTimingOutput& evt,
    const EventCovCache& cache,
    const DownstreamRefResult& down,
    int targetCh) {

    if (!down.valid || targetCh < 0 || targetCh >= kNumChannels) return kNaN;
    if (!evt.channels[targetCh].valid || !(evt.channels[targetCh].sigmaCalNs > 0.0)) return kNaN;

    std::array<double, kNumChannels> wTarget{};
    wTarget[static_cast<std::size_t>(targetCh)] = 1.0;
    const double varDt = computeWeightedDiffVarianceFromCov(
        (1u << targetCh), wTarget, down.usedMask, down.glsWeights, cache);
    return std::sqrt(varDt);
}

double TimingCalibrator::computeDeltaTSigma(
    const EventTimingOutput& evt,
    const DownstreamRefResult& down,
    int targetCh,
    const TimingCovarianceModel& cov) {

    if (!down.valid || targetCh < 0 || targetCh >= kNumChannels) return kNaN;
    if (!evt.channels[targetCh].valid || !(evt.channels[targetCh].sigmaCalNs > 0.0)) return kNaN;

    const EventCovCache cache = buildEventCovarianceCache(evt, cov);
    return computeDeltaTSigmaCached(evt, cache, down, targetCh);
}

DownstreamRefResult TimingCalibrator::fitDownstreamReferenceCached(
    const EventTimingOutput& evt,
    const EventCovCache& cache,
    uint32_t allowedMask,
    uint32_t excludeMask) {

    const uint32_t effMask = allowedMask & ~excludeMask;
    const GlsCoreFit core = solveGlsSubsetFromCov(evt, effMask, cache);
    return buildDownstreamRefFromCore(evt, core, cache, true);
}

DownstreamRefResult TimingCalibrator::fitDownstreamReference(
    const EventTimingOutput& evt,
    uint32_t allowedMask,
    uint32_t excludeMask,
    const TimingCovarianceModel& cov) {

    const EventCovCache cache = buildEventCovarianceCache(evt, cov);
    return fitDownstreamReferenceCached(evt, cache, allowedMask, excludeMask);
}

DownstreamRefResult TimingCalibrator::fitDownstreamReferenceModeCached(
    const EventTimingOutput& evt,
    const EventCovCache& cache,
    DownstreamMode mode,
    double leadYAtTrigMm,
    const std::array<RawChannelInput, kNumChannels>* inputs,
    uint32_t allowedMask,
    uint32_t excludeMask) {

    const uint32_t effExclude = computeEffectiveExcludeMask(
        evt, mode, leadYAtTrigMm, inputs, allowedMask, excludeMask);
    const uint32_t effMask = allowedMask & ~effExclude;

    if (mode != DownstreamMode::Trimmed3Sigma) {
        return fitDownstreamReferenceCached(evt, cache, allowedMask, effExclude);
    }

    // Collect valid active channels in strictly ascending channel index order
    std::array<int, kNumChannels> idx{};
    std::array<double, kNumChannels> t{};
    std::array<double, kNumChannels> cDiag{};
    uint32_t curMask = 0u;
    int m = 0;
    const uint32_t candMask = effMask & cache.validMask;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((candMask & (1u << c)) == 0u) continue;
        const auto& cr = evt.channels[c];
        if (!cr.valid || !std::isfinite(cr.tCalNs)) continue;
        idx[static_cast<std::size_t>(m)] = c;
        t[static_cast<std::size_t>(m)] = cr.tCalNs;
        cDiag[static_cast<std::size_t>(m)] = cache.at(c, c);
        curMask |= (1u << c);
        ++m;
    }
    if (m == 0) return DownstreamRefResult{};

    const int initNStations = countDistinctStations(curMask);
    if (m < 3 || initNStations < 2) {
        return buildDownstreamRefFromCore(evt, solveGlsSubsetFromCov(evt, curMask, cache), cache, true);
    }

    // Single Cholesky on initial subset produces exact untrimmedCore, cancellation-free
    // L-derived (W, u, r, g), and Linv = L^{-1}; full P = Linv^T Linv is deferred unless trimmed.
    GlsCoreFit untrimmedCore;
    GlsCholeskyState cholState;
    std::array<double, kNumChannels * kNumChannels> Linv{};
    std::array<double, kNumChannels> pDiag{};
    std::array<double, kNumChannels * kNumChannels> P{};
    bool useSchur = false;
    bool hasFullP = false;
    bool useDiagFast = false;

    if (!cache.useCov) {
        untrimmedCore = solveDiagonalSubset(evt, idx, m, curMask);
        useDiagFast = untrimmedCore.valid;
    } else {
        std::array<double, kNumChannels * kNumChannels> C{};
        std::array<double, kNumChannels * kNumChannels> L{};
        for (int i = 0; i < m; ++i) {
            const int ci = idx[static_cast<std::size_t>(i)];
            C[static_cast<std::size_t>(i * m + i)] = cDiag[static_cast<std::size_t>(i)];
            for (int j = i + 1; j < m; ++j) {
                const int cj = idx[static_cast<std::size_t>(j)];
                const double v = cache.at(ci, cj);
                C[static_cast<std::size_t>(i * m + j)] = v;
                C[static_cast<std::size_t>(j * m + i)] = v;
            }
        }
        if (choleskyDecompose(m, C, L) &&
            solveGlsFromCholeskyFactor(evt, idx, m, curMask, L, untrimmedCore, &cholState)) {
            computeCholeskyInverseFactor(m, L, Linv);
            computePrecisionDiagFromLinv(m, Linv, pDiag);
            useSchur = true;
        } else {
            untrimmedCore = solveDiagonalSubset(evt, idx, m, curMask);
        }
    }

    if (!untrimmedCore.valid) return DownstreamRefResult{};

    // Iterative single-worst > 3.5 sigma GLS LOO outlier removal with strict
    // station-independence preservation (NEVER trims below 2 distinct physical stations).
    uint32_t trimmedMask = 0u;
    int nTrimmed = 0;
    constexpr double kPullThresh = 3.5;
    constexpr double kBorderlineTol = 1e-9;

    for (int step = 0; step < 3 && m >= 3; ++step) {
        int worstC = -1;
        int worstA = -1;
        double worstPull = kPullThresh;
        bool worstExact = true;

        if (useSchur) {
            double W = 0.0;
            std::array<double, kNumChannels> u{};
            std::array<double, kNumChannels> r{};
            std::array<double, kNumChannels> g{};
            bool stepSchurOk = false;

            if (!hasFullP) {
                // step == 0 (>95% of events): use exact cancellation-free L-derived state & pDiag
                W = cholState.W;
                u = cholState.u;
                r = cholState.r;
                g = cholState.g;
                stepSchurOk = (W > 0.0 && std::isfinite(W) && std::isfinite(untrimmedCore.t0Ns));
            } else {
                // step >= 1: use downdated precision matrix P with cancellation guard against trace(P)
                double traceP = 0.0;
                for (int a = 0; a < m; ++a) {
                    const double pAA = P[static_cast<std::size_t>(a * m + a)];
                    pDiag[static_cast<std::size_t>(a)] = pAA;
                    traceP += pAA;
                    double sum = 0.0;
                    for (int b = 0; b < m; ++b) {
                        sum += P[static_cast<std::size_t>(a * m + b)];
                    }
                    u[static_cast<std::size_t>(a)] = sum;
                    W += sum;
                }
                if (traceP > 0.0 && std::isfinite(traceP) &&
                    W > 1e-3 * traceP && std::isfinite(W)) {
                    const double tRef = t[0];
                    double uDt = 0.0;
                    for (int a = 0; a < m; ++a) {
                        uDt += u[static_cast<std::size_t>(a)] * (t[static_cast<std::size_t>(a)] - tRef);
                    }
                    const double t0 = tRef + uDt / W;
                    if (std::isfinite(t0)) {
                        for (int a = 0; a < m; ++a) {
                            r[static_cast<std::size_t>(a)] = t[static_cast<std::size_t>(a)] - t0;
                        }
                        for (int a = 0; a < m; ++a) {
                            double sum = 0.0;
                            for (int b = 0; b < m; ++b) {
                                sum += P[static_cast<std::size_t>(a * m + b)] *
                                       r[static_cast<std::size_t>(b)];
                            }
                            g[static_cast<std::size_t>(a)] = sum;
                        }
                        stepSchurOk = true;
                    }
                }
            }

            if (stepSchurOk) {
                for (int a = 0; a < m; ++a) {
                    const int c = idx[static_cast<std::size_t>(a)];
                    const uint32_t remMask = curMask & ~(1u << c);
                    // Station-preserving invariant: never collapse multi-station reference to 1 station
                    if (countDistinctStations(remMask) < 2) continue;

                    const double pAA = pDiag[static_cast<std::size_t>(a)];
                    const double uA = u[static_cast<std::size_t>(a)];
                    const double gA = g[static_cast<std::size_t>(a)];
                    const double denom = W * pAA - uA * uA;

                    double pull = kNaN;
                    bool isExact = false;
                    if (pAA > 1e-18 && std::isfinite(pAA) &&
                        denom > 1e-4 * W * pAA && std::isfinite(denom)) {
                        // Exact unconditional LOO GLS formulas:
                        //   Delta_c = W * P_aa - u_a^2
                        //   r_c     = (t_c - t0) + (u_a * g_a) / Delta_c
                        //   Var_c   = max(1e-12, C_aa + (2 * u_a - P_aa) / Delta_c)
                        const double resLoo = r[static_cast<std::size_t>(a)] + (uA * gA) / denom;
                        const double cAA = cDiag[static_cast<std::size_t>(a)];
                        const double varRaw = cAA + (2.0 * uA - pAA) / denom;
                        if (std::isfinite(resLoo) && std::isfinite(varRaw) && varRaw > 1e-4 * cAA) {
                            const double sigLoo = std::sqrt(std::max(1e-12, varRaw));
                            if (sigLoo > 0.0 && std::isfinite(sigLoo)) {
                                pull = std::abs(resLoo) / sigLoo;
                            }
                        }
                    }

                    if (!std::isfinite(pull) || std::abs(pull - kPullThresh) < kBorderlineTol) {
                        pull = computeExactLooPullFromCov(evt, remMask, c, cache);
                        isExact = true;
                    }
                    if (!std::isfinite(pull)) continue;

                    if (worstC >= 0 && std::abs(pull - worstPull) < kBorderlineTol) {
                        if (!worstExact) {
                            const uint32_t worstRem = curMask & ~(1u << worstC);
                            const double exW = computeExactLooPullFromCov(evt, worstRem, worstC, cache);
                            if (std::isfinite(exW)) {
                                worstPull = exW;
                                worstExact = true;
                            }
                        }
                        if (!isExact) {
                            pull = computeExactLooPullFromCov(evt, remMask, c, cache);
                            isExact = true;
                        }
                        if (!std::isfinite(pull)) continue;
                    }

                    if (pull > worstPull) {
                        worstPull = pull;
                        worstC = c;
                        worstA = a;
                        worstExact = isExact;
                    }
                }
            } else {
                useSchur = false;
            }
        }

        if (!useSchur && useDiagFast) {
            std::array<double, kNumChannels> w{};
            double sumW = 0.0;
            const double tRef = t[0];
            double sumWDt = 0.0;
            for (int a = 0; a < m; ++a) {
                const double s2 = cDiag[static_cast<std::size_t>(a)];
                const double wi = 1.0 / s2;
                w[static_cast<std::size_t>(a)] = wi;
                sumW += wi;
                sumWDt += wi * (t[static_cast<std::size_t>(a)] - tRef);
            }
            const double t0 = (sumW > 0.0 && std::isfinite(sumW)) ? (tRef + sumWDt / sumW) : kNaN;
            for (int a = 0; a < m; ++a) {
                const int c = idx[static_cast<std::size_t>(a)];
                const uint32_t remMask = curMask & ~(1u << c);
                if (countDistinctStations(remMask) < 2) continue;

                const double wA = w[static_cast<std::size_t>(a)];
                const double wRem = sumW - wA;
                double pull = kNaN;
                bool isExact = false;
                if (std::isfinite(t0) && wRem > 1e-4 * sumW && std::isfinite(wRem)) {
                    const double dt = t[static_cast<std::size_t>(a)] - t0;
                    const double shift = (wA * dt) / wRem;
                    const double resLoo = dt + shift;
                    const double varRaw = cDiag[static_cast<std::size_t>(a)] + 1.0 / wRem;
                    if (std::isfinite(resLoo) && std::isfinite(varRaw)) {
                        const double sigLoo = std::sqrt(std::max(1e-12, varRaw));
                        if (sigLoo > 0.0 && std::isfinite(sigLoo)) {
                            pull = std::abs(resLoo) / sigLoo;
                        }
                    }
                }
                if (!std::isfinite(pull) || std::abs(pull - kPullThresh) < kBorderlineTol) {
                    pull = computeExactLooPullFromCov(evt, remMask, c, cache);
                    isExact = true;
                }
                if (!std::isfinite(pull)) continue;

                if (worstC >= 0 && std::abs(pull - worstPull) < kBorderlineTol) {
                    if (!worstExact) {
                        const uint32_t worstRem = curMask & ~(1u << worstC);
                        const double exW = computeExactLooPullFromCov(evt, worstRem, worstC, cache);
                        if (std::isfinite(exW)) {
                            worstPull = exW;
                            worstExact = true;
                        }
                    }
                    if (!isExact) {
                        pull = computeExactLooPullFromCov(evt, remMask, c, cache);
                        isExact = true;
                    }
                    if (!std::isfinite(pull)) continue;
                }

                if (pull > worstPull) {
                    worstPull = pull;
                    worstC = c;
                    worstA = a;
                    worstExact = isExact;
                }
            }
        } else if (!useSchur) {
            for (int a = 0; a < m; ++a) {
                const int c = idx[static_cast<std::size_t>(a)];
                const uint32_t remMask = curMask & ~(1u << c);
                if (countDistinctStations(remMask) < 2) continue;
                const double pull = computeExactLooPullFromCov(evt, remMask, c, cache);
                if (!std::isfinite(pull)) continue;
                if (pull > worstPull) {
                    worstPull = pull;
                    worstC = c;
                    worstA = a;
                }
            }
        }

        if (worstC < 0) break;

        curMask &= ~(1u << worstC);
        trimmedMask |= (1u << worstC);
        ++nTrimmed;

        if (step + 1 < 3 && m - 1 >= 3) {
            if (useSchur) {
                if (!hasFullP) {
                    computePrecisionFromLinv(m, Linv, P);
                    hasFullP = true;
                }
                const double pAA = P[static_cast<std::size_t>(worstA * m + worstA)];
                if (pAA > 1e-18 && std::isfinite(pAA)) {
                    const int mNew = m - 1;
                    std::array<double, kNumChannels * kNumChannels> Pnew{};
                    int rNew = 0;
                    for (int i = 0; i < m; ++i) {
                        if (i == worstA) continue;
                        const double pIA = P[static_cast<std::size_t>(i * m + worstA)];
                        int cNew = rNew;
                        for (int j = i; j < m; ++j) {
                            if (j == worstA) continue;
                            const double pJA = P[static_cast<std::size_t>(j * m + worstA)];
                            const double val = P[static_cast<std::size_t>(i * m + j)] - (pIA * pJA) / pAA;
                            Pnew[static_cast<std::size_t>(rNew * mNew + cNew)] = val;
                            Pnew[static_cast<std::size_t>(cNew * mNew + rNew)] = val;
                            ++cNew;
                        }
                        ++rNew;
                    }
                    P = Pnew;
                } else {
                    useSchur = false;
                }
            }
            for (int k = worstA; k + 1 < m; ++k) {
                idx[static_cast<std::size_t>(k)] = idx[static_cast<std::size_t>(k + 1)];
                t[static_cast<std::size_t>(k)] = t[static_cast<std::size_t>(k + 1)];
                cDiag[static_cast<std::size_t>(k)] = cDiag[static_cast<std::size_t>(k + 1)];
            }
        }
        --m;
    }

    // Fast path (>95% of events): 0 channels trimmed -> build diagnostics ONCE from untrimmedCore
    if (nTrimmed == 0) {
        return buildDownstreamRefFromCore(evt, untrimmedCore, cache, true);
    }

    // Trimmed path (<5% of events): exact Cholesky on final curMask for bit-identical final fit
    const GlsCoreFit finalCore = solveGlsSubsetFromCov(evt, curMask, cache);
    DownstreamRefResult cur = buildDownstreamRefFromCore(evt, finalCore, cache, false);

    // Preserve full untrimmed diagnostics alongside final trimmed fit
    cur.nUsedUntrimmed = untrimmedCore.nUsed;
    cur.nStationsUntrimmed = initNStations;
    cur.nTrimmed = nTrimmed;
    cur.untrimmedMask = untrimmedCore.usedMask;
    cur.trimmedMask = trimmedMask;
    cur.t0UntrimmedNs = untrimmedCore.t0Ns;
    cur.sigmaT0UntrimmedNs = untrimmedCore.sigmaT0Ns;
    cur.chi2Untrimmed = untrimmedCore.chi2;
    cur.ndofUntrimmed = untrimmedCore.ndof;
    cur.trimShiftNs = cur.t0Ns - untrimmedCore.t0Ns;

    double untrimmedChSpreadDummy = 0.0;
    computeSpreadsFromCov(
        evt, untrimmedCore.usedMask, cache, cur.maxStationSpreadUntrimmedNs, untrimmedChSpreadDummy);

    const uint32_t uFrontMask = untrimmedCore.usedMask & frontDownstreamMask();
    const uint32_t uBackMask = untrimmedCore.usedMask & backDownstreamMask(true);
    const GlsCoreFit uFrontFit = solveGlsSubsetFromCov(evt, uFrontMask, cache);
    const GlsCoreFit uBackFit = solveGlsSubsetFromCov(evt, uBackMask, cache);
    if (uFrontFit.valid && uBackFit.valid) {
        cur.splitUntrimmedValid = true;
        cur.splitDiffUntrimmedNs = uFrontFit.t0Ns - uBackFit.t0Ns;
        const double varUSplit = computeWeightedDiffVarianceFromCov(
            uFrontFit.usedMask, uFrontFit.weights, uBackFit.usedMask, uBackFit.weights, cache);
        cur.splitPullUntrimmed = std::abs(cur.splitDiffUntrimmedNs) / std::sqrt(varUSplit);
    } else {
        cur.splitUntrimmedValid = false;
        cur.splitDiffUntrimmedNs = kNaN;
        cur.splitPullUntrimmed = kNaN;
    }

    cur.passesStationGuard = passesDownstreamRefGuard(cur, &evt);
    return cur;
}

DownstreamRefResult TimingCalibrator::fitDownstreamReferenceMode(
    const EventTimingOutput& evt,
    DownstreamMode mode,
    double leadYAtTrigMm,
    const std::array<RawChannelInput, kNumChannels>* inputs,
    uint32_t allowedMask,
    uint32_t excludeMask,
    const TimingCovarianceModel& cov) {

    const EventCovCache cache = buildEventCovarianceCache(evt, cov);
    return fitDownstreamReferenceModeCached(
        evt, cache, mode, leadYAtTrigMm, inputs, allowedMask, excludeMask);
}

DownstreamRefResult TimingCalibrator::fitDownstreamReferenceModeBruteForceForTest(
    const EventTimingOutput& evt,
    DownstreamMode mode,
    double leadYAtTrigMm,
    const std::array<RawChannelInput, kNumChannels>* inputs,
    uint32_t allowedMask,
    uint32_t excludeMask,
    const TimingCovarianceModel& cov) {

    uint32_t effExclude = computeEffectiveExcludeMask(
        evt, mode, leadYAtTrigMm, inputs, allowedMask, excludeMask);

    const DownstreamRefResult untrimmed = fitDownstreamReferenceBruteForce(evt, allowedMask, effExclude, cov);
    if (mode != DownstreamMode::Trimmed3Sigma || !untrimmed.valid ||
        untrimmed.nUsed < 3 || untrimmed.nStationsUsed < 2) {
        return untrimmed;
    }

    DownstreamRefResult cur = untrimmed;
    uint32_t trimmedMask = 0u;
    int nTrimmed = 0;

    for (int step = 0; step < 3 && cur.nUsed >= 3; ++step) {
        int worstC = -1;
        double worstPull = 3.5;
        for (int c = 0; c < kNumChannels; ++c) {
            if ((cur.usedMask & (1u << c)) == 0u) continue;
            const uint32_t remMask = cur.usedMask & ~(1u << c);
            if (countDistinctStations(remMask) < 2) continue;

            const auto loo = fitDownstreamReferenceBruteForce(evt, allowedMask, effExclude | (1u << c), cov);
            if (!loo.valid) continue;
            std::array<double, kNumChannels> wTarget{};
            wTarget[static_cast<std::size_t>(c)] = 1.0;
            const double varLoo = computeWeightedDiffVarianceBruteForce(
                evt, (1u << c), wTarget, loo.usedMask, loo.glsWeights, cov);
            const double sigLoo = std::sqrt(varLoo);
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
        cur = fitDownstreamReferenceBruteForce(evt, allowedMask, effExclude, cov);
    }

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

PairedDownstreamAB TimingCalibrator::fitDownstreamReferencePairedABCached(
    const EventTimingOutput& evt,
    const EventCovCache& cache,
    DownstreamMode mode,
    double leadYAtTrigMm,
    const std::array<RawChannelInput, kNumChannels>* inputs,
    uint32_t excludeMask) {

    PairedDownstreamAB ab;
    ab.withPS23 = fitDownstreamReferenceModeCached(
        evt, cache, mode, leadYAtTrigMm, inputs, defaultDownstreamMask(), excludeMask);
    ab.legacyNoPS23 = fitDownstreamReferenceModeCached(
        evt, cache, mode, leadYAtTrigMm, inputs, legacyNoPreshower23DownstreamMask(), excludeMask);
    ab.bothValid = ab.withPS23.valid && ab.legacyNoPS23.valid;
    ab.deltaNUsed = ab.withPS23.nUsed - ab.legacyNoPS23.nUsed;
    ab.deltaNStations = ab.withPS23.nStationsUsed - ab.legacyNoPS23.nStationsUsed;
    if (ab.bothValid) {
        ab.deltaT0Ns = ab.withPS23.t0Ns - ab.legacyNoPS23.t0Ns;
        ab.deltaSigmaT0Ns = ab.withPS23.sigmaT0Ns - ab.legacyNoPS23.sigmaT0Ns;
    }
    return ab;
}

PairedDownstreamAB TimingCalibrator::fitDownstreamReferencePairedAB(
    const EventTimingOutput& evt,
    DownstreamMode mode,
    double leadYAtTrigMm,
    const std::array<RawChannelInput, kNumChannels>* inputs,
    uint32_t excludeMask,
    const TimingCovarianceModel& cov) {

    const EventCovCache cache = buildEventCovarianceCache(evt, cov);
    return fitDownstreamReferencePairedABCached(
        evt, cache, mode, leadYAtTrigMm, inputs, excludeMask);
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

    if (cfg.rejectEventUnwrapAnomaly) {
        if (!cfg.ignoreBcidPhaseAnomaly) {
            if (down.postTrimUnwrapAnomaly) {
                return false;
            }
            if (evt != nullptr && (evt->anchorBcidPhaseAnomaly || evt->dig2ShiftAnomaly)) {
                return false;
            }
        } else {
            if (evt != nullptr) {
                const PostTrimUnwrapFlags ptFlags = computePostTrimUnwrapFlags(*evt, down.usedMask);
                if (ptFlags.postTrimUnwrapAnomalyPhaseFree) {
                    return false;
                }
            } else if (down.postTrimUnwrapAnomalyPhaseFree) {
                return false;
            }
        }
    }
    return true;
}

BackwardHypoResult TimingCalibrator::evaluateBackwardHypothesisCached(
    const EventTimingOutput& evt,
    const EventCovCache& cache,
    const DownstreamRefResult& down,
    bool active0,
    bool active1) {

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
    if (down.valid && c0.valid) res.sigmaDt0Ns = computeDeltaTSigmaCached(evt, cache, down, i0);
    if (down.valid && c1.valid) res.sigmaDt1Ns = computeDeltaTSigmaCached(evt, cache, down, i1);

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
    const GlsCoreFit vnFit = solveGlsSubsetFromCov(evt, vnMask, cache);
    if (!vnFit.valid) return res;

    const double dtComb = vnFit.t0Ns - down.t0Ns;
    const double varComb = computeWeightedDiffVarianceFromCov(
        vnFit.usedMask, vnFit.weights, down.usedMask, down.glsWeights, cache);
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

BackwardHypoResult TimingCalibrator::evaluateBackwardHypothesis(
    const EventTimingOutput& evt,
    const DownstreamRefResult& down,
    bool active0,
    bool active1,
    const TimingCovarianceModel& cov) {

    const EventCovCache cache = buildEventCovarianceCache(evt, cov);
    return evaluateBackwardHypothesisCached(evt, cache, down, active0, active1);
}

BackwardHypoResult TimingCalibrator::evaluateBackwardHypothesisCone(
    const EventTimingOutput& evt,
    const DownstreamRefResult& down,
    const std::string& period,
    double q0, double x0, double y0,
    double q1, double x1, double y1,
    double radiusMm,
    bool active0,
    bool active1,
    const TimingCovarianceModel& cov) const {

    EventTimingOutput evtCone = evt;
    const int i0 = static_cast<int>(TimingChannel::VetoNu0);
    const int i1 = static_cast<int>(TimingChannel::VetoNu1);
    auto applyConeLayer = [&](int chIdx, bool active, double q, double x, double y) {
        if (!active || !evtCone.channels[chIdx].valid) return;
        const bool isMcCh = std::isnan(evtCone.channels[chIdx].t1Ns);
        if (isMcCh) {
            // MC tCalNs already carries calibrated t0Mc + deltaCommonNs + Cholesky smear + tail copula:
            // preserve tCalNs verbatim so common-mode cancels against down.t0Ns, and fold spatial variance in quadrature.
            const RegionCalibResult r = calibrateCircularRegion(period, chIdx, 0.0, q, x, y, radiusMm);
            if (r.valid && std::isfinite(r.sigmaSpatialNs) && r.sigmaSpatialNs >= 0.0 &&
                std::isfinite(evtCone.channels[chIdx].sigmaCalNs) && evtCone.channels[chIdx].sigmaCalNs > 0.0) {
                evtCone.channels[chIdx].sigmaCalNs =
                    std::hypot(evtCone.channels[chIdx].sigmaCalNs, r.sigmaSpatialNs);
            }
        } else if (std::isfinite(evtCone.channels[chIdx].t2Ns)) {
            const RegionCalibResult r = calibrateCircularRegion(
                period, chIdx, evtCone.channels[chIdx].t2Ns, q, x, y, radiusMm);
            if (r.valid && std::isfinite(r.tCalNs) && std::isfinite(r.sigmaCalNs) && r.sigmaCalNs > 0.0) {
                evtCone.channels[chIdx].tCalNs = r.tCalNs;
                evtCone.channels[chIdx].sigmaCalNs = r.sigmaCalNs;
            }
        }
    };
    applyConeLayer(i0, active0, q0, x0, y0);
    applyConeLayer(i1, active1, q1, x1, y1);
    return evaluateBackwardHypothesis(evtCone, down, active0, active1, cov);
}

DownstreamRefResult TimingCalibrator::fitLeaveOneOutArrival(
    const EventTimingOutput& evt,
    int targetCh,
    uint32_t allowedMask,
    const TimingCovarianceModel& cov) {
    return fitDownstreamReference(evt, allowedMask, (1u << targetCh), cov);
}

std::array<LeaveOneOutChannelResult, kNumChannels> TimingCalibrator::fitAllLeaveOneOutPullsCached(
    const EventTimingOutput& evt,
    const EventCovCache& cache,
    uint32_t allowedMask) {

    std::array<LeaveOneOutChannelResult, kNumChannels> out{};
    std::array<int, kNumChannels> idx{};
    std::array<double, kNumChannels> t{};
    std::array<double, kNumChannels> cDiag{};
    uint32_t activeMask = 0u;
    int m = 0;
    const uint32_t candMask = allowedMask & cache.validMask;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((candMask & (1u << c)) == 0u) continue;
        const auto& cr = evt.channels[c];
        if (!cr.valid || !std::isfinite(cr.tCalNs)) continue;
        idx[static_cast<std::size_t>(m)] = c;
        t[static_cast<std::size_t>(m)] = cr.tCalNs;
        cDiag[static_cast<std::size_t>(m)] = cache.at(c, c);
        activeMask |= (1u << c);
        ++m;
    }
    if (m == 0) return out;

    auto populateFromFit = [&](int c, const GlsCoreFit& loo) {
        LeaveOneOutChannelResult& item = out[static_cast<std::size_t>(c)];
        if (!loo.valid) return;
        item.valid = true;
        item.nUsed = loo.nUsed;
        item.t0LooNs = loo.t0Ns;
        item.sigmaT0LooNs = loo.sigmaT0Ns;
        const auto& cr = evt.channels[c];
        if (cr.valid && std::isfinite(cr.tCalNs) && cr.sigmaCalNs > 0.0) {
            std::array<double, kNumChannels> wTarget{};
            wTarget[static_cast<std::size_t>(c)] = 1.0;
            const double varDiff = computeWeightedDiffVarianceFromCov(
                (1u << c), wTarget, loo.usedMask, loo.weights, cache);
            const double sigDiff = std::sqrt(varDiff);
            item.residualNs = cr.tCalNs - loo.t0Ns;
            item.sigmaDiffNs = sigDiff;
            if (sigDiff > 0.0 && std::isfinite(sigDiff)) {
                item.pull = item.residualNs / sigDiff;
            }
        }
    };

    auto fillExactChannel = [&](int c) {
        const GlsCoreFit loo = solveGlsSubsetFromCov(evt, activeMask & ~(1u << c), cache);
        populateFromFit(c, loo);
    };

    GlsCoreFit fullCore;
    if (m == 1) {
        fullCore = solveGlsSubsetFromCov(evt, activeMask, cache);
    } else if (m == 2) {
        fullCore = solveGlsSubsetFromCov(evt, activeMask, cache);
        for (int a = 0; a < 2; ++a) {
            const int c = idx[static_cast<std::size_t>(a)];
            const int other = idx[static_cast<std::size_t>(1 - a)];
            LeaveOneOutChannelResult& item = out[static_cast<std::size_t>(c)];
            item.valid = true;
            item.nUsed = 1;
            item.t0LooNs = t[static_cast<std::size_t>(1 - a)];
            item.sigmaT0LooNs = std::sqrt(std::max(1e-12, cDiag[static_cast<std::size_t>(1 - a)]));
            item.residualNs = t[static_cast<std::size_t>(a)] - item.t0LooNs;
            const double cOff = cache.at(c, other);
            const double varDiff = std::max(
                1e-12,
                (cDiag[static_cast<std::size_t>(a)] - cOff) +
                    (cDiag[static_cast<std::size_t>(1 - a)] - cOff));
            item.sigmaDiffNs = std::sqrt(varDiff);
            if (item.sigmaDiffNs > 0.0 && std::isfinite(item.sigmaDiffNs)) {
                item.pull = item.residualNs / item.sigmaDiffNs;
            }
        }
    } else if (!cache.useCov) {
        fullCore = solveDiagonalSubset(evt, idx, m, activeMask);
        std::array<double, kNumChannels> w{};
        double sumW = 0.0;
        const double tRef = t[0];
        double sumWDt = 0.0;
        for (int a = 0; a < m; ++a) {
            const double wi = 1.0 / cDiag[static_cast<std::size_t>(a)];
            w[static_cast<std::size_t>(a)] = wi;
            sumW += wi;
            sumWDt += wi * (t[static_cast<std::size_t>(a)] - tRef);
        }
        const double t0 = (sumW > 0.0 && std::isfinite(sumW)) ? (tRef + sumWDt / sumW) : kNaN;
        for (int a = 0; a < m; ++a) {
            const int c = idx[static_cast<std::size_t>(a)];
            const double wA = w[static_cast<std::size_t>(a)];
            const double wRem = sumW - wA;
            if (std::isfinite(t0) && wRem > 1e-4 * sumW && std::isfinite(wRem)) {
                const double dt = t[static_cast<std::size_t>(a)] - t0;
                const double shift = (wA * dt) / wRem;
                const double t0Loo = t0 - shift;
                const double sigT0Loo = 1.0 / std::sqrt(wRem);
                const double resLoo = dt + shift;
                const double varRaw = cDiag[static_cast<std::size_t>(a)] + 1.0 / wRem;
                if (std::isfinite(t0Loo) && std::isfinite(sigT0Loo) &&
                    std::isfinite(resLoo) && std::isfinite(varRaw)) {
                    const double sigDiff = std::sqrt(std::max(1e-12, varRaw));
                    if (sigDiff > 0.0 && std::isfinite(sigDiff)) {
                        LeaveOneOutChannelResult& item = out[static_cast<std::size_t>(c)];
                        item.valid = true;
                        item.nUsed = m - 1;
                        item.t0LooNs = t0Loo;
                        item.sigmaT0LooNs = sigT0Loo;
                        item.residualNs = resLoo;
                        item.sigmaDiffNs = sigDiff;
                        item.pull = resLoo / sigDiff;
                        continue;
                    }
                }
            }
            fillExactChannel(c);
        }
    } else {
        std::array<double, kNumChannels * kNumChannels> C{};
        std::array<double, kNumChannels * kNumChannels> L{};
        for (int i = 0; i < m; ++i) {
            const int ci = idx[static_cast<std::size_t>(i)];
            C[static_cast<std::size_t>(i * m + i)] = cDiag[static_cast<std::size_t>(i)];
            for (int j = i + 1; j < m; ++j) {
                const int cj = idx[static_cast<std::size_t>(j)];
                const double v = cache.at(ci, cj);
                C[static_cast<std::size_t>(i * m + j)] = v;
                C[static_cast<std::size_t>(j * m + i)] = v;
            }
        }
        bool schurReady = false;
        GlsCholeskyState cholState;
        std::array<double, kNumChannels> pDiag{};
        if (choleskyDecompose(m, C, L) &&
            solveGlsFromCholeskyFactor(evt, idx, m, activeMask, L, fullCore, &cholState)) {
            std::array<double, kNumChannels * kNumChannels> Linv{};
            computeCholeskyInverseFactor(m, L, Linv);
            computePrecisionDiagFromLinv(m, Linv, pDiag);
            schurReady = (cholState.W > 0.0 && std::isfinite(cholState.W) &&
                          std::isfinite(fullCore.t0Ns));
        } else {
            fullCore = solveDiagonalSubset(evt, idx, m, activeMask);
        }

        if (schurReady) {
            const double W = cholState.W;
            const double t0 = fullCore.t0Ns;
            for (int a = 0; a < m; ++a) {
                const int c = idx[static_cast<std::size_t>(a)];
                const double pAA = pDiag[static_cast<std::size_t>(a)];
                const double uA = cholState.u[static_cast<std::size_t>(a)];
                const double gA = cholState.g[static_cast<std::size_t>(a)];
                const double denom = W * pAA - uA * uA;
                if (pAA > 1e-18 && std::isfinite(pAA) &&
                    denom > 1e-4 * W * pAA && std::isfinite(denom)) {
                    const double shift = (uA * gA) / denom;
                    const double t0Loo = t0 - shift;
                    const double sigT0Loo = std::sqrt(pAA / denom);
                    const double resLoo = cholState.r[static_cast<std::size_t>(a)] + shift;
                    const double cAA = cDiag[static_cast<std::size_t>(a)];
                    const double varRaw = cAA + (2.0 * uA - pAA) / denom;
                    if (std::isfinite(t0Loo) && std::isfinite(sigT0Loo) &&
                        std::isfinite(resLoo) && std::isfinite(varRaw) &&
                        varRaw > 1e-4 * cAA) {
                        const double sigDiff = std::sqrt(std::max(1e-12, varRaw));
                        if (sigDiff > 0.0 && std::isfinite(sigDiff)) {
                            LeaveOneOutChannelResult& item = out[static_cast<std::size_t>(c)];
                            item.valid = true;
                            item.nUsed = m - 1;
                            item.t0LooNs = t0Loo;
                            item.sigmaT0LooNs = sigT0Loo;
                            item.residualNs = resLoo;
                            item.sigmaDiffNs = sigDiff;
                            item.pull = resLoo / sigDiff;
                            continue;
                        }
                    }
                }
                fillExactChannel(c);
            }
        } else {
            for (int a = 0; a < m; ++a) {
                fillExactChannel(idx[static_cast<std::size_t>(a)]);
            }
        }
    }

    // For channels outside activeMask, LOO subset equals activeMask itself (reuse fullCore)
    if (fullCore.valid) {
        for (int c = 0; c < kNumChannels; ++c) {
            if ((activeMask & (1u << c)) != 0u) continue;
            populateFromFit(c, fullCore);
        }
    }
    return out;
}

std::array<LeaveOneOutChannelResult, kNumChannels> TimingCalibrator::fitAllLeaveOneOutPulls(
    const EventTimingOutput& evt,
    uint32_t allowedMask,
    const TimingCovarianceModel& cov) {

    const EventCovCache cache = buildEventCovarianceCache(evt, cov);
    return fitAllLeaveOneOutPullsCached(evt, cache, allowedMask);
}

SpeedFitResult TimingCalibrator::fitSpeedAndArrivalCached(
    const EventTimingOutput& evt,
    const EventCovCache& cache,
    uint32_t allowedMask) {

    SpeedFitResult res;
    const auto& meta = channelMetadata();
    std::array<int, kNumChannels> idx{};
    int m = 0;

    const uint32_t candMask = allowedMask & cache.validMask;
    for (int c = 0; c < kNumChannels; ++c) {
        if ((candMask & (1u << c)) == 0u) continue;
        const auto& cr = evt.channels[c];
        if (!cr.valid || !cr.aboveMip || !std::isfinite(cr.tCalNs)) {
            continue;
        }
        idx[static_cast<std::size_t>(m++)] = c;
    }

    if (m < 3) return res;

    std::array<double, kNumChannels> y1{};
    std::array<double, kNumChannels> yz{};
    std::array<double, kNumChannels> yt{};

    bool useCholesky = cache.useCov;
    if (useCholesky) {
        std::array<double, kNumChannels * kNumChannels> C{};
        std::array<double, kNumChannels * kNumChannels> L{};
        for (int a = 0; a < m; ++a) {
            const int ca = idx[static_cast<std::size_t>(a)];
            C[static_cast<std::size_t>(a * m + a)] = cache.at(ca, ca);
            for (int b = a + 1; b < m; ++b) {
                const int cb = idx[static_cast<std::size_t>(b)];
                const double v = cache.at(ca, cb);
                C[static_cast<std::size_t>(a * m + b)] = v;
                C[static_cast<std::size_t>(b * m + a)] = v;
            }
        }
        if (choleskyDecompose(m, C, L)) {
            std::array<double, kNumChannels> v1{};
            std::array<double, kNumChannels> vz{};
            std::array<double, kNumChannels> vt{};
            for (int a = 0; a < m; ++a) {
                const int c = idx[static_cast<std::size_t>(a)];
                v1[static_cast<std::size_t>(a)] = 1.0;
                vz[static_cast<std::size_t>(a)] = meta[c].zMeters;
                vt[static_cast<std::size_t>(a)] = evt.channels[c].tCalNs;
            }
            choleskyForward(m, L, v1, y1);
            choleskyForward(m, L, vz, yz);
            choleskyForward(m, L, vt, yt);
        } else {
            useCholesky = false;
        }
    }

    if (!useCholesky) {
        for (int a = 0; a < m; ++a) {
            const int c = idx[static_cast<std::size_t>(a)];
            const double invS = 1.0 / evt.channels[c].sigmaCalNs;
            y1[static_cast<std::size_t>(a)] = invS;
            yz[static_cast<std::size_t>(a)] = meta[c].zMeters * invS;
            yt[static_cast<std::size_t>(a)] = evt.channels[c].tCalNs * invS;
        }
    }

    double A00 = 0.0;
    double A01 = 0.0;
    double A11 = 0.0;
    double b0 = 0.0;
    double b1 = 0.0;
    for (int a = 0; a < m; ++a) {
        const std::size_t ua = static_cast<std::size_t>(a);
        A00 += y1[ua] * y1[ua];
        A01 += y1[ua] * yz[ua];
        A11 += yz[ua] * yz[ua];
        b0 += y1[ua] * yt[ua];
        b1 += yz[ua] * yt[ua];
    }

    const double det = A00 * A11 - A01 * A01;
    if (!(det > 1e-12) || !std::isfinite(det)) return res;

    const double t0 = (A11 * b0 - A01 * b1) / det;
    const double sRel = (A00 * b1 - A01 * b0) / det;
    const double varT0 = A11 / det;
    const double varS = A00 / det;
    if (!std::isfinite(t0) || !std::isfinite(sRel) || !std::isfinite(varT0) || !std::isfinite(varS)) {
        return res;
    }

    double chi2 = 0.0;
    for (int a = 0; a < m; ++a) {
        const std::size_t ua = static_cast<std::size_t>(a);
        const double rw = yt[ua] - t0 * y1[ua] - sRel * yz[ua];
        chi2 += rw * rw;
    }

    const double invC = 1.0 / kSpeedOfLightMPerNs;
    const double invV = sRel + invC;
    const double beta = (invV > 1e-9) ? (invC / invV) : 99.0;

    res.valid = true;
    res.nUsed = m;
    res.t0Ns = t0;
    res.sigmaT0Ns = std::sqrt(std::max(0.0, varT0));
    res.sRelNsPerM = sRel;
    res.beta = beta;
    res.sigmaBeta = (invV > 1e-9) ? (beta * beta / invC) * std::sqrt(std::max(0.0, varS)) : 0.0;
    res.chi2 = chi2;
    res.ndof = m - 2;
    return res;
}

SpeedFitResult TimingCalibrator::fitSpeedAndArrival(
    const EventTimingOutput& evt,
    uint32_t allowedMask,
    const TimingCovarianceModel& cov) {

    const EventCovCache cache = buildEventCovarianceCache(evt, cov);
    return fitSpeedAndArrivalCached(evt, cache, allowedMask);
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
