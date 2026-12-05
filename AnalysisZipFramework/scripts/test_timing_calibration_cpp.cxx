#include "TimingCalibration.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace TimingCalib;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

void requireNear(double got, double expected, double tol, const std::string& msg) {
    if (!std::isfinite(got) || std::abs(got - expected) > tol) {
        std::cerr << "[FAIL] " << msg << " (got=" << got << ", expected=" << expected
                  << ", diff=" << std::abs(got - expected) << ", tol=" << tol << ")\n";
        std::exit(1);
    }
}

// Independent dense Gauss-Jordan matrix inversion for analytical GLS verification
std::vector<std::vector<double>> invertMatrix(std::vector<std::vector<double>> A) {
    const size_t n = A.size();
    std::vector<std::vector<double>> I(n, std::vector<double>(n, 0.0));
    for (size_t i = 0; i < n; ++i) I[i][i] = 1.0;

    for (size_t col = 0; col < n; ++col) {
        size_t piv = col;
        for (size_t r = col + 1; r < n; ++r) {
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        }
        require(std::abs(A[piv][col]) > 1e-14, "Singular covariance matrix in test inversion");
        std::swap(A[col], A[piv]);
        std::swap(I[col], I[piv]);
        const double invPiv = 1.0 / A[col][col];
        for (size_t j = 0; j < n; ++j) {
            A[col][j] *= invPiv;
            I[col][j] *= invPiv;
        }
        for (size_t r = 0; r < n; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            for (size_t j = 0; j < n; ++j) {
                A[r][j] -= f * A[col][j];
                I[r][j] -= f * I[col][j];
            }
        }
    }
    return I;
}

void setCalCh(EventTimingOutput& evt, TimingChannel ch, double tCal, double sigma, bool dig2 = false) {
    auto& c = evt.channels[static_cast<int>(ch)];
    c.valid = true;
    c.aboveMip = true;
    c.tCalNs = tCal;
    c.sigmaCalNs = sigma;
    c.isDigitizer2 = dig2;
}

void testAudit003StatusHelpers() {
    // AUDIT-003 exact status bit verification: 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 516, 528, -1, 1024
    struct Case {
        int st;
        bool goodTiming;
        bool goodChargeNoOv;
        bool goodChargeAllowOv;
        WaveformValidityReason reason;
    };
    const std::vector<Case> cases = {
        {0,    true,  true,  true,  WaveformValidityReason::Ok},
        {1,    false, true,  true,  WaveformValidityReason::ThresholdFailed},
        {2,    false, true,  true,  WaveformValidityReason::SecondaryPulse},
        {4,    false, false, true,  WaveformValidityReason::WaveOverflow},
        {8,    false, false, false, WaveformValidityReason::BaselineFailed},
        {16,   false, true,  true,  WaveformValidityReason::FitFailed},       // GFIT_FAILED (NOT secondary!)
        {32,   false, true,  true,  WaveformValidityReason::FitFailed},       // CBFIT_FAILED
        {64,   false, false, false, WaveformValidityReason::ClockInvalid},
        {128,  false, false, false, WaveformValidityReason::MissingOrInvalid},
        {256,  false, false, false, WaveformValidityReason::MissingOrInvalid},
        {512,  true,  true,  true,  WaveformValidityReason::Ok},              // TIMING_SHIFTED (Digitizer-2)
        {516,  false, false, true,  WaveformValidityReason::WaveOverflow},    // 512 | 4
        {528,  false, true,  true,  WaveformValidityReason::FitFailed},       // 512 | 16
        {-1,   false, false, false, WaveformValidityReason::NegativeSentinel},
        {1024, false, false, false, WaveformValidityReason::UnknownFlag},
    };
    for (const auto& tc : cases) {
        require(TimingCalibrator::isGoodTimingWaveformStatus(tc.st) == tc.goodTiming,
                "isGoodTimingWaveformStatus mismatch for status=" + std::to_string(tc.st));
        require(TimingCalibrator::isGoodWaveformStatus(tc.st) == tc.goodTiming,
                "isGoodWaveformStatus mismatch for status=" + std::to_string(tc.st));
        require(TimingCalibrator::isGoodRawChargeReferenceStatus(tc.st) == tc.goodTiming,
                "isGoodRawChargeReferenceStatus mismatch for status=" + std::to_string(tc.st));
        require(TimingCalibrator::isGoodChargeWaveformStatus(tc.st, false) == tc.goodChargeNoOv,
                "isGoodChargeWaveformStatus(false) mismatch for status=" + std::to_string(tc.st));
        require(TimingCalibrator::isGoodChargeWaveformStatus(tc.st, true) == tc.goodChargeAllowOv,
                "isGoodChargeWaveformStatus(true) mismatch for status=" + std::to_string(tc.st));
        require(TimingCalibrator::classifyWaveformStatus(tc.st) == tc.reason,
                "classifyWaveformStatus mismatch for status=" + std::to_string(tc.st));
    }
    require(TimingCalibrator::isDigitizer2Status(512) && TimingCalibrator::isDigitizer2Status(528),
            "isDigitizer2Status should detect bit 512");
    require(!TimingCalibrator::isDigitizer2Status(0) && !TimingCalibrator::isDigitizer2Status(16),
            "isDigitizer2Status should be false when bit 512 unset");
    std::cout << "[PASS] AUDIT-003 WaveformStatus helpers (15 status bitmasks verified)\n";
}

void testAudit005Counterexamples() {
    // Counterexample 1: Stage 218 exact 2-channel same-station (-2.49, -2.49) ns
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::VetoNu0, +2.49, 0.53);
        setCalCh(evt, TimingChannel::VetoNu1, +2.49, 0.54);
        setCalCh(evt, TimingChannel::Veto20,  -2.49, 0.25);
        setCalCh(evt, TimingChannel::Veto21,  -2.49, 0.25);

        const auto down = TimingCalibrator::fitDownstreamReferenceMode(
            evt, DownstreamMode::Trimmed3Sigma);
        require(down.valid, "2-ch same-station still produces numeric fit");
        require(down.nUsed == 2, "2-ch same-station nUsed == 2");
        require(down.nStationsUsed == 1, "2-ch same-station MUST report nStationsUsed == 1");
        require(!down.splitValid, "2-ch same-station has no independent Front/Back split");
        require(!down.passesStationGuard, "2-ch same-station (-2.49,-2.49) MUST be rejected by passesStationGuard");
        require(!TimingCalibrator::passesDownstreamRefGuard(down, &evt, DownstreamRefGuardConfig::zeroMuonStrict()),
                "2-ch same-station MUST be rejected by zeroMuonStrict");
        // Verify GLS inflates sigmaT0 relative to naive diagonal 0.25/sqrt(2) = 0.176777
        require(down.sigmaT0Ns > 0.25 / std::sqrt(2.0) + 0.01,
                "GLS sigmaT0Ns on same-station pair must exceed independent 0.25/sqrt(2)");
    }

    // Counterexample 2: Stage 218 3-channel LOO counterexample with 2 same-station shifted + 1 genuine prompt
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::VetoNu0,    +2.49, 0.53);
        setCalCh(evt, TimingChannel::VetoNu1,    +2.49, 0.54);
        setCalCh(evt, TimingChannel::Veto20,     -2.49, 0.25);
        setCalCh(evt, TimingChannel::Veto21,     -2.49, 0.25);
        setCalCh(evt, TimingChannel::Preshower0, +2.49, 0.25);

        const auto down = TimingCalibrator::fitDownstreamReferenceMode(
            evt, DownstreamMode::Trimmed3Sigma);
        // Station-preserving LOO trim MUST NEVER drop Preshower0 and leave only Veto2!
        require(down.nStationsUsed == 2, "Station-preserving LOO must preserve >= 2 distinct stations");
        require((down.usedMask & TimingCalibrator::channelBit(TimingChannel::Preshower0)) != 0u,
                "Genuine prompt Preshower0 must NOT be dropped to leave 1 station!");
        require(std::abs(down.t0Ns - (-2.49)) > 1.0, "t0Ns must NOT collapse to -2.49 ns");
        require(down.splitValid && std::abs(down.splitDiffNs - (-4.98)) < 1e-6,
                "Front-vs-Back split must expose exact -4.98 ns discrepancy");
        require(down.maxStationSpreadNs > 4.9, "maxStationSpreadNs must expose 4.98 ns spread");
        require(!down.passesStationGuard, "3-ch LOO counterexample MUST be rejected by passesStationGuard");
    }

    // Counterexample 3: 3-channel across 3 distinct stations (Veto10=-2.49, Veto20=-2.49, Preshower0=+2.49)
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::VetoNu0,    +2.49, 0.53);
        setCalCh(evt, TimingChannel::VetoNu1,    +2.49, 0.54);
        setCalCh(evt, TimingChannel::Veto10,     -2.49, 0.25);
        setCalCh(evt, TimingChannel::Veto20,     -2.49, 0.25);
        setCalCh(evt, TimingChannel::Preshower0, +2.49, 0.25);

        const auto down = TimingCalibrator::fitDownstreamReferenceMode(
            evt, DownstreamMode::Trimmed3Sigma);
        require(down.nTrimmed == 1, "3-station discordant event trimmed 1 channel");
        require(std::abs(down.trimShiftNs) > 1.0, "Untrimmed diagnostic must expose large trimShiftNs");
        require(down.maxStationSpreadUntrimmedNs > 4.9, "maxStationSpreadUntrimmedNs must expose 4.98 ns");
        require(down.splitUntrimmedValid && std::abs(down.splitDiffUntrimmedNs - (-4.98)) < 1e-6,
                "Untrimmed splitDiff must expose -4.98 ns Front-vs-Back conflict");
        require(!down.splitValid, "Post-trim split collapsed when Back station was dropped");
        require(!down.passesStationGuard, "3-station aggressive LOO trim MUST be rejected by passesStationGuard");
    }

    // Counterexample 4: 2-channel Front-only coherent shift (Veto10=-2.49, Veto20=-2.49)
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::Veto10, -2.49, 0.25);
        setCalCh(evt, TimingChannel::Veto20, -2.49, 0.25);
        const auto down = TimingCalibrator::fitDownstreamReferenceMode(
            evt, DownstreamMode::Trimmed3Sigma);
        require(down.nStationsUsed == 2 && !down.splitValid, "Front-only 2-station has no Back confirmation");
        require(!down.passesStationGuard, "2-ch Front-only coherent shift MUST be rejected");
    }

    // Counterexample 5: 2-channel Front+Back shifted coherently to -2.49 ns -> rejected by zeroMuonStrict
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::Veto20,     -2.49, 0.25);
        setCalCh(evt, TimingChannel::Preshower0, -2.49, 0.25);
        const auto down = TimingCalibrator::fitDownstreamReferenceMode(
            evt, DownstreamMode::Trimmed3Sigma);
        require(!TimingCalibrator::passesDownstreamRefGuard(down, &evt, DownstreamRefGuardConfig::zeroMuonStrict()),
                "Coherent -2.49 ns Front+Back shift MUST be rejected by zeroMuonStrict (|t0| >= 1.5 ns)");
    }

    // Positive control: genuine 5-station event + 1 noisy outlier (+6.0 ns on Veto11)
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::Veto10,     +0.05, 0.23);
        setCalCh(evt, TimingChannel::Veto11,     +6.00, 0.23); // single-channel noisy outlier
        setCalCh(evt, TimingChannel::Veto20,     -0.04, 0.23);
        setCalCh(evt, TimingChannel::Timing01,   +0.02, 0.35);
        setCalCh(evt, TimingChannel::Preshower0, -0.06, 0.28);
        setCalCh(evt, TimingChannel::Muon0,      +0.08, 0.25);
        const auto down = TimingCalibrator::fitDownstreamReferenceMode(
            evt, DownstreamMode::Trimmed3Sigma);
        require(down.valid && down.nTrimmed == 1, "Single outlier in 5-station event should be trimmed");
        require((down.trimmedMask & TimingCalibrator::channelBit(TimingChannel::Veto11)) != 0u,
                "Noisy Veto11 should be the trimmed channel");
        require(down.nStationsUsed == 5, "All 5 distinct stations still represented");
        require(down.splitValid && std::abs(down.splitDiffNs) < 0.25, "Front and Back halves agree closely");
        require(down.passesStationGuard, "Clean 5-station event with 1 trimmed noise hit MUST pass station guard");
        require(TimingCalibrator::passesDownstreamRefGuard(down, &evt, DownstreamRefGuardConfig::zeroMuonStrict()),
                "Clean 5-station event MUST pass zeroMuonStrict");
    }

    std::cout << "[PASS] AUDIT-005 Coherent-shift 2-ch/3-ch LOO counterexamples rejected & positive control passed\n";
}

void testGlsAnalyticalPropagation() {
    EventTimingOutput evt;
    setCalCh(evt, TimingChannel::VetoNu0,    +4.50, 0.53, false);
    setCalCh(evt, TimingChannel::VetoNu1,    +4.80, 0.54, false);
    setCalCh(evt, TimingChannel::Veto10,     -0.12, 0.23, false);
    setCalCh(evt, TimingChannel::Veto20,     +0.08, 0.23, false);
    setCalCh(evt, TimingChannel::Veto21,     +0.15, 0.24, false);
    setCalCh(evt, TimingChannel::Timing01,   -0.05, 0.35, true);
    setCalCh(evt, TimingChannel::Preshower0, +0.20, 0.28, false);
    setCalCh(evt, TimingChannel::Preshower2, +0.25, 0.30, true); // same physical plate as PS0!
    setCalCh(evt, TimingChannel::Muon0,      -0.09, 0.25, true);

    const std::vector<int> downChs = {
        static_cast<int>(TimingChannel::Veto10),
        static_cast<int>(TimingChannel::Veto20),
        static_cast<int>(TimingChannel::Veto21),
        static_cast<int>(TimingChannel::Timing01),
        static_cast<int>(TimingChannel::Preshower0),
        static_cast<int>(TimingChannel::Preshower2),
        static_cast<int>(TimingChannel::Muon0),
    };
    const size_t m = downChs.size();

    // Test both without and with global common-mode variance sigmaGlobalCommonNs = 0.315 ns
    TimingCovarianceModel cov0 = TimingCovarianceModel::defaultGls();
    cov0.sigmaGlobalCommonNs = 0.0;
    TimingCovarianceModel covCM = cov0;
    covCM.sigmaGlobalCommonNs = 0.315;

    const auto d0 = TimingCalibrator::fitDownstreamReference(evt, TimingCalibrator::defaultDownstreamMask(), 0u, cov0);
    const auto dCM = TimingCalibrator::fitDownstreamReference(evt, TimingCalibrator::defaultDownstreamMask(), 0u, covCM);

    // Independent analytical GLS calculation using dense matrix inversion
    std::vector<std::vector<double>> C(m, std::vector<double>(m, 0.0));
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < m; ++j) {
            C[i][j] = TimingCalibrator::computeChannelCovariance(downChs[i], downChs[j], evt, cov0);
        }
    }
    const auto Cinv = invertMatrix(C);
    std::vector<double> u(m, 0.0);
    double W = 0.0;
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < m; ++j) u[i] += Cinv[i][j];
        W += u[i];
    }
    std::vector<double> alpha(m, 0.0);
    double t0Ref = 0.0;
    for (size_t i = 0; i < m; ++i) {
        alpha[i] = u[i] / W;
        t0Ref += alpha[i] * evt.channels[downChs[i]].tCalNs;
        requireNear(d0.glsWeights[downChs[i]], alpha[i], 1e-12, "GLS weight alpha_i");
    }
    double chi2Ref = 0.0;
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < m; ++j) {
            chi2Ref += (evt.channels[downChs[i]].tCalNs - t0Ref) * Cinv[i][j] *
                       (evt.channels[downChs[j]].tCalNs - t0Ref);
        }
    }

    requireNear(d0.t0Ns, t0Ref, 1e-12, "GLS t0Ns vs analytical");
    requireNear(d0.sigmaT0Ns, 1.0 / std::sqrt(W), 1e-12, "GLS sigmaT0Ns vs analytical");
    requireNear(d0.chi2, chi2Ref, 1e-11, "GLS chi2 vs analytical");

    // Analytical Var(dt_0) = C_kk + alpha^T C_DD alpha - 2 C_kD alpha
    const int k = static_cast<int>(TimingChannel::VetoNu0);
    double ckk = TimingCalibrator::computeChannelCovariance(k, k, evt, cov0);
    double aCa = 0.0;
    double ckDa = 0.0;
    for (size_t i = 0; i < m; ++i) {
        ckDa += TimingCalibrator::computeChannelCovariance(k, downChs[i], evt, cov0) * alpha[i];
        for (size_t j = 0; j < m; ++j) {
            aCa += alpha[i] * C[i][j] * alpha[j];
        }
    }
    const double sigDtExact = std::sqrt(ckk + aCa - 2.0 * ckDa);
    const double sigDtGot = TimingCalibrator::computeDeltaTSigma(evt, d0, k, cov0);
    requireNear(sigDtGot, sigDtExact, 1e-12, "computeDeltaTSigma vs sqrt(C_kk + a^T C_DD a - 2 C_kD a)");
    require(ckDa > 0.0, "Cross-covariance C_kD alpha must be strictly non-zero under defaultGls");

    // Exact global common-mode invariance checks!
    requireNear(dCM.t0Ns, d0.t0Ns, 1e-12, "Global common mode leaves t0Ns invariant");
    requireNear(dCM.chi2, d0.chi2, 1e-11, "Global common mode leaves chi2 invariant");
    requireNear(dCM.sigmaT0Ns * dCM.sigmaT0Ns, d0.sigmaT0Ns * d0.sigmaT0Ns + 0.315 * 0.315, 1e-12,
                "Global common mode adds exact sigma_cm^2 to Var(t0_down)");
    const double sigDtCM = TimingCalibrator::computeDeltaTSigma(evt, dCM, k, covCM);
    requireNear(sigDtCM, sigDtExact, 1e-12, "Global common mode cancels identically in sigma(dt_k)");
    requireNear(dCM.splitSigmaNs, d0.splitSigmaNs, 1e-12, "Global common mode cancels identically in splitSigmaNs");

    // Diagonal model recovers exact naive inverse-variance formula
    const auto dDiag = TimingCalibrator::fitDownstreamReference(evt, TimingCalibrator::defaultDownstreamMask(), 0u, TimingCovarianceModel::diagonal());
    const double sigDtDiag = TimingCalibrator::computeDeltaTSigma(evt, dDiag, k, TimingCovarianceModel::diagonal());
    requireNear(sigDtDiag, std::hypot(evt.channels[k].sigmaCalNs, dDiag.sigmaT0Ns), 1e-13,
                "Diagonal model matches hypot(sigma_k, sigma_t0)");

    // Backward hypothesis full covariance propagation check
    const auto back = TimingCalibrator::evaluateBackwardHypothesis(evt, d0, true, true, cov0);
    require(back.valid && back.nValidLayers == 2, "Backward hypothesis valid for 2 active layers");
    requireNear(back.sigmaDt0Ns, sigDtExact, 1e-12, "BackwardHypo sigmaDt0Ns matches analytical");
    require(back.sigmaDtCombNs > 0.0 && std::isfinite(back.zComb), "BackwardHypo GLS sigmaDtCombNs valid");

    // Paired A/B PS2/3 comparison check
    const auto ab = TimingCalibrator::fitDownstreamReferencePairedAB(evt, DownstreamMode::AllValid);
    require(ab.bothValid, "Paired A/B valid");
    require(ab.deltaNUsed == 1, "Paired A/B reflects +1 channel from Preshower2");
    require(ab.deltaNStations == 0, "Preshower2 is on the same Preshower station -> deltaNStations == 0");

    std::cout << "[PASS] AUDIT-005b GLS analytical covariance, common-mode invariance & paired PS2/3 A/B verified\n";
}

void testUnwrapAndFiveRuns(const TimingCalibrator& calib) {
    // Representative 5 runs across 2022-2026 (Stage 218 audit table)
    const std::vector<int> runs = {7918, 11613, 16023, 20012, 22489};
    const std::vector<TimingChannel> baseChs = {
        TimingChannel::VetoNu0, TimingChannel::Veto10, TimingChannel::Veto20,
        TimingChannel::Timing01, TimingChannel::Preshower0
    };

    for (int r : runs) {
        require(calib.isRunCalibrated(r), "Representative run must be calibrated: " + std::to_string(r));
        std::array<RawChannelInput, kNumChannels> inputs{};
        for (TimingChannel ch : baseChs) {
            const int c = static_cast<int>(ch);
            double bRef = 0.0, gRef = 0.0;
            require(calib.getChannelRunOffsets(r, c, bRef, gRef),
                    "Offsets missing for run " + std::to_string(r) + " ch " + std::to_string(c));
            inputs[c].present = true;
            inputs[c].goodStatus = true;
            inputs[c].rawStatus = 0;
            inputs[c].bcidTime = bRef;
            inputs[c].triggerTime = gRef;
            inputs[c].rawCharge = 100.0;
            inputs[c].xMm = 0.0;
            inputs[c].yMm = -20.0;
            inputs[c].validPos = true;
        }

        // 1) Baseline nominal event -> clean unwrap, 0 anomalies
        {
            const auto out = calib.calibrateDataEvent(r, inputs, false, true);
            require(out.anchorChannel == static_cast<int>(TimingChannel::Timing01), "Nominal anchor Timing01");
            require(!out.anchorReassigned && !out.anchorBcidPhaseAnomaly && !out.unwrapInterStationAnomaly &&
                    !out.hasSuspect16NsShift && !out.dig2ShiftAnomaly,
                    "Nominal prompt event must have zero unwrap anomalies");
            requireNear(out.channels[static_cast<int>(TimingChannel::VetoNu0)].t2Ns, 0.0, 1e-9, "Nominal VN0 t2 == 0");
        }

        // 2) Single-sided +16 ns on BCID only -> rejected (rUnwrap == kDig2AliasPhaseNs = 8.950741 ns > kQuarterClockPeriodNs)
        {
            auto in2 = inputs;
            in2[static_cast<int>(TimingChannel::VetoNu0)].bcidTime += 16.0;
            const auto out = calib.calibrateDataEvent(r, in2, false, true);
            const auto& vn = out.channels[static_cast<int>(TimingChannel::VetoNu0)];
            require(!vn.valid && vn.unwrapFailed, "Single-sided +16 ns BCID must fail unwrap");
            requireNear(vn.rUnwrapNs, kDig2AliasPhaseNs, 1e-9,
                        "Single-sided +16 ns rUnwrap == kDig2AliasPhaseNs (8.950741 ns)");
        }

        // 3) Coherent +16 ns on BOTH BCID & Trig of one downstream channel (Preshower0) -> detected!
        {
            auto in3 = inputs;
            const int iPs = static_cast<int>(TimingChannel::Preshower0);
            in3[iPs].bcidTime += 16.0;
            in3[iPs].triggerTime += 16.0;
            const auto out = calib.calibrateDataEvent(r, in3, false, true);
            require(out.channels[iPs].near16NsShift, "Coherent +16 ns downstream shift sets near16NsShift");
            require(out.channels[iPs].stationUnwrapAnomaly, "Coherent +16 ns downstream shift sets stationUnwrapAnomaly");
            require(out.unwrapInterStationAnomaly && out.hasSuspect16NsShift,
                    "Coherent +16 ns downstream shift flagged at event level");
            const auto down = TimingCalibrator::fitDownstreamReferenceMode(out, DownstreamMode::Trimmed3Sigma);
            require(!TimingCalibrator::passesDownstreamRefGuard(down, &out),
                    "Event with inter-station +16 ns unwrap anomaly MUST be rejected by guard");
        }

        // 4) Coherent +16 ns on ANCHOR (Timing01) while 3 other downstream stations stay nominal -> anchor reassigned!
        {
            auto in4 = inputs;
            const int iT01 = static_cast<int>(TimingChannel::Timing01);
            in4[iT01].bcidTime += 16.0;
            in4[iT01].triggerTime += 16.0;
            const auto out = calib.calibrateDataEvent(r, in4, false, true);
            require(out.anchorReassigned, "Shifted anchor among >=3 stations MUST be reassigned to consensus");
            require(out.anchorChannel != iT01, "Reassigned anchor must not be the shifted Timing01");
            requireNear(out.channels[static_cast<int>(TimingChannel::VetoNu0)].t2Ns, 0.0, 1e-9,
                        "Reassigned anchor prevents -1 BCID bunch flip on VetoNu0!");
        }

        // 5) Global +16 ns shift on ALL channels simultaneously -> caught by anchorBcidPhaseAnomaly!
        {
            auto in5 = inputs;
            for (TimingChannel ch : baseChs) {
                const int c = static_cast<int>(ch);
                in5[c].bcidTime += 16.0;
                in5[c].triggerTime += 16.0;
            }
            const auto out = calib.calibrateDataEvent(r, in5, false, true);
            require(out.anchorBcidPhaseAnomaly && out.hasSuspect16NsShift,
                    "Global +16 ns shift on all channels MUST trigger anchorBcidPhaseAnomaly & hasSuspect16NsShift");
            const auto down = TimingCalibrator::fitDownstreamReferenceMode(out, DownstreamMode::Trimmed3Sigma);
            require(!TimingCalibrator::passesDownstreamRefGuard(down, &out),
                    "Global +16 ns shift MUST be rejected by guard");
        }

        // 6) Digitizer-2 (status=512) uncompensated -16 ns shift vs Digitizer-1 -> caught by dig2ShiftAnomaly!
        {
            auto in6 = inputs;
            const int iPs = static_cast<int>(TimingChannel::Preshower0);
            in6[iPs].rawStatus = 512;
            in6[iPs].isDigitizer2 = true;
            in6[iPs].bcidTime -= 16.0;
            in6[iPs].triggerTime -= 16.0;
            const auto out = calib.calibrateDataEvent(r, in6, false, true);
            require(out.dig2ShiftAnomaly && out.hasSuspect16NsShift,
                    "Uncompensated -16 ns Digitizer-2 shift MUST trigger dig2ShiftAnomaly");
            requireNear(out.dig2MinusDig1TrigNs, -16.0, 1e-9, "dig2MinusDig1TrigNs == -16.0 ns");
        }
    }

    std::cout << "[PASS] AUDIT-005d Anti-BCID unwrap +16 ns / anchor / global / Dig-2 tests verified across 5 runs\n";
}

void testAudit006PeriodsRunsAndMcCommonMode(const TimingCalibrator& calib) {
    // Unified 2023/2024 boundary at 14000
    require(TimingCalibrator::periodForDataRun(9999) == "2022", "9999 -> 2022");
    require(TimingCalibrator::periodForDataRun(10000) == "2023", "10000 -> 2023");
    require(TimingCalibrator::periodForDataRun(13000) == "2023", "13000 -> 2023 (unified 14000 boundary!)");
    require(TimingCalibrator::periodForDataRun(13999) == "2023", "13999 -> 2023");
    require(TimingCalibrator::periodForDataRun(14000) == "2024_preCaloNu", "14000 -> 2024_preCaloNu");
    require(TimingCalibrator::periodForDataRun(15821) == "2024_CaloNu", "15821 -> 2024_CaloNu");
    require(TimingCalibrator::periodForDataRun(16924) == "2024_CaloNu", "16924 -> 2024_CaloNu");
    require(TimingCalibrator::periodForDataRun(16925) == "2024_postCaloNu", "16925 -> 2024_postCaloNu");
    require(TimingCalibrator::periodForDataRun(18500) == "2025", "18500 -> 2025");
    require(TimingCalibrator::periodForDataRun(21500) == "2026", "21500 -> 2026");

    // Missing runs 20009 & 20270 explicitly tracked as excluded (zero_nt_entries_in_phys)
    for (int mr : {20009, 20270}) {
        require(!calib.isRunCalibrated(mr), "Empty run must not be in calibrated runs: " + std::to_string(mr));
        require(calib.isRunExcluded(mr), "Empty run must be explicitly marked excluded: " + std::to_string(mr));
        require(calib.runExclusionReason(mr) == "zero_nt_entries_in_phys",
                "Exclusion reason must be zero_nt_entries_in_phys for run " + std::to_string(mr));
    }

    // MC 2025-2026 upgrade era policy: MatchedGeometryOnly NEVER silently extrapolates mc24 to 2025/2026
    int n25Bridge = 0, n26Bridge = 0;
    for (int64_t ev = 0; ev < 2000; ++ev) {
        const auto mInfo = TimingCalibrator::targetDataPeriodInfoForMC(200094, ev, McTargetEraPolicy::MatchedGeometryOnly);
        require(!mInfo.isUpgradeEraExtrapolated, "MatchedGeometryOnly must never flag extrapolated");
        require(mInfo.period == "2024_preCaloNu" || mInfo.period == "2024_postCaloNu",
                "MatchedGeometryOnly must keep mc24 within 2024 periods");

        const auto bInfo = TimingCalibrator::targetDataPeriodInfoForMC(200094, ev, McTargetEraPolicy::Explicit2025_2026Bridge);
        if (bInfo.period == "2025") {
            require(bInfo.isUpgradeEraExtrapolated, "Explicit bridge to 2025 MUST set isUpgradeEraExtrapolated=true");
            ++n25Bridge;
        } else if (bInfo.period == "2026") {
            require(bInfo.isUpgradeEraExtrapolated, "Explicit bridge to 2026 MUST set isUpgradeEraExtrapolated=true");
            ++n26Bridge;
        } else {
            require(!bInfo.isUpgradeEraExtrapolated, "2024 target within bridge must have extrapolated=false");
        }
    }
    require(n25Bridge > 900 && n26Bridge > 200, "Explicit2025_2026Bridge must sample 2025 and 2026 by lumi weights");

    // MC common-mode smearing: fixes sigma(t0_down) (~0.116 -> ~0.336 ns) while keeping dt invariant!
    const int mcRun = 210010; // fluka_mc24
    // Build ideal unsmeared MC localtimes matching family t_mc_ref for 6 stations
    std::array<RawChannelInput, kNumChannels> mcIn{};
    const std::vector<TimingChannel> mcChs = {
        TimingChannel::VetoNu0, TimingChannel::VetoNu1,
        TimingChannel::Veto10, TimingChannel::Veto20, TimingChannel::Veto21,
        TimingChannel::Timing01, TimingChannel::Preshower0, TimingChannel::Preshower1
    };
    // Probe t2Ns == 0 reference by running unsmeared calibration once with dummy localTime=800
    for (TimingChannel ch : mcChs) {
        const int c = static_cast<int>(ch);
        mcIn[c].present = true;
        mcIn[c].goodStatus = true;
        mcIn[c].localTime = 800.0;
        mcIn[c].rawCharge = (ch == TimingChannel::Preshower0 || ch == TimingChannel::Preshower1) ? 6.0 : 90.0;
        mcIn[c].xMm = 0.0;
        mcIn[c].yMm = -20.0;
        mcIn[c].validPos = true;
    }
    const auto probe0 = calib.calibrateMCEvent(mcRun, 1, mcIn, false, true);
    for (TimingChannel ch : mcChs) {
        const int c = static_cast<int>(ch);
        if (probe0.channels[c].valid) {
            mcIn[c].localTime -= probe0.channels[c].t2Ns; // shift so exact unsmeared t0Mc == 0.0 ns
        }
    }

    const auto cmPre = calib.periodCommonMode("2024_preCaloNu");
    const auto cmPost = calib.periodCommonMode("2024_postCaloNu");
    require(cmPre.sigmaCommonNs > 0.15 && cmPre.sigmaCommonNs < 0.36,
            "2024_preCaloNu sigmaCommonNs within physical range (0.15, 0.36) ns");
    require(std::abs(cmPre.muCommonNs) < 0.25,
            "2024_preCaloNu |muCommonNs| within physical range < 0.25 ns");
    require(cmPost.sigmaCommonNs > 0.15 && cmPost.sigmaCommonNs < 0.36,
            "2024_postCaloNu sigmaCommonNs within physical range (0.15, 0.36) ns");
    require(std::abs(cmPost.muCommonNs) < 0.25,
            "2024_postCaloNu |muCommonNs| within physical range < 0.25 ns");

    // Disable VetoNuTailModel on a local copy so pure-Gaussian sigDt closure works on both
    // Stage 219 (tail disabled) and Stage 221+ (tail enabled) calibration JSONs.
    TimingCalibrator calibNoTail = calib;
    VetoNuTailModel noTail{};
    noTail.enabled = false;
    calibNoTail.setPeriodVetoNuTailModel("2024_preCaloNu", noTail);
    calibNoTail.setPeriodVetoNuTailModel("2024_postCaloNu", noTail);

    const int N = 15000;
    double sumT0Indep = 0.0, sumT0SqIndep = 0.0;
    double sumT0Cm = 0.0, sumT0SqCm = 0.0;
    double maxDtDiff = 0.0;
    double sumDtCm = 0.0, sumDtSqCm = 0.0;
    double sumSmearVn0Sq = 0.0;
    double sumExpMuCm = 0.0, sumExpMuCmSq = 0.0, sumExpSigCmSq = 0.0;
    const auto diagCov = TimingCovarianceModel::diagonal();

    for (int i = 0; i < N; ++i) {
        const auto eInd = calibNoTail.calibrateMCEvent(mcRun, i, mcIn, true, true, McTargetEraPolicy::MatchedGeometryOnly, false);
        const auto eCm  = calibNoTail.calibrateMCEvent(mcRun, i, mcIn, true, true, McTargetEraPolicy::MatchedGeometryOnly, true);
        const auto dInd = TimingCalibrator::fitDownstreamReference(eInd, TimingCalibrator::defaultDownstreamMask(), 0u, diagCov);
        const auto dCm  = TimingCalibrator::fitDownstreamReference(eCm, TimingCalibrator::defaultDownstreamMask(), 0u, diagCov);
        require(dInd.valid && dCm.valid, "MC synthetic downstream fit valid");

        const auto cmEv = calibNoTail.periodCommonMode(eCm.resolvedTargetPeriod);
        sumExpMuCm += cmEv.muCommonNs;
        sumExpMuCmSq += cmEv.muCommonNs * cmEv.muCommonNs;
        sumExpSigCmSq += cmEv.sigmaCommonNs * cmEv.sigmaCommonNs;

        sumT0Indep += dInd.t0Ns;
        sumT0SqIndep += dInd.t0Ns * dInd.t0Ns;
        sumT0Cm += dCm.t0Ns;
        sumT0SqCm += dCm.t0Ns * dCm.t0Ns;

        const double dtInd = eInd.channels[0].tCalNs - dInd.t0Ns;
        const double dtCm  = eCm.channels[0].tCalNs - dCm.t0Ns;
        maxDtDiff = std::max(maxDtDiff, std::abs(dtCm - dtInd));
        sumDtCm += dtCm;
        sumDtSqCm += dtCm * dtCm;
        require(std::isnan(eCm.channels[0].t1Ns), "MC t1Ns MUST be NaN (never overloaded with sigmaSmear)");
        requireNear(eCm.channels[0].tCalNoSmearNs, eCm.channels[0].t2Ns, 1e-12,
                    "MC tCalNoSmearNs equals pre-smear t2Ns");
        sumSmearVn0Sq += eCm.channels[0].sigmaSmearNs * eCm.channels[0].sigmaSmearNs;
    }

    const double muInd = sumT0Indep / N;
    const double sigInd = std::sqrt(sumT0SqIndep / N - muInd * muInd);
    const double muCm = sumT0Cm / N;
    const double sigCm = std::sqrt(sumT0SqCm / N - muCm * muCm);
    const double muDt = sumDtCm / N;
    const double sigDt = std::sqrt(sumDtSqCm / N - muDt * muDt);
    const double expSigDt = std::sqrt(sumSmearVn0Sq / N + sigInd * sigInd);
    const double expMuCm = sumExpMuCm / N;
    const double varMuCm = std::max(0.0, sumExpMuCmSq / N - expMuCm * expMuCm);
    const double expSigCm = std::sqrt(sigInd * sigInd + sumExpSigCmSq / N + varMuCm);

    require(sigInd > 0.09 && sigInd < 0.15, "Independent-only MC sigma(t0_down) reproduces ~0.11-0.13 ns deficit");
    requireNear(sigCm, expSigCm, 0.015, "Common-mode MC sigma(t0_down) matches configured period_common_mode");
    requireNear(muCm, expMuCm, 0.015, "Common-mode MC mu(t0_down) matches configured period_common_mode");
    require(maxDtDiff < 1e-11, "Common-mode smearing cancels identically in VetoNu0_dt!");
    requireNear(sigDt, expSigDt, 0.015, "VetoNu0_dt width matches analytical smeared width");

    std::cout << "[PASS] AUDIT-006 & P2 MC Common-Mode: sigma(t0) " << sigInd << " -> " << sigCm
              << " ns (mu=" << muCm << " ns), max |dt_cm - dt_indep|=" << maxDtDiff
              << " ns, sigma(dt0)=" << sigDt << " ns\n";
}

void testStage220LhcClockPeriod(const TimingCalibrator& calib) {
    requireNear(kLhcClockFrequencyMHz, 40.07897, 1e-12, "Exact Calypso LHC clock frequency 40.07897 MHz");
    requireNear(kLhcClockPeriodNs, 1000.0 / 40.07897, 1e-12, "Exact LHC clock period 24.950741 ns");
    requireNear(kDig2AliasPhaseNs, kLhcClockPeriodNs - 16.0, 1e-12, "Dig-2 alias phase = T_BCID - 16.0 ns");
    requireNear(kBunchSpacingNs, kLhcClockPeriodNs, 1e-12, "kBunchSpacingNs alias matches kLhcClockPeriodNs");

    requireNear(TimingCalibrator::wrapLhcClock(+kLhcClockPeriodNs), 0.0, 1e-12, "wrapLhcClock(+T_BCID) == 0");
    requireNear(TimingCalibrator::wrapLhcClock(-kLhcClockPeriodNs), 0.0, 1e-12, "wrapLhcClock(-T_BCID) == 0");
    requireNear(TimingCalibrator::wrapLhcClock(+25.0), 25.0 - kLhcClockPeriodNs, 1e-12,
                "wrapLhcClock(+25.0) == +0.049259 ns");
    requireNear(TimingCalibrator::wrap25(+25.0), TimingCalibrator::wrapLhcClock(+25.0), 1e-15,
                "wrap25 delegates identically to wrapLhcClock");
    require(std::isnan(TimingCalibrator::wrapLhcClock(std::numeric_limits<double>::quiet_NaN())),
            "wrapLhcClock(NaN) returns NaN");
    require(std::isnan(TimingCalibrator::wrapLhcClock(+std::numeric_limits<double>::infinity())),
            "wrapLhcClock(+Inf) returns NaN");
    require(std::isnan(TimingCalibrator::wrapLhcClock(-std::numeric_limits<double>::infinity())),
            "wrapLhcClock(-Inf) returns NaN");
    requireNear(std::abs(TimingCalibrator::wrapLhcClock(+kHalfClockPeriodNs)), kHalfClockPeriodNs, 1e-12,
                "wrapLhcClock(+kHalfClockPeriodNs) has magnitude kHalfClockPeriodNs");
    requireNear(std::abs(TimingCalibrator::wrapLhcClock(-kHalfClockPeriodNs)), kHalfClockPeriodNs, 1e-12,
                "wrapLhcClock(-kHalfClockPeriodNs) has magnitude kHalfClockPeriodNs");
    requireNear(TimingCalibrator::wrapLhcClock(+kHalfClockPeriodNs - 1e-6), +kHalfClockPeriodNs - 1e-6, 1e-12,
                "wrapLhcClock(+kHalfClockPeriodNs - 1e-6) stays positive");
    requireNear(TimingCalibrator::wrapLhcClock(-kHalfClockPeriodNs + 1e-6), -kHalfClockPeriodNs + 1e-6, 1e-12,
                "wrapLhcClock(-kHalfClockPeriodNs + 1e-6) stays negative");

    // Zone-B +18.0 ns unwrap residual must be 0.0 (no +49.26 ps step jump across BCID seam)
    const int r = 7918;
    std::array<RawChannelInput, kNumChannels> inputs{};
    const std::vector<TimingChannel> chs = {
        TimingChannel::VetoNu0, TimingChannel::Veto10, TimingChannel::Veto20,
        TimingChannel::Timing01, TimingChannel::Preshower0
    };
    for (TimingChannel ch : chs) {
        const int c = static_cast<int>(ch);
        double bRef = 0.0, gRef = 0.0;
        require(calib.getChannelRunOffsets(r, c, bRef, gRef), "Offsets for run 7918");
        inputs[c].present = true;
        inputs[c].goodStatus = true;
        inputs[c].rawStatus = 0;
        inputs[c].bcidTime = bRef;
        inputs[c].triggerTime = gRef;
        inputs[c].rawCharge = 100.0;
        inputs[c].xMm = 0.0;
        inputs[c].yMm = -20.0;
        inputs[c].validPos = true;
    }
    const int iVn0 = static_cast<int>(TimingChannel::VetoNu0);
    double bVn0 = 0.0, gVn0 = 0.0;
    calib.getChannelRunOffsets(r, iVn0, bVn0, gVn0);
    double bcidLate = std::fmod(bVn0 + 18.0, kLhcClockPeriodNs);
    if (bcidLate < 0.0) bcidLate += kLhcClockPeriodNs;
    inputs[iVn0].bcidTime = bcidLate;
    inputs[iVn0].triggerTime = gVn0 + 18.0;

    const auto out = calib.calibrateDataEvent(r, inputs, false, true);
    const auto& vn0 = out.channels[iVn0];
    require(vn0.valid && !vn0.unwrapFailed, "Zone-B +18.0 ns VetoNu0 hit valid");
    require(vn0.nBunchShift == 1, "Zone-B +18.0 ns crosses exactly +1 BCID seam");
    requireNear(vn0.rUnwrapNs, 0.0, 1e-9, "Zone-B +18.0 ns unwrap residual == 0.0 ns");
    requireNear(vn0.t2Ns, 18.0, 1e-9, "Zone-B +18.0 ns t2Ns exact to 1e-9 ns");

    std::cout << "[PASS] Stage 220 P0-1 exact LHC clock period (" << kLhcClockPeriodNs
              << " ns) & Zone-B +18 ns seam unwrap verified\n";
}

void testStage220PostTrimAndCosmicGuard(const TimingCalibrator& calib) {
    const int r = 7918;
    const std::vector<TimingChannel> sixChs = {
        TimingChannel::Veto10, TimingChannel::Veto20, TimingChannel::Veto21,
        TimingChannel::Timing01, TimingChannel::Preshower0, TimingChannel::Preshower1
    };
    auto makeBase = [&]() {
        std::array<RawChannelInput, kNumChannels> inputs{};
        for (TimingChannel ch : sixChs) {
            const int c = static_cast<int>(ch);
            double bRef = 0.0, gRef = 0.0;
            require(calib.getChannelRunOffsets(r, c, bRef, gRef), "Offsets for 6-ch BUG-1 test");
            inputs[c].present = true;
            inputs[c].goodStatus = true;
            inputs[c].isDigitizer2 = (c >= 8);
            inputs[c].rawStatus = inputs[c].isDigitizer2 ? 512 : 0;
            inputs[c].bcidTime = bRef;
            inputs[c].triggerTime = gRef;
            inputs[c].rawCharge = 100.0;
            inputs[c].xMm = 0.0;
            inputs[c].yMm = -20.0;
            inputs[c].validPos = true;
        }
        return inputs;
    };

    // 1) BUG-1 positive recovery: 6-channel event with 1 redundant +16 ns spike on Veto21 PASSES after trim
    {
        auto in = makeBase();
        const int iV21 = static_cast<int>(TimingChannel::Veto21);
        in[iV21].bcidTime = std::fmod(in[iV21].bcidTime + 16.0, kLhcClockPeriodNs);
        in[iV21].triggerTime += 16.0;
        const auto out = calib.calibrateDataEvent(r, in, false, true);
        require(out.hasSuspect16NsShift && out.channels[iV21].near16NsShift,
                "Pre-trim diagnostic detects isolated +16 ns spike");
        const auto down = TimingCalibrator::fitDownstreamReferenceMode(out, DownstreamMode::Trimmed3Sigma);
        require(down.valid && down.nTrimmed == 1 && down.splitValid, "Isolated +16 ns spike trimmed cleanly");
        require((down.trimmedMask & TimingCalibrator::channelBit(TimingChannel::Veto21)) != 0u,
                "Trimmed channel is Veto21");
        require(!down.postTrimUnwrapAnomaly && !down.postTrimSuspect16Ns,
                "Post-trim unwrap & 16 ns flags clear after trimming isolated redundant spike");
        require(TimingCalibrator::passesDownstreamRefGuard(down, &out),
                "BUG-1: 6-ch event with 1 isolated redundant +16 ns spike MUST pass guard");
    }

    // 2) BUG-1 synthetic 6-channel {V10, V20, T01, PS0, PS1, M0} with isolated +16 ns spike on PS0 PASSES
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::Veto10,     +0.02, 0.23, false);
        setCalCh(evt, TimingChannel::Veto20,     -0.03, 0.23, false);
        setCalCh(evt, TimingChannel::Timing01,   +0.01, 0.35, false);
        setCalCh(evt, TimingChannel::Preshower0, +16.0, 0.28, true);
        setCalCh(evt, TimingChannel::Preshower1, -0.02, 0.28, true);
        setCalCh(evt, TimingChannel::Muon0,      +0.04, 0.35, true);
        const int iPs0 = static_cast<int>(TimingChannel::Preshower0);
        evt.channels[iPs0].near16NsShift = true;
        evt.channels[iPs0].stationUnwrapAnomaly = true;
        evt.channels[iPs0].dTrigAnchorNs = +16.0;
        evt.unwrapInterStationAnomaly = true;
        evt.hasSuspect16NsShift = true;
        const auto down = TimingCalibrator::fitDownstreamReferenceMode(evt, DownstreamMode::Trimmed3Sigma);
        require(down.valid && down.nTrimmed == 1 && down.splitValid, "PS0 trimmed cleanly with PS1+M0 back support");
        require(!down.postTrimUnwrapAnomaly && !down.postTrimSuspect16Ns, "Post-trim flags clean");
        require(TimingCalibrator::passesDownstreamRefGuard(down, &evt),
                "BUG-1: 6-ch event with 1 redundant PS0 +16 ns spike MUST pass guard");
    }

    // 3) BUG-1 safety: 2 same-board coherent +16 ns channels (Veto20 & Veto21) MUST STILL FAIL!
    {
        auto in = makeBase();
        for (TimingChannel ch : {TimingChannel::Veto20, TimingChannel::Veto21}) {
            const int c = static_cast<int>(ch);
            in[c].bcidTime = std::fmod(in[c].bcidTime + 16.0, kLhcClockPeriodNs);
            in[c].triggerTime += 16.0;
        }
        const auto out = calib.calibrateDataEvent(r, in, false, true);
        const auto down = TimingCalibrator::fitDownstreamReferenceMode(out, DownstreamMode::Trimmed3Sigma);
        require(down.postTrimSuspect16Ns && down.postTrimUnwrapAnomaly,
                "Coherent >=2 same-board +16 ns shift MUST set postTrimSuspect16Ns & postTrimUnwrapAnomaly");
        require(!TimingCalibrator::passesDownstreamRefGuard(down, &out),
                "Coherent >=2 same-board +16 ns shift MUST be rejected by guard");
    }

    // 4) BUG-6: nonCollidingPhaseFree() accepts uniform cosmic at t0 = +11.3 ns while rejecting discordant splits
    {
        auto inCos = makeBase();
        const double tCosmic = 11.3;
        for (TimingChannel ch : sixChs) {
            const int c = static_cast<int>(ch);
            double b = std::fmod(inCos[c].bcidTime + tCosmic, kLhcClockPeriodNs);
            if (b < 0.0) b += kLhcClockPeriodNs;
            inCos[c].bcidTime = b;
            inCos[c].triggerTime += tCosmic;
        }
        const auto out = calib.calibrateDataEvent(r, inCos, false, true);
        require(out.anchorBcidPhaseAnomaly, "Cosmic at +11.3 ns triggers anchorBcidPhaseAnomaly");
        const auto down = TimingCalibrator::fitDownstreamReferenceMode(out, DownstreamMode::Trimmed3Sigma);
        requireNear(down.t0Ns, tCosmic, 1e-6, "Cosmic downstream t0Ns == +11.3 ns");
        require(!TimingCalibrator::passesDownstreamRefGuard(down, &out),
                "Colliding guard MUST reject cosmic at +11.3 ns");
        require(TimingCalibrator::passesDownstreamRefGuard(down, &out, DownstreamRefGuardConfig::nonCollidingPhaseFree()),
                "BUG-6: nonCollidingPhaseFree() MUST accept coherent cosmic at +11.3 ns");
        require(TimingCalibrator::passesDownstreamRefGuard(down, nullptr, DownstreamRefGuardConfig::nonCollidingPhaseFree()),
                "BUG-6: nonCollidingPhaseFree() works with evt == nullptr too");

        // Discordant split-station cosmic (+11.3 ns Front vs +15.3 ns Back) MUST STILL FAIL!
        EventTimingOutput evtBad;
        setCalCh(evtBad, TimingChannel::Veto10,     +11.3, 0.23, false);
        setCalCh(evtBad, TimingChannel::Veto20,     +11.3, 0.23, false);
        setCalCh(evtBad, TimingChannel::Timing01,   +11.3, 0.35, false);
        setCalCh(evtBad, TimingChannel::Preshower0, +15.3, 0.28, true);
        setCalCh(evtBad, TimingChannel::Preshower1, +15.3, 0.28, true);
        evtBad.anchorBcidPhaseAnomaly = true;
        const auto downBad = TimingCalibrator::fitDownstreamReferenceMode(evtBad, DownstreamMode::Trimmed3Sigma);
        require(!TimingCalibrator::passesDownstreamRefGuard(downBad, &evtBad, DownstreamRefGuardConfig::nonCollidingPhaseFree()),
                "BUG-6: nonCollidingPhaseFree() MUST reject discordant split-station cosmics");
    }

    std::cout << "[PASS] Stage 220 BUG-1 post-trim recovery/coherent-board guard & BUG-6 cosmic guard verified\n";
}

void testStage220TimingPairAndRescue(const TimingCalibrator& calib) {
    // Data Timing01 calibration (positive slope matching real Data r14647)
    TimingPairCalib dataCal;
    dataCal.valid = true;
    dataCal.dtRefNs = +1.5277;
    dataCal.slopeLRNsPerMm = +0.013625;
    dataCal.maxAbsResidNs = 3.5;
    dataCal.enableSinglePmtRescue = true;

    // 1) Mixed Dig-1 (0) / Dig-2 (512) rejected
    {
        const auto rMix = TimingCalibrator::combineTimingPairWithStatus(
            0, 10.0, 5.0, 800.0, 50.0, 10.0,
            512, 11.5, 6.5, 801.5, 50.0, 10.0,
            0.0, 0.0, true, &dataCal);
        require(!rMix.goodStatus, "Mixed Dig-1/Dig-2 Timing pair MUST be rejected");
    }

    // 2) GFIT_FAILED (16) strictly rejected and NEVER rescued
    {
        const auto rGfit = TimingCalibrator::combineTimingPairWithStatus(
            0, 10.0, 5.0, 800.0, 50.0, 10.0,
            16, 11.5, 6.5, 801.5, 50.0, 10.0,
            0.0, 0.0, true, &dataCal);
        require(!rGfit.goodStatus, "GFIT_FAILED (status=16) MUST NEVER be admitted or rescued");
    }

    // 3) Calibrated Data r_LR consistency cut (x = +100 mm -> dExp = 1.5277 + 1.3625 = +2.8902 ns)
    {
        const double xMm = 100.0;
        const double dExp = dataCal.dtRefNs + dataCal.slopeLRNsPerMm * xMm;
        const auto rOk = TimingCalibrator::combineTimingPairWithStatus(
            0, 10.0, 5.0, 800.0, 50.0, 10.0,
            0, 10.0 + dExp + 0.2, 5.0 + dExp + 0.2, 800.0 + dExp + 0.2, 55.0, 10.0,
            xMm, 0.0, true, &dataCal);
        require(rOk.goodStatus && !rOk.singlePmtRescued, "In-cut calibrated Data Timing pair accepted");
        requireNear(rOk.pairDiffResidNs, 0.2, 1e-9, "pairDiffResidNs matches exact r_LR");
        requireNear(rOk.sigmaScale, 1.0, 1e-12, "Both-good pair has sigmaScale == 1.0");

        // deltaBA = dExp + 4.1 = 6.99 ns (< 8.5 fallback, but |r_LR| = 4.1 > 3.5 -> REJECTED!)
        const auto rFail = TimingCalibrator::combineTimingPairWithStatus(
            0, 10.0, 5.0, 800.0, 50.0, 10.0,
            0, 10.0 + dExp + 4.1, 5.0 + dExp + 4.1, 800.0 + dExp + 4.1, 55.0, 10.0,
            xMm, 0.0, true, &dataCal);
        require(!rFail.goodStatus, "Out-of-cut calibrated |r_LR| > 3.5 ns MUST be rejected");
    }

    // 4) Single-PMT WaveOverflow rescue sign check (+0.5*dExp when PMT0 good, -0.5*dExp when PMT1 good)
    {
        const double xMm = 100.0;
        const double dExp = dataCal.dtRefNs + dataCal.slopeLRNsPerMm * xMm; // +2.8902 ns
        const double t0 = 10.0;
        const double t1 = t0 + dExp;
        const double expectedMid = t0 + 0.5 * dExp;

        const auto resc0 = TimingCalibrator::combineTimingPairWithStatus(
            0, t0, 5.0, 800.0, 50.0, 10.0,
            4, 0.0, 0.0, 0.0, 0.0, 0.0,
            xMm, 0.0, true, &dataCal);
        require(resc0.goodStatus && resc0.singlePmtRescued, "PMT0 good + PMT1 WaveOverflow rescued");
        requireNear(resc0.bcidTime, expectedMid, 1e-9, "PMT0-good rescue uses +0.5*dExp");
        requireNear(resc0.triggerTime, 5.0 + 0.5 * dExp, 1e-9, "PMT0-good triggerTime shift +0.5*dExp");
        requireNear(resc0.sigmaScale, std::sqrt(2.0), 1e-12, "Rescued pair sigmaScale == sqrt(2)");
        requireNear(resc0.rawCharge, 100.0, 1e-12, "Rescued pair rawCharge == 2 * qGood");

        const auto resc1 = TimingCalibrator::combineTimingPairWithStatus(
            4, 0.0, 0.0, 0.0, 0.0, 0.0,
            0, t1, 5.0 + dExp, 800.0 + dExp, 50.0, 10.0,
            xMm, 0.0, true, &dataCal);
        require(resc1.goodStatus && resc1.singlePmtRescued, "PMT1 good + PMT0 WaveOverflow rescued");
        requireNear(resc1.bcidTime, expectedMid, 1e-9, "PMT1-good rescue uses -0.5*dExp (exact same center time)");
        requireNear(resc1.triggerTime, 5.0 + 0.5 * dExp, 1e-9, "PMT1-good triggerTime shift -0.5*dExp");
        requireNear(resc1.sigmaScale, std::sqrt(2.0), 1e-12, "Rescued pair sigmaScale == sqrt(2)");

        // WaveOverflow | Secondary (6) MUST NOT be rescued
        const auto badSec = TimingCalibrator::combineTimingPairWithStatus(
            0, t0, 5.0, 800.0, 50.0, 10.0,
            6, 0.0, 0.0, 0.0, 0.0, 0.0,
            xMm, 0.0, true, &dataCal);
        require(!badSec.goodStatus, "WaveOverflow|Secondary (status=6) MUST NOT be rescued");

        // Verify sigmaScale propagates into calibrateDataEvent
        std::array<RawChannelInput, kNumChannels> inNorm{};
        double bRef = 0.0, gRef = 0.0;
        require(calib.getChannelRunOffsets(7918, static_cast<int>(TimingChannel::Timing01), bRef, gRef),
                "Timing01 offsets for 7918");
        const int iT01 = static_cast<int>(TimingChannel::Timing01);
        inNorm[iT01].present = true;
        inNorm[iT01].goodStatus = true;
        inNorm[iT01].bcidTime = bRef;
        inNorm[iT01].triggerTime = gRef;
        inNorm[iT01].rawCharge = 100.0;
        inNorm[iT01].xMm = 0.0;
        inNorm[iT01].yMm = 0.0;
        inNorm[iT01].validPos = true;
        auto inResc = inNorm;
        inResc[iT01].sigmaScale = std::sqrt(2.0);
        const auto outNorm = calib.calibrateDataEvent(7918, inNorm, true, true);
        const auto outResc = calib.calibrateDataEvent(7918, inResc, true, true);
        requireNear(outResc.channels[iT01].sigmaCalNs,
                    outNorm.channels[iT01].sigmaCalNs * std::sqrt(2.0), 1e-12,
                    "calibrateDataEvent scales sigmaCalNs by in.sigmaScale");
    }

    // 5) MC opposite slope (-0.015437 ns/mm) + relaxed localTime > 20 ns check
    {
        TimingPairCalib mcCal;
        mcCal.valid = true;
        mcCal.dtRefNs = 0.0;
        mcCal.slopeLRNsPerMm = -0.015437;
        mcCal.maxAbsResidNs = 3.5;
        mcCal.enableSinglePmtRescue = true;

        const double xMm = 100.0;
        const double dExpMc = mcCal.dtRefNs + mcCal.slopeLRNsPerMm * xMm; // -1.5437 ns
        const auto mcEarly = TimingCalibrator::combineTimingPairMCWithStatus(
            0, 50.0, 50.0, 10.0,
            0, 50.0 + dExpMc, 50.0, 10.0,
            xMm, 0.0, true, &mcCal);
        require(mcEarly.goodStatus, "MC Timing pair accepts localTime > 20 ns (50 ns) with opposite slope");
        requireNear(mcEarly.pairDiffResidNs, 0.0, 1e-9, "MC calibrated r_LR == 0");

        const auto mcSent = TimingCalibrator::combineTimingPairMCWithStatus(
            0, 0.0, 50.0, 10.0,
            0, 0.0, 50.0, 10.0,
            xMm, 0.0, true, &mcCal);
        require(!mcSent.goodStatus, "MC Timing pair rejects unhit localTime == 0.0 sentinel");

        const auto mcResc = TimingCalibrator::combineTimingPairMCWithStatus(
            0, 825.0, 50.0, 10.0,
            4, 0.0, 0.0, 0.0,
            xMm, 0.0, true, &mcCal);
        require(mcResc.goodStatus && mcResc.singlePmtRescued, "MC single-PMT WaveOverflow rescue");
        requireNear(mcResc.localTime, 825.0 + 0.5 * dExpMc, 1e-9, "MC rescue uses +0.5*dExpMc");
        requireNear(mcResc.sigmaScale, std::sqrt(2.0), 1e-12, "MC rescue sigmaScale == sqrt(2)");
    }

    std::cout << "[PASS] Stage 220 BUG-2 & P1-4 Timing pair status, r_LR Data/MC signs & single-PMT rescue verified\n";
}

void testStage220CholeskySmearingAnd2DGls(const TimingCalibrator& calib) {
    // 1) 14x14 Cholesky MC smearing covariance & GLS chi2/ndof closure over 20,000 draws
    const int mcRun = 210010;
    const std::vector<TimingChannel> mcChs = {
        TimingChannel::VetoNu0, TimingChannel::VetoNu1,
        TimingChannel::Veto10, TimingChannel::Veto20, TimingChannel::Veto21,
        TimingChannel::Timing01, TimingChannel::Preshower0, TimingChannel::Preshower1
    };
    const size_t M = mcChs.size();
    std::array<RawChannelInput, kNumChannels> mcIn{};
    for (TimingChannel ch : mcChs) {
        const int c = static_cast<int>(ch);
        mcIn[c].present = true;
        mcIn[c].goodStatus = true;
        mcIn[c].isDigitizer2 = (c >= 8);
        mcIn[c].rawStatus = mcIn[c].isDigitizer2 ? 512 : 0;
        mcIn[c].localTime = 800.0;
        mcIn[c].rawCharge = (c >= 8) ? 6.0 : 90.0;
        mcIn[c].xMm = 0.0;
        mcIn[c].yMm = -20.0;
        mcIn[c].validPos = true;
    }
    const auto probe0 = calib.calibrateMCEvent(mcRun, 1, mcIn, false, true);
    for (TimingChannel ch : mcChs) {
        const int c = static_cast<int>(ch);
        if (probe0.channels[c].valid) {
            mcIn[c].localTime -= probe0.channels[c].t2Ns;
        }
    }

    // Use a fixed period covariance model (pure Gaussian core, VetoNuTailModel disabled)
    // for deterministic theoretical comparison
    TimingCalibrator calibCov = calib;
    const TimingCovarianceModel cov = TimingCovarianceModel::defaultGls();
    calibCov.setPeriodCovarianceModel("2024_preCaloNu", cov);
    calibCov.setPeriodCovarianceModel("2024_postCaloNu", cov);
    VetoNuTailModel noTailCov{};
    noTailCov.enabled = false;
    calibCov.setPeriodVetoNuTailModel("2024_preCaloNu", noTailCov);
    calibCov.setPeriodVetoNuTailModel("2024_postCaloNu", noTailCov);

    // Compute exact theoretical C_smear on a single reference event
    const auto refEvt = calibCov.calibrateMCEvent(mcRun, 0, mcIn, true, true,
                                                  McTargetEraPolicy::MatchedGeometryOnly, false);
    std::vector<std::vector<double>> cTheo(M, std::vector<double>(M, 0.0));
    for (size_t a = 0; a < M; ++a) {
        const int ca = static_cast<int>(mcChs[a]);
        const double sa = refEvt.channels[ca].sigmaSmearNs;
        cTheo[a][a] = sa * sa;
        for (size_t b = a + 1; b < M; ++b) {
            const int cb = static_cast<int>(mcChs[b]);
            const double sb = refEvt.channels[cb].sigmaSmearNs;
            const double cData = TimingCalibrator::computeChannelCovariance(ca, cb, refEvt, cov);
            const double maxOff = 0.95 * sa * sb;
            const double cOff = std::clamp(cData, -maxOff, maxOff);
            cTheo[a][b] = cOff;
            cTheo[b][a] = cOff;
        }
    }

    const int N = 50000;
    std::vector<double> mean(M, 0.0);
    std::vector<std::vector<double>> sumProd(M, std::vector<double>(M, 0.0));

    // Evaluate on events mapped to the same targetPeriod so sigmaData is identical across draws
    int nUsedDraws = 0;
    for (int64_t ev = 0; nUsedDraws < N; ++ev) {
        if (TimingCalibrator::targetDataPeriodForMC(mcRun, ev) != refEvt.resolvedTargetPeriod) continue;
        const auto e = calibCov.calibrateMCEvent(mcRun, ev, mcIn, true, true,
                                                 McTargetEraPolicy::MatchedGeometryOnly, false);
        for (size_t a = 0; a < M; ++a) {
            const double xa = e.channels[static_cast<int>(mcChs[a])].tCalNs;
            mean[a] += xa;
            for (size_t b = a; b < M; ++b) {
                const double xb = e.channels[static_cast<int>(mcChs[b])].tCalNs;
                sumProd[a][b] += xa * xb;
            }
        }
        ++nUsedDraws;
    }

    for (size_t a = 0; a < M; ++a) mean[a] /= N;
    for (size_t a = 0; a < M; ++a) {
        const double empVar = sumProd[a][a] / N - mean[a] * mean[a];
        const double relErr = std::abs(empVar - cTheo[a][a]) / std::max(1e-6, cTheo[a][a]);
        require(relErr < 0.03, "Cholesky MC empirical variance matches C_smear diagonal within 3% (4.7-sigma at N=50k)");
        for (size_t b = a + 1; b < M; ++b) {
            const double empCov = sumProd[a][b] / N - mean[a] * mean[b];
            const double seCov = std::sqrt((cTheo[a][a] * cTheo[b][b] + cTheo[a][b] * cTheo[a][b]) /
                                           static_cast<double>(N));
            const double tol = std::max(4.5 * seCov, 0.03 * std::abs(cTheo[a][b]));
            requireNear(empCov, cTheo[a][b], tol, "Cholesky MC empirical off-diagonal covariance matches C_smear");
        }
    }

    // Verify GLS chi2/ndof == 1.00 +- 0.02 when realistic independent intrinsic MC noise sigmaMc is included
    TimingCalibrator calibBlock = calib;
    const TimingCovarianceModel covBlock{0.50, 0.20, 0.0, 0.0, 2.0, 0.0};
    calibBlock.setPeriodCovarianceModel("2024_preCaloNu", covBlock);
    calibBlock.setPeriodCovarianceModel("2024_postCaloNu", covBlock);

    double sumChi2Ndof = 0.0;
    const int nChi2Draws = 10000;
    for (int64_t ev = 0; ev < nChi2Draws; ++ev) {
        auto inNoisy = mcIn;
        for (TimingChannel ch : mcChs) {
            const int c = static_cast<int>(ch);
            const double sigMc = probe0.channels[c].sigmaCalNs;
            inNoisy[c].localTime += TimingCalibrator::deterministicNormal(mcRun, ev, 500 + c, sigMc);
        }
        const auto e = calibBlock.calibrateMCEvent(mcRun, ev, inNoisy, true, true,
                                                   McTargetEraPolicy::MatchedGeometryOnly, false);
        const auto down = TimingCalibrator::fitDownstreamReference(e, TimingCalibrator::defaultDownstreamMask(), 0u, covBlock);
        require(down.valid && down.ndof > 0, "Cholesky MC downstream GLS fit valid");
        sumChi2Ndof += down.chi2 / static_cast<double>(down.ndof);
    }
    const double meanChi2Ndof = sumChi2Ndof / nChi2Draws;
    requireNear(meanChi2Ndof, 1.0, 0.02, "Cholesky correlated MC + intrinsic sigmaMc yields GLS chi2/ndof == 1.00 +- 0.02");

    // 2) VetoNuTailModel bivariate Gaussian copula test
    {
        VetoNuTailModel tm;
        tm.enabled = true;
        tm.tailFrac0 = 0.05;
        tm.tailScaleNs0 = 1.5;
        tm.tailShiftNs0 = 0.5;
        tm.tailFrac1 = 0.05;
        tm.tailScaleNs1 = 1.5;
        tm.tailShiftNs1 = 0.5;
        tm.copulaRho = 0.80;
        TimingCalibrator calibTail = calibCov;
        calibTail.setPeriodVetoNuTailModel("2024_preCaloNu", tm);
        calibTail.setPeriodVetoNuTailModel("2024_postCaloNu", tm);

        int nTail0 = 0, nTail1 = 0, nBoth = 0;
        double maxDownDiff = 0.0;
        const int nCop = 5000;
        for (int64_t ev = 0; ev < nCop; ++ev) {
            const auto eBase = calibCov.calibrateMCEvent(mcRun, ev, mcIn, true, true,
                                                         McTargetEraPolicy::MatchedGeometryOnly, false);
            const auto eTail = calibTail.calibrateMCEvent(mcRun, ev, mcIn, true, true,
                                                          McTargetEraPolicy::MatchedGeometryOnly, false);
            for (int c = 2; c < kNumChannels; ++c) {
                if (eBase.channels[c].valid) {
                    maxDownDiff = std::max(maxDownDiff, std::abs(eTail.channels[c].tCalNs - eBase.channels[c].tCalNs));
                }
            }
            const double d0 = eTail.channels[0].tCalNs - eBase.channels[0].tCalNs;
            const double d1 = eTail.channels[1].tCalNs - eBase.channels[1].tCalNs;
            require(d0 >= -1e-15 && d1 >= -1e-15, "VetoNuTailModel shifts MUST be strictly non-negative");
            const bool t0Hit = (d0 > 0.49);
            const bool t1Hit = (d1 > 0.49);
            if (t0Hit) ++nTail0;
            if (t1Hit) ++nTail1;
            if (t0Hit && t1Hit) ++nBoth;
        }
        require(maxDownDiff == 0.0, "VetoNuTailModel MUST NEVER shift downstream channels");
        const double f0 = static_cast<double>(nTail0) / nCop;
        const double f1 = static_cast<double>(nTail1) / nCop;
        const double fBoth = static_cast<double>(nBoth) / nCop;
        requireNear(f0, 0.05, 0.012, "VetoNu0 copula tail fraction ~0.05");
        requireNear(f1, 0.05, 0.012, "VetoNu1 copula tail fraction ~0.05");
        require(fBoth > 0.012, "Positive copulaRho=0.80 produces strong excess joint VetoNu0+1 tail over 0.0025");
    }

    // 3) 2-parameter Cholesky GLS fitSpeedAndArrival (BUG-5)
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::VetoNu0,    -0.25, 0.53, false);
        setCalCh(evt, TimingChannel::Veto10,     -0.08, 0.23, false);
        setCalCh(evt, TimingChannel::Veto20,     -0.02, 0.23, false);
        setCalCh(evt, TimingChannel::Veto21,     +0.05, 0.24, false);
        setCalCh(evt, TimingChannel::Timing01,   +0.01, 0.35, false);
        setCalCh(evt, TimingChannel::Preshower0, +0.28, 0.28, true);
        setCalCh(evt, TimingChannel::Preshower2, +0.34, 0.30, true);
        setCalCh(evt, TimingChannel::Muon0,      +0.42, 0.35, true);

        const std::vector<int> fitChs = {
            static_cast<int>(TimingChannel::VetoNu0),
            static_cast<int>(TimingChannel::Veto10),
            static_cast<int>(TimingChannel::Veto20),
            static_cast<int>(TimingChannel::Veto21),
            static_cast<int>(TimingChannel::Timing01),
            static_cast<int>(TimingChannel::Preshower0),
            static_cast<int>(TimingChannel::Preshower2),
            static_cast<int>(TimingChannel::Muon0)
        };
        const size_t n = fitChs.size();
        const auto& meta = TimingCalibrator::channelMetadata();

        // Diagonal covariance must match analytical WLS identically
        const auto spDiag = TimingCalibrator::fitSpeedAndArrival(
            evt, TimingCalibrator::defaultPrimaryMask(), TimingCovarianceModel::diagonal());
        double S = 0.0, Sd = 0.0, St = 0.0, Sdd = 0.0, Sdt = 0.0;
        for (int c : fitChs) {
            const double w = 1.0 / (evt.channels[c].sigmaCalNs * evt.channels[c].sigmaCalNs);
            const double d = meta[c].zMeters;
            const double t = evt.channels[c].tCalNs;
            S += w; Sd += w * d; St += w * t; Sdd += w * d * d; Sdt += w * d * t;
        }
        const double detW = S * Sdd - Sd * Sd;
        require(spDiag.valid && spDiag.ndof == static_cast<int>(n) - 2, "Diagonal fitSpeedAndArrival valid");
        requireNear(spDiag.t0Ns, (Sdd * St - Sd * Sdt) / detW, 1e-12, "Diagonal GLS t0Ns == WLS");
        requireNear(spDiag.sRelNsPerM, (S * Sdt - Sd * St) / detW, 1e-12, "Diagonal GLS sRel == WLS");
        requireNear(spDiag.sigmaT0Ns, std::sqrt(Sdd / detW), 1e-12, "Diagonal GLS sigmaT0 == WLS");

        // Full correlated GLS vs independent dense matrix inversion (X^T C^-1 X)^-1 X^T C^-1 t
        const TimingCovarianceModel covG = TimingCovarianceModel::defaultGls();
        const auto spGls = TimingCalibrator::fitSpeedAndArrival(
            evt, TimingCalibrator::defaultPrimaryMask(), covG);
        std::vector<std::vector<double>> Cmat(n, std::vector<double>(n, 0.0));
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                Cmat[i][j] = TimingCalibrator::computeChannelCovariance(fitChs[i], fitChs[j], evt, covG);
            }
        }
        const auto Cinv = invertMatrix(Cmat);
        double G00 = 0.0, G01 = 0.0, G11 = 0.0, rhs0 = 0.0, rhs1 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double zi = meta[fitChs[i]].zMeters;
            for (size_t j = 0; j < n; ++j) {
                const double zj = meta[fitChs[j]].zMeters;
                const double tj = evt.channels[fitChs[j]].tCalNs;
                G00 += Cinv[i][j];
                G01 += Cinv[i][j] * zj;
                G11 += zi * Cinv[i][j] * zj;
                rhs0 += Cinv[i][j] * tj;
                rhs1 += zi * Cinv[i][j] * tj;
            }
        }
        const double detG = G00 * G11 - G01 * G01;
        const double t0G = (G11 * rhs0 - G01 * rhs1) / detG;
        const double sG = (G00 * rhs1 - G01 * rhs0) / detG;
        double chi2G = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double ri = evt.channels[fitChs[i]].tCalNs - (t0G + sG * meta[fitChs[i]].zMeters);
            for (size_t j = 0; j < n; ++j) {
                const double rj = evt.channels[fitChs[j]].tCalNs - (t0G + sG * meta[fitChs[j]].zMeters);
                chi2G += ri * Cinv[i][j] * rj;
            }
        }
        require(spGls.valid, "Correlated 2D GLS fitSpeedAndArrival valid");
        requireNear(spGls.t0Ns, t0G, 1e-11, "2D GLS t0Ns matches analytical");
        requireNear(spGls.sRelNsPerM, sG, 1e-11, "2D GLS sRelNsPerM matches analytical");
        requireNear(spGls.sigmaT0Ns, std::sqrt(G11 / detG), 1e-11, "2D GLS sigmaT0Ns matches analytical");
        requireNear(spGls.chi2, chi2G, 1e-11, "2D GLS chi2 matches analytical");

        // Common-mode invariance of slope sRel, beta, sigmaBeta, and chi2 under 2D GLS!
        TimingCovarianceModel covCm = covG;
        covCm.sigmaGlobalCommonNs = 0.50;
        const auto spCm = TimingCalibrator::fitSpeedAndArrival(
            evt, TimingCalibrator::defaultPrimaryMask(), covCm);
        requireNear(spCm.sRelNsPerM, spGls.sRelNsPerM, 1e-11, "2D GLS sRel invariant under global common mode");
        requireNear(spCm.sigmaBeta, spGls.sigmaBeta, 1e-11, "2D GLS sigmaBeta invariant under global common mode");
        requireNear(spCm.chi2, spGls.chi2, 1e-11, "2D GLS chi2 invariant under global common mode");
        requireNear(spCm.sigmaT0Ns * spCm.sigmaT0Ns, spGls.sigmaT0Ns * spGls.sigmaT0Ns + 0.50 * 0.50, 1e-11,
                    "2D GLS Var(t0) adds exact sigmaGlobalCommonNs^2");
    }

    std::cout << "[PASS] Stage 220 BUG-4/5 14x14 Cholesky MC smearing (chi2/ndof=" << meanChi2Ndof
              << "), VetoNu copula & 2D GLS speed fit verified\n";
}

void testStage220HardwareEmulatorClosure(const TimingCalibrator& calib) {
    const int mcRun = 210010;
    const std::vector<TimingChannel> mcChs = {
        TimingChannel::VetoNu0, TimingChannel::VetoNu1,
        TimingChannel::Veto10, TimingChannel::Veto20, TimingChannel::Veto21,
        TimingChannel::Timing01, TimingChannel::Preshower0, TimingChannel::Preshower1
    };
    std::array<RawChannelInput, kNumChannels> baseIn{};
    for (TimingChannel ch : mcChs) {
        const int c = static_cast<int>(ch);
        baseIn[c].present = true;
        baseIn[c].goodStatus = true;
        baseIn[c].localTime = 800.0;
        baseIn[c].rawCharge = (c >= 8) ? 6.0 : 90.0;
        baseIn[c].xMm = 15.0;
        baseIn[c].yMm = -25.0;
        baseIn[c].validPos = true;
    }
    const auto probe0 = calib.calibrateMCEvent(mcRun, 42, baseIn, false, true);
    for (TimingChannel ch : mcChs) {
        const int c = static_cast<int>(ch);
        if (probe0.channels[c].valid) {
            baseIn[c].localTime -= probe0.channels[c].t2Ns;
        }
    }

    const std::vector<double> testDts = {-2.0, 0.0, +4.0, +10.0, +16.0, +18.0};
    double maxClosureErr = 0.0;
    for (size_t idx = 0; idx < testDts.size(); ++idx) {
        for (bool smear : {false, true}) {
            auto in = baseIn;
            in[static_cast<int>(TimingChannel::VetoNu0)].localTime += testDts[idx];

            McHardwareEmulationOptions opts;
            opts.applySmearing = smear;
            opts.applyCommonMode = false; // keep |t_anc| < kQuarterClockPeriodNs for exact closure
            opts.applyDataTofAndTimeWalk = true;
            opts.applyDig2StatusBit = true;
            opts.injectShift16NsProb = 0.0;

            int repRun = -1;
            const int64_t evId = static_cast<int64_t>(100 + idx);
            const auto synIn = calib.emulateDataHardwareTimingOnMC(mcRun, evId, in, repRun, opts);
            require(repRun > 0 && calib.isRunCalibrated(repRun), "Emulator resolved calibrated representative Data run");
            require(synIn[static_cast<int>(TimingChannel::Preshower0)].rawStatus == 512 &&
                    synIn[static_cast<int>(TimingChannel::Preshower0)].isDigitizer2,
                    "Emulator sets Dig-2 status bit 512 on Preshower0");
            require(synIn[static_cast<int>(TimingChannel::Veto20)].rawStatus == 0 &&
                    !synIn[static_cast<int>(TimingChannel::Veto20)].isDigitizer2,
                    "Emulator keeps Dig-1 status 0 on Veto20");

            const auto evtMc = calib.calibrateMCEvent(mcRun, evId, in, smear, true,
                                                      McTargetEraPolicy::MatchedGeometryOnly, false);
            const auto evtData = calib.calibrateDataEvent(repRun, synIn, true, true);
            for (TimingChannel ch : mcChs) {
                const int c = static_cast<int>(ch);
                require(evtMc.channels[c].valid && evtData.channels[c].valid,
                        "Emulator closure channel valid for dt=" + std::to_string(testDts[idx]));
                const double diff = std::abs(evtData.channels[c].tCalNs - evtMc.channels[c].tCalNs);
                maxClosureErr = std::max(maxClosureErr, diff);
                require(diff < 1e-6, "Emulator closure |tData - tMc| < 1e-6 ns");
            }
        }
    }

    // Stress test: injectShift16NsProb = 1.0 injects +-16 ns shifts detected by calibrateDataEvent
    {
        McHardwareEmulationOptions opts;
        opts.applySmearing = false;
        opts.applyCommonMode = false;
        opts.injectShift16NsProb = 1.0;
        int repRun = -1;
        const auto synShift = calib.emulateDataHardwareTimingOnMC(mcRun, 777, baseIn, repRun, opts);
        const auto evtShift = calib.calibrateDataEvent(repRun, synShift, true, true);
        require(evtShift.hasSuspect16NsShift || evtShift.anchorBcidPhaseAnomaly,
                "injectShift16NsProb = 1.0 triggers 16 ns / BCID phase anomaly diagnostics");
    }

    std::cout << "[PASS] Stage 220 P1-1 Hardware Emulator closure across dt in [-2, +18] ns (max |tData-tMc|="
              << maxClosureErr << " ns)\n";
}

void testStage220AnalyticalCircleRegionAndCone(const TimingCalibrator& calib) {
    // Compare exact analytical calibrateCircularRegion vs high-resolution 200x200 sub-cell midpoint quadrature
    const std::string period = "2024_preCaloNu";
    const int chIdx = static_cast<int>(TimingChannel::VetoNu0);
    const double qRaw = 80.0;
    const double t2 = 1.234;

    struct DiskCase {
        double xc;
        double yc;
        double r;
        const char* label;
    };
    const std::vector<DiskCase> cases = {
        { 12.5,  12.5,  5.0,  "fully_inside_single_bin"},
        {  0.0,   0.0, 30.0,  "four_bin_corner_crossing"},
        {-37.2, +61.8, 42.5,  "off_center_asymmetric"},
        {+140.0, -135.0, 30.0, "near_grid_boundary"},
        {+250.0, +250.0, 10.0, "outside_grid_fallback"},
        {  0.0,   0.0,  0.01, "tiny_radius_limit"},
    };

    double maxTbarDiff = 0.0;
    double maxSigSpDiff = 0.0;

    for (const auto& tc : cases) {
        const auto ana = calib.calibrateCircularRegion(period, chIdx, t2, qRaw, tc.xc, tc.yc, tc.r);
        require(ana.valid && std::isfinite(ana.tBarEffNs) && std::isfinite(ana.sigmaSpatialNs) &&
                std::isfinite(ana.tCalNs) && std::isfinite(ana.sigmaCalNs),
                std::string("Analytical calibrateCircularRegion valid for ") + tc.label);

        if (std::string(tc.label) == "outside_grid_fallback") {
            double tbPt = 0.0, twPt = 0.0, sigPt = 0.0;
            calib.lookupPoint(period, chIdx, tc.xc, tc.yc, qRaw, tbPt, twPt, sigPt);
            requireNear(ana.tBarEffNs, tbPt, 1e-12, "Outside-grid fallback matches lookupPoint tBar");
            requireNear(ana.sigmaSpatialNs, 0.0, 1e-12, "Outside-grid fallback has sigmaSpatialNs == 0");
            continue;
        }
        if (std::string(tc.label) == "tiny_radius_limit") {
            // Centered on (0,0) corner: equal 1/4 weight across the 4 adjacent bins
            double sumT = 0.0;
            double sumT2 = 0.0;
            const std::array<std::pair<double, double>, 4> pts = {{{-1.0, -1.0}, {-1.0, 1.0}, {1.0, -1.0}, {1.0, 1.0}}};
            for (const auto& pt : pts) {
                double tb = 0.0, tw = 0.0, sg = 0.0;
                calib.lookupPoint(period, chIdx, pt.first, pt.second, qRaw, tb, tw, sg);
                sumT += 0.25 * tb;
                sumT2 += 0.25 * tb * tb;
            }
            requireNear(ana.tBarEffNs, sumT, 1e-6, "Tiny disk at origin averages 4 corner bins equally");
            requireNear(ana.sigmaSpatialNs, std::sqrt(std::max(0.0, sumT2 - sumT * sumT)), 1e-6,
                        "Tiny disk at origin sigmaSpatial matches 4-bin variance");
            continue;
        }

        // High-resolution 200x200 sub-cell midpoint quadrature over overlapping bins
        constexpr int kSub = 200;
        const double subStep = kGridStepMm / kSub;
        const double r2 = tc.r * tc.r;
        const int ixMin = std::max(0, static_cast<int>(std::floor((tc.xc - tc.r - kGridMinMm) / kGridStepMm)));
        const int ixMax = std::min(kGridN - 1, static_cast<int>(std::floor((tc.xc + tc.r - kGridMinMm) / kGridStepMm)));
        const int iyMin = std::max(0, static_cast<int>(std::floor((tc.yc - tc.r - kGridMinMm) / kGridStepMm)));
        const int iyMax = std::min(kGridN - 1, static_cast<int>(std::floor((tc.yc + tc.r - kGridMinMm) / kGridStepMm)));

        std::array<double, kGridN * kGridN> refAreas{};
        double refTotArea = 0.0;
        for (int ix = ixMin; ix <= ixMax; ++ix) {
            const double bx0 = kGridMinMm + ix * kGridStepMm;
            for (int iy = iyMin; iy <= iyMax; ++iy) {
                const double by0 = kGridMinMm + iy * kGridStepMm;
                int cnt = 0;
                for (int sx = 0; sx < kSub; ++sx) {
                    const double dx = (bx0 + (sx + 0.5) * subStep) - tc.xc;
                    const double dx2 = dx * dx;
                    if (dx2 > r2) continue;
                    for (int sy = 0; sy < kSub; ++sy) {
                        const double dy = (by0 + (sy + 0.5) * subStep) - tc.yc;
                        if (dx2 + dy * dy <= r2) ++cnt;
                    }
                }
                const double a = static_cast<double>(cnt) * subStep * subStep;
                refAreas[static_cast<std::size_t>(ix * kGridN + iy)] = a;
                refTotArea += a;
            }
        }
        double refTbar = 0.0;
        for (int ix = ixMin; ix <= ixMax; ++ix) {
            for (int iy = iyMin; iy <= iyMax; ++iy) {
                const double a = refAreas[static_cast<std::size_t>(ix * kGridN + iy)];
                if (a <= 0.0) continue;
                const double cx = kGridMinMm + (ix + 0.5) * kGridStepMm;
                const double cy = kGridMinMm + (iy + 0.5) * kGridStepMm;
                double tb = 0.0, tw = 0.0, sg = 0.0;
                calib.lookupPoint(period, chIdx, cx, cy, qRaw, tb, tw, sg);
                refTbar += (a / refTotArea) * tb;
            }
        }
        double refVar = 0.0;
        for (int ix = ixMin; ix <= ixMax; ++ix) {
            for (int iy = iyMin; iy <= iyMax; ++iy) {
                const double a = refAreas[static_cast<std::size_t>(ix * kGridN + iy)];
                if (a <= 0.0) continue;
                const double cx = kGridMinMm + (ix + 0.5) * kGridStepMm;
                const double cy = kGridMinMm + (iy + 0.5) * kGridStepMm;
                double tb = 0.0, tw = 0.0, sg = 0.0;
                calib.lookupPoint(period, chIdx, cx, cy, qRaw, tb, tw, sg);
                const double d = tb - refTbar;
                refVar += (a / refTotArea) * d * d;
            }
        }
        const double refSigSp = std::sqrt(refVar);
        maxTbarDiff = std::max(maxTbarDiff, std::abs(ana.tBarEffNs - refTbar));
        maxSigSpDiff = std::max(maxSigSpDiff, std::abs(ana.sigmaSpatialNs - refSigSp));
        requireNear(ana.tBarEffNs, refTbar, 1e-4, std::string("Analytical tBarEff vs 200x200 ref for ") + tc.label);
        requireNear(ana.sigmaSpatialNs, refSigSp, 1e-4, std::string("Analytical sigmaSpatial vs 200x200 ref for ") + tc.label);
    }

    // Opt-in evaluateBackwardHypothesisCone checks (Data + MC common-mode preservation)
    {
        EventTimingOutput evt;
        setCalCh(evt, TimingChannel::VetoNu0,    +4.50, 0.53, false);
        setCalCh(evt, TimingChannel::VetoNu1,    +4.80, 0.54, false);
        evt.channels[0].t2Ns = +4.50;
        evt.channels[1].t2Ns = +4.80;
        setCalCh(evt, TimingChannel::Veto10,     -0.05, 0.23, false);
        setCalCh(evt, TimingChannel::Veto20,     +0.02, 0.23, false);
        setCalCh(evt, TimingChannel::Timing01,   +0.01, 0.35, false);
        setCalCh(evt, TimingChannel::Preshower0, +0.03, 0.28, true);
        const auto down = TimingCalibrator::fitDownstreamReference(evt);
        const auto hPoint = TimingCalibrator::evaluateBackwardHypothesis(evt, down, true, true);
        const auto hCone = calib.evaluateBackwardHypothesisCone(
            evt, down, period, 80.0, 0.0, 0.0, 80.0, 0.0, 0.0, 30.0, true, true);
        require(hPoint.valid && hCone.valid, "Both point and cone backward hypotheses valid on Data");
        require(hCone.nValidLayers == 2 && std::isfinite(hCone.deltaChi2Back) && hCone.deltaChi2Back > 0.0,
                "Cone backward hypothesis returns valid positive deltaChi2Back on Data");

        // MC check: calibrateMCEvent(..., applyCommonMode=true) MUST preserve common-mode cancellation
        // and fold spatial variance in quadrature without subtracting Data tBar/tw from MC tCalNs!
        const int mcRun = 210010;
        const std::vector<TimingChannel> mcChs = {
            TimingChannel::VetoNu0, TimingChannel::VetoNu1,
            TimingChannel::Veto10, TimingChannel::Veto20, TimingChannel::Veto21,
            TimingChannel::Timing01, TimingChannel::Preshower0, TimingChannel::Preshower1
        };
        std::array<RawChannelInput, kNumChannels> mcIn{};
        for (TimingChannel ch : mcChs) {
            const int c = static_cast<int>(ch);
            mcIn[c].present = true;
            mcIn[c].goodStatus = true;
            mcIn[c].localTime = 800.0;
            mcIn[c].rawCharge = (c >= 8) ? 6.0 : 80.0;
            mcIn[c].xMm = 0.0;
            mcIn[c].yMm = 0.0;
            mcIn[c].validPos = true;
        }
        const auto p0 = calib.calibrateMCEvent(mcRun, 10, mcIn, false, true);
        for (TimingChannel ch : mcChs) {
            const int c = static_cast<int>(ch);
            if (p0.channels[c].valid) mcIn[c].localTime -= p0.channels[c].t2Ns;
        }
        mcIn[0].localTime += 4.5;
        mcIn[1].localTime += 4.8;

        const auto eMcNoCm = calib.calibrateMCEvent(mcRun, 10, mcIn, true, true,
                                                    McTargetEraPolicy::MatchedGeometryOnly, false);
        const auto eMcCm   = calib.calibrateMCEvent(mcRun, 10, mcIn, true, true,
                                                    McTargetEraPolicy::MatchedGeometryOnly, true);
        const auto dMcNoCm = TimingCalibrator::fitDownstreamReference(eMcNoCm);
        const auto dMcCm   = TimingCalibrator::fitDownstreamReference(eMcCm);
        const auto hMcPtCm   = TimingCalibrator::evaluateBackwardHypothesis(eMcCm, dMcCm, true, true);
        const auto hMcConeNo = calib.evaluateBackwardHypothesisCone(
            eMcNoCm, dMcNoCm, eMcNoCm.resolvedTargetPeriod, 80.0, 0.0, 0.0, 80.0, 0.0, 0.0, 30.0, true, true);
        const auto hMcConeCm = calib.evaluateBackwardHypothesisCone(
            eMcCm, dMcCm, eMcCm.resolvedTargetPeriod, 80.0, 0.0, 0.0, 80.0, 0.0, 0.0, 30.0, true, true);

        require(hMcPtCm.valid && hMcConeNo.valid && hMcConeCm.valid, "MC cone backward hypotheses valid");
        requireNear(hMcConeCm.dtCombNs, hMcConeNo.dtCombNs, 1e-11,
                    "MC evaluateBackwardHypothesisCone preserves exact common-mode cancellation in dtCombNs");
        requireNear(hMcConeCm.dt10Ns, hMcPtCm.dt10Ns, 1e-12,
                    "MC evaluateBackwardHypothesisCone preserves VetoNu dt10Ns (does not subtract Data tBar/tw)");
        require(hMcConeCm.sigmaDt0Ns > hMcPtCm.sigmaDt0Ns,
                "MC evaluateBackwardHypothesisCone inflates sigmaDt0Ns cleanly by spatial variance");
    }

    std::cout << "[PASS] Stage 220 P1-5 analytical circle-rectangle area (max |dtBar|=" << maxTbarDiff
              << " ns, max |dsigSp|=" << maxSigSpDiff << " ns) & cone hypothesis verified\n";
}

} // namespace

int main(int argc, char* argv[]) {
    const std::string calibDir = (argc > 1) ? argv[1] : "AnalysisZipFramework/config/timing_calib";
    TimingCalibrator calib;
    calib.loadFromDirectory(calibDir);

    testAudit003StatusHelpers();
    testAudit005Counterexamples();
    testGlsAnalyticalPropagation();
    testUnwrapAndFiveRuns(calib);
    testAudit006PeriodsRunsAndMcCommonMode(calib);
    testStage220LhcClockPeriod(calib);
    testStage220PostTrimAndCosmicGuard(calib);
    testStage220TimingPairAndRescue(calib);
    testStage220CholeskySmearingAnd2DGls(calib);
    testStage220HardwareEmulatorClosure(calib);
    testStage220AnalyticalCircleRegionAndCone(calib);

    std::cout << "ALL C++ TIMING CALIBRATION TESTS PASSED!\n";
    return 0;
}
