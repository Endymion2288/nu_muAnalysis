#include "TimingCalibration.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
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

        // 2) Single-sided +16 ns on BCID only -> rejected (rUnwrap == 9.0 ns > 6.25 ns)
        {
            auto in2 = inputs;
            in2[static_cast<int>(TimingChannel::VetoNu0)].bcidTime += 16.0;
            const auto out = calib.calibrateDataEvent(r, in2, false, true);
            const auto& vn = out.channels[static_cast<int>(TimingChannel::VetoNu0)];
            require(!vn.valid && vn.unwrapFailed, "Single-sided +16 ns BCID must fail unwrap");
            requireNear(vn.rUnwrapNs, 9.0, 1e-9, "Single-sided +16 ns rUnwrap == 9.0 ns");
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
                        "Reassigned anchor prevents -25 ns bunch flip on VetoNu0!");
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

    const int N = 15000;
    double sumT0Indep = 0.0, sumT0SqIndep = 0.0;
    double sumT0Cm = 0.0, sumT0SqCm = 0.0;
    double maxDtDiff = 0.0;
    double sumDtCm = 0.0, sumDtSqCm = 0.0;
    double sumSmearVn0Sq = 0.0;
    const auto diagCov = TimingCovarianceModel::diagonal();

    for (int i = 0; i < N; ++i) {
        const auto eInd = calib.calibrateMCEvent(mcRun, i, mcIn, true, true, McTargetEraPolicy::MatchedGeometryOnly, false);
        const auto eCm  = calib.calibrateMCEvent(mcRun, i, mcIn, true, true, McTargetEraPolicy::MatchedGeometryOnly, true);
        const auto dInd = TimingCalibrator::fitDownstreamReference(eInd, TimingCalibrator::defaultDownstreamMask(), 0u, diagCov);
        const auto dCm  = TimingCalibrator::fitDownstreamReference(eCm, TimingCalibrator::defaultDownstreamMask(), 0u, diagCov);
        require(dInd.valid && dCm.valid, "MC synthetic downstream fit valid");

        sumT0Indep += dInd.t0Ns;
        sumT0SqIndep += dInd.t0Ns * dInd.t0Ns;
        sumT0Cm += dCm.t0Ns;
        sumT0SqCm += dCm.t0Ns * dCm.t0Ns;

        const double dtInd = eInd.channels[0].tCalNs - dInd.t0Ns;
        const double dtCm  = eCm.channels[0].tCalNs - dCm.t0Ns;
        maxDtDiff = std::max(maxDtDiff, std::abs(dtCm - dtInd));
        sumDtCm += dtCm;
        sumDtSqCm += dtCm * dtCm;
        sumSmearVn0Sq += eCm.channels[0].t1Ns * eCm.channels[0].t1Ns;
    }

    const double muInd = sumT0Indep / N;
    const double sigInd = std::sqrt(sumT0SqIndep / N - muInd * muInd);
    const double muCm = sumT0Cm / N;
    const double sigCm = std::sqrt(sumT0SqCm / N - muCm * muCm);
    const double muDt = sumDtCm / N;
    const double sigDt = std::sqrt(sumDtSqCm / N - muDt * muDt);
    const double expSigDt = std::sqrt(sumSmearVn0Sq / N + sigInd * sigInd);

    require(sigInd > 0.09 && sigInd < 0.14, "Independent-only MC sigma(t0_down) reproduces ~0.11 ns deficit");
    requireNear(sigCm, 0.336, 0.015, "Common-mode MC sigma(t0_down) matches Data 0.3359 ns");
    requireNear(muCm, -0.1646, 0.015, "Common-mode MC mu(t0_down) matches Data -0.1646 ns");
    require(maxDtDiff < 1e-11, "Common-mode smearing cancels identically in VetoNu0_dt!");
    requireNear(sigDt, expSigDt, 0.015, "VetoNu0_dt width matches analytical smeared width");

    std::cout << "[PASS] AUDIT-006 & P2 MC Common-Mode: sigma(t0) " << sigInd << " -> " << sigCm
              << " ns (mu=" << muCm << " ns), max |dt_cm - dt_indep|=" << maxDtDiff
              << " ns, sigma(dt0)=" << sigDt << " ns\n";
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

    std::cout << "ALL C++ TIMING CALIBRATION TESTS PASSED!\n";
    return 0;
}
