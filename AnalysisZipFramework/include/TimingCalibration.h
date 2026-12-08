#ifndef TIMING_CALIBRATION_H
#define TIMING_CALIBRATION_H

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace TimingCalib {

enum class TimingChannel : int {
    VetoNu0 = 0,
    VetoNu1 = 1,
    Veto10 = 2,
    Veto11 = 3,
    Veto20 = 4,
    Veto21 = 5,
    Timing01 = 6,
    Timing23 = 7,
    Preshower0 = 8,
    Preshower1 = 9,
    Preshower2 = 10,
    Preshower3 = 11,
    Muon0 = 12,
    Muon1 = 13,
    kNumChannels = 14
};

enum class TimingStation : int {
    VetoNu = 0,
    Veto1 = 1,
    Veto2 = 2,
    Timing = 3,
    Preshower = 4,
    Muon = 5,
    kNumStations = 6
};

// Exact Calypso xAOD::WaveformStatus bitmasks (xAODFaserWaveform/WaveformDefs.h)
enum class WaveformStatusBit : uint32_t {
    ThresholdFailed = 1u << 0, // 1   (bit 0): No hit found over threshold
    Secondary       = 1u << 1, // 2   (bit 1): Second or more hit found in raw waveform
    WaveOverflow    = 1u << 2, // 4   (bit 2): Overflows removed from fit
    BaselineFailed  = 1u << 3, // 8   (bit 3): Baseline determination failed
    GFitFailed      = 1u << 4, // 16  (bit 4): Gaussian fit failed (NOT secondary pulse!)
    CBFitFailed     = 1u << 5, // 32  (bit 5): CrystalBall fit failed
    ClockInvalid    = 1u << 6, // 64  (bit 6): Clock invalid
    WaveformMissing = 1u << 7, // 128 (bit 7): Input waveform data missing
    WaveformInvalid = 1u << 8, // 256 (bit 8): Input waveform data length mismatch
    TimingShifted   = 1u << 9  // 512 (bit 9): Digitizer-2 hit shifted for trigger
};

enum class WaveformValidityReason : uint8_t {
    Ok = 0,               // Clean hit (status == 0 or 512)
    NegativeSentinel = 1, // status < 0 (missing branch / sentinel)
    MissingOrInvalid = 2, // WAVEFORM_MISSING (128) or WAVEFORM_INVALID (256)
    ClockInvalid = 3,     // CLOCK_INVALID (64)
    BaselineFailed = 4,   // BASELINE_FAILED (8)
    ThresholdFailed = 5,  // THRESHOLD_FAILED (1)
    WaveOverflow = 6,     // WAVE_OVERFLOW (4)
    FitFailed = 7,        // GFIT_FAILED (16) or CBFIT_FAILED (32)
    SecondaryPulse = 8,   // SECONDARY (2)
    UnknownFlag = 9       // Any unrecognized bit >= 10 set
};

constexpr int kNumChannels = static_cast<int>(TimingChannel::kNumChannels);
constexpr int kNumStations = static_cast<int>(TimingStation::kNumStations);
constexpr int kGridN = 12;
constexpr double kGridMinMm = -150.0;
constexpr double kGridMaxMm = 150.0;
constexpr double kGridStepMm = (kGridMaxMm - kGridMinMm) / kGridN; // 25.0 mm
constexpr double kSpeedOfLightMPerNs = 0.299792458;
constexpr double kLhcClockFrequencyMHz = 40.07897; // Calypso WaveformClock_v1.cxx:34-35
constexpr double kLhcClockPeriodNs = 1000.0 / kLhcClockFrequencyMHz; // 24.95074100... ns
constexpr double kHalfClockPeriodNs = 0.5 * kLhcClockPeriodNs;       // 12.4753705 ns
constexpr double kQuarterClockPeriodNs = 0.25 * kLhcClockPeriodNs;   //  6.23768525 ns
constexpr double kDig2AliasPhaseNs = kLhcClockPeriodNs - 16.0;       //  8.95074100 ns
constexpr double kBunchSpacingNs = kLhcClockPeriodNs;                // Backward-compatible alias
constexpr double kMaxUnwrapResidualNs = kQuarterClockPeriodNs;
constexpr double kMaxAnchorStationMismatchNs = kQuarterClockPeriodNs;
constexpr double kMaxDig2ShiftNs = 3.0;
constexpr uint32_t kWaveformKnownBitsMask = 0x3FFu;
constexpr uint32_t kTimingAllowedStatusMask = static_cast<uint32_t>(WaveformStatusBit::TimingShifted);
constexpr uint32_t kChargeFatalStatusMask =
    static_cast<uint32_t>(WaveformStatusBit::BaselineFailed) |
    static_cast<uint32_t>(WaveformStatusBit::ClockInvalid) |
    static_cast<uint32_t>(WaveformStatusBit::WaveformMissing) |
    static_cast<uint32_t>(WaveformStatusBit::WaveformInvalid);

// Canonical Run 3 period boundaries (unified across TimingCalibration, Analyis, and scripts)
constexpr int kRunBoundary2022_2023 = 10000;
constexpr int kRunBoundary2023_2024 = 14000;
constexpr int kRunCaloNuStart = 15821;
constexpr int kRunCaloNuEnd = 16924;
constexpr int kRunBoundary2024_2025 = 18500;
constexpr int kRunBoundary2025_2026 = 21500;

struct ChannelMeta {
    TimingChannel id;
    const char* name;
    double zMeters;
    double mipThresholdPC;
    double defaultSigmaNs;
    TimingStation station;
    int plateGroup;
    bool isFrontDownstream;
    bool isBackDownstream;
};

struct RawChannelInput {
    bool present{false};
    bool goodStatus{false};
    double bcidTime{0.0};
    double triggerTime{0.0};
    double localTime{0.0};
    double rawCharge{0.0};
    double width{0.0};
    double xMm{999999.0};
    double yMm{999999.0};
    bool validPos{false};
    int rawStatus{0};
    bool isDigitizer2{false};
    double sigmaScale{1.0};          // sqrt(2.0) when Timing pair rescued from single unsaturated PMT
    bool singlePmtRescued{false};    // true if one Timing PMT had WaveOverflow (bit 2) and was rescued
    double pairDiffResidNs{std::numeric_limits<double>::quiet_NaN()}; // Timing r_LR residual [ns]
};

struct CalibratedChannelResult {
    bool valid{false};
    bool unwrapFailed{false};
    bool aboveMip{false};
    double t1Ns{0.0};
    double t2Ns{0.0};
    double rUnwrapNs{0.0};
    double tCalNs{0.0};
    double sigmaCalNs{0.0};
    // Stage 220 (P0-4): Explicit MC smearing width & pre-smear calibrated time (never overload t1Ns!)
    double sigmaSmearNs{0.0};
    double tCalNoSmearNs{std::numeric_limits<double>::quiet_NaN()};
    // AUDIT-005d anti-BCID unwrap & digitizer diagnostics
    int nBunchShift{0};
    double dTrigAnchorNs{0.0};
    bool near16NsShift{false};
    bool stationUnwrapAnomaly{false};
    bool isDigitizer2{false};
};

struct EventTimingOutput {
    int anchorChannel{-1};
    std::array<CalibratedChannelResult, kNumChannels> channels{};
    // AUDIT-005d multi-station & digitizer unwrap consistency diagnostics
    int nEligibleDownStations{0};
    bool anchorReassigned{false};
    bool anchorBcidPhaseAnomaly{false};
    bool unwrapInterStationAnomaly{false};
    bool hasSuspect16NsShift{false};
    bool dig2ShiftAnomaly{false};
    double maxDownstreamTrigSpreadNs{0.0};
    double dig2MinusDig1TrigNs{0.0};
    // AUDIT-006 era tracking
    std::string resolvedTargetPeriod;
    bool isUpgradeEraExtrapolated{false};
};

/**
 * Guaranteed-SPD covariance model for Generalized Least Squares (GLS) downstream
 * timing reference and full variance propagation Var(dt_k) = C_kk + a^T C_DD a - 2 C_kD a.
 */
struct TimingCovarianceModel {
    double rhoSamePlate{0.50};        // Same physical plate (PS0-PS2, PS1-PS3)
    double rhoSameStation{0.20};      // Same physical station, distinct plate (V10-V11, V20-V21, PS0-PS1, M0-M1, VN0-VN1)
    double sigmaSharedBoardNs{0.04};  // Shared digitizer-board jitter (Dig-1 vs Dig-2)
    double sigmaTrackExtrapNs{0.03};  // Shared track-extrapolation / shower-front correlation (OU kernel exp(-|dz|/L_z))
    double trackCorrLengthM{2.0};     // Longitudinal correlation length L_z [m] for OU kernel
    double sigmaGlobalCommonNs{0.0};  // Event-level common arrival spread (cancels in dt_k, adds to Var(t0_down))

    static constexpr TimingCovarianceModel diagonal() {
        return TimingCovarianceModel{0.0, 0.0, 0.0, 0.0, 2.0, 0.0};
    }
    static constexpr TimingCovarianceModel defaultGls() {
        return TimingCovarianceModel{0.50, 0.20, 0.04, 0.03, 2.0, 0.0};
    }
    bool isDiagonal() const {
        return rhoSamePlate <= 0.0 && rhoSameStation <= 0.0 &&
               sigmaSharedBoardNs <= 0.0 && sigmaTrackExtrapNs <= 0.0 &&
               sigmaGlobalCommonNs <= 0.0;
    }
};

/**
 * Per-event precomputed 14x14 symmetric covariance cache (zero std::exp() via
 * thread_local OU table) for reuse across multiple GLS fits on the same event.
 */
struct EventCovCache {
    std::array<double, kNumChannels * kNumChannels> cov{};
    uint32_t validMask{0}; // Bitmask of channels with finite sigmaCalNs > 0
    bool useCov{false};    // True when TimingCovarianceModel is non-diagonal

    double at(int chA, int chB) const {
        return cov[static_cast<std::size_t>(chA * kNumChannels + chB)];
    }
};

struct DownstreamRefGuardConfig {
    int minChannels{2};
    int minStations{2};
    double maxAbsT0Ns{2.5};
    double maxChi2Ndof{10.0};
    double maxTrimShiftNs{0.75};
    double maxStationSpreadNs{2.0};
    double maxSplitDiffNs{1.5};
    double maxSplitPull{3.5};
    bool requireIndependentSplit{false};
    bool rejectTrimmedSplitCollapse{true};
    bool rejectEventUnwrapAnomaly{true};
    bool ignoreBcidPhaseAnomaly{false};

    static constexpr DownstreamRefGuardConfig zeroMuonStrict() {
        return DownstreamRefGuardConfig{
            2,     // minChannels
            2,     // minStations
            1.5,   // maxAbsT0Ns (~4.5 sigma of Data sigma(t0_down) = 0.336 ns)
            5.0,   // maxChi2Ndof
            0.50,  // maxTrimShiftNs
            1.5,   // maxStationSpreadNs
            1.0,   // maxSplitDiffNs
            3.0,   // maxSplitPull
            true,  // requireIndependentSplit (both Front and Back spectrometer halves required)
            true,  // rejectTrimmedSplitCollapse
            true,  // rejectEventUnwrapAnomaly
            false  // ignoreBcidPhaseAnomaly
        };
    }

    static constexpr DownstreamRefGuardConfig nonCollidingPhaseFree() {
        DownstreamRefGuardConfig cfg{};
        cfg.maxAbsT0Ns = 1e9;              // Non-colliding cosmics arrive uniformly over 24.95 ns
        cfg.ignoreBcidPhaseAnomaly = true; // Do not reject uniform BCID phase on non-colliding triggers
        return cfg;
    }
};

struct DownstreamRefResult {
    // Original fields (preserved identically for backwards compatibility)
    bool valid{false};
    int nUsed{0};
    double t0Ns{0.0};
    double sigmaT0Ns{0.0};
    double chi2{0.0};
    int ndof{0};
    uint32_t usedMask{0};

    // AUDIT-005a: Physical station identity
    int nStationsUsed{0};
    uint32_t stationUsedMask{0};

    // AUDIT-005b: GLS weight vector (sums to 1 over usedMask)
    bool usedGls{false};
    std::array<double, kNumChannels> glsWeights{};

    // AUDIT-005c: Untrimmed diagnostics (detects aggressive LOO trimming & coherent shifts)
    int nUsedUntrimmed{0};
    int nStationsUntrimmed{0};
    int nTrimmed{0};
    uint32_t untrimmedMask{0};
    uint32_t trimmedMask{0};
    double t0UntrimmedNs{0.0};
    double sigmaT0UntrimmedNs{0.0};
    double chi2Untrimmed{0.0};
    int ndofUntrimmed{0};
    double trimShiftNs{0.0};
    double maxStationSpreadNs{0.0};
    double maxStationSpreadUntrimmedNs{0.0};
    double maxChannelSpreadNs{0.0};

    // AUDIT-005c: Independent Front ({Veto1,Veto2,Timing}) vs Back ({Preshower,Muon}) split-station consistency
    bool splitValid{false};
    double t0FrontNs{std::numeric_limits<double>::quiet_NaN()};
    double sigmaT0FrontNs{std::numeric_limits<double>::quiet_NaN()};
    double t0BackNs{std::numeric_limits<double>::quiet_NaN()};
    double sigmaT0BackNs{std::numeric_limits<double>::quiet_NaN()};
    double splitDiffNs{std::numeric_limits<double>::quiet_NaN()};
    double splitSigmaNs{std::numeric_limits<double>::quiet_NaN()};
    double splitPull{std::numeric_limits<double>::quiet_NaN()};

    bool splitUntrimmedValid{false};
    double splitDiffUntrimmedNs{std::numeric_limits<double>::quiet_NaN()};
    double splitPullUntrimmed{std::numeric_limits<double>::quiet_NaN()};

    // Stage 220 (BUG-1): Post-trim unwrap & +-16 ns diagnostics evaluated on surviving usedMask
    bool postTrimUnwrapAnomaly{false};
    bool postTrimSuspect16Ns{false};
    bool postTrimUnwrapAnomalyPhaseFree{false};

    bool passesStationGuard{false};
};

struct PairedDownstreamAB {
    DownstreamRefResult withPS23;
    DownstreamRefResult legacyNoPS23;
    bool bothValid{false};
    double deltaT0Ns{std::numeric_limits<double>::quiet_NaN()};
    double deltaSigmaT0Ns{std::numeric_limits<double>::quiet_NaN()};
    int deltaNUsed{0};
    int deltaNStations{0};
};

struct SpeedFitResult {
    bool valid{false};
    int nUsed{0};
    double t0Ns{0.0};
    double sigmaT0Ns{0.0};
    double sRelNsPerM{0.0};
    double beta{1.0};
    double sigmaBeta{0.0};
    double chi2{0.0};
    int ndof{0};
};

/**
 * Per-channel Leave-One-Out GLS arrival & residual summary computed in O(m^2)
 * via single precision-matrix Schur complement across all channels in an event.
 */
struct LeaveOneOutChannelResult {
    bool valid{false};
    int nUsed{0};
    double t0LooNs{std::numeric_limits<double>::quiet_NaN()};
    double sigmaT0LooNs{std::numeric_limits<double>::quiet_NaN()};
    double residualNs{std::numeric_limits<double>::quiet_NaN()};
    double sigmaDiffNs{std::numeric_limits<double>::quiet_NaN()};
    double pull{std::numeric_limits<double>::quiet_NaN()};
};

struct RegionCalibResult {
    bool valid{false};
    double tBarEffNs{0.0};
    double sigmaSpatialNs{0.0};
    double tCalNs{0.0};
    double sigmaCalNs{0.0};
};

struct RunOffsets {
    int run{0};
    std::string period;
    std::array<bool, kNumChannels> hasBcidRef{};
    std::array<double, kNumChannels> tRefBcid{};
    std::array<bool, kNumChannels> hasTrigRef{};
    std::array<double, kNumChannels> tTrigRelRef{};
};

struct ExcludedRunInfo {
    int run{0};
    std::string period;
    std::string reason;
    double lumiPbInverse{0.0};
};

struct TimingPairCalib {
    bool valid{false};
    double dtRefNs{0.0};            // Mean (t_PMT1 - t_PMT0) at x = 0 [ns]
    double slopeLRNsPerMm{0.0};     // d(t_PMT1 - t_PMT0)/dx [ns/mm] (Data: ~+0.014, MC24: ~-0.0154)
    double maxAbsResidNs{3.5};      // 4.5-sigma consistency cut [ns]
    bool enableSinglePmtRescue{true};
};

struct VetoNuTailModel {
    bool enabled{false};
    double tailFrac0{0.0};      // Positive non-Gaussian tail fraction for VetoNu0 (e.g. 0.01-0.05)
    double tailScaleNs0{1.5};   // Exponential / shifted-tail scale [ns] for VetoNu0
    double tailShiftNs0{0.5};   // Minimum positive shift [ns]
    double tailFrac1{0.0};
    double tailScaleNs1{1.5};
    double tailShiftNs1{0.5};
    double copulaRho{0.35};     // Bivariate Gaussian copula correlation between VetoNu0 & VetoNu1 tails
};

struct McHardwareEmulationOptions {
    bool applySmearing{true};
    bool applyCommonMode{true};
    bool applyDataTofAndTimeWalk{true};
    bool applyDig2StatusBit{true};     // Sets status bit 9 (512) on Preshower & Muon channels
    double injectShift16NsProb{0.0};   // Optional stress-test injection probability per channel
    int representativeDataRun{-1};     // If <=0, picks first calibrated Data run in targetPeriod
};

struct PeriodTofMap {
    std::string period;
    std::array<std::array<double, kGridN * kGridN>, kNumChannels> tBar{};
    std::array<std::array<double, kGridN * kGridN>, kNumChannels> sigma2D{};
    std::array<std::array<double, kGridN * kGridN>, kNumChannels> ampA{};
    std::array<std::array<double, kGridN * kGridN>, kNumChannels> powerA{};
    std::array<std::array<double, kGridN * kGridN>, kNumChannels> floorC{};
    std::array<std::array<bool, kGridN * kGridN>, kNumChannels> hasPowerLaw{};
    std::array<std::vector<double>, kNumChannels> timeWalkQ{};
    std::array<std::vector<double>, kNumChannels> timeWalkDt{};
    TimingCovarianceModel covModel{TimingCovarianceModel::defaultGls()};
    bool hasCovModel{false};
    std::array<TimingPairCalib, 2> timingPairCalib{};
};

struct McChannelCalib {
    bool valid{false};
    double tMcRefNs{0.0};
    double slopeXNsPerMm{0.0};
    double slopeYNsPerMm{0.0};
    double ampA{0.0};
    double powerA{0.5};
    double floorC{0.025};
    bool hasPowerLaw{false};
    std::vector<double> timeWalkQ{};
    std::vector<double> timeWalkDt{};
};

struct PeriodCommonModeModel {
    double muCommonNs{0.0};         // Period-level common t0_down mean offset (cancels in dt_k)
    double sigmaCommonNs{0.315};    // Event-level common-mode arrival jitter (LHC bunch length + clock phase)
    double rhoStationSmear{0.0};    // Fraction of per-channel smearing variance shared within physical station
};

struct McFamilyModel {
    std::string name;
    std::array<McChannelCalib, kNumChannels> channels{};
    std::array<TimingPairCalib, 2> timingPairCalib{};
};

struct McRunOverride {
    int run{0};
    std::string family;
    std::array<bool, kNumChannels> hasTRef{};
    std::array<double, kNumChannels> tRefNs{};
};

enum class McTargetEraPolicy : int {
    MatchedGeometryOnly = 0,     // Never silently extrapolate mc24 to 2025/2026
    Explicit2025_2026Bridge = 1  // Opt-in bridging of mc24_noCaloNu to 2025/2026 with explicit flag
};

struct McTargetPeriodInfo {
    std::string period;
    bool isUpgradeEraExtrapolated{false};
    std::string eraStatus;
};

struct BackwardHypoResult {
    bool valid{false};
    int nActiveLayers{0};
    int nValidLayers{0};
    double dtCombNs{0.0};
    double zComb{0.0};
    double dt10Ns{0.0};
    double chi2Mu{0.0};
    double chi2NuBack{0.0};
    double deltaChi2Back{0.0};
    // AUDIT-005b: GLS-propagated uncertainties
    double sigmaDtCombNs{0.0};
    double sigmaDt0Ns{0.0};
    double sigmaDt1Ns{0.0};
};

enum class DownstreamMode : int {
    AllValid = 0,
    TimingGeom = 1,
    Trimmed3Sigma = 2
};

/**
 * Thread-safe compiled scintillator timing calibrator implementing Steps 1-5
 * of the Run 3 VetoNu timing pipeline with strict Calypso status validation,
 * physical-station GLS downstream reference covariance propagation, untrimmed
 * and split-station coherent-shift guards, multi-station unwrap consistency
 * diagnostics, and hierarchical common-mode + per-channel MC smearing.
 */
class TimingCalibrator {
public:
    TimingCalibrator() = default;

    void loadFromDirectory(const std::string& calibDir);
    void loadOffsetsJson(const std::string& path);
    void loadTofMapsJson(const std::string& path);
    void loadMcCalibJson(const std::string& path);

    bool hasOffsets() const { return !m_runOffsets.empty(); }
    bool hasTofMaps() const { return !m_periodMaps.empty(); }
    bool hasMcCalib() const { return !m_mcFamilies.empty(); }
    bool isRunCalibrated(int run) const { return m_runOffsets.find(run) != m_runOffsets.end(); }
    bool isRunExcluded(int run) const { return m_excludedRuns.find(run) != m_excludedRuns.end(); }
    std::string runExclusionReason(int run) const;
    bool getChannelRunOffsets(int run, int chIdx, double& tRefBcidOut, double& tTrigRelOut) const;
    PeriodCommonModeModel periodCommonMode(const std::string& period) const;
    void setPeriodCommonMode(const std::string& period, const PeriodCommonModeModel& model);
    TimingCovarianceModel periodCovarianceModel(const std::string& period) const;
    void setPeriodCovarianceModel(const std::string& period, const TimingCovarianceModel& model);
    VetoNuTailModel periodVetoNuTailModel(const std::string& period) const;
    void setPeriodVetoNuTailModel(const std::string& period, const VetoNuTailModel& model);
    const TimingPairCalib* getDataTimingPairCalib(const std::string& period, int pairIdx) const;
    const TimingPairCalib* getMcTimingPairCalib(int run, int pairIdx) const;

    static const std::array<ChannelMeta, kNumChannels>& channelMetadata();
    static TimingStation stationForChannel(int chIdx);
    static uint32_t stationMaskFromChannelMask(uint32_t chMask);
    static int countDistinctStations(uint32_t chMask);
    static std::string periodForDataRun(int run);
    static std::string mcFamilyForRun(int run);
    static McTargetPeriodInfo targetDataPeriodInfoForMC(
        int run,
        int64_t eventID,
        McTargetEraPolicy policy = McTargetEraPolicy::MatchedGeometryOnly);
    static std::string targetDataPeriodForMC(int run, int64_t eventID);
    static double wrapLhcClock(double dtNs);
    static double wrap25(double dtNs) { return wrapLhcClock(dtNs); }

    // AUDIT-003: Unified Calypso WaveformDefs.h status helpers
    static bool isGoodTimingWaveformStatus(int status) {
        return status >= 0 && (static_cast<uint32_t>(status) & ~kTimingAllowedStatusMask) == 0u;
    }
    static bool isGoodWaveformStatus(int status) {
        return isGoodTimingWaveformStatus(status);
    }
    static bool isGoodChargeWaveformStatus(int status, bool allowOverflow = false) {
        if (status < 0) return false;
        const uint32_t u = static_cast<uint32_t>(status);
        if ((u & ~kWaveformKnownBitsMask) != 0u) return false;
        if ((u & kChargeFatalStatusMask) != 0u) return false;
        if (!allowOverflow && (u & static_cast<uint32_t>(WaveformStatusBit::WaveOverflow)) != 0u) {
            return false;
        }
        return true;
    }
    static bool isGoodRawChargeReferenceStatus(int status) {
        return isGoodTimingWaveformStatus(status);
    }
    static bool isDigitizer2Status(int status) {
        return status >= 0 &&
               (static_cast<uint32_t>(status) & static_cast<uint32_t>(WaveformStatusBit::TimingShifted)) != 0u;
    }
    static WaveformValidityReason classifyWaveformStatus(int status);
    static const char* waveformValidityReasonName(WaveformValidityReason reason);

    /**
     * Canonical status-aware circular-safe combination of two PMT channels on the same
     * Timing bar (Timing0+Timing1 -> Timing01, Timing2+Timing3 -> Timing23) with strict
     * Calypso status enforcement, mixed Dig-1/Dig-2 guard, calibrated r_LR cut, and
     * optional single-PMT WaveOverflow rescue.
     */
    static RawChannelInput combineTimingPairWithStatus(
        int st0, double bcid0, double trig0, double loc0, double qRaw0, double width0,
        int st1, double bcid1, double trig1, double loc1, double qRaw1, double width1,
        double xMm, double yMm, bool validPos,
        const TimingPairCalib* pairCal = nullptr);

    /**
     * Canonical status-aware MC combination of two PMT channels on the same Timing bar
     * using localtime with calibrated r_LR cut and optional single-PMT WaveOverflow rescue.
     */
    static RawChannelInput combineTimingPairMCWithStatus(
        int st0, double loc0, double qRaw0, double width0,
        int st1, double loc1, double qRaw1, double width1,
        double xMm, double yMm, bool validPos,
        const TimingPairCalib* pairCal = nullptr);

    /**
     * Legacy circular-safe combination of two PMT channels on the same Timing bar
     * (delegates cleanly to combineTimingPairWithStatus).
     */
    static RawChannelInput combineTimingPair(
        bool good0, double bcid0, double trig0, double loc0, double qRaw0, double width0,
        bool good1, double bcid1, double trig1, double loc1, double qRaw1, double width1,
        double xMm, double yMm, bool validPos,
        bool isDig2 = false);

    /**
     * Legacy MC combination of two PMT channels on the same Timing bar using localtime
     * (delegates cleanly to combineTimingPairMCWithStatus).
     */
    static RawChannelInput combineTimingPairMC(
        bool good0, double loc0, double qRaw0, double width0,
        bool good1, double loc1, double qRaw1, double width1,
        double xMm, double yMm, bool validPos);

    /**
     * Step 1+2+3+4 calibration on a single collision-data event with multi-station
     * anchor consensus, +-16 ns shift detection, and Digitizer-2 alignment checks.
     */
    EventTimingOutput calibrateDataEvent(
        int run,
        const std::array<RawChannelInput, kNumChannels>& inputs,
        bool applyTofMap = true,
        bool allowSubMipVetoNu = false) const;

    /**
     * Step 5 calibration and deterministic correlated 14x14 Cholesky + common-mode +
     * optional VetoNu heavy-tail bivariate Gaussian copula residual smearing for MC.
     */
    EventTimingOutput calibrateMCEvent(
        int run,
        int64_t eventID,
        const std::array<RawChannelInput, kNumChannels>& inputs,
        bool applySmearing = true,
        bool allowSubMipVetoNu = true,
        McTargetEraPolicy eraPolicy = McTargetEraPolicy::MatchedGeometryOnly,
        bool applyCommonModeSmearing = true) const;

    /**
     * Forward hardware BCID/clock/trigger/Dig-2 emulator synthesizing collision-data
     * RawChannelInput observables from calibrated MC so MC can run through the exact
     * calibrateDataEvent() pipeline with < 1e-6 ns closure across prompt and Zone-B.
     */
    std::array<RawChannelInput, kNumChannels> emulateDataHardwareTimingOnMC(
        int mcRun,
        int64_t eventID,
        const std::array<RawChannelInput, kNumChannels>& mcInputs,
        int& resolvedDataRunOut,
        const McHardwareEmulationOptions& opts = McHardwareEmulationOptions{},
        McTargetEraPolicy eraPolicy = McTargetEraPolicy::MatchedGeometryOnly) const;

    /**
     * Look up 2D TOF offset, time-walk offset, and charge-parameterized uncertainty
     * at position (xMm, yMm) and raw charge qRawPC.
     */
    void lookupPoint(
        const std::string& period,
        int chIdx,
        double xMm,
        double yMm,
        double qRawPC,
        double& tBarOut,
        double& timeWalkOut,
        double& sigmaOut) const;

    /**
     * Quirk Eqs. (E10)-(E15) circular-cone area-weighted calibration for VetoNu0/1
     * when hit position lies within radiusMm around (xCenterMm, yCenterMm).
     */
    RegionCalibResult calibrateCircularRegion(
        const std::string& period,
        int chIdx,
        double t2Ns,
        double qRawPC,
        double xCenterMm,
        double yCenterMm,
        double radiusMm) const;

    using EventCovCache = ::TimingCalib::EventCovCache;
    using LeaveOneOutChannelResult = ::TimingCalib::LeaveOneOutChannelResult;

    /**
     * Precompute the 14x14 per-event covariance matrix once (honoring per-event
     * isDigitizer2 and every term of computeChannelCovariance identically).
     */
    static EventCovCache buildEventCovarianceCache(
        const EventTimingOutput& evt,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    /**
     * Exact covariance element C_{chA, chB} under the SPD TimingCovarianceModel.
     */
    static double computeChannelCovariance(
        int chA,
        int chB,
        const EventTimingOutput& evt,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    /**
     * Full GLS variance propagation: sqrt(C_kk + alpha^T C_DD alpha - 2 C_kD alpha)
     * for dt_k = t_k - t0_down.
     */
    static double computeDeltaTSigma(
        const EventTimingOutput& evt,
        const DownstreamRefResult& down,
        int targetCh,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    static double computeDeltaTSigmaCached(
        const EventTimingOutput& evt,
        const EventCovCache& cache,
        const DownstreamRefResult& down,
        int targetCh);

    /**
     * GLS downstream arrival time t0_down incorporating C_DD covariance,
     * physical station multiplicity, and Front-vs-Back split-station diagnostics.
     */
    static DownstreamRefResult fitDownstreamReference(
        const EventTimingOutput& evt,
        uint32_t allowedMask = defaultDownstreamMask(),
        uint32_t excludeMask = 0,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    static DownstreamRefResult fitDownstreamReferenceCached(
        const EventTimingOutput& evt,
        const EventCovCache& cache,
        uint32_t allowedMask = defaultDownstreamMask(),
        uint32_t excludeMask = 0);

    /**
     * Variant downstream arrival estimator supporting AllValid, TimingGeom, and
     * station-preserving Trimmed3Sigma outlier rejection with full untrimmed diagnostics.
     */
    static DownstreamRefResult fitDownstreamReferenceMode(
        const EventTimingOutput& evt,
        DownstreamMode mode,
        double leadYAtTrigMm = std::numeric_limits<double>::quiet_NaN(),
        const std::array<RawChannelInput, kNumChannels>* inputs = nullptr,
        uint32_t allowedMask = defaultDownstreamMask(),
        uint32_t excludeMask = 0,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    static DownstreamRefResult fitDownstreamReferenceModeCached(
        const EventTimingOutput& evt,
        const EventCovCache& cache,
        DownstreamMode mode,
        double leadYAtTrigMm = std::numeric_limits<double>::quiet_NaN(),
        const std::array<RawChannelInput, kNumChannels>* inputs = nullptr,
        uint32_t allowedMask = defaultDownstreamMask(),
        uint32_t excludeMask = 0);

    /**
     * Exact brute-force Cholesky reference implementation of fitDownstreamReferenceMode
     * (test hook for randomized A/B parity verification against Schur-complement fast path).
     */
    static DownstreamRefResult fitDownstreamReferenceModeBruteForceForTest(
        const EventTimingOutput& evt,
        DownstreamMode mode,
        double leadYAtTrigMm = std::numeric_limits<double>::quiet_NaN(),
        const std::array<RawChannelInput, kNumChannels>* inputs = nullptr,
        uint32_t allowedMask = defaultDownstreamMask(),
        uint32_t excludeMask = 0,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    /**
     * Paired A/B evaluation comparing defaultDownstreamMask (with PS2/3) vs
     * legacyNoPreshower23DownstreamMask on the exact same event.
     */
    static PairedDownstreamAB fitDownstreamReferencePairedAB(
        const EventTimingOutput& evt,
        DownstreamMode mode,
        double leadYAtTrigMm = std::numeric_limits<double>::quiet_NaN(),
        const std::array<RawChannelInput, kNumChannels>* inputs = nullptr,
        uint32_t excludeMask = 0,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    static PairedDownstreamAB fitDownstreamReferencePairedABCached(
        const EventTimingOutput& evt,
        const EventCovCache& cache,
        DownstreamMode mode,
        double leadYAtTrigMm = std::numeric_limits<double>::quiet_NaN(),
        const std::array<RawChannelInput, kNumChannels>* inputs = nullptr,
        uint32_t excludeMask = 0);

    /**
     * Anti-coherent-shift / station-independence / untrimmed-consistency / unwrap-anomaly guard.
     */
    static bool passesDownstreamRefGuard(
        const DownstreamRefResult& down,
        const EventTimingOutput* evt = nullptr,
        const DownstreamRefGuardConfig& cfg = DownstreamRefGuardConfig{});

    /**
     * Backward-vs-muon likelihood ratio Delta chi2_back = chi2(H_mu) - chi2(H_nu+back)
     * with full GLS covariance propagation across VetoNu and downstream channels.
     */
    static BackwardHypoResult evaluateBackwardHypothesis(
        const EventTimingOutput& evt,
        const DownstreamRefResult& down,
        bool active0,
        bool active1,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    static BackwardHypoResult evaluateBackwardHypothesisCached(
        const EventTimingOutput& evt,
        const EventCovCache& cache,
        const DownstreamRefResult& down,
        bool active0,
        bool active1);

    /**
     * Opt-in cone-lookup backward-vs-muon hypothesis replacing VetoNu0/1 calibrated
     * times and variances with exact analytical calibrateCircularRegion(...) estimates.
     */
    BackwardHypoResult evaluateBackwardHypothesisCone(
        const EventTimingOutput& evt,
        const DownstreamRefResult& down,
        const std::string& period,
        double q0, double x0, double y0,
        double q1, double x1, double y1,
        double radiusMm,
        bool active0,
        bool active1,
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls()) const;

    /**
     * Leave-One-Out v=c arrival time estimate for channel targetCh using all other
     * valid calibrated planes in allowedMask.
     */
    static DownstreamRefResult fitLeaveOneOutArrival(
        const EventTimingOutput& evt,
        int targetCh,
        uint32_t allowedMask = defaultPrimaryMask(),
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    /**
     * Single-factorization Schur-complement Leave-One-Out arrival, residual, and
     * signed pull across all channels in allowedMask (exact match to calling
     * fitLeaveOneOutArrival + computeDeltaTSigma per channel).
     */
    static std::array<LeaveOneOutChannelResult, kNumChannels> fitAllLeaveOneOutPulls(
        const EventTimingOutput& evt,
        uint32_t allowedMask = defaultPrimaryMask(),
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    static std::array<LeaveOneOutChannelResult, kNumChannels> fitAllLeaveOneOutPullsCached(
        const EventTimingOutput& evt,
        const EventCovCache& cache,
        uint32_t allowedMask = defaultPrimaryMask());

    /**
     * 2-parameter Cholesky GLS linear regression t_cal,i = t0 + s_rel * d_i (Quirk Eqs. 30-32).
     * Reduces algebraically to WLS when cov.isDiagonal().
     */
    static SpeedFitResult fitSpeedAndArrival(
        const EventTimingOutput& evt,
        uint32_t allowedMask = defaultPrimaryMask(),
        const TimingCovarianceModel& cov = TimingCovarianceModel::defaultGls());

    static SpeedFitResult fitSpeedAndArrivalCached(
        const EventTimingOutput& evt,
        const EventCovCache& cache,
        uint32_t allowedMask = defaultPrimaryMask());

    static constexpr uint32_t channelBit(TimingChannel ch) {
        return 1u << static_cast<int>(ch);
    }

    static constexpr uint32_t stationBit(TimingStation st) {
        return 1u << static_cast<int>(st);
    }

    static constexpr uint32_t frontDownstreamMask() {
        return channelBit(TimingChannel::Veto10) |
               channelBit(TimingChannel::Veto11) |
               channelBit(TimingChannel::Veto20) |
               channelBit(TimingChannel::Veto21) |
               channelBit(TimingChannel::Timing01) |
               channelBit(TimingChannel::Timing23);
    }

    static constexpr uint32_t backDownstreamMask(bool includePS23 = true) {
        return channelBit(TimingChannel::Preshower0) |
               channelBit(TimingChannel::Preshower1) |
               channelBit(TimingChannel::Muon0) |
               channelBit(TimingChannel::Muon1) |
               (includePS23 ? (channelBit(TimingChannel::Preshower2) |
                               channelBit(TimingChannel::Preshower3))
                            : 0u);
    }

    static constexpr uint32_t legacyNoPreshower23PrimaryMask() {
        return channelBit(TimingChannel::VetoNu0) |
               channelBit(TimingChannel::VetoNu1) |
               channelBit(TimingChannel::Veto10) |
               channelBit(TimingChannel::Veto11) |
               channelBit(TimingChannel::Veto20) |
               channelBit(TimingChannel::Veto21) |
               channelBit(TimingChannel::Timing01) |
               channelBit(TimingChannel::Timing23) |
               channelBit(TimingChannel::Preshower0) |
               channelBit(TimingChannel::Preshower1) |
               channelBit(TimingChannel::Muon0) |
               channelBit(TimingChannel::Muon1);
    }

    static constexpr uint32_t legacyNoPreshower23DownstreamMask() {
        return channelBit(TimingChannel::Veto10) |
               channelBit(TimingChannel::Veto11) |
               channelBit(TimingChannel::Veto20) |
               channelBit(TimingChannel::Veto21) |
               channelBit(TimingChannel::Timing01) |
               channelBit(TimingChannel::Timing23) |
               channelBit(TimingChannel::Preshower0) |
               channelBit(TimingChannel::Preshower1) |
               channelBit(TimingChannel::Muon0) |
               channelBit(TimingChannel::Muon1);
    }

    static constexpr uint32_t defaultPrimaryMask() {
        return legacyNoPreshower23PrimaryMask() |
               channelBit(TimingChannel::Preshower2) |
               channelBit(TimingChannel::Preshower3);
    }

    static constexpr uint32_t defaultDownstreamMask() {
        return legacyNoPreshower23DownstreamMask() |
               channelBit(TimingChannel::Preshower2) |
               channelBit(TimingChannel::Preshower3);
    }

    /**
     * Deterministic Gaussian smearing helper for MC (seeded by run, eventID, streamId).
     */
    static double deterministicNormal(int run, int64_t eventID, int chIdx, double sigmaNs);

private:
    const RunOffsets* findRunOffsets(int run) const;
    const PeriodTofMap* findPeriodMap(const std::string& period) const;
    const McFamilyModel* findMcFamily(const std::string& family) const;
    const McRunOverride* findMcRunOverride(int run) const;
    static int gridIndex(double xMm, double yMm);
    static double evalTimeWalk(const PeriodTofMap& pmap, int chIdx, double qRawPC);
    static double evalMcTimeWalk(const McChannelCalib& mc, double qRawPC);
    static double evalMcSigma(const McChannelCalib& mc, double qRawPC);

    std::unordered_map<int, RunOffsets> m_runOffsets;
    std::unordered_map<int, ExcludedRunInfo> m_excludedRuns;
    std::unordered_map<std::string, int> m_periodRepRun;
    int m_fallbackRepRun{-1};
    std::unordered_map<std::string, PeriodTofMap> m_periodMaps;
    std::unordered_map<std::string, McFamilyModel> m_mcFamilies;
    std::unordered_map<int, McRunOverride> m_mcRunOverrides;
    std::unordered_map<std::string, PeriodCommonModeModel> m_periodCommonMode;
    std::unordered_map<std::string, TimingCovarianceModel> m_mcPeriodCovModel;
    std::unordered_map<std::string, TimingCovarianceModel> m_periodCovOverrides;
    std::unordered_map<std::string, VetoNuTailModel> m_periodVetoNuTail;
};

} // namespace TimingCalib

#endif // TIMING_CALIBRATION_H
