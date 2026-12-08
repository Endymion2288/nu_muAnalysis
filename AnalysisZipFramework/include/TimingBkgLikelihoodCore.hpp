#ifndef TIMING_BKG_LIKELIHOOD_CORE_HPP
#define TIMING_BKG_LIKELIHOOD_CORE_HPP

// ============================================================================
// TimingBkgLikelihoodCore.hpp
//
// Single-source pure IEEE-754 FP64 C++17 + CUDA/NVRTC exact profile likelihood
// engine for FASER nu_mu Timing added-muon background (B1, B2, B3_1hit,
// B3_2hit, B4, B5).
//
// Faithfully reproduces frozen `AnalysisZipFramework/scripts/timing_bkg_likelihood.py`
// and Stage 220 `timing_bkg_likelihood_gpu.py` (including the B5 8-knot scallop
// rightmost-crossing guard, Candidate-3 global optimality, and B5-direct
// optimality) with zero SciPy/PyTorch dependency and zero heap allocation.
//
// Compiles cleanly under:
//   - Host C++17 (GCC 13 / GCC 15, strict IEEE-754, never -ffast-math)
//   - CUDA / CuPy 13.4.1 NVRTC RawModule (-std=c++17)
// ============================================================================

#ifndef __CUDACC_RTC__
#include <cmath>
#include <cstddef>
#include <cstdint>
#endif

#ifdef __CUDACC_RTC__
#define TBL_HD __device__ inline
#define TBL_D __device__ inline
#define TBL_NOINLINE __device__ __noinline__
#elif defined(__CUDACC__)
#define TBL_HD __host__ __device__ inline
#define TBL_D __device__ inline
#define TBL_NOINLINE __host__ __device__ __noinline__
#else
#define TBL_HD inline
#define TBL_D inline
#define TBL_NOINLINE inline
#endif

namespace tbl {

#ifndef __CUDACC_RTC__
using i32 = std::int32_t;
using i64 = std::int64_t;
#else
using i32 = int;
using i64 = long long;
#endif
static_assert(sizeof(i32) == 4, "tbl::i32 must be 4 bytes");
static_assert(sizeof(i64) == 8, "tbl::i64 must be 8 bytes");

// ----------------------------------------------------------------------------
// 0. ABI Version, Constants & Portable Math Wrappers
// ----------------------------------------------------------------------------

constexpr tbl::i32 kApiVersion = 22201;

constexpr double kCl90 = 0.90;
constexpr double kCl95 = 0.95;
constexpr double kCl68 = 0.8413447460685429;

constexpr tbl::i32 kNGridJoint = 121;
constexpr tbl::i32 kNGridTopo = 97;
constexpr tbl::i32 kNB5Knots = 17;
constexpr tbl::i32 kNZLinear = 16;
constexpr tbl::i32 kNTn = 6;
constexpr tbl::i32 kNTt = 7;
constexpr tbl::i32 kTnZeroIdx = 5;
constexpr tbl::i32 kTtZeroIdx = 0;

constexpr tbl::i32 kMaxCand = 12;
constexpr tbl::i32 kMaxPopInline = 16;

constexpr double kDblEps = 2.2204460492503130808e-16;
constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kSqrt2Pi = 2.50662827463100050241576528481104525;
constexpr double kLog2Pi = 1.83787706640934548356065947281123528;
constexpr double kSqrt1_2 = 0.707106781186547524400844362104849039;
constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934381868;
constexpr double kGoldenInvPhi2 = 0.381966011250105151795413165634361882; // (3 - sqrt(5))/2

namespace m {

TBL_HD double dmin(double a, double b) { return (a < b) ? a : b; }
TBL_HD double dmax(double a, double b) { return (a > b) ? a : b; }
TBL_HD tbl::i32 imin(tbl::i32 a, tbl::i32 b) { return (a < b) ? a : b; }
TBL_HD tbl::i32 imax(tbl::i32 a, tbl::i32 b) { return (a > b) ? a : b; }
TBL_HD double clamp(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

#ifdef __CUDACC__
TBL_HD double absd(double x) { return ::fabs(x); }
TBL_HD double sqrtd(double x) { return ::sqrt(x); }
TBL_HD double logd(double x) { return ::log(x); }
TBL_HD double log1pd(double x) { return ::log1p(x); }
TBL_HD double expd(double x) { return ::exp(x); }
TBL_HD double expm1d(double x) { return ::expm1(x); }
TBL_HD double powd(double x, double y) { return ::pow(x, y); }
TBL_HD double hypotd(double x, double y) { return ::hypot(x, y); }
TBL_HD double erfcd(double x) { return ::erfc(x); }
TBL_HD double lgammad(double x) { return ::lgamma(x); }
TBL_HD double tgammad(double x) { return ::tgamma(x); }
TBL_HD tbl::i64 llrintd(double x) { return static_cast<tbl::i64>(::llrint(x)); }
TBL_HD bool isfinited(double x) { return (x - x) == 0.0; }
#else
TBL_HD double absd(double x) { return std::fabs(x); }
TBL_HD double sqrtd(double x) { return std::sqrt(x); }
TBL_HD double logd(double x) { return std::log(x); }
TBL_HD double log1pd(double x) { return std::log1p(x); }
TBL_HD double expd(double x) { return std::exp(x); }
TBL_HD double expm1d(double x) { return std::expm1(x); }
TBL_HD double powd(double x, double y) { return std::pow(x, y); }
TBL_HD double hypotd(double x, double y) { return std::hypot(x, y); }
TBL_HD double erfcd(double x) { return std::erfc(x); }
TBL_HD double lgammad(double x) { return std::lgamma(x); }
TBL_HD double tgammad(double x) { return std::tgamma(x); }
TBL_HD tbl::i64 llrintd(double x) { return static_cast<tbl::i64>(std::llrint(x)); }
TBL_HD bool isfinited(double x) { return std::isfinite(x); }
#endif

TBL_HD double max6(double a, double b, double c_, double d, double e, double f) {
    return dmax(dmax(dmax(a, b), dmax(c_, d)), dmax(e, f));
}
TBL_HD double sq_pos(double v) {
    double p = (v > 0.0) ? v : 0.0;
    return p * p;
}

} // namespace m

// Constant table accessors (safe in both host C++17 and CUDA device code)
TBL_HD double z_pt_linear(tbl::i32 i) {
    constexpr double kZ[kNZLinear] = {
        -0.25, 0.0, 0.06, 0.14, 0.24, 0.36, 0.52, 0.72,
        0.96, 1.25, 1.60, 2.00, 2.50, 3.10, 3.80, 4.50
    };
    return kZ[i];
}

TBL_HD double tn_val(tbl::i32 i) {
    constexpr double kTn[kNTn] = {-2.3, -1.5, -0.85, -0.42, -0.18, 0.0};
    return kTn[i];
}

TBL_HD double tt_val(tbl::i32 i) {
    constexpr double kTt[kNTt] = {0.0, 0.14, 0.28, 0.48, 0.80, 1.30, 2.00};
    return kTt[i];
}

struct DoublePair {
    double first;
    double second;
};

TBL_HD double cl_eval_val(tbl::i32 idx) {
    return (idx == 0) ? kCl90 : ((idx == 1) ? kCl95 : kCl68);
}

// ----------------------------------------------------------------------------
// 1. Flat POD Input & Output Structs (Zero Implicit Padding, 8-Byte Aligned)
// ----------------------------------------------------------------------------

struct B1StratumPod {
    double n_sr_prompt;
    double n_cr_prompt;
    double n_cr_tail0;
    double n_cr_tail1;
    double genie_cr_tail0;
    double genie_cr_tail0_sumw2;
    double genie_cr_tail1;
    double genie_cr_tail1_sumw2;
};

struct JointBkgCasePod {
    // B1 scalar parameters (strata stored in flat CSR array via offset/count below)
    double b1_kappa;
    double b1_sigma_ln_kappa;
    double b1_c_t0;
    double b1_sigma_ln_c_t0;
    double b1_genie_rel_syst;

    // B2 parameters
    double b2_n_sr_1hit_prompt_0;
    double b2_n_sr_1hit_prompt_1;
    double b2_n_cr_1hit_prompt_0;
    double b2_n_cr_1hit_prompt_1;
    double b2_n_tail0_single;
    double b2_n_tail1_single;
    double b2_n_tail_denom;
    double b2_kappa_1hit;
    double b2_sigma_ln_kappa_1hit;

    // B3_2hit parameters
    double b3_2h_n_cr_obs;
    double b3_2h_mu_cr_genie;
    double b3_2h_mu_cr_genie_sumw2;
    double b3_2h_genie_rel_syst;
    double b3_2h_transfer;
    double b3_2h_sigma_ln_transfer;

    // B3_1hit parameters
    double b3_1h_n_cr_obs;
    double b3_1h_mu_cr_genie;
    double b3_1h_mu_cr_genie_sumw2;
    double b3_1h_genie_rel_syst;
    double b3_1h_transfer;
    double b3_1h_sigma_ln_transfer;

    // B4 parameters
    double b4_n_edge_obs;
    double b4_mu_edge_genie;
    double b4_mu_edge_genie_sumw2;
    double b4_genie_rel_syst;
    double b4_grazing_sr_za_bound;
    double b4_n_edge_denom;
    double b4_sigma_ln_transfer;

    // B5 parameters
    double b5_n_sr_za_obs;
    double b5_mu_sr_za_genie;
    double b5_mu_sr_za_genie_sumw2;
    double b5_mu_sr_za_genie_rel_syst;
    double b5_n_acc_hits_beam1;
    double b5_n_acc_denom_beam1;
    double b5_n_acc_hits_emp_unp;
    double b5_n_acc_denom_emp_unp;
    double b5_n_nc_direct_sr_zb;
    double b5_nc_direct_transfer;
    double b5_kappa_acc;
    double b5_sigma_ln_kappa_acc;

    // Shared correlation fractions
    double genie_corr_frac;
    double transfer_corr_frac;

    // Integer flags & CSR slice (10 x tbl::i32 = 40 bytes, 8-byte aligned)
    tbl::i32 b1_strata_offset;
    tbl::i32 b1_strata_count;
    tbl::i32 b1_enabled;
    tbl::i32 b2_enabled;
    tbl::i32 b3_2h_enabled;
    tbl::i32 b3_1h_enabled;
    tbl::i32 b4_enabled;
    tbl::i32 b5_enabled;
    tbl::i32 b5_rate_mode; // 0 = beam1_conservative, 1 = emp_unp
    tbl::i32 _pad0;
};

struct CompResultPod {
    double central_unclipped;
    double central_mle;
    double err;
    double UL90;
    double UL95;
    double garwood_UL90;
    double garwood_UL95;
    double CLs_UL90;
    double CLs_UL95;
    double extra0; // B1/B2: n_eff; B3_*: p_value_bg_only; B5: N_S0_mu_central
    double extra1; // B5: N_S0_mu_UL90
    double extra2; // B5: p_acc
};

struct JointBkgSingleModeResultPod {
    double B_tot_central;
    double B_tot_err_sym;
    double B_tot_UL90;
    double B_tot_UL95;
    double B_tot_garwood_UL90;
    double B_tot_garwood_UL95;
    double B_tot_CLs_UL90;
    double B_tot_CLs_UL95;
    double q0_zero_muon;
    double p0_zero_muon;

    double B_2hit_central;
    double B_2hit_UL90;
    double B_2hit_UL95;
    double B_1hit_central;
    double B_1hit_UL90;
    double B_1hit_UL95;

    double B1_CR;
    double B2_CR;
    double B1_CR_err;
    double B2_CR_err;

    CompResultPod B1;
    CompResultPod B2;
    CompResultPod B3_1hit;
    CompResultPod B3_2hit;
    CompResultPod B4;
    CompResultPod B5;
};

static_assert(sizeof(B1StratumPod) == 64, "B1StratumPod size mismatch");
static_assert(sizeof(JointBkgCasePod) % 8 == 0, "JointBkgCasePod alignment");
static_assert(sizeof(CompResultPod) == 96, "CompResultPod size mismatch");
static_assert(sizeof(JointBkgSingleModeResultPod) % 8 == 0, "JointBkgSingleModeResultPod alignment");

// ----------------------------------------------------------------------------
// 2. Exact IEEE-754 FP64 Special Functions (Host + CUDA Device)
// ----------------------------------------------------------------------------

// Cancellation-free evaluation of (d - ln(1 + d)) >= 0 for d > -1 (Sterbenz-exact d = (x - a) / a)
TBL_HD double unit_pois_dev_d(double d) {
    if (m::absd(d) < 1e-3) {
        // d - ln(1 + d) = d^2 * (1/2 - d/3 + d^2/4 - d^3/5 + d^4/6 - d^5/7 + d^6/8 - d^7/9)
        double p = (((((((-1.0 / 9.0) * d + 1.0 / 8.0) * d - 1.0 / 7.0) * d + 1.0 / 6.0) * d
                      - 1.0 / 5.0) * d + 1.0 / 4.0) * d - 1.0 / 3.0) * d + 0.5;
        double v = d * d * p;
        return (v > 0.0) ? v : 0.0;
    }
    double v = d - m::log1pd(d);
    return (v > 0.0) ? v : 0.0;
}

// Cancellation-free evaluation of (r - 1 - ln(r)) >= 0 for r > 0
TBL_HD double unit_pois_dev(double r) {
    if (r > 0.5 && r < 2.0) {
        return unit_pois_dev_d(r - 1.0);
    }
    double v = (r - 1.0) - m::logd(r);
    return (v > 0.0) ? v : 0.0;
}

// Exact Poisson deviance D(n, lam) = 2 * [lam - n - n * ln(lam / n)] >= 0
TBL_HD double poisson_deviance(double n, double lam) {
    double n_f = (n > 0.0) ? n : 0.0;
    if (lam < 0.0) return 1e30;
    if (lam == 0.0) return (n_f == 0.0) ? 0.0 : 1e30;
    if (n_f == 0.0) return 2.0 * lam;
    if (lam > 0.5 * n_f && lam < 2.0 * n_f) {
        double d = (lam - n_f) / n_f;
        return 2.0 * n_f * unit_pois_dev_d(d);
    }
    double val = 2.0 * (lam - n_f - n_f * m::logd(lam / n_f));
    return (val > 0.0) ? val : 0.0;
}

// Stirling remainder ln(Gamma(a)) - ((a - 0.5)*ln(a) - a + 0.5*ln(2*pi)) for a >= 20
TBL_HD double stirling_rem(double a) {
    double inv = 1.0 / a;
    double inv2 = inv * inv;
    return inv * (1.0 / 12.0 + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0
                  + inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0)))));
}

// Cancellation-free ln(x^(a-1) * exp(-x) / Gamma(a)) for a > 0, x > 0
TBL_HD double log_gamma_pdf(double a, double x) {
    if (a >= 20.0) {
        if (x > 0.5 * a && x < 2.0 * a) {
            double d = (x - a) / a;
            return -0.5 * (kLog2Pi + m::logd(a)) - stirling_rem(a) - a * unit_pois_dev_d(d) - m::log1pd(d);
        }
        double r = x / a;
        return -0.5 * (kLog2Pi + m::logd(a)) - stirling_rem(a) - a * unit_pois_dev(r) - m::logd(r);
    }
    return (a - 1.0) * m::logd(x) - x - m::lgammad(a);
}

// Double-exponential quadrature for large a >= 500, x in [0.2*a, 2.5*a].
// Computes Q(a, x) if x >= a, else P(a, x), with full IEEE-754 FP64 accuracy (< 2e-15).
TBL_NOINLINE double gammainc_large_a_de(double a, double x, bool want_upper) {
    double sqrt_a = m::sqrtd(a);
    double sig_eff = 1.0 / (1.0 / sqrt_a + m::absd(x - a) / x);
    double lp0 = log_gamma_pdf(a, x);
    constexpr double kH = 0.05;
    double sum = 0.0;

    if (x >= a) {
        // Compute Q(a, x) = int_0^inf phi(x + s) ds
        for (tbl::i32 k = -80; k <= 80; ++k) {
            double u = static_cast<double>(k) * kH;
            double emu = m::expd(-u);
            double w = m::expd(u - emu);
            double s = sig_eff * w;
            double t = x + s;
            double dlog = log_gamma_pdf(a, t) - lp0;
            if (dlog < -745.0) {
                if (k > 10) break;
                continue;
            }
            double term = m::expd(dlog) * s * (1.0 + emu);
            sum += term;
            if (k > 10 && term < 1e-18 * sum) break;
        }
        double q_val = (sum > 0.0) ? m::expd(lp0 + m::logd(sum * kH)) : 0.0;
        q_val = m::clamp(q_val, 0.0, 1.0);
        return want_upper ? q_val : (1.0 - q_val);
    } else {
        // Compute P(a, x) = int_0^x phi(x - s) ds
        for (tbl::i32 k = -80; k <= 80; ++k) {
            double u = static_cast<double>(k) * kH;
            double emu = m::expd(-u);
            double w = m::expd(u - emu);
            double s = sig_eff * w;
            if (s >= x) break;
            double t = x - s;
            double dlog = log_gamma_pdf(a, t) - lp0;
            if (dlog < -745.0) {
                if (k > 10) break;
                continue;
            }
            double term = m::expd(dlog) * s * (1.0 + emu);
            sum += term;
            if (k > 10 && term < 1e-18 * sum) break;
        }
        double p_val = (sum > 0.0) ? m::expd(lp0 + m::logd(sum * kH)) : 0.0;
        p_val = m::clamp(p_val, 0.0, 1.0);
        return want_upper ? (1.0 - p_val) : p_val;
    }
}

// Series expansion for regularized lower incomplete gamma P(a, x) (x < a + 1)
TBL_NOINLINE double gammainc_series_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (tbl::i32 n = 1; n <= 4000; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (m::absd(del) < m::absd(sum) * 1e-16) break;
    }
    double lpref = log_gamma_pdf(a, x) + m::logd(x);
    if (lpref < -745.0) return 0.0;
    double p_val = sum * m::expd(lpref);
    return m::clamp(p_val, 0.0, 1.0);
}

// Modified Lentz continued fraction for regularized upper incomplete gamma Q(a, x) (x >= a + 1)
TBL_NOINLINE double gammainc_cf_q(double a, double x) {
    constexpr double kTiny = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (tbl::i32 i = 1; i <= 4000; ++i) {
        double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (m::absd(d) < kTiny) d = kTiny;
        c = b + an / c;
        if (m::absd(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (m::absd(del - 1.0) < 1e-16) break;
    }
    double lpref = log_gamma_pdf(a, x) + m::logd(x);
    if (lpref < -745.0) return 0.0;
    double q_val = h * m::expd(lpref);
    return m::clamp(q_val, 0.0, 1.0);
}

// Regularized lower incomplete gamma P(a, x) for a > 0, x >= 0
TBL_NOINLINE double gammainc_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (a == 1.0) return -m::expm1d(-x);
    if (a >= 500.0 && x >= 0.2 * a && x <= 2.5 * a) {
        return gammainc_large_a_de(a, x, false);
    }
    if (x < a + 1.0) {
        return gammainc_series_p(a, x);
    }
    return 1.0 - gammainc_cf_q(a, x);
}

// Regularized upper incomplete gamma Q(a, x) for a > 0, x >= 0
TBL_NOINLINE double gammaincc_q(double a, double x) {
    if (x <= 0.0) return 1.0;
    if (a == 1.0) return m::expd(-x);
    if (a >= 500.0 && x >= 0.2 * a && x <= 2.5 * a) {
        return gammainc_large_a_de(a, x, true);
    }
    if (x < a + 1.0) {
        return 1.0 - gammainc_series_p(a, x);
    }
    return gammainc_cf_q(a, x);
}

// Exact inverse standard normal CDF (Acklam rational seed + 2 Halley steps -> < 5e-16)
TBL_NOINLINE double ndtri(double p) {
    if (p <= 0.0) return -1e30;
    if (p >= 1.0) return 1e30;
    if (p == 0.5) return 0.0;

    bool flip = (p < 0.5);
    double p_hi = flip ? (1.0 - p) : p;
    double q = flip ? p : (1.0 - p);

    double z = 0.0;
    if (p_hi <= 0.97575) {
        constexpr double a0 = -3.969683028665376e+01;
        constexpr double a1 =  2.209460984245205e+02;
        constexpr double a2 = -2.759285104469687e+02;
        constexpr double a3 =  1.383577518672690e+02;
        constexpr double a4 = -3.066479806614716e+01;
        constexpr double a5 =  2.506628277459239e+00;
        constexpr double b0 = -5.447609879822406e+01;
        constexpr double b1 =  1.615858368580409e+02;
        constexpr double b2 = -1.556989798598866e+02;
        constexpr double b3 =  6.680131188771972e+01;
        constexpr double b4 = -1.328068155288572e+01;
        double d = p_hi - 0.5;
        double r = d * d;
        z = (((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5) * d /
            (((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + 1.0);
    } else {
        constexpr double c0 = -7.784894002430293e-03;
        constexpr double c1 = -3.223964580411365e-01;
        constexpr double c2 = -2.400758277161838e+00;
        constexpr double c3 = -2.549732539343734e+00;
        constexpr double c4 =  4.374664141464968e+00;
        constexpr double c5 =  2.938163982698783e+00;
        constexpr double d0 =  7.784695709041462e-03;
        constexpr double d1 =  3.224671290700398e-01;
        constexpr double d2 =  2.445134137142996e+00;
        constexpr double d3 =  3.754408661907416e+00;
        double r = m::sqrtd(-2.0 * m::logd(q));
        z = -(((((c0 * r + c1) * r + c2) * r + c3) * r + c4) * r + c5) /
             ((((d0 * r + d1) * r + d2) * r + d3) * r + 1.0);
    }

    // 2 Halley steps on f(z) = 0.5 * erfc(z / sqrt(2)) - q = 0
    for (tbl::i32 it = 0; it < 2; ++it) {
        double err = 0.5 * m::erfcd(z * kSqrt1_2) - q;
        double pdf = kInvSqrt2Pi * m::expd(-0.5 * z * z);
        if (pdf <= 1e-300) break;
        double u = -err / pdf; // f / f' since f' = -pdf
        z -= u / (1.0 + 0.5 * u * z);
    }
    return flip ? -z : z;
}

// Inverse regularized lower incomplete gamma: solve P(a, x) = p for a >= 1, p in (0, 1)
TBL_NOINLINE double gammaincinv(double a, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1e300;
    if (a == 1.0) return -m::log1pd(-p);

    // Initial seed via Wilson-Hilferty (+ small-p fallback)
    double z = ndtri(p);
    double sqrt_a = m::sqrtd(a);
    double wh = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * sqrt_a);
    double x = 0.0;
    if (wh > 0.25) {
        x = a * wh * wh * wh;
    } else if (a < 20.0) {
        x = m::powd(p * m::tgammad(a + 1.0), 1.0 / a);
    } else {
        x = m::dmax(1e-12, a * 0.01);
    }
    if (!(x > 0.0) || !m::isfinited(x)) x = a;

    double lo = 0.0;
    double hi = 1e300;
    bool has_hi = false;
    bool use_upper = (p > 0.5);
    double q_target = 1.0 - p;
    double ref_scale = m::dmax(use_upper ? q_target : p, 1e-300);

    for (tbl::i32 it = 0; it < 48; ++it) {
        double r = use_upper ? (q_target - gammaincc_q(a, x)) : (gammainc_p(a, x) - p);
        if (r == 0.0 || m::absd(r) <= 2.0 * kDblEps * ref_scale) break;
        if (r < 0.0) {
            if (x > lo) lo = x;
        } else {
            if (!has_hi || x < hi) {
                hi = x;
                has_hi = true;
            }
        }
        if (has_hi && (hi - lo) <= 2.0 * kDblEps * m::dmax(1.0, x)) {
            x = 0.5 * (lo + hi);
            break;
        }

        double lpdf = log_gamma_pdf(a, x);
        double x_new = x;
        bool used_analytic = false;
        if (lpdf > -690.0) {
            double fp = m::expd(lpdf);
            double w = r / fp;
            double f2_f1 = (a - 1.0) / x - 1.0;
            double t_halley = 0.5 * w * f2_f1;
            // Use Halley only within its local convergence basin |t_halley| < 0.8;
            // far in the tail where |t_halley| >> 1, w/(1-t_halley) -> -2/f2_f1 stalls instead of bisecting.
            double step = (m::absd(t_halley) < 0.8) ? (w / (1.0 - t_halley)) : w;
            if (m::isfinited(step)) {
                // Check convergence BEFORE bracket-rejection so a <2-ULP converged step
                // never triggers an unbracketed doubling jump when has_hi is false!
                if (m::absd(step) <= 2.0 * kDblEps * m::dmax(1.0, x)) {
                    double xc = x - step;
                    if (xc > 0.0 && m::isfinited(xc)) x = xc;
                    break;
                }
                x_new = x - step;
                used_analytic = true;
            }
        }

        bool bad_step = (!used_analytic) || !(x_new > lo) || (has_hi && !(x_new < hi)) || !m::isfinited(x_new);
        if (!bad_step && has_hi && it >= 10 && m::absd(x_new - x) < 0.05 * (hi - lo) && m::absd(r) > 1e-8 * ref_scale) {
            bad_step = true;
        }
        if (bad_step) {
            if (has_hi) {
                x_new = 0.5 * (lo + hi);
            } else {
                x_new = (r < 0.0) ? m::dmax(x * 1.5, x + 1.0) : (0.5 * x);
            }
        }

        double dx = m::absd(x_new - x);
        x = x_new;
        if (dx <= 2.0 * kDblEps * m::dmax(1.0, x)) break;
        if (has_hi && (hi - lo) <= 2.0 * kDblEps * m::dmax(1.0, x)) {
            x = 0.5 * (lo + hi);
            break;
        }
    }
    return x;
}

// Finite-sample Garwood-matched critical deviance value
TBL_NOINLINE double q_garwood_critical(double n_eff, double cl) {
    double n_f = (n_eff > 0.0) ? n_eff : 0.0;
    double lam_u = gammaincinv(n_f + 1.0, cl);
    double q_val = poisson_deviance(n_f, lam_u);
    double z = ndtri(cl);
    double z_sq = z * z;
    return (q_val > z_sq) ? q_val : z_sq;
}

// Exact Poisson CDF at rounded integer count (matching scipy.stats.poisson.cdf(int(round(n)), mu))
TBL_HD double poisson_cdf_rounded(double n_f, double mu_f) {
    if (mu_f <= 0.0) return 1.0;
    tbl::i64 k = m::llrintd(n_f);
    if (k < 0) k = 0;
    return gammaincc_q(static_cast<double>(k + 1), mu_f);
}

// ----------------------------------------------------------------------------
// 3. Exact _min_pois_gauss_bg + Envelope-Theorem Analytic Derivatives
// ----------------------------------------------------------------------------

TBL_HD double min_pois_gauss_bg_with_b(
    double n, double s, double mu_b, double sig_b, double& b_opt_out
) {
    double s_f = (s > 0.0) ? s : 0.0;
    double mu_f = (mu_b > 0.0) ? mu_b : 0.0;
    if (sig_b <= 0.0) {
        b_opt_out = mu_f;
        return poisson_deviance(n, mu_f + s_f);
    }
    double s2 = sig_b * sig_b;
    double lin = s_f - mu_f + s2;
    double cnst = s2 * (s_f - n) - mu_f * s_f;
    double disc = lin * lin - 4.0 * cnst;
    if (disc < 0.0) disc = 0.0;
    double sq = m::sqrtd(disc);
    double b_opt = 0.0;
    if (cnst < 0.0 && lin > 0.0) {
        b_opt = (-2.0 * cnst) / (lin + sq);
    } else {
        b_opt = 0.5 * (-lin + sq);
    }
    if (b_opt < 0.0) b_opt = 0.0;
    b_opt_out = b_opt;
    double d_p = poisson_deviance(n, b_opt + s_f);
    double r = (b_opt - mu_f) / sig_b;
    return d_p + r * r;
}

TBL_HD double min_pois_gauss_bg(double n, double s, double mu_b, double sig_b) {
    double b_opt = 0.0;
    return min_pois_gauss_bg_with_b(n, s, mu_b, sig_b, b_opt);
}

// Envelope-theorem value + exact d/ds and d^2/ds^2 of min_pois_gauss_bg(n, s, mu_b, sig_b)
TBL_HD void min_pois_gauss_bg_derivs(
    double n, double s, double mu_b, double sig_b,
    double& val_out, double& d1_out, double& d2_out
) {
    double b_opt = 0.0;
    val_out = min_pois_gauss_bg_with_b(n, s, mu_b, sig_b, b_opt);
    double s_f = (s > 0.0) ? s : 0.0;
    double lam = b_opt + s_f;
    double n_f = (n > 0.0) ? n : 0.0;
    if (lam <= 1e-300) {
        d1_out = (n_f > 0.0) ? -1e30 : 2.0;
        d2_out = (n_f > 0.0) ? 1e30 : 0.0;
        return;
    }
    d1_out = 2.0 * (1.0 - n_f / lam);
    if (b_opt > 0.0 && sig_b > 0.0) {
        d2_out = (2.0 * n_f) / (lam * lam + n_f * sig_b * sig_b);
    } else {
        d2_out = (2.0 * n_f) / (lam * lam);
    }
}

// ----------------------------------------------------------------------------
// 4. Generic Bounded 1D Brent Minimization & Safeguarded Root Solvers
// ----------------------------------------------------------------------------

template <typename Fn>
TBL_HD void brent_minimize_1d(
    const Fn& fn, double ax, double bx, double tol, tbl::i32 max_iter,
    double& x_best_out, double& f_best_out
) {
    double a = ax;
    double b = bx;
    if (b < a) {
        double t = a; a = b; b = t;
    }
    double x = a + kGoldenInvPhi2 * (b - a);
    double w = x;
    double v = x;
    double fx = fn(x);
    double fw = fx;
    double fv = fx;
    double d = 0.0;
    double e = 0.0;

    for (tbl::i32 it = 0; it < max_iter; ++it) {
        double xm = 0.5 * (a + b);
        double tol1 = tol * m::absd(x) + 1e-14;
        double tol2 = 2.0 * tol1;
        if (m::absd(x - xm) <= (tol2 - 0.5 * (b - a))) break;

        bool use_golden = true;
        if (m::absd(e) > tol1) {
            double r = (x - w) * (fx - fv);
            double q = (x - v) * (fx - fw);
            double p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) p = -p;
            q = m::absd(q);
            double etemp = e;
            e = d;
            if (m::absd(p) < m::absd(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x)) {
                d = p / q;
                double u = x + d;
                if ((u - a) < tol2 || (b - u) < tol2) {
                    d = (xm - x >= 0.0) ? tol1 : -tol1;
                }
                use_golden = false;
            }
        }
        if (use_golden) {
            e = (x >= xm) ? (a - x) : (b - x);
            d = kGoldenInvPhi2 * e;
        }
        double u = (m::absd(d) >= tol1) ? (x + d) : (x + ((d > 0.0) ? tol1 : -tol1));
        double fu = fn(u);
        if (fu <= fx) {
            if (u >= x) a = x; else b = x;
            v = w; fv = fw;
            w = x; fw = fx;
            x = u; fx = fu;
        } else {
            if (u < x) a = u; else b = u;
            if (fu <= fw || w == x) {
                v = w; fv = fw;
                w = u; fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u; fv = fu;
            }
        }
    }
    x_best_out = x;
    f_best_out = fx;
}

// General safeguarded Brent / Dekker-Bisection root solver on [a, b] where (fn(a)-target) < 0 <= (fn(b)-target)
template <typename Fn>
TBL_HD double brent_root_1d(
    const Fn& fn, double target, double a, double b, double fa, double fb, double rtol, double atol
) {
    double c = a;
    double fc = fa;
    double d = b - a;
    double e = d;
    constexpr double kUlpFloor = 32.0 * kDblEps;

    for (tbl::i32 it = 0; it < 100; ++it) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a; fc = fa;
            d = b - a; e = d;
        }
        if (m::absd(fc) < m::absd(fb)) {
            a = b; b = c; c = a;
            fa = fb; fb = fc; fc = fa;
        }
        double scale = m::dmax(m::absd(b), m::absd(c));
        double tol = 0.5 * m::dmax(atol + rtol * scale, kUlpFloor * scale);
        double xm = 0.5 * (c - b);
        if (m::absd(xm) <= tol || fb == 0.0) {
            return b;
        }
        if (m::absd(e) >= tol && m::absd(fa) > m::absd(fb)) {
            double s = fb / fa;
            double p = 0.0, q = 0.0;
            if (a == c) {
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                q = fa / fc;
                double r = fb / fc;
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) q = -q;
            p = m::absd(p);
            double min1 = 3.0 * xm * q - m::absd(tol * q);
            double min2 = m::absd(e * q);
            if (2.0 * p < m::dmin(min1, min2)) {
                e = d;
                d = p / q;
            } else {
                d = xm; e = d;
            }
        } else {
            d = xm; e = d;
        }
        a = b; fa = fb;
        if (m::absd(d) > tol) {
            b += d;
        } else {
            b += (xm >= 0.0) ? tol : -tol;
        }
        fb = fn(b) - target;
    }
    return 0.5 * (b + c);
}

// Scale-aware bracketing + safeguarded Brent/bisection for non-decreasing fn(B) = target (B >= b_start).
// If `rightmost_guard` is true (used for discrete-u B5), uses a 15-point rightmost-crossing
// bracket refinement pass so it NEVER traps on an intermediate scallop peak.
template <typename Fn>
TBL_HD double solve_monotone_upper_general(
    const Fn& fn, double b_start, double target, double step_scale, bool rightmost_guard
) {
    double f_start = fn(b_start);
    if (f_start >= target - 1e-12) return b_start;

    double min_step = m::dmax(m::absd(b_start) * 1e-6, 1e-12);
    double step = m::dmax(step_scale, min_step);
    double lo = b_start;
    double f_lo = f_start;
    double hi = b_start + step;
    double f_hi = fn(hi);

    if (f_hi < target) {
        // Geometric expansion (exact match to scale-aware bracketing, up to 64 doublings)
        for (tbl::i32 k = 0; k < 64; ++k) {
            lo = hi;
            f_lo = f_hi;
            double span = m::dmax(hi - b_start, min_step);
            hi = b_start + span * 2.0;
            f_hi = fn(hi);
            if (f_hi >= target) break;
        }
    }
    if (f_hi < target) return hi;

    if (rightmost_guard) {
        // 2 rounds of 15-interior-point rightmost-crossing narrowing (matches GPU multi-section)
        for (tbl::i32 rnd = 0; rnd < 2; ++rnd) {
            double w = hi - lo;
            if (w <= 1e-13 * m::dmax(1.0, m::absd(hi))) break;
            double last_lo = lo;
            double f_last_lo = f_lo;
            double next_hi = hi;
            double f_next_hi = f_hi;
            for (tbl::i32 m_i = 1; m_i <= 15; ++m_i) {
                double xm = lo + w * (static_cast<double>(m_i) / 16.0);
                double fm = fn(xm);
                if (fm < target) {
                    last_lo = xm;
                    f_last_lo = fm;
                    next_hi = hi;
                    f_next_hi = f_hi;
                } else if (xm < next_hi && last_lo < xm) {
                    next_hi = xm;
                    f_next_hi = fm;
                }
            }
            lo = last_lo; f_lo = f_last_lo;
            hi = next_hi; f_hi = f_next_hi;
        }
    }

    return brent_root_1d(fn, target, lo, hi, f_lo - target, f_hi - target, 1e-13, 1e-30);
}

// ----------------------------------------------------------------------------
// 5. Linear-Channel Exact Profile Deviance & Envelope-Newton Solver
// ----------------------------------------------------------------------------

struct LinearChannelUObj {
    double n_obs;
    double mu_bg;
    double sig_bg;
    double transfer;
    double s0;
    double inv_s2;

    TBL_HD double operator()(double u) const {
        return min_pois_gauss_bg(n_obs, s0 * m::expd(-u), mu_bg, sig_bg) + u * u * inv_s2;
    }

    TBL_HD void eval(double u, double& f_out, double& fp_out, double& fpp_out, double& d1_s_out) const {
        double exp_mu = m::expd(-u);
        double s = s0 * exp_mu;
        double g = 0.0, g1 = 0.0, g2 = 0.0;
        min_pois_gauss_bg_derivs(n_obs, s, mu_bg, sig_bg, g, g1, g2);
        f_out = g + u * u * inv_s2;
        fp_out = -s * g1 + 2.0 * u * inv_s2;
        fpp_out = s * s * g2 + s * g1 + 2.0 * inv_s2;
        d1_s_out = g1 * exp_mu / transfer;
    }
};

// Exact profile deviance + exact Envelope-Theorem derivative dD/dB for linear channel
TBL_NOINLINE double profile_deviance_linear_channel_with_deriv(
    double B, double n_obs, double mu_bg, double sig_bg, double transfer, double sig_ln_T,
    double& dD_dB_out
) {
    if (transfer <= 0.0) {
        dD_dB_out = 0.0;
        return (B <= 0.0) ? 0.0 : 1e30;
    }
    double B_f = (B > 0.0) ? B : 0.0;
    if (sig_ln_T <= 0.0 || B_f <= 0.0) {
        double val = 0.0, d1 = 0.0, d2 = 0.0;
        min_pois_gauss_bg_derivs(n_obs, B_f / transfer, mu_bg, sig_bg, val, d1, d2);
        dD_dB_out = d1 / transfer;
        return val;
    }

    double u_bound = m::dmin(5.0, 6.0 * sig_ln_T);
    double inv_s2 = 1.0 / (sig_ln_T * sig_ln_T);
    double s0 = B_f / transfer;
    LinearChannelUObj u_obj{n_obs, mu_bg, sig_bg, transfer, s0, inv_s2};

    double mu_f = (mu_bg > 0.0) ? mu_bg : 0.0;
    double n_f = (n_obs > 0.0) ? n_obs : 0.0;
    double b_mle = m::dmax(0.0, (n_f - mu_f) * transfer);

    double u_opt = 0.0;
    double f_opt = 0.0;
    double dD_dB = 0.0;

    if (B_f >= b_mle) {
        // Strictly convex on [0, u_opt]; unique root of f'(u) = 0 in [0, u_bound]
        double f_lo, fp_lo, fpp_lo, dB_lo;
        u_obj.eval(0.0, f_lo, fp_lo, fpp_lo, dB_lo);
        if (fp_lo >= 0.0) {
            dD_dB_out = dB_lo;
            return f_lo;
        }
        double f_hi, fp_hi, fpp_hi, dB_hi;
        u_obj.eval(u_bound, f_hi, fp_hi, fpp_hi, dB_hi);
        if (fp_hi <= 0.0) {
            dD_dB_out = dB_hi;
            return f_hi;
        }

        double lo = 0.0, hi = u_bound;
        double u = m::dmin(0.5 * u_bound, 0.5 * sig_ln_T);
        for (tbl::i32 it = 0; it < 40; ++it) {
            double fu, fpu, fppu, dBu;
            u_obj.eval(u, fu, fpu, fppu, dBu);
            f_opt = fu;
            dD_dB = dBu;
            u_opt = u;
            if (m::absd(fpu) < 1e-13 * (1.0 + inv_s2)) break;
            if (fpu < 0.0) lo = u; else hi = u;
            if ((hi - lo) <= 1e-14 * m::dmax(1.0, u)) break;
            double u_new = (fppu > 1e-15) ? (u - fpu / fppu) : (0.5 * (lo + hi));
            if (!(u_new > lo && u_new < hi)) u_new = 0.5 * (lo + hi);
            u = u_new;
        }
        dD_dB_out = dD_dB;
        return f_opt;
    }

    // General fallback for B_f < b_mle: 17-pt coarse scan + Brent on best bracket
    double best_f = 1e30;
    tbl::i32 best_k = 0;
    double step_u = (2.0 * u_bound) / 16.0;
    for (tbl::i32 k = 0; k <= 16; ++k) {
        double uk = -u_bound + step_u * static_cast<double>(k);
        double fu, fpu, fppu, dBu;
        u_obj.eval(uk, fu, fpu, fppu, dBu);
        if (fu < best_f) {
            best_f = fu;
            best_k = k;
        }
    }
    double a_loc = -u_bound + step_u * static_cast<double>(m::imax(0, best_k - 1));
    double b_loc = -u_bound + step_u * static_cast<double>(m::imin(16, best_k + 1));
    brent_minimize_1d(u_obj, a_loc, b_loc, 1e-12, 60, u_opt, f_opt);
    double fpu_tmp, fppu_tmp;
    u_obj.eval(u_opt, f_opt, fpu_tmp, fppu_tmp, dD_dB_out);
    return f_opt;
}

TBL_HD double profile_deviance_linear_channel(
    double B, double n_obs, double mu_bg, double sig_bg, double transfer, double sig_ln_T
) {
    double dD = 0.0;
    return profile_deviance_linear_channel_with_deriv(B, n_obs, mu_bg, sig_bg, transfer, sig_ln_T, dD);
}

// Exact 16-pt Z_PTS_LINEAR point evaluator matching timing_bkg_likelihood._profile_deviance_linear_vec
TBL_HD double profile_deviance_linear_vec_point(
    double B_val, double n_obs, double mu_bg, double sig_bg, double transfer, double sig_ln_T
) {
    double B_a = (B_val > 0.0) ? B_val : 0.0;
    if (transfer <= 0.0) {
        return (B_a <= 0.0) ? 0.0 : 1e30;
    }
    if (sig_ln_T <= 0.0) {
        return min_pois_gauss_bg(n_obs, B_a / transfer, mu_bg, sig_bg);
    }
    double best = 1e30;
    for (tbl::i32 iu = 0; iu < kNZLinear; ++iu) {
        double z = z_pt_linear(iu);
        double t_val = transfer * m::expd(z * sig_ln_T);
        double d = min_pois_gauss_bg(n_obs, B_a / t_val, mu_bg, sig_bg) + z * z;
        if (d < best) best = d;
    }
    return best;
}

// Fast safeguarded Envelope-Newton solver for linear channel D(B) - offset = target (B >= b_start)
TBL_NOINLINE double solve_linear_channel_upper(
    double b_start, double target, double offset, double step_scale,
    double n_obs, double mu_bg, double sig_bg, double transfer, double sig_ln_T
) {
    if (transfer <= 0.0) return 0.0;
    double d_tmp = 0.0;
    double f_start = profile_deviance_linear_channel_with_deriv(
        b_start, n_obs, mu_bg, sig_bg, transfer, sig_ln_T, d_tmp
    ) - offset;
    if (f_start >= target - 1e-12) return b_start;

    double min_step = m::dmax(m::absd(b_start) * 1e-6, 1e-12);
    double step = m::dmax(step_scale, min_step);
    double lo = b_start;
    double hi = b_start + step;
    double d_hi = 0.0;
    double f_hi = profile_deviance_linear_channel_with_deriv(
        hi, n_obs, mu_bg, sig_bg, transfer, sig_ln_T, d_hi
    ) - offset;

    for (tbl::i32 k = 0; k < 64 && f_hi < target; ++k) {
        lo = hi;
        double span = m::dmax(hi - b_start, min_step);
        hi = b_start + span * 2.0;
        f_hi = profile_deviance_linear_channel_with_deriv(
            hi, n_obs, mu_bg, sig_bg, transfer, sig_ln_T, d_hi
        ) - offset;
    }
    if (f_hi < target) return hi;

    // Safeguarded Newton-Bisection using exact Envelope-Theorem dD/dB
    double x = 0.5 * (lo + hi);
    constexpr double kUlpFloor = 8.0 * kDblEps;
    for (tbl::i32 it = 0; it < 60; ++it) {
        double deriv = 0.0;
        double fx = profile_deviance_linear_channel_with_deriv(
            x, n_obs, mu_bg, sig_bg, transfer, sig_ln_T, deriv
        ) - offset - target;
        if (fx == 0.0) return x;
        if (fx < 0.0) {
            lo = x;
        } else {
            hi = x;
        }
        double scale = m::dmax(m::absd(lo), m::absd(hi));
        double tol = m::dmax(1e-30 + 1e-14 * scale, kUlpFloor * scale);
        if ((hi - lo) <= tol) return 0.5 * (lo + hi);

        double x_new = (deriv > 1e-30) ? (x - fx / deriv) : (0.5 * (lo + hi));
        if (!(x_new > lo && x_new < hi) || !m::isfinited(x_new)) {
            x_new = 0.5 * (lo + hi);
        }
        if (m::absd(x_new - x) <= 0.5 * tol && m::absd(fx) <= 1e-11 * m::dmax(1.0, target)) {
            return x_new;
        }
        x = x_new;
    }
    return 0.5 * (lo + hi);
}

struct LinearLimitOut {
    double central_unclipped;
    double central_mle;
    double UL;
    double garwood_UL;
    double CLs_UL;
    double zero_bg_UL;
    double err_sym;
    double p_value_bg_only;
};

TBL_NOINLINE LinearLimitOut profile_poisson_excess_limit(
    double n_obs, double mu_bg, double sigma_bg_stat, double sigma_bg_syst,
    double transfer, double sigma_ln_transfer, double cl, bool compute_err
) {
    LinearLimitOut out{};
    double n_f = (n_obs > 0.0) ? n_obs : 0.0;
    double mu_f = (mu_bg > 0.0) ? mu_bg : 0.0;
    double sig_b = m::hypotd(m::dmax(0.0, sigma_bg_stat), m::dmax(0.0, sigma_bg_syst));
    double T = transfer;
    double sig_T = m::dmax(0.0, sigma_ln_transfer);

    if (T <= 0.0) {
        out.p_value_bg_only = 1.0;
        return out;
    }

    double central_unclipped = (n_f - mu_f) * T;
    double central_mle = m::dmax(0.0, central_unclipped);
    double qcrit = q_garwood_critical(n_f, cl);

    double f0 = (n_f <= mu_f) ? min_pois_gauss_bg(n_f, 0.0, mu_f, sig_b) : 0.0;
    double step = m::dmax(T * m::sqrtd(m::dmax(n_f, 1.0)), m::dmax(T, 1e-12));

    double ul_prof = solve_linear_channel_upper(central_mle, qcrit, f0, step, n_f, mu_f, sig_b, T, sig_T);
    double ul_gar = solve_linear_channel_upper(central_mle, qcrit, 0.0, step, n_f, mu_f, sig_b, T, sig_T);
    double err_sym = 0.0;
    if (compute_err) {
        double q68 = q_garwood_critical(n_f, kCl68);
        double ul_68 = solve_linear_channel_upper(central_mle, q68, f0, step, n_f, mu_f, sig_b, T, sig_T);
        err_sym = m::dmax(0.0, ul_68 - central_mle);
    }

    double ul_zero_bg = solve_linear_channel_upper(n_f * T, qcrit, 0.0, step, n_f, 0.0, 0.0, T, sig_T);

    double alpha = 1.0 - cl;
    double p_b = (mu_f > 0.0) ? poisson_cdf_rounded(n_f, mu_f) : 1.0;
    double p_b_eff = m::dmax(p_b, 1e-12);
    double target_cl_cls = 1.0 - alpha * p_b_eff;
    double lam_cls_fixed = gammaincinv(n_f + 1.0, m::dmin(target_cl_cls, 1.0 - 1e-15));
    double ul_cls_fixed = m::dmax(0.0, lam_cls_fixed - mu_f) * T;
    double qcrit_cls = q_garwood_critical(n_f, m::dmin(0.999999999, target_cl_cls));
    double ul_cls_prof = solve_linear_channel_upper(central_mle, qcrit_cls, 0.0, step, n_f, mu_f, sig_b, T, sig_T);
    double ul_cls = m::dmax(m::dmax(ul_cls_fixed, ul_cls_prof), ul_prof);

    out.central_unclipped = central_unclipped;
    out.central_mle = central_mle;
    out.UL = ul_prof;
    out.garwood_UL = ul_gar;
    out.CLs_UL = ul_cls;
    out.zero_bg_UL = ul_zero_bg;
    out.err_sym = err_sym;
    out.p_value_bg_only = p_b;
    return out;
}

// ----------------------------------------------------------------------------
// 6. Product-Poisson Profile Engine (B1 & B2)
// ----------------------------------------------------------------------------

struct ProductStratumXObj {
    double p_prod;
    double n0, mu0, sig0;
    double n1, mu1, sig1;

    TBL_HD double operator()(double x) const {
        double l0 = m::expd(x);
        double l1 = p_prod / l0;
        return min_pois_gauss_bg(n0, l0, mu0, sig0) + min_pois_gauss_bg(n1, l1, mu1, sig1);
    }

    TBL_HD void eval_derivs(double x, double& f_out, double& g1_out, double& g2_out) const {
        double l0 = m::expd(x);
        double l1 = p_prod / l0;
        double v0 = 0.0, d01 = 0.0, d02 = 0.0;
        double v1 = 0.0, d11 = 0.0, d12 = 0.0;
        min_pois_gauss_bg_derivs(n0, l0, mu0, sig0, v0, d01, d02);
        min_pois_gauss_bg_derivs(n1, l1, mu1, sig1, v1, d11, d12);
        f_out = v0 + v1;
        g1_out = l0 * d01 - l1 * d11;
        g2_out = l0 * l0 * d02 + l0 * d01 + l1 * l1 * d12 + l1 * d11;
    }
};

TBL_NOINLINE double single_product_stratum_deviance(
    double m_target, double a_coeff,
    double n0, double n1, double mu0, double sig0, double mu1, double sig1
) {
    if (a_coeff <= 0.0) return (m_target <= 0.0) ? 0.0 : 1e30;
    if (m_target <= 0.0) {
        double d_zero0 = min_pois_gauss_bg(n0, 0.0, mu0, sig0)
                       + min_pois_gauss_bg(n1, m::dmax(0.0, n1 - mu1), mu1, sig1);
        double d_zero1 = min_pois_gauss_bg(n0, m::dmax(0.0, n0 - mu0), mu0, sig0)
                       + min_pois_gauss_bg(n1, 0.0, mu1, sig1);
        return m::dmin(d_zero0, d_zero1);
    }

    double p_prod = m_target / a_coeff;
    if (mu0 <= 0.0 && mu1 <= 0.0) {
        if (n0 <= 0.0 && n1 <= 0.0) return 4.0 * m::sqrtd(p_prod);
        double diff = n0 - n1;
        double rad = m::sqrtd(diff * diff + 4.0 * p_prod);
        double l0 = 0.0, l1 = 0.0;
        if (diff >= 0.0) {
            l0 = 0.5 * (diff + rad);
            l1 = (l0 > 0.0) ? (p_prod / l0) : (0.5 * (-diff + rad));
        } else {
            l1 = 0.5 * (-diff + rad);
            l0 = (l1 > 0.0) ? (p_prod / l1) : (0.5 * (diff + rad));
        }
        return poisson_deviance(n0, l0) + poisson_deviance(n1, l1);
    }

    // General background-subtracted case: 25-pt coarse bracket + safeguarded Newton-Brent
    double x_center = 0.5 * m::logd(m::dmax(p_prod, 1e-30));
    double x_guess = x_center;
    if (n0 > 0.0 && n1 > 0.0) {
        x_guess = 0.5 * m::logd(m::dmax(p_prod * n0 / n1, 1e-30));
    } else if (n0 > 0.0) {
        x_guess = m::logd(m::dmax(n0, m::sqrtd(p_prod)));
    } else if (n1 > 0.0) {
        x_guess = m::logd(m::dmax(p_prod / m::dmax(n1, 1.0), 1e-15));
    }
    double lo_x = m::dmin(x_center, x_guess) - 10.0;
    double hi_x = m::dmax(x_center, x_guess) + 10.0;

    ProductStratumXObj x_obj{p_prod, n0, mu0, sig0, n1, mu1, sig1};

    constexpr tbl::i32 kNCoarse = 25;
    double step_c = (hi_x - lo_x) / static_cast<double>(kNCoarse - 1);
    double best_f = 1e30;
    tbl::i32 best_k = 0;
    for (tbl::i32 k = 0; k < kNCoarse; ++k) {
        double xk = lo_x + step_c * static_cast<double>(k);
        double fk = x_obj(xk);
        if (fk < best_f) {
            best_f = fk;
            best_k = k;
        }
    }
    double a_loc = lo_x + step_c * static_cast<double>(m::imax(0, best_k - 1));
    double b_loc = lo_x + step_c * static_cast<double>(m::imin(kNCoarse - 1, best_k + 1));

    double fa = 0.0, ga = 0.0, ha = 0.0;
    double fb = 0.0, gb = 0.0, hb = 0.0;
    x_obj.eval_derivs(a_loc, fa, ga, ha);
    x_obj.eval_derivs(b_loc, fb, gb, hb);
    double best_known = m::dmin(best_f, m::dmin(fa, fb));

    if (ga <= 0.0 && gb >= 0.0) {
        double lo = a_loc, hi = b_loc;
        double x = lo_x + step_c * static_cast<double>(best_k);
        if (!(x > lo && x < hi)) x = 0.5 * (lo + hi);
        for (tbl::i32 it = 0; it < 40; ++it) {
            double fx = 0.0, gx = 0.0, hx = 0.0;
            x_obj.eval_derivs(x, fx, gx, hx);
            if (fx < best_known) best_known = fx;
            if (m::absd(gx) < 1e-12) break;
            if (gx < 0.0) lo = x; else hi = x;
            if ((hi - lo) <= 1e-12 * m::dmax(1.0, m::absd(x))) break;
            double x_new = (hx > 1e-15) ? (x - gx / hx) : (0.5 * (lo + hi));
            if (!(x_new > lo && x_new < hi)) x_new = 0.5 * (lo + hi);
            x = x_new;
        }
        return best_known;
    }

    double x_brent = 0.0, f_brent = 1e30;
    brent_minimize_1d(x_obj, a_loc, b_loc, 1e-12, 60, x_brent, f_brent);
    return m::dmin(best_known, f_brent);
}

struct StratumCompact {
    double a;
    double n0;
    double n1;
    double mu0;
    double sig0;
    double mu1;
    double sig1;
    double m_hat;
    double f0;
    double aux; // pop_frac (for pop_inline) or cr_ratio (for best_empty)
};

// Compact product-channel model supporting arbitrary B1 stratum counts via CSR pointer
struct ProductModel {
    StratumCompact cand[kMaxCand];
    StratumCompact pop_inline[kMaxPopInline];
    StratumCompact best_empty;

    const B1StratumPod* raw_strata; // non-null only for B1 overflow (pop_count > kMaxPopInline)
    tbl::i32 n_raw_strata;
    double b1_genie_rel_syst;
    bool b1_zero_genie;

    tbl::i32 n_cand;
    tbl::i32 pop_count;
    bool has_active;
    bool pop_all_zero_mu;
    bool has_pop_ge2;
    bool has_cand3;

    double scale_nom;
    double sigma_ln_scale;
    double M_hat;
    double B_hat;
    double B_cr_hat;
    double f0_tot;
    double cr_over_sr_eff;
    double n_eff_at_mle;
    double pop_v_sum;
    double pop_neff;
    double max_a;

    TBL_HD void reset_empty() {
        raw_strata = nullptr;
        n_raw_strata = 0;
        b1_genie_rel_syst = 0.0;
        b1_zero_genie = false;
        n_cand = 0;
        pop_count = 0;
        has_active = false;
        pop_all_zero_mu = true;
        has_pop_ge2 = false;
        has_cand3 = false;
        scale_nom = 0.0;
        sigma_ln_scale = 0.0;
        M_hat = 0.0;
        B_hat = 0.0;
        B_cr_hat = 0.0;
        f0_tot = 0.0;
        cr_over_sr_eff = 0.0;
        n_eff_at_mle = 0.0;
        pop_v_sum = 0.0;
        pop_neff = 0.0;
        max_a = 0.0;
    }

    TBL_HD static void unpack_b1_stratum(
        const B1StratumPod& s, double genie_rel_syst, bool zero_genie,
        StratumCompact& out, double& cr_ratio_out
    ) {
        double a_s = s.n_sr_prompt / (s.n_cr_prompt * s.n_cr_prompt);
        double n0 = m::dmax(0.0, s.n_cr_tail0);
        double n1 = m::dmax(0.0, s.n_cr_tail1);
        double mu0 = 0.0, sig0 = 0.0, mu1 = 0.0, sig1 = 0.0;
        if (!zero_genie) {
            double r0 = s.genie_cr_tail0;
            double r1 = s.genie_cr_tail1;
            mu0 = m::dmax(0.0, r0);
            sig0 = m::hypotd(m::sqrtd(m::dmax(0.0, s.genie_cr_tail0_sumw2)), genie_rel_syst * r0);
            mu1 = m::dmax(0.0, r1);
            sig1 = m::hypotd(m::sqrtd(m::dmax(0.0, s.genie_cr_tail1_sumw2)), genie_rel_syst * r1);
        }
        double m_h = a_s * m::dmax(0.0, n0 - mu0) * m::dmax(0.0, n1 - mu1);
        double f0_v = single_product_stratum_deviance(m_h, a_s, n0, n1, mu0, sig0, mu1, sig1);
        out.a = a_s;
        out.n0 = n0;
        out.n1 = n1;
        out.mu0 = mu0;
        out.sig0 = sig0;
        out.mu1 = mu1;
        out.sig1 = sig1;
        out.m_hat = m_h;
        out.f0 = f0_v;
        out.aux = 0.0;
        cr_ratio_out = s.n_cr_prompt / s.n_sr_prompt;
    }

    TBL_HD static void add_unique_sorted_int(tbl::i32* arr, tbl::i32& count, tbl::i32 raw_i) {
        for (tbl::i32 j = 0; j < count; ++j) {
            if (arr[j] == raw_i) return;
        }
        tbl::i32 pos = count;
        while (pos > 0 && raw_i < arr[pos - 1]) {
            arr[pos] = arr[pos - 1];
            --pos;
        }
        arr[pos] = raw_i;
        ++count;
    }

    struct Cand3MixObj {
        const ProductModel* model;
        double delta;
        TBL_HD double operator()(double rho) const {
            const StratumCompact& be = model->best_empty;
            double d_emp = single_product_stratum_deviance(
                be.m_hat + delta * rho, be.a, be.n0, be.n1, be.mu0, be.sig0, be.mu1, be.sig1
            );
            return model->pop_smooth_total_deviance(delta * (1.0 - rho)) - be.f0 + d_emp;
        }
    };

    struct ProductResidObj {
        const ProductModel* model;
        double cl;
        double fixed_qcrit; // >= 0 when n_eff is guaranteed constant across B
        TBL_HD double operator()(double B_v) const {
            DoublePair qn = model->profile_deviance(B_v);
            double qc = (fixed_qcrit >= 0.0) ? fixed_qcrit : q_garwood_critical(qn.second, cl);
            return qn.first - qc;
        }
    };

    TBL_NOINLINE void init_b1(
        const JointBkgCasePod& c, const B1StratumPod* all_strata, bool zero_genie
    ) {
        reset_empty();
        if (!c.b1_enabled || c.b1_strata_count <= 0 || all_strata == nullptr) return;

        raw_strata = all_strata + c.b1_strata_offset;
        n_raw_strata = c.b1_strata_count;
        b1_genie_rel_syst = c.b1_genie_rel_syst;
        b1_zero_genie = zero_genie;
        scale_nom = m::dmax(0.0, c.b1_kappa * c.b1_c_t0);
        sigma_ln_scale = m::dmax(0.0, m::hypotd(c.b1_sigma_ln_kappa, c.b1_sigma_ln_c_t0));

        // Track exact top-6 by a and top-6 by a*(n0+n1+1) with Python-stable tie-breaking
        tbl::i32 top_a_idx[6];
        double top_a_key[6];
        tbl::i32 n_top_a = 0;

        tbl::i32 top_p_idx[6];
        double top_p_key[6];
        tbl::i32 n_top_p = 0;

        double m_cr_hat = 0.0;
        double neff_mle_num = 0.0;
        double pop_neff_num = 0.0;
        double best_a = -1.0;

        for (tbl::i32 i = 0; i < n_raw_strata; ++i) {
            const B1StratumPod& rs = raw_strata[i];
            if (rs.n_cr_prompt <= 0.0 || rs.n_sr_prompt <= 0.0) continue;
            StratumCompact sc{};
            double cr_r = 0.0;
            unpack_b1_stratum(rs, b1_genie_rel_syst, b1_zero_genie, sc, cr_r);
            if (!(sc.a > 0.0)) continue;

            has_active = true;
            M_hat += sc.m_hat;
            m_cr_hat += sc.m_hat * cr_r;
            f0_tot += sc.f0;
            double min_n = m::dmin(sc.n0, sc.n1);
            neff_mle_num += sc.m_hat * min_n;

            if (sc.a > best_a) {
                best_a = sc.a;
                best_empty = sc;
                best_empty.aux = cr_r;
            }
            if (sc.a > max_a) max_a = sc.a;

            // Insert into top_a (strict '>' preserves ascending index tie-breaking)
            {
                tbl::i32 pos = n_top_a;
                while (pos > 0 && sc.a > top_a_key[pos - 1]) --pos;
                if (pos < 6) {
                    tbl::i32 end = (n_top_a < 6) ? n_top_a : 5;
                    for (tbl::i32 j = end; j > pos; --j) {
                        top_a_idx[j] = top_a_idx[j - 1];
                        top_a_key[j] = top_a_key[j - 1];
                    }
                    top_a_idx[pos] = i;
                    top_a_key[pos] = sc.a;
                    if (n_top_a < 6) ++n_top_a;
                }
            }
            // Insert into top_p by a*(n0+n1+1) (strict '>' preserves ascending index tie-breaking)
            {
                double pk = sc.a * (sc.n0 + sc.n1 + 1.0);
                tbl::i32 pos = n_top_p;
                while (pos > 0 && pk > top_p_key[pos - 1]) --pos;
                if (pos < 6) {
                    tbl::i32 end = (n_top_p < 6) ? n_top_p : 5;
                    for (tbl::i32 j = end; j > pos; --j) {
                        top_p_idx[j] = top_p_idx[j - 1];
                        top_p_key[j] = top_p_key[j - 1];
                    }
                    top_p_idx[pos] = i;
                    top_p_key[pos] = pk;
                    if (n_top_p < 6) ++n_top_p;
                }
            }

            if (sc.n0 > 0.0 && sc.n1 > 0.0) {
                double vw = (sc.a * sc.a) * (sc.n0 * sc.n1 * (sc.n0 + sc.n1));
                pop_v_sum += vw;
                pop_neff_num += vw * min_n;
                if (sc.mu0 > 0.0 || sc.mu1 > 0.0) pop_all_zero_mu = false;
                if (pop_count < kMaxPopInline) {
                    pop_inline[pop_count] = sc;
                    pop_inline[pop_count].aux = vw;
                }
                ++pop_count;
            }
        }

        if (!has_active) {
            scale_nom = 0.0;
            sigma_ln_scale = 0.0;
            return;
        }

        // Merge top_a_idx and top_p_idx into ascending unique cand_raw_idx[0..n_cand-1]
        tbl::i32 cand_raw[kMaxCand];
        n_cand = 0;
        for (tbl::i32 j = 0; j < n_top_a; ++j) add_unique_sorted_int(cand_raw, n_cand, top_a_idx[j]);
        for (tbl::i32 j = 0; j < n_top_p; ++j) add_unique_sorted_int(cand_raw, n_cand, top_p_idx[j]);

        for (tbl::i32 c_i = 0; c_i < n_cand; ++c_i) {
            double cr_tmp = 0.0;
            unpack_b1_stratum(raw_strata[cand_raw[c_i]], b1_genie_rel_syst, b1_zero_genie, cand[c_i], cr_tmp);
        }

        if (pop_count > 0 && pop_v_sum > 0.0) {
            pop_neff = pop_neff_num / pop_v_sum;
            tbl::i32 n_in = m::imin(pop_count, kMaxPopInline);
            for (tbl::i32 j = 0; j < n_in; ++j) {
                pop_inline[j].aux /= pop_v_sum;
            }
        } else {
            pop_neff = 0.0;
            pop_all_zero_mu = false;
        }

        B_hat = scale_nom * M_hat;
        B_cr_hat = scale_nom * m_cr_hat;
        cr_over_sr_eff = (B_hat > 0.0) ? (B_cr_hat / B_hat) : best_empty.aux;
        n_eff_at_mle = (M_hat <= 0.0) ? m::dmin(best_empty.n0, best_empty.n1) : (neff_mle_num / M_hat);
        has_pop_ge2 = (pop_count >= 2 && pop_v_sum > 0.0);
        bool be_is_pop = (best_empty.n0 > 0.0 && best_empty.n1 > 0.0);
        has_cand3 = (pop_count >= 1 && pop_v_sum > 0.0 && !be_is_pop);
    }

    TBL_NOINLINE void init_b2(const JointBkgCasePod& c) {
        reset_empty();
        if (!c.b2_enabled || c.b2_n_tail_denom <= 0.0) return;

        double inv_d = 1.0 / c.b2_n_tail_denom;
        scale_nom = m::dmax(0.0, c.b2_kappa_1hit);
        sigma_ln_scale = m::dmax(0.0, c.b2_sigma_ln_kappa_1hit);

        double n0_arr[2] = {m::dmax(0.0, c.b2_n_sr_1hit_prompt_0), m::dmax(0.0, c.b2_n_sr_1hit_prompt_1)};
        double n1_arr[2] = {m::dmax(0.0, c.b2_n_tail0_single), m::dmax(0.0, c.b2_n_tail1_single)};
        double cr_arr[2] = {
            c.b2_n_cr_1hit_prompt_0 / m::dmax(c.b2_n_sr_1hit_prompt_0, 1.0),
            c.b2_n_cr_1hit_prompt_1 / m::dmax(c.b2_n_sr_1hit_prompt_1, 1.0)
        };

        has_active = true;
        max_a = inv_d;
        n_cand = 2;
        double m_cr_hat = 0.0;
        double neff_mle_num = 0.0;
        double pop_neff_num = 0.0;

        for (tbl::i32 i = 0; i < 2; ++i) {
            StratumCompact sc{};
            sc.a = inv_d;
            sc.n0 = n0_arr[i];
            sc.n1 = n1_arr[i];
            sc.mu0 = sc.sig0 = sc.mu1 = sc.sig1 = 0.0;
            sc.m_hat = inv_d * sc.n0 * sc.n1;
            sc.f0 = 0.0;
            sc.aux = cr_arr[i];
            cand[i] = sc;

            M_hat += sc.m_hat;
            m_cr_hat += sc.m_hat * cr_arr[i];
            double min_n = m::dmin(sc.n0, sc.n1);
            neff_mle_num += sc.m_hat * min_n;

            if (i == 0) best_empty = sc; // ties go to index 0 (equal a = inv_d)

            if (sc.n0 > 0.0 && sc.n1 > 0.0) {
                double vw = (inv_d * inv_d) * (sc.n0 * sc.n1 * (sc.n0 + sc.n1));
                pop_v_sum += vw;
                pop_neff_num += vw * min_n;
                pop_inline[pop_count] = sc;
                pop_inline[pop_count].aux = vw;
                ++pop_count;
            }
        }

        if (pop_count > 0 && pop_v_sum > 0.0) {
            pop_neff = pop_neff_num / pop_v_sum;
            for (tbl::i32 j = 0; j < pop_count; ++j) pop_inline[j].aux /= pop_v_sum;
            pop_all_zero_mu = true;
        } else {
            pop_neff = 0.0;
            pop_all_zero_mu = false;
        }

        B_hat = scale_nom * M_hat;
        B_cr_hat = scale_nom * m_cr_hat;
        cr_over_sr_eff = (B_hat > 0.0) ? (B_cr_hat / B_hat) : best_empty.aux;
        n_eff_at_mle = (M_hat <= 0.0) ? m::dmin(best_empty.n0, best_empty.n1) : (neff_mle_num / M_hat);
        has_pop_ge2 = (pop_count >= 2 && pop_v_sum > 0.0);
        bool be_is_pop = (best_empty.n0 > 0.0 && best_empty.n1 > 0.0);
        has_cand3 = (pop_count >= 1 && pop_v_sum > 0.0 && !be_is_pop);
    }

    TBL_NOINLINE double pop_smooth_total_deviance(double scale_delta) const {
        double tot_d = f0_tot;
        if (pop_count <= kMaxPopInline) {
            if (pop_all_zero_mu) {
                for (tbl::i32 j = 0; j < pop_count; ++j) {
                    const StratumCompact& s = pop_inline[j];
                    double mv = s.m_hat + scale_delta * s.aux;
                    if (mv > 0.0) {
                        double pv = mv / s.a;
                        double diff = s.n0 - s.n1;
                        double rad = m::sqrtd(diff * diff + 4.0 * pv);
                        double l0 = (diff >= 0.0) ? (0.5 * (diff + rad)) : (pv / (0.5 * (-diff + rad)));
                        double l1 = (diff >= 0.0) ? (pv / l0) : (0.5 * (-diff + rad));
                        tot_d += (poisson_deviance(s.n0, l0) + poisson_deviance(s.n1, l1)) - s.f0;
                    }
                }
            } else {
                for (tbl::i32 j = 0; j < pop_count; ++j) {
                    const StratumCompact& s = pop_inline[j];
                    double d_i = single_product_stratum_deviance(
                        s.m_hat + scale_delta * s.aux, s.a, s.n0, s.n1, s.mu0, s.sig0, s.mu1, s.sig1
                    );
                    tot_d += d_i - s.f0;
                }
            }
            return tot_d;
        }

        // Overflow path (> kMaxPopInline populated strata, e.g. T5 175-strata grid)
        for (tbl::i32 i = 0; i < n_raw_strata; ++i) {
            const B1StratumPod& rs = raw_strata[i];
            if (rs.n_cr_prompt <= 0.0 || rs.n_sr_prompt <= 0.0) continue;
            double n0 = m::dmax(0.0, rs.n_cr_tail0);
            double n1 = m::dmax(0.0, rs.n_cr_tail1);
            if (!(n0 > 0.0 && n1 > 0.0)) continue;
            StratumCompact s{};
            double cr_tmp = 0.0;
            unpack_b1_stratum(rs, b1_genie_rel_syst, b1_zero_genie, s, cr_tmp);
            if (!(s.a > 0.0)) continue;
            double frac = ((s.a * s.a) * (s.n0 * s.n1 * (s.n0 + s.n1))) / pop_v_sum;
            double mv = s.m_hat + scale_delta * frac;
            if (pop_all_zero_mu) {
                if (mv > 0.0) {
                    double pv = mv / s.a;
                    double diff = s.n0 - s.n1;
                    double rad = m::sqrtd(diff * diff + 4.0 * pv);
                    double l0 = (diff >= 0.0) ? (0.5 * (diff + rad)) : (pv / (0.5 * (-diff + rad)));
                    double l1 = (diff >= 0.0) ? (pv / l0) : (0.5 * (-diff + rad));
                    tot_d += (poisson_deviance(s.n0, l0) + poisson_deviance(s.n1, l1)) - s.f0;
                }
            } else {
                double d_i = single_product_stratum_deviance(
                    mv, s.a, s.n0, s.n1, s.mu0, s.sig0, s.mu1, s.sig1
                );
                tot_d += d_i - s.f0;
            }
        }
        return tot_d;
    }

    TBL_NOINLINE DoublePair sum_deviance_for_M(double M_target) const {
        if (!has_active) {
            return {(M_target <= 0.0) ? 0.0 : 1e30, 0.0};
        }
        if (M_target <= M_hat) {
            return {f0_tot, n_eff_at_mle};
        }

        double delta = M_target - M_hat;
        double best_dev = 1e30;
        double best_neff = 0.0;

        // Candidate 1: Single stratum vertex (exact for concave empty cells)
        for (tbl::i32 c_i = 0; c_i < n_cand; ++c_i) {
            const StratumCompact& s = cand[c_i];
            double d_i = single_product_stratum_deviance(
                s.m_hat + delta, s.a, s.n0, s.n1, s.mu0, s.sig0, s.mu1, s.sig1
            );
            double tot_d = f0_tot - s.f0 + d_i;
            if (tot_d < best_dev) {
                best_dev = tot_d;
                best_neff = m::dmin(s.n0, s.n1);
            }
        }

        // Candidate 2: Smooth variance-weighted split across populated strata
        if (has_pop_ge2) {
            double tot_d = pop_smooth_total_deviance(delta);
            if (tot_d < best_dev) {
                best_dev = tot_d;
                best_neff = pop_neff;
            }
        }

        // Candidate 3: 1D trade-off rho in [0, 1] between populated smooth split and best empty vertex
        if (has_cand3) {
            Cand3MixObj mix_obj{this, delta};

            // 33-pt coarse scan on [0, 1] + Brent refinement (strict global optimality!)
            constexpr tbl::i32 kNRho = 33;
            double best_r_f = 1e30;
            tbl::i32 best_k = 0;
            for (tbl::i32 k = 0; k < kNRho; ++k) {
                double rk = static_cast<double>(k) / static_cast<double>(kNRho - 1);
                double fk = mix_obj(rk);
                if (fk < best_r_f) {
                    best_r_f = fk;
                    best_k = k;
                }
            }
            double r_lo = static_cast<double>(m::imax(0, best_k - 1)) / static_cast<double>(kNRho - 1);
            double r_hi = static_cast<double>(m::imin(kNRho - 1, best_k + 1)) / static_cast<double>(kNRho - 1);
            double rho_opt = static_cast<double>(best_k) / static_cast<double>(kNRho - 1);
            double f_brent = best_r_f;
            brent_minimize_1d(mix_obj, r_lo, r_hi, 1e-12, 60, rho_opt, f_brent);
            if (best_r_f < f_brent) {
                f_brent = best_r_f;
                rho_opt = static_cast<double>(best_k) / static_cast<double>(kNRho - 1);
            }
            if (f_brent < best_dev) {
                best_dev = f_brent;
                best_neff = (1.0 - rho_opt) * pop_neff + rho_opt * m::dmin(best_empty.n0, best_empty.n1);
            }
        }

        return {best_dev, best_neff};
    }

    TBL_NOINLINE DoublePair profile_deviance(double B) const {
        if (scale_nom <= 0.0 || !has_active) {
            return {(B <= 0.0) ? 0.0 : 1e30, 0.0};
        }
        double B_f = (B > 0.0) ? B : 0.0;
        if (B_f <= B_hat) {
            return {0.0, n_eff_at_mle};
        }
        if (sigma_ln_scale <= 0.0) {
            DoublePair dn = sum_deviance_for_M(B_f / scale_nom);
            return {m::dmax(0.0, dn.first - f0_tot), dn.second};
        }

        // Exact 13 coarse + 5 local refine grid over [0, min(5.0, 4.5 * sigma_ln_scale)]
        double u_max = m::dmin(5.0, 4.5 * sigma_ln_scale);
        double inv_s2 = 1.0 / (sigma_ln_scale * sigma_ln_scale);
        double best_val = 1e30;
        double best_u = 0.0;
        double best_neff = 0.0;
        constexpr tbl::i32 kNCoarse = 13;
        double step_c = u_max / static_cast<double>(kNCoarse - 1);
        for (tbl::i32 k = 0; k < kNCoarse; ++k) {
            double u = static_cast<double>(k) * step_c;
            DoublePair dn = sum_deviance_for_M(B_f / (scale_nom * m::expd(u)));
            double val = m::dmax(0.0, dn.first - f0_tot) + u * u * inv_s2;
            if (val < best_val) {
                best_val = val;
                best_u = u;
                best_neff = dn.second;
            }
        }
        double u_lo = m::dmax(0.0, best_u - step_c);
        double u_hi = m::dmin(u_max, best_u + step_c);
        for (tbl::i32 k = 1; k <= 5; ++k) {
            double u = u_lo + (u_hi - u_lo) * (static_cast<double>(k) / 6.0);
            DoublePair dn = sum_deviance_for_M(B_f / (scale_nom * m::expd(u)));
            double val = m::dmax(0.0, dn.first - f0_tot) + u * u * inv_s2;
            if (val < best_val) {
                best_val = val;
                best_u = u;
                best_neff = dn.second;
            }
        }
        return {best_val, best_neff};
    }

    TBL_NOINLINE CompResultPod evaluate_limits() const {
        CompResultPod out{};
        if (scale_nom <= 0.0 || !has_active) return out;

        double empty_scale = scale_nom * max_a * (1.1513 * 1.1513);
        double step = m::dmax(m::dmax(B_hat * 0.5, empty_scale), 1e-12);

        bool const_ne = (n_cand <= 1 && !has_pop_ge2 && !has_cand3);
        ProductResidObj r90{this, kCl90, const_ne ? q_garwood_critical(n_eff_at_mle, kCl90) : -1.0};
        ProductResidObj r95{this, kCl95, const_ne ? q_garwood_critical(n_eff_at_mle, kCl95) : -1.0};
        ProductResidObj r68{this, kCl68, const_ne ? q_garwood_critical(n_eff_at_mle, kCl68) : -1.0};
        double ul90 = solve_monotone_upper_general(r90, B_hat, 0.0, step, false);
        double ul95 = solve_monotone_upper_general(r95, B_hat, 0.0, step, false);
        double ul68 = solve_monotone_upper_general(r68, B_hat, 0.0, step, false);
        DoublePair qn90 = profile_deviance(ul90);

        out.central_unclipped = B_hat;
        out.central_mle = B_hat;
        out.err = m::dmax(0.0, ul68 - B_hat);
        out.UL90 = ul90;
        out.UL95 = ul95;
        out.garwood_UL90 = ul90;
        out.garwood_UL95 = ul95;
        out.CLs_UL90 = ul90;
        out.CLs_UL95 = ul95;
        out.extra0 = qn90.second;
        return out;
    }
};

// ----------------------------------------------------------------------------
// 7. Component B5 Profile Model (Unclipped Zone-A Muon Residual * NonColl Rate)
// ----------------------------------------------------------------------------

struct B5Model {
    bool enabled;
    bool has_direct;
    double n_za;
    double mu_za;
    double sig_za;
    double sig5_mc;
    double sig5_sy;
    double n_acc;
    double den_acc;
    double p_acc_hat;
    double n_dir;
    double dir_transfer;
    double kappa_acc;
    double sigma_ln_kappa_acc;
    double n_za_mu_raw;
    double n_za_mu_hat;
    double b5_acc_hat;
    double b5_dir_hat;
    double B_hat;
    double neff_acc;

    TBL_HD void init(const JointBkgCasePod& c, bool zero_genie) {
        enabled = (c.b5_enabled != 0);
        if (c.b5_rate_mode == 1) {
            n_acc = m::dmax(0.0, c.b5_n_acc_hits_emp_unp);
            den_acc = m::dmax(1.0, c.b5_n_acc_denom_emp_unp);
        } else {
            n_acc = m::dmax(0.0, c.b5_n_acc_hits_beam1);
            den_acc = m::dmax(1.0, c.b5_n_acc_denom_beam1);
        }
        p_acc_hat = n_acc / den_acc;
        n_za = m::dmax(0.0, c.b5_n_sr_za_obs);
        if (zero_genie) {
            mu_za = 0.0;
            sig5_mc = 0.0;
            sig5_sy = 0.0;
            sig_za = 0.0;
        } else {
            mu_za = m::dmax(0.0, c.b5_mu_sr_za_genie);
            sig5_mc = m::sqrtd(m::dmax(0.0, c.b5_mu_sr_za_genie_sumw2));
            sig5_sy = m::dmax(0.0, c.b5_mu_sr_za_genie_rel_syst) * mu_za;
            sig_za = m::hypotd(sig5_mc, sig5_sy);
        }
        n_dir = m::dmax(0.0, c.b5_n_nc_direct_sr_zb);
        dir_transfer = c.b5_nc_direct_transfer;
        kappa_acc = c.b5_kappa_acc;
        sigma_ln_kappa_acc = m::dmax(0.0, c.b5_sigma_ln_kappa_acc);

        n_za_mu_raw = n_za - mu_za;
        n_za_mu_hat = m::dmax(0.0, n_za_mu_raw);
        b5_acc_hat = kappa_acc * n_za_mu_hat * p_acc_hat;
        has_direct = (dir_transfer > 0.0);
        b5_dir_hat = has_direct ? (n_dir * dir_transfer) : 0.0;
        B_hat = enabled ? (b5_acc_hat + b5_dir_hat) : 0.0;
        neff_acc = (n_acc <= 0.0) ? 0.0 : m::dmin(n_za, n_acc);
    }

    // Exact 17 x 31 (n_acc > 0) / 17 x 33 (n_acc == 0) register-resident grid
    TBL_NOINLINE double acc_deviance_unshifted(
        double B_acc, double mu_za_shift, double sig_za_override
    ) const {
        double mu_use = m::dmax(0.0, mu_za + mu_za_shift);
        double sig_use = (sig_za_override >= 0.0) ? sig_za_override : sig_za;
        if (B_acc <= 0.0) {
            double s_val = (n_acc <= 0.0) ? m::dmax(0.0, n_za - mu_use) : 0.0;
            return min_pois_gauss_bg(n_za, s_val, mu_use, sig_use);
        }

        double kappa0 = m::dmax(kappa_acc, 1e-12);
        double sig_k = sigma_ln_kappa_acc;
        tbl::i32 n_u = (sig_k <= 0.0) ? 1 : 17;
        double u_b = m::dmin(5.0, 4.5 * sig_k);
        double base_prod = B_acc * den_acc / kappa0;

        double lam_acc[33];
        double d_acc[33];
        tbl::i32 n_x = 0;
        if (n_acc > 0.0) {
            n_x = 31;
            double se_x = m::dmin(2.0, 5.0 / m::sqrtd(n_acc));
            double span = m::dmax(se_x, 0.5);
            double log_na = m::logd(n_acc);
            for (tbl::i32 j = 0; j < 31; ++j) {
                double xj = log_na + span * (-1.0 + 2.0 * static_cast<double>(j) / 30.0);
                double lj = m::expd(xj);
                lam_acc[j] = lj;
                d_acc[j] = poisson_deviance(n_acc, lj);
            }
        } else {
            n_x = 33;
            // Exact median of odd-length prod_pts is at u = 0 -> base_prod
            double x_mid = m::logd(m::dmax(base_prod / m::dmax(m::sqrtd(m::dmax(n_za, 1.0)), 1.0), 1e-12));
            for (tbl::i32 j = 0; j < 33; ++j) {
                double xj = x_mid + 8.0 * (-1.0 + 2.0 * static_cast<double>(j) / 32.0);
                double lj = m::expd(xj);
                lam_acc[j] = lj;
                d_acc[j] = 2.0 * lj; // n_acc == 0
            }
        }

        double best = 1e30;
        for (tbl::i32 iu = 0; iu < n_u; ++iu) {
            double u = (n_u == 1) ? 0.0 : (u_b * (-1.0 + 2.0 * static_cast<double>(iu) / 16.0));
            double pen_u = (n_u == 1) ? 0.0 : ((u / sig_k) * (u / sig_k));
            double prod_u = base_prod * m::expd(-u);
            for (tbl::i32 jx = 0; jx < n_x; ++jx) {
                double tot = min_pois_gauss_bg(n_za, prod_u / lam_acc[jx], mu_use, sig_use)
                           + d_acc[jx] + pen_u;
                if (tot < best) best = tot;
            }
        }
        return best;
    }

    struct B5CombObj {
        const B5Model* model;
        double e_tot;
        double mu_za_shift;
        double sig_za_override;
        double f0;
        double d_dir_0;
        double qc_acc;
        double qc_dir;

        TBL_HD double operator()(double e_dir) const {
            double b_acc = model->b5_acc_hat + (e_tot - e_dir);
            double b_dir = model->b5_dir_hat + e_dir;
            double d_a = model->acc_deviance_unshifted(b_acc, mu_za_shift, sig_za_override);
            double q_a = m::dmax(0.0, d_a - f0);
            double q_d = m::dmax(0.0, poisson_deviance(model->n_dir, b_dir / model->dir_transfer) - d_dir_0);
            return q_a / qc_acc + q_d / qc_dir;
        }
    };

    struct B5ResidObj {
        const B5Model* model;
        double cl;
        bool uncond;
        double fixed_qcrit; // >= 0 when !has_direct (neff == neff_acc constant!)

        TBL_HD double operator()(double B_v) const {
            DoublePair qn = model->profile_deviance(B_v, uncond, 0.0, -1.0, cl);
            double qc = (fixed_qcrit >= 0.0) ? fixed_qcrit : q_garwood_critical(qn.second, cl);
            return qn.first - qc;
        }
    };

    TBL_NOINLINE double solve_one_limit(
        double cl, bool uncond, double step, bool has_knot_scan, const double* b_knots
    ) const {
        double fixed_qc = has_direct ? -1.0 : q_garwood_critical(neff_acc, cl);
        B5ResidObj resid{this, cl, uncond, fixed_qc};
        double b_start_use = B_hat;
        double step_use = step;
        if (has_knot_scan) {
            tbl::i32 k_last = -1;
            for (tbl::i32 k = 0; k < 8; ++k) {
                if (resid(b_knots[k]) < 0.0) k_last = k;
            }
            if (k_last >= 0) {
                b_start_use = m::dmax(B_hat, b_knots[k_last]);
                if (k_last < 7) {
                    step_use = m::dmax(b_knots[k_last + 1] - b_start_use, 1e-12);
                } else {
                    step_use = m::dmax(step, b_start_use * 0.5);
                }
            }
        }
        return solve_monotone_upper_general(resid, b_start_use, 0.0, step_use, has_knot_scan);
    }

    TBL_NOINLINE DoublePair profile_deviance(
        double B, bool unconditional, double mu_za_shift, double sig_za_override, double cl
    ) const {
        if (!enabled) {
            return {(B <= 0.0) ? 0.0 : 1e30, 0.0};
        }
        double B_f = (B > 0.0) ? B : 0.0;
        double mu_use = m::dmax(0.0, mu_za + mu_za_shift);
        double sig_use = (sig_za_override >= 0.0) ? sig_za_override : sig_za;
        double f0 = unconditional ? 0.0 : min_pois_gauss_bg(n_za, m::dmax(0.0, n_za - mu_use), mu_use, sig_use);

        if (!has_direct) {
            double dev = acc_deviance_unshifted(B_f, mu_za_shift, sig_za_override);
            return {m::dmax(0.0, dev - f0), neff_acc};
        }

        double qc_dir = q_garwood_critical(n_dir, cl);
        double qc_acc = q_garwood_critical(neff_acc, cl);
        double e_tot = m::dmax(0.0, B_f - B_hat);
        double d_dir_0 = poisson_deviance(n_dir, b5_dir_hat / dir_transfer);

        B5CombObj comb_obj{this, e_tot, mu_za_shift, sig_za_override, f0, d_dir_0, qc_acc, qc_dir};

        double e_dir_opt = 0.0;
        double r_tot = 0.0;
        if (e_tot <= 0.0) {
            e_dir_opt = 0.0;
            r_tot = comb_obj(0.0);
        } else {
            constexpr tbl::i32 kNC = 17;
            double best_c_f = 1e30;
            tbl::i32 best_k = 0;
            double r_end0 = 0.0, r_ende = 0.0;
            for (tbl::i32 k = 0; k < kNC; ++k) {
                double ek = e_tot * (static_cast<double>(k) / static_cast<double>(kNC - 1));
                double fk = comb_obj(ek);
                if (k == 0) r_end0 = fk;
                if (k == kNC - 1) r_ende = fk;
                if (fk < best_c_f) {
                    best_c_f = fk;
                    best_k = k;
                }
            }
            double e_lo = e_tot * (static_cast<double>(m::imax(0, best_k - 1)) / static_cast<double>(kNC - 1));
            double e_hi = e_tot * (static_cast<double>(m::imin(kNC - 1, best_k + 1)) / static_cast<double>(kNC - 1));
            double e_brent = 0.0, r_brent = 1e30;
            brent_minimize_1d(comb_obj, e_lo, e_hi, 1e-11, 60, e_brent, r_brent);

            r_tot = r_end0;
            e_dir_opt = 0.0;
            if (r_ende < r_tot) { r_tot = r_ende; e_dir_opt = e_tot; }
            double e_c_best = e_tot * (static_cast<double>(best_k) / static_cast<double>(kNC - 1));
            if (best_c_f < r_tot) { r_tot = best_c_f; e_dir_opt = e_c_best; }
            if (r_brent < r_tot) { r_tot = r_brent; e_dir_opt = e_brent; }
        }

        double w_dir = (e_tot > 1e-12) ? m::clamp(e_dir_opt / e_tot, 0.0, 1.0)
                                       : ((qc_dir >= qc_acc) ? 1.0 : 0.0);
        double qc_eff = w_dir * qc_dir + (1.0 - w_dir) * qc_acc;
        double q_eff = r_tot * qc_eff;

        double lo_n = m::dmin(n_dir, neff_acc);
        double hi_n = m::dmax(n_dir, neff_acc);
        double neff = lo_n;
        if (m::absd(hi_n - lo_n) > 1e-9 && m::absd(qc_dir - qc_acc) > 1e-9) {
            for (tbl::i32 it = 0; it < 36; ++it) {
                double mid_n = 0.5 * (lo_n + hi_n);
                if (q_garwood_critical(mid_n, cl) > qc_eff) {
                    lo_n = mid_n;
                } else {
                    hi_n = mid_n;
                }
            }
            neff = 0.5 * (lo_n + hi_n);
        }
        return {q_eff, neff};
    }

    TBL_NOINLINE CompResultPod evaluate_limits() const {
        CompResultPod out{};
        if (!enabled) return out;

        LinearLimitOut za_lim90 = profile_poisson_excess_limit(
            n_za, mu_za, sig_za, 0.0, 1.0, 0.0, kCl90, false
        );
        double p_gar90 = gammaincinv(n_acc + 1.0, kCl90) / den_acc;
        double p_eff = m::dmax(p_acc_hat, p_gar90);
        double step = m::dmax(m::dmax(za_lim90.UL * p_eff, dir_transfer), 1e-4);

        bool has_knot_scan = (sigma_ln_kappa_acc > 0.0) && (b5_acc_hat > 0.0);
        double u_b = m::dmin(5.0, 4.5 * sigma_ln_kappa_acc);
        double b_knots[8];
        if (has_knot_scan) {
            for (tbl::i32 k = 0; k < 8; ++k) {
                b_knots[k] = b5_acc_hat * m::expd(u_b * (static_cast<double>(k + 1) / 8.0)) + b5_dir_hat;
            }
        }

        double ul90 = solve_one_limit(kCl90, false, step, has_knot_scan, b_knots);
        double ul95 = solve_one_limit(kCl95, false, step, has_knot_scan, b_knots);
        double gar90 = solve_one_limit(kCl90, true, step, has_knot_scan, b_knots);
        double gar95 = solve_one_limit(kCl95, true, step, has_knot_scan, b_knots);
        double ul68 = solve_one_limit(kCl68, false, step, has_knot_scan, b_knots);

        out.central_unclipped = kappa_acc * n_za_mu_raw * p_acc_hat + b5_dir_hat;
        out.central_mle = B_hat;
        out.err = m::dmax(0.0, ul68 - B_hat);
        out.UL90 = ul90;
        out.UL95 = ul95;
        out.garwood_UL90 = gar90;
        out.garwood_UL95 = gar95;
        out.CLs_UL90 = ul90;
        out.CLs_UL95 = ul95;
        out.extra0 = n_za_mu_hat;
        out.extra1 = za_lim90.UL;
        out.extra2 = p_acc_hat;
        return out;
    }
};

// ----------------------------------------------------------------------------
// 8. Convolution, Linear Interpolation & Unit-Crossing Helpers
// ----------------------------------------------------------------------------

// Exact 1D discrete min-plus convolution on length n_g (first-argmin tie-break)
TBL_HD void min_plus_convolve_pair_cpu(
    const double* r1, const double* qc1,
    const double* r2, const double* qc2,
    tbl::i32 n_g,
    double* r_out, double* qc_out
) {
    for (tbl::i32 k = 0; k < n_g; ++k) {
        double best_r = 1e35;
        tbl::i32 i_opt = 0;
        for (tbl::i32 i = 0; i <= k; ++i) {
            double s = r1[i] + r2[k - i];
            if (s < best_r) {
                best_r = s;
                i_opt = i;
            }
        }
        r_out[k] = best_r;
        if (k == 0) {
            qc_out[0] = m::dmax(qc1[0], qc2[0]);
        } else {
            tbl::i32 j_opt = k - i_opt;
            double w1 = static_cast<double>(i_opt) / static_cast<double>(k);
            qc_out[k] = w1 * qc1[i_opt] + (1.0 - w1) * qc2[j_opt];
        }
    }
}

// Piecewise linear interpolation matching np.interp on uniform knots [0, knot_hi] of length kNB5Knots
TBL_HD double interp_uniform_17(double x_q, double knot_hi, const double* y_knots) {
    if (x_q <= 0.0 || knot_hi <= 0.0) return y_knots[0];
    if (x_q >= knot_hi) return y_knots[kNB5Knots - 1];
    double pos = (x_q / knot_hi) * static_cast<double>(kNB5Knots - 1);
    tbl::i32 idx = static_cast<tbl::i32>(pos);
    if (idx < 0) idx = 0;
    if (idx >= kNB5Knots - 1) return y_knots[kNB5Knots - 1];
    double frac = pos - static_cast<double>(idx);
    return y_knots[idx] + frac * (y_knots[idx + 1] - y_knots[idx]);
}

// Exact first unit crossing matching timing_bkg_likelihood._interp_unit_crossing
TBL_HD double interp_unit_crossing(double e_max, tbl::i32 n_g, const double* r_grid, double b_base) {
    if (r_grid[0] - 1.0 >= 0.0) return b_base;
    double de = e_max / static_cast<double>(n_g - 1);
    for (tbl::i32 k = 1; k < n_g; ++k) {
        double d1 = r_grid[k] - 1.0;
        if (d1 >= 0.0) {
            double d0 = r_grid[k - 1] - 1.0;
            double frac = (-d0) / m::dmax(d1 - d0, 1e-15);
            double e_cross = (static_cast<double>(k - 1) + frac) * de;
            return b_base + e_cross;
        }
    }
    double d_last = r_grid[n_g - 1] - 1.0;
    double d_prev = r_grid[n_g - 2] - 1.0;
    double slope = m::dmax((d_last - d_prev) / m::dmax(de, 1e-12), 1e-9);
    return b_base + e_max + (-d_last) / slope;
}

// ----------------------------------------------------------------------------
// 9. Stage-1 Component Evaluation (Shared by CPU & CUDA Kernel 1)
// ----------------------------------------------------------------------------

TBL_NOINLINE void eval_components_single_mode(
    const JointBkgCasePod& c,
    const B1StratumPod* all_strata,
    bool zero_genie,
    ProductModel& m_b1,
    ProductModel& m_b2,
    B5Model& m_b5,
    JointBkgSingleModeResultPod& out
) {
    out = JointBkgSingleModeResultPod{};

    // 1a. B1 (extract B1_CR fields before touching m_b2 so GPU kernel can safely alias m_b1 & m_b2!)
    m_b1.init_b1(c, all_strata, zero_genie);
    out.B1 = m_b1.evaluate_limits();
    double b1_cr_hat = c.b1_enabled ? m_b1.B_cr_hat : 0.0;
    double b1_cr_err = c.b1_enabled ? (out.B1.err * m_b1.cr_over_sr_eff) : 0.0;
    out.B1_CR = b1_cr_hat;
    out.B1_CR_err = b1_cr_err;

    // 1b. B2 (m_b1 is no longer referenced below)
    m_b2.init_b2(c);
    out.B2 = m_b2.evaluate_limits();
    double b2_cr_hat = c.b2_enabled ? m_b2.B_cr_hat : 0.0;
    double b2_cr_err = c.b2_enabled ? (out.B2.err * m_b2.cr_over_sr_eff) : 0.0;
    out.B2_CR = b2_cr_hat;
    out.B2_CR_err = b2_cr_err;

    // 2. B3_2hit & B3_1hit
    double mu_g2 = zero_genie ? 0.0 : m::dmax(0.0, c.b3_2h_mu_cr_genie);
    double sig_mc2 = zero_genie ? 0.0 : m::sqrtd(m::dmax(0.0, c.b3_2h_mu_cr_genie_sumw2));
    double sig_sy2 = zero_genie ? 0.0 : (m::dmax(0.0, c.b3_2h_genie_rel_syst) * mu_g2);
    if (c.b3_2h_enabled) {
        double mu_bg = mu_g2 + m::dmax(0.0, b1_cr_hat);
        double sig_stat = m::hypotd(sig_mc2, b1_cr_err);
        LinearLimitOut r90 = profile_poisson_excess_limit(
            c.b3_2h_n_cr_obs, mu_bg, sig_stat, sig_sy2, c.b3_2h_transfer, c.b3_2h_sigma_ln_transfer, kCl90, true
        );
        LinearLimitOut r95 = profile_poisson_excess_limit(
            c.b3_2h_n_cr_obs, mu_bg, sig_stat, sig_sy2, c.b3_2h_transfer, c.b3_2h_sigma_ln_transfer, kCl95, false
        );
        out.B3_2hit.central_unclipped = r90.central_unclipped;
        out.B3_2hit.central_mle = r90.central_mle;
        out.B3_2hit.err = r90.err_sym;
        out.B3_2hit.UL90 = r90.UL;
        out.B3_2hit.UL95 = r95.UL;
        out.B3_2hit.garwood_UL90 = r90.garwood_UL;
        out.B3_2hit.garwood_UL95 = r95.garwood_UL;
        out.B3_2hit.CLs_UL90 = r90.CLs_UL;
        out.B3_2hit.CLs_UL95 = r95.CLs_UL;
        out.B3_2hit.extra0 = r90.p_value_bg_only;
    } else {
        out.B3_2hit.extra0 = 1.0;
    }

    double mu_g1 = zero_genie ? 0.0 : m::dmax(0.0, c.b3_1h_mu_cr_genie);
    double sig_mc1 = zero_genie ? 0.0 : m::sqrtd(m::dmax(0.0, c.b3_1h_mu_cr_genie_sumw2));
    double sig_sy1 = zero_genie ? 0.0 : (m::dmax(0.0, c.b3_1h_genie_rel_syst) * mu_g1);
    if (c.b3_1h_enabled) {
        double mu_bg = mu_g1 + m::dmax(0.0, b2_cr_hat);
        double sig_stat = m::hypotd(sig_mc1, b2_cr_err);
        LinearLimitOut r90 = profile_poisson_excess_limit(
            c.b3_1h_n_cr_obs, mu_bg, sig_stat, sig_sy1, c.b3_1h_transfer, c.b3_1h_sigma_ln_transfer, kCl90, true
        );
        LinearLimitOut r95 = profile_poisson_excess_limit(
            c.b3_1h_n_cr_obs, mu_bg, sig_stat, sig_sy1, c.b3_1h_transfer, c.b3_1h_sigma_ln_transfer, kCl95, false
        );
        out.B3_1hit.central_unclipped = r90.central_unclipped;
        out.B3_1hit.central_mle = r90.central_mle;
        out.B3_1hit.err = r90.err_sym;
        out.B3_1hit.UL90 = r90.UL;
        out.B3_1hit.UL95 = r95.UL;
        out.B3_1hit.garwood_UL90 = r90.garwood_UL;
        out.B3_1hit.garwood_UL95 = r95.garwood_UL;
        out.B3_1hit.CLs_UL90 = r90.CLs_UL;
        out.B3_1hit.CLs_UL95 = r95.CLs_UL;
        out.B3_1hit.extra0 = r90.p_value_bg_only;
    } else {
        out.B3_1hit.extra0 = 1.0;
    }

    // 3. B4
    double mu_g4 = zero_genie ? 0.0 : m::dmax(0.0, c.b4_mu_edge_genie);
    double sig_mc4 = zero_genie ? 0.0 : m::sqrtd(m::dmax(0.0, c.b4_mu_edge_genie_sumw2));
    double sig_sy4 = zero_genie ? 0.0 : (m::dmax(0.0, c.b4_genie_rel_syst) * mu_g4);
    double tr4 = c.b4_grazing_sr_za_bound / m::dmax(c.b4_n_edge_denom, 1.0);
    if (c.b4_enabled) {
        LinearLimitOut r4_90 = profile_poisson_excess_limit(
            c.b4_n_edge_obs, mu_g4, sig_mc4, sig_sy4, tr4, c.b4_sigma_ln_transfer, kCl90, true
        );
        LinearLimitOut r4_95 = profile_poisson_excess_limit(
            c.b4_n_edge_obs, mu_g4, sig_mc4, sig_sy4, tr4, c.b4_sigma_ln_transfer, kCl95, false
        );
        out.B4.central_unclipped = r4_90.central_unclipped;
        out.B4.central_mle = r4_90.central_mle;
        out.B4.err = r4_90.err_sym;
        out.B4.UL90 = r4_90.UL;
        out.B4.UL95 = r4_95.UL;
        out.B4.garwood_UL90 = r4_90.garwood_UL;
        out.B4.garwood_UL95 = r4_95.garwood_UL;
        out.B4.CLs_UL90 = r4_90.CLs_UL;
        out.B4.CLs_UL95 = r4_95.CLs_UL;
    }

    // 4. B5
    m_b5.init(c, zero_genie);
    out.B5 = m_b5.evaluate_limits();

    // Central total and zero-added-muon discovery statistic (q0, p0)
    out.B_tot_central = out.B1.central_mle + out.B2.central_mle
                      + out.B3_2hit.central_mle + out.B3_1hit.central_mle
                      + out.B4.central_mle + out.B5.central_mle;

    double q0_2h = (c.b3_2h_enabled && out.B3_2hit.central_mle > 0.0)
        ? min_pois_gauss_bg(c.b3_2h_n_cr_obs, 0.0, mu_g2 + b1_cr_hat, m::hypotd(m::hypotd(sig_mc2, b1_cr_err), sig_sy2))
        : 0.0;
    double q0_1h = (c.b3_1h_enabled && out.B3_1hit.central_mle > 0.0)
        ? min_pois_gauss_bg(c.b3_1h_n_cr_obs, 0.0, mu_g1 + b2_cr_hat, m::hypotd(m::hypotd(sig_mc1, b2_cr_err), sig_sy1))
        : 0.0;
    double q0_b4 = (c.b4_enabled && out.B4.central_mle > 0.0)
        ? min_pois_gauss_bg(c.b4_n_edge_obs, 0.0, mu_g4, m::hypotd(sig_mc4, sig_sy4))
        : 0.0;
    out.q0_zero_muon = m::dmax(0.0, q0_2h + q0_1h + q0_b4);
    out.p0_zero_muon = 0.5 * m::erfcd(m::sqrtd(0.5 * out.q0_zero_muon));
}

// ----------------------------------------------------------------------------
// 10. Full CPU Single-Mode Evaluator (Stack-Only, Zero Heap Allocation)
// ----------------------------------------------------------------------------

#ifndef __CUDACC_RTC__

inline void eval_convolve_block_norm_cpu(
    bool stoch_en, bool b3_en,
    const double* q_st, const double* qc_st,
    const double* q_b3, double qc3,
    double cl, tbl::i32 n_g,
    double* r_out, double* qc_out
) {
    if (!stoch_en && !b3_en) {
        double qc0 = q_garwood_critical(0.0, cl);
        for (tbl::i32 k = 0; k < n_g; ++k) {
            r_out[k] = (k == 0) ? 0.0 : 1e30;
            qc_out[k] = qc0;
        }
        return;
    }
    if (!stoch_en) {
        for (tbl::i32 k = 0; k < n_g; ++k) {
            r_out[k] = q_b3[k] / qc3;
            qc_out[k] = qc3;
        }
        return;
    }
    if (!b3_en) {
        for (tbl::i32 k = 0; k < n_g; ++k) {
            r_out[k] = q_st[k] / qc_st[k];
            qc_out[k] = qc_st[k];
        }
        return;
    }
    double r_st[kNGridJoint], r_b3[kNGridJoint], qc_b3[kNGridJoint];
    for (tbl::i32 k = 0; k < n_g; ++k) {
        r_st[k] = q_st[k] / qc_st[k];
        r_b3[k] = q_b3[k] / qc3;
        qc_b3[k] = qc3;
    }
    min_plus_convolve_pair_cpu(r_st, qc_st, r_b3, qc_b3, n_g, r_out, qc_out);
}

inline void eval_topo_subtotal_cpu(
    const ProductModel& m_stoch, bool stoch_en,
    bool b3_en, double n_cr_obs, double mu_g_nom, double sig_mc, double sig_sy,
    double tr, double sig_ln_tr,
    const CompResultPod& st_res, const CompResultPod& b3_res,
    double& cent_out, double& ul90_out, double& ul95_out
) {
    if (!stoch_en && !b3_en) {
        cent_out = ul90_out = ul95_out = 0.0;
        return;
    }
    double b_st_hat = stoch_en ? m_stoch.B_hat : 0.0;
    double b_st_cr_hat = stoch_en ? m_stoch.B_cr_hat : 0.0;
    double b3_hat = b3_en ? b3_res.central_mle : 0.0;
    double b_hat = b_st_hat + b3_hat;
    double e_max = m::dmax((st_res.UL95 - b_st_hat) + (b3_res.UL95 - b3_hat), 1e-4) * 1.35;
    double de = e_max / static_cast<double>(kNGridTopo - 1);

    double q_st[kNGridTopo], qc_st90[kNGridTopo], qc_st95[kNGridTopo];
    double q_b3_p[kNGridTopo];
    double sig_b = m::hypotd(sig_mc, sig_sy);
    double b3_hat_s = b3_en ? m::dmax(0.0, (n_cr_obs - mu_g_nom - b_st_cr_hat) * tr) : 0.0;
    double q_b3_0 = b3_en
        ? profile_deviance_linear_vec_point(b3_hat_s, n_cr_obs, mu_g_nom + b_st_cr_hat, sig_b, tr, sig_ln_tr)
        : 0.0;

    double last_ne_st = -1.0;
    double last_qc90_st = 0.0, last_qc95_st = 0.0;
    for (tbl::i32 k = 0; k < kNGridTopo; ++k) {
        double ev = static_cast<double>(k) * de;
        if (stoch_en) {
            DoublePair qn = m_stoch.profile_deviance(b_st_hat + ev);
            q_st[k] = qn.first;
            double ne_v = qn.second;
            if (ne_v != last_ne_st) {
                last_ne_st = ne_v;
                last_qc90_st = q_garwood_critical(ne_v, kCl90);
                last_qc95_st = q_garwood_critical(ne_v, kCl95);
            }
            qc_st90[k] = last_qc90_st;
            qc_st95[k] = last_qc95_st;
        } else {
            q_st[k] = (k == 0) ? 0.0 : 1e30;
            qc_st90[k] = qc_st95[k] = 1.0;
        }
        if (b3_en) {
            double qraw = profile_deviance_linear_vec_point(
                b3_hat_s + ev, n_cr_obs, mu_g_nom + b_st_cr_hat, sig_b, tr, sig_ln_tr
            );
            q_b3_p[k] = m::dmax(0.0, qraw - q_b3_0);
        } else {
            q_b3_p[k] = (k == 0) ? 0.0 : 1e30;
        }
    }

    double qc3_90 = q_garwood_critical(b3_en ? n_cr_obs : 0.0, kCl90);
    double qc3_95 = q_garwood_critical(b3_en ? n_cr_obs : 0.0, kCl95);
    double r90[kNGridTopo], qc_tmp[kNGridTopo], r95[kNGridTopo];
    eval_convolve_block_norm_cpu(stoch_en, b3_en, q_st, qc_st90, q_b3_p, qc3_90, kCl90, kNGridTopo, r90, qc_tmp);
    eval_convolve_block_norm_cpu(stoch_en, b3_en, q_st, qc_st95, q_b3_p, qc3_95, kCl95, kNGridTopo, r95, qc_tmp);

    cent_out = b_hat;
    ul90_out = interp_unit_crossing(e_max, kNGridTopo, r90, b_hat);
    ul95_out = interp_unit_crossing(e_max, kNGridTopo, r95, b_hat);
}

inline void eval_joint_single_mode_cpu(
    const JointBkgCasePod& c,
    const B1StratumPod* all_strata,
    bool zero_genie,
    JointBkgSingleModeResultPod& out
) {
    ProductModel m_b1, m_b2;
    B5Model m_b5;
    eval_components_single_mode(c, all_strata, zero_genie, m_b1, m_b2, m_b5, out);

    double mu_g2 = zero_genie ? 0.0 : m::dmax(0.0, c.b3_2h_mu_cr_genie);
    double sig_mc2 = zero_genie ? 0.0 : m::sqrtd(m::dmax(0.0, c.b3_2h_mu_cr_genie_sumw2));
    double sig_sy2 = zero_genie ? 0.0 : (m::dmax(0.0, c.b3_2h_genie_rel_syst) * mu_g2);
    double mu_g1 = zero_genie ? 0.0 : m::dmax(0.0, c.b3_1h_mu_cr_genie);
    double sig_mc1 = zero_genie ? 0.0 : m::sqrtd(m::dmax(0.0, c.b3_1h_mu_cr_genie_sumw2));
    double sig_sy1 = zero_genie ? 0.0 : (m::dmax(0.0, c.b3_1h_genie_rel_syst) * mu_g1);
    double mu_g4 = zero_genie ? 0.0 : m::dmax(0.0, c.b4_mu_edge_genie);
    double sig_mc4 = zero_genie ? 0.0 : m::sqrtd(m::dmax(0.0, c.b4_mu_edge_genie_sumw2));
    double sig_sy4 = zero_genie ? 0.0 : (m::dmax(0.0, c.b4_genie_rel_syst) * mu_g4);
    double tr4 = c.b4_grazing_sr_za_bound / m::dmax(c.b4_n_edge_denom, 1.0);

    // 5. Topology subtotals (n_grid = 97)
    eval_topo_subtotal_cpu(
        m_b1, c.b1_enabled != 0, c.b3_2h_enabled != 0,
        c.b3_2h_n_cr_obs, mu_g2, sig_mc2, sig_sy2, c.b3_2h_transfer, c.b3_2h_sigma_ln_transfer,
        out.B1, out.B3_2hit, out.B_2hit_central, out.B_2hit_UL90, out.B_2hit_UL95
    );
    eval_topo_subtotal_cpu(
        m_b2, c.b2_enabled != 0, c.b3_1h_enabled != 0,
        c.b3_1h_n_cr_obs, mu_g1, sig_mc1, sig_sy1, c.b3_1h_transfer, c.b3_1h_sigma_ln_transfer,
        out.B2, out.B3_1hit, out.B_1hit_central, out.B_1hit_UL90, out.B_1hit_UL95
    );

    // 6. Full Joint Total on n_grid = 121
    bool any_enabled = (c.b1_enabled || c.b2_enabled || c.b3_2h_enabled ||
                        c.b3_1h_enabled || c.b4_enabled || c.b5_enabled);
    double sum_ul95_excess =
        m::dmax(0.0, out.B1.UL95 - out.B1.central_mle) +
        m::dmax(0.0, out.B2.UL95 - out.B2.central_mle) +
        m::dmax(0.0, out.B3_2hit.UL95 - out.B3_2hit.central_mle) +
        m::dmax(0.0, out.B3_1hit.UL95 - out.B3_1hit.central_mle) +
        m::dmax(0.0, out.B4.UL95 - out.B4.central_mle) +
        m::dmax(0.0, out.B5.UL95 - out.B5.central_mle);

    if (!any_enabled || sum_ul95_excess <= 0.0) {
        out.B_tot_UL90 = out.B_tot_UL95 = out.B_tot_garwood_UL90 = out.B_tot_garwood_UL95 = 0.0;
        out.B_tot_CLs_UL90 = out.B_tot_CLs_UL95 = out.B_tot_err_sym = 0.0;
        return;
    }

    double e_max_tot = m::dmax(sum_ul95_excess * 1.35, 1e-4);
    double de = e_max_tot / static_cast<double>(kNGridJoint - 1);

    // Precompute B1 and B2 curves once on e_grid (with exact last-n_eff cache!)
    double pre_q_b1[kNGridJoint], pre_qc_b1[3][kNGridJoint];
    double pre_q_b2[kNGridJoint], pre_qc_b2[3][kNGridJoint];
    double last_ne1 = -1.0, last_qc1[3] = {0.0, 0.0, 0.0};
    double last_ne2 = -1.0, last_qc2[3] = {0.0, 0.0, 0.0};
    for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
        double ev = static_cast<double>(k) * de;
        if (c.b1_enabled) {
            DoublePair qn = m_b1.profile_deviance(m_b1.B_hat + ev);
            pre_q_b1[k] = qn.first;
            double ne_v = qn.second;
            if (ne_v != last_ne1) {
                last_ne1 = ne_v;
                for (tbl::i32 ci = 0; ci < 3; ++ci) last_qc1[ci] = q_garwood_critical(ne_v, cl_eval_val(ci));
            }
            for (tbl::i32 ci = 0; ci < 3; ++ci) pre_qc_b1[ci][k] = last_qc1[ci];
        } else {
            pre_q_b1[k] = (k == 0) ? 0.0 : 1e30;
            for (tbl::i32 ci = 0; ci < 3; ++ci) pre_qc_b1[ci][k] = 1.0;
        }
        if (c.b2_enabled) {
            DoublePair qn = m_b2.profile_deviance(m_b2.B_hat + ev);
            pre_q_b2[k] = qn.first;
            double ne_v = qn.second;
            if (ne_v != last_ne2) {
                last_ne2 = ne_v;
                for (tbl::i32 ci = 0; ci < 3; ++ci) last_qc2[ci] = q_garwood_critical(ne_v, cl_eval_val(ci));
            }
            for (tbl::i32 ci = 0; ci < 3; ++ci) pre_qc_b2[ci][k] = last_qc2[ci];
        } else {
            pre_q_b2[k] = (k == 0) ? 0.0 : 1e30;
            for (tbl::i32 ci = 0; ci < 3; ++ci) pre_qc_b2[ci][k] = 1.0;
        }
    }

    double corr_nu_req = zero_genie ? 0.0 : m::clamp(c.genie_corr_frac, 0.0, 1.0);
    double corr_T_req = m::clamp(c.transfer_corr_frac, 0.0, 1.0);
    tbl::i32 n_nu_ch = (c.b3_2h_enabled && sig_sy2 > 0.0 ? 1 : 0)
                    + (c.b3_1h_enabled && sig_sy1 > 0.0 ? 1 : 0)
                    + (c.b4_enabled && sig_sy4 > 0.0 ? 1 : 0)
                    + (c.b5_enabled && m_b5.sig5_sy > 0.0 ? 1 : 0);
    tbl::i32 n_T_ch = (c.b3_2h_enabled && c.b3_2h_sigma_ln_transfer > 0.0 ? 1 : 0)
                   + (c.b3_1h_enabled && c.b3_1h_sigma_ln_transfer > 0.0 ? 1 : 0);
    bool has_corr_nu = (corr_nu_req > 0.0) && (n_nu_ch >= 2);
    bool has_corr_T = (corr_T_req > 0.0) && (n_T_ch >= 2);
    double corr_nu = has_corr_nu ? corr_nu_req : 0.0;
    double corr_T = has_corr_T ? corr_T_req : 0.0;
    double sqrt_cn = m::sqrtd(corr_nu);
    double sqrt_un = m::sqrtd(m::dmax(0.0, 1.0 - corr_nu));
    double sqrt_ct = m::sqrtd(corr_T);
    double sqrt_ut = m::sqrtd(m::dmax(0.0, 1.0 - corr_T));

    double best_r_prof[3][kNGridJoint];
    double best_r_unc[2][kNGridJoint];
    for (tbl::i32 ci = 0; ci < 3; ++ci) {
        for (tbl::i32 k = 0; k < kNGridJoint; ++k) best_r_prof[ci][k] = 1e30;
    }
    for (tbl::i32 ci = 0; ci < 2; ++ci) {
        for (tbl::i32 k = 0; k < kNGridJoint; ++k) best_r_unc[ci][k] = 1e30;
    }

    double qc32[3], qc31[3], qc4_val[3], qc5_const[3];
    bool b5_const_neff = (!c.b5_enabled) || (!m_b5.has_direct);
    for (tbl::i32 ci = 0; ci < 3; ++ci) {
        double cl = cl_eval_val(ci);
        qc32[ci] = q_garwood_critical(c.b3_2h_enabled ? c.b3_2h_n_cr_obs : 0.0, cl);
        qc31[ci] = q_garwood_critical(c.b3_1h_enabled ? c.b3_1h_n_cr_obs : 0.0, cl);
        qc4_val[ci] = q_garwood_critical(c.b4_enabled ? c.b4_n_edge_obs : 0.0, cl);
        qc5_const[ci] = b5_const_neff ? q_garwood_critical(c.b5_enabled ? m_b5.neff_acc : 0.0, cl) : 0.0;
    }

    double b5_cap = m::dmax(out.B5.UL95 - m_b5.B_hat, 1e-4) * 2.5;
    double b5_knot_hi = m::dmin(e_max_tot, b5_cap);

    tbl::i32 tn_start = has_corr_nu ? 0 : kTnZeroIdx;
    tbl::i32 tn_end = kNTn;
    tbl::i32 tt_start = 0;
    tbl::i32 tt_end = has_corr_T ? kNTt : 1;

    double q4_p[kNGridJoint], q4_u[kNGridJoint];
    double q5_p[kNGridJoint], q5_u[kNGridJoint], ne5[kNGridJoint];
    double r45_p[3][kNGridJoint], qc45_p[3][kNGridJoint];
    double r45_u[2][kNGridJoint], qc45_u[2][kNGridJoint];
    double qb32_p[kNGridJoint], qb32_u[kNGridJoint];
    double qb31_p[kNGridJoint], qb31_u[kNGridJoint];

    double sig2_u = m::hypotd(sig_mc2, sqrt_un * sig_sy2);
    double sig1_u = m::hypotd(sig_mc1, sqrt_un * sig_sy1);
    double sig4_u = m::hypotd(sig_mc4, sqrt_un * sig_sy4);
    double sig5_u = m::hypotd(m_b5.sig5_mc, sqrt_un * m_b5.sig5_sy);
    double sigT2_u = sqrt_ut * c.b3_2h_sigma_ln_transfer;
    double sigT1_u = sqrt_ut * c.b3_1h_sigma_ln_transfer;

    for (tbl::i32 itn = tn_start; itn < tn_end; ++itn) {
        double tn = tn_val(itn);

        // B4 on e_grid
        if (c.b4_enabled) {
            double mu4_s = m::dmax(0.0, mu_g4 + sqrt_cn * sig_sy4 * tn);
            double b4_h = out.B4.central_mle;
            double f0_4 = (tr4 > 0.0 && c.b4_n_edge_obs <= mu4_s)
                ? min_pois_gauss_bg(c.b4_n_edge_obs, 0.0, mu4_s, sig4_u)
                : 0.0;
            for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                double qraw = profile_deviance_linear_vec_point(
                    b4_h + static_cast<double>(k) * de, c.b4_n_edge_obs, mu4_s, sig4_u, tr4, c.b4_sigma_ln_transfer
                );
                q4_p[k] = m::dmax(0.0, qraw - f0_4);
                q4_u[k] = (k == 0) ? 0.0 : m::dmax(0.0, qraw);
            }
        } else {
            for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                q4_p[k] = q4_u[k] = (k == 0) ? 0.0 : 1e30;
            }
        }

        // B5 on 17 knots -> linear interp onto e_grid
        if (c.b5_enabled) {
            double mu5_sh = sqrt_cn * m_b5.sig5_sy * tn;
            double qk5_p[kNB5Knots], qk5_u[kNB5Knots], nek5[kNB5Knots];
            for (tbl::i32 ki = 0; ki < kNB5Knots; ++ki) {
                double kv = b5_knot_hi * (static_cast<double>(ki) / static_cast<double>(kNB5Knots - 1));
                DoublePair qnp = m_b5.profile_deviance(m_b5.B_hat + kv, false, mu5_sh, sig5_u, kCl90);
                DoublePair qnu = m_b5.profile_deviance(m_b5.B_hat + kv, true, mu5_sh, sig5_u, kCl90);
                qk5_p[ki] = qnp.first;
                nek5[ki] = qnp.second;
                qk5_u[ki] = qnu.first;
            }
            for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                double ev = static_cast<double>(k) * de;
                double ext_pen = (ev > b5_knot_hi) ? (1e3 * (ev - b5_knot_hi)) : 0.0;
                q5_p[k] = interp_uniform_17(ev, b5_knot_hi, qk5_p) + ext_pen;
                q5_u[k] = (k == 0) ? 0.0 : (interp_uniform_17(ev, b5_knot_hi, qk5_u) + ext_pen);
                ne5[k] = interp_uniform_17(ev, b5_knot_hi, nek5);
            }
        } else {
            for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                q5_p[k] = q5_u[k] = (k == 0) ? 0.0 : 1e30;
                ne5[k] = 0.0;
            }
        }

        // Convolve (B4, B5)
        for (tbl::i32 ci = 0; ci < 3; ++ci) {
            double cl = cl_eval_val(ci);
            double r4_a[kNGridJoint], qc4_a[kNGridJoint], r5_a[kNGridJoint], qc5_a[kNGridJoint];
            double last_ne5 = -1.0, last_qc5 = 0.0;
            for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                qc4_a[k] = qc4_val[ci];
                r4_a[k] = q4_p[k] / qc4_val[ci];
                double qc5k = qc5_const[ci];
                if (!b5_const_neff) {
                    if (ne5[k] != last_ne5) {
                        last_ne5 = ne5[k];
                        last_qc5 = q_garwood_critical(ne5[k], cl);
                    }
                    qc5k = last_qc5;
                }
                qc5_a[k] = qc5k;
                r5_a[k] = q5_p[k] / qc5k;
            }
            min_plus_convolve_pair_cpu(r4_a, qc4_a, r5_a, qc5_a, kNGridJoint, r45_p[ci], qc45_p[ci]);
            if (ci < 2) {
                for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                    r4_a[k] = q4_u[k] / qc4_val[ci];
                    r5_a[k] = q5_u[k] / qc5_a[k];
                }
                min_plus_convolve_pair_cpu(r4_a, qc4_a, r5_a, qc5_a, kNGridJoint, r45_u[ci], qc45_u[ci]);
            }
        }

        double mu2_s = m::dmax(0.0, mu_g2 + sqrt_cn * sig_sy2 * tn);
        double mu1_s = m::dmax(0.0, mu_g1 + sqrt_cn * sig_sy1 * tn);

        for (tbl::i32 itt = tt_start; itt < tt_end; ++itt) {
            double tt = tt_val(itt);
            double T2_s = c.b3_2h_transfer * m::expd(sqrt_ct * c.b3_2h_sigma_ln_transfer * tt);
            double T1_s = c.b3_1h_transfer * m::expd(sqrt_ct * c.b3_1h_sigma_ln_transfer * tt);

            if (c.b3_2h_enabled) {
                double b3_2_hat = m::dmax(0.0, (c.b3_2h_n_cr_obs - mu2_s - out.B1_CR) * T2_s);
                double q0 = profile_deviance_linear_vec_point(
                    b3_2_hat, c.b3_2h_n_cr_obs, mu2_s + out.B1_CR, sig2_u, T2_s, sigT2_u
                );
                for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                    double qraw = profile_deviance_linear_vec_point(
                        b3_2_hat + static_cast<double>(k) * de, c.b3_2h_n_cr_obs, mu2_s + out.B1_CR, sig2_u, T2_s, sigT2_u
                    );
                    qb32_p[k] = m::dmax(0.0, qraw - q0);
                    qb32_u[k] = (k == 0) ? 0.0 : m::dmax(0.0, qraw);
                }
            } else {
                for (tbl::i32 k = 0; k < kNGridJoint; ++k) qb32_p[k] = qb32_u[k] = (k == 0) ? 0.0 : 1e30;
            }

            if (c.b3_1h_enabled) {
                double b3_1_hat = m::dmax(0.0, (c.b3_1h_n_cr_obs - mu1_s - out.B2_CR) * T1_s);
                double q0 = profile_deviance_linear_vec_point(
                    b3_1_hat, c.b3_1h_n_cr_obs, mu1_s + out.B2_CR, sig1_u, T1_s, sigT1_u
                );
                for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                    double qraw = profile_deviance_linear_vec_point(
                        b3_1_hat + static_cast<double>(k) * de, c.b3_1h_n_cr_obs, mu1_s + out.B2_CR, sig1_u, T1_s, sigT1_u
                    );
                    qb31_p[k] = m::dmax(0.0, qraw - q0);
                    qb31_u[k] = (k == 0) ? 0.0 : m::dmax(0.0, qraw);
                }
            } else {
                for (tbl::i32 k = 0; k < kNGridJoint; ++k) qb31_p[k] = qb31_u[k] = (k == 0) ? 0.0 : 1e30;
            }

            double pen_th = tn * tn + tt * tt;

            for (tbl::i32 ci = 0; ci < 3; ++ci) {
                double cl = cl_eval_val(ci);
                double r2h[kNGridJoint], qc2h[kNGridJoint];
                double r1h[kNGridJoint], qc1h[kNGridJoint];
                double r12[kNGridJoint], qc12[kNGridJoint];
                double rall[kNGridJoint], qcall[kNGridJoint];

                eval_convolve_block_norm_cpu(
                    c.b1_enabled != 0, c.b3_2h_enabled != 0,
                    pre_q_b1, pre_qc_b1[ci], qb32_p, qc32[ci], cl, kNGridJoint, r2h, qc2h
                );
                eval_convolve_block_norm_cpu(
                    c.b2_enabled != 0, c.b3_1h_enabled != 0,
                    pre_q_b2, pre_qc_b2[ci], qb31_p, qc31[ci], cl, kNGridJoint, r1h, qc1h
                );
                min_plus_convolve_pair_cpu(r2h, qc2h, r1h, qc1h, kNGridJoint, r12, qc12);
                min_plus_convolve_pair_cpu(r12, qc12, r45_p[ci], qc45_p[ci], kNGridJoint, rall, qcall);
                for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                    double rtot = rall[k] + pen_th / m::dmax(qcall[k], 1e-12);
                    if (rtot < best_r_prof[ci][k]) best_r_prof[ci][k] = rtot;
                }

                if (ci < 2) {
                    eval_convolve_block_norm_cpu(
                        c.b1_enabled != 0, c.b3_2h_enabled != 0,
                        pre_q_b1, pre_qc_b1[ci], qb32_u, qc32[ci], cl, kNGridJoint, r2h, qc2h
                    );
                    eval_convolve_block_norm_cpu(
                        c.b2_enabled != 0, c.b3_1h_enabled != 0,
                        pre_q_b2, pre_qc_b2[ci], qb31_u, qc31[ci], cl, kNGridJoint, r1h, qc1h
                    );
                    min_plus_convolve_pair_cpu(r2h, qc2h, r1h, qc1h, kNGridJoint, r12, qc12);
                    min_plus_convolve_pair_cpu(r12, qc12, r45_u[ci], qc45_u[ci], kNGridJoint, rall, qcall);
                    for (tbl::i32 k = 0; k < kNGridJoint; ++k) {
                        double rtot = rall[k] + pen_th / m::dmax(qcall[k], 1e-12);
                        if (rtot < best_r_unc[ci][k]) best_r_unc[ci][k] = rtot;
                    }
                }
            }
        }
    }

    // Finalize unit crossings + max(comp_UL) + CLs bump
    double max_ul90 = m::max6(out.B1.UL90, out.B2.UL90, out.B3_2hit.UL90, out.B3_1hit.UL90, out.B4.UL90, out.B5.UL90);
    double max_ul95 = m::max6(out.B1.UL95, out.B2.UL95, out.B3_2hit.UL95, out.B3_1hit.UL95, out.B4.UL95, out.B5.UL95);
    double max_gar90 = m::max6(out.B1.garwood_UL90, out.B2.garwood_UL90, out.B3_2hit.garwood_UL90,
                               out.B3_1hit.garwood_UL90, out.B4.garwood_UL90, out.B5.garwood_UL90);
    double max_gar95 = m::max6(out.B1.garwood_UL95, out.B2.garwood_UL95, out.B3_2hit.garwood_UL95,
                               out.B3_1hit.garwood_UL95, out.B4.garwood_UL95, out.B5.garwood_UL95);
    double max_cls90 = m::max6(out.B1.CLs_UL90, out.B2.CLs_UL90, out.B3_2hit.CLs_UL90,
                               out.B3_1hit.CLs_UL90, out.B4.CLs_UL90, out.B5.CLs_UL90);
    double max_cls95 = m::max6(out.B1.CLs_UL95, out.B2.CLs_UL95, out.B3_2hit.CLs_UL95,
                               out.B3_1hit.CLs_UL95, out.B4.CLs_UL95, out.B5.CLs_UL95);

    out.B_tot_UL90 = m::dmax(interp_unit_crossing(e_max_tot, kNGridJoint, best_r_prof[0], out.B_tot_central), max_ul90);
    out.B_tot_UL95 = m::dmax(interp_unit_crossing(e_max_tot, kNGridJoint, best_r_prof[1], out.B_tot_central), max_ul95);
    out.B_tot_garwood_UL90 = m::dmax(interp_unit_crossing(e_max_tot, kNGridJoint, best_r_unc[0], out.B_tot_central), max_gar90);
    out.B_tot_garwood_UL95 = m::dmax(interp_unit_crossing(e_max_tot, kNGridJoint, best_r_unc[1], out.B_tot_central), max_gar95);
    double ul68 = interp_unit_crossing(e_max_tot, kNGridJoint, best_r_prof[2], out.B_tot_central);
    out.B_tot_err_sym = m::dmax(0.0, ul68 - out.B_tot_central);

    double bump90 = m::sqrtd(
        m::sq_pos(out.B1.CLs_UL90 - out.B1.UL90) + m::sq_pos(out.B2.CLs_UL90 - out.B2.UL90) +
        m::sq_pos(out.B3_2hit.CLs_UL90 - out.B3_2hit.UL90) + m::sq_pos(out.B3_1hit.CLs_UL90 - out.B3_1hit.UL90) +
        m::sq_pos(out.B4.CLs_UL90 - out.B4.UL90) + m::sq_pos(out.B5.CLs_UL90 - out.B5.UL90)
    );
    double bump95 = m::sqrtd(
        m::sq_pos(out.B1.CLs_UL95 - out.B1.UL95) + m::sq_pos(out.B2.CLs_UL95 - out.B2.UL95) +
        m::sq_pos(out.B3_2hit.CLs_UL95 - out.B3_2hit.UL95) + m::sq_pos(out.B3_1hit.CLs_UL95 - out.B3_1hit.UL95) +
        m::sq_pos(out.B4.CLs_UL95 - out.B4.UL95) + m::sq_pos(out.B5.CLs_UL95 - out.B5.UL95)
    );
    out.B_tot_CLs_UL90 = m::dmax(out.B_tot_UL90 + bump90, max_cls90);
    out.B_tot_CLs_UL95 = m::dmax(out.B_tot_UL95 + bump95, max_cls95);
}

#endif // !__CUDACC_RTC__

// ----------------------------------------------------------------------------
// 11. CUDA / CuPy RawModule Kernels (2 Launches Total, ~8 KB __shared__/block!)
// ----------------------------------------------------------------------------

#ifdef __CUDACC__

__device__ __noinline__ DoublePair min_plus_convolve_shared_128(
    tbl::i32 k, tbl::i32 n_g,
    const double* s_r1, const double* s_qc1,
    const double* s_r2, const double* s_qc2
) {
    DoublePair res{0.0, 1.0};
    __syncthreads();
    if (k < n_g) {
        double best_r = 1e35;
        tbl::i32 i_opt = 0;
        for (tbl::i32 i = 0; i <= k; ++i) {
            double s = s_r1[i] + s_r2[k - i];
            if (s < best_r) {
                best_r = s;
                i_opt = i;
            }
        }
        res.first = best_r;
        if (k == 0) {
            res.second = m::dmax(s_qc1[0], s_qc2[0]);
        } else {
            tbl::i32 j_opt = k - i_opt;
            double w1 = static_cast<double>(i_opt) / static_cast<double>(k);
            res.second = w1 * s_qc1[i_opt] + (1.0 - w1) * s_qc2[j_opt];
        }
    }
    __syncthreads();
    return res;
}

__device__ __noinline__ DoublePair convolve_block_norm_shared_128(
    tbl::i32 k, tbl::i32 n_g,
    bool stoch_en, bool b3_en,
    double q_st_k, double qc_st_k,
    double q_b3_k, double qc3,
    double cl,
    double* s_r1, double* s_qc1,
    double* s_r2, double* s_qc2
) {
    if (!stoch_en && !b3_en) {
        if (k < n_g) {
            return {(k == 0) ? 0.0 : 1e30, q_garwood_critical(0.0, cl)};
        }
        return {0.0, 1.0};
    }
    if (!stoch_en) {
        if (k < n_g) {
            return {q_b3_k / qc3, qc3};
        }
        return {0.0, 1.0};
    }
    if (!b3_en) {
        if (k < n_g) {
            return {q_st_k / qc_st_k, qc_st_k};
        }
        return {0.0, 1.0};
    }
    if (k < n_g) {
        s_r1[k] = q_st_k / qc_st_k;
        s_qc1[k] = qc_st_k;
        s_r2[k] = q_b3_k / qc3;
        s_qc2[k] = qc3;
    }
    return min_plus_convolve_shared_128(k, n_g, s_r1, s_qc1, s_r2, s_qc2);
}

__device__ __noinline__ void eval_topo_block_shared_128(
    tbl::i32 k,
    const ProductModel& m_st, bool st_en, bool b3_en,
    bool st_const_neff, double qc_st90_const, double qc_st95_const,
    double qc3_90, double qc3_95,
    double n_cr_o, double mu_gn, double s_mc, double s_sy, double tr, double s_tr,
    const CompResultPod& st_r, const CompResultPod& b3_r,
    double* s_r1, double* s_qc1, double* s_r2, double* s_qc2, double& s_q0_tmp,
    double& cent_dst, double& ul90_dst, double& ul95_dst
) {
    if (!st_en && !b3_en) {
        if (k == 0) { cent_dst = ul90_dst = ul95_dst = 0.0; }
        return;
    }
    double b_st_hat = st_en ? m_st.B_hat : 0.0;
    double b_st_cr = st_en ? m_st.B_cr_hat : 0.0;
    double b3_hat = b3_en ? b3_r.central_mle : 0.0;
    double b_hat = b_st_hat + b3_hat;
    double e_max = m::dmax((st_r.UL95 - b_st_hat) + (b3_r.UL95 - b3_hat), 1e-4) * 1.35;
    double de = e_max / static_cast<double>(kNGridTopo - 1);
    double sig_b = m::hypotd(s_mc, s_sy);
    double b3_hat_s = b3_en ? m::dmax(0.0, (n_cr_o - mu_gn - b_st_cr) * tr) : 0.0;

    if (k == 0) {
        s_q0_tmp = b3_en
            ? profile_deviance_linear_vec_point(b3_hat_s, n_cr_o, mu_gn + b_st_cr, sig_b, tr, s_tr)
            : 0.0;
    }
    __syncthreads();

    double q_st_k = (k == 0) ? 0.0 : 1e30;
    double qc_st90_k = 1.0, qc_st95_k = 1.0;
    double q_b3_k = (k == 0) ? 0.0 : 1e30;
    if (k < kNGridTopo) {
        double ev = static_cast<double>(k) * de;
        if (st_en) {
            DoublePair qn = m_st.profile_deviance(b_st_hat + ev);
            q_st_k = qn.first;
            qc_st90_k = st_const_neff ? qc_st90_const : q_garwood_critical(qn.second, kCl90);
            qc_st95_k = st_const_neff ? qc_st95_const : q_garwood_critical(qn.second, kCl95);
        }
        if (b3_en) {
            double qraw = profile_deviance_linear_vec_point(
                b3_hat_s + ev, n_cr_o, mu_gn + b_st_cr, sig_b, tr, s_tr
            );
            q_b3_k = m::dmax(0.0, qraw - s_q0_tmp);
        }
    }

    DoublePair p90 = convolve_block_norm_shared_128(
        k, kNGridTopo, st_en, b3_en, q_st_k, qc_st90_k, q_b3_k, qc3_90, kCl90,
        s_r1, s_qc1, s_r2, s_qc2
    );
    DoublePair p95 = convolve_block_norm_shared_128(
        k, kNGridTopo, st_en, b3_en, q_st_k, qc_st95_k, q_b3_k, qc3_95, kCl95,
        s_r1, s_qc1, s_r2, s_qc2
    );

    if (k < kNGridTopo) {
        s_r1[k] = p90.first;
        s_r2[k] = p95.first;
    }
    __syncthreads();
    if (k == 0) {
        cent_dst = b_hat;
        ul90_dst = interp_unit_crossing(e_max, kNGridTopo, s_r1, b_hat);
        ul95_dst = interp_unit_crossing(e_max, kNGridTopo, s_r2, b_hat);
    }
    __syncthreads();
}

#endif // __CUDACC__

} // namespace tbl

#ifdef __CUDACC__

// Kernel 1: Evaluate all 6 individual component limits + q0/p0 (1 thread = 1 case)
extern "C" __global__ void tbl_k_eval_components(
    const tbl::JointBkgCasePod* __restrict__ cases,
    const tbl::B1StratumPod* __restrict__ b1_strata,
    int n_cases,
    int zero_genie,
    tbl::JointBkgSingleModeResultPod* __restrict__ out_results
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_cases) return;

    // Single ProductModel reused sequentially for B1 then B2 (halves per-thread local stack!)
    tbl::ProductModel m_prod;
    tbl::B5Model m_b5;
    tbl::JointBkgSingleModeResultPod res{};
    tbl::eval_components_single_mode(cases[bi], b1_strata, zero_genie != 0, m_prod, m_prod, m_b5, res);
    out_results[bi] = res;
}

// Kernel 2: Evaluate 97-pt topology subtotals + 121-pt (6x7) shared-nuisance joint convolution
// Grid = n_cases, Block = 128 (1 block = 1 case, thread k owns grid point k)
// Total __shared__ memory per block ~ 7.5 KB (<= 12 KB budget; 5-8 blocks/SM on Turing T4!)
extern "C" __global__ void tbl_k_eval_topo_and_joint_conv(
    const tbl::JointBkgCasePod* __restrict__ cases,
    const tbl::B1StratumPod* __restrict__ b1_strata,
    int n_cases,
    int zero_genie,
    tbl::JointBkgSingleModeResultPod* __restrict__ results
) {
    int bi = blockIdx.x;
    if (bi >= n_cases) return;
    tbl::i32 k = static_cast<tbl::i32>(threadIdx.x);
    bool zg = (zero_genie != 0);

    __shared__ tbl::JointBkgCasePod s_c;
    __shared__ tbl::JointBkgSingleModeResultPod s_res;
    __shared__ tbl::ProductModel s_b1;
    __shared__ tbl::ProductModel s_b2;
    __shared__ tbl::B5Model s_b5;

    __shared__ double s_r1[tbl::kNGridJoint];
    __shared__ double s_qc1[tbl::kNGridJoint];
    __shared__ double s_r2[tbl::kNGridJoint];
    __shared__ double s_qc2[tbl::kNGridJoint];
    __shared__ double s_qk5_p[tbl::kNB5Knots];
    __shared__ double s_qk5_u[tbl::kNB5Knots];
    __shared__ double s_nek5[tbl::kNB5Knots];
    __shared__ double s_b32_q0;
    __shared__ double s_b31_q0;
    __shared__ double s_qc32[3];
    __shared__ double s_qc31[3];
    __shared__ double s_qc4[3];
    __shared__ double s_qc5_const[3];
    __shared__ double s_qc_b1_const[3];
    __shared__ double s_qc_b2_const[3];

    if (k == 0) {
        s_c = cases[bi];
        s_res = results[bi];
        s_b1.init_b1(s_c, b1_strata, zg);
        s_b2.init_b2(s_c);
        s_b5.init(s_c, zg);
    }
    __syncthreads();

    bool b5_const_neff = (!s_c.b5_enabled) || (!s_b5.has_direct);
    bool b1_const_neff = (!s_c.b1_enabled) || (s_b1.n_cand <= 1 && !s_b1.has_pop_ge2 && !s_b1.has_cand3);
    bool b2_const_neff = (!s_c.b2_enabled) || (s_b2.n_cand <= 1 && !s_b2.has_pop_ge2 && !s_b2.has_cand3);
    if (k < 3) {
        double cl = tbl::cl_eval_val(k);
        s_qc32[k] = tbl::q_garwood_critical(s_c.b3_2h_enabled ? s_c.b3_2h_n_cr_obs : 0.0, cl);
        s_qc31[k] = tbl::q_garwood_critical(s_c.b3_1h_enabled ? s_c.b3_1h_n_cr_obs : 0.0, cl);
        s_qc4[k] = tbl::q_garwood_critical(s_c.b4_enabled ? s_c.b4_n_edge_obs : 0.0, cl);
        s_qc5_const[k] = b5_const_neff ? tbl::q_garwood_critical(s_c.b5_enabled ? s_b5.neff_acc : 0.0, cl) : 0.0;
        s_qc_b1_const[k] = b1_const_neff ? tbl::q_garwood_critical(s_c.b1_enabled ? s_b1.n_eff_at_mle : 0.0, cl) : 0.0;
        s_qc_b2_const[k] = b2_const_neff ? tbl::q_garwood_critical(s_c.b2_enabled ? s_b2.n_eff_at_mle : 0.0, cl) : 0.0;
    }
    __syncthreads();

    double mu_g2 = zg ? 0.0 : tbl::m::dmax(0.0, s_c.b3_2h_mu_cr_genie);
    double sig_mc2 = zg ? 0.0 : tbl::m::sqrtd(tbl::m::dmax(0.0, s_c.b3_2h_mu_cr_genie_sumw2));
    double sig_sy2 = zg ? 0.0 : (tbl::m::dmax(0.0, s_c.b3_2h_genie_rel_syst) * mu_g2);
    double mu_g1 = zg ? 0.0 : tbl::m::dmax(0.0, s_c.b3_1h_mu_cr_genie);
    double sig_mc1 = zg ? 0.0 : tbl::m::sqrtd(tbl::m::dmax(0.0, s_c.b3_1h_mu_cr_genie_sumw2));
    double sig_sy1 = zg ? 0.0 : (tbl::m::dmax(0.0, s_c.b3_1h_genie_rel_syst) * mu_g1);
    double mu_g4 = zg ? 0.0 : tbl::m::dmax(0.0, s_c.b4_mu_edge_genie);
    double sig_mc4 = zg ? 0.0 : tbl::m::sqrtd(tbl::m::dmax(0.0, s_c.b4_mu_edge_genie_sumw2));
    double sig_sy4 = zg ? 0.0 : (tbl::m::dmax(0.0, s_c.b4_genie_rel_syst) * mu_g4);
    double tr4 = s_c.b4_grazing_sr_za_bound / tbl::m::dmax(s_c.b4_n_edge_denom, 1.0);

    // ------------------------------------------------------------------------
    // Phase A: Topology subtotals (B_2hit, B_1hit) on n_grid = 97 in parallel
    // ------------------------------------------------------------------------
    tbl::eval_topo_block_shared_128(
        k, s_b1, s_c.b1_enabled != 0, s_c.b3_2h_enabled != 0,
        b1_const_neff, s_qc_b1_const[0], s_qc_b1_const[1], s_qc32[0], s_qc32[1],
        s_c.b3_2h_n_cr_obs, mu_g2, sig_mc2, sig_sy2, s_c.b3_2h_transfer, s_c.b3_2h_sigma_ln_transfer,
        s_res.B1, s_res.B3_2hit, s_r1, s_qc1, s_r2, s_qc2, s_b32_q0,
        s_res.B_2hit_central, s_res.B_2hit_UL90, s_res.B_2hit_UL95
    );
    tbl::eval_topo_block_shared_128(
        k, s_b2, s_c.b2_enabled != 0, s_c.b3_1h_enabled != 0,
        b2_const_neff, s_qc_b2_const[0], s_qc_b2_const[1], s_qc31[0], s_qc31[1],
        s_c.b3_1h_n_cr_obs, mu_g1, sig_mc1, sig_sy1, s_c.b3_1h_transfer, s_c.b3_1h_sigma_ln_transfer,
        s_res.B2, s_res.B3_1hit, s_r1, s_qc1, s_r2, s_qc2, s_b32_q0,
        s_res.B_1hit_central, s_res.B_1hit_UL90, s_res.B_1hit_UL95
    );

    // ------------------------------------------------------------------------
    // Phase B: Joint 121-pt (6x7) shared-nuisance convolution
    // ------------------------------------------------------------------------
    bool any_enabled = (s_c.b1_enabled || s_c.b2_enabled || s_c.b3_2h_enabled ||
                        s_c.b3_1h_enabled || s_c.b4_enabled || s_c.b5_enabled);
    double sum_ul95_excess =
        tbl::m::dmax(0.0, s_res.B1.UL95 - s_res.B1.central_mle) +
        tbl::m::dmax(0.0, s_res.B2.UL95 - s_res.B2.central_mle) +
        tbl::m::dmax(0.0, s_res.B3_2hit.UL95 - s_res.B3_2hit.central_mle) +
        tbl::m::dmax(0.0, s_res.B3_1hit.UL95 - s_res.B3_1hit.central_mle) +
        tbl::m::dmax(0.0, s_res.B4.UL95 - s_res.B4.central_mle) +
        tbl::m::dmax(0.0, s_res.B5.UL95 - s_res.B5.central_mle);

    if (!any_enabled || sum_ul95_excess <= 0.0) {
        if (k == 0) {
            s_res.B_tot_UL90 = s_res.B_tot_UL95 = s_res.B_tot_garwood_UL90 = s_res.B_tot_garwood_UL95 = 0.0;
            s_res.B_tot_CLs_UL90 = s_res.B_tot_CLs_UL95 = s_res.B_tot_err_sym = 0.0;
            results[bi] = s_res;
        }
        return;
    }

    double e_max_tot = tbl::m::dmax(sum_ul95_excess * 1.35, 1e-4);
    double de = e_max_tot / static_cast<double>(tbl::kNGridJoint - 1);
    double ev_k = (k < tbl::kNGridJoint) ? (static_cast<double>(k) * de) : 0.0;

    // Precompute B1 and B2 curves in registers (121 threads in parallel!)
    double r_pre_q_b1 = (k == 0) ? 0.0 : 1e30;
    double r_pre_qc_b1[3] = {1.0, 1.0, 1.0};
    double r_pre_q_b2 = (k == 0) ? 0.0 : 1e30;
    double r_pre_qc_b2[3] = {1.0, 1.0, 1.0};
    if (k < tbl::kNGridJoint) {
        if (s_c.b1_enabled) {
            tbl::DoublePair qn = s_b1.profile_deviance(s_b1.B_hat + ev_k);
            r_pre_q_b1 = qn.first;
            if (b1_const_neff) {
                for (tbl::i32 ci = 0; ci < 3; ++ci) r_pre_qc_b1[ci] = s_qc_b1_const[ci];
            } else {
                for (tbl::i32 ci = 0; ci < 3; ++ci) r_pre_qc_b1[ci] = tbl::q_garwood_critical(qn.second, tbl::cl_eval_val(ci));
            }
        }
        if (s_c.b2_enabled) {
            tbl::DoublePair qn = s_b2.profile_deviance(s_b2.B_hat + ev_k);
            r_pre_q_b2 = qn.first;
            if (b2_const_neff) {
                for (tbl::i32 ci = 0; ci < 3; ++ci) r_pre_qc_b2[ci] = s_qc_b2_const[ci];
            } else {
                for (tbl::i32 ci = 0; ci < 3; ++ci) r_pre_qc_b2[ci] = tbl::q_garwood_critical(qn.second, tbl::cl_eval_val(ci));
            }
        }
    }

    double corr_nu_req = zg ? 0.0 : tbl::m::clamp(s_c.genie_corr_frac, 0.0, 1.0);
    double corr_T_req = tbl::m::clamp(s_c.transfer_corr_frac, 0.0, 1.0);
    tbl::i32 n_nu_ch = (s_c.b3_2h_enabled && sig_sy2 > 0.0 ? 1 : 0)
                    + (s_c.b3_1h_enabled && sig_sy1 > 0.0 ? 1 : 0)
                    + (s_c.b4_enabled && sig_sy4 > 0.0 ? 1 : 0)
                    + (s_c.b5_enabled && s_b5.sig5_sy > 0.0 ? 1 : 0);
    tbl::i32 n_T_ch = (s_c.b3_2h_enabled && s_c.b3_2h_sigma_ln_transfer > 0.0 ? 1 : 0)
                   + (s_c.b3_1h_enabled && s_c.b3_1h_sigma_ln_transfer > 0.0 ? 1 : 0);
    bool has_corr_nu = (corr_nu_req > 0.0) && (n_nu_ch >= 2);
    bool has_corr_T = (corr_T_req > 0.0) && (n_T_ch >= 2);
    double corr_nu = has_corr_nu ? corr_nu_req : 0.0;
    double corr_T = has_corr_T ? corr_T_req : 0.0;
    double sqrt_cn = tbl::m::sqrtd(corr_nu);
    double sqrt_un = tbl::m::sqrtd(tbl::m::dmax(0.0, 1.0 - corr_nu));
    double sqrt_ct = tbl::m::sqrtd(corr_T);
    double sqrt_ut = tbl::m::sqrtd(tbl::m::dmax(0.0, 1.0 - corr_T));

    double sig2_u = tbl::m::hypotd(sig_mc2, sqrt_un * sig_sy2);
    double sig1_u = tbl::m::hypotd(sig_mc1, sqrt_un * sig_sy1);
    double sig4_u = tbl::m::hypotd(sig_mc4, sqrt_un * sig_sy4);
    double sig5_u = tbl::m::hypotd(s_b5.sig5_mc, sqrt_un * s_b5.sig5_sy);
    double sigT2_u = sqrt_ut * s_c.b3_2h_sigma_ln_transfer;
    double sigT1_u = sqrt_ut * s_c.b3_1h_sigma_ln_transfer;

    double qc32[3] = {s_qc32[0], s_qc32[1], s_qc32[2]};
    double qc31[3] = {s_qc31[0], s_qc31[1], s_qc31[2]};
    double qc4_val[3] = {s_qc4[0], s_qc4[1], s_qc4[2]};

    double b5_cap = tbl::m::dmax(s_res.B5.UL95 - s_b5.B_hat, 1e-4) * 2.5;
    double b5_knot_hi = tbl::m::dmin(e_max_tot, b5_cap);

    double r_best_prof[3] = {1e30, 1e30, 1e30};
    double r_best_unc[2] = {1e30, 1e30};

    tbl::i32 tn_start = has_corr_nu ? 0 : tbl::kTnZeroIdx;
    tbl::i32 tt_end = has_corr_T ? tbl::kNTt : 1;

    for (tbl::i32 itn = tn_start; itn < tbl::kNTn; ++itn) {
        double tn = tbl::tn_val(itn);

        // Compute 17 B5 knots in parallel using threads 0..16!
        if (s_c.b5_enabled && k < tbl::kNB5Knots) {
            double mu5_sh = sqrt_cn * s_b5.sig5_sy * tn;
            double kv = b5_knot_hi * (static_cast<double>(k) / static_cast<double>(tbl::kNB5Knots - 1));
            tbl::DoublePair qnp = s_b5.profile_deviance(s_b5.B_hat + kv, false, mu5_sh, sig5_u, tbl::kCl90);
            tbl::DoublePair qnu = s_b5.profile_deviance(s_b5.B_hat + kv, true, mu5_sh, sig5_u, tbl::kCl90);
            s_qk5_p[k] = qnp.first;
            s_nek5[k] = qnp.second;
            s_qk5_u[k] = qnu.first;
        }
        __syncthreads();

        // Thread k computes B4[k] and B5[k] in registers
        double q4_p_k = (k == 0) ? 0.0 : 1e30;
        double q4_u_k = (k == 0) ? 0.0 : 1e30;
        double q5_p_k = (k == 0) ? 0.0 : 1e30;
        double q5_u_k = (k == 0) ? 0.0 : 1e30;
        double ne5_k = 0.0;

        if (k < tbl::kNGridJoint) {
            if (s_c.b4_enabled) {
                double mu4_s = tbl::m::dmax(0.0, mu_g4 + sqrt_cn * sig_sy4 * tn);
                double f0_4 = (tr4 > 0.0 && s_c.b4_n_edge_obs <= mu4_s)
                    ? tbl::min_pois_gauss_bg(s_c.b4_n_edge_obs, 0.0, mu4_s, sig4_u)
                    : 0.0;
                double qraw = tbl::profile_deviance_linear_vec_point(
                    s_res.B4.central_mle + ev_k, s_c.b4_n_edge_obs, mu4_s, sig4_u, tr4, s_c.b4_sigma_ln_transfer
                );
                q4_p_k = tbl::m::dmax(0.0, qraw - f0_4);
                q4_u_k = (k == 0) ? 0.0 : tbl::m::dmax(0.0, qraw);
            }
            if (s_c.b5_enabled) {
                double ext_pen = (ev_k > b5_knot_hi) ? (1e3 * (ev_k - b5_knot_hi)) : 0.0;
                q5_p_k = tbl::interp_uniform_17(ev_k, b5_knot_hi, s_qk5_p) + ext_pen;
                q5_u_k = (k == 0) ? 0.0 : (tbl::interp_uniform_17(ev_k, b5_knot_hi, s_qk5_u) + ext_pen);
                ne5_k = tbl::interp_uniform_17(ev_k, b5_knot_hi, s_nek5);
            }
        }

        // Convolve (B4, B5) into registers r_r45_prof[3], r_r45_unc[2]
        double r_r45_p[3], r_qc45_p[3], r_r45_u[2], r_qc45_u[2];
        for (tbl::i32 ci = 0; ci < 3; ++ci) {
            double cl = tbl::cl_eval_val(ci);
            double qc5_k = 1.0;
            if (k < tbl::kNGridJoint) {
                qc5_k = b5_const_neff ? s_qc5_const[ci] : tbl::q_garwood_critical(ne5_k, cl);
            }
            if (k < tbl::kNGridJoint) {
                s_r1[k] = q4_p_k / qc4_val[ci];
                s_qc1[k] = qc4_val[ci];
                s_r2[k] = q5_p_k / qc5_k;
                s_qc2[k] = qc5_k;
            }
            tbl::DoublePair p45p = tbl::min_plus_convolve_shared_128(
                k, tbl::kNGridJoint, s_r1, s_qc1, s_r2, s_qc2
            );
            r_r45_p[ci] = p45p.first;
            r_qc45_p[ci] = p45p.second;
            if (ci < 2) {
                if (k < tbl::kNGridJoint) {
                    s_r1[k] = q4_u_k / qc4_val[ci];
                    s_qc1[k] = qc4_val[ci];
                    s_r2[k] = q5_u_k / qc5_k;
                    s_qc2[k] = qc5_k;
                }
                tbl::DoublePair p45u = tbl::min_plus_convolve_shared_128(
                    k, tbl::kNGridJoint, s_r1, s_qc1, s_r2, s_qc2
                );
                r_r45_u[ci] = p45u.first;
                r_qc45_u[ci] = p45u.second;
            }
        }

        double mu2_s = tbl::m::dmax(0.0, mu_g2 + sqrt_cn * sig_sy2 * tn);
        double mu1_s = tbl::m::dmax(0.0, mu_g1 + sqrt_cn * sig_sy1 * tn);

        for (tbl::i32 itt = 0; itt < tt_end; ++itt) {
            double tt = tbl::tt_val(itt);
            double T2_s = s_c.b3_2h_transfer * tbl::m::expd(sqrt_ct * s_c.b3_2h_sigma_ln_transfer * tt);
            double T1_s = s_c.b3_1h_transfer * tbl::m::expd(sqrt_ct * s_c.b3_1h_sigma_ln_transfer * tt);
            double b3_2_hat = s_c.b3_2h_enabled ? tbl::m::dmax(0.0, (s_c.b3_2h_n_cr_obs - mu2_s - s_res.B1_CR) * T2_s) : 0.0;
            double b3_1_hat = s_c.b3_1h_enabled ? tbl::m::dmax(0.0, (s_c.b3_1h_n_cr_obs - mu1_s - s_res.B2_CR) * T1_s) : 0.0;

            if (k == 0) {
                s_b32_q0 = s_c.b3_2h_enabled
                    ? tbl::profile_deviance_linear_vec_point(b3_2_hat, s_c.b3_2h_n_cr_obs, mu2_s + s_res.B1_CR, sig2_u, T2_s, sigT2_u)
                    : 0.0;
                s_b31_q0 = s_c.b3_1h_enabled
                    ? tbl::profile_deviance_linear_vec_point(b3_1_hat, s_c.b3_1h_n_cr_obs, mu1_s + s_res.B2_CR, sig1_u, T1_s, sigT1_u)
                    : 0.0;
            }
            __syncthreads();

            double qb32_p_k = (k == 0) ? 0.0 : 1e30;
            double qb32_u_k = (k == 0) ? 0.0 : 1e30;
            double qb31_p_k = (k == 0) ? 0.0 : 1e30;
            double qb31_u_k = (k == 0) ? 0.0 : 1e30;
            if (k < tbl::kNGridJoint) {
                if (s_c.b3_2h_enabled) {
                    double qraw = tbl::profile_deviance_linear_vec_point(
                        b3_2_hat + ev_k, s_c.b3_2h_n_cr_obs, mu2_s + s_res.B1_CR, sig2_u, T2_s, sigT2_u
                    );
                    qb32_p_k = tbl::m::dmax(0.0, qraw - s_b32_q0);
                    qb32_u_k = (k == 0) ? 0.0 : tbl::m::dmax(0.0, qraw);
                }
                if (s_c.b3_1h_enabled) {
                    double qraw = tbl::profile_deviance_linear_vec_point(
                        b3_1_hat + ev_k, s_c.b3_1h_n_cr_obs, mu1_s + s_res.B2_CR, sig1_u, T1_s, sigT1_u
                    );
                    qb31_p_k = tbl::m::dmax(0.0, qraw - s_b31_q0);
                    qb31_u_k = (k == 0) ? 0.0 : tbl::m::dmax(0.0, qraw);
                }
            }

            double pen_th = tn * tn + tt * tt;

            for (tbl::i32 ci = 0; ci < 3; ++ci) {
                double cl = tbl::cl_eval_val(ci);

                // Profiled path
                tbl::DoublePair p2h = tbl::convolve_block_norm_shared_128(
                    k, tbl::kNGridJoint, s_c.b1_enabled != 0, s_c.b3_2h_enabled != 0,
                    r_pre_q_b1, r_pre_qc_b1[ci], qb32_p_k, qc32[ci], cl,
                    s_r1, s_qc1, s_r2, s_qc2
                );
                tbl::DoublePair p1h = tbl::convolve_block_norm_shared_128(
                    k, tbl::kNGridJoint, s_c.b2_enabled != 0, s_c.b3_1h_enabled != 0,
                    r_pre_q_b2, r_pre_qc_b2[ci], qb31_p_k, qc31[ci], cl,
                    s_r1, s_qc1, s_r2, s_qc2
                );
                if (k < tbl::kNGridJoint) {
                    s_r1[k] = p2h.first; s_qc1[k] = p2h.second;
                    s_r2[k] = p1h.first; s_qc2[k] = p1h.second;
                }
                tbl::DoublePair p12 = tbl::min_plus_convolve_shared_128(
                    k, tbl::kNGridJoint, s_r1, s_qc1, s_r2, s_qc2
                );
                if (k < tbl::kNGridJoint) {
                    s_r1[k] = p12.first; s_qc1[k] = p12.second;
                    s_r2[k] = r_r45_p[ci]; s_qc2[k] = r_qc45_p[ci];
                }
                tbl::DoublePair pall = tbl::min_plus_convolve_shared_128(
                    k, tbl::kNGridJoint, s_r1, s_qc1, s_r2, s_qc2
                );
                if (k < tbl::kNGridJoint) {
                    double rtot = pall.first + pen_th / tbl::m::dmax(pall.second, 1e-12);
                    if (rtot < r_best_prof[ci]) r_best_prof[ci] = rtot;
                }

                // Unconditional path
                if (ci < 2) {
                    tbl::DoublePair u2h = tbl::convolve_block_norm_shared_128(
                        k, tbl::kNGridJoint, s_c.b1_enabled != 0, s_c.b3_2h_enabled != 0,
                        r_pre_q_b1, r_pre_qc_b1[ci], qb32_u_k, qc32[ci], cl,
                        s_r1, s_qc1, s_r2, s_qc2
                    );
                    tbl::DoublePair u1h = tbl::convolve_block_norm_shared_128(
                        k, tbl::kNGridJoint, s_c.b2_enabled != 0, s_c.b3_1h_enabled != 0,
                        r_pre_q_b2, r_pre_qc_b2[ci], qb31_u_k, qc31[ci], cl,
                        s_r1, s_qc1, s_r2, s_qc2
                    );
                    if (k < tbl::kNGridJoint) {
                        s_r1[k] = u2h.first; s_qc1[k] = u2h.second;
                        s_r2[k] = u1h.first; s_qc2[k] = u1h.second;
                    }
                    tbl::DoublePair u12 = tbl::min_plus_convolve_shared_128(
                        k, tbl::kNGridJoint, s_r1, s_qc1, s_r2, s_qc2
                    );
                    if (k < tbl::kNGridJoint) {
                        s_r1[k] = u12.first; s_qc1[k] = u12.second;
                        s_r2[k] = r_r45_u[ci]; s_qc2[k] = r_qc45_u[ci];
                    }
                    tbl::DoublePair uall = tbl::min_plus_convolve_shared_128(
                        k, tbl::kNGridJoint, s_r1, s_qc1, s_r2, s_qc2
                    );
                    if (k < tbl::kNGridJoint) {
                        double rtot = uall.first + pen_th / tbl::m::dmax(uall.second, 1e-12);
                        if (rtot < r_best_unc[ci]) r_best_unc[ci] = rtot;
                    }
                }
            }
        }
    }

    // Finalize 5 curves via shared memory -> thread 0 computes crossings & writes results[bi]
    double cross_prof[3] = {0.0, 0.0, 0.0};
    double cross_unc[2] = {0.0, 0.0};
    for (tbl::i32 ci = 0; ci < 3; ++ci) {
        if (k < tbl::kNGridJoint) s_r1[k] = r_best_prof[ci];
        __syncthreads();
        if (k == 0) cross_prof[ci] = tbl::interp_unit_crossing(e_max_tot, tbl::kNGridJoint, s_r1, s_res.B_tot_central);
        __syncthreads();
    }
    for (tbl::i32 ci = 0; ci < 2; ++ci) {
        if (k < tbl::kNGridJoint) s_r1[k] = r_best_unc[ci];
        __syncthreads();
        if (k == 0) cross_unc[ci] = tbl::interp_unit_crossing(e_max_tot, tbl::kNGridJoint, s_r1, s_res.B_tot_central);
        __syncthreads();
    }

    if (k == 0) {
        double max_ul90 = tbl::m::max6(s_res.B1.UL90, s_res.B2.UL90, s_res.B3_2hit.UL90, s_res.B3_1hit.UL90, s_res.B4.UL90, s_res.B5.UL90);
        double max_ul95 = tbl::m::max6(s_res.B1.UL95, s_res.B2.UL95, s_res.B3_2hit.UL95, s_res.B3_1hit.UL95, s_res.B4.UL95, s_res.B5.UL95);
        double max_gar90 = tbl::m::max6(s_res.B1.garwood_UL90, s_res.B2.garwood_UL90, s_res.B3_2hit.garwood_UL90,
                                        s_res.B3_1hit.garwood_UL90, s_res.B4.garwood_UL90, s_res.B5.garwood_UL90);
        double max_gar95 = tbl::m::max6(s_res.B1.garwood_UL95, s_res.B2.garwood_UL95, s_res.B3_2hit.garwood_UL95,
                                        s_res.B3_1hit.garwood_UL95, s_res.B4.garwood_UL95, s_res.B5.garwood_UL95);
        double max_cls90 = tbl::m::max6(s_res.B1.CLs_UL90, s_res.B2.CLs_UL90, s_res.B3_2hit.CLs_UL90,
                                        s_res.B3_1hit.CLs_UL90, s_res.B4.CLs_UL90, s_res.B5.CLs_UL90);
        double max_cls95 = tbl::m::max6(s_res.B1.CLs_UL95, s_res.B2.CLs_UL95, s_res.B3_2hit.CLs_UL95,
                                        s_res.B3_1hit.CLs_UL95, s_res.B4.CLs_UL95, s_res.B5.CLs_UL95);

        s_res.B_tot_UL90 = tbl::m::dmax(cross_prof[0], max_ul90);
        s_res.B_tot_UL95 = tbl::m::dmax(cross_prof[1], max_ul95);
        s_res.B_tot_garwood_UL90 = tbl::m::dmax(cross_unc[0], max_gar90);
        s_res.B_tot_garwood_UL95 = tbl::m::dmax(cross_unc[1], max_gar95);
        s_res.B_tot_err_sym = tbl::m::dmax(0.0, cross_prof[2] - s_res.B_tot_central);

        double bump90 = tbl::m::sqrtd(
            tbl::m::sq_pos(s_res.B1.CLs_UL90 - s_res.B1.UL90) + tbl::m::sq_pos(s_res.B2.CLs_UL90 - s_res.B2.UL90) +
            tbl::m::sq_pos(s_res.B3_2hit.CLs_UL90 - s_res.B3_2hit.UL90) + tbl::m::sq_pos(s_res.B3_1hit.CLs_UL90 - s_res.B3_1hit.UL90) +
            tbl::m::sq_pos(s_res.B4.CLs_UL90 - s_res.B4.UL90) + tbl::m::sq_pos(s_res.B5.CLs_UL90 - s_res.B5.UL90)
        );
        double bump95 = tbl::m::sqrtd(
            tbl::m::sq_pos(s_res.B1.CLs_UL95 - s_res.B1.UL95) + tbl::m::sq_pos(s_res.B2.CLs_UL95 - s_res.B2.UL95) +
            tbl::m::sq_pos(s_res.B3_2hit.CLs_UL95 - s_res.B3_2hit.UL95) + tbl::m::sq_pos(s_res.B3_1hit.CLs_UL95 - s_res.B3_1hit.UL95) +
            tbl::m::sq_pos(s_res.B4.CLs_UL95 - s_res.B4.UL95) + tbl::m::sq_pos(s_res.B5.CLs_UL95 - s_res.B5.UL95)
        );
        s_res.B_tot_CLs_UL90 = tbl::m::dmax(s_res.B_tot_UL90 + bump90, max_cls90);
        s_res.B_tot_CLs_UL95 = tbl::m::dmax(s_res.B_tot_UL95 + bump95, max_cls95);

        results[bi] = s_res;
    }
}

// Optional special-function verification kernel for GPU parity tests
extern "C" __global__ void tbl_k_eval_special(
    int op, const double* __restrict__ a_arr, const double* __restrict__ x_arr,
    int n, double* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = a_arr[i];
    double x = x_arr[i];
    if (op == 0) out[i] = tbl::gammainc_p(a, x);
    else if (op == 1) out[i] = tbl::gammaincc_q(a, x);
    else if (op == 2) out[i] = tbl::ndtri(x);
    else if (op == 3) out[i] = tbl::gammaincinv(a, x);
    else if (op == 4) out[i] = tbl::q_garwood_critical(a, x);
    else if (op == 5) out[i] = tbl::poisson_deviance(a, x);
    else if (op == 6) out[i] = tbl::poisson_cdf_rounded(a, x);
    else out[i] = 0.0;
}

#endif // __CUDACC__

#endif // TIMING_BKG_LIKELIHOOD_CORE_HPP
