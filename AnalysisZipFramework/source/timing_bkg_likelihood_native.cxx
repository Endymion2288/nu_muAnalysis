// ============================================================================
// timing_bkg_likelihood_native.cxx
//
// C ABI + OpenMP CPU batch driver for `TimingBkgLikelihoodCore.hpp`.
// Compiled into `libtiming_bkg_likelihood.so` with strict IEEE-754 FP64 flags:
//   -O3 -DNDEBUG -std=c++17 -fPIC -shared -fopenmp -march=x86-64-v3
//   -fno-math-errno -fno-trapping-math
// (NEVER -ffast-math).
// ============================================================================

#include "TimingBkgLikelihoodCore.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

int tbl_api_version(void) {
    return static_cast<int>(tbl::kApiVersion);
}

int tbl_struct_sizes(size_t* case_sz, size_t* stratum_sz, size_t* res_sz) {
    if (case_sz != nullptr) *case_sz = sizeof(tbl::JointBkgCasePod);
    if (stratum_sz != nullptr) *stratum_sz = sizeof(tbl::B1StratumPod);
    if (res_sz != nullptr) *res_sz = sizeof(tbl::JointBkgSingleModeResultPod);
    return 0;
}

int tbl_omp_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int tbl_eval_single_cpu(
    const tbl::JointBkgCasePod* c,
    const tbl::B1StratumPod* b1_strata,
    int zero_genie,
    tbl::JointBkgSingleModeResultPod* out_res
) {
    if (c == nullptr || out_res == nullptr) return -1;
    tbl::eval_joint_single_mode_cpu(*c, b1_strata, zero_genie != 0, *out_res);
    return 0;
}

int tbl_eval_batch_cpu(
    const tbl::JointBkgCasePod* cases,
    const tbl::B1StratumPod* b1_strata,
    int n_cases,
    int zero_genie,
    tbl::JointBkgSingleModeResultPod* out_results
) {
    if (n_cases < 0) return -1;
    if (n_cases == 0) return 0;
    if (cases == nullptr || out_results == nullptr) return -2;

    const bool zg = (zero_genie != 0);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int i = 0; i < n_cases; ++i) {
        tbl::eval_joint_single_mode_cpu(cases[i], b1_strata, zg, out_results[i]);
    }
    return 0;
}

int tbl_eval_special_arrays_cpu(
    int op,
    const double* a_arr,
    const double* x_arr,
    int n,
    double* out
) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    if (x_arr == nullptr || out == nullptr) return -2;
    if (op != 2 && a_arr == nullptr) return -3;

    for (int i = 0; i < n; ++i) {
        const double a = (a_arr != nullptr) ? a_arr[i] : 0.0;
        const double x = x_arr[i];
        switch (op) {
            case 0: out[i] = tbl::gammainc_p(a, x); break;
            case 1: out[i] = tbl::gammaincc_q(a, x); break;
            case 2: out[i] = tbl::ndtri(x); break;
            case 3: out[i] = tbl::gammaincinv(a, x); break;
            case 4: out[i] = tbl::q_garwood_critical(a, x); break;
            case 5: out[i] = tbl::poisson_deviance(a, x); break;
            case 6: out[i] = tbl::poisson_cdf_rounded(a, x); break;
            default: return -4;
        }
    }
    return 0;
}

int tbl_special_selftest(double* out_max_err, int* out_n_checks) {
    double max_err = 0.0;
    int n_checks = 0;

    auto record = [&](double err) {
        ++n_checks;
        if (!std::isfinite(err) || err > max_err) max_err = err;
    };

    // 1. ndtri inversion: 0.5 * erfc(-ndtri(p) / sqrt(2)) == p
    const double p_norm[] = {
        1e-9, 1e-6, 1e-3, 0.02425, 0.1, 0.25, 0.5,
        0.75, 0.8413447460685429, 0.90, 0.95, 0.97575, 0.999, 1.0 - 1e-6, 1.0 - 1e-9
    };
    for (double p : p_norm) {
        double z = tbl::ndtri(p);
        double p_rec = (p >= 0.5)
            ? (1.0 - 0.5 * std::erfc(z * tbl::kSqrt1_2))
            : (0.5 * std::erfc(-z * tbl::kSqrt1_2));
        double scale = (p >= 0.5) ? (1.0 - p) : p;
        record(std::fabs(p_rec - p) / std::fmax(scale, 1e-12));
    }

    // 2. gammainc_p + gammaincc_q == 1 and gammaincinv(a, p) exact inversion across [1, 1e8]
    const double a_vals[] = {1.0, 1.5, 2.0, 5.0, 53.0, 499.0, 500.0, 1001.0, 11605.0, 1.314e6 + 1.0, 1e8 + 1.0};
    const double p_gam[] = {0.01, 0.5, 0.8413447460685429, 0.90, 0.95, 0.999, 0.999999999};
    for (double a : a_vals) {
        for (double p : p_gam) {
            double x = tbl::gammaincinv(a, p);
            double p_eval = tbl::gammainc_p(a, x);
            double q_eval = tbl::gammaincc_q(a, x);
            record(std::fabs((p_eval + q_eval) - 1.0));
            const double fp = std::exp(tbl::log_gamma_pdf(a, x));
            if (p > 0.5) {
                const double q_tgt = 1.0 - p;
                const double scale = std::fmax(q_tgt, 1e-12);
                const double prob_err = std::fabs(q_eval - q_tgt) / scale;
                const double q_ulp = tbl::kDblEps * std::fmax(1.0, x) * fp / scale;
                const double root_err = std::fabs(q_eval - q_tgt) / std::fmax(fp * std::fmax(1.0, x), 1e-300);
                record(root_err);
                record(std::fmax(0.0, prob_err - q_ulp));
            } else {
                const double scale = std::fmax(p, 1e-12);
                const double prob_err = std::fabs(p_eval - p) / scale;
                const double p_ulp = tbl::kDblEps * std::fmax(1.0, x) * fp / scale;
                const double root_err = std::fabs(p_eval - p) / std::fmax(fp * std::fmax(1.0, x), 1e-300);
                record(root_err);
                record(std::fmax(0.0, prob_err - p_ulp));
            }
            if (a == 1.0) {
                double exact = -std::log1p(-p);
                record(std::fabs(x - exact) / std::fmax(1.0, exact));
            }
        }
    }

    // 3. q_garwood_critical(0, cl) == -2 * log(1 - cl) and >= ndtri(cl)^2
    const double cls[] = {tbl::kCl68, tbl::kCl90, tbl::kCl95};
    for (double cl : cls) {
        double q0 = tbl::q_garwood_critical(0.0, cl);
        double exact0 = -2.0 * std::log1p(-cl);
        record(std::fabs(q0 - exact0) / exact0);
        double q_hi = tbl::q_garwood_critical(1e6, cl);
        double z = tbl::ndtri(cl);
        if (q_hi < z * z - 1e-14) record(1.0);
    }

    if (out_max_err != nullptr) *out_max_err = max_err;
    if (out_n_checks != nullptr) *out_n_checks = n_checks;
    return (std::isfinite(max_err) && max_err < 1e-12) ? 0 : 1;
}

} // extern "C"
