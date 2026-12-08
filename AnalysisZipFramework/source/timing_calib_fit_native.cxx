// Stage 222 WP3: Native C++17 + OpenMP core Gaussian fitter & CSR plane builder
// Drop-in exact acceleration for calibrate_scint_timing._weighted_core_gauss
// (weighted 16/50/84% quickselect quantiles, 2-pass +-3.0/+-2.5 sigma clipped
// moments with analytical truncation variance correction, 34-bin histogram,
// and analytic-Jacobian active-set bounded Levenberg-Marquardt 3x3 solver).
//
// Strict IEEE-754 FP64 math; zero external dependencies beyond C++17 STL + OpenMP.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace timing_calib_fit_native {

struct ValWeight {
    double v;
    double w;
};

static inline double median3(double a, double b, double c) {
    if (a < b) {
        if (b < c) return b;
        return (a < c) ? c : a;
    }
    if (a < c) return a;
    return (b < c) ? c : b;
}

// Exact weighted quantile matching numpy.interp(target, np.cumsum(ws), vs)
// where vs is sorted ascending and all weights > 0.
// Uses 3-way Dutch National Flag weighted quickselect in O(n) average time.
// Optionally outputs the final [lt, gt) equal-value partition and its prefix weights
// so callers can narrow subsequent quantile queries.
static double weighted_quantile_3way(
    ValWeight* arr,
    size_t lo,
    size_t hi,
    double prefix_w,
    double prev_max_v,
    double target,
    size_t* out_lt = nullptr,
    size_t* out_gt = nullptr,
    double* out_prefix_lt = nullptr,
    double* out_prefix_gt = nullptr
) {
    while (lo < hi) {
        if (hi - lo == 1) {
            const double val = arr[lo].v;
            const double wt = arr[lo].w;
            if (out_lt) *out_lt = lo;
            if (out_gt) *out_gt = hi;
            if (out_prefix_lt) *out_prefix_lt = prefix_w;
            if (out_prefix_gt) *out_prefix_gt = prefix_w + wt;
            if (lo == 0 || target >= prefix_w + wt) {
                return val;
            }
            double frac = (target - prefix_w) / wt;
            if (frac < 0.0) frac = 0.0;
            if (frac > 1.0) frac = 1.0;
            return prev_max_v + frac * (val - prev_max_v);
        }

        const size_t mid = lo + ((hi - lo) >> 1);
        const double pivot = median3(arr[lo].v, arr[mid].v, arr[hi - 1].v);

        size_t lt = lo;
        size_t i = lo;
        size_t gt = hi;
        double w_lt = 0.0;
        double w_eq = 0.0;

        while (i < gt) {
            const double vi = arr[i].v;
            if (vi < pivot) {
                w_lt += arr[i].w;
                std::swap(arr[lt], arr[i]);
                ++lt;
                ++i;
            } else if (vi > pivot) {
                --gt;
                std::swap(arr[i], arr[gt]);
            } else {
                w_eq += arr[i].w;
                ++i;
            }
        }

        const double cw_lt = prefix_w + w_lt;
        const double cw_eq = cw_lt + w_eq;

        if (lt > lo && target <= cw_lt) {
            hi = lt;
        } else if (target <= cw_eq || gt == hi) {
            if (out_lt) *out_lt = lt;
            if (out_gt) *out_gt = gt;
            if (out_prefix_lt) *out_prefix_lt = cw_lt;
            if (out_prefix_gt) *out_prefix_gt = cw_eq;
            if (lt == 0 || target >= cw_lt + arr[lt].w) {
                return pivot;
            }
            double v_prev = prev_max_v;
            if (lt > lo) {
                v_prev = arr[lo].v;
                for (size_t j = lo + 1; j < lt; ++j) {
                    if (arr[j].v > v_prev) v_prev = arr[j].v;
                }
            }
            double frac = (target - cw_lt) / arr[lt].w;
            if (frac < 0.0) frac = 0.0;
            if (frac > 1.0) frac = 1.0;
            return v_prev + frac * (pivot - v_prev);
        } else {
            prefix_w = cw_eq;
            prev_max_v = pivot;
            lo = gt;
        }
    }
    return prev_max_v;
}

static void weighted_quantiles_16_50_84(
    std::vector<ValWeight>& buf,
    double tot_w,
    double& q16,
    double& q50,
    double& q84
) {
    const size_t n = buf.size();
    const double t16 = 0.15865 * tot_w;
    const double t50 = 0.50 * tot_w;
    const double t84 = 0.84135 * tot_w;

    if (n <= 64) {
        std::sort(buf.begin(), buf.end(), [](const ValWeight& a, const ValWeight& b) {
            return a.v < b.v;
        });
        auto interp_sorted = [&](double target) -> double {
            double cw_prev = 0.0;
            double v_prev = buf[0].v;
            for (size_t i = 0; i < n; ++i) {
                const double cw_cur = cw_prev + buf[i].w;
                if (target <= cw_cur || i + 1 == n) {
                    if (i == 0 || target >= cw_cur) {
                        return buf[i].v;
                    }
                    double frac = (target - cw_prev) / buf[i].w;
                    if (frac < 0.0) frac = 0.0;
                    if (frac > 1.0) frac = 1.0;
                    return v_prev + frac * (buf[i].v - v_prev);
                }
                cw_prev = cw_cur;
                v_prev = buf[i].v;
            }
            return buf[n - 1].v;
        };
        q16 = interp_sorted(t16);
        q50 = interp_sorted(t50);
        q84 = interp_sorted(t84);
        return;
    }

    size_t lt50 = 0;
    size_t gt50 = n;
    double prefix_lt50 = 0.0;
    double prefix_gt50 = tot_w;
    const double neg_inf = -std::numeric_limits<double>::infinity();

    q50 = weighted_quantile_3way(
        buf.data(), 0, n, 0.0, neg_inf, t50,
        &lt50, &gt50, &prefix_lt50, &prefix_gt50
    );

    const double pivot50 = buf[lt50].v;
    const bool q16_in_left = (lt50 > 0 && t16 <= prefix_lt50);
    const bool q84_in_right = (gt50 < n && t84 > prefix_gt50);

    if (q16_in_left) {
        q16 = weighted_quantile_3way(buf.data(), 0, lt50, 0.0, neg_inf, t16);
    }
    if (q84_in_right) {
        q84 = weighted_quantile_3way(buf.data(), gt50, n, prefix_gt50, pivot50, t84);
    }
    if (!q16_in_left) {
        q16 = weighted_quantile_3way(buf.data(), 0, n, 0.0, neg_inf, t16);
    }
    if (!q84_in_right) {
        q84 = weighted_quantile_3way(buf.data(), 0, n, 0.0, neg_inf, t84);
    }
}

static bool solve_spd_small(int d, const double A[3][3], const double b[3], double x[3]) {
    double L[3][3] = {};
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i][j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i][k] * L[j][k];
            }
            if (i == j) {
                if (!(sum > 1e-30) || !std::isfinite(sum)) {
                    return false;
                }
                L[i][j] = std::sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    }

    double y[3] = {};
    for (int i = 0; i < d; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) {
            sum -= L[i][k] * y[k];
        }
        y[i] = sum / L[i][i];
    }

    for (int i = d - 1; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < d; ++k) {
            sum -= L[k][i] * x[k];
        }
        x[i] = sum / L[i][i];
        if (!std::isfinite(x[i])) {
            return false;
        }
    }
    return true;
}

// Analytic-Jacobian active-set bounded Levenberg-Marquardt 3x3 solver for
//   f(x; A, mu, sig) = A * exp(-0.5 * ((x - mu) / sig)^2)
// minimizing 0.5 * sum_i (f(x_i) - y_i)^2 subject to
//   A in [0, 1e14], mu in [lo, hi], sig in [0.04, 3.5].
// Returns true on valid finite convergence and updates mu_io, sig_io.
static bool fit_gauss_bounded_lm(
    const double* x,
    const double* y,
    int m,
    double a_init,
    double lo,
    double hi,
    double& mu_io,
    double& sig_io
) {
    // Match scipy.optimize.curve_fit: raise/skip if p0 lies outside bounds
    if (m < 6 || m > 34 ||
        !std::isfinite(a_init) || !std::isfinite(mu_io) || !std::isfinite(sig_io) ||
        a_init < 0.0 || a_init > 1e14 ||
        mu_io < lo || mu_io > hi ||
        sig_io < 0.04 || sig_io > 3.5) {
        return false;
    }

    double y_scale = 0.0;
    for (int i = 0; i < m; ++i) {
        if (y[i] > y_scale) y_scale = y[i];
    }
    if (!(y_scale > 0.0) || !std::isfinite(y_scale)) {
        return false;
    }

    const double x0 = mu_io;
    double xs[34];
    double ys[34];
    for (int i = 0; i < m; ++i) {
        xs[i] = x[i] - x0;
        ys[i] = y[i] / y_scale;
    }

    const double lb[3] = {0.0, lo - x0, 0.04};
    const double ub[3] = {1e14 / y_scale, hi - x0, 3.5};
    double theta[3] = {a_init / y_scale, 0.0, sig_io};
    for (int j = 0; j < 3; ++j) {
        if (theta[j] < lb[j]) theta[j] = lb[j];
        if (std::isfinite(ub[j]) && theta[j] > ub[j]) theta[j] = ub[j];
    }

    auto eval_cost = [&](const double th[3]) -> double {
        const double A = th[0];
        const double mu_s = th[1];
        const double inv_sig = 1.0 / th[2];
        double cost = 0.0;
        for (int i = 0; i < m; ++i) {
            const double z = (xs[i] - mu_s) * inv_sig;
            const double r = A * std::exp(-0.5 * z * z) - ys[i];
            cost += r * r;
        }
        return 0.5 * cost;
    };

    auto eval_grad_hess = [&](const double th[3], double g[3], double H[3][3]) -> double {
        const double A = th[0];
        const double mu_s = th[1];
        const double inv_sig = 1.0 / th[2];
        g[0] = g[1] = g[2] = 0.0;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) H[r][c] = 0.0;
        }
        double cost = 0.0;
        for (int i = 0; i < m; ++i) {
            const double z = (xs[i] - mu_s) * inv_sig;
            const double e = std::exp(-0.5 * z * z);
            const double f = A * e;
            const double res = f - ys[i];
            cost += res * res;

            const double j0 = e;
            const double f_inv_sig = f * inv_sig;
            const double j1 = f_inv_sig * z;
            const double j2 = j1 * z;

            g[0] += j0 * res;
            g[1] += j1 * res;
            g[2] += j2 * res;

            H[0][0] += j0 * j0;
            H[0][1] += j0 * j1;
            H[0][2] += j0 * j2;
            H[1][1] += j1 * j1;
            H[1][2] += j1 * j2;
            H[2][2] += j2 * j2;
        }
        H[1][0] = H[0][1];
        H[2][0] = H[0][2];
        H[2][1] = H[1][2];
        return 0.5 * cost;
    };

    double g[3];
    double H[3][3];
    double cost = eval_grad_hess(theta, g, H);
    if (!std::isfinite(cost)) {
        return false;
    }

    double lambda = 1e-3;
    double nu = 2.0;
    int nfev = 1;
    constexpr int kMaxOuterIter = 200;
    constexpr int kMaxFev = 1500;

    for (int iter = 0; iter < kMaxOuterIter && nfev < kMaxFev; ++iter) {
        int free_idx[3];
        int n_free = 0;
        double gnorm_proj = 0.0;

        for (int j = 0; j < 3; ++j) {
            const double tol_lo = 1e-14 * std::max(1.0, std::abs(lb[j]));
            const double tol_hi = std::isfinite(ub[j]) ? (1e-14 * std::max(1.0, std::abs(ub[j]))) : 0.0;
            const bool at_lo = (theta[j] <= lb[j] + tol_lo) && (g[j] > 0.0);
            const bool at_hi = std::isfinite(ub[j]) && (theta[j] >= ub[j] - tol_hi) && (g[j] < 0.0);
            if (!at_lo && !at_hi) {
                free_idx[n_free++] = j;
                const double ag = std::abs(g[j]);
                if (ag > gnorm_proj) gnorm_proj = ag;
            }
        }

        if (n_free == 0 || gnorm_proj <= 1e-12) {
            break;
        }

        double diag_scale[3];
        for (int j = 0; j < 3; ++j) {
            diag_scale[j] = std::max(H[j][j], 1e-12);
        }

        bool accepted = false;
        while (nfev < kMaxFev) {
            double A_red[3][3] = {};
            double b_red[3] = {};
            for (int r = 0; r < n_free; ++r) {
                const int jr = free_idx[r];
                b_red[r] = -g[jr];
                for (int c = 0; c < n_free; ++c) {
                    const int jc = free_idx[c];
                    A_red[r][c] = H[jr][jc];
                }
                A_red[r][r] += lambda * diag_scale[jr];
            }

            double delta_red[3] = {};
            bool solved = solve_spd_small(n_free, A_red, b_red, delta_red);
            if (solved) {
                double th_trial[3] = {theta[0], theta[1], theta[2]};
                for (int r = 0; r < n_free; ++r) {
                    const int j = free_idx[r];
                    double v_new = theta[j] + delta_red[r];
                    if (v_new < lb[j]) v_new = lb[j];
                    if (std::isfinite(ub[j]) && v_new > ub[j]) v_new = ub[j];
                    th_trial[j] = v_new;
                }

                double step_norm = 0.0;
                for (int j = 0; j < 3; ++j) {
                    const double s = std::abs(th_trial[j] - theta[j]) / std::max(1.0, std::abs(theta[j]));
                    if (s > step_norm) step_norm = s;
                }

                if (step_norm <= 1e-15) {
                    lambda *= nu;
                    nu = std::min(nu * 2.0, 1e6);
                    if (lambda > 1e14) break;
                    continue;
                }

                const double cost_trial = eval_cost(th_trial);
                ++nfev;

                if (std::isfinite(cost_trial) && cost_trial < cost) {
                    const double dc = cost - cost_trial;
                    // Compute predicted reduction using actual clipped step
                    double d_actual[3] = {
                        th_trial[0] - theta[0],
                        th_trial[1] - theta[1],
                        th_trial[2] - theta[2]
                    };
                    double pred = 0.0;
                    for (int r = 0; r < 3; ++r) {
                        double hd = 0.0;
                        for (int c = 0; c < 3; ++c) hd += H[r][c] * d_actual[c];
                        pred += -d_actual[r] * g[r] - 0.5 * d_actual[r] * hd;
                    }
                    const double rho = (pred > 1e-30) ? (dc / pred) : 1.0;

                    theta[0] = th_trial[0];
                    theta[1] = th_trial[1];
                    theta[2] = th_trial[2];
                    cost = eval_grad_hess(theta, g, H);
                    ++nfev;

                    const double t_fac = 1.0 - std::pow(2.0 * rho - 1.0, 3);
                    lambda = std::max(1e-12, lambda * std::max(1.0 / 3.0, std::min(2.0, t_fac)));
                    nu = 2.0;
                    accepted = true;

                    if (dc <= 1e-14 * (cost + 1e-15) && step_norm <= 1e-11) {
                        iter = kMaxOuterIter;
                    }
                    break;
                }
            }

            lambda *= nu;
            nu = std::min(nu * 2.0, 1e6);
            if (lambda > 1e14) {
                break;
            }
        }

        if (!accepted) {
            break;
        }
    }

    const double mu_fit = std::min(hi, std::max(lo, x0 + theta[1]));
    const double sig_fit = std::min(3.5, std::max(0.04, theta[2]));
    if (!std::isfinite(mu_fit) || !std::isfinite(sig_fit)) {
        return false;
    }
    mu_io = mu_fit;
    sig_io = sig_fit;
    return true;
}

static void core_gauss_from_buffer(
    std::vector<ValWeight>& buf,
    double tot_w,
    double sum_w2,
    double& out_mu,
    double& out_sig,
    double& out_neff
) {
    const size_t n = buf.size();
    if (n < 5 || !(tot_w > 0.0) || !std::isfinite(tot_w)) {
        out_mu = 0.0;
        out_sig = 0.35;
        out_neff = 0.0;
        return;
    }

    double q16 = 0.0;
    double med = 0.0;
    double q84 = 0.0;
    weighted_quantiles_16_50_84(buf, tot_w, q16, med, q84);

    double sig = std::max(0.08, std::min(2.5, 0.5 * (q84 - q16)));
    double mu = med;

    // 2-pass symmetric clipping (+-3.0 sigma, +-2.5 sigma) with analytical
    // Gaussian variance truncation correction matching calibrate_scint_timing.py:931-943
    constexpr double kNSig[2] = {3.0, 2.5};
    constexpr double kTruncFac[2] = {0.9733, 0.9163};

    for (int pass = 0; pass < 2; ++pass) {
        const double half_w = kNSig[pass] * std::max(sig, 0.12);
        size_t n_keep = 0;
        double wsum = 0.0;
        double wv_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::abs(buf[i].v - mu) <= half_w) {
                ++n_keep;
                wsum += buf[i].w;
                wv_sum += buf[i].w * buf[i].v;
            }
        }
        if (n_keep < 5 || !(wsum > 0.0)) {
            break;
        }
        const double mu_new = wv_sum / wsum;
        double wvar_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::abs(buf[i].v - mu) <= half_w) {
                const double dv = buf[i].v - mu_new;
                wvar_sum += buf[i].w * dv * dv;
            }
        }
        const double var = wvar_sum / wsum;
        mu = mu_new;
        sig = std::sqrt(std::max(0.04 * 0.04, var / kTruncFac[pass]));
    }

    // For large samples (>= 150 valid points), 34-bin histogram + bounded LM Gaussian fit
    if (n >= 150) {
        constexpr int kNBins = 34;
        const double lo = mu - 2.6 * sig;
        const double hi = mu + 2.6 * sig;
        if (hi > lo && std::isfinite(lo) && std::isfinite(hi)) {
            const double bw = (hi - lo) / static_cast<double>(kNBins);
            const double inv_bw = 1.0 / bw;
            if (bw > 0.0 && std::isfinite(bw) && std::isfinite(inv_bw)) {
            double edges[kNBins + 1];
            for (int b = 0; b < kNBins; ++b) {
                edges[b] = lo + static_cast<double>(b) * bw;
            }
            edges[kNBins] = hi;

            double hist[kNBins] = {};
            for (size_t i = 0; i < n; ++i) {
                const double v = buf[i].v;
                if (v < lo || v > hi) continue;
                int b = static_cast<int>((v - lo) * inv_bw);
                if (b < 0) b = 0;
                if (b >= kNBins) b = kNBins - 1;
                while (b > 0 && v < edges[b]) --b;
                while (b + 1 < kNBins && v >= edges[b + 1]) ++b;
                hist[b] += buf[i].w;
            }

            double x_pos[kNBins];
            double y_pos[kNBins];
            int n_pos = 0;
            double max_h = 0.0;
            for (int b = 0; b < kNBins; ++b) {
                if (hist[b] > max_h) max_h = hist[b];
                if (hist[b] > 0.0) {
                    x_pos[n_pos] = 0.5 * (edges[b] + edges[b + 1]);
                    y_pos[n_pos] = hist[b];
                    ++n_pos;
                }
            }
            if (n_pos >= 6) {
                double mu_fit = mu;
                double sig_fit = sig;
                if (fit_gauss_bounded_lm(x_pos, y_pos, n_pos, max_h, lo, hi, mu_fit, sig_fit)) {
                    mu = mu_fit;
                    sig = sig_fit;
                }
            }
            }
        }
    }

    out_mu = mu;
    out_sig = sig;
    out_neff = (tot_w * tot_w) / std::max(1e-12, sum_w2);
}

static double exact_median_inplace(std::vector<double>& a) {
    const size_t m = a.size();
    if (m == 0) return std::numeric_limits<double>::quiet_NaN();
    for (size_t i = 0; i < m; ++i) {
        if (std::isnan(a[i])) return std::numeric_limits<double>::quiet_NaN();
    }
    const size_t mid = m >> 1;
    std::nth_element(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(mid), a.end());
    const double hi_mid = a[mid];
    if ((m & 1u) != 0u) {
        return hi_mid;
    }
    double lo_mid = a[0];
    for (size_t i = 1; i < mid; ++i) {
        if (a[i] > lo_mid) lo_mid = a[i];
    }
    return 0.5 * (lo_mid + hi_mid);
}

}  // namespace timing_calib_fit_native

extern "C" {

int timing_calib_fit_openmp_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void timing_weighted_core_gauss_single(
    const double* vals,
    const double* weights,
    int64_t n,
    double* out_mu,
    double* out_sig,
    double* out_neff
) {
    if (!vals || !weights || n < 5 || !out_mu || !out_sig || !out_neff) {
        if (out_mu) *out_mu = 0.0;
        if (out_sig) *out_sig = 0.35;
        if (out_neff) *out_neff = 0.0;
        return;
    }
    std::vector<timing_calib_fit_native::ValWeight> buf;
    buf.reserve(static_cast<size_t>(n));
    double tot_w = 0.0;
    double sum_w2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double v = vals[i];
        const double w = weights[i];
        if (std::isfinite(v) && std::isfinite(w) && w > 0.0) {
            buf.push_back({v, w});
            tot_w += w;
            sum_w2 += w * w;
        }
    }
    timing_calib_fit_native::core_gauss_from_buffer(
        buf, tot_w, sum_w2, *out_mu, *out_sig, *out_neff
    );
}

// Stable O(N) counting-sort CSR index builder for one plane.
// Given n_in event indices idx_in[0..n_in-1] with cell IDs cells_in[0..n_in-1] in [0, n_cells),
// populates csr_offsets[0..n_cells] and csr_order[0..csr_offsets[n_cells]-1],
// preserving exact ascending order of idx_in within every cell (bit-identical to mergesort).
void timing_build_plane_csr(
    const int32_t* idx_in,
    const int32_t* cells_in,
    int64_t n_in,
    int32_t n_cells,
    int32_t* csr_order,
    int64_t* csr_offsets
) {
    if (!csr_offsets || n_cells <= 0) {
        return;
    }
    std::vector<int64_t> counts(static_cast<size_t>(n_cells), 0);
    if (idx_in && cells_in && n_in > 0) {
        for (int64_t i = 0; i < n_in; ++i) {
            const int32_t c = cells_in[i];
            if (c >= 0 && c < n_cells) {
                ++counts[static_cast<size_t>(c)];
            }
        }
    }
    csr_offsets[0] = 0;
    for (int32_t c = 0; c < n_cells; ++c) {
        csr_offsets[c + 1] = csr_offsets[c] + counts[static_cast<size_t>(c)];
    }
    if (!csr_order || !idx_in || !cells_in || n_in <= 0) {
        return;
    }
    std::vector<int64_t> cursor(static_cast<size_t>(n_cells));
    for (int32_t c = 0; c < n_cells; ++c) {
        cursor[static_cast<size_t>(c)] = csr_offsets[c];
    }
    for (int64_t i = 0; i < n_in; ++i) {
        const int32_t c = cells_in[i];
        if (c >= 0 && c < n_cells) {
            csr_order[cursor[static_cast<size_t>(c)]++] = idx_in[i];
        }
    }
}

// OpenMP batch fitter across all n_cells cells of a channel using a static CSR index.
// Strictly honors OMP_NUM_THREADS (never overrides thread count).
void timing_weighted_core_gauss_csr_batch(
    const double* vals,
    const double* weights,
    const uint8_t* sel_mask,
    const int32_t* csr_order,
    const int64_t* csr_offsets,
    int32_t n_cells,
    int32_t min_hits,
    const double* aux1,
    const double* aux2,
    double* out_mu,
    double* out_sig,
    double* out_neff,
    int64_t* out_counts,
    double* out_med_aux1,
    double* out_med_aux2
) {
    if (!vals || !weights || !csr_offsets || n_cells <= 0 ||
        !out_mu || !out_sig || !out_neff || !out_counts) {
        return;
    }
    if (csr_offsets[n_cells] > 0 && !csr_order) {
        return;
    }

    const bool use_aux1 = (aux1 != nullptr) && (out_med_aux1 != nullptr);
    const bool use_aux2 = (aux2 != nullptr) && (out_med_aux2 != nullptr);
    const double qnan = std::numeric_limits<double>::quiet_NaN();

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<timing_calib_fit_native::ValWeight> buf;
        std::vector<double> aux1_buf;
        std::vector<double> aux2_buf;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int32_t c = 0; c < n_cells; ++c) {
            const int64_t pos_beg = csr_offsets[c];
            const int64_t pos_end = csr_offsets[c + 1];
            const int64_t span = (pos_end > pos_beg) ? (pos_end - pos_beg) : 0;

            out_mu[c] = 0.0;
            out_sig[c] = 0.35;
            out_neff[c] = 0.0;
            if (use_aux1) out_med_aux1[c] = qnan;
            if (use_aux2) out_med_aux2[c] = qnan;

            if (span <= 0) {
                out_counts[c] = 0;
                continue;
            }

            if (span < static_cast<int64_t>(min_hits)) {
                int64_t cnt = 0;
                if (sel_mask) {
                    for (int64_t p = pos_beg; p < pos_end; ++p) {
                        cnt += (sel_mask[csr_order[p]] != 0) ? 1 : 0;
                    }
                } else {
                    cnt = span;
                }
                out_counts[c] = cnt;
                continue;
            }

            buf.clear();
            if (buf.capacity() < static_cast<size_t>(span)) {
                buf.reserve(static_cast<size_t>(span));
            }
            if (use_aux1) {
                aux1_buf.clear();
                if (aux1_buf.capacity() < static_cast<size_t>(span)) {
                    aux1_buf.reserve(static_cast<size_t>(span));
                }
            }
            if (use_aux2) {
                aux2_buf.clear();
                if (aux2_buf.capacity() < static_cast<size_t>(span)) {
                    aux2_buf.reserve(static_cast<size_t>(span));
                }
            }

            int64_t sel_cnt = 0;
            double tot_w = 0.0;
            double sum_w2 = 0.0;

            for (int64_t p = pos_beg; p < pos_end; ++p) {
                const int32_t idx = csr_order[p];
                if (sel_mask && sel_mask[idx] == 0) {
                    continue;
                }
                ++sel_cnt;
                const double v = vals[idx];
                const double w = weights[idx];
                if (std::isfinite(v) && std::isfinite(w) && w > 0.0) {
                    buf.push_back({v, w});
                    tot_w += w;
                    sum_w2 += w * w;
                }
                if (use_aux1) aux1_buf.push_back(aux1[idx]);
                if (use_aux2) aux2_buf.push_back(aux2[idx]);
            }

            out_counts[c] = sel_cnt;
            if (sel_cnt < static_cast<int64_t>(min_hits)) {
                continue;
            }

            timing_calib_fit_native::core_gauss_from_buffer(
                buf, tot_w, sum_w2, out_mu[c], out_sig[c], out_neff[c]
            );
            if (use_aux1) {
                out_med_aux1[c] = timing_calib_fit_native::exact_median_inplace(aux1_buf);
            }
            if (use_aux2) {
                out_med_aux2[c] = timing_calib_fit_native::exact_median_inplace(aux2_buf);
            }
        }
    }
}

}  // extern "C"
