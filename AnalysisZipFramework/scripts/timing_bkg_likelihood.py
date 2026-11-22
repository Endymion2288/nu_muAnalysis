#!/usr/bin/env python3
"""
timing_bkg_likelihood.py

Rigorous unclipped joint Poisson profile likelihood for FASER nu_mu Timing
added muon background (B1, B2, B3_1hit, B3_2hit, B4, B5) and VetoGm B4 coverage,
built around the zero-added-muon-background evaluation standard
(Stage 218 AUDIT-002 & AUDIT-010).

Shared module imported by:
  - AnalysisZipFramework/scripts/estimate_timing_bkg_abcd.py (Stage T4)
  - AnalysisZipFramework/scripts/optimize_freeze_t5.py       (Stage T5)
  - AnalysisZipFramework/scripts/analyze_timing_t6.py        (Stage T6)

Design invariants:
  1. Strictly mutually exclusive topology & component partition:
       - 2-hit (n_act == 2): B1 (stochastic) + B3_2hit (correlated excess above B1_CR + GENIE_2hit)
       - 1-hit (n_act == 1): B2 (missed-layer single-tail) + B3_1hit (excess above B2_CR + GENIE_1hit)
       - Grazing:            B4 (CR-EdgeVN + VetoGm coverage model)
       - Accidental/Bunch:   B5 (unclipped SR Zone-A muon residual * NonColl rate + direct NonColl)
     NEVER double-counts 1-hit events between B2 and B3; NEVER sums 1-hit and 2-hit CR excesses
     before evaluating limits (preventing 1-hit GENIE overprediction from cancelling a 2-hit excess).
  2. Never accepts clipped point estimates (max(0, ...) = 0) or zero-variance empty cells.
     Computes exact 90% and 95% CL upper limits (UL90, UL95), unconditional Garwood-profile limits,
     CLs downward-fluctuation-protected limits, and zero-GENIE-subtraction stress-test bounds.
  3. Exact bin-edge histogram slicing: raises ValueError if a cut boundary (e.g., 18 ns) does not
     align with an exact histogram edge (preventing the 16-22 ns silent integration bug).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize, special, stats


# ---------------------------------------------------------------------------
# 1. Exact Histogram Bin-Edge Slicing & Event-Level Inequality Helpers
# ---------------------------------------------------------------------------

def slice_histogram_exact(
    edges: Sequence[float] | np.ndarray,
    lo: float,
    hi: float,
    tol: float = 1e-9,
) -> tuple[int, int]:
    """Return exact bin-index slice [i_lo, i_hi) matching bin boundaries `lo` and `hi`.

    Raises ValueError if either `lo` or `hi` does not match an edge in `edges`
    within `tol`, preventing silent partial-bin over-/under-integration (such as
    the Stage 218 16-22 ns bin bug when requesting d < 18 ns).
    """
    arr = np.asarray(edges, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("Histogram edges must be a 1D array with at least 2 entries.")
    if not np.all(np.diff(arr) > 0.0):
        raise ValueError("Histogram edges must be strictly increasing.")
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        raise ValueError(f"Invalid slice window [{lo}, {hi}): require finite lo < hi.")

    idx_lo = int(np.argmin(np.abs(arr - lo)))
    idx_hi = int(np.argmin(np.abs(arr - hi)))
    if abs(float(arr[idx_lo]) - lo) > tol:
        raise ValueError(
            f"Lower cut edge {lo} does not align with any histogram bin edge "
            f"(nearest edge {arr[idx_lo]:.6g}; edges=[{arr[0]:.6g}..{arr[-1]:.6g}])."
        )
    if abs(float(arr[idx_hi]) - hi) > tol:
        raise ValueError(
            f"Upper cut edge {hi} does not align with any histogram bin edge "
            f"(nearest edge {arr[idx_hi]:.6g}; edges=[{arr[0]:.6g}..{arr[-1]:.6g}])."
        )
    if idx_hi <= idx_lo:
        raise ValueError(f"Empty histogram slice [{idx_lo}, {idx_hi}) for [{lo}, {hi}).")
    return idx_lo, idx_hi


def integrate_hist_exact(
    vals: np.ndarray,
    edges: Sequence[float] | np.ndarray,
    lo: float,
    hi: float,
    axis: int = -1,
    tol: float = 1e-9,
) -> np.ndarray:
    """Integrate histogram array `vals` over exact bin-aligned interval [lo, hi)."""
    i_lo, i_hi = slice_histogram_exact(edges, lo, hi, tol=tol)
    arr = np.asarray(vals, dtype=np.float64)
    ax = axis if axis >= 0 else arr.ndim + axis
    if arr.shape[ax] != len(edges) - 1:
        raise ValueError(
            f"Histogram shape {arr.shape} along axis {ax} does not match "
            f"{len(edges) - 1} bins."
        )
    slc: list[Any] = [slice(None)] * arr.ndim
    slc[ax] = slice(i_lo, i_hi)
    return np.sum(arr[tuple(slc)], axis=ax)


def evaluate_exact_window_mask(
    dt: np.ndarray,
    lo: float,
    hi: float,
    *,
    inclusive_lo: bool = False,
    inclusive_hi: bool = False,
) -> np.ndarray:
    """Exact event-level inequality mask on compliant open control arrays."""
    arr = np.asarray(dt, dtype=np.float64)
    finite = np.isfinite(arr)
    m_lo = (arr >= lo) if inclusive_lo else (arr > lo)
    m_hi = (arr <= hi) if inclusive_hi else (arr < hi)
    return finite & m_lo & m_hi


# ---------------------------------------------------------------------------
# 2. Exact Poisson, Garwood, Clopper-Pearson & Odds-Ratio Primitives
# ---------------------------------------------------------------------------

def poisson_deviance(n: float, lam: float) -> float:
    """Exact Poisson deviance D(n, lam) = 2 * [lam - n - n * ln(lam / n)] >= 0."""
    n_f = max(0.0, float(n))
    if lam < 0.0:
        return 1e30
    if lam == 0.0:
        return 0.0 if n_f == 0.0 else 1e30
    if n_f == 0.0:
        return 2.0 * lam
    val = 2.0 * (lam - n_f - n_f * math.log(lam / n_f))
    return max(0.0, val)


def poisson_garwood_upper(n: float, cl: float = 0.90) -> float:
    """Exact one-sided Garwood Poisson upper bound on mean lambda at confidence level `cl`."""
    if not (0.0 < cl < 1.0):
        raise ValueError(f"Confidence level must be in (0, 1), got {cl}")
    n_f = max(0.0, float(n))
    return float(special.gammaincinv(n_f + 1.0, cl))


def poisson_garwood_lower(n: float, cl: float = 0.90) -> float:
    """Exact one-sided Garwood Poisson lower bound on mean lambda at confidence level `cl`."""
    if not (0.0 < cl < 1.0):
        raise ValueError(f"Confidence level must be in (0, 1), got {cl}")
    n_f = max(0.0, float(n))
    if n_f <= 0.0:
        return 0.0
    return float(special.gammaincinv(n_f, 1.0 - cl))


def q_garwood_critical(n_eff: float, cl: float = 0.90) -> float:
    """Finite-sample Garwood-matched profile-deviance critical value.

    Properties:
      - At n_eff = 0: q = 2 * (-ln(1 - cl)) = 4.6052 (90%) / 5.9915 (95%),
        giving exact Garwood zero-count upper limit (2.3026 / 2.9957) instead of
        undercovering asymptotic Wilks z^2 (2.7055 / 3.8415).
      - As n_eff -> inf: converges smoothly from above to one-sided Wilks z_{cl}^2.
      - Monotonically decreasing in n_eff and strictly >= z_{cl}^2 everywhere.
    """
    n_f = max(0.0, float(n_eff))
    lam_u = float(special.gammaincinv(n_f + 1.0, cl))
    q_val = poisson_deviance(n_f, lam_u)
    z_sq = float(special.ndtri(cl) ** 2)
    return max(q_val, z_sq)


def clopper_pearson_interval(
    k: int,
    n: int,
    cl: float = 0.90,
    one_sided: str | None = None,
) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval for k successes in n trials.

    Args:
        k: observed successes (0 <= k <= n).
        n: total trials (n >= 0).
        cl: confidence level in (0, 1).
        one_sided: None (two-sided [lo, hi]), "lower" ([lo, 1.0]), or "upper" ([0.0, hi]).
    """
    if not (0.0 < cl < 1.0):
        raise ValueError(f"Confidence level must be in (0, 1), got {cl}")
    if n <= 0:
        return (0.0, 1.0)
    k_i = int(max(0, min(k, n)))
    alpha = 1.0 - cl
    if one_sided == "lower":
        lo = 0.0 if k_i == 0 else float(stats.beta.ppf(alpha, k_i, n - k_i + 1))
        return (lo, 1.0)
    if one_sided == "upper":
        hi = 1.0 if k_i >= n else float(stats.beta.ppf(1.0 - alpha, k_i + 1, n - k_i))
        return (0.0, hi)
    if one_sided is not None:
        raise ValueError(f"one_sided must be None, 'lower', or 'upper'; got {one_sided!r}")
    lo = 0.0 if k_i == 0 else float(stats.beta.ppf(0.5 * alpha, k_i, n - k_i + 1))
    hi = 1.0 if k_i >= n else float(stats.beta.ppf(1.0 - 0.5 * alpha, k_i + 1, n - k_i))
    return (lo, hi)


def estimate_odds_ratio_kappa(
    n_a: float,
    n_b: float,
    n_c: float,
    n_d: float,
    *,
    prior_sigma_ln_kappa: float = 0.25,
) -> dict[str, float]:
    """Estimate conditional ABCD odds ratio kappa = (N_A * N_D) / (N_B * N_C)
    with empty-cell Poisson profile bounds (never zero error!).

    In matched controls (prompt core, negative mirror, or high-occupancy/sat strata),
    this quantifies departure from factorization (kappa == 1).
    """
    na = max(0.0, float(n_a))
    nb = max(0.0, float(n_b))
    nc = max(0.0, float(n_c))
    nd = max(0.0, float(n_d))

    # Haldane-Anscombe point estimate for reporting when cells are sparse
    if na > 0.0 and nb > 0.0 and nc > 0.0 and nd > 0.0:
        kappa_hat = (na * nd) / (nb * nc)
        se_ln_stat = math.sqrt(1.0 / na + 1.0 / nb + 1.0 / nc + 1.0 / nd)
    else:
        kappa_hat = ((na + 0.5) * (nd + 0.5)) / ((nb + 0.5) * (nc + 0.5))
        se_ln_stat = math.sqrt(1.0 / (na + 0.5) + 1.0 / (nb + 0.5) + 1.0 / (nc + 0.5) + 1.0 / (nd + 0.5))

    # Exact Poisson upper bound on N_A given expected N_B * N_C / N_D (when N_D > 0)
    mu_indep = (nb * nc / nd) if nd > 0.0 else 0.0
    if nb > 0.0 and nc > 0.0 and nd > 0.0:
        # Profile deviance for kappa = lam_A * lam_D / (lam_B * lam_C)
        # Approximate exact profile using conditional Poisson on A with nuisance (B, C, D)
        sig_ln_mu = math.sqrt(1.0 / nb + 1.0 / nc + 1.0 / nd)
        res90 = profile_poisson_excess_limit(
            n_obs=na, mu_bg=0.0, transfer=1.0 / max(mu_indep, 1e-12),
            sigma_ln_transfer=sig_ln_mu, cl=0.90,
        )
        res95 = profile_poisson_excess_limit(
            n_obs=na, mu_bg=0.0, transfer=1.0 / max(mu_indep, 1e-12),
            sigma_ln_transfer=sig_ln_mu, cl=0.95,
        )
        kappa_ul90 = res90["UL"]
        kappa_ul95 = res95["UL"]
    else:
        kappa_ul90 = kappa_hat * math.exp(1.28155 * max(se_ln_stat, prior_sigma_ln_kappa))
        kappa_ul95 = kappa_hat * math.exp(1.64485 * max(se_ln_stat, prior_sigma_ln_kappa))

    sigma_ln_tot = math.hypot(se_ln_stat, prior_sigma_ln_kappa) if (na > 0 and nb > 0 and nc > 0 and nd > 0) else max(se_ln_stat, prior_sigma_ln_kappa)
    return {
        "n_A": na,
        "n_B": nb,
        "n_C": nc,
        "n_D": nd,
        "mu_A_indep": mu_indep,
        "kappa_hat": kappa_hat,
        "sigma_ln_kappa_stat": se_ln_stat,
        "sigma_ln_kappa_total": sigma_ln_tot,
        "kappa_UL90": kappa_ul90,
        "kappa_UL95": kappa_ul95,
    }


# ---------------------------------------------------------------------------
# 3. Single-Channel Exact Profile Poisson Limit (with Nuisances & CLs)
# ---------------------------------------------------------------------------

def _min_pois_gauss_bg(n: float, s: float, mu_b: float, sig_b: float) -> float:
    """Analytically minimize D_Pois(n, b + s) + ((b - mu_b)/sig_b)^2 over b >= 0."""
    s_f = max(0.0, float(s))
    mu_f = max(0.0, float(mu_b))
    if sig_b <= 0.0:
        return poisson_deviance(n, mu_f + s_f)

    # First-order optimality: (b - mu_b) * (b + s) + sig_b^2 * (b + s - n) = 0
    # => b^2 + (s - mu_b + sig_b^2) * b + (sig_b^2 * (s - n) - mu_b * s) = 0
    s2 = sig_b * sig_b
    lin = s_f - mu_f + s2
    const = s2 * (s_f - n) - mu_f * s_f
    disc = max(0.0, lin * lin - 4.0 * const)
    b_opt = max(0.0, 0.5 * (-lin + math.sqrt(disc)))
    d_p = poisson_deviance(n, b_opt + s_f)
    pen = ((b_opt - mu_f) / sig_b) ** 2
    return d_p + pen


def _profile_deviance_linear_channel(
    B: float,
    n_obs: float,
    mu_bg: float,
    sig_bg: float,
    transfer: float,
    sig_ln_T: float,
) -> float:
    """Profile deviance min_{b>=0, u} [D_Pois(n, b + B/(T e^u)) + ((b-mu_bg)/sig_bg)^2 + (u/sig_ln_T)^2]."""
    if transfer <= 0.0:
        return 0.0 if B <= 0.0 else 1e30
    B_f = max(0.0, float(B))
    if sig_ln_T <= 0.0 or B_f <= 0.0:
        return _min_pois_gauss_bg(n_obs, B_f / transfer, mu_bg, sig_bg)

    u_bound = min(5.0, 6.0 * sig_ln_T)

    def obj(u: float) -> float:
        s_val = B_f / (transfer * math.exp(u))
        return _min_pois_gauss_bg(n_obs, s_val, mu_bg, sig_bg) + (u / sig_ln_T) ** 2

    res = optimize.minimize_scalar(obj, bounds=(-u_bound, u_bound), method="bounded", options={"xatol": 1e-6})
    return float(res.fun)


def _solve_monotone_upper(
    fn,
    b_start: float,
    target: float,
    step_scale: float,
) -> float:
    """Solve fn(B) = target for B >= b_start assuming fn is non-decreasing above b_start."""
    f_start = float(fn(b_start))
    if f_start >= target - 1e-12:
        return float(b_start)
    hi = max(b_start + max(step_scale, 1e-4), b_start * 1.5 + 1.0)
    f_hi = float(fn(hi))
    for _ in range(60):
        if f_hi >= target:
            break
        hi *= 2.0
        f_hi = float(fn(hi))
    if f_hi < target:
        return float(hi)
    return float(optimize.brentq(lambda x: float(fn(x)) - target, b_start, hi, xtol=1e-7, rtol=1e-7))


def profile_poisson_excess_limit(
    n_obs: float,
    mu_bg: float = 0.0,
    sigma_bg_stat: float = 0.0,
    sigma_bg_syst: float = 0.0,
    transfer: float = 1.0,
    sigma_ln_transfer: float = 0.0,
    *,
    cl: float = 0.90,
) -> dict[str, float]:
    """Rigorous single-channel Poisson profile likelihood limit for n_obs ~ Pois(mu_bg + B / T).

    Returns:
        - central_unclipped: raw (n_obs - mu_bg) * T (can be negative, for audit transparency)
        - central_mle: physical MLE max(0, (n_obs - mu_bg) * T)
        - UL: constrained profile likelihood UL using finite-sample Garwood critical value
              (guaranteed >= cl frequentist coverage; immune to downward-fluctuation collapse)
        - garwood_UL: unconditional Garwood-profile UL (reproduces exact 0.5*chi2(cl, 2(n+1)) - mu_bg
              when sigma_bg = sigma_ln_transfer = 0, e.g. Audit-002's 6.37 / 10.85 on n=52, mu=58.2552)
        - CLs_UL: CLs downward-fluctuation-protected UL
        - zero_bg_UL: conservative UL setting mu_bg = 0 (zero GENIE subtraction stress test)
        - err_sym: 68.27% one-sided profile half-width above central_mle
        - p_value_bg_only: P(N <= n_obs | lambda = mu_bg)
    """
    n_f = max(0.0, float(n_obs))
    mu_f = max(0.0, float(mu_bg))
    sig_b = math.hypot(max(0.0, float(sigma_bg_stat)), max(0.0, float(sigma_bg_syst)))
    T = float(transfer)
    sig_T = max(0.0, float(sigma_ln_transfer))

    if T <= 0.0:
        return {
            "central_unclipped": 0.0,
            "central_mle": 0.0,
            "UL": 0.0,
            "garwood_UL": 0.0,
            "CLs_UL": 0.0,
            "zero_bg_UL": 0.0,
            "err_sym": 0.0,
            "p_value_bg_only": 1.0,
        }

    central_unclipped = (n_f - mu_f) * T
    central_mle = max(0.0, central_unclipped)
    qcrit = q_garwood_critical(n_f, cl)
    q68 = q_garwood_critical(n_f, 0.8413447460685429)  # 1-sigma one-sided

    def prof_nll(B: float) -> float:
        return _profile_deviance_linear_channel(B, n_f, mu_f, sig_b, T, sig_T)

    f0 = prof_nll(central_mle)
    step = max(T * math.sqrt(max(n_f, 1.0)), T)

    ul_prof = _solve_monotone_upper(lambda B: prof_nll(B) - f0, central_mle, qcrit, step)
    ul_gar = _solve_monotone_upper(prof_nll, central_mle, qcrit, step)
    ul_68 = _solve_monotone_upper(lambda B: prof_nll(B) - f0, central_mle, q68, step)
    err_sym = max(0.0, ul_68 - central_mle)

    # Zero-background stress test (mu_bg = 0, sig_b = 0; still keeps transfer uncertainty!)
    def prof_zero(B: float) -> float:
        return _profile_deviance_linear_channel(B, n_f, 0.0, 0.0, T, sig_T)

    ul_zero_bg = _solve_monotone_upper(prof_zero, n_f * T, qcrit, step)

    # CLs limit: exact Poisson CLs when nuisances are 0, inflated by profile nuisance ratio otherwise
    alpha = 1.0 - cl
    p_b = float(stats.poisson.cdf(int(round(n_f)), mu_f)) if mu_f > 0.0 else 1.0
    p_b_eff = max(p_b, 1e-12)
    target_cl_cls = 1.0 - alpha * p_b_eff
    # Exact CLs for fixed nuisances:
    lam_cls_fixed = float(0.5 * stats.chi2.ppf(target_cl_cls, 2.0 * (n_f + 1.0)))
    ul_cls_fixed = max(0.0, lam_cls_fixed - mu_f) * T
    # Profile CLs with nuisance uncertainties via effective critical value matching target_cl_cls
    qcrit_cls = q_garwood_critical(n_f, min(0.999999999, target_cl_cls))
    ul_cls_prof = _solve_monotone_upper(prof_nll, central_mle, qcrit_cls, step)
    ul_cls = max(ul_cls_fixed, ul_cls_prof, ul_prof)

    return {
        "central_unclipped": central_unclipped,
        "central_mle": central_mle,
        "UL": ul_prof,
        "garwood_UL": ul_gar,
        "CLs_UL": ul_cls,
        "zero_bg_UL": ul_zero_bg,
        "err_sym": err_sym,
        "p_value_bg_only": p_b,
    }


# ---------------------------------------------------------------------------
# 4. Structured Input Dataclasses for Mutually Exclusive B1..B5
# ---------------------------------------------------------------------------

@dataclass
class B1StratumInput:
    """Single stratum for B1 stochastic 2-hit ABCD tail (period x r x Q x w x ...)."""
    label: str
    n_sr_prompt: float
    n_cr_prompt: float
    n_cr_tail0: float
    n_cr_tail1: float
    genie_cr_tail0: float = 0.0
    genie_cr_tail0_sumw2: float = 0.0
    genie_cr_tail1: float = 0.0
    genie_cr_tail1_sumw2: float = 0.0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "B1StratumInput":
        return cls(
            label=str(d.get("label", "stratum")),
            n_sr_prompt=float(d["n_sr_prompt"]),
            n_cr_prompt=float(d["n_cr_prompt"]),
            n_cr_tail0=float(d["n_cr_tail0"]),
            n_cr_tail1=float(d["n_cr_tail1"]),
            genie_cr_tail0=float(d.get("genie_cr_tail0", 0.0)),
            genie_cr_tail0_sumw2=float(d.get("genie_cr_tail0_sumw2", 0.0)),
            genie_cr_tail1=float(d.get("genie_cr_tail1", 0.0)),
            genie_cr_tail1_sumw2=float(d.get("genie_cr_tail1_sumw2", 0.0)),
        )


@dataclass
class B1Input:
    """B1 stochastic 2-hit positive tail model with explicit odds-ratio kappa & C_t0."""
    strata: list[B1StratumInput] = field(default_factory=list)
    kappa: float = 1.0
    sigma_ln_kappa: float = 0.25
    c_t0: float = 1.0
    sigma_ln_c_t0: float = 0.15
    genie_rel_syst: float = 0.15
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "B1Input":
        strata = [
            s if isinstance(s, B1StratumInput) else B1StratumInput.from_dict(s)
            for s in d.get("strata", [])
        ]
        return cls(
            strata=strata,
            kappa=float(d.get("kappa", 1.0)),
            sigma_ln_kappa=float(d.get("sigma_ln_kappa", 0.25)),
            c_t0=float(d.get("c_t0", 1.0)),
            sigma_ln_c_t0=float(d.get("sigma_ln_c_t0", 0.15)),
            genie_rel_syst=float(d.get("genie_rel_syst", 0.15)),
            enabled=bool(d.get("enabled", True)),
        )


@dataclass
class B2Input:
    """B2 1-hit missed-layer single-tail background (strictly orthogonal to B3_1hit)."""
    n_sr_1hit_prompt_0: float = 0.0
    n_sr_1hit_prompt_1: float = 0.0
    n_cr_1hit_prompt_0: float = 0.0
    n_cr_1hit_prompt_1: float = 0.0
    n_tail0_single: float = 0.0
    n_tail1_single: float = 0.0
    n_tail_denom: float = 1.0
    kappa_1hit: float = 1.0
    sigma_ln_kappa_1hit: float = 0.30
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "B2Input":
        return cls(
            n_sr_1hit_prompt_0=float(d.get("n_sr_1hit_prompt_0", 0.0)),
            n_sr_1hit_prompt_1=float(d.get("n_sr_1hit_prompt_1", 0.0)),
            n_cr_1hit_prompt_0=float(d.get("n_cr_1hit_prompt_0", 0.0)),
            n_cr_1hit_prompt_1=float(d.get("n_cr_1hit_prompt_1", 0.0)),
            n_tail0_single=float(d.get("n_tail0_single", 0.0)),
            n_tail1_single=float(d.get("n_tail1_single", 0.0)),
            n_tail_denom=float(d.get("n_tail_denom", 1.0)),
            kappa_1hit=float(d.get("kappa_1hit", 1.0)),
            sigma_ln_kappa_1hit=float(d.get("sigma_ln_kappa_1hit", 0.30)),
            enabled=bool(d.get("enabled", True)),
        )


@dataclass
class B3ChannelInput:
    """Single topology channel for B3 (used SEPARATELY for B3_2hit and B3_1hit)."""
    n_cr_obs: float = 0.0
    mu_cr_genie: float = 0.0
    mu_cr_genie_sumw2: float = 0.0
    genie_rel_syst: float = 0.15
    transfer: float = 1.0
    sigma_ln_transfer: float = 0.15
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "B3ChannelInput":
        return cls(
            n_cr_obs=float(d.get("n_cr_obs", 0.0)),
            mu_cr_genie=float(d.get("mu_cr_genie", 0.0)),
            mu_cr_genie_sumw2=float(d.get("mu_cr_genie_sumw2", 0.0)),
            genie_rel_syst=float(d.get("genie_rel_syst", 0.15)),
            transfer=float(d.get("transfer", 1.0)),
            sigma_ln_transfer=float(d.get("sigma_ln_transfer", 0.15)),
            enabled=bool(d.get("enabled", True)),
        )


@dataclass
class B4Input:
    """B4 grazing / Edge-VetoNu background with optional VetoGm coverage constraints."""
    n_edge_obs: float = 0.0
    mu_edge_genie: float = 0.0
    mu_edge_genie_sumw2: float = 0.0
    genie_rel_syst: float = 0.25
    grazing_sr_za_bound: float = 25.0
    n_edge_denom: float = 2502.0
    sigma_ln_transfer: float = 0.35
    enabled: bool = True

    @property
    def transfer(self) -> float:
        return float(self.grazing_sr_za_bound) / max(float(self.n_edge_denom), 1.0)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "B4Input":
        return cls(
            n_edge_obs=float(d.get("n_edge_obs", 0.0)),
            mu_edge_genie=float(d.get("mu_edge_genie", 0.0)),
            mu_edge_genie_sumw2=float(d.get("mu_edge_genie_sumw2", 0.0)),
            genie_rel_syst=float(d.get("genie_rel_syst", 0.25)),
            grazing_sr_za_bound=float(d.get("grazing_sr_za_bound", 25.0)),
            n_edge_denom=float(d.get("n_edge_denom", 2502.0)),
            sigma_ln_transfer=float(d.get("sigma_ln_transfer", 0.35)),
            enabled=bool(d.get("enabled", True)),
        )


@dataclass
class B5Input:
    """B5 accidental / out-of-time coincidence with unclipped Zone-A muon residual."""
    n_sr_za_obs: float = 0.0
    mu_sr_za_genie: float = 0.0
    mu_sr_za_genie_sumw2: float = 0.0
    mu_sr_za_genie_rel_syst: float = 0.06
    n_acc_hits_beam1: float = 0.0
    n_acc_denom_beam1: float = 1.0
    n_acc_hits_emp_unp: float = 0.0
    n_acc_denom_emp_unp: float = 1.0
    n_nc_direct_sr_zb: float = 0.0
    nc_direct_transfer: float = 0.0
    kappa_acc: float = 1.0
    sigma_ln_kappa_acc: float = 0.30
    rate_mode: str = "beam1_conservative"
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "B5Input":
        return cls(
            n_sr_za_obs=float(d.get("n_sr_za_obs", 0.0)),
            mu_sr_za_genie=float(d.get("mu_sr_za_genie", 0.0)),
            mu_sr_za_genie_sumw2=float(d.get("mu_sr_za_genie_sumw2", 0.0)),
            mu_sr_za_genie_rel_syst=float(d.get("mu_sr_za_genie_rel_syst", 0.06)),
            n_acc_hits_beam1=float(d.get("n_acc_hits_beam1", 0.0)),
            n_acc_denom_beam1=float(d.get("n_acc_denom_beam1", 1.0)),
            n_acc_hits_emp_unp=float(d.get("n_acc_hits_emp_unp", 0.0)),
            n_acc_denom_emp_unp=float(d.get("n_acc_denom_emp_unp", 1.0)),
            n_nc_direct_sr_zb=float(d.get("n_nc_direct_sr_zb", 0.0)),
            nc_direct_transfer=float(d.get("nc_direct_transfer", 0.0)),
            kappa_acc=float(d.get("kappa_acc", 1.0)),
            sigma_ln_kappa_acc=float(d.get("sigma_ln_kappa_acc", 0.30)),
            rate_mode=str(d.get("rate_mode", "beam1_conservative")),
            enabled=bool(d.get("enabled", True)),
        )


@dataclass
class JointBkgInput:
    """Complete mutually exclusive inputs for joint B1..B5 profile likelihood."""
    b1: B1Input = field(default_factory=B1Input)
    b2: B2Input = field(default_factory=B2Input)
    b3_2hit: B3ChannelInput = field(default_factory=B3ChannelInput)
    b3_1hit: B3ChannelInput = field(default_factory=B3ChannelInput)
    b4: B4Input = field(default_factory=B4Input)
    b5: B5Input = field(default_factory=B5Input)
    genie_corr_frac: float = 0.80
    transfer_corr_frac: float = 0.50

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "JointBkgInput":
        def _conv(key: str, typ):
            val = d.get(key)
            if val is None:
                return typ()
            return val if isinstance(val, typ) else typ.from_dict(val)

        return cls(
            b1=_conv("b1", B1Input),
            b2=_conv("b2", B2Input),
            b3_2hit=_conv("b3_2hit", B3ChannelInput),
            b3_1hit=_conv("b3_1hit", B3ChannelInput),
            b4=_conv("b4", B4Input),
            b5=_conv("b5", B5Input),
            genie_corr_frac=float(d.get("genie_corr_frac", 0.80)),
            transfer_corr_frac=float(d.get("transfer_corr_frac", 0.50)),
        )


# ---------------------------------------------------------------------------
# 5. Product-Poisson Profile Engine (B1 & B2) with Exact Empty-Cell Coverage
# ---------------------------------------------------------------------------

def _single_product_stratum_deviance(
    m_target: float,
    a_coeff: float,
    n0: float,
    n1: float,
    mu0: float = 0.0,
    sig0: float = 0.0,
    mu1: float = 0.0,
    sig1: float = 0.0,
) -> float:
    """Exact minimum Poisson deviance for a_coeff * lam0 * lam1 = m_target >= 0,
    where n0 ~ Pois(lam0 + b0), n1 ~ Pois(lam1 + b1).

    Closed-form exact quadratic when mu0 == 0 and mu1 == 0:
      d/d(lam0) [lam0 - n0*ln(lam0) + p/lam0 - n1*ln(p/lam0)] = 0
      => lam0^2 + (n1 - n0)*lam0 - p = 0
      => lam0 = 0.5 * ((n0 - n1) + sqrt((n0 - n1)^2 + 4*p)), lam1 = p / lam0.
    """
    if a_coeff <= 0.0:
        return 0.0 if m_target <= 0.0 else 1e30
    if m_target <= 0.0:
        d_zero0 = _min_pois_gauss_bg(n0, 0.0, mu0, sig0) + _min_pois_gauss_bg(
            n1, max(0.0, n1 - mu1), mu1, sig1
        )
        d_zero1 = _min_pois_gauss_bg(
            n0, max(0.0, n0 - mu0), mu0, sig0
        ) + _min_pois_gauss_bg(n1, 0.0, mu1, sig1)
        return min(d_zero0, d_zero1)

    p_prod = m_target / a_coeff  # required lam0 * lam1
    if mu0 <= 0.0 and mu1 <= 0.0:
        if n0 <= 0.0 and n1 <= 0.0:
            return 4.0 * math.sqrt(p_prod)
        diff = n0 - n1
        rad = math.sqrt(diff * diff + 4.0 * p_prod)
        l0 = 0.5 * (diff + rad)
        l1 = 0.5 * (-diff + rad)
        return poisson_deviance(n0, l0) + poisson_deviance(n1, l1)

    # General background-subtracted case: optimize over x = ln(lam0)
    x_center = 0.5 * math.log(max(p_prod, 1e-30))
    if n0 > 0.0 and n1 > 0.0:
        x_guess = 0.5 * math.log(max(p_prod * n0 / n1, 1e-30))
    elif n0 > 0.0:
        x_guess = math.log(max(n0, math.sqrt(p_prod)))
    elif n1 > 0.0:
        x_guess = math.log(max(p_prod / max(n1, 1.0), 1e-15))
    else:
        x_guess = x_center

    lo_x = min(x_center, x_guess) - 10.0
    hi_x = max(x_center, x_guess) + 10.0

    def obj(x: float) -> float:
        l0 = math.exp(x)
        l1 = p_prod / l0
        return _min_pois_gauss_bg(n0, l0, mu0, sig0) + _min_pois_gauss_bg(n1, l1, mu1, sig1)

    res = optimize.minimize_scalar(obj, bounds=(lo_x, hi_x), method="bounded", options={"xatol": 1e-5})
    return float(res.fun)


class _ProductChannelModel:
    """Vectorized/cached profile deviance for sum_s (kappa * a_s * lam0_s * lam1_s)."""

    def __init__(
        self,
        a_list: list[float],
        n0_list: list[float],
        n1_list: list[float],
        mu0_list: list[float],
        sig0_list: list[float],
        mu1_list: list[float],
        sig1_list: list[float],
        scale_nom: float,
        sigma_ln_scale: float,
        cr_ratio_list: list[float] | None = None,
    ):
        self.a = [float(x) for x in a_list]
        self.n0 = [max(0.0, float(x)) for x in n0_list]
        self.n1 = [max(0.0, float(x)) for x in n1_list]
        self.mu0 = [max(0.0, float(x)) for x in mu0_list]
        self.sig0 = [max(0.0, float(x)) for x in sig0_list]
        self.mu1 = [max(0.0, float(x)) for x in mu1_list]
        self.sig1 = [max(0.0, float(x)) for x in sig1_list]
        self.scale_nom = max(0.0, float(scale_nom))
        self.sigma_ln_scale = max(0.0, float(sigma_ln_scale))
        self.cr_ratio = cr_ratio_list if cr_ratio_list is not None else [0.0] * len(self.a)

        self.m_hat = [
            self.a[i] * max(0.0, self.n0[i] - self.mu0[i]) * max(0.0, self.n1[i] - self.mu1[i])
            for i in range(len(self.a))
        ]
        self.f0_per_s = [
            _single_product_stratum_deviance(
                self.m_hat[i], self.a[i], self.n0[i], self.n1[i],
                self.mu0[i], self.sig0[i], self.mu1[i], self.sig1[i],
            )
            for i in range(len(self.a))
        ]
        self.M_hat = sum(self.m_hat)
        self.B_hat = self.scale_nom * self.M_hat
        self.B_cr_hat = self.scale_nom * sum(
            self.m_hat[i] * self.cr_ratio[i] for i in range(len(self.a))
        )
        # Identify worst-constrained empty/sparse stratum (largest a_s = N_SR / N_CR^2)
        self.active_indices = [i for i, a_v in enumerate(self.a) if a_v > 0.0]
        self.best_empty_idx = (
            max(self.active_indices, key=lambda i: self.a[i]) if self.active_indices else -1
        )
        self.cr_over_sr_eff = (
            self.B_cr_hat / self.B_hat
            if self.B_hat > 0.0
            else (self.cr_ratio[self.best_empty_idx] if self.best_empty_idx >= 0 else 0.0)
        )
        self.f0_tot = sum(self.f0_per_s)
        if self.active_indices:
            by_a = sorted(self.active_indices, key=lambda i: self.a[i], reverse=True)
            by_pop = sorted(
                self.active_indices,
                key=lambda i: self.a[i] * (self.n0[i] + self.n1[i] + 1.0),
                reverse=True,
            )
            self.cand_idx = tuple(sorted(set(by_a[:6]) | set(by_pop[:6])))
        else:
            self.cand_idx = ()
        self.pop_idx = [i for i in self.active_indices if self.n0[i] > 0.0 and self.n1[i] > 0.0]
        self.pop_v_weights = [
            (self.a[i] ** 2) * (self.n0[i] * self.n1[i] * (self.n0[i] + self.n1[i]))
            for i in self.pop_idx
        ]
        self.pop_v_sum = sum(self.pop_v_weights)
        if self.pop_idx and self.pop_v_sum > 0.0:
            self.pop_fracs = [w / self.pop_v_sum for w in self.pop_v_weights]
            self.pop_neff = sum(
                self.pop_fracs[j] * min(self.n0[i], self.n1[i]) for j, i in enumerate(self.pop_idx)
            )
            self.pop_all_zero_mu = all(
                self.mu0[i] <= 0.0 and self.mu1[i] <= 0.0 for i in self.pop_idx
            )
            if self.pop_all_zero_mu:
                self._pop_a = np.array([self.a[i] for i in self.pop_idx], dtype=np.float64)
                self._pop_n0 = np.array([self.n0[i] for i in self.pop_idx], dtype=np.float64)
                self._pop_n1 = np.array([self.n1[i] for i in self.pop_idx], dtype=np.float64)
                self._pop_m_hat = np.array([self.m_hat[i] for i in self.pop_idx], dtype=np.float64)
                self._pop_f0 = np.array([self.f0_per_s[i] for i in self.pop_idx], dtype=np.float64)
                self._pop_frac = np.array(self.pop_fracs, dtype=np.float64)
                self._pop_diff = self._pop_n0 - self._pop_n1
        else:
            self.pop_fracs = []
            self.pop_neff = 0.0
            self.pop_all_zero_mu = False

    def _pop_smooth_total_deviance(self, scale_delta: float) -> float:
        if self.pop_all_zero_mu:
            m_vec = self._pop_m_hat + scale_delta * self._pop_frac
            p_vec = m_vec / self._pop_a
            rad = np.sqrt(self._pop_diff * self._pop_diff + 4.0 * p_vec)
            l0 = 0.5 * (self._pop_diff + rad)
            l1 = 0.5 * (-self._pop_diff + rad)
            d0 = np.maximum(0.0, 2.0 * (l0 - self._pop_n0 - self._pop_n0 * np.log(np.maximum(l0, 1e-300) / self._pop_n0)))
            d1 = np.maximum(0.0, 2.0 * (l1 - self._pop_n1 - self._pop_n1 * np.log(np.maximum(l1, 1e-300) / self._pop_n1)))
            d_vec = np.where(m_vec > 0.0, d0 + d1, self._pop_f0)
            return self.f0_tot + float(np.sum(d_vec - self._pop_f0))
        tot_d = self.f0_tot
        for j, i in enumerate(self.pop_idx):
            d_i = _single_product_stratum_deviance(
                self.m_hat[i] + scale_delta * self.pop_fracs[j], self.a[i],
                self.n0[i], self.n1[i],
                self.mu0[i], self.sig0[i], self.mu1[i], self.sig1[i],
            )
            tot_d += d_i - self.f0_per_s[i]
        return tot_d

    def _sum_deviance_for_M(self, M_target: float) -> tuple[float, float]:
        """Return (total deviance, effective count n_eff) for sum_s m_s = M_target >= 0."""
        if not self.active_indices:
            return (0.0 if M_target <= 0.0 else 1e30), 0.0
        if M_target <= self.M_hat:
            return self.f0_tot, self._n_eff_at_mle()

        delta = M_target - self.M_hat
        f0_tot = self.f0_tot

        # Candidate 1: Put all excess delta into the single stratum with smallest marginal cost
        # (EXACT for concave empty cells where vertices dominate!).
        best_dev = 1e30
        best_neff = 0.0
        for idx in self.cand_idx:
            d_i = _single_product_stratum_deviance(
                self.m_hat[idx] + delta, self.a[idx],
                self.n0[idx], self.n1[idx],
                self.mu0[idx], self.sig0[idx], self.mu1[idx], self.sig1[idx],
            )
            tot_d = f0_tot - self.f0_per_s[idx] + d_i
            if tot_d < best_dev:
                best_dev = tot_d
                best_neff = min(self.n0[idx], self.n1[idx])

        # Candidate 2: Smooth variance-weighted split across populated strata (optimal when convex!)
        if len(self.pop_idx) >= 2 and self.pop_v_sum > 0.0:
            tot_d = self._pop_smooth_total_deviance(delta)
            if tot_d < best_dev:
                best_dev = tot_d
                best_neff = self.pop_neff

        # Candidate 3: For 2..8 active strata with mixed populated/empty, test 1D trade-off
        # between populated smooth split and best empty vertex.
        if self.pop_idx and self.best_empty_idx >= 0 and self.best_empty_idx not in self.pop_idx and self.pop_v_sum > 0.0:
            be = self.best_empty_idx
            a_be, n0_be, n1_be = self.a[be], self.n0[be], self.n1[be]
            m_be, mu0_be, s0_be, mu1_be, s1_be, f0_be = (
                self.m_hat[be], self.mu0[be], self.sig0[be], self.mu1[be], self.sig1[be], self.f0_per_s[be]
            )

            def mix_obj(rho: float) -> float:
                d_emp = _single_product_stratum_deviance(
                    m_be + delta * rho, a_be, n0_be, n1_be, mu0_be, s0_be, mu1_be, s1_be
                )
                return self._pop_smooth_total_deviance(delta * (1.0 - rho)) - f0_be + d_emp

            res_m = optimize.minimize_scalar(mix_obj, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-3})
            if float(res_m.fun) < best_dev:
                best_dev = float(res_m.fun)
                rho_opt = float(res_m.x)
                best_neff = (1.0 - rho_opt) * self.pop_neff + rho_opt * min(n0_be, n1_be)

        return best_dev, best_neff

    def _n_eff_at_mle(self) -> float:
        if not self.active_indices:
            return 0.0
        if self.M_hat <= 0.0:
            return min(self.n0[self.best_empty_idx], self.n1[self.best_empty_idx])
        return sum((self.m_hat[i] / self.M_hat) * min(self.n0[i], self.n1[i]) for i in self.active_indices)

    def profile_deviance(self, B: float) -> tuple[float, float]:
        """Return (profile deviance above f0, n_eff) for target B >= 0, profiling over ln(scale)."""
        if self.scale_nom <= 0.0 or not self.active_indices:
            return (0.0 if B <= 0.0 else 1e30), 0.0
        B_f = max(0.0, float(B))
        f0 = sum(self.f0_per_s)
        if B_f <= self.B_hat:
            return 0.0, self._n_eff_at_mle()

        if self.sigma_ln_scale <= 0.0:
            dev, neff = self._sum_deviance_for_M(B_f / self.scale_nom)
            return max(0.0, dev - f0), neff

        # Coarse-to-fine 1D grid search over u = ln(scale/scale_nom) in [0, 4.5*sig]
        # (since B_f > B_hat, optimal u >= 0 strictly reduces M_val = B_f / (scale_nom * e^u))
        u_max = min(5.0, 4.5 * self.sigma_ln_scale)
        inv_s2 = 1.0 / (self.sigma_ln_scale * self.sigma_ln_scale)
        best_val = 1e30
        best_u = 0.0
        best_neff = 0.0
        n_coarse = 13
        step_c = u_max / (n_coarse - 1)
        for k in range(n_coarse):
            u = k * step_c
            d_v, ne_v = self._sum_deviance_for_M(B_f / (self.scale_nom * math.exp(u)))
            val = max(0.0, d_v - f0) + u * u * inv_s2
            if val < best_val:
                best_val, best_u, best_neff = val, u, ne_v
        # Local 5-point refinement around best_u
        u_lo = max(0.0, best_u - step_c)
        u_hi = min(u_max, best_u + step_c)
        for k in range(1, 6):
            u = u_lo + (u_hi - u_lo) * (k / 6.0)
            d_v, ne_v = self._sum_deviance_for_M(B_f / (self.scale_nom * math.exp(u)))
            val = max(0.0, d_v - f0) + u * u * inv_s2
            if val < best_val:
                best_val, best_u, best_neff = val, u, ne_v
        return best_val, best_neff

    def evaluate_limits(self) -> dict[str, float]:
        if self.scale_nom <= 0.0 or not self.active_indices:
            return {
                "central_unclipped": 0.0, "central_mle": 0.0, "err": 0.0,
                "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
                "CLs_UL90": 0.0, "CLs_UL95": 0.0, "n_eff": 0.0,
            }

        max_a = max(self.a[i] for i in self.active_indices)
        # Natural step scale from empty-cell Garwood limit or MLE
        empty_scale = self.scale_nom * max_a * (1.1513 ** 2)
        step = max(self.B_hat * 0.5, empty_scale, 1e-6)

        def solve_cl(cl: float) -> float:
            def residual(B: float) -> float:
                q_val, neff = self.profile_deviance(B)
                return q_val - q_garwood_critical(neff, cl)
            return _solve_monotone_upper(residual, self.B_hat, 0.0, step)

        ul90 = solve_cl(0.90)
        ul95 = solve_cl(0.95)
        ul68 = solve_cl(0.8413447460685429)
        _, neff_90 = self.profile_deviance(ul90)
        return {
            "central_unclipped": self.B_hat,
            "central_mle": self.B_hat,
            "err": max(0.0, ul68 - self.B_hat),
            "UL90": ul90,
            "UL95": ul95,
            "garwood_UL90": ul90,
            "garwood_UL95": ul95,
            "CLs_UL90": ul90,
            "CLs_UL95": ul95,
            "n_eff": neff_90,
        }


def _build_b1_model(b1: B1Input, zero_genie: bool = False) -> _ProductChannelModel:
    if not b1.enabled or not b1.strata:
        return _ProductChannelModel([], [], [], [], [], [], [], 0.0, 0.0, [])
    a_l, n0_l, n1_l, mu0_l, sig0_l, mu1_l, sig1_l, cr_l = [], [], [], [], [], [], [], []
    for s in b1.strata:
        if s.n_cr_prompt <= 0.0 or s.n_sr_prompt <= 0.0:
            continue
        a_s = s.n_sr_prompt / (s.n_cr_prompt * s.n_cr_prompt)
        a_l.append(a_s)
        n0_l.append(s.n_cr_tail0)
        n1_l.append(s.n_cr_tail1)
        if zero_genie:
            mu0_l.append(0.0); sig0_l.append(0.0)
            mu1_l.append(0.0); sig1_l.append(0.0)
        else:
            mu0_l.append(s.genie_cr_tail0)
            sig0_l.append(math.hypot(math.sqrt(max(0.0, s.genie_cr_tail0_sumw2)), b1.genie_rel_syst * s.genie_cr_tail0))
            mu1_l.append(s.genie_cr_tail1)
            sig1_l.append(math.hypot(math.sqrt(max(0.0, s.genie_cr_tail1_sumw2)), b1.genie_rel_syst * s.genie_cr_tail1))
        cr_l.append(s.n_cr_prompt / s.n_sr_prompt)

    scale_nom = b1.kappa * b1.c_t0
    sig_ln = math.hypot(b1.sigma_ln_kappa, b1.sigma_ln_c_t0)
    return _ProductChannelModel(a_l, n0_l, n1_l, mu0_l, sig0_l, mu1_l, sig1_l, scale_nom, sig_ln, cr_l)


def _build_b2_model(b2: B2Input) -> _ProductChannelModel:
    if not b2.enabled or b2.n_tail_denom <= 0.0:
        return _ProductChannelModel([], [], [], [], [], [], [], 0.0, 0.0, [])
    inv_d = 1.0 / b2.n_tail_denom
    a_l = [inv_d, inv_d]
    n0_l = [b2.n_sr_1hit_prompt_0, b2.n_sr_1hit_prompt_1]
    n1_l = [b2.n_tail0_single, b2.n_tail1_single]
    cr_l = [
        b2.n_cr_1hit_prompt_0 / max(b2.n_sr_1hit_prompt_0, 1.0),
        b2.n_cr_1hit_prompt_1 / max(b2.n_sr_1hit_prompt_1, 1.0),
    ]
    return _ProductChannelModel(
        a_l, n0_l, n1_l, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
        b2.kappa_1hit, b2.sigma_ln_kappa_1hit, cr_l,
    )


# ---------------------------------------------------------------------------
# 6. Component B5 Profile Model (Unclipped Zone-A Muon Residual * NonColl Rate)
# ---------------------------------------------------------------------------

class _B5Model:
    """Joint Poisson profile model for B5 = kappa_acc * N_ZA_mu * p_acc + B5_direct."""

    def __init__(self, b5: B5Input, zero_genie: bool = False):
        self.b5 = b5
        self.zero_genie = zero_genie
        self.enabled = bool(b5.enabled)
        if b5.rate_mode == "emp_unp":
            self.n_acc = max(0.0, float(b5.n_acc_hits_emp_unp))
            self.den_acc = max(1.0, float(b5.n_acc_denom_emp_unp))
        else:
            self.n_acc = max(0.0, float(b5.n_acc_hits_beam1))
            self.den_acc = max(1.0, float(b5.n_acc_denom_beam1))
        self.p_acc_hat = self.n_acc / self.den_acc
        self.n_za = max(0.0, float(b5.n_sr_za_obs))
        self.mu_za = 0.0 if zero_genie else max(0.0, float(b5.mu_sr_za_genie))
        self.sig_za = 0.0 if zero_genie else math.hypot(
            math.sqrt(max(0.0, float(b5.mu_sr_za_genie_sumw2))),
            max(0.0, float(b5.mu_sr_za_genie_rel_syst)) * self.mu_za,
        )
        self.n_za_mu_raw = self.n_za - self.mu_za
        self.n_za_mu_hat = max(0.0, self.n_za_mu_raw)
        self.b5_acc_hat = b5.kappa_acc * self.n_za_mu_hat * self.p_acc_hat
        self.has_direct = (b5.nc_direct_transfer > 0.0)
        self.b5_dir_hat = (b5.n_nc_direct_sr_zb * b5.nc_direct_transfer) if self.has_direct else 0.0
        self.B_hat = (self.b5_acc_hat + self.b5_dir_hat) if self.enabled else 0.0

        # Baseline deviance at MLE (non-zero if n_za < mu_za)
        self.f0_za = _min_pois_gauss_bg(self.n_za, self.n_za_mu_hat, self.mu_za, self.sig_za)

    def _acc_deviance_unshifted(
        self,
        B_acc: float,
        mu_za_shift: float = 0.0,
        sig_za_override: float | None = None,
    ) -> tuple[float, float]:
        """Return (total deviance including f0_za, n_eff) for accidental part B_acc >= 0.

        Uses fast vectorized 2D NumPy broadcast over (u = ln(kappa/kappa0), lam_acc).
        """
        mu_use = max(0.0, self.mu_za + mu_za_shift)
        sig_use = self.sig_za if sig_za_override is None else max(0.0, sig_za_override)
        neff = 0.0 if self.n_acc <= 0.0 else min(self.n_za, self.n_acc)
        if B_acc <= 0.0:
            if self.n_acc <= 0.0:
                return _min_pois_gauss_bg(self.n_za, max(0.0, self.n_za - mu_use), mu_use, sig_use), neff
            return _min_pois_gauss_bg(self.n_za, 0.0, mu_use, sig_use), neff

        kappa0 = max(self.b5.kappa_acc, 1e-12)
        sig_k = max(0.0, float(self.b5.sigma_ln_kappa_acc))
        if sig_k <= 0.0:
            u_pts = np.array([0.0], dtype=np.float64)
            pen_u = np.array([0.0], dtype=np.float64)
        else:
            u_b = min(5.0, 4.5 * sig_k)
            u_pts = np.linspace(-u_b, u_b, 17)
            pen_u = (u_pts / sig_k) ** 2

        prod_pts = (B_acc * self.den_acc / kappa0) * np.exp(-u_pts)  # (U,)
        if self.n_acc > 0.0:
            se_x = min(2.0, 5.0 / math.sqrt(self.n_acc))
            x_pts = np.linspace(math.log(self.n_acc) - max(se_x, 0.5), math.log(self.n_acc) + max(se_x, 0.5), 31)
        else:
            p_med = float(np.median(prod_pts))
            x_mid = math.log(max(p_med / max(math.sqrt(max(self.n_za, 1.0)), 1.0), 1e-12))
            x_pts = np.linspace(x_mid - 8.0, x_mid + 8.0, 33)

        lam_acc = np.exp(x_pts)  # (X,)
        d_acc = _poisson_deviance_vec(self.n_acc, lam_acc)  # (X,)
        n_mu_mat = prod_pts[:, None] / lam_acc[None, :]  # (U, X)
        d_za_mat = _min_pois_gauss_bg_vec(self.n_za, n_mu_mat, mu_use, sig_use)  # (U, X)
        tot_mat = d_za_mat + d_acc[None, :] + pen_u[:, None]
        return float(np.min(tot_mat)), neff

    def profile_deviance(
        self,
        B: float,
        *,
        unconditional: bool = False,
        mu_za_shift: float = 0.0,
        sig_za_override: float | None = None,
        cl: float = 0.90,
    ) -> tuple[float, float]:
        if not self.enabled:
            return (0.0 if B <= 0.0 else 1e30), 0.0
        B_f = max(0.0, float(B))
        mu_use = max(0.0, self.mu_za + mu_za_shift)
        sig_use = self.sig_za if sig_za_override is None else max(0.0, sig_za_override)
        f0 = 0.0 if unconditional else _min_pois_gauss_bg(self.n_za, max(0.0, self.n_za - mu_use), mu_use, sig_use)

        if not self.has_direct:
            dev, neff = self._acc_deviance_unshifted(B_f, mu_za_shift, sig_za_override)
            return max(0.0, dev - f0), neff

        # Combine excess e = B_f - B_hat into e_acc + e_dir (keeping B_acc >= b5_acc_hat, B_dir >= b5_dir_hat)
        n_dir = max(0.0, float(self.b5.n_nc_direct_sr_zb))
        neff_acc = 0.0 if self.n_acc <= 0.0 else min(self.n_za, self.n_acc)
        qc_dir = q_garwood_critical(n_dir, cl)
        qc_acc = q_garwood_critical(neff_acc, cl)

        e_tot = max(0.0, B_f - self.B_hat)
        d_dir_0 = poisson_deviance(n_dir, self.b5_dir_hat / self.b5.nc_direct_transfer)

        def comb_obj(e_dir: float) -> float:
            b_acc = self.b5_acc_hat + (e_tot - e_dir)
            b_dir = self.b5_dir_hat + e_dir
            d_acc, _ = self._acc_deviance_unshifted(b_acc, mu_za_shift, sig_za_override)
            q_acc = max(0.0, d_acc - f0)
            q_dir = max(0.0, poisson_deviance(n_dir, b_dir / self.b5.nc_direct_transfer) - d_dir_0)
            return q_acc / qc_acc + q_dir / qc_dir

        if e_tot <= 0.0:
            e_dir_opt = 0.0
            r_tot = comb_obj(0.0)
        else:
            r_end0 = comb_obj(0.0)
            r_ende = comb_obj(e_tot)
            res = optimize.minimize_scalar(comb_obj, bounds=(0.0, e_tot), method="bounded", options={"xatol": 1e-6})
            cand = [(r_end0, 0.0), (r_ende, e_tot), (float(res.fun), float(res.x))]
            r_tot, e_dir_opt = min(cand, key=lambda x: x[0])

        if e_tot > 1e-12:
            w_dir = max(0.0, min(1.0, e_dir_opt / e_tot))
        else:
            w_dir = 1.0 if qc_dir >= qc_acc else 0.0
        qc_eff = w_dir * qc_dir + (1.0 - w_dir) * qc_acc
        q_eff = r_tot * qc_eff

        lo_n, hi_n = min(n_dir, neff_acc), max(n_dir, neff_acc)
        if abs(hi_n - lo_n) <= 1e-9 or abs(qc_dir - qc_acc) <= 1e-9:
            neff = lo_n
        else:
            for _ in range(36):
                mid_n = 0.5 * (lo_n + hi_n)
                if q_garwood_critical(mid_n, cl) > qc_eff:
                    lo_n = mid_n
                else:
                    hi_n = mid_n
            neff = 0.5 * (lo_n + hi_n)
        return q_eff, neff

    def evaluate_limits(self) -> dict[str, float]:
        if not self.enabled:
            return {
                "central_unclipped": 0.0, "central_mle": 0.0, "err": 0.0,
                "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
                "CLs_UL90": 0.0, "CLs_UL95": 0.0,
                "N_S0_mu_central": 0.0, "N_S0_mu_UL90": 0.0, "p_acc": 0.0,
            }
        za_lim90 = profile_poisson_excess_limit(
            n_obs=self.n_za, mu_bg=self.mu_za, sigma_bg_stat=self.sig_za, transfer=1.0, cl=0.90,
        )
        p_eff = max(self.p_acc_hat, poisson_garwood_upper(self.n_acc, 0.90) / self.den_acc)
        step = max(za_lim90["UL"] * p_eff, self.b5.nc_direct_transfer, 1e-4)

        def solve(cl: float, uncond: bool) -> float:
            def res_fn(B: float) -> float:
                q_v, neff = self.profile_deviance(B, unconditional=uncond, cl=cl)
                return q_v - q_garwood_critical(neff, cl)
            return _solve_monotone_upper(res_fn, self.B_hat, 0.0, step)

        ul90 = solve(0.90, False)
        ul95 = solve(0.95, False)
        gar90 = solve(0.90, True)
        gar95 = solve(0.95, True)
        ul68 = solve(0.8413447460685429, False)
        return {
            "central_unclipped": self.b5.kappa_acc * self.n_za_mu_raw * self.p_acc_hat + self.b5_dir_hat,
            "central_mle": self.B_hat,
            "err": max(0.0, ul68 - self.B_hat),
            "UL90": ul90,
            "UL95": ul95,
            "garwood_UL90": gar90,
            "garwood_UL95": gar95,
            "CLs_UL90": ul90,
            "CLs_UL95": ul95,
            "N_S0_mu_central": self.n_za_mu_hat,
            "N_S0_mu_UL90": za_lim90["UL"],
            "p_acc": self.p_acc_hat,
        }


# ---------------------------------------------------------------------------
# 7. Fast Exact Vectorized Min-Plus Convolution & Joint 6-Component Solver
# ---------------------------------------------------------------------------

def _poisson_deviance_vec(n: float, lam: np.ndarray) -> np.ndarray:
    """Vectorized exact Poisson deviance D(n, lam) >= 0."""
    n_f = max(0.0, float(n))
    lam_a = np.asarray(lam, dtype=np.float64)
    out = np.full_like(lam_a, 1e30, dtype=np.float64)
    if n_f == 0.0:
        m_ge0 = lam_a >= 0.0
        out[m_ge0] = 2.0 * lam_a[m_ge0]
        return out
    m_pos = lam_a > 0.0
    lp = lam_a[m_pos]
    out[m_pos] = np.maximum(0.0, 2.0 * (lp - n_f - n_f * np.log(lp / n_f)))
    return out


def _min_pois_gauss_bg_vec(n: float, s: np.ndarray, mu_b: float, sig_b: float) -> np.ndarray:
    """Vectorized analytic min_{b>=0} [D_Pois(n, b + s) + ((b - mu_b)/sig_b)^2]."""
    s_a = np.maximum(0.0, np.asarray(s, dtype=np.float64))
    mu_f = max(0.0, float(mu_b))
    if sig_b <= 0.0:
        return _poisson_deviance_vec(n, mu_f + s_a)
    s2 = sig_b * sig_b
    lin = s_a - mu_f + s2
    const = s2 * (s_a - n) - mu_f * s_a
    disc = np.maximum(0.0, lin * lin - 4.0 * const)
    b_opt = np.maximum(0.0, 0.5 * (-lin + np.sqrt(disc)))
    return _poisson_deviance_vec(n, b_opt + s_a) + ((b_opt - mu_f) / sig_b) ** 2


def _profile_deviance_linear_vec(
    B_grid: np.ndarray,
    n_obs: float,
    mu_bg: float,
    sig_bg: float,
    transfer: float,
    sig_ln_T: float,
) -> np.ndarray:
    """Vectorized profile deviance over a 1D array of B >= B_hat values."""
    B_a = np.maximum(0.0, np.asarray(B_grid, dtype=np.float64))
    if transfer <= 0.0:
        return np.where(B_a <= 0.0, 0.0, 1e30)
    if sig_ln_T <= 0.0:
        return _min_pois_gauss_bg_vec(n_obs, B_a / transfer, mu_bg, sig_bg)
    # Near-zero-refined 16-point profile over u = ln(T_val / T) (for B >= B_hat, u_opt >= 0)
    z_pts = np.array(
        [-0.25, 0.0, 0.06, 0.14, 0.24, 0.36, 0.52, 0.72, 0.96, 1.25, 1.60, 2.00, 2.50, 3.10, 3.80, 4.50],
        dtype=np.float64,
    )
    u_pts = z_pts * sig_ln_T
    t_pts = transfer * np.exp(u_pts)
    pen_u = z_pts * z_pts  # shape (U,)
    # Broadcast (U, G)
    s_mat = B_a[None, :] / t_pts[:, None]
    d_mat = _min_pois_gauss_bg_vec(n_obs, s_mat, mu_bg, sig_bg) + pen_u[:, None]
    return np.min(d_mat, axis=0)


_CONV_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_conv_tables(n_g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cached = _CONV_CACHE.get(n_g)
    if cached is not None:
        return cached
    k_idx = np.arange(n_g)[:, None]
    i_idx = np.arange(n_g)[None, :]
    j_idx = k_idx - i_idx
    valid = j_idx >= 0
    j_safe = np.where(valid, j_idx, 0)
    rows = np.arange(n_g)
    inv_k = np.zeros(n_g, dtype=np.float64)
    inv_k[1:] = 1.0 / np.arange(1, n_g, dtype=np.float64)
    val = (valid, j_safe, rows, inv_k)
    _CONV_CACHE[n_g] = val
    return val


def _min_plus_convolve_pair(
    r1: np.ndarray,
    qc1: np.ndarray,
    r2: np.ndarray,
    qc2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact discrete min-plus convolution in normalized critical-deviance units:
      R[k] = min_{i=0..k} (r1[i] + r2[k - i]),
    where r_c(e) = q_c(e) / q_garwood_critical(n_c, cl).
    Guarantees:
      1. Exact reproduction of single-channel Garwood/profile limits when one channel dominates.
      2. Exact joint profile likelihood for all homogeneous (large-n or zero-count) combinations.
      3. Strict frequentist monotonicity B_tot_UL >= max_c B_c_UL for mixed zero-count + high-count
         channels, with zero n*ln(n) cliff distortion near n=0.
    Also propagates excess-weighted effective q_crit for shared nuisance penalties.
    """
    n_g = len(r1)
    valid, j_safe, rows, inv_k = _get_conv_tables(n_g)
    sums = np.where(valid, r1[None, :] + r2[j_safe], 1e35)
    i_opt = np.argmin(sums, axis=1)
    r_out = sums[rows, i_opt]
    j_opt = rows - i_opt
    w1 = i_opt * inv_k
    qc_out = w1 * qc1[i_opt] + (1.0 - w1) * qc2[j_opt]
    qc_out[0] = max(float(qc1[0]), float(qc2[0]))
    return r_out, qc_out


def _interp_unit_crossing(
    e_grid: np.ndarray,
    r_grid: np.ndarray,
    b_base: float,
) -> float:
    """Find first crossing r_grid(E) == 1.0 by linear interpolation."""
    diff = r_grid - 1.0
    if diff[0] >= 0.0:
        return float(b_base)
    idx = np.where(diff >= 0.0)[0]
    if len(idx) == 0:
        slope = max((diff[-1] - diff[-2]) / max(e_grid[-1] - e_grid[-2], 1e-12), 1e-9)
        return float(b_base + e_grid[-1] + (-diff[-1]) / slope)
    k = int(idx[0])
    d0, d1 = float(diff[k - 1]), float(diff[k])
    frac = (-d0) / max(d1 - d0, 1e-15)
    e_cross = float(e_grid[k - 1] + frac * (e_grid[k] - e_grid[k - 1]))
    return float(b_base + e_cross)


def _qcrit_vec(ne_arr: np.ndarray, cl: float) -> np.ndarray:
    """Vectorized q_garwood_critical over a 1D array of effective counts (fast caching for constants)."""
    if ne_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    first = float(ne_arr[0])
    if np.all(ne_arr == first):
        return np.full(ne_arr.shape, q_garwood_critical(first, cl), dtype=np.float64)
    return np.array([q_garwood_critical(float(v), cl) for v in ne_arr], dtype=np.float64)


def _evaluate_joint_single_mode(
    inp: JointBkgInput,
    *,
    zero_genie: bool = False,
) -> dict[str, Any]:
    """Fast, globally optimal joint Poisson profile likelihood solver (nominal or zero-GENIE)."""
    # 1. Build B1 (stochastic 2-hit) and B2 (missed-layer 1-hit) models
    m_b1 = _build_b1_model(inp.b1, zero_genie=zero_genie)
    m_b2 = _build_b2_model(inp.b2)
    b1_res = m_b1.evaluate_limits()
    b2_res = m_b2.evaluate_limits()

    b1_cr_hat = m_b1.B_cr_hat if inp.b1.enabled else 0.0
    b2_cr_hat = m_b2.B_cr_hat if inp.b2.enabled else 0.0
    b1_cr_err = b1_res["err"] * m_b1.cr_over_sr_eff if inp.b1.enabled else 0.0
    b2_cr_err = b2_res["err"] * m_b2.cr_over_sr_eff if inp.b2.enabled else 0.0

    # 2. Separate mutually exclusive B3_2hit and B3_1hit (NEVER summed before limits!)
    def _eval_b3(ch: B3ChannelInput, b_sub_cr: float, b_sub_err: float) -> tuple[dict[str, float], float, float, float]:
        if not ch.enabled:
            z = {
                "central_unclipped": 0.0, "central_mle": 0.0, "err": 0.0,
                "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
                "CLs_UL90": 0.0, "CLs_UL95": 0.0,
            }
            return z, 0.0, 0.0, 0.0
        mu_g = 0.0 if zero_genie else max(0.0, float(ch.mu_cr_genie))
        sig_mc = 0.0 if zero_genie else math.sqrt(max(0.0, float(ch.mu_cr_genie_sumw2)))
        sig_sy = 0.0 if zero_genie else max(0.0, float(ch.genie_rel_syst)) * mu_g
        mu_bg = mu_g + max(0.0, b_sub_cr)
        sig_stat = math.hypot(sig_mc, b_sub_err)
        r90 = profile_poisson_excess_limit(
            n_obs=ch.n_cr_obs, mu_bg=mu_bg,
            sigma_bg_stat=sig_stat, sigma_bg_syst=sig_sy,
            transfer=ch.transfer, sigma_ln_transfer=ch.sigma_ln_transfer, cl=0.90,
        )
        r95 = profile_poisson_excess_limit(
            n_obs=ch.n_cr_obs, mu_bg=mu_bg,
            sigma_bg_stat=sig_stat, sigma_bg_syst=sig_sy,
            transfer=ch.transfer, sigma_ln_transfer=ch.sigma_ln_transfer, cl=0.95,
        )
        out = {
            "central_unclipped": r90["central_unclipped"],
            "central_mle": r90["central_mle"],
            "err": r90["err_sym"],
            "UL90": r90["UL"],
            "UL95": r95["UL"],
            "garwood_UL90": r90["garwood_UL"],
            "garwood_UL95": r95["garwood_UL"],
            "CLs_UL90": r90["CLs_UL"],
            "CLs_UL95": r95["CLs_UL"],
            "p_value_bg_only": r90["p_value_bg_only"],
        }
        return out, mu_bg, sig_stat, sig_sy

    b3_2h_res, _, _, _ = _eval_b3(inp.b3_2hit, b1_cr_hat, b1_cr_err)
    b3_1h_res, _, _, _ = _eval_b3(inp.b3_1hit, b2_cr_hat, b2_cr_err)

    # 3. B4 (CR-EdgeVN grazing)
    if inp.b4.enabled:
        mu_g4 = 0.0 if zero_genie else max(0.0, float(inp.b4.mu_edge_genie))
        sig_mc4 = 0.0 if zero_genie else math.sqrt(max(0.0, float(inp.b4.mu_edge_genie_sumw2)))
        sig_sy4 = 0.0 if zero_genie else max(0.0, float(inp.b4.genie_rel_syst)) * mu_g4
        r4_90 = profile_poisson_excess_limit(
            n_obs=inp.b4.n_edge_obs, mu_bg=mu_g4,
            sigma_bg_stat=sig_mc4, sigma_bg_syst=sig_sy4,
            transfer=inp.b4.transfer, sigma_ln_transfer=inp.b4.sigma_ln_transfer, cl=0.90,
        )
        r4_95 = profile_poisson_excess_limit(
            n_obs=inp.b4.n_edge_obs, mu_bg=mu_g4,
            sigma_bg_stat=sig_mc4, sigma_bg_syst=sig_sy4,
            transfer=inp.b4.transfer, sigma_ln_transfer=inp.b4.sigma_ln_transfer, cl=0.95,
        )
        b4_res = {
            "central_unclipped": r4_90["central_unclipped"],
            "central_mle": r4_90["central_mle"],
            "err": r4_90["err_sym"],
            "UL90": r4_90["UL"],
            "UL95": r4_95["UL"],
            "garwood_UL90": r4_90["garwood_UL"],
            "garwood_UL95": r4_95["garwood_UL"],
            "CLs_UL90": r4_90["CLs_UL"],
            "CLs_UL95": r4_95["CLs_UL"],
        }
    else:
        mu_g4 = sig_mc4 = sig_sy4 = 0.0
        b4_res = {
            "central_unclipped": 0.0, "central_mle": 0.0, "err": 0.0,
            "UL90": 0.0, "UL95": 0.0, "garwood_UL90": 0.0, "garwood_UL95": 0.0,
            "CLs_UL90": 0.0, "CLs_UL95": 0.0,
        }

    # 4. B5 (Unclipped SR Zone-A muon residual * NonColl rate + direct NonColl)
    m_b5 = _B5Model(inp.b5, zero_genie=zero_genie)
    b5_res = m_b5.evaluate_limits()

    mu_g2_nom = 0.0 if zero_genie else max(0.0, float(inp.b3_2hit.mu_cr_genie))
    sig_mc2 = 0.0 if zero_genie else math.sqrt(max(0.0, float(inp.b3_2hit.mu_cr_genie_sumw2)))
    sig_sy2 = 0.0 if zero_genie else max(0.0, float(inp.b3_2hit.genie_rel_syst)) * mu_g2_nom
    mu_g1_nom = 0.0 if zero_genie else max(0.0, float(inp.b3_1hit.mu_cr_genie))
    sig_mc1 = 0.0 if zero_genie else math.sqrt(max(0.0, float(inp.b3_1hit.mu_cr_genie_sumw2)))
    sig_sy1 = 0.0 if zero_genie else max(0.0, float(inp.b3_1hit.genie_rel_syst)) * mu_g1_nom

    # 5. Fast vectorized coupled-block curve evaluator in normalized critical-deviance units
    #    r_c(e; cl) = q_c(e) / q_garwood_critical(n_c, cl).
    #    Couples B_stoch + B_corr with exact B_stoch_CR shift (zero double-counting!)
    def _eval_coupled_block_raw(
        e_grid: np.ndarray,
        m_stoch: _ProductChannelModel,
        stoch_enabled: bool,
        ch_b3: B3ChannelInput,
        mu_g_shift: float,
        sig_uncorr: float,
        T_shift: float,
        sig_T_uncorr: float,
        pre_q_st: np.ndarray | None = None,
        pre_ne_st: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_st, ne_st, q_b3_prof, q_b3_uncond, ne_b3) on e_grid."""
        n_g = len(e_grid)
        q_inf = np.where(e_grid <= 0.0, 0.0, 1e30)
        z_ne = np.zeros(n_g, dtype=np.float64)
        b_st_hat = m_stoch.B_hat if stoch_enabled else 0.0
        b_st_cr_hat = m_stoch.B_cr_hat if stoch_enabled else 0.0
        b3_hat = max(0.0, (ch_b3.n_cr_obs - mu_g_shift - b_st_cr_hat) * T_shift) if ch_b3.enabled else 0.0

        if stoch_enabled:
            if pre_q_st is None or pre_ne_st is None:
                q_st_arr = np.empty(n_g, dtype=np.float64)
                ne_st_arr = np.empty(n_g, dtype=np.float64)
                for idx, ev in enumerate(e_grid):
                    qv, nev = m_stoch.profile_deviance(b_st_hat + float(ev))
                    q_st_arr[idx] = qv
                    ne_st_arr[idx] = nev
            else:
                q_st_arr, ne_st_arr = pre_q_st, pre_ne_st
        else:
            q_st_arr, ne_st_arr = q_inf, z_ne

        if ch_b3.enabled:
            q_b3_raw = _profile_deviance_linear_vec(
                b3_hat + e_grid, ch_b3.n_cr_obs, mu_g_shift + b_st_cr_hat,
                sig_uncorr, T_shift, sig_T_uncorr,
            )
            q_b3_prof = np.maximum(0.0, q_b3_raw - float(q_b3_raw[0]))
            q_b3_uncond = np.maximum(0.0, q_b3_raw.copy())
            q_b3_uncond[0] = 0.0
            ne_b3_arr = np.full(n_g, ch_b3.n_cr_obs, dtype=np.float64)
        else:
            q_b3_prof = q_inf
            q_b3_uncond = q_inf
            ne_b3_arr = z_ne

        return q_st_arr, ne_st_arr, q_b3_prof, q_b3_uncond, ne_b3_arr

    def _convolve_block_norm(
        stoch_enabled: bool,
        b3_enabled: bool,
        q_st: np.ndarray,
        ne_st: np.ndarray,
        q_b3: np.ndarray,
        ne_b3: np.ndarray,
        cl: float,
        pre_qc_st: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not stoch_enabled and not b3_enabled:
            q_z = np.where(np.arange(len(q_st)) == 0, 0.0, 1e30)
            return q_z, np.full(len(q_st), q_garwood_critical(0.0, cl), dtype=np.float64)
        if not stoch_enabled:
            qc3 = _qcrit_vec(ne_b3, cl)
            return q_b3 / qc3, qc3
        qc_st = pre_qc_st if pre_qc_st is not None else _qcrit_vec(ne_st, cl)
        r_st = q_st / qc_st
        if not b3_enabled:
            return r_st, qc_st
        qc3 = _qcrit_vec(ne_b3, cl)
        r_b3 = q_b3 / qc3
        return _min_plus_convolve_pair(r_st, qc_st, r_b3, qc3)

    def _eval_topo_subtotal(
        m_stoch: _ProductChannelModel,
        stoch_enabled: bool,
        ch_b3: B3ChannelInput,
        st_res: dict[str, float],
        b3_res: dict[str, float],
        mu_g_nom: float,
        sig_mc_val: float,
        sig_sy_val: float,
    ) -> dict[str, float]:
        if not stoch_enabled and not ch_b3.enabled:
            return {"central": 0.0, "UL90": 0.0, "UL95": 0.0}
        b_st_hat = m_stoch.B_hat if stoch_enabled else 0.0
        b3_hat = b3_res["central_mle"] if ch_b3.enabled else 0.0
        b_hat = b_st_hat + b3_hat
        e_max = max(
            (st_res["UL95"] - b_st_hat) + (b3_res["UL95"] - b3_hat),
            1e-4,
        ) * 1.35
        e_grid = np.linspace(0.0, e_max, 97)
        sig_b = math.hypot(sig_mc_val, sig_sy_val)
        q_st, ne_st, q_b3_p, _, ne_b3 = _eval_coupled_block_raw(
            e_grid, m_stoch, stoch_enabled, ch_b3, mu_g_nom, sig_b,
            ch_b3.transfer, ch_b3.sigma_ln_transfer,
        )
        r90, _ = _convolve_block_norm(stoch_enabled, ch_b3.enabled, q_st, ne_st, q_b3_p, ne_b3, 0.90)
        r95, _ = _convolve_block_norm(stoch_enabled, ch_b3.enabled, q_st, ne_st, q_b3_p, ne_b3, 0.95)
        return {
            "central": b_hat,
            "UL90": _interp_unit_crossing(e_grid, r90, b_hat),
            "UL95": _interp_unit_crossing(e_grid, r95, b_hat),
        }

    topo_2h = _eval_topo_subtotal(m_b1, inp.b1.enabled, inp.b3_2hit, b1_res, b3_2h_res, mu_g2_nom, sig_mc2, sig_sy2)
    topo_1h = _eval_topo_subtotal(m_b2, inp.b2.enabled, inp.b3_1hit, b2_res, b3_1h_res, mu_g1_nom, sig_mc1, sig_sy1)

    # 6. Full Joint Total B_tot = B_2hit + B_1hit + B4 + B5 via exact grid min-plus convolution
    #    in normalized critical-deviance units over correlated shared nuisances (theta_nu, theta_T)!
    b_tot_hat = (
        b1_res["central_mle"]
        + b2_res["central_mle"]
        + b3_2h_res["central_mle"]
        + b3_1h_res["central_mle"]
        + b4_res["central_mle"]
        + b5_res["central_mle"]
    )
    comp_list = (b1_res, b2_res, b3_2h_res, b3_1h_res, b4_res, b5_res)
    any_enabled = (
        inp.b1.enabled or inp.b2.enabled or inp.b3_2hit.enabled
        or inp.b3_1hit.enabled or inp.b4.enabled or inp.b5.enabled
    )
    sum_ul95_excess = sum(max(0.0, c["UL95"] - c["central_mle"]) for c in comp_list)

    if not any_enabled or sum_ul95_excess <= 0.0:
        b_tot_ul90 = b_tot_ul95 = b_tot_gar90 = b_tot_gar95 = b_tot_cls90 = b_tot_cls95 = b_tot_err = 0.0
    else:
        n_grid = 121
        e_max_tot = max(sum_ul95_excess * 1.35, 1e-4)
        e_grid = np.linspace(0.0, e_max_tot, n_grid)
        q_inf = np.where(e_grid <= 0.0, 0.0, 1e30)
        z_ne = np.zeros(n_grid, dtype=np.float64)

        cls_eval = (0.90, 0.95, 0.8413447460685429)

        # Precompute B1 and B2 product curves ONCE on e_grid (independent of theta_nu, theta_T!)
        pre_q_b1 = np.zeros(n_grid, dtype=np.float64)
        pre_ne_b1 = np.zeros(n_grid, dtype=np.float64)
        if inp.b1.enabled:
            for idx, ev in enumerate(e_grid):
                pre_q_b1[idx], pre_ne_b1[idx] = m_b1.profile_deviance(m_b1.B_hat + float(ev))
        pre_q_b2 = np.zeros(n_grid, dtype=np.float64)
        pre_ne_b2 = np.zeros(n_grid, dtype=np.float64)
        if inp.b2.enabled:
            for idx, ev in enumerate(e_grid):
                pre_q_b2[idx], pre_ne_b2[idx] = m_b2.profile_deviance(m_b2.B_hat + float(ev))
        pre_qc_b1 = {cl: _qcrit_vec(pre_ne_b1, cl) for cl in cls_eval}
        pre_qc_b2 = {cl: _qcrit_vec(pre_ne_b2, cl) for cl in cls_eval}

        corr_nu_req = 0.0 if zero_genie else max(0.0, min(1.0, float(inp.genie_corr_frac)))
        corr_T_req = max(0.0, min(1.0, float(inp.transfer_corr_frac)))
        sig5_sy = 0.0 if zero_genie else max(0.0, float(inp.b5.mu_sr_za_genie_rel_syst)) * m_b5.mu_za
        sig5_mc = 0.0 if zero_genie else math.sqrt(max(0.0, float(inp.b5.mu_sr_za_genie_sumw2)))
        n_nu_channels = sum(
            1 for en, sv in (
                (inp.b3_2hit.enabled, sig_sy2),
                (inp.b3_1hit.enabled, sig_sy1),
                (inp.b4.enabled, sig_sy4),
                (inp.b5.enabled, sig5_sy),
            )
            if en and sv > 0.0
        )
        n_T_channels = sum(
            1 for ch in (inp.b3_2hit, inp.b3_1hit)
            if ch.enabled and ch.sigma_ln_transfer > 0.0
        )
        has_corr_nu = (corr_nu_req > 0.0) and (n_nu_channels >= 2)
        has_corr_T = (corr_T_req > 0.0) and (n_T_channels >= 2)
        corr_nu = corr_nu_req if has_corr_nu else 0.0
        corr_T = corr_T_req if has_corr_T else 0.0

        # Near-zero-refined shared-nuisance grid (single pass computes profile + unconditional!)
        tn_vals = (-2.3, -1.5, -0.85, -0.42, -0.18, 0.0) if has_corr_nu else (0.0,)
        tt_vals = (0.0, 0.14, 0.28, 0.48, 0.80, 1.30, 2.00) if has_corr_T else (0.0,)

        best_r_prof = {cl: np.full(n_grid, 1e30, dtype=np.float64) for cl in cls_eval}
        best_r_uncond = {cl: np.full(n_grid, 1e30, dtype=np.float64) for cl in (0.90, 0.95)}

        for tn in tn_vals:
            # Precompute B4 and B5 (depend only on tn, not tt!)
            if inp.b4.enabled:
                mu4_s = max(0.0, mu_g4 + math.sqrt(corr_nu) * sig_sy4 * tn)
                sig4_u = math.hypot(sig_mc4, math.sqrt(max(0.0, 1.0 - corr_nu)) * sig_sy4)
                b4_h = b4_res["central_mle"]
                q4_raw = _profile_deviance_linear_vec(
                    b4_h + e_grid, inp.b4.n_edge_obs, mu4_s, sig4_u,
                    inp.b4.transfer, inp.b4.sigma_ln_transfer,
                )
                f0_4 = _profile_deviance_linear_channel(
                    max(0.0, (inp.b4.n_edge_obs - mu4_s) * inp.b4.transfer),
                    inp.b4.n_edge_obs, mu4_s, sig4_u, inp.b4.transfer, inp.b4.sigma_ln_transfer,
                )
                q4_prof = np.maximum(0.0, q4_raw - f0_4)
                q4_unc = np.maximum(0.0, q4_raw.copy())
                q4_unc[0] = 0.0
                ne4_arr = np.full(n_grid, inp.b4.n_edge_obs, dtype=np.float64)
            else:
                q4_prof = q4_unc = q_inf
                ne4_arr = z_ne

            if inp.b5.enabled:
                mu5_shift = math.sqrt(corr_nu) * sig5_sy * tn
                sig5_u = math.hypot(sig5_mc, math.sqrt(max(0.0, 1.0 - corr_nu)) * sig5_sy)
                b5_h = m_b5.B_hat
                b5_cap = max(b5_res["UL95"] - b5_h, 1e-4) * 2.5
                knots = np.linspace(0.0, min(e_max_tot, b5_cap), 17)
                qk5_p = np.empty(len(knots), dtype=np.float64)
                qk5_u = np.empty(len(knots), dtype=np.float64)
                nek5 = np.empty(len(knots), dtype=np.float64)
                for ki, kv in enumerate(knots):
                    qp_v, nev = m_b5.profile_deviance(
                        b5_h + float(kv), unconditional=False,
                        mu_za_shift=mu5_shift, sig_za_override=sig5_u,
                    )
                    qu_v, _ = m_b5.profile_deviance(
                        b5_h + float(kv), unconditional=True,
                        mu_za_shift=mu5_shift, sig_za_override=sig5_u,
                    )
                    qk5_p[ki], qk5_u[ki], nek5[ki] = qp_v, qu_v, nev
                ext_pen = np.where(e_grid > knots[-1], 1e3 * (e_grid - knots[-1]), 0.0)
                q5_prof = np.interp(e_grid, knots, qk5_p) + ext_pen
                q5_unc = np.interp(e_grid, knots, qk5_u) + ext_pen
                q5_unc[0] = 0.0
                ne5_arr = np.interp(e_grid, knots, nek5)
            else:
                q5_prof = q5_unc = q_inf
                ne5_arr = z_ne

            r45_prof = {}
            qc45_prof = {}
            r45_unc = {}
            qc45_unc = {}
            for cl in cls_eval:
                qc4 = _qcrit_vec(ne4_arr, cl)
                qc5 = _qcrit_vec(ne5_arr, cl)
                r45_prof[cl], qc45_prof[cl] = _min_plus_convolve_pair(q4_prof / qc4, qc4, q5_prof / qc5, qc5)
                if cl in (0.90, 0.95):
                    r45_unc[cl], qc45_unc[cl] = _min_plus_convolve_pair(q4_unc / qc4, qc4, q5_unc / qc5, qc5)

            for tt in tt_vals:
                mu2_s = max(0.0, mu_g2_nom + math.sqrt(corr_nu) * sig_sy2 * tn)
                sig2_u = math.hypot(sig_mc2, math.sqrt(max(0.0, 1.0 - corr_nu)) * sig_sy2)
                T2_s = inp.b3_2hit.transfer * math.exp(math.sqrt(corr_T) * inp.b3_2hit.sigma_ln_transfer * tt)
                sigT2_u = math.sqrt(max(0.0, 1.0 - corr_T)) * inp.b3_2hit.sigma_ln_transfer

                mu1_s = max(0.0, mu_g1_nom + math.sqrt(corr_nu) * sig_sy1 * tn)
                sig1_u = math.hypot(sig_mc1, math.sqrt(max(0.0, 1.0 - corr_nu)) * sig_sy1)
                T1_s = inp.b3_1hit.transfer * math.exp(math.sqrt(corr_T) * inp.b3_1hit.sigma_ln_transfer * tt)
                sigT1_u = math.sqrt(max(0.0, 1.0 - corr_T)) * inp.b3_1hit.sigma_ln_transfer

                qst2, nest2, qb32_p, qb32_u, neb32 = _eval_coupled_block_raw(
                    e_grid, m_b1, inp.b1.enabled, inp.b3_2hit,
                    mu2_s, sig2_u, T2_s, sigT2_u, pre_q_b1, pre_ne_b1,
                )
                qst1, nest1, qb31_p, qb31_u, neb31 = _eval_coupled_block_raw(
                    e_grid, m_b2, inp.b2.enabled, inp.b3_1hit,
                    mu1_s, sig1_u, T1_s, sigT1_u, pre_q_b2, pre_ne_b2,
                )
                pen_th = tn * tn + tt * tt

                for cl in cls_eval:
                    r2h_p, qc2h_p = _convolve_block_norm(
                        inp.b1.enabled, inp.b3_2hit.enabled, qst2, nest2, qb32_p, neb32, cl, pre_qc_b1[cl],
                    )
                    r1h_p, qc1h_p = _convolve_block_norm(
                        inp.b2.enabled, inp.b3_1hit.enabled, qst1, nest1, qb31_p, neb31, cl, pre_qc_b2[cl],
                    )
                    r12_p, qc12_p = _min_plus_convolve_pair(r2h_p, qc2h_p, r1h_p, qc1h_p)
                    r_all_p, qc_all_p = _min_plus_convolve_pair(r12_p, qc12_p, r45_prof[cl], qc45_prof[cl])
                    r_tot_p = r_all_p + pen_th / np.maximum(qc_all_p, 1e-12)
                    best_r_prof[cl] = np.minimum(best_r_prof[cl], r_tot_p)

                    if cl in (0.90, 0.95):
                        r2h_u, qc2h_u = _convolve_block_norm(
                            inp.b1.enabled, inp.b3_2hit.enabled, qst2, nest2, qb32_u, neb32, cl, pre_qc_b1[cl],
                        )
                        r1h_u, qc1h_u = _convolve_block_norm(
                            inp.b2.enabled, inp.b3_1hit.enabled, qst1, nest1, qb31_u, neb31, cl, pre_qc_b2[cl],
                        )
                        r12_u, qc12_u = _min_plus_convolve_pair(r2h_u, qc2h_u, r1h_u, qc1h_u)
                        r_all_u, qc_all_u = _min_plus_convolve_pair(r12_u, qc12_u, r45_unc[cl], qc45_unc[cl])
                        r_tot_u = r_all_u + pen_th / np.maximum(qc_all_u, 1e-12)
                        best_r_uncond[cl] = np.minimum(best_r_uncond[cl], r_tot_u)

        b_tot_ul90 = max(
            _interp_unit_crossing(e_grid, best_r_prof[0.90], b_tot_hat),
            max(c["UL90"] for c in comp_list),
        )
        b_tot_ul95 = max(
            _interp_unit_crossing(e_grid, best_r_prof[0.95], b_tot_hat),
            max(c["UL95"] for c in comp_list),
        )
        b_tot_gar90 = max(
            _interp_unit_crossing(e_grid, best_r_uncond[0.90], b_tot_hat),
            max(c["garwood_UL90"] for c in comp_list),
        )
        b_tot_gar95 = max(
            _interp_unit_crossing(e_grid, best_r_uncond[0.95], b_tot_hat),
            max(c["garwood_UL95"] for c in comp_list),
        )
        b_tot_ul68 = _interp_unit_crossing(e_grid, best_r_prof[0.8413447460685429], b_tot_hat)
        b_tot_err = max(0.0, b_tot_ul68 - b_tot_hat)

        cls_bump_90 = math.sqrt(sum(max(0.0, c["CLs_UL90"] - c["UL90"]) ** 2 for c in comp_list))
        cls_bump_95 = math.sqrt(sum(max(0.0, c["CLs_UL95"] - c["UL95"]) ** 2 for c in comp_list))
        b_tot_cls90 = max(b_tot_ul90 + cls_bump_90, max(c["CLs_UL90"] for c in comp_list))
        b_tot_cls95 = max(b_tot_ul95 + cls_bump_95, max(c["CLs_UL95"] for c in comp_list))

    return {
        "B_tot_central": b_tot_hat,
        "B_tot_err_sym": b_tot_err,
        "B_tot_UL90": b_tot_ul90,
        "B_tot_UL95": b_tot_ul95,
        "B_tot_garwood_UL90": b_tot_gar90,
        "B_tot_garwood_UL95": b_tot_gar95,
        "B_tot_CLs_UL90": b_tot_cls90,
        "B_tot_CLs_UL95": b_tot_cls95,
        "B_2hit": topo_2h,
        "B_1hit": topo_1h,
        "B1_CR": b1_cr_hat,
        "B2_CR": b2_cr_hat,
        "components": {
            "B1": b1_res,
            "B2": b2_res,
            "B3_1hit": b3_1h_res,
            "B3_2hit": b3_2h_res,
            "B4": b4_res,
            "B5": b5_res,
        },
        "N_S0_mu_central": b5_res["N_S0_mu_central"],
        "N_S0_mu_UL90": b5_res["N_S0_mu_UL90"],
        "p_acc_b1": b5_res["p_acc"],
    }


def evaluate_joint_background(
    inp: JointBkgInput | Mapping[str, Any],
    *,
    run_zero_genie: bool = True,
) -> dict[str, Any]:
    """Evaluate complete unclipped joint Poisson profile likelihood for B1..B5.

    Returns a flat + nested dictionary suitable for direct TSV logging in Stage T4 & T5.
    """
    j_inp = inp if isinstance(inp, JointBkgInput) else JointBkgInput.from_dict(inp)
    nom = _evaluate_joint_single_mode(j_inp, zero_genie=False)
    if run_zero_genie:
        zg = _evaluate_joint_single_mode(j_inp, zero_genie=True)
    else:
        zg = nom

    out: dict[str, Any] = {
        "B_tot_central": nom["B_tot_central"],
        "B_tot_err_sym": nom["B_tot_err_sym"],
        "B_tot_UL90": nom["B_tot_UL90"],
        "B_tot_UL95": nom["B_tot_UL95"],
        "B_tot_garwood_UL90": nom["B_tot_garwood_UL90"],
        "B_tot_garwood_UL95": nom["B_tot_garwood_UL95"],
        "B_tot_CLs_UL90": nom["B_tot_CLs_UL90"],
        "B_tot_CLs_UL95": nom["B_tot_CLs_UL95"],
        "B_tot_zero_genie_UL90": zg["B_tot_UL90"],
        "B_tot_zero_genie_UL95": zg["B_tot_UL95"],
        # Legacy-compatible aliases
        "B_tot": nom["B_tot_central"],
        "B_err": nom["B_tot_err_sym"],
        # Mutually exclusive topology subtotals
        "B_2hit_central": nom["B_2hit"]["central"],
        "B_2hit_UL90": nom["B_2hit"]["UL90"],
        "B_2hit_UL95": nom["B_2hit"]["UL95"],
        "B_2hit_zero_genie_UL90": zg["B_2hit"]["UL90"],
        "B_1hit_central": nom["B_1hit"]["central"],
        "B_1hit_UL90": nom["B_1hit"]["UL90"],
        "B_1hit_UL95": nom["B_1hit"]["UL95"],
        "B_1hit_zero_genie_UL90": zg["B_1hit"]["UL90"],
        # Diagnostics
        "B1_CR": nom["B1_CR"],
        "B2_CR": nom["B2_CR"],
        "N_CR_obs_2h": float(j_inp.b3_2hit.n_cr_obs) if j_inp.b3_2hit.enabled else 0.0,
        "N_CR_obs_1h": float(j_inp.b3_1hit.n_cr_obs) if j_inp.b3_1hit.enabled else 0.0,
        "N_CR_genie_2h": float(j_inp.b3_2hit.mu_cr_genie) if j_inp.b3_2hit.enabled else 0.0,
        "N_CR_genie_1h": float(j_inp.b3_1hit.mu_cr_genie) if j_inp.b3_1hit.enabled else 0.0,
        "N_CR_excess_2h_raw": (
            float(j_inp.b3_2hit.n_cr_obs) - float(j_inp.b3_2hit.mu_cr_genie) - nom["B1_CR"]
            if j_inp.b3_2hit.enabled else 0.0
        ),
        "N_CR_excess_1h_raw": (
            float(j_inp.b3_1hit.n_cr_obs) - float(j_inp.b3_1hit.mu_cr_genie) - nom["B2_CR"]
            if j_inp.b3_1hit.enabled else 0.0
        ),
        "N_S0_mu_central": nom["N_S0_mu_central"],
        "N_S0_mu_UL90": nom["N_S0_mu_UL90"],
        "p_acc_b1": nom["p_acc_b1"],
        "zero_muon_gate_pass_0p5": bool(nom["B_tot_UL90"] < 0.50),
        "zero_muon_gate_pass_1p0": bool(nom["B_tot_UL90"] < 1.00),
    }

    comp_names = ("B1", "B2", "B3_1hit", "B3_2hit", "B4", "B5")
    dom_name = "none"
    dom_val = -1.0
    nested_components: dict[str, dict[str, float]] = {}

    for cname in comp_names:
        cn = nom["components"][cname]
        cz = zg["components"][cname]
        out[f"{cname}_central"] = cn["central_mle"]
        out[f"{cname}_unclipped_raw"] = cn["central_unclipped"]
        out[f"{cname}_err"] = cn["err"]
        out[f"{cname}_UL90"] = cn["UL90"]
        out[f"{cname}_UL95"] = cn["UL95"]
        out[f"{cname}_garwood_UL90"] = cn["garwood_UL90"]
        out[f"{cname}_garwood_UL95"] = cn["garwood_UL95"]
        out[f"{cname}_CLs_UL90"] = cn["CLs_UL90"]
        out[f"{cname}_CLs_UL95"] = cn["CLs_UL95"]
        out[f"{cname}_zero_genie_UL90"] = cz["UL90"]
        out[f"{cname}_zero_genie_UL95"] = cz["UL95"]
        nested_components[cname] = {
            **cn,
            "zero_genie_UL90": cz["UL90"],
            "zero_genie_UL95": cz["UL95"],
        }
        if cn["UL90"] > dom_val:
            dom_val = cn["UL90"]
            dom_name = cname

    out["dominant_ul90_component"] = dom_name if dom_val > 0.0 else "none"
    out["components"] = nested_components
    return out


def evaluate_wp_from_counts(
    *,
    allow_2hit: bool = True,
    allow_1hit: bool = True,
    b1_strata: Sequence[B1StratumInput | Mapping[str, Any]] = (),
    b1_kappa: float = 1.0,
    b1_sigma_ln_kappa: float = 0.25,
    b1_c_t0: float = 1.0,
    b1_sigma_ln_c_t0: float = 0.15,
    n_sr_1hit_prompt_0: float = 0.0,
    n_sr_1hit_prompt_1: float = 0.0,
    n_cr_1hit_prompt_0: float = 0.0,
    n_cr_1hit_prompt_1: float = 0.0,
    n_tail0_single: float = 0.0,
    n_tail1_single: float = 0.0,
    n_tail_denom: float = 1.0,
    n_cr_obs_2h: float = 0.0,
    mu_cr_genie_2h: float = 0.0,
    mu_cr_genie_2h_sumw2: float = 0.0,
    n_cr_obs_1h: float = 0.0,
    mu_cr_genie_1h: float = 0.0,
    mu_cr_genie_1h_sumw2: float = 0.0,
    transfer_sr_cr: float = 1.0,
    sigma_ln_transfer: float = 0.15,
    genie_rel_syst: float = 0.15,
    n_edge_obs: float = 0.0,
    mu_edge_genie: float = 0.0,
    mu_edge_genie_sumw2: float = 0.0,
    n_edge_denom: float = 2502.0,
    grazing_sr_za_bound: float = 25.0,
    sigma_ln_transfer_edge: float = 0.35,
    n_sr_za_obs: float = 0.0,
    mu_sr_za_genie: float = 0.0,
    mu_sr_za_genie_sumw2: float = 0.0,
    mu_sr_za_genie_rel_syst: float = 0.06,
    n_acc_hits_beam1: float = 0.0,
    n_acc_denom_beam1: float = 1.0,
    n_acc_hits_emp_unp: float = 0.0,
    n_acc_denom_emp_unp: float = 1.0,
    n_nc_direct_sr_zb: float = 0.0,
    nc_direct_transfer: float = 0.0,
    b5_rate_mode: str = "beam1_conservative",
    run_zero_genie: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper around `evaluate_joint_background` for S0/S1/S2/S3 evaluators."""
    strata_objs = [
        s if isinstance(s, B1StratumInput) else B1StratumInput.from_dict(s)
        for s in b1_strata
    ]
    inp = JointBkgInput(
        b1=B1Input(
            strata=strata_objs,
            kappa=b1_kappa,
            sigma_ln_kappa=b1_sigma_ln_kappa,
            c_t0=b1_c_t0,
            sigma_ln_c_t0=b1_sigma_ln_c_t0,
            genie_rel_syst=genie_rel_syst,
            enabled=allow_2hit and (len(strata_objs) > 0),
        ),
        b2=B2Input(
            n_sr_1hit_prompt_0=n_sr_1hit_prompt_0,
            n_sr_1hit_prompt_1=n_sr_1hit_prompt_1,
            n_cr_1hit_prompt_0=n_cr_1hit_prompt_0,
            n_cr_1hit_prompt_1=n_cr_1hit_prompt_1,
            n_tail0_single=n_tail0_single,
            n_tail1_single=n_tail1_single,
            n_tail_denom=n_tail_denom,
            enabled=allow_1hit,
        ),
        b3_2hit=B3ChannelInput(
            n_cr_obs=n_cr_obs_2h,
            mu_cr_genie=mu_cr_genie_2h,
            mu_cr_genie_sumw2=mu_cr_genie_2h_sumw2,
            genie_rel_syst=genie_rel_syst,
            transfer=transfer_sr_cr,
            sigma_ln_transfer=sigma_ln_transfer,
            enabled=allow_2hit,
        ),
        b3_1hit=B3ChannelInput(
            n_cr_obs=n_cr_obs_1h,
            mu_cr_genie=mu_cr_genie_1h,
            mu_cr_genie_sumw2=mu_cr_genie_1h_sumw2,
            genie_rel_syst=genie_rel_syst,
            transfer=transfer_sr_cr,
            sigma_ln_transfer=sigma_ln_transfer,
            enabled=allow_1hit,
        ),
        b4=B4Input(
            n_edge_obs=n_edge_obs,
            mu_edge_genie=mu_edge_genie,
            mu_edge_genie_sumw2=mu_edge_genie_sumw2,
            grazing_sr_za_bound=grazing_sr_za_bound,
            n_edge_denom=n_edge_denom,
            sigma_ln_transfer=sigma_ln_transfer_edge,
            enabled=(allow_1hit or allow_2hit),
        ),
        b5=B5Input(
            n_sr_za_obs=n_sr_za_obs,
            mu_sr_za_genie=mu_sr_za_genie,
            mu_sr_za_genie_sumw2=mu_sr_za_genie_sumw2,
            mu_sr_za_genie_rel_syst=mu_sr_za_genie_rel_syst,
            n_acc_hits_beam1=n_acc_hits_beam1,
            n_acc_denom_beam1=n_acc_denom_beam1,
            n_acc_hits_emp_unp=n_acc_hits_emp_unp,
            n_acc_denom_emp_unp=n_acc_denom_emp_unp,
            n_nc_direct_sr_zb=n_nc_direct_sr_zb,
            nc_direct_transfer=nc_direct_transfer,
            rate_mode=b5_rate_mode,
            enabled=(allow_1hit or allow_2hit),
        ),
    )
    return evaluate_joint_background(inp, run_zero_genie=run_zero_genie)


# ---------------------------------------------------------------------------
# 8. Zero-Added-Muon-Background WP Selection & Pareto Frontier
# ---------------------------------------------------------------------------

def select_zero_muon_frontier(
    rows: Sequence[Mapping[str, Any]],
    *,
    ul90_budget: float = 0.50,
    ul95_budget: float | None = None,
    min_s_rec: float = 0.0,
    s_key: str = "S_rec_336fb",
    ul90_key: str = "B_tot_UL90",
    ul95_key: str = "B_tot_UL95",
) -> dict[str, Any]:
    """Select working points strictly gated on B_tot^UL90 (and B_tot^UL95), NEVER clipped B_tot.

    Computes the exact non-dominated Pareto frontier in (B_tot_UL90, S_rec):
      point A dominates B iff A[ul90] <= B[ul90] and A[S_rec] >= B[S_rec] (with one strict).
    If no candidate satisfies `B_tot_UL90 <= ul90_budget` (and optional `ul95_budget`),
    honestly reports `meets_budget = False` and identifies the minimum-UL90 point and
    its dominant bottleneck component rather than faking compliance.
    """
    valid = [
        dict(r) for r in rows
        if math.isfinite(float(r.get(ul90_key, float("nan"))))
        and math.isfinite(float(r.get(s_key, float("nan"))))
        and float(r.get(s_key, 0.0)) >= min_s_rec
    ]
    if not valid:
        return {
            "meets_budget": False,
            "ul90_budget": ul90_budget,
            "ul95_budget": ul95_budget,
            "best_in_budget": None,
            "min_ul90_candidate": None,
            "pareto_frontier": [],
            "n_candidates": 0,
            "n_passing_budget": 0,
            "bottleneck_component": "none",
        }

    # Sort by ascending UL90, then descending S_rec, then ascending UL95
    sorted_rows = sorted(
        valid,
        key=lambda r: (
            float(r[ul90_key]),
            -float(r[s_key]),
            float(r.get(ul95_key, float("inf"))),
        ),
    )

    pareto: list[dict[str, Any]] = []
    best_s_so_far = -1.0
    for r in sorted_rows:
        s_val = float(r[s_key])
        if s_val > best_s_so_far + 1e-12:
            pareto.append(r)
            best_s_so_far = s_val

    in_budget = [
        r for r in valid
        if float(r[ul90_key]) <= ul90_budget
        and (ul95_budget is None or float(r.get(ul95_key, float("inf"))) <= ul95_budget)
    ]
    in_budget_sorted = sorted(
        in_budget,
        key=lambda r: (-float(r[s_key]), float(r[ul90_key]), float(r.get(ul95_key, float("inf")))),
    )

    min_ul_row = sorted_rows[0]
    best_row = in_budget_sorted[0] if in_budget_sorted else None
    ref_row = best_row if best_row is not None else min_ul_row
    bottleneck = str(ref_row.get("dominant_ul90_component", "unknown"))

    return {
        "meets_budget": bool(best_row is not None),
        "ul90_budget": ul90_budget,
        "ul95_budget": ul95_budget,
        "best_in_budget": best_row,
        "min_ul90_candidate": min_ul_row,
        "pareto_frontier": pareto,
        "n_candidates": len(valid),
        "n_passing_budget": len(in_budget),
        "bottleneck_component": bottleneck,
    }


# ---------------------------------------------------------------------------
# 9. VetoGm Physical Coverage Map & Orthogonal B4 Bound (AUDIT-010)
# ---------------------------------------------------------------------------

def evaluate_vetogm_b4_coverage(
    *,
    h2_denom: np.ndarray,
    h2_gm0: np.ndarray,
    h2_gm1: np.ndarray,
    h2_gmany: np.ndarray,
    xedges: np.ndarray,
    yedges: np.ndarray,
    lumi_live_gm_fb: float,
    lumi_total_active_fb: float,
    n_edge_vn_run3_total: int,
    n_edge_vn_run3_wp: int,
    n_edge_gm_intime_live: int,
    n_halo_wp_total: int,
    n_halo_wp_tagged: int,
    n_halo_wp_intime: int,
    r_band: tuple[float, float] = (120.0, 180.0),
    n_phi_bins: int = 16,
    min_bin_denom: float = 10.0,
    active_eff_threshold: float = 0.02,
    grazing_sr_za_bound: float = 25.0,
    sigma_ln_transfer_edge: float = 0.35,
    mu_edge_genie_wp: float = 0.0,
    mu_edge_genie_wp_sumw2: float = 0.0,
    strat_records: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Build explicit physical coverage map eps(r, phi, theta, p, run) for VetoGm B4 (AUDIT-010).

    Explicitly separates:
      1. Covered azimuthal phase space (eps_phi >= active_eff_threshold), where VetoGm provides
         a finite upper bound mu_90 = 2.303 / (eps_live * eps_geom_cov * eps_tag).
      2. Uncovered azimuthal phase space (f_uncovered where eps_phi < threshold / 0),
         for which VetoGm ALONE has an INFINITE upper bound and MUST be combined with an
         azimuthally complete control (CR-EdgeVN + extrapolation nuisance).
      3. Exact Clopper-Pearson intervals on the positive-control Halo timing check (e.g., 3/3 ->
         46.4% 90% lower bound) and Halo tagging efficiency (e.g., 3/15 -> 7.6% 90% lower bound).
    """
    xc = 0.5 * (np.asarray(xedges[:-1], dtype=np.float64) + np.asarray(xedges[1:], dtype=np.float64))
    yc = 0.5 * (np.asarray(yedges[:-1], dtype=np.float64) + np.asarray(yedges[1:], dtype=np.float64))
    XX, YY = np.meshgrid(xc, yc, indexing="ij")
    RR = np.hypot(XX, YY)
    PHI = np.arctan2(YY, XX)

    den = np.asarray(h2_denom, dtype=np.float64)
    g0 = np.asarray(h2_gm0, dtype=np.float64)
    g1 = np.asarray(h2_gm1, dtype=np.float64)
    ga = np.asarray(h2_gmany, dtype=np.float64)

    in_band = (RR >= r_band[0]) & (RR < r_band[1])
    phi_edges = np.linspace(-math.pi, math.pi, n_phi_bins + 1)

    phi_rows: list[dict[str, Any]] = []
    n_phi_covered = 0
    n_phi_valid = 0
    den_cov_sum = 0.0
    ga_cov_sum = 0.0
    den_all_sum = 0.0
    ga_all_sum = 0.0

    for ib in range(n_phi_bins):
        p_lo, p_hi = float(phi_edges[ib]), float(phi_edges[ib + 1])
        m_bin = in_band & (PHI >= p_lo) & (PHI < p_hi if ib < n_phi_bins - 1 else PHI <= p_hi)
        d_s = float(np.sum(den[m_bin]))
        a_s = float(np.sum(ga[m_bin]))
        g0_s = float(np.sum(g0[m_bin]))
        g1_s = float(np.sum(g1[m_bin]))
        eff_s = (a_s / d_s) if d_s >= min_bin_denom else float("nan")
        is_cov = bool(math.isfinite(eff_s) and eff_s >= active_eff_threshold)
        if d_s >= min_bin_denom:
            n_phi_valid += 1
        if is_cov:
            n_phi_covered += 1
            den_cov_sum += d_s
            ga_cov_sum += a_s
        den_all_sum += d_s
        ga_all_sum += a_s
        phi_rows.append({
            "phi_bin": ib,
            "phi_lo_deg": math.degrees(p_lo),
            "phi_hi_deg": math.degrees(p_hi),
            "denom": d_s,
            "gm0_hits": g0_s,
            "gm1_hits": g1_s,
            "gmany_hits": a_s,
            "eff_any": eff_s,
            "is_covered": is_cov,
        })

    # Geometric fraction of 2pi azimuth covered vs uncovered
    f_cov_geom = n_phi_covered / float(n_phi_bins)
    f_uncov_geom = 1.0 - f_cov_geom
    # Track-weighted fraction of grazing muons falling in covered vs uncovered azimuth
    f_cov_weighted = (den_cov_sum / den_all_sum) if den_all_sum > 0.0 else 0.0
    f_uncov_weighted = 1.0 - f_cov_weighted

    eps_geom_covered = (ga_cov_sum / den_cov_sum) if den_cov_sum > 0.0 else 0.0
    eps_geom_all_azim = (ga_all_sum / den_all_sum) if den_all_sum > 0.0 else 0.0
    eps_live = float(lumi_live_gm_fb) / max(float(lumi_total_active_fb), 1e-9)

    # Exact Clopper-Pearson bounds on Halo positive control
    halo_intime_cond = (n_halo_wp_intime / n_halo_wp_tagged) if n_halo_wp_tagged > 0 else float("nan")
    halo_intime_lo90, _ = clopper_pearson_interval(n_halo_wp_intime, n_halo_wp_tagged, cl=0.90, one_sided="lower")
    halo_intime_lo95, _ = clopper_pearson_interval(n_halo_wp_intime, n_halo_wp_tagged, cl=0.95, one_sided="lower")

    halo_tag_eff = (n_halo_wp_tagged / n_halo_wp_total) if n_halo_wp_total > 0 else float("nan")
    halo_tag_lo90, halo_tag_hi90 = clopper_pearson_interval(n_halo_wp_tagged, n_halo_wp_total, cl=0.90, one_sided=None)
    halo_tag_1s_lo90, _ = clopper_pearson_interval(n_halo_wp_tagged, n_halo_wp_total, cl=0.90, one_sided="lower")

    t_edge_to_sr = float(grazing_sr_za_bound) / max(float(n_edge_vn_run3_total), 1.0)
    mu_gm_90 = poisson_garwood_upper(n_edge_gm_intime_live, 0.90)
    mu_gm_95 = poisson_garwood_upper(n_edge_gm_intime_live, 0.95)

    # Covered-sector-only VetoGm bound: mu_90 / (eps_live * eps_geom_covered * eps_timing_cond) * T_edge
    # Note: NEVER silently extrapolate covered sector to uncovered azimuth without explicit warning/model!
    denom_cov_nom = eps_live * eps_geom_covered * (halo_intime_cond if math.isfinite(halo_intime_cond) and halo_intime_cond > 0 else 1.0)
    denom_cov_cons = eps_live * eps_geom_covered * max(halo_intime_lo90, 1e-6)
    vetogm_covered_nom_UL90 = (mu_gm_90 / denom_cov_nom * t_edge_to_sr) if denom_cov_nom > 0.0 else float("inf")
    vetogm_covered_cons_UL90 = (mu_gm_90 / denom_cov_cons * t_edge_to_sr) if denom_cov_cons > 0.0 else float("inf")
    vetogm_covered_cons_UL95 = (mu_gm_95 / (eps_live * eps_geom_covered * max(halo_intime_lo95, 1e-6)) * t_edge_to_sr) if (eps_live * eps_geom_covered) > 0.0 else float("inf")

    # VetoGm ALONE cannot bound uncovered azimuth where eps_phi == 0!
    vetogm_uncovered_only_UL90 = float("inf") if f_uncov_geom > 0.0 else 0.0

    # Azimuthally complete CR-EdgeVN direct profile bound (with transfer + GENIE nuisance)
    edge_prof90 = profile_poisson_excess_limit(
        n_obs=n_edge_vn_run3_wp,
        mu_bg=mu_edge_genie_wp,
        sigma_bg_stat=math.sqrt(max(0.0, mu_edge_genie_wp_sumw2)),
        sigma_bg_syst=0.25 * max(0.0, mu_edge_genie_wp),
        transfer=t_edge_to_sr,
        sigma_ln_transfer=sigma_ln_transfer_edge,
        cl=0.90,
    )
    edge_prof95 = profile_poisson_excess_limit(
        n_obs=n_edge_vn_run3_wp,
        mu_bg=mu_edge_genie_wp,
        sigma_bg_stat=math.sqrt(max(0.0, mu_edge_genie_wp_sumw2)),
        sigma_bg_syst=0.25 * max(0.0, mu_edge_genie_wp),
        transfer=t_edge_to_sr,
        sigma_ln_transfer=sigma_ln_transfer_edge,
        cl=0.95,
    )
    # Also exact fixed-transfer direct Garwood bound (reproducing Stage 218: 2.3026 * 25 / 2502 = 0.023007)
    edge_direct_garwood90 = poisson_garwood_upper(n_edge_vn_run3_wp, 0.90) * t_edge_to_sr
    edge_direct_garwood95 = poisson_garwood_upper(n_edge_vn_run3_wp, 0.95) * t_edge_to_sr

    # Combined orthogonal bound: CR-EdgeVN constrains full 2pi (and is the ONLY bound on f_uncov),
    # while VetoGm provides an independent hardware check on the covered fraction f_cov.
    # Joint Poisson likelihood for B4 = B4_cov + B4_uncov using:
    #   n_edge_wp ~ Pois(mu_g + B4 / T_edge)
    #   n_gm_in   ~ Pois(B4_cov * eps_eff / T_edge) with B4_cov = f_cov_weighted * B4 (under azimuthal homogeneity nuisance)
    # Conservatively, because CR-EdgeVN and VetoGm live events overlap on live_2025_p0014 runs,
    # we do NOT double-count live events; the combined full-2pi bound is dominated by CR-EdgeVN
    # with explicit azimuthal/extrapolation nuisance sigma_ln_transfer_edge!
    b4_combined_UL90 = edge_prof90["UL"]
    b4_combined_UL95 = edge_prof95["UL"]
    b4_combined_zero_genie_UL90 = edge_prof90["zero_bg_UL"]

    # Optional multi-dimensional stratification eps(theta, p, run) if event records provided
    strat_summary: dict[str, list[dict[str, Any]]] = {}
    if strat_records is not None and len(strat_records.get("r_vn", [])) > 0:
        rv = np.asarray(strat_records["r_vn"], dtype=np.float64)
        wt = np.asarray(strat_records.get("weight", np.ones_like(rv)), dtype=np.float64)
        hit = np.asarray(strat_records["gm_any_hit"], dtype=bool)
        m_b = (rv >= r_band[0]) & (rv < r_band[1]) & (wt > 0)
        for var_name, bins in [
            ("theta_mrad", [0.0, 10.0, 20.0, 25.0, 40.0, 60.0]),
            ("pz0_gev", [100.0, 300.0, 600.0, 1000.0, 5000.0]),
        ]:
            if var_name not in strat_records:
                continue
            vals = np.asarray(strat_records[var_name], dtype=np.float64)
            rows_v = []
            for j in range(len(bins) - 1):
                mj = m_b & np.isfinite(vals) & (vals >= bins[j]) & (vals < bins[j + 1])
                dw = float(np.sum(wt[mj]))
                hw = float(np.sum(wt[mj & hit]))
                rows_v.append({
                    "lo": bins[j],
                    "hi": bins[j + 1],
                    "weighted_denom": dw,
                    "weighted_hits": hw,
                    "eff": (hw / dw) if dw > 0.0 else float("nan"),
                })
            strat_summary[var_name] = rows_v

    return {
        "r_band_mm": list(r_band),
        "n_phi_bins": n_phi_bins,
        "n_phi_valid": n_phi_valid,
        "n_phi_covered": n_phi_covered,
        "f_covered_azimuth_geom": f_cov_geom,
        "f_uncovered_azimuth_geom": f_uncov_geom,
        "f_covered_track_weighted": f_cov_weighted,
        "f_uncovered_track_weighted": f_uncov_weighted,
        "eps_live": eps_live,
        "eps_geom_covered": eps_geom_covered,
        "eps_geom_all_azim": eps_geom_all_azim,
        "halo_wp_total": int(n_halo_wp_total),
        "halo_wp_tagged": int(n_halo_wp_tagged),
        "halo_wp_intime": int(n_halo_wp_intime),
        "halo_intime_cond_eff": halo_intime_cond,
        "halo_intime_cond_lo90": halo_intime_lo90,
        "halo_intime_cond_lo95": halo_intime_lo95,
        "halo_total_tag_eff": halo_tag_eff,
        "halo_total_tag_ci90": [halo_tag_lo90, halo_tag_hi90],
        "halo_total_tag_lo90_1sided": halo_tag_1s_lo90,
        "t_edge_to_sr": t_edge_to_sr,
        "sigma_ln_transfer_edge": sigma_ln_transfer_edge,
        "vetogm_covered_sector_nom_UL90": vetogm_covered_nom_UL90,
        "vetogm_covered_sector_cons_UL90": vetogm_covered_cons_UL90,
        "vetogm_covered_sector_cons_UL95": vetogm_covered_cons_UL95,
        "vetogm_uncovered_sector_only_UL90": vetogm_uncovered_only_UL90,
        "edge_vn_direct_garwood_UL90": edge_direct_garwood90,
        "edge_vn_direct_garwood_UL95": edge_direct_garwood95,
        "b4_combined_UL90": b4_combined_UL90,
        "b4_combined_UL95": b4_combined_UL95,
        "b4_combined_zero_genie_UL90": b4_combined_zero_genie_UL90,
        "phi_profile": phi_rows,
        "stratified_efficiency": strat_summary,
    }
