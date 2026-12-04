"""Stop-loss premiums, TVaR and mixture aggregates (Sections 2.1 and 4.2)."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import integrate, optimize, stats

Ppf = Callable[[float], float]


# --------------------------------------------------------------------------- sample estimators
def stop_loss_curve(sample: np.ndarray, d_grid: Sequence[float]) -> np.ndarray:
    """Pi_Z(d) = E[(Z - d)+] on a grid, from a sample (sorted prefix sums, O(N log N))."""
    z = np.sort(np.asarray(sample, dtype=float))
    tail_sum = np.concatenate([np.cumsum(z[::-1])[::-1], [0.0]])
    d = np.asarray(d_grid, dtype=float)
    pos = np.searchsorted(z, d, side="right")
    return (tail_sum[pos] - d * (len(z) - pos)) / len(z)


def tvar_sample(sample: np.ndarray, alpha: float) -> float:
    """TVaR_alpha of a sample: average of the largest (1 - alpha) fraction (fractional weight on the boundary)."""
    z = np.sort(np.asarray(sample, dtype=float))[::-1]
    k = (1.0 - alpha) * len(z)
    full = int(np.floor(k))
    return float((z[:full].sum() + (k - full) * (z[full] if full < len(z) else 0.0)) / k)


# --------------------------------------------------------------------------- quantile integrals
def tvar_from_quantile(ppf: Ppf, alpha: float, breakpoints: Sequence[float] = ()) -> float:
    """TVaR_alpha(Z) = (1/(1-alpha)) int_alpha^1 F^{-1}(u) du by quadrature in v = 1 - u."""
    upper = 1.0 - alpha
    pts = sorted(b for b in breakpoints if 0.0 < b < upper)
    val, _ = integrate.quad(lambda v: ppf(1.0 - v), 0.0, upper, points=pts or None, limit=400, epsabs=1e-12, epsrel=1e-12)
    return val / upper


def zero_inflated_exp_ppf(q: float) -> Ppf:
    """Quantile function of X = 0 w.p. 1 - q, Exp(1) otherwise: F^{-1}(u) = log(q/(1-u)) for u > 1 - q."""
    return lambda u: float(np.log(q / (1.0 - u))) if u > 1.0 - q else 0.0


# --------------------------------------------------------------------------- Gamma mixtures
def gamma_mixture_stop_loss(weights: Sequence[float], shapes: Sequence[int], d: float | np.ndarray) -> np.ndarray:
    """Pi_S(d) of S = Gamma(k, 1) w.p. w_k (shape 0 = atom at 0), d >= 0; Pi_{Gamma(k)}(d) = k sf_{k+1}(d) - d sf_k(d)."""
    d = np.asarray(d, dtype=float)
    out = np.zeros_like(d)
    for w, k in zip(weights, shapes):
        if k > 0:
            out = out + w * (k * stats.gamma.sf(d, k + 1) - d * stats.gamma.sf(d, k))
    return out


def gamma_mixture_cdf(weights: Sequence[float], shapes: Sequence[int], x: float) -> float:
    """CDF of the Gamma mixture (shape 0 = atom at 0)."""
    return float(sum(w * (1.0 if k == 0 else stats.gamma.cdf(x, k)) for w, k in zip(weights, shapes)))


def gamma_mixture_moments(weights: Sequence[float], shapes: Sequence[int]) -> tuple[float, float]:
    """Mean and variance of the Gamma(k, 1) mixture: E S = sum w k, E S^2 = sum w k (k + 1)."""
    w, k = np.asarray(weights, float), np.asarray(shapes, float)
    mean = float(np.sum(w * k))
    return mean, float(np.sum(w * k * (k + 1)) - mean**2)


def gamma_mixture_var_at_risk(weights: Sequence[float], shapes: Sequence[int], alpha: float) -> float:
    """Left-continuous alpha-quantile of the Gamma mixture."""
    hi = 10.0 + 10.0 * max(shapes)
    return float(optimize.brentq(lambda x: gamma_mixture_cdf(weights, shapes, x) - alpha, 0.0, hi, xtol=1e-13))


def gamma_mixture_tvar(weights: Sequence[float], shapes: Sequence[int], alpha: float) -> float:
    """TVaR_alpha = VaR_alpha + Pi(VaR_alpha)/(1 - alpha) (Rockafellar-Uryasev), exact for the mixture."""
    var = gamma_mixture_var_at_risk(weights, shapes, alpha)
    return var + float(gamma_mixture_stop_loss(weights, shapes, var)) / (1.0 - alpha)


def compound_binomial_mixture(n: int, p: float) -> tuple[np.ndarray, np.ndarray]:
    """S = sum of N ~ Binomial(n, p) iid Exp(1) losses: Gamma(k) mixture with weights binom(n, p; k)."""
    k = np.arange(n + 1)
    return stats.binom.pmf(k, n, p), k


def compound_binomial_mixture_general(probs: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Independent claim indicators with probabilities ``probs`` and iid Exp(1) losses: Gamma(k) mixture with the
    Poisson-binomial weights of the claim count."""
    pmf = np.array([1.0])
    for pi in probs:
        pmf = np.convolve(pmf, [1.0 - pi, pi])
    return pmf, np.arange(len(pmf))


def two_point_exponential_tvar(c: float, p: float, alpha: float) -> float:
    """TVaR_alpha of S = c Y w.p. p, 0 otherwise (Y ~ Exp(1)), for 1 - alpha <= p: c (1 + log(p/(1-alpha)))."""
    if 1.0 - alpha > p:
        raise ValueError("requires 1 - alpha <= p")
    return float(c * (1.0 + np.log(p / (1.0 - alpha))))


# --------------------------------------------------------------------------- order checks
def convex_order_holds(pi_small: np.ndarray, pi_large: np.ndarray, tol: float) -> bool:
    """Stop-loss ordering Pi_small(d) <= Pi_large(d) + tol on a grid (equal means assumed)."""
    return bool(np.all(np.asarray(pi_small) <= np.asarray(pi_large) + tol))
