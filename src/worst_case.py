"""Worst-case TVaR under a cap on simultaneous threshold exceedances (Theorem 4.12, eq. (4.9)).

W_c(alpha) = (1/(1-alpha)) max { sum_i g_i(lambda_i) : lambda_i in Lambda_i, sum_i lambda_i <= c (1-alpha) },
g_i(lambda) = int_{1-lambda}^1 F_i^{-1}(u) du + int_{1-p_i-(1-alpha)+lambda}^{1-p_i} F_i^{-1}(u) du,
Lambda_i = [(p_i - alpha)_+, min{p_i, 1-alpha}].
"""

from __future__ import annotations

from typing import Sequence

import cvxpy as cp
import numpy as np
from scipy.optimize import brentq

from src.risk import compound_binomial_mixture_general, gamma_mixture_tvar


class ZeroInflatedExp:
    """Marginal with atom 1 - q at zero and unit-mean exponential tail: Fbar(x) = q exp(-x) (q = 1: Exp(1)).

    F^{-1}(u) = log(q/(1-u)) for u > 1 - q and 0 otherwise.
    """

    def __init__(self, q: float) -> None:
        if not 0 < q <= 1:
            raise ValueError("q must lie in (0, 1]")
        self.q = q

    def ppf(self, u: float) -> float:
        if u >= 1.0:
            return float('inf')
        return float(np.log(self.q / (1.0 - u))) if u > 1.0 - self.q else 0.0

    def H(self, s: float) -> float:
        """H(s) = int_{1-s}^1 F^{-1}(u) du = s(log(q/s) + 1) for s <= q, constant (= q) beyond."""
        s = min(s, self.q)
        return 0.0 if s <= 0 else float(s * (np.log(self.q / s) + 1.0))

    def int_ppf(self, a: float, b: float) -> float:
        """int_a^b F^{-1}(u) du."""
        return self.H(1.0 - a) - self.H(1.0 - b)

    def level_exceed_prob(self, level: float) -> float:
        return float(self.q * np.exp(-level))


def lambda_bounds(p: float, alpha: float) -> tuple[float, float]:
    """Lambda_i = [(p_i - alpha)_+, min{p_i, 1 - alpha}]."""
    return max(p - alpha, 0.0), min(p, 1.0 - alpha)


def g_function(marg: ZeroInflatedExp, p: float, alpha: float, lam: float) -> float:
    """g_i(lambda) of Theorem 4.12."""
    return marg.int_ppf(1.0 - lam, 1.0) + marg.int_ppf(1.0 - p - (1.0 - alpha) + lam, 1.0 - p)


def g_derivative(marg: ZeroInflatedExp, p: float, alpha: float, lam: float) -> float:
    """g_i'(lambda) = F^{-1}(1 - lambda) - F^{-1}(1 - p - (1 - alpha) + lambda); non-increasing in lambda."""
    return marg.ppf(1.0 - lam) - marg.ppf(1.0 - p - (1.0 - alpha) + lam)


def _lambda_given_multiplier(marg, p: float, alpha: float, mu: float) -> float:
    lo, hi = lambda_bounds(p, alpha)
    if g_derivative(marg, p, alpha, lo + 1e-15) <= mu:
        return lo
    if g_derivative(marg, p, alpha, hi - 1e-15) >= mu:
        return hi
    return brentq(lambda x: g_derivative(marg, p, alpha, x) - mu, lo + 1e-15, hi - 1e-15, xtol=1e-16)


def water_filling(margs: Sequence[ZeroInflatedExp], p: Sequence[float], alpha: float, c: float) -> dict:
    """KKT water-filling: equalise marginal gains g_i' across lines strictly inside Lambda_i.

    Returns the optimal lambda, the multiplier mu (0 if the budget does not bind) and W_c(alpha).
    """
    budget = c * (1.0 - alpha)
    bounds = [lambda_bounds(pi, alpha) for pi in p]
    if sum(b[0] for b in bounds) > budget + 1e-15:
        raise ValueError("lower bounds exceed the budget c(1-alpha): infeasible cap")
    top = np.array([_lambda_given_multiplier(m, pi, alpha, 0.0) for m, pi in zip(margs, p)])
    if top.sum() <= budget + 1e-15:
        lam, mu = top, 0.0
    else:
        mu_hi = max(g_derivative(m, pi, alpha, b[0] + 1e-15) for m, pi, b in zip(margs, p, bounds))

        def excess(mu_: float) -> float:
            return sum(_lambda_given_multiplier(m, pi, alpha, mu_) for m, pi in zip(margs, p)) - budget

        mu = brentq(excess, 0.0, mu_hi, xtol=1e-14)
        lam = np.array([_lambda_given_multiplier(m, pi, alpha, mu) for m, pi in zip(margs, p)])
    value = sum(g_function(m, pi, alpha, li) for m, pi, li in zip(margs, p, lam)) / (1.0 - alpha)
    return {"lambda": lam, "mu": float(mu), "W": float(value)}


def solve_cvxpy(margs: Sequence[ZeroInflatedExp], p: Sequence[float], alpha: float, c: float) -> dict:
    """Independent cross-check of (4.9) with cvxpy, using the entropy form of the exponential quantile integrals."""
    n = len(margs)
    lam = cp.Variable(n)

    def H(m: ZeroInflatedExp, s):
        return s * np.log(m.q) + cp.entr(s) + s

    terms = []
    constraints = [cp.sum(lam) <= c * (1.0 - alpha)]
    for i, (m, pi) in enumerate(zip(margs, p)):
        lo, hi = lambda_bounds(pi, alpha)
        if pi + (1.0 - alpha) > m.q or hi > m.q:
            raise ValueError("entropy form requires p + (1 - alpha) <= q")
        constraints += [lam[i] >= lo, lam[i] <= hi]
        terms.append(H(m, lam[i]) + H(m, pi + (1.0 - alpha) - lam[i]) - m.H(pi))
    prob = cp.Problem(cp.Maximize(sum(terms)), constraints)
    prob.solve(solver=cp.CLARABEL)
    return {"lambda": np.asarray(lam.value).ravel(), "W": float(prob.value) / (1.0 - alpha)}


def independence_tvar_compound(margs: Sequence[ZeroInflatedExp], alpha: float, level: float | None = None) -> float:
    """TVaR_alpha of an independent sum of zero-inflated exponentials (exact mixture of Gamma(k) over the count k).

    With ``level`` given, the losses are replaced by the excesses (X_i - level)+ (memoryless: claim prob q e^{-level},
    Exp(1) severity).
    """
    probs = [m.q if level is None else m.level_exceed_prob(level) for m in margs]
    w, k = compound_binomial_mixture_general(probs)
    return gamma_mixture_tvar(w, k, alpha)


def comonotone_tvar(margs: Sequence[ZeroInflatedExp], alpha: float) -> float:
    """TVaR of the co-monotonic sum: sum_i (1/(1-alpha)) int_alpha^1 F_i^{-1}(u) du."""
    return float(sum(m.int_ppf(alpha, 1.0) for m in margs) / (1.0 - alpha))


def excess_worst_case(p_total: float, c: int, alpha: float) -> float:
    """Worst-case TVaR of the total excess for unit-mean exponential excesses with total exceedance probability
    sum p_i (Corollary 4.10(b)): c (1 + log(p_total / (c (1-alpha))))."""
    p_two = p_total / c
    return float(c * (1.0 + np.log(p_two / (1.0 - alpha))))
