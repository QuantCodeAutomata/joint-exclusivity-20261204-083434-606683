"""Most dangerous m-exclusive structure for a common severity law (Theorem 4.9, Corollary 4.10)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import integrate
from scipy.optimize import brentq

from src.risk import tvar_from_quantile


def super_risk_parameters(q: Sequence[float], c: int) -> tuple[int, float]:
    """(r, t) of Theorem 4.9 for q_1 >= ... >= q_n and cap c = m - 1.

    t_k = (1/(c-k)) sum_{j>k} q_j and r = min{k in {0..c-1}: q_{k+1} <= t_k}, t = t_r.
    """
    q = np.asarray(q, dtype=float)
    n = len(q)
    if not 1 <= c <= n - 1:
        raise ValueError("cap c must satisfy 1 <= c <= n - 1")
    if q.sum() > c + 1e-12:
        raise ValueError("tau must not exceed c")
    for k in range(c):
        t_k = q[k:].sum() / (c - k)
        if q[k] <= t_k + 1e-15:
            r, t = k, float(t_k)
            assert np.all(q[:r] > t - 1e-12) and np.all(q[r:] <= t + 1e-12) and t <= 1 + 1e-12
            return r, t
    raise ValueError("no admissible r found")


def _line_ppf(q_i: float, u: float) -> float:
    """F_i^{-1}(u) for a zero-inflated Exp(1) line with claim probability q_i."""
    return float(np.log(q_i / (1.0 - u))) if u > 1.0 - q_i else 0.0


def super_risk_aggregate_ppf(q: Sequence[float], c: int):
    """Quantile function of S# (co-monotone in U) for Exp(1) severities: sum_{i<=r} F_i^{-1}(u) + (c-r) F_Y^{-1}(v)."""
    q = np.asarray(q, dtype=float)
    r, t = super_risk_parameters(q, c)

    def ppf(u: float) -> float:
        s = sum(_line_ppf(q[i], u) for i in range(r))
        if u > 1.0 - t:
            s += (c - r) * float(np.log(t / (1.0 - u)))
        return s

    return ppf


def super_risk_tvar(q: Sequence[float], c: int, alpha: float) -> float:
    """TVaR_alpha(S#) by quantile integration (Corollary 4.10(b))."""
    q = np.asarray(q, dtype=float)
    r, t = super_risk_parameters(q, c)
    return tvar_from_quantile(super_risk_aggregate_ppf(q, c), alpha, [t, *q[:r]])


def super_risk_tvar_closed_form(q: Sequence[float], c: int, alpha: float) -> float:
    """Closed form for alpha >= 1 - min(t, q_r): log(prod_{i<=r} q_i t^{c-r}) + c (1 + log(1/(1-alpha)))."""
    q = np.asarray(q, dtype=float)
    r, t = super_risk_parameters(q, c)
    if alpha < 1.0 - min(t, *(q[:r] if r else [1.0])):
        raise ValueError("closed form requires alpha above 1 - min(t, q_1..q_r)")
    return float(np.sum(np.log(q[:r])) + (c - r) * np.log(t) + c * (1.0 + np.log(1.0 / (1.0 - alpha))))


def super_risk_stop_loss(q: Sequence[float], c: int, d_grid: Sequence[float]) -> np.ndarray:
    """Pi_{S#}(d) = int_0^1 (S#(u) - d)+ du (S# is non-decreasing in u)."""
    q = np.asarray(q, dtype=float)
    r, t = super_risk_parameters(q, c)
    ppf = super_risk_aggregate_ppf(q, c)
    cuts = sorted({1.0 - t, *(1.0 - q[:r])})
    out = []
    for d in d_grid:
        # S# is increasing: it crosses d at u_d; integrate only above that point
        lo = 0.0
        hi = 1.0 - 1e-15
        if ppf(hi) <= d:
            out.append(0.0)
            continue
        u_d = brentq(lambda u: ppf(u) - d, lo, hi, xtol=1e-14) if ppf(lo) < d else 0.0
        pts = [x for x in cuts if u_d < x < 1.0]
        val, _ = integrate.quad(lambda u: ppf(u) - d, u_d, 1.0, points=pts or None, limit=400, epsabs=1e-12)
        out.append(val)
    return np.array(out)

