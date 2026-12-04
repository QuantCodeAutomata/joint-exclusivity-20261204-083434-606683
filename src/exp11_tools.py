"""Helpers for exp_11: moments of S# and exact stop-loss curves of c-capped competitors with a common Exp(1) severity."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import integrate

from src.exp10_tools import comonotone_severity_stop_loss, mixture_curve, size_mixture
from src.patterns import Pattern
from src.super_risk import super_risk_aggregate_ppf, super_risk_parameters


def super_risk_variance(q: Sequence[float], c: int) -> float:
    """Var(S#) = int_0^1 S#(u)^2 du - tau^2 by quadrature of the quantile function (Theorem 4.9)."""
    q = np.asarray(q, dtype=float)
    r, t = super_risk_parameters(q, c)
    ppf = super_risk_aggregate_ppf(q, c)
    pts = sorted({1.0 - t, *(1.0 - q[:r])})
    second, _ = integrate.quad(lambda u: ppf(u) ** 2, 0.0, 1.0, points=pts, limit=400, epsabs=1e-12, epsrel=1e-12)
    return float(second - q.sum() ** 2)


def competitor_stop_loss(patterns: Sequence[Pattern], probs: Sequence[float], n: int, d: np.ndarray) -> dict[str, np.ndarray]:
    """Exact Pi_S(d) of a pattern law dressed with the common Exp(1) severity: independent severities (S | |A| = k is
    Gamma(k)) and one shared severity (S = |A| Y)."""
    w, k = size_mixture(patterns, probs, n)
    return {"independent severities": mixture_curve((w, k), d), "common severity": comonotone_severity_stop_loss(w, k, d)}
