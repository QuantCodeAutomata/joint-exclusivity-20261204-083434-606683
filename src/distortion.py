"""Capacities of distorted face severities and distortion risk measures (Section 3.3, Prop. 4.14, Example B.2)."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import integrate

Fn = Callable[[np.ndarray], np.ndarray]


def linear_truncation(a: float, b: float) -> Fn:
    """G(u) = clip((u - a)/(b - a), 0, 1) (Example 3.14)."""
    return lambda u: np.clip((np.asarray(u, float) - a) / (b - a), 0.0, 1.0)


def power_distortion(a: float, b: float, gamma: float) -> Fn:
    """G(u) = ((u - a)/(b - a))^gamma on [a, b], 0 below, 1 above (Example B.2)."""
    return lambda u: np.clip((np.asarray(u, float) - a) / (b - a), 0.0, 1.0) ** gamma


def capacity_grid_scan(fbar: Fn, g: Fn, x_grid: np.ndarray, tol: float = 1e-14) -> float:
    """Formula (3.14): inf over x < y with G(Fbar(x)) > G(Fbar(y)) of (Fbar(x)-Fbar(y))/(G(Fbar(x))-G(Fbar(y))).

    Evaluated on adjacent and all pairs of a grid via the full pairwise ratio matrix (the grid should be moderate
    in size, a few thousand points).
    """
    fb = fbar(x_grid)
    gv = g(fb)
    dg = gv[:, None] - gv[None, :]
    df = fb[:, None] - fb[None, :]
    upper = np.triu(np.ones_like(dg, dtype=bool), k=1) & (dg > tol)
    return float(np.min(df[upper] / dg[upper]))


def capacity_likelihood_ratio(fbar: Fn, g: Fn, x_grid: np.ndarray, tol: float = 1e-14) -> float:
    """Proposition 4.14: G* = (ess sup dQ^G/dmu^+)^{-1}, mu^+ the law of X restricted to (0, inf), Q the law with
    survival G o Fbar.  On a grid the density ratio is the ratio of the probability increments of the two measures."""
    fb = fbar(x_grid)
    gv = g(fb)
    d_mu = -np.diff(fb)
    d_q = -np.diff(gv)
    ok = d_mu > tol
    ratio = d_q[ok] / d_mu[ok]
    return float(1.0 / np.max(ratio))


def power_capacity_prediction(fbar0: float, gamma: float) -> float:
    """G* = Fbar(0)/gamma for gamma > 1 and 0 for gamma < 1 (Example B.2)."""
    return fbar0 / gamma if gamma > 1 else 0.0


def admissibility_rhs(fbar0: Sequence[float], caps: Sequence[float]) -> dict[str, float | bool]:
    """Condition (3.18): sum Fbar_i(0) - 1 <= min{(n-2)/(n-1) sum G_i*, sum G_i* - max G_i*}."""
    n = len(fbar0)
    caps = np.asarray(caps, float)
    lhs = float(np.sum(fbar0) - 1.0)
    rhs1 = (n - 2) / (n - 1) * caps.sum()
    rhs2 = caps.sum() - caps.max()
    return {"lhs": lhs, "rhs_1": float(rhs1), "rhs_2": float(rhs2), "admissible": bool(lhs <= min(rhs1, rhs2) + 1e-12)}


def linear_truncation_conditions(fbar0: Sequence[float], a: Sequence[float]) -> dict[str, float | bool]:
    """Equivalent inequalities: sum Fbar_i(0) + (n-2) sum a_i <= n - 1 and sum a_i + max_i(Fbar_i(0) - a_i) <= 1."""
    n = len(fbar0)
    fbar0, a = np.asarray(fbar0, float), np.asarray(a, float)
    c1 = float(fbar0.sum() + (n - 2) * a.sum())
    c2 = float(a.sum() + np.max(fbar0 - a))
    return {"first": c1, "second": c2, "admissible": bool(c1 <= n - 1 + 1e-12 and c2 <= 1 + 1e-12)}


def power_admissible_tau_bound(n: int, gamma: float) -> float:
    """Largest tau allowed by (3.18) for power distortions with G_i* = Fbar_i(0)/gamma and equal Fbar_i(0) = tau/n:

    tau <= min{gamma (n-1)/(gamma (n-1) - (n-2)), (gamma - max Fbar(0))/(gamma - 1)}, solved for homogeneous lines
    (max Fbar(0) = tau/n), additionally capped by the JE bound n - 1.
    """
    if gamma <= 1:
        return 1.0
    first = gamma * (n - 1) / (gamma * (n - 1) - (n - 2))
    # second: tau - 1 <= (tau/gamma)(1 - 1/n)  with max = tau/n  ->  tau (1 - (n-1)/(n gamma)) <= 1
    second = 1.0 / (1.0 - (n - 1) / (n * gamma))
    return float(min(first, second, n - 1))


def distortion_risk_measure(fbar: Fn, g: Fn, upper: float) -> float:
    """rho_G(X) = int_0^inf G(Fbar(x)) dx (Wang 1996), on [0, upper]."""
    val, _ = integrate.quad(lambda x: float(g(fbar(np.array([x])))[0]), 0.0, upper, limit=400)
    return val


def range_value_at_risk(ppf: Callable[[float], float], lo: float, hi: float) -> float:
    """(hi - lo)^{-1} int_lo^hi F^{-1}(u) du."""
    val, _ = integrate.quad(ppf, lo, hi, limit=400)
    return val / (hi - lo)
