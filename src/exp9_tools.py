"""Helpers for exp_9 (and reused by exp_10/exp_11): Prop. 4.1 criterion, Example 4.5 exact moments and TVaR, MC errors."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import integrate, optimize


def exclusive_above_admissible(p_exceed: Sequence[float], m: int) -> bool:
    """Proposition 4.1: an m-exclusive-above-l vector with these exceedance probabilities exists iff sum p_i <= m - 1."""
    return float(np.sum(p_exceed)) <= m - 1 + 1e-12


def tvar_mc_se(sample: np.ndarray, alpha: float) -> float:
    """Standard error of the sample TVaR via Rockafellar-Uryasev: sd((S - VaR)+) / ((1 - alpha) sqrt(N))."""
    var = float(np.quantile(sample, alpha))
    return float(np.std(np.maximum(sample - var, 0.0)) / ((1.0 - alpha) * np.sqrt(len(sample))))


def stop_loss_mc_se(sample: np.ndarray, d: float) -> float:
    """Standard error of the sample stop-loss premium at retention d."""
    return float(np.std(np.maximum(sample - d, 0.0)) / np.sqrt(len(sample)))


# --------------------------------------------------------------------------- Example 4.5 (exact)
def _w_density(level: float):
    """Density of W ~ Exp(1) | W <= level."""
    norm = 1.0 - np.exp(-level)
    return lambda w: np.exp(-w) / norm


def example45_moments(level: float) -> dict[str, float]:
    """Exact Pearson and Spearman correlation of two units of Example 4.5 (n = 3, exceedance probability e^{-level} each).

    A pair shares W in a fraction 1 - 2p of years (both W, p = e^{-level}) and has one severe, one W in the rest.
    Spearman = 12 E[F(X_i) F(X_j)] - 3 with F(W) ~ U(0, 1-p) and F(severe) ~ U(1-p, 1).
    """
    p = float(np.exp(-level))
    f = _w_density(level)
    ew = integrate.quad(lambda w: w * f(w), 0, level)[0]
    ew2 = integrate.quad(lambda w: w * w * f(w), 0, level)[0]
    e_sev = level + 1.0
    exy = (1 - 2 * p) * ew2 + 2 * p * ew * e_sev
    u_w, u_w2, u_sev = (1 - p) / 2, (1 - p) ** 2 / 3, (1 + (1 - p)) / 2
    euu = (1 - 2 * p) * u_w2 + 2 * p * u_w * u_sev
    return {"pearson": exy - 1.0, "spearman": 12 * euu - 3}


def example45_tvar_exact(level: float, alpha: float, n: int = 3) -> float:
    """Exact TVaR_alpha of S in Example 4.5: S = nW w.p. 1 - np, and S = level + E + (n-1)W on each of n slices of mass p."""
    p = float(np.exp(-level))
    f = _w_density(level)

    def tail(s: float) -> float:
        base = integrate.quad(lambda w: f(w) * (n * w > s), 0, level, points=[s / n] if 0 < s / n < level else None)[0]
        slice_ = integrate.quad(lambda w: f(w) * min(1.0, np.exp(-(s - level - (n - 1) * w))), 0, level, limit=200)[0]
        return (1 - n * p) * base + n * p * slice_

    def stop_loss(s: float) -> float:
        base = integrate.quad(lambda w: f(w) * max(n * w - s, 0.0), 0, level, points=[s / n] if 0 < s / n < level else None)[0]

        def inner(w: float) -> float:
            z = s - level - (n - 1) * w
            return f(w) * (np.exp(-z) if z >= 0 else 1.0 - z)

        slice_ = integrate.quad(inner, 0, level, limit=200)[0]
        return (1 - n * p) * base + n * p * slice_

    var = optimize.brentq(lambda s: tail(s) - (1.0 - alpha), 0.0, n * level + 40.0, xtol=1e-13)
    return var + stop_loss(var) / (1.0 - alpha)
