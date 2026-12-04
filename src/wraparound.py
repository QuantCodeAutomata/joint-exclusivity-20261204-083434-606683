"""Wrap-around (clock) construction of exclusive vectors (paper Lemma 3.1, Theorem 3.2, Prop. 3.17).

Arcs of lengths ``w_i`` are laid end to end on a circle of circumference ``omega``;
a point ``theta`` selects the lines whose arc contains it.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

TOL = 1e-12


def tau_of(q: Sequence[float]) -> float:
    """tau = sum_i Fbar_i(0) (Section 2.1)."""
    return float(np.sum(q))


def floor_tau(tau: float) -> int:
    """floor(tau) robust to floating-point sums such as 1.9999999999999998."""
    return int(math.floor(tau + TOL))


def ceil_tau(tau: float) -> int:
    """ceil(tau) robust to floating-point sums."""
    return int(math.ceil(tau - TOL))


def je_admissible(q: Sequence[float]) -> bool:
    """Existence criterion of Theorem 3.2: tau <= n - 1."""
    return tau_of(q) <= len(q) - 1 + TOL


def m_exclusive_admissible(q: Sequence[float], m: int) -> bool:
    """Level-wise existence criterion of Theorem 3.16: tau <= m - 1 (2 <= m <= n)."""
    if not 2 <= m <= len(q):
        raise ValueError("m must satisfy 2 <= m <= n")
    return tau_of(q) <= m - 1 + TOL


def arc_starts(w: Sequence[float]) -> np.ndarray:
    """Left end points sigma_{i-1} = w_1 + ... + w_{i-1} of the arcs (Lemma 3.1)."""
    return np.concatenate([[0.0], np.cumsum(np.asarray(w, dtype=float))[:-1]])


def arc_membership(theta: np.ndarray, w: Sequence[float], omega: float = 1.0) -> np.ndarray:
    """Boolean matrix (len(theta), n) with entry 1{theta in R_i}, R_i = [sigma_{i-1}, sigma_i) mod omega."""
    w = np.asarray(w, dtype=float)
    if np.any(w < 0) or np.any(w > omega + TOL):
        raise ValueError("arc lengths must lie in [0, omega]")
    starts = arc_starts(w)
    return np.mod(theta[:, None] - starts[None, :], omega) < w[None, :]


def coverage_count(theta: np.ndarray, w: Sequence[float], omega: float = 1.0) -> np.ndarray:
    """Number of arcs covering each theta, kappa(theta) = sum_i 1{theta in R_i}."""
    return arc_membership(theta, w, omega).sum(axis=1)


def exact_coverage_measure(w: Sequence[float], omega: float = 1.0) -> dict[int, float]:
    """Exact Lebesgue measure of {theta in [0, omega): kappa(theta) = k} by arc arithmetic."""
    w = np.asarray(w, dtype=float)
    starts = arc_starts(w)
    ends = starts + w
    pts = np.concatenate([[0.0, omega], np.mod(starts, omega), np.mod(ends, omega)])
    pts = np.unique(np.round(pts, 14))
    pts = pts[(pts >= 0) & (pts <= omega)]
    mids = 0.5 * (pts[:-1] + pts[1:])
    lengths = np.diff(pts)
    counts = coverage_count(mids, w, omega)
    out: dict[int, float] = {}
    for k, length in zip(counts, lengths):
        out[int(k)] = out.get(int(k), 0.0) + float(length)
    return out


def wraparound_claim_count_law(q: Sequence[float]) -> dict[int, float]:
    """Two-point law of kappa* in {floor(tau), ceil(tau)} (Theorem 3.2): P(ceil) = tau - floor(tau)."""
    tau = tau_of(q)
    lo, hi = floor_tau(tau), ceil_tau(tau)
    if lo == hi:
        return {lo: 1.0}
    return {lo: 1.0 - (tau - lo), hi: tau - lo}


def minimal_claim_count_variance(tau: float) -> float:
    """Var(kappa*) = (tau - floor(tau)) (ceil(tau) - tau) (Theorem 3.2)."""
    return (tau - floor_tau(tau)) * (ceil_tau(tau) - tau)


def maximal_claim_count_variance(tau: float, m: int) -> float:
    """Var(kappa#_m) = tau (m - 1 - tau) (Proposition 3.17)."""
    return tau * (m - 1 - tau)


def sharp_circle_length(q: Sequence[float], m: int) -> float:
    """omega = tau/(m-1), the circumference of the most concentrated construction X# (Prop. 3.17)."""
    return tau_of(q) / (m - 1)


def sharp_admissible(q: Sequence[float], m: int) -> bool:
    """X# exists iff max_i Fbar_i(0) <= tau/(m-1) (Proposition 3.17)."""
    return float(np.max(q)) <= sharp_circle_length(q, m) + TOL


def pair_count_bounds(tau: float, m: int) -> tuple[float, float]:
    """Bounds on the expected number of jointly hit pairs (after Proposition 3.17)."""
    f = floor_tau(tau)
    return f * (2 * tau - f - 1) / 2.0, tau * (m - 2) / 2.0
