"""Exact pattern-law utilities for the m-exclusivity experiment (Section 3.4, eq. (4.3))."""

from __future__ import annotations

import itertools
from math import comb
from typing import Callable, Sequence

import numpy as np

from src.inclusion_exclusion import zero_outside
from src.patterns import Pattern
from src.wraparound import arc_membership, sharp_circle_length

COUNT_FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "k^2": lambda k: k ** 2.0,
    "exp(k)": np.exp,
    "(k-2)+": lambda k: np.maximum(k - 2.0, 0.0),
    "k(k-1)/2": lambda k: k * (k - 1.0) / 2.0,
}


def circle_pattern_law(q: Sequence[float], omega: float) -> tuple[list[Pattern], np.ndarray]:
    """Exact pattern law of theta ~ U[0,1) with arcs q_i tiled on a circle of circumference omega <= 1.

    omega = 1 gives the wrap-around X*; omega = tau/(m-1) gives X# (nothing is covered for theta >= omega).
    """
    q = np.asarray(q, dtype=float)
    starts = np.concatenate([[0.0], np.cumsum(q)[:-1]])
    raw = np.concatenate([[0.0], np.mod(starts, omega), np.mod(starts + q, omega)])
    pts = np.unique(np.append(np.clip(np.round(raw, 12), 0.0, omega), omega))
    mids = 0.5 * (pts[:-1] + pts[1:])
    masks = arc_membership(mids, q, omega)
    law: dict[Pattern, float] = {}
    for mk, length in zip(masks, np.diff(pts)):
        pat = tuple(int(i) for i in np.flatnonzero(mk))
        law[pat] = law.get(pat, 0.0) + float(length)
    if omega < 1.0:
        law[()] = law.get((), 0.0) + 1.0 - omega
    return list(law), np.array(list(law.values()))


def sharp_pattern_law(q: Sequence[float], m: int) -> tuple[list[Pattern], np.ndarray]:
    """Exact pattern law of X# (Proposition 3.17)."""
    return circle_pattern_law(q, sharp_circle_length(q, m))


def count_expectation(patterns: Sequence[Pattern], probs: np.ndarray, f: Callable[[np.ndarray], np.ndarray]) -> float:
    """E f(|A|) = sum_I p_I f(|I|)."""
    return float(np.dot(probs, f(np.array([len(p) for p in patterns], dtype=float))))


def count_variance(patterns: Sequence[Pattern], probs: np.ndarray) -> float:
    """Var(|A|) under the pattern law."""
    return count_expectation(patterns, probs, lambda k: k ** 2) - count_expectation(patterns, probs, lambda k: k) ** 2


def marginals(n: int, patterns: Sequence[Pattern], probs: np.ndarray) -> np.ndarray:
    """P(X_i > 0) for every line."""
    return np.array([sum(p for pat, p in zip(patterns, probs) if i in pat) for i in range(n)])


def joint_probability(patterns: Sequence[Pattern], probs: np.ndarray, subset: Sequence[int]) -> float:
    """P(all lines of ``subset`` are active)."""
    return float(sum(p for pat, p in zip(patterns, probs) if set(subset) <= set(pat)))


def third_moment_exact(patterns: Sequence[Pattern], probs: np.ndarray, mom: Sequence[float]) -> float:
    """E[S^3] for independent severities with raw moments ``mom`` = (E Y, E Y^2, E Y^3) (same for every line)."""
    m1, m2, m3 = mom
    out = 0.0
    for pat, p in zip(patterns, probs):
        k = len(pat)
        out += p * (k * m3 + 3 * k * (k - 1) * m2 * m1 + k * (k - 1) * (k - 2) * m1 ** 3)
    return float(out)


def third_moment_pair_formula(n: int, patterns: Sequence[Pattern], probs: np.ndarray, mom: Sequence[float]) -> float:
    """sum_i E X_i^3 + 3 sum_{i != j} E[X_i^2 X_j]: the value of E[S^3] without triple terms."""
    m1, m2, m3 = mom
    q = marginals(n, patterns, probs)
    pairs = sum(joint_probability(patterns, probs, c) for c in itertools.combinations(range(n), 2))
    return float(q.sum() * m3 + 3 * 2 * pairs * m2 * m1)


def triple_term(n: int, patterns: Sequence[Pattern], probs: np.ndarray, mom: Sequence[float]) -> float:
    """6 sum_{i<j<k} E[X_i X_j X_k]."""
    triples = sum(joint_probability(patterns, probs, c) for c in itertools.combinations(range(n), 3))
    return float(6 * triples * mom[0] ** 3)


def pareto_moments(alpha: float, scale: float = 1.0) -> tuple[float, float, float]:
    """E Y^k = alpha scale^k/(alpha-k), k = 1, 2, 3 for Pareto(alpha) on [scale, inf) (needs alpha > 3)."""
    return tuple(alpha * scale ** k / (alpha - k) for k in (1, 2, 3))


def ie_pathwise_error(x: np.ndarray, g: Callable[[np.ndarray], np.ndarray], coefficients: dict) -> float:
    """max_path |g(x) - sum_K c_K g(x^{(K)})| for eq. (4.3)."""
    rhs = sum(c * g(zero_outside(x, k)) for k, c in coefficients.items())
    return float(np.max(np.abs(g(x) - rhs)))


def ie_coefficient_sum(n: int, m: int) -> float:
    """sum_K c_K of (4.3) (equals 1: g = 1 gives E g = sum_K c_K E g)."""
    return float(sum((-1) ** (m - 1 - k) * comb(n - 1 - k, m - 1 - k) * comb(n, k) for k in range(m)))
