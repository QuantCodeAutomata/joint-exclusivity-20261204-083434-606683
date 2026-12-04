"""Exact stop-loss transforms of discrete severities and the pair-weight polytope of Example B.1 (n = 3)."""

from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Sequence

import numpy as np
from scipy.optimize import linprog

Law = tuple[Sequence[float], Sequence[float]]  # (support points, probabilities)
PAIRS = [(0, 1), (0, 2), (1, 2)]

# A_ub p <= b_ub: p_ij + p_ik <= 1/2 for the three lines, p_12 + p_13 + p_23 >= 1/2 (written as <=)
POLYTOPE_A = np.array([[1.0, 1, 0], [1, 0, 1], [0, 1, 1], [-1, -1, -1]])
POLYTOPE_B = np.array([0.5, 0.5, 0.5, -0.5])


def stop_loss(law: Law, d: float) -> float:
    """Pi_Z(d) = sum_k prob_k (a_k - d)+ for a finitely supported Z."""
    return float(sum(p * max(a - d, 0.0) for a, p in zip(*law)))


def convolve(a: Law, b: Law) -> Law:
    """Law of the sum of two independent finitely supported variables."""
    out: dict[float, float] = defaultdict(float)
    for x, px in zip(*a):
        for y, py in zip(*b):
            out[x + y] += px * py
    return list(out), list(out.values())


def gamma(laws: Sequence[Law], i: int, j: int, d: float) -> float:
    """Gamma_ij(d) = Pi_{Y_i + Y_j}(d) - Pi_{Y_i}(d) - Pi_{Y_j}(d) >= 0."""
    return stop_loss(convolve(laws[i], laws[j]), d) - stop_loss(laws[i], d) - stop_loss(laws[j], d)


def gammas(laws: Sequence[Law], d: float) -> np.ndarray:
    """(Gamma_12, Gamma_13, Gamma_23)(d)."""
    return np.array([gamma(laws, i, j, d) for i, j in PAIRS])


def premium(laws: Sequence[Law], fbar0: float, weights: Sequence[float], d: float) -> float:
    """Pi_S(d) = sum_i Fbar_i(0) Pi_{Y_i}(d) + sum_{i<j} p_ij Gamma_ij(d) for X_i = B_i Y_i."""
    return fbar0 * sum(stop_loss(law, d) for law in laws) + float(np.dot(weights, gammas(laws, d)))


def premium_from_patterns(laws: Sequence[Law], patterns: Sequence[tuple[int, ...]], probs: Sequence[float], d: float) -> float:
    """Pi_S(d) computed directly from the pattern law: sum_I P(A = I) Pi_{sum_{i in I} Y_i}(d)."""
    total = 0.0
    for pat, prob in zip(patterns, probs):
        law: Law = ([0.0], [1.0])
        for i in pat:
            law = convolve(law, laws[i])
        total += prob * stop_loss(law, d)
    return total


def polytope_vertices() -> np.ndarray:
    """Vertices of {p >= 0, p_ij + p_ik <= 1/2, sum p >= 1/2} by enumeration of active constraint triples."""
    a = np.vstack([POLYTOPE_A, -np.eye(3)])
    b = np.concatenate([POLYTOPE_B, np.zeros(3)])
    verts: list[np.ndarray] = []
    for rows in itertools.combinations(range(len(b)), 3):
        sub = a[list(rows)]
        if abs(np.linalg.det(sub)) < 1e-12:
            continue
        v = np.linalg.solve(sub, b[list(rows)])
        if np.all(a @ v <= b + 1e-12) and not any(np.allclose(v, w) for w in verts):
            verts.append(v)
    return np.array(verts)


def optimise(cost: np.ndarray, extra_a: np.ndarray | None = None, extra_b: np.ndarray | None = None) -> float:
    """min cost.p over the pair-weight polytope, optionally with extra inequality rows; returns the optimal value."""
    a = POLYTOPE_A if extra_a is None else np.vstack([POLYTOPE_A, extra_a])
    b = POLYTOPE_B if extra_b is None else np.concatenate([POLYTOPE_B, extra_b])
    res = linprog(cost, A_ub=a, b_ub=b, bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(res.fun)


def optimal_face_range(gam: np.ndarray, maximise: bool, direction: np.ndarray, slack: float = 1e-10) -> tuple[float, float]:
    """(min, max) of direction.p over the optimal face of p -> gam.p (min, or max if ``maximise``)."""
    sign = -1.0 if maximise else 1.0
    best = optimise(sign * gam)
    extra_a, extra_b = (sign * gam)[None, :], np.array([best + slack])
    return optimise(direction, extra_a, extra_b), -optimise(-direction, extra_a, extra_b)
