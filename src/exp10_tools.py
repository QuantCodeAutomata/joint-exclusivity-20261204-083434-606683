"""Helpers for exp_10 / exp_11: Gamma-mixture laws of S for iid Exp(1) severities given a claim-pattern law."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.patterns import Pattern
from src.risk import compound_binomial_mixture, gamma_mixture_stop_loss


def size_mixture(patterns: Sequence[Pattern], probs: Sequence[float], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Law of |A| as Gamma(k) mixture weights: S | |A| = k ~ Gamma(k, 1) for iid Exp(1) severities independent of the pattern."""
    w = np.zeros(n + 1)
    for pat, pr in zip(patterns, probs):
        w[len(pat)] += pr
    return w, np.arange(n + 1)


def comonotone_severity_stop_loss(weights: Sequence[float], sizes: Sequence[int], d: np.ndarray) -> np.ndarray:
    """Pi_S(d) of S = |A| Y with one common Y ~ Exp(1): sum_k w_k k exp(-d/k) (k = 0 contributes nothing)."""
    d = np.asarray(d, dtype=float)
    return sum(w * k * np.exp(-d / k) for w, k in zip(weights, sizes) if k > 0) * np.ones_like(d)


def table2_structures(n: int, q: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Gamma mixtures (weights, shapes) of the five structures of Table 2 (first block), c = 2 for the 3-exclusive case."""
    tau = n * q
    cap = 2
    return {
        "wrap_around": (np.array([cap - tau, tau - 1.0]), np.array([1, 2])),
        "independent": compound_binomial_mixture(n, q),
        "most_dangerous_3_exclusive": (np.array([1 - tau / cap, tau / cap]), np.array([0, cap])),
        "most_dangerous_JE": (np.array([1 - tau / (n - 1), tau / (n - 1)]), np.array([0, n - 1])),
        "comonotone": (np.array([1 - q, q]), np.array([0, n])),
    }


def mixture_curve(structure: tuple[np.ndarray, np.ndarray], d: np.ndarray) -> np.ndarray:
    """Stop-loss premium of a Gamma mixture on a grid."""
    return gamma_mixture_stop_loss(structure[0], structure[1], d)
