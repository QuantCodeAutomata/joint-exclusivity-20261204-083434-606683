"""Inclusion-exclusion identities for exclusive vectors (Theorem 2.3, Proposition 2.4, Corollary 2.5, eq. (4.3))."""

from __future__ import annotations

import itertools
from math import comb
from typing import Callable, Sequence

import numpy as np

Subset = tuple[int, ...]
TestFunction = Callable[[np.ndarray], np.ndarray]


def subsets_up_to(n: int, max_size: int) -> list[Subset]:
    """All subsets K of {0..n-1} with |K| <= max_size, including the empty set."""
    return [c for k in range(max_size + 1) for c in itertools.combinations(range(n), k)]


def ie_coefficients(n: int, m: int | None = None) -> dict[Subset, float]:
    """Coefficients of the representation E g(X) = sum_K c_K E g(X^{(K)}).

    m = n (joint exclusivity): c_K = (-1)^{n-1-|K|} for K proper (Theorem 2.3, eq. (2.4)).
    m < n (m-exclusivity): c_K = (-1)^{m-1-|K|} binom(n-1-|K|, m-1-|K|) for |K| <= m-1 (eq. (4.3)).
    """
    m = n if m is None else m
    return {k: float((-1) ** (m - 1 - len(k)) * comb(n - 1 - len(k), m - 1 - len(k))) for k in subsets_up_to(n, m - 1)}


def zero_outside(x: np.ndarray, keep: Subset) -> np.ndarray:
    """X^{(J)}: components outside ``keep`` switched off."""
    out = np.zeros_like(x)
    if keep:
        out[:, list(keep)] = x[:, list(keep)]
    return out


def ie_rhs(x: np.ndarray, g: TestFunction, coefficients: dict[Subset, float]) -> float | complex:
    """Right-hand side sum_K c_K E[g(X^{(K)})] estimated on the sample (common random numbers across K)."""
    return sum(c * np.mean(g(zero_outside(x, k))) for k, c in coefficients.items())


def ie_identity_gap(x: np.ndarray, g: TestFunction, m: int | None = None) -> dict[str, float | complex]:
    """E g(X_N), its inclusion-exclusion representation and their difference for a sample ``x``."""
    lhs = np.mean(g(x))
    rhs = ie_rhs(x, g, ie_coefficients(x.shape[1], m))
    return {"lhs": lhs, "rhs": rhs, "gap": lhs - rhs}


# ----------------------------------------------------------------------------- test functions
def cdf_function(point: Sequence[float]) -> TestFunction:
    """g(x) = 1{x_i <= point_i for all i}."""
    pt = np.asarray(point, dtype=float)
    return lambda x: np.all(x <= pt[None, :], axis=1).astype(float)


def char_function(t: Sequence[float]) -> TestFunction:
    """g(x) = exp(i t.x)."""
    tv = np.asarray(t, dtype=float)
    return lambda x: np.exp(1j * (x @ tv))


def lst_function(s: Sequence[float]) -> TestFunction:
    """g(x) = exp(-s.x)."""
    sv = np.asarray(s, dtype=float)
    return lambda x: np.exp(-(x @ sv))


def aggregate_tail_function(z: float) -> TestFunction:
    """g(x) = 1{sum x > z}."""
    return lambda x: (x.sum(axis=1) > z).astype(float)


def aggregate_lst_function(s: float) -> TestFunction:
    """g(x) = exp(-s sum x)."""
    return lambda x: np.exp(-s * x.sum(axis=1))


def aggregate_stop_loss_function(d: float) -> TestFunction:
    """g(x) = (sum x - d)+."""
    return lambda x: np.maximum(x.sum(axis=1) - d, 0.0)


def lst_departure_from_je(x: np.ndarray, s: Sequence[float]) -> dict[str, float]:
    """Both sides of (2.7): L_N - sum_J (-1)^{n-1-|J|} L_J versus (-1)^n E prod(1 - e^{-s_i X_i})."""
    n = x.shape[1]
    g = lst_function(s)
    lhs = float(np.mean(g(x)) - ie_rhs(x, g, ie_coefficients(n)))
    rhs = float((-1) ** n * np.mean(np.prod(1.0 - np.exp(-np.asarray(s)[None, :] * x), axis=1)))
    return {"lhs": lhs, "rhs": rhs}


# ----------------------------------------------------------------------------- extension criterion (Corollary 2.5(b))
def binned_pair_pmfs(x: np.ndarray, edges: np.ndarray) -> dict[Subset, np.ndarray]:
    """Pair margins of a 3-dim sample as pmfs on a grid: bin 0 = atom {0}, bins 1.. = intervals of ``edges``
    (values above the last edge fall in the last bin)."""
    nb = len(edges)
    b = np.where(x <= 0, 0, np.clip(np.searchsorted(edges, x, side="left"), 1, nb - 1))
    out = {}
    for i, j in itertools.combinations(range(x.shape[1]), 2):
        h = np.zeros((nb, nb))
        np.add.at(h, (b[:, i], b[:, j]), 1.0)
        out[(i, j)] = h / len(x)
    return out


def signed_measure_from_pair_margins(pmfs: dict[Subset, np.ndarray]) -> np.ndarray:
    """nu = sum_{J proper} (-1)^{n-1-|J|} mu^{(J)} for n = 3 on the product grid (Corollary 2.5(a), (b)).

    mu^{(J)} puts the mass of the J-margin on the cell whose coordinates outside J are in the zero bin.
    """
    nb = next(iter(pmfs.values())).shape[0]
    nu = np.zeros((nb, nb, nb))
    pair01, pair02, pair12 = pmfs[(0, 1)], pmfs[(0, 2)], pmfs[(1, 2)]
    nu[:, :, 0] += pair01
    nu[:, 0, :] += pair02
    nu[0, :, :] += pair12
    nu[:, 0, 0] -= pair01.sum(axis=1)
    nu[0, :, 0] -= pair01.sum(axis=0)
    nu[0, 0, :] -= pair12.sum(axis=0)
    nu[0, 0, 0] += 1.0
    return nu
