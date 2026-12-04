"""Closed forms for the canonical JE family of Example 3.10 (n = 3, zero w.p. 1/2, U(0,1) otherwise)."""

from __future__ import annotations

import numpy as np

LAMBDA_MIN = 1.0 / 3.0
LAMBDA_MAX = 1.0 / 2.0


def pattern_weights(lam: float) -> dict[str, float]:
    """Pattern law: faces lam/2 each, axes (1 - 2 lam)/2 each, origin 1.5 lam - 0.5 (constraints (3.6)-(3.8))."""
    return {"face": lam / 2, "axis": (1 - 2 * lam) / 2, "origin": 1.5 * lam - 0.5}


def weights_admissible(lam: float, tol: float = 1e-12) -> bool:
    """Capacity constraint lam <= 1/2 and origin-mass constraint lam >= 1/3."""
    w = pattern_weights(lam)
    return w["axis"] >= -tol and w["origin"] >= -tol


def mixed_moments(lam: float) -> dict[str, float]:
    """E X_i = 1/4, Var X_i = 5/48, E[X1X2] = lam/8, E[X1X3] = lam/6, E[X2X3] = lam/12."""
    return {"mean": 0.25, "var": 5 / 48, "E12": lam / 8, "E13": lam / 6, "E23": lam / 12}


def correlations(lam: float) -> dict[str, float]:
    """Pearson correlations derived from the mixed moments; linear in lambda."""
    m = mixed_moments(lam)
    return {k: (m[f"E{k}"] - m["mean"] ** 2) / m["var"] for k in ("12", "13", "23")}


def correlations_paper(lam: float) -> dict[str, float]:
    """Formulas printed in Example 3.10: (6 lam - 3)/5, (8 lam - 3)/5, (4 lam - 3)/5."""
    return {"12": (6 * lam - 3) / 5, "13": (8 * lam - 3) / 5, "23": (4 * lam - 3) / 5}


def cdf(x: np.ndarray, lam: float) -> np.ndarray:
    """F_N(x) = 1 - (1/2) sum(1 - x_i) + (lam/2)[(1-x1)(1-x2) + min{1-x1, 1-x3} + max{1-x2-x3, 0}] on [0,1]^3."""
    x = np.atleast_2d(x)
    a = 1.0 - x
    return (
        1.0
        - 0.5 * a.sum(axis=1)
        + 0.5 * lam * (a[:, 0] * a[:, 1] + np.minimum(a[:, 0], a[:, 2]) + np.maximum(1.0 - x[:, 1] - x[:, 2], 0.0))
    )


def frequency_severity_contradiction() -> dict[str, float]:
    """Moment contradiction: co-monotone (1,3) and counter-monotone (2,3) faces force Y2 = 1 - Y1 so E[Y1 Y2] = 1/6,
    whereas the independence copula on face {1,2} requires E[Y1 Y2] = 1/4."""
    return {"implied_by_faces_13_23": 1 / 6, "required_by_face_12": 1 / 4}
