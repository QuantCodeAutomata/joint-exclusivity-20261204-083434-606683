"""Synthetic random vectors used by the experiments (all studies of the paper are on synthetic laws).

Every sampler takes an explicit ``numpy.random.Generator`` and returns arrays of shape (n_paths, n).
A ``Severity`` is a callable ``(rng, size) -> ndarray`` drawing a zero-truncated (strictly positive) loss.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from src.patterns import Pattern
from src.super_risk import super_risk_parameters
from src.wraparound import arc_membership, sharp_circle_length

Severity = Callable[[np.random.Generator, tuple], np.ndarray]


# --------------------------------------------------------------------------- severities
def exp_severity(mean: float = 1.0) -> Severity:
    """Exponential severity with the given mean."""
    return lambda rng, size: rng.exponential(mean, size)


def uniform_severity() -> Severity:
    """Uniform(0, 1) severity."""
    return lambda rng, size: rng.random(size)


def constant_severity(value: float) -> Severity:
    """Degenerate severity."""
    return lambda rng, size: np.full(size, float(value))


def lognormal_severity(mu: float, sigma: float) -> Severity:
    """Lognormal severity with log-mean mu and log-sd sigma."""
    return lambda rng, size: rng.lognormal(mu, sigma, size)


def discrete_severity(values: Sequence[float], probs: Sequence[float]) -> Severity:
    """Finite-support severity."""
    return lambda rng, size: rng.choice(np.asarray(values, dtype=float), size=size, p=probs)


def _severity_matrix(severities: Severity | Sequence[Severity], n: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """Independent severities Y_1..Y_n, one column per line (a single callable is used for all lines)."""
    sev = [severities] * n if callable(severities) else list(severities)
    if len(sev) != n:
        raise ValueError("one severity per line is required")
    return np.column_stack([s(rng, (n_paths,)) for s in sev])


# --------------------------------------------------------------------------- frequency-severity vectors
def draw_from_masks(mask: np.ndarray, severities: Severity | Sequence[Severity], rng: np.random.Generator) -> np.ndarray:
    """X_i = Y_i 1{mask_i} with independent severities."""
    return _severity_matrix(severities, mask.shape[1], mask.shape[0], rng) * mask


def draw_wraparound(q: Sequence[float], n_paths: int, rng: np.random.Generator, severities: Severity | Sequence[Severity]) -> dict:
    """Wrap-around vector X* (Lemma 3.1, Theorem 3.2) with arcs of lengths q_i on the unit circle."""
    theta = rng.random(n_paths)
    mask = arc_membership(theta, q, 1.0)
    return {"X": draw_from_masks(mask, severities, rng), "theta": theta, "mask": mask}


def draw_independent_indicators(q: Sequence[float], n_paths: int, rng: np.random.Generator, severities) -> dict:
    """Competitor with independent Bernoulli(q_i) claim indicators."""
    mask = rng.random((n_paths, len(q))) < np.asarray(q)[None, :]
    return {"X": draw_from_masks(mask, severities, rng), "mask": mask}


def draw_comonotone_indicators(q: Sequence[float], n_paths: int, rng: np.random.Generator, severities) -> dict:
    """Competitor with co-monotonic indicators B_i = 1{U > 1 - q_i}."""
    u = rng.random(n_paths)
    mask = u[:, None] > 1.0 - np.asarray(q)[None, :]
    return {"X": draw_from_masks(mask, severities, rng), "mask": mask}


def draw_sharp(q: Sequence[float], m: int, n_paths: int, rng: np.random.Generator, severities) -> dict:
    """Most concentrated m-exclusive vector X# (Proposition 3.17): arcs q_i on a circle of length tau/(m-1)."""
    omega = sharp_circle_length(q, m)
    theta = rng.random(n_paths) * omega
    mask = arc_membership(theta, q, omega)
    return {"X": draw_from_masks(mask, severities, rng), "theta": theta, "mask": mask}


def draw_from_pattern_law(patterns: Sequence[Pattern], probs: Sequence[float], n_paths: int, rng: np.random.Generator, severities) -> dict:
    """Draw a pattern from the law ``probs`` and attach independent zero-truncated severities."""
    n = 1 + max((max(p) for p in patterns if p), default=0)
    table = np.zeros((len(patterns), n), dtype=bool)
    for j, pat in enumerate(patterns):
        table[j, list(pat)] = True
    probs = np.asarray(probs, dtype=float)
    if abs(probs.sum() - 1.0) > 1e-9 or np.any(probs < -1e-12):
        raise ValueError("pattern probabilities must form a law")
    idx = rng.choice(len(patterns), size=n_paths, p=np.clip(probs, 0, None) / probs.sum())
    mask = table[idx]
    return {"X": draw_from_masks(mask, severities, rng), "mask": mask, "pattern_index": idx}


# --------------------------------------------------------------------------- Example 3.10 / 3.14 / Prop. 4.15 (n = 3)
def _face_losses(face: int, u: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """Face severities on {1,2} (independence), {1,3} (co-monotone), {2,3} (counter-monotone) as in Example 3.10.

    ``u`` and ``v`` are independent uniforms; the losses are uniform on (0, scale).
    Returns an (n_paths, 3) array; face 0 = {1,2}, 1 = {1,3}, 2 = {2,3}.
    """
    out = np.zeros((len(u), 3))
    if face == 0:
        out[:, 0], out[:, 1] = scale * u, scale * v
    elif face == 1:
        out[:, 0] = out[:, 2] = scale * u
    else:
        out[:, 1], out[:, 2] = scale * u, scale * (1.0 - u)
    return out


def draw_face_vector(pattern_idx: np.ndarray, rng: np.random.Generator, face_scale: float, axis_sampler: Callable) -> np.ndarray:
    """Assemble X from pattern indices: 0 origin, 1..3 axes {1},{2},{3}, 4..6 faces {1,2},{1,3},{2,3}."""
    n_paths = len(pattern_idx)
    x = np.zeros((n_paths, 3))
    u, v = rng.random(n_paths), rng.random(n_paths)
    for axis in range(3):
        sel = pattern_idx == 1 + axis
        x[sel, axis] = axis_sampler(rng, int(sel.sum()))
    for face in range(3):
        sel = pattern_idx == 4 + face
        x[sel] = _face_losses(face, u[sel], v[sel], face_scale)
    return x


def draw_canonical_example310(lam: float, n_paths: int, rng: np.random.Generator) -> dict:
    """Canonical JE vector of Example 3.10: faces weight lam/2, axes (1-2 lam)/2, origin 1.5 lam - 0.5."""
    probs = np.array([1.5 * lam - 0.5, *(3 * [(1 - 2 * lam) / 2]), *(3 * [lam / 2])])
    if np.any(probs < -1e-12):
        raise ValueError("lambda outside [1/3, 1/2]")
    idx = rng.choice(7, size=n_paths, p=np.clip(probs, 0, None) / probs.sum())
    x = draw_face_vector(idx, rng, 1.0, lambda r, k: r.random(k))
    return {"X": x, "pattern_index": idx, "probs": probs}


def draw_joint_mix(n_paths: int, rng: np.random.Generator) -> dict:
    """Boundary vector of Proposition 4.15 (n = 3): faces {12},{13},{23} w.p. 1/3 with counter-monotone U(0,1) losses."""
    idx = 4 + rng.choice(3, size=n_paths)
    u, v = rng.random(n_paths), rng.random(n_paths)
    x = np.zeros((n_paths, 3))
    for face in range(3):
        sel = idx == 4 + face
        i, j = [(0, 1), (0, 2), (1, 2)][face]
        x[sel, i], x[sel, j] = u[sel], 1.0 - u[sel]
    return {"X": x, "pattern_index": idx}


def draw_gje_linear(lam: float, n_paths: int, rng: np.random.Generator, a: float = 1 / 8, b: float = 1 / 2, fbar0: float = 1 / 2) -> dict:
    """G-JE vector of Example 3.14 with linear truncation on the Example 3.10 marginals.

    Faces carry the distorted severity G(Fbar(x)) = (1 - 4x/3)+ (uniform on (0, 3/4)); axes carry the residual law
    (Fbar(x) - pi G(Fbar(x)))/(Fbar(0) - pi), pi = 2 p_face the face mass of each line.
    """
    cap = b - a
    p_face = lam / 4 + 1 / 8
    pi = 2 * p_face
    p_axis = fbar0 - pi
    p_origin = 1.0 - 3 * p_face - 3 * p_axis
    probs = np.array([p_origin, *(3 * [p_axis]), *(3 * [p_face])])
    if np.any(probs < -1e-12) or pi > cap + 1e-12:
        raise ValueError("lambda outside the admissible interval")
    face_scale = 1.0 - a / fbar0  # G(Fbar(x)) vanishes at Fbar(x) = a
    grid = np.linspace(0.0, 1.0, 200001)
    fbar = (1 - grid) * fbar0
    g_of_fbar = np.clip((fbar - a) / (b - a), 0.0, 1.0)
    axis_surv = (fbar - pi * g_of_fbar) / (fbar0 - pi)
    axis_cdf = 1.0 - axis_surv
    if np.any(np.diff(axis_cdf) < -1e-12):
        raise ValueError("axis severity is not a valid law: face mass exceeds the capacity")

    def axis_sampler(r: np.random.Generator, k: int) -> np.ndarray:
        return np.interp(r.random(k), axis_cdf, grid)

    idx = rng.choice(7, size=n_paths, p=np.clip(probs, 0, None) / probs.sum())
    return {"X": draw_face_vector(idx, rng, face_scale, axis_sampler), "pattern_index": idx, "probs": probs}


# --------------------------------------------------------------------------- Section 4.1 (tail exclusivity)
def draw_tail_me_example44(n_paths: int, rng: np.random.Generator, n: int = 3, p_exceed: float = 0.1, level: float = np.log(5.0)) -> dict:
    """TME vector of Example 4.4: zero-inflated Exp(1) lines (atom 1/2), exceedances of l mutually exclusive.

    On E_i (prob p each) X_i = l + Exp(1) and every other line is 0.  On E_0 (prob 1 - n p) line i is positive with
    probability (Fbar_i(0) - p)/(1 - n p) and then has survival (e^{-x}/2 - p)/(1/2 - p) on (0, l], so that the
    marginals are exact (atom 1/2 at zero, Exp(1) tail).
    """
    p0 = 1.0 - n * p_exceed
    event = rng.choice(n + 1, size=n_paths, p=[p0, *(n * [p_exceed])])
    x = np.zeros((n_paths, n))
    pos_prob = (0.5 - p_exceed) / p0
    # survival of the positive part below l: (e^{-x}/2 - p)/(1/2 - p) on (0, l]
    for i in range(n):
        base = event == 0
        pos = base & (rng.random(n_paths) < pos_prob)
        v = rng.random(int(pos.sum()))
        # solve (0.5 e^{-x} - p)/(0.5 - p) = 1 - v
        x[pos, i] = -np.log(((0.5 - p_exceed) * (1.0 - v) + p_exceed) / 0.5)
        sel = event == i + 1
        x[sel, i] = level + rng.exponential(1.0, int(sel.sum()))
    return {"X": x, "event": event}


def draw_example45(n_paths: int, rng: np.random.Generator, n: int = 3, level: float = np.log(10.0)) -> dict:
    """Example 4.5: exponential units, at most one severe unit per year, sub-threshold losses co-monotone.

    With probability 1 - n/10 no unit is severe and all losses equal W ~ Exp(1) | W <= l; with probability 0.1 each,
    unit i is severe (l + Exp(1)) while the others share a common W.
    """
    p_sev = np.exp(-level)
    event = rng.choice(n + 1, size=n_paths, p=[1.0 - n * p_sev, *(n * [p_sev])])
    v = rng.random(n_paths)
    w = -np.log(1.0 - v * (1.0 - np.exp(-level)))
    x = np.repeat(w[:, None], n, axis=1)
    for i in range(n):
        sel = event == i + 1
        x[sel, i] = level + rng.exponential(1.0, int(sel.sum()))
    return {"X": x, "event": event}


# --------------------------------------------------------------------------- Section 4.2 (extremal structures)
def draw_super_risk(q: Sequence[float], c: int, n_paths: int, rng: np.random.Generator) -> dict:
    """Most dangerous c-capped vector X# of Theorem 4.9 (proof, Step 2) for a common Exp(1) severity.

    ``q`` must be sorted in decreasing order.  U, Theta independent uniforms, V = (U - 1 + t)/t,
    X_i = F_i^{-1}(U) for i <= r and X_j = F_Y^{-1}(V) 1{U > 1-t} 1{Theta in R_j} for j > r.
    """
    q = np.asarray(q, dtype=float)
    if np.any(np.diff(q) > 1e-15):
        raise ValueError("q must be sorted in decreasing order")
    r, t = super_risk_parameters(q, c)
    u, theta = rng.random(n_paths), rng.random(n_paths)
    x = np.zeros((n_paths, len(q)))
    for i in range(r):
        on = u > 1.0 - q[i]
        x[on, i] = -np.log((1.0 - u[on]) / q[i])
    v = np.clip((u - 1.0 + t) / t, 0.0, 1.0 - 1e-16)
    pooled = -np.log1p(-v) * (u > 1.0 - t)
    mask = arc_membership(theta, q[r:] / t, 1.0)
    x[:, r:] = pooled[:, None] * mask
    return {"X": x, "u": u, "theta": theta, "r": r, "t": t, "mask": mask}



# --------------------------------------------------------------------------- Proposition 3.17 (two-point X#)
def draw_sharp_two_point(q: Sequence[float], m: int, n_paths: int, rng: np.random.Generator, severities) -> dict:
    """Most concentrated m-exclusive vector X# with exact marginals P(X_i > 0) = q_i (Proposition 3.17).

    theta ~ U[0, 1); arcs of lengths q_i tile a circle of circumference omega = tau/(m-1) <= 1 and only
    theta < omega is covered, so kappa# = m-1 with probability omega and 0 otherwise.
    """
    omega = sharp_circle_length(q, m)
    theta = rng.random(n_paths)
    mask = arc_membership(theta, q, omega) & (theta < omega)[:, None]
    return {"X": draw_from_masks(mask, severities, rng), "theta": theta, "mask": mask}
