"""exp_14: failure of convex-order extrema under heterogeneous severities (Example B.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from data.generate_synthetic import discrete_severity, draw_from_pattern_law
from src import config
from src.exp14_tools import (PAIRS, gammas, optimal_face_range, optimise, polytope_vertices, premium,
                             premium_from_patterns)
from src.patterns import m_exclusive_patterns, pair_weight_pattern_law, polytope_lp
from src.reporting import add_check, add_flag, save_figure, save_rows, summarize

EXP = "exp_14"
TOL = config.EXP14_EXACT_TOL
Q = config.EXP14_FBAR0
D_SWEEP = np.unique(np.concatenate([config.EXP14_D_GRID, *config.EXP14_CRITICAL_D.values()]).round(12))
SENSE = {"case1": "min", "case2": "max"}


def projection_checks(rows: list[dict], rng: np.random.Generator) -> None:
    """The pair-weight polytope equals the LP projection of the full pattern-law polytope (|I| <= 2, q_i = 1/2)."""
    pats = m_exclusive_patterns(3, 3)
    idx = [pats.index(pr) for pr in PAIRS]
    funcs = list(np.eye(3)) + [np.ones(3), np.array([0.0, 1, 1]), np.array([1.0, 0, 1]), np.array([1.0, 1, 0])]
    funcs += list(rng.normal(size=(config.EXP14_N_LP_FUNCTIONALS, 3)))
    err = 0.0
    for w in funcs:
        c = np.zeros(len(pats))
        c[idx] = w
        full_min = float(c @ polytope_lp([Q] * 3, pats, c)["p"])
        full_max = float(c @ polytope_lp([Q] * 3, pats, -c)["p"])
        err = max(err, abs(full_min - optimise(w)), abs(full_max + optimise(-w)))
    add_check(rows, EXP, f"polytope vs LP projection of pattern-law polytope: max |min/max difference| over {len(funcs)} functionals", err, 0.0, 1e-9)
    verts = polytope_vertices()
    expected = np.array([[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.25, 0.25, 0.25]])
    match = len(verts) == 4 and all(any(np.allclose(v, e) for v in verts) for e in expected)
    add_flag(rows, EXP, "polytope vertices are exactly (1/2,0,0), (0,1/2,0), (0,0,1/2), (1/4,1/4,1/4)", match, len(verts))
    add_check(rows, EXP, "polytope: max total pair mass", -optimise(-np.ones(3)), 0.75, 1e-9)
    add_check(rows, EXP, "polytope: min total pair mass", optimise(np.ones(3)), 0.5, 1e-9)


def gamma_checks(rows: list[dict]) -> None:
    """Exact Gamma_ij values at the critical retentions and non-negativity on the grid."""
    exact = {"case1": {1.0: (1.0, 0.75, 0.75), 7 / 4: (0.25, 0.5, 0.5)}, "case2": {1.0: (1.0, 1.0, 1.0), 5 / 2: (0.5, 0.5, 1.5)}}
    for case, laws in config.EXP14_SEVERITIES.items():
        for d, target in exact[case].items():
            g = gammas(laws, d)
            for k, (i, j) in enumerate(PAIRS):
                add_check(rows, EXP, f"{case}: Gamma_{i + 1}{j + 1}({d:g})", g[k], target[k], TOL)
        low = min(float(gammas(laws, d).min()) for d in D_SWEEP)
        add_flag(rows, EXP, f"{case}: Gamma_ij(d) >= 0 on the grid (supermodularity of the stop-loss)", low >= -TOL, low)


def face_checks(rows: list[dict], case: str, d: float, p12_like: tuple[np.ndarray, float, float]) -> None:
    """Optimal face of the pair-weight programme at ``d``: range of a linear functional (lo, hi)."""
    direction, lo_t, hi_t = p12_like
    gam = gammas(config.EXP14_SEVERITIES[case], d)
    lo, hi = optimal_face_range(gam, SENSE[case] == "max", direction)
    add_check(rows, EXP, f"{case} d={d:g}: optimal face, min of {direction.astype(float).tolist()}.p", lo, lo_t, 1e-8)
    add_check(rows, EXP, f"{case} d={d:g}: optimal face, max of {direction.astype(float).tolist()}.p", hi, hi_t, 1e-8)


def sweep_case(rows: list[dict], case: str, verts: np.ndarray) -> list[frozenset]:
    """Optimal vertex set over the retention grid; LP value agrees with the best vertex."""
    laws = config.EXP14_SEVERITIES[case]
    sign = 1.0 if SENSE[case] == "min" else -1.0
    sets, err = [], 0.0
    for d in D_SWEEP:
        gam = gammas(laws, d)
        vals = verts @ gam
        best = vals.min() if sign > 0 else vals.max()
        err = max(err, abs(best - sign * optimise(sign * gam)))
        sets.append(frozenset(tuple(np.round(v, 9)) for v, x in zip(verts, vals) if abs(x - best) <= 1e-12))
    add_check(rows, EXP, f"{case}: LP optimum equals best polytope vertex on the d grid (max abs deviation)", err, 0.0, 1e-9)
    changes = [k for k in range(1, len(sets)) if sets[k] != sets[k - 1]]
    add_flag(rows, EXP, f"{case}: optimal vertex set switches at {len(changes)} grid retentions in [0,4]", len(changes) >= 2, len(changes))
    return sets


def switch_checks(rows: list[dict], case: str, sets: list[frozenset], d_lo: float, d_hi: float, crossing: float) -> None:
    """First change of the optimal set after the first critical retention, and the exact crossing of the two structures."""
    first = next(D_SWEEP[k] for k in range(1, len(sets)) if D_SWEEP[k] > d_lo + 1e-12 and sets[k] != sets[k - 1])
    add_check(rows, EXP, f"{case}: first retention after d={d_lo:g} at which the optimal vertex set changes", first, crossing, 1e-9)
    laws = config.EXP14_SEVERITIES[case]
    (_, wa), (_, wb) = config.EXP14_STRUCTURES[case]
    diff = lambda d: premium(laws, Q, wa, d) - premium(laws, Q, wb, d)  # noqa: E731
    root = brentq(diff, d_lo + 1e-3, d_hi - 1e-3, xtol=1e-14)
    add_check(rows, EXP, f"{case}: crossing retention of the two retention-optimal structures", root, crossing, 1e-9)
    add_flag(rows, EXP, f"{case}: structure curves swap order (sign of Pi_A - Pi_B at d={d_lo:g} and d={d_hi:g} differ)",
             diff(d_lo) * diff(d_hi) < 0, diff(d_lo) * diff(d_hi))


def critical_checks(rows: list[dict]) -> None:
    """Case-specific optimal faces; disjoint optimal sets => no extremum in convex order."""
    laws1 = config.EXP14_SEVERITIES["case1"]
    face_checks(rows, "case1", 1.0, (np.array([1.0, 0, 0]), 0.0, 0.0))
    face_checks(rows, "case1", 1.0, (np.array([0.0, 1, 1]), 0.5, 0.5))
    face_checks(rows, "case1", 7 / 4, (np.array([1.0, 0, 0]), 0.5, 0.5))
    face_checks(rows, "case1", 7 / 4, (np.array([0.0, 1, 1]), 0.0, 0.0))
    val = optimise(gammas(laws1, 1.0))
    add_check(rows, EXP, "case1 d=1: minimal pair premium sum p_ij Gamma_ij = 3/8", val, 0.375, 1e-9)
    add_check(rows, EXP, "case1 d=7/4: minimal pair premium sum p_ij Gamma_ij = 1/8", optimise(gammas(laws1, 7 / 4)), 0.125, 1e-9)
    r1, r2 = (optimal_face_range(gammas(laws1, d), False, np.array([1.0, 0, 0])) for d in (1.0, 7 / 4))
    add_flag(rows, EXP, "case1: p12-ranges of the optimal faces at d=1 and d=7/4 are disjoint: no minimum in convex order",
             r1[1] < r2[0] - 1e-9, r2[0] - r1[1])
    face_checks(rows, "case2", 1.0, (np.array([1.0, 1, 1]), 0.75, 0.75))
    face_checks(rows, "case2", 1.0, (np.array([0.0, 0, 1]), 0.25, 0.25))
    face_checks(rows, "case2", 5 / 2, (np.array([0.0, 0, 1]), 0.5, 0.5))
    face_checks(rows, "case2", 5 / 2, (np.array([1.0, 1, 0]), 0.0, 0.0))
    laws2 = config.EXP14_SEVERITIES["case2"]
    add_check(rows, EXP, "case2 d=1: maximal pair premium = 3/4", -optimise(-gammas(laws2, 1.0)), 0.75, 1e-9)
    add_check(rows, EXP, "case2 d=5/2: maximal pair premium = 3/4", -optimise(-gammas(laws2, 5 / 2)), 0.75, 1e-9)
    r1, r2 = (optimal_face_range(gammas(laws2, d), True, np.array([0.0, 0, 1])) for d in (1.0, 5 / 2))
    add_flag(rows, EXP, "case2: p23-ranges of the optimal faces at d=1 and d=5/2 are disjoint: no maximum in convex order",
             r1[1] < r2[0] - 1e-9, r2[0] - r1[1])


def mc_checks(rows: list[dict], n_paths: int, rng: np.random.Generator) -> None:
    """Premium decomposition on simulated vectors with prescribed pair weights."""
    q = [Q] * 3
    for case, weight_list in config.EXP14_MC_WEIGHTS.items():
        laws = config.EXP14_SEVERITIES[case]
        sev = [discrete_severity(v, p) for v, p in laws]
        for w in weight_list:
            tag = f"{case} p={tuple(round(x, 3) for x in w)}"
            pats, probs = pair_weight_pattern_law(q, dict(zip(PAIRS, w)))
            add_flag(rows, EXP, f"{tag}: weights feasible (pattern law >= 0, polytope inequalities hold)",
                     bool(probs.min() >= -1e-12 and np.all(np.array([[1.0, 1, 0], [1, 0, 1], [0, 1, 1]]) @ w <= 0.5 + 1e-12) and sum(w) >= 0.5 - 1e-12))
            for d in config.EXP14_MC_D:
                add_check(rows, EXP, f"{tag}: Pi_S({d:g}) decomposition = pattern-law formula", premium(laws, Q, w, d),
                          premium_from_patterns(laws, pats, probs, d), TOL)
            draw = draw_from_pattern_law(pats, probs, n_paths, rng, sev)
            s, mask = draw["X"].sum(axis=1), draw["mask"]
            for i, j in PAIRS:
                freq = float((mask[:, i] & mask[:, j]).mean())
                target = w[PAIRS.index((i, j))]
                se = np.sqrt(max(target * (1 - target), 1e-12) / n_paths)
                add_check(rows, EXP, f"{tag}: P(A = {{{i + 1},{j + 1}}}) z-score", abs(freq - target) / se, 0.0, config.EXP14_Z_MAX)
            for d in config.EXP14_MC_D:
                pos = np.maximum(s - d, 0.0)
                se = float(pos.std()) / np.sqrt(n_paths)
                add_check(rows, EXP, f"{tag}: MC Pi_S({d:g}) vs decomposition", float(pos.mean()), premium(laws, Q, w, d),
                          config.EXP14_Z_MAX * se + 1e-12)


def make_figure() -> None:
    """Pi_S(d) of the two retention-optimal structures per case and their difference, with the crossing marked."""
    grid = np.linspace(0.0, 4.0, 401)
    crossing = {"case1": 1.5, "case2": 2.0}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for col, case in enumerate(("case1", "case2")):
        laws = config.EXP14_SEVERITIES[case]
        curves = [(lab, np.array([premium(laws, Q, w, d) for d in grid])) for lab, w in config.EXP14_STRUCTURES[case]]
        for lab, y in curves:
            axes[0, col].plot(grid, y, label=lab)
        axes[1, col].plot(grid, curves[0][1] - curves[1][1], "k")
        axes[1, col].axhline(0.0, c="grey", lw=0.8)
        for ax in axes[:, col]:
            ax.axvline(crossing[case], c="tab:red", ls=":")
        axes[1, col].annotate(f"crossing d = {crossing[case]:g}", (crossing[case], 0.0), xytext=(crossing[case] + 0.2, 0.01), color="tab:red")
        axes[0, col].set_title(f"{case}: " + ("minimising structures" if case == "case1" else "maximising structures"))
        axes[0, col].legend()
        axes[0, col].set_ylabel(r"$\Pi_S(d)$")
        axes[1, col].set_ylabel(r"$\Pi_S^{A}(d) - \Pi_S^{B}(d)$")
        axes[1, col].set_xlabel("retention d")
    save_figure(fig, "exp_14_retention_crossing")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 14)
    rows: list[dict] = []
    verts = polytope_vertices()
    projection_checks(rows, rng)
    gamma_checks(rows)
    critical_checks(rows)
    switch_checks(rows, "case1", sweep_case(rows, "case1", verts), 1.0, 7 / 4, 1.5)
    switch_checks(rows, "case2", sweep_case(rows, "case2", verts), 1.0, 5 / 2, 2.0)
    mc_checks(rows, n_paths, rng)
    make_figure()
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
