"""exp_13: joint mixability at the JE boundary tau = n - 1 (Proposition 4.15, Section 4.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from data.generate_synthetic import draw_from_pattern_law, draw_joint_mix, uniform_severity
from src import config
from src.patterns import m_exclusive_patterns, polytope_lp
from src.reporting import add_check, add_flag, mixed_ks_pvalue, save_figure, save_rows, summarize

EXP = "exp_13"
N, Q = config.EXP13_N, config.EXP13_FBAR0
ATOM = 1.0 - Q
TOL = config.EXP13_EXACT_TOL
FACES = [(0, 1), (0, 2), (1, 2)]


def centre(x: np.ndarray) -> np.ndarray:
    """Phi(x) = x - mean(x) (row-wise): maps the JE support {min x_i = 0} into the zero-sum hyperplane."""
    return x - x.mean(axis=-1, keepdims=True)


def centre_inverse(y: np.ndarray) -> np.ndarray:
    """Phi^{-1}(y) = y - min(y) on the zero-sum hyperplane."""
    return y - y.min(axis=-1, keepdims=True)


def z_score(count_or_mean: float, target: float, var: float, n: int) -> float:
    """Standardised deviation of an empirical mean from ``target`` for a variable with variance ``var``."""
    return abs(count_or_mean - target) / np.sqrt(var / n)


def polytope_checks(rows: list[dict]) -> None:
    """The pattern law at the boundary is unique: P(A = N \\ {k}) = F_k(0) = 1 - q."""
    pats = m_exclusive_patterns(N, N)
    q = [Q] * N
    lo, hi = [], []
    for j in range(len(pats)):
        c = np.zeros(len(pats))
        c[j] = 1.0
        lo.append(polytope_lp(q, pats, c)["p"][j])
        hi.append(polytope_lp(q, pats, -c)["p"][j])
    lo, hi = np.array(lo), np.array(hi)
    add_check(rows, EXP, "LP: max over patterns of (max - min) coordinate range of P_K(q), K = {|I| <= n-1}", float(np.max(hi - lo)), 0.0, 1e-9)
    exact = np.array([1.0 / 3.0 if len(p) == 2 else 0.0 for p in pats])
    add_check(rows, EXP, "LP: unique pattern law = 1/3 on each pair, 0 elsewhere (max abs deviation)", float(np.max(np.abs(lo - exact))), 0.0, 1e-9)
    for k in range(N):
        pair = tuple(i for i in range(N) if i != k)
        add_check(rows, EXP, f"LP: P(A = N\\{{{k + 1}}}) = F_{k + 1}(0) = 1/3", float(lo[pats.index(pair)]), ATOM, 1e-9)


def sample_checks(rows: list[dict], x: np.ndarray, idx: np.ndarray, rng: np.random.Generator) -> None:
    """Pattern law, marginals, constancy of the aggregate and of the indicator sum of the JE boundary vector."""
    n = len(x)
    mask = x > 0
    for k in range(N):
        sel = ~mask[:, k] & (mask.sum(axis=1) == 2)
        add_check(rows, EXP, f"empirical P(A = N\\{{{k + 1}}}): z-score vs 1/3", z_score(sel.mean(), ATOM, ATOM * Q, n), 0.0, config.EXP13_Z_MAX)
    add_check(rows, EXP, "empirical |A| = 2 a.s.: share of paths with |A| != 2", float(np.mean(mask.sum(axis=1) != 2)), 0.0, 0.0)
    add_check(rows, EXP, "empirical P(all three lines positive)", float(mask.all(axis=1).mean()), 0.0, 0.0)
    add_check(rows, EXP, "indicator sum sum_i 1{X_i > 0} = 2 identically (max abs deviation)", float(np.abs(mask.sum(axis=1) - 2).max()), 0.0, 0.0)
    for i in range(N):
        add_check(rows, EXP, f"P(X_{i + 1} = 0): z-score vs 1/3", z_score(float((x[:, i] == 0).mean()), ATOM, ATOM * Q, n), 0.0, config.EXP13_Z_MAX)
        p_ks = mixed_ks_pvalue(x[:, i], lambda t: ATOM + Q * np.clip(t, 0, 1), ATOM, rng)
        add_check(rows, EXP, f"X_{i + 1} ~ (1/3) delta_0 + (2/3) U(0,1): KS p-value > alpha", p_ks, passed=bool(p_ks > config.KS_ALPHA))
        pos = x[mask[:, i], i]
        add_check(rows, EXP, f"X_{i + 1} positive part: KS p-value vs U(0,1) > alpha", stats.kstest(pos, "uniform").pvalue,
                  passed=bool(stats.kstest(pos, "uniform").pvalue > config.KS_ALPHA))
    s = x.sum(axis=1)
    add_check(rows, EXP, "aggregate S = X1 + X2 + X3 = 1 identically: max |S - 1|", float(np.abs(s - 1.0).max()), 0.0, TOL)
    add_check(rows, EXP, "aggregate S: variance", float(s.var()), 0.0, TOL)
    add_check(rows, EXP, "mu_Y = 1/2 and (n-1) mu_Y = 1 = S", (N - 1) * 0.5, float(s.mean()), TOL)
    add_flag(rows, EXP, "pattern index is a face {12},{13},{23} on every path", bool(np.all(np.isin(idx, [4, 5, 6]))))


def centring_checks(rows: list[dict], x: np.ndarray, rng: np.random.Generator) -> None:
    """Centring map Phi between the JE support {min x_i = 0} and the zero-sum hyperplane."""
    add_flag(rows, EXP, "sample lies in W_JE: min_i x_i = 0 on every path", bool(np.all(x.min(axis=1) == 0.0)))
    y = centre(x)
    add_check(rows, EXP, "Phi(x) in zero-sum hyperplane: max |sum Phi(x)|", float(np.abs(y.sum(axis=1)).max()), 0.0, TOL)
    back = centre_inverse(y)
    add_check(rows, EXP, "Phi^{-1}(Phi(x)) = x on the sample: max abs error", float(np.abs(back - x).max()), 0.0, TOL)
    add_flag(rows, EXP, "Phi^{-1}(y) lies in W_JE (min coordinate 0) for Phi(x)", bool(np.all(back.min(axis=1) == 0.0)))
    z = rng.normal(size=(config.EXP13_N_ROUNDTRIP, N))
    z -= z.mean(axis=1, keepdims=True)
    add_check(rows, EXP, "Phi(Phi^{-1}(y)) = y for random zero-sum y: max abs error", float(np.abs(centre(centre_inverse(z)) - z).max()), 0.0, TOL)
    add_flag(rows, EXP, "Phi^{-1}(y) in W_JE for random zero-sum y", bool(np.all(np.abs(centre_inverse(z).min(axis=1)) < TOL)))


def contrast_checks(rows: list[dict], n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """Frequency-severity with iid U(0,1) severities and a uniform face: T_2 = Y1 + Y2 is non-degenerate."""
    var_exact = 2.0 / 12.0
    law = draw_from_pattern_law(FACES, [1 / 3] * 3, n_paths, rng, uniform_severity())
    t = law["X"].sum(axis=1)
    add_check(rows, EXP, "contrast: Var(T_2) exact = 1/6 (triangular)", stats.triang(c=0.5, loc=0, scale=2).var(), var_exact, 1e-12)
    se = var_exact * np.sqrt(1.4 / n_paths)
    add_check(rows, EXP, "contrast: sampled Var(T_2) vs 1/6", float(t.var()), var_exact, config.EXP13_Z_MAX * se)
    add_flag(rows, EXP, "contrast: sampled Var(T_2) is far from 0 (non-degenerate)", float(t.var()) > 0.1)
    p_ks = stats.kstest(t, stats.triang(c=0.5, loc=0, scale=2).cdf).pvalue
    add_check(rows, EXP, "contrast: T_2 ~ triangular on [0,2]: KS p-value > alpha", p_ks, passed=bool(p_ks > config.KS_ALPHA))
    add_check(rows, EXP, "contrast: E T_2 = (n-1) mu_Y = 1: z-score", z_score(float(t.mean()), 1.0, var_exact, n_paths), 0.0, config.EXP13_Z_MAX)
    mask = law["mask"]
    for i in range(N):
        add_check(rows, EXP, f"contrast: P(Y_{i + 1} claim) = 2/3: z-score", z_score(float(mask[:, i].mean()), Q, Q * ATOM, n_paths), 0.0, config.EXP13_Z_MAX)
    return t


def impossibility_checks(rows: list[dict], n_paths: int, rng: np.random.Generator) -> None:
    """Three counter-monotone faces with a common severity vector cannot all have constant sum."""
    sol = np.linalg.solve(np.array([[1.0, 1, 0], [1, 0, 1], [0, 1, 1]]), np.ones(3))
    add_check(rows, EXP, "Y_i + Y_j = 1 for all pairs: unique solution Y_i = 1/2 (degenerate, not U(0,1))", float(np.abs(sol - 0.5).max()), 0.0, 1e-12)
    y1 = rng.random(n_paths)
    y2 = y3 = 1.0 - y1
    gap = float(np.mean((y2 + y3 - 1.0) ** 2))
    add_check(rows, EXP, "counter-monotone (1,2),(1,3) forces Y2 = Y3: E[(Y2 + Y3 - 1)^2] vs exact 1/3", gap, 1.0 / 3.0, 4 * np.sqrt(4 / 45 / n_paths))
    add_flag(rows, EXP, "counter-monotone (1,2),(1,3): (2,3) counter-monotonicity fails, E[(Y2+Y3-1)^2] > 0", gap > 0.1, gap)
    add_check(rows, EXP, "Y2 = Y3 on that coupling: max |Y2 - Y3|", float(np.abs(y2 - y3).max()), 0.0, 0.0)


def make_figure(s_je: np.ndarray, t: np.ndarray) -> None:
    """Aggregate S of the JE boundary vector (one bar at 1) against the density of the frequency-severity T_2."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(t, bins=config.EXP13_FIG_BINS, range=(0, 2), density=True, alpha=0.5, label="frequency-severity $T_2$ (iid U(0,1))")
    grid = np.linspace(0, 2, 400)
    ax.plot(grid, stats.triang(c=0.5, loc=0, scale=2).pdf(grid), "k-", lw=1, label="triangular density (exact)")
    ax.axvline(float(np.mean(s_je)), c="tab:red", lw=4, label="JE boundary aggregate $S$ = 1 (point mass)")
    ax.set_xlabel("aggregate loss")
    ax.set_ylabel("density")
    ax.legend()
    save_figure(fig, "exp_13_joint_mix")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 13)
    rows: list[dict] = []
    polytope_checks(rows)
    draw = draw_joint_mix(n_paths, rng)
    sample_checks(rows, draw["X"], draw["pattern_index"], rng)
    centring_checks(rows, draw["X"], rng)
    t = contrast_checks(rows, n_paths, rng)
    impossibility_checks(rows, n_paths, rng)
    make_figure(draw["X"].sum(axis=1), t)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
