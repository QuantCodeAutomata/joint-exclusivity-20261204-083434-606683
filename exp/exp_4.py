"""exp_4: canonical jointly exclusive vector for n = 3 (Definition 3.3, Example 3.10)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data.generate_synthetic import draw_canonical_example310
from src import config
from src.canonical import (LAMBDA_MAX, LAMBDA_MIN, cdf, correlations, correlations_paper,
                           frequency_severity_contradiction, mixed_moments, pattern_weights, weights_admissible)
from src.reporting import add_check, add_flag, mixed_ks_pvalue, save_figure, save_rows, summarize
from src.wraparound import tau_of

EXP = "exp_4"
KEYS = ("12", "13", "23")
PAIR_IDX = {"12": (0, 1), "13": (0, 2), "23": (1, 2)}
FACE_PATTERN = {"12": 4, "13": 5, "23": 6}  # pattern_index of the faces {1,2}, {1,3}, {2,3}
CODE_LOOKUP = np.array([0, 1, 2, 4, 3, 5, 6])  # pattern_index -> bitmask of the positive coordinates


def corr_with_se(x: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """Pearson correlation and its delta-method standard error (influence-function variance)."""
    a, b = x[:, i] - x[:, i].mean(), x[:, j] - x[:, j].mean()
    va, vb = a.var(), b.var()
    r = float(np.mean(a * b) / np.sqrt(va * vb))
    infl = a * b / np.sqrt(va * vb) - r / 2 * (a ** 2 / va + b ** 2 / vb)
    return r, float(infl.std() / np.sqrt(len(a)))


def weight_checks(rows: list[dict]) -> None:
    """Admissibility and the weight polytope, exact."""
    q = [0.5] * 3
    add_check(rows, EXP, "tau = sum Fbar_i(0)", tau_of(q), 1.5, 1e-12)
    add_flag(rows, EXP, "JE admissible: tau <= n-1 = 2", tau_of(q) <= 2)
    add_flag(rows, EXP, "mutual exclusivity inadmissible: tau > 1", tau_of(q) > 1)
    for lam in config.EXP4_LAMBDA_GRID:
        w = pattern_weights(lam)
        total = w["origin"] + 3 * w["axis"] + 3 * w["face"]
        add_check(rows, EXP, f"lam={lam:.3f}: weights sum to one", total, 1.0, 1e-12)
        add_check(rows, EXP, f"lam={lam:.3f}: P(X_i>0) = 2 face + axis", 2 * w["face"] + w["axis"], 0.5, 1e-12)
        add_check(rows, EXP, f"lam={lam:.3f}: axis mass = Fbar(0)(1-2 lam)", w["axis"], 0.5 * (1 - 2 * lam), 1e-12)
        add_flag(rows, EXP, f"lam={lam:.3f}: capacity lam <= 1/2 and origin mass >= 0", weights_admissible(lam) and lam <= 0.5 and w["origin"] >= -1e-12)
    add_check(rows, EXP, "origin mass at lam=1/3", pattern_weights(LAMBDA_MIN)["origin"], 0.0, 1e-12)
    add_check(rows, EXP, "axis mass at lam=1/2", pattern_weights(LAMBDA_MAX)["axis"], 0.0, 1e-12)
    add_flag(rows, EXP, "weights inadmissible outside [1/3, 1/2]", not weights_admissible(0.3) and not weights_admissible(0.55))
    for lam in (LAMBDA_MIN, LAMBDA_MAX):
        add_check(rows, EXP, f"lam={lam:.3f}: closed-form CDF at 0 equals origin mass", float(cdf(np.zeros(3), lam)[0]), pattern_weights(lam)["origin"], 1e-12)
    for lam in config.EXP4_LAMBDA_GRID:
        c, p = correlations(lam), correlations_paper(lam)
        add_check(rows, EXP, f"lam={lam:.3f}: correlations (moments) equal paper formulas", max(abs(c[k] - p[k]) for k in KEYS), 0.0, 1e-12)
    for lam, target in ((LAMBDA_MIN, (-1 / 5, -1 / 15, -1 / 3)), (LAMBDA_MAX, (0.0, 1 / 5, -1 / 5))):
        for k, t in zip(KEYS, target):
            add_check(rows, EXP, f"corr {k} at lam={lam:.3f} (exact)", correlations_paper(lam)[k], t, 1e-12)


def sampling_checks(lam: float, n: int, rng: np.random.Generator, rows: list[dict]) -> dict[str, tuple[float, float]]:
    """All Monte Carlo checks at one lambda; returns the empirical correlations with standard errors."""
    tag = f"lam={lam:.3f}"
    draw = draw_canonical_example310(lam, n, rng)
    x, idx = draw["X"], draw["pattern_index"]
    code = (x > 0) @ np.array([1, 2, 4])
    add_flag(rows, EXP, f"{tag}: sampled pattern matches positivity pattern", bool(np.all(code == CODE_LOOKUP[idx])))
    add_flag(rows, EXP, f"{tag}: P(all three positive) = 0", not np.any(np.all(x > 0, axis=1)))
    w = pattern_weights(lam)
    target = [w["origin"], *(3 * [w["axis"]]), *(3 * [w["face"]])]
    for k, t in enumerate(target):
        add_check(rows, EXP, f"{tag}: frequency of pattern index {k}", float(np.mean(idx == k)), t, 4 * np.sqrt(t * (1 - t) / n) + 1e-12)
    pvals = []
    for i in range(3):
        pvals.append(mixed_ks_pvalue(x[:, i], lambda v: 0.5 + v / 2, 0.5, rng))
        pvals.append(stats.kstest(x[x[:, i] > 0, i], "uniform").pvalue)
    for face, (i, j) in PAIR_IDX.items():
        sel = x[idx == FACE_PATTERN[face]]
        pvals += [stats.kstest(sel[:, i], "uniform").pvalue, stats.kstest(sel[:, j], "uniform").pvalue]
    for axis in range(3):
        if w["axis"] > 0:
            pvals.append(stats.kstest(x[idx == 1 + axis, axis], "uniform").pvalue)
    thr = config.KS_ALPHA / len(pvals)
    add_check(rows, EXP, f"{tag}: min KS p-value (marginals, X_i | X_i>0, X_i | pattern; Bonferroni level {thr:.2e})", min(pvals), passed=min(pvals) > thr)
    mm = mixed_moments(lam)
    for i in range(3):
        add_check(rows, EXP, f"{tag}: E X_{i + 1}", float(x[:, i].mean()), mm["mean"], 4 * x[:, i].std() / np.sqrt(n))
        add_check(rows, EXP, f"{tag}: Var X_{i + 1}", float(x[:, i].var()), mm["var"], 4 * ((x[:, i] - x[:, i].mean()) ** 2).std() / np.sqrt(n))
    corr = {}
    for k in KEYS:
        i, j = PAIR_IDX[k]
        prod = x[:, i] * x[:, j]
        add_check(rows, EXP, f"{tag}: E[X{i + 1}X{j + 1}]", float(prod.mean()), mm[f"E{k}"], 4 * prod.std() / np.sqrt(n))
        corr[k] = corr_with_se(x, i, j)
        add_check(rows, EXP, f"{tag}: Pearson corr {k}", corr[k][0], correlations_paper(lam)[k], 4 * corr[k][1])
    sel = x[idx == 4]
    add_check(rows, EXP, f"{tag}: corr(X1,X2) on face {{1,2}} (independence)", float(np.corrcoef(sel[:, 0], sel[:, 1])[0, 1]), 0.0, 4 / np.sqrt(len(sel)))
    add_check(rows, EXP, f"{tag}: max |X1 - X3| on face {{1,3}}", float(np.max(np.abs(x[idx == 5, 0] - x[idx == 5, 2]))), 0.0, 0.0)
    add_check(rows, EXP, f"{tag}: max |X2 + X3 - 1| on face {{2,3}}", float(np.max(np.abs(x[idx == 6, 1] + x[idx == 6, 2] - 1))), 0.0, 1e-12)
    pts = rng.random((config.EXP4_N_CDF_POINTS, 3))
    exact = cdf(pts, lam)
    emp = np.array([np.mean(np.all(x <= p, axis=1)) for p in pts])
    se = np.sqrt(np.maximum(exact * (1 - exact), 1e-12) / n)
    add_check(rows, EXP, f"{tag}: max |empirical CDF - closed form| in s.e. units ({config.EXP4_N_CDF_POINTS} points)", float(np.max(np.abs(emp - exact) / se)), 0.0, 4.5)
    return corr


def regression_checks(grid: list[float], corr: dict[str, list[tuple[float, float]]], rows: list[dict]) -> None:
    """Linearity in lambda: weighted-by-design least squares of the empirical correlations on lambda."""
    lam = np.asarray(grid)
    sxx = np.sum((lam - lam.mean()) ** 2)
    slopes = {"12": 6 / 5, "13": 8 / 5, "23": 4 / 5}
    for k in KEYS:
        r = np.array([c[0] for c in corr[k]])
        se = np.array([c[1] for c in corr[k]])
        slope, icpt = np.polyfit(lam, r, 1)
        se_slope = np.sqrt(np.sum(((lam - lam.mean()) / sxx) ** 2 * se ** 2))
        se_icpt = np.sqrt(np.sum((1 / len(lam) - lam.mean() * (lam - lam.mean()) / sxx) ** 2 * se ** 2))
        add_check(rows, EXP, f"corr {k}: regression slope on lambda", float(slope), slopes[k], 4 * se_slope)
        add_check(rows, EXP, f"corr {k}: regression intercept", float(icpt), -3 / 5, 4 * se_icpt)


def contradiction_checks(n: int, rng: np.random.Generator, rows: list[dict]) -> None:
    """No frequency-severity representation: counter-monotone Y2 = 1 - Y1 gives 1/6, independence needs 1/4."""
    ref = frequency_severity_contradiction()
    y1, y2 = rng.random(n), rng.random(n)
    prod_cm, prod_ind = y1 * (1 - y1), y1 * y2
    add_check(rows, EXP, "E[Y1 Y2] with Y2 = 1 - Y1 (implied by faces {1,3}, {2,3})", float(prod_cm.mean()), ref["implied_by_faces_13_23"], 4 * prod_cm.std() / np.sqrt(n))
    add_check(rows, EXP, "E[Y1 Y2] under independence (required by face {1,2})", float(prod_ind.mean()), ref["required_by_face_12"], 4 * prod_ind.std() / np.sqrt(n))
    add_flag(rows, EXP, "the two requirements differ (1/6 != 1/4)", abs(prod_cm.mean() - prod_ind.mean()) > 0.05, 1 / 4 - 1 / 6)


def make_figure(grid: list[float], corr: dict[str, list[tuple[float, float]]]) -> None:
    """Correlation profiles in lambda: closed-form lines and empirical dots."""
    fig, ax = plt.subplots(figsize=(6, 4))
    lam = np.linspace(LAMBDA_MIN, LAMBDA_MAX, 50)
    for k in KEYS:
        line, = ax.plot(lam, [correlations_paper(v)[k] for v in lam], label=f"corr(X{k[0]},X{k[1]}) formula")
        ax.errorbar(grid, [c[0] for c in corr[k]], yerr=[4 * c[1] for c in corr[k]], fmt="o", color=line.get_color())
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="lambda", ylabel="Pearson correlation", title="Canonical JE, Example 3.10 (dots: Monte Carlo)")
    ax.legend()
    save_figure(fig, "exp_4_correlation_profiles")


def run(n_paths: int | None = None) -> pd.DataFrame:
    """Run all checks of experiment 4."""
    n = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 4)
    rows: list[dict] = []
    weight_checks(rows)
    grid = list(config.EXP4_LAMBDA_GRID)
    corr: dict[str, list[tuple[float, float]]] = {k: [] for k in KEYS}
    for lam in grid:
        res = sampling_checks(lam, n, rng, rows)
        for k in KEYS:
            corr[k].append(res[k])
    regression_checks(grid, corr, rows)
    contradiction_checks(n, rng, rows)
    make_figure(grid, corr)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
