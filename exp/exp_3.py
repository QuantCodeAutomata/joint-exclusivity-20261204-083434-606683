"""exp_3: seasonal covers on a circular calendar (Example 2.9)."""

from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import integrate, stats

from data.generate_synthetic import constant_severity, draw_from_masks, exp_severity, lognormal_severity
from src import config
from src.reporting import add_check, add_flag, save_figure, save_rows, summarize
from src.risk import stop_loss_curve
from src.wraparound import ceil_tau, coverage_count, exact_coverage_measure, floor_tau, wraparound_claim_count_law

EXP = "exp_3"
CV_CRIT = 1 / np.sqrt(3)  # coefficient of variation at which the covariance changes sign
PAIRS = list(itertools.combinations(range(3), 2))


def window_mask(theta: np.ndarray) -> np.ndarray:
    """1{theta in R_i} for the circular windows of config.EXP3_WINDOWS (end < start wraps around 1)."""
    cols = [np.mod(theta - s, 1.0) < np.mod(e - s, 1.0) for s, e in config.EXP3_WINDOWS]
    return np.column_stack(cols)


def common_cov(ey: float, ey2: float) -> float:
    """Cov(X_i, X_j) = E[Y^2]/3 - 4 (E Y)^2 / 9 for a common severity Y."""
    return ey2 / 3 - 4 * ey ** 2 / 9


def lognormal_params(cv: float, mean: float) -> tuple[float, float]:
    """(mu, sigma) of the lognormal law with the given mean and coefficient of variation."""
    sigma2 = np.log1p(cv ** 2)
    return float(np.log(mean) - sigma2 / 2), float(np.sqrt(sigma2))


def sample_cov(x: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """Sample covariance of columns i, j and the standard error of the product-moment mean."""
    a, b = x[:, i] - x[:, i].mean(), x[:, j] - x[:, j].mean()
    z = a * b
    return float(z.mean()), float(z.std() / np.sqrt(len(z)))


def pi_se(sample: np.ndarray, d: float) -> tuple[float, float]:
    """Monte Carlo estimate and standard error of E[(Z - d)+]."""
    v = np.maximum(sample - d, 0.0)
    return float(v.mean()), float(v.std() / np.sqrt(len(v)))


def pattern_checks(n: int, rng: np.random.Generator, rows: list[dict]) -> None:
    """Check (1): frequencies of the eight positivity patterns."""
    mask = window_mask(rng.random(n))
    code = mask @ np.array([1, 2, 4])
    for k in range(8):
        pat = tuple(i + 1 for i in range(3) if (k >> i) & 1)
        target = 1 / 3 if len(pat) == 2 else 0.0
        tol = 4 * np.sqrt(target * (1 - target) / n) + 1e-12
        add_check(rows, EXP, f"pattern {set(pat) or '{}'} frequency", float(np.mean(code == k)), target, tol)
    for i in range(3):
        add_check(rows, EXP, f"P(X_{i + 1} > 0)", float(mask[:, i].mean()), 2 / 3, 4 * np.sqrt(2 / 9 / n))
    add_flag(rows, EXP, "|A| = 2 almost surely", bool(np.all(mask.sum(axis=1) == 2)))
    add_flag(rows, EXP, "P(all three positive) = 0", not np.any(mask.all(axis=1)))


def covariance_checks(n: int, rng: np.random.Generator, rows: list[dict]) -> dict[str, list]:
    """Check (2): covariance of the common-severity vector; returns the data of the figure."""
    m = config.EXP3_SEVERITY_MEAN
    cases = [("Exp(1)", exp_severity(m), m, 2 * m ** 2, 1.0), ("Y=1", constant_severity(1.0), 1.0, 1.0, 0.0)]
    for cv in [*config.EXP3_LOGNORMAL_CV, CV_CRIT]:
        mu, sg = lognormal_params(cv, m)
        ey, ey2 = np.exp(mu + sg ** 2 / 2), np.exp(2 * mu + 2 * sg ** 2)
        cases.append((f"lognormal CV={cv:.3f}", lognormal_severity(mu, sg), ey, ey2, cv))
    fig_data: dict[str, list] = {"cv": [], "cov": [], "se": [], "theory": []}
    for name, sev, ey, ey2, cv in cases:
        mask = window_mask(rng.random(n))
        x = mask * sev(rng, (n,))[:, None]
        theory = common_cov(ey, ey2)
        if cv is not None:
            add_check(rows, EXP, f"{name}: analytic Cov equals (EY)^2(3CV^2-1)/9", theory, ey ** 2 * (3 * cv ** 2 - 1) / 9, 1e-12)
            add_flag(rows, EXP, f"{name}: sign(Cov) = sign(CV - 1/sqrt3)", (abs(theory) < 1e-12) or (np.sign(theory) == np.sign(cv - CV_CRIT)), theory)
        ests = [sample_cov(x, i, j) for i, j in PAIRS]
        for (i, j), (c, se) in zip(PAIRS, ests):
            add_check(rows, EXP, f"{name}: Cov(X_{i + 1},X_{j + 1}) sample vs analytic", c, theory, 4.5 * se + 1e-12)
        c, se = float(np.mean([e[0] for e in ests])), float(np.mean([e[1] for e in ests]))
        if abs(theory) > 4 * se:
            add_flag(rows, EXP, f"{name}: sample covariance has the analytic sign", np.sign(c) == np.sign(theory), c)
        if cv is not None and name.startswith("lognormal"):
            fig_data["cv"].append(cv), fig_data["cov"].append(c), fig_data["se"].append(se), fig_data["theory"].append(theory)
    return fig_data


def min_checks(n: int, rng: np.random.Generator, rows: list[dict]) -> None:
    """Check (3): E min X_i = 0 for the JE vector versus the co-monotonic upper bound (2/3) E Y."""
    m = config.EXP3_SEVERITY_MEAN
    y = rng.exponential(m, n)
    x = window_mask(rng.random(n)) * y[:, None]
    add_check(rows, EXP, "E[min_i X_i], JE vector (common Y)", float(x.min(axis=1).mean()), 0.0, 1e-12)
    bound, _ = integrate.quad(lambda t: 2 / 3 * np.exp(-t / m), 0, np.inf)
    add_check(rows, EXP, "co-monotone bound int min_i Fbar_i dy (Y~Exp)", bound, 2 / 3 * m, 1e-9)
    como = y * (rng.random(n) > 1 / 3)
    add_check(rows, EXP, "E[min_i X_i], co-monotone vector (MC)", float(como.mean()), 2 / 3 * m, 4 * como.std() / np.sqrt(n))
    add_flag(rows, EXP, "JE E[min] strictly below the co-monotone bound", float(x.min(axis=1).mean()) < bound, bound)


def stop_loss_theory(d: np.ndarray) -> dict[str, np.ndarray]:
    """Closed-form stop-loss premiums for independent Exp(1) severities."""
    return {"S": (d + 2) * np.exp(-d), "pair": np.exp(-d) * (d + 4) / 3, "single": 2 / 3 * np.exp(-d)}


def aggregate_checks(n: int, rng: np.random.Generator, rows: list[dict]) -> dict[str, np.ndarray]:
    """Check (4): independent unit-mean exponential severities."""
    mask = window_mask(rng.random(n))
    x = draw_from_masks(mask, exp_severity(), rng)
    s = x.sum(axis=1)
    add_check(rows, EXP, "E S (Gamma(2,1))", float(s.mean()), 2.0, 4 * np.sqrt(2 / n))
    add_check(rows, EXP, "Var S (Gamma(2,1))", float(s.var()), 2.0, 4 * np.sqrt(20 / n))
    p = stats.kstest(s, "gamma", args=(2,)).pvalue
    add_check(rows, EXP, "KS p-value of S vs Gamma(2,1)", p, passed=p > 0.01)
    for i, j in PAIRS:
        pair = x[:, i] + x[:, j]
        p = stats.kstest(pair, lambda v: stats.gamma.cdf(v, 2) / 3 + 2 / 3 * stats.expon.cdf(v)).pvalue
        add_check(rows, EXP, f"KS p-value of X_{i + 1}+X_{j + 1} vs (1/3)Gamma(2)+(2/3)Exp(1)", p, passed=p > 0.01)
    for i in range(3):
        p = stats.kstest(x[mask[:, i], i], "expon").pvalue
        add_check(rows, EXP, f"KS p-value of X_{i + 1} | X_{i + 1} > 0 vs Exp(1)", p, passed=p > 0.01)
    d = np.asarray(config.EXP3_D_GRID, dtype=float)
    th = stop_loss_theory(d)
    add_check(rows, EXP, "analytic identity max_d |3 Pi_pair - 3 Pi_single - Pi_S|", float(np.max(np.abs(3 * th["pair"] - 3 * th["single"] - th["S"]))), 0.0, 1e-12)
    pathwise = 0.0
    mc = {k: np.zeros(len(d)) for k in th}
    for k, dk in enumerate(d):
        pair_terms = [np.maximum(x[:, i] + x[:, j] - dk, 0) for i, j in PAIRS]
        sing_terms = [np.maximum(x[:, i] - dk, 0) for i in range(3)]
        pathwise = max(pathwise, float(np.max(np.abs(np.maximum(s - dk, 0) - sum(pair_terms) + sum(sing_terms)))))
        for key, sample, tag in (("S", s, "Pi_S"), ("pair", x[:, 0] + x[:, 1], "Pi_{X1+X2}"), ("single", x[:, 0], "Pi_{X1}")):
            est, se = pi_se(sample, dk)
            mc[key][k] = est
            add_check(rows, EXP, f"MC {tag}(d={dk:.1f}) vs closed form", est, th[key][k], 4 * se + 1e-12)
    add_check(rows, EXP, "pathwise identity (S-d)+ = sum_pairs - sum_singles, max abs gap", pathwise, 0.0, 1e-9)
    return {"d": d, "mc_S": mc["S"], "th_S": th["S"], "mc_pair": mc["pair"], "th_pair": th["pair"]}


def random_lengths(rng: np.random.Generator, n: int, je: bool) -> np.ndarray:
    """Random arc lengths in [0,1] with sum <= n-1 (je) or sum > n-1 + margin."""
    while True:
        w = rng.random(n) if je else 1.0 - rng.uniform(0.0, 0.5, n)
        if (w.sum() <= n - 1) if je else (w.sum() > n - 1 + config.EXP3_GENERAL_MARGIN):
            return w


def general_window_checks(rng: np.random.Generator, rows: list[dict]) -> None:
    """Check (5): coverage counts of arcs laid end to end on the circle."""
    n = config.EXP3_GENERAL_WINDOW_N
    bad_support = bad_mc = bad_law = bad_je = bad_non = 0
    trials = [(True, random_lengths(rng, n, True)) for _ in range(config.EXP3_GENERAL_WINDOW_TRIALS // 2)]
    trials += [(False, random_lengths(rng, n, False)) for _ in range(config.EXP3_GENERAL_WINDOW_TRIALS // 2)]
    trials.append((True, np.full(n, (n - 1) / n)))
    for je, w in trials:
        tot = float(w.sum())
        lo, hi = floor_tau(tot), ceil_tau(tot)
        exact = exact_coverage_measure(w)
        bad_support += not set(exact) <= {lo, hi}
        counts = coverage_count(rng.random(config.EXP3_GENERAL_WINDOW_MC), w)
        bad_mc += not bool(np.all((counts == lo) | (counts == hi)))
        law = wraparound_claim_count_law(w)
        bad_law += any(abs(exact.get(k, 0.0) - pk) > 1e-9 for k, pk in law.items())
        if je:
            bad_je += max(exact) > n - 1 or bool(np.any(counts == n))
        else:
            bad_non += not (exact.get(n, 0.0) > 0 and abs(exact[n] - (tot - (n - 1))) < 1e-9)
    add_check(rows, EXP, "general windows: trials with exact coverage outside {floor, ceil}", bad_support, 0, 0)
    add_check(rows, EXP, "general windows: trials with sampled coverage outside {floor, ceil}", bad_mc, 0, 0)
    add_check(rows, EXP, "general windows: trials where exact measure differs from Theorem 3.2 law", bad_law, 0, 0)
    add_check(rows, EXP, "general windows: JE trials (sum w <= n-1) with coverage n somewhere", bad_je, 0, 0)
    add_check(rows, EXP, "general windows: non-JE trials without coverage-n set of measure sum w-(n-1)", bad_non, 0, 0)


def make_figure(cov: dict[str, list], sl: dict[str, np.ndarray]) -> None:
    """Covariance versus CV with the sign switch, and the stop-loss identity curve."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cv = np.linspace(0.0, 1.6, 200)
    ax[0].plot(cv, (3 * cv ** 2 - 1) / 9, label="analytic")
    order = np.argsort(cov["cv"])
    ax[0].errorbar(np.array(cov["cv"])[order], np.array(cov["cov"])[order], yerr=4 * np.array(cov["se"])[order], fmt="o", label="Monte Carlo (4 s.e.)")
    ax[0].axvline(CV_CRIT, color="red", ls="--", label="CV = 1/sqrt(3)")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set(xlabel="CV of lognormal severity (mean 1)", ylabel="Cov(X_i, X_j)", title="Covariance of seasonal covers")
    ax[0].legend()
    ax[1].plot(sl["d"], sl["th_S"], label="(d+2) e^{-d}")
    ax[1].plot(sl["d"], sl["mc_S"], "o", label="MC Pi_S(d)")
    ax[1].plot(sl["d"], 3 * sl["th_pair"] - 2 * np.exp(-sl["d"]), "--", label="sum Pi_pairs - sum Pi_singles")
    ax[1].set(xlabel="retention d", ylabel="stop-loss premium", title="Stop-loss identity (Exp(1) severities)")
    ax[1].legend()
    save_figure(fig, "exp_3_covariance_stop_loss")


def run(n_paths: int | None = None) -> pd.DataFrame:
    """Run all checks of experiment 3."""
    n = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 3)
    rows: list[dict] = []
    pattern_checks(n, rng, rows)
    cov = covariance_checks(n, rng, rows)
    min_checks(n, rng, rows)
    sl = aggregate_checks(n, rng, rows)
    general_window_checks(rng, rows)
    make_figure(cov, sl)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
