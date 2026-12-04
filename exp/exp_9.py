"""exp_9: exclusivity above VaR thresholds (Section 4.1, Propositions 4.1 and 4.2, Examples 4.4 and 4.5)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data.generate_synthetic import draw_example45, draw_tail_me_example44
from src import config
from src.exp9_tools import (example45_moments, example45_tvar_exact, exclusive_above_admissible, tvar_mc_se)
from src.patterns import m_exclusive_patterns, polytope_lp
from src.reporting import add_check, add_flag, mixed_ks_pvalue, save_figure, save_rows, summarize
from src.risk import (compound_binomial_mixture, gamma_mixture_tvar, tvar_from_quantile, tvar_sample)

EXP = "exp_9"
ALPHA = config.TVAR_LEVEL
RND = 0.006  # rounding tolerance of two-decimal values quoted in the paper
MAPS = {"sqrt": np.sqrt, "exp-1": np.expm1}


def z_prop(indicator: np.ndarray, target: float) -> float:
    """Standardised deviation of an empirical probability from its target."""
    n = len(indicator)
    return abs(float(indicator.mean()) - target) / np.sqrt(target * (1.0 - target) / n)


def proposition_41(rows: list[dict]) -> None:
    """Criterion sum p_i <= m - 1, cross-checked by feasibility of the pattern-polytope LP for the exceedance indicators."""
    n = config.EXP9_N
    cases = {"Example 4.4": [config.EXP9_P_EXCEED] * n, "Example 4.5": [config.EXP9_P_EXCEED] * n,
             "violating": config.EXP9_VIOLATING_P}
    for name, p in cases.items():
        crit = exclusive_above_admissible(p, 2)
        lp = polytope_lp(p, m_exclusive_patterns(n, 2))["feasible"]
        add_check(rows, EXP, f"Prop 4.1 {name}: sum p_i", sum(p), 0.3 if name != "violating" else 1.5, 1e-12)
        add_flag(rows, EXP, f"Prop 4.1 {name}: criterion (sum p <= 1) agrees with LP feasibility", crit == lp, float(crit))
        add_flag(rows, EXP, f"Prop 4.1 {name}: admissibility = {name != 'violating'}", crit == (name != "violating"))


def example44(rows: list[dict], rng: np.random.Generator, n_paths: int) -> dict[str, float]:
    """Tail-ME vector: marginals, tail exclusivity, TVaR of the TME sum against independence and co-monotonicity."""
    n, p, level = config.EXP9_N, config.EXP9_P_EXCEED, config.EXP9_LEVEL_44
    tme_adm = n * p + (0.9 - 0.5)
    add_check(rows, EXP, "Ex 4.4 TME admissibility sum(1-alpha_i) + max(alpha_i - F_i(0))", tme_adm, 0.7, 1e-12)
    add_flag(rows, EXP, "Ex 4.4 TME admissible (<= 1)", tme_adm <= 1)
    x = draw_tail_me_example44(n_paths, rng, n, p, level)["X"]
    ks = min(mixed_ks_pvalue(x[:, i], lambda v: 1.0 - 0.5 * np.exp(-v), 0.5, rng) for i in range(n))
    add_check(rows, EXP, "Ex 4.4 marginals: min KS p-value (Bonferroni over lines)", ks, passed=ks > config.KS_ALPHA / n)
    add_check(rows, EXP, "Ex 4.4 max z of P(X_i = 0) vs 1/2", max(z_prop(x[:, i] == 0, 0.5) for i in range(n)), 0.0, config.EXP9_Z_MAX)
    add_check(rows, EXP, "Ex 4.4 max z of P(X_i > l) vs 0.1", max(z_prop(x[:, i] > level, p) for i in range(n)), 0.0, config.EXP9_Z_MAX)
    cross = max(int(((x[:, i] > level) & (x[:, j] > 0)).sum()) for i in range(n) for j in range(n) if i != j)
    add_check(rows, EXP, "Ex 4.4 max count of {X_i > l_i, X_j > 0}, i != j (TME)", cross, 0.0, 0.0)
    s = x.sum(axis=1)
    add_flag(rows, EXP, "Ex 4.4 no sum below the exceedance-free years reaches the 1% VaR", bool(s[(x > level).sum(axis=1) == 0].max() < np.log(150.0)), float(s[(x > level).sum(axis=1) == 0].max()))
    t_univ = np.log(n * 0.5 / (1.0 - ALPHA))
    exact_tme = t_univ + 1.0
    add_check(rows, EXP, "Ex 4.4 universal bound t = log 150: sum_i P(X_i > t)", n * 0.5 * np.exp(-t_univ), 0.01, 1e-12)
    add_check(rows, EXP, "Ex 4.4 universal lower bound t + 1 (Section 4.1)", exact_tme, config.EXP9_TARGETS_44["tme"], RND)
    tail_ppf = lambda u: level + np.log(n * p / (1.0 - u)) if u > 1.0 - n * p else 0.0
    quad = tvar_from_quantile(tail_ppf, ALPHA, [1.0 - n * p])
    add_check(rows, EXP, "Ex 4.4 TVaR_0.99 TME: quadrature of the S quantile", quad, exact_tme, 1e-8)
    mc = tvar_sample(s, ALPHA)
    add_check(rows, EXP, "Ex 4.4 TVaR_0.99 TME: Monte Carlo vs t + 1", mc, exact_tme, config.EXP9_Z_MAX * tvar_mc_se(s, ALPHA))
    w, k = compound_binomial_mixture(n, 0.5)
    indep = gamma_mixture_tvar(w, k, ALPHA)
    como = n * (1.0 + np.log(0.5 / (1.0 - ALPHA)))
    add_check(rows, EXP, "Ex 4.4 TVaR_0.99 independence (compound Binomial(3,1/2))", indep, config.EXP9_TARGETS_44["independent"], RND)
    add_check(rows, EXP, "Ex 4.4 TVaR_0.99 co-monotone 3(1 + log 50)", como, config.EXP9_TARGETS_44["comonotone"], RND)
    add_check(rows, EXP, "Ex 4.4 note: upper end of [6.01, 9.16] (from exp_12, not checked here)", config.EXP9_UPPER_44)
    return {"TME": exact_tme, "independence": indep, "co-monotone": como}


def example45(rows: list[dict], rng: np.random.Generator, n_paths: int) -> tuple[dict[str, float], np.ndarray]:
    """Example 4.5: marginals, 2-exclusivity above l, dependence measures and TVaR."""
    n, p, level = config.EXP9_N, config.EXP9_P_EXCEED, config.EXP9_LEVEL_45
    x = draw_example45(n_paths, rng, n, level)["X"]
    ks = min(stats.kstest(x[:, i], "expon").pvalue for i in range(n))
    add_check(rows, EXP, "Ex 4.5 marginals Exp(1): min KS p-value (Bonferroni over lines)", ks, passed=ks > config.KS_ALPHA / n)
    both = max(int(((x[:, i] > level) & (x[:, j] > level)).sum()) for i in range(n) for j in range(i + 1, n))
    add_check(rows, EXP, "Ex 4.5 max count of {X_i > l, X_j > l}, i != j", both, 0.0, 0.0)
    add_check(rows, EXP, "Ex 4.5 max z of P(X_i > l) vs 0.1", max(z_prop(x[:, i] > level, p) for i in range(n)), 0.0, config.EXP9_Z_MAX)
    exact_indep = 3 * p**2 * (1 - p) + p**3
    draws = rng.random((n_paths, n)) < p
    add_check(rows, EXP, "Ex 4.5 independence P(>= 2 severe): exact", exact_indep, 0.028, 1e-12)
    add_check(rows, EXP, "Ex 4.5 independence P(>= 2 severe): Monte Carlo", z_prop(draws.sum(axis=1) >= 2, exact_indep), 0.0, config.EXP9_Z_MAX)
    mom = example45_moments(level)
    add_check(rows, EXP, "Ex 4.5 Spearman rho (exact)", mom["spearman"], config.EXP9_SPEARMAN_45, RND)
    add_check(rows, EXP, "Ex 4.5 Pearson (exact)", mom["pearson"], config.EXP9_PEARSON_45, 0.01)
    u = 1.0 - np.exp(-x)
    rho_s = float(np.mean([np.corrcoef(u[:, i], u[:, j])[0, 1] for i in range(n) for j in range(i + 1, n)]))
    rho_p = float(np.mean([np.corrcoef(x[:, i], x[:, j])[0, 1] for i in range(n) for j in range(i + 1, n)]))
    add_check(rows, EXP, "Ex 4.5 Spearman rho (Monte Carlo, corr of F(X))", rho_s, mom["spearman"], config.EXP9_Z_MAX / np.sqrt(n_paths))
    add_check(rows, EXP, "Ex 4.5 Pearson (Monte Carlo)", rho_p, mom["pearson"], 2 * config.EXP9_Z_MAX / np.sqrt(n_paths))
    s = x.sum(axis=1)
    exact = example45_tvar_exact(level, ALPHA, n)
    add_check(rows, EXP, "Ex 4.5 TVaR_0.99 TME-above-l: exact quadrature", exact, config.EXP9_TARGETS_45["tme"], RND)
    add_check(rows, EXP, "Ex 4.5 TVaR_0.99 TME-above-l: Monte Carlo vs exact", tvar_sample(s, ALPHA), exact, config.EXP9_Z_MAX * tvar_mc_se(s, ALPHA))
    indep = gamma_mixture_tvar([1.0], [n], ALPHA)
    como = n * (1.0 + np.log(1.0 / (1.0 - ALPHA)))
    add_check(rows, EXP, "Ex 4.5 TVaR_0.99 independence Gamma(3,1)", indep, config.EXP9_TARGETS_45["independent"], RND)
    add_check(rows, EXP, "Ex 4.5 TVaR_0.99 co-monotone 3(1 + log 100)", como, config.EXP9_TARGETS_45["comonotone"], RND)
    return {"TME": exact, "independence": indep, "co-monotone": como}, x


def monotone_remap(rows: list[dict], x: np.ndarray) -> None:
    """Prop. 4.2: strictly increasing remaps keep exclusivity above h(l) and the rank correlation."""
    n, level = x.shape[1], config.EXP9_LEVEL_45
    sub = x[: config.EXP9_N_RANK]
    base = stats.spearmanr(sub[:, 0], sub[:, 1]).statistic
    for name in config.EXP9_MONOTONE_MAPS:
        h = MAPS[name]
        hx, hl = h(x), float(h(level))
        both = max(int(((hx[:, i] > hl) & (hx[:, j] > hl)).sum()) for i in range(n) for j in range(i + 1, n))
        add_check(rows, EXP, f"Prop 4.2 h={name}: max count of {{h(X_i) > h(l), h(X_j) > h(l)}}", both, 0.0, 0.0)
        add_check(rows, EXP, f"Prop 4.2 h={name}: P(h(X_i) > h(l)) - P(X_i > l)", float(np.mean(hx[:, 0] > hl) - np.mean(x[:, 0] > level)), 0.0, 0.0)
        rho = stats.spearmanr(hx[: config.EXP9_N_RANK, 0], hx[: config.EXP9_N_RANK, 1]).statistic
        add_check(rows, EXP, f"Prop 4.2 h={name}: Spearman after remap - before", float(rho - base), 0.0, 1e-12)
    add_check(rows, EXP, "Prop 4.2: empirical Spearman (rank based, sub-sample) vs exact",
              float(base), example45_moments(level)["spearman"], config.EXP9_Z_MAX / np.sqrt(len(sub)))


def make_figure(res44: dict[str, float], res45: dict[str, float]) -> None:
    """TVaR_0.99 bars for both examples."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=False)
    for ax, (title, res) in zip(axes, {"Example 4.4": res44, "Example 4.5": res45}.items()):
        bars = ax.bar(list(res), list(res.values()), color=["tab:blue", "tab:green", "tab:red"])
        ax.bar_label(bars, fmt="%.2f")
        ax.set_title(title)
        ax.set_ylabel("TVaR$_{0.99}$(S)")
    save_figure(fig, "exp_9_tvar_comparison")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 9)
    rows: list[dict] = []
    proposition_41(rows)
    res44 = example44(rows, rng, n_paths)
    res45, x = example45(rows, rng, n_paths)
    monotone_remap(rows, x)
    make_figure(res44, res45)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
