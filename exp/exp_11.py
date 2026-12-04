"""exp_11: most dangerous m-exclusive structure over the Frechet class with a common severity law
(Theorem 4.9, Corollary 4.10, Examples 4.11 and B.3)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import draw_from_pattern_law, draw_super_risk, exp_severity
from src import config
from src.exp6_tools import sharp_pattern_law
from src.exp9_tools import stop_loss_mc_se, tvar_mc_se
from src.exp10_tools import size_mixture
from src.exp11_tools import competitor_stop_loss, super_risk_variance
from src.patterns import m_exclusive_patterns, random_pattern_law
from src.reporting import add_check, add_flag, mixed_ks_pvalue, save_figure, save_rows, summarize
from src.risk import stop_loss_curve, tvar_sample, two_point_exponential_tvar
from src.super_risk import (super_risk_parameters, super_risk_stop_loss, super_risk_tvar, super_risk_tvar_closed_form)
from src.wraparound import exact_coverage_measure
from src.worst_case import ZeroInflatedExp, comonotone_tvar, independence_tvar_compound

EXP = "exp_11"
ALPHA = config.TVAR_LEVEL
RND = 0.006  # rounding tolerance of two-decimal values quoted in the paper
Z = config.EXP11_Z_MAX


def table_targets(setting: str, c: int) -> tuple[float | None, float]:
    """(Var, TVaR_0.99) of S# quoted in the paper (Var is only quoted for setting A)."""
    if setting.startswith("A"):
        return config.EXP11_TABLE2["most_dangerous_3_exclusive" if c == 2 else "most_dangerous_JE"]
    return None, config.EXP11_B3_TARGETS[c]


def parameter_checks(rows: list[dict], tag: str, setting: str, q: list[float], c: int) -> tuple[int, float]:
    """(r, t), the defining inequalities and the exact coverage of the pooled arcs."""
    r, t = super_risk_parameters(q, c)
    r_exp, t_exp = config.EXP11_EXPECTED_RT[(setting, c)]
    add_flag(rows, EXP, f"{tag}: r = {r_exp}", r == r_exp, r)
    add_check(rows, EXP, f"{tag}: t", t, t_exp, 1e-12)
    add_flag(rows, EXP, f"{tag}: q_i > t for i <= r, q_j <= t for j > r, t <= 1",
             all(x > t for x in q[:r]) and all(x <= t + 1e-12 for x in q[r:]) and t <= 1.0)
    add_check(rows, EXP, f"{tag}: pooled mass (c - r) t = sum_{{j>r}} q_j", (c - r) * t, float(np.sum(q[r:])), 1e-12)
    cover = exact_coverage_measure(np.asarray(q[r:]) / t, 1.0)
    add_flag(rows, EXP, f"{tag}: pooled arcs q_j/t cover every theta exactly c - r = {c - r} times (exact)",
             set(cover) == {c - r} and abs(cover[c - r] - 1.0) < 1e-12, float(sum(cover.values())))
    return r, t


def simulation_checks(rows: list[dict], tag: str, q: list[float], c: int, r: int, t: float, rng: np.random.Generator, n_paths: int) -> np.ndarray:
    """Marginals, exclusivity cap, comonotone pooled severities and stop-loss of the simulated X#."""
    n = len(q)
    draw = draw_super_risk(q, c, n_paths, rng)
    x, u = draw["X"], draw["u"]
    ks = min(mixed_ks_pvalue(x[:, j], lambda v, qj=q[j]: 1.0 - qj * np.exp(-v), 1.0 - q[j], rng) for j in range(n))
    add_check(rows, EXP, f"{tag}: marginals zero-inflated Exp(1): min KS p-value (Bonferroni over lines)", ks, passed=ks > config.KS_ALPHA / n)
    pos = x > 0
    kappa = pos.sum(axis=1)
    p_kappa = float(np.mean(kappa == c))
    add_flag(rows, EXP, f"{tag}: empirical max |A| <= c = {c}", int(kappa.max()) <= c, kappa.max())
    add_flag(rows, EXP, f"{tag}: |A| = c on every year with U > 1 - t", bool(np.all(kappa[u > 1.0 - t] == c)))
    add_check(rows, EXP, f"{tag}: P(|A| = c) vs t (z)", abs(p_kappa - t) / np.sqrt(t * (1 - t) / n_paths), 0.0, Z)
    pooled_pos = pos[:, r:]
    hi = np.where(pooled_pos, x[:, r:], -np.inf).max(axis=1)
    lo = np.where(pooled_pos, x[:, r:], np.inf).min(axis=1)
    spread = (hi - lo)[pooled_pos.any(axis=1)]
    add_check(rows, EXP, f"{tag}: pooled lines share one severity (max spread within a year)", float(spread.max()), 0.0, 1e-12)
    s = x.sum(axis=1)
    d_mc = np.array(config.EXP11_D_MC)
    pi_exact = super_risk_stop_loss(q, c, d_mc)
    keep = pi_exact >= config.EXP11_PI_MIN
    z = [abs(stop_loss_curve(s, [d])[0] - p) / stop_loss_mc_se(s, d) for d, p in zip(d_mc[keep], pi_exact[keep])]
    add_check(rows, EXP, f"{tag}: max z of Monte Carlo Pi_S#(d) vs quadrature", max(z), 0.0, Z)
    return s


def risk_checks(rows: list[dict], tag: str, setting: str, q: list[float], c: int, s: np.ndarray) -> float:
    """TVaR_0.99 and variance of S#: Monte Carlo, quantile quadrature, closed form, paper values."""
    var_t, tvar_t = table_targets(setting, c)
    quad, closed = super_risk_tvar(q, c, ALPHA), super_risk_tvar_closed_form(q, c, ALPHA)
    add_check(rows, EXP, f"{tag}: TVaR_0.99 closed form vs quantile quadrature", closed, quad, 1e-9)
    add_check(rows, EXP, f"{tag}: TVaR_0.99 closed form vs paper", closed, tvar_t, RND)
    add_check(rows, EXP, f"{tag}: TVaR_0.99 Monte Carlo vs closed form", tvar_sample(s, ALPHA), closed, Z * tvar_mc_se(s, ALPHA))
    var_q = super_risk_variance(q, c)
    se_var = float(np.std((s - s.mean()) ** 2) / np.sqrt(len(s)))
    add_check(rows, EXP, f"{tag}: Var(S#) Monte Carlo vs quadrature", float(s.var()), var_q, Z * se_var)
    if var_t is not None:
        add_check(rows, EXP, f"{tag}: Var(S#) quadrature vs paper", var_q, var_t, RND)
        tau, t = float(np.sum(q)), super_risk_parameters(q, c)[1]
        add_check(rows, EXP, f"{tag}: Var(S#) exact t 2 c^2 - tau^2", t * 2 * c * c - tau**2, var_t, RND)
    return closed


def competitor_checks(rows: list[dict], tag: str, q: list[float], c: int, rng: np.random.Generator, n_paths: int) -> dict:
    """Convex-order maximality of S#: random c-capped laws with two severity dressings, exact stop-loss premiums."""
    n, d, tol = len(q), config.EXP11_D_GRID, config.EXP11_TOL
    pi_sharp = super_risk_stop_loss(q, c, d)
    pats = m_exclusive_patterns(n, c + 1)
    curves = {"independent severities": [], "common severity": []}
    z_max, npath = 0.0, min(config.EXP11_N_PATHS_COMPETITOR, n_paths)
    for k in range(config.EXP11_N_COMPETITORS):
        probs = random_pattern_law(q, pats, rng)
        for name, curve in competitor_stop_loss(pats, probs, n, d).items():
            curves[name].append(curve)
        if k == 0:
            s = draw_from_pattern_law(pats, probs, npath, rng, exp_severity())["X"].sum(axis=1)
            exact = curves["independent severities"][0]
            idx = [int(np.argmin(np.abs(d - x))) for x in config.EXP11_D_MC]
            idx = [i for i in idx if exact[i] >= config.EXP11_PI_MIN]
            z_max = max(abs(stop_loss_curve(s, [d[i]])[0] - exact[i]) / stop_loss_mc_se(s, d[i]) for i in idx)
    for name, cs in curves.items():
        gap = float(np.min(pi_sharp[None, :] - np.array(cs)))
        add_check(rows, EXP, f"{tag}: min over {len(cs)} competitors and d of Pi_S#(d) - Pi_S(d), {name}", gap, passed=gap >= -tol)
        add_check(rows, EXP, f"{tag}: max |Pi_S(0) - tau|, {name}", float(np.max(np.abs(np.array(cs)[:, 0] - np.sum(q)))), 0.0, tol)
    add_check(rows, EXP, f"{tag}: Pi_S#(0) = tau", float(pi_sharp[0]), float(np.sum(q)), tol)
    add_check(rows, EXP, f"{tag}: Monte Carlo of a competitor (independent severities): max z vs exact", z_max, 0.0, Z)
    if super_risk_parameters(q, c)[0] == 0:
        w, k = size_mixture(*sharp_pattern_law(q, c + 1), n)
        tight = competitor_stop_loss(*sharp_pattern_law(q, c + 1), n, d)["common severity"]
        add_check(rows, EXP, f"{tag}: X# pattern law with a common severity attains Pi_S#, max abs error", float(np.max(np.abs(tight - pi_sharp))), 0.0, tol)
    return {"sharp": pi_sharp, **curves}


def example_b3_block(rows: list[dict], q: list[float], tvars: dict[int, float]) -> dict[str, float]:
    """Comonotone and independence benchmarks of Example B.3."""
    margs = [ZeroInflatedExp(x) for x in q]
    como = comonotone_tvar(margs, ALPHA)
    closed = float(np.sum(np.log(q)) + len(q) * (1.0 + np.log(1.0 / (1.0 - ALPHA))))
    add_check(rows, EXP, "Example B.3 comonotone TVaR_0.99: quantile integrals vs closed form", como, closed, 1e-9)
    add_check(rows, EXP, "Example B.3 comonotone TVaR_0.99 vs paper", como, config.EXP11_B3_COMONOTONE, RND)
    indep = independence_tvar_compound(margs, ALPHA)
    add_flag(rows, EXP, "Example B.3 TVaR_0.99: S#(c=2) <= S#(c=3) <= comonotone and independence <= comonotone",
             tvars[2] <= tvars[3] <= como and indep <= como, indep)
    return {"S# c=2": tvars[2], "S# c=3": tvars[3], "comonotone": como, "independence": indep}


def comonotone_block_a(rows: list[dict]) -> dict[str, float]:
    """Comonotone sum S = 10 Y 1{U > 0.85} of Setting A (no exclusivity)."""
    q, n = config.EXP10_Q, config.EXP10_N
    var_t, tvar_t = config.EXP11_TABLE2["comonotone"]
    tvar = two_point_exponential_tvar(n, q, ALPHA)
    add_check(rows, EXP, "Setting A comonotone: TVaR_0.99 = 10 (1 + log 15)", tvar, tvar_t, RND)
    add_check(rows, EXP, "Setting A comonotone: Var = 200 q - tau^2", q * 2 * n * n - (n * q) ** 2, var_t, RND)
    return {"comonotone": tvar}


def make_figures(curves: dict, b3: dict[str, float]) -> None:
    """Stop-loss curves of S# against competitors; TVaR bars of Example B.3."""
    d = config.EXP11_D_GRID
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (key, cur) in zip(axes.ravel(), curves.items()):
        for i, name in enumerate(("independent severities", "common severity")):
            for j, c in enumerate(cur[name]):
                ax.plot(d, c, color=("lightsteelblue", "navajowhite")[i], lw=0.8, label=f"competitors, {name}" if j == 0 else None)
        ax.plot(d, cur["sharp"], "k", lw=1.6, label="$S^\\#$")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 3)
        ax.set_title(key)
        ax.set_xlabel("retention d")
        ax.set_ylabel("$\\Pi_S(d)$")
    axes[0, 0].legend(fontsize=7)
    save_figure(fig, "exp_11_stop_loss")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.bar(list(b3), list(b3.values()), color=["tab:blue", "tab:cyan", "tab:red", "tab:green"])
    ax.bar_label(bars, fmt="%.2f")
    ax.set_ylabel("TVaR$_{0.99}$(S)")
    ax.set_title("Example B.3")
    save_figure(fig, "exp_11_b3_tvar")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 11)
    rows: list[dict] = []
    curves, b3_tvars = {}, {}
    for setting, (q, caps) in config.EXP11_SETTINGS.items():
        for c in caps:
            tag = f"{setting} c={c}"
            r, t = parameter_checks(rows, tag, setting, q, c)
            s = simulation_checks(rows, tag, q, c, r, t, rng, n_paths)
            tvar = risk_checks(rows, tag, setting, q, c, s)
            del s
            curves[tag] = competitor_checks(rows, tag, q, c, rng, n_paths)
            if setting.startswith("B"):
                b3_tvars[c] = tvar
    comonotone_block_a(rows)
    b3 = example_b3_block(rows, config.EXP11_Q_B3, b3_tvars)
    make_figures(curves, b3)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
