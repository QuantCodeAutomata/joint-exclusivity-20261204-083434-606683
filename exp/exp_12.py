"""exp_12: worst-case TVaR under a cap on simultaneous exceedances (Theorem 4.12, eq. (4.9), Examples 4.4, 4.5, 4.13, Table 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import integrate, optimize, stats

from data.generate_synthetic import draw_example45, draw_tail_me_example44
from src import config
from src.reporting import add_check, add_flag, save_figure, save_rows, save_table, summarize
from src.risk import tvar_sample, zero_inflated_exp_ppf
from src.worst_case import (ZeroInflatedExp, comonotone_tvar, excess_worst_case, g_derivative, g_function,
                            independence_tvar_compound, lambda_bounds, solve_cvxpy, water_filling)

EXP = "exp_12"
ALPHA = config.EXP12_ALPHA
SETTINGS = {  # name -> (marginals, p, caps)
    "A": ([ZeroInflatedExp(1.0)] * config.EXP12_N_A, [config.EXP12_P_A] * config.EXP12_N_A, [5, 4, 3, 2, 1]),
    "B": ([ZeroInflatedExp(0.5)] * config.EXP12_N_B, [0.1] * config.EXP12_N_B, [1, 2, 3]),
    "C": ([ZeroInflatedExp(1.0)] * config.EXP12_N_C, [0.1] * config.EXP12_N_C, [1]),
}


def concavity_gaps(marg: ZeroInflatedExp, p: float, n_points: int) -> tuple[float, float, float, float]:
    """(min first difference, max second difference, derivative error, quadrature error) of g on Lambda."""
    lo, hi = lambda_bounds(p, ALPHA)
    grid = np.linspace(lo, hi, n_points)
    g = np.array([g_function(marg, p, ALPHA, x) for x in grid])
    ppf = zero_inflated_exp_ppf(marg.q)
    quad_err = 0.0
    for x, gx in zip(grid[::8], g[::8]):
        parts = [integrate.quad(ppf, a, b, points=[1 - marg.q] if a < 1 - marg.q < b else None, limit=400, epsabs=1e-13)[0]
                 for a, b in ((1.0 - x, 1.0), (1.0 - p - (1.0 - ALPHA) + x, 1.0 - p)) if b > a]
        quad_err = max(quad_err, abs(sum(parts) - gx))
    mid, h = grid[1:-1], 1e-7
    fd = [(g_function(marg, p, ALPHA, x + h) - g_function(marg, p, ALPHA, x - h)) / (2 * h) - g_derivative(marg, p, ALPHA, x)
          for x in mid]
    return float(np.diff(g).min()), float(np.diff(g, 2).max()), float(np.max(np.abs(fd))), quad_err


def concavity_checks(rows: list[dict]) -> None:
    """Check (1): g_i concave and non-decreasing on Lambda_i; g_function equals direct quadrature."""
    cases = {f"setting {k}": (m[0][0], m[1][0]) for k, m in SETTINGS.items()}
    cases |= {f"hetero line {i + 1}": (ZeroInflatedExp(q), p) for i, (q, p) in
              enumerate(zip(config.EXP12_HETERO_Q, config.EXP12_HETERO_P))}
    for name, (marg, p) in cases.items():
        d1, d2, fd, qe = concavity_gaps(marg, p, config.EXP12_FD_POINTS)
        add_flag(rows, EXP, f"{name}: g non-decreasing on Lambda (min first difference >= 0)", d1 >= -1e-12, d1)
        add_flag(rows, EXP, f"{name}: g concave on Lambda (max second difference <= 0)", d2 <= 1e-12, d2)
        add_check(rows, EXP, f"{name}: g' vs central finite difference of g", fd, 0.0, 1e-5)
        add_check(rows, EXP, f"{name}: g vs scipy.integrate.quad of the quantile function", qe, 0.0, 1e-9)


def solver_checks(rows: list[dict], name: str, margs: list, p: list[float], caps: list[float]) -> dict[float, float]:
    """Check (2): water-filling vs cvxpy, KKT structure.  Returns cap -> W_c (water-filling)."""
    out = {}
    for c in caps:
        wf, cv = water_filling(margs, p, ALPHA, c), solve_cvxpy(margs, p, ALPHA, c)
        tag = f"{name} c={c:g}"
        out[c] = wf["W"]
        add_check(rows, EXP, f"{tag}: |W water-filling - W cvxpy|", abs(wf["W"] - cv["W"]), 0.0, config.EXP12_SOLVER_TOL)
        lam, mu = wf["lambda"], wf["mu"]
        bounds = [lambda_bounds(pi, ALPHA) for pi in p]
        add_flag(rows, EXP, f"{tag}: lambda feasible and budget respected",
                 all(b[0] - 1e-12 <= x <= b[1] + 1e-12 for x, b in zip(lam, bounds)) and lam.sum() <= c * (1 - ALPHA) + 1e-12,
                 lam.sum() - c * (1 - ALPHA))
        marg = np.array([g_derivative(m, pi, ALPHA, x) for m, pi, x in zip(margs, p, lam)])
        free = np.array([b[0] + 1e-9 < x < b[1] - 1e-9 for x, b in zip(lam, bounds)])
        if free.any():
            add_check(rows, EXP, f"{tag}: marginal gains equal on lines inside Lambda", float(np.ptp(marg[free])), 0.0, 1e-7)
        kkt = all(marg[i] >= mu - 1e-7 for i in range(len(p)) if lam[i] >= bounds[i][1] - 1e-9) and \
            all(marg[i] <= mu + 1e-7 for i in range(len(p)) if lam[i] <= bounds[i][0] + 1e-9)
        add_flag(rows, EXP, f"{tag}: KKT sign conditions at the bounds of Lambda", kkt)
    return out


def hetero_checks(rows: list[dict]) -> None:
    """Heterogeneous marginals: different lambda_i, equal marginal gains on the interior lines."""
    margs = [ZeroInflatedExp(q) for q in config.EXP12_HETERO_Q]
    p = config.EXP12_HETERO_P
    solver_checks(rows, "hetero", margs, p, config.EXP12_HETERO_CAPS)
    lam = water_filling(margs, p, ALPHA, 1.0)["lambda"]
    add_flag(rows, EXP, "hetero c=1: optimal lambda_i not all equal", float(np.ptp(lam)) > 1e-5, float(np.ptp(lam)))
    add_check(rows, EXP, "hetero c=1: sum lambda = c (1-alpha)", float(lam.sum()), 1.0 * (1 - ALPHA), 1e-12)
    for c in config.EXP12_HETERO_CAPS:
        w = water_filling(margs, p, ALPHA, c)["W"]
        best = max(sum(g_function(m, pi, ALPHA, x) for m, pi, x in zip(margs, p, lam_r)) / (1 - ALPHA)
                   for lam_r in _random_feasible(p, c, np.random.default_rng(config.SEED + 12), 2000))
        add_flag(rows, EXP, f"hetero c={c:g}: W_c not beaten by 2000 random feasible lambda", w >= best - 1e-12, w - best)


def _random_feasible(p: list[float], c: float, rng: np.random.Generator, n: int) -> list[np.ndarray]:
    """Random feasible points of Lambda_1 x ... x Lambda_n intersected with sum <= c(1-alpha)."""
    bounds = np.array([lambda_bounds(pi, ALPHA) for pi in p])
    pts = bounds[:, 0] + rng.random((n, len(p))) * (bounds[:, 1] - bounds[:, 0])
    scale = np.minimum(1.0, (c * (1 - ALPHA) - bounds[:, 0].sum()) / np.maximum((pts - bounds[:, 0]).sum(axis=1), 1e-300))
    return list(bounds[:, 0] + (pts - bounds[:, 0]) * scale[:, None])


def example45_exact_tvar() -> float:
    """Exact TVaR_0.99 of the Example 4.5 construction (n = 3): 0.7 mass on 3W, 0.3 on l + E + 2W, W ~ Exp(1) | W <= l."""
    level, f = np.log(10.0), lambda w: np.exp(-w) / 0.9

    def surv_severe(s: float) -> float:
        """P(l + E + 2W > s)."""
        upper = min(level, max((s - level) / 2.0, 0.0))
        below = integrate.quad(lambda w: f(w) * (1 - np.exp(-(s - level - 2 * w))), 0, upper, epsabs=1e-13)[0]
        return 1.0 - below

    def surv(s: float) -> float:
        return 0.7 * (1.0 - min((1 - np.exp(-s / 3.0)) / 0.9, 1.0)) + 0.3 * surv_severe(s)

    var = optimize.brentq(lambda s: surv(s) - (1 - ALPHA), 1.0, 20.0, xtol=1e-13)
    return var + integrate.quad(surv, var, 40.0, epsabs=1e-13, limit=200)[0] / (1 - ALPHA)


def tail_se(sample: np.ndarray) -> float:
    """Standard error of the empirical TVaR_alpha via the Rockafellar-Uryasev representation VaR + E(S - VaR)+/(1 - alpha)."""
    var = float(np.quantile(sample, ALPHA))
    return float((var + np.maximum(sample - var, 0.0) / (1 - ALPHA)).std() / np.sqrt(len(sample)))


def table3_checks(rows: list[dict], w_total: dict, w_excess: dict) -> pd.DataFrame:
    """Check (3): Table 3, benchmarks, increasing returns."""
    margs, p, _ = SETTINGS["A"]
    como, indep = comonotone_tvar(margs, ALPHA), independence_tvar_compound(margs, ALPHA)
    tol = config.EXP12_TABLE_TOL
    for c in sorted(w_total, reverse=True):
        add_check(rows, EXP, f"Table 3 total c={c}: W_c", w_total[c], config.EXP12_TABLE3_TOTAL[c], tol)
        add_check(rows, EXP, f"Table 3 total c={c}: lambda_i = min(p, (1-alpha)c/n)", water_filling(margs, p, ALPHA, c)["lambda"][0],
                  min(0.1, (1 - ALPHA) * c / config.EXP12_N_A), 1e-12)
        pe = config.EXP12_P_A * config.EXP12_N_A
        add_check(rows, EXP, f"Table 3 excess c={c}: closed form vs worst-case programme", w_excess[c],
                  excess_worst_case(pe, c, ALPHA), 1e-9)
        add_check(rows, EXP, f"Table 3 excess c={c}: W_c", w_excess[c], config.EXP12_TABLE3_EXCESS[c], tol)
    add_check(rows, EXP, "Table 3 total: independence TVaR_0.99 (Gamma(5,1) exact)", indep, config.EXP12_INDEP_TOTAL, tol)
    add_check(rows, EXP, "Table 3 total: Gamma(5,1) TVaR vs direct formula", indep, float(_gamma5_tvar()), 1e-9)
    add_check(rows, EXP, "Table 3 total: comonotone = 5 (1 + log 100)", como, 5 * (1 + np.log(100.0)), 1e-12)
    add_check(rows, EXP, "Table 3 total: W_5 = comonotone", w_total[5], como, 1e-9)
    ind_ex = independence_tvar_compound([ZeroInflatedExp(1.0)] * config.EXP12_N_A, ALPHA, level=np.log(10.0))
    add_check(rows, EXP, "Table 3 excess: independence benchmark (compound Binomial(5, 0.1) of Exp(1))", ind_ex, config.EXP12_INDEP_EXCESS, tol)
    caps = sorted(w_total, reverse=True)
    diffs = {c: w_total[c] - w_total[c - 1] for c in caps[:-1]}
    paper = {c: config.EXP12_TABLE3_TOTAL[c] - config.EXP12_TABLE3_TOTAL[c - 1] for c in diffs}
    for c, d in diffs.items():
        add_check(rows, EXP, f"increasing returns: W_{c} - W_{c - 1}", d, paper[c], config.EXP12_DIFF_TOL)
    vals = [diffs[c] for c in sorted(diffs, reverse=True)]
    add_flag(rows, EXP, "increasing returns: successive differences increase as the cap tightens (W_c concave in c)",
             all(a < b for a, b in zip(vals, vals[1:])), vals[-1] - vals[0])
    share = (como - w_total[1]) / (como - indep)
    add_check(rows, EXP, "Example 4.13: share of the gap closed by c = 1", share, config.EXP12_SPREAD_GAP_CLOSED, 0.01)
    return pd.DataFrame({"cap_c": caps, "W_c_total": [w_total[c] for c in caps], "paper_total": [config.EXP12_TABLE3_TOTAL[c] for c in caps],
                         "W_c_excess": [w_excess[c] for c in caps], "paper_excess": [config.EXP12_TABLE3_EXCESS[c] for c in caps],
                         "diff_to_next": [diffs.get(c, np.nan) for c in caps], "independence_total": indep, "comonotone_total": como,
                         "independence_excess": ind_ex})


def _gamma5_tvar() -> float:
    """TVaR_0.99 of Gamma(5, 1): VaR + E[(S - VaR)+]/(1 - alpha), with E[(S-d)+] = 5 sf_6(d) - d sf_5(d)."""
    var = stats.gamma.ppf(ALPHA, 5)
    return var + (5 * stats.gamma.sf(var, 6) - var * stats.gamma.sf(var, 5)) / (1 - ALPHA)


def example_checks(rows: list[dict], rng: np.random.Generator, n_paths: int) -> None:
    """Checks (4), (5): Examples 4.4 and 4.5 and the explicit constructions."""
    margs, p, caps = SETTINGS["B"]
    wb = solver_checks(rows, "B (Ex. 4.4)", margs, p, caps)
    for c in caps:
        add_check(rows, EXP, f"Example 4.4: W_{c}", wb[c], config.EXP12_EX44[c], config.EXP12_TABLE_TOL)
    add_check(rows, EXP, "Example 4.4: W_3 = comonotone", wb[3], comonotone_tvar(margs, ALPHA), 1e-9)
    margs, p, caps = SETTINGS["C"]
    wc = solver_checks(rows, "C (Ex. 4.5)", margs, p, caps)
    add_check(rows, EXP, "Example 4.5: W_1", wc[1], config.EXP12_EX45, config.EXP12_TABLE_TOL)
    s45 = draw_example45(n_paths, rng)["X"].sum(axis=1)
    t45, exact45 = tvar_sample(s45, ALPHA), example45_exact_tvar()
    add_check(rows, EXP, "Example 4.5 construction: exact TVaR_0.99 (quadrature) vs 9.01", exact45, 9.01, config.EXP12_TABLE_TOL)
    add_check(rows, EXP, "Example 4.5 construction: MC TVaR vs exact", t45, exact45, config.EXP12_TVAR_Z * tail_se(s45))
    add_flag(rows, EXP, "Example 4.5: W_1 >= TVaR of the explicit construction", wc[1] >= exact45, wc[1] - exact45)
    s44 = draw_tail_me_example44(n_paths, rng)["X"].sum(axis=1)
    t44, exact44 = tvar_sample(s44, ALPHA), 1.0 + np.log(150.0)
    add_check(rows, EXP, "Example 4.4 TME construction: exact TVaR = 1 + log 150 vs 6.01", exact44, 6.01, config.EXP12_TABLE_TOL)
    add_check(rows, EXP, "Example 4.4 TME construction: MC TVaR vs exact", t44, exact44, config.EXP12_TVAR_Z * tail_se(s44))
    add_flag(rows, EXP, "Example 4.4: TME TVaR <= W_1", exact44 <= wb[1], wb[1] - exact44)


def make_figure(table: pd.DataFrame) -> None:
    """W_c against the cap for the total loss and the total excess, with the independence benchmarks."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(table["cap_c"], table["W_c_total"], "o-", label="total loss $W_c$")
    ax.plot(table["cap_c"], table["W_c_excess"], "s-", label="total excess $W_c$")
    ax.axhline(table["independence_total"][0], c="tab:blue", ls="--", label="independence (total)")
    ax.axhline(table["independence_excess"][0], c="tab:orange", ls="--", label="independence (excess)")
    ax.set_xlabel("cap $c$ on simultaneous exceedances")
    ax.set_ylabel(r"worst-case TVaR$_{0.99}$")
    ax.set_xticks(table["cap_c"])
    ax.legend()
    save_figure(fig, "exp_12_worst_case_vs_cap")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 12)
    rows: list[dict] = []
    concavity_checks(rows)
    margs, p, caps = SETTINGS["A"]
    w_total = solver_checks(rows, "A total", margs, p, caps)
    ex_margs = [ZeroInflatedExp(config.EXP12_P_A)] * config.EXP12_N_A
    w_excess = {c: water_filling(ex_margs, p, ALPHA, c)["W"] for c in caps}
    table = table3_checks(rows, w_total, w_excess)
    hetero_checks(rows)
    example_checks(rows, rng, n_paths)
    save_table("exp_12_table3", table)
    make_figure(table)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
