"""exp_7: laminar multi-peril programme (Corollary 3.23, Example 3.24, Proposition 3.26, Theorem 3.22)."""

from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import (draw_comonotone_indicators, draw_from_pattern_law, draw_independent_indicators,
                                     draw_wraparound, exp_severity, lognormal_severity)
from src import config
from src.exp6_tools import COUNT_FUNCTIONS, circle_pattern_law, count_expectation
from src.inclusion_exclusion import zero_outside
from src.patterns import (Pattern, all_patterns, chi_coefficients, laminar_admissible, laminar_patterns, polytope_lp,
                          random_pattern_law, separating_witness)
from src.reporting import add_check, add_flag, save_figure, save_rows, summarize
from src.wraparound import exact_coverage_measure, arc_membership, tau_of

EXP = "exp_7"
TOL = 1e-9
Law = tuple[list[Pattern], np.ndarray]


def sites() -> list[tuple[int, ...]]:
    """The three site blocks (all laminar members except the full set N)."""
    return [tuple(L) for L, _ in config.EXP7_LAMINAR[:-1]]


def violation_prob(mask: np.ndarray) -> dict[str, float]:
    """Frequency of a violated capacity, per laminar member."""
    return {str(list(L)): float(np.mean(mask[:, list(L)].sum(axis=1) > cap)) for L, cap in config.EXP7_LAMINAR}


def independent_law(q: list[float]) -> Law:
    """Exact pattern law of independent claim indicators."""
    pats = all_patterns(len(q))
    return pats, np.array([np.prod([q[i] if i in p else 1 - q[i] for i in range(len(q))]) for p in pats])


def comonotone_law(q: list[float]) -> Law:
    """Exact pattern law of co-monotone indicators B_i = 1{U > 1 - q_i}."""
    cuts = np.unique(np.concatenate([[0.0, 1.0], 1.0 - np.asarray(q)]))
    law: dict[Pattern, float] = {}
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        pat = tuple(i for i, qi in enumerate(q) if 0.5 * (lo + hi) > 1 - qi)
        law[pat] = law.get(pat, 0.0) + float(hi - lo)
    return list(law), np.array(list(law.values()))


def site_count_expectation(law: Law, site: tuple[int, ...], f: str) -> float:
    """E f(|A intersect site|) under a pattern law."""
    pats, probs = law
    return count_expectation([tuple(i for i in p if i in site) for p in pats], probs, COUNT_FUNCTIONS[f])


def site_variance(law: Law, site: tuple[int, ...]) -> float:
    """Var(|A intersect site|) under a pattern law."""
    pats, probs = law
    local = [tuple(i for i in p if i in site) for p in pats]
    return count_expectation(local, probs, lambda k: k ** 2) - count_expectation(local, probs, lambda k: k) ** 2


def z_mean(values: np.ndarray, target: float) -> float:
    """Standardised deviation of a sample mean from ``target``."""
    se = float(np.std(values)) / np.sqrt(len(values))
    dev = abs(float(np.mean(values)) - target)
    return dev / se if se > 1e-12 else (0.0 if dev < TOL else np.inf)


def admissibility_checks(rows: list[dict]) -> None:
    """(3.23): site sums <= capacities, tau <= c_N, ME impossible."""
    q, fam = config.EXP7_Q, config.EXP7_LAMINAR
    res = laminar_admissible(q, fam)
    for L, cap in fam[:-1]:
        add_check(rows, EXP, f"site sum {list(L)}", res[f"sum_{list(L)}"], sum(q[i] for i in L), TOL)
        add_flag(rows, EXP, f"site {list(L)}: sum <= capacity {cap}", res[f"sum_{list(L)}"] <= cap + TOL, res[f"sum_{list(L)}"])
    tau, cap_n = tau_of(q), fam[-1][1]
    add_check(rows, EXP, "tau", tau, 2.0, TOL)
    add_flag(rows, EXP, "(3.23) admissible: laminar_admissible", bool(res["admissible"]))
    add_flag(rows, EXP, "tau <= c_N", tau <= cap_n + TOL, tau - cap_n)
    add_flag(rows, EXP, "ME impossible (tau > 1)", tau > 1)


def exact_arc_checks(rows: list[dict]) -> Law:
    """Exact arc arithmetic and a fine theta grid: two active covers per period, in different sites."""
    q = config.EXP7_Q
    exact = exact_coverage_measure(q)
    add_check(rows, EXP, "exact Lebesgue measure of coverage count 2", exact.get(2, 0.0), 1.0, TOL)
    add_flag(rows, EXP, "exact coverage support = {2}", set(exact) == {2})
    theta = np.linspace(0.0, 1.0, config.EXP7_GRID_POINTS, endpoint=False)
    mask = arc_membership(theta, q, 1.0)
    add_flag(rows, EXP, "theta grid: coverage count 2 everywhere", bool(np.all(mask.sum(axis=1) == 2)))
    for site in sites():
        total = sum(q[i] for i in site)
        cnt = mask[:, list(site)].sum(axis=1)
        add_flag(rows, EXP, f"theta grid: site {list(site)} count in {{0,1}} (arc total {total:.2f} <= 1)", bool(cnt.max() <= 1), float(cnt.max()))
    law = circle_pattern_law(q, 1.0)
    allowed = set(laminar_patterns(len(q), config.EXP7_LAMINAR))
    add_flag(rows, EXP, "exact pattern law supported on K (no forbidden pattern)", all(p in allowed for p in law[0]))
    add_flag(rows, EXP, "exact: every active pair is cross-site", all(len(p) == 2 and not any(set(p) <= set(s) for s in sites()) for p in law[0]))
    return law


def mc_pattern_checks(rows: list[dict], law: Law, rng: np.random.Generator, n_paths: int) -> None:
    """Pattern frequencies of the wrap-around over all 64 patterns versus the laminar pattern set."""
    q, n = config.EXP7_Q, len(config.EXP7_Q)
    mask = draw_wraparound(q, n_paths, rng, exp_severity())["mask"]
    allowed = set(laminar_patterns(n, config.EXP7_LAMINAR))
    forbidden = [p for p in all_patterns(n) if p not in allowed]
    add_check(rows, EXP, "number of forbidden patterns (64 - |K|)", len(forbidden), 64 - len(allowed), 0)
    pow2 = 1 << np.arange(n)
    code = mask.astype(int) @ pow2
    freq = np.bincount(code, minlength=2 ** n) / n_paths
    idx = lambda p: sum(1 << i for i in p)  # noqa: E731
    add_check(rows, EXP, "MC: total frequency of forbidden patterns", float(sum(freq[idx(p)] for p in forbidden)), 0.0, 0.0)
    add_check(rows, EXP, "MC: P(|A| = 2)", float(np.mean(mask.sum(axis=1) == 2)), 1.0, 0.0)
    exact = dict(zip(*law))
    worst = max(abs(freq[idx(p)] - exact.get(p, 0.0)) / np.sqrt(max(exact.get(p, 0.0), 1e-3) * n_paths ** -1) for p in allowed)
    add_check(rows, EXP, "MC: max standardised deviation of allowed-pattern frequencies", worst, 0.0, config.EXP7_Z_MAX)
    add_check(rows, EXP, "MC: capacity violation frequency (wrap-around)", max(violation_prob(mask).values()), 0.0, 0.0)


def label_arrangement_checks(rows: list[dict], rng: np.random.Generator, n_paths: int) -> None:
    """K-exclusivity versus mislabelled JE wrap-around and independent indicators."""
    q, n = config.EXP7_Q, len(config.EXP7_Q)
    order = list(config.EXP7_JE_ORDER)
    pats, probs = circle_pattern_law([q[i] for i in order], 1.0)
    relabelled = [tuple(sorted(order[j] for j in p)) for p in pats]
    allowed = set(laminar_patterns(n, config.EXP7_LAMINAR))
    bad = sum(p for pat, p in zip(relabelled, probs) if pat not in allowed)
    add_check(rows, EXP, "exact: P(forbidden pattern) of JE wrap-around with order (1,3,2,4,5,6) > 0", bad, passed=bad > 1e-6)
    inv = np.argsort(order)
    mask = draw_wraparound([q[i] for i in order], n_paths, rng, exp_severity())["mask"][:, inv]
    add_check(rows, EXP, "MC: capacity violation frequency (JE order 1,3,2,4,5,6)", max(violation_prob(mask).values()), bad,
              4 * np.sqrt(bad * (1 - bad) / n_paths) + 1e-4)
    add_flag(rows, EXP, "mislabelled JE has |A| in {1,2} only (still JE)", bool(mask.sum(axis=1).max() <= n - 1))
    ind_law = independent_law(q)
    ind_bad = sum(p for pat, p in zip(*ind_law) if pat not in allowed)
    ind = draw_independent_indicators(q, n_paths, rng, exp_severity())["mask"]
    viol = float(np.mean([tuple(np.flatnonzero(r)) not in allowed for r in ind[: min(n_paths, 20000)]]))
    add_check(rows, EXP, "independent indicators: capacity violation frequency vs exact", viol, ind_bad,
              4 * np.sqrt(ind_bad * (1 - ind_bad) / min(n_paths, 20000)) + 1e-4)
    add_flag(rows, EXP, "independent indicators violate capacities", ind_bad > 0.1, ind_bad)


def site_variance_checks(rows: list[dict], wrap: Law, rng: np.random.Generator, n_paths: int) -> dict:
    """Per-site claim-count laws: wrap-around is minimal in convex order (exact and Monte Carlo)."""
    q = config.EXP7_Q
    laws = {"wrap-around": wrap, "independent": independent_law(q), "co-monotone": comonotone_law(q)}
    samples = {"wrap-around": draw_wraparound(q, n_paths, rng, exp_severity())["mask"],
               "independent": draw_independent_indicators(q, n_paths, rng, exp_severity())["mask"],
               "co-monotone": draw_comonotone_indicators(q, n_paths, rng, exp_severity())["mask"]}
    variances: dict = {}
    for site in sites():
        s = sum(q[i] for i in site)
        targets = {"wrap-around": s * (1 - s), "independent": sum(q[i] * (1 - q[i]) for i in site)}
        for name, law in laws.items():
            var = site_variance(law, site)
            variances[(site, name)] = var
            if name in targets:
                add_check(rows, EXP, f"site {list(site)} Var count {name} (exact)", var, targets[name], TOL)
            else:
                add_check(rows, EXP, f"site {list(site)} Var count {name} (exact{'; paper quotes 0.81' if site == (0, 1) else ''})", var)
            cnt = samples[name][:, list(site)].sum(axis=1).astype(float)
            add_check(rows, EXP, f"site {list(site)} Var count {name} (MC)", float(cnt.var()), var, 5 * (var + 0.1) * np.sqrt(2.0 / n_paths) + 1e-4)
            zs = max(z_mean(COUNT_FUNCTIONS[f](cnt), site_count_expectation(law, site, f)) for f in config.EXP7_CONVEX_FUNCTIONS)
            add_check(rows, EXP, f"site {list(site)} {name}: max z of E f(count) vs exact", zs, 0.0, config.EXP7_Z_MAX)
        for f in config.EXP7_CONVEX_FUNCTIONS:
            base = site_count_expectation(wrap, site, f)
            slack = min(site_count_expectation(laws[o], site, f) - base for o in ("independent", "co-monotone"))
            add_flag(rows, EXP, f"site {list(site)}: wrap-around E f(count) minimal, f={f}", slack >= -TOL, slack)
    return variances


def stop_loss_parts(x: np.ndarray, chi: dict[Pattern, float]) -> dict[Pattern, np.ndarray]:
    """Aggregates S_I = sum of X^{(I)} for every pattern I with nonzero chi (X^{(I)} = X switched off outside I)."""
    return {i: zero_outside(x, i).sum(axis=1) for i, c in chi.items() if c != 0 and i}


def stop_loss_identity(x: np.ndarray, chi: dict[Pattern, float], d_grid: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Max pathwise error and max mean error of Pi_S(d) = sum_I chi(I) Pi_{S_I}(d); also both curves."""
    parts = stop_loss_parts(x, chi)
    s = x.sum(axis=1)
    path_err, lhs, rhs = 0.0, [], []
    for d in d_grid:
        r = sum(chi[i] * np.maximum(v - d, 0.0) for i, v in parts.items())
        left = np.maximum(s - d, 0.0)
        path_err = max(path_err, float(np.max(np.abs(left - r))))
        lhs.append(float(left.mean()))
        rhs.append(float(np.mean(r)))
    lhs, rhs = np.array(lhs), np.array(rhs)
    return path_err, float(np.max(np.abs(lhs - rhs))), lhs, rhs


def chi_checks(rows: list[dict]) -> dict[Pattern, float]:
    """chi_K values of Proposition 3.26."""
    n = len(config.EXP7_Q)
    pats = laminar_patterns(n, config.EXP7_LAMINAR)
    chi = chi_coefficients(n, pats)
    ssite = sites()
    cross = [p for p in pats if len(p) == 2]
    add_check(rows, EXP, "|K| (admissible patterns)", len(pats), 1 + 6 + 12, 0)
    add_check(rows, EXP, "number of maximal cross-site pairs", len(cross), 12, 0)
    add_flag(rows, EXP, "chi = 1 on the 12 cross-site pairs", all(chi[p] == 1 for p in cross))
    add_flag(rows, EXP, "chi = -3 on the 6 singletons", all(chi[(i,)] == -3 for i in range(n)))
    add_check(rows, EXP, "chi(empty set)", chi[()], 7.0, 0.0)
    add_flag(rows, EXP, "same-site pairs are not in K (chi = 0)", all(tuple(p) not in chi for s in ssite for p in itertools.combinations(s, 2)))
    return chi


def identity_checks(rows: list[dict], chi: dict[Pattern, float], rng: np.random.Generator, n_paths: int) -> dict:
    """Pathwise-exact stop-loss inclusion-exclusion on wrap-around and random K-exclusive vectors."""
    q, n = config.EXP7_Q, len(config.EXP7_Q)
    d_grid = np.asarray(config.EXP7_D_GRID)
    mu, sg = config.EXP7_LOGNORMAL
    sev = {"Exp(1)": exp_severity(), f"lognormal({mu:g},{sg:g})": lognormal_severity(mu, sg),
           "Exp(mean i)": [exp_severity(i + 1.0) for i in range(n)]}
    curves = {}
    for name, s in sev.items():
        x = draw_wraparound(q, n_paths, rng, s)["X"]
        perr, merr, lhs, rhs = stop_loss_identity(x, chi, d_grid)
        add_check(rows, EXP, f"Pi_S(d) identity, wrap-around, {name}: max pathwise error", perr, 0.0, TOL * max(1.0, float(x.sum(axis=1).max())))
        add_check(rows, EXP, f"Pi_S(d) identity, wrap-around, {name}: max error of the means", merr, 0.0, TOL * max(1.0, float(lhs.max())))
        curves[name] = (lhs, rhs)
        if name == "Exp(1)":
            pairs = [p for p in chi if len(p) == 2]
            parts = {p: zero_outside(x, p).sum(axis=1) for p in pairs}
            single = [x[:, i] for i in range(n)]
            explicit = [np.mean(sum(np.maximum(v - d, 0.0) for v in parts.values()) - 3 * sum(np.maximum(v - d, 0.0) for v in single)) for d in d_grid]
            add_check(rows, EXP, "explicit form (12 pair stop-losses - 3 x singles) equals Pi_S(d)", float(np.max(np.abs(np.array(explicit) - lhs))), 0.0, TOL * max(1.0, float(lhs.max())))
    pats = laminar_patterns(n, config.EXP7_LAMINAR)
    for k in range(config.EXP7_N_RANDOM_LAWS):
        probs = random_pattern_law(q, pats, rng)
        x = draw_from_pattern_law(pats, probs, n_paths, rng, exp_severity())["X"]
        perr, merr, _, _ = stop_loss_identity(x, chi, d_grid)
        add_check(rows, EXP, f"Pi_S(d) identity, random law {k + 1} in P_K(q): max pathwise error", perr, 0.0, TOL * max(1.0, float(x.sum(axis=1).max())))
    return curves


def polytope_checks(rows: list[dict], rng: np.random.Generator) -> None:
    """q in Q(K), vertices charge at most n+1 patterns, no separating witness; violating contrast case."""
    q, n = config.EXP7_Q, len(config.EXP7_Q)
    pats = laminar_patterns(n, config.EXP7_LAMINAR)
    add_flag(rows, EXP, "LP: q in Q(K) feasible", polytope_lp(q, pats)["feasible"])
    sizes = []
    for _ in range(config.EXP7_N_VERTEX_TRIALS):
        sol = polytope_lp(q, pats, c=rng.normal(size=len(pats)))
        sizes.append(int(np.sum(sol["p"] > 1e-12)))
    add_check(rows, EXP, "max number of patterns charged by a vertex", max(sizes), passed=max(sizes) <= n + 1)
    add_flag(rows, EXP, "no separating witness for q", not separating_witness(q, pats)["separates"], separating_witness(q, pats)["gap"])
    bad = config.EXP7_Q_VIOLATING
    add_flag(rows, EXP, "contrast: q with site sum 1.1 infeasible by LP", not polytope_lp(bad, pats)["feasible"])
    add_flag(rows, EXP, "contrast: q with site sum 1.1 has a separating witness", separating_witness(bad, pats)["separates"], separating_witness(bad, pats)["gap"])


def make_figure(variances: dict, curves: dict) -> None:
    """Per-site variance bars and Pi_S(d) against the identity."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    names = ["wrap-around", "independent", "co-monotone"]
    for j, nm in enumerate(names):
        a1.bar(np.arange(3) + 0.27 * j, [variances[(s, nm)] for s in sites()], 0.27, label=nm)
    a1.set_xticks(np.arange(3) + 0.27, [str([i + 1 for i in s]) for s in sites()])
    a1.set_xlabel("site")
    a1.set_ylabel("Var |A intersect site|")
    a1.legend()
    d = config.EXP7_D_GRID
    for nm, (lhs, rhs) in curves.items():
        a2.plot(d, lhs, label=f"Pi_S(d), {nm}")
        a2.plot(d, rhs, "k:", lw=1)
    a2.set_xlabel("retention d")
    a2.set_ylabel("stop-loss premium (dotted: identity)")
    a2.legend(fontsize=7)
    save_figure(fig, "exp_7_laminar")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 7)
    rows: list[dict] = []
    admissibility_checks(rows)
    wrap = exact_arc_checks(rows)
    mc_pattern_checks(rows, wrap, rng, n_paths)
    label_arrangement_checks(rows, rng, n_paths)
    variances = site_variance_checks(rows, wrap, rng, n_paths)
    chi = chi_checks(rows)
    curves = identity_checks(rows, chi, rng, n_paths)
    polytope_checks(rows, rng)
    make_figure(variances, curves)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
