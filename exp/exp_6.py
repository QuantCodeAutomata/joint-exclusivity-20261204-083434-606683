"""exp_6: m-exclusivity hierarchy (Definition 3.15, Theorem 3.16, Proposition 3.17, eq. (4.3))."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data.generate_synthetic import (draw_from_pattern_law, draw_independent_indicators, draw_sharp_two_point,
                                     draw_wraparound, exp_severity)
from src import config
from src.exp6_tools import (COUNT_FUNCTIONS, circle_pattern_law, count_expectation, count_variance, ie_coefficient_sum,
                            ie_pathwise_error, joint_probability, marginals, pareto_moments, sharp_pattern_law,
                            third_moment_exact, third_moment_pair_formula, triple_term)
from src.inclusion_exclusion import cdf_function, ie_coefficients, aggregate_stop_loss_function
from src.patterns import m_exclusive_patterns, polytope_lp, random_pattern_law
from src.reporting import add_check, add_flag, save_figure, save_rows, summarize
from src.wraparound import (ceil_tau, exact_coverage_measure, floor_tau, m_exclusive_admissible, maximal_claim_count_variance,
                            minimal_claim_count_variance, pair_count_bounds, sharp_admissible, tau_of)

EXP = "exp_6"
TOL = 1e-9


def z_mean(values: np.ndarray, target: float) -> float:
    """Standardised deviation of the sample mean from ``target`` (0 for a constant sample at the target)."""
    se = float(np.std(values)) / np.sqrt(len(values))
    dev = abs(float(np.mean(values)) - target)
    return dev / se if se > 1e-12 else (0.0 if dev < 1e-9 else np.inf)


def count_function_values(kappa: np.ndarray) -> dict[str, np.ndarray]:
    """f(kappa) for every configured convex function."""
    return {f: COUNT_FUNCTIONS[f](kappa.astype(float)) for f in config.EXP6_CONVEX_FUNCTIONS}


def check_sample(rows: list[dict], tag: str, mask: np.ndarray, law: tuple, q: list[float], m: int) -> None:
    """Empirical |A| law, marginals and variance of one construction against its exact pattern law."""
    pats, probs = law
    kappa = mask.sum(axis=1)
    add_flag(rows, EXP, f"{tag}: empirical |A| <= m-1", bool(kappa.max() <= m - 1), float(kappa.max()))
    zs = [z_mean(v, count_expectation(pats, probs, COUNT_FUNCTIONS[f])) for f, v in count_function_values(kappa).items()]
    add_check(rows, EXP, f"{tag}: max z of E f(|A|) vs exact", max(zs), 0.0, config.EXP6_Z_MAX)
    zq = max(z_mean(mask[:, i].astype(float), q[i]) for i in range(len(q)))
    add_check(rows, EXP, f"{tag}: max z of P(X_i>0) vs q_i", zq, 0.0, config.EXP6_Z_MAX)


def competitors_block(rows: list[dict], name: str, q: list[float], m: int, rng: np.random.Generator, n_paths: int,
                      star: tuple, sharp: tuple) -> dict[str, list[float]]:
    """Random m-exclusive laws: exact and Monte Carlo convex-order ordering, variance and pair bounds."""
    n, tau = len(q), tau_of(q)
    pats = m_exclusive_patterns(n, m)
    npath = min(config.EXP6_N_PATHS_COMPETITOR, n_paths)
    laws, zs, zq = [], {f: 0.0 for f in config.EXP6_CONVEX_FUNCTIONS}, 0.0
    for _ in range(config.EXP6_N_COMPETITORS):
        probs = random_pattern_law(q, pats, rng)
        laws.append(probs)
        mask = draw_from_pattern_law(pats, probs, npath, rng, exp_severity())["mask"]
        for f, v in count_function_values(mask.sum(axis=1)).items():
            zs[f] = max(zs[f], z_mean(v, count_expectation(pats, probs, COUNT_FUNCTIONS[f])))
        zq = max(zq, max(z_mean(mask[:, i].astype(float), marginals(n, pats, probs)[i]) for i in range(n)))
    add_flag(rows, EXP, f"{name} m={m}: competitor laws in P_K(q) (marginals exact)",
             all(np.allclose(marginals(n, pats, p), q, atol=TOL) and abs(p.sum() - 1) < TOL and p.min() > -TOL for p in laws))
    add_check(rows, EXP, f"{name} m={m}: max z of competitor P(X_i>0) vs exact", zq, 0.0, config.EXP6_Z_MAX)
    exact: dict[str, list[float]] = {}
    for f in config.EXP6_CONVEX_FUNCTIONS:
        fn = COUNT_FUNCTIONS[f]
        vals = [count_expectation(pats, p, fn) for p in laws]
        exact[f] = vals
        lo, hi = count_expectation(*star, fn), count_expectation(*sharp, fn)
        add_flag(rows, EXP, f"{name} m={m}: exact E f(kappa*) <= E f(|A|) <= E f(kappa#), f={f}",
                 lo <= min(vals) + TOL and max(vals) <= hi + TOL, min(min(vals) - lo, hi - max(vals)))
        add_check(rows, EXP, f"{name} m={m}: max z of competitor E f(|A|), f={f}", zs[f], 0.0, config.EXP6_Z_MAX)
    var = [count_variance(pats, p) for p in laws]
    vlo, vhi = minimal_claim_count_variance(tau), maximal_claim_count_variance(tau, m)
    add_flag(rows, EXP, f"{name} m={m}: Var(|A|) in [{vlo:.4f}, {vhi:.4f}] for all competitors",
             min(var) >= vlo - TOL and max(var) <= vhi + TOL, min(min(var) - vlo, vhi - max(var)))
    plo, phi = pair_count_bounds(tau, m)
    pairs = [count_expectation(pats, p, lambda k: k * (k - 1) / 2) for p in laws]
    add_flag(rows, EXP, f"{name} m={m}: E C(|A|,2) in [{plo:.4f}, {phi:.4f}] for all competitors",
             min(pairs) >= plo - TOL and max(pairs) <= phi + TOL, min(min(pairs) - plo, phi - max(pairs)))
    exact["var"] = var
    return exact


def level_checks(rows: list[dict], name: str, q: list[float], m: int, rng: np.random.Generator, n_paths: int) -> dict | None:
    """Checks (1)-(4) for one (setting, level)."""
    n, tau = len(q), tau_of(q)
    tag = f"{name} m={m}"
    adm = m_exclusive_admissible(q, m)
    add_flag(rows, EXP, f"{tag}: admissible iff tau <= m-1", adm == (tau <= m - 1 + 1e-12), tau - (m - 1))
    lp = polytope_lp(q, m_exclusive_patterns(n, m))["feasible"]
    add_flag(rows, EXP, f"{tag}: LP over P_K feasible iff tau <= m-1", lp == adm, float(lp))
    if not adm:
        return None
    star = circle_pattern_law(q, 1.0)
    add_check(rows, EXP, f"{tag}: Var(kappa*) exact", count_variance(*star), minimal_claim_count_variance(tau), TOL)
    support = set(exact_coverage_measure(q))
    add_flag(rows, EXP, f"{tag}: coverage count in {{floor, ceil}} exactly", support <= {floor_tau(tau), ceil_tau(tau)})
    add_flag(rows, EXP, f"{tag}: ceil(tau) <= m-1 so X* is m-exclusive", ceil_tau(tau) <= m - 1)
    star_mask = draw_wraparound(q, n_paths, rng, exp_severity())["mask"]
    check_sample(rows, f"{tag} X*", star_mask, star, q, m)
    add_flag(rows, EXP, f"{tag}: X# arcs fit (max q <= tau/(m-1))", sharp_admissible(q, m))
    sharp = sharp_pattern_law(q, m)
    add_check(rows, EXP, f"{tag}: Var(kappa#) exact", count_variance(*sharp), maximal_claim_count_variance(tau, m), TOL)
    add_check(rows, EXP, f"{tag}: P(kappa#=m-1) exact", sum(p for pat, p in zip(*sharp) if len(pat) == m - 1), tau / (m - 1), TOL)
    sharp_mask = draw_sharp_two_point(q, m, n_paths, rng, exp_severity())["mask"]
    check_sample(rows, f"{tag} X#", sharp_mask, sharp, q, m)
    add_check(rows, EXP, f"{tag}: Var(kappa#) empirical", float(sharp_mask.sum(axis=1).var()),
              maximal_claim_count_variance(tau, m), 5 * (m - 1) ** 2 / np.sqrt(n_paths) + 1e-12)
    exact = competitors_block(rows, name, q, m, rng, n_paths, star, sharp)
    exact["star"] = {f: count_expectation(*star, COUNT_FUNCTIONS[f]) for f in config.EXP6_CONVEX_FUNCTIONS}
    exact["sharp"] = {f: count_expectation(*sharp, COUNT_FUNCTIONS[f]) for f in config.EXP6_CONVEX_FUNCTIONS}
    return exact


def moment_checks(rows: list[dict], rng: np.random.Generator, n_paths: int) -> None:
    """E[S^3] decomposition: no triple term under 3-exclusivity, strictly positive triple term under 4-exclusivity."""
    q = config.EXP6_SETTINGS["n4_q0.45"]
    n = len(q)
    moments = {"Exp(1)": (1.0, 2.0, 6.0), f"Pareto({config.EXP6_PARETO_ALPHA:g})": pareto_moments(config.EXP6_PARETO_ALPHA)}
    laws = {}
    for m in (3, 4):
        pats = m_exclusive_patterns(n, m)
        laws[f"m={m} random"] = (m, pats, random_pattern_law(q, pats, rng))
        laws[f"m={m} X*"] = (m, *circle_pattern_law(q, 1.0))
        laws[f"m={m} X#"] = (m, *sharp_pattern_law(q, m))
    for lname, (m, pats, probs) in laws.items():
        p3 = sum(joint_probability(pats, probs, c) for c in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
        for mname, mom in moments.items():
            tag = f"third moment {lname} {mname}"
            exact, pair, triple = third_moment_exact(pats, probs, mom), third_moment_pair_formula(n, pats, probs, mom), triple_term(n, pats, probs, mom)
            add_check(rows, EXP, f"{tag}: E S^3 - (pair formula + triple term)", exact - pair - triple, 0.0, 1e-9 * max(1.0, exact))
            if m == 3:
                add_check(rows, EXP, f"{tag}: triple term = 0 and E S^3 = pair formula", exact - pair, 0.0, 1e-9 * max(1.0, exact))
            elif "X*" not in lname and p3 > 0:
                add_flag(rows, EXP, f"{tag}: E S^3 strictly exceeds pair formula by triple term", exact - pair > 1e-6 and abs(exact - pair - triple) < 1e-9 * exact, exact - pair)
    for lname, sampler in {"m=3 X*": lambda: draw_wraparound(q, n_paths, rng, exp_severity())["X"],
                           "m=4 X#": lambda: draw_sharp_two_point(q, 4, n_paths, rng, exp_severity())["X"]}.items():
        x = sampler()
        m, pats, probs = laws[lname]
        s3 = x.sum(axis=1) ** 3
        add_check(rows, EXP, f"third moment {lname} Exp(1): z of empirical E S^3 vs exact", z_mean(s3, third_moment_exact(pats, probs, moments["Exp(1)"])), 0.0, config.EXP6_Z_MAX)
        add_check(rows, EXP, f"third moment {lname} Exp(1): triple-position count max", float((x > 0).sum(axis=1).max()))
    x4 = draw_sharp_two_point(q, 4, n_paths, rng, exp_severity())["X"]
    pair4 = third_moment_pair_formula(n, *laws["m=4 X#"][1:], moments["Exp(1)"])
    s3 = x4.sum(axis=1) ** 3
    add_flag(rows, EXP, "third moment m=4 X# Exp(1): empirical E S^3 exceeds pair formula", float(s3.mean() - pair4) > 4 * float(s3.std()) / np.sqrt(n_paths), float(s3.mean() - pair4))


def ie_checks(rows: list[dict], rng: np.random.Generator) -> None:
    """Eq. (4.3) pathwise on m-exclusive samples, and its failure outside m-exclusivity."""
    npath = config.EXP6_IE_PATHS
    for name, q in config.EXP6_SETTINGS.items():
        n = len(q)
        box = cdf_function([config.EXP6_BOX_POINT] * n)
        loss = aggregate_stop_loss_function(config.EXP6_STOP_LOSS_D)
        for m in (3, 4):
            add_check(rows, EXP, f"(4.3) {name} m={m}: sum of coefficients", ie_coefficient_sum(n, m), 1.0, 1e-12)
            xs = {"X*": draw_wraparound(q, npath, rng, exp_severity())["X"], "X#": draw_sharp_two_point(q, m, npath, rng, exp_severity())["X"]}
            for cname, x in xs.items():
                for gname, g in {"box": box, "stop-loss": loss}.items():
                    err = ie_pathwise_error(x, g, ie_coefficients(n, m))
                    add_check(rows, EXP, f"(4.3) {name} m={m} {cname} {gname}: max pathwise error", err, 0.0, 1e-9)
    q = config.EXP6_SETTINGS["n4_q0.45"]
    n = len(q)
    contrast = {"independent indicators": draw_independent_indicators(q, npath, rng, exp_severity())["X"],
                "X* (not 2-exclusive, tau=1.8)": draw_wraparound(q, npath, rng, exp_severity())["X"]}
    for cname, x in contrast.items():
        for gname, g in {"box": cdf_function([config.EXP6_BOX_POINT] * n), "stop-loss": aggregate_stop_loss_function(config.EXP6_STOP_LOSS_D)}.items():
            err = ie_pathwise_error(x, g, ie_coefficients(n, 2))
            add_flag(rows, EXP, f"(4.3) m=2 contrast {cname} {gname}: identity fails", err > 1e-3, err)


def make_figure(results: dict[str, dict]) -> None:
    """E k^2 of wrap-around, random competitors and X# per (setting, m)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for pos, (label, res) in enumerate(results.items()):
        ax.scatter([pos] * len(res["k^2"]), res["k^2"], c="grey", s=14, label="competitors" if pos == 0 else None)
        ax.scatter(pos, res["star"]["k^2"], marker="v", c="tab:blue", s=60, label="wrap-around X*" if pos == 0 else None)
        ax.scatter(pos, res["sharp"]["k^2"], marker="^", c="tab:red", s=60, label="X# (most concentrated)" if pos == 0 else None)
    ax.set_xticks(range(len(results)), list(results), rotation=20)
    ax.set_ylabel("E |A|^2")
    ax.legend()
    save_figure(fig, "exp_6_convex_order")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 6)
    rows: list[dict] = []
    results: dict[str, dict] = {}
    for name, q in config.EXP6_SETTINGS.items():
        for m in config.EXP6_LEVELS:
            res = level_checks(rows, name, q, m, rng, n_paths)
            if res is not None:
                results[f"{name} m={m}"] = res
    moment_checks(rows, rng, n_paths)
    ie_checks(rows, rng)
    make_figure(results)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
