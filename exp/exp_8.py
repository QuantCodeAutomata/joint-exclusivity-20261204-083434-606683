"""exp_8: exclusion graphs and the stable-set polytope (Theorem 3.22, Examples 3.24-3.25)."""

from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data.generate_synthetic import draw_from_pattern_law, draw_wraparound, exp_severity
from src import config
from src.exp6_tools import circle_pattern_law
from src.patterns import (Pattern, all_patterns, clique_conditions_hold, exclusion_graph_cliques, incidence_matrix,
                          laminar_admissible, laminar_patterns, polytope_lp, separating_witness, stable_sets,
                          support_function)
from src.reporting import add_check, add_flag, mixed_ks_pvalue, save_figure, save_rows, summarize
from src.wraparound import tau_of

EXP = "exp_8"
TOL = 1e-9


def z_prop(freq: float, p: float, n: int) -> float:
    """Standardised deviation of an empirical frequency from the probability p."""
    return abs(freq - p) / np.sqrt(max(p * (1 - p), 1e-12) / n)


def c5_stable_set_checks(rows: list[dict]) -> list[Pattern]:
    """Check (1): stable sets of C5 by enumeration of all 32 subsets."""
    edges = config.EXP8_C5_EDGES
    edge_set = {frozenset(e) for e in edges}
    stable = [s for s in all_patterns(5) if not any(frozenset(p) in edge_set for p in itertools.combinations(s, 2))]
    add_check(rows, EXP, "C5: number of subsets enumerated", len(all_patterns(5)), 32, 0)
    add_flag(rows, EXP, "C5: library stable_sets equals enumeration", stable_sets(5, edges) == stable)
    add_check(rows, EXP, "C5: number of stable sets", len(stable), 11, 0)
    add_check(rows, EXP, "C5: max stable-set size", max(len(s) for s in stable), 2, 0)
    add_flag(rows, EXP, "C5: no stable set with more than 2 elements", all(len(s) <= 2 for s in stable))
    sizes = [sum(len(s) == k for s in stable) for k in (0, 1, 2)]
    add_flag(rows, EXP, "C5: stable sets by size 1 + 5 + 5", sizes == [1, 5, 5], float(sum(sizes)))
    add_check(rows, EXP, "C5: h_K(1)", support_function([1.0] * 5, stable), 2.0, 0)
    return stable


def c5_infeasible_checks(rows: list[dict], stable: list[Pattern]) -> dict[str, float]:
    """Check (2): q_i = 1/2 satisfies all edge inequalities but lies outside the stable-set polytope."""
    q = config.EXP8_C5_Q_INFEASIBLE
    sums = [q[i] + q[j] for i, j in config.EXP8_C5_EDGES]
    add_flag(rows, EXP, "C5 q=1/2: every edge inequality q_i + q_j <= 1 holds (all equal 1)", max(sums) <= 1 + TOL and min(sums) >= 1 - TOL, max(sums))
    add_flag(rows, EXP, "C5 q=1/2: polytope LP infeasible", not polytope_lp(q, stable)["feasible"])
    gap_unit = float(np.dot(q, np.ones(5)) - support_function(np.ones(5), stable))
    add_check(rows, EXP, "C5 q=1/2: sum w_i q_i - h_K(w) for w = 1", gap_unit, 0.5, TOL)
    sw = separating_witness(q, stable)
    add_flag(rows, EXP, "C5 q=1/2: separating_witness finds a violation", sw["separates"], sw["gap"])
    tau = tau_of(q)
    add_check(rows, EXP, "C5 q=1/2: tau", tau, 2.5, TOL)
    add_flag(rows, EXP, "C5 q=1/2: tau > h_K(1) hence no admissible vector (|A| <= 2 forces E|A| <= 2)", tau > support_function([1.0] * 5, stable))
    return {"tau": tau}


def c5_feasible_checks(rows: list[dict], stable: list[Pattern], rng: np.random.Generator, n_paths: int) -> None:
    """Check (3): q_i = 2/5 admits the pattern law p_{i,i+2} = 1/5, sampled with Exp(1) severities."""
    q = config.EXP8_C5_Q_FEASIBLE
    pats = [tuple(sorted((i, (i + 2) % 5))) for i in range(5)]
    probs = np.full(5, 0.2)
    a = incidence_matrix(5, pats)
    add_check(rows, EXP, "C5 q=2/5: pattern law sums to 1", float(probs.sum()), 1.0, TOL)
    add_flag(rows, EXP, "C5 q=2/5: each line lies in exactly two patterns", bool(np.all(a[1:].sum(axis=1) == 2)))
    add_flag(rows, EXP, "C5 q=2/5: balance constraints p in P_K(q)", bool(np.allclose(a @ probs, np.concatenate([[1.0], q]), atol=TOL)))
    add_flag(rows, EXP, "C5 q=2/5: patterns are stable sets", all(p in stable for p in pats))
    add_flag(rows, EXP, "C5 q=2/5: polytope LP feasible", polytope_lp(q, stable)["feasible"])
    add_flag(rows, EXP, "C5 q=2/5: separating_witness finds no violation", not separating_witness(q, stable)["separates"])
    draw = draw_from_pattern_law(pats, probs, n_paths, rng, exp_severity())
    x, mask = draw["X"], draw["mask"]
    add_flag(rows, EXP, "C5 q=2/5: exactly two claims per period", bool(np.all(mask.sum(axis=1) == 2)))
    adjacent = sum(int(np.sum(mask[:, i] & mask[:, j])) for i, j in config.EXP8_C5_EDGES)
    add_check(rows, EXP, "C5 q=2/5: edge violation count", adjacent, 0.0, 0.0)
    zq = max(z_prop(float(mask[:, i].mean()), q[i], n_paths) for i in range(5))
    add_check(rows, EXP, "C5 q=2/5: max z of P(X_i>0) vs 2/5", zq, 0.0, config.EXP8_Z_MAX)
    ks = [mixed_ks_pvalue(x[:, i], lambda v: 1.0 - 0.4 * np.exp(-v), 0.6, rng) for i in range(5)]
    add_check(rows, EXP, "C5 q=2/5: min KS p-value (zero-inflated Exp(1) marginal; Bonferroni over the 10 KS tests)", min(ks), passed=min(ks) > config.KS_ALPHA / 10)
    ks_pos = [stats.kstest(x[mask[:, i], i], "expon").pvalue for i in range(5)]
    add_check(rows, EXP, "C5 q=2/5: min KS p-value (positive part Exp(1); Bonferroni over the 10 KS tests)", min(ks_pos), passed=min(ks_pos) > config.KS_ALPHA / 10)


def star_checks(rows: list[dict], rng: np.random.Generator, n_paths: int) -> None:
    """Check (4): the star example has a single admissible pattern law."""
    q, n = config.EXP8_STAR_Q, 4
    pats = stable_sets(n, config.EXP8_STAR_EDGES)
    expected = {p for p in all_patterns(n) if set(p) <= {0, 1, 2}} | {(3,)}
    add_flag(rows, EXP, "star: admissible patterns = subsets of {1,2,3} plus {4}", set(pats) == expected, float(len(pats)))
    target = np.array([0.5 if p in {(3,), (0, 1, 2)} else 0.0 for p in pats])
    lo, hi = [], []
    for k in range(len(pats)):
        c = np.zeros(len(pats))
        c[k] = 1.0
        lo.append(polytope_lp(q, pats, c)["p"][k])
        hi.append(polytope_lp(q, pats, -c)["p"][k])
    add_check(rows, EXP, "star: max over coordinates of min_p p_I - p_I*", float(np.max(np.abs(np.array(lo) - target))), 0.0, TOL)
    add_check(rows, EXP, "star: max over coordinates of max_p p_I - p_I*", float(np.max(np.abs(np.array(hi) - target))), 0.0, TOL)
    dev = max(float(np.max(np.abs(polytope_lp(q, pats, rng.normal(size=len(pats)))["p"] - target))) for _ in range(config.EXP8_N_STAR_LP))
    add_check(rows, EXP, "star: random-objective LPs all return p_{4} = p_{123} = 1/2", dev, 0.0, TOL)
    mask = draw_from_pattern_law(pats, target, n_paths, rng, exp_severity())["mask"]
    k = mask.sum(axis=1)
    add_flag(rows, EXP, "star: |A| in {1, 3}", bool(np.all((k == 1) | (k == 3))))
    add_check(rows, EXP, "star: tau = 2", tau_of(q), 2.0, TOL)
    for v in (1, 3):
        add_check(rows, EXP, f"star: z of P(|A|={v}) vs 1/2", z_prop(float(np.mean(k == v)), 0.5, n_paths), 0.0, config.EXP8_Z_MAX)
    add_check(rows, EXP, "star: z of E|A| vs tau = 2", abs(k.mean() - 2.0) / (k.std() / np.sqrt(n_paths)), 0.0, config.EXP8_Z_MAX)


def equivalence_trials(n: int, edges: list[tuple[int, int]], n_trials: int, rng: np.random.Generator) -> dict[str, int]:
    """Random q: LP feasibility vs separating witness, clique conditions and (for C5) the odd-cycle inequality."""
    pats = stable_sets(n, edges)
    cliques = exclusion_graph_cliques(n, edges)
    out = dict(trials=n_trials, feasible=0, dual_agree=0, clique_agree=0, clique_ok_infeasible=0, c5_facets_agree=0, necessity=0)
    for _ in range(n_trials):
        q = rng.uniform(*config.EXP8_Q_RANGE, size=n)
        feasible = polytope_lp(q, pats)["feasible"]
        cliques_ok = clique_conditions_hold(q, cliques)
        out["feasible"] += feasible
        out["dual_agree"] += feasible != separating_witness(q, pats)["separates"]
        out["clique_agree"] += feasible == cliques_ok
        out["clique_ok_infeasible"] += cliques_ok and not feasible
        out["necessity"] += (not feasible) or cliques_ok
        out["c5_facets_agree"] += feasible == (cliques_ok and q.sum() <= 2 + 1e-12)
    return out


def equivalence_checks(rows: list[dict], rng: np.random.Generator) -> dict[str, dict]:
    """Check (5): Theorem 3.22 on C5 and on the perfect bipartite graph."""
    res = {"C5": equivalence_trials(5, config.EXP8_C5_EDGES, config.EXP8_N_C5_TRIALS, rng),
           "bipartite": equivalence_trials(5, config.EXP8_PERFECT_EDGES, config.EXP8_N_PERFECT_TRIALS, rng)}
    for name, r in res.items():
        t = r["trials"]
        add_check(rows, EXP, f"{name}: LP feasible <=> no separating witness (agreements out of {t})", r["dual_agree"], t, 0)
        add_check(rows, EXP, f"{name}: both feasible and infeasible q occur (feasible count)", r["feasible"], passed=0 < r["feasible"] < t)
        add_check(rows, EXP, f"{name}: LP feasible => clique inequalities hold (necessity)", r["necessity"], t, 0)
    b, c = res["bipartite"], res["C5"]
    add_check(rows, EXP, "bipartite (perfect): clique inequalities <=> LP feasibility (agreements)", b["clique_agree"], b["trials"], 0)
    add_check(rows, EXP, "bipartite (perfect): edges hold but LP infeasible (count)", b["clique_ok_infeasible"], 0.0, 0)
    add_check(rows, EXP, "C5: edges hold but LP infeasible (count > 0)", c["clique_ok_infeasible"], passed=c["clique_ok_infeasible"] > 0)
    add_check(rows, EXP, "C5: LP feasible <=> edge inequalities and sum q <= 2 (agreements)", c["c5_facets_agree"], c["trials"], 0)
    return res


def laminar_contrast_checks(rows: list[dict], rng: np.random.Generator, n_paths: int) -> None:
    """Check (6): consecutive labelling makes the laminar wrap-around admissible on n = 5, unlike C5 with q = 1/2."""
    q, fam = config.EXP8_LAMINAR_Q, config.EXP8_LAMINAR
    res = laminar_admissible(q, fam)
    add_flag(rows, EXP, "laminar n=5: (3.23) holds (site sums 0.8, tau = 2 <= 2)", bool(res["admissible"]), tau_of(q))
    mask = draw_wraparound(q, n_paths, rng, exp_severity())["mask"]
    add_flag(rows, EXP, "laminar n=5: wrap-around has |A| = 2", bool(np.all(mask.sum(axis=1) == 2)))
    same_block = sum(int(np.sum(mask[:, a] & mask[:, b])) for blk, _ in fam[:-1] for a, b in itertools.combinations(blk, 2))
    add_check(rows, EXP, "laminar n=5: same-block pair frequency (count)", same_block, 0.0, 0.0)
    allowed = set(laminar_patterns(5, fam))
    pats, probs = circle_pattern_law(q, 1.0)
    add_flag(rows, EXP, "laminar n=5: exact pattern law supported on laminar patterns", all(p in allowed for p in pats))
    add_flag(rows, EXP, "contrast: C5 with q = 1/2 admits no vector (LP infeasible)",
             not polytope_lp(config.EXP8_C5_Q_INFEASIBLE, stable_sets(5, config.EXP8_C5_EDGES))["feasible"])


def make_figure() -> None:
    """tau versus h_K(1) for the two C5 cases."""
    h = support_function([1.0] * 5, stable_sets(5, config.EXP8_C5_EDGES))
    labels = ["q = 1/2", "q = 2/5"]
    taus = [tau_of(config.EXP8_C5_Q_INFEASIBLE), tau_of(config.EXP8_C5_Q_FEASIBLE)]
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.bar(np.arange(2) - 0.18, taus, 0.36, label="tau")
    ax.bar(np.arange(2) + 0.18, [h, h], 0.36, label="h_K(1)")
    ax.set_xticks(range(2), labels)
    ax.set_title("C5: admissible iff tau <= h_K(1)")
    ax.legend()
    save_figure(fig, "exp_8_c5_tau_vs_support")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 8)
    rows: list[dict] = []
    stable = c5_stable_set_checks(rows)
    c5_infeasible_checks(rows, stable)
    c5_feasible_checks(rows, stable, rng, n_paths)
    star_checks(rows, rng, n_paths)
    equivalence_checks(rows, rng)
    laminar_contrast_checks(rows, rng, n_paths)
    make_figure()
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
