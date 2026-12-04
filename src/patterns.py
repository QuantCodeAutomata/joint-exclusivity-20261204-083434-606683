"""Claim patterns, the pattern polytope and admissibility criteria (Section 3.5, Theorem 3.22).

A pattern is a subset I of N = {0, ..., n-1} (the set of lines with a positive claim).
"""

from __future__ import annotations

import itertools
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
from scipy.optimize import linprog

Pattern = tuple[int, ...]


def all_patterns(n: int) -> list[Pattern]:
    """All 2^n subsets of N, ordered by size then lexicographically."""
    return [c for k in range(n + 1) for c in itertools.combinations(range(n), k)]


def m_exclusive_patterns(n: int, m: int) -> list[Pattern]:
    """Patterns allowed under m-exclusivity: |I| <= m - 1 (Definition 3.15)."""
    return [c for c in all_patterns(n) if len(c) <= m - 1]


def stable_sets(n: int, edges: Iterable[tuple[int, int]]) -> list[Pattern]:
    """Admissible patterns of an exclusion graph H: its stable sets (Example 3.25)."""
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return [c for c in all_patterns(n) if not any(graph.has_edge(a, b) for a, b in itertools.combinations(c, 2))]


def laminar_patterns(n: int, family: Sequence[tuple[Sequence[int], int]]) -> list[Pattern]:
    """Patterns I with |I intersect L| <= c_L for every (L, c_L) of a laminar family (Corollary 3.23)."""
    return [c for c in all_patterns(n) if all(len(set(c) & set(L)) <= cap for L, cap in family)]


def laminar_admissible(q: Sequence[float], family: Sequence[tuple[Sequence[int], int]]) -> dict[str, float | bool]:
    """Condition (3.23) for a laminar family: sum_{i in L} q_i <= c_L for every member L."""
    sums = {tuple(L): float(sum(q[i] for i in L)) for L, _ in family}
    ok = all(sums[tuple(L)] <= cap + 1e-12 for L, cap in family)
    return {"admissible": ok, **{f"sum_{list(k)}": v for k, v in sums.items()}}


def incidence_matrix(n: int, patterns: Sequence[Pattern]) -> np.ndarray:
    """(n+1) x |K| matrix: first row of ones (total mass), then rows 1{i in I}."""
    a = np.zeros((n + 1, len(patterns)))
    a[0, :] = 1.0
    for j, pat in enumerate(patterns):
        for i in pat:
            a[i + 1, j] = 1.0
    return a


def polytope_lp(q: Sequence[float], patterns: Sequence[Pattern], c: np.ndarray | None = None) -> dict:
    """LP over the pattern polytope P_K(q): p_I >= 0, sum p = 1, sum_{I contains i} p_I = q_i (Theorem 3.22).

    Returns ``feasible`` and, if feasible, a basic solution ``p`` minimising ``c`` (zeros by default).
    """
    n = len(q)
    a = incidence_matrix(n, patterns)
    b = np.concatenate([[1.0], np.asarray(q, dtype=float)])
    cost = np.zeros(len(patterns)) if c is None else c
    res = linprog(cost, A_eq=a, b_eq=b, bounds=(0, None), method="highs-ds")
    if res.status != 0:
        return {"feasible": False, "p": None, "status": res.message}
    p = np.where(res.x < 1e-12, 0.0, res.x)
    return {"feasible": True, "p": p, "status": res.message}


def support_function(w: Sequence[float], patterns: Sequence[Pattern]) -> float:
    """h_K(w) = max_{I in K} sum_{i in I} w_i (Theorem 3.22(c))."""
    return float(max(sum(w[i] for i in pat) for pat in patterns))


def separating_witness(q: Sequence[float], patterns: Sequence[Pattern]) -> dict:
    """Search w in [-1, 1]^n with sum_i w_i q_i > h_K(w), the dual certificate of infeasibility (Theorem 3.22(c)).

    Solves max_w,z  q.w - z  s.t.  z >= w(I) for all I in K.  A positive optimum certifies q not in Q(K).
    """
    n = len(q)
    cost = np.concatenate([-np.asarray(q, dtype=float), [1.0]])
    a_ub = np.array([[1.0 if i in pat else 0.0 for i in range(n)] + [-1.0] for pat in patterns])
    res = linprog(cost, A_ub=a_ub, b_ub=np.zeros(len(patterns)), bounds=[(-1, 1)] * n + [(None, None)], method="highs")
    w = res.x[:n]
    gap = float(np.dot(q, w) - support_function(w, patterns))
    return {"w": w, "gap": gap, "separates": gap > 1e-9}


def random_pattern_law(q: Sequence[float], patterns: Sequence[Pattern], rng: np.random.Generator, n_vertices: int = 6) -> np.ndarray:
    """Random point of P_K(q): Dirichlet combination of vertices found with random linear objectives."""
    verts = []
    for _ in range(n_vertices):
        res = polytope_lp(q, patterns, c=rng.normal(size=len(patterns)))
        if not res["feasible"]:
            raise ValueError("q is not in the pattern polytope")
        verts.append(res["p"])
    weights = rng.dirichlet(np.ones(n_vertices))
    return weights @ np.array(verts)


def chi_coefficients(n: int, patterns: Sequence[Pattern]) -> dict[Pattern, float]:
    """chi_K(I) = sum_{J in K, J superset of I} (-1)^{|J|-|I|} (Proposition 3.26), for every I in K."""
    sets = [frozenset(p) for p in patterns]
    return {tuple(sorted(i)): float(sum((-1) ** (len(j) - len(i)) for j in sets if j >= i)) for i in sets}


def pair_weight_pattern_law(q: Sequence[float], pairs: dict[tuple[int, int], float]) -> tuple[list[Pattern], np.ndarray]:
    """Pattern law for n = 3 with face weights p_ij, axes q_i - sum_j p_ij and the remaining mass at the origin."""
    n = len(q)
    pats: list[Pattern] = [(), *[(i,) for i in range(n)], *pairs.keys()]
    probs = [0.0] * len(pats)
    for k, ij in enumerate(pairs, start=n + 1):
        probs[k] = pairs[ij]
    for i in range(n):
        probs[1 + i] = q[i] - sum(v for ij, v in pairs.items() if i in ij)
    probs[0] = 1.0 - sum(probs[1:])
    return pats, np.array(probs)


def exclusion_graph_cliques(n: int, edges: Iterable[tuple[int, int]]) -> list[Pattern]:
    """Maximal cliques of the exclusion graph (clique inequalities of the stable-set polytope)."""
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return [tuple(sorted(c)) for c in nx.find_cliques(graph)]


def clique_conditions_hold(q: Sequence[float], cliques: Sequence[Pattern]) -> bool:
    """Clique inequalities sum_{i in C} q_i <= 1 for every clique C (sufficient for perfect graphs)."""
    return all(sum(q[i] for i in c) <= 1 + 1e-12 for c in cliques)
