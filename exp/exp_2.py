"""exp_2: inclusion-exclusion identities for jointly exclusive portfolios (Theorem 2.3, Proposition 2.4, Corollary 2.5)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from data.generate_synthetic import draw_independent_indicators, draw_wraparound, exp_severity
from src import config
from src.inclusion_exclusion import (aggregate_lst_function, aggregate_stop_loss_function, aggregate_tail_function,
                                     binned_pair_pmfs, cdf_function, char_function, ie_coefficients, ie_identity_gap,
                                     lst_departure_from_je, lst_function, signed_measure_from_pair_margins,
                                     zero_outside)
from src.reporting import add_check, add_flag, save_rows, summarize

EXP = "exp_2"
GAP_TOL_JE = 1e-9  # the identity holds pathwise on a JE sample, so only rounding error remains
REL_TOL = 1e-2  # relative tolerance stated for the Monte Carlo estimates


def interior_gap(x: np.ndarray, g) -> float:
    """E[Delta_{X_N} g 1{min_i X_i > 0}] with Delta g = sum_{J subset N} (-1)^{n-|J|} g(x^{(J)}) (remark after Theorem 2.3)."""
    n = x.shape[1]
    inside = x[np.all(x > 0, axis=1)]
    if len(inside) == 0:
        return 0.0
    total = sum((-1) ** (n - len(j)) * np.sum(g(zero_outside(inside, j))) for k in range(n + 1)
                for j in itertools.combinations(range(n), k))
    return complex(total / len(x)).real if np.isrealobj(total) else complex(total / len(x))


def check_vector(label: str, x: np.ndarray, is_je: bool, rows: list[dict]) -> None:
    """Identities (2.4)-(2.8) and Corollary 2.5(c) on one sample; ``is_je`` selects the expected outcome."""
    def record(name: str, g, scale: float = 1.0) -> None:
        res = ie_identity_gap(x, g)
        gap = abs(res["gap"])
        rel = gap / max(abs(res["lhs"]), 1e-12)
        if is_je:
            add_check(rows, EXP, f"{label}: {name} |lhs - rhs|", gap, 0.0, GAP_TOL_JE)
            add_check(rows, EXP, f"{label}: {name} relative error", rel, 0.0, REL_TOL)
        else:
            theory = interior_gap(x, g)
            add_check(rows, EXP, f"{label}: {name} |lhs - rhs|", gap)
            add_check(rows, EXP, f"{label}: {name} |gap - E[Delta g 1{{min>0}}]|", abs(res["gap"] - theory), 0.0, 1e-9)

    for pt in config.EXP2_X_POINTS:
        record(f"CDF at x={pt}", cdf_function(pt))
    for t in config.EXP2_T_POINTS:
        record(f"CF at t={t}", char_function(t))
    for s in config.EXP2_S_POINTS:
        record(f"LST at s={s}", lst_function(s))
    for z in config.EXP2_D_GRID:
        record(f"aggregate tail P(S>z) z={z}", aggregate_tail_function(z))
        record(f"aggregate stop-loss Pi_S(d) d={z}", aggregate_stop_loss_function(z))
    for s in config.EXP2_S_AGG:
        record(f"aggregate LST s={s}", aggregate_lst_function(s))
    gaps = [abs(ie_identity_gap(x, lst_function(s))["gap"]) for s in config.EXP2_S_POINTS]
    add_flag(rows, EXP, f"{label}: LST single-point test is {'zero' if is_je else 'non-zero'} at every s",
             (max(gaps) < GAP_TOL_JE) if is_je else (min(gaps) > 1e-4), max(gaps) if is_je else min(gaps))
    p_all = float(np.mean(np.all(x > 0, axis=1)))
    add_check(rows, EXP, f"{label}: P(min X > 0)", p_all)
    errors = []
    for smin in config.EXP2_S_LIMIT:
        dep = lst_departure_from_je(x, (smin,) * 3)
        add_check(rows, EXP, f"{label}: (2.7) lhs at min s={smin}", dep["lhs"], dep["rhs"], 1e-9)
        errors.append(abs(dep["lhs"] + p_all))
    add_flag(rows, EXP, f"{label}: (2.7) approaches (-1)^n P(min X>0) monotonically as min s grows",
             bool(np.all(np.diff(errors) <= 1e-12)), errors[-1])
    add_flag(rows, EXP, f"{label}: (2.7) within 5% of (-1)^n P(min X>0) at min s={config.EXP2_S_LIMIT[-1]}",
             errors[-1] <= 0.05 * p_all + 1e-12, errors[-1])


def aggregate_pair_identity(x: np.ndarray, rows: list[dict]) -> None:
    """Corollary 2.5(c) for n = 3 written with pairs and singletons only."""
    for d in config.EXP2_D_GRID:
        pi = lambda v: float(np.mean(np.maximum(v - d, 0.0)))
        lhs = pi(x.sum(axis=1))
        pairs = sum(pi(x[:, i] + x[:, j]) for i, j in itertools.combinations(range(3), 2))
        singles = sum(pi(x[:, i]) for i in range(3))
        add_check(rows, EXP, f"JE: Pi_S(d={d}) vs pairs - singles", lhs, pairs - singles, 1e-9)
    for z in config.EXP2_D_GRID:
        tail = lambda v: float(np.mean(v > z))
        lhs = tail(x.sum(axis=1))
        rhs = sum(tail(x[:, i] + x[:, j]) for i, j in itertools.combinations(range(3), 2)) - sum(tail(x[:, i]) for i in range(3))
        add_check(rows, EXP, f"JE: P(S>{z}) vs pairs - singles", lhs, rhs, 1e-9)


def extension_criterion(x_je: np.ndarray, rng: np.random.Generator, rows: list[dict]) -> None:
    """Corollary 2.5(b): nu = sum_J (-1)^{n-1-|J|} mu^{(J)} from the pair margins on a coarse grid."""
    edges = np.linspace(0.0, config.EXP2_NU_MAX, config.EXP2_NU_GRID_POINTS)
    pmfs = binned_pair_pmfs(x_je, edges)
    nu = signed_measure_from_pair_margins(pmfs)
    add_check(rows, EXP, "extension: total mass of nu", float(nu.sum()), 1.0, 1e-9)
    add_check(rows, EXP, "extension: min cell of nu (consistent margins)", float(nu.min()), 0.0, 1e-12, passed=bool(nu.min() >= -1e-12))
    add_check(rows, EXP, "extension: mass of nu on cells with all coordinates positive", float(nu[1:, 1:, 1:].sum()), 0.0, 1e-12)
    ind = binned_pair_pmfs(draw_independent_indicators(config.EXP2_Q, len(x_je), rng, exp_severity())["X"], edges)
    for eps in config.EXP2_PERTURB_GRID:
        mixed = dict(pmfs)
        a = pmfs[(0, 1)]
        product = np.outer(a.sum(axis=1), a.sum(axis=0))
        mixed[(0, 1)] = (1 - eps) * a + eps * product
        nu_p = signed_measure_from_pair_margins(mixed)
        add_check(rows, EXP, f"extension: min cell of nu, margin (1,2) mixed with independence weight {eps}", float(nu_p.min()))
        add_check(rows, EXP, f"extension: total mass of nu, mixing weight {eps}", float(nu_p.sum()), 1.0, 1e-9)
        if eps == 1.0:
            add_flag(rows, EXP, "extension: inconsistent margins give negative nu", nu_p.min() < -1e-3, float(nu_p.min()))
    nu_c = signed_measure_from_pair_margins(ind)
    add_check(rows, EXP, "extension: min cell of nu for the independent control's own pair margins", float(nu_c.min()))
    add_flag(rows, EXP, "extension: independent control's margins are not JE-compatible", nu_c.min() < -1e-3, float(nu_c.min()))


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 2)
    rows: list[dict] = []
    q = config.EXP2_Q
    x_je = draw_wraparound(q, n_paths, rng, exp_severity())["X"]
    x_ctl = draw_independent_indicators(q, n_paths, rng, exp_severity())["X"]
    add_check(rows, EXP, "tau", sum(q), 1.5, 1e-12)
    add_flag(rows, EXP, "JE vector: P(min X > 0) = 0", not np.any(np.all(x_je > 0, axis=1)))
    add_check(rows, EXP, "coefficients: number of proper subsets J", len(ie_coefficients(3)), 7, 0)
    check_vector("JE", x_je, True, rows)
    aggregate_pair_identity(x_je, rows)
    check_vector("control", x_ctl, False, rows)
    extension_criterion(x_je, rng, rows)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
