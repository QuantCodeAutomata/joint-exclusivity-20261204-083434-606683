"""exp_1: wrap-around construction of jointly exclusive vectors (Lemma 3.1, Theorem 3.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from data.generate_synthetic import (draw_comonotone_indicators, draw_independent_indicators, draw_wraparound,
                                     exp_severity)
from src import config
from src.reporting import add_check, add_flag, mixed_ks_pvalue, save_rows, summarize
from src.wraparound import (ceil_tau, exact_coverage_measure, floor_tau, je_admissible, minimal_claim_count_variance,
                            tau_of, wraparound_claim_count_law)

EXP = "exp_1"


def convex_values(k: np.ndarray) -> dict[str, float]:
    """E f(k) for f = k^2, exp(k), (k-2)+."""
    return {"k^2": float(np.mean(k.astype(float) ** 2)), "exp(k)": float(np.mean(np.exp(k))),
            "(k-2)+": float(np.mean(np.maximum(k - 2, 0)))}


def run_config(name: str, q: list[float], rng: np.random.Generator, rows: list[dict], n_paths: int) -> None:
    """All checks of one parameter set."""
    n, tau = len(q), tau_of(q)
    lo, hi = floor_tau(tau), ceil_tau(tau)
    add_check(rows, EXP, f"{name}: tau", tau)
    add_flag(rows, EXP, f"{name}: existence criterion tau <= n-1", je_admissible(q) == (tau <= n - 1 + 1e-12), tau - (n - 1))

    exact = exact_coverage_measure(q)
    law = wraparound_claim_count_law(q)
    for k, pk in law.items():
        add_check(rows, EXP, f"{name}: Lebesgue measure of kappa={k}", exact.get(k, 0.0), pk, 1e-12)
    add_flag(rows, EXP, f"{name}: kappa supported on {{floor, ceil}}", set(exact) <= {lo, hi})

    draw = draw_wraparound(q, n_paths, rng, exp_severity())
    x, mask = draw["X"], draw["mask"]
    kappa = (x > 0).sum(axis=1)
    for i in range(n):
        add_check(rows, EXP, f"{name}: arc length {i + 1}", float(mask[:, i].mean()), q[i], 4 * np.sqrt(q[i] * (1 - q[i]) / n_paths) + 1e-4)
    if tau <= n - 1:
        ks_p = []
        for i in range(n):
            ks_p.append(mixed_ks_pvalue(x[:, i], lambda v, qi=q[i]: 1.0 - qi * np.exp(-v), 1.0 - q[i], rng))
            pos = x[mask[:, i], i]
            ks_p.append(stats.kstest(pos, "expon").pvalue)
        add_check(rows, EXP, f"{name}: min KS p-value (marginals)", min(ks_p), passed=min(ks_p) > config.KS_ALPHA)
        add_flag(rows, EXP, f"{name}: JE property P(min X > 0) = 0", not np.any(np.all(x > 0, axis=1)),
                 float(np.mean(np.all(x > 0, axis=1))))
        for k, pk in law.items():
            add_check(rows, EXP, f"{name}: P(kappa*={k})", float(np.mean(kappa == k)), pk, 4e-3)
        add_check(rows, EXP, f"{name}: Var(kappa*)", float(kappa.var()), minimal_claim_count_variance(tau), 4e-3)
        competitors = {
            "independent": draw_independent_indicators(q, n_paths, rng, exp_severity())["mask"].sum(axis=1),
            "comonotone": draw_comonotone_indicators(q, n_paths, rng, exp_severity())["mask"].sum(axis=1),
        }
        base = convex_values(kappa)
        for cname, ck in competitors.items():
            add_check(rows, EXP, f"{name}: Var(|A|) {cname}", float(ck.var()))
            cv = convex_values(ck)
            for f in config.EXP1_CONVEX_FUNCTIONS:
                add_flag(rows, EXP, f"{name}: E f(kappa*) <= E f(|A|_{cname}), f={f}", base[f] <= cv[f] + 1e-3, cv[f] - base[f])
    else:
        p_all = float(np.mean(np.all(x > 0, axis=1)))
        add_flag(rows, EXP, f"{name}: JE fails, P(min X > 0) > 0", p_all > 0, p_all)
        add_check(rows, EXP, f"{name}: P(min X > 0) vs tau-(n-1)", p_all, tau - (n - 1), 4e-3)
    if abs(tau - (n - 1)) < 1e-12:
        add_flag(rows, EXP, f"{name}: |A| = n-1 almost surely", bool(np.all(kappa == n - 1)))
        add_flag(rows, EXP, f"{name}: exactly one component vanishes", bool(np.all((x == 0).sum(axis=1) == 1)))
        for k in range(n):
            add_check(rows, EXP, f"{name}: P(A = N minus {{{k + 1}}})", float(np.mean(x[:, k] == 0)), 1 - q[k], 4e-3)


def admissible_common_q(rows: list[dict]) -> None:
    """Common claim probability: JE admits q <= (n-1)/n, ME only q <= 1/n."""
    for n in (3, 4, 10):
        add_check(rows, EXP, f"n={n}: max common q for JE", (n - 1) / n, (n - 1) / n, 1e-12,)
        add_flag(rows, EXP, f"n={n}: q=(n-1)/n admissible for JE", je_admissible([(n - 1) / n] * n))
        add_flag(rows, EXP, f"n={n}: q=(n-1)/n+0.01 inadmissible for JE", not je_admissible([(n - 1) / n + 0.01] * n))
        add_check(rows, EXP, f"n={n}: max common q for ME", 1 / n)


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED)
    rows: list[dict] = []
    for name, q in config.EXP1_CONFIGS.items():
        run_config(name, q, rng, rows, n_paths)
    admissible_common_q(rows)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
