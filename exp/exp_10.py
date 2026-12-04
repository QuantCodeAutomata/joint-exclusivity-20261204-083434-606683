"""exp_10: safest / most dangerous dependence with exchangeable severities (Theorem 4.7, Example 4.11, Table 2 first block)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import draw_from_pattern_law, draw_sharp_two_point, draw_wraparound, exp_severity
from src import config
from src.exp6_tools import circle_pattern_law, sharp_pattern_law
from src.exp9_tools import stop_loss_mc_se, tvar_mc_se
from src.exp10_tools import mixture_curve, size_mixture, table2_structures
from src.patterns import m_exclusive_patterns, random_pattern_law
from src.reporting import add_check, add_flag, save_figure, save_rows, summarize
from src.risk import (gamma_mixture_moments, gamma_mixture_tvar, stop_loss_curve, tvar_sample)

EXP = "exp_10"
ALPHA = config.TVAR_LEVEL
RND = 0.006  # rounding tolerance of two-decimal values quoted in the paper
TOL = 1e-9
MC_IDX = np.where(config.EXP10_D_GRID <= config.EXP10_D_MC_MAX)[0][:: config.EXP10_D_MC_STEP]  # grid points used in MC checks


def pi_wraparound(d: np.ndarray) -> np.ndarray:
    """Eq. (4.4): Pi_{S*}(d) = 0.5 e^{-d} + 0.5 (d + 2) e^{-d} for tau = 1.5."""
    return 0.5 * np.exp(-d) + 0.5 * (d + 2.0) * np.exp(-d)


def max_z_stop_loss(sample: np.ndarray, exact: np.ndarray, d: np.ndarray) -> float:
    """Largest standardised deviation of the empirical stop-loss premium from ``exact`` over the grid ``d``."""
    emp = stop_loss_curve(sample, d)
    se = np.array([stop_loss_mc_se(sample, x) for x in d])
    return float(np.max(np.abs(emp - exact) / np.maximum(se, 1e-300)))


def table2_block(rows: list[dict], structs: dict) -> None:
    """Exact Var and TVaR_0.99 of the five structures against Table 2."""
    for name, (var_t, tvar_t) in config.EXP10_TABLE2.items():
        w, k = structs[name]
        var = gamma_mixture_moments(w, k)[1]
        add_check(rows, EXP, f"Table 2 {name}: Var", var, var_t, RND)
        add_check(rows, EXP, f"Table 2 {name}: TVaR_0.99", gamma_mixture_tvar(w, k, ALPHA), tvar_t, RND)
        add_check(rows, EXP, f"{name}: mean = tau", gamma_mixture_moments(w, k)[0], config.EXP10_N * config.EXP10_Q, 1e-12)
    ind, wr = (gamma_mixture_tvar(*structs[k], ALPHA) for k in ("independent", "wrap_around"))
    add_check(rows, EXP, "Example 4.11: wrap-around TVaR improvement over independence", (ind - wr) / ind, config.EXP10_IMPROVEMENT, 0.005)
    add_check(rows, EXP, "Independent Var exact 10 q (2 - q) = 2.775 (Table 2 quotes 2.78)", gamma_mixture_moments(*structs["independent"])[1], 2.775, 1e-12)


def wraparound_mc(rows: list[dict], structs: dict, rng: np.random.Generator, n_paths: int) -> np.ndarray:
    """Eq. (4.4) against the simulated wrap-around vector; MC Var and TVaR of S*."""
    q = [config.EXP10_Q] * config.EXP10_N
    parts = [draw_wraparound(q, n_paths // config.EXP10_CHUNKS, rng, exp_severity())["X"].sum(axis=1) for _ in range(config.EXP10_CHUNKS)]
    s = np.concatenate(parts)
    d = config.EXP10_D_GRID
    exact = pi_wraparound(d)
    add_check(rows, EXP, "Eq (4.4): Pi_{S*}(d) closed form vs Gamma-mixture formula, max abs error", float(np.max(np.abs(exact - mixture_curve(structs["wrap_around"], d)))), 0.0, 1e-12)
    add_check(rows, EXP, "Pi_{S*}(0) = tau = 1.5", float(pi_wraparound(np.array([0.0]))[0]), 1.5, 1e-12)
    add_check(rows, EXP, "Wrap-around MC: max z of Pi_{S*}(d) on the d grid", max_z_stop_loss(s, exact[MC_IDX], d[MC_IDX]), 0.0, config.EXP10_Z_MAX)
    var_exact = gamma_mixture_moments(*structs["wrap_around"])[1]
    se_var = float(np.std((s - s.mean()) ** 2) / np.sqrt(len(s)))
    add_check(rows, EXP, "Wrap-around MC: Var(S*)", float(s.var()), var_exact, config.EXP10_Z_MAX * se_var)
    tvar_exact = gamma_mixture_tvar(*structs["wrap_around"], ALPHA)
    add_check(rows, EXP, "Wrap-around MC: TVaR_0.99(S*)", tvar_sample(s, ALPHA), tvar_exact, config.EXP10_Z_MAX * tvar_mc_se(s, ALPHA))
    return s


def exact_laws(rows: list[dict], q: list[float]) -> None:
    """Exact pattern laws of X* and X# reproduce the Gamma mixtures of S* and of the most dangerous 3-exclusive S."""
    n, d = len(q), config.EXP10_D_GRID
    structs = table2_structures(n, q[0])
    for name, law, key in (("X*", circle_pattern_law(q, 1.0), "wrap_around"), ("X#", sharp_pattern_law(q, 3), "most_dangerous_3_exclusive")):
        pi = mixture_curve(size_mixture(*law, n), d)
        add_check(rows, EXP, f"Exact pattern law of {name}: Pi_S(d) equals the {key} mixture, max abs error", float(np.max(np.abs(pi - mixture_curve(structs[key], d)))), 0.0, 1e-12)


def bounds_block(rows: list[dict], structs: dict, rng: np.random.Generator, n_paths: int) -> list[np.ndarray]:
    """Eq. (4.5): Pi_{S*} <= Pi_S <= 0.75 Pi_{Gamma(2)} for random 3-exclusive laws, MC-checked, and the sharp X#."""
    n, q, d = config.EXP10_N, config.EXP10_Q, config.EXP10_D_GRID
    pats = m_exclusive_patterns(n, 3)
    lower, upper = pi_wraparound(d), mixture_curve(structs["most_dangerous_3_exclusive"], d)
    curves, gap_lo, gap_hi, z_max, mean_dev = [], np.inf, np.inf, 0.0, 0.0
    npath = min(config.EXP10_N_PATHS_RANDOM, n_paths)
    for _ in range(config.EXP10_N_RANDOM_LAWS):
        probs = random_pattern_law([q] * n, pats, rng)
        curve = mixture_curve(size_mixture(pats, probs, n), d)
        curves.append(curve)
        gap_lo, gap_hi = min(gap_lo, float(np.min(curve - lower))), min(gap_hi, float(np.min(upper - curve)))
        mean_dev = max(mean_dev, abs(curve[0] - 1.5))
        s = draw_from_pattern_law(pats, probs, npath, rng, exp_severity())["X"].sum(axis=1)
        z_max = max(z_max, max_z_stop_loss(s, curve[MC_IDX], d[MC_IDX]))
    add_flag(rows, EXP, f"Eq (4.5): Pi_S* <= Pi_S <= 0.75 Pi_Gamma(2) on the grid for {config.EXP10_N_RANDOM_LAWS} random 3-exclusive laws", gap_lo >= -TOL and gap_hi >= -TOL, min(gap_lo, gap_hi))
    add_check(rows, EXP, "Eq (4.5): min over laws and d of Pi_S - Pi_S*", gap_lo, passed=gap_lo >= -TOL)
    add_check(rows, EXP, "Eq (4.5): min over laws and d of 0.75 Pi_Gamma(2) - Pi_S", gap_hi, passed=gap_hi >= -TOL)
    add_check(rows, EXP, "Equality at d = 0: max |Pi_S(0) - 1.5| over random laws", mean_dev, 0.0, 1e-12)
    add_check(rows, EXP, "Random laws MC: max z of Pi_S(d) vs exact size-mixture", z_max, 0.0, config.EXP10_Z_MAX)
    add_check(rows, EXP, "Upper bound at d = 0: 0.75 Pi_Gamma(2)(0)", float(upper[0]), 1.5, 1e-12)
    sharp = draw_sharp_two_point([q] * n, 3, n_paths, rng, exp_severity())["X"].sum(axis=1)
    add_check(rows, EXP, "Sharp X# (MC): max z of Pi_S(d) vs 0.75 Pi_Gamma(2)", max_z_stop_loss(sharp, upper[MC_IDX], d[MC_IDX]), 0.0, config.EXP10_Z_MAX)
    var_exact = gamma_mixture_moments(*structs["most_dangerous_3_exclusive"])[1]
    add_check(rows, EXP, "Sharp X# (MC): Var(S)", float(sharp.var()), var_exact, config.EXP10_Z_MAX * float(np.std((sharp - sharp.mean()) ** 2) / np.sqrt(len(sharp))))
    tvar_exact = gamma_mixture_tvar(*structs["most_dangerous_3_exclusive"], ALPHA)
    add_check(rows, EXP, "Sharp X# (MC): TVaR_0.99(S)", tvar_sample(sharp, ALPHA), tvar_exact, config.EXP10_Z_MAX * tvar_mc_se(sharp, ALPHA))
    return curves


def make_figure(structs: dict, curves: list[np.ndarray]) -> None:
    """Stop-loss curves of the five structures; grey: random 3-exclusive laws between the bounds."""
    d = config.EXP10_D_GRID
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, c in enumerate(curves):
        ax.plot(d, c, color="lightgrey", lw=0.8, label="random 3-exclusive laws" if i == 0 else None)
    for name, struct in structs.items():
        ax.plot(d, mixture_curve(struct, d), label=name.replace("_", " "), lw=1.6, ls="--" if name in ("wrap_around", "most_dangerous_3_exclusive") else "-")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 3)
    ax.set_xlabel("retention d")
    ax.set_ylabel("$\\Pi_S(d)$")
    ax.legend(fontsize=8)
    save_figure(fig, "exp_10_stop_loss_curves")


def run(n_paths: int | None = None) -> pd.DataFrame:
    n_paths = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 10)
    rows: list[dict] = []
    structs = table2_structures(config.EXP10_N, config.EXP10_Q)
    table2_block(rows, structs)
    exact_laws(rows, [config.EXP10_Q] * config.EXP10_N)
    wraparound_mc(rows, structs, rng, n_paths)
    curves = bounds_block(rows, structs, rng, n_paths)
    make_figure(structs, curves)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
