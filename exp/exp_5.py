"""exp_5: generalised JE vectors with distorted face severities (Definition 3.11, Theorem 3.12, Examples 3.14, B.2, Prop. 4.14)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data.generate_synthetic import draw_gje_linear
from src import config
from src.distortion import (admissibility_rhs, capacity_grid_scan, capacity_likelihood_ratio, distortion_risk_measure,
                            linear_truncation, linear_truncation_conditions, power_admissible_tau_bound,
                            power_capacity_prediction, power_distortion, range_value_at_risk)
from src.reporting import add_check, add_flag, mixed_ks_pvalue, save_figure, save_rows, summarize

EXP = "exp_5"
FBAR0 = config.EXP5_B  # Fbar_i(0) = 1/2: the marginals are zero w.p. 1/2 and U(0,1) otherwise
FACE_TOP = 1.0 - config.EXP5_A / FBAR0  # face losses live on [0, 3/4): G(Fbar(x)) vanishes at Fbar(x) = a


def fbar(x: np.ndarray) -> np.ndarray:
    """Survival function (1 - x)/2 of the marginal on [0, 1]."""
    return (1.0 - np.asarray(x, dtype=float)) / 2.0


def face_section(lam: float) -> dict[str, float]:
    """Symmetric pattern law of Example 3.14: faces lam/4 + 1/8, axes/origin absorb the rest so that P(X_i>0) = 1/2."""
    face = lam / 4 + 1 / 8
    line = 2 * face
    axis = FBAR0 - line
    return {"face": face, "line": line, "axis": axis, "origin": 1 - 3 * face - 3 * axis}


def capacity_checks(rows: list[dict]) -> None:
    """Checks (1)-(3): capacities by (3.14) and Prop. 4.14, distorted face survival, admissibility (3.18)."""
    x = np.linspace(0.0, 1.0, config.EXP5_SCAN_POINTS)
    cap = config.EXP5_B - config.EXP5_A
    g = linear_truncation(config.EXP5_A, config.EXP5_B)
    scan, lr = capacity_grid_scan(fbar, g, x), capacity_likelihood_ratio(fbar, g, x)
    add_check(rows, EXP, "linear truncation: capacity by grid scan (3.14) vs b-a", scan, cap, 1e-9)
    add_check(rows, EXP, "linear truncation: capacity by likelihood ratio (Prop. 4.14) vs b-a", lr, cap, 1e-9)
    add_check(rows, EXP, "linear truncation: scan vs likelihood-ratio cross-validation", abs(scan - lr), 0.0, 1e-9)
    gc = linear_truncation(0.0, FBAR0)
    add_check(rows, EXP, "canonical G(u) = u/Fbar(0): capacity by scan = Fbar(0)", capacity_grid_scan(fbar, gc, x), FBAR0, 1e-9)
    add_check(rows, EXP, "canonical G(u) = u/Fbar(0): capacity by likelihood ratio = Fbar(0)", capacity_likelihood_ratio(fbar, gc, x), FBAR0, 1e-9)
    add_check(rows, EXP, "distorted face survival max |G(Fbar(x)) - (1-4x/3)+|", float(np.max(np.abs(g(fbar(x)) - np.maximum(1 - 4 * x / 3, 0.0)))), 0.0, 1e-12)
    adm = admissibility_rhs([FBAR0] * 3, [cap] * 3)
    add_check(rows, EXP, "(3.18) lhs sum Fbar_i(0) - 1", adm["lhs"], 1 / 2, 1e-12)
    add_check(rows, EXP, "(3.18) rhs (n-2)/(n-1) sum G*", adm["rhs_1"], 9 / 16, 1e-12)
    add_check(rows, EXP, "(3.18) rhs sum G* - max G*", adm["rhs_2"], 3 / 4, 1e-12)
    add_flag(rows, EXP, "(3.18) admissible: 1/2 <= min{9/16, 3/4}", adm["admissible"] and adm["lhs"] <= 9 / 16)
    cond = linear_truncation_conditions([FBAR0] * 3, [config.EXP5_A] * 3)
    add_check(rows, EXP, "equivalent inequality 1: sum Fbar_i(0) + (n-2) sum a_i = 1.875 <= 2", cond["first"], 1.875, 1e-12)
    add_check(rows, EXP, "equivalent inequality 2: sum a_i + max(Fbar_i(0) - a_i) = 0.75 <= 1", cond["second"], 0.75, 1e-12)
    add_flag(rows, EXP, "both equivalent inequalities hold", cond["admissible"])


def section_checks(rows: list[dict]) -> None:
    """Check (4): face-weight section p_I(lam) = lam/4 + 1/8 and its feasible interval."""
    cap = config.EXP5_B - config.EXP5_A
    lams = np.linspace(0.0, 1.0, 100001)
    feas = np.array([(s["origin"] >= -1e-12) and (s["axis"] >= -1e-12) and (s["line"] <= cap + 1e-12) and (s["face"] <= cap + 1e-12)
                     for s in map(face_section, lams)])
    step = lams[1] - lams[0]
    add_check(rows, EXP, "feasible lambda interval, lower end (origin mass >= 0)", float(lams[feas].min()), 1 / 6, step)
    add_check(rows, EXP, "feasible lambda interval, upper end (line mass <= G*)", float(lams[feas].max()), 1 / 4, step)
    add_flag(rows, EXP, "feasible set is one interval", bool(np.all(feas[(lams >= lams[feas].min()) & (lams <= lams[feas].max())])))
    add_check(rows, EXP, "origin mass 3 lam/4 - 1/8 at lam = 1/6", face_section(1 / 6)["origin"], 0.0, 1e-12)
    add_check(rows, EXP, "line mass lam/2 + 1/4 at lam = 1/4 equals capacity 3/8", face_section(1 / 4)["line"], cap, 1e-12)
    add_check(rows, EXP, "axis mass 1/4 - lam/2 at lam = 1/4", face_section(1 / 4)["axis"], 1 / 8, 1e-12)
    add_check(rows, EXP, "upper bound pbar_I = min(c_i, c_j) (non-binding: p_I <= 3/16)", cap, 3 / 8, 1e-12)
    add_check(rows, EXP, "face weight at lam = 0 (section start 1/8, infeasible: origin mass -1/8)", face_section(0.0)["face"], 1 / 8, 1e-12)
    add_check(rows, EXP, "origin mass at lam = 0", face_section(0.0)["origin"], -1 / 8, 1e-12)
    for lam in config.EXP5_LAMBDA_GRID:
        s = face_section(lam)
        add_flag(rows, EXP, f"lam={lam:.3f}: weights non-negative, sum to one", min(s["origin"], s["axis"], s["face"]) >= -1e-12 and abs(s["origin"] + 3 * s["axis"] + 3 * s["face"] - 1) < 1e-12)
    for bad in (0.1, 0.3):
        try:
            draw_gje_linear(bad, 10, np.random.default_rng(0))
            raised = False
        except ValueError:
            raised = True
        add_flag(rows, EXP, f"sampler rejects lam={bad} outside [1/6, 1/4]", raised)


def power_checks(rows: list[dict]) -> dict[str, np.ndarray]:
    """Check (6): power distortions and the admissible tau bound."""
    n_pts = config.EXP5_SCAN_POINTS
    x = np.linspace(0.0, 1.0, n_pts)
    b = config.EXP5_POWER_FBAR0
    for gam in config.EXP5_GAMMAS:
        g = power_distortion(0.0, b, gam)
        scan, lr = capacity_grid_scan(lambda t: b * (1 - t), g, x), capacity_likelihood_ratio(lambda t: b * (1 - t), g, x)
        if gam > 1:
            pred = power_capacity_prediction(b, gam)
            tol = pred * gam / (n_pts - 1)
            add_check(rows, EXP, f"gamma={gam}: scan capacity vs Fbar(0)/gamma", scan, pred, tol)
            add_check(rows, EXP, f"gamma={gam}: likelihood-ratio capacity vs Fbar(0)/gamma", lr, pred, tol)
            add_flag(rows, EXP, f"gamma={gam}: grid capacities are upper bounds of the true capacity", scan >= pred - 1e-12 and lr >= pred - 1e-12)
        else:
            ns = [11, 101, 1001, 10_001, 100_001, 1_000_001]
            vals = [capacity_likelihood_ratio(lambda t: b * (1 - t), g, np.linspace(0, 1, m)) for m in ns]
            exact = [b * (m - 1) ** (gam - 1) for m in ns]
            add_check(rows, EXP, f"gamma={gam}: scan (n={n_pts}) vs closed form b (N-1)^(gamma-1)", scan, b * (n_pts - 1) ** (gam - 1), 1e-9)
            add_check(rows, EXP, f"gamma={gam}: max rel. gap, likelihood ratio vs b (N-1)^(gamma-1) on N up to 1e6", float(np.max(np.abs(np.array(vals) / np.array(exact) - 1))), 0.0, 1e-6)
            add_flag(rows, EXP, f"gamma={gam}: capacity decreases along grids N=11..1e6 (value at 1e6: {vals[-1]:.4f})", bool(np.all(np.diff(vals) < 0)), vals[-1])
    out: dict[str, np.ndarray] = {}
    gammas = np.geomspace(1.0 + 1e-6, 1e6, 400)
    for n in (3, 10):
        bound = np.array([power_admissible_tau_bound(n, gam) for gam in gammas])
        add_flag(rows, EXP, f"n={n}: tau bound non-increasing in gamma", bool(np.all(np.diff(bound) <= 1e-12)))
        add_check(rows, EXP, f"n={n}: tau bound at gamma -> 1+ equals n-1", float(bound[0]), n - 1, 1e-4)
        add_check(rows, EXP, f"n={n}: tau bound at gamma -> infinity equals 1", float(bound[-1]), 1.0, 1e-4)
        for gam in (1.5, 2.0, 5.0):
            t = power_admissible_tau_bound(n, gam)
            at = admissibility_rhs([t / n] * n, [t / n / gam] * n)
            above = admissibility_rhs([(t + 0.01) / n] * n, [(t + 0.01) / n / gam] * n)
            add_flag(rows, EXP, f"n={n}, gamma={gam}: bound {t:.4f} is admissible and tau+0.01 is not", at["admissible"] and (not above["admissible"] or t >= n - 1))
        out[f"bound{n}"] = bound
    out["gammas"] = gammas
    return out


def make_figure(res: dict[str, np.ndarray]) -> None:
    """Admissible region of (tau, gamma) from (3.18) with power distortions, for n = 3 and n = 10."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    gam = np.geomspace(1.001, 100, config.EXP5_TAU_GRID_POINTS)
    for ax, n in zip(axes, (3, 10)):
        tau = np.linspace(1.0, n - 1, config.EXP5_TAU_GRID_POINTS)
        ok = np.array([[admissibility_rhs([t / n] * n, [t / n / g] * n)["admissible"] for t in tau] for g in gam])
        ax.contourf(tau, gam, ok.astype(float), levels=[-0.5, 0.5, 1.5], colors=["#f4cccc", "#d9ead3"])
        ax.plot(res[f"bound{n}"], res["gammas"], "k", label="power_admissible_tau_bound")
        ax.set(yscale="log", ylim=(1.001, 100), xlim=(1, n - 1), xlabel="tau = sum Fbar_i(0)", ylabel="gamma", title=f"n={n}: admissible (green) region")
        ax.legend(loc="upper right")
    save_figure(fig, "exp_5_admissible_region")


def simulation_checks(lam: float, n: int, rng: np.random.Generator, rows: list[dict]) -> None:
    """Check (5) and the face-loss identity of (7) on the simulated G-JE vector at one lambda."""
    tag = f"lam={lam:.3f}"
    draw = draw_gje_linear(lam, n, rng)
    x, idx = draw["X"], draw["pattern_index"]
    sec = face_section(lam)
    add_check(rows, EXP, f"{tag}: sampler pattern law vs face_section", float(np.max(np.abs(draw["probs"] - [sec["origin"], *(3 * [sec["axis"]]), *(3 * [sec["face"]])]))), 0.0, 1e-12)
    for k, t in enumerate(draw["probs"]):
        add_check(rows, EXP, f"{tag}: frequency of pattern index {k}", float(np.mean(idx == k)), float(t), 4 * np.sqrt(t * (1 - t) / n) + 1e-12)
    top = FACE_TOP
    pvals = [mixed_ks_pvalue(x[:, i], lambda v: 0.5 + v / 2, 0.5, rng) for i in range(3)]
    for col, face_idx in ((0, 4), (1, 4), (0, 5), (1, 6)):
        pvals.append(stats.kstest(x[idx == face_idx, col] / top, "uniform").pvalue)
    g_ax = lambda v: 1 - (fbar(v) - sec["line"] * np.maximum(1 - 4 * v / 3, 0.0)) / (FBAR0 - sec["line"])
    for axis in range(3):
        pvals.append(stats.kstest(x[idx == 1 + axis, axis], g_ax).pvalue)
    thr = config.KS_ALPHA / len(pvals)
    add_check(rows, EXP, f"{tag}: min KS p-value (marginals, face severities U(0,3/4), axis severities; Bonferroni level {thr:.2e})", min(pvals), passed=min(pvals) > thr)
    faces = x[idx >= 4]
    add_check(rows, EXP, f"{tag}: max coordinate on faces (confined to [0, 3/4))", float(faces.max()), top, 1e-12, passed=bool(faces.max() <= top))
    big = np.any(x >= top, axis=1)
    add_flag(rows, EXP, f"{tag}: losses >= 3/4 occur only on semi-axes", bool(np.all(((x[big] > 0).sum(axis=1) == 1) & (idx[big] >= 1) & (idx[big] <= 3))), float(big.mean()))
    add_check(rows, EXP, f"{tag}: P(X_i > 3/4) = Fbar(3/4) = 1/8", float(np.mean(x[:, 0] > top)), 1 / 8, 4 * np.sqrt(7 / 64 / n))
    tail = [int(np.sum((x[:, i] > top) & (x[:, j] > 0))) for i in range(3) for j in range(3) if i != j]
    add_check(rows, EXP, f"{tag}: tail exclusivity count #{{X_i > 3/4, X_j > 0}} at alpha=7/8", sum(tail), 0, 0)
    add_flag(rows, EXP, f"{tag}: JE property P(min X > 0) = 0", not np.any(np.all(x > 0, axis=1)))
    add_check(rows, EXP, f"{tag}: max |X1 - X3| on face {{1,3}}", float(np.max(np.abs(x[idx == 5, 0] - x[idx == 5, 2]))), 0.0, 0.0)
    add_check(rows, EXP, f"{tag}: max |X2 + X3 - 3/4| on face {{2,3}}", float(np.max(np.abs(x[idx == 6, 1] + x[idx == 6, 2] - top))), 0.0, 1e-12)
    f12 = x[idx == 4]
    add_check(rows, EXP, f"{tag}: corr(X1,X2) on face {{1,2}} (independence)", float(np.corrcoef(f12[:, 0], f12[:, 1])[0, 1]), 0.0, 4 / np.sqrt(len(f12)))
    rho = 3 / 8
    for i in range(3):
        v = x[:, i] * (idx >= 4)
        add_check(rows, EXP, f"{tag}: E[X_{i + 1} 1{{faces}}] vs pi_i rho_G, pi_i = 2 p_face", float(v.mean()), sec["line"] * rho, 4 * v.std() / np.sqrt(n))
        w = x[:, i] * (idx == 1 + i)
        add_check(rows, EXP, f"{tag}: E[X_{i + 1} 1{{axis {i + 1}}}] vs 1/4 - pi_i rho_G", float(w.mean()), 1 / 4 - sec["line"] * rho, 4 * w.std() / np.sqrt(n))


def risk_checks(rows: list[dict]) -> None:
    """Check (7): distortion risk measures of Proposition 4.14."""
    g = linear_truncation(config.EXP5_A, config.EXP5_B)
    rho = distortion_risk_measure(fbar, g, 1.0)
    add_check(rows, EXP, "rho_G(X) linear truncation = int (1-4x/3)+ dx", rho, 3 / 8, 1e-8)
    rvar = range_value_at_risk(lambda u: 2 * u - 1, 0.5, 7 / 8)
    add_check(rows, EXP, "RVaR_{F(0), 7/8}(X) = (3/8)^-1 int_{1/2}^{7/8} (2u-1) du", rvar, 3 / 8, 1e-10)
    add_check(rows, EXP, "rho_G (distortion integral) vs RVaR", rho, rvar, 1e-8)
    gc = linear_truncation(0.0, FBAR0)
    add_check(rows, EXP, "canonical rho_G(X) = E[X | X > 0] = 1/2", distortion_risk_measure(fbar, gc, 1.0), 1 / 2, 1e-8)
    add_check(rows, EXP, "canonical RVaR_{1/2, 1}(X) = 1/2", range_value_at_risk(lambda u: 2 * u - 1, 0.5, 1.0), 1 / 2, 1e-10)


def run(n_paths: int | None = None) -> pd.DataFrame:
    """Run all checks of experiment 5."""
    n = config.N_PATHS if n_paths is None else n_paths
    rng = np.random.default_rng(config.SEED + 5)
    rows: list[dict] = []
    capacity_checks(rows)
    section_checks(rows)
    res = power_checks(rows)
    risk_checks(rows)
    for lam in config.EXP5_LAMBDA_GRID:
        simulation_checks(lam, n, rng, rows)
    make_figure(res)
    df = save_rows(EXP, rows)
    print(EXP, summarize(df))
    return df


if __name__ == "__main__":
    run()
