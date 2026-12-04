"""Aggregate result tables and static figures (rows indexed by metric, never by date)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

COLUMNS = ["experiment", "metric", "value", "target", "tolerance", "passed"]


def add_check(rows: list[dict], experiment: str, metric: str, value: float, target: float | None = None,
              tol: float | None = None, passed: bool | None = None) -> bool | None:
    """Append a metric row; ``passed`` is |value - target| <= tol unless given explicitly."""
    value = float(value)
    if passed is None and target is not None and tol is not None:
        passed = bool(abs(value - target) <= tol)
    rows.append({"experiment": experiment, "metric": metric, "value": value,
                 "target": target, "tolerance": tol, "passed": passed})
    return passed


def add_flag(rows: list[dict], experiment: str, metric: str, passed: bool, value: float = float("nan")) -> bool:
    """Append a boolean property check (value optional)."""
    rows.append({"experiment": experiment, "metric": metric, "value": float(value), "target": None,
                 "tolerance": None, "passed": bool(passed)})
    return bool(passed)


def save_rows(name: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Write ``results/<name>_metrics.csv`` and return the table."""
    out = Path(config.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(out / f"{name}_metrics.csv", index=False)
    return df


def save_table(name: str, df: pd.DataFrame) -> None:
    """Write an aggregate table (rows indexed by parameter setting) to ``results/<name>.csv``."""
    out = Path(config.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)


def save_figure(fig: plt.Figure, name: str) -> None:
    """Write a static PNG to ``results/<name>.png``."""
    out = Path(config.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def summarize(df: pd.DataFrame) -> str:
    """One-line pass count."""
    checked = df["passed"].dropna()
    return f"{int(checked.sum())}/{len(checked)} checks passed"


def mixed_ks_pvalue(x, cdf_pos, atom: float, rng) -> float:
    """KS p-value of a law with an atom of mass ``atom`` at zero and continuous CDF ``cdf_pos`` on (0, inf).

    The atom is handled by the randomised probability integral transform: U = F(x) for x > 0 and
    U ~ Uniform(0, atom) for x = 0, which is Uniform(0, 1) under the hypothesis.
    """
    x = np.asarray(x, dtype=float)
    u = np.where(x > 0, cdf_pos(np.maximum(x, 0.0)), rng.random(x.shape) * atom)
    return float(stats.kstest(u, "uniform").pvalue)
