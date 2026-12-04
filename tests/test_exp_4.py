"""Tests of exp_4 (canonical JE, Example 3.10)."""

import numpy as np

from exp import exp_4
from src.canonical import cdf, correlations, correlations_paper, pattern_weights


def test_run_all_checks_pass() -> None:
    df = exp_4.run(n_paths=50_000)
    checked = df["passed"].dropna()
    assert len(checked) > 100
    assert checked.astype(bool).all(), df[df["passed"] == False]["metric"].tolist()  # noqa: E712


def test_weights_and_endpoints() -> None:
    w = pattern_weights(1 / 3)
    assert abs(w["origin"]) < 1e-12 and np.isclose(w["axis"], 1 / 6) and np.isclose(w["face"], 1 / 6)
    assert abs(pattern_weights(0.5)["axis"]) < 1e-12
    for lam, target in ((1 / 3, (-1 / 5, -1 / 15, -1 / 3)), (0.5, (0.0, 1 / 5, -1 / 5))):
        assert np.allclose([correlations_paper(lam)[k] for k in exp_4.KEYS], target)


def test_moment_correlations_equal_paper_formulas() -> None:
    for lam in np.linspace(1 / 3, 1 / 2, 7):
        assert all(abs(correlations(lam)[k] - correlations_paper(lam)[k]) < 1e-12 for k in exp_4.KEYS)


def test_cdf_boundary_values() -> None:
    assert np.isclose(cdf(np.ones(3), 0.4)[0], 1.0)
    assert np.isclose(cdf(np.zeros(3), 0.4)[0], pattern_weights(0.4)["origin"])
