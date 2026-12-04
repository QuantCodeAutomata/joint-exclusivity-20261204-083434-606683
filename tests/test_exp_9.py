"""Tests for exp_9 (exclusivity above VaR thresholds)."""

import numpy as np
import pytest

from exp import exp_9
from src.exp9_tools import example45_moments, example45_tvar_exact, exclusive_above_admissible
from src.risk import compound_binomial_mixture, gamma_mixture_tvar


@pytest.fixture(scope="module")
def table():
    return exp_9.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 40
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_example44_exact_tvars():
    assert np.log(150.0) + 1.0 == pytest.approx(6.0106, abs=1e-4)
    w, k = compound_binomial_mixture(3, 0.5)
    assert gamma_mixture_tvar(w, k, 0.99) == pytest.approx(7.7331, abs=1e-4)
    assert 3 * (1 + np.log(50.0)) == pytest.approx(14.736, abs=1e-3)


def test_example45_exact_values():
    mom = example45_moments(np.log(10.0))
    assert mom["spearman"] == pytest.approx(0.618, abs=1e-12)
    assert mom["pearson"] == pytest.approx(0.2109, abs=1e-4)
    assert example45_tvar_exact(np.log(10.0), 0.99) == pytest.approx(9.0064, abs=1e-3)
    assert gamma_mixture_tvar([1.0], [3], 0.99) == pytest.approx(9.6386, abs=1e-3)


def test_proposition_41_criterion():
    assert exclusive_above_admissible([0.1] * 3, 2)
    assert exclusive_above_admissible([1 / 3] * 3, 2)
    assert not exclusive_above_admissible([0.5] * 3, 2)
