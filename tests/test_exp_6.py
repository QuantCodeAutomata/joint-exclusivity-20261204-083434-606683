"""Tests for exp_6 (m-exclusivity hierarchy)."""

import numpy as np
import pytest

from exp import exp_6
from src.exp6_tools import (circle_pattern_law, count_variance, ie_coefficient_sum, marginals, pareto_moments,
                            sharp_pattern_law, third_moment_exact, third_moment_pair_formula, triple_term)


@pytest.fixture(scope="module")
def table():
    return exp_6.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 100
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_exact_variances():
    q = [0.45] * 4
    assert count_variance(*circle_pattern_law(q, 1.0)) == pytest.approx(0.16)
    assert count_variance(*sharp_pattern_law(q, 3)) == pytest.approx(0.36)
    assert count_variance(*sharp_pattern_law(q, 4)) == pytest.approx(2.16)
    pats, probs = sharp_pattern_law(q, 4)
    assert marginals(4, pats, probs) == pytest.approx(q)


def test_third_moment_decomposition():
    q = [0.45] * 4
    mom = pareto_moments(6.0)
    pats, probs = sharp_pattern_law(q, 4)
    exact = third_moment_exact(pats, probs, mom)
    assert exact - third_moment_pair_formula(4, pats, probs, mom) == pytest.approx(triple_term(4, pats, probs, mom))
    pats3, probs3 = sharp_pattern_law(q, 3)
    assert third_moment_exact(pats3, probs3, mom) == pytest.approx(third_moment_pair_formula(4, pats3, probs3, mom))


def test_coefficient_sum():
    assert ie_coefficient_sum(5, 3) == pytest.approx(1.0)
    assert np.isclose(ie_coefficient_sum(4, 4), 1.0)
