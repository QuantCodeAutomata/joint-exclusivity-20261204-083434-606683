"""Tests for exp_8 (exclusion graphs, stable-set polytope)."""

import numpy as np
import pytest

from exp import exp_8
from src import config
from src.patterns import polytope_lp, separating_witness, stable_sets, support_function


@pytest.fixture(scope="module")
def table():
    return exp_8.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 40
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_c5_support_and_witness():
    stable = stable_sets(5, config.EXP8_C5_EDGES)
    assert len(stable) == 11 and support_function([1.0] * 5, stable) == 2.0
    q = [0.5] * 5
    assert not polytope_lp(q, stable)["feasible"]
    assert np.dot(q, np.ones(5)) - support_function(np.ones(5), stable) == pytest.approx(0.5)
    assert separating_witness(q, stable)["separates"]


def test_star_polytope_is_a_point():
    pats = stable_sets(4, config.EXP8_STAR_EDGES)
    p = polytope_lp(config.EXP8_STAR_Q, pats)["p"]
    assert {pats[k] for k in np.flatnonzero(p > 1e-9)} == {(3,), (0, 1, 2)}
    assert p[p > 1e-9] == pytest.approx([0.5, 0.5])
