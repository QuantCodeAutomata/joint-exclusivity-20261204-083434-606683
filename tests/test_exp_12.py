"""Tests for exp_12 (worst-case TVaR under a cap on simultaneous exceedances)."""

import numpy as np
import pytest

from exp import exp_12
from src.worst_case import ZeroInflatedExp, comonotone_tvar, excess_worst_case, g_derivative, water_filling


@pytest.fixture(scope="module")
def table():
    return exp_12.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 100
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_homogeneous_closed_form():
    margs = [ZeroInflatedExp(1.0)] * 5
    for c in range(1, 6):
        wf = water_filling(margs, [0.1] * 5, 0.99, c)
        assert wf["lambda"] == pytest.approx([0.002 * c] * 5)
        lam = 0.002 * c
        h = lambda t: t * (1 + np.log(1 / t))  # noqa: E731  int_{1-t}^1 log(1/(1-u)) du
        assert wf["W"] == pytest.approx(5 * (h(lam) + h(0.11 - lam) - h(0.1)) / 0.01, rel=1e-12)
    assert water_filling(margs, [0.1] * 5, 0.99, 5)["W"] == pytest.approx(5 * (1 + np.log(100.0)))
    assert comonotone_tvar(margs, 0.99) == pytest.approx(5 * (1 + np.log(100.0)))


def test_excess_closed_form_matches_programme():
    margs = [ZeroInflatedExp(0.1)] * 5
    for c in range(1, 6):
        assert water_filling(margs, [0.1] * 5, 0.99, c)["W"] == pytest.approx(excess_worst_case(0.5, c, 0.99), abs=1e-9)


def test_hetero_equal_marginal_gains():
    margs = [ZeroInflatedExp(q) for q in (1.0, 0.5, 0.3)]
    p = [0.1, 0.08, 0.05]
    wf = water_filling(margs, p, 0.99, 1.0)
    gains = [g_derivative(m, pi, 0.99, x) for m, pi, x in zip(margs, p, wf["lambda"])]
    assert np.ptp(gains) < 1e-9
    assert np.ptp(wf["lambda"]) > 1e-4
    assert wf["lambda"].sum() == pytest.approx(0.01)
