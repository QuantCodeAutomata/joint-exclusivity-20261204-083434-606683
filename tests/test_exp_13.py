"""Tests for exp_13 (joint mixability at the JE boundary)."""

import numpy as np
import pytest

from data.generate_synthetic import draw_joint_mix
from exp import exp_13
from src.patterns import m_exclusive_patterns, polytope_lp


@pytest.fixture(scope="module")
def table():
    return exp_13.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 35
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_boundary_polytope_is_a_point():
    pats = m_exclusive_patterns(3, 3)
    for j, pat in enumerate(pats):
        c = np.zeros(len(pats))
        c[j] = 1.0
        lo, hi = polytope_lp([2 / 3] * 3, pats, c)["p"][j], polytope_lp([2 / 3] * 3, pats, -c)["p"][j]
        assert lo == pytest.approx(hi, abs=1e-9)
        assert lo == pytest.approx(1 / 3 if len(pat) == 2 else 0.0, abs=1e-9)


def test_aggregate_is_constant():
    x = draw_joint_mix(10_000, np.random.default_rng(1))["X"]
    assert np.abs(x.sum(axis=1) - 1.0).max() < 1e-12
    assert np.all((x > 0).sum(axis=1) == 2)


def test_centring_maps_are_inverse():
    rng = np.random.default_rng(2)
    x = draw_joint_mix(1000, rng)["X"]
    assert np.abs(exp_13.centre_inverse(exp_13.centre(x)) - x).max() < 1e-12
    y = rng.normal(size=(1000, 3))
    y -= y.mean(axis=1, keepdims=True)
    assert np.abs(exp_13.centre(exp_13.centre_inverse(y)) - y).max() < 1e-12
