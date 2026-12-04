"""Tests for exp_7 (laminar multi-peril programme)."""

import pytest

from exp import exp_7
from src import config
from src.patterns import chi_coefficients, laminar_patterns


@pytest.fixture(scope="module")
def table():
    return exp_7.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 60
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_chi_values():
    pats = laminar_patterns(6, config.EXP7_LAMINAR)
    chi = chi_coefficients(6, pats)
    assert len(pats) == 19
    assert chi[()] == 7 and all(chi[(i,)] == -3 for i in range(6))
    assert sum(1 for p in pats if len(p) == 2 and chi[p] == 1) == 12


def test_site_variances_exact():
    q = config.EXP7_Q
    wrap = exp_7.circle_pattern_law(q, 1.0)
    assert exp_7.site_variance(wrap, (0, 1)) == pytest.approx(0.21)
    assert exp_7.site_variance(exp_7.independent_law(q), (0, 1)) == pytest.approx(0.45)
    assert exp_7.site_variance(exp_7.comonotone_law(q), (0, 1)) == pytest.approx(0.81)
