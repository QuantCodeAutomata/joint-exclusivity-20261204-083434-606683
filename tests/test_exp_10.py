"""Tests for exp_10 (Table 2 first block, stop-loss bounds)."""

import numpy as np
import pytest

from exp import exp_10
from src.exp10_tools import comonotone_severity_stop_loss, table2_structures
from src.risk import gamma_mixture_moments, gamma_mixture_tvar


@pytest.fixture(scope="module")
def table():
    return exp_10.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 30
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_table2_exact_variances():
    s = table2_structures(10, 0.15)
    assert gamma_mixture_moments(*s["wrap_around"])[1] == pytest.approx(1.75)
    assert gamma_mixture_moments(*s["independent"])[1] == pytest.approx(2.775)
    assert gamma_mixture_moments(*s["most_dangerous_JE"])[1] == pytest.approx(12.75)
    assert gamma_mixture_moments(*s["comonotone"])[1] == pytest.approx(14.25)


def test_table2_tvars():
    s = table2_structures(10, 0.15)
    expected = {"wrap_around": 7.115, "independent": 8.554, "most_dangerous_3_exclusive": 7.443,
                "most_dangerous_JE": 15.929, "comonotone": 17.050}
    for name, v in expected.items():
        assert gamma_mixture_tvar(*s[name], 0.99) == pytest.approx(v, abs=1e-3)


def test_closed_form_stop_loss():
    d = np.array([0.0, 1.0, 3.0])
    assert exp_10.pi_wraparound(d)[0] == pytest.approx(1.5)
    assert exp_10.pi_wraparound(d)[1] == pytest.approx(2.0 * np.exp(-1))
    assert comonotone_severity_stop_loss([0.25, 0.75], [0, 2], np.array([0.0]))[0] == pytest.approx(1.5)
