"""Tests for exp_11 (most dangerous c-capped structure, Theorem 4.9)."""

import numpy as np
import pytest

from exp import exp_11
from src.exp11_tools import super_risk_variance
from src.super_risk import super_risk_parameters, super_risk_stop_loss, super_risk_tvar_closed_form

Q_B3 = [0.95, 0.35, 0.30, 0.20]


@pytest.fixture(scope="module")
def table():
    return exp_11.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 80
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_parameters_r_t():
    assert super_risk_parameters([0.15] * 10, 2) == (0, pytest.approx(0.75))
    assert super_risk_parameters([0.15] * 10, 9) == (0, pytest.approx(1 / 6))
    assert super_risk_parameters(Q_B3, 2) == (1, pytest.approx(0.85))
    assert super_risk_parameters(Q_B3, 3) == (1, pytest.approx(0.425))


def test_closed_form_tvars_and_variances():
    assert super_risk_tvar_closed_form([0.15] * 10, 2, 0.99) == pytest.approx(2 * (1 + np.log(75)))
    assert super_risk_tvar_closed_form(Q_B3, 2, 0.99) == pytest.approx(np.log(0.95 * 0.85) + 2 * (1 + np.log(100)))
    assert super_risk_tvar_closed_form(Q_B3, 3, 0.99) == pytest.approx(np.log(0.95 * 0.425**2) + 3 * (1 + np.log(100)))
    assert super_risk_variance([0.15] * 10, 9) == pytest.approx(24.75, abs=1e-8)


def test_stop_loss_two_point_closed_form():
    d = np.array([0.0, 1.0, 5.0, 12.0])
    assert super_risk_stop_loss([0.15] * 10, 2, d) == pytest.approx(0.75 * 2 * np.exp(-d / 2), abs=1e-9)
    assert super_risk_stop_loss([0.15] * 10, 9, d) == pytest.approx(9 / 6 * np.exp(-d / 9), abs=1e-9)
