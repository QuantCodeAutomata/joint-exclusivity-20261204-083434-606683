"""Tests of exp_5 (generalised JE, Example 3.14 and Example B.2)."""

import numpy as np

from exp import exp_5
from src import config
from src.distortion import (admissibility_rhs, capacity_grid_scan, capacity_likelihood_ratio, linear_truncation,
                            power_admissible_tau_bound)


def test_run_all_checks_pass() -> None:
    df = exp_5.run(n_paths=50_000)
    checked = df["passed"].dropna()
    assert len(checked) > 100
    assert checked.astype(bool).all(), df[df["passed"] == False]["metric"].tolist()  # noqa: E712


def test_linear_truncation_capacity_both_formulas() -> None:
    x = np.linspace(0, 1, 501)
    g = linear_truncation(config.EXP5_A, config.EXP5_B)
    assert np.isclose(capacity_grid_scan(exp_5.fbar, g, x), 3 / 8)
    assert np.isclose(capacity_likelihood_ratio(exp_5.fbar, g, x), 3 / 8)


def test_admissibility_numbers() -> None:
    adm = admissibility_rhs([0.5] * 3, [3 / 8] * 3)
    assert np.allclose([adm["lhs"], adm["rhs_1"], adm["rhs_2"]], [1 / 2, 9 / 16, 3 / 4]) and adm["admissible"]


def test_face_section_interval() -> None:
    assert abs(exp_5.face_section(1 / 6)["origin"]) < 1e-12
    assert np.isclose(exp_5.face_section(1 / 4)["line"], 3 / 8)
    assert exp_5.face_section(0.1)["origin"] < 0 < exp_5.face_section(0.3)["origin"]
    assert exp_5.face_section(0.3)["line"] > 3 / 8


def test_power_tau_bound_monotone_with_limits() -> None:
    for n in (3, 10):
        b = [power_admissible_tau_bound(n, g) for g in np.geomspace(1.0001, 1e5, 50)]
        assert np.all(np.diff(b) <= 1e-12) and abs(b[0] - (n - 1)) < 1e-2 and abs(b[-1] - 1) < 1e-3
