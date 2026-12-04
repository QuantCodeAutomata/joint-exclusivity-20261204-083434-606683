"""Tests of exp_3 (seasonal covers, Example 2.9)."""

import numpy as np

from exp import exp_3
from src import config


def test_run_all_checks_pass() -> None:
    df = exp_3.run(n_paths=50_000)
    checked = df["passed"].dropna()
    assert len(checked) > 100
    assert checked.astype(bool).all(), df[df["passed"] == False]["metric"].tolist()  # noqa: E712


def test_common_covariance_formula() -> None:
    assert np.isclose(exp_3.common_cov(1.0, 2.0), 2 / 9)
    assert np.isclose(exp_3.common_cov(1.0, 1.0), -1 / 9)
    assert abs(exp_3.common_cov(1.0, 1.0 + exp_3.CV_CRIT ** 2)) < 1e-15


def test_windows_cover_exactly_two() -> None:
    theta = np.random.default_rng(config.SEED + 3).random(10_000)
    assert np.all(exp_3.window_mask(theta).sum(axis=1) == 2)


def test_stop_loss_identity_exact() -> None:
    d = np.linspace(0, 8, 33)
    th = exp_3.stop_loss_theory(d)
    assert np.allclose(3 * th["pair"] - 3 * th["single"], th["S"], atol=1e-12)
