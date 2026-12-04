"""Tests for exp_2."""

import pytest

from exp import exp_2


@pytest.fixture(scope="module")
def table():
    return exp_2.run(n_paths=100_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 20
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712
