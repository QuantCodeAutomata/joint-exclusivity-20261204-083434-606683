"""Tests for exp_1."""

import pytest

from exp import exp_1


@pytest.fixture(scope="module")
def table():
    return exp_1.run(n_paths=100_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 20
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712
