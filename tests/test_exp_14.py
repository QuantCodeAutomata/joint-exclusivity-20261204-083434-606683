"""Tests for exp_14 (Example B.1: no convex-order extrema under heterogeneous severities)."""

import numpy as np
import pytest

from exp import exp_14
from src import config
from src.exp14_tools import convolve, gamma, gammas, optimal_face_range, optimise, polytope_vertices, stop_loss


@pytest.fixture(scope="module")
def table():
    return exp_14.run(n_paths=50_000)


def test_all_checks_pass(table):
    checked = table["passed"].dropna()
    assert len(checked) > 100
    assert checked.all(), table[table["passed"] == False]["metric"].tolist()  # noqa: E712


def test_exact_gammas():
    laws1, laws2 = config.EXP14_SEVERITIES["case1"], config.EXP14_SEVERITIES["case2"]
    assert gammas(laws1, 1.0) == pytest.approx([1.0, 0.75, 0.75], abs=1e-12)
    assert gammas(laws1, 7 / 4) == pytest.approx([0.25, 0.5, 0.5], abs=1e-12)
    assert gammas(laws2, 1.0) == pytest.approx([1.0, 1.0, 1.0], abs=1e-12)
    assert gamma(laws2, 1, 2, 2.5) == pytest.approx(1.5, abs=1e-12)
    assert stop_loss(convolve(laws1[0], laws1[2]), 1.0) == pytest.approx(1.75)


def test_polytope_vertices_and_extrema():
    verts = polytope_vertices()
    assert len(verts) == 4
    assert optimise(np.ones(3)) == pytest.approx(0.5)
    assert -optimise(-np.ones(3)) == pytest.approx(0.75)


def test_optimal_faces_disjoint():
    laws1 = config.EXP14_SEVERITIES["case1"]
    assert optimal_face_range(gammas(laws1, 1.0), False, np.array([1.0, 0, 0]))[1] == pytest.approx(0.0, abs=1e-8)
    assert optimal_face_range(gammas(laws1, 7 / 4), False, np.array([1.0, 0, 0]))[0] == pytest.approx(0.5, abs=1e-8)
