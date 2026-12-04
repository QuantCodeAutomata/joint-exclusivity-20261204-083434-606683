"""Shared fixtures: experiment tests write their outputs to a temporary directory."""

import pytest

from src import config


@pytest.fixture(autouse=True)
def results_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))
