"""Shared fixtures: one fake dataset per test session, written by scripts/make_fake_data.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from smokesentry.paths import REPO_ROOT


def load_make_fake_data():
    """Import scripts/make_fake_data.py as a module (scripts/ is not a package)."""
    path = REPO_ROOT / "scripts" / "make_fake_data.py"
    spec = importlib.util.spec_from_file_location("make_fake_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def fake_module():
    return load_make_fake_data()


@pytest.fixture(scope="session")
def fake_root(tmp_path_factory, fake_module) -> Path:
    """<tmp>/fake: a contract-valid fake data root shared by all tests."""
    return fake_module.make_fake_data(tmp_path_factory.mktemp("data"))


@pytest.fixture(scope="session")
def fake_runs(fake_root) -> Path:
    """runs/ folder inside the fake root (holds the fake single-frame C5 baseline)."""
    return fake_root / "runs"
