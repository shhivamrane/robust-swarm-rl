"""Smoke test: the package and all subpackages import."""

import importlib

import pytest

SUBPACKAGES = ["envs", "algos", "attacks", "defences", "eval", "utils"]


def test_package_imports() -> None:
    pkg = importlib.import_module("swarm_robust")
    assert pkg.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    importlib.import_module(f"swarm_robust.{name}")
