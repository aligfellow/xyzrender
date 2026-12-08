"""Shared pytest fixtures for xyzrender tests."""

from pathlib import Path

import pytest

from xyzrender import load

STRUCTURES = Path(__file__).parent.parent / "examples" / "structures"


@pytest.fixture(scope="session")
def _caffeine_base():
    return load(STRUCTURES / "caffeine.xyz")


@pytest.fixture(scope="session")
def _ethanol_base():
    return load(STRUCTURES / "ethanol.xyz")


@pytest.fixture(scope="module")
def caffeine(_caffeine_base):
    return _caffeine_base.copy()


@pytest.fixture(scope="module")
def ethanol(_ethanol_base):
    return _ethanol_base.copy()
