"""Shared pytest fixtures."""

import pytest

from tests.generators.synthetic_serve import (
    CaptureSettings,
    ServeScenario,
    SyntheticServe,
    make_synthetic_serve,
)


@pytest.fixture
def synthetic_serve() -> SyntheticServe:
    """Return the default synthetic serve with 2 px noise and a half-frame camera offset."""
    return make_synthetic_serve(ServeScenario(), CaptureSettings())
