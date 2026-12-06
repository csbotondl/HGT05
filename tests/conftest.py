"""Shared test configuration."""

import sys

import pytest


@pytest.fixture(autouse=True)
def _no_torch_with_lightgbm():
    """torch and lightgbm deadlock or segfault in one macOS process (DECISIONS.md D-007)."""
    yield
    if "torch" in sys.modules and "lightgbm" in sys.modules:
        pytest.fail(
            "torch and lightgbm were both imported in this process; torch tests belong in tests/torch/"
        )
