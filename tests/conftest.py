"""Shared test configuration."""

import os
import sys
from pathlib import Path

import pytest

try:
    import lunarnav  # noqa: F401
except ImportError:
    # Local-development fallback: use the sibling checkout of lunar-gnss-sim
    # when lunarnav has not been installed into the environment.
    _sibling = Path(__file__).resolve().parents[2] / "lunar-gnss-sim"
    if _sibling.is_dir():
        sys.path.insert(0, str(_sibling))


def _require(name: str):
    """Return the path of data file ``name``.

    A missing file skips the test, unless LUNAR_ODTS_REQUIRE_DATA=1 (set in CI),
    in which case it fails.
    """
    from lunar_odts import data

    try:
        return data.path(name)
    except FileNotFoundError as exc:
        if os.environ.get("LUNAR_ODTS_REQUIRE_DATA") == "1":
            pytest.fail(f"required data file missing: {exc}", pytrace=False)
        pytest.skip(str(exc))


@pytest.fixture
def requires_data():
    """Fixture giving a function ``requires_data(name) -> Path`` (skip or fail if absent)."""
    return _require
