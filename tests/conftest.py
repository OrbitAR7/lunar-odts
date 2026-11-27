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


# --- shared fixtures for the dynamics tests ----------------------------------------------
DE440_SET = (
    "naif0012.tls", "pck00011.tpc", "de440s.bsp", "moon_pa_de440_200625.bpc",
    "moon_de440_250416.tf", "earth_000101_270222_261126.bpc",
)


@pytest.fixture(scope="session")
def et0():
    """Nominal start epoch 2026-03-01 00:00 TDB [s past J2000]."""
    from lunar_odts import reference_orbits as ro

    return ro.DEFAULT_ET0


@pytest.fixture(scope="session")
def field100():
    """GRGM1200A to degree 100."""
    _require("grgm1200a_n100.tab")
    from lunar_odts.gravity import GravityField

    return GravityField.load(100)


@pytest.fixture(scope="session")
def truth_force(et0, field100):
    """Truth ForceModel (degree 50, Earth, Sun, SRP with shadow) from SPICE tables over 15 days."""
    for name in DE440_SET:
        _require(name)
    from lunar_odts.forces import ForceModel

    return ForceModel.from_spice(et0, et0 + 15 * 86400.0, n_max=50, field=field100.truncated(50))
