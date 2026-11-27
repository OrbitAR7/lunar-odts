"""Shared test configuration."""

import os
import sys
from pathlib import Path

import numpy as np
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


# --- shared fixtures for the measurement tests -------------------------------------------
@pytest.fixture(scope="session")
def meas_ctx(et0):
    """Measurement context over 15 days: Earth, ITRF93 and MOON_PA tables, GPS constellation, stations."""
    for name in DE440_SET:
        _require(name)
    from lunar_odts import ephemeris, frames, gnss, schedule, stations

    t1 = et0 + 15 * 86400.0
    return schedule.Context(
        earth=ephemeris.EphemerisTable.build(399, et0, t1),
        itrf=frames.RotationTable.build("J2000", "ITRF93", et0, t1),
        rot_pa=frames.RotationTable.build("J2000", "MOON_PA", et0, t1),
        pa_to_me=frames.pa_to_me("de440"),
        constellation=gnss.GpsConstellation.nominal(et0),
        earth_stations=stations.default_earth_stations(),
        lunar_stations=stations.default_lunar_stations(),
    )


@pytest.fixture(scope="session")
def arcs(truth_force, et0):
    """2-day truth trajectories every 60 s (rtol 1e-9: only the geometry matters): S-ELFO satellites 1 to 3 and CLFO satellites 1 and 2.

    Returns {name: (et, states)}.
    """
    from lunar_odts import propagate, reference_orbits as ro

    et = et0 + np.arange(0.0, 2 * 86400.0 + 1.0, 60.0)
    out = {}
    for design, idx in (("s_elfo", (0, 1, 2)), ("clfo", (0, 1))):
        x0 = ro.reference_states(design)
        for i in idx:
            out[f"{design}{i + 1}"] = (et, propagate.propagate(x0[i], et0, et, truth_force, rtol=1e-9).states)
    return out
