"""Tests for lunar_odts.ephemeris (Hermite tables of Earth and Sun relative to the Moon)."""

import numpy as np
import pytest
import spiceypy as sp

from lunar_odts import ephemeris as E
from lunar_odts import spice

SPAN = 15 * 86400.0


@pytest.fixture(scope="module")
def tables(et0, truth_force):
    return {
        399: E.EphemerisTable.build(399, et0, et0 + SPAN),
        10: E.EphemerisTable.build(10, et0, et0 + SPAN),
    }


@pytest.mark.parametrize("target,name", [(399, "EARTH"), (10, "SUN")])
def test_matches_spkezr(tables, et0, target, name):
    """Position within 1 cm (the Hermite bound at 1800 s is 5e-7 km, see EphemerisTable)."""
    rng = np.random.default_rng(1)
    ts = et0 + rng.uniform(0.0, SPAN, 200)
    with spice.kernel_set("de440"):
        ex = np.array([sp.spkezr(name, float(t), "J2000", "NONE", "MOON")[0] for t in ts])
    tab = tables[target]
    assert np.max(np.abs(tab(ts) - ex[:, :3])) <= 1e-5         # 1 cm in km
    assert np.max(np.abs(tab.velocity(ts) - ex[:, 3:])) <= 1e-8  # km/s; measured 1e-9
    # shapes: scalar in, (3,) out; array in, (n, 3) out
    assert tab(ts[0]).shape == (3,) and tab(ts).shape == (200, 3)


def test_grid_nodes_are_exact(tables, et0):
    with spice.kernel_set("de440"):
        st = sp.spkezr("EARTH", et0 + 1800.0 * 7, "J2000", "NONE", "MOON")[0]
    assert np.allclose(tables[399](et0 + 1800.0 * 7), st[:3], rtol=0, atol=1e-9)


def test_span_and_errors(tables, et0):
    lo, hi = tables[399].span
    assert lo == et0 and hi >= et0 + SPAN
    with pytest.raises(ValueError):
        tables[399](lo - 1.0)
    with pytest.raises(ValueError):
        tables[399](hi + 1.0)
    with pytest.raises(ValueError):
        E.EphemerisTable.build(5, et0, et0 + 100.0)
    with pytest.raises(ValueError):
        E.EphemerisTable.build(399, et0, et0)


def test_earth_distance_is_lunar_distance(tables, et0):
    d = np.linalg.norm(tables[399](et0 + 3e5))
    assert 356000.0 < d < 407000.0
    s = np.linalg.norm(tables[10](et0 + 3e5))
    assert 1.45e8 < s < 1.55e8
