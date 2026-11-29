"""Tests of the lunar time definitions (rates, position term, round trips, integrals)."""

import numpy as np
import pytest
from numpy.polynomial import legendre as L

from lunar_odts import constants as K
from lunar_odts import lunar_time as LT
from lunar_odts import relativity as REL

C2 = K.C_KM_S ** 2
DAY = 86400.0


def test_surface_rate_value_and_microseconds_per_day():
    # GM/(R c^2) with GM = 4902.800118 km^3/s^2, R = 1737.4 km, c = 299792.458 km/s (hand value 3.1397e-11)
    assert LT.L_L == pytest.approx(4902.800118457550 / (1737.4 * 299792.458 ** 2), rel=1e-12)
    assert LT.L_L == pytest.approx(3.14e-11, rel=2e-3)
    assert LT.L_L * DAY * 1e6 == pytest.approx(2.713, abs=0.002)        # us per day


def test_option3_rate_is_lte440_mean_rate_58p7_us_per_day():
    assert LT.L_3 == 6.798355238e-10
    assert LT.L_3 * DAY * 1e6 == pytest.approx(58.74, abs=0.01)
    # the other value quoted for option 3 (56 us/day) differs by the surface rate
    assert (LT.L_3 - LT.L_L) * DAY * 1e6 == pytest.approx(56.03, abs=0.01)


def test_scaled_time_round_trip_and_rate():
    t = np.array([0.0, 1.0e3, 8.64e4, 1.0e7])
    for rate in (LT.L_L, LT.L_3):
        tl = LT.scaled_from_tcl(t, 5.0e2, rate)
        assert np.max(np.abs(LT.tcl_from_scaled(tl, 5.0e2, rate) - t)) < 1e-9
        assert np.diff(tl) / np.diff(t) == pytest.approx(1.0 - rate, abs=1e-15)
    assert LT.scaled_from_tcl(5.0e2, 5.0e2, LT.L_3) == 5.0e2          # agree at T_sync


def test_position_offset_size_and_sign():
    # 10 000 km along the Moon's velocity of 30 km/s: 3e5 km^2/s / c^2 = 3.338 us (module doc of timescales)
    d = LT.position_offset([1.0e4, 0, 0], [30.0, 0, 0])
    assert d == pytest.approx(3.0e5 / C2, rel=1e-14)
    assert d == pytest.approx(3.338e-6, rel=1e-3)
    assert LT.position_offset([0, 1e4, 0], [30.0, 0, 0]) == 0.0
    assert LT.position_offset([-1.0e4, 0, 0], [30.0, 0, 0]) == -d


def test_definition_offsets_simple_cases():
    t = np.linspace(0.0, DAY, 5)
    assert np.all(LT.definition_offset("TCL", t, 0.0) == 0.0)
    assert LT.definition_offset("TL2", t, 0.0)[-1] == pytest.approx(-LT.L_L * DAY, rel=1e-15)
    assert LT.definition_offset("TL3", t, 0.0)[-1] == pytest.approx(-58.74e-6, abs=1e-8)
    r = np.tile([1.0e4, 0.0, 0.0], (5, 1))
    v = np.tile([30.0, 0.0, 0.0], (5, 1))
    assert LT.definition_offset("TCL_NOPOS", t, 0.0, r_mci=r, v_moon=v) == pytest.approx(3.0e5 / C2)
    g = lambda x: 1.0e-9 * np.asarray(x)
    d = LT.definition_offset("TDB_SAT", t, 0.0, r_mci=r, v_moon=v, tdb_minus_tcl=g)
    assert d == pytest.approx(3.0e5 / C2 + 1.0e-9 * t)
    with pytest.raises(KeyError):
        LT.definition_offset("nope", t, 0.0)


def test_rate_integral_table_matches_analytic_integral():
    n, nodes, h = 3, 8, 3600.0
    xg, wg = L.leggauss(nodes)
    edges = np.arange(n + 1) * h
    ets = (edges[:-1, None] + 0.5 * h * (1.0 + xg[None, :])).ravel()
    a, b = 2.0e-14, 1.0e-18
    terms = {k: np.zeros(n * nodes) for k in REL.TERM_NAMES}
    terms["tide_earth"] = a + b * ets
    coef = np.zeros((n, nodes))
    anti = np.zeros((nodes + 1, n))
    base = REL.ProperTimeTable(0.0, h, nodes, edges, np.zeros(n + 1), coef, anti, ets, np.zeros((n * nodes, 6)), terms)
    tab = LT.rate_integral_table(base, ("tide_earth",), sign=-1.0)
    t = np.array([0.0, 100.0, 3600.0, 5000.0, 10800.0])
    assert tab(t) == pytest.approx(-(a * t + 0.5 * b * t * t), rel=1e-12, abs=1e-24)
    # used as the tidal definition: TCL_NOTIDE offset is minus the integral of U_tid/c^2 with sign +
    pos = LT.rate_integral_table(base, ("tide_earth",))
    d = LT.definition_offset("TCL_NOTIDE", t, 0.0, tide_earth=pos)
    assert d == pytest.approx(-(a * t + 0.5 * b * t * t), rel=1e-12, abs=1e-24)
