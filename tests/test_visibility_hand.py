"""Hand-built geometry cases for lunar_odts.visibility, worked out on paper.

Every expected value below follows from elementary geometry stated next to it; none is computed
with library code.
"""

import math

import numpy as np
import pytest

from lunar_odts import visibility as V

R_MOON = 1737.4


# --- segment_clear --------------------------------------------------------------------------------
# (p, q, radius, expected clear?) with the ball at the origin.
CASES = [
    ((-1e4, 0, 0), (1e4, 0, 0), R_MOON, False),              # straight through the centre
    ((-1e4, R_MOON, 0), (1e4, R_MOON, 0), R_MOON, True),     # tangent: clear by definition
    ((-1e4, R_MOON - 1e-6, 0), (1e4, R_MOON - 1e-6, 0), R_MOON, False),  # 1 mm inside the limb
    ((5000, 0, 0), (3000, 0, 0), R_MOON, True),              # pointing at the ball, stops short
    ((3000, 0, 0), (1000, 0, 0), R_MOON, False),             # ends inside the ball
    ((100, 0, 0), (-100, 0, 0), R_MOON, False),              # both ends inside
    ((2000, 0, 0), (5000, 0, 0), R_MOON, True),              # line passes the centre, segment does not
    ((3000, 3000, 0), (-3000, 3000, 0), R_MOON, True),       # miss distance 3000
    # Line x + y = 2500: closest point (1250, 1250), distance 1767.77 km, interior to the segment;
    # both endpoints at 1802.78 km. Clear for R = 1737.4, blocked for R = 1800 although both
    # endpoints are outside: only an interior closest point decides it.
    ((1000, 1500, 0), (1500, 1000, 0), R_MOON, True),
    ((1000, 1500, 0), (1500, 1000, 0), 1800.0, False),
]


@pytest.mark.parametrize("p,q,radius,clear", CASES)
def test_segment_clear_hand_cases(p, q, radius, clear):
    assert bool(V.segment_clear(np.array(p, float), np.array(q, float), np.zeros(3), radius)) is clear


# The exact-tangent case is left out: shifting by 2e5 km rounds the miss distance by about 3e-11 km,
# more than the tangency tolerance, so exact tangency does not survive the shift in floating point.
@pytest.mark.parametrize("p,q,radius,clear", [c for i, c in enumerate(CASES) if i != 1])
def test_segment_clear_is_translation_invariant_and_symmetric(p, q, radius, clear):
    c = np.array([1e5, -2e5, 3e5])
    p, q = np.array(p, float) + c, np.array(q, float) + c
    assert bool(V.segment_clear(p, q, c, radius)) is clear
    assert bool(V.segment_clear(q, p, c, radius)) is clear


def test_segment_clear_vectorised_matches_scalar():
    P = np.array([c[0] for c in CASES if c[2] == R_MOON], float)
    Q = np.array([c[1] for c in CASES if c[2] == R_MOON], float)
    expect = np.array([c[3] for c in CASES if c[2] == R_MOON])
    assert np.array_equal(np.asarray(V.segment_clear(P, Q, np.zeros(3), R_MOON)), expect)


def test_earth_station_moon_satellite_line_of_sight():
    # Moon at the origin, Earth at -384400 km on x, station on the Earth's sub-lunar point.
    stn = np.array([-384400.0 + 6378.0, 0.0, 0.0])
    # Behind the Moon on the Earth-Moon line: blocked.
    assert not V.segment_clear(stn, np.array([3000.0, 0, 0]), np.zeros(3), R_MOON)
    # Miss distance |P x Q| / |Q - P| with P = (-378022, 0), Q = (500, y):
    #   y = 1800 -> 378022 * 1800 / 378526.3 = 1797.6 km (clear)
    #   y = 1700 -> 378022 * 1700 / 378525.8 = 1697.7 km (blocked)
    # the closest point is interior (parameter 0.9987), so the endpoint test alone cannot decide.
    assert V.segment_clear(stn, np.array([500.0, 1800.0, 0]), np.zeros(3), R_MOON)
    assert not V.segment_clear(stn, np.array([500.0, 1700.0, 0]), np.zeros(3), R_MOON)
    # Well off the limb.
    assert V.segment_clear(stn, np.array([0.0, 3000.0, 0]), np.zeros(3), R_MOON)


def test_segment_clear_rejects_bad_input():
    with pytest.raises(ValueError):
        V.segment_clear(np.ones(3), np.ones(3), np.zeros(3), R_MOON)
    with pytest.raises(ValueError):
        V.segment_clear(np.zeros(3), np.ones(3) * 1e4, np.zeros(3), 0.0)


# --- elevation --------------------------------------------------------------------------------------
@pytest.mark.parametrize("tgt,deg", [((0, 0, R_MOON + 100), 90.0), ((100, 0, R_MOON), 0.0),
                                     ((100, 0, R_MOON + 100), 45.0), ((100, 0, R_MOON - 100), -45.0),
                                     ((0, 0, R_MOON - 50), -90.0)])
def test_elevation_hand(tgt, deg):
    obs = np.array([0.0, 0.0, R_MOON])
    el = float(V.elevation(obs, np.array([0.0, 0.0, 1.0]), np.array(tgt, float)))
    assert abs(math.degrees(el) - deg) <= 1e-10


def test_elevation_with_sphere_up_off_axis():
    # Observer at lat 30 deg on the x-z great circle; target one unit along the local up: zenith.
    lat = math.radians(30.0)
    obs = R_MOON * np.array([math.cos(lat), 0.0, math.sin(lat)])
    up = V.sphere_up(obs)
    assert np.allclose(up, obs / R_MOON, atol=1e-15)
    assert abs(float(V.elevation(obs, up, obs + 10.0 * up)) - math.pi / 2) <= 1e-12
    # Target along the local east (0, 1, 0): horizon.
    assert abs(float(V.elevation(obs, up, obs + np.array([0.0, 10.0, 0.0])))) <= 1e-12


# --- ellipsoid_up -------------------------------------------------------------------------------------
A, F = 6378.137, 1 / 298.257222101
E2 = F * (2 - F)


def _geodetic_point(lat_deg, lon_deg, h=0.0):
    # Standard geodetic-to-Cartesian: N = a / sqrt(1 - e^2 sin^2 lat).
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    N = A / math.sqrt(1 - E2 * math.sin(la) ** 2)
    return np.array([(N + h) * math.cos(la) * math.cos(lo), (N + h) * math.cos(la) * math.sin(lo),
                     (N * (1 - E2) + h) * math.sin(la)])


@pytest.mark.parametrize("lat,lon", [(0, 0), (0, 90), (90, 0), (-90, 0), (45, 0), (-30, 120),
                                     (35.4, -116.9), (-35.4, 148.98), (40.43, -4.25)])
def test_ellipsoid_up_is_geodetic_normal(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    expect = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    for h in (0.0, 1.0):
        got = np.asarray(V.ellipsoid_up(_geodetic_point(lat, lon, h)))
        assert np.abs(got - expect).max() <= 1e-9, (lat, lon, h, got)


def test_ellipsoid_up_differs_from_geocentric_at_mid_latitude():
    # At 45 deg the geodetic and geocentric directions differ by about 0.19 deg (11.5 arcmin).
    r = _geodetic_point(45.0, 0.0)
    ang = math.acos(float(np.clip(np.dot(V.ellipsoid_up(r), r / np.linalg.norm(r)), -1, 1)))
    assert 0.18 < math.degrees(ang) < 0.20


# --- off_boresight ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("rx,deg", [((0, 0, 7), 0.0), ((1, 0, 1), 45.0), ((0, 3, 0), 90.0),
                                    ((0, 0, -5), 180.0), ((1, 1, math.sqrt(6)), 30.0)])
def test_off_boresight_hand(rx, deg):
    # Last case: (1, 1, sqrt 6) has |xy| = sqrt 2 and z = sqrt 6, so tan = sqrt(2/6) -> 30 deg.
    tx = np.array([10.0, -20.0, 5.0])
    got = float(V.off_boresight(tx, np.array([0.0, 0.0, 1.0]), tx + np.array(rx, float)))
    assert abs(math.degrees(got) - deg) <= 1e-10
