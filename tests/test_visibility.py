"""Hand-built cases for the occultation, elevation, local vertical and boresight functions."""

import math

import numpy as np
import pytest

from lunar_odts import visibility as V

R = 1737.4
ORIGIN = np.zeros(3)


# --------------------------------------------------------------------------------------------
# segment_clear
# --------------------------------------------------------------------------------------------
def test_point_straight_behind_the_ball_is_blocked():
    p = np.array([-5000.0, 0.0, 0.0])
    q = np.array([5000.0, 0.0, 0.0])
    assert not bool(V.segment_clear(p, q, ORIGIN, R))


def test_grazing_tangent_is_clear():
    # the line x-axis shifted to y = R touches the ball at (0, R, 0)
    p = np.array([-4000.0, R, 0.0])
    q = np.array([4000.0, R, 0.0])
    assert bool(V.segment_clear(p, q, ORIGIN, R))
    # an inclined tangent: the foot of the perpendicular from the centre is the touching point
    foot = R * np.array([math.cos(0.3), math.sin(0.3), 0.0])
    tang = np.array([-math.sin(0.3), math.cos(0.3), 0.0])
    assert bool(V.segment_clear(foot - 3000 * tang, foot + 2500 * tang, ORIGIN, R))
    # slightly inside (1 m) is blocked
    inner = (R - 1e-3) * np.array([1.0, 0.0, 0.0])
    assert not bool(V.segment_clear(inner + np.array([0, -4000.0, 0]), inner + np.array([0, 4000.0, 0]), ORIGIN, R))


def test_segment_ending_before_the_ball_is_clear():
    # on the axis, the segment stops 1 m short of the surface
    assert bool(V.segment_clear(np.array([-9000.0, 0, 0]), np.array([-R - 1e-3, 0, 0]), ORIGIN, R))
    # line passes through the ball but the segment ends before reaching it
    assert bool(V.segment_clear(np.array([-9000.0, 100.0, 0]), np.array([-3000.0, 100.0, 0]), ORIGIN, R))


def test_both_ends_inside_is_blocked_and_one_end_inside_is_blocked():
    assert not bool(V.segment_clear(np.array([100.0, 0, 0]), np.array([-200.0, 300.0, 50.0]), ORIGIN, R))
    assert not bool(V.segment_clear(np.array([100.0, 0, 0]), np.array([9000.0, 300.0, 50.0]), ORIGIN, R))


def test_segment_is_closed_endpoint_on_the_sphere_is_clear():
    assert bool(V.segment_clear(np.array([R, 0, 0]), np.array([4000.0, 0, 0]), ORIGIN, R))


def test_vectorised_and_shifted_centre():
    p = np.array([[-5000.0, 0, 0], [-5000.0, 3000.0, 0], [-5000.0, 0, 0]])
    q = np.array([[5000.0, 0, 0], [5000.0, 3000.0, 0], [-3000.0, 0, 0]])
    out = V.segment_clear(p, q, ORIGIN, R)
    assert out.tolist() == [False, True, True]
    # centre array and shifted geometry give the same answers
    shift = np.array([1.0e5, -2.0e4, 5.0e3])
    out2 = V.segment_clear(p + shift, q + shift, np.tile(shift, (3, 1)), R)
    assert out2.tolist() == out.tolist()


def test_errors():
    with pytest.raises(ValueError):
        V.segment_clear(np.array([1.0, 2, 3]), np.array([1.0, 2, 3]), ORIGIN, R)
    with pytest.raises(ValueError):
        V.segment_clear(np.array([[1.0, 2, 3], [0, 0, 5000]]), np.array([[1.0, 2, 3], [0, 0, 6000]]), ORIGIN, R)
    with pytest.raises(ValueError):
        V.segment_clear(np.array([0.0, 0, 5000]), np.array([0.0, 0, 6000]), ORIGIN, 0.0)
    with pytest.raises(ValueError):
        V.segment_clear(np.array([0.0, 0, 5000]), np.array([0.0, 0, 6000]), ORIGIN, -1.0)


def test_earth_station_moon_satellite_configuration():
    """Explicit vectors: Moon at the origin, an Earth station on the near side, a satellite on the far
    side of the Moon on the line through the centre (blocked), the same satellite moved sideways by
    more than the radius (clear), and one moved by exactly R (tangent: clear)."""
    stn = np.array([-384400.0, 0.0, 0.0])
    sat = np.array([2500.0, 0.0, 0.0])
    assert not bool(V.segment_clear(stn, sat, ORIGIN, R))
    assert bool(V.segment_clear(stn, np.array([2500.0, 2 * R, 0.0]), ORIGIN, R))
    # tangent: the satellite beyond the limb on the line from the station through (x_t, R) with the
    # exact tangent direction from a far station is clear to within the tolerance; use the exact
    # construction with the station at distance D on the axis and the tangent point at angle asin(R/D).
    D = 384400.0
    ang = math.asin(R / D)
    tangent_dir = np.array([math.cos(ang), math.sin(ang), 0.0])
    stn = np.array([-D, 0.0, 0.0])
    sat_t = stn + 400000.0 * tangent_dir
    assert bool(V.segment_clear(stn, sat_t, ORIGIN, R))
    assert not bool(V.segment_clear(stn, stn + 400000.0 * np.array([math.cos(ang * 0.99), math.sin(ang * 0.99), 0]), ORIGIN, R))


# --------------------------------------------------------------------------------------------
# elevation, up vectors
# --------------------------------------------------------------------------------------------
def test_elevation_zenith_horizon_below():
    obs = np.array([0.0, 0.0, 6378.137])
    up = np.array([0.0, 0.0, 1.0])
    assert V.elevation(obs, up, obs + [0, 0, 1000.0]) == pytest.approx(math.pi / 2, abs=1e-15)
    assert V.elevation(obs, up, obs + [1000.0, 0, 0]) == pytest.approx(0.0, abs=1e-15)
    assert V.elevation(obs, up, obs + [0, 700.0, -100.0]) < 0.0
    assert V.elevation(obs, up, obs + [1000.0, 0, 1000.0]) == pytest.approx(math.pi / 4, abs=1e-15)
    assert V.elevation(obs, up, obs - [0, 0, 1000.0]) == pytest.approx(-math.pi / 2, abs=1e-15)
    # arrays
    out = V.elevation(np.tile(obs, (3, 1)), up, obs + np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 0, -1.0]]))
    assert out == pytest.approx([math.pi / 2, 0.0, -math.pi / 2], abs=1e-15)


def test_ellipsoid_up_known_normals():
    a, f = 6378.137, 1.0 / 298.257222101
    b = a * (1.0 - f)
    assert V.ellipsoid_up([0, 0, b]) == pytest.approx([0, 0, 1], abs=1e-15)
    assert V.ellipsoid_up([0, 0, -b]) == pytest.approx([0, 0, -1], abs=1e-15)
    assert V.ellipsoid_up([a, 0, 0]) == pytest.approx([1, 0, 0], abs=1e-15)
    assert V.ellipsoid_up([0, -a, 0]) == pytest.approx([0, -1, 0], abs=1e-15)
    # 45 deg geodetic latitude on the surface: point (N cos phi, 0, N (1 - e2) sin phi); normal is
    # (cos phi, 0, sin phi) by definition
    e2 = f * (2 - f)
    phi = math.radians(45.0)
    n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    pt = np.array([n * math.cos(phi), 0.0, n * (1 - e2) * math.sin(phi)])
    assert V.ellipsoid_up(pt) == pytest.approx([math.cos(phi), 0.0, math.sin(phi)], abs=1e-14)
    # above the surface, along the normal: same normal
    assert V.ellipsoid_up(pt + 800.0 * np.array([math.cos(phi), 0.0, math.sin(phi)])) == pytest.approx(
        [math.cos(phi), 0.0, math.sin(phi)], abs=1e-12)
    # geodetic latitude differs from the geocentric one: a point at geocentric 45 deg
    g = V.ellipsoid_up([1.0, 0.0, 1.0])
    assert math.degrees(math.asin(g[2])) > 45.0
    # arrays
    out = V.ellipsoid_up(np.array([[0, 0, b], [a, 0, 0]]))
    assert out.shape == (2, 3)


def test_sphere_up_and_boresight():
    assert V.sphere_up([0, 3.0, 4.0]) == pytest.approx([0, 0.6, 0.8], abs=1e-16)
    assert V.off_boresight([0, 0, 0], [0, 0, -1.0], [0, 0, -5.0]) == 0.0
    assert V.off_boresight([0, 0, 0], [0, 0, -1.0], [0, 5.0, -5.0]) == pytest.approx(math.pi / 4, abs=1e-15)
    assert V.off_boresight([0, 0, 0], [0, 0, -3.0], [0, 0, 5.0]) == pytest.approx(math.pi, abs=1e-15)
    assert V.off_boresight([1.0, 1.0, 1.0], [1.0, 0, 0], [1.0, 3.0, 1.0]) == pytest.approx(math.pi / 2, abs=1e-15)
    # small angle accurate
    assert V.off_boresight([0, 0, 0], [1.0, 0, 0], [1.0, 1e-9, 0]) == pytest.approx(1e-9, rel=1e-12)
    out = V.off_boresight(np.zeros((2, 3)), np.array([[1.0, 0, 0]] * 2), np.array([[1.0, 1.0, 0], [0, 1.0, 0]]))
    assert out == pytest.approx([math.pi / 4, math.pi / 2], abs=1e-15)
