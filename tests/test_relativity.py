"""Relativistic proper time: closed-form checks in two-body dynamics, potentials, composition."""

import math
import sys
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest
import spiceypy as sp
from scipy.special import eval_legendre

sys.path.insert(0, str(Path(__file__).parent))
import sh_reference as shref  # noqa: E402

from lunar_odts import constants as K  # noqa: E402
from lunar_odts import gravity, propagate, relativity as rel, spice, timescales  # noqa: E402
from lunar_odts import reference_orbits as ro  # noqa: E402
from lunar_odts.forces import ForceModel  # noqa: E402

C = K.C_KM_S


# ---------------------------------------------------------------------------------------------
# Two-body: periodic term and secular rate (acceptance 1 and 2)
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def two_body(field100, et0):
    F = ForceModel(field=field100, rotation=lambda et: np.eye(3), n_max=0, use_earth=False, use_sun=False,
                   use_srp=False, use_tide=False)
    x0 = ro.reference_states("s_elfo", et0)[0]
    mu = field100.gm
    r, v = np.linalg.norm(x0[:3]), np.linalg.norm(x0[3:])
    a = 1.0 / (2.0 / r - v * v / mu)
    e = np.linalg.norm(np.cross(x0[3:], np.cross(x0[:3], x0[3:])) / mu - x0[:3] / r)
    return F, x0, mu, a, e


def _periodic_check(two_body, et0, days):
    # Numerically integrated tau - t, minus the closed-form secular part -3 mu/(2 a c^2) (t - t0), against the
    # closed-form periodic part -2 sqrt(mu a) e (sin E - sin E0)/c^2 with E from the propagated state
    # (r.v = sqrt(mu a) e sin E). Compared at the interval ends and at the interval midpoints. Limit: 1 % of
    # the amplitude 2 sqrt(mu a) e/c^2 (about 1 ns).
    F, x0, mu, a, e = two_body
    tab = rel.proper_minus_tcl(et0, et0 + days * 86400.0, x0, F)
    amp = 2.0 * math.sqrt(mu * a) * e / C**2
    ets = np.concatenate([tab.edges[1:], tab.edges[:-1] + 0.5 * tab.interval])
    ets.sort()
    X = propagate.propagate(x0, et0, ets, F, rtol=1e-12).states
    sinE = np.einsum("ij,ij->i", X[:, :3], X[:, 3:]) / math.sqrt(mu * a) / e
    sinE0 = np.dot(x0[:3], x0[3:]) / math.sqrt(mu * a) / e
    secular = -1.5 * mu / (a * C**2) * (ets - et0)
    periodic = -amp * (sinE - sinE0)
    err = np.max(np.abs(tab(ets) - secular - periodic))
    assert err <= 0.01 * amp
    return err, amp


def test_periodic_term_vs_closed_form_2_days(two_body, et0):
    err, amp = _periodic_check(two_body, et0, 2)
    assert amp == pytest.approx(103.4e-9, rel=1e-3)
    assert err / amp < 1e-4          # measured about 3e-6


@pytest.mark.slow
def test_periodic_term_vs_closed_form_14_days(two_body, et0):
    err, amp = _periodic_check(two_body, et0, 14)
    print("14-day two-body periodic term: max difference", err, "s =", err / amp, "of the amplitude")


@pytest.mark.parametrize("orbits", [1, pytest.param(13, marks=pytest.mark.slow)])
def test_secular_rate_over_whole_orbits(two_body, et0, orbits):
    # Over whole orbits sin E returns to sin E0, so tau - t = -3 mu/(2 a c^2) (t - t0): relative 1e-6.
    F, x0, mu, a, e = two_body
    period = 2.0 * math.pi * math.sqrt(a**3 / mu)
    tab = rel.proper_minus_tcl(et0, et0 + orbits * period, x0, F)
    mean = tab.cum[-1] / (orbits * period)
    assert mean == pytest.approx(rel.keplerian_mean_rate(a, mu), rel=1e-6)
    assert rel.keplerian_mean_rate(a, mu) == pytest.approx(-8.392e-12, rel=1e-3)


def test_keplerian_periodic_term_is_minus_two_rv(two_body):
    F, x0, mu, a, e = two_body
    sinE0 = np.dot(x0[:3], x0[3:]) / math.sqrt(mu * a) / e
    assert rel.keplerian_periodic_term(x0, mu) == pytest.approx(-2.0 * math.sqrt(mu * a) * e * sinE0 / C**2,
                                                                rel=1e-12)


def test_rate_terms_two_body_sum(two_body, et0):
    F, x0, mu, a, e = two_body
    t = rel.rate_terms([et0], x0[None, :], F)
    r, v = np.linalg.norm(x0[:3]), np.linalg.norm(x0[3:])
    assert t["harmonic"][0] == 0.0 and t["tide_earth"][0] == 0.0 and t["tide_sun"][0] == 0.0
    assert t["central"][0] == pytest.approx(mu / r / C**2, rel=1e-14)
    assert t["v2"][0] == pytest.approx(0.5 * v * v / C**2, rel=1e-14)
    assert t["sum"][0] == pytest.approx(t["central"][0] + t["v2"][0], rel=1e-14)


def test_table_errors(two_body, et0):
    F, x0, *_ = two_body
    tab = rel.proper_minus_tcl(et0, et0 + 7200.0, x0, F, interval=3600.0, nodes=6)
    assert tab(et0) == 0.0
    with pytest.raises(ValueError):
        tab(et0 + 8000.0)
    with pytest.raises(ValueError):
        rel.proper_minus_tcl(et0, et0, x0, F)


# ---------------------------------------------------------------------------------------------
# Quadrature (acceptance 3), full truth model, slow
# ---------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_quadrature_halving(truth_force, et0):
    # Halving the interval (3600 s -> 1800 s, 8 nodes) changes tau - TCL at the common interval ends by less
    # (the default is 3600 s: 7200 s gives 1.1e-11 s, all of it at the lowest perilune, 2849 km on day 9.0,
    # which 8 nodes over two hours do not resolve; measured 3600 vs 1800 s: 1.1e-15 s)
    # than 1e-12 s over 14 days. Two independent propagations (the nodes differ).
    x0 = ro.reference_states("s_elfo", et0)[0]
    t1 = rel.proper_minus_tcl(et0, et0 + 14 * 86400.0, x0, truth_force, interval=3600.0)
    t2 = rel.proper_minus_tcl(et0, et0 + 14 * 86400.0, x0, truth_force, interval=1800.0)
    d = np.abs(t1.cum - t2.cum[::2])
    print("quadrature halving: max difference", d.max(), "s; final value", t1.cum[-1])
    assert d.max() < 1e-12


# ---------------------------------------------------------------------------------------------
# Potential (acceptance 4)
# ---------------------------------------------------------------------------------------------
def test_potential_gradient_matches_acceleration(field100):
    # 50 random points, degree 50, r in [1750, 20000] km. Five-point central difference with h = 1 km
    # (truncation about (h n/r)^4 times the degree-50 amplitude, far below 1e-9; rounding 1e-15 U/h).
    rng = np.random.default_rng(2024)
    f = field100.truncated(50)
    worst = 0.0
    for _ in range(50):
        u = rng.standard_normal(3)
        r = rng.uniform(1750.0, 20000.0)
        x = r * u / np.linalg.norm(u)
        h = 1.0
        g = np.empty(3)
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            U = [gravity.harmonic_potential(x + s * e, f.cbar, f.sbar, f.gm, f.r_ref, 50) for s in (-2, -1, 1, 2)]
            g[k] = (U[0] - 8 * U[1] + 8 * U[2] - U[3]) / (12 * h)
        a = gravity.harmonic_acceleration(x, f.cbar, f.sbar, f.gm, f.r_ref, 50)
        worst = max(worst, np.linalg.norm(g - a) / np.linalg.norm(a))
    print("potential gradient vs acceleration: worst relative", worst)
    assert worst < 1e-9


def test_potential_degree_two_hand_value():
    # U = (GM/r)(R/r)^2 Cbar20 sqrt(5) P2(sin phi) with P2 = (3 s^2 - 1)/2, non-central part only.
    gm, R, c20 = 4902.8, 1738.0, -9.1e-5
    cb = np.zeros((3, 3))
    sb = np.zeros((3, 3))
    cb[0, 0] = 1.0
    cb[2, 0] = c20
    for r in (2000.0, 7500.0):
        for sphi, p2 in ((1.0, 1.0), (0.0, -0.5)):
            x = np.array([0.0, 0.0, r]) if sphi == 1.0 else np.array([r * 0.6, r * 0.8, 0.0])
            ref = gm / r * (R / r) ** 2 * c20 * math.sqrt(5.0) * p2
            assert gravity.harmonic_potential(x, cb, sb, gm, R, 2, central=False) == pytest.approx(ref, rel=1e-14)
            assert gravity.harmonic_potential(x, cb, sb, gm, R, 2, central=True) == pytest.approx(gm / r + ref,
                                                                                                  rel=1e-14)


def test_potential_vs_independent_implementation(field100):
    rng = np.random.default_rng(7)
    f = field100.truncated(50)
    for _ in range(10):
        u = rng.standard_normal(3)
        x = rng.uniform(1750.0, 20000.0) * u / np.linalg.norm(u)
        for central in (True, False):
            a = gravity.harmonic_potential(x, f.cbar, f.sbar, f.gm, f.r_ref, 50, central=central)
            b = shref.potential(x, f.cbar, f.sbar, f.gm, f.r_ref, 50, central=central)
            assert a == pytest.approx(b, rel=1e-12, abs=0.0)


# ---------------------------------------------------------------------------------------------
# Tidal potential (acceptance 5)
# ---------------------------------------------------------------------------------------------
def _tidal_high_precision(x, rb, gm):
    getcontext().prec = 60
    X = [Decimal(float(v)) for v in x]
    B = [Decimal(float(v)) for v in rb]
    d2 = sum((b - xx) ** 2 for b, xx in zip(B, X))
    b2 = sum(b * b for b in B)
    xb = sum(xx * b for xx, b in zip(X, B))
    U = Decimal(float(gm)) * (1 / d2.sqrt() - 1 / b2.sqrt() - xb / (b2 * b2.sqrt()))
    return U


BODIES = (("earth", 384400.0, K.GM_EARTH), ("sun", 1.495978707e8, K.GM_SUN))
COSPSI = (0.9, 0.3, -0.6)


@pytest.mark.parametrize("name,dist,gm", BODIES)
@pytest.mark.parametrize("xr", [2000.0, 10000.0, 20000.0])
def test_tidal_potential_high_precision_and_legendre(name, dist, gm, xr):
    # Exact form against a 60-digit evaluation (relative 1e-12; the chosen angles stay away from the zero of
    # P2, where the relative error of any double-precision form is unbounded) and against the Legendre series
    # sum_{n=2}^{8} GM x^n / d^(n+1) P_n(cos psi) to the bound |next terms| <= GM x^9/d^10 / (1 - x/d).
    rb = dist * np.array([1.0, 0.0, 0.0])
    for c in COSPSI:
        s = math.sqrt(1.0 - c * c)
        x = xr * np.array([c, s * 0.6, s * 0.8])
        got = rel.tidal_potential(x, rb, gm)
        hp = float(_tidal_high_precision(x, rb, gm))
        assert got == pytest.approx(hp, rel=1e-12, abs=0.0)
        series = sum(gm * xr**n / dist ** (n + 1) * eval_legendre(n, c) for n in range(2, 9))
        bound = gm * xr**9 / dist**10 / (1.0 - xr / dist)
        assert abs(got - series) <= bound + 1e-14 * gm * xr**2 / dist**3     # plus the rounding of the series sum


def test_tidal_potential_zero_at_origin_and_size():
    assert rel.tidal_potential(np.zeros(3), [384400.0, 0, 0], K.GM_EARTH) == 0.0
    # about 7e-4 km^2/s^2 at 9750 km (estimate GM x^2/d^3 (3 cos^2 - 1)/2)
    u = rel.tidal_potential([9750.0, 0, 0], [384400.0, 0, 0], K.GM_EARTH)
    assert u == pytest.approx(K.GM_EARTH * 9750.0**2 / 384400.0**3, rel=0.03)   # next term is x/d = 2.5 %


# ---------------------------------------------------------------------------------------------
# Composition (acceptance 6)
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def moon_table(et0):
    return timescales.CoordinateTime.build(301, et0, et0 + 15 * 86400.0)


def test_composition_exact(two_body, et0, moon_table):
    F, x0, *_ = two_body
    tab = rel.proper_minus_tcl(et0, et0 + 86400.0, x0, F)
    ets = np.array([et0 + 3600.0, et0 + 40000.0, et0 + 86400.0])
    X = propagate.propagate(x0, et0, ets, F, rtol=1e-12).states
    with spice.kernel_set("de440"):
        vM = np.array([sp.spkezr("301", float(t), "J2000", "NONE", "0")[0][3:] for t in ets])
    got = rel.proper_minus_tdb(tab, moon_table, ets, X[:, :3], vM)
    parts = tab(ets) + timescales.tcl_minus_tcb_at(moon_table, ets, X[:, :3], vM) + timescales.tcb_minus_tdb(ets)
    assert np.array_equal(got, parts)
    diff = got - tab(ets)
    assert np.allclose(diff, timescales.tcl_minus_tcb_at(moon_table, ets, X[:, :3], vM) + timescales.tcb_minus_tdb(ets),
                       rtol=0, atol=2e-14)   # rounding of sums of terms of size 24 s (ulp 3.6e-15)
    # position term: -v_M . r / c^2 is microseconds (v_M about 1 km/s relative... 30 km/s barycentric)
    assert np.max(np.abs(timescales.lunar_position_term(X[:, :3], vM))) > 1e-7


# ---------------------------------------------------------------------------------------------
# Truth-model sanity (fast): terms and sizes at one epoch
# ---------------------------------------------------------------------------------------------
def test_rate_terms_full_model_sizes(truth_force, et0):
    x0 = ro.reference_states("s_elfo", et0)
    t = rel.rate_terms([et0] * 6, x0, truth_force)
    r = np.linalg.norm(x0[:, :3], axis=1)
    assert np.all(np.abs(t["tide_earth"]) < 1e-14)            # below 1e-14 at S-ELFO radii (estimate ~8e-15 at 9750 km)
    assert np.all(np.abs(t["tide_sun"]) < 1e-16)
    assert np.all(np.abs(t["harmonic"]) < 1e-3 * t["central"])
    assert np.allclose(t["central"], truth_force.gm_moon / r / C**2, rtol=1e-14)
