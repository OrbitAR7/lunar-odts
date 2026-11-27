"""Tests for lunar_odts.forces: third body, SRP, shadow, ForceModel and its analytic partials."""

import math
from decimal import Decimal, getcontext

import numpy as np
import pytest

from lunar_odts import constants as K
from lunar_odts import forces as F
from lunar_odts import gravity as G
from lunar_odts import reference_orbits as RO

ORIGIN = np.zeros(3)
AU = K.AU_KM


# ---------------------------------------------------------------------------------------------
# Third body
# ---------------------------------------------------------------------------------------------
def test_battin_f_is_stable_form_of_power():
    getcontext().prec = 60
    for q in (-0.5, -1e-3, 1e-12, 1e-5, 0.3, 4.0):
        dq = Decimal(q)
        ref = float((1 + dq) * (1 + dq).sqrt() - 1)          # (1+q)^(3/2) - 1 in 60 digits
        assert F.battin_f(q) == pytest.approx(ref, rel=1e-14, abs=0.0)


def _plain_exact(r, rb, gm):
    """Direct minus indirect acceleration GM (d/|d|^3 - rb/|rb|^3) evaluated in 60-digit decimals."""
    getcontext().prec = 60
    rd = [Decimal(float(x)) for x in r]
    bd = [Decimal(float(x)) for x in rb]
    d = [b - x for b, x in zip(bd, rd)]
    dn = sum(x * x for x in d).sqrt()
    bn = sum(x * x for x in bd).sqrt()
    g = Decimal(repr(gm))
    return np.array([float(g * (d[i] / dn**3 - bd[i] / bn**3)) for i in range(3)])


def test_battin_vs_plain_formula(truth_force, et0, capsys):
    """Battin's form agrees with the direct-minus-indirect formula to 1e-11 relative.

    The plain formula is evaluated in 60-digit decimal arithmetic: in float64 it loses digits to
    the cancellation of the two terms (the Sun at r = 1750 km: about 5e-11, measured below), which
    is the reason for Battin's form. Reported: the float64 plain-vs-Battin difference.
    """
    rng = np.random.default_rng(3)
    worst_exact = worst_float = 0.0
    for _ in range(300):
        u = rng.normal(size=3)
        r = u / np.linalg.norm(u) * rng.uniform(1750.0, 20000.0)
        t = et0 + rng.uniform(0, 14 * 86400.0)
        for rb, gm in ((truth_force.earth_position(t), K.GM_EARTH), (truth_force.sun_position(t), K.GM_SUN)):
            a1 = F.third_body(r, rb, gm)
            ex = _plain_exact(r, rb, gm)
            worst_exact = max(worst_exact, np.linalg.norm(a1 - ex) / np.linalg.norm(ex))
            a2 = F.third_body_plain(r, rb, gm)
            worst_float = max(worst_float, np.linalg.norm(a1 - a2) / np.linalg.norm(a1))
    with capsys.disabled():
        print(f"\nBattin vs plain (exact arithmetic) {worst_exact:.2e}; vs plain in float64 {worst_float:.2e}")
    assert worst_exact <= 1e-11
    assert worst_float <= 1e-9     # float64 plain formula: cancellation only


def test_third_body_zero_at_moon_centre_and_tidal_form():
    rb = np.array([3.8e5, 0.0, 0.0])
    assert np.linalg.norm(F.third_body(ORIGIN, rb, K.GM_EARTH)) == 0.0
    # leading tidal term: a = GM/d^3 (3 x x_hat - r) for small r (x along the body direction)
    r = np.array([10.0, 5.0, -3.0])
    tidal = K.GM_EARTH / 3.8e5**3 * np.array([2 * r[0], -r[1], -r[2]])
    assert np.allclose(F.third_body(r, rb, K.GM_EARTH), tidal, rtol=1e-4)


# ---------------------------------------------------------------------------------------------
# SRP and shadow
# ---------------------------------------------------------------------------------------------
def test_srp_magnitude_direction_and_inverse_square():
    sun = np.array([AU, 0.0, 0.0])
    a = F.srp_cannonball(ORIGIN, sun, 1.0, 1.0)
    # 4.56e-6 N/m^2 * 1 m^2/kg = 4.56e-6 m/s^2 = 4.56e-9 km/s^2, pushing away from the Sun
    assert a == pytest.approx([-4.56e-9, 0.0, 0.0], rel=1e-14)
    a2 = F.srp_cannonball(ORIGIN, 2 * sun, 1.0, 1.0)
    assert a2[0] == pytest.approx(a[0] / 4, rel=1e-14)
    a3 = F.srp_cannonball(ORIGIN, sun, 1.3, 0.02, nu=0.5)
    assert a3[0] == pytest.approx(-4.56e-9 * 1.3 * 0.02 * 0.5, rel=1e-14)
    # defaults: 1.3 * 0.02 * 4.56e-9 = 1.1856e-10 km/s^2
    assert -a3[0] / 0.5 == pytest.approx(1.1856e-10, rel=1e-12)


@pytest.mark.parametrize("radius", [2000.0, 3000.0, 6000.0, 20000.0])
def test_shadow_moon_umbra_and_full_sun(radius):
    sun = np.array([AU, 0.0, 0.0])
    R = K.MOON_MEAN_RADIUS_KM
    assert F.shadow_fraction(np.array([-radius, 0.0, 0.0]), sun, ORIGIN, R) == 0.0     # umbra
    assert F.shadow_fraction(np.array([radius, 0.0, 0.0]), sun, ORIGIN, R) == 1.0      # Sun side
    assert F.shadow_fraction(np.array([0.0, radius, 0.0]), sun, ORIGIN, R) == 1.0      # beside


@pytest.mark.parametrize("radius", [2000.0, 3000.0, 6000.0, 20000.0])
def test_shadow_monotone_through_penumbra(radius):
    sun = np.array([AU, 0.0, 0.0])
    R = K.MOON_MEAN_RADIUS_KM
    # Move off the axis behind the Moon. The limb (apparent Moon radius = separation) lies at
    # z = R exactly; the penumbra is a few apparent solar radii wide around it (18 km at 2000 km
    # behind the Moon, 190 km at 20000 km), so sample z in R +- 0.2 R.
    z = np.linspace(0.8 * R, 1.2 * R, 8001)
    nu = np.array([F.shadow_fraction(np.array([-radius, 0.0, zz]), sun, ORIGIN, R) for zz in z])
    assert nu[0] == 0.0 and nu[-1] == 1.0
    assert np.all(np.diff(nu) >= -1e-15)
    assert np.any((nu > 0.05) & (nu < 0.95))          # a genuine penumbra exists
    # continuity: no jump larger than the step allows
    assert np.max(np.diff(nu)) < 0.02


def test_shadow_limb_is_half():
    # The limb of the Moon (c = b) covers half of the Sun to first order in a/b.
    sun = np.array([AU, 0.0, 0.0])
    R = K.MOON_MEAN_RADIUS_KM
    r = 5000.0
    b = math.asin(R / r)
    # at this offset the Moon's centre is seen at angle b from the Sun direction (the limb)
    pos = np.array([-r * math.cos(b), 0.0, r * math.sin(b)])
    nu = F.shadow_fraction(pos, sun, ORIGIN, R)
    assert nu == pytest.approx(0.5, abs=0.02)


def test_shadow_annular_and_errors():
    # A small body in front of the Sun: apparent radius b < a gives 1 - (b/a)^2 on axis.
    sun = np.array([AU, 0.0, 0.0])
    r_body, d = 100.0, 1.0e6
    pos = np.array([-d, 0.0, 0.0])
    nu = F.shadow_fraction(pos, sun, ORIGIN, r_body)
    a = math.asin(K.SUN_RADIUS_KM / (AU + d))
    b = math.asin(r_body / d)
    assert nu == pytest.approx(1.0 - (b / a) ** 2, rel=1e-12)
    with pytest.raises(ValueError):
        F.shadow_fraction(np.array([-1000.0, 0.0, 0.0]), sun, ORIGIN, K.MOON_MEAN_RADIUS_KM)


def test_forcemodel_earth_shadow_and_moon_shadow():
    gf = G.GravityField.load(2)
    sun = np.array([AU, 0.0, 0.0])
    earth = np.array([-384400.0, 0.0, 0.0])
    fm = F.ForceModel(field=gf, rotation=lambda et: np.eye(3), earth_position=lambda et: earth,
                      sun_position=lambda et: sun, n_max=2, radius_moon=1.0)
    behind_earth = np.array([-384400.0 - 10000.0, 0.0, 0.0])
    assert fm.illumination(0.0, behind_earth) == 0.0
    assert fm.illumination(0.0, behind_earth + np.array([0.0, 50000.0, 0.0])) == 1.0
    fm2 = F.ForceModel(field=gf, rotation=lambda et: np.eye(3), earth_position=lambda et: earth,
                       sun_position=lambda et: sun, n_max=2)
    assert fm2.illumination(0.0, np.array([-3000.0, 0.0, 0.0])) == 0.0
    # in shadow the SRP vanishes, so the acceleration equals the model without SRP
    x = np.concatenate([[-3000.0, 0.0, 0.0], [0, 1.0, 0]])
    fm3 = F.ForceModel(field=gf, rotation=lambda et: np.eye(3), earth_position=lambda et: earth,
                       sun_position=lambda et: sun, n_max=2, use_srp=False)
    assert np.array_equal(fm2.acceleration(0.0, x), fm3.acceleration(0.0, x))
    # shadow switched off: SRP acts in the umbra
    fm4 = F.ForceModel(field=gf, rotation=lambda et: np.eye(3), earth_position=lambda et: earth,
                       sun_position=lambda et: sun, n_max=2, use_shadow=False)
    assert fm4.illumination(0.0, x[:3]) == 1.0
    assert not np.array_equal(fm4.acceleration(0.0, x), fm3.acceleration(0.0, x))


# ---------------------------------------------------------------------------------------------
# ForceModel construction and wiring
# ---------------------------------------------------------------------------------------------
def test_forcemodel_validation():
    gf = G.GravityField.load(5)
    ident = lambda et: np.eye(3)          # noqa: E731
    with pytest.raises(ValueError):
        F.ForceModel(field=gf, rotation=ident, n_max=6, use_earth=False, use_sun=False, use_srp=False)
    with pytest.raises(ValueError):
        F.ForceModel(field=gf, rotation=ident, n_max=5, use_earth=True, use_sun=False, use_srp=False)
    with pytest.raises(ValueError):
        F.ForceModel(field=gf, rotation=ident, n_max=5, use_earth=False, use_sun=True, use_srp=False)
    fm = F.ForceModel(field=gf, rotation=ident, n_max=5, use_earth=False, use_sun=False, use_srp=False)
    x = np.array([2000.0, 100.0, 300.0, 0.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        fm.param_partials(0.0, x, None, [F.srp_scale_parameter()])
    with pytest.raises(ValueError):
        fm.param_partials(0.0, x, None, F.earth_offset_parameters()[:1])
    with pytest.raises(ValueError):
        fm.param_partials(0.0, x, None, [F.gravity_parameter("C", 6, 0)])
    with pytest.raises(ValueError):
        fm.acceleration(0.0, x, {"C_6_0": 1e-9})
    with pytest.raises(ValueError):
        F.gravity_parameter("S", 3, 0)
    with pytest.raises(ValueError):
        F.gravity_parameter("C", 3, 4)
    with pytest.raises(ValueError):
        fm.illumination(0.0, x[:3])
    bad = F.Parameter("x", "nonsense")
    with pytest.raises(ValueError):
        fm.param_partials(0.0, x, None, [bad])


def test_acceleration_jacobian_consistency(truth_force, et0):
    x = RO.reference_states("s_elfo")[2]
    a = truth_force.acceleration(et0 + 1000.0, x)
    a2, G_, dadv = truth_force.jacobian(et0 + 1000.0, x)
    assert np.array_equal(a, a2) and G_.shape == (3, 3) and not dadv.any()
    assert np.allclose(G_, G_.T, rtol=1e-6, atol=1e-6 * np.abs(G_).max())    # gradient field plus symmetric terms
    # point-mass dominance: |a| ~ GM/r^2
    r = np.linalg.norm(x[:3])
    assert np.linalg.norm(a) == pytest.approx(K.GRGM1200A_GM_KM3_S2 / r**2, rel=2e-3)


def test_gravity_wiring_matches_direct_evaluation(truth_force, et0):
    """a_mci = R^T Q^T a_pa(Q R r) assembled by hand, with a rotation error theta."""
    fm = F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, n_max=12, use_earth=False,
                      use_sun=False, use_srp=False)
    x = RO.reference_states("s_elfo")[1]
    t = et0 + 5000.0
    th = np.array([2e-5, -3e-5, 1e-5])
    Rm = truth_force.rotation(t)
    Q = np.eye(3) - np.array([[0, -th[2], th[1]], [th[2], 0, -th[0]], [-th[1], th[0], 0]])
    f = truth_force.field
    a_pa = G.harmonic_acceleration(Q @ Rm @ x[:3], f.cbar, f.sbar, f.gm, f.r_ref, 12)
    ref = Rm.T @ Q.T @ a_pa
    got = fm.acceleration(t, x, {"pa_rot_x": th[0], "pa_rot_y": th[1], "pa_rot_z": th[2]})
    assert np.allclose(got, ref, rtol=1e-14, atol=0)
    # theta = 0 reproduces the nominal model exactly
    assert np.array_equal(fm.acceleration(t, x, {"pa_rot_x": 0.0}), fm.acceleration(t, x))
    # gm and coefficient offsets
    assert np.allclose(fm.acceleration(t, x, {"gm_moon": 1.0}) - fm.acceleration(t, x),
                       fm.acceleration(t, x) / f.gm, rtol=1e-6)


# ---------------------------------------------------------------------------------------------
# Right-hand-side partials against central finite differences
# ---------------------------------------------------------------------------------------------
def _fd5(f, h):
    """4th-order central difference of vector function f(s) at s = 0 with step h."""
    return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)


def _lit_states(fm, et0, n, seed, r_lo, r_hi):
    """Random states with r in [r_lo, r_hi] and full illumination (nu = 1)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        u = rng.normal(size=3)
        r = u / np.linalg.norm(u) * rng.uniform(r_lo, r_hi)
        t = et0 + rng.uniform(0.0, 10 * 86400.0)
        if fm.illumination(t, r) == 1.0:
            out.append((t, np.concatenate([r, rng.normal(size=3)])))
    return out


def test_rhs_gradient_vs_finite_difference(truth_force, et0):
    """d a / d r against 4th-order central differences, step 0.1 km (tolerance 1e-7 relative).

    Truncation ~(0.1 km / 200 km)^4 ~ 1e-13 for the degree-50 field, rounding ~1e-16 |a| / (h |G|)
    ~ 1e-11.
    """
    worst = 0.0
    for t, x in _lit_states(truth_force, et0, 8, 1, 1800.0, 9000.0):
        _, Gm, _ = truth_force.jacobian(t, x)
        Gfd = np.empty((3, 3))
        for k in range(3):
            d = np.zeros(6)
            d[k] = 1.0
            Gfd[:, k] = _fd5(lambda s: truth_force.acceleration(t, x + s * d), 0.1)
        worst = max(worst, np.linalg.norm(Gm - Gfd) / np.linalg.norm(Gfd))
    assert worst <= 1e-7


def test_rhs_parameter_partials_vs_finite_difference(truth_force, et0):
    """d a / d p for every parameter kind against central differences.

    Steps: srp_scale, gravity coefficients and gm_moon enter linearly, so step 1 is exact up to
    rounding (2-point). pa_rotation 1e-4 rad and earth_offset 100 km use the 4th-order stencil.
    The Sun offset is checked on a model with a negligible lunar GM so that rounding of the
    lunar term (about 1e-19 km/s^2) does not hide the tidal sensitivity (about 1e-18 km/s^2 per km);
    its step is 1e5 km with the 4th-order stencil. Tolerance 1e-7 relative.
    """
    fm = truth_force
    params = (
        [F.srp_scale_parameter(), F.gm_moon_parameter()]
        + [F.gravity_parameter(k, n, m) for k, n, m in
           [("C", 2, 0), ("C", 2, 2), ("S", 3, 1), ("C", 3, 3), ("C", 20, 0), ("S", 12, 5), ("C", 30, 11)]]
        + F.pa_rotation_parameters() + F.earth_offset_parameters()
    )
    worst = {}
    for t, x in _lit_states(fm, et0, 4, 2, 1800.0, 2200.0):       # low altitude: high degrees matter
        B = fm.param_partials(t, x, None, params)
        for j, p in enumerate(params):
            nom = p.nominal
            if p.kind in ("pa_rotation", "earth_offset"):
                h = 1e-4 if p.kind == "pa_rotation" else 100.0
                fd = _fd5(lambda s: fm.acceleration(t, x, {p.name: nom + s}), h)
            else:
                h = 1.0
                fd = (fm.acceleration(t, x, {p.name: nom + h}) - fm.acceleration(t, x, {p.name: nom - h})) / (2 * h)
            worst[p.name] = max(worst.get(p.name, 0.0), np.linalg.norm(B[:, j] - fd) / np.linalg.norm(fd))
    assert max(worst.values()) <= 1e-7, worst

    light = F.ForceModel(field=fm.field, rotation=fm.rotation, earth_position=fm.earth_position,
                         sun_position=fm.sun_position, n_max=2, gm_moon=1e-8)
    sun_p = F.sun_offset_parameters()
    for t, x in _lit_states(light, et0, 3, 3, 1800.0, 9000.0):
        B = light.param_partials(t, x, None, sun_p)
        for j, p in enumerate(sun_p):
            fd = _fd5(lambda s: light.acceleration(t, x, {p.name: s}), 1.0e5)
            assert np.linalg.norm(B[:, j] - fd) / np.linalg.norm(fd) <= 1e-7


def test_srp_gradient_alone(truth_force, et0):
    light = F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, earth_position=truth_force.earth_position,
                         sun_position=truth_force.sun_position, n_max=0, use_earth=False, use_sun=False,
                         gm_moon=1e-8)
    for t, x in _lit_states(light, et0, 3, 4, 2000.0, 9000.0):
        _, Gm, _ = light.jacobian(t, x)
        Gfd = np.empty((3, 3))
        for k in range(3):
            d = np.zeros(6)
            d[k] = 1.0
            Gfd[:, k] = _fd5(lambda s: light.acceleration(t, x + s * d), 100.0)
        assert np.linalg.norm(Gm - Gfd) <= 1e-7 * np.linalg.norm(Gfd) + 1e-14   # central gravity gm=1e-8: G ~ 1e-17
