"""Tests of the lunar solid tide (degree-2, elastic) in :mod:`lunar_odts.forces`.

1. the coefficient route against the gradient of the induced potential written with the addition
   theorem (independent formulas, no Legendre code shared with the library);
2. analytic partials of the tidal acceleration against central finite differences;
3. properties: switches, k2 = 0, mean removal.
"""

import math

import numpy as np
import pytest

from lunar_odts import constants as K
from lunar_odts import forces as F
from lunar_odts import gravity as G

R_REF = K.GRGM1200A_R_REF_KM


def _model(earth, sun, rotation=None, **kw):
    gf = G.GravityField.load(2)
    rot = rotation if rotation is not None else (lambda et: np.eye(3))
    return F.ForceModel(field=gf, rotation=rot, earth_position=lambda et: earth, sun_position=lambda et: sun,
                        n_max=2, use_srp=False, **kw)


def _unit(rng):
    u = rng.normal(size=3)
    return u / np.linalg.norm(u)


def _induced_acceleration(r, bodies, k2):
    """Gradient of dU = k2 sum_j (GM_j/r_j)(R/r_j)^2 (R/r)^3 P2(cos psi_j), written out by hand.

    With u = r_j/|r_j|: dU = k2 GM_j R^5/(2 |r_j|^3) [3 (r.u)^2 |r|^-5 - |r|^-3], so
    grad dU = k2 GM_j R^5/(2 |r_j|^3) [6 (r.u) u |r|^-5 - 15 (r.u)^2 |r|^-7 r + 3 |r|^-5 r].
    """
    rn = np.linalg.norm(r)
    a = np.zeros(3)
    for rb, gmb in bodies:
        d = np.linalg.norm(rb)
        u = rb / d
        ru = r @ u
        a += k2 * gmb * R_REF**5 / (2.0 * d**3) * (6.0 * ru * u / rn**5 - 15.0 * ru**2 * r / rn**7 + 3.0 * r / rn**5)
    return a


def _potential(r, bodies, k2):
    out = 0.0
    for rb, gmb in bodies:
        d = np.linalg.norm(rb)
        c = (r @ rb) / (np.linalg.norm(r) * d)
        out += k2 * gmb / d * (R_REF / d) ** 2 * (R_REF / np.linalg.norm(r)) ** 3 * 0.5 * (3 * c * c - 1)
    return out


def test_hand_gradient_is_the_gradient_of_the_potential():
    """The test's own formula against a finite difference of its potential (guards the test)."""
    rng = np.random.default_rng(0)
    r = _unit(rng) * 3000.0
    bodies = [(_unit(rng) * 3.8e5, K.GM_EARTH), (_unit(rng) * 1.5e8, K.GM_SUN)]
    h = 1.0
    fd = np.array([(8 * (_potential(r + h * e, bodies, 0.02) - _potential(r - h * e, bodies, 0.02))
                    - (_potential(r + 2 * h * e, bodies, 0.02) - _potential(r - 2 * h * e, bodies, 0.02))) / (12 * h)
                   for e in np.eye(3)])
    assert np.allclose(fd, _induced_acceleration(r, bodies, 0.02), rtol=1e-8, atol=0)


def test_tide_against_addition_theorem(capsys):
    """Coefficient route vs the analytic gradient of dU, 200 random points and body directions.

    r in [1750, 20000] km; Earth at 3.56e5 to 4.07e5 km, Sun at 1.47e8 to 1.52e8 km, random
    directions; the field is the identity rotation (body-fixed = inertial). Tolerance 1e-12
    relative to |a_tide|: both routes are closed-form, so rounding only (about 1e-15).
    """
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(200):
        r = _unit(rng) * rng.uniform(1750.0, 20000.0)
        earth = _unit(rng) * rng.uniform(3.56e5, 4.07e5)
        sun = _unit(rng) * rng.uniform(1.47e8, 1.52e8)
        fm = _model(earth, sun)
        got = fm.tide_acceleration(0.0, np.concatenate([r, [0, 0, 0]]))
        ref = _induced_acceleration(r, [(earth, K.GM_EARTH), (sun, K.GM_SUN)], K.K2_MOON)
        worst = max(worst, np.linalg.norm(got - ref) / np.linalg.norm(ref))
    with capsys.disabled():
        print(f"\ntide: coefficient route vs addition theorem, worst relative difference {worst:.2e}")
    assert worst <= 1e-12


def test_tide_sums_into_the_total_acceleration():
    rng = np.random.default_rng(5)
    earth, sun = _unit(rng) * 3.8e5, _unit(rng) * 1.5e8
    on, off = _model(earth, sun), _model(earth, sun, use_tide=False)
    x = np.concatenate([_unit(rng) * 2500.0, [0.0, 1.0, 0.0]])
    assert np.allclose(on.acceleration(0.0, x) - off.acceleration(0.0, x), on.tide_acceleration(0.0, x),
                       rtol=0, atol=1e-18)
    assert not off.tide_acceleration(0.0, x).any()


def test_k2_zero_and_switches():
    rng = np.random.default_rng(6)
    earth, sun = _unit(rng) * 3.8e5, _unit(rng) * 1.5e8
    x = np.concatenate([_unit(rng) * 2500.0, [0.0, 1.0, 0.0]])
    off = _model(earth, sun, use_tide=False)
    assert np.array_equal(_model(earth, sun, k2=0.0).acceleration(0.0, x), off.acceleration(0.0, x))
    # the Sun's part is its own switch
    e_only = _model(earth, sun, use_sun=False).tide_acceleration(0.0, x)
    both = _model(earth, sun).tide_acceleration(0.0, x)
    sun_part = _induced_acceleration(x[:3], [(sun, K.GM_SUN)], K.K2_MOON)
    assert np.allclose(both - e_only, sun_part, rtol=1e-11, atol=0)
    # the parameter is an offset of k2
    m = _model(earth, sun)
    assert np.allclose(m.tide_acceleration(0.0, x, {"k2": 0.01}), m.tide_acceleration(0.0, x) * (K.K2_MOON + 0.01) / K.K2_MOON,
                       rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        off.param_partials(0.0, x, None, [F.k2_parameter()])


def test_tide_independent_of_lunar_gm_parameter():
    rng = np.random.default_rng(7)
    earth, sun = _unit(rng) * 3.8e5, _unit(rng) * 1.5e8
    x = np.concatenate([_unit(rng) * 2500.0, [0.0, 1.0, 0.0]])
    m = _model(earth, sun)
    assert np.array_equal(m.tide_acceleration(0.0, x), m.tide_acceleration(0.0, x, {"gm_moon": 5.0}))
    on, off = m, _model(earth, sun, use_tide=False)
    d_on = on.acceleration(0.0, x, {"gm_moon": 5.0}) - on.acceleration(0.0, x)
    d_off = off.acceleration(0.0, x, {"gm_moon": 5.0}) - off.acceleration(0.0, x)
    assert np.allclose(d_on, d_off, rtol=0, atol=1e-18)


# ---------------------------------------------------------------------------------------------
# partials
# ---------------------------------------------------------------------------------------------
def _fd5(f, h):
    return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)


@pytest.fixture(scope="module")
def pair(truth_force):
    """Truth model (tide on) and the same model with the tide off."""
    off = F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, earth_position=truth_force.earth_position,
                       sun_position=truth_force.sun_position, n_max=truth_force.n_max, use_tide=False)
    return truth_force, off


def _states(fm, et0, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        r = _unit(rng) * rng.uniform(1800.0, 12000.0)
        t = et0 + rng.uniform(0.0, 10 * 86400.0)
        if fm.illumination(t, r) == 1.0:
            out.append((t, np.concatenate([r, rng.normal(size=3)])))
    return out


def _tide_partial_errors(on, off, t, x, base, params):
    """Relative errors of the tidal part of d a / d p (on minus off) against central differences of the
    tidal acceleration alone. For the rotation angles the tidal partial is zero to first order (the
    evaluation point and the body direction rotate together), so the error is scaled by |a_tide|."""
    B = on.param_partials(t, x, base, params) - off.param_partials(t, x, base, params)
    a_tide = np.linalg.norm(on.tide_acceleration(t, x, base))
    out = {}
    for j, p in enumerate(params):
        h = {"pa_rotation": 1e-4, "earth_offset": 100.0, "sun_offset": 3.0e5}[p.kind]
        v0 = base.get(p.name, 0.0)
        fd = _fd5(lambda s: on.tide_acceleration(t, x, {**base, p.name: v0 + s}), h)
        scale = a_tide if p.kind == "pa_rotation" else np.linalg.norm(fd)
        out[p.name] = np.linalg.norm(B[:, j] - fd) / scale
    return out


def test_tide_partials_vs_finite_differences(pair, et0, capsys):
    """Tidal part of d a / d p against central differences, tolerance 1e-7 relative.

    The tidal part is the partial with the tide on minus the partial with it off, compared with
    central differences of the tidal acceleration alone (``tide_acceleration``). Steps: pa_rot 1e-4
    rad, Earth offset 100 km, Sun offset 3e5 km, all 4th-order stencil; k2 (linear) is compared
    against the 2-point difference of the total acceleration with offset +-1 and G with a 4th-order
    stencil of step 0.1 km. Rounding in the on/off difference is about 1e-9 relative.
    """
    on, off = pair
    params = F.pa_rotation_parameters() + F.earth_offset_parameters() + F.sun_offset_parameters()
    worst = {}
    for t, x in _states(on, et0, 12, 21):
        for k, v in _tide_partial_errors(on, off, t, x, {}, params).items():
            worst[k] = max(worst.get(k, 0.0), v)
        fd = (on.acceleration(t, x, {"k2": 1.0}) - on.acceleration(t, x, {"k2": -1.0})) / 2.0
        b = on.param_partials(t, x, None, [F.k2_parameter()])[:, 0]
        worst["k2"] = max(worst.get("k2", 0.0), np.linalg.norm(b - fd) / np.linalg.norm(fd))
        Gd = on.jacobian(t, x)[1] - off.jacobian(t, x)[1]
        Gfd = np.empty((3, 3))
        for k in range(3):
            d = np.zeros(6)
            d[k] = 1.0
            Gfd[:, k] = _fd5(lambda s: on.tide_acceleration(t, x + s * d), 0.1)
        worst["G"] = max(worst.get("G", 0.0), np.linalg.norm(Gd - Gfd) / np.linalg.norm(Gfd))
    with capsys.disabled():
        print("\ntide partials vs FD: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    assert max(worst.values()) <= 1e-7, worst


def test_tide_partials_away_from_nominal(pair, et0):
    """The same comparison with theta, Earth and Sun offsets and a k2 offset all non-zero."""
    on, off = pair
    base = {"pa_rot_x": 3e-5, "pa_rot_y": -2e-5, "pa_rot_z": 4e-5, "earth_off_x": 30.0, "sun_off_z": 2e5, "k2": 0.003}
    params = F.pa_rotation_parameters() + F.earth_offset_parameters() + F.sun_offset_parameters()
    worst = {}
    for t, x in _states(on, et0, 6, 23):
        for k, v in _tide_partial_errors(on, off, t, x, base, params).items():
            worst[k] = max(worst.get(k, 0.0), v)
    assert max(worst.values()) <= 1e-7, worst


# ---------------------------------------------------------------------------------------------
# mean removal
# ---------------------------------------------------------------------------------------------
def test_mean_removed_requires_window(truth_force):
    with pytest.raises(ValueError):
        F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, earth_position=truth_force.earth_position,
                     sun_position=truth_force.sun_position, n_max=2, tide_mean_removed=True)
    with pytest.raises(ValueError):
        F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, earth_position=truth_force.earth_position,
                     sun_position=truth_force.sun_position, n_max=2, tide_mean_removed=True, use_tide=False,
                     tide_mean_window=(0.0, 1.0))
    with pytest.raises(ValueError):
        F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, earth_position=truth_force.earth_position,
                     sun_position=truth_force.sun_position, n_max=2, tide_mean_removed=True,
                     tide_mean_window=(5.0, 1.0))


def test_mean_removed_has_zero_time_mean_and_partials(truth_force, et0, capsys):
    """With the mean removed, the body-fixed tidal acceleration at a fixed body-fixed point averages to
    zero over the window (same sampling as the mean), and the partials still match differences."""
    w = (et0, et0 + 14.0 * 86400.0)
    fm = F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, earth_position=truth_force.earth_position,
                      sun_position=truth_force.sun_position, n_max=2, tide_mean_removed=True, tide_mean_window=w)
    plain = F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, earth_position=truth_force.earth_position,
                         sun_position=truth_force.sun_position, n_max=2)
    x_pa = np.array([2500.0, 800.0, -1500.0])
    n = int(round((w[1] - w[0]) / fm.tide_mean_step))
    ets = w[0] + (w[1] - w[0]) * (np.arange(n) + 0.5) / n
    acc = np.zeros(3)
    acc_plain = np.zeros(3)
    for t in ets:
        Rm = truth_force.rotation(t)
        x = np.concatenate([Rm.T @ x_pa, np.zeros(3)])
        acc += Rm @ fm.tide_acceleration(t, x) / n
        acc_plain += Rm @ plain.tide_acceleration(t, x) / n
    with capsys.disabled():
        print(f"\nmean tide at a fixed body-fixed point: plain {np.linalg.norm(acc_plain):.3e} km/s^2, mean removed "
              f"{np.linalg.norm(acc):.3e}")
    assert np.linalg.norm(acc) <= 1e-12 * np.linalg.norm(acc_plain)
    # derivative check at one state
    t = et0 + 5 * 86400.0
    x = np.concatenate([_unit(np.random.default_rng(1)) * 2800.0, [0, 1, 0]])
    p = F.earth_offset_parameters()[0]
    fd = _fd5(lambda s: fm.tide_acceleration(t, x, {p.name: s}), 100.0)
    off = F.ForceModel(field=truth_force.field, rotation=truth_force.rotation, earth_position=truth_force.earth_position,
                       sun_position=truth_force.sun_position, n_max=2, use_tide=False)
    b = fm.param_partials(t, x, None, [p])[:, 0] - off.param_partials(t, x, None, [p])[:, 0]
    assert np.linalg.norm(b - fd) / np.linalg.norm(fd) <= 1e-7


@pytest.mark.parametrize("n_max", [0, 1])
def test_tide_with_a_model_below_degree_two(n_max):
    """The tide does not depend on the field degree: with n_max < 2 it is evaluated on its own."""
    rng = np.random.default_rng(9)
    earth, sun = _unit(rng) * 3.8e5, _unit(rng) * 1.5e8
    gf = G.GravityField.load(2)
    kw = dict(field=gf, rotation=lambda et: np.eye(3), earth_position=lambda et: earth, sun_position=lambda et: sun,
              n_max=n_max, use_srp=False)
    on, off = F.ForceModel(**kw), F.ForceModel(**kw, use_tide=False)
    full = _model(earth, sun)
    x = np.concatenate([_unit(rng) * 2600.0, [0.0, 1.0, 0.0]])
    assert np.allclose(on.acceleration(0.0, x) - off.acceleration(0.0, x), full.tide_acceleration(0.0, x), rtol=0, atol=1e-18)
    Gd = on.jacobian(0.0, x)[1] - off.jacobian(0.0, x)[1]
    Gf = full.jacobian(0.0, x)[1] - _model(earth, sun, use_tide=False).jacobian(0.0, x)[1]
    assert np.allclose(Gd, Gf, rtol=0, atol=1e-21)
    assert np.allclose(on.param_partials(0.0, x, None, [F.k2_parameter()])[:, 0],
                       full.param_partials(0.0, x, None, [F.k2_parameter()])[:, 0], rtol=1e-12, atol=0)
    pe = F.earth_offset_parameters()
    diff = on.param_partials(0.0, x, None, pe) - off.param_partials(0.0, x, None, pe)
    diff_full = full.param_partials(0.0, x, None, pe) - _model(earth, sun, use_tide=False).param_partials(0.0, x, None, pe)
    assert np.allclose(diff, diff_full, rtol=1e-6, atol=1e-20)


# ---------------------------------------------------------------------------------------------
# Tide system of the static field (docs/models.md, "Tide system")
# ---------------------------------------------------------------------------------------------
# Unnormalised degree-2 coefficients of the two GRAIL Primary Mission solutions, tide-removed and
# permanent (Williams et al. 2014, Table 4), [1e-6]: (GL0660B, GRGM660PRIM).
_J2_TR, _J2_P = (203.21572, 203.22040), (203.30517, 203.31028)
_C22_TR, _C22_P = (22.38184, 22.38000), (22.42635, 22.42600)


def test_static_field_is_tide_free(field100):
    # J2 = -sqrt(5) Cbar20 and C22 = sqrt(10/24) Cbar22 of GRGM1200A lie with the tide-removed values:
    # within 0.01e-6 of them, at least 0.07e-6 (J2) and 0.03e-6 (C22) from the permanent ones.
    j2 = -math.sqrt(5.0) * field100.cbar[2, 0] * 1e6
    c22 = math.sqrt(10.0 / 24.0) * field100.cbar[2, 2] * 1e6
    assert max(abs(j2 - v) for v in _J2_TR) < 0.01 and min(abs(j2 - v) for v in _J2_P) > 0.07
    assert max(abs(c22 - v) for v in _C22_TR) < 0.01 and min(abs(c22 - v) for v in _C22_P) > 0.03


def test_mean_tide_reproduces_the_published_permanent_tide(et0, field100):
    # k2 times the 27.3-day mean of the unit tidal coefficients (Earth and Sun) against Table 4's permanent minus
    # tide-removed differences: dJ2 0.0894-0.0899e-6, dC22 0.0445-0.0460e-6 (the spread of the two solutions,
    # which use slightly different k2; allow 2% beyond it).
    fm = F.ForceModel.from_spice(et0, et0 + 28 * 86400.0, n_max=20, field=field100.truncated(20),
                                 tide_mean_removed=True, tide_mean_window=(et0, et0 + 27.3 * 86400.0))
    dj2 = -math.sqrt(5.0) * fm.k2 * fm._tide_mean_c[0] * 1e6
    dc22 = math.sqrt(10.0 / 24.0) * fm.k2 * fm._tide_mean_c[2] * 1e6
    assert 0.0894 * 0.98 < dj2 < 0.0899 * 1.02, dj2
    assert 0.0445 * 0.98 < dc22 < 0.0460 * 1.02, dc22
