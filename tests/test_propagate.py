"""Tests for lunar_odts.propagate: energy, trajectory comparison, STM and sensitivity checks.

1. two-body energy; 3. trajectory against lunarnav with the same model; 4. state transition
matrix against central finite differences (full truth model); 5. parameter sensitivities against
finite differences. 14-day versions are marked ``slow``; 2-day versions with the same tolerances
run in the fast suite.
"""

import time

import numpy as np
import pytest

from lunar_odts import forces as F
from lunar_odts import gravity as G
from lunar_odts import propagate as P
from lunar_odts import reference_orbits as RO

DAY = 86400.0
# Finite-difference runs use this solver tolerance (scipy's lower limit is 100 eps = 2.2e-14).
FD_RTOL = 1e-13
# Steps of the finite differences (see the docstrings of the tests).
STEP_POS_KM = 1e-3
STEP_VEL_KM_S = 1e-6
TOL_REL = 1e-6


def _states(design):
    return RO.reference_states(design)


# ---------------------------------------------------------------------------------------------
# 1. two-body energy
# ---------------------------------------------------------------------------------------------
def test_two_body_energy_14_days(et0, capsys):
    """Central term only, S-ELFO satellite 1, 14 days: max |dE/E| <= 1e-11.

    The solver tolerance is rtol = 1e-13 (the default 1e-12 gives 2.6e-11, measured): with 14
    revolutions on an e = 0.65 orbit the local error of 1e-12 accumulates to a few 1e-11.
    """
    gf = G.GravityField.load(1)
    fm = F.ForceModel(field=gf, rotation=lambda et: np.eye(3), n_max=0, use_earth=False, use_sun=False,
                      use_srp=False)
    x0 = _states("s_elfo")[0]
    t = et0 + np.linspace(0.0, 14 * DAY, 1401)[1:]
    res = P.propagate(x0, et0, t, fm, rtol=1e-13)

    def energy(s):
        return 0.5 * np.sum(s[..., 3:] ** 2, axis=-1) - gf.gm / np.linalg.norm(s[..., :3], axis=-1)

    e0 = energy(x0)
    worst = np.max(np.abs(energy(res.states) / e0 - 1.0))
    with capsys.disabled():
        print(f"\ntwo-body energy: max |dE/E| over 14 days = {worst:.3e} (rtol 1e-13)")
    assert worst <= 1e-11


# ---------------------------------------------------------------------------------------------
# basic behaviour of propagate
# ---------------------------------------------------------------------------------------------
def test_propagate_shapes_and_initial_values(truth_force, et0):
    x0 = _states("s_elfo")[2]
    sens = [F.srp_scale_parameter(), F.gravity_parameter("C", 2, 0)]
    t = et0 + np.array([0.0, 600.0, 1800.0])
    res = P.propagate(x0, et0, t, truth_force, stm=True, sensitivities=sens)
    assert res.states.shape == (3, 6) and res.phi.shape == (3, 6, 6) and res.sens.shape == (3, 6, 2)
    assert np.array_equal(res.states[0], x0) and np.array_equal(res.phi[0], np.eye(6))
    assert not res.sens[0].any() and res.n_rhs > 0
    plain = P.propagate(x0, et0, t, truth_force)
    assert plain.phi is None and plain.sens is None
    # the augmented system does not change the state beyond the tolerance of the step control
    assert np.max(np.abs(plain.states - res.states)) < 1e-7
    # a scalar epoch is accepted
    assert P.propagate(x0, et0, et0 + 600.0, truth_force).states.shape == (1, 6)


def test_stm_has_unit_determinant(truth_force, et0):
    """Liouville: d a / d v = 0, so the flow is volume preserving and det(Phi) = 1."""
    x0 = _states("s_elfo")[2]
    res = P.propagate(x0, et0, et0 + np.array([DAY, 2 * DAY]), truth_force, stm=True)
    assert np.allclose(np.linalg.det(res.phi), 1.0, rtol=0, atol=1e-8)


def test_propagate_input_validation(truth_force, et0):
    x0 = _states("s_elfo")[0]
    with pytest.raises(ValueError):
        P.propagate(x0[:5], et0, [et0 + 10.0], truth_force)
    with pytest.raises(ValueError):
        P.propagate(x0, et0, [et0 + 20.0, et0 + 10.0], truth_force)
    with pytest.raises(ValueError):
        P.propagate(x0, et0, [et0 - 10.0], truth_force)


def test_integration_failure_raises(truth_force, et0, monkeypatch):
    class Failed:
        success = False
        message = "forced failure"

    monkeypatch.setattr(P, "solve_ivp", lambda *a, **k: Failed())
    with pytest.raises(RuntimeError, match="forced failure"):
        P.propagate(_states("s_elfo")[0], et0, [et0 + 10.0], truth_force)


def test_default_atol_layout():
    sens = [F.srp_scale_parameter(), F.sun_offset_parameters()[0]]
    a = P.default_atol(True, sens)
    assert a.shape == (6 + 36 + 12,)
    assert np.all(a > 0)
    assert P.default_atol(False, []).shape == (6,)


# ---------------------------------------------------------------------------------------------
# 3. trajectory against lunar-gnss-sim with the same model
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("days", [2, pytest.param(14, marks=pytest.mark.slow)])
@pytest.mark.parametrize("design", ["s_elfo", "clfo"])
def test_trajectory_against_lunarnav(et0, field100, days, design, capsys):
    """Same model in both codes (lunarnav's analytic ephemerides, IAU rotation, degree 3, its GM
    values, SRP and solid tide off: lunarnav has none), rtol 1e-12; max position difference <= 1 m."""
    from lunarnav import constants as LC
    from lunarnav import frames as LF
    from lunarnav.ephemeris import Ephemeris
    from lunarnav.propagate import ForceModel as LForce
    from lunarnav.propagate import propagate as l_propagate

    jd0 = RO.jd_from_et(et0)
    eph = Ephemeris(jd0, days + 1.0)
    fm = F.ForceModel(
        field=field100.truncated(3), rotation=lambda et: LF.R_icrf_to_pa(jd0 + (et - et0) / DAY),
        earth_position=lambda et: eph.earth_wrt_moon(et - et0), sun_position=lambda et: eph.sun_wrt_moon(et - et0),
        n_max=3, use_srp=False, use_tide=False, gm_earth=LC.GM_EARTH, gm_sun=LC.GM_SUN,
    )
    x0 = _states(design)[0]
    te = np.arange(1, days + 1) * DAY / 2.0 if days == 2 else np.arange(1, days + 1) * DAY
    ours = P.propagate(x0, et0, et0 + te, fm, rtol=1e-12).states
    theirs = l_propagate(x0[:3], x0[3:], jd0, te, LForce(n_max=3, earth=True, sun=True), eph,
                         rtol=1e-12, atol=1e-12)
    diff_m = np.max(np.linalg.norm(ours[:, :3] - theirs[:, :3], axis=1)) * 1e3
    with capsys.disabled():
        print(f"\n{design} {days} d vs lunarnav: max position difference {diff_m:.3e} m")
    assert diff_m <= 1.0


# ---------------------------------------------------------------------------------------------
# 4 and 5. STM and sensitivities against finite differences (full truth model)
# ---------------------------------------------------------------------------------------------
def _assert_sunlit(force, x0, et0, days):
    """Assert nu = 1 on the nominal trajectory, sampled every 60 s (a shadow passage lasts minutes)."""
    t = et0 + np.arange(0.0, days * DAY + 1.0, 60.0)
    res = P.propagate(x0, et0, t, force)
    nu = np.array([force.illumination(tt, s[:3]) for tt, s in zip(t, res.states)])
    assert nu.min() == 1.0, "the arc must have no shadow (nu = 1 throughout)"


@pytest.fixture(scope="module")
def arc_state():
    """S-ELFO satellite 3 (index 2). Satellites 1, 2 and 4 of the six enter the Moon's shadow
    within 14 days; satellites 3, 5 and 6 do not (checked per test for the arc length used)."""
    return _states("s_elfo")[2]


def _stm_fd_errors(force, x0, et0, days, fixed_step=False):
    te = np.array([et0 + days * DAY])
    res = P.propagate(x0, et0, te, force, stm=True)
    phi = res.phi[-1]
    steps = [STEP_POS_KM if j < 3 else STEP_VEL_KM_S for j in range(6)]
    if fixed_step:
        import os
        from concurrent.futures import ProcessPoolExecutor

        jobs = []
        for j in range(6):
            for s in (1, -1):
                d = np.zeros(6)
                d[j] = s * steps[j]
                jobs.append(d)
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1), initializer=_init_worker,
                                 initargs=(force, x0, et0, days)) as ex:
            ends = list(ex.map(_fixed_step_state_run, jobs))
    out = []
    for j in range(6):
        h = steps[j]
        if fixed_step:
            plus, minus = ends[2 * j], ends[2 * j + 1]
        else:
            d = np.zeros(6)
            d[j] = h
            plus = P.propagate(x0 + d, et0, te, force, rtol=FD_RTOL).states[-1]
            minus = P.propagate(x0 - d, et0, te, force, rtol=FD_RTOL).states[-1]
        fd = (plus - minus) / (2 * h)
        out.append((np.linalg.norm(phi[:, j] - fd) / np.linalg.norm(fd),
                    np.linalg.norm(phi[3:, j] - fd[3:]) / np.linalg.norm(fd[3:])))
    return np.array(out)


@pytest.mark.parametrize("days", [2, pytest.param(14, marks=pytest.mark.slow)])
def test_stm_against_finite_differences(truth_force, et0, arc_state, days, capsys):
    """Per-column relative error of Phi against central differences, <= 1e-6.

    Full truth model (degree 50, Earth, Sun, SRP), S-ELFO satellite 3, no shadow on the arc. Steps
    1e-3 km for the position columns and 1e-6 km/s for the velocity columns. The 2-day FD runs use
    the adaptive solver at rtol 1e-13; the 14-day runs use the fixed 200 s step sequence of the
    14-day sensitivity test, because adaptive step selection adds about 3e-7 km of noise after
    14 days (column y: 1.4e-6 with adaptive references at h = 1e-3 km, 1.1e-8 at h = 1e-2 km,
    measured). The error is measured on the 6-vector (position and velocity rows) and on the
    velocity rows alone.
    """
    _assert_sunlit(truth_force, arc_state, et0, days)
    t0 = time.time()
    err = _stm_fd_errors(truth_force, arc_state, et0, days, fixed_step=days > 2)
    with capsys.disabled():
        print(f"\nSTM vs FD, {days} d: columns (6-vector) {np.array2string(err[:, 0], precision=2)}; "
              f"velocity rows {np.array2string(err[:, 1], precision=2)}; {time.time() - t0:.0f} s")
    assert err.max() <= TOL_REL


SENS_FULL = (
    [F.srp_scale_parameter(), F.gravity_parameter("C", 2, 0), F.gravity_parameter("C", 2, 2),
     F.gravity_parameter("S", 3, 1), F.gravity_parameter("C", 20, 7)]
    + F.pa_rotation_parameters() + F.earth_offset_parameters() + F.sun_offset_parameters()
    + [F.k2_parameter()]
)
# Finite-difference steps per kind (chosen from scans at 2 and 14 days, not tuned per test case).
# The SRP scale and the gravity coefficients enter the acceleration linearly; the degree-20 term
# needs a large step (0.1, a coefficient 1e8 times its true size) so that its response, 0.06 km
# after 14 days, exceeds the reference noise. The rotation and the Sun offset use a 4th-order
# stencil (truncation below 1e-8 at these steps), the Earth offset a 2-point one.
STEPS = {"srp_scale": 1.0, "gravity_C": 1e-5, "gravity_S": 1e-5, "pa_rotation": 3e-4,
         "earth_offset": 10.0, "sun_offset": 1e5, "k2": 1.0}
STEPS_NAME = {"C_20_7": 1e-2}
FOURTH_ORDER = {"pa_rotation", "sun_offset"}
# 14-day references: fixed step sequence (see below) and these steps.
STEPS_14D = {"srp_scale": 1.0, "gravity_C": 1e-5, "gravity_S": 1e-5, "pa_rotation": 1e-3,
             "earth_offset": 100.0, "sun_offset": 3e5, "k2": 1.0}
STEPS_NAME_14D = {"C_20_7": 0.1}
FIXED_STEP_S = 200.0


def _fd_stencil(run, p, h):
    if p.kind in FOURTH_ORDER:
        return (8 * (run(p.nominal + h) - run(p.nominal - h)) - (run(p.nominal + 2 * h) - run(p.nominal - 2 * h))) / (12 * h)
    return (run(p.nominal + h) - run(p.nominal - h)) / (2 * h)


def _sens_fd_error(force, x0, et0, days, p, S_col):
    te = np.array([et0 + days * DAY])
    h = STEPS_NAME.get(p.name, STEPS[p.kind])

    def run(v):
        return P.propagate(x0, et0, te, force, params={p.name: v}, rtol=FD_RTOL).states[-1]

    fd = _fd_stencil(run, p, h)
    return np.linalg.norm(S_col - fd) / np.linalg.norm(fd)


def _sens_test(truth_force, et0, x0, days, params, capsys):
    te = np.array([et0 + days * DAY])
    t0 = time.time()
    res = P.propagate(x0, et0, te, truth_force, stm=True, sensitivities=params)
    t_aug = time.time() - t0
    errs = {p.name: _sens_fd_error(truth_force, x0, et0, days, p, res.sens[-1][:, k]) for k, p in enumerate(params)}
    with capsys.disabled():
        print(f"\nsensitivities vs FD, {days} d ({t_aug:.1f} s augmented run): "
              + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))
    assert max(errs.values()) <= TOL_REL, errs


# Worker state for the parallel fixed-step finite-difference runs.
_WORKER = {}


def _init_worker(force, x0, et0, days):
    _WORKER.update(force=force, x0=x0, et0=et0, days=days)


def _fixed_step_run(args):
    name, value = args
    w = _WORKER
    return P.propagate(w["x0"], w["et0"], np.array([w["et0"] + w["days"] * DAY]), w["force"],
                       params={name: value}, rtol=1e3, atol=1e3, first_step=FIXED_STEP_S,
                       max_step=FIXED_STEP_S).states[-1]


def _fixed_step_state_run(dx):
    w = _WORKER
    return P.propagate(w["x0"] + dx, w["et0"], np.array([w["et0"] + w["days"] * DAY]), w["force"],
                       rtol=1e3, atol=1e3, first_step=FIXED_STEP_S, max_step=FIXED_STEP_S).states[-1]


def _sens_test_fixed_step(truth_force, et0, x0, days, params, capsys):
    """Sensitivities against finite differences whose runs all use the same step sequence.

    Adaptive step selection at rtol = 1e-13 adds noise of about 3e-7 km after 14 days to every
    run (measured: states at rtol 1e-13 and 5e-14 differ by that much), which is larger than the
    response of the weaker parameters to any step small enough to stay linear. The reference
    runs therefore use DOP853 with a fixed 200 s step (first_step = max_step, tolerances so loose
    that no step is rejected or shortened): the truncation error is then a smooth function of
    the parameter and cancels in the difference. 200 s resolves the perilune passage (angular rate
    8e-4 rad/s, 0.16 rad per step); 400 s and 600 s were too coarse for the degree-20 term.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor

    te = np.array([et0 + days * DAY])
    t0 = time.time()
    res = P.propagate(x0, et0, te, truth_force, stm=True, sensitivities=params)
    t_aug = time.time() - t0
    jobs = []
    for p in params:
        h = STEPS_NAME_14D.get(p.name, STEPS_14D[p.kind])
        mult = (1, 2) if p.kind in FOURTH_ORDER else (1,)
        jobs += [(p.name, p.nominal + s * m * h) for m in mult for s in (1, -1)]
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1), initializer=_init_worker,
                             initargs=(truth_force, x0, et0, days)) as ex:
        out = dict(zip(jobs, ex.map(_fixed_step_run, jobs)))
    t_fd = time.time() - t1
    errs = {}
    for k, p in enumerate(params):
        h = STEPS_NAME_14D.get(p.name, STEPS_14D[p.kind])
        fd = _fd_stencil(lambda v: out[(p.name, v)], p, h)
        errs[p.name] = np.linalg.norm(res.sens[-1][:, k] - fd) / np.linalg.norm(fd)
    with capsys.disabled():
        print(f"\nsensitivities vs fixed-step FD, {days} d ({t_aug:.1f} s augmented run, {len(jobs)} FD runs in "
              f"{t_fd:.0f} s): " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))
    assert max(errs.values()) <= TOL_REL, errs


def test_sensitivities_against_finite_differences_2d_subset(truth_force, et0, arc_state, capsys):
    """Fast subset at 2 days (one parameter of each kind plus a weak degree-20 term), tolerance 1e-6."""
    subset = [p for p in SENS_FULL if p.name in ("srp_scale", "C_2_0", "C_20_7", "pa_rot_x", "earth_off_x", "sun_off_x", "k2")]
    _assert_sunlit(truth_force, arc_state, et0, 2)
    _sens_test(truth_force, et0, arc_state, 2, subset, capsys)


@pytest.mark.slow
def test_sensitivities_against_finite_differences_full_2d(truth_force, et0, arc_state, capsys):
    """Fourteen parameters (k2, srp_scale, C20, C22, S31, one degree-20 term, pa_rotation (3),
    earth_offset (3), sun_offset (3)) at 2 days with adaptive finite-difference runs; tolerance 1e-6."""
    _assert_sunlit(truth_force, arc_state, et0, 2)
    _sens_test(truth_force, et0, arc_state, 2, SENS_FULL, capsys)


@pytest.mark.slow
def test_sensitivities_against_finite_differences_full_14d(truth_force, et0, arc_state, capsys):
    """The same fourteen parameters over 14 days, fixed-step finite-difference references; tolerance 1e-6."""
    _assert_sunlit(truth_force, arc_state, et0, 14)
    _sens_test_fixed_step(truth_force, et0, arc_state, 14, SENS_FULL, capsys)


# ---------------------------------------------------------------------------------------------
# eclipse effect on the STM (d nu / d r = 0 is an approximation)
# ---------------------------------------------------------------------------------------------
def test_stm_across_a_penumbra_reports_error(truth_force, et0, capsys):
    """CLFO satellite 1 crosses the Moon's penumbra at 0.23 d; the STM column error against
    finite differences over 0.4 d quantifies the neglect of d nu / d r. Asserts only finiteness
    (and that the arc does contain partial illumination)."""
    x0 = _states("clfo")[0]
    days = 0.4
    t = et0 + np.arange(0.0, days * DAY + 1.0, 10.0)
    res = P.propagate(x0, et0, t, truth_force)
    nu = np.array([truth_force.illumination(tt, s[:3]) for tt, s in zip(t, res.states)])
    assert np.any((nu > 0.0) & (nu < 1.0))
    err = _stm_fd_errors(truth_force, x0, et0, days)
    with capsys.disabled():
        print(f"\nSTM across shadow (CLFO sat 1, {days} d; {int((nu < 1).sum())} of {len(nu)} samples shadowed, "
              f"{int(((nu > 0) & (nu < 1)).sum())} in penumbra): column errors "
              f"{np.array2string(err[:, 0], precision=2)}")
    assert np.all(np.isfinite(err))
