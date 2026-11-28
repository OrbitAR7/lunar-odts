"""Orbit-determination problem assembly: re-anchored step quantities against direct propagations,
the square-root filter against the covariance form on a small orbit problem, the datum defect of
crosslink time transfer, and the consider-group factories."""

import time

import numpy as np
import pytest

from lunar_odts import clocks as C
from lunar_odts import consider as CG
from lunar_odts import estimator as E
from lunar_odts import measurements as M
from lunar_odts import odts as O
from lunar_odts import parameters as par
from lunar_odts import reference_orbits as ro

DAY = 86400.0
# Satellite of the small orbit problem: S-ELFO satellite 2 is tracked by DSS-25 (113 epochs of the first
# two hours) and by the lunar south-pole station (121 epochs).
SAT_INDEX = 1
SIGMA_ORBIT = (0.01, 0.01, 0.01, 1e-6, 1e-6, 1e-6)       # 10 m and 1 mm/s


def _force(et0, field100, n_max, days, field_degree=None):
    from lunar_odts.forces import ForceModel

    return ForceModel.from_spice(et0, et0 + days * DAY, n_max=n_max,
                                 field=field100.truncated(n_max if field_degree is None else field_degree))


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# ---------------------------------------------------------------------------------------------
# Small orbit problem: degree-8 filter model, A1 + A4, two hours
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def force8(et0, field100):
    return _force(et0, field100, 8, 3)


@pytest.fixture(scope="module")
def small_problem(et0, force8, meas_ctx):
    """One satellite, 2 h, A1 + A4. Estimated: orbit and the SRP scale (prior 0.1, a test value). Considered:
    k2 (0.01), lunar orientation (1 urad), station positions (1 m), range biases (1 m) and the Earth
    ephemeris (1 km), all test values. Orbit process noise 1e-19 km^2/s^3 (acceleration noise 4e-8 m/s^2
    at 60 s, a test value)."""
    et = et0 + np.arange(0.0, 7200.0 + 1.0, 60.0)
    x0 = ro.reference_states("s_elfo")[SAT_INDEX]
    stn = [s.name for s in meas_ctx.earth_stations] + [s.name for s in meas_ctx.lunar_stations]
    groups = [CG.tide(0.01), CG.lunar_orientation(1e-6), CG.stations(stn, 1e-3), CG.range_bias(stn, 1e-3),
              CG.lunar_ephemeris(1.0)]
    sat = O.Satellite("s2", x0, SIGMA_ORBIT, orbit_psd=1e-19)

    def blocks(states):
        return O.build_blocks(meas_ctx, et, states, ["s2"], a1=True, a4=True)

    ign = {f"eop_rot_{a}": "the Earth orientation group is not considered in this problem" for a in "xyz"}
    # stations without a measurement in these two hours (DSS-34) are inert on purpose
    return O.OdProblem(force8, et, [sat], blocks, [O.EstimatedParameter("srp_scale", 0.1)], groups, ign, allow_inert=True)


def test_small_problem_srif_equals_covariance_form(small_problem):
    """P_x, S and P_con of the square-root form and the covariance form fed with the same Phi, Psi, G, H
    agree to 1e-10 (Frobenius, relative)."""
    pb = small_problem
    assert pb.n == 7 and pb.n_rows > 200 and pb.n_c == 1 + 3 + 12 + 4 + 3
    a = pb.run(backend="srif", output=[30, 60, -1])
    b = pb.run(backend="kf", output=[30, 60, -1])
    worst = 0.0
    for sa, sb in zip(a.snapshots, b.snapshots):
        for name in ("P_x", "S", "P_con"):
            worst = max(worst, _rel(getattr(sa, name), getattr(sb, name)))
        assert sa.index == sb.index
        for g in sa.contributions:
            worst = max(worst, _rel(sa.contributions[g], sb.contributions[g]))
    print(f"\nsmall orbit problem: SRIF vs covariance form worst relative difference {worst:.2e}, "
          f"cond(R) {a.snapshots[-1].cond_R:.1f}, position RSS {pb.position_rss(a.snapshots[-1].P_x, 's2') * 1e3:.2f} m "
          f"(P_x), {pb.position_rss(a.snapshots[-1].P_con, 's2') * 1e3:.2f} m (P_con)")
    assert worst < 1e-10
    # the consider part is not negligible in this problem, and the groups add up to it
    last = a.snapshots[-1]
    assert np.trace(last.P_con) > 1.5 * np.trace(last.P_x)
    assert np.allclose(sum(last.contributions.values()), last.P_con - last.P_x, rtol=1e-10, atol=0.0)


def test_small_problem_reference_values_and_rows(small_problem, meas_ctx, et0):
    """Re-evaluating the blocks on the reference states reproduces the block values exactly; rows are
    sorted by epoch and the pointer array brackets each epoch."""
    pb = small_problem
    vals = O.evaluate_blocks(pb.blocks, meas_ctx, pb.et, pb.reference_states)
    for blk, v in zip(pb.blocks, vals):
        assert np.array_equal(v, blk.value)
    assert np.array_equal(pb.stack_values(vals), pb.row_value)
    assert np.all(np.diff(pb.row_epoch) >= 0)
    assert pb._ptr[-1] == pb.n_rows
    Hx, Hc, sg = pb.rows(int(pb.row_epoch[0]))
    assert Hx.shape[1] == pb.n and Hc.shape[1] == pb.n_c and np.all(sg > 0)


# Phi_k against a direct one-step propagation: 1e-8 (measured 2e-10). Psi_k is a difference of two sensitivities that
# are up to 1e5 times larger (odts.step_errors), so its error is judged against the size of the sensitivity it is
# differenced from: 1e-9 of ||S(t_{k+1}, t_anchor)|| (about 1000 times the integration tolerance 1e-12; measured 2e-10).
# The per-step relative error of Psi_k (4e-7 at worst) is printed, not asserted.
PHI_STEP_TOL = 1e-8
PSI_STEP_TOL = 1e-9


def test_step_quantities_against_direct_propagation_5_steps(small_problem, force8):
    arc = small_problem.arcs["s2"]
    ep, es, ef = O.step_errors(arc, force8, [0, 30, 59, 90, 119])
    print(f"\nstep quantities vs one-step propagation (5 steps, degree 8): Phi {ep.max():.1e}, "
          f"Psi per step {es.max():.1e}, Psi against the differenced sensitivity {ef.max():.1e}")
    assert ep.max() < PHI_STEP_TOL
    assert ef.max() < PSI_STEP_TOL


@pytest.mark.slow
def test_reanchored_chain_equals_one_segment_propagation(et0, force8):
    """Chaining the step quantities over a day reproduces a single propagation of the STM and the sensitivities
    (no re-anchoring) to the accuracy of the propagation itself: 1e-6, the criterion of the STM and sensitivity tests
    of the propagator. (Measured: the single propagation differs from one at rtol 2.3e-14 by 5e-8 in Phi after 1 day on
    this orbit, whose STM has condition number 3e9, and the chain by 6e-8; the chain with rtol 2.3e-14 is within 5e-10.)"""
    from lunar_odts import propagate as P

    et = et0 + np.arange(0.0, DAY + 1.0, 60.0)
    x0 = ro.reference_states("s_elfo")[SAT_INDEX]
    ps = [par.k2_parameter()] + par.pa_rotation_parameters() + par.earth_offset_parameters()
    arc = O.reference_arc(force8, x0, et, ps)
    res = P.propagate(x0, et0, et[[-1]], force8, stm=True, sensitivities=ps)
    Phi, S = arc.cumulative(len(et) - 1)
    e_phi = _rel(Phi, res.phi[-1])
    e_s = np.linalg.norm(S - res.sens[-1], axis=0) / np.linalg.norm(res.sens[-1], axis=0)
    e_x = np.linalg.norm(arc.states[-1] - res.states[-1])
    print(f"\nre-anchored chain vs single propagation, 1 day: Phi {e_phi:.1e}, S per column max {e_s.max():.1e}, "
          f"state difference {e_x * 1e3:.2f} m (information: restarts every 6 h change the accumulated integration "
          f"error of the state, about 1e-5 km per day at rtol 1e-12, not asserted)")
    assert e_phi < 1e-6 and e_s.max() < 1e-6


# ---------------------------------------------------------------------------------------------
# Datum defect of crosslink time transfer
# ---------------------------------------------------------------------------------------------
def _clock_only_problem(hours=2.0):
    et = np.arange(0.0, hours * 3600.0 + 1.0, 60.0)
    quiet = C.ClockModel("noiseless", 0.0, 0.0)
    sats = [O.Satellite(n, None, clock=quiet, sigma_clock=(1e-6, 1e-11)) for n in ("a", "b", "c")]
    blocks = [M.crosslink_time_transfer(et, 0.0, 0.0, (i, j), (f"clk_{i}", f"clk_{j}"))
              for i, j in (("a", "b"), ("a", "c"), ("b", "c"))]
    return O.OdProblem(None, et, sats, blocks)


def test_time_transfer_datum_defect_is_the_common_offset_and_rate():
    """Three 2-state clocks without process noise, crosslink time transfer only, 2 h: the information
    matrix of the six clock states has exactly two zero singular values (<= 1e-12 of the largest,
    measured 1e-16) and its null space is spanned by the common offset (1,1,1 on the biases) and the
    common rate (1,1,1 on the drifts). Singular values of the information matrix R^T R of the scaled
    states (scales 1 us and 1e-11)."""
    pb = _clock_only_problem()
    R = pb.run(prior=False).estimator.R
    info_sv = np.linalg.svd(R.T @ R, compute_uv=False)
    assert info_sv[4] / info_sv[0] <= 1e-12 and info_sv[5] / info_sv[0] <= 1e-12
    assert info_sv[3] / info_sv[0] > 1e-4                      # exactly two, not three or more
    # the null space is spanned by the two common-mode vectors
    scale = pb.sigma_prior
    ib = pb.index(["clk_a", "clk_b", "clk_c"])
    idr = pb.index(["clkd_a", "clkd_b", "clkd_c"])
    for idx in (ib, idr):
        u = np.zeros(6)
        u[idx] = 1.0
        us = u / scale                                          # physical vector in scaled coordinates
        assert np.linalg.norm(R @ us) / (np.linalg.norm(R, 2) * np.linalg.norm(us)) <= 1e-12
    # a combination that is not common-mode is observed
    u = np.zeros(6)
    u[ib[0]] = 1.0
    us = u / scale
    assert np.linalg.norm(R @ us) / (np.linalg.norm(R, 2) * np.linalg.norm(us)) > 1e-3
    # the two smallest right-singular vectors lie in the span of the two common-mode vectors (scaled coordinates)
    _, _, Vt = np.linalg.svd(R)
    null = Vt[4:]
    cs = np.zeros((2, 6))
    cs[0, ib] = 1.0
    cs[1, idr] = 1.0
    Q, _ = np.linalg.qr((cs / scale).T)
    resid = null.T - Q @ (Q.T @ null.T)
    assert np.max(np.abs(resid)) < 1e-12
    sv_r = np.linalg.svd(R, compute_uv=False)
    print(f"\ndatum defect, singular values of R: {sv_r}; of R^T R relative to the largest: {info_sv / info_sv[0]}")


def _three_satellite_crosslink_problem(et0, force, ctx, hours):
    et = et0 + np.arange(0.0, hours * 3600.0 + 1.0, 60.0)
    x0 = ro.reference_states("s_elfo")
    names = ["s1", "s2", "s3"]
    quiet = C.ClockModel("noiseless", 0.0, 0.0)
    sats = [O.Satellite(n, x0[i + 1], SIGMA_ORBIT, clock=quiet, sigma_clock=(1e-6, 1e-11)) for i, n in enumerate(names)]

    def blocks(states):
        return O.build_blocks(ctx, et, states, names, a3=True)

    return O.OdProblem(force, et, sats, blocks)


def _orbit_info_report(pb):
    R = pb.run(prior=False).estimator.R
    sv = np.linalg.svd(R, compute_uv=False)
    return sv, pb.n_rows


def test_crosslinks_with_orbits_singular_values_2_hours(et0, force8, meas_ctx, capsys):
    """Report (not an assertion beyond finiteness): singular values of R for 3 satellites' orbits and
    clocks with crosslink ranges and time transfer over 2 h; the two clock datum directions stay at zero."""
    pb = _three_satellite_crosslink_problem(et0, force8, meas_ctx, 2.0)
    sv, rows = _orbit_info_report(pb)
    with capsys.disabled():
        print(f"\ncrosslinks, 3 satellites, 2 h, {rows} rows, singular values of R (scaled, "
              f"10 m, 1 mm/s, 1 us, 1e-11):\n{np.array2string(sv, precision=3)}")
    assert np.all(np.isfinite(sv))
    assert np.sum(sv / sv[0] < 1e-12) >= 2


@pytest.mark.slow
def test_crosslinks_with_orbits_singular_values_2_days(et0, force8, meas_ctx, capsys):
    pb = _three_satellite_crosslink_problem(et0, force8, meas_ctx, 48.0)
    sv, rows = _orbit_info_report(pb)
    with capsys.disabled():
        print(f"\ncrosslinks, 3 satellites, 2 days, {rows} rows, singular values of R:\n{np.array2string(sv, precision=3)}")
    assert np.all(np.isfinite(sv))


# ---------------------------------------------------------------------------------------------
# Configuration, helpers, consider groups
# ---------------------------------------------------------------------------------------------
def test_unlisted_partial_is_an_error(et0, force8, meas_ctx):
    et = et0 + np.arange(0.0, 601.0, 60.0)
    x0 = ro.reference_states("s_elfo")[SAT_INDEX]
    sat = O.Satellite("s2", x0, SIGMA_ORBIT)

    def blocks(states):
        return O.build_blocks(meas_ctx, et, states, ["s2"], a1=True)

    with pytest.raises(ValueError, match="neither estimated nor considered"):
        O.OdProblem(force8, et, [sat], blocks, groups=[CG.tide(0.01)])


def test_clock_drift_rate_enters_the_clock_transition():
    """clka_<id> of a two-state clock: Phi gets (dt^2/2, dt) in its column when estimated, Psi when
    considered; both agree with the three-state transition matrix."""
    et = np.arange(0.0, 601.0, 60.0)
    model = C.CLOCK_CLASSES["csac"]
    sat = O.Satellite("a", None, clock=model, sigma_clock=(1e-6, 1e-11))
    blk = [M.crosslink_time_transfer(et, 0.0, 0.0, ("a", "b"), ("clk_a", "clk_b"))]
    sat_b = O.Satellite("b", None, clock=model, sigma_clock=(1e-6, 1e-11))
    est = O.OdProblem(None, et, [sat, sat_b], blk, [O.EstimatedParameter("clka_a", 1e-15)])
    con = O.OdProblem(None, et, [sat, sat_b], blk, groups=[CG.clock_model(["clka_a"], [1e-15])])
    Phi3 = C.ClockModel("x", 0.0, 0.0, 0.0, 3).transition(60.0)
    Phi, _, _ = est.step_matrices(0)
    ia = est.clock_indices("a")
    assert np.allclose(Phi[np.ix_(ia, [est.index(["clka_a"])[0]])][:, 0], Phi3[:2, 2], rtol=1e-14)
    _, Psi, _ = con.step_matrices(0)
    assert np.allclose(Psi[ia, 0], Phi3[:2, 2], rtol=1e-14)
    with pytest.raises(ValueError, match="two-state clock"):
        O.OdProblem(None, et, [O.Satellite("a", None, clock=C.ClockModel("t", 1e-20, 1e-20, 1e-30, 3),
                                           sigma_clock=(1e-6, 1e-11, 1e-15))], [], [O.EstimatedParameter("clka_a", 1e-15)])


def test_clock_drift_rate_consider_sensitivity_matches_batch_least_squares():
    """A clock pair observed by time transfer, no process noise, with a consider drift rate on clock a: the consider
    sensitivity of the filter at the last epoch equals the batch least-squares error response. With the initial
    states x0 = (b_a, d_a, b_b, d_b), data c (b_a - b_b) + noise, the drift rate a entering the data through
    b_a(t) = b_a + d_a t + a t^2/2, the estimator that ignores a has the error x0 - x0hat = -(A^T A/s^2 + P0^-1)^-1
    A^T B a / s^2, with A the measurement map of x0 and B = c t^2/2; at the last epoch x_N = Phi_N x0 + Xi_N a."""
    et = np.arange(0.0, 3601.0, 60.0)
    quiet = C.ClockModel("noiseless", 0.0, 0.0)
    sats = [O.Satellite(n, None, clock=quiet, sigma_clock=(1e-6, 1e-11)) for n in ("a", "b")]
    blk = [M.crosslink_time_transfer(et, 0.0, 0.0, ("a", "b"), ("clk_a", "clk_b"))]
    pb = O.OdProblem(None, et, sats, blk, (), [CG.clock_model(["clka_a"], [1e-15])])
    snap = pb.run().snapshots[-1]
    c, sig, t = M.C, 3e-4, et
    A = np.stack([c * np.ones_like(t), c * t, -c * np.ones_like(t), -c * t], axis=1)
    B = c * t**2 / 2.0
    prior = np.diag(1.0 / np.array([1e-6, 1e-11, 1e-6, 1e-11]) ** 2)
    S0 = -np.linalg.solve(A.T @ A / sig**2 + prior, A.T @ B / sig**2)       # d (x0 - x0hat) / d a
    N = t[-1]
    Phi = np.array([[1, N, 0, 0], [0, 1, 0, 0], [0, 0, 1, N], [0, 0, 0, 1]])
    Xi = np.array([N**2 / 2.0, N, 0.0, 0.0])
    assert _rel(snap.S[:, 0], Phi @ S0 + Xi) < 1e-8


def test_three_state_clock_block_and_run():
    """A three-state clock (its own drift-rate state ``clka_<id>``) builds and runs; its clock block of Phi and
    G G^T equal ``ClockModel.block``."""
    et = np.arange(0.0, 601.0, 60.0)
    model = C.ClockModel("t", 1e-20, 1e-20, 1e-30, 3)
    sats = [O.Satellite(n, None, clock=model, sigma_clock=(1e-6, 1e-11, 1e-15)) for n in ("a", "b")]
    blk = [M.crosslink_time_transfer(et, 0.0, 0.0, ("a", "b"), ("clk_a", "clk_b"))]
    pb = O.OdProblem(None, et, sats, blk)
    Phi, Q = model.block(60.0)
    P, _, G = pb.step_matrices(0)
    for nm in ("a", "b"):
        i = pb.clock_indices(nm)
        assert np.allclose(P[np.ix_(i, i)], Phi, rtol=1e-14)
        assert np.allclose((G @ G.T)[np.ix_(i, i)], Q, rtol=1e-12, atol=0.0)
    assert pb.names_x[pb.clock_indices("a")[2]] == "clka_a"
    r = pb.run()
    assert np.all(np.isfinite(r.snapshots[-1].P_x))


def test_inert_and_overlapping_names_raise():
    et = np.arange(0.0, 601.0, 60.0)
    quiet = C.ClockModel("noiseless", 0.0, 0.0)
    sats = [O.Satellite(n, None, clock=quiet, sigma_clock=(1e-6, 1e-11)) for n in ("a", "b")]
    blk = [M.crosslink_time_transfer(et, 0.0, 0.0, ("a", "b"), ("clk_a", "clk_b"))]
    with pytest.raises(ValueError, match="srp_scal"):
        O.OdProblem(None, et, sats, blk, [O.EstimatedParameter("srp_scal", 0.1)])
    with pytest.raises(ValueError, match="clk_A"):
        O.OdProblem(None, et, sats, blk, groups=[CG.clock_model(["clk_A"], [1e-9])])
    O.OdProblem(None, et, sats, blk, groups=[CG.clock_model(["clk_A"], [1e-9])], allow_inert=["clk_A"])
    O.OdProblem(None, et, sats, blk, groups=[CG.clock_model(["clk_A"], [1e-9])], allow_inert=True)
    with pytest.raises(ValueError, match="also estimated or considered"):
        O.OdProblem(None, et, sats, blk, groups=[CG.clock_model(["clka_a"], [1e-15])], ignore_partials={"clka_a": "x"})
    with pytest.raises(ValueError, match="finite"):
        O.OdProblem(None, et, [O.Satellite("a", None, clock=quiet, sigma_clock=(1e-6, np.inf))], [])


def test_params_from_deviation_and_dynamics_registry():
    d = O.params_from_deviation(["srp_scale", "k2", "pa_rot_x", "stn_DSS-25_x", "C_3_2"], [0.1, 0.002, 1e-6, 1e-3, 1e-9])
    assert d["srp_scale"] == pytest.approx(1.1) and d["k2"] == pytest.approx(0.002)
    assert d["stn_DSS-25_x"] == 1e-3 and d["C_3_2"] == 1e-9
    assert O.dynamics_parameter("stn_DSS-25_x") is None and O.dynamics_parameter("clk_a") is None
    assert O.dynamics_parameter("sun_off_z").axis == 2 and O.dynamics_parameter("S_5_3").m == 3


def test_gravity_partials_above_the_model_degree(et0, field100):
    """d a / d C_nm for a degree above the model's degree is available (it is what the omission group
    uses) and equals the partial of a model that contains the degree; offsets above the degree are refused."""
    f6 = _force(et0, field100, 6, 1, field_degree=9)
    f9 = _force(et0, field100, 9, 1)
    x = ro.reference_states("s_elfo")[0]
    ps = [par.gravity_parameter("C", 8, 3), par.gravity_parameter("S", 9, 9)]
    b6 = f6.param_partials(et0 + 100.0, x, None, ps)
    b9 = f9.param_partials(et0 + 100.0, x, None, ps)
    assert np.array_equal(b6, b9) and np.all(np.abs(b6) > 0)
    with pytest.raises(ValueError, match="above the model degree"):
        f6.acceleration(et0, x, {"C_8_3": 1e-9})
    with pytest.raises(ValueError, match="above the field degree"):
        f6.param_partials(et0, x, None, [par.gravity_parameter("C", 10, 0)])


def test_gravity_partial_above_model_degree_matches_finite_difference(et0, field100):
    """d a / d C_85 and d a / d S_97 of a degree-6 model (field held to degree 9) against central differences of the
    acceleration of a degree-9 model whose coefficient is perturbed through ``params``. The acceleration is linear in
    each coefficient, so the difference is exact up to rounding (step 1e-7 of a coefficient of size 1e-6)."""
    f6 = _force(et0, field100, 6, 1, field_degree=9)
    f9 = _force(et0, field100, 9, 1)
    x = ro.reference_states("s_elfo")[0]
    t = et0 + 1234.0
    for kind, n, m in (("C", 8, 5), ("S", 9, 7)):
        p = par.gravity_parameter(kind, n, m)
        h = 1e-7
        a_hi = f9.acceleration(t, x, {p.name: h})
        a_lo = f9.acceleration(t, x, {p.name: -h})
        fd = (a_hi - a_lo) / (2 * h)
        an = f6.param_partials(t, x, None, [p])[:, 0]
        assert np.linalg.norm(an - fd) / np.linalg.norm(fd) < 1e-6, (p.name, an, fd)


def test_consider_group_factories(field100):
    com = CG.gravity_commission(field100, 20)
    assert len(com.names) == sum(2 * n + 1 for n in range(2, 21)) and com.names[0] == "C_2_0" and "S_2_0" not in com.names
    s = dict(zip(com.names, com.sigmas))
    assert s["C_20_20"] == field100.sigma_c[20, 20] and s["S_5_3"] == field100.sigma_s[5, 3]
    om = CG.gravity_omission(field100, 20, 30)
    assert len(om.names) == sum(2 * n + 1 for n in range(21, 31)) == 520
    sig_n = np.sqrt(np.sum(field100.cbar**2 + field100.sbar**2, axis=1))
    so = dict(zip(om.names, om.sigmas))
    assert so["C_25_7"] == pytest.approx(sig_n[25] / np.sqrt(51.0), rel=1e-14)
    # per-degree power adds up to the degree power
    for n in (21, 30):
        tot = sum(v**2 for k, v in so.items() if int(k.split("_")[1]) == n)
        assert tot == pytest.approx(sig_n[n] ** 2, rel=1e-12)
    # the file sigmas are far below the rule for the omitted degrees (docs/models.md)
    assert so["C_21_5"] > 1e3 * field100.sigma_c[21, 5]
    g = CG.stations(["DSS-25", "DSS-34"], [1e-3, 2e-3])
    assert g.names == ("stn_DSS-25_x", "stn_DSS-25_y", "stn_DSS-25_z", "stn_DSS-34_x", "stn_DSS-34_y", "stn_DSS-34_z")
    assert np.allclose(g.sigmas, [1e-3] * 3 + [2e-3] * 3)
    assert CG.lunar_ephemeris(1.0, 2.0).names[-1] == "sun_off_z"
    assert CG.eop(1e-9).names == ("eop_rot_x", "eop_rot_y", "eop_rot_z")
    assert CG.gnss_orbit(["A1"], 1e-3).names == ("gps_A1_x", "gps_A1_y", "gps_A1_z")
    assert CG.gnss_clock(["A1", "B2"], 1e-9).names == ("gps_A1_clk", "gps_B2_clk")
    assert CG.range_bias(["DSS-25"], 1e-3).names == ("rbias_DSS-25",)
    assert CG.srp(0.1).names == ("srp_scale",) and CG.tide(0.01).names == ("k2",)
    assert CG.lunar_orientation(1e-6).names == ("pa_rot_x", "pa_rot_y", "pa_rot_z")
    with pytest.raises(ValueError):
        CG.gravity_commission(field100, 101)
    with pytest.raises(ValueError):
        CG.gravity_omission(field100, 30, 20)


# ---------------------------------------------------------------------------------------------
# Re-anchored step quantities over 14 days (slow)
# ---------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_step_quantities_14_days_20_sampled_steps(et0, field100, capsys):
    """Degree-20 filter model, S-ELFO satellite 1, 14 days, 60 s grid, 6 h segments, sensitivities of the SRP scale,
    k2, the three orientation angles and the three Earth offsets; 24 steps spread over the arc."""
    force = _force(et0, field100, 20, 15)
    et = et0 + np.arange(0.0, 14 * DAY + 1.0, 60.0)
    x0 = ro.reference_states("s_elfo")[0]
    ps = [par.srp_scale_parameter(), par.k2_parameter()] + par.pa_rotation_parameters() + par.earth_offset_parameters()
    t = time.time()
    arc = O.reference_arc(force, x0, et, ps)
    t_arc = time.time() - t
    idx = np.linspace(0, len(et) - 2, 24).astype(int)
    t = time.time()
    ep, es, ef = O.step_errors(arc, force, idx)
    with capsys.disabled():
        print(f"\n14-day arc {t_arc:.0f} s, 24 direct steps {time.time() - t:.0f} s: Phi max {ep.max():.1e}; Psi per step "
              f"max by column {np.array2string(es.max(0), precision=1)}; against the differenced sensitivity "
              f"{np.array2string(ef.max(0), precision=1)}")
    assert ep.max() < PHI_STEP_TOL
    assert ef.max() < PSI_STEP_TOL


@pytest.mark.slow
def test_gravity_sensitivity_cost_degrees_21_to_30(et0, field100, capsys):
    """Cost of the sensitivities to all 520 coefficients of degrees 21 to 30 (the omission group of a degree-20
    filter) over 2 days for one satellite, 6 h segments, 60 s grid: time and peak memory are reported, not limited."""
    import resource

    force = _force(et0, field100, 20, 3, field_degree=30)
    om = CG.gravity_omission(field100, 20, 30)
    ps = [O.dynamics_parameter(nm) for nm in om.names]
    et = et0 + np.arange(0.0, 2 * DAY + 1.0, 60.0)
    x0 = ro.reference_states("s_elfo")[0]
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.time()
    arc = O.reference_arc(force, x0, et, ps)
    dt = time.time() - t
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and kilobytes on Linux
    unit = 1.0 if __import__("sys").platform == "darwin" else 1024.0
    S = arc.cumulative(len(et) - 1)[1]
    with capsys.disabled():
        print(f"\ngravity sensitivities, {len(ps)} coefficients, 2 days: {dt:.0f} s, peak resident memory "
              f"{rss1 * unit / 2**20:.0f} MiB (was {rss0 * unit / 2**20:.0f} MiB), step array {arc.psi_step.nbytes / 2**20:.0f} MiB, "
              f"position response at 2 days to one sigma of the omission group: "
              f"{np.sqrt(np.sum((S[:3] * om.sigmas) ** 2)) * 1e3:.2f} m rss")
    assert arc.psi_step.shape == (len(et) - 1, 6, 520) and np.all(np.isfinite(arc.psi_step))
