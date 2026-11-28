"""Covariance prediction to age of data: against a Monte Carlo of the same linear system, the closed form of a
two-state clock, and consistency with the filter at the cutoff."""

import numpy as np
import pytest

from lunar_odts import clocks as C
from lunar_odts import consider as CG
from lunar_odts import measurements as M
from lunar_odts import odts as O
from lunar_odts import reference_orbits as ro

DAY = 86400.0
N_DATA = 121          # 2 h of data on the 60 s grid
HOURS_TOTAL = 14.0    # 2 h of data and 12 h of prediction


@pytest.fixture(scope="module")
def pred_problem(et0, field100, meas_ctx):
    """S-ELFO satellite 2: degree-8 filter, A1 + A4 and time transfer to a noiseless reference clock for the first 2 h,
    arcs for 14 h. Estimated: orbit, USO clock, SRP scale (0.1). Considered: k2 (0.01), lunar orientation (1 urad),
    stations (1 m), range biases (1 m), Earth ephemeris (1 km): test values, not physical claims."""
    from lunar_odts.forces import ForceModel

    force = ForceModel.from_spice(et0, et0 + 3 * DAY, n_max=8, field=field100.truncated(8))
    et = et0 + np.arange(0.0, HOURS_TOTAL * 3600.0 + 1.0, 60.0)
    x0 = ro.reference_states("s_elfo")[1]
    stn = [s.name for s in meas_ctx.earth_stations] + [s.name for s in meas_ctx.lunar_stations]
    groups = [CG.tide(0.01), CG.lunar_orientation(1e-6), CG.stations(stn, 1e-3), CG.range_bias(stn, 1e-3), CG.lunar_ephemeris(1.0)]
    sat = O.Satellite("s2", x0, (0.01,) * 3 + (1e-6,) * 3, clock=C.CLOCK_CLASSES["uso"], sigma_clock=(1e-6, 1e-11), orbit_psd=1e-19)
    ref = O.Satellite("ref", None, clock=C.ClockModel("noiseless", 0.0, 0.0), sigma_clock=(1e-12, 1e-18))

    def blocks(states):
        b = O.build_blocks(meas_ctx, et[:N_DATA], {"s2": states["s2"][:N_DATA]}, ["s2"], a1=True, a4=True)
        b.append(M.crosslink_time_transfer(et[:N_DATA], 0.0, 0.0, ("s2", "ref"), ("clk_s2", "clk_ref")))
        return b

    ign = {f"eop_rot_{a}": "the Earth orientation group is not considered in this problem" for a in "xyz"}
    return O.OdProblem(force, et, [sat, ref], blocks, [O.EstimatedParameter("srp_scale", 0.1)], groups, ign, allow_inert=True)


def _psd_factor(C_):
    """Matrix L with L L^T = C_ for a symmetric positive semi-definite matrix (eigen-decomposition of the scaled matrix)."""
    s = np.sqrt(np.diag(C_))
    w, V = np.linalg.eigh(C_ / np.outer(s, s))
    assert w.min() > -1e-9 * w.max(), w.min()
    return s[:, None] * (V * np.sqrt(np.clip(w, 0.0, None)))


def test_prediction_against_monte_carlo(pred_problem, capsys):
    """(e, c) at the cutoff (epoch 120, end of the data) are drawn jointly from
    [[P_con, S P_cc], [P_cc S^T, P_cc]] (seed 3000, K = 20 000), propagated with the problem's Phi, Psi, G and fresh process
    noise w ~ N(0, I) per step; the second-moment matrix of the error at 6 ages (zero mean is known) is compared with the
    predicted P_con entry by entry in units of the standard error of a Gaussian second moment,
    sqrt((P_ii P_jj + P_ij^2)/K): every entry within 4 SE."""
    pb = pred_problem
    K, k0 = 20000, N_DATA - 1
    res = pb.run(cutoffs=[k0], output=[k0])
    snap = res.snapshots[0]
    pred = pb.predict(res.cutoff_estimators[k0], k0, a_max_s=12 * 3600.0)
    n, nc = pb.n, pb.n_c
    Pcc = res.estimator.P_cc
    J = np.block([[snap.P_con, snap.S @ Pcc], [Pcc @ snap.S.T, Pcc]])
    L = _psd_factor(J)
    rng = np.random.default_rng(3000)
    d = L @ rng.standard_normal((n + nc, K))
    e, c = d[:n], d[n:]
    check = {60: 1, 120: 2, 240: 4, 360: 6, 540: 9, 720: 12}   # step count -> hours
    worst, rows = 0.0, []
    for j in range(1, 721):
        Phi, Psi, G = pb.step_matrices(k0 + j - 1)
        e = Phi @ e + Psi @ c + G @ rng.standard_normal((G.shape[1], K))
        if j in check:
            P = pred.P_con[j]
            assert pred.ages[j] == 60.0 * j
            samp = (e @ e.T) / K
            se = np.sqrt((np.outer(np.diag(P), np.diag(P)) + P**2) / K)
            z = np.max(np.abs(samp - P) / se)
            worst = max(worst, z)
            rows.append((check[j], z))
    with capsys.disabled():
        print("\nprediction vs Monte Carlo (K = 20000, seed 3000): max |entry error| / SE at ages " +
              ", ".join(f"{h} h: {z:.2f}" for h, z in rows))
    assert worst < 4.0


def test_prediction_consistency_at_the_cutoff(pred_problem):
    """At age 0 the predicted P_x, S, P_con and the group contributions are identical (bit for bit) to the
    filter's at the cutoff; the filter continues unaffected (a run with cutoffs gives the final snapshot of one without);
    predictions from two cutoffs agree with their own snapshots; the argument estimator is not modified."""
    pb = pred_problem
    cuts = [60, 120]
    a = pb.run(cutoffs=cuts, output=cuts + [-1])
    b = pb.run(output=[-1])
    for name in ("P_x", "S", "P_con", "estimate"):
        assert np.array_equal(getattr(a.snapshots[-1], name), getattr(b.snapshots[-1], name))
    for k, snap in zip(cuts, a.snapshots):
        est = a.cutoff_estimators[k]
        R0 = est.R.copy()
        p = pb.predict(est, k, ages_s=[0.0, 3600.0])
        assert np.array_equal(est.R, R0)
        for name in ("P_x", "S", "P_con"):
            assert np.array_equal(getattr(p, name)[0], getattr(snap, name))
        for g in snap.contributions:
            assert np.array_equal(p.contributions[g][0], snap.contributions[g])
        assert p.cutoff == k and p.et_cutoff == pb.et[k] and p.et[1] == pb.et[k] + 3600.0
    # the arcs must extend to the last prediction epoch
    with pytest.raises(ValueError, match="reference arcs end"):
        pb.predict(a.cutoff_estimators[120], 120, a_max_s=13 * 3600.0)
    with pytest.raises(ValueError, match="multiples"):
        pb.predict(a.cutoff_estimators[120], 120, ages_s=[0.0, 90.0])


def _clock_problem(hours_total=8.0, data_s=1800.0, with_data=True):
    et = np.arange(0.0, hours_total * 3600.0 + 1.0, 60.0)
    uso = C.CLOCK_CLASSES["uso"]
    a = O.Satellite("a", None, clock=uso, sigma_clock=(1e-6, 1e-11))
    r = O.Satellite("r", None, clock=C.ClockModel("noiseless", 0.0, 0.0), sigma_clock=(1e-12, 1e-18))
    nd = int(data_s / 60.0) + 1
    blocks = [M.crosslink_time_transfer(et[:nd], 0.0, 0.0, ("a", "r"), ("clk_a", "clk_r"), sigma_km=1e-3)] if with_data else []
    return O.OdProblem(None, et, [a, r], blocks), uso, nd - 1


@pytest.mark.parametrize("backend", ["srif", "kf"])
def test_clock_prediction_closed_form(backend):
    """Two-state clock, no data after the cutoff: the predicted bias variance equals
    sigma_b^2 + 2 a sigma_bd + a^2 sigma_d^2 + q1 a + q2 a^3/3 (the covariance of b + a d plus the integral of the noise
    Q(a)), relative 1e-12, with sigma_b^2, sigma_bd, sigma_d^2 the filter's own values at the cutoff (a cutoff after
    30 min of time transfer, which makes sigma_bd non-zero). Also for the drift variance sigma_d^2 + q2 a."""
    pb, uso, k0 = _clock_problem()
    res = pb.run(cutoffs=[k0], backend=backend)
    est = res.cutoff_estimators[k0]
    i = pb.clock_indices("a")
    P0 = est.covariance()[np.ix_(i, i)]
    assert abs(P0[0, 1]) > 1e-6 * np.sqrt(P0[0, 0] * P0[1, 1])
    pred = pb.predict(est, k0, a_max_s=6 * 3600.0)
    a = pred.ages
    expect_b = P0[0, 0] + 2 * a * P0[0, 1] + a**2 * P0[1, 1] + uso.q1 * a + uso.q2 * a**3 / 3.0
    expect_d = P0[1, 1] + uso.q2 * a
    got = pred.P_x[:, i[0], i[0]]
    err_b = np.max(np.abs(got - expect_b) / expect_b)
    err_d = np.max(np.abs(pred.P_x[:, i[1], i[1]] - expect_d) / expect_d)
    print(f"\nclock closed form ({backend}): bias variance max relative error {err_b:.1e}, drift {err_d:.1e}")
    assert err_b < 1e-12 and err_d < 1e-12


def test_pure_clock_prediction_trace():
    """P_x(a) of a pure-clock prediction. tr P(a) = tr P + 2 a sigma_bd + a^2 sigma_d^2 + tr Q(a) for one two-state clock, so the
    trace of P_x is non-decreasing from a diagonal prior (sigma_bd = 0, here: cutoff 0, no data) and for any sigma_bd >= 0;
    with sigma_bd < 0 it falls first until a = -sigma_bd/sigma_d^2 (stated, tested on a hand case): the claim holds only
    when the bias and drift errors are not anti-correlated."""
    pb, _, _ = _clock_problem(with_data=False)
    res = pb.run(cutoffs=[0])
    pred = pb.predict(res.cutoff_estimators[0], 0, a_max_s=6 * 3600.0)
    tr = np.trace(pred.P_x, axis1=1, axis2=2)
    assert np.all(np.diff(tr) >= 0.0)
    # hand case: anti-correlated bias and drift
    from lunar_odts import estimator as E

    P = np.array([[1.0, -0.5], [-0.5, 1.0]])
    est = E.ConsiderKF(("b", "d"), (), P)
    est.time_update(np.array([[1.0, 0.25], [0.0, 1.0]]), None, None)
    assert np.trace(est.covariance()) < np.trace(P)
