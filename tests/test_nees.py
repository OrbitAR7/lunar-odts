"""One-satellite orbit problem: errors of the c-ignoring estimator against its consider covariance, 200 Monte Carlo runs.

Setting. S-ELFO satellite 1, 2 days from the default epoch, 60 s grid, degree-20 filter model (Earth, Sun, SRP with
shadow, solid tide). Tracking: A1 (three DSN stations, scheduler as built, 8 h per day) range and range rate, and A2
GPS pseudoranges at the nominal link budget with the receiver clock estimated (2-state USO). Estimated: the six orbit
states and the receiver clock bias and drift. Considered (never estimated): ``srp_scale``, ``k2``, ``pa_rot_*``,
``earth_off_*``, ``stn_*`` of the three stations, ``rbias_*`` of the three stations, ``gps_<slot>_x/y/z`` and
``gps_<slot>_clk`` for all 24 slots. The Earth orientation partials of the A1 measurements are ignored (listed with
the reason): that group is not part of this test.

Truth of run r (seed 2000 + r, r = 0 ... 199, draws in this order from one generator): initial orbit error from the
prior, initial clock state from the prior, the consider vector from P_cc; the truth trajectory is propagated with the
filter force model and the drawn dynamics offsets in ``params``; the receiver clock is simulated by
``ClockModel.simulate`` on the 60 s grid; the measurements are computed by the measurement functions from the truth
trajectory, truth clock and drawn measurement parameters, plus white noise of the block sigma. The residuals are truth
minus the values on the reference trajectory with nominal parameters.

Integrator. The reference arc and the truth runs use DOP853 with the same fixed 200 s step (``fixed_step_s``): with
adaptive steps the truth and the reference differ by a step-selection noise of about 1e-4 km after 2 days, as large as the
filter's own position uncertainty, and the NEES would then test the integrator. With a common step sequence the
integration error is a smooth function of the state and cancels.

Prior size and the linearisation check. The covariance analysis is linear about a fixed reference, so the test
is only meaningful if the truth is in the linear regime of the data. The data fix one position-velocity combination at
the arc end (a perilune pass) to about 1.4 cm, so second-order orbit terms show unless the a-priori error is a few cm.
Shrink sequence (scale of 10 m and 1 mm/s; Mahalanobis nonlinearity sqrt(nl^T P_con^-1 nl), median / max over 200 runs;
arc-end NEES): 1: 658 / 11449; 0.1: 6.7 / 114; 0.03: 0.61 / 10 (NEES 12.59); 0.01: 0.070 / 1.3; 0.003: 0.044 / 1.1
(NEES 7.98). The prior used here is the scale 0.003 (3 cm, 3 um/s). The check asserted is the mean over runs of
nl^T P_con^-1 nl <= 0.05 (the NEES bias from linearisation is then under 10 % of the half-width 0.55 of the band);
the median and maximum of the square root and the component-wise ratios are printed.

All sigmas below are test values, not physical claims.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.stats import chi2

from lunar_odts import clocks as C
from lunar_odts import consider as CG
from lunar_odts import estimator as E
from lunar_odts import odts as O
from lunar_odts import propagate as P
from lunar_odts import reference_orbits as ro

DAY = 86400.0
FIXED_STEP_S = 200.0
N_RUNS = 200
DAYS = 2.0
# Prior of the estimated states (test values; the nominal 10 m and 1 mm/s were shrunk by the linearisation check, see the test).
PRIOR_SCALE = 0.003                                 # of 10 m and 1 mm/s
PRIOR_POS_KM = 0.01 * PRIOR_SCALE
PRIOR_VEL_KM_S = 1.0e-6 * PRIOR_SCALE
PRIOR_CLOCK = (1.0e-6, 1.0e-11)                     # 1 us and 1e-11
SIGMAS = dict(srp=0.01, k2=0.01, pa_rot=1e-6, earth_off=1e-3, stn=1e-3, rbias=1e-3, gnss_orbit=1e-2, gnss_clock=1e-8)


@dataclass
class _Spec:
    force: object
    ctx: object
    et: np.ndarray
    x0: np.ndarray
    blocks: list
    order: np.ndarray
    model: object
    sigma_orbit: np.ndarray
    sigma_clock: np.ndarray
    names_c: tuple
    Lc: np.ndarray


_S = {}


def _init(spec):
    _S["s"] = spec


def _truth_run(r):
    s = _S["s"]
    rng = np.random.default_rng(2000 + r)
    dx0 = s.sigma_orbit * rng.standard_normal(6)
    dclk0 = s.sigma_clock * rng.standard_normal(2)
    c = s.Lc @ rng.standard_normal(len(s.names_c))
    params = O.params_from_deviation(s.names_c, c)
    st = P.propagate(s.x0 + dx0, s.et[0], s.et, s.force, params=params, rtol=1e3, atol=1e3,
                     first_step=FIXED_STEP_S, max_step=FIXED_STEP_S).states
    clock = s.model.simulate(len(s.et), s.et[1] - s.et[0], rng, x0=dclk0)
    vals = O.evaluate_blocks(s.blocks, s.ctx, s.et, {"s1": st}, params, {"s1": clock[:, 0]})
    y = [v - b.value + b.sigma * rng.standard_normal(len(v)) for v, b in zip(vals, s.blocks)]
    return dict(c=c, dx0=dx0, states=st, clock=clock, y=np.concatenate(y)[s.order])


def _experiment(et0, field100, ctx, sig, extra_ignore=()):
    """Build the problem, run the truth Monte Carlo and the filter; returns a dict of results."""
    from lunar_odts.forces import ForceModel

    force = ForceModel.from_spice(et0, et0 + 3 * DAY, n_max=20, field=field100.truncated(20))
    et = et0 + np.arange(0.0, DAYS * DAY + 1.0, 60.0)
    x0 = ro.reference_states("s_elfo")[0]
    sig_orb = np.array([PRIOR_POS_KM] * 3 + [PRIOR_VEL_KM_S] * 3)
    model = C.CLOCK_CLASSES["uso"]
    sat = O.Satellite("s1", x0, sig_orb, clock=model, sigma_clock=PRIOR_CLOCK)
    stn = [s.name for s in ctx.earth_stations]
    slots = list(ctx.constellation.names)
    groups = []
    if sig["srp"]:
        groups.append(CG.srp(sig["srp"]))
    if sig["k2"]:
        groups.append(CG.tide(sig["k2"]))
    if sig["pa_rot"]:
        groups.append(CG.lunar_orientation(sig["pa_rot"]))
    if sig["earth_off"]:
        groups.append(CG.lunar_ephemeris(sig["earth_off"]))
    groups += [CG.stations(stn, sig["stn"]), CG.range_bias(stn, sig["rbias"]), CG.gnss_orbit(slots, sig["gnss_orbit"]),
               CG.gnss_clock(slots, sig["gnss_clock"])]
    ign = {f"eop_rot_{a}": "the Earth orientation group is not part of this test" for a in "xyz"}
    for nm in extra_ignore:
        ign[nm] = "this group has zero sigma in this run"
    pb = O.OdProblem(force, et, [sat], lambda st: O.build_blocks(ctx, et, st, ["s1"], a1=True, a2=True), (), groups, ign,
                     fixed_step_s=FIXED_STEP_S, allow_inert=True)   # GPS slots never visible in 2 days are inert
    Pcc = np.zeros((pb.n_c, pb.n_c))
    i = 0
    for gr in groups:
        k = len(gr.names)
        Pcc[i:i + k, i:i + k] = gr.cov
        i += k
    spec = _Spec(force, ctx, et, x0, pb.blocks, pb._order, model, sig_orb, np.array(PRIOR_CLOCK), pb.names_c,
                 np.linalg.cholesky(Pcc))
    t = time.time()
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 1), initializer=_init, initargs=(spec,)) as ex:
        runs = list(ex.map(_truth_run, range(N_RUNS), chunksize=2))
    t_truth = time.time() - t
    Y = np.stack([r["y"] for r in runs], axis=1)
    out = sorted(set(np.linspace(0, len(et) - 1, 12).astype(int)))
    t = time.time()
    res = pb.run(Y, output=out)
    t_filter = time.time() - t
    kf = pb.run(Y, backend="kf", output=[-1])
    oi = np.concatenate([pb.orbit_indices("s1"), pb.clock_indices("s1")])
    oi6 = pb.orbit_indices("s1")
    last = res.snapshots[-1]
    k = len(et) - 1
    arc = pb.arcs["s1"]
    Phi, S = arc.cumulative(k)
    cols = [pb.names_c.index(p.name) for p in pb.dynamics_parameters]
    nl = np.array([r["states"][k] - arc.states[k] - (Phi @ r["dx0"] + S @ r["c"][cols]) for r in runs])
    Pc6 = last.P_con[np.ix_(oi6, oi6)]
    maha2 = E.nees(nl.T, Pc6)
    comp = (np.abs(nl) / np.sqrt(np.diag(Pc6))).max(0)
    rows = []
    for s in res.snapshots:
        truth = np.stack([np.concatenate([r["states"][s.index] - arc.states[s.index], r["clock"][s.index]]) for r in runs], axis=1)
        e = truth - s.estimate[oi]
        rows.append((s.index, E.nees(e, s.P_con[np.ix_(oi, oi)]).mean(), E.nees(e, s.P_x[np.ix_(oi, oi)]).mean()))
    P0 = np.diag(sig_orb**2)
    prior_end = np.sqrt(np.trace((Phi @ P0 @ Phi.T)[:3, :3]))
    pos = oi6[:3]
    share = 1.0 - np.trace(last.P_x[np.ix_(pos, pos)]) / np.trace(last.P_con[np.ix_(pos, pos)])
    return dict(pb=pb, last=last, rows=rows, maha2=maha2, comp=comp, share=share, prior_end=prior_end, t_truth=t_truth,
                t_filter=t_filter, rel_kf=np.linalg.norm(last.estimate - kf.snapshots[-1].estimate) / np.linalg.norm(kf.snapshots[-1].estimate))


@pytest.mark.slow
def test_nees_200_runs_with_considered_errors(et0, field100, meas_ctx, capsys):
    r = _experiment(et0, field100, meas_ctx, SIGMAS)
    pb, last = r["pb"], r["last"]
    K = N_RUNS
    lo, hi = chi2.ppf([0.025, 0.975], K * 8) / K
    maha = np.sqrt(r["maha2"])
    with capsys.disabled():
        print(f"\nNEES test: prior scale {PRIOR_SCALE} of (10 m, 1 mm/s); consider sigmas {SIGMAS}")
        print(f"truth runs {r['t_truth']:.0f} s, filter {r['t_filter']:.1f} s, cond(R) {last.cond_R:.0f}, consider share of position trace "
              f"{r['share']:.4f}, SRIF vs covariance form final estimate {r['rel_kf']:.1e}")
        print(f"(a) position RSS at the arc end: P_x {pb.position_rss(last.P_x, 's1') * 1e3:.2f} m, P_con "
              f"{pb.position_rss(last.P_con, 's1') * 1e3:.2f} m, prior propagated without data {r['prior_end'] * 1e3:.1f} m")
        print(f"linearisation: mean nl^T P_con^-1 nl {r['maha2'].mean():.4f} (limit 0.05); sqrt: median {np.median(maha):.3f}, max {maha.max():.3f}; "
              f"component max |nl|/sigma_con {np.array2string(r['comp'], precision=4)}")
        print(f"band [{lo:.3f}, {hi:.3f}]\nepoch  NEES(P_con)  NEES(P_x)")
        for row in r["rows"]:
            print(f"{row[0]:5d}  {row[1]:10.3f}  {row[2]:12.1f}")
    assert r["share"] >= 0.5
    assert r["maha2"].mean() <= 0.05, r["maha2"].mean()
    n_con, n_x = r["rows"][-1][1], r["rows"][-1][2]
    assert lo < n_con < hi, (n_con, lo, hi)
    assert n_x > hi


@pytest.mark.slow
def test_nees_floor_without_dynamics_consider_groups(et0, field100, meas_ctx, capsys):
    """Information only (nothing is asserted but that it runs): the same experiment with the dynamics consider groups
    (srp, k2, pa_rot, earth_off) removed, to see whether the Mahalanobis nonlinearity floor comes from them."""
    sig = dict(SIGMAS, srp=0.0, k2=0.0, pa_rot=0.0, earth_off=0.0)
    r = _experiment(et0, field100, meas_ctx, sig, extra_ignore=[f"earth_off_{a}" for a in "xyz"])
    maha = np.sqrt(r["maha2"])
    with capsys.disabled():
        print(f"\nwithout dynamics consider groups: Mahalanobis sqrt median {np.median(maha):.3f}, max {maha.max():.3f}, "
              f"mean square {r['maha2'].mean():.4f}; NEES at the arc end {r['rows'][-1][1]:.3f}")
