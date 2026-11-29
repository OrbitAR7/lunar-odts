"""Scenario module: per-satellite SRP scale, ground time transfer, physical consider groups, architectures and the
standard run (a tiny smoke run), determinism and the scenario results container."""

import numpy as np
import pytest

from lunar_odts import consider as CG
from lunar_odts import clocks as C
from lunar_odts import odts as O
from lunar_odts import propagate as P
from lunar_odts import reference_orbits as ro
from lunar_odts.forces import ForceModel

DAY = 86400.0


# ---------------------------------------------------------------------------------------------
# Per-satellite SRP scale
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def force8(et0, field100):
    return ForceModel.from_spice(et0, et0 + 2 * DAY, n_max=8, field=field100.truncated(8))


def _fixed(force, x0, et0, et, params):
    """Fixed-step (200 s) propagation, the step sequence of reference_arc(fixed_step_s=200)."""
    return P.propagate(x0, et0, et, force, params, rtol=1e3, atol=1e3, first_step=200.0, max_step=200.0).states


def test_srp_scale_per_satellite_sensitivity_against_finite_differences(et0, force8):
    """d x / d srp_scale_<sat> of each satellite's reference arc equals the central finite difference of the satellite
    propagated with its own scale (same fixed step sequence); the other satellite's scale does not enter the arc."""
    et = et0 + 60.0 * np.arange(0, 121)               # 2 h
    xs = ro.reference_states("s_elfo")[:2]
    sats = [O.Satellite("a", xs[0]), O.Satellite("b", xs[1])]
    groups = [CG.ConsiderGroup.from_sigmas("srp", ["srp_scale_a", "srp_scale_b"], [0.2, 0.2])]
    pb = O.OdProblem(force8, et, sats, [], [], groups, fixed_step_s=200.0)
    assert pb.arc_parameters("a") == ("srp_scale_a",) and pb.arc_parameters("b") == ("srp_scale_b",)
    assert pb.dynamics_parameters[0].name == "srp_scale_a" and len(pb.dynamics_parameters) == 2
    h = 0.05
    for name, x0 in (("a", xs[0]), ("b", xs[1])):
        plus = _fixed(force8, x0, et[0], et, O.satellite_force_params({f"srp_scale_{name}": 1.0 + h, "srp_scale_a" if name == "b" else "srp_scale_b": 1.7}, name))
        minus = _fixed(force8, x0, et[0], et, O.satellite_force_params({f"srp_scale_{name}": 1.0 - h}, name))
        fd = (plus - minus) / (2.0 * h)
        _, S = pb.arcs[name].cumulative(len(et) - 1)
        err = np.linalg.norm(S[:, 0] - fd[-1]) / np.linalg.norm(fd[-1])
        print(f"\nper-satellite SRP sensitivity {name}: |S| = {np.linalg.norm(S[:3, 0]) * 1e3:.3f} m per unit, FD error {err:.2e}")
        assert np.linalg.norm(S[:3, 0]) > 0.5e-3, "SRP sensitivity should be metres per unit scale over 2 h"
        assert err < 1e-6
    # the Psi matrix: the orbit rows of satellite b have no response to srp_scale_a and the reverse
    Phi, Psi, _ = pb.step_matrices(10)
    ia, ib = pb.orbit_indices("a"), pb.orbit_indices("b")
    ca, cb = pb.names_c.index("srp_scale_a"), pb.names_c.index("srp_scale_b")
    assert np.all(Psi[ib, ca] == 0.0) and np.all(Psi[ia, cb] == 0.0)
    assert np.any(Psi[ia, ca] != 0.0) and np.any(Psi[ib, cb] != 0.0)


def test_per_satellite_srp_equals_shared_scale_for_one_satellite(et0, force8):
    """With one satellite, ``srp_scale_s`` and ``srp_scale`` give the same P_x, S and P_con (estimated and considered)."""
    et = et0 + 60.0 * np.arange(0, 61)
    x0 = ro.reference_states("s_elfo")[0]

    def build(name, est):
        sat = O.Satellite("s", x0, (0.01, 0.01, 0.01, 1e-6, 1e-6, 1e-6))
        from lunar_odts import measurements as M

        # a cheap synthetic measurement: range from a fixed point (only the partial in x matters here)
        def blocks(st):
            r = st["s"]
            d = np.array([5000.0, 0.0, 0.0])
            rho = r[:, :3] - d
            n = np.linalg.norm(rho, axis=1)
            H = np.zeros((len(et), 6))
            H[:, :3] = rho / n[:, None]
            return [M.MeasurementBlock("range", et, n, np.full(len(et), 1e-3), ("s", "stn"), H)]

        if est:
            return O.OdProblem(force8, et, [sat], blocks, [O.EstimatedParameter(name, 0.2)], [], fixed_step_s=200.0)
        g = [CG.ConsiderGroup.from_sigmas("srp", [name], [0.2])]
        return O.OdProblem(force8, et, [sat], blocks, [], g, fixed_step_s=200.0)

    for est in (True, False):
        a = build("srp_scale", est).run().snapshots[-1]
        b = build("srp_scale_s", est).run().snapshots[-1]
        for f in ("P_x", "S", "P_con"):
            assert np.array_equal(getattr(a, f), getattr(b, f)), f


def test_per_satellite_srp_decouples_satellites(et0, force8):
    """Two satellites with no common measurement: each satellite's block of P_x and P_con equals that of the
    one-satellite problem; the Phi columns of the other satellite's scale are zero."""
    from lunar_odts import measurements as M

    et = et0 + 60.0 * np.arange(0, 61)
    xs = ro.reference_states("s_elfo")[:2]
    d = np.array([5000.0, 0.0, 0.0])

    def blocks_for(names):
        def f(st):
            out = []
            for nm in names:
                rho = st[nm][:, :3] - d
                n = np.linalg.norm(rho, axis=1)
                H = np.zeros((len(et), 6))
                H[:, :3] = rho / n[:, None]
                out.append(M.MeasurementBlock("range", et, n, np.full(len(et), 1e-3), (nm, "stn"), H))
            return out
        return f

    def build(names):
        sats = [O.Satellite(nm, xs[i], (0.01, 0.01, 0.01, 1e-6, 1e-6, 1e-6)) for i, nm in enumerate(names)]
        est = [O.EstimatedParameter(f"srp_scale_{nm}", 0.2) for nm in names]
        return O.OdProblem(force8, et, sats, blocks_for(names), est, [], fixed_step_s=200.0)

    two, one = build(["a", "b"]), build(["a"])
    Phi, _, _ = two.step_matrices(7)
    ib, ca = two.orbit_indices("b"), two.index(["srp_scale_a"])[0]
    assert np.all(Phi[ib, ca] == 0.0)
    r2, r1 = two.run().snapshots[-1], one.run().snapshots[-1]
    ia2 = np.concatenate([two.orbit_indices("a"), two.index(["srp_scale_a"])])
    ia1 = np.concatenate([one.orbit_indices("a"), one.index(["srp_scale_a"])])
    assert np.allclose(r2.P_x[np.ix_(ia2, ia2)], r1.P_x[np.ix_(ia1, ia1)], rtol=1e-9, atol=0.0)
    # the second satellite's scale is estimated from its own data: the posterior sigma is below the prior
    ib2 = two.index(["srp_scale_b"])[0]
    assert np.sqrt(r2.P_x[ib2, ib2]) < 0.2


def test_per_satellite_srp_errors(et0, force8):
    x0 = ro.reference_states("s_elfo")[0]
    sat = O.Satellite("s", x0)
    et = et0 + 60.0 * np.arange(0, 11)
    with pytest.raises(ValueError, match="does not exist"):
        O.OdProblem(force8, et, [sat], [], [O.EstimatedParameter("srp_scale_q", 0.2)], [], allow_inert=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        O.OdProblem(force8, et, [sat], [], [O.EstimatedParameter("srp_scale", 0.2), O.EstimatedParameter("srp_scale_s", 0.2)], [],
                    allow_inert=True)
    assert O.dynamics_parameter("srp_scale_s").name == "srp_scale_s"
    assert O.dynamics_parameter("srp_scale_s").nominal == 1.0
    assert O.params_from_deviation(["srp_scale_s"], [0.1]) == {"srp_scale_s": 1.1}
    assert O.satellite_force_params({"srp_scale_a": 1.2, "srp_scale_b": 1.3, "k2": 1e-5}, "b") == {"k2": 1e-5, "srp_scale": 1.3}
    assert O.satellite_force_params({"srp_scale": 1.2}, "b") == {"srp_scale": 1.2}


# ---------------------------------------------------------------------------------------------
# Time transfer, architectures, groups, smoke run
# ---------------------------------------------------------------------------------------------
from lunar_odts import scenario as SC  # noqa: E402


def test_ground_time_transfer_partial_value_and_assembly():
    et = 100.0 + 60.0 * np.arange(5)
    blk = SC.ground_time_transfer(et, 0.0, "DSS-25", "s1")
    assert blk.kind == "time_transfer" and blk.participants == ("s1", "DSS-25")
    assert np.allclose(blk.sigma, 299792.458 * 1e-9) and set(blk.partials) == {"clk_s1"}
    h = 1e-9
    fd = (SC.ground_time_transfer(et, h, "DSS-25", "s1").value - SC.ground_time_transfer(et, -h, "DSS-25", "s1").value) / (2 * h)
    assert np.allclose(fd, blk.partials["clk_s1"], rtol=1e-12) and np.allclose(fd, 299792.458, rtol=1e-12)
    assert np.all(blk.H_x == 0.0)


def test_ground_time_transfer_makes_the_clock_observable(et0, force8):
    """Range alone leaves the clock at its prior; with the time transfer the clock is determined to well below the prior."""
    from lunar_odts import measurements as M

    et = et0 + 60.0 * np.arange(0, 61)
    x0 = ro.reference_states("s_elfo")[0]
    clk = C.CLOCK_CLASSES["rafs"]
    sat = O.Satellite("s1", x0, (0.01,) * 3 + (1e-5,) * 3, clock=clk, sigma_clock=(1e-6, 1e-10))

    def blocks(tt):
        def f(st):
            rho = st["s1"][:, :3] - np.array([5000.0, 0, 0])
            n = np.linalg.norm(rho, axis=1)
            H = np.zeros((len(et), 6))
            H[:, :3] = rho / n[:, None]
            b = [M.MeasurementBlock("range", et, n, np.full(len(et), 1e-3), ("s1", "stn"), H)]
            if tt:
                b.append(SC.ground_time_transfer(et, 0.0, "stn", "s1"))
            return b
        return f

    for tt, ok in ((False, False), (True, True)):
        pb = O.OdProblem(force8, et, [sat], blocks(tt), [], [], fixed_step_s=200.0)
        P = pb.run().snapshots[-1].P_x
        s_b = pb.clock_rss(P, "s1")
        assert (s_b < 1e-9) == ok, (tt, s_b)


def test_architecture_names():
    a = SC.architecture("A3+a1")
    assert a.name == "A1+A3" and a.a1 and a.a3 and not a.a2 and not a.a4
    assert SC.architecture("A1+A2+A3+A4").a4
    assert SC.architecture("A2", shortfall_db=7.0).shortfall_db == 7.0
    for bad in ("A5", "A1+A1", "", "A1,A2"):
        with pytest.raises(ValueError):
            SC.architecture(bad)


@pytest.fixture(scope="module")
def proxy_and_groups(et0, field100):
    px = SC.ephemeris_proxy(et0, et0 + 4 * DAY)
    g = SC.physical_groups("s_elfo", et0, proxy=px, field=field100.truncated(30))
    return px, g


def test_proxy_sigmas_reproducible_from_the_kernels(et0, proxy_and_groups):
    """The DE421 - DE440 proxy equals an independent evaluation (own sampling, own formulas) and enters the groups."""
    import spiceypy as sp
    from lunar_odts import spice

    px, groups = proxy_and_groups
    et = np.arange(et0, et0 + 4 * DAY + 1, 1800.0)            # other sampling than the function (3600 s)
    out = {}
    for name in ("de440", "de421"):
        with spice.kernel_set(name):
            out[name] = (np.array([sp.spkpos("EARTH", t, "J2000", "NONE", "MOON")[0] for t in et]),
                         np.array([sp.pxform("J2000", "MOON_PA", t) for t in et]))
    d = out["de421"][0] - out["de440"][0]
    rms = np.sqrt(np.mean(d**2, axis=0))
    assert np.allclose(rms, px["earth_km"], rtol=0.05)
    assert 1e-3 < px["earth_km"].max() < 5.0 and px["sun_km"].max() > 0
    # rotation: angle of R421 R440^T as an independent check of the size
    ang = []
    for a, b in zip(out["de421"][1], out["de440"][1]):
        c = (np.trace(a @ b.T) - 1) / 2
        ang.append(np.arccos(np.clip(c, -1, 1)))
    ang = np.array(ang)
    assert np.sqrt(np.sum(px["pa_rad"] ** 2)) == pytest.approx(np.sqrt(np.mean(ang**2)), rel=0.05)
    g = groups["lunar_ephemeris"][0]
    assert np.allclose(g.sigmas[:3], px["earth_km"]) and np.allclose(g.sigmas[3:], px["sun_km"])
    assert np.allclose(groups["lunar_orientation"][0].sigmas, px["pa_rad"])
    print("\nDE421-DE440 proxy: earth_off [m]", px["earth_km"] * 1e3, "sun_off [m]", px["sun_km"] * 1e3, "pa_rot [urad]", px["pa_rad"] * 1e6)


def test_physical_groups_content(proxy_and_groups):
    _, g = proxy_and_groups
    assert set(g) == {"gravity_commission", "gravity_omission", "lunar_ephemeris", "lunar_orientation", "stations", "eop",
                      "range_bias", "gnss_orbit", "gnss_clock", "tide", "clock_model"}
    assert len(g["gravity_commission"][0].names) == 437 and len(g["gravity_omission"][0].names) == 520
    assert g["tide"][0].sigmas[0] == 1e-5
    for name, (grp, tab) in g.items():
        assert tab and all(len(v) == 2 and v[1] for v in tab.values()), name   # every value has a source or "assumption"
    # file sigmas used as they are (the file is already calibrated, factor 1.635 in the label)
    assert g["gravity_commission"][1]["calibration_factor"][0] == 1.0


@pytest.fixture(scope="module")
def smoke(et0):
    kw = dict(n_sats=1, data_days=2.0 / 24.0, predict_hours=1.0, workers=1)
    return SC.run_scenario("s_elfo", "A1", **kw), kw


def test_smoke_run_shapes_and_consistency(smoke):
    r, _ = smoke
    assert r.P_con.shape == (1, 1, 61, 8, 8) and r.rep_pos.shape == (1, 1, 61, 4)
    tot = r.P_x + sum(r.contrib.values())
    assert np.allclose(tot, r.P_con, rtol=1e-12, atol=0.0)
    ev = np.linalg.eigvalsh(r.P_con[0, 0, 30])
    assert ev.min() > -1e-9 * ev.max()
    rss = r.position_rss()[0, 0]
    assert 0.5 < rss[0] < 200.0 and rss[-1] > 0.5 * rss[0]
    # the clock is observed by the ground time transfer: bias sigma below 5 ns (1.5 m) at the cutoff
    assert np.sqrt(r.P_x[0, 0, 0, 6, 6]) < 1.5
    q = r.sise_percentile("pos", n_exact=6, k_per_epoch=3000)
    assert abs(q["sampled_subsample"] - q["exact_subsample"]) < 5 * q["se_subsample"] + 0.05
    assert q["sampled"] > 0


def test_smoke_run_is_deterministic_and_roundtrips(smoke, tmp_path):
    r, kw = smoke
    r2 = SC.run_scenario("s_elfo", "A1", **kw)
    assert np.array_equal(r.P_con, r2.P_con) and np.array_equal(r.rep_pos, r2.rep_pos)
    p = r.save(tmp_path / "r.npz")
    r3 = SC.load_result(p)
    assert np.array_equal(r3.P_con, r.P_con) and r3.sats == r.sats and r3.meta["architecture"] == "A1"
    assert set(r3.contrib) == set(r.contrib) and r3.group_table.keys() == r.group_table.keys()


def test_switches_change_the_result(et0):
    kw = dict(n_sats=1, data_days=2.0 / 24.0, predict_hours=1.0, workers=1, message=None)
    base = SC.run_scenario("s_elfo", "A1", groups="none", **kw)
    nonoise = SC.run_scenario("s_elfo", "A1", groups="none", clock_noise=False, **kw)
    assert nonoise.P_x[0, 0, -1, 6, 6] < base.P_x[0, 0, -1, 6, 6]
    half = SC.run_scenario("s_elfo", "A1", groups="none", meas_scale=0.5, **kw)
    assert half.P_x[0, 0, 0, 0, 0] < base.P_x[0, 0, 0, 0, 0]
    one = SC.run_scenario("s_elfo", "A1", groups=["tide"], **kw)
    assert list(one.contrib) == ["tide"] and one.rep_pos is None
    assert np.allclose(one.cov8(("x", "tide")), one.P_con)
    # A3 with one satellite has no link: the clock stays at its prior (datum defect)
    a3 = SC.run_scenario("s_elfo", "A3", groups="none", **kw)
    assert np.sqrt(a3.P_x[0, 0, 0, 6, 6]) > 299.0          # c * 1 us = 300 m, held by the prior alone


# ---------------------------------------------------------------------------------------------
# estimate=, thread cap
# ---------------------------------------------------------------------------------------------
_KW = dict(n_sats=1, data_days=2.0 / 24.0, predict_hours=1.0, workers=1, message=None)


def test_estimate_group_equals_estimating_its_names():
    """Moving a group into the state by group name or by its parameter names gives identical results; the group
    leaves the consider list; P_con = P_x + the remaining contributions exactly."""
    names = ["rbias_DSS-25", "rbias_DSS-34", "rbias_DSS-54", "rbias_LSP"]
    a = SC.run_scenario("s_elfo", "A1", groups=["range_bias", "tide"], estimate=("range_bias",), **_KW)
    b = SC.run_scenario("s_elfo", "A1", groups=["range_bias", "tide"], estimate=tuple(names), **_KW)
    assert np.array_equal(a.P_x, b.P_x) and np.array_equal(a.P_con, b.P_con)
    assert list(a.contrib) == ["tide"] and a.meta["estimate"] == b.meta["estimate"] and a.meta["estimate"]   # only the reached biases
    assert np.allclose(a.P_x + a.contrib["tide"], a.P_con, rtol=1e-12, atol=0.0)
    c = SC.run_scenario("s_elfo", "A1", groups=["range_bias", "tide"], estimate=(), **_KW)
    assert "range_bias" in c.contrib
    # the estimated bias is in P_x (with its prior), so P_x grows and the consider part of that group is gone
    assert np.trace(a.P_x[0, 0, 0, :3, :3]) > np.trace(c.P_x[0, 0, 0, :3, :3])


def test_default_estimate_is_the_lunar_station_and_leaves_a1_a3_unchanged():
    d = SC.run_scenario("s_elfo", "A1", groups=["stations", "tide"], **_KW)
    e = SC.run_scenario("s_elfo", "A1", groups=["stations", "tide"], estimate=(), **_KW)
    assert np.array_equal(d.P_con, e.P_con) and np.array_equal(d.P_x, e.P_x)       # no lunar link: nothing moved
    kw2 = {**_KW, "n_sats": 2}                      # satellite 2 sees the polar station in the first two hours
    a = SC.run_scenario("s_elfo", "A4", groups=["stations", "tide"], **kw2)
    z = SC.run_scenario("s_elfo", "A4", groups=["stations", "tide"], estimate=(), **kw2)
    assert a.meta["n_rows"] > 0 and any(n.startswith("stn_LSP_") for n in a.meta["estimate"]) and z.meta["estimate"] == []
    assert a.meta["n_consider"] < z.meta["n_consider"]
    # estimating the lunar station: P_con is not larger than with the 10 m offset considered (it is determined by the data)
    assert np.trace(a.P_con[0, 1, 0, :3, :3]) <= np.trace(z.P_con[0, 1, 0, :3, :3]) * 1.0001


def test_limit_threads_reports_and_sets_environment(monkeypatch):
    import os

    out = SC.limit_threads(1)
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1" and out["env"]
    assert out["threads_after"] in (None, 1)
    with pytest.raises(ValueError):
        SC.limit_threads(0)
