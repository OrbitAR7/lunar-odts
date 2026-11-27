"""Measurement models: every partial against central finite differences, range rate against the
derivative of range, noise and visibility of the A3 crosslink."""

import numpy as np
import pytest

from lunar_odts import constants as K
from lunar_odts import measurements as M
from lunar_odts import schedule as SC

TOL = 1e-7
N_GEOM = 60
# GNSS ranges are 3.6e5 to 4.1e5 km: position steps of 0.1 km (truncation (h/rho)^2 ~ 1e-13, rounding
# 1e-16 rho / h ~ 4e-10 relative to the unit-size partials) instead of 1e-3 km.
H_FAR = 0.1
# Finite-difference steps. State: position 1e-3 km, velocity 1e-6 km/s (truncation (h/rho)^2 below
# 1e-12 for rho >= 2000 km, rounding about 1e-16 rho / h below 1e-9 relative). Parameters by name:
# offsets in km 1e-3 (stations, GNSS orbit) and 1e-2 (Earth offset, whose effect is linear),
# angles 1e-5 rad (the lunar station at 89.5 deg S has a lever arm of only 15 km/rad about the z axis, so
# 1e-6 rad left a rounding error of 8e-8 in that column), clocks 1e-6 s (0.3 km), range bias 1e-3 km.
def _step(name):
    if name.startswith("stn_") or (name.startswith("gps_") and name[-2:] in ("_x", "_y", "_z")):
        return 1e-3
    if name.startswith("earth_off"):
        return 1e-2
    if name.startswith(("eop_rot", "pa_rot")):
        return 1e-5
    if name.startswith("rbias"):
        return 1e-3
    if name.endswith("clk") or name.startswith("clk"):
        return 1e-6
    raise KeyError(name)


def _rel(a, b):
    nb = np.linalg.norm(b)
    if nb == 0.0:
        assert np.linalg.norm(a) == 0.0
        return 0.0
    return np.linalg.norm(a - b) / nb


def _check_state_columns(fn, et, x, cols, h_pos=1e-3, h_vel=1e-6):
    """fn(x) -> block; returns the relative errors of H_x columns ``cols`` (list of (col index, array index))."""
    blk = fn(x)
    errs = []
    for j in range(blk.H_x.shape[1]):
        h = h_pos if j % 6 < 3 else h_vel
        xp, xm = x.copy(), x.copy()
        if blk.H_x.shape[1] == 12:
            raise AssertionError("use the two-state helper")
        xp[:, j] += h
        xm[:, j] -= h
        fd = (fn(xp).value - fn(xm).value) / (2 * h)
        errs.append(_rel(blk.H_x[:, j], fd))
    return errs


def _check_params(fn, names, base, scale=1.0):
    blk = fn(base)
    errs = {}
    for name in sorted(blk.partials):
        h = _step(name) * (1.0 if name.endswith("clk") else scale)
        pp, pm = dict(base), dict(base)
        pp[name] = base.get(name, 0.0) + h
        pm[name] = base.get(name, 0.0) - h
        fd = (fn(pp).value - fn(pm).value) / (2 * h)
        errs[name] = _rel(blk.partials[name], fd)
    return errs


def _pick(mask, n, seed):
    idx = np.flatnonzero(mask)
    assert len(idx) >= n, f"only {len(idx)} visible epochs"
    return np.sort(np.random.default_rng(seed).choice(idx, n, replace=False))


# a non-nominal parameter point at which the partials are evaluated
BASE = {"stn_DSS-25_x": 0.012, "stn_DSS-25_y": -0.02, "stn_DSS-25_z": 0.007, "eop_rot_x": 2e-6, "eop_rot_y": -3e-6,
        "eop_rot_z": 1e-6, "earth_off_x": 5.0, "earth_off_y": -8.0, "rbias_DSS-25": 0.004,
        "stn_LSP_x": 0.01, "stn_LSP_y": -0.02, "stn_LSP_z": 0.03, "pa_rot_x": 3e-6, "pa_rot_y": -1e-6, "pa_rot_z": 2e-6,
        "rbias_LSP": 0.002}


@pytest.mark.parametrize("arc", ["s_elfo1", "clfo1"])
@pytest.mark.parametrize("kind", ["range", "range_rate"])
@pytest.mark.parametrize("k", [0, 1, 2])
def test_a1_partials(meas_ctx, arcs, arc, kind, k, capsys):
    et, X = arcs[arc]
    stn = meas_ctx.earth_stations[k]
    vis_k = SC.a1_visibility(et, X, meas_ctx)[:, k]
    idx = _pick(vis_k, N_GEOM, 5)
    e, x = et[idx], X[idx]
    base = {k_: v for k_, v in BASE.items()}
    for a in "xyz":                                   # re-key the station offsets to the chosen station
        base[f"stn_{stn.name}_{a}"] = BASE[f"stn_DSS-25_{a}"]
    base[f"rbias_{stn.name}"] = BASE["rbias_DSS-25"]
    fn_ = M.earth_range if kind == "range" else M.earth_range_rate
    # Earth stations are 3.6e5 to 4.1e5 km away: steps 50 times larger than for the lunar cases (state 0.05 km
    # and 5e-5 km/s; offsets 0.05 km, Earth offset 0.5 km, angles 5e-4 rad) for the same reason as H_FAR.
    xs_err = _check_state_columns(lambda xx: fn_(e, xx, stn, meas_ctx.earth, meas_ctx.itrf, base), e, x, None,
                                  h_pos=0.05, h_vel=5e-5)
    p_err = _check_params(lambda p: fn_(e, x, stn, meas_ctx.earth, meas_ctx.itrf, p), None, base, scale=50.0)
    with capsys.disabled():
        print(f"\nA1 {kind} {arc} {stn.name} ({N_GEOM} geometries): H_x columns " + np.array2string(np.array(xs_err), precision=1)
              + "; params " + ", ".join(f"{n} {v:.1e}" for n, v in p_err.items()))
    assert max(xs_err) <= TOL and max(p_err.values()) <= TOL
    blk = fn_(e, x, stn, meas_ctx.earth, meas_ctx.itrf, base)
    expected = {f"stn_{stn.name}_{a}" for a in "xyz"} | {f"eop_rot_{a}" for a in "xyz"} | {f"earth_off_{a}" for a in "xyz"}
    expected |= {f"rbias_{stn.name}"}
    assert set(blk.partials) == expected
    if kind == "range_rate":
        assert not blk.partials[f"rbias_{stn.name}"].any()      # the bias does not enter the range rate


@pytest.mark.parametrize("arc", ["s_elfo1", "clfo1"])
@pytest.mark.parametrize("kind", ["range", "range_rate"])
def test_a4_partials(meas_ctx, arcs, arc, kind, capsys):
    et, X = arcs[arc]
    stn = meas_ctx.lunar_stations[0]
    v = SC.a4_visibility(et, X, meas_ctx)[:, 0]
    idx = _pick(v, N_GEOM, 6)
    e, x = et[idx], X[idx]
    fn_ = M.lunar_range if kind == "range" else M.lunar_range_rate
    xs_err = _check_state_columns(lambda xx: fn_(e, xx, stn, meas_ctx.rot_pa, meas_ctx.pa_to_me, BASE), e, x, None)
    p_err = _check_params(lambda p: fn_(e, x, stn, meas_ctx.rot_pa, meas_ctx.pa_to_me, p), None, BASE)
    with capsys.disabled():
        print(f"\nA4 {kind} {arc} ({N_GEOM} geometries): H_x columns " + np.array2string(np.array(xs_err), precision=1)
              + "; params " + ", ".join(f"{n} {v:.1e}" for n, v in p_err.items()))
    assert max(xs_err) <= TOL and max(p_err.values()) <= TOL
    assert {"pa_rot_x", "pa_rot_y", "pa_rot_z", "stn_LSP_x", "stn_LSP_y", "stn_LSP_z"} <= set(p_err)


@pytest.mark.parametrize("arc", ["s_elfo1", "clfo1"])
def test_a2_partials(meas_ctx, arcs, arc, capsys):
    et, X = arcs[arc]
    v = SC.a2_visibility(et, X, meas_ctx)
    # (epoch, slot) pairs that are visible at the nominal budget
    pairs = np.argwhere(v.visible)
    assert len(pairs) >= N_GEOM
    pick = pairs[np.random.default_rng(7).choice(len(pairs), N_GEOM, replace=False)]
    errs_x, errs_p = [], {}
    base = {"earth_off_x": 7.0, "earth_off_z": -3.0}
    for slot_idx in np.unique(pick[:, 1]):
        sel = pick[pick[:, 1] == slot_idx, 0]
        sel = np.sort(sel)
        slot = meas_ctx.constellation.names[slot_idx]
        b = dict(base)
        b.update({f"gps_{slot}_x": 0.02, f"gps_{slot}_y": -0.01, f"gps_{slot}_z": 0.03, f"gps_{slot}_clk": 1e-7})
        e, x = et[sel], X[sel]
        clk = 3e-6 * np.linspace(0.5, 1.5, len(sel))

        def f(xx, params=b, clk_=clk):
            return M.gnss_pseudorange(e, xx, meas_ctx.constellation, slot, meas_ctx.earth, params, clock_rx_s=clk_,
                                      clock_name="clk_rx")
        errs_x += _check_state_columns(f, e, x, None, h_pos=H_FAR)
        # parameters
        blk = f(x)
        for name in sorted(blk.partials):
            if name == "clk_rx":
                fd = (M.gnss_pseudorange(e, x, meas_ctx.constellation, slot, meas_ctx.earth, b, clock_rx_s=clk + 1e-6).value
                      - M.gnss_pseudorange(e, x, meas_ctx.constellation, slot, meas_ctx.earth, b, clock_rx_s=clk - 1e-6).value) / 2e-6
            else:
                h = H_FAR if name[-2:] in ("_x", "_y", "_z") else _step(name)
                pp, pm = dict(b), dict(b)
                pp[name] = b.get(name, 0.0) + h
                pm[name] = b.get(name, 0.0) - h
                fd = (f(x, pp).value - f(x, pm).value) / (2 * h)
            errs_p[name] = max(errs_p.get(name, 0.0), _rel(blk.partials[name], fd))
        assert {"clk_rx", f"gps_{slot}_clk", f"gps_{slot}_x", "earth_off_x", "earth_off_z"} <= set(blk.partials)
        assert np.all(blk.sigma > 0) and np.all(np.isfinite(blk.meta["cn0_dbhz"]))
    with capsys.disabled():
        print(f"\nA2 pseudorange {arc} ({N_GEOM} geometries, {len(np.unique(pick[:, 1]))} slots): worst H_x column "
              f"{max(errs_x):.1e}; params " + ", ".join(f"{n.split('_')[-1] if n.startswith('gps') else n} {v:.1e}"
                                                         for n, v in errs_p.items()))
    assert max(errs_x) <= TOL and max(errs_p.values()) <= TOL


def test_a3_partials(meas_ctx, arcs, capsys):
    et, Xi = arcs["s_elfo1"]
    _, Xj = arcs["s_elfo2"]
    vis_ = M.crosslink_visible(Xi[:, :3], Xj[:, :3])
    assert vis_.sum() >= N_GEOM
    idx = _pick(vis_, N_GEOM, 8)
    e, xi, xj = et[idx], Xi[idx], Xj[idx]
    blk = M.crosslink_range(e, xi, xj, ("a", "b"))
    assert blk.H_x.shape == (N_GEOM, 12) and blk.partials == {}
    errs = []
    for j in range(12):
        h = 1e-3 if j % 6 < 3 else 1e-6
        xi_p, xi_m, xj_p, xj_m = xi.copy(), xi.copy(), xj.copy(), xj.copy()
        if j < 6:
            xi_p[:, j] += h
            xi_m[:, j] -= h
        else:
            xj_p[:, j - 6] += h
            xj_m[:, j - 6] -= h
        fd = (M.crosslink_range(e, xi_p, xj_p).value - M.crosslink_range(e, xi_m, xj_m).value) / (2 * h)
        errs.append(_rel(blk.H_x[:, j], fd))
    # time transfer: partials +c and -c, H_x zero
    ci, cj = 2e-6 * np.linspace(0, 1, N_GEOM), -1e-6 * np.ones(N_GEOM)
    tt = M.crosslink_time_transfer(e, ci, cj, ("a", "b"), ("clk_a", "clk_b"))
    perr = {}
    for name, which in (("clk_a", 0), ("clk_b", 1)):
        d = 1e-6
        a_p = M.crosslink_time_transfer(e, ci + d * (which == 0), cj + d * (which == 1)).value
        a_m = M.crosslink_time_transfer(e, ci - d * (which == 0), cj - d * (which == 1)).value
        perr[name] = _rel(tt.partials[name], (a_p - a_m) / (2 * d))
    with capsys.disabled():
        print(f"\nA3 crosslink ({N_GEOM} geometries): range H_x columns " + np.array2string(np.array(errs), precision=1)
              + f"; time transfer partials {perr}")
    assert max(errs) <= TOL and max(perr.values()) <= TOL
    assert not tt.H_x.any() and tt.H_x.shape == (N_GEOM, 12)
    # clock differences only: a common offset of both clocks leaves the transfer unchanged
    common = M.crosslink_time_transfer(e, ci + 5e-6, cj + 5e-6)
    assert np.allclose(common.value, tt.value, rtol=0, atol=1e-9)
    assert tt.partials["clk_a"][0] == pytest.approx(-tt.partials["clk_b"][0], rel=0, abs=0) == pytest.approx(K.C_KM_S)


def test_block_noise_defaults(meas_ctx, arcs):
    et, X = arcs["s_elfo1"]
    s = meas_ctx.earth_stations[0]
    b = M.earth_range(et[:3], X[:3], s, meas_ctx.earth, meas_ctx.itrf)
    r = M.earth_range_rate(et[:3], X[:3], s, meas_ctx.earth, meas_ctx.itrf)
    assert b.sigma == pytest.approx([1e-3] * 3) and r.sigma == pytest.approx([1e-7] * 3)
    assert b.kind == "range" and r.kind == "range_rate" and b.participants == ("sat", "DSS-25")
    c = M.crosslink_range(et[:3], X[:3], X[:3] + 100.0)
    assert c.sigma == pytest.approx([3e-4] * 3)
    with pytest.raises(ValueError):
        M.earth_range(et[:3], X[:2], s, meas_ctx.earth, meas_ctx.itrf)


def test_range_rate_equals_derivative_of_range(meas_ctx, truth_force, et0, capsys):
    """rhodot from the model equals the time derivative of the range series along a propagated trajectory
    (S-ELFO satellite 1, Earth station DSS-34, and the lunar station): 4th-order central difference of
    the range with step 10 s, tolerance 1e-9 km/s."""
    from lunar_odts import propagate, reference_orbits as ro

    x0 = ro.reference_states("s_elfo")[0]
    t = et0 + 86400.0 * 0.5 + np.arange(0.0, 6 * 3600.0, 600.0)
    h = 10.0
    offs = np.array([-2 * h, -h, 0.0, h, 2 * h])
    te = (t[:, None] + offs[None, :]).ravel()
    res = propagate.propagate(x0, et0, te, truth_force, rtol=1e-13)
    X = res.states.reshape(len(t), 5, 6)
    out = {}
    for label, rng_fn, rate_fn, args in (
        ("Earth DSS-34", M.earth_range, M.earth_range_rate, (meas_ctx.earth_stations[1], meas_ctx.earth, meas_ctx.itrf)),
        ("lunar LSP", M.lunar_range, M.lunar_range_rate, (meas_ctx.lunar_stations[0], meas_ctx.rot_pa, meas_ctx.pa_to_me)),
    ):
        rho = np.stack([rng_fn(t + o, X[:, i], *args).value for i, o in enumerate(offs)], axis=1)
        d = (8 * (rho[:, 3] - rho[:, 1]) - (rho[:, 4] - rho[:, 0])) / (12 * h)
        rr = rate_fn(t, X[:, 2], *args).value
        out[label] = np.max(np.abs(d - rr))
    with capsys.disabled():
        print("\nrange rate vs derivative of range: " + ", ".join(f"{k} {v:.2e} km/s" for k, v in out.items()))
    assert max(out.values()) <= 1e-9
