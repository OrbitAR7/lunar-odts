"""Pass schedule and visibility of the architectures; parameter naming."""

import math

import numpy as np
import pytest

from lunar_odts import forces as F
from lunar_odts import measurements as M
from lunar_odts import parameters as PR
from lunar_odts import schedule as SC
from lunar_odts import visibility as V


def test_schedule_budget_and_exclusivity_hand_built():
    """Three satellites always visible from two antennas, 60 s epochs, 2 days, 8 h/day budget:
    each satellite gets exactly 480 epochs per day, at most two satellites are tracked at once and no
    antenna tracks two."""
    n = 2 * 1440
    et = 60.0 * np.arange(n)
    vis_ = np.ones((3, n, 2), dtype=bool)
    a = SC.schedule_a1(vis_, et, hours_per_day=8.0)
    for d in range(2):
        sl = slice(d * 1440, (d + 1) * 1440)
        assert ((a[:, sl] >= 0).sum(axis=1) <= 480).all()
    assert ((a >= 0).sum(axis=0) <= 2).all()
    for k in range(n):
        used = a[:, k][a[:, k] >= 0]
        assert len(used) == len(set(used))
    # 3 satellites x 8 h = 24 h of tracking per day, two antennas give 48 h available: all budgets used
    for d in range(2):
        sl = slice(d * 1440, (d + 1) * 1440)
        assert ((a[:, sl] >= 0).sum(axis=1) == 480).all()


def test_schedule_prefers_the_scarce_satellite_and_keeps_passes():
    et = 60.0 * np.arange(100)
    vis_ = np.zeros((2, 100, 1), dtype=bool)
    vis_[0, :] = True                       # satellite 0 always visible
    vis_[1, 40:60] = True                   # satellite 1 only in a short window
    a = SC.schedule_a1(vis_, et, hours_per_day=24.0)
    assert (a[1, 40:60] == 0).all()         # the scarce satellite gets the antenna in its window
    assert (a[0, 40:60] == -1).all()
    assert (a[0, :40] == 0).all() and (a[0, 60:] == 0).all()
    # passes are not fragmented: satellite 0 keeps the antenna from 0 to 40
    # a satellite that is never visible is never assigned
    vis2 = np.zeros((1, 10, 1), dtype=bool)
    assert (SC.schedule_a1(vis2, 60.0 * np.arange(10)) == -1).all()
    with pytest.raises(ValueError):
        SC.schedule_a1(vis_, et[:50])


def test_schedule_on_the_reference_arcs(meas_ctx, arcs, capsys):
    """Five reference satellites, 2 days: hours per day respected, no two satellites on one antenna at
    one epoch, and every scheduled epoch above the mask and not occulted (recomputed independently)."""
    names = list(arcs)
    et = arcs[names[0]][0]
    states = [arcs[n][1] for n in names]
    visible = np.stack([SC.a1_visibility(et, x, meas_ctx) for x in states])
    assign = SC.schedule_a1(visible, et, hours_per_day=8.0)
    day = ((et - et[0]) // 86400.0).astype(int)
    for d in np.unique(day):
        for s in range(len(names)):
            assert (assign[s, day == d] >= 0).sum() * 60.0 <= 8.0 * 3600.0 + 1e-9
    for k in range(len(et)):
        used = assign[:, k][assign[:, k] >= 0]
        assert len(used) == len(set(used))
    n_checked = 0
    for s, x in enumerate(states):
        for a_, stn in enumerate(meas_ctx.earth_stations):
            m = assign[s] == a_
            if not m.any():
                continue
            el = stn.elevation(et[m], x[m, :3], meas_ctx.earth, meas_ctx.itrf)
            assert (el >= stn.mask_rad - 1e-12).all()
            r_s, _ = stn.state(et[m], meas_ctx.earth, meas_ctx.itrf)
            assert V.segment_clear(r_s, x[m, :3], np.zeros(3), 1737.4).all()
            n_checked += int(m.sum())
    assert n_checked > 1000
    # satellites actually use their budget on most days
    assert (assign >= 0).sum() * 60.0 / 3600.0 / (2 * len(names)) > 2.0
    with capsys.disabled():
        print(f"\nschedule: {n_checked} scheduled epochs over 2 days for {len(names)} satellites; "
              f"mean tracked {(assign >= 0).sum() * 60.0 / 3600.0 / (2 * len(names)):.2f} h per satellite-day")


def test_masks_and_occultation_are_applied(meas_ctx, arcs):
    """A1 visibility vs a direct recomputation, and the Moon blocks some geometry with elevation above the mask."""
    et, x = arcs["s_elfo1"]
    v = SC.a1_visibility(et, x, meas_ctx)
    for k, stn in enumerate(meas_ctx.earth_stations):
        el = stn.elevation(et, x[:, :3], meas_ctx.earth, meas_ctx.itrf)
        r_s, _ = stn.state(et, meas_ctx.earth, meas_ctx.itrf)
        clear = V.segment_clear(r_s, x[:, :3], np.zeros(3), 1737.4)
        assert np.array_equal(v[:, k], (el >= stn.mask_rad) & clear)
        assert 0.1 < v[:, k].mean() < 0.9


def test_a4_visibility_matches_elevation(meas_ctx, arcs):
    et, x = arcs["s_elfo1"]
    v = SC.a4_visibility(et, x, meas_ctx)[:, 0]
    el = meas_ctx.lunar_stations[0].elevation(et, x[:, :3], meas_ctx.rot_pa, meas_ctx.pa_to_me)
    assert np.array_equal(v, el >= math.radians(5.0))


def test_subsample_and_builders(meas_ctx, arcs, et0):
    et, x = arcs["s_elfo1"]

    class R:        # a stand-in with the attributes of a PropagationResult
        pass
    r = R()
    r.et, r.states = et, x
    e5, x5 = SC.subsample(r, 300.0)
    assert len(e5) == (len(et) - 1) // 5 + 1 and np.array_equal(x5, x[::5])
    with pytest.raises(ValueError):
        SC.subsample(r, 90.0)
    blocks, assign = SC.build_a1(meas_ctx, et[:600], [x[:600]], ["s1"])
    assert blocks and all(b.kind in ("range", "range_rate") for b in blocks)
    assert sum(len(b.et) for b in blocks if b.kind == "range") == (assign >= 0).sum()
    b4 = SC.build_a4(meas_ctx, et[:600], [x[:600]], ["s1"])
    b2 = SC.build_a2(meas_ctx, et[:600], [x[:600]], ["s1"])
    assert all(b.kind == "pseudorange" for b in b2)
    _, x2 = arcs["s_elfo2"]
    b3 = SC.build_a3(et[:600], [x[:600], x2[:600]], ["s1", "s2"])
    assert {b.kind for b in b3} <= {"crosslink_range", "time_transfer"}
    assert b4 and b2 and b3


def test_crosslink_visibility_rules():
    a = np.array([[5000.0, 0, 0], [5000.0, 0, 0], [8000.0, 0, 0], [-4000.0, 0, 0]])
    b = np.array([[-5000.0, 0, 0], [5000.0, 9000.0, 0], [8000.0, 0, 25000.0], [-4000.0, 0, 3000.0]])
    out = M.crosslink_visible(a, b)
    # 0: through the Moon; 1: clear, 9000 km; 2: clear but 25000 km; 3: clear and short
    assert out.tolist() == [False, True, False, True]
    # grazing margin of 50 km: the chord passing 1780 km from the centre is blocked, 1790 km is clear
    assert not bool(M.crosslink_visible(np.array([-4000.0, 1780.0, 0]), np.array([4000.0, 1780.0, 0])))
    assert bool(M.crosslink_visible(np.array([-4000.0, 1790.0, 0]), np.array([4000.0, 1790.0, 0])))


def test_parameter_names_are_global_and_unique():
    ps = (PR.pa_rotation_parameters() + PR.earth_offset_parameters() + PR.sun_offset_parameters()
          + [PR.k2_parameter(), PR.gm_moon_parameter(), PR.srp_scale_parameter()]
          + PR.station_offset_parameters("DSS-25") + PR.eop_rotation_parameters()
          + PR.gnss_orbit_offset_parameters("G05") + [PR.gnss_clock_parameter("G05"), PR.range_bias_parameter("DSS-25")])
    names = [p.name for p in ps]
    assert len(names) == len(set(names))
    assert {"stn_DSS-25_x", "eop_rot_z", "gps_G05_y", "gps_G05_clk", "rbias_DSS-25", "earth_off_x", "pa_rot_x"} <= set(names)
    kinds = {p.kind for p in ps}
    assert {"station_offset", "eop_rotation", "gnss_orbit_offset", "gnss_clock", "range_bias"} <= kinds
    # forces re-exports the same objects
    assert F.Parameter is PR.Parameter and F.k2_parameter is PR.k2_parameter
    # the same name moves the Earth in the dynamics and in the measurements (see test_measurements): axis ordering agrees
    assert [p.axis for p in PR.earth_offset_parameters()] == [0, 1, 2]
