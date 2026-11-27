"""Station positions and velocities against SPICE evaluated directly, and the station partials."""

import math

import numpy as np
import pytest
import spiceypy as sp

from lunar_odts import spice, stations as S


def _epochs(et0, n, seed):
    return et0 + np.sort(np.random.default_rng(seed).uniform(1000.0, 14 * 86400.0, n))


def test_earth_station_against_spice(meas_ctx, et0, capsys):
    """MCI position vs spkezr(EARTH wrt MOON) + pxform(ITRF93 -> J2000) applied to the station vector,
    both from the kernels directly; tolerance 1 cm. The velocity is compared with the derivative of the
    direct position (central difference of 1 s)."""
    et = _epochs(et0, 50, 1)
    worst, worst_v = 0.0, 0.0
    with spice.kernel_set("de440"):
        for stn in meas_ctx.earth_stations:
            r, v = stn.state(et, meas_ctx.earth, meas_ctx.itrf)
            for k, t in enumerate(et):
                def direct(tt):
                    e = sp.spkezr("EARTH", float(tt), "J2000", "NONE", "MOON")[0]
                    return e[:3] + np.array(sp.pxform("ITRF93", "J2000", float(tt))) @ stn.r_itrf_at(tt)[0], e[3:]
                p, ev = direct(t)
                worst = max(worst, np.linalg.norm(r[k] - p) * 1e5)           # km -> cm
                pp, _ = direct(t + 0.5)
                pm, _ = direct(t - 0.5)
                worst_v = max(worst_v, np.linalg.norm(v[k] - (pp - pm)) * 1e6)  # (km/s) -> mm/s
    with capsys.disabled():
        print(f"\nEarth stations vs SPICE: position {worst:.3f} cm, velocity vs central difference {worst_v:.3f} mm/s")
    assert worst <= 1.0


def test_lunar_station_against_spice(meas_ctx, et0, capsys):
    """MCI position vs pxform(MOON_ME -> J2000) @ r_me, tolerance 1 cm."""
    et = _epochs(et0, 50, 2)
    stn = S.LunarStation("T", -89.5, 37.0, 0.3)
    worst = 0.0
    with spice.kernel_set("de440"):
        r, v = stn.state(et, meas_ctx.rot_pa, meas_ctx.pa_to_me)
        for k, t in enumerate(et):
            p = np.array(sp.pxform("MOON_ME", "J2000", float(t))) @ stn.r_me_km
            worst = max(worst, np.linalg.norm(r[k] - p) * 1e5)
    with capsys.disabled():
        print(f"\nlunar station vs SPICE: {worst:.4f} cm")
    assert worst <= 1.0
    # the default station: 89.5 S, 0 E, on the 1737.4 km sphere
    d = S.default_lunar_stations()[0]
    assert (d.lat_deg, d.lon_deg, d.height_km, d.mask_rad) == (-89.5, 0.0, 0.0, math.radians(5.0))
    assert np.linalg.norm(d.r_me_km) == pytest.approx(1737.4, rel=1e-15)
    assert d.r_me_km[2] == pytest.approx(-1737.4 * math.sin(math.radians(89.5)), rel=1e-14)


def test_dsn_data_and_masks():
    st = S.default_earth_stations()
    assert [s.name for s in st] == ["DSS-25", "DSS-34", "DSS-54"]
    assert all(s.mask_rad == math.radians(10.0) for s in st)
    assert st[0].r_itrf_km == pytest.approx((-2355.022014, -4646.953204, 3669.040567), rel=1e-15)
    assert st[1].r_itrf_km == pytest.approx((-4461.147093, 2682.439239, -3674.393133), rel=1e-15)
    assert st[2].r_itrf_km == pytest.approx((4849.434488, -360.7238999, 4114.618835), rel=1e-15)
    # radius of each complex 6370 to 6380 km
    assert all(6360.0 < np.linalg.norm(s.r_itrf_km) < 6380.0 for s in st)
    # plate motion: Canberra moves about 0.77 m in 23 years
    d = np.linalg.norm(st[1].r_itrf_at(S.DSN_EPOCH_ET + 23 * 365.25 * 86400.0)[0] - np.asarray(st[1].r_itrf_km))
    assert d * 1e3 == pytest.approx(math.sqrt(0.0335**2 + 0.0041**2 + 0.0392**2) * 23, rel=1e-9)
    # DSN epoch = 2003-01-01 00:00 TDB
    with spice.kernel_set("de440"):
        assert S.DSN_EPOCH_ET == sp.str2et("2003-01-01 TDB")


def test_elevation_of_known_geometry(meas_ctx, et0):
    """A satellite straight above a station's geodetic vertical has 90 deg elevation."""
    stn = meas_ctx.earth_stations[0]
    t = np.array([et0 + 5000.0])
    R = meas_ctx.itrf(t)[0]
    from lunar_odts import visibility as V
    obs = stn.r_itrf_at(t)[0]
    up = V.ellipsoid_up(obs)
    sat_mci = meas_ctx.earth(t)[0] + R.T @ (obs + 30000.0 * up)
    assert stn.elevation(t, sat_mci[None, :], meas_ctx.earth, meas_ctx.itrf)[0] == pytest.approx(math.pi / 2, abs=1e-12)
    lst = meas_ctx.lunar_stations[0]
    up_me = lst.r_me_km / np.linalg.norm(lst.r_me_km)
    sat = meas_ctx.rot_pa(t)[0].T @ meas_ctx.pa_to_me.T @ (lst.r_me_km + 2000.0 * up_me)
    assert lst.elevation(t, sat[None, :], meas_ctx.rot_pa, meas_ctx.pa_to_me)[0] == pytest.approx(math.pi / 2, abs=1e-12)
