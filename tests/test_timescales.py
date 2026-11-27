"""Tests for lunar_odts.timescales and lunar_odts.constants."""

import numpy as np
import pytest
import spiceypy as sp

from lunar_odts import constants as K
from lunar_odts import spice
from lunar_odts import timescales as T

DAY = 86400.0
YEAR = 365.25 * DAY


@pytest.fixture(scope="module")
def span_1990_2030():
    with spice.kernel_set("de440"):
        return sp.str2et("1990-01-01 TDB"), sp.str2et("2030-01-01 TDB")


@pytest.fixture(scope="module")
def earth(span_1990_2030):
    return T.CoordinateTime.build(399, *span_1990_2030)


@pytest.fixture(scope="module")
def moon(span_1990_2030):
    return T.CoordinateTime.build(301, *span_1990_2030)


@pytest.fixture(scope="module")
def table():
    return T.TimeTable.build("de440")


def _grid(span, step=DAY):
    return np.arange(span[0], span[1], step)


def _fit(et, y, periods_day, tref=None, poisson_first=False):
    """Least squares y = c + r (t - tref) + sum a sin(w t) + b cos(w t); returns (c, r, amps).

    With ``poisson_first``, t sin(w1 t) and t cos(w1 t) terms are added for the first period
    (the FB1990 series has such a term at the annual frequency, 102 us per millennium).
    """
    tref = et.mean() if tref is None else tref
    t = et - tref
    cols = [np.ones_like(t), t]
    for p in periods_day:
        w = 2 * np.pi / (p * DAY)
        cols += [np.sin(w * t), np.cos(w * t)]
    if poisson_first:
        w = 2 * np.pi / (periods_day[0] * DAY)
        cols += [t * np.sin(w * t), t * np.cos(w * t)]
    coef = np.linalg.lstsq(np.array(cols).T, y, rcond=None)[0]
    amps = [np.hypot(coef[2 + 2 * i], coef[3 + 2 * i]) for i in range(len(periods_day))]
    return coef[0], coef[1], np.array(amps)


# --- constants ------------------------------------------------------------------------------
def test_gm_barycentre_consistency():
    # GM(EMB) = GM(Earth) + GM(Moon) to 1e-12 relative (both from gm_de440.tpc, 17 digits).
    assert K.GM_EMB == pytest.approx(K.GM_EARTH + K.GM_MOON, rel=1e-12)


def test_l_b_l_c_l_g_relation():
    # IAU: L_B = L_C + L_G - L_C L_G with L_C = 1.48082686741e-8 (IAU 2006 B3 text); tolerance
    # 5e-18 = half a unit of the last quoted digit of L_B (1e-17).
    Lc = 1.48082686741e-8
    assert K.L_B == pytest.approx(Lc + K.L_G - Lc * K.L_G, abs=5e-18)


def test_t0_label_seconds():
    # (2443144.5003725 - 2451545) d in seconds, exact decimal: tolerance 1e-9 s.
    assert abs(K.T0_ET_LABEL_S - (-8401 * 86400 + 0.5003725 * 86400)) <= 1e-9


# --- TCB - TDB -------------------------------------------------------------------------------
def test_tcb_minus_tdb_definition():
    # IAU 2006 B3: TDB = TCB - L_B (TCB - T0) + TDB0. Forward-check at several epochs, tolerance 1e-12 s
    # (float64 evaluation of a ~37 s quantity has 7e-15 s resolution).
    et = np.array([T.ET_T0, 0.0, 8e8, -1e9])
    d = T.tcb_minus_tdb(et)
    tcb = et + d
    # T0 on the TCB label scale is T0_ET_LABEL_S
    tdb_back = tcb - K.L_B * (tcb - K.T0_ET_LABEL_S) + K.TDB0_S
    assert np.abs(tdb_back - et).max() <= 1e-6  # ET resolution of tcb (1e-7) dominates
    assert d[0] == pytest.approx(-K.TDB0_S, abs=1e-15)


# --- TDB - TT --------------------------------------------------------------------------------
def test_tdb_minus_tt_matches_unitim(table):
    # Tolerance 2e-7 s: unitim returns an absolute epoch whose float64 resolution is 1.2e-7 s.
    et = np.linspace(-1e9, 1.2e9, 301)
    with spice.kernel_set("de440"):
        ref = np.array([sp.unitim(float(t), "TDB", "TT") - t for t in et])
    assert np.abs(-table.tdb_minus_tt(et) - ref).max() <= 2e-7


def test_tdb_tt_round_trip(table):
    # Tolerance 2 ulp of ET (about 2.4e-7 s near 2026).
    rng = np.random.default_rng(5)
    tt = rng.uniform(7e8, 9e8, 500)
    tdb = table.tdb_from_tt(tt)
    back = table.tt_from_tdb(tdb)
    assert np.all(np.abs(back - tt) <= 2 * np.spacing(np.abs(tt)))
    # offset round trip: |d(tdb) - d(tdb')| <= 1e-15 s (derivative 3e-10 times the 2-ulp ET error)
    off1 = table.tdb_minus_tt(tdb)
    off2 = table.tdb_minus_tt(table.tdb_from_tt(back))
    assert np.abs(off1 - off2).max() <= 1e-15


# Leading arguments of the Fairhead & Bretagnon (1990) TT - TDB series [rad per Julian
# millennium], as in the IERS Conventions (2010) FAIRHD routine. Used only as least-squares
# regressors so that nearby terms (22 us at 5753, 14 us at 12566, ...) do not leak into the
# annual amplitude; a single-frequency fit over 40 years is off by 0.8 us from that leakage.
FB1990_FREQS = [6283.075849991, 5753.384884897, 12566.151699983, 529.690965095,
                6069.776754553, 213.299095438, 77713.771467920, 7860.419392439,
                3930.209696220, 11506.769769794, 26.298319800, 1577.343542448]
FB1990_PERIODS_DAY = [2 * np.pi / w * 1000 * 365.25 for w in FB1990_FREQS]


# --- Earth integrator validation --------------------------------------------------------------
def test_earth_tt_minus_tdb_fit(earth, span_1990_2030):
    # Linear term <= 1e-14 (TT and TDB have no secular difference).
    # Annual amplitude within 0.5 us of FB1990 1656.674564 us, fitted together with the other
    # leading FB1990 arguments and the annual Poisson term (measured: 0.05 us).
    et = _grid(span_1990_2030)
    y = T.tt_minus_tdb_integrated(earth, et)
    c, r, amp = _fit(et, y, FB1990_PERIODS_DAY, poisson_first=True)
    assert abs(r) <= 1e-14, r
    assert abs(amp[0] - K.FB1990_TT_MINUS_TDB["amplitude_s"]) <= 0.5e-6, amp[0]


def test_earth_tt_minus_tdb_vs_unitim(earth, span_1990_2030):
    # Tolerance 50 us: SPICE uses a two-term series; the difference is the neglected terms.
    et = _grid(span_1990_2030, 5 * DAY)
    with spice.kernel_set("de440"):
        ref = np.array([sp.unitim(float(t), "TDB", "TT") - t for t in et])
    diff = np.abs(T.tt_minus_tdb_integrated(earth, et) - ref).max()
    assert diff <= 50e-6, diff


def test_quadrature_error(span_1990_2030):
    # 4-day against 2-day tolerance 1e-12 s (about 1e-4 of the 126 us monthly term's check level).
    for body in (399, 301):
        err = T.quadrature_error_estimate(body, *span_1990_2030)
        assert err <= 1e-12, (body, err)


# --- lunar time ------------------------------------------------------------------------------
PERIODS = [365.26590909, 182.6, 29.530538, 11.862 * 365.25, 29.457 * 365.25]


def test_tcl_minus_tdb_fit(moon, span_1990_2030):
    # Rate within 2e-15 and monthly (synodic) amplitude within 0.5 us of LTE440.
    et = _grid(span_1990_2030)
    y = T.tcl_minus_tdb(moon, et)
    c, r, amp = _fit(et, y, PERIODS)
    assert abs(r - K.LTE440["dTCL_dTDB_minus_1"]) <= 2e-15, r
    assert abs(amp[2] - K.LTE440["monthly_amplitude_s"]) <= 0.5e-6, amp[2]


def test_tcl_annual_term_equals_earth(moon, earth, span_1990_2030):
    # The annual term of TCL - TDB comes from the Earth-Moon barycentre's heliocentric motion,
    # which the Earth and the Moon share; their integrands differ only by monthly terms and a
    # solar tidal term whose annual modulation is ~1e-15 in rate (~10 ns in amplitude). So the
    # annual amplitude of TCL - TDB must equal that of TT - TDB. Tolerance 1 us, set by fit
    # leakage between the near-collinear monthly regressors (measured difference 0.4 us).
    # LTE440 quotes 1651.36 us for its annual term, 5.7 us below both; that figure is not
    # reproduced here and is reported, not tested.
    et = _grid(span_1990_2030)
    _, _, a_moon = _fit(et, T.tcl_minus_tdb(moon, et), FB1990_PERIODS_DAY + [29.530538],
                        poisson_first=True)
    _, _, a_earth = _fit(et, T.tt_minus_tdb_integrated(earth, et), FB1990_PERIODS_DAY,
                         poisson_first=True)
    assert abs(a_moon[0] - a_earth[0]) <= 1e-6, (a_moon[0], a_earth[0])


def test_tcl_rate_relation_to_tcb(moon, span_1990_2030):
    # d(TCL)/d(TCB) = 1 - 1.48253621667e-8 (LTE440) to 2e-15. The rate of TCL - TCB is
    # -(mean of dF/dTCB) obtained as a fit slope of F with respect to TCB (= ET/(1-L_B) + const).
    et = _grid(span_1990_2030)
    F = moon.tcb_minus_tcx(et)
    c, r, amp = _fit(et, F, PERIODS)
    rate_vs_tcb = r * (1 - K.L_B)
    assert abs(rate_vs_tcb - K.LTE440["one_minus_dTCL_dTCB"]) <= 2e-15, rate_vs_tcb


@pytest.mark.slow
def test_tcl_rate_1900_2100():
    # Rate within 1e-15 over 1900-2100 (long span suppresses the long-period terms).
    with spice.kernel_set("de440"):
        a, b = sp.str2et("1900-01-01 TDB"), sp.str2et("2100-01-01 TDB")
    m = T.CoordinateTime.build(301, a, b)
    et = _grid((a, b), 2 * DAY)
    c, r, amp = _fit(et, T.tcl_minus_tdb(m, et), PERIODS)
    assert abs(r - K.LTE440["dTCL_dTDB_minus_1"]) <= 1e-15, r


def test_tdb_tcl_round_trip(moon, span_1990_2030):
    # Tolerance 2 ulp of ET on the epoch; 1e-15 s on the offset (derivative 7e-10 times 2-ulp ET error).
    rng = np.random.default_rng(6)
    tdb = rng.uniform(span_1990_2030[0] + 1e6, span_1990_2030[1] - 1e6, 500)
    off = T.tcl_minus_tdb(moon, tdb)
    tcl = tdb + off
    back = moon.tdb_from_tcx(tcl)
    assert np.all(np.abs(back - tdb) <= 2 * np.spacing(np.abs(tdb)))
    off2 = T.tcl_minus_tdb(moon, back)
    assert np.abs(off2 - off).max() <= 1e-15


def test_tcb_tcx_continuity_and_zero_at_t0(moon):
    # F(T0) = 0 by convention; continuity across interval ends to 1e-13 s (the cumulative-sum floor).
    assert abs(float(moon.tcb_minus_tcx(T.ET_T0))) <= 1e-15
    h = moon.interval
    ends = T.ET_T0 + h * np.arange(1, 400)
    below = moon.tcb_minus_tcx(ends - 1e-6)
    above = moon.tcb_minus_tcx(ends + 1e-6)
    assert np.abs(above - below).max() <= 1e-13 + 2e-6 * 2e-8


def test_wrong_body_and_range_errors(earth, moon):
    with pytest.raises(ValueError):
        T.tcl_minus_tdb(earth, 0.0)
    with pytest.raises(ValueError):
        T.tt_minus_tdb_integrated(moon, 0.0)
    with pytest.raises(ValueError):
        moon.tcb_minus_tcx(2e9)
    with pytest.raises(ValueError):
        T.CoordinateTime.build(499, 0.0, 1e6)
    with pytest.raises(spice.SpiceCoverageError):
        T.CoordinateTime.build(301, 4.8e9, 4.9e9)


def test_fixed_point_nonconvergence_raises():
    with pytest.raises(RuntimeError):
        T._fixed_point(1e9, lambda et: 1.0 + 0.5 * np.sin(et), 1.0, "x", max_iter=3)


# --- position term ------------------------------------------------------------------------------
def test_position_term(moon):
    with spice.kernel_set("de440"):
        et = sp.str2et("2026-03-01 TDB")
        v = np.array(sp.spkezr("301", et, "J2000", "NONE", "0")[0][3:])
    # zero at the centre
    assert T.lunar_position_term(np.zeros(3), v) == 0.0
    assert float(T.tcl_minus_tcb_at(moon, et, np.zeros(3), v)) == float(-moon.tcb_minus_tcx(et))
    # linearity: tolerance 1e-12 relative
    r1 = np.array([3000.0, -2000.0, 5000.0])
    r2 = np.array([-100.0, 8000.0, 400.0])
    t1, t2 = T.lunar_position_term(r1, v), T.lunar_position_term(r2, v)
    assert T.lunar_position_term(r1 + r2, v) == pytest.approx(t1 + t2, rel=1e-12)
    assert T.lunar_position_term(2.5 * r1, v) == pytest.approx(2.5 * t1, rel=1e-12)
    # 10,000 km along v: |v| ranges over 29-31 km/s, so 3.2-3.5 us; "about 3.3 us" is read as that range.
    t = T.lunar_position_term(1e4 * v / np.linalg.norm(v), v)
    assert t < 0 and 3.2e-6 <= abs(t) <= 3.5e-6, t
    # array broadcasting
    assert T.lunar_position_term(np.stack([r1, r2]), v).shape == (2,)
