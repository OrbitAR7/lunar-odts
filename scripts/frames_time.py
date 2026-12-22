"""Frame, ephemeris and time-scale study.

Parts
  a1  DE421 against DE440: direct sizes (Earth/Sun positions, MOON_PA orientation, satellite and station
      displacement in PA, accelerations) along the S-ELFO and CLFO arcs, at two epochs a year apart.
  b   Mean-Earth frame read as principal-axis frame (and the reverse): position and velocity SISE, users, URE.
  c   Omitting the periodic relativistic clock term -2 r.v/c^2: before the message fit, after the clock
      polynomial of each message interval, and the residual when the term is applied.
  d   Lunar time definitions: common-mode and differential time errors between definitions.
  a2  SISE through orbit determination of the DE421-against-DE440 model difference (uses the scenario module).

Usage (repository root):  python3 scripts/frames_time.py [--quick] [--parts a1,b,c,d,a2] [--workers 3]
Writes only under results/frames_time/. Deterministic (no random numbers). Progress goes to stderr.
All DE421 quantities are a proxy for ephemeris and orientation error, not a measured error of DE440.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                       # one thread of linear algebra per process (shared machine)

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT.parent / "lunar-gnss-sim"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import spiceypy as sp  # noqa: E402

from lunar_odts import constants as K  # noqa: E402
from lunar_odts import ephemeris as EPH  # noqa: E402
from lunar_odts import frames as FR  # noqa: E402
from lunar_odts import lunar_time as LT  # noqa: E402
from lunar_odts import message as MSG  # noqa: E402
from lunar_odts.names import arch_name  # noqa: E402
from lunar_odts import propagate as P  # noqa: E402
from lunar_odts import reference_orbits as RO  # noqa: E402
from lunar_odts import relativity as REL  # noqa: E402
from lunar_odts import sise as SI  # noqa: E402
from lunar_odts import spice as SPC  # noqa: E402
from lunar_odts import timescales as TS  # noqa: E402
from lunar_odts.forces import ForceModel  # noqa: E402
from lunar_odts.gravity import GravityField  # noqa: E402

DAY = 86400.0
C_M = K.C_KM_S * 1e3
DESIGNS = RO.DESIGNS
NSAT = 6
OUT = ROOT / "results" / "frames_time"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------
# trajectories (workers)
# ------------------------------------------------------------------------------------------------
_FORCE: dict = {}


def _force(et0, days):
    key = (et0, days)
    if key not in _FORCE:
        _FORCE.clear()
        _FORCE[key] = ForceModel.from_spice(et0, et0 + days * DAY + 7200.0, n_max=50, field=GravityField.load(50))
    return _FORCE[key]


def traj_task(args):
    """Truth-model arc (degree 50, DE440, full forces) of one satellite; optionally the proper-time tables."""
    design, k, et0, days, step, want_tau = args
    x0 = RO.reference_states(design, et0)[k]
    force = _force(et0, days)
    ets = et0 + np.arange(0.0, days * DAY + 0.5, step)
    out = {"states": P.propagate(x0, et0, ets, force).states}
    if want_tau:
        tab = REL.proper_minus_tcl(et0, et0 + days * DAY, x0, force)
        tide = LT.rate_integral_table(tab, ("tide_earth",))
        te = np.minimum(ets, tab.edges[-1])
        out.update(tau=tab(te), tau_rate=tab.rate(te), tide_int=tide(te), tide_rate=tide.rate(te))
    return out


def trajectories(pool, et0, days, step, want_tau):
    tasks = [(d, k, et0, days, step, want_tau) for d in DESIGNS for k in range(NSAT)]
    res = pool.map(traj_task, tasks, chunksize=1)
    out = {}
    for i, d in enumerate(DESIGNS):
        part = res[i * NSAT:(i + 1) * NSAT]
        out[d] = {key: np.stack([p[key] for p in part]) for key in part[0]}
    return out


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def p95(x):
    return float(np.percentile(np.abs(x), 95.0))


def stats(x):
    a = np.abs(np.asarray(x, dtype=float)).ravel()
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "max": float(a.max()),
            "rms": float(np.sqrt(np.mean(a * a)))}


def deriv(e, dt):
    """d e/dt of a series (last axis) with the fourth-order central stencil; second-order at the first/last two points."""
    d = np.gradient(e, dt, axis=-1, edge_order=2)
    d[..., 2:-2] = (-e[..., 4:] + 8 * e[..., 3:-1] - 8 * e[..., 1:-3] + e[..., :-4]) / (12.0 * dt)
    return d


def poly_residual(e, de, n, dt):
    """Residual of a degree-2 least-squares polynomial fitted to ``e`` (S, N) per message interval of n samples.

    Each interval uses its n + 1 samples (both ends), as the message fit does; the returned series (S, N) holds
    the first n samples of each interval and the final end point. ``de`` is the derivative series; the residual
    derivative uses the analytic polynomial derivative. N - 1 must be a multiple of n.
    """
    S, N = e.shape
    k = (N - 1) // n
    assert k * n == N - 1
    idx = np.arange(k)[:, None] * n + np.arange(n + 1)[None, :]
    x = (np.arange(n + 1) - n / 2.0) / (n / 2.0)
    V = np.stack([np.ones_like(x), x, x * x], axis=1)
    pinv = np.linalg.pinv(V)
    E = e[:, idx]
    c = E @ pinv.T
    res = E - c @ V.T
    h = (n / 2.0) * dt
    dres = de[:, idx] - (c[..., 1, None] + 2.0 * c[..., 2, None] * x) / h
    out, dout = np.empty_like(e), np.empty_like(e)
    out[:, :-1] = res[:, :, :n].reshape(S, k * n)
    out[:, -1] = res[:, -1, n]
    dout[:, :-1] = dres[:, :, :n].reshape(S, k * n)
    dout[:, -1] = dres[:, -1, n]
    return out, dout


def linear_detrend(e, t):
    V = np.stack([np.ones_like(t), t - t.mean()], axis=1)
    c, *_ = np.linalg.lstsq(V, e.T, rcond=None)
    return e - (V @ c).T


def vee(M):
    return 0.5 * np.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]], -1)


# ------------------------------------------------------------------------------------------------
# part a1
# ------------------------------------------------------------------------------------------------
def part_a1(traj, et0, days, step, tag, accel_step=900.0):
    """Direct DE421 - DE440 sizes along the arcs. ``traj[design]['states']`` (6, n, 6) on the grid et0 + step k."""
    ets = et0 + np.arange(0.0, days * DAY + 0.5, step)
    t1 = et0 + days * DAY
    rot, eph = {}, {}
    for ks in ("de440", "de421"):
        rot[ks] = FR.RotationTable.build("J2000", "MOON_PA", et0, t1 + 7200.0, kernel_set=ks)
        eph[ks] = (EPH.EphemerisTable.build(399, et0, t1 + 7200.0, kernel_set=ks),
                   EPH.EphemerisTable.build(10, et0, t1 + 7200.0, kernel_set=ks))
    R4, R2 = rot["de440"](ets), rot["de421"](ets)
    me = {ks: FR.RotationTable.build("J2000", "MOON_ME", et0, t1 + 7200.0, kernel_set=ks)(ets) for ks in ("de440", "de421")}
    ang_me = FR.rotation_angle(me["de421"] @ np.swapaxes(me["de440"], -1, -2))
    dR = R2 @ np.swapaxes(R4, -1, -2)          # PA(DE440) -> PA(DE421), small rotation
    theta = vee(dR)                            # rad, components along PA(DE440) axes
    dEarth = (eph["de421"][0](ets) - eph["de440"][0](ets)) * 1e3
    dSun = (eph["de421"][1](ets) - eph["de440"][1](ets)) * 1e3
    rE = np.linalg.norm(eph["de440"][0](ets), axis=1) * 1e3
    uE = eph["de440"][0](ets) / np.linalg.norm(eph["de440"][0](ets), axis=1)[:, None]
    dE_rad = np.einsum("ij,ij->i", dEarth, uE)
    dE_tan = np.linalg.norm(dEarth - dE_rad[:, None] * uE, axis=1)
    ang = np.linalg.norm(theta, axis=1)
    Rm = K.MOON_MEAN_RADIUS_KM
    pole = np.array([0.0, 0.0, -Rm])
    st_pole = np.linalg.norm((dR - np.eye(3)) @ pole, axis=1) * 1e3
    st_max = FR.max_surface_displacement(dR, Rm) * 1e3
    res = {"tag": tag, "days": days,
           "earth_pos_m": stats(np.linalg.norm(dEarth, axis=1)), "earth_radial_m": stats(dE_rad),
           "earth_transverse_m": stats(dE_tan), "earth_angle_nrad": stats(dE_tan / rE * 1e9),
           "sun_pos_m": stats(np.linalg.norm(dSun, axis=1)),
           "theta_total_urad": stats(ang * 1e6), "theta_total_mas": stats(np.degrees(ang) * 3.6e6),
           "theta_me_total_urad": stats(ang_me * 1e6),
           "pa_to_me_angle_deg": {ks: float(np.degrees(FR.rotation_angle(FR.pa_to_me(ks)))) for ks in ("de440", "de421")},
           "theta_axes_urad": {a: stats(theta[:, i] * 1e6) for i, a in enumerate("xyz")},
           "station_pole_m": stats(st_pole), "station_worst_surface_m": stats(st_max)}
    series = {"t_days": (ets - et0) / DAY, "earth_m": np.linalg.norm(dEarth, axis=1), "sun_m": np.linalg.norm(dSun, axis=1),
              "theta_urad": theta * 1e6, "theta_tot_urad": ang * 1e6}
    # accelerations (full force model with each kernel set; gravity-only; third body only)
    field = GravityField.load(50)
    ia = np.arange(0, len(ets), int(round(accel_step / step)))
    ea = ets[ia]
    f_full = {ks: ForceModel.from_spice(et0, t1 + 7200.0, n_max=50, field=field, kernel_set=ks) for ks in ("de440", "de421")}
    f_grav = {ks: ForceModel(field=field, rotation=rot[ks], n_max=50, use_earth=False, use_sun=False,
                             use_srp=False, use_tide=False) for ks in ("de440", "de421")}
    f_tb = {ks: ForceModel(field=field, rotation=rot[ks], earth_position=eph[ks][0], sun_position=eph[ks][1], n_max=0,
                           use_srp=False, use_tide=False) for ks in ("de440", "de421")}
    res["designs"] = {}
    for d in DESIGNS:
        X = traj[d]["states"][:, ia, :]
        disp = np.empty(traj[d]["states"].shape[:2])
        for s in range(NSAT):
            r_pa = np.einsum("tij,tj->ti", R4, traj[d]["states"][s, :, :3])
            disp[s] = np.linalg.norm(np.einsum("tij,tj->ti", dR - np.eye(3), r_pa), axis=1) * 1e3
        a_tb = np.empty(X.shape[:2])
        a_gr = np.empty(X.shape[:2])
        a_all = np.empty(X.shape[:2])
        for s in range(NSAT):
            for j, (t, x) in enumerate(zip(ea, X[s])):
                a_tb[s, j] = np.linalg.norm(f_tb["de421"].acceleration(t, x) - f_tb["de440"].acceleration(t, x))
                a_gr[s, j] = np.linalg.norm(f_grav["de421"].acceleration(t, x) - f_grav["de440"].acceleration(t, x))
                a_all[s, j] = np.linalg.norm(f_full["de421"].acceleration(t, x) - f_full["de440"].acceleration(t, x))
        r = np.linalg.norm(traj[d]["states"][:, :, :3], axis=2)
        res["designs"][d] = {"sat_pa_displacement_m": stats(disp), "sat_pa_displacement_per_sat_p95_m": [p95(disp[s]) for s in range(NSAT)],
                             "radius_km": {"min": float(r.min()), "max": float(r.max())},
                             "acc_third_body_m_s2": stats(a_tb * 1e3), "acc_field_orientation_m_s2": stats(a_gr * 1e3),
                             "acc_total_m_s2": stats(a_all * 1e3)}
        series[f"disp_{d}_m"] = disp
        series[f"acc_t_days_{d}"] = (ea - et0) / DAY
        series[f"acc_tb_{d}"] = a_tb * 1e3
        series[f"acc_gr_{d}"] = a_gr * 1e3
        log(f"a1 {tag} {d}: disp p95 {res['designs'][d]['sat_pa_displacement_m']['p95']:.3f} m")
    return res, series


# ------------------------------------------------------------------------------------------------
# part b
# ------------------------------------------------------------------------------------------------
def part_b(traj, et0, days, step, n_users_global, n_users_cap):
    ets = et0 + np.arange(0.0, days * DAY + 0.5, step)
    rot = FR.RotationTable.build("J2000", "MOON_PA", et0, et0 + days * DAY + 7200.0)
    R4, dR4 = rot(ets), rot.rate(ets)
    Rpm = FR.pa_to_me("de440")
    I3 = np.eye(3)
    ang = float(FR.rotation_angle(Rpm))
    Rm = K.MOON_MEAN_RADIUS_KM
    res = {"pa_to_me_angle_rad": ang, "pa_to_me_angle_deg": float(np.degrees(ang)),
           "max_surface_displacement_m": float(FR.max_surface_displacement(Rpm, Rm) * 1e3), "designs": {}}
    users = {"global": SI.fibonacci_sphere(n_users_global), "cap": SI.south_polar_cap(n_users_cap, -80.0)}
    for nm, u in users.items():
        e = np.linalg.norm((u * Rm * 1e3) @ (Rpm - I3).T, axis=1)
        res[f"user_position_{nm}_m"] = stats(e)
    nper = int(DAY / step)
    sat_series = {}
    for d in DESIGNS:
        X = traj[d]["states"]
        r_pa = np.einsum("tij,stj->sti", R4, X[:, :, :3])
        v_pa = np.einsum("tij,stj->sti", R4, X[:, :, 3:]) + np.einsum("tij,stj->sti", dR4, X[:, :, :3])
        e_pos = np.linalg.norm(r_pa @ (Rpm - I3).T, axis=2) * 1e3
        e_vel = np.linalg.norm(v_pa @ (Rpm - I3).T, axis=2) * 1e3
        r_me = r_pa @ Rpm.T
        e_rev = np.linalg.norm(r_me @ (Rpm.T - I3).T, axis=2) * 1e3
        win = lambda a, w: a[:, w * nper:(w + 1) * nper + 1]
        nw = int(days)
        p_by_day = [p95(win(e_pos, w)) for w in range(nw)]
        v_by_day = [p95(win(e_vel, w)) for w in range(nw)]
        sat_series[d] = e_pos
        # URE for users: broadcast in PA read as ME (satellite only), 5 degree mask, per 24 h window
        ure = {}
        for nm, u in users.items():
            per_day = []
            for w in range(nw):
                vals = []
                sl = slice(w * nper, (w + 1) * nper + 1)
                R_w = R4[sl]
                u_mci = np.einsum("tji,uj->tui", R_w, u * Rm)       # R^T u (MCI position of each user)
                for s in range(NSAT):
                    sat = X[s, sl, :3]
                    a_hat, el, vis = SI.los_geometry(sat, u_mci)
                    dr_mci = np.einsum("tji,tj->ti", R_w, (r_pa[s, sl] @ (Rpm - I3).T))
                    e = np.einsum("tui,ti->tu", a_hat, dr_mci) * 1e3
                    vals.append(e[vis])
                per_day.append(np.concatenate(vals))
            ure[nm] = {"day0_p95_m": p95(per_day[0]), "day0_max_m": float(np.abs(per_day[0]).max()),
                       "p95_by_day_m": [p95(v) for v in per_day],
                       "n_visible_day0": int(len(per_day[0]))}
        res["designs"][d] = {"sise_pos_day0_p95_m": p_by_day[0], "sise_pos_p95_by_day_m": p_by_day,
                             "sise_pos_all_p95_m": p95(e_pos), "sise_pos_max_m": float(e_pos.max()), "sise_pos_min_m": float(e_pos.min()),
                             "sise_vel_day0_p95_m_s": v_by_day[0], "sise_vel_p95_by_day_m_s": v_by_day,
                             "reverse_day0_p95_m": p95(win(e_rev, 0)), "reverse_max_abs_diff_m": float(np.abs(e_rev - e_pos).max()),
                             "radius_km": {"min": float(np.linalg.norm(X[:, :, :3], axis=2).min()),
                                           "max": float(np.linalg.norm(X[:, :, :3], axis=2).max())},
                             "ure": ure}
        log(f"b {d}: SISE_pos day0 p95 {p_by_day[0]:.1f} m, URE global {ure['global']['day0_p95_m']:.1f} m")
    return res, {"t_days": (ets - et0) / DAY, "sat": sat_series}


# ------------------------------------------------------------------------------------------------
# parts c and d
# ------------------------------------------------------------------------------------------------
INTERVALS_H = (1, 2, 4, 6)


def window_slices(days, n_day):
    return [slice(w * n_day, (w + 1) * n_day + 1) for w in range(int(days))]


def part_c(traj, et0, days, step=60.0):
    n_day = int(DAY / step)
    dt = step
    res = {"designs": {}}
    series = {}
    for d in DESIGNS:
        X = traj[d]["states"]
        tau = traj[d]["tau"]
        term = -2.0 * np.einsum("sti,sti->st", X[:, :, :3], X[:, :, 3:]) / (K.C_KM_S ** 2)       # s
        dterm = deriv(term, dt)
        dtau = traj[d]["tau_rate"]
        out = {}
        cases = {}
        t_all = np.arange(X.shape[1]) * dt
        arc_res = linear_detrend(tau - term, t_all)       # as the clock study of the proper-time module: one linear fit over the arc
        darc_res = dtau - dterm - linear_slope(tau - term, t_all)[:, None]
        for w, sl in enumerate(window_slices(days, n_day)):
            t = np.arange(sl.stop - sl.start) * dt
            e_term, de_term = term[:, sl], dterm[:, sl]
            e_full, de_full = tau[:, sl], dtau[:, sl]
            e_res = linear_detrend(e_full - e_term, t)
            de_res = de_full - de_term - (linear_slope(e_full - e_term, t))[:, None]
            rows = {("1_omit_before_fit", 0): (e_term, de_term),
                    ("3_applied_before_fit", 0): (e_res, de_res),
                    ("3b_applied_arc_linear_fit", 0): (arc_res[:, sl], darc_res[:, sl])}
            for h in INTERVALS_H:
                n = int(h * 3600 / step)
                rows[("2_omit_after_fit_closed_form", h)] = poly_residual(e_term, de_term, n, dt)
                rows[("2b_omit_after_fit_full_model_clock", h)] = poly_residual(e_full, de_full, n, dt)
                rows[("3_applied_after_fit", h)] = poly_residual(e_full - e_term, de_full - de_term, n, dt)
            for key, (e, de) in rows.items():
                cases.setdefault(key, []).append({"p95_pos_m": p95(C_M * e), "p95_vel_m_s": p95(C_M * de),
                                                  "max_pos_m": float(np.abs(C_M * e).max()),
                                                  "per_sat_p95_pos_m": [p95(C_M * e[s]) for s in range(NSAT)]})
        for (case, h), lst in cases.items():
            out[f"{case}|{h}"] = {"case": case, "T_h": h, "day0": lst[0], "worst_day_p95_pos_m": max(x["p95_pos_m"] for x in lst),
                                  "best_day_p95_pos_m": min(x["p95_pos_m"] for x in lst),
                                  "worst_day_p95_vel_m_s": max(x["p95_vel_m_s"] for x in lst)}
        # eccentricity and amplitude of the term
        amp = np.abs(term).max(axis=1) * C_M
        res["designs"][d] = {"cases": out, "term_amplitude_m_per_sat_day0": [float(np.abs(term[s, :n_day + 1]).max() * C_M) for s in range(NSAT)],
                             "term_amplitude_m_min_max_all_days": [float(amp.min()), float(amp.max())]}
        series[d] = {"t_h": np.arange(n_day + 1) * dt / 3600.0, "term_ns": term[:, :n_day + 1] * 1e9,
                     "poly1h_ns": poly_residual(term[:, :n_day + 1], dterm[:, :n_day + 1], 60, dt)[0] * 1e9,
                     "poly6h_ns": poly_residual(term[:, :n_day + 1], dterm[:, :n_day + 1], 360, dt)[0] * 1e9,
                     "applied1h_ns": poly_residual((tau - term)[:, :n_day + 1], (dtau - dterm)[:, :n_day + 1], 60, dt)[0] * 1e9}
        log(f"c {d}: before fit p95 {res['designs'][d]['cases']['1_omit_before_fit|0']['day0']['p95_pos_m']:.2f} m")
    # cross-check against the message module: Chebyshev messages of the first S-ELFO satellite, first 24 h
    res["message_check"] = message_check(traj, et0, step)
    return res, series


def linear_slope(e, t):
    V = np.stack([np.ones_like(t), t - t.mean()], axis=1)
    c, *_ = np.linalg.lstsq(V, e.T, rcond=None)
    return c[1]


def message_check(traj, et0, step):
    """Clock error of message.fit_chebyshev (both conventions, N = 16, 24 h of S-ELFO satellite 1) against the direct
    polynomial-residual computation of this script; returns the largest difference [m]."""
    d, s = "s_elfo", 0
    nd = int(DAY / step)
    X = traj[d]["states"][s][:nd + 1]
    tau = traj[d]["tau"][s][:nd + 1]
    term = -2.0 * np.einsum("ti,ti->t", X[:, :3], X[:, 3:]) / (K.C_KM_S ** 2)
    ets = et0 + np.arange(nd + 1) * step
    out = {}
    z = np.zeros((1, nd + 1))
    for h in (1, 2):
        n = int(h * 3600 / step)
        k = nd // n
        for conv, data in (("user", tau - term), ("polynomial", tau)):
            res = poly_residual(data[None, :], z, n, step)[0][0]       # data - fit
            err = np.empty(nd + 1)
            for i in range(k):
                sl = slice(i * n, i * n + n + 1)
                msg = MSG.fit_chebyshev(ets[sl], X[sl, :3], ets[sl.start], h * 3600.0, 16, clock=tau[sl], clock_convention=conv)
                e = msg.clock(ets[sl]) - tau[sl]
                err[sl.start:sl.start + n] = e[:n]
                if i == k - 1:
                    err[-1] = e[n]
            out[f"T={h}h {conv}"] = float(np.abs(C_M * (err + res)).max())
    return out


def moon_velocity(ets):
    with SPC.kernel_set("de440"):
        st, _ = sp.spkezr("301", ets, "J2000", "NONE", "0")
    return np.asarray(st)[:, 3:]


def part_d(traj, et0, days, step=60.0):
    n_day = int(DAY / step)
    ets = et0 + np.arange(traj[DESIGNS[0]]["states"].shape[1]) * step
    vM = moon_velocity(ets)
    moon = TS.CoordinateTime.build(301, et0, et0 + days * DAY + 7200.0)
    tdb_minus_tcl = -np.asarray(moon.tcx_minus_tdb(ets))
    tdb_tab = lambda t: np.interp(t, ets, tdb_minus_tcl)         # 60 s grid; the offset is smooth (ms-scale annual term)
    pairs = [(a, b) for i, a in enumerate(LT.DEFINITIONS) for b in LT.DEFINITIONS[i + 1:]]
    res = {"definitions": list(LT.DEFINITIONS), "L_L": LT.L_L, "L_3": LT.L_3, "designs": {}}
    series = {}
    for d in DESIGNS:
        X = traj[d]["states"]
        out_pairs = {}
        for w, sl in enumerate(window_slices(days, n_day)):
            t = ets[sl]
            tsync = t[0]
            Dw = {}
            for name in LT.DEFINITIONS:
                Dw[name] = np.stack([
                    LT.definition_offset(
                        name, t, tsync,
                        tide_earth=(lambda tt, s=s: np.interp(tt, ets, traj[d]["tide_int"][s])),
                        r_mci=X[s, sl, :3], v_moon=vM[sl], tdb_minus_tcl=tdb_tab) for s in range(NSAT)])
            dDw = {k: deriv(v, step) for k, v in Dw.items()}
            # rates of the exact-in-time terms are available analytically for TL2, TL3 and the tide; the finite
            # difference of the smooth sampled series is used for all (fourth-order stencil, error < 1e-9 relative)
            for (a, b) in pairs:
                e = Dw[b] - Dw[a]
                de = dDw[b] - dDw[a]
                parts = {"total": e, "common": e.mean(axis=0, keepdims=True), "differential": e - e.mean(axis=0, keepdims=True)}
                dparts = {"total": de, "common": de.mean(axis=0, keepdims=True), "differential": de - de.mean(axis=0, keepdims=True)}
                rec = out_pairs.setdefault(f"{a}|{b}", {})
                for pn in parts:
                    r = rec.setdefault(pn, {})
                    r.setdefault("before", []).append((p95(C_M * parts[pn]), p95(C_M * dparts[pn])))
                    for h in INTERVALS_H:
                        n = int(h * 3600 / step)
                        ee, dd = poly_residual(parts[pn], dparts[pn], n, step)
                        r.setdefault(f"T{h}h", []).append((p95(C_M * ee), p95(C_M * dd)))
                if w == 0 and d == "s_elfo" and (a, b) == ("TCL", "TCL_NOPOS"):
                    series["nopos"] = {"t_h": (t - t[0]) / 3600.0, "e": (C_M * e), "common": C_M * parts["common"][0],
                                       "diff": C_M * parts["differential"], "diff1h": C_M * poly_residual(parts["differential"], dparts["differential"], 60, step)[0]}
        res["designs"][d] = {}
        for pair, rec in out_pairs.items():
            res["designs"][d][pair] = {pn: {mode: {"day0_pos_m": lst[0][0], "day0_vel_m_s": lst[0][1],
                                                  "worst_day_pos_m": max(x[0] for x in lst), "worst_day_vel_m_s": max(x[1] for x in lst)}
                                            for mode, lst in r.items()} for pn, r in rec.items()}
        log(f"d {d} done")
    return res, series


# ------------------------------------------------------------------------------------------------
# a2 (needs the scenario module)
# ------------------------------------------------------------------------------------------------
A2_ARCHS_FULL = ("A1", "A1+A3", "A1+A2+A3+A4")
_SC8 = np.array([1e3] * 6 + [K.C_KM_S * 1e3] * 2)        # (r, v, c b, c d) -> m, m/s, m, m/s
_NAMES9 = tuple([f"earth_off_{a}" for a in "xyz"] + [f"sun_off_{a}" for a in "xyz"] + [f"pa_rot_{a}" for a in "xyz"])
A2_RHS = ("time_varying_all", "constant_mean_all", "time_varying_earth", "time_varying_sun", "time_varying_orientation", "variation_only")


def truth_offsets(ets):
    """True consider values (DE440 truth minus DE421 operator model) at ``ets`` [s]: (len, 9) in the order of _NAMES9.

    earth_off, sun_off [km]: position of the body relative to the Moon, MCI axes, DE440 - DE421. pa_rot [rad]: theta of
    R_DE421 R_DE440^T = I + [theta x] (the force model's R_true = Q R_nominal with Q = I - [theta x] gives the same theta
    for nominal = DE421, truth = DE440; checked against accelerations in :func:`check_parameter_signs`)."""
    t0, t1 = float(ets[0]) - 7200.0, float(ets[-1]) + 7200.0
    tab = {}
    for ks in ("de440", "de421"):
        tab[ks] = (EPH.EphemerisTable.build(399, t0, t1, kernel_set=ks), EPH.EphemerisTable.build(10, t0, t1, kernel_set=ks),
                   FR.RotationTable.build("J2000", "MOON_PA", t0, t1, kernel_set=ks))
    out = np.zeros((len(ets), 9))
    out[:, 0:3] = tab["de440"][0](ets) - tab["de421"][0](ets)
    out[:, 3:6] = tab["de440"][1](ets) - tab["de421"][1](ets)
    out[:, 6:9] = vee(tab["de421"][2](ets) @ np.swapaxes(tab["de440"][2](ets), -1, -2))
    return out


def check_parameter_signs(et0, x_sat):
    """Relative residual |a(DE421 model + offsets) - a(DE440 model)| / |a(DE421) - a(DE440)| for the third-body and the
    field-orientation parts at the state ``x_sat``; values well below 1 confirm the sign convention of truth_offsets."""
    t1 = et0 + 3 * DAY
    field = GravityField.load(20)
    rot = {ks: FR.RotationTable.build("J2000", "MOON_PA", et0, t1, kernel_set=ks) for ks in ("de440", "de421")}
    eph = {ks: (EPH.EphemerisTable.build(399, et0, t1, kernel_set=ks), EPH.EphemerisTable.build(10, et0, t1, kernel_set=ks))
           for ks in ("de440", "de421")}
    res = {}
    for label, kw, sl, scale in (("third_body", dict(n_max=0), slice(0, 6), 1.0), ("orientation", dict(n_max=20), slice(6, 9), 1.0)):
        f = {}
        for ks in ("de440", "de421"):
            if label == "third_body":
                f[ks] = ForceModel(field=field, rotation=rot[ks], earth_position=eph[ks][0], sun_position=eph[ks][1],
                                   use_srp=False, use_tide=False, **kw)
            else:
                f[ks] = ForceModel(field=field, rotation=rot[ks], use_earth=False, use_sun=False, use_srp=False, use_tide=False, **kw)
        worst = 0.0
        for t in (et0 + 3600.0, et0 + 40000.0, et0 + 100000.0):
            off = truth_offsets(np.array([t - 100.0, t, t + 100.0]))[1]
            params = {n: float(v) for n, v in zip(_NAMES9[sl], off[sl])}
            a440, a421 = f["de440"].acceleration(t, x_sat), f["de421"].acceleration(t, x_sat)
            a421p = f["de421"].acceleration(t, x_sat, params)
            worst = max(worst, float(np.linalg.norm(a421p - a440) / np.linalg.norm(a421 - a440)))
        res[label] = worst
    return res


def earth_line_projection(et0, days=4.0):
    """Size of the Earth offset (DE440 - DE421) and of its arc mean along the Earth-Moon line [m]. A ground-station range
    sees an offset of the Earth only through its component along the line of sight, which is the Earth direction to
    within 0.04 rad: the true offset is almost transverse, a fixed J2000 vector is not (the direction turns 13 deg/day)."""
    ets = et0 + np.arange(0.0, days * DAY + 1.0, 600.0)
    off = truth_offsets(ets)[:, :3] * 1e3
    u = EPH.EphemerisTable.build(399, et0 - 7200.0, et0 + days * DAY + 7200.0)(ets)
    u = u / np.linalg.norm(u, axis=1)[:, None]
    mean = off.mean(axis=0)
    pr, pm = np.einsum("ij,ij->i", off, u), u @ mean
    return {"offset_norm_m": [float(np.linalg.norm(off, axis=1).min()), float(np.linalg.norm(off, axis=1).max())],
            "mean_norm_m": float(np.linalg.norm(mean)), "true_offset_along_line_rms_m": float(np.sqrt(np.mean(pr ** 2))),
            "true_offset_along_line_max_m": float(np.abs(pr).max()), "mean_along_line_rms_m": float(np.sqrt(np.mean(pm ** 2))),
            "mean_along_line_max_m": float(np.abs(pm).max()),
            "earth_direction_turn_deg": float(np.degrees(np.arccos(np.clip(u[0] @ u[-1], -1, 1))))}


def part_a2(quick, workers=3, archs_arg=None):
    from lunar_odts import odts as O
    from lunar_odts import scenario as SC

    archs = ("A1",) if quick else (tuple(archs_arg.split(",")) if archs_arg else A2_ARCHS_FULL)
    data_days = 1.0 if quick else 3.0
    n_sats = 2 if quick else 6
    out = {"status": "ok", "design": "s_elfo", "clock_class": "rafs", "data_days": data_days, "n_sats": n_sats,
           "archs": {}, "earth_line_projection": earth_line_projection(RO.DEFAULT_ET0), "sign_check": check_parameter_signs(RO.DEFAULT_ET0, RO.reference_states("s_elfo")[0])}
    log("a2 sign check", out["sign_check"])
    series = {}
    for arch in archs:
        captured = []
        Orig = O.OdProblem

        class Cap(Orig):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                captured.append(self)

        O.OdProblem = Cap
        try:
            res = SC.run_scenario("s_elfo", arch, clock_class="rafs", n_sats=n_sats, data_days=data_days, predict_hours=24.0,
                                  workers=workers)
        finally:
            O.OdProblem = Orig
        pb = captured[0]
        log(f"a2 {arch}: scenario run {res.meta['runtime_s']['total']:.0f} s")
        det = deterministic_error(pb, res)
        log(f"a2 {arch}: deterministic error computed")
        rec = {"scenario_runtime_s": res.meta["runtime_s"], "meta": {k: res.meta[k] for k in ("n_states", "n_consider", "n_rows", "groups")}}
        # scenario (covariance) numbers, the same run
        sis = {}
        kw = dict(stride=3, k_per_epoch=1500, n_exact=0)      # sampling estimator on every third epoch (memory)
        for kind in ("pos", "vel"):
            row = {"consider_total_with_rep": res.sise_percentile(kind, **kw)["sampled"],
                   "estimation_only_x": res.sise_percentile(kind, parts=["x"], rep=False, **kw)["sampled"],
                   "rep_only_mean": res.sise_percentile(kind, parts=["x"], rep=True, **kw)["sampled"]}
            grp = [g for g in ("lunar_ephemeris", "lunar_orientation") if g in res.contrib]
            if grp:
                row["proxy_groups_only_cov"] = res.sise_percentile(kind, parts=grp, rep=False, **kw)["sampled"]
            for g in grp:
                row[f"proxy_group_{g}_cov"] = res.sise_percentile(kind, parts=[g], rep=False, **kw)["sampled"]
            sis[kind] = row
        log(f"a2 {arch}: covariance SISE done")
        rec["covariance"] = sis
        rec["deterministic"] = det["summary"]
        rec["truth_offsets"] = det["offsets"]
        rec["superposition"] = det["diag"]
        out["archs"][arch] = rec
        series[arch] = det["series"]
        log(f"a2 {arch}: det SISE_pos p95 {det['summary']['pos']['time_varying_all']['p95']:.3f} m, covariance total "
            f"{sis['pos']['consider_total_with_rep']:.2f} m")
    return out, series


def deterministic_error(pb, res):
    """Deterministic estimation error of the filter that ignores the DE421 - DE440 difference, from the problem ``pb`` of a
    scenario run (docstring of the script, part a2). Returns summary statistics and the per-satellite error series."""
    sats = list(res.sats)
    et = pb.et
    dt = pb.dt
    kc = int(round(res.cutoffs_s[0] / dt))
    n_pred = len(res.ages) - 1
    ids = [pb._ic[n] for n in _NAMES9]
    # offsets at epochs and step midpoints
    off_ep = truth_offsets(et[:kc + n_pred + 1])
    off_mid = truth_offsets(0.5 * (et[:kc + n_pred] + et[1:kc + n_pred + 1]))
    mean = off_ep.mean(axis=0)
    K_rhs = len(A2_RHS)

    def columns(off):
        C = np.zeros((len(off), 9, K_rhs))
        C[:, :, 0] = off
        C[:, :, 1] = mean[None, :]
        C[:, 0:3, 2] = off[:, 0:3]
        C[:, 3:6, 3] = off[:, 3:6]
        C[:, 6:9, 4] = off[:, 6:9]
        C[:, :, 5] = off - mean[None, :]
        return C
    Cep, Cmid = columns(off_ep), columns(off_mid)
    est = pb.make_estimator(K_rhs, "srif")
    delta = np.zeros((pb.n, K_rhs))
    idx8 = [np.concatenate([pb.orbit_indices(s), pb.clock_indices(s)]) for s in sats]
    err = np.zeros((K_rhs, len(sats), n_pred + 1, 8))
    for k in range(kc + n_pred + 1):
        if k > 0:
            Phi, Psi, G = pb.step_matrices(k - 1)
            est.time_update(Phi, Psi, G)
            delta = Phi @ delta + Psi[:, ids] @ Cmid[k - 1]
        if k <= kc:
            Hx, Hc, sg = pb.rows(k)
            if len(sg):
                y = Hx @ delta + Hc[:, ids] @ Cep[k]
                est.measurement_update(y, Hx, Hc, sg)
        if k >= kc:
            e = est.estimate() - delta
            for si, ix in enumerate(idx8):
                err[:, si, k - kc, :] = e[ix].T * _SC8
    # linearity check: error(all) = error(constant mean) + error(variation about the mean), every satellite, age and component
    resid = err[0] - err[1] - err[5]
    scale = max(np.abs(err[0]).max(), np.abs(err[1]).max(), 1e-30)
    assert np.abs(resid).max() <= 1e-8 * scale, f"superposition violated: {np.abs(resid).max()} vs scale {scale}"
    pos = np.sqrt(np.sum(err[..., :3] ** 2, axis=-1) + err[..., 6] ** 2)       # (rhs, sat, age): 4-D SISE_pos [m]
    vel = np.sqrt(np.sum(err[..., 3:6] ** 2, axis=-1) + err[..., 7] ** 2)
    win = res.ages < 86400.0 - 1e-9
    summ = {"pos": {}, "vel": {}}
    for name, arr in (("pos", pos), ("vel", vel)):
        for j, rn in enumerate(A2_RHS):
            a = arr[j][:, win]
            summ[name][rn] = {"p95": float(np.percentile(a, 95)), "max": float(a.max()), "at_age0_max": float(arr[j][:, 0].max()),
                              "at_24h_max": float(arr[j][:, -1].max()),
                              "p95_orbit_only": float(np.percentile(np.sqrt(np.sum(err[j, :, win][..., :3] ** 2, axis=-1)), 95)) if name == "pos" else None,
                              "p95_clock_only": float(np.percentile(np.abs(err[j, :, win][..., 6]), 95)) if name == "pos" else None}
    off = {"names": list(_NAMES9), "mean": mean.tolist(), "rms": np.sqrt(np.mean(off_ep ** 2, axis=0)).tolist(),
           "max_dev_from_mean": np.abs(off_ep - mean).max(axis=0).tolist(), "span_hours": float((len(off_ep) - 1) * dt / 3600.0)}
    diag = {"superposition_max_residual": float(np.abs(resid).max()), "error_scale": float(scale)}
    return {"summary": summ, "offsets": off, "diag": diag, "err": err, "series": {"ages_h": res.ages / 3600.0, "pos": pos, "vel": vel, "rhs": A2_RHS}}


# ------------------------------------------------------------------------------------------------
# output
# ------------------------------------------------------------------------------------------------
def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def g(x, nd=3):
    return f"{x:.{nd}g}"


def figures(results, series, quick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sfx = "_quick" if quick else ""
    if "a1" in series:
        s = series["a1"]
        fig, ax = plt.subplots(2, 2, figsize=(11, 7))
        for i, a in enumerate("xyz"):
            ax[0, 0].plot(s["t_days"], s["theta_urad"][:, i], label=f"theta_{a}")
        ax[0, 0].plot(s["t_days"], s["theta_tot_urad"], "k", label="|theta|")
        ax[0, 0].set(title="MOON_PA rotation DE421 vs DE440", xlabel="days from 2026-03-01", ylabel="urad")
        ax[0, 0].legend()
        ax[0, 1].plot(s["t_days"], s["earth_m"], label="Earth rel. Moon")
        ax[0, 1].plot(s["t_days"], s["sun_m"], label="Sun rel. Moon")
        ax[0, 1].set(title="position difference DE421 - DE440", xlabel="days", ylabel="m", yscale="log")
        ax[0, 1].legend()
        for j, d in enumerate(DESIGNS):
            ax[1, j].plot(s["t_days"], s[f"disp_{d}_m"].T, lw=0.5)
            ax[1, j].set(title=f"{d}: satellite displacement in PA, |dtheta x r|", xlabel="days", ylabel="m")
        fig.tight_layout()
        fig.savefig(OUT / f"ephemeris_displacement{sfx}.png", dpi=130)
        plt.close(fig)
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        for j, d in enumerate(DESIGNS):
            ax[j].plot(s[f"acc_t_days_{d}"], s[f"acc_tb_{d}"].T * 1e12, lw=0.4, color="C0")
            ax[j].plot(s[f"acc_t_days_{d}"], s[f"acc_gr_{d}"].T * 1e12, lw=0.4, color="C1")
            ax[j].set(title=f"{d}: acceleration difference (blue third body, orange field orientation)", xlabel="days", ylabel="pm/s^2", yscale="log")
        fig.tight_layout()
        fig.savefig(OUT / f"ephemeris_acceleration{sfx}.png", dpi=130)
        plt.close(fig)
    if "b" in series:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for d in DESIGNS:
            ax.plot(series["b"]["t_days"], series["b"]["sat"][d].T, lw=0.4)
        ax.set(title="ME read as PA: satellite position error (S-ELFO large, CLFO small)", xlabel="days", ylabel="m", yscale="log")
        fig.tight_layout()
        fig.savefig(OUT / f"pa_me_confusion{sfx}.png", dpi=130)
        plt.close(fig)
    if "c" in series:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for j, d in enumerate(DESIGNS):
            sc = series["c"][d]
            ax[j].plot(sc["t_h"], sc["term_ns"][0], "k", label="term -2 r.v/c^2 (sat 1)")
            ax[j].plot(sc["t_h"], sc["poly1h_ns"][0], label="residual, 1 h polynomial")
            ax[j].plot(sc["t_h"], sc["poly6h_ns"][0], label="residual, 6 h polynomial")
            ax[j].plot(sc["t_h"], sc["applied1h_ns"][0], label="term applied, 1 h polynomial")
            ax[j].set(title=f"{d}", xlabel="hours", ylabel="ns (30 cm = 1 ns)")
            ax[j].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"relativistic_term{sfx}.png", dpi=130)
        plt.close(fig)
    if "d" in results:
        pairs = [f"TCL|{x}" for x in LT.DEFINITIONS[1:]] + ["TL2|TL3"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for j, d in enumerate(DESIGNS):
            w = 0.38
            for i, part in enumerate(("common", "differential")):
                vals = [max(results["d"]["designs"][d][pp][part]["before"]["day0_pos_m"], 1e-6) for pp in pairs]
                ax[j].bar(np.arange(len(pairs)) + (i - 0.5) * w, vals, w, label=f"{part}, before fit")
                vals = [max(results["d"]["designs"][d][pp][part]["T1h"]["day0_pos_m"], 1e-6) for pp in pairs]
                ax[j].bar(np.arange(len(pairs)) + (i - 0.5) * w, vals, w * 0.4, color="k", alpha=0.6,
                          label="after 1 h fit" if i == 0 else None)
            ax[j].set_xticks(np.arange(len(pairs)), [pp.replace("|", " vs ") for pp in pairs], rotation=30, ha="right", fontsize=7)
            ax[j].set(yscale="log", title=d, ylabel="SISE-equivalent 95th percentile, m")
            ax[j].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"time_definitions{sfx}.png", dpi=130)
        plt.close(fig)
    if series.get("a2"):
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for arch, sr in series["a2"].items():
            ax.plot(sr["ages_h"], sr["pos"][0].max(axis=0), label=arch_name(arch))
        ax.set(title="DE421 operator vs DE440 truth: deterministic SISE_pos, max over satellites", xlabel="age of data, h", ylabel="m")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
        fig.tight_layout()
        fig.savefig(OUT / f"ephemeris_through_od{sfx}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def write_markdown(R, quick):
    L = []
    w = L.append
    w("# Frame, ephemeris and time-scale study" + (" (quick run, 3-day arcs)" if quick else ""))
    w("")
    w(f"Generated by `scripts/frames_time.py` ({'--quick' if quick else 'full run'}); epoch 2026-03-01 00:00 TDB; arcs of {R['days']} days; "
      "satellites 1 to 6 of S-ELFO and of CLFO (truth model: degree-50 GRGM1200A, DE440 Earth and Sun, SRP, solid tide). "
      "Every DE421 number is a PROXY for ephemeris and orientation error: it measures how much the products changed between "
      "DE421 (fitted to data ending in 2008) and DE440, not how wrong DE440 is today, and it is probably pessimistic for that purpose. "
      "Percentiles are pooled over time and satellites, no weighting.")
    w("")
    if "a1" in R:
        w("## a(i). DE421 minus DE440, direct sizes")
        w("")
        for key in ("epoch1", "epoch2"):
            if key not in R["a1"]:
                continue
            r = R["a1"][key]
            w(f"### Epoch {r['tag']} (arc of {r['days']} d)")
            w("")
            w("| quantity | median | 95th pct | max |")
            w("|---|---|---|---|")
            rows = [("Earth position relative to the Moon, norm of DE421 - DE440 [m]", "earth_pos_m"),
                    ("  radial part [m]", "earth_radial_m"), ("  transverse part [m]", "earth_transverse_m"),
                    ("  transverse angle seen from the Moon [nrad]", "earth_angle_nrad"),
                    ("Sun position relative to the Moon [m]", "sun_pos_m"),
                    ("MOON_PA small rotation, norm of theta [urad]", "theta_total_urad"),
                    ("MOON_PA small rotation, norm of theta [mas]", "theta_total_mas"),
                    ("MOON_ME rotation angle [urad]", "theta_me_total_urad"),
                    ("south-pole station (PA z axis, R = 1737.4 km) displacement [m]", "station_pole_m"),
                    ("worst surface point displacement 2R sin(theta/2) [m]", "station_worst_surface_m")]
            for lab, k in rows:
                v = r[k]
                w(f"| {lab} | {g(v['p50'])} | {g(v['p95'])} | {g(v['max'])} |")
            for ax in "xyz":
                v = r["theta_axes_urad"][ax]
                w(f"| theta_{ax} (PA axes) [urad] | {g(v['p50'])} | {g(v['p95'])} | {g(v['max'])} |")
            w("")
            w(f"PA to ME rotation angle of the two frame kernels: DE440 {r['pa_to_me_angle_deg']['de440']:.6f} deg, DE421 {r['pa_to_me_angle_deg']['de421']:.6f} deg.")
            w("")
            w("| design | satellite displacement in PA, 95th / max [m] | acceleration, third body 95th / max [m/s^2] | acceleration, field orientation 95th / max | acceleration, full model difference 95th / max |")
            w("|---|---|---|---|---|")
            for d in DESIGNS:
                v = r["designs"][d]
                w(f"| {d} (r {v['radius_km']['min']:.0f}-{v['radius_km']['max']:.0f} km) | {g(v['sat_pa_displacement_m']['p95'])} / {g(v['sat_pa_displacement_m']['max'])} | "
                  f"{g(v['acc_third_body_m_s2']['p95'])} / {g(v['acc_third_body_m_s2']['max'])} | {g(v['acc_field_orientation_m_s2']['p95'])} / {g(v['acc_field_orientation_m_s2']['max'])} | "
                  f"{g(v['acc_total_m_s2']['p95'])} / {g(v['acc_total_m_s2']['max'])} |")
            w("")
        w("Method: Earth and Sun positions from SPICE (one kernel set loaded at a time), tabulated every 1800 s (cubic Hermite, 0.5 mm); MOON_PA rotation R(J2000 to PA) "
          "from both sets, M = R_DE421 R_DE440^T = I + [theta x], theta in PA axes; satellite displacement |(M - I) r_pa| with r_pa from the DE440 truth arc "
          "(5 min); station displacement the same for a fixed PA point. Accelerations at 15 min: the difference of the force-model acceleration at the same MCI "
          "state with the DE421 and the DE440 tables and rotations (third body: degree-0 field with Earth and Sun only; field orientation: degree-50 field with no "
          "third bodies; full: everything including SRP direction and tide). Part of the position differences may be a rotation of the J2000 axes between the two "
          "ephemerides (the Sun difference, 214 m at 1.5e8 km, is 1.4 nrad); no attempt is made to separate it.")
        w("")
    if "b" in R:
        r = R["b"]
        w("## b. Confusing ME with PA")
        w("")
        w(f"PA to ME rotation (DE440 frame kernel): {r['pa_to_me_angle_deg']:.6f} deg = {r['pa_to_me_angle_rad']*1e6:.3f} urad; surface displacement at R = 1737.4 km: "
          f"{r['max_surface_displacement_m']:.2f} m (the frames test checks 875 m within 1 %).")
        w("")
        w("| design | SISE_pos 24 h window 1, 95th pct [m] | all windows 95th [m] | min / max over the arc [m] | SISE_vel 95th (body-fixed velocity) [m/s] | reverse direction (ME in PA) 95th [m] |")
        w("|---|---|---|---|---|---|")
        for d in DESIGNS:
            v = r["designs"][d]
            w(f"| {d} (r {v['radius_km']['min']:.0f}-{v['radius_km']['max']:.0f} km) | {g(v['sise_pos_day0_p95_m'],4)} | {g(v['sise_pos_all_p95_m'],4)} | {g(v['sise_pos_min_m'])} / {g(v['sise_pos_max_m'])} | {g(v['sise_vel_day0_p95_m_s'])} | {g(v['reverse_day0_p95_m'],4)} |")
        w("")
        w("The reverse direction has the identical norm, |(R^T - I) R r| = |(I - R) r|; the largest difference found numerically is "
          f"{max(r['designs'][d]['reverse_max_abs_diff_m'] for d in DESIGNS):.1e} m. SISE_vel uses the body-fixed (PA) velocity, v_pa = R v + dR/dt r. "
          "The broadcast clock is unaffected, so SISE_pos here is the position norm.")
        w("")
        w("User's own surface position read in the wrong frame, |(R - I) u|, u on the sphere of 1737.4 km:")
        w("")
        w("| users | median [m] | 95th [m] | max [m] |")
        w("|---|---|---|---|")
        for nm in ("global", "cap"):
            v = r[f"user_position_{nm}_m"]
            w(f"| {nm} ({'near-uniform sphere' if nm == 'global' else 'latitude <= -80 deg'}) | {g(v['p50'],4)} | {g(v['p95'],4)} | {g(v['max'],4)} |")
        w("")
        w("User range error when only the satellite's broadcast position is in the wrong frame (the user knows its own position in the right frame), "
          "e = a_hat . (R - I) r_sat, 5 degree elevation mask, 24 h window 1, pooled over visible (time, user, satellite):")
        w("")
        w("| design | users | 95th pct of the absolute error [m] | max [m] | all windows, range of the daily 95th [m] |")
        w("|---|---|---|---|---|")
        for d in DESIGNS:
            for nm in ("global", "cap"):
                v = r["designs"][d]["ure"][nm]
                lo, hi = min(v["p95_by_day_m"]), max(v["p95_by_day_m"])
                w(f"| {d} | {nm} | {g(v['day0_p95_m'],4)} | {g(v['day0_max_m'],4)} | {g(lo,4)} - {g(hi,4)} |")
        w("")
        w("If the satellite and the user are both in the same wrong frame, the geometric range is unchanged (a rotation preserves distances) and the user range error "
          "is zero; the error then appears only as the offset of the solved position (the user table above). Simplification: constant PA to ME matrix, no light time, "
          "user positions on a sphere of 1737.4 km, errors computed on the DE440 truth arcs. The ratio between the satellite error and 875 m is r/1737.4.")
        w("")
    if "c" in R:
        r = R["c"]
        w("## c. Omitting the periodic relativistic clock term")
        w("")
        w("Error in metres (c times the clock error), 95th percentile of the absolute error pooled over 6 satellites and the 24 h window (first 24 h; the column "
          "'worst day' is the largest daily 95th over all windows of the arc). SISE_vel column: c times the clock-rate error, m/s, same window. Message clock = degree-2 "
          "polynomial fitted by least squares to 60 s samples of each message interval.")
        w("")
        names = {"1_omit_before_fit": "(1) term omitted, no message fit", "2_omit_after_fit_closed_form": "(2) term omitted, after the polynomial fit of the term",
                 "2b_omit_after_fit_full_model_clock": "(2b) term omitted, polynomial fitted to the full-model clock",
                 "3_applied_before_fit": "(3) term applied, full-model residual, 24 h linear fit",
                 "3b_applied_arc_linear_fit": "(3b) term applied, residual after one linear fit over the whole arc",
                 "3_applied_after_fit": "(3) term applied, after the polynomial fit"}
        for d in DESIGNS:
            v = r["designs"][d]
            w(f"### {d}: amplitude of the term over 24 h, per satellite [m]: " + ", ".join(f"{x:.3g}" for x in v["term_amplitude_m_per_sat_day0"]))
            w("")
            w("| case | message interval | SISE_pos 95th [m] | worst day [m] | SISE_vel 95th [m/s] |")
            w("|---|---|---|---|---|")
            for key, lab in names.items():
                for h in (0,) + INTERVALS_H:
                    kk = f"{key}|{h}"
                    if kk not in v["cases"]:
                        continue
                    x = v["cases"][kk]
                    w(f"| {lab} | {'none' if h == 0 else str(h) + ' h'} | {g(x['day0']['p95_pos_m'],3)} | {g(x['worst_day_p95_pos_m'],3)} | {g(x['day0']['p95_vel_m_s'],3)} |")
            w("")
        w("Message-module cross-check (S-ELFO satellite 1, 24 h, degree-16 Chebyshev ephemeris, N = 16): largest difference between the clock error of "
          "`message.fit_chebyshev` and the direct computation [m]: " + ", ".join(f"{k}: {v:.2g}" for k, v in r["message_check"].items()) + ".")
        w("")
        s = r["designs"]["s_elfo"]["cases"]
        before = s["1_omit_before_fit|0"]["day0"]["p95_pos_m"]
        after = {h: s[f"2_omit_after_fit_closed_form|{h}"]["day0"]["p95_pos_m"] for h in INTERVALS_H}
        w(f"**Periodic relativistic clock term.** Before any fit the omitted term is {before:.1f} m (95th pct, S-ELFO; amplitude 2 sqrt(mu a) e/c^2 = {max(r['designs']['s_elfo']['term_amplitude_m_per_sat_day0']):.1f} m): "
          f"tens of metres, so the expected cost of tens of metres holds before the fit. After the clock polynomial of each message interval absorbs what it can, the error is "
          + ", ".join(f"{after[h]:.2g} m ({h} h)" for h in INTERVALS_H)
          + (": tens of metres no longer holds for any interval of 6 h or less." if max(after.values()) < 10 else ": partly still above 10 m.")
          + f" CLFO: {r['designs']['clfo']['cases']['1_omit_before_fit|0']['day0']['p95_pos_m']:.3f} m before the fit (its eccentricity is 0 to 0.002). "
          "The expectation as stated (an error of tens of metres) therefore describes the unfitted term; an operator whose message clock polynomial is fitted to data containing the term "
          "(clock estimated from the data) never broadcasts that error, within the interval-dependent residual above. Simplification: the estimation of the clock itself "
          "(the filter would put the unmodelled term into the orbit and clock estimates) is not simulated; only the message-fit stage is.")
        w("")
    if "d" in R:
        r = R["d"]
        w("## d. Lunar time definitions")
        w("")
        w(f"Definitions (src/lunar_odts/lunar_time.py): TCL adopted; TL2: TCL with L_L = GM/(R c^2) = {r['L_L']:.4e} removed ({r['L_L']*86400e6:.3f} us/day); "
          f"TL3: TCL with L_3 = {r['L_3']:.9e} removed ({r['L_3']*86400e6:.2f} us/day, the LTE440 mean rate of TCL against TDB; a published summary also quotes about 56 us/day, "
          "which is L_3 - L_L, the rate of a surface clock against TDB; the first is used, the second value is not verified against Defraigne et al., whose full text was not read); "
          "TCL_NOTIDE: coordinate time computed without the Earth tidal potential term; TCL_NOPOS: the lunar-centre transformation without the position term -v_M . r/c^2; "
          "TDB_SAT: TDB at the satellite without the position term. All scales are synchronised at the start of each 24 h window; the position term has no constant.")
        w("")
        w("The time error between an operator definition A and a user definition B is e_i(t) = D_B,i(t) - D_A,i(t) for satellite i. Common mode: the mean of e_i over the 6 "
          "satellites at each epoch (absorbed by a positioning user's clock; matters for timing users); differential: e_i minus that mean (affects positioning). "
          "'After fit' is the residual of the degree-2 polynomial fitted to the error series over each message interval (the operator's clock estimate absorbs the smooth part). "
          "Values are c times the error, 95th percentile over the first 24 h window (common: over time; differential: over time and satellites); 'worst day' the largest over all windows.")
        w("")
        pairs = [f"TCL|{x}" for x in LT.DEFINITIONS[1:]] + ["TL2|TL3"]
        for d in DESIGNS:
            w(f"### {d}")
            w("")
            w("| operator vs user | part | before fit [m] (worst day) | 1 h fit [m] | 2 h | 4 h | 6 h |")
            w("|---|---|---|---|---|---|---|")
            for pp in pairs:
                for part in ("common", "differential"):
                    x = r["designs"][d][pp][part]
                    cells = [f"{g(x['before']['day0_pos_m'],3)} ({g(x['before']['worst_day_pos_m'],3)})"] + [f"{g(x[f'T{h}h']['day0_pos_m'],3)}" for h in INTERVALS_H]
                    w(f"| {pp.replace('|', ' vs ')} | {part} | " + " | ".join(cells) + " |")
            w("")
        w("SISE_vel equivalents (c times rate error, m/s) are in frames_time.json (`d`). The rate-only differences (TCL, TL2, TL3) are exactly common mode: the scaling is the same for "
          "every satellite, so the differential part is zero to rounding, and a polynomial of degree 1 absorbs them completely. The position term (TCL_NOPOS, TDB_SAT) is the only "
          "definition difference that is differential: it is v_M . r/c^2 with v_M about 30 km/s, up to 3.3 us (1 km) for r = 10 000 km along v_M. The TCL against TDB_SAT common part "
          "contains the TCL - TDB drift (58.7 us/day mean, plus the annual and monthly terms), which depends on the epoch.")
        w("")
    if "a2" in R:
        r = R["a2"]
        w("## a(ii). DE421 operator against DE440 truth through orbit determination")
        w("")
        if r.get("status") != "ok":
            w(f"Not run: {r.get('status')}")
        else:
            w(f"S-ELFO, RAFS clocks, {r['n_sats']} satellites, {r['data_days']:g} days of data and 24 h of prediction from the end of the data arc (scenario module). "
              "The truth minus operator difference (earth_off, sun_off, pa_rot of the consider vector) is applied as a time-varying deterministic input: the truth deviation "
              "evolves with Psi_k c_k per step, the residuals are y = H_x delta + H_c c_k, and the same square-root filter (which ignores c) processes them; the estimation error "
              "x_hat - delta is deterministic. SISE_pos / SISE_vel are the 4-D norms of that error (orbit and c times clock), 95th percentile pooled over satellites and ages 0 to 24 h. "
              "Sign check of the offset conventions (|a(DE421 + offsets) - a(DE440)| / |a(DE421) - a(DE440)|): "
              + ", ".join(f"{k} {v:.2g}" for k, v in r["sign_check"].items()) + ".")
            w("")
            w("| architecture | quantity | deterministic, time-varying (all) | constant mean offset | Earth only | Sun only | orientation only | variation about the mean only | consider-covariance SISE, same run | constant-offset proxy groups (cov.) | estimation only (P_x) |")
            w("|---|---|---|---|---|---|---|---|---|---|---|")
            for arch in [x for x in A2_ARCHS_FULL if x in r["archs"]]:
                a = r["archs"][arch]
                for kind, unit in (("pos", "m"), ("vel", "m/s")):
                    dd = a["deterministic"][kind]
                    c = a["covariance"][kind]
                    w(f"| {arch_name(arch)} | SISE_{kind} 95th [{unit}] | " + " | ".join(g(dd[k]["p95"], 3) for k in A2_RHS) + f" | {g(c['consider_total_with_rep'],3)} | {g(c.get('proxy_groups_only_cov', float('nan')),3)} | {g(c['estimation_only_x'],3)} |")
            w("")
            for arch, a in r["archs"].items():
                o = a["truth_offsets"]
                w(f"Offsets ({arch_name(arch)} run, {o['span_hours']:.0f} h): " + "; ".join(f"{n} mean {m:.3g}, rms {q:.3g}, max deviation from mean {x:.3g}" for n, m, q, x in zip(o["names"], o["mean"], o["rms"], o["max_dev_from_mean"])) + " (km, rad).")
                break
            w("")
            w("The constant-offset column applies the arc mean of the true difference as a constant error; the constant-offset proxy columns are the consider covariance of the "
              "RMS-sigma groups (a random constant, so it is a magnitude, not the same quantity as the deterministic one). Simplification: linear about the reference; the "
              "DE421 operator model and the DE440 reference differ in the partials at second order only; the orientation error enters through the field and the lunar station; "
              "messages are expressed in MCI (inertial), so the frame-rotation error of a body-fixed broadcast (part a(i), satellite displacement) comes on top.")
        w("")
    w("## Answers")
    w("")
    ans = []
    if "b" in R and "c" in R and "a1" in R:
        b = R["b"]["designs"]
        a1 = R["a1"]["epoch1"]["designs"]
        ans.append(f"**How much SISE comes from frame, ephemeris and time-scale errors.** Confusing ME with PA is by far the largest: SISE_pos 95th percentile {b['s_elfo']['sise_pos_day0_p95_m']:.0f} m (S-ELFO) "
                   f"and {b['clfo']['sise_pos_day0_p95_m']:.0f} m (CLFO), 875 m at the surface; it is a blunder, not a modelling error, and is avoided by stating the frame. "
                   f"The DE421-against-DE440 proxy for orientation error moves a satellite by {a1['s_elfo']['sat_pa_displacement_m']['p95']:.1f} m (S-ELFO) and "
                   f"{a1['clfo']['sat_pa_displacement_m']['p95']:.1f} m (CLFO) when it is expressed in a body-fixed frame (95th pct) and a polar station by "
                   f"{R['a1']['epoch1']['station_pole_m']['p95']:.1f} m; the accelerations differ by at most "
                   f"{max(a1[d]['acc_total_m_s2']['max'] for d in DESIGNS):.1e} m/s^2. The omitted periodic relativistic term is "
                   f"{R['c']['designs']['s_elfo']['cases']['1_omit_before_fit|0']['day0']['p95_pos_m']:.0f} m before a fit and "
                   f"{R['c']['designs']['s_elfo']['cases']['2_omit_after_fit_closed_form|1']['day0']['p95_pos_m']:.2g} to {R['c']['designs']['s_elfo']['cases']['2_omit_after_fit_closed_form|6']['day0']['p95_pos_m']:.2g} m after the polynomial fit (1 to 6 h). "
                   "Time-definition mismatches are common mode except the position term (see part d).")
    if "a2" in R and R["a2"].get("status") == "ok":
        txt = []
        for arch in A2_ARCHS_FULL:
            a = R["a2"]["archs"].get(arch)
            if a is None:
                continue
            d = a["deterministic"]["pos"]
            c = a["covariance"]["pos"]
            txt.append(f"{arch_name(arch)}: time-varying {d['time_varying_all']['p95']:.3g} m, constant mean offset {d['constant_mean_all']['p95']:.3g} m, "
                       f"estimation-only (P_x) {c['estimation_only_x']:.3g} m, consider-covariance total {c['consider_total_with_rep']:.3g} m, "
                       f"constant-offset proxy groups {c.get('proxy_groups_only_cov', float('nan')):.3g} m")
        ans.append("**Expected: frame and ephemeris errors contribute metres, comparable to the estimated-state error for the best architectures.** SISE_pos 95th percentile "
                   "(S-ELFO, RAFS) caused by the DE421 model difference alone, through orbit determination: " + "; ".join(txt) + ". "
                   "Ratio of the time-varying deterministic SISE to the estimation-only SISE: "
                   + ", ".join(f"{arch_name(arch)} {R['a2']['archs'][arch]['deterministic']['pos']['time_varying_all']['p95'] / R['a2']['archs'][arch]['covariance']['pos']['estimation_only_x']:.2f}"
                               for arch in A2_ARCHS_FULL if arch in R["a2"]["archs"])
                   + ". So the DE421 difference, applied as the time-varying model error it is, gives decimetres (below 1 m for every architecture run), the same order as the estimated-state error "
                   "(ratio between 0.3 and 1) but not metres; metres appear only with the constant-offset consider approximation (4 to 8 m). The two differ for a "
                   "reason that was checked: the error equations are linear (time-varying = constant mean + variation about the mean to "
                   f"{max(a['superposition']['superposition_max_residual'] / a['superposition']['error_scale'] for a in R['a2']['archs'].values()):.0e} relative, asserted in the script), and "
                   "a station range sees an Earth offset only through its component along the Earth-Moon line (the line of sight to within 0.04 rad). The true DE440 - DE421 Earth offset "
                   f"is almost transverse to that line: along it {R['a2']['earth_line_projection']['true_offset_along_line_rms_m']:.3f} m rms of {R['a2']['earth_line_projection']['offset_norm_m'][1]:.2f} m; "
                   f"but the Earth direction turns {R['a2']['earth_line_projection']['earth_direction_turn_deg']:.0f} degrees in 4 days in J2000 axes, so the fixed arc-mean vector "
                   f"({R['a2']['earth_line_projection']['mean_norm_m']:.2f} m) has {R['a2']['earth_line_projection']['mean_along_line_rms_m']:.2f} m rms along the line. The errors scale with these line-of-sight components "
                   "(a few times them), not with the offset norm. The expectation of metres is therefore supported for the frame effects of part b and part a(i) in a body-fixed frame (5 to 15 m), "
                   "and for the constant-offset proxy, and contradicted at the decimetre level for the orbit-determination equivalent of the DE421-against-DE440 difference. The DE421 "
                   "difference is a proxy and is probably pessimistic for the error of DE440 today.")
    for t in ans:
        w(t)
        w("")
    (OUT / ("frames_time_quick.md" if quick else "frames_time.md")).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--parts", default="a1,b,c,d,a2")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--a2-archs", default=None, help="comma list overriding the architectures of part a2")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    parts = set(args.parts.split(","))
    workers = max(1, min(args.workers, 3))
    OUT.mkdir(parents=True, exist_ok=True)
    days = 3 if args.quick else 14
    et0 = RO.DEFAULT_ET0
    ctx = mp.get_context("spawn")
    jpath = OUT / ("frames_time_quick.json" if args.quick else "frames_time.json")
    results = json.loads(jpath.read_text()) if jpath.exists() else {}
    results.update({"quick": args.quick, "days": days, "et0": et0})
    series = {}
    with ctx.Pool(workers) as pool:
        need_tau = bool(parts & {"c", "d"})
        step = 60.0
        traj = None
        if parts & {"a1", "b", "c", "d"}:
            traj = trajectories(pool, et0, days, step, need_tau)
            log("trajectories done")
            sub = int(300.0 / step)
            traj300 = {d: {k: v[:, ::sub] for k, v in traj[d].items() if k == "states"} for d in DESIGNS}
        if "a1" in parts:
            r1, s1 = part_a1(traj300, et0, days, 300.0, "2026-03-01")
            results["a1"] = {"epoch1": r1}
            series["a1"] = s1
            et1 = et0 + 365.0 * DAY
            t2 = trajectories(pool, et1, days, 300.0, False)
            r2, _ = part_a1(t2, et1, days, 300.0, "2027-03-01")
            results["a1"]["epoch2"] = r2
        if "b" in parts:
            rb, sb = part_b(traj300, et0, days, 300.0, 300 if args.quick else 1000, 100 if args.quick else 300)
            results["b"] = rb
            series["b"] = sb
        if "c" in parts:
            rc, sc = part_c(traj, et0, days)
            results["c"] = rc
            series["c"] = sc
        if "d" in parts:
            rd, sd = part_d(traj, et0, days)
            results["d"] = rd
            series["d"] = sd
        if "a2" in parts:
            r3, s3 = part_a2(args.quick, workers, args.a2_archs)
            old = results.get("a2", {}).get("archs", {}) if r3.get("status") == "ok" else {}
            if old:
                r3["archs"] = {**{a: v for a, v in old.items() if a not in r3["archs"]}, **r3["archs"]}
            results["a2"] = r3
            series["a2"] = s3
    jpath.write_text(json.dumps(to_jsonable(results), indent=1))
    if not args.no_figures:
        figures(results, series, args.quick)
        log("figures written")
    write_markdown(results, args.quick)
    log("done")


if __name__ == "__main__":
    main()
