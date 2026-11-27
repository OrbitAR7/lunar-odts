"""Measurement schedules: visibility and tracking passes for the architectures A1 to A4.

Instantaneous geometry (no light time, no aberration, no refraction). Units km, s; ``et`` = TDB
seconds past J2000; positions MCI. Time tags are the sample epochs of a propagated trajectory
(default 60 s spacing).

Rules
-----
* A1 (Earth stations): a satellite is visible from a station if its elevation above the station's
  geodetic horizon (GRS80 normal) is at least the mask (default 10 deg, which also covers the
  blockage by the Earth) and the segment station -> satellite is clear of the Moon (ball of radius
  1737.4 km). Pass schedule (greedy): each satellite is tracked for at most ``hours_per_day``
  (default 8 h) in each 24 h day counted from the first epoch, and an antenna (one 34 m antenna
  per complex) tracks one satellite at a time. At each epoch the antennas, in order, take among
  the satellites that are visible from them, not yet tracked at this epoch and with time left in
  the day, the one with the least slack, slack = (visible epochs left in the day, from any station)
  - (tracking epochs left in its budget), so the satellite that can least afford to skip an epoch
  goes first and the budgets even out; an antenna keeps the satellite it has unless another one is
  more urgent by more than ``switch_margin_s`` (default 1 h of slack: hysteresis, without which the
  assignment alternates at every epoch), then the lowest index. A satellite is tracked by one
  antenna at a time.
* A2 (GNSS): every epoch at which :func:`lunar_odts.gnss.gps_visibility` is true.
* A3 (crosslinks): every epoch at which :func:`lunar_odts.measurements.crosslink_visible` is true.
* A4 (lunar station): every epoch with elevation >= the mask (default 5 deg; the sphere of the Moon
  blocks everything below the horizon).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import constants as K
from . import gnss as _gnss
from . import measurements as _m
from . import stations as _stn
from . import visibility as vis

__all__ = [
    "Context", "subsample", "a1_visibility", "schedule_a1", "a4_visibility", "a2_visibility",
    "a3_visibility", "build_a1", "build_a2", "build_a3", "build_a4",
]

DAY = K.SECONDS_PER_DAY


@dataclass
class Context:
    """Tables and stations needed to evaluate the measurements.

    earth : EphemerisTable (Earth relative to the Moon); itrf : RotationTable J2000 -> ITRF93;
    rot_pa : RotationTable J2000 -> MOON_PA; pa_to_me : (3, 3) constant matrix; constellation :
    GpsConstellation; earth_stations, lunar_stations : lists.
    """

    earth: object
    itrf: object
    rot_pa: object
    pa_to_me: np.ndarray
    constellation: _gnss.GpsConstellation
    earth_stations: Sequence[_stn.EarthStation]
    lunar_stations: Sequence[_stn.LunarStation]


def subsample(result, step_s: float = 60.0):
    """Epochs and states of a :class:`PropagationResult` every ``step_s`` seconds.

    The grid of the result must be uniform with a spacing that divides ``step_s``; raises otherwise.
    Returns (et (n,), states (n, 6)).
    """
    et = np.asarray(result.et)
    if len(et) < 2:
        return et.copy(), np.asarray(result.states).copy()
    h = et[1] - et[0]
    if not np.allclose(np.diff(et), h, rtol=0, atol=1e-6):
        raise ValueError("the trajectory grid is not uniform")
    k = step_s / h
    if abs(k - round(k)) > 1e-9 or round(k) < 1:
        raise ValueError(f"step {step_s} s is not a multiple of the grid spacing {h} s")
    sl = slice(None, None, int(round(k)))
    return et[sl].copy(), np.asarray(result.states)[sl].copy()


def a1_visibility(et, states, ctx: Context, moon_radius_km: float = K.MOON_MEAN_RADIUS_KM) -> np.ndarray:
    """Boolean (n, n_stations): elevation >= mask and Moon-clear line of sight, per Earth station."""
    et = np.asarray(et, dtype=float)
    r = np.asarray(states, dtype=float)[:, :3]
    out = np.zeros((len(et), len(ctx.earth_stations)), dtype=bool)
    for j, stn in enumerate(ctx.earth_stations):
        el = stn.elevation(et, r, ctx.earth, ctx.itrf)
        r_s, _ = stn.state(et, ctx.earth, ctx.itrf)
        out[:, j] = (el >= stn.mask_rad) & vis.segment_clear(r_s, r, np.zeros(3), moon_radius_km)
    return out


def schedule_a1(visible: np.ndarray, et, hours_per_day: float = 8.0, switch_margin_s: float = 3600.0) -> np.ndarray:
    """Greedy pass schedule (rule in the module docstring).

    Parameters
    ----------
    visible : bool ndarray (n_sat, n, n_stn)
    et : (n,) epochs, uniformly spaced; days are 86 400 s from et[0].
    hours_per_day : tracking budget per satellite per day.
    switch_margin_s : an antenna keeps its satellite unless another one is more urgent by more than
        this many seconds of slack (hysteresis against fragmented passes).

    Returns
    -------
    assign : int ndarray (n_sat, n), the station index tracking the satellite, or -1.
    """
    visible = np.asarray(visible, dtype=bool)
    et = np.asarray(et, dtype=float)
    n_sat, n, n_stn = visible.shape
    if len(et) != n:
        raise ValueError("et and visible disagree in length")
    step = float(np.median(np.diff(et))) if n > 1 else 60.0
    budget_epochs = int(np.floor(hours_per_day * 3600.0 / step + 1e-9))
    margin = switch_margin_s / step
    day = np.floor((et - et[0]) / DAY + 1e-12).astype(int)
    any_vis = visible.any(axis=2)                                  # (n_sat, n)
    # visible epochs remaining from k to the end of the same day, inclusive
    remaining = np.zeros((n_sat, n))
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        remaining[:, idx] = np.cumsum(any_vis[:, idx][:, ::-1], axis=1)[:, ::-1]
    assign = -np.ones((n_sat, n), dtype=int)
    used = np.zeros(n_sat, dtype=int)
    held = -np.ones(n_stn, dtype=int)        # satellite held by each antenna
    cur_day = day[0]
    for k in range(n):
        if day[k] != cur_day:
            cur_day = day[k]
            used[:] = 0
            held[:] = -1
        taken = np.zeros(n_sat, dtype=bool)
        new_held = -np.ones(n_stn, dtype=int)
        for a in range(n_stn):
            cand = [q for q in range(n_sat) if visible[q, k, a] and not taken[q] and used[q] < budget_epochs]
            if not cand:
                continue
            slack = {q: remaining[q, k] - (budget_epochs - used[q]) for q in cand}
            best = min(cand, key=lambda c: (slack[c], c))
            h = held[a]
            # hysteresis: keep the satellite already on the antenna unless another one is more urgent by
            # more than ``margin`` epochs
            q = h if (h in slack and slack[best] >= slack[h] - margin) else best
            new_held[a] = q
            taken[q] = True
        held = new_held
        for a in range(n_stn):
            s = held[a]
            if s >= 0:
                assign[s, k] = a
                used[s] += 1
    return assign


def a4_visibility(et, states, ctx: Context) -> np.ndarray:
    """Boolean (n, n_lunar_stations): elevation >= mask above the local sphere's horizon."""
    r = np.asarray(states, dtype=float)[:, :3]
    return np.stack([stn.elevation(et, r, ctx.rot_pa, ctx.pa_to_me) >= stn.mask_rad
                     for stn in ctx.lunar_stations], axis=1)


def a2_visibility(et, states, ctx: Context, **kwargs) -> "_gnss.GpsVisibility":
    """:class:`lunar_odts.gnss.GpsVisibility` with arrays (n, 24): all slots at all epochs."""
    et = np.asarray(et, dtype=float)
    r_geo, _ = ctx.constellation.state(et)
    r_e = ctx.earth(et)
    return _gnss.gps_visibility(np.asarray(states)[:, None, :3], r_e[:, None, :] + r_geo, r_e[:, None, :], **kwargs)


def a3_visibility(states_list: Sequence[np.ndarray]) -> dict:
    """{(i, j): bool (n,)} crosslink availability for i < j."""
    out = {}
    for i in range(len(states_list)):
        for j in range(i + 1, len(states_list)):
            out[(i, j)] = _m.crosslink_visible(states_list[i][:, :3], states_list[j][:, :3])
    return out


# ---------------------------------------------------------------------------------------------
# Block builders
# ---------------------------------------------------------------------------------------------
def build_a1(ctx: Context, et, states_list, names, hours_per_day: float = 8.0, params=None):
    """Range and range-rate blocks of the scheduled passes (one block pair per satellite and station
    and pass-set); returns (blocks, assign)."""
    visible = np.stack([a1_visibility(et, x, ctx) for x in states_list])
    assign = schedule_a1(visible, et, hours_per_day)
    blocks = []
    for s, x in enumerate(states_list):
        for a, stn in enumerate(ctx.earth_stations):
            m = assign[s] == a
            if m.any():
                blocks.append(_m.earth_range(et[m], x[m], stn, ctx.earth, ctx.itrf, params, sat=names[s]))
                blocks.append(_m.earth_range_rate(et[m], x[m], stn, ctx.earth, ctx.itrf, params, sat=names[s]))
    return blocks, assign


def build_a2(ctx: Context, et, states_list, names, params=None, **budget):
    """Pseudorange blocks for every (satellite, GPS slot) with visible epochs."""
    blocks = []
    for s, x in enumerate(states_list):
        v = a2_visibility(et, x, ctx, **budget)
        for k, slot in enumerate(ctx.constellation.names):
            m = v.visible[:, k]
            if m.any():
                blocks.append(_m.gnss_pseudorange(et[m], x[m], ctx.constellation, slot, ctx.earth, params,
                                                  clock_name=f"clk_{names[s]}", sat=names[s], **budget))
    return blocks


def build_a3(et, states_list, names, clocks_s=None):
    """Crosslink range and time-transfer blocks per visible pair; ``clocks_s`` maps name -> (n,) offsets [s]."""
    blocks = []
    vis3 = a3_visibility(states_list)
    for (i, j), m in vis3.items():
        if not m.any():
            continue
        ids = (names[i], names[j])
        blocks.append(_m.crosslink_range(et[m], states_list[i][m], states_list[j][m], ids))
        ci = 0.0 if not clocks_s else np.asarray(clocks_s.get(names[i], 0.0))
        cj = 0.0 if not clocks_s else np.asarray(clocks_s.get(names[j], 0.0))
        ci = ci[m] if np.ndim(ci) else ci
        cj = cj[m] if np.ndim(cj) else cj
        blocks.append(_m.crosslink_time_transfer(et[m], ci, cj, ids, (f"clk_{names[i]}", f"clk_{names[j]}")))
    return blocks


def build_a4(ctx: Context, et, states_list, names, params=None):
    """Lunar-station range and range-rate blocks for every visible epoch."""
    blocks = []
    for s, x in enumerate(states_list):
        v = a4_visibility(et, x, ctx)
        for a, stn in enumerate(ctx.lunar_stations):
            m = v[:, a]
            if m.any():
                blocks.append(_m.lunar_range(et[m], x[m], stn, ctx.rot_pa, ctx.pa_to_me, params, sat=names[s]))
                blocks.append(_m.lunar_range_rate(et[m], x[m], stn, ctx.rot_pa, ctx.pa_to_me, params, sat=names[s]))
    return blocks
