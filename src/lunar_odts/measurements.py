"""Measurement models with analytic partials, vectorised over epochs.

Instantaneous geometry: the geometric range at the measurement epoch, with no light time, no
aberration and no troposphere or ionosphere (docs/models.md gives their sizes). Time tags are
``et`` (TDB seconds past J2000). Units: km, km/s, s; clock offsets in seconds, with
d(range)/d(clock offset) = c [km/s]. Positions in MCI (ICRF axes, Moon-centred) unless named
otherwise. A measurement of a quantity y at epoch t_k from satellite state x_k = (r, v) returns a
:class:`MeasurementBlock` with y, its sigma, the partial H_x = d y / d x (n, 6) (or (n, 12) for two
satellites) and, for every parameter the measurement depends on, d y / d p (n,). Parameter names are
the global names of :mod:`lunar_odts.parameters`.

Observables
-----------
* A1 Earth-station two-way range rho = |r - r_s| + b and range rate rhodot = rho_hat . (v - v_s)
  (a Doppler observable expressed as a range rate), independent of the spacecraft clock.
* A2 GNSS pseudorange P = |r - r_g| + c (dt_rx - dt_g), r_g the GPS satellite in MCI.
* A3 crosslink: two-way range |r_i - r_j| (clock free) and two-way time transfer c (dt_i - dt_j).
  The time transfer observes only clock *differences*: a common offset of all clocks does not
  change any crosslink measurement (a datum defect of crosslink-only tracking, not weak
  observability), and likewise a common rate.
* A4 lunar-surface-station two-way range and range rate, same form as A1.

Derivatives: with rho = r - r_s, rho_hat = rho / |rho|: d rho / d r = rho_hat, d rho / d r_s =
-rho_hat; d rhodot / d r = (v_rel - rhodot rho_hat) / |rho| with v_rel = v - v_s, d rhodot / d v =
rho_hat, d rhodot / d r_s = -(v_rel - rhodot rho_hat) / |rho|, d rhodot / d v_s = -rho_hat. Station
and GNSS parameter partials follow by the chain rule from the position and velocity partials of
:mod:`lunar_odts.stations` and the offsets below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from . import constants as K
from . import gnss as _gnss
from . import stations as _stn

__all__ = [
    "MeasurementBlock", "earth_range", "earth_range_rate", "lunar_range", "lunar_range_rate",
    "gnss_pseudorange", "crosslink_range", "crosslink_time_transfer", "crosslink_visible",
    "SIGMA_RANGE_KM", "SIGMA_RANGE_RATE_KM_S", "SIGMA_CROSSLINK_KM",
]

C = K.C_KM_S
# Noise defaults, ASSUMPTIONS (typical of DSN two-way ranging and Doppler, not cited here: unverified):
SIGMA_RANGE_KM = 1.0e-3             # 1 m
SIGMA_RANGE_RATE_KM_S = 1.0e-7      # 0.1 mm/s at 60 s integration
SIGMA_CROSSLINK_KM = 3.0e-4         # 0.3 m (range) and 0.3 m equivalent (time transfer), assumptions


@dataclass
class MeasurementBlock:
    """Measurements of one kind between fixed participants at ``n`` epochs.

    Attributes
    ----------
    kind : str
        ``range``, ``range_rate``, ``pseudorange``, ``crosslink_range`` or ``time_transfer``.
    et : ndarray (n,)
    value : ndarray (n,)
        [km] or [km/s] (time transfer: c times a clock difference, [km]).
    sigma : ndarray (n,)
        1-sigma noise, same unit.
    participants : tuple of str
        e.g. (satellite, station) or (satellite_i, satellite_j).
    H_x : ndarray (n, 6) or (n, 12)
        d value / d (r, v) of the first (and second) satellite.
    partials : dict name -> ndarray (n,)
        d value / d parameter for every parameter the measurement depends on.
    meta : dict
        Extra per-epoch arrays (``cn0_dbhz`` for pseudoranges).
    """

    kind: str
    et: np.ndarray
    value: np.ndarray
    sigma: np.ndarray
    participants: tuple
    H_x: np.ndarray
    partials: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def _prep(et, states):
    et = np.atleast_1d(np.asarray(et, dtype=float))
    x = np.asarray(states, dtype=float)
    if x.ndim != 2 or x.shape != (len(et), 6):
        raise ValueError("states must have shape (n, 6) matching et")
    return et, x


def _sigma(s, n):
    return np.broadcast_to(np.asarray(s, dtype=float), (n,)).copy()


def _unit(rho):
    d = np.linalg.norm(rho, axis=1)
    return rho / d[:, None], d


def _ranging(kind, et, x, r_s, v_s, dparts, bias_name, params, sigma, participants, rate):
    """Shared A1/A4 geometry. ``dparts``: name -> (d r_s, d v_s) (n, 3)."""
    rho = x[:, :3] - r_s
    rh, d = _unit(rho)
    n = len(et)
    H = np.zeros((n, 6))
    parts = {}
    if not rate:
        bias = (params or {}).get(bias_name, 0.0)
        value = d + bias
        H[:, :3] = rh
        for name, (dr, _) in dparts.items():
            parts[name] = -np.sum(rh * dr, axis=1)
        parts[bias_name] = np.ones(n)
    else:
        vrel = x[:, 3:] - v_s
        value = np.sum(rh * vrel, axis=1)
        g = (vrel - value[:, None] * rh) / d[:, None]      # d rhodot / d r
        H[:, :3] = g
        H[:, 3:] = rh
        for name, (dr, dv) in dparts.items():
            parts[name] = -np.sum(g * dr, axis=1) - np.sum(rh * dv, axis=1)
        parts[bias_name] = np.zeros(n)           # the range bias does not enter the range rate
    return MeasurementBlock(kind, et, value, _sigma(sigma, n), participants, H, parts)


def earth_range(et, states, station: _stn.EarthStation, earth, itrf, params: Mapping[str, float] | None = None,
                sigma_km: float = SIGMA_RANGE_KM, sat: str = "sat") -> MeasurementBlock:
    """A1 two-way range [km] from an Earth station: |r - r_s| + b, b = ``rbias_<station>``.

    ``earth`` is the Earth :class:`EphemerisTable` and ``itrf`` the J2000 -> ITRF93 table. Depends
    on the satellite state, ``stn_<name>_x/y/z``, ``eop_rot_x/y/z``, ``earth_off_x/y/z`` and
    ``rbias_<name>``. Independent of the spacecraft clock (two-way).
    """
    et, x = _prep(et, states)
    r_s, v_s, dp = station.state(et, earth, itrf, params, partials=True)
    return _ranging("range", et, x, r_s, v_s, dp, f"rbias_{station.name}", params, sigma_km, (sat, station.name), False)


def earth_range_rate(et, states, station: _stn.EarthStation, earth, itrf, params: Mapping[str, float] | None = None,
                     sigma_km_s: float = SIGMA_RANGE_RATE_KM_S, sat: str = "sat") -> MeasurementBlock:
    """A1 range rate [km/s] from an Earth station: rho_hat . (v - v_s). The range bias does not enter."""
    et, x = _prep(et, states)
    r_s, v_s, dp = station.state(et, earth, itrf, params, partials=True)
    blk = _ranging("range_rate", et, x, r_s, v_s, dp, f"rbias_{station.name}", params, sigma_km_s,
                   (sat, station.name), True)
    return blk


def lunar_range(et, states, station: _stn.LunarStation, rot_pa, pa_to_me, params: Mapping[str, float] | None = None,
                sigma_km: float = SIGMA_RANGE_KM, sat: str = "sat") -> MeasurementBlock:
    """A4 two-way range [km] from a lunar surface station (parameters ``stn_<name>_*`` in MOON_ME axes,
    ``pa_rot_*``, ``rbias_<name>``)."""
    et, x = _prep(et, states)
    r_s, v_s, dp = station.state(et, rot_pa, pa_to_me, params, partials=True)
    return _ranging("range", et, x, r_s, v_s, dp, f"rbias_{station.name}", params, sigma_km, (sat, station.name), False)


def lunar_range_rate(et, states, station: _stn.LunarStation, rot_pa, pa_to_me, params: Mapping[str, float] | None = None,
                     sigma_km_s: float = SIGMA_RANGE_RATE_KM_S, sat: str = "sat") -> MeasurementBlock:
    """A4 range rate [km/s] from a lunar station; the station velocity is (dR/dt)^T Q^T M^T r_me from the
    rate of the PA rotation table."""
    et, x = _prep(et, states)
    r_s, v_s, dp = station.state(et, rot_pa, pa_to_me, params, partials=True)
    return _ranging("range_rate", et, x, r_s, v_s, dp, f"rbias_{station.name}", params, sigma_km_s,
                    (sat, station.name), True)


def gnss_pseudorange(et, states, constellation: _gnss.GpsConstellation, slot: str, earth,
                     params: Mapping[str, float] | None = None, clock_rx_s=0.0, clock_name: str = "clk_rx",
                     sigma_km=None, sat: str = "sat", **budget) -> MeasurementBlock:
    """A2 pseudorange [km]: |r - r_g| + c (dt_rx - dt_g).

    r_g = r_earth(et) + earth_off + r_slot(et) + (``gps_<slot>_x/y/z``), the slot's two-body position
    about the Earth's centre from ``constellation``. ``clock_rx_s`` is the receiver clock offset [s]
    (scalar or (n,), value only; the partial is c under the name ``clock_name``). The GNSS clock
    offset ``gps_<slot>_clk`` is taken from ``params`` (partial -c). If ``sigma_km`` is None the
    noise is the DLL thermal noise at the C/N0 of the link budget with ``budget`` keyword
    arguments (see :func:`lunar_odts.gnss.link_budget`); the C/N0 is returned in ``meta``.
    Depends on: satellite state, ``clock_name``, ``gps_<slot>_*``, ``gps_<slot>_clk``, ``earth_off_*``.
    """
    et, x = _prep(et, states)
    n = len(et)
    p = params or {}
    k = constellation.names.index(slot)
    r_geo, _ = constellation.state(et)
    off = np.array([p.get(f"gps_{slot}_{a}", 0.0) for a in "xyz"])
    d_earth = np.array([p.get(f"earth_off_{a}", 0.0) for a in "xyz"])
    r_e = earth(et)
    r_g = r_e + d_earth + r_geo[:, k] + off
    rho = x[:, :3] - r_g
    rh, d = _unit(rho)
    clk_g = p.get(f"gps_{slot}_clk", 0.0)
    value = d + C * (np.asarray(clock_rx_s, dtype=float) - clk_g)
    H = np.zeros((n, 6))
    H[:, :3] = rh
    parts = {clock_name: np.full(n, C), f"gps_{slot}_clk": np.full(n, -C)}
    for i, a in enumerate("xyz"):
        parts[f"gps_{slot}_{a}"] = -rh[:, i]
        parts[f"earth_off_{a}"] = -rh[:, i]
    vis = _gnss.gps_visibility(x[:, :3], r_e + d_earth + r_geo[:, k], r_e + d_earth, **budget)
    sig = _gnss.pseudorange_sigma_m(vis.cn0_dbhz) * 1e-3 if sigma_km is None else sigma_km
    return MeasurementBlock("pseudorange", et, value, _sigma(sig, n), (sat, slot), H, parts,
                            {"cn0_dbhz": vis.cn0_dbhz})


def crosslink_range(et, states_i, states_j, ids=("sat_i", "sat_j"), sigma_km: float = SIGMA_CROSSLINK_KM) -> MeasurementBlock:
    """A3 two-way range |r_i - r_j| [km]; clock free; H_x has shape (n, 12): columns 0-5 for i, 6-11 for j."""
    et, xi = _prep(et, states_i)
    _, xj = _prep(et, states_j)
    rh, d = _unit(xi[:, :3] - xj[:, :3])
    H = np.zeros((len(et), 12))
    H[:, :3] = rh
    H[:, 6:9] = -rh
    return MeasurementBlock("crosslink_range", et, d, _sigma(sigma_km, len(et)), tuple(ids), H, {})


def crosslink_time_transfer(et, clock_i_s, clock_j_s, ids=("sat_i", "sat_j"), clock_names=("clk_i", "clk_j"),
                            sigma_km: float = SIGMA_CROSSLINK_KM) -> MeasurementBlock:
    """A3 two-way time transfer c (dt_i - dt_j) [km]; partials +c and -c under ``clock_names``; H_x zeros (n, 12)."""
    et = np.atleast_1d(np.asarray(et, dtype=float))
    n = len(et)
    ci = np.broadcast_to(np.asarray(clock_i_s, dtype=float), (n,))
    cj = np.broadcast_to(np.asarray(clock_j_s, dtype=float), (n,))
    return MeasurementBlock("time_transfer", et, C * (ci - cj), _sigma(sigma_km, n), tuple(ids),
                            np.zeros((n, 12)), {clock_names[0]: np.full(n, C), clock_names[1]: np.full(n, -C)})


def crosslink_visible(r_i, r_j, moon_radius_km: float = K.MOON_MEAN_RADIUS_KM, grazing_margin_km: float = 50.0,
                      max_range_km: float = 20000.0):
    """Crosslink availability: the segment clears the Moon's ball of radius 1737.4 + 50 km (assumption)
    and the range is at most 20 000 km (assumption)."""
    from . import visibility as vis

    r_i, r_j = np.asarray(r_i, dtype=float), np.asarray(r_j, dtype=float)
    ok = vis.segment_clear(r_i, r_j, np.zeros(3), moon_radius_km + grazing_margin_km)
    return np.asarray(ok) & (np.linalg.norm(r_i - r_j, axis=-1) <= max_range_km)
