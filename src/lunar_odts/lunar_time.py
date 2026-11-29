"""Alternative lunar time definitions and the time offsets between them.

Units: s, km, km/s; time arguments are seconds (TDB seconds past J2000 in the rest of the package).
Frame of position vectors: MCI (ICRF axes, Moon centre).

Definitions (all expressed as the reading of the definition minus the reading of TCL at the same
event, ``D``; the offset between two definitions is the difference of their ``D``)
----------------------------------------------------------------------------------------------
``TCL``
    Lunar coordinate time of the IAU 2024 resolution (adopted in docs/models.md). ``D = 0``.
``TL2``
    Scaled lunar time, option 2 of Defraigne et al. (arXiv:2511.02709): TCL with the rate of a clock
    at rest on the lunar surface removed, TL = TCL - L_L (TCL - T_sync), L_L = GM/(R c^2) = 3.14e-11
    (:func:`surface_rate`). The text of the option was not read (only the abstract); the formula is
    an assumption of this study. ``D = -L_L (TCL - T_sync)``.
``TL3``
    Option 3: TCL with the mean TCL rate against TDB removed, TL = TCL - L_3 (TCL - T_sync) with
    L_3 = 6.798355238e-10 (LTE440, ``constants.LTE440``; 58.7 us/day). Published summaries
    quote both about 6.8e-10 and about 56 us/day (6.48e-10); the second differs from the first
    by L_L = 3.14e-11 (2.7 us/day), which is the surface-clock rate against TDB. The first is used.
``TCL_NOTIDE``
    Coordinate time computed without the Earth tidal potential in the proper-time integrand
    (dtau/dT = 1 - (U + v^2/2)/c^2 with U_tid,Earth dropped). The coordinate time is
    T = tau + integral (U + v^2/2)/c^2 dt, so dropping the term changes the reading of every
    satellite by ``D = - integral_{T_sync}^{T} U_tid,Earth / c^2 dt`` (different for each orbit).
``TCL_NOPOS``
    TCL evaluated at the Moon's centre and applied at the satellite: the position term
    -v_M . r / c^2 of TCL - TCB (:func:`lunar_odts.timescales.lunar_position_term`) is dropped,
    ``D = + v_M . r / c^2``.
``TDB_SAT``
    TDB at the satellite event, without the position term: ``D = -[(TCL - TDB)(centre)(T) - value at
    T_sync] + v_M . r / c^2``.

The synchronisation epoch ``T_sync`` is the start of the evaluation window (the scales are taken to
agree there); the position term has no synchronisation constant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.polynomial import legendre as L

from . import constants as K
from . import relativity as _rel
from . import timescales as _ts

__all__ = [
    "DEFINITIONS", "surface_rate", "L_L", "L_3", "scaled_from_tcl", "tcl_from_scaled",
    "position_offset", "rate_integral_table", "definition_offset",
]

_C2 = K.C_KM_S ** 2


def surface_rate(gm: float, radius: float) -> float:
    """Rate GM/(R c^2) [-] of a clock at rest on a sphere of radius ``radius`` [km] and GM ``gm`` [km^3/s^2].

    Neglects the rotation (v^2/2c^2 = 1e-16) and the figure of the Moon (J2 changes it by ~1e-4 relative).
    """
    return gm / (radius * _C2)


L_L = surface_rate(K.GM_MOON, K.MOON_MEAN_RADIUS_KM)    # [-] 3.14e-11 (DE440 GM, IAU reference radius)
L_3 = K.LTE440["dTCL_dTDB_minus_1"]                     # [-] 6.798355238e-10 (LTE440)

DEFINITIONS = ("TCL", "TL2", "TL3", "TCL_NOTIDE", "TCL_NOPOS", "TDB_SAT")


def scaled_from_tcl(tcl, t_sync: float, rate: float):
    """Scaled time TL = TCL - rate (TCL - T_sync) [s]; both in the same epoch label."""
    t = np.asarray(tcl, dtype=float)
    return t - rate * (t - t_sync)


def tcl_from_scaled(tl, t_sync: float, rate: float):
    """Inverse of :func:`scaled_from_tcl`: TCL = T_sync + (TL - T_sync)/(1 - rate)."""
    t = np.asarray(tl, dtype=float)
    return t_sync + (t - t_sync) / (1.0 - rate)


def position_offset(r_mci, v_moon_bary):
    """v_M . r / c^2 [s]: reading of TCL-at-the-centre minus TCL-at-the-satellite (minus the position term)."""
    return -_ts.lunar_position_term(r_mci, v_moon_bary)


def rate_integral_table(table: _rel.ProperTimeTable, names=("tide_earth",), sign: float = 1.0) -> _rel.ProperTimeTable:
    """Table of ``sign`` * integral of the selected rate terms of a proper-time table [s].

    ``table`` is a :class:`lunar_odts.relativity.ProperTimeTable`; ``names`` are keys of its ``terms`` (see
    :data:`lunar_odts.relativity.TERM_NAMES`). The terms at the quadrature nodes are integrated with the same
    composite Gauss-Legendre rule and Legendre interpolant as the table itself; zero at ``table.edges[0]``.
    The result is a ProperTimeTable (callable at ``et``, ``rate``).
    """
    n, nodes = len(table.coef), table.nodes
    xg, wg = L.leggauss(nodes)
    f = sign * sum(np.asarray(table.terms[k]) for k in names).reshape(n, nodes)
    h = table.interval
    cum = np.concatenate([[0.0], np.cumsum(0.5 * h * (f @ wg))])
    coef = np.linalg.solve(L.legvander(xg, nodes - 1), f.T).T
    anti = L.legint(coef.T, lbnd=-1.0, axis=0)
    return _rel.ProperTimeTable(table.et0, h, nodes, table.edges, cum, coef, anti, table.et_nodes, table.states,
                                table.terms)


def definition_offset(name: str, t, t_sync: float, *, tide_earth: Callable | None = None, r_mci=None, v_moon=None,
                      tdb_minus_tcl: Callable | None = None):
    """D = reading of definition ``name`` minus reading of TCL at the same satellite events [s].

    Parameters
    ----------
    t : array (n,)
        Epochs [s]; ``t_sync`` the synchronisation epoch (zero offset of the scaled and tidal definitions).
    tide_earth : callable, optional
        ``f(t)`` = integral of U_tid,Earth/c^2 from the table start (``rate_integral_table(table, ("tide_earth",))``)
        for ``TCL_NOTIDE``.
    r_mci, v_moon : arrays (n, 3), optional
        Satellite position relative to the Moon [km] and the Moon's barycentric velocity [km/s], ICRF axes, for
        ``TCL_NOPOS`` and ``TDB_SAT``.
    tdb_minus_tcl : callable, optional
        ``f(t)`` = TDB - TCL [s] at the Moon's centre (minus ``CoordinateTime.tcx_minus_tdb``), for ``TDB_SAT``.
    """
    t = np.asarray(t, dtype=float)
    if name == "TCL":
        return np.zeros_like(t)
    if name == "TL2":
        return -L_L * (t - t_sync)
    if name == "TL3":
        return -L_3 * (t - t_sync)
    if name == "TCL_NOTIDE":
        return -(np.asarray(tide_earth(t)) - np.asarray(tide_earth(t_sync)))
    if name == "TCL_NOPOS":
        return position_offset(r_mci, v_moon)
    if name == "TDB_SAT":
        g = np.asarray(tdb_minus_tcl(t)) - np.asarray(tdb_minus_tcl(t_sync))
        return g + position_offset(r_mci, v_moon)
    raise KeyError(f"unknown definition {name!r}; choose from {DEFINITIONS}")
