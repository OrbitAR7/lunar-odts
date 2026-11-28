"""Relativistic proper time of a lunar satellite clock.

Units: km, s, km/s, km^2/s^2 (potentials). Frame: MCI (ICRF axes, Moon-centred). Time argument
``et`` = TDB seconds past J2000 (the label of the independent variable of the tables, see below).

Model (to order c^-2)
---------------------
Proper time tau of a satellite clock against lunar coordinate time TCL,

    d tau / d TCL = 1 - [U(x) + v^2/2] / c^2,

x and v the satellite position and velocity in MCI. At this order the axes and time scale of the
Lunar Celestial Reference System coincide with MCI/TCL. The potential is

    U = U_moon + U_tid,Earth + U_tid,Sun,

U_moon the lunar field (GRGM1200A to the degree of the force model, same rotation as the force
model, positive sign U = GM/r + ...), and the exact tidal form of an external body b of mass GM_b at
r_b (relative to the Moon's centre)

    U_tid = GM_b [ 1/|r_b - x| - 1/|r_b| - x . r_b / |r_b|^3 ],

the external potential minus its value and gradient at the Moon's centre (those two parts belong to
the definition of TCL and to the free fall of the LCRS). The potential of the lunar solid tide
(order k2 times the tidal potential, below 1e-3 of it) is neglected.

Integration. d(tau - TCL)/d TCL = -[U + v^2/2]/c^2. The tables integrate this over ET (TDB) instead of
TCL: the factor dTCL/dET = 1 + 6.8e-10 changes the rate by 6.8e-10 relative, about 5e-21 in rate
and 7e-15 s over 14 days for a rate of 8e-12; it is neglected. Terms of order c^-4 are of order
(U/c^2)^2 ~ 1e-22 in rate (1e-16 s over 14 days) and are neglected. Integration constant: tau - TCL = 0
at the first epoch of the arc (the clock is synchronised at the start). The tables use ET as the
argument of tau - TCL; the difference between ET and TCL as an argument (about 1 s since 1977) changes
tau - TCL by the rate times that shift, about 1e-11 s, which is a choice of label, not of the model.

Composition with TDB: tau - TDB = (tau - TCL) + (TCL - TCB) + (TCB - TDB), with the middle term
from :func:`lunar_odts.timescales.tcl_minus_tcb_at` (it contains the -v_M . r / c^2 position term)
and the last from :func:`lunar_odts.timescales.tcb_minus_tdb`.

Shapiro delay of signals is part of the measurement model and is not in this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.polynomial import legendre as L

from . import constants as K
from . import gravity as _grav
from . import propagate as _prop
from . import timescales as _ts
from .forces import ForceModel

__all__ = [
    "tidal_potential", "rate_terms", "ProperTimeTable", "proper_minus_tcl", "proper_minus_tdb",
    "keplerian_periodic_term", "keplerian_mean_rate", "TERM_NAMES",
]

_C2 = K.C_KM_S ** 2
TERM_NAMES = ("central", "harmonic", "tide_earth", "tide_sun", "v2", "sum")


def tidal_potential(x, r_body, gm_body: float) -> float:
    """Tidal potential U_tid [km^2/s^2] of an external point mass at ``r_body`` [km] at ``x`` [km].

    U_tid = GM_b [1/|r_b - x| - 1/|r_b| - x . r_b/|r_b|^3] (same axes, origin at the Moon's centre).
    Written without cancellation: with q = x.(x - 2 r_b)/|r_b|^2 = delta - 2 eps, delta = |x|^2/|r_b|^2,
    eps = x . r_b/|r_b|^2 and s = sqrt(1 + q) = |r_b - x|/|r_b|,

        1/s - 1 + q/2 = h(q) = q^2 (s + 2) / (2 s (1 + s)^2)     (identity, no subtraction),

    and since q/2 + eps = delta/2,    U_tid = (GM_b/|r_b|) [ h(q) - delta/2 ].

    The remaining subtraction h - delta/2 is the genuine cancellation of the Legendre degree-2 term
    at the angle where P2(cos psi) = 0, which the potential itself has.
    """
    x = np.asarray(x, dtype=float)
    rb = np.asarray(r_body, dtype=float)
    rb2 = float(rb @ rb)
    delta = float(x @ x) / rb2
    eps = float(x @ rb) / rb2
    q = delta - 2.0 * eps
    s = math.sqrt(1.0 + q)
    h = q * q * (s + 2.0) / (2.0 * s * (1.0 + s) ** 2)
    return gm_body / math.sqrt(rb2) * (h - 0.5 * delta)


def rate_terms(et, states, force: ForceModel) -> dict[str, np.ndarray]:
    """Terms of the proper-time rate, each divided by c^2 (dimensionless), shape (n,).

    Parameters
    ----------
    et : array_like (n,)
        Epochs [s past J2000 TDB].
    states : array_like (n, 6)
        MCI position [km] and velocity [km/s].
    force : ForceModel
        Supplies the lunar field and its degree ``n_max``, ``gm_moon``, the rotation MCI -> MOON_PA
        and the Earth and Sun position providers (a body whose ``use_`` switch is off contributes
        zero). No parameter offsets are applied.

    Returns
    -------
    dict with keys ``central`` (GM/r), ``harmonic`` (lunar field of degree >= 1 to ``n_max``;
    degree 1 is zero in the principal-axis frame to coefficient accuracy), ``tide_earth``,
    ``tide_sun``, ``v2`` (v^2/2) and ``sum`` of all five; d(tau - TCL)/d TCL = -sum.
    """
    et = np.atleast_1d(np.asarray(et, dtype=float))
    X = np.atleast_2d(np.asarray(states, dtype=float))
    n = len(et)
    out = {k: np.zeros(n) for k in TERM_NAMES}
    field = force.field
    for i in range(n):
        r = X[i, :3]
        v = X[i, 3:]
        out["central"][i] = force.gm_moon / math.sqrt(r @ r)
        r_pa = np.asarray(force.rotation(et[i])) @ r
        out["harmonic"][i] = _grav.harmonic_potential(
            r_pa, field.cbar, field.sbar, force.gm_moon, field.r_ref, force.n_max, central=False)
        if force.use_earth:
            out["tide_earth"][i] = tidal_potential(r, force.earth_position(et[i]), force.gm_earth)
        if force.use_sun:
            out["tide_sun"][i] = tidal_potential(r, force.sun_position(et[i]), force.gm_sun)
        out["v2"][i] = 0.5 * (v @ v)
    out["sum"] = sum(out[k] for k in TERM_NAMES[:-1])
    return {k: val / _C2 for k, val in out.items()}


@dataclass(frozen=True)
class ProperTimeTable:
    """tau - TCL [s] on [et0, et1], from composite Gauss-Legendre quadrature of the rate.

    Per interval the rate is represented by the degree (nodes - 1) Legendre interpolant through
    the quadrature nodes (as :class:`lunar_odts.timescales.CoordinateTime`) and integrated
    analytically between interval ends; at the interval ends the value is the quadrature sum
    itself. Attributes: ``edges`` (n+1) interval ends [s past J2000], ``cum`` (n+1) tau - TCL at the
    edges, ``coef`` (n, nodes) and ``anti`` (nodes+1, n) Legendre coefficients of the rate and its
    antiderivative, ``et_nodes`` (n*nodes,), ``states`` (n*nodes, 6) the propagated MCI states at the
    nodes, ``terms`` the :func:`rate_terms` at the nodes (without the minus sign).
    """

    et0: float
    interval: float
    nodes: int
    edges: np.ndarray
    cum: np.ndarray
    coef: np.ndarray
    anti: np.ndarray
    et_nodes: np.ndarray
    states: np.ndarray
    terms: dict

    def __call__(self, et) -> np.ndarray:
        """tau - TCL [s] at ``et`` (zero at et0)."""
        t = np.asarray(et, dtype=float)
        if np.any(t < self.edges[0]) or np.any(t > self.edges[-1]):
            raise ValueError(f"et outside the table span [{self.edges[0]}, {self.edges[-1]}]")
        u = (t - self.edges[0]) / self.interval
        idx = np.minimum(np.floor(u).astype(int), len(self.coef) - 1)
        s = 2.0 * (u - idx) - 1.0
        A = self.anti[:, idx]
        return self.cum[idx] + 0.5 * self.interval * L.legval(s, A, tensor=False)

    def rate(self, et) -> np.ndarray:
        """d(tau - TCL)/dET [-] at ``et`` (interpolant of the integrand)."""
        t = np.asarray(et, dtype=float)
        u = (t - self.edges[0]) / self.interval
        idx = np.minimum(np.floor(u).astype(int), len(self.coef) - 1)
        s = 2.0 * (u - idx) - 1.0
        return L.legval(s, self.coef[idx].T, tensor=False)


def proper_minus_tcl(et0: float, et1: float, x0, force: ForceModel, interval: float = 3600.0,
                     nodes: int = 8, rtol: float = 1.0e-12) -> ProperTimeTable:
    """tau - TCL [s] along the trajectory from ``x0`` at ``et0``, on [et0, et1].

    The interval is shortened to (et1 - et0)/ceil((et1 - et0)/interval) so that the intervals tile
    the span; ``nodes`` Gauss-Legendre nodes per interval. The states at all nodes come from one
    :func:`lunar_odts.propagate.propagate` call (``force``, no parameter offsets).
    Integrand: -(U + v^2/2)/c^2 (see the module docstring); tau - TCL = 0 at ``et0``.
    """
    if et1 <= et0:
        raise ValueError("et1 must exceed et0")
    n = int(math.ceil((et1 - et0) / interval))
    h = (et1 - et0) / n
    xg, wg = L.leggauss(nodes)
    edges = et0 + h * np.arange(n + 1)
    ets = (edges[:-1, None] + 0.5 * h * (1.0 + xg[None, :])).ravel()
    res = _prop.propagate(x0, et0, ets, force, rtol=rtol)
    terms = rate_terms(ets, res.states, force)
    f = (-terms["sum"]).reshape(n, nodes)
    integrals = 0.5 * h * (f @ wg)
    cum = np.concatenate([[0.0], np.cumsum(integrals)])
    V = L.legvander(xg, nodes - 1)
    coef = np.linalg.solve(V, f.T).T
    anti = L.legint(coef.T, lbnd=-1.0, axis=0)
    return ProperTimeTable(et0, h, nodes, edges, cum, coef, anti, ets, res.states, terms)


def proper_minus_tdb(table: Callable, moon: _ts.CoordinateTime, et, r_mci, v_moon_bary):
    """tau - TDB [s] at ``et``: (tau - TCL) + (TCL - TCB) + (TCB - TDB).

    ``table`` is a :class:`ProperTimeTable` (or any callable ``table(et)`` giving tau - TCL),
    ``moon`` the lunar :class:`lunar_odts.timescales.CoordinateTime`, ``r_mci`` the satellite
    position relative to the Moon [km] and ``v_moon_bary`` the Moon's barycentric velocity [km/s]
    (ICRF axes) at ``et``; they enter through the position term -v_M . r / c^2 of TCL - TCB.
    """
    return (table(et) + _ts.tcl_minus_tcb_at(moon, et, r_mci, v_moon_bary)
            + _ts.tcb_minus_tdb(et))


def keplerian_periodic_term(x, gm: float):
    """Periodic part of tau - t for a Keplerian orbit, -2 (r . v)/c^2 [s] (x (..., 6) MCI [km, km/s]).

    Derivation: integrate -(2 mu/r - mu/(2a))/c^2 (U = mu/r, v^2 = mu (2/r - 1/a)) with
    n dt = (1 - e cos E) dE and r = a (1 - e cos E): mu dt/r = (mu/(a n)) dE = sqrt(mu a) dE and
    E - E0 = n (t - t0) + e (sin E - sin E0) (Kepler), so
    tau - t = -[ (3 mu/(2a)) (t - t0) + 2 sqrt(mu a) e (sin E - sin E0) ]/c^2.
    The periodic term -2 sqrt(mu a) e sin E/c^2 equals -2 (r . v)/c^2 because
    r . v = sqrt(mu a) e sin E. ``gm`` is unused (kept for symmetry with the mean rate; the
    expression is geometric in r . v).
    """
    X = np.asarray(x, dtype=float)
    return -2.0 * np.einsum("...i,...i->...", X[..., :3], X[..., 3:]) / _C2


def keplerian_mean_rate(a: float, gm: float) -> float:
    """Mean rate of tau - t for a Keplerian orbit, -3 gm/(2 a c^2) [-] (see the derivation above)."""
    return -1.5 * gm / (a * _C2)
