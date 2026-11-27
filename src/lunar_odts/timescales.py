"""Time scales: TDB, TT, TCB and coordinate time of the Earth (TCG) or the Moon (TCL).

Time argument: ``et`` = TDB seconds past J2000 (SPICE ET), float64. Units: s, km.

Precision convention. A float64 ET near 2026 (about 8e8 s) has a resolution of about
1.2e-7 s. Time-scale functions therefore return small *offsets* such as
``tdb_minus_tt(et)`` or ``tcl_minus_tdb(et)``, never an absolute TCL or TCB as one
float (adding the offset to ET would discard the offset's precision). Functions that
accept or return an absolute epoch (``tdb_from_tt``, ``tdb_from_tcx``) are limited to
the ET resolution, about 2 ulp.

Definitions
-----------
* TCB and TDB (IAU 2006 B3): TDB = TCB - L_B (TCB - T0) + TDB0, so
  TCB - TDB = L_B (TCB - T0) - TDB0, exactly (no SPICE).
* TDB - TT: the SPICE leap-second-kernel formula (two-term series, DELTET/K, EB, M)
  with its parameters read from the loaded LSK at build time.
* Coordinate time of a body X (Earth: TCG; Moon: TCL), IAU 2000 B1.3/B1.5 form:
  d(TCB - TCX)/dTCB = [v_X^2/2 + U_ext(x_X)] / c^2, with v_X the barycentric velocity
  (ICRF axes) and U_ext the Newtonian potential of all other bodies at x_X. The time
  argument is ET, so d/dET = (1/(1 - L_B)) d/dTCB. Integration constant:
  TCB - TCX = 0 at TCB = T0. This is the IAU 2000 B1.5 convention for TCG and is an
  assumption for TCL (the IAU 2024 text is not reproduced here); the constant only
  shifts TCL - TDB by a constant.
* Terms of order c^-4 are neglected; their size in rate is about 1e-16 (the product
  of the c^-2 terms squared, ~(1.5e-8)^2 = 2e-16). The conversion of DE440 TDB-scaled
  velocities and GM to TCB units changes the rate by about L_B * 1.5e-8 = 2e-16 and is
  also neglected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import spiceypy as sp
from numpy.polynomial import legendre as L

from . import constants as K
from . import spice as _spice

__all__ = [
    "ET_T0", "tcb_minus_tdb", "TimeTable", "CoordinateTime", "tcl_minus_tdb",
    "tt_minus_tdb_integrated", "tcl_minus_tcb_at", "lunar_position_term",
    "quadrature_error_estimate",
]

# T0 as an ET (TDB label, seconds past J2000): at TCB = T0 the TDB label is T0 + TDB0.
ET_T0 = K.T0_ET_LABEL_S + K.TDB0_S
_C2 = K.C_KM_S ** 2


def tcb_minus_tdb(et):
    """TCB - TDB [s] at ``et`` (TDB s past J2000), exact IAU 2006 B3 inversion.

    TDB - (T0 + TDB0) = (1 - L_B)(TCB - T0), so TCB - TDB = L_B (TCB - T0) - TDB0.
    """
    x = (np.asarray(et, dtype=float) - ET_T0) / (1.0 - K.L_B)
    return K.L_B * x - K.TDB0_S


def _fixed_point(target, offset_fn, sign, name, max_iter=20):
    """Solve et = target + sign*offset_fn(et) by fixed-point iteration (|d offset/dt| ~ 1e-9)."""
    target = np.asarray(target, dtype=float)
    et = target.copy()
    for _ in range(max_iter):
        new = target + sign * offset_fn(et)
        if np.all(np.abs(new - et) <= np.spacing(np.abs(new))):
            return new
        et = new
    raise RuntimeError(f"{name}: fixed-point iteration did not converge in {max_iter} steps")


@dataclass(frozen=True)
class TimeTable:
    """TDB - TT from the LSK two-term series, parameters tabulated from a kernel set.

    TDB - TT = K sin(E), E = M + EB sin(M), M = M0 + Mdot * ET (SPICE ``DELTET`` constants:
    K = 1.657e-3 s, EB = 1.671e-2, M0 = 6.239996 rad, Mdot = 1.99096871e-7 rad/s).
    Source: SPICE required reading, time.req (deltet).
    """

    k: float
    eb: float
    m0: float
    mdot: float

    @classmethod
    def build(cls, kernel_set: str = "de440") -> "TimeTable":
        """Read the DELTET constants from the leap-second kernel of ``kernel_set``."""
        with _spice.kernel_set(kernel_set):
            k = sp.gdpool("DELTET/K", 0, 1)[0]
            eb = sp.gdpool("DELTET/EB", 0, 1)[0]
            m = sp.gdpool("DELTET/M", 0, 2)
        return cls(float(k), float(eb), float(m[0]), float(m[1]))

    def tdb_minus_tt(self, et):
        """TDB - TT [s] at ``et`` [s past J2000 TDB]."""
        M = self.m0 + self.mdot * np.asarray(et, dtype=float)
        return self.k * np.sin(M + self.eb * np.sin(M))

    def tt_minus_tdb(self, et):
        """TT - TDB [s] at ``et``."""
        return -self.tdb_minus_tt(et)

    def tdb_from_tt(self, tt):
        """TDB epoch [s past J2000] for a TT epoch ``tt`` [s past J2000 TT] (fixed point).

        Resolution limited to the float64 spacing of ET (about 1.2e-7 s).
        """
        return _fixed_point(tt, self.tdb_minus_tt, 1.0, "tdb_from_tt")

    def tt_from_tdb(self, et):
        """TT epoch [s past J2000 TT] for ``et``: ET - (TDB - TT)."""
        return np.asarray(et, dtype=float) - self.tdb_minus_tt(et)


@dataclass(frozen=True)
class CoordinateTime:
    """Cumulative TCB - TCX for X = Earth (399) or Moon (301), tabulated on a grid.

    Built from DE440/DE421 barycentric states. The grid is anchored at T0 (ET_T0), where
    TCB - TCX = 0 by convention. Composite Gauss-Legendre quadrature, ``nodes`` nodes per
    interval of ``interval`` seconds (default 8 nodes, 4 days). With 8 nodes the rule is
    exact for polynomials of degree 15; a 4-day interval spans 0.92 rad of the Moon's
    27.3-day orbital phase (the fastest relevant integrand term besides the monthly
    harmonics), so the truncation error is far below 1e-12 s (see
    :func:`quadrature_error_estimate` for the measured 4-day against 2-day difference).
    Between interval ends, the integrand is the degree-7 Legendre interpolant through the
    quadrature nodes and is integrated analytically.

    Attributes are the table; use the methods.
    """

    body: int
    interval: float
    k0: int
    nodes: int
    cum: np.ndarray     # (n+1,) TCB - TCX at interval ends [s]
    coef: np.ndarray    # (n, nodes) Legendre coefficients of dF/dET on each interval [s/s]
    anti: np.ndarray    # (nodes+1, n) Legendre antiderivative coefficients (lbnd = -1)

    @classmethod
    def build(cls, body: int, et0: float, et1: float, kernel_set: str = "de440",
              interval: float = 4 * 86400.0, nodes: int = 8) -> "CoordinateTime":
        """Integrate dF/dET = [v^2/2 + U_ext]/c^2 /(1 - L_B) over a grid covering [et0, et1] and T0.

        Parameters
        ----------
        body : int
            399 (Earth, TCG) or 301 (Moon, TCL).
        et0, et1 : float
            Span [s past J2000 TDB] over which evaluation is required.
        kernel_set : str
            ``"de440"`` or ``"de421"``.

        Raises
        ------
        SpiceCoverageError
            If the grid (which always includes T0, 1977-01-01) is outside SPK coverage.
        """
        if body == 399:
            other = [10, *K.PLANET_BARYCENTRES, 301]
        elif body == 301:
            other = [10, *K.PLANET_BARYCENTRES, 399]
        else:
            raise ValueError("body must be 399 (Earth) or 301 (Moon)")
        lo, hi = min(et0, ET_T0), max(et1, ET_T0)
        kmin = int(np.floor((lo - ET_T0) / interval))
        kmax = int(np.ceil((hi - ET_T0) / interval))
        n = kmax - kmin
        starts = ET_T0 + interval * (kmin + np.arange(n))
        x, w = L.leggauss(nodes)
        ets = (starts[:, None] + 0.5 * interval * (1.0 + x[None, :]))
        flat = ets.ravel()
        with _spice.kernel_set(kernel_set):
            a, b = _spice.coverage(kernel_set)
            if starts[0] < a or starts[-1] + interval > b:
                raise _spice.SpiceCoverageError(
                    f"grid [{starts[0]}, {starts[-1] + interval}] outside coverage [{a}, {b}]")
            st, _ = sp.spkezr(str(body), flat, "J2000", "NONE", "0")
            st = np.asarray(st)
            r_x, v_x = st[:, :3], st[:, 3:]
            U = np.zeros(len(flat))
            for a_id in other:
                sa, _ = sp.spkezr(str(a_id), flat, "J2000", "NONE", "0")
                d = r_x - np.asarray(sa)[:, :3]
                U += K.GM_DE440[a_id] / np.linalg.norm(d, axis=1)
        g = (0.5 * np.einsum("ij,ij->i", v_x, v_x) + U) / _C2 / (1.0 - K.L_B)
        f = g.reshape(n, nodes)
        integrals = 0.5 * interval * (f @ w)
        # cumulative at interval ends, zero at the end index where start == ET_T0 (index -kmin)
        c = np.concatenate([[0.0], np.cumsum(integrals)])
        cum = c - c[-kmin]
        V = L.legvander(x, nodes - 1)
        coef = np.linalg.solve(V, f.T).T
        anti = L.legint(coef.T, lbnd=-1.0, axis=0)
        return cls(body, float(interval), kmin, nodes, cum, coef, anti)

    @property
    def span(self) -> tuple[float, float]:
        """ET span [s] of the table."""
        return (ET_T0 + self.interval * self.k0,
                ET_T0 + self.interval * (self.k0 + len(self.coef)))

    def tcb_minus_tcx(self, et):
        """TCB - TCX [s] at ``et`` (integration constant: zero at TCB = T0)."""
        t = np.asarray(et, dtype=float)
        lo, hi = self.span
        if np.any(t < lo) or np.any(t > hi):
            raise ValueError(f"et outside table span [{lo}, {hi}]")
        u = (t - lo) / self.interval
        idx = np.minimum(np.floor(u).astype(int), len(self.coef) - 1)
        s = 2.0 * (u - idx) - 1.0
        A = self.anti[:, idx]
        return self.cum[idx] + 0.5 * self.interval * L.legval(s, A, tensor=False)

    def tcx_minus_tdb(self, et):
        """TCX - TDB [s] = (TCB - TDB) - (TCB - TCX)."""
        return tcb_minus_tdb(et) - self.tcb_minus_tcx(et)

    def tdb_from_tcx(self, tcx):
        """TDB epoch [s past J2000] for a TCX epoch ``tcx`` (fixed point; ET resolution)."""
        return _fixed_point(tcx, self.tcx_minus_tdb, -1.0, "tdb_from_tcx")


def tcl_minus_tdb(moon: CoordinateTime, et):
    """TCL - TDB [s] at ``et`` from a Moon (301) table. Offset form; see module docstring."""
    if moon.body != 301:
        raise ValueError("table is not for the Moon")
    return moon.tcx_minus_tdb(et)


def tt_minus_tdb_integrated(earth: CoordinateTime, et):
    """TT - TDB [s] from the integrated TCG: TT = TCG - L_G (TCG - T0) (IAU 2000 B1.9).

    TT - TDB = (TCB - TDB) - F - L_G (x - F), x = TCB - T0, F = TCB - TCG. This is the
    validation route for the integrator.
    """
    if earth.body != 399:
        raise ValueError("table is not for the Earth")
    et = np.asarray(et, dtype=float)
    F = earth.tcb_minus_tcx(et)
    x = (et - ET_T0) / (1.0 - K.L_B)
    return tcb_minus_tdb(et) - F - K.L_G * (x - F)


def lunar_position_term(r_mci, v_moon_bary):
    """Position term of TCL - TCB for a point off the Moon's centre [s].

    -v_M . (x - x_M) / c^2 with ``r_mci`` = x - x_M [km, ICRF axes] and ``v_moon_bary`` the
    Moon's barycentric velocity [km/s, ICRF axes] (IAU 2000 B1.5 analogue). About 3.3 us
    for 10,000 km along v_M (v_M ~ 30 km/s): it is far above ns-level timing needs and
    cannot be dropped for orbiting clocks.
    """
    r = np.asarray(r_mci, dtype=float)
    v = np.asarray(v_moon_bary, dtype=float)
    return -np.einsum("...i,...i->...", v, r) / _C2


def tcl_minus_tcb_at(moon: CoordinateTime, et, r_mci, v_moon_bary):
    """TCL - TCB [s] at a point x with x - x_M = ``r_mci`` [km] at ``et``.

    -(TCB - TCL)(centre) - v_M . r / c^2. Equals the centre value when r = 0.
    """
    if moon.body != 301:
        raise ValueError("table is not for the Moon")
    return -moon.tcb_minus_tcx(et) + lunar_position_term(r_mci, v_moon_bary)


def quadrature_error_estimate(body: int, et0: float, et1: float, kernel_set: str = "de440") -> float:
    """Maximum |F(4 d) - F(2 d)| [s] at the 4-day grid ends, as a quadrature error estimate.

    The 2-day table is the more accurate; the difference bounds the 4-day error.
    """
    c4 = CoordinateTime.build(body, et0, et1, kernel_set, interval=4 * 86400.0)
    c2 = CoordinateTime.build(body, et0, et1, kernel_set, interval=2 * 86400.0)
    lo, hi = c4.span
    ends = ET_T0 + c4.interval * (c4.k0 + np.arange(len(c4.cum)))
    ok = (ends >= c2.span[0]) & (ends <= c2.span[1])
    return float(np.max(np.abs(c4.cum[ok] - c2.tcb_minus_tcx(ends[ok]))))
