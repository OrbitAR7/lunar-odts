"""Broadcast message representations of a predicted orbit and clock: Chebyshev series and a Keplerian
parameter set with corrections.

Units: km, km/s, s, rad. Frame: MCI (ICRF axes, Moon centre; inertial). ``t`` is any time argument in seconds
(TDB seconds past J2000 in the rest of the package); the fit interval is [t0, t0 + T].

What a message represents
-------------------------
A message approximates the *predicted* trajectory r(t), v(t) and clock bias b(t) over a fit interval. The
representation error  delta_rep(t) = message(t) - predicted(t)  is deterministic. It is computed here on the
reference trajectory (the predicted trajectory of the covariance analysis is the reference trajectory plus
the estimated deviation, metres to kilometres, and the fit error is a property of the orbit shape; the change
of delta_rep from a 10 m deviation is measured in the tests and in docs/models.md).

Chebyshev message
-----------------
Each position component is a series  r_k(t) = sum_{j=0}^{N} c_{kj} T_j(x),  x = 2 (t - t0)/T - 1  (T_j the
Chebyshev polynomial of the first kind). Velocity is the derivative of the same series,
v = (2/T) dr/dx (it is not fitted separately), acceleration the second derivative. The coefficients come from
interpolation at the N + 1 Chebyshev nodes of the first kind when exactly N + 1 samples are given (a square
solve), or from linear least squares on M >= 3 N samples; any other number of samples raises. Both converge at
the same geometric rate, rho^-N (Trefethen 2013, chapter 8; docs/models.md).

Keplerian-plus-corrections message
----------------------------------
The inertial analogue of the GPS LNAV ephemeris (IS-GPS-200, Table 20-III for the parameters, Table 20-IV for
the user algorithm; the formulas below are the ones of that table with the Earth rotation rate set to zero,
because MCI is inertial). Parameters, in this order (``KEPLER_PARAMETER_NAMES``): sqrt(A) [km^0.5], e, i0, Omega0,
omega, M0 [rad, reference epoch toe = t0 + T/2], Delta n [rad/s], IDOT [rad/s], OMEGADOT [rad/s], Cuc, Cus [rad],
Crc, Crs [km], Cic, Cis [rad]. With mu the lunar GM (constants.GM_MOON, DE440; the force model uses the GRGM1200A
header value, which differs by 2.4e-8 relative; the difference is absorbed by Delta n and sqrt(A) in the fit),
tk = t - toe:

    n = sqrt(mu/A^3) + Delta n,   M = M0 + n tk,   M = E - e sin E,
    nu = atan2( sqrt(1-e^2) sin E, cos E - e ),   Phi = nu + omega,
    du = Cus sin 2Phi + Cuc cos 2Phi,  dr = Crc cos 2Phi + Crs sin 2Phi,  di = Cic cos 2Phi + Cis sin 2Phi,
    u = Phi + du,  r = A (1 - e cos E) + dr,  i = i0 + di + IDOT tk,  Omega = Omega0 + OMEGADOT tk,
    x' = r cos u,  y' = r sin u,
    X = x' cos Omega - y' cos i sin Omega,  Y = x' sin Omega + y' cos i cos Omega,  Z = y' sin i.

The ICD's Omega_k = Omega0 + (OMEGADOT - Omega_e) tk - Omega_e toe becomes Omega0 + OMEGADOT tk for Omega_e = 0.
The ICD table was reproduced from memory when this module was written; it was not re-read (see docs/references.bib).

Velocity is the analytic time derivative of the user algorithm:  E' = n/(1 - e cos E),
nu' = sqrt(1-e^2) E'/(1 - e cos E),  u' = nu'(1 + 2 (Cus cos 2Phi - Cuc sin 2Phi)),
r' = A e sin E E' + 2 nu'(Crs cos 2Phi - Crc sin 2Phi),  i' = IDOT + 2 nu'(Cis cos 2Phi - Cic sin 2Phi),
x'' = r' cos u - r u' sin u,  y'' = r' sin u + r u' cos u (primes in x'' denote the time derivative), and the
rotation Q(Omega, i) = [col1 col2] applied to (x', y'):
v = col1 x'' + col2 y'' + OMEGADOT (dcol1/dOmega x' + dcol2/dOmega y') + i' (dcol2/di) y'.
The tests compare it with central differences. The parameters are fitted in two stages by non-linear least squares
(``scipy.optimize.least_squares``, ``dogbox``, ``x_scale="jac"``, complex-step Jacobian, tolerances 1e-12; ``trf`` and ``lm`` stall on the nearly degenerate
parameters of short arcs, 15 parameters with Jacobian singular values spanning 1e-8, while ``dogbox`` from several perturbed starts
reaches the same minimum in about 20 iterations) to the position samples, stage 1 fits the six elements alone, started at the osculating elements at toe, stage 2 all 15 parameters (corrections started at zero). Non-convergence raises.

Clock conventions (``clock_convention``)
----------------------------------------
The message clock is a polynomial a0 + a1 dt + a2 dt^2 about t_ref = t0 + T/2 (GNSS-like, degree 2).
``"user"``  (GNSS-like): the user adds the relativistic correction  -2 r.v/c^2  computed from the broadcast
    ephemeris (IS-GPS-200 Section 20.3.3.3.3.1: dt_r = F e sqrt(A) sin E with F = -2 sqrt(mu)/c^2, equal to
    -2 r.v/c^2 for a Keplerian orbit, :func:`lunar_odts.relativity.keplerian_periodic_term`); the polynomial fits
    predicted clock minus that correction. The representation error then contains the difference between the full-model
    periodic term and -2 r.v/c^2, and the polynomial residual.
``"polynomial"``: the polynomial fits the predicted clock including the periodic relativistic term; the user adds
    nothing.
The predicted clock is the estimated clock-model mean (linear in time) plus tau - TCL along the reference
trajectory (:func:`predicted_clock`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.polynomial import chebyshev as _cheb
from scipy.optimize import least_squares

from . import constants as K
from . import relativity as _rel

__all__ = [
    "KEPLER_PARAMETER_NAMES", "ChebyshevMessage", "KeplerianMessage", "fit_chebyshev", "fit_keplerian",
    "predicted_clock", "representation_error", "RepresentationError", "chebyshev_nodes", "kepler_user_state",
]

_C2 = K.C_KM_S ** 2
_EDGE_TOL_S = 1e-6
KEPLER_PARAMETER_NAMES = ("sqrtA", "e", "i0", "Omega0", "omega", "M0", "dn", "idot", "Omegadot",
                          "Cuc", "Cus", "Crc", "Crs", "Cic", "Cis")
_CLOCK_CONVENTIONS = ("user", "polynomial")


def chebyshev_nodes(t0: float, T: float, N: int) -> np.ndarray:
    """The N + 1 Chebyshev nodes of the first kind mapped to [t0, t0 + T] [s], ascending: x_k = cos((2k+1) pi/(2N+2))."""
    k = np.arange(N + 1)
    x = np.cos((2 * k + 1) * np.pi / (2 * N + 2))[::-1]
    return t0 + 0.5 * T * (x + 1.0)


def predicted_clock(t, t_ref: float, bias: float, drift: float, tau_minus_tcl: Callable | None = None) -> np.ndarray:
    """Predicted clock bias [s] at ``t``: estimated linear clock mean plus tau - TCL.

    ``bias`` [s] and ``drift`` [s/s] are the clock-model mean at ``t_ref`` (two-state clock: exactly linear in
    time); ``tau_minus_tcl`` is a callable ``f(t)`` [s] such as a :class:`lunar_odts.relativity.ProperTimeTable`
    (None: not included)."""
    t = np.asarray(t, dtype=float)
    out = bias + drift * (t - t_ref)
    if tau_minus_tcl is not None:
        out = out + np.asarray(tau_minus_tcl(t), dtype=float)
    return out


# ---------------------------------------------------------------------------------------------
# Clock polynomial
# ---------------------------------------------------------------------------------------------
def _fit_clock(t, clock, t_ref, T, rel):
    t = np.asarray(t, dtype=float)
    clock = np.asarray(clock, dtype=float)
    if clock.shape != t.shape:
        raise ValueError("clock must have one value per sample")
    if len(t) < 3:
        raise ValueError("a degree-2 clock polynomial needs at least 3 samples")
    target = clock if rel is None else clock - rel
    h = 0.5 * T
    V = np.vander((t - t_ref) / h, 3, increasing=True)
    c, *_ = np.linalg.lstsq(V, target, rcond=None)
    return c / h ** np.arange(3)           # a0 [s], a1 [s/s], a2 [1/s]


class _MessageBase:
    """Clock and interval handling shared by the two message types."""

    def _check(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if np.any(t < self.t0 - _EDGE_TOL_S) or np.any(t > self.t0 + self.T + _EDGE_TOL_S):
            raise ValueError(f"time outside the fit interval [{self.t0}, {self.t0 + self.T}]")
        return t

    def _rel(self, t):
        x = self._state_raw(t)
        return _rel.keplerian_periodic_term(x, 0.0)

    def clock(self, t) -> np.ndarray:
        """Message clock bias [s] at ``t`` (polynomial, plus -2 r.v/c^2 of the broadcast ephemeris for the ``"user"`` convention)."""
        t = self._check(t)
        dt = t - self.t_clock_ref
        out = self.clock_coef[0] + self.clock_coef[1] * dt + self.clock_coef[2] * dt * dt
        if self.clock_convention == "user":
            out = out + self._rel(t)
        return out

    def clock_rate(self, t) -> np.ndarray:
        """Message clock drift [s/s]: polynomial derivative, plus d(-2 r.v/c^2)/dt = -2 (v.v + r.a)/c^2 for ``"user"``."""
        t = self._check(t)
        dt = t - self.t_clock_ref
        out = self.clock_coef[1] + 2.0 * self.clock_coef[2] * dt
        if self.clock_convention == "user":
            x = self._state_raw(t)
            a = self._accel_raw(t)
            out = out - 2.0 * (np.sum(x[:, 3:] ** 2, axis=1) + np.sum(x[:, :3] * a, axis=1)) / _C2
        return out

    def state(self, t) -> np.ndarray:
        """Position [km] and velocity [km/s] (n, 6) at ``t`` inside the fit interval (raises outside)."""
        return self._state_raw(self._check(t))

    def acceleration(self, t) -> np.ndarray:
        """Acceleration [km/s^2] (n, 3) of the broadcast ephemeris at ``t``."""
        return self._accel_raw(self._check(t))


@dataclass(frozen=True)
class ChebyshevMessage(_MessageBase):
    """Chebyshev message (module docstring). ``coef`` (3, N+1) [km]; ``clock_coef`` (3,) [s, s/s, 1/s] about ``t_clock_ref``."""

    t0: float
    T: float
    coef: np.ndarray
    clock_coef: np.ndarray
    t_clock_ref: float
    clock_convention: str

    @property
    def degree(self) -> int:
        return self.coef.shape[1] - 1

    def _x(self, t):
        return 2.0 * (np.asarray(t, dtype=float) - self.t0) / self.T - 1.0

    def _state_raw(self, t):
        x = self._x(t)
        out = np.empty((len(x), 6))
        for k in range(3):
            c = self.coef[k]
            out[:, k] = _cheb.chebval(x, c)
            out[:, 3 + k] = (2.0 / self.T) * _cheb.chebval(x, _cheb.chebder(c))
        return out

    def _accel_raw(self, t):
        x = self._x(t)
        return np.stack([(2.0 / self.T) ** 2 * _cheb.chebval(x, _cheb.chebder(c, 2)) for c in self.coef], axis=1)


def fit_chebyshev(t, r, t0: float, T: float, N: int, clock=None, clock_convention: str = "user") -> ChebyshevMessage:
    """Fit the Chebyshev message of degree ``N`` to positions ``r`` (M, 3) [km] at times ``t`` (M,) in [t0, t0 + T].

    M = N + 1: interpolation (the samples should be at :func:`chebyshev_nodes`; this is not checked, any distinct
    times give the interpolant but only Chebyshev nodes keep it well conditioned). M >= 3 N: least squares.
    Other M raise. ``clock`` (M,) [s] are the predicted clock biases at the samples (None: a zero clock polynomial);
    ``clock_convention`` is ``"user"`` or ``"polynomial"`` (module docstring)."""
    t = np.asarray(t, dtype=float)
    r = np.asarray(r, dtype=float)
    if r.shape != (len(t), 3):
        raise ValueError("r must have shape (len(t), 3)")
    M = len(t)
    if clock_convention not in _CLOCK_CONVENTIONS:
        raise ValueError(f"clock_convention must be one of {_CLOCK_CONVENTIONS}")
    if M != N + 1 and M < 3 * N:
        raise ValueError(f"{M} samples for degree {N}: use N + 1 (interpolation) or at least 3 N (least squares)")
    if np.any(t < t0 - _EDGE_TOL_S) or np.any(t > t0 + T + _EDGE_TOL_S):
        raise ValueError("samples outside the fit interval")
    x = 2.0 * (t - t0) / T - 1.0
    coef = np.stack([_cheb.chebfit(x, r[:, k], N) for k in range(3)])
    t_ref = t0 + 0.5 * T
    msg = ChebyshevMessage(t0, T, coef, np.zeros(3), t_ref, clock_convention)
    if clock is not None:
        rel = msg._rel(t) if clock_convention == "user" else None
        msg = ChebyshevMessage(t0, T, coef, _fit_clock(t, clock, t_ref, T, rel), t_ref, clock_convention)
    return msg


# ---------------------------------------------------------------------------------------------
# Keplerian message
# ---------------------------------------------------------------------------------------------
def _solve_kepler(M, e):
    """Eccentric anomaly E from M = E - e sin E by Newton's method (vectorised; real or complex M and e, e < 0.95).

    Newton steps until the step is below 1e-15 |E|, then two more steps (so that the imaginary part carried by a complex-step
    derivative is converged too). Raises if it does not converge in 100 iterations."""
    M = np.asarray(M)
    E = M + e * np.sin(M)
    for it in range(100):
        d = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - d
        if np.all(np.abs(d) < 1e-15 * np.maximum(1.0, np.abs(E))):
            for _ in range(2):
                E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
            return E
    raise ValueError("Kepler equation did not converge")


def kepler_user_state(p, tk, gm: float = K.GM_MOON, velocity: bool = True) -> np.ndarray:
    """MCI position [km] and (optionally) velocity [km/s] of the user algorithm (module docstring) at ``tk`` = t - toe [s].

    ``p`` is the 15-vector in the order of ``KEPLER_PARAMETER_NAMES`` (it may be complex: the position is written without
    branch cuts, so the fit uses complex-step Jacobians; mean anomaly reduced modulo 2 pi through the real part). Returns
    (n, 6), or (n, 3) without velocity. Position only: ``velocity=False``."""
    sA, e, i0, Om0, om, M0, dn, idot, Omd, Cuc, Cus, Crc, Crs, Cic, Cis = p
    tk = np.atleast_1d(np.asarray(tk, dtype=float))
    A = sA * sA
    n = np.sqrt(gm / A**3) + dn
    Mk = M0 + n * tk
    Mk = Mk - 2.0 * np.pi * np.round(np.real(Mk) / (2.0 * np.pi))
    E = _solve_kepler(Mk, e)
    cE, sE = np.cos(E), np.sin(E)
    s1 = np.sqrt(1.0 - e * e)
    den = 1.0 - e * cE
    cn, sn = (cE - e) / den, s1 * sE / den                      # cos nu, sin nu (no atan2)
    com, som = np.cos(om), np.sin(om)
    cP, sP = cn * com - sn * som, sn * com + cn * som           # cos Phi, sin Phi, Phi = nu + omega
    c2, s2 = 2.0 * cP * cP - 1.0, 2.0 * sP * cP
    du = Cus * s2 + Cuc * c2
    cdu, sdu = np.cos(du), np.sin(du)
    cu, su = cP * cdu - sP * sdu, sP * cdu + cP * sdu           # u = Phi + du
    rk = A * den + Crc * c2 + Crs * s2
    ik = i0 + Cic * c2 + Cis * s2 + idot * tk
    Om = Om0 + Omd * tk
    ci, si, cO, sO = np.cos(ik), np.sin(ik), np.cos(Om), np.sin(Om)
    xp, yp = rk * cu, rk * su
    pos = np.stack([xp * cO - yp * ci * sO, xp * sO + yp * ci * cO, yp * si], axis=1)
    if not velocity:
        return pos
    Ed = n / den
    nud = s1 * Ed / den
    ud = nud * (1.0 + 2.0 * (Cus * c2 - Cuc * s2))
    rd = A * e * sE * Ed + 2.0 * nud * (Crs * c2 - Crc * s2)
    id_ = idot + 2.0 * nud * (Cis * c2 - Cic * s2)
    xpd = rd * cu - rk * ud * su
    ypd = rd * su + rk * ud * cu
    col1 = np.stack([cO, sO, np.zeros_like(cO)], axis=1)
    col2 = np.stack([-ci * sO, ci * cO, si], axis=1)
    dcol1_dO = np.stack([-sO, cO, np.zeros_like(cO)], axis=1)
    dcol2_dO = np.stack([-ci * cO, -ci * sO, np.zeros_like(cO)], axis=1)
    dcol2_di = np.stack([si * sO, -si * cO, ci], axis=1)
    vel = (col1 * xpd[:, None] + col2 * ypd[:, None] + Omd * (dcol1_dO * xp[:, None] + dcol2_dO * yp[:, None])
           + id_[:, None] * dcol2_di * yp[:, None])
    return np.hstack([pos, vel])


@dataclass(frozen=True)
class KeplerianMessage(_MessageBase):
    """Keplerian-plus-corrections message. ``params`` (15,) in the order ``KEPLER_PARAMETER_NAMES``, referenced to
    toe = t0 + T/2; ``gm`` the lunar GM [km^3/s^2] of the user algorithm; ``rms_fit_km`` the rms 3-D residual of the fit."""

    t0: float
    T: float
    params: np.ndarray
    gm: float
    clock_coef: np.ndarray
    t_clock_ref: float
    clock_convention: str
    rms_fit_km: float = float("nan")
    restarts_used: int = 0

    @property
    def toe(self) -> float:
        return self.t0 + 0.5 * self.T

    def _state_raw(self, t):
        return kepler_user_state(self.params, np.asarray(t, dtype=float) - self.toe, self.gm)

    def _accel_raw(self, t):
        h = 1.0
        t = np.asarray(t, dtype=float)
        vp = kepler_user_state(self.params, t + h - self.toe, self.gm)[:, 3:]
        vm = kepler_user_state(self.params, t - h - self.toe, self.gm)[:, 3:]
        return (vp - vm) / (2.0 * h)          # central difference of the analytic velocity, error O(h^2)


def fit_keplerian(t, r, x_ref, t0: float, T: float, gm: float = K.GM_MOON, clock=None, clock_convention: str = "user",
                  initial=None, restarts: int = 0, restart_scale: float = 1e-3, seed: int = 0) -> KeplerianMessage:
    """Fit the Keplerian-plus-corrections message to positions ``r`` (M, 3) [km] at ``t`` (M,) in [t0, t0 + T].

    ``x_ref`` (6,) is the osculating MCI state [km, km/s] at toe = t0 + T/2: the start of the fit is its Keplerian
    elements for ``gm`` (``lunarnav.orbits.cartesian_to_kepler``) with all corrections, Delta n, IDOT and OMEGADOT zero;
    ``initial`` (15,) overrides the start. ``clock`` and ``clock_convention`` as in :func:`fit_chebyshev`.
    Raises if the least-squares solver does not report convergence. On short arcs (an hour of a 24 h orbit) the 15
    parameters are nearly degenerate (singular values of the scaled Jacobian down to 1e-8) and from the osculating start the
    solver sometimes stalls on a plateau before terminating; ``restarts=k > 0`` then (only after such a failure) tries ``k``
    starts with the six elements multiplied by 1 + ``restart_scale`` * N(0, 1) (``numpy`` generator ``seed``), runs stage 2
    from each, and keeps the converged fit of least cost (raising if none converged). The number of restarts used is
    ``KeplerianMessage.restarts_used``; with ``restarts = 0`` nothing is retried."""
    from lunarnav.orbits import cartesian_to_kepler

    t = np.asarray(t, dtype=float)
    r = np.asarray(r, dtype=float)
    if r.shape != (len(t), 3):
        raise ValueError("r must have shape (len(t), 3)")
    if len(t) < 3 * 15 // 3 + 10:
        raise ValueError("too few samples for 15 parameters")
    if clock_convention not in _CLOCK_CONVENTIONS:
        raise ValueError(f"clock_convention must be one of {_CLOCK_CONVENTIONS}")
    toe = t0 + 0.5 * T
    if initial is None:
        a, e, i, Om, om, M = cartesian_to_kepler(np.asarray(x_ref[:3], float), np.asarray(x_ref[3:], float), mu=gm)
        p0 = np.zeros(15)
        p0[:6] = (np.sqrt(a), e, i, Om, om, M)
    else:
        p0 = np.array(initial, dtype=float)
    tk = t - toe

    def res(p):
        return (kepler_user_state(p, tk, gm, velocity=False) - r).ravel()

    def jac(p, free):
        # complex-step derivative of the residual with respect to each free parameter (no truncation error)
        h = 1e-30
        J = np.empty((3 * len(tk), len(free)))
        for c, k in enumerate(free):
            q = p.astype(complex)
            q[k] += 1j * h
            J[:, c] = np.imag(kepler_user_state(q, tk, gm, velocity=False).ravel()) / h
        return J

    def solve(p, free):
        free = np.asarray(free)

        def embed(x):
            q = p.copy()
            q[free] = x
            return q

        sol = least_squares(lambda x: res(embed(x)), p[free], jac=lambda x: jac(embed(x), free), method="dogbox",
                            x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=3000)
        if not sol.success:
            raise RuntimeError(f"Keplerian message fit did not converge: {sol.message}")
        return embed(sol.x)

    # stage 1: the six elements alone (well conditioned) from the osculating start; stage 2: all 15 parameters
    used = 0
    try:
        p1 = solve(p0, range(6)) if initial is None else p0
        p_fit = solve(p1, range(15))
    except RuntimeError:
        if restarts <= 0:
            raise
        rng = np.random.default_rng(seed)
        best = None
        for used in range(1, restarts + 1):
            q = p0.copy()
            q[:6] *= 1.0 + restart_scale * rng.standard_normal(6)
            try:
                cand = solve(q, range(15))
            except RuntimeError:
                continue
            c = float(np.sum(res(cand) ** 2))
            if best is None or c < best[0]:
                best = (c, cand)
        if best is None:
            raise
        p_fit = best[1]

    class _Sol:
        x = p_fit

    sol = _Sol
    rms = float(np.sqrt(np.mean(np.sum(res(sol.x).reshape(-1, 3) ** 2, axis=1))))
    msg = KeplerianMessage(t0, T, sol.x, gm, np.zeros(3), toe, clock_convention, rms, used)
    if clock is not None:
        rel = msg._rel(t) if clock_convention == "user" else None
        msg = KeplerianMessage(t0, T, sol.x, gm, _fit_clock(t, clock, toe, T, rel), toe, clock_convention, rms, used)
    return msg


# ---------------------------------------------------------------------------------------------
# Representation error
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RepresentationError:
    """delta_rep = message - predicted at the evaluation times: ``dr`` (n, 3) [km], ``dv`` (n, 3) [km/s],
    ``dclock`` (n,) [s] and ``dclock_rate`` (n,) [s/s] (None where no predicted clock was given)."""

    t: np.ndarray
    dr: np.ndarray
    dv: np.ndarray
    dclock: np.ndarray | None
    dclock_rate: np.ndarray | None

    def position_norm(self) -> np.ndarray:
        """|dr| [km]."""
        return np.linalg.norm(self.dr, axis=1)

    def velocity_norm(self) -> np.ndarray:
        """|dv| [km/s]."""
        return np.linalg.norm(self.dv, axis=1)


def representation_error(msg, t, states, clock=None, clock_rate=None) -> RepresentationError:
    """Message minus predicted trajectory at ``t`` (inside the fit interval).

    ``states`` (n, 6) [km, km/s] are the predicted MCI states; ``clock`` (n,) [s] the predicted clock bias and
    ``clock_rate`` (n,) [s/s] its derivative (both optional)."""
    t = np.asarray(t, dtype=float)
    states = np.asarray(states, dtype=float)
    x = msg.state(t)
    dclk = None if clock is None else msg.clock(t) - np.asarray(clock, dtype=float)
    dcr = None if clock_rate is None else msg.clock_rate(t) - np.asarray(clock_rate, dtype=float)
    return RepresentationError(t, x[:, :3] - states[:, :3], x[:, 3:] - states[:, 3:], dclk, dcr)
