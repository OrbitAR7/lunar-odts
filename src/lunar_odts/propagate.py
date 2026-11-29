"""Orbit propagation with the state transition matrix and parameter sensitivities.

Frame: MCI (ICRF axes, Moon centre). Units: km, km/s, s. Time argument ``et`` = TDB seconds
past J2000; the integration variable is tau = et - et0 so that tau keeps full float64
resolution over arcs of days.

Variational equations (Tapley, Schutz and Born 2004, chapter 4; Montenbruck & Gill 2000,
chapter 7; section numbers not checked against the books)
-----------------------------------------------------------------------------------------
With x = (r, v), x' = (v, a(t, r; p)), A = d f / d x = [[0, I], [G, 0]], G = d a / d r, and
B = d f / d p = [[0], [d a / d p]] (d a / d v = 0 for this force model):

    Phi' = A Phi,        Phi(t0) = I                     (state transition matrix, d x(t)/d x0)
    S'   = A S + B,      S(t0) = 0                       (sensitivity, d x(t)/d p)

The matrices are integrated together with the state as one vector [x (6), Phi (36, row
major), S (6 p, row major)] by scipy's DOP853.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from .forces import ForceModel, Parameter

__all__ = ["PropagationResult", "propagate", "default_atol"]

# Absolute tolerances of the state: 1e-12 km (1 nm) in position and 1e-15 km/s in velocity,
# four orders below rtol times the typical |r| ~ 1e4 km and |v| ~ 1 km/s at rtol = 1e-12, so
# that the relative term governs the step size. (1e-9 km and 1e-12 km/s were tried first: the
# two-body energy error then stalled at 6e-11 even for rtol = 1e-13.)
_ATOL_POS_KM = 1.0e-12
_ATOL_VEL_KM_S = 1.0e-15
# Typical size of an initial-state error, used to scale the tolerance of the STM columns
# (the tolerance of Phi_ij is atol_x_i / scale_j): 1 km and 1 m/s.
_STM_SCALE = np.array([1.0, 1.0, 1.0, 1.0e-3, 1.0e-3, 1.0e-3])


@dataclass(frozen=True)
class PropagationResult:
    """States and optional sensitivities at the requested epochs.

    Attributes
    ----------
    et : ndarray (n,)
        Epochs [s past J2000 TDB].
    states : ndarray (n, 6)
        MCI position [km] and velocity [km/s].
    phi : ndarray (n, 6, 6) or None
        d x(t) / d x0.
    sens : ndarray (n, 6, p) or None
        d x(t) / d p for the requested parameters, in the order given.
    n_rhs : int
        Number of right-hand-side evaluations.
    """

    et: np.ndarray
    states: np.ndarray
    phi: np.ndarray | None
    sens: np.ndarray | None
    n_rhs: int


def default_atol(stm: bool, sensitivities: Sequence[Parameter]) -> np.ndarray:
    """Per-component absolute tolerances for the augmented state.

    State: 1e-12 km (position), 1e-15 km/s (velocity). Phi_ij: atol_x_i / scale_j with column
    scales 1 km and 1e-3 km/s. S_ik: atol_x_i / scale_k with ``Parameter.scale`` the typical
    parameter magnitude. These are floors: with rtol = 1e-12 the relative term dominates.
    """
    ax = np.array([_ATOL_POS_KM] * 3 + [_ATOL_VEL_KM_S] * 3)
    parts = [ax]
    if stm:
        parts.append((ax[:, None] / _STM_SCALE[None, :]).ravel())
    if sensitivities:
        sc = np.array([p.scale for p in sensitivities])
        parts.append((ax[:, None] / sc[None, :]).ravel())
    return np.concatenate(parts)


def propagate(x0, et0: float, et_eval, force: ForceModel, params: Mapping[str, float] | None = None,
              stm: bool = False, sensitivities: Sequence[Parameter] = (), rtol: float = 1.0e-12,
              atol=None, first_step: float | None = None, max_step: float = np.inf) -> PropagationResult:
    """Integrate an MCI state from ``et0`` and return it at ``et_eval``.

    Parameters
    ----------
    x0 : array_like (6,)
        Initial MCI position [km] and velocity [km/s] at ``et0``.
    et0 : float
        Initial epoch [s past J2000 TDB].
    et_eval : array_like
        Increasing output epochs, all >= ``et0``.
    force : ForceModel
    params : mapping, optional
        Parameter values (see :mod:`lunar_odts.forces`).
    stm : bool
        Also integrate the state transition matrix Phi.
    sensitivities : sequence of Parameter
        Parameters whose sensitivity S = d x / d p is integrated.
    rtol : float
        Relative tolerance of DOP853 (default 1e-12).
    atol : float or array, optional
        Absolute tolerance; default :func:`default_atol` (documented there).
    first_step, max_step : float, optional
        Passed to DOP853 [s]. With ``first_step == max_step`` and tolerances so loose that every
        step is accepted, the step sequence is the same for every initial state and parameter, so
        the truncation error is a smooth function of them; finite-difference references use this to
        remove the noise that adaptive step selection adds (about 3e-7 km after 14 days at
        rtol = 1e-13).

    Raises
    ------
    RuntimeError
        If the integrator fails.
    """
    x0 = np.asarray(x0, dtype=float)
    if x0.shape != (6,):
        raise ValueError("x0 must have shape (6,)")
    et_eval = np.atleast_1d(np.asarray(et_eval, dtype=float))
    if np.any(np.diff(et_eval) <= 0) or et_eval[0] < et0:
        raise ValueError("et_eval must be increasing and not before et0")
    sens = list(sensitivities)
    p = len(sens)
    need_g = stm or p > 0
    n_y = 6 + (36 if stm else 0) + 6 * p
    y0 = np.zeros(n_y)
    y0[:6] = x0
    if stm:
        y0[6:42] = np.eye(6).ravel()
    off_s = 42 if stm else 6
    if atol is None:
        atol = default_atol(stm, sens)
    n_calls = [0]

    def rhs(t, y):
        n_calls[0] += 1
        et = et0 + t
        dy = np.empty(n_y)
        dy[:3] = y[3:6]
        if not need_g:
            dy[3:6] = force.evaluate(et, y[:6], params, (), gradient=False)[0]
            return dy
        a, G, B = force.evaluate(et, y[:6], params, sens, gradient=True)
        dy[3:6] = a
        if stm:
            phi = y[6:42].reshape(6, 6)
            d = dy[6:42].reshape(6, 6)
            d[:3] = phi[3:]
            d[3:] = G @ phi[:3]
        if p:
            s = y[off_s:].reshape(6, p)
            d = dy[off_s:].reshape(6, p)
            d[:3] = s[3:]
            d[3:] = G @ s[:3] + B
        return dy

    sol = solve_ivp(rhs, (0.0, et_eval[-1] - et0), y0, method="DOP853", t_eval=et_eval - et0,
                    rtol=rtol, atol=atol, first_step=first_step, max_step=max_step)
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    Y = sol.y.T
    states = Y[:, :6].copy()
    phi = Y[:, 6:42].reshape(-1, 6, 6).copy() if stm else None
    sens_out = Y[:, off_s:].reshape(-1, 6, p).copy() if p else None
    return PropagationResult(et_eval.copy(), states, phi, sens_out, n_calls[0])
