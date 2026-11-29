"""Near-rectilinear halo orbit (NRHO) in the Earth-Moon circular restricted three-body problem (CR3BP).

Used to place a spacecraft on a southern L2 9:2 NRHO next to the lunar constellation: the orbit is
found in the CR3BP (published initial condition, differential correction) and mapped into the Moon-centred
inertial frame (MCI, ICRF axes) with the instantaneous Earth-Moon geometry, where the repo's force model takes
over (:mod:`lunar_odts.forces`).

CR3BP model
-----------
Non-dimensional rotating frame with the origin at the Earth-Moon barycentre, x from the Earth to the Moon, z
along the orbital angular momentum of the Moon, y completing the right-handed triad. Earth at (-mu, 0, 0), Moon
at (1 - mu, 0, 0). Units: length = L*, time = 1/n* (so the angular rate of the frame is 1), velocity = L* n*.
The catalogue below uses the JPL Three-Body Periodic Orbits catalogue system "Earth-Moon":
mu = 1.215058560962404e-2, L* = 389703.264829278 km, 1/n* = 382981.289129055 s (JPL's own units; the NRHO
literature often uses L* = 384400 km, which rescales lengths by 1.4 percent and does not change the
dimensionless orbit).

Equations of motion (Szebehely 1967, the standard form):
    x'' - 2 y' = dU/dx,  y'' + 2 x' = dU/dy,  z'' = dU/dz,   U = (x^2 + y^2)/2 + (1 - mu)/r1 + mu/r2
with r1, r2 the distances to the Earth and Moon. Jacobi constant C = 2 U - v^2 (conserved; the sign and the
factor 2 are those of the JPL catalogue, checked against its value in the tests).

Published initial condition
---------------------------
NASA/JPL Three-Body Periodic Orbits catalogue (https://ssd.jpl.nasa.gov/tools/periodic_orbits.html, API
https://ssd-api.jpl.nasa.gov/periodic_orbits.api, Earth-Moon, halo family, L2, southern branch). The 9:2 resonant NRHO
(Gateway baseline) has a period of 2/9 of the synodic month, 6.5624 d (2/9 * 29.530589 d). In the CR3BP the rotating
frame turns at the Moon's mean sidereal rate n = 2 pi / 27.321662 d, so the resonance is a *dimensionless* period
T = 2 pi (2/9) (29.530589 / 27.321662) = 1.50915 (:func:`resonant_period`). (The catalogue's period in days uses
its own time unit, 382981 s, the Kepler unit of L* = 389703 km, which is 2 percent longer than the physical 1/n;
the catalogue's "6.5602 d" member is therefore not the 9:2 orbit in physical time. The catalogue member with
T closest to 1.50915 is the one stored here: T = 1.5088751752777743, 0.018 percent from the resonance.) Its perilune
radius is 3266 km (3222 km with L* = 384400 km) and its apolune radius 72145 km. Whitley et al. (AAS 18-406, 2018)
describe the 9:2 NRHO as "a perilune radius of about 3,250 km, and an apolune radius of approximately 71,000 km".
Jacobi constant 3.04666945444885 and stability index 1.31811730084062 are the catalogue's values.

Placement in the ephemeris model
--------------------------------
:func:`cr3bp_to_mci` maps a CR3BP state to an MCI state from the Earth position and velocity relative to the Moon at
that instant: length unit L = |r_Moon - r_Earth|, frame rate n = |r x v| / L^2 (instantaneous, from the position and
velocity of the Moon relative to the Earth), x axis along Earth-to-Moon, z along r x v. Position and velocity
relative to the Moon:

    r_MCI = L R (x - (1 - mu), y, z),    v_MCI = n [ L R (x', y', z') + zhat x r_MCI ],

with R the matrix of the frame axes (columns) in ICRF axes. This takes the Moon at rest in the rotating frame; the
real Moon's orbit is eccentric, so an orbit that is periodic in the CR3BP is only approximately periodic in the
ephemeris model, and the repo's own force model (degree-20 field, Earth, Sun, solar radiation pressure, solid tide)
moves it away from the CR3BP trajectory (the script measures how far over the arc used).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

__all__ = [
    "MU_EARTH_MOON", "LUNIT_KM", "TUNIT_S", "SYNODIC_MONTH_DAYS", "SIDEREAL_MONTH_DAYS", "NRHO_92_CATALOG",
    "resonant_period",
    "jacobi_constant", "cr3bp_rhs", "propagate_cr3bp", "PeriodicOrbit", "correct_halo",
    "stability_index", "perilune_apolune", "cr3bp_to_mci", "rotating_frame_axes",
]

# JPL Three-Body Periodic Orbits catalogue, system "Earth-Moon" (API response, fields "mass_ratio", "lunit", "tunit").
MU_EARTH_MOON = 1.215058560962404e-02      # [-]  Moon / (Earth + Moon) mass ratio
LUNIT_KM = 389703.264829278                # [km] length unit L*
TUNIT_S = 382981.289129055                 # [s]  time unit 1/n*

# Mean synodic month [d] (Meeus; the 2/9 resonance defines the Gateway "9:2" NRHO).
SYNODIC_MONTH_DAYS = 29.530589

# Mean sidereal month [d]: the rate of the Earth-Moon rotating frame is 2 pi / sidereal month.
SIDEREAL_MONTH_DAYS = 27.321662

# Southern L2 halo member of the JPL catalogue nearest to the 9:2 resonance (T = 1.50915), non-dimensional (x, z, vy at
# the xz-plane crossing at the apolune, y = vx = vz = 0), Jacobi constant, period, stability index.
NRHO_92_CATALOG = {
    "x": 1.0218518717507739,
    "z": -0.18197961208783606,
    "vy": -0.10288652303287728,
    "jacobi": 3.04666945444885,
    "period": 1.5088751752777743,
    "stability": 1.31811730084062,
}


def resonant_period(p: int = 2, q: int = 9) -> float:
    """Dimensionless CR3BP period [-] of the q:p synodic-resonant orbit: period = (p/q) synodic months.

    In units of 1/n, n the sidereal rate of the rotating frame: T = 2 pi (p/q) (synodic / sidereal month), 1.50915 for
    the 9:2 NRHO (``p = 2, q = 9``). Month lengths: ``SYNODIC_MONTH_DAYS`` and ``SIDEREAL_MONTH_DAYS``.
    """
    return 2.0 * np.pi * (p / q) * SYNODIC_MONTH_DAYS / SIDEREAL_MONTH_DAYS


def jacobi_constant(state, mu: float = MU_EARTH_MOON) -> np.ndarray:
    """Jacobi constant C = x^2 + y^2 + 2(1 - mu)/r1 + 2 mu/r2 - |v|^2 [-] of CR3BP state(s), shape (..., 6)."""
    s = np.asarray(state, dtype=float)
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    r1 = np.sqrt((x + mu) ** 2 + y * y + z * z)
    r2 = np.sqrt((x - 1.0 + mu) ** 2 + y * y + z * z)
    v2 = np.sum(s[..., 3:] ** 2, axis=-1)
    return x * x + y * y + 2.0 * (1.0 - mu) / r1 + 2.0 * mu / r2 - v2


def cr3bp_rhs(t: float, y: np.ndarray, mu: float = MU_EARTH_MOON) -> np.ndarray:
    """Derivative of the CR3BP state (6) or of the state followed by the row-major STM (6 + 36).

    The STM Phi(t, 0) = d s(t) / d s(0) obeys Phi' = A Phi, A = [[0, I], [Uxx, 2 Omega]] with Uxx the Hessian of U and
    Omega = [[0, 1, 0], [-1, 0, 0], [0, 0, 0]] (Szebehely 1967).
    """
    x, yy, z, vx, vy, vz = y[:6]
    r1 = np.sqrt((x + mu) ** 2 + yy * yy + z * z)
    r2 = np.sqrt((x - 1.0 + mu) ** 2 + yy * yy + z * z)
    a1, a2 = (1.0 - mu) / r1**3, mu / r2**3
    ax = 2.0 * vy + x - a1 * (x + mu) - a2 * (x - 1.0 + mu)
    ay = -2.0 * vx + yy - (a1 + a2) * yy
    az = -(a1 + a2) * z
    out = np.empty_like(y)
    out[:6] = (vx, vy, vz, ax, ay, az)
    if len(y) > 6:
        b1, b2 = 3.0 * (1.0 - mu) / r1**5, 3.0 * mu / r2**5
        d1 = np.array([x + mu, yy, z])
        d2 = np.array([x - 1.0 + mu, yy, z])
        # U = (x^2 + y^2)/2 + (1 - mu)/r1 + mu/r2: Hessian = diag(1, 1, 0) + b1 d1 d1^T + b2 d2 d2^T - (a1 + a2) I
        Uxx = np.diag([1.0, 1.0, 0.0]) + b1 * np.outer(d1, d1) + b2 * np.outer(d2, d2) - np.eye(3) * (a1 + a2)
        A = np.zeros((6, 6))
        A[:3, 3:] = np.eye(3)
        A[3:, :3] = Uxx
        A[3, 4], A[4, 3] = 2.0, -2.0
        phi = y[6:].reshape(6, 6)
        out[6:] = (A @ phi).ravel()
    return out


def propagate_cr3bp(state0, t_eval, mu: float = MU_EARTH_MOON, stm: bool = False, rtol: float = 1.0e-13,
                    atol: float = 1.0e-14, events=None):
    """Integrate the CR3BP from ``state0`` (non-dimensional, shape (6,)) at t = 0 over ``t_eval`` [non-dimensional time].

    Returns the :class:`scipy.integrate.OdeResult` of DOP853 (``y`` has 6 or 6 + 36 rows). With ``stm`` the identity
    STM is appended to the state.
    """
    y0 = np.asarray(state0, dtype=float)
    if stm:
        y0 = np.concatenate([y0, np.eye(6).ravel()])
    t_eval = np.atleast_1d(np.asarray(t_eval, dtype=float))
    return solve_ivp(cr3bp_rhs, (0.0, t_eval[-1]), y0, args=(mu,), method="DOP853", t_eval=t_eval, rtol=rtol,
                     atol=atol, events=events, dense_output=False)


@dataclass(frozen=True)
class PeriodicOrbit:
    """A periodic CR3BP orbit symmetric about the xz-plane.

    Attributes
    ----------
    state0 : (6,) non-dimensional state at the xz-plane crossing used as start (y = vx = vz = 0).
    period : float, non-dimensional period (twice the time to the next crossing).
    jacobi : float, Jacobi constant.
    closure : float, max |s(T) - s(0)| over the six components after one full period (non-dimensional).
    iterations : int, Newton iterations used.
    monodromy : (6, 6) STM over one period.
    mu : float
    """

    state0: np.ndarray
    period: float
    jacobi: float
    closure: float
    iterations: int
    monodromy: np.ndarray
    mu: float


def correct_halo(state_guess, mu: float = MU_EARTH_MOON, tol: float = 1.0e-12, max_iter: int = 25) -> PeriodicOrbit:
    """Differential correction of a halo orbit that crosses the xz-plane perpendicularly (Howell 1984).

    The orbit is symmetric about the xz-plane; at a crossing (y = 0) the state (x0, 0, z0, 0, vy0, 0) is periodic when
    the next crossing again has vx = vz = 0. z0 is held fixed and (x0, vy0) are corrected by Newton's method on
    (vx, vz) at the next crossing, with the STM and the crossing-time correction
    d s_f = Phi d s_0 - (s'_f / y'_f) (Phi d s_0)_y. Convergence when max(|vx|, |vz|) <= ``tol`` (non-dimensional).

    Parameters
    ----------
    state_guess : (6,) non-dimensional, y = vx = vz = 0 at the crossing.
    mu : mass parameter.

    Returns
    -------
    :class:`PeriodicOrbit`. Raises RuntimeError if the iteration does not converge.
    """
    s = np.array(state_guess, dtype=float)
    s[1] = s[3] = s[5] = 0.0
    direction = 1.0 if s[4] < 0.0 else -1.0

    def crossing(s0):
        ev = lambda t, y, mu: y[1]
        ev.terminal = True
        ev.direction = direction
        y0 = np.concatenate([s0, np.eye(6).ravel()])
        # step off the plane first so the starting y = 0 is not detected
        sol = solve_ivp(cr3bp_rhs, (0.0, 6.0), y0, args=(mu,), method="DOP853", rtol=1e-13, atol=1e-14,
                        events=ev, first_step=1e-6)
        if sol.t_events[0].size == 0:
            raise RuntimeError("no return to the xz-plane within 6 time units")
        t = float(sol.t_events[0][0])
        yf = sol.y_events[0][0]
        return t, yf[:6], yf[6:].reshape(6, 6)

    for it in range(max_iter + 1):
        t_half, sf, Phi = crossing(s)
        err = np.array([sf[3], sf[5]])
        if np.max(np.abs(err)) <= tol:
            break
        if it == max_iter:
            raise RuntimeError(f"differential correction did not converge (|v| = {np.abs(err).max():.2e})")
        a = cr3bp_rhs(0.0, sf, mu)[3:]          # accelerations at the crossing
        # d s_f / d s_0 with crossing time correction (y_f = 0 constraint)
        corr = Phi - np.outer(np.concatenate([sf[3:], a]) / sf[4], Phi[1])
        J = corr[np.ix_([3, 5], [0, 4])]
        ds = np.linalg.solve(J, -err)
        s[0] += ds[0]
        s[4] += ds[1]
    period = 2.0 * t_half
    sol = propagate_cr3bp(s, [period], mu, stm=True)
    sT = sol.y[:6, -1]
    mono = sol.y[6:, -1].reshape(6, 6)
    return PeriodicOrbit(s, period, float(jacobi_constant(s, mu)), float(np.max(np.abs(sT - s))), it, mono, mu)


def stability_index(monodromy) -> float:
    """Stability index nu = |lambda + 1/lambda| / 2 of the largest-modulus eigenvalue of the monodromy matrix.

    The eigenvalues of a periodic orbit of a Hamiltonian system come in reciprocal pairs, two of them at 1; nu = 1
    for a marginally stable orbit and grows with the instability (the JPL catalogue uses this index, "stability").
    """
    lam = np.linalg.eigvals(np.asarray(monodromy, dtype=float))
    big = lam[np.argmax(np.abs(lam))]
    return float(np.abs(big + 1.0 / big) / 2.0)


def perilune_apolune(state0, period: float, mu: float = MU_EARTH_MOON, n: int = 4001):
    """(minimum, maximum) Moon distance [non-dimensional] over one period of the orbit starting at ``state0``."""
    t = np.linspace(0.0, period, n)
    sol = propagate_cr3bp(state0, t, mu)
    d = np.sqrt((sol.y[0] - 1.0 + mu) ** 2 + sol.y[1] ** 2 + sol.y[2] ** 2)
    # refine the extremes with the dense minimum of the sampled curve (spacing period/4000 is 4e-4 of the period:
    # the radius at the extremes is flat to second order, error < 1e-7 relative except near perilune, where the
    # speed is largest; use a local parabola there)
    i = int(np.argmin(d))
    lo = i
    if 0 < i < len(d) - 1:
        a, b, c = d[i - 1], d[i], d[i + 1]
        den = a - 2.0 * b + c
        lo_val = b - (a - c) ** 2 / (8.0 * den) if den != 0.0 else b
    else:
        lo_val = d[lo]
    return float(lo_val), float(d.max())


def rotating_frame_axes(r_earth_rel_moon, v_earth_rel_moon):
    """Axes, length unit and rate of the instantaneous Earth-Moon rotating frame.

    Parameters
    ----------
    r_earth_rel_moon, v_earth_rel_moon : (3,) Earth position [km] and velocity [km/s] relative to the Moon, ICRF axes.

    Returns
    -------
    R : (3, 3) matrix with the unit vectors xhat (Earth to Moon), yhat, zhat (direction of r x v of the Moon relative
        to the Earth) as columns, in ICRF axes.
    L : float, Earth-Moon distance [km] (length unit).
    n : float, instantaneous angular rate |r x v| / L^2 [rad/s] (time unit 1/n).
    """
    rM = -np.asarray(r_earth_rel_moon, dtype=float)          # Moon relative to the Earth
    vM = -np.asarray(v_earth_rel_moon, dtype=float)
    L = float(np.linalg.norm(rM))
    h = np.cross(rM, vM)
    n = float(np.linalg.norm(h) / L**2)
    xh = rM / L
    zh = h / np.linalg.norm(h)
    yh = np.cross(zh, xh)
    return np.column_stack([xh, yh, zh]), L, n


def cr3bp_to_mci(state_nd, r_earth_rel_moon, v_earth_rel_moon, mu: float = MU_EARTH_MOON) -> np.ndarray:
    """Moon-centred inertial state [km, km/s] (ICRF axes) of a CR3BP state, from the instantaneous Earth-Moon geometry.

    r_MCI = L R (x - (1 - mu), y, z);  v_MCI = n (L R (x', y', z') + zhat x r_MCI)   (module docstring).
    Source of the transformation: rotating-frame kinematics, v_inertial = R v_rot + omega x r with omega = n zhat and
    the Moon fixed in the rotating frame (circular model); the frame is built from the actual Moon position and
    velocity relative to the Earth, so L and n are their instantaneous values (an approximation, stated in the module
    docstring).

    Parameters
    ----------
    state_nd : (6,) or (m, 6) non-dimensional CR3BP state, rotating frame.
    r_earth_rel_moon, v_earth_rel_moon : (3,) Earth relative to the Moon at the instant of the state [km, km/s].
    """
    R, L, n = rotating_frame_axes(r_earth_rel_moon, v_earth_rel_moon)
    s = np.atleast_2d(np.asarray(state_nd, dtype=float))
    rho = s[:, :3].copy()
    rho[:, 0] -= 1.0 - mu
    pos = L * rho @ R.T
    zh = R[:, 2]
    vel = n * (L * s[:, 3:] @ R.T + np.cross(zh, pos))
    out = np.hstack([pos, vel])
    return out[0] if np.ndim(state_nd) == 1 else out
