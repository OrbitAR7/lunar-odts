"""Line-of-sight geometry: occultation by a sphere, elevation, local vertical, boresight angle.

Instantaneous geometry (no light time, no aberration, no refraction). Units: km and radians. All
vectors in one common frame; functions broadcast over a leading epoch axis, ``(3,)`` or ``(n, 3)``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["segment_clear", "elevation", "ellipsoid_up", "sphere_up", "off_boresight",
           "GRS80_A_KM", "GRS80_F"]

# GRS80 ellipsoid (Moritz 1980, Geodetic Reference System 1980): a = 6378137 m, 1/f = 298.257222101.
GRS80_A_KM = 6378.137
GRS80_F = 1.0 / 298.257222101

# Tangency tolerance: a segment that dips below the radius by less than 8 double-precision
# epsilons (relative to the radius) is called tangent, which counts as clear.
_TANGENT_TOL = 8.0 * np.finfo(float).eps


def _as3(x, name):
    x = np.asarray(x, dtype=float)
    if x.shape[-1:] != (3,):
        raise ValueError(f"{name} must have shape (3,) or (n, 3)")
    return x


def segment_clear(p, q, centre, radius):
    """True if the closed segment p -> q does not enter the open ball |x - centre| < radius.

    Parameters
    ----------
    p, q : array_like, shape (3,) or (n, 3)
        Segment end points [km].
    centre : array_like, shape (3,) or (n, 3)
        Centre of the ball [km] (same frame).
    radius : float
        Radius [km], > 0.

    Returns
    -------
    bool or ndarray of bool
        ``True`` if clear. The closest point of the segment to the centre is p + t (q - p) with
        t = clip((c - p).(q - p) / |q - p|^2, 0, 1); the segment is clear iff its distance is
        >= radius. Tangency counts as clear (a dip below the radius of less than 8 eps relative
        is treated as tangent). A segment with an end point inside the ball is blocked.

    Raises
    ------
    ValueError
        for a zero-length segment (any epoch) or ``radius <= 0``.
    """
    p, q, c = _as3(p, "p"), _as3(q, "q"), _as3(centre, "centre")
    if not radius > 0.0:
        raise ValueError("radius must be positive")
    d = q - p
    dd = np.sum(d * d, axis=-1)
    if np.any(dd == 0.0):
        raise ValueError("zero-length segment")
    t = np.clip(np.sum((c - p) * d, axis=-1) / dd, 0.0, 1.0)
    closest = p + t[..., None] * d
    dist = np.linalg.norm(closest - c, axis=-1)
    clear = dist >= radius * (1.0 - _TANGENT_TOL)
    return bool(clear) if clear.ndim == 0 else clear


def elevation(r_obs, up, r_tgt):
    """Elevation angle [rad] of a target above the local horizon, asin(up . rho_hat).

    ``rho = r_tgt - r_obs``; ``up`` is a unit vector (local vertical) in the same frame. Result in
    [-pi/2, pi/2]: 90 deg at the zenith, 0 on the horizon plane, negative below it.
    """
    r_obs, up, r_tgt = _as3(r_obs, "r_obs"), _as3(up, "up"), _as3(r_tgt, "r_tgt")
    rho = r_tgt - r_obs
    s = np.sum(up * rho, axis=-1) / np.linalg.norm(rho, axis=-1)
    return np.arcsin(np.clip(s, -1.0, 1.0))


def ellipsoid_up(r_ecef, a: float = GRS80_A_KM, f: float = GRS80_F):
    """Geodetic normal (unit vector) of the ellipsoid through ``r_ecef`` [km], body-fixed axes.

    The geodetic latitude phi of the point is found by fixed-point iteration of
    phi = atan2(z + e^2 N sin(phi), p), p = sqrt(x^2 + y^2), N = a / sqrt(1 - e^2 sin^2 phi)
    (e.g. Hofmann-Wellenhof and Moritz, Physical Geodesy, section 5.3), and the normal is
    (cos phi cos lambda, cos phi sin lambda, sin phi). On the polar axis (p = 0) it is (0, 0, +-1).
    Defaults: GRS80.
    """
    r = _as3(r_ecef, "r_ecef")
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    e2 = f * (2.0 - f)
    p = np.hypot(x, y)
    phi = np.arctan2(z, p * (1.0 - e2))
    for _ in range(12):
        s = np.sin(phi)
        n = a / np.sqrt(1.0 - e2 * s * s)
        phi_new = np.arctan2(z + e2 * n * s, p)
        done = np.max(np.abs(phi_new - phi)) < 1e-15
        phi = phi_new
        if done:
            break
    else:
        raise RuntimeError("geodetic latitude iteration did not converge")
    cp = np.where(p > 0.0, np.cos(phi), 0.0)
    phi = np.where(p > 0.0, phi, np.copysign(np.pi / 2.0, z))
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = np.where(p > 0.0, x / p, 1.0)
        cy = np.where(p > 0.0, y / p, 0.0)
    return np.stack([cp * cx, cp * cy, np.sin(phi)], axis=-1)


def sphere_up(r_bf):
    """Local vertical of a sphere: r / |r| (the lunar surface is a sphere here)."""
    r = _as3(r_bf, "r_bf")
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def off_boresight(r_tx, boresight, r_rx):
    """Angle [rad] between ``boresight`` and ``r_rx - r_tx``, in [0, pi].

    ``boresight`` need not be a unit vector. Evaluated as atan2(|b x rho|, b . rho), accurate for
    small angles.
    """
    r_tx, b, r_rx = _as3(r_tx, "r_tx"), _as3(boresight, "boresight"), _as3(r_rx, "r_rx")
    rho = r_rx - r_tx
    return np.arctan2(np.linalg.norm(np.cross(b, rho), axis=-1), np.sum(b * rho, axis=-1))
