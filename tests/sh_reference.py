"""Independent spherical-harmonic evaluation for tests (implementation B).

Potential and its first and second derivatives in spherical coordinates (r, phi, lambda) with
fully normalised associated Legendre functions Pbar_nm(sin phi), then the chain rule to
Cartesian. Shares no code with ``lunar_odts.gravity``.

* Legendre recursion: forward column (Holmes and Featherstone 2002, J. Geodesy 76, 279, section 2,
  non-singular recursion in sin phi and cos phi), seeds Pbar_00 = 1, Pbar_mm from cos phi.
* d Pbar/d phi from the ladder relation, d^2 Pbar/d phi^2 from the Legendre differential equation
  f'' = tan(phi) f' - [n(n+1) - m^2/cos^2(phi)] f.
* Cartesian acceleration a = U_r e_r + U_phi e_phi / r + U_lambda e_lambda / (r cos phi) and the
  Hessian in the orthonormal spherical frame (Hessian of a scalar in spherical coordinates).
"""

import numpy as np


def legendre(n_max, phi):
    """Pbar, dPbar/dphi, d2Pbar/dphi2, each (n_max+1, n_max+1) (index [n, m])."""
    s, c = np.sin(phi), np.cos(phi)
    P = np.zeros((n_max + 2, n_max + 2))
    P[0, 0] = 1.0
    for m in range(1, n_max + 2):
        P[m, m] = (np.sqrt(3.0) if m == 1 else np.sqrt((2 * m + 1) / (2 * m))) * c * P[m - 1, m - 1]
    for m in range(0, n_max + 1):
        P[m + 1, m] = np.sqrt(2 * m + 3) * s * P[m, m]
    for m in range(0, n_max + 1):
        for n in range(m + 2, n_max + 1):
            a = np.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))
            b = np.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) / ((n - m) * (n + m) * (2 * n - 3)))
            P[n, m] = a * s * P[n - 1, m] - b * P[n - 2, m]
    dP = np.zeros_like(P)
    for n in range(n_max + 1):
        for m in range(n + 1):
            k = np.sqrt((n - m) * (n + m + 1.0)) * (1.0 / np.sqrt(2.0) if m == 0 else 1.0)
            dP[n, m] = -m * (s / c) * P[n, m] + k * P[n, m + 1]
    d2P = np.zeros_like(P)
    for n in range(n_max + 1):
        for m in range(n + 1):
            d2P[n, m] = (s / c) * dP[n, m] - (n * (n + 1) - m * m / c**2) * P[n, m]
    sl = (slice(0, n_max + 1), slice(0, n_max + 1))
    return P[sl], dP[sl], d2P[sl]


def acceleration_gradient(r_vec, cbar, sbar, gm, r_ref, n_max, central=True, gradient=True):
    """Acceleration [km/s^2] and gradient [1/s^2] of the field at body-fixed ``r_vec`` [km]."""
    x, y, z = r_vec
    r = np.sqrt(x * x + y * y + z * z)
    phi = np.arcsin(z / r)
    lam = np.arctan2(y, x)
    P, dP, d2P = legendre(n_max, phi)
    m_idx = np.arange(n_max + 1)
    cl, sl_ = np.cos(m_idx * lam), np.sin(m_idx * lam)
    gc = cbar[: n_max + 1, : n_max + 1] * cl + sbar[: n_max + 1, : n_max + 1] * sl_     # C cos + S sin
    gs = -cbar[: n_max + 1, : n_max + 1] * sl_ + sbar[: n_max + 1, : n_max + 1] * cl    # d/dlam / m
    n0 = 0 if central else 1
    A = np.zeros(n_max + 1)
    Ap = np.zeros(n_max + 1)
    App = np.zeros(n_max + 1)
    Al = np.zeros(n_max + 1)
    All = np.zeros(n_max + 1)
    Apl = np.zeros(n_max + 1)
    for n in range(n0, n_max + 1):
        mm = m_idx[: n + 1]
        A[n] = np.sum(P[n, : n + 1] * gc[n, : n + 1])
        Ap[n] = np.sum(dP[n, : n + 1] * gc[n, : n + 1])
        App[n] = np.sum(d2P[n, : n + 1] * gc[n, : n + 1])
        Al[n] = np.sum(P[n, : n + 1] * mm * gs[n, : n + 1])
        All[n] = -np.sum(P[n, : n + 1] * mm**2 * gc[n, : n + 1])
        Apl[n] = np.sum(dP[n, : n + 1] * mm * gs[n, : n + 1])
    n = np.arange(n_max + 1)
    q = (r_ref / r) ** n
    pref = gm / r
    U_r = -pref / r * np.sum((n + 1) * q * A)
    U_p = pref * np.sum(q * Ap)
    U_l = pref * np.sum(q * Al)
    cp, sp = np.cos(phi), np.sin(phi)
    cl_, sl2 = np.cos(lam), np.sin(lam)
    er = np.array([cp * cl_, cp * sl2, sp])
    ep = np.array([-sp * cl_, -sp * sl2, cp])
    el = np.array([-sl2, cl_, 0.0])
    a = U_r * er + U_p / r * ep + U_l / (r * cp) * el
    if not gradient:
        return a
    U_rr = pref / r**2 * np.sum((n + 1) * (n + 2) * q * A)
    U_rp = -pref / r * np.sum((n + 1) * q * Ap)
    U_rl = -pref / r * np.sum((n + 1) * q * Al)
    U_pp = pref * np.sum(q * App)
    U_pl = pref * np.sum(q * Apl)
    U_ll = pref * np.sum(q * All)
    t = sp / cp
    H = np.empty((3, 3))
    H[0, 0] = U_rr
    H[0, 1] = U_rp / r - U_p / r**2
    H[0, 2] = U_rl / (r * cp) - U_l / (r**2 * cp)
    H[1, 1] = U_pp / r**2 + U_r / r
    H[1, 2] = U_pl / (r**2 * cp) + t * U_l / (r**2 * cp)
    H[2, 2] = U_ll / (r**2 * cp**2) + U_r / r - t * U_p / r**2
    H = np.triu(H) + np.triu(H, 1).T
    E = np.array([er, ep, el])
    return a, E.T @ H @ E


def potential(r_vec, cbar, sbar, gm, r_ref, n_max, central=True):
    """Potential U [km^2/s^2] = (GM/r) sum_n (R/r)^n sum_m Pbar_nm(sin phi) (Cbar_nm cos m lam + Sbar_nm sin m lam)."""
    x, y, z = r_vec
    r = np.sqrt(x * x + y * y + z * z)
    phi = np.arcsin(z / r)
    lam = np.arctan2(y, x)
    P = legendre(n_max, phi)[0]
    m_idx = np.arange(n_max + 1)
    gc = cbar[: n_max + 1, : n_max + 1] * np.cos(m_idx * lam) + sbar[: n_max + 1, : n_max + 1] * np.sin(m_idx * lam)
    total = 0.0
    for n in range(0 if central else 1, n_max + 1):
        total += (r_ref / r) ** n * np.sum(P[n, : n + 1] * gc[n, : n + 1])
    return gm / r * total
