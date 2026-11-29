"""Lunar gravity: GRGM1200A coefficients and the spherical-harmonic acceleration.

Units: km, s. GM [km^3/s^2], reference radius R [km], accelerations [km/s^2], gradients
[1/s^2], coefficients dimensionless and fully normalised (4 pi convention, geodesy
normalisation) unless a name says "unnormalised". Frame: the body-fixed principal-axis
frame (MOON_PA); callers rotate to and from it.

Method (Montenbruck & Gill, "Satellite Orbits", 2000, section 3.2.4-3.2.5)
---------------------------------------------------------------------------
The potential is U = (GM/R) sum_nm [C_nm V_nm + S_nm W_nm] with the auxiliary functions
V_nm = (R/r)^(n+1) P_nm(sin phi) cos(m lambda) and W_nm likewise with sin(m lambda)
(M&G eq. 3.25-3.27). With the complex combination Z_nm = V_nm + i W_nm the potential is
Re sum K_nm Z_nm, K_nm = C_nm - i S_nm, and the recursions are

    Z_mm      = (2m-1) (x0 + i y0) Z_(m-1,m-1),          x0 = R x / r^2, y0 = R y / r^2
    Z_(m+1,m) = (2m+1) z0 Z_mm,                          z0 = R z / r^2
    Z_nm      = [(2n-1) z0 Z_(n-1,m) - (n+m-1) rho Z_(n-2,m)] / (n-m),   rho = R^2 / r^2

(M&G eq. 3.26-3.27; V_00 = R/r). Production code runs this recursion in the *fully normalised*
form Zn_nm = N_nm Z_nm, N_nm = sqrt((2-delta_m0)(2n+1)(n-m)!/(n+m)!), obtained by multiplying
the recursion by N_nm / N_(n-1,m) etc.:

    Zn_mm      = sqrt((2m+1)/(2m)) (x0 + i y0) Zn_(m-1,m-1)   (m >= 2),   Zn_11 = sqrt(3) (x0 + i y0) Zn_00
    Zn_(m+1,m) = sqrt(2m+3) z0 Zn_mm
    Zn_nm      = alpha_nm z0 Zn_(n-1,m) - beta_nm rho Zn_(n-2,m),
    alpha_nm = sqrt((2n+1)(2n-1)/((n-m)(n+m))),
    beta_nm  = sqrt((2n+1)(n+m-1)(n-m-1)/((2n-3)(n+m)(n-m))),

which is the standard form of the fully normalised recursion (compare Eckman, Brown and
Adamo 2016, and Holmes and Featherstone 2002 for the same factors in the Legendre
recursion); it never forms the large unnormalised functions. For the contraction with the
coefficients the normalised values are divided by N_nm, which is exact up to one rounding.

The first derivatives of Z_nm are (M&G eq. 3.31-3.33, in units 1/R)

    d_x Z_nm = (1/2)(-Z_(n+1,m+1) + c_nm Z_(n+1,m-1)),     c_nm = (n-m+1)(n-m+2)    (m >= 1)
    d_y Z_nm = (i/2)( Z_(n+1,m+1) + c_nm Z_(n+1,m-1))
    d_z Z_nm = -(n-m+1) Z_(n+1,m)
    d_x V_n0 = -Re Z_(n+1,1),  d_y V_n0 = -Im Z_(n+1,1),  d_z V_n0 = -(n+1) V_(n+1,0)   (m = 0)

(the m >= 1 forms reduce to the m = 0 forms through Z_(n,-m) = (-1)^m (n-m)!/(n+m)! conj Z_nm).
Applying the same operators twice gives the 3x3 gradient d a / d r from the terms of degree
n+2 (M&G section 3.2.5 states the gradient needs these). The operators are applied to the
coefficient array rather than to Z, through their adjoint, so each Cartesian component and
each second derivative is one dot product with Z.

Everything is vectorised over the coefficient array; only the recursion in n is a Python loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache

import numpy as np

from . import constants as K
from . import data

__all__ = [
    "GravityField", "harmonic_acceleration", "harmonic_potential", "coefficient_partials", "degree_spectrum",
    "normalisation", "tide_unit_coefficients", "TIDE_TERMS",
]

_FILE = "grgm1200a_n100.tab"


# ---------------------------------------------------------------------------------------------
# Field
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GravityField:
    """Fully normalised spherical-harmonic gravity field in the principal-axis frame.

    Attributes
    ----------
    n_max : int
        Maximum degree (= maximum order) held.
    gm : float
        GM [km^3/s^2].
    r_ref : float
        Reference radius [km].
    cbar, sbar : ndarray, shape (n_max+1, n_max+1)
        Fully normalised coefficients Cbar_nm, Sbar_nm, index [n, m]; ``cbar[0, 0] = 1``.
    sigma_c, sigma_s : ndarray, shape (n_max+1, n_max+1)
        Calibrated 1-sigma uncertainties of the coefficients from the file (zero for n < 1).
    """

    n_max: int
    gm: float
    r_ref: float
    cbar: np.ndarray
    sbar: np.ndarray
    sigma_c: np.ndarray
    sigma_s: np.ndarray

    @classmethod
    def load(cls, n_max: int = 100) -> "GravityField":
        """Read GRGM1200A (Goossens et al. 2020) from the manifest file up to degree ``n_max``.

        The file ``grgm1200a_n100.tab`` is the degree-100 truncation of ``gggrx_1200a_sha.tab``.
        Its first line holds R [km] and GM [km^3/s^2]; both are asserted to equal the values in
        :mod:`lunar_odts.constants`. Rows are ``n, m, Cbar, Sbar, sigma_C, sigma_S``. The field is
        defined in the DE430 principal-axis frame (see docs/models.md).
        """
        if not 0 <= n_max <= 100:
            raise ValueError("n_max must be in 0..100")
        p = data.path(_FILE)
        with open(p, encoding="ascii") as fh:
            head = fh.readline().split(",")
            r_ref, gm = float(head[0]), float(head[1])
            rows = np.loadtxt(fh, delimiter=",")
        if r_ref != K.GRGM1200A_R_REF_KM or gm != K.GRGM1200A_GM_KM3_S2:
            raise ValueError(f"file header R={r_ref}, GM={gm} differs from constants")
        n = rows[:, 0].astype(int)
        m = rows[:, 1].astype(int)
        keep = n <= n_max
        n, m, rows = n[keep], m[keep], rows[keep]
        shape = (n_max + 1, n_max + 1)
        cbar, sbar, sc, ss = (np.zeros(shape) for _ in range(4))
        cbar[n, m] = rows[:, 2]
        sbar[n, m] = rows[:, 3]
        sc[n, m] = rows[:, 4]
        ss[n, m] = rows[:, 5]
        cbar[0, 0] = 1.0
        return cls(n_max, gm, r_ref, cbar, sbar, sc, ss)

    def truncated(self, n_max: int) -> "GravityField":
        """Copy of the field cut to degree ``n_max`` (must not exceed the held degree)."""
        if not 0 <= n_max <= self.n_max:
            raise ValueError("n_max outside the held degrees")
        s = (slice(0, n_max + 1), slice(0, n_max + 1))
        return GravityField(n_max, self.gm, self.r_ref, self.cbar[s].copy(), self.sbar[s].copy(),
                            self.sigma_c[s].copy(), self.sigma_s[s].copy())


# ---------------------------------------------------------------------------------------------
# Normalisation and recursion tables
# ---------------------------------------------------------------------------------------------
def normalisation(n: int, m: int) -> float:
    """N_nm with C_nm = N_nm Cbar_nm: sqrt((2-delta_m0)(2n+1)(n-m)!/(n+m)!).

    Evaluated from exact integers in 60-digit decimal arithmetic and rounded once to float64
    (the square is below the float64 range for n + m above about 170, the root is not).
    """
    with localcontext() as ctx:
        ctx.prec = 60
        q = Decimal((2 - (m == 0)) * (2 * n + 1) * math.factorial(n - m)) / Decimal(math.factorial(n + m))
        return float(q.sqrt())


class _Tables:
    """Recursion constants for degree ``n_max`` (arrays sized n_max+3 so degree n_max+2 exists)."""

    def __init__(self, n_max: int):
        M = n_max + 3
        self.n_max = n_max
        self.size = M
        N = np.ones((M, M))
        for n in range(M):
            for m in range(n + 1):
                N[n, m] = normalisation(n, m)
        if N.min() <= 0.0:
            raise ValueError("degree too high: the normalisation factors underflow float64")
        self.N = N
        self.inv_n = 1.0 / N
        n_i = np.arange(M)[:, None].astype(float)
        m_i = np.arange(M)[None, :].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = np.sqrt((2 * n_i + 1) * (2 * n_i - 1) / ((n_i - m_i) * (n_i + m_i)))
            beta = np.sqrt((2 * n_i + 1) * (n_i + m_i - 1) * (n_i - m_i - 1)
                           / ((2 * n_i - 3) * (n_i + m_i) * (n_i - m_i)))
        valid = (n_i >= 2) & (m_i <= n_i - 2)
        self.alpha = np.where(valid, alpha, 0.0)
        self.beta = np.where(valid, beta, 0.0)
        mm = np.arange(1, M, dtype=float)
        dg = np.sqrt((2 * mm + 1) / (2 * mm))
        dg[0] = math.sqrt(3.0)           # m = 1: N_11 / N_00 (N_00 has delta_m0 = 1)
        self.diag = dg                   # factor for Z_mm from Z_(m-1,m-1), m = 1..M-1
        self.sub = np.sqrt(2.0 * np.arange(M - 1) + 3.0)   # Z_(m+1,m) from Z_mm, m = 0..M-2
        c = (n_i - m_i + 1) * (n_i - m_i + 2)
        self.c = np.where(m_i <= n_i, c, 0.0)
        self.nmat = np.broadcast_to(n_i, (M, M))
        self.mmat = np.broadcast_to(m_i, (M, M))
        self.zfac = np.where(m_i <= n_i, -(n_i - m_i + 1), 0.0)   # d_z factor -(n-m+1)
        for a in (self.N, self.inv_n, self.alpha, self.beta, self.diag, self.sub, self.c, self.zfac):
            a.setflags(write=False)


@lru_cache(maxsize=16)
def _tables(n_max: int) -> _Tables:
    # Read-only constants keyed by degree; not mutable state.
    return _Tables(n_max)


def _recursion(r_bf: np.ndarray, r_ref: float, t: _Tables) -> np.ndarray:
    """Unnormalised complex Z_nm = V_nm + i W_nm, shape (M, M), from the normalised recursion."""
    x, y, z = r_bf
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    x0, y0, z0 = r_ref * x / r2, r_ref * y / r2, r_ref * z / r2
    rho = r_ref * r_ref / r2
    M = t.size
    Zn = np.zeros((M, M), dtype=complex)
    q = complex(x0, y0)
    diag = np.empty(M, dtype=complex)
    diag[0] = r_ref / r
    if M > 1:
        diag[1:] = np.cumprod(t.diag * q) * diag[0]
    idx = np.arange(M)
    Zn[idx, idx] = diag
    sub = t.sub * z0 * diag[:-1]
    Zn[idx[1:], idx[:-1]] = sub
    alpha, beta = t.alpha, t.beta
    for n in range(2, M):
        k = n - 1                                  # orders m = 0 .. n-2
        Zn[n, :k] = alpha[n, :k] * z0 * Zn[n - 1, :k] - beta[n, :k] * rho * Zn[n - 2, :k]
    return Zn * t.inv_n


# ---------------------------------------------------------------------------------------------
# Adjoint derivative operators acting on weight arrays
# ---------------------------------------------------------------------------------------------
def _adjoint(Wt: np.ndarray, axis: int, t: _Tables) -> np.ndarray:
    """Weights W' with Re sum W' Z = d_axis Re sum Wt Z (axis 0,1,2 = x,y,z), see module doc."""
    M = t.size
    out = np.zeros_like(Wt)
    if axis == 2:
        out[1:, :] += t.zfac[:-1, :] * Wt[:-1, :]
        return out
    sp_, sm_ = (-0.5, 0.5) if axis == 0 else (0.5j, 0.5j)
    out[1:, 2:] += sp_ * Wt[:-1, 1:-1]                       # Z_(n+1, m+1), m >= 1
    out[1:, 0:M - 1] += sm_ * (t.c[:-1, 1:] * Wt[:-1, 1:])   # Z_(n+1, m-1), m >= 1
    re0 = Wt[:-1, 0].real                                    # m = 0: only the real part acts
    out[1:, 1] += (-re0 if axis == 0 else 1j * re0)
    return out


def _weights(cbar, sbar, n_max, t: _Tables, central: bool) -> np.ndarray:
    M = t.size
    K_ = np.zeros((M, M), dtype=complex)
    s = slice(0, n_max + 1)
    K_[s, s] = (cbar[s, s] - 1j * sbar[s, s]) * t.N[s, s]
    if not central:
        K_[0, 0] = 0.0
    return K_


def harmonic_acceleration(r_bf, cbar, sbar, gm: float, r_ref: float, n_max: int | None = None,
                          central: bool = True, gradient: bool = False):
    """Gravitational acceleration [km/s^2] at a body-fixed position, and optionally its gradient.

    Parameters
    ----------
    r_bf : array_like, shape (3,)
        Position [km] in the body-fixed (principal-axis) frame.
    cbar, sbar : ndarray
        Fully normalised coefficients, shape (n+1, n+1) with n >= ``n_max``; only degrees up to
        ``n_max`` are used. ``cbar[0, 0]`` is the central term (1 for the point mass).
    gm, r_ref : float
        GM [km^3/s^2] and reference radius [km] of the coefficients.
    n_max : int, optional
        Degree used. Default: the degree of the arrays.
    central : bool
        If False the (0, 0) term is dropped and only the non-central part is returned.
    gradient : bool
        If True also return the 3x3 matrix d a / d r [1/s^2] (symmetric: a is a gradient).

    Returns
    -------
    a, or (a, G) : ndarray (3,), (3, 3)

    Notes
    -----
    Normalised recursion and derivative formulas: see the module docstring (Montenbruck & Gill
    2000, section 3.2.4-3.2.5; eq. 3.26-3.27 and 3.31-3.33). The gradient needs terms of degree
    n_max + 2. Cost is O(n_max^2) for the recursion plus O(n_max^2) per output component.
    """
    r_bf = np.asarray(r_bf, dtype=float)
    if n_max is None:
        n_max = cbar.shape[0] - 1
    t = _tables(n_max)
    Z = _recursion(r_bf, r_ref, t)
    W0 = _weights(cbar, sbar, n_max, t, central)
    W1 = [_adjoint(W0, k, t) for k in range(3)]
    a = np.array([np.sum((w * Z).real) for w in W1]) * (gm / r_ref**2)
    if not gradient:
        return a
    G = np.empty((3, 3))
    for i in range(3):
        for j in range(i, 3):
            w2 = _adjoint(W1[j], i, t)
            G[i, j] = G[j, i] = np.sum((w2 * Z).real)
    return a, G * (gm / r_ref**3)


def harmonic_potential(r_bf, cbar, sbar, gm: float, r_ref: float, n_max: int | None = None,
                       central: bool = True) -> float:
    """Gravitational potential U [km^2/s^2] (positive: U = GM/r + ...) at a body-fixed position.

    Parameters as in :func:`harmonic_acceleration`; ``central=False`` drops the (0, 0) term (the
    result is then the potential of degrees 1 and above, degree 1 being zero to the accuracy of
    the coefficients when the origin is the centre of mass).

    Notes
    -----
    U = (GM/R) sum_nm [C_nm V_nm + S_nm W_nm] = (GM/R) Re sum_nm K_nm Z_nm with K_nm = C_nm - i S_nm and
    Z_nm = V_nm + i W_nm (M&G 2000, eq. 3.25-3.27); the same normalised recursion and weights as the
    acceleration (module docstring): the normalised Zbar_nm = N_nm Z_nm = (R/r)^(n+1) Pbar_nm(sin phi)
    e^(i m lambda), so U = (GM/R) sum (Cbar_nm Re Zbar_nm + Sbar_nm Im Zbar_nm) up to the
    normalisation, which the code removes exactly as for the acceleration.
    """
    r_bf = np.asarray(r_bf, dtype=float)
    if n_max is None:
        n_max = cbar.shape[0] - 1
    t = _tables(n_max)
    Z = _recursion(r_bf, r_ref, t)
    W0 = _weights(cbar, sbar, n_max, t, central)
    return float(np.sum((W0 * Z).real) * (gm / r_ref))


def _dz(Z: np.ndarray, n: int, m: int, t: _Tables) -> np.ndarray:
    """Complex 3-vector (d_x, d_y, d_z) Z_nm (unnormalised, units 1/R); m = 0 entries are real."""
    if m == 0:
        z1 = Z[n + 1, 1]
        return np.array([-z1.real, -z1.imag, -(n + 1) * Z[n + 1, 0].real], dtype=complex)
    c = (n - m + 1) * (n - m + 2)
    up, dn = Z[n + 1, m + 1], Z[n + 1, m - 1]
    return np.array([0.5 * (-up + c * dn), 0.5j * (up + c * dn), -(n - m + 1) * Z[n + 1, m]])


def coefficient_partials(r_bf, coeffs, gm: float, r_ref: float) -> np.ndarray:
    """Partials of the acceleration [km/s^2] w.r.t. fully normalised coefficients, shape (3, p).

    ``coeffs`` is a sequence of ``(kind, n, m)`` with kind ``"C"`` or ``"S"`` (n >= 0, 0 <= m <= n;
    S with m = 0 does not exist and has a zero partial). The acceleration is linear in each
    coefficient: d a / d Cbar_nm = (GM/R^2) N_nm Re(d Z_nm), d a / d Sbar_nm = (GM/R^2) N_nm
    Im(d Z_nm) (M&G 3.2.5, derivatives as in the module docstring), with the factor N_nm
    converting between normalised and unnormalised coefficients. The recursion is run to degree
    max(n) + 1 only.
    """
    coeffs = list(coeffs)
    if not coeffs:
        return np.zeros((3, 0))
    kind = np.array([c[0] for c in coeffs])
    n = np.array([c[1] for c in coeffs], dtype=int)
    m = np.array([c[2] for c in coeffs], dtype=int)
    bad = ~np.isin(kind, ("C", "S")) | (m < 0) | (m > n)
    if bad.any():
        j = int(np.flatnonzero(bad)[0])
        raise ValueError(f"bad coefficient {coeffs[j]}")
    t = _tables(int(n.max()))
    Z = _recursion(np.asarray(r_bf, dtype=float), r_ref, t)
    # The derivatives of _dz for all coefficients at once (same expressions, gathered by index).
    d = np.zeros((3, len(coeffs)), dtype=complex)
    z0 = m == 0
    n0 = n[z0]
    z1 = Z[n0 + 1, 1]
    d[0, z0] = -z1.real
    d[1, z0] = -z1.imag
    d[2, z0] = -(n0 + 1) * Z[n0 + 1, 0].real
    nz = ~z0
    nn, mm = n[nz], m[nz]
    c = (nn - mm + 1) * (nn - mm + 2)
    up, dn = Z[nn + 1, mm + 1], Z[nn + 1, mm - 1]
    d[0, nz] = 0.5 * (-up + c * dn)
    d[1, nz] = 0.5j * (up + c * dn)
    d[2, nz] = -(nn - mm + 1) * Z[nn + 1, mm]
    out = np.where(kind == "C", d.real, d.imag)
    out[:, (kind == "S") & z0] = 0.0
    return out * (gm / r_ref**2) * t.N[n, m]      # same operation order as the per-coefficient form


def degree_spectrum(field: GravityField, r: float) -> np.ndarray:
    """RMS gravitational acceleration magnitude [km/s^2] of each degree at radius ``r`` [km].

    Returns an array of length n_max+1 (index = degree n; n = 0 is the central term GM/r^2).

    For the degree-n part of the potential, U_n = (GM/r)(R/r)^n Y_n with Y_n a sum of fully
    normalised surface harmonics, the sphere mean of Y_n^2 is sigma_n^2 = sum_m (Cbar_nm^2 +
    Sbar_nm^2), the radial derivative gives (n+1)^2 and the surface gradient n(n+1) times the same
    mean (the identity integral |grad_S Y|^2 = n(n+1) integral Y^2 for a degree-n harmonic), so

        a_n,rms = (GM/r^2) (R/r)^n sqrt((n+1)(2n+1)) sigma_n.

    This is the rms over the sphere of radius r of |a_n|, not a bound on its maximum.
    """
    n = np.arange(field.n_max + 1)
    sig2 = np.sum(field.cbar**2 + field.sbar**2, axis=1)
    sig2[0] = 1.0
    return (field.gm / r**2) * (field.r_ref / r) ** n * np.sqrt((n + 1.0) * (2.0 * n + 1.0) * sig2)


# Coefficients touched by the degree-2 tide, in the order used by the partials below.
TIDE_TERMS = (("C", 2, 0), ("C", 2, 1), ("C", 2, 2), ("S", 2, 1), ("S", 2, 2))


def tide_unit_coefficients(r_body_bf, gm_body: float, gm_moon: float, r_ref: float, gradient: bool = False):
    """Degree-2 tidal coefficient changes per unit Love number k2 raised by one body.

    IERS Conventions 2010, section 6.2.1, eq. (6.6) for n = 2, elastic and frequency independent,
    written for the Moon:

        dCbar_2m - i dSbar_2m = (k2/5) (GM_body/GM_moon) (R/r_b)^3 Pbar_2m(sin phi_b) e^(-i m lambda_b),

    m = 0, 1, 2, with (r_b, phi_b, lambda_b) the body's position in the body-fixed frame. Since
    Zbar_2m = N_2m Z_2m = (R/r_b)^3 Pbar_2m(sin phi_b) e^(+i m lambda_b) is what the normalised
    recursion of this module computes, dCbar_2m = (k2/5)(GM_b/GM) Re Zbar_2m and
    dSbar_2m = (k2/5)(GM_b/GM) Im Zbar_2m (the same recursion and N_nm as the field itself).

    Parameters
    ----------
    r_body_bf : array_like (3,)
        Body position [km] in the body-fixed frame (the frame of the field).
    gm_body, gm_moon : float
        GM of the body and of the Moon [km^3/s^2].
    r_ref : float
        Reference radius R of the coefficients [km].
    gradient : bool
        Also return the derivatives with respect to the body position.

    Returns
    -------
    dC, dS : ndarray (3,)
        Changes of Cbar_2m, Sbar_2m for m = 0, 1, 2 per unit k2 (dS[0] = 0), dimensionless.
    dD : ndarray (5, 3), only if ``gradient``
        d(dC20, dC21, dC22, dS21, dS22)/d r_body [1/km] (order of :data:`TIDE_TERMS`). The
        derivatives of Z_nm come from the operators of the module docstring (M&G 3.31-3.33,
        function ``_dz``), divided by R.
    """
    t = _tables(2)
    Z = _recursion(np.asarray(r_body_bf, dtype=float), r_ref, t)
    f = gm_body / (5.0 * gm_moon)
    dC = np.array([f * t.N[2, m] * Z[2, m].real for m in range(3)])
    dS = np.array([0.0] + [f * t.N[2, m] * Z[2, m].imag for m in (1, 2)])
    if not gradient:
        return dC, dS
    dD = np.zeros((5, 3))
    for k, (kind, n, m) in enumerate(TIDE_TERMS):
        d = _dz(Z, n, m, t)
        dD[k] = (d.real if kind == "C" else d.imag) * (f * t.N[n, m] / r_ref)
    return dC, dS, dD
