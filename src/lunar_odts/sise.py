"""Signal-in-space error (SISE): definition, exact distribution under a Gaussian error, time-mixture percentile and the
line-of-sight version.

Units: metres and m/s in this module (``Prediction.block4`` of :mod:`lunar_odts.odts` already gives m^2 and (m/s)^2); clock
errors enter as c times the error in seconds (m, or m/s for the drift). Frames: MCI for positions in the line-of-sight part.

Definition (LSIS-AFS v1.0, 29 January 2025, sections 2.2.1 to 2.2.3, quoted in docs/models.md)
---------------------------------------------------------------------------------------------
For one satellite, with delta = broadcast - true,

    SISE_pos(t) = sqrt( |delta r|^2 + (c delta t)^2 ),    SISE_vel(t) = sqrt( |delta v|^2 + (c d(delta t)/dt)^2 ).    (1)

The requirement statistic is "the 95th percentile of the time series of instantaneous SISE values over a 24 hours
period" (LSIS-001, 40 m, TBC; LSIS-002, 1 cm/s, TBC).

Covariance analysis
-------------------
delta(t) = eps(t) + delta_rep(t) with eps ~ N(0, P4(t)) (P4: the 4 x 4 block of P_con for (r, c b) or (v, c d), sign of
the estimation error immaterial) and delta_rep(t) the deterministic representation error of the message
(:mod:`lunar_odts.message`). SISE(t)^2 = |eps + mean|^2 is a quadratic form in Gaussians (a generalised non-central
chi-square variable). The time series is random; the percentile reported here is that of the **time mixture**

    F(s) = sum_t w_t P(SISE(t) <= s),       w_t = 1/W for W equal-weight epochs,                          (2)

i.e. the 95th percentile of the time series pooled over realisations. It is neither the 95th percentile of one realisation
nor the time average of per-epoch percentiles.

Exact distribution (Imhof 1961)
-------------------------------
Let P = V diag(lambda) V^T and m = V^T mean. Then Q = |eps + mean|^2 = sum_j lambda_j (z_j + m_j/sqrt(lambda_j))^2 with
z_j independent N(0, 1): a weighted sum of non-central chi-square variables with one degree of freedom and non-centrality
delta_j^2 = m_j^2/lambda_j. Imhof (1961, Biometrika 48, 419-426, Eq. 3.2), with h_j = 1:

    P(Q > x) = 1/2 + (1/pi) integral_0^inf sin theta(u) / (u rho(u)) du,
    theta(u) = 1/2 sum_j [ arctan(lambda_j u) + m_j^2 u/(1 + lambda_j^2 u^2) ] - x u/2,
    rho(u)   = prod_j (1 + lambda_j^2 u^2)^(1/4) exp( 1/2 sum_j m_j^2 lambda_j u^2/(1 + lambda_j^2 u^2) ),

(delta_j^2 lambda_j = m_j^2 and delta_j^2 lambda_j^2 = m_j^2 lambda_j were substituted, so that lambda_j = 0 is allowed).
The equation was written from memory when this module was written and checked against the closed forms of the tests
(central and non-central chi-square, Rayleigh mixtures) and against sampling; the paper was not re-read. Eigenvalues
below 1e-12 of the largest are treated as exactly zero: the corresponding m_j^2 is a deterministic shift of x. The
integral is evaluated on [0, U], U chosen (by doubling) where the second term of the asymptotic tail below is under 1e-10, plus that tail (two terms
of the integration by parts, with U |theta'(U)| at least 20), either with
``scipy.integrate.quad`` panel by panel (``method="quad"``) or with composite 16-point Gauss-Legendre panels (``method="gl"``) whose width is min(6/Omega(u), max(1/(2 lambda_max), u/10)), Omega(u) an upper
bound of |theta'| beyond u, so that a panel spans at most 6 rad of phase and resolves the scale 1/lambda_max of the envelope near the origin
and grows with u where the envelope is smooth. The two agree to
1e-10 (tests). The result is checked to lie in
[-1e-8, 1 + 1e-8] and the call raises otherwise.

Line of sight
-------------
User at u (lunar surface), unit vector a_hat from the user to the satellite, delta r = broadcast - true position, delta t =
broadcast - true clock. The measured pseudorange is |r_sat - u| + c (t_rx - t_tx); an error delta r moves the geometric
range by a_hat . delta r, and a broadcast transmit time that is too late by delta t makes the apparent signal travel time
shorter by delta t, so the user range error is

    e = a_hat . delta r - c delta t = a . delta,   a = (a_hat, -1),   delta = (delta r, c delta t).        (3)

(The receiver clock is not part of the SISE and is eliminated in positioning.) Under delta ~ N(mean, P4) the error e is
N(a . mean, a^T P4 a) at each (t, user). A user sees the satellite when it is at least 5 degrees above the local horizon (the
local vertical taken along the user position vector on the spherical Moon), which also clears the line of sight of the
Moon: a line from a point on the surface of a sphere with positive elevation does not meet the sphere again.

Bound. |a . delta| <= |a| |delta| = sqrt(2) SISE_pos by Cauchy-Schwarz (|a|^2 = |a_hat|^2 + 1 = 2), with equality iff delta is
parallel to a, i.e. delta r along a_hat and c delta t = -|delta r|. The 4-D norm (1) is therefore *not* an upper bound of the user
range error in general. Write p = a_hat . delta r and q = c delta t. Then (p - q)^2 <= |delta r|^2 + q^2 holds iff
2 p q >= -(|delta r|^2 - p^2) = -|delta r_perp|^2 (delta r_perp the component of delta r perpendicular to a_hat): in
particular whenever the clock error is zero, or p and q have the same sign (p q >= 0, then (p - q)^2 <= p^2 + q^2), the user
error is bounded by SISE_pos; otherwise the exact condition is the one displayed. Hence the statement of LSIS-AFS 2.2.2 that the
definition "establishes an upper bound on the error experienced at user level" holds exactly under that condition.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate, optimize, special, stats

from . import constants as K

__all__ = [
    "C_M_S", "sise", "sise_cdf", "sise_cdf_sampled", "sise_samples", "mixture_cdf", "mixture_quantile",
    "mixture_quantile_sampled", "fibonacci_sphere", "south_polar_cap", "los_geometry", "los_distribution",
    "folded_normal_cdf", "folded_normal_ppf", "los_mixture_quantile", "los_epoch_maximum",
]

C_M_S = K.C_KM_S * 1.0e3          # speed of light [m/s]
_ZERO_RATIO = 1.0e-12             # eigenvalues below this fraction of the largest are exactly zero
_TAIL_TOL = 1.0e-10               # size of the second asymptotic tail term at which the integral is truncated
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


def sise(delta_xyz, delta_clock_s) -> np.ndarray:
    """4-D norm sqrt(|d|^2 + (c dt)^2) [m] of the position error ``delta_xyz`` (..., 3) [m] and the clock error [s];
    for the velocity version pass [m/s] and the drift error [s/s] (result m/s). Equation (1)."""
    d = np.asarray(delta_xyz, dtype=float)
    t = np.asarray(delta_clock_s, dtype=float)
    return np.sqrt(np.sum(d * d, axis=-1) + (C_M_S * t) ** 2)


# ---------------------------------------------------------------------------------------------
# Imhof
# ---------------------------------------------------------------------------------------------
def _eig_terms(P, mean):
    """(lambda, m^2) of the quadratic form, zero eigenvalues removed; returns (lam, m2, shift) with shift the sum of m_j^2 of
    the zero-variance directions."""
    P = np.asarray(P, dtype=float)
    mean = np.asarray(mean, dtype=float)
    P = 0.5 * (P + P.T)
    lam, V = np.linalg.eigh(P)
    top = lam.max()
    if top <= 0.0:
        return np.zeros(0), np.zeros(0), float(mean @ mean)
    if lam.min() < -1e-9 * top:
        raise ValueError(f"covariance is not positive semi-definite (smallest eigenvalue {lam.min():.3e}, largest {top:.3e})")
    m = V.T @ mean
    keep = lam > _ZERO_RATIO * top
    return lam[keep], m[keep] ** 2, float(np.sum(m[~keep] ** 2))


def _log_envelope(u, lam, m2):
    l2u2 = (lam[None, :] * u[:, None]) ** 2
    return -np.log(u) - 0.25 * np.sum(np.log1p(l2u2), axis=1) - 0.5 * np.sum(m2[None, :] * lam[None, :] * u[:, None] ** 2 / (1.0 + l2u2), axis=1)


def _theta(u, lam, m2, x):
    l2u2 = (lam[None, :] * u[:, None]) ** 2
    return 0.5 * np.sum(np.arctan(lam[None, :] * u[:, None]) + m2[None, :] * u[:, None] / (1.0 + l2u2), axis=1) - 0.5 * x * u


def _integrand(u, lam, m2, x):
    u = np.atleast_1d(u).astype(float)
    return np.sin(_theta(u, lam, m2, x)) * np.exp(_log_envelope(u, lam, m2))


def _dtheta(u, lam, m2, x):
    """theta'(u) at the scalar u."""
    l2u2 = (lam * u) ** 2
    return 0.5 * np.sum(lam / (1.0 + l2u2) + m2 * (1.0 - l2u2) / (1.0 + l2u2) ** 2) - 0.5 * x


def _tail(U, lam, m2, x):
    """Asymptotic value of the integral of sin(theta) f du over [U, inf), f = 1/(u rho), and the size of its second term.

    Integration by parts, theta' not zero: int_U^inf f sin(theta) du = f cos(theta)/theta' |_U + int (f/theta')' cos(theta) du
    = T1 + T2 + ..., T1 = f cos(theta)/theta', T2 = -g sin(theta)/theta' with g = d/du (f/theta') (central difference with
    step 1e-4 U), and the remainder is of relative order 1/(U theta') smaller than T2. Returns (T1 + T2, |T2|)."""
    def fo(u):
        uu = np.array([u])
        return float(np.exp(_log_envelope(uu, lam, m2))[0]), float(_theta(uu, lam, m2, x)[0]), _dtheta(u, lam, m2, x)

    f, th, dth = fo(U)
    h = 1e-4 * U
    fp, _, dp = fo(U + h)
    fm, _, dm = fo(U - h)
    g = (fp / dp - fm / dm) / (2.0 * h)
    t1 = f * np.cos(th) / dth
    t2 = -g * np.sin(th) / dth
    return t1 + t2, abs(g / dth)


def _imhof_setup(x, lam, m2):
    """Truncation limit U by doubling until the second asymptotic tail term is below 1e-10 and U |theta'(U)| >= 20, and the
    phase-rate bound Omega (scaled variables)."""
    u = 1.0
    while True:
        if u * abs(_dtheta(u, lam, m2, x)) >= 20.0 and _tail(u, lam, m2, x)[1] < _TAIL_TOL:
            break
        u *= 2.0
        if u > 1e9:
            raise ValueError("Imhof integral: the tail does not become negligible (degenerate covariance)")
    omega = 0.5 * np.sum(lam + m2) + 0.5 * x
    return u, omega


def _panel_edges(U, x, lam, m2):
    """Panel edges on [0, U]: width min(6/Omega(u), max(1/(2 lambda_max), u/10)) with Omega(u) = sum (lambda + m^2)/(2 (1 + lambda^2 u^2)) + x/2
    an upper bound of |theta'| for u' >= u (so a panel spans at most 6 rad of phase), coarser where the envelope is smooth."""
    lmax = lam.max()
    edges = [0.0]
    u = 0.0
    while u < U:
        om = 0.5 * np.sum((lam + m2) / (1.0 + (lam * u) ** 2)) + 0.5 * x
        w = min(6.0 / max(om, 1e-3), max(0.5 / lmax, 0.1 * u))
        u = min(u + w, U)
        edges.append(u)
    return np.array(edges)


def _cdf_scalar(x, lam, m2, shift, method):
    """P(Q <= x) for Q = sum lambda_j (z_j + ...)^2 + shift (scaled variables handled inside)."""
    x = x - shift
    if x <= 0.0:
        return 0.0
    if lam.size == 0:
        return 1.0
    sc = float(np.mean(lam))
    lam_, m2_, x_ = lam / sc, m2 / sc, x / sc               # Q/sc: unit mean eigenvalue
    U, _ = _imhof_setup(x_, lam_, m2_)
    edges = _panel_edges(U, x_, lam_, m2_)
    npan = len(edges) - 1
    if method == "gl":
        mid, half = 0.5 * (edges[:-1] + edges[1:]), 0.5 * (edges[1:] - edges[:-1])
        u = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
        val = _integrand(u, lam_, m2_, x_).reshape(npan, -1)
        # u = 0 is not a node; the integrand is finite there (1/2 (sum(lam + m2) - x) / rho(0) with rho(0) = 1)
        integral = float(np.sum(half * (val @ _GL_W)))
    elif method == "quad":
        f = lambda v: float(_integrand(v, lam_, m2_, x_)[0])
        integral = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            integral += integrate.quad(f, a, b, epsabs=1e-14, epsrel=1e-13, limit=50)[0]
    else:
        raise ValueError("method must be 'gl' or 'quad'")
    integral += _tail(U, lam_, m2_, x_)[0]
    F = 0.5 - integral / np.pi
    if not -1e-8 <= F <= 1.0 + 1e-8:
        raise ValueError(f"Imhof integral gave a CDF value {F} outside [0, 1]: numerical failure (x = {x}, lambda = {lam}, m^2 = {m2})")
    return min(1.0, max(0.0, F))


def sise_cdf(s, P, mean, method: str = "quad") -> np.ndarray:
    """P(|eps + mean| <= s) for eps ~ N(0, P): exact CDF of the SISE (Imhof 1961, module docstring).

    ``s`` scalar or array [m]; ``P`` (d, d) [m^2]; ``mean`` (d,) [m]; ``method`` ``"quad"`` (``scipy.integrate.quad`` on panels)
    or ``"gl"`` (Gauss-Legendre panels)."""
    lam, m2, shift = _eig_terms(P, mean)
    s = np.asarray(s, dtype=float)
    out = np.array([_cdf_scalar(float(v) ** 2, lam, m2, shift, method) if v > 0.0 else 0.0 for v in np.atleast_1d(s).ravel()])
    return out.reshape(s.shape) if s.ndim else out[0]


def sise_samples(P, mean, K_samples: int, seed: int) -> np.ndarray:
    """K_samples draws of |eps + mean| [m], eps ~ N(0, P) (``numpy.random.default_rng(seed)``; eigen-decomposition factor)."""
    P = 0.5 * (np.asarray(P, dtype=float) + np.asarray(P, dtype=float).T)
    lam, V = np.linalg.eigh(P)
    if lam.min() < -1e-9 * lam.max():
        raise ValueError("covariance is not positive semi-definite")
    L = V * np.sqrt(np.clip(lam, 0.0, None))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((K_samples, len(lam)))
    return np.linalg.norm(z @ L.T + np.asarray(mean, dtype=float), axis=1)


def sise_cdf_sampled(s, P, mean, K_samples: int = 1_000_000, seed: int = 3001):
    """Sampling estimator of the CDF at ``s`` with its standard error sqrt(F (1 - F)/K): returns (F, se)."""
    x = sise_samples(P, mean, K_samples, seed)
    s = np.atleast_1d(np.asarray(s, dtype=float))
    F = np.array([np.mean(x <= v) for v in s])
    return F, np.sqrt(F * (1.0 - F) / K_samples)


# ---------------------------------------------------------------------------------------------
# Time mixture
# ---------------------------------------------------------------------------------------------
def _weights(n, weights):
    if weights is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,) or np.any(w < 0.0) or w.sum() <= 0.0:
        raise ValueError("weights must be non-negative, one per epoch, not all zero")
    return w / w.sum()


def mixture_cdf(s: float, P_t, mean_t, weights=None, method: str = "gl") -> float:
    """F(s) of Eq. (2): the weighted mean of the exact per-epoch CDFs. ``P_t`` (T, d, d) [m^2], ``mean_t`` (T, d) [m]."""
    P_t = np.asarray(P_t, dtype=float)
    mean_t = np.asarray(mean_t, dtype=float)
    w = _weights(len(P_t), weights)
    tot = 0.0
    for wi, P, m in zip(w, P_t, mean_t):
        if wi > 0.0:
            lam, m2, shift = _eig_terms(P, m)
            tot += wi * _cdf_scalar(float(s) ** 2, lam, m2, shift, method)
    return tot


def _upper_bracket(P_t, mean_t, w):
    hi = 0.0
    for wi, P, m in zip(w, P_t, mean_t):
        if wi > 0.0:
            lam = np.linalg.eigvalsh(0.5 * (P + P.T))
            hi = max(hi, np.linalg.norm(m) + 10.0 * np.sqrt(max(lam.max(), 0.0)))
    return hi


def mixture_quantile(p: float, P_t, mean_t, weights=None, method: str = "gl", rtol: float = 1e-11) -> float:
    """Quantile s with F(s) = p of the time mixture (Eq. 2) by Brent's method on the averaged exact CDF.

    ``P_t`` (T, d, d) [m^2], ``mean_t`` (T, d) [m]; ``weights`` (T,) default equal. Raises if the bracket fails. The 95th
    percentile of the SISE time series is ``mixture_quantile(0.95, ...)``."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    P_t = np.asarray(P_t, dtype=float)
    mean_t = np.asarray(mean_t, dtype=float)
    w = _weights(len(P_t), weights)
    hi = _upper_bracket(P_t, mean_t, w)
    if hi <= 0.0:
        raise ValueError("degenerate mixture (zero covariance and zero mean)")
    g = lambda s: mixture_cdf(s, P_t, mean_t, w, method) - p
    while g(hi) < 0.0:
        hi *= 2.0
        if hi > 1e12:
            raise ValueError("quantile bracket failed")
    return float(optimize.brentq(g, 0.0, hi, xtol=rtol * hi, rtol=4.5e-15, maxiter=200))


def mixture_quantile_sampled(p: float, P_t, mean_t, weights=None, K_per_epoch: int = 20000, seed: int = 3002):
    """Sampling estimator of the mixture quantile: K_per_epoch draws at every epoch, weighted empirical quantile of the pool.

    Returns (quantile, standard error). The standard error is sqrt(p (1 - p)/N_eff)/f with N_eff = K (sum w)^2/sum w^2
    (K per epoch) and f the density at the quantile from the empirical CDF at the quantiles p +- 0.01."""
    P_t = np.asarray(P_t, dtype=float)
    mean_t = np.asarray(mean_t, dtype=float)
    w = _weights(len(P_t), weights)
    xs, ws = [], []
    for i, (P, m) in enumerate(zip(P_t, mean_t)):
        if w[i] > 0.0:
            xs.append(sise_samples(P, m, K_per_epoch, seed + i))
            ws.append(np.full(K_per_epoch, w[i] / K_per_epoch))
    x = np.concatenate(xs)
    wt = np.concatenate(ws)
    o = np.argsort(x)
    x, cw = x[o], np.cumsum(wt[o])
    cw /= cw[-1]
    q = lambda pp: float(x[min(np.searchsorted(cw, pp), len(x) - 1)])
    n_eff = K_per_epoch * (w.sum() ** 2 / np.sum(w**2))
    dens = 0.02 / (q(min(p + 0.01, 0.999)) - q(max(p - 0.01, 0.001)))
    return q(p), float(np.sqrt(p * (1.0 - p) / n_eff) / dens)


# ---------------------------------------------------------------------------------------------
# Users and line of sight
# ---------------------------------------------------------------------------------------------
def fibonacci_sphere(n: int) -> np.ndarray:
    """``n`` near-uniform unit vectors (n, 3) on the sphere (Fibonacci lattice: z_k = 1 - (2k + 1)/n, azimuth k times the golden angle)."""
    k = np.arange(n)
    z = 1.0 - (2.0 * k + 1.0) / n
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    rho = np.sqrt(1.0 - z * z)
    return np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=1)


def south_polar_cap(n: int, latitude_deg: float = -80.0) -> np.ndarray:
    """``n`` near-uniform unit vectors (n, 3) in the cap of latitude <= ``latitude_deg`` (Fibonacci lattice in z from -1 to sin(lat))."""
    zmax = np.sin(np.radians(latitude_deg))
    k = np.arange(n)
    z = -1.0 + (zmax + 1.0) * (k + 0.5) / n
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    rho = np.sqrt(1.0 - z * z)
    return np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=1)


def los_geometry(sat_mci, user_mci, min_elevation_deg: float = 5.0):
    """Unit vectors from users to the satellite and visibility.

    ``sat_mci`` (T, 3) [km]; ``user_mci`` (T, U, 3) [km] (surface points of the spherical Moon in MCI at each epoch).
    Returns (a_hat (T, U, 3), elevation_deg (T, U), visible (T, U)); the local vertical is the user position vector
    (module docstring: elevation >= 5 degrees on a sphere also means the Moon does not block the line)."""
    sat = np.asarray(sat_mci, dtype=float)
    usr = np.asarray(user_mci, dtype=float)
    d = sat[:, None, :] - usr
    rng = np.linalg.norm(d, axis=2)
    a_hat = d / rng[..., None]
    up = usr / np.linalg.norm(usr, axis=2)[..., None]
    elev = np.degrees(np.arcsin(np.clip(np.sum(a_hat * up, axis=2), -1.0, 1.0)))
    return a_hat, elev, elev >= min_elevation_deg


def los_distribution(a_hat, P4_t, mean_t):
    """Mean and standard deviation [m] of the user range error e = a . delta, a = (a_hat, -1) (Eq. 3), at each (t, user).

    ``a_hat`` (T, U, 3); ``P4_t`` (T, 4, 4) [m^2]; ``mean_t`` (T, 4) [m] (delta r, c delta t)."""
    a = np.concatenate([a_hat, -np.ones(a_hat.shape[:2] + (1,))], axis=2)
    mu = np.einsum("tuk,tk->tu", a, np.asarray(mean_t, dtype=float))
    var = np.einsum("tuk,tkl,tul->tu", a, np.asarray(P4_t, dtype=float), a)
    return mu, np.sqrt(np.clip(var, 0.0, None))


def folded_normal_cdf(s, mu, sigma):
    """P(|X| <= s) for X ~ N(mu, sigma^2) (broadcasting; sigma = 0 gives the step |mu| <= s)."""
    s, mu, sigma = np.broadcast_arrays(np.asarray(s, dtype=float), np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float))
    out = np.where(sigma > 0.0, 0.0, (np.abs(mu) <= s).astype(float))
    ok = sigma > 0.0
    out[ok] = special.ndtr((s[ok] - mu[ok]) / sigma[ok]) - special.ndtr((-s[ok] - mu[ok]) / sigma[ok])
    return out


def folded_normal_ppf(p, mu, sigma, iters: int = 80):
    """Quantile of |X|, X ~ N(mu, sigma^2), elementwise, by bisection on :func:`folded_normal_cdf` (80 halvings of the bracket)."""
    mu, sigma = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float))
    lo = np.zeros(mu.shape)
    hi = np.abs(mu) + 12.0 * sigma + 1e-12
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = folded_normal_cdf(mid, mu, sigma) < p
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def los_mixture_quantile(p: float, mu, sigma, visible, rtol: float = 1e-12) -> float:
    """p-quantile of |user range error| pooled over all visible (t, user) pairs with equal weight (a mixture of folded normals).

    ``mu``, ``sigma``, ``visible`` (T, U). Raises if nothing is visible."""
    sel = np.asarray(visible, dtype=bool)
    if not sel.any():
        raise ValueError("no visible (epoch, user) pair")
    m, sg = np.asarray(mu)[sel], np.asarray(sigma)[sel]
    hi = float(np.max(np.abs(m) + 12.0 * sg)) + 1e-9
    g = lambda s: float(np.mean(folded_normal_cdf(s, m, sg))) - p
    return float(optimize.brentq(g, 0.0, hi, xtol=rtol * hi, rtol=4.5e-15, maxiter=200))


def los_epoch_maximum(p: float, mu, sigma, visible) -> np.ndarray:
    """For each epoch the largest over visible users of the p-quantile of |user range error| (NaN where nobody sees the satellite)."""
    q = folded_normal_ppf(p, mu, sigma)
    q = np.where(np.asarray(visible, dtype=bool), q, -np.inf)
    out = q.max(axis=1)
    return np.where(np.isfinite(out), out, np.nan)
