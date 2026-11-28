"""SISE: closed forms, the exact (Imhof) distribution against closed forms and sampling, the time-mixture percentile against an
analytic mixture, the line-of-sight geometry and the sqrt(2) bound."""

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

from lunar_odts import sise as S
from lunar_odts import constants as K

R_MOON = K.MOON_MEAN_RADIUS_KM


# ---------------------------------------------------------------------------------------------
# 4. closed forms
# ---------------------------------------------------------------------------------------------
def test_deterministic_sise_closed_forms():
    assert S.sise([10.0, 0.0, 0.0], 0.0) == 10.0
    assert abs(S.sise([0.0, 0.0, 0.0], 1e-8) - 2.99792458) < 1e-14
    assert abs(S.sise([10.0, 0.0, 0.0], 1e-8) - np.sqrt(100.0 + 2.99792458**2)) < 1e-13
    # vectorised, any axis
    assert np.allclose(S.sise(np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 12.0]]), [0.0, 0.0]), [5.0, 12.0])


def test_line_of_sight_of_a_pure_radial_error_is_10_m_times_cosine():
    """Satellite at (Rs, 0, 0) in MCI with a pure radial error of 10 m: the user range error at each user is 10 m times
    a_hat . r_hat, with a_hat . r_hat = (Rs - R cos phi)/d (law of cosines, independent of the code), d the user-satellite distance."""
    Rs = 9000.0
    phis = np.radians([0.0, 20.0, 45.0, 70.0, 100.0])
    users = R_MOON * np.stack([np.cos(phis), np.sin(phis), np.zeros(5)], axis=1)[None]          # (1, 5, 3)
    a_hat, elev, vis = S.los_geometry(np.array([[Rs, 0.0, 0.0]]), users)
    mean = np.array([[10.0, 0.0, 0.0, 0.0]])
    mu, sg = S.los_distribution(a_hat, np.zeros((1, 4, 4)), mean)
    d = np.sqrt(R_MOON**2 + Rs**2 - 2.0 * R_MOON * Rs * np.cos(phis))
    assert np.allclose(mu[0], 10.0 * (Rs - R_MOON * np.cos(phis)) / d, rtol=1e-14, atol=0.0)
    assert np.all(sg == 0.0)
    # the user at phi = 0 sees the satellite at the zenith, the one at 100 degrees is below the horizon
    assert abs(elev[0, 0] - 90.0) < 1e-12 and vis[0, 0] and not vis[0, 4]
    # a pure clock error enters with the sign -c dt: mean (0, 0, 0, 3 m) gives -3 for every user
    mu2, _ = S.los_distribution(a_hat, np.zeros((1, 4, 4)), np.array([[0.0, 0.0, 0.0, 3.0]]))
    assert np.allclose(mu2, -3.0, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("sigma", [1.0, 7.5])
def test_central_chi_percentile(sigma):
    """P4 = sigma^2 I_4, zero mean: the 95th percentile is sigma sqrt(chi2_{4, 0.95}) = 3.0802 sigma to 1e-8 relative."""
    want = sigma * np.sqrt(stats.chi2.ppf(0.95, 4))
    assert abs(want / sigma - 3.0802) < 5e-5
    got = S.mixture_quantile(0.95, np.eye(4)[None] * sigma**2, np.zeros((1, 4)))
    assert abs(got / want - 1.0) < 1e-8, got / want - 1.0


@pytest.mark.parametrize("mu", [0.5, 2.0, 6.0])
def test_non_central_chi_percentile(mu):
    """Mean of length mu along one axis: sigma sqrt(ncx2_{4, mu^2/sigma^2, 0.95}) to 1e-8 relative."""
    sigma = 2.0
    want = sigma * np.sqrt(stats.ncx2.ppf(0.95, 4, (mu / sigma) ** 2))
    got = S.mixture_quantile(0.95, np.eye(4)[None] * sigma**2, np.array([[0.0, mu, 0.0, 0.0]]))
    assert abs(got / want - 1.0) < 1e-8, got / want - 1.0


def test_imhof_quad_and_gauss_legendre_agree_and_against_ncx2():
    P, mean = np.eye(4) * 9.0, np.array([2.0, 0.0, 0.0, 0.0])
    x = 9.0
    a = S.sise_cdf(x, P, mean, "quad")
    b = S.sise_cdf(x, P, mean, "gl")
    ref = stats.ncx2.cdf(x**2 / 9.0, 4, 4.0 / 9.0)
    assert abs(a - ref) < 1e-11 and abs(b - ref) < 1e-11 and abs(a - b) < 1e-11


def test_imhof_against_sampling_anisotropic():
    """Random anisotropic P4 (condition number ~100, seed 3100) and mean: the exact CDF against the sampling estimator
    (K = 1e6, seed 3001) at 5 points spread over the distribution: within 4 standard errors."""
    rng = np.random.default_rng(3100)
    A = rng.standard_normal((4, 4))
    P = A @ A.T + 0.05 * np.eye(4)
    P *= 25.0 / np.trace(P) * 4          # metres^2
    mean = np.array([3.0, -2.0, 1.0, 4.0])
    probe = S.sise_samples(P, mean, 200_000, 1)
    pts = np.quantile(probe, [0.05, 0.3, 0.5, 0.8, 0.97])
    exact = S.sise_cdf(pts, P, mean, "gl")
    est, se = S.sise_cdf_sampled(pts, P, mean, 1_000_000, 3001)
    z = np.abs(exact - est) / se
    print("\nImhof vs sampling: z =", np.array2string(z, precision=2))
    assert np.all(z < 4.0)
    assert np.max(np.abs(S.sise_cdf(pts, P, mean, "quad") - exact)) < 1e-10


def test_singular_covariance_deterministic_direction_and_zero_covariance():
    """A zero eigenvalue (deterministic direction) shifts x by m^2; zero covariance gives the step at |mean|."""
    P = np.diag([4.0, 4.0, 0.0, 0.0])
    mean = np.array([0.0, 0.0, 3.0, 0.0])
    s = 5.0
    # |eps + mean|^2 = |eps_xy|^2 + 9 <= 25  <=>  |eps_xy|^2 <= 16  (chi-square 2 with sigma 2: 1 - exp(-16/8))
    assert abs(S.sise_cdf(s, P, mean, "gl") - (1.0 - np.exp(-2.0))) < 1e-11
    assert S.sise_cdf(2.9, np.zeros((4, 4)), mean) == 0.0 and S.sise_cdf(3.1, np.zeros((4, 4)), mean) == 1.0
    with pytest.raises(ValueError, match="positive semi-definite"):
        S.sise_cdf(1.0, np.diag([1.0, -1.0, 1.0, 1.0]), np.zeros(4))


# ---------------------------------------------------------------------------------------------
# 5. mixture percentile
# ---------------------------------------------------------------------------------------------
def rayleigh_mixture_cdf(s, sigma0):
    """F(s) = 1 - int_0^1 exp(-s^2/(2 sigma0^2 (1 + w)^2)) dw, closed form.

    With b = s^2/(2 sigma0^2): int_1^2 exp(-b/y^2) dy. d/dy [y exp(-b/y^2)] = exp(-b/y^2) (1 + 2b/y^2), and
    int y^-2 exp(-b/y^2) dy = -(sqrt(pi)/(2 sqrt(b))) erf(sqrt(b)/y) (substitute w = sqrt(b)/y), so
    int exp(-b/y^2) dy = y exp(-b/y^2) + sqrt(pi b) erf(sqrt(b)/y) and, between 1 and 2,
    G(b) = 2 exp(-b/4) - exp(-b) + sqrt(pi b) [erf(sqrt(b)/2) - erf(sqrt(b))],   F = 1 - G.
    (For sigma(t) linear in t the antiderivative is the error function; an exponential integral would appear for sigma^2 linear in t.)"""
    b = s * s / (2.0 * sigma0**2)
    G = 2.0 * np.exp(-b / 4.0) - np.exp(-b) + np.sqrt(np.pi * b) * (special.erf(np.sqrt(b) / 2.0) - special.erf(np.sqrt(b)))
    return 1.0 - G


def test_rayleigh_closed_form_matches_its_defining_integral():
    for s in (0.5, 2.0, 6.0):
        num = 1.0 - integrate.quad(lambda w: np.exp(-s**2 / (2.0 * (1.0 + w) ** 2)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)[0]
        assert abs(rayleigh_mixture_cdf(s, 1.0) - num) < 1e-12


def test_rayleigh_time_mixture_percentile():
    """2-D isotropic errors, sigma(t) = sigma0 (1 + t/W), zero mean: F(s) = (1/W) int_0^W [1 - exp(-s^2/(2 sigma(t)^2))] dt has the
    closed form above. The mixture is evaluated with 40 Gauss-Legendre epochs in t (weights = the quadrature weights; the
    integrand is analytic in t, so the quadrature error is far below 1e-12) and the 95th percentile must equal the root of the
    closed form to 1e-8 relative."""
    sigma0, W = 3.0, 86400.0
    x, w = np.polynomial.legendre.leggauss(40)
    t = 0.5 * W * (x + 1.0)
    sig = sigma0 * (1.0 + t / W)
    P_t = (sig**2)[:, None, None] * np.eye(2)[None]
    want = optimize.brentq(lambda s: rayleigh_mixture_cdf(s, sigma0) - 0.95, 0.1, 100.0, xtol=1e-14, rtol=4.5e-15)
    got = S.mixture_quantile(0.95, P_t, np.zeros((40, 2)), weights=w)
    assert abs(got / want - 1.0) < 1e-8, got / want - 1.0
    # and the central mixture cdf itself
    assert abs(S.mixture_cdf(want, P_t, np.zeros((40, 2)), w) - 0.95) < 1e-9


def test_two_epoch_mixture_by_hand():
    """Two equal-weight epochs, 2-D Rayleigh with sigma 1 and 2: F = 1 - (exp(-s^2/2) + exp(-s^2/8))/2 = 0.95, i.e. with
    x = exp(-s^2/8): x^4 + x = 0.1 (hand derivation); the positive real root of the polynomial gives s = sqrt(-8 ln x)."""
    roots = np.roots([1.0, 0.0, 0.0, 1.0, -0.1])
    x = [r.real for r in roots if abs(r.imag) < 1e-12 and 0.0 < r.real < 1.0]
    assert len(x) == 1
    want = np.sqrt(-8.0 * np.log(x[0]))
    P_t = np.array([np.eye(2) * 1.0, np.eye(2) * 4.0])
    got = S.mixture_quantile(0.95, P_t, np.zeros((2, 2)))
    assert abs(got / want - 1.0) < 1e-8
    # unequal weights: 0.25 and 0.75
    x2 = optimize.brentq(lambda y: 0.25 * y**4 + 0.75 * y - 0.05, 0.0, 1.0)
    got2 = S.mixture_quantile(0.95, P_t, np.zeros((2, 2)), weights=[0.25, 0.75])
    assert abs(got2 / np.sqrt(-8.0 * np.log(x2)) - 1.0) < 1e-8


def test_mixture_quantile_against_sampling():
    """Three epochs with different covariances and means, 4-D: exact mixture 95th percentile against the pooled sampling estimator
    (20 000 draws per epoch, seed 3002), within 4 standard errors."""
    rng = np.random.default_rng(3200)
    Ps, ms = [], []
    for k in range(3):
        A = rng.standard_normal((4, 4))
        Ps.append((A @ A.T + 0.1 * np.eye(4)) * (k + 1.0))
        ms.append(rng.standard_normal(4) * 2.0)
    q = S.mixture_quantile(0.95, np.array(Ps), np.array(ms))
    qs, se = S.mixture_quantile_sampled(0.95, np.array(Ps), np.array(ms), None, 20000, 3002)
    assert abs(q - qs) < 4.0 * se, (q, qs, se)


# ---------------------------------------------------------------------------------------------
# 6. sqrt(2) bound and the user-level statements
# ---------------------------------------------------------------------------------------------
def test_sqrt2_bound_attained_and_never_exceeded():
    a_hat = np.array([0.6, 0.0, 0.8])
    dr = 7.0 * a_hat                                     # delta r along a_hat
    c_dt = -7.0                                          # c delta t = -|delta r|
    los = a_hat @ dr - c_dt
    norm = S.sise(dr, c_dt / S.C_M_S)
    assert abs(los / norm - np.sqrt(2.0)) < 1e-14
    rng = np.random.default_rng(3300)
    worst = 0.0
    for _ in range(20000):
        u = rng.standard_normal(3)
        u /= np.linalg.norm(u)
        d = rng.standard_normal(3) * 10.0 ** rng.uniform(-2, 2)
        q = rng.standard_normal() * 10.0 ** rng.uniform(-2, 2)
        e = u @ d - q
        n = np.sqrt(d @ d + q * q)
        worst = max(worst, abs(e) / n)
        # exact condition for |e| <= SISE: 2 p q >= -|d_perp|^2
        p = u @ d
        dperp2 = d @ d - p * p
        cond = 2.0 * p * q >= -dperp2
        if abs(2.0 * p * q + dperp2) > 1e-9 * (d @ d + q * q):
            assert (abs(e) <= n) == cond
        if p * q >= 0.0 or q == 0.0:
            assert abs(e) <= n * (1.0 + 1e-14)
    assert worst <= np.sqrt(2.0) * (1.0 + 1e-14)


def test_folded_normal_functions_against_scipy():
    mu, sg = np.array([0.0, 1.5, -3.0]), np.array([1.0, 2.0, 0.5])
    for s in (0.3, 2.0, 7.0):
        assert np.allclose(S.folded_normal_cdf(s, mu, sg), stats.foldnorm.cdf(s, np.abs(mu) / sg, scale=sg), atol=1e-14)
    ppf = S.folded_normal_ppf(0.95, mu, sg)
    assert np.allclose(ppf, stats.foldnorm.ppf(0.95, np.abs(mu) / sg, scale=sg), rtol=1e-10)
    # pooled quantile of a single pair equals its own quantile
    q = S.los_mixture_quantile(0.95, mu[None, :1], sg[None, :1], np.ones((1, 1), bool))
    assert abs(q - ppf[0]) < 1e-9
    with pytest.raises(ValueError, match="no visible"):
        S.los_mixture_quantile(0.95, mu[None], sg[None], np.zeros((1, 3), bool))


def test_user_lattices():
    g = S.fibonacci_sphere(500)
    assert np.allclose(np.linalg.norm(g, axis=1), 1.0, atol=1e-14)
    assert np.linalg.norm(g.mean(axis=0)) < 5e-3            # near-uniform: mean vector ~ 0
    c = S.south_polar_cap(100)
    assert np.all(np.degrees(np.arcsin(c[:, 2])) <= -80.0) and np.all(np.degrees(np.arcsin(c[:, 2])) >= -90.0)


def test_ill_conditioned_covariance_quantile_against_sampling():
    """Eigenvalues spanning 1e10 (as when a clock term and an along-track direction sit beside well-determined ones): the exact 95th
    percentile against the sampling estimator (2e6 draws, seed 3002), within 4 standard errors, in under a few seconds."""
    rng = np.random.default_rng(3400)
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    P = Q @ np.diag([1e4, 1.0, 1e-2, 1e-6]) @ Q.T
    mean = np.array([3.0, -2.0, 1.0, 0.5])
    q = S.mixture_quantile(0.95, P[None], mean[None])
    qs, se = S.mixture_quantile_sampled(0.95, P[None], mean[None], None, 2_000_000, 3002)
    assert abs(q - qs) < 4.0 * se, (q, qs, se)
