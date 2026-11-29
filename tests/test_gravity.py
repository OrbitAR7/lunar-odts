"""Tests for lunar_odts.gravity: field loading, spherical-harmonic acceleration and gradient.

Implementation A (production, Cartesian normalised V-W recursion) is checked against
implementation B (tests/sh_reference.py, spherical Legendre functions), against lunarnav's
unnormalised degree-3 Cunningham recursion, against closed forms and by symmetry/linearity.
"""

import math

import numpy as np
import pytest
from scipy.special import lpmv

import sh_reference as B
from lunar_odts import constants as K
from lunar_odts import gravity as G


def _random_points(n, rng, r_lo=1750.0, r_hi=20000.0):
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return u * rng.uniform(r_lo, r_hi, size=(n, 1))


def test_field_load(field100):
    f = field100
    assert f.n_max == 100 and f.gm == K.GRGM1200A_GM_KM3_S2 and f.r_ref == K.GRGM1200A_R_REF_KM
    assert f.cbar.shape == (101, 101)
    assert f.cbar[0, 0] == 1.0 and f.cbar[1, 0] == 0.0 and f.sbar[2, 0] == 0.0
    assert f.cbar[2, 0] == -9.0884339347424299e-05
    assert f.cbar[2, 2] == 3.4673096470696298e-05 and f.sbar[3, 1] == 5.4545456359614202e-06
    assert f.sigma_c[2, 0] == 7.9734541185906691e-12
    assert f.cbar[100, 100] == -6.1254129026697299e-09
    assert np.all(np.triu(f.cbar, 1) == 0)          # nothing above the diagonal m > n


def test_load_truncated_and_errors(field100):
    f20 = G.GravityField.load(20)
    assert f20.cbar.shape == (21, 21)
    assert np.array_equal(f20.cbar, field100.truncated(20).cbar)
    assert np.array_equal(f20.sigma_s, field100.truncated(20).sigma_s)
    with pytest.raises(ValueError):
        G.GravityField.load(101)
    with pytest.raises(ValueError):
        field100.truncated(101)


def test_normalisation_matches_lunarnav():
    from lunarnav import constants as LC

    for n in range(0, 12):
        for m in range(0, n + 1):
            assert G.normalisation(n, m) == pytest.approx(LC.normalisation(n, m), rel=1e-14)


def test_legendre_reference_against_scipy():
    # Implementation B's own Legendre functions against scipy (Condon-Shortley phase removed).
    phi = 0.7
    P, dP, d2P = B.legendre(30, phi)
    x = math.sin(phi)
    for n in range(0, 31):
        for m in range(0, n + 1):
            ref = (-1) ** m * G.normalisation(n, m) * lpmv(m, n, x)
            assert P[n, m] == pytest.approx(ref, rel=1e-10, abs=1e-12)
    # derivative and second derivative by central differences of B itself
    h = 1e-4
    Pp, _, _ = B.legendre(30, phi + h)
    Pm, _, _ = B.legendre(30, phi - h)
    P0 = P
    assert np.max(np.abs((Pp - Pm) / (2 * h) - dP)) < 2e-6 * np.max(np.abs(dP))
    assert np.max(np.abs((Pp - 2 * P0 + Pm) / h**2 - d2P)) < 1e-5 * np.max(np.abs(d2P))


def test_a_vs_b_degree_50(field100, capsys):
    """A vs B, 1000 random points, degree 50.

    Tolerances: full acceleration 1e-12, non-central part 1e-10, gradient (Frobenius)
    1e-10, all relative. Both implementations are accurate to a few 1e-15 (measured), so the
    tolerances leave a factor of at least 100.
    """
    f = field100.truncated(50)
    rng = np.random.default_rng(20261127)
    worst = np.zeros(3)
    for rv in _random_points(1000, rng):
        a, Ga = G.harmonic_acceleration(rv, f.cbar, f.sbar, f.gm, f.r_ref, 50, gradient=True)
        b, Gb = B.acceleration_gradient(rv, f.cbar, f.sbar, f.gm, f.r_ref, 50)
        da = G.harmonic_acceleration(rv, f.cbar, f.sbar, f.gm, f.r_ref, 50, central=False)
        db = B.acceleration_gradient(rv, f.cbar, f.sbar, f.gm, f.r_ref, 50, central=False, gradient=False)
        worst[0] = max(worst[0], np.linalg.norm(a - b) / np.linalg.norm(a))
        worst[1] = max(worst[1], np.linalg.norm(da - db) / np.linalg.norm(da))
        worst[2] = max(worst[2], np.linalg.norm(Ga - Gb) / np.linalg.norm(Ga))
    with capsys.disabled():
        print(f"\nA vs B (1000 points, degree 50): acc {worst[0]:.2e}, non-central {worst[1]:.2e}, "
              f"gradient {worst[2]:.2e}")
    assert worst[0] <= 1e-12
    assert worst[1] <= 1e-10
    assert worst[2] <= 1e-10


def test_matches_lunarnav_degree_3(field100):
    """Degree 3 against lunarnav's unnormalised recursion, 1e-13."""
    from lunarnav import constants as LC
    from lunarnav.gravity import harmonic_acceleration as lunarnav_acc

    f = field100.truncated(3)
    cnm = np.zeros((4, 4))
    snm = np.zeros((4, 4))
    for n in range(4):
        for m in range(n + 1):
            k = LC.normalisation(n, m)
            cnm[n, m], snm[n, m] = k * f.cbar[n, m], k * f.sbar[n, m]
    rng = np.random.default_rng(5)
    worst = 0.0
    for rv in _random_points(200, rng):
        ours = G.harmonic_acceleration(rv, f.cbar, f.sbar, f.gm, f.r_ref, 3)
        theirs = lunarnav_acc(rv, cnm, snm, f.gm, f.r_ref)
        worst = max(worst, np.linalg.norm(ours - theirs) / np.linalg.norm(theirs))
    assert worst <= 1e-13


def test_zonal_closed_form():
    # Only Cbar_20: on the polar axis P20 = 1, in the equatorial plane P20 = -1/2, and the
    # gradient of U = GM/r + GM R^2 C20 P20/r^3 is radial on both axes (axial symmetry).
    gm, R, c20 = 4902.8001224453, 1738.0, -9.0884339347424299e-05
    cb = np.zeros((3, 3))
    sb = np.zeros((3, 3))
    cb[0, 0] = 1.0
    cb[2, 0] = c20
    C20 = math.sqrt(5.0) * c20
    for r in (1800.0, 3000.0, 12000.0):
        az = G.harmonic_acceleration([0.0, 0.0, r], cb, sb, gm, R)
        ref_z = -gm / r**2 - 3 * gm * R**2 * C20 / r**4
        assert az[2] == pytest.approx(ref_z, rel=1e-14)
        assert abs(az[0]) < 1e-17 and abs(az[1]) < 1e-17
        ax = G.harmonic_acceleration([r, 0.0, 0.0], cb, sb, gm, R)
        ref_x = -gm / r**2 + 1.5 * gm * R**2 * C20 / r**4
        assert ax[0] == pytest.approx(ref_x, rel=1e-14)
        assert abs(ax[1]) < 1e-17 and abs(ax[2]) < 1e-17


def test_point_mass_only():
    cb = np.zeros((4, 4))
    cb[0, 0] = 1.0
    r = np.array([1000.0, -2000.0, 1500.0])
    a, Gr = G.harmonic_acceleration(r, cb, np.zeros((4, 4)), 4902.8, 1738.0, 3, gradient=True)
    rn = np.linalg.norm(r)
    assert np.allclose(a, -4902.8 * r / rn**3, rtol=1e-14, atol=0)
    assert np.allclose(Gr, 4902.8 * (3 * np.outer(r, r) / rn**2 - np.eye(3)) / rn**3, rtol=1e-13)
    # the non-central part of a pure point mass is zero
    z = G.harmonic_acceleration(r, cb, np.zeros((4, 4)), 4902.8, 1738.0, 3, central=False)
    assert np.all(z == 0.0)


def test_gradient_laplace_and_finite_difference(field100):
    f = field100.truncated(50)
    rng = np.random.default_rng(11)
    worst_lap = worst_fd = 0.0
    h = 0.5     # km; 4th-order central difference, truncation (h/L)^4 with L ~ 200 km is ~4e-11
    for rv in _random_points(40, rng, 1800.0, 4000.0):
        a, Gr = G.harmonic_acceleration(rv, f.cbar, f.sbar, f.gm, f.r_ref, 50, gradient=True)
        assert np.allclose(Gr, Gr.T, rtol=0, atol=0)
        worst_lap = max(worst_lap, abs(np.trace(Gr)) / np.linalg.norm(Gr))
        Gfd = np.empty((3, 3))
        for k in range(3):
            d = np.zeros(3)
            d[k] = h

            def acc(x):
                return G.harmonic_acceleration(x, f.cbar, f.sbar, f.gm, f.r_ref, 50)

            Gfd[:, k] = (8 * (acc(rv + d) - acc(rv - d)) - (acc(rv + 2 * d) - acc(rv - 2 * d))) / (12 * h)
        worst_fd = max(worst_fd, np.linalg.norm(Gr - Gfd) / np.linalg.norm(Gr))
    assert worst_lap < 1e-12      # Laplace's equation: the trace of the gradient vanishes
    assert worst_fd < 1e-9


@pytest.mark.parametrize("kind,n,m", [("C", 0, 0), ("C", 2, 0), ("C", 2, 2), ("S", 3, 1), ("C", 3, 3), ("S", 8, 5),
                                      ("C", 20, 0), ("C", 20, 7), ("S", 20, 20), ("S", 50, 3), ("C", 50, 50)])
def test_coefficient_partials(field100, kind, n, m):
    """d a / d Cbar_nm and d Sbar_nm against implementation B with a single unit coefficient."""
    f = field100.truncated(50)
    rng = np.random.default_rng(100 + n + m)
    rn = 1800.0 if n >= 20 else 2500.0
    for rv in _random_points(5, rng, rn, rn + 600.0):
        part = G.coefficient_partials(rv, [(kind, n, m)], f.gm, f.r_ref)[:, 0]
        cb = np.zeros((51, 51))
        sb = np.zeros((51, 51))
        (cb if kind == "C" else sb)[n, m] = 1.0
        ref = B.acceleration_gradient(rv, cb, sb, f.gm, f.r_ref, 50, central=True, gradient=False)
        assert np.allclose(part, ref, rtol=1e-11, atol=1e-14 * np.linalg.norm(ref))


def test_coefficient_partials_edge_cases():
    assert G.coefficient_partials([2000.0, 0.0, 0.0], [], 4902.8, 1738.0).shape == (3, 0)
    # S_n0 does not exist: zero partial
    p = G.coefficient_partials([2000.0, 500.0, 300.0], [("S", 4, 0)], 4902.8, 1738.0)
    assert np.all(p == 0.0)
    with pytest.raises(ValueError):
        G.coefficient_partials([2000.0, 0.0, 0.0], [("X", 2, 0)], 4902.8, 1738.0)
    with pytest.raises(ValueError):
        G.coefficient_partials([2000.0, 0.0, 0.0], [("C", 2, 3)], 4902.8, 1738.0)


def test_linearity_sum_of_partials(field100):
    """Sum over n >= 1 of Cbar dA/dCbar + Sbar dA/dSbar equals the non-central acceleration, 1e-12."""
    N = 20
    f = field100.truncated(N)
    coeffs = [(k, n, m) for n in range(1, N + 1) for m in range(n + 1) for k in "CS" if not (k == "S" and m == 0)]
    vals = np.array([(f.cbar if k == "C" else f.sbar)[n, m] for k, n, m in coeffs])
    rng = np.random.default_rng(7)
    worst = 0.0
    for rv in _random_points(8, rng, 1800.0, 15000.0):
        P = G.coefficient_partials(rv, coeffs, f.gm, f.r_ref)
        non_central = G.harmonic_acceleration(rv, f.cbar, f.sbar, f.gm, f.r_ref, N, central=False)
        worst = max(worst, np.linalg.norm(P @ vals - non_central) / np.linalg.norm(non_central))
    assert worst <= 1e-12


def test_degree_spectrum_against_sphere_average(field100):
    """a_n,rms from the formula equals the quadrature mean of |a_n|^2 over the sphere."""
    f = field100.truncated(12)
    r = 2600.0
    spec = G.degree_spectrum(f, r)
    assert spec[0] == pytest.approx(f.gm / r**2, rel=1e-15)
    # Gauss-Legendre in sin(phi) (40 nodes) and 90 equispaced longitudes integrate |a_n|^2 exactly.
    xs, ws = np.polynomial.legendre.leggauss(40)
    lam = 2 * np.pi * np.arange(90) / 90
    for n in (2, 5, 12):
        cb = np.zeros_like(f.cbar)
        sb = np.zeros_like(f.sbar)
        cb[n], sb[n] = f.cbar[n], f.sbar[n]
        acc = 0.0
        for x, w in zip(xs, ws):
            c = math.sqrt(1 - x * x)
            for lm in lam:
                v = np.array([r * c * math.cos(lm), r * c * math.sin(lm), r * x])
                a = G.harmonic_acceleration(v, cb, sb, f.gm, f.r_ref, 12, central=False)
                acc += w * (a @ a) / (2 * len(lam))
        assert math.sqrt(acc) == pytest.approx(spec[n], rel=1e-10)
    # the real field decays with degree
    full = G.degree_spectrum(field100, r)
    assert full[40] < full[20] < full[10]


def test_recursion_is_finite_at_high_degree(field100):
    a = G.harmonic_acceleration([0.0, 0.0, 1740.0], field100.cbar, field100.sbar, field100.gm, field100.r_ref, 100)
    assert np.all(np.isfinite(a)) and a[2] < 0


def _coefficient_partials_loop(r_bf, coeffs, gm, r_ref):
    # Per-coefficient reference form (the original implementation): one _dz call per coefficient.
    nmax = max(n for _, n, _ in coeffs)
    t = G._tables(nmax)
    Z = G._recursion(np.asarray(r_bf, dtype=float), r_ref, t)
    out = np.zeros((3, len(coeffs)))
    for j, (kind, n, m) in enumerate(coeffs):
        if kind == "S" and m == 0:
            continue
        d = G._dz(Z, n, m, t)
        out[:, j] = (d.real if kind == "C" else d.imag) * (gm / r_ref**2) * t.N[n, m]
    return out


def test_coefficient_partials_vectorised_equals_per_coefficient_form():
    # Bit-identical to the per-coefficient form, for a degree 2-30 set including S with m = 0 (zero partial).
    coeffs = [(k, n, m) for n in range(2, 31) for m in range(n + 1) for k in ("C", "S")]
    rng = np.random.default_rng(4)
    for _ in range(40):
        r = rng.standard_normal(3)
        r *= rng.uniform(1750.0, 20000.0) / np.linalg.norm(r)
        got = G.coefficient_partials(r, coeffs, 4902.8, 1738.0)
        assert np.array_equal(got, _coefficient_partials_loop(r, coeffs, 4902.8, 1738.0))
    assert np.all(got[:, [j for j, c in enumerate(coeffs) if c[0] == "S" and c[2] == 0]] == 0.0)
    for bad in [("X", 2, 0), ("C", 2, 3), ("S", 3, -1)]:
        with pytest.raises(ValueError):
            G.coefficient_partials(np.array([2000.0, 0.0, 0.0]), [bad], 4902.8, 1738.0)
