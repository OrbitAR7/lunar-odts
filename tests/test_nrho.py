"""Tests of the CR3BP near-rectilinear halo orbit module."""

import numpy as np
import pytest

from lunar_odts import nrho as N

C = N.NRHO_92_CATALOG
GUESS = np.array([C["x"], 0.0, C["z"], 0.0, C["vy"], 0.0])


@pytest.fixture(scope="module")
def orbit():
    return N.correct_halo(GUESS)


def test_catalog_jacobi_value():
    """Our Jacobi constant of the catalogue initial condition equals the catalogue's value (same convention)."""
    assert abs(float(N.jacobi_constant(GUESS)) - C["jacobi"]) < 1e-12


def test_jacobi_conserved_over_two_periods(orbit):
    t = np.linspace(0.0, 2.0 * orbit.period, 400)
    sol = N.propagate_cr3bp(orbit.state0, t)
    j = N.jacobi_constant(sol.y.T)
    assert np.max(np.abs(j - orbit.jacobi)) < 1e-10


def test_periodicity(orbit):
    assert orbit.closure < 1e-10


def test_correction_recovers_catalogue_from_perturbed_start():
    """A start perturbed by 1e-3 in x and vy converges to the catalogue orbit (z0 fixed): same period and Jacobi."""
    o = N.correct_halo(GUESS + np.array([1e-3, 0.0, 0.0, 0.0, 1e-3, 0.0]))
    assert abs(o.period - C["period"]) < 1e-9
    assert abs(o.jacobi - C["jacobi"]) < 1e-9
    assert o.closure < 1e-10


def test_period_vs_published(orbit):
    """Period against the catalogue (1e-9 relative) and against the 9:2 resonance, 2/9 of the synodic month, which is
    1.50915 in units of 1/n (n the sidereal rate): within 0.05 %."""
    assert abs(orbit.period / C["period"] - 1.0) < 1e-9
    assert abs(N.resonant_period() - 1.50915) < 1e-5
    assert abs(orbit.period / N.resonant_period() - 1.0) < 5e-4


def test_stability_index_vs_catalogue(orbit):
    assert abs(N.stability_index(orbit.monodromy) - C["stability"]) < 1e-8


def test_perilune_apolune_sizes(orbit):
    """Whitley et al. (AAS 18-406): 9:2 NRHO perilune radius about 3250 km, apolune about 71 000 km (we get 3222 km
    with L* = 384400 km, 3266 km with the catalogue's unit; apolune 72 100 km)."""
    rp, ra = N.perilune_apolune(orbit.state0, orbit.period)
    assert 3150.0 < rp * 384400.0 < 3350.0
    assert 3150.0 < rp * N.LUNIT_KM < 3350.0
    assert 7.0e4 < ra * N.LUNIT_KM < 7.3e4


def test_stm_vs_finite_difference():
    s0 = GUESS + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    sol = N.propagate_cr3bp(s0, [0.7], stm=True)
    Phi = sol.y[6:, -1].reshape(6, 6)
    h = 1e-7
    for j in range(6):
        dp = np.zeros(6)
        dp[j] = h
        a = N.propagate_cr3bp(s0 + dp, [0.7]).y[:, -1]
        b = N.propagate_cr3bp(s0 - dp, [0.7]).y[:, -1]
        assert np.max(np.abs((a - b) / (2 * h) - Phi[:, j])) < 1e-6


def test_mci_mapping_circular_geometry():
    """Moon on a circular orbit about the Earth: the Moon-centred state of a point at rest in the rotating frame has
    velocity omega x r, and the instantaneous L and n are those of the circle."""
    L, n = 384400.0, 2.66e-6
    # Earth relative to Moon: Moon at (L, 0, 0) from the Earth moving (0, nL, 0)
    r_e = np.array([-L, 0.0, 0.0])
    v_e = np.array([0.0, -n * L, 0.0])
    mu = N.MU_EARTH_MOON
    s = np.array([1.0 - mu + 0.01, 0.002, -0.003, 0.0, 0.0, 0.0])
    out = N.cr3bp_to_mci(s, r_e, v_e)
    pos = L * np.array([0.01, 0.002, -0.003])
    assert np.allclose(out[:3], pos, rtol=1e-14)
    assert np.allclose(out[3:], n * np.cross([0, 0, 1.0], pos), rtol=1e-14)
    # rotating-frame velocity maps through the frame axes
    s2 = np.array([1.0 - mu, 0.0, 0.0, 0.1, -0.2, 0.3])
    out2 = N.cr3bp_to_mci(s2, r_e, v_e)
    assert np.allclose(out2[3:], n * L * np.array([0.1, -0.2, 0.3]), rtol=1e-14)


def test_mci_mapping_rotated_geometry_preserves_norms():
    """A rotated Earth-Moon geometry rotates the MCI state without changing its lengths."""
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    L, n = 384400.0, 2.66e-6
    r_e = np.array([-L, 0.0, 0.0])
    v_e = np.array([0.0, -n * L, 0.0])
    s = GUESS
    a = N.cr3bp_to_mci(s, r_e, v_e)
    b = N.cr3bp_to_mci(s, Q @ r_e, Q @ v_e)
    assert np.allclose(b[:3], Q @ a[:3], rtol=1e-12, atol=1e-9)
    assert np.allclose(b[3:], Q @ a[3:], rtol=1e-12, atol=1e-12)
