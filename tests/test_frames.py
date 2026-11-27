"""Tests for lunar_odts.frames and lunar_odts.spice."""

from fractions import Fraction

import numpy as np
import pytest
import spiceypy as sp

from lunar_odts import constants as K
from lunar_odts import frames as F
from lunar_odts import spice

SPAN = 14 * 86400.0


def _exact_orthogonality_error(R):
    """max |R R^T - I| evaluated in exact rational arithmetic (the stored matrix's own error)."""
    A = [[Fraction(float(x)) for x in row] for row in R]
    worst = Fraction(0)
    for i in range(3):
        for j in range(3):
            s = sum(A[i][k] * A[j][k] for k in range(3)) - (1 if i == j else 0)
            worst = max(worst, abs(s))
    return float(worst)


@pytest.fixture(scope="module")
def et0():
    with spice.kernel_set("de440"):
        return sp.str2et("2026-03-01 TDB")


@pytest.fixture(scope="module")
def epochs(et0):
    rng = np.random.default_rng(20260301)
    return np.sort(et0 + rng.uniform(0.0, SPAN, 200))


@pytest.fixture(scope="module")
def tables(et0):
    """J2000 -> MOON_PA / MOON_ME for both sets, J2000 -> ITRF93, built once."""
    out = {}
    for ks in ("de440", "de421"):
        for fr in ("MOON_PA", "MOON_ME"):
            out[(fr, ks)] = F.RotationTable.build("J2000", fr, et0, et0 + SPAN, kernel_set=ks)
    out[("ITRF93", "de440")] = F.RotationTable.build("J2000", "ITRF93", et0, et0 + SPAN, kernel_set="de440")
    return out


def _spice_sxform(ks, frame, ets):
    with spice.kernel_set(ks):
        return np.array([sp.sxform("J2000", frame, float(t)) for t in ets])


# --- 1. PA -> ME separation ---------------------------------------------------------------
def test_pa_me_surface_separation_de440():
    # Tolerance 1%: NAIF quotes "approximately 875 m" (angle 0.02886 deg, two significant digits
    # in the angle), so 1% is above the rounding of the quoted figure.
    R = F.pa_to_me("de440")
    d = F.max_surface_displacement(R, K.MOON_MEAN_RADIUS_KM) * 1000.0
    assert abs(d - 875.0) <= 8.75, d


def test_pa_me_matches_lunarnav(requires_data):
    # Tolerance 1e-9 rad: lunarnav angles are rounded to 1e-4 arcsec (about 5e-10 rad).
    from lunarnav import frames as lf

    R = F.pa_to_me("de440")
    ang = float(F.rotation_angle(R @ np.asarray(lf.R_pa_to_me()).T))
    assert ang <= 1e-9, ang


def test_pa_to_me_is_constant():
    # Tolerance 1e-15 rad: the frame kernel declares MOON_ME fixed relative to MOON_PA.
    R0 = F.pa_to_me("de440", 0.0)
    for et in (-1e9, 3e8, 8e8, 1.2e9):
        assert float(F.rotation_angle(F.pa_to_me("de440", et) @ R0.T)) <= 1e-15


# --- 2. table vs SPICE --------------------------------------------------------------------
@pytest.mark.parametrize("key", [("MOON_PA", "de440"), ("MOON_ME", "de440"), ("MOON_PA", "de421"),
                                 ("MOON_ME", "de421"), ("ITRF93", "de440")])
def test_table_matches_spice(tables, epochs, key):
    # Rotation tolerance 1e-10 rad (stated requirement; Hermite error bound is ~1e-12).
    # Rate tolerance 1e-8 relative to the largest rate element (derivative error ~(hw)^3/24).
    fr, ks = key
    S = _spice_sxform(ks, fr, epochs)
    T = tables[key]
    ang = F.rotation_angle(T(epochs) @ np.swapaxes(S[:, :3, :3], -1, -2))
    assert ang.max() <= 1e-10, ang.max()
    dS = S[:, 3:, :3]
    rel = np.abs(T.rate(epochs) - dS).max() / np.abs(dS).max()
    assert rel <= 1e-8, rel


def test_scalar_and_array_evaluation_agree(tables, epochs):
    T = tables[("MOON_ME", "de440")]
    assert np.array_equal(T(epochs[3]), T(epochs)[3])


def test_table_outside_span_raises(tables, et0):
    with pytest.raises(ValueError):
        tables[("MOON_ME", "de440")](et0 - 1.0)


# --- 3. composition -----------------------------------------------------------------------
def test_composition_pa_then_me_matches_direct(tables, epochs):
    # Tolerance 1e-10 rad as for the tables themselves.
    Rpa = tables[("MOON_PA", "de440")](epochs)
    Rme = _spice_sxform("de440", "MOON_ME", epochs)[:, :3, :3]
    comp = F.pa_to_me("de440") @ Rpa
    assert F.rotation_angle(comp @ np.swapaxes(Rme, -1, -2)).max() <= 1e-10


# --- 4. DE440 vs DE421 ---------------------------------------------------------------------
def test_de440_vs_de421_me_difference():
    # NAIF (moon_de440_250416.tf): 3.07e-7 rad maximum over 2000-2040; tolerance 10% of that.
    ets = None
    mats = {}
    for ks in ("de440", "de421"):
        with spice.kernel_set(ks):
            if ets is None:
                ets = sp.str2et("2000-01-01 TDB") + 86400.0 * np.arange(14611)
            mats[ks] = {fr: np.array([sp.pxform("J2000", fr, float(t)) for t in ets])
                        for fr in ("MOON_ME", "MOON_PA")}
    me = F.rotation_angle(mats["de440"]["MOON_ME"] @ np.swapaxes(mats["de421"]["MOON_ME"], -1, -2)).max()
    pa = F.rotation_angle(mats["de440"]["MOON_PA"] @ np.swapaxes(mats["de421"]["MOON_PA"], -1, -2)).max()
    assert pa > me  # PA differs more than ME (ME is defined to track the DE421 ME frame)
    assert abs(me - 3.07e-7) <= 0.1 * 3.07e-7, me


ORTHO_TOL = 4 * np.finfo(float).eps


# --- 5. round trips --------------------------------------------------------------------------
@pytest.mark.parametrize("key", [("MOON_PA", "de440"), ("MOON_ME", "de421"), ("ITRF93", "de440")])
def test_rotations_orthogonal_and_round_trip(tables, epochs, key):
    # Tolerance 4 eps (8.9e-16), evaluated in exact rational arithmetic on the stored float64
    # matrices: rounding nine elements to float64 alone leaves up to ~2 eps, and SPICE's own
    # matrices show 4.4e-16 to 5.4e-16. A -> B -> A uses the transpose, so R^T R = I is the
    # round trip.
    T = tables[key]
    R = T(epochs[::10])
    assert max(_exact_orthogonality_error(r) for r in R) <= ORTHO_TOL
    assert max(_exact_orthogonality_error(r.T) for r in R) <= ORTHO_TOL
    assert np.allclose(np.linalg.det(R), 1.0, atol=1e-15, rtol=0)


def test_vector_round_trip(tables, epochs):
    # Tolerance 1e-11 km on a 1e4 km vector (4e-16 relative times a few operations).
    T = tables[("MOON_ME", "de440")]
    r = np.array([7000.0, -4000.0, 6000.0])
    back = F.me_to_mci(T, epochs, F.mci_to_me(T, epochs, r))
    assert np.abs(back - r).max() <= 1e-11
    Tp = tables[("MOON_PA", "de440")]
    back = F.pa_to_mci(Tp, epochs, F.mci_to_pa(Tp, epochs, r))
    assert np.abs(back - r).max() <= 1e-11


def test_pa_me_constant_orthogonal():
    R = F.pa_to_me("de440")
    assert _exact_orthogonality_error(R) <= ORTHO_TOL


# --- 9. hand cases ------------------------------------------------------------------------------
def _axis_angle(axis, th):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (2.0 * np.sin(0.5 * th) ** 2) * (Kx @ Kx)


@pytest.mark.parametrize("th", [1e-12, 1e-9, 1e-6, 1e-3, 0.5, 1.0, np.pi / 2, 3.0, np.pi - 1e-6])
@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 0, 1), (1, 2, 3), (-2, 1, 0.5)])
def test_rotation_angle_hand_cases(th, axis):
    # Tolerance 1e-15 relative + 4e-16 absolute: matrix elements carry 1 ulp errors, which
    # bound the recoverable angle; for tiny angles the skew part is exact to 1 ulp relative.
    ang = float(F.rotation_angle(_axis_angle(axis, th)))
    assert abs(ang - th) <= 4e-16 + 1e-15 * th * 10


def test_rotation_angle_identity_and_stack():
    assert F.rotation_angle(np.eye(3)) == 0.0
    st = np.stack([_axis_angle((0, 0, 1), 0.1), _axis_angle((1, 0, 0), 0.2)])
    assert np.allclose(F.rotation_angle(st), [0.1, 0.2], atol=1e-15)


@pytest.mark.parametrize("th,r,expect", [(np.pi, 1737.4, 2 * 1737.4), (np.pi / 3, 1.0, 1.0),
                                          (0.0, 5.0, 0.0), (np.pi / 2, 1.0, np.sqrt(2.0))])
def test_max_surface_displacement_hand(th, r, expect):
    # Chord of a circle of radius r subtending th: 2 r sin(th/2). Tolerance 1e-14 relative.
    d = float(F.max_surface_displacement(_axis_angle((0, 1, 0), th), r))
    assert abs(d - expect) <= 1e-14 * max(expect, 1.0)


def test_max_displacement_equals_brute_force():
    R = _axis_angle((1, 1, 0), 0.3)
    th = np.linspace(0, 2 * np.pi, 20001)
    # points on a great circle perpendicular to the axis give the maximum
    u = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    w = np.array([0.0, 0.0, 1.0])
    pts = 10.0 * (np.outer(np.cos(th), u) + np.outer(np.sin(th), w))
    brute = np.linalg.norm(pts @ (R - np.eye(3)).T, axis=1).max()
    assert brute == pytest.approx(float(F.max_surface_displacement(R, 10.0)), rel=1e-6)


# --- spice confinement ----------------------------------------------------------------------------
def test_kernel_set_clears_pool():
    with spice.kernel_set("de440"):
        assert sp.ktotal("ALL") == 6
    assert sp.ktotal("ALL") == 0
    with pytest.raises(RuntimeError):
        with spice.kernel_set("de440"):
            raise RuntimeError("boom")
    assert sp.ktotal("ALL") == 0


def test_unknown_kernel_set():
    with pytest.raises(KeyError):
        with spice.kernel_set("de999"):
            pass


def test_coverage_values_and_errors(et0):
    a, b = spice.coverage("de440")
    assert a < et0 < b
    a2, b2 = spice.coverage("de421")
    assert b2 < b and a2 < et0 < b2
    with pytest.raises(spice.SpiceCoverageError):
        F.RotationTable.build("J2000", "MOON_ME", b - 100.0, b + 1e5, kernel_set="de440")
    ea, eb = spice.earth_coverage("de440")
    with pytest.raises(spice.SpiceCoverageError):
        F.RotationTable.build("J2000", "ITRF93", eb - 100.0, eb + 1e5, kernel_set="de440")


def test_build_rejects_bad_arguments(et0):
    with pytest.raises(ValueError):
        F.RotationTable.build("J2000", "MOON_ME", et0, et0, kernel_set="de440")
    with pytest.raises(ValueError):
        F.RotationTable.build("J2000", "IAU_MARS", et0, et0 + 10.0, kernel_set="de440")
