"""Broadcast message representations: Chebyshev convergence rate on an exact Keplerian orbit, the Keplerian message on
a Keplerian orbit, the analytic velocity of the user algorithm, clock conventions."""

import numpy as np
import pytest

from lunar_odts import constants as K
from lunar_odts import message as MSG
from lunar_odts import relativity as REL

GM = K.GM_MOON
A_KM, ECC = 9750.7, 0.67207
ELS = (0.9, 0.3, 1.5)            # i, Omega, omega [rad] of the test orbit (arbitrary)
N_MEAN = np.sqrt(GM / A_KM**3)


def kepler_xyz(t_from_perilune):
    """Exact MCI state of the test orbit at times from perilune (lunarnav's scalar Kepler solver, independent of message.py)."""
    from lunarnav.orbits import kepler_to_cartesian

    return np.array([np.concatenate(kepler_to_cartesian(A_KM, ECC, *ELS, N_MEAN * t, GM)) for t in np.atleast_1d(t_from_perilune)])


def bernstein_rho(h):
    """rho = |z + sqrt(z^2 - 1)| (|rho| > 1) for z = i tau/h, tau the imaginary time of the nearest singularity.

    r(t) is singular where dt/dE = 0, 1 - e cos E = 0, i.e. E* = i y with cosh y = 1/e; Kepler's equation gives
    t* - t_p = (E* - e sin E*)/n = i (y - e sinh y)/n = i tau. With x = t/h in [-1, 1] the singularity is at z = i tau/h on the
    imaginary axis; for z = i s, z^2 - 1 = -(s^2 + 1), sqrt = i sqrt(s^2 + 1) (branch with |rho| > 1) and rho = s + sqrt(s^2 + 1)."""
    y = np.arccosh(1.0 / ECC)
    tau = (y - ECC * np.sinh(y)) / N_MEAN
    s = tau / h
    return tau, s + np.sqrt(s * s + 1.0)


def test_bernstein_parameters_hand_values():
    tau, rho = bernstein_rho(1800.0)
    assert abs(tau - 2902.4) < 0.05
    for h, want in ((1800.0, 3.510), (3600.0, 2.091), (7200.0, 1.481), (10800.0, 1.304)):
        assert abs(bernstein_rho(h)[1] - want) < 5e-4
    # direct evaluation of |z + sqrt(z^2 - 1)| with the branch of larger modulus, and the ellipse through z passes through it
    for h in (1800.0, 10800.0):
        z = 1j * tau / h
        r1, r2 = abs(z + np.sqrt(z * z - 1)), abs(z - np.sqrt(z * z - 1))
        assert abs(max(r1, r2) - bernstein_rho(h)[1]) < 1e-12


def _scan(h, Ns, dense=2001):
    td = np.linspace(-h, h, dense)
    X = kepler_xyz(td)
    out = []
    for N in Ns:
        tn = MSG.chebyshev_nodes(-h, 2 * h, N)
        st = MSG.fit_chebyshev(tn, kepler_xyz(tn)[:, :3], -h, 2 * h, N).state(td)
        out.append((np.linalg.norm(st[:, :3] - X[:, :3], axis=1).max(), np.linalg.norm(st[:, 3:] - X[:, 3:], axis=1).max()))
    return np.array(out)


def test_chebyshev_convergence_rate_matches_the_bernstein_ellipse(capsys):
    """Interpolation at the Chebyshev nodes (first kind) of an exact Keplerian orbit (a = 9750.7 km, e = 0.67207,
    lunar GM) over [-h, h] about perilune, h = 1800, 3600, 7200, 10 800 s, N = 2 ... 130. The nearest singularity of r(t) is
    a square-root branch point (dt/dE = 0 there), so the coefficients decay like N^(-3/2) rho^(-N) (the algebraic factor follows
    from the branch type: a function with a (z - z*)^(1/2) singularity on the Bernstein ellipse has Chebyshev coefficients
    ~ N^(-3/2) rho^(-N); the geometric rate is Trefethen 2013, ATAP chapter 8). Max position error: slope of
    ln(err) + 1.5 ln N against N must equal -ln rho within 10 %. The velocity is the derivative of the series; a derivative
    multiplies the tail coefficients by k^2 at the interval ends, so err_v ~ N^(1/2) rho^(-N): the slope of ln(err) - 0.5 ln N.
    The plain slope is also printed. N range (fixed by rule before the fit, per h): errors from 100 x the rounding floor
    (floor = median error over N = 111 ... 130) up to 1e2 km (position) or 1 km/s (velocity)."""
    Ns = np.arange(2, 131)
    rows = []
    for h in (1800.0, 3600.0, 7200.0, 10800.0):
        E = _scan(h, Ns)
        _, rho = bernstein_rho(h)
        for k, (name, hi, p) in enumerate((("position", 1e2, 1.5), ("velocity", 1.0, -0.5))):
            floor = np.median(E[-20:, k])
            sel = (E[:, k] >= 100.0 * floor) & (E[:, k] <= hi)
            N, ln = Ns[sel], np.log(E[sel, k])
            assert len(N) >= 8
            corrected = -np.polyfit(N, ln + p * np.log(N), 1)[0] / np.log(rho)
            plain = -np.polyfit(N, ln, 1)[0] / np.log(rho)
            rows.append((h, name, rho, N.min(), N.max(), floor, plain, corrected))
            assert abs(corrected - 1.0) < 0.10, (h, name, corrected)
    with capsys.disabled():
        print("\nChebyshev rate: h [s], quantity, rho, N range, rounding floor, slope/(-ln rho) plain, with algebraic factor")
        for r in rows:
            print(f"{r[0]:7.0f} {r[1]:9s} rho {r[2]:.3f} N {r[3]:3d}..{r[4]:3d} floor {r[5]:.1e}  plain {r[6]:.3f}  corrected {r[7]:.3f}")


def test_chebyshev_interpolation_and_least_squares_agree_and_sample_count_rules():
    h, N = 3600.0, 14
    td = np.linspace(-h, h, 501)
    X = kepler_xyz(td)
    tn = MSG.chebyshev_nodes(-h, 2 * h, N)
    a = MSG.fit_chebyshev(tn, kepler_xyz(tn)[:, :3], -h, 2 * h, N)
    tl = np.linspace(-h, h, 3 * N)
    b = MSG.fit_chebyshev(tl, kepler_xyz(tl)[:, :3], -h, 2 * h, N)
    ea = np.abs(a.state(td)[:, :3] - X[:, :3]).max()
    eb = np.abs(b.state(td)[:, :3] - X[:, :3]).max()
    assert ea < 1.0 and eb < 1.0 and 0.1 < ea / eb < 10.0     # same order: both converge at the same rate
    with pytest.raises(ValueError, match="samples for degree"):
        MSG.fit_chebyshev(tl[:2 * N], kepler_xyz(tl[:2 * N])[:, :3], -h, 2 * h, N)
    with pytest.raises(ValueError, match="outside the fit interval"):
        a.state([h + 10.0])
    # velocity is the derivative of the series: central difference of the position
    t = np.linspace(-0.9 * h, 0.9 * h, 50)
    fd = (a.state(t + 0.5)[:, :3] - a.state(t - 0.5)[:, :3]) / 1.0
    assert np.abs(fd - a.state(t)[:, 3:]).max() < 1e-8


def test_keplerian_user_algorithm_velocity_matches_finite_differences():
    p = np.array([np.sqrt(A_KM), 0.6, 0.9, 0.3, 1.5, 0.4, 3e-9, 2e-9, -4e-9, 2e-5, -3e-5, 0.4, -0.3, 1e-5, 2e-5])
    t = np.linspace(-9000.0, 9000.0, 40)
    h = 0.01
    x = MSG.kepler_user_state(p, t, GM)
    fd = (MSG.kepler_user_state(p, t + h, GM, velocity=False) - MSG.kepler_user_state(p, t - h, GM, velocity=False)) / (2 * h)
    err = np.abs(fd - x[:, 3:]).max()
    assert err < 1e-8, err         # central difference error ~ h^2/6 * jerk ~ 1e-11, rounding 1e-12/h


def test_keplerian_message_reproduces_a_keplerian_orbit(capsys):
    """On the exact two-body orbit the Keplerian message started from the osculating elements at toe reproduces
    positions to 1e-6 km and every correction, Delta n, IDOT and OMEGADOT is at the rounding level: a parameter is at
    rounding level when its effect on the position stays below 1e-6 km: angle corrections Cuc, Cus, Cic, Cis <= 1e-6 km / r_max
    (r_max = a (1 + e) = 16 300 km: 6.1e-11 rad), Crc, Crs <= 1e-6 km, Delta n, IDOT, OMEGADOT times T/2 <= 6.1e-11 rad. Also
    from a start perturbed by 1e-3 relative in the elements (all six elements and the corrections zero)."""
    rmax = A_KM * (1 + ECC)
    lim_ang = 1e-6 / rmax
    rows = []
    for T in (14400.0, 21600.0):
        t0 = -T / 2
        t = np.linspace(t0, t0 + T, 200)
        X = kepler_xyz(t)
        x_ref = kepler_xyz([0.0])[0]
        for label, init in (("osculating start", None), ("perturbed start", "p")):
            ini = None
            if init:
                from lunarnav.orbits import cartesian_to_kepler

                a, e, i, Om, om, M = cartesian_to_kepler(x_ref[:3], x_ref[3:], mu=GM)
                ini = np.zeros(15)
                ini[:6] = np.array([np.sqrt(a), e, i, Om, om, M]) * (1.0 + 1e-3)
            msg = MSG.fit_keplerian(t, X[:, :3], x_ref, t0, T, GM, initial=ini)
            err = MSG.representation_error(msg, t, X)
            p = dict(zip(MSG.KEPLER_PARAMETER_NAMES, msg.params))
            effect = max(abs(p[k]) for k in ("Cuc", "Cus", "Cic", "Cis")) / lim_ang
            effect = max(effect, max(abs(p["Crc"]), abs(p["Crs"])) / 1e-6)
            effect = max(effect, max(abs(p[k]) for k in ("dn", "idot", "Omegadot")) * T / 2 / lim_ang)
            rows.append((T, label, err.position_norm().max(), effect))
            assert err.position_norm().max() <= 1e-6
            assert effect <= 1.0
            assert err.velocity_norm().max() < 1e-8                      # km/s, additional
    with capsys.disabled():
        print("\nKeplerian message on a Keplerian orbit: T [s], start, max position error [km], largest correction / limit")
        for r in rows:
            print(f"{r[0]:7.0f} {r[1]:17s} {r[2]:.2e} {r[3]:.2e}")


def test_clock_conventions_exact_cases():
    """The polynomial represents a quadratic predicted clock exactly in both conventions. ``polynomial``: the message clock equals
    the predicted one. ``user``: the predicted clock is the quadratic plus -2 r.v/c^2 of the *broadcast* ephemeris (the message's
    own series), so the message clock (polynomial plus the user's correction from the same ephemeris) must equal it; the rate
    is the polynomial derivative plus -2 (v.v + r.a)/c^2 of the broadcast ephemeris."""
    T = 7200.0
    t = np.linspace(-T / 2, T / 2, 80)
    X = kepler_xyz(t)
    te = np.linspace(-T / 2, T / 2, 33)
    quad = lambda x: 3e-7 + 2e-12 * x + 1e-18 * x**2
    base = MSG.fit_chebyshev(t, X[:, :3], -T / 2, T, 24)
    for conv in ("polynomial", "user"):
        rel_t = REL.keplerian_periodic_term(base.state(t), GM) if conv == "user" else 0.0
        msg = MSG.fit_chebyshev(t, X[:, :3], -T / 2, T, 24, clock=quad(t) + rel_t, clock_convention=conv)
        rel_e = REL.keplerian_periodic_term(msg.state(te), GM) if conv == "user" else 0.0
        assert np.abs(msg.clock(te) - (quad(te) + rel_e)).max() < 1e-16
        w = 2e-12 + 2e-18 * te
        if conv == "user":
            st, a = msg.state(te), msg.acceleration(te)
            w = w - 2.0 * (np.sum(st[:, 3:] ** 2, axis=1) + np.sum(st[:, :3] * a, axis=1)) / K.C_KM_S**2
        assert np.abs(msg.clock_rate(te) - w).max() < 1e-19
    with pytest.raises(ValueError):
        MSG.fit_chebyshev(t, X[:, :3], -T / 2, T, 24, clock=quad(t), clock_convention="other")


def test_clock_rate_of_the_relativistic_term_against_finite_difference():
    """d(-2 r.v/c^2)/dt = -2 (v.v + r.a)/c^2 with the message acceleration, for both message types, against a central difference
    of the message clock itself."""
    T = 7200.0
    t = np.linspace(-T / 2, T / 2, 80)
    X = kepler_xyz(t)
    x_ref = kepler_xyz([0.0])[0]
    for msg in (MSG.fit_chebyshev(t, X[:, :3], -T / 2, T, 24, clock=np.zeros(80), clock_convention="user"),
                MSG.fit_keplerian(t, X[:, :3], x_ref, -T / 2, T, GM, clock=np.zeros(80), clock_convention="user")):
        te = np.linspace(-T / 2 + 10.0, T / 2 - 10.0, 20)
        fd = (msg.clock(te + 1.0) - msg.clock(te - 1.0)) / 2.0
        assert np.abs(fd - msg.clock_rate(te)).max() < 1e-15
