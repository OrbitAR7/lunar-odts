"""Estimator tests: consider covariance against brute-force Monte Carlo on a linear toy problem, the
square-root information filter against the plain covariance form, and the building blocks.

The toy problem has the state x = (p, v, b): a one-dimensional position and velocity driven by white
acceleration noise, and a clock bias b that is a random walk. Two consider parameters:
beta, a bias on the position measurement, and kappa, a constant acceleration that enters the
dynamics through Psi = (dt^2/2, dt, 0). Measurements at every step (dt = 1, 50 steps):

    y1 = p + beta + v1,  sigma 0.5          y2 = p + b + v2,  sigma 0.3         y3 = v + v3, sigma 0.2 (every 5th step)

Prior sigmas (1, 0.5, 2) and process noise PSDs q_a = 0.01 (acceleration), q_b = 0.05 (clock). The
consider sigmas (beta 1.0, kappa 0.01, test values, not physical claims) are chosen so that the
consider part is the larger one: about 0.91 of the trace of P_con at the final step; the tests
below show the numbers.
"""

import numpy as np
import pytest
from scipy.stats import chi2

from lunar_odts import estimator as E

DT = 1.0
N_STEPS = 50
QA, QB = 0.01, 0.05
SIG_PRIOR = np.array([1.0, 0.5, 2.0])
SIG_BETA, SIG_KAPPA = 1.0, 0.01
NAMES = ("p", "v", "b")


def toy_model():
    Phi = np.array([[1.0, DT, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    Qpv = QA * np.array([[DT**3 / 3, DT**2 / 2], [DT**2 / 2, DT]])
    Q = np.zeros((3, 3))
    Q[:2, :2] = Qpv
    Q[2, 2] = QB * DT
    G = np.linalg.cholesky(Q)
    Psi = np.array([[0.0, DT**2 / 2], [0.0, DT], [0.0, 0.0]])    # columns: beta, kappa
    return Phi, G, Psi


def toy_measurements(step):
    """(H_x, H_c, sigma) of the measurements at step 1..50."""
    Hx = [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]]
    Hc = [[1.0, 0.0], [0.0, 0.0]]
    sg = [0.5, 0.3]
    if step % 5 == 0:
        Hx.append([0.0, 1.0, 0.0])
        Hc.append([0.0, 0.0])
        sg.append(0.2)
    return np.array(Hx), np.array(Hc), np.array(sg)


def toy_groups():
    return [E.ConsiderGroup.from_sigmas("meas_bias", ["beta"], [SIG_BETA]),
            E.ConsiderGroup.from_sigmas("accel_bias", ["kappa"], [SIG_KAPPA])]


# ---------------------------------------------------------------------------------------------
# Consider covariance equals brute-force Monte Carlo
# ---------------------------------------------------------------------------------------------
def test_consider_covariance_equals_monte_carlo():
    """K = 20 000 runs share one covariance recursion (one right-hand side each).

    Sample covariance of e = x_true - xhat at steps 25 and 50 against P_con, each of the 12 distinct
    entries within 4 standard errors SE_ij = sqrt((P_ii P_jj + P_ij^2)/K); mean NEES with P_con in its
    two-sided 99 % chi-square band; with P_x alone above the band; sample mean of e zero within 4 SE.
    4 SE because about 24 entries (two steps) are tested together: the two-sided Gaussian tail beyond 4
    sigma is 6.3e-5, so the chance that any of them fails by accident is about 1.5e-3.
    """
    K = 20000
    rng = np.random.default_rng(1000)
    Phi, G, Psi = toy_model()
    x = SIG_PRIOR[:, None] * rng.standard_normal((3, K))
    c = np.array([SIG_BETA, SIG_KAPPA])[:, None] * rng.standard_normal((2, K))
    f = E.SRIF(NAMES, toy_groups(), SIG_PRIOR, n_rhs=K)
    out = {}
    for step in range(1, N_STEPS + 1):
        if step > 1:
            x = Phi @ x + Psi @ c + G @ rng.standard_normal((3, K))
            f.time_update(Phi, Psi, G)
        Hx, Hc, sg = toy_measurements(step)
        y = Hx @ x + Hc @ c + sg[:, None] * rng.standard_normal((len(sg), K))
        f.measurement_update(y, Hx, Hc, sg)
        if step in (25, 50):
            e = x - f.estimate()
            out[step] = (e, f.covariance(), f.consider_covariance())
    for step, (e, Px, Pc) in out.items():
        samp = np.cov(e)
        se = np.sqrt((np.outer(np.diag(Pc), np.diag(Pc)) + Pc**2) / K)
        z = np.abs(samp - Pc) / se
        iu = np.triu_indices(3)
        assert z[iu].max() < 4.0, (step, z)
        mean_z = np.abs(e.mean(axis=1)) / np.sqrt(np.diag(Pc) / K)
        assert mean_z.max() < 4.0, (step, mean_z)
        lo, hi = chi2.ppf([0.005, 0.995], 3 * K) / K
        nees_con = E.nees(e, Pc).mean()
        nees_x = E.nees(e, Px).mean()
        assert lo < nees_con < hi, (step, nees_con, lo, hi)
        assert nees_x > hi, (step, nees_x, hi)
        share = np.trace(Pc - Px) / np.trace(Pc)
        print(f"\ntoy step {step}: max |z| = {z[iu].max():.2f}, mean NEES with P_con {nees_con:.4f} "
              f"(band {lo:.4f}..{hi:.4f}), with P_x {nees_x:.3f}, consider share of trace {share:.2f}")


# ---------------------------------------------------------------------------------------------
# SRIF equals the covariance form
# ---------------------------------------------------------------------------------------------
def _rel(a, b):
    """Frobenius-norm relative difference (absolute if b is exactly zero, e.g. the estimate before any data)."""
    d = np.linalg.norm(a - b)
    nb = np.linalg.norm(b)
    out = d / nb if nb > 0.0 else d
    assert np.isfinite(out)
    return out


def _compare(srif, kf):
    return max(_rel(srif.covariance(), kf.covariance()), _rel(srif.sensitivity(), kf.sensitivity()),
               _rel(srif.consider_covariance(), kf.consider_covariance()))


def test_srif_equals_covariance_form_toy():
    rng = np.random.default_rng(1001)
    Phi, G, Psi = toy_model()
    a = E.SRIF(NAMES, toy_groups(), SIG_PRIOR, n_rhs=4)
    b = E.ConsiderKF(NAMES, toy_groups(), SIG_PRIOR, n_rhs=4)
    worst = 0.0
    for step in range(1, N_STEPS + 1):
        if step > 1:
            a.time_update(Phi, Psi, G)
            b.time_update(Phi, Psi, G)
            worst = max(worst, _compare(a, b), _rel(a.estimate(), b.estimate()))
        Hx, Hc, sg = toy_measurements(step)
        y = rng.standard_normal((len(sg), 4))
        ra = a.measurement_update(y, Hx, Hc, sg)
        rb = b.measurement_update(y, Hx, Hc, sg)
        worst = max(worst, _compare(a, b), _rel(a.estimate(), b.estimate()), _rel(ra, rb))
    assert worst < 1e-10, worst


def test_srif_equals_covariance_form_random_8_state():
    """Random well-conditioned 8-state system, 3 consider parameters in two groups, process noise on
    4 states, 30 steps, correlated and uncorrelated noise; compared after every update."""
    rng = np.random.default_rng(1001)
    n, nc = 8, 3
    groups = [E.ConsiderGroup.from_sigmas("a", ["c0", "c1"], [0.7, 1.3]),
              E.ConsiderGroup.from_sigmas("b", ["c2"], [0.4])]
    names = [f"x{i}" for i in range(n)]
    sig0 = rng.uniform(0.5, 3.0, n)
    a = E.SRIF(names, groups, sig0, n_rhs=5)
    b = E.ConsiderKF(names, groups, sig0, n_rhs=5)
    worst = 0.0
    for step in range(30):
        Phi = np.linalg.qr(rng.standard_normal((n, n)))[0] * rng.uniform(0.9, 1.1) + 0.05 * rng.standard_normal((n, n))
        assert np.linalg.cond(Phi) < 20
        Psi = rng.standard_normal((n, nc))
        G = 0.2 * rng.standard_normal((n, 4))
        a.time_update(Phi, Psi, G)
        b.time_update(Phi, Psi, G)
        worst = max(worst, _compare(a, b), _rel(a.estimate(), b.estimate()))
        m = int(rng.integers(1, 6))
        Hx, Hc = rng.standard_normal((m, n)), rng.standard_normal((m, nc))
        y = rng.standard_normal((m, 5))
        if step % 3 == 0:
            A = rng.standard_normal((m, m))
            W = A @ A.T + m * np.eye(m)
            noise = W
        else:
            noise = rng.uniform(0.3, 1.0, m)
        ra = a.measurement_update(y, Hx, Hc, noise)
        rb = b.measurement_update(y, Hx, Hc, noise)
        worst = max(worst, _compare(a, b), _rel(a.estimate(), b.estimate()), _rel(ra, rb))
    assert worst < 1e-10, worst


def test_partial_householder_equals_qr():
    """The first n rows of the R factor of numpy's QR equal an explicit partial Householder, 1e-13."""
    rng = np.random.default_rng(1001)
    for n, m, extra in ((8, 5, 30), (3, 2, 4), (8, 1, 12), (5, 20, 3)):
        A = rng.standard_normal((n + m, n + extra))
        ours = E.partial_triangularise(A, n)[:n]
        lapack = np.linalg.qr(A, mode="r")[:n]
        # rows are determined up to sign; fix both to a positive diagonal
        for M in (ours, lapack):
            M *= np.where(np.diag(M[:, :n]) < 0, -1.0, 1.0)[:, None]
        assert np.max(np.abs(ours - lapack)) / np.max(np.abs(lapack)) < 1e-13
        # and the part below the first n rows is zero in the first n columns
        full = E.partial_triangularise(A, n)
        assert np.max(np.abs(np.tril(full[:, :n], -1))) < 1e-13 * np.max(np.abs(A))


# ---------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------
def _run_pair(n_rhs=1, x_scale=None, steps=6, seed=3):
    rng = np.random.default_rng(seed)
    Phi, G, Psi = toy_model()
    f = E.SRIF(NAMES, toy_groups(), SIG_PRIOR, n_rhs=n_rhs, x_scale=x_scale)
    k = E.ConsiderKF(NAMES, toy_groups(), SIG_PRIOR, n_rhs=n_rhs, x_scale=x_scale)
    for step in range(1, steps + 1):
        if step > 1:
            f.time_update(Phi, Psi, G)
            k.time_update(Phi, Psi, G)
        Hx, Hc, sg = toy_measurements(step)
        y = rng.standard_normal((len(sg), n_rhs))
        f.measurement_update(y, Hx, Hc, sg)
        k.measurement_update(y, Hx, Hc, sg)
    return f, k


def test_group_contributions_sum_to_consider_part():
    f, _ = _run_pair()
    parts = f.group_contributions()
    assert set(parts) == {"meas_bias", "accel_bias"}
    total = sum(parts.values())
    assert np.allclose(total, f.consider_covariance() - f.covariance(), rtol=1e-12, atol=1e-15)
    # restricted to a subset of the states: the sub-block
    sub = f.group_contributions(select=["p", "b"])
    for k, M in sub.items():
        assert M.shape == (2, 2)
        assert np.allclose(M, parts[k][np.ix_([0, 2], [0, 2])], rtol=1e-13, atol=1e-16)
    assert np.allclose(f.consider_covariance(select=["v"]), f.consider_covariance()[1:2, 1:2])
    assert np.allclose(f.sensitivity(select=["b", "p"]), f.sensitivity()[[2, 0]])


def test_result_does_not_depend_on_the_scaling():
    f1, _ = _run_pair()
    f2, _ = _run_pair(x_scale=[1e3, 1e-4, 7.0])
    for name in ("covariance", "sensitivity", "consider_covariance", "estimate"):
        assert _rel(getattr(f1, name)(), getattr(f2, name)()) < 1e-11, name


def test_right_hand_sides_share_the_recursion():
    f3, _ = _run_pair(n_rhs=3, seed=7)
    rng = np.random.default_rng(7)
    # the three columns of y were drawn together; rebuild them and run each alone
    Phi, G, Psi = toy_model()
    cols = [[], [], []]
    ys = []
    for step in range(1, 7):
        Hx, Hc, sg = toy_measurements(step)
        ys.append(rng.standard_normal((len(sg), 3)))
    for j in range(3):
        f = E.SRIF(NAMES, toy_groups(), SIG_PRIOR)
        for step in range(1, 7):
            if step > 1:
                f.time_update(Phi, Psi, G)
            Hx, Hc, sg = toy_measurements(step)
            f.measurement_update(ys[step - 1][:, j], Hx, Hc, sg)
        assert np.allclose(f.estimate()[:, 0], f3.estimate()[:, j], rtol=1e-12, atol=1e-14)
        assert _rel(f.covariance(), f3.covariance()) < 1e-13


def test_rss_is_the_innovation_chi_square():
    f, k = _run_pair(n_rhs=2)
    Hx, Hc, sg = toy_measurements(7)
    y = np.random.default_rng(4).standard_normal((len(sg), 2))
    ra = f.measurement_update(y, Hx, Hc, sg)
    rb = k.measurement_update(y, Hx, Hc, sg)
    assert np.allclose(ra, rb, rtol=1e-10)
    assert np.all(ra > 0)


def test_infinite_prior_sigma_gives_information_without_prior():
    """No prior information: the information of one measurement is rank one."""
    f = E.SRIF(("a", "b"), [], np.array([np.inf, np.inf]), x_scale=[1.0, 1.0])
    f.measurement_update([0.3], [[1.0, 2.0]], None, [0.5])
    sv = f.information_singular_values()
    assert sv[1] / sv[0] < 1e-15
    with pytest.raises(ValueError):
        E.SRIF(("a",), [], np.array([np.inf]))


def test_discarded_rows_carry_the_information_on_c():
    """The rows below n of the triangularised stack are what a measurement update discards. Their columns for c
    hold the information on c left after eliminating x: L^T L equals the Schur complement
    Lambda_cc - Lambda_cx Lambda_xx^-1 Lambda_xc of the stacked (whitened, scaled) system, it is not zero when Hc is,
    and the update leaves R_c equal to the top rows only."""
    rng = np.random.default_rng(11)
    n, nc, m = 4, 3, 5
    groups = [E.ConsiderGroup.from_sigmas("g", ["a", "b", "c"], [0.5, 2.0, 1.0])]
    f = E.SRIF([f"x{i}" for i in range(n)], groups, np.array([1.0, 2.0, 0.5, 3.0]))
    f.time_update(np.eye(n) + 0.1 * rng.standard_normal((n, n)), rng.standard_normal((n, nc)), 0.1 * np.eye(n))
    Hx, Hc, sg = rng.standard_normal((m, n)), rng.standard_normal((m, nc)), rng.uniform(0.5, 1.0, m)
    A = np.block([[f.R, f.R_c], [Hx * f.x_scale / sg[:, None], Hc * f.c_scale / sg[:, None]]])
    Lam = A.T @ A
    schur = Lam[n:, n:] - Lam[n:, :n] @ np.linalg.solve(Lam[:n, :n], Lam[:n, n:])
    stack = np.block([[f.R, f.R_c, f.z], [Hx * f.x_scale / sg[:, None], Hc * f.c_scale / sg[:, None], np.zeros((m, 1))]])
    tri = E.partial_triangularise(stack, n)
    assert np.max(np.abs(np.tril(tri[:, :n], -1))) < 1e-12
    low = tri[n:, n:n + nc]
    assert np.allclose(low.T @ low, schur, rtol=1e-10, atol=1e-12) and np.linalg.norm(schur) > 1e-3
    top = tri[:n, n:n + nc]
    f.measurement_update(np.zeros(m), Hx, Hc, sg)
    sign = np.sign(np.diag(tri[:n, :n]))
    assert np.allclose(f.R_c, top * sign[:, None], rtol=1e-10, atol=1e-12)
    # with Hc = 0 nothing is left to discard for c
    g = E.SRIF([f"x{i}" for i in range(n)], groups, np.ones(n))
    A0 = np.block([[g.R, g.R_c], [Hx / sg[:, None], np.zeros((m, nc))]])
    L0 = E.partial_triangularise(np.hstack([A0, np.zeros((n + m, 1))]), n)[n:, n:n + nc]
    assert np.max(np.abs(L0)) < 1e-12


def test_scalar_sigma_applies_to_every_row():
    for cls in (E.SRIF, E.ConsiderKF):
        a = cls(NAMES, toy_groups(), SIG_PRIOR)
        b = cls(NAMES, toy_groups(), SIG_PRIOR)
        Hx, Hc, _ = toy_measurements(5)
        y = np.array([0.3, -0.2, 0.1])
        a.measurement_update(y, Hx, Hc, 0.4)
        b.measurement_update(y, Hx, Hc, np.full(3, 0.4))
        assert np.array_equal(a.estimate(), b.estimate()) and np.array_equal(a.covariance(), b.covariance())


# ---------------------------------------------------------------------------------------------
# Signs: a consider parameter in both Psi and Hc, and a correlated group
# ---------------------------------------------------------------------------------------------
def signed_groups():
    """alpha (accelerates the state through Psi and biases the position measurement through Hc) alone, and a
    correlated pair (beta, kappa), correlation 0.8."""
    s = np.array([0.3, 0.2])
    cov = np.array([[1.0, 0.8], [0.8, 1.0]]) * np.outer(s, s)
    return [E.ConsiderGroup.from_sigmas("alpha", ["alpha"], [0.05]), E.ConsiderGroup("pair", ("beta", "kappa"), cov)]


def signed_model():
    Phi, G, _ = toy_model()
    Psi = np.array([[0.5 * DT**2, 0.2 * DT, 0.0], [DT, 0.0, 0.1 * DT], [0.0, 0.0, 0.0]])    # alpha, beta, kappa
    return Phi, G, Psi


def signed_measurements(step):
    Hx, _, sg = toy_measurements(step)
    Hc = np.zeros((len(sg), 3))
    Hc[0] = [1.0, 0.0, 0.5]                    # y1 = p + alpha + 0.5 kappa
    Hc[1] = [0.0, -0.7, 0.0]                   # y2 = p + b - 0.7 beta
    if len(sg) == 3:
        Hc[2] = [0.0, 0.0, 0.4]
    return Hx, Hc, sg


@pytest.mark.parametrize("cls", [E.SRIF, E.ConsiderKF])
def test_signed_sensitivity_against_noise_free_truth(cls):
    """With c = e_j, x0 = xhat0, no process noise and no measurement noise in the truth, the error x - xhat equals
    S e_j exactly (S = d (x - xhat) / d c). A sign error of Hc or Psi in S does not show in P_con when P_cc is diagonal
    and each parameter enters only one of them; here alpha enters both and beta, kappa are correlated."""
    Phi, G, Psi = signed_model()
    for j in range(3):
        c = np.zeros(3)
        c[j] = 1.0
        f = cls(NAMES, signed_groups(), SIG_PRIOR)
        x = np.zeros((3, 1))
        for step in range(1, 21):
            if step > 1:
                x = Phi @ x + (Psi @ c)[:, None]
                f.time_update(Phi, Psi, G)
            Hx, Hc, sg = signed_measurements(step)
            y = Hx @ x + (Hc @ c)[:, None]
            f.measurement_update(y, Hx, Hc, sg)
            e = (x - f.estimate())[:, 0]
            assert np.allclose(e, f.sensitivity()[:, j], rtol=1e-9, atol=1e-12), (cls.__name__, j, step)


def test_cross_covariance_of_error_and_c_is_S_Pcc():
    """cov(e, c) = S P_cc in a Monte Carlo (K = 20 000, seed 1002), each of the 9 entries within 4 standard errors."""
    K = 20000
    rng = np.random.default_rng(1002)
    Phi, G, Psi = signed_model()
    groups = signed_groups()
    Pcc = np.zeros((3, 3))
    Pcc[0, 0] = groups[0].cov[0, 0]
    Pcc[1:, 1:] = groups[1].cov
    Lc = np.linalg.cholesky(Pcc)
    x = SIG_PRIOR[:, None] * rng.standard_normal((3, K))
    c = Lc @ rng.standard_normal((3, K))
    f = E.SRIF(NAMES, groups, SIG_PRIOR, n_rhs=K)
    for step in range(1, 31):
        if step > 1:
            x = Phi @ x + Psi @ c + G @ rng.standard_normal((3, K))
            f.time_update(Phi, Psi, G)
        Hx, Hc, sg = signed_measurements(step)
        f.measurement_update(Hx @ x + Hc @ c + sg[:, None] * rng.standard_normal((len(sg), K)), Hx, Hc, sg)
    e = x - f.estimate()
    cross = (e - e.mean(1, keepdims=True)) @ (c - c.mean(1, keepdims=True)).T / (K - 1)
    expect = f.sensitivity() @ Pcc
    Pe = f.consider_covariance()
    se = np.sqrt((np.outer(np.diag(Pe), np.diag(Pcc)) + expect**2) / K)
    z = np.abs(cross - expect) / se
    assert z.max() < 4.0, (z, cross, expect)
    # and the covariance of the pair is the correlated one
    assert np.allclose(np.diag(f.P_cc), [0.05**2, 0.09, 0.04])


def test_full_prior_covariance_equals_sigmas():
    rng = np.random.default_rng(2)
    P0 = np.diag(SIG_PRIOR**2)
    a = E.SRIF(NAMES, toy_groups(), SIG_PRIOR)
    b = E.SRIF(NAMES, toy_groups(), P0)
    assert np.allclose(a.covariance(), b.covariance(), rtol=1e-13)
    A = rng.standard_normal((3, 3))
    P1 = A @ A.T + np.eye(3)
    c = E.SRIF(NAMES, toy_groups(), P1, x_scale=np.sqrt(np.diag(P1)))
    assert _rel(c.covariance(), P1) < 1e-13
    assert np.all(np.diag(c.R) >= 0) and np.allclose(np.tril(c.R, -1), 0.0)


def test_input_validation():
    with pytest.raises(ValueError):
        E.ConsiderGroup("g", ("a", "b"), np.array([[1.0, 2.0], [2.0, 1.0]]))     # not positive definite
    with pytest.raises(ValueError):
        E.ConsiderGroup("g", ("a", "a"), np.eye(2))
    g = E.ConsiderGroup.from_sigmas("g", ["a"], [1.0])
    with pytest.raises(ValueError):
        E.SRIF(("a",), [g], np.array([1.0]))                  # a is both estimated and considered
    with pytest.raises(ValueError):
        E.SRIF(("x", "y"), [g, g], np.ones(2))               # the same parameter in two groups
    f = E.SRIF(("x",), [g], np.array([1.0]))
    with pytest.raises(ValueError):
        f.time_update(np.eye(2))
    with pytest.raises(ValueError):
        f.measurement_update([1.0], [[1.0, 2.0]], None, [1.0])
    with pytest.raises(ValueError):
        f.measurement_update([1.0], [[1.0]], [[1.0, 2.0]], [1.0])
    with pytest.raises(ValueError):
        f.measurement_update([1.0], [[1.0]], None, [0.0])
    assert f.measurement_update(np.zeros(0), np.zeros((0, 1)), None, np.zeros(0)).shape == (1,)
