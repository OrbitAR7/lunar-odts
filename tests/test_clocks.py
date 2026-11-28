"""Clock models: process noise, Allan deviation law, simulation, estimator, edf.

Statistical tests use fixed seeds (0..K-1, ``np.random.default_rng(seed)``) and fixed tolerances
stated at each test; none was adjusted after a run.
"""

from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binom

from lunar_odts import clocks
from lunar_odts.clocks import (CLOCK_CLASSES, ClockModel, adev_edf_nist, adev_interval, overlapping_adev)
from lunar_odts.parameters import clock_parameters

Q3_ONLY = ClockModel("q3only", 0.0, 0.0, 1.0e-40, 3)
RWFM = ClockModel("rwfm", 0.0, 1.0e-28, 0.0, 2)


# ---------------------------------------------------------------------------------------------
# Estimator hand checks (acceptance 3)
# ---------------------------------------------------------------------------------------------
def test_adev_quadratic_phase():
    # x_k = D (k tau0)^2 / 2: second difference at lag m is D (m tau0)^2, so sigma^2 = D^2 tau^2/2.
    D, tau0 = 3.0e-12, 7.0
    x = 0.5 * D * (np.arange(400) * tau0) ** 2
    m = np.array([1, 5, 40, 150])
    got = overlapping_adev(x, tau0, m)
    assert np.allclose(got, D * m * tau0 / np.sqrt(2.0), rtol=1e-12, atol=0.0)


def test_adev_linear_phase_zero():
    x = 1e-9 + 2e-12 * np.arange(200) * 3.0
    assert np.all(overlapping_adev(x, 3.0, [1, 7, 60]) < 1e-18)


def test_adev_five_point_hand_example():
    # x = [0, 1, 4, 2, 7] s, tau0 = 2 s.
    # m = 1: second differences 4-2+0 = 2, 2-8+1 = -5, 7-4+4 = 7; sum of squares 78;
    #        sigma^2 = 78 / (2 * 3 * 2^2) = 3.25.
    # m = 2: one term, 7 - 8 + 0 = -1; sigma^2 = 1 / (2 * 1 * 4^2) = 1/32.
    x = np.array([0.0, 1.0, 4.0, 2.0, 7.0])
    assert overlapping_adev(x, 2.0, 1) == pytest.approx(np.sqrt(3.25), rel=1e-14)
    assert overlapping_adev(x, 2.0, 2) == pytest.approx(np.sqrt(1.0 / 32.0), rel=1e-14)


def test_adev_matches_frequency_form_loops():
    # Separate implementation: NIST SP 1065 eq. (10) from fractional frequency, explicit loops.
    rng = np.random.default_rng(123)
    x = np.cumsum(rng.standard_normal(80)) * 1e-9
    tau0 = 5.0
    y = np.diff(x) / tau0
    M = len(y)
    for m in (1, 3, 11, 25):
        tot = 0.0
        for j in range(M - 2 * m + 1):
            s = sum(y[i + m] - y[i] for i in range(j, j + m))
            tot += s * s
        ref = np.sqrt(tot / (2.0 * m * m * (M - 2 * m + 1)))
        assert overlapping_adev(x, tau0, m) == pytest.approx(ref, rel=1e-10)


def test_adev_input_errors():
    with pytest.raises(ValueError):
        overlapping_adev(np.arange(10.0), 1.0, 5)       # 2m > N-1
    with pytest.raises(ValueError):
        overlapping_adev(np.arange(10.0), 1.0, 1.5)     # non-integer


# ---------------------------------------------------------------------------------------------
# Process noise algebra (acceptance 4)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("model", [ClockModel("g2", 3e-20, 2e-28), ClockModel("g3", 3e-20, 2e-28, 5e-41, 3)])
@pytest.mark.parametrize("dt", [1.0, 17.0, 600.0, 86400.0])
def test_process_noise_semigroup(model, dt):
    # Q(2 dt) = Phi Q(dt) Phi^T + Q(dt); entrywise relative 1e-13 (all terms positive, no cancellation).
    Phi, Q = model.block(dt)
    lhs = model.process_noise(2.0 * dt)
    rhs = Phi @ Q @ Phi.T + Q
    assert np.max(np.abs(lhs - rhs) / np.abs(lhs)) < 1e-13


def test_process_noise_entries_closed_form():
    q1, q2, q3, dt = 2.0, 3.0, 5.0, 7.0
    Q = ClockModel("c", q1, q2, q3, 3).process_noise(dt)
    ref = np.array([
        [q1 * dt + q2 * dt**3 / 3 + q3 * dt**5 / 20, q2 * dt**2 / 2 + q3 * dt**4 / 8, q3 * dt**3 / 6],
        [0, q2 * dt + q3 * dt**3 / 3, q3 * dt**2 / 2],
        [0, 0, q3 * dt]])
    ref = np.triu(ref) + np.triu(ref, 1).T
    assert np.array_equal(Q, ref)
    assert ClockModel("c2", q1, q2).process_noise(dt).shape == (2, 2)


@pytest.mark.parametrize("name", ["uso", "csac", "rafs", "phm"])
@pytest.mark.parametrize("dt", [1.0, 60.0, 86400.0])
def test_process_noise_spd_classes(name, dt):
    Q = CLOCK_CLASSES[name].process_noise(dt)
    assert np.array_equal(Q, Q.T)
    s = np.sqrt(np.diag(Q))
    assert np.all(np.linalg.eigvalsh(Q / np.outer(s, s)) > 0.0)
    CLOCK_CLASSES[name]._factor(dt)       # does not raise


def test_not_positive_definite_raises():
    with pytest.raises(ValueError):
        ClockModel("wfm_only", 1e-20, 0.0)._factor(1.0)       # Q22 = 0
    with pytest.raises(ValueError):
        ClockModel("bad", 1.0, 0.0, 0.0, 3)._factor(1.0)
    with pytest.raises(ValueError):
        ClockModel("bad2", 1.0, 1.0, 1.0, 2)


# ---------------------------------------------------------------------------------------------
# Allan variance law, exact (rational arithmetic)
# ---------------------------------------------------------------------------------------------
def _phi_exact(t):
    return [[Fraction(1), t, t * t / 2], [Fraction(0), Fraction(1), t], [Fraction(0), Fraction(0), Fraction(1)]]


def _q_exact(q, dt):
    q1, q2, q3 = q
    q11 = q1 * dt + q2 * dt**3 / 3 + q3 * dt**5 / 20
    q12 = q2 * dt**2 / 2 + q3 * dt**4 / 8
    q13 = q3 * dt**3 / 6
    q22 = q2 * dt + q3 * dt**3 / 3
    q23 = q3 * dt**2 / 2
    return [[q11, q12, q13], [q12, q22, q23], [q13, q23, q3 * dt]]


def _state_cov_exact(q, dt, j, l):
    """3x3 Cov(x_j, x_l) of the exactly discretised 3-state clock started at zero, in rational
    arithmetic: sum_{i < min(j, l)} Phi((j-1-i) dt) Q Phi((l-1-i) dt)^T."""
    Q = _q_exact(q, dt)
    tot = [[Fraction(0)] * 3 for _ in range(3)]
    for i in range(min(j, l)):
        P1 = _phi_exact((j - 1 - i) * dt)
        P2 = _phi_exact((l - 1 - i) * dt)
        for r in range(3):
            for c in range(3):
                tot[r][c] += sum(P1[r][a] * Q[a][b] * P2[c][b] for a in range(3) for b in range(3))
    return tot


def _second_difference_stats(q, dt, m):
    """Exact Var(D), Cov(D, a_m), Var(a_m) for D = b_{2m} - 2 b_m + b_0."""
    idx = (0, m, 2 * m)
    w = (1, -2, 1)
    var = sum(w[a] * w[b] * _state_cov_exact(q, dt, idx[a], idx[b])[0][0] for a in range(3) for b in range(3))
    cov = sum(w[a] * _state_cov_exact(q, dt, idx[a], m)[0][2] for a in range(3))
    va = _state_cov_exact(q, dt, m, m)[2][2]
    return var, cov, va


@pytest.mark.parametrize("m", [1, 2, 5])
def test_allan_variance_law_exact(m):
    # Exact rational arithmetic, no floating point: the variance of the second difference of the
    # exactly discretised phase, divided by 2 tau^2, against the closed form.
    dt = Fraction(3, 2)
    tau = m * dt
    # (1) white FM and random-walk FM terms: sigma^2 = q1/tau + q2 tau/3 exactly (second
    #     difference of the phase does not depend on the frequency offset).
    q = (Fraction(7, 5), Fraction(11, 13), Fraction(0))
    var, _, _ = _second_difference_stats(q, dt, m)
    assert var / (2 * tau**2) == q[0] / tau + q[1] * tau / 3
    # (2) random-run term. With the drift state a_m at the window centre removed, the remaining
    #     variance is q3 tau^3/20 exactly: sigma^2 = Var(D - tau^2 a_m)/(2 tau^2).
    q = (Fraction(0), Fraction(0), Fraction(17, 19))
    var, cov, va = _second_difference_stats(q, dt, m)
    assert (var - 2 * tau**2 * cov + tau**4 * va) / (2 * tau**2) == q[2] * tau**3 / 20


@pytest.mark.parametrize("m", [1, 2, 5])
def test_random_run_allan_variance_from_zero_drift_start(m):
    # Documents what the closed form q3 tau^3/20 is not: for a random-run process started with a_0 = 0
    # and the first window at the start, the exact variance of the second difference is
    # (23/60) q3 tau^3 / ... i.e. 23/60 instead of 1/20 per unit tau^3 (here q3 = 1 and any dt), and
    # a window further from the start has the larger variance a_mid^2 tau^2/2 on top (a is a random
    # walk, Var a(t) = q3 t).
    dt = Fraction(3, 2)
    tau = m * dt
    var, _, _ = _second_difference_stats((Fraction(0), Fraction(0), Fraction(1)), dt, m)
    assert var / (2 * tau**2) == Fraction(23, 60) * tau**3


def test_adev_closed_form_vectorised():
    c = CLOCK_CLASSES["csac"]
    tau = np.array([1.0, 10.0, 100.0])
    assert np.allclose(c.adev(tau) ** 2, c.q1 / tau + c.q2 * tau / 3)
    assert np.allclose(Q3_ONLY.adev(tau), np.sqrt(1e-40 * tau**3 / 20))


# ---------------------------------------------------------------------------------------------
# Clock classes
# ---------------------------------------------------------------------------------------------
def test_class_anchors():
    uso = CLOCK_CLASSES["uso"]
    assert uso.adev(1.0) == pytest.approx(1e-13, rel=1e-12)
    assert uso.adev(100.0) == pytest.approx(1e-13, rel=1e-12)
    assert uso.q1 == pytest.approx(9.90099e-27, rel=1e-5)
    assert uso.q2 == pytest.approx(2.97030e-28, rel=1e-5)
    tmin = np.sqrt(3 * uso.q1 / uso.q2)
    assert tmin == pytest.approx(10.0, rel=1e-12)
    assert uso.adev(tmin) == pytest.approx(4.45e-14, rel=1e-3)            # 2 sqrt(q1 q2 / 3) = sigma^2 min
    assert uso.adev(1e4) == pytest.approx(1.0e-12, rel=0.01)
    r = CLOCK_CLASSES["rafs"]
    assert r.q1 == pytest.approx(9e-24, rel=1e-12)
    assert r.adev(1e4) == pytest.approx(3e-14, rel=0.01)
    p = CLOCK_CLASSES["phm"]
    assert p.q1 == pytest.approx(4.9e-25, rel=1e-12)
    assert p.adev(1e4) == pytest.approx(7e-15, rel=0.01)
    assert p.adev(np.sqrt(3 * p.q1 / p.q2)) == pytest.approx(3.1e-15, rel=0.02)
    for c in (r, p, CLOCK_CLASSES["csac"]):
        tau_c = {"rafs": 1e5, "phm": 1e5, "csac": 1e4}[c.name]
        assert c.q2 == pytest.approx(3 * c.q1 / tau_c**2, rel=1e-12)


def test_csac_fit():
    q1, res = clocks.csac_q1_fit()
    # alternating +-2.6 % log residuals (the table is 3, 1, 3, 1 x 10^-n, not exactly tau^-1/2)
    assert np.max(np.abs(res)) < 0.03
    assert CLOCK_CLASSES["csac"].q1 == q1
    assert CLOCK_CLASSES["csac"].drift_rate_sigma == pytest.approx(3.47e-16, rel=1e-3)


def test_classes_are_two_state_and_read_only():
    assert set(CLOCK_CLASSES) == {"uso", "csac", "rafs", "phm"}
    assert all(c.n_states == 2 and c.q3 == 0.0 for c in CLOCK_CLASSES.values())
    with pytest.raises(TypeError):
        CLOCK_CLASSES["x"] = None


# ---------------------------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------------------------
def test_simulate_matches_matrix_recursion():
    # The loop-free solution equals x_{k+1} = Phi x_k + w_k for the same noise draws.
    m = ClockModel("m", 3e-20, 2e-28, 5e-41, 3)
    dt, n = 10.0, 50
    rng = np.random.default_rng(5)
    x = m.simulate(n, dt, rng, x0=[1e-6, 2e-12, 3e-17])
    w = np.random.default_rng(5).standard_normal((n - 1, 3)) @ m._factor(dt).T
    y = np.empty((n, 3))
    y[0] = [1e-6, 2e-12, 3e-17]
    Phi = m.transition(dt)
    for k in range(n - 1):
        y[k + 1] = Phi @ y[k] + w[k]
    assert np.allclose(x, y, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("model,dt", [(CLOCK_CLASSES["csac"], 1.0), (CLOCK_CLASSES["rafs"], 60.0),
                                      (ClockModel("m3", 3e-20, 2e-28, 1e-40, 3), 10.0)])
def test_increment_covariance(model, dt):
    # Sample covariance of K one-step increments x_{k+1} - Phi x_k against Q(dt), per entry scaled by
    # sqrt(Q_ii Q_jj). For Gaussian data the standard error of a scaled entry is sqrt((1 + rho^2)/K);
    # tolerance 3 standard errors (6 entries per model, fixed seed 0).
    K = 20000
    x = model.simulate(K + 1, dt, np.random.default_rng(0))
    Phi, Q = model.block(dt)
    w = x[1:] - x[:-1] @ Phi.T
    S = w.T @ w / K
    s = np.sqrt(np.diag(Q))
    rho = Q / np.outer(s, s)
    z = np.abs(S / np.outer(s, s) - rho) / np.sqrt((1.0 + rho**2) / K)
    assert np.max(z) < 3.0


def test_simulate_errors():
    with pytest.raises(ValueError):
        ClockModel("x", 1e-20, 0.0).simulate(10, 1.0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        CLOCK_CLASSES["uso"].simulate(10, 1.0, np.random.default_rng(0), x0=[0, 0, 0])


# ---------------------------------------------------------------------------------------------
# edf and intervals
# ---------------------------------------------------------------------------------------------
def test_edf_formulas_hand_values():
    # NIST SP 1065 Table 5, evaluated by hand for N = 101, m = 1 and m = 10.
    N = 101
    wfm1 = (3 * 100 / 2 - 2 * 99 / 101) * 4 / 9
    wfm10 = (3 * 100 / 20 - 2 * 99 / 101) * 400 / 405
    rw1 = 99 / 1 * (100**2 - 3 * 100 + 4) / 98**2
    rw10 = 99 / 10 * (100**2 - 3 * 10 * 100 + 400) / 98**2
    assert adev_edf_nist(N, 1, 0) == pytest.approx(wfm1, rel=1e-14)
    assert adev_edf_nist(N, 10, 0) == pytest.approx(wfm10, rel=1e-14)
    assert adev_edf_nist(N, 1, -2) == pytest.approx(rw1, rel=1e-14)
    assert adev_edf_nist(N, 10, -2) == pytest.approx(rw10, rel=1e-14)
    assert np.allclose(adev_edf_nist(N, np.array([1, 10]), 0), [wfm1, wfm10])
    with pytest.raises(ValueError):
        adev_edf_nist(N, 1, -1)


def _brute_edf(model, N, m, tau0):
    """edf = (tr S)^2 / tr(S^2) from the full covariance of the second differences (N x N matrices)."""
    Q = model.process_noise(tau0)
    A = np.zeros((N, 2 * (N - 1)))               # b_k = sum_{i<k} [w1_i + (k-1-i) tau0 w2_i]
    for k in range(1, N):
        i = np.arange(k)
        A[k, 2 * i] = 1.0
        A[k, 2 * i + 1] = (k - 1 - i) * tau0
    C = A @ np.kron(np.eye(N - 1), Q) @ A.T
    n = N - 2 * m
    r = np.arange(n)
    D = np.zeros((n, N))
    D[r, r], D[r, r + m], D[r, r + 2 * m] = 1.0, -2.0, 1.0
    S = D @ C @ D.T
    return np.trace(S) ** 2 / np.sum(S * S), S


@pytest.mark.parametrize("model", [ClockModel("mix", 3e-20, 2e-28), RWFM, ClockModel("wfm", 1e-20, 0.0)])
def test_exact_edf_against_brute_force_covariance(model):
    # Cost-O(m) Toeplitz form against the full N x N covariance, N = 70, tau0 = 2 s; also the autocovariance
    # support: entries beyond lag 2m - 1 vanish.
    N, tau0 = 70, 2.0
    for m in (1, 3, 11, 30):
        ref, S = _brute_edf(model, N, m, tau0)
        assert model.edf(N, m, tau0) == pytest.approx(ref, rel=1e-10)
        n = N - 2 * m
        for h in range(2 * m, n):
            assert abs(S[0, h]) <= 1e-12 * abs(S[0, 0])
    assert np.allclose(model.edf(N, [1, 3], tau0), [_brute_edf(model, N, 1, tau0)[0], _brute_edf(model, N, 3, tau0)[0]])


def test_exact_edf_mean_and_errors():
    # gamma(0) / (2 tau^2) is the model Allan variance.
    from lunar_odts.clocks import second_difference_autocovariance as sdac
    mod = CLOCK_CLASSES["uso"]
    for m in (1, 7, 100):
        g = sdac(mod.process_noise(3.0), m, 3.0)
        assert g[0] / (2 * (3.0 * m) ** 2) == pytest.approx(mod.adev(3.0 * m) ** 2, rel=1e-12)
    with pytest.raises(ValueError):
        Q3_ONLY.edf(1001, 10, 1.0)
    with pytest.raises(ValueError):
        mod.edf(10, 5, 1.0)


def test_exact_edf_white_fm_close_to_nist_and_rwfm_below():
    # white FM: Table 5 agrees with the exact value to 1 % at m >= 10 (N = 1001); RW FM at m = 1 does not.
    w = ClockModel("wfm", 1e-20, 0.0)
    assert w.edf(1001, 10, 1.0) == pytest.approx(adev_edf_nist(1001, 10, 0), rel=0.01)
    assert RWFM.edf(1001, 1, 1.0) / adev_edf_nist(1001, 1, -2) == pytest.approx(0.888, abs=0.001)


def test_interval_hand():
    from scipy.stats import chi2
    lo, hi = adev_interval(2.0, 10.0, 0.9)
    assert lo == pytest.approx(2.0 * np.sqrt(10.0 / chi2.ppf(0.95, 10.0)), rel=1e-14)
    assert hi == pytest.approx(2.0 * np.sqrt(10.0 / chi2.ppf(0.05, 10.0)), rel=1e-14)
    assert lo < 2.0 < hi
    # known value: chi2 quantiles for 10 dof are 3.940 and 18.307
    assert lo == pytest.approx(2.0 * np.sqrt(10 / 18.307), rel=1e-4)
    assert hi == pytest.approx(2.0 * np.sqrt(10 / 3.940), rel=1e-4)


# ---------------------------------------------------------------------------------------------
# ADEV reproduction (acceptance 1)
# ---------------------------------------------------------------------------------------------
# (tau0 [s], N phase points, averaging factors): five taus, at least three decades, N/m >= 10, and
# the anchor taus of the class (USO 1 and 100 s; CSAC 1..1000 s; RAFS and PHM 1e4 s).
GRIDS = {
    "uso": (1.0, 30001, (1, 3, 100, 1000, 3000)),
    "csac": (1.0, 10001, (1, 10, 100, 300, 1000)),
    "rafs": (10.0, 10001, (1, 10, 100, 300, 1000)),
    "phm": (10.0, 10001, (1, 10, 100, 300, 1000)),
    "rwfm": (1.0, 10001, (1, 10, 100, 300, 1000)),
}
MODELS = {**CLOCK_CLASSES, "rwfm": RWFM}
# Seed block of each class, fixed in advance: seed = class index * 10000 + run index (independent draws).
CLASS_INDEX = {"uso": 0, "csac": 1, "rafs": 2, "phm": 3, "rwfm": 4}


def run_adev_case(name, K):
    """Return (taus, model sigma^2, per-run sigma_hat^2 (K, 5), per-run intervals lo, hi, edf)."""
    model = MODELS[name]
    tau0, N, ms = GRIDS[name]
    ms = np.array(ms)
    taus = ms * tau0
    s2 = np.empty((K, len(ms)))
    for seed in range(K):
        x = model.simulate(N, tau0, np.random.default_rng(CLASS_INDEX[name] * 10000 + seed))[:, 0]
        s2[seed] = overlapping_adev(x, tau0, ms) ** 2
    edf = model.edf(N, ms, tau0)                       # exact edf of the sampled process
    lo, hi = adev_interval(np.sqrt(s2), edf, 0.9)
    return taus, model.adev(taus) ** 2, s2, lo, hi


def check_adev_case(name, K):
    # (b) mean of sigma_hat^2 within 4 standard errors of the model value. Four, not three: about 25
    # such checks run together (5 models x 5 taus), so the family-wise false-alarm rate stays below 0.2 %.
    # (a) coverage of the 90 % chi-square interval (exact edf) within the two-sided 99.9 % binomial band for K runs.
    taus, s2_model, s2, lo, hi = run_adev_case(name, K)
    mean = s2.mean(axis=0)
    se = s2.std(axis=0, ddof=1) / np.sqrt(K)
    z = (mean - s2_model) / se
    cover = np.mean((lo <= np.sqrt(s2_model)) & (np.sqrt(s2_model) <= hi), axis=0)
    band = (binom.ppf(0.0005, K, 0.9) / K, binom.ppf(0.9995, K, 0.9) / K)
    msg = f"{name}: z={np.round(z, 2)}, coverage={cover}, band={band}"
    assert np.all(np.abs(z) < 4.0), msg
    assert np.all((cover >= band[0]) & (cover <= band[1])), msg
    return z, cover, band


@pytest.mark.parametrize("name", ["csac", "rwfm"])
def test_adev_reproduction_fast(name):
    check_adev_case(name, 50)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["uso", "csac", "rafs", "phm", "rwfm"])
def test_adev_reproduction_slow(name):
    check_adev_case(name, 200)


def test_random_run_conditional_variance_monte_carlo():
    # The conditional random-run value: Var(D - tau^2 a_m) / (2 tau^2) = q3 tau^3/20 (a_m the drift at the window
    # centre), for a window at the start of a series started at zero. K = 2000 windows of 2m + 1 samples, seeds 0..K-1;
    # the relative standard error of a variance estimate is sqrt(2/K) = 0.032 and the test allows 4 of them.
    K, m, dt = 2000, 3, 10.0
    tau = m * dt
    q3 = Q3_ONLY.q3
    d = np.empty(K)
    for seed in range(K):
        x = Q3_ONLY.simulate(2 * m + 1, dt, np.random.default_rng(seed))
        d[seed] = x[2 * m, 0] - 2 * x[m, 0] + x[0, 0] - tau**2 * x[m, 2]
    est = np.mean(d**2) / (2 * tau**2)
    assert est / (q3 * tau**3 / 20) == pytest.approx(1.0, abs=4 * np.sqrt(2.0 / K))


# ---------------------------------------------------------------------------------------------
# edf against Monte Carlo (acceptance 2), slow
# ---------------------------------------------------------------------------------------------
def _white_fm_phase(n, tau0, q1, rng):
    """Exactly sampled pure white FM: x_{k+1} = x_k + sqrt(q1 tau0) n_k (the phase is a random walk)."""
    return np.concatenate(([0.0], np.cumsum(np.sqrt(q1 * tau0) * rng.standard_normal(n - 1))))


def _rw_fm_discrete_phase(n, tau0, q2, rng):
    """Discretely sampled RW FM (NIST's process): y_{k+1} = y_k + sqrt(q2 tau0) n_k, x_{k+1} = x_k + tau0 y_k."""
    y = np.concatenate(([0.0], np.cumsum(np.sqrt(q2 * tau0) * rng.standard_normal(n - 2))))
    return np.concatenate(([0.0], np.cumsum(tau0 * y)))


GEN = {
    ("exact", 0): lambda N, rng: _white_fm_phase(N, 1.0, 1e-20, rng),
    ("exact", -2): lambda N, rng: RWFM.simulate(N, 1.0, rng)[:, 0],
    ("nist", 0): lambda N, rng: _white_fm_phase(N, 1.0, 1e-20, rng),
    ("nist", -2): lambda N, rng: _rw_fm_discrete_phase(N, 1.0, 1e-28, rng),
}


def _mc_edf(gen, K, N, ms):
    """Empirical edf 2 E[s2]^2 / Var[s2] of the overlapping ADEV over K runs (seeds 0..K-1)."""
    ms = np.array(ms)
    s2 = np.empty((K, len(ms)))
    for seed in range(K):
        s2[seed] = overlapping_adev(gen(N, np.random.default_rng(seed)), 1.0, ms) ** 2
    return 2.0 * s2.mean(axis=0) ** 2 / s2.var(axis=0, ddof=1)


@pytest.mark.slow
@pytest.mark.parametrize("kind,alpha", [("exact", 0), ("exact", -2), ("nist", 0), ("nist", -2)])
def test_edf_vs_monte_carlo(kind, alpha):
    # K = 2000 runs, N = 1001 phase points, m = 1, 10, 50 (N/m >= 20; the NIST formulae are approximations near
    # the end of the data). The empirical edf is 2 E[s2]^2 / Var[s2]. For a scaled chi-square with nu dof the
    # relative standard error of the empirical edf is about sqrt((2 + 12/nu)/K) (excess kurtosis 12/nu); the test
    # allows 3 of those. "exact": ClockModel.edf against the exactly sampled continuous process. "nist": the
    # Table 5 formula against its own discretely sampled process (white FM: random-walk phase; RW FM: cumulative
    # sum of a discrete random walk of the frequency).
    K, N = 2000, 1001
    ms = [1, 10, 50]
    emp = _mc_edf(GEN[(kind, alpha)], K, N, ms)
    if kind == "exact":
        model = RWFM if alpha == -2 else ClockModel("wfm", 1e-20, 0.0)
        th = model.edf(N, ms, 1.0)
    else:
        th = adev_edf_nist(N, ms, alpha)
    tol = 3.0 * np.sqrt((2.0 + 12.0 / th) / K)
    ratio = emp / th
    print(kind, alpha, "MC/theory", ratio, "tolerance", tol)
    assert np.all(np.abs(ratio - 1.0) < tol), f"{ratio} vs tolerance {tol}"


# ---------------------------------------------------------------------------------------------
# Filter interface
# ---------------------------------------------------------------------------------------------
def test_clock_parameters_and_measurement_names():
    from lunar_odts import measurements as me

    p2 = clock_parameters("sat1", 2)
    p3 = clock_parameters("sat1", 3)
    assert [p.name for p in p2] == ["clk_sat1", "clkd_sat1"]
    assert [p.name for p in p3] == ["clk_sat1", "clkd_sat1", "clka_sat1"]
    assert [p.kind for p in p3] == ["clock_bias", "clock_drift", "clock_drift_rate"]
    with pytest.raises(ValueError):
        clock_parameters("x", 4)
    # the bias names are exactly the keys of the measurement partials (callers unchanged)
    names = (clock_parameters("a")[0].name, clock_parameters("b")[0].name)
    blk = me.crosslink_time_transfer([0.0, 1.0], 1e-6, 2e-6, clock_names=names)
    assert set(blk.partials) == set(names)
    assert blk.partials[names[0]][0] == me.C and blk.partials[names[1]][0] == -me.C
    assert clock_parameters("rx")[0].name == "clk_rx"      # default receiver clock of gnss_pseudorange
