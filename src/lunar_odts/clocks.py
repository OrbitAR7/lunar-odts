"""Clock models, their simulation and the overlapping Allan deviation.

Units: seconds. Clock state x = [b, d] (two-state) or [b, d, a] (three-state): phase (time)
offset b [s], fractional frequency offset d [s/s], frequency drift rate a [1/s]. Spectral
densities: q1 [s], q2 [1/s], q3 [1/s^3]. Time intervals dt, tau [s]. Allan deviations are
dimensionless.

Continuous model (Zucca and Tavella 2005, the standard two- and three-state clock model)
----------------------------------------------------------------------------------------
    db/dt = d + w1,    dd/dt = a + w2,    da/dt = w3,

with independent white noises of two-sided spectral density q1, q2, q3 (E[w_i(t) w_i(t')] =
q_i delta(t - t')): white frequency modulation (FM), random-walk FM and random-run FM. For the
two-state model q3 = 0 and a does not exist.

Discretisation, exact: x_{k+1} = Phi(dt) x_k + w_k with w_k ~ N(0, Q(dt)),

    Phi(dt) = [[1, dt, dt^2/2], [0, 1, dt], [0, 0, 1]]  (upper-left 2x2 for two states),
    Q(dt)   = integral_0^dt Phi(s) diag(q1, q2, q3) Phi(s)^T ds, i.e.
    Q11 = q1 dt + q2 dt^3/3 + q3 dt^5/20,   Q12 = q2 dt^2/2 + q3 dt^4/8,   Q13 = q3 dt^3/6,
    Q22 = q2 dt + q3 dt^3/3,                Q23 = q3 dt^2/2,               Q33 = q3 dt.

The entries are the elementary integrals of the product above (derived here and checked in the
tests by exact rational arithmetic; the printed equations of Zucca and Tavella 2005 could not be
read, see docs/references.bib). Allan variance of the model, for the same normalisation,

    sigma_y^2(tau) = q1/tau + q2 tau/3 + q3 tau^3/20.

The q1 and q2 coefficients are exact for any simulated series (tests: exact rational evaluation of
the variance of the second difference of the discretised phase). The q3 coefficient is conditional:
the Allan variance does not converge for random-run noise (frequency exponent -4). q3 tau^3/20 is
the variance of the second difference of the phase once the drift level a at the window centre is
removed (exact in the tests), i.e. the value conditional on the drift-rate realisation. The
unconditioned Allan variance of a simulated three-state series started at a = 0 grows with the time
since the start: Var a(t) = q3 t adds a(t)^2 tau^2/2 to a window centred at t (for a window at the
start the coefficient is 23/60, not 1/20). Averaged over a 1e5 s series this is about 5e4 times q3
tau^3/20 at tau = 10 s for q3 = 1e-40. ``adev`` returns the conditional form when q3 > 0.

Flicker FM (a flat floor of the Allan deviation) is NOT representable by this model: the sum of a
tau^(-1/2) and a tau^(+1/2) branch has a minimum but not a flat part, and a model fitted through
two anchors dips below a flat stability by a stated factor (see the clock classes). Flicker PM,
white PM and the deterministic drift are not represented either; the deterministic drift enters
through the drift-rate state (its prior is ``drift_rate_sigma``), not through q3.

Estimator and degrees of freedom: NIST SP 1065 (Riley 2008) section 5.2.4 eq. (11) for the overlapping Allan
variance from phase data, and the approximate edf formulae of Table 5 (section 5.4.1) for white FM
and random-walk FM, with chi-square confidence intervals from section 5.3.2, eq. (44)-(45).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from scipy.stats import chi2

__all__ = [
    "ClockModel", "CLOCK_CLASSES", "overlapping_adev", "adev_edf_nist", "adev_interval",
    "second_difference_autocovariance",
    "crossover_q2", "white_fm_q1_from_anchor", "uso_q_from_anchors", "csac_q1_fit",
    "CSAC_ANCHORS", "CSAC_AGING_PER_MONTH", "CSAC_DRIFT_RATE_SIGMA",
]


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------
def _transition3(dt: float) -> np.ndarray:
    return np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])


def _process_noise3(q1: float, q2: float, q3: float, dt: float) -> np.ndarray:
    q11 = q1 * dt + q2 * dt**3 / 3.0 + q3 * dt**5 / 20.0
    q12 = q2 * dt**2 / 2.0 + q3 * dt**4 / 8.0
    q13 = q3 * dt**3 / 6.0
    q22 = q2 * dt + q3 * dt**3 / 3.0
    q23 = q3 * dt**2 / 2.0
    q33 = q3 * dt
    return np.array([[q11, q12, q13], [q12, q22, q23], [q13, q23, q33]])


def _cum0(v: np.ndarray) -> np.ndarray:
    """sum_{i<k} v_i for k = 0..len(v) (leading zero)."""
    return np.concatenate(([0.0], np.cumsum(v)))


@dataclass(frozen=True)
class ClockModel:
    """Two- or three-state clock noise model.

    Attributes
    ----------
    name : str
    q1, q2, q3 : float
        Spectral densities of white FM [s], random-walk FM [1/s] and random-run FM [1/s^3].
        ``q3`` must be 0 for two states.
    n_states : int
        2 or 3.
    notes : str
        Sources and assumptions.
    drift_rate_sigma : float or None
        Prior 1-sigma of the deterministic frequency drift rate [1/s] (the third state, or a
        parameter of a two-state model); not noise and not part of q3.
    """

    name: str
    q1: float
    q2: float
    q3: float = 0.0
    n_states: int = 2
    notes: str = ""
    drift_rate_sigma: float | None = field(default=None)

    def __post_init__(self):
        if self.n_states not in (2, 3):
            raise ValueError("n_states must be 2 or 3")
        if self.q1 < 0 or self.q2 < 0 or self.q3 < 0:
            raise ValueError("spectral densities must be non-negative")
        if self.n_states == 2 and self.q3 != 0.0:
            raise ValueError("a two-state model has q3 = 0")

    def adev(self, tau):
        """Allan deviation sqrt(q1/tau + q2 tau/3 + q3 tau^3/20) at tau [s] (vectorised).

        For q3 > 0 the returned value is the conditional one (conditional on the drift-rate
        realisation): the Allan variance of random-run noise does not converge, and the
        unconditioned ADEV of a simulated series grows with time since the start (module docstring)."""
        t = np.asarray(tau, dtype=float)
        return np.sqrt(self.q1 / t + self.q2 * t / 3.0 + self.q3 * t**3 / 20.0)

    def transition(self, dt: float) -> np.ndarray:
        """State transition Phi(dt), shape (n_states, n_states)."""
        n = self.n_states
        return _transition3(dt)[:n, :n]

    def process_noise(self, dt: float) -> np.ndarray:
        """Discrete process noise Q(dt) [s^2, s, ...], shape (n_states, n_states), see module doc."""
        n = self.n_states
        return _process_noise3(self.q1, self.q2, self.q3, dt)[:n, :n]

    def block(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """(Phi, Q) for a filter step of ``dt`` seconds."""
        return self.transition(dt), self.process_noise(dt)

    def _factor(self, dt: float) -> np.ndarray:
        """Matrix F with F F^T = Q(dt), from the Cholesky factor of the correlation matrix.

        Q spans tens of orders of magnitude between entries; scaling rows and columns by
        sqrt(diag Q) leaves a correlation matrix with unit diagonal. Raises ValueError if Q is
        not positive definite (a zero diagonal entry, or a singular correlation matrix).
        """
        Q = self.process_noise(dt)
        dg = np.diag(Q)
        if not np.all(dg > 0.0):
            raise ValueError(f"{self.name}: Q({dt}) has a zero diagonal entry, not positive definite")
        s = np.sqrt(dg)
        C = Q / np.outer(s, s)
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"{self.name}: Q({dt}) is not positive definite") from exc
        return s[:, None] * L

    def simulate(self, n: int, dt: float, rng: np.random.Generator, x0=None) -> np.ndarray:
        """Simulate ``n`` states at spacing ``dt`` [s]; shape (n, n_states), row 0 is ``x0``.

        Exact discretisation x_{k+1} = Phi x_k + w_k, w_k ~ N(0, Q(dt)). The recursion is solved
        without a Python loop: with the states integrated in turn,
        a_k = a_0 + sum_{i<k} w3_i, d_k = d_0 + dt sum_{i<k} a_i + sum_{i<k} w2_i, and
        b_k = b_0 + dt sum_{i<k} d_i + dt^2/2 sum_{i<k} a_i + sum_{i<k} w1_i (algebraically equal to
        the matrix recursion).
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        ns = self.n_states
        x0 = np.zeros(ns) if x0 is None else np.asarray(x0, dtype=float)
        if x0.shape != (ns,):
            raise ValueError(f"x0 must have shape ({ns},)")
        F = self._factor(dt)
        w = rng.standard_normal((n - 1, ns)) @ F.T
        csum = _cum0
        out = np.empty((n, ns))
        if ns == 3:
            a = x0[2] + csum(w[:, 2])
            d = x0[1] + dt * csum(a[:-1]) + csum(w[:, 1])
            b = x0[0] + dt * csum(d[:-1]) + 0.5 * dt * dt * csum(a[:-1]) + csum(w[:, 0])
            out[:, 2] = a
        else:
            d = x0[1] + csum(w[:, 1])
            b = x0[0] + dt * csum(d[:-1]) + csum(w[:, 0])
        out[:, 0], out[:, 1] = b, d
        return out

    def edf(self, n_phase: int, m, tau0: float):
        """Exact equivalent chi-square degrees of freedom of the overlapping ADEV, two-state model.

        For phase sampled at ``tau0`` from this model (exact discretisation, any q1 and q2, so the
        white-FM and random-walk-FM parts are summed in the covariance) the second differences
        D_k = x_{k+2m} - 2 x_{k+m} + x_k, k = 0..n-1, n = N - 2m, are stationary Gaussian with
        autocovariance gamma(h) (see :func:`second_difference_autocovariance`), zero beyond lag
        2m - 1. The estimate is sigma_hat^2 = sum D_k^2 / (2 n (m tau0)^2), a quadratic form with
        E = tr C / (2 n tau^2) and Var = 2 tr(C^2) / (2 n tau^2)^2, so
        edf = 2 E^2 / Var = (tr C)^2 / tr(C^2), with C the n x n Toeplitz matrix of gamma:
        tr C = n gamma(0), tr C^2 = n gamma(0)^2 + 2 sum_{h=1}^{min(2m-1, n-1)} (n - h) gamma(h)^2.
        Cost O(m) per averaging factor. Requires q3 = 0 (the random-run process is not stationary
        in the second differences) and 1 <= m, 2m <= N - 1.
        """
        if self.q3 != 0.0 or self.n_states != 2:
            raise ValueError("exact edf needs a two-state model (q3 = 0)")
        Q = self.process_noise(tau0)
        ms = np.atleast_1d(np.asarray(m))
        out = np.empty(ms.shape)
        for i, mi in enumerate(ms.ravel()):
            mi = int(mi)
            n = n_phase - 2 * mi
            if mi < 1 or n < 1:
                raise ValueError(f"averaging factor {mi} needs 1 <= m <= (N-1)/2 with N = {n_phase}")
            g = second_difference_autocovariance(Q, mi, tau0)
            h = np.arange(1, min(2 * mi - 1, n - 1) + 1)
            tr2 = n * g[0] ** 2 + 2.0 * np.sum((n - h) * g[h] ** 2)
            out.flat[i] = (n * g[0]) ** 2 / tr2
        return float(out[0]) if np.ndim(m) == 0 else out


def second_difference_autocovariance(Q: np.ndarray, m: int, tau0: float) -> np.ndarray:
    """Autocovariance gamma(h), h = 0..2m-1 [s^2], of D_k = x_{k+2m} - 2 x_{k+m} + x_k.

    ``Q`` is the 2x2 per-step process noise Q(tau0) and ``tau0`` the step [s] of the two-state clock (phase noise w1 and
    frequency noise w2 of one step, correlated). The step noises are independent in time. A noise
    w_i at step i (b_{j} for j > i contains w1_i + (j - 1 - i) tau0 w2_i, from Phi) enters D_k only
    for k <= i <= k + 2m - 1 (for i < k the contribution is linear in j and cancels in the
    second difference), with weights g_i (index relative to k, j = 0..2m-1)

        j < m:   w1: -1,  w2: (1 + j) tau0 ;     j >= m:   w1: +1,  w2: (2m - 1 - j) tau0,

    and gamma(h) = sum_{j=h}^{2m-1} g_j^T Q g_{j-h}. Support: lag 2m - 1.
    """
    j = np.arange(2 * m)
    g = np.empty((2 * m, 2))
    g[:, 0] = np.where(j < m, -1.0, 1.0)
    g[:, 1] = np.where(j < m, (1.0 + j) * tau0, (2 * m - 1.0 - j) * tau0)
    gq = g @ Q
    return np.array([np.sum(gq[h:] * g[: 2 * m - h]) for h in range(2 * m)])


# ---------------------------------------------------------------------------------------------
# Estimator, edf, interval
# ---------------------------------------------------------------------------------------------
def overlapping_adev(x, tau0: float, m):
    """Overlapping Allan deviation from phase samples.

    Parameters
    ----------
    x : array_like (N,)
        Phase (time) samples [s] at interval ``tau0`` [s].
    tau0 : float
    m : int or array of int
        Averaging factors; tau = m tau0. Need 1 <= m and 2m <= N - 1.

    Returns
    -------
    float or ndarray
        sigma_y(m tau0), shape of ``m``. NIST SP 1065 (Riley 2008) eq. (11):
        sigma^2 = sum_{k=0}^{N-2m-1} (x_{k+2m} - 2 x_{k+m} + x_k)^2 / (2 (N - 2m) (m tau0)^2).
        The sum over k is a vectorised array operation; the loop is over ``m`` only.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    N = x.size
    ms = np.atleast_1d(np.asarray(m))
    if not np.issubdtype(ms.dtype, np.integer):
        raise ValueError("averaging factors must be integers")
    out = np.empty(ms.shape)
    for i, mi in enumerate(ms.ravel()):
        mi = int(mi)
        if mi < 1 or 2 * mi > N - 1:
            raise ValueError(f"averaging factor {mi} needs 1 <= m <= (N-1)/2 with N = {N}")
        d = x[2 * mi:] - 2.0 * x[mi:N - mi] + x[:N - 2 * mi]
        out.flat[i] = np.sqrt(np.dot(d, d) / (2.0 * (N - 2 * mi) * (mi * tau0) ** 2))
    return float(out[0]) if np.ndim(m) == 0 else out


def adev_edf_nist(n_phase: int, m, alpha: int):
    """NIST SP 1065 Table 5 approximation of the edf of the overlapping ADEV.

    These are the formulas for discretely sampled power-law noise (for random-walk FM: the phase
    is the cumulative sum of a discrete random walk of the frequency). For the exactly sampled
    continuous process use :meth:`ClockModel.edf`; the two differ by 13 % for random-walk FM
    at m = 1.

    Parameters
    ----------
    n_phase : int
        N, number of phase points.
    m : int or array
        Averaging factor.
    alpha : int
        Frequency-PSD exponent: 0 white FM, -2 random-walk FM; other values raise.

    Notes
    -----
    NIST SP 1065 (Riley 2008), section 5.4.1, Table 5 (the "somewhat simpler empirical
    approximations", valid as approximations; they degrade when N/m is small):

        white FM: edf = [3 (N-1)/(2m) - 2 (N-2)/N] 4 m^2 / (4 m^2 + 5)
        RW FM:    edf = (N-2)/m [(N-1)^2 - 3 m (N-1) + 4 m^2] / (N-3)^2
    """
    N = float(n_phase)
    m = np.asarray(m, dtype=float)
    if alpha == 0:
        out = (3.0 * (N - 1.0) / (2.0 * m) - 2.0 * (N - 2.0) / N) * 4.0 * m * m / (4.0 * m * m + 5.0)
    elif alpha == -2:
        out = (N - 2.0) / m * ((N - 1.0) ** 2 - 3.0 * m * (N - 1.0) + 4.0 * m * m) / (N - 3.0) ** 2
    else:
        raise ValueError("edf implemented for alpha = 0 (white FM) and -2 (random-walk FM) only")
    return float(out) if out.ndim == 0 else out


def adev_interval(adev_hat, edf, confidence: float = 0.9):
    """Two-sided chi-square confidence interval of an Allan deviation (NIST SP 1065 section 5.3.2, eq. 45).

    [adev_hat sqrt(edf / chi2_{(1+c)/2}), adev_hat sqrt(edf / chi2_{(1-c)/2})], with chi2_p the
    p-quantile of the chi-square distribution with ``edf`` degrees of freedom. Returns (lo, hi).
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    a = np.asarray(adev_hat, dtype=float)
    edf = np.asarray(edf, dtype=float)
    lo = a * np.sqrt(edf / chi2.ppf(0.5 * (1.0 + confidence), edf))
    hi = a * np.sqrt(edf / chi2.ppf(0.5 * (1.0 - confidence), edf))
    return lo, hi


# ---------------------------------------------------------------------------------------------
# Clock classes
# ---------------------------------------------------------------------------------------------
def crossover_q2(q1: float, tau_c: float) -> float:
    """q2 = 3 q1 / tau_c^2 [1/s]: the white-FM and RW-FM Allan variances q1/tau and q2 tau/3
    are equal at tau = tau_c (an assumption that fixes the second parameter)."""
    return 3.0 * q1 / tau_c**2


def white_fm_q1_from_anchor(adev: float, tau: float) -> float:
    """q1 = adev^2 tau [s]: white FM passing through ``adev`` at ``tau`` (sigma^2 = q1/tau)."""
    return adev**2 * tau


def uso_q_from_anchors(adev: float, tau_a: float, tau_b: float) -> tuple[float, float]:
    """(q1, q2) such that the model ADEV equals ``adev`` at ``tau_a`` and ``tau_b``.

    Solves the 2x2 linear system q1/tau + q2 tau/3 = adev^2 at tau_a and tau_b.
    """
    s2 = adev**2
    A = np.array([[1.0 / tau_a, tau_a / 3.0], [1.0 / tau_b, tau_b / 3.0]])
    q1, q2 = np.linalg.solve(A, np.array([s2, s2]))
    return float(q1), float(q2)


# Microchip Space CSAC SA.45s datasheet, "Short-Term Stability (Allan Deviation)" table
# (read online by the research notes): tau [s] -> ADEV.
CSAC_ANCHORS = ((1.0, 3.0e-10), (10.0, 1.0e-10), (100.0, 3.0e-11), (1000.0, 1.0e-11))
# Datasheet aging bound "< 9e-10 per month" [fractional frequency per month]; one month = 30 d is
# an assumption of this module.
CSAC_AGING_PER_MONTH = 9.0e-10
CSAC_DRIFT_RATE_SIGMA = CSAC_AGING_PER_MONTH / (30.0 * 86400.0)   # [1/s] = 3.47e-16


def csac_q1_fit(anchors=CSAC_ANCHORS) -> tuple[float, np.ndarray]:
    """Least-squares q1 [s] of ln(adev) against the white-FM law and the log residuals.

    ln adev_i = (1/2) ln q1 - (1/2) ln tau_i, one unknown, so ln q1 = mean(2 ln adev_i + ln tau_i).
    Returns (q1, residuals ln(model) - ln(anchor)).
    """
    tau = np.array([a[0] for a in anchors])
    sig = np.array([a[1] for a in anchors])
    ln_q1 = float(np.mean(2.0 * np.log(sig) + np.log(tau)))
    q1 = float(np.exp(ln_q1))
    res = 0.5 * (ln_q1 - np.log(tau)) - np.log(sig)
    return q1, res


def _build_classes() -> dict[str, ClockModel]:
    q1_csac, _ = csac_q1_fit()
    q2_csac = crossover_q2(q1_csac, 1.0e4)
    csac = ClockModel(
        "csac", q1_csac, q2_csac, 0.0, 2,
        "Microchip Space CSAC SA.45s table (ADEV 3e-10, 1e-10, 3e-11, 1e-11 at 1, 10, 100, 1000 s): "
        "q1 by least squares of ln ADEV on the white-FM law at the four points; q2 = 3 q1/tau_c^2 with "
        "tau_c = 1e4 s (ASSUMPTION: no published values beyond 1000 s). Aging < 9e-10 per month "
        "(3.5e-16 /s) is deterministic drift, carried as drift_rate_sigma, not in q3.",
        CSAC_DRIFT_RATE_SIGMA)
    q1_uso, q2_uso = uso_q_from_anchors(1.0e-13, 1.0, 100.0)
    uso = ClockModel(
        "uso", q1_uso, q2_uso, 0.0, 2,
        "GRAIL USO, ADEV 'below 1e-13 over 1-100 s' (secondary source): q1, q2 chosen so that the "
        "model ADEV is exactly 1e-13 at 1 s and at 100 s. The model then dips to 0.45e-13 at 10 s "
        "(a flat 1e-13 would need flicker FM, not representable) and rises to about 1e-12 at 1e4 s "
        "(ASSUMPTION: not published).",
        None)
    q1_r = white_fm_q1_from_anchor(3.0e-14, 1.0e4)
    rafs = ClockModel(
        "rafs", q1_r, crossover_q2(q1_r, 1.0e5), 0.0, 2,
        "Safran RAFS datasheet '< 3e-14 at 1e4 s': white FM through the anchor, q1 = (3e-14)^2 1e4 s "
        "(the datasheet's typical sigma(1 s) = 3e-12 agrees); the 3e-14 is the typical value, the "
        "datasheet maximum is 5e-14; q2 = 3 q1/tau_c^2 with tau_c = 1e5 s (ASSUMPTION). The datasheet "
        "drift, < 1e-10 per year typical (about 2.7e-13 per day), enters only through the drift-rate "
        "prior in scenario.py.",
        None)
    q1_p = white_fm_q1_from_anchor(7.0e-15, 1.0e4)
    phm = ClockModel(
        "phm", q1_p, crossover_q2(q1_p, 1.0e5), 0.0, 2,
        "SpectraTime PHM (Boving et al. 2009) '< 7e-15 at 1e4 s', flicker floor '< 3e-15', drift "
        "< 1e-15/day: q1 = (7e-15)^2 1e4 s; q2 = 3 q1/tau_c^2 with tau_c = 1e5 s (ASSUMPTION, "
        "justified by the model minimum landing near the stated floor). drift_rate_sigma = 1e-15/86400 "
        "per s taken from the stated drift bound.",
        1.0e-15 / 86400.0)
    return {c.name: c for c in (uso, csac, rafs, phm)}


# Read-only: built once from the anchors above.
CLOCK_CLASSES = MappingProxyType(_build_classes())
