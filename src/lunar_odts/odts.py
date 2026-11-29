"""Orbit-determination and time-synchronisation problem assembly for the consider estimator.

Builds, for a constellation on a uniform epoch grid, the per-step transition quantities Phi, Psi,
G and the measurement partials H_x, H_c, sigma of :mod:`lunar_odts.estimator`, and runs the
square-root information filter (or the covariance form) over the arc. Everything is a deviation from
a *reference trajectory* computed with the filter force model and nominal parameters (clock states
and parameter offsets zero), so the problem is linear covariance analysis (see the module docstring
of :mod:`lunar_odts.estimator` for the estimator and for the consider covariance).

Units: km, km/s, s; MCI axes (ICRF axes, Moon centre); time ``et`` = TDB seconds past J2000.

State vector x, in this order
-----------------------------
For each satellite with an orbit: ``<sat>_x, _y, _z`` [km], ``<sat>_vx, _vy, _vz`` [km/s]; then its
clock states from :func:`lunar_odts.parameters.clock_parameters` (``clk_<sat>`` [s],
``clkd_<sat>`` [s/s]); then the estimated parameters (shared dynamics parameters such as
``srp_scale``, ``k2``, ``pa_rot_*``, ``earth_off_*``, ``C_n_m``; measurement parameters such as
``stn_*``, ``rbias_*``, ``gps_*``). The consider vector c is the concatenation of the
:class:`lunar_odts.estimator.ConsiderGroup` objects (factories in :mod:`lunar_odts.consider`). Any
parameter may be estimated or considered, by configuration. ``ignore_partials`` covers *measurement*
partials only: a measurement partial whose name is in neither x nor c raises unless the name is listed there
with a reason (and a name listed there that is also in x or c raises). A dynamics error source that is not
configured is simply absent from the problem: nothing flags it, because the force model has no list of
parameters to compare against. A name in x or c that reaches neither the transition quantities (a dynamics
parameter or a clock drift rate) nor any measurement partial raises (a typo, a satellite that does not exist, a
station without any measurement) unless it is passed in ``allow_inert``.

Consider parameters are one constant draw over the whole arc: a ``gps_<slot>_x/y/z`` or ``gps_<slot>_clk``
group is a constant offset of that GNSS satellite for days, not an orbit or clock error that varies.
Prior sigmas of the estimated parameters and states must be finite; a state without prior information is only
available through ``OdProblem.run(prior=False)``.

Per-step quantities
-------------------
Between consecutive epochs t_k, t_{k+1} (spacing dt):

* Orbit of satellite s: the state transition matrix Phi_k (6 x 6) and, for every dynamics
  parameter p that is estimated or considered, Psi_k(p) = the response of x_{k+1} to a constant
  offset of p over the step starting from zero deviation. For an estimated p, Phi_k has the column
  Psi_k(p) in the orbit rows of the column of p (the parameter is a state with Phi = 1); for a
  considered p, Psi_k(p) is a column of the Psi matrix.
* Re-anchoring. A single STM over a multi-day arc is badly conditioned to invert. The reference
  orbit is propagated in segments of ``segment_s`` (default 6 h, a whole number of steps): at the
  start of each segment the state continues from the end of the previous one and the STM Phi(t, t_s)
  and the sensitivities S(t, t_s) restart from I and 0. Within a segment

      Phi_k = Phi(t_{k+1}, t_s) Phi(t_k, t_s)^-1   (computed by a linear solve),
      Psi_k = S(t_{k+1}, t_s) - Phi_k S(t_k, t_s),

  which follow from Phi(t_{k+1}, t_s) = Phi_k Phi(t_k, t_s) and the superposition of the
  sensitivities, S(t_{k+1}, t_s) = Phi_k S(t_k, t_s) + Psi_k. Segment boundaries are on the grid, so
  every step lies in exactly one segment and no quantities are chained across a boundary (the first
  step of a segment starts at its anchor, where Phi = I and S = 0).
* Clocks: Phi and Q from :meth:`lunar_odts.clocks.ClockModel.block`; G is a Cholesky factor of Q
  (a state whose Q has a zero diagonal gets no noise column). A drift-rate parameter ``clka_<id>``
  of a two-state clock (estimated or considered) enters the clock transition as the third column of
  the three-state transition, (dt^2/2, dt) on (bias, drift).
* Orbit process noise (optional, default off, ``Satellite.orbit_psd`` = q_a [km^2/s^3]): white
  acceleration noise on each MCI axis, discrete Q = q_a [[dt^3/3, dt^2/2], [dt^2/2, dt]] per axis on
  (position, velocity), G its Cholesky factor. This is the free-particle discretisation: it neglects
  the gravity gradient over dt, relative size about (GM/r^3) dt^2, which is 7.6e-4 at the lowest
  S-ELFO perilune (r = 2848 km, GM = 4902.8 km^3/s^2) for dt = 60 s (and 4e-5 at r = 6000 km).
* Constant parameters: Phi = 1, no noise.

Measurements
------------
:class:`lunar_odts.measurements.MeasurementBlock` objects evaluated on the reference trajectories
with nominal parameters (builders: :func:`lunar_odts.schedule.build_a1` and friends, or
:func:`build_blocks`) give H_x (mapped to the satellite's orbit columns; two satellites for
crosslinks), the parameter partials (to x or c columns by name), sigma, and the predicted values
(residuals in a Monte Carlo are truth minus these). Rows of all blocks are stacked in a sparse
matrix and sorted by epoch; the epoch loop is a loop over epochs (time update, then one measurement
update with all rows of that epoch), vectorised over the rows of the epoch. A partial that is
identically zero (for example the range bias in a range rate) contributes nothing and is skipped
even if its name is in neither x nor c. Memory is rows x (n + n_c) x 8 bytes for the dense rows
of one epoch only; the stacked matrix is sparse.

Outputs: :class:`Snapshot` objects (P_x, S, P_con, group contributions, estimate, cond R) at the
requested epochs, and helpers for position, velocity and clock RSS per satellite.

Prediction to age of data
-------------------------
``run(..., cutoffs=[k, ...])`` keeps a deep copy of the estimator after the update at each cutoff epoch
(``RunResult.cutoff_estimators``); the filter itself continues unaffected, so predictions from several
cutoffs come from one run. :meth:`OdProblem.predict` time-updates such a copy with no measurements, using the
step quantities of the reference arcs after the cutoff, to the ages ``a`` = 0, dt, 2 dt, ... (or a given list of
multiples of dt): at age a the estimator holds

    P_x(a)   = Phi P_x Phi^T + G G^T            (recursion of the c-ignoring filter, no data),
    S(a)     = Phi S + Psi                      (Eq. 2 of the estimator module with H = 0),
    P_con(a) = P_x(a) + S(a) P_cc S(a)^T,

the error covariance of a message built from data up to the cutoff and used a seconds later. The reference
arcs (the epoch grid of the problem) must extend to the last prediction epoch; the problem raises otherwise.
No measurement exists after the cutoff in the prediction, whatever the blocks of the problem hold there.
Consider parameters stay one constant draw; the prediction does not change which parameters are considered.
:meth:`Prediction.block4` gives the 4 x 4 blocks of P_con for (r, c b) and (v, c d) of one satellite in SI units
(m, m/s), the input of :mod:`lunar_odts.sise`.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import re
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from . import constants as _K
from . import measurements as _m
from . import parameters as _par
from . import propagate as _prop
from . import schedule as _sched
from .clocks import ClockModel
from .estimator import ConsiderGroup, ConsiderKF, SRIF
from .forces import ForceModel, Parameter

__all__ = [
    "ReferenceArc", "reference_arc", "reference_arcs", "step_errors", "Satellite", "EstimatedParameter", "OdProblem",
    "Snapshot", "RunResult", "dynamics_parameter", "params_from_deviation", "evaluate_blocks",
    "build_blocks", "orbit_names", "Prediction", "UploadSchedule", "upload_schedule", "satellite_force_params",
]

_ORBIT_SUFFIX = ("x", "y", "z", "vx", "vy", "vz")
_GRAV = re.compile(r"^([CS])_(\d+)_(\d+)$")


def orbit_names(sat: str) -> list[str]:
    """``<sat>_x, _y, _z, _vx, _vy, _vz``."""
    return [f"{sat}_{s}" for s in _ORBIT_SUFFIX]


def dynamics_parameter(name: str) -> Parameter | None:
    """The :class:`Parameter` of a name that enters the orbit dynamics, or None.

    Dynamics parameters: ``srp_scale`` (shared) or ``srp_scale_<sat>`` (the scale of satellite ``sat``
    alone), ``k2``, ``gm_moon``, ``pa_rot_x/y/z``, ``earth_off_x/y/z``, ``sun_off_x/y/z`` and
    ``C_n_m`` / ``S_n_m``. Everything else (stations, GNSS, biases, clocks) is a measurement or clock
    parameter. Whether ``<sat>`` exists is checked by :class:`OdProblem`.
    """
    if name == "srp_scale":
        return _par.srp_scale_parameter()
    if name.startswith(_par.SRP_SCALE_SAT_PREFIX) and len(name) > len(_par.SRP_SCALE_SAT_PREFIX):
        return _par.srp_scale_parameter(name[len(_par.SRP_SCALE_SAT_PREFIX):])
    if name == "k2":
        return _par.k2_parameter()
    if name == "gm_moon":
        return _par.gm_moon_parameter()
    for fac in (_par.pa_rotation_parameters, _par.earth_offset_parameters, _par.sun_offset_parameters):
        for p in fac():
            if p.name == name:
                return p
    g = _GRAV.match(name)
    if g:
        return _par.gravity_parameter(g.group(1), int(g.group(2)), int(g.group(3)))
    return None


def satellite_force_params(params: Mapping[str, float] | None, sat: str) -> dict:
    """``params`` as the force model sees them for satellite ``sat``: ``srp_scale`` is the value of
    ``srp_scale_<sat>`` if that name is present, otherwise the shared ``srp_scale`` if present, otherwise
    absent (nominal 1). Names of other satellites' scales are dropped; everything else is unchanged.

    The force model reads one ``srp_scale``; a constellation with per-satellite scales propagates each
    satellite with its own (truth runs of a Monte Carlo, finite-difference references).
    """
    out = {k: v for k, v in (params or {}).items() if not k.startswith(_par.SRP_SCALE_SAT_PREFIX)}
    own = f"{_par.SRP_SCALE_SAT_PREFIX}{sat}"
    if params and own in params:
        out["srp_scale"] = params[own]
    return out


def params_from_deviation(names: Sequence[str], values) -> dict:
    """``params`` mapping (absolute values) for offsets from nominal: nominal + value.

    Names that are dynamics parameters take their nominal from :func:`dynamics_parameter`
    (``srp_scale`` 1, the others 0); the other names (measurement and clock parameters) have nominal 0.
    """
    out = {}
    for nm, v in zip(names, np.asarray(values, dtype=float)):
        p = dynamics_parameter(nm)
        out[nm] = (p.nominal if p is not None else 0.0) + float(v)
    return out


# ---------------------------------------------------------------------------------------------
# Reference arc with re-anchored step quantities
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ReferenceArc:
    """Reference trajectory of one satellite and its step quantities.

    Attributes
    ----------
    et : (n,) epochs [s]; states : (n, 6) MCI [km, km/s]
    phi_step : (n-1, 6, 6)
        Phi_k = d x(t_{k+1}) / d x(t_k).
    psi_step : (n-1, 6, p)
        Psi_k(p): response of x(t_{k+1}) to a constant offset of parameter p applied over the step.
    parameters : tuple of Parameter (length p)
    segment_steps : int
        Segment length in steps.
    """

    et: np.ndarray
    states: np.ndarray
    phi_step: np.ndarray
    psi_step: np.ndarray
    parameters: tuple
    segment_steps: int

    def cumulative(self, k: int):
        """(Phi(t_k, t_0), S(t_k, t_0)) by chaining the steps: Phi (6, 6), S (6, p)."""
        Phi = np.eye(6)
        S = np.zeros((6, len(self.parameters)))
        for j in range(k):
            S = self.phi_step[j] @ S + self.psi_step[j]
            Phi = self.phi_step[j] @ Phi
        return Phi, S


def reference_arc(force: ForceModel, x0, et, parameters: Sequence[Parameter] = (), segment_s: float = 21600.0,
                  rtol: float = 1.0e-12, fixed_step_s: float | None = None) -> ReferenceArc:
    """Propagate ``x0`` over the uniform grid ``et`` in re-anchored segments (module docstring).

    ``parameters`` are the dynamics parameters whose sensitivities are integrated. ``segment_s`` must
    be a whole number of grid steps. Raises ValueError for a non-uniform grid.

    With ``fixed_step_s`` the integrator takes steps of exactly that length (DOP853 with
    ``first_step = max_step`` and tolerances too loose to shorten any step, see
    :func:`lunar_odts.propagate.propagate`; ``segment_s`` must be a multiple of it). The integration error is then
    a smooth function of the initial state and the parameters, so it cancels between this reference and a
    perturbed run with the same step sequence (truth runs of a Monte Carlo), instead of adding the noise of
    adaptive step selection (about 1e-4 km after 2 days at rtol 1e-12 or 1e-13 on the S-ELFO orbits, the
    size of the filter's own position uncertainty). The variational equations integrated with the same
    steps are the exact derivative of that numerical flow.
    """
    et = np.asarray(et, dtype=float)
    if et.ndim != 1 or len(et) < 2:
        raise ValueError("et must be a one-dimensional grid of at least two epochs")
    dt = et[1] - et[0]
    if not np.allclose(np.diff(et), dt, rtol=0.0, atol=1e-6):
        raise ValueError("the epoch grid must be uniform")
    L = segment_s / dt
    if abs(L - round(L)) > 1e-9 or round(L) < 1:
        raise ValueError(f"segment length {segment_s} s is not a whole number of {dt} s steps")
    L = int(round(L))
    parameters = tuple(parameters)
    if fixed_step_s is None:
        kw = dict(rtol=rtol)
    else:
        if abs(segment_s / fixed_step_s - round(segment_s / fixed_step_s)) > 1e-9:
            raise ValueError("segment_s must be a multiple of fixed_step_s")
        kw = dict(rtol=1e3, atol=1e3, first_step=fixed_step_s, max_step=fixed_step_s)
    n, p = len(et), len(parameters)
    states = np.empty((n, 6))
    states[0] = np.asarray(x0, dtype=float)
    phi_step = np.empty((n - 1, 6, 6))
    psi_step = np.empty((n - 1, 6, p))
    k0 = 0
    while k0 < n - 1:
        k1 = min(k0 + L, n - 1)
        res = _prop.propagate(states[k0], et[k0], et[k0:k1 + 1], force, stm=True, sensitivities=parameters, **kw)
        states[k0:k1 + 1] = res.states
        A, B = res.phi[:-1], res.phi[1:]
        # Phi_k = B A^-1, i.e. Phi_k^T = A^-T B^T
        Phi_k = np.linalg.solve(A.transpose(0, 2, 1), B.transpose(0, 2, 1)).transpose(0, 2, 1)
        phi_step[k0:k1] = Phi_k
        if p:
            psi_step[k0:k1] = res.sens[1:] - Phi_k @ res.sens[:-1]
        k0 = k1
    return ReferenceArc(et.copy(), states, phi_step, psi_step, parameters, L)


# ---------------------------------------------------------------------------------------------
# Two-pass reference arcs for several satellites, parallel over (satellite, segment)
# ---------------------------------------------------------------------------------------------
# Module-level spec read by the forked workers (nothing large is pickled on the way in).
_ARC_SPEC: dict = {}


def _arc_states_task(i: int) -> np.ndarray:
    """Pass 1 of :func:`reference_arcs`: the state of satellite ``i`` at every grid epoch (n, 6) [km, km/s]."""
    sp = _ARC_SPEC
    return _prop.propagate(sp["x0"][i], sp["et"][0], sp["et"], sp["force"], rtol=sp["state_rtol"]).states


def _arc_segment_task(job):
    """Pass 2 of :func:`reference_arcs`: (phi_step, psi_step) of segment ``(i, k0, k1)`` from the pass-1 state at k0."""
    i, k0, k1 = job
    sp = _ARC_SPEC
    et, params = sp["et"], sp["params"][i]
    res = _prop.propagate(sp["states"][i][k0], et[k0], et[k0:k1 + 1], sp["force"], stm=True, sensitivities=params,
                          rtol=sp["rtol"])
    A, B = res.phi[:-1], res.phi[1:]
    Phi_k = np.linalg.solve(A.transpose(0, 2, 1), B.transpose(0, 2, 1)).transpose(0, 2, 1)
    psi = res.sens[1:] - Phi_k @ res.sens[:-1] if params else np.empty((k1 - k0, 6, 0))
    return Phi_k, psi


def _arc_map(func, jobs: list, workers: int) -> list:
    if workers <= 1 or len(jobs) <= 1:
        return [func(j) for j in jobs]
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        return pool.map(func, jobs, chunksize=1)


def reference_arcs(force: ForceModel, x0_list: Sequence, et, params_list: Sequence[Sequence[Parameter]],
                   segment_s: float = 21600.0, rtol: float = 1.0e-12, workers: int = 1,
                   state_rtol: float | None = None) -> list[ReferenceArc]:
    """Reference arcs of several satellites on the uniform grid ``et``, parallel over (satellite, segment).

    Same fields and shapes as :func:`reference_arc` (re-anchored step quantities Phi_k, Psi_k over segments of
    ``segment_s`` [s], a whole number of grid steps; ``params_list[i]`` are the dynamics parameters of satellite i),
    but computed in two passes so that the work splits into many more tasks than satellites:

    1. one task per satellite: the state alone (no STM, no sensitivities) over the whole grid with DOP853 at ``rtol``;
       the states at every grid epoch are the ``states`` of the arc (one continuous integration, as in the single
       pass);
    2. one task per (satellite, segment): from the pass-1 state at the segment start, state + STM + sensitivities
       over that segment exactly as :func:`reference_arc` does for one segment; only Phi_k and Psi_k are kept.

    Differences from :func:`reference_arc`: each segment starts from the pass-1 state instead of from its own
    previous segment's end state, so the two results differ by the integration error of the adaptive state
    (about 1e-6 km or less on the arcs tested, see tests), and the pass-2 state of a segment is discarded.
    ``fixed_step_s`` is not supported (use :func:`reference_arc`).

    Accuracy of the states: the state-only pass 1 has no STM or sensitivity components in its error control, so at
    the same ``rtol`` it takes longer steps than the single pass and its states are less accurate: measured on a
    12 h S-ELFO arc with perilune radius 3200 km, 8.9e-6 km from the single-pass states (8.4e-6 km from a state-only
    run at rtol 1e-13, 4.9e-7 km for the single pass), 3e-8 km on the 16300 km orbit. Phi_k and Psi_k are not
    affected (up to 2e-11 and 3e-8 relative to the single pass). ``state_rtol`` sets the tolerance of pass 1 alone;
    its default is ``rtol / 10`` (1e-13 for the default rtol), which brings the states to 4.7e-8 km from the single-pass
    states for about 0.1 s more per 12 h arc.

    Determinism: every task depends only on its inputs, never on the number of workers or on scheduling, so the
    result is bit-identical for every ``workers`` (1 runs in-process). Tasks are dispatched in the order satellite
    by satellite, segments in time order (cost is not known in advance), one task per dispatch (``chunksize=1``).

    ``workers`` > 1 uses a fork-context ``multiprocessing.Pool`` per pass. Workers inherit the BLAS thread cap
    only if it is set before the pool is created: call :func:`lunar_odts.scenario.limit_threads` first (nothing is
    capped here). Memory per worker: the force model is shared copy-on-write; a task holds one segment's STM and
    sensitivities, 8 * (steps + 1) * 6 * (6 + p) bytes for the adaptive solver output at the epochs requested,
    plus the solver's own working set.
    """
    et = np.asarray(et, dtype=float)
    if et.ndim != 1 or len(et) < 2:
        raise ValueError("et must be a one-dimensional grid of at least two epochs")
    dt = et[1] - et[0]
    if not np.allclose(np.diff(et), dt, rtol=0.0, atol=1e-6):
        raise ValueError("the epoch grid must be uniform")
    L = segment_s / dt
    if abs(L - round(L)) > 1e-9 or round(L) < 1:
        raise ValueError(f"segment length {segment_s} s is not a whole number of {dt} s steps")
    L = int(round(L))
    if workers < 1:
        raise ValueError("workers must be at least 1")
    n_sat = len(x0_list)
    if len(params_list) != n_sat:
        raise ValueError("params_list needs one parameter sequence per satellite")
    params = [tuple(p) for p in params_list]
    n = len(et)
    x0 = [np.asarray(x, dtype=float) for x in x0_list]
    try:
        _ARC_SPEC.clear()
        _ARC_SPEC.update(force=force, x0=x0, et=et, rtol=rtol, state_rtol=rtol / 10.0 if state_rtol is None else state_rtol)
        states = _arc_map(_arc_states_task, list(range(n_sat)), workers)
        _ARC_SPEC.update(states=states, params=params)
        jobs = [(i, k0, min(k0 + L, n - 1)) for i in range(n_sat) for k0 in range(0, n - 1, L)]
        out = _arc_map(_arc_segment_task, jobs, workers)
    finally:
        _ARC_SPEC.clear()
    arcs = []
    pos = 0
    for i in range(n_sat):
        phi_step = np.empty((n - 1, 6, 6))
        psi_step = np.empty((n - 1, 6, len(params[i])))
        for k0 in range(0, n - 1, L):
            k1 = min(k0 + L, n - 1)
            phi_step[k0:k1], psi_step[k0:k1] = out[pos]
            pos += 1
        arcs.append(ReferenceArc(et.copy(), states[i], phi_step, psi_step, params[i], L))
    return arcs


def step_errors(arc: ReferenceArc, force: ForceModel, indices: Sequence[int], rtol: float = 1.0e-12):
    """Errors of Phi_k and Psi_k against direct one-step propagations.

    For each step index k a propagation from the reference state at t_k to t_{k+1} (STM and
    sensitivities from zero) gives Phi and Psi directly. Returns ``(err_phi, err_psi, err_floor)``:

    * ``err_phi`` (len(indices),): ||Phi_k - Phi_direct||_F / ||Phi_direct||_F.
    * ``err_psi`` (len(indices), p): per parameter column, ||Psi_k - Psi_direct|| / ||Psi_direct||
      (0 where both vanish, for example the SRP in shadow).
    * ``err_floor`` (len(indices), p): the same difference divided by ||S(t_{k+1}, t_a)||, the
      sensitivity of the segment (anchor t_a) from which Psi_k is differenced.

    ``err_psi`` is large for a reason that is not an error of the filter: Psi_k = S(t_{k+1}, t_a) -
    Phi_k S(t_k, t_a) is a difference of two numbers that are about (t_k - t_a)^2/dt^2 times larger
    (up to 1e5 for 6 h segments and 60 s steps), each carrying the integration error of S, and the
    chain S_{k+1} = Phi_k S_k + Psi_k reproduces the computed S exactly (telescoping), so
    the error that enters the filter is the integration error of S, which ``err_floor`` measures.
    """
    L = arc.segment_steps
    ep, es, ef = [], [], []
    for k in indices:
        res = _prop.propagate(arc.states[k], arc.et[k], arc.et[k:k + 2], force, stm=True,
                              sensitivities=arc.parameters, rtol=rtol)
        ep.append(np.linalg.norm(arc.phi_step[k] - res.phi[1]) / np.linalg.norm(res.phi[1]))
        p = len(arc.parameters)
        if p:
            a = (k // L) * L
            S = np.zeros((6, p))
            for j in range(a, k + 1):
                S = arc.phi_step[j] @ S + arc.psi_step[j]
            d = np.linalg.norm(arc.psi_step[k] - res.sens[1], axis=0)
            ref = np.linalg.norm(res.sens[1], axis=0)
            es.append(np.where(ref > 0.0, d / np.where(ref > 0.0, ref, 1.0), 0.0))
            sn = np.linalg.norm(S, axis=0)
            ef.append(np.where(sn > 0.0, d / np.where(sn > 0.0, sn, 1.0), 0.0))
    z = np.zeros((len(indices), 0))
    return np.array(ep), (np.array(es) if es else z), (np.array(ef) if ef else z)


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Satellite:
    """One satellite of the problem.

    Attributes
    ----------
    name : str
    x0 : (6,) or None
        Reference MCI state at the first epoch [km, km/s]; None for a clock-only participant.
    sigma_orbit : (6,)
        Prior 1-sigma of the orbit state [km, km/s] (ignored without an orbit).
    clock : ClockModel or None
        Process-noise model of the satellite clock; None for no clock state.
    sigma_clock : sequence
        Prior 1-sigma of the clock states [s, s/s (, 1/s)], one per state of ``clock``.
    orbit_psd : float
        White-acceleration PSD q_a [km^2/s^3] per axis; 0 for no orbit process noise.
    """

    name: str
    x0: np.ndarray | None = None
    sigma_orbit: Sequence[float] = (0.01, 0.01, 0.01, 1e-6, 1e-6, 1e-6)
    clock: ClockModel | None = None
    sigma_clock: Sequence[float] = ()
    orbit_psd: float = 0.0


@dataclass(frozen=True)
class EstimatedParameter:
    """A parameter in the state vector with prior 1-sigma ``sigma`` (units of the parameter)."""

    name: str
    sigma: float


@dataclass
class Snapshot:
    """Estimator outputs at one epoch (physical units).

    estimate (n, n_rhs); P_x, P_con (n, n); S (n, n_c); contributions {group: (n, n)}; cond_R is the
    condition number of the scaled R (None for the covariance form).
    """

    index: int
    et: float
    estimate: np.ndarray
    P_x: np.ndarray
    S: np.ndarray
    P_con: np.ndarray
    contributions: dict
    cond_R: float | None


@dataclass
class RunResult:
    """Outputs of :meth:`OdProblem.run`: snapshots at the requested epochs, residual sums of squares
    per measurement epoch (n_epochs, n_rhs; zero where there are no rows), the final estimator and
    ``cutoff_estimators``: {epoch index: deep copy of the estimator after the update at that epoch}
    for the requested ``cutoffs`` (input of :meth:`OdProblem.predict`)."""

    snapshots: list
    rss: np.ndarray
    estimator: object
    cutoff_estimators: dict | None = None


@dataclass
class Prediction:
    """Covariance prediction from one cutoff to ages ``ages`` (see the module docstring).

    Attributes
    ----------
    cutoff : int, et_cutoff : float
        Epoch index and epoch [s] of the data cutoff.
    ages : (na,) [s]; et : (na,) [s]; index : (na,) epoch indices of the problem grid.
    P_x : (na, n, n), S : (na, n, n_c), P_con : (na, n, n); contributions {group: (na, n, n)};
    estimate : (na, n, n_rhs); all in the physical units of the states.
    names_x : tuple of str
    sat_index : {satellite: dict of index arrays} used by :meth:`block4`.
    """

    cutoff: int
    et_cutoff: float
    ages: np.ndarray
    et: np.ndarray
    index: np.ndarray
    P_x: np.ndarray
    S: np.ndarray
    P_con: np.ndarray
    contributions: dict
    estimate: np.ndarray
    names_x: tuple
    sat_index: dict

    def block4(self, sat: str, kind: str = "pos", which: str = "con") -> np.ndarray:
        """4 x 4 blocks (na, 4, 4) of the covariance of (r, c b) (``kind="pos"``, units m^2) or (v, c d)
        (``kind="vel"``, (m/s)^2) of satellite ``sat``; b is the clock bias [s], d its drift [s/s], c the speed of light.

        ``which`` is ``"con"`` (P_con, the true error covariance) or ``"x"`` (the filter's own P_x). The
        error is that of the estimate (truth minus estimate); the broadcast error has the same covariance
        because the sign does not matter for a zero-mean Gaussian. Raises if the satellite has no orbit, no
        clock (position) or no two-state-or-larger clock (velocity)."""
        info = self.sat_index[sat]
        if kind == "pos":
            i = info["orbit"][:3]
            j = info["clock"][0:1]
        elif kind == "vel":
            i = info["orbit"][3:]
            j = info["clock"][1:2]
        else:
            raise ValueError("kind must be 'pos' or 'vel'")
        if len(i) == 0 or len(j) == 0:
            raise ValueError(f"satellite {sat} lacks the orbit or clock states needed for kind {kind!r}")
        P = {"con": self.P_con, "x": self.P_x}[which]
        idx = np.concatenate([i, j])
        scale = np.array([1.0e3, 1.0e3, 1.0e3, _K.C_KM_S * 1.0e3])
        return P[:, idx][:, :, idx] * np.outer(scale, scale)[None]


@dataclass(frozen=True)
class UploadSchedule:
    """Message held by a user at each epoch of a window (see :func:`upload_schedule`).

    ``et`` (m,) epochs [s]; ``cutoff`` (m,) data cutoff time [s] of the message in use; ``age`` (m,) = et - cutoff [s]
    (includes the latency); ``cutoffs`` the distinct cutoff times (may start before the window)."""

    et: np.ndarray
    cutoff: np.ndarray
    age: np.ndarray
    cutoffs: np.ndarray


def upload_schedule(window_start: float, cadence_s: float, latency_s: float = 0.0, window_s: float = 86400.0,
                    step_s: float = 60.0, origin: float | None = None) -> UploadSchedule:
    """Cutoffs every ``cadence_s`` [s] and the age of the message a user holds at each epoch of a window.

    A message built from data up to the cutoff t_c = origin + j U (U the cadence, j an integer; ``origin``
    defaults to ``window_start``) is valid from t_c + L (L the latency). At epoch t the user holds the message of the
    latest cutoff with t_c + L <= t, so its age is a(t) = t - t_c in [L, L + U). Epochs of the window with
    t - L < origin hold the message of the previous cutoff origin - U (steady-state schedule). The window epochs are
    ``window_start + step_s * (0, 1, ...)`` strictly before ``window_start + window_s``.
    """
    if cadence_s <= 0.0 or latency_s < 0.0 or window_s <= 0.0 or step_s <= 0.0:
        raise ValueError("cadence, window and step must be positive and the latency non-negative")
    o = window_start if origin is None else origin
    et = window_start + step_s * np.arange(int(np.ceil(window_s / step_s - 1e-9)))
    j = np.floor((et - latency_s - o) / cadence_s + 1e-12)
    cutoff = o + cadence_s * j
    return UploadSchedule(et, cutoff, et - cutoff, np.unique(cutoff))


# ---------------------------------------------------------------------------------------------
# Measurement evaluation helpers
# ---------------------------------------------------------------------------------------------
def build_blocks(ctx, et, states: Mapping[str, np.ndarray], names: Sequence[str], a1: bool = False,
                 a2: bool = False, a3: bool = False, a4: bool = False, hours_per_day: float = 8.0,
                 **budget) -> list:
    """Measurement blocks of the chosen architectures on the reference states (nominal parameters).

    ``states`` maps satellite name -> (n, 6) reference states on ``et``; ``names`` fixes the order
    (and the antenna scheduling priority) of the satellites. ``budget`` goes to the GNSS link budget
    (A2). Returns the concatenation of :func:`lunar_odts.schedule.build_a1` .. ``build_a4``.
    """
    sl = [np.asarray(states[nm]) for nm in names]
    blocks = []
    if a1:
        blocks += _sched.build_a1(ctx, et, sl, list(names), hours_per_day)[0]
    if a2:
        blocks += _sched.build_a2(ctx, et, sl, list(names), None, **budget)
    if a3:
        blocks += _sched.build_a3(et, sl, list(names))
    if a4:
        blocks += _sched.build_a4(ctx, et, sl, list(names))
    return blocks


def evaluate_blocks(blocks: Sequence[_m.MeasurementBlock], ctx, et, states: Mapping[str, np.ndarray],
                    params: Mapping[str, float] | None = None, clocks: Mapping[str, np.ndarray] | None = None) -> list:
    """Re-evaluate the values of ``blocks`` on other trajectories, parameters and clocks.

    The rows (epochs) of every block are those of the block; only the values change. ``states``
    maps satellite name -> (n, 6) states on the grid ``et``; ``params`` is the absolute-value mapping
    of the force and measurement models (see :func:`params_from_deviation`); ``clocks`` maps
    satellite name -> (n,) clock bias [s] (default 0). Used to form the truth data of a Monte Carlo
    run; with nominal ``params``, zero clocks and the reference states it reproduces ``block.value``.
    Returns a list of arrays, one per block.
    """
    et = np.asarray(et, dtype=float)
    clocks = clocks or {}
    out = []
    for blk in blocks:
        idx = np.rint((blk.et - et[0]) / (et[1] - et[0])).astype(int)
        if not np.allclose(et[idx], blk.et, rtol=0.0, atol=1e-6):
            raise ValueError("block epochs are not on the grid")
        sat = blk.participants[0]
        kind = blk.kind
        if kind in ("range", "range_rate"):
            x = np.asarray(states[sat])[idx]
            stn = blk.participants[1]
            earth = {s.name: s for s in ctx.earth_stations}
            lunar = {s.name: s for s in ctx.lunar_stations}
            if stn in earth:
                fn = _m.earth_range if kind == "range" else _m.earth_range_rate
                v = fn(blk.et, x, earth[stn], ctx.earth, ctx.itrf, params, sat=sat).value
            elif stn in lunar:
                fn = _m.lunar_range if kind == "range" else _m.lunar_range_rate
                v = fn(blk.et, x, lunar[stn], ctx.rot_pa, ctx.pa_to_me, params, sat=sat).value
            else:
                raise ValueError(f"unknown station {stn}")
        elif kind == "pseudorange":
            x = np.asarray(states[sat])[idx]
            clk = np.asarray(clocks[sat])[idx] if sat in clocks else 0.0
            v = _m.gnss_pseudorange(blk.et, x, ctx.constellation, blk.participants[1], ctx.earth, params,
                                    clock_rx_s=clk, clock_name=f"clk_{sat}", sigma_km=blk.sigma, sat=sat).value
        elif kind == "crosslink_range":
            j = blk.participants[1]
            v = _m.crosslink_range(blk.et, np.asarray(states[sat])[idx], np.asarray(states[j])[idx]).value
        elif kind == "time_transfer":
            j = blk.participants[1]
            ci = np.asarray(clocks[sat])[idx] if sat in clocks else 0.0
            cj = np.asarray(clocks[j])[idx] if j in clocks else 0.0
            v = _m.crosslink_time_transfer(blk.et, ci, cj).value
        else:
            raise ValueError(f"unknown block kind {kind}")
        out.append(np.asarray(v, dtype=float))
    return out


# ---------------------------------------------------------------------------------------------
# Problem
# ---------------------------------------------------------------------------------------------
def _noise_factor(Q: np.ndarray) -> np.ndarray:
    """G with G G^T = Q, one column per state with a positive Q diagonal; zero columns are dropped.

    A state with Q_ii = 0 must have zero row and column (raises otherwise). The factor is the
    Cholesky factor of the correlation matrix scaled back by sqrt(diag Q), which is well
    conditioned for states of very different units.
    """
    d = np.diag(Q)
    keep = np.flatnonzero(d > 0.0)
    drop = np.flatnonzero(d <= 0.0)
    if drop.size and np.any(Q[drop, :] != 0.0):
        raise ValueError("process noise with a zero variance but non-zero covariance")
    s = np.sqrt(d[keep])
    C = Q[np.ix_(keep, keep)] / np.outer(s, s)
    L = np.linalg.cholesky(C)
    G = np.zeros((Q.shape[0], keep.size))
    G[keep] = s[:, None] * L
    return G


class OdProblem:
    """Assembled covariance-analysis problem (module docstring).

    Parameters
    ----------
    force : ForceModel
        Filter force model (reference trajectories, sensitivities).
    et : (n,) ndarray
        Uniform epoch grid [s]; the prior is at ``et[0]``.
    satellites : sequence of :class:`Satellite`
    blocks : sequence of MeasurementBlock, or callable ``(states_by_sat) -> blocks``
        The measurement blocks on the grid, or a function that builds them from the reference
        states ``{name: (n, 6)}`` (the reference trajectories are computed first).
    estimated : sequence of :class:`EstimatedParameter`
        Parameters in the state vector (after the satellite states).
    groups : sequence of ConsiderGroup
        Consider groups.
    ignore_partials : mapping name -> reason
        Measurement-partial names that are neither estimated nor considered, ignored deliberately
        (measurement partials only, module docstring). A name also in x or c raises.
    allow_inert : bool or collection of str
        Names in x or c that reach no transition quantity and no measurement partial are an error
        unless listed here (or True for all); the state is then inert (its estimate stays at the prior).
    segment_s, rtol, fixed_step_s : see :func:`reference_arc`.
    arcs : mapping name -> ReferenceArc, optional
        Precomputed arcs (must hold the sensitivities of every dynamics parameter in x and c that applies to the
        satellite, in the order of :attr:`dynamics_parameters` and see :meth:`arc_parameters`); computed otherwise.

    Per-satellite SRP scale. A dynamics parameter ``srp_scale_<sat>`` is the SRP scale of satellite ``sat`` alone:
    only the reference arc of ``sat`` carries its sensitivity (d x / d eta of that satellite, the same quantity as
    ``srp_scale``), so the Psi column (consider) or the Phi column (estimated) is zero for the orbit rows of every other
    satellite. ``<sat>`` must be a satellite of the problem with an orbit; the shared ``srp_scale`` cannot be
    combined with per-satellite names (ValueError). Truth runs use :func:`satellite_force_params`.
    """

    def __init__(self, force: ForceModel, et, satellites: Sequence[Satellite], blocks, estimated=(), groups=(),
                 ignore_partials: Mapping[str, str] | None = None, segment_s: float = 21600.0,
                 rtol: float = 1.0e-12, arcs: Mapping[str, ReferenceArc] | None = None,
                 fixed_step_s: float | None = None, allow_inert=False):
        self.force = force
        self.et = np.asarray(et, dtype=float)
        self.n_epochs = len(self.et)
        if self.n_epochs < 2:
            raise ValueError("need at least two epochs")
        self.dt = float(self.et[1] - self.et[0])
        if not np.allclose(np.diff(self.et), self.dt, rtol=0.0, atol=1e-6):
            raise ValueError("the epoch grid must be uniform")
        self.satellites = tuple(satellites)
        snames = [s.name for s in self.satellites]
        if len(set(snames)) != len(snames):
            raise ValueError("repeated satellite names")
        self.groups = tuple(groups)
        self.estimated = tuple(estimated)
        self.ignore_partials = dict(ignore_partials or {})
        self._allow_inert = allow_inert

        # ---- state layout --------------------------------------------------------------
        names_x, sig, self._orbit_slice, self._clock_slice = [], [], {}, {}
        for s in self.satellites:
            if s.x0 is not None:
                self._orbit_slice[s.name] = slice(len(names_x), len(names_x) + 6)
                names_x += orbit_names(s.name)
                sig += list(np.broadcast_to(np.asarray(s.sigma_orbit, dtype=float), (6,)))
            if s.clock is not None:
                ns = s.clock.n_states
                if len(s.sigma_clock) != ns:
                    raise ValueError(f"satellite {s.name}: sigma_clock needs {ns} values")
                self._clock_slice[s.name] = slice(len(names_x), len(names_x) + ns)
                names_x += [p.name for p in _par.clock_parameters(s.name, ns)]
                sig += list(map(float, s.sigma_clock))
        for p in self.estimated:
            names_x.append(p.name)
            sig.append(float(p.sigma))
        self.names_x = tuple(names_x)
        self.sigma_prior = np.array(sig, dtype=float)
        if not np.all(np.isfinite(self.sigma_prior)) or not np.all(self.sigma_prior > 0.0):
            raise ValueError("prior sigmas must be finite and positive (use run(prior=False) for information without a prior)")
        self.n = len(self.names_x)
        self.names_c = tuple(nm for g in self.groups for nm in g.names)
        self.n_c = len(self.names_c)
        self._ix = {nm: i for i, nm in enumerate(self.names_x)}
        self._ic = {nm: i for i, nm in enumerate(self.names_c)}
        for nm in self.names_c + tuple(p.name for p in self.estimated):
            if nm.startswith("clka_"):
                sat = next((s for s in self.satellites if s.name == nm[5:]), None)
                if sat is None or sat.clock is None or sat.clock.n_states != 2:
                    raise ValueError(f"{nm}: needs the satellite {nm[5:]} with a two-state clock")
        if len(self._ix) != self.n:
            raise ValueError("repeated state names")
        both = sorted(set(self.ignore_partials) & (set(self._ix) | set(self._ic)))
        if both:
            raise ValueError(f"names in ignore_partials that are also estimated or considered: {both}")

        # ---- reference arcs ------------------------------------------------------------
        dyn = [dynamics_parameter(nm) for nm in self.names_x + self.names_c]
        self.dynamics_parameters = tuple(p for p in dyn if p is not None)
        orb = [s for s in self.satellites if s.x0 is not None]
        pref = _par.SRP_SCALE_SAT_PREFIX
        srp_sat = {p.name: p.name[len(pref):] for p in self.dynamics_parameters if p.name != "srp_scale" and p.name.startswith(pref)}
        for nm, sat in srp_sat.items():
            if sat not in {s.name for s in orb}:
                raise ValueError(f"{nm}: satellite {sat!r} does not exist or has no orbit")
        if srp_sat and any(p.name == "srp_scale" for p in self.dynamics_parameters):
            raise ValueError("the shared srp_scale and per-satellite srp_scale_<sat> cannot be combined")
        self._pname = [p.name for p in self.dynamics_parameters]
        self.arcs = {}
        self._arc_pnames = {}
        for s in orb:
            ps = tuple(p for p in self.dynamics_parameters if p.name not in srp_sat or srp_sat[p.name] == s.name)
            self._arc_pnames[s.name] = [p.name for p in ps]
            if arcs is not None and s.name in arcs:
                a = arcs[s.name]
                if tuple(p.name for p in a.parameters) != tuple(p.name for p in ps):
                    raise ValueError("precomputed arc has other sensitivity parameters")
                self.arcs[s.name] = a
            else:
                self.arcs[s.name] = reference_arc(force, s.x0, self.et, ps, segment_s, rtol, fixed_step_s)
        self.reference_states = {nm: a.states for nm, a in self.arcs.items()}
        # per satellite: (column of the arc's sensitivities, column of x or c) pairs
        self._dyn_x = {s: [(pn.index(nm), self._ix[nm]) for nm in self.names_x if nm in pn] for s, pn in self._arc_pnames.items()}
        self._dyn_c = {s: [(pn.index(nm), self._ic[nm]) for nm in self.names_c if nm in pn] for s, pn in self._arc_pnames.items()}

        # ---- constant parts of the step quantities -------------------------------------
        self._Phi0 = np.eye(self.n)
        self._Psi0 = np.zeros((self.n, self.n_c))
        Gcols = []
        dt = self.dt
        for s in self.satellites:
            if s.clock is not None:
                sl = self._clock_slice[s.name]
                Phi, Q = s.clock.block(dt)
                self._Phi0[sl, sl] = Phi
                F = _noise_factor(Q)
                Gc = np.zeros((self.n, F.shape[1]))
                Gc[sl] = F
                Gcols.append(Gc)
                a = f"clka_{s.name}"
                if s.clock.n_states == 2:       # a three-state clock has its own drift-rate state
                    col = np.array([dt * dt / 2.0, dt])
                    if a in self._ix:
                        self._Phi0[sl, self._ix[a]] = col
                    if a in self._ic:
                        self._Psi0[sl, self._ic[a]] = col
            if s.x0 is not None and s.orbit_psd > 0.0:
                osl = self._orbit_slice[s.name]
                q = s.orbit_psd
                Q2 = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
                F2 = np.linalg.cholesky(Q2)
                Gc = np.zeros((self.n, 6))
                for ax in range(3):
                    Gc[np.ix_([osl.start + ax, osl.start + 3 + ax], [2 * ax, 2 * ax + 1])] = F2
                Gcols.append(Gc)
        self._G = np.hstack(Gcols) if Gcols else np.zeros((self.n, 0))

        # ---- measurements ----------------------------------------------------------------
        if callable(blocks):
            blocks = blocks(self.reference_states)
        self.blocks = list(blocks)
        self._assemble_rows()
        reach = self._used_partials | {p.name for p in self.dynamics_parameters} | \
            {nm for nm in self.names_x + self.names_c if nm.startswith("clka_")}
        candidates = list(self.names_c) + [p.name for p in self.estimated]
        inert = [nm for nm in candidates if nm not in reach]
        if inert and self._allow_inert is not True:
            inert = [nm for nm in inert if nm not in set(self._allow_inert or ())]
            if inert:
                raise ValueError(f"names in x or c that reach no transition quantity and no measurement partial: {inert} "
                                 "(typo, missing satellite or no measurement; pass allow_inert to accept)")

    # -- layout helpers -----------------------------------------------------------------------
    def arc_parameters(self, sat: str) -> tuple:
        """Names of the sensitivities of ``sat``'s reference arc: the dynamics parameters in x and c except the SRP
        scales of other satellites, in the order of :attr:`dynamics_parameters`."""
        return tuple(self._arc_pnames[sat])

    def index(self, names) -> np.ndarray:
        """Positions of the state ``names`` in the state vector."""
        return np.array([self._ix[nm] for nm in names], dtype=int)

    def orbit_indices(self, sat: str) -> np.ndarray:
        """Indices of the six orbit states of ``sat``."""
        s = self._orbit_slice[sat]
        return np.arange(s.start, s.stop)

    def clock_indices(self, sat: str) -> np.ndarray:
        """Indices of the clock states of ``sat``."""
        s = self._clock_slice[sat]
        return np.arange(s.start, s.stop)

    def position_rss(self, P: np.ndarray, sat: str) -> float:
        """sqrt(trace of the 3x3 position block of P) [km] of satellite ``sat``."""
        i = self.orbit_indices(sat)[:3]
        return float(np.sqrt(np.trace(P[np.ix_(i, i)])))

    def velocity_rss(self, P: np.ndarray, sat: str) -> float:
        """sqrt(trace of the 3x3 velocity block of P) [km/s]."""
        i = self.orbit_indices(sat)[3:]
        return float(np.sqrt(np.trace(P[np.ix_(i, i)])))

    def clock_rss(self, P: np.ndarray, sat: str) -> float:
        """Square root of the clock bias variance P[bias, bias] [s] of ``sat`` (the time error)."""
        i = self.clock_indices(sat)[0]
        return float(np.sqrt(P[i, i]))

    # -- step quantities ----------------------------------------------------------------------
    def step_matrices(self, k: int):
        """(Phi, Psi, G) for the step from epoch k to k+1, in physical units."""
        Phi = self._Phi0.copy()
        Psi = self._Psi0.copy()
        for name, arc in self.arcs.items():
            osl = self._orbit_slice[name]
            Phi[osl, osl] = arc.phi_step[k]
            for pi, col in self._dyn_x[name]:
                Phi[osl, col] = arc.psi_step[k][:, pi]
            for pi, col in self._dyn_c[name]:
                Psi[osl, col] = arc.psi_step[k][:, pi]
        return Phi, Psi, self._G

    # -- rows ---------------------------------------------------------------------------------
    def _assemble_rows(self):
        n, nc, et0, dt = self.n, self.n_c, self.et[0], self.dt
        mats, epochs, sig, val = [], [], [], []
        used = set()
        self._used_partials = used
        for blk in self.blocks:
            idx = np.rint((blk.et - et0) / dt).astype(int)
            if not np.allclose(et0 + idx * dt, blk.et, rtol=0.0, atol=1e-6) or idx.min() < 0 or idx.max() >= self.n_epochs:
                raise ValueError(f"block {blk.kind} {blk.participants}: epochs are not on the grid")
            m = len(idx)
            H = np.zeros((m, n + nc))
            sats = {"range": 1, "range_rate": 1, "pseudorange": 1, "crosslink_range": 2, "time_transfer": 0}[blk.kind]
            for j in range(sats):
                nm = blk.participants[j]
                if nm not in self._orbit_slice:
                    raise ValueError(f"block {blk.kind} needs the orbit of satellite {nm}")
                sl = self._orbit_slice[nm]
                H[:, sl] += blk.H_x[:, 6 * j:6 * j + 6]
            for pname, arr in blk.partials.items():
                arr = np.asarray(arr, dtype=float)
                if pname in self._ix:
                    H[:, self._ix[pname]] += arr
                    used.add(pname)
                elif pname in self._ic:
                    H[:, n + self._ic[pname]] += arr
                    used.add(pname)
                elif pname in self.ignore_partials:
                    continue
                elif not np.any(arr):
                    continue
                else:
                    raise ValueError(f"measurement {blk.kind} {blk.participants} depends on {pname}, which is "
                                     "neither estimated nor considered nor listed in ignore_partials")
            mats.append(sp.csr_matrix(H))
            epochs.append(idx)
            sig.append(np.asarray(blk.sigma, dtype=float))
            val.append(np.asarray(blk.value, dtype=float))
        if mats:
            epoch = np.concatenate(epochs)
            self._order = np.argsort(epoch, kind="stable")
            self._H = sp.vstack(mats, format="csr")[self._order]
            self.row_epoch = epoch[self._order]
            self.row_sigma = np.concatenate(sig)[self._order]
            self.row_value = np.concatenate(val)[self._order]
        else:
            self._order = np.zeros(0, dtype=int)
            self._H = sp.csr_matrix((0, n + nc))
            self.row_epoch = np.zeros(0, dtype=int)
            self.row_sigma = np.zeros(0)
            self.row_value = np.zeros(0)
        self._ptr = np.searchsorted(self.row_epoch, np.arange(self.n_epochs + 1))
        self.n_rows = len(self.row_epoch)

    def stack_values(self, values: Sequence[np.ndarray]) -> np.ndarray:
        """Concatenate per-block value arrays (one per block, in the order of ``blocks``) into the row
        order of the filter, shape (n_rows,) (or (n_rows, K) if the arrays are (m, K))."""
        return np.concatenate([np.asarray(v) for v in values], axis=0)[self._order]

    def rows(self, k: int):
        """(H_x (m, n), H_c (m, n_c), sigma (m,)) of the rows at epoch k."""
        a, b = self._ptr[k], self._ptr[k + 1]
        H = self._H[a:b].toarray()
        return H[:, :self.n], H[:, self.n:], self.row_sigma[a:b]

    # -- run ----------------------------------------------------------------------------------
    def make_estimator(self, n_rhs: int = 1, backend: str = "srif", prior: bool = True):
        """A fresh :class:`SRIF` (``"srif"``) or :class:`ConsiderKF` (``"kf"``) with this problem's prior.

        With ``prior=False`` (SRIF only) the prior carries no information (sigma infinite) and the
        prior sigmas only set the scaling: R then is the square root of the information of the data
        alone, used to look for rank deficiency (datum defects).
        """
        if not prior:
            if backend != "srif":
                raise ValueError("a prior-free run needs the information form")
            return SRIF(self.names_x, self.groups, np.full(self.n, np.inf), n_rhs=n_rhs, x_scale=self.sigma_prior)
        cls = {"srif": SRIF, "kf": ConsiderKF}[backend]
        return cls(self.names_x, self.groups, self.sigma_prior, n_rhs=n_rhs)

    def run(self, y=None, backend: str = "srif", output: Sequence[int] | None = None, n_rhs: int | None = None,
            prior: bool = True, cutoffs: Sequence[int] = ()) -> RunResult:
        """Run the filter over the arc.

        Parameters
        ----------
        y : (n_rows,) or (n_rows, n_rhs), optional
            Residuals (data minus reference prediction), in the row order of :attr:`row_value`
            (:meth:`stack_values`). None runs the covariance recursion alone (zero residuals).
        backend : ``"srif"`` or ``"kf"``
        prior : bool
            False for a run without prior information (:meth:`make_estimator`); the consider and
            covariance outputs of such a run are not defined while R is singular.
        cutoffs : epoch indices (negative count from the end) after whose update a deep copy of the estimator is
            kept in ``RunResult.cutoff_estimators``, for :meth:`predict`.
        output : epoch indices at which to record a :class:`Snapshot` (after the update at that
            epoch); default the last epoch. Negative indices count from the end.
        """
        if y is None:
            K = 1 if n_rhs is None else n_rhs
            y = np.zeros((self.n_rows, K))
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if y.shape[0] != self.n_rows:
            raise ValueError(f"y must have {self.n_rows} rows")
        K = y.shape[1]
        out = {int(k) % self.n_epochs for k in (output if output is not None else [-1])}
        est = self.make_estimator(K, backend, prior)
        rss = np.zeros((self.n_epochs, K))
        snaps = []
        cut = {int(k) % self.n_epochs for k in cutoffs}
        kept = {}
        for k in range(self.n_epochs):
            if k > 0:
                Phi, Psi, G = self.step_matrices(k - 1)
                est.time_update(Phi, Psi, G)
            a, b = self._ptr[k], self._ptr[k + 1]
            if b > a:
                Hx, Hc, sg = self.rows(k)
                rss[k] = est.measurement_update(y[a:b], Hx, Hc, sg)
            if k in cut:
                kept[k] = copy.deepcopy(est)
            if k in out:
                if not prior:
                    snaps.append(Snapshot(k, float(self.et[k]), None, None, None, None, None, est.condition_number()))
                else:
                    snaps.append(Snapshot(k, float(self.et[k]), est.estimate(), est.covariance(), est.sensitivity(),
                                          est.consider_covariance(), est.group_contributions(),
                                          est.condition_number() if backend == "srif" else None))
        return RunResult(snaps, rss, est, kept)

    # -- prediction ---------------------------------------------------------------------------
    def predict(self, estimator, cutoff: int, ages_s: Sequence[float] | None = None, a_max_s: float = 86400.0) -> Prediction:
        """Covariance prediction from the estimator state at epoch ``cutoff`` to the given ages (module docstring).

        Parameters
        ----------
        estimator : :class:`SRIF` or :class:`ConsiderKF`
            The estimator after the update at epoch ``cutoff`` (for example from ``run(cutoffs=...)``). It is
            copied; the argument is not modified.
        cutoff : int
            Epoch index of the data cutoff, 0 <= cutoff < n_epochs.
        ages_s : sequence of float, optional
            Ages [s], strictly increasing multiples of the grid step ``dt`` (tolerance 1e-6 s). Default
            0, dt, 2 dt, ... up to ``a_max_s`` (a 60 s grid when dt = 60 s).
        a_max_s : float
            Largest default age [s] (24 h).

        Raises ValueError if the largest age passes the last epoch of the reference arcs, or ages are not on the grid.
        """
        k0 = int(cutoff)
        if not 0 <= k0 < self.n_epochs:
            raise ValueError("cutoff outside the epoch grid")
        if ages_s is None:
            ages = self.dt * np.arange(int(np.floor(a_max_s / self.dt + 1e-9)) + 1)
        else:
            ages = np.asarray(ages_s, dtype=float)
        if ages.ndim != 1 or len(ages) == 0 or ages[0] < 0.0 or np.any(np.diff(ages) <= 0.0):
            raise ValueError("ages must be a non-empty, strictly increasing one-dimensional list of non-negative values")
        steps = np.rint(ages / self.dt).astype(int)
        if not np.allclose(steps * self.dt, ages, rtol=0.0, atol=1e-6):
            raise ValueError(f"ages must be multiples of the grid step {self.dt} s")
        k_last = k0 + int(steps[-1])
        if k_last > self.n_epochs - 1:
            raise ValueError(f"the reference arcs end at epoch {self.n_epochs - 1} ({self.et[-1] - self.et[k0]:.0f} s after the cutoff); "
                             f"the last prediction epoch is {k_last} ({ages[-1]:.0f} s after it)")
        est = copy.deepcopy(estimator)
        out = {k: [] for k in ("P_x", "S", "P_con", "estimate")}
        contrib = {g.name: [] for g in self.groups}
        want = iter(steps)
        nxt = next(want)
        done = False
        for j in range(int(steps[-1]) + 1):
            if j > 0:
                Phi, Psi, G = self.step_matrices(k0 + j - 1)
                est.time_update(Phi, Psi, G)
            if j == nxt:
                out["P_x"].append(est.covariance())
                out["S"].append(est.sensitivity())
                out["P_con"].append(est.consider_covariance())
                out["estimate"].append(est.estimate())
                for nm, M in est.group_contributions().items():
                    contrib[nm].append(M)
                nxt = next(want, None)
                if nxt is None:
                    done = True
                    break
        assert done
        sat_index = {}
        for s in self.satellites:
            sat_index[s.name] = {
                "orbit": self.orbit_indices(s.name) if s.name in self._orbit_slice else np.zeros(0, dtype=int),
                "clock": self.clock_indices(s.name) if s.name in self._clock_slice else np.zeros(0, dtype=int),
            }
        idx = k0 + steps
        return Prediction(k0, float(self.et[k0]), ages, self.et[idx], idx, np.array(out["P_x"]), np.array(out["S"]),
                          np.array(out["P_con"]), {k: np.array(v) for k, v in contrib.items()}, np.array(out["estimate"]),
                          self.names_x, sat_index)
