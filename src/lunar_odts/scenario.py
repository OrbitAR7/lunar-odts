"""Physical scenario shared by the experiments: architectures, physical consider groups, the standard run and SISE.

Everything an experiment needs to ask "what SISE does this constellation, tracking architecture and clock
give?" is here: :func:`architecture` (which of the tracking links A1 to A4 exist), :func:`physical_groups` (the
consider groups with their physical sigmas and the source of each), :func:`run_scenario` (reference arcs, the
square-root filter over the data arc, covariance prediction to age 0..24 h from one or several cutoffs, the
representation error of the broadcast message) and the SISE statistics of :class:`ScenarioResult`.

Units: km, km/s, s and rad inside the filter (as in :mod:`lunar_odts.odts`); the stored prediction covariances
and the SISE helpers are in SI: metres, m/s, and c times the clock bias [m] and c times the clock drift [m/s].
Frames: MCI (ICRF axes, Moon centre). ``et`` is TDB seconds past J2000.

Architectures
-------------
``A1`` three DSN 34 m stations (Goldstone, Canberra, Madrid), the greedy pass schedule of
:mod:`lunar_odts.schedule` (8 h per satellite and day), two-way range, range rate and **ground time transfer**;
``A2`` GPS L1 C/A pseudoranges at the nominal link budget (option ``shortfall_db``), the satellite's clock is the
receiver clock; ``A3`` crosslink two-way range and time transfer between all visible pairs; ``A4`` one station at
the lunar south pole, range, range rate and time transfer. Combinations are joined with ``+`` (``"A1+A3"``).

Ground time transfer (:func:`ground_time_transfer`)
---------------------------------------------------
Two-way ranging does not observe the satellite clock (the ranging observable is clock free, :mod:`lunar_odts.
measurements`), so ground tracking alone cannot produce a SISE without a time link. The link modelled here is a
two-way time transfer between the station clock and the satellite clock, at the epochs of that station's passes
(the epochs of its range measurements), with value c dt_sat [km] and white noise sigma 1 ns. The station clock is the
time reference (zero error: the SISE is then error relative to the station time scale, not to an absolute scale), and
the time transfer is taken as independent of the orbit error (a two-way link cancels the geometric delay to first
order; residual Sagnac and relativistic terms are assumed calibrated). Sigma: ASSUMPTION of the two-way time-transfer
class (see :data:`PHYSICAL_SOURCES` and docs for the source search).

Standard run (:func:`run_scenario`)
-----------------------------------
Six satellites of a design, state x = (orbit 6, clock 2) per satellite and the SRP scale of each satellite
(``srp_scale_<sat>``, estimated, prior 0.2, an assumption; the SRP scale is a filter parameter of this study).
Prior 1 km and 1 m/s per axis, clock 1 us and 1e-10: the prior is weak and the data fix the state within the first
hours, the covariance at the cutoff does not depend on it (checked by ``prior_scale``, reported next to the results).
A data arc of ``data_days`` on a grid of ``step_s``, then predictions from each cutoff to ages
0..``predict_hours``. The covariance analysis is linear about the reference trajectory, so the covariance depends on
the geometry, the sigmas and the schedule, never on measured data.

The consider covariance at age a is P_con(a) = P_x(a) + sum_g S_g(a) P_gg S_g(a)^T over the consider groups
(:mod:`lunar_odts.estimator`); the stored 8 x 8 blocks per satellite are for (r, v, c b, c d) in SI units, and every
group's contribution is stored, so any subset of groups (a "group on/off" switch) is a recombination of one run
(:meth:`ScenarioResult.cov4` with ``parts``). The representation error of the broadcast message
(:mod:`lunar_odts.message`, a deterministic mean of the SISE) is stored per cutoff, satellite and age.

SISE statistics
---------------
The 4-D SISE of :mod:`lunar_odts.sise` is evaluated as the 95th percentile of the time mixture over a window of ages
and over the satellites (and cutoffs), by a sampling estimator (fast) and, on a subsample of epochs, by the exact Imhof
distribution as a check (:func:`ScenarioResult.sise_percentile`).
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import os
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import clocks as _clocks
from . import consider as _cg
from . import constants as K
from . import ephemeris as _eph
from . import frames as _frames
from . import gnss as _gnss
from . import measurements as _m
from . import message as _msg
from . import odts as _O
from . import propagate as _prop
from . import reference_orbits as _ro
from . import relativity as _rel
from . import schedule as _sched
from . import sise as _sise
from . import spice as _spice
from . import stations as _stn
from .estimator import ConsiderGroup
from .forces import ForceModel
from .gravity import GravityField, degree_spectrum

__all__ = [
    "Architecture", "architecture", "ground_time_transfer", "TIME_TRANSFER_SIGMA_S", "ephemeris_proxy",
    "physical_groups", "PHYSICAL_SOURCES", "default_message", "ScenarioResult", "run_scenario", "load_result",
    "build_context", "limit_threads", "DEFAULT_ESTIMATE", "PRIOR_SIGMA_POSITION_KM", "PRIOR_SIGMA_VELOCITY_KM_S", "PRIOR_SIGMA_CLOCK_S",
    "PRIOR_SIGMA_DRIFT", "SRP_PRIOR_SIGMA", "DAY",
]

DAY = K.SECONDS_PER_DAY
C_M_S = _sise.C_M_S

# Filter priors: weak (data dominated), assumptions of this study.
PRIOR_SIGMA_POSITION_KM = 1.0
# Consider parameters moved into the estimated state by default: the lunar station's position offsets (an operator whose site is
# known to ~10 m estimates it; its range bias stays considered). ``estimate=()`` reproduces the all-consider behaviour.
DEFAULT_ESTIMATE = ("lunar_station",)
PRIOR_SIGMA_VELOCITY_KM_S = 1.0e-3
PRIOR_SIGMA_CLOCK_S = 1.0e-6
PRIOR_SIGMA_DRIFT = 1.0e-10
SRP_PRIOR_SIGMA = 0.2                  # ASSUMPTION

# Two-way station-satellite time transfer, white noise per epoch [s]: ASSUMPTION (two-way time-transfer class).
TIME_TRANSFER_SIGMA_S = 1.0e-9


def limit_threads(n: int = 1) -> dict:
    """Cap the BLAS/OpenMP threads of this process (and of the worker processes forked later) to ``n``. Call it first in a script.

    The filter works on small matrices (about 66 x 1050), where multi-threaded BLAS is slower than one thread even on an idle
    machine and hundreds of times slower on a loaded one (measured: 1.4 s against 4 ms per filter step). Nothing is set when the
    library is imported; the script calls this function. It (1) sets ``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS`` and
    ``VECLIB_MAXIMUM_THREADS`` in the environment (effective for processes started afterwards, and for numpy if it is not imported yet)
    and (2) calls ``openblas_set_num_threads`` of an OpenBLAS library already loaded into the process, found by name, which works
    after numpy has been imported. Returns what was done: ``{"env": [...], "openblas": library path or None, "threads_after": int or None}``.
    Failure to find a library is not an error (a different BLAS keeps its own setting; set the environment variables before
    starting Python in that case).
    """
    import ctypes
    import glob
    import sys

    if n < 1:
        raise ValueError("n must be >= 1")
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    for k in names:
        os.environ[k] = str(int(n))
    found, after = None, None
    roots = {os.path.join(sys.prefix, "lib"), os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs"),
             os.path.join(os.path.dirname(np.__file__), ".dylibs")}
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "*openblas*"))):
            if not path.endswith((".dylib", ".so")) and ".so." not in path:
                continue
            try:
                lib = ctypes.CDLL(path)
                setter = getattr(lib, "openblas_set_num_threads", None) or getattr(lib, "scipy_openblas_set_num_threads", None)
                if setter is None:
                    continue
                setter(int(n))
                getter = getattr(lib, "openblas_get_num_threads", None) or getattr(lib, "scipy_openblas_get_num_threads", None)
                after = int(getter()) if getter is not None else None
                found = path
            except OSError:
                continue
    return {"env": list(names), "openblas": found, "threads_after": after}


# ---------------------------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Architecture:
    """Which tracking links exist (module docstring) and their options.

    Attributes
    ----------
    name : str
        ``"A1"``, ``"A1+A3"`` ... in the order A1, A2, A3, A4.
    a1, a2, a3, a4 : bool
    shortfall_db : float
        Extra loss [dB] on the GNSS link budget (A2); 0 nominal, 7 to 12 dB reported by LuGRE (unverified, docs).
    time_transfer_sigma_s : float
        1-sigma of the ground time transfer of A1 and A4 [s].
    hours_per_day : float
        A1 tracking budget per satellite and day [h] (the scheduler of :mod:`lunar_odts.schedule`).
    """

    name: str
    a1: bool = False
    a2: bool = False
    a3: bool = False
    a4: bool = False
    shortfall_db: float = 0.0
    time_transfer_sigma_s: float = TIME_TRANSFER_SIGMA_S
    hours_per_day: float = 8.0


def architecture(name: str, shortfall_db: float = 0.0, time_transfer_sigma_s: float = TIME_TRANSFER_SIGMA_S,
                 hours_per_day: float = 8.0) -> Architecture:
    """Architecture from a name such as ``"A1"``, ``"A2"``, ``"A3"``, ``"A4"`` or a ``+`` combination (any order).

    A3 alone has a datum defect: the common clock offset and rate of the satellites are held only by their prior
    (two-way time transfer measures differences), so its SISE contains the prior of the common clock mode.
    Raises ValueError for any other name.
    """
    parts = [p.strip().upper() for p in name.split("+")]
    if not parts or any(p not in ("A1", "A2", "A3", "A4") for p in parts) or len(set(parts)) != len(parts):
        raise ValueError(f"architecture {name!r}: use A1, A2, A3, A4 joined with '+'")
    flags = {p: True for p in parts}
    canon = "+".join(p for p in ("A1", "A2", "A3", "A4") if p in flags)
    return Architecture(canon, flags.get("A1", False), flags.get("A2", False), flags.get("A3", False),
                        flags.get("A4", False), shortfall_db, time_transfer_sigma_s, hours_per_day)


def ground_time_transfer(et, clock_sat_s, station: str, sat: str = "sat",
                         sigma_s: float = TIME_TRANSFER_SIGMA_S) -> _m.MeasurementBlock:
    """Two-way time transfer between a station clock and a satellite clock, value c dt_sat [km].

    The station clock is the time reference (error zero): value = c ``clock_sat_s`` with ``clock_sat_s`` the
    satellite clock offset [s] (scalar or (n,)), noise c ``sigma_s`` [km]; the partial with respect to the satellite clock
    ``clk_<sat>`` is +c, nothing else enters (no orbit dependence: ``H_x`` is zero, module docstring). Participants
    ``(sat, station)``, kind ``"time_transfer"`` (the problem assembly treats the block as clock-only; the second participant
    may be a station). ``et`` are the epochs of the station's passes.
    """
    et = np.atleast_1d(np.asarray(et, dtype=float))
    n = len(et)
    clk = np.broadcast_to(np.asarray(clock_sat_s, dtype=float), (n,))
    return _m.MeasurementBlock("time_transfer", et, K.C_KM_S * clk, np.full(n, K.C_KM_S * sigma_s), (sat, station),
                               np.zeros((n, 6)), {f"clk_{sat}": np.full(n, K.C_KM_S)})


# ---------------------------------------------------------------------------------------------
# Lunar ephemeris and orientation proxies (DE421 - DE440)
# ---------------------------------------------------------------------------------------------
def ephemeris_proxy(et0: float, et1: float, step_s: float = 3600.0) -> dict:
    """RMS over [et0, et1] of the DE421 minus DE440 differences, used as error proxies (a PROXY, not an error budget).

    SPICE (one kernel set at a time, :func:`lunar_odts.spice.kernel_set`) is sampled every ``step_s``. Returns arrays
    of shape (3,):

    * ``earth_km``: RMS per MCI axis (J2000 axes) of the difference of the Earth's position relative to the Moon
      (geometric, ``spkezr("EARTH", et, "J2000", "NONE", "MOON")``), i.e. the geocentric lunar ephemeris difference;
    * ``sun_km``: the same for the Sun relative to the Moon (heliocentric lunar ephemeris difference);
    * ``pa_rad``: RMS per MOON_PA axis of the small rotation angles theta of M = R_DE421 R_DE440^T = I + [theta x]
      (theta = vee of the skew part of M), the error rotation of the lunar principal-axis frame;
    * ``n_samples`` and the span.

    The DE421 minus DE440 difference measures how much the products changed between 2008 and 2020, not how wrong DE440 is
    now; it is probably pessimistic as an error of DE440 (DE421 is fitted to data ending in 2008; DE440 adds 13 more years of laser ranging). Constant over the arc by assumption (a consider
    parameter is one draw for the whole arc; the time-varying part is not represented).
    """
    import spiceypy as sp

    et = np.arange(et0, et1 + 0.5 * step_s, step_s)
    res = {}
    for name in ("de440", "de421"):
        with _spice.kernel_set(name):
            earth = np.array([sp.spkezr("EARTH", float(t), "J2000", "NONE", "MOON")[0][:3] for t in et])
            sun = np.array([sp.spkezr("SUN", float(t), "J2000", "NONE", "MOON")[0][:3] for t in et])
            rot = np.array([sp.pxform("J2000", "MOON_PA", float(t)) for t in et])
        res[name] = (earth, sun, rot)
    rms = lambda a: np.sqrt(np.mean(a**2, axis=0))
    M = np.einsum("nij,nkj->nik", res["de421"][2], res["de440"][2])
    theta = 0.5 * np.stack([M[:, 2, 1] - M[:, 1, 2], M[:, 0, 2] - M[:, 2, 0], M[:, 1, 0] - M[:, 0, 1]], axis=1)
    return {"earth_km": rms(res["de421"][0] - res["de440"][0]), "sun_km": rms(res["de421"][1] - res["de440"][1]),
            "pa_rad": rms(theta), "n_samples": int(len(et)), "span_et": (float(et0), float(et1))}


# ---------------------------------------------------------------------------------------------
# Physical consider groups
# ---------------------------------------------------------------------------------------------
# name -> (value, source). Filled below; ``physical_groups`` returns the values it used per group.
PHYSICAL_SOURCES: dict = {}


def physical_groups(design: str, et0: float, *, n_sats: int = 6, data_days: float = 3.0, predict_hours: float = 24.0,
                    n_filter: int = 20, n_omit: int = 30, clock_class: str = "rafs", sat_names: Sequence[str] | None = None,
                    field: GravityField | None = None, proxy: dict | None = None,
                    gravity_calibration: float | None = None) -> dict:
    """The physical consider groups of the standard scenario: ``{group name: (ConsiderGroup, {parameter: (value, source)})}``.

    Every value carries its source or the word ``"assumption"`` / ``"unverified"``. Groups (the source column of the
    returned dictionaries has the details, also tabulated in the report):

    ``gravity_commission`` GRGM1200A coefficients of degrees 2..``n_filter`` with the file's 1-sigma times a calibration
    factor; ``gravity_omission`` degrees ``n_filter + 1 .. n_omit``, sigma_nm = sigma_n / sqrt(2n + 1) from the file's degree
    power (docs/models.md), plus a reported bound for degrees ``n_omit + 1 .. 50`` (not considered); ``lunar_ephemeris``
    ``earth_off_*``, ``sun_off_*`` = RMS of DE421 - DE440 over the arc (proxy, :func:`ephemeris_proxy`);
    ``lunar_orientation`` ``pa_rot_*`` = the same for the MOON_PA rotation (proxy); ``stations`` DSN coordinates and the
    lunar station; ``eop`` Earth orientation; ``range_bias`` ranging calibration; ``gnss_orbit`` / ``gnss_clock`` GPS
    broadcast errors of the 24 slots; ``tide`` the Love number k2; ``clock_model`` the drift rate ``clka_<sat>`` of the
    two-state clocks of ``clock_class``. The SRP scale is estimated (prior :data:`SRP_PRIOR_SIGMA`), not a group.

    ``design`` is ``"s_elfo"`` or ``"clfo"`` (only the satellite names depend on it, through ``n_sats``). ``proxy``
    reuses an :func:`ephemeris_proxy` result; ``gravity_calibration`` overrides the factor on the file sigmas.
    """
    from . import data as _data  # noqa: F401  (data files are read through GravityField)

    sats = list(sat_names) if sat_names is not None else [f"sat{i + 1}" for i in range(n_sats)]
    fld = field if field is not None else GravityField.load(100).truncated(max(n_omit, n_filter))
    arc_end = et0 + data_days * DAY + predict_hours * 3600.0
    px = proxy if proxy is not None else ephemeris_proxy(et0, arc_end)
    out: dict = {}

    # ---- gravity
    cal = PHYSICAL_SOURCES["gravity_calibration"][0] if gravity_calibration is None else gravity_calibration
    gc = _cg.gravity_commission(fld, n_filter)
    gcal = ConsiderGroup(gc.name, gc.names, gc.cov * cal**2)
    out["gravity_commission"] = (gcal, {
        "sigma_nm": ("GRGM1200A file sigmas (degrees 2.." + str(n_filter) + f"), times {cal}", PHYSICAL_SOURCES["gravity_commission"][1]),
        "calibration_factor": (cal, PHYSICAL_SOURCES["gravity_calibration"][1])})
    go = _cg.gravity_omission(fld, n_filter, n_omit)
    spec = degree_spectrum(GravityField.load(100).truncated(50), 2847.8)         # RMS accel per degree at the lowest perilune
    rss = lambda lo, hi: 1.0e3 * float(np.sqrt(np.sum(spec[lo:hi + 1] ** 2)))     # km/s^2 -> m/s^2
    out["gravity_omission"] = (go, {
        f"sigma_nm (degrees {n_filter + 1}..{n_omit})": ("sigma_n/sqrt(2n+1), sigma_n^2 = sum_m (Cbar^2 + Sbar^2) of the GRGM1200A file", "docs/models.md (rule is ours)"),
        f"accel RMS degrees {n_filter + 1}..{n_omit} at 2847.8 km [m/s^2]": (rss(n_filter + 1, n_omit), "gravity.degree_spectrum of the file"),
        f"BOUND degrees {n_omit + 1}..50, not considered, accel RMS at 2847.8 km [m/s^2]": (rss(n_omit + 1, 50), "gravity.degree_spectrum of the file")})

    # ---- ephemeris and orientation proxies
    names = [f"earth_off_{a}" for a in "xyz"] + [f"sun_off_{a}" for a in "xyz"]
    sig = list(px["earth_km"]) + list(px["sun_km"])
    out["lunar_ephemeris"] = (ConsiderGroup.from_sigmas("lunar_ephemeris", names, sig), {
        "earth_off_x/y/z [km]": (tuple(float(v) for v in px["earth_km"]), "RMS over the arc of DE421 - DE440, Earth relative to Moon, J2000 axes (PROXY)"),
        "sun_off_x/y/z [km]": (tuple(float(v) for v in px["sun_km"]), "RMS over the arc of DE421 - DE440, Sun relative to Moon, J2000 axes (PROXY)")})
    out["lunar_orientation"] = (ConsiderGroup.from_sigmas("lunar_orientation", [f"pa_rot_{a}" for a in "xyz"], px["pa_rad"]), {
        "pa_rot_x/y/z [rad]": (tuple(float(v) for v in px["pa_rad"]), "RMS over the arc of the DE421 - DE440 MOON_PA rotation angles (PROXY)")})

    # ---- stations, EOP, range bias
    dsn = [s for s in _stn.DSN_34M]
    lun = [s.name for s in _stn.default_lunar_stations()]
    sn, ss, info = [], [], {}
    for s in dsn:
        sn += [f"stn_{s}_{a}" for a in "xyz"]
        ss += [PHYSICAL_SOURCES["dsn_station_km"][0]] * 3
    for s in lun:
        sn += [f"stn_{s}_{a}" for a in "xyz"]
        ss += [PHYSICAL_SOURCES["lunar_station_km"][0]] * 3
    out["stations"] = (ConsiderGroup.from_sigmas("stations", sn, ss), {
        "DSN station coordinates per axis [km]": PHYSICAL_SOURCES["dsn_station_km"],
        "lunar station per axis [km]": PHYSICAL_SOURCES["lunar_station_km"]})
    eop_sig = PHYSICAL_SOURCES["eop_rad"][0]
    out["eop"] = (ConsiderGroup.from_sigmas("eop", [f"eop_rot_{a}" for a in "xyz"], np.asarray(eop_sig)), {"eop_rot_x/y/z [rad]": PHYSICAL_SOURCES["eop_rad"]})
    rb = [f"rbias_{s}" for s in dsn] + [f"rbias_{s}" for s in lun]
    rbs = [PHYSICAL_SOURCES["dsn_range_bias_km"][0]] * len(dsn) + [PHYSICAL_SOURCES["lunar_range_bias_km"][0]] * len(lun)
    out["range_bias"] = (ConsiderGroup.from_sigmas("range_bias", rb, rbs), {
        "DSN range bias [km]": PHYSICAL_SOURCES["dsn_range_bias_km"], "lunar station range bias [km]": PHYSICAL_SOURCES["lunar_range_bias_km"]})

    # ---- GNSS
    slots = list(_gnss.GPS_SLOTS)
    go_names, go_sig = [], []
    for s in slots:
        go_names += [f"gps_{s}_{a}" for a in "xyz"]
        go_sig += list(PHYSICAL_SOURCES["gps_orbit_km_xyz"][0])
    out["gnss_orbit"] = (ConsiderGroup.from_sigmas("gnss_orbit", go_names, go_sig), {"gps_<slot>_x/y/z (J2000 axes, isotropic) [km]": PHYSICAL_SOURCES["gps_orbit_km_xyz"]})
    out["gnss_clock"] = (ConsiderGroup.from_sigmas("gnss_clock", [f"gps_{s}_clk" for s in slots], PHYSICAL_SOURCES["gps_clock_s"][0]),
                         {"gps_<slot>_clk [s]": PHYSICAL_SOURCES["gps_clock_s"]})

    # ---- tide and clock model
    out["tide"] = (_cg.tide(K.K2_MOON_SIGMA), {"k2 [-]": (K.K2_MOON_SIGMA, "GRGM1200A PDS label gggrx_1200a_sha.lbl, 'k2 = 0.024133 +/- 0.000010' (constants.K2_MOON_SIGMA)")})
    cls = _clocks.CLOCK_CLASSES[clock_class]
    drift = cls.drift_rate_sigma if cls.drift_rate_sigma is not None else PHYSICAL_SOURCES[f"clock_drift_rate_{clock_class}"][0]
    dsrc = ("clocks.CLOCK_CLASSES drift_rate_sigma: " + cls.notes.split("Aging")[-1][:80] if cls.drift_rate_sigma is not None
            else PHYSICAL_SOURCES[f"clock_drift_rate_{clock_class}"][1])
    out["clock_model"] = (ConsiderGroup.from_sigmas("clock_model", [f"clka_{s}" for s in sats], drift), {f"clka_<sat> [1/s] ({clock_class})": (drift, dsrc)})
    return out


# Values and sources. (value, source); a source of "assumption" means it was not found or not verified.
PHYSICAL_SOURCES.update({
    "gravity_calibration": (1.0, "PDS label gggrx_1200a_sha.lbl (read online): 'The uncertainties are calibrated (the formal uncertainties multiplied by a factor of 1.635)'; "
                                 "the file sigmas already contain that factor, so no further factor is applied. (The 1.6 reported in search summaries is this 1.635.)"),
    "gravity_commission": ("file", "PDS gggrx_1200a_sha.tab sigma columns (calibrated, see calibration factor)"),
    "dsn_station_km": (0.05e-3, "DSN 810-005 module 301 Rev. P: Table 2 note 1 gives 3 cm 1-sigma per coordinate, Table 7 0.029-0.036 m per axis "
                                "for DSS-25/34/54 with growth to as much as 0.1 m noted; 5 cm used on every axis (between the two)"),
    "lunar_station_km": (10.0e-3, "assumption: a pre-surveyed lunar site, 10 m per axis"),
    "eop_rad": ((0.07 * 4.848136811e-9, 0.07 * 4.848136811e-9, 0.345 * 4.848136811e-9),
                "UNVERIFIED secondary: USNO Bulletin A rapid solution vs IERS C04, std 0.07 mas (polar motion x, y) and 0.023 ms (UT1-UTC, = 0.345 mas) "
                "(USNO annual report 2002 table, seen through a search summary); applies to x, y, z of eop_rot"),
    "dsn_range_bias_km": (1.0e-3, "Border and Paik (2009), IPN Progress Report 42-177: 'accuracy on the order of 1 m for line-of-sight distance' for the current DSN ranging system"),
    "lunar_range_bias_km": (1.0e-3, "assumption: same as DSN, 1 m"),
    "gps_orbit_km_xyz": ((0.5e-3, 0.5e-3, 0.5e-3), "assumption: broadcast orbit error about 0.9 m 3-D RMS, isotropic (no radial/along/cross split found). "
                                                    "SPS PS 2020 (5th ed.) bounds the SIS URE (orbit + clock projected) at 7.0 m 95% (gps.gov summary): a requirement, not an error estimate"),
    "gps_clock_s": (1.5e-9, "assumption: broadcast clock error 1.5 ns (0.45 m) RMS; published SISRE values not verified"),
    "clock_drift_rate_uso": (1.0e-12 / 86400.0, "assumption: 1e-12 per day"),
    "clock_drift_rate_rafs": (1.0e-13 / 86400.0, "assumption: 1e-13 per day; the Safran RAFS datasheet gives < 1e-10 per year typical, about 2.7e-13 per day, so this prior is about 2.7x optimistic"),
    "clock_drift_rate_csac": (_clocks.CSAC_DRIFT_RATE_SIGMA, "SA.45s datasheet aging < 9e-10 per month, 30 d month (clocks.py)"),
    "clock_drift_rate_phm": (1.0e-15 / 86400.0, "SpectraTime PHM drift < 1e-15/day (clocks.py)"),
    "time_transfer_sigma_s": (TIME_TRANSFER_SIGMA_S, "assumption: 1 ns two-way time-transfer class; a source with a lunar-distance figure was searched for and not found"),
})


# ---------------------------------------------------------------------------------------------
# Broadcast message per design
# ---------------------------------------------------------------------------------------------
# Smallest (T, N) with a maximum position residual below 1 cm, from the trade-off table of docs/models.md
# (scripts/message_tradeoff.py, satellite 1 of each design, T in 1, 2, 4, 6 h): S-ELFO T = 1 h, N = 16;
# CLFO T = 1 h, N = 6.
_DEFAULT_MESSAGE = {"s_elfo": ("chebyshev", 3600.0, 16), "clfo": ("chebyshev", 3600.0, 6)}


def default_message(design: str) -> tuple:
    """``("chebyshev", T [s], N)``: the smallest (T, N) with a max position residual of at most 1 cm (docs/models.md)."""
    if design not in _DEFAULT_MESSAGE:
        raise ValueError(f"design must be one of {sorted(_DEFAULT_MESSAGE)}")
    return _DEFAULT_MESSAGE[design]


# ---------------------------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------------------------
def build_context(et0: float, et1: float) -> _sched.Context:
    """Measurement context over [et0, et1]: Earth table, ITRF93 and MOON_PA rotations, nominal GPS constellation, the 3 DSN
    stations and the south-polar station (the defaults of :mod:`lunar_odts.stations`)."""
    return _sched.Context(
        earth=_eph.EphemerisTable.build(399, et0, et1),
        itrf=_frames.RotationTable.build("J2000", "ITRF93", et0, et1),
        rot_pa=_frames.RotationTable.build("J2000", "MOON_PA", et0, et1),
        pa_to_me=_frames.pa_to_me("de440"),
        constellation=_gnss.GpsConstellation.nominal(et0),
        earth_stations=_stn.default_earth_stations(),
        lunar_stations=_stn.default_lunar_stations(),
    )


# ---------------------------------------------------------------------------------------------
# Parallel helpers (fork: the module-level spec is inherited, nothing large is pickled on the way in)
# ---------------------------------------------------------------------------------------------
_SPEC: dict = {}


def _arc_worker(i):
    sp = _SPEC
    return _O.reference_arc(sp["force"], sp["x0"][i], sp["et"], sp["arc_params"][i], sp["segment_s"], sp["rtol"])


def _rep_worker(job):
    """Representation error of one (cutoff, satellite): returns (pos (na, 4) [m], vel (na, 4) [m/s])."""
    ic, i = job
    sp = _SPEC
    return _representation_error(sp["force"], sp["arcs"][i].states[sp["kc"][ic]], float(sp["et"][sp["kc"][ic]]), sp["predict_s"],
                                 sp["ages"], sp["message"])


def _map(func, jobs, workers):
    if workers <= 1 or len(jobs) <= 1:
        return [func(j) for j in jobs]
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        return pool.map(func, jobs, chunksize=1)


def _representation_error(force: ForceModel, x_cut, et_cut: float, predict_s: float, ages, message, fine_step: float = 20.0):
    """Message minus predicted trajectory at ``ages`` after the cutoff: (pos (na, 4) [m, m, m, c dt in m], vel (na, 4)).

    The predicted trajectory is the reference trajectory from the cutoff state ``x_cut`` over ``predict_s`` (filter force
    model) on a ``fine_step`` grid, the predicted clock tau - TCL along it. Messages (``("chebyshev", T, N)`` or
    ``("keplerian", T)``) are chained over the window, each fitted to every second grid point of its interval with the
    "user" clock convention, as in the message trade-off study.
    """
    T = float(message[1])
    nT = int(round(T / fine_step))
    n_win = int(round(predict_s / T))
    if abs(n_win * T - predict_s) > 1e-6:
        raise ValueError("predict_hours must be a whole number of message intervals")
    fine = et_cut + fine_step * np.arange(int(round(predict_s / fine_step)) + 1)
    X = _prop.propagate(x_cut, et_cut, fine, force, rtol=1e-12).states
    tab = _rel.proper_minus_tcl(et_cut, et_cut + predict_s, x_cut, force)
    clk, rate = tab(fine), tab.rate(fine)
    dr, dv, dc, dcr = [], [], [], []
    for w in range(n_win):
        i0 = w * nT
        sl, ss = slice(i0, i0 + nT + 1), slice(i0, i0 + nT + 1, 2)
        if message[0] == "chebyshev":
            msg = _msg.fit_chebyshev(fine[ss], X[ss, :3], fine[i0], T, int(message[2]), clock=clk[ss], clock_convention="user")
        elif message[0] == "keplerian":
            msg = _msg.fit_keplerian(fine[ss], X[ss, :3], X[i0 + nT // 2], fine[i0], T, K.GM_MOON, clock=clk[ss],
                                     clock_convention="user", restarts=8)
        else:
            raise ValueError("message must be ('chebyshev', T, N) or ('keplerian', T)")
        e = _msg.representation_error(msg, fine[sl], X[sl], clk[sl], rate[sl])
        n = len(e.t) if w == n_win - 1 else len(e.t) - 1
        dr.append(e.dr[:n]), dv.append(e.dv[:n]), dc.append(e.dclock[:n]), dcr.append(e.dclock_rate[:n])
    dr, dv, dc, dcr = (np.concatenate(a) for a in (dr, dv, dc, dcr))
    ix = np.rint(np.asarray(ages) / fine_step).astype(int)
    pos = np.hstack([dr[ix] * 1e3, (C_M_S * dc[ix])[:, None]])
    vel = np.hstack([dv[ix] * 1e3, (C_M_S * dcr[ix])[:, None]])
    return pos, vel


# ---------------------------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------------------------
_SCALE8 = np.array([1.0e3] * 6 + [K.C_KM_S * 1.0e3] * 2)        # (r, v, c b, c d): km -> m, km/s -> m/s, s -> m, s/s -> m/s
_POS4 = (0, 1, 2, 6)
_VEL4 = (3, 4, 5, 7)


@dataclass
class ScenarioResult:
    """Outputs of :func:`run_scenario`.

    Attributes
    ----------
    meta : dict
        Design, architecture, clock class, sizes, switches, run times and memory (JSON-serialisable).
    sats : tuple of str
    cutoffs_s : (n_cut,) time of each cutoff after the start epoch [s]; ages : (na,) [s]
    P_x, P_con : (n_cut, n_sat, na, 8, 8)
        Filter covariance and consider covariance of (r [m], v [m/s], c b [m], c d [m/s]) per satellite.
    contrib : {group: (n_cut, n_sat, na, 8, 8)}
        S_g P_gg S_g^T per group; P_con = P_x + sum_g contrib[g] exactly.
    rep_pos, rep_vel : (n_cut, n_sat, na, 4) or None
        Representation error (message minus predicted) of (r [m], c b [m]) and (v [m/s], c d [m/s]).
    group_table : {group: {parameter: (value, source)}}
    """

    meta: dict
    sats: tuple
    cutoffs_s: np.ndarray
    ages: np.ndarray
    P_x: np.ndarray
    P_con: np.ndarray
    contrib: dict
    rep_pos: np.ndarray | None
    rep_vel: np.ndarray | None
    group_table: dict = field(default_factory=dict)

    # -- covariance access -------------------------------------------------------------------
    def cov8(self, parts: Sequence[str] | None = None) -> np.ndarray:
        """8 x 8 covariance (n_cut, n_sat, na, 8, 8): ``parts=None`` is P_con; otherwise the sum of the named parts,
        ``"x"`` (P_x: measurement noise, process noise and prior) and/or consider-group names."""
        if parts is None:
            return self.P_con
        out = np.zeros_like(self.P_x)
        for p in parts:
            if p == "x":
                out = out + self.P_x
            elif p in self.contrib:
                out = out + self.contrib[p]
            else:
                raise KeyError(f"unknown part {p!r}; use 'x' or one of {sorted(self.contrib)}")
        return out

    def cov4(self, kind: str = "pos", parts: Sequence[str] | None = None) -> np.ndarray:
        """4 x 4 blocks (n_cut, n_sat, na, 4, 4) of (r, c b) (``kind="pos"``, m^2) or (v, c d) (``"vel"``, (m/s)^2)."""
        idx = {"pos": _POS4, "vel": _VEL4}[kind]
        P = self.cov8(parts)
        return P[..., idx, :][..., idx]

    def representation(self, kind: str = "pos") -> np.ndarray:
        """Deterministic mean of the SISE (n_cut, n_sat, na, 4): the representation error, zeros without a message."""
        a = self.rep_pos if kind == "pos" else self.rep_vel
        return np.zeros(self.P_x.shape[:3] + (4,)) if a is None else a

    # -- SISE statistics ---------------------------------------------------------------------
    def _pool(self, kind, parts, rep, sats, cutoffs, age_lo_s, age_hi_s, stride):
        si = [self.sats.index(s) for s in (sats if sats is not None else self.sats)]
        ci = list(range(len(self.cutoffs_s))) if cutoffs is None else list(cutoffs)
        ai = np.flatnonzero((self.ages >= age_lo_s - 1e-9) & (self.ages < age_hi_s - 1e-9))[::stride]
        P = self.cov4(kind, parts)[np.ix_(ci, si, ai)]
        mu = self.representation(kind)[np.ix_(ci, si, ai)] if rep else np.zeros(P.shape[:3] + (4,))
        return P.reshape(-1, 4, 4), mu.reshape(-1, 4)

    def sise_percentile(self, kind: str = "pos", p: float = 0.95, *, parts: Sequence[str] | None = None, rep: bool = True,
                        sats: Sequence[str] | None = None, cutoffs: Sequence[int] | None = None, age_lo_s: float = 0.0,
                        age_hi_s: float = 86400.0, stride: int = 1, k_per_epoch: int = 4000, n_exact: int = 48, seed: int = 3002) -> dict:
        """p-quantile of the SISE time mixture over a window of ages, the satellites ``sats`` and the cutoffs.

        All (cutoff, satellite, age) epochs of the window with the given ``stride`` (in grid steps) have equal weight. The
        sampling estimator (``k_per_epoch`` draws per epoch) is applied to all epochs; the exact Imhof mixture quantile
        (:func:`lunar_odts.sise.mixture_quantile`) to ``n_exact`` evenly spaced epochs of the same pool, where the sampling
        estimator is also evaluated, as a check. ``parts`` selects the covariance parts (:meth:`cov8`); ``rep`` adds the
        representation error as the mean. Returns a dict with ``sampled``, ``se`` (standard error of the sampled value),
        ``exact_subsample``, ``sampled_subsample``, ``se_subsample``, ``n_epochs``, ``n_exact`` [m or m/s].
        """
        P, mu = self._pool(kind, parts, rep, sats, cutoffs, age_lo_s, age_hi_s, stride)
        q, se = _sise.mixture_quantile_sampled(p, P, mu, K_per_epoch=k_per_epoch, seed=seed)
        out = {"sampled": q, "se": se, "n_epochs": int(len(P))}
        if n_exact:
            sel = np.unique(np.linspace(0, len(P) - 1, min(n_exact, len(P))).round().astype(int))
            out["exact_subsample"] = _sise.mixture_quantile(p, P[sel], mu[sel])
            qs, ses = _sise.mixture_quantile_sampled(p, P[sel], mu[sel], K_per_epoch=max(k_per_epoch, 20000), seed=seed + 1)
            out["sampled_subsample"], out["se_subsample"], out["n_exact"] = qs, ses, int(len(sel))
        return out

    def sise_vs_age(self, kind: str = "pos", p: float = 0.95, bin_s: float = 3600.0, **kwargs) -> dict:
        """:meth:`sise_percentile` (sampling only, ``n_exact=0``) in age bins of ``bin_s``: ``{"age_lo_s", "age_hi_s",
        "value", "se"}`` arrays; the keyword arguments are those of :meth:`sise_percentile`."""
        kwargs = {**kwargs, "n_exact": 0}
        top = float(self.ages[-1]) - 1e-6
        edges = np.arange(0.0, top + bin_s, bin_s)
        lo, hi, val, se = [], [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            if a >= top:
                break
            r = self.sise_percentile(kind, p, age_lo_s=a, age_hi_s=min(b, top + 2e-6 + 1.0), **kwargs)
            lo.append(a), hi.append(min(b, top)), val.append(r["sampled"]), se.append(r["se"])
        return {"age_lo_s": np.array(lo), "age_hi_s": np.array(hi), "value": np.array(val), "se": np.array(se)}

    def position_rss(self, parts: Sequence[str] | None = None) -> np.ndarray:
        """sqrt(trace of the 3 x 3 position covariance) [m], shape (n_cut, n_sat, na)."""
        P = self.cov8(parts)
        return np.sqrt(np.trace(P[..., :3, :3], axis1=-2, axis2=-1))

    # -- persistence -------------------------------------------------------------------------
    def save(self, path) -> Path:
        """Write the arrays to ``path`` (``.npz``) and the metadata inside it; returns the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {"cutoffs_s": self.cutoffs_s, "ages": self.ages, "P_x": self.P_x, "P_con": self.P_con}
        for g, v in self.contrib.items():
            arrs[f"contrib__{g}"] = v
        if self.rep_pos is not None:
            arrs["rep_pos"], arrs["rep_vel"] = self.rep_pos, self.rep_vel
        meta = {"meta": self.meta, "sats": list(self.sats), "group_table": _jsonable(self.group_table)}
        arrs["meta_json"] = np.array(json.dumps(meta, default=str))
        np.savez_compressed(path, **arrs)
        return path


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def load_result(path) -> ScenarioResult:
    """Read a result written by :meth:`ScenarioResult.save`."""
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        contrib = {k[len("contrib__"):]: z[k] for k in z.files if k.startswith("contrib__")}
        return ScenarioResult(meta["meta"], tuple(meta["sats"]), z["cutoffs_s"], z["ages"], z["P_x"], z["P_con"], contrib,
                              z["rep_pos"] if "rep_pos" in z.files else None, z["rep_vel"] if "rep_vel" in z.files else None,
                              meta["group_table"])


# ---------------------------------------------------------------------------------------------
# The standard run
# ---------------------------------------------------------------------------------------------
def _dynamics_names(estimated, groups):
    nm = [e.name for e in estimated] + [n for g in groups for n in g.names]
    return [n for n in nm if _O.dynamics_parameter(n) is not None]


def _prune(group: ConsiderGroup, reached: set) -> ConsiderGroup | None:
    keep = [i for i, n in enumerate(group.names) if n in reached]
    if not keep:
        return None
    if len(keep) == len(group.names):
        return group
    return ConsiderGroup(group.name, tuple(group.names[i] for i in keep), group.cov[np.ix_(keep, keep)])


def run_scenario(design: str, arch, clock_class: str = "rafs", n_sats: int = 6, data_days: float = 3.0,
                 predict_hours: float = 24.0, step_s: float = 60.0, n_filter: int = 20, groups="physical",
                 message="auto", cutoffs=None, workers: int = 4, *, et0: float | None = None, clock_noise: bool = True,
                 meas_scale: float = 1.0, prior_scale: float = 1.0, group_scale: Mapping[str, float] | None = None,
                 n_omit: int = 30, orbit_psd: float = 0.0, srp_prior: float = SRP_PRIOR_SIGMA, segment_s: float = 21600.0,
                 rtol: float = 1.0e-12, backend: str = "srif", verbose: bool = False,
                 estimate: Sequence[str] = DEFAULT_ESTIMATE, arc_method: str = "single") -> ScenarioResult:
    """Standard scenario: reference arcs, filter over the data arc, predictions and message errors.

    Parameters
    ----------
    design : ``"s_elfo"`` or ``"clfo"``; the first ``n_sats`` satellites (planes ``n_sats // 2``) of
        :func:`lunar_odts.reference_orbits.reference_states` at the epoch ``et0`` (default 2026-03-01 00:00 TDB).
    arch : str or :class:`Architecture` (:func:`architecture`).
    clock_class : key of :data:`lunar_odts.clocks.CLOCK_CLASSES` (two-state clocks).
    data_days : length of the data arc [d]; ``predict_hours`` [h] of prediction after each cutoff; ``step_s`` [s] grid step
        (measurements, filter steps and ages).
    n_filter : degree of the filter's gravity model (the truth-side field is not simulated: covariance analysis).
    groups : ``"physical"`` (:func:`physical_groups`), ``"none"``, or a list of group names to keep (the others are dropped:
        not considered, their measurement partials are ignored). SRP is estimated in every case.
    message : ``"auto"`` (:func:`default_message`), None (no representation error), ``("chebyshev", T_s, N)`` or
        ``("keplerian", T_s)``.
    cutoffs : data cutoffs as hours after the start epoch (default ``[24 data_days]``); each must lie within the data arc.
        A prediction of ``predict_hours`` is made from each.
    workers : worker processes for the reference arcs and the representation errors (at least 1).
    arc_method : ``"single"`` (default): one :func:`lunar_odts.odts.reference_arc` per satellite, parallel over satellites;
        ``"two_pass"``: :func:`lunar_odts.odts.reference_arcs`, parallel over (satellite, segment), bit-identical for every
        ``workers``. Benchmarks (results/benchmark/benchmark.md) show two_pass about 10% faster in wall time for a 6-satellite
        run with 12 workers but 10% more CPU and memory; single is the default because every experiment result was computed
        with it.
        The two differ by the integration error of the adaptive state (see :func:`lunar_odts.odts.reference_arcs`).
    clock_noise : False switches the clock process noise off (q1 = q2 = 0). ``meas_scale`` multiplies every measurement
        sigma. ``prior_scale`` multiplies the prior sigmas of orbit and clock states. ``group_scale`` maps a group name to a
        factor on its sigmas. ``orbit_psd`` is the white-acceleration PSD [km^2/s^3] (default 0: none).
    backend : ``"srif"`` (default) or ``"kf"`` (covariance form, same results, used as a speed/robustness check).
    estimate : names moved from the consider groups into the estimated state x, with the group sigma as prior: a group name
        (all its parameters), ``"lunar_station"`` (the ``stn_<name>_x/y/z`` of the surface station(s) only) or single parameter
        names. Default ``("lunar_station",)``: a site known to ~10 m is estimated, its range bias stays considered. ``estimate=()``
        considers everything: the ignore-c filter then trusts the biased lunar link at full weight, and adding A4 can make the
        consider SISE worse (a finding, reproduced by this setting). Names whose group is not kept or that no measurement
        reaches are skipped, so A1 and A3 results do not depend on it.

    Speed: call :func:`limit_threads` first in the script (one BLAS thread; multi-threaded BLAS can make a filter step hundreds of
    times slower on a loaded machine). The library sets no environment variable on import.

    Returns a :class:`ScenarioResult`. Simplifications: instantaneous geometry (no light time), constant consider parameters
    over the arc, measurement noise white and independent, A1 range-rate sigma 0.1 mm/s and range 1 m (assumptions of
    :mod:`lunar_odts.measurements`), time transfer independent of the orbit error.
    """
    t_start = time.time()
    log = (lambda *a: print(f"[{time.time() - t_start:7.1f}s]", *a, flush=True, file=__import__("sys").stderr)) if verbose else (lambda *a: None)
    ar = arch if isinstance(arch, Architecture) else architecture(arch)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if arc_method not in ("two_pass", "single"):
        raise ValueError("arc_method must be 'two_pass' or 'single'")
    et0 = _ro.DEFAULT_ET0 if et0 is None else float(et0)
    data_s = data_days * DAY
    predict_s = predict_hours * 3600.0
    cut_h = [data_days * 24.0] if cutoffs is None else [float(c) for c in cutoffs]
    if not cut_h or min(cut_h) < 0.0 or max(cut_h) * 3600.0 > data_s + 1e-6:
        raise ValueError("cutoffs must lie within the data arc (hours after the start epoch)")
    n_data = int(round(max(cut_h) * 3600.0 / step_s))
    n_pred = int(round(predict_s / step_s))
    n_ep = int(round(max(cut_h) * 3600.0 / step_s)) + n_pred + 1
    et = et0 + step_s * np.arange(n_ep)
    kc = [int(round(c * 3600.0 / step_s)) for c in cut_h]
    sats = [f"sat{i + 1}" for i in range(n_sats)]
    xs0 = _ro.reference_states(design, et0, n_sats, max(n_sats // 2, 1))
    msg = default_message(design) if (isinstance(message, str) and message == "auto") else message

    # ---- model and context
    field = GravityField.load(100).truncated(max(n_omit, n_filter))
    et_end = float(et[-1])
    force = ForceModel.from_spice(et0, et_end, n_max=n_filter, field=field)
    ctx = build_context(et0, et_end)
    log("tables built")

    # ---- groups and estimated parameters
    cls = _clocks.CLOCK_CLASSES[clock_class]
    if not clock_noise:
        cls = _clocks.ClockModel(cls.name + "_noiseless", 0.0, 0.0, 0.0, 2, cls.notes, cls.drift_rate_sigma)
    estimated = [_O.EstimatedParameter(f"srp_scale_{s}", srp_prior) for s in sats]
    table: dict = {}
    gl: list = []
    if not (isinstance(groups, str) and groups == "none"):
        phys = physical_groups(design, et0, n_sats=n_sats, data_days=max(cut_h) / 24.0, predict_hours=predict_hours, n_filter=n_filter,
                               n_omit=n_omit, clock_class=clock_class, sat_names=sats, field=field)
        keep = list(phys) if (isinstance(groups, str) and groups == "physical") else list(groups)
        unknown = [g for g in keep if g not in phys]
        if unknown:
            raise KeyError(f"unknown groups {unknown}; available {sorted(phys)}")
        for g in keep:
            grp, tab = phys[g]
            fac = (group_scale or {}).get(g, 1.0)
            if fac != 1.0:
                grp = ConsiderGroup(grp.name, grp.names, grp.cov * fac**2)
            gl.append(grp)
            table[g] = tab
    # ---- move requested consider parameters into the estimated state (group sigma as prior)
    lun_prefixes = tuple(f"stn_{st.name}_" for st in _stn.default_lunar_stations())
    moved: dict = {}
    for item in estimate:
        group_names = {g.name for g in gl}
        if item == "lunar_station":
            sel = lambda n: n.startswith(lun_prefixes)
            only = None
        elif item in group_names:
            sel = lambda n: True
            only = item
        else:
            sel = lambda n, nm=item: n == nm
            only = None
        for gi, g in enumerate(gl):
            if g is None or (only is not None and g.name != only):
                continue
            take = [i for i, n in enumerate(g.names) if sel(n)]
            if not take:
                continue
            moved.update({g.names[i]: float(g.sigmas[i]) for i in take})
            rest = [i for i in range(len(g.names)) if i not in take]
            gl[gi] = ConsiderGroup(g.name, tuple(g.names[i] for i in rest), g.cov[np.ix_(rest, rest)]) if rest else None
        gl = [g for g in gl if g is not None]
    estimated = estimated + [_O.EstimatedParameter(n, sg) for n, sg in moved.items()]
    # ---- reference arcs in parallel (per satellite, own SRP sensitivity)
    prior_orb = np.array([PRIOR_SIGMA_POSITION_KM] * 3 + [PRIOR_SIGMA_VELOCITY_KM_S] * 3) * prior_scale
    prior_clk = (PRIOR_SIGMA_CLOCK_S * prior_scale, PRIOR_SIGMA_DRIFT * prior_scale)
    # the dynamics parameters of the problem, before pruning by what the measurements reach (they all reach the dynamics)
    dyn_names = _dynamics_names(estimated, gl)
    dyn_params = [_O.dynamics_parameter(n) for n in dyn_names]
    arc_params = []
    for s in sats:
        arc_params.append(tuple(p for p in dyn_params if not (p.name.startswith("srp_scale_") and p.name != f"srp_scale_{s}")))
    _SPEC.clear()
    t_a = time.time()
    _SPEC.update(force=force, x0=list(xs0), et=et, arc_params=arc_params, segment_s=segment_s, rtol=rtol)
    if arc_method == "two_pass":
        arcs_l = _O.reference_arcs(force, list(xs0), et, arc_params, segment_s, rtol, workers)
    else:
        arcs_l = _map(_arc_worker, list(range(n_sats)), workers)
    t_arc = time.time() - t_a
    arcs = dict(zip(sats, arcs_l))
    states = {s: a.states for s, a in arcs.items()}
    log("reference arcs", n_sats, "sats", len(dyn_params), "dynamics parameters")

    # ---- measurements on the data arc
    nd = n_data + 1
    names = sats
    blocks = []
    states_d = {s: states[s][:nd] for s in sats}
    if ar.a1:
        b, _ = _sched.build_a1(ctx, et[:nd], [states_d[s] for s in sats], names, ar.hours_per_day)
        blocks += b
        blocks += [ground_time_transfer(x.et, 0.0, x.participants[1], x.participants[0], ar.time_transfer_sigma_s)
                   for x in b if x.kind == "range"]
    if ar.a2:
        blocks += _sched.build_a2(ctx, et[:nd], [states_d[s] for s in sats], names, None, shortfall_db=ar.shortfall_db)
    if ar.a3:
        blocks += _sched.build_a3(et[:nd], [states_d[s] for s in sats], names)
    if ar.a4:
        b = _sched.build_a4(ctx, et[:nd], [states_d[s] for s in sats], names)
        blocks += b
        blocks += [ground_time_transfer(x.et, 0.0, x.participants[1], x.participants[0], ar.time_transfer_sigma_s)
                   for x in b if x.kind == "range"]
    if meas_scale != 1.0:
        for b in blocks:
            b.sigma = b.sigma * meas_scale
    n_rows = int(sum(len(b.et) for b in blocks))
    log("measurement blocks", len(blocks), "rows", n_rows)

    # ---- prune groups to what is reached; ignore the partials of groups that are off
    reached = {n for b in blocks for n, a in b.partials.items() if np.any(a)}
    reached |= {n for n in dyn_names} | {f"clka_{s}" for s in sats}
    estimated = [e for e in estimated if e.name in reached or e.name.startswith("srp_scale_")]
    gl2 = []
    for g in gl:
        pg = _prune(g, reached)
        if pg is not None:
            gl2.append(pg)
    in_xc = {e.name for e in estimated} | {n for g in gl2 for n in g.names} | {f"clk_{s}" for s in sats}
    ign = {n: "group not considered in this run" for b in blocks for n, a in b.partials.items() if np.any(a) and n not in in_xc}

    sat_objs = [_O.Satellite(s, xs0[i], prior_orb, clock=cls, sigma_clock=prior_clk, orbit_psd=orbit_psd) for i, s in enumerate(sats)]
    problem = _O.OdProblem(force, et, sat_objs, blocks, estimated, gl2, ign, segment_s=segment_s, rtol=rtol, arcs=arcs)
    log("problem", problem.n, "states", problem.n_c, "consider parameters", problem.n_rows, "rows")

    # ---- filter over the data arc; copies at the cutoffs
    est = problem.make_estimator(1, backend)
    kept: dict = {}
    t_f = time.time()
    for k in range(max(kc) + 1):
        if k > 0:
            est.time_update(*problem.step_matrices(k - 1))
        Hx, Hc, sg = problem.rows(k)
        if len(sg):
            est.measurement_update(np.zeros((len(sg), 1)), Hx, Hc, sg)
        if k in kc:
            kept[k] = copy.deepcopy(est)
    t_filter = time.time() - t_f
    log("filter", round(t_filter, 1), "s")

    # ---- predictions
    idx8 = [np.concatenate([problem.orbit_indices(s), problem.clock_indices(s)]) for s in sats]
    gcols, i0 = {}, 0
    for g in gl2:
        gcols[g.name] = (np.arange(i0, i0 + len(g.names)), g.cov)
        i0 += len(g.names)
    na = n_pred + 1
    n_cut = len(kc)
    Px = np.zeros((n_cut, n_sats, na, 8, 8))
    Pc = np.zeros_like(Px)
    contrib = {g: np.zeros_like(Px) for g in gcols}
    t_p = time.time()
    for ic, k0 in enumerate(kc):
        e = copy.deepcopy(kept[k0])
        for j in range(na):
            if j > 0:
                e.time_update(*problem.step_matrices(k0 + j - 1))
            P = e.covariance()
            S = e.sensitivity()
            for si, ix in enumerate(idx8):
                S8 = S[ix]
                Px[ic, si, j] = P[np.ix_(ix, ix)] * np.outer(_SCALE8, _SCALE8)
                tot = np.zeros((8, 8))
                for g, (cols, cov) in gcols.items():
                    Sg = S8[:, cols]
                    cg = Sg @ cov @ Sg.T * np.outer(_SCALE8, _SCALE8)
                    contrib[g][ic, si, j] = cg
                    tot += cg
                Pc[ic, si, j] = Px[ic, si, j] + tot
        log("prediction from cutoff", ic + 1, "of", n_cut)
    t_pred = time.time() - t_p

    # ---- representation error of the message
    ages = step_s * np.arange(na)
    rep_pos = rep_vel = None
    t_r = time.time()
    if msg is not None:
        _SPEC.update(arcs=[arcs[s] for s in sats], kc=kc, predict_s=predict_s, ages=ages, message=tuple(msg))
        jobs = [(ic, i) for ic in range(n_cut) for i in range(n_sats)]
        res = _map(_rep_worker, jobs, workers)
        rep_pos = np.array([r[0] for r in res]).reshape(n_cut, n_sats, na, 4)
        rep_vel = np.array([r[1] for r in res]).reshape(n_cut, n_sats, na, 4)
    t_rep = time.time() - t_r
    _SPEC.clear()
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    to_mib = (1.0 if os.uname().sysname == "Darwin" else 1024.0) / 2**20     # ru_maxrss: bytes on macOS, kB on Linux
    meta = dict(design=design, architecture=ar.name, clock_class=clock_class, n_sats=n_sats, data_days=data_days,
                predict_hours=predict_hours, step_s=step_s, n_filter=n_filter, n_omit=n_omit, groups=[g.name for g in gl2],
                groups_requested=groups if not isinstance(groups, str) else groups, estimate=[e.name for e in estimated if not e.name.startswith("srp_scale_")], message=list(msg) if msg is not None else None,
                cutoffs_h=cut_h, clock_noise=clock_noise, meas_scale=meas_scale, prior_scale=prior_scale, orbit_psd=orbit_psd,
                shortfall_db=ar.shortfall_db, time_transfer_sigma_s=ar.time_transfer_sigma_s, srp_prior=srp_prior, et0=et0,
                n_states=problem.n, n_consider=problem.n_c, n_rows=n_rows, backend=backend, workers=workers, arc_method=arc_method,
                runtime_s=dict(total=time.time() - t_start, arcs=t_arc, filter=t_filter, prediction=t_pred, representation=t_rep),
                peak_rss_mib=dict(main=rss_self * to_mib, children_max=rss_child * to_mib))
    return ScenarioResult(meta, tuple(sats), np.array([c * 3600.0 for c in cut_h]), ages, Px, Pc, contrib, rep_pos, rep_vel, table)
