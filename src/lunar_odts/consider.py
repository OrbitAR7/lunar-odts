"""Consider groups: named parameter lists with prior covariance blocks.

A group is a :class:`lunar_odts.estimator.ConsiderGroup`. Parameter names are the global names of
:mod:`lunar_odts.parameters`; sigmas are 1-sigma offsets from the nominal value in the units of the
parameter (km, rad, s, or dimensionless). The factories here only build the names and the
covariance blocks; they take the sigmas as arguments. Every group has independent parameters
(diagonal covariance): the only published information used, the coefficient sigmas of the gravity
file, has no correlations.

Gravity
-------
* :func:`gravity_commission`: the coefficients the filter model contains (degrees 2 to N_filter),
  sigma = the calibrated 1-sigma of the GRGM1200A file (``GravityField.sigma_c/sigma_s``).
* :func:`gravity_omission`: the coefficients it omits (degrees N_filter + 1 to N_cons), with the
  sigma of a degree-variance rule, not the file sigmas. Per degree n the total power of the field is
  sigma_n^2 = sum_m (Cbar_nm^2 + Sbar_nm^2) (the sphere mean of the squared degree-n harmonic, the
  quantity used in :func:`lunar_odts.gravity.degree_spectrum`), and it is spread over the 2n + 1
  coefficients of the degree, so that every coefficient of the degree has the variance
  sigma_nm^2 = sigma_n^2 / (2n + 1). The file sigmas are not used here because they are the formal
  accuracy of the estimate (3e-7 of the coefficients' own size for degrees 21 to 50, docs/models.md)
  and say nothing about what the coefficients omitted from the filter contribute. The rule uses the
  coefficients of the file itself as the realisation of the field's power; it is a Kaula-type rule
  in that the variance is a function of degree only, but it takes the degree power from the lunar
  coefficients instead of Kaula's (1966) Earth law sigma_n ~ 1e-5/n^2, which is not used.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import parameters as _p
from .estimator import ConsiderGroup
from .gravity import GravityField

__all__ = [
    "gravity_commission", "gravity_omission", "stations", "eop", "gnss_orbit", "gnss_clock",
    "lunar_ephemeris", "lunar_orientation", "srp", "clock_model", "range_bias", "tide",
]


def _coefficient_names(n_lo: int, n_hi: int):
    out = []
    for n in range(n_lo, n_hi + 1):
        out += [("C", n, m) for m in range(n + 1)] + [("S", n, m) for m in range(1, n + 1)]
    return out


def gravity_commission(field: GravityField, n_filter: int, n_min: int = 2) -> ConsiderGroup:
    """Coefficients ``C_n_m``, ``S_n_m`` of degrees ``n_min .. n_filter`` with the file's 1-sigma.

    ``field`` must hold the degree ``n_filter``; its ``sigma_c``, ``sigma_s`` are the calibrated
    uncertainties of the GRGM1200A file. Raises if a sigma is not positive.
    """
    if not 1 <= n_min <= n_filter <= field.n_max:
        raise ValueError("need 1 <= n_min <= n_filter <= the degree of the field")
    items = _coefficient_names(n_min, n_filter)
    sig = np.array([(field.sigma_c if k == "C" else field.sigma_s)[n, m] for k, n, m in items])
    if not np.all(sig > 0.0):
        raise ValueError("a coefficient has a non-positive file sigma")
    return ConsiderGroup.from_sigmas("gravity_commission", [f"{k}_{n}_{m}" for k, n, m in items], sig)


def gravity_omission(field: GravityField, n_filter: int, n_cons: int, factor: float = 1.0) -> ConsiderGroup:
    """Omitted coefficients of degrees ``n_filter + 1 .. n_cons`` with sigma_nm = factor sigma_n / sqrt(2n + 1).

    sigma_n^2 = sum_m (Cbar_nm^2 + Sbar_nm^2) from the coefficients of ``field`` (module docstring);
    ``field`` must hold degree ``n_cons``. ``factor`` scales all sigmas (default 1).
    """
    if not 0 <= n_filter < n_cons <= field.n_max:
        raise ValueError("need 0 <= n_filter < n_cons <= the degree of the field")
    items = _coefficient_names(n_filter + 1, n_cons)
    sig_n = np.sqrt(np.sum(field.cbar**2 + field.sbar**2, axis=1))
    sig = np.array([factor * sig_n[n] / np.sqrt(2.0 * n + 1.0) for _, n, _ in items])
    if not np.all(sig > 0.0):
        raise ValueError("a degree has zero power")
    return ConsiderGroup.from_sigmas("gravity_omission", [f"{k}_{n}_{m}" for k, n, m in items], sig)


def stations(names: Sequence[str], sigma_km) -> ConsiderGroup:
    """Station position offsets ``stn_<name>_x/y/z`` [km] (body-fixed axes); sigma scalar or per station."""
    sig = np.broadcast_to(np.asarray(sigma_km, dtype=float), (len(names),))
    nm, sg = [], []
    for s, v in zip(names, sig):
        nm += [p.name for p in _p.station_offset_parameters(s)]
        sg += [v] * 3
    return ConsiderGroup.from_sigmas("stations", nm, sg)


def range_bias(names: Sequence[str], sigma_km) -> ConsiderGroup:
    """Range biases ``rbias_<name>`` [km] of stations; sigma scalar or per station."""
    return ConsiderGroup.from_sigmas("range_bias", [_p.range_bias_parameter(s).name for s in names],
                                     np.broadcast_to(np.asarray(sigma_km, dtype=float), (len(names),)))


def eop(sigma_rad) -> ConsiderGroup:
    """ITRF93 -> J2000 rotation error angles ``eop_rot_x/y/z`` [rad]."""
    return ConsiderGroup.from_sigmas("eop", [p.name for p in _p.eop_rotation_parameters()], sigma_rad)


def gnss_orbit(slots: Sequence[str], sigma_km) -> ConsiderGroup:
    """GNSS satellite position offsets ``gps_<slot>_x/y/z`` [km] (J2000 axes) for the given slots."""
    sig = np.broadcast_to(np.asarray(sigma_km, dtype=float), (len(slots),))
    nm, sg = [], []
    for s, v in zip(slots, sig):
        nm += [p.name for p in _p.gnss_orbit_offset_parameters(s)]
        sg += [v] * 3
    return ConsiderGroup.from_sigmas("gnss_orbit", nm, sg)


def gnss_clock(slots: Sequence[str], sigma_s) -> ConsiderGroup:
    """GNSS satellite clock offsets ``gps_<slot>_clk`` [s]."""
    return ConsiderGroup.from_sigmas("gnss_clock", [_p.gnss_clock_parameter(s).name for s in slots],
                                     np.broadcast_to(np.asarray(sigma_s, dtype=float), (len(slots),)))


def lunar_ephemeris(earth_sigma_km, sun_sigma_km=None) -> ConsiderGroup:
    """Earth (and optionally Sun) MCI position offsets ``earth_off_*`` and ``sun_off_*`` [km]."""
    nm = [p.name for p in _p.earth_offset_parameters()]
    sg = [earth_sigma_km] * 3
    if sun_sigma_km is not None:
        nm += [p.name for p in _p.sun_offset_parameters()]
        sg += [sun_sigma_km] * 3
    return ConsiderGroup.from_sigmas("lunar_ephemeris", nm, sg)


def lunar_orientation(sigma_rad) -> ConsiderGroup:
    """Lunar orientation error angles ``pa_rot_x/y/z`` [rad]."""
    return ConsiderGroup.from_sigmas("lunar_orientation", [p.name for p in _p.pa_rotation_parameters()], sigma_rad)


def srp(sigma) -> ConsiderGroup:
    """SRP scale offset ``srp_scale`` [-] from its nominal 1."""
    return ConsiderGroup.from_sigmas("srp", [_p.srp_scale_parameter().name], [sigma])


def tide(sigma) -> ConsiderGroup:
    """Offset of the Love number ``k2`` [-]."""
    return ConsiderGroup.from_sigmas("tide", [_p.k2_parameter().name], [sigma])


def clock_model(names: Sequence[str], sigmas) -> ConsiderGroup:
    """Clock-model parameters, for example drift rates ``clka_<id>`` [1/s] of two-state clocks.

    Names are those of :func:`lunar_odts.parameters.clock_parameters`; :mod:`lunar_odts.odts`
    supports ``clka_<id>`` for clocks with two states (the drift rate then enters the clock
    transition as the third column of the three-state transition matrix).
    """
    return ConsiderGroup.from_sigmas("clock_model", list(names), sigmas)
