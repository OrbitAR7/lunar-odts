"""Parameters shared by the dynamics and the measurement models.

A parameter name is global: the same name means the same physical error wherever it enters. For
example ``earth_off_x`` moves the Earth's MCI position in the third-body force, in the tidal
potential and in the Earth stations and GNSS satellites of the measurements; ``pa_rot_x`` rotates
the gravity field and a lunar surface station. Parameters are offsets from their nominal values
(``Parameter.nominal``); a mapping ``params`` name -> value is what the force and measurement
models take, with missing names at nominal.

Units: km, s, rad as stated per parameter. Conventions of the rotations: Q = I - [theta x]
(first order in theta), so that the error rotation acts as ``r_inertial = R^T Q^T r_body`` for
a rotation R from inertial to body axes (lunar PA frame, ITRF93).

====================  ==========================================  ==========================
kind                  meaning                                     names
====================  ==========================================  ==========================
``srp_scale``         SRP scale eta [-], nominal 1                ``srp_scale``, or per
                                                                  satellite ``srp_scale_<sat>``
``gravity_C/S``       additive offset of Cbar_nm, Sbar_nm [-]     ``C_n_m``, ``S_n_m``
``pa_rotation``       lunar orientation error theta [rad]         ``pa_rot_x/y/z``
``earth_offset``      Earth MCI position offset [km]              ``earth_off_x/y/z``
``sun_offset``        Sun MCI position offset [km]                ``sun_off_x/y/z``
``gm_moon``           offset of the lunar GM [km^3/s^2]           ``gm_moon``
``k2``                offset of the lunar Love number k2 [-]      ``k2``
``station_offset``    station position offset [km], body-fixed    ``stn_<name>_x/y/z``
``eop_rotation``      ITRF93 -> J2000 error angles [rad]          ``eop_rot_x/y/z``
``gnss_orbit_offset`` GNSS satellite offset [km], J2000 axes      ``gps_<slot>_x/y/z``
``gnss_clock``        GNSS satellite clock offset [s]             ``gps_<slot>_clk``
``range_bias``        range bias of a station [km]                ``rbias_<name>``
``clock_bias``        clock phase (time) offset [s]               ``clk_<id>``
``clock_drift``       clock fractional frequency offset [s/s]     ``clkd_<id>``
``clock_drift_rate``  clock frequency drift rate [1/s]            ``clka_<id>``
====================  ==========================================  ==========================
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "Parameter", "srp_scale_parameter", "SRP_SCALE_SAT_PREFIX", "gravity_parameter", "pa_rotation_parameters",
    "earth_offset_parameters", "sun_offset_parameters", "gm_moon_parameter", "k2_parameter",
    "station_offset_parameters", "eop_rotation_parameters", "gnss_orbit_offset_parameters",
    "gnss_clock_parameter", "range_bias_parameter", "clock_parameters",
]

_AXES = "xyz"


@dataclass(frozen=True)
class Parameter:
    """One parameter with an analytic partial.

    Attributes
    ----------
    name : str
        Key in the ``params`` mapping.
    kind : str
        See the table in the module docstring.
    nominal : float
        Value used when the name is absent from ``params``.
    scale : float
        Used only for the integration tolerance of the sensitivity of the dynamics: the absolute
        tolerance of S_ik = d x_i / d p is atol_x_i / scale. Chosen so that the floor is at most
        about 1e-3 of the smallest sensitivity met in the tests: 1 for the SRP scale, the
        coefficients and the rotation angles (sensitivities of order 1e-1 to 1e4 km per unit), 1e3
        for the Earth offset (about 5e-3 km/km) and 1e6 for the Sun offset (about 5e-8 km/km).
        Measurement-only parameters have no dynamics and keep the default.
    n, m, axis : int
        Degree and order (gravity) or axis 0, 1, 2 (rotations and offsets).
    """

    name: str
    kind: str
    nominal: float = 0.0
    scale: float = 1.0
    n: int = 0
    m: int = 0
    axis: int = 0


SRP_SCALE_SAT_PREFIX = "srp_scale_"


def srp_scale_parameter(sat: str | None = None) -> Parameter:
    """SRP scale eta (dimensionless, nominal 1).

    Without ``sat`` the name is ``srp_scale``: one scale shared by every satellite. With ``sat`` it is
    ``srp_scale_<sat>``, the scale of that satellite alone (a constellation has one cannonball
    area-to-mass ratio and reflectivity per spacecraft); both have kind ``srp_scale`` and the same
    sensitivity of the satellite's own orbit, d x / d eta = (the response to the acceleration a_srp1 of
    nominal scale 1). A problem holds either the shared parameter or per-satellite ones, not both
    (:class:`lunar_odts.odts.OdProblem`).
    """
    name = "srp_scale" if sat is None else f"{SRP_SCALE_SAT_PREFIX}{sat}"
    return Parameter(name, "srp_scale", nominal=1.0, scale=1.0)


def gravity_parameter(kind: str, n: int, m: int) -> Parameter:
    """Offset of the fully normalised coefficient Cbar_nm (kind ``"C"``) or Sbar_nm (``"S"``)."""
    if kind not in ("C", "S") or not 0 <= m <= n:
        raise ValueError(f"bad gravity parameter {(kind, n, m)}")
    if kind == "S" and m == 0:
        raise ValueError("Sbar_n0 does not exist")
    return Parameter(f"{kind}_{n}_{m}", f"gravity_{kind}", scale=1.0, n=n, m=m)


def pa_rotation_parameters() -> list[Parameter]:
    """Small angles theta_x, theta_y, theta_z [rad] of the lunar orientation error (nominal 0)."""
    return [Parameter(f"pa_rot_{a}", "pa_rotation", scale=1.0, axis=i) for i, a in enumerate(_AXES)]


def earth_offset_parameters() -> list[Parameter]:
    """Constant MCI offsets [km] of the Earth's position (ephemeris error), nominal 0."""
    return [Parameter(f"earth_off_{a}", "earth_offset", scale=1.0e3, axis=i) for i, a in enumerate(_AXES)]


def sun_offset_parameters() -> list[Parameter]:
    """Constant MCI offsets [km] of the Sun's position (ephemeris error), nominal 0."""
    return [Parameter(f"sun_off_{a}", "sun_offset", scale=1.0e6, axis=i) for i, a in enumerate(_AXES)]


def gm_moon_parameter() -> Parameter:
    """Additive offset [km^3/s^2] of the lunar GM, nominal 0."""
    return Parameter("gm_moon", "gm_moon", scale=1.0)


def k2_parameter() -> Parameter:
    """Additive offset of the lunar Love number k2 [-], nominal 0 (k2 = ForceModel.k2 + offset)."""
    return Parameter("k2", "k2", scale=1.0)


def station_offset_parameters(station: str) -> list[Parameter]:
    """Offsets [km] of a station's position in its body-fixed frame (ITRF93 or MOON_ME), nominal 0."""
    return [Parameter(f"stn_{station}_{a}", "station_offset", axis=i) for i, a in enumerate(_AXES)]


def eop_rotation_parameters() -> list[Parameter]:
    """Small angles [rad] of the ITRF93 -> J2000 rotation error, Q = I - [theta x], nominal 0."""
    return [Parameter(f"eop_rot_{a}", "eop_rotation", axis=i) for i, a in enumerate(_AXES)]


def gnss_orbit_offset_parameters(slot: str) -> list[Parameter]:
    """Offsets [km] of the position of a GNSS satellite (slot ID such as "A1") in J2000 axes, nominal 0."""
    return [Parameter(f"gps_{slot}_{a}", "gnss_orbit_offset", axis=i) for i, a in enumerate(_AXES)]


def gnss_clock_parameter(slot: str) -> Parameter:
    """Clock offset [s] of a GNSS satellite (the pseudorange changes by -c times it), nominal 0."""
    return Parameter(f"gps_{slot}_clk", "gnss_clock")


def range_bias_parameter(station: str) -> Parameter:
    """Range bias [km] of a ground station, nominal 0."""
    return Parameter(f"rbias_{station}", "range_bias")


def clock_parameters(clock_id: str, n_states: int = 2) -> list[Parameter]:
    """Clock state parameters of the clock ``clock_id`` (a satellite name or ``"rx"``).

    Two states: phase offset ``clk_<id>`` [s] and fractional frequency offset ``clkd_<id>`` [s/s];
    three states add the drift rate ``clka_<id>`` [1/s]. The bias name is the one the measurement
    functions already use (``clk_<id>``, partial +-c in :mod:`lunar_odts.measurements`).
    Nominal 0; no dynamics partials (the clock is propagated by :mod:`lunar_odts.clocks`).
    """
    if n_states not in (2, 3):
        raise ValueError("n_states must be 2 or 3")
    out = [Parameter(f"clk_{clock_id}", "clock_bias"), Parameter(f"clkd_{clock_id}", "clock_drift")]
    if n_states == 3:
        out.append(Parameter(f"clka_{clock_id}", "clock_drift_rate"))
    return out
