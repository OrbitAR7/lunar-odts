"""Force model: lunar gravity field, Earth and Sun point masses, cannonball SRP with shadow.

Frame: MCI (ICRF axes, origin at the Moon's centre). Units: km, s, km/s, km/s^2. Time ``et`` =
TDB seconds past J2000. One configurable :class:`ForceModel` serves the truth model (high
degree, SRP scale 1) and the filter model (lower degree, SRP scale estimated).

Equations
---------
* Gravity field, evaluated in MOON_PA: a_mci = R^T Q^T a_pa(Q R r), where R is the J2000 ->
  MOON_PA rotation (a provider ``rotation(et)``), Q = I - [theta x] the first-order lunar
  orientation error (theta = 0 nominal), and a_pa from :func:`lunar_odts.gravity.harmonic_acceleration`.
  Gradient: R^T Q^T G_pa Q R.
* Third body (Earth, Sun) at geometric position r_b relative to the Moon: direct plus indirect
  acceleration a = GM (d/|d|^3 - r_b/|r_b|^3), d = r_b - r, written in Battin's form
  a = -(GM/|d|^3)(r + f(q) r_b), q = r.(r - 2 r_b)/(r_b.r_b), f(q) = q(3 + 3q + q^2)/(1 + (1+q)^(3/2))
  = (1+q)^(3/2) - 1 (Battin 1999, "An Introduction to the Mathematics and Methods of
  Astrodynamics", section 8.4; Montenbruck & Gill 2000 eq. 3.37), which avoids the cancellation of
  the direct and indirect terms. Gradient d a / d r = GM (3 dhat dhat^T - I)/|d|^3 (the indirect
  term does not depend on r); d a / d r_b = GM[(I - 3 dhat dhat^T)/|d|^3 - (I - 3 rbhat rbhat^T)/|r_b|^3].
* Cannonball SRP (Montenbruck & Gill 2000, section 3.4, eq. 3.75 with the shadow function of
  eq. 3.76): a = -nu eta Cr (A/m) P_sun (AU/|d|)^2 dhat, d = r_sun - r (spacecraft to Sun),
  P_sun = 4.56e-6 N/m^2 at 1 AU; N/m^2 * m^2/kg = m/s^2, divided by 1000 for km/s^2.
  eta is the estimated scale (1 in the truth). Gradient (nu constant): d a / d r =
  nu eta c (I - 3 dhat dhat^T)/|d|^3 with c = Cr (A/m) P (AU)^2.
* Shadow: conical model (Montenbruck & Gill 2000 section 3.4.2, eq. 3.79-3.94): apparent radii
  a = asin(R_sun/|d_sun|), b = asin(R_body/|d_body|), apparent separation c = angle between the
  directions to the Sun and the body; the visible fraction nu is 1 for c >= a + b, 0 for
  c <= b - a (umbra), 1 - b^2/a^2 for c <= a - b (annular), otherwise 1 - A/(pi a^2) with the
  circle-overlap area A (eq. 3.92-3.94). Moon and Earth are the occulting bodies and nu is the
  product of the two factors (exact unless both penumbrae overlap the Sun at once). The
  variational equations use d nu / d r = 0; the shadow function is continuous, its derivative
  is not, and the size of the neglect is measured in the tests.

Assumptions (stated, not mission values): Cr = 1.3 and A/m = 0.02 m^2/kg
(``constants.SRP_CR_DEFAULT`` and ``SRP_AREA_TO_MASS_DEFAULT_M2_KG``); no albedo, thermal, or
lunar radiation pressure; no relativistic or tidal accelerations (docs/models.md).

Parameters
----------
Each :class:`Parameter` has a name, a nominal value and an analytic ``d a / d p``. The ``params``
argument of the force-model methods is a mapping name -> value; missing names take the nominal
value. Conventions: ``srp_scale`` eta (nominal 1); ``C_n_m`` / ``S_n_m`` additive offsets to the
fully normalised coefficients (0); ``pa_rot_x/y/z`` theta [rad] about the PA axes (0);
``earth_off_x/y/z``, ``sun_off_x/y/z`` constant offsets [km] added to the body's MCI position (0);
``gm_moon`` an additive offset to the lunar GM [km^3/s^2] (0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from . import constants as K
from . import ephemeris as _eph
from . import frames as _frames
from . import gravity as _grav

__all__ = [
    "Parameter", "srp_scale_parameter", "gravity_parameter", "pa_rotation_parameters",
    "earth_offset_parameters", "sun_offset_parameters", "gm_moon_parameter",
    "battin_f", "third_body", "third_body_plain", "srp_cannonball", "shadow_fraction",
    "ForceModel",
]

_AXES = "xyz"
_M_S2_TO_KM_S2 = 1.0e-3


# ---------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Parameter:
    """One parameter with an analytic acceleration partial.

    Attributes
    ----------
    name : str
        Key in the ``params`` mapping.
    kind : str
        ``srp_scale``, ``gravity_C``, ``gravity_S``, ``pa_rotation``, ``earth_offset``,
        ``sun_offset`` or ``gm_moon``.
    nominal : float
        Value used when the name is absent from ``params``.
    scale : float
        Used only for the integration tolerance of the sensitivity: the absolute tolerance of
        S_ik = d x_i / d p is atol_x_i / scale. Chosen so that the floor is at most about 1e-3 of
        the smallest sensitivity met in the tests: 1 for the SRP scale, the coefficients and the
        rotation angles (sensitivities of order 1e-1 to 1e4 km per unit), 1e3 for the Earth offset
        (about 5e-3 km/km) and 1e6 for the Sun offset (about 5e-8 km/km).
    n, m, axis : int
        Degree and order (gravity) or axis 0, 1, 2 (rotation and offsets).
    """

    name: str
    kind: str
    nominal: float = 0.0
    scale: float = 1.0
    n: int = 0
    m: int = 0
    axis: int = 0


def srp_scale_parameter() -> Parameter:
    """SRP scale eta (dimensionless, nominal 1)."""
    return Parameter("srp_scale", "srp_scale", nominal=1.0, scale=1.0)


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


# ---------------------------------------------------------------------------------------------
# Third body
# ---------------------------------------------------------------------------------------------
def battin_f(q: float) -> float:
    """f(q) = q(3 + 3q + q^2)/(1 + (1+q)^(3/2)), equal to (1+q)^(3/2) - 1 without cancellation."""
    return q * (3.0 + q * (3.0 + q)) / (1.0 + (1.0 + q) ** 1.5)


def third_body(r, r_body, gm_body: float, gradient: bool = False):
    """Perturbing acceleration [km/s^2] of a point mass, Battin's form; optionally d a / d r.

    ``r`` is the spacecraft and ``r_body`` the body, both relative to the Moon [km], same axes.
    Returns a, or (a, d a/d r [1/s^2]).
    """
    r = np.asarray(r, dtype=float)
    rb = np.asarray(r_body, dtype=float)
    rb2 = rb @ rb
    q = (r @ (r - 2.0 * rb)) / rb2
    d = rb - r
    d2 = d @ d
    dn = math.sqrt(d2)
    inv3 = 1.0 / (d2 * dn)
    a = -gm_body * inv3 * (r + battin_f(q) * rb)
    if not gradient:
        return a
    dh = d / dn
    return a, gm_body * inv3 * (3.0 * np.outer(dh, dh) - np.eye(3))


def third_body_plain(r, r_body, gm_body: float) -> np.ndarray:
    """Direct minus indirect acceleration, GM (d/|d|^3 - r_b/|r_b|^3); the cross-check formula."""
    r = np.asarray(r, dtype=float)
    rb = np.asarray(r_body, dtype=float)
    d = rb - r
    return gm_body * (d / np.linalg.norm(d) ** 3 - rb / np.linalg.norm(rb) ** 3)


def _third_body_dr_body(r, rb, gm_body: float) -> np.ndarray:
    """d a / d r_body [1/s^2] of the third-body acceleration (direct + indirect)."""
    d = rb - r
    dn = np.linalg.norm(d)
    rbn = np.linalg.norm(rb)
    dh, bh = d / dn, rb / rbn
    eye = np.eye(3)
    return gm_body * ((eye - 3.0 * np.outer(dh, dh)) / dn**3 - (eye - 3.0 * np.outer(bh, bh)) / rbn**3)


# ---------------------------------------------------------------------------------------------
# SRP and shadow
# ---------------------------------------------------------------------------------------------
def shadow_fraction(r, r_sun, r_body, radius_body: float, radius_sun: float = K.SUN_RADIUS_KM) -> float:
    """Visible fraction nu of the solar disc for one occulting spherical body (conical model).

    ``r``, ``r_sun``, ``r_body``: spacecraft, Sun and body positions [km] in the same axes.
    M&G 2000 section 3.4.2 (eq. 3.79-3.94), see module docstring. Raises ValueError if the
    spacecraft is inside the body.
    """
    s_s = np.asarray(r_sun, dtype=float) - r
    s_b = np.asarray(r_body, dtype=float) - r
    d_s = float(np.linalg.norm(s_s))
    d_b = float(np.linalg.norm(s_b))
    if d_b <= radius_body:
        raise ValueError("spacecraft is inside the occulting body")
    a = math.asin(radius_sun / d_s)
    b = math.asin(radius_body / d_b)
    c = math.atan2(float(np.linalg.norm(np.cross(s_s, s_b))), float(s_s @ s_b))
    if c >= a + b:
        return 1.0
    if c <= b - a:
        return 0.0
    if c <= a - b:
        return 1.0 - (b / a) ** 2
    x = (c * c + a * a - b * b) / (2.0 * c)
    y = math.sqrt(max(a * a - x * x, 0.0))
    area = (a * a * math.acos(max(-1.0, min(1.0, x / a)))
            + b * b * math.acos(max(-1.0, min(1.0, (c - x) / b))) - c * y)
    return 1.0 - area / (math.pi * a * a)


def srp_cannonball(r, r_sun, cr: float, area_to_mass: float, nu: float = 1.0, gradient: bool = False):
    """Cannonball SRP acceleration [km/s^2] at eta = 1, optionally d a / d r [1/s^2] (nu constant).

    ``r_sun`` is the Sun's position relative to the Moon [km]. ``area_to_mass`` in m^2/kg.
    a = -nu Cr (A/m) P (AU/|d|)^2 dhat / 1000 with d = r_sun - r (M&G 2000 eq. 3.75).
    """
    d = np.asarray(r_sun, dtype=float) - r
    d2 = d @ d
    dn = math.sqrt(d2)
    c = nu * cr * area_to_mass * K.SRP_PRESSURE_1AU_N_M2 * _M_S2_TO_KM_S2 * K.AU_KM**2
    a = -c * d / (d2 * dn)
    if not gradient:
        return a
    dh = d / dn
    return a, c * (np.eye(3) - 3.0 * np.outer(dh, dh)) / (d2 * dn)


# ---------------------------------------------------------------------------------------------
# Force model
# ---------------------------------------------------------------------------------------------
def _skew_basis(k: int) -> np.ndarray:
    """E_k with E_k v = e_k x v."""
    e = np.zeros(3)
    e[k] = 1.0
    return np.array([[0.0, -e[2], e[1]], [e[2], 0.0, -e[0]], [-e[1], e[0], 0.0]])


_SKEW = [_skew_basis(k) for k in range(3)]


@dataclass
class ForceModel:
    """Configured acceleration model in MCI.

    Parameters
    ----------
    field : GravityField
        Coefficients (must hold at least degree ``n_max``).
    rotation : callable
        ``rotation(et)`` -> 3x3 matrix R, MCI (J2000 axes) -> MOON_PA. A
        :class:`lunar_odts.frames.RotationTable` or any callable (tests inject another).
    earth_position, sun_position : callable or None
        ``pos(et)`` -> Earth / Sun position relative to the Moon [km], J2000 axes. Required when
        the corresponding flag is on (the Sun for SRP as well).
    n_max : int
        Gravity degree and order used (the truth model 50, the filter model 20 by default).
    use_earth, use_sun, use_srp : bool
        Switches. ``n_max = 0`` with all three off is the two-body (central term) model.
    gm_moon : float or None
        Lunar GM [km^3/s^2]; default the field's.
    gm_earth, gm_sun : float
        Third-body GM [km^3/s^2] (DE440 values from ``constants``).
    cr, area_to_mass : float
        Cannonball reflectivity coefficient [-] and area-to-mass ratio [m^2/kg] (assumptions).
    use_shadow : bool
        Apply the Moon and Earth conical shadow to the SRP.
    radius_moon, radius_earth, radius_sun : float
        Radii [km] of the occulting bodies and of the Sun for the shadow model.

    Notes
    -----
    Methods take the MCI state ``x`` = (r [km], v [km/s]). The gravity field and the third-body
    accelerations do not depend on v, so ``d a / d v = 0``.
    """

    field: _grav.GravityField
    rotation: Callable[[float], np.ndarray]
    earth_position: Callable[[float], np.ndarray] | None = None
    sun_position: Callable[[float], np.ndarray] | None = None
    n_max: int = 20
    use_earth: bool = True
    use_sun: bool = True
    use_srp: bool = True
    gm_moon: float | None = None
    gm_earth: float = K.GM_EARTH
    gm_sun: float = K.GM_SUN
    cr: float = K.SRP_CR_DEFAULT
    area_to_mass: float = K.SRP_AREA_TO_MASS_DEFAULT_M2_KG
    use_shadow: bool = True
    radius_moon: float = K.MOON_MEAN_RADIUS_KM
    radius_earth: float = K.EARTH_EQUATORIAL_RADIUS_KM
    radius_sun: float = K.SUN_RADIUS_KM

    def __post_init__(self):
        if not 0 <= self.n_max <= self.field.n_max:
            raise ValueError("n_max exceeds the degree of the field")
        if self.gm_moon is None:
            self.gm_moon = self.field.gm
        if (self.use_earth or (self.use_srp and self.use_shadow)) and self.earth_position is None:
            raise ValueError("use_earth (and the Earth shadow) need earth_position")
        if (self.use_sun or self.use_srp) and self.sun_position is None:
            raise ValueError("use_sun / use_srp need sun_position")
        s = slice(0, self.n_max + 1)
        self._cbar = self.field.cbar[s, s]
        self._sbar = self.field.sbar[s, s]

    # -- construction from SPICE -----------------------------------------------------------
    @classmethod
    def from_spice(cls, et0: float, et1: float, n_max: int = 20, field: _grav.GravityField | None = None,
                   kernel_set: str = "de440", **kwargs) -> "ForceModel":
        """Model with the lunar rotation and the Earth/Sun positions tabulated from SPICE.

        Tables cover ``[et0, et1]`` (plus padding). ``field`` defaults to
        ``GravityField.load(max(n_max, 1))``. Extra keyword arguments go to the constructor.
        """
        if field is None:
            field = _grav.GravityField.load(max(n_max, 1))
        rot = _frames.RotationTable.build("J2000", "MOON_PA", et0, et1, kernel_set=kernel_set)
        earth = _eph.EphemerisTable.build(399, et0, et1, kernel_set=kernel_set)
        sun = _eph.EphemerisTable.build(10, et0, et1, kernel_set=kernel_set)
        return cls(field=field, rotation=rot, earth_position=earth, sun_position=sun, n_max=n_max, **kwargs)

    # -- parameter handling ----------------------------------------------------------------
    def _gravity_arrays(self, params):
        """Coefficient arrays with the C_n_m / S_n_m offsets in ``params`` applied."""
        if not params:
            return self._cbar, self._sbar
        cb = sb = None
        for key, val in params.items():
            if key[:2] in ("C_", "S_"):
                _, n, m = key.split("_")
                n, m = int(n), int(m)
                if n > self.n_max:
                    raise ValueError(f"parameter {key} has degree above the model degree {self.n_max}")
                if key[0] == "C":
                    cb = self._cbar.copy() if cb is None else cb
                    cb[n, m] += val
                else:
                    sb = self._sbar.copy() if sb is None else sb
                    sb[n, m] += val
        return (self._cbar if cb is None else cb), (self._sbar if sb is None else sb)

    @staticmethod
    def _vec(params, prefix: str):
        if not params:
            return None
        v = [params.get(f"{prefix}_{a}", 0.0) for a in _AXES]
        return np.array(v) if any(v) else None

    # -- core evaluation -------------------------------------------------------------------
    def evaluate(self, et: float, x, params: Mapping[str, float] | None = None,
                 which: Sequence[Parameter] = (), gradient: bool = True):
        """Acceleration, gradient and parameter partials in one pass.

        Returns ``(a, G, B)``: a [km/s^2] shape (3,); G = d a / d r [1/s^2] (3, 3) or None if
        ``gradient`` is False; B = d a / d p for the parameters in ``which``, shape (3, len(which)).
        """
        x = np.asarray(x, dtype=float)
        r = x[:3]
        which = list(which)
        eta = params.get("srp_scale", 1.0) if params else 1.0
        theta = self._vec(params, "pa_rot")
        d_earth = self._vec(params, "earth_off")
        d_sun = self._vec(params, "sun_off")
        d_gm = params.get("gm_moon", 0.0) if params else 0.0
        gm = self.gm_moon + d_gm
        need_g = gradient or any(p.kind == "pa_rotation" for p in which)
        B = np.zeros((3, len(which)))

        # gravity
        Rm = np.asarray(self.rotation(et))
        r_pa0 = Rm @ r
        if theta is None:
            Q = None
            r_pa = r_pa0
        else:
            Q = np.eye(3) - np.array([[0.0, -theta[2], theta[1]], [theta[2], 0.0, -theta[0]],
                                      [-theta[1], theta[0], 0.0]])
            r_pa = Q @ r_pa0
        cb, sb = self._gravity_arrays(params)
        if need_g:
            a_pa, G_pa = _grav.harmonic_acceleration(r_pa, cb, sb, gm, self.field.r_ref, self.n_max,
                                                     gradient=True)
        else:
            a_pa = _grav.harmonic_acceleration(r_pa, cb, sb, gm, self.field.r_ref, self.n_max)
            G_pa = None
        QT = np.eye(3) if Q is None else Q.T
        a_grav = Rm.T @ (QT @ a_pa)
        a = a_grav.copy()
        G = None
        if gradient:
            G = Rm.T @ (QT @ G_pa @ (Q if Q is not None else np.eye(3)) @ Rm)

        # third bodies and SRP
        rb_earth = rb_sun = None
        if self.use_earth:
            rb_earth = np.asarray(self.earth_position(et), dtype=float)
            if d_earth is not None:
                rb_earth = rb_earth + d_earth
            if gradient:
                ae, Ge = third_body(r, rb_earth, self.gm_earth, gradient=True)
                G += Ge
            else:
                ae = third_body(r, rb_earth, self.gm_earth)
            a += ae
        if self.use_sun or self.use_srp:
            rb_sun = np.asarray(self.sun_position(et), dtype=float)
            if d_sun is not None:
                rb_sun = rb_sun + d_sun
        if self.use_sun:
            if gradient:
                asn, Gs = third_body(r, rb_sun, self.gm_sun, gradient=True)
                G += Gs
            else:
                asn = third_body(r, rb_sun, self.gm_sun)
            a += asn
        nu = 1.0
        a_srp1 = G_srp1 = None
        if self.use_srp:
            nu = self._illumination(et, r, rb_sun, rb_earth)
            if gradient or any(p.kind in ("sun_offset",) for p in which):
                a_srp1, G_srp1 = srp_cannonball(r, rb_sun, self.cr, self.area_to_mass, nu, gradient=True)
            else:
                a_srp1 = srp_cannonball(r, rb_sun, self.cr, self.area_to_mass, nu)
            a += eta * a_srp1
            if gradient:
                G += eta * G_srp1

        # partials
        grav_params = [(j, p) for j, p in enumerate(which) if p.kind in ("gravity_C", "gravity_S")]
        if grav_params:
            for p in (p for _, p in grav_params):
                if p.n > self.n_max:
                    raise ValueError(f"parameter {p.name} has degree above the model degree {self.n_max}")
            part = _grav.coefficient_partials(
                r_pa, [(p.kind[-1], p.n, p.m) for _, p in grav_params], gm, self.field.r_ref)
            part = Rm.T @ (QT @ part)
            for col, (j, _) in enumerate(grav_params):
                B[:, j] = part[:, col]
        for j, p in enumerate(which):
            if p.kind == "srp_scale":
                if not self.use_srp:
                    raise ValueError("srp_scale requested but use_srp is False")
                B[:, j] = a_srp1
            elif p.kind == "pa_rotation":
                E = _SKEW[p.axis]
                B[:, j] = Rm.T @ (E @ a_pa - QT @ G_pa @ (E @ r_pa0))
            elif p.kind == "earth_offset":
                if not self.use_earth:
                    raise ValueError("earth_offset requested but use_earth is False")
                B[:, j] = _third_body_dr_body(r, rb_earth, self.gm_earth)[:, p.axis]
            elif p.kind == "sun_offset":
                col = np.zeros(3)
                if self.use_sun:
                    col += _third_body_dr_body(r, rb_sun, self.gm_sun)[:, p.axis]
                if self.use_srp:
                    col += -eta * G_srp1[:, p.axis]        # d a / d r_sun = - d a / d r
                B[:, j] = col
            elif p.kind == "gm_moon":
                B[:, j] = a_grav / gm
            elif p.kind not in ("gravity_C", "gravity_S"):
                raise ValueError(f"unknown parameter kind {p.kind!r}")
        return a, G, B

    def _illumination(self, et: float, r, rb_sun, rb_earth) -> float:
        if not self.use_shadow:
            return 1.0
        nu = shadow_fraction(r, rb_sun, np.zeros(3), self.radius_moon, self.radius_sun)
        if nu == 0.0:
            return 0.0
        earth = rb_earth if rb_earth is not None else np.asarray(self.earth_position(et), dtype=float)
        return nu * shadow_fraction(r, rb_sun, earth, self.radius_earth, self.radius_sun)

    # -- public interface ------------------------------------------------------------------
    def illumination(self, et: float, r, params: Mapping[str, float] | None = None) -> float:
        """Solar-disc visible fraction nu in [0, 1] at MCI position ``r`` [km] (1 if shadow is off)."""
        if self.earth_position is None or self.sun_position is None:
            raise ValueError("needs the Earth and Sun position providers")
        rb_sun = np.asarray(self.sun_position(et), dtype=float)
        rb_earth = np.asarray(self.earth_position(et), dtype=float)
        d_sun = self._vec(params, "sun_off")
        d_earth = self._vec(params, "earth_off")
        if d_sun is not None:
            rb_sun = rb_sun + d_sun
        if d_earth is not None:
            rb_earth = rb_earth + d_earth
        return self._illumination(et, np.asarray(r, dtype=float), rb_sun, rb_earth)

    def acceleration(self, et: float, x, params: Mapping[str, float] | None = None) -> np.ndarray:
        """Acceleration [km/s^2], shape (3,), at MCI state ``x`` (6,) and time ``et``."""
        return self.evaluate(et, x, params, (), gradient=False)[0]

    def jacobian(self, et: float, x, params: Mapping[str, float] | None = None):
        """(a, d a / d r, d a / d v) = (3,), (3, 3) [1/s^2], (3, 3) zeros [1/s]."""
        a, G, _ = self.evaluate(et, x, params, (), gradient=True)
        return a, G, np.zeros((3, 3))

    def param_partials(self, et: float, x, params: Mapping[str, float] | None,
                       which: Sequence[Parameter]) -> np.ndarray:
        """d a / d p for the parameters ``which``; shape (3, len(which))."""
        return self.evaluate(et, x, params, which, gradient=False)[2]
