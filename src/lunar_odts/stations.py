"""Ground stations: Earth (DSN 34 m antennas) and lunar surface, positions and velocities in MCI.

Frames and units: km, km/s, s; ``et`` = TDB seconds past J2000; MCI = ICRF (J2000) axes centred
on the Moon. Instantaneous geometry: the station state at the measurement epoch is used, with no
light time. Rotations come from :class:`lunar_odts.frames.RotationTable` objects (J2000 -> ITRF93
for the Earth, J2000 -> MOON_PA for the Moon); the Earth's position and velocity relative to the
Moon from an :class:`lunar_odts.ephemeris.EphemerisTable`.

Earth station: r_mci = r_earth(et) + d_earth + R^T Q^T (r_itrf + delta), with R the J2000 -> ITRF93
rotation, Q = I - [eps x] the EOP error (parameters ``eop_rot_*``), delta the station offset
(``stn_<name>_*``, ITRF93 axes), d_earth the Earth offset (``earth_off_*``). The velocity is
v_earth + (dR/dt)^T Q^T (r_itrf + delta) with the rate of the rotation table.

Lunar station: r_mci = R^T Q^T M^T (r_me + delta), R the J2000 -> MOON_PA rotation, M the constant
PA -> ME rotation, Q = I - [theta x] the orientation error (``pa_rot_*``, the same parameter as in
the gravity field), delta the offset in the MOON_ME frame. Velocity (dR/dt)^T Q^T M^T (r_me + delta).

All partials are exact derivatives of these expressions (Q is linear in the angles).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from . import constants as K
from . import visibility as vis

__all__ = ["EarthStation", "LunarStation", "DSN_34M", "default_earth_stations", "default_lunar_stations",
           "DSN_EPOCH_ET", "EARTH_MASK_DEFAULT_RAD", "LUNAR_MASK_DEFAULT_RAD"]

_AXES = "xyz"
_YEAR_S = 365.25 * K.SECONDS_PER_DAY

# DSN coordinate epoch 2003.0, taken as 2003-01-01 00:00 TDB as in NAIF's earthstns_itrf93 kernel:
# 1096 days after 2000-01-01 00:00, less half a day to the J2000 epoch (noon).
DSN_EPOCH_ET = 1096.0 * K.SECONDS_PER_DAY - 43200.0

EARTH_MASK_DEFAULT_RAD = math.radians(10.0)    # assumption
LUNAR_MASK_DEFAULT_RAD = math.radians(5.0)     # assumption

# ITRF93 coordinates [m] at epoch 2003.0 of 34 m beam-waveguide antennas, DSN document 810-005,
# module 301 "Coverage and Geometry", Rev. P (22 May 2026), Table 2, read through the comment
# area of NAIF's earthstns_itrf93_260814.bsp, which reproduces that table. Plate-motion
# velocities [m/yr] from the same source (Goldstone 2X, Canberra 3X/4X, Madrid 5X/6X).
DSN_34M = {
    "DSS-25": {"xyz_m": (-2355022.014, -4646953.204, 3669040.567), "vel_m_yr": (-0.0180, 0.0065, -0.0038),
               "site": "Goldstone"},
    "DSS-34": {"xyz_m": (-4461147.093, 2682439.239, -3674393.133), "vel_m_yr": (-0.0335, -0.0041, 0.0392),
               "site": "Canberra"},
    "DSS-54": {"xyz_m": (4849434.488, -360723.8999, 4114618.835), "vel_m_yr": (-0.0100, 0.0242, 0.0156),
               "site": "Madrid"},
}


def _skew(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _vec(params, prefix):
    if not params:
        return np.zeros(3)
    return np.array([params.get(f"{prefix}_{a}", 0.0) for a in _AXES])


def _bt_u(M, u):
    """M^T u for a stack M (n, 3, 3) and a fixed vector u (3,): (n, 3)."""
    return np.einsum("nji,j->ni", M, u)


@dataclass(frozen=True)
class EarthStation:
    """A ground antenna fixed to the Earth.

    Attributes
    ----------
    name : str
        e.g. ``"DSS-25"``; parameter names use it (``stn_DSS-25_x``, ``rbias_DSS-25``).
    r_itrf_km : tuple (3,)
        ITRF93 position [km] at epoch 2003.0.
    v_itrf_km_s : tuple (3,)
        Plate-motion velocity [km/s].
    mask_rad : float
        Elevation mask [rad]; default 10 deg (assumption).
    """

    name: str
    r_itrf_km: tuple
    v_itrf_km_s: tuple = (0.0, 0.0, 0.0)
    mask_rad: float = EARTH_MASK_DEFAULT_RAD

    @classmethod
    def dsn(cls, name: str, mask_rad: float = EARTH_MASK_DEFAULT_RAD) -> "EarthStation":
        """A 34 m DSN antenna from :data:`DSN_34M` (``"DSS-25"``, ``"DSS-34"``, ``"DSS-54"``)."""
        d = DSN_34M[name]
        return cls(name, tuple(x * 1e-3 for x in d["xyz_m"]), tuple(x * 1e-3 / _YEAR_S for x in d["vel_m_yr"]), mask_rad)

    def r_itrf_at(self, et) -> np.ndarray:
        """ITRF93 position [km] at ``et`` including the plate motion since 2003.0; shape (n, 3)."""
        et = np.atleast_1d(np.asarray(et, dtype=float))
        return np.asarray(self.r_itrf_km) + np.outer(et - DSN_EPOCH_ET, self.v_itrf_km_s)

    def state(self, et, earth, itrf, params: Mapping[str, float] | None = None, partials: bool = False):
        """MCI position and velocity of the station at ``et``.

        Parameters
        ----------
        et : array_like (n,)
        earth : EphemerisTable
            Earth relative to the Moon (J2000 axes).
        itrf : RotationTable
            J2000 -> ITRF93.
        params : mapping, optional
            Parameter values (``stn_<name>_x/y/z``, ``eop_rot_x/y/z``, ``earth_off_x/y/z``).
        partials : bool
            Also return ``{name: (d r, d v)}`` with (n, 3) arrays for every parameter that enters.

        Returns
        -------
        r, v : ndarray (n, 3) [km], [km/s]  (and the partials dictionary if requested)
        """
        et = np.atleast_1d(np.asarray(et, dtype=float))
        R = itrf(et)
        dR = itrf.rate(et)
        eps = _vec(params, "eop_rot")
        delta = _vec(params, f"stn_{self.name}")
        d_earth = _vec(params, "earth_off")
        p0 = self.r_itrf_at(et)                           # (n, 3), nominal, with plate motion
        p = p0 + delta
        # u_n = Q^T p_n = p_n + eps x p_n
        u = p + np.cross(eps, p)
        r = earth(et) + d_earth + np.einsum("nji,nj->ni", R, u)
        v = earth.velocity(et) + np.einsum("nji,nj->ni", dR, u)
        if not partials:
            return r, v
        out = {}
        Qt = np.eye(3) + _skew(eps)
        for k, a in enumerate(_AXES):
            ek = Qt[:, k]                                  # Q^T e_k
            out[f"stn_{self.name}_{a}"] = (_bt_u(R, ek), _bt_u(dR, ek))
            Ek_p = np.cross(np.eye(3)[k], p)               # E_k p_n
            out[f"eop_rot_{a}"] = (np.einsum("nji,nj->ni", R, Ek_p), np.einsum("nji,nj->ni", dR, Ek_p))
            z = np.zeros((len(et), 3))
            e = np.zeros((len(et), 3))
            e[:, k] = 1.0
            out[f"earth_off_{a}"] = (e, z)
        return r, v, out

    def elevation(self, et, r_sat_mci, earth, itrf) -> np.ndarray:
        """Elevation [rad] of MCI points above the station's geodetic horizon (nominal station).

        The target is rotated to ITRF93, ``R (r_sat - r_earth)``; the local vertical is the GRS80
        normal :func:`lunar_odts.visibility.ellipsoid_up`.
        """
        et = np.atleast_1d(np.asarray(et, dtype=float))
        R = itrf(et)
        tgt = np.einsum("nij,nj->ni", R, np.asarray(r_sat_mci, dtype=float) - earth(et))
        obs = self.r_itrf_at(et)
        return vis.elevation(obs, vis.ellipsoid_up(obs), tgt)


@dataclass(frozen=True)
class LunarStation:
    """A station on the lunar surface (sphere of radius ``radius_km``), MOON_ME coordinates.

    Attributes
    ----------
    name : str
    lat_deg, lon_deg : float
        Selenographic (mean-Earth/polar-axis) latitude and east longitude [deg].
    height_km : float
        Height above the sphere [km].
    radius_km : float
        Sphere radius (IAU reference radius 1737.4 km).
    mask_rad : float
        Elevation mask [rad]; default 5 deg (assumption).
    """

    name: str
    lat_deg: float
    lon_deg: float
    height_km: float = 0.0
    radius_km: float = K.MOON_MEAN_RADIUS_KM
    mask_rad: float = LUNAR_MASK_DEFAULT_RAD

    @property
    def r_me_km(self) -> np.ndarray:
        """Position [km] in MOON_ME axes."""
        la, lo = math.radians(self.lat_deg), math.radians(self.lon_deg)
        return (self.radius_km + self.height_km) * np.array(
            [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])

    def state(self, et, rot_pa, pa_to_me, params: Mapping[str, float] | None = None, partials: bool = False):
        """MCI position [km] and velocity [km/s] of the station.

        ``rot_pa`` is the J2000 -> MOON_PA :class:`RotationTable`, ``pa_to_me`` the constant 3x3
        MOON_PA -> MOON_ME matrix M. Parameters: ``stn_<name>_x/y/z`` (MOON_ME axes), ``pa_rot_x/y/z``.
        Returns ``(r, v)`` (n, 3) and, if ``partials``, ``{name: (d r, d v)}``.
        """
        et = np.atleast_1d(np.asarray(et, dtype=float))
        M = np.asarray(pa_to_me)
        R = rot_pa(et)
        dR = rot_pa.rate(et)
        theta = _vec(params, "pa_rot")
        delta = _vec(params, f"stn_{self.name}")
        r_me = self.r_me_km + delta
        r_pa = M.T @ r_me
        u = r_pa + np.cross(theta, r_pa)                  # Q^T M^T r_me
        r = _bt_u(R, u)
        v = _bt_u(dR, u)
        if not partials:
            return r, v
        out = {}
        Qt = np.eye(3) + _skew(theta)
        for k, a in enumerate(_AXES):
            ek = Qt @ (M.T[:, k])
            out[f"stn_{self.name}_{a}"] = (_bt_u(R, ek), _bt_u(dR, ek))
            Ek = np.cross(np.eye(3)[k], r_pa)
            out[f"pa_rot_{a}"] = (_bt_u(R, Ek), _bt_u(dR, Ek))
        return r, v, out

    def elevation(self, et, r_sat_mci, rot_pa, pa_to_me) -> np.ndarray:
        """Elevation [rad] of MCI points above the local horizontal (sphere), nominal station."""
        et = np.atleast_1d(np.asarray(et, dtype=float))
        M = np.asarray(pa_to_me)
        tgt = np.einsum("ij,nj->ni", M, np.einsum("nij,nj->ni", rot_pa(et), np.asarray(r_sat_mci, dtype=float)))
        obs = self.r_me_km
        return vis.elevation(obs, vis.sphere_up(obs), tgt)


def default_earth_stations(mask_rad: float = EARTH_MASK_DEFAULT_RAD) -> list[EarthStation]:
    """DSS-25 (Goldstone), DSS-34 (Canberra), DSS-54 (Madrid)."""
    return [EarthStation.dsn(n, mask_rad) for n in ("DSS-25", "DSS-34", "DSS-54")]


def default_lunar_stations(mask_rad: float = LUNAR_MASK_DEFAULT_RAD) -> list[LunarStation]:
    """One station at 89.5 deg S, 0 deg E, height 0 on the 1737.4 km sphere (an assumption: a
    south-polar ridge site), MOON_ME coordinates."""
    return [LunarStation("LSP", -89.5, 0.0, 0.0, mask_rad=mask_rad)]
