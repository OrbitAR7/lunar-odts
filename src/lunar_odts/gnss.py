"""GPS constellation, transmit antenna, link budget, visibility and pseudorange noise at lunar distance.

Frames and units: km, s, rad, dB. ``et`` = TDB seconds past J2000. Positions of the GPS satellites
are J2000 axes about the Earth's centre (add the Earth's MCI position for MCI). Instantaneous
geometry: no light time, no aberration, no troposphere or ionosphere.

Constellation
-------------
The 24-slot baseline of the GPS SPS Performance Standard, 5th edition (April 2020), section 3.2,
Table 3.2-1: RAAN and argument of latitude of each slot at the epoch 23:59:43 UTC, 31 December 2016,
referenced to FK5/J2000, with e = 0, i = 55 deg and a = 26 559.8 km (Table 3.2-3). The slots are
moved to the reference epoch with the standard's own recipe (appendix A.2.4): RAAN regression
-0.0402 deg/day and, for the repeating ground track, M_t = M_0 + 2 (RAAN_0 - RAAN_t) +
2 (theta_G,t - theta_G,0) with the Greenwich hour angle advancing at 360.98564736629 deg/day (the
sidereal rate; the standard's appendix computes the same difference from the hour angle). Applied to
Table A.2-3 this recipe reproduces the standard's own Table A.2-5 (1 Jan 2018) to 0.009 deg (test).
Then each satellite moves on a two-body circular orbit with the RAAN held fixed (assumption: an
idealised constellation; its error enters as the consider parameters ``gps_<slot>_x/y/z``, ``_clk``).

Transmit antenna and link budget
--------------------------------
L1 C/A, Block IIR-M improved antenna panel, azimuth-averaged gain versus off-boresight angle
(:data:`TX_PATTERN_DEG_DBI`), see its comment for the source and what was read. Transmit power
14.3 dBW (Donaldson, Parker, Moreau et al., Table 2; the nominal value chosen together with the
reconstructed gain patterns). Link budget (dB):

    C/N0 = P_tx + G_tx(theta) - L_fs(d) + G_rx(theta_rx) - L_sys - shortfall - 10 log10(k T_sys),
    L_fs = 20 log10(4 pi d / lambda).

Receiver defaults (assumptions, configurable): an Earth-pointing 14 dBi antenna with the
roll-off G(theta) = 14 - 12 (theta / 40 deg)^2 dB (3 dB at 20 deg; a parabola, the usual
approximation of a beam), T_sys = 290 K, L_sys = 2 dB, threshold 15 dB-Hz, shortfall 0 dB.

Pseudorange noise
-----------------
Delay-lock-loop thermal noise of a non-coherent early-minus-late power discriminator for BPSK with
infinite front-end bandwidth,

    sigma_chips^2 = (B_L d / (2 C/N0)) (1 + 2 / ((2 - d) T C/N0)),

with C/N0 in Hz (linear), B_L the loop bandwidth, d the early-late spacing in chips, T the
predetection integration time (Kaplan and Hegarty 2017, chapter on code tracking; Betz and
Kolodziejski 2009, Part II, the non-coherent discriminator; the equation number was not verified). The first factor alone is the coherent
(known-phase) discriminator. The integration time T enters only the non-coherent form.
Chip length c / 1.023 MHz = 293.05 m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import constants as K
from . import visibility as vis

__all__ = [
    "GPS_SLOTS", "GPS_TABLE_EPOCH_ET", "GPS_A_KM", "GpsConstellation", "TX_PATTERN_DEG_DBI",
    "tx_gain_dbi", "ReceiverAntenna", "link_budget", "GpsVisibility", "gps_visibility",
    "dll_sigma_chips", "pseudorange_sigma_m", "free_space_loss_db", "MAIN_LOBE_EDGE_RAD",
    "L1_FREQ_HZ", "K_BOLTZMANN", "CHIP_M",
]

L1_FREQ_HZ = 1575.42e6                 # [Hz] GPS L1 carrier (IS-GPS-200)
K_BOLTZMANN = 1.380649e-23             # [J/K] exact (SI)
CHIP_M = K.C_KM_S * 1e3 / 1.023e6      # [m] L1 C/A chip length, 293.05 m
GPS_A_KM = 26559.8                     # [km] SPS PS 5th ed. Table 3.2-3
_INC_RAD = math.radians(55.0)
_RAAN_RATE_DEG_DAY = -0.0402           # [deg/day] SPS PS Table 3.2-3 and appendix A.2.4
_THETA_G_RATE_DEG_DAY = 360.98564736629  # [deg/day] sidereal rotation of the Earth (IERS)
# 23:59:43 UTC 2016-12-31 in TDB seconds past J2000 (SPICE str2et on that UTC string; the test checks
# it). Elapsed time to later epochs is taken as the ET difference (the Earth rotates in physical
# time; ET - UT1 drifts by a few seconds over nine years, about 0.04 deg of argument of latitude).
GPS_TABLE_EPOCH_ET = 536500851.1839298
MAIN_LOBE_EDGE_RAD = math.radians(23.5)

# SPS Performance Standard, 5th edition, April 2020, Table 3.2-1 (RAAN, argument of latitude), deg,
# epoch 23:59:43 UTC 31 December 2016, FK5/J2000, GPS slot IDs arbitrary.
GPS_SLOTS = {
    "A1": (288.85, 239.54), "A2": (288.85, 133.20), "A3": (288.85, 343.09), "A4": (288.85, 13.22),
    "B1": (348.85, 52.37), "B2": (348.85, 144.75), "B3": (348.85, 281.39), "B4": (348.85, 175.79),
    "C1": (48.85, 83.29), "C2": (48.85, 343.21), "C3": (48.85, 311.08), "C4": (48.85, 212.97),
    "D1": (108.85, 106.64), "D2": (108.85, 236.86), "D3": (108.85, 6.57), "D4": (108.85, 138.77),
    "E1": (168.85, 168.46), "E2": (168.85, 274.01), "E3": (168.85, 37.48), "E4": (168.85, 305.10),
    "F1": (228.85, 210.30), "F2": (228.85, 316.64), "F3": (228.85, 76.62), "F4": (228.85, 106.76),
}


@dataclass(frozen=True)
class GpsConstellation:
    """Two-body circular GPS constellation in J2000 axes about the Earth's centre.

    Attributes
    ----------
    names : tuple of str
        Slot IDs (A1 ... F4).
    raan, u0 : ndarray (24,)
        RAAN [rad] (fixed) and argument of latitude [rad] at ``et_ref``.
    a_km, inc_rad : float
    n_rad_s : float
        Mean motion sqrt(GM_Earth / a^3) [rad/s].
    et_ref : float
        Epoch of ``u0`` [s past J2000 TDB].
    """

    names: tuple
    raan: np.ndarray
    u0: np.ndarray
    a_km: float
    inc_rad: float
    n_rad_s: float
    et_ref: float

    @classmethod
    def nominal(cls, et_ref: float, a_km: float = GPS_A_KM, gm_earth: float = K.GM_EARTH) -> "GpsConstellation":
        """Table 3.2-1 slots moved to ``et_ref`` as described in the module docstring.

        The absolute phase at ``et_ref`` is an assumption of idealisation: the real satellites
        drift from their slots by launch dispersion and perturbations (standard, section 3.2).
        """
        dt_days = (et_ref - GPS_TABLE_EPOCH_ET) / K.SECONDS_PER_DAY
        names = tuple(GPS_SLOTS)
        raan0 = np.array([GPS_SLOTS[k][0] for k in names])
        m0 = np.array([GPS_SLOTS[k][1] for k in names])
        raan_t = np.mod(raan0 + _RAAN_RATE_DEG_DAY * dt_days, 360.0)
        m_t = np.mod(m0 + 2.0 * (raan0 - raan_t) + 2.0 * _THETA_G_RATE_DEG_DAY * dt_days, 360.0)
        return cls(names, np.radians(raan_t), np.radians(m_t), a_km, _INC_RAD,
                   math.sqrt(gm_earth / a_km**3), float(et_ref))

    def state(self, et):
        """Position [km] and velocity [km/s] about the Earth's centre, J2000 axes.

        Returns arrays of shape (n, 24, 3) for ``et`` of shape (n,).
        """
        et = np.atleast_1d(np.asarray(et, dtype=float))
        u = self.u0[None, :] + self.n_rad_s * (et - self.et_ref)[:, None]
        cu, su = np.cos(u), np.sin(u)
        co, so = np.cos(self.raan)[None, :], np.sin(self.raan)[None, :]
        ci, si = math.cos(self.inc_rad), math.sin(self.inc_rad)
        a, n = self.a_km, self.n_rad_s
        # perifocal (cos u, sin u, 0) rotated by R3(-raan) R1(-i)
        x = a * (cu * co - su * ci * so)
        y = a * (cu * so + su * ci * co)
        z = a * (su * si)
        vx = a * n * (-su * co - cu * ci * so)
        vy = a * n * (-su * so + cu * ci * co)
        vz = a * n * (cu * si)
        return np.stack([x, y, z], axis=-1), np.stack([vx, vy, vz], axis=-1)


# ---------------------------------------------------------------------------------------------
# Transmit antenna
# ---------------------------------------------------------------------------------------------
# Azimuth-averaged L1 gain [dBi] of the GPS Block IIR-M ("improved") antenna panel versus angle
# off the boresight [deg]. NOT a digitised table: the published patterns are plots. Sources:
#  * main lobe, 0 to 23.5 deg: Marquis (Lockheed Martin 2014), "The GPS Block IIR/IIR-M Antenna
#    Panel Pattern", slide 24 (average IIR-M L1 directivity, flat near 14.5 dB at 0 deg, peaks of
#    16.2 dB at about 12 deg) and slide 25 (improved panel: +16 dB at the edge of the Earth, 13.8
#    deg; +9 to +5 dB from there to 20 deg; +2 to -4 dB to 23 deg), converted to gain with the L1
#    gain correction factor of the improved panel, 1.3 dB (slide 16, range 1.2 to 1.4). Read by eye
#    from the plot, +-1 dB.
#  * 16 deg and beyond: Donaldson (NASA Goddard thesis, NTRS 20200000375, the GPS ACE antenna
#    pattern work behind Donaldson et al., NAVIGATION 2020), Fig. 15(b), block-average
#    reconstructed IIR-M gain in twelve azimuth cuts; the values here are the average over the
#    cuts estimated by eye (+-3 dB, side lobes deviate by more than that between azimuths).
# Beyond 90 deg the pattern is not modelled and the gain is -inf (no signal).
TX_PATTERN_DEG_DBI = (
    (0.0, 13.2), (3.0, 13.3), (6.0, 13.6), (9.0, 14.4), (12.0, 14.9), (13.8, 14.8), (16.0, 12.5),
    (18.0, 9.5), (20.0, 5.7), (22.0, 1.5), (23.5, -2.5), (25.0, -8.0), (27.0, -8.0), (30.0, -6.0),
    (35.0, -5.0), (40.0, -6.0), (45.0, -7.0), (50.0, -8.0), (55.0, -7.5), (60.0, -9.0),
    (65.0, -9.5), (70.0, -12.0), (75.0, -15.0), (80.0, -16.0), (85.0, -17.0), (90.0, -17.0),
)
TX_POWER_DBW = 14.3        # Donaldson et al., Table 2, Block IIR-M transmit power
_TX_ANGLES = np.array([a for a, _ in TX_PATTERN_DEG_DBI])
_TX_GAINS = np.array([g for _, g in TX_PATTERN_DEG_DBI])


def tx_gain_dbi(theta_rad):
    """Transmit gain [dBi] at off-boresight angle ``theta_rad`` (piecewise linear in degrees;
    -inf beyond 90 deg)."""
    th = np.degrees(np.asarray(theta_rad, dtype=float))
    g = np.interp(th, _TX_ANGLES, _TX_GAINS)
    return np.where(th > _TX_ANGLES[-1], -np.inf, g)


@dataclass(frozen=True)
class ReceiverAntenna:
    """Parabolic roll-off antenna, G(theta) = peak - 12 (theta / hpbw)^2 dB (3 dB at hpbw/2)."""

    peak_dbi: float = 14.0
    hpbw_rad: float = math.radians(40.0)

    def gain_dbi(self, theta_rad):
        return self.peak_dbi - 12.0 * (np.asarray(theta_rad, dtype=float) / self.hpbw_rad) ** 2


def free_space_loss_db(d_km, freq_hz: float = L1_FREQ_HZ):
    """L_fs = 20 log10(4 pi d / lambda) [dB], d in km."""
    lam = K.C_KM_S * 1e3 / freq_hz
    return 20.0 * np.log10(4.0 * math.pi * np.asarray(d_km, dtype=float) * 1e3 / lam)


def link_budget(d_km, theta_tx_rad, theta_rx_rad=0.0, *, p_tx_dbw: float = TX_POWER_DBW,
                rx_antenna: ReceiverAntenna | None = None, rx_gain_dbi=None, l_sys_db: float = 2.0,
                t_sys_k: float = 290.0, shortfall_db: float = 0.0, freq_hz: float = L1_FREQ_HZ) -> dict:
    """C/N0 and every term of the budget (dB arithmetic); arrays broadcast.

    Parameters
    ----------
    d_km : range [km]; theta_tx_rad : off-boresight angle at the transmitter [rad];
    theta_rx_rad : off-boresight angle at the receiver [rad] (with ``rx_antenna``).
    rx_gain_dbi : if given, the receive gain [dBi] directly (overrides the antenna model).
    shortfall_db : extra loss for an observed deficit against prediction (0 nominal).

    Returns
    -------
    dict with ``p_tx_dbw, g_tx_dbi, l_fs_db, g_rx_dbi, l_sys_db, shortfall_db, kt_dbw_hz,
    p_rx_dbw`` (received power before system losses are subtracted: P + Gt - Lfs + Gr - Lsys -
    shortfall) and ``cn0_dbhz`` = p_rx_dbw - kt_dbw_hz, with kT in dBW/Hz = 10 log10(k T_sys).
    """
    g_tx = tx_gain_dbi(theta_tx_rad)
    if rx_gain_dbi is None:
        ant = rx_antenna if rx_antenna is not None else ReceiverAntenna()
        g_rx = ant.gain_dbi(theta_rx_rad)
    else:
        g_rx = np.asarray(rx_gain_dbi, dtype=float)
    l_fs = free_space_loss_db(d_km, freq_hz)
    kt = 10.0 * math.log10(K_BOLTZMANN * t_sys_k)
    p_rx = p_tx_dbw + g_tx - l_fs + g_rx - l_sys_db - shortfall_db
    return {"p_tx_dbw": p_tx_dbw, "g_tx_dbi": g_tx, "l_fs_db": l_fs, "g_rx_dbi": g_rx, "l_sys_db": l_sys_db,
            "shortfall_db": shortfall_db, "kt_dbw_hz": kt, "p_rx_dbw": p_rx, "cn0_dbhz": p_rx - kt}


# ---------------------------------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GpsVisibility:
    """Visibility of GPS satellites from lunar satellites at one or many epochs.

    Arrays have the shape of the leading axes of the inputs; ``visible`` is clear of the Earth and
    the Moon and above the C/N0 threshold; ``geometric`` is clear only.
    """

    visible: np.ndarray
    geometric: np.ndarray
    cn0_dbhz: np.ndarray
    theta_tx_rad: np.ndarray
    theta_rx_rad: np.ndarray
    range_km: np.ndarray
    main_lobe: np.ndarray


def gps_visibility(r_sat, r_gps, r_earth, *, earth_margin_km: float = 100.0,
                   moon_radius_km: float = K.MOON_MEAN_RADIUS_KM, earth_radius_km: float = K.EARTH_EQUATORIAL_RADIUS_KM,
                   threshold_dbhz: float = 15.0, **budget) -> GpsVisibility:
    """Visibility of GPS satellites at MCI positions ``r_gps`` from lunar satellites at ``r_sat``.

    Parameters
    ----------
    r_sat, r_gps : (..., 3) MCI positions [km], broadcastable; r_earth : (..., 3) Earth centre in MCI.
    earth_margin_km : grazing-altitude mask: the Earth ball has radius R_E + margin (assumption 100 km).
    threshold_dbhz : tracking threshold on C/N0 (assumption 15 dB-Hz).
    budget : keyword arguments of :func:`link_budget` (``shortfall_db``, ``l_sys_db``, ...).

    The transmit boresight is nadir (towards the Earth's centre, from the GPS satellite); the
    receiver boresight points at the Earth's centre. The segment must be clear of the Earth ball
    and of the Moon (``moon_radius_km``, the ball at the origin).
    """
    r_sat = np.asarray(r_sat, dtype=float)
    r_gps = np.asarray(r_gps, dtype=float)
    r_earth = np.asarray(r_earth, dtype=float)
    r_sat, r_gps, r_earth = np.broadcast_arrays(r_sat, r_gps, r_earth)
    clear_e = vis.segment_clear(r_sat, r_gps, r_earth, earth_radius_km + earth_margin_km)
    clear_m = vis.segment_clear(r_sat, r_gps, np.zeros(3), moon_radius_km)
    geo = np.asarray(clear_e & clear_m)
    d = np.linalg.norm(r_gps - r_sat, axis=-1)
    th_tx = vis.off_boresight(r_gps, r_earth - r_gps, r_sat)
    th_rx = vis.off_boresight(r_sat, r_earth - r_sat, r_gps)
    cn0 = link_budget(d, th_tx, th_rx, **budget)["cn0_dbhz"]
    return GpsVisibility(geo & (cn0 >= threshold_dbhz), geo, cn0, th_tx, th_rx, d, th_tx <= MAIN_LOBE_EDGE_RAD)


# ---------------------------------------------------------------------------------------------
# Pseudorange noise
# ---------------------------------------------------------------------------------------------
def dll_sigma_chips(cn0_dbhz, b_l_hz: float = 0.25, d_chips: float = 0.5, t_s: float = 0.02,
                    coherent: bool = False):
    """DLL thermal-noise standard deviation [chips], see the module docstring.

    sigma^2 = B_L d / (2 C/N0) [1 + 2 / ((2 - d) T C/N0)] (non-coherent); without the bracket if
    ``coherent``. Defaults B_L = 0.25 Hz, d = 0.5 chip, T = 20 ms (assumptions).
    """
    cn0 = 10.0 ** (np.asarray(cn0_dbhz, dtype=float) / 10.0)
    var = b_l_hz * d_chips / (2.0 * cn0)
    if not coherent:
        var = var * (1.0 + 2.0 / ((2.0 - d_chips) * t_s * cn0))
    return np.sqrt(var)


def pseudorange_sigma_m(cn0_dbhz, **kwargs):
    """Pseudorange standard deviation [m] = chip length (293.05 m) times :func:`dll_sigma_chips`."""
    return CHIP_M * dll_sigma_chips(cn0_dbhz, **kwargs)
