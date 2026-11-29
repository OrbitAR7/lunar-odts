"""Physical and conventional constants, each defined once.

Units: km, s, rad unless a name or comment says otherwise. GM values are in
km^3/s^2. Time-scale constants are dimensionless rates or seconds.
"""

from __future__ import annotations

__all__ = [
    "C_KM_S", "L_B", "L_G", "TDB0_S", "T0_JD_TCB", "T0_ET_LABEL_S", "SECONDS_PER_DAY",
    "GM_DE440", "GM_SUN", "GM_EARTH", "GM_MOON", "GM_EMB", "PLANET_BARYCENTRES",
    "GRGM1200A_R_REF_KM", "GRGM1200A_GM_KM3_S2", "GRGM1200A_GM_LABEL_KM3_S2",
    "MOON_MEAN_RADIUS_KM", "LTE440", "FB1990_TT_MINUS_TDB",
    "AU_KM", "SRP_PRESSURE_1AU_N_M2", "SRP_CR_DEFAULT", "SRP_AREA_TO_MASS_DEFAULT_M2_KG",
    "EARTH_EQUATORIAL_RADIUS_KM", "SUN_RADIUS_KM", "K2_MOON", "K2_MOON_SIGMA",
]

SECONDS_PER_DAY = 86400.0

# Speed of light in vacuum [km/s]. Exact (SI definition).
C_KM_S = 299792.458

# IAU 2006 Resolution B3: TDB = TCB - L_B (TCB - T0) + TDB0, TCB and TDB in seconds.
L_B = 1.550519768e-8          # [-]  IAU 2006 B3
TDB0_S = -6.55e-5             # [s]  IAU 2006 B3
T0_JD_TCB = 2443144.5003725   # [day] IAU 2006 B3 (also IAU 2000 B1.9): 1977 Jan 1 00:00:32.184 TAI

# IAU 2000 Resolution B1.9: TT = TCG - L_G (TCG - T0).
L_G = 6.969290134e-10         # [-]  IAU 2000 B1.9 (defining constant)

# T0 expressed in seconds past J2000 (JD 2451545.0), on the label scale of T0 itself.
# (2443144.5003725 - 2451545.0) * 86400 evaluated in exact decimal arithmetic:
# -8401 d * 86400 s/d + 0.5003725 d * 86400 s/d = -725846400 s + 43232.184 s.
T0_ET_LABEL_S = -725803167.816  # [s]

# DE440 GM values [km^3/s^2], from NAIF gm_de440.tpc (KPL/PCK, BVS/NAIF 12/14/22):
# https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc ; values for
# NAIF ids 1-10, 301 and 399 are the DE440 values (Park et al. 2021, AJ 161, 105).
# Ids 1, 2, 4-9 are planet-system barycentres (GM includes satellites).
GM_DE440 = {
    1: 2.2031868551400003e04,
    2: 3.2485859200000000e05,
    3: 4.0350323562548019e05,   # Earth-Moon barycentre
    4: 4.2828375815756102e04,
    5: 1.2671276409999998e08,
    6: 3.7940584841799997e07,
    7: 5.7945563999999985e06,
    8: 6.8365271005803989e06,
    9: 9.7550000000000000e02,
    10: 1.3271244004127942e11,  # Sun
    301: 4.9028001184575496e03,  # Moon
    399: 3.9860043550702266e05,  # Earth
}
GM_SUN = GM_DE440[10]
GM_EARTH = GM_DE440[399]
GM_MOON = GM_DE440[301]
GM_EMB = GM_DE440[3]
PLANET_BARYCENTRES = (1, 2, 4, 5, 6, 7, 8, 9)

# GRGM1200A (Goossens et al. 2020) file header of gggrx_1200a_sha.tab.
GRGM1200A_R_REF_KM = 1738.0                    # [km]
GRGM1200A_GM_KM3_S2 = 4902.8001224453          # [km^3/s^2] file header value (used)
GRGM1200A_GM_LABEL_KM3_S2 = 4902.80011526323   # [km^3/s^2] PDS label text; differs, not used

# IAU reference radius of the Moon for cartographic use [km] (Archinal et al. 2018, IAU WGCCRE report).
MOON_MEAN_RADIUS_KM = 1737.4

# LTE440 reference values: Lu, Yang, Xie, arXiv:2506.19213v2 (Lunar Time Ephemeris LTE440 manual).
LTE440 = {
    "dTCL_dTDB_minus_1": 6.798355238e-10,   # [-]
    "one_minus_dTCL_dTCB": 1.48253621667e-8,  # [-]
    "annual_amplitude_s": 1651.36355077e-6,   # [s]
    "annual_period_day": 365.26590909,        # [day]
    "monthly_amplitude_s": 126.30813184e-6,   # [s]
    "monthly_period_day": 29.530538,          # [day]
}

# Leading periodic term of TT - TDB, Fairhead & Bretagnon (1990), A&A 229, 240 (citation not
# verified online): amplitude [s] and angular frequency [rad per Julian millennium].
FB1990_TT_MINUS_TDB = {
    "amplitude_s": 1656.674564e-6,
    "omega_rad_per_millennium": 6283.075849991,
}

# --- solar radiation pressure and shadow ------------------------------------------------
# Astronomical unit [km], IAU 2012 Resolution B2 (exact definition, 149 597 870 700 m).
AU_KM = 149597870.7
# Solar radiation pressure at 1 AU [N/m^2]: Montenbruck & Gill (2000), "Satellite Orbits",
# section 3.4, eq. 3.74 (solar flux 1367 W/m^2 divided by c, rounded there to 4.56e-6).
SRP_PRESSURE_1AU_N_M2 = 4.56e-6
# Cannonball defaults. ASSUMPTIONS, not mission values: reflectivity coefficient and
# area-to-mass ratio of a small lunar navigation satellite.
SRP_CR_DEFAULT = 1.3                      # [-]
SRP_AREA_TO_MASS_DEFAULT_M2_KG = 0.02     # [m^2/kg]
# Earth equatorial radius [km]: 6378.1363 km, the value of the JGM-3 / EGM96 gravity field
# (Montenbruck & Gill 2000, Appendix A.3 lists R_e = 6378.1363 km; not re-verified online).
EARTH_EQUATORIAL_RADIUS_KM = 6378.1363
# Nominal solar photospheric radius [km], IAU 2015 Resolution B3 (695 700 km).
SUN_RADIUS_KM = 695700.0
# Lunar potential Love number k2 = 0.024133 +/- 0.000010: "The nominal tidal Love number is
# k2 = 0.024133 +/- 0.000010" (GRGM1200A PDS label gggrx_1200a_sha.lbl, read online; Goossens et
# al. 2020). The label does not state the tide system; the static field is tide-free (Williams et al. 2014, docs/models.md).
K2_MOON = 0.024133
K2_MOON_SIGMA = 0.000010
