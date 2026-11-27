# Models

## Frames and time

Units: km, s, rad. The time argument everywhere is `et`, TDB seconds past J2000 (SPICE ET), float64.

### Frames

| Name | Definition |
|---|---|
| J2000 | SPICE J2000, used as ICRF (the ~20 mas frame tie is not modelled) |
| MCI | ICRF axes with the origin at the Moon's centre. Rotations from J2000 apply to MCI vectors |
| MOON_PA | Lunar principal-axis frame from the lunar PCK (DE440: `moon_pa_de440_200625.bpc`) |
| MOON_ME | Mean-Earth/polar-axis frame, fixed relative to MOON_PA by the frame kernel |
| ITRF93 | Earth body-fixed frame from `earth_000101_270222_261126.bpc` |

A rotation R maps `v_to = R v_from`. Rotation tables (`frames.RotationTable`) are built from SPICE
`sxform` on a grid (1800 s for the lunar frames, 180 s for ITRF93) and evaluated by cubic Hermite
interpolation of the matrix elements followed by re-orthonormalisation (SVD polar factor and two
Newton-Schulz steps). The Hermite error is bounded by (h w)^4/384 rad for rotation rate w; measured
errors against `pxform` over 14 days are below 1e-11 rad. The derivative is the derivative of the
Hermite cubic projected onto the rotation's tangent space.

### Kernel sets

SPICE keeps one global kernel pool, and the DE421 frame kernel `moon_080317.tf` and the DE440 frame
kernel `moon_de440_250416.tf` both define MOON_PA and MOON_ME. `spice.kernel_set(name)` clears the
pool, furnishes one set, and clears it again on exit.

- `de440`: naif0012.tls, pck00011.tpc, de440s.bsp, moon_pa_de440_200625.bpc, moon_de440_250416.tf, earth_000101_270222_261126.bpc
- `de421`: naif0012.tls, pck00011.tpc, de421.bsp, moon_pa_de421_1900-2050.bpc, moon_080317.tf, earth_000101_270222_261126.bpc

Requests outside the SPK/PCK coverage raise `SpiceCoverageError`.

### PA to ME

For DE440 the MOON_ME frame is a constant rotation from MOON_PA of about 0.02886 deg
(5.0376e-4 rad), which is 875 m along the surface (comments of `moon_de440_250416.tf`; measured
875.23 m at 1737.4 km). `frames.pa_to_me` reads it from `pxform`. DE440 and DE421 MOON_ME differ
by at most 3.07e-7 rad over 2000-2040.

### Time scales

Offsets, not absolute epochs, are returned, because ET near 2026 resolves only 1.2e-7 s.

- TCB and TDB, IAU 2006 B3: TDB = TCB - L_B (TCB - T0) + TDB0, with L_B = 1.550519768e-8,
  TDB0 = -6.55e-5 s, T0 = JD 2443144.5003725. Hence TCB - TDB = L_B (TCB - T0) - TDB0, exactly.
- TDB - TT = K sin E, E = M + EB sin M, M = M0 + Mdot ET, with the constants read from the leap-second
  kernel (K = 1.657e-3 s). This is SPICE's own two-term series.
- Coordinate time of body X (Earth: TCG, Moon: TCL), as in IAU 2000 B1.3/B1.5:

      d(TCB - TCX)/dTCB = [ v_X^2/2 + U_ext(x_X) ] / c^2,    dTCB = dET / (1 - L_B)

  v_X is the barycentric velocity in ICRF axes and U_ext = sum of GM_A/|x_X - x_A| over the Sun,
  the planet barycentres 1, 2, 4-9 and the Moon (for X = Earth) or the Earth (for X = Moon). The
  integral is composite Gauss-Legendre (8 nodes, 4-day intervals); between interval ends the
  degree-7 Legendre interpolant of the integrand is integrated analytically. The 4-day against
  2-day difference is at most 7.5e-14 s over 1990-2030, which is the float64 cumulation floor.
- Integration constant: TCB - TCX = 0 at TCB = T0. For TCG this is IAU 2000 B1.5. For TCL it is
  an assumption; it only shifts TCL - TDB by a constant.
- Off the Moon's centre: TCL - TCB = -(TCB - TCL)(centre) - v_M . (x - x_M)/c^2, the analogue of the
  position term of IAU 2000 B1.5. It is about 3.4 us at 10,000 km along v_M (v_M about 30 km/s)
  and cannot be dropped.
- TT from the integrated TCG: TT = TCG - L_G (TCG - T0), L_G = 6.969290134e-10 (IAU 2000 B1.9).
  This is the validation route for the integrator.
- Inverses (TDB from TT, TDB from TCL) use fixed-point iteration (the offset's slope is below 1e-9)
  until the change is within one float64 spacing of ET, and raise if it does not converge.

Validation (tests/test_timescales.py, 1990-2030 unless stated):

- The Earth route reproduces the leading Fairhead & Bretagnon (1990) TT - TDB term, 1656.675 us,
  to 0.05 us when fitted together with the other leading arguments of that series, and its
  secular rate is 1.4e-15 (zero by the definition of TDB, to the precision of a 40-year fit).
- The mean rate dTCL/dTDB - 1 is 6.7983675e-10, within 1.3e-15 of LTE440's 6.798355238e-10
  (Lu, Yang and Xie, arXiv:2506.19213); over 1900-2100 the difference falls below 1e-15. This is
  the 58.7 us/day of the 2024 OSTP memorandum.
- The synodic-monthly term is 126.42 us against LTE440's 126.31 us.
- The annual term of TCL - TDB is 1657.0 us, equal to the Earth's within the fit's resolution, as
  it must be (both come from the Earth-Moon barycentre's heliocentric motion). LTE440 lists
  1651.36 us for its annual term. That 5.7 us difference is not explained here; it may reflect a
  different decomposition (for example time-dependent amplitudes fitted over LTE440's longer span).

Neglected: terms of order c^-4 (about 1e-16 in rate), the conversion of the DE440 TDB-scaled
velocities and GM to TCB units (about L_B x 1.5e-8 = 2e-16 in rate), the Earth's J2 and tidal
potential in U_ext (about 3e-18 in rate at the Moon), and the finite size of the Moon.

### Constants and sources

All constants are in `src/lunar_odts/constants.py`.

| Constant | Value | Source |
|---|---|---|
| c | 299792.458 km/s | SI, exact |
| L_B, TDB0, T0 | 1.550519768e-8, -6.55e-5 s, JD 2443144.5003725 | IAU 2006 Resolution B3 |
| L_G | 6.969290134e-10 | IAU 2000 B1.9 |
| GM of Sun, barycentres 1-9, Earth, Moon | DE440 values | NAIF `gm_de440.tpc` (read online) |
| GRGM1200A R_ref, GM | 1738.0 km, 4902.8001224453 km^3/s^2 | file header; the PDS label text gives 4902.80011526323 |
| Mean lunar radius | 1737.4 km | IAU WGCCRE report (Archinal et al.), unverified |
| LTE440 rates and terms | see `constants.LTE440` | Lu, Yang, Xie, arXiv:2506.19213v2 |
| Leading TT - TDB term | 1656.674564 us, 6283.075849991 rad/millennium | Fairhead and Bretagnon 1990, unverified |

## Dynamics

To be written.

## Measurements

To be written.

## Clocks

To be written.

## Estimator

To be written.

## Prediction and SISE

To be written.

## Constants

To be written.
