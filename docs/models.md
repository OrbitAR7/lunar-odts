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

Integration frame MCI (ICRF axes, Moon centre), km, km/s, `et` = TDB seconds past J2000. One class,
`forces.ForceModel`, evaluates the acceleration, its gradient and the parameter partials; the truth
model and the filter model are two configurations of it (`n_max`, switches, SRP scale), not two code
paths. The acceleration is

    a = R^T Q^T a_pa(Q R r)                    lunar gravity field, evaluated in MOON_PA
      + GM_E (d_E/|d_E|^3 - r_E/|r_E|^3)       Earth point mass, direct and indirect
      + GM_S (d_S/|d_S|^3 - r_S/|r_S|^3)       Sun point mass
      - nu eta Cr (A/m) P (AU/|d_S|)^2 dhat_S  cannonball SRP with shadow

with R the J2000 -> MOON_PA rotation (a `RotationTable`), Q = I - [theta x] the lunar
orientation error (theta = 0 nominal), d_B = r_B - r.

### Gravity

GRGM1200A (Goossens et al. 2020), fully normalised, GM = 4902.8001224453 km^3/s^2 and R = 1738.0 km
from the file header (asserted equal to `constants`). The file is `gggrx_1200a_sha.tab`; the code
reads `grgm1200a_n100.tab`, its degree-100 truncation with the rows unchanged (manifest entry with
`derived_from`; the fetch script regenerates it when missing). The truth model uses degree and order
50, the filter model 20 by default; the choice is justified below.

The production evaluation (`gravity.harmonic_acceleration`) is the Cunningham/V-W recursion of
Montenbruck and Gill (2000, section 3.2.4) in fully normalised form: the recursion for
Z_nm = V_nm + i W_nm is multiplied through by N_nm = sqrt((2 - delta_m0)(2n + 1)(n - m)!/(n + m)!),
which gives the diagonal factor sqrt((2m + 1)/(2m)) (sqrt 3 for m = 1) and the degree factors
alpha_nm = sqrt((2n + 1)(2n - 1)/((n - m)(n + m))), beta_nm = sqrt((2n + 1)(n + m - 1)(n - m - 1)/
((2n - 3)(n + m)(n - m))). Nothing large or small is formed; the normalised values are divided by N_nm
(computed from exact integers in 60-digit decimals, rounded once) only for the contraction. The
Cartesian derivatives (M&G section 3.2.5) are applied to the coefficient array through their adjoint
operators, so one 3x3 gradient needs the recursion once, to degree n + 2, and nine dot products. The
acceleration is linear in each coefficient; `coefficient_partials` returns d a / d Cbar_nm and
d a / d Sbar_nm from the same recursion.

An independent evaluation (`tests/sh_reference.py`: spherical coordinates, normalised Legendre
functions P(sin phi) by the forward-column recursion, d/dphi from the ladder relation, d^2/dphi^2 from
the Legendre equation, chain rule to Cartesian) is used only in the tests.

The GRGM1200A field is defined in the DE430 principal-axis frame; it is applied in the DE440 MOON_PA
frame. Bound on the error of that choice, from rotating the degree-2 field by the largest DE440 vs
DE421 MOON_PA angle (1.0254e-6 rad, measured in `tests/test_frames.py`): about 2.4e-10 m/s^2 at the lowest perilune. The actual DE430 vs DE440 PA difference was not measured (no DE430 kernel).

### Third bodies

Earth (399) and Sun (10), geometric positions from DE440 relative to the Moon (`EphemerisTable`:
`spkezr(..., 'NONE', 'MOON')` on a 1800 s grid, cubic Hermite, error below 1 cm). GM from
`constants` (DE440). The acceleration uses Battin's form a = -(GM/|d|^3)(r + f(q) r_B) with
q = r.(r - 2 r_B)/(r_B.r_B) and f(q) = (1 + q)^(3/2) - 1 written without cancellation (Battin 1999,
section 8.4). Instantaneous geometry (no light time), an assumption. The other planets are
neglected (see below).

### Solar radiation pressure and shadow

Cannonball: a = -nu eta Cr (A/m) P (AU/|d_S|)^2 dhat_S, P = 4.56e-6 N/m^2 at 1 AU (M&G 2000, section
3.4), AU = 149597870.7 km (IAU 2012 B2); N/m^2 * m^2/kg = m/s^2 and a factor 1/1000 gives km/s^2.
**Assumptions, not mission values:** Cr = 1.3, A/m = 0.02 m^2/kg (magnitude 1.19e-10 km/s^2, about
1.2e-7 m/s^2); eta = 1 in the truth model and estimated in the filter model. No albedo, thermal or
lunar infrared radiation pressure, no attitude model.

Shadow: the conical (umbra, penumbra, annular) model of M&G section 3.4.2 for the Moon (1737.4 km, the
IAU mean radius) and the Earth (equatorial 6378.1363 km, as in M&G) with a solar radius of 695700 km
(IAU 2015 B3). nu is the product of the two visible fractions. The variational equations use
d nu / d r = 0. Its size is measured in `tests/test_propagate.py`: across a penumbra crossing the
STM column errors against finite differences rise from about 1e-8 to about 1e-5 to 2e-5 relative.

### Parameters and sensitivities

Each `forces.Parameter` has an analytic d a / d p (`ForceModel.param_partials`):

| Name | Meaning | Nominal | Partial |
|---|---|---|---|
| `srp_scale` | eta | 1 | a_srp / eta |
| `C_n_m`, `S_n_m` | additive offset to Cbar_nm, Sbar_nm | 0 | `coefficient_partials`, rotated to MCI |
| `pa_rot_x/y/z` | theta, small-angle orientation error of MOON_PA | 0 | R^T [E_k a_pa - Q^T G_pa E_k (R r)] |
| `earth_off_x/y/z`, `sun_off_x/y/z` | constant offset [km] added to the body's MCI position | 0 | d a_B / d r_B (plus -d a_srp/d r for the Sun) |
| `gm_moon` | additive offset to the lunar GM | 0 | a_grav / GM |

The orientation error is Q = I - [theta x], first order in theta (non-orthogonal by theta^2, about 1e-12
for 1 microradian); the partial is the exact derivative of that function, so it holds for any theta. It
represents an error in the lunar orientation (DE421 vs DE440 is the proxy used later). The field is
evaluated at Q R r, so a positive theta rotates the true principal axes by +theta relative to the
nominal ones.

### Variational equations and integration

x' = (v, a), Phi' = A Phi, S' = A S + B with A = [[0, I], [G, 0]], G = d a / d r, B = [0; d a / d p]
(d a / d v = 0). DOP853 (scipy) on the augmented vector with integration variable tau = et - et0.
Default rtol 1e-12; absolute tolerances 1e-12 km (position), 1e-15 km/s (velocity), atol_x_i / scale_j
for the STM columns (1 km, 1 m/s) and atol_x_i / `Parameter.scale` for the sensitivities (scales in the
docstring). Failure raises `RuntimeError`.

### Reference orbits

S-ELFO (24 h, i = 55 deg to the Earth-Moon plane, frozen e = 0.672 from e^2 + (5/3) cos^2 i = 1, omega = 90 deg) and CLFO (12 h,
circular, i = 39.2 deg) from `lunarnav.constellation` (lunar-gnss-sim, pinned), six satellites in three
planes each, converted with `lunarnav.propagate.elements_to_mci(el, jd0, "orbit_plane")`. lunarnav takes
a Julian date labelled TDB (its code treats it as TT; the 1.7 ms difference is immaterial for the slowly
varying reference plane): jd0 = 2451545 + et0/86400. Default et0 = 2026-03-01 00:00 TDB.

### Neglected dynamics, with sizes (at the lowest S-ELFO perilune, 2848 km, unless stated)

| Term | Size | Note |
|---|---|---|
| Lunar solid tide (k2 = 0.024133) from the Earth | 5.0e-8 m/s^2 at the lowest perilune passage (day 9), at most 1.05e-7 for the worst geometry (3 k2 GM_E R^5/(d^3 r^4)) | comparable to the SRP (1.2e-7); about the RMS of gravity degree 15 (4.2e-8); the largest neglected term |
| Albedo, thermal and lunar IR radiation pressure | order 1e-9 m/s^2 (rough estimate, not computed) | depends on the surface model |
| Post-Newtonian acceleration (Schwarzschild-like) | 4e-11 m/s^2 | GM/r^2 (4GM/(r c^2) + v^2/c^2) |
| Planets (Jupiter, Venus, Mercury, Saturn, Mars) | at most 2e-12 m/s^2 (Jupiter), 1e-11 at apolune | tidal 2 GM r/d^3, DE440 positions |
| Gravity beyond degree 50 | below 1.1e-15 m/s^2 (RMS of degree 50) | the truncation of the truth model |
| DE430 vs DE440 PA frame of GRGM1200A | 2.4e-10 m/s^2 | bound from the DE421 vs DE440 angle, degree-2 field rotated about the worst axis |
| Light time and aberration of the third-body positions | not computed | instantaneous geometry |

### Degree spectrum and the choice of N_truth and N_filter

`gravity.degree_spectrum` gives the RMS over the sphere of the acceleration of each degree,
a_n = (GM/r^2)(R/r)^n sqrt((n+1)(2n+1)) sigma_n with sigma_n^2 = sum_m (Cbar_nm^2 + Sbar_nm^2). At
the lowest osculating perilune of the six S-ELFO satellites over 14 days (2847.8 km, satellite 1, day
8.95; the design's perilune falls from 3193 km to 2848 km as the orbits evolve) the central term is
0.605 m/s^2 and the RMS per degree is

| n | 2 | 5 | 10 | 15 | 20 | 25 | 28 | 30 | 37 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a_n [m/s^2] | 8.5e-5 | 4.9e-6 | 6.2e-7 | 4.2e-8 | 3.1e-9 | 3.4e-10 | 7.5e-11 | 2.1e-11 | 8.5e-13 | 1.6e-13 | 1.1e-15 |

The RMS falls below 1e-10 m/s^2 at degree 28 and below 1e-12 m/s^2 at degree 37. The combined RMS of
the omitted degrees is 3.2e-9 m/s^2 for N = 20, 2.3e-10 for N = 25, 1.9e-11 for N = 30 and 9e-16 for the
truncation of the truth model at N = 50 (degrees 51 to 100). N_truth = 50 is therefore generous: 40
would already be at 1e-13; it is kept because the cost is small (a 14-day truth propagation takes
about 10 s) and the omission is then far below every other neglected term. N_filter = 20 omits
3.2e-9 m/s^2 at the lowest perilune, which the estimator has to treat as a consider group (degrees
21 to 50) and not as a model error to ignore. The prior of that group must come from the size of the
coefficients themselves (their degree variances), not from the formal uncertainties in the file: for
degrees 21 to 50 those are 3e-7 of the coefficients' own RMS, and the commission error of the whole
field to degree 50 is 9.2e-12 m/s^2 at this radius, so the error of the filter model is omission, not commission.
N_filter = 30 would reduce the omission to 2e-11 m/s^2.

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
