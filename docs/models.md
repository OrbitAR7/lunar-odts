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
| Lunar reference radius | 1737.4 km | IAU WGCCRE reference radius for cartographic use (Archinal et al. 2018) |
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
      + a_tide                                 degree-2 solid tide raised by the Earth and the Sun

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

### Lunar solid tide

The Earth (and, at 0.7 percent of its size, the Sun) raises a degree-2 tide on the Moon. It is a
frequency-independent, elastic (no lag) correction to the normalised coefficients, IERS Conventions
2010, section 6.2.1, eq. (6.6), written for the Moon:

    dCbar_2m - i dSbar_2m = (k2/5) sum_j (GM_j/GM_moon) (R/r_j)^3 Pbar_2m(sin phi_j) e^(-i m lambda_j),   m = 0, 1, 2

j = Earth, Sun, (r_j, phi_j, lambda_j) the body's position in MOON_PA (same rotation and the same orientation
error Q as the field), R = 1738.0 km, GM_moon the field GM. (R/r_j)^3 Pbar_2m e^(i m lambda_j) is the
fully normalised Zbar_2m of the field recursion at the body position, so `gravity.tide_unit_coefficients`
takes the coefficients and their derivatives with respect to the body position from the same recursion and
derivative operators as the field, with no second Legendre implementation. The tidal acceleration is the
field acceleration of these coefficients alone (central term excluded); it does not depend on the `gm_moon`
parameter. `ForceModel(use_tide=True, k2=constants.K2_MOON)`; a body contributes only if its third-body
switch is on. Truth and filter models both use it.

k2 = 0.024133 +/- 0.000010, the nominal tidal Love number of the GRGM1200A PDS label
(`gggrx_1200a_sha.lbl`, read online: "The nominal tidal Love number is k2 = 0.024133 +/- 0.000010").
For comparison, GRGM900C (Lemoine et al. 2014) gave 0.024116 +/- 0.000108.

The parameter `k2` is an additive offset to k2 with d a / d k2 = a_tide / k2 (evaluated from the unit-k2
tidal acceleration, so it is defined also at k2 = 0). The Earth and Sun offset partials gain the term
(d a_pa / d(dC, dS)) (d(dC, dS) / d r_j) rotated to MCI, computed analytically with the Z-derivative
operators; the rotation partial gains the rotation of both the evaluation point and the body direction,
which cancel to first order (the tide depends only on the relative geometry, so d a_tide / d theta is
zero up to the O(theta^2) non-orthogonality of Q; the code computes the two terms separately and
the cancellation is checked to 1e-8 of |a_tide| in the tests). G contains the tide automatically (the
coefficients do not depend on position).

**Tide system.** The static GRGM1200A C20 and C22 are tide-free: they exclude the permanent (mean) tide,
so the full eq. (6.6) applies and nothing is counted twice. Evidence:

1. Williams et al. (2014, section 3) state that the J2 and C22 of both the JPL and the GSFC spacecraft
   analysis programs correspond to the tide-removed ("tide free") part of the moment matrix, and that the
   spacecraft tide expressions [Konopliv et al. 2013; Lemoine et al. 2013] are equivalent to their
   permanent-plus-variable tide formulation proportional to k2. Their Table 4 gives both versions of the
   unnormalised coefficients of GL0660B and GRGM660PRIM: J2 tide-removed 203.21572 and 203.22040, permanent
   203.30517 and 203.31028; C22 tide-removed 22.38184 and 22.38000, permanent 22.42635 and 22.42600 (all 1e-6).
2. GRGM1200A itself (same GSFC software lineage, more data) has J2 = -sqrt(5) C̄20 = 203.2236e-6 and
   C22 = sqrt(10/24) C̄22 = 22.3814e-6: within 0.004e-6 of the tide-removed values and 0.08e-6 (J2) and
   0.045e-6 (C22) from the permanent ones, 10 to 30 times the formal sigmas of Table 4.
3. The mean of this model's tide over 27.3 days (k2 times the averaged unit coefficients, Earth and Sun) is
   dJ2 = 0.0899e-6 and dC22 = 0.0450e-6, reproducing Table 4's permanent-minus-tide-removed differences
   (0.0894 to 0.0899 and 0.0445 to 0.0460), which also checks the sign and size of the tide code.

`tests/test_tide.py` encodes points 2 and 3. The switch `tide_mean_removed=True` (with `tide_mean_window`)
remains for fields that contain the mean tide: it subtracts the average of the unit-k2 coefficients over the
window (hourly midpoint samples over 27.3 days, computed once at construction). Sizes at the lowest S-ELFO
perilune (satellite 1, 2848 km, truth arcs): full tide 5.0e-8 m/s^2, of which the mean part (a vector
difference) is 5.4e-8 m/s^2 and the time-varying part 1.9e-8 m/s^2, so using the switch with this field
would be an error of about 5e-8 m/s^2 at perilune.

Sizes along the 14-day truth arcs (60 s samples, degree 50, all six satellites of each design, `|a_tide|`):

| Design | Earth max / min [m/s^2] | Sun max / min [m/s^2] | total max / min [m/s^2] |
|---|---|---|---|
| S-ELFO | 5.27e-8 / 4.2e-11 | 3.5e-10 / 2.8e-13 | 5.30e-8 / 4.2e-11 |
| CLFO | 5.9e-9 / 2.2e-9 | 3.3e-11 / 1.4e-11 | 5.9e-9 / 2.2e-9 |

(ranges over the six satellites). The elastic tide is not the whole effect: the anelastic part (phase lag) is neglected, see below.

### Solar radiation pressure and shadow

Cannonball: a = -nu eta Cr (A/m) P (AU/|d_S|)^2 dhat_S, P = 4.56e-6 N/m^2 at 1 AU (M&G 2000, section
3.4), AU = 149597870.7 km (IAU 2012 B2); N/m^2 * m^2/kg = m/s^2 and a factor 1/1000 gives km/s^2.
**Assumptions, not mission values:** Cr = 1.3, A/m = 0.02 m^2/kg (magnitude 1.19e-10 km/s^2, about
1.2e-7 m/s^2); eta = 1 in the truth model and estimated in the filter model. No albedo, thermal or
lunar infrared radiation pressure, no attitude model.

Shadow: the conical (umbra, penumbra, annular) model of M&G section 3.4.2 for the Moon (1737.4 km, the
IAU reference radius) and the Earth (equatorial 6378.1363 km, as in M&G) with a solar radius of 695700 km
(IAU 2015 B3). nu is the product of the two visible fractions. The variational equations use
d nu / d r = 0. Its size is measured in `tests/test_propagate.py`: across a penumbra crossing the
STM column errors against finite differences rise from about 1e-8 to between 4e-7 and 1.3e-4 relative (the worst column 1.3e-4 in the run with the tide on; 2.4e-5 before it; the finite-difference reference across the kink of the shadow function is itself noisy, so the figure is an order of magnitude, not a precise size).

### Parameters and sensitivities

Each `forces.Parameter` has an analytic d a / d p (`ForceModel.param_partials`):

| Name | Meaning | Nominal | Partial |
|---|---|---|---|
| `srp_scale` | eta | 1 | a_srp / eta |
| `C_n_m`, `S_n_m` | additive offset to Cbar_nm, Sbar_nm | 0 | `coefficient_partials`, rotated to MCI |
| `pa_rot_x/y/z` | theta, small-angle orientation error of MOON_PA | 0 | R^T [E_k a_pa - Q^T G_pa E_k (R r)] |
| `earth_off_x/y/z`, `sun_off_x/y/z` | constant offset [km] added to the body's MCI position | 0 | d a_B / d r_B (plus -d a_srp/d r for the Sun, plus the tide term above) |
| `gm_moon` | additive offset to the lunar GM | 0 | a_grav / GM |
| `k2` | additive offset to the Love number k2 | 0 | a_tide / k2 (unit-k2 tidal acceleration, rotated) |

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
| Tidal lag (anelastic tide) | about 1/Q of the elastic tide: 1.4e-9 to 1.7e-9 m/s^2 at the lowest perilune for Q = 30 to 35 (5.0e-8 / Q), at most 3.5e-9 for the worst geometry (1.05e-7 / 30) | estimate: Q of the Moon about 30 to 40 at the monthly period is quoted from memory, not verified; the lag rotates the tidal bulge by 1/Q rad and acts mostly along the orbit |
| Degree-3 tide | at most about 2e-10 m/s^2 | estimate: (R/d)(k3/k2) times the degree-2 size with k3 not above k2 (k3 not verified) |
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

Instantaneous geometry everywhere: the geometric range, range rate and positions at the measurement
epoch, with no light time, no aberration of the line of sight, no troposphere, no ionosphere and no
relativistic delay. Time tags are `et` (TDB). Units km, km/s, s; a clock offset of dt seconds enters a
range as c dt (partial c = 299792.458 km/s). Positions are MCI unless named otherwise. Code:
`visibility.py` (geometry), `stations.py`, `gnss.py`, `measurements.py`, `schedule.py`,
`parameters.py` (the global parameter names). Every measurement function is vectorised over epochs
and returns a `MeasurementBlock` (kind, et, value, sigma, participants, H_x of shape (n, 6) or
(n, 12), and a dictionary parameter name -> (n,) partial). All partials are analytic and are checked
against central finite differences in `tests/test_measurements.py` (at least 60 geometries per type
drawn from the reference trajectories, tolerance 1e-7 relative per column).

### Parameters are global

The same name is the same physical error in the dynamics and in the measurements: `earth_off_x/y/z`
moves the Earth's MCI position in the third-body force, in the tidal potential, in the Earth
stations and in the GPS satellites (which are placed about the Earth); `pa_rot_x/y/z` (Q = I - [theta x])
rotates the gravity field and a lunar surface station (r_mci = R^T Q^T M^T r_me). New kinds:
`station_offset` (`stn_<name>_x/y/z`, km, in the station's body-fixed frame: ITRF93 for the Earth stations,
MOON_ME for lunar ones), `eop_rotation` (`eop_rot_x/y/z`, rad, the error of the ITRF93 -> J2000 rotation,
r_J2000 = R^T Q^T r_itrf with R from J2000 to ITRF93), `gnss_orbit_offset` (`gps_<slot>_x/y/z`, km, J2000
axes), `gnss_clock` (`gps_<slot>_clk`, s) and `range_bias` (`rbias_<station>`, km).

### Visibility primitives (`visibility.py`)

`segment_clear(p, q, centre, radius)`: the closed segment does not enter the open ball (tangency is
clear, to 8 eps relative; zero-length segment or radius <= 0 raise ValueError). `elevation(r_obs, up, r_tgt)
= asin(up . rho_hat)`. `ellipsoid_up` is the geodetic normal of the GRS80 ellipsoid (a = 6378.137 km,
1/f = 298.257222101; NAIF's frame kernel for the DSN stations quotes 1/f = 298.2572236, a difference of
1e-8 in f, immaterial for a mask). `sphere_up` is r/|r|. `off_boresight` is the angle between a boresight
and the direction to the receiver.

### Stations (`stations.py`)

| Station | Definition |
|---|---|
| DSS-25 (Goldstone), DSS-34 (Canberra), DSS-54 (Madrid) | one 34 m beam-waveguide antenna per complex, ITRF93 coordinates at epoch 2003.0 from DSN 810-005, module 301, Rev. P (22 May 2026), Table 2, read through the comment area of NAIF's `earthstns_itrf93_260814.bsp` (the module itself was not opened). Plate-motion velocities from the same table (up to 0.05 m/yr) are applied since 2003.0 (0.8 m for Canberra by 2026). Elevation mask 10 degrees (assumption) |
| lunar surface station | one station at 89.5 deg S, 0 deg E, height 0 on the 1737.4 km sphere, MOON_ME coordinates (assumption: a south-polar ridge site); a list is allowed. Mask 5 degrees (assumption) |

Earth station: r_mci = r_earth(et) + R^T Q^T (r_itrf + delta), v = v_earth + (dR/dt)^T Q^T (r_itrf + delta),
with R the J2000 -> ITRF93 `RotationTable` (180 s grid) and its `rate`, r_earth and v_earth from the Earth
`EphemerisTable`. Lunar station: r_mci = R^T Q^T M^T (r_me + delta), R the J2000 -> MOON_PA table, M the constant
PA -> ME matrix, v from the PA table's `rate`. Against SPICE evaluated directly (`spkezr` of the Earth with
`pxform` ITRF93 -> J2000 applied to the station vector; `pxform` MOON_ME -> J2000): 0.06 cm (Earth, set by the
ephemeris table interpolation) and 0.0000 cm (Moon), limit 1 cm.

### Observables

| Type | Observable | Noise (assumptions) | Depends on |
|---|---|---|---|
| Earth stations | two-way range rho = abs(r - r_s) + b; range rate rhodot = rho_hat . (v - v_s) (a Doppler observable expressed as range rate); independent of the spacecraft clock | 1 m; 0.1 mm/s at 60 s (typical DSN-class values quoted without a source: unverified) | satellite state, `stn_*`, `eop_rot_*`, `earth_off_*`, `rbias_<station>` (range only) |
| GPS | pseudorange P = abs(r - r_g) + c (dt_rx - dt_g); r_g = r_earth + r_slot (two-body, Table 3.2-1 constellation) | DLL thermal noise from C/N0 (below) | satellite state, receiver clock `clk_<sat>`, `gps_<slot>_x/y/z`, `gps_<slot>_clk`, `earth_off_*` |
| crosslinks | two-way range abs(r_i - r_j) (clock free) and two-way time transfer c (dt_i - dt_j) | 0.3 m each | both satellite states (H_x is (n, 12)), the two clocks |
| lunar station | two-way range and range rate, as for Earth stations | 1 m; 0.1 mm/s | satellite state, `stn_*` (MOON_ME), `pa_rot_*`, `rbias_<station>` |

The partial derivatives are, with rho = r - r_s, rho_hat = rho/abs(rho), v_rel = v - v_s: d rho / d r = rho_hat,
d rho / d r_s = -rho_hat; d rhodot / d r = (v_rel - rhodot rho_hat)/abs(rho), d rhodot / d v = rho_hat,
d rhodot / d r_s = -(v_rel - rhodot rho_hat)/abs(rho), d rhodot / d v_s = -rho_hat; station and GNSS parameter partials
by the chain rule through the exact position and velocity partials of the station and constellation models.
Crosslinks observe only clock differences: a common offset (and a common rate) of all clocks leaves every
crosslink measurement unchanged, so crosslink-only tracking has a datum defect in time (it cannot hold a common
clock), which is a rank deficiency and not weak observability.

### Visibility rules and the pass schedule (`schedule.py`)

* Earth stations: elevation above the station's geodetic horizon at least the mask (this also covers the Earth's
  blockage) and the line of sight clear of the Moon (`segment_clear` with the 1737.4 km ball). Schedule: each
  satellite at most 8 h per 24 h day (counted from the first epoch), one satellite per antenna at a time,
  greedy by visibility: at each epoch the antennas in turn take, among the visible satellites not yet tracked and with
  time left, the one with the least slack (visible epochs left that day minus tracking epochs left in its budget),
  an antenna keeps its satellite unless another is more urgent by more than 1 h of slack (hysteresis: without it the assignment alternates at every epoch and the passes are one epoch long), then the lowest index.
  A satellite is tracked by one antenna at a time. (A first version that took the fewest visible epochs left, without the
  budget term, starved one satellite of a nearly identical set to 2.4 h per day.)
* GPS, crosslinks, lunar station: all visible epochs at the sample interval (60 s by default).
* Crosslinks: segment clear of a ball of 1737.4 + 50 km (a 50 km grazing margin, assumption) and range at most
  20 000 km (assumption).
* Lunar station: elevation at least 5 degrees on the sphere (the sphere blocks everything below the horizon).

### GNSS (`gnss.py`)

**Constellation.** The 24-slot baseline of the GPS SPS Performance Standard, 5th edition (April 2020), section 3.2,
Table 3.2-1 (read online, https://www.gps.gov/sites/default/files/2025-07/2020-SPS-performance-standard.pdf): RAAN and
argument of latitude at 23:59:43 UTC, 31 December 2016 (week 1930, FK5/J2000, Greenwich hour angle 100.765 deg),
e = 0, i = 55 deg, a = 26 559.8 km (Table 3.2-3; Table A.2-4 of the same document
prints 26,599.8 km, which is a misprint, since the 12 h period needs 26 559.8). The slots are moved to the reference epoch
with the standard's own recipe (appendix A.2.4): RAAN regression -0.0402 deg/day and M_t = M_0 + 2 (RAAN_0 - RAAN_t) +
2 (theta_G,t - theta_G,0), the hour angle advancing at 360.98564736629 deg/day. Applied to Table 3.2-1 this reproduces the
standard's Table A.2-5 (1 January 2018) to 0.009 deg (test; the tables are rounded to 0.01 deg). Then each satellite moves on a two-body circular
orbit (n = sqrt(GM_E/a^3), period 43 077 s against half a sidereal day 43 082 s) with its RAAN fixed: an idealisation,
the absolute phase at the reference epoch and the neglect of perturbations being stated assumptions; the real
slot-keeping and orbit errors are the consider parameters `gps_<slot>_x/y/z` and `_clk`. The slot IDs (A1 to F4) are used
in place of PRN numbers.

**Transmit antenna.** Azimuth-averaged L1 gain of the Block IIR-M "improved" panel against the angle off the boresight,
`gnss.TX_PATTERN_DEG_DBI`, 26 points from 0 to 90 degrees in 1 to 5 degree steps (-inf beyond 90 deg). The published patterns
are plots, not tables, so the values are read by eye: the main lobe (0 to 23.5 deg, 13.2 to 14.9 dBi, +14.8 dBi at the
13.8 deg edge of the Earth, falling to -2.5 dBi at 23.5 deg) from Marquis (Lockheed Martin 2014, slides 24 and 25: directivity
about 14.5 dB at the boresight, 16 dB at the edge of the Earth, +9 to +5 dB to 20 deg, +2 to -4 dB to 23 deg, less the 1.3 dB
gain correction factor of slide 16), and 16 deg and beyond from the azimuth cuts of the reconstructed IIR-M gain in Donaldson et al.
(NTRS 20200000375, Fig. 15b, a plot; the values here are the average over the twelve cuts estimated by eye, uncertain by about
3 dB because the side lobes differ by more than 20 dB between azimuths). Transmit power 14.3 dBW (Donaldson et al., Table 2, the
value chosen there together with the reconstructed patterns). The Block IIF pattern is similar (same authors, Fig. 16b, clocked by 45 degrees) and
is not used separately.

**Link budget** (one function, `gnss.link_budget`, dB arithmetic, every term returned):

    C/N0 = P_tx + G_tx(theta) - L_fs(d) + G_rx(theta_rx) - L_sys - shortfall - 10 log10(k T_sys),   L_fs = 20 log10(4 pi d / lambda)

with lambda = c / 1575.42 MHz. Receiver defaults (assumptions): an Earth-pointing 14 dBi antenna with the roll-off
G = 14 - 12 (theta/40 deg)^2 dB (all GPS satellites are within about 4 deg of the Earth's centre as seen from the Moon),
T_sys = 290 K, L_sys = 2 dB, tracking threshold 15 dB-Hz, shortfall 0 dB. For E-runs the shortfall is 10 dB, inside the 7 to
12 dB below prediction that Parker et al. (NAVIGATION 73(1), 2026, LuGRE) observed at the Moon. Check at the Earth's surface
(`tests/test_gnss.py`): at 5 degrees elevation (d = 25 233 km, 13.84 deg off the boresight, 14.76 dBi) with a 3 dBi linear
receive antenna (3 dB polarisation mismatch and the 1.31 dB other losses of Donaldson et al.), P_rx = -156.7 dBW against the
IS-GPS-200 minimum of -158.5 dBW (value read from Marquis, slide 20, which quotes it; IS-GPS-200 itself was not opened):
1.8 dB above the minimum, inside the 3 dB limit; without the 1.31 dB it is 3.1 dB above.

**Visibility of GPS satellite j from lunar satellite i:** the segment clear of the Earth's ball of radius
R_E + 100 km (a grazing-altitude mask, assumption), clear of the Moon (1737.4 km), and C/N0 at least the threshold. The transmit
boresight is nadir (towards the Earth's centre).

**Pseudorange noise.** The DLL thermal-noise formula of a non-coherent early-minus-late power discriminator for BPSK with infinite
front-end bandwidth,

    sigma_chips^2 = (B_L d / (2 C/N0)) (1 + 2 / ((2 - d) T C/N0)),

B_L = 0.25 Hz, d = 0.5 chip, T = 20 ms (assumptions), chip length 293.05 m (Kaplan and Hegarty 2017; Betz and Kolodziejski 2009, Part II; equation
numbers not verified). A coherent discriminator has no integration-time term; only the non-coherent form contains T, so that is what is
implemented (`coherent=True` gives the first factor only). It is checked against the spectral-integral expression for the same discriminator
(ESA Navipedia, "Delay Lock Loop (DLL)", read online) evaluated numerically: closed form 3.2275e-2 chips against 3.2326e-2 chips at 20 dB-Hz (the 0.16 percent
is the truncation of the integrals at 200 chip-rate units). Values: 23.0 m, 9.5 m, 2.4 m at 15, 20 and 30 dB-Hz (coherent 13.0, 7.3, 2.3 m). sigma is returned per measurement.

### Neglected in the measurements, with sizes

| Effect | Size | Note |
|---|---|---|
| Light time (1.28 s Earth-Moon) | the Moon moves about 1.3 km (1.02 km/s times 1.28 s); the line of sight to an Earth station or GPS satellite turns by about 3 microrad | for the partial derivatives negligible; for the range it is a bias of order 1 km if not modelled, so real data needs the light-time iteration |
| Troposphere | zenith delay about 2.3 m, about 13 m at 10 degrees elevation before calibration | textbook estimate, not computed; DSN calibrations leave centimetres |
| Ionosphere, solar plasma | metres at S band, centimetres at X and Ka band; GNSS L1 through the plasmasphere not computed | not computed |
| Relativistic range delay (Shapiro) | not computed; 2GM/c^2 ln[(r1+r2+rho)/(r1+r2-rho)]: crosslink up to 0.26 mm (Moon, grazing, rho 20 000 km), Earth station to a lunar satellite about 36 mm (Earth, satellite overhead) and about 7.6 m from the Sun's potential on the Earth-Moon path (a coordinate-time effect common to all links) | order-of-magnitude values from the formula; belongs to the measurement model, not to the clock model |
| Relativistic clock rate | in `relativity.py`, see the proper-time section | |
| Plate motion of the DSN stations | applied (0.8 m by 2026) | |


## Clocks

Code: `clocks.py`; filter parameters in `parameters.py` (`clock_parameters`). Units: seconds throughout.

### State and noise model

State x = [b, d] (two-state) or [b, d, a] (three-state): phase (time) offset b [s], fractional frequency
offset d [s/s], drift rate a [1/s]. Continuous model (Zucca and Tavella 2005): db/dt = d + w1,
dd/dt = a + w2, da/dt = w3, white noises with two-sided densities q1 [s] (white FM), q2 [1/s]
(random-walk FM), q3 [1/s^3] (random-run FM). Exact discretisation x_{k+1} = Phi(dt) x_k + w_k,
Phi = [[1, dt, dt^2/2], [0, 1, dt], [0, 0, 1]], w_k ~ N(0, Q(dt)) with

    Q11 = q1 dt + q2 dt^3/3 + q3 dt^5/20,  Q12 = q2 dt^2/2 + q3 dt^4/8,  Q13 = q3 dt^3/6,
    Q22 = q2 dt + q3 dt^3/3,               Q23 = q3 dt^2/2,               Q33 = q3 dt

(two-state: q3 = 0, upper-left 2x2). These are the integrals of Phi(s) diag(q) Phi(s)^T over [0, dt]; the
printed equations of the paper could not be read (paywalled), so no equation number is cited. They are
verified by (i) the semigroup identity Q(2 dt) = Phi Q(dt) Phi^T + Q(dt) to 1e-13 (dt from 1 s to one day), (ii) exact
rational arithmetic: the variance of the second difference of the discretised phase equals
q1/tau + q2 tau/3 exactly (and q3 tau^3/20 after the drift level is removed), and (iii) a sample-covariance test of the simulator. Q spans some 40 orders of
magnitude between entries (for the CSAC at dt = 1 s Q11 is 1e-19 s^2 and Q22 about 3e-27); it is factored
as D L L^T D with D = sqrt(diag Q) and L the Cholesky factor of the unit-diagonal correlation matrix; a matrix that
is not positive definite raises.

Model Allan variance: sigma_y^2(tau) = q1/tau + q2 tau/3 + q3 tau^3/20.

**The q3 term is conditional.** The Allan variance of random-run noise (frequency exponent -4) does not
converge. q3 tau^3/20 is the value conditional on the drift-rate realisation: it is the variance of the second
difference of the phase once the drift level a at the window centre is removed (proved by exact rational
arithmetic in the tests). The unconditioned Allan variance of a simulated three-state clock grows with time since the
start: a(t) is a random walk with Var a = q3 t, its level adds a(t)^2 tau^2/2 to a window centred at t, and for a window at the
start with a(0) = 0 the exact coefficient is 23/60, not 1/20. For q3 = 1e-40 the mean overlapping Allan variance of
a 1e5 s series is 54 to 5.7e4 times q3 tau^3/20 at tau = 1e4 to 10 s (measured, K = 200); a Monte Carlo of the conditional form (K = 2000)
reproduces q3 tau^3/20. `ClockModel.adev` returns the conditional value when q3 > 0. None of the four clock classes uses q3, so
no acceptance test is run on an unconditioned random-run ADEV.

Flicker FM, flicker PM, white PM and the deterministic drift are not represented. A flicker floor is not
a feature of the model: q1/tau + q2 tau/3 has a minimum 2 sqrt(q1 q2/3) at tau = sqrt(3 q1/q2) and no flat part.

### Estimator, edf and intervals

`overlapping_adev(x, tau0, m)`: NIST SP 1065 (Riley 2008) section 5.2.4, eq. (11), from phase data (checked
against an explicit-loop implementation of eq. (10) from frequency data, hand examples and the exact
result D tau/sqrt(2) for a quadratic phase). The chi-square interval is section 5.3.2, eq. (44)-(45).

*Exact edf.* For the exactly sampled two-state clock the second differences D_k = x_{k+2m} - 2 x_{k+m} + x_k are stationary
and Gaussian, with autocovariance gamma(h) = sum_{j=h}^{2m-1} g_j^T Q g_{j-h} (support lag 2m - 1; g_j = (-1, (1+j) tau0) for
j < m and (+1, (2m-1-j) tau0) for j >= m, Q = Q(tau0); white-FM and RW-FM parts are summed in Q). With n = N - 2m the estimate is a quadratic form and
edf = (tr C)^2/tr(C^2) = [n gamma(0)]^2 / [n gamma(0)^2 + 2 sum_{h=1}^{2m-1} (n-h) gamma(h)^2], O(m) per averaging factor
(`ClockModel.edf`; it equals the brute-force N x N covariance form to 1e-10 in the tests). This is what the confidence
intervals of the reproduction test use.

*NIST Table 5.* `adev_edf_nist` keeps the approximations of section 5.4.1 Table 5 (read in the document): white FM edf =
[3(N-1)/(2m) - 2(N-2)/N] 4m^2/(4m^2 + 5); random-walk FM edf = (N-2)/m [(N-1)^2 - 3m(N-1) + 4m^2]/(N-3)^2, N phase points. They
are the formulas for discretely sampled power-law noise (RW FM: the phase is the cumulative sum of a discrete random walk of the
frequency). Finding: for an exactly sampled continuous clock they differ from the exact edf. NIST/exact for RW FM (N = 1001):
1.126, 1.066, 1.013 at m = 1, 10, 50 (1000.0 against 888.1, 97.3 against 91.3, 17.25 against 17.03), i.e. Table 5 overestimates
the edf by 13 % at m = 1; for white FM it is within 0.1 % at m = 1, 10 and 0.7 % at m = 50. Monte Carlo (K = 2000, tolerance 3 sqrt((2 + 12/nu)/K)):
exact edf against the exactly sampled process, MC/exact = 1.005, 0.986, 1.021 (white FM) and 1.000, 0.975, 0.972 (RW FM);
Table 5 against its own discrete processes, MC/formula = 1.006, 0.985, 1.014 (white FM) and 1.003, 0.955, 1.018 (RW FM). All within tolerance.

### Clock classes

Everything not in the anchor column is an assumption. `drift_rate_sigma` is the prior sigma of the
deterministic drift rate, never part of q3.

| class | anchor (source) | q1 [s] | q2 [1/s] | assumption |
|---|---|---|---|---|
| `csac` | SA.45s table: 3e-10, 1e-10, 3e-11, 1e-11 at 1, 10, 100, 1000 s | 9.487e-20 | 2.846e-27 | q1 by least squares of ln ADEV on the white-FM law (log residuals +-0.026); q2 from the crossover rule with tau_c = 1e4 s. Aging < 9e-10 per month (30 d) = 3.47e-16 /s as `drift_rate_sigma`. |
| `uso` | GRAIL, "below 1e-13 over 1 to 100 s" (secondary) | 9.901e-27 | 2.970e-28 | model ADEV exactly 1e-13 at 1 s and 100 s |
| `rafs` | Safran RAFS "< 3e-14 at 1e4 s" | 9e-24 | 2.7e-33 | q1 = (3e-14)^2 1e4; tau_c = 1e5 s |
| `phm` | SpectraTime PHM "< 7e-15 at 1e4 s", floor "< 3e-15", drift < 1e-15/day | 4.9e-25 | 1.47e-34 | q1 = (7e-15)^2 1e4; tau_c = 1e5 s; drift prior 1e-15/day |

Crossover rule: q2 = 3 q1/tau_c^2 (white-FM and RW-FM variances are equal at tau_c).

Model ADEV (the anchors in the sources are quoted above; model values below):

| class | 1 s | 10 s | 100 s | 1e3 s | 1e4 s | 1e5 s | 1 day |
|---|---|---|---|---|---|---|---|
| `uso` | 1.00e-13 | 4.45e-14 | 1.00e-13 | 3.15e-13 | 9.95e-13 | 3.15e-12 | 2.92e-12 |
| `csac` | 3.08e-10 | 9.74e-11 | 3.08e-11 | 9.79e-12 | 4.36e-12 | 9.79e-12 | 9.11e-12 |
| `rafs` | 3.00e-12 | 9.49e-13 | 3.00e-13 | 9.49e-14 | 3.01e-14 | 1.34e-14 | 1.35e-14 |
| `phm` | 7.00e-13 | 2.21e-13 | 7.00e-14 | 2.21e-14 | 7.03e-15 | 3.13e-15 | 3.15e-15 |

Departure from a flat or published floor: the USO model dips to 4.45e-14 at 10 s, 0.45 of the stated flat 1e-13
(minimum 2 sqrt(q1 q2/3) at tau = 10 s), because a flicker floor cannot be represented; the PHM model
minimum is 3.13e-15 at 1e5 s against the stated floor "< 3e-15" (4 % above), which is the justification of
tau_c = 1e5 s for the maser; the CSAC curve is 3 % off the table at the four anchors (alternating residuals, the table is
3, 1, 3, 1 times a power of ten rather than tau^(-1/2)). The CSAC model rises beyond tau_c = 1e4 s to 9.8e-12 at
1e5 s, which is unpublished extrapolation.

### Filter interface

`clock_parameters(id, n_states)`: `clk_<id>` (`clock_bias`, s), `clkd_<id>` (`clock_drift`, s/s) and, for three
states, `clka_<id>` (`clock_drift_rate`, 1/s). The bias name is the one the measurement functions use
(`clk_<satellite>`, `clk_rx`; the partial is +-c), so callers need no change. `ClockModel.block(dt)` returns
(Phi, Q).

## Relativistic proper time

Code: `relativity.py`, `gravity.harmonic_potential`. Units km, s, km^2/s^2; frame MCI (ICRF axes, Moon-centred), time argument
ET (TDB seconds past J2000).

### Equations

Proper time tau of the satellite clock against lunar coordinate time TCL, to order c^-2:
d tau/d TCL = 1 - [U + v^2/2]/c^2, with U = U_moon + U_tid,Earth + U_tid,Sun. U_moon is GRGM1200A to the
degree of the force model (positive: GM/r + ...) in the same MOON_PA rotation as the force; for an external body of mass
GM_b at r_b relative to the Moon the exact tidal form is U_tid = GM_b[1/|r_b - x| - 1/|r_b| - x.r_b/|r_b|^3] (the external
potential minus its value and gradient at the Moon's centre, which belong to the definition of TCL and to the free fall
of the LCRS). `tidal_potential` evaluates it without cancellation: with q = x.(x - 2 r_b)/r_b^2, s = sqrt(1+q),
delta = |x|^2/r_b^2, U_tid = (GM_b/r_b)[h(q) - delta/2], h = q^2 (s+2)/(2 s (1+s)^2) (exact identity for 1/s - 1 + q/2). It agrees with a 60-digit
decimal evaluation to 1e-12 relative and with the Legendre series sum_{n=2}^{8} GM_b x^n/d^{n+1} P_n(cos psi) to the bound of the
remaining terms, at x = 2000, 10 000 and 20 000 km for the Earth and the Sun. `harmonic_potential` uses the same normalised
recursion as the acceleration (U = (GM/R) Re sum K_nm Z_nm); its gradient equals `harmonic_acceleration` to 6e-12 relative
(50 random points, degree 50, r = 1750 to 20 000 km), the degree-2 hand value to 1e-14 and an independent
implementation (`tests/sh_reference.py`) to 1e-12.

Integration constant: tau - TCL = 0 at the first epoch of the arc (the clock is synchronised at the start). Quadrature:
composite 8-node Gauss-Legendre per 3600 s interval, states at the nodes from one `propagate` call; halving to 1800 s changes tau - TCL over 14 days
by 1.1e-15 s (full model, S-ELFO satellite 1); the interval of 7200 s was rejected because it gave 1.1e-11 s near day 7. The tables
use ET as the argument of tau - TCL.

Composition: tau - TDB = (tau - TCL) + (TCL - TCB) + (TCB - TDB), with TCL - TCB at the satellite from `timescales.tcl_minus_tcb_at` (including the
-v_M . r/c^2 position term) and TCB - TDB from `timescales.tcb_minus_tdb`; `proper_minus_tdb` is that sum.

Keplerian closed form (derived in the docstring of `keplerian_periodic_term`): tau - t = -[(3 mu/(2a))(t - t0) + 2 sqrt(mu a) e (sin E - sin E0)]/c^2,
mean rate -3 mu/(2 a c^2) and periodic term -2 r.v/c^2. Two-body S-ELFO satellite 1 (a = 9750.73 km, e = 0.67207): amplitude 103.41 ns, mean rate
-8.392e-12 (-0.7251 us/day); the integrated periodic part agrees with the closed form to 3.6e-13 s = 3.5e-6 of the amplitude over 14 days (limit 1 %);
the mean rate over whole orbits agrees to better than 1e-6 (tests).

### Sizes, 14 days, full truth model (degree 50, Earth, Sun, SRP, tide), ranges over the six satellites of each design

Rates are dimensionless, integrals over the worst half-orbit window (12 h S-ELFO, 6 h CLFO) of the term itself.

| term | S-ELFO max rate | S-ELFO half-orbit integral | CLFO max rate | CLFO half-orbit integral |
|---|---|---|---|---|
| GM/r | 1.7e-11 to 1.9e-11 | 330 ns, 99 m | 8.9e-12 | 192 ns, 58 m |
| lunar harmonics, degree >= 2 | 4.7e-16 to 8.3e-16 | 0.0015 ns | 1.2e-16 | 0.001 ns |
| Earth tidal | 8.9e-15 to 1.07e-14 | 0.28 to 0.35 ns, 0.08 to 0.10 m | 2.6e-15 to 3.1e-15 | 0.017 ns |
| Sun tidal | 3e-17 to 6e-17 | 0.002 ns | 1e-17 to 2e-17 | 1e-4 ns |
| v^2/2 | 1.4e-11 to 1.6e-11 | 210 ns, 63 m | 4.5e-12 | 96 ns, 29 m |
| sum | 3.1e-11 to 3.6e-11 | 540 ns, 162 m | 1.33e-11 | 288 ns, 86 m |

(The effect on the periodic part, with the mean removed over the window, is 87 to 92 ns for each of GM/r and v^2/2 for S-ELFO and 0.1 ns for CLFO.) The Earth tidal term
confirms the analytic estimate (about 1e-14 at 9750 km, below 1 ns per half orbit); the lunar harmonic term is a thousand times smaller still.

Mean rate of tau - TCL over 14 days: S-ELFO -0.7243 to -0.7309 us/day (satellites 1 to 6: -0.7309, -0.7244, -0.7264, -0.7243, -0.7248, -0.7251);
CLFO -1.1511 to -1.1513 us/day. Relative to a clock at rest on the lunar surface, whose rate against TCL is -L_L with
L_L = GM/(R c^2) = 3.1398e-11 (2.713 us/day; GM DE440, R the IAU reference radius 1737.4 km; monopole only, no rotation or
topography, close to the 3.14e-11 of Defraigne et al.), the satellites gain +1.982 to +1.989 us/day (S-ELFO) and +1.562 us/day (CLFO).

Periodic part: (tau - TCL) minus a linear fit over the 14-day arc compared with -2 r.v/c^2 (detrended by the same fit): S-ELFO amplitude 105 to 111 ns
(half the range; the actual eccentricity varies between 0.631 and 0.708), maximum residual 0.73 to 1.71 ns (0.22 to 0.51 m); CLFO
residual 0.23 to 0.37 ns (0.07 to 0.11 m). The residual is the Earth's third-body perturbation of the orbit: for S-ELFO satellite 1 the field-only model (degree 50, no third body,
SRP or tide) leaves 0.020 ns, Earth only 1.703 ns, Sun only 0.004 ns, SRP only 0.014 ns. J2-type terms contribute
through the potential at most 0.003 ns, the Earth tidal potential term up to 0.45 ns. CLFO is nominally circular but its eccentricity grows to 0.0014 to 0.0018 over the arc, so
the periodic term is 0.26 to 0.37 ns (0.08 to 0.11 m) instead of zero.

Orbit-clock coupling: an orbit error (dr, dv) changes the correction -2 r.v/c^2 by 2(v.dr + r.dv)/c^2. For dr = 10 m and dv = 1 mm/s at the largest |v| and |r| of the arc this
is at most 4.5e-13 s (0.13 mm) for S-ELFO and 3.4e-13 s (0.10 mm) for CLFO, three orders of magnitude below
the 0.3 m crosslink noise: the relativistic correction needs no partial derivatives in the filter.

Run time: 11 to 16 s per 14-day satellite (one propagation with 2688 nodes, rtol 1e-12, degree 50), 150 s for the 12 satellites.

### Neglected, with sizes

- dTCL/dET - 1 = 6.8e-10 multiplying the rate: 5e-21 in rate, 7e-15 s over 14 days.
- Order c^-4 terms: of order (U/c^2)^2 ~ 1e-22 in rate, about 1e-16 s over 14 days.
- The potential of the lunar solid tide (k2 times the tidal potential, below 1e-3 of the Earth tidal term).
- Shapiro delay of the signals (measurement model, not omitted from the physics but not present in the measurement code; see the table of neglected measurement effects): about 0.26 mm for a crosslink,
  36 mm for an Earth station to a lunar satellite from the Earth's potential, 7.6 m from the Sun's potential on the Earth-Moon path.
- The choice of ET instead of TCL as the argument of tau - TCL (rate times the 1 s difference, 1e-11 s).

## Estimator

Code: `estimator.py` (square-root information filter, covariance form, consider groups), `odts.py` (problem
assembly), `consider.py` (group factories). Units: those of the states (km, km/s, s) and of each parameter.

### What is estimated and what is considered

Linear covariance analysis about a reference trajectory. Everything is a deviation from the reference (the
filter force model with nominal parameters and zero clock states): an estimated vector x (orbit states, clock states,
estimated parameters, n elements) and a consider vector c (parameters held at nominal, never updated, n_c elements),

    x_{k+1} = Phi_k x_k + Psi_k c + G_k w_k,   w_k ~ N(0, I),
    y_k = H_k x_k + Hc_k c + v_k,              v_k ~ N(0, W_k),
    x_0 ~ N(xhat_0, P_0),                      c ~ N(0, P_cc),   P_cc block diagonal over consider groups.

A consider parameter is one constant draw over the whole arc: `gnss_orbit` and `gnss_clock` are constant offsets of a GNSS satellite
for days, not errors that vary in time. Psi_k is the effect of c on the dynamics over one step, Hc_k its direct effect on the measurements; x_k is the total
deviation, so the effect of c on the orbit is carried by the recursion and Hc_k holds only direct measurement
partials. Any parameter can be in x or in c by configuration (`odts.OdProblem`).

The estimator is the one that **ignores c**: the Kalman filter for the model without c. Its own covariance P_x (what the
filter reports) is the covariance of the error caused by the measurement noise, the process noise and the prior. The error
covariance of this estimator is the **consider covariance**

    P_con = P_x + S P_cc S^T,   S = d (x - xhat) / d c.

Proof (also in the module docstring). With K_k the gain of the filter that ignores c, the error e = x - xhat obeys
e^-_{k+1} = Phi e^+_k + Psi c + G w and e^+_k = (I - K H) e^-_k - K Hc c - K v. Both recursions are linear, so e = e_noise + S c,
with e_noise the error of the filter run with c = 0 (independent of c, covariance P_x, the Riccati recursion of the c-ignoring filter) and
S^-_{k+1} = Phi S^+_k + Psi, S^+_k = (I - K H) S^-_k - K Hc, S_0 = 0. Hence cov(e) = P_x + S P_cc S^T. The covariance of a Monte Carlo
over the errors of the considered parameters is therefore P_con, not P_x, and the NEES test of the estimator uses P_con
(the test `tests/test_nees.py` shows P_x failing). Because P_cc is block diagonal, S P_cc S^T is the sum over groups of
S_g P_gg S_g^T (`group_contributions`); the contributions of the groups add up to P_con - P_x exactly.
This is the Tapley-Schutz-Born / Bierman consider covariance analysis. It is **not** the Schmidt-Kalman filter, whose
gain accounts for the covariance of c while still not estimating it; no Schmidt gain is implemented.

Sources: Tapley, Schutz and Born (2004) and Bierman (1977) (both in `references.bib`). The books were not opened for this
work; the formulas above are derived from the model, so no section or equation numbers of the books are cited (unverified).

### Square-root information form

The state of the filter is the array [R | R_c | z], R (n x n) upper triangular, R_c (n x n_c), z (n x n_rhs): the information
equations R x + R_c c = z + noise with unit-variance noise. Then

    xhat = R^-1 z,   P_x = R^-1 R^-T,   S = -R^-1 R_c.

(Sign of S: the data generated with the true c give z = R x + R_c c - noise, so x - R^-1 z = -R^-1 R_c c + R^-1 noise.) n_rhs right-hand
sides share R and R_c, which do not depend on the data: a Monte Carlo of K data sets costs one covariance recursion.

*Measurement update.* y = H_x x + H_c c + v with the noise whitened by sigma (or by the Cholesky factor of a full W). The stacked array
[R R_c z; H_x/sigma H_c/sigma y/sigma] is triangularised over its first n columns by orthogonal (Householder) transformations; the first n rows are
the new array and the rest, which carry information on c and the residual, are discarded (c is not updated). Householder QR works
on the columns from left to right and the step for column j changes only rows j and below, so after n steps the first n rows are final: the
first n rows of `numpy.linalg.qr(stack, mode="r")` are the partial triangularisation. `estimator.partial_triangularise` writes the n
steps out explicitly and the tests compare the two (1e-13). Row signs are fixed so that diag(R) > 0. The residual sum of squares per
right-hand side, |y'|^2 + |z|^2 - |z^+|^2, equals the whitened innovation quadratic form of the covariance form (tested).

*Time update* (Bierman). Substituting x_k = Phi^-1 (x_{k+1} - Psi c - G w) into R x_k + R_c c = z with the process-noise information I w = 0:

    [ I          0        0                     | 0 ]
    [ -R Phi^-1 G   R Phi^-1   R_c - R Phi^-1 Psi  | z ]     columns (w, x_{k+1}, c | z).

The first n_w + n columns are triangularised, the first n_w rows (smoother information) are discarded and the next n rows are the new array.
R Phi^-1 is computed by a solve with Phi^T. Phi must be invertible (orbit STMs, clock transitions and constant parameters are).

*Scaling.* Every element of x and c is divided by a fixed scale (default its prior sigma) inside, so that R is O(1) at the start; all inputs and
outputs are physical. Phi' = D^-1 Phi D, Psi' = D^-1 Psi Dc, G' = D^-1 G, H' = H D. The results do not depend on the choice (tested to 1e-11).
cond(R) is reported by `SRIF.condition_number`.

*Plain covariance form* `ConsiderKF`: K = P H^T (H P H^T + W)^-1, Joseph form P^+ = (I - K H) P (I - K H)^T + K W K^T, S^+ = (I - K H) S - K Hc,
time update P = Phi P Phi^T + G G^T, S = Phi S + Psi. Same interface and scaling. The two forms agree to 1e-10 in the tests (measured 1e-13 to 1e-15).

### Problem assembly (`odts.py`)

State layout: per satellite `<sat>_x, _y, _z, _vx, _vy, _vz` (MCI, km, km/s), the clock states of `parameters.clock_parameters`,
then the estimated parameters. A measurement partial whose name is in neither x nor c raises, unless it is listed in `ignore_partials` with a
reason or is identically zero; `ignore_partials` covers measurement partials only (a dynamics error source that is not configured is simply absent, nothing flags it)
and a name in it that is also in x or c raises. A name in x or c that reaches no Phi/Psi column and no measurement partial (a typo, a satellite that does not exist, a station without
measurements) raises unless listed in `allow_inert`. Prior sigmas of estimated parameters and states must be finite; a state without prior information is available only through `OdProblem.run(prior=False)`.

*Reference trajectories and re-anchoring.* One propagation per satellite with the STM and the sensitivities to every dynamics parameter that is estimated
or considered. A single STM over days is badly conditioned to invert, so the arc is propagated in segments of 6 h (a whole number of 60 s steps):
the state continues, the STM Phi(t, t_s) and the sensitivities S(t, t_s) restart at each segment start, and inside a segment

    Phi_k = Phi(t_{k+1}, t_s) Phi(t_k, t_s)^-1 (solve),   Psi_k = S(t_{k+1}, t_s) - Phi_k S(t_k, t_s).

Segment boundaries are on the grid, so every step is inside one segment and nothing is chained across a boundary.
*Accuracy.* Phi_k agrees with a direct one-step propagation to 2e-10 (24 steps, 2 days) and 1.4e-10 (14 days, 24 steps). Psi_k as a column-wise
relative difference to the direct propagation is 3e-8 to 4e-7 in the sensitivities to the SRP scale, k2, the lunar orientation and the Earth
offset, above the 1e-8 that was aimed at. The cause is the subtraction: Psi_k is a difference of two numbers that are up to (t_k - t_s)^2/dt^2 = 1e5 times larger, each
carrying the integration error of S (rtol 1e-12, absolute floors); a tighter relative tolerance does not help (rtol 2e-14: 1e-8 to 1e-7), nor do shorter segments. The error
that reaches the filter is smaller by that factor: the chain S_{k+1} = Phi_k S_k + Psi_k reproduces the computed S(t_{k+1}, t_s) exactly (telescoping), so the
error of the chained sensitivity is the integration error of S, which is 3e-11 against a single propagation over 2 days for all columns but the SRP (2.7e-7: the arc crosses a shadow, where the
force is not smooth). The tests therefore state the error of Psi_k relative to the sensitivity it was differenced from, ||Psi_k - Psi_direct|| / ||S(t_{k+1}, t_s)|| < 1e-9
(measured 2e-10 over 14 days), and the chained Phi and S against a single propagation (<= 1e-6, the criterion of the propagator's tests; measured 1e-7). The per-step relative numbers are printed.

*Fixed step.* The adaptive step selection of DOP853 makes two runs of the same orbit with a parameter changed by 1e-12 differ by about 1e-4 km after 2 days
(rtol 1e-12 and 1e-13 alike). In a Monte Carlo that is a noise of the size of the filter's position uncertainty. The reference and the truth runs of the NEES test
therefore use the same fixed step (200 s, `fixed_step_s`), so that the integration error is a smooth function of the state and cancels in the difference; the
variational equations integrated with the same steps are the exact derivative of that numerical flow.

*Clocks.* Phi and Q from `ClockModel.block(dt)`, G the Cholesky factor of Q (a state with zero Q diagonal gets no noise column). A drift-rate parameter `clka_<id>` of a
two-state clock enters the clock transition as the third column of the three-state transition, (dt^2/2, dt) on (bias, drift).

*Orbit process noise* (optional, default off). White acceleration of PSD q_a [km^2/s^3] on each MCI axis: Q = q_a [[dt^3/3, dt^2/2], [dt^2/2, dt]] per axis on
(position, velocity). It neglects the gravity gradient over dt; the relative size is (GM/r^3) dt^2 = 7.6e-4 at the lowest S-ELFO perilune (2848 km) for dt = 60 s,
4e-5 at 6000 km.

*Measurements and epoch loop.* Blocks (`schedule.build_*`) evaluated on the reference trajectories with nominal parameters give H_x, the parameter partials, sigma
and the predicted values. Rows of all blocks are stacked in a sparse matrix, sorted by epoch; the loop is over epochs (time update, then one measurement update with
all the rows of the epoch).

### Consider groups (`consider.py`)

A group is a named list of parameter names with a prior covariance block (diagonal in all factories). The factories take the sigmas as arguments; the
sigmas used by the tests are test values, not physical claims.

| Group | Parameters | Sigma source |
|---|---|---|
| `gravity_commission` | `C_n_m`, `S_n_m`, degrees 2 to N_filter | calibrated 1-sigma of the GRGM1200A file (`GravityField.sigma_c/sigma_s`) |
| `gravity_omission` | `C_n_m`, `S_n_m`, degrees N_filter + 1 to N_cons | sigma_nm = sigma_n / sqrt(2n + 1), sigma_n^2 = sum_m (Cbar_nm^2 + Sbar_nm^2) of the file |
| `stations` | `stn_<name>_x/y/z` | argument |
| `range_bias` | `rbias_<name>` | argument |
| `eop` | `eop_rot_x/y/z` | argument |
| `gnss_orbit`, `gnss_clock` | `gps_<slot>_x/y/z`, `gps_<slot>_clk` | argument |
| `lunar_ephemeris` | `earth_off_*`, optionally `sun_off_*` | argument |
| `lunar_orientation` | `pa_rot_x/y/z` | argument |
| `srp`, `tide` | `srp_scale`, `k2` | argument |
| `clock_model` | e.g. `clka_<id>` | argument |

The omission rule: the file's calibrated sigmas for degrees above 20 are 3e-7 of the coefficients' own size and describe the accuracy of the estimate, not what
the filter model leaves out (see the degree-spectrum section), so the prior comes from the coefficients themselves. The sphere mean of the squared degree-n harmonic
is sigma_n^2 = sum_m (Cbar_nm^2 + Sbar_nm^2); it is spread over the 2n + 1 coefficients of the degree. This is a Kaula-type rule (variance a function of degree
only), with the degree power of the lunar field instead of Kaula's Earth law 1e-5/n^2. Partials of the acceleration with respect to coefficients above the model degree
are available (they do not depend on the model degree); an offset of such a coefficient in `params` is refused.

### Monte Carlo check of the consider covariance

Linear toy (K = 20 000): the sample covariance of the error matches P_con within 4 standard errors and the mean NEES with P_con lies in its 99 % band, with P_x alone about 20
(above it).

One-satellite orbit problem (S-ELFO 1, 2 days, Earth stations + GPS, 200 runs, `tests/test_nees.py`). **Finding:** linear consider analysis about a fixed reference stops being
self-consistent above a few centimetres of a-priori orbit error at this arc end. At the end of the arc the satellite is at perilune and the data fix one position-velocity direction
to about 1.4 cm (smallest eigenvalue of the correlation matrix of P_con 5e-7), so the second-order terms of the orbit show in that direction. An operational filter relinearises
about its estimate; the covariance results (P_x, S, P_con) do not depend on the data and are unaffected. The component-wise check |nl|/sigma_con < 0.1 does not see this; the check used is the
Mahalanobis one, the mean over runs of nl^T P_con^-1 nl <= 0.05 (nl = the truth deviation minus Phi dx0 + S_dyn dc_dyn at the arc end), i.e. a NEES bias from linearisation under 10 % of the band half-width 0.55.
Shrink ladder (prior scale of 10 m and 1 mm/s; sqrt(nl^T P_con^-1 nl) median / max over 200 runs; mean NEES at the arc end, where measured):

| prior | median | max | component max | NEES at arc end |
|---|---|---|---|---|
| 10 m, 1 mm/s | 658 | 11449 | 30.9 | not run |
| 1 m, 0.1 mm/s | 6.7 | 114 | 0.31 | not run (40-run trial: about 150) |
| 30 cm, 30 um/s | 0.61 | 9.98 | 0.033 | 12.59 |
| 10 cm, 10 um/s | 0.070 | 1.30 | 0.009 | not run |
| 3 cm, 3 um/s | 0.044 | 1.12 | 0.006 | 7.98 |

At 3 cm and 3 um/s (the prior of the test) the mean nl^T P_con^-1 nl is 0.040, the NEES with P_con is 7.85 to 8.15 at all twelve epochs (band 7.455 to 8.564 at the arc end), with P_x alone 1e3 to 4e6.
The measurements still do work at this prior: the position RSS of P_x at the arc end is 0.16 m against 23.5 m for the prior propagated to the arc end with no data (P_con: 4.67 m).
With the dynamics consider groups (srp, k2, pa_rot, earth_off) removed the Mahalanobis nonlinearity is not smaller but larger (sqrt median 4.3, max 74, arc-end NEES 256), because without
them P_con is much tighter in that direction: the dynamics groups do not create the floor of 1.1, they hide the nonlinearity of the prior errors. The floor itself is not explained.
The omission group of degrees 21 to 30 (520 coefficients) moves the position at 2 days by 0.03 m rss for one sigma of the rule above.

### Datum defect of crosslink time transfer

A two-way time transfer measures c (dt_i - dt_j): a common offset of all biases and a common rate of all drifts change no measurement. For three 2-state clocks with
no process noise and only time transfer over 2 h the information matrix of the six clock states has exactly two zero singular values (measured relative to the
largest: 7e-17 and 7e-19, limit 1e-12) and its null space is the span of (1,1,1) on the biases and (1,1,1) on the drifts (tested). This is a datum defect (nothing
in crosslink-only tracking defines the time scale), not weak observability; it ends when any clock is tied to a reference by a measurement against a clock
outside the set (a GNSS pseudorange or a ground link) or by a prior. For three satellites with orbits and crosslink ranges, the singular values of the 24 x 24 R over 2 h and
2 days (scaled) are printed by `tests/test_odts.py`: the two zero values stay, the 18 orbit and 4 remaining clock directions are determined (2 h: smallest non-zero 1.1e-7;
2 days: 1.1).

## Prediction, broadcast message and SISE

### Prediction to age of data (`odts.py`)

`OdProblem.run(..., cutoffs=[k, ...])` keeps a deep copy of the filter after the update at each cutoff epoch k (any epoch of the
grid); the filter itself is not affected. `OdProblem.predict(estimator, k, ages_s)` time-updates a copy with no measurements,
using the step quantities of the reference arcs after k (the arcs must reach the last prediction epoch; the call raises
otherwise). At age a the estimator holds P_x(a) = Phi P_x Phi^T + G G^T, S(a) = Phi S + Psi and
P_con(a) = P_x(a) + S(a) P_cc S(a)^T (the estimator equations with H = 0); `Prediction.block4(sat, "pos" | "vel")` returns the 4 x 4
block of (r, c b) or (v, c d) in m^2 or (m/s)^2. `upload_schedule` gives, for every epoch of a window, the cutoff and age of the
message a user holds when messages are built every U hours from data up to the cutoff and become valid L seconds later (age
a in [L, L + U)). Checks: the predicted clock bias variance equals sigma_b^2 + 2 a sigma_bd + a^2 sigma_d^2 + q1 a + q2 a^3/3 to 1e-14
relative; the covariance of a Monte Carlo of the same linear system (K = 20 000) agrees with P_con entry by entry within 4
standard errors at six ages up to 12 h; P_con at age 0 is bit-identical to the filter's. For a pure-clock prediction the trace of P_x is
tr P + 2 a sigma_bd + a^2 sigma_d^2 + tr Q(a) for one two-state clock: non-decreasing from a diagonal prior or for sigma_bd >= 0, but it
falls at first when bias and drift errors are anti-correlated (until a = -sigma_bd/sigma_d^2); the statement that it never decreases
holds only without that anti-correlation.

### Broadcast message (`message.py`)

The message represents the *predicted* trajectory and clock over a fit interval [t0, t0 + T]; the representation error
delta_rep = message - predicted is deterministic. It is evaluated on the reference trajectory: the estimated deviation is metres
and the fit error is a property of the orbit shape. Size of the approximation (measured): displacing the initial state by 10 m
(6, -6, 8 m) changes the maximum position residual of the S-ELFO 1 Chebyshev fits by 0.1 to 0.2 % for T = 1 h and N = 6 to 12, by 0.7 to 1 % for
N = 16 and 20 (where the residual is 0.1 mm), by below 0.05 % for T = 2 h, and the Keplerian fit by 3e-6 relative.

**Chebyshev.** Position components are Chebyshev series of degree N in x = 2 (t - t0)/T - 1; velocity is the derivative of the same
series. Interpolation at the N + 1 first-kind Chebyshev nodes (used for the rate test) or least squares on M >= 3 N samples (used for
the tables); the clock is a degree-2 polynomial about t0 + T/2. *Convergence rate.* r(t) of a Kepler orbit is singular where
dt/dE = 0, i.e. 1 - e cos E = 0, E* = i y with cosh y = 1/e; Kepler's equation gives t* - t_p = i (y - e sinh y)/n = i tau (2902.4 s for
a = 9750.7 km, e = 0.67207). For an interval of half-width h about perilune the singularity is at z = i tau/h and the Bernstein-ellipse
parameter is rho = |z + sqrt(z^2 - 1)| = tau/h + sqrt((tau/h)^2 + 1): 3.510, 2.091, 1.481, 1.304 for h = 1800, 3600, 7200,
10 800 s (Trefethen 2013, chapter 8). The singularity is a square-root branch point (dt/dE = 0), and a function with an
(z - z*)^(1/2) singularity on the ellipse has Chebyshev coefficients of order N^(-3/2) rho^(-N); the maximum error therefore behaves like
C N^(-3/2) rho^(-N), and the slope of ln(err) + 1.5 ln N against N is -ln rho, whereas the plain log-slope is 11 to 16 % steeper. The
derivative (velocity) multiplies the tail coefficients by k^2 at the interval ends, so err_v ~ N^(1/2) rho^(-N). Measured, with the N range
fixed by the rule "error from 100 times the rounding floor up to 1e2 km (1 km/s)": see the test output; the corrected slopes divided by
-ln rho are 0.98 (position) and 1.00 (velocity) for every h, the plain ones 1.13 and 0.95.

**Keplerian plus corrections.** The inertial analogue of the GPS LNAV ephemeris (IS-GPS-200, Table 20-III parameters and Table 20-IV user
algorithm with the Earth rotation rate set to zero): sqrt(A), e, i0, Omega0, omega, M0, Delta n, IDOT, OMEGADOT, Cuc, Cus, Crc, Crs, Cic,
Cis, referenced to t0 + T/2, GM of the Moon from DE440 (4902.80012 km^3/s^2; the force model's GRGM1200A value differs by 2.4e-8
relative, absorbed by Delta n and sqrt(A)). The ICD text was not read (the document could not be fetched): the algorithm was written from
memory, and the tests check it only through consistency (the analytic velocity against central differences, exact reproduction of a Kepler
orbit); the revision is therefore unverified. Fit: nonlinear least squares (`scipy.optimize.least_squares`, `dogbox`, complex-step
Jacobian) to the positions, in two stages (six elements from the osculating state, then all 15 parameters). The 15 parameters are nearly
degenerate over an hour of an eccentric orbit (singular values of the scaled Jacobian down to 3e-8); the default solvers (`trf`, `lm`) stall,
and from the osculating start `dogbox` also stalls on a few S-ELFO windows of one hour. `restarts=k` then retries from `k` randomly
perturbed (1e-3 relative, fixed seed) element sets and keeps the converged fit of least cost (2 of 192 fits). Velocity is the analytic
derivative of the user algorithm.

**Clock conventions.** The predicted clock is the estimated clock-model mean (linear) plus tau - TCL along the reference trajectory. *User*
(GNSS-like): the user adds -2 r.v/c^2 computed from the broadcast ephemeris and the polynomial fits the rest. *Polynomial*: the polynomial
fits the whole predicted clock. With a good ephemeris the user convention is better by orders of magnitude on long intervals
(S-ELFO 1, T = 4 h, N = 20: 0.23 ns against 19 ns), because -2 r.v/c^2 carries the periodic term; with a poor ephemeris the error of r.v
dominates (S-ELFO 1, T = 6 h, N = 6: 144 ns against 34 ns) and the polynomial convention is better. The 0.7 to 1.7 ns residual between the full-model
periodic term and -2 r.v/c^2 is a slowly varying function over one hour and is absorbed by the quadratic in the short windows.

**Residual tables.** Fit windows start every hour for 24 h (all orbit phases); the residual is evaluated every 10 s inside each window; the
fit uses every third point. Position and velocity residuals are 3-D norms. Generated by `scripts/message_tradeoff.py`.

**S-ELFO satellite 1**

| T [h] | message | N | pos max [m] | pos rms [m] | vel max [mm/s] | vel rms [mm/s] | clock max, user relativity [ns] | clock rms, user [ns] | clock max, in polynomial [ns] | clock rms, in polynomial [ns] |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Chebyshev | 6 | 104 | 8.4 | 1.84e+03 | 89.2 | 0.114 | 0.00539 | 0.658 | 0.0524 |
| 1 | Chebyshev | 8 | 4.7 | 0.385 | 145 | 5.62 | 0.00981 | 0.000302 | 0.658 | 0.0524 |
| 1 | Chebyshev | 10 | 0.22 | 0.0192 | 11 | 0.359 | 0.000786 | 9.67e-05 | 0.658 | 0.0524 |
| 1 | Chebyshev | 12 | 0.0104 | 0.00101 | 0.818 | 0.0232 | 0.000957 | 9.7e-05 | 0.658 | 0.0524 |
| 1 | Chebyshev | 16 | 0.000138 | 1.07e-05 | 0.0105 | 0.000245 | 0.000981 | 9.69e-05 | 0.658 | 0.0524 |
| 1 | Chebyshev | 20 | 8.16e-05 | 5.87e-06 | 0.00469 | 0.000147 | 0.000982 | 9.69e-05 | 0.658 | 0.0524 |
| 1 | Keplerian | - | 2 | 0.198 | 12.6 | 1.17 | 0.00124 | 0.000105 | 0.658 | 0.0524 |
| 2 | Chebyshev | 6 | 6.98e+03 | 503 | 5.55e+04 | 2.51e+03 | 4.67 | 0.159 | 5.52 | 0.467 |
| 2 | Chebyshev | 8 | 1.1e+03 | 72.9 | 1.46e+04 | 499 | 1.29 | 0.0331 | 5.52 | 0.467 |
| 2 | Chebyshev | 10 | 179 | 11.6 | 3.69e+03 | 102 | 0.322 | 0.00667 | 5.52 | 0.467 |
| 2 | Chebyshev | 12 | 29.7 | 1.95 | 897 | 21 | 0.0674 | 0.0014 | 5.52 | 0.467 |
| 2 | Chebyshev | 16 | 0.826 | 0.061 | 49.2 | 0.913 | 0.00598 | 0.000519 | 5.52 | 0.467 |
| 2 | Chebyshev | 20 | 0.0242 | 0.00205 | 2.5 | 0.0399 | 0.00422 | 0.000515 | 5.52 | 0.467 |
| 2 | Keplerian | - | 31.7 | 3.49 | 139 | 10.3 | 0.00975 | 0.000757 | 5.52 | 0.467 |
| 4 | Chebyshev | 6 | 1.1e+05 | 1.16e+04 | 4.11e+05 | 2.67e+04 | 55.4 | 2.78 | 18.9 | 2.2 |
| 4 | Chebyshev | 8 | 3.66e+04 | 3.45e+03 | 2.26e+05 | 1.08e+04 | 30.4 | 1.16 | 18.9 | 2.2 |
| 4 | Chebyshev | 10 | 1.27e+04 | 1.11e+03 | 1.19e+05 | 4.44e+03 | 15.8 | 0.436 | 18.9 | 2.2 |
| 4 | Chebyshev | 12 | 4.53e+03 | 377 | 6.04e+04 | 1.85e+03 | 7.61 | 0.17 | 18.9 | 2.2 |
| 4 | Chebyshev | 16 | 601 | 47.9 | 1.46e+04 | 324 | 1.52 | 0.0299 | 18.9 | 2.2 |
| 4 | Chebyshev | 20 | 81.5 | 6.68 | 3.29e+03 | 58.1 | 0.234 | 0.00464 | 18.9 | 2.2 |
| 4 | Keplerian | - | 395 | 50.8 | 924 | 72 | 0.0552 | 0.00533 | 18.9 | 2.2 |
| 6 | Chebyshev | 6 | 3.53e+05 | 4.8e+04 | 8.67e+05 | 7.03e+04 | 144 | 7.29 | 34.3 | 4.91 |
| 6 | Chebyshev | 8 | 1.5e+05 | 1.89e+04 | 6.11e+05 | 3.7e+04 | 99.8 | 4.79 | 34.3 | 4.91 |
| 6 | Chebyshev | 10 | 6.65e+04 | 8.01e+03 | 4.04e+05 | 1.98e+04 | 69.6 | 2.89 | 34.3 | 4.91 |
| 6 | Chebyshev | 12 | 3.14e+04 | 3.57e+03 | 2.67e+05 | 1.08e+04 | 44.3 | 1.42 | 34.3 | 4.91 |
| 6 | Chebyshev | 16 | 7.35e+03 | 781 | 1.11e+05 | 3.25e+03 | 16.5 | 0.394 | 34.3 | 4.91 |
| 6 | Chebyshev | 20 | 1.78e+03 | 186 | 4.36e+04 | 993 | 5.47 | 0.115 | 34.3 | 4.91 |
| 6 | Keplerian | - | 1.68e+03 | 210 | 3.12e+03 | 193 | 0.189 | 0.0144 | 34.3 | 4.91 |

**CLFO satellite 1**

| T [h] | message | N | pos max [m] | pos rms [m] | vel max [mm/s] | vel rms [mm/s] | clock max, user relativity [ns] | clock rms, user [ns] | clock max, in polynomial [ns] | clock rms, in polynomial [ns] |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Chebyshev | 6 | 0.00435 | 0.00107 | 0.0742 | 0.0115 | 0.000426 | 0.000111 | 0.000411 | 9.61e-05 |
| 1 | Chebyshev | 8 | 0.000716 | 0.000121 | 0.0171 | 0.00118 | 0.000428 | 0.000111 | 0.000411 | 9.61e-05 |
| 1 | Chebyshev | 10 | 0.000461 | 7.21e-05 | 0.0143 | 0.000827 | 0.000428 | 0.000111 | 0.000411 | 9.61e-05 |
| 1 | Chebyshev | 12 | 0.00032 | 4.77e-05 | 0.0124 | 0.000625 | 0.000428 | 0.000111 | 0.000411 | 9.61e-05 |
| 1 | Chebyshev | 16 | 0.000178 | 2.47e-05 | 0.00952 | 0.00041 | 0.000428 | 0.000111 | 0.000411 | 9.61e-05 |
| 1 | Chebyshev | 20 | 0.000113 | 1.43e-05 | 0.00821 | 0.000305 | 0.000428 | 0.000111 | 0.000411 | 9.61e-05 |
| 1 | Keplerian | - | 0.0261 | 0.00542 | 0.151 | 0.0281 | 0.000428 | 0.000111 | 0.000411 | 9.61e-05 |
| 2 | Chebyshev | 6 | 0.517 | 0.128 | 4.26 | 0.714 | 0.00323 | 0.000861 | 0.00316 | 0.000743 |
| 2 | Chebyshev | 8 | 0.00406 | 0.000459 | 0.0574 | 0.00305 | 0.00314 | 0.000862 | 0.00316 | 0.000743 |
| 2 | Chebyshev | 10 | 0.00134 | 0.000263 | 0.0292 | 0.00158 | 0.00314 | 0.000862 | 0.00316 | 0.000743 |
| 2 | Chebyshev | 12 | 0.00133 | 0.000201 | 0.0379 | 0.0016 | 0.00314 | 0.000862 | 0.00316 | 0.000743 |
| 2 | Chebyshev | 16 | 0.000602 | 9.56e-05 | 0.0242 | 0.000872 | 0.00314 | 0.000862 | 0.00316 | 0.000743 |
| 2 | Chebyshev | 20 | 0.000372 | 5.34e-05 | 0.018 | 0.000648 | 0.00314 | 0.000862 | 0.00316 | 0.000743 |
| 2 | Keplerian | - | 0.441 | 0.0839 | 1.22 | 0.218 | 0.00313 | 0.000862 | 0.00316 | 0.000743 |
| 4 | Chebyshev | 6 | 66.3 | 16 | 265 | 44.8 | 0.0422 | 0.00722 | 0.0217 | 0.00512 |
| 4 | Chebyshev | 8 | 0.523 | 0.0886 | 3.43 | 0.349 | 0.0216 | 0.00589 | 0.0217 | 0.00512 |
| 4 | Chebyshev | 10 | 0.00983 | 0.00189 | 0.094 | 0.00821 | 0.0213 | 0.00588 | 0.0217 | 0.00512 |
| 4 | Chebyshev | 12 | 0.00535 | 0.00116 | 0.0601 | 0.00409 | 0.0213 | 0.00588 | 0.0217 | 0.00512 |
| 4 | Chebyshev | 16 | 0.00355 | 0.000506 | 0.0873 | 0.00295 | 0.0213 | 0.00588 | 0.0217 | 0.00512 |
| 4 | Chebyshev | 20 | 0.00183 | 0.000291 | 0.0382 | 0.00171 | 0.0213 | 0.00588 | 0.0217 | 0.00512 |
| 4 | Keplerian | - | 7.19 | 1.35 | 8.78 | 1.71 | 0.0213 | 0.00588 | 0.0217 | 0.00512 |
| 6 | Chebyshev | 6 | 1.07e+03 | 261 | 2.81e+03 | 488 | 0.341 | 0.0614 | 0.0554 | 0.0136 |
| 6 | Chebyshev | 8 | 17.5 | 2.95 | 74.8 | 7.72 | 0.0588 | 0.0154 | 0.0554 | 0.0136 |
| 6 | Chebyshev | 10 | 0.541 | 0.0994 | 3.44 | 0.34 | 0.05 | 0.0152 | 0.0554 | 0.0136 |
| 6 | Chebyshev | 12 | 0.0281 | 0.00396 | 0.257 | 0.0161 | 0.0504 | 0.0152 | 0.0554 | 0.0136 |
| 6 | Chebyshev | 16 | 0.00664 | 0.00131 | 0.0803 | 0.00389 | 0.0503 | 0.0152 | 0.0554 | 0.0136 |
| 6 | Chebyshev | 20 | 0.00485 | 0.000982 | 0.0976 | 0.00377 | 0.0503 | 0.0152 | 0.0554 | 0.0136 |
| 6 | Keplerian | - | 35.4 | 7.08 | 25.5 | 5.5 | 0.0503 | 0.0152 | 0.0554 | 0.0136 |

Smallest N with a maximum position residual below 1 cm, 10 cm and 1 m (Chebyshev; "K" where the Keplerian message also meets it):
S-ELFO 1: 1 cm: T = 1 h N = 16, none for T >= 2 h up to N = 20; 10 cm: 1 h N = 12, 2 h N = 20; 1 m: 1 h N = 10, 2 h N = 16, none for T >= 4 h.
CLFO 1: 1 cm: 1 h N = 6, 2 h N = 8, 4 h N = 10, 6 h N = 16; 10 cm: 1 h N = 6 (K), 2 h N = 8, 4 h N = 10, 6 h N = 12; 1 m: 1 h N = 6 (K),
2 h N = 6 (K), 4 h N = 8, 6 h N = 10. The Keplerian message misses 1 m on S-ELFO for T >= 2 h (31.7 m at 2 h, 395 m at 4 h) and on CLFO for T >= 4 h.
The Chebyshev and Keplerian S-ELFO residuals are dominated by perilune, where the position moves by thousands of km in an hour.

### SISE (`sise.py`)

**Definition** (LSIS-AFS v1.0, 29 January 2025, sections 2.2.1 to 2.2.3, read online): SISE_pos = sqrt((x - x~)^2 + (y - y~)^2 + (z - z~)^2 + (c t - c t~)^2)
(tilde: broadcast), SISE_vel the same with the derivatives, and the requirement: "the 95th percentile of the time series of instantaneous SISE values
over a 24 hours period", SISE pos <= 40 m (95%) (LSIS-TBC-2001) over 24 h (LSIS-TBC-2002); SISE vel <= 1 cm/s (95%) (LSIS-TBC-2003) over 24 h
(LSIS-TBC-2004). Both numbers and both durations are marked TBC. The document describes the definition as one that "establishes an upper bound on
the error experienced at user level that is the result of the projection of the SISE onto the user-to-LNSP node direction" (see the bound below).

**Covariance analysis.** delta(t) = eps(t) + delta_rep(t), eps ~ N(0, P4(t)), P4 the 4 x 4 block of P_con for (r, c b) or (v, c d) and delta_rep the
deterministic representation error. SISE(t)^2 is a quadratic form in Gaussians (generalised non-central chi-square). In a covariance analysis the time
series is random, so the reported statistic is the 95th percentile of the **time mixture** F(s) = (1/W) sum_t P(SISE(t) <= s): the 95th
percentile of the time series pooled over realisations. It is not the time average of per-epoch percentiles and not the percentile of a single realisation.

**Imhof.** With the eigen-decomposition P4 = V diag(lambda) V^T and m = V^T mean, Imhof (1961, Eq. 3.2, written from memory and verified against closed forms and
sampling) gives P(Q > x) = 1/2 + (1/pi) int_0^inf sin theta(u)/(u rho(u)) du with theta = (1/2) sum [arctan(lambda_j u) + m_j^2 u/(1 + lambda_j^2 u^2)] - x u/2 and
rho = prod (1 + lambda_j^2 u^2)^(1/4) exp((1/2) sum m_j^2 lambda_j u^2/(1 + lambda_j^2 u^2)). It is evaluated on [0, U] (quad on panels, or Gauss-Legendre panels) plus two terms of the
asymptotic tail; eigenvalues below 1e-12 of the largest are exact zeros (a deterministic shift). Accuracy: 1e-13 against the central and non-central chi-square CDF, 4e-12 in the worst
two-dimensional small-x case; quad and Gauss-Legendre agree to 1e-10. The mixture quantile is found with Brent's method on the averaged CDF.

**Line of sight.** User at u on the lunar surface (spherical Moon of 1737.4 km), a_hat the unit vector from the user to the satellite, the user range error is
e = a_hat . delta r - c delta t (a broadcast transmit time too late by delta t shortens the apparent travel time by delta t). Under the Gaussian model e ~ N(a . mean, a^T P4 a),
a = (a_hat, -1). The satellite is visible at 5 degrees elevation (local vertical along the user position vector), which also clears the Moon for a sphere. The reported
statistic is the 95th percentile of |e| pooled over all visible (epoch, user) pairs with equal weight, and per epoch the largest over users of the per-user 95th percentile.

**The bound.** By Cauchy-Schwarz, |a . delta| <= |a| |delta| = sqrt(2) SISE_pos (|a|^2 = 2), with equality iff delta is parallel to a: delta r along a_hat and c delta t = -|delta r|. So the 4-D norm
is not an upper bound of the user range error in general. With p = a_hat . delta r and q = c delta t, |p - q| <= SISE_pos holds iff 2 p q >= -|delta r_perp|^2 (delta r_perp
perpendicular to a_hat); it is true whenever the clock error is zero or p and q have the same sign. The LSIS-AFS statement therefore holds under that condition only. Tested: a hand case
attains sqrt(2) to 1e-14, 20 000 random cases never exceed it, and the exact condition is reproduced on the random cases.

## Studies: scenario and methods

This chapter states the models and the statistics of the studies (`scripts/`, results in `results/`). The experiments use the
estimator, prediction and SISE of the previous chapters on one common scenario. Where a number is an assumption or could not be verified it is
marked "assumption" or "unverified" next to the number. Results and their discussion are in `results/summary.md` and the per-experiment files
`results/sise_vs_age/sise_vs_age.md`, `results/error_budget/error_budget.md`, `results/frames_time/frames_time.md`, `results/clock_cadence/clock_cadence.md`, `results/crosslink_observability/crosslink_observability.md`, `results/design_comparison/design_comparison.md`.

### Scenario (`scenario.py`)

The standard scenario is six satellites of one design, a data arc of 3 d on a 60 s grid, and covariance prediction to ages of 0 to 24 h from the
cutoff. State per satellite: orbit (6), clock (2, class from `clocks.CLOCK_CLASSES`) and the SRP scale `srp_scale_<sat>` (estimated, prior 0.2, an
assumption). Prior 1 km and 1 m/s per axis, clock 1 us and 1e-10: weak, so the data determine the state within the first hours and the covariance at
the cutoff does not depend on it. Check (S-ELFO, Earth stations, RAFS, six satellites): scaling the prior by 0.1 or by 10 changes the satellite position RSS and the
clock sigma of P_con at 0, 1, 6, 12 and 24 h of age by at most 9.5e-6 and 9e-8 relative (prior x 0.1) and 9.5e-8 and 9e-10 (prior x 10). Filter gravity
to degree 20. Scripts call `scenario.limit_threads(1)` before any computation: with the default multi-threaded BLAS and several processes on one machine the
square-root filter steps were about 300 times slower.

**Per-satellite SRP scale.** `srp_scale_<sat>` is the SRP scale of one satellite; the sensitivity of its own reference arc is d x / d eta, the Psi (consider) or Phi
(estimated) columns of all other satellites are zero; the shared `srp_scale` and per-satellite names cannot be combined. `odts.satellite_force_params`
maps a parameter mapping to the one a satellite's force model sees (truth runs).

**Architectures.** Earth stations: three DSN 34 m stations, 10 deg mask, pass schedule of 8 h per satellite and day, two-way range (1 m), range rate (0.1 mm/s at 60 s)
and ground time transfer. GPS: L1 C/A pseudoranges at the nominal link budget (option `shortfall_db`), satellite clock = receiver clock. Crosslinks: range (0.3 m) and
time transfer. Lunar station: one station at 89.5 deg S, range, range rate and time transfer. Combinations are joined with `+`. Crosslinks alone have a
datum defect: the common clock offset and rate are held only by their prior (a prior of 1 us on the clock offset is 300 m).

**Ground time transfer.** Value c dt_sat [km] at the epochs of the station's range measurements, sigma 1 ns (assumption; no source with a lunar-distance
figure was found), the station clock is the time reference (zero error), no dependence on the orbit (a two-way link cancels the geometric delay to first
order; Sagnac and relativistic terms assumed calibrated). Two-way ranging alone does not observe the satellite clock, so without this link the Earth and lunar stations leave the
clock at its prior.

**Lunar station.** The `estimate` option moves named consider groups or parameters into the estimated state with the group sigma as prior; the default is
`estimate=("lunar_station",)`: the three position offsets of the polar station are estimated (prior 10 m per axis, assumption) and its range bias stays considered.
Names that no measurement reaches are skipped, so the results with Earth stations alone and with crosslinks alone are bit-identical to those with `estimate=()`. The treatment matters a great deal for any
architecture with the lunar station, because the estimator ignores consider parameters (it is not a Schmidt-Kalman filter) and a heavily weighted biased data type is not
down-weighted: S-ELFO, RAFS, all four links, SISE_pos 95% pooled over 0 to 24 h, 5.92 m with the station estimated and 46.0 m with the 10 m offset considered
(Earth stations alone 8.64 m, Earth + crosslinks 5.76 m, same estimator settings). Every experiment with the lunar station depends on the assumed lunar-station sigma.

**Physical consider groups.** Sigmas and sources are in the table below (`scenario.PHYSICAL_SOURCES`, `scenario.physical_groups`). Values marked
"assumption" or "unverified" have no verified source.

| group | parameters | sigma | source and status |
|---|---|---|---|
| `gravity_commission` | `C_n_m`, `S_n_m`, degrees 2..20 | GRGM1200A file sigmas, factor 1.0 | PDS label (gggrx_1200a_sha.lbl): "The uncertainties are calibrated (the formal uncertainties multiplied by a factor of 1.635)"; the factor is already in the file, so no extra factor. Goossens et al. 2020 itself was not read |
| `gravity_omission` | degrees 21..30 | sigma_n / sqrt(2n+1) from the degree power of the file | our rule (see "Degree spectrum" above). Degrees 31..50 are not considered: RMS acceleration 1.9e-11 m/s^2 at 2847.8 km against 3.17e-9 m/s^2 for degrees 21..30 |
| `lunar_ephemeris` | `earth_off_*`, `sun_off_*` | RMS over 2026-03-01 + 4 d of DE421 - DE440 per MCI axis (proxy): Earth 1.651, 3.076, 1.193 m; Sun 21.1, 134.3, 165.5 m | computed from the kernels (`ephemeris_proxy`). The Sun-relative values are large because they include the heliocentric ephemeris difference. A year later: Earth 3.29, 1.08, 0.57 m; Sun 16, 129, 168 m (epoch dependent) |
| `lunar_orientation` | `pa_rot_*` | RMS of the DE421 - DE440 MOON_PA rotation angles: 0.0588, 0.851, 0.262 urad (proxy). A year later 0.019, 0.760, 0.384 urad | computed from the kernels |
| `stations` | `stn_DSS-*_x/y/z`, `stn_LSP_x/y/z` | DSN 5 cm per axis; lunar station 10 m per axis | DSN: 810-005 module 301 Rev. P, Table 2 note 1 (3 cm 1-sigma per coordinate) and Table 7 (0.029-0.036 m per axis, growing to as much as 0.1 m); 5 cm lies between them. Lunar station: assumption (pre-surveyed site) |
| `eop` | `eop_rot_x/y/z` | 0.07, 0.07, 0.345 mas | unverified, secondary: USNO Bulletin A rapid solution against the IERS C04 series, standard deviations 0.07 mas (pole) and 0.023 ms (UT1), from a search summary of a 2002 USNO report. Not a prediction error, but the kernel covers the measured part at this epoch |
| `range_bias` | `rbias_<station>` | DSN 1 m; lunar station 1 m | DSN: Border and Paik (2009), IPN Progress Report 42-177, "accuracy on the order of 1 m for line-of-sight distance". Lunar station: assumption |
| `gnss_orbit`, `gnss_clock` | `gps_<slot>_x/y/z`, `gps_<slot>_clk` | 0.5 m per axis, isotropic; 1.5 ns | assumption for both (no radial/along/cross split found, no published SISRE value verified). The GPS SPS Performance Standard (2020) bounds the 95% signal-in-space URE at 7.0 m: a requirement, not an error estimate (from the gps.gov summary; the performance-analysis PDF returned 404) |
| `tide` | `k2` | 1e-5 | PDS label (k2 = 0.024133 +/- 0.000010), `constants.K2_MOON_SIGMA` |
| `clock_model` | `clka_<sat>` | drift-rate sigma: CSAC 3.47e-16 /s (datasheet aging), PHM 1.16e-20 /s (datasheet), USO 1.16e-17 /s (1e-12 per day), RAFS 1.16e-18 /s (1e-13 per day) | `clocks.py`; the USO and RAFS values are assumptions. The Safran RAFS datasheet gives a typical drift below 1e-10 per year (about 2.7e-13 per day), so the RAFS prior is about 2.7 times optimistic: the RAFS results at long ages (where the clock-model term leads, e.g. 24 h) are correspondingly optimistic; not rerun |
| SRP scale (estimated) | `srp_scale_<sat>` | prior 0.2 | assumption |
| state priors | | 1 km, 1 m/s, 1 us, 1e-10 | scenario definition (weak; see the prior check above) |

Not verified at all: the DSN and EOP figures beyond what is stated, the GPS values, and the RAFS and USO drift rates. Every row marked assumption or unverified is open.

The DE421 - DE440 differences are a proxy: they measure how much the products changed between 2008 and 2020, not how wrong DE440 is now, and a year later
the Earth values change by a factor of up to 3 (the table is epoch dependent). Consider parameters are one constant draw over the arc.

**Simplifications.** Instantaneous geometry (no light time); consider parameters constant over the arc; ground time transfer independent of the orbit and referenced to the station
clock; white independent measurement noise with the sigmas of `measurements.py` (range 1 m, range rate 0.1 mm/s, crosslink 0.3 m); no orbit process noise by default;
the representation error is the one of the reference trajectory.

**SISE statistics.** The stored covariances are 8 x 8 per satellite and age (r, v, c b, c d) in SI units for P_x, P_con and the contribution of every group, and the
deterministic representation error of the message (default Chebyshev, S-ELFO T = 1 h, N = 16, CLFO T = 1 h, N = 6: the smallest with a 1 cm maximum
residual in the trade-off table). The 95th percentile is the time-mixture percentile over a window of ages and the satellites, by sampling, with the exact
Imhof value on a subsample as a check (S-ELFO, RAFS, message included, 24-epoch subsample: agreement within 0.02 m for Earth stations and 0.03 m for Earth + crosslinks).

### SISE against age, error budget and design comparison

Source: `scripts/sise_vs_age.py`, `scripts/error_budget.py`; results in `results/sise_vs_age/sise_vs_age.md`, `results/error_budget/error_budget.md`, `results/design_comparison/design_comparison.md`.

#### Statistic

The SISE_pos and SISE_vel percentiles are the 95th percentile of the time mixture of the 4-D SISE (position or velocity error plus c times the clock error or drift error) over the
satellites and a window of ages [0, U) after the cutoff, equal weights, with the representation error of the message as the mean (`ScenarioResult.sise_percentile`, sampling estimator
with 4000 draws per epoch; the exact Imhof mixture on 16 epochs is stored as a check). An upload every U hours is represented by the window [0, U): in the long run the message in use has
every age in [0, U) with equal probability. Every upload is assumed to be built from a data arc identical to the one ending at the cutoff (same length and geometry); upload delay is not modelled.
The headline window is U = 6 h; 10, 12 and 24 h are also stored.

#### Line of sight

Users: Fibonacci-lattice points of the south-polar cap (latitude <= -80 deg) and of the whole sphere, on the mean-radius sphere, rotated to the ICRF with the ME frame of the DE440 kernels;
elevation mask 5 degrees. The user range error is a . delta with a = (unit vector user to satellite, -1), and the percentile pools all visible (satellite, epoch, user) triples with equal weight.
Satellite positions are the reference trajectories propagated with the degree-20 filter model. For the velocity the same projection of (dv, c d(dt)/dt) is used; the rotation of the line of sight during the error is neglected.

#### Waterfall

P_con(a) = P_x(a) + sum_g C_g(a) is an exact identity of the stored covariances. The measurement-noise-only step is P_x of a run with the clock process noise off (only the lunar-station group
kept, because P_x does not depend on the consider groups: checked to 1e-6 relative). The SISE percentile of each cumulative covariance is computed at a single age (exact Imhof mixture over the satellites).
The percentile is not additive; the additive companion is the mean over satellites of tr(P4) with P4 the 4 x 4 block of (r, c dt), plus the mean of the squared representation error.

#### Caveat on the lunar_ephemeris group

The `lunar_ephemeris` consider group (`earth_off`, `sun_off`, per-axis RMS of the DE421 - DE440 difference, constant over the arc) is pessimistic for Earth-station tracking. Per the frame and time-scale study
(part a(ii) below) the true difference is almost transverse to the Earth-Moon line: 0.085 m RMS along the line of sight against a 3.6 m norm, since both ephemerides are fitted to lunar laser ranging. Earth-station ranges see only the line-of-sight part, and the isotropic constant-offset group puts about 0.94 m RMS along it. For Earth stations alone, that study finds SISE_pos 0.44 m for the true
time-varying difference through the same filter (Earth + crosslinks: 0.30 m) against 7.5 m (4.0 m) for its arc-mean constant offset. So wherever `lunar_ephemeris` is a leading term in the SISE-against-age and error-budget tables,
this proxy overstates the line-of-sight error for Earth tracking by roughly an order of magnitude. The SISE without the group is given next to each total in `results/error_budget/error_budget.md`, computed from the same runs by switching the group off.

### Frame, ephemeris and time-scale study

Source: `scripts/frames_time.py`, `src/lunar_odts/lunar_time.py`; results in `results/frames_time/frames_time.md`.

#### DE421 against DE440 (a proxy)

The difference between the DE421 and DE440 products (Earth and Sun positions relative to the Moon, MOON_PA orientation) is used as a proxy for
ephemeris and orientation error. It measures how much the products changed between DE421 (fitted to data ending in 2008) and DE440,
not how wrong DE440 is now, and is probably pessimistic for that purpose. Only one kernel set is loaded at a time (`spice.kernel_set`).
The orientation difference is M = R_DE421 R_DE440^T = I + [theta x] (R: J2000 to MOON_PA), theta = vee of the skew part, in PA axes. The
displacement of a point at r_pa in a body-fixed frame is |(M - I) r_pa|; accelerations are compared as the difference of the force-model acceleration at the
same inertial state with the two sets (third body only, field orientation only, full model).
Orbit-determination equivalent: the truth-minus-operator offsets (earth_off, sun_off, pa_rot of the consider vector, DE440 minus DE421) are applied as a
time-varying deterministic input to the filter that ignores them: the true deviation evolves with Psi_k c_k per step, the residuals are y_k = H_x delta_k + H_c c_k, and the
square-root filter of the scenario run processes them; the error x_hat - delta is deterministic and enters the 4-D SISE norm. The constant-offset consider approximation is
the covariance of the RMS-sigma groups. With a constant c this reproduces -S c of the estimator exactly, and the error equations are linear: the error for the time-varying difference
equals the error for its arc mean plus the error for the variation about the mean (asserted in the script to 1e-13 m).

#### Mean-Earth read as principal-axis frame

Constant rotation R (PA to ME) from the frame kernel of the set (0.028863 deg, 875.2 m at R = 1737.4 km). A broadcast position in PA read as ME has the error
(R - I) r_sat, norm 2 |r| sin(theta/2) at most; the reverse confusion has the identical norm. The user range error uses the line of sight of `sise.los_geometry`.

#### Periodic relativistic clock term

Closed form -2 r.v/c^2 (`relativity.keplerian_periodic_term`, amplitude 2 sqrt(mu a) e/c^2) evaluated on the numerically propagated state; the message clock is a degree-2
polynomial fitted by least squares to 60 s samples of each message interval (as `message._fit_clock`); the "user" convention fits the clock minus the term. The filter's own response to an
omitted term (the unmodelled periodic clock would partly go into the orbit and clock estimates) is not simulated; only the message-fit stage is.

#### Lunar time definitions (`lunar_time.py`)

Each definition is described by its reading minus the reading of TCL at the same satellite event, D [s]; the error between operator definition A and user definition B is D_B - D_A.
Scales are synchronised at the start of the evaluation window. TCL: D = 0 (adopted). TL2: TL = TCL - L_L (TCL - T_sync), L_L = GM/(R c^2) = 3.14e-11 (GM DE440, R = 1737.4 km; 2.71 us/day; the formula is the one given for option 2, the source was not read).
TL3: the same with the mean rate of TCL against TDB, 6.798355238e-10 (LTE440, 58.7 us/day). A value of about 56 us/day is also quoted for a clock on the selenoid against one on the geoid (Ashby and Patla 2024, 56.02 us/day, from a secondary record); it equals this value minus L_L. Which of the two the third option of Defraigne et al. (arXiv:2511.02709, abstract only read) means is unverified. TCL without the Earth tide: D = -integral U_tid,Earth/c^2 dt along each orbit. Without the position term:
D = + v_M . r/c^2 (Moon barycentric velocity v_M, satellite position r relative to the Moon). TDB at the satellite: the TDB - TCL offset of the Moon's centre plus the same position term.
Common mode = mean over the satellites at each epoch (a real user would use the visible ones); differential = the remainder. "After the message fit" = residual of the degree-2 polynomial fitted over each message interval; the position term has no constant.
The error of the periodic term is evaluated for one 24 h window of the 14-day arc at epoch 2026-03-01; some quantities (TCL against TDB) depend on the epoch.

### Clock class against update cadence

Source: `scripts/clock_cadence.py`; results in `results/clock_cadence/clock_cadence.md`, `results/clock_cadence/tables.md`.

Upload cadence U and latency L: the message in use has age uniform on [L, L + U); SISE_pos and SISE_vel are the 95th percentile of the time mixture over those ages, six satellites and the cutoffs of a 24 h window after a 3-day filter arc (scenario module covariances, representation error of the default message included). Clock-only and orbit-only values keep the clock element c b (c d) or the orbit elements of the 4-vector; they are not additive. The maximum cadence is the largest tested U (1, 2, 3, 4, 6, 8, 12, 24 h) such that it and every smaller tested U meet the limit; "24 h (all tested)" is a lower bound. Cutoffs are every 2 h (12 cutoffs), so cadences come from one run per (architecture, clock) by pooling over message cutoffs, not from cutoffs at multiples of U. Details, limits and the comparison with ATLAS: `results/clock_cadence/clock_cadence.md`.

### Crosslink-only observability and the NRHO spacecraft

Source: `scripts/crosslink_observability.py`, `src/lunar_odts/nrho.py`; results in `results/crosslink_observability/crosslink_observability.md`.

#### Observability method

For a set of satellites tracked only by crosslinks (two-way range and two-way time transfer, 0.3 m each, 60 s grid), with
two-state clocks without process noise and no prior, the information of the data alone is mapped to the first epoch,

    Lambda_0 = sum_j Phi(t_j, t_0)^T H_j^T W_j^-1 H_j Phi(t_j, t_0),

where Phi is the state transition matrix of all orbit and clock states (clocks: phase and frequency; orbit: filter force model,
degree-20 field, Earth, Sun, solar radiation pressure and solid tide). The square-root information filter (no prior, infinite
prior sigma) gives R_k at epoch k with R_k^T R_k = information at k; R_0 = R_k Phi(t_k, t_0) then has R_0^T R_0 = Lambda_0.
The SVD of R_0 is taken in scaled coordinates x_s = x / sigma with sigma = 1 km and 1 m/s per orbit axis, 1 microsecond and
1e-10 for the clock phase and frequency (the nominal prior of the standard scenario). **Singular values depend on this
scaling**; the fractions, the implied rotation sigmas (physical units) and the null space do not. The singular values reported
are those of R_0, the square roots of the eigenvalues of Lambda_0. The filter result is checked against the SVD of the
stacked whitened measurement matrix (agreement 3e-10 relative over a dynamic range of 3e7).

Datum: two-way time transfer measures clock differences only, so the common clock phase and the common clock frequency of all
satellites are exactly unobservable: two zero singular values (relative to the largest, at most 2e-16 in the crosslink observability table), with
the null space equal to the span of these two directions (sine of the angle at most 4e-11). This is a datum defect, not weak
observability.

Rigid rotations: the perturbation of all satellites (and of the NRHO spacecraft where present) (dr, dv) = (e_k x r, e_k x v) about the
Moon, k = x, y, z (MCI axes); a common size change (dr, dv) = (r, -v/2), an arbitrary choice. A direction is classified by the fraction of the
unit singular vector in the span of the three rotations (an orthonormal basis of the scaled modes), in the size mode (after
removing the rotations), in the clock states, and the rest. The implied sigma of the rotations is the covariance of the least-squares fit
of a rotation to the position errors of the (pseudo-inverse) covariance of the observable directions, (G^T G)^-1 G^T P_rr G (G^T G)^-1 with
dr = G dtheta, G the stacked -[r]x; it is a marginal sigma (all other states free). The conditional sigma, 1/|R_0 g| with all other
states known, is smaller by two orders of magnitude and not a measure of what can be determined. Part a has no model error, process noise or prior: it is the information of the
data under a perfect force model, and the rotation singular values come entirely from the dynamics.

#### Hold time

Filter state after 3 days of Earth + crosslinks (RAFS clocks, physical consider groups of the scenario module, SRP scale per satellite estimated), then crosslinks only for up to 14 d.
At each cutoff (time since the last ground data) the message is predicted 0 to 24 h ahead as an upload would be, with the Chebyshev representation error of the scenario module. The grid is 300 s with
the measurement sigmas divided by sqrt(5) and float32 reference sensitivities (memory); a check against the scenario module's own Earth + crosslinks run on the 60 s grid (S-ELFO, first cutoff) gives
5.58 m against 5.76 m for the 24 h 95th percentile (3 %) and 2.44 m against 2.51 m for the mean position RSS at age 0 (`results/crosslink_observability/step_check.json`). The positioning-user SISE removes the common clock
(the mean over the six satellites of the clock error, also from the representation error): a proxy for what a user with a clock estimate absorbs. Consider parameters are constant draws over the arc, so slowly growing frame or ephemeris errors are not represented.

#### NRHO model (`src/lunar_odts/nrho.py`)

Southern L2 near-rectilinear halo orbit in the 9:2 resonance with the synodic month, in the Earth-Moon CR3BP
(mu = 1.215058560962404e-2; JPL Three-Body Periodic Orbits catalogue, Earth-Moon system, L* = 389703.264829278 km,
1/n* = 382981.289129055 s; the NRHO literature mostly uses L* = 384400 km). The initial condition (apolune, x = 1.0218518717507739,
z = -0.18197961208783606, vy = -0.10288652303287728) is the catalogue member whose period is closest to the 9:2 resonance,
T = 2 pi (2/9) (29.530589 / 27.321662) = 1.50915 in units of the inverse sidereal rate (the catalogue's period in days uses
its own time unit and is not the physical period; the month lengths are textbook values, not re-verified). It is refined by differential correction (Howell 1984, from memory: z0 fixed,
x0 and vy0 corrected for vx = vz = 0 at the next xz-plane crossing, with the STM and crossing-time correction) to a closure of 3e-14 over one period,
period 1.5088751752777743 (0.018 % from the resonance), Jacobi constant 3.04666945444885 (the catalogue value, same convention, to 1e-13),
stability index 1.318. Perilune radius 3266 km (3222 km with L* = 384400 km), apolune radius 72145 km; Whitley et al. (AAS 18-406,
2018): about 3250 km and 71000 km (their period "6.5 days" and later "6.4" is internally inconsistent).

Placement in the ephemeris model: with the Earth position and velocity relative to the Moon at the epoch, L = Earth-Moon distance, n = |r x v| / L^2,
x axis Earth to Moon, z along r x v; r_MCI = L R (x - (1 - mu), y, z), v_MCI = n (L R v_rot + z x r_MCI). The scalings are the instantaneous values at the epoch
(Moon near perigee: L = 374 632 km, n = 2.81e-6 rad/s, 7 percent above its mean). The orbit is then propagated with the repo's force model
(degree 20, Earth, Sun, SRP with the same cannonball parameters as the constellation, solid tide). Departure from the CR3BP trajectory
(mapped with the instantaneous geometry and the integrated frame angle as time): see `results/crosslink_observability/crosslink_observability.md`. Simplifications: the Moon is at rest in the
rotating frame (circular model) while its real orbit is eccentric; the spacecraft is not maintained (no manoeuvres); it has no ground tracking in the hold-time part and the same RAFS clock and SRP area-to-mass
as the constellation (assumptions).

Crosslinks of the NRHO spacecraft: same rule as the constellation (segment clears the Moon sphere of radius 1737.4 km plus 50 km) with the range limit
raised from 20 000 km to 150 000 km (by geometry the largest NRHO-to-satellite distance is about 72 000 + 15 000 km, a hand estimate, not computed), no antenna pattern or power budget.

**Sources for this chapter** (`references.bib`; entries marked unverified there could not be checked against the primary source): `whitley2018nrho`, `jpl2025periodicorbits`,
`howell1984halo` and `szebehely1967orbits` (NRHO), `defraigne2025lunartime`, `lu2025lte440` and `ashby2024relativistic` (lunar time definitions), `lsisafs2025` (SISE requirement),
`jpl2009ipn42177`, `usno2002eop`, `gps2020sps`, `pds2020grgm1200alabel` and `dsn810005m301` (consider sigmas), `sesta2025atlas`, `iiyama2024tdcp`, `iiyama2026udfilter` (comparison with published studies).

## Constants

To be written.
