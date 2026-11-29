## Frame, ephemeris and time-scale study: definitions and methods

Source: `scripts/frames_time.py`, `src/lunar_odts/lunar_time.py`; results in `results/frames_time/frames_time.md`.

### DE421 against DE440 (a proxy)

The difference between the DE421 and DE440 products (Earth and Sun positions relative to the Moon, MOON_PA orientation) is used as a proxy for
ephemeris and orientation error. It measures how much the products changed between DE421 (fitted to data ending in 2008) and DE440,
not how wrong DE440 is now, and is probably pessimistic for that purpose. Only one kernel set is loaded at a time (`spice.kernel_set`).
The orientation difference is M = R_DE421 R_DE440^T = I + [theta x] (R: J2000 to MOON_PA), theta = vee of the skew part, in PA axes. The
displacement of a point at r_pa in a body-fixed frame is |(M - I) r_pa|; accelerations are compared as the difference of the force-model acceleration at the
same inertial state with the two sets (third body only, field orientation only, full model).
Orbit-determination equivalent: the truth-minus-operator offsets (earth_off, sun_off, pa_rot of the consider vector, DE440 minus DE421) are applied as a
time-varying deterministic input to the filter that ignores them: the true deviation evolves with Psi_k c_k per step, the residuals are y_k = H_x delta_k + H_c c_k, and the
square-root filter of the scenario run processes them; the error x_hat - delta is deterministic and enters the 4-D SISE norm. The constant-offset consider approximation is
the covariance of the RMS-sigma groups.

### Mean-Earth read as principal-axis frame

Constant rotation R (PA to ME) from the frame kernel of the set (0.028863 deg, 875.2 m at R = 1737.4 km). A broadcast position in PA read as ME has the error
(R - I) r_sat, norm 2 |r| sin(theta/2) at most; the reverse confusion has the identical norm. The user range error uses the line of sight of `sise.los_geometry`.

### Periodic relativistic clock term

Closed form -2 r.v/c^2 (`relativity.keplerian_periodic_term`, amplitude 2 sqrt(mu a) e/c^2) evaluated on the numerically propagated state; the message clock is a degree-2
polynomial fitted by least squares to 60 s samples of each message interval (as `message._fit_clock`); the "user" convention fits the clock minus the term.

### Lunar time definitions (`lunar_time.py`)

Each definition is described by its reading minus the reading of TCL at the same satellite event, D [s]; the error between operator definition A and user definition B is D_B - D_A.
Scales are synchronised at the start of the evaluation window. TCL: D = 0 (adopted). TL2: TL = TCL - L_L (TCL - T_sync), L_L = GM/(R c^2) = 3.14e-11 (GM DE440, R = 1737.4 km; 2.71 us/day).
TL3: the same with the mean rate of TCL against TDB, 6.798355238e-10 (LTE440, 58.7 us/day; the planning notes also quote about 56 us/day, which equals this value minus L_L; the full text
of the source for option 3 was not read, so which is intended is unverified). TCL without the Earth tide: D = -integral U_tid,Earth/c^2 dt along each orbit. Without the position term:
D = + v_M . r/c^2 (Moon barycentric velocity v_M, satellite position r relative to the Moon). TDB at the satellite: the TDB - TCL offset of the Moon's centre plus the same position term.
Common mode = mean over the satellites at each epoch; differential = the remainder. "After the message fit" = residual of the degree-2 polynomial fitted over each message interval.
