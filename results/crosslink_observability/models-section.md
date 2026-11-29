## Crosslink-only observability and the NRHO spacecraft

### Observability method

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
Moon, k = x, y, z (MCI axes); a common size change (dr, dv) = (r, -v/2). A direction is classified by the fraction of the
unit singular vector in the span of the three rotations (an orthonormal basis of the scaled modes), in the size mode (after
removing the rotations), in the clock states, and the rest. The implied sigma of the rotations is the covariance of the least-squares fit
of a rotation to the position errors of the (pseudo-inverse) covariance of the observable directions, (G^T G)^-1 G^T P_rr G (G^T G)^-1 with
dr = G dtheta, G the stacked -[r]x; it is a marginal sigma (all other states free). The conditional sigma, 1/|R_0 g| with all other
states known, is smaller by two orders of magnitude and not a measure of what can be determined.

### NRHO model (src/lunar_odts/nrho.py)

Southern L2 near-rectilinear halo orbit in the 9:2 resonance with the synodic month, in the Earth-Moon CR3BP
(mu = 1.215058560962404e-2; JPL Three-Body Periodic Orbits catalogue, Earth-Moon system, L* = 389703.264829278 km,
1/n* = 382981.289129055 s; the NRHO literature mostly uses L* = 384400 km). The initial condition (apolune, x = 1.0218518717507739,
z = -0.18197961208783606, vy = -0.10288652303287728) is the catalogue member whose period is closest to the 9:2 resonance,
T = 2 pi (2/9) (29.530589 / 27.321662) = 1.50915 in units of the inverse sidereal rate (the catalogue's period in days uses
its own time unit and is not the physical period). It is refined by differential correction (Howell 1984: z0 fixed,
x0 and vy0 corrected for vx = vz = 0 at the next xz-plane crossing, with the STM and crossing-time correction) to a closure of 3e-14 over one period,
period 1.5088751752777743 (0.018 % from the resonance), Jacobi constant 3.04666945444885 (the catalogue value, same convention, to 1e-13),
stability index 1.318. Perilune radius 3266 km (3222 km with L* = 384400 km), apolune radius 72145 km; Whitley et al. (AAS 18-406,
2018): about 3250 km and 71000 km.

Placement in the ephemeris model: with the Earth position and velocity relative to the Moon at the epoch, L = Earth-Moon distance, n = |r x v| / L^2,
x axis Earth to Moon, z along r x v; r_MCI = L R (x - (1 - mu), y, z), v_MCI = n (L R v_rot + z x r_MCI). The orbit is then propagated with the repo's force model
(degree 20, Earth, Sun, SRP with the same cannonball parameters as the constellation, solid tide). Departure from the CR3BP trajectory
(mapped with the instantaneous geometry and the integrated frame angle as time): see results/crosslink_observability/crosslink_observability.md. Simplifications: the Moon is at rest in the
rotating frame (circular model) while its real orbit is eccentric; the spacecraft is not maintained (no manoeuvres).

Crosslinks of the NRHO spacecraft: same rule as the constellation (segment clears the Moon sphere of radius 1737.4 km plus 50 km) with the range limit
raised from 20 000 km to 150 000 km, no antenna pattern or power budget.
