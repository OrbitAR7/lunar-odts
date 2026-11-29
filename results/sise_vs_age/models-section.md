## SISE against age, error budget and design comparison: methods

Source: `scripts/sise_vs_age.py`, `scripts/error_budget.py`; results in `results/sise_vs_age/sise_vs_age.md`, `results/error_budget/error_budget.md`, `results/design_comparison/design_comparison.md`.

### Statistic

The SISE_pos and SISE_vel percentiles are the 95th percentile of the time mixture of the 4-D SISE (position or velocity error plus c times the clock error or drift error) over the
satellites and a window of ages [0, U) after the cutoff, equal weights, with the representation error of the message as the mean (`ScenarioResult.sise_percentile`, sampling estimator
with 4000 draws per epoch; the exact Imhof mixture on 16 epochs is stored as a check). An upload every U hours is represented by the window [0, U): in the long run the message in use has
every age in [0, U) with equal probability. Every upload is assumed to be built from a data arc identical to the one ending at the cutoff (same length and geometry); upload delay is not modelled.

### Line of sight

Users: Fibonacci-lattice points of the south-polar cap (latitude <= -80 deg) and of the whole sphere, on the mean-radius sphere, rotated to the ICRF with the ME frame of the DE440 kernels;
elevation mask 5 degrees. The user range error is a . delta with a = (unit vector user to satellite, -1), and the percentile pools all visible (satellite, epoch, user) triples with equal weight.
Satellite positions are the reference trajectories propagated with the degree-20 filter model. For the velocity the same projection of (dv, c d(dt)/dt) is used; the rotation of the line of sight during the error is neglected.

### Waterfall

P_con(a) = P_x(a) + sum_g C_g(a) is an exact identity of the stored covariances. The measurement-noise-only step is P_x of a run with the clock process noise off (only the lunar-station group
kept, because P_x does not depend on the consider groups: checked to 1e-6 relative). The SISE percentile of each cumulative covariance is computed at a single age (exact Imhof mixture over the satellites).
The percentile is not additive; the additive companion is the mean over satellites of tr(P4) with P4 the 4 x 4 block of (r, c dt), plus the mean of the squared representation error.
