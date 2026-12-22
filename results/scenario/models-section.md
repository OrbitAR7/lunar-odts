## Scenario (`scenario.py`)

The standard scenario is six satellites of one design, a data arc of 3 d on a 60 s grid, and covariance prediction to ages of 0 to 24 h from the
cutoff. State per satellite: orbit (6), clock (2, class from `clocks.CLOCK_CLASSES`) and the SRP scale `srp_scale_<sat>` (estimated, prior 0.2, an
assumption). Prior 1 km and 1 m/s per axis, clock 1 us and 1e-10: weak, so the data determine the state within the first hours and the covariance at
the cutoff does not depend on it (checked by scaling the prior by 0.1 and 10, reported in the scenario results). Filter gravity to degree 20.

**Per-satellite SRP scale.** `srp_scale_<sat>` is the SRP scale of one satellite; the sensitivity of its own reference arc is d x / d eta, the Psi (consider) or Phi
(estimated) columns of all other satellites are zero; the shared `srp_scale` and per-satellite names cannot be combined. `odts.satellite_force_params`
maps a parameter mapping to the one a satellite's force model sees (truth runs).

**Architectures.** Earth stations: three DSN 34 m stations, 10 deg mask, pass schedule of 8 h per satellite and day, two-way range (1 m), range rate (0.1 mm/s at 60 s)
and ground time transfer. GPS: L1 C/A pseudoranges at the nominal link budget (option `shortfall_db`), satellite clock = receiver clock. Crosslinks: range and
time transfer. Lunar station: one station at 89.5 deg S, range, range rate and time transfer. Combinations are joined with `+`. Crosslinks alone have a datum defect: the common clock
offset and rate are held only by their prior.

**Ground time transfer.** Value c dt_sat [km] at the epochs of the station's range measurements, sigma 1 ns (assumption; no source with a lunar-distance
figure was found), the station clock is the time reference (zero error), no dependence on the orbit (a two-way link cancels the geometric delay to first
order; Sagnac and relativistic terms assumed calibrated). Two-way ranging alone does not observe the satellite clock, so without this link the Earth and lunar stations leave the
clock at its prior.

**Physical consider groups.** Sigmas and sources are in the table below (`scenario.PHYSICAL_SOURCES`, `scenario.physical_groups`). Values marked
"assumption" or "unverified" have no verified source.

| group | parameters | sigma | source |
|---|---|---|---|
| `gravity_commission` | `C_n_m`, `S_n_m`, degrees 2..20 | GRGM1200A file sigmas, factor 1.0 | PDS label: "uncertainties are calibrated (the formal uncertainties multiplied by a factor of 1.635)"; the file values already contain it |
| `gravity_omission` | degrees 21..30 | sigma_n / sqrt(2n+1), degree power of the file | our rule (above). Degrees 31..50 not considered: RMS acceleration 1.9e-11 m/s^2 at 2847.8 km against 3.2e-9 for degrees 21..30 |
| `lunar_ephemeris` | `earth_off_*`, `sun_off_*` | RMS over the arc of DE421 - DE440 per MCI axis (proxy), 2026-03-01 + 4 d: Earth 1.65, 3.08, 1.19 m; Sun 21, 134, 166 m | computed from the kernels (`ephemeris_proxy`) |
| `lunar_orientation` | `pa_rot_*` | RMS of the DE421 - DE440 MOON_PA rotation angles: 0.059, 0.851, 0.262 urad (proxy) | computed from the kernels |
| `stations` | `stn_DSS-*_x/y/z`, `stn_LSP_x/y/z` | DSN 5 cm per axis (unverified: older NAIF comment 4 cm horizontal, 5 cm vertical; module 301 Table 7 not read); lunar station 10 m (assumption) | see text |
| `eop` | `eop_rot_x/y/z` | 0.07, 0.07, 0.345 mas (unverified, USNO rapid vs C04 as seen in a search summary) | |
| `range_bias` | `rbias_<station>` | DSN 1 m (JPL IPN 42-177: "on the order of 1 m"); lunar station 1 m (assumption) | |
| `gnss_orbit`, `gnss_clock` | `gps_<slot>_x/y/z`, `gps_<slot>_clk` | 0.5 m per axis (assumption), 1.5 ns (assumption) | SPS PS 2020 bounds the 95% SIS URE at 7.0 m (a requirement, not an error estimate) |
| `tide` | `k2` | 1e-5 | PDS label (k2 = 0.024133 +/- 0.000010) |
| `clock_model` | `clka_<sat>` | CSAC 3.47e-16 /s (datasheet aging), PHM 1.16e-20 /s (datasheet), USO 1.16e-17 /s and RAFS 1.16e-18 /s (assumptions) | `clocks.py` |

The DE421 - DE440 differences are a proxy: they measure how much the products changed between 2008 and 2020, not how wrong DE440 is now, and a year later
the Earth values change by a factor of up to 3 (the table is epoch dependent). Consider parameters are one constant draw over the arc.

**SISE statistics.** The stored covariances are 8 x 8 per satellite and age (r, v, c b, c d) in SI units for P_x, P_con and the contribution of every group, and the
deterministic representation error of the message (default Chebyshev, S-ELFO T = 1 h, N = 16, CLFO T = 1 h, N = 6: the smallest with a 1 cm maximum
residual in the trade-off table). The 95th percentile is the time-mixture percentile over a window of ages and the satellites, by sampling, with the exact
Imhof value on a subsample as a check.
