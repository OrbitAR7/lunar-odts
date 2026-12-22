# lunar-odts: the full study

This is the long version of the [README](../README.md): the questions and what was expected, the findings with their numbers, the methods, and how to reproduce them.

The analysis is a covariance analysis of orbit determination and time synchronisation for a lunar navigation constellation in elliptical lunar frozen orbits. The reference designs, southern elliptical (S-ELFO) and circular (CLFO) lunar frozen orbits, come from [lunar-gnss-sim](https://github.com/OrbitAR7/lunar-gnss-sim) (package `lunarnav`), pinned to a fixed commit in `pyproject.toml`, which is also used as an independent cross-check of the dynamics. This repository adds high-degree gravity, SPICE-based frames and time scales, clock models, measurement models, a square-root information filter with consider parameters, prediction of the covariance to a given age of data, a broadcast-message fit and the LunaNet signal-in-space error (SISE). It then asks what limits the SISE of a six-satellite constellation under several kinds of tracking. The studies are linear covariance analyses about reference trajectories; measurements are simulated only in the tests that validate the covariance, and no real tracking data are used.

## Questions and what was expected

1. For each kind of tracking, is the SISE limited by orbit error, clock error or systematic errors in the models? I expected Earth stations alone to be orbit-limited and along-track dominated at perilune, and GPS to be clock-limited unless the clock is at least rubidium class.
2. How much SISE comes from reference-frame, lunar-ephemeris and time-scale errors that most studies leave out? I expected metres, comparable to the estimated-state error, and tens of metres from omitting the periodic relativistic clock term.
3. How long can the constellation hold a given SISE on crosslinks alone? I expected a few weakly observable directions to set the hold time.
4. Which clock class is needed for a given update cadence?

## Findings

Clock classes are USO (ultra-stable oscillator), CSAC (chip-scale atomic clock), RAFS (rubidium atomic frequency standard) and PHM (passive hydrogen maser). A sum such as "Earth + crosslinks" means both kinds of tracking are used together.

<!-- findings:start -->
**Findings at a glance.** Every number below is generated from the JSON outputs by `scripts/make_summary.py`; the full list with caveats is [results/summary.md](../results/summary.md). All values are 95th percentiles of the LunaNet 4-D SISE unless stated, for six satellites, RAFS clocks and data ages 0 to 6 h. Several inputs are assumptions (see [Limits](#limits)).

- **7.31 m with Earth stations alone, limited by the orbit.** This is S-ELFO SISE_pos; without the lunar-ephemeris proxy, which overstates the line-of-sight error by about an order of magnitude, it is 3.01 m. At perilune the error is mostly along-track, as expected (with the proxy, sigma_T 4.02 m against 0.95 m radial and 0.57 m normal). One data cutoff and one constellation phase.
- **78% and 84% of the mean-square error is clock with GPS and a CSAC** (S-ELFO, CLFO). A USO is borderline (50%, 53%), and RAFS and PHM are not clock-limited. The expectation of a clock limit below rubidium class is only partly supported: with a 10 dB link shortfall only the CSAC stays clock-limited.
- **8052 m (S-ELFO) and 3089 m (CLFO) from reading mean-Earth as principal-axis.** The DE421 - DE440 difference gives only 0.30 to 0.44 m after orbit determination, so the expectation that frame and ephemeris errors cost metres is only partly supported.
- **30.9 m from omitting the periodic relativistic clock term, before the message fit** (S-ELFO). After a fit over 1 to 6 h it is 0.027 to 3.1 m, so the expected tens of metres holds only before the fit.
- **2.5 to 5.0 d on crosslinks alone** before the 4-D SISE_pos passes 40 m: 5.0 d with the assumed RAFS drift prior, 2.5 d with the datasheet typical drift. The expectation that weakly observable directions set this time is only partly supported: the common clock drift sets it, and positioning users stay at 3.3 to 5.4 m.
- **12 h with a USO and 4 h with a CSAC: the longest upload interval that stays within 40 m** (2 h for the CSAC with 1 h latency). RAFS and PHM: >= 24 h (all tested). For 20 m it is 8 h and 2 h. The RAFS and PHM figures rest on an assumed crossover time and are lower bounds.
- **Adding links can make the consider SISE worse.** With the 10 m lunar station considered rather than estimated, all four links give 46.3 m against 5.55 m (S-ELFO).
- **Within a factor of three of ATLAS and Iiyama et al. on SISE position, but not always on velocity or clock cadence.** For S-ELFO those differ by 3.4 to 4.7 times and are not explained. The age-0 consider position error is also 3.6 times the ATLAS state figure, which the consider terms would explain (untested).

SISE_pos 95% [m] against architecture (all consider groups; without the lunar-ephemeris proxy in brackets):

| architecture | S-ELFO | CLFO |
|---|---|---|
| Earth stations | 7.31 (3.01) | 13.8 (7.92) |
| GPS | 7.92 (7.57) | 7.13 (6.70) |
| GPS (10 dB) | 19.9 (19.7) | 19.3 (19.2) |
| crosslinks (datum defect: set by the clock prior, not a performance) | 6483 (6483) | 6483 (6483) |
| lunar station | 68.4 (68.4) | 131 (131) |
| Earth + crosslinks | 5.33 (1.22) | 2.18 (1.06) |
| GPS + crosslinks | 3.55 (1.11) | 3.55 (1.08) |
| crosslinks + lunar station | 2.16 (2.15) | 1.26 (1.25) |
| Earth + GPS + crosslinks + lunar station | 5.55 (0.975) | 1.51 (0.853) |
<!-- findings:end -->

## Methods

- **Frames and time.** ICRF, Moon-centred inertial, principal-axis (PA) and mean-Earth (ME) frames from SPICE kernels; TT, TDB, TCB and a lunar coordinate time (TCL, adopted) with the alternatives compared in the frame and time-scale study. [models.md](models.md) states every model, constant and source.
- **Dynamics.** GRGM1200A gravity to a high truth degree and a lower filter degree, Earth and Sun point masses from DE440, a lunar solid tide, cannonball solar radiation pressure, with the state transition matrix and the sensitivities to every estimated or considered parameter.
- **Measurements.** Earth stations (Deep Space Network): two-way range and Doppler with elevation mask, lunar occultation and a pass schedule. GPS: pseudoranges received at lunar distance with a link budget. Crosslinks: range and two-way time transfer between satellites. Lunar station: a surface station near the south pole.
- **Clocks.** Two-state models for a USO, a CSAC, a RAFS and a PHM, with process noise from published Allan deviations, and the relativistic proper time from the lunar field and the Earth tide.
- **Estimator.** Square-root information filter with process noise and consider parameters. The filter ignores the consider parameters, and the error covariance is P_con = P_x + S P_cc S^T; the contribution of each consider group (gravity, lunar ephemeris and orientation, stations, Earth orientation, range bias, GNSS orbit and clock, tide, clock drift) is kept separately.
- **SISE.** The LunaNet definition: the 4-D norm of position error and c times clock error, evaluated on the broadcast (predicted, message-fitted) state, as the 95th percentile of a time mixture. The requirement (40 m and 1 cm/s) is marked TBC in the standard and is quoted with that flag. Line-of-sight versions are stored for south-polar and global users.

## Studies

| Study | Script | Results |
|---|---|---|
| SISE against age of data, per kind of tracking and clock class | `scripts/sise_vs_age.py` | [results/sise_vs_age/](../results/sise_vs_age/) |
| Error-budget waterfall of the consider groups | `scripts/error_budget.py` | [results/error_budget/](../results/error_budget/) |
| Frame, ephemeris and time-scale errors | `scripts/frames_time.py` | [results/frames_time/](../results/frames_time/) |
| Clock class against upload cadence | `scripts/clock_cadence.py` | [results/clock_cadence/](../results/clock_cadence/) |
| Crosslink-only observability and hold time, with an added spacecraft on a near-rectilinear halo orbit (NRHO) | `scripts/crosslink_observability.py` | [results/crosslink_observability/](../results/crosslink_observability/) |
| S-ELFO against CLFO | `scripts/error_budget.py` | [results/design_comparison/](../results/design_comparison/) |

[results/summary.md](../results/summary.md) answers the four questions with numbers and caveats.

## How the covariance was checked

The consider covariance matches Monte Carlo on a linear test problem within sampling error. On the orbit problem the check holds for a priori errors of a few centimetres; at 1 m the error is no longer linear about a fixed reference (an operational filter would relinearise), which changes the Monte Carlo check but not the covariance results. See [models.md](models.md#monte-carlo-check-of-the-consider-covariance).

## Limits

- **Assumed inputs drive several results.** The lunar-ephemeris proxy (DE421 minus DE440) is a measure of how much the products changed, not of the error of DE440 today; it dominates the Earth-station results at age 0 and overstates the Earth line-of-sight error. The DSN range bias, the ground time transfer sigma, the lunar-station sigma, the GPS orbit and clock errors, the RAFS and USO drift-rate priors and the RAFS and PHM crossover time are assumptions or unverified. They are listed with sources in [models.md](models.md) and with their effect in [results/summary.md](../results/summary.md).
- **Single cutoff, one constellation phase and one epoch.** Perilune statistics are six epochs of one phase; there is no variation over cutoffs.
- **Simplified geometry and errors.** Instantaneous geometry (no light time); consider parameters are constant over the arc, so slowly growing frame or ephemeris errors are not represented; no troposphere, ionosphere or plasma delay, no Shapiro delay of the signals, no antenna phase-centre or group-delay error; no orbit manoeuvres; upload is represented only as an age window. The estimator ignores the consider parameters rather than using a Schmidt-Kalman gain, so a heavily weighted biased data type is not down-weighted (the lunar-station result depends on this).
- **Published comparisons were not re-read.** The ATLAS and Iiyama et al. figures are those recorded from the sources; the velocity and clock-cadence differences above a factor of three are not explained.
- **Requirement flagged TBC.** All four numbers of the LunaNet SISE requirement are marked to be confirmed in the source document.
- **No real data, no signal processing, no receiver design.**

## Reproduce

External files (SPICE kernels and a lunar gravity model) are not committed. [data/MANIFEST.md](../data/MANIFEST.md) lists them with sources, sizes and SHA-256 digests.

```bash
pip install -e ".[dev,scripts]"
python scripts/fetch_data.py
python scripts/fetch_data.py --verify
python -m pytest -m "not slow"
```

Tests that need a data file are skipped when it is absent. Set `LUNAR_ODTS_REQUIRE_DATA=1` to make them fail instead (CI does this). Long-running tests are marked `slow` and run weekly in CI (`python -m pytest -m slow`). Versions the suite was verified with are in `requirements-lock.txt`.

```bash
python scripts/run_all.py --quick     # reduced runs of every experiment, then the summary
python scripts/run_all.py             # full runs (hours), then the summary
python scripts/make_summary.py        # regenerate results/summary.md and the findings in the README and this page
```

`scripts/run_all.py` runs the frame and time-scale study, the crosslink study, SISE against age (which also builds the cached runs), the error budget and design comparison, and the clock-cadence study, in that order: one child process per script with one linear-algebra thread each, a per-script timeout and a final table of status and run time. Each script also runs alone (`python scripts/clock_cadence.py [--quick]`), is deterministic and writes only under its own folder in `results/`. The scripts share large intermediate files (`results/sise_vs_age/cache/`, `results/clock_cadence/runs/`), which are regenerable and not tracked. A full run takes hours, a quick run minutes per script, on a multi-core machine; each process needs a few GB of memory.
