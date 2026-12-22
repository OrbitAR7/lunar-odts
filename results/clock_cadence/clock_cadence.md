# Clock class against update cadence

Script: `python3 scripts/clock_cadence.py [--quick]` (full mode about 3 h with 2 workers on a loaded machine; 23 filter runs of 390 to 700 s each, then 35 min of statistics). Numbers below are generated in `tables.md` (tables), `cadence_stats.json` (all values with standard errors), `max_cadence.json`, `atlas_comparison.json`; this file is the reading of them.

## Set-up (what was computed)

- Six satellites of S-ELFO (and CLFO for Earth + crosslinks), one continuous square-root filter per (architecture, clock class) over a 3-day convergence arc plus a 24 h window; cutoffs every 2 h at 72, 74, ..., 94 h (12 cutoffs); covariance prediction to 25 h of age from each; the Chebyshev message of the scenario module (S-ELFO T = 1 h, N = 16; CLFO T = 1 h, N = 6) is included as a deterministic representation error. Consider groups, sigmas and their sources: scenario module (physical groups). Lunar station position estimated (default), its range bias considered.
- Cadence U and latency L: the message in use has age uniform on [L, L + U) (`odts.upload_schedule`); SISE_pos and SISE_vel are the 95th percentile of the time mixture over those ages, all six satellites and all 12 cutoffs (sampling estimator, standard error at most 0.26 % of the value in any table entry; e.g. 5.719 +- 0.004 m for RAFS, Earth + crosslinks, U = 24 h). SISE_pos is the norm of (r, c b), SISE_vel the norm of (v, c d), as in the scenario module.
- Maximum cadence U: the largest tested U in 1, 2, 3, 4, 6, 8, 12, 24 h such that it and every smaller tested U meet the limit. "24 h (all tested)" is a lower bound: longer cadences were not run.

## Short answer: which clock class for which cadence

Under the physical-sigma assumptions of the scenario module, the clock sets the limit for USO and CSAC and does not for RAFS and PHM.

- 40 m and 1 cm/s (the TBC LunaNet values), S-ELFO with Earth + crosslinks, all four links and GPS + crosslinks, CLFO with Earth + crosslinks alike: USO 12 h at L = 0 and L = 1 h (position-limited: 31 m at U = 12 h, 87 m at 24 h; velocity 2.3 mm/s at 24 h); CSAC 4 h at L = 0, 2 h at L = 1 h (position at U = 4 h: 38.6 m); RAFS and PHM meet both at every tested cadence including U = 24 h (RAFS 5.7 m / 0.29 mm/s for Earth + crosslinks, PHM 5.1 m), so their maximum is "> 24 h" within what was tested. The velocity limit of 1 cm/s never binds: for CSAC it alone would allow 12 h (8 h for Earth stations alone), the position limit allows 4 h (none for Earth stations alone).
- 20 m: USO 8 h (L = 0) or 6 h (L = 1 h); CSAC 2 h (L = 0) or none (L = 1 h: 22.3 m already at U = 1 h); RAFS, PHM > 24 h. Earth stations alone: USO 4 h (3 h at L = 1 h), CSAC none, RAFS and PHM > 24 h.
- Ground tracking alone (Earth stations) is worse than with crosslinks: there the USO maximum for 40 m is 8 h and CSAC has none (58 m at U = 1 h), because the clock is observed only during the passes (8 h per satellite and day) and a free-running CSAC drifts away in between.
- Clock/orbit split at the critical cadence (tables "critical U"): for USO and CSAC the position SISE is entirely the clock (87.3 of 87.3 m clock-only for USO, Earth + crosslinks, at U = 24 h; orbit-only 5.1 m); for RAFS, Earth + crosslinks, at U = 24 h the clock-only value is 3.6 m against 5.1 m orbit-only and 5.7 m total, so the orbit/consider floor (lunar-ephemeris proxy, range bias) sets the SISE, not the clock. For PHM the clock part is 0.16 m.
- The RAFS and PHM results rest on the assumed crossover time of 1e5 s of docs/models.md (the anchor is only the datasheet value at 1e4 s) and, for the clock drift-rate prior, on the RAFS value 1e-13/day, an assumption. The CSAC and USO results rest on datasheet-anchored ADEV up to 1e3 s and the same crossover rule (USO: GRAIL "below 1e-13 over 1 to 100 s", secondary). A different long-term behaviour changes the RAFS and PHM answer first.
- The floor values (5.1 m for Earth + crosslinks, 3.1 m for GPS + crosslinks, 1.4 m for CLFO with Earth + crosslinks, 8 m for Earth stations alone) are consider-parameter driven (lunar ephemeris proxy DE421-DE440, range bias 1 m) and therefore carry the assumptions in the scenario report. GPS + crosslinks at 0 dB shortfall has no ground range bias and a small orbit part (0.35 m orbit-only), which is why its RAFS SISE (3.1 to 4.8 m) is clock-dominated.

## Sensitivities

- Lunar station considered instead of estimated (all four links, RAFS): SISE_pos 37.2 m at every cadence (against 5.3 to 5.9 m), SISE_vel 1.9 mm/s (against 0.30), purely orbit-driven. Not a result about clocks; it shows how much the answer for the four-link architecture depends on the lunar-station treatment (the scenario report's finding).
- Ground time transfer 100 ns instead of 1 ns (Earth stations): RAFS barely changes (position 8.7 to 13.4 m, velocity 0.48 to 0.55 mm/s); USO worsens (maximum cadence for 40 m 6 h at L = 0 against 8 h; age at 2 mm/s 4.8 h against 7.6 h).
- Differences between Earth + crosslinks and all four links are small (position floor 5.1 against 5.3 m): the lunar-station and GPS links add little to the clock question here.

## Comparison with ATLAS Table 4

ATLAS (Sesta et al. 2025, NAVIGATION 72(2); values as recorded in the project notes, not re-read): velocity SISE of 2 mm/s needs a data age of 4 h (RAFS), 3 h 15 min (miniRAFS), 2 h 15 min (USO). This study's age at which SISE_vel 95% (single message age, no latency, message error included) first reaches 2 mm/s, Earth stations alone (the ATLAS-like case), S-ELFO:

| clock | ATLAS | this study, Earth stations | this study, Earth stations with 100 ns time transfer | this study, Earth + crosslinks |
|---|---|---|---|---|
| USO | 2.25 h | 7.64 h (factor 3.4 larger) | 4.77 h (factor 2.1) | 10.45 h (factor 4.6) |
| RAFS | 4 h | not reached in 25 h (0.49 mm/s at age 0, 0.59 at 24 h) | not reached | not reached (0.28 to 0.29 mm/s) |
| miniRAFS | 3.25 h | no such class | | |

Differences are larger than a factor of three for USO (3.4 and 4.6) and for RAFS (no crossing against 4 h; the SISE_vel never exceeds 0.6 mm/s). Reasons I can test: (i) the orbit-only velocity error is flat at 0.52 to 0.6 mm/s (Earth stations) and the clock drift error of RAFS is only 0.06 mm/s at 4 h with Earth stations, so with RAFS the velocity SISE never approaches 2 mm/s here; for ATLAS the clock term at 4 h must be about 2 mm/s, i.e. a fractional-frequency error of about 7e-12, about 200 times the RAFS datasheet ADEV at 1e4 s (3e-14) that docs/models.md uses. (ii) A coarser time transfer (100 ns) does reduce the USO age to 4.8 h (factor 2.1), but leaves RAFS unchanged, so it does not close the RAFS gap. Reasons I cannot test: ATLAS's time-synchronisation accuracy and update arrangement (not found in the text read), whether its "data age" and its velocity SISE are defined as here, a larger clock-frequency uncertainty from the clock model in ATLAS (Fig. 7 curves from datasheets without numbers), and ATLAS's orbit-determination noise. Nothing here supports a claim that either result is wrong; the gap for RAFS in particular is unexplained and is reported as such. The ratio RAFS/USO of the age is 1.8 in ATLAS and larger than 3 here.

## Simplifications next to the results

1. Stationary window: message cutoffs are sampled every 2 h inside the 24 h window (72 to 94 h), not at multiples of U, so the result is averaged over the upload phase; a first USO, Earth + crosslinks, run with hourly cutoffs took 683 s and a 3.9 GB main process, so 2 h spacing was used; that USO, Earth + crosslinks, run was first made hourly and reduced to every second cutoff, which gives identical numbers for the kept cutoffs.
2. Ages are on a 5 min grid (every fifth step of the 60 s grid); single-age curves use a 15 min grid.
3. SISE percentiles are sampled (about 1.5e6 draws per entry) rather than Imhof-exact; the scenario module checked the sampler against the exact value within 0.02 to 0.03 m. The quoted standard error is the independent-sample value.
4. The clock-only and orbit-only SISE are the 95th percentiles of the 4-vector with the other components removed, not parts of an additive split.
5. Consider parameters are constant over the arc; measurement noise white; the clock drift-rate prior is part of the consider terms; CSAC and USO/RAFS drift-rate priors per the scenario report (USO and RAFS assumed).
6. The user's latency is a delay of the message only; the filter data cutoff is the message cutoff.
7. A message is as large as the default Chebyshev message; its representation error is at most 0.48 mm in position and 94 um/s in velocity (Earth + crosslinks, RAFS) and does not affect any table value in the digits shown.
8. The lunar station is estimated by default; the ground time transfer is 1 ns (assumption); the DSN range bias 1 m, the lunar ephemeris proxy and the GPS sigmas are the scenario assumptions listed in docs/models.md (Experiments chapter, consider-sigma table).

## Figures

`sise_vs_cadence_<design>_<architecture>.png` (SISE95 against U per clock class, L = 0 and 1 h, limits dashed and dotted), `vel_vs_age.png` (SISE_vel95 against message age).

# Tables (generated)

## S-ELFO, Earth + crosslinks

SISE_pos 95% [m], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 5.13 | 5.29 | 5.96 | 7.25 | 11.5 | 17.3 | 31.2 | 87.3 |
| csac | 10.5 | 18.6 | 27.9 | 38.6 | 64.2 | 95.6 | 175 | 547 |
| rafs | 5.11 | 5.12 | 5.12 | 5.12 | 5.13 | 5.14 | 5.17 | 5.72 |
| phm | 5.11 | 5.11 | 5.12 | 5.12 | 5.12 | 5.12 | 5.12 | 5.13 |

SISE_vel 95% [mm/s], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 0.543 | 0.702 | 0.834 | 0.949 | 1.15 | 1.32 | 1.6 | 2.27 |
| csac | 3.11 | 3.61 | 4.11 | 4.6 | 5.58 | 6.56 | 8.49 | 14.2 |
| rafs | 0.286 | 0.286 | 0.287 | 0.287 | 0.288 | 0.287 | 0.288 | 0.288 |
| phm | 0.285 | 0.285 | 0.286 | 0.286 | 0.286 | 0.286 | 0.287 | 0.286 |

SISE_pos 95% [m], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 5.41 | 6.25 | 7.71 | 9.74 | 15 | 21.3 | 36 | 94.2 |
| csac | 22.3 | 31.4 | 42.2 | 54.4 | 83.3 | 118 | 204 | 596 |
| rafs | 5.12 | 5.12 | 5.13 | 5.13 | 5.14 | 5.15 | 5.19 | 5.84 |
| phm | 5.12 | 5.12 | 5.12 | 5.12 | 5.12 | 5.12 | 5.12 | 5.13 |

SISE_vel 95% [mm/s], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 0.802 | 0.915 | 1.02 | 1.11 | 1.28 | 1.44 | 1.7 | 2.34 |
| csac | 4 | 4.45 | 4.91 | 5.38 | 6.32 | 7.27 | 9.17 | 14.9 |
| rafs | 0.286 | 0.287 | 0.287 | 0.288 | 0.288 | 0.288 | 0.288 | 0.289 |
| phm | 0.286 | 0.286 | 0.286 | 0.287 | 0.287 | 0.287 | 0.287 | 0.286 |

Maximum cadence U (largest tested value for which this and every smaller tested value stay within the limit):

| clock | L [h] | pos <= 40 m | pos <= 20 m | vel <= 1 cm/s | vel <= 2 mm/s | both 40 m and 1 cm/s |
|---|---|---|---|---|---|---|
| uso | 0 | 12 h | 8 h | 24 h (all tested) | 12 h | 12 h |
| uso | 1 | 12 h | 6 h | 24 h (all tested) | 12 h | 12 h |
| csac | 0 | 4 h | 2 h | 12 h | none (< 1 h) | 4 h |
| csac | 1 | 2 h | none (< 1 h) | 12 h | none (< 1 h) | 2 h |
| rafs | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| rafs | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |

"24 h (all tested)" means the limit holds for U = 24 h, the longest tested; the maximum may be larger. "none (< 1 h)" means the limit is exceeded already for U = 1 h.

Clock and orbit parts of SISE_pos 95% [m] and SISE_vel 95% [mm/s] at the critical cadence (L = 0 h). Critical cadence = the smallest tested U at which the full SISE exceeds 40 m or 1 cm/s; if none, U = 24 h. Clock-only keeps only c db (c dd) and its message error, orbit-only only r (v). The three 95th percentiles of one row do not add.

| clock | critical U [h] | pos all | pos clock only | pos orbit only | vel all | vel clock only | vel orbit only | consider terms removed (pos all / vel all) |
|---|---|---|---|---|---|---|---|---|
| uso | 24 | 87.3 | 87.3 | 5.13 | 2.27 | 2.26 | 0.286 | 86.2 / 2.23 |
| csac | 6 | 64.2 | 64.2 | 5.12 | 5.58 | 5.58 | 0.286 | 50 / 4.1 |
| rafs | 24 | 5.72 | 3.63 | 5.13 | 0.288 | 0.074 | 0.286 | 0.631 / 0.0118 |
| phm | 24 | 5.13 | 0.163 | 5.13 | 0.286 | 0.00248 | 0.286 | 0.181 / 0.00827 |

Largest consider groups, 4-D position rms over cutoffs and satellites [m], at message age 0 / 6 / 12 / 24 h (first listed clock):

| clock | age | filter (x) | clock_model | lunar_ephemeris | range_bias | stations | lunar_orientation | total |
|---|---|---|---|---|---|---|---|---|
| uso | 0h | 0.112 | 0.00155 | 2.54 | 0.542 | 0.0237 | 0.00694 | 2.6 |
| uso | 6h | 9.95 | 0.865 | 2.54 | 0.544 | 0.0237 | 0.00787 | 10.3 |
| uso | 12h | 27.5 | 3.35 | 2.55 | 0.544 | 0.0237 | 0.00802 | 27.8 |
| uso | 24h | 76.7 | 13.2 | 2.55 | 0.548 | 0.0239 | 0.0092 | 77.9 |
| csac | 0h | 0.263 | 0.00934 | 2.54 | 0.542 | 0.0237 | 0.00695 | 2.61 |
| csac | 6h | 41.6 | 37.3 | 2.54 | 0.544 | 0.0237 | 0.00787 | 56 |
| csac | 12h | 100 | 123 | 2.55 | 0.544 | 0.0237 | 0.00802 | 159 |
| csac | 24h | 258 | 441 | 2.55 | 0.548 | 0.0239 | 0.0092 | 511 |
| rafs | 0h | 0.0725 | 0.0518 | 2.54 | 0.542 | 0.0237 | 0.00695 | 2.6 |
| rafs | 6h | 0.177 | 0.56 | 2.54 | 0.544 | 0.0237 | 0.00787 | 2.67 |
| rafs | 12h | 0.276 | 1.24 | 2.55 | 0.544 | 0.0237 | 0.00802 | 2.9 |
| rafs | 24h | 0.49 | 3.1 | 2.55 | 0.548 | 0.0239 | 0.0092 | 4.08 |
| phm | 0h | 0.0639 | 0.00214 | 2.54 | 0.542 | 0.0237 | 0.00695 | 2.6 |
| phm | 6h | 0.0762 | 0.00741 | 2.54 | 0.544 | 0.0237 | 0.00787 | 2.6 |
| phm | 12h | 0.0925 | 0.0146 | 2.55 | 0.544 | 0.0237 | 0.00802 | 2.61 |
| phm | 24h | 0.136 | 0.0338 | 2.55 | 0.548 | 0.0239 | 0.0092 | 2.61 |

## S-ELFO, Earth + GPS + crosslinks + lunar station

SISE_pos 95% [m], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 5.35 | 5.48 | 6.1 | 7.32 | 11.5 | 17.2 | 31 | 87.1 |
| csac | 10.6 | 18.6 | 27.9 | 38.6 | 64.2 | 95.6 | 175 | 547 |
| rafs | 5.34 | 5.34 | 5.35 | 5.35 | 5.36 | 5.37 | 5.4 | 5.89 |
| phm | 5.34 | 5.35 | 5.35 | 5.35 | 5.35 | 5.35 | 5.35 | 5.36 |

SISE_vel 95% [mm/s], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 0.54 | 0.699 | 0.831 | 0.946 | 1.14 | 1.31 | 1.6 | 2.27 |
| csac | 3.11 | 3.61 | 4.11 | 4.6 | 5.58 | 6.56 | 8.48 | 14.2 |
| rafs | 0.298 | 0.298 | 0.299 | 0.299 | 0.3 | 0.299 | 0.3 | 0.3 |
| phm | 0.297 | 0.297 | 0.298 | 0.299 | 0.299 | 0.298 | 0.299 | 0.298 |

SISE_pos 95% [m], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 5.6 | 6.36 | 7.76 | 9.72 | 15 | 21.2 | 35.9 | 94 |
| csac | 22.3 | 31.4 | 42.2 | 54.4 | 83.3 | 118 | 204 | 596 |
| rafs | 5.35 | 5.35 | 5.35 | 5.36 | 5.37 | 5.38 | 5.42 | 6 |
| phm | 5.35 | 5.35 | 5.35 | 5.35 | 5.35 | 5.35 | 5.35 | 5.36 |

SISE_vel 95% [mm/s], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 0.799 | 0.911 | 1.01 | 1.11 | 1.28 | 1.44 | 1.7 | 2.34 |
| csac | 4 | 4.45 | 4.91 | 5.38 | 6.32 | 7.27 | 9.17 | 14.9 |
| rafs | 0.299 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 | 0.301 |
| phm | 0.298 | 0.299 | 0.299 | 0.299 | 0.299 | 0.299 | 0.299 | 0.298 |

Maximum cadence U (largest tested value for which this and every smaller tested value stay within the limit):

| clock | L [h] | pos <= 40 m | pos <= 20 m | vel <= 1 cm/s | vel <= 2 mm/s | both 40 m and 1 cm/s |
|---|---|---|---|---|---|---|
| uso | 0 | 12 h | 8 h | 24 h (all tested) | 12 h | 12 h |
| uso | 1 | 12 h | 6 h | 24 h (all tested) | 12 h | 12 h |
| csac | 0 | 4 h | 2 h | 12 h | none (< 1 h) | 4 h |
| csac | 1 | 2 h | none (< 1 h) | 12 h | none (< 1 h) | 2 h |
| rafs | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| rafs | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |

"24 h (all tested)" means the limit holds for U = 24 h, the longest tested; the maximum may be larger. "none (< 1 h)" means the limit is exceeded already for U = 1 h.

Clock and orbit parts of SISE_pos 95% [m] and SISE_vel 95% [mm/s] at the critical cadence (L = 0 h). Critical cadence = the smallest tested U at which the full SISE exceeds 40 m or 1 cm/s; if none, U = 24 h. Clock-only keeps only c db (c dd) and its message error, orbit-only only r (v). The three 95th percentiles of one row do not add.

| clock | critical U [h] | pos all | pos clock only | pos orbit only | vel all | vel clock only | vel orbit only | consider terms removed (pos all / vel all) |
|---|---|---|---|---|---|---|---|---|
| uso | 24 | 87.1 | 87.1 | 5.36 | 2.27 | 2.26 | 0.298 | 86 / 2.23 |
| csac | 6 | 64.2 | 64.2 | 5.34 | 5.58 | 5.58 | 0.298 | 50 / 4.1 |
| rafs | 24 | 5.89 | 3.58 | 5.36 | 0.3 | 0.0737 | 0.298 | 0.625 / 0.0113 |
| phm | 24 | 5.36 | 0.16 | 5.36 | 0.298 | 0.00246 | 0.298 | 0.167 / 0.00729 |

Largest consider groups, 4-D position rms over cutoffs and satellites [m], at message age 0 / 6 / 12 / 24 h (first listed clock):

| clock | age | filter (x) | clock_model | lunar_ephemeris | gnss_orbit | gnss_clock | range_bias | total |
|---|---|---|---|---|---|---|---|---|
| uso | 0h | 0.0802 | 0.000792 | 2.69 | 0.0971 | 0.0785 | 0.376 | 2.72 |
| uso | 6h | 9.88 | 0.857 | 2.7 | 0.16 | 0.139 | 0.38 | 10.3 |
| uso | 12h | 27.4 | 3.33 | 2.72 | 0.27 | 0.24 | 0.39 | 27.7 |
| uso | 24h | 76.6 | 13.1 | 2.78 | 0.511 | 0.458 | 0.43 | 77.8 |
| csac | 0h | 0.165 | 0.0025 | 2.68 | 0.0963 | 0.0778 | 0.378 | 2.72 |
| csac | 6h | 41.6 | 37.3 | 2.69 | 0.101 | 0.0829 | 0.378 | 55.9 |
| csac | 12h | 100 | 123 | 2.69 | 0.113 | 0.0946 | 0.379 | 159 |
| csac | 24h | 258 | 440 | 2.7 | 0.148 | 0.128 | 0.384 | 511 |
| rafs | 0h | 0.0594 | 0.0273 | 2.69 | 0.0973 | 0.0786 | 0.376 | 2.72 |
| rafs | 6h | 0.171 | 0.542 | 2.69 | 0.0974 | 0.0785 | 0.377 | 2.78 |
| rafs | 12h | 0.271 | 1.22 | 2.7 | 0.0982 | 0.0793 | 0.376 | 3 |
| rafs | 24h | 0.485 | 3.07 | 2.7 | 0.099 | 0.0802 | 0.38 | 4.13 |
| phm | 0h | 0.0525 | 0.00117 | 2.69 | 0.0974 | 0.0786 | 0.376 | 2.72 |
| phm | 6h | 0.0663 | 0.00655 | 2.69 | 0.0973 | 0.0784 | 0.376 | 2.72 |
| phm | 12h | 0.0838 | 0.0136 | 2.7 | 0.0979 | 0.079 | 0.376 | 2.73 |
| phm | 24h | 0.129 | 0.0326 | 2.7 | 0.0981 | 0.0793 | 0.38 | 2.74 |

## S-ELFO, GPS + crosslinks

SISE_pos 95% [m], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 3.74 | 4.56 | 5.97 | 7.89 | 12.8 | 18.7 | 32.8 | 89.5 |
| csac | 10.8 | 18.9 | 28.2 | 39 | 64.7 | 96 | 176 | 548 |
| rafs | 3.12 | 3.13 | 3.15 | 3.16 | 3.21 | 3.28 | 3.48 | 4.79 |
| phm | 3.14 | 3.14 | 3.15 | 3.15 | 3.15 | 3.16 | 3.17 | 3.23 |

SISE_vel 95% [mm/s], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 0.608 | 0.755 | 0.88 | 0.99 | 1.18 | 1.35 | 1.63 | 2.29 |
| csac | 3.13 | 3.63 | 4.12 | 4.62 | 5.6 | 6.58 | 8.5 | 14.2 |
| rafs | 0.0476 | 0.0489 | 0.05 | 0.0512 | 0.0535 | 0.056 | 0.0611 | 0.0778 |
| phm | 0.0236 | 0.0237 | 0.0237 | 0.0238 | 0.0238 | 0.0237 | 0.0237 | 0.0237 |

SISE_pos 95% [m], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 5.18 | 6.65 | 8.6 | 10.9 | 16.4 | 22.8 | 37.7 | 96.4 |
| csac | 22.7 | 31.8 | 42.6 | 54.8 | 83.8 | 118 | 205 | 597 |
| rafs | 3.14 | 3.16 | 3.18 | 3.2 | 3.26 | 3.34 | 3.58 | 5 |
| phm | 3.15 | 3.15 | 3.15 | 3.15 | 3.16 | 3.16 | 3.17 | 3.24 |

SISE_vel 95% [mm/s], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 0.856 | 0.962 | 1.06 | 1.15 | 1.32 | 1.47 | 1.73 | 2.36 |
| csac | 4.01 | 4.47 | 4.93 | 5.39 | 6.34 | 7.29 | 9.18 | 14.9 |
| rafs | 0.05 | 0.0511 | 0.0523 | 0.0534 | 0.0558 | 0.0582 | 0.0634 | 0.08 |
| phm | 0.0239 | 0.0238 | 0.0238 | 0.0238 | 0.0238 | 0.0238 | 0.0238 | 0.0237 |

Maximum cadence U (largest tested value for which this and every smaller tested value stay within the limit):

| clock | L [h] | pos <= 40 m | pos <= 20 m | vel <= 1 cm/s | vel <= 2 mm/s | both 40 m and 1 cm/s |
|---|---|---|---|---|---|---|
| uso | 0 | 12 h | 8 h | 24 h (all tested) | 12 h | 12 h |
| uso | 1 | 12 h | 6 h | 24 h (all tested) | 12 h | 12 h |
| csac | 0 | 4 h | 2 h | 12 h | none (< 1 h) | 4 h |
| csac | 1 | 2 h | none (< 1 h) | 12 h | none (< 1 h) | 2 h |
| rafs | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| rafs | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |

"24 h (all tested)" means the limit holds for U = 24 h, the longest tested; the maximum may be larger. "none (< 1 h)" means the limit is exceeded already for U = 1 h.

Clock and orbit parts of SISE_pos 95% [m] and SISE_vel 95% [mm/s] at the critical cadence (L = 0 h). Critical cadence = the smallest tested U at which the full SISE exceeds 40 m or 1 cm/s; if none, U = 24 h. Clock-only keeps only c db (c dd) and its message error, orbit-only only r (v). The three 95th percentiles of one row do not add.

| clock | critical U [h] | pos all | pos clock only | pos orbit only | vel all | vel clock only | vel orbit only | consider terms removed (pos all / vel all) |
|---|---|---|---|---|---|---|---|---|
| uso | 24 | 89.5 | 89.5 | 0.348 | 2.29 | 2.29 | 0.0204 | 86.8 / 2.24 |
| csac | 6 | 64.7 | 64.7 | 0.362 | 5.6 | 5.6 | 0.0211 | 50.2 / 4.11 |
| rafs | 24 | 4.79 | 4.78 | 0.372 | 0.0778 | 0.0767 | 0.0216 | 0.681 / 0.018 |
| phm | 24 | 3.23 | 3.22 | 0.377 | 0.0237 | 0.0137 | 0.0219 | 0.341 / 0.017 |

Largest consider groups, 4-D position rms over cutoffs and satellites [m], at message age 0 / 6 / 12 / 24 h (first listed clock):

| clock | age | filter (x) | clock_model | gnss_orbit | gnss_clock | lunar_ephemeris | lunar_orientation | total |
|---|---|---|---|---|---|---|---|---|
| uso | 0h | 0.325 | 0.00933 | 0.572 | 0.514 | 1.53 | 0.017 | 1.75 |
| uso | 6h | 10.2 | 0.896 | 2.73 | 2.46 | 1.52 | 0.0188 | 11 |
| uso | 12h | 27.8 | 3.4 | 5.04 | 4.53 | 1.56 | 0.0235 | 28.8 |
| uso | 24h | 77.2 | 13.3 | 9.69 | 8.71 | 1.78 | 0.0374 | 79.4 |
| csac | 0h | 0.901 | 0.145 | 0.411 | 0.37 | 1.53 | 0.0176 | 1.86 |
| csac | 6h | 41.8 | 37.5 | 1.35 | 1.22 | 1.52 | 0.0191 | 56.2 |
| csac | 12h | 100 | 124 | 2.36 | 2.12 | 1.55 | 0.0226 | 159 |
| csac | 24h | 259 | 441 | 4.4 | 3.96 | 1.75 | 0.0333 | 512 |
| rafs | 0h | 0.169 | 0.171 | 0.231 | 0.207 | 1.55 | 0.0169 | 1.6 |
| rafs | 6h | 0.239 | 0.653 | 0.257 | 0.229 | 1.55 | 0.0174 | 1.73 |
| rafs | 12h | 0.323 | 1.34 | 0.285 | 0.253 | 1.56 | 0.0176 | 2.12 |
| rafs | 24h | 0.525 | 3.22 | 0.348 | 0.307 | 1.63 | 0.0184 | 3.68 |
| phm | 0h | 0.16 | 0.00593 | 0.206 | 0.183 | 1.58 | 0.0168 | 1.61 |
| phm | 6h | 0.167 | 0.0113 | 0.214 | 0.188 | 1.59 | 0.0173 | 1.62 |
| phm | 12h | 0.178 | 0.0187 | 0.222 | 0.193 | 1.61 | 0.0174 | 1.65 |
| phm | 24h | 0.211 | 0.0388 | 0.24 | 0.205 | 1.69 | 0.0182 | 1.74 |

## S-ELFO, Earth stations

SISE_pos 95% [m], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 11.5 | 12.9 | 14.8 | 16.9 | 22.1 | 28.3 | 43.3 | 103 |
| csac | 58.2 | 67.7 | 78.5 | 91 | 121 | 157 | 248 | 659 |
| rafs | 7.13 | 7.24 | 7.37 | 7.46 | 7.64 | 7.77 | 7.91 | 8.09 |
| phm | 7.12 | 7.23 | 7.36 | 7.45 | 7.62 | 7.74 | 7.84 | 7.62 |

SISE_vel 95% [mm/s], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 1.16 | 1.25 | 1.33 | 1.4 | 1.54 | 1.67 | 1.89 | 2.46 |
| csac | 5.23 | 5.63 | 6.05 | 6.47 | 7.33 | 8.23 | 10 | 15.6 |
| rafs | 0.474 | 0.502 | 0.516 | 0.534 | 0.548 | 0.551 | 0.548 | 0.525 |
| phm | 0.473 | 0.501 | 0.516 | 0.534 | 0.547 | 0.55 | 0.547 | 0.524 |

SISE_pos 95% [m], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 14.3 | 16.1 | 18.3 | 20.7 | 26.4 | 33.1 | 48.9 | 110 |
| csac | 75.8 | 86.6 | 99 | 113 | 146 | 185 | 283 | 713 |
| rafs | 7.36 | 7.48 | 7.57 | 7.67 | 7.81 | 7.92 | 7.98 | 8.22 |
| phm | 7.35 | 7.47 | 7.56 | 7.65 | 7.78 | 7.87 | 7.9 | 7.65 |

SISE_vel 95% [mm/s], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 1.33 | 1.4 | 1.46 | 1.53 | 1.65 | 1.77 | 1.98 | 2.53 |
| csac | 5.97 | 6.37 | 6.78 | 7.19 | 8.06 | 8.94 | 10.7 | 16.3 |
| rafs | 0.535 | 0.543 | 0.56 | 0.562 | 0.562 | 0.561 | 0.553 | 0.53 |
| phm | 0.534 | 0.542 | 0.559 | 0.561 | 0.561 | 0.561 | 0.552 | 0.528 |

Maximum cadence U (largest tested value for which this and every smaller tested value stay within the limit):

| clock | L [h] | pos <= 40 m | pos <= 20 m | vel <= 1 cm/s | vel <= 2 mm/s | both 40 m and 1 cm/s |
|---|---|---|---|---|---|---|
| uso | 0 | 8 h | 4 h | 24 h (all tested) | 12 h | 8 h |
| uso | 1 | 8 h | 3 h | 24 h (all tested) | 12 h | 8 h |
| csac | 0 | none (< 1 h) | none (< 1 h) | 8 h | none (< 1 h) | none (< 1 h) |
| csac | 1 | none (< 1 h) | none (< 1 h) | 8 h | none (< 1 h) | none (< 1 h) |
| rafs | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| rafs | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |

"24 h (all tested)" means the limit holds for U = 24 h, the longest tested; the maximum may be larger. "none (< 1 h)" means the limit is exceeded already for U = 1 h.

Clock and orbit parts of SISE_pos 95% [m] and SISE_vel 95% [mm/s] at the critical cadence (L = 0 h). Critical cadence = the smallest tested U at which the full SISE exceeds 40 m or 1 cm/s; if none, U = 24 h. Clock-only keeps only c db (c dd) and its message error, orbit-only only r (v). The three 95th percentiles of one row do not add.

| clock | critical U [h] | pos all | pos clock only | pos orbit only | vel all | vel clock only | vel orbit only | consider terms removed (pos all / vel all) |
|---|---|---|---|---|---|---|---|---|
| uso | 12 | 43.3 | 43.1 | 7.84 | 1.89 | 1.81 | 0.547 | 42.8 / 1.8 |
| csac | 1 | 58.2 | 58.1 | 7.12 | 5.23 | 5.22 | 0.473 | 45.1 / 3.89 |
| rafs | 24 | 8.09 | 4.27 | 7.62 | 0.525 | 0.0795 | 0.524 | 0.879 / 0.0557 |
| phm | 24 | 7.62 | 0.198 | 7.62 | 0.524 | 0.00266 | 0.524 | 0.662 / 0.0555 |

Largest consider groups, 4-D position rms over cutoffs and satellites [m], at message age 0 / 6 / 12 / 24 h (first listed clock):

| clock | age | filter (x) | clock_model | lunar_ephemeris | range_bias | stations | lunar_orientation | total |
|---|---|---|---|---|---|---|---|---|
| uso | 0h | 3.9 | 0.304 | 3.3 | 1.27 | 0.0854 | 0.0109 | 5.27 |
| uso | 6h | 16.3 | 1.75 | 3.67 | 1.55 | 0.103 | 0.0122 | 16.9 |
| uso | 12h | 35.4 | 4.78 | 3.64 | 1.52 | 0.104 | 0.0131 | 36 |
| uso | 24h | 87.2 | 15.7 | 3.58 | 1.44 | 0.1 | 0.0143 | 88.7 |
| csac | 0h | 17.8 | 13.9 | 3.3 | 1.27 | 0.0854 | 0.0109 | 22.9 |
| csac | 6h | 62.4 | 67.5 | 3.67 | 1.55 | 0.103 | 0.0122 | 92 |
| csac | 12h | 126 | 170 | 3.64 | 1.52 | 0.104 | 0.0131 | 211 |
| csac | 24h | 291 | 520 | 3.58 | 1.44 | 0.1 | 0.0143 | 596 |
| rafs | 0h | 0.304 | 0.271 | 3.3 | 1.27 | 0.0854 | 0.0109 | 3.56 |
| rafs | 6h | 0.389 | 0.831 | 3.67 | 1.55 | 0.103 | 0.0122 | 4.09 |
| rafs | 12h | 0.46 | 1.57 | 3.64 | 1.52 | 0.104 | 0.0131 | 4.27 |
| rafs | 24h | 0.645 | 3.55 | 3.58 | 1.44 | 0.1 | 0.0143 | 5.28 |
| phm | 0h | 0.289 | 0.00554 | 3.3 | 1.27 | 0.0854 | 0.0109 | 3.55 |
| phm | 6h | 0.335 | 0.0122 | 3.67 | 1.55 | 0.103 | 0.0122 | 4 |
| phm | 12h | 0.35 | 0.0205 | 3.64 | 1.52 | 0.104 | 0.0131 | 3.96 |
| phm | 24h | 0.391 | 0.0421 | 3.58 | 1.44 | 0.1 | 0.0143 | 3.88 |

## S-ELFO, Earth + GPS + crosslinks + lunar station, lunar station considered (sensitivity)

SISE_pos 95% [m], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| rafs | 37.2 | 37.2 | 37.2 | 37.2 | 37.2 | 37.2 | 37.2 | 37.2 |

SISE_vel 95% [mm/s], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| rafs | 1.94 | 1.93 | 1.93 | 1.93 | 1.92 | 1.92 | 1.91 | 1.9 |

SISE_pos 95% [m], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| rafs | 37.2 | 37.2 | 37.2 | 37.2 | 37.2 | 37.2 | 37.2 | 37.2 |

SISE_vel 95% [mm/s], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| rafs | 1.92 | 1.93 | 1.92 | 1.92 | 1.92 | 1.92 | 1.91 | 1.9 |

Maximum cadence U (largest tested value for which this and every smaller tested value stay within the limit):

| clock | L [h] | pos <= 40 m | pos <= 20 m | vel <= 1 cm/s | vel <= 2 mm/s | both 40 m and 1 cm/s |
|---|---|---|---|---|---|---|
| rafs | 0 | 24 h (all tested) | none (< 1 h) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| rafs | 1 | 24 h (all tested) | none (< 1 h) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |

"24 h (all tested)" means the limit holds for U = 24 h, the longest tested; the maximum may be larger. "none (< 1 h)" means the limit is exceeded already for U = 1 h.

Clock and orbit parts of SISE_pos 95% [m] and SISE_vel 95% [mm/s] at the critical cadence (L = 0 h). Critical cadence = the smallest tested U at which the full SISE exceeds 40 m or 1 cm/s; if none, U = 24 h. Clock-only keeps only c db (c dd) and its message error, orbit-only only r (v). The three 95th percentiles of one row do not add.

| clock | critical U [h] | pos all | pos clock only | pos orbit only | vel all | vel clock only | vel orbit only | consider terms removed (pos all / vel all) |
|---|---|---|---|---|---|---|---|---|
| rafs | 24 | 37.2 | 3.59 | 37.2 | 1.9 | 0.0737 | 1.9 | 0.625 / 0.0112 |

Largest consider groups, 4-D position rms over cutoffs and satellites [m], at message age 0 / 6 / 12 / 24 h (first listed clock):

| clock | age | filter (x) | stations | clock_model | lunar_ephemeris | range_bias | lunar_orientation | total |
|---|---|---|---|---|---|---|---|---|
| rafs | 0h | 0.0545 | 17.6 | 0.0273 | 2.25 | 0.51 | 0.314 | 17.8 |
| rafs | 6h | 0.17 | 17.5 | 0.542 | 2.26 | 0.509 | 0.312 | 17.7 |
| rafs | 12h | 0.27 | 17.5 | 1.22 | 2.26 | 0.508 | 0.311 | 17.7 |
| rafs | 24h | 0.485 | 17.7 | 3.07 | 2.26 | 0.514 | 0.32 | 18.1 |

## CLFO, Earth + crosslinks

SISE_pos 95% [m], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 1.55 | 2.59 | 4.25 | 6.32 | 11.3 | 17.1 | 31.1 | 87.4 |
| csac | 10.1 | 18.4 | 27.8 | 38.5 | 64.2 | 95.6 | 175 | 547 |
| rafs | 1.38 | 1.41 | 1.41 | 1.41 | 1.44 | 1.55 | 1.88 | 3.71 |
| phm | 1.37 | 1.4 | 1.4 | 1.39 | 1.37 | 1.38 | 1.38 | 1.38 |

SISE_vel 95% [mm/s], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 0.524 | 0.691 | 0.828 | 0.945 | 1.14 | 1.31 | 1.6 | 2.27 |
| csac | 3.11 | 3.61 | 4.11 | 4.6 | 5.58 | 6.56 | 8.49 | 14.2 |
| rafs | 0.2 | 0.198 | 0.198 | 0.199 | 0.201 | 0.2 | 0.201 | 0.203 |
| phm | 0.199 | 0.197 | 0.197 | 0.197 | 0.199 | 0.199 | 0.199 | 0.199 |

SISE_pos 95% [m], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 3.08 | 4.82 | 6.94 | 9.34 | 14.9 | 21.2 | 36 | 94.2 |
| csac | 22.2 | 31.3 | 42.1 | 54.4 | 83.3 | 118 | 204 | 596 |
| rafs | 1.43 | 1.42 | 1.42 | 1.43 | 1.5 | 1.64 | 2.02 | 3.96 |
| phm | 1.42 | 1.41 | 1.39 | 1.38 | 1.37 | 1.38 | 1.38 | 1.38 |

SISE_vel 95% [mm/s], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| uso | 0.795 | 0.91 | 1.01 | 1.11 | 1.28 | 1.44 | 1.7 | 2.34 |
| csac | 4 | 4.45 | 4.91 | 5.38 | 6.32 | 7.27 | 9.17 | 14.9 |
| rafs | 0.196 | 0.197 | 0.198 | 0.2 | 0.201 | 0.2 | 0.202 | 0.203 |
| phm | 0.195 | 0.195 | 0.196 | 0.199 | 0.199 | 0.198 | 0.199 | 0.199 |

Maximum cadence U (largest tested value for which this and every smaller tested value stay within the limit):

| clock | L [h] | pos <= 40 m | pos <= 20 m | vel <= 1 cm/s | vel <= 2 mm/s | both 40 m and 1 cm/s |
|---|---|---|---|---|---|---|
| uso | 0 | 12 h | 8 h | 24 h (all tested) | 12 h | 12 h |
| uso | 1 | 12 h | 6 h | 24 h (all tested) | 12 h | 12 h |
| csac | 0 | 4 h | 2 h | 12 h | none (< 1 h) | 4 h |
| csac | 1 | 2 h | none (< 1 h) | 12 h | none (< 1 h) | 2 h |
| rafs | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| rafs | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| phm | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |

"24 h (all tested)" means the limit holds for U = 24 h, the longest tested; the maximum may be larger. "none (< 1 h)" means the limit is exceeded already for U = 1 h.

Clock and orbit parts of SISE_pos 95% [m] and SISE_vel 95% [mm/s] at the critical cadence (L = 0 h). Critical cadence = the smallest tested U at which the full SISE exceeds 40 m or 1 cm/s; if none, U = 24 h. Clock-only keeps only c db (c dd) and its message error, orbit-only only r (v). The three 95th percentiles of one row do not add.

| clock | critical U [h] | pos all | pos clock only | pos orbit only | vel all | vel clock only | vel orbit only | consider terms removed (pos all / vel all) |
|---|---|---|---|---|---|---|---|---|
| uso | 24 | 87.4 | 87.4 | 1.37 | 2.27 | 2.27 | 0.199 | 86.3 / 2.24 |
| csac | 6 | 64.2 | 64.2 | 1.37 | 5.58 | 5.58 | 0.199 | 50 / 4.1 |
| rafs | 24 | 3.71 | 3.64 | 1.37 | 0.203 | 0.0742 | 0.199 | 0.633 / 0.0546 |
| phm | 24 | 1.38 | 0.165 | 1.37 | 0.199 | 0.00249 | 0.199 | 0.178 / 0.0544 |

Largest consider groups, 4-D position rms over cutoffs and satellites [m], at message age 0 / 6 / 12 / 24 h (first listed clock):

| clock | age | filter (x) | clock_model | lunar_ephemeris | range_bias | stations | eop | total |
|---|---|---|---|---|---|---|---|---|
| uso | 0h | 0.114 | 0.0016 | 0.596 | 0.307 | 0.0218 | 0.00468 | 0.681 |
| uso | 6h | 9.99 | 0.869 | 0.596 | 0.308 | 0.0218 | 0.00468 | 10 |
| uso | 12h | 27.5 | 3.36 | 0.596 | 0.307 | 0.0218 | 0.00468 | 27.7 |
| uso | 24h | 76.8 | 13.2 | 0.596 | 0.307 | 0.0218 | 0.00468 | 77.9 |
| csac | 0h | 0.279 | 0.00983 | 0.596 | 0.307 | 0.0218 | 0.00468 | 0.727 |
| csac | 6h | 41.6 | 37.3 | 0.596 | 0.308 | 0.0218 | 0.00468 | 55.9 |
| csac | 12h | 100 | 123 | 0.596 | 0.307 | 0.0218 | 0.00468 | 159 |
| csac | 24h | 258 | 441 | 0.596 | 0.307 | 0.0218 | 0.00468 | 511 |
| rafs | 0h | 0.0715 | 0.0542 | 0.596 | 0.307 | 0.0218 | 0.00468 | 0.677 |
| rafs | 6h | 0.177 | 0.566 | 0.596 | 0.308 | 0.0218 | 0.00468 | 0.895 |
| rafs | 12h | 0.276 | 1.25 | 0.596 | 0.307 | 0.0218 | 0.00468 | 1.45 |
| rafs | 24h | 0.491 | 3.11 | 0.596 | 0.307 | 0.0218 | 0.00468 | 3.21 |
| phm | 0h | 0.0617 | 0.00223 | 0.596 | 0.307 | 0.0218 | 0.00468 | 0.674 |
| phm | 6h | 0.0746 | 0.00761 | 0.596 | 0.308 | 0.0218 | 0.00468 | 0.675 |
| phm | 12h | 0.0916 | 0.0148 | 0.596 | 0.307 | 0.0218 | 0.00468 | 0.677 |
| phm | 24h | 0.136 | 0.0342 | 0.596 | 0.307 | 0.0218 | 0.00468 | 0.685 |

## S-ELFO, Earth stations, ground time transfer 100 ns (sensitivity)

SISE_pos 95% [m], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| rafs | 8.7 | 8.89 | 9.09 | 9.28 | 9.67 | 10 | 10.8 | 13.4 |
| uso | 20.8 | 23.2 | 25.8 | 28.7 | 35.2 | 42.6 | 59.6 | 124 |

SISE_vel 95% [mm/s], latency L = 0 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| rafs | 0.476 | 0.504 | 0.519 | 0.537 | 0.55 | 0.553 | 0.55 | 0.529 |
| uso | 1.53 | 1.6 | 1.67 | 1.73 | 1.84 | 1.95 | 2.15 | 2.66 |

SISE_pos 95% [m], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| rafs | 9.07 | 9.28 | 9.46 | 9.65 | 10 | 10.4 | 11.1 | 13.8 |
| uso | 25.2 | 27.7 | 30.6 | 33.7 | 40.5 | 48.3 | 65.9 | 132 |

SISE_vel 95% [mm/s], latency L = 1 h; message age uniform on [L, L + U), message representation error included

| clock | U=1 h | U=2 h | U=3 h | U=4 h | U=6 h | U=8 h | U=12 h | U=24 h |
|---|---|---|---|---|---|---|---|---|
| rafs | 0.537 | 0.545 | 0.562 | 0.564 | 0.564 | 0.564 | 0.555 | 0.533 |
| uso | 1.67 | 1.73 | 1.78 | 1.84 | 1.94 | 2.04 | 2.23 | 2.73 |

Maximum cadence U (largest tested value for which this and every smaller tested value stay within the limit):

| clock | L [h] | pos <= 40 m | pos <= 20 m | vel <= 1 cm/s | vel <= 2 mm/s | both 40 m and 1 cm/s |
|---|---|---|---|---|---|---|
| rafs | 0 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| rafs | 1 | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) | 24 h (all tested) |
| uso | 0 | 6 h | none (< 1 h) | 24 h (all tested) | 8 h | 6 h |
| uso | 1 | 4 h | none (< 1 h) | 24 h (all tested) | 6 h | 4 h |

"24 h (all tested)" means the limit holds for U = 24 h, the longest tested; the maximum may be larger. "none (< 1 h)" means the limit is exceeded already for U = 1 h.

Clock and orbit parts of SISE_pos 95% [m] and SISE_vel 95% [mm/s] at the critical cadence (L = 0 h). Critical cadence = the smallest tested U at which the full SISE exceeds 40 m or 1 cm/s; if none, U = 24 h. Clock-only keeps only c db (c dd) and its message error, orbit-only only r (v). The three 95th percentiles of one row do not add.

| clock | critical U [h] | pos all | pos clock only | pos orbit only | vel all | vel clock only | vel orbit only | consider terms removed (pos all / vel all) |
|---|---|---|---|---|---|---|---|---|
| rafs | 24 | 13.4 | 12.4 | 7.62 | 0.529 | 0.136 | 0.524 | 4.56 / 0.0571 |
| uso | 8 | 42.6 | 42.4 | 7.74 | 1.95 | 1.87 | 0.55 | 42.1 / 1.86 |

Largest consider groups, 4-D position rms over cutoffs and satellites [m], at message age 0 / 6 / 12 / 24 h (first listed clock):

| clock | age | filter (x) | clock_model | lunar_ephemeris | range_bias | stations | lunar_orientation | total |
|---|---|---|---|---|---|---|---|---|
| rafs | 0h | 1.87 | 2.71 | 3.3 | 1.27 | 0.0854 | 0.0109 | 4.84 |
| rafs | 6h | 2.09 | 3.93 | 3.67 | 1.55 | 0.103 | 0.0122 | 5.97 |
| rafs | 12h | 2.31 | 5.3 | 3.64 | 1.52 | 0.104 | 0.0131 | 7 |
| rafs | 24h | 2.78 | 8.54 | 3.58 | 1.44 | 0.1 | 0.0143 | 9.78 |
| uso | 0h | 8.87 | 0.786 | 3.3 | 1.27 | 0.0854 | 0.0109 | 9.58 |
| uso | 6h | 24.6 | 2.98 | 3.67 | 1.55 | 0.103 | 0.0122 | 25.1 |
| uso | 12h | 46.2 | 6.79 | 3.64 | 1.52 | 0.104 | 0.0131 | 46.8 |
| uso | 24h | 102 | 19.3 | 3.58 | 1.44 | 0.1 | 0.0143 | 104 |

## Comparison with ATLAS Table 4 (velocity SISE of 2 mm/s)

ATLAS (Sesta et al. 2025, NAVIGATION 72(2), Table 4 as recorded in the project notes): a velocity SISE of 2 mm/s needs a data age of 4 h (RAFS), 3 h 15 min (miniRAFS), 2 h 15 min (USO). Below: the single message age at which this study's SISE_vel 95% (all satellites and cutoffs, message error included, no latency) first reaches 2 mm/s, from the curve on a 15 min age grid, linear interpolation. ATLAS's definition of 'data age' and of the SISE percentile are not verified here.

| architecture | clock | age at 2 mm/s [h] | age at 1 cm/s [h] | SISE_vel95 at age 0 [mm/s] | at 24 h [mm/s] | clock-only vel at age 4 h [mm/s] | orbit-only vel at age 4 h [mm/s] |
|---|---|---|---|---|---|---|---|
| S-ELFO, Earth + crosslinks | uso | 10.45 | not reached within 25 h | 0.351 | 3.04 | 1.25 | 0.286 |
| S-ELFO, Earth + crosslinks | csac | already at age 0 | 9.15 | 2.66 | 21 | 6.05 | 0.286 |
| S-ELFO, Earth + crosslinks | rafs | not reached within 25 h | not reached within 25 h | 0.282 | 0.291 | 0.0504 | 0.286 |
| S-ELFO, Earth + crosslinks | phm | not reached within 25 h | not reached within 25 h | 0.281 | 0.286 | 0.00211 | 0.286 |
| S-ELFO, Earth + GPS + crosslinks + lunar station | uso | 10.47 | not reached within 25 h | 0.347 | 3.04 | 1.24 | 0.298 |
| S-ELFO, Earth + GPS + crosslinks + lunar station | csac | already at age 0 | 9.15 | 2.66 | 21 | 6.05 | 0.298 |
| S-ELFO, Earth + GPS + crosslinks + lunar station | rafs | not reached within 25 h | not reached within 25 h | 0.294 | 0.302 | 0.05 | 0.299 |
| S-ELFO, Earth + GPS + crosslinks + lunar station | phm | not reached within 25 h | not reached within 25 h | 0.293 | 0.298 | 0.00209 | 0.299 |
| S-ELFO, GPS + crosslinks | uso | 10.19 | not reached within 25 h | 0.437 | 3.06 | 1.29 | 0.022 |
| S-ELFO, GPS + crosslinks | csac | already at age 0 | 9.13 | 2.68 | 21 | 6.07 | 0.0227 |
| S-ELFO, GPS + crosslinks | rafs | not reached within 25 h | not reached within 25 h | 0.0473 | 0.103 | 0.0539 | 0.0233 |
| S-ELFO, GPS + crosslinks | phm | not reached within 25 h | not reached within 25 h | 0.0248 | 0.0255 | 0.0136 | 0.0236 |
| S-ELFO, Earth stations | uso | 7.64 | not reached within 25 h | 1.1 | 3.23 | 1.54 | 0.6 |
| S-ELFO, Earth stations | csac | already at age 0 | 6.89 | 4.9 | 22.6 | 7.85 | 0.6 |
| S-ELFO, Earth stations | rafs | not reached within 25 h | not reached within 25 h | 0.488 | 0.588 | 0.0563 | 0.6 |
| S-ELFO, Earth stations | phm | not reached within 25 h | not reached within 25 h | 0.487 | 0.585 | 0.00232 | 0.6 |
| CLFO, Earth + crosslinks | uso | 10.46 | not reached within 25 h | 0.32 | 3.04 | 1.25 | 0.211 |
| CLFO, Earth + crosslinks | csac | already at age 0 | 9.15 | 2.66 | 21 | 6.05 | 0.211 |
| CLFO, Earth + crosslinks | rafs | not reached within 25 h | not reached within 25 h | 0.208 | 0.214 | 0.0505 | 0.211 |
| CLFO, Earth + crosslinks | phm | not reached within 25 h | not reached within 25 h | 0.207 | 0.207 | 0.00213 | 0.211 |
| S-ELFO, Earth stations tt 100 ns | rafs | not reached within 25 h | not reached within 25 h | 0.49 | 0.592 | 0.115 | 0.6 |
| S-ELFO, Earth stations tt 100 ns | uso | 4.77 | not reached within 25 h | 1.47 | 3.41 | 1.86 | 0.6 |

