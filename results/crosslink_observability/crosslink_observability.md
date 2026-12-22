# Crosslink-only observability and hold time

Question: how long can the constellation hold a given SISE on inter-satellite links alone, and which directions are weakly observable? The expectation was that a few weakly observable directions set the hold time. Six satellites per design, epoch 2026-03-01 00:00 TDB, filter model degree 20 + Earth + Sun + SRP + solid tide. Everything is linear covariance analysis about the reference trajectories (no data are simulated).

## a. Observability against arc length (crosslinks only)

Setup: crosslink two-way range and two-way time transfer, 0.3 m each, 60 s grid, visibility as built (segment clears the Moon sphere + 50 km, range <= 20 000 km); two-state clocks without process noise; no prior; SRP scale not estimated. The information of the data alone is mapped to the first epoch. **Scaling of the SVD:** x_s = x / sigma with sigma = 1 km, 1 m/s per orbit axis and 1 microsecond, 1e-10 for clock phase and frequency; singular values are those of the scaled square-root information R0 (the information matrix has their squares) and depend on this scaling; the fractions and the rotation sigmas in physical units do not.

### S-ELFO

Check: SVD of the stacked whitened measurement matrix agrees with the filter's R0 to 3.2e-10 relative (all non-zero singular values, shortest arc, dynamic range 2.8e+07).

| arc [d] | rows | zero 1 / largest | zero 2 / largest | 3rd smallest / largest | sin(angle) null space vs offset+rate | 3 weakest sv (scaled) | rotation fraction of the 3 weakest | sigma rotation, rms of 3 axes [urad] | implied position error [m] | smallest orbit sv, clocks eliminated | rotation sigma, constellation only [urad] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 10354 | 4.4e-16 | 7.5e-17 | 3.5e-08 | 7.4e-12 | 33.5, 14.4, 0.12 | 1.000 | 173 | 3.41e+03 | 0.12 | 173 |
| 0.5 | 20676 | 4.4e-16 | 7.4e-17 | 1.1e-07 | 1.3e-12 | 175, 69.9, 1.37 | 1.000 | 15.1 | 298 | 1.37 | 15.1 |
| 1 | 41288 | 9.6e-17 | 9.6e-17 | 3.5e-07 | 9.1e-14 | 1.11e+03, 733, 18.6 | 0.999 | 1.11 | 21.9 | 18.6 | 1.11 |
| 2 | 82546 | 9.9e-17 | 2.5e-17 | 2.1e-06 | 1.2e-13 | 5.41e+03, 3.77e+03, 277 | 0.999 | 0.0748 | 1.48 | 277 | 0.0748 |
| 4 | 165110 | 9.9e-17 | 5.1e-17 | 4.7e-06 | 3.0e-13 | 1.47e+04, 1.06e+04, 1.66e+03 | 0.996 | 0.0126 | 0.25 | 1.66e+03 | 0.0126 |
| 7 | 288988 | 1.0e-16 | 1.0e-17 | 7.9e-06 | 9.4e-13 | 2.92e+04, 2.23e+04, 6.5e+03 | 0.990 | 0.00345 | 0.0668 | 6.5e+03 | 0.00345 |
| 14 | 578076 | 1.0e-16 | 1.0e-16 | 1.3e-05 | 3.6e-12 | 5.26e+04, 4.63e+04, 2.94e+04 | 0.984 | 0.00101 | 0.0181 | 2.94e+04 | 0.00101 |

Weakest non-zero directions (rank 1 = weakest): fractions of the unit right singular vector in the three rotations (subspace), the size mode, the clock states, the rest; cos^2 with each rotation axis x, y, z.

| arc [d] | rank | sv (scaled) | rotation subspace | cos^2 x, y, z | size | clock states | other orbit |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 18.6 | 1.0000 | 0.543, 0.442, 0.142 | 0.000 | 0.000 | 0.000 |
| 1 | 2 | 733 | 0.9995 | 0.448, 0.492, 0.088 | 0.000 | 0.000 | 0.001 |
| 1 | 3 | 1.11e+03 | 0.9997 | 0.008, 0.065, 0.769 | 0.000 | 0.000 | 0.000 |
| 1 | 4 | 2.22e+04 | 0.0004 | 0.000, 0.000, 0.000 | 0.006 | 0.000 | 0.994 |
| 1 | 5 | 3.61e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.288 | 0.000 | 0.712 |
| 1 | 6 | 4.36e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 7 | 1 | 6.5e+03 | 0.9993 | 0.991, 0.018, 0.002 | 0.000 | 0.000 | 0.001 |
| 7 | 2 | 2.23e+04 | 0.9897 | 0.008, 0.764, 0.425 | 0.000 | 0.000 | 0.010 |
| 7 | 3 | 2.92e+04 | 0.9899 | 0.001, 0.206, 0.566 | 0.000 | 0.000 | 0.010 |
| 7 | 4 | 6.27e+04 | 0.0044 | 0.000, 0.004, 0.000 | 0.000 | 0.000 | 0.996 |
| 7 | 5 | 1.18e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | -0.000 |
| 7 | 6 | 1.2e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | -0.000 |
| 14 | 1 | 2.94e+04 | 0.9913 | 0.712, 0.185, 0.121 | 0.000 | 0.000 | 0.009 |
| 14 | 2 | 4.63e+04 | 0.9837 | 0.261, 0.735, 0.118 | 0.000 | 0.000 | 0.016 |
| 14 | 3 | 5.26e+04 | 0.9929 | 0.019, 0.063, 0.749 | 0.000 | 0.000 | 0.007 |
| 14 | 4 | 8.75e+04 | 0.0024 | 0.002, 0.001, 0.000 | 0.000 | 0.000 | 0.998 |
| 14 | 5 | 1.67e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | -0.000 |
| 14 | 6 | 1.7e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |

Smallest orbit singular value grows as arc^3.73 between 0.25 and 2 d.
Smallest orbit singular value grows as arc^2.40 between 2 and 14 d.

### S-ELFO with the NRHO spacecraft

Check: SVD of the stacked whitened measurement matrix agrees with the filter's R0 to 2.7e-11 relative (all non-zero singular values, shortest arc, dynamic range 2.2e+07).

| arc [d] | rows | zero 1 / largest | zero 2 / largest | 3rd smallest / largest | sin(angle) null space vs offset+rate | 3 weakest sv (scaled) | rotation fraction of the 3 weakest | sigma rotation, rms of 3 axes [urad] | implied position error [m] | smallest orbit sv, clocks eliminated | rotation sigma, constellation only [urad] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 14628 | 7.2e-17 | 7.2e-17 | 4.6e-08 | 4.9e-12 | 33.7, 29.4, 0.16 | 1.000 | 49 | 2.36e+03 | 0.16 | 49 |
| 0.5 | 29270 | 7.4e-17 | 7.4e-17 | 1.4e-07 | 5.6e-13 | 179, 156, 1.81 | 1.000 | 4.32 | 208 | 1.81 | 4.32 |
| 1 | 58454 | 9.6e-17 | 8.6e-17 | 3.2e-07 | 5.2e-13 | 1.14e+03, 786, 18.8 | 1.000 | 0.419 | 20.1 | 18.8 | 0.419 |
| 2 | 116792 | 9.9e-17 | 2.1e-17 | 1.5e-06 | 1.6e-13 | 5.74e+03, 4.12e+03, 213 | 0.997 | 0.0373 | 1.78 | 213 | 0.0373 |
| 4 | 233084 | 1.0e-16 | 4.2e-17 | 2.9e-06 | 3.4e-13 | 1.65e+04, 1.08e+04, 1.18e+03 | 0.990 | 0.00688 | 0.324 | 1.18e+03 | 0.00682 |
| 7 | 408438 | 1.0e-16 | 3.3e-17 | 1.0e-05 | 9.1e-13 | 6.35e+04, 1.77e+04, 1.01e+04 | 0.781 | 0.00111 | 0.0433 | 1.01e+04 | 0.00111 |
| 14 | 816640 | 1.1e-16 | 9.2e-17 | 1.3e-05 | 2.8e-12 | 1.09e+05, 1.01e+05, 3.54e+04 | 0.201 | 0.000333 | 0.0113 | 3.54e+04 | 0.000336 |

Weakest non-zero directions (rank 1 = weakest): fractions of the unit right singular vector in the three rotations (subspace), the size mode, the clock states, the rest; cos^2 with each rotation axis x, y, z.

| arc [d] | rank | sv (scaled) | rotation subspace | cos^2 x, y, z | size | clock states | other orbit |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 18.8 | 1.0000 | 0.513, 0.432, 0.491 | 0.000 | 0.000 | 0.000 |
| 1 | 2 | 786 | 0.9997 | 0.459, 0.567, 0.231 | 0.000 | 0.000 | 0.000 |
| 1 | 3 | 1.14e+03 | 0.9996 | 0.027, 0.001, 0.278 | 0.000 | 0.000 | 0.000 |
| 1 | 4 | 2.42e+04 | 0.0003 | 0.000, 0.000, 0.000 | 0.009 | 0.000 | 0.991 |
| 1 | 5 | 3.16e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |
| 1 | 6 | 3.47e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.059 | 0.000 | 0.941 |
| 7 | 1 | 1.01e+04 | 0.9978 | 0.951, 0.012, 0.020 | 0.001 | 0.000 | 0.001 |
| 7 | 2 | 1.77e+04 | 0.9949 | 0.000, 0.907, 0.920 | 0.001 | 0.000 | 0.004 |
| 7 | 3 | 6.35e+04 | 0.7806 | 0.034, 0.063, 0.040 | 0.018 | 0.000 | 0.201 |
| 7 | 4 | 7.45e+04 | 0.1846 | 0.009, 0.014, 0.010 | 0.005 | 0.000 | 0.811 |
| 7 | 5 | 1.28e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | -0.000 |
| 7 | 6 | 1.3e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 14 | 1 | 3.54e+04 | 0.9831 | 0.768, 0.251, 0.085 | 0.009 | 0.000 | 0.008 |
| 14 | 2 | 1.01e+05 | 0.2007 | 0.003, 0.004, 0.086 | 0.003 | 0.000 | 0.797 |
| 14 | 3 | 1.09e+05 | 0.7842 | 0.020, 0.106, 0.521 | 0.011 | 0.000 | 0.205 |
| 14 | 4 | 1.81e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 14 | 5 | 1.83e+05 | 0.7284 | 0.161, 0.435, 0.188 | 0.001 | 0.000 | 0.271 |
| 14 | 6 | 1.84e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | -0.000 |

Smallest orbit singular value grows as arc^3.45 between 0.25 and 2 d.
Smallest orbit singular value grows as arc^2.72 between 2 and 14 d.

### CLFO

Check: SVD of the stacked whitened measurement matrix agrees with the filter's R0 to 5.1e-11 relative (all non-zero singular values, shortest arc, dynamic range 2.7e+06).

| arc [d] | rows | zero 1 / largest | zero 2 / largest | 3rd smallest / largest | sin(angle) null space vs offset+rate | 3 weakest sv (scaled) | rotation fraction of the 3 weakest | sigma rotation, rms of 3 axes [urad] | implied position error [m] | smallest orbit sv, clocks eliminated | rotation sigma, constellation only [urad] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 7208 | 9.2e-17 | 9.2e-17 | 3.7e-07 | 3.2e-12 | 16.2, 10.2, 0.83 | 1.000 | 73.9 | 483 | 0.83 | 73.9 |
| 0.5 | 14404 | 8.6e-17 | 8.6e-17 | 3.8e-07 | 9.8e-13 | 80.4, 35.5, 2.4 | 1.000 | 25.8 | 167 | 2.4 | 25.8 |
| 1 | 28800 | 9.1e-17 | 9.1e-17 | 7.4e-07 | 1.8e-13 | 167, 71.8, 11.2 | 1.000 | 5.74 | 36.1 | 11.2 | 5.74 |
| 2 | 57584 | 9.4e-17 | 9.4e-17 | 1.3e-06 | 3.2e-13 | 420, 140, 53.4 | 1.000 | 1.3 | 8.02 | 53.4 | 1.3 |
| 4 | 115158 | 1.4e-16 | 9.6e-17 | 1.5e-06 | 5.6e-13 | 1.15e+03, 323, 169 | 1.000 | 0.342 | 2.72 | 169 | 0.342 |
| 7 | 201536 | 2.2e-16 | 7.2e-17 | 2.9e-06 | 5.6e-13 | 2.43e+03, 1.05e+03, 743 | 1.000 | 0.0935 | 0.682 | 743 | 0.0935 |
| 14 | 403086 | 2.3e-16 | 7.0e-17 | 2.7e-06 | 3.0e-12 | 5.84e+03, 3.66e+03, 1.96e+03 | 1.000 | 0.0296 | 0.244 | 1.96e+03 | 0.0296 |

Weakest non-zero directions (rank 1 = weakest): fractions of the unit right singular vector in the three rotations (subspace), the size mode, the clock states, the rest; cos^2 with each rotation axis x, y, z.

| arc [d] | rank | sv (scaled) | rotation subspace | cos^2 x, y, z | size | clock states | other orbit |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 11.2 | 1.0000 | 0.012, 0.554, 0.129 | 0.000 | 0.000 | 0.000 |
| 1 | 2 | 71.8 | 1.0000 | 0.985, 0.307, 0.031 | 0.000 | 0.000 | 0.000 |
| 1 | 3 | 167 | 1.0000 | 0.003, 0.139, 0.840 | 0.000 | 0.000 | 0.000 |
| 1 | 4 | 1.25e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |
| 1 | 5 | 3.04e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 1 | 6 | 3.26e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |
| 7 | 1 | 743 | 1.0000 | 0.487, 0.855, 0.085 | 0.000 | 0.000 | 0.000 |
| 7 | 2 | 1.05e+03 | 1.0000 | 0.509, 0.089, 0.005 | 0.000 | 0.000 | 0.000 |
| 7 | 3 | 2.43e+03 | 0.9998 | 0.004, 0.056, 0.910 | 0.000 | 0.000 | 0.000 |
| 7 | 4 | 3.32e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |
| 7 | 5 | 8.18e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 7 | 6 | 9.49e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |
| 14 | 1 | 1.96e+03 | 1.0000 | 0.420, 0.681, 0.296 | 0.000 | 0.000 | 0.000 |
| 14 | 2 | 3.66e+03 | 0.9998 | 0.513, 0.007, 0.227 | 0.000 | 0.000 | 0.000 |
| 14 | 3 | 5.84e+03 | 0.9999 | 0.067, 0.312, 0.477 | 0.000 | 0.000 | 0.000 |
| 14 | 4 | 4.74e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |
| 14 | 5 | 1.16e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 14 | 6 | 1.35e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |

Smallest orbit singular value grows as arc^2.02 between 0.25 and 2 d.
Smallest orbit singular value grows as arc^1.91 between 2 and 14 d.

### CLFO with the NRHO spacecraft

Check: SVD of the stacked whitened measurement matrix agrees with the filter's R0 to 9.7e-11 relative (all non-zero singular values, shortest arc, dynamic range 1.3e+07).

| arc [d] | rows | zero 1 / largest | zero 2 / largest | 3rd smallest / largest | sin(angle) null space vs offset+rate | 3 weakest sv (scaled) | rotation fraction of the 3 weakest | sigma rotation, rms of 3 axes [urad] | implied position error [m] | smallest orbit sv, clocks eliminated | rotation sigma, constellation only [urad] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 11540 | 9.4e-17 | 9.4e-17 | 7.7e-08 | 3.8e-11 | 17.5, 15.7, 0.199 | 1.000 | 42.1 | 1.89e+03 | 0.199 | 42.1 |
| 0.5 | 23056 | 8.5e-17 | 8.5e-17 | 1.9e-07 | 2.3e-12 | 103, 79.8, 1.4 | 1.000 | 6.04 | 271 | 1.4 | 6.04 |
| 1 | 46092 | 9.3e-17 | 9.3e-17 | 9.2e-07 | 1.2e-13 | 859, 214, 16.7 | 1.000 | 0.55 | 22.6 | 16.7 | 0.549 |
| 2 | 92156 | 9.2e-17 | 9.2e-17 | 2.6e-06 | 1.4e-13 | 3.52e+03, 1.1e+03, 132 | 0.999 | 0.0841 | 2.89 | 132 | 0.0834 |
| 4 | 183530 | 8.0e-17 | 5.9e-17 | 2.8e-06 | 3.4e-13 | 8.97e+03, 5.18e+03, 555 | 0.997 | 0.0182 | 0.686 | 555 | 0.018 |
| 7 | 321748 | 2.0e-16 | 2.3e-17 | 1.8e-05 | 9.1e-13 | 6.29e+04, 1.3e+04, 5.65e+03 | 0.970 | 0.00218 | 0.0731 | 5.65e+03 | 0.00234 |
| 14 | 643500 | 2.0e-16 | 3.6e-17 | 3.3e-05 | 1.1e-12 | 1.06e+05, 9.3e+04, 2.93e+04 | 0.019 | 0.000525 | 0.0136 | 2.93e+04 | 0.000769 |

Weakest non-zero directions (rank 1 = weakest): fractions of the unit right singular vector in the three rotations (subspace), the size mode, the clock states, the rest; cos^2 with each rotation axis x, y, z.

| arc [d] | rank | sv (scaled) | rotation subspace | cos^2 x, y, z | size | clock states | other orbit |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 16.7 | 1.0000 | 0.490, 0.435, 0.551 | 0.000 | 0.000 | 0.000 |
| 1 | 2 | 214 | 1.0000 | 0.053, 0.097, 0.011 | 0.000 | 0.000 | 0.000 |
| 1 | 3 | 859 | 0.9999 | 0.457, 0.468, 0.438 | 0.000 | 0.000 | 0.000 |
| 1 | 4 | 1.62e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |
| 1 | 5 | 3.52e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 1.000 |
| 1 | 6 | 3.57e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 7 | 1 | 5.65e+03 | 0.9993 | 0.961, 0.009, 0.022 | 0.001 | 0.000 | 0.000 |
| 7 | 2 | 1.3e+04 | 0.9981 | 0.000, 0.958, 0.947 | 0.001 | 0.000 | 0.001 |
| 7 | 3 | 6.29e+04 | 0.9704 | 0.036, 0.032, 0.028 | 0.017 | 0.000 | 0.013 |
| 7 | 4 | 7.52e+04 | 0.0005 | 0.000, 0.000, 0.000 | 0.000 | 0.000 | 0.999 |
| 7 | 5 | 9.59e+04 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 7 | 6 | 1.07e+05 | 0.0002 | 0.000, 0.000, 0.000 | 0.001 | 0.000 | 0.999 |
| 14 | 1 | 2.93e+04 | 0.9862 | 0.765, 0.284, 0.119 | 0.011 | 0.000 | 0.003 |
| 14 | 2 | 9.3e+04 | 0.9565 | 0.010, 0.033, 0.302 | 0.008 | 0.000 | 0.035 |
| 14 | 3 | 1.06e+05 | 0.0188 | 0.000, 0.000, 0.002 | 0.000 | 0.000 | 0.981 |
| 14 | 4 | 1.36e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |
| 14 | 5 | 1.47e+05 | 0.2389 | 0.058, 0.160, 0.142 | 0.008 | 0.000 | 0.753 |
| 14 | 6 | 1.53e+05 | 0.0000 | 0.000, 0.000, 0.000 | 0.000 | 1.000 | 0.000 |

Smallest orbit singular value grows as arc^3.17 between 0.25 and 2 d.
Smallest orbit singular value grows as arc^2.88 between 2 and 14 d.

Visibility (fraction of the 14-day grid with a visible link): s_elfo_no_nrho: 0 of 15 constellation pairs never visible, mean over the visible pairs 0.96; clfo_no_nrho: 3 of 15 constellation pairs never visible, mean over the visible pairs 0.83.

## b. Adding a spacecraft on a southern L2 9:2 NRHO

CR3BP orbit (mu = 0.01215058560962404, JPL catalogue units): period 1.5088751753 (resonance 2/9 synodic month: 1.509150), closure after one period 5.7e-14. At the epoch the Earth-Moon distance is 374632 km (range over 17 d 374632-404384) and n = 2.8062e-06 rad/s, so the mapped orbit scales with these (the CR3BP value is a mean of 384400 km). MCI state at the epoch [km, km/s]: -5674.651283, 41234.960787, -55476.396276, 0.056472, 0.038959, 0.023181.

Ephemeris model (degree 20, Earth, Sun, SRP, tide) against the CR3BP orbit mapped with the instantaneous geometry (frame angle integrated as time):

| time [d] | 1 | 2 | 3 | 5 | 7 | 10 | 14 | 17 |
|---|---|---|---|---|---|---|---|---|
| position difference [km] | 399 | 786 | 1983 | 1719 | 5548 | 26928 | 12634 | 42455 |

Perilune passages in the ephemeris model (day, radius [km]): 3.16 d, 3153 km; 9.63 d, 2692 km; 16.12 d, 2504 km. The orbit stays bound and clear of the Moon for 17 d (smallest distance 2504 km from the centre); it departs from the CR3BP trajectory by up to 46670 km, mostly as a phase shift. For the geometry of crosslinks this is acceptable; no manoeuvres are modelled. Figure: nrho_trajectory.png.

Crosslinks of the NRHO spacecraft: same visibility rule, range limit raised from 20 000 km to 150 000 km. Comparison (arc length in d):

**CLFO**

| arc [d] | rotation sigma, no NRHO [urad] | with NRHO, constellation only [urad] | with NRHO, whole system [urad] | weakest orbit sv, no NRHO | weakest sv, constellation block with NRHO | weakest sv, whole system with NRHO |
|---|---|---|---|---|---|---|
| 0.25 | 73.9 | 42.1 | 42.1 | 0.83 | 1.44 | 0.199 |
| 0.5 | 25.8 | 6.04 | 6.04 | 2.4 | 10.3 | 1.4 |
| 1 | 5.74 | 0.549 | 0.55 | 11.2 | 121 | 16.7 |
| 2 | 1.3 | 0.0834 | 0.0841 | 53.4 | 692 | 132 |
| 4 | 0.342 | 0.018 | 0.0182 | 169 | 3.76e+03 | 555 |
| 7 | 0.0935 | 0.00234 | 0.00218 | 743 | 2.26e+04 | 5.65e+03 |
| 14 | 0.0296 | 0.000769 | 0.000525 | 1.96e+03 | 9.39e+04 | 2.93e+04 |

**S-ELFO**

| arc [d] | rotation sigma, no NRHO [urad] | with NRHO, constellation only [urad] | with NRHO, whole system [urad] | weakest orbit sv, no NRHO | weakest sv, constellation block with NRHO | weakest sv, whole system with NRHO |
|---|---|---|---|---|---|---|
| 0.25 | 173 | 49 | 49 | 0.12 | 0.424 | 0.16 |
| 0.5 | 15.1 | 4.32 | 4.32 | 1.37 | 4.8 | 1.81 |
| 1 | 1.11 | 0.419 | 0.419 | 18.6 | 49.5 | 18.8 |
| 2 | 0.0748 | 0.0373 | 0.0373 | 277 | 558 | 213 |
| 4 | 0.0126 | 0.00682 | 0.00688 | 1.66e+03 | 3.12e+03 | 1.18e+03 |
| 7 | 0.00345 | 0.00111 | 0.00111 | 6.5e+03 | 2.44e+04 | 1.01e+04 |
| 14 | 0.00101 | 0.000336 | 0.000333 | 2.94e+04 | 9.63e+04 | 3.54e+04 |

'Whole system' is the rotation of the constellation and the NRHO spacecraft together; 'constellation only' rotates the six satellites alone, with the NRHO states eliminated from the covariance. The datum is unchanged (two zero singular values) because the NRHO clock is only observed relative to the others.

## c. Hold time on crosslinks alone

Filter state after 3 days of Earth + crosslinks (S-ELFO and CLFO, RAFS clocks, physical consider groups of the scenario module, SRP scale per satellite estimated, prior 1 km, 1 m/s, 1 microsecond, 1e-10, 0.2 on the SRP scale), then crosslinks only for up to 14 d. At each cutoff (time since the last ground data) the message is predicted 0-24 h ahead as an upload would be, with the Chebyshev message representation error of the scenario module. SISE_pos is the LunaNet 4-D norm sqrt(dx^2 + dy^2 + dz^2 + (c dt)^2); its 95th percentile is the time-mixture percentile (sampling estimator, 4000 draws per epoch) over the six satellites and the ages of the window. **Positioning-user SISE:** the common clock offset is removed, c(dt_i - mean_j dt_j) with the mean over the six satellites (the part a positioning user's own clock absorbs), applied to the covariance and to the representation error. **Full 4-D** is the timing-user SISE. Grid 300 s with the measurement sigmas divided by sqrt(5) (information of five 60 s samples per sample) to hold the ~970 gravity sensitivities of each spacecraft in memory; reference sensitivities stored in single precision. Hold time: first cutoff at which the 24 h window percentile exceeds 40 m (LSIS-001, TBC), by linear interpolation. The NRHO spacecraft has no ground tracking and the same RAFS clock and SRP model.

Grid check: the scenario module's own Earth + crosslinks run on the 60 s grid (S-ELFO, 3 d, all physical groups, same message) gives a 24 h 95th percentile of 5.76 m and a mean position RSS of 2.51 m at age 0, against 5.58 m and 2.44 m on the 300 s grid at the first cutoff of part c (full 4-D).

### s elfo no nrho

54 states, 988 consider parameters, 143940 measurement rows. Hold time (window percentile): full4d_con: 5.0 d, full4d_x: not reached, positioning_con: not reached, positioning_x: not reached. Hold time (ages 0-1 h only): full4d_con: 5.5 d, full4d_x: not reached, positioning_con: not reached, positioning_x: not reached.

| time since ground data [d] | 4-D 95% (0-24 h) [m] | positioning-user 95% (0-24 h) | 4-D, ages 0-1 h | positioning, ages 0-1 h | 4-D 23-24 h | 4-D, filter covariance only (no consider) | position RSS age 0 / 24 h [m] |
|---|---|---|---|---|---|---|---|
| 0 | 5.6 +- 0.0 | 5.4 | 5.1 | 5.0 | 6.9 | 0.6 | 2.44 / 2.47 |
| 0.5 | 6.0 +- 0.0 | 5.4 | 4.9 | 4.9 | 7.7 | 0.7 | 2.35 / 2.39 |
| 1 | 7.0 +- 0.0 | 5.3 | 5.2 | 4.9 | 9.4 | 0.8 | 2.38 / 2.42 |
| 2 | 11.5 +- 0.0 | 5.1 | 7.9 | 4.6 | 15.0 | 1.2 | 2.23 / 2.27 |
| 3 | 18.9 +- 0.0 | 4.9 | 14.3 | 4.4 | 23.3 | 1.7 | 2.04 / 2.07 |
| 4 | 28.5 +- 0.0 | 4.7 | 23.0 | 4.2 | 33.8 | 2.3 | 1.88 / 1.90 |
| 5 | 40.3 +- 0.0 | 4.6 | 33.8 | 3.9 | 46.5 | 2.9 | 1.74 / 1.76 |
| 6 | 54.2 +- 0.0 | 4.4 | 46.7 | 3.6 | 61.4 | 3.6 | 1.62 / 1.64 |
| 7 | 70.2 +- 0.0 | 4.2 | 61.8 | 3.4 | 78.3 | 4.4 | 1.52 / 1.53 |
| 8 | 88.3 +- 0.0 | 4.1 | 78.9 | 3.2 | 97.4 | 5.2 | 1.42 / 1.43 |
| 9 | 108.4 +- 0.0 | 3.9 | 98.0 | 2.9 | 118.4 | 6.0 | 1.33 / 1.34 |
| 10 | 130.7 +- 0.0 | 3.8 | 119.1 | 2.7 | 141.6 | 6.9 | 1.25 / 1.26 |
| 11 | 155.0 +- 0.1 | 3.7 | 142.4 | 2.6 | 166.9 | 7.9 | 1.17 / 1.18 |
| 12 | 181.3 +- 0.1 | 3.6 | 167.7 | 2.4 | 194.2 | 8.8 | 1.10 / 1.11 |
| 13 | 209.8 +- 0.1 | 3.6 | 195.1 | 2.2 | 223.6 | 9.8 | 1.04 / 1.05 |
| 14 | 240.3 +- 0.1 | 3.5 | 224.7 | 2.1 | 255.2 | 10.9 | 0.97 / 0.98 |

Consider groups: RMS position error (mean over the six satellites) at age 24 h, at the first and the last cutoff [m]: gravity_commission 0.00 -> 0.00, gravity_omission 0.01 -> 0.03, lunar_ephemeris 2.59 -> 0.98, lunar_orientation 0.01 -> 0.06, stations 0.04 -> 0.01, eop 0.00 -> 0.00, range_bias 0.52 -> 0.26, tide 0.00 -> 0.00, clock_model 0.00 -> 0.00.

Clock error (c dt, RMS over satellites) by group at age 24 h, first -> last cutoff [m] (full / common offset removed): gravity_commission 0.00->0.00 / 0.00->0.00, gravity_omission 0.00->0.00 / 0.00->0.00, lunar_ephemeris 0.00->0.00 / 0.00->0.00, lunar_orientation 0.00->0.00 / 0.00->0.00, stations 0.00->0.00 / 0.00->0.00, eop 0.00->0.00 / 0.00->0.00, range_bias 0.00->0.00 / 0.00->0.00, tide 0.00->0.00 / 0.00->0.00, clock_model 3.08->130.48 / 2.77->2.80.

### s elfo nrho

63 states, 989 consider parameters, 201844 measurement rows. Hold time (window percentile): full4d_con: 5.2 d, full4d_x: not reached, positioning_con: not reached, positioning_x: not reached. Hold time (ages 0-1 h only): full4d_con: 5.7 d, full4d_x: not reached, positioning_con: not reached, positioning_x: not reached.

| time since ground data [d] | 4-D 95% (0-24 h) [m] | positioning-user 95% (0-24 h) | 4-D, ages 0-1 h | positioning, ages 0-1 h | 4-D 23-24 h | 4-D, filter covariance only (no consider) | position RSS age 0 / 24 h [m] |
|---|---|---|---|---|---|---|---|
| 0 | 5.1 +- 0.0 | 4.9 | 4.4 | 4.4 | 6.6 | 0.6 | 2.13 / 2.18 |
| 0.5 | 5.3 +- 0.0 | 4.6 | 4.0 | 4.0 | 7.3 | 0.7 | 1.92 / 1.97 |
| 1 | 6.3 +- 0.0 | 4.5 | 4.2 | 3.9 | 8.9 | 0.8 | 1.89 / 1.94 |
| 2 | 10.6 +- 0.0 | 4.0 | 7.1 | 3.1 | 14.0 | 1.1 | 1.52 / 1.55 |
| 3 | 17.5 +- 0.0 | 3.7 | 13.2 | 2.5 | 21.6 | 1.6 | 1.15 / 1.17 |
| 4 | 26.5 +- 0.0 | 3.6 | 21.3 | 2.1 | 31.4 | 2.1 | 0.97 / 0.98 |
| 5 | 37.4 +- 0.0 | 3.4 | 31.3 | 1.8 | 43.2 | 2.7 | 0.83 / 0.84 |
| 6 | 50.3 +- 0.0 | 3.4 | 43.3 | 1.5 | 56.9 | 3.4 | 0.68 / 0.69 |
| 7 | 65.1 +- 0.0 | 3.4 | 57.2 | 1.3 | 72.6 | 4.1 | 0.59 / 0.60 |
| 8 | 81.8 +- 0.0 | 3.3 | 73.1 | 1.3 | 90.2 | 4.8 | 0.57 / 0.57 |
| 9 | 100.5 +- 0.0 | 3.3 | 90.8 | 1.2 | 109.8 | 5.6 | 0.54 / 0.54 |
| 10 | 121.1 +- 0.0 | 3.3 | 110.4 | 0.8 | 131.2 | 6.4 | 0.35 / 0.36 |
| 11 | 143.6 +- 0.1 | 3.3 | 132.0 | 0.5 | 154.6 | 7.3 | 0.20 / 0.21 |
| 12 | 168.0 +- 0.1 | 3.3 | 155.4 | 0.4 | 179.9 | 8.2 | 0.15 / 0.16 |
| 13 | 194.3 +- 0.1 | 3.3 | 180.8 | 0.4 | 207.2 | 9.1 | 0.16 / 0.17 |
| 14 | 222.6 +- 0.1 | 3.3 | 208.1 | 0.4 | 236.4 | 10.1 | 0.21 / 0.21 |

Consider groups: RMS position error (mean over the six satellites) at age 24 h, at the first and the last cutoff [m]: gravity_commission 0.00 -> 0.00, gravity_omission 0.01 -> 0.03, lunar_ephemeris 2.28 -> 0.21, lunar_orientation 0.01 -> 0.03, stations 0.03 -> 0.00, eop 0.00 -> 0.00, range_bias 0.42 -> 0.02, tide 0.00 -> 0.00, clock_model 0.00 -> 0.00.

Clock error (c dt, RMS over satellites) by group at age 24 h, first -> last cutoff [m] (full / common offset removed): gravity_commission 0.00->0.00 / 0.00->0.00, gravity_omission 0.00->0.00 / 0.00->0.00, lunar_ephemeris 0.00->0.00 / 0.00->0.00, lunar_orientation 0.00->0.00 / 0.00->0.00, stations 0.00->0.00 / 0.00->0.00, eop 0.00->0.00 / 0.00->0.00, range_bias 0.00->0.00 / 0.00->0.00, tide 0.00->0.00 / 0.00->0.00, clock_model 3.07->120.88 / 2.77->2.80.

### clfo no nrho

54 states, 988 consider parameters, 101462 measurement rows. Hold time (window percentile): full4d_con: 5.0 d, full4d_x: not reached, positioning_con: not reached, positioning_x: not reached. Hold time (ages 0-1 h only): full4d_con: 5.5 d, full4d_x: not reached, positioning_con: not reached, positioning_x: not reached.

| time since ground data [d] | 4-D 95% (0-24 h) [m] | positioning-user 95% (0-24 h) | 4-D, ages 0-1 h | positioning, ages 0-1 h | 4-D 23-24 h | 4-D, filter covariance only (no consider) | position RSS age 0 / 24 h [m] |
|---|---|---|---|---|---|---|---|
| 0 | 3.7 +- 0.0 | 3.3 | 0.6 | 0.6 | 6.0 | 0.6 | 0.26 / 0.26 |
| 0.5 | 4.6 +- 0.0 | 3.3 | 1.2 | 0.6 | 7.1 | 0.7 | 0.26 / 0.26 |
| 1 | 6.1 +- 0.0 | 3.3 | 2.8 | 0.6 | 9.0 | 0.8 | 0.25 / 0.26 |
| 2 | 11.3 +- 0.0 | 3.3 | 7.4 | 0.6 | 14.9 | 1.2 | 0.25 / 0.25 |
| 3 | 18.8 +- 0.0 | 3.3 | 14.1 | 0.6 | 23.2 | 1.7 | 0.25 / 0.25 |
| 4 | 28.5 +- 0.0 | 3.3 | 22.9 | 0.6 | 33.8 | 2.3 | 0.25 / 0.25 |
| 5 | 40.3 +- 0.0 | 3.3 | 33.8 | 0.6 | 46.5 | 2.9 | 0.25 / 0.25 |
| 6 | 54.2 +- 0.0 | 3.3 | 46.7 | 0.6 | 61.4 | 3.6 | 0.24 / 0.24 |
| 7 | 70.2 +- 0.0 | 3.3 | 61.8 | 0.5 | 78.3 | 4.4 | 0.24 / 0.24 |
| 8 | 88.3 +- 0.0 | 3.3 | 78.9 | 0.5 | 97.4 | 5.2 | 0.24 / 0.24 |
| 9 | 108.5 +- 0.0 | 3.3 | 98.0 | 0.5 | 118.5 | 6.0 | 0.23 / 0.23 |
| 10 | 130.7 +- 0.0 | 3.3 | 119.2 | 0.5 | 141.6 | 6.9 | 0.23 / 0.23 |
| 11 | 155.0 +- 0.1 | 3.3 | 142.5 | 0.5 | 166.9 | 7.9 | 0.22 / 0.22 |
| 12 | 181.4 +- 0.1 | 3.3 | 167.7 | 0.5 | 194.3 | 8.8 | 0.22 / 0.22 |
| 13 | 209.8 +- 0.1 | 3.3 | 195.2 | 0.5 | 223.6 | 9.8 | 0.22 / 0.22 |
| 14 | 240.3 +- 0.1 | 3.3 | 224.7 | 0.5 | 255.2 | 10.9 | 0.22 / 0.22 |

Consider groups: RMS position error (mean over the six satellites) at age 24 h, at the first and the last cutoff [m]: gravity_commission 0.00 -> 0.00, gravity_omission 0.00 -> 0.00, lunar_ephemeris 0.21 -> 0.16, lunar_orientation 0.00 -> 0.07, stations 0.02 -> 0.01, eop 0.00 -> 0.00, range_bias 0.15 -> 0.14, tide 0.00 -> 0.00, clock_model 0.00 -> 0.00.

Clock error (c dt, RMS over satellites) by group at age 24 h, first -> last cutoff [m] (full / common offset removed): gravity_commission 0.00->0.00 / 0.00->0.00, gravity_omission 0.00->0.00 / 0.00->0.00, lunar_ephemeris 0.00->0.00 / 0.00->0.00, lunar_orientation 0.00->0.00 / 0.00->0.00, stations 0.00->0.00 / 0.00->0.00, eop 0.00->0.00 / 0.00->0.00, range_bias 0.00->0.00 / 0.00->0.00, tide 0.00->0.00 / 0.00->0.00, clock_model 3.09->130.50 / 2.78->2.82.

### clfo nrho

63 states, 989 consider parameters, 159784 measurement rows. Hold time (window percentile): full4d_con: 5.2 d, full4d_x: not reached, positioning_con: not reached, positioning_x: not reached. Hold time (ages 0-1 h only): full4d_con: 5.7 d, full4d_x: not reached, positioning_con: not reached, positioning_x: not reached.

| time since ground data [d] | 4-D 95% (0-24 h) [m] | positioning-user 95% (0-24 h) | 4-D, ages 0-1 h | positioning, ages 0-1 h | 4-D 23-24 h | 4-D, filter covariance only (no consider) | position RSS age 0 / 24 h [m] |
|---|---|---|---|---|---|---|---|
| 0 | 3.6 +- 0.0 | 3.3 | 0.5 | 0.5 | 5.9 | 0.6 | 0.21 / 0.21 |
| 0.5 | 4.4 +- 0.0 | 3.3 | 1.1 | 0.5 | 6.9 | 0.7 | 0.19 / 0.19 |
| 1 | 5.8 +- 0.0 | 3.3 | 2.6 | 0.4 | 8.6 | 0.8 | 0.19 / 0.18 |
| 2 | 10.5 +- 0.0 | 3.3 | 6.9 | 0.3 | 14.0 | 1.1 | 0.12 / 0.12 |
| 3 | 17.5 +- 0.0 | 3.3 | 13.1 | 0.2 | 21.6 | 1.6 | 0.10 / 0.10 |
| 4 | 26.5 +- 0.0 | 3.3 | 21.3 | 0.2 | 31.4 | 2.1 | 0.09 / 0.10 |
| 5 | 37.4 +- 0.0 | 3.3 | 31.3 | 0.2 | 43.2 | 2.7 | 0.09 / 0.10 |
| 6 | 50.3 +- 0.0 | 3.3 | 43.3 | 0.2 | 56.9 | 3.4 | 0.10 / 0.10 |
| 7 | 65.1 +- 0.0 | 3.3 | 57.3 | 0.2 | 72.6 | 4.1 | 0.13 / 0.13 |
| 8 | 81.8 +- 0.0 | 3.3 | 73.1 | 0.3 | 90.3 | 4.8 | 0.13 / 0.14 |
| 9 | 100.5 +- 0.0 | 3.3 | 90.8 | 0.2 | 109.8 | 5.6 | 0.13 / 0.13 |
| 10 | 121.1 +- 0.0 | 3.3 | 110.4 | 0.2 | 131.2 | 6.4 | 0.11 / 0.11 |
| 11 | 143.6 +- 0.1 | 3.3 | 132.0 | 0.2 | 154.7 | 7.3 | 0.10 / 0.10 |
| 12 | 168.0 +- 0.1 | 3.3 | 155.4 | 0.2 | 180.0 | 8.2 | 0.09 / 0.10 |
| 13 | 194.4 +- 0.1 | 3.3 | 180.8 | 0.2 | 207.2 | 9.1 | 0.10 / 0.11 |
| 14 | 222.7 +- 0.1 | 3.3 | 208.2 | 0.3 | 236.4 | 10.1 | 0.15 / 0.15 |

Consider groups: RMS position error (mean over the six satellites) at age 24 h, at the first and the last cutoff [m]: gravity_commission 0.00 -> 0.00, gravity_omission 0.00 -> 0.01, lunar_ephemeris 0.19 -> 0.15, lunar_orientation 0.00 -> 0.02, stations 0.01 -> 0.00, eop 0.00 -> 0.00, range_bias 0.09 -> 0.01, tide 0.00 -> 0.00, clock_model 0.00 -> 0.00.

Clock error (c dt, RMS over satellites) by group at age 24 h, first -> last cutoff [m] (full / common offset removed): gravity_commission 0.00->0.00 / 0.00->0.00, gravity_omission 0.00->0.00 / 0.00->0.00, lunar_ephemeris 0.00->0.00 / 0.00->0.00, lunar_orientation 0.00->0.00 / 0.00->0.00, stations 0.00->0.00 / 0.00->0.00, eop 0.00->0.00 / 0.00->0.00, range_bias 0.00->0.00 / 0.00->0.00, tide 0.00->0.00 / 0.00->0.00, clock_model 3.08->120.90 / 2.77->2.81.

## Answer: how long crosslinks alone hold the SISE

**Directions.** Besides the two exact datum zeros (common clock phase and frequency, which no crosslink can ever observe: relative singular values <= 3e-16), the three weakest orbit directions of both designs are rigid rotations of the whole constellation about the Moon: at least 0.990 of each lies in the rotation subspace for arcs of 1-4 d (S-ELFO 14 d: 0.984); they are separated from the fourth direction by a factor 20 (S-ELFO, 1 d). They are made observable only by the dynamics (the singular values are ~0.1 at 6 h and grow as about the 3.7th power of the arc), the effect behind the Hill and Born (2007) proposal (their paper was not read here); with ideal dynamics and 0.3 m crosslinks the implied rotation sigma (rms of three axes) is 173 urad (3410 m) at 6 h, 1.11 urad (22 m) at 1 d, 0.075 urad (1.5 m) at 2 d and 1.01 nrad (1.8 cm) at 14 d (S-ELFO). So the directions are very weak on arcs shorter than about a day and well observed beyond a few days; this is an ideal-model result (no model error, no process noise, no prior).

**NRHO link.** The datum zeros are unchanged. The rotation of the whole system (constellation and NRHO spacecraft together) is as weak as before (weakest orbit singular value 18.8 vs 18.6 at 1 d): crosslinks are invariant to a common rotation, whatever the number of nodes. The rotation of the six satellites relative to the NRHO spacecraft is better observed: the constellation-only sigma falls from 1.11 to 0.42 urad at 1 d and from 1.01 to 0.34 nrad at 14 d (S-ELFO), a factor of two to four, presumably because the NRHO spacecraft sees the constellation from far outside and constrains its orientation relative to the NRHO's own (Earth-perturbed) dynamics. It does not turn the rotations into well-determined absolute directions.

**Hold time (LSIS-001: 40 m, 95%, TBC).** With the physical consider groups, RAFS clocks and 3 d of Earth + crosslinks data, the full 4-D SISE (timing user) first exceeds 40 m after 5.0 d (S-ELFO), 5.2 d with the NRHO link, 5.0 d (CLFO) and 5.2 d (CLFO with NRHO). It is set by the common clock mode: the drift-rate consider group (an assumption: 1e-13 per day for the RAFS class) grows to 130 m of clock error at 14 d, and its part that is not common to all satellites stays 2.8 m. The filter covariance alone (no consider groups) would give 11 m at 14 d. The positioning-user SISE (common offset removed) does not exceed 40 m within 14 d: it is 5.4 m at the first cutoff and 3.5 m at 14 d (S-ELFO), 3.3 m (CLFO). The NRHO link changes the hold time of the 4-D SISE by less than 0.3 d.

**Drift-rate sensitivity.** The RAFS drift-rate prior of 1e-13 per day is an assumption; the Safran datasheet gives a typical drift below 1e-10 per year (2.74e-13 per day, 2.738 times larger). The drift-rate group enters the consider covariance only through its own term, so one filter run per design gives both priors exactly (no NRHO link). With the datasheet value the hold time is 2.5 d (S-ELFO) and 2.5 d (CLFO), against 5.0 d and 5.0 d with the assumed prior in the same run.

**The expectation that a few weakly observable directions set the hold time is therefore only partly supported.** The directions that crosslinks cannot observe by themselves exist and are rotations (plus the common clock), but the hold time found here is not set by them: for positioning users the error does not grow at all within 14 d in this model (the rotations are determined by the dynamics to centimetres after the first days, and the Earth-station data fix the absolute frame at the start), and for timing users it is set by the unobservable common clock rate and its assumed drift. The conclusion depends on the dynamics being correct (the consider groups include only the gravity, ephemeris, orientation, tide, SRP and station terms of the scenario module; constant over the arc) and on the 1e-13 per day clock drift-rate assumption.

