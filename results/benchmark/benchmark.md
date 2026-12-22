# Benchmark: parallel reference arcs

Machine: Apple M3 Pro, 12 cores (6 performance + 6 efficiency) (macOS-27.2.1-arm64-arm-64bit-Mach-O), Python 3.13.5, numpy 2.3.4, one BLAS thread per process. Workload A/B: 16 arcs of 6 h on a 60 s grid, 531 sensitivities each, 1 (B) or 6 (B1) segments per arc (B: arcs as one segment of 6 h, the benchmark of the single path; B1: segments of 1 h). Load average (1 min) at start: 1.3 (waited 4 min for it to fall below 2). Every run: wall clock, load average (1 min) before and after, bitwise identity against the one-worker run of the same workload. Runs are single measurements, not averages; the load column shows what else was running.

## Workload A: one task per satellite (`reference_arc`, the `arc_method="single"` path)

| workers | wall [s] | speedup | CPU total [s] | cores busy | longest task [s] | load before/after | identical | worker PIDs | max task RSS [MiB] |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 15.1 | 1.00 | 15.0 | 0.99 | 2.41 | 1.3 / 2.1 | True | 1 | 108 |
| 4 | 4.3 | 3.47 | 15.1 | 3.47 | 2.43 | 2.1 / 2.4 | True | 4 | 98 |
| 8 | 2.8 | 5.42 | 17.6 | 6.33 | 2.78 | 2.4 / 2.4 | True | 8 | 90 |
| 12 | 2.8 | 5.33 | 18.4 | 6.51 | 2.82 | 2.4 / 3.5 | True | 12 | 89 |
| 16 | 2.9 | 5.15 | 18.2 | 6.21 | 2.92 | 3.5 / 3.5 | True | 16 | 81 |

Per-PID detail of the 16-worker run (tasks, CPU time of the tasks, mean `ps` CPU%, peak RSS from `ps`):

| PID | tasks | task CPU [s] | ps CPU mean [%] | ps RSS max [MiB] |
|---|---|---|---|---|
| 30714 | 1 | 2.1 | 60 | 39 |
| 30715 | 1 | 0.4 | 6 | 79 |
| 30716 | 1 | 0.5 | 12 | 79 |
| 30717 | 1 | 0.6 | 19 | 80 |
| 30718 | 1 | 0.4 | 6 | 79 |
| 30719 | 1 | 2.2 | 60 | 43 |
| 30720 | 1 | 0.4 | 5 | 78 |
| 30721 | 1 | 2.7 | 60 | 40 |
| 30722 | 1 | 1.3 | 34 | 82 |
| 30723 | 1 | 1.4 | 38 | 82 |
| 30724 | 1 | 0.9 | 29 | 81 |
| 30725 | 1 | 0.9 | 30 | 83 |
| 30726 | 1 | 0.9 | 29 | 81 |
| 30727 | 1 | 1.6 | 51 | 81 |
| 30728 | 1 | 0.9 | 29 | 82 |
| 30729 | 1 | 0.9 | 29 | 81 |

## Workload B: two passes, segments as long as the arc (one pass-2 task per arc; private task functions, instrumented)

| workers | wall [s] | speedup | CPU total [s] | cores busy | longest task [s] | load before/after | identical | worker PIDs | max task RSS [MiB] |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 18.3 | 1.00 | 18.0 | 0.99 | 2.42 | 3.5 / 3.3 | True | 2 | 128 |
| 4 | 5.2 | 3.49 | 18.2 | 3.47 | 2.43 | 3.3 / 3.4 | True | 8 | 106 |
| 8 | 3.3 | 5.46 | 20.8 | 6.22 | 2.73 | 3.4 / 3.9 | True | 16 | 93 |
| 12 | 3.4 | 5.44 | 22.3 | 6.64 | 2.87 | 3.9 / 4.0 | True | 24 | 89 |
| 16 | 3.4 | 5.35 | 22.0 | 6.46 | 2.93 | 4.0 / 4.0 | True | 32 | 80 |

Phases of workload B:

| workers | pass 1 wall [s] | pass 1 longest task [s] | pass 2 wall [s] | pass 2 tasks | pass 2 longest task [s] | pass 2 mean task [s] | pass 2 cores busy |
|---|---|---|---|---|---|---|---|
| 1 | 3.0 | 0.35 | 15.3 | 16 | 2.42 | 0.94 | 0.99 |
| 4 | 0.8 | 0.35 | 4.4 | 16 | 2.43 | 0.94 | 3.43 |
| 8 | 0.6 | 0.41 | 2.8 | 16 | 2.73 | 1.09 | 6.30 |
| 12 | 0.5 | 0.45 | 2.9 | 16 | 2.87 | 1.23 | 6.40 |
| 16 | 0.5 | 0.46 | 2.9 | 16 | 2.93 | 1.37 | 6.19 |

Per-PID detail of the 16-worker run (tasks, CPU time of the tasks, mean `ps` CPU%, peak RSS from `ps`):

| PID | tasks | task CPU [s] | ps CPU mean [%] | ps RSS max [MiB] |
|---|---|---|---|---|
| 30863 | 1 | 0.3 | 0 | 19 |
| 30864 | 1 | 0.1 | 0 | 19 |
| 30865 | 1 | 0.1 | 0 | 19 |
| 30866 | 1 | 0.2 | 0 | 20 |
| 30867 | 1 | 0.1 | 0 | 18 |
| 30868 | 1 | 0.4 | 0 | 19 |
| 30869 | 1 | 0.1 | 0 | 19 |
| 30870 | 1 | 0.4 | 0 | 19 |
| 30871 | 1 | 0.3 | 0 | 19 |
| 30872 | 1 | 0.3 | 0 | 15 |
| 30873 | 1 | 0.2 | 0 | 19 |
| 30874 | 1 | 0.2 | 0 | 8 |
| 30875 | 1 | 0.2 | 0 | 8 |
| 30876 | 1 | 0.3 | 0 | 8 |
| 30877 | 1 | 0.2 | 0 | 8 |
| 30878 | 1 | 0.2 | 0 | 8 |
| 30880 | 1 | 2.1 | 60 | 38 |
| 30881 | 1 | 0.4 | 5 | 78 |
| 30882 | 1 | 0.5 | 11 | 81 |
| 30883 | 1 | 0.6 | 15 | 80 |
| 30884 | 1 | 0.4 | 5 | 79 |
| 30885 | 1 | 2.3 | 61 | 43 |
| 30886 | 1 | 0.4 | 4 | 78 |
| 30887 | 1 | 2.7 | 61 | 39 |
| 30888 | 1 | 1.3 | 34 | 82 |
| 30889 | 1 | 1.4 | 38 | 80 |
| 30890 | 1 | 0.9 | 29 | 81 |
| 30891 | 1 | 0.9 | 29 | 81 |
| 30892 | 1 | 0.9 | 28 | 81 |
| 30893 | 1 | 1.6 | 50 | 80 |
| 30894 | 1 | 0.9 | 29 | 81 |
| 30895 | 1 | 0.9 | 28 | 81 |

## Workload B1: two passes, short segments (many pass-2 tasks per arc; private task functions, instrumented)

| workers | wall [s] | speedup | CPU total [s] | cores busy | longest task [s] | load before/after | identical | worker PIDs | max task RSS [MiB] |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 27.5 | 1.00 | 27.3 | 0.99 | 1.23 | 4.0 / 3.4 | True | 2 | 111 |
| 4 | 7.0 | 3.90 | 27.4 | 3.89 | 1.24 | 3.4 / 3.5 | True | 8 | 79 |
| 8 | 4.3 | 6.36 | 32.2 | 7.44 | 1.47 | 3.5 / 3.9 | True | 16 | 94 |
| 12 | 3.6 | 7.64 | 35.5 | 9.86 | 1.79 | 3.9 / 4.7 | True | 24 | 92 |
| 16 | 3.5 | 7.76 | 35.1 | 9.90 | 2.21 | 4.7 / 5.8 | True | 32 | 83 |

Phases of workload B:

| workers | pass 1 wall [s] | pass 1 longest task [s] | pass 2 wall [s] | pass 2 tasks | pass 2 longest task [s] | pass 2 mean task [s] | pass 2 cores busy |
|---|---|---|---|---|---|---|---|
| 1 | 3.0 | 0.35 | 24.4 | 96 | 1.23 | 0.25 | 0.99 |
| 4 | 0.8 | 0.35 | 6.2 | 96 | 1.24 | 0.25 | 3.91 |
| 8 | 0.6 | 0.41 | 3.7 | 96 | 1.47 | 0.30 | 7.70 |
| 12 | 0.5 | 0.44 | 3.1 | 96 | 1.79 | 0.36 | 10.09 |
| 16 | 0.5 | 0.45 | 3.1 | 96 | 2.21 | 0.46 | 10.14 |

Per-PID detail of the 16-worker run (tasks, CPU time of the tasks, mean `ps` CPU%, peak RSS from `ps`):

| PID | tasks | task CPU [s] | ps CPU mean [%] | ps RSS max [MiB] |
|---|---|---|---|---|
| 31067 | 1 | 0.3 | 0 | 19 |
| 31068 | 1 | 0.1 | 0 | 19 |
| 31069 | 1 | 0.1 | 0 | 20 |
| 31070 | 1 | 0.2 | 0 | 20 |
| 31071 | 1 | 0.1 | 0 | 17 |
| 31072 | 1 | 0.4 | 0 | 18 |
| 31073 | 1 | 0.1 | 0 | 19 |
| 31074 | 1 | 0.4 | 0 | 19 |
| 31075 | 1 | 0.3 | 0 | 19 |
| 31076 | 1 | 0.3 | 0 | 19 |
| 31077 | 1 | 0.2 | 0 | 19 |
| 31078 | 1 | 0.2 | 0 | 8 |
| 31079 | 1 | 0.2 | 0 | 8 |
| 31080 | 1 | 0.4 | 0 | 8 |
| 31081 | 1 | 0.2 | 0 | 8 |
| 31082 | 1 | 0.2 | 0 | 8 |
| 31088 | 3 | 2.0 | 45 | 38 |
| 31089 | 5 | 1.8 | 46 | 61 |
| 31090 | 7 | 1.8 | 44 | 75 |
| 31091 | 8 | 2.0 | 45 | 68 |
| 31092 | 8 | 1.9 | 44 | 69 |
| 31093 | 3 | 2.0 | 45 | 56 |
| 31094 | 4 | 1.8 | 45 | 60 |
| 31095 | 8 | 2.0 | 46 | 68 |
| 31096 | 4 | 1.9 | 46 | 58 |
| 31097 | 8 | 2.0 | 44 | 64 |
| 31098 | 8 | 2.0 | 45 | 79 |
| 31099 | 6 | 2.2 | 45 | 60 |
| 31100 | 6 | 1.8 | 45 | 64 |
| 31101 | 6 | 2.0 | 46 | 64 |
| 31102 | 7 | 2.2 | 46 | 73 |
| 31103 | 5 | 1.9 | 45 | 61 |

## Workload B through the public `odts.reference_arcs` (end to end, including assembly and pickling)

| workers | wall [s] | speedup | children CPU [s] | load before/after | identical to 1 worker |
|---|---|---|---|---|---|
| 1 | 18.5 | 1.00 | 0.3 | 5.8 / 5.3 | True |
| 4 | 5.3 | 3.49 | 18.4 | 5.3 / 5.3 | True |
| 8 | 3.5 | 5.36 | 21.2 | 5.3 / 5.4 | True |
| 12 | 3.4 | 5.43 | 22.3 | 5.4 / 5.6 | True |
| 16 | 3.5 | 5.32 | 22.2 | 5.6 / 5.6 | True |

## Workload B1 through the public `odts.reference_arcs` (end to end, including assembly and pickling)

| workers | wall [s] | speedup | children CPU [s] | load before/after | identical to 1 worker |
|---|---|---|---|---|---|
| 1 | 27.8 | 1.00 | 0.4 | 5.6 / 4.6 | True |
| 4 | 7.1 | 3.93 | 27.4 | 4.6 / 4.7 | True |
| 8 | 4.4 | 6.26 | 32.8 | 4.7 / 5.2 | True |
| 12 | 3.7 | 7.53 | 35.4 | 5.2 / 6.0 | True |
| 16 | 3.6 | 7.67 | 35.0 | 6.0 / 7.1 | True |

## Workload C: `run_scenario` for S-ELFO with Earth + crosslinks (6 satellites, 1 d of data, 6 h of prediction)

| arc_method | workers | wall [s] | speedup | setup and measurements [s] | arcs [s] | filter [s] | prediction [s] | representation [s] | cores busy | main RSS / max child RSS [MiB] | load before/after | identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 1 | 62.4 | 1.00 | 0.9 | 48.3 | 8.8 | 2.3 | 2.2 | 1.02 | 1279 / 128 | 7.1 / 4.6 | True |
| single | 6 | 23.8 | 2.62 | 0.9 | 10.9 | 8.8 | 2.4 | 0.7 | 2.77 | 1279 / 394 | 4.6 / 5.0 | True |
| single | 12 | 23.7 | 2.63 | 0.9 | 10.9 | 8.8 | 2.4 | 0.8 | 2.79 | 1279 / 408 | 5.0 / 4.9 | True |
| two_pass | 1 | 67.3 | 1.00 | 0.9 | 53.3 | 8.6 | 2.4 | 2.1 | 1.02 | 1475 / 408 | 4.9 / 3.6 | True |
| two_pass | 6 | 24.7 | 2.73 | 0.9 | 11.8 | 8.9 | 2.3 | 0.7 | 2.90 | 1475 / 408 | 3.6 / 4.1 | True |
| two_pass | 12 | 21.3 | 3.15 | 0.8 | 9.1 | 8.4 | 2.3 | 0.8 | 3.69 | 1475 / 408 | 4.1 / 4.8 | True |

Speedup is against the one-worker run of the same method. The filter and prediction phases are serial; the representation phase uses the pool (cutoffs x satellites tasks). Largest relative difference of P_con between the two methods (all cutoffs, satellites and ages, Frobenius): 4.36e-07.

Processes left behind after the script: none (checked with ps at the end).

## Interpretation (written after the run above; not regenerated by the script)

* Hardware limit. With 6 performance and 6 efficiency cores the old path (A) stops at 5.4x for 8 workers and does not improve with 12 or 16
  (2.8 s wall); the cores kept busy peak at 6.3-6.6, which is what 6 performance cores plus some efficiency-core throughput give. With
  the faster partials one arc now costs 0.4-2.8 s (15 s for 16 arcs), so the longest task (2.4 s at one worker, up to 2.9 s when 16
  processes compete) bounds the speedup at 15 / 2.4 = 6.3: the two limits (longest task and cores) coincide, and the one-process-per-satellite
  scheme was already close to both. Load average was 2-7 during these runs (other jobs on the machine), which adds noise of order 10 %.
* Two passes with one segment per arc (B) cannot help: there are as many pass-2 tasks as arcs, and pass 1 and the hand-over add 3 s of serial
  work (18.3 s against 15.1 s at one worker, 3.3 s against 2.8 s at 8 workers).
* Short segments (B1, 1 h) give 96 pass-2 tasks and keep 10 cores busy (speedup against its own one-worker run 7.7x at 12 to 16 workers, wall 3.5 s),
  but segmenting costs total work: 27.3 s of CPU against 15.0 s, because every segment restarts the integrator with zero sensitivities and a
  new initial step (right-hand-side evaluations of the 6 h arc of one S-ELFO satellite: 1208 in one 6 h segment, 1389 in 2 h segments, 1674 in 1 h
  segments; 440, 591 and 810 for one CLFO satellite; the state-only pass needs 779 and 443). In absolute wall time B1 (3.5 s) is therefore not
  faster than the old path (2.8 s) on this 16-arc workload: the gain in parallel efficiency is spent on extra work.
* Full scenario (C, S-ELFO, Earth + crosslinks, 6 satellites, 1 d + 6 h, 5 segments of 6 h per satellite, 30 pass-2 tasks): the two-pass arcs phase takes
  9.1 s at 12 workers against 10.9 s for the old path (which is limited to 6 tasks), and 11.8 s at 6 workers; total CPU of the arcs phase grows
  from 48.3 s to 53.3 s (+10 %). The wall time of the whole run goes from 23.7 s to 21.3 s (10 %). The serial filter (8.4-8.9 s), the prediction
  (2.3 s) and the set-up (0.9 s) are 11.6 s of the 21.3 s and now dominate: further gains from the arcs are capped at about 1.5 s more.
* Memory: workers hold 80-130 MiB each (arcs of 531 sensitivities); the main process peaks at 1279 MiB (single) and 1475 MiB (two-pass) in the
  scenario run, the difference being the pass-2 results held next to the assembled arrays (not reduced; the 3 GB budget holds).
* Bitwise identity against the one-worker run holds in every run of A, B, B1, B public, B1 public and C (every table above).
