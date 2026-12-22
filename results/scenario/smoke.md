# Scenario smoke table (not an experiment result)

S-ELFO, six satellites, RAFS clocks, 3 d of data, cutoff at 72 h, representation error of the default message (Chebyshev T = 1 h, N = 16) included. SISE_pos 95th percentile (time mixture over the six satellites, every 5th epoch of the age bin, sampling estimator with 2000 draws per epoch). Physical consider groups as in `models-section.md`; SRP estimated.

| age bin [h] | Earth stations [m] | Earth + crosslinks [m] |
|---|---|---|
| 0-4 | 7.32 | 5.38 |
| 4-8 | 7.37 | 5.19 |
| 8-12 | 9.61 | 5.22 |
| 12-16 | 9.53 | 5.57 |
| 16-20 | 8.46 | 5.84 |
| 20-24 | 9.05 | 6.64 |
| 0-24 pooled | 8.64 (exact, 24-epoch subsample: 8.81 vs sampled 8.83) | 5.76 (exact subsample 5.80 vs sampled 5.83) |

Standard errors of the sampled values: 0.006-0.02 m (bins), 0.005 m (pooled). The 24 h bin of the stored run is a single epoch and is omitted here.

Runtime (s, 2 workers, shared machine under load): Earth stations 204, Earth + crosslinks 203. Peak RSS main process 1799 MiB.

Added (lunar station estimated by default, `estimate=("lunar_station",)`), all four links, pooled 0-24 h: **5.92 m** (4 h bins 5.6, 5.4, 5.4, 5.8, 6.0, 6.7). With `estimate=()` (station offset of 10 m considered): **46.0 m**. Earth stations alone: 8.64 m.
