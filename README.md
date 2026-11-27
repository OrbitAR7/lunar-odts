# lunar-odts

Covariance analysis of orbit determination and time synchronisation (ODTS) for a lunar
navigation constellation in elliptical lunar frozen orbits.

**Status: under development.** There are no results yet.

The reference constellation designs (S-ELFO and CLFO) come from
[lunar-gnss-sim](https://github.com/OrbitAR7/lunar-gnss-sim) (package `lunarnav`), pinned to a
fixed commit in `pyproject.toml`, which is also used as an independent cross-check of the
dynamics. This repository adds high-degree gravity, SPICE-based frames and time scales, clock
models, measurement models and a square-root information filter with consider parameters.

## Data

External files (SPICE kernels and a lunar gravity model) are not committed. See
[data/MANIFEST.md](data/MANIFEST.md) for the list with sources, sizes and SHA-256 digests.
Fetch and check them with:

```
python scripts/fetch_data.py
python scripts/fetch_data.py --verify
```

## Install and test

```
pip install -e ".[dev]"
python -m pytest
```

Tests that need a data file are skipped when it is absent. Set `LUNAR_ODTS_REQUIRE_DATA=1` to
make them fail instead (CI does this). Versions the suite was verified with are in
`requirements-lock.txt`.

## Licence

MIT, see `LICENSE`.
