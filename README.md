# lunar-odts

[![CI](https://github.com/OrbitAR7/lunar-odts/actions/workflows/CI.yml/badge.svg)](https://github.com/OrbitAR7/lunar-odts/actions/workflows/CI.yml)

A navigation system around the Moon would broadcast each satellite's position and clock, as GPS does at Earth. This project asks how accurate that broadcast could be and what limits it, for six satellites in lunar frozen orbits (orbits that keep nearly the same shape on average). It compares two designs: southern elliptical lunar frozen orbits (S-ELFO), which favour the south pole, and circular lunar frozen orbits (CLFO).

The satellites' orbits and clocks can be tracked in four ways, alone or together:

- **Earth stations:** range and Doppler from the Deep Space Network.
- **GPS:** signals from the Earth's navigation satellites, received at the Moon.
- **Crosslinks:** ranging and time transfer between the satellites.
- **Lunar station:** one station near the south pole.

The error measure is the signal-in-space error (SISE): the broadcast position error and clock error taken together, in metres. The draft LunaNet navigation standard asks for 40 m, 95% of the time, and still marks that value "to be confirmed". The method is linear covariance analysis: expected errors computed from geometry and assumed noise, with no real tracking data.

The questions: what limits the error for each kind of tracking, how much comes from reference frames and ephemerides, how long crosslinks alone can carry the system, and how good a clock it needs.

## Main results

<!-- findings:start -->
These numbers are generated from the committed results by `scripts/make_summary.py`. Unless stated, they are the 95th percentile of the position SISE for six satellites with rubidium clocks, over broadcasts built on data 0 to 6 h old. Several inputs are assumptions (see [Limits](#limits)).

- **Earth stations alone give 7.31 m, and the orbit sets it.** This is for S-ELFO. Much of it comes from a deliberately pessimistic stand-in for the error in the Earth's position and the Moon's orientation (the difference between two JPL ephemeris releases, DE421 and DE440). Without it the figure is 3.01 m.
- **With GPS and a chip-scale atomic clock, the clock is the limit.** It makes up 78% (S-ELFO) and 84% (CLFO) of the mean-square error. An ultra-stable oscillator is borderline (50%, 53%), and rubidium and hydrogen-maser clocks are not the limit.
- **Using the wrong lunar frame costs kilometres.** Two sets of Moon-fixed axes are in use, mean-Earth and principal-axis. Reading coordinates given in the first as if they were in the second gives 8052 m (S-ELFO) and 3089 m (CLFO). Using DE421 where DE440 is the truth costs only 0.30 to 0.44 m after orbit determination.
- **The relativistic clock correction matters mostly before the message fit.** Leaving out its periodic part costs 30.9 m (S-ELFO). Once the broadcast clock polynomial, fitted over 1 to 6 h, has absorbed what it can, the cost is 0.027 to 3.1 m.
- **On crosslinks alone the broadcast stays within 40 m for 2.5 to 5.0 days** after the last ground data (S-ELFO). The drift shared by all the clocks, which crosslinks cannot see, sets this: 5.0 days with the assumed rubidium drift, 2.5 days with the datasheet's typical value. A user who solves for that shared clock error stays at 3.3 to 5.4 m.
- **The clock sets how often to upload.** With Earth stations and crosslinks, staying within 40 m needs an upload every 12 h with an ultra-stable oscillator and every 4 h with a chip-scale atomic clock (2 h with 1 h of upload delay). With a rubidium or hydrogen-maser clock it is >= 24 h (all tested), which rests on an assumption about their long-term noise.
- **More links are not always better.** If the 10 m uncertainty of the lunar station's position is left as an error the filter ignores, instead of solved for, all four kinds of tracking together give 46.3 m against 5.55 m (S-ELFO).
- **Published studies agree only in part.** Position errors are within a factor of three of ATLAS (Sesta et al. 2025) and Iiyama et al. (2024). Some figures for velocity error, including how old the data may be before it passes a limit, differ by 3.4 to 4.7 times (S-ELFO), and I cannot explain the gap.
<!-- findings:end -->

![Position SISE against age of data for each kind of tracking, S-ELFO and CLFO](results/sise_vs_age/sise_pos_vs_age.png)

*Position SISE (95th percentile) against the age of the data, with rubidium clocks. Lower is better; the dotted line is 40 m, and "10 dB" means a weaker GPS signal. Crosslinks alone cannot observe the time all the clocks share, so their curve, in kilometres, reflects the starting assumption and not a performance.*

The [full study](docs/study.md) has the table of every case and what I expected before running it. All numbers and their caveats are in [results/summary.md](results/summary.md).

## How it works

A model of the orbits (lunar gravity, Earth, Sun, tide and sunlight pressure) feeds a square-root information filter. Errors the filter does not solve for, such as those in gravity or station positions, are still counted in its covariance. The covariance is then predicted forward to the age of the data. The clock models are an ultra-stable oscillator (USO), a chip-scale atomic clock (CSAC), a rubidium atomic frequency standard (RAFS) and a passive hydrogen maser (PHM). The orbit designs come from my [lunar-gnss-sim](https://github.com/OrbitAR7/lunar-gnss-sim), and every model, constant and source is in [docs/models.md](docs/models.md).

## How it was checked

- **Covariance against Monte Carlo.** On a linear test problem the two agree within sampling error. On the orbit problem they agree for starting errors of a few centimetres. At 1 m the error is no longer linear about a fixed reference (an operational filter would relinearise), which affects this check but not the covariance results.
- **Dynamics and measurements.** Gravity is checked against a second implementation, trajectories against lunar-gnss-sim with the same force model, and the sensitivities of orbits and measurements against finite differences.
- **GPS.** The modelled constellation reproduces a table in the GPS performance standard to 0.009 deg.
- **Published studies.** The [side-by-side comparison](results/summary.md#4-comparison-with-published-studies) includes the cases that disagree.
- **Tests.** The fast tests run in CI on every push and the slow ones weekly.

## Limits

- **Assumed inputs drive several results.** The stand-in for ephemeris error measures how much two JPL releases differ, not how wrong the newer one is today, and it dominates the Earth-station result for fresh data. The Earth-station range bias, ground time transfer, lunar-station and GPS errors, rubidium and oscillator drift, and long-term noise of the rubidium and maser clocks are assumed or unverified.
- **One epoch, one data cutoff and one constellation phase**, so there are no statistics over cutoffs.
- **Simplified physics.** No light time, plasma or atmospheric delays, Shapiro delay, antenna errors or manoeuvres. The errors the filter does not solve for are constant over the data arc.
- **The filter ignores the consider parameters** instead of down-weighting the data they affect. The lunar-station result depends on this.
- **Published figures were not re-read** for the summary, and the differences in velocity error are unexplained.
- **No real data, signal processing or receiver design.**

## Run it

```bash
pip install -e ".[dev,scripts]"
python scripts/fetch_data.py          # SPICE kernels and the gravity model
python -m pytest -m "not slow"
python scripts/run_all.py --quick     # reduced runs, minutes per script
python scripts/run_all.py             # full runs, several hours
```

The full runs need a multi-core machine with a few GB of memory per process. External files are listed with sources and checksums in [data/MANIFEST.md](data/MANIFEST.md).

## Licence

MIT, see `LICENSE`.
