"""Representation error of the broadcast message against fit interval and degree (S-ELFO 1 and CLFO 1).

Prints markdown tables to standard output (nothing is written to disk). Setup: filter force model of degree 20 (Earth,
Sun, SRP), reference trajectory of 36 h from the default epoch on a 10 s grid, tau - TCL from the proper-time table. For
each fit interval T = 1, 2, 4, 6 h, fit windows start every hour for 24 h; the fit uses every third grid point (30 s) and
the residual is evaluated at every grid point of the window (10 s). Chebyshev degrees N = 6, 8, 10, 12, 16, 20 and the
Keplerian-plus-corrections message (with up to 8 restarts, seed 0, on the rare windows where the fit stalls). The clock
is the predicted tau - TCL; both clock conventions are fitted. Run time about 2 minutes. No random numbers except the
documented restarts. Needs the data files of the test suite.
"""

import platform
import sys
import time

import numpy as np
import scipy

from lunar_odts import constants as K
from lunar_odts import message as MSG
from lunar_odts import propagate as P
from lunar_odts import reference_orbits as ro
from lunar_odts import relativity as REL
from lunar_odts.forces import ForceModel
from lunar_odts.gravity import GravityField

TS = [3600, 7200, 14400, 21600]
NS = [6, 8, 10, 12, 16, 20]
HOURS = 36


def run(force, et0, et, x0):
    X = P.propagate(x0, et0, et, force, rtol=1e-12).states
    tab = REL.proper_minus_tcl(et0, et[-1], x0, force)
    clk, rate = tab(et), tab.rate(et)
    res, restarts = {}, [0, 0]
    for T in TS:
        nT = T // 10
        for kind, degrees in (("chebyshev", NS), ("keplerian", [0])):
            for N in degrees:
                acc = {k: [] for k in ("pos", "vel", "cu", "cp")}
                for w in range(24):
                    i0 = w * 360
                    sl, ss = slice(i0, i0 + nT + 1), slice(i0, i0 + nT + 1, 3)
                    for conv in ("user", "polynomial"):
                        if kind == "chebyshev":
                            msg = MSG.fit_chebyshev(et[ss], X[ss, :3], et[i0], T, N, clock=clk[ss], clock_convention=conv)
                        else:
                            msg = MSG.fit_keplerian(et[ss], X[ss, :3], X[i0 + nT // 2], et[i0], T, K.GM_MOON, clock=clk[ss],
                                                    clock_convention=conv, restarts=8, seed=0)
                            restarts[1] += 1
                            restarts[0] += msg.restarts_used > 0
                        e = MSG.representation_error(msg, et[sl], X[sl], clk[sl], rate[sl])
                        if conv == "user":
                            acc["pos"].append(e.position_norm())
                            acc["vel"].append(e.velocity_norm())
                            acc["cu"].append(np.abs(e.dclock))
                        else:
                            acc["cp"].append(np.abs(e.dclock))
                a = {k: np.concatenate(v) for k, v in acc.items()}
                rms = lambda v: float(np.sqrt(np.mean(v**2)))
                res[(T, kind, N)] = (a["pos"].max() * 1e3, rms(a["pos"]) * 1e3, a["vel"].max() * 1e6, rms(a["vel"]) * 1e6,
                                     a["cu"].max() * 1e9, rms(a["cu"]) * 1e9, a["cp"].max() * 1e9, rms(a["cp"]) * 1e9)
    return res, restarts


def main():
    t_start = time.time()
    et0 = ro.DEFAULT_ET0
    force = ForceModel.from_spice(et0, et0 + 3 * 86400, n_max=20, field=GravityField.load(100).truncated(20))
    et = et0 + np.arange(0, HOURS * 3600 + 1, 10.0)
    print(f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}")
    for name, design in (("S-ELFO satellite 1", "s_elfo"), ("CLFO satellite 1", "clfo")):
        res, restarts = run(force, et0, et, ro.reference_states(design)[0])
        print(f"\n**{name}** (Keplerian fits that needed restarts: {restarts[0]} of {restarts[1]})\n")
        print("| T [h] | message | N | pos max [m] | pos rms [m] | vel max [mm/s] | vel rms [mm/s] | clock max, user [ns] | "
              "clock rms, user [ns] | clock max, polynomial [ns] | clock rms, polynomial [ns] |")
        print("|" + "---|" * 11)
        for (T, kind, N), v in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][1] != "chebyshev", kv[0][2])):
            print(f"| {T // 3600} | {kind} | {N if kind == 'chebyshev' else '-'} | " + " | ".join(f"{x:.3g}" for x in v) + " |")
    print(f"\nrun time {time.time() - t_start:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
