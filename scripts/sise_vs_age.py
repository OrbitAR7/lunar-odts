"""SISE against age of data, for the tracking architectures of the physical scenario and both designs.

For each design (S-ELFO, CLFO) and architecture (A1, A2 at 0 and 10 dB shortfall, A3, A4, A1+A3, A2+A3, A3+A4, A1+A2+A3+A4; RAFS clocks)
the standard scenario of :mod:`lunar_odts.scenario` is run (six satellites, 3 d of data, cutoff at its end, predictions 0..24 h, physical consider
groups, default message), and in addition A2 with the USO, CSAC and PHM clock classes (for the clock comparison), and A1+A2+A3+A4 with the lunar station
considered instead of estimated (a sensitivity). Every run is stored (results/sise_vs_age/cache/*.npz, large, regenerable, not for version control) and
reused by ``error_budget.py``.

Statistics (all from the stored covariances, no new random data except the sampling estimator of the percentile, seeds fixed):
SISE_pos and SISE_vel 95th percentile of the time mixture over the six satellites, per 1 h age bin, pooled over ages [0, U) for an assumed upload
every U = 6 h (headline), 10 h (ATLAS comparison), 12 h and 24 h; the line-of-sight versions for users of the south-polar cap (latitude <= -80 deg)
and the whole Moon (5 degree elevation mask); the variance shares of position, clock and representation error; the position error in R, T, N
components of the reference orbit at the cutoff, 6, 12 and 24 h and at perilune and apolune epochs; the clock-class table of A2.

Run from the repository root: ``python3 scripts/sise_vs_age.py [--quick] [--force]``. Writes only under results/sise_vs_age/ (cache in results/sise_vs_age/cache).
Progress goes to stderr. Deterministic.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "lunar-gnss-sim"))

from lunar_odts import constants as K                      # noqa: E402
from lunar_odts import frames as FR                        # noqa: E402
from lunar_odts import reference_orbits as RO              # noqa: E402
from lunar_odts import scenario as SC                      # noqa: E402
from lunar_odts import sise as S                           # noqa: E402
from lunar_odts.forces import ForceModel                   # noqa: E402
from lunar_odts.gravity import GravityField                # noqa: E402
from lunar_odts.names import arch_name                     # noqa: E402
from lunar_odts.propagate import propagate                 # noqa: E402

SC.limit_threads(1)

T0 = time.time()
DESIGNS = ("s_elfo", "clfo")
DESIGN_LABEL = {"s_elfo": "S-ELFO", "clfo": "CLFO"}
# (architecture name as canonical, shortfall dB, label)
ARCHS = [("A1", 0.0), ("A2", 0.0), ("A2", 10.0), ("A3", 0.0), ("A4", 0.0), ("A1+A3", 0.0), ("A2+A3", 0.0), ("A3+A4", 0.0),
         ("A1+A2+A3+A4", 0.0)]
ARCHS_QUICK = [("A1", 0.0), ("A2", 10.0), ("A1+A3", 0.0)]
CLOCKS = ("uso", "csac", "rafs", "phm")
CLOCK_ARCHS = (("A2", 0.0), ("A2", 10.0))
U_HOURS = (6.0, 10.0, 12.0, 24.0)                       # assumed upload interval [h]: the age window pooled is [0, U)
LOS_U = (6.0, 24.0)
EXACT_N = 16


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, file=sys.stderr, flush=True)


def label(arch, sf):
    return f"{arch} ({sf:g} dB)" if "A2" in arch and sf > 0 else arch


def cfg_for(quick: bool) -> dict:
    if quick:
        return dict(quick=True, n_sats=2, data_days=1.0, predict_hours=6.0, step_s=60.0, n_los_cap=60, n_los_glob=300,
                    out=ROOT / "results" / "sise_vs_age", cache=ROOT / "results" / "sise_vs_age" / "cache_quick", tag="_quick",
                    archs=ARCHS_QUICK, clocks=("uso", "rafs"), designs=DESIGNS)
    return dict(quick=False, n_sats=6, data_days=3.0, predict_hours=24.0, step_s=60.0, n_los_cap=200, n_los_glob=1000,
                out=ROOT / "results" / "sise_vs_age", cache=ROOT / "results" / "sise_vs_age" / "cache", tag="", archs=ARCHS, clocks=CLOCKS,
                designs=DESIGNS)


# ---------------------------------------------------------------------------------------------
# Runs (cached)
# ---------------------------------------------------------------------------------------------
def spec_name(design, arch, sf, clock, variant):
    return f"{design}__{arch.replace('+', '_')}__sf{sf:g}__{clock}__{variant}"


def get_result(cfg, design, arch, sf=0.0, clock="rafs", variant="std", force=False, workers=4):
    """ScenarioResult of one run, from the cache when present. ``variant``: ``std`` (physical groups, standard), ``noproc`` (no
    clock process noise, only the lunar-station group, no message: gives P_x of measurement noise alone), ``chk`` (as noproc with clock
    noise: checks that P_x does not depend on the other groups), ``stnconsider`` (lunar station considered, not estimated)."""
    path = Path(cfg["cache"]) / (spec_name(design, arch, sf, clock, variant) + ".npz")
    if path.exists() and not force:
        return SC.load_result(path)
    kw = dict(workers=workers, clock_class=clock, n_sats=cfg["n_sats"], data_days=cfg["data_days"], predict_hours=cfg["predict_hours"],
              step_s=cfg["step_s"])
    if variant == "noproc":
        kw.update(clock_noise=False, groups=["stations"], message=None)
    elif variant == "chk":
        kw.update(groups=["stations"], message=None)
    elif variant == "stnconsider":
        kw.update(estimate=())
    elif variant != "std":
        raise ValueError(variant)
    log("run", path.name)
    res = SC.run_scenario(design, SC.architecture(arch, shortfall_db=sf), **kw)
    res.save(path)
    log("done", path.name, f"{res.meta['runtime_s']['total']:.0f} s, rss {res.meta['peak_rss_mib']['main']:.0f} MiB")
    return res


# ---------------------------------------------------------------------------------------------
# Reference trajectories and Moon orientation (for line of sight and RTN)
# ---------------------------------------------------------------------------------------------
def get_trajectory(cfg, design):
    """MCI reference states (n_sats, n_ep, 6) [km, km/s] on the run's epoch grid and the ICRF-to-ME rotations (n_ep, 3, 3)."""
    path = Path(cfg["cache"]) / f"traj__{design}.npz"
    n_ep = int(round((cfg["data_days"] * 24.0 + cfg["predict_hours"]) * 3600.0 / cfg["step_s"])) + 1
    if path.exists():
        with np.load(path) as z:
            return dict(X=z["X"], Rme=z["Rme"], et0=float(z["et0"]), step=float(z["step"]))
    et0 = RO.DEFAULT_ET0
    et = et0 + cfg["step_s"] * np.arange(n_ep)
    field = GravityField.load(100).truncated(30)
    force = ForceModel.from_spice(et0, float(et[-1]), n_max=20, field=field)
    xs0 = RO.reference_states(design, et0, cfg["n_sats"], max(cfg["n_sats"] // 2, 1))
    X = np.array([propagate(x, et0, et, force, rtol=1e-12).states for x in xs0])
    rot_pa = FR.RotationTable.build("J2000", "MOON_PA", et0, float(et[-1]))
    M = np.asarray(FR.pa_to_me("de440"))
    Rme = np.einsum("ij,njk->nik", M, rot_pa(et))
    Path(cfg["cache"]).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, Rme=Rme, et0=et0, step=cfg["step_s"])
    return dict(X=X, Rme=Rme, et0=et0, step=cfg["step_s"])


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def window_stride(hours):
    return max(1, int(round(hours * 60.0 / 180.0)))


def pooled_arrays(res, kind, hi_s, lo_s=0.0, parts=None, rep=True, stride=1):
    return res._pool(kind, parts, rep, None, None, lo_s, hi_s, stride)


def shares(res, kind, hi_s, stride):
    """Mean-square split of the 4-D SISE error over the pooled epochs: position covariance, clock covariance, representation error
    (position, clock). Fractions of E|delta|^2 = tr P4 + |mean|^2; the RMS values are sqrt of the means (m or m/s)."""
    P, mu = pooled_arrays(res, kind, hi_s, stride=stride)
    pos = float(np.trace(P[:, :3, :3], axis1=1, axis2=2).mean())
    clk = float(P[:, 3, 3].mean())
    rp = float((mu[:, :3] ** 2).sum(1).mean())
    rc = float((mu[:, 3] ** 2).mean())
    tot = pos + clk + rp + rc
    return dict(frac_position=pos / tot, frac_clock=clk / tot, frac_rep_position=rp / tot, frac_rep_clock=rc / tot,
                rms_total=math.sqrt(tot), rms_position=math.sqrt(pos), rms_clock=math.sqrt(clk),
                frac_rep=(rp + rc) / tot)


def sub_quantile(res, kind, hi_s, stride, p, cols, k=4000, seed=3010):
    """p-quantile of the norm of the sub-vector ``cols`` of (delta r, c delta t) pooled like the SISE (sampling estimator, with the
    representation error as mean). cols = (0,1,2) is the 3-D position error, (3,) the clock error."""
    P, mu = pooled_arrays(res, kind, hi_s, stride=stride)
    cols = list(cols)
    return S.mixture_quantile_sampled(p, P[:, cols][:, :, cols], mu[:, cols], K_per_epoch=k, seed=seed)[0]


def window_stats(res, hi_h, with_exact=True):
    hi_s = hi_h * 3600.0
    st = window_stride(hi_h)
    out = {}
    for kind in ("pos", "vel"):
        r = res.sise_percentile(kind, 0.95, age_hi_s=hi_s, stride=st, k_per_epoch=4000, n_exact=EXACT_N if with_exact else 0)
        out[kind] = {k: (float(v) if not isinstance(v, int) else v) for k, v in r.items()}
        out[kind]["no_rep"] = float(res.sise_percentile(kind, 0.95, age_hi_s=hi_s, stride=st, rep=False, n_exact=0)["sampled"])
        out[kind]["shares"] = shares(res, kind, hi_s, st)
        out[kind]["q95_3d"] = float(sub_quantile(res, kind, hi_s, st, 0.95, (0, 1, 2)))
        out[kind]["q95_clock"] = float(sub_quantile(res, kind, hi_s, st, 0.95, (3,)))
        out[kind]["q997_3d"] = float(sub_quantile(res, kind, hi_s, st, 0.997, (0, 1, 2)))
    return out


def user_set(cfg):
    return dict(cap=S.south_polar_cap(cfg["n_los_cap"]), glob=S.fibonacci_sphere(cfg["n_los_glob"]))


def los_stats(res, traj, users, kind, hi_h, p=0.95):
    """Line-of-sight SISE: p-quantile of |a . delta| pooled over satellites, epochs [0, hi_h) and visible users (5 degree mask);
    a = (unit vector user to satellite, -1). For ``vel`` the same projection of (delta v, c d delta/dt) is used (the change of the
    line of sight during the error is neglected). Returns (quantile [m or m/s], visible fraction of (satellite, epoch, user) triples)."""
    step = res.ages[1] - res.ages[0]
    k0 = int(round(res.cutoffs_s[0] / step))
    ai = np.flatnonzero((res.ages >= -1e-9) & (res.ages < hi_h * 3600.0 - 1e-9))[::max(1, window_stride(hi_h) * 2)]
    out = {}
    P4 = res.cov4(kind)[0]
    mean4 = res.representation(kind)[0]
    for uname, U in users.items():
        mus, sgs, vis = [], [], []
        for si in range(len(res.sats)):
            idx = k0 + ai
            usr = K.MOON_MEAN_RADIUS_KM * np.einsum("nji,uj->nui", traj["Rme"][idx], U)
            ahat, _, v = S.los_geometry(traj["X"][si, idx, :3], usr)
            mu, sg = S.los_distribution(ahat, P4[si, ai], mean4[si, ai])
            mus.append(mu), sgs.append(sg), vis.append(v)
        mu, sg, v = np.concatenate(mus), np.concatenate(sgs), np.concatenate(vis)
        out[uname] = (float(S.los_mixture_quantile(p, mu, sg, v)), float(v.mean()))
    return out


def rtn_rotation(x):
    """Rows R, T, N (unit vectors) of the radial-transverse-normal frame of the MCI state x (km, km/s): R along the position, N along
    the angular momentum, T = N x R (along-track for a near-circular orbit; for an eccentric one T is transverse, not along the velocity)."""
    r, v = x[:3], x[3:]
    R = r / np.linalg.norm(r)
    N = np.cross(r, v)
    N /= np.linalg.norm(N)
    return np.array([R, np.cross(N, R), N])


def rtn_sigma(P3, x):
    Q = rtn_rotation(x)
    return np.sqrt(np.clip(np.diag(Q @ P3 @ Q.T), 0.0, None))


def local_extrema(r):
    """Interior indices of local minima and maxima of the radius series."""
    mn = [j for j in range(1, len(r) - 1) if r[j] < r[j - 1] and r[j] <= r[j + 1]]
    mx = [j for j in range(1, len(r) - 1) if r[j] > r[j - 1] and r[j] >= r[j + 1]]
    return mn, mx


def rtn_by_age(res, traj, ages_h, eccentric=True, parts=None):
    """Position error in R, T, N [m] (consider covariance, and the filter covariance P_x alone) at the given ages (RMS over satellites),
    and at the perilune and apolune epochs found in the prediction window (RMS over those epochs)."""
    step = res.ages[1] - res.ages[0]
    k0 = int(round(res.cutoffs_s[0] / step))
    ns = len(res.sats)
    out = {"ages": {}, "peri": None, "apo": None}
    P = {"con": res.cov8(parts)[0, :, :, :3, :3], "x": res.P_x[0, :, :, :3, :3]}
    for a in ages_h:
        j = int(round(a * 3600.0 / step))
        row = {}
        for w in ("con", "x"):
            s = np.array([rtn_sigma(P[w][si, j], traj["X"][si, k0 + j]) for si in range(ns)])
            row[w] = np.sqrt((s**2).mean(0)).tolist()
            row[w + "_per_sat"] = s.tolist()
        out["ages"][str(a)] = row
    rows_p, rows_a, ages_p, ages_a = [], [], [], []
    for si in range(ns):
        r = np.linalg.norm(traj["X"][si, k0:k0 + len(res.ages), :3], axis=1)
        mn, mx = local_extrema(r)
        for js, rows, ag in ((mn, rows_p, ages_p), (mx, rows_a, ages_a)):
            for j in js:
                rows.append(rtn_sigma(P["con"][si, j], traj["X"][si, k0 + j]))
                ag.append(j * step / 3600.0)
    for key, rows, ag in (("peri", rows_p, ages_p), ("apo", rows_a, ages_a)):
        if rows and eccentric:
            s = np.array(rows)
            out[key] = dict(rms=np.sqrt((s**2).mean(0)).tolist(), n=len(rows), ages_h=[round(x, 3) for x in ag], all=s.tolist())
    return out


# ---------------------------------------------------------------------------------------------
# Analysis of one run
# ---------------------------------------------------------------------------------------------
def analyse(res, traj, users, cfg, with_los=True):
    out = {"meta": {k: res.meta[k] for k in ("design", "architecture", "clock_class", "shortfall_db", "estimate", "groups", "n_rows",
                                              "n_states", "n_consider", "message")},
           "runtime_s": res.meta["runtime_s"], "peak_rss_mib": res.meta["peak_rss_mib"]}
    hmax = cfg["predict_hours"]
    ub = [u for u in U_HOURS if u <= hmax + 1e-9]
    if hmax not in ub:
        ub.append(hmax)
    out["windows"] = {f"U{u:g}": window_stats(res, u, with_exact=(u in (6.0, hmax))) for u in ub}
    b = {k: res.sise_vs_age(k, 0.95) for k in ("pos", "vel")}
    out["bins"] = {k: {"age_lo_h": (b[k]["age_lo_s"] / 3600.0).tolist(), "value": b[k]["value"].tolist(), "se": b[k]["se"].tolist()}
                   for k in b}
    if with_los:
        out["los"] = {}
        for u in [x for x in LOS_U if x <= hmax + 1e-9] + ([hmax] if hmax not in LOS_U else []):
            out["los"][f"U{u:g}"] = {k: los_stats(res, traj, users, k, u) for k in ("pos", "vel")}
    out["rtn"] = rtn_by_age(res, traj, [a for a in (0.0, 3.0, 6.0, 12.0, 24.0) if a <= hmax + 1e-9], eccentric=RO.reference_elements(res.meta["design"])[0][1] > 0.01)
    return out


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------
def f(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def pct(x):
    return f"{100.0 * x:.0f}%"


def build_md(cfg, A, design_info):
    """Markdown report from the analysis dictionary A[design][label][clock]."""
    tag = cfg["tag"]
    hmax = cfg["predict_hours"]
    L = []
    w = L.append
    uh = 6.0
    uk = f"U{uh:g}"
    ukmax = f"U{hmax:g}"
    w(f"# SISE against age of data{' (QUICK RUN: ' + str(cfg['n_sats']) + ' satellites, ' + f'{cfg['data_days']:g}' + ' d of data, ' + f'{hmax:g}' + ' h of prediction; not the reported result)' if cfg['quick'] else ''}\n")
    w("Generated by `scripts/sise_vs_age.py`; every number below comes from `results/sise_vs_age/sise_vs_age" + tag + ".json` (saved covariances in `results/sise_vs_age/cache" +
      ("_quick" if cfg["quick"] else "") + "`).\n")
    w("## Setup and what the numbers mean\n")
    w(f"- {cfg['n_sats']} satellites per design, {cfg['data_days']:g} d data arc starting 2026-03-01 TDB, one cutoff at the end of the arc, predictions of {hmax:g} h on a 60 s grid, RAFS clocks "
      "(two-state, `clocks.CLOCK_CLASSES`), the physical consider groups of `scenario.physical_groups` (sources and assumptions: `results/scenario/models-section.md`), "
      "the default broadcast message (Chebyshev, 1 h, S-ELFO N = 16, CLFO N = 6), SRP scale of each satellite estimated (prior 0.2, assumption), the lunar-station position "
      "estimated (prior 10 m per axis, its range bias considered).")
    w("- SISE_pos = sqrt(|dr|^2 + (c dt)^2), SISE_vel the same with the derivatives; the table value is the 95th percentile of the time mixture over the satellites and over the "
      "ages of the window (equal weights; `sise.mixture_quantile_sampled`, 4000 draws per epoch, standard error below 0.1 m unless stated; the exact Imhof value on 16 epochs (windows U = 6 h and the full window) "
      "differs from the sampled value on the same epochs by the amount given in the json, `exact_subsample` against `sampled_subsample`). The representation error of the "
      "message is included as the mean of the error.")
    w("- Upload interval U: the headline window is ages [0, U) with U = 6 h: a message uploaded every 6 h is, over a long time, used at every age between 0 and 6 h with equal weight. "
      "Simplification: every upload is assumed to have the data arc of this cutoff (3 d, same geometry), and the ages are counted from the cutoff, "
      "not from the message upload (upload and message generation delay not modelled). U = 24 h is the case of one upload per day (the whole 24 h of ages).")
    w("- The only uncertainty shown is the sampling error of the percentile estimator (standard errors in the json). The model error (assumed sigmas, DE421-DE440 proxy, "
      "clock drift priors, 1 ns time transfer) is not in it and is the larger uncertainty; see the assumptions in the scenario report.")
    w("- Line of sight: users of the south-polar cap (latitude <= -80 deg) and on the whole sphere (near-uniform lattice), 5 degree elevation mask, all (satellite, epoch, user) triples "
      "with the satellite visible are pooled with equal weight; the user range error is a . delta, a = (unit vector to the satellite, -1) (`sise.los_distribution`). "
      f"Users: {cfg['n_los_cap']} (cap), {cfg['n_los_glob']} (global); every second epoch of the stride of the window. Velocity line of sight neglects the change of the line of sight "
      "during the error (a . (dv, c dd)).")
    w("- Architecture names: `+` joins links that are used together. The Earth stations and the lunar station include the two-way ground time transfer (1 ns, assumption). "
      "GPS is the L1 C/A link with the receiver clock estimated.\n")
    for design in cfg["designs"]:
        if design not in A:
            continue
        D = A[design]
        info = design_info[design]
        w(f"## {DESIGN_LABEL[design]}\n")
        w(f"Orbit: a = {info['a_km']:.1f} km, e = {info['e']:.3f}, inclination {info['inc_deg']:.1f} deg, period {info['period_h']:.2f} h, perilune altitude {info['alt_peri_km']:.0f} km, apolune altitude "
          f"{info['alt_apo_km']:.0f} km (reference elements of `lunar-gnss-sim`).\n")
        w(f"### SISE_pos, 95th percentile [m], RAFS clocks\n")
        cols = [f"U = 6 h", "U = 10 h", "U = 12 h", f"U = {hmax:g} h"]
        bin_h = [h for h in (0, 5, 11, 23) if h < hmax]
        w("| architecture | " + " | ".join(cols) + " | " + " | ".join(f"bin {h}-{h + 1} h" for h in bin_h) + " | LOS cap U=6 h | LOS global U=6 h | n rows |")
        w("|---|" + "---|" * (len(cols) + len(bin_h) + 3))
        for arch, sf in cfg["archs"]:
            lab = label(arch, sf)
            R = D.get(lab, {}).get("rafs")
            if R is None:
                continue
            ws = R["windows"]
            marks = " (datum defect)" if arch == "A3" else ""
            cells = []
            for u in (6.0, 10.0, 12.0, hmax):
                v = ws.get(f"U{u:g}")
                cells.append(f(v["pos"]["sampled"]) if v else "n/a")
            bins = [f(R["bins"]["pos"]["value"][h]) for h in bin_h]
            lo = R.get("los", {}).get(uk)
            los = [f(lo["pos"]["cap"][0]) if lo else "n/a", f(lo["pos"]["glob"][0]) if lo else "n/a"]
            w(f"| {arch_name(lab)}{marks} | " + " | ".join(cells) + " | " + " | ".join(bins) + " | " + " | ".join(los) + f" | {R['meta']['n_rows']} |")
        w("")
        w("Crosslinks alone: the common clock offset and rate of the satellites are held only by their prior (1 us, 1e-10), so its SISE_pos contains the prior of the common clock mode "
          "(c x 1 us = 300 m before the drift prior grows it); the number is a datum artefact, not a performance.\n")
        w(f"### SISE_vel, 95th percentile [mm/s]\n")
        w("| architecture | U = 6 h | U = 10 h | U = 12 h | " + f"U = {hmax:g} h | bin 0-1 h | LOS cap U=6 h | LOS global U=6 h |")
        w("|---|---|---|---|---|---|---|---|")
        for arch, sf in cfg["archs"]:
            lab = label(arch, sf)
            R = D.get(lab, {}).get("rafs")
            if R is None:
                continue
            ws = R["windows"]
            cells = [f(ws[f"U{u:g}"]["vel"]["sampled"] * 1e3, 3) if f"U{u:g}" in ws else "n/a" for u in (6.0, 10.0, 12.0, hmax)]
            lo = R.get("los", {}).get(uk)
            w(f"| {arch_name(lab)} | " + " | ".join(cells) + f" | {f(R['bins']['vel']['value'][0] * 1e3, 3)} | " + (f"{f(lo['vel']['cap'][0] * 1e3, 3)} | {f(lo['vel']['glob'][0] * 1e3, 3)}" if lo else "n/a | n/a") + " |")
        w("")
        w(f"### What the SISE is made of (pooled over ages [0, 6 h), mean-square split of the 4-D error)\n")
        w("Fractions of E|delta|^2 = tr(P4) + |representation error|^2 for the position SISE (r, c dt), and the 95th percentile of the 3-D position error alone and of the clock error alone "
          "(c dt), same pool, same estimator. Which of the two is larger tells whether SISE_pos is orbit or clock limited.\n")
        w("| architecture | position cov. | clock cov. | representation | RMS position [m] | RMS clock c dt [m] | 95% 3-D position [m] | 95% clock [m] | SISE_pos 95% [m] | SISE_pos 95% without representation [m] |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for arch, sf in cfg["archs"]:
            lab = label(arch, sf)
            R = D.get(lab, {}).get("rafs")
            if R is None:
                continue
            v = R["windows"][uk]["pos"]
            sh = v["shares"]
            w(f"| {arch_name(lab)} | {pct(sh['frac_position'])} | {pct(sh['frac_clock'])} | {pct(sh['frac_rep'])} | {f(sh['rms_position'])} | {f(sh['rms_clock'])} | {f(v['q95_3d'])} | {f(v['q95_clock'])} | {f(v['sampled'])} | {f(v['no_rep'])} |")
        w("")
        # sensitivity: lunar station considered
        sc = D.get("A1+A2+A3+A4 [station considered]", {}).get("rafs")
        if sc is not None:
            base = D["A1+A2+A3+A4"]["rafs"]
            w(f"Sensitivity (all four links): with the lunar-station position considered instead of estimated, SISE_pos 95% (U = 6 h) is "
              f"{f(sc['windows'][uk]['pos']['sampled'])} m instead of {f(base['windows'][uk]['pos']['sampled'])} m. The ignore-c filter trusts the biased lunar link at full weight "
              "(see the scenario report); this variant is not the result.\n")
    return L


def build_orbit_frame_md(cfg, A):
    L = []
    w = L.append
    hmax = cfg["predict_hours"]
    w("## Earth stations: position error in the orbit frame\n")
    w("Consider covariance P_con of the position, rotated to R (radial), T (transverse, N x R) and N (orbit normal) of the reference orbit at the epoch, "
      "RMS over the satellites [m]; the filter covariance P_x alone in parentheses. For an eccentric orbit T is not the velocity direction; at perilune "
      "and apolune it is (the flight path angle is zero there). The clock error is not in this table (Earth-station tracking includes the ground time transfer).\n")
    for design in cfg["designs"]:
        R = A.get(design, {}).get("A1", {}).get("rafs")
        if R is None:
            continue
        w(f"### {DESIGN_LABEL[design]}\n")
        w("| epoch | sigma_R | sigma_T | sigma_N | T share of the position variance |")
        w("|---|---|---|---|---|")
        for a, row in R["rtn"]["ages"].items():
            c, x = row["con"], row["x"]
            tot = sum(v * v for v in c)
            w(f"| age {float(a):g} h (all satellites) | {f(c[0])} ({f(x[0])}) | {f(c[1])} ({f(x[1])}) | {f(c[2])} ({f(x[2])}) | {pct(c[1] ** 2 / tot)} |")
        for key, nm in (("peri", "perilune"), ("apo", "apolune")):
            v = R["rtn"][key]
            if v is None:
                w(f"| {nm} epochs | none (circular orbit, or none inside the window) | | | |")
                continue
            c = v["rms"]
            tot = sum(q * q for q in c)
            w(f"| {nm} epochs in 0-{hmax:g} h (n = {v['n']}, ages {', '.join(f'{x:.1f}' for x in v['ages_h'])} h) | {f(c[0])} | {f(c[1])} | {f(c[2])} | {pct(c[1] ** 2 / tot)} |")
        R2 = R.get("rtn_no_ephemeris")
        if R2 is not None:
            w("Same with the lunar_ephemeris group switched off (P_x + all other groups; the group is pessimistic for Earth tracking, see the caveat at the end):\n")
            w("| epoch | sigma_R | sigma_T | sigma_N | T share of the position variance |")
            w("|---|---|---|---|---|")
            for a, row in R2["ages"].items():
                c = row["con"]
                w(f"| age {float(a):g} h (all satellites) | {f(c[0])} | {f(c[1])} | {f(c[2])} | {pct(c[1] ** 2 / sum(v * v for v in c))} |")
            for key, nm in (("peri", "perilune"), ("apo", "apolune")):
                v = R2["rtn"][key] if "rtn" in R2 else R2[key]
                if v is not None:
                    c = v["rms"]
                    w(f"| {nm} epochs (n = {v['n']}) | {f(c[0])} | {f(c[1])} | {f(c[2])} | {pct(c[1] ** 2 / sum(q * q for q in c))} |")
            w("")
        w("")
    return L


def build_gnss_clock_md(cfg, A):
    L = []
    w = L.append
    hmax = cfg["predict_hours"]
    w("## GPS (L1 C/A at lunar distance) against clock class\n")
    w("SISE_pos 95% pooled over ages [0, 6 h) [m] with the clock class of the satellites (two-state clocks, drift-rate consider prior per class, "
      "sources in `clocks.py` and the scenario report; the USO and RAFS drift rates are assumptions). Shares are fractions of the mean-square error; "
      "'clock limited' is reported when the clock-covariance fraction exceeds one half.\n")
    uk = "U6"
    for design in cfg["designs"]:
        if design not in A:
            continue
        w(f"### {DESIGN_LABEL[design]}\n")
        w("| shortfall | clock | SISE_pos 95% [m] | 95% 3-D position [m] | 95% clock [m] | position cov. | clock cov. | representation | clock-limited? | SISE_vel 95% [mm/s] |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for arch, sf in CLOCK_ARCHS:
            lab = label(arch, sf)
            for clk in cfg["clocks"]:
                R = A[design].get(lab, {}).get(clk)
                if R is None:
                    continue
                v = R["windows"][uk]["pos"]
                sh = v["shares"]
                w(f"| {sf:g} dB | {clk.upper()} | {f(v['sampled'])} | {f(v['q95_3d'])} | {f(v['q95_clock'])} | {pct(sh['frac_position'])} | {pct(sh['frac_clock'])} | {pct(sh['frac_rep'])} | "
                  f"{'yes' if sh['frac_clock'] > 0.5 else 'no'} | {f(R['windows'][uk]['vel']['sampled'] * 1e3, 3)} |")
        w("")
    return L


def build_ref_md(cfg, A):
    """Comparison table with the published numbers (published values from the literature check; references in docs/references.bib)."""
    L = []
    w = L.append
    hmax = cfg["predict_hours"]
    w("## Published numbers and this study\n")
    w("Published values (from the literature check; references in docs/references.bib): ATLAS (Sesta et al., NAVIGATION 72(2), 2025): state from a 4-day batch below 1 m and "
      "0.1 mm/s; SISE 20 m (95%) up to 10 h after message generation; velocity SISE 2 mm/s needs a data age of 4 h (RAFS). Iiyama, Bhamidipati and Gao (NAVIGATION 71(1), 2024), ELFO, "
      "terrestrial GPS with time-differenced carrier phase: 99.7% of the position errors below 20 m and velocity below 10 mm/s (the filter did not meet NASA's SISE requirement). "
      "Iiyama and Gao (arXiv 2601.16393): meter-level orbit, sub-mm/s velocity (no numbers in the abstract). Requirement used here for scale: LSIS-AFS v1.0 (TBC): 40 m, 1 cm/s (95%, 24 h).\n")
    w("| quantity | this study | published |")
    w("|---|---|---|")
    for design in cfg["designs"]:
        D = A.get(design, {})
        R = D.get("A1", {}).get("rafs")
        if R is not None:
            w(f"| {DESIGN_LABEL[design]}, Earth stations: SISE_pos 95%, ages 0-10 h [m] | {f(R['windows']['U10']['pos']['sampled'])} | ATLAS 20 m (95%, up to 10 h) |" if "U10" in R["windows"] else "")
            w(f"| {DESIGN_LABEL[design]}, Earth stations: SISE_vel 95%, ages 0-10 h [mm/s] | {f(R['windows']['U10']['vel']['sampled'] * 1e3, 3)} | ATLAS 2 mm/s (data age about 4 h for RAFS) |" if "U10" in R["windows"] else "")
            w(f"| {DESIGN_LABEL[design]}, Earth stations: 3-D position error at age 0, RMS [m] | {f(math.sqrt(sum(q * q for q in R['rtn']['ages']['0.0']['con'])))} | ATLAS < 1 m (4-day batch) |")
        for lab in ("A2 (10 dB)", "A2"):
            R = D.get(lab, {}).get("rafs")
            if R is not None:
                w(f"| {DESIGN_LABEL[design]}, {arch_name(lab)}: 99.7% 3-D position error, ages 0-{hmax:g} h [m] | {f(R['windows'][f'U{hmax:g}']['pos']['q997_3d'])} | Iiyama et al. 2024: 99.7% < 20 m |")
                w(f"| {DESIGN_LABEL[design]}, {arch_name(lab)}: 99.7% 3-D velocity error, ages 0-{hmax:g} h [mm/s] | {f(R['windows'][f'U{hmax:g}']['vel']['q997_3d'] * 1e3, 3)} | Iiyama et al. 2024: 99.7% < 10 mm/s |")
    w("")
    return [x for x in L if x != ""] + [""]


def figures(cfg, A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#000000", "#E69F00", "#D55E00", "#56B4E9", "#009E73", "#0072B2", "#CC79A7", "#999999", "#F0E442"]
    styles = ["-", "--", "-.", ":", "-", "--", "-.", ":", "-"]
    marks = ["o", "s", "^", "v", "D", "P", "X", "*", "h"]
    for kind, unit, scl in (("pos", "m", 1.0), ("vel", "mm/s", 1e3)):
        fig, axs = plt.subplots(1, len(cfg["designs"]), figsize=(6.2 * len(cfg["designs"]), 4.6), squeeze=False)
        for ax, design in zip(axs[0], cfg["designs"]):
            for i, (arch, sf) in enumerate(cfg["archs"]):
                lab = label(arch, sf)
                R = A.get(design, {}).get(lab, {}).get("rafs")
                if R is None:
                    continue
                b = R["bins"][kind]
                x = np.array(b["age_lo_h"]) + 0.5
                ax.errorbar(x, np.array(b["value"]) * scl, yerr=np.array(b["se"]) * scl, color=colors[i % 9], ls=styles[i % 9], marker=marks[i % 9], ms=3,
                            lw=1.2, label=arch_name(lab) + (" (datum defect)" if arch == "A3" else ""), capsize=1)
            if kind == "pos":
                ax.axhline(40.0, color="grey", lw=0.8, ls=(0, (1, 3)))
                ax.text(0.2, 42.0, "40 m (LSIS-AFS v1.0, TBC)", fontsize=7, color="grey")
            else:
                ax.axhline(10.0, color="grey", lw=0.8, ls=(0, (1, 3)))
                ax.text(0.2, 10.5, "10 mm/s (LSIS-AFS v1.0, TBC)", fontsize=7, color="grey")
            ax.set_yscale("log")
            ax.set_xlabel("age of data [h] (bin centre)")
            ax.set_ylabel(f"SISE_{kind} 95th percentile [{unit}]")
            ax.set_title(DESIGN_LABEL[design])
            ax.grid(alpha=0.3, which="both")
        axs[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(cfg["out"] / f"sise_{kind}_vs_age{cfg['tag']}.{ext}", dpi=150, bbox_inches="tight")
        plt.close(fig)
    # A2 clock-class figure
    fig, axs = plt.subplots(1, len(cfg["designs"]), figsize=(6.2 * len(cfg["designs"]), 4.0), squeeze=False)
    for ax, design in zip(axs[0], cfg["designs"]):
        for j, (arch, sf) in enumerate(CLOCK_ARCHS):
            lab = label(arch, sf)
            vals = []
            for clk in cfg["clocks"]:
                R = A.get(design, {}).get(lab, {}).get(clk)
                vals.append(R["windows"]["U6"]["pos"]["sampled"] if R else np.nan)
            ax.plot(range(len(cfg["clocks"])), vals, marker=marks[j], color=colors[j + 1], ls=styles[j], label=f"GPS, SISE_pos ({sf:g} dB)")
        ax.set_xticks(range(len(cfg["clocks"])))
        ax.set_xticklabels([c.upper() for c in cfg["clocks"]])
        ax.set_yscale("log")
        ax.set_ylabel("SISE_pos 95%, ages 0-6 h [m]")
        ax.set_title(DESIGN_LABEL[design])
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(cfg["out"] / f"clock_class_gnss{cfg['tag']}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def design_info(design):
    el = RO.reference_elements(design)[0]
    a, e, inc = el[0], el[1], np.degrees(el[2])
    return dict(a_km=float(a), e=float(e), inc_deg=float(inc), period_h=float(2 * np.pi * np.sqrt(a**3 / K.GM_MOON) / 3600.0),
                alt_peri_km=float(a * (1 - e) - K.MOON_MEAN_RADIUS_KM), alt_apo_km=float(a * (1 + e) - K.MOON_MEAN_RADIUS_KM))


def all_specs(cfg):
    sp = []
    for design in cfg["designs"]:
        for arch, sf in cfg["archs"]:
            sp.append((design, arch, sf, "rafs", "std"))
        for arch, sf in CLOCK_ARCHS:
            for clk in cfg["clocks"]:
                if clk != "rafs" and (arch, sf) in [(a, s) for a, s in cfg["archs"]]:
                    sp.append((design, arch, sf, clk, "std"))
        if not cfg["quick"]:
            sp.append((design, "A1+A2+A3+A4", 0.0, "rafs", "stnconsider"))
    return sp


def run_all(cfg, force=False):
    A = {d: {} for d in cfg["designs"]}
    users = user_set(cfg)
    Path(cfg["cache"]).mkdir(parents=True, exist_ok=True)
    cache_json = Path(cfg["cache"]) / "analysis.json"
    prior = json.loads(cache_json.read_text()) if (cache_json.exists() and not force) else {}
    for design in cfg["designs"]:
        traj = get_trajectory(cfg, design)
        for (d, arch, sf, clk, var) in [s for s in all_specs(cfg) if s[0] == design]:
            lab = label(arch, sf) + (" [station considered]" if var == "stnconsider" else "")
            key = spec_name(d, arch, sf, clk, var)
            if key in prior:
                A[d].setdefault(lab, {})[clk] = prior[key]
                continue
            res = get_result(cfg, d, arch, sf, clk, var, force=force)
            t = time.time()
            A[d].setdefault(lab, {})[clk] = analyse(res, traj, users, cfg, with_los=(var == "std" and clk == "rafs"))
            log("analysed", key, f"{time.time() - t:.0f} s")
            prior[key] = A[d][lab][clk]
            cache_json.write_text(json.dumps(prior))
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute cached runs and analyses")
    args = ap.parse_args()
    cfg = cfg_for(args.quick)
    cfg["out"].mkdir(parents=True, exist_ok=True)
    A = run_all(cfg, force=args.force)
    info = {d: design_info(d) for d in cfg["designs"]}
    (cfg["out"] / f"sise_vs_age{cfg['tag']}.json").write_text(json.dumps({"config": {k: (str(v.relative_to(ROOT)) if isinstance(v, Path) else v) for k, v in cfg.items() if k not in ("archs",)},
                                                                  "archs": cfg["archs"], "design_info": info, "analysis": A}, indent=1))
    # csv of bins
    rows = ["design,architecture,clock,kind,age_lo_h,sise_95,se"]
    for d, D in A.items():
        for lab, C in D.items():
            for clk, R in C.items():
                for kind in ("pos", "vel"):
                    b = R["bins"][kind]
                    for lo, v, s in zip(b["age_lo_h"], b["value"], b["se"]):
                        rows.append(f"{d},{arch_name(lab)},{clk},{kind},{lo:g},{v:.6g},{s:.3g}")
    (cfg["out"] / f"age_bins{cfg['tag']}.csv").write_text("\n".join(rows) + "\n")
    for design in cfg["designs"]:
        res = get_result(cfg, design, "A1", 0.0, "rafs", "std")
        parts = ["x"] + [g for g in res.contrib if g != "lunar_ephemeris"]
        e = RO.reference_elements(design)[0][1] > 0.01
        A[design]["A1"]["rafs"]["rtn_no_ephemeris"] = rtn_by_age(res, get_trajectory(cfg, design), [a for a in (0.0, 3.0, 6.0, 12.0, 24.0) if a <= cfg["predict_hours"] + 1e-9], eccentric=e, parts=parts)
    (cfg["out"] / f"sise_vs_age{cfg['tag']}.json").write_text(json.dumps({"config": {k: (str(v.relative_to(ROOT)) if isinstance(v, Path) else v) for k, v in cfg.items() if k not in ("archs",)},
                                                                  "archs": cfg["archs"], "design_info": info, "analysis": A}, indent=1))
    md = build_md(cfg, A, info) + build_orbit_frame_md(cfg, A) + build_gnss_clock_md(cfg, A) + build_ref_md(cfg, A)
    com = cfg["out"] / "commentary.md"
    if com.exists() and not cfg["quick"]:
        md += ["", com.read_text()]
    (cfg["out"] / f"sise_vs_age{cfg['tag']}.md").write_text("\n".join(md) + "\n")
    figures(cfg, A)
    log("sise_vs_age done")


if __name__ == "__main__":
    main()
