"""Clock class against update cadence.

For each (architecture, clock class) one continuous filter run over a convergence arc plus a 24 h window, with
cutoffs every 2 h inside the window, covariance prediction to 25 h of age from each cutoff, and the representation
error of the broadcast message (scenario module). A user holds the latest message: with upload cadence U and latency L
the age of the message in use is uniform on [L, L + U) (``odts.upload_schedule``). SISE_pos and SISE_vel (95th
percentile of the time mixture over all those ages, the six satellites and all cutoffs of the window) follow for every
U in 1, 2, 3, 4, 6, 8, 12, 24 h and L in 0, 1 h from the same run.

Simplification (stationary window): the message cutoff is sampled at every second hour of the window (72, 74, ..., 94 h) instead of at the
multiples of U; it is the average over the upload phase. Ages are on a 5 min grid (every fifth step of the 60 s grid).

Run from the repository root: ``python3 scripts/clock_cadence.py [--quick] [--stage runs|report|all]``.
Writes only under results/clock_cadence/. Progress to stderr. Deterministic (fixed seeds).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "lunar-gnss-sim"))

from lunar_odts import scenario as SC                      # noqa: E402
from lunar_odts.names import arch_name, arch_slug          # noqa: E402

SC.limit_threads(1)

OUT = ROOT / "results" / "clock_cadence"
T0 = time.time()
HOUR = 3600.0
CLOCKS = ("uso", "csac", "rafs", "phm")
CADENCES_H = (1, 2, 3, 4, 6, 8, 12, 24)
LATENCIES_H = (0, 1)
LIMITS = {"pos": (40.0, 20.0), "vel": (0.01, None)}         # position [m]; velocity [m/s] (LSIS-002)
VEL_LEVELS = (0.01, 0.002)                                  # 1 cm/s and 2 mm/s (ATLAS level)
POS_LEVELS = (40.0, 20.0)
AGE_STRIDE = 5                                              # steps of 60 s kept in the compact files
PREDICT_H = 25.0
WORKERS = 2
SEED = 4004


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, file=sys.stderr, flush=True)


def mode_cfg(quick: bool) -> dict:
    if quick:
        return dict(n_sats=2, conv_h=12.0, cut_step_h=4.0, n_cut=3, clocks=("rafs", "uso"),
                    runs=[("s_elfo", "A1+A3", {})])
    return dict(n_sats=6, conv_h=72.0, cut_step_h=2.0, n_cut=12, clocks=CLOCKS, runs=None)


def run_list(cfg: dict) -> list:
    """(design, architecture, clock, options, tag)."""
    out = []
    if cfg["runs"] is not None:                                     # quick
        for d, a, o in cfg["runs"]:
            for c in cfg["clocks"]:
                out.append((d, a, c, o))
        return out
    for a in ("A1+A3", "A1+A2+A3+A4", "A2+A3"):
        for c in CLOCKS:
            out.append(("s_elfo", a, c, {}))
    for c in CLOCKS:                                                # ground-only, for the ATLAS comparison
        out.append(("s_elfo", "A1", c, {}))
    out.append(("s_elfo", "A1+A2+A3+A4", "rafs", {"estimate": []}))      # sensitivity: lunar station considered
    for c in CLOCKS:                                                # CLFO, main architecture of the study
        out.append(("clfo", "A1+A3", c, {}))
    for c in ("rafs", "uso"):                                       # sensitivity: 100 ns ground time transfer (ATLAS comparison)
        out.append(("s_elfo", "A1", c, {"tt_ns": 100.0}))
    return out


def tag_of(design, arch, clock, opt) -> str:
    return (f"{design}_{arch.replace('+', '')}_{clock}" + ("_stnconsider" if opt.get("estimate") == [] else "")
            + (f"_tt{opt['tt_ns']:g}ns" if "tt_ns" in opt else ""))


# ---------------------------------------------------------------------------------------------
# Stage 1: filter runs -> compact covariance files
# ---------------------------------------------------------------------------------------------
def do_run(design, arch, clock, opt, cfg, quick):
    tag = tag_of(design, arch, clock, opt)
    path = OUT / "runs" / (tag + (".quick" if quick else "") + ".npz")
    if path.exists():
        log("skip", tag)
        return path
    cut_h = [cfg["conv_h"] + cfg["cut_step_h"] * i for i in range(cfg["n_cut"])]
    data_days = (cut_h[-1] + 1e-9) / 24.0
    kw = {}
    if "estimate" in opt:
        kw["estimate"] = tuple(opt["estimate"])
    log("run", tag, "cutoffs", cut_h[0], "..", cut_h[-1])
    if "tt_ns" in opt:
        arch = SC.architecture(arch, time_transfer_sigma_s=opt["tt_ns"] * 1e-9)
    r = SC.run_scenario(design, arch, clock_class=clock, n_sats=cfg["n_sats"], data_days=data_days, predict_hours=PREDICT_H,
                        cutoffs=cut_h, workers=WORKERS, verbose=False, **kw)
    sl = slice(None, None, AGE_STRIDE)
    out = dict(ages=r.ages[sl], cutoffs_h=np.array(cut_h))
    for k in ("pos", "vel"):
        out[f"P_{k}"] = r.cov4(k)[:, :, sl]                              # P_con, (n_cut, n_sat, na, 4, 4)
        out[f"Px_{k}"] = r.cov4(k, parts=("x",))[:, :, sl]
        out[f"rep_{k}"] = r.representation(k)[:, :, sl]
    # group contributions to the 4 x 4 blocks at selected ages, for the split of consider terms (not stored for every age)
    for g in r.contrib:
        for k in ("pos", "vel"):
            out[f"G_{g}_{k}"] = r.cov4(k, parts=(g,))[:, :, sl]
    out["meta_json"] = np.array(json.dumps(dict(r.meta, tag=tag, sats=list(r.sats)), default=str))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    m = r.meta
    log("done", tag, "runtime", round(m["runtime_s"]["total"]), "s peak MiB", {k: round(v) for k, v in m["peak_rss_mib"].items()})
    return path


# ---------------------------------------------------------------------------------------------
# Stage 2: statistics
# ---------------------------------------------------------------------------------------------
def _pool_quantile(P, mu, p=0.95, target=1_500_000, seed=SEED):
    """p-quantile of the equal-weight mixture of |N(mu, P)| over the epochs (n, 4, 4), (n, 4): sampling, vectorised."""
    n = len(P)
    K = int(min(20000, max(50, np.ceil(target / n))))
    P = 0.5 * (P + np.swapaxes(P, -1, -2))
    lam, V = np.linalg.eigh(P)
    if lam.min() < -1e-9 * lam.max():
        raise ValueError("covariance not positive semi-definite")
    Lm = V * np.sqrt(np.clip(lam, 0.0, None))[:, None, :]
    rng = np.random.default_rng(seed)
    xs = np.empty(n * K)
    step = max(1, int(2_000_000 // K))
    for a in range(0, n, step):
        b = min(n, a + step)
        z = rng.standard_normal((b - a, K, 4))
        y = np.einsum("nij,nkj->nki", Lm[a:b], z) + mu[a:b, None, :]
        xs[a * K:b * K] = np.linalg.norm(y, axis=2).ravel()
    xs.sort()
    q = lambda pp: float(xs[min(int(np.ceil(pp * len(xs))) - 1, len(xs) - 1)])
    dens = 0.02 / (q(min(p + 0.01, 0.999)) - q(max(p - 0.01, 0.001)))
    return q(p), float(np.sqrt(p * (1 - p) / (n * K)) / dens)        # SE: independent-sample value (lower bound)


def _select(d, kind, comp, lat_h, cad_h, which="P"):
    """Pooled (P, mu) for a message age window [L, L + U), all cutoffs and satellites; comp in all, clock, orbit."""
    ages = d["ages"]
    ai = np.flatnonzero((ages >= lat_h * HOUR - 1e-6) & (ages < (lat_h + cad_h) * HOUR - 1e-6))
    P = d[f"{which}_{kind}"][:, :, ai].reshape(-1, 4, 4).copy()
    mu = d[f"rep_{kind}"][:, :, ai].reshape(-1, 4).copy()
    return _component(P, mu, comp)


def _component(P, mu, comp):
    if comp == "clock":                      # keep only the clock element (r, v rows and columns removed)
        P[:, :3, :] = 0.0
        P[:, :, :3] = 0.0
        mu[:, :3] = 0.0
    elif comp == "orbit":                    # remove the clock element and its correlations
        P[:, 3, :] = 0.0
        P[:, :, 3] = 0.0
        mu[:, 3] = 0.0
    return P, mu


def stats_for_run(path: Path) -> dict:
    d = dict(np.load(path))
    meta = json.loads(str(d["meta_json"]))
    res = {"meta": {k: meta[k] for k in ("design", "architecture", "clock_class", "n_sats", "cutoffs_h", "groups", "estimate",
                                          "n_states", "n_consider", "n_rows", "runtime_s", "peak_rss_mib")},
           "cadence": {}, "age_curve": {}}
    for lat in LATENCIES_H:
        for cad in CADENCES_H:
            ent = {}
            for kind in ("pos", "vel"):
                for comp in ("all", "clock", "orbit"):
                    P, mu = _select(d, kind, comp, lat, cad)
                    q, se = _pool_quantile(P, mu)
                    ent[f"{kind}_{comp}"] = q
                    ent[f"{kind}_{comp}_se"] = se
                # without the message representation error, and with the filter covariance only (no consider terms)
                P, mu = _select(d, kind, "all", lat, cad)
                ent[f"{kind}_norep"] = _pool_quantile(P, np.zeros_like(mu))[0]
                P, mu = _select(d, kind, "all", lat, cad, which="Px")
                ent[f"{kind}_filteronly"] = _pool_quantile(P, mu)[0]
                ent[f"{kind}_rep_max_mm" if kind == "pos" else f"{kind}_rep_max_um_s"] = float(
                    np.max(np.abs(d[f"rep_{kind}"])) * (1e3 if kind == "pos" else 1e6))
            res["cadence"][f"U{cad}_L{lat}"] = ent
    # SISE percentile against the age of the message (single age, 15 min grid), for the ATLAS comparison
    ages = d["ages"]
    sel = np.flatnonzero(np.isclose(ages % 900.0, 0.0))
    curves = {"age_h": [float(ages[i] / HOUR) for i in sel]}
    for kind in ("pos", "vel"):
        for comp in ("all", "clock", "orbit"):
            v = []
            for i in sel:
                P = d[f"P_{kind}"][:, :, i].reshape(-1, 4, 4).copy()
                mu = d[f"rep_{kind}"][:, :, i].reshape(-1, 4).copy()
                P, mu = _component(P, mu, comp)
                v.append(_pool_quantile(P, mu, target=300_000)[0])
            curves[f"{kind}_{comp}"] = v
    res["age_curve"] = curves
    # consider-group contributions to the position 4 x 4 trace (rms over cutoffs and satellites) at ages 0, 6, 12, 24 h
    gnames = sorted({k[2:-4] for k in d if k.startswith("G_") and k.endswith("_pos")})
    contrib = {}
    for a_h in (0, 6, 12, 24):
        i = int(np.argmin(np.abs(ages - a_h * HOUR)))
        row = {"x": float(np.sqrt(np.mean(np.trace(d["Px_pos"][:, :, i], axis1=-2, axis2=-1)))),
               "total": float(np.sqrt(np.mean(np.trace(d["P_pos"][:, :, i], axis1=-2, axis2=-1))))}
        for g in gnames:
            row[g] = float(np.sqrt(np.mean(np.trace(d[f"G_{g}_pos"][:, :, i], axis1=-2, axis2=-1))))
        contrib[f"{a_h}h"] = row
    res["contrib_rms_4d_pos_m"] = contrib
    return res


def crossing(xs, ys, level):
    """First x at which the piecewise-linear curve y(x) reaches ``level`` (None if never)."""
    ys = np.asarray(ys)
    for i in range(len(ys)):
        if ys[i] > level:
            if i == 0:
                return float(xs[0])
            return float(xs[i - 1] + (level - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1]))
    return None


def max_cadence(st, kind, level, lat, comp="all"):
    """Largest U of CADENCES_H with the 95th percentile <= level, requiring every smaller U to pass (monotone in U); None if none."""
    best = None
    for cad in CADENCES_H:
        if st["cadence"][f"U{cad}_L{lat}"][f"{kind}_{comp}"] <= level:
            best = cad
        else:
            break
    return best


def fmt_max(v, lo=1):
    if v is None:
        return "none (< 1 h)"
    if v == 24:
        return "24 h (all tested)"
    return f"{v} h"


# ---------------------------------------------------------------------------------------------
# Stage 3: report and figures
# ---------------------------------------------------------------------------------------------
def report(cfg, quick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = run_list(cfg)
    stats = {}
    for design, arch, clock, opt in runs:
        tag = tag_of(design, arch, clock, opt)
        path = OUT / "runs" / (tag + (".quick" if quick else "") + ".npz")
        if not path.exists():
            continue
        jp = OUT / "stats" / (tag + (".quick" if quick else "") + ".json")
        if jp.exists() and jp.stat().st_mtime > path.stat().st_mtime:
            stats[tag] = json.loads(jp.read_text())
        else:
            log("stats", tag)
            stats[tag] = stats_for_run(path)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(stats[tag], indent=1))
    suffix = "_quick" if quick else ""
    (OUT / f"cadence_stats{suffix}.json").write_text(json.dumps(stats, indent=1))
    md = []
    P = md.append
    P("# Clock class against update cadence" + (" (QUICK, pipeline check only)" if quick else ""))
    P("")
    keys = [(d, a, o) for d, a, c, o in runs]
    seen = []
    for k in keys:
        if k not in seen:
            seen.append(k)
    maxrows = []
    for design, arch, opt in seen:
        label = (f"{design.upper().replace('_', '-')}, {arch_name(arch)}" + (", lunar station considered (sensitivity)" if opt.get("estimate") == [] else "")
                 + (f", ground time transfer {opt['tt_ns']:g} ns (sensitivity)" if "tt_ns" in opt else ""))
        cl = [c for d, a, c, o in runs if (d, a, o) == (design, arch, opt) and tag_of(d, a, c, o) in stats]
        if not cl:
            continue
        P(f"## {label}")
        P("")
        for lat in LATENCIES_H:
            for kind, unit, scale in (("pos", "SISE_pos 95% [m]", 1.0), ("vel", "SISE_vel 95% [mm/s]", 1e3)):
                P(f"{unit}, latency L = {lat} h; message age uniform on [L, L + U), message representation error included")
                P("")
                P("| clock | " + " | ".join(f"U={u} h" for u in CADENCES_H) + " |")
                P("|---|" + "---|" * len(CADENCES_H))
                for c in cl:
                    st = stats[tag_of(design, arch, c, opt)]
                    P(f"| {c} | " + " | ".join(f"{st['cadence'][f'U{u}_L{lat}'][f'{kind}_all'] * scale:.3g}" for u in CADENCES_H) + " |")
                P("")
        P("Maximum cadence U (largest tested value for which this and every smaller tested value stay within the limit):")
        P("")
        P("| clock | L [h] | pos <= 40 m | pos <= 20 m | vel <= 1 cm/s | vel <= 2 mm/s | both 40 m and 1 cm/s |")
        P("|---|---|---|---|---|---|---|")
        for c in cl:
            st = stats[tag_of(design, arch, c, opt)]
            for lat in LATENCIES_H:
                m40, m20 = max_cadence(st, "pos", 40.0, lat), max_cadence(st, "pos", 20.0, lat)
                v1, v2 = max_cadence(st, "vel", 0.01, lat), max_cadence(st, "vel", 0.002, lat)
                both = None if (m40 is None or v1 is None) else min(m40, v1)
                P(f"| {c} | {lat} | {fmt_max(m40)} | {fmt_max(m20)} | {fmt_max(v1)} | {fmt_max(v2)} | {fmt_max(both)} |")
                maxrows.append(dict(design=design, arch=arch, sens=bool(opt), clock=c, latency_h=lat, pos40=m40, pos20=m20, vel1cm=v1,
                                    vel2mm=v2, both=both))
        P("")
        P('"24 h (all tested)" means the limit holds for U = 24 h, the longest tested; the maximum may be larger. "none (< 1 h)" means '
          "the limit is exceeded already for U = 1 h.")
        P("")
        # clock/orbit split at the critical cadence (first U exceeding 40 m or 1 cm/s at L = 0; if none, U = 24 h)
        P(f"Clock and orbit parts of SISE_pos 95% [m] and SISE_vel 95% [mm/s] at the critical cadence (L = 0 h). Critical cadence = the "
          f"smallest tested U at which the full SISE exceeds 40 m or 1 cm/s; if none, U = 24 h. Clock-only keeps only c db (c dd) and "
          f"its message error, orbit-only only r (v). The three 95th percentiles of one row do not add.")
        P("")
        P("| clock | critical U [h] | pos all | pos clock only | pos orbit only | vel all | vel clock only | vel orbit only | consider terms removed (pos all / vel all) |")
        P("|---|---|---|---|---|---|---|---|---|")
        for c in cl:
            st = stats[tag_of(design, arch, c, opt)]
            crit = next((u for u in CADENCES_H if st["cadence"][f"U{u}_L0"]["pos_all"] > 40.0 or st["cadence"][f"U{u}_L0"]["vel_all"] > 0.01), 24)
            e = st["cadence"][f"U{crit}_L0"]
            P(f"| {c} | {crit} | {e['pos_all']:.3g} | {e['pos_clock']:.3g} | {e['pos_orbit']:.3g} | {e['vel_all'] * 1e3:.3g} | "
              f"{e['vel_clock'] * 1e3:.3g} | {e['vel_orbit'] * 1e3:.3g} | {e['pos_filteronly']:.3g} / {e['vel_filteronly'] * 1e3:.3g} |")
        P("")
        P("Largest consider groups, 4-D position rms over cutoffs and satellites [m], at message age 0 / 6 / 12 / 24 h (first listed clock):")
        P("")
        st = stats[tag_of(design, arch, cl[0], opt)]
        gs = sorted([g for g in st["contrib_rms_4d_pos_m"]["0h"] if g not in ("x", "total")],
                    key=lambda g: -st["contrib_rms_4d_pos_m"]["24h"][g])[:5]
        P("| clock | age | filter (x) | " + " | ".join(gs) + " | total |")
        P("|---|---|---|" + "---|" * len(gs) + "---|")
        for c in cl:
            st = stats[tag_of(design, arch, c, opt)]
            for a in ("0h", "6h", "12h", "24h"):
                r = st["contrib_rms_4d_pos_m"][a]
                P(f"| {c} | {a} | {r['x']:.3g} | " + " | ".join(f"{r.get(g, 0.0):.3g}" for g in gs) + f" | {r['total']:.3g} |")
        P("")
    # ATLAS comparison
    P("## Comparison with ATLAS Table 4 (velocity SISE of 2 mm/s)")
    P("")
    P("ATLAS (Sesta et al. 2025, NAVIGATION 72(2), Table 4 as recorded in the project notes): a velocity SISE of 2 mm/s needs a data age of 4 h "
      "(RAFS), 3 h 15 min (miniRAFS), 2 h 15 min (USO). Below: the single message age at which this study's SISE_vel 95% (all satellites and "
      "cutoffs, message error included, no latency) first reaches 2 mm/s, from the curve on a 15 min age grid, linear interpolation. "
      "ATLAS's definition of 'data age' and of the SISE percentile are not verified here.")
    P("")
    P("| architecture | clock | age at 2 mm/s [h] | age at 1 cm/s [h] | SISE_vel95 at age 0 [mm/s] | at 24 h [mm/s] | clock-only vel at age 4 h [mm/s] | orbit-only vel at age 4 h [mm/s] |")
    P("|---|---|---|---|---|---|---|---|")
    atlas = []
    for design, arch, opt in seen:
        if opt.get("estimate") == []:
            continue
        for c in [c for d, a, c, o in runs if (d, a, o) == (design, arch, opt) and tag_of(d, a, c, o) in stats]:
            st = stats[tag_of(design, arch, c, opt)]["age_curve"]
            h = np.array(st["age_h"])
            c2 = crossing(h, st["vel_all"], 0.002)
            c1 = crossing(h, st["vel_all"], 0.01)
            i4 = int(np.argmin(np.abs(h - 4.0)))
            atlas.append(dict(design=design, arch=arch, clock=c, age_2mm_h=c2, age_1cm_h=c1))
            f = lambda x: "not reached within 25 h" if x is None else f"{x:.2f}"
            P(f"| {design.upper().replace('_', '-')}, {arch_name(arch)}{' tt ' + format(opt['tt_ns'], 'g') + ' ns' if 'tt_ns' in opt else ''} | {c} | {'already at age 0' if st['vel_all'][0] > 0.002 else f(c2)} | {f(c1)} | {st['vel_all'][0] * 1e3:.3g} | "
              f"{st['vel_all'][int(np.argmin(np.abs(h - 24.0)))] * 1e3:.3g} | {st['vel_clock'][i4] * 1e3:.3g} | {st['vel_orbit'][i4] * 1e3:.3g} |")
    P("")
    (OUT / f"max_cadence{suffix}.json").write_text(json.dumps(maxrows, indent=1))
    (OUT / f"atlas_comparison{suffix}.json").write_text(json.dumps(atlas, indent=1))
    (OUT / f"tables{suffix}.md").write_text("\n".join(md) + "\n")

    # figures
    colors = {"uso": "#b45309", "csac": "#6d28d9", "rafs": "#0e7490", "phm": "#15803d"}
    for design, arch, opt in seen:
        cl = [c for d, a, c, o in runs if (d, a, o) == (design, arch, opt) and tag_of(d, a, c, o) in stats]
        if not cl:
            continue
        fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        for j, lat in enumerate(LATENCIES_H):
            for i, (kind, lim, ylab, sc) in enumerate((("pos", (40.0, 20.0), "SISE_pos 95% [m]", 1.0), ("vel", (0.01, 0.002), "SISE_vel 95% [mm/s]", 1e3))):
                a = ax[i, j]
                for c in cl:
                    st = stats[tag_of(design, arch, c, opt)]
                    a.plot(CADENCES_H, [st["cadence"][f"U{u}_L{lat}"][f"{kind}_all"] * sc for u in CADENCES_H], "o-", color=colors[c], label=c)
                for l_, ls in zip(lim, ("--", ":")):
                    a.axhline(l_ * sc, color="k", ls=ls, lw=0.8)
                a.set_yscale("log")
                a.set_xscale("log")
                a.set_xticks(CADENCES_H)
                a.set_xticklabels([str(u) for u in CADENCES_H])
                a.set_ylabel(ylab)
                a.set_title(f"L = {lat} h")
                a.grid(alpha=0.3)
        for a in ax[1]:
            a.set_xlabel("upload cadence U [h]")
        ax[0, 0].legend()
        case = [t for t, on in (("lunar station position not estimated", opt.get("estimate") == []),
                                (f"{opt.get('tt_ns', 0):g} ns ground time transfer", "tt_ns" in opt)) if on]
        fig.suptitle(f"{design.upper().replace('_', '-')}, {arch_name(arch)}: SISE 95% against cadence\n" + "".join(f"{t}\n" for t in case) +
                     "(dashed 40 m / 1 cm/s, dotted 20 m / 2 mm/s)" + (" [quick]" if quick else ""))
        fig.tight_layout()
        fig.savefig(OUT / f"sise_vs_cadence_{design}_{arch_slug(arch)}{'_considered' if opt.get('estimate') == [] else ''}{'_tt%gns' % opt['tt_ns'] if 'tt_ns' in opt else ''}{suffix}.png", dpi=130)
        plt.close(fig)
    # velocity SISE against age for the ATLAS comparison
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax = ax.ravel()
    for k, (design, arch, opt) in enumerate([s for s in seen if not s[2]][:4]):
        a = ax[k]
        for c in [c for d, aa, c, o in runs if (d, aa, o) == (design, arch, opt) and tag_of(d, aa, c, o) in stats]:
            st = stats[tag_of(design, arch, c, opt)]["age_curve"]
            a.plot(st["age_h"], np.array(st["vel_all"]) * 1e3, color=colors[c], label=c)
        a.axhline(2.0, color="k", ls=":")
        a.axhline(10.0, color="k", ls="--")
        a.set_yscale("log")
        a.set_xlabel("message age [h]")
        a.set_ylabel("SISE_vel 95% [mm/s]")
        a.set_title(f"{design.upper().replace('_', '-')}, {arch_name(arch)}")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT / f"vel_vs_age{suffix}.png", dpi=130)
    plt.close(fig)
    log("report written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stage", choices=("runs", "report", "all"), default="all")
    ap.add_argument("--only", default=None, help="substring of the run tag to run (full mode resume/debug)")
    args = ap.parse_args()
    cfg = mode_cfg(args.quick)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("runs", "all"):
        for design, arch, clock, opt in run_list(cfg):
            if args.only and args.only not in tag_of(design, arch, clock, opt):
                continue
            do_run(design, arch, clock, opt, cfg, args.quick)
    if args.stage in ("report", "all"):
        report(cfg, args.quick)


if __name__ == "__main__":
    main()
