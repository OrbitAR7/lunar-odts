"""Error budget waterfall of the SISE_pos 95th percentile per architecture and design, and the side-by-side design comparison.

Uses the runs of ``sise_vs_age.py`` (cached in results/sise_vs_age/cache; missing ones are computed) and, per (design, architecture), one extra light
run without clock process noise (variant ``noproc``: only the lunar-station group, no message) that gives the filter covariance P_x of
measurement noise alone. P_x does not depend on the consider groups (the filter ignores them), which is checked once per design by comparing P_x of the light
run with clock noise (``chk``) against P_x of the standard run (maximum relative difference printed in error_budget.md).

Cumulative order (fixed): measurement noise only, + clock process noise (with the priors and the estimated SRP scale), + gravity commission, + gravity omission,
+ lunar ephemeris, + lunar orientation, + stations, + EOP, + range bias, + GNSS orbit, + GNSS clock, + tide, + clock model, + representation error of the message.
P_con = P_x + sum of group contributions exactly, so the step before the last one is the consider covariance. At each age the SISE_pos 95th percentile is the exact
(Imhof) mixture percentile over the satellites at that single age. The percentile is not additive; the additive companion is the mean over satellites of the trace of
the 4 x 4 covariance (r, c dt) [m^2], which splits exactly into the steps (and the squared representation error).

Run from the repository root: ``python3 scripts/error_budget.py [--quick]`` after (or without) ``sise_vs_age.py``. Writes only under results/error_budget/ and results/design_comparison/
(the cache of ``sise_vs_age.py`` under results/sise_vs_age/cache). Deterministic.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sise_vs_age as SA                                 # noqa: E402
from lunar_odts.names import arch_name                   # noqa: E402

S = SA.S
ROOT = SA.ROOT
log = SA.log
GROUPS = ["gravity_commission", "gravity_omission", "lunar_ephemeris", "lunar_orientation", "stations", "eop", "range_bias", "gnss_orbit",
          "gnss_clock", "tide", "clock_model"]
SHORT = {"gravity_commission": "gravity commission", "gravity_omission": "gravity omission", "lunar_ephemeris": "lunar ephemeris",
         "lunar_orientation": "lunar orientation", "stations": "stations", "eop": "EOP", "range_bias": "range bias", "gnss_orbit": "GNSS orbit",
         "gnss_clock": "GNSS clock", "tide": "tide (k2)", "clock_model": "clock model"}
POS4 = (0, 1, 2, 6)


def p4(P8):
    return P8[..., POS4, :][..., POS4]


def sise95(P, mu):
    """Exact 95th percentile of the mixture over the rows of P (n, 4, 4) with means mu (n, 4); 0 for an all-zero input."""
    if not np.any(P) and not np.any(mu):
        return 0.0
    return float(S.mixture_quantile(0.95, P, mu))


def waterfall(res, rn, ages_h):
    """List over ages of the steps: name, cumulative SISE, trace increment [m^2], SISE and trace of the step alone (groups only)."""
    step = res.ages[1] - res.ages[0]
    out = {}
    for a in ages_h:
        j = int(round(a * 3600.0 / step))
        Px_n, Px = p4(rn.P_x[0, :, j]), p4(res.P_x[0, :, j])
        rep = res.representation("pos")[0, :, j] if res.rep_pos is not None else np.zeros((len(res.sats), 4))
        zero = np.zeros((len(res.sats), 4))
        steps = []
        cum = Px_n.copy()
        steps.append(dict(step="measurement noise only", cum=sise95(cum, zero), var=float(np.trace(cum, axis1=1, axis2=2).mean()), alone=None, alone_var=None))
        cum = Px.copy()
        steps.append(dict(step="+ clock process noise (with priors, SRP scale)", cum=sise95(cum, zero), var=float(np.trace(Px - Px_n, axis1=1, axis2=2).mean()),
                          alone=None, alone_var=None))
        for g in GROUPS:
            if g in res.contrib:
                C = p4(res.contrib[g][0, :, j])
                cum = cum + C
                steps.append(dict(step="+ " + SHORT[g], cum=sise95(cum, zero), var=float(np.trace(C, axis1=1, axis2=2).mean()), alone=sise95(C, zero),
                                  alone_var=float(np.trace(C, axis1=1, axis2=2).mean())))
            else:
                steps.append(dict(step="+ " + SHORT[g] + " (not reached)", cum=steps[-1]["cum"], var=0.0, alone=0.0, alone_var=0.0))
        err = np.abs(cum - p4(res.P_con[0, :, j])).max() / np.abs(p4(res.P_con[0, :, j])).max()
        assert err < 1e-9, f"P_con is not P_x + sum of contributions (relative {err})"
        rep_var = float((rep**2).sum(1).mean())
        steps.append(dict(step="+ representation error of the message", cum=sise95(cum, rep), var=rep_var, alone=sise95(np.zeros_like(cum), rep), alone_var=rep_var))
        eph = p4(res.contrib["lunar_ephemeris"][0, :, j]) if "lunar_ephemeris" in res.contrib else np.zeros_like(cum)
        sise_total = sise95(cum, rep)
        sise_no_eph = sise95(cum - eph, rep)
        tot = sum(s["var"] for s in steps)
        for s in steps:
            s["share"] = s["var"] / tot if tot > 0 else 0.0
        out[str(a)] = dict(steps=steps, total_var=tot, closure=err, sise_total=sise_total, sise_no_eph=sise_no_eph)
    return out


def dominant(W):
    d = {}
    for a, v in W.items():
        s = sorted(v["steps"], key=lambda t: -t["var"])
        d[a] = [(s[0]["step"], s[0]["share"]), (s[1]["step"], s[1]["share"])]
    return d


def cell(v, nd=2):
    return SA.f(v, nd) if (v is None or abs(v) >= 1.0 or v == 0) else f"{v:.3g}"


POOLED = {}


def build_md(cfg, EW, checks):
    L = []
    w = L.append
    ages = cfg["ages_h"]
    w(f"# Error budget waterfall{' (QUICK RUN: ' + str(cfg['n_sats']) + ' satellites, ' + f'{cfg['data_days']:g}' + ' d of data; not the reported result)' if cfg['quick'] else ''}\n")
    w("Generated by `scripts/error_budget.py` from the runs of `scripts/sise_vs_age.py` (same setup and assumptions as `results/sise_vs_age/sise_vs_age.md`; RAFS clocks). Numbers in `results/error_budget/error_budget" + cfg["tag"] + ".json`.\n")
    w("## How to read it\n")
    w("- SISE_pos 95th percentile at a single age (exact Imhof mixture over the satellites at that age, so six epochs), built up cumulatively in the fixed order of the rows: "
      "measurement noise only (P_x of a run without clock process noise), + clock process noise (with the prior and the estimated SRP scale: P_x of the standard run), + each consider group "
      "(P_con = P_x + sum of the group contributions, closure checked to 1e-9), + the representation error of the message (a deterministic mean). The simplification: the filter's estimated "
      "parameters (state, SRP scale, lunar-station position) are the same in every row; only what is added to the covariance changes.")
    w("- **The percentile is not additive.** The cumulative columns do not add up; a group that is added late can look small because the error it adds is orthogonal to a larger one "
      "(quadrature) or large because it adds to a small base. The additive companion is the variance: the mean over the satellites of tr(P4) [m^2] of the 4 x 4 covariance (r, c dt), "
      "which is exactly the sum of the steps (the representation error enters as the mean of |delta|^2). The share in percent is the step's variance over that sum. "
      "'Alone' is the SISE_pos 95% of the covariance of that group only (no other part, no representation error).")
    w("- P_x does not depend on the consider groups. Check (maximum relative difference of the 8 x 8 P_x of the standard run and of the run with only the lunar-station group, "
      "clock noise on, over all satellites and ages): " + "; ".join(f"{k.split(' ')[0]}, {arch_name(k.split(' ')[1])}: {v:.2e}" for k, v in checks.items()) + ".")
    w("- **Caveat on the lunar_ephemeris group (from the frame and time-scale study, `results/frames_time/frames_time.md` part a(ii)).** The group uses the per-axis RMS of the DE421 - DE440 difference as an isotropic constant offset. The true difference is almost transverse to the Earth-Moon line (0.085 m RMS along the line of sight against a 3.6 m norm, both ephemerides being fitted to lunar laser ranging), and Earth-station ranging sees only the line-of-sight part, so for Earth-station tracking this proxy overstates the line-of-sight error by roughly an order of magnitude: that study gives SISE_pos 0.44 m for the true time-varying difference through the same filter (Earth stations; 0.30 m for Earth + crosslinks) against 7.5 m (4.0 m) for its arc-mean constant offset. Wherever lunar_ephemeris is a leading term below, read it with this in mind; each table therefore gives the total SISE with and without the group (second number), and the pooled table at the end of each design gives the same for ages 0-6 h.")
    w("- Rows marked 'not reached' belong to groups whose parameters no measurement or dynamics of this architecture reaches (e.g. GNSS orbit and clock without GPS); their contribution is zero.\n")
    for design in cfg["designs"]:
        if design not in EW:
            continue
        w(f"## {SA.DESIGN_LABEL[design]}\n")
        w("### Dominant term (largest variance share, with the runner-up)\n")
        w("| architecture | " + " | ".join(f"age {a:g} h" for a in ages) + " | total E|delta|^2 at age 0 / 24 h [m^2] |")
        w("|---|" + "---|" * (len(ages) + 1))
        for lab, W in EW[design].items():
            dm = dominant(W)
            tot0 = W[str(ages[0])]["total_var"]
            tot1 = W[str(ages[-1])]["total_var"]
            w(f"| {arch_name(lab)}{' (datum defect)' if lab == 'A3' else ''} | " + " | ".join(f"{dm[str(a)][0][0].lstrip('+ ')} ({SA.pct(dm[str(a)][0][1])}); {dm[str(a)][1][0].lstrip('+ ')} ({SA.pct(dm[str(a)][1][1])})" for a in ages) + f" | {tot0:.1f} / {tot1:.1f} |")
        w("")
        w("### SISE_pos 95% pooled over ages 0-6 h, with and without the lunar_ephemeris group [m]\n")
        w("| architecture | all groups | without lunar_ephemeris | ratio |")
        w("|---|---|---|---|")
        for lab, v in POOLED[design].items():
            w(f"| {arch_name(lab)} | {cell(v['all'])} | {cell(v['no_eph'])} | {v['all'] / v['no_eph']:.2f} |")
        w("")
        for lab, W in EW[design].items():
            w(f"### {SA.DESIGN_LABEL[design]}, {arch_name(lab)}{' (datum defect: common clock mode held by the prior)' if lab == 'A3' else ''}\n")
            w("| step | " + " | ".join(f"cum. SISE_pos {a:g} h" for a in ages) + " | " + " | ".join(f"alone {a:g} h" for a in ages) + " | " + " | ".join(f"variance {a:g} h [m^2] (share)" for a in ages) + " |")
            w("|---|" + "---|" * (3 * len(ages)))
            n = len(W[str(ages[0])]["steps"])
            for i in range(n):
                name = W[str(ages[0])]["steps"][i]["step"]
                cum = [cell(W[str(a)]["steps"][i]["cum"]) for a in ages]
                alone = [cell(W[str(a)]["steps"][i]["alone"]) if W[str(a)]["steps"][i]["alone"] is not None else "-" for a in ages]
                var = [f"{W[str(a)]['steps'][i]['var']:.3g} ({SA.pct(W[str(a)]['steps'][i]['share'])})" for a in ages]
                w(f"| {name} | " + " | ".join(cum) + " | " + " | ".join(alone) + " | " + " | ".join(var) + " |")
            w("| total SISE_pos 95% (all groups, representation included) | " + " | ".join(cell(W[str(a)]["sise_total"]) for a in ages) + " | " + " | ".join("" for a in ages) + " | " + " | ".join("" for a in ages) + " |")
            w("| **total without the lunar_ephemeris group** (same, group switched off) | " + " | ".join(cell(W[str(a)]["sise_no_eph"]) for a in ages) + " | " + " | ".join("" for a in ages) + " | " + " | ".join("" for a in ages) + " |")
            w("| total variance, mean of |delta|^2 [m^2] | " + " | ".join("" for a in ages) + " | " + " | ".join("" for a in ages) + " | " + " | ".join(f"{W[str(a)]['total_var']:.1f}" for a in ages) + " |")
            w("")
    return L


def figures(cfg, EW):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ages = cfg["ages_h"]
    cols = {ages[0]: "#0072B2", ages[-1]: "#D55E00"}
    hatch = {ages[0]: "", ages[-1]: "//"}
    for design, D in EW.items():
        labs = list(D)
        nc = 3 if len(labs) > 3 else len(labs)
        nr = int(np.ceil(len(labs) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(5.6 * nc, 3.6 * nr), squeeze=False)
        for k, lab in enumerate(labs):
            ax = axs[k // nc][k % nc]
            W = D[lab]
            names = [s["step"].replace("+ ", "").replace(" (with priors, SRP scale)", "").replace("representation error of the message", "representation") for s in W[str(ages[0])]["steps"]]
            x = np.arange(len(names))
            for m, a in enumerate((ages[0], ages[-1])):
                v = [s["cum"] for s in W[str(a)]["steps"]]
                ax.bar(x + (m - 0.5) * 0.4, v, 0.4, color=cols[a], hatch=hatch[a], edgecolor="white" if m == 0 else "black", label=f"age {a:g} h")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=70, ha="right", fontsize=6)
            ax.set_ylabel("cumulative SISE_pos 95% [m]", fontsize=8)
            ax.set_title(arch_name(lab), fontsize=9)
            ax.set_yscale("log")
            ax.grid(alpha=0.3, axis="y", which="both")
            if k == 0:
                ax.legend(fontsize=7)
        for k in range(len(labs), nr * nc):
            axs[k // nc][k % nc].axis("off")
        fig.suptitle(f"{SA.DESIGN_LABEL[design]}: cumulative SISE_pos 95th percentile (the steps are not additive)", fontsize=10)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(cfg["out2"] / f"waterfall_{design}{cfg['tag']}.{ext}", dpi=140, bbox_inches="tight")
        plt.close(fig)
        # variance shares (additive)
        fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), squeeze=False)
        palette = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999", "#882255", "#44AA99", "#117733", "#DDCC77", "#AA4499"]
        names = [s["step"].replace("+ ", "").replace(" (with priors, SRP scale)", "").replace("representation error of the message", "representation").replace(" (not reached)", "") for s in D[labs[0]][str(ages[0])]["steps"]]
        for ax, a in zip(axs[0], (ages[0], ages[-1])):
            bottom = np.zeros(len(labs))
            for i, nm in enumerate(names):
                v = np.array([D[lab][str(a)]["steps"][i]["share"] for lab in labs])
                ax.bar(range(len(labs)), v, bottom=bottom, color=palette[i % len(palette)], label=nm, edgecolor="white", linewidth=0.3)
                bottom += v
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels([arch_name(lab) for lab in labs], rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("share of the mean-square error")
            ax.set_title(f"{SA.DESIGN_LABEL[design]}, age {a:g} h")
        axs[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(cfg["out2"] / f"variance_share_{design}{cfg['tag']}.{ext}", dpi=140, bbox_inches="tight")
        plt.close(fig)


def build_e6(cfg, A, EW, info):
    L = []
    w = L.append
    tag = cfg["tag"]
    hmax = cfg["predict_hours"]
    ds = cfg["designs"]
    w(f"# Design sensitivity, S-ELFO against CLFO{' (QUICK RUN; not the reported result)' if cfg['quick'] else ''}\n")
    w("Generated by `scripts/error_budget.py` from `results/sise_vs_age/sise_vs_age" + tag + ".json` and `results/error_budget/error_budget" + tag + ".json`. Setup, assumptions and caveats are those of `results/sise_vs_age/sise_vs_age.md`: "
      "six satellites, 3 d of data, RAFS clocks, physical consider groups, default message of each design, SISE 95th percentile of the time mixture over the satellites and the ages 0-6 h (upload every 6 h) "
      "unless stated.\n")
    w("## The designs\n")
    w("| | " + " | ".join(SA.DESIGN_LABEL[d] for d in ds) + " |")
    w("|---|" + "---|" * len(ds))
    for key, nm, nd in (("a_km", "semi-major axis [km]", 1), ("e", "eccentricity", 3), ("inc_deg", "inclination [deg]", 1), ("period_h", "period [h]", 2),
                        ("alt_peri_km", "perilune altitude [km]", 0), ("alt_apo_km", "apolune altitude [km]", 0)):
        w(f"| {nm} | " + " | ".join(f"{info[d][key]:.{nd}f}" for d in ds) + " |")
    for lab_key in ("cap", "glob"):
        vals = []
        for d in ds:
            R = A.get(d, {}).get("A1", {}).get("rafs")
            vals.append(SA.pct(R["los"]["U6"]["pos"][lab_key][1]) if R and "U6" in R.get("los", {}) else "n/a")
        w(f"| fraction of (satellite, epoch, user) triples with the satellite above 5 deg, {'south-polar cap' if lab_key == 'cap' else 'whole Moon'}, ages 0-6 h | " + " | ".join(vals) + " |")
    n_sat_vis = []
    w("")
    w("## Side by side: SISE (95%, ages 0-6 h) and its dominant term at age 0 and 24 h\n")
    hdr = ["architecture"]
    for q in ("SISE_pos [m]", "SISE_vel [mm/s]", "LOS cap [m]"):
        hdr += [f"{q} {SA.DESIGN_LABEL[d]}" for d in ds] + ([f"{q} ratio {SA.DESIGN_LABEL[ds[1]]}/{SA.DESIGN_LABEL[ds[0]]}"] if len(ds) == 2 else [])
    hdr += [f"dominant term, age 0 h, {SA.DESIGN_LABEL[d]}" for d in ds] + [f"dominant term, age {cfg['ages_h'][-1]:g} h, {SA.DESIGN_LABEL[d]}" for d in ds]
    w("| " + " | ".join(hdr) + " |")
    w("|" + "---|" * len(hdr))
    for arch, sf in cfg["archs"]:
        lab = SA.label(arch, sf)
        rows = {}
        for d in ds:
            R = A.get(d, {}).get(lab, {}).get("rafs")
            rows[d] = R
        if any(rows[d] is None for d in ds):
            continue
        cells = [arch_name(lab) + (" (datum defect)" if arch == "A3" else "")]
        for kind, scl, nd, los in (("pos", 1.0, 2, False), ("vel", 1e3, 3, False), ("pos", 1.0, 2, True)):
            vals = [rows[d]["los"]["U6"]["pos"]["cap"][0] * scl if los else rows[d]["windows"]["U6"][kind]["sampled"] * scl for d in ds]
            cells += [SA.f(v, nd) for v in vals]
            if len(ds) == 2:
                cells.append(SA.f(vals[1] / vals[0], 2) if vals[0] > 0 else "n/a")
        for a in (cfg["ages_h"][0], cfg["ages_h"][-1]):
            for d in ds:
                W = EW.get(d, {}).get(lab)
                if W is None:
                    cells.append("n/a")
                else:
                    dm = dominant(W)[str(a)][0]
                    cells.append(f"{dm[0].lstrip('+ ')} ({SA.pct(dm[1])})")
        w("| " + " | ".join(cells) + " |")
    w("")
    w("## Position error in the orbit frame, both designs (Earth stations)\n")
    w("| design | epoch | sigma_R [m] | sigma_T [m] | sigma_N [m] |")
    w("|---|---|---|---|---|")
    for d in ds:
        R = A.get(d, {}).get("A1", {}).get("rafs")
        if R is None:
            continue
        for a, row in R["rtn"]["ages"].items():
            c = row["con"]
            w(f"| {SA.DESIGN_LABEL[d]} | age {float(a):g} h | {SA.f(c[0])} | {SA.f(c[1])} | {SA.f(c[2])} |")
        for key, nm in (("peri", "perilune epochs"), ("apo", "apolune epochs")):
            v = R["rtn"][key]
            if v is not None:
                w(f"| {SA.DESIGN_LABEL[d]} | {nm} (n = {v['n']}) | {SA.f(v['rms'][0])} | {SA.f(v['rms'][1])} | {SA.f(v['rms'][2])} |")
    w("")
    com = cfg["out6"] / "commentary.md"
    if com.exists() and not cfg["quick"]:
        w(com.read_text())
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = SA.cfg_for(args.quick)
    cfg.update(out2=ROOT / "results" / "error_budget", out6=ROOT / "results" / "design_comparison", ages_h=[a for a in (0.0, 6.0, 12.0, 24.0) if a <= cfg["predict_hours"] + 1e-9])
    for p in (cfg["out"], cfg["out2"], cfg["out6"]):
        p.mkdir(parents=True, exist_ok=True)
    A = SA.run_all(cfg)             # reuses or computes the sise_vs_age runs and their analysis
    EW, checks = {}, {}
    for design in cfg["designs"]:
        EW[design] = {}
        for arch, sf in cfg["archs"]:
            lab = SA.label(arch, sf)
            res = SA.get_result(cfg, design, arch, sf, "rafs", "std")
            rn = SA.get_result(cfg, design, arch, sf, "rafs", "noproc")
            EW[design][lab] = waterfall(res, rn, cfg["ages_h"])
            parts = ["x"] + [g for g in res.contrib if g != "lunar_ephemeris"]
            hi = min(6.0, cfg["predict_hours"]) * 3600.0
            POOLED.setdefault(design, {})[lab] = dict(
                all=float(res.sise_percentile("pos", age_hi_s=hi, stride=2, n_exact=0)["sampled"]),
                no_eph=float(res.sise_percentile("pos", parts=parts, age_hi_s=hi, stride=2, n_exact=0)["sampled"]))
            log("waterfall", design, lab)
        arch, sf = ("A1+A3", 0.0)
        res = SA.get_result(cfg, design, arch, sf, "rafs", "std")
        ck = SA.get_result(cfg, design, arch, sf, "rafs", "chk")
        checks[f"{SA.DESIGN_LABEL[design]} {arch}"] = float(np.abs(res.P_x - ck.P_x).max() / np.abs(res.P_x).max())
    tag = cfg["tag"]
    info = {d: SA.design_info(d) for d in cfg["designs"]}
    (cfg["out2"] / f"error_budget{tag}.json").write_text(json.dumps({"order": ["measurement noise only", "clock process noise"] + GROUPS + ["representation"], "ages_h": cfg["ages_h"],
                                                           "px_independence_check_max_rel_diff": checks, "pooled_u6_with_without_lunar_ephemeris": POOLED, "waterfall": EW}, indent=1))
    (cfg["out2"] / f"error_budget{tag}.md").write_text("\n".join(build_md(cfg, EW, checks)) + "\n")
    figures(cfg, EW)
    (cfg["out6"] / f"design_comparison{tag}.md").write_text("\n".join(build_e6(cfg, A, EW, info)) + "\n")
    log("error_budget and design_comparison done")


if __name__ == "__main__":
    main()
