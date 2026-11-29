#!/usr/bin/env python3
"""Generate ``results/summary.md`` and ``results/claims.md`` from the JSON outputs of the experiments.

Reads (all under ``results/``): ``e1/e1.json``, ``e2/e2.json``, ``e3/e3.json``, ``e4/e4_maxcadence.json``, ``e4/e4_stats.json``,
``e4/e4_atlas.json``, ``e5/e5_hold.json``, ``e5/e5_observability.json``, ``scenario/proxy_de421_de440.json``.  Every number in the two
output files is read from those files or computed from them; the only constants typed here are the values of the requirement being
tested (``REQUIREMENT``, quoted from the standard) and the published values the study is compared with (``PUBLISHED``, with the
source of each).  The assumed model inputs quoted in the list of assumptions are read from ``lunar_odts.scenario.PHYSICAL_SOURCES``
and ``lunar_odts.clocks``.

Run from the repository root: ``python3 scripts/make_summary.py``.  It runs in seconds, takes no options and writes only
``results/summary.md`` and ``results/claims.md``.  Progress goes to stderr.
"""
import datetime
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "lunar-gnss-sim"))
RES = ROOT / "results"

from lunar_odts import clocks as CK            # noqa: E402
from lunar_odts import scenario as SCN         # noqa: E402

PS = SCN.PHYSICAL_SOURCES

# Requirement under test: LunaNet LSIS-AFS v1.0 (29 January 2025), section 2.2.3, Tables 1 and 2.  All four numbers are flagged TBC
# in the document (LSIS-TBC-2001 to 2004).
REQUIREMENT = {"pos_m": 40.0, "vel_m_s": 0.01, "window_h": 24.0, "pct": 95}
# Published values used for comparison (source: ATLAS = Sesta et al., NAVIGATION 72(2), 2025, body text partly read; Iiyama et al. =
# NAVIGATION 71(1), 2024, conclusions read to 100k of 121k characters; none re-read for this summary).
PUBLISHED = {
    "atlas_sise_pos_m": 20.0, "atlas_sise_age_h": 10.0, "atlas_vel_mm_s": 2.0,
    "atlas_age_h": {"uso": 2.25, "rafs": 4.0}, "atlas_state_pos_m": 1.0,
    "iiyama_pos_m": 20.0, "iiyama_vel_mm_s": 10.0,
}
# Selections of the analysis (labels of the stored windows, not results): the headline age window U6 = ages [0, 6 h) (upload every 6 h), the window of the
# ATLAS comparison U10, the long window U24; the second position level of the cadence study (key pos20 of e4_maxcadence.json); the message intervals of the
# periodic-term study (keys T1h..T6h of e3.json); the ground-time-transfer sensitivity of the cadence study (run tag tt100ns).
HEAD_H, MID_H, LONG_H = 6, 10, 24
ALT_POS_M = 20.0
FIT_H = (1, 2, 4, 6)
TT_NS = int("tt100ns".replace("tt", "").replace("ns", ""))
UH, UM, UL = f"U{HEAD_H}", f"U{MID_H}", f"U{LONG_H}"
DESIGNS = (("s_elfo", "S-ELFO"), ("clfo", "CLFO"))
ARCH_ORDER = ["A1", "A2", "A2 (10 dB)", "A3", "A4", "A1+A3", "A2+A3", "A3+A4", "A1+A2+A3+A4"]
CLOCKS = ("uso", "csac", "rafs", "phm")
CLOCK_NAME = {"uso": "USO", "csac": "CSAC", "rafs": "RAFS", "phm": "PHM"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def J(rel):
    return json.loads((RES / rel).read_text())


def fm(x, sig=3):
    """Number with ``sig`` significant digits, without exponent in the range 1e-3 to 1e6."""
    if x is None:
        return "n/a"
    if x == 0:
        return "0"
    a = abs(x)
    if a < 1e-3 or a >= 1e6:
        return f"{x:.{sig - 1}e}"
    dec = max(0, sig - 1 - int(math.floor(math.log10(a))))
    return f"{x:.{dec}f}"


def gg(x, sig=3):
    """Plain ``%g`` formatting (for assumed inputs such as 1e-13 or 0.5)."""
    return f"{x:.{sig}g}"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}%"


def hours(v):
    return "none" if v is None else (">= 24 h (all tested)" if v >= 24 else f"{v:g} h")


E1, E2, E3 = J("e1/e1.json"), J("e2/e2.json"), J("e3/e3.json")
E4MAX, E4ATL, E4ST = J("e4/e4_maxcadence.json"), J("e4/e4_atlas.json"), J("e4/e4_stats.json")
E5H, E5O, E5P = J("e5/e5_hold.json"), J("e5/e5_observability.json"), J("e5/e5_nrho_placement.json")
PROXY = J("scenario/proxy_de421_de440.json")
AN = E1["analysis"]
CFG = E1["config"]

CLAIMS = []          # rows of claims.md
_n = [0]


def claim(title, script, figure, test, status, source):
    """Register a claim and return its tag (``[Cn]``) to be appended to the sentence in summary.md."""
    _n[0] += 1
    cid = f"C{_n[0]:02d}"
    CLAIMS.append((cid, title, script, figure, test, status, source))
    return f"[{cid}]"


SC1 = "scripts/e1_sise_vs_age.py [--quick]"
SC2 = "scripts/e2_error_budget.py [--quick]"
SC3 = "scripts/e3_frames_time.py [--quick]"
SC4 = "scripts/e4_clock_cadence.py [--quick]"
SC5 = "scripts/e5_crosslink_observability.py [--quick]"
NO_TEST = "none (an experiment result, not a property of a module; the method pieces are tested as listed in the other rows)"



def h1_without_ephemeris():
    """Position share of the 4-D mean-square error of S-ELFO A1 (RAFS, ages 0-6 h) with the lunar-ephemeris group
    removed. Computed from the E1 cache when present and stored in results/e1/h1_no_ephemeris.json, so the summary
    can be rebuilt without the (untracked) cache."""
    out = RES / "e1" / "h1_no_ephemeris.json"
    cache = RES / "e1" / "cache" / "s_elfo__A1__sf0__rafs__std.npz"
    if cache.exists():
        import numpy as np
        r = SCN.load_result(cache)
        w = np.asarray(r.ages) <= 6 * 3600.0 + 1e-6
        res = {}
        for label, parts in (("all", None), ("no_lunar_ephemeris", [n for n in r.contrib if n != "lunar_ephemeris"])):
            P = r.cov4("pos", parts=parts)[0][:, w]
            pos = float(np.trace(P[..., :3, :3], axis1=-2, axis2=-1).mean())
            clk = float(P[..., 3, 3].mean())
            res[label] = {"rms_position_m": pos ** 0.5, "rms_clock_m": clk ** 0.5, "frac_position": pos / (pos + clk)}
        out.write_text(json.dumps(res, indent=1))
    return json.loads(out.read_text())

def win(design, arch, clock, u, kind):
    return AN[design][arch][clock]["windows"][u][kind]


def rtn_rms3(v):
    return math.sqrt(sum(x * x for x in v))


L = []
w = L.append

# ------------------------------------------------------------------------------------------------------------------------------
# Section 1: what was computed
# ------------------------------------------------------------------------------------------------------------------------------
si, cl = E1["design_info"]["s_elfo"], E1["design_info"]["clfo"]
groups = AN["s_elfo"]["A1"]["rafs"]["meta"]["groups"]
A2_SHORT = next(k for k in AN["s_elfo"] if k.startswith("A2 ("))
SHORT_DB = float(re.search(r"\((\d+(?:\.\d+)?)\s*dB\)", A2_SHORT).group(1))
STN_KEY = next(k for k in AN["s_elfo"] if k.endswith("[station considered]"))
n_cons_max = max(AN[d][a][c]["meta"]["n_consider"] for d in AN for a in AN[d] for c in AN[d][a])
epoch = (datetime.datetime(2000, 1, 1, 12) + datetime.timedelta(seconds=E3["et0"])).strftime("%Y-%m-%d %H:%M")

w("# Results summary (generated by `scripts/make_summary.py`)\n")
w("Every number below is read from the JSON outputs in `results/` (see `results/claims.md`, one row per claim, with the script, figure, test and status). "
  "Nothing here is typed by hand except the requirement under test and the published values compared with, which are labelled as such.\n")
w("## 1. What was computed\n")
tag = claim("Scenario and set-up", "scripts/e1_sise_vs_age.py [--quick]; scripts/e5_crosslink_observability.py [--quick]", "none (set-up, no figure)",
            "tests/test_scenario.py::test_smoke_run_shapes_and_consistency", "supported", "e1/e1.json config, design_info, analysis meta")
w(f"Covariance analysis (linear about reference trajectories, no simulated data) of orbit determination and time synchronisation for "
  f"{CFG['n_sats']} satellites of each of two designs: S-ELFO (a = {fm(si['a_km'], 4)} km, e = {fm(si['e'], 3)}, inclination {fm(si['inc_deg'])} deg, period "
  f"{fm(si['period_h'], 3)} h, altitude {fm(si['alt_peri_km'], 4)} to {fm(si['alt_apo_km'], 4)} km) and CLFO (circular, altitude {fm(cl['alt_peri_km'], 4)} km, inclination "
  f"{fm(cl['inc_deg'])} deg, period {fm(cl['period_h'], 3)} h). Data arcs are {CFG['data_days']:g} d on a {CFG['step_s']:g} s grid, followed by {CFG['predict_hours']:g} h "
  f"of covariance prediction (the age of the broadcast data), at the epoch {epoch} TDB. Tracking architectures: A1 (DSN two-way range and Doppler), A2 (GPS L1 C/A pseudoranges at lunar distance, nominal link budget and a {SHORT_DB:g} dB shortfall), A3 (crosslink range and time transfer), A4 (one "
  f"south-polar surface station) and their combinations. Clock classes USO, CSAC, RAFS (standard) and PHM. Consider groups ({len(groups)} physical groups, up to "
  f"{n_cons_max} consider parameters per run): {', '.join('`' + g + '`' for g in groups)}, plus `gnss_orbit` and `gnss_clock` for A2; sigmas and sources are in "
  f"`docs/models.md`. The broadcast message is a Chebyshev fit and its representation error is included. {tag}\n")
w(f"The error measure is the LunaNet SISE, the 4-D norm sqrt(dx^2 + dy^2 + dz^2 + (c dt)^2) of the broadcast-minus-true state (LSIS-AFS v1.0, 29 January 2025, "
  f"section 2.2): the 95th percentile of the time mixture over the satellites and a window of ages. The requirement it is compared with is SISE position <= "
  f"{REQUIREMENT['pos_m']:g} m ({REQUIREMENT['pct']}%, over {REQUIREMENT['window_h']:g} h) and SISE velocity <= {REQUIREMENT['vel_m_s'] * 100:g} cm/s "
  f"({REQUIREMENT['pct']}%, over {REQUIREMENT['window_h']:g} h); all four numbers are flagged TBC (to be confirmed) in the document (LSIS-TBC-2001 to 2004). "
  f"Headline statistics are pooled over data ages 0 to {HEAD_H} h (an upload every {HEAD_H} h) unless stated. User line-of-sight values are stored in `results/e1/e1.json` "
  f"(south-polar cap and global users).\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 2: answers
# ------------------------------------------------------------------------------------------------------------------------------
w("## 2. Answers to the four questions and the five hypotheses\n")
w("Every statement carries its caveat. All results rest on the model inputs listed in section 5; several of them are assumptions.\n")

# ---- Q1 / H1
a1 = AN["s_elfo"]["A1"]["rafs"]
a1c = AN["clfo"]["A1"]["rafs"]
u6 = a1["windows"][UH]["pos"]
sh = u6["shares"]
rt = a1["rtn"]
pr, ap = rt["peri"]["rms"], rt["apo"]["rms"]
pr_no = a1["rtn_no_ephemeris"]["peri"]["rms"]
t_share = lambda v: v[1] ** 2 / sum(x * x for x in v)
ages_t = [(a, t_share(rt["ages"][a]["con"])) for a in sorted(rt["ages"], key=float)]
t_min, t_max = min(s for _, s in ages_t), max(s for _, s in ages_t)
t_at12 = [s for a, s in ages_t if float(a) == 12.0][0]
t_gen = [s for a, s in ages_t if float(a) != 12.0]


def top_terms(design, arch, age):
    """Two largest variance shares (name, share) of the waterfall at one age, from e2.json."""
    steps = E2["waterfall"][design][arch][f"{age:.1f}"]["steps"]
    out = []
    for s in steps:
        nm = s["step"].lstrip("+ ").split(" (")[0]
        out.append((nm, s["share"]))
    out.sort(key=lambda t: -t[1])
    return out[:2]


def terms_txt(design, arch, age):
    return "; ".join(f"{n} ({pct(s)})" for n, s in top_terms(design, arch, age))


tag1 = claim("A1 is orbit-limited (S-ELFO, CLFO)", f"{SC1}", "results/e1/e1_sise_pos_vs_age.png; results/e2/e2_variance_share_s_elfo.png",
             "tests/test_estimator.py::test_group_contributions_sum_to_consider_part (the covariance split); the shares themselves: none", "supported",
             "e1/e1.json analysis.*.A1.rafs.windows.U6.pos.shares")
tag2 = claim("A1 along-track dominance at S-ELFO perilune, not at apolune; CLFO has no perilune", f"{SC1}", "results/e1/e1_sise_pos_vs_age.png",
             NO_TEST, "supported (S-ELFO, one cutoff, six perilune epochs)", "e1/e1.json analysis.s_elfo.A1.rafs.rtn.peri/apo/ages, rtn_no_ephemeris")
tag3 = claim("Leading consider terms of A1-based architectures at age 0 and 24 h", f"{SC2}", "results/e2/e2_waterfall_s_elfo.png; results/e2/e2_waterfall_clfo.png",
             "tests/test_estimator.py::test_group_contributions_sum_to_consider_part (closure of the split)", "unverified input (ephemeris proxy, 1 m range bias, assumed drift-rate priors)",
             "e2/e2.json waterfall.*.*.{0.0,24.0}.steps")
H1N = h1_without_ephemeris()
w("### Q1 and H1: what limits SISE with Earth ground tracking alone (A1)\n")
w(f"- **Orbit-limited.** S-ELFO A1 (RAFS): SISE_pos {fm(u6['sampled'])} m; position is {pct(sh['frac_position'])} of the mean-square error of the 4-D vector "
  f"(position {fm(sh['rms_position'])} m RMS, clock {fm(sh['rms_clock'])} m RMS) and the 95th percentile of the clock error alone is {fm(u6['q95_clock'])} m. CLFO: "
  f"{fm(a1c['windows'][UH]['pos']['sampled'])} m, position {pct(a1c['windows'][UH]['pos']['shares']['frac_position'])} of the error. "
  f"Without the lunar-ephemeris proxy (which overstates the Earth-tracking error, see Q2) S-ELFO A1 is still orbit-limited: position "
  f"{pct(H1N['no_lunar_ephemeris']['frac_position'])} of the mean-square error (position {fm(H1N['no_lunar_ephemeris']['rms_position_m'])} m RMS, "
  f"clock {fm(H1N['no_lunar_ephemeris']['rms_clock_m'])} m RMS). {tag1}")
w(f"- **Along-track at perilune (S-ELFO).** At the {rt['peri']['n']} perilune epochs inside the 0 to 24 h age window sigma_R, sigma_T, sigma_N = {fm(pr[0])}, {fm(pr[1])}, {fm(pr[2])} m "
  f"(sigma_T {fm(pr[1])} m against R {fm(pr[0], 2)} m and N {fm(pr[2], 2)} m; T is {pct(t_share(pr))} of the position variance; with the lunar-ephemeris group switched off "
  f"{fm(pr_no[1])}, {fm(pr_no[0], 2)}, {fm(pr_no[2], 2)} m for T, R, N, {pct(t_share(pr_no))}). At apolune the error is not along-track dominated (T {fm(ap[1])} m, N {fm(ap[2])} m, "
  f"T share {pct(t_share(ap))}); at the generic ages {', '.join(f'{float(a):g}' for a, _ in ages_t if float(a) != 12.0)} h T is {pct(min(t_gen))} to {pct(max(t_gen))} of the variance (and {pct(t_at12)} at 12 h). CLFO has "
  f"e = {fm(cl['e'])} and no perilune, so the perilune statement cannot be tested for it. Caveat: {rt['peri']['n']} perilune epochs of one constellation phase and one cutoff: "
  f"a statement about one cutoff, not a distribution over cutoffs. {tag2}")
w(f"- **Leading consider terms.** At age 0 the largest variance terms are, S-ELFO A1: {terms_txt('s_elfo', 'A1', 0)}; A1+A3: {terms_txt('s_elfo', 'A1+A3', 0)}; "
  f"A1+A2+A3+A4: {terms_txt('s_elfo', 'A1+A2+A3+A4', 0)}. At 24 h of age: A1: {terms_txt('s_elfo', 'A1', 24)}; A1+A3: {terms_txt('s_elfo', 'A1+A3', 24)}; "
  f"A1+A2+A3+A4: {terms_txt('s_elfo', 'A1+A2+A3+A4', 24)}. The lunar-ephemeris term is the DE421 - DE440 proxy and the range bias is the {gg(PS['dsn_range_bias_km'][0] * 1e3)} m DSN assumption; the clock model "
  f"term is the assumed clock drift-rate prior (RAFS {gg(PS['clock_drift_rate_rafs'][0] * 86400)} per day). The ephemeris proxy overstates the line-of-sight error for Earth tracking (Q2 below). {tag3}\n")

# ---- H2
tag4 = claim("H2: A2 clock-limited unless at least rubidium class", f"{SC1}", "results/e1/e1_h2_clock_class.png", NO_TEST,
             "partly supported (USO and RAFS drift-rate priors are assumptions)", "e1/e1.json analysis.*.A2/A2 (10 dB).*.windows.U6.pos.shares.frac_clock")


def lab(f):
    return "clock-limited" if f > 0.55 else ("borderline" if f >= 0.45 else "not clock-limited")


w("### H2: GNSS (A2) is clock-limited unless the clock is at least rubidium class\n")
w("Clock fraction of the mean-square 4-D error, pooled over ages 0 to 6 h (rule used here: above 55% clock-limited, 45% to 55% borderline) and SISE_pos 95%:\n")
w("| link budget | clock | S-ELFO clock share | S-ELFO SISE_pos [m] | S-ELFO | CLFO clock share | CLFO SISE_pos [m] | CLFO |")
w("|---|---|---|---|---|---|---|---|")
for arch, nm in (("A2", "nominal (0 dB)"), (A2_SHORT, f"{SHORT_DB:g} dB shortfall")):
    for c in CLOCKS:
        cells = []
        for d, _ in DESIGNS:
            p = win(d, arch, c, UH, "pos")
            f = p["shares"]["frac_clock"]
            cells += [pct(f), fm(p["sampled"], 3), lab(f)]
        w(f"| {nm} | {CLOCK_NAME[c]} | " + " | ".join(cells) + " |")
w("")
only_csac = all(lab(win(d, "A2 (10 dB)", c, UH, "pos")["shares"]["frac_clock"]) == "clock-limited" for d, _ in DESIGNS for c in ("csac",)) and \
    not any(lab(win(d, "A2 (10 dB)", c, UH, "pos")["shares"]["frac_clock"]) == "clock-limited" for d, _ in DESIGNS for c in ("uso", "rafs", "phm"))
rafs24 = E2["waterfall"]["s_elfo"]["A2"]["24.0"]["steps"]
cm24 = [s["share"] for s in rafs24 if s["step"].endswith("clock model")][0]
w(f"H2 is **partly supported**: at the nominal link budget CSAC is clock-limited and USO is borderline; with the {SHORT_DB:g} dB shortfall only CSAC stays clock-limited"
  f"{'' if only_csac else ' (CHECK: the table does not show this)'}; RAFS and PHM are never clock-limited in the 0 to 6 h pool. At 24 h of age the drift-rate prior "
  f"(\"clock model\") is {pct(cm24)} of the S-ELFO A2 RAFS variance. The CSAC is worse than the USO here because its aging-based drift prior (datasheet) is larger than the "
  f"assumed USO drift rate, so the order USO against CSAC depends on that assumption. The USO and RAFS drift rates are assumptions. {tag4}\n")

# ---- Q2 / H3
a1e = E3["a1"]["epoch1"]
ds = a1e["designs"]
b = E3["b"]
a2 = E3["a2"]["archs"]
elp = E3["a2"]["earth_line_projection"]
tag5 = claim("Q2: confusing ME with PA (SISE_pos 95% and surface displacement)", f"{SC3}", "results/e3/e3_b_timeseries.png",
             "tests/test_frames.py::test_pa_me_surface_separation_de440", "supported", "e3/e3.json b")
tag6 = claim("Q2: PA displacement of a satellite from DE421 vs DE440 orientation and ephemeris", f"{SC3}", "results/e3/e3_a1_timeseries.png; results/e3/e3_a1_acceleration.png",
             "tests/test_frames.py::test_de440_vs_de421_me_difference (the orientation difference)", "supported (the DE421 - DE440 difference is a proxy)", "e3/e3.json a1.epoch1.designs")
tag7 = claim("H3: DE421 vs DE440 through orbit determination against the constant-offset proxy", f"{SC3}", "results/e3/e3_a2_age.png",
             "tests/test_estimator.py::test_consider_covariance_equals_monte_carlo (consider covariance); the time-varying route: none", "partly supported",
             "e3/e3.json a2.archs.*.deterministic/covariance")
tag8 = claim("DE421 - DE440 Earth offset is nearly transverse to the Earth-Moon line; the isotropic proxy overstates the line-of-sight error", f"{SC3}",
             "results/e3/e3_a2_age.png", "none (the superposition of the two routes is asserted inside the script)", "supported", "e3/e3.json a2.earth_line_projection, a2.archs.*.superposition")
w("### Q2 and H3: frame, ephemeris and time-scale errors\n")
sd, cd_ = b["designs"]["s_elfo"], b["designs"]["clfo"]
w(f"- **Frame mistakes are large.** Reading a mean-Earth (ME) broadcast as principal-axis (PA) gives SISE_pos 95% {fm(sd['sise_pos_day0_p95_m'], 3)} m (S-ELFO) and "
  f"{fm(cd_['sise_pos_day0_p95_m'], 3)} m (CLFO) (first 24 h; {fm(b['max_surface_displacement_m'], 5)} m at the surface, the PA to ME angle is {fm(b['pa_to_me_angle_deg'], 5)} deg); "
  f"the reverse confusion has the same norm. A user's own surface position read in the wrong frame: 95th percentile {fm(b['user_position_global_m']['p95'])} m (global), "
  f"{fm(b['user_position_cap_m']['p95'])} m (south-polar cap). {tag5}")
w(f"- **DE421 against DE440 as a body-fixed displacement.** The 95th percentile of the displacement of a satellite in PA caused by the DE421 - DE440 orientation difference is "
  f"{fm(ds['s_elfo']['sat_pa_displacement_m']['p95'])} m (maximum {fm(ds['s_elfo']['sat_pa_displacement_m']['max'])} m) for S-ELFO and {fm(ds['clfo']['sat_pa_displacement_m']['p95'])} m "
  f"(maximum {fm(ds['clfo']['sat_pa_displacement_m']['max'])} m) for CLFO; the Earth position relative to the Moon differs by {fm(a1e['earth_pos_m']['p95'])} m (95th), the Sun by "
  f"{fm(a1e['sun_pos_m']['p95'], 3)} m, the MOON_PA rotation by {fm(a1e['theta_total_urad']['p95'])} urad. Caveat: DE421 - DE440 is a proxy for how much the products changed, "
  f"probably pessimistic for the error of DE440 today. {tag6}")
w("- **Through orbit determination** (S-ELFO, RAFS, six satellites, SISE_pos 95% pooled over 24 h of prediction; DE421 as the operator's model, DE440 as truth):\n")
w("| architecture | time-varying difference [m] | arc-mean constant offset [m] | estimation only (P_x) [m] | ratio time-varying / estimation only | consider-covariance total [m] |")
w("|---|---|---|---|---|---|")
for arch in ("A1", "A1+A3", "A1+A2+A3+A4"):
    dt, cv = a2[arch]["deterministic"]["pos"], a2[arch]["covariance"]["pos"]
    w(f"| {arch} | {fm(dt['time_varying_all']['p95'], 3)} | {fm(dt['constant_mean_all']['p95'], 3)} | {fm(cv['estimation_only_x'], 3)} | "
      f"{fm(dt['time_varying_all']['p95'] / cv['estimation_only_x'], 2)} | {fm(cv['consider_total_with_rep'], 3)} |")
w("")
tv = [a2[a]["deterministic"]["pos"]["time_varying_all"]["p95"] for a in ("A1", "A1+A3", "A1+A2+A3+A4")]
cm = [a2[a]["deterministic"]["pos"]["constant_mean_all"]["p95"] for a in ("A1", "A1+A3", "A1+A2+A3+A4")]
w(f"  The true difference through the filter gives {fm(min(tv), 2)} to {fm(max(tv), 2)} m, the same order as the estimation-only error, so \"metres, not centimetres\" holds for "
  f"frame mistakes (above) but not for the ephemeris difference after estimation; only the isotropic constant-offset proxy gives metres ({fm(min(cm), 2)} to {fm(max(cm), 2)} m). "
  f"**H3 is partly supported.** {tag7}")
w(f"- **Why the proxy overstates.** The true DE421 - DE440 Earth offset has a norm of {fm(elp['offset_norm_m'][0], 3)} to {fm(elp['offset_norm_m'][1], 3)} m but only "
  f"{fm(elp['true_offset_along_line_rms_m'], 2)} m RMS along the Earth-Moon line (maximum {fm(elp['true_offset_along_line_max_m'], 2)} m), which is all an Earth-station range sees; "
  f"the arc-mean constant vector ({fm(elp['mean_norm_m'], 3)} m) has {fm(elp['mean_along_line_rms_m'], 2)} m RMS along the line because the Earth direction turns "
  f"{fm(elp['earth_direction_turn_deg'], 3)} deg in the 4-day arc. The isotropic constant-offset proxy of the consider group therefore overstates the line-of-sight error for "
  f"A1 by about an order of magnitude ({fm(tv[0], 2)} m against {fm(cm[0], 2)} m for A1). {tag8}\n")

# ---- H5
sc = E3["c"]["designs"]["s_elfo"]
cs = sc["cases"]
dd = E3["d"]["designs"]["s_elfo"]
npos = dd["TCL|TCL_NOPOS"]
amp = sc["term_amplitude_m_per_sat_day0"]
tag9 = claim("H5: omitting the periodic relativistic clock term (before and after the message fit)", f"{SC3}", "results/e3/e3_c_timeseries.png",
             "tests/test_relativity.py::test_periodic_term_vs_closed_form_14_days; tests/test_message.py::test_clock_rate_of_the_relativistic_term_against_finite_difference",
             "partly supported (holds before the fit, not after)", "e3/e3.json c.designs.s_elfo.cases")
tag10 = claim("Lunar time definitions: rate-only mismatches are common mode; the position term is not", f"{SC3}", "results/e3/e3_d_split.png",
              "tests/test_lunar_time.py::test_definition_offsets_simple_cases; tests/test_timescales.py::test_position_term",
              "supported (TL3 rate: which published option is meant is unverified)", "e3/e3.json d.designs.s_elfo")
w("### H5: omitting the periodic relativistic clock term\n")
cw = lambda case, T: cs[f"{case}|{T}"]["day0"]["p95_pos_m"]
fits = ", ".join(f"{fm(cw('2_omit_after_fit_closed_form', T), 2)}" for T in (1, 2, 4, 6))
w(f"**Holds before the message fit, not after it.** The omitted term is {fm(cw('1_omit_before_fit', 0))} m (95th percentile, S-ELFO; its amplitude 2 sqrt(mu a) e/c^2 is "
  f"{fm(max(amp))} m at most over the satellites) before any fit. After the message clock polynomial of each interval absorbs what it can, the error is {fits} m for message intervals of "
  f"1, 2, 4 and 6 h (for 6 h {fm(cs['2_omit_after_fit_closed_form|6']['best_day_p95_pos_m'], 3)} to {fm(cs['2_omit_after_fit_closed_form|6']['worst_day_p95_pos_m'], 3)} m over the days of the 14-day arc). "
  f"CLFO: {fm(E3['c']['designs']['clfo']['cases']['1_omit_before_fit|0']['day0']['p95_pos_m'], 2)} m before the fit (its eccentricity is below 0.002). {tag9}\n")
w(f"**Time-scale definition mismatches** are mostly common mode, which a positioning user's clock absorbs: rate-only differences (TCL, TL2 and TL3) are exactly common mode (before the fit "
  f"{fm(dd['TCL|TL2']['common']['before']['day0_pos_m'], 3)} m for TCL against TL2 and {fm(dd['TCL|TL3']['common']['before']['day0_pos_m'], 3)} m against TL3, differential part below "
  f"{fm(max(dd['TCL|TL2']['differential']['before']['day0_pos_m'], dd['TCL|TL3']['differential']['before']['day0_pos_m']), 2)} m). The exception is the "
  f"-v_M.r/c^2 position term: differential {fm(npos['differential']['before']['day0_pos_m'], 3)} m before the fit, {fm(npos['differential']['T1h']['day0_pos_m'], 2)} m after a 1 h fit and "
  f"{fm(npos['differential']['T6h']['day0_pos_m'], 2)} m after a 6 h fit (S-ELFO; common part {fm(npos['common']['before']['day0_pos_m'], 3)} m). The TL3 rate is the LTE440 mean rate of TCL "
  f"against TDB ({fm(E3['d']['L_3'] * 86400e6, 4)} us/day); a rate near 56 us/day is also quoted for a surface clock, and which one the third published option means is unverified. {tag10}\n")

# ---- Q3 / H4
hs, hn = E5H["s_elfo_no_nrho"], E5H["s_elfo_nrho"]
hc, hcn = E5H["clfo_no_nrho"], E5H["clfo_nrho"]
pos_con = {k: v["positioning_con"]["window_0_24h"] for k, v in E5H.items() if isinstance(v, dict) and "positioning_con" in v}
pc_all = [x for v in pos_con.values() for x in v]
sv = E5O["s_elfo_no_nrho"]
arcs = sorted((k for k in sv if not k.startswith("_")), key=float)
d14 = sv[arcs[-1]]
tag11 = claim("Q3/H4: weak crosslink-only directions are the three constellation rotations and the two clock datum directions", f"{SC5}", "results/e5/e5_singular_values.png",
              "tests/test_odts.py::test_time_transfer_datum_defect_is_the_common_offset_and_rate; tests/test_nrho.py::test_periodicity", "supported (ideal dynamics, no model error)",
              "e5/e5_observability.json *.<arc>.datum, weak_directions, rotation_sigma_marginal")
tag12 = claim("Q3/H4: hold time of the 4-D SISE after ground tracking stops, and the positioning-user SISE over the hold period", f"{SC5}", "results/e5/e5_hold_time.png",
              "none (an experiment result; the filter pieces are tested in tests/test_odts.py and tests/test_prediction.py)", "partly supported (hold time set by the assumed common clock drift rate: unverified input)",
              "e5/e5_hold.json *.hold_time_days, *.positioning_con.window_0_24h")
tag13 = claim("The NRHO link does not make the absolute rotations observable", f"{SC5}", "results/e5/e5_singular_values.png; results/e5/e5_nrho_trajectory.png",
              "tests/test_nrho.py::test_correction_recovers_catalogue_from_perturbed_start; tests/test_nrho.py::test_mci_mapping_circular_geometry", "supported",
              "e5/e5_observability.json s_elfo_nrho vs s_elfo_no_nrho; e5/e5_nrho_placement.json")
w("### Q3 and H4: crosslink-only hold time and the weakly observable directions\n")
two0 = max(max(v["datum"]["two_smallest_sv_rel"]) for k in E5O for v in E5O[k].values() if isinstance(v, dict) and "datum" in v)
rot = d14["weak_directions"][:3]
w(f"- **Directions.** Besides the two exact datum zeros (common clock phase and rate: relative singular values at most {fm(two0, 2)} at every arc length, with and without the NRHO spacecraft) "
  f"the weakest orbit directions are rigid rotations of the whole constellation about the Moon (S-ELFO, {float(arcs[-1]):g} d arc; fractions of the three weakest unit singular vectors in the rotation subspace: "
  f"{', '.join(fm(r_['frac_rotation_subspace'], 3) for r_ in rot)} ). With ideal dynamics the implied rotation "
  f"sigma (S-ELFO, RMS of three axes) falls from {fm(sv[arcs[0]]['rotation_sigma_marginal']['sigma_urad_rms'], 3)} urad ({fm(sv[arcs[0]]['rotation_sigma_marginal']['implied_position_error_rms_m'], 3)} m) "
  f"at {float(arcs[0]):g} d to {fm(d14['rotation_sigma_marginal']['sigma_urad_rms'], 3)} urad ({fm(d14['rotation_sigma_marginal']['implied_position_error_rms_m'], 3)} m) at {float(arcs[-1]):g} d: the directions are very weak on arcs "
  f"shorter than about a day and well determined after a few days, as an ideal-model result with no model error, process noise or prior. {tag11}")
w(f"- **Hold time (4-D SISE_pos 95% first above {REQUIREMENT['pos_m']:g} m after the last ground data, RAFS, 3 d of A1+A3 data, then A3 only):** S-ELFO "
  f"{fm(hs['hold_time_days']['full4d_con'], 2)} d, with an NRHO link {fm(hn['hold_time_days']['full4d_con'], 2)} d; CLFO {fm(hc['hold_time_days']['full4d_con'], 2)} d, with the NRHO link "
  f"{fm(hcn['hold_time_days']['full4d_con'], 2)} d. It is set by the assumed common clock drift rate (the drift-rate consider group). **Positioning users** (common clock removed) "
  f"stay at {fm(min(pc_all), 2)} to {fm(max(pc_all), 2)} m (95th percentile over the 24 h window at every cutoff to 14 d) and do not reach {REQUIREMENT['pos_m']:g} m. {tag12}")
w(f"- **NRHO link.** The datum zeros and the weakest absolute rotation are unchanged by the NRHO spacecraft (weakest orbit singular value at 1 d "
  f"{fm(E5O['s_elfo_nrho']['1.0']['orbit_marginal']['sv_smallest'][0], 3)} against {fm(E5O['s_elfo_no_nrho']['1.0']['orbit_marginal']['sv_smallest'][0], 3)} without it); it only improves the rotation "
  f"of the constellation relative to the NRHO spacecraft. The NRHO ephemeris-model orbit stays bound and clear of the Moon for 17 d (smallest distance {fm(E5P['min_dist'], 4)} km from the centre; "
  f"departure from the CR3BP trajectory up to {fm(E5P['max_dep'], 3)} km). {tag13}\n")
w(f"**H4 is partly supported.** The directions that crosslinks cannot observe by themselves exist (rotations plus the common clock), but with ideal dynamics the rotations are determined "
  f"after a few days, and the hold time is set by the common clock drift rate, not by them. The conclusion depends on the dynamics being correct (consider groups constant over the arc) "
  f"and on the assumed clock drift rate.\n")

# ---- Q4
tag14 = claim(f"Q4: maximum upload cadence for SISE_pos 95% within the requirement ({REQUIREMENT['pos_m']:g} m), by clock class", f"{SC4}", "results/e4/e4_sise_vs_cadence_s_elfo_A1A3.png; results/e4/e4_sise_vs_cadence_clfo_A1A3.png",
              "tests/test_prediction.py::test_prediction_against_monte_carlo; tests/test_message.py::test_chebyshev_interpolation_and_least_squares_agree_and_sample_count_rules",
              "unverified input (USO and RAFS drift-rate priors and the RAFS/PHM crossover time are assumptions; RAFS and PHM entries are lower bounds)", "e4/e4_maxcadence.json")
tag15 = claim(f"Q4: maximum cadence for SISE_pos 95% within {ALT_POS_M:g} m", f"{SC4}", "results/e4/e4_sise_vs_cadence_s_elfo_A1A3.png", "as the previous row",
              "unverified input (as the previous row)", "e4/e4_maxcadence.json")


def mc(design, arch, clock, lat, sens=False):
    for r in E4MAX:
        if r["design"] == design and r["arch"] == arch and r["clock"] == clock and r["latency_h"] == lat and bool(r["sens"]) == sens:
            return r
    return None


combos = [("s_elfo", "A1+A3"), ("s_elfo", "A1+A2+A3+A4"), ("s_elfo", "A2+A3"), ("s_elfo", "A1"), ("clfo", "A1+A3")]
name = dict(DESIGNS)
w("### Q4: which clock class for which update cadence\n")
w(f"Maximum upload cadence U (tested 1, 2, 3, 4, 6, 8, 12, 24 h; message age uniform on [L, L + U)) for which SISE_pos 95% stays within the limit, with latency L = 0 / L = 1 h. "
  f"\"24 h (all tested)\" is a lower bound: longer cadences were not run.\n")
for lim, key in ((REQUIREMENT["pos_m"], "pos40"), (20.0, "pos20")):
    w(f"SISE_pos <= {lim:g} m:\n")
    w("| design, architecture | USO | CSAC | RAFS | PHM |")
    w("|---|---|---|---|---|")
    for d, a in combos:
        cells = []
        for c in CLOCKS:
            r0, r1 = mc(d, a, c, 0), mc(d, a, c, 1)
            cells.append(f"{hours(r0[key])} / {hours(r1[key])}")
        w(f"| {name[d]} {a} | " + " | ".join(cells) + " |")
    w("")
vel_binds = [(r["design"], r["arch"], r["clock"], r["latency_h"]) for r in E4MAX if not r["sens"] and r["both"] is not None and r["pos40"] is not None and r["both"] < r["pos40"]]
vel_binds += [(r["design"], r["arch"], r["clock"], r["latency_h"]) for r in E4MAX if not r["sens"] and r["pos40"] is None and r["both"] is not None]
rows_main = [r for r in E4MAX if not r["sens"]]
same = all(mc("s_elfo", a, c, l)[k] == mc("s_elfo", "A1+A3", c, l)[k] for a in ("A1+A2+A3+A4", "A2+A3") for c in CLOCKS for l in (0, 1) for k in ("pos40", "pos20"))
same_clfo = all(mc("clfo", "A1+A3", c, l)[k] == mc("s_elfo", "A1+A3", c, l)[k] for c in CLOCKS for l in (0, 1) for k in ("pos40", "pos20"))
sens_rows = [r for r in E4MAX if r["sens"]]
SENS_LABEL = {"A1+A2+A3+A4": "lunar station considered instead of estimated", "A1": f"ground time transfer {TT_NS} ns"}
sk = lambda r: (f"{name[r['design']]} {r['arch']} with {SENS_LABEL[r['arch']]}, {CLOCK_NAME[r['clock']]}: {hours(r['pos40'])} for {REQUIREMENT['pos_m']:g} m, "
                f"{hours(r['pos20'])} for {ALT_POS_M:g} m")
a1c_row = lambda c: mc("s_elfo", "A1", c, 0)
w(f"For {REQUIREMENT['pos_m']:g} m: USO {hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos40'])}, CSAC {hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos40'])} "
  f"({hours(mc('s_elfo', 'A1+A3', 'csac', 1)['pos40'])} with 1 h latency), RAFS and PHM {hours(mc('s_elfo', 'A1+A3', 'rafs', 0)['pos40'])}; for {ALT_POS_M:g} m: USO "
  f"{hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos20'])}, CSAC {hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos20'])} (S-ELFO A1+A3; "
  f"{'identical for S-ELFO A1+A2+A3+A4 and A2+A3' if same else 'NOT identical across the S-ELFO combinations: see the table'}, "
  f"{'and for CLFO A1+A3' if same_clfo else 'CLFO differs: see the table'}). Ground tracking alone (S-ELFO A1) is worse: USO {hours(a1c_row('uso')['pos40'])}, CSAC {hours(a1c_row('csac')['pos40'])}. "
  f"The velocity limit ({REQUIREMENT['vel_m_s'] * 100:g} cm/s) {'never binds' if not vel_binds else 'binds in ' + str(len(vel_binds)) + ' cases'} in the {len(rows_main)} main rows. "
  f"USO and CSAC are clock-limited; RAFS and PHM sit on the orbit and consider floor "
  f"({fm(E4ST['s_elfo_A1A3_rafs']['cadence']['U1_L0']['pos_all'], 2)} m for S-ELFO A1+A3 RAFS at U = 1 h) and their maximum cadence rests on the assumed crossover time of "
  f"{gg(math.sqrt(3 * CK.CLOCK_CLASSES['rafs'].q1 / CK.CLOCK_CLASSES['rafs'].q2), 2)} s and, for RAFS, the assumed drift rate. "
  f"Sensitivities (S-ELFO, no latency; the same limits): " + "; ".join(sk(r) for r in sens_rows if r["latency_h"] == 0) + f". {tag14} {tag15}\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 3: SISE against architecture
# ------------------------------------------------------------------------------------------------------------------------------
w("## 3. SISE against architecture\n")
tag16 = claim("SISE_pos and SISE_vel 95% (headline window) against architecture, both designs, with and without the lunar-ephemeris proxy", f"{SC1}; {SC2}",
              "results/e1/e1_sise_pos_vs_age.png; results/e1/e1_sise_vel_vs_age.png", "tests/test_sise.py::test_mixture_quantile_against_sampling; tests/test_sise.py::test_imhof_against_sampling_anisotropic",
              "unverified input (the lunar-ephemeris proxy, the lunar-station sigma and the ground time transfer sigma drive several rows)", "e1/e1.json analysis.*.*.rafs.windows.U6; e2/e2.json pooled_u6_with_without_lunar_ephemeris")
tag17 = claim("A3 alone is a datum artefact; A4 alone fails the position requirement; adding links can make the consider SISE worse (lunar station considered)", f"{SC1}", "results/e1/e1_sise_pos_vs_age.png",
              "tests/test_odts.py::test_time_transfer_datum_defect_is_the_common_offset_and_rate", "supported (the A4 values depend on the assumed lunar-station sigma)",
              "e1/e1.json analysis.*.A3, A4, A1+A2+A3+A4 [station considered]")
tag18 = claim("Design comparison: S-ELFO better with ground tracking alone, CLFO better with crosslinks", f"{SC1}; {SC2}", "results/e1/e1_sise_pos_vs_age.png; results/e2/e2_waterfall_clfo.png",
              NO_TEST, "partly supported (the reversal is carried by the ephemeris proxy; the reason is not isolated by a run)", "e1/e1.json; e2/e2.json pooled_u6_with_without_lunar_ephemeris")
w("SISE_pos 95% pooled over data ages 0 to 6 h [m] (upload every 6 h; RAFS clocks) with all consider groups and without `lunar_ephemeris` (same runs, group switched off), and "
  "SISE_vel 95% [mm/s] with all groups:\n")
w("| architecture | S-ELFO all [m] | S-ELFO without proxy [m] | S-ELFO vel [mm/s] | CLFO all [m] | CLFO without proxy [m] | CLFO vel [mm/s] |")
w("|---|---|---|---|---|---|---|")
pw = E2["pooled_u6_with_without_lunar_ephemeris"]
fail_pos, fail_vel = {d: [] for d, _ in DESIGNS}, {d: [] for d, _ in DESIGNS}
for arch in ARCH_ORDER + ["A1+A2+A3+A4 [station considered]"]:
    cells = []
    for d, _ in DESIGNS:
        p, v = win(d, arch, "rafs", UH, "pos")["sampled"], win(d, arch, "rafs", UH, "vel")["sampled"]
        ne = pw[d].get(arch, {}).get("no_eph")
        cells += [fm(p), fm(ne) if ne is not None else "n/a", fm(v * 1e3)]
        if p > REQUIREMENT["pos_m"]:
            fail_pos[d].append(arch)
        if v > REQUIREMENT["vel_m_s"]:
            fail_vel[d].append(arch)
    w(f"| {arch} | " + " | ".join(cells) + " |")
w("")
w(f"Against the (TBC) requirement of {REQUIREMENT['pos_m']:g} m and {REQUIREMENT['vel_m_s'] * 100:g} cm/s the architectures that fail are: position S-ELFO {', '.join(fail_pos['s_elfo']) or 'none'}; "
  f"CLFO {', '.join(fail_pos['clfo']) or 'none'}; velocity S-ELFO {', '.join(fail_vel['s_elfo']) or 'none'}; CLFO {', '.join(fail_vel['clfo']) or 'none'}. "
  f"A3 alone ({fm(win('s_elfo', 'A3', 'rafs', UH, 'pos')['sampled'], 4)} m) is a datum artefact: crosslinks cannot observe the common clock, which is held only by its prior. "
  f"A4 alone gives {fm(win('s_elfo', 'A4', 'rafs', UH, 'pos')['sampled'])} m (S-ELFO) and {fm(win('clfo', 'A4', 'rafs', UH, 'pos')['sampled'])} m (CLFO). "
  f"With the lunar station considered instead of estimated, A1+A2+A3+A4 is {fm(win('s_elfo', 'A1+A2+A3+A4 [station considered]', 'rafs', UH, 'pos')['sampled'])} m (S-ELFO) and "
  f"{fm(win('clfo', 'A1+A2+A3+A4 [station considered]', 'rafs', UH, 'pos')['sampled'])} m (CLFO) against {fm(win('s_elfo', 'A1+A2+A3+A4', 'rafs', UH, 'pos')['sampled'])} and "
  f"{fm(win('clfo', 'A1+A2+A3+A4', 'rafs', UH, 'pos')['sampled'])} m: the four-link result depends on the assumed lunar-station sigma. {tag16} {tag17}\n")
s1, c1 = win("s_elfo", "A1", "rafs", UH, "pos")["sampled"], win("clfo", "A1", "rafs", UH, "pos")["sampled"]
s13, c13 = win("s_elfo", "A1+A3", "rafs", UH, "pos")["sampled"], win("clfo", "A1+A3", "rafs", UH, "pos")["sampled"]
w(f"Design comparison: with ground tracking alone S-ELFO is better (A1 {fm(s1)} m against {fm(c1)} m; without the proxy {fm(pw['s_elfo']['A1']['no_eph'])} against {fm(pw['clfo']['A1']['no_eph'])} m); "
  f"with crosslinks the order reverses (A1+A3 {fm(s13)} m against {fm(c13)} m; without the proxy {fm(pw['s_elfo']['A1+A3']['no_eph'])} against {fm(pw['clfo']['A1+A3']['no_eph'])} m). "
  f"Almost all of the A1+A3 difference is the ephemeris proxy, which E3 shows is pessimistic for Earth tracking, so it is not a property of the designs; the reasons are not isolated by a run. "
  f"For A2 the two designs are close ({fm(pw['s_elfo']['A2']['all'])} against {fm(pw['clfo']['A2']['all'])} m; {fm(pw['s_elfo'][A2_SHORT]['all'])} against {fm(pw['clfo'][A2_SHORT]['all'])} m with the shortfall). Each number is for one cutoff and one phase of the constellation. {tag18}\n")

tag19 = claim("Error-budget waterfall headline per architecture at ages 0 and 24 h, with and without the lunar-ephemeris proxy", f"{SC2}", "results/e2/e2_waterfall_s_elfo.png; results/e2/e2_waterfall_clfo.png",
              "tests/test_estimator.py::test_group_contributions_sum_to_consider_part", "unverified input (as the previous table)", "e2/e2.json waterfall")
w("Waterfall headline (SISE_pos 95% at a single age, exact Imhof mixture over the six satellites; all consider groups / without `lunar_ephemeris` [m]; dominant term by variance share):\n")
for d, dn in DESIGNS:
    w(f"{dn}:\n")
    w("| architecture | age 0 h | age 24 h | dominant term at 0 h | dominant term at 24 h |")
    w("|---|---|---|---|---|")
    for arch in ARCH_ORDER:
        wf = E2["waterfall"][d][arch]
        t0, t24 = top_terms(d, arch, 0)[0], top_terms(d, arch, 24)[0]
        w(f"| {arch} | {fm(wf['0.0']['sise_total'])} / {fm(wf['0.0']['sise_no_eph'])} | {fm(wf['24.0']['sise_total'])} / {fm(wf['24.0']['sise_no_eph'])} | "
          f"{t0[0]} ({pct(t0[1])}) | {t24[0]} ({pct(t24[1])}) |")
    w("")
w(f"The percentile is not additive; the shares are variance shares of the 4-D mean-square error. {tag19}\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 4: published comparison
# ------------------------------------------------------------------------------------------------------------------------------
w("## 4. Comparison with published studies\n")
tag20 = claim("Comparison with ATLAS, Iiyama et al. 2024 and Iiyama and Gao 2026 (every difference above a factor of three listed)", f"{SC1}; {SC4}",
              "results/e1/e1_sise_pos_vs_age.png; results/e4/e4_vel_vs_age.png", NO_TEST, "partly supported (the published numbers were not re-read; the differences above a factor of three are mostly not explained)",
              "e1/e1.json analysis.*.A1/A2.*.windows.U10/U24, rtn; e4/e4_stats.json age_curve; e4/e4_atlas.json")


def cross(curve_age, curve_val, thr):
    """First crossing of thr by linear interpolation (None if never)."""
    if curve_val[0] >= thr:
        return 0.0
    for i in range(1, len(curve_age)):
        if curve_val[i] >= thr:
            f = (thr - curve_val[i - 1]) / (curve_val[i] - curve_val[i - 1])
            return curve_age[i - 1] + f * (curve_age[i] - curve_age[i - 1])
    return None


def cross_for(tagname):
    ac = E4ST[tagname]["age_curve"]
    return cross(ac["age_h"], [v * 1e3 for v in ac["vel_all"]], PUBLISHED["atlas_vel_mm_s"]), max(v * 1e3 for v in ac["vel_all"])


age_uso_a1, _ = cross_for("s_elfo_A1_uso")
age_uso_a13, _ = cross_for("s_elfo_A1A3_uso")
age_uso_tt, _ = cross_for("s_elfo_A1_uso_tt100ns")
_, vmax_rafs_a1 = cross_for("s_elfo_A1_rafs")
age_rafs_a1, _ = cross_for("s_elfo_A1_rafs")
atl_vals = [r["age_2mm_h"] for r in E4ATL if r["design"] == "s_elfo" and r["arch"] == "A1" and r["clock"] == "uso"]
assert any(abs(age_uso_a1 - v) < 0.02 for v in atl_vals if v is not None), (age_uso_a1, atl_vals)
rafs_adev = CK.CLOCK_CLASSES["rafs"].adev(1.0e4)
c_m_s = 299792458.0
implied = PUBLISHED["atlas_vel_mm_s"] * 1e-3 / c_m_s
ratio_clock = implied / rafs_adev
a2s = lambda d, arch, c: win(d, arch, c, UL, "pos")
ratio_vel_atlas = PUBLISHED['atlas_vel_mm_s'] / (win('s_elfo', 'A1', 'rafs', UM, 'vel')['sampled'] * 1e3)
rms_age0 = {d: rtn_rms3(AN[d]["A1"]["rafs"]["rtn"]["ages"]["0.0"]["con"]) for d, _ in DESIGNS}
rms_x0 = rtn_rms3(AN["s_elfo"]["A1"]["rafs"]["rtn"]["ages"]["0.0"]["x"])
rows = []     # (quantity, ours, published, ratio, explanation key)
for d, dn in DESIGNS:
    p10 = win(d, "A1", "rafs", UM, "pos")["sampled"]
    v10 = win(d, "A1", "rafs", UM, "vel")["sampled"] * 1e3
    rows.append((f"{dn} A1 SISE_pos 95%, ages 0-10 h [m]", p10, PUBLISHED["atlas_sise_pos_m"], "ATLAS, 95% up to 10 h", "none"))
    rows.append((f"{dn} A1 SISE_vel 95%, ages 0-10 h [mm/s]", v10, PUBLISHED["atlas_vel_mm_s"], "ATLAS, velocity SISE", "vel"))
    rows.append((f"{dn} A1 consider 3-D position error RMS at age 0 [m]", rms_age0[d], PUBLISHED["atlas_state_pos_m"], "ATLAS, state below the value after a 4-day batch", "state"))
rows.append(("S-ELFO A1, age of 2 mm/s SISE_vel, USO [h]", age_uso_a1, PUBLISHED["atlas_age_h"]["uso"], "ATLAS Table 4, USO", "age"))
rows.append(("S-ELFO A1+A3, age of 2 mm/s SISE_vel, USO [h]", age_uso_a13, PUBLISHED["atlas_age_h"]["uso"], "ATLAS Table 4, USO", "age"))
for d, dn in DESIGNS:
    for arch in ("A2", A2_SHORT):
        r = AN[d][arch]["rafs"]["windows"][UL]
        rows.append((f"{dn} {arch} 99.7% 3-D position error, ages 0-24 h [m]", r["pos"]["q997_3d"], PUBLISHED["iiyama_pos_m"], "Iiyama et al. 2024, 99.7% below the value (ELFO)", "none"))
        rows.append((f"{dn} {arch} 99.7% 3-D velocity error, ages 0-24 h [mm/s]", r["vel"]["q997_3d"] * 1e3, PUBLISHED["iiyama_vel_mm_s"], "Iiyama et al. 2024, 99.7% below the value", "iiyama_vel"))
NOTES = {
    "none": ("", ""),
    "vel": ("a", "not explained. Clue: a velocity SISE of 2 mm/s after about 4 h of data age with RAFS implies a clock-frequency error of about "
                 f"{implied:.1e} (2 mm/s / c), which is about {fm(ratio_clock, 2)} times the RAFS Allan deviation at 1e4 s of this study's clock model ({rafs_adev:.2e}); "
                 "ATLAS's own clock and time-synchronisation assumptions were not found in the text read"),
    "age": ("b", "not explained (same clue as (a)). A ground time transfer of "
                 f"{TT_NS} ns instead of {gg(SCN.TIME_TRANSFER_SIGMA_S * 1e9)} ns lowers the S-ELFO A1 USO age to {fm(age_uso_tt, 3)} h (ratio {fm(age_uso_tt / PUBLISHED['atlas_age_h']['uso'], 2)}) but leaves the RAFS result unchanged, "
                 "so it does not close the gap"),
    "state": ("c", "explanation given, untested by a separate run: the figure here is the consider covariance (ephemeris proxy, DSN range bias), which an estimated-state-only figure leaves out; "
                   f"the filter-only error is {fm(rms_x0, 2)} m RMS (S-ELFO), consistent with a figure below {gg(PUBLISHED['atlas_state_pos_m'])} m"),
    "iiyama_vel": ("d", "not explained. The published figure is an upper bound (\"below\") from a carrier-phase filter, while this study is a pseudorange-only covariance analysis with assumed sigmas, "
                        "so the numbers are not like for like (untested)"),
}
w("| quantity | this study | published | source of the published value | ratio (larger / smaller) | status |")
w("|---|---|---|---|---|---|")
big = []
for q, ours, pub, src, key in rows:
    ratio = max(ours, pub) / min(ours, pub)
    direction = "this study larger" if ours > pub else "this study smaller"
    big_ = ratio > 3.0
    if big_:
        big.append(q)
    w(f"| {q} | {fm(ours, 3)} | {fm(pub, 3)} | {src} | {fm(ratio, 2)} ({direction}) | {'above 3x, see (' + NOTES[key][0] + ')' if big_ else 'within a factor of three'} |")
w(f"| S-ELFO A1 RAFS, age of {gg(PUBLISHED['atlas_vel_mm_s'])} mm/s SISE_vel [h] | not reached (maximum {fm(vmax_rafs_a1, 2)} mm/s over the ages 0 to {LONG_H} h) | {fm(PUBLISHED['atlas_age_h']['rafs'])} | ATLAS | not defined | above 3x, see (b) |")
w("")
for k in ("vel", "age", "state", "iiyama_vel"):
    w(f"- ({NOTES[k][0]}) {NOTES[k][1]}.")
w("")
w(f"Iiyama and Gao 2026 (arXiv:2601.16393) quote only \"meter-level\" orbit and sub-millimetre-per-second velocity, with no figure to compare quantitatively; the crosslink combinations here give "
  f"{fm(min(win(d, a, 'rafs', UH, 'pos')['sampled'] for d, _ in DESIGNS for a in ('A1+A3', 'A2+A3', 'A3+A4', 'A1+A2+A3+A4')), 2)} to "
  f"{fm(max(win(d, a, 'rafs', UH, 'pos')['sampled'] for d, _ in DESIGNS for a in ('A1+A3', 'A2+A3', 'A3+A4', 'A1+A2+A3+A4')), 2)} m (95%, ages 0-{HEAD_H} h). "
  f"Architecture differences (ATLAS: four satellites, K-band same-beam interferometry; here six satellites, DSN range and Doppler) are not isolated by a run. "
  f"The published values are those recorded from the sources in `docs/references.bib` and were not re-read for this summary; the ATLAS state and Iiyama figures are upper bounds stated in the sources. {tag20}\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 5: assumptions
# ------------------------------------------------------------------------------------------------------------------------------

PS = SCN.PHYSICAL_SOURCES
tag21 = claim("Assumptions that drive the results", f"{SC1}; {SC4}; {SC5}", "none", "tests/test_scenario.py::test_physical_groups_content", "unverified input (by definition: the list of open inputs)",
              "scenario.PHYSICAL_SOURCES; clocks.CLOCK_CLASSES; scenario/proxy_de421_de440.json; e1/e1.json")
q2 = lambda n: CK.CLOCK_CLASSES[n]
tau_c = {n: math.sqrt(3 * q2(n).q1 / q2(n).q2) for n in ("rafs", "phm")}
sta_c = win("s_elfo", "A1+A2+A3+A4 [station considered]", "rafs", UH, "pos")["sampled"]
sta_e = win("s_elfo", "A1+A2+A3+A4", "rafs", UH, "pos")["sampled"]
w("## 5. Assumptions that drive the results, and what the error model lacks\n")
w("Inputs without a verified source (every number below is the value used):\n")
w(f"- **Lunar-ephemeris and orientation proxy**: the DE421 - DE440 difference, RMS per axis over {fm((PROXY['span_et'][1] - PROXY['span_et'][0]) / 86400, 2)} d: Earth "
  f"{', '.join(fm(x * 1e3, 3) for x in PROXY['earth_km'])} m, Sun {', '.join(fm(x * 1e3, 3) for x in PROXY['sun_km'])} m, orientation {', '.join(fm(x * 1e6, 3) for x in PROXY['pa_rad'])} urad. It measures how much "
  f"the products changed, not the error of DE440 today, and is epoch dependent (E3 repeats the comparison one year later: Earth offset {fm(E3['a1']['epoch1']['earth_pos_m']['p95'], 3)} m then {fm(E3['a1']['epoch2']['earth_pos_m']['p95'], 3)} m, Sun {fm(E3['a1']['epoch1']['sun_pos_m']['p95'], 3)} m then {fm(E3['a1']['epoch2']['sun_pos_m']['p95'], 3)} m, 95th percentiles). It dominates A1-based architectures at age 0.")
w(f"- **DSN range bias {gg(PS['dsn_range_bias_km'][0] * 1e3)} m** (from a search summary of a JPL report, not read in full) and the DSN station coordinates {gg(PS['dsn_station_km'][0] * 1e5)} cm per axis (unverified).")
w(f"- **Ground time transfer {gg(SCN.TIME_TRANSFER_SIGMA_S * 1e9)} ns** (assumption; no lunar-distance figure found); {TT_NS} ns changes the USO age at {gg(PUBLISHED['atlas_vel_mm_s'])} mm/s from {fm(age_uso_a1, 3)} to {fm(age_uso_tt, 3)} h.")
w(f"- **Lunar station {gg(PS['lunar_station_km'][0] * 1e3)} m per axis, estimated** (assumption). Considered instead of estimated, S-ELFO A1+A2+A3+A4 is {fm(sta_c)} m instead of {fm(sta_e)} m (E1, ages 0-{HEAD_H} h, one cutoff); the E4 sensitivity run, which pools {len(E4ST['s_elfo_A1_rafs']['meta']['cutoffs_h'])} cutoffs, gives {fm(E4ST['s_elfo_A1A2A3A4_rafs_stnconsider']['cadence']['U1_L0']['pos_all'])} m instead of {fm(E4ST['s_elfo_A1A2A3A4_rafs']['cadence']['U1_L0']['pos_all'])} m at an upload interval of 1 h.")
w(f"- **Clock drift-rate priors** (per second): USO {PS['clock_drift_rate_uso'][0]:.2e} (assumption), RAFS {PS['clock_drift_rate_rafs'][0]:.2e} (assumption), CSAC {PS['clock_drift_rate_csac'][0]:.2e} "
  f"and PHM {PS['clock_drift_rate_phm'][0]:.2e} (datasheet). They set the hold time (E5), the 24 h error (E1, E2) and the order of USO and CSAC (H2). "
  f"The Safran RAFS datasheet gives a typical drift below 1e-10 per year (about 2.7e-13 per day), so the RAFS prior here is about "
  f"2.7 times optimistic: RAFS results at long ages (24 h error, E5 hold time, which uses RAFS) are correspondingly optimistic; the runs were not repeated with the datasheet value.")
w(f"- **RAFS and PHM crossover time** between white and random-walk frequency noise: RAFS {gg(tau_c['rafs'], 2)} s, PHM {gg(tau_c['phm'], 2)} s (assumption; the anchor is the datasheet value at 1e4 s); the RAFS and PHM answers of Q4 rest on it.")
w(f"- **GPS errors** (A2): orbit {gg(PS['gps_orbit_km_xyz'][0][0] * 1e3)} m per axis, isotropic, clock {gg(PS['gps_clock_s'][0] * 1e9)} ns (assumptions); transmit pattern read by eye from plots (side-lobe results about 3 dB); "
  f"the A2 link budget is the nominal one or a {SHORT_DB:g} dB shortfall.")
w(f"- **EOP sigma** {', '.join(gg(x / 4.848136811e-9, 3) for x in PS['eop_rad'][0])} mas (unverified, secondary); **SRP scale prior** {gg(SCN.SRP_PRIOR_SIGMA)} (assumption).")
w(f"- **No light time** (instantaneous geometry), **one data cutoff and one constellation phase** (each headline number is one phase of the six satellites; no variation over cutoffs), **fixed epoch** "
  f"{epoch} TDB, consider parameters **constant over the arc**, upload represented only as an age window, white measurement noise with assumed sigmas.\n")
w("Missing from the error model: troposphere, ionosphere and plasma delays, the Shapiro delay of the signals, antenna phase-centre and group-delay errors, thermal and albedo radiation pressure and the "
  "anelastic tide (sizes in `docs/models.md`), orbit manoeuvres and process noise on the orbit, time-varying (rather than constant) frame, ephemeris and orientation errors, a Schmidt-Kalman treatment "
  f"of consider parameters (the estimator ignores them), real data and the filter's response to unmodelled terms (E3 part c is the message-fit stage only). {tag21}\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 6: links
# ------------------------------------------------------------------------------------------------------------------------------
w("## 6. Per-experiment fragments and figures\n")
frag = [("scenario", ["scenario/models-section.md", "scenario/smoke.md"]), ("E1", ["e1/e1.md", "e1/commentary.md"]), ("E2", ["e2/e2.md"]), ("E3", ["e3/e3.md"]),
        ("E4", ["e4/e4.md", "e4/e4_tables.md"]), ("E5", ["e5/e5.md"]), ("E6", ["e6/e6.md", "e6/commentary.md"])]
for nm, fl in frag:
    have = [f for f in fl if (RES / f).exists()]
    figs = sorted(os.path.relpath(p, RES) for p in glob.glob(str(RES / nm.lower() / "*.png")) if "_quick" not in p) if nm.startswith("E") else []
    if have or figs:
        w(f"- **{nm}**: " + ", ".join(f"[{f}]({f})" for f in have) + ("; figures: " + ", ".join(f"[{f}]({f})" for f in figs) if figs else ""))
w("")
w("Machine-readable outputs: " + ", ".join(f"[{os.path.relpath(p, RES)}]({os.path.relpath(p, RES)})" for p in sorted(glob.glob(str(RES / "*" / "*.json")))
  if "_quick" not in p and "/stats/" not in p and "smoke" not in p and "/benchmark/" not in p) + ".\n")

(RES / "summary.md").write_text("\n".join(L) + "\n")

# ------------------------------------------------------------------------------------------------------------------------------
# README findings block (between the markers of README.md; the rest of the README is hand-written and holds no results)
# ------------------------------------------------------------------------------------------------------------------------------
cm2 = lambda d, a, c: win(d, a, c, UH, "pos")["shares"]["frac_clock"]
R = []
r_ = R.append
r_("**Findings at a glance.** Every number below is generated from the JSON outputs by `scripts/make_summary.py`; the full list with caveats is "
   "[results/summary.md](results/summary.md) and each claim has a row in [results/claims.md](results/claims.md) (script, figure, test, status). "
   "All values are 95th percentiles of the LunaNet 4-D SISE unless stated, for six satellites, RAFS clocks and data ages 0 to "
   f"{HEAD_H} h. Several inputs are assumptions (see Gaps).\n")
r_(f"- **Earth ground tracking alone (A1) is orbit-limited and, at S-ELFO perilune, along-track dominated (H1).** Position is {pct(sh['frac_position'])} of the S-ELFO error variance "
   f"({fm(u6['sampled'])} m). At the {rt['peri']['n']} perilune epochs sigma_T is {fm(pr[1])} m against {fm(pr[0], 2)} m radial and {fm(pr[2], 2)} m normal ({pct(t_share(pr))} of the variance); "
   f"not along-track dominated at apolune; CLFO has no perilune. Caveat: one cutoff and one constellation phase, and the lunar-ephemeris proxy is {pct(top_terms('s_elfo', 'A1', 0)[0][1])} "
   f"of the age-0 variance; without it position is still {pct(H1N['no_lunar_ephemeris']['frac_position'])} of the error.")
r_(f"- **GNSS (A2) is clock-limited for the weaker clocks only (H2, partly supported).** At the nominal link budget CSAC is clock-limited (clock share {pct(cm2('s_elfo', 'A2', 'csac'))} S-ELFO, "
   f"{pct(cm2('clfo', 'A2', 'csac'))} CLFO) and USO borderline ({pct(cm2('s_elfo', 'A2', 'uso'))}, {pct(cm2('clfo', 'A2', 'uso'))}); with a {SHORT_DB:g} dB shortfall only CSAC is; RAFS and PHM never are. "
   f"The USO and RAFS drift rates are assumptions.")
r_(f"- **Frame mistakes cost metres to kilometres; the DE421 - DE440 difference does not, after estimation (Q2, H3 partly supported).** Reading mean-Earth as principal-axis gives "
   f"{fm(sd['sise_pos_day0_p95_m'], 3)} m (S-ELFO) and {fm(cd_['sise_pos_day0_p95_m'], 3)} m (CLFO) of SISE_pos. The DE421 - DE440 orientation and ephemeris difference moves a satellite in PA by "
   f"{fm(ds['s_elfo']['sat_pa_displacement_m']['p95'])} and {fm(ds['clfo']['sat_pa_displacement_m']['p95'])} m, but through orbit determination it gives {fm(min(tv), 2)} to {fm(max(tv), 2)} m, the same order "
   f"as the estimation-only error. The constant-offset proxy used in the consider groups gives {fm(min(cm), 2)} to {fm(max(cm), 2)} m and overstates the Earth line-of-sight error by about an order of magnitude "
   f"({fm(tv[0], 2)} against {fm(cm[0], 2)} m for A1).")
r_(f"- **The periodic relativistic clock term is tens of metres before the message fit and not after it (H5).** {fm(cw('1_omit_before_fit', 0))} m for S-ELFO; {fits} m after a fit over "
   f"{', '.join(str(h) for h in FIT_H[:-1])} and {FIT_H[-1]} h intervals. Time-scale definition mismatches are common mode, except the position term ({fm(npos['differential']['before']['day0_pos_m'], 3)} m before a fit, "
   f"{fm(npos['differential']['T1h']['day0_pos_m'], 2)} m after a {FIT_H[0]} h fit).")
r_(f"- **On crosslinks alone the 4-D SISE holds {fm(hs['hold_time_days']['full4d_con'], 2)} d ({fm(hn['hold_time_days']['full4d_con'], 2)} d with an NRHO link) (Q3, H4 partly supported).** "
   f"The weak directions are the three constellation rotations and the two clock datum directions; the hold time is set by the assumed common clock drift rate, and positioning users "
   f"(common clock removed) stay at {fm(min(pc_all), 2)} to {fm(max(pc_all), 2)} m. The NRHO link does not make the absolute rotations observable.")
r_(f"- **Clock class against cadence (Q4).** For {REQUIREMENT['pos_m']:g} m the maximum upload interval is USO {hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos40'])}, CSAC {hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos40'])} "
   f"({hours(mc('s_elfo', 'A1+A3', 'csac', 1)['pos40'])} with 1 h latency), RAFS and PHM {hours(mc('s_elfo', 'A1+A3', 'rafs', 0)['pos40'])}; for {ALT_POS_M:g} m, USO "
   f"{hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos20'])} and CSAC {hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos20'])}. RAFS and PHM rest on an assumed crossover time and are lower bounds.")
r_(f"- **Adding links can make the consider SISE worse.** With the {gg(PS['lunar_station_km'][0] * 1e3)} m lunar station considered rather than estimated, A1+A2+A3+A4 is {fm(sta_c)} m against {fm(sta_e)} m (S-ELFO).")
r_(f"- **Against published studies** the SISE position numbers are within a factor of three of ATLAS and of Iiyama et al. The consider position error at age 0 is "
   f"{fm(rms_age0['s_elfo'] / PUBLISHED['atlas_state_pos_m'], 2)} times the ATLAS state figure (the consider terms explain it; untested). The velocity and clock-cadence differences above a factor of three "
   f"(ATLAS: {fm(ratio_vel_atlas, 2)} times lower velocity SISE here; USO age at {gg(PUBLISHED['atlas_vel_mm_s'])} mm/s {fm(age_uso_a1 / PUBLISHED['atlas_age_h']['uso'], 2)} to {fm(age_uso_a13 / PUBLISHED['atlas_age_h']['uso'], 2)} times longer; RAFS never reaches it; "
   f"Iiyama et al. velocity bound {fm(PUBLISHED['iiyama_vel_mm_s'] / (AN['s_elfo']['A2']['rafs']['windows'][UL]['vel']['q997_3d'] * 1e3), 2)} times higher than here at the nominal link budget) are not explained.")
r_("")
r_("SISE_pos 95% [m] against architecture (all consider groups; without the lunar-ephemeris proxy in brackets):\n")
r_("| architecture | S-ELFO | CLFO |")
r_("|---|---|---|")
for arch in ARCH_ORDER:
    cells = [f"{fm(win(d, arch, 'rafs', UH, 'pos')['sampled'])} ({fm(pw[d][arch]['no_eph'])})" for d, _ in DESIGNS]
    r_(f"| {arch} | " + " | ".join(cells) + " |")
RB = "\n".join(R)
rd = (ROOT / "README.md").read_text()
a, b_ = "<!-- findings:start -->", "<!-- findings:end -->"
assert a in rd and b_ in rd, "README.md lacks the findings markers"
rd = rd[:rd.index(a) + len(a)] + "\n" + RB + "\n" + rd[rd.index(b_):]
(ROOT / "README.md").write_text(rd)

# ------------------------------------------------------------------------------------------------------------------------------
# claims.md
# ------------------------------------------------------------------------------------------------------------------------------
C = ["# Claims\n",
     "One row per claim of `results/summary.md` (generated together with it by `scripts/make_summary.py`). Status: supported, partly supported, not supported, or unverified input "
     "(the result is computed, but an input that drives it is an assumption or could not be verified; named in the row). \"Test\" lists the tests of the method pieces behind the claim; "
     "\"none\" means the claim is an experiment result that no unit test can check. Script column: path and the flag that runs the reduced version (every script writes only under its own `results/` folder; "
     "`python3 scripts/run_all.py` runs them all).\n",
     "| id | claim | script | figure | test | status | source of the numbers |", "|---|---|---|---|---|---|---|"]
for cid, title, script, fig, test, status, src in CLAIMS:
    C.append(f"| {cid} | {title} | `{script}` | {fig} | {test} | {status} | {src} |")
(RES / "claims.md").write_text("\n".join(C) + "\n")
log(f"summary.md: {len(L)} lines; claims.md: {len(CLAIMS)} claims; differences above 3x: {len(big)}")
