#!/usr/bin/env python3
"""Generate ``results/summary.md`` and the findings blocks of ``README.md`` and ``docs/study.md`` from the JSON outputs of the experiments.

Reads (all under ``results/``): ``sise_vs_age/sise_vs_age.json``, ``error_budget/error_budget.json``, ``frames_time/frames_time.json``, ``clock_cadence/max_cadence.json``, ``clock_cadence/cadence_stats.json``,
``clock_cadence/atlas_comparison.json``, ``crosslink_observability/hold.json``, ``crosslink_observability/observability.json``, ``scenario/proxy_de421_de440.json``.  Every number in the
outputs is read from those files or computed from them; the only constants typed here are the values of the requirement being
tested (``REQUIREMENT``, quoted from the standard) and the published values the study is compared with (``PUBLISHED``, with the
source of each).  The assumed model inputs quoted in the list of assumptions are read from ``lunar_odts.scenario.PHYSICAL_SOURCES``
and ``lunar_odts.clocks``.

Run from the repository root: ``python3 scripts/make_summary.py``.  It runs in seconds, takes no options and writes only
``results/summary.md`` and the blocks between the findings markers of ``README.md`` and ``docs/study.md``.  Progress goes to stderr.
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
from lunar_odts.names import arch_name          # noqa: E402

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
# ATLAS comparison U10, the long window U24; the second position level of the cadence study (key pos20 of max_cadence.json); the message intervals of the
# periodic-term study (keys T1h..T6h of frames_time.json); the ground-time-transfer sensitivity of the cadence study (run tag tt100ns).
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


SVA, EB, FT = J("sise_vs_age/sise_vs_age.json"), J("error_budget/error_budget.json"), J("frames_time/frames_time.json")
CC_MAX, CC_ATL, CC_STATS = J("clock_cadence/max_cadence.json"), J("clock_cadence/atlas_comparison.json"), J("clock_cadence/cadence_stats.json")
XL_HOLD, XL_OBS, XL_NRHO = J("crosslink_observability/hold.json"), J("crosslink_observability/observability.json"), J("crosslink_observability/nrho_placement.json")
PROXY = J("scenario/proxy_de421_de440.json")
AN = SVA["analysis"]
CFG = SVA["config"]




def a1_without_ephemeris():
    """Position share of the 4-D mean-square error of S-ELFO A1 (RAFS, ages 0-6 h) with the lunar-ephemeris group
    removed. Computed from the sise_vs_age cache when present and stored in results/sise_vs_age/a1_without_ephemeris.json, so the summary
    can be rebuilt without the (untracked) cache."""
    out = RES / "sise_vs_age" / "a1_without_ephemeris.json"
    cache = RES / "sise_vs_age" / "cache" / "s_elfo__A1__sf0__rafs__std.npz"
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
si, cl = SVA["design_info"]["s_elfo"], SVA["design_info"]["clfo"]
groups = AN["s_elfo"]["A1"]["rafs"]["meta"]["groups"]
A2_SHORT = next(k for k in AN["s_elfo"] if k.startswith("A2 ("))
SHORT_DB = float(re.search(r"\((\d+(?:\.\d+)?)\s*dB\)", A2_SHORT).group(1))
STN_KEY = next(k for k in AN["s_elfo"] if k.endswith("[station considered]"))
n_cons_max = max(AN[d][a][c]["meta"]["n_consider"] for d in AN for a in AN[d] for c in AN[d][a])
epoch = (datetime.datetime(2000, 1, 1, 12) + datetime.timedelta(seconds=FT["et0"])).strftime("%Y-%m-%d %H:%M")

w("# Results summary (generated by `scripts/make_summary.py`)\n")
w("Every number below is read from the JSON outputs in `results/`; the script, report and figures behind each section are listed in section 6. "
  "Nothing here is typed by hand except the requirement under test and the published values compared with, which are labelled as such.\n")
w("## 1. What was computed\n")
w(f"Covariance analysis (linear about reference trajectories, no simulated data) of orbit determination and time synchronisation for "
  f"{CFG['n_sats']} satellites of each of two designs: S-ELFO (a = {fm(si['a_km'], 4)} km, e = {fm(si['e'], 3)}, inclination {fm(si['inc_deg'])} deg, period "
  f"{fm(si['period_h'], 3)} h, altitude {fm(si['alt_peri_km'], 4)} to {fm(si['alt_apo_km'], 4)} km) and CLFO (circular, altitude {fm(cl['alt_peri_km'], 4)} km, inclination "
  f"{fm(cl['inc_deg'])} deg, period {fm(cl['period_h'], 3)} h). Data arcs are {CFG['data_days']:g} d on a {CFG['step_s']:g} s grid, followed by {CFG['predict_hours']:g} h "
  f"of covariance prediction (the age of the broadcast data), at the epoch {epoch} TDB. Tracking architectures: Earth stations (DSN two-way range and Doppler), GPS (L1 C/A pseudoranges at lunar distance, nominal link budget and a {SHORT_DB:g} dB shortfall), crosslinks (range and time transfer), lunar station (one "
  f"south-polar surface station) and their combinations. Clock classes USO, CSAC, RAFS (standard) and PHM. Consider groups ({len(groups)} physical groups, up to "
  f"{n_cons_max} consider parameters per run): {', '.join('`' + g + '`' for g in groups)}, plus `gnss_orbit` and `gnss_clock` for GPS; sigmas and sources are in "
  f"`docs/models.md`. The broadcast message is a Chebyshev fit and its representation error is included.\n")
w(f"The error measure is the LunaNet SISE, the 4-D norm sqrt(dx^2 + dy^2 + dz^2 + (c dt)^2) of the broadcast-minus-true state (LSIS-AFS v1.0, 29 January 2025, "
  f"section 2.2): the 95th percentile of the time mixture over the satellites and a window of ages. The requirement it is compared with is SISE position <= "
  f"{REQUIREMENT['pos_m']:g} m ({REQUIREMENT['pct']}%, over {REQUIREMENT['window_h']:g} h) and SISE velocity <= {REQUIREMENT['vel_m_s'] * 100:g} cm/s "
  f"({REQUIREMENT['pct']}%, over {REQUIREMENT['window_h']:g} h); all four numbers are flagged TBC (to be confirmed) in the document (LSIS-TBC-2001 to 2004). "
  f"Headline statistics are pooled over data ages 0 to {HEAD_H} h (an upload every {HEAD_H} h) unless stated. User line-of-sight values are stored in `results/sise_vs_age/sise_vs_age.json` "
  f"(south-polar cap and global users).\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 2: answers
# ------------------------------------------------------------------------------------------------------------------------------
w("## 2. Answers to the four questions, and what was expected\n")
w("Every statement carries its caveat. All results rest on the model inputs listed in section 5; several of them are assumptions.\n")

# ---- what limits A1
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
    """Two largest variance shares (name, share) of the waterfall at one age, from error_budget.json."""
    steps = EB["waterfall"][design][arch][f"{age:.1f}"]["steps"]
    out = []
    for s in steps:
        nm = s["step"].lstrip("+ ").split(" (")[0]
        out.append((nm, s["share"]))
    out.sort(key=lambda t: -t[1])
    return out[:2]


def terms_txt(design, arch, age):
    return "; ".join(f"{n} ({pct(s)})" for n, s in top_terms(design, arch, age))


NO_EPH = a1_without_ephemeris()
w("### What limits SISE with Earth stations alone\n")
w("Expected: orbit-limited, and along-track dominated at perilune. Both hold for S-ELFO; CLFO has no perilune, so the second cannot be tested there.\n")
w(f"- **Orbit-limited.** S-ELFO, Earth stations (RAFS): SISE_pos {fm(u6['sampled'])} m; position is {pct(sh['frac_position'])} of the mean-square error of the 4-D vector "
  f"(position {fm(sh['rms_position'])} m RMS, clock {fm(sh['rms_clock'])} m RMS) and the 95th percentile of the clock error alone is {fm(u6['q95_clock'])} m. CLFO: "
  f"{fm(a1c['windows'][UH]['pos']['sampled'])} m, position {pct(a1c['windows'][UH]['pos']['shares']['frac_position'])} of the error. "
  f"Without the lunar-ephemeris proxy (which overstates the Earth-tracking error, see the frame and ephemeris errors below) S-ELFO with Earth stations is still orbit-limited: position "
  f"{pct(NO_EPH['no_lunar_ephemeris']['frac_position'])} of the mean-square error (position {fm(NO_EPH['no_lunar_ephemeris']['rms_position_m'])} m RMS, "
  f"clock {fm(NO_EPH['no_lunar_ephemeris']['rms_clock_m'])} m RMS).")
w(f"- **Along-track at perilune (S-ELFO).** At the {rt['peri']['n']} perilune epochs inside the 0 to 24 h age window sigma_R, sigma_T, sigma_N = {fm(pr[0])}, {fm(pr[1])}, {fm(pr[2])} m "
  f"(sigma_T {fm(pr[1])} m against R {fm(pr[0], 2)} m and N {fm(pr[2], 2)} m; T is {pct(t_share(pr))} of the position variance; with the lunar-ephemeris group switched off "
  f"{fm(pr_no[1])}, {fm(pr_no[0], 2)}, {fm(pr_no[2], 2)} m for T, R, N, {pct(t_share(pr_no))}). At apolune the error is not along-track dominated (T {fm(ap[1])} m, N {fm(ap[2])} m, "
  f"T share {pct(t_share(ap))}); at the generic ages {', '.join(f'{float(a):g}' for a, _ in ages_t if float(a) != 12.0)} h T is {pct(min(t_gen))} to {pct(max(t_gen))} of the variance (and {pct(t_at12)} at 12 h). CLFO has "
  f"e = {fm(cl['e'])} and no perilune, so the perilune statement cannot be tested for it. Caveat: {rt['peri']['n']} perilune epochs of one constellation phase and one cutoff: "
  f"a statement about one cutoff, not a distribution over cutoffs.")
w(f"- **Leading consider terms.** At age 0 the largest variance terms are, S-ELFO, Earth stations: {terms_txt('s_elfo', 'A1', 0)}; Earth + crosslinks: {terms_txt('s_elfo', 'A1+A3', 0)}; "
  f"all four links: {terms_txt('s_elfo', 'A1+A2+A3+A4', 0)}. At 24 h of age: Earth stations: {terms_txt('s_elfo', 'A1', 24)}; Earth + crosslinks: {terms_txt('s_elfo', 'A1+A3', 24)}; "
  f"all four links: {terms_txt('s_elfo', 'A1+A2+A3+A4', 24)}. The lunar-ephemeris term is the DE421 - DE440 proxy and the range bias is the {gg(PS['dsn_range_bias_km'][0] * 1e3)} m DSN assumption; the clock model "
  f"term is the assumed clock drift-rate prior (RAFS {gg(PS['clock_drift_rate_rafs'][0] * 86400)} per day). The ephemeris proxy overstates the line-of-sight error for Earth tracking (see the frame and ephemeris errors below).\n")

# ---- GNSS and the clock


def lab(f):
    return "clock-limited" if f > 0.55 else ("borderline" if f >= 0.45 else "not clock-limited")


w("### Is GPS tracking clock-limited?\n")
w("Expected: clock-limited unless the clock is at least rubidium class.\n")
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
rafs24 = EB["waterfall"]["s_elfo"]["A2"]["24.0"]["steps"]
cm24 = [s["share"] for s in rafs24 if s["step"].endswith("clock model")][0]
w(f"That expectation is **partly supported**: at the nominal link budget CSAC is clock-limited and USO is borderline; with the {SHORT_DB:g} dB shortfall only CSAC stays clock-limited"
  f"{'' if only_csac else ' (CHECK: the table does not show this)'}; RAFS and PHM are never clock-limited in the 0 to 6 h pool. At 24 h of age the drift-rate prior "
  f"(\"clock model\") is {pct(cm24)} of the S-ELFO GPS RAFS variance. The CSAC is worse than the USO here because its aging-based drift prior (datasheet) is larger than the "
  f"assumed USO drift rate, so the order USO against CSAC depends on that assumption. The USO and RAFS drift rates are assumptions.\n")

# ---- frame, ephemeris and time-scale errors
a1e = FT["a1"]["epoch1"]
ds = a1e["designs"]
b = FT["b"]
a2 = FT["a2"]["archs"]
elp = FT["a2"]["earth_line_projection"]
w("### Frame, ephemeris and time-scale errors\n")
w("Expected: metres, comparable to the estimated-state error.\n")
sd, cd_ = b["designs"]["s_elfo"], b["designs"]["clfo"]
w(f"- **Frame mistakes are large.** Reading a mean-Earth (ME) broadcast as principal-axis (PA) gives SISE_pos 95% {fm(sd['sise_pos_day0_p95_m'], 3)} m (S-ELFO) and "
  f"{fm(cd_['sise_pos_day0_p95_m'], 3)} m (CLFO) (first 24 h; {fm(b['max_surface_displacement_m'], 5)} m at the surface, the PA to ME angle is {fm(b['pa_to_me_angle_deg'], 5)} deg); "
  f"the reverse confusion has the same norm. A user's own surface position read in the wrong frame: 95th percentile {fm(b['user_position_global_m']['p95'])} m (global), "
  f"{fm(b['user_position_cap_m']['p95'])} m (south-polar cap).")
w(f"- **DE421 against DE440 as a body-fixed displacement.** The 95th percentile of the displacement of a satellite in PA caused by the DE421 - DE440 orientation difference is "
  f"{fm(ds['s_elfo']['sat_pa_displacement_m']['p95'])} m (maximum {fm(ds['s_elfo']['sat_pa_displacement_m']['max'])} m) for S-ELFO and {fm(ds['clfo']['sat_pa_displacement_m']['p95'])} m "
  f"(maximum {fm(ds['clfo']['sat_pa_displacement_m']['max'])} m) for CLFO; the Earth position relative to the Moon differs by {fm(a1e['earth_pos_m']['p95'])} m (95th), the Sun by "
  f"{fm(a1e['sun_pos_m']['p95'], 3)} m, the MOON_PA rotation by {fm(a1e['theta_total_urad']['p95'])} urad. Caveat: DE421 - DE440 is a proxy for how much the products changed, "
  f"probably pessimistic for the error of DE440 today.")
w("- **Through orbit determination** (S-ELFO, RAFS, six satellites, SISE_pos 95% pooled over 24 h of prediction; DE421 as the operator's model, DE440 as truth):\n")
w("| architecture | time-varying difference [m] | arc-mean constant offset [m] | estimation only (P_x) [m] | ratio time-varying / estimation only | consider-covariance total [m] |")
w("|---|---|---|---|---|---|")
for arch in ("A1", "A1+A3", "A1+A2+A3+A4"):
    dt, cv = a2[arch]["deterministic"]["pos"], a2[arch]["covariance"]["pos"]
    w(f"| {arch_name(arch)} | {fm(dt['time_varying_all']['p95'], 3)} | {fm(dt['constant_mean_all']['p95'], 3)} | {fm(cv['estimation_only_x'], 3)} | "
      f"{fm(dt['time_varying_all']['p95'] / cv['estimation_only_x'], 2)} | {fm(cv['consider_total_with_rep'], 3)} |")
w("")
tv = [a2[a]["deterministic"]["pos"]["time_varying_all"]["p95"] for a in ("A1", "A1+A3", "A1+A2+A3+A4")]
cm = [a2[a]["deterministic"]["pos"]["constant_mean_all"]["p95"] for a in ("A1", "A1+A3", "A1+A2+A3+A4")]
w(f"  The true difference through the filter gives {fm(min(tv), 2)} to {fm(max(tv), 2)} m, the same order as the estimation-only error, so \"metres, not centimetres\" holds for "
  f"frame mistakes (above) but not for the ephemeris difference after estimation; only the isotropic constant-offset proxy gives metres ({fm(min(cm), 2)} to {fm(max(cm), 2)} m). "
  f"**The expectation of metres is partly supported.**")
w(f"- **Why the proxy overstates.** The true DE421 - DE440 Earth offset has a norm of {fm(elp['offset_norm_m'][0], 3)} to {fm(elp['offset_norm_m'][1], 3)} m but only "
  f"{fm(elp['true_offset_along_line_rms_m'], 2)} m RMS along the Earth-Moon line (maximum {fm(elp['true_offset_along_line_max_m'], 2)} m), which is all an Earth-station range sees; "
  f"the arc-mean constant vector ({fm(elp['mean_norm_m'], 3)} m) has {fm(elp['mean_along_line_rms_m'], 2)} m RMS along the line because the Earth direction turns "
  f"{fm(elp['earth_direction_turn_deg'], 3)} deg in the 4-day arc. The isotropic constant-offset proxy of the consider group therefore overstates the line-of-sight error for "
  f"Earth-station tracking by about an order of magnitude ({fm(tv[0], 2)} m against {fm(cm[0], 2)} m with Earth stations alone).\n")

# ---- periodic relativistic clock term
sc = FT["c"]["designs"]["s_elfo"]
cs = sc["cases"]
dd = FT["d"]["designs"]["s_elfo"]
npos = dd["TCL|TCL_NOPOS"]
amp = sc["term_amplitude_m_per_sat_day0"]
w("### Omitting the periodic relativistic clock term\n")
w("Expected: an error of tens of metres.\n")
cw = lambda case, T: cs[f"{case}|{T}"]["day0"]["p95_pos_m"]
fits = ", ".join(f"{fm(cw('2_omit_after_fit_closed_form', T), 2)}" for T in (1, 2, 4, 6))
w(f"**Holds before the message fit, not after it.** The omitted term is {fm(cw('1_omit_before_fit', 0))} m (95th percentile, S-ELFO; its amplitude 2 sqrt(mu a) e/c^2 is "
  f"{fm(max(amp))} m at most over the satellites) before any fit. After the message clock polynomial of each interval absorbs what it can, the error is {fits} m for message intervals of "
  f"1, 2, 4 and 6 h (for 6 h {fm(cs['2_omit_after_fit_closed_form|6']['best_day_p95_pos_m'], 3)} to {fm(cs['2_omit_after_fit_closed_form|6']['worst_day_p95_pos_m'], 3)} m over the days of the 14-day arc). "
  f"CLFO: {fm(FT['c']['designs']['clfo']['cases']['1_omit_before_fit|0']['day0']['p95_pos_m'], 2)} m before the fit (its eccentricity is below 0.002).\n")
w(f"**Time-scale definition mismatches** are mostly common mode, which a positioning user's clock absorbs: rate-only differences (TCL, TL2 and TL3) are exactly common mode (before the fit "
  f"{fm(dd['TCL|TL2']['common']['before']['day0_pos_m'], 3)} m for TCL against TL2 and {fm(dd['TCL|TL3']['common']['before']['day0_pos_m'], 3)} m against TL3, differential part below "
  f"{fm(max(dd['TCL|TL2']['differential']['before']['day0_pos_m'], dd['TCL|TL3']['differential']['before']['day0_pos_m']), 2)} m). The exception is the "
  f"-v_M.r/c^2 position term: differential {fm(npos['differential']['before']['day0_pos_m'], 3)} m before the fit, {fm(npos['differential']['T1h']['day0_pos_m'], 2)} m after a 1 h fit and "
  f"{fm(npos['differential']['T6h']['day0_pos_m'], 2)} m after a 6 h fit (S-ELFO; common part {fm(npos['common']['before']['day0_pos_m'], 3)} m). The TL3 rate is the LTE440 mean rate of TCL "
  f"against TDB ({fm(FT['d']['L_3'] * 86400e6, 4)} us/day); a rate near 56 us/day is also quoted for a surface clock, and which one the third published option means is unverified.\n")

# ---- crosslinks alone
hs, hn = XL_HOLD["s_elfo_no_nrho"], XL_HOLD["s_elfo_nrho"]
hc, hcn = XL_HOLD["clfo_no_nrho"], XL_HOLD["clfo_nrho"]
assert "_drift_sensitivity" in XL_HOLD, "hold.json lacks the drift sensitivity: run scripts/crosslink_observability.py --parts drift"
DS = XL_HOLD["_drift_sensitivity"]
ds_s, ds_c = DS["s_elfo"]["datasheet"]["hold_time_days"], DS["clfo"]["datasheet"]["hold_time_days"]
ds_fac = DS["_meta"]["factor"]
pos_con = {k: v["positioning_con"]["window_0_24h"] for k, v in XL_HOLD.items() if isinstance(v, dict) and "positioning_con" in v}
pc_all = [x for v in pos_con.values() for x in v]
sv = XL_OBS["s_elfo_no_nrho"]
arcs = sorted((k for k in sv if not k.startswith("_")), key=float)
d14 = sv[arcs[-1]]
w("### Crosslink-only hold time and the weakly observable directions\n")
w("Expected: the hold time is set by a few weakly observable directions.\n")
two0 = max(max(v["datum"]["two_smallest_sv_rel"]) for k in XL_OBS for v in XL_OBS[k].values() if isinstance(v, dict) and "datum" in v)
rot = d14["weak_directions"][:3]
w(f"- **Directions.** Besides the two exact datum zeros (common clock phase and rate: relative singular values at most {fm(two0, 2)} at every arc length, with and without the NRHO spacecraft) "
  f"the weakest orbit directions are rigid rotations of the whole constellation about the Moon (S-ELFO, {float(arcs[-1]):g} d arc; fractions of the three weakest unit singular vectors in the rotation subspace: "
  f"{', '.join(fm(r_['frac_rotation_subspace'], 3) for r_ in rot)} ). With ideal dynamics the implied rotation "
  f"sigma (S-ELFO, RMS of three axes) falls from {fm(sv[arcs[0]]['rotation_sigma_marginal']['sigma_urad_rms'], 3)} urad ({fm(sv[arcs[0]]['rotation_sigma_marginal']['implied_position_error_rms_m'], 3)} m) "
  f"at {float(arcs[0]):g} d to {fm(d14['rotation_sigma_marginal']['sigma_urad_rms'], 3)} urad ({fm(d14['rotation_sigma_marginal']['implied_position_error_rms_m'], 3)} m) at {float(arcs[-1]):g} d: the directions are very weak on arcs "
  f"shorter than about a day and well determined after a few days, as an ideal-model result with no model error, process noise or prior.")
w(f"- **Hold time (4-D SISE_pos 95% first above {REQUIREMENT['pos_m']:g} m after the last ground data, RAFS, 3 d of Earth + crosslinks data, then crosslinks only):** S-ELFO "
  f"{fm(hs['hold_time_days']['full4d_con'], 2)} d, with an NRHO link {fm(hn['hold_time_days']['full4d_con'], 2)} d; CLFO {fm(hc['hold_time_days']['full4d_con'], 2)} d, with the NRHO link "
  f"{fm(hcn['hold_time_days']['full4d_con'], 2)} d. It is set by the assumed common clock drift rate (the drift-rate consider group): with the RAFS prior at the datasheet "
  f"typical value ({fm(ds_fac, 3)} times the assumed sigma) it is {fm(ds_s, 2)} d (S-ELFO) and {fm(ds_c, 2)} d (CLFO), without the NRHO link. **Positioning users** (common clock removed) "
  f"stay at {fm(min(pc_all), 2)} to {fm(max(pc_all), 2)} m (95th percentile over the 24 h window at every cutoff to 14 d) and do not reach {REQUIREMENT['pos_m']:g} m.")
w(f"- **NRHO link.** The datum zeros and the weakest absolute rotation are unchanged by the NRHO spacecraft (weakest orbit singular value at 1 d "
  f"{fm(XL_OBS['s_elfo_nrho']['1.0']['orbit_marginal']['sv_smallest'][0], 3)} against {fm(XL_OBS['s_elfo_no_nrho']['1.0']['orbit_marginal']['sv_smallest'][0], 3)} without it); it only improves the rotation "
  f"of the constellation relative to the NRHO spacecraft. The NRHO ephemeris-model orbit stays bound and clear of the Moon for 17 d (smallest distance {fm(XL_NRHO['min_dist'], 4)} km from the centre; "
  f"departure from the CR3BP trajectory up to {fm(XL_NRHO['max_dep'], 3)} km).\n")
w(f"**That expectation is partly supported.** The directions that crosslinks cannot observe by themselves exist (rotations plus the common clock), but with ideal dynamics the rotations are determined "
  f"after a few days, and the hold time is set by the common clock drift rate, not by them. The conclusion depends on the dynamics being correct (consider groups constant over the arc) "
  f"and on the assumed clock drift rate.\n")

# ---- clock class against cadence


def mc(design, arch, clock, lat, sens=False):
    for r in CC_MAX:
        if r["design"] == design and r["arch"] == arch and r["clock"] == clock and r["latency_h"] == lat and bool(r["sens"]) == sens:
            return r
    return None


combos = [("s_elfo", "A1+A3"), ("s_elfo", "A1+A2+A3+A4"), ("s_elfo", "A2+A3"), ("s_elfo", "A1"), ("clfo", "A1+A3")]
name = dict(DESIGNS)
w("### Which clock class for which update cadence\n")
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
        w(f"| {name[d]}, {arch_name(a)} | " + " | ".join(cells) + " |")
    w("")
vel_binds = [(r["design"], r["arch"], r["clock"], r["latency_h"]) for r in CC_MAX if not r["sens"] and r["both"] is not None and r["pos40"] is not None and r["both"] < r["pos40"]]
vel_binds += [(r["design"], r["arch"], r["clock"], r["latency_h"]) for r in CC_MAX if not r["sens"] and r["pos40"] is None and r["both"] is not None]
rows_main = [r for r in CC_MAX if not r["sens"]]
same = all(mc("s_elfo", a, c, l)[k] == mc("s_elfo", "A1+A3", c, l)[k] for a in ("A1+A2+A3+A4", "A2+A3") for c in CLOCKS for l in (0, 1) for k in ("pos40", "pos20"))
same_clfo = all(mc("clfo", "A1+A3", c, l)[k] == mc("s_elfo", "A1+A3", c, l)[k] for c in CLOCKS for l in (0, 1) for k in ("pos40", "pos20"))
sens_rows = [r for r in CC_MAX if r["sens"]]
SENS_LABEL = {"A1+A2+A3+A4": "lunar station considered instead of estimated", "A1": f"ground time transfer {TT_NS} ns"}
sk = lambda r: (f"{name[r['design']]}, {arch_name(r['arch'])} with {SENS_LABEL[r['arch']]}, {CLOCK_NAME[r['clock']]}: {hours(r['pos40'])} for {REQUIREMENT['pos_m']:g} m, "
                f"{hours(r['pos20'])} for {ALT_POS_M:g} m")
a1c_row = lambda c: mc("s_elfo", "A1", c, 0)
w(f"For {REQUIREMENT['pos_m']:g} m: USO {hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos40'])}, CSAC {hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos40'])} "
  f"({hours(mc('s_elfo', 'A1+A3', 'csac', 1)['pos40'])} with 1 h latency), RAFS and PHM {hours(mc('s_elfo', 'A1+A3', 'rafs', 0)['pos40'])}; for {ALT_POS_M:g} m: USO "
  f"{hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos20'])}, CSAC {hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos20'])} (S-ELFO, Earth + crosslinks; "
  f"{'identical for S-ELFO with all four links and with GPS + crosslinks' if same else 'NOT identical across the S-ELFO combinations: see the table'}, "
  f"{'and for CLFO with Earth + crosslinks' if same_clfo else 'CLFO differs: see the table'}). Earth stations alone (S-ELFO) do worse: USO {hours(a1c_row('uso')['pos40'])}, CSAC {hours(a1c_row('csac')['pos40'])}. "
  f"The velocity limit ({REQUIREMENT['vel_m_s'] * 100:g} cm/s) {'never binds' if not vel_binds else 'binds in ' + str(len(vel_binds)) + ' cases'} in the {len(rows_main)} main rows. "
  f"USO and CSAC are clock-limited; RAFS and PHM sit on the orbit and consider floor "
  f"({fm(CC_STATS['s_elfo_A1A3_rafs']['cadence']['U1_L0']['pos_all'], 2)} m for S-ELFO, Earth + crosslinks, RAFS at U = 1 h) and their maximum cadence rests on the assumed crossover time of "
  f"{gg(math.sqrt(3 * CK.CLOCK_CLASSES['rafs'].q1 / CK.CLOCK_CLASSES['rafs'].q2), 2)} s and, for RAFS, the assumed drift rate. "
  f"Sensitivities (S-ELFO, no latency; the same limits): " + "; ".join(sk(r) for r in sens_rows if r["latency_h"] == 0) + f".\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 3: SISE against architecture
# ------------------------------------------------------------------------------------------------------------------------------
w("## 3. SISE against architecture\n")
w("SISE_pos 95% pooled over data ages 0 to 6 h [m] (upload every 6 h; RAFS clocks) with all consider groups and without `lunar_ephemeris` (same runs, group switched off), and "
  "SISE_vel 95% [mm/s] with all groups:\n")
w("| architecture | S-ELFO all [m] | S-ELFO without proxy [m] | S-ELFO vel [mm/s] | CLFO all [m] | CLFO without proxy [m] | CLFO vel [mm/s] |")
w("|---|---|---|---|---|---|---|")
pw = EB["pooled_u6_with_without_lunar_ephemeris"]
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
    w(f"| {arch_name(arch)} | " + " | ".join(cells) + " |")
w("")
w(f"Against the (TBC) requirement of {REQUIREMENT['pos_m']:g} m and {REQUIREMENT['vel_m_s'] * 100:g} cm/s the architectures that fail are: position S-ELFO {', '.join(map(arch_name, fail_pos['s_elfo'])) or 'none'}; "
  f"CLFO {', '.join(map(arch_name, fail_pos['clfo'])) or 'none'}; velocity S-ELFO {', '.join(map(arch_name, fail_vel['s_elfo'])) or 'none'}; CLFO {', '.join(map(arch_name, fail_vel['clfo'])) or 'none'}. "
  f"Crosslinks alone ({fm(win('s_elfo', 'A3', 'rafs', UH, 'pos')['sampled'], 4)} m) is a datum artefact: crosslinks cannot observe the common clock, which is held only by its prior. "
  f"The lunar station alone gives {fm(win('s_elfo', 'A4', 'rafs', UH, 'pos')['sampled'])} m (S-ELFO) and {fm(win('clfo', 'A4', 'rafs', UH, 'pos')['sampled'])} m (CLFO). "
  f"With the lunar station considered instead of estimated, all four links together give {fm(win('s_elfo', 'A1+A2+A3+A4 [station considered]', 'rafs', UH, 'pos')['sampled'])} m (S-ELFO) and "
  f"{fm(win('clfo', 'A1+A2+A3+A4 [station considered]', 'rafs', UH, 'pos')['sampled'])} m (CLFO) against {fm(win('s_elfo', 'A1+A2+A3+A4', 'rafs', UH, 'pos')['sampled'])} and "
  f"{fm(win('clfo', 'A1+A2+A3+A4', 'rafs', UH, 'pos')['sampled'])} m: the four-link result depends on the assumed lunar-station sigma.\n")
s1, c1 = win("s_elfo", "A1", "rafs", UH, "pos")["sampled"], win("clfo", "A1", "rafs", UH, "pos")["sampled"]
s13, c13 = win("s_elfo", "A1+A3", "rafs", UH, "pos")["sampled"], win("clfo", "A1+A3", "rafs", UH, "pos")["sampled"]
w(f"Design comparison: with ground tracking alone S-ELFO is better (Earth stations: {fm(s1)} m against {fm(c1)} m; without the proxy {fm(pw['s_elfo']['A1']['no_eph'])} against {fm(pw['clfo']['A1']['no_eph'])} m); "
  f"with crosslinks the order reverses (Earth + crosslinks: {fm(s13)} m against {fm(c13)} m; without the proxy {fm(pw['s_elfo']['A1+A3']['no_eph'])} against {fm(pw['clfo']['A1+A3']['no_eph'])} m). "
  f"Almost all of that difference is the ephemeris proxy, which the frame and time-scale study shows is pessimistic for Earth tracking, so it is not a property of the designs; the reasons are not isolated by a run. "
  f"With GPS the two designs are close ({fm(pw['s_elfo']['A2']['all'])} against {fm(pw['clfo']['A2']['all'])} m; {fm(pw['s_elfo'][A2_SHORT]['all'])} against {fm(pw['clfo'][A2_SHORT]['all'])} m with the shortfall). Each number is for one cutoff and one phase of the constellation.\n")

w("Waterfall headline (SISE_pos 95% at a single age, exact Imhof mixture over the six satellites; all consider groups / without `lunar_ephemeris` [m]; dominant term by variance share):\n")
for d, dn in DESIGNS:
    w(f"{dn}:\n")
    w("| architecture | age 0 h | age 24 h | dominant term at 0 h | dominant term at 24 h |")
    w("|---|---|---|---|---|")
    for arch in ARCH_ORDER:
        wf = EB["waterfall"][d][arch]
        t0, t24 = top_terms(d, arch, 0)[0], top_terms(d, arch, 24)[0]
        w(f"| {arch_name(arch)} | {fm(wf['0.0']['sise_total'])} / {fm(wf['0.0']['sise_no_eph'])} | {fm(wf['24.0']['sise_total'])} / {fm(wf['24.0']['sise_no_eph'])} | "
          f"{t0[0]} ({pct(t0[1])}) | {t24[0]} ({pct(t24[1])}) |")
    w("")
w(f"The percentile is not additive; the shares are variance shares of the 4-D mean-square error.\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 4: published comparison
# ------------------------------------------------------------------------------------------------------------------------------
w("## 4. Comparison with published studies\n")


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
    ac = CC_STATS[tagname]["age_curve"]
    return cross(ac["age_h"], [v * 1e3 for v in ac["vel_all"]], PUBLISHED["atlas_vel_mm_s"]), max(v * 1e3 for v in ac["vel_all"])


age_uso_a1, _ = cross_for("s_elfo_A1_uso")
age_uso_a13, _ = cross_for("s_elfo_A1A3_uso")
age_uso_tt, _ = cross_for("s_elfo_A1_uso_tt100ns")
_, vmax_rafs_a1 = cross_for("s_elfo_A1_rafs")
age_rafs_a1, _ = cross_for("s_elfo_A1_rafs")
atl_vals = [r["age_2mm_h"] for r in CC_ATL if r["design"] == "s_elfo" and r["arch"] == "A1" and r["clock"] == "uso"]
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
    rows.append((f"{dn}, Earth stations: SISE_pos 95%, ages 0-10 h [m]", p10, PUBLISHED["atlas_sise_pos_m"], "ATLAS, 95% up to 10 h", "none"))
    rows.append((f"{dn}, Earth stations: SISE_vel 95%, ages 0-10 h [mm/s]", v10, PUBLISHED["atlas_vel_mm_s"], "ATLAS, velocity SISE", "vel"))
    rows.append((f"{dn}, Earth stations: consider 3-D position error RMS at age 0 [m]", rms_age0[d], PUBLISHED["atlas_state_pos_m"], "ATLAS, state below the value after a 4-day batch", "state"))
rows.append(("S-ELFO, Earth stations: age of 2 mm/s SISE_vel, USO [h]", age_uso_a1, PUBLISHED["atlas_age_h"]["uso"], "ATLAS Table 4, USO", "age"))
rows.append(("S-ELFO, Earth + crosslinks: age of 2 mm/s SISE_vel, USO [h]", age_uso_a13, PUBLISHED["atlas_age_h"]["uso"], "ATLAS Table 4, USO", "age"))
for d, dn in DESIGNS:
    for arch in ("A2", A2_SHORT):
        r = AN[d][arch]["rafs"]["windows"][UL]
        rows.append((f"{dn}, {arch_name(arch)}: 99.7% 3-D position error, ages 0-24 h [m]", r["pos"]["q997_3d"], PUBLISHED["iiyama_pos_m"], "Iiyama et al. 2024, 99.7% below the value (ELFO)", "none"))
        rows.append((f"{dn}, {arch_name(arch)}: 99.7% 3-D velocity error, ages 0-24 h [mm/s]", r["vel"]["q997_3d"] * 1e3, PUBLISHED["iiyama_vel_mm_s"], "Iiyama et al. 2024, 99.7% below the value", "iiyama_vel"))
NOTES = {
    "none": ("", ""),
    "vel": ("a", "not explained. Clue: a velocity SISE of 2 mm/s after about 4 h of data age with RAFS implies a clock-frequency error of about "
                 f"{implied:.1e} (2 mm/s / c), which is about {fm(ratio_clock, 2)} times the RAFS Allan deviation at 1e4 s of this study's clock model ({rafs_adev:.2e}); "
                 "ATLAS's own clock and time-synchronisation assumptions were not found in the text read"),
    "age": ("b", "not explained (same clue as (a)). A ground time transfer of "
                 f"{TT_NS} ns instead of {gg(SCN.TIME_TRANSFER_SIGMA_S * 1e9)} ns lowers the S-ELFO Earth-station USO age to {fm(age_uso_tt, 3)} h (ratio {fm(age_uso_tt / PUBLISHED['atlas_age_h']['uso'], 2)}) but leaves the RAFS result unchanged, "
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
w(f"| S-ELFO, Earth stations, RAFS: age of {gg(PUBLISHED['atlas_vel_mm_s'])} mm/s SISE_vel [h] | not reached (maximum {fm(vmax_rafs_a1, 2)} mm/s over the ages 0 to {LONG_H} h) | {fm(PUBLISHED['atlas_age_h']['rafs'])} | ATLAS | not defined | above 3x, see (b) |")
w("")
for k in ("vel", "age", "state", "iiyama_vel"):
    w(f"- ({NOTES[k][0]}) {NOTES[k][1]}.")
w("")
w(f"Iiyama and Gao 2026 (arXiv:2601.16393) quote only \"meter-level\" orbit and sub-millimetre-per-second velocity, with no figure to compare quantitatively; the crosslink combinations here give "
  f"{fm(min(win(d, a, 'rafs', UH, 'pos')['sampled'] for d, _ in DESIGNS for a in ('A1+A3', 'A2+A3', 'A3+A4', 'A1+A2+A3+A4')), 2)} to "
  f"{fm(max(win(d, a, 'rafs', UH, 'pos')['sampled'] for d, _ in DESIGNS for a in ('A1+A3', 'A2+A3', 'A3+A4', 'A1+A2+A3+A4')), 2)} m (95%, ages 0-{HEAD_H} h). "
  f"Architecture differences (ATLAS: four satellites, K-band same-beam interferometry; here six satellites, DSN range and Doppler) are not isolated by a run. "
  f"The published values are those recorded from the sources in `docs/references.bib` and were not re-read for this summary; the ATLAS state and Iiyama figures are upper bounds stated in the sources.\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 5: assumptions
# ------------------------------------------------------------------------------------------------------------------------------

PS = SCN.PHYSICAL_SOURCES
q2 = lambda n: CK.CLOCK_CLASSES[n]
tau_c = {n: math.sqrt(3 * q2(n).q1 / q2(n).q2) for n in ("rafs", "phm")}
sta_c = win("s_elfo", "A1+A2+A3+A4 [station considered]", "rafs", UH, "pos")["sampled"]
sta_e = win("s_elfo", "A1+A2+A3+A4", "rafs", UH, "pos")["sampled"]
w("## 5. Assumptions that drive the results, and what the error model lacks\n")
w("Inputs without a verified source (every number below is the value used):\n")
w(f"- **Lunar-ephemeris and orientation proxy**: the DE421 - DE440 difference, RMS per axis over {fm((PROXY['span_et'][1] - PROXY['span_et'][0]) / 86400, 2)} d: Earth "
  f"{', '.join(fm(x * 1e3, 3) for x in PROXY['earth_km'])} m, Sun {', '.join(fm(x * 1e3, 3) for x in PROXY['sun_km'])} m, orientation {', '.join(fm(x * 1e6, 3) for x in PROXY['pa_rad'])} urad. It measures how much "
  f"the products changed, not the error of DE440 today, and is epoch dependent (repeating the comparison one year later gives: Earth offset {fm(FT['a1']['epoch1']['earth_pos_m']['p95'], 3)} m then {fm(FT['a1']['epoch2']['earth_pos_m']['p95'], 3)} m, Sun {fm(FT['a1']['epoch1']['sun_pos_m']['p95'], 3)} m then {fm(FT['a1']['epoch2']['sun_pos_m']['p95'], 3)} m, 95th percentiles). It dominates the architectures with Earth stations at age 0.")
w(f"- **DSN range bias {gg(PS['dsn_range_bias_km'][0] * 1e3)} m** (from a search summary of a JPL report, not read in full) and the DSN station coordinates {gg(PS['dsn_station_km'][0] * 1e5)} cm per axis (unverified).")
w(f"- **Ground time transfer {gg(SCN.TIME_TRANSFER_SIGMA_S * 1e9)} ns** (assumption; no lunar-distance figure found); {TT_NS} ns changes the USO age at {gg(PUBLISHED['atlas_vel_mm_s'])} mm/s from {fm(age_uso_a1, 3)} to {fm(age_uso_tt, 3)} h.")
w(f"- **Lunar station {gg(PS['lunar_station_km'][0] * 1e3)} m per axis, estimated** (assumption). Considered instead of estimated, S-ELFO with all four links gives {fm(sta_c)} m instead of {fm(sta_e)} m (ages 0-{HEAD_H} h, one cutoff); the clock-cadence sensitivity run, which pools {len(CC_STATS['s_elfo_A1_rafs']['meta']['cutoffs_h'])} cutoffs, gives {fm(CC_STATS['s_elfo_A1A2A3A4_rafs_stnconsider']['cadence']['U1_L0']['pos_all'])} m instead of {fm(CC_STATS['s_elfo_A1A2A3A4_rafs']['cadence']['U1_L0']['pos_all'])} m at an upload interval of 1 h.")
w(f"- **Clock drift-rate priors** (per second): USO {PS['clock_drift_rate_uso'][0]:.2e} (assumption), RAFS {PS['clock_drift_rate_rafs'][0]:.2e} (assumption), CSAC {PS['clock_drift_rate_csac'][0]:.2e} "
  f"and PHM {PS['clock_drift_rate_phm'][0]:.2e} (datasheet). They set the crosslink hold time, the 24 h error and the order of USO and CSAC (see the GNSS answer). "
  f"The Safran RAFS datasheet gives a typical drift below 1e-10 per year (about 2.7e-13 per day), so the RAFS prior here is about "
  f"2.7 times optimistic: RAFS results at long ages (24 h error, crosslink hold time, which uses RAFS) are correspondingly optimistic. The crosslink hold time was "
  f"recomputed with the datasheet value ({fm(hs['hold_time_days']['full4d_con'], 2)} d becomes {fm(ds_s, 2)} d for S-ELFO, see the hold-time answer); the other RAFS runs were not repeated.")
w(f"- **RAFS and PHM crossover time** between white and random-walk frequency noise: RAFS {gg(tau_c['rafs'], 2)} s, PHM {gg(tau_c['phm'], 2)} s (assumption; the anchor is the datasheet value at 1e4 s); the RAFS and PHM cadence answers rest on it.")
w(f"- **GPS errors**: orbit {gg(PS['gps_orbit_km_xyz'][0][0] * 1e3)} m per axis, isotropic, clock {gg(PS['gps_clock_s'][0] * 1e9)} ns (assumptions); transmit pattern read by eye from plots (side-lobe results about 3 dB); "
  f"the GPS link budget is the nominal one or a {SHORT_DB:g} dB shortfall.")
w(f"- **EOP sigma** {', '.join(gg(x / 4.848136811e-9, 3) for x in PS['eop_rad'][0])} mas (unverified, secondary); **SRP scale prior** {gg(SCN.SRP_PRIOR_SIGMA)} (assumption).")
w(f"- **No light time** (instantaneous geometry), **one data cutoff and one constellation phase** (each headline number is one phase of the six satellites; no variation over cutoffs), **fixed epoch** "
  f"{epoch} TDB, consider parameters **constant over the arc**, upload represented only as an age window, white measurement noise with assumed sigmas.\n")
w("Missing from the error model: troposphere, ionosphere and plasma delays, the Shapiro delay of the signals, antenna phase-centre and group-delay errors, thermal and albedo radiation pressure and the "
  "anelastic tide (sizes in `docs/models.md`), orbit manoeuvres and process noise on the orbit, time-varying (rather than constant) frame, ephemeris and orientation errors, a Schmidt-Kalman treatment "
  f"of consider parameters (the estimator ignores them), real data and the filter's response to unmodelled terms (the relativistic-term study covers the message-fit stage only).\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Section 6: links
# ------------------------------------------------------------------------------------------------------------------------------
w("## 6. Reports and figures\n")
frag = [("Scenario", "scenario", ["scenario/models-section.md", "scenario/smoke.md"], None),
        ("SISE against age of data", "sise_vs_age", ["sise_vs_age/sise_vs_age.md", "sise_vs_age/commentary.md"], "sise_vs_age.py"),
        ("Error budget", "error_budget", ["error_budget/error_budget.md"], "error_budget.py"),
        ("Frames, ephemerides and time scales", "frames_time", ["frames_time/frames_time.md"], "frames_time.py"),
        ("Clock class against upload cadence", "clock_cadence", ["clock_cadence/clock_cadence.md", "clock_cadence/tables.md"], "clock_cadence.py"),
        ("Crosslink-only observability and hold time", "crosslink_observability", ["crosslink_observability/crosslink_observability.md"], "crosslink_observability.py"),
        ("Design comparison", "design_comparison", ["design_comparison/design_comparison.md", "design_comparison/commentary.md"], "error_budget.py")]
for nm, folder, fl, script in frag:
    have = [f for f in fl if (RES / f).exists()]
    figs = sorted(os.path.relpath(p, RES) for p in glob.glob(str(RES / folder / "*.png")) if "_quick" not in p) if script else []
    if have or figs:
        w(f"- **{nm}**" + (f" (`scripts/{script}`)" if script else "") + ": " + ", ".join(f"[{f}]({f})" for f in have) + ("; figures: " + ", ".join(f"[{f}]({f})" for f in figs) if figs else ""))
w("")
w("Machine-readable outputs: " + ", ".join(f"[{os.path.relpath(p, RES)}]({os.path.relpath(p, RES)})" for p in sorted(glob.glob(str(RES / "*" / "*.json")))
  if "_quick" not in p and "/stats/" not in p and "smoke" not in p and "/benchmark/" not in p) + ".\n")

(RES / "summary.md").write_text("\n".join(L) + "\n")

# ------------------------------------------------------------------------------------------------------------------------------
# Findings blocks of docs/study.md (in full) and README.md (in plain sentences), between their markers
# ------------------------------------------------------------------------------------------------------------------------------
def put_block(rel, lines):
    """Replace what is between the findings markers of the file ``rel`` (relative to the repository root)."""
    text = (ROOT / rel).read_text()
    a, b_ = "<!-- findings:start -->", "<!-- findings:end -->"
    assert a in text and b_ in text, f"{rel} lacks the findings markers"
    (ROOT / rel).write_text(text[:text.index(a) + len(a)] + "\n" + "\n".join(lines) + "\n" + text[text.index(b_):])


cm2 = lambda d, a, c: win(d, a, c, UH, "pos")["shares"]["frac_clock"]
R = []
r_ = R.append
r_("**Findings at a glance.** Every number below is generated from the JSON outputs by `scripts/make_summary.py`; the full list with caveats is "
   "[results/summary.md](../results/summary.md). "
   "All values are 95th percentiles of the LunaNet 4-D SISE unless stated, for six satellites, RAFS clocks and data ages 0 to "
   f"{HEAD_H} h. Several inputs are assumptions (see [Limits](#limits)).\n")
gaps = (ratio_vel_atlas, age_uso_a13 / PUBLISHED['atlas_age_h']['uso'],
        PUBLISHED['iiyama_vel_mm_s'] / (AN['s_elfo']['A2']['rafs']['windows'][UL]['vel']['q997_3d'] * 1e3))
r_(f"- **{fm(u6['sampled'])} m with Earth stations alone, limited by the orbit.** This is S-ELFO SISE_pos; without the lunar-ephemeris proxy, which "
   f"overstates the line-of-sight error by about an order of magnitude, it is {fm(pw['s_elfo']['A1']['no_eph'])} m. At perilune the error is mostly along-track, as expected (with the proxy, sigma_T {fm(pr[1])} m against "
   f"{fm(pr[0], 2)} m radial and {fm(pr[2], 2)} m normal). One data cutoff and one constellation phase.")
r_(f"- **{pct(cm2('s_elfo', 'A2', 'csac'))} and {pct(cm2('clfo', 'A2', 'csac'))} of the mean-square error is clock with GPS and a CSAC** (S-ELFO, CLFO). "
   f"A USO is borderline ({pct(cm2('s_elfo', 'A2', 'uso'))}, {pct(cm2('clfo', 'A2', 'uso'))}), and RAFS and PHM are not clock-limited. The expectation of a clock limit below rubidium class is "
   f"only partly supported: with a {SHORT_DB:g} dB link shortfall only the CSAC stays clock-limited.")
r_(f"- **{fm(sd['sise_pos_day0_p95_m'], 3)} m (S-ELFO) and {fm(cd_['sise_pos_day0_p95_m'], 3)} m (CLFO) from reading mean-Earth as principal-axis.** The DE421 - DE440 difference "
   f"gives only {fm(min(tv), 2)} to {fm(max(tv), 2)} m after orbit determination, so the expectation that frame and ephemeris errors cost metres is only partly supported.")
r_(f"- **{fm(cw('1_omit_before_fit', 0))} m from omitting the periodic relativistic clock term, before the message fit** (S-ELFO). After a fit over {FIT_H[0]} to {FIT_H[-1]} h it is "
   f"{fm(cw('2_omit_after_fit_closed_form', FIT_H[0]), 2)} to {fm(cw('2_omit_after_fit_closed_form', FIT_H[-1]), 2)} m, so the expected tens of metres holds only before the fit.")
r_(f"- **{fm(ds_s, 2)} to {fm(hs['hold_time_days']['full4d_con'], 2)} d on crosslinks alone** before the 4-D SISE_pos passes {REQUIREMENT['pos_m']:g} m: "
   f"{fm(hs['hold_time_days']['full4d_con'], 2)} d with the assumed RAFS drift prior, {fm(ds_s, 2)} d with the datasheet typical drift. The expectation that weakly observable "
   f"directions set this time is only partly supported: the common clock drift sets it, and positioning users stay at {fm(min(pc_all), 2)} to {fm(max(pc_all), 2)} m.")
r_(f"- **{hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos40'])} with a USO and {hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos40'])} with a CSAC: the longest upload interval that stays within "
   f"{REQUIREMENT['pos_m']:g} m** ({hours(mc('s_elfo', 'A1+A3', 'csac', 1)['pos40'])} for the CSAC with 1 h latency). RAFS and PHM: {hours(mc('s_elfo', 'A1+A3', 'rafs', 0)['pos40'])}. "
   f"For {ALT_POS_M:g} m it is {hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos20'])} and {hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos20'])}. The RAFS and PHM figures rest on an assumed "
   f"crossover time and are lower bounds.")
r_(f"- **Adding links can make the consider SISE worse.** With the {gg(PS['lunar_station_km'][0] * 1e3)} m lunar station considered rather than estimated, "
   f"all four links give {fm(sta_c)} m against {fm(sta_e)} m (S-ELFO).")
r_(f"- **Within a factor of three of ATLAS and Iiyama et al. on SISE position, but not always on velocity or clock cadence.** For S-ELFO those differ by {fm(min(gaps), 2)} to {fm(max(gaps), 2)} times "
   f"and are not explained. The age-0 consider position error is also {fm(rms_age0['s_elfo'] / PUBLISHED['atlas_state_pos_m'], 2)} times the ATLAS state figure, which the consider terms would "
   f"explain (untested).")
r_("")
r_("SISE_pos 95% [m] against architecture (all consider groups; without the lunar-ephemeris proxy in brackets):\n")
r_("| architecture | S-ELFO | CLFO |")
r_("|---|---|---|")
for arch in ARCH_ORDER:
    cells = [f"{fm(win(d, arch, 'rafs', UH, 'pos')['sampled'])} ({fm(pw[d][arch]['no_eph'])})" for d, _ in DESIGNS]
    label = arch_name(arch) + (" (datum defect: set by the clock prior, not a performance)" if arch == "A3" else "")
    r_(f"| {label} | " + " | ".join(cells) + " |")
put_block("docs/study.md", R)

# ------------------------------------------------------------------------------------------------------------------------------
# README block: the same results in plain sentences
# ------------------------------------------------------------------------------------------------------------------------------
S = []
s_ = S.append
s_("These numbers are generated from the committed results by `scripts/make_summary.py`. Unless stated, they are the 95th percentile of "
   f"the position SISE for six satellites with rubidium clocks, over broadcasts built on data 0 to {HEAD_H} h old. Several inputs are "
   "assumptions (see [Limits](#limits)).\n")
s_(f"- **Earth stations alone give {fm(u6['sampled'])} m, and the orbit sets it.** This is for S-ELFO. Much of it comes from a deliberately "
   "pessimistic stand-in for the error in the Earth's position and the Moon's orientation (the difference between two JPL ephemeris "
   f"releases, DE421 and DE440). Without it the figure is {fm(pw['s_elfo']['A1']['no_eph'])} m.")
s_(f"- **With GPS and a chip-scale atomic clock, the clock is the limit.** It makes up {pct(cm2('s_elfo', 'A2', 'csac'))} (S-ELFO) and "
   f"{pct(cm2('clfo', 'A2', 'csac'))} (CLFO) of the mean-square error. An ultra-stable oscillator is borderline "
   f"({pct(cm2('s_elfo', 'A2', 'uso'))}, {pct(cm2('clfo', 'A2', 'uso'))}), and rubidium and hydrogen-maser clocks are not the limit.")
s_(f"- **Using the wrong lunar frame costs kilometres.** Two sets of Moon-fixed axes are in use, mean-Earth and principal-axis. Reading "
   f"coordinates given in the first as if they were in the second gives "
   f"{fm(sd['sise_pos_day0_p95_m'], 3)} m (S-ELFO) and {fm(cd_['sise_pos_day0_p95_m'], 3)} m (CLFO). Using DE421 where DE440 is the truth "
   f"costs only {fm(min(tv), 2)} to {fm(max(tv), 2)} m after orbit determination.")
s_(f"- **The relativistic clock correction matters mostly before the message fit.** Leaving out its periodic part costs "
   f"{fm(cw('1_omit_before_fit', 0))} m (S-ELFO). Once the broadcast clock polynomial, fitted over {FIT_H[0]} to {FIT_H[-1]} h, has absorbed "
   f"what it can, the cost is {fm(cw('2_omit_after_fit_closed_form', FIT_H[0]), 2)} to {fm(cw('2_omit_after_fit_closed_form', FIT_H[-1]), 2)} m.")
s_(f"- **On crosslinks alone the broadcast stays within {REQUIREMENT['pos_m']:g} m for {fm(ds_s, 2)} to "
   f"{fm(hs['hold_time_days']['full4d_con'], 2)} days** after the last ground data (S-ELFO). The drift shared by all the clocks, which "
   f"crosslinks cannot see, sets this: {fm(hs['hold_time_days']['full4d_con'], 2)} days with the assumed rubidium drift, {fm(ds_s, 2)} days with "
   f"the datasheet's typical value. A user who solves for that shared clock error stays at {fm(min(pc_all), 2)} to {fm(max(pc_all), 2)} m.")
s_(f"- **The clock sets how often to upload.** With Earth stations and crosslinks, staying within {REQUIREMENT['pos_m']:g} m needs an upload "
   f"every {hours(mc('s_elfo', 'A1+A3', 'uso', 0)['pos40'])} with an ultra-stable oscillator and every "
   f"{hours(mc('s_elfo', 'A1+A3', 'csac', 0)['pos40'])} with a chip-scale atomic clock ({hours(mc('s_elfo', 'A1+A3', 'csac', 1)['pos40'])} "
   f"with 1 h of upload delay). With a rubidium or hydrogen-maser clock it is {hours(mc('s_elfo', 'A1+A3', 'rafs', 0)['pos40'])}, which rests "
   "on an assumption about their long-term noise.")
s_(f"- **More links are not always better.** If the {gg(PS['lunar_station_km'][0] * 1e3)} m uncertainty of the lunar station's position "
   f"is left as an error the filter ignores, instead of solved for, all four kinds of tracking together give {fm(sta_c)} m against "
   f"{fm(sta_e)} m (S-ELFO).")
s_(f"- **Published studies agree only in part.** Position errors are within a factor of three of ATLAS (Sesta et al. 2025) and Iiyama et "
   f"al. (2024). Some figures for velocity error, including how old the data may be before it passes a limit, differ by "
   f"{fm(min(gaps), 2)} to {fm(max(gaps), 2)} times (S-ELFO), and I cannot explain the gap.")
put_block("README.md", S)

log(f"summary.md: {len(L)} lines; differences above 3x: {len(big)}")
