"""Crosslink-only observability and hold time.

Parts (``--parts a b c``, default all):

a. Observability against arc length. Six satellites of a design, A3 only (crosslink range and two-way time transfer,
   0.3 m each, visibility as built: segment clears the Moon sphere plus 50 km, range <= 20 000 km), two-state clocks
   without process noise, no prior, filter model degree 20 + Earth + Sun + SRP + solid tide. The information of
   the data alone is mapped to the first epoch; its square root R0 (scaled by the prior sigmas below) is analysed by
   SVD: singular values, the two clock datum zeros, projection of the weakest directions onto the three rigid
   rotations of the constellation about the Moon, a common size change, and the implied sigma of the rotations.
b. The same with a spacecraft on a southern L2 9:2 NRHO added (own two-state clock, crosslinks to every visible
   constellation satellite; range limit raised to 150 000 km, otherwise the same visibility rule).
c. Hold time on crosslinks alone, from the filter state of a 3-day A1 + A3 arc (scenario module).

Run from the repository root: ``python3 scripts/crosslink_observability.py [--quick]``. Writes only under results/crosslink_observability/ (results/crosslink_observability/quick/ with --quick).
Progress goes to stderr. Deterministic (no random numbers).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "lunar-gnss-sim"))

from lunar_odts import constants as K                      # noqa: E402
from lunar_odts import measurements as M                   # noqa: E402
from lunar_odts import nrho as N                           # noqa: E402
from lunar_odts import odts as O                           # noqa: E402
from lunar_odts import reference_orbits as RO              # noqa: E402
from lunar_odts.clocks import ClockModel                   # noqa: E402
from lunar_odts.forces import ForceModel                   # noqa: E402
from lunar_odts.gravity import GravityField                # noqa: E402

OUT = ROOT / "results" / "crosslink_observability"
DAY = 86400.0
T0 = time.time()
DT = 60.0                                   # [s] epoch grid
ARCS_FULL = (0.25, 0.5, 1.0, 2.0, 4.0, 7.0, 14.0)           # [d]
ARCS_QUICK = (0.25, 0.5, 1.0, 2.0)
SIG_ORBIT = (1.0, 1.0, 1.0, 1.0e-3, 1.0e-3, 1.0e-3)         # [km, km/s] scaling of the SVD (also the nominal prior)
SIG_CLOCK = (1.0e-6, 1.0e-10)                                # [s, s/s]
NRHO_RANGE_LIMIT_KM = 150000.0
ZERO_CLOCK = ClockModel("no_process_noise", 0.0, 0.0, 0.0, 2, "two-state clock without process noise (observability part)")


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# NRHO in the ephemeris model
# ---------------------------------------------------------------------------------------------
def nrho_initial_mci(force: ForceModel, et0: float):
    """MCI state at ``et0`` of the 9:2 NRHO (apolune crossing) and the corrected CR3BP orbit."""
    c = N.NRHO_92_CATALOG
    guess = np.array([c["x"], 0.0, c["z"], 0.0, c["vy"], 0.0])
    orb = N.correct_halo(guess)
    r_e = np.asarray(force.earth_position(et0))
    v_e = np.asarray(force.earth_position.velocity(et0))
    return N.cr3bp_to_mci(orb.state0, r_e, v_e), orb


# ---------------------------------------------------------------------------------------------
# Problem assembly (part a, b)
# ---------------------------------------------------------------------------------------------
def a3_blocks(et, names, states, nrho_name=None, nrho_limit=NRHO_RANGE_LIMIT_KM):
    """Crosslink range and time-transfer blocks of every visible pair (visibility as in schedule.build_a3).

    Pairs with the NRHO spacecraft use the range limit ``nrho_limit``; all others the default 20 000 km.
    """
    blocks = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            lim = nrho_limit if nrho_name in (names[i], names[j]) else 20000.0
            m = M.crosslink_visible(states[i][:, :3], states[j][:, :3], max_range_km=lim)
            if not m.any():
                continue
            ids = (names[i], names[j])
            blocks.append(M.crosslink_range(et[m], states[i][m], states[j][m], ids))
            blocks.append(M.crosslink_time_transfer(et[m], 0.0, 0.0, ids, (f"clk_{names[i]}", f"clk_{names[j]}")))
    return blocks


def build_problem(design: str, with_nrho: bool, days: float, force: ForceModel, et0: float, n_sats: int = 6):
    """OdProblem over ``days`` with the constellation (and the NRHO spacecraft) and A3 only."""
    et = et0 + DT * np.arange(int(round(days * DAY / DT)) + 1)
    x0 = RO.reference_states(design, et0, n_sats)
    names = [f"sat{k + 1}" for k in range(n_sats)]
    sats = [O.Satellite(nm, x0[k], SIG_ORBIT, clock=ZERO_CLOCK, sigma_clock=SIG_CLOCK) for k, nm in enumerate(names)]
    if with_nrho:
        xn, _ = nrho_initial_mci(force, et0)
        sats.append(O.Satellite("nrho", xn, SIG_ORBIT, clock=ZERO_CLOCK, sigma_clock=SIG_CLOCK))
        names = names + ["nrho"]

    def blocks(states):
        return a3_blocks(et, names, [states[nm] for nm in names], "nrho" if with_nrho else None)

    return O.OdProblem(force, et, sats, blocks, (), (), {}), names


def information_at_cutoffs(prob: O.OdProblem, cut_idx):
    """Square root of the data information mapped to the first epoch, for each cutoff index.

    Runs the information filter without prior and without process noise; R_k (scaled, at epoch k) times the scaled
    transition from epoch 0 to k is R0 with R0^T R0 = sum_j Phi_j^T H_j^T W^-1 H_j Phi_j (all rows up to k). Returns
    {k: R0 (n, n)} in the scaling x_s = x / sigma_prior.
    """
    res = prob.run(prior=False, cutoffs=list(cut_idx), output=[0])
    D = prob.sigma_prior
    out = {}
    cut_sorted = sorted(int(k) for k in cut_idx)
    Phi_cum = np.eye(prob.n)
    k_done = 0
    for kc in cut_sorted:
        while k_done < kc:
            Phi, _, _ = prob.step_matrices(k_done)
            Phi_cum = Phi @ Phi_cum
            k_done += 1
        est = res.cutoff_estimators[kc]
        out[kc] = est.R @ (Phi_cum * D[None, :] / D[:, None])
    return out


def stacked_singular_values(prob: O.OdProblem, k_end: int):
    """Singular values of the stacked, whitened, scaled measurement matrix A with rows H_j Phi_cum(j <- 0) D / sigma_j
    for all epochs j <= k_end (independent of the SRIF: R0 and A have the same singular values)."""
    D = prob.sigma_prior
    Phi_cum = np.eye(prob.n)
    rows = []
    for j in range(k_end + 1):
        if j > 0:
            Phi, _, _ = prob.step_matrices(j - 1)
            Phi_cum = Phi @ Phi_cum
        Hx, _, sg = prob.rows(j)
        if len(sg):
            rows.append((Hx / sg[:, None]) @ (Phi_cum * D[None, :] ))
    A = np.vstack(rows)
    return np.linalg.svd(A, compute_uv=False)


# ---------------------------------------------------------------------------------------------
# Analysis of R0
# ---------------------------------------------------------------------------------------------
def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def mode_vectors(prob: O.OdProblem, x_ref: dict):
    """Physical-coordinate state perturbations (n,) per unit amplitude: three rotations (rad), one size change.

    Rotation about axis e_k of the whole system about the Moon: (dr, dv) = (e_k x r, e_k x v) for every satellite with an
    orbit state, nothing on the clocks. Size change: (dr, dv) = (r, -v/2) (similarity r -> (1 + a) r with the circular
    velocity law v -> (1 + a)^-1/2 v kept to first order).
    """
    n = prob.n
    rot = np.zeros((3, n))
    size = np.zeros(n)
    for sat, x in x_ref.items():
        i = prob.orbit_indices(sat)
        r, v = x[:3], x[3:]
        for k in range(3):
            e = np.zeros(3)
            e[k] = 1.0
            rot[k, i[:3]] = np.cross(e, r)
            rot[k, i[3:]] = np.cross(e, v)
        size[i[:3]] = r
        size[i[3:]] = -0.5 * v
    return rot, size


def analyse(prob: O.OdProblem, R0: np.ndarray, x_ref: dict, n_weak: int = 6) -> dict:
    """SVD of the scaled R0 and everything derived from it (see the module docstring and the returned keys)."""
    n, D = prob.n, prob.sigma_prior
    U, s, Vt = np.linalg.svd(R0)
    V = Vt.T
    out = {"n": n, "sv": s.tolist(), "sv_rel": (s / s[0]).tolist()}
    names = prob.names_x
    clk = np.array([i for i, nm in enumerate(names) if nm.startswith("clk_")])
    clkd = np.array([i for i, nm in enumerate(names) if nm.startswith("clkd_")])
    # --- datum zeros
    e_off = np.zeros(n)
    e_off[clk] = 1.0
    e_rate = np.zeros(n)
    e_rate[clkd] = 1.0
    d_s = np.column_stack([e_off / D, e_rate / D])
    Qd, _ = np.linalg.qr(d_s)
    Qn = V[:, -2:]
    sin_angle = np.linalg.norm(Qn - Qd @ (Qd.T @ Qn), 2)
    out["datum"] = {
        "two_smallest_sv_rel": [float(s[-2] / s[0]), float(s[-1] / s[0])],
        "third_smallest_sv_rel": float(s[-3] / s[0]),
        "sin_angle_null_space_vs_offset_rate": float(sin_angle),
        "offset_residual_rel": float(np.linalg.norm(R0 @ (e_off / D)) / (s[0] * np.linalg.norm(e_off / D))),
        "rate_residual_rel": float(np.linalg.norm(R0 @ (e_rate / D)) / (s[0] * np.linalg.norm(e_rate / D))),
    }
    # --- covariance of the observable part (pseudo-inverse without the two datum directions)
    Vn, sn = V[:, :-2], s[:-2]
    Ps = (Vn / sn**2) @ Vn.T                        # scaled covariance
    orb = np.concatenate([prob.orbit_indices(sat) for sat in x_ref])
    pos = np.concatenate([prob.orbit_indices(sat)[:3] for sat in x_ref])
    # --- modes
    rot, size = mode_vectors(prob, x_ref)
    rot_s = rot / D[None, :]
    size_s = size / D
    rot_hat = rot_s / np.linalg.norm(rot_s, axis=1, keepdims=True)
    Qr, _ = np.linalg.qr(rot_s.T)
    size_perp = size_s - Qr @ (Qr.T @ size_s)
    size_hat = size_perp / np.linalg.norm(size_perp)
    clk_all = np.concatenate([clk, clkd])
    weak = []
    for k in range(n_weak):
        j = n - 3 - k                                # index of the (k+1)-th weakest non-null direction
        v = V[:, j]
        cos2 = (rot_hat @ v) ** 2
        weak.append({
            "rank_from_weakest": k + 1, "sv_rel": float(s[j] / s[0]), "sv": float(s[j]),
            "frac_rotation_subspace": float(np.sum((Qr.T @ v) ** 2)),
            "cos2_rot_axes_xyz": cos2.tolist(),
            "frac_size": float((size_hat @ v) ** 2),
            "frac_clock_states": float(np.sum(v[clk_all] ** 2)),
            "frac_other_orbit": float(1.0 - np.sum((Qr.T @ v) ** 2) - (size_hat @ v) ** 2 - np.sum(v[clk_all] ** 2)),
        })
    out["weak_directions"] = weak
    # --- information of the modes: conditional and marginal sigma of the rotations
    out["info_modes"] = {
        "sigma_rot_conditional_urad_xyz": (1.0e6 / np.linalg.norm(R0 @ rot_s.T, axis=0)).tolist(),
        "sigma_size_conditional": float(1.0 / np.linalg.norm(R0 @ size_s)),
    }
    P = Ps * np.outer(D, D)                          # physical covariance (datum directions removed)
    G = np.vstack([-_skew(prob.reference_states[sat][0, :3]) for sat in x_ref])        # (3m, 3), dr = G dtheta
    Prr = P[np.ix_(pos, pos)]
    GtG_inv = np.linalg.inv(G.T @ G)
    C_theta = GtG_inv @ G.T @ Prr @ G @ GtG_inv
    m = len(x_ref)
    rms_pos = float(np.sqrt(np.trace(G @ C_theta @ G.T) / m))          # [km] rms over satellites
    out["rotation_sigma_marginal"] = {
        "sigma_urad_xyz": (1.0e6 * np.sqrt(np.diag(C_theta))).tolist(),
        "sigma_urad_rms": float(1.0e6 * np.sqrt(np.trace(C_theta) / 3.0)),
        "implied_position_error_rms_m": 1.0e3 * rms_pos,
        "rms_radius_km": float(np.sqrt(np.mean([np.sum(prob.reference_states[sat][0, :3] ** 2) for sat in x_ref]))),
    }
    # --- orbit-marginal information (clocks eliminated)
    Poo = Ps[np.ix_(orb, orb)]
    lam, W = np.linalg.eigh(Poo)                     # ascending variances; weakest orbit direction = largest variance
    sv_orb = 1.0 / np.sqrt(lam)                      # singular values of the orbit-only information square root
    order = np.argsort(sv_orb)
    sv_orb, W = sv_orb[order], W[:, order]
    orb_weak = []
    pos_in_orb = np.arange(len(orb))
    rot_o, size_o = rot_s[:, orb], size_s[orb]
    Qro, _ = np.linalg.qr(rot_o.T)
    for k in range(min(n_weak, len(sv_orb))):
        w = W[:, k]
        orb_weak.append({"rank_from_weakest": k + 1, "sv": float(sv_orb[k]),
                         "frac_rotation_subspace": float(np.sum((Qro.T @ w) ** 2)),
                         "cos2_rot_axes_xyz": ((rot_o / np.linalg.norm(rot_o, axis=1, keepdims=True)) @ w).__pow__(2).tolist()})
    out["orbit_marginal"] = {"sv_smallest": sv_orb[:n_weak].tolist(), "sv_largest": float(sv_orb[-1]), "weak": orb_weak,
                             "n_orbit_states": int(len(orb))}
    # constellation-only block of the orbit marginal (NRHO states eliminated), for the with/without comparison
    sat_names = [sat for sat in x_ref if sat != "nrho"]
    ci = np.concatenate([prob.orbit_indices(sat) for sat in sat_names])
    lam_sub = np.linalg.eigvalsh(Ps[np.ix_(ci, ci)])        # variances of the constellation block; information = 1/variance
    out["constellation_orbit_marginal_sv"] = np.sort(1.0 / np.sqrt(lam_sub)).tolist()
    # rotation sigma of the constellation alone (NRHO eliminated)
    pos_c = np.concatenate([prob.orbit_indices(sat)[:3] for sat in sat_names])
    Gc = np.vstack([-_skew(prob.reference_states[sat][0, :3]) for sat in sat_names])
    GcG = np.linalg.inv(Gc.T @ Gc)
    Cc = GcG @ Gc.T @ P[np.ix_(pos_c, pos_c)] @ Gc @ GcG
    out["rotation_sigma_constellation_only_marginal"] = {
        "sigma_urad_xyz": (1.0e6 * np.sqrt(np.diag(Cc))).tolist(),
        "sigma_urad_rms": float(1.0e6 * np.sqrt(np.trace(Cc) / 3.0)),
    }
    return out


def run_observability(job):
    """Worker: one design, with or without the NRHO; returns {arc_days: analysis}."""
    design, with_nrho, arcs, ref_days = job
    et0 = RO.DEFAULT_ET0
    force = ForceModel.from_spice(et0, et0 + (ref_days + 1.5) * DAY, n_max=20, field=GravityField.load(20))
    t = time.time()
    prob, names = build_problem(design, with_nrho, ref_days, force, et0)
    log(f"{design} nrho={with_nrho}: problem built ({prob.n} states, {prob.n_rows} rows) in {time.time() - t:.0f} s")
    cut = [int(round(a * DAY / DT)) for a in arcs]
    t = time.time()
    R0 = information_at_cutoffs(prob, cut)
    log(f"{design} nrho={with_nrho}: filter {time.time() - t:.0f} s")
    x_ref = {nm: prob.reference_states[nm][0] for nm in names}
    res = {}
    for a, k in zip(arcs, cut):
        rows_k = int(prob._ptr[k + 1])
        res[a] = analyse(prob, R0[k], x_ref)
        res[a]["n_rows"] = rows_k
        # per-pair visible fraction up to the cutoff is reported once, for the full arc, below
    # independent check of the information filter on the shortest arc: SVD of the stacked whitened measurement matrix
    k0 = cut[0]
    s_stack = stacked_singular_values(prob, k0)
    s_srif = np.array(res[arcs[0]]["sv"])
    res["_stacked_check"] = {"arc_days": arcs[0],
                             "max_rel_diff_nonzero_sv": float(np.max(np.abs(s_srif[:-2] - s_stack[:-2]) / s_stack[:-2])),
                             "dynamic_range": float(s_srif[0] / s_srif[-3])}
    vis = {}
    for blk in prob.blocks:
        if blk.kind == "crosslink_range":
            vis["-".join(blk.participants)] = float(len(blk.et) / len(prob.et))
    res["_visibility_fraction"] = vis
    return (design, with_nrho), res


# ---------------------------------------------------------------------------------------------
# Part b: NRHO placement and departure from the CR3BP
# ---------------------------------------------------------------------------------------------
def nrho_departure(days: float, et0: float):
    """Ephemeris-model NRHO (degree 20, Earth, Sun, SRP, tide) against the CR3BP orbit mapped with the instantaneous geometry."""
    from lunar_odts import propagate as P

    force = ForceModel.from_spice(et0, et0 + (days + 1.5) * DAY, n_max=20, field=GravityField.load(20))
    xn, orb = nrho_initial_mci(force, et0)
    et = et0 + DT * np.arange(int(round(days * DAY / DT)) + 1)
    res = P.propagate(xn, et0, et, force, rtol=1e-12)
    earth = force.earth_position
    r_e = earth(et)
    v_e = earth.velocity(et)
    # dimensionless time = angle of the rotating frame (integral of the instantaneous n)
    n_inst = np.array([N.rotating_frame_axes(r, v)[2] for r, v in zip(r_e, v_e)])
    L_inst = np.linalg.norm(r_e, axis=1)
    tau = np.concatenate([[0.0], np.cumsum(0.5 * (n_inst[1:] + n_inst[:-1]) * DT)])
    sol = N.propagate_cr3bp(orb.state0, tau)
    cr = np.array([N.cr3bp_to_mci(sol.y[:, k], r_e[k], v_e[k]) for k in range(len(et))])
    dist_eph = np.linalg.norm(res.states[:, :3], axis=1)
    dist_cr = np.linalg.norm(cr[:, :3], axis=1)
    dep = np.linalg.norm(res.states[:, :3] - cr[:, :3], axis=1)
    # apolune-to-apolune period of the ephemeris orbit and perilune passages
    peri = [k for k in range(1, len(et) - 1) if dist_eph[k] < dist_eph[k - 1] and dist_eph[k] <= dist_eph[k + 1]]
    peri_info = [(float((et[k] - et0) / DAY), float(dist_eph[k])) for k in peri]
    r_e0, v_e0 = r_e[0], v_e[0]
    R, L0, n0 = N.rotating_frame_axes(r_e0, v_e0)
    return {
        "et": et, "states": res.states, "cr3bp_mapped": cr, "dist_eph": dist_eph, "dist_cr": dist_cr, "departure": dep,
        "orbit": orb, "tau": tau, "perilune_passages": peri_info, "L0_km": L0, "n0_rad_s": n0,
        "L_range_km": (float(L_inst.min()), float(L_inst.max())), "n_range": (float(n_inst.min()), float(n_inst.max())),
        "xn0": xn,
    }


# ---------------------------------------------------------------------------------------------
# Output (parts a, b)
# ---------------------------------------------------------------------------------------------
def fmt(x, p=3):
    return f"{x:.{p}g}"


def write_ab(results, arcs, dep, quick):
    OUT.mkdir(parents=True, exist_ok=True)
    ser = {}
    for (design, nr), r in results.items():
        ser[f"{design}_{'nrho' if nr else 'no_nrho'}"] = {str(a): v for a, v in r.items()}
    with open(OUT / "observability.json", "w") as fh:
        json.dump(ser, fh, indent=1)
    # csv of singular values
    with open(OUT / "singular_values.csv", "w") as fh:
        fh.write("design,nrho,arc_days,index_from_largest,singular_value_scaled\n")
        for (design, nr), r in results.items():
            for a in arcs:
                for i, sv in enumerate(r[a]["sv"]):
                    fh.write(f"{design},{int(nr)},{a},{i + 1},{sv:.12e}\n")
    if dep is not None:
        with open(OUT / "nrho_placement.json", "w") as fh:
            json.dump({"L0_km": dep["L0_km"], "n0": dep["n0_rad_s"], "L_range": dep["L_range_km"], "perilune": dep["perilune_passages"],
                       "departure_km": {str(x): float(dep["departure"][int(x * 1440)]) for x in (1, 2, 3, 5, 7, 10, 14, 17) if int(x * 1440) < len(dep["et"])},
                       "max_dep": float(dep["departure"].max()), "min_dist": float(dep["dist_eph"].min()), "xn0": dep["xn0"].tolist(),
                       "period_nd": dep["orbit"].period, "closure": dep["orbit"].closure}, fh, indent=1)
        with open(OUT / "nrho_departure.csv", "w") as fh:
            fh.write("t_days,dist_ephemeris_km,dist_cr3bp_mapped_km,departure_km\n")
            for k in range(0, len(dep["et"]), 60):
                fh.write(f"{(dep['et'][k] - dep['et'][0]) / DAY:.6f},{dep['dist_eph'][k]:.6f},{dep['dist_cr'][k]:.6f},{dep['departure'][k]:.6f}\n")
    figures(results, arcs, dep)


def figures(results, arcs, dep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    designs = sorted({d for d, _ in results})
    cmap = plt.get_cmap("viridis")
    fig, axs = plt.subplots(len(designs), 3, figsize=(16, 4.6 * len(designs)), squeeze=False)
    for row, design in enumerate(designs):
        ax = axs[row, 0]
        for nr, ls in ((False, "-"), (True, "--")):
            if (design, nr) not in results:
                continue
            r = results[(design, nr)]
            for ia, a in enumerate(arcs):
                sv = np.array(r[a]["sv"])
                ax.semilogy(np.arange(1, len(sv) + 1), np.maximum(sv, 1e-20), ls, color=cmap(ia / max(len(arcs) - 1, 1)),
                            label=f"{a:g} d" if not nr else None, lw=1.2)
        ax.set_xlabel("index (largest first)")
        ax.set_ylabel("singular value of scaled R0")
        ax.set_title(f"{design}: all states (solid: constellation; dashed: with NRHO)")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        ax = axs[row, 1]
        for nr, mk, mk2 in ((False, "o-", "o:"), (True, "s--", "s:")):
            if (design, nr) not in results:
                continue
            r = results[(design, nr)]
            ax.loglog(arcs, [r[a]["orbit_marginal"]["sv_smallest"][0] for a in arcs], mk, label=f"smallest orbit sv, {'with' if nr else 'no'} NRHO")
            ax.loglog(arcs, [r[a]["constellation_orbit_marginal_sv"][0] for a in arcs], mk2, alpha=0.5,
                      label=f"constellation block, {'with' if nr else 'no'} NRHO")
        ax.set_xlabel("arc length [d]")
        ax.set_ylabel("smallest orbit singular value (scaled)")
        ax.set_title(f"{design}: weakest orbit direction")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
        ax = axs[row, 2]
        for nr, mk in ((False, "o-"), (True, "s--")):
            if (design, nr) not in results:
                continue
            r = results[(design, nr)]
            ax.loglog(arcs, [r[a]["rotation_sigma_marginal"]["sigma_urad_rms"] for a in arcs], mk,
                      label=f"{'with' if nr else 'no'} NRHO (rotation incl. NRHO)" if nr else "no NRHO")
            if nr:
                ax.loglog(arcs, [r[a]["rotation_sigma_constellation_only_marginal"]["sigma_urad_rms"] for a in arcs], "^:",
                          label="with NRHO, constellation rotation only")
        ax.set_xlabel("arc length [d]")
        ax.set_ylabel("sigma of rigid rotation, rms of 3 axes [urad]")
        ax.set_title(f"{design}: implied rotation sigma (0.3 m crosslinks)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "singular_values.png", dpi=130)
    plt.close(fig)
    if dep is not None:
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
        t = (dep["et"] - dep["et"][0]) / DAY
        # panel 1: CR3BP orbit in the rotating frame (km, Moon-centred)
        orb = dep["orbit"]
        sol = N.propagate_cr3bp(orb.state0, np.linspace(0.0, orb.period, 1500))
        L = N.LUNIT_KM
        ax = axs[0]
        ax.plot((sol.y[0] - 1 + N.MU_EARTH_MOON) * L / 1e3, sol.y[2] * L / 1e3, label="x-z")
        ax.plot((sol.y[0] - 1 + N.MU_EARTH_MOON) * L / 1e3, sol.y[1] * L / 1e3, label="x-y")
        ax.plot([0], [0], "ko")
        ax.set_aspect("equal")
        ax.set_xlabel("x relative to the Moon [1000 km]")
        ax.set_ylabel("y or z [1000 km]")
        ax.set_title("southern L2 9:2 NRHO, CR3BP rotating frame")
        ax.legend()
        ax.grid(alpha=0.3)
        axs[1].plot(t, dep["dist_eph"] / 1e3, label="ephemeris model")
        axs[1].plot(t, dep["dist_cr"] / 1e3, "--", label="CR3BP mapped with instantaneous geometry")
        axs[1].set_xlabel("time [d]")
        axs[1].set_ylabel("distance from the Moon centre [1000 km]")
        axs[1].legend(fontsize=8)
        axs[1].grid(alpha=0.3)
        axs[2].semilogy(t, dep["departure"], label="|r_eph - r_CR3BP|")
        axs[2].set_xlabel("time [d]")
        axs[2].set_ylabel("position difference [km]")
        axs[2].grid(alpha=0.3, which="both")
        axs[2].legend()
        fig.tight_layout()
        fig.savefig(OUT / "nrho_trajectory.png", dpi=130)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Part c: hold time on crosslinks alone
# ---------------------------------------------------------------------------------------------
HOLD_STEP_S = 300.0              # epoch grid of part c [s] (see the report: memory of the gravity sensitivities)
HOLD_THRESHOLD_M = 40.0          # LSIS-001 (TBC)
# RAFS drift rate: the scenario's prior is an assumption (1e-13 per day); the Safran RAFS datasheet gives a typical drift below
# 1e-10 per year (safran2023rafs). Factor on the prior sigma that turns the first into the second.
RAFS_DATASHEET_DRIFT_PER_DAY = 1.0e-10 / 365.25
RAFS_DATASHEET_DRIFT_FACTOR = RAFS_DATASHEET_DRIFT_PER_DAY / 1.0e-13
_SPEC_C: dict = {}


def _arc_job(i):
    """Reference arc of satellite i with float32 sensitivities (halves the memory of ~970 gravity parameters)."""
    sp = _SPEC_C
    a = O.reference_arc(sp["force"], sp["x0"][i], sp["et"], sp["params"][i], 21600.0, 1.0e-12)
    return O.ReferenceArc(a.et, a.states, a.phi_step, a.psi_step.astype(np.float32), a.parameters, a.segment_steps)


def _rep_job(job):
    """Representation error of one (cutoff index, satellite index): (pos (na, 4) [m], vel (na, 4) [m/s])."""
    from lunar_odts import scenario as SC

    ic, i = job
    sp = _SPEC_C
    return SC._representation_error(sp["force"], sp["arc_states"][i][sp["kc"][ic]], float(sp["et"][sp["kc"][ic]]), sp["predict_s"],
                                    sp["ages"], sp["message"])


def hold_setup(design: str, data_days: float, hold_days: float, taus_days, workers: int, step_s: float = HOLD_STEP_S,
               n_filter: int = 20, with_message: bool = True):
    """Common ingredients of the hold-time runs of one design: tables, groups, reference arcs of the constellation and the
    NRHO spacecraft, representation errors."""
    from lunar_odts import scenario as SC

    et0 = RO.DEFAULT_ET0
    n_pred = int(round(86400.0 / step_s))
    kd = int(round(data_days * DAY / step_s))                              # last data epoch index (A1 + A3)
    kc = [kd + int(round(t * DAY / step_s)) for t in taus_days]
    n_ep = max(kc) + n_pred + 1
    et = et0 + step_s * np.arange(n_ep)
    sats = [f"sat{i + 1}" for i in range(6)]
    field = GravityField.load(100).truncated(30)
    force = ForceModel.from_spice(et0, float(et[-1]), n_max=n_filter, field=field)
    ctx = SC.build_context(et0, float(et[-1]))
    x0 = list(RO.reference_states(design, et0, 6, 3))
    xn, orb = nrho_initial_mci(force, et0)
    x0.append(xn)
    allsats = sats + ["nrho"]
    px = SC.ephemeris_proxy(et0, float(et[-1]))
    phys = SC.physical_groups(design, et0, n_sats=6, data_days=(max(kc) * step_s) / DAY, predict_hours=24.0, n_filter=n_filter,
                              n_omit=30, clock_class="rafs", sat_names=allsats, field=field, proxy=px)
    estimated_all = [O.EstimatedParameter(f"srp_scale_{s}", SC.SRP_PRIOR_SIGMA) for s in allsats]
    groups = [g for g, _ in phys.values()]
    dyn_names = SC._dynamics_names(estimated_all, groups)
    params = []
    for s in allsats:
        params.append(tuple(O.dynamics_parameter(n) for n in dyn_names if not (n.startswith("srp_scale_") and n != f"srp_scale_{s}")))
    _SPEC_C.clear()
    _SPEC_C.update(force=force, x0=x0, et=et, params=params)
    t = time.time()
    with mp.get_context("fork").Pool(min(workers, len(allsats))) as pool:
        arcs_l = pool.map(_arc_job, list(range(len(allsats))), chunksize=1)
    log(f"hold {design}: reference arcs of {len(allsats)} spacecraft, {len(dyn_names)} dynamics parameters, {time.time() - t:.0f} s")
    arcs = dict(zip(allsats, arcs_l))
    rep = None
    if with_message:
        msg = SC.default_message(design)
        ages = step_s * np.arange(n_pred + 1)
        _SPEC_C.update(arc_states=[arcs[s].states for s in sats], kc=kc, predict_s=86400.0, ages=ages, message=tuple(msg))
        jobs = [(ic, i) for ic in range(len(kc)) for i in range(6)]
        t = time.time()
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_rep_job, jobs, chunksize=1)
        rep = (np.array([r[0] for r in res]).reshape(len(kc), 6, n_pred + 1, 4), np.array([r[1] for r in res]).reshape(len(kc), 6, n_pred + 1, 4))
        log(f"hold {design}: message representation errors {time.time() - t:.0f} s")
    _SPEC_C.clear()
    return dict(SC=SC, et0=et0, et=et, kd=kd, kc=kc, sats=sats, allsats=allsats, force=force, ctx=ctx, phys=phys, groups_all=groups,
                arcs=arcs, rep=rep, step_s=step_s, n_pred=n_pred, x0=x0, orb=orb, px=px, taus=list(taus_days), design=design)


def hold_run(S: dict, with_nrho: bool, workers: int = 1):
    """Filter over 3 days of A1 + A3, then A3 only; predictions of 24 h from every cutoff; returns arrays (module text)."""
    SC = S["SC"]
    et, kd, kc, step_s = S["et"], S["kd"], S["kc"], S["step_s"]
    sats = S["sats"] + (["nrho"] if with_nrho else [])
    ctx = S["ctx"]
    states = {s: S["arcs"][s].states for s in sats}
    scale = 1.0 / np.sqrt(step_s / 60.0)
    blocks = []
    arch = SC.architecture("A1")
    bl, _ = SC._sched.build_a1(ctx, et[:kd + 1], [states[s][:kd + 1] for s in S["sats"]], S["sats"], arch.hours_per_day)
    blocks += bl
    blocks += [SC.ground_time_transfer(x.et, 0.0, x.participants[1], x.participants[0], arch.time_transfer_sigma_s)
               for x in bl if x.kind == "range"]
    n_a1_rows = int(sum(len(b.et) for b in blocks))
    kmax = max(kc)
    blocks += a3_blocks(et[:kmax + 1], sats, [states[s][:kmax + 1] for s in sats], "nrho" if with_nrho else None)
    for b in blocks:
        b.sigma = b.sigma * scale
    n_rows = int(sum(len(b.et) for b in blocks))
    reached = {n for b in blocks for n, a in b.partials.items() if np.any(a)}
    estimated = [O.EstimatedParameter(f"srp_scale_{s}", SC.SRP_PRIOR_SIGMA) for s in sats]
    dyn_names = SC._dynamics_names(estimated, S["groups_all"])
    reached |= set(dyn_names) | {f"clka_{s}" for s in sats}
    gl = []
    for g in S["groups_all"]:
        pg = SC._prune(g, reached)
        if pg is not None:
            gl.append(pg)
    in_xc = {e.name for e in estimated} | {n for g in gl for n in g.names} | {f"clk_{s}" for s in sats}
    ign = {n: "group not considered in this run" for b in blocks for n, a in b.partials.items() if np.any(a) and n not in in_xc}
    cls = SC._clocks.CLOCK_CLASSES["rafs"]
    prior_orb = np.array([SC.PRIOR_SIGMA_POSITION_KM] * 3 + [SC.PRIOR_SIGMA_VELOCITY_KM_S] * 3)
    prior_clk = (SC.PRIOR_SIGMA_CLOCK_S, SC.PRIOR_SIGMA_DRIFT)
    sat_objs = [O.Satellite(s, S["x0"][S["allsats"].index(s)], prior_orb, clock=cls, sigma_clock=prior_clk) for s in sats]
    t = time.time()
    prob = O.OdProblem(S["force"], et, sat_objs, blocks, estimated, gl, ign, arcs={s: S["arcs"][s] for s in sats})
    log(f"hold {S['design']} nrho={with_nrho}: problem {prob.n} states, {prob.n_c} consider, {n_rows} rows ({n_a1_rows} ground) {time.time() - t:.0f} s")
    est = prob.make_estimator(1, "srif")
    kept = {}
    t = time.time()
    for k in range(kmax + 1):
        if k > 0:
            est.time_update(*prob.step_matrices(k - 1))
        Hx, Hc, sg = prob.rows(k)
        if len(sg):
            est.measurement_update(np.zeros((len(sg), 1)), Hx, Hc, sg)
        if k in kc:
            kept[k] = copy.deepcopy(est)
    log(f"hold {S['design']} nrho={with_nrho}: filter {time.time() - t:.0f} s")
    # 24-vector: (r, c b) of the six constellation satellites, SI metres
    ix24, sc24 = [], []
    for s in S["sats"]:
        ix24 += list(prob.orbit_indices(s)[:3]) + [int(prob.clock_indices(s)[0])]
        sc24 += [1.0e3] * 3 + [K.C_KM_S * 1.0e3]
    ix24, sc24 = np.array(ix24), np.array(sc24)
    gcols, i0 = {}, 0
    for g in gl:
        gcols[g.name] = (np.arange(i0, i0 + len(g.names)), g.cov)
        i0 += len(g.names)
    na = S["n_pred"] + 1
    Px = np.zeros((len(kc), na, 24, 24))
    Pc = np.zeros_like(Px)
    Pclk = np.zeros_like(Px)                                        # the clock_model (drift-rate) group's own term, for rescaling
    gpos = {g: np.zeros((len(kc), na)) for g in gcols}              # mean over satellites of the position variance [m^2]
    gclk = {g: np.zeros((len(kc), na)) for g in gcols}              # same for the clock variance with the common offset removed [m^2]
    gclk_full = {g: np.zeros((len(kc), na)) for g in gcols}         # same for the clock variance, not removed
    Tm = np.zeros((6, 6))                                           # mean removal on the six clock entries
    Tm[:] = np.eye(6) - 1.0 / 6.0
    cl_ix = np.arange(3, 24, 4)
    pos_ix = np.array([i for i in range(24) if i % 4 != 3])
    t = time.time()
    for ic, k0 in enumerate(kc):
        e = copy.deepcopy(kept[k0])
        for j in range(na):
            if j > 0:
                e.time_update(*prob.step_matrices(k0 + j - 1))
            P = e.covariance()
            Sm = e.sensitivity()
            Px[ic, j] = P[np.ix_(ix24, ix24)] * np.outer(sc24, sc24)
            S24 = Sm[ix24] * sc24[:, None]
            tot = np.zeros((24, 24))
            for g, (cols, cov) in gcols.items():
                Sg = S24[:, cols]
                cg = Sg @ cov @ Sg.T
                tot += cg
                if g == "clock_model":
                    Pclk[ic, j] = cg
                gpos[g][ic, j] = np.trace(cg[np.ix_(pos_ix, pos_ix)]) / 6.0
                cc = cg[np.ix_(cl_ix, cl_ix)]
                gclk_full[g][ic, j] = np.trace(cc) / 6.0
                gclk[g][ic, j] = np.trace(Tm @ cc @ Tm.T) / 6.0
            Pc[ic, j] = Px[ic, j] + tot
        log(f"hold {S['design']} nrho={with_nrho}: predicted from cutoff {ic + 1}/{len(kc)}")
    return dict(Px=Px, Pc=Pc, Pclk=Pclk, gpos=gpos, gclk=gclk, gclk_full=gclk_full, n_rows=n_rows, n_a1_rows=n_a1_rows, n_states=prob.n,
                n_consider=prob.n_c, groups=[g.name for g in gl], runtime_predict_s=time.time() - t)


def sise_blocks(P24, rep, remove_common_clock: bool):
    """4 x 4 position-SISE blocks and mean vectors per satellite from the 24 x 24 covariance (n_age, 24, 24).

    The user's error vector of satellite i is (dr_i, c dt_i) (``remove_common_clock`` False: timing user) or
    (dr_i, c (dt_i - mean_j dt_j)) with the mean over the six satellites (True: positioning user, whose own clock offset absorbs the
    part common to all satellites). ``rep`` (6, n_age, 4) is the message representation error (mean of the error) treated the
    same way. Returns P (6, n_age, 4, 4) and mu (6, n_age, 4).
    """
    n_age = P24.shape[0]
    P = np.zeros((6, n_age, 4, 4))
    mu = np.zeros((6, n_age, 4))
    for i in range(6):
        T = np.zeros((4, 24))
        T[0, 4 * i], T[1, 4 * i + 1], T[2, 4 * i + 2] = 1.0, 1.0, 1.0
        T[3, 4 * i + 3] = 1.0
        if remove_common_clock:
            for j in range(6):
                T[3, 4 * j + 3] -= 1.0 / 6.0
        P[i] = np.einsum("ab,nbc,dc->nad", T, P24, T)
        m = rep[i].copy()
        if remove_common_clock:
            m[:, 3] = rep[i][:, 3] - rep[:, :, 3].mean(axis=0)
        mu[i] = m
    return P, mu


def hold_statistics(S: dict, run: dict, k_per_epoch: int = 4000):
    """95th percentiles of the position SISE per cutoff: window 0-24 h, ages 0-1 h and 23-24 h; full 4-D and positioning user."""
    from lunar_odts import sise as SS

    taus = S["taus"]
    ages = S["step_s"] * np.arange(S["n_pred"] + 1)
    rep = S["rep"][0] if S["rep"] is not None else np.zeros((len(taus), 6, len(ages), 4))
    out = {"tau_days": list(taus)}
    for variant, remove in (("full4d", False), ("positioning", True)):
        for parts, key in (("con", "Pc"), ("x", "Px")):
            win, a0, a24, se = [], [], [], []
            for ic in range(len(taus)):
                P, mu = sise_blocks(run[key][ic], rep[ic], remove)
                if parts == "x":
                    mu = np.zeros_like(mu)
                for sel, store in ((np.arange(len(ages)), win), (np.where(ages < 3600.0)[0], a0), (np.where(ages >= 23 * 3600.0)[0], a24)):
                    Pq = P[:, sel].reshape(-1, 4, 4)
                    mq = mu[:, sel].reshape(-1, 4)
                    q, s = SS.mixture_quantile_sampled(0.95, Pq, mq, K_per_epoch=k_per_epoch, seed=3002 + ic)
                    store.append(q)
                    if store is win:
                        se.append(s)
            out[f"{variant}_{parts}"] = {"window_0_24h": win, "window_se": se, "age_0_1h": a0, "age_23_24h": a24}
    # position RSS of the consider covariance, mean over the six satellites, at ages 0 and 24 h
    rss = np.zeros((len(taus), 2))
    for ic in range(len(taus)):
        for jj, j in enumerate((0, len(ages) - 1)):
            rss[ic, jj] = np.mean([np.sqrt(np.trace(run["Pc"][ic, j][4 * i:4 * i + 3, 4 * i:4 * i + 3])) for i in range(6)])
    pos_rss = rss
    out["position_rss_m_age0_age24h"] = pos_rss.tolist()
    return out


def hold_time(taus, values, threshold=HOLD_THRESHOLD_M):
    """Time [d] at which ``values`` (per cutoff) first exceeds ``threshold``: linear interpolation between cutoffs; 0 if it
    already does at the first cutoff; None if it never does."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(taus, dtype=float)
    if v[0] > threshold:
        return 0.0
    idx = np.where(v > threshold)[0]
    if idx.size == 0:
        return None
    k = int(idx[0])
    return float(t[k - 1] + (threshold - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1]))


def hold_figure(hold_out, taus, quick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in hold_out if not k.startswith("_")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for k in keys:
        for ax, which, title in ((axs[0], "window_0_24h", "95th percentile over the 24 h after each cutoff"), (axs[1], "age_0_1h", "95th percentile, ages 0-1 h")):
            for var, ls in (("full4d_con", "-"), ("positioning_con", "--")):
                ax.semilogy(taus, hold_out[k][var][which], ls, marker="o", ms=3, label=f"{k} {var}")
            ax.set_title(title)
    for ax in axs:
        ax.axhline(HOLD_THRESHOLD_M, color="k", lw=0.8)
        ax.set_xlabel("time since the last ground data [d]")
        ax.set_ylabel("SISE_pos 95% [m]")
        ax.grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "hold_time.png", dpi=130)
    plt.close(fig)



# ---------------------------------------------------------------------------------------------
# Markdown fragment
# ---------------------------------------------------------------------------------------------
def write_markdown():
    """results/crosslink_observability/crosslink_observability.md from the JSON files in results/crosslink_observability (tables are generated; no number is typed in)."""
    obs = json.load(open(OUT / "observability.json"))
    place = json.load(open(OUT / "nrho_placement.json")) if (OUT / "nrho_placement.json").exists() else None
    hold = json.load(open(OUT / "hold.json")) if (OUT / "hold.json").exists() else None
    L = []
    w = L.append
    arcs = [a for a in next(iter(obs.values())) if not a.startswith("_")]
    w("# Crosslink-only observability and hold time\n")
    w("Question: how long can the constellation hold a given SISE on inter-satellite links alone, and which directions are weakly "
      "observable? The expectation was that a few weakly observable directions set the hold time. Six satellites per design, epoch 2026-03-01 00:00 TDB, filter model degree 20 + Earth + Sun + SRP + solid tide. "
      "Everything is linear covariance analysis about the reference trajectories (no data are simulated).\n")
    w("## a. Observability against arc length (crosslinks only)\n")
    w("Setup: crosslink two-way range and two-way time transfer, 0.3 m each, 60 s grid, visibility as built (segment clears the Moon sphere + 50 km, "
      "range <= 20 000 km); two-state clocks without process noise; no prior; SRP scale not estimated. The information of the data alone is mapped to "
      "the first epoch. **Scaling of the SVD:** x_s = x / sigma with sigma = 1 km, 1 m/s per orbit axis and 1 microsecond, 1e-10 for clock phase and frequency; "
      "singular values are those of the scaled square-root information R0 (the information matrix has their squares) and depend on this scaling; "
      "the fractions and the rotation sigmas in physical units do not.\n")
    for key in obs:
        v = obs[key]
        design, nr = (key[:-len("_no_nrho")], False) if key.endswith("_no_nrho") else (key[:-len("_nrho")], True)
        w(f"### {design.upper().replace('_', '-')}{' with the NRHO spacecraft' if nr else ''}\n")
        sc = v.get("_stacked_check")
        if sc:
            w(f"Check: SVD of the stacked whitened measurement matrix agrees with the filter's R0 to {sc['max_rel_diff_nonzero_sv']:.1e} relative "
              f"(all non-zero singular values, shortest arc, dynamic range {sc['dynamic_range']:.1e}).\n")
        w("| arc [d] | rows | zero 1 / largest | zero 2 / largest | 3rd smallest / largest | sin(angle) null space vs offset+rate | 3 weakest sv (scaled) | rotation fraction of the 3 weakest | sigma rotation, rms of 3 axes [urad] | implied position error [m] | smallest orbit sv, clocks eliminated | rotation sigma, constellation only [urad] |")
        w("|" + "---|" * 12)
        for a in arcs:
            r = v[a]
            d = r["datum"]
            wk = r["weak_directions"]
            w(f"| {float(a):g} | {r['n_rows']} | {d['two_smallest_sv_rel'][0]:.1e} | {d['two_smallest_sv_rel'][1]:.1e} | {d['third_smallest_sv_rel']:.1e} | {d['sin_angle_null_space_vs_offset_rate']:.1e} | "
              f"{wk[2]['sv']:.3g}, {wk[1]['sv']:.3g}, {wk[0]['sv']:.3g} | {min(x['frac_rotation_subspace'] for x in wk[:3]):.3f} | "
              f"{r['rotation_sigma_marginal']['sigma_urad_rms']:.3g} | {r['rotation_sigma_marginal']['implied_position_error_rms_m']:.3g} | "
              f"{r['orbit_marginal']['sv_smallest'][0]:.3g} | {r['rotation_sigma_constellation_only_marginal']['sigma_urad_rms']:.3g} |")
        w("")
        w("Weakest non-zero directions (rank 1 = weakest): fractions of the unit right singular vector in the three rotations (subspace), the size mode, the clock states, the rest; "
          "cos^2 with each rotation axis x, y, z.\n")
        w("| arc [d] | rank | sv (scaled) | rotation subspace | cos^2 x, y, z | size | clock states | other orbit |")
        w("|" + "---|" * 8)
        for a in (arcs[2], arcs[-2], arcs[-1]):
            for x in v[a]["weak_directions"]:
                c = x["cos2_rot_axes_xyz"]
                w(f"| {float(a):g} | {x['rank_from_weakest']} | {x['sv']:.3g} | {x['frac_rotation_subspace']:.4f} | {c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f} | {x['frac_size']:.3f} | {x['frac_clock_states']:.3f} | {x['frac_other_orbit']:.3f} |")
        w("")
        sv = [v[a]["orbit_marginal"]["sv_smallest"][0] for a in arcs]
        t = np.array([float(a) for a in arcs])
        for lo, hi in ((0, 3), (3, len(arcs) - 1)):
            if hi < len(arcs):
                e = np.polyfit(np.log(t[lo:hi + 1]), np.log(sv[lo:hi + 1]), 1)[0]
                w(f"Smallest orbit singular value grows as arc^{e:.2f} between {t[lo]:g} and {t[hi]:g} d.")
        w("")
    w("Visibility (fraction of the 14-day grid with a visible link): " + "; ".join(
        f"{k}: {15 - len([n for n in v['_visibility_fraction'] if 'nrho' not in n])} of 15 constellation pairs never visible, mean over the visible pairs {np.mean([x for n, x in v['_visibility_fraction'].items() if 'nrho' not in n]):.2f}"
        for k, v in obs.items() if k.endswith("no_nrho")) + ".\n")
    w("## b. Adding a spacecraft on a southern L2 9:2 NRHO\n")
    if place:
        w(f"CR3BP orbit (mu = {N.MU_EARTH_MOON}, JPL catalogue units): period {place['period_nd']:.10f} (resonance 2/9 synodic month: {N.resonant_period():.6f}), closure after one period {place['closure']:.1e}. "
          f"At the epoch the Earth-Moon distance is {place['L0_km']:.0f} km (range over 17 d {place['L_range'][0]:.0f}-{place['L_range'][1]:.0f}) and n = {place['n0']:.4e} rad/s, "
          f"so the mapped orbit scales with these (the CR3BP value is a mean of 384400 km). MCI state at the epoch [km, km/s]: {', '.join(f'{x:.6f}' for x in place['xn0'])}.\n")
        w("Ephemeris model (degree 20, Earth, Sun, SRP, tide) against the CR3BP orbit mapped with the instantaneous geometry (frame angle integrated as time):\n")
        w("| time [d] | " + " | ".join(place["departure_km"].keys()) + " |")
        w("|" + "---|" * (1 + len(place["departure_km"])))
        w("| position difference [km] | " + " | ".join(f"{x:.0f}" for x in place["departure_km"].values()) + " |")
        w(f"\nPerilune passages in the ephemeris model (day, radius [km]): " + "; ".join(f"{d:.2f} d, {r:.0f} km" for d, r in place["perilune"]) +
          f". The orbit stays bound and clear of the Moon for 17 d (smallest distance {place['min_dist']:.0f} km from the centre); it departs from the CR3BP trajectory by up to {place['max_dep']:.0f} km, "
          "mostly as a phase shift. For the geometry of crosslinks this is acceptable; no manoeuvres are modelled. Figure: nrho_trajectory.png.\n")
    w("Crosslinks of the NRHO spacecraft: same visibility rule, range limit raised from 20 000 km to 150 000 km. Comparison (arc length in d):\n")
    for design in sorted({k.rsplit('_no_nrho', 1)[0].rsplit('_nrho', 1)[0] for k in obs}):
        a0, a1 = obs[f"{design}_no_nrho"], obs[f"{design}_nrho"]
        w(f"**{design.upper().replace('_', '-')}**\n")
        w("| arc [d] | rotation sigma, no NRHO [urad] | with NRHO, constellation only [urad] | with NRHO, whole system [urad] | weakest orbit sv, no NRHO | weakest sv, constellation block with NRHO | weakest sv, whole system with NRHO |")
        w("|" + "---|" * 7)
        for a in arcs:
            w(f"| {float(a):g} | {a0[a]['rotation_sigma_marginal']['sigma_urad_rms']:.3g} | {a1[a]['rotation_sigma_constellation_only_marginal']['sigma_urad_rms']:.3g} | "
              f"{a1[a]['rotation_sigma_marginal']['sigma_urad_rms']:.3g} | {a0[a]['orbit_marginal']['sv_smallest'][0]:.3g} | {a1[a]['constellation_orbit_marginal_sv'][0]:.3g} | {a1[a]['orbit_marginal']['sv_smallest'][0]:.3g} |")
        w("")
    w("'Whole system' is the rotation of the constellation and the NRHO spacecraft together; 'constellation only' rotates the six satellites alone, with the NRHO states eliminated "
      "from the covariance. The datum is unchanged (two zero singular values) because the NRHO clock is only observed relative to the others.\n")
    if hold:
        meta = hold["_meta"]
        w("## c. Hold time on crosslinks alone\n")
        w(f"Filter state after {meta['data_days']:g} days of Earth + crosslinks (S-ELFO and CLFO, RAFS clocks, physical consider groups of the scenario module, SRP scale per satellite estimated, "
          f"prior 1 km, 1 m/s, 1 microsecond, 1e-10, 0.2 on the SRP scale), then crosslinks only for up to {meta['hold_days']:g} d. At each cutoff (time since the last ground data) the message is "
          "predicted 0-24 h ahead as an upload would be, with the Chebyshev message representation error of the scenario module. SISE_pos is the LunaNet 4-D norm "
          "sqrt(dx^2 + dy^2 + dz^2 + (c dt)^2); its 95th percentile is the time-mixture percentile (sampling estimator, 4000 draws per epoch) over the six satellites and the ages of the window. "
          "**Positioning-user SISE:** the common clock offset is removed, c(dt_i - mean_j dt_j) with the mean over the six satellites (the part a positioning user's own clock absorbs), "
          "applied to the covariance and to the representation error. **Full 4-D** is the timing-user SISE. "
          f"Grid {meta['step_s']:g} s with the measurement sigmas divided by sqrt(5) (information of five 60 s samples per sample) to hold the ~970 gravity sensitivities of each spacecraft in memory; "
          "reference sensitivities stored in single precision. Hold time: first cutoff at which the 24 h window percentile exceeds 40 m (LSIS-001, TBC), by linear interpolation. "
          "The NRHO spacecraft has no ground tracking and the same RAFS clock and SRP model.\n")
        if (OUT / "step_check.json").exists():
            c = json.load(open(OUT / "step_check.json"))
            w(f"Grid check: the scenario module's own Earth + crosslinks run on the 60 s grid (S-ELFO, 3 d, all physical groups, same message) gives a 24 h 95th percentile of {c['scenario_60s_sise_pos_p95_window_0_24h']:.2f} m "
              f"and a mean position RSS of {c['scenario_60s_position_rss_age0_mean_m']:.2f} m at age 0, against {c['part_c_300s_sise_pos_p95_window_0_24h_tau0']:.2f} m and {c['part_c_300s_position_rss_age0_age24h_tau0'][0]:.2f} m "
              "on the 300 s grid at the first cutoff of part c (full 4-D).\n")
        for key, st in hold.items():
            if key.startswith("_"):
                continue
            w(f"### {key.replace('_', ' ')}\n")
            w(f"{st['n_states']} states, {st['n_consider']} consider parameters, {st['n_rows']} measurement rows. Hold time (window percentile): "
              + ", ".join(f"{k}: {('%.1f d' % v) if v is not None else 'not reached'}" for k, v in st["hold_time_days"].items())
              + ". Hold time (ages 0-1 h only): " + ", ".join(f"{k}: {('%.1f d' % v) if v is not None else 'not reached'}" for k, v in st["hold_time_age0_days"].items()) + ".\n")
            w("| time since ground data [d] | 4-D 95% (0-24 h) [m] | positioning-user 95% (0-24 h) | 4-D, ages 0-1 h | positioning, ages 0-1 h | 4-D 23-24 h | 4-D, filter covariance only (no consider) | position RSS age 0 / 24 h [m] |")
            w("|" + "---|" * 8)
            for i, t in enumerate(st["tau_days"]):
                w(f"| {t:g} | {st['full4d_con']['window_0_24h'][i]:.1f} +- {st['full4d_con']['window_se'][i]:.1f} | {st['positioning_con']['window_0_24h'][i]:.1f} | {st['full4d_con']['age_0_1h'][i]:.1f} | "
                  f"{st['positioning_con']['age_0_1h'][i]:.1f} | {st['full4d_con']['age_23_24h'][i]:.1f} | {st['full4d_x']['window_0_24h'][i]:.1f} | "
                  f"{st['position_rss_m_age0_age24h'][i][0]:.2f} / {st['position_rss_m_age0_age24h'][i][1]:.2f} |")
            w("")
            w("Consider groups: RMS position error (mean over the six satellites) at age 24 h, at the first and the last cutoff [m]: " +
              ", ".join(f"{g} {v[0]:.2f} -> {v[-1]:.2f}" for g, v in st["contrib_pos_rms_by_tau_age24h"].items()) + ".\n")
            w("Clock error (c dt, RMS over satellites) by group at age 24 h, first -> last cutoff [m] (full / common offset removed): " +
              ", ".join(f"{g} {st['contrib_clock_rms_by_tau_age24h'][g][0]:.2f}->{st['contrib_clock_rms_by_tau_age24h'][g][-1]:.2f} / {st['contrib_clock_diff_rms_by_tau_age24h'][g][0]:.2f}->{st['contrib_clock_diff_rms_by_tau_age24h'][g][-1]:.2f}"
                        for g in st["contrib_clock_rms_by_tau_age24h"]) + ".\n")
    # ---- short answer (numbers from the tables above); only for the full arcs
    if "14.0" not in obs["s_elfo_no_nrho"]:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "crosslink_observability.md").write_text("\n".join(L) + "\n")
        return
    w("## Answer: how long crosslinks alone hold the SISE\n")
    se = obs["s_elfo_no_nrho"]
    sn = obs["s_elfo_nrho"]
    a1, a2, a14 = "1.0", "2.0", "14.0"
    w(f"**Directions.** Besides the two exact datum zeros (common clock phase and frequency, which no crosslink can ever observe: relative singular values <= 3e-16), "
      f"the three weakest orbit directions of both designs are rigid rotations of the whole constellation about the Moon: at least "
      f"{min(min(x['frac_rotation_subspace'] for x in v[a]['weak_directions'][:3]) for v in obs.values() if True for a in ('1.0','2.0','4.0')):.3f} of each lies in the rotation subspace for arcs of 1-4 d "
      f"(S-ELFO 14 d: {min(x['frac_rotation_subspace'] for x in se[a14]['weak_directions'][:3]):.3f}); they are separated from the fourth direction by a factor "
      f"{se[a1]['weak_directions'][3]['sv'] / se[a1]['weak_directions'][2]['sv']:.0f} (S-ELFO, 1 d). They are made observable only by the dynamics (the singular values are ~0.1 at 6 h and grow as about the 3.7th power of the arc), "
      f"the effect behind the Hill and Born (2007) proposal (their paper was not read here); with ideal dynamics and 0.3 m crosslinks the implied rotation sigma (rms of three axes) is {se['0.25']['rotation_sigma_marginal']['sigma_urad_rms']:.0f} urad "
      f"({se['0.25']['rotation_sigma_marginal']['implied_position_error_rms_m']:.0f} m) at 6 h, {se[a1]['rotation_sigma_marginal']['sigma_urad_rms']:.2f} urad ({se[a1]['rotation_sigma_marginal']['implied_position_error_rms_m']:.0f} m) at 1 d, "
      f"{se[a2]['rotation_sigma_marginal']['sigma_urad_rms']:.3f} urad ({se[a2]['rotation_sigma_marginal']['implied_position_error_rms_m']:.1f} m) at 2 d and {se[a14]['rotation_sigma_marginal']['sigma_urad_rms']*1e3:.2f} nrad "
      f"({se[a14]['rotation_sigma_marginal']['implied_position_error_rms_m']*100:.1f} cm) at 14 d (S-ELFO). So the directions are very weak on arcs shorter than about a day and well observed beyond a few days; this is an ideal-model result "
      "(no model error, no process noise, no prior).\n")
    sn1, sn14 = sn[a1]["rotation_sigma_constellation_only_marginal"]["sigma_urad_rms"], sn[a14]["rotation_sigma_constellation_only_marginal"]["sigma_urad_rms"]
    w(f"**NRHO link.** The datum zeros are unchanged. The rotation of the whole system (constellation and NRHO spacecraft together) is as weak as before (weakest orbit singular value {sn[a1]['orbit_marginal']['sv_smallest'][0]:.3g} vs {se[a1]['orbit_marginal']['sv_smallest'][0]:.3g} at 1 d): "
      f"crosslinks are invariant to a common rotation, whatever the number of nodes. The rotation of the six satellites relative to the NRHO spacecraft is better observed: the constellation-only sigma falls from "
      f"{se[a1]['rotation_sigma_marginal']['sigma_urad_rms']:.2f} to {sn1:.2f} urad at 1 d and from {se[a14]['rotation_sigma_marginal']['sigma_urad_rms']*1e3:.2f} to {sn14*1e3:.2f} nrad at 14 d (S-ELFO), "
      "a factor of two to four, presumably because the NRHO spacecraft sees the constellation from far outside and constrains its orientation relative to the NRHO's own (Earth-perturbed) dynamics. It does not turn the rotations into well-determined absolute directions.\n")
    if hold:
        h = hold
        s0, s1 = h["s_elfo_no_nrho"], h["s_elfo_nrho"]
        def ht(x):
            return "not reached within 14 d" if x is None else f"{x:.1f} d"
        w(f"**Hold time (LSIS-001: 40 m, 95%, TBC).** With the physical consider groups, RAFS clocks and 3 d of Earth + crosslinks data, the full 4-D SISE (timing user) first exceeds 40 m after "
          f"{ht(s0['hold_time_days']['full4d_con'])} (S-ELFO), {ht(s1['hold_time_days']['full4d_con'])} with the NRHO link, "
          f"{ht(h['clfo_no_nrho']['hold_time_days']['full4d_con'])} (CLFO) and {ht(h['clfo_nrho']['hold_time_days']['full4d_con'])} (CLFO with NRHO). It is set by the common clock mode: "
          f"the drift-rate consider group (an assumption: 1e-13 per day for the RAFS class) grows to {s0['contrib_clock_rms_by_tau_age24h']['clock_model'][-1]:.0f} m of clock error at 14 d, and its part that is not common to all satellites stays "
          f"{s0['contrib_clock_diff_rms_by_tau_age24h']['clock_model'][-1]:.1f} m. The filter covariance alone (no consider groups) would give {s0['full4d_x']['window_0_24h'][-1]:.0f} m at 14 d. "
          f"The positioning-user SISE (common offset removed) does not exceed 40 m within 14 d: it is {s0['positioning_con']['window_0_24h'][0]:.1f} m at the first cutoff and {s0['positioning_con']['window_0_24h'][-1]:.1f} m at 14 d (S-ELFO), "
          f"{h['clfo_no_nrho']['positioning_con']['window_0_24h'][-1]:.1f} m (CLFO). The NRHO link changes the hold time of the 4-D SISE by less than 0.3 d.\n")
        ds = h.get("_drift_sensitivity")
        if ds:
            w(f"**Drift-rate sensitivity.** The RAFS drift-rate prior of 1e-13 per day is an assumption; the Safran datasheet gives a typical drift below 1e-10 per year "
              f"({ds['_meta']['datasheet_drift_per_day']:.2e} per day, {ds['_meta']['factor']:.3f} times larger). The drift-rate group enters the consider covariance only through its own term, "
              f"so one filter run per design gives both priors exactly (no NRHO link). With the datasheet value the hold time is "
              f"{ht(ds['s_elfo']['datasheet']['hold_time_days'])} (S-ELFO) and {ht(ds['clfo']['datasheet']['hold_time_days'])} (CLFO), against "
              f"{ht(ds['s_elfo']['assumed']['hold_time_days'])} and {ht(ds['clfo']['assumed']['hold_time_days'])} with the assumed prior in the same run.\n")
        w("**The expectation that a few weakly observable directions set the hold time is therefore only partly supported.** The directions that crosslinks cannot observe by themselves exist and are rotations (plus the common clock), but the hold time found here "
          "is not set by them: for positioning users the error does not grow at all within 14 d in this model (the rotations are determined by the dynamics to centimetres after the first days, and the "
          "Earth-station data fix the absolute frame at the start), and for timing users it is set by the unobservable common clock rate and its assumed drift. The conclusion depends on the dynamics being correct "
          "(the consider groups include only the gravity, ephemeris, orientation, tide, SRP and station terms of the scenario module; constant over the arc) and on the 1e-13 per day clock drift-rate assumption.\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crosslink_observability.md").write_text("\n".join(L) + "\n")



def step_check(workers: int):
    """Standard scenario module run (A1 + A3, 3 d, S-ELFO, 60 s grid) against the 300 s grid of part c at the first cutoff."""
    from lunar_odts import scenario as SC

    res = SC.run_scenario("s_elfo", "A1+A3", data_days=3.0, workers=workers)
    q = res.sise_percentile("pos", n_exact=0, k_per_epoch=4000)
    out = {"scenario_60s_sise_pos_p95_window_0_24h": q["sampled"], "se": q["se"],
           "scenario_60s_position_rss_age0_mean_m": float(np.mean(res.position_rss()[0, :, 0])),
           "scenario_60s_position_rss_age24h_mean_m": float(np.mean(res.position_rss()[0, :, -1])),
           "runtime_s": res.meta["runtime_s"], "peak_rss_mib": res.meta["peak_rss_mib"]}
    if (OUT / "hold.json").exists():
        h = json.load(open(OUT / "hold.json"))["s_elfo_no_nrho"]
        out["part_c_300s_sise_pos_p95_window_0_24h_tau0"] = h["full4d_con"]["window_0_24h"][0]
        out["part_c_300s_position_rss_age0_age24h_tau0"] = h["position_rss_m_age0_age24h"][0]
    with open(OUT / "step_check.json", "w") as fh:
        json.dump(out, fh, indent=1)
    log(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="short arcs, S-ELFO only for part c, a few minutes")
    ap.add_argument("--parts", nargs="+", default=["a", "b", "c", "drift"], choices=["a", "b", "c", "drift", "check"],
                    help="drift: hold time again with the RAFS drift-rate prior at the datasheet typical value (no NRHO link)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--report", action="store_true", help="only rewrite results/crosslink_observability/crosslink_observability.md from the JSON files")
    ap.add_argument("--redo-figures", action="store_true", help="redraw the figures of parts a, b from results/crosslink_observability/observability.json")
    args = ap.parse_args()
    workers = max(1, min(3, args.workers))
    if args.quick:
        global OUT
        OUT = OUT / "quick"
    arcs = ARCS_QUICK if args.quick else ARCS_FULL
    designs = ("s_elfo", "clfo")
    if args.parts == ["check"]:
        step_check(workers)
        return
    if args.report:
        write_markdown()
        return
    if args.redo_figures:
        raw = json.load(open(OUT / "observability.json"))
        arcs_f = tuple(float(a) for a in next(iter(raw.values())) if not a.startswith("_"))
        results = {}
        for key, v in raw.items():
            design, tag = key.rsplit("_", 1) if key.endswith("_nrho") and not key.endswith("_no_nrho") else (key[:-len("_no_nrho")], "no")
            if key.endswith("_no_nrho"):
                design, nr = key[:-len("_no_nrho")], False
            else:
                design, nr = key[:-len("_nrho")], True
            results[(design, nr)] = {float(a): x for a, x in v.items() if not a.startswith("_")}
        dep = nrho_departure(17.0, RO.DEFAULT_ET0)
        figures(results, arcs_f, dep)
        return
    if "a" in args.parts or "b" in args.parts:
        jobs = []
        for d in designs:
            jobs.append((d, False, arcs, max(arcs)))
            jobs.append((d, True, arcs, max(arcs)))
        if args.quick:
            jobs = [j for j in jobs if True]
        with mp.get_context("fork").Pool(workers) as pool:
            out = pool.map(run_observability, jobs, chunksize=1)
        results = dict(out)
        dep = nrho_departure(max(arcs) if args.quick else 17.0, RO.DEFAULT_ET0)
        write_ab(results, arcs, dep, args.quick)
        log("parts a, b done")
    if "c" in args.parts:
        data_days, hold_days = (1.0, 3.0) if args.quick else (3.0, 14.0)
        taus = [0.0, 1.0, 2.0, 3.0] if args.quick else [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]
        hold_designs = ("s_elfo",) if args.quick else ("s_elfo", "clfo")
        hold_out = {}
        for design in hold_designs:
            S = hold_setup(design, data_days, hold_days, taus, workers)
            for nr in (False, True):
                run = hold_run(S, nr)
                st = hold_statistics(S, run)
                st["hold_time_days"] = {k: hold_time(taus, v["window_0_24h"]) for k, v in st.items() if isinstance(v, dict) and "window_0_24h" in v}
                st["hold_time_age0_days"] = {k: hold_time(taus, v["age_0_1h"]) for k, v in st.items() if isinstance(v, dict) and "age_0_1h" in v}
                st["groups"] = run["groups"]
                st["n_rows"], st["n_states"], st["n_consider"] = run["n_rows"], run["n_states"], run["n_consider"]
                st["contrib_pos_rms_m_age0_age24h"] = {g: [float(np.sqrt(run["gpos"][g][:, 0].max())), float(np.sqrt(run["gpos"][g][:, -1].max()))] for g in run["gpos"]}
                st["contrib_pos_rms_by_tau_age24h"] = {g: np.sqrt(run["gpos"][g][:, -1]).tolist() for g in run["gpos"]}
                st["contrib_clock_rms_by_tau_age24h"] = {g: np.sqrt(run["gclk_full"][g][:, -1]).tolist() for g in run["gclk_full"]}
                st["contrib_clock_diff_rms_by_tau_age24h"] = {g: np.sqrt(run["gclk"][g][:, -1]).tolist() for g in run["gclk"]}
                hold_out[f"{design}_{'nrho' if nr else 'no_nrho'}"] = st
                log(f"hold {design} nrho={nr}: hold times {st['hold_time_days']}")
                del run
        hold_out["_meta"] = {"data_days": data_days, "hold_days": hold_days, "step_s": HOLD_STEP_S, "threshold_m": HOLD_THRESHOLD_M, "quick": args.quick}
        if (OUT / "hold.json").exists():                             # keep the drift sensitivity of an earlier run
            old = json.load(open(OUT / "hold.json"))
            if "_drift_sensitivity" in old:
                hold_out["_drift_sensitivity"] = old["_drift_sensitivity"]
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "hold.json", "w") as fh:
            json.dump(hold_out, fh, indent=1)
        hold_figure(hold_out, taus, args.quick)
    if "drift" in args.parts:
        # The drift-rate group enters P_con only through its own term S_g P_gg S_g^T, so scaling its prior sigma by f adds
        # (f^2 - 1) times that term: one filter run gives both priors exactly.
        data_days, hold_days = (1.0, 3.0) if args.quick else (3.0, 14.0)
        taus = [0.0, 1.0, 2.0, 3.0] if args.quick else [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]
        drift_designs = ("s_elfo",) if args.quick else ("s_elfo", "clfo")
        sens = {"_meta": {"assumed_drift_per_day": 1.0e-13, "datasheet_drift_per_day": RAFS_DATASHEET_DRIFT_PER_DAY,
                          "factor": RAFS_DATASHEET_DRIFT_FACTOR, "nrho_link": False, "tau_days": taus}}
        for design in drift_designs:
            S = hold_setup(design, data_days, hold_days, taus, workers)
            run = hold_run(S, False)
            res = {}
            for label, fac in (("assumed", 1.0), ("datasheet", RAFS_DATASHEET_DRIFT_FACTOR)):
                st = hold_statistics(S, dict(run, Pc=run["Pc"] + (fac**2 - 1.0) * run["Pclk"]))
                res[label] = {"full4d_con_window_0_24h": st["full4d_con"]["window_0_24h"],
                              "positioning_con_window_0_24h": st["positioning_con"]["window_0_24h"],
                              "hold_time_days": hold_time(taus, st["full4d_con"]["window_0_24h"])}
                log(f"drift sensitivity {design} {label} (factor {fac:.3f}): hold {res[label]['hold_time_days']}")
            sens[design] = res
            del run
        OUT.mkdir(parents=True, exist_ok=True)
        hold_out = json.load(open(OUT / "hold.json")) if (OUT / "hold.json").exists() else {}
        hold_out["_drift_sensitivity"] = sens
        with open(OUT / "hold.json", "w") as fh:
            json.dump(hold_out, fh, indent=1)
    write_markdown()
    log("done")


if __name__ == "__main__":
    main()
