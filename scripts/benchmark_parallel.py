"""Benchmark of the parallel reference arcs: one task per satellite (A), two passes over (satellite, segment) (B), and a
full scenario run with both methods (C).

Usage (repo root):  python3 scripts/benchmark_parallel.py [--quick]

Workload A: 16 arcs (8 S-ELFO + 8 CLFO satellites), 6 h, 60 s grid, 531 sensitivities each (gravity degrees 21-30, lunar
orientation, Earth and Sun offsets, k2, SRP scale), one ``odts.reference_arc`` per task: the path of ``arc_method="single"``.
Workload B: the same arcs through the two passes of ``odts.reference_arcs`` (pass 1 one task per arc, pass 2 one task per
arc and 6 h segment). B is run twice per worker count: instrumented (the private task functions of ``odts`` in a pool of this
script, to record per-task CPU time and memory) and as the public ``odts.reference_arcs`` call (wall time and identity).
Workload C: ``run_scenario("s_elfo", "A1+A3", n_sats=6, data_days=1, predict_hours=6)`` with arc_method single and two_pass.
Workers: A and B 1, 4, 8, 12, 16; C 1, 6, 12. (--quick: 4 arcs of 2 h, 25 sensitivities, workers 1, 2, 4; no C.)
In the instrumented runs even one worker is a pool process, so that every run can be killed after 10 minutes.

Recorded per run: wall time, speedup against one worker, worker PIDs, per-task CPU time and peak RSS (A, B), per-PID CPU
percentage and RSS sampled with ``ps`` every second, total CPU / wall (cores kept busy), load average before and after, and
bitwise identity against the one-worker run (SHA-256 of the output arrays). Output: results/benchmark/benchmark.md and .json
(benchmark_quick.* with --quick). Progress goes to stderr.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from lunar_odts import gravity as G
from lunar_odts import odts as O
from lunar_odts import parameters as P
from lunar_odts import reference_orbits as RO
from lunar_odts import scenario as SC
from lunar_odts import spice
from lunar_odts.forces import ForceModel

OUT = Path(__file__).resolve().parents[1] / "results" / "benchmark"
STEP = 60.0
RUN_TIMEOUT_S = 600
LOAD_LIMIT, LOAD_WAIT_S = 2.0, 1800
_SPEC: dict = {}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class RunTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise RunTimeout(f"run exceeded {RUN_TIMEOUT_S} s")


# ---------------------------------------------------------------------------------------------
# Machine state
# ---------------------------------------------------------------------------------------------
def children_of(pid):
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pcpu=,rss="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        f = line.split()
        if len(f) == 4 and int(f[1]) == pid:
            rows.append((int(f[0]), float(f[2]), int(f[3]) / 1024.0))
    return rows


class Sampler:
    """Samples CPU% and RSS [MiB] of every child of this process once per second."""

    def __init__(self):
        self.samples: dict[int, list] = {}
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        me = os.getpid()
        while not self._stop.is_set():
            try:
                for pid, cpu, rss in children_of(me):
                    self.samples.setdefault(pid, []).append((cpu, rss))
            except Exception:
                pass
            self._stop.wait(1.0)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join()

    def summary(self):
        return {str(pid): {"ps_cpu_mean_pct": float(np.mean([s[0] for s in v])), "ps_rss_max_mib": float(max(s[1] for s in v)),
                           "n_samples": len(v)} for pid, v in self.samples.items()}


def wait_for_quiet_machine():
    waited = 0.0
    while os.getloadavg()[0] > LOAD_LIMIT and waited < LOAD_WAIT_S:
        log(f"load average {os.getloadavg()[0]:.1f} > {LOAD_LIMIT}: waiting (waited {waited / 60:.0f} min of {LOAD_WAIT_S / 60:.0f})")
        time.sleep(120.0)
        waited += 120.0
    log(f"starting at load average {os.getloadavg()[0]:.1f} (waited {waited / 60:.0f} min)")
    return waited


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# Workloads A and B
# ---------------------------------------------------------------------------------------------
def build(n_arcs, hours, gravity_degrees):
    field = G.GravityField.load(100)
    with spice.kernel_set("de440"):
        force = ForceModel.from_spice(RO.DEFAULT_ET0, RO.DEFAULT_ET0 + 2 * 86400.0, n_max=20, field=field.truncated(30))
    lo, hi = gravity_degrees
    params = [P.gravity_parameter(k, n, m) for n in range(lo, hi + 1) for m in range(n + 1) for k in ("C", "S") if not (k == "S" and m == 0)]
    if hi >= 30:
        params += P.pa_rotation_parameters() + P.earth_offset_parameters() + P.sun_offset_parameters()
        params += [P.k2_parameter(), P.srp_scale_parameter()]
    half = n_arcs // 2
    xs = list(RO.reference_states("s_elfo", RO.DEFAULT_ET0, n_sats=8, n_planes=4))[:half]
    xs += list(RO.reference_states("clfo", RO.DEFAULT_ET0, n_sats=8, n_planes=4))[:n_arcs - half]
    et = RO.DEFAULT_ET0 + np.arange(0.0, hours * 3600.0 + 1.0, STEP)
    return force, params, xs, et


def _timed(fn, *a):
    t0, c0 = time.perf_counter(), time.process_time()
    out = fn(*a)
    c1, t1 = time.process_time(), time.perf_counter()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    div = 2**20 if platform.system() == "Darwin" else 1024.0       # ru_maxrss: bytes on macOS, kB on Linux
    return out, {"pid": os.getpid(), "wall": t1 - t0, "cpu": c1 - c0, "maxrss_mib": ru.ru_maxrss / div}


def task_single(i):
    sp = _SPEC
    arc, info = _timed(O.reference_arc, sp["force"], sp["xs"][i], sp["et"], sp["params"], sp["segment_s"])
    info["hash"] = digest(arc.states, arc.phi_step, arc.psi_step)
    info["job"] = i
    return info


def task_pass1(i):
    out, info = _timed(O._arc_states_task, i)
    info["hash"], info["job"] = digest(out), i
    return info, out


def task_pass2(job):
    out, info = _timed(O._arc_segment_task, job)
    info["hash"], info["job"] = digest(*out), list(job)
    return info, out


def run_pool(func, jobs, nw):
    """Run ``func`` over ``jobs`` in a fork pool of ``nw`` processes with ps sampling; killed after RUN_TIMEOUT_S."""
    pool = mp.get_context("fork").Pool(nw)
    try:
        with Sampler() as smp:
            t0 = time.perf_counter()
            res = pool.map_async(func, jobs, chunksize=1).get(timeout=RUN_TIMEOUT_S)
            wall = time.perf_counter() - t0
    finally:
        pool.terminate()
        pool.join()
    return res, wall, smp.summary()


def per_pid(infos, ps):
    d: dict[str, dict] = {}
    for r in infos:
        e = d.setdefault(str(r["pid"]), {"tasks": 0, "cpu_s": 0.0, "wall_busy_s": 0.0, "maxrss_mib": 0.0})
        e["tasks"] += 1
        e["cpu_s"] += r["cpu"]
        e["wall_busy_s"] += r["wall"]
        e["maxrss_mib"] = max(e["maxrss_mib"], r["maxrss_mib"])
    for pid, s in ps.items():
        if pid in d:
            d[pid].update(s)
    return d


def finish(kind, nw, infos, wall, ps, la0, extra=None):
    cpu = sum(r["cpu"] for r in infos)
    rec = {"workload": kind, "workers": nw, "wall_s": wall, "cpu_total_s": cpu, "cores_busy": cpu / wall,
           "n_tasks": len(infos), "task_wall_max_s": max(r["wall"] for r in infos), "task_wall_min_s": min(r["wall"] for r in infos),
           "task_wall_sum_s": sum(r["wall"] for r in infos), "loadavg_before": la0, "loadavg_after": os.getloadavg(),
           "per_pid": per_pid(infos, ps), "hashes": [r["hash"] for r in infos]}
    rec.update(extra or {})
    return rec


def run_A(nw, n_arcs):
    la0 = os.getloadavg()
    infos, wall, ps = run_pool(task_single, list(range(n_arcs)), nw)
    return finish("A", nw, infos, wall, ps, la0)


def run_B_instrumented(nw, n_arcs, segment_s, kind):
    la0 = os.getloadavg()
    sp = _SPEC
    O._ARC_SPEC.clear()
    O._ARC_SPEC.update(force=sp["force"], x0=[np.asarray(x, float) for x in sp["xs"]], et=sp["et"], rtol=1e-12, state_rtol=1e-12)
    r1, w1, ps1 = run_pool(task_pass1, list(range(n_arcs)), nw)
    O._ARC_SPEC.update(states=[r[1] for r in r1], params=[tuple(sp["params"])] * n_arcs)
    L = int(round(segment_s / STEP))
    n = len(sp["et"])
    jobs = [(i, k0, min(k0 + L, n - 1)) for i in range(n_arcs) for k0 in range(0, n - 1, L)]
    r2, w2, ps2 = run_pool(task_pass2, jobs, nw)
    O._ARC_SPEC.clear()
    infos1, infos2 = [r[0] for r in r1], [r[0] for r in r2]
    rec = finish(kind, nw, infos1 + infos2, w1 + w2, {**ps1, **ps2}, la0,
                 {"pass1_wall_s": w1, "pass2_wall_s": w2, "pass1_tasks": len(infos1), "pass2_tasks": len(infos2),
                  "pass1_task_wall_max_s": max(r["wall"] for r in infos1), "pass2_task_wall_max_s": max(r["wall"] for r in infos2),
                  "pass2_task_wall_mean_s": float(np.mean([r["wall"] for r in infos2])),
                  "pass1_cores_busy": sum(r["cpu"] for r in infos1) / w1, "pass2_cores_busy": sum(r["cpu"] for r in infos2) / w2})
    return rec


def run_B_public(nw, segment_s, kind):
    la0 = os.getloadavg()
    sp = _SPEC
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(RUN_TIMEOUT_S)
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        with Sampler() as smp:
            t0 = time.perf_counter()
            arcs = O.reference_arcs(sp["force"], sp["xs"], sp["et"], [tuple(sp["params"])] * len(sp["xs"]), segment_s, workers=nw)
            wall = time.perf_counter() - t0
    finally:
        signal.alarm(0)
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    hashes = [digest(a.states, a.phi_step, a.psi_step) for a in arcs]
    cpu_children = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
    return {"workload": kind + "_public", "workers": nw, "wall_s": wall, "loadavg_before": la0, "loadavg_after": os.getloadavg(),
            "children_cpu_s": cpu_children, "per_pid_ps": smp.summary(), "hashes": hashes}, hashes


# ---------------------------------------------------------------------------------------------
# Workload C
# ---------------------------------------------------------------------------------------------
def run_C(method, nw):
    la0 = os.getloadavg()
    me = os.getpid()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(RUN_TIMEOUT_S)
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    c0 = time.process_time()
    try:
        with Sampler() as smp:
            t0 = time.perf_counter()
            res = SC.run_scenario("s_elfo", "A1+A3", n_sats=6, data_days=1.0, predict_hours=6.0, workers=nw, arc_method=method)
            wall = time.perf_counter() - t0
    finally:
        signal.alarm(0)
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_children = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
    cpu_total = cpu_children + (time.process_time() - c0)
    rt = dict(res.meta["runtime_s"])
    rt["setup_and_measurements"] = rt["total"] - rt["arcs"] - rt["filter"] - rt["prediction"] - rt["representation"]
    rec = {"workload": "C", "arc_method": method, "workers": nw, "wall_s": wall, "phase_s": rt, "cpu_total_s": cpu_total,
           "cores_busy": cpu_total / wall, "loadavg_before": la0, "loadavg_after": os.getloadavg(),
           "peak_rss_mib": res.meta["peak_rss_mib"], "per_pid_ps": smp.summary(), "pid_main": me,
           "hash": digest(res.P_x, res.P_con, *[res.contrib[k] for k in sorted(res.contrib)])}
    return rec, res


# ---------------------------------------------------------------------------------------------
def leftovers():
    """Processes other than this one that are children of it or python processes running this script."""
    me = os.getpid()
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    found = []
    for ln in out.splitlines():
        f = ln.split(None, 2)
        if len(f) < 3 or int(f[0]) == me:
            continue
        exe = os.path.basename(f[2].split()[0])
        if exe == "ps":
            continue
        if int(f[1]) == me or (exe.startswith("python") and "benchmark_parallel" in f[2]):
            found.append(ln.strip())
    return found


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(r) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="4 arcs of 2 h with 25 sensitivities, workers 1 2 4, no scenario run")
    args = ap.parse_args()
    SC.limit_threads(1)          # before any pool is created: workers inherit the cap
    q = args.quick
    n_arcs, hours, degs = (4, 2.0, (2, 4)) if q else (16, 6.0, (21, 30))
    wk = [1, 2, 4] if q else [1, 4, 8, 12, 16]
    wk_c = [] if q else [1, 6, 12]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_quick" if q else ""
    waited = 0.0 if q else wait_for_quiet_machine()
    load_start = os.getloadavg()
    force, params, xs, et = build(n_arcs, hours, degs)
    _SPEC.update(force=force, params=params, xs=xs, et=et, segment_s=min(21600.0, hours * 3600.0))
    log(f"{n_arcs} arcs of {hours} h, {len(params)} sensitivities, cpu_count {os.cpu_count()}")
    runs: list[dict] = []
    ref = {}
    status = {}

    def guarded(name, fn):
        try:
            return fn()
        except (RunTimeout, mp.TimeoutError) as e:
            status[name] = f"killed: {e}"
            log(name, status[name])
        except Exception as e:                                     # a failed run is recorded, the others go on
            status[name] = f"failed: {e!r}"
            log(name, status[name])
        return None

    seg_b = [(_SPEC["segment_s"], "B"), (3600.0 if not q else 1800.0, "B1")]
    runners = {"A": lambda nw: run_A(nw, n_arcs)}
    for seg, kind in seg_b:
        runners[kind] = (lambda seg, kind: lambda nw: run_B_instrumented(nw, n_arcs, seg, kind))(seg, kind)
    for kind in runners:
        for nw in wk:
            rec = guarded(f"{kind}{nw}", lambda: runners[kind](nw))
            if rec is None:
                continue
            ref.setdefault(kind, rec)
            rec["speedup"] = ref[kind]["wall_s"] / rec["wall_s"]
            rec["bitwise_identical_vs_1_worker"] = rec["hashes"] == ref[kind]["hashes"]
            runs.append(rec)
            log(f"{kind} workers {nw:2d}: wall {rec['wall_s']:6.1f} s speedup {rec['speedup']:.2f} cores busy {rec['cores_busy']:.2f} "
                f"identical {rec['bitwise_identical_vs_1_worker']} load {rec['loadavg_before'][0]:.1f}")
    for seg, kind in seg_b:
        pub_ref = None
        for nw in wk:
            got = guarded(f"{kind}pub{nw}", lambda: run_B_public(nw, seg, kind))
            if got is None:
                continue
            rec, hashes = got
            pub_ref = pub_ref or (rec, hashes)
            rec["speedup"] = pub_ref[0]["wall_s"] / rec["wall_s"]
            rec["bitwise_identical_vs_1_worker"] = hashes == pub_ref[1]
            runs.append(rec)
            log(f"{kind} public workers {nw:2d}: wall {rec['wall_s']:6.1f} s speedup {rec['speedup']:.2f} identical {rec['bitwise_identical_vs_1_worker']}")
    crefs, cres = {}, {}
    for method in ("single", "two_pass"):
        for nw in wk_c:
            got = guarded(f"C{method}{nw}", lambda: run_C(method, nw))
            if got is None:
                continue
            rec, res = got
            crefs.setdefault(method, rec)
            cres.setdefault(method, res)
            rec["speedup"] = crefs[method]["wall_s"] / rec["wall_s"]
            rec["bitwise_identical_vs_1_worker"] = rec["hash"] == crefs[method]["hash"]
            runs.append(rec)
            log(f"C {method} workers {nw:2d}: wall {rec['wall_s']:6.1f} s speedup {rec['speedup']:.2f} identical {rec['bitwise_identical_vs_1_worker']} "
                f"phases { {k: round(v, 1) for k, v in rec['phase_s'].items()} }")
    c_diff = None
    if "single" in cres and "two_pass" in cres:
        a, b = cres["two_pass"].P_con, cres["single"].P_con
        c_diff = float(max(np.linalg.norm(a[i, j, k] - b[i, j, k]) / np.linalg.norm(b[i, j, k])
                           for i in range(a.shape[0]) for j in range(a.shape[1]) for k in range(a.shape[2])))
    left = leftovers()
    info = {"machine": "Apple M3 Pro, 12 cores (6 performance + 6 efficiency)", "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0], "numpy": np.__version__, "blas_threads_per_process": 1, "quick": q,
            "workload": {"n_arcs": n_arcs, "hours": hours, "step_s": STEP, "n_sensitivities": len(params), "segment_s": {k: v for v, k in [(sg, kd) for sg, kd in seg_b]}, "segments_per_arc": {kd: int(np.ceil((len(et) - 1) / round(sg / STEP))) for sg, kd in seg_b}},
            "load_average_at_start": load_start, "waited_for_quiet_s": waited, "status": status, "scenario_P_con_two_pass_vs_single_max_rel": c_diff,
            "leftover_processes": left}
    for r in runs:
        r.pop("hashes", None)
    (OUT / f"benchmark{tag}.json").write_text(json.dumps({"info": info, "runs": runs}, indent=1, default=float))
    (OUT / f"benchmark{tag}.md").write_text(render(info, runs))
    log("leftover processes:", left or "none")


def render(info, runs):
    w = info["workload"]
    L = [f"# Benchmark: parallel reference arcs{' (quick mode)' if info['quick'] else ''}", "",
         f"Machine: {info['machine']} ({info['platform']}), Python {info['python']}, numpy {info['numpy']}, one BLAS thread per process. "
         f"Workload A/B: {w['n_arcs']} arcs of {w['hours']:g} h on a {w['step_s']:g} s grid, {w['n_sensitivities']} sensitivities each, "
         f"{w['segments_per_arc']['B']} (B) or {w['segments_per_arc']['B1']} (B1) segments per arc (B: arcs as one segment of {w['segment_s']['B'] / 3600:g} h, the benchmark of the single path; B1: segments of {w['segment_s']['B1'] / 3600:g} h). Load average (1 min) at start: {info['load_average_at_start'][0]:.1f} "
         f"(waited {info['waited_for_quiet_s'] / 60:.0f} min for it to fall below 2). Every run: wall clock, load average (1 min) before and after, "
         "bitwise identity against the one-worker run of the same workload. Runs are single measurements, not averages; the load column "
         "shows what else was running.", ""]
    if info["status"]:
        L += ["Runs not completed: " + "; ".join(f"{k}: {v}" for k, v in info["status"].items()), ""]
    for kind, title in (("A", "Workload A: one task per satellite (`reference_arc`, the `arc_method=\"single\"` path)"),
                        ("B", "Workload B: two passes, segments as long as the arc (one pass-2 task per arc; private task functions, instrumented)"),
                        ("B1", "Workload B1: two passes, short segments (many pass-2 tasks per arc; private task functions, instrumented)")):
        rs = [r for r in runs if r["workload"] == kind]
        if not rs:
            continue
        head = ["workers", "wall [s]", "speedup", "CPU total [s]", "cores busy", "longest task [s]", "load before/after", "identical", "worker PIDs", "max task RSS [MiB]"]
        rows = []
        for r in rs:
            pids = r["per_pid"]
            rows.append([str(r["workers"]), f"{r['wall_s']:.1f}", f"{r['speedup']:.2f}", f"{r['cpu_total_s']:.1f}", f"{r['cores_busy']:.2f}",
                         f"{r['task_wall_max_s']:.2f}", f"{r['loadavg_before'][0]:.1f} / {r['loadavg_after'][0]:.1f}",
                         str(r["bitwise_identical_vs_1_worker"]), str(len(pids)), f"{max(v['maxrss_mib'] for v in pids.values()):.0f}"])
        L += [f"## {title}", "", md_table(head, rows), ""]
        if kind != "A":
            head = ["workers", "pass 1 wall [s]", "pass 1 longest task [s]", "pass 2 wall [s]", "pass 2 tasks", "pass 2 longest task [s]", "pass 2 mean task [s]", "pass 2 cores busy"]
            rows = [[str(r["workers"]), f"{r['pass1_wall_s']:.1f}", f"{r['pass1_task_wall_max_s']:.2f}", f"{r['pass2_wall_s']:.1f}", str(r["pass2_tasks"]),
                     f"{r['pass2_task_wall_max_s']:.2f}", f"{r['pass2_task_wall_mean_s']:.2f}", f"{r['pass2_cores_busy']:.2f}"] for r in rs]
            L += ["Phases of workload B:", "", md_table(head, rows), ""]
        top = rs[-1]
        L += [f"Per-PID detail of the {top['workers']}-worker run (tasks, CPU time of the tasks, mean `ps` CPU%, peak RSS from `ps`):", "",
              md_table(["PID", "tasks", "task CPU [s]", "ps CPU mean [%]", "ps RSS max [MiB]"],
                       [[p, str(v["tasks"]), f"{v['cpu_s']:.1f}", f"{v.get('ps_cpu_mean_pct', float('nan')):.0f}", f"{v.get('ps_rss_max_mib', float('nan')):.0f}"]
                        for p, v in top["per_pid"].items()]), ""]
    for kind in ("B", "B1"):
        rs = [r for r in runs if r["workload"] == kind + "_public"]
        if not rs:
            continue
        L += [f"## Workload {kind} through the public `odts.reference_arcs` (end to end, including assembly and pickling)", "",
              md_table(["workers", "wall [s]", "speedup", "children CPU [s]", "load before/after", "identical to 1 worker"],
                       [[str(r["workers"]), f"{r['wall_s']:.1f}", f"{r['speedup']:.2f}", f"{r['children_cpu_s']:.1f}",
                         f"{r['loadavg_before'][0]:.1f} / {r['loadavg_after'][0]:.1f}", str(r["bitwise_identical_vs_1_worker"])] for r in rs]), ""]
    rs = [r for r in runs if r["workload"] == "C"]
    if rs:
        ph = ["setup_and_measurements", "arcs", "filter", "prediction", "representation"]
        L += ["## Workload C: `run_scenario` for S-ELFO with Earth + crosslinks (6 satellites, 1 d of data, 6 h of prediction)", "",
              md_table(["arc_method", "workers", "wall [s]", "speedup"] + [p.replace("_", " ") + " [s]" for p in ph] + ["cores busy", "main RSS / max child RSS [MiB]", "load before/after", "identical"],
                       [[r["arc_method"], str(r["workers"]), f"{r['wall_s']:.1f}", f"{r['speedup']:.2f}"] + [f"{r['phase_s'][p]:.1f}" for p in ph]
                        + [f"{r['cores_busy']:.2f}", f"{r['peak_rss_mib']['main']:.0f} / {r['peak_rss_mib']['children_max']:.0f}",
                           f"{r['loadavg_before'][0]:.1f} / {r['loadavg_after'][0]:.1f}", str(r["bitwise_identical_vs_1_worker"])] for r in rs]), "",
              "Speedup is against the one-worker run of the same method. The filter and prediction phases are serial; the representation "
              "phase uses the pool (cutoffs x satellites tasks). "
              + (f"Largest relative difference of P_con between the two methods (all cutoffs, satellites and ages, Frobenius): {info['scenario_P_con_two_pass_vs_single_max_rel']:.2e}."
                 if info["scenario_P_con_two_pass_vs_single_max_rel"] is not None else ""), ""]
    L += ["Processes left behind after the script: " + ("; ".join(info["leftover_processes"]) if info["leftover_processes"] else "none (checked with ps at the end)") + ".", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
