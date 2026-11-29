#!/usr/bin/env python3
"""Run every experiment script in order, then the summary generator.

Order: frames_time, crosslink_observability, sise_vs_age (builds the cached runs), error_budget (also writes the design comparison),
clock_cadence, then ``make_summary.py``.  error_budget reads the runs cached by sise_vs_age, so sise_vs_age must precede it.

Each script runs as a child process in its own process group with ``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS``, ``MKL_NUM_THREADS`` and
``VECLIB_MAXIMUM_THREADS`` set to 1 (the environment form of ``lunar_odts.scenario.limit_threads(1)``; the scripts call that function too).  A child that
exceeds its timeout is killed together with its process group.  The final table lists script, status and run time; the exit status is non-zero if any
script failed or timed out.  Scripts that depend on a failed one still run (they use whatever is on disk) and the table says so.

Usage (repository root)::

    python3 scripts/run_all.py                 # full runs: hours
    python3 scripts/run_all.py --quick         # reduced runs: minutes per script (passes --quick to every experiment script)
    python3 scripts/run_all.py --timeout 7200  # per-script timeout in seconds (default 6 h full, 1 h quick)
    python3 scripts/run_all.py --only frames_time crosslink_observability    # a subset, in the fixed order
    python3 scripts/run_all.py --timeout-for clock_cadence=43200

``make_summary.py`` always reads the full-run outputs in ``results/`` (the quick runs write to separate files), so after ``--quick`` the summary is
regenerated from the last full run.  Progress goes to stderr; the table to stdout.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
# (key, file, takes --quick)
STEPS = [
    ("frames_time", "frames_time.py", True),
    ("crosslink_observability", "crosslink_observability.py", True),
    ("sise_vs_age", "sise_vs_age.py", True),
    ("error_budget", "error_budget.py", True),
    ("clock_cadence", "clock_cadence.py", True),
    ("summary", "make_summary.py", False),
]
DEPENDS = {"error_budget": ("sise_vs_age",), "summary": ("frames_time", "crosslink_observability", "sise_vs_age", "error_budget", "clock_cadence")}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
DEFAULT_TIMEOUT_FULL = 6 * 3600.0
DEFAULT_TIMEOUT_QUICK = 3600.0


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def child_env():
    env = dict(os.environ)
    for v in THREAD_VARS:
        env[v] = "1"
    src = str(ROOT / "src")
    sib = str(ROOT.parent / "lunar-gnss-sim")
    env["PYTHONPATH"] = os.pathsep.join([p for p in (src, sib, env.get("PYTHONPATH", "")) if p])
    return env


def kill_group(proc):
    """Terminate the child's process group, then kill it if it does not exit within 10 s."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_step(key, fname, quick_flag, quick, timeout):
    cmd = [sys.executable, str(SCRIPTS / fname)] + (["--quick"] if (quick and quick_flag) else [])
    log(f"[run_all] {key}: {' '.join(cmd[1:])} (timeout {timeout:.0f} s)")
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=child_env(), start_new_session=True)
    try:
        rc = proc.wait(timeout=timeout)
        status = "ok" if rc == 0 else f"failed (exit {rc})"
    except subprocess.TimeoutExpired:
        kill_group(proc)
        status = f"timeout after {timeout:.0f} s (killed)"
    except KeyboardInterrupt:
        kill_group(proc)
        raise
    return status, time.time() - t0


def fmt_time(s):
    s = int(round(s))
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="pass --quick to every experiment script")
    ap.add_argument("--timeout", type=float, default=None, help="per-script timeout [s] (default 21600 full, 3600 quick)")
    ap.add_argument("--timeout-for", action="append", default=[], metavar="KEY=SECONDS", help="timeout of one step (a step name, e.g. clock_cadence, or summary)")
    ap.add_argument("--only", nargs="*", default=None, choices=[k for k, _, _ in STEPS], help="run only these steps (fixed order)")
    args = ap.parse_args(argv)
    base = args.timeout if args.timeout is not None else (DEFAULT_TIMEOUT_QUICK if args.quick else DEFAULT_TIMEOUT_FULL)
    per = {}
    for item in args.timeout_for:
        k, _, v = item.partition("=")
        per[k] = float(v)
    rows = []
    status_of = {}
    for key, fname, qf in STEPS:
        if args.only is not None and key not in args.only:
            continue
        status, dt = run_step(key, fname, qf, args.quick, per.get(key, base))
        note = ""
        bad = [d for d in DEPENDS.get(key, ()) if d in status_of and status_of[d] != "ok"]
        if bad:
            note = f" (ran with outputs of failed step(s): {', '.join(bad)})"
        status_of[key] = status
        rows.append((fname, status + note, dt))
    print("\n| script | status | run time [h:mm:ss] |")
    print("|---|---|---|")
    for f, s, dt in rows:
        print(f"| scripts/{f} | {s} | {fmt_time(dt)} |")
    print(f"| total | | {fmt_time(sum(r[2] for r in rows))} |")
    failed = [f for f, s, _ in rows if not s.startswith("ok")]
    if failed:
        log(f"[run_all] FAILED: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
