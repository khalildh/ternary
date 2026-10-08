"""Pre-merge check: tests, GC-stress tests, model forward check, benchmarks, history.

    uv run python scripts/check.py               # everything
    uv run python scripts/check.py --quick       # only the normal pytest run
    uv run python scripts/check.py --no-bench    # skip benchmarks
    uv run python scripts/check.py --no-stress   # skip the TERN_GC_STRESS=1 run
    uv run python scripts/check.py --no-history  # don't append to benchmarks/history.jsonl

Steps print one PASS / FAIL / SKIP line each; the exit code is 1 if any step failed.
Every subprocess runs with a hard timeout (its whole process group is killed).

Forward check: examples/forward.tern is compiled natively with its output paths pointed at
a temp dir (data/check/forward/ is only read), and its 20 generated tokens must equal
tests/data/forward_tokens_ref.npy (the interpreter's output). Needs data/check/forward/
(written by `uv run python -m phase0.check_forward`); skipped if it is missing.

Benchmarks are best-of-3 wall time on a shared, noisy machine. A run appends one JSON line to
benchmarks/history.jsonl and compares it with the latest earlier values; regressions (>15%
slower, fewer tests passing) are flagged as warnings, they do not fail the check.
"""

import argparse
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
FORWARD_SRC = REPO / "examples" / "forward.tern"
FORWARD_DATA = REPO / "data" / "check" / "forward"
FORWARD_REF = REPO / "tests" / "data" / "forward_tokens_ref.npy"
HISTORY = REPO / "benchmarks" / "history.jsonl"

PYTEST_TIMEOUT = 900
STRESS_TIMEOUT = 1800
BUILD_TIMEOUT = 300
FORWARD_TIMEOUT = 300
COLLATZ_TIMEOUT = 120
BENCH_RUNS = 3
REGRESSION = 0.15

COLLATZ_SRC = """\
fn collatz_steps(n) {
    let steps = 0
    while n != 1 {
        n = match n % 2 { 0 => n / 2, _ => 3 * n + 1 }
        steps = steps + 1
    }
    return steps
}
let i = 1
let total = 0
while i <= 1000000 {
    total = total + collatz_steps(abs(i % 1000) + 1)
    i = i + 1
}
print(total)
"""
COLLATZ_EXPECTED = "52396000"


class Timeout(Exception):
    pass


def run(cmd, timeout, env=None, cwd=REPO):
    """Run cmd, capturing output; on timeout kill its whole process group (xdist workers too)."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise Timeout(f"timed out after {timeout}s: {' '.join(map(str, cmd))}")
    return p.returncode, out


def rel(path):
    try:
        return path.relative_to(REPO)
    except ValueError:
        return path


def tail(text, n=15):
    return "\n".join("      " + line for line in text.rstrip().splitlines()[-n:])


# --- steps ----------------------------------------------------------------------------------
# Each returns (status, detail, metrics) with status in PASS / FAIL / SKIP.

def step_pytest(stress):
    env = dict(os.environ)
    if stress:
        env["TERN_GC_STRESS"] = "1"
    t0 = time.perf_counter()
    try:
        code, out = run([sys.executable, "-m", "pytest", "-q", "tests"], STRESS_TIMEOUT if stress else PYTEST_TIMEOUT, env)
    except Timeout as e:
        return "FAIL", str(e), {"duration_s": round(time.perf_counter() - t0, 2)}
    dur = time.perf_counter() - t0
    summary = [l for l in out.splitlines() if re.search(r"\d+ (passed|failed|error)", l)]
    counts = {}
    if summary:
        for n, kind in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected)", summary[-1]):
            counts[kind.rstrip("s") if kind.startswith("error") else kind] = int(n)
    m = {"passed": counts.get("passed", 0), "failed": counts.get("failed", 0),
         "errors": counts.get("error", 0), "skipped": counts.get("skipped", 0), "duration_s": round(dur, 2)}
    detail = f"{m['passed']} passed, {m['failed']} failed, {m['errors']} errors, {m['skipped']} skipped in {dur:.1f}s"
    if code != 0 or m["failed"] or m["errors"] or not m["passed"]:
        return "FAIL", detail + f" (exit {code})\n" + tail(out, 30), m
    return "PASS", detail, m


def build(src_text, tmp, name):
    src = Path(tmp) / f"{name}.tern"
    exe = Path(tmp) / name
    src.write_text(src_text)
    code, out = run([sys.executable, "-m", "tern.compiler", str(src), "-o", str(exe)], BUILD_TIMEOUT)
    if code != 0:
        raise RuntimeError(f"build of {name} failed (exit {code})\n" + tail(out))
    return exe


def forward_program(tmp):
    """examples/forward.tern reading data/check/forward/ by absolute path, writing to tmp, and
    printing `BENCH <decoder steps> <ns>` for the decoding (prompt + generation, model load excluded)."""
    src = FORWARD_SRC.read_text()
    for name in ("tern_tokens.npy", "tern_logits.npy"):
        old = f'"data/check/forward/{name}"'
        if old not in src:
            raise RuntimeError(f"examples/forward.tern no longer writes {old}")
        src = src.replace(old, json.dumps(str(Path(tmp) / name)))
    src = src.replace('"data/check/forward/', json.dumps(str(FORWARD_DATA) + "/")[:-1])
    first_step = "let logits = step(prompt[0], 0)"
    save = "save_ints("
    if first_step not in src or save not in src:
        raise RuntimeError("examples/forward.tern changed shape; cannot insert timing")
    src = src.replace(first_step, "let bench_t0 = clock_ns()\n" + first_step, 1)
    i = src.index(save)
    return src[:i] + 'print("BENCH", pos, clock_ns() - bench_t0)\n' + src[i:]


def step_forward(tmp, bench_runs):
    """Build and run the forward program; check its tokens. Returns timing runs for the bench."""
    if not (FORWARD_DATA / "model.npz").exists() or not (FORWARD_DATA / "prompt.npy").exists():
        return "SKIP", f"no model data in {rel(FORWARD_DATA)} (run `uv run python -m phase0.check_forward`, or symlink data/)", {}, []
    try:
        exe = build(forward_program(tmp), tmp, "forward")
    except (RuntimeError, Timeout) as e:
        return "FAIL", str(e), {}, []
    timings = []
    for k in range(bench_runs):
        try:
            code, out = run([str(exe)], FORWARD_TIMEOUT)
        except Timeout as e:
            return "FAIL", str(e), {}, timings
        if code != 0:
            return "FAIL", f"run {k + 1} exited {code}\n" + tail(out), {}, timings
        line = [l for l in out.splitlines() if l.startswith("BENCH")]
        if line:
            nums = re.findall(r"-?\d+", line[-1])
            timings.append((int(nums[0]), int(nums[1])))
        if k == 0:
            got = np.load(Path(tmp) / "tern_tokens.npy")
            ref = np.load(FORWARD_REF)
            if got.shape != ref.shape or not (got == ref).all():
                return "FAIL", f"tokens differ from {rel(FORWARD_REF)}:\n      got {got.tolist()}\n      ref {ref.tolist()}", {}, timings
    return "PASS", f"{len(ref)} tokens match {rel(FORWARD_REF)}", {"tokens": len(ref)}, timings


def step_bench_forward(timings):
    if not timings:
        return "FAIL", "no BENCH line in forward output", {}
    steps, ns = min(timings, key=lambda t: t[1] / t[0])
    tps = steps / (ns / 1e9)
    all_tps = ", ".join(f"{s / (n / 1e9):.1f}" for s, n in timings)
    return "PASS", f"{tps:.1f} tokens/s best of {len(timings)} ({all_tps}); {ns / steps / 1000:.0f} us/step", \
        {"forward_tokens_per_s": round(tps, 2), "forward_us_per_step": round(ns / steps / 1000, 1)}


def step_bench_collatz(tmp):
    try:
        exe = build(COLLATZ_SRC, tmp, "collatz")
    except (RuntimeError, Timeout) as e:
        return "FAIL", str(e), {}
    times = []
    for k in range(BENCH_RUNS):
        t0 = time.perf_counter()
        try:
            code, out = run([str(exe)], COLLATZ_TIMEOUT)
        except Timeout as e:
            return "FAIL", str(e), {}
        times.append(time.perf_counter() - t0)
        if code != 0 or out.strip() != COLLATZ_EXPECTED:
            return "FAIL", f"run {k + 1}: exit {code}, output {out.strip()!r}, expected {COLLATZ_EXPECTED}", {}
    best = min(times)
    return "PASS", f"{best:.3f}s best of {BENCH_RUNS} ({', '.join(f'{t:.3f}' for t in times)}), output {COLLATZ_EXPECTED}", \
        {"collatz_s": round(best, 4)}


# --- history --------------------------------------------------------------------------------

def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    except subprocess.TimeoutExpired:
        return ""


def load_history():
    if not HISTORY.exists():
        return []
    entries = []
    for line in HISTORY.read_text().splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return entries


# (key path, label, "higher" or "lower" is better, relative threshold or None for any drop)
COMPARE = [
    (("tests", "normal", "passed"), "tests passed", "higher", None),
    (("tests", "stress", "passed"), "stress tests passed", "higher", None),
    (("tests", "normal", "duration_s"), "pytest seconds", "lower", REGRESSION),
    (("tests", "stress", "duration_s"), "stress pytest seconds", "lower", REGRESSION),
    (("forward_tokens_per_s",), "forward tokens/s", "higher", REGRESSION),
    (("collatz_s",), "collatz seconds", "lower", REGRESSION),
]


def get(d, path):
    for k in path:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def compare(entry, history):
    """Compare each metric with its latest earlier value; return regression messages."""
    print("\nComparison with previous entries:")
    regressions = []
    for path, label, better, thresh in COMPARE:
        new = get(entry, path)
        prev = next(((e, get(e, path)) for e in reversed(history) if get(e, path) is not None), None)
        if new is None or prev is None:
            continue
        e, old = prev
        change = (new - old) / old if old else 0.0
        worse = (new < old) if better == "higher" else (new > old)
        bad = worse and (thresh is None or abs(change) > thresh)
        flag = "  REGRESSION" if bad else ""
        print(f"  {label:24} {old:>10} -> {new:<10} ({change:+.1%} vs {e.get('commit', '?')}){flag}")
        if bad:
            regressions.append(f"{label}: {old} -> {new} ({change:+.1%})")
    return regressions


# --- main -----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="only the normal pytest run")
    ap.add_argument("--no-bench", action="store_true", help="skip benchmarks")
    ap.add_argument("--no-stress", action="store_true", help="skip the TERN_GC_STRESS=1 pytest run")
    ap.add_argument("--no-history", action="store_true", help="don't append to benchmarks/history.jsonl")
    args = ap.parse_args()
    stress = not (args.quick or args.no_stress)
    forward = not args.quick
    bench = not (args.quick or args.no_bench)

    results = {}

    def report(name, status, detail):
        results[name] = status
        print(f"{status:4}  {name:16} {detail}", flush=True)

    entry = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "flags": [f for f, on in (("quick", args.quick), ("no-bench", args.no_bench), ("no-stress", args.no_stress)) if on],
        "tests": {},
    }
    print(f"check: {entry['branch']} @ {entry['commit']}{' (dirty)' if entry['dirty'] else ''}\n", flush=True)
    t_start = time.perf_counter()

    status, detail, m = step_pytest(stress=False)
    report("pytest", status, detail)
    entry["tests"]["normal"] = m
    if stress:
        status, detail, m = step_pytest(stress=True)
        report("pytest gc-stress", status, detail)
        entry["tests"]["stress"] = m
    else:
        report("pytest gc-stress", "SKIP", "--quick / --no-stress")

    with tempfile.TemporaryDirectory(prefix="tern-check-") as tmp:
        timings = []
        if forward:
            status, detail, m, timings = step_forward(tmp, BENCH_RUNS if bench else 1)
            report("forward", status, detail)
        else:
            report("forward", "SKIP", "--quick")
        if bench:
            if results["forward"] == "SKIP":
                report("bench forward", "SKIP", "no model data")
            elif results["forward"] == "FAIL":
                report("bench forward", "SKIP", "forward check failed")
            else:
                status, detail, m = step_bench_forward(timings)
                report("bench forward", status, detail)
                entry.update(m)
            status, detail, m = step_bench_collatz(tmp)
            report("bench collatz", status, detail)
            entry.update(m)
        else:
            report("bench forward", "SKIP", "--quick / --no-bench")
            report("bench collatz", "SKIP", "--quick / --no-bench")

    entry["steps"] = results
    failed = [n for n, s in results.items() if s == "FAIL"]
    entry["result"] = "FAIL" if failed else "PASS"
    entry["total_s"] = round(time.perf_counter() - t_start, 1)

    history = load_history()
    regressions = compare(entry, history) if history else []
    if not history:
        print("\nNo previous history entry to compare with.")
    if not args.no_history:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"Appended to {rel(HISTORY)}")

    print()
    for r in regressions:
        print(f"WARN  regression: {r}")
    if failed:
        print(f"RESULT: FAIL ({', '.join(failed)}) in {entry['total_s']}s. Do not merge or push.")
        sys.exit(1)
    print(f"RESULT: PASS in {entry['total_s']}s" + (f" with {len(regressions)} regression warning(s)" if regressions else ""))


if __name__ == "__main__":
    main()
