"""Pre-merge check: tests, GC-stress tests, model forward check, benchmarks, history.

    uv run python scripts/check.py               # what this branch's changes can affect (tiers, below)
    uv run python scripts/check.py --full        # everything, whatever changed
    uv run python scripts/check.py --quick       # only the normal pytest run
    uv run python scripts/check.py --no-bench    # skip benchmarks
    uv run python scripts/check.py --no-stress   # skip the TERN_GC_STRESS=1 run
    uv run python scripts/check.py --stress-all  # GC-stress every compiled test, not a sample
    uv run python scripts/check.py --stress-fraction 0.2 --stress-seed 7   # another sample / repeat one
    uv run python scripts/check.py --full-stress # GC-stress every test, not only compiled ones
    uv run python scripts/check.py --no-history  # don't append to benchmarks/history.jsonl
    uv run python scripts/check.py --real-ckpt   # also the tests that load trained checkpoints from runs/
    uv run python scripts/check.py --shard 2/4   # the 2nd quarter of the selected test files (CI's parallel jobs)

Tiers (scripts/affected.py): the files this branch changes against the merge base with origin/main (plus
uncommitted and untracked ones; TERN_CHECK_BASE=<ref> measures from that commit instead, as CI does) choose how
much runs.
  full      a change to the language, runtime or compilers (tern/), the test harness (tests/conftest.py,
            tests/nogpu/) or the dependencies (pyproject.toml, uv.lock); a run on main; --full. Every step below.
  targeted  only the test files the changes reach (imports, references by name, directories they glob, the
            experiment's own tests); every compiled test among them is GC-stressed; no forward check, no benchmarks.
  none      nothing reaches a test (docs, results tables): no tests run, the check passes.
`uv run python scripts/affected.py --why` shows the selection and how each test file was reached.

The GC-stress pass runs only the tests that the normal pass saw run a compiled program
(tests/conftest.py records it; TERN_GC_STRESS affects nothing else), and new or unrecorded tests.
By default it runs a random sample of those (STRESS_FRACTION, 5%), plus every compiled test in a test
file this branch changes (against the merge base with origin/main) and every new or unrecorded test;
the seed is printed and recorded in benchmarks/history.jsonl, so `--stress-seed N` repeats a sample.
--stress-all stresses every compiled test; a failing normal pass, or --full-stress, stresses everything.

Steps print one PASS / FAIL / SKIP line each; the exit code is 1 if any step failed.
Every subprocess runs with a hard timeout (its whole process group is killed).

Forward check: examples/forward.tern is compiled natively and run with its output paths
(program arguments) pointed at a temp dir (data/check/forward/ is only read), and its 20 generated tokens must equal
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
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import affected  # noqa: E402  (scripts/affected.py: the tiers)
FORWARD_SRC = REPO / "examples" / "forward.tern"
FORWARD_DATA = REPO / "data" / "check" / "forward"
FORWARD_REF = REPO / "tests" / "data" / "forward_tokens_ref.npy"
HISTORY = REPO / "benchmarks" / "history.jsonl"

PYTEST_TIMEOUT = int(os.environ.get("TERN_CHECK_PYTEST_TIMEOUT", 900))  # (CI's 2-core runners need longer)
STRESS_TIMEOUT = int(os.environ.get("TERN_CHECK_STRESS_TIMEOUT", 1800))
STRESS_FRACTION = 0.05  # the default share of compiled tests in the GC-stress pass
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

def changed_test_files():
    """Test files this branch changes: against affected.base() (the merge base with origin/main, or
    TERN_CHECK_BASE), plus uncommitted changes. Empty on main itself or when git can't tell."""
    base = affected.base()
    out = (git("diff", "--name-only", base, "--", "tests") if base else "") + "\n" + git("diff", "--name-only", "HEAD", "--", "tests")
    return {f for f in out.split() if f.endswith(".py")}


def stress_skip_list(record_dir, skip_file, fraction=1.0, seed=None, always=()):
    """From the normal pass's record (tests/conftest.py): the tests that ran no compiled program
    ("python") or only ones with TERN_GC_STRESS set explicitly ("pinned"), written to skip_file.
    The stress pass can't change their outcome. Tests missing from the record are kept.
    fraction < 1: of the compiled tests, keep a random share (random.Random(seed)) plus those in the files
    `always` (paths relative to the repository); skip the rest."""
    kinds = {}
    for f in Path(record_dir).glob("*.json"):
        kinds.update(json.loads(f.read_text()))
    skip = {n for n, k in kinds.items() if k in ("python", "pinned")}
    compiled = sorted(n for n, k in kinds.items() if k == "compiled")
    sampled = compiled
    if fraction < 1:
        rng = random.Random(seed)
        forced = [n for n in compiled if n.split("::")[0] in always]
        rest = [n for n in compiled if n.split("::")[0] not in always]
        picked = rng.sample(rest, round(len(rest) * fraction)) if rest else []
        sampled = sorted(forced + picked)
        skip |= set(compiled) - set(sampled)
    Path(skip_file).write_text("".join(n + "\n" for n in sorted(skip)))
    counts = {k: sum(1 for v in kinds.values() if v == k) for k in ("compiled", "pinned", "python")}
    counts["sampled"] = len(sampled)
    return counts


def step_pytest(stress, record_dir=None, skip_file=None, tests=None):
    """record_dir: the normal pass records which tests run compiled code; skip_file: the stress
    pass deselects the tests listed there (stress_skip_list); tests: the test files to run (None: all)."""
    env = dict(os.environ)
    if stress:
        env["TERN_GC_STRESS"] = "1"
        if skip_file:
            env["TERN_STRESS_SKIP"] = str(skip_file)
    elif record_dir:
        env["TERN_TEST_RECORD"] = str(record_dir)
    t0 = time.perf_counter()
    try:
        code, out = run([sys.executable, "-m", "pytest", "-q", *(tests or ["tests"])],
                        STRESS_TIMEOUT if stress else PYTEST_TIMEOUT, env)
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
    detail = f"{m['passed']} passed, {m['failed']} failed, {m['errors']} errors, {m['skipped']} skipped"
    if skip_file and not counts.get("deselected"):  # (under xdist the summary doesn't count them)
        counts["deselected"] = len(Path(skip_file).read_text().splitlines())
    if counts.get("deselected"):
        m["deselected"] = counts["deselected"]
        detail += f", {m['deselected']} deselected (no compiled run to stress)"
    detail += f" in {dur:.1f}s"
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


def forward_program():
    """examples/forward.tern printing `BENCH <decoder steps> <ns>` for the decoding (prompt +
    generation, model load excluded). Paths come from its arguments (forward_args)."""
    src = FORWARD_SRC.read_text()
    first_step = "let logits = step(prompt[0], 0)"
    save = "save_ints("
    if first_step not in src or save not in src:
        raise RuntimeError("examples/forward.tern changed shape; cannot insert timing")
    src = src.replace(first_step, "let bench_t0 = clock_ns()\n" + first_step, 1)
    i = src.index(save)
    return src[:i] + 'print("BENCH", pos, clock_ns() - bench_t0)\n' + src[i:]


def forward_args(tmp):
    """model, prompt (read from data/check/forward/), tokens and logits outputs (in tmp)."""
    return [str(FORWARD_DATA / "model.npz"), str(FORWARD_DATA / "prompt.npy"),
            str(Path(tmp) / "tern_tokens.npy"), str(Path(tmp) / "tern_logits.npy")]


def step_forward(tmp, bench_runs):
    """Build and run the forward program; check its tokens. Returns timing runs for the bench."""
    if not (FORWARD_DATA / "model.npz").exists() or not (FORWARD_DATA / "prompt.npy").exists():
        return "SKIP", f"no model data in {rel(FORWARD_DATA)} (run `uv run python -m phase0.check_forward`, or symlink data/)", {}, []
    try:
        exe = build(forward_program(), tmp, "forward")
    except (RuntimeError, Timeout) as e:
        return "FAIL", str(e), {}, []
    timings = []
    for k in range(bench_runs):
        try:
            code, out = run([str(exe), *forward_args(tmp)], FORWARD_TIMEOUT)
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
    # passed + deselected: the stress pass deselects the tests without a compiled run
    (("tests", "stress", ("passed", "deselected")), "stress tests covered", "higher", None),
    (("tests", "normal", "duration_s"), "pytest seconds", "lower", REGRESSION),
    (("tests", "stress", "duration_s"), "stress pytest seconds", "lower", REGRESSION),
    (("forward_tokens_per_s",), "forward tokens/s", "higher", REGRESSION),
    (("collatz_s",), "collatz seconds", "lower", REGRESSION),
]


def get(d, path):
    """The value at path; a tuple as the last key sums those keys (missing ones count 0)."""
    for k in path:
        if isinstance(k, tuple):
            if not isinstance(d, dict) or d.get(k[0]) is None:
                return None
            return sum(d.get(i) or 0 for i in k)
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
        same = (lambda e: True) if path[:2] != ("tests", "stress") else \
            (lambda e, f=get(entry, ("tests", "stress", "fraction")) or 1.0:
             (get(e, ("tests", "stress", "fraction")) or 1.0) == f)  # a sample vs a full pass isn't a regression
        if path[0] == "tests":  # (test counts only between runs of one tier; entries before tiers were full)
            same = (lambda e, s=same, t=entry.get("tier", "full"): s(e) and e.get("tier", "full") == t
                    and (t == "full" or e.get("test_files") == entry.get("test_files")))
        prev = next(((e, get(e, path)) for e in reversed(history) if get(e, path) is not None and same(e)), None)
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
    ap.add_argument("--full", action="store_true", help="the full tier whatever changed: every test, forward, benchmarks")
    ap.add_argument("--quick", action="store_true", help="only the normal pytest run")
    ap.add_argument("--no-bench", action="store_true", help="skip benchmarks")
    ap.add_argument("--no-stress", action="store_true", help="skip the TERN_GC_STRESS=1 pytest run")
    ap.add_argument("--full-stress", action="store_true",
                    help="GC-stress every test, not only those the normal pass saw run compiled code")
    ap.add_argument("--stress-all", action="store_true",
                    help="GC-stress every test that runs compiled code, not a random sample")
    ap.add_argument("--stress-fraction", type=float, default=STRESS_FRACTION,
                    help=f"share of the compiled tests to GC-stress (default {STRESS_FRACTION}); 1 = all")
    ap.add_argument("--stress-seed", type=int, default=None, help="seed of the sample (default: random)")
    ap.add_argument("--no-history", action="store_true", help="don't append to benchmarks/history.jsonl")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="run only the K-th of N shards of the selected test files (1-based; CI's parallel jobs)")
    ap.add_argument("--real-ckpt", action="store_true",
                    help="also run the tests that load trained checkpoints from runs/ (TERN_REAL_CKPT=1; slow, GPU)")
    args = ap.parse_args()
    if args.real_ckpt:
        os.environ["TERN_REAL_CKPT"] = "1"
    changed = affected.changed_files()
    if args.full:
        tier, tests, why = "full", [], {"": ["--full"]}
    else:
        tier, tests, why = affected.select(changed)
    if args.shard and tier != "none":
        k, n = map(int, args.shard.split("/"))
        tests = affected.shard(tests or affected.all_tests(), k, n)
        if not tests:
            tier = "none"
    stress = not (args.quick or args.no_stress)
    fraction = 1.0 if args.stress_all or args.full_stress else min(max(args.stress_fraction, 0.0), 1.0)
    if tier == "targeted":
        fraction = 1.0  # (a few test files: stress all their compiled tests)
    seed = args.stress_seed if args.stress_seed is not None else random.randrange(1 << 20)
    forward = not args.quick and tier == "full"
    bench = not (args.quick or args.no_bench) and tier == "full"

    results = {}

    def report(name, status, detail):
        results[name] = status
        print(f"{status:4}  {name:16} {detail}", flush=True)

    entry = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "flags": [f for f, on in (("quick", args.quick), ("no-bench", args.no_bench), ("no-stress", args.no_stress),
                                  ("full-stress", args.full_stress), ("stress-all", args.stress_all),
                                  ("real-ckpt", args.real_ckpt), ("full", args.full)) if on],
        "tier": tier,
        "shard": args.shard,
        "tests": {},
    }
    print(f"check: {entry['branch']} @ {entry['commit']}{' (dirty)' if entry['dirty'] else ''}", flush=True)
    if tier == "full" and not args.shard:
        print(f"tier: full ({why[''][0]})\n", flush=True)
    else:
        print(f"tier: {tier} ({len(changed)} changed files reach {len(tests)} test files; --full for everything)"
              + (f", shard {args.shard}" if args.shard else ""), flush=True)
        for t in tests:
            print(f"      {t}", flush=True)
        print(flush=True)
        entry["test_files"] = len(tests)
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="tern-check-record-") as rec:
        if tier == "none":
            report("pytest", "SKIP", "no test reaches the changed files (tier none)")
            report("pytest gc-stress", "SKIP", "tier none")
        else:
            record = None if args.full_stress or not stress else Path(rec) / "record"
            status, detail, m = step_pytest(stress=False, record_dir=record, tests=tests)
            report("pytest", status, detail)
            entry["tests"]["normal"] = m
            if stress:
                skip_file = None
                sample = {"fraction": 1.0}
                if record is not None and status == "PASS":  # (after a failure: stress everything)
                    skip_file = Path(rec) / "stress-skip.txt"
                    always = changed_test_files() if fraction < 1 else set()
                    kinds = stress_skip_list(record, skip_file, fraction, seed, always)
                    print(f"      {kinds['compiled']} tests run compiled code, {kinds['pinned']} only with "
                          f"TERN_GC_STRESS set, {kinds['python']} none", flush=True)
                    if fraction < 1:
                        sample = {"fraction": fraction, "seed": seed, "sampled": kinds["sampled"],
                                  "changed_files": len(always)}
                        print(f"      stress sample: {kinds['sampled']} of {kinds['compiled']} compiled tests "
                              f"({fraction:.0%}, seed {seed}; every test in {len(always)} changed test files; "
                              f"--stress-all for all, --stress-seed {seed} to repeat)", flush=True)
                if tests and skip_file and kinds["sampled"] == 0:
                    report("pytest gc-stress", "SKIP", "no selected test runs compiled code")
                else:
                    status, detail, m = step_pytest(stress=True, skip_file=skip_file, tests=tests)
                    report("pytest gc-stress", status, detail)
                    entry["tests"]["stress"] = {**m, **sample}
            else:
                report("pytest gc-stress", "SKIP", "--quick / --no-stress")

    with tempfile.TemporaryDirectory(prefix="tern-check-") as tmp:
        timings = []
        if forward:
            status, detail, m, timings = step_forward(tmp, BENCH_RUNS if bench else 1)
            report("forward", status, detail)
        else:
            report("forward", "SKIP", "--quick" if args.quick else f"tier {tier} (--full runs it)")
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
            why_not = "--quick / --no-bench" if args.quick or args.no_bench else f"tier {tier} (--full runs it)"
            report("bench forward", "SKIP", why_not)
            report("bench collatz", "SKIP", why_not)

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
