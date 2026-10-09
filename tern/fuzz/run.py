"""Differential fuzzer: random well-typed programs, interpreter vs compiled, compared exactly.

    uv run python -m tern.fuzz -n 200 --seed 1 --jobs 3            # default feature set
    uv run python -m tern.fuzz -n 500 --preset rotate --minutes 20  # cycle through PRESETS
    uv run python -m tern.fuzz --features int,logic,control -n 50
    uv run python -m tern.fuzz --mode gc -n 50                      # compiled with TERN_GC_STRESS=1
    uv run python -m tern.fuzz --mode threads -n 50                 # parallel features, TERN_THREADS=1/2/8
    uv run python -m tern.fuzz --show 17 --features int             # print the program for a seed
    uv run python -m tern.fuzz --repro fuzz/findings/<dir>/min.tern # rerun one reproducer

See docs/fuzzing.md.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from . import gen as G

# generated programs may draw random numbers without rand_seed: fix the default seed so the
# interpreter (in-process) and the compiled program (inherits the environment) draw the same
os.environ.setdefault("TERN_SEED", "0")

ROOT = Path(__file__).resolve().parents[2]
FINDINGS = ROOT / "fuzz" / "findings"

PRESETS = {
    "default": G.DEFAULT,
    "int": ["int", "control"],
    "logic": ["int", "logic", "control"],
    "float": ["int", "float", "control", "funcs"],
    "funcs": ["int", "logic", "control", "funcs", "recursion", "closures", "generics"],
    "lists": ["int", "logic", "control", "funcs", "lists", "closures"],
    "strings": ["int", "logic", "control", "funcs", "strings", "lists"],
    "tvec": ["int", "logic", "control", "tvec"],
    "numbers": ["int", "control", "numbers", "float"],
    "types": ["int", "logic", "control", "funcs", "types", "option", "generics"],
    "parallel": ["int", "logic", "float", "control", "funcs", "parallel", "lists"],
    "tasks": ["int", "control", "funcs", "tasks"],
    "loops": ["int", "logic", "control", "funcs", "for", "lists", "strings", "tvec", "closures"],
    "maps": ["int", "logic", "control", "funcs", "maps", "strings", "option", "for"],
    "try": ["int", "logic", "control", "funcs", "option", "try", "types", "for"],
    "errors": G.DEFAULT + ["errors"],
    "all": list(G.FEATURES),
}
ROTATE = ["default", "default", "loops", "maps", "try", "int", "logic", "float", "funcs", "lists", "strings", "tvec", "numbers",
          "types", "parallel", "errors", "tasks", "all"]

INTERP_TIMEOUT = 15
RUN_TIMEOUT = 15
POS = re.compile(r"^(?:[^:\n]*\.tern:)?\d+:\d+: ")


class Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise Timeout()


def run_interp(src, timeout=INTERP_TIMEOUT):
    """(stdout, exit code, error message) from the interpreter; exit code None on a timeout,
    'crash' (with the traceback as message) when the interpreter itself raised."""
    from tern.interp import Interpreter
    from tern.runtime import TernError
    out = []
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        Interpreter(out=out.append).run(src)
        res = (out, 0, "")
    except Timeout:
        res = (out, None, "timeout")
    except TernError as e:
        res = (out, 1, str(e))  # "line:col: message"; compiled errors carry positions too
    except RecursionError:
        res = (out, "crash", "RecursionError")
    except Exception as e:  # an interpreter bug
        res = (out, "crash", f"{type(e).__name__}: {e}")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    return "".join(line + "\n" for line in res[0]), res[1], res[2]


def check(src):
    """None if the compiler's checker accepts src, else the error text."""
    from tern.compiler import Checker, load_program
    from tern.runtime import TernError
    try:
        Checker().program(load_program(src, None))
        return None
    except TernError as e:
        return str(e)
    except RecursionError:
        return "RecursionError"
    except Exception as e:
        return f"checker crash: {type(e).__name__}: {e}"


def build(src, exe):
    """None on success, else (kind, message)."""
    from tern.compiler import build as tbuild
    from tern.runtime import TernError
    try:
        tbuild(src, exe)
        return None
    except TernError as e:
        return ("build-error", str(e))
    except subprocess.CalledProcessError as e:
        return ("asm-error", str(e)[:300])
    except Exception as e:
        return ("build-crash", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")


def run_exe(exe, env_extra=None, timeout=RUN_TIMEOUT):
    env = dict(os.environ, **(env_extra or {}))
    try:
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout, env=env,
                           errors="replace")
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return out, None, "timeout"
    msg = ""
    for line in r.stderr.splitlines():
        if line.startswith("error: "):
            msg = line[len("error: "):]
            break
    if r.returncode < 0:
        msg = f"signal {-r.returncode}: {r.stderr.strip()[-300:]}"
    return r.stdout, r.returncode, msg


def mode_envs(mode):
    if mode == "gc":
        return [{"TERN_GC_STRESS": "1"}]
    if mode == "threads":
        return [{"TERN_THREADS": "1"}, {"TERN_THREADS": "2"}, {"TERN_THREADS": "8"}]
    return [{}]


def compare(src, mode="normal", workdir=None):
    """Run src both ways. Returns (status, info): status 'ok', 'skip' (invalid program or
    interpreter timeout) or a mismatch kind; info describes both sides."""
    err = check(src)
    if err is not None:
        kind = "checker-crash" if err.startswith("checker crash") else "invalid"
        return kind, {"check": err}
    want = run_interp(src)
    if want[1] is None:
        return "skip", {"interp": "timeout"}
    if want[1] == "crash":
        return "interp-crash", {"interp": want}
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        exe = Path(tmp) / "prog"
        b = build(src, exe)
        if b is not None:
            return b[0], {"build": b[1], "interp": want}
        for env in mode_envs(mode):
            got = run_exe(exe, env)
            info = {"env": env, "interp": want, "compiled": got}
            if got[1] is None:
                stress = env.get("TERN_GC_STRESS", os.environ.get("TERN_GC_STRESS", "0")) not in ("", "0")
                if stress and run_exe(exe, {"TERN_GC_STRESS": "0"})[1] is not None:
                    return "skip", info  # a collection per allocation is just slow; normal run finishes
                return "compiled-timeout", info
            if isinstance(got[1], int) and got[1] < 0:
                return "compiled-signal", info
            if got[0] != want[0]:
                return "stdout", info
            if got[1] != want[1]:
                return "exit", info
            if got[2] != want[2]:
                return "errmsg", info
    return "ok", {}


def first_diff(a, b):
    al, bl = a.splitlines(), b.splitlines()
    for i in range(max(len(al), len(bl))):
        x = al[i] if i < len(al) else "<missing>"
        y = bl[i] if i < len(bl) else "<missing>"
        if x != y:
            return i, x, y
    return None


def describe(kind, info):
    if kind in ("stdout",):
        d = first_diff(info["interp"][0], info["compiled"][0])
        return f"line {d[0] + 1}: interpreter {d[1]!r} vs compiled {d[2]!r}" if d else kind
    if kind == "exit":
        return f"exit interpreter {info['interp'][1]} ({info['interp'][2]}) vs compiled {info['compiled'][1]} ({info['compiled'][2]})"
    if kind == "errmsg":
        return f"error interpreter {info['interp'][2]!r} vs compiled {info['compiled'][2]!r}"
    if kind in ("build-error", "asm-error", "build-crash"):
        return info["build"].splitlines()[0][:300]
    if kind == "interp-crash":
        return info["interp"][2][:300]
    if kind == "checker-crash":
        return info["check"][:300]
    if kind in ("compiled-timeout", "compiled-signal"):
        return f"{kind} {info['compiled'][2][:200]}"
    return kind


def signature(kind, info):
    """What a minimized program must keep reproducing."""
    if kind in ("build-error", "build-crash", "checker-crash", "interp-crash"):
        text = info.get("build") or info.get("check") or info["interp"][2]
        first = text.splitlines()[0] if text else ""
        return kind, re.sub(r"'[^']*'|\b[a-z]+\d+\b|\d+", "_", POS.sub("", first))[:80]
    if kind == "errmsg":
        return kind, re.sub(r"\d+", "_", info["interp"][2] + " | " + info["compiled"][2])[:120]
    return kind, None


def save_finding(seed, features, mode, src, kind, info, min_src=None, min_info=None, tests=0):
    FINDINGS.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((min_src or src).encode()).hexdigest()[:8]
    d = FINDINGS / f"{kind}-s{seed}-{key}"
    d.mkdir(exist_ok=True)
    (d / "orig.tern").write_text(src)
    if min_src:
        (d / "min.tern").write_text(min_src)
    meta = {"seed": seed, "features": features, "mode": mode, "kind": kind, "summary": describe(kind, info),
            "min_summary": describe(kind, min_info) if min_info else None, "minimize_tests": tests,
            "rerun": f"uv run python -m tern.fuzz --repro {d.relative_to(ROOT)}/min.tern --mode {mode}"}
    (d / "info.json").write_text(json.dumps(meta, indent=2) + "\n")
    return d


def one(job):
    """Worker: generate, compare, minimize on a mismatch. Returns a result dict."""
    seed, features, mode, size, minimize, min_seconds, avoid = job
    t0 = time.time()
    tree, src, g = G.generate(seed, features, size, avoid)
    kind, info = compare(src, mode)
    res = {"seed": seed, "features": features, "mode": mode, "kind": kind, "lines": src.count("\n"),
           "secs": 0.0}
    if kind == "invalid":
        res["detail"] = info["check"][:200]
    elif kind not in ("ok", "skip"):
        res["detail"] = describe(kind, info)
        min_src = min_info = None
        tests = 0
        if minimize:
            from .minimize import minimize as mz
            sig = signature(kind, info)

            def interesting(s):
                k, inf = compare(s, mode)
                return k == kind and signature(k, inf) == sig, inf
            min_src, min_info, tests = mz(tree, g, interesting, max_seconds=min_seconds)
        d = save_finding(seed, features, mode, src, kind, info, min_src, min_info, tests)
        res["dir"] = str(d.relative_to(ROOT))
        res["min_lines"] = min_src.count("\n") if min_src else None
    res["secs"] = round(time.time() - t0, 2)
    return res


def features_for(args, i):
    if args.features:
        return [f.strip() for f in args.features.split(",") if f.strip()], args.features
    if args.preset == "rotate":
        name = ROTATE[i % len(ROTATE)]
    else:
        name = args.preset
    return PRESETS[name], name


def mode_for(args, preset_name):
    if args.mode == "mixed":
        if preset_name == "parallel":
            return "threads"
        return "normal"
    return args.mode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-n", type=int, default=100, help="number of programs")
    p.add_argument("--seed", type=int, default=0, help="first seed (program i uses seed + i)")
    p.add_argument("--jobs", type=int, default=3, help="worker processes (default 3: the machine is shared)")
    p.add_argument("--features", help="comma-separated feature flags (see --list); overrides --preset")
    p.add_argument("--preset", default="default", help=f"one of {', '.join(PRESETS)} or 'rotate'")
    p.add_argument("--mode", default="normal", choices=["normal", "gc", "threads", "mixed"],
                   help="gc: compiled with TERN_GC_STRESS=1; threads: TERN_THREADS=1,2,8; mixed: threads for the parallel preset")
    p.add_argument("--size", type=int, default=40, help="top-level statements per program")
    p.add_argument("--minutes", type=float, default=0, help="stop submitting new programs after this long")
    p.add_argument("--no-minimize", action="store_true")
    p.add_argument("--min-seconds", type=float, default=600, help="time limit per minimization")
    p.add_argument("--max-findings", type=int, default=40, help="stop minimizing after this many findings")
    p.add_argument("--list", action="store_true", help="list feature flags and presets")
    p.add_argument("--show", type=int, metavar="SEED", help="print the program for SEED and exit")
    p.add_argument("--repro", metavar="FILE", help="compare one .tern file and print both outputs")
    p.add_argument("--log", help="append one JSON line per program to this file")
    p.add_argument("--avoid", default="", help="comma-separated known issues to steer around (see --list), or 'all'")
    args = p.parse_args(argv)
    avoid = tuple(G.KNOWN) if args.avoid == "all" else tuple(a for a in args.avoid.split(",") if a)

    if args.list:
        for k, v in G.FEATURES.items():
            print(f"{k:10} {'(off by default) ' if k in G.DEFAULT_OFF else ''}{v}")
        print()
        for k, v in PRESETS.items():
            print(f"{k:10} {','.join(v)}")
        print()
        for k, v in G.KNOWN.items():
            print(f"--avoid {k}: {v}")
        return 0
    if args.show is not None:
        feats, _ = features_for(args, 0)
        print(G.generate(args.show, feats, args.size, avoid)[1], end="")
        return 0
    if args.repro:
        src = Path(args.repro).read_text()
        kind, info = compare(src, args.mode)
        print(f"result: {kind}")
        if kind != "ok":
            print(describe(kind, info))
            for k in ("interp", "compiled"):
                if k in info:
                    o = info[k]
                    print(f"--- {k}: exit {o[1]} {o[2]!r}\n{o[0]}", end="")
        return 0 if kind in ("ok", "skip") else 1

    jobs = []
    for i in range(args.n):
        feats, name = features_for(args, i)
        jobs.append((args.seed + i, feats, mode_for(args, name), args.size, not args.no_minimize, args.min_seconds,
                     avoid))
    t0 = time.time()
    stats = {}
    findings = []
    log = open(args.log, "a") if args.log else None
    minimized = 0
    ex = ProcessPoolExecutor(max_workers=args.jobs)
    pending = {}
    it = iter(jobs)
    done = False
    results = []  # results of jobs rerun in isolation after a worker died

    def submit():
        nonlocal done
        if done:
            return
        if args.minutes and time.time() - t0 > args.minutes * 60:
            done = True
            return
        job = next(it, None)
        if job is None:
            done = True
            return
        if minimized >= args.max_findings:
            job = job[:4] + (False,) + job[5:]
        pending[ex.submit(one, job)] = job

    def isolate(suspects):
        """A worker process died (a crash in the interpreter or the runtime it loads): rerun
        the jobs that were in flight one per process to find the culprit."""
        for job in suspects:
            with ProcessPoolExecutor(max_workers=1) as solo:
                try:
                    results.append(solo.submit(one, job).result())
                except BrokenProcessPool:
                    results.append({"seed": job[0], "features": job[1], "mode": job[2], "kind": "worker-crash",
                                    "detail": "the worker process died running this program (in the interpreter?)"})

    for _ in range(args.jobs * 2):
        submit()
    while pending or results:
        if results:
            r = results.pop()
        else:
            fut = next(as_completed(pending))
            job = pending.pop(fut)
            try:
                r = fut.result()
            except BrokenProcessPool:
                suspects = [job] + list(pending.values())
                pending.clear()
                ex.shutdown(wait=False, cancel_futures=True)
                ex = ProcessPoolExecutor(max_workers=args.jobs)
                isolate(suspects)
                for _ in range(args.jobs * 2):
                    submit()
                continue
            except Exception as e:
                r = {"kind": "runner-error", "detail": repr(e)}
        stats[r["kind"]] = stats.get(r["kind"], 0) + 1
        if log:
            log.write(json.dumps(r) + "\n")
            log.flush()
        if r["kind"] not in ("ok", "skip", "invalid"):
            findings.append(r)
            if r.get("min_lines") is not None:
                minimized += 1
            print(f"FINDING {r['kind']} seed={r.get('seed')} {r.get('detail', '')[:160]} -> {r.get('dir')}",
                  flush=True)
        elif r["kind"] == "invalid":
            print(f"generator produced an ill-typed program (seed {r['seed']}): {r.get('detail')}", flush=True)
        submit()
        total = sum(stats.values())
        if total % 25 == 0:
            print(f"[{time.time() - t0:.0f}s] {total} programs: {stats}", flush=True)
    ex.shutdown()
    print(f"done: {sum(stats.values())} programs in {time.time() - t0:.0f}s: {stats}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
