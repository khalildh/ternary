"""Choose how a whole program runs, by measurement (docs/adapt.md, LANGUAGE.md §34).

    uv run python -m tern.tune prog.tern [--runs 3] [--timeout 600] [-- program args]
    uv run python -m tern.run prog.tern [-- program args]        # runs it the way prog.tune.json chose

Ink selects a lowering (JavaScript, Wasm, WebGPU) per checked program from measurements. tern has two engines
(the interpreter, which defines the semantics, and the native ARM64 compiler) and, inside a compiled program,
choices the compiler or the runtime can make: the proved rewrite pass (TERN_RULES, measured per rewrite with
TERN_RULES_MEASURE) and the backend of every `auto` loop (TERN_BACKEND: chosen per loop by timing, or forced to
seq / cpu / gpu). `tune` runs the program in each available configuration on the given arguments, `runs` times:

- **The reference** is the interpreter's output. A configuration whose output differs on any run is rejected
  (that would be a bug: every configuration means the same program), and the record says so.
- **The choice** is the accepted configuration with the lowest best time (wall clock of the whole run, process
  start included, as a user would see it).
- **The evidence** goes to prog.tune.json: the source's sha256, the arguments, the machine, every configuration
  with its times and verdict, the reference output's sha256, and the choice. `tern.run` replays the choice (after
  checking the source hash: a changed program needs `tune` again); it does not measure.

Native configurations need clang on Apple Silicon; elsewhere they are listed as unavailable.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import parser as P
from .rules import native_available

ROOT = Path(__file__).resolve().parent.parent


class Config:
    def __init__(self, engine, backend=None, rules=None):
        self.engine, self.backend, self.rules = engine, backend, rules

    @property
    def name(self):
        parts = [self.engine]
        if self.rules:
            parts.append(f"rules={self.rules}")
        if self.backend:
            parts.append(f"backend={self.backend}")
        return " ".join(parts)

    def env(self):
        env = {}
        if self.backend:
            env["TERN_BACKEND"] = self.backend
        if self.rules:
            env["TERN_RULES"] = "default"
            if self.rules == "measured":
                env["TERN_RULES_MEASURE"] = "1"
        return env

    def to_json(self):
        return {"engine": self.engine, "backend": self.backend, "rules": self.rules}

    @staticmethod
    def from_json(d):
        return Config(d["engine"], d.get("backend"), d.get("rules"))


def uses_auto(src):
    p = P.Parser(src)
    p.program()
    return getattr(p, "uses_auto", False)


def configs(src, native):
    """The configurations to try: backends only matter with `auto` loops, rules only natively."""
    backends = [None, "seq", "cpu", "gpu"] if uses_auto(src) else [None]
    out = [Config("interp", b) for b in backends]
    if native:
        for rules in (None, "default", "measured"):
            out += [Config("native", b, rules) for b in backends]
    return out


def run_config(cfg, path, args, timeout):
    """(stdout, seconds) of one run of the program in configuration cfg (raises on failure)."""
    env = {**os.environ, **cfg.env()}
    if cfg.engine == "interp":
        start = time.perf_counter()
        r = subprocess.run([sys.executable, "-m", "tern", str(path), *args], capture_output=True, text=True,
                           timeout=timeout, env=env, cwd=ROOT)
        seconds = time.perf_counter() - start
    else:
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "prog"
            b = subprocess.run([sys.executable, "-c", "import sys; from tern.compiler import build; "
                                "build(open(sys.argv[1]).read(), sys.argv[2], sys.argv[1])", str(path), str(exe)],
                               capture_output=True, text=True, env=env, cwd=ROOT, timeout=timeout)
            if b.returncode != 0:
                raise RuntimeError(f"build failed: {b.stderr.strip()[-300:]}")
            start = time.perf_counter()
            r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=timeout, env=env)
            seconds = time.perf_counter() - start
    if r.returncode != 0:
        raise RuntimeError(f"exit {r.returncode}: {r.stderr.strip()[-300:]}")
    return r.stdout, seconds


run_fn = run_config  # (tests replace it)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tune(path, args=(), runs=3, timeout=600, native=None, out=None):
    """Measure every configuration, write the record (path.tune.json, or out) and return it."""
    path = Path(path)
    src = path.read_text()
    native = native_available() if native is None else native
    ref_out, _ = run_fn(Config("interp"), path, list(args), timeout)
    rows = []
    for cfg in configs(src, native):
        times, verdict, why = [], True, ""
        try:
            for _ in range(runs):
                o, t = run_fn(cfg, path, list(args), timeout)
                times.append(round(t, 6))
                if o != ref_out:
                    verdict, why = False, "output differs from the interpreter's (the reference)"
                    break
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
            verdict, why = False, f"failed: {e}"
        rows.append({"config": cfg.to_json(), "name": cfg.name, "seconds": times, "accepted": verdict, "why": why})
    if not native:
        rows.append({"config": {"engine": "native"}, "name": "native", "seconds": [], "accepted": False,
                     "why": "unavailable: needs clang on Apple Silicon"})
    ok = [r for r in rows if r["accepted"] and r["seconds"]]
    best = min(ok, key=lambda r: min(r["seconds"])) if ok else None
    record = {
        "program": str(path), "source_sha256": sha(src), "args": list(args), "runs": runs,
        "machine": {"system": platform.system(), "machine": platform.machine(), "node": platform.node()},
        "reference": {"engine": "interp", "output_sha256": sha(ref_out)},
        "candidates": rows,
        "chosen": None if best is None else {**best["config"], "name": best["name"], "best_seconds": min(best["seconds"])},
    }
    dest = Path(out) if out else path.with_suffix(".tune.json")
    dest.write_text(json.dumps(record, indent=2) + "\n")
    return record


def chosen(path):
    """The Config prog.tune.json chose for path, or None (no record, or the source changed since)."""
    path = Path(path)
    rec_path = path.with_suffix(".tune.json")
    try:
        rec = json.loads(rec_path.read_text())
    except (OSError, ValueError):
        return None, "no prog.tune.json: run `python -m tern.tune` first"
    if rec.get("source_sha256") != sha(path.read_text()):
        return None, f"{rec_path.name} was made for another version of the program: run tern.tune again"
    if not rec.get("chosen"):
        return None, f"{rec_path.name} chose nothing (no configuration was accepted)"
    return Config.from_json(rec["chosen"]), ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=600)
    argv = sys.argv[1:]
    prog_args = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    rec = tune(a.file, prog_args, a.runs, a.timeout)
    for r in rec["candidates"]:
        t = f"{min(r['seconds']):.3f}s" if r["seconds"] else "-"
        print(f"{'ok ' if r['accepted'] else 'no '} {r['name']:<34} {t:>9}  {r['why']}")
    c = rec["chosen"]
    print(f"chosen: {c['name']} ({c['best_seconds']:.3f}s), written to {Path(a.file).with_suffix('.tune.json')}"
          if c else "chosen: nothing")
    sys.exit(0 if c else 1)


if __name__ == "__main__":
    main()
