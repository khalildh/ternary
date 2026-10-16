"""Whole-program configuration choice by measurement (tern/tune.py, tern/run.py) and measured rewrites
(TERN_RULES_MEASURE, tern/rules.py): the candidates, the reference check, the record, its replay; native runs and
timings simulated where this machine can't build native code (docs/adapt.md, LANGUAGE.md §34)."""

import json
import subprocess
import sys
from pathlib import Path


from tern import rules as R
from tern import tune as T
from tern.interp import Interpreter

ROOT = Path(__file__).resolve().parent.parent

AUTO_PROG = """let n = 60
let steps = ints_zeros(n)
auto parallel for i in 0..n {
    let c = i + 1
    let s = 0
    while c != 1 {
        if c % 2 == 0 { c = c / 2 } else { c = 3 * c + 1 }
        s = s + 1
    }
    steps[i] = s
}
print(steps[26], steps[n - 1])
"""


def test_configs():
    assert [c.name for c in T.configs("print(1)\n", native=False)] == ["interp"]
    names = [c.name for c in T.configs(AUTO_PROG, native=True)]
    assert names[:4] == ["interp", "interp backend=seq", "interp backend=cpu", "interp backend=gpu"]
    assert "native rules=measured backend=gpu" in names and len(names) == 16
    assert T.Config("native", "cpu", "measured").env() == {"TERN_BACKEND": "cpu", "TERN_RULES": "default",
                                                           "TERN_RULES_MEASURE": "1"}


def test_tune_and_replay(tmp_path):
    prog = tmp_path / "p.tern"
    prog.write_text(AUTO_PROG)
    rec = T.tune(prog, runs=1, native=False)
    assert rec["chosen"]["engine"] == "interp"
    assert [r["accepted"] for r in rec["candidates"]] == [True, True, True, True, False]
    assert rec["candidates"][-1]["why"] == "unavailable: needs clang on Apple Silicon"
    saved = json.loads((tmp_path / "p.tune.json").read_text())
    assert saved["source_sha256"] == T.sha(AUTO_PROG) and saved["chosen"] == rec["chosen"]
    r = subprocess.run([sys.executable, "-m", "tern.run", str(prog)], capture_output=True, text=True, cwd=ROOT)
    assert r.stdout == "111 19\n" and r.stderr == "", r.stderr
    prog.write_text(AUTO_PROG + "print(2)\n")
    r = subprocess.run([sys.executable, "-m", "tern.run", str(prog)], capture_output=True, text=True, cwd=ROOT)
    assert r.stdout == "111 19\n2\n" and "made for another version of the program" in r.stderr


def test_tune_rejects_wrong_outputs(tmp_path, monkeypatch):
    prog = tmp_path / "p.tern"
    prog.write_text(AUTO_PROG)
    times = {"interp": 9.0, "native": 1.0, "native backend=seq": 0.5, "native backend=gpu": 0.2,
             "native rules=default": 0.4}

    def fake(cfg, path, args, timeout):
        if cfg.name == "native backend=gpu":
            return "something else\n", 0.2  # fastest, but not the same program: rejected
        if cfg.name == "native rules=measured backend=cpu":
            raise RuntimeError("exit 1: boom")
        return "111 19\n", times.get(cfg.name, 2.0)
    monkeypatch.setattr(T, "run_fn", fake)
    rec = T.tune(prog, runs=2, native=True)
    by = {r["name"]: r for r in rec["candidates"]}
    assert not by["native backend=gpu"]["accepted"] and "differs from the interpreter's" in by["native backend=gpu"]["why"]
    assert not by["native rules=measured backend=cpu"]["accepted"] and "boom" in by["native rules=measured backend=cpu"]["why"]
    assert rec["chosen"]["name"] == "native rules=default" and rec["chosen"]["best_seconds"] == 0.4


def test_bench_source_runs():
    old = ("Add", ("Mul", ("name", "a"), ("name", "b")), ("Mul", ("name", "a"), ("atom", 0)))
    new = ("Mul", ("name", "a"), ("Add", ("name", "b"), ("atom", 0)))
    src = R.bench_source(old, new, rounds=2)
    out = []
    Interpreter(out=out.append, argv=["5", "300"]).run(src)
    t0, t1, same = out[0].split()
    assert int(t0) > 0 and int(t1) > 0 and same == "true"


def test_measured_rewrites(monkeypatch):
    from test_prove import REWRITES, rewritten
    calls = []

    def fake(old, new):
        calls.append(R.show(new))
        if R.show(new) == "(a * (b + c))":
            return (100, 60)  # kept
        if R.show(new) == "v":
            return None  # can't measure: kept as it was
        return (100, 99)  # not faster: kept as it was
    monkeypatch.setattr(R, "measure_fn", fake)
    src = REWRITES
    import tern.rules as rules_mod
    orig_apply = rules_mod.apply
    monkeypatch.setattr(rules_mod, "apply", lambda *a, **k: orig_apply(*a, **{**k, "measured": True}))
    n, report, before, after, _ = rewritten(src)
    assert before == after
    text = "\n".join(report)
    assert n == 1, report
    assert "measured 100 ns -> 60 ns" in text
    assert "measured 100 ns -> 99 ns, not faster, kept the original" in text
    assert "not measured (needs the native compiler on Apple Silicon), kept the original" in text
    assert len(calls) == 4
