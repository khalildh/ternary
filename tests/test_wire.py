"""examples/wire: tern programs turned into exact ternary-weight nets. The tern tests (plain tern
vs the reference evaluator vs the compiled net; recover.tern's backward pass against finite
differences and small recoveries) pass interpreted and compiled, and the demo gives the same output
in both."""

import subprocess
import sys
from pathlib import Path

import pytest

from tern import target
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
WIRE = ROOT / "examples" / "wire"
native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def tern_test(name, *flags):
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / name)],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 failed" in r.stdout
    return r.stdout


def interpret_demo():
    r = subprocess.run([sys.executable, "-m", "tern", str(WIRE / "demo.tern")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_wire_interpreted():
    assert "9 passed" in tern_test("test_wire.tern")
    assert "4 passed" in tern_test("test_recover.tern")


def test_demo_interpreted():
    out = interpret_demo()
    assert "a > 4 ? 10 : 12: 4 layers, 5 operations, 16 nonzero trit weights" in out
    assert "gcd(12, 18) = 6" in out and "max 22" in out


def test_recover_bench_smoke():
    """The recovery benchmark runs (one trial of the comparison, a 2-layer net) and one scrambled
    trit of a >= b comes back exactly."""
    r = subprocess.run([sys.executable, "-m", "tern", str(WIRE / "recover_bench.tern"), "flip-gn", "1", "ge"],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "# ge: 2 layers, 6 wires, 3 operations, 22 live cells (22 in rows" in r.stdout
    assert "| ge | k=1 | flip-gn | 1/1 | 1/1 | 1/1 |" in r.stdout


def run_example(name):
    r = subprocess.run([sys.executable, "-m", "tern", str(WIRE / name)],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_proofs():
    """The gadget theorems prove when proofs.tern loads, and the builders compute those formulas."""
    out = run_example("proofs.tern")
    assert "10 theorems proved; 9 builders match their formulas on 162 inputs (w_ref and w_run)" in out
    assert "3 theorems about w_ref's loop on the circuits of w_max, w_ge, w_mul; wire builds exactly those " \
           "circuits, and w_ref agrees on 192 inputs" in out


@pytest.mark.parametrize("old,new,msg", [
    # without bounds the max circuit is wrong where b - a wraps; a wrong product is refused too
    ("    ensures net_max(a, b) == ref_max(a, b)", "    ensures net_max(a, b) == ref_max(a, b)\n}\ntheorem bad_max(a, b) {\n"
     "    ensures net_max(a, b) == ref_max(a, b)", "theorem bad_max is false: at a = 1, b = -6078832729528464400"),
    ("    ensures net_mul(a, b) == a * b", "    ensures net_mul(a, b) == a * b + a", "theorem ref_mul2 is false: at a = 1, b = 0"),
])
def test_false_circuit_theorems(old, new, msg):
    from tern.interp import Interpreter
    from tern.runtime import TernError
    src = (WIRE / "proofs.tern").read_text()
    assert old in src
    with pytest.raises(TernError) as e:
        Interpreter(out=lambda s: None).run(src.replace(old, new, 1), str(WIRE / "proofs.tern"))
    assert msg in e.value.msg, e.value.msg


def test_learn_wire():
    """A loosened spec learns a 3-trit net; a damaged max is learned back to an exact (different) max; both are
    proved for bounded inputs (forall ... requires), and the unbounded max claim is refuted."""
    out = run_example("learn_wire.tern")
    assert "sign(a - b): valid true, 3 nonzero trits [0, 1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0]; " \
           "the compiled net agrees on -9..9: true" in out
    assert "repaired: miss 0, 5 nonzero trits [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, -1, 1], original weights back: " \
           "false; the compiled net agrees on -9..9: true" in out
    # both learned nets proved for |a|, |b| <= 10^18; without bounds the max claim is refuted where b - a wraps
    assert out.count("proved for |a|, |b| <= 10^18: true (proved: no input reaches any of") == 2
    assert "unbounded: proved false, valid after relearning false: refuted at a = 0, b = 0 (counterexamples added " \
           "to the cases: a = 1, b = -6078832729528464400)" in out


def test_wire_cost_model():
    """sym.optimize_with under the wire cost model (each candidate built as a net, weights and layers counted):
    every result proved equal to its input and run on a grid against it."""
    out = run_example("wire_opt.tern")
    assert "| `x * y + x * z` | `x * (y + z)` | 3 -> 3 | 17 -> 10 |" in out
    assert "| `(x << 1 << 1) + x * -3` | `(x << 2) + x * -3` | 7 -> 6 | 25 -> 23 |" in out
    assert "| `x * 2 + y * -2` | `x - -x + (-y - y)` | 4 -> 3 | 25 -> 13 | `x + x + (-y - y)` | 4 | 19 |" in out
    assert "total nonzero weights: 130 -> 89 (wire model); every result proved equal and run on the grid" in out


@native
@pytest.mark.parametrize("name", ["proofs.tern", "learn_wire.tern", "wire_opt.tern"])
def test_proofs_and_learning_compiled(tmp_path, name):
    exe = tmp_path / name.removesuffix(".tern")
    path = WIRE / name
    build(path.read_text(), exe, path)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe)],
                       capture_output=True, text=True, timeout=150)
    assert r.returncode == 0, r.stderr
    assert r.stdout == run_example(name)


@native
def test_wire_compiled():
    assert "9 passed" in tern_test("test_wire.tern", "--compiled")
    assert "4 passed" in tern_test("test_recover.tern", "--compiled")


@native
def test_demo_compiled(tmp_path):
    exe = tmp_path / "demo"
    path = WIRE / "demo.tern"
    build(path.read_text(), exe, path)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)],
                       capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr
    assert r.stdout == interpret_demo()
