"""examples/wire/vm.tern: the wire step machine (docs/wire_vm.md). Loop programs and a small ISA compiled into
one constant-size trit-weight step net with attention memory; every step's state and the memory equal the plain
tern loop / the ISA's reference interpreter (interpreted and compiled), and the demo prints the same in both.

examples/wire/vmc.tern compiles tern SOURCE (a subset) into such a step machine. Differential tests, like
tests/test_compiler.py does for the native compiler: every program in examples/wire/vm_src, and random variants of
a template, print exactly the same through the step machine as through the tern interpreter, including the
runtime error's message and position."""

import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
WIRE = ROOT / "examples" / "wire"
native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def tern_test(*flags, name="test_vm.tern"):
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / name)],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 failed" in r.stdout and " passed" in r.stdout, r.stdout
    return r.stdout


def interpret_demo():
    r = subprocess.run([sys.executable, "-m", "tern", str(WIRE / "vm_demo.tern"), "quick"],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_vm_interpreted():
    tern_test()


def test_vmc_interpreted():
    tern_test(name="test_vmc.tern")


SRC = WIRE / "vm_src"
FLAGS = {"err_stack.tern": ["--stack", "300"]}
# where tern and the wire VM differ on purpose (docs/wire_vm.md): tern ints wrap at 40 trits, the VM stops
DIFFERS = {"err_overflow.tern"}


def run_tern(path):
    r = subprocess.run([sys.executable, "-m", "tern", str(path)], capture_output=True, text=True, timeout=600,
                       cwd=ROOT)
    lines = r.stdout.splitlines()
    if r.returncode != 0:
        lines.append(r.stderr.splitlines()[0])
    return lines


def run_vm(path, *flags):
    r = subprocess.run([sys.executable, "-m", "tern", str(WIRE / "vmc_main.tern"), str(path), *flags],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert "Traceback" not in r.stderr and "assertion failed" not in r.stderr, r.stderr
    return r.stdout.splitlines()


@pytest.mark.parametrize("name", sorted(p.name for p in SRC.glob("*.tern") if p.name not in DIFFERS))
def test_source_program_equals_interpreter(name):
    path = (SRC / name).relative_to(ROOT)
    assert run_vm(path, *FLAGS.get(name, [])) == run_tern(path)


def test_overflow_stops_instead_of_wrapping():
    path = (SRC / "err_overflow.tern").relative_to(ROOT)
    want = run_tern(path)
    got = run_vm(path)
    assert got[0] == want[0] == "6402373705728000"
    assert want[1] == "-1540621287943610238"               # tern: wrapped at 40 trits
    assert "error: integer overflow" in got[1] and got[1].startswith(f"{path}:4:")


TEMPLATE = """fn gcd(a, b) {
    if b == 0 { return a }
    return gcd(b, a % b)
}
fn sort(a: list[int]) {
    let n = len(a)
    for i in 0..n {
        let m = i
        for j in i + 1..n {
            if a[j] < a[m] { m = j }
        }
        let t = a[i]
        a[i] = a[m]
        a[m] = t
    }
}
let xs = XS
let k = 0
while k + 1 < len(xs) {
    print(xs[k], xs[k + 1], gcd(xs[k], xs[k + 1]), xs[k] / xs[k + 1], xs[k] % xs[k + 1])
    k = k + 2
}
sort(xs)
print(xs)
print(xs[IDX])
"""


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_inputs_equal_interpreter(tmp_path, seed):
    import random
    rng = random.Random(seed)
    xs = [rng.randint(-60, 60) or 1 for _ in range(2 * rng.randint(2, 4))]
    idx = rng.choice([0, len(xs) - 1, len(xs), -1])           # in range, or the interpreter's index error
    path = tmp_path / f"rand{seed}.tern"
    path.write_text(TEMPLATE.replace("XS", str(xs)).replace("IDX", str(idx)))
    assert run_vm(path) == run_tern(path)


def test_vm_demo_quick():
    out = interpret_demo()
    assert "gcd: 6 layers, 25 ops, 82 trit weights" in out
    assert "gcd: all 64 pairs in 1..8: 196 steps, equal" in out
    assert "fib: n = 0..19: 190 steps, equal; F(100) stops at step" in out and "integer overflow" in out
    assert "unrolled 100 steps: 400 layers, 1200 ops, 3800 trit weights" in out
    for name in ("sum/max", "bubble sort", "histogram", "ISA"):
        assert any(line.strip().startswith(name + ":") and "equal" in line for line in out.splitlines()), name


@native
def test_vm_compiled():
    tern_test("--compiled")


@native
def test_vm_demo_compiled(tmp_path):
    exe = tmp_path / "vm_demo"
    path = WIRE / "vm_demo.tern"
    build(path.read_text(), exe, path)
    r = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "quick"],
                       capture_output=True, text=True, timeout=400)
    assert r.returncode == 0, r.stderr
    def strip(s):  # timings differ
        return re.sub(r"\(\d+ ms\)", "", s)

    assert strip(r.stdout) == strip(interpret_demo())
