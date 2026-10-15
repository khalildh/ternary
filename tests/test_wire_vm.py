"""examples/wire/vm.tern: the wire step machine (docs/wire_vm.md). Loop programs and a small ISA compiled into
one constant-size trit-weight step net with attention memory; every step's state and the memory equal the plain
tern loop / the ISA's reference interpreter (interpreted and compiled), and the demo prints the same in both."""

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


def tern_test(*flags):
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / "test_vm.tern")],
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
