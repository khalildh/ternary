"""examples/wire: tern programs turned into exact ternary-weight nets. The tern tests (plain tern
vs the reference evaluator vs the compiled net) pass interpreted and compiled, and the demo gives
the same output in both."""

import platform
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
    # test_wire.tern only: test_init.tern (compiled circuits as initialization) is tests/test_wire_init.py's
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / "test_wire.tern")],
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
    assert "9 passed" in tern_test()


def test_demo_interpreted():
    out = interpret_demo()
    assert "a > 4 ? 10 : 12: 4 layers, 5 operations, 16 nonzero trit weights" in out
    assert "gcd(12, 18) = 6" in out and "max 22" in out


@native
def test_wire_compiled():
    assert "9 passed" in tern_test("--compiled")


@native
def test_demo_compiled(tmp_path):
    exe = tmp_path / "demo"
    path = WIRE / "demo.tern"
    build(path.read_text(), exe, path)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)],
                       capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr
    assert r.stdout == interpret_demo()
