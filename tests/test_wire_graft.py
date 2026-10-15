"""examples/wire/graft.tern: a wire module grafted into a ternary transformer (docs/wire_graft.md). The grafted
forward pass is exact on every input of the toy task (interpreted and compiled), the demo prints the same in
both, and the trainer's hand-set read-in / read-out reproduces the exact model."""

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
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / "test_graft.tern")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "8 passed, 0 failed" in r.stdout, r.stdout
    return r.stdout


def interpret(path, *args):
    r = subprocess.run([sys.executable, "-m", "tern", str(path), *args],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_graft_interpreted():
    tern_test()


def test_demo_exact():
    out = interpret(WIRE / "graft_demo.tern")
    assert "exact answers: 256 / 256" in out
    assert "7 + 9 -> 16, 15 + 15 -> 30, 0 + 0 -> 0" in out


def test_trainer_handset_is_exact():
    out = interpret(ROOT / "examples" / "wire_graft_train.tern", "handset")
    assert "handset step 0: train 191/191 (100%), held-out 65/65 (100%)" in out


@native
def test_graft_compiled():
    tern_test("--compiled")


@native
def test_demo_compiled(tmp_path):
    exe = tmp_path / "graft_demo"
    path = WIRE / "graft_demo.tern"
    build(path.read_text(), exe, path)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)],
                       capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr
    assert r.stdout == interpret(path)
