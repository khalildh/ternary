"""examples/wire: the looped wire (docs/looped_wire.md). lower.tern compiles tern source into wire circuits; the maze
block (one looped trit-weight transformer block whose FFN is maze_rule.tern compiled) solves small and generated
mazes, interpreted and compiled, and halts itself (its halt head and done flag); and the compiled FFN equals
maze_rule.tern's functions on every input of each update's cone (maze_loop verify)."""

import subprocess
import sys

import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

WIRE = ROOT / "examples" / "wire"
native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a native build (clang; SIMDe on x86)")


def tern_test(*flags):
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / "test_looped.tern")],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "8 passed, 0 failed" in r.stdout, r.stdout


def test_looped_interpreted():
    tern_test()


@native
def test_looped_compiled():
    tern_test("--compiled")


@native
def test_maze_ffn_equals_the_rule(tmp_path):
    exe = tmp_path / "maze_loop"
    src = WIRE / "maze_loop.tern"
    build(src.read_text(), str(exe), path=str(src))
    r = subprocess.run([str(exe), "verify"], capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "d, p: 20480 inputs" in r.stdout and "path: 320000 inputs" in r.stdout, r.stdout
    assert "halt: 2058 inputs" in r.stdout, r.stdout
    assert r.stdout.count(", 0 differ") == 3, r.stdout
