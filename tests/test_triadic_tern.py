"""examples/triadic_demo.tern (the triadic memory of examples/triadic_memory.tern): sparse reads and
writes equal the dense matrix-product ones, stored triples are recalled, delta updates replace and
erases remove them, shared code bits generalize; interpreted and compiled output agree."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "triadic_demo.tern"
ARGS = ["60", "4", "1000"]
needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


@pytest.fixture(scope="module")
def interp_out():
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), *ARGS], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_memory_behaviour(interp_out):
    out = interp_out
    assert "sparse read == dense read: true, sparse write == dense write: true" in out
    assert "recall z from (x, y): 500/500 exact" in out
    assert "new z recalled 100/100, old z 0/100, the other triples 400/400" in out
    assert "erased recalled 0/100" in out and "the rest 300/300" in out
    assert "shared bits s=3: stored members 150/150, unseen members get the group fact 50/50" in out


@needs_arm64
def test_compiled_matches_interpreted(interp_out, tmp_path):
    exe = tmp_path / "triadic_demo"
    build(PROG.read_text(), exe, PROG)
    for device in ("cpu", "gpu"):
        r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *ARGS], capture_output=True,
                           text=True, timeout=180, env={**os.environ, "TERN_DEVICE": device})
        assert r.returncode == 0, r.stderr
        assert r.stdout == interp_out, device
