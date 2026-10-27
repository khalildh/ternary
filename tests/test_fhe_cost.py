"""examples/fhe_cost.tern, the encrypted-inference cost model (docs/fhe_cost.md): the per-block depths of the three
circuits, GPT-2's decode bootstraps near Perseus's measured plan (~120 refreshes per token), and compiled output equal
to interpreted."""

import re
import subprocess
import sys

import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "fhe_cost.tern"
ARGS = ["lb=10", "prompt=64"]


def interp(*argv):
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), *argv], capture_output=True, text=True, timeout=300,
                       cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_depths_and_calibration():
    out = interp("sweep=0")
    assert "levels per block: gpt2 60, hybrid 74, hybrid real-KV 51" in out
    m = re.search(r"decode\s+bootstraps/token\s+gpt2 (\d+)", out)
    assert m and 100 <= int(m.group(1)) <= 160        # Perseus's FittedDecode plan: 120 refreshes per token


@pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs clang and a compiled target")
def test_compiled_matches_interpreted(tmp_path):
    exe = tmp_path / "fhe_cost"
    build(PROG.read_text(), exe, PROG)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *ARGS], capture_output=True, text=True,
                       timeout=180, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout == interp(*ARGS)
