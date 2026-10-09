"""examples/trit_search.tern on a small synthetic corpus: the ids it finds (symmetric tvec_dot scan,
asymmetric matvec scan, int8 re-ranking; single-thread, tasks, parallel for and matmul) equal
the numpy computation in scripts/trit_search.py, and interpreted and compiled output agree."""

import importlib.util
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "trit_search.tern"
needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

spec = importlib.util.spec_from_file_location("trit_search", ROOT / "scripts" / "trit_search.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)

DIM = 50  # not a multiple of 40 (the packing chunk) or 64 (a tvec word)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    rng = np.random.default_rng(5)
    centres = rng.standard_normal((12, DIM))
    def points(n):
        x = centres[rng.integers(0, 12, n)] + 0.7 * rng.standard_normal((n, DIM))
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    X, Q = points(260), points(4)
    T = ts.chunked(lambda lo, hi: Q[lo:hi] @ X.T, len(Q), len(X), ts.K)
    out = tmp_path_factory.mktemp("trit_search")
    res = ts.export(X, Q, T, out, 0.7)
    return out, res


def run_interp(out):
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(out), "k0.7", str(DIM), "3"],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_interpreted_matches_numpy(data):
    out, res = data
    text = run_interp(out)
    assert "ids differing from the numpy computation: 0" in text
    hits = round(res["sym"] * 4 * ts.K)
    assert f"top-10 {hits}," in text


@needs_arm64
def test_compiled_matches_interpreted(data, tmp_path):
    out, _ = data
    exe = tmp_path / "trit_search"
    build(PROG.read_text(), exe, PROG)
    argv = [str(out), "k0.7", str(DIM), "3"]
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *argv], capture_output=True, text=True,
                       timeout=180)
    assert r.returncode == 0, r.stderr
    assert r.stdout == run_interp(out)
    # bench mode runs the task, parallel-for and matmul variants and checks their ids too
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *argv, "bench"], capture_output=True,
                       text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    assert "ids differing after the timed runs: 0" in r.stdout
