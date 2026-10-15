"""examples/wire/init.tern: compiled circuits as the initialization of a small ternary ReGLU MLP trained with
the latent-free trit update (docs/wire_init.md). The tern tests (the circuit blocks, the gradient against
finite differences, the hinge errors, the update) pass interpreted and compiled; a short run of the
experiment prints its summary table."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WIRE = ROOT / "examples" / "wire"
ENV = {**os.environ, "TERN_PATH": str(ROOT / "examples")}   # init.tern imports examples/trit_update.tern
native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def tern_test(*flags):
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / "test_init.tern")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT, env=ENV)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "8 passed, 0 failed" in r.stdout
    return r.stdout


def test_init_interpreted():
    tern_test()


@native
def test_init_compiled():
    tern_test("--compiled")


def test_experiment_smoke():
    r = subprocess.run([sys.executable, "-m", "tern", str(WIRE / "init_experiment.tern"), "argmax", "all", "1", "20"],
                       capture_output=True, text=True, timeout=600, cwd=ROOT, env=ENV)
    assert r.returncode == 0, r.stderr
    rows = [line for line in r.stdout.splitlines() if line.startswith("summary | argmax")]
    assert [row.split("|")[2].strip() for row in rows] == ["random", "relevant", "control", "exact", "frozen"]
    # the exact circuit is a fixed point: 100% throughout, every trit kept, all 7 units the same function
    # (its 14 zero units are dead: h = 0 everywhere, so they get no gradient)
    assert ("| argmax | exact | 100.0 | 100.0 | 100.0 | 100.0 | 1/1, median 0 | 0.0 | 0.0 | 14.0 | 100.0 | 100.0 | 7.0 | "
            "100.0 |") in r.stdout
