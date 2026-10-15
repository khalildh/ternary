"""examples/wire/tprog*.tern: ternary transformer programs (docs/wire_transformer_programs.md). The
tern tests (hard-attention forward pass on hand-built trit models, the decompiler on them, the
committed trained models against their committed decompiled programs) pass interpreted and
compiled, and tprog_verify.tern reports full fidelity for every hard-attention model."""

import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WIRE = ROOT / "examples" / "wire"
native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def tern_test(*flags):
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / "test_tprog.tern")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 failed" in r.stdout
    return r.stdout


def test_tprog_interpreted():
    assert "11 passed" in tern_test()


@native
def test_tprog_compiled():
    assert "11 passed" in tern_test("--compiled")


def test_verify_full_fidelity():
    r = subprocess.run([sys.executable, "-m", "tern", str(WIRE / "tprog_verify.tern")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = re.findall(r"^(\w+): fidelity (\d+) / (\d+)", r.stdout, re.M)
    assert {t for t, _, _ in rows} >= {"reverse", "hist", "sort", "nsum", "reverse_full", "nsum_soft"}, r.stdout
    for tag, same, n in rows:
        if not tag.endswith("_soft"):          # soft models are decompiled with hard attention
            assert same == n, f"{tag}: {r.stdout}"
