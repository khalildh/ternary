"""examples/wire/merge.tern: three-way merges of compiled wire nets in weight space (docs/wire_merge.md). The tern
tests (variants against plain tern, the merge rules, compiled merges against the source merge, a paired-flip
fork) pass interpreted and compiled; one scenario of the experiment prints its tables and decompiled merges."""

import subprocess
import sys
from pathlib import Path

import pytest

from tern import target

ROOT = Path(__file__).resolve().parent.parent
WIRE = ROOT / "examples" / "wire"
native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def tern_test(*flags):
    r = subprocess.run([sys.executable, "-m", "tern.test", *flags, str(WIRE / "test_merge.tern")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "7 passed, 0 failed" in r.stdout


def test_merge_interpreted():
    tern_test()


@native
def test_merge_compiled():
    tern_test("--compiled")


def test_merge_bench_one_scenario(tmp_path):
    r = subprocess.run([sys.executable, "-m", "tern", str(WIRE / "merge_bench.tern"), str(tmp_path), "pairs", "sel-arms"],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "| sel-arms | compiled | 2 / 4 / 0 / 0 | ties | 0 | 100% | 100% | 0.0% |" in r.stdout
    assert "- sel-arms_compiled_ties: `return match a > 4 { true => 13, _ => 9 }`" in r.stdout
    assert (tmp_path / "sel-arms_healed.tern").exists()
