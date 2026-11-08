"""Exact wide-integer recurrent VM semantics before registering a model skill."""
import os
import subprocess
import sys

import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

CASES = ["gcd", "fib", "overflow", "fuel", "zero", "sum", "read_error", "sort", "hist", "late_history", "isa"]
SOURCE = ROOT / "tests/wire_vm_native_check.tern"


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    if not target.METAL:
        pytest.skip("requires native Metal")
    if os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("GPU disabled")
    output = tmp_path_factory.mktemp("wire-vm-native") / "check"
    env_before = os.environ.get("TERN_PATH")
    os.environ["TERN_PATH"] = str(ROOT / "examples/wire")
    try:
        build(SOURCE.read_text(), output, SOURCE)
    finally:
        if env_before is None:
            os.environ.pop("TERN_PATH", None)
        else:
            os.environ["TERN_PATH"] = env_before
    return output


@pytest.mark.parametrize("case", CASES)
def test_reference_and_gpu_kernel_simulation(case):
    result = subprocess.run([sys.executable, "-m", "tern", str(SOURCE), case],
                            capture_output=True, text=True, timeout=60, cwd=ROOT,
                            env={**os.environ, "TERN_NO_GPU": "1", "TERN_PATH": str(ROOT / "examples/wire")})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "state/memory/trace exact" in result.stdout


@pytest.mark.parametrize("case", CASES)
def test_native_metal_matches_every_state_memory_and_trace(binary, case):
    result = subprocess.run([str(binary), case], capture_output=True, text=True, timeout=45, cwd=ROOT,
                            env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GC_MAX_MB": "256", "TERN_THREADS": "4"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "state/memory/trace exact" in result.stdout


def test_source_closure_and_recursion_compile_to_gpu_step_net(tmp_path, monkeypatch):
    if not target.METAL or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal required")
    source = ROOT / "tests/wire_vm_source_gpu.tern"
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples/wire"))
    binary = tmp_path / "source-check"
    build(source.read_text(), binary, source)
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60, cwd=ROOT,
                            env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GC_MAX_MB": "256", "TERN_THREADS": "4"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "output=[8, 10]" in result.stdout and "state/memory/trace exact" in result.stdout
