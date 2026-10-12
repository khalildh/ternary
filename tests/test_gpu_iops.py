"""The GPU batch kernels written in tern (tern/gpu/iops.tern -> tern/metal/iops_tern.metal, used by
tern/rt_gpu_batch.m in place of the hand-written tern/metal/iops.metal):

- the generated Metal is up to date with its tern source;
- each kernel launched directly (tests/gpu_iops.tern) on awkward shapes and extreme values: the
  interpreter's simulation == the compiled Metal == the specs' formulas (int64 tensor ops; ew ops, norms forward and
  backward with the column sums, RoPE forward and backward, idot, range checks, saturation counts);
- in GPU batches (tests/gpu_tensor_ops.tern, the trainer's ops) the tern kernels == the hand-written ones
  (TERN_GPU_KERNELS=metal) == the CPU: test_gpu_training.py test_tensor_gpu_kernels_bit_exact runs both.
"""

import os
import subprocess
from pathlib import Path

import pytest

from tern.compiler import build
from tern.gpuk_msl import compile_file
from tern.interp import Interpreter

from test_parallel import needs_gpu

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "tern" / "gpu" / "iops.tern"
DRIVER = ROOT / "tests" / "gpu_iops.tern"


def test_generated_metal_is_current():
    want = compile_file(KERNELS.relative_to(ROOT))
    got = (ROOT / "tern" / "metal" / "iops_tern.metal").read_text()
    assert got == want, "regenerate: uv run python -m tern.gpuk_msl tern/gpu/iops.tern -o tern/metal/iops_tern.metal"


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    d = tmp_path_factory.mktemp("iops")
    src = d / "drv.tern"
    src.write_text(KERNELS.read_text() + DRIVER.read_text())
    return src


def interp(src, *args):
    out = []
    Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(src))
    return "".join(line + "\n" for line in out)


SHAPES = [(5, 40, 0), (77, 40, 1), (1, 7, 1), (33, 100, 0)]


@pytest.mark.parametrize("rows,n,mode", SHAPES)
def test_iops_kernels_interpreter_metal_cpu(driver, rows, n, mode):
    needs_gpu()
    want = interp(driver, rows, n, mode)
    bad = [line for line in want.splitlines() if line.endswith("FAIL")]
    assert not bad and want.count(" ok\n") > 40, bad
    exe = driver.with_name("drv")
    if not exe.exists():
        build(driver.read_text(), exe, str(driver))
    r = subprocess.run([str(exe), str(rows), str(n), str(mode)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want


@pytest.mark.parametrize("rows,n,mode", [(130, 1056, 1), (515, 333, 0), (64, 4096, 1)])
def test_iops_kernels_metal_cpu_large(driver, rows, n, mode):
    """Larger shapes compiled only (the interpreter's host loops are slow): Metal == the specs' formulas."""
    needs_gpu()
    exe = driver.with_name("drv")
    if not exe.exists():
        build(driver.read_text(), exe, str(driver))
    r = subprocess.run([str(exe), str(rows), str(n), str(mode)], capture_output=True, text=True, timeout=300,
                       env={**os.environ})
    assert r.returncode == 0, r.stderr
    bad = [line for line in r.stdout.splitlines() if line.endswith("FAIL")]
    assert not bad and r.stdout.count(" ok\n") > 40, (bad, r.stdout[-2000:])
