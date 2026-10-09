"""The tensor @ kernels written in tern (tern/gpu/tmm.tern -> tern/metal/tmm_tern.metal, used by tern/rt_metal.m in
place of the hand-written tern/metal/tmm.metal): the generated Metal is current; each kernel launched directly
(tests/gpu_tmm.tern): interpreter == Metal == tensor @ (every dtype pair, strided operands, a broadcast batch
axis, a K split; int64 values up to 2^62 with wrapping sums). Through the runtime: tests/test_tensor_gpu.py
(tern == hand-written == CPU)."""

import subprocess
from pathlib import Path

import pytest

from tern.compiler import build
from tern.gpuk_msl import compile_file
from tern.interp import Interpreter

from test_parallel import needs_gpu

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "tern" / "gpu" / "tmm.tern"
DRIVER = ROOT / "tests" / "gpu_tmm.tern"


def test_generated_metal_is_current():
    got = (ROOT / "tern" / "metal" / "tmm_tern.metal").read_text()
    assert got == compile_file(KERNELS.relative_to(ROOT)), \
        "regenerate: uv run python -m tern.gpuk_msl tern/gpu/tmm.tern -o tern/metal/tmm_tern.metal"


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    d = tmp_path_factory.mktemp("tmm")
    src = d / "drv.tern"
    src.write_text(KERNELS.read_text() + DRIVER.read_text())
    exe = d / "drv"
    build(src.read_text(), exe, str(src))
    return src, exe


def interp(src, *args):
    out = []
    Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(src))
    return "".join(line + "\n" for line in out)


@pytest.mark.parametrize("M,N,K,mode", [(37, 70, 100, 1), (5, 131, 40, 0), (70, 9, 120, 1), (64, 64, 520, 0)])
def test_tmm_kernels_interpreter_metal_tensor_ops(driver, M, N, K, mode):
    needs_gpu()
    src, exe = driver
    want = interp(src, M, N, K, mode)
    assert "FAIL" not in want and want.count(" ok\n") == 6, want
    r = subprocess.run([str(exe), str(M), str(N), str(K), str(mode)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want
