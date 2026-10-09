"""The integer GEMM kernels written in tern (tern/gpu/igemm.tern -> tern/metal/igemm_tern.metal, used by tern/rt_metal.m
in place of the hand-written tern/metal/igemm.metal): the generated Metal is current; each kernel launched
directly (tests/gpu_igemm.tern): interpreter == Metal == tensor ops. Through the runtime: the head backward's
int64 fallback and TERN_METAL_MMA=0 (tests/test_gpu_training.py)."""

import subprocess
from pathlib import Path

import pytest

from tern.compiler import build
from tern.gpuk_msl import compile_file
from tern.interp import Interpreter

from test_parallel import needs_gpu

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "tern" / "gpu" / "igemm.tern"
DRIVER = ROOT / "tests" / "gpu_igemm.tern"


def test_generated_metal_is_current():
    got = (ROOT / "tern" / "metal" / "igemm_tern.metal").read_text()
    assert got == compile_file(KERNELS.relative_to(ROOT)), \
        "regenerate: uv run python -m tern.gpuk_msl tern/gpu/igemm.tern -o tern/metal/igemm_tern.metal"


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    d = tmp_path_factory.mktemp("igemm")
    src = d / "drv.tern"
    src.write_text(KERNELS.read_text() + DRIVER.read_text())
    exe = d / "drv"
    build(src.read_text(), exe, str(src))
    return src, exe


def interp(src, *args):
    out = []
    Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(src))
    return "".join(line + "\n" for line in out)


@pytest.mark.parametrize("M,N,K", [(37, 70, 100), (5, 131, 40), (64, 9, 33)])
def test_igemm_kernels_interpreter_metal_tensor_ops(driver, M, N, K):
    needs_gpu()
    src, exe = driver
    want = interp(src, M, N, K)
    assert "FAIL" not in want and want.count(" ok\n") == 5, want
    r = subprocess.run([str(exe), str(M), str(N), str(K)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want
