"""The head kernels written in tern (tern/gpu/ihead.tern -> tern/metal/ihead_tern.metal, used by tern/rt_metal.m
in place of the hand-written tern/metal/ihead.metal): the generated Metal is current; each kernel launched
directly (tests/gpu_ihead.tern) on awkward shapes and extremes: interpreter == Metal == tensor ops (logits,
the loss row's max / sum / dlogits, the backward products whole and split, the range flags). Through the
runtime: tests/test_gpu_training.py test_head_loss_kernels_bit_exact (tern == hand-written == CPU)."""

import subprocess
from pathlib import Path

import pytest

from tern.compiler import build
from tern.gpuk_msl import compile_file
from tern.interp import Interpreter

from test_parallel import needs_gpu

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "tern" / "gpu" / "ihead.tern"
DRIVER = ROOT / "tests" / "gpu_ihead.tern"


def test_generated_metal_is_current():
    got = (ROOT / "tern" / "metal" / "ihead_tern.metal").read_text()
    assert got == compile_file(KERNELS.relative_to(ROOT)), \
        "regenerate: uv run python -m tern.gpuk_msl tern/gpu/ihead.tern -o tern/metal/ihead_tern.metal"


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    d = tmp_path_factory.mktemp("ihead")
    src = d / "drv.tern"
    src.write_text(KERNELS.read_text() + DRIVER.read_text())
    exe = d / "drv"
    build(src.read_text(), exe, str(src))
    return src, exe


def interp(src, *args):
    out = []
    Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(src))
    return "".join(line + "\n" for line in out)


@pytest.mark.parametrize("N,V,D,mode", [(37, 67, 40, 0), (77, 131, 100, 1), (5, 40, 1056, 0), (70, 200, 64, 1)])
def test_head_kernels_interpreter_metal_tensor_ops(driver, N, V, D, mode):
    needs_gpu()
    src, exe = driver
    want = interp(src, N, V, D, mode)
    assert "FAIL" not in want and want.count(" ok\n") == 7, want
    r = subprocess.run([str(exe), str(N), str(V), str(D), str(mode)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want
