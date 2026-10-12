"""The attention kernels written in tern (tern/gpu/iattn.tern -> tern/metal/iattn_tern.metal, used by tern/rt_metal.m
in place of the hand-written tern/metal/iattn.metal): the generated Metal is current; each kernel launched
directly (tests/gpu_iattn.tern) on awkward shapes (odd head dims, T not a multiple of 16, both tile sizes)
and extremes: interpreter == Metal == the spec (intref_train.attend, intref_bwd.iattn_bwd as int64 tensor ops), saturation counts included.
Through the runtime: tests/test_gpu_training.py test_attention_kernels_bit_exact (tern == hand-written == CPU)."""

import subprocess
from pathlib import Path

import pytest

from tern.compiler import build
from tern.gpuk_msl import compile_file
from tern.interp import Interpreter

from test_parallel import needs_gpu

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "tern" / "gpu" / "iattn.tern"
DRIVER = ROOT / "tests" / "gpu_iattn.tern"


def test_generated_metal_is_current():
    got = (ROOT / "tern" / "metal" / "iattn_tern.metal").read_text()
    assert got == compile_file(KERNELS.relative_to(ROOT)), \
        "regenerate: uv run python -m tern.gpuk_msl tern/gpu/iattn.tern -o tern/metal/iattn_tern.metal"


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    d = tmp_path_factory.mktemp("iattn")
    src = d / "drv.tern"
    src.write_text(KERNELS.read_text() + DRIVER.read_text())
    exe = d / "drv"
    build(src.read_text(), exe, str(src))
    return src, exe


def interp(src, *args):
    out = []
    Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(src))
    return "".join(line + "\n" for line in out)


@pytest.mark.parametrize("B,T,D,H,mode", [(2, 37, 32, 2, 0), (1, 70, 200, 2, 1), (3, 5, 40, 4, 1),
                                          (1, 50, 128, 1, 0), (2, 17, 63, 1, 1)])
def test_attention_kernels_interpreter_metal_cpu(driver, B, T, D, H, mode):
    needs_gpu()
    src, exe = driver
    want = interp(src, B, T, D, H, mode)
    assert "FAIL" not in want and want.count(" ok\n") == 5, want
    r = subprocess.run([str(exe), str(B), str(T), str(D), str(H), str(mode)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want
