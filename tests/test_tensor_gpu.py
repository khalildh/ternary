"""Tensor operations on the Apple GPU (TERN_DEVICE): bit-identical to the CPU and the interpreter.

- integer `@` (tern/rt_tensor.c t_matmul_gpu: tern/metal/tmm.metal, and the BitLinear kernels for
  trit x int8) on awkward shapes, transposed / strided views, batches with broadcast axes, rank-1
  operands, int64 values around every piece boundary and over the whole range, int8 sums beyond
  2^24 (tests/gpu_tensor_mm.tern): TERN_DEVICE=gpu == auto == cpu == the interpreter, and the Metal
  log shows the products ran on the GPU;
- fused elementwise chains on the GPU over every input layout the offset computation distinguishes
  (dense, row / column broadcasts, scalars, slices, transposed and permuted views, size-1 axes).
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tern.compiler import build  # noqa: E402
from tern.interp import Interpreter  # noqa: E402

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang and Metal on Apple Silicon",
)


def interp(src):
    out = []
    Interpreter(out=out.append).run(src)
    return "".join(line + "\n" for line in out)


def run(exe, **env):
    r = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env={**os.environ, **env}, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout, r.stderr


def test_matmul_gpu_equals_cpu_and_interpreter(tmp_path):
    src = (ROOT / "tests" / "gpu_tensor_mm.tern").read_text()
    build(src, tmp_path / "mm")
    cpu, _ = run(tmp_path / "mm", TERN_DEVICE="cpu")
    gpu, log = run(tmp_path / "mm", TERN_DEVICE="gpu", TERN_METAL_LOG="1")
    auto, _ = run(tmp_path / "mm", TERN_DEVICE="auto")
    assert gpu == cpu and auto == cpu
    assert cpu == interp(src)
    assert log.count("tensor @") >= 120 and "x (1, 300) x (300, 9)" in log  # the general kernel ran
    assert log.count("matmul") >= 24  # trit x int8 through the BitLinear kernels (mm_*, matmul_t)
    for kind in ("int8 x int8", "int8 x int64", "int64 x int8", "int64 x int64", "(K split)"):
        assert kind in log
    assert "the tensor @ kernels from tern/gpu/tmm.tern" in log  # written in tern; the hand-written ones agree:
    assert run(tmp_path / "mm", TERN_DEVICE="gpu", TERN_GPU_KERNELS="metal")[0] == cpu


FUSED_LAYOUTS = """
fn ck(y) -> int {
    let f = cast(reshape(y, [-1]), "int64")
    return tsum(f * (rand32([len(f)], 5, 1) - 2147483648)) % 1000000007
}
let a = rand32([6, 35, 70], 1, 1) - 2147483648
let r = rand32([70], 2, 1)
let c = rand32([6, 35, 1], 3, 1)
let p = transpose(a, [2, 0, 1])                            # permuted: the general offsets
let s = a[1..5]                                            # a slice: a dense run at an offset
let m8 = cast(rshr(a, 25), "int8")
print(ck(rshr(a * r, 16) + c), ck(clamp(p * 3 - transpose(c, [2, 0, 1]), -100000, 100000)))
print(ck(rshr(s * r, 7) - s), ck(where(gt(a, c), a, c) - 5), ck(transpose(a)[3] * 2 + transpose(a)[4]))
print(ck(clamp(m8 + m8[2] * 2, -100, 100) - m8), ck(rshr(transpose(a[0]) * transpose(a[1]), 3) - 1))
print(ck(reshape(a, [6, 1, 35, 70]) * reshape(r, [1, 1, 1, 70]) + reshape(c, [6, 1, 35, 1]) - 7))
print(ck(iexp(-abs(rshr(p, 12))) + rshr(p, 40)), ck(shl(m8 - 1, 2) + cast(lt(m8, 3), "int8")))
"""


def test_fused_gpu_layouts_equal_interpreter(tmp_path):
    build(FUSED_LAYOUTS, tmp_path / "f")
    want = interp(FUSED_LAYOUTS)
    for env in ({"TERN_DEVICE": "cpu"}, {"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"},
                {"TERN_DEVICE": "auto", "TERN_GPU_FUSED_AUTO": "1"}):
        out, log = run(tmp_path / "f", TERN_GPU_LOG="1", **env)
        assert out == want, env
        if env["TERN_DEVICE"] == "gpu":
            assert log.count("fused tensor op") >= 9 and "failed" not in log
