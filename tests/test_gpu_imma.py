"""The integer trainer's matrix-unit kernels written in tern (tern/gpu/imma.tern -> tern/metal/imma_tern.metal,
used by tern/rt_metal.m in place of the hand-written tern/metal/imma.metal):

- the generated Metal is up to date with its tern source;
- launched directly (tests/gpu_imma.tern: the BitLinear forward, mma_to_half / mma_trits / mma_rs;
  tests/gpu_imma_more.tern: dx, dW whole and split, the fused epilogues, the error quantizers) on awkward
  shapes and extremes: the interpreter's simulation == the compiled Metal == the products computed with
  tensor ops, flags and saturation counts included;
- the flush rule: with operands of 2047 the float accumulators pass 2^24 after 8196 terms; flushing too
  rarely is an error in the simulation (the exactness rule), and on the hardware it really gives wrong
  integers, while a correct flush interval gives the exact sums on both;
- through the runtime (every routed product, the fused epilogues, GPU batches) the tern kernels == the
  hand-written ones (TERN_GPU_KERNELS=metal) == the CPU: tests/test_gpu_training.py.
"""

import subprocess
from pathlib import Path

import pytest

from tern.compiler import build
from tern.gpuk_msl import compile_file
from tern.interp import Interpreter
from tern.runtime import TernError

from test_parallel import needs_gpu

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "tern" / "gpu" / "imma.tern"
DRIVER = ROOT / "tests" / "gpu_imma.tern"


def test_generated_metal_is_current():
    got = (ROOT / "tern" / "metal" / "imma_tern.metal").read_text()
    assert got == compile_file(KERNELS.relative_to(ROOT)), \
        "regenerate: uv run python -m tern.gpuk_msl tern/gpu/imma.tern -o tern/metal/imma_tern.metal"


def interp_file(src, *args):
    out = []
    Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(src))
    return "".join(line + "\n" for line in out)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    d = tmp_path_factory.mktemp("imma")
    src = d / "drv.tern"
    src.write_text(KERNELS.read_text() + DRIVER.read_text())
    exe = d / "drv"
    build(src.read_text(), exe, str(src))
    return src, exe


@pytest.mark.parametrize("T,rows,cols,mode,flush", [(77, 200, 333, 0, 4096), (5, 67, 40, 1, 4096), (70, 64, 1056, 1, 1),
                                                    (33, 131, 100, 0, 2)])
def test_imma_kernels_interpreter_metal_tensor_ops(driver, T, rows, cols, mode, flush):
    needs_gpu()
    src, exe = driver
    want = interp_file(src, T, rows, cols, mode, flush)
    assert "FAIL" not in want and want.count(" ok\n") == 4, want
    r = subprocess.run([str(exe), str(T), str(rows), str(cols), str(mode), str(flush)], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want


@pytest.mark.parametrize("T,rows,cols,mode", [(515, 333, 4160, 1), (130, 1056, 2048, 0)])
def test_imma_kernels_metal_large(driver, T, rows, cols, mode):
    needs_gpu()
    _, exe = driver
    r = subprocess.run([str(exe), str(T), str(rows), str(cols), str(mode), "4096"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    assert "FAIL" not in r.stdout and r.stdout.count(" ok\n") == 4, r.stdout


FLUSH = """
gpu kernel fill(h: buf[float16], v: float32, n: uint32) group 256 {
    let i = global_id()
    if i < n { h[i] = float16(v) }
}
let K = 32 * 300
let A = zeros("int16", [64 * K])
let B = zeros("int16", [K * 64])
launch(fill, 64 * K / 256, A, 2047.0, 64 * K)
launch(fill, 64 * K / 256, B, 1.0, 64 * K)
let C = zeros("int64", [64, 64])
let U = tensor([1], "int64") + zeros("int64", [64])
let flag = zeros("int32", [1])
let z = zeros("int64", [1])
let sat = zeros("int32", [1])
launch(mma_rs, [1, 1, 1], A, B, C, 64, 64, 300, FLUSH, K, 64, 300, 0, 64, 0, 1, -4611686018427387904,
       4611686018427387904, 0, 0, U, flag, z, z, z, sat)
print(C[5][7], C[63][0], flag[0], 2047 * K)
"""


def test_flush_rule(tmp_path):
    needs_gpu()
    kernels = KERNELS.read_text()
    good = kernels + FLUSH.replace("FLUSH", "100")  # 100 x 32 x 2047 < 2^24 between flushes
    want = f"{2047 * 9600} {2047 * 9600} 2 {2047 * 9600}\n"
    assert interp_file_src(good) == want
    exe = tmp_path / "good"
    build(good, exe)
    assert subprocess.run([str(exe)], capture_output=True, text=True, timeout=60).stdout == want
    bad = kernels + FLUSH.replace("FLUSH", "4096")  # one flush at the end: the float sums pass 2^24
    with pytest.raises(TernError, match="mat_mma: the float accumulator could leave the exact range"):
        interp_file_src(bad)
    exe = tmp_path / "bad"
    build(bad, exe)
    got = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60).stdout
    assert got != want and got.split()[3] == str(2047 * 9600), got  # the hardware's sums are no longer exact


def interp_file_src(src):
    out = []
    Interpreter(out=out.append).run(src)
    return "".join(line + "\n" for line in out)


MORE = ROOT / "tests" / "gpu_imma_more.tern"


@pytest.fixture(scope="module")
def more(tmp_path_factory):
    d = tmp_path_factory.mktemp("imma_more")
    src = d / "more.tern"
    src.write_text(KERNELS.read_text() + MORE.read_text())
    exe = d / "more"
    build(src.read_text(), exe, str(src))
    return src, exe


@pytest.mark.parametrize("T,rows,cols,mode", [(37, 70, 100, 0), (70, 131, 333, 1), (5, 64, 40, 1)])
def test_more_mma_kernels_interpreter_metal(more, T, rows, cols, mode):
    """dx (mma_i64), its error rescale (mma_er), dW (mma_i64_km; split: mma_part_km + mma_sum), the forward's
    fused epilogues (mma_rs_res, mma_rs_glu) == tensor ops; the quantizers (qe_*): interpreter == Metal."""
    needs_gpu()
    src, exe = more
    want = interp_file(src, T, rows, cols, mode)
    assert "FAIL" not in want and want.count(" ok\n") == 7, want
    r = subprocess.run([str(exe), str(T), str(rows), str(cols), str(mode)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want
