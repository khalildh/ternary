"""The trit update's GPU kernel (tern/gpu/iops.tern tu_update -> tern/metal/iops_tern.metal; the hand-written
tern/metal/iops.metal tu_update computes the same formula) at every accumulator format, frac F = 0 (whole levels)
and the finer accumulators F = 2, 3, 5 (docs/integer_update.md "Finer accumulators").

tests/gpu_tu_update.tern launches the kernel step after step against the CPU update (examples/trit_update.tern
`update`, itself pinned to the spec tern/intref_update.py by tests/test_ptrit.py):

- in the interpreter: the kernel's reference semantics (tern/gpuk_sim.py), every check ok, the PRNG keys the
  spec's (runs anywhere: this is what pins the kernel's integer semantics on a machine without a GPU);
- as PTX in the PTX simulator (tern/ptxsim.py) and compiled through the fake CUDA driver on Linux: the same output;
- compiled with Metal on Apple Silicon: the same output, and the GPU batch path (`queue` / `finish` with F > 0,
  TERN_DEVICE=gpu) equal to the CPU update after every step. Without a Metal device these are skipped: the Metal
  source is generated from the same tern (test_gpu_iops.py checks it is current) but no Metal compiler runs here.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

from tern import target
from tern.interp import Interpreter
from tern.intref_bwd import prng_key

from test_parallel import needs_gpu

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "tern" / "gpu" / "iops.tern"
DRIVER = ROOT / "tests" / "gpu_tu_update.tern"


@pytest.fixture
def driver(tmp_path, monkeypatch):
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    src = tmp_path / "tu.tern"
    src.write_text(KERNELS.read_text() + DRIVER.read_text())
    return src


def interp(src, *args, backend=None):
    old = os.environ.pop("TERN_GPUK_BACKEND", None)
    if backend:
        os.environ["TERN_GPUK_BACKEND"] = backend
    try:
        out = []
        Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(src))
        return "".join(line + "\n" for line in out)
    finally:
        os.environ.pop("TERN_GPUK_BACKEND", None)
        if old is not None:
            os.environ["TERN_GPUK_BACKEND"] = old


def checked(out, cases):
    bad = [line for line in out.splitlines() if line.endswith("FAIL")]
    assert not bad, bad
    assert out.count(" ok\n") == 2 * cases, out
    for name, F in re.findall(r"tu_update (\w) \d+x\d+ F=(\d)", out):
        assert int(F) in (0, 2, 3, 5)
    seeds = {}  # the driver's seed per case: 123456789 + R 2^32
    for line in out.splitlines():
        m = re.match(r"tu_update (\w) (\d+)x(\d+)", line)
        if m:
            seeds[m.group(1)] = 123456789 + int(m.group(2)) * 4294967296
    for name, t, key in re.findall(r"^(\w) step (\d+) key (\d+)", out, re.M):
        assert int(key) == prng_key(seeds[name], int(t)), (name, t)
    flips = [int(f) for f in re.findall(r"F=[1-5] flips (\d+)", out)]
    assert sum(flips) > 500  # the finer formats do move trits (and their accumulators hold fractions: "range")


def test_tu_kernel_equals_cpu_update_interpreter(driver):
    checked(interp(driver, 1), 8)


def test_tu_kernel_ptx_simulator_equals_interpreter(driver):
    want = interp(driver, 0)
    checked(want, 5)
    assert interp(driver, 0, backend="ptx") == want


def _build(src, tmp_path):
    from tern.compiler import build

    exe = tmp_path / "prog"
    build(src.read_text(), exe, str(src))
    return exe


def _run(exe, args, env):
    t = 1800 * target.TIME_SCALE
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", str(exe), *args], capture_output=True, text=True,
                       cwd=ROOT, env={**os.environ, **env}, timeout=t + 60)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_tu_kernel_compiled_through_fake_cuda(driver, tmp_path):
    if not (target.RUNS_COMPILED and target.LINUX):
        pytest.skip("needs compiled code on Linux")
    lib = tmp_path / "libcuda.so.1"
    subprocess.run(target.cc("-O1", "-shared", "-fPIC", "-o", str(lib), str(ROOT / "tests" / "fake_cuda" / "fake_cuda.c")),
                   check=True)
    env = {"TERN_LIBCUDA": str(lib), "TERN_FAKE_CUDA_ROOT": str(ROOT)}
    assert _run(_build(driver, tmp_path), ["0"], env) == interp(driver, 0)


def test_tu_kernel_metal_equals_interpreter(driver, tmp_path):
    needs_gpu()
    want = interp(driver, 1)
    checked(want, 8)
    exe = _build(driver, tmp_path)
    for env in ({}, {"TERN_GPU_KERNELS": "metal"}):  # the kernels from tern, then the hand-written ones
        assert _run(exe, ["1"], env) == want, env


# The GPU batch path of the update (examples/trit_update.tern queue / finish -> tgpu_trit_update -> tu_part,
# tu_final, tu_update) with finer accumulators, against the CPU update on a copy, after every step.
QUEUE = """
import trit_update as U

fn chain(R, C, F) {
    let w0 = cast(floordiv(rand32([R, C], R + C, 1), 1431655766) - 1, "trit")
    let wc = cast(w0, "ptrit")
    let wg = cast(w0, "ptrit")
    let sc = U.state_frac(wc, 99 + R, F)
    let sg = U.state_frac(wg, 99 + R, F)
    let D = ints_zeros(4)
    let ok = true
    let queued = 0
    for t in 1..7 {
        let G = (rand32([R, C], 5, t) - 2147483648) / 1000
        let fc = U.update(wc, sc, G, 7864 * 8 * t, 200 * t)
        gpu_batch_begin()
        let q = U.queue(wg, sg, to_ints(reshape(G, [R * C])), 7864 * 8 * t, 200 * t, D, 0, true)
        gpu_batch_end()
        let fg = 0
        if q {
            fg = U.finish(sg, D, 0)
            queued = queued + 1
        } else {
            fg = U.update(wg, sg, G, 7864 * 8 * t, 200 * t)
        }
        if -((cast(wc, "int8") == cast(wg, "int8")) & (tensor_of(U.acc_ints(sc)) == tensor_of(U.acc_ints(sg))) &
             fc == fg) { ok = false }
        for i in 0..5 { if U.stats(sc)[i] != U.stats(sg)[i] { ok = false } }
    }
    print(R, C, F, "queued", queued, "same", ok)
}
chain(5, 7, 5)
chain(66, 129, 5)
chain(130, 67, 2)
chain(64, 64, 0)
"""


def test_queue_finer_accumulators_on_gpu(tmp_path, monkeypatch):
    needs_gpu()
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    src = tmp_path / "q.tern"
    src.write_text(QUEUE)
    out = _run(_build(src, tmp_path), [], {"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"})
    lines = out.splitlines()
    assert len(lines) == 4 and all(line.endswith("queued 6 same true") for line in lines), out
