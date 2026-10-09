"""The float-free trainer on the Apple GPU (docs/gpu_training.md): bit-identical to the CPU.

- the GPU-routed builtins (BitLinear forward, matvec_t, outer_acc8, tied head forward and
  backward; tern/rt_metal.m + tern/metal/igemm.metal) with TERN_DEVICE=gpu == TERN_DEVICE=cpu ==
  the interpreter, on awkward shapes (not multiples of the 64-row / 3-column / 16-token tiles);
- the tern-written GPU ops (examples/int_gpu.tern: gpu parallel for) == the C builtins;
- the bit builtins (bit_and / bit_or / bit_xor / bit_shl / bit_shr): interpreter == compiled CPU ==
  GPU on edge values, and the GPU multiply's fast path;
- a 3-step micro-model training run with TERN_DEVICE=gpu: log, every model array and every trit
  accumulator identical to the reference (tern/intref_trainstep.py) and to the CPU run.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phase2 import check_train_int as C  # noqa: E402
from tern import intref_init as I  # noqa: E402
from tern import intref_trainstep as S  # noqa: E402
from tern.compiler import build  # noqa: E402
from tern.interp import Interpreter  # noqa: E402

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang and Metal on Apple Silicon",
)


def run(exe, *args, **env):
    r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), *map(str, args)], capture_output=True,
                       text=True, env={**os.environ, **env}, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout, r.stderr


def interp(path, *args):
    out = []
    Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(path))
    return "".join(line + "\n" for line in out)


@pytest.mark.parametrize("dims,T", [((67, 40, 4, 52), 77), ((131, 24, 2, 70), 5), ((40, 64, 4, 176), 130)])
def test_routed_builtins_bit_exact(tmp_path, dims, T):
    vocab, dim, heads, ffn = dims
    np.savez(tmp_path / "m.npz", **I.init_model(vocab, dim, 1, heads, ffn, seed=T))
    src = ROOT / "tests" / "gpu_train_ops.tern"
    exe = tmp_path / "ops"
    build(src.read_text(), str(exe), str(src))
    cpu, _ = run(exe, tmp_path / "m.npz", T, TERN_DEVICE="cpu")
    gpu, log = run(exe, tmp_path / "m.npz", T, TERN_DEVICE="gpu", TERN_METAL_LOG="1")
    assert cpu.count("\n") == 16 and gpu == cpu
    for what in ("tern: gemm", "tern: gemm (batched)", "tern: matmul ", "tern: matmul_t"):
        assert what in log, what  # the products really ran on the GPU
    assert interp(src, tmp_path / "m.npz", T) == cpu


@pytest.mark.parametrize("shape", [("37", "11"), ("5", "301"), ("130", "67"), ("64", "48")])
def test_tern_gpu_ops_match_c(tmp_path, shape):
    src = ROOT / "examples" / "bench_gpu_ops.tern"
    exe = tmp_path / "bench"
    build(src.read_text(), str(exe), str(src))
    for env in ({}, {"TERN_PARALLEL": "cpu"}):
        out, _ = run(exe, *shape, "1", **env)
        lines = out.splitlines()
        n_ops = 9 if shape == ("64", "48") else 8  # + attention backward when the shape allows it
        assert len(lines) == n_ops and all(line.endswith("bit_exact true") for line in lines), out


BITS = """
fn mul32(x, c) { return bit_and(bit_and(x, 65535) * c + bit_shl(bit_and(bit_shr(x, 16) * c, 65535), 16), 4294967295) }
fn h(x) {
    let y = bit_xor(x, bit_shr(x, 16))
    y = mul32(y, 2146121005)
    y = bit_xor(y, bit_shr(y, 15))
    y = mul32(y, 2221713035)
    return bit_xor(y, bit_shr(y, 16))
}
fn f(a, b, k) { return bit_and(a, b) + 3 * bit_or(a, b) - bit_xor(a, b) + bit_shl(a, k) + bit_shr(b, k) }
let E = [0, 1, -1, 2, -2, 65535, -65536, 4294967295, 4611686018427387904, 0 - 4611686018427387904, INT_MAX, 0 - INT_MAX, 3486784401, 0 - 1743392200, 2147483647, 0 - 2147483648, 2147483648]
let n = len(E)
let a = ints_zeros(n * n)
let c = ints_zeros(n * n)
let a64 = ints_zeros(n * n * 64)
let c64 = ints_zeros(n * n * 64)
let k64 = ints_zeros(n * n * 64)
let i = 0
while i < n * n * 64 {
    let j = i - 64 * (i / 64)
    if j < 0 { j = j + 64 }
    let q = (i - j) / 64
    let r = q - n * (q / n)
    if r < 0 { r = r + n }
    a64[i] = E[(q - r) / n]
    c64[i] = E[r]
    k64[i] = j
    a[q] = a64[i]
    c[q] = c64[i]
    i = i + 1
}
let g = ints_zeros(n * n * 64)
gpu parallel for i in 0..len(g) { g[i] = f(a64[i], c64[i], k64[i]) }
let p = ints_zeros(n * n * 64)
parallel for i in 0..len(p) { p[i] = f(a64[i], c64[i], k64[i]) }
let m = ints_zeros(n * n)
gpu parallel for i in 0..len(m) { m[i] = a[i] * c[i] + h(bit_and(a[i], 4294967295)) }
let s = 0
i = 0
while i < len(g) {
    s = s + g[i] * (i + 1)
    if g[i] != p[i] { print("gpu != cpu at", i) }
    i = i + 1
}
i = 0
while i < len(m) {
    s = s + m[i] * (i + 7)
    if m[i] != a[i] * c[i] + h(bit_and(a[i], 4294967295)) { print("gpu multiply differs at", i) }
    i = i + 1
}
print(s, h(0), h(1), h(4294967295), h(123456789))
print(bit_shl(1, 63), bit_shl(3, 62), bit_shr(-5, 1), bit_shr(INT_MAX, 63), bit_xor(-1, 0))
"""


def test_bit_builtins(tmp_path):
    src = tmp_path / "bits.tern"
    src.write_text(BITS)
    want = interp(src)
    exe = tmp_path / "bits"
    build(BITS, str(exe), str(src))
    got, _ = run(exe)
    assert got == want
    lines = want.splitlines()
    assert len(lines) == 2  # no mismatch lines
    assert lines[0].split()[1:] == ["0", "1753845952", "1734902346", "2834422664"]  # lowbias32 (C reference)
    assert run(exe, TERN_PARALLEL="cpu")[0] == want
    bad = tmp_path / "bad.tern"
    bad.write_text("let k = ints_zeros(1)\nk[0] = 64\ngpu parallel for i in 0..1 { k[i] = bit_shl(1, k[i]) }\n")
    exe2 = tmp_path / "bad"
    build(bad.read_text(), str(exe2), str(bad))
    r = subprocess.run([str(exe2)], capture_output=True, text=True)
    assert r.returncode != 0 and "bit_shl: shift 64 out of range 0..63" in r.stderr


@pytest.mark.parametrize("err_dw", [S.ERR_DW_INT8, S.ERR_DW_TERNARY])
def test_micro_training_gpu_bit_identical(tmp_path, err_dw):
    from tests.test_train_int import setup

    m, hp, out, data = setup(tmp_path, 3, err_dw, lr_embed=65536, lr_gain=300, lr_scale=20000)
    ref_log, _, ref_st = C.run_reference(out, m, hp, data, data)
    exe = C.build(out / "train_int")
    for device in ("gpu", "cpu"):
        log = C.strip_timing(C.run_tern(out, data, data, "compiled", timeout=600,
                                        env={**os.environ, "TERN_DEVICE": device}, exe=exe))
        assert log == ref_log, device
        bad, n = C.compare_models(out / "model_ref.npz", out / "model_out.npz")
        assert not bad and n == 71, (device, bad)
        assert not C.compare_states(ref_st, out / "state_out.npy"), device
