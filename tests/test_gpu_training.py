"""The float-free trainer on the Apple GPU (docs/gpu_training.md): bit-identical to the CPU.

- the GPU kernels behind the tensor trainer's tgpu_* entry points (tests/gpu_tensor_ops.tern: BitLinear
  forward with its residual / SwiGLU epilogues and backward, attention forward and backward, head + loss
  and head backward, and in GPU batches the iops.metal norms, RoPE, SwiGLU backward, adds and idot) ==
  the tensor ops of examples/int_tensor.tern == the interpreter (tern/tgpu.py: the specs), op by op and
  in one GPU batch, on awkward shapes (not multiples of the kernels' tiles) and edge values (int16 / int32
  extremes, saturations counted alike, saturated logits and the head backward's int64 fallback, head dot
  products beyond 2^24); a queued kernel's range flag is an error at the batch's end;
- the matrix-unit products (tests/gpu_mma.tern: the BitLinear forward, matvec_t, outer_acc8, matmul,
  matmul_t) == the CPU == the older GPU kernels, long sums and wrapping included;
- the tern-written GPU ops (examples/int_gpu.tern: gpu parallel for) == the tensor ops;
- the bit builtins (bit_and / bit_or / bit_xor / bit_shl / bit_shr): interpreter == compiled CPU ==
  GPU on edge values, and the GPU multiply's fast path;
- a 3-step micro-model training run on the GPU (each step one GPU batch, or op by op): log, every model
  array and every trit accumulator identical to the reference (tern/intref_trainstep.py).
"""

import contextlib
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
from tern import intref_bwd as B  # noqa: E402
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


@contextlib.contextmanager
def examples_path(**env):
    """TERN_PATH with examples/ (the programs import examples/int_tensor.tern), and env, while building or
    interpreting."""
    env = {"TERN_PATH": str(ROOT / "examples"), **env}
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def build_ex(src, exe):
    with examples_path():
        build(Path(src).read_text(), str(exe), str(src))
    return exe


def interp(path, *args, **env):
    out = []
    with examples_path(**env):
        Interpreter(out=out.append, argv=[str(a) for a in args]).run_file(str(path))
    return "".join(line + "\n" for line in out)


# The kernels behind the tgpu_* entry points (tests/gpu_tensor_ops.tern): (vocab, dim, heads, ffn), T, B, mode,
# model change. Widths 24 .. 1056 and ffn 52 .. 176 (no multiple of the 64-row / 32-term tiles), T 5 .. 130 (not
# multiples of the 16-token tiles), head dims 12, 10, 16, 96, 128 and 132 (> 128: attention stays on the CPU,
# inside the batch too); mode 1 / 3 edge values, "embed<k>": embedding scales << k (k = 18: logits saturate at
# int32, the head backward's terms beyond its float split: the int64 kernels; k = 7: terms near 2^37); mode 2
# with D > 1024: head dot products beyond 2^24.
OPS_SHAPES = [((40, 64, 4, 176), 5, 1, 0, ""), ((67, 40, 4, 52), 77, 1, 0, ""), ((131, 24, 2, 70), 65, 2, 0, ""),
              ((67, 40, 4, 52), 77, 1, 1, ""), ((131, 24, 2, 70), 32, 2, 1, "embed18"),
              ((40, 64, 4, 176), 65, 2, 2, "embed18"), ((67, 40, 4, 52), 77, 1, 1, "embed7"),
              ((40, 256, 2, 128), 129, 2, 3, ""), ((40, 96, 1, 64), 130, 1, 1, ""),
              ((67, 1056, 8, 64), 70, 1, 0, ""), ((131, 1056, 8, 64), 33, 1, 2, "")]


@pytest.fixture(scope="module")
def ops_exe(tmp_path_factory):
    d = tmp_path_factory.mktemp("ops")
    np.save(d / "dsilu.npy", B.DSILU.astype(np.int64))
    return build_ex(ROOT / "tests" / "gpu_tensor_ops.tern", d / "ops"), d / "dsilu.npy"


@pytest.mark.parametrize("dims,T,Bn,mode,change", OPS_SHAPES)
def test_tensor_gpu_kernels_bit_exact(ops_exe, tmp_path, dims, T, Bn, mode, change):
    exe, dsilu = ops_exe
    vocab, dim, heads, ffn = dims
    m = I.init_model(vocab, dim, 1, heads, ffn, seed=T)
    if change.startswith("embed"):
        m["embed.scale"] = m["embed.scale"] << int(change[5:])
    np.savez(tmp_path / "m.npz", **m)
    args = (tmp_path / "m.npz", T, Bn, mode, dsilu)
    cpu, _ = run(exe, *args, TERN_DEVICE="cpu")
    assert cpu.count("\n") == 57 and cpu.startswith("norm q"), cpu
    if mode > 0:
        assert int(cpu.split()[-1]) > 0  # saturations happened, and were counted alike everywhere
    # each call on its own: the kernels really ran (TERN_METAL_LOG)
    gpu, log = run(exe, *args, TERN_DEVICE="gpu", TERN_GPU_BATCH="0", TERN_METAL_LOG="1")
    assert gpu == cpu
    for what in ("bitlinear (mma)", "bitlinear_res (mma)", "bitlinear_glu (mma)", "bitlinear_bwd (mma)",
                 "head_loss", "head_bwd") + (("attend", "attn_bwd") if dim // heads <= 128 else ()):
        assert f"tern: {what} " in log, what
    assert "out of range" not in log
    assert ("tern: gemm (batched)" in log) == (change == "embed18")  # the head backward's int64 products
    # the step in one GPU batch (several when attention runs on the CPU), with and without the size routing
    gpu, log = run(exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1")
    assert gpu == cpu
    n = [int(line.split()[4]) for line in log.splitlines() if "tern: GPU batch of" in line]
    assert max(n) >= (40 if dim // heads <= 128 else 15), log
    assert "tern: head_bwd" not in log and "bitlinear (mma)" not in log  # (queued, not run one by one)
    assert "GPU batch kernels from tern/gpu/iops.tern" in log  # the batch kernels written in tern
    # the hand-written Metal kernels (TERN_GPU_KERNELS=metal) agree, batched and op by op
    assert run(exe, *args, TERN_DEVICE="gpu", TERN_GPU_KERNELS="metal")[0] == cpu
    assert run(exe, *args, TERN_DEVICE="gpu", TERN_GPU_BATCH="0", TERN_GPU_KERNELS="metal")[0] == cpu
    assert run(exe, *args, TERN_DEVICE="auto")[0] == cpu
    assert run(exe, *args, TERN_DEVICE="auto", TERN_GPU_BATCH="0")[0] == cpu
    # the GPU path's every 3rd call left to the tensor ops, in the middle of a batch
    assert run(exe, *args, TERN_DEVICE="gpu", TERN_TGPU_SKIP="3")[0] == cpu
    if T * Bn * dim <= 6000:  # the interpreter: tensor ops, and the specs (tern/tgpu.py)
        src = ROOT / "tests" / "gpu_tensor_ops.tern"
        assert interp(src, *args, TERN_DEVICE="cpu") == cpu
        assert interp(src, *args, TERN_DEVICE="gpu") == cpu


RANGE = """
import int_tensor as I
let M = load_imodel("{m}")
let EMB = iembed_get(M)
let TM = I.model(M, EMB.a, EMB.b)
let L = M.layers[0]
let T = 40
let x = cast(zeros("int64", [T, TM.D]) + 3000000, "int32")
if I.BATCH {{ gpu_batch_begin() }}
let h = I.inorm(x, TM.layers[0].attn_norm)
let y = I.bitlinear16(TM.layers[0].gate, L.gate, h)
if I.BATCH {{ gpu_batch_end() }}
print(tsum(tsum(cast(y, "int64"))))
"""


@pytest.mark.parametrize("dim,big,msg", [(80, False, None), (80, True, "tgpu_bitlinear: rescale multiplier"),
                                         (4160, False, None)])
def test_batch_range_flags(tmp_path, dim, big, msg):
    """Values the kernels can't take: op by op the tensor ops compute them (the same integers as on the CPU); in
    a GPU batch a flagged value (a rescale multiplier scale * a >= 2^44) is an error at the batch's end. Shapes
    the kernels can't take (a rescale accumulator 127 * 4160 >= 2^19) are decided before queuing: never an
    error."""
    m = I.init_model(67, dim, 1, 8, 8, seed=1)
    if dim == 4160:
        m["layers.0.gate.codes"][:] = 1
    if big:  # gains 64.0: units a ~ 2^23, times the scale 2^22
        m["layers.0.attn_norm"][:] = 64 << 16
        m["layers.0.gate.scale"] = np.int64(1 << 22)
    np.savez(tmp_path / "m.npz", **m)
    src = tmp_path / "r.tern"
    src.write_text(RANGE.format(m=tmp_path / "m.npz"))
    exe = build_ex(src, tmp_path / "r")
    want, _ = run(exe, TERN_DEVICE="cpu")
    assert run(exe, TERN_DEVICE="gpu", TERN_GPU_BATCH="0")[0] == want
    r = subprocess.run([str(exe)], capture_output=True, text=True, env={**os.environ, "TERN_DEVICE": "gpu"})
    if msg is None:
        assert r.returncode == 0 and r.stdout == want, r.stderr
    else:
        assert r.returncode != 0 and msg in r.stderr and "int_tensor.tern:" in r.stderr, r.stderr


@pytest.mark.parametrize("shape", [("37", "11"), ("5", "301"), ("130", "67"), ("64", "48")])
def test_tern_gpu_ops_match_tensor_ops(tmp_path, shape):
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
    exe = C.build(out / "train_int_tensor")
    # gpu / auto: each step in one GPU batch, or (TERN_GPU_BATCH=0) op by op; TERN_METAL_FUSE=0: the fused
    # BitLinear entries "not done" (the tensor ops); the interpreter with TERN_DEVICE=gpu: tern/tgpu.py (the specs)
    for device, mode, fuse, batch in (("gpu", "compiled", "1", "1"), ("auto", "compiled", "1", "1"),
                                      ("gpu", "compiled", "0", "1"), ("gpu", "compiled", "1", "0"),
                                      ("auto", "compiled", "1", "0"), ("gpu", "compiled", "0", "0"),
                                      ("cpu", "compiled", "1", "1"), ("gpu", "interp", "1", "1")):
        env = {**os.environ, "TERN_DEVICE": device, "TERN_METAL_FUSE": fuse, "TERN_GPU_BATCH": batch}
        log = C.strip_timing(C.run_tern(out, data, data, mode, timeout=600, env=env, exe=exe))
        assert log == ref_log, (device, mode, fuse, batch)
        bad, n = C.compare_models(out / "model_ref.npz", out / "model_out.npz")
        assert not bad and n == 71, (device, mode, fuse, batch, bad)
        assert not C.compare_states(ref_st, out / "state_out.npy"), (device, mode, fuse, batch)
    # batched: every op of the step queued (none logged on its own), one batch per step and evaluation
    r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), *C.tern_args(out, data, data)],
                       capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "TERN_DEVICE": "gpu", "TERN_METAL_LOG": "1"})
    assert r.returncode == 0, r.stderr
    assert r.stderr.count("tern: GPU batch of") >= 5
    for what in ("attn_bwd", "head_bwd", "bitlinear_bwd (mma)", "bitlinear_glu (mma)"):
        assert f"tern: {what}" not in r.stderr, what
    # unbatched: the attention kernels (tern/metal/iattn.metal), the fused head + loss and the head backward
    # (tern/metal/ihead.metal, without the int64 fallback) and the fused BitLinear kernels (imma.metal epilogues)
    r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), *C.tern_args(out, data, data)],
                       capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "TERN_DEVICE": "gpu", "TERN_METAL_LOG": "1", "TERN_GPU_BATCH": "0"})
    assert r.returncode == 0, r.stderr
    for what in ("attend", "attn_bwd", "head_loss", "head_bwd", "bitlinear_res (mma)", "bitlinear_glu (mma)",
                 "bitlinear_bwd (mma)"):
        assert f"tern: {what} " in r.stderr, what
    assert "out of range" not in r.stderr and "tern: gemm (batched)" not in r.stderr


# The matrix-unit kernels (tern/metal/imma.metal): BitLinear forward with the rescale on the GPU,
# matvec_t, outer_acc8, matmul / matmul_t on awkward shapes (nothing a multiple of the 64 x 64 tiles or
# the 32-term K slices), extremes (mode 1: rows of +-127 / -128, saturating rescale), and long sums
# (mode 2): more terms than one float accumulator may hold exactly (a missing flush is caught), and
# outer_acc8's int32 sums wrapping like the CPU's SDOT. TERN_DEVICE=gpu == cpu == gpu with the older
# kernels (TERN_METAL_MMA=0) == the interpreter.
MMA_SHAPES = [((67, 40, 4, 52), 77, 0), ((131, 100, 5, 70), 130, 0), ((40, 200, 4, 333), 515, 0),
              ((67, 40, 4, 52), 33, 1), ((40, 200, 4, 333), 130, 1), ((67, 1056, 8, 64), 70, 1),
              ((67, 40, 4, 52), 7, 2)]


@pytest.fixture(scope="module")
def mma_exe(tmp_path_factory):
    return build_ex(ROOT / "tests" / "gpu_mma.tern", tmp_path_factory.mktemp("mma") / "mma")


@pytest.mark.parametrize("dims,T,mode", MMA_SHAPES)
def test_mma_kernels_bit_exact(mma_exe, tmp_path, dims, T, mode):
    vocab, dim, heads, ffn = dims
    m = I.init_model(vocab, dim, 1, heads, ffn, seed=T)
    if mode == 1:
        for name in ("q", "gate", "down"):
            m[f"layers.0.{name}.scale"] = m[f"layers.0.{name}.scale"] << 6  # the rescale saturates
    np.savez(tmp_path / "m.npz", **m)
    args = (tmp_path / "m.npz", T, mode)
    cpu, _ = run(mma_exe, *args, TERN_DEVICE="cpu")
    gpu, log = run(mma_exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1")
    assert gpu == cpu, (gpu, cpu)
    assert "the matrix-unit kernels from tern/gpu/imma.tern" in log  # the kernels written in tern
    hand, log2 = run(mma_exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1", TERN_GPU_KERNELS="metal")
    assert hand == cpu and "from tern/gpu/imma.tern" not in log2  # the hand-written ones
    names = ("matmul_t (mma)", "outer_acc8 (mma)") if mode == 2 else (
        "bitlinear (mma)", "bitlinear_res (mma)", "matmul_t (mma)", "outer_acc8 (mma)", "matmul (mma)")
    for what in names:
        assert "tern: " + what in log, what
    if mode == 2:  # outer_acc8 without the K split over threadgroups: one part sums all T tokens
        assert run(mma_exe, *args, TERN_DEVICE="gpu", TERN_METAL_MMA_SPLIT="1")[0] == cpu
    old, log = run(mma_exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1", TERN_METAL_MMA="0")
    assert old == cpu and "(mma)" not in log
    if mode == 2:
        lines = cpu.splitlines()
        R = 140000
        assert lines[0].split()[1:] == [str(v) for v in (127 * R, -127 * R, -128 * R, 128 * R, -128 * R // 2)]
        wrap = lambda v: (v + 2**31) % 2**32 - 2**31  # noqa: E731
        for line, n in ((lines[2], 1100), (lines[4], 140000)):
            got = [int(v) for v in line.split()[2:]]
            assert got == [wrap(v * n) for v in (16129, -16256, -16256, 16384, 16256)], (n, got)
        assert 16129 * 140000 >= 2**31  # the int32 sums did wrap
    elif T * dim <= 13000:  # the interpreter (slow on the larger shapes, whose cpu == gpu == older kernels)
        assert interp(ROOT / "tests" / "gpu_mma.tern", *args) == cpu


MMA_RANGE = """
let M = load_imodel("{m}")
let L = M.layers[0]
let D = len(M.norm)
let T = 40
let q = ints_zeros(T * D)
parallel for i in 0..T * D {{ q[i] = 127 }}
q[5] = {qv}
let e = ints_zeros(T * 8)
e[7] = {ev}
print(len(matvec_t(L.gate.w, e)), len(outer_acc8(e, q, 8)))
"""


@pytest.mark.parametrize("qv,ev,msg", [(127, 127, None), (127, -128, None), (127, 128, "matvec_t: values must be int8"),
                                       (127, -129, "matvec_t: values must be int8"),
                                       (128, 0, "outer_acc8: values must be int8")])
def test_mma_range_errors(tmp_path, qv, ev, msg):
    """The matrix-unit kernels' range checks (int8 inputs): the CPU's errors, in its order, with TERN_DEVICE=gpu."""
    dim = 80
    np.savez(tmp_path / "m.npz", **I.init_model(67, dim, 1, 8, 8, seed=1))
    src = tmp_path / "r.tern"
    src.write_text(MMA_RANGE.format(m=tmp_path / "m.npz", qv=qv, ev=ev))
    exe = tmp_path / "r"
    build(src.read_text(), str(exe), str(src))
    for device in ("cpu", "gpu"):
        r = subprocess.run([str(exe)], capture_output=True, text=True, env={**os.environ, "TERN_DEVICE": device})
        if msg is None:
            assert r.returncode == 0 and r.stdout == f"{40 * dim} {8 * dim}\n", (device, r.stdout, r.stderr)
        else:
            assert r.returncode != 0 and msg in r.stderr, (device, r.stderr)
