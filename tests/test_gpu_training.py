"""The float-free trainer on the Apple GPU (docs/gpu_training.md): bit-identical to the CPU.

- the GPU-routed builtins (BitLinear forward, matvec_t, outer_acc8, tied head forward and
  backward; tern/rt_metal.m + tern/metal/igemm.metal) with TERN_DEVICE=gpu == TERN_DEVICE=cpu ==
  the interpreter, on awkward shapes (not multiples of the 64-row / 3-column / 16-token tiles);
- the fused attention kernels (iattend_seq, iattn_bwd; tern/metal/iattn.metal) on awkward shapes and
  edge values: TERN_DEVICE=gpu == auto == cpu == the interpreter, saturation counts included;
- the head and loss kernels (ihead_seq, the fused ihead_loss, ihead_bwd; tern/metal/ihead.metal) on
  awkward shapes and edge values (saturated logits, targets 0 and V - 1, the int64 fallback of
  ihead_bwd), and ihead_bwd's range errors in the CPU's order;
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
from tern.runtime import TernError  # noqa: E402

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
    assert cpu.count("\n") == 16
    # the matrix-unit kernels (tern/metal/imma.metal), and the older integer kernels (TERN_METAL_MMA=0)
    for mma, names in (("1", ("ibitlinear_seq (mma)", "matmul_t (mma)", "outer_acc8 (mma)")),
                       ("0", ("gemm", "matmul ", "matmul_t "))):
        gpu, log = run(exe, tmp_path / "m.npz", T, TERN_DEVICE="gpu", TERN_METAL_LOG="1", TERN_METAL_MMA=mma)
        assert gpu == cpu, mma
        for what in names + ("ihead_seq", "ihead_bwd"):
            assert "tern: " + what in log, (mma, what)  # the products really ran on the GPU
        assert ("(mma)" in log) == (mma == "1")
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
    # gpu / auto: the fused BitLinear builtins (TERN_METAL_FUSE=0: the unfused ops); cpu: the unfused ops;
    # the interpreter with TERN_DEVICE=gpu: the fused builtins' definitions (tern/intops_fused.py)
    # each step in one GPU batch (gpu_batch_begin / end), or with TERN_GPU_BATCH=0 op by op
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
    # batched: every op of the step queued (none logged on its own), one batch per step
    r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), *C.tern_args(out, data, data)],
                       capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "TERN_DEVICE": "gpu", "TERN_METAL_LOG": "1"})
    assert r.returncode == 0, r.stderr
    assert r.stderr.count("tern: GPU batch of") >= 3
    for what in ("iattn_bwd", "ihead_bwd", "ibitlinear_bwd", "ibitlinear_glu"):  # (the evaluations are not batched)
        assert f"tern: {what}" not in r.stderr, what
    # unbatched: the gpu run really used the attention kernels (tern/metal/iattn.metal), in range
    r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), *C.tern_args(out, data, data)],
                       capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "TERN_DEVICE": "gpu", "TERN_METAL_LOG": "1", "TERN_GPU_BATCH": "0"})
    assert r.returncode == 0, r.stderr
    assert "tern: iattend_seq" in r.stderr and "tern: iattn_bwd" in r.stderr and "out of range" not in r.stderr
    # and the fused head + loss and the head backward (tern/metal/ihead.metal), without the int64 fallback
    assert "tern: ihead_loss" in r.stderr and "tern: ihead_bwd" in r.stderr and "tern: gemm (batched)" not in r.stderr
    # and the fused BitLinear builtins (tern/metal/imma.metal epilogues): no unfused product left
    for what in ("ibitlinear_res", "ibitlinear_glu", "ibitlinear_bwd"):
        assert f"tern: {what} (mma)" in r.stderr, what
    assert "tern: matmul_t" not in r.stderr and "tern: outer_acc8" not in r.stderr


# The fused attention kernels (tern/metal/iattn.metal): B, T, D, H, mode (tests/gpu_attn.tern). T not a
# multiple of the 16-row tiles; head dims 5, 12, 15, 16, 32, 40, 64, 96, 128 (both kernel instances,
# odd ones); mode 1/3 edge values (int16 extremes, dO near +-2^31, saturations counted; every q.k pair
# product 2^30), mode 2 one v outside int16 (the GPU backward hands over to the CPU).
ATTN_SHAPES = [(1, 5, 24, 2, 0), (2, 77, 64, 4, 0), (3, 33, 15, 3, 1), (1, 40, 64, 1, 3), (1, 77, 40, 5, 2),
               (1, 17, 48, 4, 1), (1, 130, 96, 1, 1), (2, 256, 128, 2, 0), (1, 256, 256, 2, 1), (2, 129, 64, 2, 3)]


@pytest.fixture(scope="module")
def attn_exe(tmp_path_factory):
    src = ROOT / "tests" / "gpu_attn.tern"
    exe = tmp_path_factory.mktemp("attn") / "attn"
    build(src.read_text(), str(exe), str(src))
    return exe


@pytest.mark.parametrize("shape", ATTN_SHAPES)
def test_attention_kernels_bit_exact(attn_exe, shape):
    B, T, D, H, mode = shape
    cpu, _ = run(attn_exe, *shape, TERN_DEVICE="cpu")
    gpu, log = run(attn_exe, *shape, TERN_DEVICE="gpu", TERN_METAL_LOG="1")
    assert gpu == cpu and cpu.count("\n") == (4 if mode == 2 else 7), cpu
    if mode == 2:  # out of the kernels' range: the GPU ran, saw it, and the CPU recomputed
        assert "tern: iattn_bwd" in log and "input out of range: CPU" in log
    else:
        assert "tern: iattend_seq" in log and "tern: iattn_bwd" in log and "out of range" not in log, log
    if mode in (1, 3):
        assert int(cpu.split()[-1]) > 0  # saturations happened and were counted alike
    assert "the attention kernels from tern/gpu/iattn.tern" in log  # written in tern; the hand-written ones agree:
    assert run(attn_exe, *shape, TERN_DEVICE="gpu", TERN_GPU_KERNELS="metal")[0] == cpu
    auto, log = run(attn_exe, *shape, TERN_DEVICE="auto", TERN_METAL_LOG="1")
    assert auto == cpu
    if B * T * D <= 10000:
        assert interp(ROOT / "tests" / "gpu_attn.tern", *shape) == cpu


# The head and the loss (tern/metal/ihead.metal): ihead_seq, the fused ihead_loss (== iloss_seq of
# ihead_seq) and ihead_bwd (the float-split products) on awkward shapes (vocab 40, 67, 131; N not a
# multiple of the 64-row tiles), and on edge values: int8 extremes, targets 0 and V - 1, and with
# embedding scales 2^18 times larger, logits saturated at int32 and ihead_bwd's terms beyond the
# split range (its int64 fallback); D > 1024 with head dot products beyond 2^24 (the float sums are
# flushed into int32 mid-row). TERN_DEVICE=gpu == auto == cpu == the interpreter.
HEAD_SHAPES = [((40, 64, 4, 176), 5, 0), ((67, 40, 4, 52), 77, 0), ((131, 24, 2, 70), 130, 0), ((67, 40, 4, 52), 77, 1),
               ((131, 24, 2, 70), 64, 1), ((40, 64, 4, 176), 130, 2), ((131, 24, 2, 70), 77, 2),
               ((67, 1056, 8, 64), 70, 0), ((131, 1056, 8, 64), 33, 3),  # D > 1024: float sums flushed mid-row
               ((67, 40, 4, 52), 77, 4)]  # ihead_bwd's terms near the top of the split range (~2^37)


@pytest.fixture(scope="module")
def head_exe(tmp_path_factory):
    src = ROOT / "tests" / "gpu_head_loss.tern"
    exe = tmp_path_factory.mktemp("head") / "head"
    build(src.read_text(), str(exe), str(src))
    return exe


@pytest.mark.parametrize("dims,N,mode", HEAD_SHAPES)
def test_head_loss_kernels_bit_exact(head_exe, tmp_path, dims, N, mode):
    vocab, dim, heads, ffn = dims
    m = I.init_model(vocab, dim, 1, heads, ffn, seed=N)
    if mode == 2:
        m["embed.scale"] = m["embed.scale"] << 18
    if mode == 4:
        m["embed.scale"] = m["embed.scale"] << 7
    if mode == 3:  # with rows of +-127 activations: |dot products| > 2^24 with odd partial sums
        m["embed.q"][0] = np.where(np.arange(dim) % 8 == 0, 127, 126)
        m["embed.q"][1] = -128
        m["embed.scale"][:2] = 1 << 25  # logits ~ 4 dot: unsaturated, every unit of dot visible
    np.savez(tmp_path / "m.npz", **m)
    args = (tmp_path / "m.npz", N, {0: 0, 1: 1, 2: 1, 3: 2, 4: 1}[mode])
    cpu, _ = run(head_exe, *args, TERN_DEVICE="cpu")
    gpu, log = run(head_exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1")
    assert gpu == cpu and cpu.count("\n") == 10, cpu
    assert "fused == unfused true true true true" in cpu
    for what in ("tern: ihead_seq", "tern: ihead_loss", "tern: ihead_bwd"):
        assert what in log, what  # the kernels really ran
    tern, log = run(head_exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1", TERN_GPU_KERNELS="tern")
    assert tern == cpu and "the head kernels from tern/gpu/ihead.tern" in log  # the same kernels written in tern
    rng = [int(v) for v in cpu.splitlines()[1].split()[2:]]
    if mode == 2:  # saturated logits; ihead_bwd's products were redone by the int64 kernels
        assert rng == [-2**31, 2**31 - 1] and "tern: gemm (batched)" in log
    else:
        assert max(map(abs, rng)) < 2**31 - 1 and "tern: gemm (batched)" not in log
    assert run(head_exe, *args, TERN_DEVICE="auto")[0] == cpu
    assert interp(ROOT / "tests" / "gpu_head_loss.tern", *args) == cpu


BWD_RANGE = """
let M = load_imodel("{m}")
let D = len(M.norm)
let V = 67
let N = 77
let q = ints_zeros(N * D)
let a = ints_zeros(N)
let dl = ints_zeros(N * V)
dl[N * V - 2] = {dl}
q[5] = {q}
let hb = ihead_bwd(M, q, a, dl)
print(len(hb.a))
"""


@pytest.mark.parametrize("dl,q,msg", [(2**31, 0, "dlogits int32"), (-2**31, 0, "dlogits int32"),
                                      (2**31 - 1, 0, None), (2**31, 128, "dlogits int32"),
                                      (0, 128, "activations must be int8")])
def test_head_bwd_range_errors(tmp_path, dl, q, msg):
    """ihead_bwd's range errors on the GPU (the kernels flag the dlogits): same errors, same order."""
    np.savez(tmp_path / "m.npz", **I.init_model(67, 40, 1, 4, 52, seed=1))
    src = tmp_path / "bwd.tern"
    src.write_text(BWD_RANGE.format(m=tmp_path / "m.npz", dl=dl, q=q))
    exe = tmp_path / "bwd"
    build(src.read_text(), str(exe), str(src))
    for device in ("cpu", "gpu"):
        r = subprocess.run([str(exe)], capture_output=True, text=True, env={**os.environ, "TERN_DEVICE": device})
        if msg is None:
            assert r.returncode == 0 and r.stdout == "3080\n", (device, r.stderr)
        else:
            assert r.returncode != 0 and msg in r.stderr, (device, r.stderr)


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
    src = ROOT / "tests" / "gpu_mma.tern"
    exe = tmp_path_factory.mktemp("mma") / "mma"
    build(src.read_text(), str(exe), str(src))
    return exe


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
        "ibitlinear_seq (mma)", "matmul_t (mma)", "outer_acc8 (mma)", "matmul (mma)")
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
let x = ints_zeros(T * D)
parallel for i in 0..T * D {{ x[i] = 3000000 }}
let h = inorm_seq(x, L.attn_norm)
h.q[5] = {qv}
let e = ints_zeros(T * 8)
e[7] = {ev}
print(len(matvec_t(L.gate.w, e)), len(outer_acc8(e, h.q, 8)))
print(len(ibitlinear_seq(L.gate, h)))
"""


@pytest.mark.parametrize("qv,ev,msg", [(127, 127, None), (127, -128, None), (127, 128, "matvec_t: values must be int8"),
                                       (127, -129, "matvec_t: values must be int8"),
                                       (128, 0, "outer_acc8: values must be int8"),
                                       (-128, 0, "ibitlinear_seq: activations must be int8"),
                                       (127, 0, "irescale: accumulator out of range")])
def test_mma_range_errors(tmp_path, qv, ev, msg):
    """The matrix-unit kernels' range checks (int8 inputs, the rescale's accumulator bound |acc| < 2^19):
    the CPU's errors, in its order, with TERN_DEVICE=gpu."""
    dim = 4160 if msg and "irescale" in msg else 80  # gate rows of all +1 trits: 127 * 4160 >= 2^19
    m = I.init_model(67, dim, 1, 8, 8, seed=1)
    if dim == 4160:
        m["layers.0.gate.codes"][:] = 1
    np.savez(tmp_path / "m.npz", **m)
    src = tmp_path / "r.tern"
    src.write_text(MMA_RANGE.format(m=tmp_path / "m.npz", qv=qv, ev=ev))
    exe = tmp_path / "r"
    build(src.read_text(), str(exe), str(src))
    for device in ("cpu", "gpu"):
        r = subprocess.run([str(exe)], capture_output=True, text=True, env={**os.environ, "TERN_DEVICE": device})
        if msg is None:
            assert r.returncode == 0 and r.stdout == f"{40 * dim} {8 * dim}\n320\n", (device, r.stdout, r.stderr)
        else:
            assert r.returncode != 0 and msg in r.stderr, (device, r.stderr)


# The fused BitLinear builtins (tests/gpu_fused.tern; tern/rt_metal.m rt_bl_*_gpu, tern/metal/imma.metal
# mma_rs_res / mma_rs_glu / mma_er / qe_*): ibitlinear_res, ibitlinear_glu and ibitlinear_bwd == the unfused
# builtins they are defined as, with TERN_DEVICE=gpu == auto == cpu == gpu with TERN_METAL_FUSE=0 == the
# interpreter, on awkward shapes and (mode 1) extremes: residual adds and the dx rescale / sum saturating
# (counts compared), errors at +-(2^31 - 1), zero rows, PRNG seeds above 2^32.
FUSED_SHAPES = [((67, 40, 4, 52), 77, 0), ((131, 100, 5, 70), 130, 1), ((40, 200, 4, 333), 515, 0),
                ((67, 40, 4, 52), 33, 1), ((67, 1056, 8, 64), 70, 0), ((40, 64, 4, 176), 5, 1)]


@pytest.fixture(scope="module")
def fused_exe(tmp_path_factory):
    src = ROOT / "tests" / "gpu_fused.tern"
    exe = tmp_path_factory.mktemp("fused") / "fused"
    build(src.read_text(), str(exe), str(src))
    return exe


@pytest.mark.parametrize("dims,T,mode", FUSED_SHAPES)
def test_fused_builtins_bit_exact(fused_exe, tmp_path, dims, T, mode):
    vocab, dim, heads, ffn = dims
    m = I.init_model(vocab, dim, 1, heads, ffn, seed=T)
    if mode == 1:  # large BitLinear scales (below ierr_rescale's 2^24): the rescales saturate
        for name in ("q", "o", "gate", "up", "down"):
            m[f"layers.0.{name}.scale"] = np.minimum(m[f"layers.0.{name}.scale"] << 6, (1 << 24) - 1)
    np.savez(tmp_path / "m.npz", **m)
    args = (tmp_path / "m.npz", T, mode)
    cpu, _ = run(fused_exe, *args, TERN_DEVICE="cpu")
    lines = cpu.splitlines()
    assert len(lines) == 27, cpu
    for line in lines:
        if "fused == unfused" in line:
            f = line.split()
            assert "false" not in f, line
            if "saturations" in line:
                assert f[-1] == f[-2], line  # the fused call counted the unfused calls' saturations
    if mode == 1:
        assert int(lines[-1].split()[-1]) > 0  # the dx rescale and sum saturated
    gpu, log = run(fused_exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1")
    assert gpu == cpu
    for what, n in (("ibitlinear_res", 2), ("ibitlinear_glu", 3), ("ibitlinear_bwd", 4)):
        assert log.count(f"tern: {what} (mma)") == n, what  # the fused kernels ran
    assert run(fused_exe, *args, TERN_DEVICE="auto")[0] == cpu
    nofuse, log = run(fused_exe, *args, TERN_DEVICE="gpu", TERN_METAL_FUSE="0", TERN_METAL_LOG="1")
    assert nofuse == cpu and "ibitlinear_bwd (mma)" not in log
    if T * dim <= 13000:
        assert interp(ROOT / "tests" / "gpu_fused.tern", *args) == cpu


FUSED_RANGE = """
let M = load_imodel("{m}")
let L = M.layers[0]
let D = len(M.norm)
let F = len(L.mlp_subln)
let T = 40
let x = ints_zeros(T * D)
parallel for i in 0..T * D {{ x[i] = 3000000 }}
let h = inorm_seq(x, L.attn_norm)
h.q[5] = {qv}
h.a[3] = {av}
let e = ints_zeros(T * F)
parallel for i in 0..T * F {{ e[i] = 1000 }}
e[7] = {ev}
let G = ibitlinear_bwd(L.gate, e, h, 4294967298, 3, 1, ints_zeros(0))
print(len(G.a), len(G.b))
let r = ibitlinear_res(L.o, h, x)
let g = ibitlinear_glu(L.gate, L.up, h, M.silu, 6)
print(len(r), len(g.c))
"""


@pytest.mark.parametrize("qv,av,ev,big,msg", [
    (127, 1000, 2**31 - 1, 0, None), (127, 1000, 2**31, 0, "iqerr8: errors must fit int32"),
    (127, 1000, -2**31, 0, "iqerr8: errors must fit int32"), (128, 1000, 0, 0, "outer_acc8: values must be int8"),
    (-128, 1000, 0, 0, "ibitlinear_seq: activations must be int8"), (127, -1, 0, 0, "iqerr8w: units out of range"),
    (128, 1000, 2**31, 0, "iqerr8: errors must fit int32"),  # the first of two errors, as on the CPU
    (127, 1000, 1000, 1, "ierr_rescale: accumulator out of range"),  # 127 x 33100 rows >= 2^22
    (127, 1000, 1000, 2, "irescale: accumulator out of range")])  # gate rows of 4160 +1 trits x 127 >= 2^19
def test_fused_range_errors(tmp_path, qv, av, ev, big, msg):
    """The fused builtins' range errors on the GPU (flagged in the kernels, or the unfused fallback for
    argument errors): the CPU's errors, in its order."""
    dim, ffn = {0: (40, 52), 1: (16, 33100), 2: (4160, 8)}[big]
    m = I.init_model(67, dim, 1, 2 if big == 1 else 4, ffn, seed=1)
    if big:
        m["layers.0.gate.codes"][:] = 1
    np.savez(tmp_path / "m.npz", **m)
    src = tmp_path / "r.tern"
    src.write_text(FUSED_RANGE.format(m=tmp_path / "m.npz", qv=qv, av=av, ev=ev))
    exe = tmp_path / "r"
    build(src.read_text(), str(exe), str(src))
    for device in ("cpu", "gpu"):
        r = subprocess.run([str(exe)], capture_output=True, text=True,
                           env={**os.environ, "TERN_DEVICE": device, "TERN_METAL_LOG": "1"})
        if msg is None:
            want = f"{40 * dim} {ffn * dim}\n{40 * dim} {40 * ffn}\n"
            assert r.returncode == 0 and r.stdout == want, (device, r.stdout, r.stderr[-500:])
        else:
            assert r.returncode != 0 and msg in r.stderr, (device, r.stderr[-500:])
        if device == "gpu" and av >= 0:  # (a unit out of range: the unfused fallback raises)
            assert "tern: ibitlinear_bwd (mma)" in r.stderr


# GPU batches (tests/gpu_batch.tern; tern/rt_gpu_batch.m, its kernels written in tern: tern/gpu/iops.tern, and
# the hand-written tern/metal/iops.metal with TERN_GPU_KERNELS=metal): every batch-aware builtin
# queued in one batch == the CPU builtins (TERN_DEVICE=cpu: no batch) == auto == the interpreter, on awkward
# shapes and (mode 1) extremes: saturating adds and rescales (counts compared), errors at +-(2^31 - 1), zero
# rows, idot sums clamped at +-2^62, an attention gradient from outside the batch (checked on the CPU);
# head dim 132 (> 128): attention on the CPU inside the batch (the queued work runs first); the trit update's
# first step on the CPU, the next two queued. Also under TERN_GC_STRESS=1 (every queued operand stays alive).
BATCH_SHAPES = [((67, 40, 4, 52), 77, 0), ((131, 100, 5, 70), 130, 1), ((40, 64, 4, 176), 5, 1),
                ((67, 1056, 8, 64), 70, 0), ((67, 40, 4, 52), 33, 1)]


@pytest.fixture(scope="module")
def batch_exe(tmp_path_factory):
    src = ROOT / "tests" / "gpu_batch.tern"
    exe = tmp_path_factory.mktemp("batch") / "batch"
    build(src.read_text(), str(exe), str(src))
    return exe


@pytest.mark.parametrize("dims,T,mode", BATCH_SHAPES)
def test_gpu_batch_bit_exact(batch_exe, tmp_path, dims, T, mode):
    vocab, dim, heads, ffn = dims
    np.savez(tmp_path / "m.npz", **I.init_model(vocab, dim, 1, heads, ffn, seed=T))
    args = (tmp_path / "m.npz", T, mode)
    cpu, _ = run(batch_exe, *args, TERN_DEVICE="cpu")
    assert cpu.startswith("iadd ") and cpu.count("\n") > 40, cpu
    assert mode == 0 or int(cpu.splitlines()[-1].split()[-1]) > 0  # saturations counted
    gpu, log = run(batch_exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1")
    assert gpu == cpu
    n_ops = [int(line.split()[4]) for line in log.splitlines() if "GPU batch of" in line]
    assert max(n_ops) >= 25, log  # the forward (and more) in one batch
    assert "GPU batch kernels from tern/gpu/iops.tern" in log  # the kernels written in tern (tern/gpu/iops.tern)
    hand, log = run(batch_exe, *args, TERN_DEVICE="gpu", TERN_METAL_LOG="1", TERN_GPU_KERNELS="metal")
    assert hand == cpu and "kernels from tern/metal/iops.metal (hand-written)" in log
    assert run(batch_exe, *args, TERN_DEVICE="auto")[0] == cpu
    if mode == 1:
        assert run(batch_exe, *args, TERN_DEVICE="gpu", TERN_GC_STRESS="1")[0] == cpu
    if T * dim <= 13000:
        assert interp(ROOT / "tests" / "gpu_batch.tern", *args) == cpu


BATCH_ERR = """let M = load_imodel("{m}")
let L = M.layers[0]
let D = len(M.norm)
let F = len(L.mlp_subln)
let H = M.n_heads
let V = len(iembed_get(M).b)
let T = 40
let x = ints_zeros(T * D)
parallel for i in 0..T * D {{ x[i] = 3000000 - i * 1000 }}
let e = ints_zeros(T * F)
parallel for i in 0..T * F {{ e[i] = 1000 + i }}
let h2 = inorm_seq(x, L.attn_norm)
let bad = ints_zeros(T * D)
let DD = ints_zeros(4)
let FL = ints_zeros(2)
let st = train_state(L.gate.w, 5)
let G1 = ints_zeros(F * D)
trit_update(L.gate.w, st, G1, 1000, 100)
let aa = ints_zeros(T)
let dl = ints_zeros(T * V)
let tgt = ints_zeros(T)
{setup}
gpu_batch_begin()
let h = inorm_seq(x, L.attn_norm)
let y = iaddc(ibitlinear_seq(L.q, h), x)
{fault}
let w = iaddc(y, ints_zeros(3))
gpu_batch_end()
print(len(w))
"""


@pytest.mark.parametrize("setup,fault,msg", [
    ("", "", "iaddc: lengths"),
    ("h2.a[3] = 1125899906842624", "let f = ibitlinear_seq(L.q, h2)", "irescale: multiplier out of range"),
    ("bad[5] = 2147483649", "idot_into(DD, 0, bad, x, 0)", "idot: values must be within +-2^31"),
    ("G1[7] = 1099511627776", "trit_update_into(L.gate.w, st, G1, 1000, 100, FL, 0)",
     "trit_update: gradient must fit int32"),
    ("G1[7] = 1099511627776", "trit_update_into(L.gate.w, st, G1, 0 - 5, 100, FL, 0)",  # the GPU's flag first
     "trit_update: gradient must fit int32"),
    ("", "trit_update_into(L.gate.w, st, G1, 0 - 5, 100, FL, 0)", "trit_update: eta must be in [0, 2^31)"),
    ("aa[2] = 33554432", "let hb = ihead_bwd(M, h2.q, aa, dl)", "ihead_bwd: unit a must be in [0, 2^24)"),
    ("dl[9] = 2147483648", "let hb = ihead_bwd(M, h2.q, h2.a, dl)", "ihead_bwd: unit a must be in [0, 2^24)"),
    ("bad[4] = 40000", "let A = iattend_seq(bad, bad, bad, D, T, H)", "iattend_seq: q, k, v must be int16 (Q11)"),
    ("h2.q[1] = 200", "let lo = ihead_loss(M, h2, tgt)", "ihead_loss: activations must be int8"),
    ("e[3] = 2147483648", "let G = ibitlinear_bwd(L.gate, e, h2, 7, 8, 1, ints_zeros(0))",
     "iqerr8: errors must fit int32"),
])
def test_gpu_batch_errors(tmp_path, setup, fault, msg):
    """Range errors of queued ops: raised at the sync with the CPU's message, at the op's position, before any
    later error (the iaddc length error after them), and the GPU's flag before a later CPU check of the
    same op."""
    np.savez(tmp_path / "m.npz", **I.init_model(67, 40, 1, 4, 52, seed=1))
    src = tmp_path / "e.tern"
    src.write_text(BATCH_ERR.format(m=tmp_path / "m.npz", setup=setup, fault=fault))
    exe = tmp_path / "e"
    build(src.read_text(), str(exe), str(src))
    line = 26 if fault else 27
    want = None
    for device in ("cpu", "gpu", "auto"):
        r = subprocess.run([str(exe)], capture_output=True, text=True, env={**os.environ, "TERN_DEVICE": device})
        assert r.returncode != 0 and r.stdout == "", (device, r.stdout, r.stderr)
        err = r.stderr.strip().splitlines()[-1]
        assert err.startswith(f"error: {line}:") and msg in err, (device, err)
        assert want is None or err == want, (device, err, want)
        want = err
    with pytest.raises(TernError) as ei:
        interp(src)
    assert msg in str(ei.value) and ei.value.pos[0] == line
