"""Narrow integer dtypes in tensor code (tern/README.md "Tensors"): integer `@` of any dtypes by int8 limbs
and SDOT, or in doubles when every partial sum is below 2^53 (no int64 copies), gives the exact int64 (wrapping)
products of the interpreter, for every layout, batch broadcast, value range and thread count; cast(a @ b, d),
take, fused chains over narrow inputs, and examples/int_tensor.tern's ops at the edges of their formats."""

import pytest

from test_tensors import compiled, interpret, native

DTYPES = ["trit", "int8", "int16", "int32", "int64"]


def vals(name, dtype, shape, seed, bits):
    """a tern line: `name` = a tensor of dtype with values in about [-2^bits, 2^bits) (saturated to the dtype)."""
    n = 1
    for s in shape:
        n *= s
    if bits <= 31:
        v = f"floordiv(rand32([{n}], {seed}, {bits}), {2 ** (31 - bits)}) - {2 ** bits}"
    else:  # wide values: products of 32-bit draws (63: wrapping, any int64)
        v = f"rand32([{n}], {seed}, 1) * rand32([{n}], {seed}, 2) * {2 ** (bits - 63) if bits > 63 else 1}"
        if bits < 63:
            v = f"rshr({v}, {63 - bits})"
        v = f"{v} - rand32([{n}], {seed}, 3)"
    return f"let {name} = cast(reshape({v}, {list(shape)}), \"{dtype}\")"


def matmul_program():
    lines, k = [], 0
    bits = {"trit": [1], "int8": [7], "int16": [5, 15], "int32": [12, 31], "int64": [6, 30, 40, 63]}
    for da in DTYPES:
        for db in DTYPES:
            for ba in bits[da]:
                for bb in bits[db][-1:] if da != "int64" else bits[db]:
                    k += 1
                    lines.append(vals(f"a{k}", da, (5, 37), k, ba))
                    lines.append(vals(f"b{k}", db, (37, 6), 1000 + k, bb))
                    lines.append(vals(f"v{k}", db, (37,), 2000 + k, bb))
                    lines.append(f"print(a{k} @ b{k}, a{k} @ v{k}, a{k}[1] @ b{k}, a{k}[2] @ v{k})")
                    # transposed views and copies on both sides
                    lines.append(f"print(transpose(b{k}) @ transpose(a{k}), a{k} @ transpose(contiguous(transpose(b{k}))),"
                                 f" transpose(contiguous(transpose(a{k}))) @ b{k})")
    # batched, broadcast batch axes, strided (permuted) operands
    lines.append(vals("A", "int16", (2, 3, 4, 33), 7, 15))
    lines.append(vals("Bm", "int32", (3, 33, 5), 8, 20))
    lines.append(vals("C", "int64", (1, 3, 5, 33), 9, 40))
    lines.append("print(A @ Bm, A @ transpose(C, [0, 1, 3, 2]), transpose(A, [1, 0, 2, 3]) @ Bm[0])")
    lines.append("print(transpose(A, [0, 1, 3, 2])[1] @ A[0], A[1][2] @ Bm, A[0][0][1] @ Bm[1])")
    # long dot products (int32 partial sums are flushed every 2^16 products) and the int64 fallback
    lines.append(vals("L", "int16", (2, 70001), 10, 15))
    lines.append(vals("R", "int16", (70001, 3), 11, 15))
    lines.append(vals("W", "int64", (3, 70), 12, 63))
    lines.append("print(L @ R, L[0] @ R, W @ transpose(W), cast(L, \"int32\")[1] @ cast(R, \"int64\"))")
    # rows on both sides of the exact-double bound (K max|a| max|b| < 2^53), one product per row kind
    lines.append(vals("Hs", "int64", (6, 50), 14, 20))
    lines.append(vals("Hb", "int16", (50, 9), 15, 15))
    lines.append("let big = rshr(Hs * 0 + 1, 0) * 180143985094819")  # 2^53 / 50 (rounded): the bound's edge
    lines.append("Hs[1] = big[1]\nHs[3] = Hs[3] * 4000000\nHs[4] = -big[4]")
    lines.append("print(Hs @ Hb, Hs @ cast(rshr(cast(Hb, \"int64\"), 3), \"int16\"), transpose(Hb) @ transpose(Hs))")
    lines.append(vals("Z", "int32", (0, 4), 13, 31))
    lines.append("print(Z @ cast(R[0..4], \"int32\"), shape(transpose(Z) @ Z))")
    return "\n".join(lines) + "\n"


@native
def test_integer_matmul_any_dtypes(tmp_path):
    src = matmul_program()
    want, code = interpret(src)
    assert code == 0, want
    for env in ({}, {"TERN_THREADS": "1"}, {"TERN_THREADS": "7", "TERN_PAR_MIN": "0"}, {"TERN_MM_LIMBS": "0"},
                {"TERN_MM_F64": "0"}):
        got, code = compiled(src, tmp_path, env)
        assert code == 0, got
        assert got == want, env


MATMUL_TO = """
let r = rand32([4, 40], 3, 4)
let a8 = cast(rshr(r, 24) - 128, "int8")
let w = cast(rshr(rand32([40, 6], 5, 6), 30) - 1, "trit")
let b16 = cast(rshr(rand32([40, 6], 7, 8), 16) - 32768, "int16")
let big = rand32([4, 40], 9, 10) * 3037000499
print(cast(a8 @ transpose(a8), "int16"), cast(a8 @ w, "int8"), cast(transpose(w) @ a8[0], "int32"))
print(cast(a8 @ b16, "int32"), cast(a8 @ b16, "int16"), cast(big @ b16, "int32"), cast(big @ w, "trit"))
let s = rshr(cast(a8 @ b16, "int32"), 3) + cast(a8 @ w, "int32")   # leaves of a fused chain
print(s, tmax(cast(a8 @ transpose(a8), "int16")), tsum(cast(cast(a8 @ b16, "int32"), "int64") * 3))
let wt = tensor_of(to_trits(transpose(w)))
print(cast(wt @ a8[1], "int8"), cast(transpose(wt) @ cast(rshr(rand32([6, 3], 1, 1), 25), "int8"), "int16"))
"""


@native
def test_cast_of_matmul_is_one_call(tmp_path):
    """cast(a @ b, d) (d trit .. int32) stores the exact product saturated to d without an int64 (m, n) tensor:
    the bits of the cast of the int64 product, fused or not, for every thread count."""
    import tern.tensor_types as TTY
    from tern.compiler import compile_source
    assert compile_source(MATMUL_TO).count("bl _rt_t_matmul_to") == 13
    want, code = interpret(MATMUL_TO)
    assert code == 0, want
    for env in ({}, {"TERN_THREADS": "1"}, {"TERN_THREADS": "5", "TERN_PAR_MIN": "0"}, {"TERN_MM_LIMBS": "0"},
                {"TERN_MM_F64": "0"}):
        assert compiled(MATMUL_TO, tmp_path, env)[0] == want, env
    saved = TTY.FUSE_OFF
    try:
        TTY.FUSE_OFF = True
        assert compiled(MATMUL_TO, tmp_path)[0] == want
    finally:
        TTY.FUSE_OFF = saved


OPS_PROGRAM = """
import int_tensor as I
let d = args()[0] + "/"
fn ld2(name) { return load_tensor(d + name + ".npy", "int64", 2) }
let x = cast(ld2("x"), "int32")
let dy = cast(ld2("dy"), "int32")
let g = load_tensor(d + "g.npy", "int64", 1)
let qkv = cast(ld2("qkv"), "int16")
let hb = load_tensor(d + "head.npy", "int64", 1)   # B, T, H
let C = I.ctx_of(hb[0], hb[1], hb[2], shape(x)[1], load_tensor(d + "rope.npy", "int64", 3), 1)
let sats = []
fn sat() { push(sats, I.sat_count()) }
let h = I.inorm(x, g)
save_tensor(d + "o_nq.npy", h.q)
save_tensor(d + "o_na.npy", h.a)
save_tensor(d + "o_nrms.npy", h.rms)
let (dx, dg) = I.norm_bwd(x, g, dy, h)
sat()
save_tensor(d + "o_dx.npy", dx)
save_tensor(d + "o_dg.npy", dg)
save_tensor(d + "o_add.npy", I.addc(x, dy))
sat()
let n = shape(x)[1]
let gate = qkv[0..C.N]
let up = qkv[C.N..2 * C.N]
save_tensor(d + "o_silu.npy", I.silu_bwd(gate, dy, cast(load_tensor(d + "dsilu.npy", "int64", 1), "int16")))
sat()
let (da, db) = I.mul_bwd(up, gate, dy, 11, 9)
sat()
save_tensor(d + "o_da.npy", da)
save_tensor(d + "o_db.npy", db)
save_tensor(d + "o_rope.npy", I.rope_bwd(dy, C))
sat()
let (dq, dk, dv) = I.attn_bwd(gate, up, qkv[2 * C.N..3 * C.N], dy, C)
sat()
save_tensor(d + "o_dq.npy", dq)
save_tensor(d + "o_dk.npy", dk)
save_tensor(d + "o_dv.npy", dv)
let (qe, m) = I.qerr8(dy, 5, 6)
save_tensor(d + "o_qe.npy", qe)
save_tensor(d + "o_m.npy", m)
let acc = cast(ld2("acc"), "int32")
save_tensor(d + "o_resc.npy", I.err_rescale(acc, m, 123456789))
sat()
save_tensor(d + "o_qw.npy", I.qerr8w(dy, load_tensor(d + "a.npy", "int64", 1), 7, 8))
save_tensor(d + "o_sats.npy", tensor(sats, "int64"))
"""


def test_int_tensor_ops_at_the_extremes(tmp_path):
    """examples/int_tensor.tern with its narrow dtypes against the spec (tern/intref_bwd.py, intref_train.py) on
    values at the edges of their formats: int32 inputs at +-2^31 (including -2^31), gradients that saturate,
    int16 q / k / v at the int16 limits; outputs and saturation counts identical, interpreted and compiled."""
    import shutil
    import subprocess
    import sys
    import numpy as np
    from pathlib import Path
    from tern import intref as R, intref_bwd as B, intref_train as RT
    root = Path(__file__).resolve().parent.parent
    shutil.copy(root / "examples" / "int_tensor.tern", tmp_path / "int_tensor.tern")
    (tmp_path / "ops.tern").write_text(OPS_PROGRAM)
    rng = np.random.default_rng(3)
    Bn, T, H, hd = 2, 6, 2, 8
    N, n = Bn * T, H * hd

    def edge(shape, lo, hi, p=0.3):  # random values, a fraction p at the limits
        v = rng.integers(lo, hi + 1, shape, dtype=np.int64)
        m = rng.random(shape)
        return np.where(m < p / 2, lo, np.where(m < p, hi, v))
    x = edge((N, n), -2**31, 2**31 - 1)
    x[0] = 0  # an all-zero row
    dy = edge((N, n), -(2**31 - 1), 2**31 - 1)
    g = rng.integers(-2**20, 2**20, n)
    qkv = edge((3 * N, n), -2**15, 2**15 - 1)
    rope, _ = R.tables(hd)
    acc = edge((N, n), -2**31, 2**31 - 1)
    a = rng.integers(0, 2**31, N)
    for name, v in dict(x=x, dy=dy, g=g, qkv=qkv, rope=rope, acc=acc, a=a, dsilu=B.DSILU.astype(np.int64),
                        head=np.array([Bn, T, H])).items():
        np.save(tmp_path / f"{name}.npy", v.astype(np.int64))
    want = {}
    q8, a8, rms = RT.inorm(x, g)
    want.update(nq=q8, na=a8, nrms=rms)
    B.sat_count()
    sats = []
    want["dx"], want["dg"] = B.inorm_bwd(x, g, dy)
    sats.append(B.sat_count())
    want["add"] = B.iaddc(x, dy)
    sats.append(B.sat_count())
    gate, up, v = qkv[:N], qkv[N:2 * N], qkv[2 * N:]
    want["silu"] = B.isilu_bwd(gate, dy, B.DSILU)
    sats.append(B.sat_count())
    want["da"], want["db"] = B.imul_bwd(up, gate, dy, 11, 9)
    sats.append(B.sat_count())
    want["rope"] = B.irope_bwd(dy, np.arange(N) % T, H, rope)
    sats.append(B.sat_count())
    dq, dk, dv = B.iattn_bwd(*(t.reshape(Bn, T, n) for t in (gate, up, v, dy)), H)
    want.update(dq=dq.reshape(N, n), dk=dk.reshape(N, n), dv=dv.reshape(N, n))
    sats.append(B.sat_count())
    want["qe"], want["m"] = B.iqerr8(dy, 5, 6)
    want["resc"] = B.ierr_rescale(acc, want["m"], 123456789)
    sats.append(B.sat_count())
    want["qw"] = B.iqerr8w(dy, a, 7, 8)
    want["sats"] = np.array(sats)
    assert sum(sats) > 100  # the saturating paths are exercised
    runs = [[sys.executable, "-m", "tern", str(tmp_path / "ops.tern"), str(tmp_path)]]
    if not native.args[0]:
        from tern.compiler import build
        build((tmp_path / "ops.tern").read_text(), str(tmp_path / "ops"), str(tmp_path / "ops.tern"))
        runs.append([str(tmp_path / "ops"), str(tmp_path)])
    for cmd in runs:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=root, timeout=300)
        assert r.returncode == 0, r.stderr
        for k, w in want.items():
            got = np.load(tmp_path / f"o_{k}.npy")
            assert np.array_equal(got, np.asarray(w).reshape(got.shape)), (cmd[0], k)


TAKE = """
let r = rand32([300, 700], 1, 2)
let idx = cast(floordiv(r, 65536) - 32768, "int32")
let silu = cast(rshr(rand32([65536], 3, 4), 16) - 32768, "int16")
let s = take(silu, idx + 32768)
print(tsum(tsum(cast(s, "int64"))), s[7][9], take(silu, transpose(idx)[3][0..5] + 32768))
let tab = cast(floordiv(rand32([10, 3], 5, 6), 33554432) - 64, "int8")
let i8 = cast(floordiv(r, 536870912), "int8")
print(take(tab, i8[0][0..4]), take(cast(tab, "int64"), transpose(transpose(i8)[1..3])[0..2]), take(cast(tab, "float32"), i8[2][0..3]))
print(take(cast(tab, "int16"), reshape(i8[4][0..6], [2, 3])), take(tab[0], cast(floordiv(i8[1][0..5], 3), "int16")))
"""


@native
def test_take_any_index_dtype_and_layout(tmp_path):
    want, code = interpret(TAKE)
    assert code == 0, want
    for env in ({}, {"TERN_THREADS": "1"}, {"TERN_THREADS": "6", "TERN_PAR_MIN": "0"}):
        assert compiled(TAKE, tmp_path, env)[0] == want, env
    for bad in ("-1, 3, 12", "3, 12, 2"):
        src = f'print(take(tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "int8"), tensor([{bad}], "int32")))'
        out, code = interpret(src)
        assert code == 1 and "out of range for length 10" in out
        got, code = compiled(src, tmp_path)
        assert code == 1 and got.endswith(out.split("error: ")[-1]), (got, out)


FUSED_NARROW = """
let x = cast(reshape(rand32([6000], 1, 1), [6, 1000]) - 2147483648, "int32")
let c = reshape(rand32([6], 2, 2), [6, 1])
let s = reshape(floordiv(rand32([6], 3, 3), 268435456), [6, 1])
let x8 = cast(x, "int8")
print(tsum(cast(rshr(cast(x, "int64") * c, s), "int32")), tsum(rshr(cast(x, "int64") * 3, 0)), tsum(rshr(cast(x, "int64"), 70)))
print(tsum(cast(cast(x, "int16"), "int64") + 1), tmax(cast(cast(x8, "int32"), "int64") * c), tsum(cast(x8, "int16") * 300))
print(cast(rshr(cast(x, "int64") * c + 5, 7), "int16")[3][990..1000], rshr(cast(x8, "int64"), s + 1)[5][0..9])
print(tsum(rshr(cast(x, "int64"), cast(s, "int8")) * cast(abs(x8), "int64")), tsum(shl(cast(x8, "int32"), s)))
print(tsum(where(gt(c, 2000000000), cast(x, "int64"), rshr(cast(x, "int64"), s - 1 + 1))), tsum(cast(x, "trit") * cast(x8, "trit")))
print(tsum(cast(x8, "int64") * c), tsum(cast(x, "int64") * 3037000499), tsum(cast(x, "int64") * -2147483648))
print(tmax(shl(cast(x8, "int16"), s)), tsum(shl(cast(x, "int64"), 70)), tsum(shl(cast(x, "int64"), s + 30)), tmin(shl(x, s * 3)))
print(cast(cast(x, "int64") * 1000, "int8")[2][0..8], cast(rshr(cast(x, "int64"), 3), "int16")[1][0..5], cast(x8 * 2, "trit")[0][0..9])
print(tsum(x), tmax(x), tmin(x8), tsum(x8), tmax(cast(x, "int16")), tmin(cast(x, "int64")), tsum(cast(x, "int16")), tmax(transpose(x8)))
"""


@native
def test_fused_widening_casts_and_run_constants(tmp_path):
    """Fused chains over narrow inputs: widening casts are free (their slot is the operand's row), scalars and
    per-row columns are gathered once per run, a run-constant shift is one loop: the bits of the unfused ops."""
    import tern.tensor_types as TTY
    want, code = interpret(FUSED_NARROW)
    assert code == 0, want
    for env in ({}, {"TERN_THREADS": "1"}, {"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"}):
        assert compiled(FUSED_NARROW, tmp_path, env)[0] == want, env
    saved = TTY.FUSE_OFF
    try:
        TTY.FUSE_OFF = True
        assert compiled(FUSED_NARROW, tmp_path)[0] == want
    finally:
        TTY.FUSE_OFF = saved
    src = FUSED_NARROW.split("let x8")[0] + 'print(tsum(rshr(cast(x, "int64") * 2, s - 7)))\n'
    out, code = interpret(src)
    assert code == 1 and "negative shift" in out, out
    got, code = compiled(src, tmp_path)
    assert code == 1 and got.endswith(out.split("error: ")[-1]), (got, out)


HEADS = """
let q = reshape(floordiv(rand32([2048], 1, 2), 65536) - 32768, [32, 64])
let k = reshape(floordiv(rand32([2048], 3, 4), 65536) - 32768, [32, 64])
fn heads(x) { return transpose(reshape(x, [2, 16, 4, -1]), [0, 2, 1, 3]) }
fn tr(x) { return transpose(x, [0, 1, 3, 2]) }
let want = contiguous(heads(q)) @ contiguous(tr(heads(k)))
print(heads(cast(q, "int16")) @ tr(heads(cast(k, "int16"))) == want, heads(cast(q, "int32")) @ tr(heads(k)) == want)
print(heads(cast(q, "int16")) @ contiguous(tr(heads(k))) == want, tsum(tsum(tsum(tsum(want)))))
"""


@native
def test_matmul_of_narrow_batched_views_on_every_device(tmp_path):
    """Batched products of permuted int16 / int32 views (attention heads): on the GPU the operands are
    made dense int64 first, and the batch strides must be those of the copies."""
    want, code = interpret(HEADS)
    assert code == 0 and "false" not in want, want
    for env in ({}, {"TERN_DEVICE": "gpu"}, {"TERN_DEVICE": "auto"}):
        assert compiled(HEADS, tmp_path, env)[0] == want, env


def test_cast_of_matmul_errors_at_the_operator(tmp_path):
    src = 'let a = zeros("int8", [2, 3])\nprint(cast(a @ a, "int32"))'
    out, code = interpret(src)
    assert code == 1 and "'@': shapes [2, 3] and [2, 3] do not match" in out, out
    if not native.args[0]:
        got, code = compiled(src, tmp_path)
        assert code == 1 and got.endswith(out.split("error: ")[-1]), (got, out)
