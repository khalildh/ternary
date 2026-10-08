"""Integer-only forward pass: tern/intref.py (the spec) against float, and the interpreter
(tern/intops.py) and compiled code (tern/rt_int.c) against intref, bit for bit."""

import math
import platform
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tern import intref as R
from tern.interp import Interpreter

ROOT = Path(__file__).resolve().parent.parent
native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


# ------------------------------------------------------------------ primitives


def test_isqrt_bitlen_exact():
    rng = np.random.default_rng(0)
    a = np.concatenate([np.arange(0, 5000), rng.integers(0, 1 << 62, 5000), [(1 << 62) - 1, 1 << 61]]).astype(np.int64)
    assert R.isqrt(a).tolist() == [math.isqrt(int(v)) for v in a]
    assert R.bitlen(a).tolist() == [int(v).bit_length() for v in a]


def test_rshr_rounds_half_up():
    assert R.rshr([5, 6, 7, -5, -6, -7, 3], [1, 2, 2, 1, 2, 2, 0]).tolist() == [3, 2, 2, -2, -1, -2, 3]


def test_exp_coefficients_pinned_and_in_c():
    assert R._exp_coeffs(R.EXP_DEGREE) == R.EXP_COEFFS
    c = (ROOT / "tern" / "rt_int.c").read_text()
    assert "EXP_COEFFS[4] = {" + ", ".join(map(str, R.EXP_COEFFS)) + "}" in c
    for name, v in R.FORMATS.items():
        if name == "MUL_SHIFT":  # a constant of the program (imul(..., 6)), not of the runtime
            continue
        if name == "EPS2":
            assert f"EPS2 = {v};" in c
        else:
            assert re.search(rf"\b{name} = {v}\b", c), name


def test_iexp_error():
    d = -np.arange(0, 30 << 16, 7)
    e = R.iexp(d) / 2**30
    ex = np.exp(d / 2**16)
    assert np.abs(e - ex).max() < 6e-5           # documented: 5.6e-5 absolute
    near = d > -(1 << 16) * 0.7
    assert (np.abs(e - ex) / ex)[near].max() < 1.1e-4  # 1.03e-4 relative on (-ln2, 0]


def test_isoftmax_vs_float():
    rng = np.random.default_rng(1)
    s = rng.normal(0, 8, (200, 37))
    p = R.isoftmax(np.round(s * 2**16).astype(np.int64)) / 2**15
    f = np.exp(s - s.max(-1, keepdims=True))
    f /= f.sum(-1, keepdims=True)
    assert np.abs(p - f).max() < 1e-4
    assert np.abs(p.sum(-1) - 1).max() < 37 / 2**15


def test_inorm_vs_float():
    rng = np.random.default_rng(2)
    for scale in (0.02, 1.0, 50.0, 3000.0):  # the last one needs the sum-of-squares pre-shift
        x = rng.normal(0, scale, (50, 768))
        g = rng.uniform(0.5, 1.5, 768)
        xi, gi = np.round(x * 2**16).astype(np.int64), np.round(g * 2**16).astype(np.int64)
        q, a = R.inorm(xi, gi)
        xf, gf = xi / 2**16, gi / 2**16
        h = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + 1e-5) * gf
        s = 127 / np.abs(h).max(-1, keepdims=True)
        assert np.abs(q - np.clip(np.round(h * s), -128, 127)).max() <= 1
        assert np.abs(q).max() <= 127
        assert np.abs(a / 2**24 / (1 / s[:, 0]) - 1).max() < 2e-4  # dominated by rounding x * g to Q16
    q, a = R.inorm(np.zeros(16, np.int64), np.ones(16, np.int64) << 16)
    assert not q.any() and a == 0


def test_isilu_table_vs_float():
    _, silu = R.tables(64)
    x = np.arange(-32768, 32768)
    f = x / 2**11 / (1 + np.exp(-x / 2**11)) * 2**11
    assert np.abs(R.isilu(x, silu) - f).max() <= 0.5 + 1e-9
    assert R.isilu(np.array([10**6, -10**6]), silu).tolist() == [silu[-1], silu[0]]  # saturates


def test_irope_vs_float():
    rope, _ = R.tables(64)
    rng = np.random.default_rng(3)
    x = np.round(rng.normal(0, 2, (5, 256)) * 2**11).astype(np.int64)
    pos = np.array([0, 1, 7, 300, 1023])
    out = R.irope(x, pos, 4, rope.reshape(-1)) / 2**11
    xf = x.reshape(5, 4, 64) / 2**11
    th = pos[:, None] * 10000.0 ** (-np.arange(32) * 2 / 64)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    ref = np.concatenate([xf[..., :32] * c - xf[..., 32:] * s, xf[..., :32] * s + xf[..., 32:] * c], -1)
    assert np.abs(out - ref.reshape(5, 256)).max() < 2.5 / 2**11


def test_irescale_guards():
    with pytest.raises(ValueError):
        R.irescale(np.array([1]), np.int64(1 << 44), 10, 32)
    with pytest.raises(ValueError):
        R.irescale(np.array([1 << 19]), np.int64(1), 10, 32)
    assert R.irescale(np.array([1 << 18, -(1 << 18)]), np.int64((1 << 44) - 1), 20, 16).tolist() == [32767, -32768]


# ------------------------------------------------------------------ a small random model


def random_float_model(seed=0, vocab=61, dim=64, heads=4, ffn=96, layers=2):
    rng = np.random.default_rng(seed)
    z = {"n_layers": np.array(layers), "n_heads": np.array(heads),
         "embed.weight": rng.normal(0, 0.5, (vocab, dim)).astype(np.float32),
         "norm.weight": rng.uniform(0.8, 1.2, dim).astype(np.float32)}
    shapes = {"attn.q_proj": (dim, dim), "attn.k_proj": (dim, dim), "attn.v_proj": (dim, dim),
              "attn.o_proj": (dim, dim), "mlp.gate_proj": (ffn, dim), "mlp.up_proj": (ffn, dim),
              "mlp.down_proj": (dim, ffn)}
    for i in range(layers):
        for n in ("attn_norm", "attn.subln", "mlp_norm", "mlp.subln"):
            z[f"layers.{i}.{n}.weight"] = rng.uniform(0.8, 1.2, shapes["mlp.down_proj"][1] if n == "mlp.subln" else dim).astype(np.float32)
        for n, shp in shapes.items():
            z[f"layers.{i}.{n}.codes"] = rng.integers(-1, 2, shp).astype(np.int8)
            z[f"layers.{i}.{n}.scale"] = np.array(rng.uniform(0.05, 0.2))
    return z


def test_sequence_equals_steps_and_exact_engine():
    M = R.IntModel(R.quantize_model(random_float_model(1)))
    tokens = np.random.default_rng(5).integers(0, 61, 23)
    seq = R.forward_seq(M, tokens)
    assert np.array_equal(seq, R.forward_seq(M, tokens, exact=True))
    dec = R.Decoder(M)
    steps = np.stack([dec.step(int(t)) for t in tokens])
    assert np.array_equal(seq, steps)


def test_int_model_close_to_float():
    z = random_float_model(2)
    M = R.IntModel(R.quantize_model(z))
    tokens = np.random.default_rng(6).integers(0, 61, 40)
    f = R.float_forward(z, tokens)
    i = R.forward_seq(M, tokens) / 2**R.F_L
    assert np.abs(f - i).max() < 0.05 * np.abs(f).max()
    assert abs(R.cross_entropy(f[:-1], tokens[1:]) - R.cross_entropy(i[:-1], tokens[1:])) < 0.02


def _program(model, prompt, out, n_new):
    src = (ROOT / "examples" / "forward_int.tern").read_text()
    src = src.replace("data/check/forward_int/model_int.npz", str(model))
    src = src.replace("data/check/forward_int/prompt.npy", str(prompt))
    src = src.replace("data/check/forward_int/", f"{out}/")
    src = src.replace('print("decode_ns", clock_ns() - t0)', "")
    return src.replace("let n_new = 20", f"let n_new = {n_new}")


def _setup(tmp_path, seed, n_new):
    z = random_float_model(seed)
    m = R.quantize_model(z)
    np.savez(tmp_path / "m.npz", **m)
    prompt = np.random.default_rng(seed).integers(0, 61, 5).astype(np.int64)
    np.save(tmp_path / "p.npy", prompt)
    tokens, logits = R.generate(R.IntModel(m), prompt, n_new)
    return _program(tmp_path / "m.npz", tmp_path / "p.npy", tmp_path, n_new), tokens, logits


def test_interpreter_matches_intref(tmp_path):
    src, tokens, logits = _setup(tmp_path, 3, 6)
    Interpreter(out=lambda s: None).run(src)
    assert np.array_equal(np.load(tmp_path / "tern_tokens.npy"), tokens)
    assert np.array_equal(np.load(tmp_path / "tern_logits.npy"), logits)


@native
@pytest.mark.parametrize("seed", [3, 4])
def test_compiled_matches_intref(tmp_path, seed):
    from tern.compiler import build
    src, tokens, logits = _setup(tmp_path, seed, 6)
    build(src, tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert np.array_equal(np.load(tmp_path / "tern_tokens.npy"), tokens)
    assert np.array_equal(np.load(tmp_path / "tern_logits.npy"), logits)


OPS = """
let x = load_ints("{d}/x.npy")
let y = load_ints("{d}/y.npy")
let g = load_ints("{d}/g.npy")
let M = load_imodel("{d}/m.npz")
let n = inorm(x, g)
let rows = [n.ints, iadd(x, y), imul(x, y, 6), imul(x, y, 0), isilu(x, M.silu), irope(y, 5, 4, M.rope)]
push(rows, iattend(y, [x, y, irope(x, 3, 4, M.rope)], [y, x, y], 4))
push(rows, iembed(M, 7))
push(rows, ihead(M, inorm(x, g)))
let s = []
push(s, n.scale)
push(s, iargmax(x))
push(s, irescale(n.ints, 123456789, 30, 16)[0])
save_int_rows("{d}/rows.npy", [rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6]])
save_int_rows("{d}/rows2.npy", [rows[7]])
save_int_rows("{d}/rows3.npy", [rows[8]])
save_ints("{d}/s.npy", s)
"""


def _ops_inputs(tmp_path, seed):
    rng = np.random.default_rng(seed)
    big = 1 << 30
    # extreme values: near int32 limits, int16 limits, zeros
    x = np.concatenate([rng.integers(-big, big, 40), [2**31 - 1, -2**31, 0, 32767, -32768, 40000, -40000, 1]]).astype(np.int64)
    y = np.concatenate([rng.integers(-40000, 40000, 40), [32767, -32768, 0, 5, -5, 70000, -70000, 2]]).astype(np.int64)
    g = rng.integers(0, 2**17, 48).astype(np.int64)
    np.save(tmp_path / "x.npy", x)
    np.save(tmp_path / "y.npy", y)
    np.save(tmp_path / "g.npy", g)
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(seed, vocab=11, dim=48, heads=4, ffn=8, layers=1)))
    M = R.IntModel(dict(np.load(tmp_path / "m.npz")))
    q, a = R.inorm(x, g)
    K = np.stack([x, y, R.irope(x, 3, 4, M["rope"])])
    rows = [q, R.iadd(x, y), R.imul(x, y, 6), R.imul(x, y, 0), R.isilu(x, M["silu"]), R.irope(y, 5, 4, M["rope"]),
            R.iattend(R.sat(y, 16), R.sat(K, 16), R.sat(np.stack([y, x, y]), 16), 4)]
    return x, y, g, M, q, a, rows


def _check_ops(tmp_path, x, y, g, M, q, a, rows):
    got = np.load(tmp_path / "rows.npy")
    for i, r in enumerate(rows):
        if i == 6:
            continue  # iattend on out-of-format (non-int16) inputs: compared between implementations only
        assert np.array_equal(got[i], r), i
    rows2 = np.load(tmp_path / "rows2.npy")
    assert np.array_equal(rows2[0], R.iembed(M.E8, M.Escale, 7))
    assert np.array_equal(np.load(tmp_path / "rows3.npy")[0], R.ihead(M.E8, M.Escale, q, a, exact=True))
    s = np.load(tmp_path / "s.npy")
    assert s.tolist() == [int(a), int(np.argmax(x)), int(R.irescale(q, np.int64(123456789), 30, 16)[0])]
    return got[6]


@native
@pytest.mark.parametrize("seed", [7, 8])
def test_ops_compiled_vs_interpreter(tmp_path, seed):
    from tern.compiler import build
    inputs = _ops_inputs(tmp_path, seed)
    src = OPS.replace("{d}", str(tmp_path))
    Interpreter(out=lambda s: None).run(src)
    att_interp = _check_ops(tmp_path, *inputs)
    build(src, tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    att_native = _check_ops(tmp_path, *inputs)
    assert np.array_equal(att_interp, att_native)


def test_ops_interpreter(tmp_path):
    inputs = _ops_inputs(tmp_path, 9)
    Interpreter(out=lambda s: None).run(OPS.replace("{d}", str(tmp_path)))
    _check_ops(tmp_path, *inputs)
