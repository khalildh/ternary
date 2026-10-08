"""Batched integer forward for training: tern/intref_train.py (the spec) against the decode path
(tern/intref.py), and the interpreter (tern/intops_train.py) and compiled code
(tern/rt_int_train.c) against it, bit for bit (docs/integer_training.md)."""

import platform
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tern import intops_train
from tern import intref as R
from tern import intref_train as RT
from tern.interp import Interpreter

from test_int_forward import random_float_model

ROOT = Path(__file__).resolve().parent.parent
native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)
VOCAB = 150  # > 64 rows: several head chunks in the compiled version


def model(seed, **kw):
    return R.IntModel(R.quantize_model(random_float_model(seed, vocab=kw.pop("vocab", VOCAB), **kw)))


def batch(seed, B, T, vocab=VOCAB):
    rng = np.random.default_rng(seed)
    return rng.integers(0, vocab, (B, T)), rng.integers(0, vocab, (B, T))


# ------------------------------------------------------------------ reference


def test_batched_equals_decode_path():
    M = model(1)
    tok, tg = batch(2, 3, 13)
    tape = RT.forward(M, tok, tg)
    for b in range(3):
        dec = R.Decoder(M)
        steps = np.stack([dec.step(int(t)) for t in tok[b]])
        assert np.array_equal(steps, tape.final["logits"][b])  # every position, incl. the last
        assert np.array_equal(R.forward_seq(M, tok[b]), tape.final["logits"][b])
    assert np.array_equal(RT.forward(M, tok, tg, exact=True).final["logits"], tape.final["logits"])


def test_causal_masking():
    M = model(3)
    tok, tg = batch(4, 2, 12)
    a = RT.forward(M, tok, tg)
    j = 7
    tok2 = tok.copy()
    tok2[:, j] = (tok2[:, j] + 1) % VOCAB
    b = RT.forward(M, tok2, tg)
    for i in range(M.n_layers):
        for name in RT.LAYER_NAMES:
            assert np.array_equal(a.layers[i][name][:, :j], b.layers[i][name][:, :j]), name
            assert not np.array_equal(a.layers[i]["x"][:, j], b.layers[i]["x"][:, j])
    assert np.array_equal(a.final["logits"][:, :j], b.final["logits"][:, :j])
    assert not np.array_equal(a.final["logits"][:, j:], b.final["logits"][:, j:])
    # sequences in a batch are independent
    c = RT.forward(M, tok[:1], tg[:1])
    assert np.array_equal(c.final["logits"][0], a.final["logits"][0])


WIDTH_RANGE = {"int8": 127, "int16": 1 << 15, "int32": 1 << 31, "int64": 1 << 63}


def test_tape_complete_shapes_ranges_recompute():
    M = model(5)
    B, T = 2, 10
    tok, tg = batch(6, B, T)
    tape = RT.forward(M, tok, tg)
    D, H, V = M.D, M.n_heads, VOCAB
    F = M["layers.0.gate.codes"].shape[0]
    dims = {"N": None, "D": D, "F": F, "H": H, "V": V}

    def check(arr, shape, width):
        want = (B, T) + tuple(dims[s] for s in shape.split(",")[1:])
        assert arr.shape == want
        assert np.abs(arr).max() <= WIDTH_RANGE[width] and arr.dtype == np.int64

    assert len(tape.layers) == M.n_layers
    for i, L in enumerate(tape.layers):
        assert set(L) == set(RT.LAYER_NAMES)
        for name, shape, width, _, _ in RT.LAYER_TAPE:
            check(L[name], shape, width)
        for k, v in RT.recompute(M, i, L).items():  # recomputable fields are exact functions of stored ones
            assert np.array_equal(v, L[k]), k
        # norm outputs agree with the decode path's inorm; rms gives back a exactly
        for nm, src, g in (("h_attn", "x", "attn_norm"), ("h_o", "att", "attn_subln"),
                           ("h_mlp", "x_mlp", "mlp_norm"), ("h_down", "g", "mlp_subln")):
            q, a = R.inorm(L[src], M[f"layers.{i}.{g}"])
            assert np.array_equal(q, L[nm + ".q"]) and np.array_equal(a, L[nm + ".a"])
            assert (L[nm + ".rms"] > 0).all()
        # attention: probabilities recomputed from the tape == a direct softmax of the scores
        P = RT.attn_probs(L["q"], L["k"], L["att.mx"], L["att.sum"], H)
        assert P.shape == (B, H, T, T)
        hd = D // H
        qh, kh = (L[n].reshape(B, T, H, hd).transpose(0, 2, 1, 3) for n in ("q", "k"))
        direct = R.isoftmax(R.iscores(qh, kh, hd), np.tril(np.ones((T, T), bool)))
        assert np.array_equal(P, direct)
        assert not np.triu(P, 1).any()
        vh = L["v"].reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        att = R.sat(R.rshr(R._mm(P, vh, True), R.F_P + R.F_H - R.F_X), 32).transpose(0, 2, 1, 3).reshape(B, T, D)
        assert np.array_equal(att, L["att"])
        if i + 1 < M.n_layers:
            assert np.array_equal(tape.layers[i + 1]["x"].shape, L["x"].shape)
    assert np.array_equal(tape.layers[0]["x"], R.iembed(M.E8, M.Escale, tok))
    for name, shape, width, _, _ in RT.FINAL_TAPE + RT.LOSS_TAPE:
        check(tape.final[name], shape, width)
    assert len(tape.flat()) == M.n_layers * len(RT.LAYER_TAPE) + len(RT.FINAL_TAPE) + len(RT.LOSS_TAPE)


def test_tape_bytes_documented():
    stored, final = RT.tape_bytes(768, 2048, 12, 8192, 512)
    doc = (ROOT / "docs" / "integer_training.md").read_text()
    assert f"{stored:,} B" in doc and f"{final:,} B" in doc
    full, final_full = RT.tape_bytes(768, 2048, 12, 8192, 512, store_only=False)
    assert f"{full:,} B" in doc and f"{final_full:,} B" in doc
    assert RT.tape_bytes(768, 2048, 12, 8192, 512, probs=True)[0] - stored == 2 * 12 * 512


def test_iln_and_loss_vs_float():
    assert RT._ln_coeffs() == RT.LN_COEFFS
    S = np.concatenate([np.arange((1 << 30) - 70000, (1 << 30) + 5000), np.random.default_rng(0).integers(1, 1 << 43, 5000)])
    err = np.abs(RT.iln(S) / 2**16 - np.log(S / 2**30))
    assert err.max() < 2e-5
    with pytest.raises(ValueError):
        RT.iln(np.array([0]))
    rng = np.random.default_rng(1)
    lg = np.round(rng.normal(0, 3, (64, 500)) * 2**16).astype(np.int64)
    tg = rng.integers(0, 500, 64)
    lv, lmx, S, d = RT.loss(lg, tg)
    f = R.cross_entropy(lg / 2**16, tg)
    assert abs(RT.loss_mean(lv) / 2**16 - f) < 1e-4
    lf = lg / 2**16
    p = np.exp(lf - lf.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    assert np.abs(d / 2**RT.F_PL - (p - np.eye(500)[tg])).max() < 6e-5  # iexp's error (5.6e-5 absolute)
    assert np.abs(d.sum(-1)).max() <= 500 // 2
    assert (lmx == lg.max(-1)).all() and (S >= 1 << 30).all()


def test_constants_in_c():
    c = (ROOT / "tern" / "rt_int_train.c").read_text()
    assert "LN_COEFFS[7] = {" + ", ".join(map(str, RT.LN_COEFFS)) + "}" in c
    assert "EXP_COEFFS[4] = {" + ", ".join(map(str, R.EXP_COEFFS)) + "}" in c
    for name, v in {**RT.TRAIN_FORMATS, **R.FORMATS}.items():
        if name in ("MUL_SHIFT", "F_W", "F_EXP"):  # not used by this runtime
            continue
        if name in ("EPS2", "LN2_30"):
            assert f"{name} = {v}" in c, name
        else:
            assert re.search(rf"\b{name} = {v}\b", c), name


# ------------------------------------------------------------------ tern: interpreter and compiled


def _program(tmp_path, seed, B, T, **kw):
    m = R.quantize_model(random_float_model(seed, vocab=VOCAB, **kw))
    np.savez(tmp_path / "m.npz", **m)
    tok, tg = batch(seed + 100, B, T)
    np.save(tmp_path / "tokens.npy", tok.reshape(-1))
    np.save(tmp_path / "targets.npy", tg.reshape(-1))
    np.save(tmp_path / "cfg.npy", np.array([T, 1]))
    src = (ROOT / "examples" / "train_forward_int.tern").read_text()
    src = src.replace("data/check/forward_int/model_int.npz", str(tmp_path / "m.npz"))
    src = src.replace("data/check/train_forward_int/", f"{tmp_path}/")
    tape = RT.forward(R.IntModel(m), tok, tg)
    return src, tape


def _check_tape(tmp_path, tape):
    got = intops_train.load_ragged(tmp_path / "tern_tape.npy")
    ref = tape.flat(stored_only=True)
    assert len(got) == len(ref)
    for i, (a, b) in enumerate(zip(got, ref)):
        assert np.array_equal(a, b), i


def test_interpreter_matches_reference(tmp_path):
    src, tape = _program(tmp_path, 7, 2, 9)
    out = []
    Interpreter(out=out.append).run(src)
    _check_tape(tmp_path, tape)
    assert f"loss_sum_q16 {int(tape.final['loss'].sum())}" in [str(o) for o in out] or any(
        str(int(tape.final["loss"].sum())) in str(o) for o in out)


@native
@pytest.mark.parametrize("seed,B,T", [(8, 3, 9), (9, 1, 20)])
def test_compiled_matches_reference(tmp_path, seed, B, T):
    from tern.compiler import build
    src, tape = _program(tmp_path, seed, B, T)
    build(src, tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    _check_tape(tmp_path, tape)
    assert f"loss_sum_q16 {int(tape.final['loss'].sum())}" in r.stdout


OPS = """
let M = load_imodel("{d}/m.npz")
let x = load_ints("{d}/x.npy")
let tok = load_ints("{d}/tok.npy")
let D = len(M.norm)
let h = inorm_seq(x, M.layers[0].attn_norm)
let q = irope_seq(ibitlinear_seq(M.layers[0].q, h), D, 5, M.n_heads, M.rope)
let k = irope_seq(ibitlinear_seq(M.layers[0].k, h), D, 5, M.n_heads, M.rope)
let v = ibitlinear_seq(M.layers[0].v, h)
let A = iattend_seq(q, k, v, D, 5, M.n_heads)
let P = iattn_probs(q, k, A, D, 5, M.n_heads)
let e = iembed_seq(M, tok)
let lg = ihead_seq(M, inorm_seq(e, M.norm))
let L = iloss_seq(lg, tok)
save_ragged("{d}/out.npy", [h.q, h.a, h.rms, q, k, v, A.out, A.mx, A.sum, P, e, lg, L.loss, L.lmx, L.lsum, L.dlogits])
"""


def _ops_ref(tmp_path, seed):
    M = model(seed, dim=48, heads=4, ffn=40, layers=1)
    np.savez(tmp_path / "m.npz", **M.m)
    rng = np.random.default_rng(seed)
    big = 1 << 30
    # extremes: near the int32 limits (the sum-of-squares pre-shift), zero rows (a = 0)
    x = rng.integers(-big, big, (2, 5, 48))
    x[0, 1] = 0
    x[1, 2, :3] = [2**31 - 1, -2**31, 1]
    tok = rng.integers(0, VOCAB, 10)
    np.save(tmp_path / "x.npy", x.reshape(-1))
    np.save(tmp_path / "tok.npy", tok)
    q8, a, rms = RT.inorm(x, M["layers.0.attn_norm"])
    pos = np.arange(5)
    q = R.irope(M.linear(0, "q", q8, a), pos, 4, M["rope"])
    k = R.irope(M.linear(0, "k", q8, a), pos, 4, M["rope"])
    v = M.linear(0, "v", q8, a)
    out, mx, S = RT.attend(q, k, v, 4)
    P = RT.attn_probs(q, k, mx, S, 4)
    e = R.iembed(M.E8, M.Escale, tok)
    lg = R.ihead(M.E8, M.Escale, *R.inorm(e, M["norm"]))
    lv, lmx, LS, d = RT.loss(lg, tok)
    return [q8, a, rms, q, k, v, out, mx, S, P, e, lg, lv, lmx, LS, d]


def _check_ops(tmp_path, ref):
    got = intops_train.load_ragged(tmp_path / "out.npy")
    assert len(got) == len(ref)
    for i, (a, b) in enumerate(zip(got, ref)):
        assert np.array_equal(a, np.asarray(b).reshape(-1)), i


def test_ops_interpreter(tmp_path):
    ref = _ops_ref(tmp_path, 11)
    Interpreter(out=lambda s: None).run(OPS.replace("{d}", str(tmp_path)))
    _check_ops(tmp_path, ref)


@native
def test_ops_compiled(tmp_path):
    from tern.compiler import build
    ref = _ops_ref(tmp_path, 12)
    src = OPS.replace("{d}", str(tmp_path))
    build(src, tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    _check_ops(tmp_path, ref)


ERRORS = [
    ('irope_seq(load_ints("{d}/x.npy"), 7, 5, 4, M.rope)', "bad shape"),
    ('iattend_seq(load_ints("{d}/x.npy"), load_ints("{d}/x.npy"), load_ints("{d}/x.npy"), 48, 5, 4)', "int16"),
    ('iloss_seq(load_ints("{d}/x.npy"), load_ints("{d}/big.npy"))', "target out of range"),
    ('iembed_seq(M, load_ints("{d}/neg.npy"))', "token out of range"),
    ('inorm_seq(load_ints("{d}/x.npy"), load_ints("{d}/g7.npy"))', "multiple"),
]


@pytest.mark.parametrize("expr,msg", ERRORS)
def test_errors(tmp_path, expr, msg):
    _ops_ref(tmp_path, 13)
    np.save(tmp_path / "big.npy", np.array([10**6]))
    np.save(tmp_path / "neg.npy", np.array([-1]))
    np.save(tmp_path / "g7.npy", np.arange(7))
    src = f'let M = load_imodel("{{d}}/m.npz")\nlet r = {expr}\n'.replace("{d}", str(tmp_path))
    with pytest.raises(Exception, match=msg):
        Interpreter(out=lambda s: None).run(src)
    if native.args[0]:
        return
    from tern.compiler import build
    build(src, tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and msg in r.stderr


def test_probability_tape_cost_is_quadratic():
    assert RT.tape_bytes(768, 2048, 12, 8192, 1024, probs=True)[0] - RT.tape_bytes(768, 2048, 12, 8192, 1024)[0] \
        == 2 * 12 * 1024
