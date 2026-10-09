"""Batched integer forward for training: tern/intref_train.py (the spec) against the decode path
(tern/intref.py), the tape and its format (docs/integer_training.md). The tern programs that compute it
(examples/train_forward_int_tensor.tern, examples/int_tensor.tern) are checked against the spec in
tests/test_train_int_tensor.py and tests/test_tensor_narrow.py."""

import re
from pathlib import Path

import numpy as np
import pytest

from tern import intref as R
from tern import intref_train as RT

from test_int_forward import random_float_model

ROOT = Path(__file__).resolve().parent.parent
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


def test_constants_in_tern():
    """The tensor trainer's constants (examples/int_tensor.tern, the tensor runtime's iexp) are the spec's."""
    t = (ROOT / "examples" / "int_tensor.tern").read_text()
    for c in RT.LN_COEFFS:  # iln's polynomial
        assert re.search(rf"[-+ ]{abs(c)}\b", t), c
    assert f"LN2_30 = {RT.LN2_30}" in t and f"LN2_S = {R.LN2_S}" in t and f"EPS2 = {R.EPS2}" in t
    assert "C[4] = {" + ", ".join(map(str, R.EXP_COEFFS)) + "}" in (ROOT / "tern" / "rt_tensor.c").read_text()


def test_probability_tape_cost_is_quadratic():
    assert RT.tape_bytes(768, 2048, 12, 8192, 1024, probs=True)[0] - RT.tape_bytes(768, 2048, 12, 8192, 1024)[0] \
        == 2 * 12 * 1024
