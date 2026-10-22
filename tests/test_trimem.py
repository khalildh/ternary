"""The triadic in-context memory (trimem/, docs/trimem.md): Overmann's memory with fixed sparse codes (exact
recall below capacity, exact deletes, dense == sparse storage, count-min counts), the in-context n-gram memory against
its exact dict, passkey recall at any distance, the long-context forward against the spec (plain RoPE at T <= 1024,
the projector input against Trainer.forward), and the projector data layout."""

from pathlib import Path

import numpy as np
import pytest

from tern import intref_hybrid as IH
from trimem.context import ExactContext, Prediction, TriadicContext, agreement
from trimem.evalctx import Gate, mix_probs, mqar, passkey
from trimem.features import NB_PAD, feature_rows, img_inputs, position_keys
from trimem.memory import Codes, TriadicMemory, capacity, decode, hash_rows

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = ROOT / "data" / "mix" / "tokenizer.json"


def test_codes_fixed_and_sparse():
    c, c2 = Codes(300, 6, seed=1), Codes(300, 6, seed=1)
    for i in (0, 1, 7, 32767, 2 ** 63 + 5):
        a = c.code(i)
        assert len(a) == 6 == len(set(a.tolist())) and a.min() >= 0 and a.max() < 300
        assert np.array_equal(a, c2.code(i))               # deterministic: no table
    assert not np.array_equal(c.code(3), Codes(300, 6, seed=2).code(3))
    assert hash_rows([[1, 2]])[0] != hash_rows([[2, 1]])[0]


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_exact_recall_below_capacity(storage):
    n, p = (100, 5) if storage == "dense" else (1000, 8)
    (N, rec, cells, _), = capacity(n, p, [300], queries=300, storage=storage)
    assert rec == 1.0 and cells > 0


def test_capacity_curve_falls():
    res = capacity(100, 5, [500, 4000, 20000], queries=200)
    assert res[0][1] == 1.0 and res[-1][1] < 0.5          # exact while sparse, then crosstalk


def test_dense_equals_sparse_and_delete():
    rng = np.random.default_rng(0)
    n, p = 60, 4
    d, s = TriadicMemory(n, p, "dense"), TriadicMemory(n, p, "sparse")
    trip = [tuple(np.sort(rng.choice(n, p, replace=False)) for _ in range(3)) for _ in range(200)]
    for x, y, z in trip:
        d.write(x, y, z)
        s.write(x, y, z)
    for x, y, _ in trip[:50]:
        assert np.array_equal(d.read_sums(x, y), s.read_sums(x, y))
    for x, y, z in trip:                                  # deleting every triple empties the memory exactly
        d.write(x, y, z, count=-1)
        s.write(x, y, z, count=-1)
    assert d.cells() == 0 == s.cells()


def test_counts():
    c = Codes(300, 6)
    m = TriadicMemory(300, 6)
    x, y = c.code(1), c.code(2)
    for z, k in ((10, 3), (11, 1)):
        for _ in range(k):
            m.write(x, y, c.code(z))
    r = m.read_sums(x, y)
    assert m.count(x, y, c.code(10), r) == 3 and m.count(x, y, c.code(11), r) == 1
    assert m.count(x, y, c.code(12), r) == 0
    assert np.array_equal(m.read(x, y), c.code(10))      # Overmann's read: the majority value
    assert decode(r, c.table([10, 11, 12]), 6).tolist() == [3, 1, 0]


def repeated_text(T, V=500, seed=0):
    """Random tokens with repeated phrases (so every order answers somewhere)."""
    rng = np.random.default_rng(seed)
    phrases = [rng.integers(0, V, rng.integers(3, 9)) for _ in range(40)]
    out = []
    while len(out) < T:
        out += list(phrases[rng.integers(0, 40)]) if rng.random() < 0.6 else [int(rng.integers(0, V))]
    return np.array(out[:T], np.int64)


def test_context_matches_exact_dict():
    ids = repeated_text(3000)
    a = TriadicContext(300, 6).run(ids)
    b = ExactContext().run(ids)
    same, top = agreement(a, b)
    # 40 phrases repeated ~45 times each: popular keys add crosstalk (a few extra low-count candidates)
    assert same >= 0.99 and top >= 0.995, (same, top)
    assert sum(p.order > 0 for p in b) > 1000
    assert {p.order for p in b} == {0, 2, 3, 4}
    for p, q in zip(a, b):          # count-min: never an answer of a lower order, never a count below the true one
        assert p.order >= q.order
        if p.order == q.order:
            got = dict(zip(p.ids.tolist(), p.counts.tolist()))
            assert all(got.get(i, 0) >= c for i, c in zip(q.ids.tolist(), q.counts.tolist()))
    ids = np.random.default_rng(5).integers(0, 30000, 3000)    # no repeats beyond chance: exact
    assert agreement(TriadicContext(300, 6).run(ids), ExactContext().run(ids)) == (1.0, 1.0)
    ids = repeated_text(3000, V=20000, seed=6)                  # chunks: the counts add up across them
    assert agreement(TriadicContext(300, 6, chunk=700).run(ids), ExactContext().run(ids)) == (1.0, 1.0)


def test_context_is_causal():
    ids = repeated_text(400, seed=1)
    full = TriadicContext(200, 6).run(ids)
    part = TriadicContext(200, 6).run(ids[:250])
    for p, q in zip(full[:250], part):
        assert p.order == q.order and np.array_equal(p.ids, q.ids) and np.array_equal(p.counts, q.counts)


class _Words:
    """A stand-in tokenizer when data/mix's is absent: one stable id per word or punctuation mark (a per-character
    stand-in leaves every MQAR answer after the same 4-character context " is ", which no 2-4-gram memory can tell
    apart)."""

    def encode(self, s):
        import re
        import zlib
        return [1000 + zlib.crc32(w.encode()) % 20000 for w in re.findall(r"\w+|[^\w\s]", s)]


def test_passkey_at_any_distance():
    """The memory's top-1 gives every answer token, with the needle 7000 tokens back (dense uint16, 3 orders)."""
    tok = _Words() if not TOKENIZER.exists() else __import__("chat.prompts", fromlist=["Tokenizer"]).Tokenizer(
        TOKENIZER)
    filler = np.random.default_rng(0).integers(0, 900, 20000)     # random filler tokens (no text)
    ids, spans = passkey(tok, filler, 8000, 0.05, np.random.default_rng(3))
    preds = TriadicContext(300, 6, chunk=2000).run(ids)          # the needle in the first of 4 chunks
    (a, b), = spans
    assert all(preds[t - 1].top()[0] == ids[t] for t in range(a, b))
    ids, spans = mqar(tok, filler, 4000, 20, 10, np.random.default_rng(4))
    preds = TriadicContext(300, 6).run(ids)
    assert all(preds[t - 1].top()[0] == ids[t] for a, b in spans for t in range(a, b))


def test_gate_and_mix():
    good = [((4, True, 0), 0.01, 1.0)] * 50
    bad = [((2, False, 3), 0.9, 0.0)] * 50
    g = Gate.fit(good + bad)
    assert g.lam[(4, True, 0)] >= 0.9 and g.lam[(2, False, 3)] == 0.0
    lp = np.log(np.full(5, 0.2))
    pm = mix_probs(lp, Prediction(3, [1, 2], [3, 1]), 0.5)
    assert np.isclose(pm.sum(), 1.0) and np.isclose(pm[1], 0.1 + 0.375) and np.argmax(pm) == 1


# ------------------------------------------------------------------ the forward and the projector inputs

def tiny_model(DI=0, seed=0):
    from bilinear.core import Model
    c = IH.Cfg(70, 32, 2, 2, 6, 1, 1, 24, 127, DI=DI)
    n = c.V * c.D + c.NL * (c.D + 3 * c.D * c.D + c.D * c.D + c.D + 2 * c.F * c.D + c.F * c.F * c.D) + c.D
    par = IH.from_float(c, np.random.default_rng(seed).normal(0, 0.08, n).astype(np.float32), seed)
    for g in IH.gain_names(c):
        par[g] = np.full(c.D, 65536, np.int64)
    return Model(c, par), c, par


def test_long_forward_is_the_spec():
    from trimem.longctx import LongForward, tables
    m, c, _ = tiny_model()
    ids = np.random.default_rng(1).integers(0, c.V, 24)
    ref, _, _ = m.forward(ids)
    assert np.array_equal(LongForward(m, "plain").forward(ids), ref)
    assert np.array_equal(LongForward(m, "yarn").forward(ids, rows=[3, 23]), ref[[3, 23]])  # = plain at T <= 1024
    assert np.array_equal(tables(64, 16)[1], IH.rope_table(64, 16))
    tq, tk = tables(2048, 16, "yarn")
    assert not np.array_equal(tq, tk) and np.array_equal(tk[0], IH.rope_table(1, 16)[0])


def test_projector_inputs_match_trainer_and_store():
    from trimem.longctx import LongForward
    m, c, par = tiny_model(DI=32 + NB_PAD)
    rng = np.random.default_rng(2)
    ids = repeated_text(24, V=70, seed=2)
    preds = TriadicContext(100, 4).run(ids)
    orders = [2, 3, 4]
    img = img_inputs(m.E, preds, orders)
    assert (img[1] > 0).sum() == sum(p.order > 0 for p in preds) > 0
    tr = IH.Trainer(c, par)
    ref = tr.forward(ids, np.zeros(24, np.int64), img)["logits"]
    assert np.array_equal(LongForward(m).forward(ids, img=img), ref)
    assert not np.array_equal(LongForward(m).forward(ids), ref)
    # the data dir's layout (trimem/build.py): one row per (bucket, token) key, rows per position
    keys = position_keys(preds, orders, c.V)
    uk = np.unique(keys[keys >= 0])
    f8, fa = feature_rows(m.E, uk, c.V)
    rows = np.where(keys >= 0, np.searchsorted(uk, np.maximum(keys, 0)), -1)
    F8, FA = IH.image_rows(rows, f8, fa)
    assert np.array_equal(F8, img[0]) and np.array_equal(FA, img[1])
    assert f8.shape[1] == c.DI and rng is not None
