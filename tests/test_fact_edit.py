"""Fact editing in the triadic FFN cubes (edit/, docs/fact_editing.md) on a toy integer hybrid: the float replica
tracks the integer model, the int8 write is the trainer's master update (and the float model's straight-through
copy of it reads the same int8 weights), both methods write a fact the exact integer model then completes, only the
chosen cubes change, and an edited checkpoint loads as a normal one."""

import mlx.core as mx
import numpy as np
import pytest

from edit import core, evaluate as EV, model as M
from test_chat import tiny_tokenizer
from test_dla import hybrid_ckpt
from tern import intref_hybrid as IH


@pytest.fixture
def toy(tmp_path):
    d = hybrid_ckpt(tmp_path, kvq=4, V=300, cq=45)
    tok = tiny_tokenizer(tmp_path / "tokenizer.json")
    cfg, par = M.load(d)
    return d, tok, cfg, par


FACT = dict(subject="cat", target=" sun", relation="capital", prompt="The cat liked",
            paraphrases=["Once the cat liked"], question="")


def test_float_replica_tracks_integer(toy):
    _, tok, cfg, par = toy
    fm = M.FloatHybrid(cfg, par)
    seqs = [[0] + tok.encode(t) for t in ("Once upon a time there was", "The cat liked to play in the sun.")]
    for s, il in zip(seqs, M.int_logits(cfg, par, seqs)):
        fl = np.array(fm.forward(np.array([s]))[0], np.float64)
        pi, pf = EV.logp(il), EV.logp(fl * 65536.0)
        assert (np.exp(pi) * (pi - pf)).sum(-1).mean() < 0.02
        assert (fl.argmax(-1) == il.argmax(-1)).mean() >= 0.8


def test_write_is_the_master_update(toy):
    _, _, cfg, par = toy
    D, F2 = cfg.D, cfg.F * cfg.F
    p0, st = M.apply_delta(par, {1: np.zeros((D, F2))})
    assert (p0["1.C"] == par["1.C"]).all() and (p0["1.C.e"] == par["1.C.e"]).all() and st[1]["w8_changed"] == 0
    # whole int8 steps: W8 moves by exactly that many steps where the master does not clip
    step = par["1.C.e"][:, None] / 2.0**32
    k = np.random.default_rng(0).integers(-2, 3, (D, F2))
    p1, _ = M.apply_delta(par, {1: k * step})
    ok = (np.abs(par["1.C"] + 256 * k) <= IH.QMAX16).all(axis=1)      # rows that keep their scale
    assert ok.sum() > D // 2 and (IH.w8(p1["1.C"]) - IH.w8(par["1.C"]) == k)[ok].all()
    # the float model's straight-through write reads the same int8 weights
    d = np.random.default_rng(1).normal(0, 0.7, (D, F2)) * step
    d[np.abs(par["1.C"]) > IH.QMAX16 - 1024] = 0                        # no row leaves the master's range
    p2, st = M.apply_delta(par, {1: d})
    fm = M.FloatHybrid(cfg, par)
    q = np.array(fm.quantized_cube(1, mx.array(d.astype(np.float32))))
    same = st[1]["rescaled"] == 0
    diff = np.abs(q - IH.w8(p2["1.C"]) * step) > 1e-3 * step              # float32 vs float64 at a rounding tie
    assert same and diff.mean() < 1e-3
    # a row pushed past the master's range gets a larger scale, keeping its real values to one int8 step
    big = np.zeros((D, F2))
    big[3, 0] = 300 * step[3, 0]
    p3, st = M.apply_delta(par, {1: big})
    assert st[1]["rescaled"] == 1 and p3["1.C.e"][3] > par["1.C.e"][3]
    want = IH.real_mat(par, "1.C")[3] + big[3]
    assert np.abs(IH.real_mat(p3, "1.C")[3] - want).max() <= 1.01 * p3["1.C.e"][3] / 2.0**32
    assert (p3["0.C"] is par["0.C"]) and (p3["1.xy"] is par["1.xy"])


@pytest.mark.parametrize("method", ["grad", "rome"])
def test_edit_writes_the_fact(toy, tmp_path, method):
    d, tok, cfg, par = toy
    fm = M.FloatHybrid(cfg, par)
    assert not EV.target_scores(cfg, par, tok, [(FACT["prompt"], FACT)])[0][0]
    if method == "grad":
        deltas = core.edit_grad(fm, tok, [FACT], [1], steps=60, lr=3.0, log=lambda s: None)
    else:
        deltas = core.edit_rome(fm, tok, [FACT], [1], lam=0.01, log=lambda s: None)
    assert sorted(deltas) == [1]
    p2, _ = M.apply_delta(par, deltas, rescale=method == "rome")
    ok, p_first, _ = EV.target_scores(cfg, p2, tok, [(FACT["prompt"], FACT)])[0]
    assert ok and p_first > 0.3
    out = M.save_checkpoint(d, tmp_path / "edited" / d.name, p2, [1])
    assert (out.parent / "cfg.npy").exists() and (out.parent / "tokenizer.json").exists()
    cfg3, p3 = M.load(out)
    for n in p3:
        assert (p3[n] == (p2 if n.startswith("1.C") else par)[n]).all(), n


def test_batch_positions(toy):
    _, tok, _, _ = toy
    x, y, lm, km = core.batch(tok, [FACT], "last")
    ids, n, sub = core.encode_fact(tok, FACT)
    assert list(x[0, :len(ids) - 1]) == ids[:-1] and list(y[0, :len(ids) - 1]) == ids[1:]
    assert lm[0].sum() == len(ids) - n and (km == lm).all()
    _, _, _, ks = core.batch(tok, [FACT], "subject")
    assert ks[0].sum() == 1 and ks[0, sub] == 1 and sub < n - 1
