"""Attention masks of the integer hybrid spec beyond causal (tern/intref_hybrid.py mask_block: "full", "block",
"bd3"; docs/diffusion.md) and block diffusion with BD3-LM's doubled window (clean copy + noisy copy) mixed with AR
steps: the recomputed attention (attend_3pass, attn_bwd_recompute) equals the stored one (probs / attend, attn_bwd)
bit for bit under every mask, as tests/test_hybrid_long.py checks the causal one; a noisy block reads neither its own
clean tokens nor later ones; the two copies compute exactly what a model given only their own context computes
(which also checks the noisy copy's RoPE positions); and a mixed trainer with the stored and the recomputed attention
ends in the same state."""

import numpy as np
import pytest

from tern import intref_hybrid as IH

MASKS = [("causal", 1, 40), ("full", 1, 40), ("block", 8, 40), ("block", 7, 33), ("bd3", 4, 40), ("bd3", 5, 70),
         ("bd3", 1, 32)]


def shape(mask, block, T, B=2, H=2, DH=24, kvq=4):
    return IH.Cfg(70, H * DH, 1, H, 6, kvq, B, T).with_mask(mask, block)


def wide(cfg, seed):
    rng = np.random.default_rng(seed)
    big = (1 << 20) - 1
    q = rng.integers(-big, big + 1, (cfg.N, cfg.D))
    q[:5] = rng.integers(-3, 4, (5, cfg.D))                  # ties of the maximum
    k = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    v = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    dO = rng.integers(-(1 << 31) + 1, 1 << 31, (cfg.N, cfg.D))
    return q, k, v, dO


@pytest.mark.parametrize("mask,block,T", MASKS)
def test_recompute_equals_stored(mask, block, T):
    cfg = shape(mask, block, T)
    q, k, v, dO = wide(cfg, T + block)
    for blk in (7, 16, 256):
        P = np.zeros((cfg.B, cfg.H, cfg.T, cfg.T), np.int64)
        O, mx, Ss = IH.attend_3pass(q, k, v, cfg, block=blk, probs_out=P, stats=True)
        assert np.array_equal(P, IH.probs(q, k, cfg))
        assert np.array_equal(O, IH.attend(q, k, v, cfg))
    want = IH.attn_bwd(q, k, v, dO, cfg)
    for chunk in (1, 7, 32, T, 256):
        got = IH.attn_bwd_recompute(q, k, v, dO, mx, Ss, cfg, chunk)
        for g, w in zip(got, want):
            assert np.array_equal(g, w), (chunk,)


def test_bd3_mask():
    c = shape("bd3", 4, 24)                                  # L 12, blocks of 4
    m = IH.attn_mask(c)
    L = c.L
    assert np.array_equal(m[:L, :L], np.tril(np.ones((L, L), bool))) and not m[:L, L:].any()
    for i in range(L, 2 * L):
        g = (i - L) // 4
        assert set(np.flatnonzero(m[i])) == set(range(4 * g)) | set(range(L + 4 * g, L + 4 * g + 4))
    assert np.array_equal(c.pos(), np.concatenate([np.arange(L), np.arange(L)]))
    assert np.array_equal(IH.attn_mask(shape("block", 3, 7)), np.arange(7)[None] // 3 <= np.arange(7)[:, None] // 3)


def params(cfg, seed=0):
    rng = np.random.default_rng(seed)
    D, F = cfg.D, cfg.F
    return IH.from_float(cfg, np.concatenate([rng.normal(0, 0.05, cfg.V * D)] + [
        np.concatenate([np.ones(D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D), np.ones(D),
                        rng.uniform(-0.2, 0.2, 2 * F * D), rng.normal(0, 0.05, F * F * D)])
        for _ in range(cfg.NL)] + [np.ones(D)]).astype(np.float32))


SMALL = [70, 32, 2, 2, 6, 4, 1, 32]   # V D NL H F KVQ B T


def logits(cfg, par, tok):
    return IH.Trainer(cfg, par).forward(np.asarray(tok, np.int64), np.full(len(tok), IH.IGNORE))["logits"]


def test_bd3_copies_equal_their_own_context():
    """In the doubled window (L 16, blocks of 4), the clean rows' logits are a causal forward of the clean window
    alone, and the noisy rows of block 0 a full-attention forward of that noisy block alone (positions 0..3); a noisy
    block's logits do not change when its own or a later clean block changes, and change when an earlier one does."""
    base = IH.Cfg(*SMALL)
    par = params(base)
    d = base.with_mask("bd3", 4, B=1, T=32)
    rng = np.random.default_rng(4)
    clean = rng.integers(10, 70, 16)
    noisy = np.where(rng.random(16) < 0.5, IH.MASK_ID, clean)
    lg = logits(d, par, np.concatenate([clean, noisy]))
    assert np.array_equal(lg[:16], logits(base.with_mask("causal", B=1, T=16), par, clean))
    assert np.array_equal(lg[16:20], logits(base.with_mask("full", B=1, T=4), par, noisy[:4]))
    for g in range(4):                                       # change clean block g
        c2 = clean.copy()
        c2[4 * g:4 * g + 4] = (c2[4 * g:4 * g + 4] + 1 - 10) % 60 + 10
        lg2 = logits(d, par, np.concatenate([c2, noisy]))
        rows = lg2[16:].reshape(4, 4, -1) != lg[16:].reshape(4, 4, -1)
        assert not rows[:g + 1].any() and rows[g + 1:].any(axis=(1, 2)).all()


def test_bd3_batch():
    d = IH.Cfg(*SMALL).with_mask("bd3", 4, B=3, T=32)
    tok = np.random.default_rng(1).integers(10, 70, 3 * 16)
    a = IH.bd3_batch(tok, d, 2, 5)
    assert all(np.array_equal(x, y) for x, y in zip(a, IH.bd3_batch(tok, d, 2, 5)))
    t2, tg, w, kr = (x.reshape(3, 32) for x in a)
    c = tok.reshape(3, 16)
    assert np.array_equal(t2[:, :16], c) and (tg[:, :16] == IH.IGNORE).all() and (w[:, :16] == 1 << 16).all()
    m = t2[:, 16:] == IH.MASK_ID
    assert np.array_equal(m, tg[:, 16:] >= 0) and np.array_equal(tg[:, 16:][m], c[m])
    assert np.array_equal(t2[:, 16:][~m], c[~m])
    k = kr[:, 16:].reshape(3, 4, 4)
    assert (k == k[..., :1]).all() and np.array_equal(m.reshape(3, 4, 4).sum(-1), k[..., 0])
    assert ((1 <= k) & (k <= 4)).all()
    assert np.array_equal(w[:, 16:], np.minimum(((4 << 16) + kr[:, 16:] // 2) // kr[:, 16:], IH.DIFF_CAP << 16))


def test_mixed_bd3_stored_equals_recompute():
    """mixed=2 dmode bd3 (AR steps on 1 window of 32, block diffusion on 2 windows of 16 doubled to 32, blocks of 4):
    the first step is a plain AR step; with the stored and the recomputed attention every step's integers and the end
    state are the same; the bound is finite."""
    cfg = IH.Cfg(*SMALL)
    rng = np.random.default_rng(6)
    kw = dict(seed=1, steps=4, warmup=1, mixed=2, dmode="bd3", dblock=4, dlen=16, dbatch=2)
    a = IH.Trainer(cfg, params(cfg), **kw)
    b = IH.Trainer(cfg, params(cfg), attn="recompute", attn_chunk=8, **kw)
    plain = IH.Trainer(cfg, params(cfg), seed=1, steps=4, warmup=1)
    for s in range(4):
        tok = rng.integers(10, 70, 32)
        tgt = rng.integers(0, 70, 32)
        ia, ib = a.step(tok, tgt), b.step(tok, tgt)
        assert ia == ib and ia["diff"] == s % 2 and ia["sat"] == 0
        if s == 0:
            plain.step(tok, tgt)
            assert all(np.array_equal(x, y) for x, y in zip(plain.state().values(), a.state().values()))
    sa, sb = a.state(), b.state()
    assert all(np.array_equal(sa[k], sb[k]) for k in sa)
    assert a.cfg is cfg and cfg.mask == "causal"
    tot, n = a.evaluate_diff(rng.integers(10, 70, 64), 64)
    assert n == 64 and 0 < tot / n / 65536 < 2 * np.log(70)
