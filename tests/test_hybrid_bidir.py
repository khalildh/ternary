"""Non-causal attention in the integer hybrid spec (tern/intref_hybrid.py, cfg.causal = False; the masked-diffusion
experiment scripts/research_diffusion/masked_diffusion.py): the probabilities cover every key, the backward matches
the float gradient of softmax attention, and a token reads positions after it, which the causal model never does."""

import numpy as np

from tern import intref_hybrid as IH

SMALL = [70, 32, 2, 2, 6, 1, 2, 20]   # V D NL H F KVQ B T


def qkv(cfg, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.integers(-3 << 12, 3 << 12, (cfg.N, cfg.D))
    k = IH.kv_quant(rng.integers(-3 << 12, 3 << 12, (cfg.N, cfg.D)), cfg)
    v = IH.kv_quant(rng.integers(-3 << 12, 3 << 12, (cfg.N, cfg.D)), cfg)
    return q, k, v


def test_probs_cover_all_keys():
    cfg = IH.Cfg(*SMALL)
    q, k, _ = qkv(cfg)
    pc = IH.probs(q, k, cfg)
    assert (np.triu(pc[0, 0], 1) == 0).all()
    cfg.causal = False
    p = IH.probs(q, k, cfg)
    assert (np.abs(p.sum(-1) - (1 << 15)) <= cfg.T).all()
    assert (np.triu(p[0, 0], 1) != 0).any()
    assert (p[..., -1, :] == pc[..., -1, :]).all()      # the last row sees every key either way


def test_backward_matches_float():
    cfg = IH.Cfg(*SMALL)
    cfg.causal = False
    q, k, v = qkv(cfg, 1)
    dO = np.random.default_rng(2).integers(-1 << 24, 1 << 24, (cfg.N, cfg.D))
    dq, dk, dv = IH.attn_bwd(q, k, v, dO, cfg)
    h = lambda x: IH.heads(np.asarray(x, np.float64), cfg)  # noqa: E731
    qh, kh, vh, gh = h(q) / 4096, h(k) / 4096, h(v) / 4096, h(dO) / 2**24
    S = qh @ kh.transpose(0, 1, 3, 2) / np.sqrt(cfg.DH)
    p = np.exp(S - S.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    dP = gh @ vh.transpose(0, 1, 3, 2)
    dS = p * (dP - (p * dP).sum(-1, keepdims=True)) / np.sqrt(cfg.DH)
    ref = {"q": dS @ kh, "k": dS.transpose(0, 1, 3, 2) @ qh, "v": p.transpose(0, 1, 3, 2) @ gh}
    for name, got in (("q", dq), ("k", dk), ("v", dv)):
        g = h(got) / 2**24
        err = np.abs(g - ref[name]).max() / np.abs(ref[name]).max()
        assert err < 0.02, (name, err)


def test_bidirectional_reads_later_tokens():
    cfg = IH.Cfg(*SMALL)
    rng = np.random.default_rng(0)
    par = IH.from_float(cfg, np.concatenate([rng.normal(0, 0.05, cfg.V * cfg.D)] + [
        np.concatenate([np.ones(cfg.D), rng.normal(0, 0.15, 3 * cfg.D ** 2), rng.normal(0, 0.05, cfg.D ** 2), np.ones(cfg.D),
                        rng.uniform(-0.2, 0.2, 2 * cfg.F * cfg.D), rng.normal(0, 0.05, cfg.F ** 2 * cfg.D)])
        for _ in range(cfg.NL)] + [np.ones(cfg.D)]).astype(np.float32))
    tok = rng.integers(0, cfg.V, cfg.N)
    tok2 = tok.copy()
    tok2[cfg.T - 1] = (tok[cfg.T - 1] + 1) % cfg.V                 # the last token of window 0
    tgt = np.full(cfg.N, IH.IGNORE)
    for causal, changes in ((True, False), (False, True)):
        cfg.causal = causal
        tr = IH.Trainer(cfg, par)
        a, b = tr.forward(tok, tgt)["logits"], tr.forward(tok2, tgt)["logits"]
        assert (a[0] != b[0]).any() == changes
        assert (a[cfg.T:] == b[cfg.T:]).all()                       # window 1 is untouched either way
    tr = IH.Trainer(cfg, par, steps=3)
    info = tr.step(tok, rng.integers(0, cfg.V, cfg.N))
    assert info["sat"] == 0 and info["loss"] > 0
