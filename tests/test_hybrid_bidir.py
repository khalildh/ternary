"""Non-causal attention in the integer hybrid spec (tern/intref_hybrid.py, cfg.causal = False; the masked-diffusion
experiment scripts/research_diffusion/masked_diffusion.py): the probabilities cover every key, the backward matches
the float gradient of softmax attention, and a token reads positions after it, which the causal model never does.
Mixed training (Trainer(mixed=M): AR and masked-diffusion steps of one model): the masking, the weights, the AR steps
unchanged, and the composition with the trit E (etrit) and a teacher."""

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


def params(cfg, seed=0):
    rng = np.random.default_rng(seed)
    return IH.from_float(cfg, np.concatenate([rng.normal(0, 0.05, cfg.V * cfg.D)] + [
        np.concatenate([np.ones(cfg.D), rng.normal(0, 0.15, 3 * cfg.D ** 2), rng.normal(0, 0.05, cfg.D ** 2), np.ones(cfg.D),
                        rng.uniform(-0.2, 0.2, 2 * cfg.F * cfg.D), rng.normal(0, 0.05, cfg.F ** 2 * cfg.D)])
        for _ in range(cfg.NL)] + [np.ones(cfg.D)]).astype(np.float32))


def test_bidirectional_reads_later_tokens():
    cfg = IH.Cfg(*SMALL)
    rng = np.random.default_rng(0)
    par = params(cfg)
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


def same_state(a, b):
    sa, sb = a.state(), b.state()
    assert sa.keys() == sb.keys()
    return all(np.array_equal(sa[k], sb[k]) for k in sa)


def test_diffusion_batch():
    cfg = IH.Cfg(*SMALL)
    tok = np.random.default_rng(0).integers(10, cfg.V, cfg.N)
    a, b = IH.diffusion_batch(tok, cfg, 5, 3), IH.diffusion_batch(tok, cfg, 5, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    t2, tg, wq, kr = a
    m = (t2 == IH.MASK_ID).reshape(cfg.B, cfg.T)
    k = m.sum(axis=1)
    assert (k >= 1).all() and (k <= cfg.T).all() and (np.diff(k) >= 0).all()   # stratified: k grows with b
    assert ((tg >= 0).reshape(cfg.B, cfg.T) == m).all()
    assert (tg[tg >= 0] == tok[tg >= 0]).all() and (t2[t2 != IH.MASK_ID] == tok[t2 != IH.MASK_ID]).all()
    assert (kr == np.repeat(k, cfg.T)).all()
    assert (wq == np.repeat(np.minimum(((cfg.T << 16) + k // 2) // k, IH.DIFF_CAP << 16), cfg.T)).all()
    ks = [(IH.diffusion_batch(tok, cfg, 5, c)[1] >= 0).sum() for c in range(200)]
    assert abs(np.mean(ks) / cfg.N - 0.5) < 0.05                                 # k uniform-ish on 1..T


def test_mixed_ar_steps_unchanged_and_weight_one_is_plain():
    cfg = IH.Cfg(*SMALL)
    rng = np.random.default_rng(1)
    toks = rng.integers(10, cfg.V, (3, cfg.N))
    tgts = rng.integers(0, cfg.V, (3, cfg.N))
    plain = IH.Trainer(cfg, params(cfg), seed=3, steps=6, warmup=1)
    mixed = IH.Trainer(cfg, params(cfg), seed=3, steps=6, warmup=1, mixed=2)
    assert plain.step(toks[0], tgts[0])["diff"] == 0 and mixed.step(toks[0], tgts[0])["diff"] == 0
    assert same_state(plain, mixed)                                             # step 1: an AR step of the same weights
    info = mixed.step(toks[1], tgts[1])
    assert info["diff"] == 1 and info["sat"] == 0 and cfg.causal              # step 2: diffusion; the mask restored
    # a diffusion step with every weight 1 (2^16) is a plain step on the masked windows with bidirectional attention
    a = IH.Trainer(cfg, params(cfg), seed=3, steps=6, warmup=1)
    b = IH.Trainer(cfg, params(cfg), seed=3, steps=6, warmup=1)
    tok, tgt, _, _ = IH.diffusion_batch(toks[2], cfg, 3, 1)
    cfg.causal = False
    try:
        a.step(tok, tgt)
        b.t += 1
        b._step(tok, tgt, None, 1, np.full(cfg.N, 1 << 16))
    finally:
        cfg.causal = True
    assert same_state(a, b)


def test_mixed_with_trit_e_and_teacher():
    cfg = IH.Cfg(*SMALL)
    rng = np.random.default_rng(2)
    par = params(cfg)
    par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    tok, tgt = rng.integers(10, cfg.V, cfg.N), rng.integers(0, cfg.V, cfg.N)
    tr = IH.Trainer(cfg, dict(par), steps=4, warmup=1, etrit=1, mixed=2)
    for _ in range(4):
        info = tr.step(tok, tgt)
        assert info["sat"] == 0
    assert IH.is_trit_master(tr.st["E"].P)
    # diffusion steps ignore the teacher: mixed=1 with and without one train the same
    a = IH.Trainer(cfg, dict(par), steps=4, warmup=1, etrit=1, mixed=1)
    b = IH.Trainer(cfg, dict(par), steps=4, warmup=1, etrit=1, mixed=1, teacher=params(cfg, 9))
    for _ in range(2):
        assert a.step(tok, tgt)["loss"] == b.step(tok, tgt)["loss"]
    assert same_state(a, b)
    tot, n = a.evaluate_diff(rng.integers(10, cfg.V, 4 * cfg.N), 2 * cfg.N, reps=2)
    assert n == 4 * cfg.N and 0 < tot / n / 65536 < 2 * np.log(cfg.V) and cfg.causal
