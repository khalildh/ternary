"""The two-level (class-factored) output head's spec, tern/intref_head2.py (docs/integer_hybrid.md "Two-level head"):
the full distribution sums to 1 (Q30, within its rounding bound) and matches the float product, rare tokens keep a
nonzero probability, the certified greedy search equals the argmax of the full distribution, sampling draws from it,
the two-level loss and its gradients match float64 (and finite differences of the float loss), and the trainer's
gradients of the group scorer and of E's head rows match float within the int8 error quantizers' noise."""

import math

import numpy as np
import pytest

from tern import intref_head2 as H2
from tern import intref_hybrid as H

I64 = np.int64
Q30 = 1 << 30


def rnd_scores(rng, n, k, spread=8.0):
    return np.round(rng.normal(0, spread, (n, k)) * 65536).astype(I64)


def float_full(gl, lg, groups):
    gl, lg = np.asarray(gl, float) / 65536, np.asarray(lg, float) / 65536
    pg = np.exp(gl - gl.max(-1, keepdims=True))
    pg /= pg.sum(-1, keepdims=True)
    out = np.zeros(lg.shape)
    for g in range(gl.shape[-1]):
        m = groups == g
        e = np.exp(lg[:, m] - lg[:, m].max(-1, keepdims=True))
        out[:, m] = pg[:, g:g + 1] * e / e.sum(-1, keepdims=True)
    return out


@pytest.mark.parametrize("V,NG", [(32768, 128), (729 * 9, 9), (64, 8)])
def test_full_distribution_sums_to_one(V, NG):
    rng = np.random.default_rng(V)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    S = V // NG
    gl, lg = rnd_scores(rng, 3, NG, 3.0), rnd_scores(rng, 3, V, 3.0)
    p = H2.full_dist(gl, lg, groups)
    assert (p >= 0).all()
    err = np.abs(p.sum(-1) - Q30)
    assert (err <= (NG + S + V) // 2).all(), err          # the rounding bound (module docstring)
    pf = float_full(gl, lg, groups)
    # each p within the iexp polynomial's relative error (iexp(0) = 2^30 - 59441: ~5.5e-5 per exponential, two levels
    # of ratios) and the rounding of the three integer steps (a few Q30 units)
    assert np.all(np.abs(p / Q30 - pf) <= 3e-4 * pf + 3.0 / Q30)


def test_rare_tokens_do_not_round_to_zero():
    """A token at ~1e-6 overall (and ~1e-5 in its group: below Q15's 2^-16) keeps a probability within a few percent."""
    V, NG = 32768, 128
    groups = H2.balanced_groups(V, NG)
    gl = np.zeros((1, NG), I64)
    gl[0, 0] = int(3.0 * 65536)             # group 0 well ahead: pg ~ 0.14
    lg = np.zeros((1, V), I64)
    lg[0, 5] = -int(11.5 * 65536)           # token 5 of group 0: pt ~ 1e-5 / 255
    p = H2.full_dist(gl, lg, groups)
    pf = float_full(gl, lg, groups)
    assert pf[0, 5] < 2e-6 and p[0, 5] > 0
    assert abs(p[0, 5] - pf[0, 5] * Q30) <= 1 + 1e-3 * pf[0, 5] * Q30        # (Q30: ~5.8 units)
    # a whole unlikely group: pg ~ 1e-5, its tokens ~ 4e-8 each
    gl[0, 7] = -int(10.0 * 65536)
    p = H2.full_dist(gl, lg, groups)
    pf = float_full(gl, lg, groups)
    m = groups == 7
    assert (p[0, m] > 0).all() and np.all(np.abs(p[0, m] - pf[0, m] * Q30) <= 1 + 1e-3 * pf[0, m] * Q30)


def argmax_full(p):
    mx = p.max()
    return int(np.flatnonzero(p == mx).min())


@pytest.mark.parametrize("V,NG", [(32768, 128), (64, 8), (243 * 9, 243)])
def test_certified_greedy_is_the_argmax(V, NG):
    rng = np.random.default_rng(NG)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    _, _, members = H2.check_groups(groups, V)
    scored = []
    for trial in range(40):
        spread = [0.5, 2.0, 6.0][trial % 3]
        gl, lg = rnd_scores(rng, 1, NG, spread)[0], rnd_scores(rng, 1, V, spread)[0]
        if trial % 4 == 0:          # the trap: the best group spread flat, a slightly weaker one with one peaked token
            o = H2.group_order(H2.isoft(gl))
            lg[members[o[0]]] = 0
            lg[members[o[1]][3]] = 20 * 65536
        if trial % 5 == 0:          # ties: equal scores everywhere
            gl[:] = 0
            lg[:] = 0
        p = H2.full_dist(gl[None], lg[None], groups)[0]
        tok, pt, n = H2.greedy(gl, lambda g: lg[members[g]], members)
        assert tok == argmax_full(p) and pt == p.max(), trial
        scored.append(n)
    assert np.median(scored) < NG          # (it does stop early)


def test_sampling_draws_the_distribution():
    V, NG = 64, 8
    rng = np.random.default_rng(3)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    _, _, members = H2.check_groups(groups, V)
    gl, lg = rnd_scores(rng, 1, NG, 1.0)[0], rnd_scores(rng, 1, V, 1.0)[0]
    p = H2.full_dist(gl[None], lg[None], groups)[0] / Q30
    n = 6000
    cnt = np.zeros(V)
    for ctr in range(n):
        cnt[H2.sample(gl, lambda g: lg[members[g]], members, 65536, 0, 7, ctr, 0, 1)] += 1
    # the sampler's Q20 weights: within sampling noise of p (4 sigma per token)
    assert np.all(np.abs(cnt / n - p) <= 4 * np.sqrt(p * (1 - p) / n) + 1e-3)
    a = H2.sample(gl, lambda g: lg[members[g]], members, 65536, 0, 7, 11, 0, 1)
    assert a == H2.sample(gl, lambda g: lg[members[g]], members, 65536, 0, 7, 11, 0, 1)      # deterministic
    assert H2.sample(gl, lambda g: lg[members[g]], members, 0, 0, 7, 11, 0, 1) == argmax_full(p)


def float_loss2(gl, lg, y, groups):
    """-log p(g) - log p(y | g) in float64 and its gradients wrt the scores (real units)."""
    gl, lg = np.asarray(gl, float), np.asarray(lg, float)
    g = groups[y]
    pg = np.exp(gl - gl.max())
    pg /= pg.sum()
    m = groups == g
    e = np.where(m, np.exp(lg - lg[m].max()), 0)
    pt = e / e.sum()
    loss = -math.log(pg[g]) - math.log(pt[y])
    dgl = pg.copy()
    dgl[g] -= 1
    dl = pt.copy()
    dl[y] -= 1
    return loss, dl, dgl


def test_loss_and_score_gradients():
    V, NG = 256, 16
    rng = np.random.default_rng(5)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    N = 12
    gl, lg = rnd_scores(rng, N, NG, 2.0), rnd_scores(rng, N, V, 2.0)
    tgt = rng.integers(0, V, N)
    tgt[3] = -1
    lv, dl, dgl = H2.loss2(lg, gl, tgt, groups)
    assert lv[3] == 0 and not dl[3].any() and not dgl[3].any()
    for n in range(N):
        if tgt[n] < 0:
            continue
        L, fdl, fdgl = float_loss2(gl[n] / 65536, lg[n] / 65536, tgt[n], groups)
        assert abs(lv[n] / 65536 - L) < 2e-4
        assert np.all(np.abs(dl[n] / 2.0**24 - fdl) <= 2e-4 * np.abs(fdl) + 1e-7)
        assert np.all(np.abs(dgl[n] / 2.0**24 - fdgl) <= 2e-4 * np.abs(fdgl) + 1e-7)
        assert not dl[n][groups != groups[tgt[n]]].any()            # only the target group's token rows
        # finite differences of the float loss agree with the formula
        for j in (int(tgt[n]), int(np.flatnonzero(groups == groups[tgt[n]])[0])):
            h = 1e-6
            a, b = lg[n] / 65536.0, lg[n] / 65536.0
            a = a.copy()
            b = b.copy()
            a[j] += h
            b[j] -= h
            fd = (float_loss2(gl[n] / 65536, a, tgt[n], groups)[0] - float_loss2(gl[n] / 65536, b, tgt[n], groups)[0]) / (2 * h)
            assert abs(fd - fdl[j]) < 1e-5
    # log p of the loss (logprob) and of the full distribution agree
    p = H2.full_dist(gl, lg, groups)
    for n in range(N):
        if tgt[n] >= 0:
            assert abs(H2.logprob(gl[n], lg[n], tgt[n], groups)[0] / 65536 - math.log(p[n, tgt[n]] / Q30)) < 1e-3


TINY = [64, 32, 1, 2, 6, 1, 2, 8]          # V D NL H F KVQ B T


def tiny_trainer(seed=0, NG=8):
    rng = np.random.default_rng(seed)
    V, D, NL, H_, F, KVQ, B, T = TINY
    cfg = H.Cfg(V, D, NL, H_, F, KVQ, B, T, NG=NG)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    par = H.from_float(cfg, np.concatenate(parts).astype(np.float32), groups=groups)
    w = rng.integers(0, V, B * T + 1)
    return cfg, par, groups, w[:-1].astype(I64), w[1:].astype(I64)


def test_init_grp_is_the_mean_row():
    cfg, par, groups, _, _ = tiny_trainer()
    _, _, members = H2.check_groups(groups, cfg.V)
    E = H.real_mat(par, "E")
    G = H.real_mat(par, "grp")
    want = E[members].mean(axis=1)
    assert np.abs(G - want).max() <= np.abs(want).max(axis=1).max() / 127 * 0.51 + 1e-9


def test_trainer_gradients_match_float():
    """The integer gradients of the group scorer (all rows) and E's head part (the target groups' rows only) against
    float64 from the same forward integers: within the int8 SR error quantizers' noise."""
    cfg, par, groups, tok, tgt = tiny_trainer(1)
    tr = H.Trainer(cfg, par, groups=groups)
    f = tr.forward(tok, tgt)
    G = tr.backward(f, tok, 1)
    h = f["fq"] * (f["fa"][:, None] / 2.0**24)                     # the head's input rows (real)
    dgl = f["dgl"] / 2.0**24
    want = dgl.T @ h                                                # d(sum loss) / d(grp real), (NG, D)
    got = G["grp"] / 2.0**20
    assert np.linalg.norm(got - want) < 0.05 * np.linalg.norm(want)
    # E's head gradient: no gradient rows outside the target groups (the embedding part is the input tokens')
    tr2 = H.Trainer(cfg, par, groups=groups)
    f2 = tr2.forward(tok, tgt)
    head = H.lin_dw(f2["dlogits"], f2["fa"], f2["fq"], 24, tr2.seed + (1 << 32), 256 + 2 * 4 * cfg.NL + 1)
    hit = np.zeros(cfg.V, bool)
    hit[np.isin(groups, groups[tgt])] = True
    assert not head[~hit].any() and head[hit].any()
    wantE = (f2["dlogits"] / 2.0**24).T @ h
    assert np.linalg.norm(head / 2.0**20 - wantE) < 0.05 * np.linalg.norm(wantE)


def test_trainer_steps_and_flat_unchanged():
    """A few two-level steps train (loss over the same batch falls); a cfg without NG is the flat head as before."""
    cfg, par, groups, tok, tgt = tiny_trainer(2)
    tr = H.Trainer(cfg, par, groups=groups, steps=20, warmup=2)
    losses = [tr.step(tok, tgt)["loss"] for _ in range(12)]
    assert losses[-1] < losses[0]
    assert "grp" in tr.params() and tr.params()["grp"].shape == (cfg.NG, cfg.D)
    flat = H.Cfg(*TINY)
    assert [n for n, _, _ in H.mat_names(flat)] == [n for n, _, _ in H.mat_names(cfg)][:-1]
    assert list(cfg.vec()) == TINY + [127, 0, cfg.D, 8] and H.Cfg(*cfg.vec()).NG == 8
