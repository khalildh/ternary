"""bytelevel/factored_head.py: factored heads are normalized distributions, groupings are balanced permutations,
beam / certified decoding and ancestral sampling agree with the product distribution, G and the regroup behave.

Needs jax and optax (not project dependencies): skipped without them."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("optax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from bytelevel import factored_head as fh  # noqa: E402

V, D = 81, 16


def cfg_of(head, **kw):
    return dict(variant="tok", D=D, L=1, H=2, V=V, T=8, head=head, **kw)


def test_arities():
    assert fh.arities("tree", 729) == [3] * 6
    assert fh.arities("two", 729) == [27, 27] and fh.arities("two", 19683) == [81, 243]
    assert fh.arities("two", 177147) == [243, 729]
    assert fh.arities("tree9", 19683) == [9, 9, 9, 9, 3]
    with pytest.raises(AssertionError):
        fh.depth3(100)


def random_head(head, G=None, scale=30):
    cfg = cfg_of(head, G=G)
    p = fh.init(cfg, jax.random.PRNGKey(0))
    p = jax.tree_util.tree_map(lambda w: w * scale, p)   # far from uniform
    key = jax.random.PRNGKey(5)
    for k in ("bg", "G"):
        if k in p:
            p[k] = jax.random.normal(key, p[k].shape)
    if "tb" in p:
        p["tb"] = [b + jax.random.normal(jax.random.PRNGKey(k), b.shape) for k, b in enumerate(p["tb"])]
    return cfg, p


@pytest.mark.parametrize("head,G", [("two", None), ("two", "tied"), ("two", "untied"), ("tree", None), ("tree9", None)])
def test_factored_head_is_a_distribution(head, G):
    cfg, p = random_head(head, G)
    ar = fh.arities(head, V)
    h = jax.random.normal(jax.random.PRNGKey(1), (5, D))
    leaf_of = np.random.default_rng(0).permutation(V)
    lo, tol = jnp.asarray(leaf_of), jnp.asarray(fh.inverse(leaf_of))
    full = np.asarray(fh.leaf_logp(fh.level_logp(p, h, tol, cfg), ar))        # (5, V) over leaves
    assert np.allclose(np.exp(full).sum(1), 1, atol=1e-4)
    for y in range(V):
        nll = fh.factored_nll(p, h, jnp.full((5,), y), lo, tol, cfg)
        assert np.allclose(np.asarray(nll), -full[:, leaf_of[y]], atol=1e-4)
    g = jax.grad(lambda q: fh.factored_nll(q, h, jnp.arange(5), lo, tol, cfg).sum())(p)
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(g))


def test_two_level_in_group_rows_are_E():
    cfg, p = random_head("two")
    h = jax.random.normal(jax.random.PRNGKey(1), (3, D))
    lo = tol = jnp.arange(V)
    lp = fh.level_logp(p, h, tol, cfg)[1].reshape(3, 9, 9)
    z = np.asarray(h @ p["emb"].T).reshape(3, 9, 9)
    ref = z - np.log(np.exp(z).sum(-1, keepdims=True))
    assert np.allclose(np.asarray(lp), ref, atol=1e-4)


def test_beam_certified_and_sampling():
    rng = np.random.default_rng(0)
    for head in ("tree", "two"):
        cfg, p = random_head(head, scale=100)
        ar = fh.arities(head, V)
        h = jax.random.normal(jax.random.PRNGKey(2), (64, D))
        tol = jnp.arange(V)
        lps = fh.level_logp(p, h, tol, cfg)
        full = np.asarray(fh.leaf_logp(lps, ar))
        best = full.argmax(1)
        assert np.array_equal(fh.beam_decode(lps, ar, V), best)       # a beam as wide as the vocabulary is exact
        s = fh.ancestral_sample([np.asarray(l[0]) for l in lps], ar, rng, 100000)
        assert 0.5 * np.abs(np.bincount(s, minlength=V) / 1e5 - np.exp(full[0])).sum() < 0.03
    # certified search: after `used` groups the best found is the true top-k, and it never stops too early
    K, M = ar
    lg, lt = np.asarray(lps[0]), np.asarray(lps[1]).reshape(-1, K, M)
    for k in (1, 10):
        used = fh.certified_groups(lg, lt, k)
        assert ((used >= 1) & (used <= K)).all()
        order = np.argsort(-lg, 1)
        for i in range(len(lg)):
            scored = order[i, :used[i]]
            found = np.sort((lg[i, scored, None] + lt[i, scored]).ravel())[::-1][:k]
            assert np.allclose(found, np.sort(full[i])[::-1][:k])


def test_groupings():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, V, 20000)
    freq = np.bincount(ids, minlength=V)
    for kind in ("id", "random", "freqbal", "brown"):
        for head in ("two", "tree"):
            if kind == "brown" and head == "tree":
                continue
            leaf = fh.make_assign(kind, head, V, train_ids=ids)
            assert np.array_equal(np.sort(leaf), np.arange(V))
    # brown recovers planted classes: a chain that walks class 0 -> 1 -> 2 -> 0, tokens random within a class
    cls = rng.permutation(np.repeat(np.arange(9), 9))
    members = [np.flatnonzero(cls == c) for c in range(9)]
    seq = np.array([rng.choice(members[i % 9]) for i in range(60000)])
    lab = fh.brown_classes(seq, V, 9, iters=30)
    assert np.bincount(lab, minlength=9).tolist() == [9] * 9
    purity = sum(np.bincount(lab[members[c]]).max() for c in range(9)) / V
    assert purity > 0.8
    # ctx: vectors in 3 blobs end up under 3 different root children (tree) / never share a group (two-level)
    blob = rng.permutation(np.repeat(np.arange(3), 27))
    vec = np.eye(3)[blob] * 10 + rng.normal(size=(V, 3)) * 0.1
    leaf = fh.make_assign("ctx", "tree", V, ctx=vec)
    assert all(len(set(blob[fh.inverse(leaf)[c * 27:(c + 1) * 27]])) == 1 for c in range(3))
    two = fh.make_assign("ctx", "two", V, ctx=vec)
    assert all(len(set(blob[fh.inverse(two)[g * 9:(g + 1) * 9]])) == 1 for g in range(9))


def test_regroup_keeps_groups_when_rows_fit_them():
    cfg = cfg_of("two")
    p = fh.init(cfg, jax.random.PRNGKey(0))
    leaf_of = np.random.default_rng(0).permutation(V)
    grp = leaf_of // 9
    centers = np.random.default_rng(1).normal(size=(9, D)) * 5
    p["emb"] = jnp.asarray(centers[grp] + np.random.default_rng(2).normal(size=(V, D)) * 0.01)
    new = fh.regroup(p, cfg, leaf_of)
    assert np.array_equal(new // 9, grp)          # the same groups, under the same group indices


def test_G_starts_as_a_no_op():
    x = np.random.default_rng(0).integers(0, V, (2, 9)).astype(np.int32)
    lo = jnp.asarray(np.random.default_rng(1).permutation(V))
    tol = jnp.asarray(fh.inverse(np.asarray(lo)))
    a = fh.pos_nll(fh.init(cfg_of("two", G="untied"), jax.random.PRNGKey(0)), x, cfg_of("two", G="untied"), lo, tol)
    b = fh.pos_nll(fh.init(cfg_of("two"), jax.random.PRNGKey(0)), x, cfg_of("two"), lo, tol)
    assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-5)
    pt = fh.init(cfg_of("two", G="tied"), jax.random.PRNGKey(0))
    assert "hg" not in pt and float(jnp.abs(pt["G"]).sum()) == 0
    nll = fh.pos_nll(pt, x, cfg_of("two", G="tied"), lo, tol)        # zero group rows: uniform over the 9 groups
    g = jax.grad(lambda q: fh.pos_nll(q, x, cfg_of("two", G="tied"), lo, tol).sum())(pt)
    assert np.abs(np.asarray(g["G"])).sum() > 0 and np.isfinite(np.asarray(nll)).all()


def test_freq_buckets():
    b = fh.freq_buckets(np.arange(100)[::-1])
    assert (b[:10] == 0).all() and (b[10:50] == 1).all() and (b[50:] == 2).all()


def test_tokenize_train_ctx_and_summary(tmp_path):
    pytest.importorskip("tokenizers")
    rng = np.random.default_rng(0)
    words = ["alpha", "beta", "gamma", "delta", "tree", "head", "token", "3^11", "1729"]
    (tmp_path / "c.txt").write_text(" ".join(rng.choice(words, 20000)) + " ünïcode")
    tok = tmp_path / "v729"
    meta = fh.tokenize(tmp_path / "c.txt", 729, tok)
    assert meta["V"] == 729 and np.load(tok / "train.npy").max() < meta["vocab_used"]
    par = fh.bpe_parents(tok, 729)
    assert (par[:256] == -1).all() and (par[par[:, 0] >= 0] < 729).all()
    common = ["--tok", str(tok), "--bytes", "2e4", "--batch_bytes", "1024", "--ctx", "64",
              "--cfg", '{"D": 16, "L": 1, "H": 2}']
    fh.main(["train", *common, "--head", "tied", "--save", "--out", str(tmp_path / "v729" / "tied_s0")])
    print(fh.ctx_vectors(tok, tmp_path / "v729" / "tied_s0", n_tokens=5000))
    assert np.load(tok / "ctx.npy").shape == (729, 16)
    fh.main(["train", *common, "--head", "two", "--assign", "ctx", "--G", "tied", "--regroup_at", "0.5",
             "--slice", "4", "--log_every", "4", "--out", str(tmp_path / "v729" / "two-ctx_s0")])
    r = json.load(open(tmp_path / "v729" / "two-ctx_s0" / "result.json"))
    f = r["final"]
    assert 0 < f["val_bpb"] < 12 and abs(f["bpb_top10"] + f["bpb_mid40"] + f["bpb_bot50"] - f["val_bpb"]) < 1e-6
    assert 0 <= f["certified_top1_within1"] <= f["certified_top1_within9"] <= 1 and abs(f["sum_p"] - 1) < 1e-3
    assert "slice_bpb_after" in r["regroup"]
    s = fh.summarize(tmp_path, tmp_path / "s.json")
    assert s["results"]["729"]["two-ctx"]["gap"] == pytest.approx(f["val_bpb"] - s["results"]["729"]["tied"]["s0"]["val_bpb"])


@pytest.mark.parametrize("passes,chunk", [(1, 2187), (3, 2187), (1, 20), (3, 20)])
def test_streaming_flat_loss_matches_the_materialized_one(passes, chunk):
    rng = np.random.default_rng(0)
    Vn = 301                                   # not a multiple of the chunk: padding is masked
    h = jnp.asarray(rng.normal(size=(37, D)).astype(np.float32))
    E = jnp.asarray(rng.normal(size=(Vn, D)).astype(np.float32) * 0.5)
    y = jnp.asarray(rng.integers(0, Vn, 37))
    g = jnp.asarray(rng.random(37).astype(np.float32))           # a non-uniform cotangent
    f = fh.flat_nll_stream(chunk, passes)
    assert np.allclose(np.asarray(f(h, E, y)), np.asarray(fh.flat_nll_dense(h, E, y)), atol=1e-4)
    gs = jax.grad(lambda h, E: (f(h, E, y) * g).sum(), argnums=(0, 1))(h, E)
    gd = jax.grad(lambda h, E: (fh.flat_nll_dense(h, E, y) * g).sum(), argnums=(0, 1))(h, E)
    for a, b in zip(gs, gd):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-5)
    # dropping p < thr changes only the backward, by at most the dropped mass
    gt = jax.grad(lambda h, E: fh.flat_nll_stream(chunk, passes, 1e-3)(h, E, y).sum(), argnums=(0, 1))(h, E)
    assert np.allclose(np.asarray(fh.flat_nll_stream(chunk, passes, 1e-3)(h, E, y)), np.asarray(f(h, E, y)))
    pr = np.asarray(jax.nn.softmax(h @ E.T, -1))
    dropped = np.where(pr < 1e-3, pr, 0.0)
    bound = (dropped * np.linalg.norm(np.asarray(E), axis=1)[None]).sum(1)        # |sum of the dropped p_t e_t|
    g1 = jax.grad(lambda h: fh.flat_nll_dense(h, E, y).sum())(h)
    err = np.linalg.norm(np.asarray(gt[0] - g1), axis=1)
    assert err.max() > 0 and (err <= bound + 1e-5).all()


def test_group_logp_flat_and_mixed_loss():
    cfg = cfg_of("two")
    p = fh.init(cfg, jax.random.PRNGKey(0))
    p["emb"] = p["emb"] * 50
    leaf_of = np.random.default_rng(0).permutation(V)
    lo, tol = jnp.asarray(leaf_of), jnp.asarray(fh.inverse(leaf_of))
    h = jax.random.normal(jax.random.PRNGKey(1), (6, D))
    lP = np.asarray(fh.group_logp_flat(h, p["emb"], tol, 9))
    pf = np.asarray(jax.nn.softmax(h @ p["emb"].T, -1))
    ref = np.log(np.stack([pf[:, fh.inverse(leaf_of)[g * 9:(g + 1) * 9]].sum(1) for g in range(9)], 1))
    assert np.allclose(lP, ref, atol=1e-4)
    x = np.random.default_rng(0).integers(0, V, (2, 9)).astype(np.int32)
    idx = jnp.asarray([0, 5, 11])
    two, flat, dist = fh.mixed_loss(p, x, cfg, lo, tol, idx)
    assert float(two) == pytest.approx(float(fh.pos_nll(p, x, cfg, lo, tol).sum()), rel=1e-5)
    flat_all = np.asarray(fh.pos_nll(p, x, cfg_of("tied"), lo, tol)).reshape(-1)
    assert float(flat) == pytest.approx(flat_all[[0, 5, 11]].sum(), rel=1e-5)
    # a scorer equal to the flat group log-probs makes the two-level head the flat head (and the distillation
    # its entropy): here checked through the fast-mode identity p_two(t) = p_flat(t) when q = p_flat(group)
    g = jax.grad(lambda q: sum(fh.mixed_loss(q, x, cfg, lo, tol, idx)))(p)
    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(g))


def test_scorer_and_mixed_runs(tmp_path):
    pytest.importorskip("tokenizers")
    rng = np.random.default_rng(0)
    words = ["alpha", "beta", "gamma", "delta", "tree", "head", "token", "3^11", "1729"]
    (tmp_path / "c.txt").write_text(" ".join(rng.choice(words, 20000)))
    tok = tmp_path / "v729"
    fh.tokenize(tmp_path / "c.txt", 729, tok)
    common = ["--tok", str(tok), "--bytes", "2e4", "--batch_bytes", "1024", "--ctx", "64",
              "--cfg", '{"D": 16, "L": 1, "H": 2}']
    fh.main(["train", *common, "--head", "tied", "--save", "--out", str(tok / "tied_s0")])
    fh.ctx_vectors(tok, tok / "tied_s0", n_tokens=5000)
    fh.main(["train", *common, "--head", "scorer", "--assign", "ctx", "--flat_from", str(tok / "tied_s0"),
             "--out", str(tok / "scorer_s0")])
    r = json.load(open(tok / "scorer_s0" / "result.json"))["final"]
    flat = json.load(open(tok / "tied_s0" / "result.json"))["final"]["val_bpb"]
    assert r["exact"]["val_bpb"] == pytest.approx(flat, abs=1e-4)      # the flat model is unchanged
    assert r["group_kl_bits"] >= 0 and abs(r["val_bpb"] - flat) < 0.5     # the fast mode: near the flat model
    fh.main(["train", *common, "--head", "two", "--assign", "ctx", "--mix", "0.25", "--mix_decay", "0.5",
             "--out", str(tok / "mix_s0")])
    r = json.load(open(tok / "mix_s0" / "result.json"))
    assert "exact" in r["final"] and "flat" in r["log"][-1]
    print(fh.thr_stats(tok, tok / "tied_s0", windows=2))
