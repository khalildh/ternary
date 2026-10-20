"""bytelevel/exp.py: the 6-trit byte code and a forward/backward pass of every byte variant.

Needs jax and optax (not project dependencies): skipped without them."""

import math

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("optax")

import jax  # noqa: E402

from bytelevel import exp  # noqa: E402


def test_trit_code_is_balanced_ternary_of_byte_minus_128():
    for b in range(256):
        t = exp.trit_code(b)
        assert len(t) == 6 and set(t) <= {-1, 0, 1}
        assert sum(d * 3 ** (5 - i) for i, d in enumerate(t)) == b - 128
    assert len({tuple(c) for c in exp.CODES[:256]}) == 256


@pytest.mark.parametrize("variant", ["byte", "trit", "tritin", "tritlin", "trit2"])
def test_byte_variants_loss_and_grad(variant):
    cfg = dict(variant=variant, D=32, L=1, H=2, V=0, P=4, d=16, de=8, Ll=1, Hl=2, T=32)
    p = exp.init(cfg, jax.random.PRNGKey(0))
    x = np.random.default_rng(0).integers(0, 256, (2, 32)).astype(np.int32)
    loss, g = jax.value_and_grad(lambda q: exp.nll_fn(q, x, cfg))(p)
    bpb = float(loss) / math.log(2) / x.size
    # untrained: close to uniform over 256 bytes (8 bits); a trit head starts near 6*log2(3)
    assert 7.0 < bpb < 10.0
    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(g))


def test_golay_code_and_code_heads():
    G = exp.golay_codewords()
    d = (G[:, None, :] != G[None, :, :]).sum(-1)
    np.fill_diagonal(d, 99)
    assert len(G) == 729 and d.min() == 5      # the ternary Golay [11,6,5] code
    for head, rank in (("golay:2", 45), ("rand:12", 25)):
        C, oh = exp.make_code(head, 300)
        assert len({tuple(c) for c in C}) == 300 and np.linalg.matrix_rank(oh) == rank


@pytest.mark.parametrize("head", ["tied", "golay:2", "rand:12", "lowrank:8", "ternlr:8", "golaylearn:2"])
def test_tok_heads_loss_and_grad(head):
    import jax.numpy as jnp
    cfg = dict(variant="tok", D=32, L=1, H=2, V=300, T=16, head=head)
    if head.split(":")[0] in ("golay", "rand"):
        exp.CODE[head] = jnp.asarray(exp.make_code(head, 300)[1])
    exp.CODE["golay_oh"] = jnp.asarray(exp.golay_onehot())
    p = exp.init(cfg, jax.random.PRNGKey(0))
    x = np.random.default_rng(0).integers(0, 300, (2, 17)).astype(np.int32)
    loss, g = jax.value_and_grad(lambda q: exp.nll_fn(q, x, cfg))(p)
    nats = float(loss) / x[:, 1:].size
    assert abs(nats - math.log(300)) < 1.0      # untrained: near uniform over the vocabulary
    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(g))


def test_golay_snap_keeps_codewords():
    import jax.numpy as jnp
    exp.CODE["golay_oh"] = jnp.asarray(exp.golay_onehot())
    C, oh = exp.make_code("golay:2", 50)
    snapped, idx = exp.golay_snap(jnp.asarray(oh) * 0.1 + 0.01)   # a code's own one-hots snap to themselves
    assert np.array_equal(np.asarray(snapped), oh)
    G = exp.golay_codewords()
    assert np.array_equal(G[np.asarray(idx)].reshape(50, 22), C)


@pytest.mark.parametrize("emb", ["golay:2", "rand:12"])
def test_tok_code_embedding(emb):
    import jax.numpy as jnp
    cfg = dict(variant="tok", D=32, L=1, H=2, V=300, T=16, head="full", emb=emb)
    exp.CODE["emb:" + emb] = jnp.asarray(exp.make_code(emb, 300, seed=4321)[1])
    p = exp.init(cfg, jax.random.PRNGKey(0))
    assert "emb" not in p and p["ew"].shape == (exp.head_dim(emb), 32)
    x = np.random.default_rng(0).integers(0, 300, (2, 17)).astype(np.int32)
    loss, g = jax.value_and_grad(lambda q: exp.nll_fn(q, x, cfg))(p)
    assert abs(float(loss) / x[:, 1:].size - math.log(300)) < 1.0
    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(g))


def test_golay1to1_head_and_reassignment():
    import jax.numpy as jnp
    V, M = 300, 2
    cfg = dict(variant="tok", D=32, L=1, H=2, V=V, T=16, head="golay1to1:2")
    exp.CODE["golay_oh"] = jnp.asarray(exp.golay_onehot())
    p = exp.init(cfg, jax.random.PRNGKey(0))
    assign0 = exp.golay_assignment(M, V, np.random.default_rng(1234))
    assert assign0.shape == (V, M) and len({tuple(r) for r in assign0}) == V
    # the same assignment golay:M fixes, so the run starts where golay:M started
    assert np.array_equal(np.asarray(exp.golay_snap(jnp.asarray(exp.make_code("golay:2", V)[1]))[1]), assign0)
    x = np.random.default_rng(0).integers(0, V, (2, 17)).astype(np.int32)
    aux = dict(assign=jnp.asarray(assign0))
    loss, g = jax.value_and_grad(lambda q: exp.nll_fn(q, x, cfg, aux))(p)
    assert abs(float(loss) / x[:, 1:].size - math.log(V)) < 1.0
    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(g))
    assert np.abs(np.asarray(g["hq"])).sum() > 0        # gradients reach the latent straight through
    # the table's code is golay:2's code at the start
    oh = exp.make_code("golay:2", V)[1]
    assert np.array_equal(np.asarray(exp.CODE["golay_oh"][aux["assign"]]).reshape(V, -1), oh)
    # a greedy reassignment from random latents keeps the table a bijection ...
    rng = np.random.default_rng(1)
    hq = rng.normal(size=(V, 33 * M)).astype(np.float32)
    freq = rng.integers(1, 1000, V)
    new, fallbacks = exp.golay_reassign(hq, assign0, freq, k=8)
    assert new.shape == (V, M) and len({tuple(r) for r in new}) == V and fallbacks == 0
    # ... and the most frequent token gets its best-scoring tuple
    best = np.argmax(hq.reshape(V, M, 33) @ exp.golay_onehot().T, -1)
    assert np.array_equal(new[np.argmax(freq)], best[np.argmax(freq)])
    # with every latent identical all tokens want the same tuple: still a bijection, later tokens fall back
    new2, fallbacks2 = exp.golay_reassign(np.tile(hq[:1], (V, 1)), assign0, freq, k=2)
    assert len({tuple(r) for r in new2}) == V and fallbacks2 == V - 4
def test_ternlf_head_latent_free_update():
    """ternlf: int8 trits plus a float scale; the latent-free rule keeps the trits in {-1, 0, 1}, moves them
    where the gradient pressure is large, leaves them where it is zero, and `frac` quantizes the accumulator."""
    import jax.numpy as jnp
    import optax
    cfg = dict(variant="tok", D=32, L=1, H=2, V=300, T=16, head="ternlf:8", lf=dict(exp.LF_DEFAULTS, frac=None))
    p = exp.init(cfg, jax.random.PRNGKey(0))
    assert p["ha"].dtype == jnp.int8 and p["hs"].shape == (1,) and set(np.unique(np.asarray(p["ha"]))) <= {-1, 0, 1}
    x = np.random.default_rng(0).integers(0, 300, (2, 17)).astype(np.int32)
    loss, g, gt = exp.lf_loss_and_grads(p, x, cfg)
    gha = gt["ha"]
    assert abs(float(loss) / x[:, 1:].size - math.log(300)) < 1.0 and "ha" not in g and gha.shape == p["ha"].shape
    assert np.isfinite(np.asarray(gha)).all() and np.abs(np.asarray(gha)).max() > 0
    # a full step: AdamW on the floats, the rule on the trits (the scale moved, the trits stay trits)
    opt = exp.make_opt(optax.constant_schedule(1e-3), p)
    st = opt.init({k: v for k, v in p.items() if k != "ha"})
    step = exp.make_step(cfg, opt)
    p2, st, lf, l = step(p, st, {"ha": exp.lf_init(p["ha"])}, x, 1e-2, jax.random.PRNGKey(1))
    assert p2["ha"].dtype == jnp.int8 and set(np.unique(np.asarray(p2["ha"]))) <= {-1, 0, 1}
    assert float(p2["hs"][0]) != float(p["hs"][0]) and int(lf["ha"]["t"]) == 1 and float(lf["ha"]["g2"]) > 0
    # a large pressure (gamma = 1: a = the normalized gradient) moves many trits, against the gradient's sign
    t3, lf3 = exp.lf_update(p["ha"], exp.lf_init(p["ha"]), gha, 1.0)
    t3, h0 = np.asarray(t3), np.asarray(p["ha"])
    moved = t3 != h0
    assert set(np.unique(t3)) <= {-1, 0, 1} and moved.sum() > 100
    gs = np.sign(np.asarray(gha))
    assert np.all((t3 - h0)[moved] == -gs[moved]) and np.all(np.asarray(lf3["a"])[moved] == 0)
    a3 = np.asarray(lf3["a"])  # unmoved: pressure below tau, or a trit already at the clip the pressure pushes to
    assert np.all(((np.abs(a3) <= 0.05 + 1e-6) | (h0 == -gs))[~moved])
    # no gradient: nothing moves
    t4, _ = exp.lf_update(p["ha"], exp.lf_init(p["ha"]), jnp.zeros_like(gha), 1.0)
    assert np.array_equal(np.asarray(t4), h0)
    # frac = 2: the accumulator lives on the grid tau / 2 / 4 within -4..4 levels
    t5, lf5 = exp.lf_update(p["ha"], exp.lf_init(p["ha"]), gha, 1e-2, frac=2, key=jax.random.PRNGKey(2))
    q = 0.05 / 2 / 4
    lv = np.asarray(lf5["a"]) / q
    assert np.allclose(lv, np.round(lv), atol=1e-4) and np.abs(lv).max() <= 16 and set(np.unique(np.asarray(t5))) <= {-1, 0, 1}


def test_ternlf_embedding_latent_free():
    """--emb ternlf:R: an int8 trit code at the input, stepped by the same rule as the head's."""
    import jax.numpy as jnp
    import optax
    cfg = dict(variant="tok", D=32, L=1, H=2, V=300, T=16, head="full", emb="ternlf:8", lf=dict(exp.LF_DEFAULTS, frac=None))
    p = exp.init(cfg, jax.random.PRNGKey(0))
    assert exp.trit_keys(p) == ("ea",) and p["ea"].dtype == jnp.int8 and p["ea"].shape == (300, 8) and p["ew"].shape == (8, 32)
    x = np.random.default_rng(0).integers(0, 300, (2, 17)).astype(np.int32)
    loss, g, gt = exp.lf_loss_and_grads(p, x, cfg)
    assert abs(float(loss) / x[:, 1:].size - math.log(300)) < 1.0 and set(gt) == {"ea"} and "ea" not in g
    opt = exp.make_opt(optax.constant_schedule(1e-3), p)
    st = opt.init({k: v for k, v in p.items() if k != "ea"})
    step = exp.make_step(cfg, opt)
    p2, st, lf, l = step(p, st, {"ea": exp.lf_init(p["ea"])}, x, 1.0, jax.random.PRNGKey(1))
    e2 = np.asarray(p2["ea"])
    assert p2["ea"].dtype == jnp.int8 and set(np.unique(e2)) <= {-1, 0, 1} and (e2 != np.asarray(p["ea"])).sum() > 50
    assert float(p2["es"][0]) != float(p["es"][0]) and np.isfinite(np.asarray(p2["ew"])).all()
