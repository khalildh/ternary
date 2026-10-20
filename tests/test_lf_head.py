"""The latent-free trit head and embedding (phase0/lf_head_ref.py, the numpy reference) against both ports:
bytelevel/exp.py's JAX `lf_update` (runs where jax is installed) and phase0/model.py's `LFHead` /
`TritEmbedding` with phase0/optim.py's `LatentFree` (needs MLX: skipped on Linux wheels without libmlx)."""

import numpy as np
import pytest

from phase0 import lf_head_ref as ref


def _rand_trits(rng, shape):
    return rng.integers(-1, 2, shape).astype(np.float32)


# ---------------------------------------------------------------- the reference itself


def test_quantize_activations_is_int8_absmax():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 16)).astype(np.float32)
    q = ref.quantize_activations(x)
    s = 127.0 / np.abs(x).max(-1, keepdims=True)
    assert np.allclose(q * s, np.round(q * s), atol=1e-3)         # integer levels
    assert np.all(np.abs(q * s) <= 127.5) and np.allclose(q, x, atol=0.6 / s.min())


def test_head_forward_shapes_and_zero_rows():
    rng = np.random.default_rng(1)
    D, R, V = 8, 6, 10
    h, W = rng.standard_normal((2, 3, D)), rng.standard_normal((R, D))
    A, s = ref.ternary_codes(rng.standard_normal((V, R)))
    A[4] = 0
    logits = ref.lf_head_forward(h, W, A, s)
    assert logits.shape == (2, 3, V) and np.all(logits[..., 4] == 0)
    # a token's logit is the quantized z dotted with scale * trits
    z = ref.quantize_activations(h @ W.T)
    assert np.allclose(logits[1, 2, 7], s[0] * (z[1, 2] * A[7]).sum(), rtol=1e-5)


def test_step_moves_against_accumulated_pressure_and_resets():
    rng = np.random.default_rng(2)
    trits = _rand_trits(rng, (5, 7))
    st = ref.lf_init(trits)
    g = np.ones_like(trits)      # constant positive gradient: every trit eventually steps down (to -1) and stays
    for _ in range(30):
        trits, st = ref.lf_step(trits, st, g, gamma=0.1)
    assert np.all(trits == -1)
    assert st["t"] == 30 and np.all(st["a"] > 0.05)    # clipped at -1: the pressure stays (no move, no reset)
    # one step from zero state with gamma 1 and a huge |g_n| (> tau) flips every nonzero-grad trit by one notch
    trits = _rand_trits(rng, (4, 4))
    g = np.where(rng.random((4, 4)) < 0.5, 1.0, -1.0).astype(np.float32)
    new, st = ref.lf_step(trits, ref.lf_init(trits), g, gamma=1.0)
    assert np.all(new == np.clip(trits - np.sign(g), -1, 1))
    assert np.all(st["a"][new != trits] == 0)
    with pytest.raises(ValueError):
        ref.lf_step(trits, ref.lf_init(trits), g, frac=6)


def test_frac_accumulator_is_quantized_and_clipped():
    rng = np.random.default_rng(3)
    trits = np.zeros((6, 6), np.float32)
    g = rng.standard_normal((6, 6)).astype(np.float32) * 0.01
    u = rng.random((6, 6)).astype(np.float32)
    for F in (0, 5):
        _, st = ref.lf_step(trits, ref.lf_init(trits), g, gamma=0.3, frac=F, u=u)
        q = 0.05 / 2 / (1 << F)
        lvl = st["a"] / q
        assert np.allclose(lvl, np.round(lvl), atol=1e-4) and np.all(lvl >= -(4 << F)) and np.all(lvl <= min(4 << F, 127))


# ---------------------------------------------------------------- vs bytelevel/exp.py (JAX)


@pytest.mark.parametrize("frac", [None, 0, 5])
def test_numpy_step_matches_jax_lf_update(frac, monkeypatch):
    jax = pytest.importorskip("jax")
    pytest.importorskip("optax")
    import jax.numpy as jnp
    from bytelevel import exp

    rng = np.random.default_rng(4)
    V, R = 40, 12
    trits = _rand_trits(rng, (V, R))
    lf = exp.lf_init(jnp.asarray(trits, jnp.int8))
    st = ref.lf_init(trits)
    gamma, tau, beta = exp.LF_DEFAULTS["gamma"], exp.LF_DEFAULTS["tau"], exp.LF_DEFAULTS["beta"]
    key = jax.random.PRNGKey(0)
    for step in range(6):
        g = (rng.standard_normal((V, R)) * (10 ** rng.uniform(-3, 1))).astype(np.float32)
        gm = 30 * gamma * (1 if step < 3 else 0.5)   # a scheduled gamma, large enough that trits move and reset
        u = rng.random((V, R)).astype(np.float32)
        monkeypatch.setattr(jax.random, "uniform", lambda key, shape, _u=u: jnp.asarray(_u))
        jt, lf = exp.lf_update(jnp.asarray(trits, jnp.int8), lf, jnp.asarray(g), gm, tau, beta, frac, key)
        nt, st = ref.lf_step(trits, st, g, gamma=gm, tau=tau, beta=beta, frac=frac, u=u)
        assert np.array_equal(np.asarray(jt, np.float32), nt), step
        assert np.allclose(np.asarray(lf["a"]), st["a"], atol=1e-6, rtol=1e-5), step
        assert abs(float(lf["g2"]) - float(st["g2"])) <= 1e-6 * max(1.0, float(st["g2"]))
        assert int(lf["t"]) == st["t"]
        trits = nt
    assert np.any(trits != _rand_trits(np.random.default_rng(4), (V, R)))   # something moved


def test_numpy_head_matches_jax_head_logits():
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    import jax.numpy as jnp
    from bytelevel import exp

    rng = np.random.default_rng(5)
    D, R, V = 16, 8, 20
    h = rng.standard_normal((2, 5, D)).astype(np.float32)
    W = rng.standard_normal((R, D)).astype(np.float32)
    A, s = ref.ternary_codes(rng.standard_normal((V, R)))
    p = dict(hw=jnp.asarray(W), ha=jnp.asarray(A, jnp.int8), hs=jnp.asarray(s))
    want = np.asarray(exp.head_logits(p, jnp.asarray(h), dict(head=f"ternlf:{R}")))
    z = h @ W.T
    assert np.allclose(want, z @ (A * s).T, atol=1e-4)                       # exp.py: no activation quantization
    got = ref.lf_head_forward(h, W, A, s)
    assert np.allclose(got, ref.quantize_activations(z) @ (A * s).T, atol=1e-4)
    assert np.abs(want - got).max() < 0.05 * np.abs(want).max()             # the int8 quantization of z is the only gap


# ---------------------------------------------------------------- vs phase0/model.py + optim.py (MLX)


def _mlx():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)   # Linux wheels without libmlx
    return mx


def test_mlx_lf_head_forward_matches_reference():
    mx = _mlx()
    from phase0.model import LFHead

    mx.random.seed(0)
    D, R, V = 32, 16, 50
    head = LFHead(D, R, V, mx.float32)
    mx.eval(head.parameters())
    h = mx.random.normal((2, 7, D))
    got = np.asarray(head(h))
    W = np.asarray(head.proj.weight)
    A, s = np.asarray(head.codes.weight), np.asarray(head.codes.scale)
    assert set(np.unique(A)) <= {-1.0, 0.0, 1.0} and A.shape == (V, R) and s.shape == (1,)
    want = ref.lf_head_forward(np.asarray(h), W, A, s)
    assert np.allclose(got, want, atol=1e-4, rtol=1e-4)


def test_mlx_latentfree_step_matches_reference():
    mx = _mlx()
    from phase0 import optim

    rng = np.random.default_rng(6)
    V, R = 30, 10
    trits = _rand_trits(rng, (V, R))
    opt = optim.LatentFree(gamma=1e-2, tau=0.05, beta=0.99)
    params = {"weight": mx.array(trits)}
    opt.init(params)
    st = ref.lf_init(trits)
    for step in range(5):
        g = (rng.standard_normal((V, R)) * (10 ** rng.uniform(-3, 1))).astype(np.float32)
        params = opt.apply_gradients({"weight": mx.array(g)}, params)
        mx.eval(params, opt.state)
        nt, st = ref.lf_step(trits, st, g, gamma=1e-2)
        assert np.array_equal(np.asarray(params["weight"]), nt), step
        assert np.allclose(np.asarray(opt.state["weight"]["a"]), st["a"], atol=1e-6, rtol=1e-5), step
        assert abs(opt.state["weight"]["g2"].item() - float(st["g2"])) <= 1e-6 * max(1.0, float(st["g2"]))
        trits = nt


def test_mlx_trit_embedding_matches_reference():
    mx = _mlx()
    from phase0.model import TritEmbedding

    mx.random.seed(1)
    V, R, D = 40, 12, 24
    emb = TritEmbedding(V, R, D)
    mx.eval(emb.parameters())
    toks = mx.array(np.random.default_rng(0).integers(0, V, (2, 9)))
    A, s, P = np.asarray(emb.weight), np.asarray(emb.scale), np.asarray(emb.proj)
    assert set(np.unique(A)) <= {-1.0, 0.0, 1.0} and emb.ternary == "latent_free"
    want = (A[np.asarray(toks)] * s[0]) @ P
    assert np.allclose(np.asarray(emb(toks)), want, atol=1e-5)


@pytest.mark.parametrize("head,emb", [("untied", "table"), ("lf:32", "lf:32"), ("lf:32", "table")])
def test_mlx_transformer_heads_smoke(head, emb):
    mx = _mlx()
    import mlx.nn as nn
    from phase0 import train
    from phase0.model import PRESETS, LFHead, ModelConfig, Transformer, TritEmbedding, loss_fn

    cfg = ModelConfig(**PRESETS["smoke"], vocab_size=256, ternary=True, latent_free=True,
                      compute_dtype="float32", head=head, emb=emb)
    mx.random.seed(0)
    model = Transformer(cfg)
    mx.eval(model.parameters())
    x = mx.array(np.random.default_rng(0).integers(0, 256, (2, 16)))
    logits = model(x)
    assert logits.shape == (2, 16, 256) and logits.dtype == mx.float32
    counts = model.embed_head_params()
    assert counts["head"] == head and counts["emb"] == emb and counts["head_params"] > 0
    if head.startswith("lf:"):
        assert isinstance(model.head, LFHead) and counts["head_trits"] == 256 * 32
        assert "head.codes.weight" in train.latent_free_paths(model)
    if emb.startswith("lf:"):
        assert isinstance(model.embed, TritEmbedding) and counts["emb_trits"] == 256 * 32
        assert "embed.weight" in train.latent_free_paths(model)
    # one optimizer step: the trits stay trits, the floats move
    spec = dict(train.RUNS["ternary-latentfree"])
    opt = train.make_optimizer(spec, 10, 1, model)
    opt.init(model.trainable_parameters())
    loss, grads = nn.value_and_grad(model, loss_fn)(model, x, x)
    opt.update(model, grads)
    mx.eval(model.parameters(), opt.state)
    for k, w in model.ternary_weights().items():
        assert set(np.unique(np.asarray(w))) <= {-1.0, 0.0, 1.0}, k
    assert np.isfinite(model(x).sum().item())


def test_mlx_tied_head_rejects_lf_embedding():
    _mlx()
    from phase0.model import PRESETS, ModelConfig, Transformer

    with pytest.raises(ValueError):
        Transformer(ModelConfig(**PRESETS["smoke"], vocab_size=64, emb="lf:8"))
    with pytest.raises(ValueError):
        Transformer(ModelConfig(**PRESETS["smoke"], vocab_size=64, head="lowrank:8"))
