"""bytelevel/repr.py: RePR on byte patches. The teacher sees only visible earlier patches, R's slot state only
earlier ones, the student without features is exp.py's model. Needs jax and optax: skipped without them."""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("optax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from bytelevel import exp, repr as rp  # noqa: E402

CFG = dict(rp.SMALL, D=32, L=1, H=2, d=16, de=8, Ll=1, Hl=2, Dr=32, Lr=1, Hr=2, Do=8, variant="byte", V=0, T=32)


def data(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (2, 32)).astype(np.int32)


def test_teacher_conditions_only_on_visible_earlier_patches():
    m = rp.teacher_init(CFG, jax.random.PRNGKey(0))
    x, vis = data(), np.array([[1, 0, 1, 0, 1, 0, 1, 0]] * 2, bool)
    lp, _ = rp.teacher_logp(m, x, vis, CFG)
    y = x.copy()
    y[:, 4:8] = (y[:, 4:8] + 7) % 256  # patch 1: masked, so no later patch may depend on it
    y[:, 28:] = (y[:, 28:] + 7) % 256  # patch 7: the last, no earlier patch may depend on it
    lq, _ = rp.teacher_logp(m, y, vis, CFG)
    np.testing.assert_allclose(np.asarray(lp)[:, [0, 2, 3, 4, 5, 6]], np.asarray(lq)[:, [0, 2, 3, 4, 5, 6]], atol=1e-5)
    assert not np.allclose(np.asarray(lp)[:, 1], np.asarray(lq)[:, 1])  # its own likelihood changes
    z = x.copy()
    z[:, 8:12] = (z[:, 8:12] + 7) % 256  # patch 2: visible, so patch 3 must see it
    lz, _ = rp.teacher_logp(m, z, vis, CFG)
    assert not np.allclose(np.asarray(lp)[:, 3], np.asarray(lz)[:, 3])


def test_repr_slot_state_is_causal_and_pmi_zero_without_new_context():
    r = rp.rep_init(CFG, jax.random.PRNGKey(1))
    x = data()
    full = jnp.ones((2, 8), bool)
    c = rp.rep_ctx(r, x, full, CFG)
    y = x.copy()
    y[:, 20:] = 0
    np.testing.assert_allclose(np.asarray(c)[:, :6], np.asarray(rp.rep_ctx(r, y, full, CFG))[:, :6], atol=1e-5)
    m = rp.teacher_init(CFG, jax.random.PRNGKey(0))
    vb = np.array([[1, 1, 0, 0, 1, 0, 0, 1]] * 2, bool)
    np.testing.assert_allclose(np.asarray(rp.pmi_target(m, x, vb, vb, CFG)), 0, atol=1e-5)  # A inside B: no info


def test_student_without_features_is_the_exp_model():
    for v in ("byte", "tritlin"):
        cfg = dict(CFG, variant=v, zin_trit=False)
        p = rp.student_init(cfg, jax.random.PRNGKey(2))
        x = data(3)
        nll, aux = rp.student_loss(p, x, cfg)
        np.testing.assert_allclose(float(nll), float(exp.nll_fn(p, x, cfg)), rtol=1e-5)
        assert aux == 0.0


def test_student_with_code_input_and_latent_target_has_finite_grads():
    cfg = dict(CFG, zin_trit=True)
    p = rp.student_init(cfg, jax.random.PRNGKey(4), dz_in=8, dz_out=8)
    x = data(5)
    zi = jnp.sign(jax.random.normal(jax.random.PRNGKey(6), (2, 8, 8)))
    zt = jax.random.normal(jax.random.PRNGKey(7), (2, 8, 8))
    g = jax.grad(lambda q: sum(rp.student_loss(q, x, cfg, zi, zt)))(p)
    assert all(np.isfinite(np.asarray(t)).all() for t in jax.tree_util.tree_leaves(g))


def test_round2_feature_pmi_is_a_weighted_squared_error_difference():
    m = rp.feature_init(rp.teacher_init(CFG, jax.random.PRNGKey(0)), CFG, jax.random.PRNGKey(8))
    m = dict(m, flogv=jnp.linspace(-1, 1, CFG["Do"]))
    x = data()
    f = jax.random.normal(jax.random.PRNGKey(9), (2, 8, CFG["Do"]))
    va = np.array([[1, 0, 1, 0, 1, 0, 1, 0]] * 2, bool)
    vb = np.array([[0, 1, 0, 0, 0, 1, 0, 0]] * 2, bool)
    logp = lambda m_, x_, v: rp.feature_logp(m_, x_, v, f, CFG)
    pmi = rp.pmi_target(m, x, va, vb, CFG, logp)
    mu = lambda v: rp.teacher_global(m, x, v, CFG) @ m["fhead"].T + m["fb"]
    w = jnp.exp(-m["flogv"])
    ref = 0.5 * jnp.sum(w * ((f - mu(vb)) ** 2 - (f - mu(va | vb)) ** 2), -1)
    np.testing.assert_allclose(np.asarray(pmi), np.asarray(ref), rtol=1e-4, atol=1e-4)
