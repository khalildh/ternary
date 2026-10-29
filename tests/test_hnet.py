"""bytelevel/hnet.py: every chunking mode is causal (a byte's prediction never sees later bytes or boundaries),
its loss and gradients are finite, and the learned router gets a gradient.

Needs jax and optax (not project dependencies): skipped without them."""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("optax")

import jax  # noqa: E402

from bytelevel import hnet  # noqa: E402

T = 64


def setup(mode):
    cfg = dict(mode=mode, D=32, L=2, H=2, d=32, Le=1, Ld=1, Hl=2, Di=32, Li=2, Hi=2, N=4, T=T, M=24, alpha=0.03)
    p = hnet.init(cfg, jax.random.PRNGKey(0))
    if mode == "learned":  # a random router: nontrivial boundaries, some windows overflowing the M slots
        p["wq"] = jax.random.normal(jax.random.PRNGKey(1), (32, 32))
        p["wk"] = jax.random.normal(jax.random.PRNGKey(2), (32, 32))
    return cfg, p


@pytest.mark.parametrize("mode", ["iso", "fixed", "learned", "entropy", "frozen"])
def test_causal(mode):
    cfg, p = setup(mode)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (2, T + 1)).astype(np.int32)
    bnd = (rng.random((2, T)) < 0.3).astype(np.uint8)
    l0, _ = hnet.forward(p, x, cfg, bnd)
    for j in (5, 20, 40, 63):
        x2, b2 = x.copy(), bnd.copy()
        x2[:, j + 1:] = rng.integers(0, 256, (2, T - j))
        b2[:, j + 1:] = rng.random((2, T - j - 1)) < 0.3
        l1, _ = hnet.forward(p, x2, cfg, b2)
        np.testing.assert_array_equal(np.asarray(l0)[:, :j], np.asarray(l1)[:, :j])  # predictions of bytes 1..j
        assert not np.array_equal(np.asarray(l0), np.asarray(l1))


@pytest.mark.parametrize("mode", ["iso", "fixed", "learned", "entropy"])
def test_loss_and_grad(mode):
    cfg, p = setup(mode)
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, (2, T + 1)).astype(np.int32)
    bnd = (rng.random((2, T)) < 0.25).astype(np.uint8)

    def loss(q):
        l, s = hnet.nll(q, x, cfg, bnd)
        return l + (s["ratio_loss"] * x.size if "ratio_loss" in s else 0.0)

    v, g = jax.value_and_grad(loss)(p)
    assert np.isfinite(float(v))
    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(g))
    if mode == "learned":
        assert float(np.abs(np.asarray(g["wq"])).sum()) > 0


@pytest.mark.parametrize("mode", ["iso", "learned"])
def test_boundary_scores_cover_every_byte(mode):
    cfg, p = setup(mode)
    units = np.random.default_rng(2).integers(0, 256, 300).astype(np.int32)
    s = hnet.boundary_scores(p, cfg, units, ctx=16)
    assert s[0] == (np.inf if mode == "iso" else 1.0) and np.isfinite(s[1:]).all()  # byte 0 always starts a chunk
    first = np.asarray(hnet.boundary_scores(p, cfg, units[:T], ctx=16))
    np.testing.assert_allclose(s[:T], first, rtol=1e-5)  # the first window's bytes come from that window
