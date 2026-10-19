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
