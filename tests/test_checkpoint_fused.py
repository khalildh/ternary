"""Per-block activation checkpointing must not change the fused latent-free step."""

import mlx.core as mx
import numpy as np

from phase0 import optim
from phase0.model import PRESETS, ModelConfig
from phase2.checkpoint_fused import checkpoint_blocks
from phase2.fused import make_model, setup


def run(ckpt, steps=4):
    cfg = ModelConfig(**PRESETS["smoke"], vocab_size=1024, ternary=True, latent_free=True)
    model = make_model(cfg, seed=0)
    step, state, lf, _ = setup(model, acc="fp32", gamma=lambda s: mx.array(0.05), lr=optim.cosine(1.5e-3, 100, 2))
    if ckpt:
        checkpoint_blocks(model)
    rng = np.random.default_rng(0)
    t, losses = mx.zeros(()), []
    for _ in range(steps):
        x = mx.array(rng.integers(0, cfg.vocab_size, (4, 64)))
        t = t + 1
        loss = step(x, x, t)
        mx.eval(loss, state)
        losses.append(loss.item())
    return dict(model.ternary_weights()), dict(lf.acc), losses, make_model(cfg, seed=0).ternary_weights()


def test_checkpointed_fused_matches_fused():
    ta, aa, la, t0 = run(False)
    tb, ab, lb, _ = run(True)
    n = sum(v.size for v in ta.values())
    moved = sum((ta[k] != t0[k]).sum().item() for k in ta)
    assert moved > 0.05 * n  # the update really ran (inside the recomputed backward)
    trit_diff = sum((ta[k] != tb[k]).sum().item() for k in ta)
    acc_diff = sum((mx.abs(aa[k] - ab[k]) > 1e-6).sum().item() for k in aa)
    assert trit_diff <= 1e-4 * n and acc_diff <= 1e-4 * n
    assert np.allclose(la, lb, rtol=1e-4)
