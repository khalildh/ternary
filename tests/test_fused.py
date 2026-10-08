"""Fused (trit update inside the backward pass) vs unfused (phase2/train.py) Phase 2 steps."""

import mlx.core as mx
import numpy as np
import pytest

from phase0 import optim
from phase0.model import PRESETS, ModelConfig
from phase2.fused import make_model, setup


def run(cfg, fused, acc="fp32", steps=4, compile=True, batch=(4, 64)):
    model = make_model(cfg, seed=0)
    step, state, lf, _ = setup(model, acc=acc, gamma=lambda s: mx.array(0.05),  # large: many trits move
                               lr=optim.cosine(1.5e-3, 100, 2), fused=fused, compile=compile)
    mx.random.seed(1)
    rng = np.random.default_rng(0)
    t = mx.zeros(())
    losses = []
    for _ in range(steps):
        x = mx.array(rng.integers(0, cfg.vocab_size, batch))
        t = t + 1
        loss = step(x, x, t)
        mx.eval(loss, state)
        losses.append(loss.item())
    return dict(model.ternary_weights()), dict(lf.acc), dict(lf.g2), losses


def smoke():
    return ModelConfig(**PRESETS["smoke"], vocab_size=1024, ternary=True, latent_free=True)


@pytest.mark.parametrize("compile", [True, False])
def test_fused_matches_unfused_fp32(compile):
    """No stochastic rounding: fused and unfused must agree (exactly when compiled)."""
    cfg = smoke()
    t0 = make_model(cfg).ternary_weights()
    ta, aa, ga, la = run(cfg, fused=False, compile=compile)
    tb, ab, gb, lb = run(cfg, fused=True, compile=compile)
    n = sum(v.size for v in ta.values())
    moved = sum((ta[k] != t0[k]).sum().item() for k in ta)
    trit_diff = sum((ta[k] != tb[k]).sum().item() for k in ta)
    acc_diff = sum((mx.abs(aa[k] - ab[k]) > 1e-6).sum().item() for k in aa)
    print(f"compile={compile}: {moved}/{n} trits moved, {trit_diff} trits differ, {acc_diff} accumulators differ")
    assert moved > 0.05 * n
    if compile:
        assert trit_diff == 0 and acc_diff == 0 and la == lb
        assert all((ga[k] == gb[k]).item() for k in ga)
    else:  # float-order noise only (hand-written vjp vs mx.vjp)
        assert trit_diff <= 1e-4 * n and acc_diff <= 1e-4 * n
        assert np.allclose(la, lb, rtol=1e-4)


def test_fused_int8_runs_and_trains_like_unfused():
    """Stochastic rounding draws differ in order, so only statistics can be compared."""
    cfg = smoke()
    _, _, _, la = run(cfg, fused=False, acc="int8", steps=6)
    tb, ab, _, lb = run(cfg, fused=True, acc="int8", steps=6)
    assert all(a.dtype == mx.int8 for a in ab.values()) and all(t.dtype == mx.int8 for t in tb.values())
    assert abs(la[-1] - lb[-1]) < 0.05 and lb[-1] < lb[0]


def test_fused_needs_less_transient_memory():
    """Weight-dominated model (tiny batch), memory limit set so MLX frees as it goes."""
    cfg = ModelConfig(dim=512, n_layers=4, n_heads=8, ffn_dim=1344, vocab_size=1024, ternary=True, latent_free=True)
    out = {}
    for fused in (False, True):
        model = make_model(cfg)
        step, state, _, _ = setup(model, acc="int8", gamma=lambda s: mx.array(0.01), lr=lambda s: mx.array(1e-3),
                                  fused=fused)
        mx.eval(state)
        old = mx.set_memory_limit(mx.get_active_memory() + (16 << 20))
        try:
            x = mx.array(np.random.default_rng(0).integers(0, 1024, (1, 32)))
            t = mx.zeros(())
            for _ in range(2):
                base = mx.get_active_memory()
                mx.reset_peak_memory()
                t = t + 1
                mx.eval(step(x, x, t), state)
            out[fused] = mx.get_peak_memory() - base
        finally:
            mx.set_memory_limit(old)
        del model, step, state
    print({k: v / 1e6 for k, v in out.items()})
    assert out[True] < out[False] / 2
