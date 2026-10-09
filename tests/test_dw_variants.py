"""Cheaper-dW variants of the fused Phase 2 step (phase2/fused.py, docs/dw_variants.md)."""

import mlx.core as mx

from phase0.model import PRESETS, ModelConfig
from tests.test_fused import run


def smoke():
    return ModelConfig(**PRESETS["smoke"], vocab_size=1024, ternary=True, latent_free=True)


def test_dw_variant_defaults_are_the_baseline():
    """dw_frac=1, dw_tern=none, dw_every=1 given explicitly reproduce the default step bit for bit."""
    cfg = smoke()
    ta, aa, ga, la = run(cfg, fused=True, acc="trit2")
    tb, ab, gb, lb = run(cfg, fused=True, acc="trit2", dw_frac=1.0, dw_tern="none", dw_every=1)
    assert la == lb
    assert all(mx.array_equal(ta[k], tb[k]).item() for k in ta)
    assert all(mx.array_equal(aa[k], ab[k]).item() for k in aa)


def test_dw_every_skips_layers_and_variants_train():
    cfg = smoke()
    t0 = {k: v for k, v in run(cfg, fused=True, steps=0)[0].items()}
    t1, a1, g1, _ = run(cfg, fused=True, steps=1, dw_every=2)
    names = sorted(t1)
    for i, k in enumerate(names):  # step t=1: layer i updates iff (1 + i) % 2 == 0
        moved = (t1[k] != t0[k]).sum().item()
        assert (moved > 0) == ((1 + i) % 2 == 0), (k, moved)
    for kw in (dict(dw_frac=0.25), dict(dw_tern="thresh"), dict(dw_tern="stoch"), dict(dw_frac=0.5, dw_tern="thresh")):
        t, _, _, losses = run(cfg, fused=True, steps=6, **kw)
        assert sum((t[k] != t0[k]).sum().item() for k in t) > 0, kw
        assert losses[-1] < losses[0], kw
