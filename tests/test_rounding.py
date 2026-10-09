"""Rounding variants of the trit accumulator and the integer parameter rule (docs/rounding.md)."""

import types

import mlx.core as mx
import pytest

from phase0.model import PRESETS, ModelConfig
from phase2 import train_intparams as TI
from phase2.fused import FORMATS, round_levels, trit_update
from tests.test_fused import run


def smoke():
    return ModelConfig(**PRESETS["smoke"], vocab_size=1024, ternary=True, latent_free=True)


def old_trit_update(t, trit, a_state, r2, g, gam, fmt, tau, beta):
    """phase2/fused.py's trit_update before the rounding flags (verbatim)."""
    g = g.astype(mx.float32)
    r2 = beta * r2 + (1 - beta) * mx.mean(mx.square(g))
    g_n = g / (mx.sqrt(r2 / (1 - beta ** t)) + 1e-12)
    if fmt is None:
        a = (1 - gam) * a_state + gam * g_n
    else:
        L, T = fmt
        q = tau / T
        a = (1 - gam) * a_state.astype(mx.float32) * q + gam * g_n
    tf = trit.astype(mx.float32)
    new = mx.clip(tf - mx.where(mx.abs(a) > tau, mx.sign(a), 0), -1, 1)
    a = mx.where(new != tf, 0.0, a)
    if fmt is not None:
        a = mx.clip(mx.floor(a / q + mx.random.uniform(shape=a.shape)), -L, L).astype(mx.int8)
    return new.astype(mx.int8), a, r2


@pytest.mark.parametrize("acc", ["trit2", "int8", "fp32"])
def test_default_trit_update_is_bit_identical(acc):
    fmt = FORMATS[acc]
    k = mx.random.key(3)
    trit = mx.random.randint(-1, 2, (64, 96), key=k).astype(mx.int8)
    L = 4 if fmt is None else fmt[0]
    a0 = mx.random.randint(-L, L + 1, (64, 96), key=mx.random.key(4))
    a0 = a0.astype(mx.float32) * 0.01 if fmt is None else a0.astype(mx.int8)
    g = mx.random.normal((64, 96), key=mx.random.key(5))
    outs = []
    for f in (old_trit_update, trit_update):
        mx.random.seed(7)
        outs.append(f(3.0, trit, a0, mx.array(0.5), g, 0.05, fmt, 0.05, 0.99))
    for x, y in zip(*outs):
        assert mx.array_equal(x, y).item()


def test_default_runs_are_bit_identical_to_explicit_sr():
    """rounding="sr" given explicitly is the default step, bit for bit (fused and unfused)."""
    cfg = smoke()
    for fused in (True, False):
        ta, aa, ga, la = run(cfg, fused=fused, acc="trit2")
        tb, ab, gb, lb = run(cfg, fused=fused, acc="trit2", rounding="sr", res_bits=0)
        assert la == lb
        assert all(mx.array_equal(ta[k], tb[k]).item() for k in ta)
        assert all(mx.array_equal(aa[k], ab[k]).item() for k in aa)


def test_round_levels():
    u = mx.array([0.3, -0.3, 0.7, -0.7, 1.2, -1.5])
    assert round_levels(u, "rtn")[0].tolist() == [0, 0, 1, -1, 1, -1]  # -1.5 + 0.5 = -1
    assert round_levels(u, "floor")[0].tolist() == [0, -1, 0, -1, 1, -2]
    # rtn loses a sub-half-LSB update every step; error feedback accumulates it
    small = mx.full((1000,), 0.1)
    total_rtn, total_ef, res = 0.0, 0.0, mx.zeros((1000,))
    for _ in range(10):
        total_rtn += round_levels(small, "rtn")[0].sum().item()
        d, res = round_levels(small, "rtn-ef", res)
        total_ef += d.sum().item()
    assert total_rtn == 0
    assert abs(total_ef - 1000.0) < 1e-3 and mx.max(mx.abs(res)).item() <= 0.5
    # quantized residual: steps of 1/16
    _, r4 = round_levels(mx.array([0.1]), "rtn-ef", mx.zeros((1,)), res_bits=4)
    assert r4.item() == 0.125
    # sr is unbiased for a sub-LSB update
    mx.random.seed(0)
    assert abs(round_levels(mx.full((100000,), 0.1), "sr")[0].mean().item() - 0.1) < 0.01


@pytest.mark.parametrize("rounding", ["rtn", "floor", "rtn-ef"])
def test_trit_rounding_variants_train(rounding):
    cfg = smoke()
    t0 = run(cfg, fused=True, steps=0)[0]
    t, acc, _, losses = run(cfg, fused=True, acc="trit2", steps=6, rounding=rounding)
    assert all(a.dtype == mx.int8 and mx.max(mx.abs(a)).item() <= 4 for a in acc.values())
    assert sum((t[k] != t0[k]).sum().item() for k in t) > 0
    assert losses[-1] < losses[0]


def intparam_args(rounding):
    return types.SimpleNamespace(embed_bits=8, embed_norm="row", wd=0.1, rounding=rounding, param_res_bits=0)


@pytest.mark.parametrize("rounding", ["sr", "rtn", "floor", "rtn-ef"])
def test_intparam_rounding(rounding):
    """An update of 0.1 LSB per step: sr and rtn-ef move the value on average, rtn stagnates, floor drifts."""
    v = mx.full((4,), 1.0)  # a gain, Q16
    ip = TI.IntParam("layers.0.attn_norm.weight", v, "sr", intparam_args(rounding))
    P0 = ip.st["P"].astype(mx.float32)
    mx.random.seed(0)
    # constant gradient; ĝ = 1 after normalization, lr chosen so lr·ĝ/unit = 0.1 LSB
    lr = 0.1 * 2.0**-16
    for t in range(1, 21):
        ip.update(mx.full((4,), 1.0), t, lr)
    moved = (P0 - ip.st["P"].astype(mx.float32)).mean().item()
    expect = {"sr": (0.5, 4.0), "rtn": (0, 0), "floor": (20, 20), "rtn-ef": (1, 2)}[rounding]
    assert expect[0] <= moved <= expect[1], (rounding, moved)
    same = ip.st["n_same"].item()
    assert (same == 80) == (rounding == "rtn") and (same == 0) == (rounding == "floor")


def test_intparam_default_has_no_residual():
    ip = TI.IntParam("embed.weight", mx.random.normal((8, 16)), "sr", intparam_args("sr"))
    assert "res" not in ip.st
    ip = TI.IntParam("embed.weight", mx.random.normal((8, 16)), "sr", intparam_args("rtn-ef"))
    assert ip.st["res"].shape == (8, 16)

