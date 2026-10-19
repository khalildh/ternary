"""Optimizers for the Phase 0 baselines, plus learning-rate / weight-decay schedules.

All three take learning_rate and weight_decay as floats or schedules (callables
of the step), and decay only matrices (ndim >= 2), never norms.

- AdamW:      fp32 m and v, 8 bytes/param of optimizer state.
- AdamW8bit:  block-wise quantized state in the spirit of Dettmers et al. 2021:
              m as int8 with a per-block absmax scale, v as uint8 in the log2
              domain with a per-block range (a simple stand-in for their dynamic
              quantization map). ~2.05 bytes/param. Tensors smaller than
              MIN_8BIT_SIZE keep fp32 state, as in bitsandbytes.
- Lion:       one momentum buffer stored in bfloat16, 2 bytes/param.
- LatentFree: Phase 1 trit optimizer, one fp32 accumulator per weight (4 B/param
              for now; Phase 2 compresses it).
"""

import math

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten

BLOCK = 256
MIN_8BIT_SIZE = 4096
LOG2_RANGE = 48.0  # entries more than 2^-48 below their block's max v round to it


class _Base(optim.Optimizer):
    def __init__(self, learning_rate, weight_decay):
        super().__init__()
        self._maybe_schedule("learning_rate", learning_rate)
        self._maybe_schedule("weight_decay", weight_decay)

    def _decay(self, p, lr):
        if p.ndim < 2:
            return p
        return p * (1 - lr * self.state["weight_decay"].astype(p.dtype))


class AdamW(_Base):
    def __init__(self, learning_rate, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8):
        super().__init__(learning_rate, weight_decay)
        self.betas, self.eps = betas, eps

    def init_single(self, p, state):
        state["m"] = mx.zeros_like(p)
        state["v"] = mx.zeros_like(p)

    def apply_single(self, g, p, state):
        lr = self.learning_rate.astype(g.dtype)
        b1, b2 = self.betas
        t = self.step.astype(mx.float32)
        m = state["m"] = b1 * state["m"] + (1 - b1) * g
        v = state["v"] = b2 * state["v"] + (1 - b2) * mx.square(g)
        m_hat = m / (1 - mx.power(b1, t))
        v_hat = v / (1 - mx.power(b2, t))
        return self._decay(p, lr) - lr * m_hat / (mx.sqrt(v_hat) + self.eps)


def _to_blocks(x):
    flat = x.reshape(-1)
    pad = -flat.size % BLOCK
    if pad:
        flat = mx.concatenate([flat, mx.zeros((pad,), flat.dtype)])
    return flat.reshape(-1, BLOCK)


def _from_blocks(b, shape):
    return b.reshape(-1)[: math.prod(shape)].reshape(shape)


def _quantize_m(m):
    scale = mx.maximum(mx.max(mx.abs(m), axis=1, keepdims=True), 1e-30)
    return mx.round(m / scale * 127).astype(mx.int8), scale


def _dequantize_m(q, scale):
    return q.astype(mx.float32) * (scale / 127)


def _quantize_v(v):
    lv = mx.log2(v + 1e-30)  # 1e-38 is subnormal and flushes to 0 on the GPU
    hi = mx.max(lv, axis=1, keepdims=True)
    lo = mx.maximum(mx.min(lv, axis=1, keepdims=True), hi - LOG2_RANGE)
    span = mx.maximum(hi - lo, 1e-6)
    q = mx.round((mx.clip(lv, lo, hi) - lo) / span * 255).astype(mx.uint8)
    return q, mx.concatenate([lo, span], axis=1)


def _dequantize_v(q, lo_span):
    lo, span = lo_span[:, :1], lo_span[:, 1:]
    return mx.power(2.0, q.astype(mx.float32) / 255 * span + lo)


class AdamW8bit(AdamW):
    def init_single(self, p, state):
        if p.size < MIN_8BIT_SIZE:
            return super().init_single(p, state)
        z = _to_blocks(mx.zeros(p.shape, mx.float32))
        state["m_q"], state["m_scale"] = _quantize_m(z)
        state["v_q"], state["v_range"] = _quantize_v(z)

    def apply_single(self, g, p, state):
        if "m" in state:
            return super().apply_single(g, p, state)
        lr = self.learning_rate.astype(mx.float32)
        b1, b2 = self.betas
        t = self.step.astype(mx.float32)
        gb = _to_blocks(g.astype(mx.float32))
        m = b1 * _dequantize_m(state["m_q"], state["m_scale"]) + (1 - b1) * gb
        v = b2 * _dequantize_v(state["v_q"], state["v_range"]) + (1 - b2) * mx.square(gb)
        state["m_q"], state["m_scale"] = _quantize_m(m)
        state["v_q"], state["v_range"] = _quantize_v(v)
        step = (m / (1 - mx.power(b1, t))) / (mx.sqrt(v / (1 - mx.power(b2, t))) + self.eps)
        return self._decay(p, lr) - lr * _from_blocks(step, p.shape).astype(p.dtype)


class Lion(_Base):
    def __init__(self, learning_rate, weight_decay=0.5, betas=(0.9, 0.99)):
        super().__init__(learning_rate, weight_decay)
        self.betas = betas

    def init_single(self, p, state):
        state["m"] = mx.zeros(p.shape, dtype=mx.bfloat16)

    def apply_single(self, g, p, state):
        lr = self.learning_rate.astype(p.dtype)
        b1, b2 = self.betas
        m = state["m"].astype(mx.float32)
        update = mx.sign(b1 * m + (1 - b1) * g)
        state["m"] = (b2 * m + (1 - b2) * g).astype(mx.bfloat16)
        return self._decay(p, lr) - lr * update


class LatentFree(optim.Optimizer):
    """Phase 1: Bop-style optimizer for trit weights with no latent float weight.

    Per weight the state is the trit itself plus one accumulator `a` of gradient
    pressure; per tensor, one running mean of g^2 used to normalize the gradient
    (transformer layers differ in gradient scale by orders of magnitude, so a
    single global threshold only works on normalized gradients).

        g_n = g / sqrt(EMA_beta(mean g^2))
        a   = (1 - gamma) * a + gamma * g_n          # gamma is scheduled like a learning rate
        step the trit one notch against sign(a) when |a| > tau, clipped to [-1, +1]

    flip:  "det"  steps whenever |a| > tau.
           "soft" steps with probability clip(|a| / tau - 1, 0, 1): never below
                  tau, always above 2 tau.
    reset: what happens to `a` where a trit actually moved:
           "zero" sets it to 0, "sub" subtracts tau * sign(a), "none" keeps it.
    acc_frac: None (the default) keeps `a` in float32. An int F in 0..5 quantizes it, after the
           reset, to the trit2 format of phase2/train.py and docs/integer_update.md: levels of
           tau / 2 (threshold at level 2, clip at level 4), each split into 2^F steps, reached by
           stochastic rounding (floor(a / q + U), U ~ uniform[0, 1)), clipped to
           -4 2^F .. min(4 2^F, 127). F = 0 is the whole-level (2-trit) accumulator, F = 5 the fine
           one ("Finer accumulators"). Held as float32 multiples of q (a simulation of the int8 state).
    """

    def __init__(self, gamma, tau=0.05, beta=0.99, flip="det", reset="zero", eps=1e-12, acc_frac=None):
        super().__init__()
        if flip not in ("det", "soft") or reset not in ("zero", "sub", "none"):
            raise ValueError(f"flip={flip!r} reset={reset!r}")
        if acc_frac is not None and not 0 <= acc_frac <= 5:
            raise ValueError(f"acc_frac={acc_frac!r}: None or 0..5")
        self._maybe_schedule("learning_rate", gamma)
        self.tau, self.beta, self.flip, self.reset, self.eps = tau, beta, flip, reset, eps
        self.acc_frac = acc_frac

    def init_single(self, p, state):
        state["a"] = mx.zeros(p.shape, mx.float32)
        state["g2"] = mx.zeros((), mx.float32)

    def apply_single(self, g, p, state):
        gamma = self.learning_rate.astype(mx.float32)
        t = self.step.astype(mx.float32)
        g2 = state["g2"] = self.beta * state["g2"] + (1 - self.beta) * mx.mean(mx.square(g))
        g_n = g / (mx.sqrt(g2 / (1 - mx.power(self.beta, t))) + self.eps)
        a = (1 - gamma) * state["a"] + gamma * g_n

        excess = mx.abs(a) / self.tau
        if self.flip == "det":
            want = excess > 1
        else:
            want = mx.random.uniform(shape=a.shape) < mx.clip(excess - 1, 0, 1)
        new = mx.clip(p - mx.where(want, mx.sign(a), 0), -1, 1)
        moved = new != p

        if self.reset == "zero":
            a = mx.where(moved, 0.0, a)
        elif self.reset == "sub":
            a = mx.where(moved, a - self.tau * mx.sign(a), a)
        if self.acc_frac is not None:
            F = self.acc_frac
            q = self.tau / 2 / (1 << F)
            lvl = mx.floor(a / q + mx.random.uniform(shape=a.shape))
            a = mx.clip(lvl, -(4 << F), min(4 << F, 127)) * q
        state["a"] = a
        return new


def state_bytes(optimizer):
    """Bytes held by per-parameter optimizer state (excludes step/lr/wd scalars)."""
    return sum(v.nbytes for k, v in tree_flatten(optimizer.state) if "." in k)


# ---------------------------------------------------------------- schedules


def _frac(step, total):
    return mx.minimum(step.astype(mx.float32) / total, 1.0)


def _cos(x):
    return 0.5 * (1 + mx.cos(math.pi * x))


def cosine(peak, total, warmup, final_frac=0.1):
    def schedule(step):
        s = step.astype(mx.float32)
        decay = final_frac + (1 - final_frac) * _cos(_frac(step - warmup, max(1, total - warmup)))
        return peak * mx.where(s < warmup, (s + 1) / warmup, decay)

    return schedule


def bitnet_lr(peak, total, warmup):
    """Two-stage schedule approximating BitNet b1.58 2B4T: a high-LR cosine phase
    down to 0.6x peak, then at the midpoint a drop to 0.3x peak decaying to ~0."""
    half = total // 2

    def schedule(step):
        s = step.astype(mx.float32)
        stage1 = peak * (0.6 + 0.4 * _cos(_frac(step - warmup, max(1, half - warmup))))
        stage2 = 0.3 * peak * _cos(_frac(step - half, max(1, total - half)))
        return mx.where(s < warmup, peak * (s + 1) / warmup, mx.where(s < half, stage1, stage2))

    return schedule


def bitnet_wd(wd, total):
    """Weight decay on for the first half, off for the second (2B4T recipe)."""
    return lambda step: mx.where(step.astype(mx.float32) < total // 2, wd, 0.0)
