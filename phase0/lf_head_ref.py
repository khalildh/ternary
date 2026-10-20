"""Numpy reference for the latent-free trit head and one LatentFree step (no MLX, no JAX).

Both implementations are checked against this file (tests/test_lf_head.py): bytelevel/exp.py's JAX port
(`lf_update`) here on Linux, phase0/model.py's `LFHead` and phase0/optim.py's `LatentFree` on the Mac.

- `quantize_activations(x)`: per-token absmax int8 quantization (phase0/model.py).
- `ternary_codes(w)`: trits and the absmean scale (phase0/model.py).
- `lf_head_forward(h, W, A, scale)`: logits = q(h W^T) (scale A)^T, the forward of LFHead
  (a float Linear(D, R) into a latent_free Linear(R, V)).
- `lf_step(trits, state, g, ...)`: one step of phase0/optim.py LatentFree on a trit matrix.

The default hyperparameters are phase0/train.py's "ternary-latentfree" run: gamma 1e-2 (the peak of a cosine
schedule in the trainer; a number here), tau 0.05, beta 0.99, flip "det", reset "zero", float32 accumulators
(frac None); frac F in 0..5 is the int8 accumulator with F fractional bits (optim.py acc_frac,
docs/integer_update.md "Finer accumulators").
"""

import numpy as np

EPS = 1e-5
LF_DEFAULTS = dict(gamma=1e-2, tau=0.05, beta=0.99, flip="det", reset="zero", eps=1e-12, frac=None)


def quantize_activations(x):
    """Per-token absmax int8 quantization: round(x * 127 / max|x|) / (127 / max|x|), clipped to [-128, 127]."""
    x = np.asarray(x, np.float32)
    s = np.float32(127.0) / np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), np.float32(EPS))
    return (np.clip(np.round(x * s), -128, 127) / s).astype(np.float32)


def ternary_codes(w):
    """Trits in {-1, 0, +1} (float32) and the per-tensor absmean scale, shape (1,)."""
    w = np.asarray(w, np.float32)
    scale = max(float(np.mean(np.abs(w))), EPS)
    return np.clip(np.round(w / scale), -1, 1).astype(np.float32), np.array([scale], np.float32)


def lf_head_forward(h, W, A, scale):
    """logits (..., V) of the latent-free head: z = h W^T (W is R x D, float, no activation quantization: the
    first Linear is float), then the latent_free Linear(R, V): q(z) @ (scale * A)^T with A the V x R trits."""
    h, W = np.asarray(h, np.float32), np.asarray(W, np.float32)
    z = h @ W.T
    weff = np.asarray(A, np.float32) * np.float32(np.reshape(scale, ()))
    return quantize_activations(z) @ weff.T


def lf_init(trits):
    """The optimizer state of one trit matrix: accumulator a (float32, the shape of the trits), the EMA g2 of
    mean g^2 (a scalar) and the step count t."""
    return dict(a=np.zeros(np.shape(trits), np.float32), g2=np.float32(0.0), t=0)


def lf_step(trits, state, g, gamma=LF_DEFAULTS["gamma"], tau=0.05, beta=0.99, flip="det", reset="zero",
            eps=1e-12, frac=None, u=None):
    """One LatentFree step (phase0/optim.py) on `trits` from the gradient g w.r.t. the trit array; returns the
    new trits and the new state. Pure function of (trits, state, g, u).

        t   = t + 1
        g2  = beta g2 + (1 - beta) mean(g^2)
        g_n = g / (sqrt(g2 / (1 - beta^t)) + eps)
        a   = (1 - gamma) a + gamma g_n
        flip "det": want = |a| / tau > 1;  "soft": want = u < clip(|a| / tau - 1, 0, 1)   (u ~ U[0, 1))
        new = clip(trits - where(want, sign(a), 0), -1, 1);  moved = new != trits
        reset "zero": a = 0 where moved;  "sub": a -= tau sign(a) where moved;  "none": a kept
        frac F: q = tau / 2 / 2^F;  a = clip(floor(a / q + u), -4 2^F, min(4 2^F, 127)) q   (stochastic rounding)

    u: the uniform [0, 1) draws (the trits' shape) for a soft flip and / or the frac rounding; the same array
    is used for both (as a seed-fixed test can compare with an implementation whose draw is patched).
    """
    if flip not in ("det", "soft") or reset not in ("zero", "sub", "none"):
        raise ValueError(f"flip={flip!r} reset={reset!r}")
    p = np.asarray(trits, np.float32)
    g = np.asarray(g, np.float32)
    gamma, tau, beta, eps = np.float32(gamma), np.float32(tau), np.float32(beta), np.float32(eps)
    t = state["t"] + 1
    g2 = (beta * np.float32(state["g2"]) + (np.float32(1) - beta) * np.mean(g * g, dtype=np.float32)).astype(np.float32)
    g_n = g / (np.sqrt(g2 / (np.float32(1) - beta ** np.float32(t))) + eps)
    a = ((np.float32(1) - gamma) * np.asarray(state["a"], np.float32) + gamma * g_n).astype(np.float32)

    excess = np.abs(a) / tau
    if flip == "det":
        want = excess > 1
    else:
        want = np.asarray(u, np.float32) < np.clip(excess - 1, 0, 1)
    new = np.clip(p - np.where(want, np.sign(a), np.float32(0)), -1, 1).astype(np.float32)
    moved = new != p

    if reset == "zero":
        a = np.where(moved, np.float32(0), a)
    elif reset == "sub":
        a = np.where(moved, a - tau * np.sign(a), a)
    if frac is not None:
        if not 0 <= frac <= 5:
            raise ValueError(f"frac={frac!r}: None or 0..5")
        q = np.float32(tau / 2 / (1 << frac))
        lvl = np.floor(a / q + np.asarray(u, np.float32))
        a = (np.clip(lvl, -(4 << frac), min(4 << frac, 127)) * q).astype(np.float32)
    return new, dict(a=a.astype(np.float32), g2=g2, t=t)
