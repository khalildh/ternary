"""PLACEHOLDER integer update rule for the non-ternary parameters (docs/integer_trainer.md).

The integer trainer (tern/intref_trainstep.py, examples/train_int.tern) updates the trits with the
integer latent-free rule (docs/integer_update.md). The other parameters -- int8 embedding rows
(+ per-row Q32 scale), Q16 norm gains, Q24 BitLinear output scales -- are trained in phase2 by
fp32 AdamW. Their integer rule is being researched separately; until it lands, this module is a
simple stand-in behind a small interface (one function per parameter kind, each also a tern
builtin of the same name, tern/intops_step.py and tern/rt_int_step.c), so it can be swapped:

    iupd_embed(E8, dE, rate, seed, ctr)  stochastic-rounded sign-SGD on the int8 values:
        k = rate >> 16 + [r16 < rate & 0xFFFF]   (rate: int8 steps per update in Q16;
        E8 <- clip(E8 - sign(dE) k, -127, 127)      r16 = rnd32(i, key(seed, ctr)) >> 16, i the
                                                    flat element index; per-row scales are frozen)
    iupd_gain(g, dg, step)               sign-SGD on the Q16 gains: g <- clip(g - sign(dg) step, +-2^20)
    iupd_scale(scale, dot, step)         sign-SGD on the Q24 weight scale: scale <- clip(scale -
        sign(dot) step, 1, 2^24 - 1), with dot = sum_t <dy_t, y_t> (= scale * dL/dscale) from
        idot(dy, y, shift) = sum rshr(dy_i y_i, shift) (y the BitLinear output, dy its gradient)

Sign updates are invariant to the gradient's scale, so the 1/N of the mean loss and the Q formats
of the gradients do not matter. Steps are scheduled by the trainer (the same cosine factor as the
trit update). Known weaknesses (why it is a placeholder): no momentum or second-moment
normalization (Adam), no weight decay, frozen per-row embedding scales (a row cannot grow past
127 steps), and sign-SGD noise on rarely-seen embedding rows.
"""

import numpy as np

from .intref import I64, rshr
from .intref_bwd import prng_key, rnd32

GAIN_MAX = 1 << 20  # |g| < 2^20 is assumed by inorm_bwd's bounds
SCALE_MAX = (1 << 24) - 1  # ierr_rescale needs w < 2^24
DOT_MAX = 1 << 62  # within tern's int range (40 trits, ~2^62.4)


def idot(a, b, shift):
    """sum_i rshr(a_i b_i, shift), exact, clamped to +-2^62. |a_i|, |b_i| <= 2^31 (saturated int32)."""
    a, b = np.asarray(a, dtype=I64), np.asarray(b, dtype=I64)
    if a.shape != b.shape:
        raise ValueError("idot: lengths differ")
    if a.size and (np.abs(a).max() > 1 << 31 or np.abs(b).max() > 1 << 31):
        raise ValueError("idot: values must be within +-2^31")
    if not 0 <= shift <= 62:
        raise ValueError("idot: shift must be in 0..62")
    s = int(rshr(a * b, shift).astype(object).sum()) if a.size else 0
    return max(-DOT_MAX, min(DOT_MAX, s))


def iupd_embed(E8, dE, rate, seed, ctr):
    """In place on E8 (V, D) int8 from dE (V, D) (any integer format). Returns the number of changed values."""
    if rate < 0 or rate >= 1 << 31:
        raise ValueError("iupd_embed: rate must be in [0, 2^31)")
    dE = np.asarray(dE, dtype=I64).reshape(E8.shape)
    r16 = rnd32(np.arange(E8.size).reshape(E8.shape), prng_key(seed, ctr)) >> 16
    k = (rate >> 16) + (r16 < (rate & 0xFFFF))
    old = E8.astype(I64)
    new = np.clip(old - np.sign(dE) * k, -127, 127)
    E8[...] = new
    return int(np.count_nonzero(new != old))


def iupd_gain(g, dg, step):
    """In place on g (n,) Q16 from dg (n,). Returns the number of changed gains."""
    if step < 0 or step >= 1 << 31:
        raise ValueError("iupd_gain: step must be in [0, 2^31)")
    old = np.asarray(g, dtype=I64).copy()
    new = np.clip(old - np.sign(np.asarray(dg, dtype=I64)) * step, -GAIN_MAX, GAIN_MAX)
    g[...] = new
    return int(np.count_nonzero(new != old))


def iupd_scale(scale, dot, step):
    """The new Q24 weight scale."""
    if step < 0 or step >= 1 << 31:
        raise ValueError("iupd_scale: step must be in [0, 2^31)")
    return int(min(SCALE_MAX, max(1, scale - int(np.sign(dot)) * step)))
