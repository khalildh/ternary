"""The integer gated delta rule with ternary keys and queries: the spec that examples/linear_attn_int.tern
implements bit for bit, and the integer core linear/mqar.py --int-eval swaps into a trained model.

Per head, the state S (dk x dv) is int64 in Q24. Per token: q, k trit vectors (k̂ = k / sqrt(n), n = #nonzeros),
V the value in Q24, B = β in Q16, A = α in Q16. With rshr(x, s) = (x + 2^(s-1)) >> s (round half up):

  S ← rshr(A · S, 16)                       decay
  e = Σ_i k_i S[i]                          kᵀS: additions of rows
  c = isqrt(floor(2^32 / n))                1 / sqrt(n) in Q16 (0 when n = 0)
  d = V − rshr(c · e, 16)                   v − k̂ᵀS, Q24
  w = rshr(rshr(B · c, 16) · d, 16)         β d / sqrt(n), Q24
  S[i] ← S[i] + k_i w                       a trit times w: rows added or subtracted
  o = Σ_i q_i S[i]                          sqrt(m) q̂ᵀS (the per-head RMSNorm after the mixer removes sqrt(m))

which is the float S ← α (I − β k̂k̂ᵀ) S + β k̂ vᵀ, o = Sᵀq̂ of linear/mixers.py up to rounding. The only
multiplications by non-trits are the per-token scalars A, B and c.
"""

import math

import numpy as np

FRAC = 24   # state and values in Q24: Q16 left heads with strong decay (alpha ~ 0.03) a few units, which the per-head
            # RMSNorm after the mixer magnifies


def rshr(x, s):
    return (x + (1 << (s - 1))) >> s


def inv_sqrt_q16(n):
    """isqrt(floor(2^32 / n)), 0 for n = 0."""
    return np.vectorize(lambda m: math.isqrt((1 << 32) // int(m)) if m > 0 else 0, otypes=[np.int64])(n)


def quantize(q, k, v, beta, alpha):
    """Float mixer inputs (unit ternary codes q, k; v; β; α) → the integer core's inputs."""
    trit = lambda x: np.where(np.abs(x) > 1e-4, np.sign(x), 0).astype(np.int64)   # soft + (hard − soft) leaves ~1e-9
    return (trit(q), trit(k), np.round(v * (1 << FRAC)).astype(np.int64),
            np.round(beta * 65536).astype(np.int64), np.round(alpha * 65536).astype(np.int64))


def run(qt, kt, V, B, A):
    """qt, kt (..., T, H, dk) trits; V (..., T, H, dv); B, A (..., T, H). Returns o (..., T, H, dv) int64 and the
    final state (..., H, dk, dv)."""
    *lead, T, H, dk = qt.shape
    dv = V.shape[-1]
    S = np.zeros((*lead, H, dk, dv), np.int64)
    c = inv_sqrt_q16(np.abs(kt).sum(-1))                                  # (..., T, H)
    o = np.zeros((*lead, T, H, dv), np.int64)
    for t in range(T):
        S = rshr(A[..., t, :, None, None] * S, 16)
        k = kt[..., t, :, :]
        e = np.einsum("...hk,...hkv->...hv", k, S)
        d = V[..., t, :, :] - rshr(c[..., t, :, None] * e, 16)
        w = rshr(rshr(B[..., t, :] * c[..., t, :], 16)[..., None] * d, 16)
        S = S + k[..., :, None] * w[..., None, :]
        o[..., t, :, :] = np.einsum("...hk,...hkv->...hv", qt[..., t, :, :], S)
    return o, S
