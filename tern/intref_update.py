"""The integer latent-free trit update: the exact reference (the spec, docs/integer_update.md).

numpy / Python ints, one step on dense int8 trits and a per-tensor TrainState. examples/trit_update.tern (the
trainer's update: tern tensor code on ptrit weights, interpreted and compiled, CPU and GPU) must agree with it
bit for bit (tests/test_ptrit.py, tests/test_data_parallel.py); tests/test_train_kernels.py checks it against
a scalar transcription of the spec page and against the float rule. intref_trainstep.py uses it for the
BitLinear updates.

    st = TrainState(rows, cols, seed)     accumulators (all 0) + normalizer + PRNG seed
    st = TrainState(rows, cols, seed, frac=5)   the accumulators at 5 fractional bits (int8, 1/32 of a level)
    flips = apply_update(W, st, G, eta, gamma)   one step: W (int8 trits, in place), G (int64 gradient)
    st.acc, [st.t, st.flips, st.rms_q, st.K, st.S]   the levels and the statistics (U.acc_ints / U.stats)
"""

import math

import numpy as np

LEVEL_ONE = 1 << 16  # Q16 level units
THRESH = 2 * LEVEL_ONE  # flip threshold: level 2 (trit2 format: L = 4, T = 2)
LMAX = 4
BETA_SHIFT = 7  # beta = 1 - 2^-7
M32 = 0xFFFFFFFF


class UpdateError(ValueError):
    """An input outside the update's domain (the tern update stops the program with the same message)."""


def lowbias32(x):
    """The lowbias32 integer hash (Wellons), on uint32 numpy arrays or Python ints."""
    if isinstance(x, int):
        x &= M32
        x ^= x >> 16
        x = (x * 0x7FEB352D) & M32
        x ^= x >> 15
        x = (x * 0x846CA68B) & M32
        return x ^ (x >> 16)
    x = x.astype(np.uint32)
    x ^= x >> np.uint32(16)
    x *= np.uint32(0x7FEB352D)
    x ^= x >> np.uint32(15)
    x *= np.uint32(0x846CA68B)
    x ^= x >> np.uint32(16)
    return x


class TrainState:
    """Per-tensor training state: 2-trit accumulators (levels -4..4) plus scalars.

    frac > 0 keeps the accumulators at frac fractional bits (units of 2^-frac levels, -4 2^frac .. min(4 2^frac,
    127), still int8): the same rule, rounded stochastically to 2^-frac of a level instead of whole levels
    (docs/integer_update.md, "Finer accumulators"). frac = 0 is the 2-trit format."""

    def __init__(self, rows, cols, seed, frac=0):
        if not 0 <= frac <= 5:
            raise UpdateError("trit_update: accumulator fraction bits must be in 0..5")
        self.frac = frac
        self.rows, self.cols, self.seed = rows, cols, seed & ((1 << 64) - 1)
        self.acc = np.zeros((rows, cols), np.int8)
        self.t = self.flips = 0
        self.r2 = 0  # running mean square, Q8, as an EMA without bias correction
        self.c = 0  # bias weight: the same EMA applied to 2^32
        self.rms_q = self.K = self.S = 0

    def stats(self):
        """[t, total flips, rms (Q8), K, S] of the last step (examples/trit_update.tern `stats`)."""
        return [self.t, self.flips, self.rms_q, self.K, self.S]

    def __repr__(self):
        return f"<tstate {self.rows}x{self.cols} step {self.t}>"


def ema_update(st, sumsq):
    msq = (sumsq << 8) // (st.rows * st.cols)
    st.r2 = st.r2 - (st.r2 >> BETA_SHIFT) + (msq >> BETA_SHIFT)
    st.c = st.c - (st.c >> BETA_SHIFT) + ((1 << 32) >> BETA_SHIFT)


def upd_params(st, eta, gamma):
    """The step's normalizer (K, S) and PRNG key, from the state's running mean square and step counter."""
    if not 0 <= eta < 1 << 31:
        raise UpdateError("trit_update: eta must be in [0, 2^31)")
    if not 0 <= gamma <= LEVEL_ONE:
        raise UpdateError("trit_update: gamma must be in [0, 65536]")
    rhat = (st.r2 << 32) // st.c if st.c else 0
    rms = math.isqrt(rhat << 8)
    K = S = 0
    if rms and eta:
        for S in range(62, -1, -1):
            k = (eta << (S + 8)) // rms
            if k < 1 << 31:
                K = k
                break
    st.rms_q, st.K, st.S = rms, K, S
    key = lowbias32((st.seed & M32) ^ lowbias32(st.t & M32)) ^ (st.seed >> 32)
    return K, S, key


def sat32(a):
    return np.clip(a, -(1 << 31), (1 << 31) - 1)


def apply_update(W, st, G, eta, gamma):
    """One step on dense int8 weights W (modified in place) from int64 gradients G; returns the flips."""
    if np.abs(G).max(initial=0) >= 1 << 31:
        raise UpdateError("trit_update: gradient must fit int32")
    sumsq = int((G * G).astype(np.uint64).sum(dtype=object)) if G.size else 0
    st.t += 1
    if st.t == 1:
        ema_update(st, sumsq)
    K, S, key = upd_params(st, eta, gamma)
    A = st.acc.astype(np.int64)
    F = st.frac
    delta = sat32((G * K) >> S)
    u = sat32(((A * (LEVEL_ONE - gamma)) >> F) + delta)      # A in units of 2^-F levels
    d = (u > THRESH).astype(np.int64) - (u < -THRESH)
    t = W.astype(np.int64)
    nt = np.clip(t - d, -1, 1)
    moved = nt != t
    u = np.where(moved, 0, u)
    idx = (np.arange(st.rows, dtype=np.uint64)[:, None] * np.uint64(st.cols)
           + np.arange(st.cols, dtype=np.uint64)[None, :])
    rnd = (lowbias32((idx & np.uint64(M32)).astype(np.uint32) + np.uint32(key)) >> np.uint32(16 + F)).astype(np.int64)
    lvl = (u + rnd) >> (16 - F)
    st.acc[:] = np.clip(lvl, -LMAX << F, min(LMAX << F, 127))
    W[:] = nt
    if st.t >= 2:
        ema_update(st, sumsq)
    flips = int(moved.sum())
    st.flips += flips
    return flips


def outer_grad(E, s, X):
    """G = sum_t s_t E[t] (x) X[t] (out x in, int64): the fused update's gradient (E: T x out trits)."""
    E, s, X = (np.asarray(a, np.int64) for a in (E, s, X))
    return E.T @ (s[:, None] * X)
