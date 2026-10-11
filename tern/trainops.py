"""Integer backward-pass ops and the integer latent-free trit update: interpreter builtins.

Pure numpy / Python-int reference for tern/rt_train.c, bit-exact with it (checked by
tests/test_train_kernels.py). The update math is specified in docs/integer_update.md.

    matvec_batch(W, X)                 Y[t] = W X[t]        (X: T x cols, flattened)
    transpose_trits(W)                 W^T
    matvec_t(W, E)                     dX[t] = W^T E[t]     (E: T x rows int8, flattened)
    outer_acc(E, s, X)                 dW = sum_t s_t E[t] (x) X[t]   (E: trits T x out)
    outer_acc8(E, X, out)              dW = sum_t E[t] (x) X[t]       (E: int8, T x out)
    train_state(W, seed)               accumulators (all 0) + normalizer + PRNG state
    trit_update(W, S, G, eta, gamma)   one update step from a materialized gradient; flips
    trit_update_fused(W, S, E, s, X, eta, gamma)  the same with G = outer_acc(E, s, X)
    acc_ints(S), trits_ints(W), train_stats(S)    inspection
"""

import math

import numpy as np

from .runtime import TernError
from .tensors import IntVector, TritMatrix, _mask

LEVEL_ONE = 1 << 16  # Q16 level units
THRESH = 2 * LEVEL_ONE  # flip threshold: level 2 (trit2 format: L = 4, T = 2)
LMAX = 4
BETA_SHIFT = 7  # beta = 1 - 2^-7
M32 = 0xFFFFFFFF


def dense(w):
    """A TritMatrix as an int8 array."""
    if not isinstance(w, TritMatrix):
        raise TernError("expected trits")
    if w.arr is not None:  # shared with a ptrit tensor (tern/tensors.py)
        return w.arr.copy()
    rows, cols = w.shape
    nbytes = (cols + 7) // 8

    def bits(m):
        return np.unpackbits(np.frombuffer(m.to_bytes(nbytes, "little"), np.uint8), bitorder="little")[:cols]

    out = np.zeros((rows, cols), np.int8)
    for i, (p, n) in enumerate(w.rows):
        out[i] = bits(p).astype(np.int8) - bits(n).astype(np.int8)
    return out


def set_dense(w, d):
    """Overwrite a TritMatrix in place (trit_update mutates its weights)."""
    if w.arr is not None:  # shared with a ptrit tensor: the tensor sees the update
        w.arr[...] = d
        return
    w.rows[:] = [(_mask(r == 1), _mask(r == -1)) for r in d]
    w.__dict__.pop("_dense", None)  # forward caches (tern/intops_train.py) are stale now


def from_dense(d):
    return TritMatrix([(_mask(r == 1), _mask(r == -1)) for r in d], d.shape[1])


def ints(v, what):
    if not isinstance(v, IntVector):
        raise TernError(f"{what}: expected ints")
    return np.asarray(v.values, dtype=np.int64).reshape(-1)


def int8s(v, what):
    a = ints(v, what)
    if a.size and (a.min() < -128 or a.max() > 127):
        raise TernError(f"{what}: values must be int8")
    return a


def tokens(a, n, what):
    if n <= 0 or a.size == 0 or a.size % n:
        raise TernError(f"{what}: length {a.size} is not a positive multiple of {n}")
    return a.size // n


def out(a):
    return IntVector(int(v) for v in np.asarray(a, dtype=np.int64).reshape(-1))


# ------------------------------------------------------------------ products


def matvec_batch(w, x):
    W = dense(w).astype(np.int64)
    X = int8s(x, "matvec_batch")
    T = tokens(X, W.shape[1], "matvec_batch")
    return out(X.reshape(T, -1) @ W.T)


def transpose_trits(w):
    return from_dense(np.ascontiguousarray(dense(w).T))


def matvec_t(w, e):
    W = dense(w).astype(np.int64)
    E = int8s(e, "matvec_t")
    T = tokens(E, W.shape[0], "matvec_t")
    return out(E.reshape(T, -1) @ W)


def outer_grad(E, s, x, what):
    """dW (out x in, int64) = sum_t s_t E[t] (x) X[t], with the runtime's range checks."""
    Ed = dense(E).astype(np.int64)  # T x out
    T = Ed.shape[0]
    if T == 0:
        raise TernError(f"{what}: no tokens")
    S = ints(s, what)
    if S.size != T:
        raise TernError(f"{what}: {S.size} scales for {T} tokens")
    X = int8s(x, what)
    if X.size % T:
        raise TernError(f"{what}: activations have length {X.size}, expected {T} tokens")
    if np.abs(S).max() > 32768:
        raise TernError(f"{what}: scale too large (|s * x| must fit int16)")
    V = S[:, None] * X.reshape(T, -1)
    if V.size and (V.min() < -32768 or V.max() > 32767):
        raise TernError(f"{what}: s * x does not fit int16")
    if V.size and int(np.abs(V).max()) * T >= 1 << 31:
        raise TernError(f"{what}: gradient may overflow int32")
    return Ed.T @ V


def outer_acc(E, s, x):
    return out(outer_grad(E, s, x, "outer_acc"))


def outer_acc8(e, x, n_out):
    E = int8s(e, "outer_acc8")
    T = tokens(E, n_out, "outer_acc8")
    X = int8s(x, "outer_acc8")
    if X.size % T:
        raise TernError(f"outer_acc8: activations of length {X.size} for {T} tokens")
    return out(E.reshape(T, -1).T @ X.reshape(T, -1))


# ------------------------------------------------------------------ the integer update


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
    """Per-tensor training state: 2-trit accumulators (levels -4..4) plus scalars."""

    def __init__(self, rows, cols, seed):
        self.rows, self.cols, self.seed = rows, cols, seed & ((1 << 64) - 1)
        self.acc = np.zeros((rows, cols), np.int8)
        self.t = self.flips = 0
        self.r2 = 0  # running mean square, Q8, as an EMA without bias correction
        self.c = 0  # bias weight: the same EMA applied to 2^32
        self.rms_q = self.K = self.S = 0

    def __repr__(self):
        return f"<tstate {self.rows}x{self.cols} step {self.t}>"


def train_state(w, seed):
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TernError("train_state(trits, int)")
    r, c = dense(w).shape
    return TrainState(r, c, seed)


def ema_update(st, sumsq):
    msq = (sumsq << 8) // (st.rows * st.cols)
    st.r2 = st.r2 - (st.r2 >> BETA_SHIFT) + (msq >> BETA_SHIFT)
    st.c = st.c - (st.c >> BETA_SHIFT) + ((1 << 32) >> BETA_SHIFT)


def upd_params(st, eta, gamma):
    if not 0 <= eta < 1 << 31:
        raise TernError("trit_update: eta must be in [0, 2^31)")
    if not 0 <= gamma <= LEVEL_ONE:
        raise TernError("trit_update: gamma must be in [0, 65536]")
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
    """One step on dense int8 weights W (modified in place) from int64 gradients G."""
    if np.abs(G).max(initial=0) >= 1 << 31:
        raise TernError("trit_update: gradient must fit int32")
    sumsq = int((G * G).astype(np.uint64).sum(dtype=object)) if G.size else 0
    st.t += 1
    if st.t == 1:
        ema_update(st, sumsq)
    K, S, key = upd_params(st, eta, gamma)
    A = st.acc.astype(np.int64)
    delta = sat32((G * K) >> S)
    u = sat32(A * (LEVEL_ONE - gamma) + delta)
    d = (u > THRESH).astype(np.int64) - (u < -THRESH)
    t = W.astype(np.int64)
    nt = np.clip(t - d, -1, 1)
    moved = nt != t
    u = np.where(moved, 0, u)
    idx = (np.arange(st.rows, dtype=np.uint64)[:, None] * np.uint64(st.cols)
           + np.arange(st.cols, dtype=np.uint64)[None, :])
    rnd = (lowbias32((idx & np.uint64(M32)).astype(np.uint32) + np.uint32(key)) >> np.uint32(16)).astype(np.int64)
    lvl = (u + rnd) >> 16
    st.acc[:] = np.clip(lvl, -LMAX, LMAX)
    W[:] = nt
    if st.t >= 2:
        ema_update(st, sumsq)
    flips = int(moved.sum())
    st.flips += flips
    return flips


def check_state(st, W, what):
    if not isinstance(st, TrainState):
        raise TernError(f"{what}: expected a training state")
    if (st.rows, st.cols) != W.shape:
        raise TernError(f"{what}: state for {st.rows}x{st.cols}, weights {W.shape[0]}x{W.shape[1]}")


def need_int(v, what):
    if not isinstance(v, int) or isinstance(v, bool):
        raise TernError(f"{what}: expected int")
    return v


def trit_update(w, st, g, eta, gamma):
    W = dense(w)
    check_state(st, W, "trit_update")
    G = ints(g, "trit_update")
    if G.size != W.size:
        raise TernError(f"trit_update: gradient length {G.size}, expected {W.size}")
    flips = apply_update(W, st, G.reshape(W.shape), need_int(eta, "trit_update"), need_int(gamma, "trit_update"))
    set_dense(w, W)
    return flips


def trit_update_into(w, st, g, eta, gamma, cnt, k):
    """trit_update, its flips added to cnt[k]; returns unit (queued in a compiled GPU batch)."""
    if not isinstance(cnt, IntVector):
        raise TernError("trit_update_into: expected ints for the counters")
    need_int(k, "trit_update_into")
    if not 0 <= k < len(cnt.values):
        raise TernError(f"trit_update_into: index {k} out of range (length {len(cnt.values)})")
    flips = trit_update(w, st, g, eta, gamma)
    cnt.values[k] += flips
    cnt.__dict__.pop("_np", None)
    return None


def trit_update_fused(w, st, E, s, x, eta, gamma):
    W = dense(w)
    check_state(st, W, "trit_update_fused")
    if dense(E).shape[1] != W.shape[0]:
        raise TernError("trit_update_fused: errors and weights disagree on outputs")
    G = outer_grad(E, s, x, "trit_update_fused")
    if G.shape != W.shape:
        raise TernError("trit_update_fused: activations do not match the weights' columns")
    flips = apply_update(W, st, G, need_int(eta, "trit_update_fused"), need_int(gamma, "trit_update_fused"))
    set_dense(w, W)
    return flips


def acc_ints(st):
    return out(st.acc)


def trits_ints(w):
    return out(dense(w))


def train_stats(st):
    return IntVector([st.t, st.flips, st.rms_q, st.K, st.S])


def train_bench(*_):
    raise TernError("train_bench: compiled programs only")


BUILTINS = {f.__name__: f for f in (
    matvec_batch, transpose_trits, matvec_t, outer_acc, outer_acc8, train_state, trit_update, trit_update_into,
    trit_update_fused, acc_ints, trits_ints, train_stats, train_bench)}
