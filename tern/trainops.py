"""Integer backward-pass ops: interpreter builtins.

Pure numpy / Python-int reference for tern/rt_train.c, bit-exact with it (checked by
tests/test_train_kernels.py). The trit update is tern code (examples/trit_update.tern); its spec is
tern/intref_update.py (docs/integer_update.md).

    matvec_batch(W, X)                 Y[t] = W X[t]        (X: T x cols, flattened)
    transpose_trits(W)                 W^T
    matvec_t(W, E)                     dX[t] = W^T E[t]     (E: T x rows int8, flattened)
    outer_acc(E, s, X)                 dW = sum_t s_t E[t] (x) X[t]   (E: trits T x out)
    outer_acc8(E, X, out)              dW = sum_t E[t] (x) X[t]       (E: int8, T x out)
    trits_ints(W)                      the trits as ints, row-major
"""

import numpy as np

from .runtime import TernError
from .tensors import IntVector, TritMatrix, _mask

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


def need_int(v, what):
    if not isinstance(v, int) or isinstance(v, bool):
        raise TernError(f"{what}: expected int")
    return v


def trits_ints(w):
    return out(dense(w))


def train_bench(*_):
    raise TernError("train_bench: compiled programs only")


BUILTINS = {f.__name__: f for f in (
    matvec_batch, transpose_trits, matvec_t, outer_acc, outer_acc8, trits_ints, train_bench)}
