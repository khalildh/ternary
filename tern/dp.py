"""Data-parallel BitLinear gradients: interpreter builtins (reference for tern/rt_dp.c).

    bitlinear_grad_dp(W, E, s, X, workers)      {dx: E W (T x in), g: G = sum_t s_t E[t] (x) X[t] (out x in)}
    bitlinear_grad_dp_gpu(W, E, s, X, workers)  the same (GPU as one more worker)
    ints_trits(v, cols)                          trits from -1/0/1 ints (inverse of trits_ints)

W: tensor[ptrit, 2] (the whole matrix), E: tensor[trit, 2] (T x out), s: tensor[int64, 1], X: tensor[int8, 2]
(T x in); dx and g are int64. The update is tern code (examples/trit_update.tern `update(W, st, r.g, ...)`).
The compiled runtime splits the tokens across workers and sums their integer gradients exactly; the result
is defined to be the single-worker one, which is what this module computes (the worker count is only
validated). See docs/data_parallel.md.
"""

import numpy as np

from . import trainops
from .runtime import TernError
from .tensor import Tensor, _whole
from .tensors import Record

MAXW = 256


def _need(t, dtype, rank, what):
    if not (isinstance(t, Tensor) and t.dtype == dtype and t.rank == rank):
        raise TernError(f"{what}: expected tensor[{dtype}, {rank}]")
    return t.a.astype(np.int64)


def _grad(w, E, s, x, workers, what):
    if not (isinstance(w, Tensor) and w.dtype == "ptrit" and w.rank == 2 and _whole(w)):
        raise TernError(f"{what}: the weights must be a whole ptrit matrix (not a view)")
    workers = trainops.need_int(workers, what)
    if not 1 <= workers <= MAXW:
        raise TernError(f"{what}: workers must be in [1, {MAXW}]")
    W = w.a.astype(np.int64)
    out, n_in = W.shape
    Ed = _need(E, "trit", 2, what)
    if Ed.shape[1] != out:
        raise TernError(f"{what}: errors have {Ed.shape[1]} outputs, weights {out} rows")
    T = Ed.shape[0]
    if T == 0:
        raise TernError(f"{what}: no tokens")
    S = _need(s, "int64", 1, what)
    if S.size != T:
        raise TernError(f"{what}: {S.size} scales for {T} tokens")
    X = _need(x, "int8", 2, what)
    if X.shape != (T, n_in):
        raise TernError(f"{what}: activations of shape [{X.shape[0]}, {X.shape[1]}], expected [{T}, {n_in}]")
    if np.abs(S).max() > 32768:
        raise TernError(f"{what}: scale too large (|s * x| must fit int16)")
    V = S[:, None] * X
    if V.size and (V.min() < -32768 or V.max() > 32767):
        raise TernError(f"{what}: s * x does not fit int16")
    if V.size and int(np.abs(V).max()) * T >= 1 << 31:
        raise TernError(f"{what}: gradient may overflow int32")
    return Record(dx=Tensor(Ed @ W, "int64"), g=Tensor(Ed.T @ V, "int64"))


def bitlinear_grad_dp(w, E, s, x, workers):
    return _grad(w, E, s, x, workers, "bitlinear_grad_dp")


def bitlinear_grad_dp_gpu(w, E, s, x, workers):
    return _grad(w, E, s, x, workers, "bitlinear_grad_dp_gpu")


def ints_trits(v, cols):
    a = trainops.ints(v, "ints_trits")
    cols = trainops.need_int(cols, "ints_trits")
    if cols <= 0 or a.size % cols:
        raise TernError(f"ints_trits: length {a.size} is not a multiple of {cols}")
    bad = a[(a < -1) | (a > 1)]
    if bad.size:
        raise TernError(f"ints_trits: value {int(bad[0])} is not -1, 0 or 1")
    return trainops.from_dense(a.reshape(-1, cols).astype(np.int8))


BUILTINS = {f.__name__: f for f in (bitlinear_grad_dp, bitlinear_grad_dp_gpu, ints_trits)}
