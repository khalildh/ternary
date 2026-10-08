"""Data-parallel BitLinear training step: interpreter builtins (reference for tern/rt_dp.c).

    bitlinear_backward_dp(W, S, E, s, X, eta, gamma, workers)      dX = W^T E (before the update),
                                                                    then trit_update_fused(W, S, E, s, X, ...)
    bitlinear_backward_dp_gpu(W, S, E, s, X, eta, gamma, workers)  the same (GPU as one more worker)
    ints_trits(v, cols)                                             trits from -1/0/1 ints (inverse of trits_ints)

The compiled runtime splits the tokens across workers and sums their integer gradients
exactly; the result is defined to be the single-worker one, which is what this module
computes (the worker count is only validated). See docs/data_parallel.md.
"""

import numpy as np

from . import trainops
from .runtime import TernError

MAXW = 256


def _check(w, st, E, s, x, eta, gamma, workers, what):
    W = trainops.dense(w)
    if not isinstance(st, trainops.TrainState):
        raise TernError(f"{what}: expected a training state")
    if (st.rows, st.cols) != W.shape:
        raise TernError(f"{what}: state for {st.rows}x{st.cols}, weights {W.shape[0]}x{W.shape[1]}")
    workers = trainops.need_int(workers, what)
    if not 1 <= workers <= MAXW:
        raise TernError(f"{what}: workers must be in [1, {MAXW}]")
    Ed = trainops.dense(E)
    if Ed.shape[1] != W.shape[0]:
        raise TernError(f"{what}: errors have {Ed.shape[1]} outputs, weights {W.shape[0]} rows")
    T, n_in = Ed.shape[0], W.shape[1]
    if T == 0:
        raise TernError(f"{what}: no tokens")
    S = trainops.ints(s, what)
    if S.size != T:
        raise TernError(f"{what}: {S.size} scales for {T} tokens")
    X = trainops.ints(x, what)
    if X.size != T * n_in:
        raise TernError(f"{what}: activations have length {X.size}, expected {T} tokens x {n_in}")
    eta, gamma = trainops.need_int(eta, what), trainops.need_int(gamma, what)
    if not 0 <= eta < 1 << 31:
        raise TernError(f"{what}: eta must be in [0, 2^31)")
    if not 0 <= gamma <= 65536:
        raise TernError(f"{what}: gamma must be in [0, 65536]")
    if X.size and (X.min() < -128 or X.max() > 127):
        raise TernError(f"{what}: activations must be int8")
    if np.abs(S).max() > 32768:
        raise TernError(f"{what}: scale too large (|s * x| must fit int16)")
    V = S[:, None] * X.reshape(T, -1)
    if V.size and (V.min() < -32768 or V.max() > 32767):
        raise TernError(f"{what}: s * x does not fit int16")
    if V.size and int(np.abs(V).max()) * T >= 1 << 31:
        raise TernError(f"{what}: gradient may overflow int32")
    return Ed


def _step(w, st, E, s, x, eta, gamma, workers, what):
    Ed = _check(w, st, E, s, x, eta, gamma, workers, what)
    dx = trainops.matvec_t(w, trainops.out(Ed))  # with the weights before the update
    trainops.trit_update_fused(w, st, E, s, x, eta, gamma)
    return dx


def bitlinear_backward_dp(w, st, E, s, x, eta, gamma, workers):
    return _step(w, st, E, s, x, eta, gamma, workers, "bitlinear_backward_dp")


def bitlinear_backward_dp_gpu(w, st, E, s, x, eta, gamma, workers):
    return _step(w, st, E, s, x, eta, gamma, workers, "bitlinear_backward_dp_gpu")


def ints_trits(v, cols):
    a = trainops.ints(v, "ints_trits")
    cols = trainops.need_int(cols, "ints_trits")
    if cols <= 0 or a.size % cols:
        raise TernError(f"ints_trits: length {a.size} is not a multiple of {cols}")
    bad = a[(a < -1) | (a > 1)]
    if bad.size:
        raise TernError(f"ints_trits: value {int(bad[0])} is not -1, 0 or 1")
    return trainops.from_dense(a.reshape(-1, cols).astype(np.int8))


BUILTINS = {f.__name__: f for f in (bitlinear_backward_dp, bitlinear_backward_dp_gpu, ints_trits)}
