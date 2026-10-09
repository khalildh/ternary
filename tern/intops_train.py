"""Interpreter builtins for the batched integer forward pass (examples/train_forward_int.tern).

Each builtin converts tern values to numpy and calls the reference tern/intref_train.py
(docs/integer_training.md), so the interpreter is the spec by construction; the compiled
versions are in tern/rt_int_train.c. Sequence tensors are flat ints of N = B*T rows.
"""

import numpy as np

from . import intref as R
from . import intref_train as RT
from .intops import Int8Matrix, _call, _embed, arr, need_int
from .intops import ints as _ints
from .runtime import TernError
from .tensors import Record, TritMatrix
from .trainops import dense


def ints(a):
    """A flat tern ints (the cached numpy array must be 1-D too)."""
    return _ints(np.asarray(a, dtype=np.int64).reshape(-1))


def _rows(name, a, n):
    if n <= 0 or a.size == 0 or a.size % n:
        raise TernError(f"{name}: length {a.size} is not a positive multiple of {n}")
    return a.reshape(-1, n)


def iembed_seq(M, tokens):
    E = _embed(M)
    t = arr("iembed_seq", tokens)
    if t.size and (t.min() < 0 or t.max() >= E.q.shape[0]):
        raise TernError("iembed_seq: token out of range")
    return ints(R.iembed(E.q, E.scale, t))


def inorm_seq(x, g):
    ga = arr("inorm_seq", g)
    xa = _rows("inorm_seq", arr("inorm_seq", x), len(ga))
    q, a, rms = RT.inorm(xa, ga)
    return Record(q=ints(q), a=ints(a), rms=ints(rms))


def _weights(L):
    if not isinstance(L, Record) or not isinstance(L.fields.get("w"), TritMatrix):
        raise TernError("ibitlinear_seq: expected an integer BitLinear (load_imodel)")
    w = L.fields["w"]
    if w.arr is not None:  # shared with a ptrit tensor, which tern code may have changed
        return w.arr
    W = getattr(w, "_dense", None)
    if W is None:
        W = w._dense = dense(w)  # model weights are not mutated by the forward
    return W


def ibitlinear_seq(L, h):
    W = _weights(L)
    q = _rows("ibitlinear_seq", arr("ibitlinear_seq", h.fields["q"]), W.shape[1])
    a = arr("ibitlinear_seq", h.fields["a"])
    if len(a) != len(q):
        raise TernError("ibitlinear_seq: one unit per row expected")
    if np.abs(q).max(initial=0) > 127:
        raise TernError("ibitlinear_seq: activations must be int8")
    f = L.fields
    return ints(_call("ibitlinear_seq", R.bitlinear, W, f["scale"], f["shift"], f["bits"], q, a, True))


def _shape(name, size, D, T, n_heads):
    """(B, T, D) of a flat sequence tensor of rows of width D, T tokens per sequence."""
    for v in (D, T, n_heads):
        need_int(name, v)
    if D <= 0 or T <= 0 or n_heads <= 0 or size == 0 or size % (D * T) or D % n_heads:
        raise TernError(f"{name}: bad shape (length {size}, width {D}, T {T}, {n_heads} heads)")
    return size // (D * T), T, D


def irope_seq(x, D, T, n_heads, table):
    xa, t = arr("irope_seq", x), arr("irope_seq", table)
    shp = _shape("irope_seq", xa.size, D, T, n_heads)
    if T * (D // n_heads // 2) * 2 > len(t):
        raise TernError("irope: position beyond the table")
    return ints(R.irope(xa.reshape(shp), np.arange(T), n_heads, t))


def _qkv(name, D, T, n_heads, *xs):
    a = [arr(name, x) for x in xs]
    if any(v.size != a[0].size for v in a):
        raise TernError(f"{name}: q, k, v differ in length")
    shp = _shape(name, a[0].size, D, T, n_heads)
    if any(v.min() < -32768 or v.max() > 32767 for v in a):
        raise TernError(f"{name}: q, k, v must be int16 (Q11)")
    return [v.reshape(shp) for v in a]


def iattend_seq(Q, K, V, D, T, n_heads):
    q, k, v = _qkv("iattend_seq", D, T, n_heads, Q, K, V)
    out, mx, S = RT.attend(q, k, v, n_heads, exact=True)
    return Record(out=ints(out), mx=ints(mx), sum=ints(S))


def iattn_probs(Q, K, A, D, T, n_heads):
    q, k = _qkv("iattn_probs", D, T, n_heads, Q, K)
    B = q.shape[0]
    mx, S = arr("iattn_probs", A.fields["mx"]), arr("iattn_probs", A.fields["sum"])
    if mx.size != B * T * n_heads or S.size != mx.size:
        raise TernError("iattn_probs: statistics do not match")
    return ints(RT.attn_probs(q, k, mx.reshape(B, T, n_heads), S.reshape(B, T, n_heads), n_heads, exact=True))


def ihead_seq(M, h):
    E = _embed(M)
    q = _rows("ihead_seq", arr("ihead_seq", h.fields["q"]), E.q.shape[1])
    a = arr("ihead_seq", h.fields["a"])
    if len(a) != len(q):
        raise TernError("ihead_seq: one unit per row expected")
    if np.abs(q).max(initial=0) > 127:
        raise TernError("ihead: activations must be int8")
    return ints(R.ihead(E.q, E.scale, q, a, exact=True))


def iloss_seq(logits, targets):
    t = arr("iloss_seq", targets)
    lg = arr("iloss_seq", logits)
    if t.size == 0 or lg.size % t.size:
        raise TernError("iloss_seq: logits are not a whole number of rows per target")
    lg = lg.reshape(t.size, -1)
    if t.min() < 0 or t.max() >= lg.shape[1]:
        raise TernError("iloss_seq: target out of range")
    lv, lmx, S, d = RT.loss(lg, t)
    return Record(loss=ints(lv), lmx=ints(lmx), lsum=ints(S), dlogits=ints(d))


def ihead_loss(M, h, targets):
    """iloss_seq(ihead_seq(M, h), targets), fused (the C runtime keeps the logits on the GPU)."""
    E = _embed(M)
    q = _rows("ihead_loss", arr("ihead_loss", h.fields["q"]), E.q.shape[1])
    a = arr("ihead_loss", h.fields["a"])
    t = arr("ihead_loss", targets)
    if len(a) != len(q):
        raise TernError("ihead_loss: one unit per row expected")
    if len(t) != len(q):
        raise TernError("ihead_loss: one target per row expected")
    if np.abs(q).max(initial=0) > 127:
        raise TernError("ihead_loss: activations must be int8")
    if t.min() < 0 or t.max() >= E.q.shape[0]:
        raise TernError("ihead_loss: target out of range")
    lv, lmx, S, d = RT.loss(R.ihead(E.q, E.scale, q, a, exact=True), t)
    return Record(loss=ints(lv), lmx=ints(lmx), lsum=ints(S), dlogits=ints(d.reshape(-1)))


def save_ragged(path, rows):
    if not isinstance(path, str) or not isinstance(rows, list):
        raise TernError("save_ragged(path, list of ints)")
    a = [arr("save_ragged", r) for r in rows]
    np.save(path, np.concatenate([[len(a)], [len(r) for r in a], *a]).astype(np.int64))


def load_ragged(path):
    """Read a save_ragged file back into a list of int64 arrays (Python side only)."""
    z = np.load(path)
    n = int(z[0])
    lens = z[1:1 + n]
    out, o = [], 1 + n
    for ln in lens:
        out.append(z[o:o + ln])
        o += ln
    return out


BUILTINS = {f.__name__: f for f in (iembed_seq, inorm_seq, ibitlinear_seq, irope_seq, iattend_seq, iattn_probs,
                                    ihead_seq, iloss_seq, ihead_loss, save_ragged)}
__all__ = ["BUILTINS", "load_ragged", "Int8Matrix"]
