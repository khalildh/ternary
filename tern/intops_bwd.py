"""Interpreter builtins for the integer backward pass (tern/intref_bwd.py; docs/integer_backward.md).

Each builtin converts tern values to numpy int64 arrays and calls the reference, so the
interpreter is the spec by construction; tern/rt_int_bwd.c is the compiled version. Sequences
of vectors are flat ints, back to back; sequence ops take the row width D and the sequence
length T like the training forward (docs/integer_training.md: N = B * T rows, position = row mod T). Several results come back in an `igrads` record
{a, b, c} (unused fields are empty ints); the ternary error quantizer returns an `iterr`
record {e: trits (T x n), s: ints (T), scale: int}.

    ice_bwd(logits, targets, shift)          dlogits (T*V) Q24 = (softmax - onehot) / 2^shift
    ihead_bwd(M, q, a, dlogits)              {a: dh (T*D), b: dE (V*D)}
    iembed_bwd(dE, tokens, dx)               dE + scatter-add of dx at tokens
    inorm_bwd(x, g, dy)                      {a: dx, b: dg}
    isilu_bwd(x, dy, dtable)                 dx
    imul_bwd(a, b, dy, fa, fb)               {a: da, b: db}
    irope_bwd(dy, D, T, n_heads, table)      dx; rows of width D, row r at position r mod T
    iattn_bwd(Q, K, V, dO, D, T, n_heads)    {a: dQ, b: dK, c: dV}; causal per sequence of T rows
    iaddc(a, b)                              sat32(a + b), counted
    isat_count()                             saturations since the last call
    iqerr8(e, T, seed, ctr)                  {a: q int8 (T*n), b: m (T)}
    ierr_rescale(acc, m, wscale)             dx (T*n) Q24
    iqerr3(e, a, seed, ctr)                  {e: trits, s: scales, scale: P}
"""

import numpy as np

from . import intref_bwd as B
from . import intops
from .intops import _call, _embed, arr, need_int
from .runtime import TernError
from .tensors import Record
from .trainops import from_dense



def ints(a):
    """Flat ints (sequences of T vectors are stored back to back)."""
    return intops.ints(np.asarray(a, dtype=np.int64).reshape(-1))


EMPTY = ints(np.zeros(0, np.int64))


def grads(a, b, c=None):
    return Record(a=ints(a), b=ints(b), c=EMPTY if c is None else ints(c))


def rows(name, v, T):
    a = arr(name, v)
    if T <= 0 or len(a) % T:
        raise TernError(f"{name}: length {len(a)} is not a multiple of {T} tokens")
    return a.reshape(T, -1)


def same(name, *xs):
    if len({len(x) for x in xs}) != 1:
        raise TernError(f"{name}: lengths " + ", ".join(str(len(x)) for x in xs))


def ice_bwd(logits, targets, shift):
    t = arr("ice_bwd", targets)
    need_int("ice_bwd", shift)
    L = rows("ice_bwd", logits, len(t))
    if shift < 0 or shift > 16:
        raise TernError("ice_bwd: shift must be in 0..16")
    if t.min() < 0 or t.max() >= L.shape[1]:
        raise TernError("ice_bwd: target out of range")
    return ints(B.ice_bwd(L, t, shift))


def ihead_bwd(M, q, a, dlogits):
    E = _embed(M)
    av = arr("ihead_bwd", a)
    Q = rows("ihead_bwd", q, len(av))
    dl = rows("ihead_bwd", dlogits, len(av))
    if Q.shape[1] != E.q.shape[1] or dl.shape[1] != E.q.shape[0]:
        raise TernError("ihead_bwd: shape mismatch")
    dh, dE = _call("ihead_bwd", B.ihead_bwd, E.q, E.scale, Q, av, dl)
    return grads(dh, dE)


def iembed_bwd(dE, tokens, dx):
    t = arr("iembed_bwd", tokens)
    d = arr("iembed_bwd", dE)
    X = rows("iembed_bwd", dx, len(t))
    if len(d) % X.shape[1] or (len(t) and (t.min() < 0 or t.max() >= len(d) // X.shape[1])):
        raise TernError("iembed_bwd: token out of range")
    return ints(B.iembed_bwd(d.reshape(-1, X.shape[1]), t, X))


def inorm_bwd(x, g, dy):
    gv = arr("inorm_bwd", g)
    xv, dv = arr("inorm_bwd", x), arr("inorm_bwd", dy)
    same("inorm_bwd", xv, dv)
    if not len(gv) or len(xv) % len(gv):
        raise TernError("inorm_bwd: length is not a multiple of the gains'")
    dx, dg = B.inorm_bwd(xv.reshape(-1, len(gv)), gv, dv.reshape(-1, len(gv)))
    return grads(dx, dg)


def isilu_bwd(x, dy, dtable):
    t = arr("isilu_bwd", dtable)
    if len(t) != 65536:
        raise TernError("isilu_bwd: table must have 65536 entries")
    xv, dv = arr("isilu_bwd", x), arr("isilu_bwd", dy)
    same("isilu_bwd", xv, dv)
    return ints(B.isilu_bwd(xv, dv, t))


def imul_bwd(a, b, dy, fa, fb):
    need_int("imul_bwd", fa)
    need_int("imul_bwd", fb)
    if not (0 <= fa <= 62 and 0 <= fb <= 62):
        raise TernError("imul_bwd: shifts must be in 0..62")
    av, bv, dv = arr("imul_bwd", a), arr("imul_bwd", b), arr("imul_bwd", dy)
    same("imul_bwd", av, bv, dv)
    return grads(*B.imul_bwd(av, bv, dv, fa, fb))


def _seq(name, x, D, T):
    a = arr(name, x)
    if D <= 0 or T <= 0 or len(a) % (D * T):
        raise TernError(f"{name}: length {len(a)} is not a multiple of D * T = {D} * {T}")
    return a.reshape(-1, T, D)


def irope_bwd(dy, D, T, n_heads, table):
    for v in (D, T, n_heads):
        need_int("irope_bwd", v)
    d = _seq("irope_bwd", dy, D, T)
    t = arr("irope_bwd", table)
    if n_heads <= 0 or D % n_heads or (D // n_heads) % 2:
        raise TernError("irope_bwd: heads must split the width into even head dims")
    if T * (D // n_heads) > len(t):
        raise TernError("irope_bwd: position beyond the table")
    return ints(B.irope_bwd(d, np.arange(T)[None, :], n_heads, t))


def iattn_bwd(Q, K, V, dO, D, T, n_heads):
    for v in (D, T, n_heads):
        need_int("iattn_bwd", v)
    a = [_seq("iattn_bwd", v, D, T) for v in (Q, K, V, dO)]
    if len({x.shape for x in a}) != 1 or n_heads <= 0 or D % n_heads:
        raise TernError("iattn_bwd: shape mismatch")
    return grads(*B.iattn_bwd(*a, n_heads))


def iaddc(a, b):
    x, y = arr("iaddc", a), arr("iaddc", b)
    same("iaddc", x, y)
    return ints(B.iaddc(x, y))


def isat_count():
    return B.sat_count()


def _err(name, e, T):
    E = rows(name, e, T)
    if E.size and np.abs(E).max() >= 1 << 31:
        raise TernError(f"{name}: errors must fit int32")
    return E


def iqerr8(e, T, seed, ctr):
    for v in (T, seed, ctr):
        need_int("iqerr8", v)
    q, m = B.iqerr8(_err("iqerr8", e, T), seed, ctr)
    return grads(q, m)


def ierr_rescale(acc, m, wscale):
    need_int("ierr_rescale", wscale)
    mv = arr("ierr_rescale", m)
    A = rows("ierr_rescale", acc, len(mv))
    if not 0 <= wscale < 1 << 24 or (mv.size and (mv.min() < 0 or mv.max() >= 1 << 31)):
        raise TernError("ierr_rescale: scale out of range")
    if A.size and np.abs(A).max() >= 1 << 22:
        raise TernError("ierr_rescale: accumulator out of range")
    return ints(B.ierr_rescale(A, mv, wscale))


def iqerr3(e, a, seed, ctr):
    need_int("iqerr3", seed)
    need_int("iqerr3", ctr)
    av = arr("iqerr3", a)
    if av.size and (av.min() < 0 or av.max() >= 1 << 31):
        raise TernError("iqerr3: units out of range")
    tau, s, P = B.iqerr3(_err("iqerr3", e, len(av)), av, seed, ctr)
    return Record(e=from_dense(tau.astype(np.int8)), s=ints(s), scale=int(P))


BUILTINS = {f.__name__: f for f in (ice_bwd, ihead_bwd, iembed_bwd, inorm_bwd, isilu_bwd, imul_bwd, irope_bwd,
                                    iattn_bwd, iaddc, isat_count, iqerr8, ierr_rescale, iqerr3)}
