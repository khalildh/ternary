"""Interpreter builtins for the integer update of non-ternary parameters (tern/intref_params.py).

Everything is an `ints` vector, updated in place (like the trit update updates its trits):

    pstate(groups, seed)                 normalizer + PRNG state for one tensor (groups = rows for
                                         an embedding, 1 for a fixed-point tensor)
    param_update(P, M, E, S, G, hp)      one step; returns the number of clipped values
        P   values: int8 embedding (rows x cols, flat) or a Qf fixed-point tensor
        M   2-trit momentum (-4..4), same length as P (rule lion; may be empty for sr)
        E   per-row Q32 scales of an embedding, or empty for a fixed-point tensor
        S   the pstate vector
        G   integer gradient, same length as P (|G| < 2^31)
        hp  [rule (0 = sr, 1 = lion), f, lr, lrwd, eta, b1, b2]   (f unused for an embedding), optionally
            followed by [nolag, gmul]: nolag = 1 makes the normalizer include this step (no lag),
            gmul (Q16, 0..2^16) multiplies the gradient first (global clipping); default [0, 65536]

pstate layout: [t, c, seed, n_clip, n_up, n_down, r2_lo(0), r2_hi(0), r2_lo(1), ...] where r2 is
an unsigned 128-bit running mean square (Q8) split in two 64-bit words, stored as signed int64
bit patterns (seed likewise). tern/rt_int_params.c is the compiled version, bit-exact.
"""

import numpy as np

from . import intref_params as R
from .runtime import TernError
from .tensors import IntVector

HDR = 6
U64 = (1 << 64) - 1


def _s64(u):
    u &= U64
    return u - (1 << 64) if u >> 63 else u


def _ints(v, what):
    if not isinstance(v, IntVector):
        raise TernError(f"{what}: expected ints")
    return v.values


def _set(v, a):
    v.values[:] = [int(x) for x in np.asarray(a).reshape(-1)]
    if hasattr(v, "_np"):
        del v._np


def pstate(groups, seed):
    if type(groups) is not int or type(seed) is not int or groups < 1:
        raise TernError("pstate(groups >= 1, seed)")
    return IntVector([0, 0, seed, 0, 0, 0] + [0, 0] * groups)


def param_update(P, M, E, S, G, hp):
    p, m, e, s, g, h = (_ints(v, "param_update") for v in (P, M, E, S, G, hp))
    if len(h) not in (7, 9):
        raise TernError("param_update: hp = [rule, f, lr, lrwd, eta, b1, b2] or [..., nolag, gmul]")
    rule, f, lr, lrwd, eta, b1, b2 = h[:7]
    nolag, gmul = h[7:] if len(h) == 9 else (0, 1 << 16)
    if nolag not in (0, 1):
        raise TernError("param_update: nolag must be 0 or 1")
    if rule not in (0, 1):
        raise TernError("param_update: rule must be 0 (sr) or 1 (lion)")
    rows = len(e)
    groups = rows or 1
    if len(s) != HDR + 2 * groups:
        raise TernError(f"param_update: state for {(len(s) - HDR) // 2} groups, expected {groups}")
    if len(g) != len(p) or not p:
        raise TernError("param_update: gradient and values must have the same (non-zero) length")
    if rule == 1 and len(m) != len(p):
        raise TernError("param_update: momentum must have the values' length")
    if rows and len(p) % rows:
        raise TernError("param_update: values are not rows x cols")
    try:
        Pa = np.asarray(p, dtype=np.int64)
        st = R.ParamState(Pa.reshape(rows, -1) if rows else Pa, s[2] & U64, rule=("sr", "lion")[rule],
                          f=None if rows else f, e=np.asarray(e, dtype=np.int64) if rows else None)
        if rule == 1:
            ma = np.asarray(m, dtype=np.int64)
            if np.abs(ma).max(initial=0) > R.MLEV:
                raise ValueError("momentum must be in -4..4")
            st.m = ma.astype(np.int8).reshape(st.P.shape)
        st.t, st.norm.c = s[0], s[1]
        st.norm.r2 = [(s[HDR + 2 * k] & U64) | ((s[HDR + 2 * k + 1] & U64) << 64) for k in range(groups)]
        clips = R.update(st, np.asarray(g, dtype=np.int64).reshape(st.P.shape), lr, lrwd, eta, b1, b2,
                         lag=nolag == 0, gmul=gmul)
    except ValueError as err:
        raise TernError(f"param_update: {err}") from None
    _set(P, st.P)
    if rule == 1:
        _set(M, st.m)
    if rows:
        _set(E, st.e)
    words = []
    for r2 in st.norm.r2:
        words += [_s64(r2), _s64(r2 >> 64)]
    S.values[:] = [st.t, st.norm.c, s[2], s[3] + clips, s[4] + st.n_up, s[5] + st.n_down] + words
    return clips


BUILTINS = {f.__name__: f for f in (pstate, param_update)}
