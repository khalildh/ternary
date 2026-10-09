"""The fused GPU primitives on tensors, for the interpreter (tern/rt_tensor_gpu.c is the compiled version).

The integer trainer written with tensors (examples/int_tensor.tern) calls these where the builtin trainer
calls its fused GPU builtins. Each returns the result in the trainer's dtypes, or "not done" (its first
tensor has 0 rows), and then the caller computes the same integers with tensor ops. Compiled code runs
them on the GPU where that is measured to win; the interpreter has no GPU, so it does them only with
TERN_DEVICE=gpu (as the reference composition of the builtins, so a program's GPU path can be checked
interpreted) and is "not done" otherwise. TERN_METAL_FUSE=0 turns the fused BitLinear ones off, as in
compiled code. Range failures (an input outside what the kernels take, e.g. a rescale accumulator past
2^19) are "not done" as well, never an error.

    tgpu_bitlinear(L, q, a)                  int16 (N, out): ibitlinear_seq of a 16-bit-output BitLinear
    tgpu_bitlinear_res(L, q, a, x)           int32: sat32(x + the 32-bit-output BitLinear)       (ibitlinear_res)
    tgpu_bitlinear_glu(Lg, Lu, q, a, table, s)  {gate, up: int16, g: int32}                   (ibitlinear_glu)
    tgpu_bitlinear_bwd(L, dy, q, a, seed, ctr, dw, prev)  {dx: int64, dw: ints, sat}         (ibitlinear_bwd)
    tgpu_attend(q, k, v, T, H)               {out: int32 (N, D), mx: int32 (N, H), sum: int64 (N, H)}
    tgpu_attn_bwd(q, k, v, dO, T, H)         {dq, dk, dv: int32 (N, D), sat}                  (iattn_bwd)
    tgpu_head_loss(E, ES, q, a, tgt)         {loss, lmx, lsum: int64 (N), dlogits: int64 (N, V)} (ihead_loss)
    tgpu_head_bwd(E, ES, q, a, dl)           {dh: int32 (N, D), de: int64 (V, D), sat}        (ihead_bwd)

(q: the int8 values of a BitLinear / head input in an int64 tensor, a: their int64 units, as the tape's Norm
records; L: the builtin model's BitLinear record, whose packed trits the kernels read; sat: the saturations
counted by the op; the backward's dx (saturated to int32's range) and prev are int64, so a chain of them needs
no conversions.)
"""

import os

import numpy as np

from . import intops_bwd, intops_fused, intops_train
from . import intref as R
from . import intref_bwd as B
from . import intref_train as RT
from .intops import ints
from .runtime import TernError
from .tensor import Tensor
from .tensors import Record

_EMPTY = ints(np.zeros(0, np.int64))


_SKIP = {"n": 0}


def _on(fused=False):
    """Would the GPU take the call? TERN_TGPU_SKIP=k (tests): every k-th such call is "not done", as compiled."""
    if os.environ.get("TERN_DEVICE") != "gpu" or (fused and os.environ.get("TERN_METAL_FUSE") == "0"):
        return False
    k = int(os.environ.get("TERN_TGPU_SKIP", "0") or 0)
    _SKIP["n"] += 1
    return not (k > 0 and _SKIP["n"] % k == 0)


def _np(t):
    return np.ascontiguousarray(t.a, dtype=np.int64)


def _t(a, dtype, shape=None):
    a = np.asarray(a, dtype=np.int64)
    if shape is not None:
        a = a.reshape(shape)
    return Tensor(a.astype(np.dtype(dtype)), dtype)


def _none(dtype, rank=2):
    return Tensor(np.zeros((0,) * rank, dtype=np.dtype(dtype)), dtype)


def _arr(v):
    return np.asarray(v._np if getattr(v, "_np", None) is not None else v.values, dtype=np.int64)


def _norm(q, a):
    return Record(q=ints(_np(q).reshape(-1)), a=ints(_np(a)), rms=_EMPTY)


def _counted(f, *args):
    """f(*args) and the saturations it counted (the builtins' isat_count counter is left as it was)."""
    n0 = B.SAT["n"]
    try:
        r = f(*args)
        return r, B.SAT["n"] - n0
    finally:
        B.SAT["n"] = n0


def tgpu_bitlinear(L, q, a):
    if not _on() or L.fields["bits"] != 16:
        return _none("int16")
    try:
        y = intops_train.ibitlinear_seq(L, _norm(q, a))
    except TernError:
        return _none("int16")
    return _t(_arr(y), "int16", (q.a.shape[0], -1))


def tgpu_bitlinear_res(L, q, a, x):
    if not _on(True) or L.fields["bits"] != 32:
        return _none("int32")
    try:
        y = intops_fused.ibitlinear_res(L, _norm(q, a), ints(_np(x).reshape(-1)))
    except TernError:
        return _none("int32")
    return _t(_arr(y), "int32", x.a.shape)


def tgpu_bitlinear_glu(Lg, Lu, q, a, table, shift):
    if not _on(True) or Lg.fields["bits"] != 16 or Lu.fields["bits"] != 16:
        return Record(gate=_none("int16"), up=_none("int16"), g=_none("int32"))
    try:
        r = intops_fused.ibitlinear_glu(Lg, Lu, _norm(q, a), ints(_np(table)), shift)
    except TernError:
        return Record(gate=_none("int16"), up=_none("int16"), g=_none("int32"))
    shp = (q.a.shape[0], -1)
    f = r.fields
    return Record(gate=_t(_arr(f["a"]), "int16", shp), up=_t(_arr(f["b"]), "int16", shp),
                  g=_t(_arr(f["c"]), "int32", shp))


def tgpu_bitlinear_bwd(L, dy, q, a, seed, ctr, dw, prev):
    if not _on(True):
        return Record(dx=_none("int64"), dw=_EMPTY, sat=0)
    pv = _EMPTY if prev.a.shape[0] == 0 else ints(_np(prev).reshape(-1))
    try:
        r, n = _counted(intops_fused.ibitlinear_bwd, L, ints(_np(dy).reshape(-1)), _norm(q, a), seed, ctr, dw, pv)
    except TernError:
        return Record(dx=_none("int64"), dw=_EMPTY, sat=0)
    return Record(dx=_t(_arr(r.fields["a"]), "int64", (dy.a.shape[0], -1)), dw=r.fields["b"], sat=n)


def tgpu_attend(q, k, v, T, H):
    if not _on():
        return Record(out=_none("int32"), mx=_none("int32"), sum=_none("int64"))
    N, D = q.a.shape
    try:
        r = intops_train.iattend_seq(*(ints(_np(x).reshape(-1)) for x in (q, k, v)), D, T, H)
    except TernError:
        return Record(out=_none("int32"), mx=_none("int32"), sum=_none("int64"))
    f = r.fields
    return Record(out=_t(_arr(f["out"]), "int32", (N, D)), mx=_t(_arr(f["mx"]), "int32", (N, H)),
                  sum=_t(_arr(f["sum"]), "int64", (N, H)))


def tgpu_attn_bwd(q, k, v, dO, T, H):
    if not _on():
        return Record(dq=_none("int32"), dk=_none("int32"), dv=_none("int32"), sat=0)
    N, D = q.a.shape
    try:
        r, n = _counted(intops_bwd.iattn_bwd, *(ints(_np(x).reshape(-1)) for x in (q, k, v, dO)), D, T, H)
    except TernError:
        return Record(dq=_none("int32"), dk=_none("int32"), dv=_none("int32"), sat=0)
    f = r.fields
    return Record(dq=_t(_arr(f["a"]), "int32", (N, D)), dk=_t(_arr(f["b"]), "int32", (N, D)),
                  dv=_t(_arr(f["c"]), "int32", (N, D)), sat=n)


def tgpu_head_loss(E, ES, q, a, tgt):
    t = _np(tgt)
    if not _on() or (t.size and (t.min() < 0 or t.max() >= E.a.shape[0])):
        return Record(loss=_none("int64", 1), lmx=_none("int64", 1), lsum=_none("int64", 1), dlogits=_none("int64"))
    lv, lmx, S, d = RT.loss(R.ihead(E.a.astype(np.int8), _np(ES), _np(q), _np(a), exact=True), t)
    return Record(loss=_t(lv, "int64"), lmx=_t(lmx, "int64"), lsum=_t(S, "int64"), dlogits=_t(d, "int64"))


def tgpu_head_bwd(E, ES, q, a, dl):
    Q, av, d = _np(q), _np(a), _np(dl)
    if (not _on() or av.min(initial=0) < 0 or av.max(initial=0) >= 1 << 24 or np.abs(Q).max(initial=0) > 127
            or np.abs(d).max(initial=0) >= 1 << 31):
        return Record(dh=_none("int32"), de=_none("int64"), sat=0)
    (dh, dE), n = _counted(B.ihead_bwd, E.a.astype(np.int8), _np(ES), Q, av, d)
    return Record(dh=_t(dh, "int32"), de=_t(dE, "int64"), sat=n)


BUILTINS = {f.__name__: f for f in (tgpu_bitlinear, tgpu_bitlinear_res, tgpu_bitlinear_glu, tgpu_bitlinear_bwd,
                                    tgpu_attend, tgpu_attn_bwd, tgpu_head_loss, tgpu_head_bwd)}
