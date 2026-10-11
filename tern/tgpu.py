"""The fused GPU primitives on tensors, for the interpreter (tern/rt_tensor_gpu.c is the compiled version).

The integer trainer written with tensors (examples/int_tensor.tern) calls these where a GPU kernel can do
an op. Each returns the result in the trainer's dtypes, or "not done" (its first tensor has 0 rows; for
tgpu_idot / tgpu_idot16: 0), and then the caller computes the same integers with tensor ops. Compiled
code runs them on the GPU where that is measured to win, or inside a GPU batch; the interpreter has no
GPU, so it does them only with TERN_DEVICE=gpu, computed by the specs (tern/intref.py,
tern/intref_train.py, tern/intref_bwd.py), so a program's GPU path can be checked interpreted, and is
"not done" otherwise. TERN_METAL_FUSE=0 turns the fused BitLinear ones off, as in compiled code. Range
failures (an input outside what the kernels take, e.g. a rescale accumulator past 2^19) are "not done"
as well, never an error.

    tgpu_bitlinear(L, q, a)                  int16 (N, out): the BitLinear forward of a 16-bit-output BitLinear
    tgpu_bitlinear_res(L, q, a, x)           int32: sat32(x + the 32-bit-output BitLinear)
    tgpu_bitlinear_glu(Lg, Lu, q, a, table, s)  {gate, up: int16, g: int32 = sat32(rshr(table[gate] up, s))}
    tgpu_bitlinear_bwd(L, dy, q, a, seed, ctr, dw, prev)  {dx: int64, dw: ints, sat}
    tgpu_attend(q, k, v, T, H)               {out: int32 (N, D), mx: int32 (N, H), sum: int64 (N, H)}
    tgpu_attn_bwd(q, k, v, dO, T, H)         {dq, dk, dv: int32 (N, D), sat}
    tgpu_head_loss(E, ES, q, a, tgt)         {loss, lmx, lsum: int64 (N), dlogits: int64 (N, V)}
    tgpu_head_bwd(E, ES, q, a, dl)           {dh: int32 (N, D), de: int64 (V, D), sat}
  compiled only inside a GPU batch (tern/metal/iops.metal):
    tgpu_norm(x, g)                          {q: int8 (N, n), a, rms: int64 (N), q64: int64 (N, n)}
    tgpu_norm_bwd(x, g, dy)                  {dx: int32 (N, n), dg: int64 (n)}
    tgpu_rope(x, tab, T, H) / tgpu_rope_bwd(dy, tab, T, H)   int16 / int32 (N, D)
    tgpu_addc(a, b)                          int32: sat32(a + b), symmetric, counted
    tgpu_glu_bwd(gate, up, dy, silu, dsilu, fa, fb)  {dgate, dup: int32}: the SwiGLU backward
    tgpu_idot(dst, k, a, b, s) / tgpu_idot16 dst[k] = sum rshr(a_i b_i, s) clamped to +-2^62; 1 (0: not done)
    tgpu_sat32(x)                            int32: x (int64) saturated
    tgpu_trit_update(W, acc, G, P, D, k)     one queued trit update step; 1 (0: not done, always here: the
                                             interpreter's update is examples/trit_update.tern's tensor code)

(q: the int8 values of a BitLinear / head input in an int64 tensor, a: their int64 units, as the tape's Norm
records; L: the builtin model's BitLinear record, whose packed trits the kernels read; sat: the saturations
counted by the op. The batch-only ones count saturations into isat_count()'s counter, as compiled code in a
batch does with every entry's.)
"""

import os

import numpy as np

from . import intref as R
from . import intref_bwd as B
from . import intref_signsgd as PS
from . import intref_train as RT
from .intops import ints
from .runtime import TernError
from .tensor import Tensor
from .tensors import Record, TritMatrix
from .trainops import dense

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


def _counted(f, *args):
    """f(*args) and the saturations it counted (the isat_count counter is left as it was)."""
    n0 = B.SAT["n"]
    try:
        r = f(*args)
        return r, B.SAT["n"] - n0
    finally:
        B.SAT["n"] = n0


def _weights(L):
    """The BitLinear's trits as a dense int8 matrix (cached until a trit update changes them: trainops.set_dense)."""
    w = L.fields.get("w") if isinstance(L, Record) else None
    if not isinstance(w, TritMatrix):
        raise TernError("tgpu: expected an integer BitLinear (load_imodel)")
    if w.arr is not None:  # shared with a ptrit tensor, which tern code may have changed
        return w.arr
    W = getattr(w, "_dense", None)
    if W is None:
        W = w._dense = dense(w)
    return W


def _bitlinear(L, q, a):
    """R.bitlinear with the kernels' range checks (ValueError: not done)."""
    Q, A = _np(q), _np(a)
    if np.abs(Q).max(initial=0) > 127 or Q.shape[1] != _weights(L).shape[1] or len(A) != len(Q):
        raise ValueError("tgpu: operands")
    f = L.fields
    return R.bitlinear(_weights(L), f["scale"], f["shift"], f["bits"], Q, A, exact=True)


def tgpu_bitlinear(L, q, a):
    if not _on() or L.fields["bits"] != 16:
        return _none("int16")
    try:
        return _t(_bitlinear(L, q, a), "int16")
    except ValueError:
        return _none("int16")


def tgpu_bitlinear_res(L, q, a, x):
    if not _on(True) or L.fields["bits"] != 32:
        return _none("int32")
    try:
        return _t(R.iadd(_np(x), _bitlinear(L, q, a)), "int32")
    except ValueError:
        return _none("int32")


def tgpu_bitlinear_glu(Lg, Lu, q, a, table, shift):
    if not _on(True) or Lg.fields["bits"] != 16 or Lu.fields["bits"] != 16:
        return Record(gate=_none("int16"), up=_none("int16"), g=_none("int32"))
    try:
        gate, up = _bitlinear(Lg, q, a), _bitlinear(Lu, q, a)
    except ValueError:
        return Record(gate=_none("int16"), up=_none("int16"), g=_none("int32"))
    return Record(gate=_t(gate, "int16"), up=_t(up, "int16"), g=_t(R.imul(R.isilu(gate, _np(table)), up, shift), "int32"))


def _lin_bwd(L, dy, Q, A, seed, ctr, dw, prev):
    """The BitLinear backward (iqerr8 -> W^T -> ierr_rescale [+ prev], iqerr8w -> int8 outer product)."""
    e = _np(dy)
    if np.abs(e).max(initial=0) >= 1 << 31 or (dw and (A.min(initial=0) < 0 or A.max(initial=0) >= 1 << 31)):
        raise ValueError("tgpu_bitlinear_bwd: range")
    W = _weights(L).astype(np.int64)
    qe, m = B.iqerr8(e, seed, ctr + 1)
    dx = B.ierr_rescale(qe @ W, m, L.fields["scale"])
    if prev.a.shape[0]:
        dx = B.iaddc(_np(prev), dx)
    dW = _EMPTY
    if dw:
        dW = ints((B.iqerr8w(e, A, seed, ctr).T @ Q).reshape(-1))
    return dx, dW


def tgpu_bitlinear_bwd(L, dy, q, a, seed, ctr, dw, prev):
    if not _on(True):
        return Record(dx=_none("int64"), dw=_EMPTY, sat=0)
    try:
        (dx, dW), n = _counted(_lin_bwd, L, dy, _np(q), _np(a), seed, ctr, dw, prev)
    except ValueError:
        return Record(dx=_none("int64"), dw=_EMPTY, sat=0)
    return Record(dx=_t(dx, "int64"), dw=dW, sat=n)


def _bt(x, T):
    """(N, D) rows of N / T sequences -> (B, T, D) int64."""
    a = _np(x)
    return a.reshape(-1, T, a.shape[1])


def _att_ok(q, T, H, *xs):
    N, D = q.a.shape
    return N > 0 and T > 0 and H > 0 and N % T == 0 and D % H == 0 and all(x.a.shape == (N, D) for x in xs)


def tgpu_attend(q, k, v, T, H):
    if not _on() or not _att_ok(q, T, H, k, v):
        return Record(out=_none("int32"), mx=_none("int32"), sum=_none("int64"))
    N, D = q.a.shape
    out, mx, S = RT.attend(_bt(q, T), _bt(k, T), _bt(v, T), H, exact=True)
    return Record(out=_t(out, "int32", (N, D)), mx=_t(mx, "int32", (N, H)), sum=_t(S, "int64", (N, H)))


def tgpu_attn_bwd(q, k, v, dO, T, H):
    if not _on() or not _att_ok(q, T, H, k, v, dO):
        return Record(dq=_none("int32"), dk=_none("int32"), dv=_none("int32"), sat=0)
    N, D = q.a.shape
    (dq, dk, dv), n = _counted(B.iattn_bwd, *(_bt(x, T) for x in (q, k, v, dO)), H)
    return Record(dq=_t(dq, "int32", (N, D)), dk=_t(dk, "int32", (N, D)), dv=_t(dv, "int32", (N, D)), sat=n)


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


# ---- the batch-only entries of compiled code (tern/metal/iops.metal); saturations go to isat_count()


def tgpu_norm(x, g):
    if not _on() or x.a.shape[0] == 0:
        return Record(q=_none("int8"), a=_none("int64", 1), rms=_none("int64", 1), q64=_none("int64"))
    q, a, rms = RT.inorm(_np(x), _np(g))
    return Record(q=_t(q, "int8"), a=_t(a, "int64"), rms=_t(rms, "int64"), q64=_t(q, "int64"))


def tgpu_norm_bwd(x, g, dy):
    if not _on() or x.a.shape[0] == 0:
        return Record(dx=_none("int32"), dg=_none("int64", 1))
    dx, dg = B.inorm_bwd(_np(x), _np(g), _np(dy))
    return Record(dx=_t(dx, "int32"), dg=_t(dg, "int64"))


def _rope(x, tab, T, H, bwd):
    N, D = x.a.shape
    t = _np(tab).reshape(-1)
    if N == 0 or T <= 0 or H <= 0 or N % T or D % H or T * (D // H // 2) * 2 > t.size:
        return None
    pos = np.arange(T)
    if bwd:
        return B.irope_bwd(_bt(x, T), pos, H, t).reshape(N, D)
    return R.irope(_bt(x, T), pos, H, t).reshape(N, D)


def tgpu_rope(x, tab, T, H):
    y = _rope(x, tab, T, H, False) if _on() else None
    return _none("int16") if y is None else _t(y, "int16")


def tgpu_rope_bwd(dy, tab, T, H):
    y = _rope(dy, tab, T, H, True) if _on() else None
    return _none("int32") if y is None else _t(y, "int32")


def tgpu_addc(a, b):
    if not _on() or a.a.shape[0] == 0:
        return _none("int32")
    return _t(B.iaddc(_np(a), _np(b)), "int32")


def tgpu_glu_bwd(gate, up, dy, silu, dsilu, fa, fb):
    if not _on() or gate.a.shape[0] == 0:
        return Record(dgate=_none("int32"), dup=_none("int32"))
    g = _np(gate)
    da, dup = B.imul_bwd(R.isilu(g, _np(silu)), _np(up), _np(dy), fa, fb)
    return Record(dgate=_t(B.isilu_bwd(g, da, _np(dsilu)), "int32"), dup=_t(dup, "int32"))


def _dot_into(dst, k, a, b, shift):
    if not _on() or not 0 <= k < len(dst.values):
        return 0
    dst.values[k] = PS.idot(_np(a).reshape(-1), _np(b).reshape(-1), shift)
    dst.__dict__.pop("_np", None)
    return 1


def tgpu_idot(dst, k, a, b, shift):
    return _dot_into(dst, k, a, b, shift)


def tgpu_idot16(dst, k, a, b, shift):
    return _dot_into(dst, k, a, b, shift)


def tgpu_sat32(x):
    if not _on() or x.a.shape[0] == 0:
        return _none("int32")
    return _t(R.sat(_np(x), 32), "int32")


def tgpu_trit_update(W, acc, G, P, D, k):
    return 0


BUILTINS = {f.__name__: f for f in (tgpu_bitlinear, tgpu_bitlinear_res, tgpu_bitlinear_glu, tgpu_bitlinear_bwd,
                                    tgpu_attend, tgpu_attn_bwd, tgpu_head_loss, tgpu_head_bwd, tgpu_norm,
                                    tgpu_norm_bwd, tgpu_rope, tgpu_rope_bwd, tgpu_addc, tgpu_glu_bwd, tgpu_idot,
                                    tgpu_idot16, tgpu_sat32, tgpu_trit_update)}
