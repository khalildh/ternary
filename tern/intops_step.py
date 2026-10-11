"""Interpreter builtins for the float-free trainer (examples/int_tensor_trainer.tern, docs/integer_trainer.md).

They call the reference (tern/intref_signsgd.py, numpy); tern/rt_int_step.c is the compiled
version, bit for bit.

    load_u16(path, start, count)        ints: `count` uint16 tokens from element `start` of a raw file
    u16_len(path)                       number of uint16 elements in the file
    idot(a, b, shift)                   sum rshr(a_i b_i, shift), clamped to +-2^62
    iupd_embed(M, dE, rate, seed, ctr)  placeholder embedding update (in place); changed values
    iupd_gain(g, dg, step)              placeholder gain update (in place on the ints); changed gains
    iupd_scale(L, dot, step)            placeholder BitLinear scale update (in place); the new scale
    save_imodel(path, M)                the model as a load_imodel .npz; returns the number of arrays
    iembed_get(M) / iembed_put(M, q, e) the embedding as ints {a: int8 values, b: row scales}, and back
    iset_scale(L, v)                    a BitLinear's scale, clamped to [1, 2^24)
    isat_count()                        saturations counted since the last call (GPU batches in compiled code)
    save_ragged(path, rows)             a list of ints as one int64 .npy (load_ragged reads it back)
    gpu_batch_begin() / gpu_batch_end() no-ops (no GPU in the interpreter)
"""

import os

import numpy as np

from . import intref as R
from . import intref_bwd as IB
from . import intref_signsgd as PU
from .intops import Int8Matrix, _call, _embed, arr, need_int
from .runtime import TernError
from .tensors import IntVector, Record, TritMatrix
from .trainops import dense


def _ints(a):
    a = np.asarray(a, dtype=np.int64).reshape(-1)
    v = IntVector(a.tolist())
    v._np = a
    return v


def load_u16(path, start, count):
    if not isinstance(path, str):
        raise TernError("load_u16(path, start, count)")
    need_int("load_u16", start)
    need_int("load_u16", count)
    n = os.path.getsize(path) // 2 if os.path.exists(path) else -1
    if n < 0:
        raise TernError(f"load_u16: cannot open {path}")
    if start < 0 or count < 0 or start + count > n:
        raise TernError(f"load_u16: elements {start}..{start + count} outside the file ({n})")
    return _ints(np.fromfile(path, dtype="<u2", count=count, offset=2 * start))


def u16_len(path):
    if not isinstance(path, str) or not os.path.exists(path):
        raise TernError(f"u16_len: cannot open {path}")
    return os.path.getsize(path) // 2


def idot(a, b, shift):
    need_int("idot", shift)
    return _call("idot", PU.idot, arr("idot", a), arr("idot", b), shift)


def gpu_batch_begin():
    """Opens a GPU batch: the compiled runtime queues the batch-aware builtins (tern/rt_gpu_batch.m).
    Here (and with TERN_DEVICE=cpu) it does nothing: the results are the same."""
    return None


def gpu_batch_end():
    """Runs the queued work and closes the batch (compiled runtime); nothing here."""
    return None


def iupd_embed(M, dE, rate, seed, ctr):
    E = _embed(M)
    for v in (rate, seed, ctr):
        need_int("iupd_embed", v)
    d = arr("iupd_embed", dE)
    if d.size != E.q.size:
        raise TernError(f"iupd_embed: gradient length {d.size}, embedding {E.q.size}")
    return _call("iupd_embed", PU.iupd_embed, E.q, d, rate, seed, ctr)


def iupd_gain(g, dg, step):
    need_int("iupd_gain", step)
    ga, da = arr("iupd_gain", g).copy(), arr("iupd_gain", dg)
    if ga.size != da.size:
        raise TernError(f"iupd_gain: lengths {ga.size} and {da.size}")
    n = _call("iupd_gain", PU.iupd_gain, ga, da, step)
    g.values[:] = ga.tolist()  # in place: the model record holds this vector
    g._np = ga
    return n


def iupd_scale(L, dot, step):
    if not isinstance(L, Record) or not isinstance(L.fields.get("w"), TritMatrix):
        raise TernError("iupd_scale: expected an integer BitLinear (load_imodel)")
    need_int("iupd_scale", dot)
    need_int("iupd_scale", step)
    L.fields["scale"] = _call("iupd_scale", PU.iupd_scale, L.fields["scale"], dot, step)
    return L.fields["scale"]


def imodel_dict(M):
    """The integer model record as the dict of arrays load_imodel reads (int64, int8 codes / embedding)."""
    E = _embed(M)
    f = M.fields
    m = {"n_layers": np.array(len(f["layers"]), np.int64), "n_heads": np.array(f["n_heads"], np.int64),
         "embed.q": np.asarray(E.q, np.int8), "embed.scale": np.asarray(E.scale, np.int64)}
    for k in ("norm", "rope", "silu"):
        m[k] = arr("save_imodel", f[k]).astype(np.int64)
    for i, L in enumerate(f["layers"]):
        for k in R.LAYER_NORMS:
            m[f"layers.{i}.{k}"] = arr("save_imodel", L.fields[k]).astype(np.int64)
        for k in R.LAYER_LINEARS:
            b = L.fields[k].fields
            m[f"layers.{i}.{k}.codes"] = dense(b["w"]).astype(np.int8)
            for s in ("scale", "shift", "bits"):
                m[f"layers.{i}.{k}.{s}"] = np.array(b[s], np.int64)
    return m


def save_imodel(path, M):
    if not isinstance(path, str):
        raise TernError("save_imodel(path, model)")
    m = imodel_dict(M)
    np.savez(path, **m)
    return len(m)


def iembed_get(M):
    E = _embed(M)
    return Record(a=_ints(E.q.astype(np.int64)), b=_ints(E.scale), c=_ints(np.zeros(0, np.int64)))


def iembed_put(M, q, e):
    E = _embed(M)
    qa, ea = np.asarray(q.values, np.int64), np.asarray(e.values, np.int64)
    if qa.size != E.q.size or ea.size != E.scale.size:
        raise TernError("iembed_put: shapes do not match the embedding")
    if np.abs(qa).max(initial=0) > 127 or ea.min(initial=1) < 1 or ea.max(initial=0) >= 1 << 40:
        raise TernError("iembed_put: values must be int8 and row scales in [1, 2^40)")
    E.q[...] = qa.reshape(E.q.shape)
    E.scale[...] = ea
    return int(qa.size)


def iset_scale(L, v):
    from .intref_trainstep import clamp_scale

    if not isinstance(L, Record) or not isinstance(L.fields.get("w"), TritMatrix):
        raise TernError("iset_scale: expected an integer BitLinear (load_imodel)")
    need_int("iset_scale", v)
    L.fields["scale"] = clamp_scale(v)
    return L.fields["scale"]


def isat_count():
    """Saturations counted since the last call (in compiled code: by the kernels of GPU batches; the interpreter's
    references count into the same counter, tern/intref_bwd.py SAT)."""
    return IB.sat_count()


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


BUILTINS = {f.__name__: f for f in (load_u16, u16_len, idot, iupd_embed, iupd_gain, iupd_scale, save_imodel,
                                    iembed_get, iembed_put, iset_scale, isat_count, save_ragged, gpu_batch_begin,
                                    gpu_batch_end)}
__all__ = ["BUILTINS", "Int8Matrix", "imodel_dict", "load_ragged"]
