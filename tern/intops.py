"""Interpreter builtins for the integer-only forward pass (examples/forward_int.tern).

Each builtin converts tern values (IntVector, Record, lists) to numpy int64 arrays and calls
the reference in tern/intref.py, so the interpreter is the spec by construction; the compiled
versions are in tern/rt_int.c. Large constant vectors (tables, gains) cache their numpy
array on the IntVector (values of an IntVector are never mutated).
"""

import numpy as np

from . import intref as R
from .runtime import TernError
from .tensors import IntVector, Record, TritMatrix, _mask


class Int8Matrix:
    """The int8 embedding / tied head with its per-row Q32 scales (opaque to programs)."""

    def __init__(self, q, scale):
        self.q, self.scale = np.asarray(q, dtype=np.int8), np.asarray(scale, dtype=np.int64)

    def __repr__(self):
        return f"<int8 matrix {self.q.shape[0]}x{self.q.shape[1]}>"


def arr(name, v):
    if not isinstance(v, IntVector):
        raise TernError(f"{name}() needs ints, got {type(v).__name__}")
    a = getattr(v, "_np", None)
    if a is None or len(a) != len(v.values):
        a = v._np = np.asarray(v.values, dtype=np.int64)
    return a


def ints(a):
    v = IntVector(np.asarray(a, dtype=np.int64).tolist())
    v._np = np.asarray(a, dtype=np.int64)
    return v


def need_int(name, v):
    if type(v) is not int:
        raise TernError(f"{name}() needs an int, got {type(v).__name__}")
    return v


def _call(name, f, *args):
    try:
        return f(*args)
    except ValueError as e:
        raise TernError(str(e)) from None


def load_imodel(path):
    """Read an integer model (phase0/check_forward_int.py) into records:
    n_heads, layers[i].{attn_norm, q, k, v, o, attn_subln, mlp_norm, gate, up, down, mlp_subln},
    norm, rope, silu, embed; each BitLinear is {w: trits, scale, shift, bits} (ints)."""
    if not isinstance(path, str):
        raise TernError("load_imodel() needs a path")
    z = np.load(path)

    def lin(p):
        codes = z[p + ".codes"]
        return Record(w=TritMatrix([(_mask(r == 1), _mask(r == -1)) for r in codes], codes.shape[1]),
                      scale=int(z[p + ".scale"]), shift=int(z[p + ".shift"]), bits=int(z[p + ".bits"]))

    layers = []
    for i in range(int(z["n_layers"])):
        p = f"layers.{i}."
        layers.append(Record(**{k: ints(z[p + k]) for k in R.LAYER_NORMS},
                             **{k: lin(p + k) for k in R.LAYER_LINEARS}))
    return Record(n_heads=int(z["n_heads"]), layers=layers, norm=ints(z["norm"]), rope=ints(z["rope"]),
                  silu=ints(z["silu"]), embed=Int8Matrix(z["embed.q"], z["embed.scale"]))


def _embed(M):
    if not isinstance(M, Record) or not isinstance(M.fields.get("embed"), Int8Matrix):
        raise TernError("expected an integer model (load_imodel)")
    return M.fields["embed"]


def iembed(M, token):
    E = _embed(M)
    need_int("iembed", token)
    if not 0 <= token < E.q.shape[0]:
        raise TernError("iembed: token out of range")
    return ints(R.iembed(E.q, E.scale, token))


def inorm(x, g):
    xa, ga = arr("inorm", x), arr("inorm", g)
    if len(xa) != len(ga):
        raise TernError(f"inorm: lengths {len(xa)} and {len(ga)}")
    q, a = R.inorm(xa, ga)
    return Record(ints=ints(q), scale=int(a))


def irescale(acc, c, shift, bits):
    for v in (c, shift, bits):
        need_int("irescale", v)
    return ints(_call("irescale", R.irescale, arr("irescale", acc), np.int64(c), shift, bits))


def irope(x, pos, n_heads, table):
    need_int("irope", pos)
    need_int("irope", n_heads)
    xa, t = arr("irope", x), arr("irope", table)
    half = len(xa) // n_heads // 2
    if pos < 0 or (pos + 1) * half * 2 > len(t):
        raise TernError("irope: position beyond the table")
    return ints(R.irope(xa, pos, n_heads, t))


def iattend(q, keys, values, n_heads):
    need_int("iattend", n_heads)
    if not isinstance(keys, list) or not isinstance(values, list) or len(keys) != len(values) or not keys:
        raise TernError("iattend: need as many values as keys (at least one)")
    K = np.stack([arr("iattend", k) for k in keys])
    V = np.stack([arr("iattend", v) for v in values])
    return ints(R.iattend(arr("iattend", q), K, V, n_heads, exact=True))


def isilu(x, table):
    t = arr("isilu", table)
    if len(t) != 65536:
        raise TernError("isilu: table must have 65536 entries")
    return ints(R.isilu(arr("isilu", x), t))


def imul(a, b, shift):
    need_int("imul", shift)
    x, y = arr("imul", a), arr("imul", b)
    if len(x) != len(y):
        raise TernError(f"imul: lengths {len(x)} and {len(y)}")
    return ints(R.imul(x, y, shift))


def iadd(a, b):
    x, y = arr("iadd", a), arr("iadd", b)
    if len(x) != len(y):
        raise TernError(f"iadd: lengths {len(x)} and {len(y)}")
    return ints(R.iadd(x, y))


def ihead(M, x):
    E = _embed(M)
    if not isinstance(x, Record) or "ints" not in x.fields:
        raise TernError("ihead() needs the result of inorm")
    q = arr("ihead", x.fields["ints"])
    if len(q) != E.q.shape[1]:
        raise TernError("ihead: shape mismatch")
    return ints(R.ihead(E.q, E.scale, q, x.fields["scale"], exact=True))


def iargmax(x):
    return int(np.argmax(arr("iargmax", x)))


def save_int_rows(path, rows):
    if not isinstance(path, str) or not isinstance(rows, list):
        raise TernError("save_int_rows(path, list of ints)")
    np.save(path, np.stack([arr("save_int_rows", r) for r in rows]) if rows else np.zeros((0, 0), np.int64))


BUILTINS = {f.__name__: f for f in (load_imodel, iembed, inorm, irescale, irope, iattend, isilu, imul, iadd,
                                    ihead, iargmax, save_int_rows)}
