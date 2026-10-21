"""First-class tensors (`tensor[dtype, rank]`): the interpreter's reference semantics.

tern/rt_tensor.c implements the same operations for compiled code, bit for bit; this file is
the spec (docs/LANGUAGE.md "Tensors" is the prose version). A Tensor wraps a numpy array (which
may be a view: indexing, slices, transpose and reshape of contiguous data share storage, as in
the C runtime) and its tern dtype name.

dtypes and overflow (integers are computed exactly in int64, then brought back to the dtype):
  trit                -1 / 0 / +1, one int8 per element; saturating (+ - * clamp to [-1, 1]);
                      & | rot as on trits
  ptrit               the same trits stored packed in the matmul kernels' layout (compiled: 3 per byte,
                      rows interleaved in blocks of 64; here: an int8 array like trit). Rank 1 or 2.
                      Indexing, slices, transpose (views), element / row / whole assignment (assign),
                      cast, to_trits (a whole matrix: shared storage), packed(w) (shares w's storage),
                      `@`, shape, len, print and save_tensor read it as it is; every other operation reads
                      a ptrit operand as a trit copy and gives trit results (cast back to pack).
  int8 int16 int32    saturating: results clamp to the dtype's range
  int64               wrapping (two's complement), like C / numpy
  int128              wrapping, for exact wide sums (tsum(cast(x, "int128"))) and the scalar
                      arithmetic on them (+ - * / floordiv shifts isqrt bitlen min max compare
                      where tsum tmax tmin); no @, float / qN casts, files. Stored as Python
                      ints in an object array here, __int128 in the C runtime
  qN (N = 1..31)      fixed point: int32 storage, value = raw / 2^N, saturating;
                      a * b = sat32(rshr(a b, N)), a / b = sat32(round(a 2^N / b))
  float32 float64     IEEE 754 in that precision (no fused multiply-add)
Integer `/` rounds to nearest, ties toward zero (as tern ints); floordiv floors.
A scalar operand is first cast to the tensor's dtype (cast rules below), then broadcast.

Fixed evaluation orders (results never depend on the thread count): float sums and float
matmul are left folds over the reduced index ((x0 + x1) + x2 ...); integer sums wrap mod 2^64
so any order gives the same bits; max / min / argmax keep the first of equal values and only
replace on a strict > / < (so NaN is skipped unless it is first).
"""

import ctypes
import math
import zipfile
from functools import lru_cache

import numpy as np

from . import storage
from .runtime import Trit, TernError, trit, truth, wrap

I64 = np.int64
FLOATS = ("float32", "float64")
INTS = ("trit", "ptrit", "int8", "int16", "int32", "int64")
NP = {"trit": np.int8, "ptrit": np.int8, "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
      "float32": np.float32, "float64": np.float64, "int128": object}
RANGE = {"trit": (-1, 1), "ptrit": (-1, 1), "int8": (-128, 127), "int16": (-32768, 32767),
         "int32": (-(1 << 31), (1 << 31) - 1), "int64": (-(1 << 63), (1 << 63) - 1), "int128": (-(1 << 127), (1 << 127) - 1)}
W = "int128"  # the wide dtype: object arrays of Python ints, wrapped to 128 bits
MAX_RANK = 6
SHOW_MAX = 64  # elements printed; larger tensors print their dtype and shape only
# dtype codes shared with tern/rt_tensor.c and the compiler (qN is 32 + N)
CODES = {"trit": 0, "int8": 1, "int16": 2, "int32": 3, "int64": 4, "float32": 5, "float64": 6, "int128": 7, "ptrit": 8}


def qbits(dtype):
    """N for a qN dtype, else None."""
    if dtype[:1] == "q" and dtype[1:].isdigit() and 1 <= int(dtype[1:]) <= 31 and str(int(dtype[1:])) == dtype[1:]:
        return int(dtype[1:])
    return None


def is_dtype(d):
    return d in NP or qbits(d) is not None


def code(d):
    return CODES[d] if d in CODES else 32 + qbits(d)


def np_dtype(d):
    return NP.get(d, np.int32)


def is_float(d):
    return d in FLOATS


def int_like(d):
    return not is_float(d)


def rng(d):
    return RANGE.get(d, RANGE["int32"])


def check_dtype(d, what):
    if not isinstance(d, str) or not is_dtype(d):
        raise TernError(f"{what}: unknown dtype {d!r} (trit, ptrit, int8, int16, int32, int64, int128, q1..q31, float32, "
                        f"float64)")
    return d


def unpk(x):
    """A ptrit operand as the trit tensor every operation that is not layout-aware reads: a copy (as the
    compiled runtime decodes the packed layout), so no result of such an operation aliases the ptrit."""
    if isinstance(x, Tensor) and x.dtype == "ptrit":
        return Tensor(x.a.copy(), "trit")
    return x


def _ptrit_rank(r, what):
    if not 1 <= r <= 2:
        raise TernError(f"{what}: a ptrit tensor has rank 1 or 2, got {r}")


# ------------------------------------------------------------------ int128 (exact wide integers)


def _w(x):
    """A Python int wrapped to signed 128 bits (two's complement)."""
    return ((x + (1 << 127)) & ((1 << 128) - 1)) - (1 << 127)


_wvec = np.frompyfunc(_w, 1, 1)


def _wa(a):
    """An integer array (any dtype, int128 included) as an object array of Python ints."""
    a = np.asarray(a)
    if a.dtype == object:
        return a
    return a.astype(I64).astype(object)


def _wfresh(v):
    """A new contiguous int128 tensor of Python int values (wrapped)."""
    v = np.asarray(v, dtype=object)
    out = np.empty(v.shape, dtype=object)
    out[...] = _wvec(v) if v.ndim else _w(int(v))
    return Tensor(out, W)


def _no_wide(t, what):
    if t.dtype == W:
        raise TernError(f"{what} is not defined on int128 tensors")
    return t


def _wide_cast_ok(src, dst):
    if (src == W or dst == W) and (is_float(src) or is_float(dst) or qbits(src) or qbits(dst)):
        raise TernError(f"cast(): int128 converts only to and from the integer dtypes (trit, int8 ... int64), got {src} to "
                        f"{dst}")


class Tensor:
    __slots__ = ("a", "dtype")

    def __init__(self, a, dtype):
        self.a, self.dtype = a, dtype

    @property
    def rank(self):
        return self.a.ndim

    def __str__(self):
        shape = "[" + ", ".join(str(n) for n in self.a.shape) + "]"
        if self.a.size > SHOW_MAX:
            return f"<tensor {self.dtype} {shape}>"
        return f"<tensor {self.dtype} {shape}: {_show(self.a, self.dtype)}>"

    __repr__ = __str__


def type_name(t):
    return f"tensor[{t.dtype}, {t.rank}]"


def _show(a, dtype):
    if not isinstance(a, np.ndarray) or a.ndim == 0:
        return repr(float(a)) if is_float(dtype) else str(int(a))
    return "[" + ", ".join(_show(x, dtype) for x in a) + "]"


def _need(x, what):
    if not isinstance(x, Tensor):
        from .interp import type_name as tn
        raise TernError(f"{what} needs a tensor, got {tn(x)}")
    return x


def _need_int(x, what):
    if type(x) is not int:
        from .interp import type_name as tn
        raise TernError(f"{what} needs an int, got {tn(x)}")
    return x


def _fresh(values, dtype):
    """A new contiguous tensor holding int64 / float values already in the dtype's range."""
    return Tensor(np.ascontiguousarray(np.asarray(values).astype(np_dtype(dtype))), dtype)


# ------------------------------------------------------------------ integer helpers


def _sat(v, dtype):
    """int64 values (or Python ints in an object array) brought into dtype: clamp or wrap."""
    if dtype == W:
        return _wvec(np.asarray(v, dtype=object))
    if dtype == "int64":
        if v.dtype == object:
            return np.array([((int(x) + (1 << 63)) % (1 << 64)) - (1 << 63) for x in v.ravel()], dtype=I64).reshape(v.shape)
        return v.astype(I64)
    lo, hi = rng(dtype)
    if v.dtype == object:
        return np.array([min(max(int(x), lo), hi) for x in v.ravel()], dtype=I64).reshape(v.shape)
    return np.clip(v, lo, hi)


def rshr_raw(v, s):
    """Round-half-up arithmetic right shift (v + 2^(s-1)) >> s of int64 v, computed without
    overflow; s = 0 is v, s >= 64 is 0. s must be >= 0."""
    v = np.asarray(v, dtype=I64)
    s = np.asarray(s, dtype=I64)
    if s.size and s.min() < 0:
        raise TernError(f"rshr: negative shift {int(s.min())}")
    sc = np.minimum(s, 63)
    out = (v >> sc) + ((v >> np.maximum(sc - 1, 0)) & 1)
    out = np.where(s == 0, v, out)
    return np.where(s >= 64, 0, out).astype(I64)


def _shl_raw(v, s, dtype):
    v = np.asarray(v, dtype=I64)
    s = np.asarray(s, dtype=I64)
    if s.size and s.min() < 0:
        raise TernError(f"shl: negative shift {int(s.min())}")
    if dtype == "int64":
        out = np.left_shift(v, np.minimum(s, 63))
        return np.where(s >= 64, 0, out).astype(I64)
    sc = np.minimum(s, 32)  # |v| < 2^31, so v << 32 still fits int64
    return _sat(np.left_shift(v, sc), dtype)


def _bdiv(a, b):
    """Round-to-nearest (ties toward zero) quotient of Python ints."""
    if b == 0:
        raise TernError("division by zero")
    q, r = divmod(abs(a), abs(b))
    if 2 * r > abs(b):
        q += 1
    return q if (a < 0) == (b < 0) else -q


def _fdiv(a, b):
    if b == 0:
        raise TernError("division by zero")
    return a // b


def _round_div(a, b):
    """Round-to-nearest (ties toward zero) int64 quotient, vectorized (no int64 extremes)."""
    q = (np.abs(a) // np.abs(b)) * np.sign(a) * np.sign(b)
    r = np.abs(a) - np.abs(q) * np.abs(b)
    return q + np.where(2 * r > np.abs(b), np.sign(a) * np.sign(b), 0)


def _vdiv(a, b, scalar_f, vector_f):
    """a op b over int64 arrays: vectorized unless an operand is near the int64 limits (exact Python ints there)."""
    if b.size and not b.all():
        raise TernError("division by zero")
    big = I64(1) << 62
    if a.size and (np.abs(a).max(initial=0) >= big or np.abs(b).max(initial=0) >= big or a.min() == np.iinfo(I64).min
                   or b.min() == np.iinfo(I64).min):
        return _objmap(scalar_f, a, b)
    return vector_f(a, b)


def _objmap(f, a, b):
    a, b = np.broadcast_arrays(np.asarray(a, dtype=I64), np.asarray(b, dtype=I64))
    out = np.empty(a.shape, dtype=object)
    for i, (x, y) in enumerate(zip(a.ravel().tolist(), b.ravel().tolist())):
        out.flat[i] = f(x, y)
    return out


# ------------------------------------------------------------------ casts


def cast_array(a, src, dst):
    """Values of array a (dtype src) converted to dst: integers saturate (int64 wraps only in
    arithmetic, a cast into int64 saturates from floats), floats round half to even, qN
    conversions shift by the difference of fraction bits (right shifts round half up)."""
    if src == dst:
        return a.copy()
    if src == W or dst == W:
        _wide_cast_ok(src, dst)
        v = _wa(a)
        if dst == W:
            return v.copy()
        lo, hi = rng(dst)
        return np.array([min(max(int(x), lo), hi) for x in v.ravel()], dtype=np_dtype(dst)).reshape(v.shape)
    if is_float(src):
        x = a.astype(np.float64)
        if is_float(dst):
            return x.astype(np_dtype(dst))
        if np.isnan(x).any():
            raise TernError("cast: cannot convert nan to an integer dtype")
        n = qbits(dst) or 0
        y = np.rint(x * (2.0 ** n))
        lo, hi = rng(dst)
        big = y >= 9.223372036854775808e18
        small = y <= -9.223372036854775808e18
        mid = np.where(big | small, 0.0, y).astype(I64)
        v = np.where(big, hi, np.where(small, lo, np.clip(mid, lo, hi)))
        return v.astype(np_dtype(dst))
    v = a.astype(I64)
    ns = qbits(src) or 0
    if is_float(dst):
        x = v.astype(np.float64) * (2.0 ** -ns) if ns else v
        return x.astype(np_dtype(dst))
    nd = qbits(dst) or 0
    if nd > ns:  # into a qN (int32): saturating, so clamping first changes nothing
        v = _shl_raw(np.clip(v, *RANGE["int32"]), nd - ns, dst)
    elif nd < ns:
        v = rshr_raw(v, ns - nd)
    lo, hi = rng(dst)
    return np.clip(v, lo, hi).astype(np_dtype(dst))


def scalar_array(x, dtype, what):
    """A tern scalar as a 0-d array of dtype (the cast rules)."""
    if isinstance(x, Trit):
        x = x.v
    if type(x) is float:
        if not is_float(dtype):
            if dtype == W:
                raise TernError(f"{what} between a {dtype} tensor and float")
            if np.isnan(x):
                raise TernError(f"{what}: cannot convert nan to {dtype}")
            return cast_array(np.array(x), "float64", dtype)
        return np.array(x, dtype=np_dtype(dtype))
    if type(x) is int:
        if is_float(dtype):
            return np.array(x, dtype=I64).astype(np_dtype(dtype))
        if dtype == W:
            return np.array(x, dtype=object)
        n = qbits(dtype) or 0
        lo, hi = rng(dtype)
        return np.array(min(max(x * (1 << n), lo), hi), dtype=np_dtype(dtype))
    from .interp import type_name as tn
    raise TernError(f"{what} between a {dtype} tensor and {tn(x)}")


def _operand(x, dtype, what):
    if isinstance(x, Tensor):
        if x.dtype != dtype:
            raise TernError(f"{what} between tensor[{dtype}, _] and {type_name(x)}: dtypes differ (convert with cast)")
        return x.a
    return scalar_array(x, dtype, what)


def _broadcast_shape(shapes, what):
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError:
        raise TernError(f"{what}: shapes {' and '.join(_fmt_shape(s) for s in shapes)} do not broadcast") from None


def _fmt_shape(s):
    return "[" + ", ".join(str(n) for n in s) + "]"


# ------------------------------------------------------------------ elementwise


def binary(op, x, y):
    """x op y for + - * / & | (at least one operand a tensor), and == / != on two tensors."""
    what = f"'{op}'"
    if op not in ("==", "!=", "@"):
        x, y = unpk(x), unpk(y)
    t = x if isinstance(x, Tensor) else y
    d = t.dtype
    if op in ("==", "!="):
        if not (isinstance(x, Tensor) and isinstance(y, Tensor)) or x.dtype != y.dtype:
            from .interp import type_name as tn
            raise TernError(f"'{op}' between {tn(x)} and {tn(y)}")
        same = x.a.shape == y.a.shape and bool(np.array_equal(x.a, y.a))
        return truth(same == (op == "=="))
    if op == "@":
        if not (isinstance(x, Tensor) and isinstance(y, Tensor)):
            from .interp import type_name as tn
            raise TernError(f"'@' between {tn(x)} and {tn(y)}")
        return matmul(x, y)
    a, b = _operand(x, d, what), _operand(y, d, what)
    shape = _broadcast_shape([a.shape, b.shape], what)
    if op in ("&", "|"):
        if d != "trit":
            raise TernError(f"{what} on tensors needs dtype trit, got {d}")
        return _fresh(np.broadcast_to(np.minimum(a, b) if op == "&" else np.maximum(a, b), shape), d)
    if op not in ("+", "-", "*", "/"):
        raise TernError(f"{what} is not defined on tensors")
    if d == W:
        a, b = np.broadcast_to(_wa(a), shape), np.broadcast_to(_wa(b), shape)
        if op == "/":
            if any(y == 0 for y in b.ravel()):
                raise TernError("division by zero")
            return _wfresh(np.frompyfunc(_bdiv, 2, 1)(a, b))
        return _wfresh({"+": np.add, "-": np.subtract, "*": np.multiply}[op](a, b))
    if is_float(d):
        with np.errstate(all="ignore"):
            r = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}[op](a, b)
        return _fresh(np.broadcast_to(r, shape), d)
    a, b = np.broadcast_to(a.astype(I64), shape), np.broadcast_to(b.astype(I64), shape)
    n = qbits(d)
    if op == "/":
        if n:
            r = _objmap(lambda p, q: _bdiv(p << n, q), a, b)
        else:
            r = _vdiv(a, b, _bdiv, _round_div)
        return _fresh(_sat(r, d), d)
    r = {"+": np.add, "-": np.subtract, "*": np.multiply}[op](a, b)  # int64: wraps, others exact
    if op == "*" and n:
        r = rshr_raw(r, n)
    return _fresh(_sat(r, d), d)


def unary(op, t):
    t = unpk(t)
    d = t.dtype
    if op == "rot":
        if d != "trit":
            raise TernError(f"'rot' on tensors needs dtype trit, got {d}")
        return _fresh((t.a.astype(I64) + 2) % 3 - 1, d)
    if is_float(d):
        return _fresh(-t.a, d)
    if d == W:
        return _wfresh(-t.a)
    return _fresh(_sat(-t.a.astype(I64), d), d)


def t_abs(t):
    d = t.dtype
    if is_float(d):
        return _fresh(np.abs(t.a), d)
    if d == W:
        return _wfresh(np.abs(t.a))
    return _fresh(_sat(np.abs(t.a.astype(I64)), d), d)


def t_sign(t):
    d = t.dtype
    if qbits(d):
        raise TernError(f"sign() is not defined on {d} tensors")
    if is_float(d):
        a = t.a
        return _fresh(np.where(a > 0, 1, np.where(a < 0, -1, a)).astype(np_dtype(d)), d)
    if d == W:
        return _wfresh(np.frompyfunc(lambda x: (x > 0) - (x < 0), 1, 1)(t.a))
    return _fresh(np.sign(t.a.astype(I64)), d)


def t_minmax(name, x, y):
    t = x if isinstance(x, Tensor) else y
    d = t.dtype
    a, b = _operand(x, d, f"{name}()"), _operand(y, d, f"{name}()")
    shape = _broadcast_shape([a.shape, b.shape], f"{name}()")
    r = np.where(b < a, b, a) if name == "min" else np.where(b > a, b, a)
    return _fresh(np.broadcast_to(r, shape), d)


def clamp(t, lo, hi):
    _need(t, "clamp()")
    d = t.dtype
    lo_, hi_ = scalar_array(lo, d, "clamp()"), scalar_array(hi, d, "clamp()")
    a = t.a
    a = np.where(lo_ > a, lo_, a)
    a = np.where(hi_ < a, hi_, a)
    return _fresh(a, d)


def _shift_amount(s, what):
    if isinstance(s, Tensor):
        if not int_like(s.dtype):
            raise TernError(f"{what}: the shift must be an int or an integer tensor")
        if s.dtype == W:  # saturated to int64 (the same shifts)
            return cast_array(s.a, W, "int64")
        return s.a.astype(I64)
    return np.asarray(_need_int(s, what), dtype=I64)


def _no_negative_shift(sa, what):
    if sa.size and sa.min() < 0:
        raise TernError(f"{what}: negative shift {int(sa.min())}")


def rshr(t, s):
    _need(t, "rshr()")
    if not int_like(t.dtype):
        raise TernError(f"rshr() needs an integer tensor, got {type_name(t)}")
    sa = _shift_amount(s, "rshr()")
    shape = _broadcast_shape([t.a.shape, sa.shape], "rshr()")
    if t.dtype == W:
        _no_negative_shift(sa, "rshr")
        f = np.frompyfunc(lambda v, k: v if k == 0 else 0 if k >= 128 else (v >> k) + ((v >> (k - 1)) & 1), 2, 1)
        return _wfresh(f(np.broadcast_to(t.a, shape), np.broadcast_to(sa.astype(object), shape)))
    return _fresh(_sat(np.broadcast_to(rshr_raw(t.a, sa), shape), t.dtype), t.dtype)


def shl(t, s):
    _need(t, "shl()")
    if not int_like(t.dtype):
        raise TernError(f"shl() needs an integer tensor, got {type_name(t)}")
    sa = _shift_amount(s, "shl()")
    shape = _broadcast_shape([t.a.shape, sa.shape], "shl()")
    if t.dtype == W:
        _no_negative_shift(sa, "shl")
        f = np.frompyfunc(lambda v, k: 0 if k >= 128 else v << k, 2, 1)
        return _wfresh(f(np.broadcast_to(t.a, shape), np.broadcast_to(sa.astype(object), shape)))
    return _fresh(np.broadcast_to(_shl_raw(t.a, sa, t.dtype), shape), t.dtype)


def floordiv(x, y):
    t = x if isinstance(x, Tensor) else _need(y, "floordiv()")
    d = t.dtype
    if not int_like(d):
        raise TernError(f"floordiv() needs integer tensors, got {type_name(t)}")
    a, b = _operand(x, d, "floordiv()"), _operand(y, d, "floordiv()")
    shape = _broadcast_shape([a.shape, b.shape], "floordiv()")
    if d == W:
        a, b = np.broadcast_to(_wa(a), shape), np.broadcast_to(_wa(b), shape)
        if any(v == 0 for v in b.ravel()):
            raise TernError("division by zero")
        return _wfresh(np.floor_divide(a, b))
    a, b = np.broadcast_to(a.astype(I64), shape), np.broadcast_to(b.astype(I64), shape)
    return _fresh(_sat(_vdiv(a, b, _fdiv, np.floor_divide), d), d)


def take(table, idx):
    _need(table, "take()")
    _need(idx, "take()")
    if not int_like(idx.dtype) or idx.dtype == W:
        raise TernError(f"take(): indices must be an integer tensor (not int128), got {type_name(idx)}")
    if idx.rank + table.rank - 1 > MAX_RANK:
        raise TernError(f"take(): result rank above {MAX_RANK}")
    i = idx.a.astype(I64)
    n = table.a.shape[0]
    if i.size and (i.min() < 0 or i.max() >= n):
        bad = int(i.min()) if i.min() < 0 else int(i.max())
        raise TernError(f"take(): index {bad} out of range for length {n}")
    return _fresh(table.a[i], table.dtype)


def cast(t, dtype):
    _need(t, "cast()")
    check_dtype(dtype, "cast()")
    if dtype == "ptrit":
        _ptrit_rank(t.rank, "cast()")
    return Tensor(np.ascontiguousarray(cast_array(t.a, t.dtype, dtype)), dtype)


def _key(seed, ctr):
    from .intref_bwd import prng_key
    return prng_key(seed, ctr)


def _rnd(shape, seed, ctr):
    from .intref_bwd import rnd32
    return rnd32(np.arange(int(np.prod(shape))).reshape(shape), _key(seed, ctr)).astype(I64)


def cast_sr(t, dtype, seed, ctr):
    """Stochastic rounding of a float tensor into an integer dtype: floor(x 2^N) + 1 with
    probability frac (u = rnd32(i, key(seed, ctr)) / 2^32 < frac, i the flat element index)."""
    _need(t, "cast_sr()")
    check_dtype(dtype, "cast_sr()")
    _need_int(seed, "cast_sr()")
    _need_int(ctr, "cast_sr()")
    if not is_float(t.dtype) or is_float(dtype) or dtype == W:
        raise TernError(f"cast_sr() converts a float tensor to an integer dtype, got {type_name(t)} to {dtype}")
    x = t.a.astype(np.float64)
    if np.isnan(x).any():
        raise TernError("cast_sr: cannot convert nan to an integer dtype")
    y = x * (2.0 ** (qbits(dtype) or 0))
    f = np.floor(y)
    r = _rnd(x.shape, seed, ctr).astype(np.float64)
    y = f + (r < (y - f) * 4294967296.0)
    y = np.where(np.isinf(x), x, y)
    return Tensor(np.ascontiguousarray(_float_to(y, dtype)), dtype)


def _float_to(y, dtype):
    lo, hi = rng(dtype)
    big = y >= 9.223372036854775808e18
    small = y <= -9.223372036854775808e18
    mid = np.where(big | small, 0.0, y).astype(I64)
    return np.where(big, hi, np.where(small, lo, np.clip(mid, lo, hi))).astype(np_dtype(dtype))


def rshr_sr(t, s, seed, ctr):
    """Stochastic right shift: (v + (rnd32(i, key) >> (32 - s))) >> s, 0 <= s <= 32."""
    _need(t, "rshr_sr()")
    for v in (s, seed, ctr):
        _need_int(v, "rshr_sr()")
    if not int_like(t.dtype):
        raise TernError(f"rshr_sr() needs an integer tensor, got {type_name(t)}")
    _no_wide(t, "rshr_sr()")
    if not 0 <= s <= 32:
        raise TernError(f"rshr_sr: shift {s} is not in 0..32")
    v = t.a.astype(I64)
    if s == 0:
        return _fresh(v, t.dtype)
    r = _rnd(v.shape, seed, ctr) >> (32 - s)
    return _fresh(_sat((v + r) >> s, t.dtype), t.dtype)


# ------------------------------------------------------------------ comparisons, where, isqrt, bitlen


CMPS = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal, "eq": np.equal,
        "ne": np.not_equal}


def _cmp_operand(x, d, what):
    """An operand of a comparison as int64 / float64 values. A scalar is compared exactly (it is not
    saturated into the dtype; for qN an int is the value, i.e. raw v 2^N as in the cast rules)."""
    if isinstance(x, Tensor):
        if x.dtype != d:
            raise TernError(f"{what} between tensor[{d}, _] and {type_name(x)}: dtypes differ (convert with cast)")
        return x.a.astype(np.float64) if is_float(d) else _wa(x.a) if d == W else x.a.astype(I64)
    if isinstance(x, Trit):
        x = x.v
    if is_float(d):
        if type(x) is not float:
            from .interp import type_name as tn
            raise TernError(f"{what} between a {d} tensor and {tn(x)}")
        return np.asarray(x, dtype=np.float64)
    if type(x) is not int:
        from .interp import type_name as tn
        raise TernError(f"{what} between a {d} tensor and {tn(x)}")
    if qbits(d):
        return scalar_array(x, d, what).astype(I64)
    return np.asarray(x, dtype=I64)


def compare(name, x, y):
    """lt / le / gt / ge / eq / ne elementwise: a trit tensor, 1 where the comparison holds, else 0.
    Values are compared exactly (floats in double: a nan is unequal to everything)."""
    what = f"{name}()"
    t = x if isinstance(x, Tensor) else _need(y, what)
    d = t.dtype
    a, b = _cmp_operand(x, d, what), _cmp_operand(y, d, what)
    shape = _broadcast_shape([a.shape, b.shape], what)
    return _fresh(np.broadcast_to(CMPS[name](a, b), shape).astype(np.int8), "trit")


def where(m, x, y):
    """where(mask, a, b): a where the (integer) mask is nonzero, else b; mask, a and b broadcast. a or b
    may be a scalar of the element type (cast to the dtype)."""
    _need(m, "where()")
    if not int_like(m.dtype):
        raise TernError(f"where(): the mask must be an integer tensor, got {type_name(m)}")
    t = x if isinstance(x, Tensor) else y if isinstance(y, Tensor) else None
    if t is None:
        raise TernError("where(): one of the two values must be a tensor")
    d = t.dtype
    a, b = _operand(x, d, "where()"), _operand(y, d, "where()")
    shape = _broadcast_shape([_broadcast_shape([m.a.shape, a.shape], "where()"), b.shape], "where()")
    return _fresh(np.broadcast_to(np.where(m.a != 0, a, b), shape), d)


def isqrt_raw(v):
    """floor(sqrt(v)) of int64 v >= 0, exact."""
    v = np.asarray(v, dtype=I64)
    u = v.astype(np.uint64)
    r = np.sqrt(v.astype(np.float64)).astype(np.uint64)
    for _ in range(4):  # the float root is within one of the integer root
        r = np.where(r * r > u, r - np.uint64(1), r)
        r = np.where((r + np.uint64(1)) * (r + np.uint64(1)) <= u, r + np.uint64(1), r)
    return r.astype(I64)


def t_isqrt(t):
    """Integer square root (floor) of every element; negative elements are an error."""
    _need(t, "isqrt()")
    if not int_like(t.dtype):
        raise TernError(f"isqrt() needs an integer tensor, got {type_name(t)}")
    if t.dtype == W:
        lo = min(t.a.ravel(), default=0)
        if lo < 0:
            raise TernError(f"isqrt: negative argument {lo}")
        return _wfresh(np.frompyfunc(math.isqrt, 1, 1)(t.a))
    v = t.a.astype(I64)
    if v.size and v.min() < 0:
        raise TernError(f"isqrt: negative argument {int(v.min())}")
    return _fresh(isqrt_raw(v), t.dtype)


def bitlen_raw(v):
    """Bits of |v| (0 for 0, 64 for the int64 minimum), int64."""
    a = np.asarray(v, dtype=I64)
    a = np.where(a < 0, np.uint64(0) - a.astype(np.uint64), a.astype(np.uint64))
    n = np.zeros(a.shape, dtype=I64)
    for k in (32, 16, 8, 4, 2, 1):
        big = a >= (np.uint64(1) << np.uint64(k))
        n += np.where(big, k, 0)
        a = np.where(big, a >> np.uint64(k), a)
    return n + (a > 0)


def t_bitlen(t):
    """Number of bits of each |element| (0 for 0): bitlen(x) = k with 2^(k-1) <= |x| < 2^k."""
    _need(t, "bitlen()")
    if not int_like(t.dtype):
        raise TernError(f"bitlen() needs an integer tensor, got {type_name(t)}")
    if t.dtype == W:
        return _wfresh(np.frompyfunc(lambda x: abs(x).bit_length(), 1, 1)(t.a))
    return _fresh(_sat(bitlen_raw(t.a), t.dtype), t.dtype)


IEXP_CAP = 41 * 45426  # -d beyond 41 ln2 (Q16): exp underflows to 0 in Q30


def iexp_raw(d):
    """exp(d / 2^16) in Q30 for int64 d <= 0, the integer exponential of docs/integer_spec.md (intref.iexp):
    d = r - z ln2 with z = (-d) // LN2_S, a cubic in r, then rshr by z (0 for z > 40)."""
    from .intref import iexp
    return iexp(np.maximum(np.asarray(d, dtype=I64), -IEXP_CAP))


def t_iexp(t):
    """iexp(t): exp(t / 2^16) in Q30 of every element t <= 0 (a positive element is an error)."""
    _need(t, "iexp()")
    if not int_like(t.dtype):
        raise TernError(f"iexp() needs an integer tensor, got {type_name(t)}")
    _no_wide(t, "iexp()")
    v = t.a.astype(I64)
    if v.size and v.max() > 0:
        raise TernError(f"iexp: positive argument {int(v.max())}")
    return _fresh(_sat(iexp_raw(v), t.dtype), t.dtype)


def scatter_add(t, idx, src):
    """A copy of t with src's rows added at the rows idx (repeats add up): the inverse of take.
    shape(src) = shape(idx) + shape(t)[1..]. Integer sums are exact in int64 (wrapping), stored with the
    dtype's saturation once at the end; float rows are added in index order (rounded at every add)."""
    _need(t, "scatter_add()")
    _need(idx, "scatter_add()")
    _need(src, "scatter_add()")
    _no_wide(t, "scatter_add()")
    if idx.dtype == W:
        raise TernError(f"scatter_add(): indices must be an integer tensor (not int128), got {type_name(idx)}")
    if not int_like(idx.dtype):
        raise TernError(f"scatter_add(): indices must be an integer tensor, got {type_name(idx)}")
    if src.dtype != t.dtype:
        raise TernError(f"scatter_add() between {type_name(t)} and {type_name(src)}: dtypes differ (convert with cast)")
    want = tuple(idx.a.shape) + tuple(t.a.shape[1:])
    if tuple(src.a.shape) != want:
        raise TernError(f"scatter_add(): src has shape {_fmt_shape(src.a.shape)}, expected {_fmt_shape(want)} "
                        f"(shape(idx) + shape(t)[1..])")
    i = idx.a.astype(I64).reshape(-1)
    n = t.a.shape[0]
    if i.size and (i.min() < 0 or i.max() >= n):
        bad = int(i.min()) if i.min() < 0 else int(i.max())
        raise TernError(f"scatter_add(): index {bad} out of range for length {n}")
    rows = src.a.reshape((i.size,) + t.a.shape[1:])
    if is_float(t.dtype):
        out = np.array(t.a, copy=True)
        for k, r in enumerate(i.tolist()):
            out[r] = out[r] + rows[k]
        return _fresh(out, t.dtype)
    acc = t.a.astype(I64)
    with np.errstate(over="ignore"):
        np.add.at(acc, i, rows.astype(I64))
    return _fresh(_sat(acc, t.dtype), t.dtype)


def _wsum_args(name, table, idx, w):
    _need(table, f"{name}()")
    _need(idx, f"{name}()")
    _need(w, f"{name}()")
    if not int_like(table.dtype) or table.dtype == W or table.rank != 2:
        raise TernError(f"{name}(): the table must be a rank-2 integer tensor (not int128), got {type_name(table)}")
    for what, t in (("indices", idx), ("weights", w)):
        if not int_like(t.dtype) or t.dtype == W or t.rank != 2:
            raise TernError(f"{name}(): {what} must be a rank-2 integer tensor (not int128), got {type_name(t)}")
    if tuple(idx.a.shape) != tuple(w.a.shape):
        raise TernError(f"{name}(): indices {_fmt_shape(idx.a.shape)} and weights {_fmt_shape(w.a.shape)} "
                        f"differ in shape")
    i = idx.a.astype(I64)
    n = table.a.shape[0]
    if i.size and (i.min() < 0 or i.max() >= n):
        bad = int(i.min()) if i.min() < 0 else int(i.max())
        raise TernError(f"{name}(): index {bad} out of range for length {n}")
    return i, w.a.astype(I64)


def take_wsum(table, idx, w):
    """Weighted sums of gathered rows: out[b] = sum_k w[b, k] * table[idx[b, k]], an int64 (B, n) tensor
    (exact, wrapping). The sparse read of a triadic memory: take() and a product without the copy."""
    i, wv = _wsum_args("take_wsum", table, idx, w)
    rows = table.a[i].astype(I64)                                   # (B, K, n): only the gathered rows
    with np.errstate(over="ignore"):
        out = (wv[:, :, None] * rows).sum(axis=1, dtype=I64)
    return _fresh(out.reshape(i.shape[0], table.a.shape[1]), "int64")


def scatter_wadd(t, idx, w, src):
    """A copy of t with w[b, k] * src[b] added to row idx[b, k] for every (b, k) (repeats add up): integer
    sums exact in int64 (wrapping), stored with t's saturation once at the end. The sparse write of a
    triadic memory: scatter_add() of weighted rows without building them."""
    i, wv = _wsum_args("scatter_wadd", t, idx, w)
    _need(src, "scatter_wadd()")
    if not int_like(src.dtype) or src.dtype == W or src.rank != 2:
        raise TernError(f"scatter_wadd(): src must be a rank-2 integer tensor (not int128), got {type_name(src)}")
    want = (i.shape[0], t.a.shape[1])
    if tuple(src.a.shape) != want:
        raise TernError(f"scatter_wadd(): src has shape {_fmt_shape(src.a.shape)}, expected {_fmt_shape(want)} "
                        f"(rows of idx, columns of t)")
    # Only the touched rows are widened, summed and saturated (the others are already in range): a sparse write
    # into a large table costs its rows, not the table.
    out = np.array(t.a, copy=True, order="C")
    touched, at = np.unique(i.reshape(-1), return_inverse=True)
    acc = out[touched].astype(I64)
    with np.errstate(over="ignore"):
        contrib = wv[:, :, None] * src.a.astype(I64)[:, None, :]      # (B, K, n)
        np.add.at(acc, at.reshape(-1), contrib.reshape(-1, want[1]))
    out[touched] = _sat(acc, t.dtype)
    return _fresh(out, t.dtype)


def topk(t, k):
    """Indices (int64, shape (..., k)) of the k largest elements over the last axis, largest first; equal
    values in index order. Integer tensors (not int128); 0 <= k <= the last dimension."""
    _need(t, "topk()")
    if not int_like(t.dtype) or t.dtype == W:
        raise TernError(f"topk(): needs an integer tensor (not int128), got {type_name(t)}")
    if t.rank < 1:
        raise TernError("topk(): needs a tensor of rank >= 1")
    n = t.a.shape[-1]
    if not 0 <= k <= n:
        raise TernError(f"topk(): k = {k} outside 0..{n}")
    a = t.a.astype(I64)
    cols = np.broadcast_to(np.arange(n, dtype=I64), a.shape)
    order = np.lexsort((cols, ~a), axis=-1)             # ~a = -a - 1: descending without overflow
    return _fresh(np.ascontiguousarray(order[..., :k]).astype(I64), "int64")


def rand32(shape, seed, ctr):
    """Uniform 32-bit integers (int64 in [0, 2^32)) from the counter-based PRNG of the integer trainer:
    element i (row-major) is lowbias32((i + key) mod 2^32), key = prng_key(seed, ctr)."""
    if not isinstance(shape, list) or not 1 <= len(shape) <= MAX_RANK:
        raise TernError(f"rand32(): the shape must be a list of 1..{MAX_RANK} ints")
    for n in shape:
        if type(n) is not int or n < 0:
            raise TernError(f"rand32(): bad dimension {n!r}")
    _need_int(seed, "rand32()")
    _need_int(ctr, "rand32()")
    return Tensor(np.ascontiguousarray(_rnd(tuple(shape), seed, ctr)), "int64")


def rand32_at(idx, seed, ctr):
    """rand32's stream at the given flat element indices: element i is lowbias32((idx[i] + key) mod 2^32), key =
    prng_key(seed, ctr), an int64 tensor of idx's shape (take(reshape(rand32([n], seed, ctr), ...), idx) for idx in
    0..n-1, without making the n draws)."""
    _need(idx, "rand32_at()")
    _need_int(seed, "rand32_at()")
    _need_int(ctr, "rand32_at()")
    if not int_like(idx.dtype) or idx.dtype == W:
        raise TernError(f"rand32_at(): indices must be an integer tensor (not int128), got {type_name(idx)}")
    from .intref_bwd import rnd32
    i = idx.a.astype(I64) & np.int64(0xFFFFFFFF)
    return _fresh(np.ascontiguousarray(rnd32(i, _key(seed, ctr)).astype(I64)), "int64")


# ------------------------------------------------------------------ reductions (last axis)


def _scalar(v, dtype):
    if dtype in ("trit", "ptrit"):
        return trit(int(v))
    if is_float(dtype):
        return float(v)
    return wrap(int(v))


def _reduced(r, dtype):
    if r.ndim == 0:
        return _scalar(r, dtype)
    return _fresh(r, dtype)


def tsum(t):
    _need(t, "tsum()")
    a = t.a
    if is_float(t.dtype):
        r = np.cumsum(a, axis=-1, dtype=a.dtype)[..., -1] if a.shape[-1] else np.zeros(a.shape[:-1], a.dtype)
        return _reduced(r, t.dtype)
    if t.dtype == W:  # exact sums wrapped to 128 bits
        r = np.zeros(a.shape[:-1], dtype=object)
        r[...] = np.sum(a, axis=-1) if a.shape[-1] else 0
        return _reduced(_wvec(r) if r.ndim else np.array(_w(int(r)), dtype=object), W)
    return _reduced(a.astype(I64).sum(axis=-1, dtype=I64), "int64")


def _extreme(t, name):
    _need(t, f"{name}()")
    a = t.a
    n = a.shape[-1]
    if n == 0:
        raise TernError(f"{name}() of an empty tensor")
    if not is_float(t.dtype) and t.dtype != W:  # no nan: numpy's first max / min is the same
        if name == "targmax":
            return np.argmax(a, axis=-1).astype(I64), "int64"
        return (a.max(axis=-1) if name == "tmax" else a.min(axis=-1)), t.dtype
    m = a[..., 0].copy()
    k = np.zeros(a.shape[:-1], dtype=I64)
    for j in range(1, n):
        x = a[..., j]
        better = x > m if name in ("tmax", "targmax") else x < m
        m = np.where(better, x, m)
        k = np.where(better, j, k)
    return (k, "int64") if name == "targmax" else (m, t.dtype)


def tmax(t):
    return _reduced(*_extreme(t, "tmax"))


def tmin(t):
    return _reduced(*_extreme(t, "tmin"))


def targmax(t):
    return _reduced(*_extreme(t, "targmax"))


# ------------------------------------------------------------------ matmul


def matmul_dtype(da, db):
    """The result dtype of a @ b, or None if not allowed."""
    if da in INTS and db in INTS:
        return "int64"
    if is_float(da) and da == db:
        return da
    return None


def matmul(x, y):
    d = matmul_dtype(x.dtype, y.dtype)
    if d is None:
        raise TernError(f"'@' between {type_name(x)} and {type_name(y)} (integer dtypes give int64; "
                        f"floats need the same dtype; cast qN first)")
    a, b = x.a, y.a
    ka = a.shape[-1]
    kb = b.shape[0] if b.ndim == 1 else b.shape[-2]
    if ka != kb:
        raise TernError(f"'@': shapes {_fmt_shape(a.shape)} and {_fmt_shape(b.shape)} do not match")
    if a.ndim > 2 or b.ndim > 2:
        la = a.shape[:-2] if a.ndim >= 2 else ()
        lb = b.shape[:-2] if b.ndim >= 2 else ()
        _broadcast_shape([la, lb], "'@'")
    if d == "int64":
        r = np.matmul(a.astype(I64), b.astype(I64))
    else:
        a2 = a[None, :] if a.ndim == 1 else a
        b2 = b[:, None] if b.ndim == 1 else b
        if ka == 0:
            r = np.zeros(np.broadcast_shapes(a2.shape[:-1] + (1,), b2.shape[:-2] + (1,) + b2.shape[-1:]), a.dtype)
            r = np.matmul(np.zeros(a2.shape, a.dtype), np.zeros(b2.shape, a.dtype))
        else:
            r = a2[..., :, 0:1] * b2[..., 0:1, :]
            for k in range(1, ka):
                r = r + a2[..., :, k:k + 1] * b2[..., k:k + 1, :]
        if a.ndim == 1:
            r = r[..., 0, :]
        if b.ndim == 1:
            r = r[..., 0]
    return _reduced(np.asarray(r), d)


# ------------------------------------------------------------------ construction and shape


def _list_values(xs, depth, what):
    """Nested list of ints / floats / trits -> (nested python list, shape)."""
    if not isinstance(xs, list):
        raise TernError(f"{what}: expected a list")
    if depth == 1:
        out = []
        for v in xs:
            if isinstance(v, Trit):
                v = v.v
            if type(v) not in (int, float):
                from .interp import type_name as tn
                raise TernError(f"{what}: elements must be int, float or trit, got {tn(v)}")
            out.append(v)
        return out, (len(xs),)
    rows, shape = [], None
    for x in xs:
        r, s = _list_values(x, depth - 1, what)
        if shape is not None and s != shape:
            raise TernError(f"{what}: rows of different lengths")
        shape = s
        rows.append(r)
    if shape is None:
        shape = (0,) * (depth - 1)
    return rows, (len(xs), *shape)


def _depth(xs):
    d = 0
    while isinstance(xs, list):
        d += 1
        if not xs:
            break
        xs = xs[0]
    return d


def make(xs, dtype):
    """tensor(xs, dtype): from a list (rank 1), a list of lists (rank 2), ..."""
    check_dtype(dtype, "tensor()")
    depth = _depth(xs)
    if not 1 <= depth <= MAX_RANK:
        raise TernError(f"tensor(): expected nested lists of rank 1..{MAX_RANK}")
    if dtype == "ptrit":
        _ptrit_rank(depth, "tensor()")
    vals, shape = _list_values(xs, depth, "tensor()")
    flat = np.asarray(vals, dtype=object).reshape(-1) if vals else np.zeros(0, dtype=object)
    out = np.empty(len(flat), dtype=np_dtype(dtype))
    for i, v in enumerate(flat.tolist()):
        out[i] = scalar_array(v, dtype, "tensor()")[()]
    return Tensor(out.reshape(shape).copy() if dtype == "ptrit" else out.reshape(shape), dtype)


def zeros(dtype, shape):
    check_dtype(dtype, "zeros()")
    if not isinstance(shape, list) or not 1 <= len(shape) <= MAX_RANK:
        raise TernError(f"zeros(): the shape must be a list of 1..{MAX_RANK} ints")
    for n in shape:
        if type(n) is not int or n < 0:
            raise TernError(f"zeros(): bad dimension {n!r}")
    if dtype == "ptrit":
        _ptrit_rank(len(shape), "zeros()")
    return Tensor(np.zeros(shape, dtype=np_dtype(dtype)), dtype)


def tensor_of(v):
    from . import tensors as TS
    from .tvec import TVec
    if isinstance(v, TS.IntVector):
        return Tensor(np.array(v.values, dtype=I64), "int64")
    if isinstance(v, TS.FloatVector):
        return Tensor(v.data.astype(np.float64).copy(), "float64")
    if isinstance(v, TS.TritMatrix):
        return Tensor(v.arr.copy() if v.arr is not None else _trit_rows(v), "trit")
    if isinstance(v, TVec):
        return Tensor(np.array([v.get(i) for i in range(v.len)], dtype=np.int8), "trit")
    from .interp import type_name as tn
    raise TernError(f"tensor_of() needs ints, floats, trits or a tvec, got {tn(v)}")


def _trit_rows(w):
    out = np.zeros((len(w.rows), w.cols), dtype=np.int8)
    for r, (p, n) in enumerate(w.rows):
        for j in range(w.cols):
            out[r, j] = ((p >> j) & 1) - ((n >> j) & 1)
    return out


def to_ints(t):
    from . import tensors as TS
    _need(t, "to_ints()")
    if not int_like(t.dtype):
        raise TernError(f"to_ints() needs an integer tensor, got {type_name(t)}")
    _no_wide(t, "to_ints()")
    return TS.IntVector(wrap(int(x)) for x in t.a.reshape(-1).tolist())


def to_floats(t):
    from . import tensors as TS
    _need(t, "to_floats()")
    if not is_float(t.dtype):
        raise TernError(f"to_floats() needs a float tensor, got {type_name(t)}")
    return TS.FloatVector(t.a.reshape(-1).astype(np.float64))


def _whole(t):
    """Does t cover a whole ptrit matrix, not transposed (itself, or a view of all of it: p[0..rows],
    transpose(transpose(p)))? Its storage is then the kernel-layout matrix itself (compiled), so to_trits
    shares it. (Every ptrit array is created owning its memory: zeros, tensor, cast, load_tensor, packed.)"""
    root = t.a
    while isinstance(root.base, np.ndarray):
        root = root.base
    return (t.rank == 2 and t.a.shape == root.shape and t.a.flags.c_contiguous
            and t.a.__array_interface__["data"][0] == root.__array_interface__["data"][0])


def to_trits(t):
    from . import tensors as TS
    _need(t, "to_trits()")
    if t.dtype == "ptrit" and t.rank == 2:
        a = t.a if _whole(t) else np.ascontiguousarray(t.a).copy()
        return TS.TritMatrix(None, a.shape[1], a)
    if t.dtype in ("trit", "ptrit") and t.rank == 1:  # a tvec (a copy)
        from .tvec import TVec
        v = t.a.tolist()
        return TVec(len(v), sum(1 << j for j, x in enumerate(v) if x > 0), sum(1 << j for j, x in enumerate(v) if x < 0))
    if t.dtype != "trit" or t.rank != 2:
        raise TernError(f"to_trits() needs a tensor[trit, 1 or 2] or tensor[ptrit, 1 or 2], got {type_name(t)}")
    rows = []
    for row in t.a:
        p = sum(1 << j for j, v in enumerate(row.tolist()) if v > 0)
        n = sum(1 << j for j, v in enumerate(row.tolist()) if v < 0)
        rows.append((p, n))
    return TS.TritMatrix(rows, t.a.shape[1])


def shape(t):
    _need(t, "shape()")
    return list(t.a.shape)


def length(t):
    return t.a.shape[0]


def reshape(t, dims):
    _need(t, "reshape()")
    if not isinstance(dims, list) or not 1 <= len(dims) <= MAX_RANK:
        raise TernError(f"reshape(): the shape must be a list of 1..{MAX_RANK} ints")
    dims = [_need_int(n, "reshape()") for n in dims]
    size = t.a.size
    if dims.count(-1) > 1 or any(n < -1 for n in dims):
        raise TernError(f"reshape(): bad shape {_fmt_shape(dims)}")
    if -1 in dims:
        known = int(np.prod([n for n in dims if n != -1]))
        if known == 0 or size % known:
            raise TernError(f"reshape(): cannot reshape {_fmt_shape(t.a.shape)} into {_fmt_shape(dims)}")
        dims[dims.index(-1)] = size // known
    if int(np.prod(dims)) != size:
        raise TernError(f"reshape(): cannot reshape {_fmt_shape(t.a.shape)} into {_fmt_shape(dims)}")
    a = t.a if t.a.flags.c_contiguous else np.ascontiguousarray(t.a)  # a view when contiguous
    return Tensor(a.reshape(dims), t.dtype)


def transpose(t, perm=None):
    _need(t, "transpose()")
    if perm is None:
        return Tensor(t.a.transpose(), t.dtype)
    if not isinstance(perm, list) or sorted(perm) != list(range(t.rank)):
        raise TernError(f"transpose(): {perm!r} is not a permutation of the {t.rank} axes")
    return Tensor(t.a.transpose(perm), t.dtype)


def contiguous(t):
    _need(t, "contiguous()")
    return Tensor(np.ascontiguousarray(t.a).copy(), t.dtype)


def packed(w):
    """packed(w): the tensor[ptrit, 2] that shares w's storage (a trits value, e.g. a weight matrix of
    load_imodel): writes through either are seen by both, as the compiled runtime keeps one kernel-layout
    matrix. Here w becomes backed by the tensor's int8 array (tern/tensors.py TritMatrix)."""
    from . import tensors as TS
    if not isinstance(w, TS.TritMatrix):
        from .interp import type_name as tn
        raise TernError(f"packed() needs trits, got {tn(w)}")
    if w.arr is None:
        w.arr = _trit_rows(w)
        w._key = None
    return Tensor(w.arr, "ptrit")


def assign(dst, src):
    """assign(dst, src): write src into dst's elements in place (dst may be a view; the writes show through
    every view of its storage). src is a tensor of dst's dtype (trit and ptrit count as one), broadcast to
    dst's shape, or a scalar of the element type."""
    _need(dst, "assign()")
    d = dst.dtype
    if isinstance(src, Tensor):
        if not (src.dtype == d or {src.dtype, d} == {"trit", "ptrit"}):
            raise TernError(f"assign() between {type_name(dst)} and {type_name(src)}: dtypes differ (convert with "
                            f"cast)")
        try:
            v = np.broadcast_to(src.a, dst.a.shape)
        except ValueError:
            raise TernError(f"assign(): shape {_fmt_shape(src.a.shape)} does not fit {_fmt_shape(dst.a.shape)}") \
                from None
        dst.a[...] = v.copy()
        return None
    if qbits(d) and type(src) is int:
        dst.a[...] = min(max(src, RANGE["int32"][0]), RANGE["int32"][1])
    else:
        dst.a[...] = scalar_array(src, d, "assign()")
    return None


def get(t, i):
    a = t.a
    if not 0 <= i < a.shape[0]:
        raise TernError(f"index {i} out of range for length {a.shape[0]}")
    if a.ndim == 1:
        return _scalar(a[i], t.dtype)
    return Tensor(a[i], t.dtype)


def slice_(t, lo, hi):
    n = t.a.shape[0]
    if not 0 <= lo <= hi <= n:
        raise TernError(f"slice {lo}..{hi} out of range for length {n}")
    return Tensor(t.a[lo:hi], t.dtype)


def set_(t, i, v):
    a = t.a
    if not 0 <= i < a.shape[0]:
        raise TernError(f"index {i} out of range for length {a.shape[0]}")
    if a.ndim == 1:
        if isinstance(v, Tensor):
            raise TernError(f"element of {type_name(t)} must be a scalar, got {type_name(v)}")
        if qbits(t.dtype) and type(v) is int:  # t[i] of a qN tensor is raw, both ways
            a[i] = min(max(v, RANGE["int32"][0]), RANGE["int32"][1])
        else:
            a[i] = scalar_array(v, t.dtype, "tensor element assignment")[()]
        return
    if not isinstance(v, Tensor) or v.dtype != t.dtype:
        from .interp import type_name as tn
        raise TernError(f"row of {type_name(t)} must be a tensor[{t.dtype}, {t.rank - 1}], got {tn(v)}")
    try:
        np.broadcast_shapes(v.a.shape, a[i].shape)
        src = np.broadcast_to(v.a, a[i].shape)
    except ValueError:
        raise TernError(f"row assignment: shape {_fmt_shape(v.a.shape)} does not fit {_fmt_shape(a[i].shape)}") from None
    a[i] = src.copy()


# ------------------------------------------------------------------ files


NPY_DTYPES = {"|i1": "int8", "<i2": "int16", "<i4": "int32", "<i8": "int64", "|u1": "uint8", "<u2": "uint16",
              "<f4": "float32", "<f8": "float64", "|b1": "bool"}


@lru_cache(maxsize=4)
def _npz(path):
    try:
        return np.load(path)
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        raise TernError(f"{path}: {e}") from None


def _read(path):
    """An array from .npy, 'f.npz#name' or 'f.t5#name' (or a single-tensor .t5)."""
    if ".npz#" in path:
        file, _, name = path.rpartition("#")
        z = _npz(file)
        if name + ".npy" not in z.files and name not in z.files:
            raise TernError(f"{file} has no array {name!r}")
        return np.asarray(z[name])
    if ".t5" in path:
        file, name = path, None
        if ".t5#" in path:
            file, _, name = path.rpartition("#")
        try:
            entries = storage.load(file)
        except (OSError, ValueError) as e:
            raise TernError(f"{file}: {e}") from None
        if name is None:
            if len(entries) != 1:
                raise TernError(f"{file} holds {len(entries)} tensors; name one as {file}#<name>")
            name = next(iter(entries))
        if name not in entries:
            raise TernError(f"{file} has no tensor {name!r}")
        return entries[name][0]
    try:
        return np.load(path, allow_pickle=False)
    except (OSError, ValueError) as e:
        raise TernError(f"{path}: {e}") from None


def load_tensor(path, dtype, rank):
    """load_tensor(path, dtype, rank): .npy / .npz#name / .t5[#name]; integer data must fit the
    dtype exactly (floats convert by the cast rules); a 0-d array loads as shape [1]."""
    if not isinstance(path, str):
        raise TernError("load_tensor() needs a path")
    check_dtype(dtype, "load_tensor()")
    if dtype == W:
        raise TernError("load_tensor() is not defined on int128 tensors")
    _need_int(rank, "load_tensor()")
    if dtype == "ptrit":
        _ptrit_rank(rank, "load_tensor()")
    a = _read(path)
    if a.ndim == 0:
        a = a.reshape(1)
    if a.ndim != rank:
        raise TernError(f"load_tensor: {path} has rank {a.ndim}, expected {rank}")
    if a.dtype.kind == "b":
        a = a.astype(np.int8)
    if a.dtype.kind in "iu":
        v = a.astype(I64) if a.dtype != np.uint64 else a.astype(object)
        if is_float(dtype):
            return Tensor(np.ascontiguousarray(v.astype(np_dtype(dtype))), dtype)
        lo, hi = rng(dtype)
        if v.size and (v.min() < lo or v.max() > hi):
            raise TernError(f"load_tensor: {path} has values outside the {dtype} range")
        return Tensor(np.ascontiguousarray(v.astype(np_dtype(dtype))), dtype)
    if a.dtype.kind == "f":
        src = "float32" if a.dtype == np.float32 else "float64"
        return Tensor(np.ascontiguousarray(cast_array(a, src, dtype)), dtype)
    raise TernError(f"load_tensor: {path}: unsupported array dtype {a.dtype}")


def save_tensor(path, t):
    """.npy in the tensor's storage dtype (trit as int8, qN as int32)."""
    _need(t, "save_tensor()")
    _no_wide(t, "save_tensor()")
    try:
        np.save(path, np.ascontiguousarray(t.a), allow_pickle=False)
    except OSError as e:
        raise TernError(f"cannot write {path}: {e}") from None


# ------------------------------------------------------------------ tensor logic helpers
# The operations the tensor equations of `equations { ... }` lower to (tern/equations.py), usable on their own:
# float functions, relu / step, widen, tmean, and the index functions shift / unfold / tconcat.

def _libm_fn(name):
    from .stdlib import _libm
    f = getattr(_libm, name)
    f.restype, f.argtypes = ctypes.c_double, [ctypes.c_double]
    return f


FMATH = ("texp", "tlog", "tsqrt", "ttanh", "sigmoid", "tsin", "tcos")  # op codes 0.. (rt_tensor.c rt_t_fmath)


@lru_cache(maxsize=None)
def _fmath_fn(name):
    if name == "sigmoid":
        e = _libm_fn("exp")
        return lambda x: 1.0 / (1.0 + e(-x))
    return _libm_fn(name[1:])  # the platform libm, as compiled code (IEEE results, no Python exceptions)


def fmath(name, t):
    """texp / tlog / tsqrt / ttanh / sigmoid / tsin / tcos of a float tensor, elementwise: computed in double with the
    platform libm (sigmoid: 1 / (1 + exp(-x))), rounded to the dtype."""
    _need(t, f"{name}()")
    if not is_float(t.dtype):
        raise TernError(f"{name}(): needs a float tensor, got {type_name(t)} (convert with cast(t, \"float64\"))")
    f = _fmath_fn(name)
    a = t.a.astype(np.float64)
    out = np.fromiter((f(float(x)) for x in a.ravel()), dtype=np.float64, count=a.size).reshape(a.shape)
    return _fresh(out, t.dtype)


def relu(t):
    """max(t, 0) elementwise, in t's dtype."""
    _need(t, "relu()")
    _no_wide(t, "relu()")
    return t_minmax("max", t, 0.0 if is_float(t.dtype) else 0)


def step(t):
    """The step function of tensor logic: a trit mask, 1 where t > 0, else 0 (gt(t, 0))."""
    _need(t, "step()")
    return compare("gt", t, 0.0 if is_float(t.dtype) else 0)


def widen(t):
    """An integer tensor as int64 (exact sums and products in equations), a float tensor as it is (the same
    tensor)."""
    _need(t, "widen()")
    if is_float(t.dtype):
        return t
    if t.dtype == W or qbits(t.dtype):
        raise TernError(f"widen() is not defined on {t.dtype} tensors")
    return cast(t, "int64")


def tmean(t):
    """The mean over the last axis: tsum(t) / n with tensor `/` (integers: int64, rounded to nearest, ties toward
    zero; floats: in the dtype); rank 1 gives a scalar."""
    _need(t, "tmean()")
    _no_wide(t, "tmean()")
    n = t.a.shape[-1]
    if n == 0:
        raise TernError("tmean() of an empty tensor")
    t2 = t if t.rank > 1 else Tensor(t.a.reshape(1, n), t.dtype)
    s = tsum(t2)
    r = binary("/", s, float(n) if is_float(s.dtype) else n)
    return get(r, 0) if t.rank == 1 else r


def _axis(t, axis, what):
    _need_int(axis, what)
    if not 0 <= axis < t.rank:
        raise TernError(f"{what}: axis {axis} out of range for a rank-{t.rank} tensor")
    return axis


def _zeros_like(a, shape):
    if a.dtype == object:
        z = np.empty(shape, dtype=object)
        z[...] = 0
        return z
    return np.zeros(shape, dtype=a.dtype)


def shift(t, axis, k):
    """out[.., v, ..] = t[.., v + k, ..] along axis, 0 where v + k is outside the axis (same shape)."""
    _need(t, "shift()")
    _axis(t, axis, "shift()")
    _need_int(k, "shift()")
    a = np.moveaxis(t.a, axis, 0)
    n = a.shape[0]
    out = _zeros_like(a, a.shape)
    if 0 <= k < n:
        out[: n - k] = a[k:]
    elif -n < k < 0:
        out[-k:] = a[: n + k]
    return Tensor(np.ascontiguousarray(np.moveaxis(out, 0, axis)), t.dtype)


def unfold(t, axis, k):
    """A new axis of length k after axis: out[.., v, w, ..] = t[.., v + w, ..], 0 where v + w is outside
    (the windows of a convolution: Image[x + dx] is unfold(Image, 0, DX)[x][dx])."""
    _need(t, "unfold()")
    _axis(t, axis, "unfold()")
    _need_int(k, "unfold()")
    if k < 0:
        raise TernError(f"unfold(): the window length must be >= 0, got {k}")
    if t.rank + 1 > MAX_RANK:
        raise TernError(f"unfold(): result rank above {MAX_RANK}")
    a = np.moveaxis(t.a, axis, 0)
    n = a.shape[0]
    out = _zeros_like(a, (n, k) + a.shape[1:])
    for w in range(min(k, n)):
        out[: n - w, w] = a[w:]
    return Tensor(np.ascontiguousarray(np.moveaxis(out, (0, 1), (axis, axis + 1))), t.dtype)


def tconcat(x, y, axis):
    """x and y joined along axis (same dtype and rank; the other dimensions equal)."""
    _need(x, "tconcat()")
    _need(y, "tconcat()")
    if x.dtype != y.dtype:
        raise TernError(f"tconcat() between {type_name(x)} and {type_name(y)}: dtypes differ (convert with cast)")
    if x.rank != y.rank:
        raise TernError(f"tconcat() between {type_name(x)} and {type_name(y)}: ranks differ")
    _axis(x, axis, "tconcat()")
    sx, sy = list(x.a.shape), list(y.a.shape)
    if sx[:axis] + sx[axis + 1:] != sy[:axis] + sy[axis + 1:]:
        raise TernError(f"tconcat(): shapes {_fmt_shape(sx)} and {_fmt_shape(sy)} differ off axis {axis}")
    return Tensor(np.ascontiguousarray(np.concatenate([x.a, y.a], axis=axis)), x.dtype)


def zeros_like(t):
    """Zeros of t's dtype and shape (a ptrit tensor gives trit zeros)."""
    _need(t, "zeros_like()")
    return Tensor(_zeros_like(t.a, t.a.shape), t.dtype)


def ones_like(t):
    """Ones of t's dtype and shape (the value 1: a qN tensor holds raw 2^N)."""
    _need(t, "ones_like()")
    one = scalar_array(1, t.dtype, "ones_like()")
    if t.dtype == W:
        z = np.empty(t.a.shape, dtype=object)
        z[...] = 1
        return Tensor(z, W)
    return Tensor(np.full(t.a.shape, one, dtype=np_dtype(t.dtype)), t.dtype)


def bcast(t, like):
    """t broadcast to like's shape (numpy rules from the last axis): a new tensor of t's dtype."""
    _need(t, "bcast()")
    _need(like, "bcast()")
    if t.rank > like.rank:
        raise TernError(f"bcast(): cannot broadcast {_fmt_shape(t.a.shape)} to {_fmt_shape(like.a.shape)}")
    try:
        r = np.broadcast_to(t.a, like.a.shape)
    except ValueError:
        raise TernError(f"bcast(): cannot broadcast {_fmt_shape(t.a.shape)} to {_fmt_shape(like.a.shape)}") from None
    return Tensor(np.ascontiguousarray(r).copy(), t.dtype)


def sum_like(t, like):
    """t summed down to like's shape (the adjoint of broadcasting): the leading axes t has more of are summed,
    and every axis where like has length 1 and t more; the result has t's dtype and like's shape. Integers sum
    exactly in int64 (saturated to the dtype once); floats add in t's row-major order, rounded at every step."""
    _need(t, "sum_like()")
    _need(like, "sum_like()")
    _no_wide(t, "sum_like()")
    ts, ls = t.a.shape, like.a.shape
    extra = t.rank - like.rank
    ok = extra >= 0 and all(l in (1, n) for n, l in zip(ts[extra:], ls))
    if not ok:
        raise TernError(f"sum_like(): cannot sum {_fmt_shape(ts)} down to {_fmt_shape(ls)}")
    flat = t.a.reshape(-1)
    # the output element of every input element, in row-major order
    idx = np.indices(ts).reshape(t.rank, -1) if t.rank else np.zeros((0, 1), dtype=I64)
    lin = np.zeros(flat.size, dtype=I64)
    for k, l in enumerate(ls):
        lin = lin * l + (idx[extra + k] if l != 1 else 0)
    if is_float(t.dtype):
        out = np.zeros(int(np.prod(ls)) if ls else 1, dtype=t.a.dtype)
        np.add.at(out, lin, flat)
        return Tensor(out.reshape(ls), t.dtype)
    out = np.zeros(int(np.prod(ls)) if ls else 1, dtype=I64)
    np.add.at(out, lin, flat.astype(I64))
    return _fresh(_sat(out.reshape(ls), t.dtype), t.dtype)


def tfold(t, axis):
    """The adjoint of unfold(x, axis, k): axes (n, k) at axis, axis + 1 become one axis of length n,
    out[.., v, ..] = sum over w of t[.., v - w, w, ..] (v - w >= 0), added in order of w."""
    _need(t, "tfold()")
    _no_wide(t, "tfold()")
    _need_int(axis, "tfold()")
    if not 0 <= axis < t.rank - 1:
        raise TernError(f"tfold(): axis {axis} out of range for a rank-{t.rank} tensor (axes axis and axis + 1 "
                        f"are folded)")
    a = np.moveaxis(t.a, (axis, axis + 1), (0, 1))
    n, k = a.shape[0], a.shape[1]
    if is_float(t.dtype):
        out = np.zeros((n,) + a.shape[2:], dtype=a.dtype)
        for w in range(min(k, n)):
            out[w:] = out[w:] + a[: n - w, w]
        return Tensor(np.ascontiguousarray(np.moveaxis(out, 0, axis)), t.dtype)
    out = np.zeros((n,) + a.shape[2:], dtype=I64)
    for w in range(min(k, n)):
        out[w:] += a[: n - w, w].astype(I64)
    return _fresh(_sat(np.moveaxis(out, 0, axis), t.dtype), t.dtype)


def trange(n):
    """int64 [0, 1, .., n - 1]: an index as values."""
    _need_int(n, "trange()")
    if n < 0:
        raise TernError(f"trange(): length {n} < 0")
    return Tensor(np.arange(n, dtype=I64), "int64")


def tzeros(t, dims):
    """Zeros of t's dtype in the shape dims (a list of ints; its literal length is the rank)."""
    _need(t, "tzeros()")
    if not isinstance(dims, list) or not 1 <= len(dims) <= MAX_RANK:
        raise TernError(f"tzeros(): the shape must be a list of 1..{MAX_RANK} ints")
    dims = [_need_int(x, "tzeros()") for x in dims]
    if any(x < 0 for x in dims):
        raise TernError(f"tzeros(): bad shape {_fmt_shape(dims)}")
    return Tensor(_zeros_like(t.a, tuple(dims)), "trit" if t.dtype == "ptrit" else t.dtype)


def tdiag(t, a, b):
    """The diagonal of axes a < b (of one length): axis b removed, out[.., i (at a), ..] = t[.., i (at a), .., i (at b), ..]."""
    _need(t, "tdiag()")
    _need_int(a, "tdiag()")
    _need_int(b, "tdiag()")
    if not 0 <= a < b < t.rank:
        raise TernError(f"tdiag(): axes {a} and {b} must satisfy 0 <= a < b < {t.rank} (the rank)")
    if t.a.shape[a] != t.a.shape[b]:
        raise TernError(f"tdiag(): axes {a} and {b} have lengths {t.a.shape[a]} and {t.a.shape[b]}")
    d = np.diagonal(t.a, axis1=a, axis2=b)
    return Tensor(np.ascontiguousarray(np.moveaxis(d, -1, a)), "trit" if t.dtype == "ptrit" else t.dtype)


def tdiag_embed(t, a, b):
    """The adjoint of tdiag: a new axis at position b (a < b <= rank) of axis a's length; out[.., i, .., j, ..] is
    t[.., i, ..] where i = j, else 0."""
    _need(t, "tdiag_embed()")
    _need_int(a, "tdiag_embed()")
    _need_int(b, "tdiag_embed()")
    if not 0 <= a < b <= t.rank:
        raise TernError(f"tdiag_embed(): axes {a} and {b} must satisfy 0 <= a < b <= {t.rank} (the rank)")
    if t.rank + 1 > MAX_RANK:
        raise TernError(f"tdiag_embed(): result rank above {MAX_RANK}")
    x = np.moveaxis(t.a, a, 0)
    n = x.shape[0]
    out = _zeros_like(x, (n, n) + x.shape[1:])
    for i in range(n):
        out[i, i] = x[i]
    return Tensor(np.ascontiguousarray(np.moveaxis(out, (0, 1), (a, b))), "trit" if t.dtype == "ptrit" else t.dtype)


def _dims(t, dims, what):
    if not isinstance(dims, list) or len(dims) != t.rank:
        raise TernError(f"{what}: the shape must be a list of {t.rank} ints (the tensor's rank)")
    return [_need_int(x, what) for x in dims]


def tpad(t, dims):
    """t extended with zeros to the shape dims (each at least t's length): t at the origin."""
    _need(t, "tpad()")
    d = _dims(t, dims, "tpad()")
    if any(x < n for x, n in zip(d, t.a.shape)):
        raise TernError(f"tpad(): cannot pad {_fmt_shape(t.a.shape)} to {_fmt_shape(d)}")
    out = _zeros_like(t.a, tuple(d))
    out[tuple(slice(0, n) for n in t.a.shape)] = t.a
    return Tensor(out, "trit" if t.dtype == "ptrit" else t.dtype)


def tcrop(t, dims):
    """The leading dims of t (each at most t's length): the adjoint of tpad. A new tensor."""
    _need(t, "tcrop()")
    d = _dims(t, dims, "tcrop()")
    if any(x < 0 or x > n for x, n in zip(d, t.a.shape)):
        raise TernError(f"tcrop(): cannot crop {_fmt_shape(t.a.shape)} to {_fmt_shape(d)}")
    return Tensor(np.ascontiguousarray(t.a[tuple(slice(0, x) for x in d)]).copy(),
                  "trit" if t.dtype == "ptrit" else t.dtype)


def sjoin(ka, kb):
    """The equi-join of two key vectors (rank-1 integer tensors): an int64 (m, 2) tensor of the index pairs (i, j)
    with ka[i] == kb[j], ordered by i, then j."""
    for k in (ka, kb):
        _need(k, "sjoin()")
        if k.rank != 1 or is_float(k.dtype) or k.dtype == W:
            raise TernError(f"sjoin(): the keys must be rank-1 integer tensors, got {type_name(k)}")
    where = {}
    for j, v in enumerate(kb.a.tolist()):
        where.setdefault(int(v), []).append(j)
    pairs = [(i, j) for i, v in enumerate(ka.a.tolist()) for j in where.get(int(v), ())]
    return Tensor(np.array(pairs, dtype=I64).reshape(len(pairs), 2), "int64")


def fits(t, dtype, rank):
    return isinstance(t, Tensor) and (dtype is None or t.dtype == dtype) and (rank is None or t.rank == rank)


def _reads_trits(f):
    """f with its ptrit arguments read as trit copies (unpk)."""
    def g(*args):
        return f(*(unpk(a) for a in args))
    g.__name__ = f.__name__
    return g


# layout-aware: they take ptrit tensors as they are (views, element access, `@`, conversions)
_PTRIT_AWARE = {"tensor", "zeros", "tensor_of", "to_ints", "to_trits", "load_tensor", "save_tensor", "shape",
                "transpose", "cast", "packed", "assign"}
t_abs, t_sign, t_minmax = _reads_trits(t_abs), _reads_trits(t_sign), _reads_trits(t_minmax)

BUILTINS = {
    "tensor": make, "zeros": zeros, "tensor_of": tensor_of, "to_ints": to_ints, "to_floats": to_floats,
    "to_trits": to_trits, "load_tensor": load_tensor, "save_tensor": save_tensor, "shape": shape,
    "reshape": reshape, "transpose": transpose, "contiguous": contiguous, "rshr": rshr, "shl": shl,
    "floordiv": floordiv, "clamp": clamp, "take": take, "cast": cast, "cast_sr": cast_sr, "rshr_sr": rshr_sr,
    "tsum": tsum, "tmax": tmax, "tmin": tmin, "targmax": targmax,
    **{n: (lambda n: lambda x, y: compare(n, x, y))(n) for n in CMPS},
    "where": where, "isqrt": t_isqrt, "bitlen": t_bitlen, "iexp": t_iexp, "scatter_add": scatter_add, "rand32": rand32,
    "rand32_at": rand32_at,
    "packed": packed, "assign": assign,
    "take_wsum": take_wsum, "scatter_wadd": scatter_wadd, "topk": topk,
    **{n: (lambda n: lambda t: fmath(n, t))(n) for n in FMATH},
    "relu": relu, "step": step, "widen": widen, "tmean": tmean, "shift": shift, "unfold": unfold, "tconcat": tconcat,
    "zeros_like": zeros_like, "ones_like": ones_like, "bcast": bcast, "sum_like": sum_like, "tfold": tfold,
    "trange": trange, "tzeros": tzeros, "tdiag": tdiag, "tdiag_embed": tdiag_embed,
    "tpad": tpad, "tcrop": tcrop, "sjoin": sjoin,
}
BUILTINS = {k: f if k in _PTRIT_AWARE else _reads_trits(f) for k, f in BUILTINS.items()}
# overloaded on tensors in the interpreter's existing builtins: len, abs, sign, min, max, print, ==
