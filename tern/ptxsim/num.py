"""Numeric helpers: PTX types as numpy dtypes, and the arithmetic the PTX ISA defines bit-exactly
(fused multiply-add, high halves of products, bit fields, byte permutes, conversions)."""

import numpy as np

from .parse import TYPES

U = {8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}
S = {8: np.int8, 16: np.int16, 32: np.int32, 64: np.int64}
F = {16: np.float16, 32: np.float32, 64: np.float64}

F32 = np.float32
F64 = np.float64
U32 = np.uint32
U64 = np.uint64
I64 = np.int64

CANON = {32: np.uint32(0x7FFFFFFF).view(np.float32), 16: np.uint16(0x7FFF).view(np.float16)}
TINY = {32: np.float32(np.finfo(np.float32).tiny), 64: np.float64(np.finfo(np.float64).tiny),
        16: np.float16(np.finfo(np.float16).tiny)}


def kind(t):
    return TYPES[t][0]


def bits(t):
    return TYPES[t][1]


def npdt(t):
    k, b = TYPES[t]
    if k == "p":
        return np.bool_
    if k == "f":
        return F[b]
    if k == "s":
        return S[b]
    return U[b]


def const(t, kind_, value, neg=False):
    """An immediate operand as a numpy scalar of type t (None if it does not fit the type)."""
    k, b = TYPES[t]
    if k == "p":
        if kind_ != "int":
            return None
        return np.bool_(value != 0)
    if k in "bus":
        if kind_ == "int":
            if b == 128:
                return None
            return np.array(value % (1 << b), U[b]).view(npdt(t))[()]
        if kind_ == "f32bits" and b == 32 and not neg:
            return np.array(value, U[32]).view(npdt(t))[()]
        if kind_ == "f64bits" and b == 64 and not neg:
            return np.array(value, U[64]).view(npdt(t))[()]
        return None
    # floats
    if kind_ == "f32bits":
        x = np.array(value, U32).view(F32)[()]
    elif kind_ == "f64bits":
        x = np.array(value, U64).view(F64)[()]
    elif kind_ == "float":
        x = F64(value)
    else:
        return None
    if neg:
        x = -x
    with np.errstate(all="ignore"):
        return np.asarray(x).astype(F[b])[()]


def canon(x, b):
    """NaN results of f32 / f16 arithmetic are the canonical NaN (0x7fffffff / 0x7fff)."""
    if b == 64:
        return x
    m = x != x
    if np.any(m):
        x = np.where(m, CANON[b], x)
    return x


def ftz(x, b):
    """Flush subnormals to sign-preserving zero."""
    t = TINY[b]
    m = np.abs(x) < t
    if np.any(m):
        x = np.where(m, x * x.dtype.type(0) if hasattr(x, "dtype") else x * 0, x)
    return x


def sat(x):
    """Clamp to [0.0, 1.0]; NaN (and -0.0) -> +0.0."""
    one = x.dtype.type(1)
    return np.where(x > 0, np.minimum(x, one), x.dtype.type(0))


def arr(x, n):
    """x as an array of length n (scalars broadcast)."""
    x = np.asarray(x)
    if x.ndim == 0:
        return np.full(n, x, x.dtype)
    return x


# -- fused multiply-add, rounded once (round-to-odd in float64, then to float32)

def fma32(a, b, c):
    a = np.asarray(a, F32).astype(F64)
    b = np.asarray(b, F32).astype(F64)
    c = np.asarray(c, F32).astype(F64)
    p = a * b                      # exact: 24 x 24 bit significands fit in 53
    s = p + c
    bb = s - p
    e = (p - (s - bb)) + (c - bb)  # TwoSum: s + e == p + c exactly
    sbits = np.asarray(s).view(U64)
    adj = (e != 0) & np.isfinite(e) & np.isfinite(s) & ((sbits & U64(1)) == 0)
    if np.any(adj):
        s = np.where(adj, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
    return np.asarray(s).astype(F32)


# -- integer helpers

M32 = U64(0xFFFFFFFF)


def mulhi_u64(a, b):
    a = np.asarray(a, U64)
    b = np.asarray(b, U64)
    al, ah = a & M32, a >> U64(32)
    bl, bh = b & M32, b >> U64(32)
    ll, lh, hl, hh = al * bl, al * bh, ah * bl, ah * bh
    mid = (ll >> U64(32)) + (lh & M32) + (hl & M32)
    return hh + (lh >> U64(32)) + (hl >> U64(32)) + (mid >> U64(32))


def mulhi_s64(a, b):
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    au, bu = a.view(U64), b.view(U64)
    h = mulhi_u64(au, bu)
    h = h - np.where(a < 0, bu, U64(0)) - np.where(b < 0, au, U64(0))
    return np.asarray(h, U64).view(np.int64)


def bitlen32(x):
    """Number of significant bits of uint32 values (0 for 0)."""
    x = np.asarray(x, U32)
    return np.where(x == 0, 0, np.frexp(x.astype(F64))[1]).astype(np.int64)


def clz(x, b):
    x = np.asarray(x, U[b])
    if b == 32:
        return (32 - bitlen32(x)).astype(U32)
    hi = (x >> U64(32)).astype(U32)
    lo = (x & M32).astype(U32)
    return np.where(hi != 0, 32 - bitlen32(hi), 64 - bitlen32(lo)).astype(U32)


_REV8 = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], np.uint8)


def brev(x, b):
    x = np.asarray(x, U[b])
    x1 = np.atleast_1d(x)
    by = np.ascontiguousarray(x1).view(np.uint8).reshape(-1, b // 8)
    r = np.ascontiguousarray(_REV8[by][:, ::-1]).reshape(-1).view(U[b])
    return r if x.ndim else r[0]


def popc(x, b):
    return np.bitwise_count(np.asarray(x, U[b])).astype(U32)


def _ones(nb, b):
    """(1 << nb) - 1 per lane for nb in [0, b]."""
    nb = np.asarray(nb, np.int64)
    v = (U64(1) << np.minimum(nb, 63).astype(U64)) - U64(1)
    v = np.where(nb >= 64, U64(0xFFFFFFFFFFFFFFFF), v)
    return v.astype(U[b])


def bfe(a, pos, ln, b, signed):
    """PTX bfe: extract ln bits from position pos (both & 0xff); sign-extend for .s types."""
    ut = U[b]
    a = np.asarray(a).view(ut) if np.asarray(a).dtype != ut else np.asarray(a)
    msb = b - 1
    pos = np.asarray(pos, np.int64) & 0xFF
    ln = np.asarray(ln, np.int64) & 0xFF
    inr = pos <= msb
    field = np.where(inr, a >> np.minimum(pos, msb).astype(ut), ut(0)).astype(ut)
    nb = np.where(inr, np.minimum(ln, msb + 1 - pos), 0)
    mask = _ones(nb, b)
    d = field & mask
    if signed:
        sp = np.minimum(pos + ln - 1, msb)
        sbit = np.where(ln == 0, ut(0), (a >> np.maximum(sp, 0).astype(ut)) & ut(1)).astype(ut)
        d = np.where(sbit != 0, d | ~mask, d).astype(ut)
    return d.astype(ut)


def bfi(a, base, pos, ln, b):
    ut = U[b]
    a = np.asarray(a, ut)
    base = np.asarray(base, ut)
    msb = b - 1
    pos = np.asarray(pos, np.int64) & 0xFF
    ln = np.asarray(ln, np.int64) & 0xFF
    inr = pos <= msb
    nb = np.where(inr, np.minimum(ln, msb + 1 - pos), 0)
    sh = np.minimum(pos, msb).astype(ut)
    mask = np.where(inr, (_ones(nb, b) << sh), ut(0)).astype(ut)
    return ((base & ~mask) | ((a << sh) & mask)).astype(ut)


# PTX prmt modes: byte index for d.b0, d.b1, d.b2, d.b3 per selector c[1:0]
PRMT_MODES = {
    "f4e": [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 6)],
    "b4e": [(0, 7, 6, 5), (1, 0, 7, 6), (2, 1, 0, 7), (3, 2, 1, 0)],
    "rc8": [(0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2), (3, 3, 3, 3)],
    "ecl": [(0, 1, 2, 3), (1, 1, 2, 3), (2, 2, 2, 3), (3, 3, 3, 3)],
    "ecr": [(0, 0, 0, 0), (0, 1, 1, 1), (0, 1, 2, 2), (0, 1, 2, 3)],
    "rc16": [(0, 1, 0, 1), (2, 3, 2, 3), (0, 1, 0, 1), (2, 3, 2, 3)],
}


def prmt(a, b, c, mode):
    a = np.asarray(a, U32).astype(U64)
    b = np.asarray(b, U32).astype(U64)
    c = np.asarray(c, U32)
    x = a | (b << U64(32))
    out = np.zeros(np.broadcast(a, b, c).shape, U64)
    if mode is None:
        for k in range(4):
            sel = ((c >> U32(4 * k)) & U32(0xF)).astype(U64)
            byte = (x >> ((sel & U64(7)) * U64(8))) & U64(0xFF)
            sign = (sel & U64(8)) != 0
            byte = np.where(sign, np.where((byte & U64(0x80)) != 0, U64(0xFF), U64(0)), byte)
            out = out | (byte << U64(8 * k))
    else:
        tab = np.array(PRMT_MODES[mode], np.uint64)    # [selector, k]
        s2 = (c & U32(3)).astype(np.int64)
        for k in range(4):
            byte = (x >> (tab[s2, k] * U64(8))) & U64(0xFF)
            out = out | (byte << U64(8 * k))
    return out.astype(U32)


# -- conversions

def exact_cmp_int(r, v, src_t):
    """Sign of (r - v) for floats r (as float64, possibly inf) and integers v of type src_t, exactly."""
    r = np.asarray(r, F64)
    k, b = TYPES[src_t]
    if b <= 32:
        vf = np.asarray(v).astype(F64)
        return np.sign(r - vf).astype(np.int64)
    big = np.abs(r) >= 2.0 ** 53
    vf = np.asarray(v).astype(F64)
    out = np.sign(r - vf).astype(np.int64)
    if not np.any(big):
        return out
    if k == "s":
        top = 2.0 ** 63
        hi = r >= top
        lo = r < -top
        ri = np.where(hi | lo | ~np.isfinite(r), 0.0, r).astype(np.int64)
        vi = np.asarray(v, np.int64)
        c = np.where(ri > vi, 1, np.where(ri < vi, -1, 0))
    else:
        top = 2.0 ** 64
        hi = r >= top
        lo = r < 0
        ri = np.where(hi | lo | ~np.isfinite(r), 0.0, r).astype(U64)
        vi = np.asarray(v, U64)
        c = np.where(ri > vi, 1, np.where(ri < vi, -1, 0))
    c = np.where(hi, 1, np.where(lo, -1, c))
    return np.where(big, c, out).astype(np.int64)


def directed(r, cmp, rnd, dt):
    """Turn a round-to-nearest result r into the directed rounding rnd, given cmp = sign(r - exact)."""
    if rnd == "rn":
        return r
    r = np.asarray(r, dt)
    if rnd == "rz":
        # too large in magnitude: step toward zero
        m = ((cmp > 0) & (r > 0)) | ((cmp < 0) & (r < 0))
        tgt = dt(0)
    elif rnd == "rm":
        m = cmp > 0
        tgt = dt(-np.inf)
    else:  # rp
        m = cmp < 0
        tgt = dt(np.inf)
    if np.any(m):
        r = np.where(m, np.nextafter(r, tgt), r).astype(dt)
    return r


INT_ROUND = {"rni": np.rint, "rzi": np.trunc, "rmi": np.floor, "rpi": np.ceil}


def int_range(t):
    k, b = TYPES[t]
    if k == "s":
        return -(1 << (b - 1)), (1 << (b - 1)) - 1
    return 0, (1 << b) - 1


def float_to_int(x, irnd, dt_t, ftz_):
    """cvt.irnd.int.float: round to an integer, clamp to the destination range, NaN -> 0."""
    x = np.asarray(x)
    if ftz_ and x.dtype == F32:
        x = ftz(x, 32)
    y = INT_ROUND[irnd](x.astype(F64))
    lo, hi = int_range(dt_t)
    dt = npdt(dt_t)
    nan = y != y
    over = y >= float(hi + 1)
    under = y < float(lo)
    ok = ~(nan | over | under)
    v = np.where(ok, y, 0.0)
    if TYPES[dt_t][0] == "s" or TYPES[dt_t][1] < 64:
        out = v.astype(np.int64).astype(dt)
    else:
        out = v.astype(U64)
    out = np.where(over, dt(hi), np.where(under, dt(lo), out))
    return np.where(nan, dt(0), out).astype(dt)


def int_to_int(v, src_t, dst_t, saturate):
    v = np.asarray(v)
    dt = npdt(dst_t)
    if saturate:
        slo, shi = int_range(src_t)
        dlo, dhi = int_range(dst_t)
        st = npdt(src_t)
        if dlo > slo:
            v = np.where(v < st(dlo), st(dlo), v)
        if dhi < shi:
            v = np.where(v > st(dhi), st(dhi), v)
        v = np.asarray(v, st)
    return v.astype(dt)


def int_to_float(v, src_t, dst_t, rnd):
    v = np.asarray(v)
    dt = npdt(dst_t)
    db = TYPES[dst_t][1]
    if db == 16:
        r = v.astype(F64).astype(np.float16)
    else:
        r = v.astype(dt)
    if rnd != "rn":
        cmp = exact_cmp_int(r.astype(F64), v, src_t)
        r = directed(r, cmp, rnd, dt)
    return r


def float_to_float(x, dst_t, rnd):
    """Narrowing (rnd = rn rz rm rp) or widening (exact) conversion between float types."""
    x = np.asarray(x)
    dt = npdt(dst_t)
    db = TYPES[dst_t][1]
    r = x.astype(dt)
    if rnd not in (None, "rn") and x.dtype.itemsize > np.dtype(dt).itemsize:
        xf = x.astype(F64)
        rf = r.astype(F64)
        fin = np.isfinite(xf)
        cmp = np.where(fin, np.sign(rf - xf), 0).astype(np.int64)
        r = directed(r, cmp, rnd, dt)
    return canon(r, db)
