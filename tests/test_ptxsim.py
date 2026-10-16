"""tern/ptxsim: the PTX simulator (docs/cuda.md), checked instruction by instruction against the PTX ISA.

Each PTX snippet is also checked with `ptxas -arch=sm_90` when ptxas is installed, so the tests only
use valid PTX. Expected values come from the ISA's definitions (Python integers and fractions here),
not from the simulator."""

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

import numpy as np
import pytest

from tern import ptxsim
from tern.ptxsim import PtxError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PTXAS = shutil.which("ptxas")
HEAD = ".version 7.8\n.target sm_90\n.address_size 64\n\n"
_checked = set()
_tmp = tempfile.mkdtemp(prefix="ptxsim_test_")


def ptxas_check(text):
    if PTXAS is None or text in _checked:
        return
    path = os.path.join(_tmp, f"m{len(_checked)}.ptx")
    with open(path, "w") as f:
        f.write(text)
    r = subprocess.run([PTXAS, "-arch=sm_90", "-o", os.devnull, path], capture_output=True, text=True)
    assert r.returncode == 0, f"ptxas rejects the snippet:\n{r.stderr}\n{text}"
    _checked.add(text)


def sim(text, entry, grid, block, params, ptxas=True, **kw):
    if ptxas:
        ptxas_check(text)
    return ptxsim.run(text, entry, grid, block, params, **kw)


def entry(body, params=".param .u64 out", name="k", regs=None, pre="", directives=""):
    regs = regs if regs is not None else (
        "  .reg .b16 %h<16>;\n  .reg .b32 %r<32>;\n  .reg .b64 %rd<32>;\n  .reg .f32 %f<16>;\n"
        "  .reg .pred %p<16>;\n")
    return HEAD + pre + f".visible .entry {name}({params})\n{directives}{{\n{regs}{body}\n}}\n"


NP = {"u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "u64": np.uint64, "s8": np.int8, "s16": np.int16,
      "s32": np.int32, "s64": np.int64, "b8": np.uint8, "b16": np.uint16, "b32": np.uint32, "b64": np.uint64,
      "f16": np.float16, "f32": np.float32, "f64": np.float64, "pred": np.uint32}
BITS = {k: (32 if k == "pred" else np.dtype(v).itemsize * 8) for k, v in NP.items()}


def as_type(vals, t):
    if isinstance(vals, np.ndarray):
        return vals.astype(NP[t]) if vals.dtype != NP[t] else vals
    if t[0] == "f":
        return np.asarray(vals, NP[t])
    b = BITS[t]
    ut = {8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}[b]
    return np.array([int(v) % (1 << b) for v in vals], ut).view(NP[t])


def op(insn, d, srcs, q=False, dreg=None):
    """Run `insn` (operands %d, %a, %b, %c, and %q for a second predicate result) in one thread per
    element of the source arrays. d and srcs give the PTX types; returns d's values (and q's)."""
    n = len(srcs[0][1]) if srcs else 1
    names = ["a", "b", "c", "e"]
    regs, body = [], []
    params = [".param .u64 pd"] + [f".param .u64 p{x}" for x in names[:len(srcs)]] + ([".param .u64 pq"] if q else [])
    regs.append("  .reg .b32 %tix;\n  .reg .b64 %off, %base, %addr;\n  .reg .b32 %tmp;\n")
    body.append("  mov.u32 %tix, %tid.x;")

    def addr(pname, size):
        return [f"  ld.param.u64 %base, [{pname}];", f"  mul.wide.u32 %off, %tix, {size};",
                f"  add.s64 %addr, %base, %off;"]
    bufs = []
    for nm, (t, vals) in zip(names, srcs):
        if t == "pred":
            regs.append(f"  .reg .pred %{nm};\n")
            body += addr(f"p{nm}", 4) + ["  ld.global.u32 %tmp, [%addr];", f"  setp.ne.u32 %{nm}, %tmp, 0;"]
            bufs.append(np.asarray(vals, np.uint32))
        else:
            b = BITS[t]
            regs.append(f"  .reg .b{b} %{nm};\n")
            ld = "u8" if b == 8 else f"b{b}"
            body += addr(f"p{nm}", b // 8) + [f"  ld.global.{ld} %{nm}, [%addr];"]
            bufs.append(as_type(vals, t))
    for nm, t in (("d", d),) + ((("q", "pred"),) if q else ()):
        if t == "pred":
            regs.append(f"  .reg .pred %{nm};\n")
        else:
            regs.append(f"  .reg .b{dreg or BITS[t]} %{nm};\n")
    body.append("  " + insn + ";")
    for nm, t in (("d", d),) + ((("q", "pred"),) if q else ()):
        if t == "pred":
            body += [f"  selp.u32 %tmp, 1, 0, %{nm};"] + addr(f"p{nm}", 4) + ["  st.global.u32 [%addr], %tmp;"]
        else:
            b = dreg or BITS[t]
            st = "u8" if b == 8 else f"b{b}"
            body += addr(f"p{nm}", b // 8) + [f"  st.global.{st} [%addr], %{nm};"]
    body.append("  ret;")
    text = entry("\n".join(body), params=", ".join(params), regs="".join(regs))
    dt = NP[d] if dreg is None else {8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}[dreg]
    out = np.zeros(n, dt)
    qo = np.zeros(n, np.uint32)
    sim(text, "k", 1, n, [out] + bufs + ([qo] if q else []))
    return (out, qo) if q else out


def bits32(x):
    return np.asarray(x, np.float32).view(np.uint32)


def f32(bits):
    return np.array(bits, np.uint32).view(np.float32)


# ---------------------------------------------------------------------------------------------
# exact float rounding, for the expected values

FMT = {"f16": (11, -14, 15), "f32": (24, -126, 127), "f64": (53, -1022, 1023)}


def round_float(fr, mode="rn", fmt="f32"):
    """The float of format fmt nearest to (or rounded toward mode from) the exact rational fr, as a
    Python float; IEEE overflow: rn -> inf, directed modes -> inf or the largest finite value."""
    p, emin, emax = FMT[fmt]
    if fr == 0:
        return 0.0
    neg = fr < 0
    a = -fr if neg else fr
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    e = max(e, emin)
    q = Fraction(2) ** (e - p + 1)           # ulp
    m = a / q
    lo = math.floor(m)
    rem = m - lo
    if mode == "rn":
        up = rem > Fraction(1, 2) or (rem == Fraction(1, 2) and lo % 2 == 1)
    elif mode == "rz":
        up = False
    elif mode == "rp":
        up = rem > 0 and not neg
    else:  # rm
        up = rem > 0 and neg
    r = (lo + (1 if up else 0)) * q
    if r >= Fraction(2) ** (emax + 1):
        to_inf = mode == "rn" or (mode == "rp" and not neg) or (mode == "rm" and neg)
        r = math.inf if to_inf else float((2 - Fraction(2) ** (1 - p)) * Fraction(2) ** emax)
    else:
        r = float(r)
    return -r if neg else r


def round_f32(fr, mode="rn"):
    return round_float(fr, mode, "f32")


def test_round_f32_helper():
    assert round_f32(Fraction(16777217)) == 16777216.0
    assert round_f32(Fraction(16777219)) == 16777220.0
    assert round_f32(Fraction(16777217), "rp") == 16777218.0
    assert round_f32(Fraction(-16777217), "rm") == -16777218.0
    assert round_f32(Fraction(1, 3)) == float(np.float32(1 / 3))


# ---------------------------------------------------------------------------------------------
# integers

def wrap(v, b, signed):
    v %= 1 << b
    return v - (1 << b) if signed and v >= 1 << (b - 1) else v


R = np.random.default_rng(1234)
EDGE32 = [0, 1, -1, 2, -2, 7, 2 ** 31 - 1, -2 ** 31, 2 ** 30, 123456789, -987654321, 65535, 65536]
EDGE64 = [0, 1, -1, 2 ** 63 - 1, -2 ** 63, 2 ** 32, 2 ** 32 - 1, -2 ** 32, 1234567890123456789, -3]


def pairs(edges, b):
    a = [x for x in edges for _ in edges]
    c = [y for _ in edges for y in edges]
    return [wrap(x, b, True) for x in a], [wrap(y, b, True) for y in c]


@pytest.mark.parametrize("t", ["s16", "u16", "s32", "u32", "s64", "u64"])
def test_add_sub_wrap(t):
    b = BITS[t]
    s = t[0] == "s"
    xs, ys = pairs(EDGE64 if b == 64 else EDGE32, b)
    xs = [wrap(x, b, s) for x in xs]
    ys = [wrap(y, b, s) for y in ys]
    got = op(f"add.{t} %d, %a, %b", t, [(t, xs), (t, ys)])
    assert [int(v) for v in got] == [wrap(x + y, b, s) for x, y in zip(xs, ys)]
    got = op(f"sub.{t} %d, %a, %b", t, [(t, xs), (t, ys)])
    assert [int(v) for v in got] == [wrap(x - y, b, s) for x, y in zip(xs, ys)]


def test_add_sub_sat_s32():
    xs, ys = pairs(EDGE32, 32)
    sat = lambda v: max(-2 ** 31, min(2 ** 31 - 1, v))
    got = op("add.sat.s32 %d, %a, %b", "s32", [("s32", xs), ("s32", ys)])
    assert [int(v) for v in got] == [sat(x + y) for x, y in zip(xs, ys)]
    got = op("sub.sat.s32 %d, %a, %b", "s32", [("s32", xs), ("s32", ys)])
    assert [int(v) for v in got] == [sat(x - y) for x, y in zip(xs, ys)]


@pytest.mark.parametrize("t", ["s16", "u16", "s32", "u32", "s64", "u64"])
def test_mul_lo_hi_wide(t):
    b = BITS[t]
    s = t[0] == "s"
    xs, ys = pairs(EDGE64 if b == 64 else EDGE32, b)
    xs = [wrap(x, b, s) for x in xs]
    ys = [wrap(y, b, s) for y in ys]
    got = op(f"mul.lo.{t} %d, %a, %b", t, [(t, xs), (t, ys)])
    assert [int(v) for v in got] == [wrap(x * y, b, s) for x, y in zip(xs, ys)]
    got = op(f"mul.hi.{t} %d, %a, %b", t, [(t, xs), (t, ys)])
    assert [int(v) for v in got] == [wrap((x * y) >> b, b, s) for x, y in zip(xs, ys)]
    if b < 64:
        wt = t[0] + str(2 * b)
        got = op(f"mul.wide.{t} %d, %a, %b", wt, [(t, xs), (t, ys)])
        assert [int(v) for v in got] == [x * y for x, y in zip(xs, ys)]


def test_mad():
    xs, ys = pairs(EDGE32, 32)
    zs = [wrap(x * 7 + 3, 32, True) for x in range(len(xs))]
    got = op("mad.lo.s32 %d, %a, %b, %c", "s32", [("s32", xs), ("s32", ys), ("s32", zs)])
    assert [int(v) for v in got] == [wrap(x * y + z, 32, True) for x, y, z in zip(xs, ys, zs)]
    got = op("mad.hi.u32 %d, %a, %b, %c", "u32", [("u32", xs), ("u32", ys), ("u32", zs)])
    u = lambda v: v % 2 ** 32
    assert [int(v) for v in got] == [u(((u(x) * u(y)) >> 32) + u(z)) for x, y, z in zip(xs, ys, zs)]
    # mad.hi.sat.s32: saturate (the high half + c)
    got = op("mad.hi.sat.s32 %d, %a, %b, %c", "s32", [("s32", xs), ("s32", ys), ("s32", zs)])
    sat = lambda v: max(-2 ** 31, min(2 ** 31 - 1, v))
    assert [int(v) for v in got] == [sat(((x * y) >> 32) + z) for x, y, z in zip(xs, ys, zs)]
    zw = [x * 1000003 for x in range(len(xs))]
    got = op("mad.wide.s32 %d, %a, %b, %c", "s64", [("s32", xs), ("s32", ys), ("s64", zw)])
    assert [int(v) for v in got] == [wrap(x * y + z, 64, True) for x, y, z in zip(xs, ys, zw)]


def c_div(x, y):
    q = abs(x) // abs(y)
    return q if (x < 0) == (y < 0) else -q


@pytest.mark.parametrize("t", ["s16", "u16", "s32", "u32", "s64", "u64"])
def test_div_rem(t):
    b = BITS[t]
    s = t[0] == "s"
    xs, ys = pairs(EDGE64 if b == 64 else EDGE32, b)
    keep = [(wrap(x, b, s), wrap(y, b, s)) for x, y in zip(xs, ys)]
    keep = [(x, y) for x, y in keep if y != 0 and not (s and x == -2 ** (b - 1) and y == -1)]
    xs, ys = [k[0] for k in keep], [k[1] for k in keep]
    got = op(f"div.{t} %d, %a, %b", t, [(t, xs), (t, ys)])
    assert [int(v) for v in got] == [c_div(x, y) for x, y in zip(xs, ys)]   # truncates toward zero
    got = op(f"rem.{t} %d, %a, %b", t, [(t, xs), (t, ys)])
    assert [int(v) for v in got] == [x - c_div(x, y) * y for x, y in zip(xs, ys)]   # sign of the dividend


def test_div_rem_undefined():
    # the ISA: a zero divisor gives an unspecified value -> the simulator raises
    with pytest.raises(PtxError, match=r"by zero.*thread \(1,0,0\)|thread \(1,0,0\).*by zero"):
        op("div.s32 %d, %a, %b", "s32", [("s32", [5, 6]), ("s32", [1, 0])])
    with pytest.raises(PtxError, match="by zero"):
        op("rem.u64 %d, %a, %b", "u64", [("u64", [5]), ("u64", [0])])
    with pytest.raises(PtxError, match="overflow"):
        op("div.s32 %d, %a, %b", "s32", [("s32", [-2 ** 31]), ("s32", [-1])])
    # rem of the same operands is well defined (0)
    assert int(op("rem.s32 %d, %a, %b", "s32", [("s32", [-2 ** 31]), ("s32", [-1])])[0]) == 0


def test_neg_abs():
    xs = [wrap(x, 32, True) for x in EDGE32]
    assert [int(v) for v in op("neg.s32 %d, %a", "s32", [("s32", xs)])] == [wrap(-x, 32, True) for x in xs]
    assert [int(v) for v in op("abs.s32 %d, %a", "s32", [("s32", xs)])] == [wrap(abs(x), 32, True) for x in xs]
    xs = [wrap(x, 64, True) for x in EDGE64]
    assert [int(v) for v in op("neg.s64 %d, %a", "s64", [("s64", xs)])] == [wrap(-x, 64, True) for x in xs]
    xs = [0, 1, -1, -32768, 32767]
    assert [int(v) for v in op("abs.s16 %d, %a", "s16", [("s16", xs)])] == [wrap(abs(x), 16, True) for x in xs]


@pytest.mark.parametrize("t", ["s32", "u32", "s64", "u64", "s16", "u16"])
def test_min_max_int(t):
    b = BITS[t]
    s = t[0] == "s"
    xs, ys = pairs(EDGE64 if b == 64 else EDGE32, b)
    xs = [wrap(x, b, s) for x in xs]
    ys = [wrap(y, b, s) for y in ys]
    assert [int(v) for v in op(f"min.{t} %d, %a, %b", t, [(t, xs), (t, ys)])] == [min(x, y) for x, y in zip(xs, ys)]
    assert [int(v) for v in op(f"max.{t} %d, %a, %b", t, [(t, xs), (t, ys)])] == [max(x, y) for x, y in zip(xs, ys)]


@pytest.mark.parametrize("t", ["b16", "b32", "b64"])
def test_logic_bits(t):
    b = BITS[t]
    xs = [int(v) for v in R.integers(0, 2 ** 63, 40, dtype=np.uint64)] if b == 64 else \
        [int(v) for v in R.integers(0, 2 ** b, 40)]
    ys = xs[::-1]
    m = 2 ** b - 1
    assert [int(v) for v in op(f"and.{t} %d, %a, %b", t, [(t, xs), (t, ys)])] == [x & y for x, y in zip(xs, ys)]
    assert [int(v) for v in op(f"or.{t} %d, %a, %b", t, [(t, xs), (t, ys)])] == [x | y for x, y in zip(xs, ys)]
    assert [int(v) for v in op(f"xor.{t} %d, %a, %b", t, [(t, xs), (t, ys)])] == [x ^ y for x, y in zip(xs, ys)]
    assert [int(v) for v in op(f"not.{t} %d, %a", t, [(t, xs)])] == [~x & m for x in xs]
    zs = [0, 1, 0, m] + xs
    assert [int(v) for v in op(f"cnot.{t} %d, %a", t, [(t, zs)])] == [int(z == 0) for z in zs]


def test_pred_logic():
    a = [0, 0, 1, 1]
    b = [0, 1, 0, 1]
    assert list(op("and.pred %d, %a, %b", "pred", [("pred", a), ("pred", b)])) == [0, 0, 0, 1]
    assert list(op("or.pred %d, %a, %b", "pred", [("pred", a), ("pred", b)])) == [0, 1, 1, 1]
    assert list(op("xor.pred %d, %a, %b", "pred", [("pred", a), ("pred", b)])) == [0, 1, 1, 0]
    assert list(op("not.pred %d, %a", "pred", [("pred", a)])) == [1, 1, 0, 0]
    assert list(op("and.pred %d, %a, !%b", "pred", [("pred", a), ("pred", b)])) == [0, 0, 1, 0]
    assert list(op("mov.pred %d, %a", "pred", [("pred", a)])) == a


@pytest.mark.parametrize("t", ["b16", "b32", "b64", "u32", "s32", "s64", "u64", "s16"])
def test_shifts_clamp(t):
    # shift amounts are .u32; amounts >= the width are clamped to the width (ISA)
    b = BITS[t]
    s = t[0] == "s"
    x0 = [1, -1, -12345, 0x7FFF, -2 ** (b - 1), 2 ** (b - 2) + 5]
    xs, ns = [], []
    for x in x0:
        for n in [0, 1, 3, b - 1, b, b + 1, 40, 255, 256, 2 ** 31, 2 ** 32 - 1]:
            xs.append(wrap(x, b, s))
            ns.append(n)
    if t[0] == "b":
        got = op(f"shl.{t} %d, %a, %b", t, [(t, xs), ("u32", ns)])
        assert [int(v) for v in got] == [(x << min(n, b)) % 2 ** b for x, n in zip(xs, ns)]
    got = op(f"shr.{t} %d, %a, %b", t, [(t, xs), ("u32", ns)])
    if s:   # arithmetic
        assert [int(v) for v in got] == [x >> min(n, b) for x, n in zip(xs, ns)]
    else:   # logical
        assert [int(v) for v in got] == [(x % 2 ** b) >> min(n, b) for x, n in zip(xs, ns)]


@pytest.mark.parametrize("b", [32, 64])
def test_clz_popc_brev(b):
    xs = [0, 1, 2 ** (b - 1), 2 ** b - 1, 0x80, 0x12345678] + \
        [int(v) for v in R.integers(0, 2 ** min(b, 63), 30, dtype=np.uint64)]
    assert [int(v) for v in op(f"clz.b{b} %d, %a", "u32", [(f"b{b}", xs)])] == [b - x.bit_length() for x in xs]
    assert [int(v) for v in op(f"popc.b{b} %d, %a", "u32", [(f"b{b}", xs)])] == [bin(x).count("1") for x in xs]
    assert [int(v) for v in op(f"brev.b{b} %d, %a", f"b{b}", [(f"b{b}", xs)])] == \
        [int(f"{x:0{b}b}"[::-1], 2) for x in xs]


def bfe_ref(a, pos, ln, b, signed):
    """The ISA's pseudocode for bfe, literally."""
    a %= 1 << b
    msb = b - 1
    pos &= 0xFF
    ln &= 0xFF
    bit = lambda i: (a >> i) & 1
    sbit = 0 if (not signed or ln == 0) else bit(min(pos + ln - 1, msb))
    d = 0
    for i in range(msb + 1):
        v = bit(pos + i) if (i < ln and pos + i <= msb) else sbit
        d |= v << i
    return wrap(d, b, signed)


def bfi_ref(a, base, pos, ln, b):
    msb = b - 1
    pos &= 0xFF
    ln &= 0xFF
    f = base
    i = 0
    while i < ln and pos + i <= msb:
        f = (f & ~(1 << (pos + i))) | (((a >> i) & 1) << (pos + i))
        i += 1
    return f


@pytest.mark.parametrize("t", ["u32", "s32", "u64", "s64"])
def test_bfe(t):
    b = BITS[t]
    s = t[0] == "s"
    a0 = [0xF0F0_1234_89AB_CDEF % 2 ** b, 2 ** b - 1, 0x8000_0001 if b == 32 else 0x8000_0000_0000_0001, 0x7F]
    cases = [(a, p, l) for a in a0 for p in [0, 1, 4, b - 8, b - 1, b, b + 3, 255, 256 + 4]
             for l in [0, 1, 4, 8, b - 1, b, b + 1, 255, 256 + 3]]
    got = op(f"bfe.{t} %d, %a, %b, %c", t, [(t, [wrap(c[0], b, s) for c in cases]), ("u32", [c[1] for c in cases]),
                                           ("u32", [c[2] for c in cases])])
    assert [int(v) for v in got] == [bfe_ref(*c, b, s) for c in cases]


@pytest.mark.parametrize("b", [32, 64])
def test_bfi(b):
    cases = [(a, base, p, l) for a in [0xFFFF_FFFF_FFFF_FFFF % 2 ** b, 0x5]
             for base in [0, 0x1234_5678_9ABC_DEF0 % 2 ** b]
             for p in [0, 3, b - 4, b - 1, b, 255, 260] for l in [0, 1, 4, b, b + 2, 255, 300]]
    got = op(f"bfi.b{b} %d, %a, %b, %c, %e", f"b{b}", [(f"b{b}", [c[0] for c in cases]), (f"b{b}", [c[1] for c in cases]),
                                                    ("u32", [c[2] for c in cases]), ("u32", [c[3] for c in cases])])
    assert [int(v) for v in got] == [bfi_ref(*c, b) for c in cases]


PRMT_TABLE = {   # the ISA's table: d.b3 d.b2 d.b1 d.b0 per selector c[1:0]
    "f4e": ["3210", "4321", "5432", "6543"], "b4e": ["5670", "6701", "7012", "0123"],
    "rc8": ["0000", "1111", "2222", "3333"], "ecl": ["3210", "3211", "3222", "3333"],
    "ecr": ["0000", "1110", "2210", "3210"], "rc16": ["1010", "3232", "1010", "3232"],
}


def prmt_ref(a, b, c, mode):
    by = [(a >> (8 * i)) & 0xFF for i in range(4)] + [(b >> (8 * i)) & 0xFF for i in range(4)]
    d = 0
    if mode is None:
        for k in range(4):
            sel = (c >> (4 * k)) & 0xF
            v = by[sel & 7]
            if sel & 8:
                v = 0xFF if v & 0x80 else 0
            d |= v << (8 * k)
        return d
    row = PRMT_TABLE[mode][c & 3]
    for k in range(4):
        d |= by[int(row[3 - k])] << (8 * k)
    return d


@pytest.mark.parametrize("mode", [None, "f4e", "b4e", "rc8", "ecl", "ecr", "rc16"])
def test_prmt(mode):
    a, b = 0x8A_7B_06_F5, 0x44_C3_22_91
    cs = [0x3210, 0x7654, 0x0123, 0x4567, 0x8888, 0xFFFF, 0x9C1B, 0x0000, 1, 2, 3, 0xABCD]
    got = op(f"prmt.b32{'.' + mode if mode else ''} %d, %a, %b, %c", "b32",
             [("b32", [a] * len(cs)), ("b32", [b] * len(cs)), ("b32", cs)])
    assert [int(v) for v in got] == [prmt_ref(a, b, c, mode) for c in cs]
    if mode is None:
        assert int(got[0]) == a and int(got[1]) == b and int(got[2]) == 0xF5067B8A


def test_bfind():
    xs = [0, 1, 0x80000000, 0x00F00000, 0xFFFFFFFF]
    assert [int(v) for v in op("bfind.u32 %d, %a", "u32", [("u32", xs)])] == [0xFFFFFFFF, 0, 31, 23, 31]
    assert [int(v) for v in op("bfind.shiftamt.u32 %d, %a", "u32", [("u32", xs)])] == [0xFFFFFFFF, 31, 0, 8, 0]
    assert [int(v) for v in op("bfind.s32 %d, %a", "u32", [("s32", [0, -1, 5, -8])])] == [0xFFFFFFFF, 0xFFFFFFFF, 2, 2]


# ---------------------------------------------------------------------------------------------
# floats

CANON32 = 0x7FFFFFFF
SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.5, 3.0, 1e-40, -1e-40, 1e38, -1e38, 3.4028235e38, math.inf, -math.inf,
           math.nan, 1.17549435e-38, 2.0 ** -149, 1 / 3, 7.25, -0.1]


def f32vals(n=200, seed=5):
    r = np.random.default_rng(seed)
    x = (r.standard_normal(n) * np.exp(r.uniform(-20, 20, n))).astype(np.float32)
    return np.concatenate([np.array(SPECIAL, np.float32), x])


def expect_binop(fn, xs, ys, mode="rn"):
    out = []
    for x, y in zip(xs, ys):
        x, y = np.float32(x), np.float32(y)
        if np.isfinite(x) and np.isfinite(y) and not (fn is Fraction.__truediv__ and y == 0):
            v = fn(Fraction(float(x)), Fraction(float(y)))
            r = np.float32(round_f32(v, mode))
            if r == 0:   # the sign of an exact zero follows IEEE; take numpy's
                with np.errstate(all="ignore"):
                    r = {Fraction.__add__: x + y, Fraction.__sub__: x - y, Fraction.__mul__: x * y,
                         Fraction.__truediv__: x / y}[fn]
            out.append(r)
        else:
            with np.errstate(all="ignore"):
                out.append({Fraction.__add__: x + y, Fraction.__sub__: x - y, Fraction.__mul__: x * y,
                            Fraction.__truediv__: x / y}[fn])
    out = np.array(out, np.float32)
    b = out.view(np.uint32).copy()
    b[np.isnan(out)] = CANON32
    return b


@pytest.mark.parametrize("name,fn", [("add", Fraction.__add__), ("sub", Fraction.__sub__),
                                     ("mul", Fraction.__mul__), ("div", Fraction.__truediv__)])
def test_f32_arith_rn(name, fn):
    xs = f32vals()
    ys = np.roll(xs, 7)
    got = op(f"{name}.rn.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    assert (got.view(np.uint32) == expect_binop(fn, xs, ys)).all()


def test_f32_default_rounding_and_canonical_nan():
    # add/sub/mul without a rounding modifier round to nearest; NaN results are the canonical NaN
    xs = f32(np.array([0x7FC00001, 0xFFC00000, 0x7F800000, 0x3F800000], np.uint32))
    ys = f32(np.array([0x3F800000, 0x3F800000, 0xFF800000, 0x33800000], np.uint32))   # 1 + 2^-24 -> tie
    got = op("add.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    assert [hex(v) for v in got.view(np.uint32)] == ["0x7fffffff", "0x7fffffff", "0x7fffffff", "0x3f800000"]


def test_f32_ftz_sat():
    sub = 2.0 ** -140
    xs = np.array([sub, -sub, 2.0 ** -120, 0.75, -3.0, np.nan, 2.0, 0.25], np.float32)
    ys = np.array([0.0, -0.0, 2.0 ** -10, 0.5, 1.0, 1.0, 0.0, 0.0], np.float32)
    got = op("add.ftz.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    assert [hex(v) for v in got.view(np.uint32)[:2]] == ["0x0", "0x80000000"]     # sign-preserving zero
    got = op("mul.rn.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    assert got[2] == np.float32(2.0 ** -130)                                       # a subnormal result
    got = op("mul.rn.ftz.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    assert got[2] == 0 and not np.signbit(got[2])
    got = op("add.rn.sat.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    assert list(got[3:8]) == [1.0, 0.0, 0.0, 1.0, 0.25]                            # NaN -> +0.0
    assert got.view(np.uint32)[5] == 0


def test_f32_div_sqrt_rcp():
    xs = f32vals(100)
    got = op("sqrt.rn.f32 %d, %a", "f32", [("f32", xs)])
    with np.errstate(all="ignore"):
        exp = np.sqrt(xs.astype(np.float32))   # IEEE: correctly rounded
    eb = exp.view(np.uint32).copy()
    eb[np.isnan(exp)] = CANON32
    assert (got.view(np.uint32) == eb).all()
    assert np.signbit(op("sqrt.rn.f32 %d, %a", "f32", [("f32", [-0.0])])[0])
    got = op("rcp.rn.f32 %d, %a", "f32", [("f32", xs)])
    assert (got.view(np.uint32) == expect_binop(Fraction.__truediv__, np.ones_like(xs), xs)).all()
    got = op("div.rn.f32 %d, %a, %b", "f32", [("f32", [1.0, -1.0, 0.0, np.inf]), ("f32", [0.0, 0.0, 0.0, np.inf])])
    assert list(got.view(np.uint32)) == [0x7F800000, 0xFF800000, CANON32, CANON32]


def test_fma_rn_single_rounding():
    xs = f32vals(150, 9)
    ys = np.roll(xs, 3)
    zs = np.roll(xs, 11)
    # c = -round(a*b): the fused result is the exact rounding error of the product
    prod = (xs.astype(np.float64) * ys.astype(np.float64)).astype(np.float32)
    zs2 = -prod
    a = np.concatenate([xs, xs, [np.float32(2.0 ** -24 * (1 + 2.0 ** -23))]]).astype(np.float32)
    b = np.concatenate([ys, ys, [np.float32(1 - 2.0 ** -23)]]).astype(np.float32)
    c = np.concatenate([zs, zs2, [np.float32(1 + 2.0 ** -23)]]).astype(np.float32)
    got = op("fma.rn.f32 %d, %a, %b, %c", "f32", [("f32", a), ("f32", b), ("f32", c)])
    exp = []
    for x, y, z in zip(a, b, c):
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
            v = Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))
            r = np.float32(round_f32(v))
            if r == 0:
                r = np.float32(float(x) * float(y) + float(z))
            exp.append(r)
        else:
            with np.errstate(all="ignore"):
                exp.append(np.float32(np.float64(x) * np.float64(y) + np.float64(z)))
    exp = np.array(exp, np.float32)
    eb = exp.view(np.uint32).copy()
    eb[np.isnan(exp)] = CANON32
    gb = got.view(np.uint32)
    nz = exp != 0
    assert (gb[nz] == eb[nz]).all()
    # the last case: rounding a*b+c to float64 first, then float32, gives 0x3f800002 (double rounding)
    assert hex(gb[-1]) == "0x3f800001"
    # mad.rn.f32 is the same fused operation
    got2 = op("mad.rn.f32 %d, %a, %b, %c", "f32", [("f32", a), ("f32", b), ("f32", c)])
    assert (got2.view(np.uint32) == gb).all()


def test_f32_min_max():
    nan = np.nan
    xs = np.array([1.0, nan, nan, -0.0, 0.0, -1.0, np.inf, 2.0], np.float32)
    ys = np.array([nan, 2.0, nan, 0.0, -0.0, -2.0, 5.0, 2.0], np.float32)
    mn = op("min.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    mx = op("max.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    # one NaN -> the other operand; two NaNs -> the canonical NaN; -0.0 orders below +0.0
    assert [hex(v) for v in mn.view(np.uint32)] == ["0x3f800000", "0x40000000", "0x7fffffff", "0x80000000",
                                                    "0x80000000", "0xc0000000", "0x40a00000", "0x40000000"]
    assert [hex(v) for v in mx.view(np.uint32)] == ["0x3f800000", "0x40000000", "0x7fffffff", "0x0", "0x0",
                                                    "0xbf800000", "0x7f800000", "0x40000000"]
    mnn = op("min.NaN.f32 %d, %a, %b", "f32", [("f32", xs), ("f32", ys)])
    assert [hex(v) for v in mnn.view(np.uint32)[:3]] == ["0x7fffffff"] * 3


def test_f32_neg_abs():
    xs = np.array([0.0, -0.0, 1.5, -2.0, np.inf, 2.0 ** -140], np.float32)
    assert [hex(v) for v in op("neg.f32 %d, %a", "f32", [("f32", xs)]).view(np.uint32)] == \
        ["0x80000000", "0x0", "0xbfc00000", "0x40000000", "0xff800000", hex(0x80000000 | int(bits32(2.0 ** -140)))]
    assert [hex(v) for v in op("abs.f32 %d, %a", "f32", [("f32", xs)]).view(np.uint32)] == \
        ["0x0", "0x0", "0x3fc00000", "0x40000000", "0x7f800000", hex(int(bits32(2.0 ** -140)))]
    assert op("neg.ftz.f32 %d, %a", "f32", [("f32", xs)]).view(np.uint32)[5] == 0x80000000


def test_testp():
    xs = np.array([0.0, -0.0, 1.0, 2.0 ** -140, np.inf, -np.inf, np.nan, -3e38], np.float32)
    res = {k: list(op(f"testp.{k}.f32 %d, %a", "pred", [("f32", xs)]))
           for k in ("finite", "infinite", "number", "notanumber", "normal", "subnormal")}
    assert res["finite"] == [1, 1, 1, 1, 0, 0, 0, 1]
    assert res["infinite"] == [0, 0, 0, 0, 1, 1, 0, 0]
    assert res["number"] == [1, 1, 1, 1, 1, 1, 0, 1]
    assert res["notanumber"] == [0, 0, 0, 0, 0, 0, 1, 0]
    assert res["normal"] == [0, 0, 1, 0, 0, 0, 0, 1]
    assert res["subnormal"] == [0, 0, 0, 1, 0, 0, 0, 0]


def test_f64_arith():
    xs = np.array([1.0, 1 / 3, -2.5, 1e300, 7.0], np.float64)
    ys = np.array([3.0, 3.0, 0.5, 1e10, 0.0], np.float64)
    assert (op("add.rn.f64 %d, %a, %b", "f64", [("f64", xs), ("f64", ys)]) == xs + ys).all()
    assert (op("mul.rn.f64 %d, %a, %b", "f64", [("f64", xs), ("f64", ys)]) == xs * ys).all()
    with np.errstate(all="ignore"):
        assert (op("div.rn.f64 %d, %a, %b", "f64", [("f64", xs), ("f64", ys)]) == xs / ys).all()


def test_approximate_forms_are_errors():
    for insn in ("div.approx.f32 %d, %a, %b", "div.full.f32 %d, %a, %b", "add.rz.f32 %d, %a, %b"):
        with pytest.raises(PtxError, match="not supported"):
            op(insn, "f32", [("f32", [1.0]), ("f32", [3.0])])
    with pytest.raises(PtxError, match="not supported"):
        op("sqrt.approx.f32 %d, %a", "f32", [("f32", [2.0])])


# ---------------------------------------------------------------------------------------------
# comparisons and selection

def test_setp_int():
    xs, ys = pairs([0, 1, -1, 2 ** 31 - 1, -2 ** 31, 5], 32)
    for cmp, fn in [("eq", lambda x, y: x == y), ("ne", lambda x, y: x != y), ("lt", lambda x, y: x < y),
                    ("le", lambda x, y: x <= y), ("gt", lambda x, y: x > y), ("ge", lambda x, y: x >= y)]:
        got = op(f"setp.{cmp}.s32 %d, %a, %b", "pred", [("s32", xs), ("s32", ys)])
        assert list(got) == [int(fn(x, y)) for x, y in zip(xs, ys)], cmp
        u = lambda v: v % 2 ** 32
        got = op(f"setp.{cmp}.u32 %d, %a, %b", "pred", [("u32", xs), ("u32", ys)])
        assert list(got) == [int(fn(u(x), u(y))) for x, y in zip(xs, ys)], cmp
    for cmp, fn in [("lo", lambda x, y: x < y), ("ls", lambda x, y: x <= y), ("hi", lambda x, y: x > y),
                    ("hs", lambda x, y: x >= y)]:
        got = op(f"setp.{cmp}.u32 %d, %a, %b", "pred", [("u32", xs), ("u32", ys)])
        assert list(got) == [int(fn(x % 2 ** 32, y % 2 ** 32)) for x, y in zip(xs, ys)], cmp
    xs, ys = pairs(EDGE64, 64)
    got = op("setp.lt.s64 %d, %a, %b", "pred", [("s64", xs), ("s64", ys)])
    assert list(got) == [int(x < y) for x, y in zip(xs, ys)]
    got = op("setp.ne.b64 %d, %a, %b", "pred", [("b64", xs), ("b64", ys)])
    assert list(got) == [int(x != y) for x, y in zip(xs, ys)]


def test_setp_float_ordered_unordered():
    v = [1.0, 2.0, np.nan, -0.0, 0.0, np.inf]
    xs = np.array([x for x in v for _ in v], np.float32)
    ys = np.array([y for _ in v for y in v], np.float32)
    nan = np.isnan(xs) | np.isnan(ys)
    ref = {"eq": xs == ys, "ne": (xs != ys) & ~nan, "lt": xs < ys, "le": xs <= ys, "gt": xs > ys, "ge": xs >= ys}
    for k, r in list(ref.items()):
        got = op(f"setp.{k}.f32 %d, %a, %b", "pred", [("f32", xs), ("f32", ys)])
        assert list(got) == list(r.astype(int)), k
        got = op(f"setp.{k}u.f32 %d, %a, %b", "pred", [("f32", xs), ("f32", ys)])
        assert list(got) == list((r | nan).astype(int)), k + "u"
    assert list(op("setp.num.f32 %d, %a, %b", "pred", [("f32", xs), ("f32", ys)])) == list((~nan).astype(int))
    assert list(op("setp.nan.f32 %d, %a, %b", "pred", [("f32", xs), ("f32", ys)])) == list(nan.astype(int))


def test_setp_boolop_and_pair():
    xs = [1, 5, 1, 5]
    ys = [3, 3, 3, 3]
    cs = [0, 0, 1, 1]
    d, q = op("setp.lt.and.s32 %d|%q, %a, %b, %c", "pred", [("s32", xs), ("s32", ys), ("pred", cs)], q=True)
    assert list(d) == [0, 0, 1, 0] and list(q) == [0, 0, 0, 1]      # p = (a<b) and c, q = !(a<b) and c
    d, q = op("setp.lt.or.s32 %d|%q, %a, %b, !%c", "pred", [("s32", xs), ("s32", ys), ("pred", cs)], q=True)
    assert list(d) == [1, 1, 1, 0] and list(q) == [1, 1, 0, 1]
    d, q = op("setp.lt.xor.s32 %d|%q, %a, %b, %c", "pred", [("s32", xs), ("s32", ys), ("pred", cs)], q=True)
    assert list(d) == [1, 0, 0, 1] and list(q) == [0, 1, 1, 0]
    d, q = op("setp.ge.s32 %d|%q, %a, %b", "pred", [("s32", xs), ("s32", ys)], q=True)
    assert list(d) == [0, 1, 0, 1] and list(q) == [1, 0, 1, 0]


def test_selp_slct():
    got = op("selp.b32 %d, %a, %b, %c", "b32", [("b32", [1, 2, 3]), ("b32", [7, 8, 9]), ("pred", [1, 0, 1])])
    assert list(got) == [1, 8, 3]
    got = op("selp.f32 %d, %a, 0f3F800000, %b", "f32", [("f32", [5.0, 6.0]), ("pred", [0, 1])])
    assert list(got) == [1.0, 6.0]
    got = op("slct.u32.s32 %d, %a, %b, %c", "u32", [("u32", [1, 2, 3]), ("u32", [7, 8, 9]), ("s32", [0, -1, 5])])
    assert list(got) == [1, 8, 3]
    got = op("slct.s32.f32 %d, %a, %b, %c", "s32",
             [("s32", [1, 2, 3, 4]), ("s32", [7, 8, 9, 10]), ("f32", [-0.0, -1e-30, 2.0, -np.inf])])
    assert list(got) == [1, 8, 3, 10]                                   # -0.0 >= 0
    got = op("slct.ftz.s32.f32 %d, %a, %b, %c", "s32", [("s32", [1]), ("s32", [7]), ("f32", [-2.0 ** -140])])
    assert list(got) == [1]                                             # flushed to -0.0
    with pytest.raises(PtxError, match="NaN selector"):
        op("slct.s32.f32 %d, %a, %b, %c", "s32", [("s32", [1]), ("s32", [7]), ("f32", [np.nan])])


# ---------------------------------------------------------------------------------------------
# conversions

def int_range(t):
    b = BITS[t]
    return (-2 ** (b - 1), 2 ** (b - 1) - 1) if t[0] == "s" else (0, 2 ** b - 1)


@pytest.mark.parametrize("dt,at", [("s32", "s8"), ("u32", "s8"), ("u64", "s32"), ("s64", "u32"), ("u16", "u32"),
                                   ("s16", "s64"), ("u8", "s32"), ("s32", "u64"), ("u32", "s32")])
def test_cvt_int_int(dt, at):
    lo, hi = int_range(at)
    vals = sorted({lo, hi, 0, 1, -1 % (hi + 1) if lo == 0 else -1, 200, 300, 70000, -70000, 2 ** 40, -2 ** 40, 255})
    vals = [v for v in vals if lo <= v <= hi]
    b = BITS[dt]
    # without .sat: the low bits of the source, sign- or zero-extended by the *source* type
    got = op(f"cvt.{dt}.{at} %d, %a", dt, [(at, vals)])
    assert [int(v) for v in got] == [wrap(v, b, dt[0] == "s") for v in vals]
    dlo, dhi = int_range(dt)
    if dlo > lo or dhi < hi:   # .sat is only valid where saturation is possible
        got = op(f"cvt.sat.{dt}.{at} %d, %a", dt, [(at, vals)])
        assert [int(v) for v in got] == [max(dlo, min(dhi, v)) for v in vals]


def test_cvt_into_wider_register():
    # the result of a narrow destination type is extended to the register by the destination type
    got = op("cvt.s8.s32 %d, %a", "s8", [("s32", [200, -5, 5])], dreg=32)
    assert [hex(v) for v in got] == ["0xffffffc8", "0xfffffffb", "0x5"]
    got = op("cvt.u8.s32 %d, %a", "u8", [("s32", [300, -1])], dreg=32)
    assert [hex(v) for v in got] == ["0x2c", "0xff"]
    got = op("cvt.u16.u8 %d, %a", "u16", [("u8", [0xFF])], dreg=32)
    assert [hex(v) for v in got] == ["0xff"]


F2I = [2.5, -2.5, 0.5, -0.5, 1.5, -1.7, 3.49, 1e10, -1e10, np.nan, np.inf, -np.inf, 2.0 ** 31, -2.0 ** 31,
       2147483520.0, 4294967040.0, 1e20, -1e20, 0.0, -0.0, 65535.5, -32768.5, 2.0 ** 63, 2.0 ** 64, 1e-40]


@pytest.mark.parametrize("dt", ["s32", "u32", "s64", "u64", "s16", "u16"])
@pytest.mark.parametrize("rnd", ["rni", "rzi", "rmi", "rpi"])
def test_cvt_float_int(dt, rnd):
    # float -> integer saturates by default; NaN -> 0
    lo, hi = int_range(dt)
    fn = {"rni": lambda f: round(f), "rzi": math.trunc, "rmi": math.floor, "rpi": math.ceil}[rnd]
    xs = np.array(F2I, np.float32)
    exp = []
    for x in xs:
        if np.isnan(x):
            exp.append(0)
        elif np.isinf(x):
            exp.append(hi if x > 0 else lo)
        else:
            exp.append(max(lo, min(hi, fn(Fraction(float(x))))))
    got = op(f"cvt.{rnd}.{dt}.f32 %d, %a", dt, [("f32", xs)])
    assert [int(v) for v in got] == exp
    got = op(f"cvt.{rnd}.sat.{dt}.f32 %d, %a", dt, [("f32", xs)])   # .sat is redundant
    assert [int(v) for v in got] == exp
    got = op(f"cvt.{rnd}.{dt}.f64 %d, %a", dt, [("f64", xs.astype(np.float64))])
    assert [int(v) for v in got] == exp


I2F = [0, 1, -1, 16777217, -16777217, 16777219, 2 ** 31 - 1, -2 ** 31, 2 ** 63 - 1, -2 ** 63, 2 ** 64 - 1,
       123456789, 2 ** 60 + 2 ** 36 + 1, -(2 ** 60 + 2 ** 36 + 1), 2 ** 53 + 1, 33554435, 7]


@pytest.mark.parametrize("at", ["s32", "u32", "s64", "u64", "s16"])
@pytest.mark.parametrize("rnd", ["rn", "rz", "rm", "rp"])
def test_cvt_int_float(at, rnd):
    lo, hi = int_range(at)
    vals = [v for v in I2F if lo <= v <= hi]
    got = op(f"cvt.{rnd}.f32.{at} %d, %a", "f32", [(at, vals)])
    assert [float(v) for v in got] == [round_float(Fraction(v), rnd, "f32") for v in vals]
    got = op(f"cvt.{rnd}.f64.{at} %d, %a", "f64", [(at, vals)])
    assert [float(v) for v in got] == [round_float(Fraction(v), rnd, "f64") for v in vals]
    v16 = [v for v in [0, 1, -1, 2049, 2051, 65504, 65519, 65520, 70000, -70000, 4095, -2 ** 15] if lo <= v <= hi]
    got = op(f"cvt.{rnd}.f16.{at} %d, %a", "f16", [(at, v16)])
    assert [float(v) for v in got] == [round_float(Fraction(v), rnd, "f16") for v in v16]


def test_cvt_int_float_sat():
    got = op("cvt.rn.sat.f32.s32 %d, %a", "f32", [("s32", [5, -5, 0, 1])])
    assert list(got) == [1.0, 0.0, 0.0, 1.0]


F2H = [1 / 3, 65504.0, 65519.0, 65520.0, 1e5, -1e5, 2.0 ** -24, 2.0 ** -25, 3 * 2.0 ** -26, 2.0 ** -26,
       -2.0 ** -25 * 3, 1.0009765625, 1.00048828125, 0.1, -7.3]


@pytest.mark.parametrize("rnd", ["rn", "rz", "rm", "rp"])
def test_cvt_f32_f16(rnd):
    xs = np.array(F2H, np.float32)
    got = op(f"cvt.{rnd}.f16.f32 %d, %a", "f16", [("f32", xs)])
    assert [float(v) for v in got] == [round_float(Fraction(float(x)), rnd, "f16") for x in xs]
    spec = op(f"cvt.{rnd}.f16.f32 %d, %a", "f16", [("f32", [np.nan, np.inf, -np.inf, -0.0])])
    assert [hex(v) for v in spec.view(np.uint16)] == ["0x7fff", "0x7c00", "0xfc00", "0x8000"]


@pytest.mark.parametrize("rnd", ["rn", "rz", "rm", "rp"])
def test_cvt_f64_f32(rnd):
    xs = np.array([1 / 3, -1 / 3, 1e39, -1e39, 1e-46, 1.5 * 2.0 ** -149, 2.0 ** -150, 3.4028235677973366e38,
                   1 + 2.0 ** -24, 1 + 3 * 2.0 ** -25, 0.1], np.float64)
    got = op(f"cvt.{rnd}.f32.f64 %d, %a", "f32", [("f64", xs)])
    assert [float(v) for v in got] == [round_float(Fraction(float(x)), rnd, "f32") for x in xs]


def test_cvt_widen_float():
    h = np.array([0x3C00, 0x0001, 0x7BFF, 0xFC00, 0x8000, 0x3555], np.uint16).view(np.float16)
    got = op("cvt.f32.f16 %d, %a", "f32", [("f16", h)])
    assert (got == h.astype(np.float32)).all() and np.signbit(got[4])
    xs = np.array([1 / 3, 2.0 ** -149, -0.0, np.inf], np.float32)
    got = op("cvt.f64.f32 %d, %a", "f64", [("f32", xs)])
    assert (got == xs.astype(np.float64)).all() and np.signbit(got[2])
    assert op("cvt.f32.f16 %d, %a", "f32", [("f16", np.array([0x7E01], np.uint16).view(np.float16))]) \
        .view(np.uint32)[0] == CANON32


def test_cvt_round_to_integral():
    xs = np.array([2.5, -2.5, 3.5, -0.4, 1e30, np.nan, -0.0, 0.5, 1.5, -1.5, 8388609.0], np.float32)
    for rnd, fn in [("rni", np.rint), ("rzi", np.trunc), ("rmi", np.floor), ("rpi", np.ceil)]:
        got = op(f"cvt.{rnd}.f32.f32 %d, %a", "f32", [("f32", xs)])
        exp = fn(xs).astype(np.float32)
        eb = exp.view(np.uint32).copy()
        eb[np.isnan(exp)] = CANON32
        assert (got.view(np.uint32) == eb).all(), rnd
    got = op("cvt.sat.f32.f32 %d, %a", "f32", [("f32", [-1.0, 0.5, 2.0, np.nan])])
    assert list(got.view(np.uint32)) == [0, bits32(0.5), bits32(1.0), 0]
    got = op("cvt.ftz.f32.f32 %d, %a", "f32", [("f32", [2.0 ** -140, -2.0 ** -140, 1.0])])
    assert [hex(v) for v in got.view(np.uint32)] == ["0x0", "0x80000000", "0x3f800000"]
