"""tern/ptxsim: the PTX simulator (docs/cuda.md), checked instruction by instruction against the PTX ISA.

Each PTX snippet is also checked with `ptxas -arch=sm_90` when ptxas is installed, so the tests only
use valid PTX. Expected values come from the ISA's definitions (Python integers and fractions here),
not from the simulator."""

import json
import math
import os
import shutil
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
                "  add.s64 %addr, %base, %off;"]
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
    with np.errstate(all="ignore"):
        assert (op("mul.rn.f64 %d, %a, %b", "f64", [("f64", xs), ("f64", ys)]) == xs * ys).all()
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


# ---------------------------------------------------------------------------------------------
# moves, special registers, memory

def test_mov_pack_unpack_and_immediates():
    got = op("mov.b64 %d, {%a, %b}", "b64", [("b32", [0x11223344]), ("b32", [0xAABBCCDD])])
    assert int(got[0]) == 0xAABBCCDD11223344
    body = """
  ld.param.u64 %rd1, [out];
  mov.b64 %rd2, 0x0123456789ABCDEF;
  mov.b64 {%r1, %r2}, %rd2;
  mov.b32 {%h1, %h2}, %r1;
  mov.b32 %r3, {%h2, %h1};
  mov.f32 %f1, 0f3FC00000;
  mov.b32 %r4, %f1;
  mov.u32 %r5, -1;
  mov.s32 %r6, -0x10;
  mov.b32 %r7, WARP_SZ;
  st.global.v4.u32 [%rd1], {%r1, %r2, %r3, %r4};
  st.global.v2.u32 [%rd1+16], {%r5, %r6};
  st.global.u32 [%rd1+24], %r7;
  ret;"""
    out = np.zeros(8, np.uint32)
    sim(entry(body), "k", 1, 1, [out])
    assert [hex(v) for v in out[:7]] == ["0x89abcdef", "0x1234567", "0xcdef89ab", "0x3fc00000", "0xffffffff",
                                        "0xfffffff0", "0x20"]


def test_special_registers_3d():
    body = """
  ld.param.u64 %rd1, [out];
  mov.u32 %r1, %tid.x;  mov.u32 %r2, %tid.y;  mov.u32 %r3, %tid.z;
  mov.u32 %r4, %ntid.x; mov.u32 %r5, %ntid.y; mov.u32 %r6, %ntid.z;
  mov.u32 %r7, %ctaid.x; mov.u32 %r8, %ctaid.y; mov.u32 %r9, %ctaid.z;
  mov.u32 %r10, %nctaid.x; mov.u32 %r11, %nctaid.y; mov.u32 %r12, %nctaid.z;
  mov.u32 %r13, %laneid; mov.u32 %r14, %warpid;
  // linear thread index and block index (x fastest)
  mad.lo.s32 %r15, %r3, %r5, %r2;
  mad.lo.s32 %r15, %r15, %r4, %r1;
  mad.lo.s32 %r16, %r9, %r11, %r8;
  mad.lo.s32 %r16, %r16, %r10, %r7;
  mul.lo.s32 %r17, %r4, %r5;
  mul.lo.s32 %r17, %r17, %r6;
  mad.lo.s32 %r18, %r16, %r17, %r15;
  mul.wide.u32 %rd2, %r18, 16;
  add.s64 %rd3, %rd1, %rd2;
  shl.b32 %r2, %r2, 8;  shl.b32 %r3, %r3, 16;  or.b32 %r1, %r1, %r2;  or.b32 %r1, %r1, %r3;
  shl.b32 %r8, %r8, 8;  shl.b32 %r9, %r9, 16;  or.b32 %r7, %r7, %r8;  or.b32 %r7, %r7, %r9;
  shl.b32 %r14, %r14, 8; or.b32 %r13, %r13, %r14;
  shl.b32 %r5, %r5, 8; shl.b32 %r6, %r6, 16; or.b32 %r4, %r4, %r5; or.b32 %r4, %r4, %r6;
  shl.b32 %r11, %r11, 8; shl.b32 %r12, %r12, 16; or.b32 %r10, %r10, %r11; or.b32 %r10, %r10, %r12;
  xor.b32 %r4, %r4, %r10;
  st.global.v4.u32 [%rd3], {%r1, %r7, %r13, %r4};
  ret;"""
    grid, block = (3, 2, 2), (5, 3, 4)
    nt = 60
    out = np.zeros((12 * nt, 4), np.uint32)
    sim(entry(body), "k", grid, block, [out])
    for B in range(12):
        bx, by, bz = B % 3, (B // 3) % 2, B // 6
        for t in range(nt):
            tx, ty, tz = t % 5, (t // 5) % 3, t // 15
            row = out[B * nt + t]
            assert int(row[0]) == tx | ty << 8 | tz << 16
            assert int(row[1]) == bx | by << 8 | bz << 16
            assert int(row[2]) == (t % 32) | (t // 32) << 8
            assert int(row[3]) == (5 | 3 << 8 | 4 << 16) ^ (3 | 2 << 8 | 2 << 16)


def test_ld_st_widths_and_extension():
    body = """
  ld.param.u64 %rd1, [out];
  ld.param.u64 %rd2, [inp];
  ld.global.s8 %r1, [%rd2];
  ld.global.u8 %r2, [%rd2];
  ld.global.s16 %r3, [%rd2+2];
  ld.global.u16 %r4, [%rd2+2];
  ld.global.s32 %rd3, [%rd2+4];
  ld.global.u32 %rd4, [%rd2+4];
  ld.global.b64 %rd5, [%rd2+8];
  ld.global.s8 %h1, [%rd2+1];
  cvt.u32.u16 %r5, %h1;
  st.global.u32 [%rd1], %r1;
  st.global.u32 [%rd1+4], %r2;
  st.global.u32 [%rd1+8], %r3;
  st.global.u32 [%rd1+12], %r4;
  st.global.u64 [%rd1+16], %rd3;
  st.global.u64 [%rd1+24], %rd4;
  st.global.u64 [%rd1+32], %rd5;
  st.global.u32 [%rd1+40], %r5;
  ld.global.v2.u32 {%r6, %r7}, [%rd2+8];
  st.global.v2.u32 [%rd1+48], {%r7, %r6};
  ld.global.v4.u16 {%h2, %h3, %h4, %h5}, [%rd2+8];
  st.global.v4.u16 [%rd1+56], {%h5, %h4, %h3, %h2};
  ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd2+16];
  st.global.v4.f32 [%rd1+64], {%f4, %f3, %f2, %f1};
  st.global.u8 [%rd1+80], %r4;
  st.global.u16 [%rd1+82], %r1;
  ret;"""
    inp = np.zeros(32, np.uint8)
    inp[:16] = [0xF0, 0x85, 0x34, 0x92, 0x01, 0x00, 0x00, 0x80, 1, 2, 3, 4, 5, 6, 7, 8]
    inp[16:32] = np.array([1.5, -2.0, 3.25, 0.0], np.float32).view(np.uint8)
    out = np.zeros(96, np.uint8)
    sim(entry(body, params=".param .u64 out, .param .u64 inp"), "k", 1, 1, [out, inp])
    u32 = out[:48].view(np.uint32)
    assert [hex(v) for v in u32[[0, 1, 2, 3, 10]]] == ["0xfffffff0", "0xf0", "0xffff9234", "0x9234", "0xff85"]
    u64 = out[16:40].view(np.uint64)
    assert [hex(v) for v in u64] == ["0xffffffff80000001", "0x80000001", "0x807060504030201"]
    assert [hex(v) for v in out[48:56].view(np.uint32)] == ["0x8070605", "0x4030201"]
    assert [hex(v) for v in out[56:64].view(np.uint16)] == ["0x807", "0x605", "0x403", "0x201"]
    assert list(out[64:80].view(np.float32)) == [0.0, 3.25, -2.0, 1.5]
    assert out[80] == 0x34 and out[82:84].view(np.uint16)[0] == 0xFFF0


def test_access_faults():
    body = """
  ld.param.u64 %rd1, [out];
  ld.param.u32 %r9, [n];
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd2, %r1, 4;
  add.s64 %rd3, %rd1, %rd2;
  setp.lt.u32 %p1, %r1, %r9;
  @%p1 ld.global.u32 %r2, [%rd3];
  add.s32 %r2, %r2, 1;
  @%p1 st.global.u32 [%rd3], %r2;
  ret;"""
    text = entry(body, params=".param .u64 out, .param .u32 n")
    out = np.arange(5, dtype=np.uint32)
    sim(text, "k", 1, 8, [out, 5])       # predicated-off lanes do not access memory
    assert list(out) == [1, 2, 3, 4, 5]
    with pytest.raises(PtxError) as e:
        sim(text, "k", 1, 8, [out, 8])
    msg = str(e.value)
    assert "out of bounds" in msg and "thread (5,0,0)" in msg and "ld.global.u32 %r2, [%rd3]" in msg
    assert "buffer parameter 0 (out)" in msg
    mis = entry("""
  ld.param.u64 %rd1, [out];
  ld.global.u32 %r1, [%rd1+2];
  ret;""")
    with pytest.raises(PtxError, match="not aligned"):
        sim(mis, "k", 1, 1, [np.zeros(4, np.uint32)])
    vec = entry("""
  ld.param.u64 %rd1, [out];
  ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd1+8];
  ret;""")
    with pytest.raises(PtxError, match="16 bytes.*not aligned"):
        sim(vec, "k", 1, 1, [np.zeros(16, np.uint32)])
    wild = entry("""
  mov.u64 %rd1, 0x1000;
  ld.u32 %r1, [%rd1];
  ret;""")
    with pytest.raises(PtxError, match="not a generic address"):
        sim(wild, "k", 1, 1, [np.zeros(4, np.uint32)])


def test_shared_memory_garbage_generic_and_static():
    body = """
  .shared .align 4 .b32 sm[64];
  .shared .align 8 .b64 sm2[2];
  ld.param.u64 %rd1, [out];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, sm;
  shl.b32 %r3, %r1, 2;
  add.s32 %r4, %r2, %r3;
  and.b32 %r5, %r1, 1;
  setp.eq.u32 %p1, %r5, 0;
  @%p1 st.shared.u32 [%r4], %r1;
  setp.eq.u32 %p2, %r1, 0;
  @%p2 st.shared.u32 [sm+4], 77;
  bar.sync 0;
  // generic loads through cvta
  mov.u64 %rd2, sm;
  cvta.shared.u64 %rd3, %rd2;
  mul.wide.u32 %rd4, %r1, 4;
  add.s64 %rd5, %rd3, %rd4;
  ld.u32 %r6, [%rd5];
  cvta.to.shared.u64 %rd6, %rd5;
  ld.shared.u32 %r7, [%rd6];
  add.s64 %rd7, %rd1, %rd4;
  st.global.u32 [%rd7], %r6;
  st.global.u32 [%rd7+256], %r7;
  ld.u32 %r8, [sm+8];
  st.global.u32 [%rd7+512], %r8;
  ret;"""
    out = np.zeros(3 * 64, np.uint32)
    sim(entry(body), "k", 1, 64, [out])
    exp = [i if i % 2 == 0 else 0xA5A5A5A5 for i in range(64)]   # shared memory starts as garbage
    exp[1] = 77
    assert list(out[:64]) == exp and list(out[64:128]) == exp
    assert (out[128:] == 2).all()
    # each block has its own shared memory: a second block sees garbage, not block 0's values
    out2 = np.zeros(3 * 64 * 2, np.uint32)
    body2 = body.replace("st.global.u32 [%rd7+256], %r7;", "").replace("st.global.u32 [%rd7+512], %r8;", "")
    sim(entry(body2), "k", 2, 64, [out2])
    assert list(out2[:64]) == exp


def test_shared_bounds():
    body = """
  .shared .align 4 .b32 sm[8];
  .shared .align 4 .b32 other[8];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, sm;
  shl.b32 %r3, %r1, 2;
  add.s32 %r4, %r2, %r3;
  st.shared.u32 [%r4], %r1;
  ret;"""
    sim(entry(body), "k", 1, 8, [np.zeros(1, np.uint32)])
    with pytest.raises(PtxError, match=r"out of bounds.*\.shared variable sm.*|thread \(8,0,0\)"):
        sim(entry(body), "k", 1, 9, [np.zeros(1, np.uint32)])


def test_local_arrays():
    body = """
  .local .align 4 .b8 arr[16];
  ld.param.u64 %rd1, [out];
  mov.u32 %r1, %tid.x;
  mov.u64 %rd2, arr;
  mov.u32 %r2, 0;
L1:
  mad.lo.s32 %r3, %r1, 10, %r2;
  mul.wide.u32 %rd3, %r2, 4;
  add.s64 %rd4, %rd2, %rd3;
  st.local.u32 [%rd4], %r3;
  add.s32 %r2, %r2, 1;
  setp.lt.u32 %p1, %r2, 3;
  @%p1 bra L1;
  cvta.local.u64 %rd5, %rd2;
  ld.u32 %r4, [%rd5];
  ld.u32 %r5, [%rd5+4];
  ld.local.u32 %r6, [arr+8];
  ld.local.u32 %r7, [arr+12];
  mov.u32 %r8, %ctaid.x;
  mad.lo.s32 %r9, %r8, 20, %r1;
  mul.wide.u32 %rd6, %r9, 16;
  add.s64 %rd7, %rd1, %rd6;
  st.global.v4.u32 [%rd7], {%r4, %r5, %r6, %r7};
  ret;"""
    out = np.zeros((40, 4), np.uint32)
    sim(entry(body), "k", 2, 20, [out])
    for t in range(40):
        tx = t % 20
        assert list(out[t]) == [tx * 10, tx * 10 + 1, tx * 10 + 2, 0xC3C3C3C3]   # arr[3] never written
    with pytest.raises(PtxError, match="out of bounds"):
        sim(entry(body.replace("[arr+12]", "[arr+16]")), "k", 1, 1, [out])


def test_global_and_const_variables():
    pre = (".global .align 4 .u32 gtab[4] = {1, 2, 3, 4};\n"
           ".global .align 8 .u64 gcount;\n"
           ".const .align 4 .f32 ctab[2] = {0f3F800000, 0f40000000};\n\n")
    body = """
  ld.param.u64 %rd1, [out];
  ld.global.u32 %r1, [gtab+8];
  mov.u64 %rd2, gtab;
  ld.global.u32 %r2, [%rd2+4];
  ld.const.f32 %f1, [ctab+4];
  mov.b32 %r3, %f1;
  ld.global.u64 %rd3, [gcount];
  cvt.u32.u64 %r4, %rd3;
  atom.global.add.u32 %r5, [gtab], 10;
  ld.global.u32 %r6, [gtab];
  st.global.v4.u32 [%rd1], {%r1, %r2, %r3, %r4};
  st.global.v2.u32 [%rd1+16], {%r5, %r6};
  ret;"""
    out = np.zeros(6, np.uint32)
    text = entry(body, pre=pre)
    sim(text, "k", 1, 1, [out])
    assert list(out) == [3, 2, 0x40000000, 0, 1, 11]
    sim(text, "k", 1, 1, [out])   # every launch starts from the module's initializers
    assert list(out) == [3, 2, 0x40000000, 0, 1, 11]


def test_kernel_parameters():
    params = ".param .u64 out, .param .s64 a, .param .u32 b, .param .f32 c, .param .s32 d, .param .u16 e, .param .f64 f"
    body = """
  ld.param.u64 %rd1, [out];
  ld.param.s64 %rd2, [a];
  ld.param.u32 %r1, [b];
  ld.param.f32 %f1, [c];
  ld.param.s32 %r2, [d];
  ld.param.u16 %h1, [e];
  ld.param.f64 %fd1, [f];
  st.global.u64 [%rd1], %rd2;
  st.global.u32 [%rd1+8], %r1;
  st.global.f32 [%rd1+12], %f1;
  st.global.u32 [%rd1+16], %r2;
  st.global.u16 [%rd1+20], %h1;
  st.global.f64 [%rd1+24], %fd1;
  ret;"""
    regs = "  .reg .b16 %h<4>;\n  .reg .b32 %r<4>;\n  .reg .b64 %rd<4>;\n  .reg .f32 %f<4>;\n  .reg .f64 %fd<2>;\n"
    text = entry(body, params=params, regs=regs)
    out = np.zeros(32, np.uint8)
    sim(text, "k", 1, 1, [out, -3, 0xFFFFFFFF, 0.1, -7, 65535, 1 / 3])
    assert out[:8].view(np.int64)[0] == -3
    assert out[8:12].view(np.uint32)[0] == 0xFFFFFFFF
    assert out[12:16].view(np.float32)[0] == np.float32(0.1)
    assert out[16:20].view(np.int32)[0] == -7
    assert out[20:22].view(np.uint16)[0] == 65535
    assert out[24:32].view(np.float64)[0] == 1 / 3
    with pytest.raises(PtxError, match="does not fit"):
        sim(text, "k", 1, 1, [out, -3, 2 ** 32, 0.1, -7, 1, 0.0])
    with pytest.raises(PtxError, match="not a buffer"):
        sim(text, "k", 1, 1, [out, -3, out, 0.1, -7, 1, 0.0])
    with pytest.raises(PtxError, match="parameter"):
        sim(text, "k", 1, 1, [out])


def test_noncontiguous_buffer_is_copied_back():
    body = """
  ld.param.u64 %rd1, [out];
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd2, %r1, 4;
  add.s64 %rd3, %rd1, %rd2;
  st.global.u32 [%rd3], %r1;
  ret;"""
    base = np.zeros(16, np.uint32)
    view = base[::2]
    sim(entry(body), "k", 1, 8, [view])
    assert list(base) == [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0]


# ---------------------------------------------------------------------------------------------
# control flow, barriers, warp collectives

GID = """
  mov.u32 %r1, %tid.x;
  mov.u32 %r20, %ctaid.x;
  mov.u32 %r21, %ntid.x;
  mad.lo.s32 %r22, %r20, %r21, %r1;
  ld.param.u64 %rd1, [out];
  mul.wide.u32 %rd2, %r22, 4;
  add.s64 %rd3, %rd1, %rd2;
"""


def test_divergence_and_reconvergence():
    # lane-dependent loop trip counts and nested if/else, then a full-warp shuffle: it needs every
    # lane back at the same instruction
    body = GID + """
  mov.u32 %r2, 0;
  and.b32 %r3, %r1, 7;
  setp.eq.u32 %p1, %r3, 0;
  @%p1 bra SKIP;
LOOP:
  add.s32 %r2, %r2, %r3;
  sub.s32 %r3, %r3, 1;
  setp.ne.u32 %p2, %r3, 0;
  @%p2 bra LOOP;
SKIP:
  and.b32 %r4, %r1, 1;
  setp.eq.u32 %p3, %r4, 0;
  @%p3 bra EVEN;
  and.b32 %r5, %r1, 2;
  setp.eq.u32 %p4, %r5, 0;
  @%p4 bra ODD_A;
  add.s32 %r2, %r2, 1000;
  bra.uni ODD_END;
ODD_A:
  add.s32 %r2, %r2, 2000;
ODD_END:
  bra.uni JOIN;
EVEN:
  mul.lo.s32 %r2, %r2, 3;
JOIN:
  shfl.sync.bfly.b32 %r6, %r2, 1, 31, -1;
  add.s32 %r7, %r2, %r6;
  st.global.u32 [%rd3], %r7;
  ret;"""

    def val(t):
        k = t % 8
        v = k * (k + 1) // 2
        if t % 2 == 0:
            return v * 3
        return v + (1000 if t & 2 else 2000)
    out = np.zeros(128, np.uint32)
    sim(entry(body), "k", 2, 64, [out])
    assert [int(x) for x in out] == [val(t % 64) + val((t % 64) ^ 1) for t in range(128)]


def test_exited_threads_do_not_block_barriers():
    body = GID + """
  .shared .align 4 .b32 sm[64];
  setp.ge.u32 %p1, %r1, 40;
  @%p1 exit;
  mov.u32 %r2, sm;
  shl.b32 %r3, %r1, 2;
  add.s32 %r4, %r2, %r3;
  st.shared.u32 [%r4], %r1;
  bar.sync 0;
  add.s32 %r5, %r1, 1;
  rem.u32 %r5, %r5, 40;
  shl.b32 %r5, %r5, 2;
  add.s32 %r6, %r2, %r5;
  ld.shared.u32 %r7, [%r6];
  st.global.u32 [%rd3], %r7;
  ret;"""
    out = np.zeros(64, np.uint32)
    sim(entry(body), "k", 1, 64, [out])
    assert list(out[:40]) == [(t + 1) % 40 for t in range(40)] and not out[40:].any()


def test_barrier_divergent_arrival_and_tree_reduction():
    # threads arrive at the barrier at different times (lane-dependent work), then a shared-memory
    # tree reduction with a barrier per level
    body = GID + """
  .shared .align 4 .b32 sm[256];
  mov.u32 %r2, 0;
  mov.u32 %r3, 0;
W:
  setp.ge.u32 %p1, %r3, %r1;
  @%p1 bra WDONE;
  add.s32 %r2, %r2, 1;
  add.s32 %r3, %r3, 1;
  bra.uni W;
WDONE:
  mov.u32 %r4, sm;
  shl.b32 %r5, %r1, 2;
  add.s32 %r6, %r4, %r5;
  st.shared.u32 [%r6], %r2;
  bar.sync 0;
  mov.u32 %r7, 128;
RED:
  setp.ge.u32 %p2, %r1, %r7;
  @%p2 bra RSKIP;
  shl.b32 %r8, %r7, 2;
  add.s32 %r9, %r6, %r8;
  ld.shared.u32 %r10, [%r9];
  ld.shared.u32 %r11, [%r6];
  add.s32 %r11, %r11, %r10;
  st.shared.u32 [%r6], %r11;
RSKIP:
  bar.sync 0;
  shr.u32 %r7, %r7, 1;
  setp.ne.u32 %p3, %r7, 0;
  @%p3 bra RED;
  ld.shared.u32 %r12, [sm];
  st.global.u32 [%rd3], %r12;
  ret;"""
    out = np.zeros(512, np.uint32)
    sim(entry(body), "k", 2, 256, [out])
    assert (out == sum(range(256))).all()


def test_bar_sync_at_different_instructions():
    body = """
  mov.u32 %r1, %tid.x;
  setp.lt.u32 %p1, %r1, 16;
  @%p1 bra A;
  BAR 0;
  bra.uni END;
A:
  BAR 0;
END:
  ret;"""
    # bar.sync is barrier.sync.aligned: every thread must execute the same barrier instruction
    with pytest.raises(PtxError, match="different instructions"):
        sim(entry(body.replace("BAR", "bar.sync")), "k", 1, 64, [np.zeros(1, np.uint32)])
    # barrier.sync (not .aligned) may be reached at different instructions
    sim(entry(body.replace("BAR", "barrier.sync")), "k", 1, 64, [np.zeros(1, np.uint32)])


def test_deadlocks():
    body = """
  mov.u32 %r1, %tid.x;
  setp.eq.u32 %p1, %r1, 0;
  @%p1 bra A;
  shfl.sync.idx.b32 %r2, %r1, 0, 31, -1;
  bra.uni END;
A:
  bar.sync 0;
END:
  ret;"""
    with pytest.raises(PtxError, match="deadlock"):
        sim(entry(body), "k", 1, 32, [np.zeros(1, np.uint32)])
    body2 = """
  mov.u32 %r1, %tid.x;
  setp.eq.u32 %p1, %r1, 0;
  @%p1 bra A;
  barrier.sync 1;
  bra.uni END;
A:
  barrier.sync 0;
END:
  ret;"""
    with pytest.raises(PtxError, match="different barriers"):
        sim(entry(body2), "k", 1, 64, [np.zeros(1, np.uint32)])


def test_infinite_loop_step_limit():
    body = "L:\n  bra.uni L;\n  ret;"
    with pytest.raises(PtxError, match="steps"):
        sim(entry(body), "k", 1, 1, [np.zeros(1, np.uint32)], max_steps=1000)


def shfl_ref(mode, vals, b, c, mask=0xFFFFFFFF):
    """The ISA's pseudocode, per lane: (value, predicate)."""
    out = []
    for lane in range(len(vals)):
        bval, cval, seg = b[lane] & 31, c[lane] & 31, (c[lane] >> 8) & 31
        maxl = (lane & seg) | (cval & ~seg)
        minl = lane & seg
        if mode == "up":
            j = lane - bval
            p = j >= maxl
        elif mode == "down":
            j = lane + bval
            p = j <= maxl
        elif mode == "bfly":
            j = lane ^ bval
            p = j <= maxl
        else:
            j = minl | (bval & ~seg)
            p = j <= maxl
        if not p:
            j = lane
        out.append((vals[j], int(p)))
    return out


SHFL = """
  ld.param.u64 %rd1, [out];
  ld.param.u64 %rd4, [pb];
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd2, %r1, 4;
  add.s64 %rd5, %rd4, %rd2;
  ld.global.u32 %r10, [%rd5];
  ld.global.u32 %r11, [%rd5+128];
  mul.lo.s32 %r2, %r1, 3;
  add.s32 %r2, %r2, 100;
  mul.wide.u32 %rd2, %r1, 8;
  add.s64 %rd3, %rd1, %rd2;
  shfl.sync.MODE.b32 %r3|%p1, %r2, %r10, %r11, -1;
  selp.u32 %r4, 1, 0, %p1;
  st.global.v2.u32 [%rd3], {%r3, %r4};
  ret;"""


@pytest.mark.parametrize("mode", ["up", "down", "bfly", "idx"])
def test_shfl_modes(mode):
    vals = [t * 3 + 100 for t in range(32)]
    r = np.random.default_rng(len(mode))
    for c_kind in ("plain", "segments", "mixed"):
        b = [int(x) for x in r.integers(0, 40, 32)]       # >= 32 too: only b[4:0] counts
        if c_kind == "plain":
            c = [0 if mode == "up" else 0x1F] * 32
        elif c_kind == "segments":   # width 8: c = ((32 - width) << 8) | clamp
            c = [(24 << 8) | (0 if mode == "up" else 0x1F)] * 32
        else:
            c = [int(x) for x in r.integers(0, 1 << 13, 32)]
        out = np.zeros((32, 2), np.uint32)
        pb = np.array(b + c, np.uint32)
        sim(entry(SHFL.replace("MODE", mode), params=".param .u64 out, .param .u64 pb"), "k", 1, 32, [out, pb])
        assert [tuple(int(v) for v in row) for row in out] == shfl_ref(mode, vals, b, c), (mode, c_kind)


def test_shfl_partial_warp_and_errors():
    # a block of 40 threads: warp 1 has 8 lanes; its membermask is 0xff
    body = GID + """
  mov.u32 %r2, %warpid;
  setp.eq.u32 %p1, %r2, 1;
  selp.b32 %r3, 0xff, 0xffffffff, %p1;
  mul.lo.s32 %r4, %r1, 10;
  shfl.sync.bfly.b32 %r5, %r4, SRC, 31, %r3;
  st.global.u32 [%rd3], %r5;
  ret;"""
    out = np.zeros(40, np.uint32)
    sim(entry(body.replace("SRC", "4")), "k", 1, 40, [out])
    assert list(out) == [(t ^ 4) * 10 for t in range(40)]
    # reading a lane outside the membermask (lane 9 does not exist in warp 1): unpredictable -> error
    with pytest.raises(PtxError, match="not in the membermask"):
        sim(entry(body.replace("SRC", "8")), "k", 1, 40, [out])
    # membermask naming lanes that do not exist
    with pytest.raises(PtxError, match="do not\\s+exist|exited"):
        sim(entry(body.replace("0xff,", "0xffff,").replace("SRC", "1")), "k", 1, 40, [out])
    # the executing lane must be in its own membermask
    with pytest.raises(PtxError, match="not in its membermask"):
        sim(entry(body.replace("0xff,", "0xfe,").replace("SRC", "1")), "k", 1, 40, [out])


def test_shfl_in_divergent_code_with_submasks():
    body = GID + """
  setp.lt.u32 %p1, %r1, 16;
  @%p1 bra LOW;
  shfl.sync.down.b32 %r2|%p2, %r1, 2, 31, 0xffff0000;
  add.s32 %r2, %r2, 1000;
  bra.uni END;
LOW:
  shfl.sync.up.b32 %r2|%p2, %r1, 3, 0, 0x0000ffff;
END:
  selp.u32 %r3, 1, 0, %p2;
  shl.b32 %r3, %r3, 16;
  or.b32 %r2, %r2, %r3;
  st.global.u32 [%rd3], %r2;
  ret;"""
    out = np.zeros(32, np.uint32)
    sim(entry(body), "k", 1, 32, [out])
    exp = []
    for t in range(32):
        if t < 16:
            v, p = (t - 3, 1) if t >= 3 else (t, 0)
        else:
            v, p = (t + 2, 1) if t + 2 <= 31 else (t, 0)
            v += 1000
        exp.append(v | p << 16)
    assert list(out) == exp
    # a full membermask in divergent code: the other half never arrives
    bad = body.replace("0xffff0000", "0xffffffff")
    with pytest.raises(PtxError, match="deadlock|different membermasks"):
        sim(entry(bad), "k", 1, 32, [out])


def test_shfl_after_exit_is_an_error():
    body = GID + """
  setp.eq.u32 %p1, %r1, 5;
  @%p1 exit;
  shfl.sync.idx.b32 %r2, %r1, 0, 31, -1;
  st.global.u32 [%rd3], %r2;
  ret;"""
    with pytest.raises(PtxError, match="exited"):
        sim(entry(body), "k", 1, 32, [np.zeros(32, np.uint32)])


def test_vote():
    body = GID + """
  mov.u32 %r2, %warpid;
  setp.eq.u32 %p5, %r2, 1;
  selp.b32 %r9, 0xfff, 0xffffffff, %p5;
  rem.u32 %r3, %r1, 3;
  setp.eq.u32 %p1, %r3, 0;
  vote.sync.ballot.b32 %r4, %p1, %r9;
  vote.sync.ballot.b32 %r5, !%p1, %r9;
  vote.sync.any.pred %p2, %p1, %r9;
  vote.sync.all.pred %p3, !%p1, %r9;
  setp.lt.u32 %p6, %r1, 100;
  vote.sync.uni.pred %p4, %p6, %r9;
  selp.u32 %r6, 1, 0, %p2;
  selp.u32 %r7, 2, 0, %p3;
  selp.u32 %r8, 4, 0, %p4;
  or.b32 %r6, %r6, %r7;
  or.b32 %r6, %r6, %r8;
  mul.wide.u32 %rd2, %r22, 12;
  add.s64 %rd3, %rd1, %rd2;
  st.global.u32 [%rd3], %r4;
  st.global.u32 [%rd3+4], %r5;
  st.global.u32 [%rd3+8], %r6;
  ret;"""
    out = np.zeros((44, 3), np.uint32)
    sim(entry(body), "k", 1, 44, [out])
    for t in range(44):
        w = t // 32
        lanes = range(32) if w == 0 else range(12)
        ball = sum(1 << l for l in lanes if (w * 32 + l) % 3 == 0)
        mask = 0xFFFFFFFF if w == 0 else 0xFFF
        assert int(out[t, 0]) == ball and int(out[t, 1]) == mask & ~ball
        assert int(out[t, 2]) == 1 | 0 | 4


def test_bar_warp_sync_and_activemask():
    body = GID + """
  setp.lt.u32 %p1, %r1, 8;
  @%p1 bra LOW;
  bar.warp.sync 0xffffff00;
  activemask.b32 %r2;
  bra.uni END;
LOW:
  bar.warp.sync 0xff;
  activemask.b32 %r2;
END:
  st.global.u32 [%rd3], %r2;
  ret;"""
    out = np.zeros(32, np.uint32)
    sim(entry(body), "k", 1, 32, [out])
    assert list(out) == [0xFF] * 8 + [0xFFFFFF00] * 24
    with pytest.raises(PtxError, match="deadlock|different membermasks"):
        sim(entry(body.replace("0xffffff00", "0xffffffff")), "k", 1, 32, [out])


# ---------------------------------------------------------------------------------------------
# atomics

ATOM_ONE = GID + """
  ld.param.u64 %rd4, [cnt];
  ATOM
  st.global.u32 [%rd3], %r5;
  ret;"""


def test_atom_add_contention_across_blocks():
    text = entry(ATOM_ONE.replace("ATOM", "atom.global.add.u32 %r5, [%rd4], 1;"), params=".param .u64 out, .param .u64 cnt")
    out = np.zeros(1024, np.uint32)
    cnt = np.zeros(1, np.uint32)
    sim(text, "k", 8, 128, [out, cnt])
    assert cnt[0] == 1024 and sorted(out) == list(range(1024))   # every old value exactly once
    # several waves of blocks give the same result
    old = os.environ.get("TERN_PTXSIM_WAVE")
    os.environ["TERN_PTXSIM_WAVE"] = "128"
    try:
        cnt[:] = 0
        sim(text, "k", 8, 128, [out, cnt])
    finally:
        if old is None:
            del os.environ["TERN_PTXSIM_WAVE"]
        else:
            os.environ["TERN_PTXSIM_WAVE"] = old
    assert cnt[0] == 1024 and sorted(out) == list(range(1024))
    # wrapping: counters start near the top
    cnt[:] = 2 ** 32 - 10
    sim(text, "k", 1, 20, [out[:20], cnt])
    assert cnt[0] == 10 and sorted(int(v) for v in out[:20]) == sorted((2 ** 32 - 10 + k) % 2 ** 32 for k in range(20))


def test_atom_ops_values():
    def run(insn, init, n=40, t="u32"):
        text = entry(ATOM_ONE.replace("ATOM", insn), params=".param .u64 out, .param .u64 cnt")
        out = np.zeros(n, np.uint32)
        cnt = np.array([init], NP[t])
        sim(text, "k", 1, n, [out, cnt])
        return [int(v) for v in out], int(cnt[0])
    old, fin = run("atom.global.or.b32 %r5, [%rd4], %r1;", 0)
    assert fin == 63 and set(old) <= set(range(64))
    old, fin = run("atom.global.xor.b32 %r5, [%rd4], %r1;", 5)
    x = 5
    for t in range(40):
        x ^= t
    assert fin == x
    old, fin = run("atom.global.and.b32 %r5, [%rd4], %r1;", 0xFFFF)
    assert fin == 0
    old, fin = run("atom.global.max.s32 %r5, [%rd4], %r1;", 2 ** 32 - 5, t="u32")
    assert fin == 39                                   # -5 < 39 as .s32
    old, fin = run("atom.global.max.u32 %r5, [%rd4], %r1;", 2 ** 32 - 5)
    assert fin == 2 ** 32 - 5 and set(old) == {2 ** 32 - 5}
    old, fin = run("atom.global.min.u32 %r5, [%rd4], %r1;", 17)
    assert fin == 0
    old, fin = run("atom.global.exch.b32 %r5, [%rd4], %r1;", 1000)
    assert sorted(old + [fin]) == sorted([1000] + list(range(40)))
    # inc: new = old >= b ? 0 : old + 1;  dec: new = (old == 0 || old > b) ? b : old - 1
    old, fin = run("atom.global.inc.u32 %r5, [%rd4], 5;", 0, n=13)
    assert sorted(old) == sorted([k % 6 for k in range(13)]) and fin == 13 % 6
    old, fin = run("atom.global.inc.u32 %r5, [%rd4], 5;", 9, n=3)
    assert sorted(old) == [0, 1, 9] and fin == 2
    old, fin = run("atom.global.dec.u32 %r5, [%rd4], 5;", 2, n=8)
    seq = [2, 1, 0, 5, 4, 3, 2, 1]
    assert sorted(old) == sorted(seq) and fin == 0
    old, fin = run("atom.global.dec.u32 %r5, [%rd4], 5;", 9, n=2)
    assert sorted(old) == [5, 9] and fin == 4


def test_atom_cas_lock_free_counter():
    body = GID + """
  ld.param.u64 %rd4, [cnt];
RETRY:
  ld.volatile.global.u32 %r2, [%rd4];
  add.s32 %r3, %r2, 1;
  atom.global.cas.b32 %r4, [%rd4], %r2, %r3;
  setp.ne.u32 %p1, %r4, %r2;
  @%p1 bra RETRY;
  st.global.u32 [%rd3], %r2;
  ret;"""
    out = np.zeros(256, np.uint32)
    cnt = np.zeros(1, np.uint32)
    sim(entry(body, params=".param .u64 out, .param .u64 cnt"), "k", 4, 64, [out, cnt])
    assert cnt[0] == 256 and sorted(out) == list(range(256))


def test_atom_64bit_float_shared_and_red():
    body = GID + """
  .shared .align 8 .b64 s64;
  .shared .align 4 .b32 s32;
  ld.param.u64 %rd4, [cnt];
  setp.eq.u32 %p1, %r1, 0;
  @%p1 st.shared.u64 [s64], 0;
  @%p1 st.shared.u32 [s32], 0;
  bar.sync 0;
  cvt.u64.u32 %rd5, %r1;
  shl.b64 %rd5, %rd5, 33;
  atom.shared.add.u64 %rd6, [s64], %rd5;
  red.shared.or.b32 [s32], %r1;
  mov.u64 %rd7, s32;
  cvta.shared.u64 %rd8, %rd7;
  atom.add.u32 %r9, [%rd8], 0;
  cvt.rn.f32.u32 %f1, %r1;
  atom.global.add.f32 %f2, [%rd4+8], %f1;
  red.global.add.u64 [%rd4+16], 3;
  atom.global.exch.b64 %rd9, [%rd4+24], %rd5;
  bar.sync 0;
  @%p1 ld.shared.u64 %rd10, [s64];
  @%p1 st.global.u64 [%rd4], %rd10;
  @%p1 ld.shared.u32 %r10, [s32];
  @%p1 st.global.u32 [%rd4+32], %r10;
  st.global.u32 [%rd3], %r9;
  ret;"""
    out = np.zeros(64, np.uint32)
    cnt = np.zeros(5, np.uint64)
    sim(entry(body, params=".param .u64 out, .param .u64 cnt"), "k", 1, 64, [out, cnt])
    assert int(cnt[0]) == (sum(range(64)) << 33) % 2 ** 64
    assert cnt[1:2].view(np.float32)[0] == sum(range(64))
    assert int(cnt[2]) == 3 * 64
    assert int(cnt[3]) in [t << 33 for t in range(64)]
    assert int(cnt[4]) == 63
    assert set(int(v) for v in out) <= set(range(64))


def test_atom_on_out_of_bounds_and_unaligned():
    text = entry(ATOM_ONE.replace("ATOM", "atom.global.add.u32 %r5, [%rd4+2], 1;"), params=".param .u64 out, .param .u64 cnt")
    with pytest.raises(PtxError, match="not aligned"):
        sim(text, "k", 1, 1, [np.zeros(1, np.uint32), np.zeros(2, np.uint32)])


# ---------------------------------------------------------------------------------------------
# functions

FUNCS = """
.func (.param .b32 ret) add3(.param .b32 a, .param .b32 b)
{
  .reg .b32 %t<4>;
  ld.param.b32 %t1, [a];
  ld.param.b32 %t2, [b];
  add.s32 %t3, %t1, %t2;
  add.s32 %t3, %t3, 3;
  st.param.b32 [ret], %t3;
  ret;
}

.func (.reg .b32 r) sq(.reg .b32 x)
{
  mul.lo.s32 r, x, x;
  ret;
}

.func (.param .b64 ret) sumsq(.param .b32 n)
{
  .reg .b32 %u<6>;
  .reg .b64 %ud<4>;
  .reg .pred %q;
  .local .align 4 .b8 buf[32];
  ld.param.b32 %u1, [n];
  mov.u32 %u2, 0;
  mov.u64 %ud1, 0;
  mov.u64 %ud3, buf;
FL:
  setp.ge.u32 %q, %u2, %u1;
  @%q bra FD;
  call.uni (%u3), sq, (%u2);
  st.local.u32 [%ud3], %u3;
  ld.local.u32 %u4, [%ud3];
  cvt.u64.u32 %ud2, %u4;
  add.s64 %ud1, %ud1, %ud2;
  add.s32 %u2, %u2, 1;
  bra.uni FL;
FD:
  st.param.b64 [ret], %ud1;
  ret;
}

"""


def test_func_calls():
    body = GID + """
  {
    .param .b32 p0;
    .param .b32 p1;
    .param .b32 r0;
    st.param.b32 [p0], %r1;
    st.param.b32 [p1], 10;
    call.uni (r0), add3, (p0, p1);
    ld.param.b32 %r2, [r0];
  }
  call.uni (%r3), sq, (%r2);
  and.b32 %r4, %r1, 7;
  setp.lt.u32 %p1, %r4, 5;
  mov.u64 %rd5, 0;
  {
    .param .b32 p0;
    .param .b64 r0;
    st.param.b32 [p0], %r4;
    @%p1 call (r0), sumsq, (p0);
    ld.param.b64 %rd6, [r0];
    selp.b64 %rd5, %rd6, 0, %p1;
  }
  cvt.u32.u64 %r5, %rd5;
  mul.wide.u32 %rd6, %r22, 12;
  add.s64 %rd7, %rd1, %rd6;
  st.global.u32 [%rd7], %r2;
  st.global.u32 [%rd7+4], %r3;
  st.global.u32 [%rd7+8], %r5;
  ret;"""
    out = np.zeros((96, 3), np.uint32)
    sim(entry(body, pre=FUNCS), "k", 2, 48, [out])
    for g in range(96):
        t = g % 48
        k = t & 7
        assert list(out[g]) == [t + 13, (t + 13) ** 2, sum(i * i for i in range(k)) if k < 5 else 0]


def test_recursion_is_rejected():
    pre = """
.func (.reg .b32 r) f(.reg .b32 x)
{
  call.uni (r), f, (x);
  ret;
}

"""
    body = "  mov.u32 %r1, 1;\n  call.uni (%r2), f, (%r1);\n  ret;"
    with pytest.raises(PtxError, match="recursion"):
        sim(entry(body, pre=pre), "k", 1, 1, [np.zeros(1, np.uint32)])


# ---------------------------------------------------------------------------------------------
# errors, launch checks, the command line, speed

def test_errors_and_launch_checks():
    with pytest.raises(PtxError, match="unsupported instruction tanh"):
        op("tanh.approx.f32 %d, %a", "f32", [("f32", [1.0])])
    with pytest.raises(PtxError, match="no .entry named"):
        ptxsim.run(entry("  ret;"), "nope", 1, 1, [np.zeros(1, np.uint32)])
    with pytest.raises(PtxError, match="PTX line"):
        ptxsim.run(HEAD + ".visible .entry k(.param .u64 out)\n{\n  add.s32 %r1, ;\n}\n", "k", 1, 1, [np.zeros(1)])
    text = entry("  ret;", directives=".reqntid 64, 1, 1\n")
    sim(text, "k", 2, 64, [np.zeros(1, np.uint32)])
    with pytest.raises(PtxError, match="reqntid"):
        sim(text, "k", 2, 32, [np.zeros(1, np.uint32)])
    with pytest.raises(PtxError, match="1024"):
        sim(entry("  ret;"), "k", 1, 2048, [np.zeros(1, np.uint32)])
    with pytest.raises(PtxError, match="trap"):
        sim(entry("  trap;\n  ret;"), "k", 1, 1, [np.zeros(1, np.uint32)])


def test_uninitialized_registers_hold_garbage():
    body = "  ld.param.u64 %rd1, [out];\n  st.global.u32 [%rd1], %r7;\n  ret;"
    out = np.zeros(1, np.uint32)
    sim(entry(body), "k", 1, 1, [out], ptxas=False)
    assert out[0] == 0xA5A5A5A5


def test_cli_round_trip(tmp_path):
    body = GID + """
  ld.param.s64 %rd4, [k];
  ld.param.f32 %f1, [s];
  ld.global.u32 %r2, [%rd3];
  cvt.u64.u32 %rd5, %r2;
  add.s64 %rd5, %rd5, %rd4;
  cvt.u32.u64 %r3, %rd5;
  cvt.rn.f32.u32 %f2, %r3;
  mul.rn.f32 %f2, %f2, %f1;
  ld.param.u64 %rd6, [fo];
  mul.wide.u32 %rd7, %r22, 4;
  add.s64 %rd8, %rd6, %rd7;
  st.global.u32 [%rd3], %r3;
  st.global.f32 [%rd8], %f2;
  ret;"""
    text = entry(body, params=".param .u64 out, .param .s64 k, .param .u64 fo, .param .f32 s", name="tk_cli")
    ptxas_check(text)
    (tmp_path / "module.ptx").write_text(text)
    np.arange(10, 20, dtype=np.uint32).tofile(tmp_path / "p0.bin")
    np.zeros(10, np.float32).tofile(tmp_path / "p2.bin")
    spec = {"entry": "tk_cli", "grid": [1, 1, 1], "block": [10, 1, 1],
            "params": [{"kind": "buf", "file": "p0.bin"}, {"kind": "s64", "value": -3},
                       {"kind": "buf", "file": "p2.bin"}, {"kind": "f32", "value": 0.5}]}
    (tmp_path / "launch.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, "-m", "tern.ptxsim", "run", str(tmp_path)], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert list(np.fromfile(tmp_path / "p0.bin", np.uint32)) == list(range(7, 17))
    assert list(np.fromfile(tmp_path / "p2.bin", np.float32)) == [v * 0.5 for v in range(7, 17)]
    assert os.path.getsize(tmp_path / "p2.bin") == 40
    # an error: exit status 1, the message on stderr
    spec["block"] = [16, 1, 1]
    (tmp_path / "launch.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, "-m", "tern.ptxsim", "run", str(tmp_path)], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 1 and "out of bounds" in r.stderr and "thread (10,0,0)" in r.stderr


HEAVY = r"""
.visible .entry heavy(.param .u64 out, .param .u64 inp, .param .u32 iters)
.reqntid 256, 1, 1
{
  .reg .b32 %r<20>;
  .reg .b64 %rd<10>;
  .reg .f32 %f<10>;
  .reg .pred %p<4>;
  .shared .align 4 .b32 sm[256];
  ld.param.u64 %rd1, [out];
  ld.param.u64 %rd2, [inp];
  ld.param.u32 %r10, [iters];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ctaid.x;
  mad.lo.s32 %r3, %r2, 256, %r1;
  mul.wide.u32 %rd3, %r3, 4;
  add.s64 %rd4, %rd2, %rd3;
  ld.global.f32 %f1, [%rd4];
  mov.f32 %f2, 0f00000000;
  and.b32 %r4, %r1, 3;
  mov.u32 %r5, 12345;
LOOP:
  mad.lo.s32 %r5, %r5, 1103515245, 12345;
  shr.u32 %r6, %r5, 16;
  and.b32 %r7, %r6, 255;
  cvt.rn.f32.u32 %f3, %r7;
  fma.rn.f32 %f2, %f3, %f1, %f2;
  xor.b32 %r8, %r7, %r1;
  setp.lt.u32 %p2, %r8, 128;
  @%p2 add.s32 %r9, %r8, %r4;
  min.s32 %r9, %r9, 1000;
  mul.rn.f32 %f2, %f2, 0f3F7FF000;
  add.s32 %r4, %r4, 1;
  setp.lt.u32 %p1, %r4, %r10;
  @%p1 bra LOOP;
  mov.b32 %r11, %f2;
  shl.b32 %r12, %r1, 2;
  mov.u32 %r13, sm;
  add.s32 %r14, %r13, %r12;
  st.shared.u32 [%r14], %r11;
  bar.sync 0;
  xor.b32 %r15, %r1, 1;
  shl.b32 %r15, %r15, 2;
  add.s32 %r15, %r13, %r15;
  ld.shared.f32 %f4, [%r15];
  add.rn.f32 %f5, %f2, %f4;
  shfl.sync.bfly.b32 %r16, %r11, 16, 31, -1;
  mov.b32 %f6, %r16;
  add.rn.f32 %f5, %f5, %f6;
  add.s64 %rd5, %rd1, %rd3;
  st.global.f32 [%rd5], %f5;
  ret;
}
"""


def test_speed_heavy_launch():
    # 64 blocks x 256 threads x ~2000 dynamic instructions (with lane-dependent trip counts)
    n = 64 * 256
    x = np.random.default_rng(0).random(n, dtype=np.float32)
    y = np.zeros(n, np.float32)
    t = time.time()
    sim(HEAD + HEAVY, "heavy", 64, 256, [y, x, 150])
    dt = time.time() - t
    assert np.isfinite(y).all() and dt < 30, dt
