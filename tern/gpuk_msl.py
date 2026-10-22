"""Metal Shading Language for gpu kernels (tern/gpuk.py): the same semantics as the simulation
(tern/gpuk_sim.py), operation by operation.

- Signed integer + - * and unary - go through the unsigned type (as_type), so they wrap and the Metal
  compiler cannot assume they don't; shift amounts are masked to the width; floordiv / floormod give 0
  for a zero divisor and wrap MIN / -1; float -> int truncates; int -> float rounds to nearest even (the 64-bit
  conversions by the prelude's w_i2f / w_u2f / w_f2i / w_f2u: Metal's own cost ~2x more, docs/gpu_training.md "What
  the generated Metal costs").
- Every call (gpu fns, simdgroup operations, matrices) is hoisted into a temporary in left-to-right
  order, so every operand is evaluated (as in the simulation: `select` and `&` evaluate both sides).
- The kernel is compiled with safe math and no contraction (tern/rt_gpu_lang.m), so float32 + - * /
  and sqrt are IEEE-rounded single operations, like numpy's float32.

Interface of a kernel (what the host binds): buffer parameters in order get buffer indices; each run of
consecutive scalar parameters is one `constant` struct at the index of its first scalar (C layout, the
fields in order); so `ew(a: buf[int64], ..., n: uint64, op: uint32, pad: uint32, s1: int64, s2: int64,
st: buf[atomic_uint32])` takes the same bindings as a hand-written kernel with a params struct.
"""

import struct

from . import parser as P
from .gpuk import (ATOMIC_OPS, ATOMICS, FAIL_INDEX, FLOATS, IDS, INTS, MSL_T, SIMD_RED, Buf, Mat, const_value,
                   literalish)
from .runtime import TernError

PRELUDE = r"""#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#pragma clang diagnostic ignored "-Wparentheses-equality"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-parameter"

#define TERN_WRAP(T, U, W)                                                                   \
    inline T w_add(T a, T b) { return as_type<T>(as_type<U>(a) + as_type<U>(b)); }          \
    inline T w_sub(T a, T b) { return as_type<T>(as_type<U>(a) - as_type<U>(b)); }          \
    inline T w_mul(T a, T b) { return as_type<T>(as_type<U>(a) * as_type<U>(b)); }          \
    inline T w_neg(T a) { return as_type<T>(U(0) - as_type<U>(a)); }                        \
    inline T w_abs(T a) { return a < 0 ? w_neg(a) : a; }                                    \
    inline T w_shl(T a, ulong k) { return as_type<T>(as_type<U>(a) << U(k & (W - 1))); }    \
    inline T w_shr(T a, ulong k) { return a >> T(k & (W - 1)); }                            \
    inline T w_clz(T a) { return T(clz(as_type<U>(a))); }                                   \
    inline T w_quot(T a, T b) { return b == 0 ? T(0) : b == -1 ? w_neg(a) : a / b; }         \
    inline T w_rem(T a, T b) { return b == 0 || b == -1 ? T(0) : a - (a / b) * b; }         \
    inline T w_floordiv(T a, T b) {                                                          \
        if (b == 0) return 0;                                                                \
        if (b == -1) return w_neg(a);                                                        \
        T q = a / b;                                                                         \
        return (a - q * b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;                        \
    }                                                                                        \
    inline T w_floormod(T a, T b) {                                                          \
        if (b == 0 || b == -1) return 0;                                                     \
        T r = a - (a / b) * b;                                                               \
        return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r;                                 \
    }
#define TERN_UWRAP(U, W)                                                                     \
    inline U w_add(U a, U b) { return a + b; }                                               \
    inline U w_sub(U a, U b) { return a - b; }                                               \
    inline U w_mul(U a, U b) { return a * b; }                                               \
    inline U w_neg(U a) { return U(0) - a; }                                                 \
    inline U w_abs(U a) { return a; }                                                        \
    inline U w_shl(U a, ulong k) { return a << U(k & (W - 1)); }                             \
    inline U w_shr(U a, ulong k) { return a >> U(k & (W - 1)); }                             \
    inline U w_clz(U a) { return U(clz(a)); }                                                \
    inline U w_floordiv(U a, U b) { return b ? a / b : U(0); }                               \
    inline U w_floormod(U a, U b) { return b ? a - (a / b) * b : U(0); }                     \
    inline U w_quot(U a, U b) { return b ? a / b : U(0); }                                   \
    inline U w_rem(U a, U b) { return b ? a - (a / b) * b : U(0); }
TERN_WRAP(long, ulong, 64)
TERN_WRAP(int, uint, 32)
TERN_UWRAP(ulong, 64)
TERN_UWRAP(uint, 32)

// 64-bit simdgroup operations as 32-bit shuffles (every lane of the simdgroup active)
inline ulong w_shfl_xor(ulong v, ushort m) {
    uint2 p = as_type<uint2>(v);
    return as_type<ulong>(uint2(simd_shuffle_xor(p.x, m), simd_shuffle_xor(p.y, m)));
}
inline long w_shfl_xor(long v, ushort m) { return as_type<long>(w_shfl_xor(as_type<ulong>(v), m)); }
inline ulong w_shfl(ulong v, ushort l) {
    uint2 p = as_type<uint2>(v);
    return as_type<ulong>(uint2(simd_shuffle(p.x, l), simd_shuffle(p.y, l)));
}
inline long w_shfl(long v, ushort l) { return as_type<long>(w_shfl(as_type<ulong>(v), l)); }
inline ulong w_bfirst(ulong v) {
    uint2 p = as_type<uint2>(v);
    return as_type<ulong>(uint2(simd_broadcast_first(p.x), simd_broadcast_first(p.y)));
}
inline long w_bfirst(long v) { return as_type<long>(w_bfirst(as_type<ulong>(v))); }
#define TERN_SG64(T)                                                                          \
    inline T w_sg_sum(T v) { for (ushort m = 16; m > 0; m >>= 1) v = w_add(v, w_shfl_xor(v, m)); return v; } \
    inline T w_sg_max(T v) { for (ushort m = 16; m > 0; m >>= 1) v = max(v, w_shfl_xor(v, m)); return v; }   \
    inline T w_sg_min(T v) { for (ushort m = 16; m > 0; m >>= 1) v = min(v, w_shfl_xor(v, m)); return v; }   \
    inline T w_sg_or(T v) { for (ushort m = 16; m > 0; m >>= 1) v = v | w_shfl_xor(v, m); return v; }        \
    inline T w_sg_and(T v) { for (ushort m = 16; m > 0; m >>= 1) v = v & w_shfl_xor(v, m); return v; }       \
    inline T w_sg_xor(T v) { for (ushort m = 16; m > 0; m >>= 1) v = v ^ w_shfl_xor(v, m); return v; }
TERN_SG64(long)
TERN_SG64(ulong)

// 64-bit integer <-> float32 conversions in 32-bit operations: the same values as Metal's own (round to nearest even;
// truncation toward zero), at a third (float -> int) to two thirds (int -> float) of their cost
inline float w_u2f(ulong u) {
    uint hi = uint(u >> 32), lo = uint(u), n = clz(hi);
    uint top = (hi << (n & 31u)) | ((lo >> 1) >> (31u - (n & 31u))) | ((lo << (n & 31u)) != 0u ? 1u : 0u);
    return hi == 0u ? float(lo) : float(top) * as_type<float>((159u - n) << 23);
}
inline float w_i2f(long v) {
    float f = w_u2f(v < 0 ? 0UL - as_type<ulong>(v) : as_type<ulong>(v));
    return v < 0 ? -f : f;
}
inline ulong w_f2u(float a) {
    uint hi = uint(a * 2.3283064365386963e-10f);
    return (ulong(hi) << 32) | ulong(uint(a - float(hi) * 4294967296.0f));
}
inline long w_f2i(float f) {
    ulong u = w_f2u(fabs(f));
    return as_type<long>(f < 0.0f ? 0UL - u : u);
}

// the lane's elements of an 8 x 8 simdgroup matrix: row, and the first of two columns
inline uint w_mat_row(uint lane) { return ((lane / 4) & 4) + (lane / 2) % 4; }
inline uint w_mat_col(uint lane) { return ((lane / 4) & 2) * 2 + (lane % 2) * 2; }

struct tern_ids { uint3 gid, lid, tgid, ngroups; uint lindex, lane, sg; };
"""

MAT_T = {"float16": "simdgroup_half8x8", "float32": "simdgroup_float8x8"}
IDS_FIELD = {"global_id": "gid", "local_id": "lid", "group_id": "tgid", "grid_groups": "ngroups"}
WRAPPED = ("int64", "uint64", "int32", "uint32")


def ctype(t):
    if isinstance(t, Mat):
        return MAT_T[t.elem]
    return MSL_T[t]


def literal(v, t):
    if t in FLOATS:
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
        return f"as_type<float>({bits}u)" if t == "float32" else f"half(as_type<float>({bits}u))"
    if t == "logic":
        return "true" if v else "false"
    w, signed = INTS[t]
    if w == 64:
        return f"{MSL_T[t]}({v}L)" if signed else f"{v}UL"
    return f"{MSL_T[t]}({v})"


def ident(name):
    return "".join(c if c.isalnum() else "_" for c in name)


class Msl:
    """MSL source for a checked program (gpuk.Program): every gpu fn and kernel, callees first."""

    def __init__(self, prog, prefix=""):
        self.prog, self.prefix = prog, prefix  # prefix: of kernel names (a program's kernels: "tk_")
        self.n = 0

    def source(self, header=""):
        out = [header + PRELUDE] if header else [PRELUDE]
        for name in self.prog.order if hasattr(self.prog, "order") else self.prog.fns:
            fn = self.prog.fns[name]
            out.append(self.function(fn))
        return "\n".join(out)

    def fresh(self, p="t"):
        self.n += 1
        return f"{p}{self.n}"

    def line(self, s):
        self.out.append("    " * self.depth + s)

    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        raise KeyError(name)  # pragma: no cover

    def function(self, fn):
        self.fn = fn
        self.out, self.depth = [], 1
        self.scopes = [{}]
        head = []
        if fn.kernel:
            kname = self.prefix + ident(fn.name)
            params, structs, buf, run = [], [], 0, None
            for p, t in fn.params:
                if isinstance(t, Buf):
                    run = None
                    q = "" if p in fn.written or t.elem in ATOMICS else "const "
                    params.append(f"device {q}{MSL_T[t.elem]} *b_{ident(p)} [[buffer({buf})]]")
                    self.scopes[0][p] = (f"b_{ident(p)}", t)
                    buf += 1
                else:
                    if run is None:
                        run = len(structs)
                        structs.append([])
                        params.append(f"constant {kname}_p{run} &P{run} [[buffer({buf})]]")
                        buf += 1
                    structs[run].append(f"    {MSL_T[t]} {ident(p)};")
                    self.scopes[0][p] = (f"P{run}.{ident(p)}", t)
            for k, fields in enumerate(structs):
                head += [f"struct {kname}_p{k} {{"] + fields + ["};"]
            if fn.fails:
                params.append(f"device atomic_uint *_ferr [[buffer({FAIL_INDEX})]]")
            params += ["uint3 _gid [[thread_position_in_grid]]", "uint3 _lid [[thread_position_in_threadgroup]]",
                       "uint3 _tgid [[threadgroup_position_in_grid]]", "uint3 _ng [[threadgroups_per_grid]]",
                       "uint _li [[thread_index_in_threadgroup]]", "uint _lane [[thread_index_in_simdgroup]]",
                       "uint _sg [[simdgroup_index_in_threadgroup]]"]
            g = fn.group
            head.append(f"[[max_total_threads_per_threadgroup({g[0] * g[1] * g[2]})]]")
            head.append(f"kernel void {kname}(" + ",\n        ".join(params) + ") {")
            self.line("const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};")
        else:
            params = []
            for p, t in fn.params:
                v = f"a_{ident(p)}"
                self.scopes[0][p] = (v, t)
                if isinstance(t, Buf):
                    sp = {"device": "device" if t.elem in ATOMICS or p in fn.written else "device const",
                          "shared": "threadgroup",
                          "local": "thread", "mats": "thread"}[t.space]
                    et = MAT_T[t.elem] if t.space == "mats" else MSL_T[t.elem]
                    params.append(f"{sp} {et} *{v}")
                else:
                    params.append(f"{ctype(t)} {v}")
            if fn.fails:
                params.append("device atomic_uint *_ferr")
            params.append("thread const tern_ids &I")
            ret = "void" if fn.ret is None else ctype(fn.ret)
            head.append(f"inline {ret} f_{ident(fn.name)}(" + ", ".join(params) + ") {")
        self.block(fn.node.body.stmts)
        if not fn.kernel and fn.ret is not None:
            self.line("return " + ("make_filled_simdgroup_matrix<float, 8, 8>(0.0f)" if isinstance(fn.ret, Mat)
                                   else literal(0, fn.ret)) + ";")
        return "\n".join(head + self.out + ["}", ""])

    # -- statements
    def block(self, stmts):
        self.scopes.append({})
        for s in stmts:
            self.stmt(s)
        self.scopes.pop()

    def nested(self, stmts):
        self.depth += 1
        self.block(stmts)
        self.depth -= 1

    def stmt(self, s):
        prog = self.prog
        match s:
            case P.Let(name=name, value=value):
                t = prog.vars[id(s)]
                v = f"{self.fresh('v')}_{ident(name)}"
                if id(s) in prog.arrays:
                    b, n = prog.arrays[id(s)]
                    if b.space == "shared":
                        self.line(f"threadgroup {MSL_T[b.elem]} {v}[{n}];")
                    elif b.space == "local":
                        self.line(f"{MSL_T[b.elem]} {v}[{n}] = {{}};")
                    else:
                        self.line(f"{MAT_T[b.elem]} {v}[{n}];")
                        k = self.fresh("k")
                        self.line(f"for (uint {k} = 0; {k} < {n}; {k}++) {v}[{k}] = "
                                  f"make_filled_simdgroup_matrix<{MSL_T[b.elem]}, 8, 8>(0);")
                else:
                    x = self.expr(value)
                    self.line(f"{ctype(t)} {v} = {x};")
                self.scopes[-1][name] = (v, t)
            case P.Assign(name=name, value=value):
                v, _ = self.lookup(name)
                self.line(f"{v} = {self.expr(value)};")
            case P.SetIndex(obj=obj, index=index, value=value):
                a, _ = self.lookup(obj.name)
                i = self.expr(index)
                x = self.expr(value)
                self.line(f"{a}[{i}] = {x};")
            case P.If(cond=cond, then=then, orelse=orelse):
                c = self.expr(cond)
                self.line(f"if ({c}) {{")
                self.nested(then.stmts)
                if orelse is not None:
                    self.line("} else {")
                    self.nested(orelse.stmts if isinstance(orelse, P.Block) else [orelse])
                self.line("}")
            case P.While(cond=cond, body=body):
                self.line("while (true) {")
                self.depth += 1
                c = self.expr(cond)
                self.line(f"if (!({c})) break;")
                self.block(body.stmts)
                self.depth -= 1
                self.line("}")
            case P.For(var=var, lo=lo, hi=hi, body=body):
                t = prog.vars[id(s)]
                lo_ = self.expr(lo)
                hi_ = self.expr(hi)
                k, h = self.fresh("i"), self.fresh("hi")
                self.line(f"const {MSL_T[t]} {h} = {hi_};")
                lv = const_value(lo) if literalish(lo) else None
                if lv is None and isinstance(lo, P.Call) and len(lo.args) == 1 and literalish(lo.args[0]):  # uint32(0)
                    lv = const_value(lo.args[0])
                hv = const_value(hi) if literalish(hi) else None
                if lv is not None and hv is not None and 0 < hv - lv <= 64:  # a constant trip count: unroll it
                    self.line('_Pragma("unroll")')
                self.line(f"for ({MSL_T[t]} {k} = {lo_}; {k} < {h}; {k} = {k} + {literal(1, t)}) {{")
                self.scopes.append({var: (k, t)})
                self.nested(body.stmts)
                self.scopes.pop()
                self.line("}")
            case P.Break():
                self.line("break;")
            case P.Continue():
                self.line("continue;")
            case P.Block():
                self.line("{")
                self.nested(s.stmts)
                self.line("}")
            case P.Return(value=value):
                if value is None:
                    self.line("return;")
                else:
                    self.line(f"return {self.expr(value)};")
            case _:
                x = self.expr(s)
                if x:
                    self.line(f"(void)({x});")

    # -- expressions: a side-effect-free C expression; calls go to temporaries in order
    def tmp(self, t, code):
        v = self.fresh()
        self.line(f"const {ctype(t)} {v} = {code};")
        return v

    def expr(self, e):
        t = self.prog.ty[id(e)]
        if literalish(e):
            return literal(const_value(e), t)
        match e:
            case P.LogicLit(value=v):
                return "true" if v > 0 else "false"
            case P.Name(name=name):
                return self.lookup(name)[0]
            case P.Unary(operand=o):
                x = self.expr(o)
                if t == "logic":
                    return f"(!{x})"
                return f"w_neg({x})" if t in INTS else f"(-{x})"
            case P.Binary(op=op, left=l, right=r):
                a, b = self.expr(l), self.expr(r)
                lt = self.prog.ty[id(l)]
                if op in ("&", "|"):
                    return f"bool(int({a}) {op} int({b}))"
                if op in ("<", "<=", ">", ">=", "==", "!="):
                    return f"({a} {op} {b})"
                if lt in INTS:
                    fn = {"+": "w_add", "-": "w_sub", "*": "w_mul"}[op]
                    return f"{fn}({a}, {b})"
                return f"({a} {op} {b})"
            case P.Index(obj=obj, index=index):
                a, _ = self.lookup(obj.name)
                return f"{a}[{self.expr(index)}]"
            case P.Call(func=P.Name(name=name), args=args):
                return self.call(e, name, args, t)
        raise TernError(f"gpu kernel: cannot translate {type(e).__name__}", e.pos)  # pragma: no cover

    def call(self, e, name, args, t):
        ty = self.prog.ty
        if name in self.prog.fns:
            xs = [self.lookup(a.name)[0] if isinstance(ty[id(a)], Buf) else self.expr(a) for a in args]
            code = f"f_{ident(name)}({', '.join(xs + (['_ferr'] if self.prog.fns[name].fails else []) + ['I'])})"
            if t == "unit":
                self.line(code + ";")
                return ""
            return self.tmp(t, code)
        ax = args[0].value if args and name in (*IDS, "group_size") else 0
        xyz = "xyz"[ax]
        if name in IDS:
            return f"I.{IDS_FIELD[name]}.{xyz}"
        if name == "group_size":
            return f"{self.fn.group[ax]}u"
        if name == "local_index":
            return "I.lindex"
        if name == "lane_id":
            return "I.lane"
        if name == "simd_id":
            return "I.sg"
        if name == "mat_row":
            return "w_mat_row(I.lane)"
        if name == "mat_col":
            return "w_mat_col(I.lane)"
        if name == "barrier":
            self.line("threadgroup_barrier(mem_flags::mem_threadgroup);")
            return ""
        if name == "simdgroup_barrier":
            self.line("simdgroup_barrier(mem_flags::mem_threadgroup);")
            return ""
        if name == "gpu_fail":  # (the status words: bit 31 of word 0 flags it, word 3 the largest code)
            c = self.expr(args[0])
            self.line("atomic_fetch_or_explicit(&_ferr[0], 2147483648u, memory_order_relaxed);")
            self.line(f"atomic_fetch_max_explicit(&_ferr[3], {c}, memory_order_relaxed);")
            return ""
        if name == "atomic_store":
            a = self.lookup(args[0].name)[0]
            i, v = self.expr(args[1]), self.expr(args[2])
            self.line(f"atomic_store_explicit(&{a}[{i}], {v}, memory_order_relaxed);")
            return ""
        if name == "atomic_load":
            a = self.lookup(args[0].name)[0]
            i = self.expr(args[1])
            return self.tmp(t, f"atomic_load_explicit(&{a}[{i}], memory_order_relaxed)")
        if name in ATOMIC_OPS:
            a = self.lookup(args[0].name)[0]
            i, v = self.expr(args[1]), self.expr(args[2])
            op = name.split("_")[1]
            self.line(f"atomic_fetch_{op}_explicit(&{a}[{i}], {v}, memory_order_relaxed);")
            return ""
        if name in ("mat_load", "mat_load_t"):
            a = self.lookup(args[0].name)[0]
            o, st = self.expr(args[1]), self.expr(args[2])
            v = self.fresh()
            self.line(f"{ctype(t)} {v};")
            tr = ", ulong2(0, 0), true" if name == "mat_load_t" else ""
            self.line(f"simdgroup_load({v}, {a} + {o}, {st}{tr});")
            return v
        if name == "mat_store":
            c = self.expr(args[0])
            a = self.lookup(args[1].name)[0]
            o, st = self.expr(args[2]), self.expr(args[3])
            self.line(f"simdgroup_store({c}, {a} + {o}, {st});")
            return ""
        if name == "mat_zeros":
            return self.tmp(t, "make_filled_simdgroup_matrix<float, 8, 8>(0.0f)")
        if name == "mat_elem":
            c = self.expr(args[0])
            return self.tmp(t, f"{c}.thread_elements()[{args[1].value}]")
        if name == "mat_mma":
            a, b, c = (self.expr(x) for x in args)
            v = self.fresh()
            self.line(f"{ctype(t)} {v};")
            self.line(f"simdgroup_multiply_accumulate({v}, {a}, {b}, {c});")
            return v
        xs = [self.expr(a) for a in args]
        if name in INTS or name in FLOATS:
            src = ty[id(args[0])]
            wide = src in ("int64", "uint64")
            if name in FLOATS and wide:  # (64-bit conversions: the prelude's, in 32-bit operations)
                f = f"w_{'u' if src == 'uint64' else 'i'}2f({xs[0]})"
                return f"half({f})" if name == "float16" else f
            if name in ("int64", "uint64") and src in FLOATS:
                return f"w_f2{'u' if name == 'uint64' else 'i'}({xs[0]})"
            if name == "float16" and src in INTS:  # (through float: exact for |x| <= 2^24, else the float rounds)
                return f"half(float({xs[0]}))"
            return f"{MSL_T[name]}({xs[0]})"
        it = t in INTS
        if name == "abs":
            return f"w_abs({xs[0]})" if it else f"fabs({xs[0]})"
        if name in ("min", "max"):
            return f"{name}({xs[0]}, {xs[1]})" if it else f"f{name}({xs[0]}, {xs[1]})"
        if name == "clamp":
            return f"min(max({xs[0]}, {xs[1]}), {xs[2]})" if it else f"fmin(fmax({xs[0]}, {xs[1]}), {xs[2]})"
        if name == "select":
            return f"({xs[0]} ? {xs[1]} : {xs[2]})"
        if name in ("floordiv", "floormod", "quot", "rem"):
            return f"w_{name}({xs[0]}, {xs[1]})"
        if name in ("bit_and", "bit_or", "bit_xor"):
            return f"({xs[0]} {dict(bit_and='&', bit_or='|', bit_xor='^')[name]} {xs[1]})"
        if name == "bit_not":
            return f"(~{xs[0]})"
        if name in ("bit_shl", "bit_shr"):
            return f"w_{name[4:]}({xs[0]}, ulong({xs[1]}))"
        if name == "clz":
            return f"w_clz({xs[0]})"
        if name == "mulhi":
            return f"mulhi({xs[0]}, {xs[1]})"
        if name == "sqrt":
            return self.tmp(t, f"precise::sqrt({xs[0]})")
        wide = t in ("int64", "uint64")
        if name in SIMD_RED:
            op = name[5:]
            if t == "logic":
                return self.tmp(t, f"simd_{'any' if op == 'or' else 'all'}({xs[0]})")
            return self.tmp(t, f"w_sg_{op}({xs[0]})" if wide else f"{name}({xs[0]})")
        if name == "simd_shuffle_xor":
            return self.tmp(t, f"w_shfl_xor({xs[0]}, ushort({xs[1]}))" if wide else
                            f"simd_shuffle_xor({xs[0]}, ushort({xs[1]}))")
        if name == "simd_shuffle":
            return self.tmp(t, f"w_shfl({xs[0]}, ushort({xs[1]}))" if wide else f"simd_shuffle({xs[0]}, ushort({xs[1]}))")
        if name == "simd_broadcast_first":
            return self.tmp(t, f"w_bfirst({xs[0]})" if wide else f"simd_broadcast_first({xs[0]})")
        if name == "simd_is_first":
            return self.tmp(t, "simd_is_first()")
        if name in ("simd_any", "simd_all"):
            return self.tmp(t, f"{name}({xs[0]})")
        raise TernError(f"gpu kernel: cannot translate {name}()", e.pos)  # pragma: no cover


def source(prog, header="", prefix=""):
    """MSL for a checked program (tern/gpuk.py check); kernels are named prefix + their name."""
    return Msl(prog, prefix).source(header)


def compile_file(path):
    """MSL for the gpu kernels / fns of a .tern file (the ahead-of-time kernels of the runtime)."""
    from pathlib import Path
    from .gpuk import check, program_funcs
    src = Path(path).read_text()
    prog = P.parse(src, str(path))
    other = [s for s in prog.stmts if not isinstance(s, P.GpuFunc)]
    if other:
        raise TernError("a kernel file holds only gpu kernels and gpu fns", other[0].pos)
    header = (f"// Generated from {Path(path).as_posix()} by `uv run python -m tern.gpuk_msl {Path(path).as_posix()}`"
              f" (tern/gpuk_msl.py). Do not edit.\n\n")
    return source(check(program_funcs(prog)), header)


def main(argv=None):
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="python -m tern.gpuk_msl", description="gpu kernels in tern -> Metal")
    ap.add_argument("file")
    ap.add_argument("-o", "--out", help="write the MSL here (default: stdout)")
    a = ap.parse_args(argv)
    try:
        msl = compile_file(a.file)
    except TernError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(msl)
    else:
        sys.stdout.write(msl)


if __name__ == "__main__":
    main()
