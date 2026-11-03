"""WGSL (WebGPU) for gpu kernels (tern/gpuk.py): the same semantics as the simulation (tern/gpuk_sim.py) and Metal
(tern/gpuk_msl.py), for tern programs on WebAssembly in a browser (docs/wasm.md "gpu kernels on WebGPU").

WGSL has no 64-bit integers, so int64 / uint64 values are vec2<u32> (low word, high word), the bits of the two's
complement value, and every operation on them is a function of the prelude below: + - * wrap, mulhi, shifts by the
amount masked to 63, comparisons, quot / rem / floordiv / floormod with the kernels' rules (a zero divisor gives 0,
MIN / -1 wraps), clz, and the conversions to and from 32-bit integers and float32 (round to nearest even; truncation
toward zero, as Metal's). 32-bit integers are WGSL's i32 / u32 (which wrap); their divisions go through the same rules.

- Buffers of 64-bit elements are array<vec2<u32>> (the tensor's own bytes); 8- and 16-bit elements (WGSL has no such
  types) are read out of u32 words, and a written narrow buffer is array<atomic<u32>>, its stores an atomicAnd and an
  atomicOr on the word (other threads may write the word's other bytes). Narrow values in registers are i32 / u32.
- Scalars are words of one read-only storage buffer (binding = the number of buffers), read at their offsets.
- A gpu fn that takes a buffer, a shared array or a local array is specialised per call: device and shared arrays are
  module-scope variables (a kernel's own), so a specialisation names them; a local array is passed by pointer.
- simdgroup reductions, shuffles and votes become subgroup operations (`enable subgroups`). tern's simdgroups have 32
  lanes, so a kernel using them runs only where the device's subgroups have exactly 32 (the launch checks it:
  tern/wasm_webgpu.js), and assumes the hardware's subgroups are 32 consecutive threads.
- float16 needs no WebGPU feature: a value is an f32 rounded to half precision (f16q, nearest even) after every operation,
  which is the correctly rounded half result (f32 carries more than 2 x 11 + 2 bits), and a buffer of halves is u32
  words (unpack2x16float / pack2x16float, stores as narrow ones). Conversions from integers go through float32, as
  Metal's half(float(x)) does.
- simdgroup matrices (mat_*) are emulated: each thread holds a whole 8 x 8 matrix (f32) and computes whole products,
  exact under the matrix exactness rule; a lane's elements (mat_elem, mat_store, mat_row / mat_col) are Metal's, with
  lane_id = local_index % 32 and simd_id = local_index / 32 (a simdgroup is 32 consecutive threads). Slow, but it
  needs no subgroups.
- simdgroup_barrier is the workgroup's barrier (WGSL has no subgroup one): stronger, and it needs workgroup-uniform
  control flow, else that kernel's module fails to compile and its launch reports the compiler's message.
- float32: WGSL's + - * are IEEE-rounded; its / and sqrt are not exact (2.5 ulp; inverseSqrt-derived), so a float kernel
  may differ from the simulation in the last bits. Integer kernels are exact.

The source is one WGSL module per kernel (with the prelude and the gpu fns it calls), each starting `//#tern-module
NAME`, then metadata the host reads (tern/wasm_webgpu.js): `// tern-kernel: NAME buffers=B scalars=W simd=0|1
fails=0|1`, or `// tern-unsupported: NAME: reason` for a kernel left out.
"""

import struct

from . import parser as P
from .gpuk import (
    ATOMIC_OPS,
    ATOMICS,
    FLOATS,
    IDS,
    INTS,
    SIMD_RED,
    Buf,
    Mat,
    const_value,
    literalish,
)
from .runtime import TernError

PRELUDE = r"""
// the thread's positions, set by the kernel's entry (gpu fns read them)
var<private> I_gid: vec3<u32>;
var<private> I_lid: vec3<u32>;
var<private> I_tgid: vec3<u32>;
var<private> I_ng: vec3<u32>;
var<private> I_li: u32;
// ---- 64-bit integers as vec2<u32> (lo, hi): the two's complement bits
fn u64_from(lo: u32, hi: u32) -> vec2<u32> { return vec2<u32>(lo, hi); }
fn i64_from_i32(v: i32) -> vec2<u32> { return vec2<u32>(bitcast<u32>(v), select(0u, 0xffffffffu, v < 0)); }
fn u64_from_u32(v: u32) -> vec2<u32> { return vec2<u32>(v, 0u); }
fn w64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn w64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}
fn w64_neg(a: vec2<u32>) -> vec2<u32> { return w64_sub(vec2<u32>(0u, 0u), a); }
fn w64_not(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(~a.x, ~a.y); }
fn w64_eq(a: vec2<u32>, b: vec2<u32>) -> bool { return a.x == b.x && a.y == b.y; }
fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y < b.y || (a.y == b.y && a.x < b.x); }
fn i64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
  return u64_lt(vec2<u32>(a.x, a.y ^ 0x80000000u), vec2<u32>(b.x, b.y ^ 0x80000000u));
}
fn i64_neg_p(a: vec2<u32>) -> bool { return (a.y >> 31u) != 0u; }
// 32 x 32 -> 64 bits, unsigned
fn mul32_full(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  let lo = (p00 & 0xffffu) | (mid << 16u);
  let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
  return vec2<u32>(lo, hi);
}
fn w64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = mul32_full(a.x, b.x);
  return vec2<u32>(lo.x, lo.y + a.x * b.y + a.y * b.x);
}
// the high 64 bits of the 128-bit product, unsigned
fn u64_mulhi(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let ll = mul32_full(a.x, b.x); let lh = mul32_full(a.x, b.y);
  let hl = mul32_full(a.y, b.x); let hh = mul32_full(a.y, b.y);
  // bits 32..95: ll.y + lh + hl, whose carries out of 64 bits go into hh
  let s1 = w64_add(vec2<u32>(ll.y, 0u), lh);
  let c1 = select(0u, 1u, u64_lt(s1, lh));
  let s2 = w64_add(s1, hl);
  let c2 = select(0u, 1u, u64_lt(s2, hl));
  return w64_add(hh, vec2<u32>(s2.y, c1 + c2));
}
fn i64_mulhi(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  var h = u64_mulhi(a, b);
  if (i64_neg_p(a)) { h = w64_sub(h, b); }
  if (i64_neg_p(b)) { h = w64_sub(h, a); }
  return h;
}
fn w64_shl(a: vec2<u32>, k0: u32) -> vec2<u32> {
  let k = k0 & 63u;
  if (k == 0u) { return a; }
  if (k >= 32u) { return vec2<u32>(0u, a.x << (k - 32u)); }
  return vec2<u32>(a.x << k, (a.y << k) | (a.x >> (32u - k)));
}
fn u64_shr(a: vec2<u32>, k0: u32) -> vec2<u32> {
  let k = k0 & 63u;
  if (k == 0u) { return a; }
  if (k >= 32u) { return vec2<u32>(a.y >> (k - 32u), 0u); }
  return vec2<u32>((a.x >> k) | (a.y << (32u - k)), a.y >> k);
}
fn i64_shr(a: vec2<u32>, k0: u32) -> vec2<u32> {
  let k = k0 & 63u;
  if (k == 0u) { return a; }
  let s = bitcast<i32>(a.y);
  if (k >= 32u) { return vec2<u32>(bitcast<u32>(s >> (k - 32u)), bitcast<u32>(s >> 31u)); }
  return vec2<u32>((a.x >> k) | (a.y << (32u - k)), bitcast<u32>(s >> k));
}
fn u64_clz(a: vec2<u32>) -> vec2<u32> {
  if (a.y != 0u) { return vec2<u32>(countLeadingZeros(a.y), 0u); }
  return vec2<u32>(32u + countLeadingZeros(a.x), 0u);
}
// unsigned a / b and a % b (b != 0): restoring division, a bit at a time
fn u64_divmod(a: vec2<u32>, b: vec2<u32>) -> array<vec2<u32>, 2> {
  var q = vec2<u32>(0u, 0u);
  var r = vec2<u32>(0u, 0u);
  for (var i = 63i; i >= 0i; i--) {
    r = w64_shl(r, 1u);
    let bit = select((a.x >> u32(i)) & 1u, (a.y >> u32(i - 32i)) & 1u, i >= 32i);
    r.x = r.x | bit;
    if (!u64_lt(r, b)) {
      r = w64_sub(r, b);
      if (i >= 32i) { q.y = q.y | (1u << u32(i - 32i)); } else { q.x = q.x | (1u << u32(i)); }
    }
  }
  return array<vec2<u32>, 2>(q, r);
}
fn u64_quot(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (b.x == 0u && b.y == 0u) { return vec2<u32>(0u, 0u); }
  return u64_divmod(a, b)[0];
}
fn u64_rem(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (b.x == 0u && b.y == 0u) { return vec2<u32>(0u, 0u); }
  return u64_divmod(a, b)[1];
}
fn i64_abs(a: vec2<u32>) -> vec2<u32> { return select(a, w64_neg(a), i64_neg_p(a)); }
fn i64_is_m1(b: vec2<u32>) -> bool { return b.x == 0xffffffffu && b.y == 0xffffffffu; }
// truncated a / b for b != 0, b != -1
fn i64_tdiv(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let q = u64_divmod(i64_abs(a), i64_abs(b))[0];
  return select(q, w64_neg(q), i64_neg_p(a) != i64_neg_p(b));
}
fn i64_quot(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (b.x == 0u && b.y == 0u) { return vec2<u32>(0u, 0u); }
  if (i64_is_m1(b)) { return w64_neg(a); }
  return i64_tdiv(a, b);
}
fn i64_rem(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if ((b.x == 0u && b.y == 0u) || i64_is_m1(b)) { return vec2<u32>(0u, 0u); }
  return w64_sub(a, w64_mul(i64_tdiv(a, b), b));
}
fn i64_floordiv(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (b.x == 0u && b.y == 0u) { return vec2<u32>(0u, 0u); }
  if (i64_is_m1(b)) { return w64_neg(a); }
  let q = i64_tdiv(a, b);
  let r = w64_sub(a, w64_mul(q, b));
  if (!(r.x == 0u && r.y == 0u) && (i64_neg_p(a) != i64_neg_p(b))) { return w64_sub(q, vec2<u32>(1u, 0u)); }
  return q;
}
fn i64_floormod(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if ((b.x == 0u && b.y == 0u) || i64_is_m1(b)) { return vec2<u32>(0u, 0u); }
  let r = w64_sub(a, w64_mul(i64_tdiv(a, b), b));
  if (!(r.x == 0u && r.y == 0u) && (i64_neg_p(r) != i64_neg_p(b))) { return w64_add(r, b); }
  return r;
}
fn i64_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return select(b, a, i64_lt(a, b)); }
fn i64_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return select(a, b, i64_lt(a, b)); }
fn u64_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return select(b, a, u64_lt(a, b)); }
fn u64_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return select(a, b, u64_lt(a, b)); }
// integers -> float32 round to nearest even, by hand: WGSL leaves the rounding of f32(u32) and of quantizeToF16 to
// the implementation (SwiftShader truncates). float32 -> integers truncate toward zero (as tern/gpuk_msl.py's w_f2u).
fn u32_to_f32(x: u32) -> f32 {
  if (x < 16777216u) { return f32(x); }
  let sh = 8u - countLeadingZeros(x);
  var m = x >> sh;
  let r = x & ((1u << sh) - 1u);
  let half = 1u << (sh - 1u);
  if (r > half || (r == half && (m & 1u) == 1u)) { m = m + 1u; }
  return f32(m) * bitcast<f32>((127u + sh) << 23u);
}
fn i32_to_f32(x: i32) -> f32 {
  let f = u32_to_f32(select(u32(x), 0u - u32(x), x < 0i));
  return select(f, -f, x < 0i);
}
// an f32 rounded to float16 (nearest even; overflow to infinity), as an f32
fn f16q(x: f32) -> f32 {
  let a = abs(x);
  if (a != a) { return x; }
  if (a >= 65520.0) { return bitcast<f32>((bitcast<u32>(x) & 0x80000000u) | 0x7f800000u); }
  let e = max(i32((bitcast<u32>(a) >> 23u) & 255u) - 127i, -14i) - 10i;
  let r = round(a * bitcast<f32>(u32(127i - e) << 23u)) * bitcast<f32>(u32(127i + e) << 23u);
  return select(r, -r, x < 0.0);
}
// float compares and min / max with NaNs and signed zeros spelled out (WGSL lets an implementation assume there are
// no NaNs): min / max are the non-NaN operand, and b of two equal ones (tern/gpuk_sim.py's rule)
// a product's zero takes the sign of the operands' (an implementation may fold x * 0.0 to +0.0)
fn f_mul(a: f32, b: f32) -> f32 {
  let r = a * b;
  return select(r, bitcast<f32>((bitcast<u32>(a) ^ bitcast<u32>(b)) & 0x80000000u), (bitcast<u32>(r) & 0x7fffffffu) == 0u);
}
fn f_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn f_lt(a: f32, b: f32) -> bool { return !f_nan(a) && !f_nan(b) && a < b; }
fn f_le(a: f32, b: f32) -> bool { return !f_nan(a) && !f_nan(b) && a <= b; }
fn f_eq(a: f32, b: f32) -> bool { return !f_nan(a) && !f_nan(b) && a == b; }
fn f_min(a: f32, b: f32) -> f32 { return select(b, a, f_lt(a, b) || f_nan(b)); }
fn f_max(a: f32, b: f32) -> f32 { return select(b, a, f_lt(b, a) || f_nan(b)); }
fn u64_to_f32(u: vec2<u32>) -> f32 {
  let hi = u.y; let lo = u.x; let n = countLeadingZeros(hi);
  if (hi == 0u) { return u32_to_f32(lo); }
  let top = (hi << (n & 31u)) | select(0u, (lo >> 1u) >> (31u - (n & 31u)), n != 0u) | select(0u, 1u, (lo << (n & 31u)) != 0u);
  return u32_to_f32(top) * bitcast<f32>((159u - n) << 23u);
}
fn i64_to_f32(v: vec2<u32>) -> f32 {
  let f = u64_to_f32(i64_abs(v));
  return select(f, -f, i64_neg_p(v));
}
fn f32_to_u64(a: f32) -> vec2<u32> {
  let hi = u32(a * 2.3283064365386963e-10);
  return vec2<u32>(u32(a - f32(hi) * 4294967296.0), hi);
}
fn f32_to_i64(f: f32) -> vec2<u32> {
  let u = f32_to_u64(abs(f));
  return select(u, w64_neg(u), f < 0.0);
}
// ---- 32-bit integer divisions with the kernels' rules
fn i32_quot(a: i32, b: i32) -> i32 { if (b == 0i) { return 0i; } if (b == -1i) { return 0i - a; } return a / b; }
fn i32_rem(a: i32, b: i32) -> i32 { if (b == 0i || b == -1i) { return 0i; } return a - (a / b) * b; }
fn i32_floordiv(a: i32, b: i32) -> i32 {
  if (b == 0i) { return 0i; }
  if (b == -1i) { return 0i - a; }
  let q = a / b;
  if (a - q * b != 0i && ((a < 0i) != (b < 0i))) { return q - 1i; }
  return q;
}
fn i32_floormod(a: i32, b: i32) -> i32 {
  if (b == 0i || b == -1i) { return 0i; }
  let r = a - (a / b) * b;
  if (r != 0i && ((r < 0i) != (b < 0i))) { return r + b; }
  return r;
}
fn u32_quot(a: u32, b: u32) -> u32 { if (b == 0u) { return 0u; } return a / b; }
fn u32_rem(a: u32, b: u32) -> u32 { if (b == 0u) { return 0u; } return a % b; }
fn i32_mulhi(a: i32, b: i32) -> i32 {
  return bitcast<i32>(w64_mul(i64_from_i32(a), i64_from_i32(b)).y);
}
fn u32_mulhi(a: u32, b: u32) -> u32 { return mul32_full(a, b).y; }
// 8 x 8 simdgroup matrices, emulated: every thread holds the whole matrix (f32: the accumulators' type) and computes
// the whole product; exact under the matrix exactness rule (every partial sum an integer of magnitude <= 2^24), so
// the order of the sums doesn't matter. A lane's elements are Metal's: row w_mat_row(lane), columns w_mat_col(lane)
// and the next.
fn mat_mma(a: array<f32, 64>, b: array<f32, 64>, c: array<f32, 64>) -> array<f32, 64> {
  var d = c;
  for (var i = 0u; i < 8u; i++) {
    for (var j = 0u; j < 8u; j++) {
      var s = c[i * 8u + j];
      for (var k = 0u; k < 8u; k++) { s = s + a[i * 8u + k] * b[k * 8u + j]; }
      d[i * 8u + j] = s;
    }
  }
  return d;
}
fn w_mat_row(lane: u32) -> u32 { return ((lane / 4u) & 4u) + (lane / 2u) % 4u; }
fn w_mat_col(lane: u32) -> u32 { return ((lane / 4u) & 2u) * 2u + (lane % 2u) * 2u; }
// narrow elements in u32 words: the byte / halfword at element index i
fn ld_i8(w: u32, i: u32) -> i32 { return bitcast<i32>(w << (24u - 8u * (i & 3u))) >> 24u; }
fn ld_u8(w: u32, i: u32) -> u32 { return (w >> (8u * (i & 3u))) & 0xffu; }
fn ld_i16(w: u32, i: u32) -> i32 { return bitcast<i32>(w << (16u - 16u * (i & 1u))) >> 16u; }
fn ld_u16(w: u32, i: u32) -> u32 { return (w >> (16u * (i & 1u))) & 0xffffu; }
"""

INT64 = ("int64", "uint64")
NARROW = {"int8": (8, True), "uint8": (8, False), "int16": (16, True), "uint16": (16, False)}
IDS_FIELD = {"global_id": "I_gid", "local_id": "I_lid", "group_id": "I_tgid", "grid_groups": "I_ng"}


class Unsupported(Exception):
    pass


def wtype(t):
    if t in INT64:
        return "vec2<u32>"
    if t in ("int32", "int16", "int8"):
        return "i32"
    if t in ("uint32", "uint16", "uint8"):
        return "u32"
    if t in ("float32", "float16"):  # (float16: an f32 rounded to half after every operation)
        return "f32"
    if t == "logic":
        return "bool"
    if t == "atomic_uint32":
        return "atomic<u32>"
    if t == "atomic_int32":
        return "atomic<i32>"
    if isinstance(t, Mat):  # an 8 x 8 matrix, all of it in each thread (row-major)
        return "array<f32, 64>"
    raise Unsupported(f"type {t}")  # pragma: no cover


def literal(v, t):
    if t in FLOATS:
        if t == "float16":
            v = struct.unpack("<e", struct.pack("<e", v))[0]  # (the half's value, exactly an f32)
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
        return f"bitcast<f32>({bits}u)"
    if t == "logic":
        return "true" if v else "false"
    w, signed = INTS[t]
    if w == 64:
        u = v & ((1 << 64) - 1)
        return f"vec2<u32>({u & 0xffffffff}u, {u >> 32}u)"
    if signed:
        u = v & 0xffffffff
        return f"bitcast<i32>({u}u)"
    return f"{v & 0xffffffff}u"


def ident(name):
    return "".join(c if c.isalnum() else "_" for c in name)


def _uses(node, names):
    """Whether a call to one of names occurs in the AST under node."""
    found = []

    def walk(n):
        if found:
            return
        if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in names:
            found.append(n)
            return
        if isinstance(n, list):
            for x in n:
                walk(x)
            return
        if hasattr(n, "__dataclass_fields__"):
            for f in n.__dataclass_fields__:
                walk(getattr(n, f))

    walk(node)
    return bool(found)


SG_OP = {"sum": "Add", "max": "Max", "min": "Min", "or": "Or", "and": "And", "xor": "Xor"}
SIMD_NAMES = {*SIMD_RED, "simd_shuffle_xor", "simd_shuffle", "simd_broadcast_first", "simd_is_first", "simd_any",
              "simd_all"}  # (the operations that need the hardware's subgroups; lane_id, simd_id and mat_* don't)


class Wgsl:
    """WGSL for a checked program (gpuk.Program): every kernel WebGPU can run, with the gpu fns it calls."""

    def __init__(self, prog, prefix=""):
        self.prog, self.prefix = prog, prefix
        self.n = 0
        self.specs = {}  # (fn name, kernel, binding of each array parameter) -> WGSL function name
        self.pending = []
        self.module_vars = []
        self.uses_simd = False

    # -- the modules: one per kernel (with the prelude and the gpu fns it calls), so a kernel WebGPU rejects (a
    # barrier outside uniform control flow, say) leaves the others working
    def source(self, header=""):
        mods = []
        for name in self.prog.order:
            fn = self.prog.fns[name]
            if not fn.kernel:
                continue
            self.module_vars, self.specs, self.pending, self.uses_simd = [], {}, [], False
            kname = self.prefix + ident(name)
            try:
                text, info = self.kernel(fn)
                bodies = []
                while self.pending:
                    bodies.append(self.specialised(*self.pending.pop()))
                head = [info] + (["enable subgroups;"] if self.uses_simd else [])
                mods.append("\n".join([f"//#tern-module {kname}"] + head + [PRELUDE] + self.module_vars + bodies + [text]))
            except Unsupported as ex:
                mods.append(f"//#tern-module {kname}\n// tern-unsupported: {kname}: {ex}\n")
        return header + "// WGSL generated by tern/gpuk_wgsl.py (docs/wasm.md): one module per kernel.\n" + "\n".join(mods)

    def needs_subgroups(self, fn, seen=None):
        """fn or a gpu fn it calls uses subgroup operations (reductions, shuffles, votes)."""
        seen = set() if seen is None else seen
        if fn.name in seen:
            return False
        seen.add(fn.name)
        return _uses(fn.node, SIMD_NAMES) or any(self.needs_subgroups(self.prog.fns[c], seen) for c in fn.calls
                                                  if c in self.prog.fns)

    def fresh(self, p="t"):
        self.n += 1
        return f"{p}{self.n}"

    def line(self, s):
        self.out.append("  " * self.depth + s)

    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        raise KeyError(name)  # pragma: no cover

    def kernel(self, fn):
        kname = self.prefix + ident(fn.name)
        self.kname, self.fn, self.kfn = kname, fn, fn
        self.out, self.depth, self.scopes = [], 1, [{}]
        nb, words, binds = 0, 0, []
        scalars = []
        for p, t in fn.params:
            if isinstance(t, Buf):
                nb += 1
        for p, t in fn.params:
            if isinstance(t, Buf):
                b = len(binds)
                gname = f"{kname}_b_{ident(p)}"
                written = p in fn.written or t.elem in ATOMICS
                self.module_vars.append(self.buffer_decl(gname, b, t.elem, written))
                binds.append(gname)
                self.scopes[0][p] = (("dev", gname, t.elem, written), t)
            else:
                scalars.append((p, t, words))
                words += 2 if t in INT64 else 1
        if scalars:
            self.module_vars.append(f"@group(0) @binding({nb}) var<storage, read> {kname}_P: array<u32>;")
        if fn.fails:
            self.module_vars.append(f"@group(0) @binding(30) var<storage, read_write> {kname}_ferr: array<atomic<u32>, 4>;")
        simd = self.needs_subgroups(fn)
        if simd:
            self.uses_simd = True
        for p, t, o in scalars:
            if t in INT64:
                v = f"vec2<u32>({kname}_P[{o}], {kname}_P[{o + 1}])"
            elif t == "int32":
                v = f"bitcast<i32>({kname}_P[{o}])"
            elif t == "uint32":
                v = f"{kname}_P[{o}]"
            else:
                v = f"bitcast<f32>({kname}_P[{o}])"
            self.scopes[0][p] = (("val", v), t)
        g = fn.group
        ids = ["@builtin(global_invocation_id) gid: vec3<u32>", "@builtin(local_invocation_id) lid: vec3<u32>",
               "@builtin(workgroup_id) tgid: vec3<u32>", "@builtin(num_workgroups) ng: vec3<u32>",
               "@builtin(local_invocation_index) li: u32"]
        self.line("I_gid = gid; I_lid = lid; I_tgid = tgid; I_ng = ng; I_li = li;")
        for gname in binds + ([f"{kname}_P"] if scalars else []):  # (every binding used: the host binds them all)
            self.line(f"_ = arrayLength(&{gname});")
        self.block(fn.node.body.stmts)
        head = [f"@compute @workgroup_size({g[0]}, {g[1]}, {g[2]})", f"fn {kname}(" + ", ".join(ids) + ") {"]
        info = f"// tern-kernel: {kname} buffers={nb} scalars={words} simd={int(simd)} fails={int(fn.fails)}"
        return "\n".join(head + self.out + ["}", ""]), info

    def buffer_decl(self, gname, b, elem, written):
        if elem in INT64:
            at = "array<vec2<u32>>"
        elif elem in NARROW:
            at = "array<atomic<u32>>" if written else "array<u32>"
        elif elem == "atomic_uint32":
            at = "array<atomic<u32>>"
        elif elem == "atomic_int32":
            at = "array<atomic<i32>>"
        elif elem == "float16":
            at = "array<atomic<u32>>" if written else "array<u32>"
        else:
            at = f"array<{wtype(elem)}>"
        mode = "read_write" if written else "read"
        return f"@group(0) @binding({b}) var<storage, {mode}> {gname}: {at};"

    # -- gpu fns: one specialisation per kernel and array arguments
    def spec_name(self, name, arrays):
        key = (name, self.kname, tuple(arrays))
        if key not in self.specs:
            self.specs[key] = f"f_{ident(name)}_{len(self.specs)}"
            self.pending.append((name, self.kname, tuple(arrays), self.specs[key]))
        return self.specs[key]

    def specialised(self, name, kname, arrays, wname):
        fn = self.prog.fns[name]
        saved = (self.out, self.depth, self.scopes, self.fn, self.kname)
        self.out, self.depth, self.scopes, self.fn, self.kname = [], 1, [{}], fn, kname
        params, k = [], 0
        for p, t in fn.params:
            if isinstance(t, Buf):
                arr = arrays[k]
                k += 1
                if arr[0] == "loc":  # a local array: by pointer
                    v = f"a_{ident(p)}"
                    params.append(f"{v}: ptr<function, array<{wtype(t.elem)}, {arr[2]}>>")
                    self.scopes[0][p] = (("locp", v, t.elem, arr[2]), t)
                else:
                    self.scopes[0][p] = (arr, t)
            else:
                v = f"a_{ident(p)}"
                params.append(f"{v}: {wtype(t)}")
                self.scopes[0][p] = (("val", v), t)
        ret = "" if fn.ret is None else f" -> {wtype(fn.ret)}"
        head = [f"fn {wname}(" + ", ".join(params) + f"){ret} {{"]
        self.block(fn.node.body.stmts)
        if fn.ret is not None:
            self.line("return array<f32, 64>();" if isinstance(fn.ret, Mat) else f"return {literal(0, fn.ret)};")
        text = "\n".join(head + self.out + ["}", ""])
        self.out, self.depth, self.scopes, self.fn, self.kname = saved
        return text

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
                        gname = f"{self.kname}_s_{v}"
                        self.module_vars.append(f"var<workgroup> {gname}: array<{wtype(b.elem)}, {n}>;")
                        self.scopes[-1][name] = (("shr", gname, b.elem, n), t)
                    elif b.space == "local":
                        self.line(f"var {v}: array<{wtype(b.elem)}, {n}>;")
                        self.scopes[-1][name] = (("loc", v, b.elem, n), t)
                    else:  # mats: n matrices, each thread's own copies
                        self.line(f"var {v}: array<array<f32, 64>, {n}>;")
                        self.scopes[-1][name] = (("loc", v, b.elem, n), t)
                else:
                    x = self.expr(value)
                    self.line(f"var {v}: {wtype(t)} = {x};")
                    self.scopes[-1][name] = (("var", v), t)
            case P.Assign(name=name, value=value):
                ref, _ = self.lookup(name)
                self.line(f"{ref[1]} = {self.expr(value)};")
            case P.SetIndex(obj=obj, index=index, value=value):
                ref, _ = self.lookup(obj.name)
                i = self.index(index)
                x = self.expr(value)
                self.store(ref, i, x)
            case P.If(cond=cond, then=then, orelse=orelse):
                c = self.expr(cond)
                self.line(f"if ({c}) {{")
                self.nested(then.stmts)
                if orelse is not None:
                    self.line("} else {")
                    self.nested(orelse.stmts if isinstance(orelse, P.Block) else [orelse])
                self.line("}")
            case P.While(cond=cond, body=body):
                self.line("loop {")
                self.depth += 1
                c = self.expr(cond)
                self.line(f"if (!({c})) {{ break; }}")
                self.block(body.stmts)
                self.depth -= 1
                self.line("}")
            case P.For(var=var, lo=lo, hi=hi, body=body):
                t = prog.vars[id(s)]
                lo_ = self.expr(lo)
                hi_ = self.expr(hi)
                k, h = self.fresh("i"), self.fresh("hi")
                self.line(f"let {h} = {hi_};")
                self.line(f"var {k}: {wtype(t)} = {lo_};")
                self.line("loop {")
                self.depth += 1
                self.line(f"if (!({self.lt(k, h, t)})) {{ break; }}")
                self.scopes.append({var: (("val", k), t)})
                self.block(body.stmts)
                self.scopes.pop()
                self.line(f"continuing {{ {k} = {self.add(k, literal(1, t), t)}; }}")
                self.depth -= 1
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
                if value is None or self.fn.kernel:
                    self.line("return;")
                else:
                    self.line(f"return {self.expr(value)};")
            case _:
                x = self.expr(s)
                if x:
                    self.line(f"_ = {x};")

    # -- arrays
    def index(self, e):
        t = self.prog.ty[id(e)]
        x = self.expr(e)
        if t in INT64:
            return f"({x}).x"
        if t in ("int32", "int16", "int8"):
            return f"u32({x})"
        return x

    def load(self, ref, i):
        kind, name, elem = ref[0], ref[1], ref[2]
        if kind == "locp":
            return f"(*{name})[{i}]"
        if kind == "dev" and elem == "float16":
            word = f"atomicLoad(&{name}[({i}) >> 1u])" if ref[3] else f"{name}[({i}) >> 1u]"
            return f"unpack2x16float({word})[({i}) & 1u]"
        if kind == "dev" and elem in NARROW:
            w, signed = NARROW[elem]
            word = f"atomicLoad(&{name}[({i}) >> {2 if w == 8 else 1}u])" if ref[3] else f"{name}[({i}) >> {2 if w == 8 else 1}u]"
            return f"ld_{'i' if signed else 'u'}{w}({word}, {i})"
        return f"{name}[{i}]"

    def store(self, ref, i, x):
        kind, name, elem = ref[0], ref[1], ref[2]
        if kind == "locp":
            self.line(f"(*{name})[{i}] = {x};")
            return
        if kind == "dev" and elem == "float16":
            ii, sh = self.fresh("ix"), self.fresh("sh")
            self.line(f"let {ii} = {i};")
            self.line(f"let {sh} = 16u * ({ii} & 1u);")
            self.line(f"atomicAnd(&{name}[{ii} >> 1u], ~(0xffffu << {sh}));")
            self.line(f"atomicOr(&{name}[{ii} >> 1u], (pack2x16float(vec2<f32>({x}, 0.0)) & 0xffffu) << {sh});")
            return
        if kind == "dev" and elem in NARROW:
            w, _ = NARROW[elem]
            ii, sh, wd = self.fresh("ix"), self.fresh("sh"), self.fresh("w")
            mask = 0xff if w == 8 else 0xffff
            self.line(f"let {ii} = {i};")
            self.line(f"let {sh} = {8 if w == 8 else 16}u * ({ii} & {3 if w == 8 else 1}u);")
            self.line(f"let {wd} = {ii} >> {2 if w == 8 else 1}u;")
            self.line(f"atomicAnd(&{name}[{wd}], ~({mask}u << {sh}));")
            self.line(f"atomicOr(&{name}[{wd}], (bitcast<u32>({x}) & {mask}u) << {sh});")
            return
        self.line(f"{name}[{i}] = {x};")

    # -- typed operations
    def add(self, a, b, t):
        return f"w64_add({a}, {b})" if t in INT64 else f"({a} + {b})"

    def lt(self, a, b, t):
        if t == "int64":
            return f"i64_lt({a}, {b})"
        if t == "uint64":
            return f"u64_lt({a}, {b})"
        return f"({a} < {b})"

    def compare(self, op, a, b, t):
        if t in FLOATS:
            return {"<": f"f_lt({a}, {b})", ">": f"f_lt({b}, {a})", "<=": f"f_le({a}, {b})", ">=": f"f_le({b}, {a})",
                    "==": f"f_eq({a}, {b})", "!=": f"(!f_eq({a}, {b}))"}[op]
        if t not in INT64:
            return f"({a} {op} {b})"
        lt = "i64_lt" if t == "int64" else "u64_lt"
        return {"<": f"{lt}({a}, {b})", ">": f"{lt}({b}, {a})", "<=": f"(!{lt}({b}, {a}))", ">=": f"(!{lt}({a}, {b}))",
                "==": f"w64_eq({a}, {b})", "!=": f"(!w64_eq({a}, {b}))"}[op]

    # -- expressions
    def tmp(self, t, code):
        v = self.fresh()
        self.line(f"let {v}: {wtype(t)} = {code};")
        return v

    def expr(self, e):
        t = self.prog.ty[id(e)]
        if literalish(e):
            return literal(const_value(e), t)
        match e:
            case P.LogicLit(value=v):
                return "true" if v > 0 else "false"
            case P.Name(name=name):
                ref, _ = self.lookup(name)
                return ref[1]
            case P.Unary(operand=o):
                x = self.expr(o)
                if t == "logic":
                    return f"(!{x})"
                if t in INT64:
                    return f"w64_neg({x})"
                if t in ("int32",):
                    return f"bitcast<i32>(0u - bitcast<u32>({x}))"
                if t == "uint32":
                    return f"(0u - {x})"
                return f"(-{x})"
            case P.Binary(op=op, left=l, right=r):
                a, b = self.expr(l), self.expr(r)
                lt = self.prog.ty[id(l)]
                if op in ("&", "|"):
                    return f"({a} {op} {b})"
                if op in ("<", "<=", ">", ">=", "==", "!="):
                    return self.compare(op, a, b, lt)
                if lt in INT64:
                    return f"{dict(zip('+-*', ['w64_add', 'w64_sub', 'w64_mul']))[op]}({a}, {b})"
                if t in FLOATS and op == "*":
                    return f"f16q(f_mul({a}, {b}))" if t == "float16" else f"f_mul({a}, {b})"
                if t == "float16":
                    return f"f16q({a} {op} {b})"
                if t == "int32":  # (wrapping, on the bits: a constant i32 expression that overflows is an error)
                    return f"bitcast<i32>(bitcast<u32>({a}) {op} bitcast<u32>({b}))"
                return f"({a} {op} {b})"
            case P.Index(obj=obj, index=index):
                ref, _ = self.lookup(obj.name)
                return self.load(ref, self.index(index))
            case P.Call(func=P.Name(name=name), args=args):
                return self.call(e, name, args, t)
        raise TernError(f"gpu kernel: cannot translate {type(e).__name__}", e.pos)  # pragma: no cover

    def call(self, e, name, args, t):
        ty = self.prog.ty
        if name in self.prog.fns:
            arrays, xs = [], []
            for a in args:
                if isinstance(ty[id(a)], Buf):
                    ref, _ = self.lookup(a.name)
                    if ref[0] == "loc":
                        arrays.append(("loc", None, ref[3]))
                        xs.append(f"&{ref[1]}")
                    elif ref[0] == "locp":
                        arrays.append(("loc", None, ref[3]))
                        xs.append(ref[1])
                    else:
                        arrays.append(ref)
                else:
                    xs.append(self.expr(a))
            code = f"{self.spec_name(name, arrays)}({', '.join(xs)})"
            if t == "unit":
                self.line(code + ";")
                return ""
            return self.tmp(t, code)
        ax = args[0].value if args and name in (*IDS, "group_size") else 0
        xyz = "xyz"[ax]
        if name in IDS:
            return f"{IDS_FIELD[name]}.{xyz}"
        if name == "group_size":
            return f"{self.kfn.group[ax]}u"  # (the kernel's: specialisations are per kernel)
        if name == "local_index":
            return "I_li"
        if name == "lane_id":
            return "(I_li % 32u)"  # (a simdgroup is 32 consecutive threads, as on Metal)
        if name == "simd_id":
            return "(I_li / 32u)"
        if name == "mat_row":
            return "w_mat_row(I_li % 32u)"
        if name == "mat_col":
            return "w_mat_col(I_li % 32u)"
        if name == "mat_zeros":
            return self.tmp(t, "array<f32, 64>()")
        if name in ("mat_load", "mat_load_t"):
            ref, _ = self.lookup(args[0].name)
            o, st = self.index(args[1]), self.index(args[2])
            v, oo, ss, r, c = self.fresh("m"), self.fresh("o"), self.fresh("s"), self.fresh("r"), self.fresh("c")
            self.line(f"var {v}: array<f32, 64>;")
            self.line(f"let {oo} = {o}; let {ss} = {st};")
            self.line(f"for (var {r} = 0u; {r} < 8u; {r}++) {{ for (var {c} = 0u; {c} < 8u; {c}++) {{")
            idx = f"{oo} + {r} * {ss} + {c}" if name == "mat_load" else f"{oo} + {c} * {ss} + {r}"
            self.line(f"  {v}[{r} * 8u + {c}] = f32({self.load(ref, idx)});")
            self.line("} }")
            return v
        if name == "mat_store":
            c0 = self.expr(args[0])
            ref, _ = self.lookup(args[1].name)
            o, st = self.index(args[2]), self.index(args[3])
            r, c, k = self.fresh("r"), self.fresh("c"), self.fresh("k")
            self.line(f"let {r} = w_mat_row(I_li % 32u); let {c} = w_mat_col(I_li % 32u);")
            self.line(f"for (var {k} = 0u; {k} < 2u; {k}++) {{")
            val = f"{c0}[{r} * 8u + {c} + {k}]"
            if ref[2] == "float16":
                val = f"f16q({val})"
            elif ref[2] in INTS:
                val = self.convert(val, "float32", ref[2])
            self.depth += 1
            self.store(ref, f"{o} + {r} * {st} + {c} + {k}", val)
            self.depth -= 1
            self.line("}")
            return ""
        if name == "mat_elem":
            c0 = self.expr(args[0])
            return self.tmp(t, f"{c0}[w_mat_row(I_li % 32u) * 8u + w_mat_col(I_li % 32u) + {args[1].value}u]")
        if name == "mat_mma":
            a_, b_, c_ = (self.expr(x) for x in args)
            return self.tmp(t, f"mat_mma({a_}, {b_}, {c_})")
        if name == "simdgroup_barrier":  # (no subgroup barrier in WGSL: the workgroup's, stronger; it needs workgroup-
            self.line("workgroupBarrier();")  # uniform control flow, else this kernel's module doesn't compile)
            return ""
        if name == "barrier":
            self.line("workgroupBarrier();")
            return ""
        if name == "gpu_fail":
            c = self.expr(args[0])
            ct = ty[id(args[0])]
            cu = f"({c}).x" if ct in INT64 else f"bitcast<u32>({c})" if ct == "int32" else c
            self.line(f"atomicOr(&{self.kname}_ferr[0], 2147483648u);")
            self.line(f"atomicMax(&{self.kname}_ferr[3], {cu});")
            return ""
        if name == "atomic_store":
            ref, _ = self.lookup(args[0].name)
            i, v = self.index(args[1]), self.expr(args[2])
            self.line(f"atomicStore(&{ref[1]}[{i}], {v});")
            return ""
        if name == "atomic_load":
            ref, _ = self.lookup(args[0].name)
            i = self.index(args[1])
            return self.tmp(t, f"atomicLoad(&{ref[1]}[{i}])")
        if name in ATOMIC_OPS:
            ref, _ = self.lookup(args[0].name)
            i, v = self.index(args[1]), self.expr(args[2])
            op = name.split("_")[1]
            self.line(f"_ = atomic{op.capitalize()}(&{ref[1]}[{i}], {v});")
            return ""
        xs = [self.expr(a) for a in args]
        if name in INTS or name in FLOATS:
            return self.convert(xs[0], ty[id(args[0])], name)
        if name == "abs":
            if t == "int64":
                return f"i64_abs({xs[0]})"
            if t == "uint64" or t == "uint32":
                return xs[0]
            if t == "int32":
                return f"select({xs[0]}, 0i - {xs[0]}, {xs[0]} < 0i)"
            return f"abs({xs[0]})"
        if name in ("min", "max"):
            if t in INT64:
                return f"{'i' if t == 'int64' else 'u'}64_{name}({xs[0]}, {xs[1]})"
            if t in FLOATS:
                return f"f_{name}({xs[0]}, {xs[1]})"
            return f"{name}({xs[0]}, {xs[1]})"
        if name == "clamp":
            if t in INT64:
                p = "i" if t == "int64" else "u"
                return f"{p}64_min({p}64_max({xs[0]}, {xs[1]}), {xs[2]})"
            if t in FLOATS:
                return f"f_min(f_max({xs[0]}, {xs[1]}), {xs[2]})"
            return f"min(max({xs[0]}, {xs[1]}), {xs[2]})"
        if name == "select":
            return f"select({xs[2]}, {xs[1]}, {xs[0]})"
        if name in ("floordiv", "floormod", "quot", "rem"):
            if t == "int64":
                return f"i64_{name}({xs[0]}, {xs[1]})"
            if t == "uint64":
                return f"u64_{'quot' if name in ('floordiv', 'quot') else 'rem'}({xs[0]}, {xs[1]})"
            if t == "int32":
                return f"i32_{name}({xs[0]}, {xs[1]})"
            return f"u32_{'quot' if name in ('floordiv', 'quot') else 'rem'}({xs[0]}, {xs[1]})"
        if name in ("bit_and", "bit_or", "bit_xor"):
            op = {"bit_and": "&", "bit_or": "|", "bit_xor": "^"}[name]
            return f"({xs[0]} {op} {xs[1]})"
        if name == "bit_not":
            return f"w64_not({xs[0]})" if t in INT64 else f"(~{xs[0]})"
        if name in ("bit_shl", "bit_shr"):
            kt = ty[id(args[1])]
            k = f"({xs[1]}).x" if kt in INT64 else f"bitcast<u32>({xs[1]})" if INTS[kt][1] else xs[1]
            if t in INT64:
                if name == "bit_shl":
                    return f"w64_shl({xs[0]}, {k})"
                return f"{'i' if t == 'int64' else 'u'}64_shr({xs[0]}, {k})"
            if name == "bit_shl" and t == "int32":  # (on the bits: a constant i32 shift that overflows is an error)
                return f"bitcast<i32>(bitcast<u32>({xs[0]}) << ({k} & 31u))"
            op = "<<" if name == "bit_shl" else ">>"
            return f"({xs[0]} {op} ({k} & 31u))"
        if name == "clz":
            if t in INT64:
                return f"u64_clz({xs[0]})"
            return f"{wtype(t)}(countLeadingZeros({xs[0]}))"
        if name == "mulhi":
            if t in INT64:
                return f"{'i' if t == 'int64' else 'u'}64_mulhi({xs[0]}, {xs[1]})"
            return f"{'i' if t == 'int32' else 'u'}32_mulhi({xs[0]}, {xs[1]})"
        if name == "sqrt":
            return self.tmp(t, f"f16q(sqrt({xs[0]}))" if t == "float16" else f"sqrt({xs[0]})")
        # simdgroup operations: subgroups of 32 lanes (the launch checks the device's size)
        if name in SIMD_RED:
            op = name[5:]
            if t == "logic":
                return self.tmp(t, f"subgroup{'Any' if op == 'or' else 'All'}({xs[0]})")
            if t in INT64:
                return self.tmp(t, self.simd64(op, xs[0], t))
            return self.tmp(t, f"subgroup{SG_OP[op]}({xs[0]})")
        if name == "simd_shuffle_xor":
            if t in INT64:
                return self.tmp(t, f"vec2<u32>(subgroupShuffleXor(({xs[0]}).x, u32({xs[1]})), "
                                   f"subgroupShuffleXor(({xs[0]}).y, u32({xs[1]})))")
            return self.tmp(t, f"subgroupShuffleXor({xs[0]}, u32({xs[1]}))")
        if name == "simd_shuffle":
            if t in INT64:
                return self.tmp(t, f"vec2<u32>(subgroupShuffle(({xs[0]}).x, u32({xs[1]})), "
                                   f"subgroupShuffle(({xs[0]}).y, u32({xs[1]})))")
            return self.tmp(t, f"subgroupShuffle({xs[0]}, u32({xs[1]}))")
        if name == "simd_broadcast_first":
            if t in INT64:
                return self.tmp(t, f"vec2<u32>(subgroupBroadcastFirst(({xs[0]}).x), subgroupBroadcastFirst(({xs[0]}).y))")
            return self.tmp(t, f"subgroupBroadcastFirst({xs[0]})")
        if name == "simd_is_first":
            return self.tmp(t, "subgroupElect()")
        if name in ("simd_any", "simd_all"):
            return self.tmp(t, f"subgroup{'Any' if name == 'simd_any' else 'All'}({xs[0]})")
        raise TernError(f"gpu kernel: cannot translate {name}() for WebGPU", e.pos)  # pragma: no cover

    def simd64(self, op, x, t):
        """A 64-bit simdgroup reduction as 32-bit shuffles over the 32 lanes (a butterfly)."""
        v = self.fresh("r")
        self.line(f"var {v}: vec2<u32> = {x};")
        p = "i" if t == "int64" else "u"
        comb = {"sum": "w64_add({a}, {b})", "max": p + "64_max({a}, {b})", "min": p + "64_min({a}, {b})",
                "or": "({a} | {b})", "and": "({a} & {b})", "xor": "({a} ^ {b})"}[op]
        for m in (16, 8, 4, 2, 1):
            o = f"vec2<u32>(subgroupShuffleXor({v}.x, {m}u), subgroupShuffleXor({v}.y, {m}u))"
            self.line(f"{v} = {comb.format(a=v, b=o)};")
        return v

    def convert(self, x, src, dst):
        """A conversion to dst (an integer or float type) of x of type src: integers wrap / sign-extend, float ->
        integer truncates, integer -> float rounds to nearest even (to float16 through float32, as Metal's)."""
        if src == dst:
            return x
        if dst == "float16":
            return f"f16q({self.convert(x, src, 'float32')})"
        if src == "float16":
            src = "float32"  # (an f32 holding the half's value)
            if dst == "float32":
                return x
        if dst == "float32":
            if src == "float32":
                return x
            if src == "int64":
                return f"i64_to_f32({x})"
            if src == "uint64":
                return f"u64_to_f32({x})"
            return f"{'i32' if INTS[src][1] else 'u32'}_to_f32({x})"
        if src == "float32":
            if dst == "int64":
                return f"f32_to_i64({x})"
            if dst == "uint64":
                return f"f32_to_u64({x})"
            v = f"{'i32' if INTS[dst][1] else 'u32'}({x})"
            return self.narrow(v, dst)
        if dst in INT64:
            if src in INT64:
                return x
            if src in ("int32", "int16", "int8"):
                return f"i64_from_i32({x})"
            return f"u64_from_u32({x})"
        # dst: a 32-bit or narrower integer
        if src in INT64:
            v = f"bitcast<i32>(({x}).x)" if INTS[dst][1] else f"({x}).x"
        elif INTS[src][1] == INTS[dst][1]:
            v = x
        else:
            v = f"bitcast<i32>({x})" if INTS[dst][1] else f"bitcast<u32>({x})"
        return self.narrow(v, dst)

    @staticmethod
    def narrow(v, dst):
        if dst not in NARROW:
            return v
        w, signed = NARROW[dst]
        if signed:
            return f"((({v}) << {32 - w}u) >> {32 - w}u)"
        return f"(({v}) & {(1 << w) - 1}u)"


def source(prog, header="", prefix=""):
    """WGSL for a checked program (tern/gpuk.py check); kernels are named prefix + their name."""
    return Wgsl(prog, prefix).source(header)
