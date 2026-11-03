"""WGSL (WebGPU) for gpu kernels (tern/gpuk.py): the same semantics as the simulation (tern/gpuk_sim.py) and Metal
(tern/gpuk_msl.py), for tern programs on WebAssembly in a browser (docs/wasm.md "gpu kernels on WebGPU").

WGSL has no 64-bit integers, so int64 / uint64 values are vec2<u32> (low word, high word), the bits of the two's
complement value, and every operation on them is a function of the prelude below: + - * wrap, mulhi, shifts by the
amount masked to 63, comparisons, quot / rem / floordiv / floormod with the kernels' rules (a zero divisor gives 0,
MIN / -1 wraps), clz, and the conversions to and from 32-bit integers and floats. 32-bit integers are WGSL's i32 / u32 (which wrap); their divisions go through the same rules.

- Buffers of 64-bit elements are array<vec2<u32>> (the tensor's own bytes); 8- and 16-bit elements (WGSL has no such
  types) are read out of u32 words, and a written narrow buffer is array<atomic<u32>>, its stores an atomicAnd and an
  atomicOr on the word (other threads may write the word's other bytes). Narrow values in registers are i32 / u32.
- Scalars are words of one read-only storage buffer (binding = the number of buffers), read at their offsets.
- A gpu fn that takes a buffer, a shared array or a local array is specialised per call: device and shared arrays are
  module-scope variables (a kernel's own), so a specialisation names them; a local array is passed by pointer.
- simdgroup reductions, shuffles and votes become subgroup operations (`enable subgroups`). tern's simdgroups have 32
  lanes, so a kernel using them runs only where the device's subgroups have exactly 32 (the launch checks it:
  tern/wasm_webgpu.js), and assumes the hardware's subgroups are 32 consecutive threads.
- Floats are exact on every device: no float operation of the GPU is used. A float32 value is its bits (u32), and
  + - * / sqrt, conversions, float16 rounding, compares and min / max are integer arithmetic (the sf_* functions of
  the prelude, after Berkeley SoftFloat 3): IEEE 754 binary32 with round to nearest even and subnormals, as the
  simulation's numpy float32. WGSL itself would let a device flush subnormals, fold x * 0.0 to +0, round conversions
  either way and compute / and sqrt within 2.5 ulp. A float16 value is float32 bits rounded to half after every
  operation (24 >= 2 * 11 + 2 bits, so that is the correctly rounded half result); a buffer of halves is u32 words of
  half bits, stored as narrow ones. Soft floats cost tens of integer operations each; / and sqrt start from the
  device's float estimate on the significands and check and correct it exactly in integers (the bit-by-bit loops if
  it is too far off), so they too are the same on every device.
- simdgroup matrices (mat_*) are emulated in integers: each thread holds a whole 8 x 8 matrix (i32) and computes whole
  products. The matrix exactness rule (integer elements, every partial sum within 2^24) makes that the float
  accumulators' result. A lane's elements (mat_elem, mat_store, mat_row / mat_col) are Metal's, with lane_id =
  local_index % 32 and simd_id = local_index / 32. Slow, but it needs no subgroups.
- 32-bit signed arithmetic is done on u32 bits: + - * shifts wrap, and a constant i32 expression that overflows
  would be a WGSL compile error.
- simdgroup_barrier is the workgroup's barrier (WGSL has no subgroup one): stronger, and it needs workgroup-uniform
  control flow, else that kernel's module fails to compile and its launch reports the compiler's message.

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
// ---- float32 as its bits (u32): IEEE 754 binary32 with round to nearest even and subnormals, every operation in
// integer arithmetic (after Berkeley SoftFloat 3's f32 routines), so a result is the same bits on every device: WGSL
// lets an implementation flush subnormals, fold x * 0.0, and compute / and sqrt to within 2.5 ulp. float16 values are
// float32 bits rounded to half precision. NaNs: an operand NaN, quieted (the first); invalid operations give 0x7fc00000.
const SF_DNAN: u32 = 0x7fc00000u;
struct SfN { e: i32, m: u32 }
fn sf_nan(a: u32) -> bool { return (a & 0x7fffffffu) > 0x7f800000u; }
fn sf_prop(a: u32, b: u32) -> u32 { return select(b, a, sf_nan(a)) | 0x00400000u; }
fn sf_jam(a: u32, d: u32) -> u32 {  // a >> d, the bits shifted out OR-ed into bit 0
  if (d == 0u) { return a; }
  if (d < 32u) { return (a >> d) | select(0u, 1u, (a << (32u - d)) != 0u); }
  return select(0u, 1u, a != 0u);
}
// the float nearest sig * 2^(e - 156), sig < 2^31 (leading bit at 30, or a subnormal's): SoftFloat's roundPackToF32
fn sf_round_pack(s: u32, e0: i32, sig0: u32) -> u32 {
  var e = e0;
  var sig = sig0;
  if (bitcast<u32>(e) >= 0xfdu) {
    if (e < 0) {
      sig = sf_jam(sig, bitcast<u32>(0 - e));
      e = 0;
    } else if (e > 0xfd || sig + 0x40u >= 0x80000000u) {
      return (s << 31u) | 0x7f800000u;
    }
  }
  let rb = sig & 0x7fu;
  sig = (sig + 0x40u) >> 7u;
  if (rb == 0x40u) { sig = sig & 0xfffffffeu; }
  if (sig == 0u) { e = 0; }
  return (s << 31u) + (bitcast<u32>(e) << 23u) + sig;
}
fn sf_norm_round_pack(s: u32, e0: i32, sig: u32) -> u32 {
  let d = countLeadingZeros(sig) - 1u;
  let e = e0 - i32(d);
  if (d >= 7u && bitcast<u32>(e) < 0xfdu) {
    return (s << 31u) + (select(0u, bitcast<u32>(e), sig != 0u) << 23u) + (sig << (d - 7u));
  }
  return sf_round_pack(s, e, sig << d);
}
fn sf_norm_sub(m: u32) -> SfN {  // a subnormal's significand with its leading bit at 23, and its exponent
  let d = countLeadingZeros(m) - 8u;
  return SfN(1 - i32(d), m << d);
}
fn sf_add_mags(a: u32, b: u32) -> u32 {
  let s = a >> 31u;
  let ea = i32((a >> 23u) & 0xffu);
  let eb = i32((b >> 23u) & 0xffu);
  var ma = a & 0x7fffffu;
  var mb = b & 0x7fffffu;
  let diff = ea - eb;
  var ez: i32;
  var mz: u32;
  if (diff == 0) {
    if (ea == 0) { return a + mb; }
    if (ea == 0xff) { return a; }
    ez = ea;
    mz = 0x01000000u + ma + mb;
    if ((mz & 1u) == 0u && ez < 0xfe) { return (s << 31u) + (bitcast<u32>(ez) << 23u) + (mz >> 1u); }
    mz = mz << 6u;
  } else {
    ma = ma << 6u;
    mb = mb << 6u;
    if (diff < 0) {
      if (eb == 0xff) { return (s << 31u) | 0x7f800000u; }
      ez = eb;
      ma = sf_jam(ma + select(ma, 0x20000000u, ea != 0), bitcast<u32>(0 - diff));
    } else {
      if (ea == 0xff) { return a; }
      ez = ea;
      mb = sf_jam(mb + select(mb, 0x20000000u, eb != 0), bitcast<u32>(diff));
    }
    mz = 0x20000000u + ma + mb;
    if (mz < 0x40000000u) {
      ez = ez - 1;
      mz = mz << 1u;
    }
  }
  return sf_round_pack(s, ez, mz);
}
fn sf_sub_mags(a: u32, b: u32) -> u32 {
  var s = a >> 31u;
  var ea = i32((a >> 23u) & 0xffu);
  let eb = i32((b >> 23u) & 0xffu);
  var ma = a & 0x7fffffu;
  var mb = b & 0x7fffffu;
  var diff = ea - eb;
  if (diff == 0) {
    if (ea == 0xff) { return SF_DNAN; }
    let sd = bitcast<i32>(ma) - bitcast<i32>(mb);
    if (sd == 0) { return 0u; }
    if (ea != 0) { ea = ea - 1; }
    var m = bitcast<u32>(sd);
    if (sd < 0) {
      s = s ^ 1u;
      m = bitcast<u32>(0 - sd);
    }
    var d = i32(countLeadingZeros(m)) - 8;
    var ez = ea - d;
    if (ez < 0) {
      d = ea;
      ez = 0;
    }
    return (s << 31u) + (bitcast<u32>(ez) << 23u) + (m << bitcast<u32>(d));
  }
  ma = ma << 7u;
  mb = mb << 7u;
  var ez: i32;
  var mx: u32;
  var my: u32;
  if (diff < 0) {
    s = s ^ 1u;
    if (eb == 0xff) { return (s << 31u) | 0x7f800000u; }
    ez = eb - 1;
    mx = mb | 0x40000000u;
    my = ma + select(ma, 0x40000000u, ea != 0);
    diff = 0 - diff;
  } else {
    if (ea == 0xff) { return a; }
    ez = ea - 1;
    mx = ma | 0x40000000u;
    my = mb + select(mb, 0x40000000u, eb != 0);
  }
  return sf_norm_round_pack(s, ez, mx - sf_jam(my, bitcast<u32>(diff)));
}
fn sf_add(a: u32, b: u32) -> u32 {
  if (sf_nan(a) || sf_nan(b)) { return sf_prop(a, b); }
  if (((a ^ b) >> 31u) == 0u) { return sf_add_mags(a, b); }
  return sf_sub_mags(a, b);
}
fn sf_sub(a: u32, b: u32) -> u32 {
  if (sf_nan(a) || sf_nan(b)) { return sf_prop(a, b); }
  return sf_add(a, b ^ 0x80000000u);
}
fn sf_mul(a: u32, b: u32) -> u32 {
  if (sf_nan(a) || sf_nan(b)) { return sf_prop(a, b); }
  let s = (a ^ b) >> 31u;
  var ea = i32((a >> 23u) & 0xffu);
  var eb = i32((b >> 23u) & 0xffu);
  var ma = a & 0x7fffffu;
  var mb = b & 0x7fffffu;
  if (ea == 0xff || eb == 0xff) {
    if ((ea == 0 && ma == 0u) || (eb == 0 && mb == 0u)) { return SF_DNAN; }
    return (s << 31u) | 0x7f800000u;
  }
  if (ea == 0) {
    if (ma == 0u) { return s << 31u; }
    let n = sf_norm_sub(ma);
    ea = n.e;
    ma = n.m;
  }
  if (eb == 0) {
    if (mb == 0u) { return s << 31u; }
    let n = sf_norm_sub(mb);
    eb = n.e;
    mb = n.m;
  }
  var ez = ea + eb - 0x7f;
  let p = mul32_full((ma | 0x00800000u) << 7u, (mb | 0x00800000u) << 8u);
  var mz = p.y | select(0u, 1u, p.x != 0u);
  if (mz < 0x40000000u) {
    ez = ez - 1;
    mz = mz << 1u;
  }
  return sf_round_pack(s, ez, mz);
}
// The significands of / and sqrt: the device's float unit estimates them (on values in [1, 4): no subnormals, no
// specials), and integer arithmetic checks the estimate exactly and corrects it: a step on the exact residual, then
// +-1 steps. A device whose estimate is too far off for that (WGSL promises 2.5 ulp) gets the bit-by-bit loops, so
// the result never depends on the device. (n, q, residuals: 64-bit, as u32 pairs.)
fn sf_fits_i32(d: vec2<u32>) -> bool {
  return (d.y == 0u && d.x < 0x80000000u) || (d.y == 0xffffffffu && d.x >= 0x80000000u);
}
// floor(ma 2^s / mb) and whether there is a remainder, by long division (ma < 2 mb; the remainder stays below 2^24)
fn sf_div_long(ma: u32, mb: u32, s: u32) -> vec2<u32> {
  var r = ma;
  var q = 0u;
  if (r >= mb) {
    r = r - mb;
    q = 1u;
  }
  for (var i = 0u; i < s; i++) {
    r = r << 1u;
    q = q << 1u;
    if (r >= mb) {
      r = r - mb;
      q = q | 1u;
    }
  }
  return vec2<u32>(q, select(0u, 1u, r != 0u));
}
// floor(ma 2^s / mb), ma and mb in [2^23, 2^24), ma < 2 mb, s <= 26: q is exact when 0 <= ma 2^s - q mb < mb
fn sf_div_sig(ma: u32, mb: u32, s: u32) -> vec2<u32> {
  let n = w64_shl(vec2<u32>(ma, 0u), s);
  let fa = bitcast<f32>(0x3f800000u | (ma & 0x7fffffu));
  let fb = bitcast<f32>(0x3f800000u | (mb & 0x7fffffu));
  var q = u32(fa / fb * bitcast<f32>((127u + s) << 23u));
  var d = w64_sub(n, mul32_full(q, mb));
  if (sf_fits_i32(d)) {
    q = bitcast<u32>(bitcast<i32>(q) + i32(f32(bitcast<i32>(d.x)) / f32(mb)));
    d = w64_sub(n, mul32_full(q, mb));
  }
  for (var k = 0; k < 2; k++) {
    if (i64_neg_p(d)) {
      q = q - 1u;
      d = w64_add(d, vec2<u32>(mb, 0u));
    } else if (!u64_lt(d, vec2<u32>(mb, 0u))) {
      q = q + 1u;
      d = w64_sub(d, vec2<u32>(mb, 0u));
    }
  }
  if (i64_neg_p(d) || !u64_lt(d, vec2<u32>(mb, 0u))) { return sf_div_long(ma, mb, s); }
  return vec2<u32>(q, select(0u, 1u, d.x != 0u));
}
// floor(sqrt(m 2^28)) and whether it is inexact, digit by digit (27 bits; the remainder stays below 2^28)
fn sf_sqrt_long(m: u32) -> vec2<u32> {
  var r = 0u;
  var q = 0u;
  for (var j = 26; j >= 0; j--) {
    var pair = 0u;
    if (j >= 14) { pair = (m >> bitcast<u32>(2 * j - 28)) & 3u; }
    r = (r << 2u) | pair;
    let t = (q << 2u) | 1u;
    if (r >= t) {
      r = r - t;
      q = (q << 1u) | 1u;
    } else {
      q = q << 1u;
    }
  }
  return vec2<u32>(q, select(0u, 1u, r != 0u));
}
// floor(sqrt(m 2^28)), m in [2^23, 2^25) (even if >= 2^24): q is exact when 0 <= m 2^28 - q^2 <= 2 q
fn sf_sqrt_sig(m: u32) -> vec2<u32> {
  let n = w64_shl(vec2<u32>(m, 0u), 28u);
  // fm = m 2^-23, in [1, 4) (m >= 2^24 is even), so sqrt(m 2^28) = sqrt(fm) 2^25.5
  let fm = bitcast<f32>(select(0x3f800000u | (m & 0x7fffffu), 0x40000000u | ((m >> 1u) & 0x7fffffu), m >= 0x1000000u));
  var q = u32(sqrt(fm) * 47453132.0);
  var d = w64_sub(n, mul32_full(q, q));
  let df = f32(bitcast<i32>(d.y)) * 4294967296.0 + f32(d.x);
  q = bitcast<u32>(bitcast<i32>(q) + i32(df / (2.0 * f32(q))));
  d = w64_sub(n, mul32_full(q, q));
  for (var k = 0; k < 2; k++) {
    if (i64_neg_p(d)) {
      q = q - 1u;
      d = w64_sub(n, mul32_full(q, q));
    } else if (u64_lt(vec2<u32>(2u * q, 0u), d)) {
      q = q + 1u;
      d = w64_sub(n, mul32_full(q, q));
    }
  }
  if (i64_neg_p(d) || u64_lt(vec2<u32>(2u * q, 0u), d)) { return sf_sqrt_long(m); }
  return vec2<u32>(q, select(0u, 1u, d.x != 0u || d.y != 0u));
}
fn sf_div(a: u32, b: u32) -> u32 {
  if (sf_nan(a) || sf_nan(b)) { return sf_prop(a, b); }
  let s = (a ^ b) >> 31u;
  var ea = i32((a >> 23u) & 0xffu);
  var eb = i32((b >> 23u) & 0xffu);
  var ma = a & 0x7fffffu;
  var mb = b & 0x7fffffu;
  if (ea == 0xff) {
    if (eb == 0xff) { return SF_DNAN; }
    return (s << 31u) | 0x7f800000u;
  }
  if (eb == 0xff) { return s << 31u; }
  if (eb == 0) {
    if (mb == 0u) {
      if (ea == 0 && ma == 0u) { return SF_DNAN; }
      return (s << 31u) | 0x7f800000u;
    }
    let n = sf_norm_sub(mb);
    eb = n.e;
    mb = n.m;
  }
  if (ea == 0) {
    if (ma == 0u) { return s << 31u; }
    let n = sf_norm_sub(ma);
    ea = n.e;
    ma = n.m;
  }
  var ez = ea - eb + 0x7e;
  ma = ma | 0x00800000u;
  mb = mb | 0x00800000u;
  var sh = 25u;
  if (ma < mb) {
    ez = ez - 1;
    sh = 26u;
  }
  // q = floor(ma 2^sh / mb) in [2^25, 2^26): 24 bits, the round bit, one more, and a sticky bit for the rest
  let q = sf_div_sig(ma, mb, sh);
  return sf_round_pack(s, ez, (q.x << 5u) | q.y);
}
fn sf_sqrt(a: u32) -> u32 {
  if (sf_nan(a)) { return a | 0x00400000u; }
  var e = i32((a >> 23u) & 0xffu);
  var m = a & 0x7fffffu;
  if ((a >> 31u) == 1u) {
    if (e == 0 && m == 0u) { return a; }
    return SF_DNAN;
  }
  if (e == 0xff) { return a; }
  if (e == 0) {
    if (m == 0u) { return a; }
    let n = sf_norm_sub(m);
    e = n.e;
    m = n.m;
  }
  m = m | 0x00800000u;
  var x = e - 150;  // a = m 2^x, x made even
  if ((x & 1) != 0) {
    m = m << 1u;
    x = x - 1;
  }
  // q = floor(sqrt(m 2^28)), 26 or 27 bits; sqrt(a) = (4 q + sticky) 2^(x/2 - 16): a square root is never halfway,
  // so 26 bits and a sticky bit round it
  let q = sf_sqrt_sig(m);
  return sf_norm_round_pack(0u, (x >> 1u) + 140, (q.x << 2u) | q.y);
}
// compares: NaN unordered, -0 == +0
fn sf_key(a: u32) -> u32 { return select(a ^ 0x80000000u, ~a, (a >> 31u) == 1u); }
fn sf_zeros(a: u32, b: u32) -> bool { return ((a | b) & 0x7fffffffu) == 0u; }
fn sf_lt(a: u32, b: u32) -> bool { return !sf_nan(a) && !sf_nan(b) && !sf_zeros(a, b) && sf_key(a) < sf_key(b); }
fn sf_le(a: u32, b: u32) -> bool { return !sf_nan(a) && !sf_nan(b) && (sf_zeros(a, b) || sf_key(a) <= sf_key(b)); }
fn sf_eq(a: u32, b: u32) -> bool { return !sf_nan(a) && !sf_nan(b) && (a == b || sf_zeros(a, b)); }
// min / max: the non-NaN operand, and b of two equal ones (+0 / -0): tern/gpuk_sim.py's rule
fn sf_min(a: u32, b: u32) -> u32 { return select(b, a, sf_lt(a, b) || sf_nan(b)); }
fn sf_max(a: u32, b: u32) -> u32 { return select(b, a, sf_lt(b, a) || sf_nan(b)); }
// integers -> float32, nearest even
fn sf_from_u32(a: u32) -> u32 {
  if (a == 0u) { return 0u; }
  if ((a & 0x80000000u) != 0u) { return sf_round_pack(0u, 0x9d, (a >> 1u) | (a & 1u)); }
  return sf_norm_round_pack(0u, 0x9c, a);
}
fn sf_from_i32(a: i32) -> u32 {
  let m = select(bitcast<u32>(a), 0u - bitcast<u32>(a), a < 0);
  if ((m & 0x7fffffffu) == 0u) { return select(0u, 0xcf000000u, a < 0); }
  return sf_norm_round_pack(select(0u, 1u, a < 0), 0x9c, m);
}
fn sf_from_u64(u: vec2<u32>) -> u32 {
  if (u.y == 0u) { return sf_from_u32(u.x); }
  let n = countLeadingZeros(u.y);
  let top = (u.y << n) | select(0u, u.x >> ((32u - n) & 31u), n != 0u);
  let st = select(0u, 1u, (u.x << n) != 0u);
  return sf_round_pack(0u, 189 - i32(n), (top >> 1u) | (top & 1u) | st);
}
fn sf_from_i64(v: vec2<u32>) -> u32 { return sf_from_u64(i64_abs(v)) | select(0u, 0x80000000u, i64_neg_p(v)); }
// float32 -> integers, toward zero (out of range, which the simulation stops on: some value)
fn sf_mag32(a: u32) -> u32 {
  let e = i32((a >> 23u) & 0xffu);
  if (e < 127) { return 0u; }
  let m = (a & 0x7fffffu) | 0x800000u;
  let k = e - 150;
  if (k >= 0) { return select(0u, m << bitcast<u32>(k & 31), k < 32); }
  return m >> bitcast<u32>(0 - k);
}
fn sf_to_i32(a: u32) -> i32 {
  let m = sf_mag32(a);
  return bitcast<i32>(select(m, 0u - m, (a >> 31u) == 1u));
}
fn sf_to_u64(a: u32) -> vec2<u32> {
  let e = i32((a >> 23u) & 0xffu);
  if (e < 127) { return vec2<u32>(0u, 0u); }
  let m = (a & 0x7fffffu) | 0x800000u;
  let k = e - 150;
  if (k >= 0) { return w64_shl(vec2<u32>(m, 0u), bitcast<u32>(k)); }
  return vec2<u32>(m >> bitcast<u32>(0 - k), 0u);
}
fn sf_to_i64(a: u32) -> vec2<u32> {
  let u = sf_to_u64(a);
  return select(u, w64_neg(u), (a >> 31u) == 1u);
}
// float32 -> float16's precision and range (nearest even; overflow to infinity), as float32 bits
fn sf_f16q(a: u32) -> u32 {
  if (sf_nan(a)) { return a | 0x00400000u; }
  let s = a & 0x80000000u;
  let e = i32((a >> 23u) & 0xffu);
  if (e == 0xff) { return a; }
  if (e >= 143) { return s | 0x7f800000u; }
  let d = 13 + max(0, 113 - e);
  if (e == 0 || d >= 25) { return s; }
  let m = (a & 0x7fffffu) | 0x800000u;
  var q = m >> bitcast<u32>(d);
  let r = m & ((1u << bitcast<u32>(d)) - 1u);
  let h = 1u << bitcast<u32>(d - 1);
  if (r > h || (r == h && (q & 1u) == 1u)) { q = q + 1u; }
  let mq = q << bitcast<u32>(d);
  if (mq == 0u) { return s; }
  var o: u32;
  if (mq >= 0x800000u) {
    o = (bitcast<u32>(e) << 23u) + mq - 0x800000u;
  } else {
    let sh = countLeadingZeros(mq) - 8u;
    o = ((bitcast<u32>(e) - sh) << 23u) + (mq << sh) - 0x800000u;
  }
  if ((o >> 23u) >= 143u) { return s | 0x7f800000u; }
  return s | o;
}
// float16 bits <-> float32 bits (exact: a float16 value is a float32 value)
fn sf_from_half(h: u32) -> u32 {
  let s = (h & 0x8000u) << 16u;
  let e = (h >> 10u) & 0x1fu;
  let m = h & 0x3ffu;
  if (e == 31u) { return s | 0x7f800000u | (m << 13u); }
  if (e == 0u) {
    if (m == 0u) { return s; }
    let sh = countLeadingZeros(m) - 21u;
    return s | ((113u - sh) << 23u) | (((m << sh) & 0x3ffu) << 13u);
  }
  return s | ((e + 112u) << 23u) | (m << 13u);
}
// sf_to_i32(sf_from_half(h)) in a few operations (the matrices' loads: halves holding integers)
fn half_to_i32(h: u32) -> i32 {
  let e = (h >> 10u) & 0x1fu;
  if (e < 15u || e == 31u) { return 0; }
  let m = (h & 0x3ffu) | 0x400u;
  let v = bitcast<i32>(select(m >> (25u - e), m << (e - 25u), e >= 25u));
  return select(v, -v, (h & 0x8000u) != 0u);
}
fn sf_to_half(a: u32) -> u32 {
  let s = (a >> 16u) & 0x8000u;
  let e = (a >> 23u) & 0xffu;
  let m = a & 0x7fffffu;
  if (e == 0xffu) { return s | 0x7c00u | select(0u, 0x200u | (m >> 13u), m != 0u); }
  if (e < 102u) { return s; }
  if (e >= 113u) { return s | ((e - 112u) << 10u) | (m >> 13u); }
  return s | ((m | 0x800000u) >> (126u - e));
}
// 8 x 8 simdgroup matrices, emulated in integers: every thread holds the whole matrix and computes the whole product.
// The matrix exactness rule (tern/gpuk_sim.py: integer elements, every |partial sum| <= 2^24) makes the float
// accumulators' results these integers'. A lane's elements are Metal's: row w_mat_row(lane), columns w_mat_col(lane)
// and the next.
fn mat_mma(a: array<i32, 64>, b: array<i32, 64>, c: array<i32, 64>) -> array<i32, 64> {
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
# the workgroup-uniform ids are the entry's parameters, passed on to every gpu fn (its last two parameters): WGSL's
# uniformity analysis treats a read of a private variable as non-uniform, so a barrier under a branch on group_id()
# would not compile
IDS_KERNEL = {"group_id": "tgid", "grid_groups": "ng"}
# a kernel with more storage buffers than this (with the gpu_fail flags) also gets a module NAME#pk whose buffers of one
# WGSL type and access share a binding (WebGPU guarantees 8 per stage; Chrome on Apple GPUs gives 10): the host uses it
# where the device's limit is below the kernel's count
PACK_OVER = 8
MAT_NAMES = {"mat_zeros", "mat_load", "mat_load_t", "mat_mma", "mat_elem", "mat_store"}
MAT_T = ["array<i32, 64>"]  # the WGSL type of a matrix in the module being generated (Wgsl.source sets it)

# simdgroup matrices on subgroups of 32 (the kernels' simdgroups): each lane holds its own two elements, Metal's (row
# w_mat_row(lane), columns w_mat_col(lane) and the next), as a vec2<i32>; a product gathers the lane's row of a and two
# columns of b from the other lanes by subgroupShuffle: 12 shuffles and 16 multiply-adds per lane, where the whole-
# matrix emulation does all 512 in every lane. Integers, so the matrix exactness rule makes them the float
# accumulators' results, as there.
SG_MATS = r"""
fn w_mat_lane(r: u32, c: u32) -> u32 {  // the lane holding (r, c) (c even) and (r, c + 1)
  return (r >> 2u) * 16u + (c >> 2u) * 8u + ((r >> 1u) & 1u) * 4u + (r & 1u) * 2u + ((c >> 1u) & 1u);
}
// the roles' forms: A, the lane's row r of a; B, the lane's columns c, c + 1 of b; C, the lane's two elements
fn sg_mma_ab(a: array<f32, 8>, b: array<vec2<f32>, 8>, c: vec2<f32>) -> vec2<f32> {
  var s = c;
  for (var k = 0u; k < 8u; k++) { s = s + a[k] * b[k]; }
  return s;
}
fn sg_c2a(m: vec2<f32>) -> array<f32, 8> {
  let r = w_mat_row(I_li % 32u);
  var a: array<f32, 8>;
  for (var k = 0u; k < 8u; k += 2u) {
    let v = subgroupShuffle(m, w_mat_lane(r, k));
    a[k] = v.x;
    a[k + 1u] = v.y;
  }
  return a;
}
fn sg_c2b(m: vec2<f32>) -> array<vec2<f32>, 8> {
  let c = w_mat_col(I_li % 32u);
  var b: array<vec2<f32>, 8>;
  for (var k = 0u; k < 8u; k++) { b[k] = subgroupShuffle(m, w_mat_lane(k, c)); }
  return b;
}
"""


class Unsupported(Exception):
    pass


def wtype(t):
    if t in INT64:
        return "vec2<u32>"
    if t in ("int32", "int16", "int8"):
        return "i32"
    if t in ("uint32", "uint16", "uint8"):
        return "u32"
    if t in FLOATS:  # (its bits: the prelude's soft floats)
        return "u32"
    if t == "logic":
        return "bool"
    if t == "atomic_uint32":
        return "atomic<u32>"
    if t == "atomic_int32":
        return "atomic<i32>"
    if isinstance(t, Mat):  # an 8 x 8 matrix of integers: a lane's two elements (SG_MATS), or all of it in each thread
        return MAT_T[0]
    raise Unsupported(f"type {t}")  # pragma: no cover


def literal(v, t):
    if t in FLOATS:
        if t == "float16":
            v = struct.unpack("<e", struct.pack("<e", v))[0]  # (the half's value, exactly a float32)
        return f"{struct.unpack('<I', struct.pack('<f', v))[0]}u"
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


def _const_int(e):
    """the value of a constant integer expression (literals, or an integer type's conversion of them), or None"""
    if literalish(e):
        v = const_value(e)
        return v if isinstance(v, int) else None
    if isinstance(e, P.Call) and isinstance(e.func, P.Name) and e.func.name in INTS and len(e.args) == 1:
        return _const_int(e.args[0])
    return None


def _balanced(s):
    """s has balanced parentheses (so f"f({s})" is one call of f)"""
    d = 0
    for ch in s:
        d += (ch == "(") - (ch == ")")
        if d < 0:
            return False
    return d == 0


def _called(node):
    """The names of the functions called under node."""
    out = set()

    def walk(n):
        if isinstance(n, P.Call) and isinstance(n.func, P.Name):
            out.add(n.func.name)
        if isinstance(n, list):
            for x in n:
                walk(x)
        elif hasattr(n, "__dataclass_fields__"):
            for f in n.__dataclass_fields__:
                walk(getattr(n, f))

    walk(node)
    return out


BARRIERS = {"barrier", "simdgroup_barrier"}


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
              "simd_all"}  # (the operations that need the hardware's subgroups; lane_id and simd_id don't)


class Wgsl:
    """WGSL for a checked program (gpuk.Program): every kernel WebGPU can run, with the gpu fns it calls."""

    def __init__(self, prog, prefix=""):
        self.prog, self.prefix = prog, prefix
        self.n = 0
        self.specs = {}  # (fn name, kernel, binding of each array parameter) -> WGSL function name
        self.pending = []
        self.module_vars = []
        self.uses_simd = False
        self.sg_mats = False
        self.pack = False
        self.roles, self.want_role, self.exact_int = {}, "C", {}

    # -- the modules: one per kernel (with the prelude and the gpu fns it calls), so a kernel WebGPU rejects (a
    # barrier outside uniform control flow, say) leaves the others working
    def source(self, header=""):
        mods = []
        for name in self.prog.order:
            fn = self.prog.fns[name]
            if not fn.kernel:
                continue
            kname = self.prefix + ident(name)
            # a kernel using matrices: its lanes' elements on subgroups of 32 (SG_MATS), and when it has no other
            # subgroup operation a second module NAME#nosg, the whole-matrix emulation, for devices without them
            mats = self.uses_any(fn, MAT_NAMES)
            variants = [(True, ""), (False, "#nosg")] if mats and not self.needs_subgroups(fn) else [(mats, "")]
            nstorage = sum(isinstance(t, Buf) for _, t in fn.params) + int(fn.fails)
            if nstorage > PACK_OVER:
                variants += [(sg, suffix + "#pk") for sg, suffix in variants]
            for sg, suffix in variants:
                self.module_vars, self.specs, self.pending, self.uses_simd, self.sg_mats = [], {}, [], False, sg
                self.pack = suffix.endswith("#pk")
                self.exact_int = {}
                MAT_T[0] = "vec2<f32>" if sg else "array<i32, 64>"
                try:
                    text, info = self.kernel(fn)
                    bodies = []
                    while self.pending:
                        bodies.append(self.specialised(*self.pending.pop()))
                    # (subgroup_uniformity off: the kernels' simdgroup operations run where all 32 lanes take part,
                    # which the simulation checks; WGSL's static analysis can't see that)
                    head = [info] + (["enable subgroups;", "diagnostic(off, subgroup_uniformity);"]
                                     if self.uses_simd else [])
                    mods.append("\n".join([f"//#tern-module {kname}{suffix}"] + head + [PRELUDE]
                                          + ([SG_MATS] if sg else []) + self.module_vars + bodies + [text]))
                except Unsupported as ex:
                    mods.append(f"//#tern-module {kname}{suffix}\n// tern-unsupported: {kname}: {ex}\n")
                finally:
                    MAT_T[0] = "array<i32, 64>"
        return header + "// WGSL generated by tern/gpuk_wgsl.py (docs/wasm.md): one module per kernel.\n" + "\n".join(mods)

    def needs_subgroups(self, fn):
        """fn or a gpu fn it calls uses subgroup operations (reductions, shuffles, votes)."""
        return self.uses_any(fn, SIMD_NAMES)

    def uses_any(self, fn, names, seen=None):
        """fn or a gpu fn it calls calls one of names."""
        seen = set() if seen is None else seen
        if fn.name in seen:
            return False
        seen.add(fn.name)
        return _uses(fn.node, names) or any(self.uses_any(self.prog.fns[c], names, seen) for c in fn.calls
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
        self.out, self.depth, self.scopes, self.uniform = [], 1, [{}], [self.uses_any(fn, BARRIERS)]
        self.roles = self.mat_roles(fn) if self.sg_mats else {}
        nb, words, binds = 0, 0, []
        scalars = []
        for p, t in fn.params:
            if isinstance(t, Buf):
                nb += 1
            else:
                words += 2 if t in INT64 else 1
        # the uniform words: the scalars, a packed module's element offsets, then the grid's 3 extents (the host
        # dispatches it flattened: WebGPU takes at most 65535 groups per axis, the trainer's grids up to 177147)
        ew = words + (nb if self.pack else 0)
        nw = ew + 3
        P = f"{kname}_P"
        pword = lambda o: f"{P}[{o // 4}].{'xyzw'[o % 4]}"  # noqa: E731 (a word of the uniform array)
        classes, pack, k, words = {}, [], 0, 0
        for p, t in fn.params:
            if isinstance(t, Buf):
                written = p in fn.written or t.elem in ATOMICS
                off = None
                if self.pack:
                    key = self.buffer_decl("X", 0, t.elem, written)
                    if key not in classes:
                        classes[key] = len(binds)
                        gname = f"{kname}_k{len(binds)}"
                        self.module_vars.append(self.buffer_decl(gname, len(binds), t.elem, written))
                        binds.append(gname)
                    gname = binds[classes[key]]
                    pack.append(str(classes[key]))
                    off = pword(ew - nb + k)
                else:
                    gname = f"{kname}_b_{ident(p)}"
                    self.module_vars.append(self.buffer_decl(gname, len(binds), t.elem, written))
                    binds.append(gname)
                self.scopes[0][p] = (("dev", gname, t.elem, written, off), t)
                k += 1
            else:
                scalars.append((p, t, words))
                words += 2 if t in INT64 else 1
        self.module_vars.append(f"@group(0) @binding({len(binds)}) var<uniform> {P}: array<vec4<u32>, {(nw + 3) // 4}>;")
        if fn.fails:
            self.module_vars.append(f"@group(0) @binding(30) var<storage, read_write> {kname}_ferr: array<atomic<u32>, 4>;")
        simd = self.needs_subgroups(fn) or self.sg_mats
        if simd:
            self.uses_simd = True
        for p, t, o in scalars:
            if t in INT64:
                v = f"vec2<u32>({pword(o)}, {pword(o + 1)})"
            elif t == "int32":
                v = f"bitcast<i32>({pword(o)})"
            else:
                v = pword(o)
            self.scopes[0][p] = (("val", v), t)
        g = fn.group
        ids = ["@builtin(local_invocation_id) lid: vec3<u32>", "@builtin(workgroup_id) wg_id: vec3<u32>",
               "@builtin(num_workgroups) wg_n: vec3<u32>", "@builtin(local_invocation_index) li: u32"]
        self.line(f"let ng = vec3<u32>({pword(ew)}, {pword(ew + 1)}, {pword(ew + 2)});")
        self.line("let wl = wg_id.x + wg_id.y * wg_n.x + wg_id.z * wg_n.x * wg_n.y;")
        self.line("if (wl >= ng.x * ng.y * ng.z) { return; }")
        self.line("let tgid = vec3<u32>(wl % ng.x, (wl / ng.x) % ng.y, wl / (ng.x * ng.y));")
        self.line(f"let gid = tgid * vec3<u32>({g[0]}u, {g[1]}u, {g[2]}u) + lid;")
        self.line("I_gid = gid; I_lid = lid; I_tgid = tgid; I_ng = ng; I_li = li;")
        for gname in binds:  # (every binding used: the host binds them all)
            self.line(f"_ = arrayLength(&{gname});")
        self.block(fn.node.body.stmts)
        head = [f"@compute @workgroup_size({g[0]}, {g[1]}, {g[2]})", f"fn {kname}(" + ", ".join(ids) + ") {"]
        info = (f"// tern-kernel: {kname} buffers={nb} scalars={words} simd={int(simd)} fails={int(fn.fails)}"
                + (f" pack={','.join(pack)}" if self.pack else ""))
        return "\n".join(head + self.out + ["}", ""]), info

    def buffer_decl(self, gname, b, elem, written):
        if elem in INT64:
            at = "array<vec2<u32>>"
        elif elem in NARROW or elem == "float16":
            at = "array<atomic<u32>>" if written else "array<u32>"
        elif elem == "atomic_uint32":
            at = "array<atomic<u32>>"
        elif elem == "atomic_int32":
            at = "array<atomic<i32>>"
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
        saved = (self.out, self.depth, self.scopes, self.fn, self.kname, self.uniform, self.roles)
        self.roles = {}
        self.out, self.depth, self.scopes, self.fn, self.kname, self.uniform = [], 1, [{}], fn, kname, [self.uses_any(fn, BARRIERS)]
        params, k = [], 0
        for p, t in fn.params:
            if isinstance(t, Buf):
                arr = arrays[k]
                k += 1
                if arr[0] == "loc":  # a local array: by pointer
                    v = f"a_{ident(p)}"
                    et = wtype(Mat(t.elem)) if t.space == "mats" else wtype(t.elem)
                    params.append(f"{v}: ptr<function, array<{et}, {arr[2]}>>")
                    self.scopes[0][p] = (("locp", v, t.elem, arr[2]), t)
                else:
                    self.scopes[0][p] = (arr, t)
            else:
                v = f"a_{ident(p)}"
                params.append(f"{v}: {wtype(t)}")
                self.scopes[0][p] = (("val", v), t)
        ret = "" if fn.ret is None else f" -> {wtype(fn.ret)}"
        params += ["tgid: vec3<u32>", "ng: vec3<u32>"]
        head = [f"fn {wname}(" + ", ".join(params) + f"){ret} {{"]
        self.block(fn.node.body.stmts)
        if fn.ret is not None:
            self.line(f"return {MAT_T[0]}();" if isinstance(fn.ret, Mat) else f"return {literal(0, fn.ret)};")
        text = "\n".join(head + self.out + ["}", ""])
        self.out, self.depth, self.scopes, self.fn, self.kname, self.uniform, self.roles = saved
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
                    else:  # mats: n matrices (each thread's copies, or its lane's elements in the variable's role)
                        mt = self.mat_typed(self.roles.get(name, "C")) if self.sg_mats else MAT_T[0]
                        self.line(f"var {v}: array<{mt}, {n}>;")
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
                self.want_role = self.roles.get(obj.name, "C")  # (a matrix load or zeros into a mats array: its role)
                x = self.expr(value)
                self.want_role = "C"
                self.store(ref, i, x)
            case P.If(cond=cond, then=then, orelse=orelse):
                c = self.expr(cond)
                self.uniform.append(self.uniform[-1] and self.has_barrier(s))
                self.line(f"if ({c}) {{")
                self.nested(then.stmts)
                if orelse is not None:
                    self.line("} else {")
                    self.nested(orelse.stmts if isinstance(orelse, P.Block) else [orelse])
                self.line("}")
                self.uniform.pop()
            case P.While(cond=cond, body=body):
                self.uniform.append(self.uniform[-1] and self.has_barrier(s))
                self.line("loop {")
                self.depth += 1
                c = self.expr(cond)
                self.line(f"if (!({c})) {{ break; }}")
                self.block(body.stmts)
                self.depth -= 1
                self.line("}")
                self.uniform.pop()
            case P.For(var=var, lo=lo, hi=hi, body=body) if self.unrolled(s):
                # a short loop over matrices with constant bounds, unrolled: the mats arrays it indexes then have
                # constant indices, so they stay in registers (indexed at run time they go to memory)
                t = prog.vars[id(s)]
                for v in range(_const_int(lo), _const_int(hi)):
                    self.line("{")
                    self.depth += 1
                    self.scopes.append({var: (("val", literal(v, t)), t)})
                    self.uniform.append(self.uniform[-1] and self.has_barrier(s))
                    self.block(body.stmts)
                    self.uniform.pop()
                    self.scopes.pop()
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
                self.uniform.append(self.uniform[-1] and self.has_barrier(s))
                self.block(body.stmts)
                self.uniform.pop()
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

    def unrolled(self, s):
        """unroll the for loop s: matrices on subgroups, constant bounds, at most 16 trips, matrix operations in its
        body and no break / continue"""
        lo, hi = _const_int(s.lo), _const_int(s.hi)
        if not self.sg_mats or lo is None or hi is None:
            return False
        n = hi - lo
        if not 0 <= n <= 16 or not _uses(s.body, MAT_NAMES):
            return False
        found = []

        def walk(x):
            if isinstance(x, (P.Break, P.Continue)):
                found.append(x)
            elif isinstance(x, list):
                for y in x:
                    walk(y)
            elif hasattr(x, "__dataclass_fields__"):
                for f in x.__dataclass_fields__:
                    walk(getattr(x, f))

        walk(s.body)
        return not found

    def has_barrier(self, node):
        """a barrier under node, or in a gpu fn it calls"""
        return _uses(node, BARRIERS) or any(self.uses_any(self.prog.fns[c], BARRIERS) for c in _called(node)
                                            if c in self.prog.fns)

    @staticmethod
    def at(ref, i):
        """index i of the buffer ref, past its offset in a packed binding"""
        return f"({ref[4]} + {i})" if ref[0] == "dev" and ref[4] else i

    def load(self, ref, i):
        i = self.at(ref, i)
        kind, name, elem = ref[0], ref[1], ref[2]
        if kind == "locp":
            return f"(*{name})[{i}]"
        if kind == "shr" and self.uniform[-1] and elem not in ATOMICS and i.endswith("u") and i[:-1].isdigit():
            return f"workgroupUniformLoad(&{name}[{i}])"
        if kind == "dev" and elem == "float16":
            word = f"atomicLoad(&{name}[({i}) >> 1u])" if ref[3] else f"{name}[({i}) >> 1u]"
            return f"sf_from_half(ld_u16({word}, {i}))"
        if kind == "dev" and elem in NARROW:
            w, signed = NARROW[elem]
            word = f"atomicLoad(&{name}[({i}) >> {2 if w == 8 else 1}u])" if ref[3] else f"{name}[({i}) >> {2 if w == 8 else 1}u]"
            return f"ld_{'i' if signed else 'u'}{w}({word}, {i})"
        return f"{name}[{i}]"

    def store(self, ref, i, x):
        i = self.at(ref, i)
        kind, name, elem = ref[0], ref[1], ref[2]
        if kind == "locp":
            self.line(f"(*{name})[{i}] = {x};")
            return
        if kind == "dev" and elem == "float16":
            ii, sh = self.fresh("ix"), self.fresh("sh")
            self.line(f"let {ii} = {i};")
            self.line(f"let {sh} = 16u * ({ii} & 1u);")
            vv = self.fresh("v")  # (the value first: it may read the element the And clears)
            self.line(f"let {vv} = sf_to_half({x}) << {sh};")
            self.line(f"atomicAnd(&{name}[{ii} >> 1u], ~(0xffffu << {sh}));")
            self.line(f"atomicOr(&{name}[{ii} >> 1u], {vv});")
            return
        if kind == "dev" and elem in NARROW:
            w, _ = NARROW[elem]
            ii, sh, wd = self.fresh("ix"), self.fresh("sh"), self.fresh("w")
            mask = 0xff if w == 8 else 0xffff
            self.line(f"let {ii} = {i};")
            self.line(f"let {sh} = {8 if w == 8 else 16}u * ({ii} & {3 if w == 8 else 1}u);")
            self.line(f"let {wd} = {ii} >> {2 if w == 8 else 1}u;")
            vv = self.fresh("v")  # (the value first: it may read the element the And clears)
            self.line(f"let {vv} = (bitcast<u32>({x}) & {mask}u) << {sh};")
            self.line(f"atomicAnd(&{name}[{wd}], ~({mask}u << {sh}));")
            self.line(f"atomicOr(&{name}[{wd}], {vv});")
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
            return {"<": f"sf_lt({a}, {b})", ">": f"sf_lt({b}, {a})", "<=": f"sf_le({a}, {b})", ">=": f"sf_le({b}, {a})",
                    "==": f"sf_eq({a}, {b})", "!=": f"(!sf_eq({a}, {b}))"}[op]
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
                if t in FLOATS:
                    return f"({x} ^ 0x80000000u)"
                return f"(0u - {x})"
            case P.Binary(op=op, left=l, right=r):
                a, b = self.expr(l), self.expr(r)
                lt = self.prog.ty[id(l)]
                if op in ("&", "|"):
                    return f"({a} {op} {b})"
                if op in ("<", "<=", ">", ">=", "==", "!="):
                    return self.compare(op, a, b, lt)
                if lt in INT64:
                    return f"{dict(zip('+-*', ['w64_add', 'w64_sub', 'w64_mul']))[op]}({a}, {b})"
                if t in FLOATS:
                    f = {"+": "sf_add", "-": "sf_sub", "*": "sf_mul", "/": "sf_div"}[op]
                    return f"sf_f16q({f}({a}, {b}))" if t == "float16" else f"{f}({a}, {b})"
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
            code = f"{self.spec_name(name, arrays)}({', '.join(xs + ['tgid', 'ng'])})"
            if t == "unit":
                self.line(code + ";")
                return ""
            return self.tmp(t, code)
        ax = args[0].value if args and name in (*IDS, "group_size") else 0
        xyz = "xyz"[ax]
        if name in IDS:
            if name in IDS_KERNEL:
                return f"{IDS_KERNEL[name]}.{xyz}"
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
            if self.sg_mats:
                wt = self.mat_typed(self.want_role)
                return self.tmp_t(wt, f"{wt}()")
            return self.tmp(t, f"{MAT_T[0]}()")
        if self.sg_mats and name in MAT_NAMES:
            return self.sg_mat(name, args, t)
        if name in ("mat_load", "mat_load_t"):
            ref, _ = self.lookup(args[0].name)
            o, st = self.index(args[1]), self.index(args[2])
            v, oo, ss, r, c = self.fresh("m"), self.fresh("o"), self.fresh("s"), self.fresh("r"), self.fresh("c")
            self.line(f"var {v}: array<i32, 64>;")
            self.line(f"let {oo} = {o}; let {ss} = {st};")
            self.line(f"for (var {r} = 0u; {r} < 8u; {r}++) {{ for (var {c} = 0u; {c} < 8u; {c}++) {{")
            idx = f"{oo} + {r} * {ss} + {c}" if name == "mat_load" else f"{oo} + {c} * {ss} + {r}"
            self.line(f"  {v}[{r} * 8u + {c}] = {self.convert(self.load(ref, idx), ref[2], 'int32')};")
            self.line("} }")
            return v
        if name == "mat_store":
            c0 = self.expr(args[0])
            ref, _ = self.lookup(args[1].name)
            o, st = self.index(args[2]), self.index(args[3])
            r, c, k = self.fresh("r"), self.fresh("c"), self.fresh("k")
            self.line(f"let {r} = w_mat_row(I_li % 32u); let {c} = w_mat_col(I_li % 32u);")
            self.line(f"for (var {k} = 0u; {k} < 2u; {k}++) {{")
            val = self.convert(f"{c0}[{r} * 8u + {c} + {k}]", "int32", ref[2])
            self.depth += 1
            self.store(ref, f"{o} + {r} * {st} + {c} + {k}", val)
            self.depth -= 1
            self.line("}")
            return ""
        if name == "mat_elem":
            c0 = self.expr(args[0])
            x = f"{c0}[w_mat_row(I_li % 32u) * 8u + w_mat_col(I_li % 32u) + {args[1].value}u]"
            return self.tmp(t, self.convert(x, "int32", t))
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
            i, v = self.at(ref, self.index(args[1])), self.expr(args[2])
            self.line(f"atomicStore(&{ref[1]}[{i}], {v});")
            return ""
        if name == "atomic_load":
            ref, _ = self.lookup(args[0].name)
            i = self.at(ref, self.index(args[1]))
            return self.tmp(t, f"atomicLoad(&{ref[1]}[{i}])")
        if name in ATOMIC_OPS:
            ref, _ = self.lookup(args[0].name)
            i, v = self.at(ref, self.index(args[1])), self.expr(args[2])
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
            if t in FLOATS:
                return f"({xs[0]} & 0x7fffffffu)"
            return f"select({xs[0]}, 0i - {xs[0]}, {xs[0]} < 0i)"
        if name in ("min", "max"):
            if t in INT64:
                return f"{'i' if t == 'int64' else 'u'}64_{name}({xs[0]}, {xs[1]})"
            if t in FLOATS:
                return f"sf_{name}({xs[0]}, {xs[1]})"
            return f"{name}({xs[0]}, {xs[1]})"
        if name == "clamp":
            if t in INT64:
                p = "i" if t == "int64" else "u"
                return f"{p}64_min({p}64_max({xs[0]}, {xs[1]}), {xs[2]})"
            if t in FLOATS:
                return f"sf_min(sf_max({xs[0]}, {xs[1]}), {xs[2]})"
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
            return self.tmp(t, f"sf_f16q(sf_sqrt({xs[0]}))" if t == "float16" else f"sf_sqrt({xs[0]})")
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

    # -- matrices in roles (SG_MATS): a kernel's mats variable used only as the first operand of products (A) holds
    # the lane's row of each matrix, one used only as the second (B) the lane's two columns, every other (C) the
    # lane's two elements; a product of an A and a B is then 16 multiply-adds and no shuffle, and loads read the
    # role's elements straight from memory
    def mat_roles(self, fn):
        uses = {}

        def root(e):
            while isinstance(e, P.Index):
                e = e.obj
            return e.name if isinstance(e, P.Name) else None

        def note(e, role):
            r = root(e)
            if r is not None:
                uses.setdefault(r, set()).add(role)

        def walk(n):
            if isinstance(n, P.Call) and isinstance(n.func, P.Name):
                f = n.func.name
                if f == "mat_mma":
                    for a, role in zip(n.args, "ABC"):
                        note(a, role)
                elif f in ("mat_elem", "mat_store") and n.args:
                    note(n.args[0], "C")
                elif f in self.prog.fns:
                    for a in n.args:
                        note(a, "C")  # (passed to a gpu fn: the two-element form)
            if isinstance(n, P.Let) and isinstance(n.value, P.Call) and isinstance(n.value.func, P.Name) \
                    and n.value.func.name == "mats":
                arrays.add(n.name)
            if isinstance(n, (P.SetIndex, P.Assign, P.Let)):
                v = n.value
                if isinstance(v, P.Call) and isinstance(v.func, P.Name) and v.func.name == "mat_mma":
                    uses.setdefault(n.obj.name if isinstance(n, P.SetIndex) else n.name, set()).add("C")
            if isinstance(n, list):
                for x in n:
                    walk(x)
            elif hasattr(n, "__dataclass_fields__"):
                for f in n.__dataclass_fields__:
                    walk(getattr(n, f))

        arrays = set()
        walk(fn.node.body)
        return {k: (next(iter(v)) if len(v) == 1 else "C") for k, v in uses.items() if k in arrays}

    def mat_role(self, e):
        """the role of the matrix expression e (a mats variable or an element of one)"""
        while isinstance(e, P.Index):
            e = e.obj
        return self.roles.get(e.name, "C") if isinstance(e, P.Name) else "C"

    def mat_f32(self, ref, i):
        """element i of a matrix load's source as f32: a half's or float32's value as the device converts it, an
        integer's by f32() (the matrix exactness rule: integers, every partial sum within 2^24, so every product and
        sum of the f32 arithmetic below is exact: WGSL's f32 + and * round correctly)"""
        kind, name, elem = ref[0], ref[1], ref[2]
        if kind == "dev" and elem == "float16":
            j = self.at(ref, i)
            word = f"atomicLoad(&{name}[({j}) >> 1u])" if ref[3] else f"{name}[({j}) >> 1u]"
            return f"unpack2x16float({word})[({j}) & 1u]"
        if kind in ("dev", "shr", "loc") and elem in FLOATS and not (kind == "dev" and ref[3]):
            return f"bitcast<f32>({name}[{self.at(ref, i)}])"
        return f"f32({self.convert(self.load(ref, i), elem, 'int32')})"

    def mat_typed(self, role):
        return {"A": "array<f32, 8>", "B": "array<vec2<f32>, 8>"}.get(role, "vec2<f32>")

    def sg_load(self, name, args, t, role):
        ref, _ = self.lookup(args[0].name)
        o, st = self.index(args[1]), self.index(args[2])
        oo, ss, r, c = self.fresh("o"), self.fresh("s"), self.fresh("r"), self.fresh("c")
        self.line(f"let {oo} = {o}; let {ss} = {st}; let {r} = w_mat_row(I_li % 32u); let {c} = w_mat_col(I_li % 32u);")
        tr = name == "mat_load_t"
        at = (lambda rr, cc: f"{oo} + {cc} * {ss} + {rr}") if tr else (lambda rr, cc: f"{oo} + {rr} * {ss} + {cc}")
        if ref[0] == "dev" and ref[2] == "float16" and not ref[3]:  # (halves: 8 in a row are 4 words, a pair one)
            if role == "A" and not tr:
                return self.half8(ref, f"{oo} + {r} * {ss}")
            if role == "B" and tr:
                a8, b8 = self.half8(ref, f"{oo} + {c} * {ss}"), self.half8(ref, f"{oo} + ({c} + 1u) * {ss}")
                xs = [f"vec2<f32>({a8}[{k}], {b8}[{k}])" for k in range(8)]
                return self.tmp_t("array<vec2<f32>, 8>", f"array<vec2<f32>, 8>({', '.join(xs)})")
            if role == "B":
                xs = [self.half2(ref, at(f"{k}u", c)) for k in range(8)]
                return self.tmp_t("array<vec2<f32>, 8>", f"array<vec2<f32>, 8>({', '.join(xs)})")
            if role == "C" and not tr:
                return self.half2(ref, at(r, c))
        if role == "A":  # the lane's row r
            xs = [self.mat_f32(ref, at(r, f"{k}u")) for k in range(8)]
            return self.tmp_t("array<f32, 8>", f"array<f32, 8>({', '.join(xs)})")
        if role == "B":  # the lane's columns c, c + 1
            xs = [f"vec2<f32>({self.mat_f32(ref, at(f'{k}u', c))}, {self.mat_f32(ref, at(f'{k}u', f'({c} + 1u)'))})"
                  for k in range(8)]
            return self.tmp_t("array<vec2<f32>, 8>", f"array<vec2<f32>, 8>({', '.join(xs)})")
        x0, x1 = self.mat_f32(ref, at(r, c)), self.mat_f32(ref, at(r, f"({c} + 1u)"))
        return self.tmp_t("vec2<f32>", f"vec2<f32>({x0}, {x1})")

    def half8(self, ref, base):
        """8 consecutive halves of the buffer ref from element base, as f32: 4 words when base is even"""
        b, v = self.fresh("hb"), self.fresh("h8")
        name, j = ref[1], self.at(ref, base)
        self.line(f"let {b} = {j};")
        self.line(f"var {v}: array<f32, 8>;")
        self.line(f"if (({b} & 1u) == 0u) {{")
        ws = [f"unpack2x16float({name}[({b} >> 1u) + {q}u])" for q in range(4)]
        self.line(f"  let w = array<vec2<f32>, 4>({', '.join(ws)});")
        self.line(f"  {v} = array<f32, 8>(w[0].x, w[0].y, w[1].x, w[1].y, w[2].x, w[2].y, w[3].x, w[3].y);")
        self.line("} else {")
        ws = [f"unpack2x16float({name}[({b} >> 1u) + {q}u])" for q in range(5)]
        self.line(f"  let w = array<vec2<f32>, 5>({', '.join(ws)});")
        self.line(f"  {v} = array<f32, 8>(w[0].y, w[1].x, w[1].y, w[2].x, w[2].y, w[3].x, w[3].y, w[4].x);")
        self.line("}")
        return v

    def half2(self, ref, i):
        """2 consecutive halves of the buffer ref from element i, as vec2<f32>: one word when i is even"""
        b = self.fresh("hp")
        name = ref[1]
        self.line(f"let {b} = {self.at(ref, i)};")
        return self.tmp_t("vec2<f32>", f"select(vec2<f32>(unpack2x16float({name}[{b} >> 1u]).y, "
                                      f"unpack2x16float({name}[({b} >> 1u) + 1u]).x), unpack2x16float({name}[{b} >> 1u]), "
                                      f"({b} & 1u) == 0u)")

    def tmp_t(self, wt, code):
        v = self.fresh()
        self.line(f"let {v}: {wt} = {code};")
        return v

    def mat_operand(self, e, role):
        """a product's operand in role A or B"""
        if isinstance(e, P.Call) and isinstance(e.func, P.Name) and e.func.name in ("mat_load", "mat_load_t"):
            return self.sg_load(e.func.name, e.args, None, role)
        have = self.mat_role(e)
        x = self.expr(e)
        if have == role:
            return x
        return self.tmp_t(self.mat_typed(role), f"sg_c2{role.lower()}({x})")  # (from the two-element form)

    def sg_mat(self, name, args, t):
        """The matrix operations on subgroups of 32 (SG_MATS): f32 values in the variables' roles."""
        if name in ("mat_load", "mat_load_t"):
            return self.sg_load(name, args, t, self.want_role)
        if name == "mat_store":
            c0 = self.expr(args[0])
            ref, _ = self.lookup(args[1].name)
            o, st = self.index(args[2]), self.index(args[3])
            r, c = self.fresh("r"), self.fresh("c")
            self.line(f"let {r} = w_mat_row(I_li % 32u); let {c} = w_mat_col(I_li % 32u);")
            self.store(ref, f"{o} + {r} * {st} + {c}", self.convert(f"i32({c0}.x)", "int32", ref[2]))
            self.store(ref, f"{o} + {r} * {st} + {c} + 1u", self.convert(f"i32({c0}.y)", "int32", ref[2]))
            return ""
        if name == "mat_elem":
            c0 = self.expr(args[0])
            xi = f"i32({c0}.{'xy'[args[1].value]})"
            v = self.tmp(t, self.convert(xi, "int32", t))
            self.exact_int[v] = xi  # (an accumulator's float is its integer: int32(mat_elem(..)) needs no soft floats)
            return v
        if name == "mat_mma":
            a_, b_ = self.mat_operand(args[0], "A"), self.mat_operand(args[1], "B")
            c_ = self.expr(args[2])
            return self.tmp_t("vec2<f32>", f"sg_mma_ab({a_}, {b_}, {c_})")
        raise TernError(f"gpu kernel: cannot translate {name}() for WebGPU", args[0].pos)  # pragma: no cover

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
        """A conversion to dst of x of type src: integers wrap / sign-extend, float -> integer truncates toward zero,
        integer -> float rounds to nearest even (to float16 through float32: exact, as anything beyond float32's
        24 bits is beyond float16's range)."""
        if src == dst:
            return x
        if src in FLOATS and x in self.exact_int and dst in INTS:  # (a matrix accumulator's element: an integer)
            return self.convert(self.exact_int[x], "int32", dst)
        if dst == "float16":
            return f"sf_f16q({self.convert(x, src, 'float32')})"
        if (src == "float16" and dst == "int32" and x.startswith("sf_from_half(") and x.endswith(")")
                and _balanced(x[len("sf_from_half("):-1])):
            return f"half_to_i32({x[len('sf_from_half('):-1]})"  # (a half's bits read from memory: straight to int32)
        if src == "float16":
            src = "float32"  # (float32 bits holding the half's value)
            if dst == "float32":
                return x
        if dst == "float32":
            if src == "int64":
                return f"sf_from_i64({x})"
            if src == "uint64":
                return f"sf_from_u64({x})"
            return f"sf_from_{'i' if INTS[src][1] else 'u'}32({x})"
        if src == "float32":
            if dst == "int64":
                return f"sf_to_i64({x})"
            if dst == "uint64":
                return f"sf_to_u64({x})"
            v = f"sf_to_i32({x})" if INTS[dst][1] else f"bitcast<u32>(sf_to_i32({x}))"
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
