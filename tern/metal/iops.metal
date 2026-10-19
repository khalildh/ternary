// The integer trainer's elementwise and per-row ops on the GPU, for GPU batches (tern/rt_gpu_batch.m,
// docs/gpu_training.md "Batches"): RMSNorm forward / backward, RoPE forward / backward, residual adds,
// SiLU and its backward, the products, idot (exact 128-bit sums), the trit update, and range checks.
// Each kernel computes the same integer formula as the C builtin (tern/rt_int*.c, tern/rt_train.c), so
// the results are bit-identical: only integer arithmetic, sums wrap modulo 2^64 like the CPU's (order
// free), 128-bit sums as two 64-bit limbs, maxima are order free. Divisions are once per row.
//
// Every kernel gets its op's status slot (`st`, 8 words: flags, saturations, a count, a spare word and a
// 128-bit value): range errors set flag bits (the host maps them to the CPU's messages in the CPU's
// order), saturations counted like the CPU's `satc` are added to word 1.
//
// Shifts mirror the compiled C on arm64, where a shift by a register uses the amount modulo 64.

#include <metal_stdlib>
using namespace metal;

inline long rshr(long v, long s) { return s > 0 ? (v + (1L << ((s - 1) & 63))) >> (s & 63) : v; }
inline long iabs(long v) { return v < 0 ? -v : v; }
inline long sgn(long v) { return (v > 0) - (v < 0); }
inline long sat32(long v) { return v < -2147483648L ? -2147483648L : v > 2147483647L ? 2147483647L : v; }
inline long sat16(long v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
inline long satc(long v, thread uint &n) {  // symmetric sat32, counted (tern/intref_bwd.py (the spec) satc)
    if (v > 2147483647L) return n++, 2147483647L;
    if (v < -2147483647L) return n++, -2147483647L;
    return v;
}
inline long bitlen(ulong a) { return a ? 64 - long(clz(a)) : 0; }
inline long sdiv(long a, long b) { return b ? a / b : 0; }  // arm64 sdiv: 0 for a zero divisor

// floor(sqrt(a)) (tern/intref_train.py (the spec; the C builtin is retired) isqrt64): integer Newton from above ends at floor(sqrt(a)) from any
// start >= it; a float estimate raised by more than its error (2^-10 relative + 2) saves most steps
inline long isqrt64(long a) {
    if (a <= 0) return 0;
    float f = sqrt(float(a));
    long x = long(f + f * 0.0009765625f) + 2;
    for (;;) {
        long y = (x + a / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

inline uint lowbias32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

// saturations of this thread into the op's slot: one atomic per simdgroup
inline void add_sat(device atomic_uint *st, uint n) {
    n = simd_sum(n);
    if (simd_is_first() && n) atomic_fetch_add_explicit(st + 1, n, memory_order_relaxed);
}
inline void add_flag(device atomic_uint *st, uint f) {
    f = simd_or(f);
    if (simd_is_first() && f) atomic_fetch_or_explicit(st, f, memory_order_relaxed);
}

constant constexpr uint NT = 256;  // threads per threadgroup of the row kernels

// threadgroup reductions over NT threads (buf: NT longs); every thread gets the result
inline long tg_max(long v, threadgroup long *buf, uint tid) {
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = NT / 2; s > 0; s >>= 1) {
        if (tid < s) buf[tid] = max(buf[tid], buf[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    long r = buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
inline long tg_sum(long v, threadgroup long *buf, uint tid) {  // wrapping int64 sum
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = NT / 2; s > 0; s >>= 1) {
        if (tid < s) buf[tid] = long(ulong(buf[tid]) + ulong(buf[tid + s]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    long r = buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// 128-bit integers as (lo, hi) limbs, two's complement
struct i128 { ulong lo; long hi; };
inline i128 add128(i128 a, i128 b) {
    ulong lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + long(lo < a.lo)};
}
inline i128 add64(i128 a, long t) { return add128(a, {ulong(t), t < 0 ? -1L : 0L}); }
inline i128 tg_sum128(i128 v, threadgroup ulong *lo, threadgroup long *hi, uint tid) {
    lo[tid] = v.lo, hi[tid] = v.hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = NT / 2; s > 0; s >>= 1) {
        if (tid < s) {
            i128 r = add128({lo[tid], hi[tid]}, {lo[tid + s], hi[tid + s]});
            lo[tid] = r.lo, hi[tid] = r.hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    i128 r = {lo[0], hi[0]};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// ---- range check: flag `bit` when src[i] * mul is outside [lo, hi] (the product wraps like the CPU's)

struct check_params { ulong n; long mul, lo, hi; uint bit, pad; };

kernel void check_range(device const long *src [[buffer(0)]], constant check_params &p [[buffer(1)]],
                        device atomic_uint *st [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint bad = 0;
    if (i < p.n) {
        long v = long(ulong(src[i]) * ulong(p.mul));
        bad = v < p.lo || v > p.hi ? p.bit : 0u;
    }
    add_flag(st, bad);
}

// ---- elementwise ops

enum { EW_ADD, EW_ADDC, EW_MUL, EW_SILU, EW_SILU_BWD, EW_MUL_BWD, EW_SATC_RSHR, EW_RSHR };
struct ew_params { ulong n; uint op, pad; long s1, s2; };

kernel void ew(device const long *a [[buffer(0)]], device const long *b [[buffer(1)]],
               device const long *c [[buffer(2)]], device long *y [[buffer(3)]], device long *y2 [[buffer(4)]],
               constant ew_params &p [[buffer(5)]], device atomic_uint *st [[buffer(6)]],
               uint i [[thread_position_in_grid]]) {
    uint n = 0;
    if (i < p.n) {
        switch (p.op) {
            case EW_ADD: y[i] = sat32(long(ulong(a[i]) + ulong(b[i]))); break;               // iadd
            case EW_ADDC: y[i] = satc(long(ulong(a[i]) + ulong(b[i])), n); break;            // iaddc
            case EW_MUL: y[i] = sat32(rshr(long(ulong(a[i]) * ulong(b[i])), p.s1)); break;  // imul
            case EW_SILU: y[i] = c[sat16(a[i]) + 32768]; break;                              // isilu (c: table)
            case EW_SILU_BWD:                                                               // isilu_bwd(a, b = dy, c)
                y[i] = satc(rshr(long(ulong(c[sat16(a[i]) + 32768]) * ulong(b[i])), 14), n);
                break;
            case EW_MUL_BWD: {  // imul_bwd(a, b, dy = c, fa = s1, fb = s2)
                long dy = c[i];
                y[i] = satc(rshr(long(ulong(dy) * ulong(b[i])), p.s2), n);
                y2[i] = satc(rshr(long(ulong(dy) * ulong(a[i])), p.s1), n);
                break;
            }
            case EW_SATC_RSHR: y[i] = satc(rshr(a[i], p.s1), n); break;
            default: y[i] = rshr(a[i], p.s1); break;  // EW_RSHR
        }
    }
    add_sat(st, n);
}

// ---- RoPE (tern/intref_train.py (the spec; the C builtin is retired) rope_rows, tern/intref_bwd.py (the spec) rt_irope_bwd): row r at position r mod T

struct rope_params { uint n, D, T, hd, hh, bwd, pad0, pad1; };

kernel void rope(device const long *x [[buffer(0)]], device const long *tab [[buffer(1)]],
                 device long *y [[buffer(2)]], constant rope_params &p [[buffer(3)]],
                 device atomic_uint *st [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint n = 0;
    if (i < p.n) {
        uint row = i / p.D, col = i % p.D, k = col % p.hd, base = i - k;
        device const long *tb = tab + (ulong)(row % p.T) * p.hh * 2;
        if (k < 2 * p.hh) {
            uint j = k < p.hh ? k : k - p.hh;
            long c = tb[2 * j], s = tb[2 * j + 1], x1 = x[base + j], x2 = x[base + j + p.hh];
            if (!p.bwd)
                y[i] = sat16(rshr(k < p.hh ? x1 * c - x2 * s : x1 * s + x2 * c, 14));
            else
                y[i] = satc(rshr(k < p.hh ? x1 * c + x2 * s : x2 * c - x1 * s, 14), n);
        } else {
            y[i] = x[i];  // an odd head dim's last element (forward only)
        }
    }
    add_sat(st, n);
}

// ---- RMSNorm + int8 quantization per row (tern/intref_train.py (the spec; the C builtin is retired) norm_row): one simdgroup per row (the
// row's reductions by shuffles; the per-row scalars are computed by every lane alike)

struct norm_params { uint n, rows; };
constant constexpr long EPS2 = 42950;

inline long shfl_xor(long v, ushort m) {  // as two 32-bit shuffles
    uint2 p = as_type<uint2>(v);
    p.x = simd_shuffle_xor(p.x, m);
    p.y = simd_shuffle_xor(p.y, m);
    return as_type<long>(p);
}
inline long sg_max(long v) {
    for (ushort m = 16; m > 0; m >>= 1) v = max(v, shfl_xor(v, m));
    return v;
}
inline long sg_sum(long v) {  // wrapping
    for (ushort m = 16; m > 0; m >>= 1) v = long(ulong(v) + ulong(shfl_xor(v, m)));
    return v;
}

kernel void norm_fwd(device const long *X [[buffer(0)]], device const long *g [[buffer(1)]],
                     device long *Q [[buffer(2)]], device long *A [[buffer(3)]], device long *RMS [[buffer(4)]],
                     constant norm_params &p [[buffer(5)]], uint gid [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid / 32, n = p.n;
    if (row >= p.rows) return;  // whole simdgroups: threadgroups are multiples of 32
    device const long *x = X + (ulong)row * n;
    device long *q = Q + (ulong)row * n;
    long m = 0, mx = 0;
    for (uint i = lane; i < n; i += 32) {
        long v = sat32(rshr(long(ulong(x[i]) * ulong(g[i])), 16));
        m = max(m, iabs(v));
        mx = max(mx, iabs(x[i]));
    }
    m = sg_max(m);
    mx = sg_max(mx);
    long s = max(bitlen(ulong(mx)) - 24, 0L), ss = 0;
    for (uint i = lane; i < n; i += 32) {
        long z = rshr(x[i], s);
        ss = long(ulong(ss) + ulong(z * z));
    }
    ss = sg_sum(ss);
    long ms = ss / long(n) + (EPS2 >> ((2 * s) & 63));
    long rms = isqrt64(ms << 14) << s;
    if (lane == 0) {
        RMS[row] = rms;
        A[row] = m ? sdiv(m << 31, 127 * rms) : 0;
    }
    long R = m ? (127L << 32) / m : 0;
    for (uint i = lane; i < n; i += 32) {
        long v = sat32(rshr(long(ulong(x[i]) * ulong(g[i])), 16));
        long a = (iabs(v) * R + (1L << 31)) >> 32;
        q[i] = m ? (v < 0 ? -a : a) : 0;
    }
}

// ---- RMSNorm backward (tern/intref_bwd.py (the spec) rt_inorm_bwd): one simdgroup per row; the gain gradient's
// per-row terms go to C (rows x n), summed over rows by colsum_part / colsum

inline long rdivs(long a, long b) { return sgn(a) * sdiv(iabs(a) + (b >> 1), b); }

kernel void norm_bwd(device const long *X [[buffer(0)]], device const long *g [[buffer(1)]],
                     device const long *DY [[buffer(2)]], device long *DX [[buffer(3)]], device long *C [[buffer(4)]],
                     constant norm_params &p [[buffer(5)]], device atomic_uint *st [[buffer(6)]],
                     uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid / 32, n = p.n;
    if (row >= p.rows) return;
    const ulong o = (ulong)row * n;
    device const long *x = X + o, *dv = DY + o;
    long mx = 0, ss = 0;
    for (uint i = lane; i < n; i += 32) mx = max(mx, iabs(x[i]));
    mx = sg_max(mx);
    long s = max(bitlen(ulong(mx)) - 24, 0L);
    for (uint i = lane; i < n; i += 32) {
        long z = rshr(x[i], s);
        ss = long(ulong(ss) + ulong(z * z));
    }
    ss = sg_sum(ss);
    long ms = ss / long(n) + (EPS2 >> ((2 * s) & 63)), r = isqrt64(ms << 14);
    long R = sdiv(1L << 62, r), tt = max(bitlen(ulong(R)) - 39, 0L), Rt = R >> tt;
    long mg = 0;
    for (uint i = lane; i < n; i += 32) {
        long xh = rshr(rshr(x[i], s) * Rt, 39 - tt), gd = rshr(long(ulong(g[i]) * ulong(dv[i])), 16);
        mg = max(mg, iabs(gd));
        C[o + i] = rshr(long(ulong(dv[i]) * ulong(xh)), 16);
    }
    mg = sg_max(mg);
    long k = max(bitlen(ulong(mg)) - 24, 0L), c = 0;
    for (uint i = lane; i < n; i += 32) {
        long xh = rshr(rshr(x[i], s) * Rt, 39 - tt), gd = rshr(long(ulong(g[i]) * ulong(dv[i])), 16);
        c = long(ulong(c) + ulong(xh) * ulong(rshr(gd, k)));
    }
    c = sg_sum(c);
    long mu = k <= 16 ? rdivs(c, long(n) << (16 - k)) : long(ulong(rdivs(c, long(n))) * (1UL << ((k - 16) & 63)));
    long mu_ = 0;
    for (uint i = lane; i < n; i += 32) {
        long xh = rshr(rshr(x[i], s) * Rt, 39 - tt), gd = rshr(long(ulong(g[i]) * ulong(dv[i])), 16);
        long u = long(ulong(gd) - ulong(rshr(long(ulong(xh) * ulong(mu)), 16)));
        mu_ = max(mu_, iabs(u));
    }
    mu_ = sg_max(mu_);
    long t2 = max(bitlen(ulong(mu_)) + bitlen(ulong(R)) - 62, 0L), Rs = R >> t2, sh = 39 + s - t2;
    uint ns = 0;
    for (uint i = lane; i < n; i += 32) {
        long xh = rshr(rshr(x[i], s) * Rt, 39 - tt), gd = rshr(long(ulong(g[i]) * ulong(dv[i])), 16);
        long u = long(ulong(gd) - ulong(rshr(long(ulong(xh) * ulong(mu)), 16)));
        DX[o + i] = satc(rshr(long(ulong(u) * ulong(Rs)), sh), ns);
    }
    add_sat(st, ns);
}

// column sums of C (rows x n, int64 wrapping): P[z][i] = sum of rows [64 z, 64 z + 64), then out[i] = sum_z P[z][i]
struct colsum_params { uint rows, n, chunks, pad; };

kernel void colsum_part(device const long *C [[buffer(0)]], device long *P [[buffer(1)]],
                        constant colsum_params &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.n || gid.y >= p.chunks) return;
    ulong s = 0;
    for (uint r = gid.y * 64; r < min(p.rows, gid.y * 64 + 64); r++) s += ulong(C[(ulong)r * p.n + gid.x]);
    P[(ulong)gid.y * p.n + gid.x] = long(s);
}

kernel void colsum(device const long *P [[buffer(0)]], device long *out [[buffer(1)]],
                   constant colsum_params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    ulong s = 0;
    for (uint z = 0; z < p.chunks; z++) s += ulong(P[(ulong)z * p.n + i]);
    out[i] = long(s);
}

// ---- idot (tern/rt_int_step.c rt_idot): sum of rshr(a b, shift) in 128 bits, clamped to +-2^62.
// dot_part: partial sums per threadgroup (P: 2 longs each); dot_final: one threadgroup, the clamp,
// dst[k]. Flag bit 1: a value beyond +-2^31.

struct dot_params { ulong n, k; long shift; uint parts, pad; };

kernel void dot_part(device const long *a [[buffer(0)]], device const long *b [[buffer(1)]],
                     device long *P [[buffer(2)]], constant dot_params &p [[buffer(3)]],
                     device atomic_uint *st [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ulong lo[NT];
    threadgroup long hi[NT];
    i128 s = {0, 0};
    uint bad = 0;
    const long L = 1L << 31;
    for (ulong i = (ulong)tg * NT + tid; i < p.n; i += (ulong)p.parts * NT) {
        long x = a[i], y = b[i];
        bad |= iabs(x) > L || iabs(y) > L;
        s = add64(s, rshr(long(ulong(x) * ulong(y)), p.shift));
    }
    add_flag(st, bad);
    s = tg_sum128(s, lo, hi, tid);
    if (tid == 0) P[2 * tg] = long(s.lo), P[2 * tg + 1] = s.hi;
}

kernel void dot_final(device const long *P [[buffer(0)]], device long *dst [[buffer(1)]],
                      constant dot_params &p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ulong lo[NT];
    threadgroup long hi[NT];
    i128 s = {0, 0};
    for (uint z = tid; z < p.parts; z += NT) s = add128(s, {ulong(P[2 * z]), P[2 * z + 1]});
    s = tg_sum128(s, lo, hi, tid);
    if (tid == 0) {
        const long M = 1L << 62;
        long r;
        if (s.hi > 0 || (s.hi == 0 && s.lo > ulong(M))) r = M;
        else if (s.hi < -1 || (s.hi == -1 && s.lo < ulong(-M))) r = -M;
        else r = long(s.lo);
        dst[p.k] = r;
    }
}

// ---- the integer trit update (examples/trit_update.tern step, docs/integer_update.md)

// tu_part: per threadgroup the u128 sum of squares of G (P: 2 ulongs each), flag bit 1 for a value
// outside int32; tu_final: one threadgroup, the sum into the slot's words 4..7
kernel void tu_part(device const long *G [[buffer(0)]], device ulong *P [[buffer(1)]],
                    constant dot_params &p [[buffer(2)]], device atomic_uint *st [[buffer(3)]],
                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ulong lo[NT];
    threadgroup long hi[NT];
    i128 s = {0, 0};
    uint bad = 0;
    for (ulong i = (ulong)tg * NT + tid; i < p.n; i += (ulong)p.parts * NT) {
        long v = G[i];
        bad |= v < -2147483648L || v > 2147483647L;
        s = add128(s, {ulong(v * v), 0});
    }
    add_flag(st, bad);
    s = tg_sum128(s, lo, hi, tid);
    if (tid == 0) P[2 * tg] = s.lo, P[2 * tg + 1] = ulong(s.hi);
}

kernel void tu_final(device const ulong *P [[buffer(0)]], device uint *st [[buffer(1)]],
                     constant dot_params &p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ulong lo[NT];
    threadgroup long hi[NT];
    i128 s = {0, 0};
    for (uint z = tid; z < p.parts; z += NT) s = add128(s, {P[2 * z], long(P[2 * z + 1])});
    s = tg_sum128(s, lo, hi, tid);
    if (tid == 0) {
        st[4] = uint(s.lo), st[5] = uint(s.lo >> 32), st[6] = uint(ulong(s.hi)), st[7] = uint(ulong(s.hi) >> 32);
    }
}

struct tu_params { uint rows, cols, groups, ngroups; long K, S; uint key; int decay; uint rowmajor, frac; };

// one thread per (row, group of 3 columns sharing an index byte); flips into the slot's word 2. frac F in 0..5: the
// accumulators at F fractional bits (docs/integer_update.md "Finer accumulators"); F = 0 is the whole-level rule.
kernel void tu_update(device uchar *W [[buffer(0)]], device char *ACC [[buffer(1)]], device const long *G [[buffer(2)]],
                      constant tu_params &p [[buffer(3)]], device atomic_uint *st [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint flips = 0;
    const int fb = int(min(p.frac, 5u)), sh = 16 - fb, mask = (1 << sh) - 1, lo = -(4 << fb), hi = min(4 << fb, 127);
    if (gid.x < p.ngroups && gid.y < p.rows) {
        const uint r = gid.y, g = gid.x, rb = r / 64, rr = r % 64;
        device uchar *wb = W + ((ulong)rb * p.groups + g) * 64 + rr;
        int e = *wb;
        for (uint j = 0; j < 3; j++) {
            uint c = 3 * g + j;
            if (c >= p.cols) break;
            int p3 = j == 0 ? 1 : j == 1 ? 3 : 9;
            // the accumulators row-major (examples/trit_update.tern; rowmajor = 0: the deleted C state's block-column order, unused)
            device char *a = p.rowmajor ? ACC + (ulong)r * p.cols + c : ACC + ((ulong)rb * p.cols + c) * 64 + rr;
            int gv = int(G[(ulong)r * p.cols + c]);
            long delta = sat32((long(gv) * p.K) >> p.S);
            int uu = int(sat32((long(int(*a) * p.decay) >> fb) + delta));
            int t = e < 27 ? (e / p3) % 3 - 1 : 0;
            int d = int(uu > 131072) - int(uu < -131072);
            int nt = clamp(t - d, -1, 1);
            if (nt != t) e += (nt - t) * p3, uu = 0, flips++;
            int rnd = int(lowbias32(r * p.cols + c + p.key) >> (16 + fb));
            int lvl = (uu >> sh) + (((uu & mask) + rnd) >> sh);
            *a = char(clamp(lvl, lo, hi));
        }
        *wb = uchar(e);
    }
    flips = simd_sum(flips);
    if (simd_is_first() && flips) atomic_fetch_add_explicit((device atomic_uint *)st + 2, flips, memory_order_relaxed);
}
