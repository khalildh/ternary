// Generated from tern/gpu/iops.tern by `uv run python -m tern.gpuk_msl tern/gpu/iops.tern` (tern/gpuk_msl.py). Do not edit.

#include <metal_stdlib>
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

inline long f_rshr(long a_v, long a_s, thread const tern_ids &I) {
    if ((a_s > long(0L))) {
        return w_shr(w_add(a_v, w_shl(long(long(1L)), ulong(w_sub(a_s, long(1L))))), ulong(a_s));
    }
    return a_v;
    return long(0L);
}

inline long f_sat32(long a_v, thread const tern_ids &I) {
    return min(max(a_v, long(-2147483648L)), long(2147483647L));
    return long(0L);
}

inline long f_sat16(long a_v, thread const tern_ids &I) {
    return min(max(a_v, long(-32768L)), long(32767L));
    return long(0L);
}

inline long f_satc(long a_v, thread const tern_ids &I) {
    return min(max(a_v, long(-2147483647L)), long(2147483647L));
    return long(0L);
}

inline uint f_satc_n(long a_v, thread const tern_ids &I) {
    return (bool(int((a_v > long(2147483647L))) | int((a_v < long(-2147483647L)))) ? uint(1) : uint(0));
    return uint(0);
}

inline long f_bitlen(ulong a_a, thread const tern_ids &I) {
    if ((a_a == 0UL)) {
        return long(0L);
    }
    return w_sub(long(64L), long(w_clz(a_a)));
    return long(0L);
}

inline long f_sgn(long a_v, thread const tern_ids &I) {
    return ((a_v > long(0L)) ? long(1L) : ((a_v < long(0L)) ? long(-1L) : long(0L)));
    return long(0L);
}

inline long f_isqrt64(long a_a, device atomic_uint *_ferr, thread const tern_ids &I) {
    if ((a_a <= long(0L))) {
        if ((a_a < long(0L))) {
            atomic_fetch_or_explicit(&_ferr[0], 2147483648u, memory_order_relaxed);
            atomic_fetch_max_explicit(&_ferr[3], uint(31), memory_order_relaxed);
        }
        return long(0L);
    }
    const float t2 = precise::sqrt(w_i2f(a_a));
    float v1_f = t2;
    long v3_x = w_add(w_f2i((v1_f + (v1_f * as_type<float>(981467136u)))), long(2L));
    while (true) {
        if (!(true)) break;
        long v4_y = w_shr(w_add(v3_x, w_quot(a_a, v3_x)), ulong(long(1L)));
        if ((v4_y >= v3_x)) {
            return v3_x;
        }
        v3_x = v4_y;
    }
    return v3_x;
    return long(0L);
}

inline uint f_lowbias32(uint a_v, thread const tern_ids &I) {
    uint v5_x = (a_v ^ w_shr(a_v, ulong(uint(16))));
    v5_x = w_mul(v5_x, uint(2146121005));
    v5_x = (v5_x ^ w_shr(v5_x, ulong(uint(15))));
    v5_x = w_mul(v5_x, uint(2221713035));
    return (v5_x ^ w_shr(v5_x, ulong(uint(16))));
    return uint(0);
}

inline void f_add_sat(device atomic_uint *a_st, uint a_n, thread const tern_ids &I) {
    const uint t7 = simd_sum(a_n);
    uint v6_t = t7;
    const bool t8 = simd_is_first();
    if (bool(int(t8) & int((v6_t != uint(0))))) {
        atomic_fetch_add_explicit(&a_st[uint(1)], v6_t, memory_order_relaxed);
    }
}

inline void f_add_flag(device atomic_uint *a_st, uint a_f, thread const tern_ids &I) {
    const uint t10 = simd_or(a_f);
    uint v9_t = t10;
    const bool t11 = simd_is_first();
    if (bool(int(t11) & int((v9_t != uint(0))))) {
        atomic_fetch_or_explicit(&a_st[uint(0)], v9_t, memory_order_relaxed);
    }
}

inline void f_tg_sum128(threadgroup ulong *a_lo, threadgroup long *a_hi, uint a_t, thread const tern_ids &I) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v12_s = uint(128);
    while (true) {
        if (!((v12_s > uint(0)))) break;
        if ((a_t < v12_s)) {
            ulong v13_a = a_lo[a_t];
            ulong v14_l = w_add(v13_a, a_lo[w_add(a_t, v12_s)]);
            a_hi[a_t] = w_add(w_add(a_hi[a_t], a_hi[w_add(a_t, v12_s)]), ((v14_l < v13_a) ? long(1L) : long(0L)));
            a_lo[a_t] = v14_l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v12_s = w_shr(v12_s, ulong(uint(1)));
    }
}

struct check_range_p0 {
    ulong n;
    long mul;
    long lo;
    long hi;
    uint bit;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void check_range(device const long *b_src [[buffer(0)]],
        constant check_range_p0 &P0 [[buffer(1)]],
        device atomic_uint *b_st [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v15_i = I.gid.x;
    uint v16_bad = uint(0);
    if ((ulong(v15_i) < P0.n)) {
        long v17_v = w_mul(b_src[v15_i], P0.mul);
        if (bool(int((v17_v < P0.lo)) | int((v17_v > P0.hi)))) {
            v16_bad = P0.bit;
        }
    }
    f_add_flag(b_st, v16_bad, I);
}

struct ew_p0 {
    ulong n;
    uint op;
    uint pad;
    long s1;
    long s2;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void ew(device const long *b_a [[buffer(0)]],
        device const long *b_b [[buffer(1)]],
        device const long *b_c [[buffer(2)]],
        device long *b_y [[buffer(3)]],
        device long *b_y2 [[buffer(4)]],
        constant ew_p0 &P0 [[buffer(5)]],
        device atomic_uint *b_st [[buffer(6)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v18_i = I.gid.x;
    uint v19_ns = uint(0);
    if ((ulong(v18_i) < P0.n)) {
        if ((P0.op == uint(0))) {
            const long t20 = f_sat32(w_add(b_a[v18_i], b_b[v18_i]), I);
            b_y[v18_i] = t20;
        } else {
            if ((P0.op == uint(1))) {
                long v21_v = w_add(b_a[v18_i], b_b[v18_i]);
                const uint t22 = f_satc_n(v21_v, I);
                v19_ns = t22;
                const long t23 = f_satc(v21_v, I);
                b_y[v18_i] = t23;
            } else {
                if ((P0.op == uint(2))) {
                    const long t24 = f_rshr(w_mul(b_a[v18_i], b_b[v18_i]), P0.s1, I);
                    const long t25 = f_sat32(t24, I);
                    b_y[v18_i] = t25;
                } else {
                    if ((P0.op == uint(3))) {
                        const long t26 = f_sat16(b_a[v18_i], I);
                        b_y[v18_i] = b_c[w_add(t26, long(32768L))];
                    } else {
                        if ((P0.op == uint(4))) {
                            const long t28 = f_sat16(b_a[v18_i], I);
                            const long t29 = f_rshr(w_mul(b_c[w_add(t28, long(32768L))], b_b[v18_i]), long(14L), I);
                            long v27_v = t29;
                            const uint t30 = f_satc_n(v27_v, I);
                            v19_ns = t30;
                            const long t31 = f_satc(v27_v, I);
                            b_y[v18_i] = t31;
                        } else {
                            if ((P0.op == uint(5))) {
                                long v32_dy = b_c[v18_i];
                                const long t34 = f_rshr(w_mul(v32_dy, b_b[v18_i]), P0.s2, I);
                                long v33_u = t34;
                                const long t36 = f_rshr(w_mul(v32_dy, b_a[v18_i]), P0.s1, I);
                                long v35_w = t36;
                                const uint t37 = f_satc_n(v33_u, I);
                                const uint t38 = f_satc_n(v35_w, I);
                                v19_ns = w_add(t37, t38);
                                const long t39 = f_satc(v33_u, I);
                                b_y[v18_i] = t39;
                                const long t40 = f_satc(v35_w, I);
                                b_y2[v18_i] = t40;
                            } else {
                                if ((P0.op == uint(6))) {
                                    const long t42 = f_rshr(b_a[v18_i], P0.s1, I);
                                    long v41_v = t42;
                                    const uint t43 = f_satc_n(v41_v, I);
                                    v19_ns = t43;
                                    const long t44 = f_satc(v41_v, I);
                                    b_y[v18_i] = t44;
                                } else {
                                    const long t45 = f_rshr(b_a[v18_i], P0.s1, I);
                                    b_y[v18_i] = t45;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    f_add_sat(b_st, v19_ns, I);
}

struct rope_p0 {
    uint n;
    uint D;
    uint T;
    uint hd;
    uint hh;
    uint bwd;
    uint pad0;
    uint pad1;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void rope(device const long *b_x [[buffer(0)]],
        device const long *b_tab [[buffer(1)]],
        device long *b_y [[buffer(2)]],
        constant rope_p0 &P0 [[buffer(3)]],
        device atomic_uint *b_st [[buffer(4)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v46_i = I.gid.x;
    uint v47_ns = uint(0);
    if ((v46_i < P0.n)) {
        uint v48_row = w_floordiv(v46_i, P0.D);
        uint v49_k = w_floormod(w_floormod(v46_i, P0.D), P0.hd);
        uint v50_base = w_sub(v46_i, v49_k);
        ulong v51_tb = w_mul(w_mul(ulong(w_floormod(v48_row, P0.T)), ulong(P0.hh)), 2UL);
        if ((v49_k < w_mul(uint(2), P0.hh))) {
            uint v52_j = ((v49_k < P0.hh) ? v49_k : w_sub(v49_k, P0.hh));
            long v53_c = b_tab[w_add(v51_tb, ulong(w_mul(uint(2), v52_j)))];
            long v54_s = b_tab[w_add(v51_tb, ulong(w_add(w_mul(uint(2), v52_j), uint(1))))];
            long v55_x1 = b_x[w_add(v50_base, v52_j)];
            long v56_x2 = b_x[w_add(w_add(v50_base, v52_j), P0.hh)];
            if ((P0.bwd == uint(0))) {
                const long t57 = f_rshr(((v49_k < P0.hh) ? w_sub(w_mul(v55_x1, v53_c), w_mul(v56_x2, v54_s)) : w_add(w_mul(v55_x1, v54_s), w_mul(v56_x2, v53_c))), long(14L), I);
                const long t58 = f_sat16(t57, I);
                b_y[v46_i] = t58;
            } else {
                const long t60 = f_rshr(((v49_k < P0.hh) ? w_add(w_mul(v55_x1, v53_c), w_mul(v56_x2, v54_s)) : w_sub(w_mul(v56_x2, v53_c), w_mul(v55_x1, v54_s))), long(14L), I);
                long v59_v = t60;
                const uint t61 = f_satc_n(v59_v, I);
                v47_ns = t61;
                const long t62 = f_satc(v59_v, I);
                b_y[v46_i] = t62;
            }
        } else {
            b_y[v46_i] = b_x[v46_i];
        }
    }
    f_add_sat(b_st, v47_ns, I);
}

inline long f_eps2(long a_s, thread const tern_ids &I) {
    return w_shr(long(long(42950L)), ulong(w_mul(long(2L), a_s)));
    return long(0L);
}

struct norm_fwd_p0 {
    uint n;
    uint rows;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void norm_fwd(device const long *b_X [[buffer(0)]],
        device const long *b_g [[buffer(1)]],
        device long *b_Q [[buffer(2)]],
        device long *b_A [[buffer(3)]],
        device long *b_RMS [[buffer(4)]],
        constant norm_fwd_p0 &P0 [[buffer(5)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v63_row = w_floordiv(I.gid.x, uint(32));
    if ((v63_row >= P0.rows)) {
        return;
    }
    ulong v64_o = w_mul(ulong(v63_row), ulong(P0.n));
    uint v65_lane = I.lane;
    long v66_m = long(long(0L));
    long v67_mx = long(long(0L));
    uint v68_i = v65_lane;
    while (true) {
        if (!((v68_i < P0.n))) break;
        long v69_xi = b_X[w_add(v64_o, ulong(v68_i))];
        const long t71 = f_rshr(w_mul(v69_xi, b_g[v68_i]), long(16L), I);
        const long t72 = f_sat32(t71, I);
        long v70_v = t72;
        v66_m = max(v66_m, w_abs(v70_v));
        v67_mx = max(v67_mx, w_abs(v69_xi));
        v68_i = w_add(v68_i, uint(32));
    }
    const long t73 = w_sg_max(v66_m);
    v66_m = t73;
    const long t74 = w_sg_max(v67_mx);
    v67_mx = t74;
    const long t76 = f_bitlen(ulong(v67_mx), I);
    long v75_s = max(w_sub(t76, long(24L)), long(0L));
    long v77_ss = long(long(0L));
    v68_i = v65_lane;
    while (true) {
        if (!((v68_i < P0.n))) break;
        const long t79 = f_rshr(b_X[w_add(v64_o, ulong(v68_i))], v75_s, I);
        long v78_z = t79;
        v77_ss = w_add(v77_ss, w_mul(v78_z, v78_z));
        v68_i = w_add(v68_i, uint(32));
    }
    const long t80 = w_sg_sum(v77_ss);
    v77_ss = t80;
    const long t82 = f_eps2(v75_s, I);
    long v81_ms = w_add(w_quot(v77_ss, long(P0.n)), t82);
    const long t84 = f_isqrt64(w_shl(v81_ms, ulong(long(14L))), _ferr, I);
    long v83_rms = w_shl(t84, ulong(v75_s));
    if ((v65_lane == uint(0))) {
        b_RMS[v63_row] = v83_rms;
        b_A[v63_row] = ((v66_m != long(0L)) ? w_quot(w_shl(v66_m, ulong(long(31L))), w_mul(long(127L), v83_rms)) : long(0L));
    }
    long v85_R = ((v66_m != long(0L)) ? w_quot(w_shl(long(long(127L)), ulong(long(32L))), v66_m) : long(0L));
    v68_i = v65_lane;
    while (true) {
        if (!((v68_i < P0.n))) break;
        const long t87 = f_rshr(w_mul(b_X[w_add(v64_o, ulong(v68_i))], b_g[v68_i]), long(16L), I);
        const long t88 = f_sat32(t87, I);
        long v86_v = t88;
        long v89_a = w_shr(w_add(w_mul(w_abs(v86_v), v85_R), w_shl(long(long(1L)), ulong(long(31L)))), ulong(long(32L)));
        b_Q[w_add(v64_o, ulong(v68_i))] = ((v66_m != long(0L)) ? ((v86_v < long(0L)) ? w_sub(long(0L), v89_a) : v89_a) : long(0L));
        v68_i = w_add(v68_i, uint(32));
    }
}

inline long f_rdivs(long a_a, long a_b, thread const tern_ids &I) {
    const long t90 = f_sgn(a_a, I);
    return w_mul(t90, w_quot(w_add(w_abs(a_a), w_shr(a_b, ulong(long(1L)))), a_b));
    return long(0L);
}

struct norm_bwd_p0 {
    uint n;
    uint rows;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void norm_bwd(device const long *b_X [[buffer(0)]],
        device const long *b_g [[buffer(1)]],
        device const long *b_DY [[buffer(2)]],
        device long *b_DX [[buffer(3)]],
        device long *b_C [[buffer(4)]],
        constant norm_bwd_p0 &P0 [[buffer(5)]],
        device atomic_uint *b_st [[buffer(6)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v91_row = w_floordiv(I.gid.x, uint(32));
    if ((v91_row >= P0.rows)) {
        return;
    }
    ulong v92_o = w_mul(ulong(v91_row), ulong(P0.n));
    uint v93_lane = I.lane;
    long v94_mx = long(long(0L));
    long v95_ss = long(long(0L));
    uint v96_i = v93_lane;
    while (true) {
        if (!((v96_i < P0.n))) break;
        v94_mx = max(v94_mx, w_abs(b_X[w_add(v92_o, ulong(v96_i))]));
        v96_i = w_add(v96_i, uint(32));
    }
    const long t97 = w_sg_max(v94_mx);
    v94_mx = t97;
    const long t99 = f_bitlen(ulong(v94_mx), I);
    long v98_s = max(w_sub(t99, long(24L)), long(0L));
    v96_i = v93_lane;
    while (true) {
        if (!((v96_i < P0.n))) break;
        const long t101 = f_rshr(b_X[w_add(v92_o, ulong(v96_i))], v98_s, I);
        long v100_z = t101;
        v95_ss = w_add(v95_ss, w_mul(v100_z, v100_z));
        v96_i = w_add(v96_i, uint(32));
    }
    const long t102 = w_sg_sum(v95_ss);
    v95_ss = t102;
    const long t104 = f_eps2(v98_s, I);
    long v103_ms = w_add(w_quot(v95_ss, long(P0.n)), t104);
    const long t106 = f_isqrt64(w_shl(v103_ms, ulong(long(14L))), _ferr, I);
    long v105_r = t106;
    long v107_R = w_quot(w_shl(long(long(1L)), ulong(long(62L))), v105_r);
    const long t109 = f_bitlen(ulong(v107_R), I);
    long v108_tt = max(w_sub(t109, long(39L)), long(0L));
    long v110_Rt = w_shr(v107_R, ulong(v108_tt));
    long v111_mg = long(long(0L));
    v96_i = v93_lane;
    while (true) {
        if (!((v96_i < P0.n))) break;
        ulong v112_p = w_add(v92_o, ulong(v96_i));
        const long t114 = f_rshr(b_X[v112_p], v98_s, I);
        const long t115 = f_rshr(w_mul(t114, v110_Rt), w_sub(long(39L), v108_tt), I);
        long v113_xh = t115;
        const long t117 = f_rshr(w_mul(b_g[v96_i], b_DY[v112_p]), long(16L), I);
        long v116_gd = t117;
        v111_mg = max(v111_mg, w_abs(v116_gd));
        const long t118 = f_rshr(w_mul(b_DY[v112_p], v113_xh), long(16L), I);
        b_C[v112_p] = t118;
        v96_i = w_add(v96_i, uint(32));
    }
    const long t119 = w_sg_max(v111_mg);
    v111_mg = t119;
    const long t121 = f_bitlen(ulong(v111_mg), I);
    long v120_k = max(w_sub(t121, long(24L)), long(0L));
    long v122_c = long(long(0L));
    v96_i = v93_lane;
    while (true) {
        if (!((v96_i < P0.n))) break;
        ulong v123_p = w_add(v92_o, ulong(v96_i));
        const long t125 = f_rshr(b_X[v123_p], v98_s, I);
        const long t126 = f_rshr(w_mul(t125, v110_Rt), w_sub(long(39L), v108_tt), I);
        long v124_xh = t126;
        const long t128 = f_rshr(w_mul(b_g[v96_i], b_DY[v123_p]), long(16L), I);
        long v127_gd = t128;
        const long t129 = f_rshr(v127_gd, v120_k, I);
        v122_c = w_add(v122_c, w_mul(v124_xh, t129));
        v96_i = w_add(v96_i, uint(32));
    }
    const long t130 = w_sg_sum(v122_c);
    v122_c = t130;
    long v131_mu = long(long(0L));
    if ((v120_k <= long(16L))) {
        const long t132 = f_rdivs(v122_c, w_shl(long(P0.n), ulong(w_sub(long(16L), v120_k))), I);
        v131_mu = t132;
    } else {
        const long t133 = f_rdivs(v122_c, long(P0.n), I);
        v131_mu = long(w_mul(ulong(t133), w_shl(ulong(1UL), ulong(w_sub(v120_k, long(16L))))));
    }
    long v134_mu2 = long(long(0L));
    v96_i = v93_lane;
    while (true) {
        if (!((v96_i < P0.n))) break;
        ulong v135_p = w_add(v92_o, ulong(v96_i));
        const long t137 = f_rshr(b_X[v135_p], v98_s, I);
        const long t138 = f_rshr(w_mul(t137, v110_Rt), w_sub(long(39L), v108_tt), I);
        long v136_xh = t138;
        const long t140 = f_rshr(w_mul(b_g[v96_i], b_DY[v135_p]), long(16L), I);
        long v139_gd = t140;
        const long t141 = f_rshr(w_mul(v136_xh, v131_mu), long(16L), I);
        v134_mu2 = max(v134_mu2, w_abs(w_sub(v139_gd, t141)));
        v96_i = w_add(v96_i, uint(32));
    }
    const long t142 = w_sg_max(v134_mu2);
    v134_mu2 = t142;
    const long t144 = f_bitlen(ulong(v134_mu2), I);
    const long t145 = f_bitlen(ulong(v107_R), I);
    long v143_t2 = max(w_sub(w_add(t144, t145), long(62L)), long(0L));
    long v146_Rs = w_shr(v107_R, ulong(v143_t2));
    long v147_sh = w_sub(w_add(long(39L), v98_s), v143_t2);
    uint v148_ns = uint(0);
    v96_i = v93_lane;
    while (true) {
        if (!((v96_i < P0.n))) break;
        ulong v149_p = w_add(v92_o, ulong(v96_i));
        const long t151 = f_rshr(b_X[v149_p], v98_s, I);
        const long t152 = f_rshr(w_mul(t151, v110_Rt), w_sub(long(39L), v108_tt), I);
        long v150_xh = t152;
        const long t154 = f_rshr(w_mul(b_g[v96_i], b_DY[v149_p]), long(16L), I);
        long v153_gd = t154;
        const long t156 = f_rshr(w_mul(v150_xh, v131_mu), long(16L), I);
        const long t157 = f_rshr(w_mul(w_sub(v153_gd, t156), v146_Rs), v147_sh, I);
        long v155_v = t157;
        const uint t158 = f_satc_n(v155_v, I);
        v148_ns = w_add(v148_ns, t158);
        const long t159 = f_satc(v155_v, I);
        b_DX[v149_p] = t159;
        v96_i = w_add(v96_i, uint(32));
    }
    f_add_sat(b_st, v148_ns, I);
}

struct colsum_part_p0 {
    uint rows;
    uint n;
    uint chunks;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void colsum_part(device const long *b_C [[buffer(0)]],
        device long *b_P [[buffer(1)]],
        constant colsum_part_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v160_x = I.gid.x;
    uint v161_z = I.gid.y;
    if (bool(int((v160_x >= P0.n)) | int((v161_z >= P0.chunks)))) {
        return;
    }
    long v162_s = long(long(0L));
    const uint hi164 = min(P0.rows, w_add(w_mul(v161_z, uint(64)), uint(64)));
    for (uint i163 = w_mul(v161_z, uint(64)); i163 < hi164; i163 = i163 + uint(1)) {
        v162_s = w_add(v162_s, b_C[w_add(w_mul(ulong(i163), ulong(P0.n)), ulong(v160_x))]);
    }
    b_P[w_add(w_mul(ulong(v161_z), ulong(P0.n)), ulong(v160_x))] = v162_s;
}

struct colsum_p0 {
    uint rows;
    uint n;
    uint chunks;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void colsum(device const long *b_P [[buffer(0)]],
        device long *b_out [[buffer(1)]],
        constant colsum_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v165_i = I.gid.x;
    if ((v165_i >= P0.n)) {
        return;
    }
    long v166_s = long(long(0L));
    const uint hi168 = P0.chunks;
    for (uint i167 = uint(0); i167 < hi168; i167 = i167 + uint(1)) {
        v166_s = w_add(v166_s, b_P[w_add(w_mul(ulong(i167), ulong(P0.n)), ulong(v165_i))]);
    }
    b_out[v165_i] = v166_s;
}

struct dot_part_p0 {
    ulong n;
    ulong k;
    long shift;
    uint parts;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void dot_part(device const long *b_a [[buffer(0)]],
        device const long *b_b [[buffer(1)]],
        device long *b_P [[buffer(2)]],
        constant dot_part_p0 &P0 [[buffer(3)]],
        device atomic_uint *b_st [[buffer(4)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup ulong v169_lo[256];
    threadgroup long v170_hi[256];
    uint v171_t = I.lindex;
    uint v172_tg = I.tgid.x;
    ulong v173_sl = ulong(0UL);
    long v174_sh = long(long(0L));
    uint v175_bad = uint(0);
    long v176_L = w_shl(long(long(1L)), ulong(long(31L)));
    ulong v177_i = w_add(w_mul(ulong(v172_tg), 256UL), ulong(v171_t));
    while (true) {
        if (!((v177_i < P0.n))) break;
        long v178_x = b_a[v177_i];
        long v179_y = b_b[v177_i];
        if (bool(int((w_abs(v178_x) > v176_L)) | int((w_abs(v179_y) > v176_L)))) {
            v175_bad = uint(1);
        }
        const long t181 = f_rshr(w_mul(v178_x, v179_y), P0.shift, I);
        long v180_v = t181;
        ulong v182_l = w_add(v173_sl, ulong(v180_v));
        v174_sh = w_add(w_add(v174_sh, ((v180_v < long(0L)) ? long(-1L) : long(0L))), ((v182_l < v173_sl) ? long(1L) : long(0L)));
        v173_sl = v182_l;
        v177_i = w_add(v177_i, w_mul(ulong(P0.parts), 256UL));
    }
    f_add_flag(b_st, v175_bad, I);
    v169_lo[v171_t] = v173_sl;
    v170_hi[v171_t] = v174_sh;
    f_tg_sum128(v169_lo, v170_hi, v171_t, I);
    if ((v171_t == uint(0))) {
        b_P[w_mul(uint(2), v172_tg)] = long(v169_lo[uint(0)]);
        b_P[w_add(w_mul(uint(2), v172_tg), uint(1))] = v170_hi[uint(0)];
    }
}

struct dot_final_p0 {
    ulong n;
    ulong k;
    long shift;
    uint parts;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void dot_final(device const long *b_P [[buffer(0)]],
        device long *b_dst [[buffer(1)]],
        constant dot_final_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup ulong v183_lo[256];
    threadgroup long v184_hi[256];
    uint v185_t = I.lindex;
    ulong v186_sl = ulong(0UL);
    long v187_sh = long(long(0L));
    uint v188_z = v185_t;
    while (true) {
        if (!((v188_z < P0.parts))) break;
        ulong v189_l = w_add(v186_sl, ulong(b_P[w_mul(uint(2), v188_z)]));
        v187_sh = w_add(w_add(v187_sh, b_P[w_add(w_mul(uint(2), v188_z), uint(1))]), ((v189_l < v186_sl) ? long(1L) : long(0L)));
        v186_sl = v189_l;
        v188_z = w_add(v188_z, uint(256));
    }
    v183_lo[v185_t] = v186_sl;
    v184_hi[v185_t] = v187_sh;
    f_tg_sum128(v183_lo, v184_hi, v185_t, I);
    if ((v185_t == uint(0))) {
        long v190_M = w_shl(long(long(1L)), ulong(long(62L)));
        ulong v191_l = v183_lo[uint(0)];
        long v192_h = v184_hi[uint(0)];
        long v193_r = long(v191_l);
        if (bool(int((v192_h > long(0L))) | int(bool(int((v192_h == long(0L))) & int((v191_l > ulong(v190_M))))))) {
            v193_r = v190_M;
        } else {
            if (bool(int((v192_h < long(-1L))) | int(bool(int((v192_h == long(-1L))) & int((v191_l < ulong(w_sub(long(0L), v190_M)))))))) {
                v193_r = w_sub(long(0L), v190_M);
            }
        }
        b_dst[P0.k] = v193_r;
    }
}

struct tu_part_p0 {
    ulong n;
    ulong k;
    long shift;
    uint parts;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tu_part(device const long *b_G [[buffer(0)]],
        device ulong *b_P [[buffer(1)]],
        constant tu_part_p0 &P0 [[buffer(2)]],
        device atomic_uint *b_st [[buffer(3)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup ulong v194_lo[256];
    threadgroup long v195_hi[256];
    uint v196_t = I.lindex;
    uint v197_tg = I.tgid.x;
    ulong v198_sl = ulong(0UL);
    long v199_sh = long(long(0L));
    uint v200_bad = uint(0);
    ulong v201_i = w_add(w_mul(ulong(v197_tg), 256UL), ulong(v196_t));
    while (true) {
        if (!((v201_i < P0.n))) break;
        long v202_v = b_G[v201_i];
        if (bool(int((v202_v < long(-2147483648L))) | int((v202_v > long(2147483647L))))) {
            v200_bad = uint(1);
        }
        ulong v203_l = w_add(v198_sl, ulong(w_mul(v202_v, v202_v)));
        v199_sh = w_add(v199_sh, ((v203_l < v198_sl) ? long(1L) : long(0L)));
        v198_sl = v203_l;
        v201_i = w_add(v201_i, w_mul(ulong(P0.parts), 256UL));
    }
    f_add_flag(b_st, v200_bad, I);
    v194_lo[v196_t] = v198_sl;
    v195_hi[v196_t] = v199_sh;
    f_tg_sum128(v194_lo, v195_hi, v196_t, I);
    if ((v196_t == uint(0))) {
        b_P[w_mul(uint(2), v197_tg)] = v194_lo[uint(0)];
        b_P[w_add(w_mul(uint(2), v197_tg), uint(1))] = ulong(v195_hi[uint(0)]);
    }
}

struct tu_final_p0 {
    ulong n;
    ulong k;
    long shift;
    uint parts;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tu_final(device const ulong *b_P [[buffer(0)]],
        device uint *b_st [[buffer(1)]],
        constant tu_final_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup ulong v204_lo[256];
    threadgroup long v205_hi[256];
    uint v206_t = I.lindex;
    ulong v207_sl = ulong(0UL);
    long v208_sh = long(long(0L));
    uint v209_z = v206_t;
    while (true) {
        if (!((v209_z < P0.parts))) break;
        ulong v210_l = w_add(v207_sl, b_P[w_mul(uint(2), v209_z)]);
        v208_sh = w_add(w_add(v208_sh, long(b_P[w_add(w_mul(uint(2), v209_z), uint(1))])), ((v210_l < v207_sl) ? long(1L) : long(0L)));
        v207_sl = v210_l;
        v209_z = w_add(v209_z, uint(256));
    }
    v204_lo[v206_t] = v207_sl;
    v205_hi[v206_t] = v208_sh;
    f_tg_sum128(v204_lo, v205_hi, v206_t, I);
    if ((v206_t == uint(0))) {
        ulong v211_l = v204_lo[uint(0)];
        ulong v212_h = ulong(v205_hi[uint(0)]);
        b_st[uint(4)] = uint(v211_l);
        b_st[uint(5)] = uint(w_shr(v211_l, ulong(32UL)));
        b_st[uint(6)] = uint(v212_h);
        b_st[uint(7)] = uint(w_shr(v212_h, ulong(32UL)));
    }
}

struct tu_update_p0 {
    uint rows;
    uint cols;
    uint groups;
    uint ngroups;
    long K;
    long S;
    uint key;
    int decay;
    uint rowmajor;
    uint frac;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tu_update(device uchar *b_W [[buffer(0)]],
        device char *b_ACC [[buffer(1)]],
        device const long *b_G [[buffer(2)]],
        constant tu_update_p0 &P0 [[buffer(3)]],
        device atomic_uint *b_st [[buffer(4)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v213_flips = uint(0);
    uint v214_g = I.gid.x;
    uint v215_r = I.gid.y;
    int v216_fb = int(min(P0.frac, uint(5)));
    int v217_sh = w_sub(int(16), v216_fb);
    int v218_mask = w_sub(w_shl(int(int(1)), ulong(v217_sh)), int(1));
    int v219_hi = min(w_shl(int(int(4)), ulong(v216_fb)), int(127));
    int v220_lo = w_sub(int(0), w_shl(int(int(4)), ulong(v216_fb)));
    if (bool(int((v214_g < P0.ngroups)) & int((v215_r < P0.rows)))) {
        uint v221_rb = w_floordiv(v215_r, uint(64));
        uint v222_rr = w_floormod(v215_r, uint(64));
        ulong v223_wb = w_add(w_mul(w_add(w_mul(ulong(v221_rb), ulong(P0.groups)), ulong(v214_g)), 64UL), ulong(v222_rr));
        int v224_e = int(b_W[v223_wb]);
        const long hi226 = long(3L);
        _Pragma("unroll")
        for (long i225 = long(0L); i225 < hi226; i225 = i225 + long(1L)) {
            uint v227_c = w_add(w_mul(uint(3), v214_g), uint(i225));
            if ((v227_c >= P0.cols)) {
                break;
            }
            int v228_p3 = ((i225 == long(0L)) ? int(1) : ((i225 == long(1L)) ? int(3) : int(9)));
            ulong v229_ai = ((P0.rowmajor != uint(0)) ? w_add(w_mul(ulong(v215_r), ulong(P0.cols)), ulong(v227_c)) : w_add(w_mul(w_add(w_mul(ulong(v221_rb), ulong(P0.cols)), ulong(v227_c)), 64UL), ulong(v222_rr)));
            int v230_gv = int(b_G[w_add(w_mul(ulong(v215_r), ulong(P0.cols)), ulong(v227_c))]);
            const long t232 = f_sat32(w_shr(w_mul(long(v230_gv), P0.K), ulong(P0.S)), I);
            long v231_delta = t232;
            const long t234 = f_sat32(w_add(w_shr(long(w_mul(int(b_ACC[v229_ai]), P0.decay)), ulong(long(v216_fb))), v231_delta), I);
            int v233_uu = int(t234);
            int v235_t = ((v224_e < int(27)) ? w_sub(w_floormod(w_floordiv(v224_e, v228_p3), int(3)), int(1)) : int(0));
            int v236_d = w_sub(((v233_uu > int(131072)) ? int(1) : int(0)), ((v233_uu < int(-131072)) ? int(1) : int(0)));
            int v237_nt = min(max(w_sub(v235_t, v236_d), int(-1)), int(1));
            if ((v237_nt != v235_t)) {
                v224_e = w_add(v224_e, w_mul(w_sub(v237_nt, v235_t), v228_p3));
                v233_uu = int(0);
                v213_flips = w_add(v213_flips, uint(1));
            }
            const uint t239 = f_lowbias32(w_add(w_add(w_mul(v215_r, P0.cols), v227_c), P0.key), I);
            int v238_rnd = int(w_shr(t239, ulong(uint(w_add(int(16), v216_fb)))));
            int v240_lvl = w_add(w_shr(v233_uu, ulong(v217_sh)), w_shr(w_add((v233_uu & v218_mask), v238_rnd), ulong(v217_sh)));
            b_ACC[v229_ai] = char(min(max(v240_lvl, v220_lo), v219_hi));
        }
        b_W[v223_wb] = uchar(v224_e);
    }
    const uint t241 = simd_sum(v213_flips);
    v213_flips = t241;
    const bool t242 = simd_is_first();
    if (bool(int(t242) & int((v213_flips != uint(0))))) {
        atomic_fetch_add_explicit(&b_st[uint(2)], v213_flips, memory_order_relaxed);
    }
}
