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
    inline T w_floordiv(T a, T b) {                                                          \
        if (b == 0) return 0;                                                                \
        if (b == -1) return w_neg(a);                                                        \
        T q = a / b;                                                                         \
        return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;                            \
    }                                                                                        \
    inline T w_floormod(T a, T b) {                                                          \
        if (b == 0 || b == -1) return 0;                                                     \
        T r = a % b;                                                                         \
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
    inline U w_floormod(U a, U b) { return b ? a % b : U(0); }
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

inline long f_sdiv(long a_a, long a_b, thread const tern_ids &I) {
    long v1_q = w_floordiv(a_a, a_b);
    if (bool(int((w_floormod(a_a, a_b) != long(0L))) & int(((a_a < long(0L)) != (a_b < long(0L)))))) {
        v1_q = w_add(v1_q, long(1L));
    }
    return v1_q;
    return long(0L);
}

inline long f_sgn(long a_v, thread const tern_ids &I) {
    return ((a_v > long(0L)) ? long(1L) : ((a_v < long(0L)) ? long(-1L) : long(0L)));
    return long(0L);
}

inline long f_isqrt64(long a_a, thread const tern_ids &I) {
    if ((a_a <= long(0L))) {
        return long(0L);
    }
    const float t3 = precise::sqrt(float(a_a));
    float v2_f = t3;
    long v4_x = w_add(long((v2_f + (v2_f * as_type<float>(981467136u)))), long(2L));
    while (true) {
        if (!(true)) break;
        long v5_y = w_shr(w_add(v4_x, w_floordiv(a_a, v4_x)), ulong(long(1L)));
        if ((v5_y >= v4_x)) {
            return v4_x;
        }
        v4_x = v5_y;
    }
    return v4_x;
    return long(0L);
}

inline uint f_lowbias32(uint a_v, thread const tern_ids &I) {
    uint v6_x = (a_v ^ w_shr(a_v, ulong(uint(16))));
    v6_x = w_mul(v6_x, uint(2146121005));
    v6_x = (v6_x ^ w_shr(v6_x, ulong(uint(15))));
    v6_x = w_mul(v6_x, uint(2221713035));
    return (v6_x ^ w_shr(v6_x, ulong(uint(16))));
    return uint(0);
}

inline void f_add_sat(device atomic_uint *a_st, uint a_n, thread const tern_ids &I) {
    const uint t8 = simd_sum(a_n);
    uint v7_t = t8;
    const bool t9 = simd_is_first();
    if (bool(int(t9) & int((v7_t != uint(0))))) {
        atomic_fetch_add_explicit(&a_st[uint(1)], v7_t, memory_order_relaxed);
    }
}

inline void f_add_flag(device atomic_uint *a_st, uint a_f, thread const tern_ids &I) {
    const uint t11 = simd_or(a_f);
    uint v10_t = t11;
    const bool t12 = simd_is_first();
    if (bool(int(t12) & int((v10_t != uint(0))))) {
        atomic_fetch_or_explicit(&a_st[uint(0)], v10_t, memory_order_relaxed);
    }
}

inline void f_tg_sum128(threadgroup ulong *a_lo, threadgroup long *a_hi, uint a_t, thread const tern_ids &I) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v13_s = uint(128);
    while (true) {
        if (!((v13_s > uint(0)))) break;
        if ((a_t < v13_s)) {
            ulong v14_a = a_lo[a_t];
            ulong v15_l = w_add(v14_a, a_lo[w_add(a_t, v13_s)]);
            a_hi[a_t] = w_add(w_add(a_hi[a_t], a_hi[w_add(a_t, v13_s)]), ((v15_l < v14_a) ? long(1L) : long(0L)));
            a_lo[a_t] = v15_l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v13_s = w_shr(v13_s, ulong(uint(1)));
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
    uint v16_i = I.gid.x;
    uint v17_bad = uint(0);
    if ((ulong(v16_i) < P0.n)) {
        long v18_v = w_mul(b_src[v16_i], P0.mul);
        if (bool(int((v18_v < P0.lo)) | int((v18_v > P0.hi)))) {
            v17_bad = P0.bit;
        }
    }
    f_add_flag(b_st, v17_bad, I);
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
    uint v19_i = I.gid.x;
    uint v20_ns = uint(0);
    if ((ulong(v19_i) < P0.n)) {
        if ((P0.op == uint(0))) {
            const long t21 = f_sat32(w_add(b_a[v19_i], b_b[v19_i]), I);
            b_y[v19_i] = t21;
        } else {
            if ((P0.op == uint(1))) {
                long v22_v = w_add(b_a[v19_i], b_b[v19_i]);
                const uint t23 = f_satc_n(v22_v, I);
                v20_ns = t23;
                const long t24 = f_satc(v22_v, I);
                b_y[v19_i] = t24;
            } else {
                if ((P0.op == uint(2))) {
                    const long t25 = f_rshr(w_mul(b_a[v19_i], b_b[v19_i]), P0.s1, I);
                    const long t26 = f_sat32(t25, I);
                    b_y[v19_i] = t26;
                } else {
                    if ((P0.op == uint(3))) {
                        const long t27 = f_sat16(b_a[v19_i], I);
                        b_y[v19_i] = b_c[w_add(t27, long(32768L))];
                    } else {
                        if ((P0.op == uint(4))) {
                            const long t29 = f_sat16(b_a[v19_i], I);
                            const long t30 = f_rshr(w_mul(b_c[w_add(t29, long(32768L))], b_b[v19_i]), long(14L), I);
                            long v28_v = t30;
                            const uint t31 = f_satc_n(v28_v, I);
                            v20_ns = t31;
                            const long t32 = f_satc(v28_v, I);
                            b_y[v19_i] = t32;
                        } else {
                            if ((P0.op == uint(5))) {
                                long v33_dy = b_c[v19_i];
                                const long t35 = f_rshr(w_mul(v33_dy, b_b[v19_i]), P0.s2, I);
                                long v34_u = t35;
                                const long t37 = f_rshr(w_mul(v33_dy, b_a[v19_i]), P0.s1, I);
                                long v36_w = t37;
                                const uint t38 = f_satc_n(v34_u, I);
                                const uint t39 = f_satc_n(v36_w, I);
                                v20_ns = w_add(t38, t39);
                                const long t40 = f_satc(v34_u, I);
                                b_y[v19_i] = t40;
                                const long t41 = f_satc(v36_w, I);
                                b_y2[v19_i] = t41;
                            } else {
                                if ((P0.op == uint(6))) {
                                    const long t43 = f_rshr(b_a[v19_i], P0.s1, I);
                                    long v42_v = t43;
                                    const uint t44 = f_satc_n(v42_v, I);
                                    v20_ns = t44;
                                    const long t45 = f_satc(v42_v, I);
                                    b_y[v19_i] = t45;
                                } else {
                                    const long t46 = f_rshr(b_a[v19_i], P0.s1, I);
                                    b_y[v19_i] = t46;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    f_add_sat(b_st, v20_ns, I);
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
    uint v47_i = I.gid.x;
    uint v48_ns = uint(0);
    if ((v47_i < P0.n)) {
        uint v49_row = w_floordiv(v47_i, P0.D);
        uint v50_k = w_floormod(w_floormod(v47_i, P0.D), P0.hd);
        uint v51_base = w_sub(v47_i, v50_k);
        ulong v52_tb = w_mul(w_mul(ulong(w_floormod(v49_row, P0.T)), ulong(P0.hh)), 2UL);
        if ((v50_k < w_mul(uint(2), P0.hh))) {
            uint v53_j = ((v50_k < P0.hh) ? v50_k : w_sub(v50_k, P0.hh));
            long v54_c = b_tab[w_add(v52_tb, ulong(w_mul(uint(2), v53_j)))];
            long v55_s = b_tab[w_add(v52_tb, ulong(w_add(w_mul(uint(2), v53_j), uint(1))))];
            long v56_x1 = b_x[w_add(v51_base, v53_j)];
            long v57_x2 = b_x[w_add(w_add(v51_base, v53_j), P0.hh)];
            if ((P0.bwd == uint(0))) {
                const long t58 = f_rshr(((v50_k < P0.hh) ? w_sub(w_mul(v56_x1, v54_c), w_mul(v57_x2, v55_s)) : w_add(w_mul(v56_x1, v55_s), w_mul(v57_x2, v54_c))), long(14L), I);
                const long t59 = f_sat16(t58, I);
                b_y[v47_i] = t59;
            } else {
                const long t61 = f_rshr(((v50_k < P0.hh) ? w_add(w_mul(v56_x1, v54_c), w_mul(v57_x2, v55_s)) : w_sub(w_mul(v57_x2, v54_c), w_mul(v56_x1, v55_s))), long(14L), I);
                long v60_v = t61;
                const uint t62 = f_satc_n(v60_v, I);
                v48_ns = t62;
                const long t63 = f_satc(v60_v, I);
                b_y[v47_i] = t63;
            }
        } else {
            b_y[v47_i] = b_x[v47_i];
        }
    }
    f_add_sat(b_st, v48_ns, I);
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v64_row = w_floordiv(I.gid.x, uint(32));
    if ((v64_row >= P0.rows)) {
        return;
    }
    ulong v65_o = w_mul(ulong(v64_row), ulong(P0.n));
    uint v66_lane = I.lane;
    long v67_m = long(long(0L));
    long v68_mx = long(long(0L));
    uint v69_i = v66_lane;
    while (true) {
        if (!((v69_i < P0.n))) break;
        long v70_xi = b_X[w_add(v65_o, ulong(v69_i))];
        const long t72 = f_rshr(w_mul(v70_xi, b_g[v69_i]), long(16L), I);
        const long t73 = f_sat32(t72, I);
        long v71_v = t73;
        v67_m = max(v67_m, w_abs(v71_v));
        v68_mx = max(v68_mx, w_abs(v70_xi));
        v69_i = w_add(v69_i, uint(32));
    }
    const long t74 = w_sg_max(v67_m);
    v67_m = t74;
    const long t75 = w_sg_max(v68_mx);
    v68_mx = t75;
    const long t77 = f_bitlen(ulong(v68_mx), I);
    long v76_s = max(w_sub(t77, long(24L)), long(0L));
    long v78_ss = long(long(0L));
    v69_i = v66_lane;
    while (true) {
        if (!((v69_i < P0.n))) break;
        const long t80 = f_rshr(b_X[w_add(v65_o, ulong(v69_i))], v76_s, I);
        long v79_z = t80;
        v78_ss = w_add(v78_ss, w_mul(v79_z, v79_z));
        v69_i = w_add(v69_i, uint(32));
    }
    const long t81 = w_sg_sum(v78_ss);
    v78_ss = t81;
    const long t83 = f_sdiv(v78_ss, long(P0.n), I);
    const long t84 = f_eps2(v76_s, I);
    long v82_ms = w_add(t83, t84);
    const long t86 = f_isqrt64(w_shl(v82_ms, ulong(long(14L))), I);
    long v85_rms = w_shl(t86, ulong(v76_s));
    if ((v66_lane == uint(0))) {
        b_RMS[v64_row] = v85_rms;
        const long t87 = f_sdiv(w_shl(v67_m, ulong(long(31L))), w_mul(long(127L), v85_rms), I);
        b_A[v64_row] = ((v67_m != long(0L)) ? t87 : long(0L));
    }
    const long t89 = f_sdiv(w_shl(long(long(127L)), ulong(long(32L))), v67_m, I);
    long v88_R = ((v67_m != long(0L)) ? t89 : long(0L));
    v69_i = v66_lane;
    while (true) {
        if (!((v69_i < P0.n))) break;
        const long t91 = f_rshr(w_mul(b_X[w_add(v65_o, ulong(v69_i))], b_g[v69_i]), long(16L), I);
        const long t92 = f_sat32(t91, I);
        long v90_v = t92;
        long v93_a = w_shr(w_add(w_mul(w_abs(v90_v), v88_R), w_shl(long(long(1L)), ulong(long(31L)))), ulong(long(32L)));
        b_Q[w_add(v65_o, ulong(v69_i))] = ((v67_m != long(0L)) ? ((v90_v < long(0L)) ? w_sub(long(0L), v93_a) : v93_a) : long(0L));
        v69_i = w_add(v69_i, uint(32));
    }
}

inline long f_rdivs(long a_a, long a_b, thread const tern_ids &I) {
    const long t94 = f_sgn(a_a, I);
    const long t95 = f_sdiv(w_add(w_abs(a_a), w_shr(a_b, ulong(long(1L)))), a_b, I);
    return w_mul(t94, t95);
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v96_row = w_floordiv(I.gid.x, uint(32));
    if ((v96_row >= P0.rows)) {
        return;
    }
    ulong v97_o = w_mul(ulong(v96_row), ulong(P0.n));
    uint v98_lane = I.lane;
    long v99_mx = long(long(0L));
    long v100_ss = long(long(0L));
    uint v101_i = v98_lane;
    while (true) {
        if (!((v101_i < P0.n))) break;
        v99_mx = max(v99_mx, w_abs(b_X[w_add(v97_o, ulong(v101_i))]));
        v101_i = w_add(v101_i, uint(32));
    }
    const long t102 = w_sg_max(v99_mx);
    v99_mx = t102;
    const long t104 = f_bitlen(ulong(v99_mx), I);
    long v103_s = max(w_sub(t104, long(24L)), long(0L));
    v101_i = v98_lane;
    while (true) {
        if (!((v101_i < P0.n))) break;
        const long t106 = f_rshr(b_X[w_add(v97_o, ulong(v101_i))], v103_s, I);
        long v105_z = t106;
        v100_ss = w_add(v100_ss, w_mul(v105_z, v105_z));
        v101_i = w_add(v101_i, uint(32));
    }
    const long t107 = w_sg_sum(v100_ss);
    v100_ss = t107;
    const long t109 = f_sdiv(v100_ss, long(P0.n), I);
    const long t110 = f_eps2(v103_s, I);
    long v108_ms = w_add(t109, t110);
    const long t112 = f_isqrt64(w_shl(v108_ms, ulong(long(14L))), I);
    long v111_r = t112;
    const long t114 = f_sdiv(w_shl(long(long(1L)), ulong(long(62L))), v111_r, I);
    long v113_R = t114;
    const long t116 = f_bitlen(ulong(v113_R), I);
    long v115_tt = max(w_sub(t116, long(39L)), long(0L));
    long v117_Rt = w_shr(v113_R, ulong(v115_tt));
    long v118_mg = long(long(0L));
    v101_i = v98_lane;
    while (true) {
        if (!((v101_i < P0.n))) break;
        ulong v119_p = w_add(v97_o, ulong(v101_i));
        const long t121 = f_rshr(b_X[v119_p], v103_s, I);
        const long t122 = f_rshr(w_mul(t121, v117_Rt), w_sub(long(39L), v115_tt), I);
        long v120_xh = t122;
        const long t124 = f_rshr(w_mul(b_g[v101_i], b_DY[v119_p]), long(16L), I);
        long v123_gd = t124;
        v118_mg = max(v118_mg, w_abs(v123_gd));
        const long t125 = f_rshr(w_mul(b_DY[v119_p], v120_xh), long(16L), I);
        b_C[v119_p] = t125;
        v101_i = w_add(v101_i, uint(32));
    }
    const long t126 = w_sg_max(v118_mg);
    v118_mg = t126;
    const long t128 = f_bitlen(ulong(v118_mg), I);
    long v127_k = max(w_sub(t128, long(24L)), long(0L));
    long v129_c = long(long(0L));
    v101_i = v98_lane;
    while (true) {
        if (!((v101_i < P0.n))) break;
        ulong v130_p = w_add(v97_o, ulong(v101_i));
        const long t132 = f_rshr(b_X[v130_p], v103_s, I);
        const long t133 = f_rshr(w_mul(t132, v117_Rt), w_sub(long(39L), v115_tt), I);
        long v131_xh = t133;
        const long t135 = f_rshr(w_mul(b_g[v101_i], b_DY[v130_p]), long(16L), I);
        long v134_gd = t135;
        const long t136 = f_rshr(v134_gd, v127_k, I);
        v129_c = w_add(v129_c, w_mul(v131_xh, t136));
        v101_i = w_add(v101_i, uint(32));
    }
    const long t137 = w_sg_sum(v129_c);
    v129_c = t137;
    long v138_mu = long(long(0L));
    if ((v127_k <= long(16L))) {
        const long t139 = f_rdivs(v129_c, w_shl(long(P0.n), ulong(w_sub(long(16L), v127_k))), I);
        v138_mu = t139;
    } else {
        const long t140 = f_rdivs(v129_c, long(P0.n), I);
        v138_mu = long(w_mul(ulong(t140), w_shl(ulong(1UL), ulong(w_sub(v127_k, long(16L))))));
    }
    long v141_mu2 = long(long(0L));
    v101_i = v98_lane;
    while (true) {
        if (!((v101_i < P0.n))) break;
        ulong v142_p = w_add(v97_o, ulong(v101_i));
        const long t144 = f_rshr(b_X[v142_p], v103_s, I);
        const long t145 = f_rshr(w_mul(t144, v117_Rt), w_sub(long(39L), v115_tt), I);
        long v143_xh = t145;
        const long t147 = f_rshr(w_mul(b_g[v101_i], b_DY[v142_p]), long(16L), I);
        long v146_gd = t147;
        const long t148 = f_rshr(w_mul(v143_xh, v138_mu), long(16L), I);
        v141_mu2 = max(v141_mu2, w_abs(w_sub(v146_gd, t148)));
        v101_i = w_add(v101_i, uint(32));
    }
    const long t149 = w_sg_max(v141_mu2);
    v141_mu2 = t149;
    const long t151 = f_bitlen(ulong(v141_mu2), I);
    const long t152 = f_bitlen(ulong(v113_R), I);
    long v150_t2 = max(w_sub(w_add(t151, t152), long(62L)), long(0L));
    long v153_Rs = w_shr(v113_R, ulong(v150_t2));
    long v154_sh = w_sub(w_add(long(39L), v103_s), v150_t2);
    uint v155_ns = uint(0);
    v101_i = v98_lane;
    while (true) {
        if (!((v101_i < P0.n))) break;
        ulong v156_p = w_add(v97_o, ulong(v101_i));
        const long t158 = f_rshr(b_X[v156_p], v103_s, I);
        const long t159 = f_rshr(w_mul(t158, v117_Rt), w_sub(long(39L), v115_tt), I);
        long v157_xh = t159;
        const long t161 = f_rshr(w_mul(b_g[v101_i], b_DY[v156_p]), long(16L), I);
        long v160_gd = t161;
        const long t163 = f_rshr(w_mul(v157_xh, v138_mu), long(16L), I);
        const long t164 = f_rshr(w_mul(w_sub(v160_gd, t163), v153_Rs), v154_sh, I);
        long v162_v = t164;
        const uint t165 = f_satc_n(v162_v, I);
        v155_ns = w_add(v155_ns, t165);
        const long t166 = f_satc(v162_v, I);
        b_DX[v156_p] = t166;
        v101_i = w_add(v101_i, uint(32));
    }
    f_add_sat(b_st, v155_ns, I);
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
    uint v167_x = I.gid.x;
    uint v168_z = I.gid.y;
    if (bool(int((v167_x >= P0.n)) | int((v168_z >= P0.chunks)))) {
        return;
    }
    long v169_s = long(long(0L));
    const uint hi171 = min(P0.rows, w_add(w_mul(v168_z, uint(64)), uint(64)));
    for (uint i170 = w_mul(v168_z, uint(64)); i170 < hi171; i170 = i170 + uint(1)) {
        v169_s = w_add(v169_s, b_C[w_add(w_mul(ulong(i170), ulong(P0.n)), ulong(v167_x))]);
    }
    b_P[w_add(w_mul(ulong(v168_z), ulong(P0.n)), ulong(v167_x))] = v169_s;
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
    uint v172_i = I.gid.x;
    if ((v172_i >= P0.n)) {
        return;
    }
    long v173_s = long(long(0L));
    const uint hi175 = P0.chunks;
    for (uint i174 = uint(0); i174 < hi175; i174 = i174 + uint(1)) {
        v173_s = w_add(v173_s, b_P[w_add(w_mul(ulong(i174), ulong(P0.n)), ulong(v172_i))]);
    }
    b_out[v172_i] = v173_s;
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
    threadgroup ulong v176_lo[256];
    threadgroup long v177_hi[256];
    uint v178_t = I.lindex;
    uint v179_tg = I.tgid.x;
    ulong v180_sl = ulong(0UL);
    long v181_sh = long(long(0L));
    uint v182_bad = uint(0);
    long v183_L = w_shl(long(long(1L)), ulong(long(31L)));
    ulong v184_i = w_add(w_mul(ulong(v179_tg), 256UL), ulong(v178_t));
    while (true) {
        if (!((v184_i < P0.n))) break;
        long v185_x = b_a[v184_i];
        long v186_y = b_b[v184_i];
        if (bool(int((w_abs(v185_x) > v183_L)) | int((w_abs(v186_y) > v183_L)))) {
            v182_bad = uint(1);
        }
        const long t188 = f_rshr(w_mul(v185_x, v186_y), P0.shift, I);
        long v187_v = t188;
        ulong v189_l = w_add(v180_sl, ulong(v187_v));
        v181_sh = w_add(w_add(v181_sh, ((v187_v < long(0L)) ? long(-1L) : long(0L))), ((v189_l < v180_sl) ? long(1L) : long(0L)));
        v180_sl = v189_l;
        v184_i = w_add(v184_i, w_mul(ulong(P0.parts), 256UL));
    }
    f_add_flag(b_st, v182_bad, I);
    v176_lo[v178_t] = v180_sl;
    v177_hi[v178_t] = v181_sh;
    f_tg_sum128(v176_lo, v177_hi, v178_t, I);
    if ((v178_t == uint(0))) {
        b_P[w_mul(uint(2), v179_tg)] = long(v176_lo[uint(0)]);
        b_P[w_add(w_mul(uint(2), v179_tg), uint(1))] = v177_hi[uint(0)];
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
    threadgroup ulong v190_lo[256];
    threadgroup long v191_hi[256];
    uint v192_t = I.lindex;
    ulong v193_sl = ulong(0UL);
    long v194_sh = long(long(0L));
    uint v195_z = v192_t;
    while (true) {
        if (!((v195_z < P0.parts))) break;
        ulong v196_l = w_add(v193_sl, ulong(b_P[w_mul(uint(2), v195_z)]));
        v194_sh = w_add(w_add(v194_sh, b_P[w_add(w_mul(uint(2), v195_z), uint(1))]), ((v196_l < v193_sl) ? long(1L) : long(0L)));
        v193_sl = v196_l;
        v195_z = w_add(v195_z, uint(256));
    }
    v190_lo[v192_t] = v193_sl;
    v191_hi[v192_t] = v194_sh;
    f_tg_sum128(v190_lo, v191_hi, v192_t, I);
    if ((v192_t == uint(0))) {
        long v197_M = w_shl(long(long(1L)), ulong(long(62L)));
        ulong v198_l = v190_lo[uint(0)];
        long v199_h = v191_hi[uint(0)];
        long v200_r = long(v198_l);
        if (bool(int((v199_h > long(0L))) | int(bool(int((v199_h == long(0L))) & int((v198_l > ulong(v197_M))))))) {
            v200_r = v197_M;
        } else {
            if (bool(int((v199_h < long(-1L))) | int(bool(int((v199_h == long(-1L))) & int((v198_l < ulong(w_sub(long(0L), v197_M)))))))) {
                v200_r = w_sub(long(0L), v197_M);
            }
        }
        b_dst[P0.k] = v200_r;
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
    threadgroup ulong v201_lo[256];
    threadgroup long v202_hi[256];
    uint v203_t = I.lindex;
    uint v204_tg = I.tgid.x;
    ulong v205_sl = ulong(0UL);
    long v206_sh = long(long(0L));
    uint v207_bad = uint(0);
    ulong v208_i = w_add(w_mul(ulong(v204_tg), 256UL), ulong(v203_t));
    while (true) {
        if (!((v208_i < P0.n))) break;
        long v209_v = b_G[v208_i];
        if (bool(int((v209_v < long(-2147483648L))) | int((v209_v > long(2147483647L))))) {
            v207_bad = uint(1);
        }
        ulong v210_l = w_add(v205_sl, ulong(w_mul(v209_v, v209_v)));
        v206_sh = w_add(v206_sh, ((v210_l < v205_sl) ? long(1L) : long(0L)));
        v205_sl = v210_l;
        v208_i = w_add(v208_i, w_mul(ulong(P0.parts), 256UL));
    }
    f_add_flag(b_st, v207_bad, I);
    v201_lo[v203_t] = v205_sl;
    v202_hi[v203_t] = v206_sh;
    f_tg_sum128(v201_lo, v202_hi, v203_t, I);
    if ((v203_t == uint(0))) {
        b_P[w_mul(uint(2), v204_tg)] = v201_lo[uint(0)];
        b_P[w_add(w_mul(uint(2), v204_tg), uint(1))] = ulong(v202_hi[uint(0)]);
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
    threadgroup ulong v211_lo[256];
    threadgroup long v212_hi[256];
    uint v213_t = I.lindex;
    ulong v214_sl = ulong(0UL);
    long v215_sh = long(long(0L));
    uint v216_z = v213_t;
    while (true) {
        if (!((v216_z < P0.parts))) break;
        ulong v217_l = w_add(v214_sl, b_P[w_mul(uint(2), v216_z)]);
        v215_sh = w_add(w_add(v215_sh, long(b_P[w_add(w_mul(uint(2), v216_z), uint(1))])), ((v217_l < v214_sl) ? long(1L) : long(0L)));
        v214_sl = v217_l;
        v216_z = w_add(v216_z, uint(256));
    }
    v211_lo[v213_t] = v214_sl;
    v212_hi[v213_t] = v215_sh;
    f_tg_sum128(v211_lo, v212_hi, v213_t, I);
    if ((v213_t == uint(0))) {
        ulong v218_l = v211_lo[uint(0)];
        ulong v219_h = ulong(v212_hi[uint(0)]);
        b_st[uint(4)] = uint(v218_l);
        b_st[uint(5)] = uint(w_shr(v218_l, ulong(32UL)));
        b_st[uint(6)] = uint(v219_h);
        b_st[uint(7)] = uint(w_shr(v219_h, ulong(32UL)));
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
    uint v220_flips = uint(0);
    uint v221_g = I.gid.x;
    uint v222_r = I.gid.y;
    if (bool(int((v221_g < P0.ngroups)) & int((v222_r < P0.rows)))) {
        uint v223_rb = w_floordiv(v222_r, uint(64));
        uint v224_rr = w_floormod(v222_r, uint(64));
        ulong v225_wb = w_add(w_mul(w_add(w_mul(ulong(v223_rb), ulong(P0.groups)), ulong(v221_g)), 64UL), ulong(v224_rr));
        int v226_e = int(b_W[v225_wb]);
        const long hi228 = long(3L);
        for (long i227 = long(0L); i227 < hi228; i227 = i227 + long(1L)) {
            uint v229_c = w_add(w_mul(uint(3), v221_g), uint(i227));
            if ((v229_c >= P0.cols)) {
                break;
            }
            int v230_p3 = ((i227 == long(0L)) ? int(1) : ((i227 == long(1L)) ? int(3) : int(9)));
            ulong v231_ai = w_add(w_mul(w_add(w_mul(ulong(v223_rb), ulong(P0.cols)), ulong(v229_c)), 64UL), ulong(v224_rr));
            int v232_gv = int(b_G[w_add(w_mul(ulong(v222_r), ulong(P0.cols)), ulong(v229_c))]);
            const long t234 = f_sat32(w_shr(w_mul(long(v232_gv), P0.K), ulong(P0.S)), I);
            long v233_delta = t234;
            const long t236 = f_sat32(w_add(long(w_mul(int(b_ACC[v231_ai]), P0.decay)), v233_delta), I);
            int v235_uu = int(t236);
            int v237_t = ((v226_e < int(27)) ? w_sub(w_floormod(w_floordiv(v226_e, v230_p3), int(3)), int(1)) : int(0));
            int v238_d = w_sub(((v235_uu > int(131072)) ? int(1) : int(0)), ((v235_uu < int(-131072)) ? int(1) : int(0)));
            int v239_nt = min(max(w_sub(v237_t, v238_d), int(-1)), int(1));
            if ((v239_nt != v237_t)) {
                v226_e = w_add(v226_e, w_mul(w_sub(v239_nt, v237_t), v230_p3));
                v235_uu = int(0);
                v220_flips = w_add(v220_flips, uint(1));
            }
            const uint t241 = f_lowbias32(w_add(w_add(w_mul(v222_r, P0.cols), v229_c), P0.key), I);
            int v240_rnd = int(w_shr(t241, ulong(uint(16))));
            int v242_lvl = w_add(w_shr(v235_uu, ulong(int(16))), w_shr(w_add((v235_uu & int(65535)), v240_rnd), ulong(int(16))));
            b_ACC[v231_ai] = char(min(max(v242_lvl, int(-4)), int(4)));
        }
        b_W[v225_wb] = uchar(v226_e);
    }
    const uint t243 = simd_sum(v220_flips);
    v220_flips = t243;
    const bool t244 = simd_is_first();
    if (bool(int(t244) & int((v220_flips != uint(0))))) {
        atomic_fetch_add_explicit(&b_st[uint(2)], v220_flips, memory_order_relaxed);
    }
}
