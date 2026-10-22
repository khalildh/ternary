// Generated from tern/gpu/iattn.tern by `uv run python -m tern.gpuk_msl tern/gpu/iattn.tern` (tern/gpuk_msl.py). Do not edit.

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

inline long f_rshr_u(long a_v, uint a_s, thread const tern_ids &I) {
    if ((a_s > uint(0))) {
        return w_shr(w_add(a_v, w_shl(long(long(1L)), ulong(w_sub(a_s, uint(1))))), ulong(a_s));
    }
    return a_v;
    return long(0L);
}

inline long f_iexp(long a_d, device atomic_uint *_ferr, thread const tern_ids &I) {
    if ((a_d > long(0L))) {
        atomic_fetch_or_explicit(&_ferr[0], 2147483648u, memory_order_relaxed);
        atomic_fetch_max_explicit(&_ferr[3], uint(11), memory_order_relaxed);
    }
    if ((w_sub(long(0L), a_d) >= long(1862466L))) {
        return long(0L);
    }
    uint v1_nd = uint(w_sub(long(0L), a_d));
    uint v2_z = w_floordiv(v1_nd, uint(45426));
    long v3_r = w_add(a_d, w_mul(long(v2_z), long(45426L)));
    long v4_y = long(long(127494503L));
    const long t5 = f_rshr_u(w_mul(v4_y, v3_r), uint(16), I);
    v4_y = w_add(t5, long(515997870L));
    const long t6 = f_rshr_u(w_mul(v4_y, v3_r), uint(16), I);
    v4_y = w_add(t6, long(1070942615L));
    const long t7 = f_rshr_u(w_mul(v4_y, v3_r), uint(16), I);
    v4_y = w_add(t7, long(1073682383L));
    const long t8 = f_rshr_u(v4_y, v2_z, I);
    return t8;
    return long(0L);
}

inline long f_divp(long a_num, long a_S, device atomic_uint *_ferr, thread const tern_ids &I) {
    if ((a_S <= long(0L))) {
        atomic_fetch_or_explicit(&_ferr[0], 2147483648u, memory_order_relaxed);
        atomic_fetch_max_explicit(&_ferr[3], uint(12), memory_order_relaxed);
        return long(0L);
    }
    long v9_q = w_f2i((w_i2f(a_num) / w_i2f(a_S)));
    long v10_r = w_sub(a_num, w_mul(v9_q, a_S));
    while (true) {
        if (!((v10_r < long(0L)))) break;
        v9_q = w_sub(v9_q, long(1L));
        v10_r = w_add(v10_r, a_S);
    }
    while (true) {
        if (!((v10_r >= a_S))) break;
        v9_q = w_add(v9_q, long(1L));
        v10_r = w_sub(v10_r, a_S);
    }
    return v9_q;
    return long(0L);
}

inline long f_prob(long a_s, long a_m, long a_S, device atomic_uint *_ferr, thread const tern_ids &I) {
    const long t11 = f_iexp(w_sub(a_s, a_m), _ferr, I);
    const long t12 = f_divp(w_add(w_shl(t11, ulong(long(15L))), w_shr(a_S, ulong(long(1L)))), a_S, _ferr, I);
    return t12;
    return long(0L);
}

inline long f_sat32(long a_v, thread const tern_ids &I) {
    return min(max(a_v, long(-2147483647L)), long(2147483647L));
    return long(0L);
}

inline uint f_sat32n(long a_v, thread const tern_ids &I) {
    return (bool(int((a_v > long(2147483647L))) | int((a_v < long(-2147483647L)))) ? uint(1) : uint(0));
    return uint(0);
}

inline bool f_fits32(long a_v, thread const tern_ids &I) {
    return bool(int((a_v >= long(-2147483648L))) & int((a_v <= long(2147483647L))));
    return false;
}

inline long f_wmul(int a_a, int a_b, thread const tern_ids &I) {
    return (w_shl(long(mulhi(a_a, a_b)), ulong(long(32L))) | long(uint(w_mul(a_a, a_b))));
    return long(0L);
}

inline void f_load16(threadgroup short *a_dst, device const long *a_src, uint a_r0, uint a_rows, uint a_P, uint a_T, uint a_D, uint a_hd, ulong a_base, uint a_h, device atomic_uint *a_bad, thread const tern_ids &I) {
    uint v13_e = I.lindex;
    while (true) {
        if (!((v13_e < w_mul(a_rows, a_hd)))) break;
        uint v14_i = w_floordiv(v13_e, a_hd);
        uint v15_d = w_sub(v13_e, w_mul(v14_i, a_hd));
        uint v16_t = w_add(a_r0, v14_i);
        long v17_v = long(long(0L));
        if ((v16_t < a_T)) {
            v17_v = a_src[w_add(w_mul(w_add(a_base, ulong(v16_t)), ulong(a_D)), ulong(w_add(w_mul(a_h, a_hd), v15_d)))];
            if (bool(int((v17_v < long(-32768L))) | int((v17_v > long(32767L))))) {
                atomic_store_explicit(&a_bad[uint(0)], uint(1), memory_order_relaxed);
            }
        }
        a_dst[w_add(w_mul(v14_i, a_P), v15_d)] = short(v17_v);
        v13_e = w_add(v13_e, uint(256));
    }
}

inline void f_load32(threadgroup int *a_dst, device const long *a_src, uint a_r0, uint a_rows, uint a_P, uint a_T, uint a_D, uint a_hd, ulong a_base, uint a_h, device atomic_uint *a_bad, thread const tern_ids &I) {
    uint v18_e = I.lindex;
    while (true) {
        if (!((v18_e < w_mul(a_rows, a_hd)))) break;
        uint v19_i = w_floordiv(v18_e, a_hd);
        uint v20_d = w_sub(v18_e, w_mul(v19_i, a_hd));
        uint v21_t = w_add(a_r0, v19_i);
        long v22_v = long(long(0L));
        if ((v21_t < a_T)) {
            v22_v = a_src[w_add(w_mul(w_add(a_base, ulong(v21_t)), ulong(a_D)), ulong(w_add(w_mul(a_h, a_hd), v20_d)))];
            const bool t23 = f_fits32(v22_v, I);
            if ((!t23)) {
                atomic_store_explicit(&a_bad[uint(0)], uint(1), memory_order_relaxed);
            }
        }
        a_dst[w_add(w_mul(v19_i, a_P), v20_d)] = int(v22_v);
        v18_e = w_add(v18_e, uint(256));
    }
}

inline long f_qk(threadgroup short *a_q, threadgroup short *a_k, uint a_i, uint a_j, uint a_P, uint a_hd, long a_isq, thread const tern_ids &I) {
    long v24_dot = long(long(0L));
    uint v25_d = uint(0);
    uint v26_a = w_mul(a_i, a_P);
    uint v27_b = w_mul(a_j, a_P);
    while (true) {
        if (!((w_add(v25_d, uint(1)) < a_hd))) break;
        int v28_s = int(w_add(uint(w_mul(int(a_q[w_add(v26_a, v25_d)]), int(a_k[w_add(v27_b, v25_d)]))), uint(w_mul(int(a_q[w_add(w_add(v26_a, v25_d), uint(1))]), int(a_k[w_add(w_add(v27_b, v25_d), uint(1))])))));
        v24_dot = w_add(v24_dot, ((v28_s < int(-2147418112)) ? w_add(long(v28_s), long(4294967296L)) : long(v28_s)));
        v25_d = w_add(v25_d, uint(2));
    }
    if ((v25_d < a_hd)) {
        v24_dot = w_add(v24_dot, long(w_mul(int(a_q[w_add(v26_a, v25_d)]), int(a_k[w_add(v27_b, v25_d)]))));
    }
    const long t29 = f_rshr_u(w_mul(v24_dot, a_isq), uint(21), I);
    return t29;
    return long(0L);
}

inline long f_dov(threadgroup int *a_o, threadgroup short *a_v, uint a_i, uint a_j, uint a_P32, uint a_P16, uint a_hd, thread const tern_ids &I) {
    long v30_dot = long(long(0L));
    const uint hi32 = a_hd;
    for (uint i31 = uint(uint(0)); i31 < hi32; i31 = i31 + uint(1)) {
        const long t33 = f_wmul(a_o[w_add(w_mul(a_i, a_P32), i31)], int(a_v[w_add(w_mul(a_j, a_P16), i31)]), I);
        v30_dot = w_add(v30_dot, t33);
    }
    return v30_dot;
    return long(0L);
}

inline void f_row_stats(device const long *a_K, threadgroup short *a_Qs, threadgroup short *a_Ks, threadgroup long *a_St, threadgroup long *a_mrow, threadgroup long *a_srow, uint a_q0, uint a_P, uint a_T, uint a_D, uint a_hd, long a_isq, ulong a_base, uint a_h, device atomic_uint *a_bad, device atomic_uint *_ferr, thread const tern_ids &I) {
    uint v34_tid = I.lindex;
    uint v35_i = w_floordiv(v34_tid, uint(16));
    uint v36_j = w_floormod(v34_tid, uint(16));
    uint v37_t = w_add(a_q0, v35_i);
    uint v38_last = min(w_add(a_q0, uint(16)), a_T);
    if ((v34_tid < uint(16))) {
        a_mrow[v34_tid] = w_shl(long(long(1L)), ulong(long(63L)));
        a_srow[v34_tid] = long(0L);
    }
    const uint hi40 = uint(2);
    _Pragma("unroll")
    for (uint i39 = uint(uint(0)); i39 < hi40; i39 = i39 + uint(1)) {
        uint v41_k0 = uint(0);
        while (true) {
            if (!((v41_k0 < v38_last))) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (bool(int((i39 == uint(0))) | int((a_q0 >= uint(16))))) {
                f_load16(a_Ks, a_K, v41_k0, uint(16), a_P, a_T, a_D, a_hd, a_base, a_h, a_bad, I);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool v42_ok = bool(int((v37_t < a_T)) & int((w_add(v41_k0, v36_j) <= v37_t)));
            long v43_v = ((i39 == uint(0)) ? w_shl(long(long(1L)), ulong(long(63L))) : long(0L));
            if (v42_ok) {
                const long t45 = f_qk(a_Qs, a_Ks, v35_i, v36_j, a_P, a_hd, a_isq, I);
                long v44_s = t45;
                if ((i39 == uint(0))) {
                    v43_v = v44_s;
                } else {
                    const long t46 = f_iexp(w_sub(v44_s, a_mrow[v35_i]), _ferr, I);
                    v43_v = t46;
                }
            }
            a_St[v34_tid] = v43_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((v34_tid < uint(16))) {
                long v47_a = ((i39 == uint(0)) ? a_mrow[v34_tid] : a_srow[v34_tid]);
                const uint hi49 = uint(16);
                _Pragma("unroll")
                for (uint i48 = uint(uint(0)); i48 < hi49; i48 = i48 + uint(1)) {
                    if ((i39 == uint(0))) {
                        v47_a = max(v47_a, a_St[w_add(w_mul(v34_tid, uint(16)), i48)]);
                    } else {
                        v47_a = w_add(v47_a, a_St[w_add(w_mul(v34_tid, uint(16)), i48)]);
                    }
                }
                if ((i39 == uint(0))) {
                    a_mrow[v34_tid] = v47_a;
                } else {
                    a_srow[v34_tid] = v47_a;
                }
            }
            v41_k0 = w_add(v41_k0, uint(16));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void f_fwd(device const long *a_Q, device const long *a_K, device const long *a_V, device long *a_out, device long *a_mx, device long *a_sum, device atomic_uint *a_bad, uint a_T, uint a_D, uint a_H, uint a_hd, long a_isq, threadgroup short *a_Qs, threadgroup short *a_Ks, threadgroup short *a_Vs, threadgroup long *a_St, threadgroup long *a_mrow, threadgroup long *a_srow, thread long *a_acc, uint a_P, uint a_NA, device atomic_uint *_ferr, thread const tern_ids &I) {
    uint v50_tid = I.lindex;
    uint v51_q0 = w_mul(I.tgid.x, uint(16));
    uint v52_h = I.tgid.y;
    uint v53_i = w_floordiv(v50_tid, uint(16));
    uint v54_j = w_floormod(v50_tid, uint(16));
    uint v55_t = w_add(v51_q0, v53_i);
    uint v56_last = min(w_add(v51_q0, uint(16)), a_T);
    ulong v57_base = w_mul(ulong(I.tgid.z), ulong(a_T));
    f_load16(a_Qs, a_Q, v51_q0, uint(16), a_P, a_T, a_D, a_hd, v57_base, v52_h, a_bad, I);
    f_row_stats(a_K, a_Qs, a_Ks, a_St, a_mrow, a_srow, v51_q0, a_P, a_T, a_D, a_hd, a_isq, v57_base, v52_h, a_bad, _ferr, I);
    if (bool(int((v50_tid < uint(16))) & int((w_add(v51_q0, v50_tid) < a_T)))) {
        ulong v58_o = w_add(w_mul(w_add(v57_base, ulong(w_add(v51_q0, v50_tid))), ulong(a_H)), ulong(v52_h));
        a_mx[v58_o] = a_mrow[v50_tid];
        a_sum[v58_o] = a_srow[v50_tid];
    }
    uint v59_k0 = uint(0);
    while (true) {
        if (!((v59_k0 < v56_last))) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_load16(a_Ks, a_K, v59_k0, uint(16), a_P, a_T, a_D, a_hd, v57_base, v52_h, a_bad, I);
        f_load16(a_Vs, a_V, v59_k0, uint(16), a_P, a_T, a_D, a_hd, v57_base, v52_h, a_bad, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long v60_pr = long(long(0L));
        if (bool(int((v55_t < a_T)) & int((w_add(v59_k0, v54_j) <= v55_t)))) {
            const long t61 = f_qk(a_Qs, a_Ks, v53_i, v54_j, a_P, a_hd, a_isq, I);
            const long t62 = f_prob(t61, a_mrow[v53_i], a_srow[v53_i], _ferr, I);
            v60_pr = t62;
        }
        a_St[v50_tid] = v60_pr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi64 = a_NA;
        for (uint i63 = uint(uint(0)); i63 < hi64; i63 = i63 + uint(1)) {
            uint v65_d = w_add(v54_j, w_mul(uint(16), i63));
            if ((v65_d < a_hd)) {
                const uint hi67 = uint(16);
                _Pragma("unroll")
                for (uint i66 = uint(uint(0)); i66 < hi67; i66 = i66 + uint(1)) {
                    a_acc[i63] = w_add(a_acc[i63], long(w_mul(int(a_St[w_add(w_mul(v53_i, uint(16)), i66)]), int(a_Vs[w_add(w_mul(i66, a_P), v65_d)]))));
                }
            }
        }
        v59_k0 = w_add(v59_k0, uint(16));
    }
    if ((v55_t < a_T)) {
        const uint hi69 = a_NA;
        for (uint i68 = uint(uint(0)); i68 < hi69; i68 = i68 + uint(1)) {
            uint v70_d = w_add(v54_j, w_mul(uint(16), i68));
            if ((v70_d < a_hd)) {
                const long t71 = f_rshr_u(a_acc[i68], uint(10), I);
                a_out[w_add(w_mul(w_add(v57_base, ulong(v55_t)), ulong(a_D)), ulong(w_add(w_mul(v52_h, a_hd), v70_d)))] = min(max(t71, long(-2147483648L)), long(2147483647L));
            }
        }
    }
}

inline void f_rows(device const long *a_Q, device const long *a_K, device const long *a_V, device const long *a_dO, device long *a_dQ, device long *a_stats, device atomic_uint *a_bad, uint a_T, uint a_D, uint a_H, uint a_hd, uint a_nt, long a_isq, device uint *a_sat, threadgroup short *a_Qs, threadgroup short *a_Ks, threadgroup short *a_Vs, threadgroup int *a_Os, threadgroup long *a_St, threadgroup long *a_mrow, threadgroup long *a_srow, threadgroup long *a_rdrow, threadgroup atomic_uint *a_nsat, threadgroup atomic_uint *a_wide, thread long *a_acc, uint a_P16, uint a_P32, uint a_NA, device atomic_uint *_ferr, thread const tern_ids &I) {
    uint v72_tid = I.lindex;
    uint v73_q0 = w_mul(I.tgid.x, uint(16));
    uint v74_h = I.tgid.y;
    uint v75_i = w_floordiv(v72_tid, uint(16));
    uint v76_j = w_floormod(v72_tid, uint(16));
    uint v77_t = w_add(v73_q0, v75_i);
    uint v78_last = min(w_add(v73_q0, uint(16)), a_T);
    ulong v79_base = w_mul(ulong(I.tgid.z), ulong(a_T));
    uint v80_n = uint(0);
    if ((v72_tid == uint(0))) {
        atomic_store_explicit(&a_nsat[uint(0)], uint(0), memory_order_relaxed);
    }
    f_load16(a_Qs, a_Q, v73_q0, uint(16), a_P16, a_T, a_D, a_hd, v79_base, v74_h, a_bad, I);
    f_load32(a_Os, a_dO, v73_q0, uint(16), a_P32, a_T, a_D, a_hd, v79_base, v74_h, a_bad, I);
    f_row_stats(a_K, a_Qs, a_Ks, a_St, a_mrow, a_srow, v73_q0, a_P16, a_T, a_D, a_hd, a_isq, v79_base, v74_h, a_bad, _ferr, I);
    if ((v72_tid < uint(16))) {
        a_rdrow[v72_tid] = long(0L);
    }
    uint v81_k0 = uint(0);
    while (true) {
        if (!((v81_k0 < v78_last))) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_load16(a_Ks, a_K, v81_k0, uint(16), a_P16, a_T, a_D, a_hd, v79_base, v74_h, a_bad, I);
        f_load16(a_Vs, a_V, v81_k0, uint(16), a_P16, a_T, a_D, a_hd, v79_base, v74_h, a_bad, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long v82_x = long(long(0L));
        if (bool(int((v77_t < a_T)) & int((w_add(v81_k0, v76_j) <= v77_t)))) {
            const long t84 = f_qk(a_Qs, a_Ks, v75_i, v76_j, a_P16, a_hd, a_isq, I);
            const long t85 = f_prob(t84, a_mrow[v75_i], a_srow[v75_i], _ferr, I);
            long v83_pr = t85;
            const long t87 = f_dov(a_Os, a_Vs, v75_i, v76_j, a_P32, a_P16, a_hd, I);
            const long t88 = f_rshr_u(t87, uint(11), I);
            long v86_dp = t88;
            const uint t89 = f_sat32n(v86_dp, I);
            v80_n = w_add(v80_n, t89);
            const long t90 = f_sat32(v86_dp, I);
            v82_x = w_mul(v83_pr, t90);
        }
        a_St[v72_tid] = v82_x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((v72_tid < uint(16))) {
            long v91_a = a_rdrow[v72_tid];
            const uint hi93 = uint(16);
            _Pragma("unroll")
            for (uint i92 = uint(uint(0)); i92 < hi93; i92 = i92 + uint(1)) {
                v91_a = w_add(v91_a, a_St[w_add(w_mul(v72_tid, uint(16)), i92)]);
            }
            a_rdrow[v72_tid] = v91_a;
        }
        v81_k0 = w_add(v81_k0, uint(16));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((v72_tid < uint(16))) {
        const long t95 = f_rshr_u(a_rdrow[v72_tid], uint(15), I);
        long v94_rd = t95;
        a_rdrow[v72_tid] = v94_rd;
        if ((w_add(v73_q0, v72_tid) < a_T)) {
            ulong v96_o = w_mul(w_add(w_mul(w_add(v79_base, ulong(w_add(v73_q0, v72_tid))), ulong(a_H)), ulong(v74_h)), 3UL);
            a_stats[v96_o] = a_mrow[v72_tid];
            a_stats[w_add(v96_o, 1UL)] = a_srow[v72_tid];
            a_stats[w_add(v96_o, 2UL)] = v94_rd;
        }
    }
    v81_k0 = uint(0);
    while (true) {
        if (!((v81_k0 < v78_last))) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_load16(a_Ks, a_K, v81_k0, uint(16), a_P16, a_T, a_D, a_hd, v79_base, v74_h, a_bad, I);
        f_load16(a_Vs, a_V, v81_k0, uint(16), a_P16, a_T, a_D, a_hd, v79_base, v74_h, a_bad, I);
        if ((v72_tid == uint(0))) {
            atomic_store_explicit(&a_wide[uint(0)], uint(0), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        long v97_ds = long(long(0L));
        if (bool(int((v77_t < a_T)) & int((w_add(v81_k0, v76_j) <= v77_t)))) {
            const long t99 = f_qk(a_Qs, a_Ks, v75_i, v76_j, a_P16, a_hd, a_isq, I);
            const long t100 = f_prob(t99, a_mrow[v75_i], a_srow[v75_i], _ferr, I);
            long v98_pr = t100;
            const long t102 = f_dov(a_Os, a_Vs, v75_i, v76_j, a_P32, a_P16, a_hd, I);
            const long t103 = f_rshr_u(t102, uint(11), I);
            const long t104 = f_sat32(t103, I);
            long v101_dp = t104;
            const long t105 = f_rshr_u(w_mul(v98_pr, w_sub(v101_dp, a_rdrow[v75_i])), uint(15), I);
            const long t106 = f_rshr_u(w_mul(t105, a_isq), uint(15), I);
            v97_ds = t106;
            const bool t107 = f_fits32(v97_ds, I);
            if ((!t107)) {
                atomic_store_explicit(&a_wide[uint(0)], uint(1), memory_order_relaxed);
            }
        }
        a_St[v72_tid] = v97_ds;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint t108 = atomic_load_explicit(&a_wide[uint(0)], memory_order_relaxed);
        if ((t108 != uint(0))) {
            const uint hi110 = a_NA;
            for (uint i109 = uint(uint(0)); i109 < hi110; i109 = i109 + uint(1)) {
                uint v111_d = w_add(v76_j, w_mul(uint(16), i109));
                if ((v111_d < a_hd)) {
                    const uint hi113 = uint(16);
                    _Pragma("unroll")
                    for (uint i112 = uint(uint(0)); i112 < hi113; i112 = i112 + uint(1)) {
                        a_acc[i109] = w_add(a_acc[i109], w_mul(a_St[w_add(w_mul(v75_i, uint(16)), i112)], long(a_Ks[w_add(w_mul(i112, a_P16), v111_d)])));
                    }
                }
            }
        } else {
            const uint hi115 = a_NA;
            for (uint i114 = uint(uint(0)); i114 < hi115; i114 = i114 + uint(1)) {
                uint v116_d = w_add(v76_j, w_mul(uint(16), i114));
                if ((v116_d < a_hd)) {
                    const uint hi118 = uint(16);
                    _Pragma("unroll")
                    for (uint i117 = uint(uint(0)); i117 < hi118; i117 = i117 + uint(1)) {
                        const long t119 = f_wmul(int(a_St[w_add(w_mul(v75_i, uint(16)), i117)]), int(a_Ks[w_add(w_mul(i117, a_P16), v116_d)]), I);
                        a_acc[i114] = w_add(a_acc[i114], t119);
                    }
                }
            }
        }
        v81_k0 = w_add(v81_k0, uint(16));
    }
    if ((v77_t < a_T)) {
        const uint hi121 = a_NA;
        for (uint i120 = uint(uint(0)); i120 < hi121; i120 = i120 + uint(1)) {
            uint v122_d = w_add(v76_j, w_mul(uint(16), i120));
            if ((v122_d < a_hd)) {
                const long t124 = f_rshr_u(a_acc[i120], uint(11), I);
                long v123_v = t124;
                const uint t125 = f_sat32n(v123_v, I);
                v80_n = w_add(v80_n, t125);
                const long t126 = f_sat32(v123_v, I);
                a_dQ[w_add(w_mul(w_add(v79_base, ulong(v77_t)), ulong(a_D)), ulong(w_add(w_mul(v74_h, a_hd), v122_d)))] = t126;
            }
        }
    }
    if ((v80_n != uint(0))) {
        atomic_fetch_add_explicit(&a_nsat[uint(0)], v80_n, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((v72_tid == uint(0))) {
        const uint t127 = atomic_load_explicit(&a_nsat[uint(0)], memory_order_relaxed);
        a_sat[w_add(w_mul(w_add(w_mul(I.tgid.z, a_H), v74_h), a_nt), I.tgid.x)] = t127;
    }
}

inline void f_cols(device const long *a_Q, device const long *a_K, device const long *a_V, device const long *a_dO, device long *a_dK, device long *a_dV, device const long *a_stats, uint a_T, uint a_D, uint a_H, uint a_hd, uint a_nt, long a_isq, device uint *a_sat, device atomic_uint *a_bad, threadgroup short *a_Qs, threadgroup short *a_Ks, threadgroup short *a_Vs, threadgroup int *a_Os, threadgroup long *a_Pt, threadgroup long *a_Dt, threadgroup long *a_mrow, threadgroup long *a_srow, threadgroup long *a_rdrow, threadgroup atomic_uint *a_nsat, threadgroup atomic_uint *a_wide, thread long *a_av, thread long *a_ak, uint a_P16, uint a_P32, uint a_NA, device atomic_uint *_ferr, thread const tern_ids &I) {
    uint v128_tid = I.lindex;
    uint v129_u0 = w_mul(I.tgid.x, uint(16));
    uint v130_h = I.tgid.y;
    uint v131_i = w_floordiv(v128_tid, uint(16));
    uint v132_j = w_floormod(v128_tid, uint(16));
    uint v133_u = w_add(v129_u0, v132_j);
    ulong v134_base = w_mul(ulong(I.tgid.z), ulong(a_T));
    uint v135_n = uint(0);
    if ((v128_tid == uint(0))) {
        atomic_store_explicit(&a_nsat[uint(0)], uint(0), memory_order_relaxed);
    }
    f_load16(a_Ks, a_K, v129_u0, uint(16), a_P16, a_T, a_D, a_hd, v134_base, v130_h, a_bad, I);
    f_load16(a_Vs, a_V, v129_u0, uint(16), a_P16, a_T, a_D, a_hd, v134_base, v130_h, a_bad, I);
    uint v136_q0 = v129_u0;
    while (true) {
        if (!((v136_q0 < a_T))) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_load16(a_Qs, a_Q, v136_q0, uint(16), a_P16, a_T, a_D, a_hd, v134_base, v130_h, a_bad, I);
        f_load32(a_Os, a_dO, v136_q0, uint(16), a_P32, a_T, a_D, a_hd, v134_base, v130_h, a_bad, I);
        if (bool(int((v128_tid < uint(16))) & int((w_add(v136_q0, v128_tid) < a_T)))) {
            ulong v137_o = w_mul(w_add(w_mul(w_add(v134_base, ulong(w_add(v136_q0, v128_tid))), ulong(a_H)), ulong(v130_h)), 3UL);
            a_mrow[v128_tid] = a_stats[v137_o];
            a_srow[v128_tid] = a_stats[w_add(v137_o, 1UL)];
            a_rdrow[v128_tid] = a_stats[w_add(v137_o, 2UL)];
        }
        if ((v128_tid == uint(0))) {
            atomic_store_explicit(&a_wide[uint(0)], uint(0), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint v138_t = w_add(v136_q0, v131_i);
        long v139_pr = long(long(0L));
        long v140_ds = long(long(0L));
        if (bool(int((v138_t < a_T)) & int((v133_u <= v138_t)))) {
            const long t141 = f_qk(a_Qs, a_Ks, v131_i, v132_j, a_P16, a_hd, a_isq, I);
            const long t142 = f_prob(t141, a_mrow[v131_i], a_srow[v131_i], _ferr, I);
            v139_pr = t142;
            const long t144 = f_dov(a_Os, a_Vs, v131_i, v132_j, a_P32, a_P16, a_hd, I);
            const long t145 = f_rshr_u(t144, uint(11), I);
            const long t146 = f_sat32(t145, I);
            long v143_dp = t146;
            const long t147 = f_rshr_u(w_mul(v139_pr, w_sub(v143_dp, a_rdrow[v131_i])), uint(15), I);
            const long t148 = f_rshr_u(w_mul(t147, a_isq), uint(15), I);
            v140_ds = t148;
            const bool t149 = f_fits32(v140_ds, I);
            if ((!t149)) {
                atomic_store_explicit(&a_wide[uint(0)], uint(1), memory_order_relaxed);
            }
        }
        a_Pt[v128_tid] = v139_pr;
        a_Dt[v128_tid] = v140_ds;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi151 = a_NA;
        for (uint i150 = uint(uint(0)); i150 < hi151; i150 = i150 + uint(1)) {
            uint v152_d = w_add(v132_j, w_mul(uint(16), i150));
            if ((v152_d < a_hd)) {
                const uint hi154 = uint(16);
                _Pragma("unroll")
                for (uint i153 = uint(uint(0)); i153 < hi154; i153 = i153 + uint(1)) {
                    const long t155 = f_wmul(int(a_Pt[w_add(w_mul(i153, uint(16)), v131_i)]), a_Os[w_add(w_mul(i153, a_P32), v152_d)], I);
                    a_av[i150] = w_add(a_av[i150], t155);
                }
            }
        }
        const uint t156 = atomic_load_explicit(&a_wide[uint(0)], memory_order_relaxed);
        if ((t156 != uint(0))) {
            const uint hi158 = a_NA;
            for (uint i157 = uint(uint(0)); i157 < hi158; i157 = i157 + uint(1)) {
                uint v159_d = w_add(v132_j, w_mul(uint(16), i157));
                if ((v159_d < a_hd)) {
                    const uint hi161 = uint(16);
                    _Pragma("unroll")
                    for (uint i160 = uint(uint(0)); i160 < hi161; i160 = i160 + uint(1)) {
                        a_ak[i157] = w_add(a_ak[i157], w_mul(a_Dt[w_add(w_mul(i160, uint(16)), v131_i)], long(a_Qs[w_add(w_mul(i160, a_P16), v159_d)])));
                    }
                }
            }
        } else {
            const uint hi163 = a_NA;
            for (uint i162 = uint(uint(0)); i162 < hi163; i162 = i162 + uint(1)) {
                uint v164_d = w_add(v132_j, w_mul(uint(16), i162));
                if ((v164_d < a_hd)) {
                    const uint hi166 = uint(16);
                    _Pragma("unroll")
                    for (uint i165 = uint(uint(0)); i165 < hi166; i165 = i165 + uint(1)) {
                        const long t167 = f_wmul(int(a_Dt[w_add(w_mul(i165, uint(16)), v131_i)]), int(a_Qs[w_add(w_mul(i165, a_P16), v164_d)]), I);
                        a_ak[i162] = w_add(a_ak[i162], t167);
                    }
                }
            }
        }
        v136_q0 = w_add(v136_q0, uint(16));
    }
    uint v168_uu = w_add(v129_u0, v131_i);
    if ((v168_uu < a_T)) {
        const uint hi170 = a_NA;
        for (uint i169 = uint(uint(0)); i169 < hi170; i169 = i169 + uint(1)) {
            uint v171_d = w_add(v132_j, w_mul(uint(16), i169));
            if ((v171_d < a_hd)) {
                ulong v172_o = w_add(w_mul(w_add(v134_base, ulong(v168_uu)), ulong(a_D)), ulong(w_add(w_mul(v130_h, a_hd), v171_d)));
                const long t174 = f_rshr_u(a_av[i169], uint(15), I);
                long v173_v1 = t174;
                const long t176 = f_rshr_u(a_ak[i169], uint(11), I);
                long v175_v2 = t176;
                const uint t177 = f_sat32n(v173_v1, I);
                const uint t178 = f_sat32n(v175_v2, I);
                v135_n = w_add(w_add(v135_n, t177), t178);
                const long t179 = f_sat32(v173_v1, I);
                a_dV[v172_o] = t179;
                const long t180 = f_sat32(v175_v2, I);
                a_dK[v172_o] = t180;
            }
        }
    }
    if ((v135_n != uint(0))) {
        atomic_fetch_add_explicit(&a_nsat[uint(0)], v135_n, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((v128_tid == uint(0))) {
        const uint t181 = atomic_load_explicit(&a_nsat[uint(0)], memory_order_relaxed);
        a_sat[w_add(w_mul(w_add(w_mul(I.tgid.z, a_H), v130_h), a_nt), I.tgid.x)] = t181;
    }
}

struct attn_fwd_64_p0 {
    uint T;
    uint D;
    uint H;
    uint hd;
    uint nt;
    uint pad;
    long isq;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_fwd_64(device const long *b_Q [[buffer(0)]],
        device const long *b_K [[buffer(1)]],
        device const long *b_V [[buffer(2)]],
        device long *b_out [[buffer(3)]],
        device long *b_mx [[buffer(4)]],
        device long *b_sum [[buffer(5)]],
        device atomic_uint *b_bad [[buffer(6)]],
        constant attn_fwd_64_p0 &P0 [[buffer(7)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v182_Qs[1056];
    threadgroup short v183_Ks[1056];
    threadgroup short v184_Vs[1056];
    threadgroup long v185_St[256];
    threadgroup long v186_mrow[16];
    threadgroup long v187_srow[16];
    long v188_acc[4] = {};
    f_fwd(b_Q, b_K, b_V, b_out, b_mx, b_sum, b_bad, P0.T, P0.D, P0.H, P0.hd, P0.isq, v182_Qs, v183_Ks, v184_Vs, v185_St, v186_mrow, v187_srow, v188_acc, uint(66), uint(4), _ferr, I);
}

struct attn_fwd_128_p0 {
    uint T;
    uint D;
    uint H;
    uint hd;
    uint nt;
    uint pad;
    long isq;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_fwd_128(device const long *b_Q [[buffer(0)]],
        device const long *b_K [[buffer(1)]],
        device const long *b_V [[buffer(2)]],
        device long *b_out [[buffer(3)]],
        device long *b_mx [[buffer(4)]],
        device long *b_sum [[buffer(5)]],
        device atomic_uint *b_bad [[buffer(6)]],
        constant attn_fwd_128_p0 &P0 [[buffer(7)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v189_Qs[2080];
    threadgroup short v190_Ks[2080];
    threadgroup short v191_Vs[2080];
    threadgroup long v192_St[256];
    threadgroup long v193_mrow[16];
    threadgroup long v194_srow[16];
    long v195_acc[8] = {};
    f_fwd(b_Q, b_K, b_V, b_out, b_mx, b_sum, b_bad, P0.T, P0.D, P0.H, P0.hd, P0.isq, v189_Qs, v190_Ks, v191_Vs, v192_St, v193_mrow, v194_srow, v195_acc, uint(130), uint(8), _ferr, I);
}

struct attn_rows_64_p0 {
    uint T;
    uint D;
    uint H;
    uint hd;
    uint nt;
    uint pad;
    long isq;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_rows_64(device const long *b_Q [[buffer(0)]],
        device const long *b_K [[buffer(1)]],
        device const long *b_V [[buffer(2)]],
        device const long *b_dO [[buffer(3)]],
        device long *b_dQ [[buffer(4)]],
        device long *b_stats [[buffer(5)]],
        device atomic_uint *b_bad [[buffer(6)]],
        constant attn_rows_64_p0 &P0 [[buffer(7)]],
        device uint *b_sat [[buffer(8)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v196_Qs[1056];
    threadgroup short v197_Ks[1056];
    threadgroup short v198_Vs[1056];
    threadgroup int v199_Os[1040];
    threadgroup long v200_St[256];
    threadgroup long v201_mrow[16];
    threadgroup long v202_srow[16];
    threadgroup long v203_rdrow[16];
    threadgroup atomic_uint v204_nsat[1];
    threadgroup atomic_uint v205_wide[1];
    long v206_acc[4] = {};
    f_rows(b_Q, b_K, b_V, b_dO, b_dQ, b_stats, b_bad, P0.T, P0.D, P0.H, P0.hd, P0.nt, P0.isq, b_sat, v196_Qs, v197_Ks, v198_Vs, v199_Os, v200_St, v201_mrow, v202_srow, v203_rdrow, v204_nsat, v205_wide, v206_acc, uint(66), uint(65), uint(4), _ferr, I);
}

struct attn_rows_128_p0 {
    uint T;
    uint D;
    uint H;
    uint hd;
    uint nt;
    uint pad;
    long isq;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_rows_128(device const long *b_Q [[buffer(0)]],
        device const long *b_K [[buffer(1)]],
        device const long *b_V [[buffer(2)]],
        device const long *b_dO [[buffer(3)]],
        device long *b_dQ [[buffer(4)]],
        device long *b_stats [[buffer(5)]],
        device atomic_uint *b_bad [[buffer(6)]],
        constant attn_rows_128_p0 &P0 [[buffer(7)]],
        device uint *b_sat [[buffer(8)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v207_Qs[2080];
    threadgroup short v208_Ks[2080];
    threadgroup short v209_Vs[2080];
    threadgroup int v210_Os[2064];
    threadgroup long v211_St[256];
    threadgroup long v212_mrow[16];
    threadgroup long v213_srow[16];
    threadgroup long v214_rdrow[16];
    threadgroup atomic_uint v215_nsat[1];
    threadgroup atomic_uint v216_wide[1];
    long v217_acc[8] = {};
    f_rows(b_Q, b_K, b_V, b_dO, b_dQ, b_stats, b_bad, P0.T, P0.D, P0.H, P0.hd, P0.nt, P0.isq, b_sat, v207_Qs, v208_Ks, v209_Vs, v210_Os, v211_St, v212_mrow, v213_srow, v214_rdrow, v215_nsat, v216_wide, v217_acc, uint(130), uint(129), uint(8), _ferr, I);
}

struct attn_cols_64_p0 {
    uint T;
    uint D;
    uint H;
    uint hd;
    uint nt;
    uint pad;
    long isq;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_cols_64(device const long *b_Q [[buffer(0)]],
        device const long *b_K [[buffer(1)]],
        device const long *b_V [[buffer(2)]],
        device const long *b_dO [[buffer(3)]],
        device long *b_dK [[buffer(4)]],
        device long *b_dV [[buffer(5)]],
        device const long *b_stats [[buffer(6)]],
        constant attn_cols_64_p0 &P0 [[buffer(7)]],
        device uint *b_sat [[buffer(8)]],
        device atomic_uint *b_bad [[buffer(9)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v218_Qs[1056];
    threadgroup short v219_Ks[1056];
    threadgroup short v220_Vs[1056];
    threadgroup int v221_Os[1040];
    threadgroup long v222_Pt[256];
    threadgroup long v223_Dt[256];
    threadgroup long v224_mrow[16];
    threadgroup long v225_srow[16];
    threadgroup long v226_rdrow[16];
    threadgroup atomic_uint v227_nsat[1];
    threadgroup atomic_uint v228_wide[1];
    long v229_av[4] = {};
    long v230_ak[4] = {};
    f_cols(b_Q, b_K, b_V, b_dO, b_dK, b_dV, b_stats, P0.T, P0.D, P0.H, P0.hd, P0.nt, P0.isq, b_sat, b_bad, v218_Qs, v219_Ks, v220_Vs, v221_Os, v222_Pt, v223_Dt, v224_mrow, v225_srow, v226_rdrow, v227_nsat, v228_wide, v229_av, v230_ak, uint(66), uint(65), uint(4), _ferr, I);
}

struct attn_cols_128_p0 {
    uint T;
    uint D;
    uint H;
    uint hd;
    uint nt;
    uint pad;
    long isq;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_cols_128(device const long *b_Q [[buffer(0)]],
        device const long *b_K [[buffer(1)]],
        device const long *b_V [[buffer(2)]],
        device const long *b_dO [[buffer(3)]],
        device long *b_dK [[buffer(4)]],
        device long *b_dV [[buffer(5)]],
        device const long *b_stats [[buffer(6)]],
        constant attn_cols_128_p0 &P0 [[buffer(7)]],
        device uint *b_sat [[buffer(8)]],
        device atomic_uint *b_bad [[buffer(9)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v231_Qs[2080];
    threadgroup short v232_Ks[2080];
    threadgroup short v233_Vs[2080];
    threadgroup int v234_Os[2064];
    threadgroup long v235_Pt[256];
    threadgroup long v236_Dt[256];
    threadgroup long v237_mrow[16];
    threadgroup long v238_srow[16];
    threadgroup long v239_rdrow[16];
    threadgroup atomic_uint v240_nsat[1];
    threadgroup atomic_uint v241_wide[1];
    long v242_av[8] = {};
    long v243_ak[8] = {};
    f_cols(b_Q, b_K, b_V, b_dO, b_dK, b_dV, b_stats, P0.T, P0.D, P0.H, P0.hd, P0.nt, P0.isq, b_sat, b_bad, v231_Qs, v232_Ks, v233_Vs, v234_Os, v235_Pt, v236_Dt, v237_mrow, v238_srow, v239_rdrow, v240_nsat, v241_wide, v242_av, v243_ak, uint(130), uint(129), uint(8), _ferr, I);
}
