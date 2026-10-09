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

inline long f_iexp(long a_d, thread const tern_ids &I) {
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

inline long f_divp(long a_num, long a_S, thread const tern_ids &I) {
    long v9_q = long((float(a_num) / float(a_S)));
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

inline long f_prob(long a_s, long a_m, long a_S, thread const tern_ids &I) {
    const long t11 = f_iexp(w_sub(a_s, a_m), I);
    const long t12 = f_divp(w_add(w_shl(t11, ulong(long(15L))), w_shr(a_S, ulong(long(1L)))), a_S, I);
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

inline void f_row_stats(device const long *a_K, threadgroup short *a_Qs, threadgroup short *a_Ks, threadgroup long *a_St, threadgroup long *a_mrow, threadgroup long *a_srow, uint a_q0, uint a_P, uint a_T, uint a_D, uint a_hd, long a_isq, ulong a_base, uint a_h, device atomic_uint *a_bad, thread const tern_ids &I) {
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
                    const long t46 = f_iexp(w_sub(v44_s, a_mrow[v35_i]), I);
                    v43_v = t46;
                }
            }
            a_St[v34_tid] = v43_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((v34_tid < uint(16))) {
                long v47_a = ((i39 == uint(0)) ? a_mrow[v34_tid] : a_srow[v34_tid]);
                const uint hi49 = uint(16);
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

inline void f_fwd(device const long *a_Q, device const long *a_K, device const long *a_V, device long *a_out, device long *a_mx, device long *a_sum, device atomic_uint *a_bad, uint a_T, uint a_D, uint a_H, uint a_hd, long a_isq, threadgroup short *a_Qs, threadgroup short *a_Ks, threadgroup short *a_Vs, threadgroup long *a_St, threadgroup long *a_mrow, threadgroup long *a_srow, thread long *a_acc, uint a_P, uint a_NA, thread const tern_ids &I) {
    uint v50_tid = I.lindex;
    uint v51_q0 = w_mul(I.tgid.x, uint(16));
    uint v52_h = I.tgid.y;
    uint v53_i = w_floordiv(v50_tid, uint(16));
    uint v54_j = w_floormod(v50_tid, uint(16));
    uint v55_t = w_add(v51_q0, v53_i);
    uint v56_last = min(w_add(v51_q0, uint(16)), a_T);
    ulong v57_base = w_mul(ulong(I.tgid.z), ulong(a_T));
    f_load16(a_Qs, a_Q, v51_q0, uint(16), a_P, a_T, a_D, a_hd, v57_base, v52_h, a_bad, I);
    f_row_stats(a_K, a_Qs, a_Ks, a_St, a_mrow, a_srow, v51_q0, a_P, a_T, a_D, a_hd, a_isq, v57_base, v52_h, a_bad, I);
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
            const long t62 = f_prob(t61, a_mrow[v53_i], a_srow[v53_i], I);
            v60_pr = t62;
        }
        a_St[v50_tid] = v60_pr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi64 = a_NA;
        for (uint i63 = uint(uint(0)); i63 < hi64; i63 = i63 + uint(1)) {
            uint v65_d = w_add(v54_j, w_mul(uint(16), i63));
            if ((v65_d < a_hd)) {
                const uint hi67 = uint(16);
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

inline void f_rows(device const long *a_Q, device const long *a_K, device const long *a_V, device const long *a_dO, device long *a_dQ, device long *a_stats, device atomic_uint *a_bad, uint a_T, uint a_D, uint a_H, uint a_hd, uint a_nt, long a_isq, device uint *a_sat, threadgroup short *a_Qs, threadgroup short *a_Ks, threadgroup short *a_Vs, threadgroup int *a_Os, threadgroup long *a_St, threadgroup long *a_mrow, threadgroup long *a_srow, threadgroup long *a_rdrow, threadgroup atomic_uint *a_nsat, threadgroup atomic_uint *a_wide, thread long *a_acc, uint a_P16, uint a_P32, uint a_NA, thread const tern_ids &I) {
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
    f_row_stats(a_K, a_Qs, a_Ks, a_St, a_mrow, a_srow, v73_q0, a_P16, a_T, a_D, a_hd, a_isq, v79_base, v74_h, a_bad, I);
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
            const long t85 = f_prob(t84, a_mrow[v75_i], a_srow[v75_i], I);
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
            const long t100 = f_prob(t99, a_mrow[v75_i], a_srow[v75_i], I);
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
        const uint t109 = atomic_load_explicit(&a_wide[uint(0)], memory_order_relaxed);
        bool v108_w = (t109 != uint(0));
        const uint hi111 = a_NA;
        for (uint i110 = uint(uint(0)); i110 < hi111; i110 = i110 + uint(1)) {
            uint v112_d = w_add(v76_j, w_mul(uint(16), i110));
            if ((v112_d < a_hd)) {
                const uint hi114 = uint(16);
                for (uint i113 = uint(uint(0)); i113 < hi114; i113 = i113 + uint(1)) {
                    long v115_sv = a_St[w_add(w_mul(v75_i, uint(16)), i113)];
                    int v116_kv = int(a_Ks[w_add(w_mul(i113, a_P16), v112_d)]);
                    if (v108_w) {
                        a_acc[i110] = w_add(a_acc[i110], w_mul(v115_sv, long(v116_kv)));
                    } else {
                        const long t117 = f_wmul(int(v115_sv), v116_kv, I);
                        a_acc[i110] = w_add(a_acc[i110], t117);
                    }
                }
            }
        }
        v81_k0 = w_add(v81_k0, uint(16));
    }
    if ((v77_t < a_T)) {
        const uint hi119 = a_NA;
        for (uint i118 = uint(uint(0)); i118 < hi119; i118 = i118 + uint(1)) {
            uint v120_d = w_add(v76_j, w_mul(uint(16), i118));
            if ((v120_d < a_hd)) {
                const long t122 = f_rshr_u(a_acc[i118], uint(11), I);
                long v121_v = t122;
                const uint t123 = f_sat32n(v121_v, I);
                v80_n = w_add(v80_n, t123);
                const long t124 = f_sat32(v121_v, I);
                a_dQ[w_add(w_mul(w_add(v79_base, ulong(v77_t)), ulong(a_D)), ulong(w_add(w_mul(v74_h, a_hd), v120_d)))] = t124;
            }
        }
    }
    if ((v80_n != uint(0))) {
        atomic_fetch_add_explicit(&a_nsat[uint(0)], v80_n, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((v72_tid == uint(0))) {
        const uint t125 = atomic_load_explicit(&a_nsat[uint(0)], memory_order_relaxed);
        a_sat[w_add(w_mul(w_add(w_mul(I.tgid.z, a_H), v74_h), a_nt), I.tgid.x)] = t125;
    }
}

inline void f_cols(device const long *a_Q, device const long *a_K, device const long *a_V, device const long *a_dO, device long *a_dK, device long *a_dV, device const long *a_stats, uint a_T, uint a_D, uint a_H, uint a_hd, uint a_nt, long a_isq, device uint *a_sat, device atomic_uint *a_bad, threadgroup short *a_Qs, threadgroup short *a_Ks, threadgroup short *a_Vs, threadgroup int *a_Os, threadgroup long *a_Pt, threadgroup long *a_Dt, threadgroup long *a_mrow, threadgroup long *a_srow, threadgroup long *a_rdrow, threadgroup atomic_uint *a_nsat, threadgroup atomic_uint *a_wide, thread long *a_av, thread long *a_ak, uint a_P16, uint a_P32, uint a_NA, thread const tern_ids &I) {
    uint v126_tid = I.lindex;
    uint v127_u0 = w_mul(I.tgid.x, uint(16));
    uint v128_h = I.tgid.y;
    uint v129_i = w_floordiv(v126_tid, uint(16));
    uint v130_j = w_floormod(v126_tid, uint(16));
    uint v131_u = w_add(v127_u0, v130_j);
    ulong v132_base = w_mul(ulong(I.tgid.z), ulong(a_T));
    uint v133_n = uint(0);
    if ((v126_tid == uint(0))) {
        atomic_store_explicit(&a_nsat[uint(0)], uint(0), memory_order_relaxed);
    }
    f_load16(a_Ks, a_K, v127_u0, uint(16), a_P16, a_T, a_D, a_hd, v132_base, v128_h, a_bad, I);
    f_load16(a_Vs, a_V, v127_u0, uint(16), a_P16, a_T, a_D, a_hd, v132_base, v128_h, a_bad, I);
    uint v134_q0 = v127_u0;
    while (true) {
        if (!((v134_q0 < a_T))) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_load16(a_Qs, a_Q, v134_q0, uint(16), a_P16, a_T, a_D, a_hd, v132_base, v128_h, a_bad, I);
        f_load32(a_Os, a_dO, v134_q0, uint(16), a_P32, a_T, a_D, a_hd, v132_base, v128_h, a_bad, I);
        if (bool(int((v126_tid < uint(16))) & int((w_add(v134_q0, v126_tid) < a_T)))) {
            ulong v135_o = w_mul(w_add(w_mul(w_add(v132_base, ulong(w_add(v134_q0, v126_tid))), ulong(a_H)), ulong(v128_h)), 3UL);
            a_mrow[v126_tid] = a_stats[v135_o];
            a_srow[v126_tid] = a_stats[w_add(v135_o, 1UL)];
            a_rdrow[v126_tid] = a_stats[w_add(v135_o, 2UL)];
        }
        if ((v126_tid == uint(0))) {
            atomic_store_explicit(&a_wide[uint(0)], uint(0), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint v136_t = w_add(v134_q0, v129_i);
        long v137_pr = long(long(0L));
        long v138_ds = long(long(0L));
        if (bool(int((v136_t < a_T)) & int((v131_u <= v136_t)))) {
            const long t139 = f_qk(a_Qs, a_Ks, v129_i, v130_j, a_P16, a_hd, a_isq, I);
            const long t140 = f_prob(t139, a_mrow[v129_i], a_srow[v129_i], I);
            v137_pr = t140;
            const long t142 = f_dov(a_Os, a_Vs, v129_i, v130_j, a_P32, a_P16, a_hd, I);
            const long t143 = f_rshr_u(t142, uint(11), I);
            const long t144 = f_sat32(t143, I);
            long v141_dp = t144;
            const long t145 = f_rshr_u(w_mul(v137_pr, w_sub(v141_dp, a_rdrow[v129_i])), uint(15), I);
            const long t146 = f_rshr_u(w_mul(t145, a_isq), uint(15), I);
            v138_ds = t146;
            const bool t147 = f_fits32(v138_ds, I);
            if ((!t147)) {
                atomic_store_explicit(&a_wide[uint(0)], uint(1), memory_order_relaxed);
            }
        }
        a_Pt[v126_tid] = v137_pr;
        a_Dt[v126_tid] = v138_ds;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint t149 = atomic_load_explicit(&a_wide[uint(0)], memory_order_relaxed);
        bool v148_w = (t149 != uint(0));
        const uint hi151 = a_NA;
        for (uint i150 = uint(uint(0)); i150 < hi151; i150 = i150 + uint(1)) {
            uint v152_d = w_add(v130_j, w_mul(uint(16), i150));
            if ((v152_d < a_hd)) {
                const uint hi154 = uint(16);
                for (uint i153 = uint(uint(0)); i153 < hi154; i153 = i153 + uint(1)) {
                    const long t155 = f_wmul(int(a_Pt[w_add(w_mul(i153, uint(16)), v129_i)]), a_Os[w_add(w_mul(i153, a_P32), v152_d)], I);
                    a_av[i150] = w_add(a_av[i150], t155);
                    long v156_dsv = a_Dt[w_add(w_mul(i153, uint(16)), v129_i)];
                    int v157_qv = int(a_Qs[w_add(w_mul(i153, a_P16), v152_d)]);
                    if (v148_w) {
                        a_ak[i150] = w_add(a_ak[i150], w_mul(v156_dsv, long(v157_qv)));
                    } else {
                        const long t158 = f_wmul(int(v156_dsv), v157_qv, I);
                        a_ak[i150] = w_add(a_ak[i150], t158);
                    }
                }
            }
        }
        v134_q0 = w_add(v134_q0, uint(16));
    }
    uint v159_uu = w_add(v127_u0, v129_i);
    if ((v159_uu < a_T)) {
        const uint hi161 = a_NA;
        for (uint i160 = uint(uint(0)); i160 < hi161; i160 = i160 + uint(1)) {
            uint v162_d = w_add(v130_j, w_mul(uint(16), i160));
            if ((v162_d < a_hd)) {
                ulong v163_o = w_add(w_mul(w_add(v132_base, ulong(v159_uu)), ulong(a_D)), ulong(w_add(w_mul(v128_h, a_hd), v162_d)));
                const long t165 = f_rshr_u(a_av[i160], uint(15), I);
                long v164_v1 = t165;
                const long t167 = f_rshr_u(a_ak[i160], uint(11), I);
                long v166_v2 = t167;
                const uint t168 = f_sat32n(v164_v1, I);
                const uint t169 = f_sat32n(v166_v2, I);
                v133_n = w_add(w_add(v133_n, t168), t169);
                const long t170 = f_sat32(v164_v1, I);
                a_dV[v163_o] = t170;
                const long t171 = f_sat32(v166_v2, I);
                a_dK[v163_o] = t171;
            }
        }
    }
    if ((v133_n != uint(0))) {
        atomic_fetch_add_explicit(&a_nsat[uint(0)], v133_n, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((v126_tid == uint(0))) {
        const uint t172 = atomic_load_explicit(&a_nsat[uint(0)], memory_order_relaxed);
        a_sat[w_add(w_mul(w_add(w_mul(I.tgid.z, a_H), v128_h), a_nt), I.tgid.x)] = t172;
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v173_Qs[1056];
    threadgroup short v174_Ks[1056];
    threadgroup short v175_Vs[1056];
    threadgroup long v176_St[256];
    threadgroup long v177_mrow[16];
    threadgroup long v178_srow[16];
    long v179_acc[4] = {};
    f_fwd(b_Q, b_K, b_V, b_out, b_mx, b_sum, b_bad, P0.T, P0.D, P0.H, P0.hd, P0.isq, v173_Qs, v174_Ks, v175_Vs, v176_St, v177_mrow, v178_srow, v179_acc, uint(66), uint(4), I);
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v180_Qs[2080];
    threadgroup short v181_Ks[2080];
    threadgroup short v182_Vs[2080];
    threadgroup long v183_St[256];
    threadgroup long v184_mrow[16];
    threadgroup long v185_srow[16];
    long v186_acc[8] = {};
    f_fwd(b_Q, b_K, b_V, b_out, b_mx, b_sum, b_bad, P0.T, P0.D, P0.H, P0.hd, P0.isq, v180_Qs, v181_Ks, v182_Vs, v183_St, v184_mrow, v185_srow, v186_acc, uint(130), uint(8), I);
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v187_Qs[1056];
    threadgroup short v188_Ks[1056];
    threadgroup short v189_Vs[1056];
    threadgroup int v190_Os[1040];
    threadgroup long v191_St[256];
    threadgroup long v192_mrow[16];
    threadgroup long v193_srow[16];
    threadgroup long v194_rdrow[16];
    threadgroup atomic_uint v195_nsat[1];
    threadgroup atomic_uint v196_wide[1];
    long v197_acc[4] = {};
    f_rows(b_Q, b_K, b_V, b_dO, b_dQ, b_stats, b_bad, P0.T, P0.D, P0.H, P0.hd, P0.nt, P0.isq, b_sat, v187_Qs, v188_Ks, v189_Vs, v190_Os, v191_St, v192_mrow, v193_srow, v194_rdrow, v195_nsat, v196_wide, v197_acc, uint(66), uint(65), uint(4), I);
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v198_Qs[2080];
    threadgroup short v199_Ks[2080];
    threadgroup short v200_Vs[2080];
    threadgroup int v201_Os[2064];
    threadgroup long v202_St[256];
    threadgroup long v203_mrow[16];
    threadgroup long v204_srow[16];
    threadgroup long v205_rdrow[16];
    threadgroup atomic_uint v206_nsat[1];
    threadgroup atomic_uint v207_wide[1];
    long v208_acc[8] = {};
    f_rows(b_Q, b_K, b_V, b_dO, b_dQ, b_stats, b_bad, P0.T, P0.D, P0.H, P0.hd, P0.nt, P0.isq, b_sat, v198_Qs, v199_Ks, v200_Vs, v201_Os, v202_St, v203_mrow, v204_srow, v205_rdrow, v206_nsat, v207_wide, v208_acc, uint(130), uint(129), uint(8), I);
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v209_Qs[1056];
    threadgroup short v210_Ks[1056];
    threadgroup short v211_Vs[1056];
    threadgroup int v212_Os[1040];
    threadgroup long v213_Pt[256];
    threadgroup long v214_Dt[256];
    threadgroup long v215_mrow[16];
    threadgroup long v216_srow[16];
    threadgroup long v217_rdrow[16];
    threadgroup atomic_uint v218_nsat[1];
    threadgroup atomic_uint v219_wide[1];
    long v220_av[4] = {};
    long v221_ak[4] = {};
    f_cols(b_Q, b_K, b_V, b_dO, b_dK, b_dV, b_stats, P0.T, P0.D, P0.H, P0.hd, P0.nt, P0.isq, b_sat, b_bad, v209_Qs, v210_Ks, v211_Vs, v212_Os, v213_Pt, v214_Dt, v215_mrow, v216_srow, v217_rdrow, v218_nsat, v219_wide, v220_av, v221_ak, uint(66), uint(65), uint(4), I);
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup short v222_Qs[2080];
    threadgroup short v223_Ks[2080];
    threadgroup short v224_Vs[2080];
    threadgroup int v225_Os[2064];
    threadgroup long v226_Pt[256];
    threadgroup long v227_Dt[256];
    threadgroup long v228_mrow[16];
    threadgroup long v229_srow[16];
    threadgroup long v230_rdrow[16];
    threadgroup atomic_uint v231_nsat[1];
    threadgroup atomic_uint v232_wide[1];
    long v233_av[8] = {};
    long v234_ak[8] = {};
    f_cols(b_Q, b_K, b_V, b_dO, b_dK, b_dV, b_stats, P0.T, P0.D, P0.H, P0.hd, P0.nt, P0.isq, b_sat, b_bad, v222_Qs, v223_Ks, v224_Vs, v225_Os, v226_Pt, v227_Dt, v228_mrow, v229_srow, v230_rdrow, v231_nsat, v232_wide, v233_av, v234_ak, uint(130), uint(129), uint(8), I);
}
