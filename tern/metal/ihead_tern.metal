// Generated from tern/gpu/ihead.tern by `uv run python -m tern.gpuk_msl tern/gpu/ihead.tern` (tern/gpuk_msl.py). Do not edit.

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

inline void f_logits_acc(device const long *a_Q, device const char *a_E, threadgroup float *a_As, threadgroup float *a_Bs, threadgroup float *a_F, thread int *a_acc, uint a_N, uint a_V, uint a_D, thread const tern_ids &I) {
    simdgroup_float8x8 v1_cs[8];
    for (uint k2 = 0; k2 < 8; k2++) v1_cs[k2] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v3_am[2];
    for (uint k4 = 0; k4 < 2; k4++) v3_am[k4] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v5_bm[4];
    for (uint k6 = 0; k6 < 4; k6++) v5_bm[k6] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    uint v7_t = I.lindex;
    uint v8_sg = I.sg;
    uint v9_m0 = w_mul(I.tgid.y, uint(64));
    uint v10_n0 = w_mul(I.tgid.x, uint(64));
    uint v11_sm = w_mul(w_floordiv(v8_sg, uint(2)), uint(16));
    uint v12_sn = w_mul(w_floormod(v8_sg, uint(2)), uint(32));
    uint v13_k0 = uint(0);
    uint v14_slice = uint(0);
    while (true) {
        if (!((v13_k0 < a_D))) break;
        uint v15_e = v7_t;
        while (true) {
            if (!((v15_e < uint(1024)))) break;
            uint v16_kk = w_floormod(v15_e, uint(16));
            uint v17_mm = w_floordiv(v15_e, uint(16));
            uint v18_m = w_add(v9_m0, v17_mm);
            uint v19_k = w_add(v13_k0, v16_kk);
            float v20_a = float(as_type<float>(0u));
            if (bool(int((v18_m < a_N)) & int((v19_k < a_D)))) {
                v20_a = float(char(a_Q[w_add(w_mul(ulong(v18_m), ulong(a_D)), ulong(v19_k))]));
            }
            a_As[w_add(w_mul(v17_mm, uint(16)), v16_kk)] = v20_a;
            uint v21_n = w_add(v10_n0, v17_mm);
            float v22_b = float(as_type<float>(0u));
            if (bool(int((v21_n < a_V)) & int((v19_k < a_D)))) {
                v22_b = float(a_E[w_add(w_mul(ulong(v21_n), ulong(a_D)), ulong(v19_k))]);
            }
            a_Bs[w_add(w_mul(v16_kk, uint(64)), v17_mm)] = v22_b;
            v15_e = w_add(v15_e, uint(256));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi24 = uint(2);
        _Pragma("unroll")
        for (uint i23 = uint(uint(0)); i23 < hi24; i23 = i23 + uint(1)) {
            const uint hi26 = uint(2);
            _Pragma("unroll")
            for (uint i25 = uint(uint(0)); i25 < hi26; i25 = i25 + uint(1)) {
                simdgroup_float8x8 t27;
                simdgroup_load(t27, a_As + w_add(w_mul(w_add(v11_sm, w_mul(uint(8), i25)), uint(16)), w_mul(uint(8), i23)), uint(16));
                v3_am[i25] = t27;
            }
            const uint hi29 = uint(4);
            _Pragma("unroll")
            for (uint i28 = uint(uint(0)); i28 < hi29; i28 = i28 + uint(1)) {
                simdgroup_float8x8 t30;
                simdgroup_load(t30, a_Bs + w_add(w_add(w_mul(w_mul(uint(8), i23), uint(64)), v12_sn), w_mul(uint(8), i28)), uint(64));
                v5_bm[i28] = t30;
            }
            const uint hi32 = uint(2);
            _Pragma("unroll")
            for (uint i31 = uint(uint(0)); i31 < hi32; i31 = i31 + uint(1)) {
                const uint hi34 = uint(4);
                _Pragma("unroll")
                for (uint i33 = uint(uint(0)); i33 < hi34; i33 = i33 + uint(1)) {
                    simdgroup_float8x8 t35;
                    simdgroup_multiply_accumulate(t35, v3_am[i31], v5_bm[i33], v1_cs[w_add(w_mul(uint(4), i31), i33)]);
                    v1_cs[w_add(w_mul(uint(4), i31), i33)] = t35;
                }
            }
        }
        if (bool(int((w_floormod(v14_slice, uint(64)) == uint(63))) | int((w_add(v13_k0, uint(16)) >= a_D)))) {
            const uint hi37 = uint(2);
            _Pragma("unroll")
            for (uint i36 = uint(uint(0)); i36 < hi37; i36 = i36 + uint(1)) {
                const uint hi39 = uint(4);
                _Pragma("unroll")
                for (uint i38 = uint(uint(0)); i38 < hi39; i38 = i38 + uint(1)) {
                    simdgroup_store(v1_cs[w_add(w_mul(uint(4), i36), i38)], a_F + w_add(w_add(w_mul(v8_sg, uint(512)), w_mul(w_mul(uint(8), i36), uint(32))), w_mul(uint(8), i38)), uint(32));
                    const simdgroup_float8x8 t40 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    v1_cs[w_add(w_mul(uint(4), i36), i38)] = t40;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi42 = uint(16);
            _Pragma("unroll")
            for (uint i41 = uint(uint(0)); i41 < hi42; i41 = i41 + uint(1)) {
                a_acc[i41] = w_add(a_acc[i41], int(a_F[w_add(w_add(w_mul(v8_sg, uint(512)), w_mul(i41, uint(32))), I.lane)]));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v13_k0 = w_add(v13_k0, uint(16));
        v14_slice = w_add(v14_slice, uint(1));
    }
}

inline long f_logit_value(int a_acc, long a_es, long a_a, thread const tern_ids &I) {
    const long t44 = f_rshr_u(w_mul(a_es, a_a), uint(24), I);
    long v43_k = t44;
    const long t45 = f_rshr_u(w_mul(long(a_acc), v43_k), uint(16), I);
    return min(max(t45, long(-2147483648L)), long(2147483647L));
    return long(0L);
}

struct head_logits_i32_p0 {
    uint N;
    uint V;
    uint D;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void head_logits_i32(device const long *b_Q [[buffer(0)]],
        device const char *b_E [[buffer(1)]],
        device const long *b_Es [[buffer(2)]],
        device const long *b_A [[buffer(3)]],
        device int *b_L [[buffer(4)]],
        constant head_logits_i32_p0 &P0 [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup float v46_As[1024];
    threadgroup float v47_Bs[1024];
    threadgroup float v48_F[4096];
    int v49_acc[16] = {};
    f_logits_acc(b_Q, b_E, v46_As, v47_Bs, v48_F, v49_acc, P0.N, P0.V, P0.D, I);
    uint v50_n = w_add(w_add(w_mul(I.tgid.x, uint(64)), w_mul(w_floormod(I.sg, uint(2)), uint(32))), I.lane);
    if ((v50_n >= P0.V)) {
        return;
    }
    long v51_es = b_Es[v50_n];
    const uint hi53 = uint(16);
    _Pragma("unroll")
    for (uint i52 = uint(uint(0)); i52 < hi53; i52 = i52 + uint(1)) {
        uint v54_m = w_add(w_add(w_mul(I.tgid.y, uint(64)), w_mul(w_floordiv(I.sg, uint(2)), uint(16))), i52);
        if ((v54_m >= P0.N)) {
            break;
        }
        const long t55 = f_logit_value(v49_acc[i52], v51_es, b_A[v54_m], I);
        b_L[w_add(w_mul(ulong(v54_m), ulong(P0.V)), ulong(v50_n))] = int(t55);
    }
}

struct head_logits_i64_p0 {
    uint N;
    uint V;
    uint D;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void head_logits_i64(device const long *b_Q [[buffer(0)]],
        device const char *b_E [[buffer(1)]],
        device const long *b_Es [[buffer(2)]],
        device const long *b_A [[buffer(3)]],
        device long *b_L [[buffer(4)]],
        constant head_logits_i64_p0 &P0 [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup float v56_As[1024];
    threadgroup float v57_Bs[1024];
    threadgroup float v58_F[4096];
    int v59_acc[16] = {};
    f_logits_acc(b_Q, b_E, v56_As, v57_Bs, v58_F, v59_acc, P0.N, P0.V, P0.D, I);
    uint v60_n = w_add(w_add(w_mul(I.tgid.x, uint(64)), w_mul(w_floormod(I.sg, uint(2)), uint(32))), I.lane);
    if ((v60_n >= P0.V)) {
        return;
    }
    long v61_es = b_Es[v60_n];
    const uint hi63 = uint(16);
    _Pragma("unroll")
    for (uint i62 = uint(uint(0)); i62 < hi63; i62 = i62 + uint(1)) {
        uint v64_m = w_add(w_add(w_mul(I.tgid.y, uint(64)), w_mul(w_floordiv(I.sg, uint(2)), uint(16))), i62);
        if ((v64_m >= P0.N)) {
            break;
        }
        const long t65 = f_logit_value(v59_acc[i62], v61_es, b_A[v64_m], I);
        b_L[w_add(w_mul(ulong(v64_m), ulong(P0.V)), ulong(v60_n))] = t65;
    }
}

inline long f_wmul(int a_a, int a_b, thread const tern_ids &I) {
    return (w_shl(long(mulhi(a_a, a_b)), ulong(long(32L))) | long(uint(w_mul(a_a, a_b))));
    return long(0L);
}

inline int f_iexp32(int a_l, int a_m, device atomic_uint *_ferr, thread const tern_ids &I) {
    if ((a_l > a_m)) {
        atomic_fetch_or_explicit(&_ferr[0], 2147483648u, memory_order_relaxed);
        atomic_fetch_max_explicit(&_ferr[3], uint(21), memory_order_relaxed);
    }
    uint v66_nd = min(w_sub(uint(a_m), uint(a_l)), uint(1862466));
    uint v67_z = w_shr(mulhi(v66_nd, uint(1512779)), ulong(uint(4)));
    int v68_r = w_sub(int(w_mul(v67_z, uint(45426))), int(v66_nd));
    int v69_y = int(127494503);
    const long t70 = f_wmul(v69_y, v68_r, I);
    v69_y = w_add(int(w_shr(w_add(t70, long(32768L)), ulong(long(16L)))), int(515997870));
    const long t71 = f_wmul(v69_y, v68_r, I);
    v69_y = w_add(int(w_shr(w_add(t71, long(32768L)), ulong(long(16L)))), int(1070942615));
    const long t72 = f_wmul(v69_y, v68_r, I);
    v69_y = w_add(int(w_shr(w_add(t72, long(32768L)), ulong(long(16L)))), int(1073682383));
    if ((v67_z >= uint(31))) {
        return int(0);
    }
    if ((v67_z == uint(0))) {
        return v69_y;
    }
    return w_shr(w_add(v69_y, w_shl(int(int(1)), ulong(w_sub(v67_z, uint(1))))), ulong(v67_z));
    return int(0);
}

inline long f_iln(long a_S, device atomic_uint *_ferr, thread const tern_ids &I) {
    if (bool(int((a_S <= long(0L))) | int((a_S >= long(4611686018427387904L))))) {
        atomic_fetch_or_explicit(&_ferr[0], 2147483648u, memory_order_relaxed);
        atomic_fetch_max_explicit(&_ferr[3], uint(22), memory_order_relaxed);
    }
    long v73_c[7] = {};
    v73_c[uint(0)] = long(-18698223L);
    v73_c[uint(1)] = long(88789040L);
    v73_c[uint(2)] = long(-204391413L);
    v73_c[uint(3)] = long(339031100L);
    v73_c[uint(4)] = long(-534050424L);
    v73_c[uint(5)] = long(1073578290L);
    v73_c[uint(6)] = long(1581L);
    long v74_k = w_sub(long(63L), w_clz(a_S));
    long v75_f = ((v74_k >= long(30L)) ? w_shr(a_S, ulong(w_sub(v74_k, long(30L)))) : w_shl(a_S, ulong(w_sub(long(30L), v74_k))));
    long v76_u = w_sub(v75_f, w_shl(long(long(1L)), ulong(long(30L))));
    long v77_y = v73_c[uint(0)];
    const uint hi79 = uint(7);
    _Pragma("unroll")
    for (uint i78 = uint(uint(1)); i78 < hi79; i78 = i78 + uint(1)) {
        const long t80 = f_rshr_u(w_mul(v77_y, v76_u), uint(30), I);
        v77_y = w_add(t80, v73_c[i78]);
    }
    const long t81 = f_rshr_u(w_add(w_mul(w_sub(v74_k, long(30L)), long(744261118L)), v77_y), uint(14), I);
    return t81;
    return long(0L);
}

inline long f_mul_q(long a_S, uint a_q, thread const tern_ids &I) {
    uint v82_lo = uint(a_S);
    uint v83_hi = w_add(mulhi(v82_lo, a_q), w_mul(uint(w_shr(a_S, ulong(long(32L)))), a_q));
    return long((w_shl(ulong(v83_hi), ulong(32UL)) | ulong(w_mul(v82_lo, a_q))));
    return long(0L);
}

inline long f_divp(long a_num, long a_S, float a_rcp, device atomic_uint *_ferr, thread const tern_ids &I) {
    if ((a_S <= long(0L))) {
        atomic_fetch_or_explicit(&_ferr[0], 2147483648u, memory_order_relaxed);
        atomic_fetch_max_explicit(&_ferr[3], uint(23), memory_order_relaxed);
        return long(0L);
    }
    long v84_q = w_f2i(fmin((w_i2f(a_num) * a_rcp), as_type<float>(1325400064u)));
    const long t86 = f_mul_q(a_S, uint(v84_q), I);
    long v85_r = w_sub(a_num, t86);
    v84_q = max(w_add(v84_q, w_f2i((w_i2f(v85_r) * a_rcp))), long(0L));
    const long t87 = f_mul_q(a_S, uint(v84_q), I);
    v85_r = w_sub(a_num, t87);
    while (true) {
        if (!((v85_r < long(0L)))) break;
        v84_q = w_sub(v84_q, long(1L));
        v85_r = w_add(v85_r, a_S);
    }
    while (true) {
        if (!((v85_r >= a_S))) break;
        v84_q = w_add(v84_q, long(1L));
        v85_r = w_sub(v85_r, a_S);
    }
    return v84_q;
    return long(0L);
}

struct head_loss_p0 {
    uint N;
    uint V;
    uint D;
    uint pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void head_loss(device const int *b_L [[buffer(0)]],
        device const long *b_tgt [[buffer(1)]],
        device long *b_loss [[buffer(2)]],
        device long *b_lmx [[buffer(3)]],
        device long *b_lsum [[buffer(4)]],
        device long *b_dl [[buffer(5)]],
        constant head_loss_p0 &P0 [[buffer(6)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup int v88_red_m[8];
    threadgroup long v89_red_s[256];
    uint v90_row = I.tgid.x;
    uint v91_tid = I.lindex;
    ulong v92_o = w_mul(ulong(v90_row), ulong(P0.V));
    int v93_m = b_L[v92_o];
    uint v94_i = v91_tid;
    while (true) {
        if (!((v94_i < P0.V))) break;
        v93_m = max(v93_m, b_L[w_add(v92_o, ulong(v94_i))]);
        v94_i = w_add(v94_i, uint(256));
    }
    const int t95 = simd_max(v93_m);
    v93_m = t95;
    if ((I.lane == uint(0))) {
        v88_red_m[I.sg] = v93_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi97 = uint(8);
    _Pragma("unroll")
    for (uint i96 = uint(uint(0)); i96 < hi97; i96 = i96 + uint(1)) {
        v93_m = max(v93_m, v88_red_m[i96]);
    }
    long v98_S = long(long(0L));
    v94_i = v91_tid;
    while (true) {
        if (!((v94_i < P0.V))) break;
        const int t99 = f_iexp32(b_L[w_add(v92_o, ulong(v94_i))], v93_m, _ferr, I);
        v98_S = w_add(v98_S, long(t99));
        v94_i = w_add(v94_i, uint(256));
    }
    v89_red_s[v91_tid] = v98_S;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v100_w = uint(128);
    while (true) {
        if (!((v100_w > uint(0)))) break;
        if ((v91_tid < v100_w)) {
            v89_red_s[v91_tid] = w_add(v89_red_s[v91_tid], v89_red_s[w_add(v91_tid, v100_w)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v100_w = w_shr(v100_w, ulong(uint(1)));
    }
    v98_S = v89_red_s[uint(0)];
    long v101_h = w_shr(v98_S, ulong(long(1L)));
    long v102_t = b_tgt[v90_row];
    float v103_rcp = (as_type<float>(1065353216u) / w_i2f(v98_S));
    v94_i = v91_tid;
    while (true) {
        if (!((v94_i < P0.V))) break;
        const int t105 = f_iexp32(b_L[w_add(v92_o, ulong(v94_i))], v93_m, _ferr, I);
        const long t106 = f_divp(w_add(w_shl(long(t105), ulong(long(24L))), v101_h), v98_S, v103_rcp, _ferr, I);
        long v104_v = t106;
        b_dl[w_add(v92_o, ulong(v94_i))] = ((long(v94_i) == v102_t) ? w_sub(v104_v, long(16777216L)) : v104_v);
        v94_i = w_add(v94_i, uint(256));
    }
    if ((v91_tid == uint(0))) {
        b_lmx[v90_row] = long(v93_m);
        b_lsum[v90_row] = v98_S;
        const long t107 = f_iln(v98_S, _ferr, I);
        b_loss[v90_row] = w_sub(t107, w_sub(long(b_L[w_add(v92_o, ulong(v102_t))]), long(v93_m)));
    }
}

inline uint f_bwd_load_a(device const long *a_A, device const long *a_S, threadgroup float *a_Ap, uint a_k0, uint a_ke, uint a_M, ulong a_sam, ulong a_sak, thread const tern_ids &I) {
    uint v108_t = I.lindex;
    uint v109_m0 = w_mul(I.tgid.y, uint(32));
    uint v110_bad = uint(0);
    uint v111_e = v108_t;
    while (true) {
        if (!((v111_e < uint(512)))) break;
        uint v112_kk = w_floormod(v111_e, uint(16));
        uint v113_mm = w_floordiv(v111_e, uint(16));
        if ((a_sak != 1UL)) {
            v113_mm = w_floormod(v111_e, uint(32));
            v112_kk = w_floordiv(v111_e, uint(32));
        }
        uint v114_m = w_add(v109_m0, v113_mm);
        uint v115_k = w_add(a_k0, v112_kk);
        long v116_u = long(long(0L));
        if (bool(int((v114_m < a_M)) & int((v115_k < a_ke)))) {
            long v117_x = a_A[w_add(w_mul(ulong(v114_m), a_sam), w_mul(ulong(v115_k), a_sak))];
            if (bool(int((v117_x <= long(-2147483648L))) | int((v117_x >= long(2147483648L))))) {
                v110_bad = (v110_bad | uint(2));
            }
            v116_u = w_shr(w_add(w_mul(v117_x, a_S[v115_k]), long(32768L)), ulong(long(16L)));
            if (bool(int((v116_u < long(-274877906944L))) | int((v116_u >= long(274877906944L))))) {
                v110_bad = (v110_bad | uint(1));
                v116_u = long(0L);
            }
        }
        a_Ap[w_add(w_mul(v113_mm, uint(16)), v112_kk)] = w_i2f((v116_u & long(8191L)));
        a_Ap[w_add(w_add(uint(512), w_mul(v113_mm, uint(16))), v112_kk)] = w_i2f((w_shr(v116_u, ulong(long(13L))) & long(8191L)));
        a_Ap[w_add(w_add(uint(1024), w_mul(v113_mm, uint(16))), v112_kk)] = w_i2f(w_shr(v116_u, ulong(long(26L))));
        v111_e = w_add(v111_e, uint(256));
    }
    return v110_bad;
    return uint(0);
}

inline void f_bwd_step(threadgroup float *a_Ap, threadgroup float *a_Bs, threadgroup float *a_F, thread long *a_acc, thread const tern_ids &I) {
    simdgroup_float8x8 v118_cs[8];
    for (uint k119 = 0; k119 < 8; k119++) v118_cs[k119] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v120_am[2];
    for (uint k121 = 0; k121 < 2; k121++) v120_am[k121] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v122_bm[4];
    for (uint k123 = 0; k123 < 4; k123++) v122_bm[k123] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    uint v124_sg = I.sg;
    uint v125_sm = w_mul(w_floordiv(v124_sg, uint(4)), uint(16));
    uint v126_sn = w_mul(w_floormod(v124_sg, uint(4)), uint(32));
    const uint hi128 = uint(3);
    _Pragma("unroll")
    for (uint i127 = uint(uint(0)); i127 < hi128; i127 = i127 + uint(1)) {
        if ((i127 > uint(0))) {
            const uint hi130 = uint(8);
            _Pragma("unroll")
            for (uint i129 = uint(uint(0)); i129 < hi130; i129 = i129 + uint(1)) {
                const simdgroup_float8x8 t131 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                v118_cs[i129] = t131;
            }
        }
        const uint hi133 = uint(2);
        _Pragma("unroll")
        for (uint i132 = uint(uint(0)); i132 < hi133; i132 = i132 + uint(1)) {
            const uint hi135 = uint(2);
            _Pragma("unroll")
            for (uint i134 = uint(uint(0)); i134 < hi135; i134 = i134 + uint(1)) {
                simdgroup_float8x8 t136;
                simdgroup_load(t136, a_Ap + w_add(w_add(w_mul(i127, uint(512)), w_mul(w_add(v125_sm, w_mul(uint(8), i134)), uint(16))), w_mul(uint(8), i132)), uint(16));
                v120_am[i134] = t136;
            }
            const uint hi138 = uint(4);
            _Pragma("unroll")
            for (uint i137 = uint(uint(0)); i137 < hi138; i137 = i137 + uint(1)) {
                simdgroup_float8x8 t139;
                simdgroup_load(t139, a_Bs + w_add(w_add(w_mul(w_mul(uint(8), i132), uint(128)), v126_sn), w_mul(uint(8), i137)), uint(128));
                v122_bm[i137] = t139;
            }
            const uint hi141 = uint(2);
            _Pragma("unroll")
            for (uint i140 = uint(uint(0)); i140 < hi141; i140 = i140 + uint(1)) {
                const uint hi143 = uint(4);
                _Pragma("unroll")
                for (uint i142 = uint(uint(0)); i142 < hi143; i142 = i142 + uint(1)) {
                    simdgroup_float8x8 t144;
                    simdgroup_multiply_accumulate(t144, v120_am[i140], v122_bm[i142], v118_cs[w_add(w_mul(uint(4), i140), i142)]);
                    v118_cs[w_add(w_mul(uint(4), i140), i142)] = t144;
                }
            }
        }
        const uint hi146 = uint(2);
        _Pragma("unroll")
        for (uint i145 = uint(uint(0)); i145 < hi146; i145 = i145 + uint(1)) {
            const uint hi148 = uint(4);
            _Pragma("unroll")
            for (uint i147 = uint(uint(0)); i147 < hi148; i147 = i147 + uint(1)) {
                simdgroup_store(v118_cs[w_add(w_mul(uint(4), i145), i147)], a_F + w_add(w_add(w_mul(v124_sg, uint(512)), w_mul(w_mul(uint(8), i145), uint(32))), w_mul(uint(8), i147)), uint(32));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi150 = uint(16);
        _Pragma("unroll")
        for (uint i149 = uint(uint(0)); i149 < hi150; i149 = i149 + uint(1)) {
            a_acc[i149] = w_add(a_acc[i149], w_shl(long(int(a_F[w_add(w_add(w_mul(v124_sg, uint(512)), w_mul(i149, uint(32))), I.lane)])), ulong(w_mul(uint(13), i127))));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct head_bwd_b8_p0 {
    uint M;
    uint N;
    uint K;
    uint kc;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong ldc;
    ulong cz;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void head_bwd_b8(device const long *b_A [[buffer(0)]],
        device const char *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant head_bwd_b8_p0 &P0 [[buffer(3)]],
        device const long *b_S [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup float v151_Ap[1536];
    threadgroup float v152_Bs[2048];
    threadgroup float v153_F[4096];
    long v154_acc[16] = {};
    uint v155_t = I.lindex;
    uint v156_kb = w_mul(I.tgid.z, P0.kc);
    uint v157_ke = min(P0.K, w_add(v156_kb, P0.kc));
    uint v158_n0 = w_mul(I.tgid.x, uint(128));
    uint v159_bad = uint(0);
    uint v160_k0 = v156_kb;
    while (true) {
        if (!((v160_k0 < v157_ke))) break;
        const uint t161 = f_bwd_load_a(b_A, b_S, v151_Ap, v160_k0, v157_ke, P0.M, P0.sam, P0.sak, I);
        v159_bad = (v159_bad | t161);
        uint v162_e = v155_t;
        while (true) {
            if (!((v162_e < uint(2048)))) break;
            uint v163_kk = w_floormod(v162_e, uint(16));
            uint v164_nn = w_floordiv(v162_e, uint(16));
            if ((P0.sbk != 1UL)) {
                v164_nn = w_floormod(v162_e, uint(128));
                v163_kk = w_floordiv(v162_e, uint(128));
            }
            uint v165_n = w_add(v158_n0, v164_nn);
            uint v166_k = w_add(v160_k0, v163_kk);
            float v167_b = float(as_type<float>(0u));
            if (bool(int((v165_n < P0.N)) & int((v166_k < v157_ke)))) {
                v167_b = float(b_B[w_add(w_mul(ulong(v166_k), P0.sbk), w_mul(ulong(v165_n), P0.sbn))]);
            }
            v152_Bs[w_add(w_mul(v163_kk, uint(128)), v164_nn)] = v167_b;
            v162_e = w_add(v162_e, uint(256));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_bwd_step(v151_Ap, v152_Bs, v153_F, v154_acc, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v160_k0 = w_add(v160_k0, uint(16));
    }
    if ((v159_bad != uint(0))) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], v159_bad, memory_order_relaxed);
    }
    uint v168_n = w_add(w_add(v158_n0, w_mul(w_floormod(I.sg, uint(4)), uint(32))), I.lane);
    if ((v168_n < P0.N)) {
        const uint hi170 = uint(16);
        _Pragma("unroll")
        for (uint i169 = uint(uint(0)); i169 < hi170; i169 = i169 + uint(1)) {
            uint v171_m = w_add(w_add(w_mul(I.tgid.y, uint(32)), w_mul(w_floordiv(I.sg, uint(4)), uint(16))), i169);
            if ((v171_m < P0.M)) {
                b_C[w_add(w_add(w_mul(ulong(I.tgid.z), P0.cz), w_mul(ulong(v171_m), P0.ldc)), ulong(v168_n))] = v154_acc[i169];
            }
        }
    }
}

struct head_bwd_b64_p0 {
    uint M;
    uint N;
    uint K;
    uint kc;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong ldc;
    ulong cz;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void head_bwd_b64(device const long *b_A [[buffer(0)]],
        device const long *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant head_bwd_b64_p0 &P0 [[buffer(3)]],
        device const long *b_S [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup float v172_Ap[1536];
    threadgroup float v173_Bs[2048];
    threadgroup float v174_F[4096];
    long v175_acc[16] = {};
    uint v176_t = I.lindex;
    uint v177_kb = w_mul(I.tgid.z, P0.kc);
    uint v178_ke = min(P0.K, w_add(v177_kb, P0.kc));
    uint v179_n0 = w_mul(I.tgid.x, uint(128));
    uint v180_bad = uint(0);
    uint v181_k0 = v177_kb;
    while (true) {
        if (!((v181_k0 < v178_ke))) break;
        const uint t182 = f_bwd_load_a(b_A, b_S, v172_Ap, v181_k0, v178_ke, P0.M, P0.sam, P0.sak, I);
        v180_bad = (v180_bad | t182);
        uint v183_e = v176_t;
        while (true) {
            if (!((v183_e < uint(2048)))) break;
            uint v184_kk = w_floormod(v183_e, uint(16));
            uint v185_nn = w_floordiv(v183_e, uint(16));
            if ((P0.sbk != 1UL)) {
                v185_nn = w_floormod(v183_e, uint(128));
                v184_kk = w_floordiv(v183_e, uint(128));
            }
            uint v186_n = w_add(v179_n0, v185_nn);
            uint v187_k = w_add(v181_k0, v184_kk);
            float v188_b = float(as_type<float>(0u));
            if (bool(int((v186_n < P0.N)) & int((v187_k < v178_ke)))) {
                v188_b = w_i2f(b_B[w_add(w_mul(ulong(v187_k), P0.sbk), w_mul(ulong(v186_n), P0.sbn))]);
            }
            v173_Bs[w_add(w_mul(v184_kk, uint(128)), v185_nn)] = v188_b;
            v183_e = w_add(v183_e, uint(256));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_bwd_step(v172_Ap, v173_Bs, v174_F, v175_acc, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v181_k0 = w_add(v181_k0, uint(16));
    }
    if ((v180_bad != uint(0))) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], v180_bad, memory_order_relaxed);
    }
    uint v189_n = w_add(w_add(v179_n0, w_mul(w_floormod(I.sg, uint(4)), uint(32))), I.lane);
    if ((v189_n < P0.N)) {
        const uint hi191 = uint(16);
        _Pragma("unroll")
        for (uint i190 = uint(uint(0)); i190 < hi191; i190 = i190 + uint(1)) {
            uint v192_m = w_add(w_add(w_mul(I.tgid.y, uint(32)), w_mul(w_floordiv(I.sg, uint(4)), uint(16))), i190);
            if ((v192_m < P0.M)) {
                b_C[w_add(w_add(w_mul(ulong(I.tgid.z), P0.cz), w_mul(ulong(v192_m), P0.ldc)), ulong(v189_n))] = v175_acc[i190];
            }
        }
    }
}

struct head_sum_p0 {
    uint n;
    uint splits;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void head_sum(device const long *b_P [[buffer(0)]],
        device long *b_C [[buffer(1)]],
        constant head_sum_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v193_i = I.gid.x;
    if ((v193_i >= P0.n)) {
        return;
    }
    long v194_s = long(long(0L));
    const uint hi196 = P0.splits;
    for (uint i195 = uint(uint(0)); i195 < hi196; i195 = i195 + uint(1)) {
        v194_s = w_add(v194_s, b_P[w_add(w_mul(ulong(i195), ulong(P0.n)), ulong(v193_i))]);
    }
    b_C[v193_i] = v194_s;
}
