// Generated from tern/gpu/imma.tern by `uv run python -m tern.gpuk_msl tern/gpu/imma.tern` (tern/gpuk_msl.py). Do not edit.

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

struct mma_to_half_p0 {
    uint R;
    uint L;
    uint Rp;
    uint Lp;
    int lo;
    int pad;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void mma_to_half(device const long *b_src [[buffer(0)]],
        device half *b_dst [[buffer(1)]],
        device atomic_uint *b_flag [[buffer(2)]],
        constant mma_to_half_p0 &P0 [[buffer(3)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v1_c0 = w_mul(I.gid.x, uint(4));
    uint v2_r = I.gid.y;
    if (bool(int((v1_c0 >= P0.Lp)) | int((v2_r >= P0.Rp)))) {
        return;
    }
    bool v3_bad = false;
    const uint hi5 = uint(4);
    _Pragma("unroll")
    for (uint i4 = uint(uint(0)); i4 < hi5; i4 = i4 + uint(1)) {
        uint v6_c = w_add(v1_c0, i4);
        half v7_v = half(as_type<float>(0u));
        if (bool(int((v2_r < P0.R)) & int((v6_c < P0.L)))) {
            long v8_x = b_src[w_add(w_mul(ulong(v2_r), ulong(P0.L)), ulong(v6_c))];
            if (bool(int((v8_x < long(P0.lo))) | int((v8_x > long(127L))))) {
                v3_bad = true;
            }
            v7_v = half(w_i2f(min(max(v8_x, long(-128L)), long(127L))));
        }
        b_dst[w_add(w_mul(ulong(v2_r), ulong(P0.Lp)), ulong(v6_c))] = v7_v;
    }
    if (v3_bad) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], uint(1), memory_order_relaxed);
    }
}

struct mma_trits_p0 {
    uint rows;
    uint cols;
    uint groups;
    uint trans;
    uint Kp;
    uint Np;
    uint pad0;
    uint pad1;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void mma_trits(device const uchar *b_idx [[buffer(0)]],
        device half *b_dst [[buffer(1)]],
        constant mma_trits_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v9_n = I.gid.x;
    uint v10_k = I.gid.y;
    if (bool(int((v9_n >= P0.Np)) | int((v10_k >= P0.Kp)))) {
        return;
    }
    uint v11_r = ((P0.trans != uint(0)) ? v9_n : v10_k);
    uint v12_c = ((P0.trans != uint(0)) ? v10_k : v9_n);
    half v13_v = half(as_type<float>(0u));
    if (bool(int((v11_r < P0.rows)) & int((v12_c < P0.cols)))) {
        uint v14_e = uint(b_idx[w_add(w_mul(w_add(w_mul(ulong(w_floordiv(v11_r, uint(64))), ulong(P0.groups)), ulong(w_floordiv(v12_c, uint(3)))), 64UL), ulong(w_floormod(v11_r, uint(64))))]);
        uint v15_q = w_floormod(v12_c, uint(3));
        uint v16_d = ((v15_q == uint(0)) ? w_floormod(v14_e, uint(3)) : ((v15_q == uint(1)) ? w_floormod(w_floordiv(v14_e, uint(3)), uint(3)) : w_floordiv(v14_e, uint(9))));
        v13_v = half(float(w_sub(int(v16_d), int(1))));
    }
    b_dst[w_add(w_mul(ulong(v10_k), ulong(P0.Np)), ulong(v9_n))] = v13_v;
}

inline void f_mma_tiles(device const half *a_A, device const half *a_B, threadgroup half *a_As, threadgroup half *a_Bs, thread simdgroup_float8x8 *a_cs, thread simdgroup_half8x8 *a_am, thread simdgroup_half8x8 *a_bm, thread uint *a_acc, bool a_akm, uint a_slices, uint a_flush, uint a_lda, uint a_ldb, uint a_kc, thread const tern_ids &I) {
    uint v17_t = I.lindex;
    uint v18_sg = I.sg;
    uint v19_m0 = w_mul(I.tgid.y, uint(64));
    uint v20_n0 = w_mul(I.tgid.x, uint(64));
    uint v21_sm = w_mul(w_floordiv(v18_sg, uint(2)), uint(32));
    uint v22_sn = w_mul(w_floormod(v18_sg, uint(2)), uint(32));
    uint v23_s0 = w_mul(I.tgid.z, a_kc);
    uint v24_s1 = min(a_slices, w_add(v23_s0, a_kc));
    uint v25_run = uint(0);
    const uint hi27 = v24_s1;
    for (uint i26 = v23_s0; i26 < hi27; i26 = i26 + uint(1)) {
        uint v28_k0 = w_mul(i26, uint(32));
        uint v29_e = v17_t;
        while (true) {
            if (!((v29_e < uint(256)))) break;
            ulong v30_ao = w_add(w_mul(ulong(w_add(v19_m0, w_floordiv(v29_e, uint(4)))), ulong(a_lda)), ulong(w_add(v28_k0, w_mul(uint(8), w_floormod(v29_e, uint(4))))));
            if (a_akm) {
                v30_ao = w_add(w_mul(ulong(w_add(v28_k0, w_floordiv(v29_e, uint(8)))), ulong(a_lda)), ulong(w_add(v19_m0, w_mul(uint(8), w_floormod(v29_e, uint(8))))));
            }
            ulong v31_bo = w_add(w_mul(ulong(w_add(v28_k0, w_floordiv(v29_e, uint(8)))), ulong(a_ldb)), ulong(w_add(v20_n0, w_mul(uint(8), w_floormod(v29_e, uint(8))))));
            const uint hi33 = uint(8);
            _Pragma("unroll")
            for (uint i32 = uint(uint(0)); i32 < hi33; i32 = i32 + uint(1)) {
                a_As[w_add(w_mul(uint(8), v29_e), i32)] = a_A[w_add(v30_ao, ulong(i32))];
                a_Bs[w_add(w_mul(uint(8), v29_e), i32)] = a_B[w_add(v31_bo, ulong(i32))];
            }
            v29_e = w_add(v29_e, uint(128));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi35 = uint(4);
        _Pragma("unroll")
        for (uint i34 = uint(uint(0)); i34 < hi35; i34 = i34 + uint(1)) {
            const uint hi37 = uint(4);
            _Pragma("unroll")
            for (uint i36 = uint(uint(0)); i36 < hi37; i36 = i36 + uint(1)) {
                if (a_akm) {
                    simdgroup_half8x8 t38;
                    simdgroup_load(t38, a_As + w_add(w_add(w_mul(w_mul(uint(8), i34), uint(64)), v21_sm), w_mul(uint(8), i36)), uint(64), ulong2(0, 0), true);
                    a_am[i36] = t38;
                } else {
                    simdgroup_half8x8 t39;
                    simdgroup_load(t39, a_As + w_add(w_mul(w_add(v21_sm, w_mul(uint(8), i36)), uint(32)), w_mul(uint(8), i34)), uint(32));
                    a_am[i36] = t39;
                }
            }
            const uint hi41 = uint(4);
            _Pragma("unroll")
            for (uint i40 = uint(uint(0)); i40 < hi41; i40 = i40 + uint(1)) {
                simdgroup_half8x8 t42;
                simdgroup_load(t42, a_Bs + w_add(w_add(w_mul(w_mul(uint(8), i34), uint(64)), v22_sn), w_mul(uint(8), i40)), uint(64));
                a_bm[i40] = t42;
            }
            const uint hi44 = uint(4);
            _Pragma("unroll")
            for (uint i43 = uint(uint(0)); i43 < hi44; i43 = i43 + uint(1)) {
                const uint hi46 = uint(4);
                _Pragma("unroll")
                for (uint i45 = uint(uint(0)); i45 < hi46; i45 = i45 + uint(1)) {
                    simdgroup_float8x8 t47;
                    simdgroup_multiply_accumulate(t47, a_am[i43], a_bm[i45], a_cs[w_add(w_mul(uint(4), i43), i45)]);
                    a_cs[w_add(w_mul(uint(4), i43), i45)] = t47;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v25_run = w_add(v25_run, uint(1));
        if (bool(int((v25_run == a_flush)) | int((w_add(i26, uint(1)) == v24_s1)))) {
            v25_run = uint(0);
            const uint hi49 = uint(16);
            _Pragma("unroll")
            for (uint i48 = uint(uint(0)); i48 < hi49; i48 = i48 + uint(1)) {
                const float t50 = a_cs[i48].thread_elements()[0];
                a_acc[w_mul(uint(2), i48)] = w_add(a_acc[w_mul(uint(2), i48)], uint(int(t50)));
                const float t51 = a_cs[i48].thread_elements()[1];
                a_acc[w_add(w_mul(uint(2), i48), uint(1))] = w_add(a_acc[w_add(w_mul(uint(2), i48), uint(1))], uint(int(t51)));
                const simdgroup_float8x8 t52 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                a_cs[i48] = t52;
            }
        }
    }
}

inline long f_rshr_u(long a_v, uint a_s, thread const tern_ids &I) {
    if ((a_s > uint(0))) {
        return w_shr(w_add(a_v, w_shl(long(long(1L)), ulong(w_sub(a_s, uint(1))))), ulong(a_s));
    }
    return a_v;
    return long(0L);
}

inline uint f_out_m(uint a_i, thread const tern_ids &I) {
    return w_add(w_add(w_add(w_mul(I.tgid.y, uint(64)), w_mul(w_floordiv(I.sg, uint(2)), uint(32))), w_mul(uint(8), a_i)), w_mat_row(I.lane));
    return uint(0);
}

inline uint f_out_n(uint a_j, uint a_e, thread const tern_ids &I) {
    return w_add(w_add(w_add(w_add(w_mul(I.tgid.x, uint(64)), w_mul(w_floormod(I.sg, uint(2)), uint(32))), w_mul(uint(8), a_j)), w_mat_col(I.lane)), a_e);
    return uint(0);
}

struct mma_i64_p0 {
    uint M;
    uint N;
    uint slices;
    uint flush;
    uint lda;
    uint ldb;
    uint kc;
    uint shift;
    ulong ldc;
    ulong cz;
    long scale;
    long lo;
    long hi;
    uint shift2;
    uint has_x;
};
[[max_total_threads_per_threadgroup(128)]]
kernel void mma_i64(device const half *b_A [[buffer(0)]],
        device const half *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant mma_i64_p0 &P0 [[buffer(3)]],
        device const long *b_U [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        device const long *b_X [[buffer(6)]],
        device const long *b_TAB [[buffer(7)]],
        device const long *b_C2 [[buffer(8)]],
        device atomic_uint *b_SAT [[buffer(9)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup half v53_As[2048];
    threadgroup half v54_Bs[2048];
    simdgroup_float8x8 v55_cs[16];
    for (uint k56 = 0; k56 < 16; k56++) v55_cs[k56] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_half8x8 v57_am[4];
    for (uint k58 = 0; k58 < 4; k58++) v57_am[k58] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    simdgroup_half8x8 v59_bm[4];
    for (uint k60 = 0; k60 < 4; k60++) v59_bm[k60] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    uint v61_acc[32] = {};
    f_mma_tiles(b_A, b_B, v53_As, v54_Bs, v55_cs, v57_am, v59_bm, v61_acc, false, P0.slices, P0.flush, P0.lda, P0.ldb, P0.kc, I);
    const uint hi63 = uint(4);
    _Pragma("unroll")
    for (uint i62 = uint(uint(0)); i62 < hi63; i62 = i62 + uint(1)) {
        const uint t65 = f_out_m(i62, I);
        uint v64_m = t65;
        if ((v64_m >= P0.M)) {
            break;
        }
        const uint hi67 = uint(4);
        _Pragma("unroll")
        for (uint i66 = uint(uint(0)); i66 < hi67; i66 = i66 + uint(1)) {
            const uint hi69 = uint(2);
            _Pragma("unroll")
            for (uint i68 = uint(uint(0)); i68 < hi69; i68 = i68 + uint(1)) {
                const uint t71 = f_out_n(i66, i68, I);
                uint v70_n = t71;
                if ((v70_n < P0.N)) {
                    b_C[w_add(w_mul(ulong(v64_m), P0.ldc), ulong(v70_n))] = long(int(v61_acc[w_add(w_mul(w_add(w_mul(uint(4), i62), i66), uint(2)), i68)]));
                }
            }
        }
    }
}

struct mma_i64_km_p0 {
    uint M;
    uint N;
    uint slices;
    uint flush;
    uint lda;
    uint ldb;
    uint kc;
    uint shift;
    ulong ldc;
    ulong cz;
    long scale;
    long lo;
    long hi;
    uint shift2;
    uint has_x;
};
[[max_total_threads_per_threadgroup(128)]]
kernel void mma_i64_km(device const half *b_A [[buffer(0)]],
        device const half *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant mma_i64_km_p0 &P0 [[buffer(3)]],
        device const long *b_U [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        device const long *b_X [[buffer(6)]],
        device const long *b_TAB [[buffer(7)]],
        device const long *b_C2 [[buffer(8)]],
        device atomic_uint *b_SAT [[buffer(9)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup half v72_As[2048];
    threadgroup half v73_Bs[2048];
    simdgroup_float8x8 v74_cs[16];
    for (uint k75 = 0; k75 < 16; k75++) v74_cs[k75] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_half8x8 v76_am[4];
    for (uint k77 = 0; k77 < 4; k77++) v76_am[k77] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    simdgroup_half8x8 v78_bm[4];
    for (uint k79 = 0; k79 < 4; k79++) v78_bm[k79] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    uint v80_acc[32] = {};
    f_mma_tiles(b_A, b_B, v72_As, v73_Bs, v74_cs, v76_am, v78_bm, v80_acc, true, P0.slices, P0.flush, P0.lda, P0.ldb, P0.kc, I);
    const uint hi82 = uint(4);
    _Pragma("unroll")
    for (uint i81 = uint(uint(0)); i81 < hi82; i81 = i81 + uint(1)) {
        const uint t84 = f_out_m(i81, I);
        uint v83_m = t84;
        if ((v83_m >= P0.M)) {
            break;
        }
        const uint hi86 = uint(4);
        _Pragma("unroll")
        for (uint i85 = uint(uint(0)); i85 < hi86; i85 = i85 + uint(1)) {
            const uint hi88 = uint(2);
            _Pragma("unroll")
            for (uint i87 = uint(uint(0)); i87 < hi88; i87 = i87 + uint(1)) {
                const uint t90 = f_out_n(i85, i87, I);
                uint v89_n = t90;
                if ((v89_n < P0.N)) {
                    b_C[w_add(w_mul(ulong(v83_m), P0.ldc), ulong(v89_n))] = long(int(v80_acc[w_add(w_mul(w_add(w_mul(uint(4), i81), i85), uint(2)), i87)]));
                }
            }
        }
    }
}

struct mma_part_km_p0 {
    uint M;
    uint N;
    uint slices;
    uint flush;
    uint lda;
    uint ldb;
    uint kc;
    uint shift;
    ulong ldc;
    ulong cz;
    long scale;
    long lo;
    long hi;
    uint shift2;
    uint has_x;
};
[[max_total_threads_per_threadgroup(128)]]
kernel void mma_part_km(device const half *b_A [[buffer(0)]],
        device const half *b_B [[buffer(1)]],
        device uint *b_C [[buffer(2)]],
        constant mma_part_km_p0 &P0 [[buffer(3)]],
        device const long *b_U [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        device const long *b_X [[buffer(6)]],
        device const long *b_TAB [[buffer(7)]],
        device const long *b_C2 [[buffer(8)]],
        device atomic_uint *b_SAT [[buffer(9)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup half v91_As[2048];
    threadgroup half v92_Bs[2048];
    simdgroup_float8x8 v93_cs[16];
    for (uint k94 = 0; k94 < 16; k94++) v93_cs[k94] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_half8x8 v95_am[4];
    for (uint k96 = 0; k96 < 4; k96++) v95_am[k96] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    simdgroup_half8x8 v97_bm[4];
    for (uint k98 = 0; k98 < 4; k98++) v97_bm[k98] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    uint v99_acc[32] = {};
    f_mma_tiles(b_A, b_B, v91_As, v92_Bs, v93_cs, v95_am, v97_bm, v99_acc, true, P0.slices, P0.flush, P0.lda, P0.ldb, P0.kc, I);
    ulong v100_base = w_mul(ulong(I.tgid.z), P0.cz);
    const uint hi102 = uint(4);
    _Pragma("unroll")
    for (uint i101 = uint(uint(0)); i101 < hi102; i101 = i101 + uint(1)) {
        const uint t104 = f_out_m(i101, I);
        uint v103_m = t104;
        if ((v103_m >= P0.M)) {
            break;
        }
        const uint hi106 = uint(4);
        _Pragma("unroll")
        for (uint i105 = uint(uint(0)); i105 < hi106; i105 = i105 + uint(1)) {
            const uint hi108 = uint(2);
            _Pragma("unroll")
            for (uint i107 = uint(uint(0)); i107 < hi108; i107 = i107 + uint(1)) {
                const uint t110 = f_out_n(i105, i107, I);
                uint v109_n = t110;
                if ((v109_n < P0.N)) {
                    b_C[w_add(w_add(v100_base, w_mul(ulong(v103_m), P0.ldc)), ulong(v109_n))] = v99_acc[w_add(w_mul(w_add(w_mul(uint(4), i101), i105), uint(2)), i107)];
                }
            }
        }
    }
}

inline long f_rescaled(uint a_acc, long a_cm, uint a_shift, long a_lo, long a_hi, thread const tern_ids &I) {
    const long t111 = f_rshr_u(w_mul(long(int(a_acc)), a_cm), a_shift, I);
    return min(max(t111, a_lo), a_hi);
    return long(0L);
}

inline bool f_acc_bad(uint a_acc, long a_bound, thread const tern_ids &I) {
    long v112_v = long(int(a_acc));
    return bool(int((v112_v >= a_bound)) | int((v112_v <= w_sub(long(0L), a_bound))));
    return false;
}

struct mma_rs_p0 {
    uint M;
    uint N;
    uint slices;
    uint flush;
    uint lda;
    uint ldb;
    uint kc;
    uint shift;
    ulong ldc;
    ulong cz;
    long scale;
    long lo;
    long hi;
    uint shift2;
    uint has_x;
};
[[max_total_threads_per_threadgroup(128)]]
kernel void mma_rs(device const half *b_A [[buffer(0)]],
        device const half *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant mma_rs_p0 &P0 [[buffer(3)]],
        device const long *b_U [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        device const long *b_X [[buffer(6)]],
        device const long *b_TAB [[buffer(7)]],
        device const long *b_C2 [[buffer(8)]],
        device atomic_uint *b_SAT [[buffer(9)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup half v113_As[2048];
    threadgroup half v114_Bs[2048];
    simdgroup_float8x8 v115_cs[16];
    for (uint k116 = 0; k116 < 16; k116++) v115_cs[k116] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_half8x8 v117_am[4];
    for (uint k118 = 0; k118 < 4; k118++) v117_am[k118] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    simdgroup_half8x8 v119_bm[4];
    for (uint k120 = 0; k120 < 4; k120++) v119_bm[k120] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    uint v121_acc[32] = {};
    f_mma_tiles(b_A, b_B, v113_As, v114_Bs, v115_cs, v117_am, v119_bm, v121_acc, false, P0.slices, P0.flush, P0.lda, P0.ldb, P0.kc, I);
    bool v122_bad = false;
    const uint hi124 = uint(4);
    _Pragma("unroll")
    for (uint i123 = uint(uint(0)); i123 < hi124; i123 = i123 + uint(1)) {
        const uint t126 = f_out_m(i123, I);
        uint v125_m = t126;
        if ((v125_m >= P0.M)) {
            break;
        }
        long v127_cm = w_mul(P0.scale, b_U[v125_m]);
        const uint hi129 = uint(4);
        _Pragma("unroll")
        for (uint i128 = uint(uint(0)); i128 < hi129; i128 = i128 + uint(1)) {
            const uint hi131 = uint(2);
            _Pragma("unroll")
            for (uint i130 = uint(uint(0)); i130 < hi131; i130 = i130 + uint(1)) {
                const uint t133 = f_out_n(i128, i130, I);
                uint v132_n = t133;
                uint v134_k = w_add(w_mul(w_add(w_mul(uint(4), i123), i128), uint(2)), i130);
                if ((v132_n < P0.N)) {
                    const bool t135 = f_acc_bad(v121_acc[v134_k], long(524288L), I);
                    if (t135) {
                        v122_bad = true;
                    }
                    const long t136 = f_rescaled(v121_acc[v134_k], v127_cm, P0.shift, P0.lo, P0.hi, I);
                    b_C[w_add(w_mul(ulong(v125_m), P0.ldc), ulong(v132_n))] = t136;
                }
            }
        }
    }
    if (v122_bad) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], uint(2), memory_order_relaxed);
    }
}

struct mma_rs_res_p0 {
    uint M;
    uint N;
    uint slices;
    uint flush;
    uint lda;
    uint ldb;
    uint kc;
    uint shift;
    ulong ldc;
    ulong cz;
    long scale;
    long lo;
    long hi;
    uint shift2;
    uint has_x;
};
[[max_total_threads_per_threadgroup(128)]]
kernel void mma_rs_res(device const half *b_A [[buffer(0)]],
        device const half *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant mma_rs_res_p0 &P0 [[buffer(3)]],
        device const long *b_U [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        device const long *b_X [[buffer(6)]],
        device const long *b_TAB [[buffer(7)]],
        device const long *b_C2 [[buffer(8)]],
        device atomic_uint *b_SAT [[buffer(9)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup half v137_As[2048];
    threadgroup half v138_Bs[2048];
    simdgroup_float8x8 v139_cs[16];
    for (uint k140 = 0; k140 < 16; k140++) v139_cs[k140] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_half8x8 v141_am[4];
    for (uint k142 = 0; k142 < 4; k142++) v141_am[k142] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    simdgroup_half8x8 v143_bm[4];
    for (uint k144 = 0; k144 < 4; k144++) v143_bm[k144] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    uint v145_acc[32] = {};
    f_mma_tiles(b_A, b_B, v137_As, v138_Bs, v139_cs, v141_am, v143_bm, v145_acc, false, P0.slices, P0.flush, P0.lda, P0.ldb, P0.kc, I);
    bool v146_bad = false;
    const uint hi148 = uint(4);
    _Pragma("unroll")
    for (uint i147 = uint(uint(0)); i147 < hi148; i147 = i147 + uint(1)) {
        const uint t150 = f_out_m(i147, I);
        uint v149_m = t150;
        if ((v149_m >= P0.M)) {
            break;
        }
        long v151_cm = w_mul(P0.scale, b_U[v149_m]);
        const uint hi153 = uint(4);
        _Pragma("unroll")
        for (uint i152 = uint(uint(0)); i152 < hi153; i152 = i152 + uint(1)) {
            const uint hi155 = uint(2);
            _Pragma("unroll")
            for (uint i154 = uint(uint(0)); i154 < hi155; i154 = i154 + uint(1)) {
                const uint t157 = f_out_n(i152, i154, I);
                uint v156_n = t157;
                uint v158_k = w_add(w_mul(w_add(w_mul(uint(4), i147), i152), uint(2)), i154);
                if ((v156_n < P0.N)) {
                    const bool t159 = f_acc_bad(v145_acc[v158_k], long(524288L), I);
                    if (t159) {
                        v146_bad = true;
                    }
                    ulong v160_o = w_add(w_mul(ulong(v149_m), P0.ldc), ulong(v156_n));
                    const long t161 = f_rescaled(v145_acc[v158_k], v151_cm, P0.shift, P0.lo, P0.hi, I);
                    b_C[v160_o] = min(max(w_add(b_X[v160_o], t161), long(-2147483648L)), long(2147483647L));
                }
            }
        }
    }
    if (v146_bad) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], uint(2), memory_order_relaxed);
    }
}

struct mma_rs_glu_p0 {
    uint M;
    uint N;
    uint slices;
    uint flush;
    uint lda;
    uint ldb;
    uint kc;
    uint shift;
    ulong ldc;
    ulong cz;
    long scale;
    long lo;
    long hi;
    uint shift2;
    uint has_x;
};
[[max_total_threads_per_threadgroup(128)]]
kernel void mma_rs_glu(device const half *b_A [[buffer(0)]],
        device const half *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant mma_rs_glu_p0 &P0 [[buffer(3)]],
        device const long *b_U [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        device const long *b_X [[buffer(6)]],
        device const long *b_TAB [[buffer(7)]],
        device long *b_C2 [[buffer(8)]],
        device atomic_uint *b_SAT [[buffer(9)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup half v162_As[2048];
    threadgroup half v163_Bs[2048];
    simdgroup_float8x8 v164_cs[16];
    for (uint k165 = 0; k165 < 16; k165++) v164_cs[k165] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_half8x8 v166_am[4];
    for (uint k167 = 0; k167 < 4; k167++) v166_am[k167] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    simdgroup_half8x8 v168_bm[4];
    for (uint k169 = 0; k169 < 4; k169++) v168_bm[k169] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    uint v170_acc[32] = {};
    f_mma_tiles(b_A, b_B, v162_As, v163_Bs, v164_cs, v166_am, v168_bm, v170_acc, false, P0.slices, P0.flush, P0.lda, P0.ldb, P0.kc, I);
    bool v171_bad = false;
    const uint hi173 = uint(4);
    _Pragma("unroll")
    for (uint i172 = uint(uint(0)); i172 < hi173; i172 = i172 + uint(1)) {
        const uint t175 = f_out_m(i172, I);
        uint v174_m = t175;
        if ((v174_m >= P0.M)) {
            break;
        }
        long v176_cm = w_mul(P0.scale, b_U[v174_m]);
        const uint hi178 = uint(4);
        _Pragma("unroll")
        for (uint i177 = uint(uint(0)); i177 < hi178; i177 = i177 + uint(1)) {
            const uint hi180 = uint(2);
            _Pragma("unroll")
            for (uint i179 = uint(uint(0)); i179 < hi180; i179 = i179 + uint(1)) {
                const uint t182 = f_out_n(i177, i179, I);
                uint v181_n = t182;
                uint v183_k = w_add(w_mul(w_add(w_mul(uint(4), i172), i177), uint(2)), i179);
                if ((v181_n < P0.N)) {
                    const bool t184 = f_acc_bad(v170_acc[v183_k], long(524288L), I);
                    if (t184) {
                        v171_bad = true;
                    }
                    ulong v185_o = w_add(w_mul(ulong(v174_m), P0.ldc), ulong(v181_n));
                    const long t187 = f_rescaled(v170_acc[v183_k], v176_cm, P0.shift, P0.lo, P0.hi, I);
                    long v186_v = t187;
                    b_C[v185_o] = v186_v;
                    long v188_g = b_TAB[w_add(min(max(b_X[v185_o], long(-32768L)), long(32767L)), long(32768L))];
                    const long t189 = f_rshr_u(w_mul(v188_g, v186_v), P0.shift2, I);
                    b_C2[v185_o] = min(max(t189, long(-2147483648L)), long(2147483647L));
                }
            }
        }
    }
    if (v171_bad) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], uint(2), memory_order_relaxed);
    }
}

struct mma_er_p0 {
    uint M;
    uint N;
    uint slices;
    uint flush;
    uint lda;
    uint ldb;
    uint kc;
    uint shift;
    ulong ldc;
    ulong cz;
    long scale;
    long lo;
    long hi;
    uint shift2;
    uint has_x;
};
[[max_total_threads_per_threadgroup(128)]]
kernel void mma_er(device const half *b_A [[buffer(0)]],
        device const half *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant mma_er_p0 &P0 [[buffer(3)]],
        device const long *b_U [[buffer(4)]],
        device atomic_uint *b_flag [[buffer(5)]],
        device const long *b_X [[buffer(6)]],
        device const long *b_TAB [[buffer(7)]],
        device const long *b_C2 [[buffer(8)]],
        device atomic_uint *b_SAT [[buffer(9)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup half v190_As[2048];
    threadgroup half v191_Bs[2048];
    simdgroup_float8x8 v192_cs[16];
    for (uint k193 = 0; k193 < 16; k193++) v192_cs[k193] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_half8x8 v194_am[4];
    for (uint k195 = 0; k195 < 4; k195++) v194_am[k195] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    simdgroup_half8x8 v196_bm[4];
    for (uint k197 = 0; k197 < 4; k197++) v196_bm[k197] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    uint v198_acc[32] = {};
    f_mma_tiles(b_A, b_B, v190_As, v191_Bs, v192_cs, v194_am, v196_bm, v198_acc, false, P0.slices, P0.flush, P0.lda, P0.ldb, P0.kc, I);
    bool v199_bad = false;
    uint v200_nsat = uint(0);
    long v201_I32 = long(long(2147483647L));
    const uint hi203 = uint(4);
    _Pragma("unroll")
    for (uint i202 = uint(uint(0)); i202 < hi203; i202 = i202 + uint(1)) {
        const uint t205 = f_out_m(i202, I);
        uint v204_m = t205;
        if ((v204_m >= P0.M)) {
            break;
        }
        long v206_cm = b_U[v204_m];
        const uint hi208 = uint(4);
        _Pragma("unroll")
        for (uint i207 = uint(uint(0)); i207 < hi208; i207 = i207 + uint(1)) {
            const uint hi210 = uint(2);
            _Pragma("unroll")
            for (uint i209 = uint(uint(0)); i209 < hi210; i209 = i209 + uint(1)) {
                const uint t212 = f_out_n(i207, i209, I);
                uint v211_n = t212;
                uint v213_k = w_add(w_mul(w_add(w_mul(uint(4), i202), i207), uint(2)), i209);
                if ((v211_n < P0.N)) {
                    const bool t214 = f_acc_bad(v198_acc[v213_k], long(4194304L), I);
                    if (t214) {
                        v199_bad = true;
                    }
                    ulong v215_o = w_add(w_mul(ulong(v204_m), P0.ldc), ulong(v211_n));
                    const long t217 = f_rshr_u(w_mul(long(int(v198_acc[v213_k])), v206_cm), uint(16), I);
                    long v216_v = t217;
                    if (bool(int((v216_v > v201_I32)) | int((v216_v < w_sub(long(0L), v201_I32))))) {
                        v200_nsat = w_add(v200_nsat, uint(1));
                    }
                    v216_v = min(max(v216_v, w_sub(long(0L), v201_I32)), v201_I32);
                    if ((P0.has_x != uint(0))) {
                        v216_v = w_add(v216_v, b_X[v215_o]);
                        if (bool(int((v216_v > v201_I32)) | int((v216_v < w_sub(long(0L), v201_I32))))) {
                            v200_nsat = w_add(v200_nsat, uint(1));
                        }
                        v216_v = min(max(v216_v, w_sub(long(0L), v201_I32)), v201_I32);
                    }
                    b_C[v215_o] = v216_v;
                }
            }
        }
    }
    if (v199_bad) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], uint(2), memory_order_relaxed);
    }
    if ((v200_nsat != uint(0))) {
        atomic_fetch_add_explicit(&b_SAT[uint(0)], v200_nsat, memory_order_relaxed);
    }
}

struct mma_sum_p0 {
    uint n;
    uint parts;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void mma_sum(device const uint *b_P [[buffer(0)]],
        device long *b_C [[buffer(1)]],
        constant mma_sum_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v218_i = I.gid.x;
    if ((v218_i >= P0.n)) {
        return;
    }
    uint v219_s = uint(0);
    const uint hi221 = P0.parts;
    for (uint i220 = uint(uint(0)); i220 < hi221; i220 = i220 + uint(1)) {
        v219_s = w_add(v219_s, b_P[w_add(w_mul(ulong(i220), ulong(P0.n)), ulong(v218_i))]);
    }
    b_C[v218_i] = long(int(v219_s));
}

inline uint f_lowbias32(uint a_v, thread const tern_ids &I) {
    uint v222_x = (a_v ^ w_shr(a_v, ulong(uint(16))));
    v222_x = w_mul(v222_x, uint(2146121005));
    v222_x = (v222_x ^ w_shr(v222_x, ulong(uint(15))));
    v222_x = w_mul(v222_x, uint(2221713035));
    return (v222_x ^ w_shr(v222_x, ulong(uint(16))));
    return uint(0);
}

inline uint f_bitlen64(ulong a_a, thread const tern_ids &I) {
    if ((a_a == 0UL)) {
        return uint(0);
    }
    return w_sub(uint(64), uint(w_clz(a_a)));
    return uint(0);
}

inline long f_q8(long a_x, long a_mm, uint a_r, device atomic_uint *_ferr, thread const tern_ids &I) {
    if ((a_mm <= long(0L))) {
        atomic_fetch_or_explicit(&_ferr[0], 2147483648u, memory_order_relaxed);
        atomic_fetch_max_explicit(&_ferr[3], uint(41), memory_order_relaxed);
        return long(0L);
    }
    long v223_v = w_mul(w_abs(a_x), long(127L));
    long v224_q0 = w_f2i((w_i2f(v223_v) / w_i2f(a_mm)));
    long v225_rem = w_sub(v223_v, w_mul(v224_q0, a_mm));
    while (true) {
        if (!((v225_rem < long(0L)))) break;
        v224_q0 = w_sub(v224_q0, long(1L));
        v225_rem = w_add(v225_rem, a_mm);
    }
    while (true) {
        if (!((v225_rem >= a_mm))) break;
        v224_q0 = w_add(v224_q0, long(1L));
        v225_rem = w_sub(v225_rem, a_mm);
    }
    long v226_q = w_add(v224_q0, ((w_mul(long(a_r), a_mm) < w_shl(v225_rem, ulong(long(32L)))) ? long(1L) : long(0L)));
    return ((a_x < long(0L)) ? w_sub(long(0L), v226_q) : v226_q);
    return long(0L);
}

struct qe_rows_p0 {
    uint T;
    uint n;
    uint Lp;
    uint Rp;
    uint key_dx;
    uint key_dw;
    uint dw;
    uint pad;
    long ws;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void qe_rows(device const long *b_E [[buffer(0)]],
        device const long *b_A [[buffer(1)]],
        device long *b_ST [[buffer(2)]],
        device atomic_uint *b_flag [[buffer(3)]],
        constant qe_rows_p0 &P0 [[buffer(4)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v227_t = w_add(w_mul(I.tgid.x, uint(8)), I.sg);
    if ((v227_t >= P0.T)) {
        return;
    }
    uint v228_pos = uint(0);
    uint v229_neg = uint(0);
    bool v230_bad = false;
    long v231_L = w_shl(long(long(1L)), ulong(long(31L)));
    uint v232_i = I.lane;
    while (true) {
        if (!((v232_i < P0.n))) break;
        long v233_v = b_E[w_add(w_mul(ulong(v227_t), ulong(P0.n)), ulong(v232_i))];
        if (bool(int((v233_v >= v231_L)) | int((v233_v <= w_sub(long(0L), v231_L))))) {
            v230_bad = true;
        }
        uint v234_av = uint(min(w_abs(v233_v), v231_L));
        if ((v233_v > long(0L))) {
            v228_pos = max(v228_pos, v234_av);
        } else {
            v229_neg = max(v229_neg, v234_av);
        }
        v232_i = w_add(v232_i, uint(32));
    }
    if (v230_bad) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], uint(4), memory_order_relaxed);
    }
    const uint t235 = simd_max(v228_pos);
    v228_pos = t235;
    const uint t236 = simd_max(v229_neg);
    v229_neg = t236;
    if ((I.lane == uint(0))) {
        long v237_mt = long(max(v228_pos, v229_neg));
        long v238_a = long(long(0L));
        if ((P0.dw != uint(0))) {
            v238_a = b_A[v227_t];
        }
        b_ST[v227_t] = v237_mt;
        b_ST[w_add(P0.T, v227_t)] = w_quot(w_add(w_mul(P0.ws, v237_mt), long(16256L)), long(32512L));
        b_ST[w_add(w_mul(uint(2), P0.T), v227_t)] = w_mul(v238_a, long(v228_pos));
        b_ST[w_add(w_mul(uint(3), P0.T), v227_t)] = w_mul(v238_a, long(v229_neg));
    }
}

struct qe_global_p0 {
    uint T;
    uint n;
    uint Lp;
    uint Rp;
    uint key_dx;
    uint key_dw;
    uint dw;
    uint pad;
    long ws;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void qe_global(device const long *b_ST [[buffer(0)]],
        device long *b_G [[buffer(1)]],
        constant qe_global_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup ulong v239_sp[256];
    threadgroup ulong v240_sq[256];
    uint v241_tid = I.lindex;
    ulong v242_up = ulong(0UL);
    ulong v243_un = ulong(0UL);
    uint v244_t = v241_tid;
    while (true) {
        if (!((v244_t < P0.T))) break;
        v242_up = max(v242_up, ulong(b_ST[w_add(w_mul(uint(2), P0.T), v244_t)]));
        v243_un = max(v243_un, ulong(b_ST[w_add(w_mul(uint(3), P0.T), v244_t)]));
        v244_t = w_add(v244_t, uint(256));
    }
    v239_sp[v241_tid] = v242_up;
    v240_sq[v241_tid] = v243_un;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v245_s = uint(128);
    while (true) {
        if (!((v245_s > uint(0)))) break;
        if ((v241_tid < v245_s)) {
            v239_sp[v241_tid] = max(v239_sp[v241_tid], v239_sp[w_add(v241_tid, v245_s)]);
            v240_sq[v241_tid] = max(v240_sq[v241_tid], v240_sq[w_add(v241_tid, v245_s)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v245_s = w_shr(v245_s, ulong(uint(1)));
    }
    if ((v241_tid == uint(0))) {
        v242_up = v239_sp[uint(0)];
        v243_un = v240_sq[uint(0)];
        const uint t247 = f_bitlen64(max(v242_up, v243_un), I);
        uint v246_b = t247;
        uint v248_k = ((v246_b > uint(30)) ? w_sub(v246_b, uint(30)) : uint(0));
        b_G[uint(0)] = long(v248_k);
        const long t249 = f_rshr_u(long(v242_up), v248_k, I);
        const long t250 = f_rshr_u(w_sub(long(0L), long(v243_un)), v248_k, I);
        b_G[uint(1)] = max(max(t249, w_sub(long(0L), t250)), long(1L));
    }
}

struct qe_quant_p0 {
    uint T;
    uint n;
    uint Lp;
    uint Rp;
    uint key_dx;
    uint key_dw;
    uint dw;
    uint pad;
    long ws;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void qe_quant(device const long *b_E [[buffer(0)]],
        device const long *b_A [[buffer(1)]],
        device const long *b_ST [[buffer(2)]],
        device const long *b_G [[buffer(3)]],
        device half *b_QX [[buffer(4)]],
        device half *b_QW [[buffer(5)]],
        constant qe_quant_p0 &P0 [[buffer(6)]],
        device atomic_uint *_ferr [[buffer(30)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v251_i0 = w_mul(I.gid.x, uint(4));
    uint v252_t = I.gid.y;
    if (bool(int((v251_i0 >= P0.Lp)) | int((v252_t >= P0.Rp)))) {
        return;
    }
    long v253_mm = long(long(1L));
    long v254_a = long(long(0L));
    long v255_mw = long(long(1L));
    uint v256_k = uint(0);
    if ((v252_t < P0.T)) {
        v253_mm = max(b_ST[v252_t], long(1L));
        if ((P0.dw != uint(0))) {
            v254_a = b_A[v252_t];
            v255_mw = b_G[uint(1)];
            v256_k = uint(b_G[uint(0)]);
        }
    }
    const uint hi258 = uint(4);
    _Pragma("unroll")
    for (uint i257 = uint(uint(0)); i257 < hi258; i257 = i257 + uint(1)) {
        uint v259_i = w_add(v251_i0, i257);
        half v260_qx = half(as_type<float>(0u));
        half v261_qw = half(as_type<float>(0u));
        if (bool(int((v252_t < P0.T)) & int((v259_i < P0.n)))) {
            uint v262_idx = w_add(w_mul(v252_t, P0.n), v259_i);
            long v263_e = b_E[w_add(w_mul(ulong(v252_t), ulong(P0.n)), ulong(v259_i))];
            const uint t264 = f_lowbias32(w_add(v262_idx, P0.key_dx), I);
            const long t265 = f_q8(v263_e, v253_mm, t264, _ferr, I);
            v260_qx = half(w_i2f(t265));
            if ((P0.dw != uint(0))) {
                const long t266 = f_rshr_u(w_mul(v263_e, v254_a), v256_k, I);
                const uint t267 = f_lowbias32(w_add(v262_idx, P0.key_dw), I);
                const long t268 = f_q8(t266, v255_mw, t267, _ferr, I);
                v261_qw = half(w_i2f(t268));
            }
        }
        ulong v269_o = w_add(w_mul(ulong(v252_t), ulong(P0.Lp)), ulong(v259_i));
        b_QX[v269_o] = v260_qx;
        if ((P0.dw != uint(0))) {
            b_QW[v269_o] = v261_qw;
        }
    }
}
