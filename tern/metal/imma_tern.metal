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
    for (uint i4 = uint(uint(0)); i4 < hi5; i4 = i4 + uint(1)) {
        uint v6_c = w_add(v1_c0, i4);
        half v7_v = half(as_type<float>(0u));
        if (bool(int((v2_r < P0.R)) & int((v6_c < P0.L)))) {
            long v8_x = b_src[w_add(w_mul(ulong(v2_r), ulong(P0.L)), ulong(v6_c))];
            if (bool(int((v8_x < long(P0.lo))) | int((v8_x > long(127L))))) {
                v3_bad = true;
            }
            v7_v = half(float(min(max(v8_x, long(-128L)), long(127L))));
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

inline long f_rshr_u(long a_v, uint a_s, thread const tern_ids &I) {
    if ((a_s > uint(0))) {
        return w_shr(w_add(a_v, w_shl(long(long(1L)), ulong(w_sub(a_s, uint(1))))), ulong(a_s));
    }
    return a_v;
    return long(0L);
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
    threadgroup half v17_As[2048];
    threadgroup half v18_Bs[2048];
    simdgroup_float8x8 v19_cs[16];
    for (uint k20 = 0; k20 < 16; k20++) v19_cs[k20] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_half8x8 v21_am[4];
    for (uint k22 = 0; k22 < 4; k22++) v21_am[k22] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    simdgroup_half8x8 v23_bm[4];
    for (uint k24 = 0; k24 < 4; k24++) v23_bm[k24] = make_filled_simdgroup_matrix<half, 8, 8>(0);
    uint v25_acc[32] = {};
    uint v26_t = I.lindex;
    uint v27_sg = I.sg;
    uint v28_m0 = w_mul(I.tgid.y, uint(64));
    uint v29_n0 = w_mul(I.tgid.x, uint(64));
    uint v30_sm = w_mul(w_floordiv(v27_sg, uint(2)), uint(32));
    uint v31_sn = w_mul(w_floormod(v27_sg, uint(2)), uint(32));
    uint v32_s0 = w_mul(I.tgid.z, P0.kc);
    uint v33_s1 = min(P0.slices, w_add(v32_s0, P0.kc));
    uint v34_run = uint(0);
    const uint hi36 = v33_s1;
    for (uint i35 = v32_s0; i35 < hi36; i35 = i35 + uint(1)) {
        uint v37_k0 = w_mul(i35, uint(32));
        uint v38_e = v26_t;
        while (true) {
            if (!((v38_e < uint(256)))) break;
            ulong v39_ao = w_add(w_mul(ulong(w_add(v28_m0, w_floordiv(v38_e, uint(4)))), ulong(P0.lda)), ulong(w_add(v37_k0, w_mul(uint(8), w_floormod(v38_e, uint(4))))));
            ulong v40_bo = w_add(w_mul(ulong(w_add(v37_k0, w_floordiv(v38_e, uint(8)))), ulong(P0.ldb)), ulong(w_add(v29_n0, w_mul(uint(8), w_floormod(v38_e, uint(8))))));
            const uint hi42 = uint(8);
            for (uint i41 = uint(uint(0)); i41 < hi42; i41 = i41 + uint(1)) {
                v17_As[w_add(w_mul(uint(8), v38_e), i41)] = b_A[w_add(v39_ao, ulong(i41))];
                v18_Bs[w_add(w_mul(uint(8), v38_e), i41)] = b_B[w_add(v40_bo, ulong(i41))];
            }
            v38_e = w_add(v38_e, uint(128));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi44 = uint(4);
        for (uint i43 = uint(uint(0)); i43 < hi44; i43 = i43 + uint(1)) {
            const uint hi46 = uint(4);
            for (uint i45 = uint(uint(0)); i45 < hi46; i45 = i45 + uint(1)) {
                simdgroup_half8x8 t47;
                simdgroup_load(t47, v17_As + w_add(w_mul(w_add(v30_sm, w_mul(uint(8), i45)), uint(32)), w_mul(uint(8), i43)), uint(32));
                v21_am[i45] = t47;
            }
            const uint hi49 = uint(4);
            for (uint i48 = uint(uint(0)); i48 < hi49; i48 = i48 + uint(1)) {
                simdgroup_half8x8 t50;
                simdgroup_load(t50, v18_Bs + w_add(w_add(w_mul(w_mul(uint(8), i43), uint(64)), v31_sn), w_mul(uint(8), i48)), uint(64));
                v23_bm[i48] = t50;
            }
            const uint hi52 = uint(4);
            for (uint i51 = uint(uint(0)); i51 < hi52; i51 = i51 + uint(1)) {
                const uint hi54 = uint(4);
                for (uint i53 = uint(uint(0)); i53 < hi54; i53 = i53 + uint(1)) {
                    simdgroup_float8x8 t55;
                    simdgroup_multiply_accumulate(t55, v21_am[i51], v23_bm[i53], v19_cs[w_add(w_mul(uint(4), i51), i53)]);
                    v19_cs[w_add(w_mul(uint(4), i51), i53)] = t55;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v34_run = w_add(v34_run, uint(1));
        if (bool(int((v34_run == P0.flush)) | int((w_add(i35, uint(1)) == v33_s1)))) {
            v34_run = uint(0);
            const uint hi57 = uint(16);
            for (uint i56 = uint(uint(0)); i56 < hi57; i56 = i56 + uint(1)) {
                const float t58 = v19_cs[i56].thread_elements()[0];
                v25_acc[w_mul(uint(2), i56)] = w_add(v25_acc[w_mul(uint(2), i56)], uint(int(t58)));
                const float t59 = v19_cs[i56].thread_elements()[1];
                v25_acc[w_add(w_mul(uint(2), i56), uint(1))] = w_add(v25_acc[w_add(w_mul(uint(2), i56), uint(1))], uint(int(t59)));
                const simdgroup_float8x8 t60 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                v19_cs[i56] = t60;
            }
        }
    }
    bool v61_bad = false;
    long v62_acc_max = w_shl(long(long(1L)), ulong(long(19L)));
    const uint hi64 = uint(4);
    for (uint i63 = uint(uint(0)); i63 < hi64; i63 = i63 + uint(1)) {
        uint v65_m = w_add(w_add(w_add(v28_m0, v30_sm), w_mul(uint(8), i63)), w_mat_row(I.lane));
        if ((v65_m >= P0.M)) {
            break;
        }
        long v66_cm = w_mul(P0.scale, b_U[v65_m]);
        const uint hi68 = uint(4);
        for (uint i67 = uint(uint(0)); i67 < hi68; i67 = i67 + uint(1)) {
            const uint hi70 = uint(2);
            for (uint i69 = uint(uint(0)); i69 < hi70; i69 = i69 + uint(1)) {
                uint v71_n = w_add(w_add(w_add(w_add(v29_n0, v31_sn), w_mul(uint(8), i67)), w_mat_col(I.lane)), i69);
                if ((v71_n >= P0.N)) {
                    continue;
                }
                long v72_v = long(int(v25_acc[w_add(w_mul(w_add(w_mul(uint(4), i63), i67), uint(2)), i69)]));
                if (bool(int((v72_v >= v62_acc_max)) | int((v72_v <= w_sub(long(0L), v62_acc_max))))) {
                    v61_bad = true;
                }
                const long t73 = f_rshr_u(w_mul(v72_v, v66_cm), P0.shift, I);
                b_C[w_add(w_mul(ulong(v65_m), P0.ldc), ulong(v71_n))] = min(max(t73, P0.lo), P0.hi);
            }
        }
    }
    if (v61_bad) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], uint(2), memory_order_relaxed);
    }
}
