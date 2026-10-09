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

inline void f_logits_acc(device const long *a_Q, device const char *a_E, threadgroup float *a_As, threadgroup float *a_Bs, threadgroup float *a_F, thread simdgroup_float8x8 *a_cs, thread simdgroup_float8x8 *a_am, thread simdgroup_float8x8 *a_bm, thread int *a_acc, uint a_N, uint a_V, uint a_D, thread const tern_ids &I) {
    uint v1_t = I.lindex;
    uint v2_sg = I.sg;
    uint v3_m0 = w_mul(I.tgid.y, uint(64));
    uint v4_n0 = w_mul(I.tgid.x, uint(64));
    uint v5_sm = w_mul(w_floordiv(v2_sg, uint(2)), uint(16));
    uint v6_sn = w_mul(w_floormod(v2_sg, uint(2)), uint(32));
    uint v7_k0 = uint(0);
    uint v8_slice = uint(0);
    while (true) {
        if (!((v7_k0 < a_D))) break;
        uint v9_e = v1_t;
        while (true) {
            if (!((v9_e < uint(1024)))) break;
            uint v10_kk = w_floormod(v9_e, uint(16));
            uint v11_mm = w_floordiv(v9_e, uint(16));
            uint v12_m = w_add(v3_m0, v11_mm);
            uint v13_k = w_add(v7_k0, v10_kk);
            float v14_a = float(as_type<float>(0u));
            if (bool(int((v12_m < a_N)) & int((v13_k < a_D)))) {
                v14_a = float(char(a_Q[w_add(w_mul(ulong(v12_m), ulong(a_D)), ulong(v13_k))]));
            }
            a_As[w_add(w_mul(v11_mm, uint(16)), v10_kk)] = v14_a;
            uint v15_n = w_add(v4_n0, v11_mm);
            float v16_b = float(as_type<float>(0u));
            if (bool(int((v15_n < a_V)) & int((v13_k < a_D)))) {
                v16_b = float(a_E[w_add(w_mul(ulong(v15_n), ulong(a_D)), ulong(v13_k))]);
            }
            a_Bs[w_add(w_mul(v10_kk, uint(64)), v11_mm)] = v16_b;
            v9_e = w_add(v9_e, uint(256));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi18 = uint(2);
        for (uint i17 = uint(uint(0)); i17 < hi18; i17 = i17 + uint(1)) {
            const uint hi20 = uint(2);
            for (uint i19 = uint(uint(0)); i19 < hi20; i19 = i19 + uint(1)) {
                simdgroup_float8x8 t21;
                simdgroup_load(t21, a_As + w_add(w_mul(w_add(v5_sm, w_mul(uint(8), i19)), uint(16)), w_mul(uint(8), i17)), uint(16));
                a_am[i19] = t21;
            }
            const uint hi23 = uint(4);
            for (uint i22 = uint(uint(0)); i22 < hi23; i22 = i22 + uint(1)) {
                simdgroup_float8x8 t24;
                simdgroup_load(t24, a_Bs + w_add(w_add(w_mul(w_mul(uint(8), i17), uint(64)), v6_sn), w_mul(uint(8), i22)), uint(64));
                a_bm[i22] = t24;
            }
            const uint hi26 = uint(2);
            for (uint i25 = uint(uint(0)); i25 < hi26; i25 = i25 + uint(1)) {
                const uint hi28 = uint(4);
                for (uint i27 = uint(uint(0)); i27 < hi28; i27 = i27 + uint(1)) {
                    simdgroup_float8x8 t29;
                    simdgroup_multiply_accumulate(t29, a_am[i25], a_bm[i27], a_cs[w_add(w_mul(uint(4), i25), i27)]);
                    a_cs[w_add(w_mul(uint(4), i25), i27)] = t29;
                }
            }
        }
        if (bool(int((w_floormod(v8_slice, uint(64)) == uint(63))) | int((w_add(v7_k0, uint(16)) >= a_D)))) {
            const uint hi31 = uint(2);
            for (uint i30 = uint(uint(0)); i30 < hi31; i30 = i30 + uint(1)) {
                const uint hi33 = uint(4);
                for (uint i32 = uint(uint(0)); i32 < hi33; i32 = i32 + uint(1)) {
                    simdgroup_store(a_cs[w_add(w_mul(uint(4), i30), i32)], a_F + w_add(w_add(w_mul(v2_sg, uint(512)), w_mul(w_mul(uint(8), i30), uint(32))), w_mul(uint(8), i32)), uint(32));
                    const simdgroup_float8x8 t34 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    a_cs[w_add(w_mul(uint(4), i30), i32)] = t34;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi36 = uint(16);
            for (uint i35 = uint(uint(0)); i35 < hi36; i35 = i35 + uint(1)) {
                a_acc[i35] = w_add(a_acc[i35], int(a_F[w_add(w_add(w_mul(v2_sg, uint(512)), w_mul(i35, uint(32))), I.lane)]));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v7_k0 = w_add(v7_k0, uint(16));
        v8_slice = w_add(v8_slice, uint(1));
    }
}

inline long f_logit_value(int a_acc, long a_es, long a_a, thread const tern_ids &I) {
    const long t38 = f_rshr_u(w_mul(a_es, a_a), uint(24), I);
    long v37_k = t38;
    const long t39 = f_rshr_u(w_mul(long(a_acc), v37_k), uint(16), I);
    return min(max(t39, long(-2147483648L)), long(2147483647L));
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
    threadgroup float v40_As[1024];
    threadgroup float v41_Bs[1024];
    threadgroup float v42_F[4096];
    simdgroup_float8x8 v43_cs[8];
    for (uint k44 = 0; k44 < 8; k44++) v43_cs[k44] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v45_am[2];
    for (uint k46 = 0; k46 < 2; k46++) v45_am[k46] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v47_bm[4];
    for (uint k48 = 0; k48 < 4; k48++) v47_bm[k48] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    int v49_acc[16] = {};
    f_logits_acc(b_Q, b_E, v40_As, v41_Bs, v42_F, v43_cs, v45_am, v47_bm, v49_acc, P0.N, P0.V, P0.D, I);
    uint v50_n = w_add(w_add(w_mul(I.tgid.x, uint(64)), w_mul(w_floormod(I.sg, uint(2)), uint(32))), I.lane);
    if ((v50_n >= P0.V)) {
        return;
    }
    long v51_es = b_Es[v50_n];
    const uint hi53 = uint(16);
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
    simdgroup_float8x8 v59_cs[8];
    for (uint k60 = 0; k60 < 8; k60++) v59_cs[k60] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v61_am[2];
    for (uint k62 = 0; k62 < 2; k62++) v61_am[k62] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v63_bm[4];
    for (uint k64 = 0; k64 < 4; k64++) v63_bm[k64] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    int v65_acc[16] = {};
    f_logits_acc(b_Q, b_E, v56_As, v57_Bs, v58_F, v59_cs, v61_am, v63_bm, v65_acc, P0.N, P0.V, P0.D, I);
    uint v66_n = w_add(w_add(w_mul(I.tgid.x, uint(64)), w_mul(w_floormod(I.sg, uint(2)), uint(32))), I.lane);
    if ((v66_n >= P0.V)) {
        return;
    }
    long v67_es = b_Es[v66_n];
    const uint hi69 = uint(16);
    for (uint i68 = uint(uint(0)); i68 < hi69; i68 = i68 + uint(1)) {
        uint v70_m = w_add(w_add(w_mul(I.tgid.y, uint(64)), w_mul(w_floordiv(I.sg, uint(2)), uint(16))), i68);
        if ((v70_m >= P0.N)) {
            break;
        }
        const long t71 = f_logit_value(v65_acc[i68], v67_es, b_A[v70_m], I);
        b_L[w_add(w_mul(ulong(v70_m), ulong(P0.V)), ulong(v66_n))] = t71;
    }
}

inline long f_wmul(int a_a, int a_b, thread const tern_ids &I) {
    return (w_shl(long(mulhi(a_a, a_b)), ulong(long(32L))) | long(uint(w_mul(a_a, a_b))));
    return long(0L);
}

inline int f_iexp32(int a_l, int a_m, thread const tern_ids &I) {
    uint v72_nd = min(w_sub(uint(a_m), uint(a_l)), uint(1862466));
    uint v73_z = w_shr(mulhi(v72_nd, uint(1512779)), ulong(uint(4)));
    int v74_r = w_sub(int(w_mul(v73_z, uint(45426))), int(v72_nd));
    int v75_y = int(127494503);
    const long t76 = f_wmul(v75_y, v74_r, I);
    v75_y = w_add(int(w_shr(w_add(t76, long(32768L)), ulong(long(16L)))), int(515997870));
    const long t77 = f_wmul(v75_y, v74_r, I);
    v75_y = w_add(int(w_shr(w_add(t77, long(32768L)), ulong(long(16L)))), int(1070942615));
    const long t78 = f_wmul(v75_y, v74_r, I);
    v75_y = w_add(int(w_shr(w_add(t78, long(32768L)), ulong(long(16L)))), int(1073682383));
    if ((v73_z >= uint(31))) {
        return int(0);
    }
    if ((v73_z == uint(0))) {
        return v75_y;
    }
    return w_shr(w_add(v75_y, w_shl(int(int(1)), ulong(w_sub(v73_z, uint(1))))), ulong(v73_z));
    return int(0);
}

inline long f_iln(long a_S, thread const tern_ids &I) {
    long v79_c[7] = {};
    v79_c[uint(0)] = long(-18698223L);
    v79_c[uint(1)] = long(88789040L);
    v79_c[uint(2)] = long(-204391413L);
    v79_c[uint(3)] = long(339031100L);
    v79_c[uint(4)] = long(-534050424L);
    v79_c[uint(5)] = long(1073578290L);
    v79_c[uint(6)] = long(1581L);
    long v80_k = w_sub(long(63L), w_clz(a_S));
    long v81_f = ((v80_k >= long(30L)) ? w_shr(a_S, ulong(w_sub(v80_k, long(30L)))) : w_shl(a_S, ulong(w_sub(long(30L), v80_k))));
    long v82_u = w_sub(v81_f, w_shl(long(long(1L)), ulong(long(30L))));
    long v83_y = v79_c[uint(0)];
    const uint hi85 = uint(7);
    for (uint i84 = uint(uint(1)); i84 < hi85; i84 = i84 + uint(1)) {
        const long t86 = f_rshr_u(w_mul(v83_y, v82_u), uint(30), I);
        v83_y = w_add(t86, v79_c[i84]);
    }
    const long t87 = f_rshr_u(w_add(w_mul(w_sub(v80_k, long(30L)), long(744261118L)), v83_y), uint(14), I);
    return t87;
    return long(0L);
}

inline long f_mul_q(long a_S, uint a_q, thread const tern_ids &I) {
    uint v88_lo = uint(a_S);
    uint v89_hi = w_add(mulhi(v88_lo, a_q), w_mul(uint(w_shr(a_S, ulong(long(32L)))), a_q));
    return long((w_shl(ulong(v89_hi), ulong(32UL)) | ulong(w_mul(v88_lo, a_q))));
    return long(0L);
}

inline long f_divp(long a_num, long a_S, float a_rcp, thread const tern_ids &I) {
    long v90_q = long(fmin((float(a_num) * a_rcp), as_type<float>(1325400064u)));
    const long t92 = f_mul_q(a_S, uint(v90_q), I);
    long v91_r = w_sub(a_num, t92);
    v90_q = max(w_add(v90_q, long((float(v91_r) * a_rcp))), long(0L));
    const long t93 = f_mul_q(a_S, uint(v90_q), I);
    v91_r = w_sub(a_num, t93);
    while (true) {
        if (!((v91_r < long(0L)))) break;
        v90_q = w_sub(v90_q, long(1L));
        v91_r = w_add(v91_r, a_S);
    }
    while (true) {
        if (!((v91_r >= a_S))) break;
        v90_q = w_add(v90_q, long(1L));
        v91_r = w_sub(v91_r, a_S);
    }
    return v90_q;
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
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup int v94_red_m[8];
    threadgroup long v95_red_s[256];
    uint v96_row = I.tgid.x;
    uint v97_tid = I.lindex;
    ulong v98_o = w_mul(ulong(v96_row), ulong(P0.V));
    int v99_m = b_L[v98_o];
    uint v100_i = v97_tid;
    while (true) {
        if (!((v100_i < P0.V))) break;
        v99_m = max(v99_m, b_L[w_add(v98_o, ulong(v100_i))]);
        v100_i = w_add(v100_i, uint(256));
    }
    const int t101 = simd_max(v99_m);
    v99_m = t101;
    if ((I.lane == uint(0))) {
        v94_red_m[I.sg] = v99_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi103 = uint(8);
    for (uint i102 = uint(uint(0)); i102 < hi103; i102 = i102 + uint(1)) {
        v99_m = max(v99_m, v94_red_m[i102]);
    }
    long v104_S = long(long(0L));
    v100_i = v97_tid;
    while (true) {
        if (!((v100_i < P0.V))) break;
        const int t105 = f_iexp32(b_L[w_add(v98_o, ulong(v100_i))], v99_m, I);
        v104_S = w_add(v104_S, long(t105));
        v100_i = w_add(v100_i, uint(256));
    }
    v95_red_s[v97_tid] = v104_S;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v106_w = uint(128);
    while (true) {
        if (!((v106_w > uint(0)))) break;
        if ((v97_tid < v106_w)) {
            v95_red_s[v97_tid] = w_add(v95_red_s[v97_tid], v95_red_s[w_add(v97_tid, v106_w)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v106_w = w_shr(v106_w, ulong(uint(1)));
    }
    v104_S = v95_red_s[uint(0)];
    long v107_h = w_shr(v104_S, ulong(long(1L)));
    long v108_t = b_tgt[v96_row];
    float v109_rcp = (as_type<float>(1065353216u) / float(v104_S));
    v100_i = v97_tid;
    while (true) {
        if (!((v100_i < P0.V))) break;
        const int t111 = f_iexp32(b_L[w_add(v98_o, ulong(v100_i))], v99_m, I);
        const long t112 = f_divp(w_add(w_shl(long(t111), ulong(long(24L))), v107_h), v104_S, v109_rcp, I);
        long v110_v = t112;
        b_dl[w_add(v98_o, ulong(v100_i))] = ((long(v100_i) == v108_t) ? w_sub(v110_v, long(16777216L)) : v110_v);
        v100_i = w_add(v100_i, uint(256));
    }
    if ((v97_tid == uint(0))) {
        b_lmx[v96_row] = long(v99_m);
        b_lsum[v96_row] = v104_S;
        const long t113 = f_iln(v104_S, I);
        b_loss[v96_row] = w_sub(t113, w_sub(long(b_L[w_add(v98_o, ulong(v108_t))]), long(v99_m)));
    }
}

inline uint f_bwd_load_a(device const long *a_A, device const long *a_S, threadgroup float *a_Ap, uint a_k0, uint a_ke, uint a_M, ulong a_sam, ulong a_sak, thread const tern_ids &I) {
    uint v114_t = I.lindex;
    uint v115_m0 = w_mul(I.tgid.y, uint(32));
    uint v116_bad = uint(0);
    uint v117_e = v114_t;
    while (true) {
        if (!((v117_e < uint(512)))) break;
        uint v118_kk = w_floormod(v117_e, uint(16));
        uint v119_mm = w_floordiv(v117_e, uint(16));
        if ((a_sak != 1UL)) {
            v119_mm = w_floormod(v117_e, uint(32));
            v118_kk = w_floordiv(v117_e, uint(32));
        }
        uint v120_m = w_add(v115_m0, v119_mm);
        uint v121_k = w_add(a_k0, v118_kk);
        long v122_u = long(long(0L));
        if (bool(int((v120_m < a_M)) & int((v121_k < a_ke)))) {
            long v123_x = a_A[w_add(w_mul(ulong(v120_m), a_sam), w_mul(ulong(v121_k), a_sak))];
            if (bool(int((v123_x <= long(-2147483648L))) | int((v123_x >= long(2147483648L))))) {
                v116_bad = (v116_bad | uint(2));
            }
            v122_u = w_shr(w_add(w_mul(v123_x, a_S[v121_k]), long(32768L)), ulong(long(16L)));
            if (bool(int((v122_u < long(-274877906944L))) | int((v122_u >= long(274877906944L))))) {
                v116_bad = (v116_bad | uint(1));
                v122_u = long(0L);
            }
        }
        a_Ap[w_add(w_mul(v119_mm, uint(16)), v118_kk)] = float((v122_u & long(8191L)));
        a_Ap[w_add(w_add(uint(512), w_mul(v119_mm, uint(16))), v118_kk)] = float((w_shr(v122_u, ulong(long(13L))) & long(8191L)));
        a_Ap[w_add(w_add(uint(1024), w_mul(v119_mm, uint(16))), v118_kk)] = float(w_shr(v122_u, ulong(long(26L))));
        v117_e = w_add(v117_e, uint(256));
    }
    return v116_bad;
    return uint(0);
}

inline void f_bwd_step(threadgroup float *a_Ap, threadgroup float *a_Bs, threadgroup float *a_F, thread simdgroup_float8x8 *a_cs, thread simdgroup_float8x8 *a_am, thread simdgroup_float8x8 *a_bm, thread long *a_acc, thread const tern_ids &I) {
    uint v124_sg = I.sg;
    uint v125_sm = w_mul(w_floordiv(v124_sg, uint(4)), uint(16));
    uint v126_sn = w_mul(w_floormod(v124_sg, uint(4)), uint(32));
    const uint hi128 = uint(3);
    for (uint i127 = uint(uint(0)); i127 < hi128; i127 = i127 + uint(1)) {
        const uint hi130 = uint(8);
        for (uint i129 = uint(uint(0)); i129 < hi130; i129 = i129 + uint(1)) {
            const simdgroup_float8x8 t131 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            a_cs[i129] = t131;
        }
        const uint hi133 = uint(2);
        for (uint i132 = uint(uint(0)); i132 < hi133; i132 = i132 + uint(1)) {
            const uint hi135 = uint(2);
            for (uint i134 = uint(uint(0)); i134 < hi135; i134 = i134 + uint(1)) {
                simdgroup_float8x8 t136;
                simdgroup_load(t136, a_Ap + w_add(w_add(w_mul(i127, uint(512)), w_mul(w_add(v125_sm, w_mul(uint(8), i134)), uint(16))), w_mul(uint(8), i132)), uint(16));
                a_am[i134] = t136;
            }
            const uint hi138 = uint(4);
            for (uint i137 = uint(uint(0)); i137 < hi138; i137 = i137 + uint(1)) {
                simdgroup_float8x8 t139;
                simdgroup_load(t139, a_Bs + w_add(w_add(w_mul(w_mul(uint(8), i132), uint(128)), v126_sn), w_mul(uint(8), i137)), uint(128));
                a_bm[i137] = t139;
            }
            const uint hi141 = uint(2);
            for (uint i140 = uint(uint(0)); i140 < hi141; i140 = i140 + uint(1)) {
                const uint hi143 = uint(4);
                for (uint i142 = uint(uint(0)); i142 < hi143; i142 = i142 + uint(1)) {
                    simdgroup_float8x8 t144;
                    simdgroup_multiply_accumulate(t144, a_am[i140], a_bm[i142], a_cs[w_add(w_mul(uint(4), i140), i142)]);
                    a_cs[w_add(w_mul(uint(4), i140), i142)] = t144;
                }
            }
        }
        const uint hi146 = uint(2);
        for (uint i145 = uint(uint(0)); i145 < hi146; i145 = i145 + uint(1)) {
            const uint hi148 = uint(4);
            for (uint i147 = uint(uint(0)); i147 < hi148; i147 = i147 + uint(1)) {
                simdgroup_store(a_cs[w_add(w_mul(uint(4), i145), i147)], a_F + w_add(w_add(w_mul(v124_sg, uint(512)), w_mul(w_mul(uint(8), i145), uint(32))), w_mul(uint(8), i147)), uint(32));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        long v149_w = ((i127 == uint(0)) ? long(1L) : ((i127 == uint(1)) ? long(8192L) : long(67108864L)));
        const uint hi151 = uint(16);
        for (uint i150 = uint(uint(0)); i150 < hi151; i150 = i150 + uint(1)) {
            a_acc[i150] = w_add(a_acc[i150], w_mul(long(int(a_F[w_add(w_add(w_mul(v124_sg, uint(512)), w_mul(i150, uint(32))), I.lane)])), v149_w));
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
    threadgroup float v152_Ap[1536];
    threadgroup float v153_Bs[2048];
    threadgroup float v154_F[4096];
    simdgroup_float8x8 v155_cs[8];
    for (uint k156 = 0; k156 < 8; k156++) v155_cs[k156] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v157_am[2];
    for (uint k158 = 0; k158 < 2; k158++) v157_am[k158] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v159_bm[4];
    for (uint k160 = 0; k160 < 4; k160++) v159_bm[k160] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    long v161_acc[16] = {};
    uint v162_t = I.lindex;
    uint v163_kb = w_mul(I.tgid.z, P0.kc);
    uint v164_ke = min(P0.K, w_add(v163_kb, P0.kc));
    uint v165_n0 = w_mul(I.tgid.x, uint(128));
    uint v166_bad = uint(0);
    uint v167_k0 = v163_kb;
    while (true) {
        if (!((v167_k0 < v164_ke))) break;
        const uint t168 = f_bwd_load_a(b_A, b_S, v152_Ap, v167_k0, v164_ke, P0.M, P0.sam, P0.sak, I);
        v166_bad = (v166_bad | t168);
        uint v169_e = v162_t;
        while (true) {
            if (!((v169_e < uint(2048)))) break;
            uint v170_kk = w_floormod(v169_e, uint(16));
            uint v171_nn = w_floordiv(v169_e, uint(16));
            if ((P0.sbk != 1UL)) {
                v171_nn = w_floormod(v169_e, uint(128));
                v170_kk = w_floordiv(v169_e, uint(128));
            }
            uint v172_n = w_add(v165_n0, v171_nn);
            uint v173_k = w_add(v167_k0, v170_kk);
            float v174_b = float(as_type<float>(0u));
            if (bool(int((v172_n < P0.N)) & int((v173_k < v164_ke)))) {
                v174_b = float(b_B[w_add(w_mul(ulong(v173_k), P0.sbk), w_mul(ulong(v172_n), P0.sbn))]);
            }
            v153_Bs[w_add(w_mul(v170_kk, uint(128)), v171_nn)] = v174_b;
            v169_e = w_add(v169_e, uint(256));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_bwd_step(v152_Ap, v153_Bs, v154_F, v155_cs, v157_am, v159_bm, v161_acc, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v167_k0 = w_add(v167_k0, uint(16));
    }
    if ((v166_bad != uint(0))) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], v166_bad, memory_order_relaxed);
    }
    uint v175_n = w_add(w_add(v165_n0, w_mul(w_floormod(I.sg, uint(4)), uint(32))), I.lane);
    if ((v175_n < P0.N)) {
        const uint hi177 = uint(16);
        for (uint i176 = uint(uint(0)); i176 < hi177; i176 = i176 + uint(1)) {
            uint v178_m = w_add(w_add(w_mul(I.tgid.y, uint(32)), w_mul(w_floordiv(I.sg, uint(4)), uint(16))), i176);
            if ((v178_m < P0.M)) {
                b_C[w_add(w_add(w_mul(ulong(I.tgid.z), P0.cz), w_mul(ulong(v178_m), P0.ldc)), ulong(v175_n))] = v161_acc[i176];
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
    threadgroup float v179_Ap[1536];
    threadgroup float v180_Bs[2048];
    threadgroup float v181_F[4096];
    simdgroup_float8x8 v182_cs[8];
    for (uint k183 = 0; k183 < 8; k183++) v182_cs[k183] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v184_am[2];
    for (uint k185 = 0; k185 < 2; k185++) v184_am[k185] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v186_bm[4];
    for (uint k187 = 0; k187 < 4; k187++) v186_bm[k187] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    long v188_acc[16] = {};
    uint v189_t = I.lindex;
    uint v190_kb = w_mul(I.tgid.z, P0.kc);
    uint v191_ke = min(P0.K, w_add(v190_kb, P0.kc));
    uint v192_n0 = w_mul(I.tgid.x, uint(128));
    uint v193_bad = uint(0);
    uint v194_k0 = v190_kb;
    while (true) {
        if (!((v194_k0 < v191_ke))) break;
        const uint t195 = f_bwd_load_a(b_A, b_S, v179_Ap, v194_k0, v191_ke, P0.M, P0.sam, P0.sak, I);
        v193_bad = (v193_bad | t195);
        uint v196_e = v189_t;
        while (true) {
            if (!((v196_e < uint(2048)))) break;
            uint v197_kk = w_floormod(v196_e, uint(16));
            uint v198_nn = w_floordiv(v196_e, uint(16));
            if ((P0.sbk != 1UL)) {
                v198_nn = w_floormod(v196_e, uint(128));
                v197_kk = w_floordiv(v196_e, uint(128));
            }
            uint v199_n = w_add(v192_n0, v198_nn);
            uint v200_k = w_add(v194_k0, v197_kk);
            float v201_b = float(as_type<float>(0u));
            if (bool(int((v199_n < P0.N)) & int((v200_k < v191_ke)))) {
                v201_b = float(b_B[w_add(w_mul(ulong(v200_k), P0.sbk), w_mul(ulong(v199_n), P0.sbn))]);
            }
            v180_Bs[w_add(w_mul(v197_kk, uint(128)), v198_nn)] = v201_b;
            v196_e = w_add(v196_e, uint(256));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_bwd_step(v179_Ap, v180_Bs, v181_F, v182_cs, v184_am, v186_bm, v188_acc, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v194_k0 = w_add(v194_k0, uint(16));
    }
    if ((v193_bad != uint(0))) {
        atomic_fetch_or_explicit(&b_flag[uint(0)], v193_bad, memory_order_relaxed);
    }
    uint v202_n = w_add(w_add(v192_n0, w_mul(w_floormod(I.sg, uint(4)), uint(32))), I.lane);
    if ((v202_n < P0.N)) {
        const uint hi204 = uint(16);
        for (uint i203 = uint(uint(0)); i203 < hi204; i203 = i203 + uint(1)) {
            uint v205_m = w_add(w_add(w_mul(I.tgid.y, uint(32)), w_mul(w_floordiv(I.sg, uint(4)), uint(16))), i203);
            if ((v205_m < P0.M)) {
                b_C[w_add(w_add(w_mul(ulong(I.tgid.z), P0.cz), w_mul(ulong(v205_m), P0.ldc)), ulong(v202_n))] = v188_acc[i203];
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
    uint v206_i = I.gid.x;
    if ((v206_i >= P0.n)) {
        return;
    }
    long v207_s = long(long(0L));
    const uint hi209 = P0.splits;
    for (uint i208 = uint(uint(0)); i208 < hi209; i208 = i208 + uint(1)) {
        v207_s = w_add(v207_s, b_P[w_add(w_mul(ulong(i208), ulong(P0.n)), ulong(v206_i))]);
    }
    b_C[v206_i] = v207_s;
}
