// Generated from tern/gpu/tmm.tern by `uv run python -m tern.gpuk_msl tern/gpu/tmm.tern` (tern/gpuk_msl.py). Do not edit.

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

inline float f_piece(long a_v, uint a_i, uint a_np, uint a_w, thread const tern_ids &I) {
    long v1_s = w_shr(a_v, ulong(w_mul(a_w, a_i)));
    if ((w_add(a_i, uint(1)) < a_np)) {
        return w_i2f((v1_s & w_sub(w_shl(long(long(1L)), ulong(a_w)), long(1L))));
    }
    return w_i2f(v1_s);
    return as_type<float>(0u);
}

inline uint f_pieces(uint a_bits, uint a_w, thread const tern_ids &I) {
    return max(uint(1), w_floordiv(w_add(a_bits, a_w), a_w));
    return uint(0);
}

inline ulong f_pick(uint a_d, ulong a_a, ulong a_b, ulong a_c, ulong a_e, thread const tern_ids &I) {
    return ((a_d == uint(0)) ? a_a : ((a_d == uint(1)) ? a_b : ((a_d == uint(2)) ? a_c : a_e)));
    return 0UL;
}

inline ulong f_batch_off(uint a_nb, ulong a_h0, ulong a_h1, ulong a_h2, ulong a_h3, ulong a_s0, ulong a_s1, ulong a_s2, ulong a_s3, uint a_splits, thread const tern_ids &I) {
    uint v2_rest = w_floordiv(I.tgid.z, a_splits);
    ulong v3_off = ulong(0UL);
    uint v4_d = a_nb;
    while (true) {
        if (!((v4_d > uint(0)))) break;
        v4_d = w_sub(v4_d, uint(1));
        const ulong t6 = f_pick(v4_d, a_h0, a_h1, a_h2, a_h3, I);
        uint v5_sh = uint(t6);
        const ulong t7 = f_pick(v4_d, a_s0, a_s1, a_s2, a_s3, I);
        v3_off = w_add(v3_off, w_mul(ulong(w_floormod(v2_rest, v5_sh)), t7));
        v2_rest = w_floordiv(v2_rest, v5_sh);
    }
    return v3_off;
    return 0UL;
}

inline ulong f_bits64(long a_v, thread const tern_ids &I) {
    return ulong((a_v ^ w_shr(a_v, ulong(long(63L)))));
    return 0UL;
}

inline uint f_tg_bits(ulong a_ma, threadgroup uint *a_red, uint a_base, thread const tern_ids &I) {
    const uint t9 = simd_max(uint(w_sub(64UL, w_clz(a_ma))));
    uint v8_b = t9;
    if ((I.lane == uint(0))) {
        a_red[w_add(a_base, I.sg)] = v8_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v10_r = uint(0);
    const uint hi12 = uint(8);
    _Pragma("unroll")
    for (uint i11 = uint(uint(0)); i11 < hi12; i11 = i11 + uint(1)) {
        v10_r = max(v10_r, a_red[w_add(a_base, i11)]);
    }
    return v10_r;
    return uint(0);
}

inline uint f_a_index(uint a_e, bool a_kfast, thread const tern_ids &I) {
    return (a_kfast ? w_floormod(a_e, uint(16)) : w_floordiv(a_e, uint(64)));
    return uint(0);
}

inline uint f_a_row(uint a_e, bool a_kfast, thread const tern_ids &I) {
    return (a_kfast ? w_floordiv(a_e, uint(16)) : w_floormod(a_e, uint(64)));
    return uint(0);
}

inline void f_load_a8(device const char *a_A, ulong a_ao, threadgroup float *a_As, uint a_k0, uint a_ke, uint a_M, ulong a_sam, ulong a_sak, thread const tern_ids &I) {
    uint v13_e = I.lindex;
    while (true) {
        if (!((v13_e < uint(1024)))) break;
        const uint t15 = f_a_index(v13_e, (a_sak == 1UL), I);
        uint v14_kk = t15;
        const uint t17 = f_a_row(v13_e, (a_sak == 1UL), I);
        uint v16_mm = t17;
        float v18_v = float(as_type<float>(0u));
        if (bool(int((w_add(w_mul(I.tgid.y, uint(64)), v16_mm) < a_M)) & int((w_add(a_k0, v14_kk) < a_ke)))) {
            v18_v = float(a_A[w_add(w_add(a_ao, w_mul(ulong(w_add(w_mul(I.tgid.y, uint(64)), v16_mm)), a_sam)), w_mul(ulong(w_add(a_k0, v14_kk)), a_sak))]);
        }
        a_As[w_add(w_mul(v16_mm, uint(16)), v14_kk)] = v18_v;
        v13_e = w_add(v13_e, uint(256));
    }
}

inline void f_load_a64(device const long *a_A, ulong a_ao, threadgroup float *a_As, uint a_k0, uint a_ke, uint a_M, ulong a_sam, ulong a_sak, uint a_p, uint a_np, uint a_w, thread const tern_ids &I) {
    uint v19_e = I.lindex;
    while (true) {
        if (!((v19_e < uint(1024)))) break;
        const uint t21 = f_a_index(v19_e, (a_sak == 1UL), I);
        uint v20_kk = t21;
        const uint t23 = f_a_row(v19_e, (a_sak == 1UL), I);
        uint v22_mm = t23;
        long v24_v = long(long(0L));
        if (bool(int((w_add(w_mul(I.tgid.y, uint(64)), v22_mm) < a_M)) & int((w_add(a_k0, v20_kk) < a_ke)))) {
            v24_v = a_A[w_add(w_add(a_ao, w_mul(ulong(w_add(w_mul(I.tgid.y, uint(64)), v22_mm)), a_sam)), w_mul(ulong(w_add(a_k0, v20_kk)), a_sak))];
        }
        const float t25 = f_piece(v24_v, a_p, a_np, a_w, I);
        a_As[w_add(w_mul(v22_mm, uint(16)), v20_kk)] = t25;
        v19_e = w_add(v19_e, uint(256));
    }
}

inline ulong f_bits_a64(device const long *a_A, ulong a_ao, uint a_k0, uint a_ke, uint a_M, ulong a_sam, ulong a_sak, thread const tern_ids &I) {
    uint v26_e = I.lindex;
    ulong v27_ma = ulong(0UL);
    while (true) {
        if (!((v26_e < uint(1024)))) break;
        const uint t29 = f_a_index(v26_e, (a_sak == 1UL), I);
        uint v28_kk = t29;
        const uint t31 = f_a_row(v26_e, (a_sak == 1UL), I);
        uint v30_mm = t31;
        if (bool(int((w_add(w_mul(I.tgid.y, uint(64)), v30_mm) < a_M)) & int((w_add(a_k0, v28_kk) < a_ke)))) {
            const ulong t32 = f_bits64(a_A[w_add(w_add(a_ao, w_mul(ulong(w_add(w_mul(I.tgid.y, uint(64)), v30_mm)), a_sam)), w_mul(ulong(w_add(a_k0, v28_kk)), a_sak))], I);
            v27_ma = (v27_ma | t32);
        }
        v26_e = w_add(v26_e, uint(256));
    }
    return v27_ma;
    return 0UL;
}

inline void f_load_b8(device const char *a_B, ulong a_bo, threadgroup float *a_Bs, uint a_k0, uint a_ke, uint a_N, ulong a_sbk, ulong a_sbn, thread const tern_ids &I) {
    uint v33_e = I.lindex;
    while (true) {
        if (!((v33_e < uint(1024)))) break;
        const uint t35 = f_a_index(v33_e, (a_sbk == 1UL), I);
        uint v34_kk = t35;
        const uint t37 = f_a_row(v33_e, (a_sbk == 1UL), I);
        uint v36_nn = t37;
        float v38_v = float(as_type<float>(0u));
        if (bool(int((w_add(w_mul(I.tgid.x, uint(64)), v36_nn) < a_N)) & int((w_add(a_k0, v34_kk) < a_ke)))) {
            v38_v = float(a_B[w_add(w_add(a_bo, w_mul(ulong(w_add(a_k0, v34_kk)), a_sbk)), w_mul(ulong(w_add(w_mul(I.tgid.x, uint(64)), v36_nn)), a_sbn))]);
        }
        a_Bs[w_add(w_mul(v34_kk, uint(64)), v36_nn)] = v38_v;
        v33_e = w_add(v33_e, uint(256));
    }
}

inline void f_load_b64(device const long *a_B, ulong a_bo, threadgroup float *a_Bs, uint a_k0, uint a_ke, uint a_N, ulong a_sbk, ulong a_sbn, uint a_p, uint a_np, uint a_w, thread const tern_ids &I) {
    uint v39_e = I.lindex;
    while (true) {
        if (!((v39_e < uint(1024)))) break;
        const uint t41 = f_a_index(v39_e, (a_sbk == 1UL), I);
        uint v40_kk = t41;
        const uint t43 = f_a_row(v39_e, (a_sbk == 1UL), I);
        uint v42_nn = t43;
        long v44_v = long(long(0L));
        if (bool(int((w_add(w_mul(I.tgid.x, uint(64)), v42_nn) < a_N)) & int((w_add(a_k0, v40_kk) < a_ke)))) {
            v44_v = a_B[w_add(w_add(a_bo, w_mul(ulong(w_add(a_k0, v40_kk)), a_sbk)), w_mul(ulong(w_add(w_mul(I.tgid.x, uint(64)), v42_nn)), a_sbn))];
        }
        const float t45 = f_piece(v44_v, a_p, a_np, a_w, I);
        a_Bs[w_add(w_mul(v40_kk, uint(64)), v42_nn)] = t45;
        v39_e = w_add(v39_e, uint(256));
    }
}

inline ulong f_bits_b64(device const long *a_B, ulong a_bo, uint a_k0, uint a_ke, uint a_N, ulong a_sbk, ulong a_sbn, thread const tern_ids &I) {
    uint v46_e = I.lindex;
    ulong v47_mb = ulong(0UL);
    while (true) {
        if (!((v46_e < uint(1024)))) break;
        const uint t49 = f_a_index(v46_e, (a_sbk == 1UL), I);
        uint v48_kk = t49;
        const uint t51 = f_a_row(v46_e, (a_sbk == 1UL), I);
        uint v50_nn = t51;
        if (bool(int((w_add(w_mul(I.tgid.x, uint(64)), v50_nn) < a_N)) & int((w_add(a_k0, v48_kk) < a_ke)))) {
            const ulong t52 = f_bits64(a_B[w_add(w_add(a_bo, w_mul(ulong(w_add(a_k0, v48_kk)), a_sbk)), w_mul(ulong(w_add(w_mul(I.tgid.x, uint(64)), v50_nn)), a_sbn))], I);
            v47_mb = (v47_mb | t52);
        }
        v46_e = w_add(v46_e, uint(256));
    }
    return v47_mb;
    return 0UL;
}

inline void f_tile_mma(threadgroup float *a_As, threadgroup float *a_Bs, threadgroup float *a_F, thread simdgroup_float8x8 *a_cs, thread simdgroup_float8x8 *a_am, thread simdgroup_float8x8 *a_bm, thread long *a_acc, uint a_shift, bool a_spill, thread const tern_ids &I) {
    uint v53_sg = I.sg;
    uint v54_sm = w_mul(w_floordiv(v53_sg, uint(2)), uint(16));
    uint v55_sn = w_mul(w_floormod(v53_sg, uint(2)), uint(32));
    const uint hi57 = uint(2);
    _Pragma("unroll")
    for (uint i56 = uint(uint(0)); i56 < hi57; i56 = i56 + uint(1)) {
        const uint hi59 = uint(2);
        _Pragma("unroll")
        for (uint i58 = uint(uint(0)); i58 < hi59; i58 = i58 + uint(1)) {
            simdgroup_float8x8 t60;
            simdgroup_load(t60, a_As + w_add(w_mul(w_add(v54_sm, w_mul(uint(8), i58)), uint(16)), w_mul(uint(8), i56)), uint(16));
            a_am[i58] = t60;
        }
        const uint hi62 = uint(4);
        _Pragma("unroll")
        for (uint i61 = uint(uint(0)); i61 < hi62; i61 = i61 + uint(1)) {
            simdgroup_float8x8 t63;
            simdgroup_load(t63, a_Bs + w_add(w_add(w_mul(w_mul(uint(8), i56), uint(64)), v55_sn), w_mul(uint(8), i61)), uint(64));
            a_bm[i61] = t63;
        }
        const uint hi65 = uint(2);
        _Pragma("unroll")
        for (uint i64 = uint(uint(0)); i64 < hi65; i64 = i64 + uint(1)) {
            const uint hi67 = uint(4);
            _Pragma("unroll")
            for (uint i66 = uint(uint(0)); i66 < hi67; i66 = i66 + uint(1)) {
                simdgroup_float8x8 t68;
                simdgroup_multiply_accumulate(t68, a_am[i64], a_bm[i66], a_cs[w_add(w_mul(uint(4), i64), i66)]);
                a_cs[w_add(w_mul(uint(4), i64), i66)] = t68;
            }
        }
    }
    if (a_spill) {
        const uint hi70 = uint(2);
        _Pragma("unroll")
        for (uint i69 = uint(uint(0)); i69 < hi70; i69 = i69 + uint(1)) {
            const uint hi72 = uint(4);
            _Pragma("unroll")
            for (uint i71 = uint(uint(0)); i71 < hi72; i71 = i71 + uint(1)) {
                simdgroup_store(a_cs[w_add(w_mul(uint(4), i69), i71)], a_F + w_add(w_add(w_mul(v53_sg, uint(512)), w_mul(w_mul(uint(8), i69), uint(32))), w_mul(uint(8), i71)), uint(32));
                const simdgroup_float8x8 t73 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                a_cs[w_add(w_mul(uint(4), i69), i71)] = t73;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi75 = uint(16);
        _Pragma("unroll")
        for (uint i74 = uint(uint(0)); i74 < hi75; i74 = i74 + uint(1)) {
            a_acc[i74] = w_add(a_acc[i74], w_shl(long(int(a_F[w_add(w_add(w_mul(v53_sg, uint(512)), w_mul(i74, uint(32))), I.lane)])), ulong(a_shift)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void f_store_c(device long *a_C, thread long *a_acc, uint a_M, uint a_N, thread const tern_ids &I) {
    uint v76_n = w_add(w_add(w_mul(I.tgid.x, uint(64)), w_mul(w_floormod(I.sg, uint(2)), uint(32))), I.lane);
    if ((v76_n < a_N)) {
        ulong v77_base = w_mul(w_mul(ulong(I.tgid.z), ulong(a_M)), ulong(a_N));
        const uint hi79 = uint(16);
        _Pragma("unroll")
        for (uint i78 = uint(uint(0)); i78 < hi79; i78 = i78 + uint(1)) {
            uint v80_m = w_add(w_add(w_mul(I.tgid.y, uint(64)), w_mul(w_floordiv(I.sg, uint(2)), uint(16))), i78);
            if ((v80_m < a_M)) {
                a_C[w_add(w_add(v77_base, w_mul(ulong(v80_m), ulong(a_N))), ulong(v76_n))] = a_acc[i78];
            }
        }
    }
}

struct tmm_8_8_p0 {
    uint M;
    uint N;
    uint K;
    uint kc;
    uint splits;
    uint nb;
    uint pad0;
    uint pad1;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong h0;
    ulong h1;
    ulong h2;
    ulong h3;
    ulong a0;
    ulong a1;
    ulong a2;
    ulong a3;
    ulong b0;
    ulong b1;
    ulong b2;
    ulong b3;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tmm_8_8(device const char *b_A [[buffer(0)]],
        device const char *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant tmm_8_8_p0 &P0 [[buffer(3)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup float v81_As[1024];
    threadgroup float v82_Bs[1024];
    threadgroup float v83_F[4096];
    simdgroup_float8x8 v84_cs[8];
    for (uint k85 = 0; k85 < 8; k85++) v84_cs[k85] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v86_am[2];
    for (uint k87 = 0; k87 < 2; k87++) v86_am[k87] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v88_bm[4];
    for (uint k89 = 0; k89 < 4; k89++) v88_bm[k89] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    long v90_acc[16] = {};
    const ulong t92 = f_batch_off(P0.nb, P0.h0, P0.h1, P0.h2, P0.h3, P0.a0, P0.a1, P0.a2, P0.a3, P0.splits, I);
    ulong v91_ao = t92;
    const ulong t94 = f_batch_off(P0.nb, P0.h0, P0.h1, P0.h2, P0.h3, P0.b0, P0.b1, P0.b2, P0.b3, P0.splits, I);
    ulong v93_bo = t94;
    uint v95_kb = w_mul(w_floormod(I.tgid.z, P0.splits), P0.kc);
    uint v96_ke = min(P0.K, w_add(v95_kb, P0.kc));
    uint v97_slice = uint(0);
    uint v98_k0 = v95_kb;
    while (true) {
        if (!((v98_k0 < v96_ke))) break;
        f_load_a8(b_A, v91_ao, v81_As, v98_k0, v96_ke, P0.M, P0.sam, P0.sak, I);
        f_load_b8(b_B, v93_bo, v82_Bs, v98_k0, v96_ke, P0.N, P0.sbk, P0.sbn, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_tile_mma(v81_As, v82_Bs, v83_F, v84_cs, v86_am, v88_bm, v90_acc, uint(0), bool(int((w_floormod(v97_slice, uint(64)) == uint(63))) | int((w_add(v98_k0, uint(16)) >= v96_ke))), I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v98_k0 = w_add(v98_k0, uint(16));
        v97_slice = w_add(v97_slice, uint(1));
    }
    f_store_c(b_C, v90_acc, P0.M, P0.N, I);
}

struct tmm_8_64_p0 {
    uint M;
    uint N;
    uint K;
    uint kc;
    uint splits;
    uint nb;
    uint pad0;
    uint pad1;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong h0;
    ulong h1;
    ulong h2;
    ulong h3;
    ulong a0;
    ulong a1;
    ulong a2;
    ulong a3;
    ulong b0;
    ulong b1;
    ulong b2;
    ulong b3;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tmm_8_64(device const char *b_A [[buffer(0)]],
        device const long *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant tmm_8_64_p0 &P0 [[buffer(3)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup float v99_As[1024];
    threadgroup float v100_Bs[1024];
    threadgroup float v101_F[4096];
    threadgroup uint v102_red[16];
    simdgroup_float8x8 v103_cs[8];
    for (uint k104 = 0; k104 < 8; k104++) v103_cs[k104] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v105_am[2];
    for (uint k106 = 0; k106 < 2; k106++) v105_am[k106] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v107_bm[4];
    for (uint k108 = 0; k108 < 4; k108++) v107_bm[k108] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    long v109_acc[16] = {};
    const ulong t111 = f_batch_off(P0.nb, P0.h0, P0.h1, P0.h2, P0.h3, P0.a0, P0.a1, P0.a2, P0.a3, P0.splits, I);
    ulong v110_ao = t111;
    const ulong t113 = f_batch_off(P0.nb, P0.h0, P0.h1, P0.h2, P0.h3, P0.b0, P0.b1, P0.b2, P0.b3, P0.splits, I);
    ulong v112_bo = t113;
    uint v114_kb = w_mul(w_floormod(I.tgid.z, P0.splits), P0.kc);
    uint v115_ke = min(P0.K, w_add(v114_kb, P0.kc));
    uint v116_k0 = v114_kb;
    while (true) {
        if (!((v116_k0 < v115_ke))) break;
        const ulong t118 = f_bits_b64(b_B, v112_bo, v116_k0, v115_ke, P0.N, P0.sbk, P0.sbn, I);
        const uint t119 = f_tg_bits(t118, v102_red, uint(8), I);
        const uint t120 = f_pieces(t119, uint(13), I);
        uint v117_npb = t120;
        f_load_a8(b_A, v110_ao, v99_As, v116_k0, v115_ke, P0.M, P0.sam, P0.sak, I);
        const uint hi122 = v117_npb;
        for (uint i121 = uint(uint(0)); i121 < hi122; i121 = i121 + uint(1)) {
            f_load_b64(b_B, v112_bo, v100_Bs, v116_k0, v115_ke, P0.N, P0.sbk, P0.sbn, i121, v117_npb, uint(13), I);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((w_mul(uint(13), i121) < uint(64))) {
                f_tile_mma(v99_As, v100_Bs, v101_F, v103_cs, v105_am, v107_bm, v109_acc, w_mul(uint(13), i121), true, I);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        v116_k0 = w_add(v116_k0, uint(16));
    }
    f_store_c(b_C, v109_acc, P0.M, P0.N, I);
}

struct tmm_64_8_p0 {
    uint M;
    uint N;
    uint K;
    uint kc;
    uint splits;
    uint nb;
    uint pad0;
    uint pad1;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong h0;
    ulong h1;
    ulong h2;
    ulong h3;
    ulong a0;
    ulong a1;
    ulong a2;
    ulong a3;
    ulong b0;
    ulong b1;
    ulong b2;
    ulong b3;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tmm_64_8(device const long *b_A [[buffer(0)]],
        device const char *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant tmm_64_8_p0 &P0 [[buffer(3)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup float v123_As[1024];
    threadgroup float v124_Bs[1024];
    threadgroup float v125_F[4096];
    threadgroup uint v126_red[16];
    simdgroup_float8x8 v127_cs[8];
    for (uint k128 = 0; k128 < 8; k128++) v127_cs[k128] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v129_am[2];
    for (uint k130 = 0; k130 < 2; k130++) v129_am[k130] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v131_bm[4];
    for (uint k132 = 0; k132 < 4; k132++) v131_bm[k132] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    long v133_acc[16] = {};
    const ulong t135 = f_batch_off(P0.nb, P0.h0, P0.h1, P0.h2, P0.h3, P0.a0, P0.a1, P0.a2, P0.a3, P0.splits, I);
    ulong v134_ao = t135;
    const ulong t137 = f_batch_off(P0.nb, P0.h0, P0.h1, P0.h2, P0.h3, P0.b0, P0.b1, P0.b2, P0.b3, P0.splits, I);
    ulong v136_bo = t137;
    uint v138_kb = w_mul(w_floormod(I.tgid.z, P0.splits), P0.kc);
    uint v139_ke = min(P0.K, w_add(v138_kb, P0.kc));
    uint v140_k0 = v138_kb;
    while (true) {
        if (!((v140_k0 < v139_ke))) break;
        const ulong t142 = f_bits_a64(b_A, v134_ao, v140_k0, v139_ke, P0.M, P0.sam, P0.sak, I);
        const uint t143 = f_tg_bits(t142, v126_red, uint(0), I);
        const uint t144 = f_pieces(t143, uint(13), I);
        uint v141_npa = t144;
        const uint hi146 = v141_npa;
        for (uint i145 = uint(uint(0)); i145 < hi146; i145 = i145 + uint(1)) {
            f_load_a64(b_A, v134_ao, v123_As, v140_k0, v139_ke, P0.M, P0.sam, P0.sak, i145, v141_npa, uint(13), I);
            if ((i145 == uint(0))) {
                f_load_b8(b_B, v136_bo, v124_Bs, v140_k0, v139_ke, P0.N, P0.sbk, P0.sbn, I);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((w_mul(uint(13), i145) < uint(64))) {
                f_tile_mma(v123_As, v124_Bs, v125_F, v127_cs, v129_am, v131_bm, v133_acc, w_mul(uint(13), i145), true, I);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        v140_k0 = w_add(v140_k0, uint(16));
    }
    f_store_c(b_C, v133_acc, P0.M, P0.N, I);
}

struct tmm_64_64_p0 {
    uint M;
    uint N;
    uint K;
    uint kc;
    uint splits;
    uint nb;
    uint pad0;
    uint pad1;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong h0;
    ulong h1;
    ulong h2;
    ulong h3;
    ulong a0;
    ulong a1;
    ulong a2;
    ulong a3;
    ulong b0;
    ulong b1;
    ulong b2;
    ulong b3;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tmm_64_64(device const long *b_A [[buffer(0)]],
        device const long *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant tmm_64_64_p0 &P0 [[buffer(3)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup float v147_As[1024];
    threadgroup float v148_Bs[1024];
    threadgroup float v149_F[4096];
    threadgroup uint v150_red[16];
    simdgroup_float8x8 v151_cs[8];
    for (uint k152 = 0; k152 < 8; k152++) v151_cs[k152] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v153_am[2];
    for (uint k154 = 0; k154 < 2; k154++) v153_am[k154] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 v155_bm[4];
    for (uint k156 = 0; k156 < 4; k156++) v155_bm[k156] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    long v157_acc[16] = {};
    const ulong t159 = f_batch_off(P0.nb, P0.h0, P0.h1, P0.h2, P0.h3, P0.a0, P0.a1, P0.a2, P0.a3, P0.splits, I);
    ulong v158_ao = t159;
    const ulong t161 = f_batch_off(P0.nb, P0.h0, P0.h1, P0.h2, P0.h3, P0.b0, P0.b1, P0.b2, P0.b3, P0.splits, I);
    ulong v160_bo = t161;
    uint v162_kb = w_mul(w_floormod(I.tgid.z, P0.splits), P0.kc);
    uint v163_ke = min(P0.K, w_add(v162_kb, P0.kc));
    uint v164_k0 = v162_kb;
    while (true) {
        if (!((v164_k0 < v163_ke))) break;
        const ulong t166 = f_bits_a64(b_A, v158_ao, v164_k0, v163_ke, P0.M, P0.sam, P0.sak, I);
        ulong v165_ma = t166;
        const ulong t168 = f_bits_b64(b_B, v160_bo, v164_k0, v163_ke, P0.N, P0.sbk, P0.sbn, I);
        ulong v167_mb = t168;
        const uint t170 = f_tg_bits(v165_ma, v150_red, uint(0), I);
        const uint t171 = f_pieces(t170, uint(12), I);
        uint v169_npa = t171;
        const uint t173 = f_tg_bits(v167_mb, v150_red, uint(8), I);
        const uint t174 = f_pieces(t173, uint(8), I);
        uint v172_npb = t174;
        const uint hi176 = v169_npa;
        for (uint i175 = uint(uint(0)); i175 < hi176; i175 = i175 + uint(1)) {
            f_load_a64(b_A, v158_ao, v147_As, v164_k0, v163_ke, P0.M, P0.sam, P0.sak, i175, v169_npa, uint(12), I);
            const uint hi178 = v172_npb;
            for (uint i177 = uint(uint(0)); i177 < hi178; i177 = i177 + uint(1)) {
                if (bool(int((i175 == uint(0))) | int((v172_npb > uint(1))))) {
                    f_load_b64(b_B, v160_bo, v148_Bs, v164_k0, v163_ke, P0.N, P0.sbk, P0.sbn, i177, v172_npb, uint(8), I);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint v179_shift = w_add(w_mul(uint(12), i175), w_mul(uint(8), i177));
                if ((v179_shift < uint(64))) {
                    f_tile_mma(v147_As, v148_Bs, v149_F, v151_cs, v153_am, v155_bm, v157_acc, v179_shift, true, I);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        v164_k0 = w_add(v164_k0, uint(16));
    }
    f_store_c(b_C, v157_acc, P0.M, P0.N, I);
}

struct tmm_sum_p0 {
    uint n;
    uint splits;
    uint batches;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void tmm_sum(device const long *b_P [[buffer(0)]],
        device long *b_C [[buffer(1)]],
        constant tmm_sum_p0 &P0 [[buffer(2)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    uint v180_x = I.gid.x;
    uint v181_z = I.gid.y;
    if (bool(int((v180_x >= P0.n)) | int((v181_z >= P0.batches)))) {
        return;
    }
    ulong v182_base = w_mul(w_mul(ulong(v181_z), ulong(P0.splits)), ulong(P0.n));
    long v183_s = long(long(0L));
    const uint hi185 = P0.splits;
    for (uint i184 = uint(uint(0)); i184 < hi185; i184 = i184 + uint(1)) {
        v183_s = w_add(v183_s, b_P[w_add(w_add(v182_base, w_mul(ulong(i184), ulong(P0.n))), ulong(v180_x))]);
    }
    b_C[w_add(w_mul(ulong(v181_z), ulong(P0.n)), ulong(v180_x))] = v183_s;
}
