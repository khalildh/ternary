// Generated from tern/gpu/igemm.tern by `uv run python -m tern.gpuk_msl tern/gpu/igemm.tern` (tern/gpuk_msl.py). Do not edit.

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

inline uint f_tile_ix(uint a_e, bool a_kfast, uint a_w, thread const tern_ids &I) {
    return (a_kfast ? w_floormod(a_e, uint(16)) : w_floordiv(a_e, a_w));
    return uint(0);
}

inline uint f_tile_rc(uint a_e, bool a_kfast, uint a_w, thread const tern_ids &I) {
    return (a_kfast ? w_floordiv(a_e, uint(16)) : w_floormod(a_e, a_w));
    return uint(0);
}

inline long f_a_value(device const long *a_A, device const long *a_S, uint a_m, uint a_k, ulong a_sam, ulong a_sak, bool a_scale, thread const tern_ids &I) {
    long v1_x = a_A[w_add(w_mul(ulong(a_m), a_sam), w_mul(ulong(a_k), a_sak))];
    if (a_scale) {
        v1_x = w_shr(w_add(w_mul(v1_x, a_S[a_k]), long(32768L)), ulong(long(16L)));
    }
    return v1_x;
    return long(0L);
}

inline void f_load_a8(device const long *a_A, device const long *a_S, threadgroup char *a_As, uint a_k0, uint a_M, uint a_K, ulong a_sam, ulong a_sak, thread const tern_ids &I) {
    uint v2_e = I.lindex;
    while (true) {
        if (!((v2_e < uint(1024)))) break;
        const uint t4 = f_tile_ix(v2_e, (a_sak == 1UL), uint(64), I);
        uint v3_kk = t4;
        const uint t6 = f_tile_rc(v2_e, (a_sak == 1UL), uint(64), I);
        uint v5_mm = t6;
        char v7_v = char(long(0L));
        if (bool(int((w_add(w_mul(I.tgid.y, uint(64)), v5_mm) < a_M)) & int((w_add(a_k0, v3_kk) < a_K)))) {
            const long t8 = f_a_value(a_A, a_S, w_add(w_mul(I.tgid.y, uint(64)), v5_mm), w_add(a_k0, v3_kk), a_sam, a_sak, false, I);
            v7_v = char(t8);
        }
        a_As[w_add(w_mul(v3_kk, uint(65)), v5_mm)] = v7_v;
        v2_e = w_add(v2_e, uint(256));
    }
}

inline void f_load_a64(device const long *a_A, device const long *a_S, threadgroup long *a_As, uint a_k0, uint a_M, uint a_K, ulong a_sam, ulong a_sak, thread const tern_ids &I) {
    uint v9_e = I.lindex;
    while (true) {
        if (!((v9_e < uint(1024)))) break;
        const uint t11 = f_tile_ix(v9_e, (a_sak == 1UL), uint(64), I);
        uint v10_kk = t11;
        const uint t13 = f_tile_rc(v9_e, (a_sak == 1UL), uint(64), I);
        uint v12_mm = t13;
        long v14_v = long(long(0L));
        if (bool(int((w_add(w_mul(I.tgid.y, uint(64)), v12_mm) < a_M)) & int((w_add(a_k0, v10_kk) < a_K)))) {
            const long t15 = f_a_value(a_A, a_S, w_add(w_mul(I.tgid.y, uint(64)), v12_mm), w_add(a_k0, v10_kk), a_sam, a_sak, true, I);
            v14_v = t15;
        }
        a_As[w_add(w_mul(v10_kk, uint(65)), v12_mm)] = v14_v;
        v9_e = w_add(v9_e, uint(256));
    }
}

inline void f_load_b64_8(device const long *a_B, threadgroup char *a_Bs, uint a_k0, uint a_N, uint a_K, ulong a_sbk, ulong a_sbn, thread const tern_ids &I) {
    uint v16_e = I.lindex;
    while (true) {
        if (!((v16_e < uint(1024)))) break;
        const uint t18 = f_tile_ix(v16_e, (a_sbk == 1UL), uint(64), I);
        uint v17_kk = t18;
        const uint t20 = f_tile_rc(v16_e, (a_sbk == 1UL), uint(64), I);
        uint v19_nn = t20;
        char v21_v = char(long(0L));
        if (bool(int((w_add(w_mul(I.tgid.x, uint(64)), v19_nn) < a_N)) & int((w_add(a_k0, v17_kk) < a_K)))) {
            v21_v = char(a_B[w_add(w_mul(ulong(w_add(a_k0, v17_kk)), a_sbk), w_mul(ulong(w_add(w_mul(I.tgid.x, uint(64)), v19_nn)), a_sbn))]);
        }
        a_Bs[w_add(w_mul(v17_kk, uint(65)), v19_nn)] = v21_v;
        v16_e = w_add(v16_e, uint(256));
    }
}

inline void f_load_b8_8(device const char *a_B, threadgroup char *a_Bs, uint a_k0, uint a_N, uint a_K, ulong a_sbk, ulong a_sbn, thread const tern_ids &I) {
    uint v22_e = I.lindex;
    while (true) {
        if (!((v22_e < uint(1024)))) break;
        const uint t24 = f_tile_ix(v22_e, (a_sbk == 1UL), uint(64), I);
        uint v23_kk = t24;
        const uint t26 = f_tile_rc(v22_e, (a_sbk == 1UL), uint(64), I);
        uint v25_nn = t26;
        char v27_v = char(long(0L));
        if (bool(int((w_add(w_mul(I.tgid.x, uint(64)), v25_nn) < a_N)) & int((w_add(a_k0, v23_kk) < a_K)))) {
            v27_v = a_B[w_add(w_mul(ulong(w_add(a_k0, v23_kk)), a_sbk), w_mul(ulong(w_add(w_mul(I.tgid.x, uint(64)), v25_nn)), a_sbn))];
        }
        a_Bs[w_add(w_mul(v23_kk, uint(65)), v25_nn)] = v27_v;
        v22_e = w_add(v22_e, uint(256));
    }
}

inline void f_load_b8_64(device const char *a_B, threadgroup long *a_Bs, uint a_k0, uint a_N, uint a_K, ulong a_sbk, ulong a_sbn, thread const tern_ids &I) {
    uint v28_e = I.lindex;
    while (true) {
        if (!((v28_e < uint(1024)))) break;
        const uint t30 = f_tile_ix(v28_e, (a_sbk == 1UL), uint(64), I);
        uint v29_kk = t30;
        const uint t32 = f_tile_rc(v28_e, (a_sbk == 1UL), uint(64), I);
        uint v31_nn = t32;
        long v33_v = long(long(0L));
        if (bool(int((w_add(w_mul(I.tgid.x, uint(64)), v31_nn) < a_N)) & int((w_add(a_k0, v29_kk) < a_K)))) {
            v33_v = long(a_B[w_add(w_mul(ulong(w_add(a_k0, v29_kk)), a_sbk), w_mul(ulong(w_add(w_mul(I.tgid.x, uint(64)), v31_nn)), a_sbn))]);
        }
        a_Bs[w_add(w_mul(v29_kk, uint(65)), v31_nn)] = v33_v;
        v28_e = w_add(v28_e, uint(256));
    }
}

inline void f_load_b64_64(device const long *a_B, threadgroup long *a_Bs, uint a_k0, uint a_N, uint a_K, ulong a_sbk, ulong a_sbn, thread const tern_ids &I) {
    uint v34_e = I.lindex;
    while (true) {
        if (!((v34_e < uint(1024)))) break;
        const uint t36 = f_tile_ix(v34_e, (a_sbk == 1UL), uint(64), I);
        uint v35_kk = t36;
        const uint t38 = f_tile_rc(v34_e, (a_sbk == 1UL), uint(64), I);
        uint v37_nn = t38;
        long v39_v = long(long(0L));
        if (bool(int((w_add(w_mul(I.tgid.x, uint(64)), v37_nn) < a_N)) & int((w_add(a_k0, v35_kk) < a_K)))) {
            v39_v = a_B[w_add(w_mul(ulong(w_add(a_k0, v35_kk)), a_sbk), w_mul(ulong(w_add(w_mul(I.tgid.x, uint(64)), v37_nn)), a_sbn))];
        }
        a_Bs[w_add(w_mul(v35_kk, uint(65)), v37_nn)] = v39_v;
        v34_e = w_add(v34_e, uint(256));
    }
}

inline void f_step32(threadgroup char *a_As, threadgroup char *a_Bs, thread int *a_acc, thread const tern_ids &I) {
    uint v40_tm = w_floordiv(I.lindex, uint(16));
    uint v41_tn = w_floormod(I.lindex, uint(16));
    const uint hi43 = uint(16);
    _Pragma("unroll")
    for (uint i42 = uint(uint(0)); i42 < hi43; i42 = i42 + uint(1)) {
        const uint hi45 = uint(4);
        _Pragma("unroll")
        for (uint i44 = uint(uint(0)); i44 < hi45; i44 = i44 + uint(1)) {
            int v46_a = int(a_As[w_add(w_add(w_mul(i42, uint(65)), v40_tm), w_mul(uint(16), i44))]);
            const uint hi48 = uint(4);
            _Pragma("unroll")
            for (uint i47 = uint(uint(0)); i47 < hi48; i47 = i47 + uint(1)) {
                a_acc[w_add(w_mul(uint(4), i44), i47)] = w_add(a_acc[w_add(w_mul(uint(4), i44), i47)], w_mul(v46_a, int(a_Bs[w_add(w_add(w_mul(i42, uint(65)), v41_tn), w_mul(uint(16), i47))])));
            }
        }
    }
}

inline void f_step64(threadgroup long *a_As, threadgroup long *a_Bs, thread long *a_acc, thread const tern_ids &I) {
    uint v49_tm = w_floordiv(I.lindex, uint(16));
    uint v50_tn = w_floormod(I.lindex, uint(16));
    const uint hi52 = uint(16);
    _Pragma("unroll")
    for (uint i51 = uint(uint(0)); i51 < hi52; i51 = i51 + uint(1)) {
        const uint hi54 = uint(4);
        _Pragma("unroll")
        for (uint i53 = uint(uint(0)); i53 < hi54; i53 = i53 + uint(1)) {
            long v55_a = a_As[w_add(w_add(w_mul(i51, uint(65)), v49_tm), w_mul(uint(16), i53))];
            const uint hi57 = uint(4);
            _Pragma("unroll")
            for (uint i56 = uint(uint(0)); i56 < hi57; i56 = i56 + uint(1)) {
                a_acc[w_add(w_mul(uint(4), i53), i56)] = w_add(a_acc[w_add(w_mul(uint(4), i53), i56)], w_mul(v55_a, a_Bs[w_add(w_add(w_mul(i51, uint(65)), v50_tn), w_mul(uint(16), i56))]));
            }
        }
    }
}

inline void f_store32(device long *a_C, thread int *a_acc, uint a_M, uint a_N, ulong a_ldc, thread const tern_ids &I) {
    const uint hi59 = uint(4);
    _Pragma("unroll")
    for (uint i58 = uint(uint(0)); i58 < hi59; i58 = i58 + uint(1)) {
        uint v60_m = w_add(w_add(w_mul(I.tgid.y, uint(64)), w_floordiv(I.lindex, uint(16))), w_mul(uint(16), i58));
        if ((v60_m < a_M)) {
            const uint hi62 = uint(4);
            _Pragma("unroll")
            for (uint i61 = uint(uint(0)); i61 < hi62; i61 = i61 + uint(1)) {
                uint v63_n = w_add(w_add(w_mul(I.tgid.x, uint(64)), w_floormod(I.lindex, uint(16))), w_mul(uint(16), i61));
                if ((v63_n < a_N)) {
                    a_C[w_add(w_mul(ulong(v60_m), a_ldc), ulong(v63_n))] = long(a_acc[w_add(w_mul(uint(4), i58), i61)]);
                }
            }
        }
    }
}

inline void f_store64(device long *a_C, thread long *a_acc, uint a_M, uint a_N, ulong a_ldc, thread const tern_ids &I) {
    const uint hi65 = uint(4);
    _Pragma("unroll")
    for (uint i64 = uint(uint(0)); i64 < hi65; i64 = i64 + uint(1)) {
        uint v66_m = w_add(w_add(w_mul(I.tgid.y, uint(64)), w_floordiv(I.lindex, uint(16))), w_mul(uint(16), i64));
        if ((v66_m < a_M)) {
            const uint hi68 = uint(4);
            _Pragma("unroll")
            for (uint i67 = uint(uint(0)); i67 < hi68; i67 = i67 + uint(1)) {
                uint v69_n = w_add(w_add(w_mul(I.tgid.x, uint(64)), w_floormod(I.lindex, uint(16))), w_mul(uint(16), i67));
                if ((v69_n < a_N)) {
                    a_C[w_add(w_mul(ulong(v66_m), a_ldc), ulong(v69_n))] = a_acc[w_add(w_mul(uint(4), i64), i67)];
                }
            }
        }
    }
}

struct gemm_i8_p0 {
    uint M;
    uint N;
    uint K;
    uint pad;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong ldc;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_i8(device const long *b_A [[buffer(0)]],
        device const long *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant gemm_i8_p0 &P0 [[buffer(3)]],
        device const long *b_S [[buffer(4)]],
        device const uint *b_guard [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup char v70_As[1040];
    threadgroup char v71_Bs[1040];
    int v72_acc[16] = {};
    uint v73_k0 = uint(0);
    while (true) {
        if (!((v73_k0 < P0.K))) break;
        f_load_a8(b_A, b_S, v70_As, v73_k0, P0.M, P0.K, P0.sam, P0.sak, I);
        f_load_b64_8(b_B, v71_Bs, v73_k0, P0.N, P0.K, P0.sbk, P0.sbn, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_step32(v70_As, v71_Bs, v72_acc, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v73_k0 = w_add(v73_k0, uint(16));
    }
    f_store32(b_C, v72_acc, P0.M, P0.N, P0.ldc, I);
}

struct gemm_i8_b8_p0 {
    uint M;
    uint N;
    uint K;
    uint pad;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong ldc;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_i8_b8(device const long *b_A [[buffer(0)]],
        device const char *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant gemm_i8_b8_p0 &P0 [[buffer(3)]],
        device const long *b_S [[buffer(4)]],
        device const uint *b_guard [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup char v74_As[1040];
    threadgroup char v75_Bs[1040];
    int v76_acc[16] = {};
    uint v77_k0 = uint(0);
    while (true) {
        if (!((v77_k0 < P0.K))) break;
        f_load_a8(b_A, b_S, v74_As, v77_k0, P0.M, P0.K, P0.sam, P0.sak, I);
        f_load_b8_8(b_B, v75_Bs, v77_k0, P0.N, P0.K, P0.sbk, P0.sbn, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_step32(v74_As, v75_Bs, v76_acc, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v77_k0 = w_add(v77_k0, uint(16));
    }
    f_store32(b_C, v76_acc, P0.M, P0.N, P0.ldc, I);
}

inline void f_gemm_s8(device const long *a_A, device const char *a_B, device long *a_C, uint a_M, uint a_N, uint a_K, ulong a_sam, ulong a_sak, ulong a_sbk, ulong a_sbn, ulong a_ldc, device const long *a_S, threadgroup long *a_As, threadgroup long *a_Bs, thread long *a_acc, thread const tern_ids &I) {
    uint v78_k0 = uint(0);
    while (true) {
        if (!((v78_k0 < a_K))) break;
        f_load_a64(a_A, a_S, a_As, v78_k0, a_M, a_K, a_sam, a_sak, I);
        f_load_b8_64(a_B, a_Bs, v78_k0, a_N, a_K, a_sbk, a_sbn, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_step64(a_As, a_Bs, a_acc, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v78_k0 = w_add(v78_k0, uint(16));
    }
    f_store64(a_C, a_acc, a_M, a_N, a_ldc, I);
}

inline void f_gemm_s64(device const long *a_A, device const long *a_B, device long *a_C, uint a_M, uint a_N, uint a_K, ulong a_sam, ulong a_sak, ulong a_sbk, ulong a_sbn, ulong a_ldc, device const long *a_S, threadgroup long *a_As, threadgroup long *a_Bs, thread long *a_acc, thread const tern_ids &I) {
    uint v79_k0 = uint(0);
    while (true) {
        if (!((v79_k0 < a_K))) break;
        f_load_a64(a_A, a_S, a_As, v79_k0, a_M, a_K, a_sam, a_sak, I);
        f_load_b64_64(a_B, a_Bs, v79_k0, a_N, a_K, a_sbk, a_sbn, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        f_step64(a_As, a_Bs, a_acc, I);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v79_k0 = w_add(v79_k0, uint(16));
    }
    f_store64(a_C, a_acc, a_M, a_N, a_ldc, I);
}

struct gemm_s_b8_p0 {
    uint M;
    uint N;
    uint K;
    uint pad;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong ldc;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_s_b8(device const long *b_A [[buffer(0)]],
        device const char *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant gemm_s_b8_p0 &P0 [[buffer(3)]],
        device const long *b_S [[buffer(4)]],
        device const uint *b_guard [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup long v80_As[1040];
    threadgroup long v81_Bs[1040];
    long v82_acc[16] = {};
    f_gemm_s8(b_A, b_B, b_C, P0.M, P0.N, P0.K, P0.sam, P0.sak, P0.sbk, P0.sbn, P0.ldc, b_S, v80_As, v81_Bs, v82_acc, I);
}

struct gemm_s_p0 {
    uint M;
    uint N;
    uint K;
    uint pad;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong ldc;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_s(device const long *b_A [[buffer(0)]],
        device const long *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant gemm_s_p0 &P0 [[buffer(3)]],
        device const long *b_S [[buffer(4)]],
        device const uint *b_guard [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup long v83_As[1040];
    threadgroup long v84_Bs[1040];
    long v85_acc[16] = {};
    f_gemm_s64(b_A, b_B, b_C, P0.M, P0.N, P0.K, P0.sam, P0.sak, P0.sbk, P0.sbn, P0.ldc, b_S, v83_As, v84_Bs, v85_acc, I);
}

struct gemm_s_b8_g_p0 {
    uint M;
    uint N;
    uint K;
    uint pad;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong ldc;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_s_b8_g(device const long *b_A [[buffer(0)]],
        device const char *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant gemm_s_b8_g_p0 &P0 [[buffer(3)]],
        device const long *b_S [[buffer(4)]],
        device const uint *b_guard [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup long v86_As[1040];
    threadgroup long v87_Bs[1040];
    long v88_acc[16] = {};
    if (((b_guard[uint(0)] & uint(1)) == uint(0))) {
        return;
    }
    f_gemm_s8(b_A, b_B, b_C, P0.M, P0.N, P0.K, P0.sam, P0.sak, P0.sbk, P0.sbn, P0.ldc, b_S, v86_As, v87_Bs, v88_acc, I);
}

struct gemm_s_g_p0 {
    uint M;
    uint N;
    uint K;
    uint pad;
    ulong sam;
    ulong sak;
    ulong sbk;
    ulong sbn;
    ulong ldc;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_s_g(device const long *b_A [[buffer(0)]],
        device const long *b_B [[buffer(1)]],
        device long *b_C [[buffer(2)]],
        constant gemm_s_g_p0 &P0 [[buffer(3)]],
        device const long *b_S [[buffer(4)]],
        device const uint *b_guard [[buffer(5)]],
        uint3 _gid [[thread_position_in_grid]],
        uint3 _lid [[thread_position_in_threadgroup]],
        uint3 _tgid [[threadgroup_position_in_grid]],
        uint3 _ng [[threadgroups_per_grid]],
        uint _li [[thread_index_in_threadgroup]],
        uint _lane [[thread_index_in_simdgroup]],
        uint _sg [[simdgroup_index_in_threadgroup]]) {
    const tern_ids I = {_gid, _lid, _tgid, _ng, _li, _lane, _sg};
    threadgroup long v89_As[1040];
    threadgroup long v90_Bs[1040];
    long v91_acc[16] = {};
    if (((b_guard[uint(0)] & uint(1)) == uint(0))) {
        return;
    }
    f_gemm_s64(b_A, b_B, b_C, P0.M, P0.N, P0.K, P0.sam, P0.sak, P0.sbk, P0.sbn, P0.ldc, b_S, v89_As, v90_Bs, v91_acc, I);
}
