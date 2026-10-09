// The integer trainer's big products on the Apple GPU's 8 x 8 simdgroup matrix units, bit-identical
// to the CPU (tern/rt_int_train.c bl_chunk, tern/rt_train.c matvec_t_raw / outer8_rows). Embedded
// into tern/rt_metal.m.
//
//   BitLinear forward  Y[t][r] = sum_c W[r][c] X[t][c]   (W ternary, X int8; then the rescale)
//   dx = W^T e         Y[t][c] = sum_r W[r][c] E[t][r]   (E int8)
//   dW = sum_t e x^T   C[o][c] = sum_t E[t][o] X[t][c]   (int8 x int8, int32 sums like SDOT)
//
// Exactness. Every operand is an integer of at most 8 bits (trits, int8 in [-128, 127]), exact in
// half precision; the matrix unit multiplies half x half into float accumulators, and each product
// (|p| <= 2^14) is exact in float. A float sum of integers is exact while every partial sum is an
// integer of magnitude <= 2^24, whatever the order of the additions. So the float accumulators are
// added into 32-bit integers ("flushed") before that bound can be passed: every `flush` K slices of
// 32 terms, i.e. at most 2^24 / max|p| terms per flush: 2^24 / 128 = 131072 for the ternary
// products (4096 slices), 2^24 / 2^14 = 1024 for int8 x int8 (32 slices). The int32 sums wrap modulo
// 2^32 (as uint), like the CPU's SDOT lanes; the ternary sums never wrap (|sum| <= 128 K < 2^31).
// Integer addition is associative, so the result is the CPU's whatever the tiling or K split.
// (Checked on hardware: every int8 x int8 product through simdgroup_half8x8 -> float is exact,
// and a float sum past 2^24 does round: tests/test_gpu_training.py catches a missing flush.)
//
// Kernels:
//   mma_to_half:  int64 (R x L, row-major) -> zero-padded half (Rp x Lp), range check [lo, 127]
//   mma_trits:    the packed trits (tern/rt.c trits_t idx layout) -> zero-padded half W or W^T
//   mma_*:        the GEMM C = A B on padded half operands: 64 x 64 output tiles of 4 simdgroups
//                 (32 x 32 each: 4 x 4 blocks of 8 x 8), K in slices of 32 through threadgroup
//                 memory. A is [Mp][Kp] (k fast) or, `_km`, [Kp][Mp] (m fast; loaded transposed);
//                 B is [Kp][Np]. Epilogues: int64 sums (mma_i64*), the BitLinear rescale
//                 (mma_rs), or int32 partial sums of a K split into a scratch buffer (mma_part*),
//                 added by mma_sum.

#include <metal_stdlib>
using namespace metal;

constant constexpr uint BM = 64, BN = 64, BK = 32, NT = 128;
constant constexpr long ACC_MAX = 1L << 19;  // tern/rt_int_train.c: the rescale's accumulator bound

struct cvt_params {
    uint R, L, Rp, Lp;
    int lo, pad;
};

// dst[r][c] = src[r][c] as half (0 in the padding); flag bit 0 when a value is outside [lo, 127].
// Four elements per thread.
kernel void mma_to_half(device const long *src [[buffer(0)]],
                        device half *dst [[buffer(1)]],
                        device atomic_uint *flag [[buffer(2)]],
                        constant cvt_params &p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint c0 = gid.x * 4, r = gid.y;
    if (c0 >= p.Lp || r >= p.Rp) return;
    half4 v = 0;
    bool bad = false;
    if (r < p.R)
        for (uint i = 0; i < 4; i++) {
            uint c = c0 + i;
            if (c < p.L) {
                long x = src[(ulong)r * p.L + c];
                bad |= x < p.lo || x > 127;
                v[i] = half(float(int(clamp(x, -128L, 127L))));
            }
        }
    if (bad) atomic_fetch_or_explicit(flag, 1u, memory_order_relaxed);
    *(device half4 *)(dst + (ulong)r * p.Lp + c0) = v;
}

struct trits_params {
    uint rows, cols, groups, trans;  // W (rows x cols, idx layout); trans: write W^T
    uint Kp, Np, pad0, pad1;         // dst: Kp x Np
};

// dst[k][n] = W[k][n] (trans 0: dx's B, k = row r of W) or W[n][k] (trans 1: the forward's B, k =
// column c of W); 0 in the padding. idx[((r / 64) groups + c / 3) 64 + r % 64] holds the trits of
// columns 3g .. 3g + 2 of row r as the base-3 digits of (t0 + 1) + 3 (t1 + 1) + 9 (t2 + 1).
kernel void mma_trits(device const uchar *idx [[buffer(0)]],
                      device half *dst [[buffer(1)]],
                      constant trits_params &p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint n = gid.x, k = gid.y;
    if (n >= p.Np || k >= p.Kp) return;
    uint r = p.trans ? n : k, c = p.trans ? k : n;
    half v = 0;
    if (r < p.rows && c < p.cols) {
        uint e = idx[((ulong)(r / 64) * p.groups + c / 3) * 64 + r % 64], q = c % 3;
        uint d = q == 0 ? e % 3 : q == 1 ? e / 3 % 3 : e / 9;
        v = half(float(int(d) - 1));
    }
    dst[(ulong)k * p.Np + n] = v;
}

struct mma_params {
    uint M, N, slices, flush;  // real output size; K slices of BK (padded K / BK); slices per flush
    uint lda, ldb, kc, shift;  // A / B row lengths (padded); slices per K split; rescale shift
    ulong ldc, cz;             // output row stride; elements per K split part (mma_part)
    long scale, lo, hi;        // rescale: y = clamp(rshr(acc scale a[m], shift), lo, hi)
};

enum { EPI_I64, EPI_RS, EPI_PART };

template <bool AKM, uint EPI>
kernel void mma(device const half *A [[buffer(0)]],
                device const half *B [[buffer(1)]],
                device void *Cv [[buffer(2)]],
                constant mma_params &p [[buffer(3)]],
                device const long *U [[buffer(4)]],
                device atomic_uint *flag [[buffer(5)]],
                uint3 tg [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]],
                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[BM * BK], Bs[BK * BN];
    const uint m0 = tg.y * BM, n0 = tg.x * BN, sm = (sg / 2) * 32, sn = (sg % 2) * 32;
    const uint s0 = tg.z * p.kc, s1 = min(p.slices, s0 + p.kc);
    simdgroup_float8x8 c[4][4];
    uint acc[4][4][2];  // int32 sums, wrapping
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) {
            c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[i][j][0] = acc[i][j][1] = 0;
        }
    threadgroup uint4 *As4 = (threadgroup uint4 *)As, *Bs4 = (threadgroup uint4 *)Bs;
    for (uint s = s0, run = 0; s < s1; s++) {
        const uint k0 = s * BK;
        for (uint e = tid; e < BM * BK / 8; e += NT) {  // 8 halfs per uint4
            if (AKM) {  // A^T stored: [k][m], 8 uint4 per k row of the tile
                uint kk = e / (BM / 8), q = e % (BM / 8);
                As4[e] = *(device const uint4 *)(A + (ulong)(k0 + kk) * p.lda + m0 + 8 * q);
            } else {
                uint mm = e / (BK / 8), q = e % (BK / 8);
                As4[e] = *(device const uint4 *)(A + (ulong)(m0 + mm) * p.lda + k0 + 8 * q);
            }
        }
        for (uint e = tid; e < BK * BN / 8; e += NT) {
            uint kk = e / (BN / 8), q = e % (BN / 8);
            Bs4[e] = *(device const uint4 *)(B + (ulong)(k0 + kk) * p.ldb + n0 + 8 * q);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k8 = 0; k8 < BK; k8 += 8) {
            simdgroup_half8x8 a[4], b[4];
            for (uint i = 0; i < 4; i++) {
                if (AKM) simdgroup_load(a[i], &As[k8 * BM + sm + 8 * i], BM, ulong2(0, 0), true);
                else simdgroup_load(a[i], &As[(sm + 8 * i) * BK + k8], BK);
            }
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], &Bs[k8 * BN + sn + 8 * j], BN);
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (++run == p.flush || s + 1 == s1) {  // exact float sums (|.| <= 2^24) into int32
            run = 0;
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) {
                    auto v = c[i][j].thread_elements();
                    acc[i][j][0] += uint(int(v[0]));
                    acc[i][j][1] += uint(int(v[1]));
                    c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
        }
    }
    // this lane's elements of each 8 x 8 block: row fm, columns fn and fn + 1
    const uint qid = lane / 4, fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
    bool bad = false;
    for (uint i = 0; i < 4; i++) {
        uint m = m0 + sm + 8 * i + fm;
        if (m >= p.M) break;
        long cm = EPI == EPI_RS ? p.scale * U[m] : 0;
        for (uint j = 0; j < 4; j++)
            for (uint e = 0; e < 2; e++) {
                uint n = n0 + sn + 8 * j + fn + e;
                if (n >= p.N) continue;
                if (EPI == EPI_PART) {
                    ((device uint *)Cv)[tg.z * p.cz + (ulong)m * p.ldc + n] = acc[i][j][e];
                } else if (EPI == EPI_RS) {
                    long v = long(int(acc[i][j][e]));
                    bad |= v >= ACC_MAX || v <= -ACC_MAX;
                    v *= cm;
                    if (p.shift > 0) v = (v + (1L << (p.shift - 1))) >> p.shift;
                    ((device long *)Cv)[(ulong)m * p.ldc + n] = clamp(v, p.lo, p.hi);
                } else {
                    ((device long *)Cv)[(ulong)m * p.ldc + n] = long(int(acc[i][j][e]));
                }
            }
    }
    if (bad) atomic_fetch_or_explicit(flag, 2u, memory_order_relaxed);
}

#define MMA(name, AKM, EPI)                                                                                        \
    template [[host_name(name)]] kernel void mma<AKM, EPI>(device const half *, device const half *, device void *, \
                                                           constant mma_params &, device const long *,              \
                                                           device atomic_uint *, uint3, uint, uint, uint);
MMA("mma_i64", false, EPI_I64)
MMA("mma_rs", false, EPI_RS)
MMA("mma_i64_km", true, EPI_I64)
MMA("mma_part_km", true, EPI_PART)

// C[i] = the int32 sum (wrapping) over the K split parts z of P[z n + i], sign-extended to int64
kernel void mma_sum(device const uint *P [[buffer(0)]],
                    device long *C [[buffer(1)]],
                    constant uint2 &p [[buffer(2)]],  // n, parts
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.x) return;
    uint s = 0;
    for (uint z = 0; z < p.y; z++) s += P[(ulong)z * p.x + i];
    C[i] = long(int(s));
}
