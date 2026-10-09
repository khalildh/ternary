// Exact integer GEMM for the Apple GPU: the non-ternary products of the integer trainer
// (examples/train_int.tern): the int8 x int8 weight gradient (outer_acc8), and the tied
// head / embedding products (ihead_bwd's dh and dE when its terms are too wide for the float-split
// kernels of tern/metal/ihead.metal, which also hold the head's forward).
//
// Embedded into tern/rt_metal.m (after matmul.metal) and compiled with it at the first GPU call.
//
//   C[m * ldc + n] = sum_k a(m, k) * B[k * sbk + n * sbn]      (int64 out)
//   a(m, k) = A[m * sam + k * sak], or with a per-k scale S: rshr(A[...] * S[k], 16)
//             (rshr(v, 16) = (v + 2^15) >> 16, arithmetic: the head's u / w terms)
//
// A is the int64 data of a tern `ints` value, read in place with any strides, so every layout
// (A^T B, A B^T, A B) is the same kernel; B is int64 too, or int8 (the embedding matrix's
// bytes). Instances:
//   gemm_i8:    int8-valued A and B (int64 storage), int32 products and int32 accumulation
//               (outer_acc8: the CPU's SDOT kernel accumulates in int32 too);
//   gemm_i8_b8: int8-valued A, int8 B, int32 accumulation (the head's logits);
//   gemm_s_b8:  scaled int64 A, int8 B, int64 accumulation (the head's dh);
//   gemm_s:     scaled int64 A, int64 B, int64 accumulation (the head's dE).
// Integer addition is associative (int32 / int64 wrap modulo 2^32 / 2^64 on both sides), so
// any summation order gives the CPU kernels' bits: bit-identical. Tiles: 64 x 64 outputs per threadgroup of
// 256 threads (4 x 4 outputs each), K in slices of 16 through threadgroup memory.

#include <metal_stdlib>
using namespace metal;

struct gemm_params {
    uint M, N, K;
    uint pad;
    ulong sam, sak, sbk, sbn, ldc;
};

constant constexpr uint BM = 64, BN = 64, BK = 16;

// GUARD: in a GPU batch the int64 products queued after ihead_bwd's float-split kernels run only when
// those flagged a term too wide for them (bit 0 of `guard`), replacing their result
template <typename TB, typename V, typename ACC, bool SCALE, bool GUARD>
kernel void gemm(device const long *A [[buffer(0)]],
                 device const TB *B [[buffer(1)]],
                 device long *C [[buffer(2)]],
                 constant gemm_params &p [[buffer(3)]],
                 device const long *S [[buffer(4)]],
                 device const uint *guard [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]]) {
    if (GUARD && !(guard[0] & 1u)) return;
    threadgroup V As[BK][BM + 1];
    threadgroup V Bs[BK][BN + 1];
    const uint m0 = tg.y * BM, n0 = tg.x * BN;
    const uint tm = tid / 16, tn = tid % 16;  // this thread: rows m0 + tm + 16 i, cols n0 + tn + 16 j
    ACC acc[4][4];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) acc[i][j] = 0;
    const bool a_kfast = p.sak == 1, b_kfast = p.sbk == 1;
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint e = tid; e < BK * BM; e += 256) {
            uint kk, mm;
            if (a_kfast) kk = e % BK, mm = e / BK;  // consecutive threads read consecutive k
            else mm = e % BM, kk = e / BM;
            uint m = m0 + mm, k = k0 + kk;
            V v = 0;
            if (m < p.M && k < p.K) {
                long x = A[(ulong)m * p.sam + (ulong)k * p.sak];
                if (SCALE) x = (x * S[k] + 32768) >> 16;
                v = (V)x;
            }
            As[kk][mm] = v;
        }
        for (uint e = tid; e < BK * BN; e += 256) {
            uint kk, nn;
            if (b_kfast) kk = e % BK, nn = e / BK;
            else nn = e % BN, kk = e / BN;
            uint n = n0 + nn, k = k0 + kk;
            Bs[kk][nn] = (n < p.N && k < p.K) ? (V)B[(ulong)k * p.sbk + (ulong)n * p.sbn] : (V)0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk++) {
            ACC a[4], b[4];
            for (uint i = 0; i < 4; i++) a[i] = (ACC)As[kk][tm + 16 * i];
            for (uint j = 0; j < 4; j++) b[j] = (ACC)Bs[kk][tn + 16 * j];
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; i++) {
        uint m = m0 + tm + 16 * i;
        if (m >= p.M) continue;
        for (uint j = 0; j < 4; j++) {
            uint n = n0 + tn + 16 * j;
            if (n < p.N) C[(ulong)m * p.ldc + n] = (long)acc[i][j];
        }
    }
}

#define GEMM(name, TB, V, ACC, SC, G)                                                                         \
    template [[host_name(name)]] kernel void gemm<TB, V, ACC, SC, G>(device const long *, device const TB *, \
                                                                     device long *, constant gemm_params &,  \
                                                                     device const long *, device const uint *, uint2, uint);
GEMM("gemm_i8", long, char, int, false, false)
GEMM("gemm_i8_b8", char, char, int, false, false)
GEMM("gemm_s_b8", char, long, long, true, false)
GEMM("gemm_s", long, long, long, true, false)
GEMM("gemm_s_b8_g", char, long, long, true, true)
GEMM("gemm_s_g", long, long, long, true, true)
