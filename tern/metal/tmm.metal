// Exact integer matrix products of tensor `@` (tern/rt_tensor.c t_matmul_gpu) on the Apple GPU's
// float matrix units, bit-identical to the CPU's int64 sums (wrapping modulo 2^64).
//
// Embedded into tern/rt_metal.m and compiled with the other kernels at the first GPU call.
//
//   C[z][m][n] = sum_k A(z, m, k) B(z, k, n)          int64 out, dense (z: batch)
//   A(z, m, k) = A[offA(z) + m sam + k sak], B(z, k, n) = B[offB(z) + k sbk + n sbn]
//
// A and B are int8 (int8 / trit tensors, read as they are) or int64, with any strides (views are
// read in place). Each int64 operand is split into pieces: v = sum_i p_i 2^(w i), the lower pieces
// unsigned w-bit, the top one signed; w = 13 against an int8 operand and 12 / 8 (A / B) when both
// are int64, so every product of two pieces is below 2^20 in magnitude and a sum of 16 of them below
// 2^24: float multiply-adds of such integers are exact in any order. The products of the pieces are
// summed per K slice of 16 on the 8 x 8 simdgroup float matrices, spilled through threadgroup memory
// and added as integers, shifted by w_a i + w_b j, into per-lane int64 accumulators (int8 x int8:
// one piece each, |a b| <= 2^14, so the float sums run over 64 slices before a spill). The number of
// pieces is taken per threadgroup and slice from the values actually loaded (an OR of their
// magnitudes), so int16-sized values cost 2 pieces, not 5. Integer addition is associative modulo
// 2^64, so the result is the CPU's whatever the order: bit-identical.
//
// Tiles: 64 x 64 outputs per threadgroup of 256 threads (8 simdgroups of 16 x 32). The grid's z
// covers batches x K splits: with a split, threadgroup z sums k in [s kc, (s + 1) kc) into the
// partial buffer and tmm_sum adds the partials up.

#include <metal_stdlib>
using namespace metal;

struct tmm_params {
    uint M, N, K, kc;          // kc: K per split (a multiple of 16)
    uint splits, nb, pad0, pad1;  // nb: batch axes (<= 4)
    ulong sam, sak, sbk, sbn;
    ulong bshape[4];           // batch axes (outer first)
    ulong bsa[4], bsb[4];      // their strides in A and B (0: broadcast)
};

constant constexpr uint BM = 64, BN = 64, BK = 16, NT = 256;


// piece i of v (w bits; the top piece np - 1 keeps the sign)
static inline float piece(long v, uint i, uint np, uint w) {
    long s = v >> (w * i);
    return float(i + 1 < np ? (s & ((1L << w) - 1)) : s);
}

// pieces needed for values of at most `bits` magnitude bits (v ^ (v >> 63)), plus the sign bit
static inline uint pieces(uint bits, uint w) { return max(1u, (bits + 1 + w - 1) / w); }

template <typename TA, typename TB>
kernel void tmm(device const TA *A [[buffer(0)]],
                device const TB *B [[buffer(1)]],
                device long *C [[buffer(2)]],
                constant tmm_params &p [[buffer(3)]],
                uint3 tg [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]],
                uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr bool WA = is_same<TA, long>::value, WB = is_same<TB, long>::value;
    constexpr uint wa = WA ? (WB ? 12 : 13) : 8, wb = WB ? (WA ? 8 : 13) : 8;
    constexpr uint FLUSH = (!WA && !WB) ? 64 : 1;  // slices summed in float before a spill
    threadgroup float As[BM][BK], Bs[BK][BN], F[8][16 * 32];
    threadgroup uint red[2][8];

    const uint split = tg.z % p.splits, batch = tg.z / p.splits;
    ulong oa = 0, ob = 0;
    for (uint d = p.nb, rest = batch; d-- > 0;) {
        uint x = rest % uint(p.bshape[d]);
        rest /= uint(p.bshape[d]);
        oa += x * p.bsa[d];
        ob += x * p.bsb[d];
    }
    A += oa;
    B += ob;
    C += (ulong)tg.z * p.M * p.N;  // the output of this batch, or (split) its partial sums
    const uint kb = split * p.kc, ke = min(p.K, kb + p.kc);
    const uint m0 = tg.y * BM, n0 = tg.x * BN, sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    const bool a_kfast = p.sak == 1, b_kfast = p.sbk == 1;

    long acc[16];
    for (uint q = 0; q < 16; q++) acc[q] = 0;
    simdgroup_float8x8 c[2][4], a[2], b[4];
    for (uint mi = 0; mi < 2; mi++)
        for (uint ni = 0; ni < 4; ni++) c[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint slice = 0;
    for (uint k0 = kb; k0 < ke; k0 += BK, slice++) {
        // the pieces this slice needs, from the magnitudes of the values loaded below
        uint npa = 1, npb = 1;
        if (WA || WB) {
            ulong ma = 0, mb = 0;
            if (WA)
                for (uint e = tid; e < BK * BM; e += NT) {
                    uint kk = a_kfast ? e % BK : e / BM, mm = a_kfast ? e / BK : e % BM, m = m0 + mm, k = k0 + kk;
                    long v = (m < p.M && k < ke) ? long(A[(ulong)m * p.sam + (ulong)k * p.sak]) : 0;
                    ma |= ulong(v ^ (v >> 63));
                }
            if (WB)
                for (uint e = tid; e < BK * BN; e += NT) {
                    uint kk = b_kfast ? e % BK : e / BN, nn = b_kfast ? e / BK : e % BN, n = n0 + nn, k = k0 + kk;
                    long v = (n < p.N && k < ke) ? long(B[(ulong)k * p.sbk + (ulong)n * p.sbn]) : 0;
                    mb |= ulong(v ^ (v >> 63));
                }
            uint ba = simd_max(uint(64 - clz(ma))), bb = simd_max(uint(64 - clz(mb)));  // bit lengths
            if (lane == 0) red[0][sg] = ba, red[1][sg] = bb;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ba = 0, bb = 0;
            for (uint s = 0; s < 8; s++) ba = max(ba, red[0][s]), bb = max(bb, red[1][s]);
            if (WA) npa = pieces(ba, wa);
            if (WB) npb = pieces(bb, wb);
        }
        for (uint pa = 0; pa < npa; pa++) {
            for (uint e = tid; e < BK * BM; e += NT) {
                uint kk = a_kfast ? e % BK : e / BM, mm = a_kfast ? e / BK : e % BM, m = m0 + mm, k = k0 + kk;
                long v = (m < p.M && k < ke) ? long(A[(ulong)m * p.sam + (ulong)k * p.sak]) : 0;
                As[mm][kk] = WA ? piece(v, pa, npa, wa) : float(v);
            }
            for (uint pb = 0; pb < npb; pb++) {
                if (pa == 0 || npb > 1)  // a single B piece stays loaded across A's pieces
                    for (uint e = tid; e < BK * BN; e += NT) {
                        uint kk = b_kfast ? e % BK : e / BN, nn = b_kfast ? e / BK : e % BN, n = n0 + nn, k = k0 + kk;
                        long v = (n < p.N && k < ke) ? long(B[(ulong)k * p.sbk + (ulong)n * p.sbn]) : 0;
                        Bs[kk][nn] = WB ? piece(v, pb, npb, wb) : float(v);
                    }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint shift = wa * pa + wb * pb;
                if (shift < 64) {  // higher products vanish modulo 2^64
                    for (uint k8 = 0; k8 < BK; k8 += 8) {
                        for (uint mi = 0; mi < 2; mi++) simdgroup_load(a[mi], &As[sm + 8 * mi][k8], BK);
                        for (uint ni = 0; ni < 4; ni++) simdgroup_load(b[ni], &Bs[k8][sn + 8 * ni], BN);
                        for (uint mi = 0; mi < 2; mi++)
                            for (uint ni = 0; ni < 4; ni++) simdgroup_multiply_accumulate(c[mi][ni], a[mi], b[ni], c[mi][ni]);
                    }
                    if (FLUSH == 1 || slice % FLUSH == FLUSH - 1 || k0 + BK >= ke) {
                        for (uint mi = 0; mi < 2; mi++)
                            for (uint ni = 0; ni < 4; ni++) {
                                simdgroup_store(c[mi][ni], &F[sg][8 * mi * 32 + 8 * ni], 32);
                                c[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint q = 0; q < 16; q++)
                            acc[q] = long(ulong(acc[q]) + (ulong(long(int(F[sg][q * 32 + lane]))) << shift));
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    uint n = n0 + sn + lane;
    if (n < p.N)
        for (uint q = 0; q < 16; q++) {
            uint m = m0 + sm + q;
            if (m < p.M) C[(ulong)m * p.N + n] = acc[q];
        }
}

#define TMM(name, TA, TB)                                                                                     \
    template [[host_name(name)]] kernel void tmm<TA, TB>(device const TA *, device const TB *, device long *, \
                                                         constant tmm_params &, uint3, uint, uint, uint);
TMM("tmm_8_8", char, char)
TMM("tmm_8_64", char, long)
TMM("tmm_64_8", long, char)
TMM("tmm_64_64", long, long)

// C[i] = sum over the splits s of P[(z splits + s) n + i] for each batch z (int64, wrapping)
kernel void tmm_sum(device const long *P [[buffer(0)]],
                    device long *C [[buffer(1)]],
                    constant uint3 &p [[buffer(2)]],  // M N, splits, batches
                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.x) return;
    ulong base = (ulong)gid.y * p.y * p.x;
    ulong s = 0;
    for (uint z = 0; z < p.y; z++) s += ulong(P[base + (ulong)z * p.x + gid.x]);
    C[(ulong)gid.y * p.x + gid.x] = long(s);
}
