// Ternary matmul kernels for the Apple GPU (Metal Shading Language).
//
// Embedded into tern/rt_metal.m with #embed and compiled once per process, at the
// first GPU call. Integer results are bit-identical to the CPU NEON kernel
// (tern/kernels.py): both are exact integer sums.
//
// Weights: the CPU layout of trits_t (tern/rt.c), read in place (zero-copy):
//   idx[(block * groups + g) * 64 + row % 64] = (t0+1) + 3(t1+1) + 9(t2+1)
// for the trits of columns 3g, 3g+1, 3g+2 of that row; padding is 13 (all zero).
//
// Activations: the int64 data of an `ints` value, read in place: token t's
// activation for column c is X[t * cols + c]; values must be int8 (checked here,
// reported through `bad`). Output: int64, Y[t * rows + r], written in place.
//
// Multiplication-free (T-MAC style, like the CPU kernel): for every group of 3
// columns and every token, the threadgroup builds the 27-entry table
// lut[e] = t0*x0 + t1*x1 + t2*x2 with adds and negations only, then each weight
// group costs one table lookup + one add per token. A table built once serves
// 64 * RB rows.

#include <metal_stdlib>
using namespace metal;

struct mm_params {
    uint rows, cols;     // shape of the matrix in idx (for the transposed product: of W^T)
    uint blocks, groups; // idx layout
    uint T;              // tokens
};

constant constexpr uint GC = 8;  // groups per table chunk

// Y[t][r] = sum_c W[r][c] X[t][c]. Thread (lane, s, ks): rows lane + 64 * (RB * tile.x + j),
// tokens TOK * tile.y + TT * s + k, group chunks ks, ks + KS, ... (a K split inside the
// threadgroup, summed through threadgroup memory at the end). 64 * TS * KS threads.
template <uint TT, uint TS, uint RB, uint KS>
kernel void mm(device const uchar *idx [[buffer(0)]],
               device const long *X [[buffer(1)]],
               device long *Y [[buffer(2)]],
               device atomic_uint *bad [[buffer(3)]],
               constant mm_params &p [[buffer(4)]],
               uint2 tg [[threadgroup_position_in_grid]],
               uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TOK = TT * TS;  // tokens per threadgroup
    constexpr uint NT = 64 * TS;   // threads per K slice
    threadgroup short lut[KS][GC][TS][27][TT];  // TT-token rows: a lookup reads TT * 2 contiguous bytes
    const uint ks = tid / NT, st = tid % NT, lane = st % 64, s = st / 64;
    const uint tok0 = tg.y * TOK;
    int acc[RB][TT];
    for (uint j = 0; j < RB; j++)
        for (uint k = 0; k < TT; k++) acc[j][k] = 0;
    const uint b0 = tg.x * RB;
    for (uint c0 = 0; c0 < p.groups; c0 += KS * GC) {
        const uint g0 = c0 + ks * GC;
        // build this slice's tables: entry (gl, tk) per pass
        for (uint i = st; i < GC * TOK; i += NT) {
            uint gl = i / TOK, tk = i % TOK, g = g0 + gl, tok = tok0 + tk;
            int x[3];
            for (uint q = 0; q < 3; q++) {
                uint c = 3 * g + q;
                long v = (tok < p.T && c < p.cols) ? X[(ulong)tok * p.cols + c] : 0;
                if (v < -128 || v > 127) {
                    atomic_fetch_or_explicit(bad, 1u, memory_order_relaxed);
                    v = 0;
                }
                x[q] = int(v);
            }
            int A[3] = {-x[0], 0, x[0]}, B[3] = {-x[1], 0, x[1]}, C[3] = {-x[2], 0, x[2]};
            for (uint c = 0; c < 3; c++)
                for (uint b = 0; b < 3; b++) {
                    int bc = B[b] + C[c];
                    for (uint a = 0; a < 3; a++) lut[ks][gl][tk / TT][a + 3 * b + 9 * c][tk % TT] = short(A[a] + bc);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gn = g0 < p.groups ? min(GC, p.groups - g0) : 0;
        for (uint gl = 0; gl < gn; gl++) {
            for (uint j = 0; j < RB; j++) {
                uint b = b0 + j;
                if (b >= p.blocks) break;
                uint e = idx[((ulong)b * p.groups + g0 + gl) * 64 + lane];
                threadgroup const short *row = lut[ks][gl][s][e];
                for (uint k = 0; k < TT; k++) acc[j][k] += row[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (KS > 1) {  // sum the K slices: slices > 0 park their sums, slice 0 adds them
        threadgroup int part[KS > 1 ? KS - 1 : 1][NT][RB * TT];
        if (ks > 0)
            for (uint j = 0; j < RB; j++)
                for (uint k = 0; k < TT; k++) part[ks - 1][st][j * TT + k] = acc[j][k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks > 0) return;
        for (uint q = 0; q + 1 < KS; q++)
            for (uint j = 0; j < RB; j++)
                for (uint k = 0; k < TT; k++) acc[j][k] += part[q][st][j * TT + k];
    }
    for (uint j = 0; j < RB; j++) {
        uint r = (b0 + j) * 64 + lane;
        if (r >= p.rows) break;
        for (uint k = 0; k < TT; k++) {
            uint tok = tok0 + s * TT + k;
            if (tok < p.T) Y[(ulong)tok * p.rows + r] = acc[j][k];
        }
    }
}

// Instances: name mm_TT_TS_RB_KS; the host picks one by T (tern/rt_metal.m, CONFIGS)
#define MM(TT, TS, RB, KS) \
    template [[host_name("mm_" #TT "_" #TS "_" #RB "_" #KS)]] kernel void mm<TT, TS, RB, KS>( \
        device const uchar *, device const long *, device long *, device atomic_uint *, \
        constant mm_params &, uint2, uint);
MM(1, 1, 1, 16)
MM(1, 4, 1, 4)
MM(2, 8, 1, 2)
MM(4, 8, 1, 1)
MM(8, 4, 4, 1)
MM(8, 4, 2, 1)
MM(16, 2, 4, 1)
MM(4, 4, 1, 2)
MM(8, 4, 1, 1)

// The idx layout of W^T (cols x rows) from that of W (rows x cols): one thread per
// output byte. q = output block * groups_t + output group; lane = row of W^T % 64.
// Output pattern for W^T row c (= column c of W) and its group gt covering W rows
// 3gt..3gt+2: digit k = W[3gt + k][c] + 1, which is digit c % 3 of W's pattern.
struct tr_params {
    uint rows, cols, groups;  // W
    uint blocks_t, groups_t;  // W^T
};

kernel void transpose_idx(device const uchar *idx [[buffer(0)]],
                          device uchar *out [[buffer(1)]],
                          constant tr_params &p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint lane = gid.x % 64, q = gid.y;  // q = bt * groups_t + gt
    uint bt = q / p.groups_t, gt = q % p.groups_t;
    uint c = bt * 64 + lane;
    if (bt >= p.blocks_t) return;
    uint e = 13;
    if (c < p.cols) {
        uint dshift = c % 3;
        uint pw = 1;
        e = 0;
        for (uint k = 0; k < 3; k++, pw *= 3) {
            uint r = 3 * gt + k;
            uint d = 1;  // digit of a zero trit
            if (r < p.rows) {
                uint src = idx[((ulong)(r / 64) * p.groups + c / 3) * 64 + r % 64];
                d = dshift == 0 ? src % 3 : dshift == 1 ? src / 3 % 3 : src / 9;
            }
            e += d * pw;
        }
    }
    out[(ulong)q * 64 + lane] = uchar(e);
}
