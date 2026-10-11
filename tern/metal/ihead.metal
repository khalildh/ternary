// The tied int8 output head, the integer cross-entropy and the head's backward products of the
// integer trainer (examples/train_int.tern) on the Apple GPU, bit-identical to the CPU
// (tern/intref_train.py (the spec; the C builtin is retired) head_chunk / loss_row, tern/intref_bwd.py (the spec) head_dh / head_dE). Embedded into
// tern/rt_metal.m.
//
//   dot[n][r]  = sum_c q[n][c] E[r][c]                         int8 x int8, int32 sums (the CPU's SDOT)
//   logit[n][r] = sat(rshr(dot * rshr(Es[r] a[n], 24), 16), 32)  Q16
//   m = max_r logit, S = sum_r iexp(logit - m)                  lmx, lsum (int64 sums)
//   loss[n] = iln(S) - (logit[n][t] - m)                        Q16
//   dlogits[n][r] = ((iexp(logit - m) << 24) + S/2) / S - [r == t] 2^24     Q24
//
// Kernels:
//   head_logits_i32 / head_logits_i64: 64 x 64 output tiles (as tern/metal/igemm.metal; exact float
//       multiply-adds of the int8 values), with the rescale and saturation applied before the
//       store; int32 logits into a scratch buffer (ihead_loss: they never leave the GPU), or int64
//       into the tern array (ihead_seq).
//   head_loss: one threadgroup per row over the int32 logits: max, sum, loss and the dlogits row.
//   head_bwd_b8 / head_bwd_b64: ihead_bwd's dh and dE (int64 sums of exact float partial sums).
// Integer addition is associative and every other step is the CPU's formula on the same integers,
// so the result does not depend on the order of the sums. The loss kernel runs after the logits
// kernel in the same command buffer (a separate encoder: Metal orders them).

#include <metal_stdlib>
using namespace metal;

struct head_params {
    uint N, V, D, pad;
};

constant constexpr uint BM = 64, BN = 64, BK = 16, NT = 256;
constant constexpr long LN2_S = 45426;
constant constexpr long EXP_C0 = 127494503, EXP_C1 = 515997870, EXP_C2 = 1070942615, EXP_C3 = 1073682383;
constant constexpr long LN_C[7] = {-18698223, 88789040, -204391413, 339031100, -534050424, 1073578290, 1581};
constant constexpr long LN2_30 = 744261118;
constant constexpr uint F_PL = 24, F_LN = 30, F_LOSS = 16;

static inline long rshr(long v, uint s) { return s > 0 ? (v + (1L << (s - 1))) >> s : v; }

// exp(d / 2^16) in Q30 for d <= 0 (intref.iexp): z = -d / ln2 (truncated), 0 once z > 40
static inline long iexp(long d) {
    if (-d >= 41 * LN2_S) return 0;
    uint nd = uint(-d), z = nd / uint(LN2_S);
    long r = d + long(z) * LN2_S, y = EXP_C0;
    y = rshr(y * r, 16) + EXP_C1;
    y = rshr(y * r, 16) + EXP_C2;
    y = rshr(y * r, 16) + EXP_C3;
    return rshr(y, z);
}

// ln(S / 2^30) in Q16 for 0 < S < 2^62 (intref_train.iln)
static inline long iln(long S) {
    long k = 63 - long(clz(S)), f = k >= F_LN ? S >> (k - F_LN) : S << (F_LN - k);
    long u = f - (1L << F_LN), y = LN_C[0];
    for (uint i = 1; i < 7; i++) y = rshr(y * u, F_LN) + LN_C[i];
    return rshr((k - F_LN) * LN2_30 + y, F_LN - F_LOSS);
}

// iexp(l - m) for int32 l <= m, in 32-bit operations (the GPU's 64-bit multiply and divide are
// slow): the formula of iexp above, as in tern/rt_ifast.h iexp4 (whose bounds are checked for every
// input by tests/test_ifast.py): nd = m - l clamped to 41 LN2_S (beyond, z > 40 and the result is
// 0 either way), z = nd // 45426 = (nd 1512779) >> 36, r = z LN2_S - nd in (-LN2_S, 0], every y in
// [0, 2^30] with |y r| < 2^46 (exact as a 64-bit product of two int32), and rshr(y, z) = 0 for
// z >= 31 as y < 2^30.
static inline int iexp32(int l, int m) {
    uint nd = min(uint(m) - uint(l), uint(41 * LN2_S));  // m - l is in [0, 2^32)
    uint z = mulhi(nd, 1512779u) >> 4;
    int r = int(z * uint(LN2_S)) - int(nd), y = int(EXP_C0);
    y = int((as_type<long>(uint2(uint(y * r), uint(mulhi(y, r)))) + 32768) >> 16) + int(EXP_C1);
    y = int((as_type<long>(uint2(uint(y * r), uint(mulhi(y, r)))) + 32768) >> 16) + int(EXP_C2);
    y = int((as_type<long>(uint2(uint(y * r), uint(mulhi(y, r)))) + 32768) >> 16) + int(EXP_C3);
    return z >= 31 ? 0 : z == 0 ? y : (y + (1 << (z - 1))) >> z;
}

// floor(num / S) for 0 <= num < 2^63 and 0 < S, given rcp = 1 / float(S): a float estimate
// (clamped to [0, 2^31)), refined once from the exact remainder, then corrected to the exact
// quotient. q S is formed from 32-bit pieces (q < 2^32): exact modulo 2^64, and the true
// remainder num - q S is small (a few S) after the estimate, so it is exact too.
static inline long mul_q(long S, uint q) {  // S q modulo 2^64
    uint2 s = as_type<uint2>(S);
    return as_type<long>(uint2(s.x * q, mulhi(s.x, q) + s.y * q));
}
static inline long divp(long num, long S, float rcp) {
    long q = long(min(float(num) * rcp, 2147483647.0f)), r = num - mul_q(S, uint(q));
    q = max(q + long(float(r) * rcp), 0L);
    r = num - mul_q(S, uint(q));
    while (r < 0) q--, r += S;
    while (r >= S) q++, r -= S;
    return q;
}

// ---- logits: Q (N x D, int8 values in int64) against E (V x D, int8), rescaled per (n, r)

template <typename OUT>
kernel void head_logits(device const long *Q [[buffer(0)]],
                        device const char *E [[buffer(1)]],
                        device const long *Es [[buffer(2)]],
                        device const long *A [[buffer(3)]],
                        device OUT *L [[buffer(4)]],
                        constant head_params &p [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    // 8 x 8 float matrix multiply-adds of the int8 values: exact while every partial sum is an
    // integer below 2^24 in magnitude, i.e. for up to 2^24 / (127 128) > 1024 terms (q is checked
    // to [-127, 127]): spilled to `F` and added into the int32 sums every 64 slices of 16 and at the
    // end. Each simdgroup owns a 16 x 32 region (2 x 4 blocks); lane l reads row q, column l of it.
    threadgroup float As[BM][BK], Bs[BK][BN], F[8][16 * 32];
    const uint m0 = tg.y * BM, n0 = tg.x * BN, sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    int acc[16];
    for (uint q = 0; q < 16; q++) acc[q] = 0;
    simdgroup_float8x8 c[2][4], a[2], b[4];
    for (uint mi = 0; mi < 2; mi++)
        for (uint ni = 0; ni < 4; ni++) c[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0, slice = 0; k0 < p.D; k0 += BK, slice++) {
        for (uint e = tid; e < BK * BM; e += NT) {
            uint kk = e % BK, mm = e / BK, m = m0 + mm, k = k0 + kk;
            As[mm][kk] = (m < p.N && k < p.D) ? float(char(Q[(ulong)m * p.D + k])) : 0.0f;
        }
        for (uint e = tid; e < BK * BN; e += NT) {
            uint kk = e % BK, nn = e / BK, n = n0 + nn, k = k0 + kk;
            Bs[kk][nn] = (n < p.V && k < p.D) ? float(E[(ulong)n * p.D + k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k8 = 0; k8 < BK; k8 += 8) {
            for (uint mi = 0; mi < 2; mi++) simdgroup_load(a[mi], &As[sm + 8 * mi][k8], BK);
            for (uint ni = 0; ni < 4; ni++) simdgroup_load(b[ni], &Bs[k8][sn + 8 * ni], BN);
            for (uint mi = 0; mi < 2; mi++)
                for (uint ni = 0; ni < 4; ni++) simdgroup_multiply_accumulate(c[mi][ni], a[mi], b[ni], c[mi][ni]);
        }
        if (slice % 64 == 63 || k0 + BK >= p.D) {
            for (uint mi = 0; mi < 2; mi++)
                for (uint ni = 0; ni < 4; ni++) {
                    simdgroup_store(c[mi][ni], &F[sg][8 * mi * 32 + 8 * ni], 32);
                    c[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = 0; q < 16; q++) acc[q] += int(F[sg][q * 32 + lane]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint n = n0 + sn + lane;
    if (n >= p.V) return;
    long es = Es[n];
    for (uint q = 0; q < 16; q++) {
        uint m = m0 + sm + q;
        if (m >= p.N) break;
        long k = rshr(es * A[m], 24);
        L[(ulong)m * p.V + n] = OUT(clamp(rshr(long(acc[q]) * k, 16), -2147483648L, 2147483647L));
    }
}

template [[host_name("head_logits_i32")]] kernel void head_logits<int>(
    device const long *, device const char *, device const long *, device const long *, device int *,
    constant head_params &, uint2, uint, uint, uint);
template [[host_name("head_logits_i64")]] kernel void head_logits<long>(
    device const long *, device const char *, device const long *, device const long *, device long *,
    constant head_params &, uint2, uint, uint, uint);

// ---- the cross-entropy of one row per threadgroup

kernel void head_loss(device const int *L [[buffer(0)]],
                      device const long *tgt [[buffer(1)]],
                      device long *loss [[buffer(2)]],
                      device long *lmx [[buffer(3)]],
                      device long *lsum [[buffer(4)]],
                      device long *dl [[buffer(5)]],
                      constant head_params &p [[buffer(6)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int red_m[NT / 32];
    threadgroup long red_s[NT];
    device const int *l = L + (ulong)row * p.V;
    device long *d = dl + (ulong)row * p.V;
    int m = l[0];
    for (uint i = tid; i < p.V; i += NT) m = max(m, l[i]);
    m = simd_max(m);
    if (lane == 0) red_m[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < NT / 32; s++) m = max(m, red_m[s]);
    long S = 0;
    for (uint i = tid; i < p.V; i += NT) S += iexp32(l[i], m);
    red_s[tid] = S;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = NT / 2; w > 0; w /= 2) {
        if (tid < w) red_s[tid] += red_s[tid + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    S = red_s[0];
    long h = S >> 1, t = tgt[row];
    float rcp = 1.0f / float(S);
    for (uint i = tid; i < p.V; i += NT) {
        long v = divp((long(iexp32(l[i], m)) << F_PL) + h, S, rcp);
        d[i] = (long)i == t ? v - (1L << F_PL) : v;
    }
    if (tid == 0) {
        lmx[row] = m;
        lsum[row] = S;
        loss[row] = iln(S) - (long(l[t]) - m);
    }
}

// ---- ihead_bwd's two products in exact float arithmetic (tern/intref_bwd.py (the spec) rt_ihead_bwd)
//
//   C[m * ldc + n] = sum_k u(m, k) B[k * sbk + n * sbn],  u(m, k) = rshr(A[m * sam + k * sak] S[k], 16)
//   dh: A = dlogits (T x V), S = the embedding scales, B = E (V x D int8);
//   dE: A = dlogits read transposed (V x T), S = the units a, B = q (T x D, int8 values in int64).
// The CPU (and igemm.metal's gemm_s / gemm_s_b8) sums the int64 products u b in int64. Here each
// u with |u| < 2^38 is split into three 13-bit pieces, u = u2 2^26 + u1 2^13 + u0 with u0, u1 in
// [0, 2^13) and u2 in [-2^12, 2^12), and the products of the pieces with the int8 b are summed in
// float (8 x 8 simdgroup matrix multiply-adds) over K slices of 16: every partial sum is an
// integer below 16 2^13 2^7 = 2^24 in magnitude, whatever the order, so float is exact (and the
// GPU's fastest path; its 64-bit integer multiply is emulated, its 32-bit one slower). Per slice
// the three exact sums, as integers, are added to int64 accumulators as s2 2^26 + s1 2^13 + s0 =
// sum u b (through threadgroup memory: lane l keeps column l of its simdgroup's 16 x 32 region), so
// C is the CPU's int64 sum (integer addition is associative). A u outside that range sets bit 0 of
// `flag` (the host reruns the int64 kernels); a dlogit outside (-2^31, 2^31) sets bit 1 (the host
// raises ihead_bwd's range error). B must be int8-valued (E is int8; the host checks q). The
// matrix unit does round like float beyond 2^24 (tests/test_gpu_training.py catches a missing
// flush of the forward's sums), so these bounds are what makes it exact.

// as igemm.metal's gemm_params, plus the split of K: threadgroup z sums k in [z kc, (z + 1) kc)
// into C + z cz (partial products, summed by head_sum; cz = 0 when unsplit)
struct bwd_params {
    uint M, N, K, kc;
    ulong sam, sak, sbk, sbn, ldc, cz;
};

constant constexpr long U_LIM = 1L << 38, DL_LIM = 1L << 31;
constant constexpr uint BMB = 32, BNB = 128;  // output tiles: all of D = 128 at once (A is prepared once per column tile)

template <typename TB>
kernel void head_bwd(device const long *A [[buffer(0)]],
                     device const TB *B [[buffer(1)]],
                     device long *C [[buffer(2)]],
                     constant bwd_params &p [[buffer(3)]],
                     device const long *S [[buffer(4)]],
                     device atomic_uint *flag [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    // A's three pieces as [m][k], B as [k][n]; per simdgroup a 16 x 32 output region (2 x 4 blocks of
    // 8 x 8), whose float sums are spilled to `F` once per slice and added into int64 per lane
    threadgroup float Ap[3][BMB][BK], Bs[BK][BNB], F[8][16 * 32];
    const uint kb = tg.z * p.kc, ke = min(p.K, kb + p.kc);
    C += tg.z * p.cz;
    const uint m0 = tg.y * BMB, n0 = tg.x * BNB, sm = (sg / 4) * 16, sn = (sg % 4) * 32;
    long acc[16];  // this lane: rows sm + q (q < 16), column sn + lane
    for (uint q = 0; q < 16; q++) acc[q] = 0;
    const bool a_kfast = p.sak == 1, b_kfast = p.sbk == 1;
    uint bad = 0;
    for (uint k0 = kb; k0 < ke; k0 += BK) {
        for (uint e = tid; e < BK * BMB; e += NT) {
            uint kk, mm;
            if (a_kfast) kk = e % BK, mm = e / BK;
            else mm = e % BMB, kk = e / BMB;
            uint m = m0 + mm, k = k0 + kk;
            long u = 0;
            if (m < p.M && k < ke) {
                long x = A[(ulong)m * p.sam + (ulong)k * p.sak];
                if (x <= -DL_LIM || x >= DL_LIM) bad |= 2;
                u = (x * S[k] + 32768) >> 16;
                if (u < -U_LIM || u >= U_LIM) bad |= 1;
            }
            Ap[0][mm][kk] = float(u & 8191);
            Ap[1][mm][kk] = float((u >> 13) & 8191);
            Ap[2][mm][kk] = float(u >> 26);
        }
        for (uint e = tid; e < BK * BNB; e += NT) {
            uint kk, nn;
            if (b_kfast) kk = e % BK, nn = e / BK;
            else nn = e % BNB, kk = e / BNB;
            uint n = n0 + nn, k = k0 + kk;
            Bs[kk][nn] = (n < p.N && k < ke) ? float(B[(ulong)k * p.sbk + (ulong)n * p.sbn]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pc = 0; pc < 3; pc++) {
            simdgroup_float8x8 c[2][4], a[2], b[4];
            for (uint mi = 0; mi < 2; mi++)
                for (uint ni = 0; ni < 4; ni++) c[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k8 = 0; k8 < BK; k8 += 8) {
                for (uint mi = 0; mi < 2; mi++) simdgroup_load(a[mi], &Ap[pc][sm + 8 * mi][k8], BK);
                for (uint ni = 0; ni < 4; ni++) simdgroup_load(b[ni], &Bs[k8][sn + 8 * ni], BNB);
                for (uint mi = 0; mi < 2; mi++)
                    for (uint ni = 0; ni < 4; ni++) simdgroup_multiply_accumulate(c[mi][ni], a[mi], b[ni], c[mi][ni]);
            }
            for (uint mi = 0; mi < 2; mi++)
                for (uint ni = 0; ni < 4; ni++) simdgroup_store(c[mi][ni], &F[sg][8 * mi * 32 + 8 * ni], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const long w = pc == 0 ? 1 : pc == 1 ? 8192 : 67108864;
            for (uint q = 0; q < 16; q++) acc[q] += long(int(F[sg][q * 32 + lane])) * w;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (bad) atomic_fetch_or_explicit(flag, bad, memory_order_relaxed);
    uint n = n0 + sn + lane;
    if (n < p.N)
        for (uint q = 0; q < 16; q++) {
            uint m = m0 + sm + q;
            if (m < p.M) C[(ulong)m * p.ldc + n] = acc[q];
        }
}

template [[host_name("head_bwd_b8")]] kernel void head_bwd<char>(device const long *, device const char *, device long *,
                                                                 constant bwd_params &, device const long *,
                                                                 device atomic_uint *, uint3, uint, uint, uint);
template [[host_name("head_bwd_b64")]] kernel void head_bwd<long>(device const long *, device const long *, device long *,
                                                                  constant bwd_params &, device const long *,
                                                                  device atomic_uint *, uint3, uint, uint, uint);

// C[i] = sum over the splits z of P[z n + i] (int64, wrapping like the CPU's sums)
kernel void head_sum(device const long *P [[buffer(0)]],
                     device long *C [[buffer(1)]],
                     constant uint2 &p [[buffer(2)]],  // n, splits
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.x) return;
    long s = 0;
    for (uint z = 0; z < p.y; z++) s += P[(ulong)z * p.x + i];
    C[i] = s;
}
