// The tied int8 output head, the integer cross-entropy and the head's backward products of the
// integer trainer (examples/train_int.tern) on the Apple GPU, bit-identical to the CPU
// (tern/rt_int_train.c head_chunk / loss_row, tern/rt_int_bwd.c head_dh / head_dE). Embedded into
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
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float As[BK][BM + 1];
    threadgroup float Bs[BK][BN + 1];
    const uint m0 = tg.y * BM, n0 = tg.x * BN;
    const uint tm = tid / 16, tn = tid % 16;  // this thread: tokens m0 + tm + 16 i, vocab rows n0 + tn + 16 j
    // float multiply-adds of int8 values (the GPU's fast path; its integer multiply is slower):
    // exact while every partial sum is an integer below 2^24 in magnitude, i.e. for up to
    // 2^24 / 128^2 = 1024 terms: flushed into the int32 sums every 64 slices of 16
    int acc[4][4];
    float f[4][4];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) acc[i][j] = 0, f[i][j] = 0;
    for (uint k0 = 0, slice = 0; k0 < p.D; k0 += BK, slice++) {
        for (uint e = tid; e < BK * BM; e += NT) {
            uint kk = e % BK, mm = e / BK, m = m0 + mm, k = k0 + kk;
            As[kk][mm] = (m < p.N && k < p.D) ? float(char(Q[(ulong)m * p.D + k])) : 0.0f;
        }
        for (uint e = tid; e < BK * BN; e += NT) {
            uint kk = e % BK, nn = e / BK, n = n0 + nn, k = k0 + kk;
            Bs[kk][nn] = (n < p.V && k < p.D) ? float(E[(ulong)n * p.D + k]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk++) {
            float a[4], b[4];
            for (uint i = 0; i < 4; i++) a[i] = As[kk][tm + 16 * i];
            for (uint j = 0; j < 4; j++) b[j] = Bs[kk][tn + 16 * j];
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) f[i][j] = fma(a[i], b[j], f[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slice % 64 == 63 || k0 + BK >= p.D)
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) acc[i][j] += int(f[i][j]), f[i][j] = 0;
    }
    for (uint i = 0; i < 4; i++) {
        uint m = m0 + tm + 16 * i;
        if (m >= p.N) continue;
        long a = A[m];
        for (uint j = 0; j < 4; j++) {
            uint n = n0 + tn + 16 * j;
            if (n >= p.V) continue;
            long k = rshr(Es[n] * a, 24);
            L[(ulong)m * p.V + n] = OUT(clamp(rshr(long(acc[i][j]) * k, 16), -2147483648L, 2147483647L));
        }
    }
}

template [[host_name("head_logits_i32")]] kernel void head_logits<int>(
    device const long *, device const char *, device const long *, device const long *, device int *,
    constant head_params &, uint2, uint);
template [[host_name("head_logits_i64")]] kernel void head_logits<long>(
    device const long *, device const char *, device const long *, device const long *, device long *,
    constant head_params &, uint2, uint);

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

// ---- ihead_bwd's two products in exact float arithmetic (tern/rt_int_bwd.c rt_ihead_bwd)
//
//   C[m * ldc + n] = sum_k u(m, k) B[k * sbk + n * sbn],  u(m, k) = rshr(A[m * sam + k * sak] S[k], 16)
//   dh: A = dlogits (T x V), S = the embedding scales, B = E (V x D int8);
//   dE: A = dlogits read transposed (V x T), S = the units a, B = q (T x D, int8 values in int64).
// The CPU (and igemm.metal's gemm_s / gemm_s_b8) sums the int64 products u b in int64. Here each
// u with |u| < 2^38 is split into three 13-bit pieces, u = u2 2^26 + u1 2^13 + u0 with u0, u1 in
// [0, 2^13) and u2 in [-2^12, 2^12), and the products of the pieces with the int8 b are summed in
// float over K slices of 16: every partial sum is an integer below 16 2^13 2^7 = 2^24 in
// magnitude, so float is exact (and its multiply-add is the GPU's fastest instruction; its 64-bit
// integer multiply is emulated, its 32-bit one slower). Per slice the three exact sums, as
// integers, are added to int64 accumulators as s2 2^26 + s1 2^13 + s0 = sum u b: C is the CPU's
// int64 sum (integer addition is associative). A u outside that range sets bit 0 of `flag` (the
// host reruns the int64 kernels); a dlogit outside (-2^31, 2^31) sets bit 1 (the host raises
// ihead_bwd's range error). B must be int8-valued (E is int8; the host checks q).

struct gemm_params {
    uint M, N, K;
    uint pad;
    ulong sam, sak, sbk, sbn, ldc;
};

constant constexpr long U_LIM = 1L << 38, DL_LIM = 1L << 31;

template <typename TB>
kernel void head_bwd(device const long *A [[buffer(0)]],
                     device const TB *B [[buffer(1)]],
                     device long *C [[buffer(2)]],
                     constant gemm_params &p [[buffer(3)]],
                     device const long *S [[buffer(4)]],
                     device atomic_uint *flag [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float A0[BK][BM + 1], A1[BK][BM + 1], A2[BK][BM + 1], Bs[BK][BN + 1];
    const uint m0 = tg.y * BM, n0 = tg.x * BN;
    const uint tm = tid / 16, tn = tid % 16;
    long acc[4][4];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) acc[i][j] = 0;
    const bool a_kfast = p.sak == 1, b_kfast = p.sbk == 1;
    uint bad = 0;
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint e = tid; e < BK * BM; e += NT) {
            uint kk, mm;
            if (a_kfast) kk = e % BK, mm = e / BK;
            else mm = e % BM, kk = e / BM;
            uint m = m0 + mm, k = k0 + kk;
            long u = 0;
            if (m < p.M && k < p.K) {
                long x = A[(ulong)m * p.sam + (ulong)k * p.sak];
                if (x <= -DL_LIM || x >= DL_LIM) bad |= 2;
                u = (x * S[k] + 32768) >> 16;
                if (u < -U_LIM || u >= U_LIM) bad |= 1;
            }
            A0[kk][mm] = float(u & 8191);
            A1[kk][mm] = float((u >> 13) & 8191);
            A2[kk][mm] = float(u >> 26);
        }
        for (uint e = tid; e < BK * BN; e += NT) {
            uint kk, nn;
            if (b_kfast) kk = e % BK, nn = e / BK;
            else nn = e % BN, kk = e / BN;
            uint n = n0 + nn, k = k0 + kk;
            Bs[kk][nn] = (n < p.N && k < p.K) ? float(B[(ulong)k * p.sbk + (ulong)n * p.sbn]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s0[4][4], s1[4][4], s2[4][4];
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++) s0[i][j] = 0, s1[i][j] = 0, s2[i][j] = 0;
        for (uint kk = 0; kk < BK; kk++) {
            float a0[4], a1[4], a2[4], b[4];
            for (uint i = 0; i < 4; i++)
                a0[i] = A0[kk][tm + 16 * i], a1[i] = A1[kk][tm + 16 * i], a2[i] = A2[kk][tm + 16 * i];
            for (uint j = 0; j < 4; j++) b[j] = Bs[kk][tn + 16 * j];
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) {
                    s0[i][j] = fma(a0[i], b[j], s0[i][j]);
                    s1[i][j] = fma(a1[i], b[j], s1[i][j]);
                    s2[i][j] = fma(a2[i], b[j], s2[i][j]);
                }
        }
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++)
                acc[i][j] += long(int(s2[i][j])) * 67108864 + long(int(s1[i][j])) * 8192 + long(int(s0[i][j]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (bad) atomic_fetch_or_explicit(flag, bad, memory_order_relaxed);
    for (uint i = 0; i < 4; i++) {
        uint m = m0 + tm + 16 * i;
        if (m >= p.M) continue;
        for (uint j = 0; j < 4; j++) {
            uint n = n0 + tn + 16 * j;
            if (n < p.N) C[(ulong)m * p.ldc + n] = acc[i][j];
        }
    }
}

template [[host_name("head_bwd_b8")]] kernel void head_bwd<char>(device const long *, device const char *, device long *,
                                                                 constant gemm_params &, device const long *,
                                                                 device atomic_uint *, uint2, uint);
template [[host_name("head_bwd_b64")]] kernel void head_bwd<long>(device const long *, device const long *, device long *,
                                                                  constant gemm_params &, device const long *,
                                                                  device atomic_uint *, uint2, uint);
