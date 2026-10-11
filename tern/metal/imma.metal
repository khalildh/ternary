// The integer trainer's big products on the Apple GPU's 8 x 8 simdgroup matrix units, bit-identical
// to the CPU (tern/intref_train.py (the spec; the C builtin is retired) bl_chunk, tern/rt_train.c matvec_t_raw / outer8_rows). Embedded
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
constant constexpr long ACC_MAX = 1L << 19;  // tern/intref_train.py (the spec; the C builtin is retired): the rescale's accumulator bound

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
    uint shift2, has_x;        // EPI_GLU: imul's shift; EPI_ER: X holds a dx to add (iaddc)
};

// Epilogues: int64 sums; the BitLinear rescale (EPI_RS), then + the residual X (EPI_RES, iadd), or
// then g = imul(isilu(X = gate), y, shift2) into C2 (EPI_GLU, the SwiGLU product; y itself into C);
// the error rescale of dx = W^T e (EPI_ER, ierr_rescale with U = its per-token multipliers c_t, then
// + X when has_x, iaddc; saturations counted in SAT); int32 partial sums of a K split (EPI_PART).
enum { EPI_I64, EPI_RS, EPI_PART, EPI_RES, EPI_GLU, EPI_ER };

constant constexpr long I32MAX = 2147483647, ER_ACC_MAX = 1L << 22;  // tern/intref_bwd.py (the spec) ierr_rescale

inline long rshr(long v, uint s) { return s > 0 ? (v + (1L << (s - 1))) >> s : v; }

template <bool AKM, uint EPI>
kernel void mma(device const half *A [[buffer(0)]],
                device const half *B [[buffer(1)]],
                device void *Cv [[buffer(2)]],
                constant mma_params &p [[buffer(3)]],
                device const long *U [[buffer(4)]],
                device atomic_uint *flag [[buffer(5)]],
                device const long *X [[buffer(6)]],
                device const long *TAB [[buffer(7)]],
                device long *C2 [[buffer(8)]],
                device atomic_uint *SAT [[buffer(9)]],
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
    uint nsat = 0;
    constexpr bool RS = EPI == EPI_RS || EPI == EPI_RES || EPI == EPI_GLU;
    for (uint i = 0; i < 4; i++) {
        uint m = m0 + sm + 8 * i + fm;
        if (m >= p.M) break;
        long cm = RS ? p.scale * U[m] : EPI == EPI_ER ? U[m] : 0;
        for (uint j = 0; j < 4; j++)
            for (uint e = 0; e < 2; e++) {
                uint n = n0 + sn + 8 * j + fn + e;
                if (n >= p.N) continue;
                ulong o = (ulong)m * p.ldc + n;
                if (EPI == EPI_PART) {
                    ((device uint *)Cv)[tg.z * p.cz + o] = acc[i][j][e];
                } else if (RS) {
                    long v = long(int(acc[i][j][e]));
                    bad |= v >= ACC_MAX || v <= -ACC_MAX;
                    v = clamp(rshr(v * cm, p.shift), p.lo, p.hi);
                    if (EPI == EPI_RES) {  // iadd(x, y): sat32
                        ((device long *)Cv)[o] = clamp(X[o] + v, -I32MAX - 1, I32MAX);
                    } else {
                        ((device long *)Cv)[o] = v;
                        if (EPI == EPI_GLU)  // imul(isilu(gate), up, shift2): the table at sat16(gate)
                            C2[o] = clamp(rshr(TAB[clamp(X[o], -32768L, 32767L) + 32768] * v, p.shift2), -I32MAX - 1, I32MAX);
                    }
                } else if (EPI == EPI_ER) {  // satc(rshr(acc c_t, 16)), then satc(x + .)
                    long v = long(int(acc[i][j][e]));
                    bad |= v >= ER_ACC_MAX || v <= -ER_ACC_MAX;
                    v = rshr(v * cm, 16);
                    nsat += v > I32MAX || v < -I32MAX;
                    v = clamp(v, -I32MAX, I32MAX);
                    if (p.has_x) {
                        v += X[o];
                        nsat += v > I32MAX || v < -I32MAX;
                        v = clamp(v, -I32MAX, I32MAX);
                    }
                    ((device long *)Cv)[o] = v;
                } else {
                    ((device long *)Cv)[o] = long(int(acc[i][j][e]));
                }
            }
    }
    if (bad) atomic_fetch_or_explicit(flag, 2u, memory_order_relaxed);
    if (nsat) atomic_fetch_add_explicit(SAT, nsat, memory_order_relaxed);
}

#define MMA(name, AKM, EPI)                                                                                        \
    template [[host_name(name)]] kernel void mma<AKM, EPI>(device const half *, device const half *, device void *, \
                                                           constant mma_params &, device const long *,              \
                                                           device atomic_uint *, device const long *,               \
                                                           device const long *, device long *, device atomic_uint *, \
                                                           uint3, uint, uint, uint);
MMA("mma_i64", false, EPI_I64)
MMA("mma_rs", false, EPI_RS)
MMA("mma_i64_km", true, EPI_I64)
MMA("mma_part_km", true, EPI_PART)
MMA("mma_rs_res", false, EPI_RES)
MMA("mma_rs_glu", false, EPI_GLU)
MMA("mma_er", false, EPI_ER)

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

// ---- the BitLinear backward's error quantizers, feeding the products above (tern/rt_metal.m
// rt_ilin_bwd_gpu, for tern/intref_bwd.py (the spec) ibitlinear_bwd): iqerr8 (per-token int8 stochastic
// rounding, the errors of dx = W^T e) and iqerr8w (the token units folded in, one scale per call, the
// errors of dW), with the CPU's counter-based PRNG draws lowbias32((uint32)(t n + i) + key), the keys
// prng_key(seed, ctr + 1) and prng_key(seed, ctr) computed on the host. The quantized errors go
// straight into the zero-padded half operands; dx's rescale is mma_er's epilogue.

struct qe_params {
    uint T, n, Lp, Rp;    // tokens, errors per token; the padded operands' shape (Rp x Lp, row t)
    uint key_dx, key_dw;  // the PRNG keys of iqerr8 and iqerr8w
    uint dw, pad;         // 1: also the dW errors (iqerr8w)
    long ws;              // the BitLinear's weight scale (ierr_rescale)
};

inline uint lowbias32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline uint bitlen64(ulong a) {
    uint hi = uint(a >> 32);
    return hi ? 64 - clz(hi) : 32 - clz(uint(a));
}

// sgn(x) (q0 + [r mm < rem 2^32]) with (q0, rem) = divmod(|x| 127, mm), as the CPU's quantizers. For
// |x| <= mm the quotient is at most 127, so a float estimate corrected by whole steps is the exact
// floor (no 64-bit division on the GPU).
inline long q8(long x, long mm, uint r) {
    long v = (x < 0 ? -x : x) * 127;
    long q0 = long(float(v) / float(mm));
    long rem = v - q0 * mm;
    while (rem < 0) q0--, rem += mm;
    while (rem >= mm) q0++, rem -= mm;
    long q = q0 + (long(r) * mm < (rem << 32));
    return x < 0 ? -q : q;
}

// One simdgroup per token t (8 per threadgroup): m_t = max |e| (iqerr8's scale), c_t = (ws m_t + 127 128)
// / (127 256) (ierr_rescale's multiplier) and, for iqerr8w, the largest u = e a_t >= 0 and the largest -u
// over u < 0: with a_t >= 0 these are a_t max(e >= 0) and a_t max(-e, e < 0), and |rshr(u, k)| is monotone
// in |u| for each sign, so the global shift and scale follow from them. ST: [m (T)] [c (T)] [max u+ (T)]
// [max -u- (T)]. Flag bit 2: some |e| >= 2^31 (iqerr8's range error; the maxima are then clamped).
kernel void qe_rows(device const long *E [[buffer(0)]],
                    device const long *A [[buffer(1)]],
                    device long *ST [[buffer(2)]],
                    device atomic_uint *flag [[buffer(3)]],
                    constant qe_params &p [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg * 8 + sg;
    if (t >= p.T) return;
    uint pos = 0, neg = 0;
    bool bad = false;
    device const long *e = E + (ulong)t * p.n;
    for (uint i = lane; i < p.n; i += 32) {
        long v = e[i];
        bad |= v >= (1L << 31) || v <= -(1L << 31);
        uint av = uint(min(v < 0 ? -v : v, 1L << 31));  // (|INT64_MIN| wraps negative: clamped by bad)
        if (v > 0) pos = max(pos, av);
        else neg = max(neg, av);
    }
    if (bad) atomic_fetch_or_explicit(flag, 4u, memory_order_relaxed);
    pos = simd_max(pos), neg = simd_max(neg);
    if (lane == 0) {
        long mt = long(max(pos, neg)), a = p.dw ? A[t] : 0;
        ST[t] = mt;
        ST[p.T + t] = (p.ws * mt + 127 * 128) / (127 * 256);
        ST[2 * p.T + t] = a * long(pos);
        ST[3 * p.T + t] = a * long(neg);
    }
}

// One threadgroup (256 threads): iqerr8w's shift k = max(bitlen(max |u|) - 30, 0) and scale
// m = max(max |rshr(u, k)|, 1) over all tokens, into G[0], G[1].
kernel void qe_global(device const long *ST [[buffer(0)]],
                      device long *G [[buffer(1)]],
                      constant qe_params &p [[buffer(2)]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ulong sh[2][256];
    ulong up = 0, un = 0;
    for (uint t = tid; t < p.T; t += 256) up = max(up, ulong(ST[2 * p.T + t])), un = max(un, ulong(ST[3 * p.T + t]));
    sh[0][tid] = up, sh[1][tid] = un;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s)
            for (uint k = 0; k < 2; k++) sh[k][tid] = max(sh[k][tid], sh[k][tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        up = sh[0][0], un = sh[1][0];
        uint b = bitlen64(max(up, un));
        uint k = b > 30 ? b - 30 : 0;
        G[0] = k;
        G[1] = max(max(rshr(long(up), k), -rshr(-long(un), k)), 1L);
    }
}

// The quantized errors as zero-padded half operands (Rp x Lp, row t, column i): QX = iqerr8 (A of
// dx = W^T e), QW = iqerr8w (A of dW, read k-major). Four elements per thread.
kernel void qe_quant(device const long *E [[buffer(0)]],
                     device const long *A [[buffer(1)]],
                     device const long *ST [[buffer(2)]],
                     device const long *G [[buffer(3)]],
                     device half *QX [[buffer(4)]],
                     device half *QW [[buffer(5)]],
                     constant qe_params &p [[buffer(6)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint i0 = gid.x * 4, t = gid.y;
    if (i0 >= p.Lp || t >= p.Rp) return;
    half4 qx = 0, qw = 0;
    if (t < p.T) {
        long mm = max(ST[t], 1L), a = p.dw ? A[t] : 0, mw = p.dw ? G[1] : 1;
        uint k = p.dw ? uint(G[0]) : 0;
        for (uint j = 0; j < 4; j++) {
            uint i = i0 + j;
            if (i >= p.n) break;
            uint idx = t * p.n + i;  // the CPU's (uint32_t)(t n + i)
            long e = E[(ulong)t * p.n + i];
            qx[j] = half(float(q8(e, mm, lowbias32(idx + p.key_dx))));
            if (p.dw) qw[j] = half(float(q8(rshr(e * a, k), mw, lowbias32(idx + p.key_dw))));
        }
    }
    *(device half4 *)(QX + (ulong)t * p.Lp + i0) = qx;
    if (p.dw) *(device half4 *)(QW + (ulong)t * p.Lp + i0) = qw;
}
