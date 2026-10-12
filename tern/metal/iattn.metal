// Fused, tiled causal attention of the integer trainer (examples/train_int.tern) for the Apple GPU:
// the forward `iattend_seq` (tern/intref_train.py (the spec; the C builtin is retired) att_head) and the backward `iattn_bwd`
// (tern/intref_bwd.py (the spec) attn_head), bit-identical to the CPU. Embedded into tern/rt_metal.m.
//
// Exactness. Every quantity is the CPU's integer formula on the same integers:
//   s    = rshr(q.k * isq, 21)                       scores (Q16), int64
//   m, S = max_u s, sum_u iexp(s - m)                row statistics over u <= t
//   p    = ((iexp(s - m) << 15) + (S >> 1)) / S      probabilities (Q15), exact division
//   out  = sat(rshr(sum_u p v, 10), 32)              forward (int32 range)
//   dP   = sat32(rshr(dO.v, 11)) (counted), rd = rshr(sum_u p dP, 15)     sat32: +-(2^31 - 1)
//   dS   = rshr(rshr(p (dP - rd), 15) * isq, 15)
//   dQ   = sat32(rshr(sum_u dS k, 11)), dK = sat32(rshr(sum_t dS q, 11)), dV = sat32(rshr(sum_t p dO, 15))
// The sums are int64 sums of exact products (no wrap for int16 q, k, v and int32 dO, which the
// kernels check while loading tiles: anything else raises `bad` and the host reruns the CPU code),
// so the order of summation cannot change a bit. The softmax is NOT tiled online (rescaling
// partial sums by iexp(m_old - m_new) would not be exact): each query tile streams over its key
// tiles once for the row max, once for the row sum, then for the outputs, recomputing q.k each
// time. The only T x T data is one 16 x 16 tile in threadgroup memory; fully masked tiles
// (keys after the tile's last query) are never visited.
//
// Kernels (threadgroups of 256 threads = 16 x 16 (query, key) pairs; grid (tiles, heads, sequences)):
//   attn_fwd   per query tile: m, S -> mx / sum (the iattn record), then out.
//   attn_rows  per query tile: m, S, rd (dP saturations counted here) -> stats scratch, then dQ.
//   attn_cols  per key tile: over the query tiles t >= u, recompute p, dP, dS from q, k, v, dO and
//              the stats; dK, dV.
// Saturations: per-threadgroup counts in `sat` (summed by the host in 64 bits).

#include <metal_stdlib>
using namespace metal;

struct attn_params {
    uint T, D, H, hd, nt;  // nt: tiles per sequence
    uint pad;
    long isq;
};

constant constexpr uint BQ = 16, BK = 16, NT = 256;
constant constexpr long LN2_S = 45426, LMIN = -9223372036854775807L - 1;
constant constexpr long EXP_C0 = 127494503, EXP_C1 = 515997870, EXP_C2 = 1070942615, EXP_C3 = 1073682383;
// gradients saturate symmetrically (intref_bwd.py satc: +-(2^31 - 1)); the forward output as sat(v, 32)
constant constexpr long SAT_HI = 2147483647L, SAT_LO = -2147483647L;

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

// floor(num / S) for 0 <= num, 0 < S: a float estimate corrected to the exact quotient
static inline long divp(long num, long S) {
    long q = long(float(num) / float(S));
    long r = num - q * S;
    while (r < 0) q--, r += S;
    while (r >= S) q++, r -= S;
    return q;
}

static inline long prob(long s, long m, long S) { return divp((iexp(s - m) << 15) + (S >> 1), S); }

static inline long sat32(long v, thread uint &n) {
    if (v > SAT_HI) return n++, SAT_HI;
    if (v < SAT_LO) return n++, SAT_LO;
    return v;
}
static inline long sat32q(long v) { return clamp(v, SAT_LO, SAT_HI); }  // as satc, not counted
static inline long sat32f(long v) { return clamp(v, -2147483648L, 2147483647L); }  // forward: sat(v, 32)

// 64-bit product of two int32 values
static inline long wmul(int a, int b) { return as_type<long>(uint2(uint(a) * uint(b), uint(mulhi(a, b)))); }
static inline bool fits32(long v) { return v >= -2147483648L && v <= 2147483647L; }

// Tiles of one head in threadgroup memory: rows padded by one 32-bit word, so the 16 rows a
// simdgroup reads in step fall in different banks. HM: the largest head dim of the instance.
template <uint HM> struct tiles {
    static constant constexpr uint P16 = HM + 2, P32 = HM + 1;
};

// rows r0.. (BQ or BK of them) of one head into threadgroup memory, range-checked
template <uint P>
static inline void load16(threadgroup short (*dst)[P], device const long *src, uint r0, uint rows,
                          constant attn_params &p, ulong base, uint h, uint tid, device atomic_uint *bad) {
    for (uint e = tid; e < rows * p.hd; e += NT) {
        uint i = e / p.hd, d = e - i * p.hd, t = r0 + i;
        long v = 0;
        if (t < p.T) {
            v = src[(base + t) * p.D + h * p.hd + d];
            if (v < -32768 || v > 32767) atomic_store_explicit(bad, 1u, memory_order_relaxed);
        }
        dst[i][d] = short(v);
    }
}
template <uint P>
static inline void load32(threadgroup int (*dst)[P], device const long *src, uint r0, uint rows,
                          constant attn_params &p, ulong base, uint h, uint tid, device atomic_uint *bad) {
    for (uint e = tid; e < rows * p.hd; e += NT) {
        uint i = e / p.hd, d = e - i * p.hd, t = r0 + i;
        long v = 0;
        if (t < p.T) {
            v = src[(base + t) * p.D + h * p.hd + d];
            if (!fits32(v)) atomic_store_explicit(bad, 1u, memory_order_relaxed);
        }
        dst[i][d] = int(v);
    }
}

// s = rshr(q.k * isq, 21). Two int16 products summed in 32 bits: the exact pair sum lies in
// [-2^31 + 2^16, 2^31], so its wrapped value is below -2^31 + 2^16 only when it is 2^31.
template <uint P>
static inline long qk(threadgroup short (*q)[P], threadgroup short (*k)[P], uint i, uint j, uint hd, long isq) {
    threadgroup const short2 *a = (threadgroup const short2 *)q[i], *b = (threadgroup const short2 *)k[j];
    long dot = 0;
    uint d = 0;
    for (; d + 1 < hd; d += 2) {
        short2 x = a[d / 2], y = b[d / 2];
        int s = as_type<int>(uint(int(x.x) * int(y.x)) + uint(int(x.y) * int(y.y)));
        dot += s < -2147418112 ? long(s) + 4294967296L : long(s);
    }
    if (d < hd) dot += int(q[i][d]) * int(k[j][d]);
    return rshr(dot * isq, 21);
}
template <uint P32, uint P16>
static inline long dov(threadgroup int (*o)[P32], threadgroup short (*v)[P16], uint i, uint j, uint hd) {
    long dot = 0;
    for (uint d = 0; d < hd; d++) dot += wmul(o[i][d], int(v[j][d]));
    return dot;
}

// m and S of the query tile's rows (pass 1 and 2 over the key tiles u0 <= last row)
template <uint P>
static inline void row_stats(device const long *K, threadgroup short (*Qs)[P], threadgroup short (*Ks)[P],
                             threadgroup long (*St)[BK], threadgroup long *mrow, threadgroup long *srow, uint q0,
                             constant attn_params &p, ulong base, uint h, uint tid, device atomic_uint *bad) {
    const uint i = tid / BK, j = tid % BK, t = q0 + i, last = min(q0 + BQ, p.T);
    if (tid < BQ) mrow[tid] = LMIN, srow[tid] = 0;
    for (uint pass = 0; pass < 2; pass++)
        for (uint k0 = 0; k0 < last; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pass == 0 || q0 >= BK) load16(Ks, K, k0, BK, p, base, h, tid, bad);  // else still loaded
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint u = k0 + j;
            bool ok = t < p.T && u <= t;
            long s = ok ? qk(Qs, Ks, i, j, p.hd, p.isq) : 0;
            St[i][j] = pass == 0 ? (ok ? s : LMIN) : (ok ? iexp(s - mrow[i]) : 0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < BQ) {
                long a = pass == 0 ? mrow[tid] : srow[tid];
                for (uint jj = 0; jj < BK; jj++) a = pass == 0 ? max(a, St[tid][jj]) : a + St[tid][jj];
                if (pass == 0) mrow[tid] = a; else srow[tid] = a;
            }
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint HM>
kernel void attn_fwd(device const long *Q [[buffer(0)]], device const long *K [[buffer(1)]],
                     device const long *V [[buffer(2)]], device long *out [[buffer(3)]],
                     device long *mx [[buffer(4)]], device long *sum [[buffer(5)]],
                     device atomic_uint *bad [[buffer(6)]], constant attn_params &p [[buffer(7)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint P16 = tiles<HM>::P16, NA = HM / BK;
    threadgroup short Qs[BQ][P16], Ks[BK][P16], Vs[BK][P16];
    threadgroup long St[BQ][BK], mrow[BQ], srow[BQ];
    const uint q0 = tg.x * BQ, h = tg.y, i = tid / BK, j = tid % BK, t = q0 + i, last = min(q0 + BQ, p.T);
    const ulong base = ulong(tg.z) * p.T;
    load16(Qs, Q, q0, BQ, p, base, h, tid, bad);
    row_stats(K, Qs, Ks, St, mrow, srow, q0, p, base, h, tid, bad);
    if (tid < BQ && q0 + tid < p.T) {
        mx[(base + q0 + tid) * p.H + h] = mrow[tid];
        sum[(base + q0 + tid) * p.H + h] = srow[tid];
    }
    long acc[NA];  // this thread: row i, dims j + 16 k
    for (uint k = 0; k < NA; k++) acc[k] = 0;
    for (uint k0 = 0; k0 < last; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load16(Ks, K, k0, BK, p, base, h, tid, bad);
        load16(Vs, V, k0, BK, p, base, h, tid, bad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint u = k0 + j;
        St[i][j] = t < p.T && u <= t ? prob(qk(Qs, Ks, i, j, p.hd, p.isq), mrow[i], srow[i]) : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < NA; k++) {
            uint d = j + BK * k;
            if (d < p.hd)
                for (uint jj = 0; jj < BK; jj++) acc[k] += int(St[i][jj]) * int(Vs[jj][d]);  // |p v| <= 2^30
        }
    }
    if (t < p.T)
        for (uint k = 0; k < NA; k++) {
            uint d = j + BK * k;
            if (d < p.hd) out[(base + t) * p.D + h * p.hd + d] = sat32f(rshr(acc[k], 10));
        }
}

// stats scratch: per (row n, head h) at (n * H + h) * 3: m, S, rd
template <uint HM>
kernel void attn_rows(device const long *Q [[buffer(0)]], device const long *K [[buffer(1)]],
                      device const long *V [[buffer(2)]], device const long *dO [[buffer(3)]],
                      device long *dQ [[buffer(4)]], device long *stats [[buffer(5)]],
                      device atomic_uint *bad [[buffer(6)]], constant attn_params &p [[buffer(7)]],
                      device uint *sat [[buffer(8)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint P16 = tiles<HM>::P16, P32 = tiles<HM>::P32, NA = HM / BK;
    threadgroup short Qs[BQ][P16], Ks[BK][P16], Vs[BK][P16];
    threadgroup int Os[BQ][P32];
    threadgroup long St[BQ][BK], mrow[BQ], srow[BQ], rdrow[BQ];
    threadgroup atomic_uint nsat;
    threadgroup uint wide;
    const uint q0 = tg.x * BQ, h = tg.y, i = tid / BK, j = tid % BK, t = q0 + i, last = min(q0 + BQ, p.T);
    const ulong base = ulong(tg.z) * p.T;
    uint n = 0;
    if (tid == 0) atomic_store_explicit(&nsat, 0u, memory_order_relaxed);
    load16(Qs, Q, q0, BQ, p, base, h, tid, bad);
    load32(Os, dO, q0, BQ, p, base, h, tid, bad);
    row_stats(K, Qs, Ks, St, mrow, srow, q0, p, base, h, tid, bad);
    // rd = rshr(sum_u p dP, 15); dP's saturations are counted here (once per (t, u), as the CPU)
    if (tid < BQ) rdrow[tid] = 0;
    for (uint k0 = 0; k0 < last; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load16(Ks, K, k0, BK, p, base, h, tid, bad);
        load16(Vs, V, k0, BK, p, base, h, tid, bad);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint u = k0 + j;
        long x = 0;
        if (t < p.T && u <= t) {
            long pr = prob(qk(Qs, Ks, i, j, p.hd, p.isq), mrow[i], srow[i]);
            x = pr * sat32(rshr(dov(Os, Vs, i, j, p.hd), 11), n);
        }
        St[i][j] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BQ)
            for (uint jj = 0; jj < BK; jj++) rdrow[tid] += St[tid][jj];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < BQ) {
        rdrow[tid] = rshr(rdrow[tid], 15);
        if (q0 + tid < p.T) {
            device long *st = stats + ((base + q0 + tid) * p.H + h) * 3;
            st[0] = mrow[tid], st[1] = srow[tid], st[2] = rdrow[tid];
        }
    }
    // dQ[t] = sum_u dS[t][u] k[u]
    long acc[NA];  // this thread: row i, dims j + 16 k
    for (uint k = 0; k < NA; k++) acc[k] = 0;
    for (uint k0 = 0; k0 < last; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load16(Ks, K, k0, BK, p, base, h, tid, bad);
        load16(Vs, V, k0, BK, p, base, h, tid, bad);
        if (tid == 0) wide = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint u = k0 + j;
        long ds = 0;
        if (t < p.T && u <= t) {
            long pr = prob(qk(Qs, Ks, i, j, p.hd, p.isq), mrow[i], srow[i]);
            long dp = sat32q(rshr(dov(Os, Vs, i, j, p.hd), 11));
            ds = rshr(rshr(pr * (dp - rdrow[i]), 15) * p.isq, 15);
            if (!fits32(ds)) wide = 1;
        }
        St[i][j] = ds;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wide) {  // dS beyond int32 in this tile (rare): 64-bit products
            for (uint k = 0; k < NA; k++) {
                uint d = j + BK * k;
                if (d < p.hd)
                    for (uint jj = 0; jj < BK; jj++) acc[k] += St[i][jj] * long(Ks[jj][d]);
            }
        } else {
            for (uint k = 0; k < NA; k++) {
                uint d = j + BK * k;
                if (d < p.hd)
                    for (uint jj = 0; jj < BK; jj++) acc[k] += wmul(int(St[i][jj]), int(Ks[jj][d]));
            }
        }
    }
    if (t < p.T)
        for (uint k = 0; k < NA; k++) {
            uint d = j + BK * k;
            if (d < p.hd) dQ[(base + t) * p.D + h * p.hd + d] = sat32(rshr(acc[k], 11), n);
        }
    if (n) atomic_fetch_add_explicit(&nsat, n, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sat[(tg.z * p.H + h) * p.nt + tg.x] = atomic_load_explicit(&nsat, memory_order_relaxed);
}

template <uint HM>
kernel void attn_cols(device const long *Q [[buffer(0)]], device const long *K [[buffer(1)]],
                      device const long *V [[buffer(2)]], device const long *dO [[buffer(3)]],
                      device long *dK [[buffer(4)]], device long *dV [[buffer(5)]],
                      device const long *stats [[buffer(6)]], constant attn_params &p [[buffer(7)]],
                      device uint *sat [[buffer(8)]], device atomic_uint *bad [[buffer(9)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint P16 = tiles<HM>::P16, P32 = tiles<HM>::P32, NA = HM / BQ;
    threadgroup short Qs[BQ][P16], Ks[BK][P16], Vs[BK][P16];
    threadgroup int Os[BQ][P32];
    threadgroup long Pt[BQ][BK], Dt[BQ][BK], mrow[BQ], srow[BQ], rdrow[BQ];
    threadgroup atomic_uint nsat;
    threadgroup uint wide;
    const uint u0 = tg.x * BK, h = tg.y, i = tid / BK, j = tid % BK, u = u0 + j;
    const ulong base = ulong(tg.z) * p.T;
    uint n = 0;
    if (tid == 0) atomic_store_explicit(&nsat, 0u, memory_order_relaxed);
    load16(Ks, K, u0, BK, p, base, h, tid, bad);
    load16(Vs, V, u0, BK, p, base, h, tid, bad);
    long av[NA], ak[NA];  // this thread: key row i of the tile, dims j + 16 k
    for (uint k = 0; k < NA; k++) av[k] = ak[k] = 0;
    for (uint q0 = u0 / BQ * BQ; q0 < p.T; q0 += BQ) {  // query tiles from the diagonal on
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load16(Qs, Q, q0, BQ, p, base, h, tid, bad);
        load32(Os, dO, q0, BQ, p, base, h, tid, bad);
        if (tid < BQ && q0 + tid < p.T) {
            device const long *st = stats + ((base + q0 + tid) * p.H + h) * 3;
            mrow[tid] = st[0], srow[tid] = st[1], rdrow[tid] = st[2];
        }
        if (tid == 0) wide = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint t = q0 + i;  // pair (query t, key u)
        long pr = 0, ds = 0;
        if (t < p.T && u <= t) {
            pr = prob(qk(Qs, Ks, i, j, p.hd, p.isq), mrow[i], srow[i]);
            long dp = sat32q(rshr(dov(Os, Vs, i, j, p.hd), 11));
            ds = rshr(rshr(pr * (dp - rdrow[i]), 15) * p.isq, 15);
            if (!fits32(ds)) wide = 1;
        }
        Pt[i][j] = pr, Dt[i][j] = ds;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // dV[u] += sum_t p[t][u] dO[t], dK[u] += sum_t dS[t][u] q[t]
        for (uint k = 0; k < NA; k++) {
            uint d = j + BQ * k;
            if (d < p.hd)
                for (uint ii = 0; ii < BQ; ii++) av[k] += wmul(int(Pt[ii][i]), Os[ii][d]);
        }
        if (wide) {  // dS beyond int32 in this tile (rare): 64-bit products
            for (uint k = 0; k < NA; k++) {
                uint d = j + BQ * k;
                if (d < p.hd)
                    for (uint ii = 0; ii < BQ; ii++) ak[k] += Dt[ii][i] * long(Qs[ii][d]);
            }
        } else {
            for (uint k = 0; k < NA; k++) {
                uint d = j + BQ * k;
                if (d < p.hd)
                    for (uint ii = 0; ii < BQ; ii++) ak[k] += wmul(int(Dt[ii][i]), int(Qs[ii][d]));
            }
        }
    }
    uint uu = u0 + i;
    if (uu < p.T)
        for (uint k = 0; k < NA; k++) {
            uint d = j + BQ * k;
            if (d < p.hd) {
                ulong o = (base + uu) * p.D + h * p.hd + d;
                dV[o] = sat32(rshr(av[k], 15), n);
                dK[o] = sat32(rshr(ak[k], 11), n);
            }
        }
    if (n) atomic_fetch_add_explicit(&nsat, n, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sat[(tg.z * p.H + h) * p.nt + tg.x] = atomic_load_explicit(&nsat, memory_order_relaxed);
}

#define ATTN_INSTANCES(HM)                                                                              \
    template [[host_name("attn_fwd_" #HM)]] kernel void attn_fwd<HM>(                                    \
        device const long *, device const long *, device const long *, device long *, device long *,     \
        device long *, device atomic_uint *, constant attn_params &, uint3, uint);                       \
    template [[host_name("attn_rows_" #HM)]] kernel void attn_rows<HM>(                                  \
        device const long *, device const long *, device const long *, device const long *, device long *, \
        device long *, device atomic_uint *, constant attn_params &, device uint *, uint3, uint);         \
    template [[host_name("attn_cols_" #HM)]] kernel void attn_cols<HM>(                                  \
        device const long *, device const long *, device const long *, device const long *, device long *, \
        device long *, device const long *, constant attn_params &, device uint *, device atomic_uint *, \
        uint3, uint);
ATTN_INSTANCES(64)
ATTN_INSTANCES(128)
