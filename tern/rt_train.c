// Integer, multiplication-free backward kernels for a BitLinear layer y = W x, and the fused
// latent-free trit update; linked next to rt.c. Reference semantics: tern/trainops.py
// (bit-exact; tests/test_train_kernels.py checks it). Integer update math: docs/integer_update.md.
//
//   matvec_batch(W, X)  Y[t] = W X[t] for T tokens, forward table-lookup kernel per token
//   transpose_trits(W)  W^T as a new trits value (the "transposed copy" route to dx = W^T e)
//   matvec_t(W, E)      dx[t] = W^T e[t], walking W's forward layout transposed (no copy)
//   outer_acc(E, s, X)  dW = sum_t s_t e_t (x) x_t, E ternary (T x out): table lookups over tokens
//   outer_acc8(E, X)    dW = sum_t e_t (x) x_t, E int8 (T x out): SDOT, i.e. WITH multiplies
//   trit_update(W, S, G, eta, gamma)              update from a materialized gradient
//   trit_update_fused(W, S, E, s, X, eta, gamma)  outer_acc tiles fed straight to the update
//
// outer_acc formulation: for an input column c, dW[:, c] = E^T (out x T, ternary) . v_c with
// v_c[t] = s_t x_t[c]. E^T is packed like a forward weight matrix (3 tokens per index byte,
// rows in blocks of 64) and v_c split into balanced base-16 digits (2 digits when every
// s_t x_t[c] is int8, else 4 for int16), so each column is the forward kernel over T/3 groups.

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rt_batch.h"

typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;  // must match rt.c
typedef struct { int64_t len; int64_t *v; } ints_t;                           // must match rt.c

void rt_error(const char *msg);
void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void *rt_alloc_atomic_zeroed(size_t n);
extern void tern_matvec_kernel(const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups,
                               int64_t *out);
// multicore helpers (tern/rt.c): items run on TERN_THREADS workers when `work` (est. ns) is large
void rt_kernel_par(int64_t n, int64_t work, void *ctx, void (*fn)(void *ctx, int64_t i));
int64_t rt_kernel_part(int64_t n, int64_t min, int64_t max_parts);
int64_t rt_kernel_threads(void);
#define MV_NS(blocks, groups) ((blocks) * (groups) * 4)  // est. ns of the forward kernel (as rt.c)

static char errbuf[256];
#define FAIL(...) (snprintf(errbuf, sizeof errbuf, __VA_ARGS__), rt_error(errbuf))

// GPU routing (tern/rt_metal.m, docs/gpu_training.md): with TERN_DEVICE=gpu / auto, matvec_t and
// outer_acc8 run on the GPU (exact integer kernels: the same sums, bit-identical).
int rt_gpu_route(int64_t work, int64_t min_work);
ints_t *rt_matmul_t_gpu(const trits_t *w, const ints_t *e);
typedef struct rt_gemm_job {  // must match tern/rt_metal.m
    int kind;
    const int64_t *A;
    const void *B;
    const int64_t *S;
    int64_t *C;
    int64_t a_n, b_n, c_n, s_n, M, N, K, sam, sak, sbk, sbn, ldc;
} rt_gemm_job;
int rt_gemm_gpu(const rt_gemm_job *jobs, int n);
int rt_tmm_gpu(const trits_t *w, const int64_t *x, int64_t T, int trans, int lo, int64_t *y, const void *rs);
int rt_i8mm_gpu(const int64_t *E, const int64_t *X, int64_t T, int64_t out, int64_t in, int64_t *dw);
#define GPU_MIN_MT ((int64_t)1 << 24)  // break-even work for TERN_DEVICE=auto (examples/bench_tgpu.tern, docs/gpu_training.md)
#define GPU_MIN_O8 ((int64_t)1 << 25)

static ints_t *ints_new(int64_t len) {
    ints_t *x = rt_alloc_atomic_zeroed(sizeof *x + sizeof(int64_t) * (len ? len : 1));
    x->len = len;
    x->v = (int64_t *)(x + 1);
    return x;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) rt_error("out of memory");
    return p;
}

static void *xcalloc(size_t n) {
    void *p = calloc(n ? n : 1, 1);
    if (!p) rt_error("out of memory");
    return p;
}

// digit k (0..2) of an index byte e = (t0+1) + 3(t1+1) + 9(t2+1), as a trit; 27..31 -> 0
static int8_t DIG[32][3];
static uint8_t DIGT[3][32];  // the same, per digit (TBL tables)
static const int POW3[3] = {1, 3, 9};
static void init_dig_once(void *unused) {
    (void)unused;
    for (int e = 0; e < 32; e++)
        for (int k = 0; k < 3; k++) DIG[e][k] = e < 27 ? (int8_t)((e / POW3[k]) % 3 - 1) : 0, DIGT[k][e] = (uint8_t)DIG[e][k];
}
static void init_dig(void) {  // thread-safe (kernels run on several threads)
    static dispatch_once_t once;
    dispatch_once_f(&once, NULL, init_dig_once);
}

// Pack a dense rows x cols int8 trit matrix (row stride ld) into the forward layout:
// idx[(block * groups + g) * 64 + r % 64], padding 13. groups = ceil(cols / 3) (no 4-padding).
static uint8_t *pack_lut(const int8_t *d, int64_t ld, int64_t rows, int64_t cols, int64_t *groups_out) {
    int64_t blocks = (rows + 63) / 64, groups = (cols + 2) / 3;
    uint8_t *idx = xmalloc((size_t)(blocks * groups * 64));
    memset(idx, 13, (size_t)(blocks * groups * 64));
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++)
            idx[((r / 64) * groups + c / 3) * 64 + r % 64] += d[r * ld + c] * POW3[c % 3];
    *groups_out = groups;
    return idx;
}

// W (forward layout) to a dense rows x cols int8 matrix
static int8_t *trits_dense(const trits_t *w) {
    init_dig();
    int8_t *d = xmalloc((size_t)(w->rows * w->cols));
    for (int64_t r = 0; r < w->rows; r++)
        for (int64_t c = 0; c < w->cols; c++)
            d[r * w->cols + c] = DIG[w->idx[((r / 64) * w->groups + c / 3) * 64 + r % 64]][c % 3];
    return d;
}

static trits_t *trits_new_dense(const int8_t *d, int64_t rows, int64_t cols) {
    trits_t *w = rt_alloc(sizeof *w);
    w->rows = rows;
    w->cols = cols;
    w->blocks = (rows + 63) / 64;
    w->groups = (cols + 11) / 12 * 4;  // the forward kernel steps 4 groups at a time
    size_t size = (size_t)(w->blocks * w->groups * 64);
    w->idx = rt_alloc_atomic(size ? size : 1);
    memset(w->idx, 13, size);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++)
            w->idx[((r / 64) * w->groups + c / 3) * 64 + r % 64] += d[r * cols + c] * POW3[c % 3];
    return w;
}

// ---------------------------------------------------------------- tables (as in rt.c)

// lh: 8 bytes per group (a0 a1 a2 b0 b1 b2 0 0) -> 64 bytes per group: lo[e] = sum t_k a_k,
// hi[e] = sum t_k b_k for the 27 patterns e (27..31 zero). TBL picks from {a, b, 0, -a, -b}.
static uint8x16_t pick[2][2][3];
static void init_pick(void *unused) {
    (void)unused;
    for (int e = 0; e < 32; e++)
        for (int k = 0; k < 3; k++) {
            int t = e < 27 ? (k == 0 ? e % 3 : k == 1 ? e / 3 % 3 : e / 9) - 1 : 0;
            for (int s = 0; s < 2; s++) pick[s][e / 16][k][e % 16] = t == 0 ? 6 : (t < 0 ? 8 : 0) + 3 * s + k;
        }
}
static void build_luts(const int8_t *lh, int64_t groups, int8_t *luts) {
    static dispatch_once_t once;  // thread-safe lazy init
    dispatch_once_f(&once, NULL, init_pick);
    for (int64_t g = 0; g < groups; g++, lh += 8, luts += 64) {
        int8x8_t d = vld1_s8(lh);
        int8x16_t v = vcombine_s8(d, vneg_s8(d));
        for (int s = 0; s < 2; s++)
            for (int h = 0; h < 2; h++)
                vst1q_s8(luts + 32 * s + 16 * h,
                         vaddq_s8(vaddq_s8(vqtbl1q_s8(v, pick[s][h][0]), vqtbl1q_s8(v, pick[s][h][1])),
                                  vqtbl1q_s8(v, pick[s][h][2])));
    }
}

// balanced base-16 digit split: v = l + 16 h, l in [-8, 7], computed without overflow
static inline void split16(int32_t v, int32_t *l, int32_t *h) {
    int32_t m = v & 15;
    *l = m < 8 ? m : m - 16;
    *h = (v >> 4) + (m >= 8);
}

// lh for one token vector (int8 x, length n, groups of 3, zero padded): forward-matvec style
static void lh_int8(const int8_t *x, int64_t n, int64_t groups, int8_t *lh) {
    memset(lh, 0, (size_t)(groups * 8));
    for (int64_t i = 0; i < n; i++) {
        int32_t l, h;
        split16(x[i], &l, &h);
        lh[8 * (i / 3) + i % 3] = (int8_t)l;
        lh[8 * (i / 3) + 3 + i % 3] = (int8_t)h;
    }
}

// ---------------------------------------------------------------- matvec_batch / transpose

static int8_t *ints_to_int8(const ints_t *x, const char *what) {
    int8_t *d = xmalloc((size_t)x->len);
    int64_t bad = 0;
    for (int64_t i = 0; i < x->len; i++) {
        bad |= (x->v[i] + 128) >> 8;
        d[i] = (int8_t)x->v[i];
    }
    if (bad) {
        free(d);
        FAIL("%s: values must be int8", what);
    }
    return d;
}

static void check_int8(const ints_t *x, const char *what) {  // ints_to_int8's check, no copy (GPU paths)
    int64_t bad = 0;
    for (int64_t i = 0; i < x->len; i++) bad |= (x->v[i] + 128) >> 8;
    if (bad) FAIL("%s: values must be int8", what);
}

static int64_t tokens_of(const ints_t *x, int64_t n, const char *what) {
    if (n <= 0 || x->len % n || x->len == 0)
        FAIL("%s: length %lld is not a positive multiple of %lld", what, (long long)x->len, (long long)n);
    return x->len / n;
}

// Y (T x rows) = X (T x cols) W^T, one forward table-lookup matvec per token.
// Parallel: with many tokens, items are token ranges (private scratch); with few, the tables
// of every token are built first and items are (token, row-block range) pairs writing a
// padded buffer. Every output is one exact kernel sum either way.
typedef struct { const trits_t *w; const int8_t *x8; int64_t T, *y, per, nb; int8_t *luts; int64_t *pad; } mvb_job;

static void mvb_tokens(void *p, int64_t i) {
    const mvb_job *j = p;
    const trits_t *w = j->w;
    int64_t t0 = i * j->per, t1 = t0 + j->per < j->T ? t0 + j->per : j->T;
    int8_t *lh = xmalloc((size_t)(w->groups * 8)), *luts = xmalloc((size_t)(w->groups * 64));
    int64_t *tmp = xmalloc(sizeof(int64_t) * (size_t)(w->blocks * 64));
    for (int64_t t = t0; t < t1; t++) {
        memset(tmp, 0, sizeof(int64_t) * (size_t)(w->blocks * 64));
        if (w->blocks && w->groups) {
            lh_int8(j->x8 + t * w->cols, w->cols, w->groups, lh);
            build_luts(lh, w->groups, luts);
            tern_matvec_kernel(w->idx, luts, w->blocks, w->groups, tmp);
        }
        memcpy(j->y + t * w->rows, tmp, sizeof(int64_t) * (size_t)w->rows);
    }
    free(lh), free(luts), free(tmp);
}

static void mvb_luts(void *p, int64_t t) {
    const mvb_job *j = p;
    int8_t lh[8 * 4096], *l = j->w->groups <= 4096 ? lh : xmalloc((size_t)(j->w->groups * 8));
    lh_int8(j->x8 + t * j->w->cols, j->w->cols, j->w->groups, l);
    build_luts(l, j->w->groups, j->luts + t * j->w->groups * 64);
    if (l != lh) free(l);
}

static void mvb_blocks(void *p, int64_t i) {
    const mvb_job *j = p;
    const trits_t *w = j->w;
    int64_t t = i / j->nb, b0 = i % j->nb * j->per, n = w->blocks - b0 < j->per ? w->blocks - b0 : j->per;
    tern_matvec_kernel(w->idx + b0 * w->groups * 64, j->luts + t * w->groups * 64, n, w->groups,
                       j->pad + t * w->blocks * 64 + b0 * 64);
}

static void matvec_batch_raw(const trits_t *w, const int8_t *x8, int64_t T, int64_t *y) {
    int64_t work = T * MV_NS(w->blocks, w->groups), threads = rt_kernel_threads();
    mvb_job j = {w, x8, T, y, 1, 1, NULL, NULL};
    if (!w->blocks || !w->groups || T >= 4 * threads) {
        j.per = rt_kernel_part(T, 1, 16 * threads);  // load balance only: outputs do not depend on it
        rt_kernel_par((T + j.per - 1) / j.per, work, &j, mvb_tokens);
        return;
    }
    j.luts = xmalloc((size_t)(T * w->groups * 64));
    j.pad = xcalloc(sizeof(int64_t) * (size_t)(T * w->blocks * 64));
    rt_kernel_par(T, T * w->groups * 4, &j, mvb_luts);
    j.per = rt_kernel_part(w->blocks, 1, (4 * threads + T - 1) / T);
    j.nb = (w->blocks + j.per - 1) / j.per;
    rt_kernel_par(T * j.nb, work, &j, mvb_blocks);
    for (int64_t t = 0; t < T; t++) memcpy(y + t * w->rows, j.pad + t * w->blocks * 64, sizeof(int64_t) * (size_t)w->rows);
    free(j.luts), free(j.pad);
}

ints_t *rt_matvec_batch(const trits_t *w, const ints_t *x) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t T = tokens_of(x, w->cols, "matvec_batch");
    int8_t *x8 = ints_to_int8(x, "matvec_batch");
    ints_t *y = ints_new(T * w->rows);
    matvec_batch_raw(w, x8, T, y->v);
    free(x8);
    return y;
}

trits_t *rt_transpose_trits(const trits_t *w) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int8_t *d = trits_dense(w), *dt = xmalloc((size_t)(w->rows * w->cols));
    for (int64_t r = 0; r < w->rows; r++)
        for (int64_t c = 0; c < w->cols; c++) dt[c * w->rows + r] = d[r * w->cols + c];
    trits_t *t = trits_new_dense(dt, w->cols, w->rows);
    free(d), free(dt);
    return t;
}

ints_t *rt_trits_ints(const trits_t *w) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int8_t *d = trits_dense(w);
    ints_t *y = ints_new(w->rows * w->cols);
    for (int64_t i = 0; i < y->len; i++) y->v[i] = d[i];
    free(d);
    return y;
}

// ---------------------------------------------------------------- matvec_t: walk W transposed

// dx[t][c] = sum_r W[r][c] e[t][r]. Each index byte holds 3 columns of one row, so the
// reduction (over rows) runs across bytes: TBL decodes 16 bytes into +/- masks per digit, and
// t * e = (e & plus) - (e & minus), widened to int16 (e = -128 must not be negated in int8).
#define MT_TOK 4
typedef struct { const trits_t *w; const int8_t *ep; int64_t T, R, gcols, per, *dx; uint8x16x2_t pm[3], nm[3]; } mt_job;

// column groups [i * per, ...) of dx: every output is written by exactly one item
static void mt_item(void *p, int64_t i) {
    const mt_job *j = p;
    const trits_t *w = j->w;
    const int8_t *ep = j->ep;
    int64_t T = j->T, R = j->R, *dx = j->dx;
    uint8x16x2_t pm[3] = {j->pm[0], j->pm[1], j->pm[2]}, nm[3] = {j->nm[0], j->nm[1], j->nm[2]};
    int64_t g1 = (i + 1) * j->per < j->gcols ? (i + 1) * j->per : j->gcols;
    for (int64_t g = i * j->per; g < g1; g++) {
        for (int64_t t0 = 0; t0 < T; t0 += MT_TOK) {
            int nt = T - t0 < MT_TOK ? (int)(T - t0) : MT_TOK;
            int32x4_t acc[MT_TOK][3];
            for (int i = 0; i < MT_TOK; i++)
                for (int k = 0; k < 3; k++) acc[i][k] = vdupq_n_s32(0);
            for (int64_t b = 0; b < w->blocks; b++) {
                const uint8_t *ix = w->idx + (b * w->groups + g) * 64;
                int8x16_t P[3][4], N[3][4];
                for (int s = 0; s < 4; s++) {
                    uint8x16_t v = vld1q_u8(ix + 16 * s);
                    for (int k = 0; k < 3; k++) {
                        P[k][s] = vreinterpretq_s8_u8(vqtbl2q_u8(pm[k], v));
                        N[k][s] = vreinterpretq_s8_u8(vqtbl2q_u8(nm[k], v));
                    }
                }
                for (int i = 0; i < nt; i++) {
                    const int8_t *ev = ep + (t0 + i) * R + b * 64;
                    int8x16_t E[4];
                    for (int s = 0; s < 4; s++) E[s] = vld1q_s8(ev + 16 * s);
                    for (int k = 0; k < 3; k++) {
                        int16x8_t s16 = vdupq_n_s16(0);
                        for (int s = 0; s < 4; s++) {
                            int8x16_t a = vandq_s8(E[s], P[k][s]), m = vandq_s8(E[s], N[k][s]);
                            s16 = vaddq_s16(s16, vsubl_s8(vget_low_s8(a), vget_low_s8(m)));
                            s16 = vaddq_s16(s16, vsubl_high_s8(a, m));
                        }
                        acc[i][k] = vpadalq_s16(acc[i][k], s16);
                    }
                }
            }
            for (int i = 0; i < nt; i++)
                for (int k = 0; k < 3 && 3 * g + k < w->cols; k++)
                    dx[(t0 + i) * w->cols + 3 * g + k] = vaddvq_s32(acc[i][k]);
        }
    }
}

static void matvec_t_raw(const trits_t *w, const int8_t *e8, int64_t T, int64_t *dx) {
    init_dig();
    mt_job j = {w, NULL, T, w->blocks * 64, (w->cols + 2) / 3, 1, dx};  // gcols: groups that hold real columns
    int8_t *ep = xcalloc((size_t)(T * j.R));  // tokens padded to whole row blocks
    for (int64_t t = 0; t < T; t++) memcpy(ep + t * j.R, e8 + t * w->rows, (size_t)w->rows);
    j.ep = ep;
    for (int k = 0; k < 3; k++) {
        uint8_t p[32], n[32];
        for (int e = 0; e < 32; e++) p[e] = DIG[e][k] > 0 ? 0xFF : 0, n[e] = DIG[e][k] < 0 ? 0xFF : 0;
        j.pm[k] = vld1q_u8_x2(p), j.nm[k] = vld1q_u8_x2(n);
    }
    j.per = rt_kernel_part(j.gcols, 1, 64);
    rt_kernel_par((j.gcols + j.per - 1) / j.per, j.gcols * w->blocks * (2 + 13 * T), &j, mt_item);
    free(ep);
}

ints_t *rt_matvec_t(const trits_t *w, const ints_t *e) {
    int64_t T = tokens_of(e, w->rows, "matvec_t");
    if (rt_batch_on() && w->rows && w->cols) {  // queued (tern/rt_batch.h)
        ints_t *dx = ints_new(T * w->cols);
        rt_batch_op(1, "matvec_t: values must be int8", 0, NULL, 0, NULL, 0, NULL);
        if (rt_tmm_gpu(w, e->v, T, 1, -128, dx->v, NULL) >= 0) {
            rt_batch_out(dx->v, 0);
            return dx;
        }
    }
    rt_batch_sync();
    if (w->rows && w->cols && rt_gpu_route(T * w->rows * w->cols, GPU_MIN_MT)) {
        ints_t *dx = ints_new(T * w->cols);  // the matrix-unit kernel (tern/metal/imma.metal)
        int f = rt_tmm_gpu(w, e->v, T, 1, -128, dx->v, NULL);
        if (f > 0) FAIL("matvec_t: values must be int8");
        if (f >= 0) return dx;
        check_int8(e, "matvec_t");  // TERN_METAL_MMA=0: the older mm_* kernel
        return rt_matmul_t_gpu(w, e);
    }
    int8_t *e8 = ints_to_int8(e, "matvec_t");
    ints_t *dx = ints_new(T * w->cols);
    matvec_t_raw(w, e8, T, dx->v);
    free(e8);
    return dx;
}

// ---------------------------------------------------------------- outer_acc: E^T (ternary) . V

// Per input column, the forward kernel shape: idx = E^T packed [block][group][64 rows],
// tab = per group D/2 packs of (lo 32 bytes, hi 32 bytes) for digit pairs (0,1), (2,3).
// int8 sums of up to 4 groups (|entry| <= 24, |sum| <= 96), int16 accumulators per digit
// for up to OA_CHUNK groups, folded into int32 out[64] as sum_d 16^d acc_d (shifts).
#define OA_CHUNK 1360

typedef struct {
    int64_t out, in, T, groups, blocks, D;
    uint8_t *idx;  // E^T in the lookup layout
    int8_t *lh;    // [in][groups][D/2][8]: digit bytes of v_c per group
} outer_t;

static inline __attribute__((always_inline)) void oa_kernel(const uint8_t *idx, const int8_t *tab, int64_t G,
                                                            int32_t *out, const int NS, const int D) {
    // NS index vectors (16 rows each) starting at idx; group stride 64 bytes in idx, 32*D in tab
    int32x4_t res[4][4];
    for (int s = 0; s < NS; s++)
        for (int q = 0; q < 4; q++) res[s][q] = vdupq_n_s32(0);
    int64_t g = 0;
    while (g < G) {
        int64_t end = G - g < OA_CHUNK ? G : g + OA_CHUNK;
        int16x8_t acc[4][4][2];  // [digit][16-row vector][half]
        for (int d = 0; d < D; d++)
            for (int s = 0; s < NS; s++) acc[d][s][0] = acc[d][s][1] = vdupq_n_s16(0);
        while (g < end) {
            int n = end - g < 4 ? (int)(end - g) : 4;
            int8x16_t sum[4][4];
            for (int q = 0; q < n; q++, g++) {
                const int8_t *tb = tab + g * 32 * D;
                int8x16x2_t tl[4];
                for (int d = 0; d < D; d++) tl[d] = vld1q_s8_x2(tb + 32 * d);
                for (int s = 0; s < NS; s++) {
                    uint8x16_t ix = vld1q_u8(idx + g * 64 + 16 * s);
                    for (int d = 0; d < D; d++) {
                        int8x16_t v = vqtbl2q_s8(tl[d], ix);
                        sum[d][s] = q ? vaddq_s8(sum[d][s], v) : v;
                    }
                }
            }
            for (int d = 0; d < D; d++)
                for (int s = 0; s < NS; s++) {
                    acc[d][s][0] = vaddw_s8(acc[d][s][0], vget_low_s8(sum[d][s]));
                    acc[d][s][1] = vaddw_high_s8(acc[d][s][1], sum[d][s]);
                }
        }
        for (int s = 0; s < NS; s++)
            for (int h = 0; h < 2; h++) {
                int32x4_t lo = vmovl_s16(vget_low_s16(acc[0][s][h])), hi = vmovl_high_s16(acc[0][s][h]);
                for (int d = 1; d < D; d++) {
                    lo = vaddq_s32(lo, vshlq_s32(vmovl_s16(vget_low_s16(acc[d][s][h])), vdupq_n_s32(4 * d)));
                    hi = vaddq_s32(hi, vshlq_s32(vmovl_high_s16(acc[d][s][h]), vdupq_n_s32(4 * d)));
                }
                res[s][2 * h] = vaddq_s32(res[s][2 * h], lo);
                res[s][2 * h + 1] = vaddq_s32(res[s][2 * h + 1], hi);
            }
    }
    for (int s = 0; s < NS; s++)
        for (int q = 0; q < 4; q++) vst1q_s32(out + 16 * s + 4 * q, res[s][q]);
}

static void oa_d2(const uint8_t *idx, const int8_t *tab, int64_t G, int32_t *out) {
    oa_kernel(idx, tab, G, out, 4, 2);
}
static void oa_d4(const uint8_t *idx, const int8_t *tab, int64_t G, int32_t *out) {
    oa_kernel(idx, tab, G, out, 2, 4);
    oa_kernel(idx + 32, tab, G, out + 32, 2, 4);
}

// Prepare: E (T x out, int8 trits, dense), s (T), x (T x in, int8)
static void outer_prepare(outer_t *o, const int8_t *E, const int64_t *s, const int8_t *x, int64_t T, int64_t out,
                          int64_t in, const char *what) {
    o->out = out, o->in = in, o->T = T;
    o->blocks = (out + 63) / 64;
    int8_t *et = xmalloc((size_t)(out * T));
    for (int64_t t = 0; t < T; t++)
        for (int64_t r = 0; r < out; r++) et[r * T + t] = E[t * out + r];
    o->idx = pack_lut(et, T, out, T, &o->groups);
    free(et);
    // digits: 2 when every s_t x_t[c] is int8, else 4 (int16); |dW| must fit int32
    int64_t maxv = 0;
    for (int64_t t = 0; t < T; t++) {
        int64_t a = s[t] < 0 ? -s[t] : s[t];
        if (a > 32768) FAIL("%s: scale %lld too large (|s * x| must fit int16)", what, (long long)s[t]);
        for (int64_t c = 0; c < in; c++) {
            int64_t v = s[t] * x[t * in + c];
            if (v < -32768 || v > 32767) FAIL("%s: s * x = %lld does not fit int16", what, (long long)v);
            int64_t av = v < 0 ? -v : v;
            if (av > maxv) maxv = av;
        }
    }
    if (maxv * T >= (int64_t)1 << 31) FAIL("%s: gradient may overflow int32 (T * max|s x| = %lld)", what,
                                           (long long)(maxv * T));
    int all8 = 1;
    for (int64_t t = 0; t < T && all8; t++)
        for (int64_t c = 0; c < in; c++) {
            int64_t v = s[t] * x[t * in + c];
            if (v < -128 || v > 127) { all8 = 0; break; }
        }
    o->D = all8 ? 2 : 4;
    int P = (int)o->D / 2;
    o->lh = xcalloc((size_t)(in * o->groups * P * 8));
    for (int64_t t = 0; t < T; t++)
        for (int64_t c = 0; c < in; c++) {
            int32_t v = (int32_t)(s[t] * x[t * in + c]), dg[4];
            for (int d = 0; d < (int)o->D - 1; d++) split16(v, &dg[d], &v);
            dg[o->D - 1] = v;  // top digit: the rest, in [-8, 8]
            int8_t *p = o->lh + ((c * o->groups + t / 3) * P) * 8;
            for (int k = 0; k < P; k++) {
                p[8 * k + t % 3] = (int8_t)dg[2 * k];
                p[8 * k + 3 + t % 3] = (int8_t)dg[2 * k + 1];
            }
        }
}

static void outer_free(outer_t *o) { free(o->idx), free(o->lh); }

// dW^T column c for row block b into g[64]; tab = this column's tables (built by the caller)
static inline void outer_tile(const outer_t *o, const int8_t *tab, int64_t b, int32_t *g) {
    const uint8_t *ix = o->idx + b * o->groups * 64;
    if (o->D == 2) oa_d2(ix, tab, o->groups, g);
    else oa_d4(ix, tab, o->groups, g);
}

static inline void outer_tables(const outer_t *o, int64_t c, int8_t *tab) {
    build_luts(o->lh + c * o->groups * (o->D / 2) * 8, o->groups * (o->D / 2), tab);
}

// est. single-thread ns of one input column's tiles (all row blocks) plus its tables
#define OA_NS(o) ((o)->blocks * ((o)->groups + 4) * 2 * (o)->D + (o)->groups * (o)->D * 8 + 100)

typedef struct { const outer_t *o; int32_t *dwt; int64_t per; } oa_job;

static void oa_item(void *p, int64_t i) {  // columns [i * per, ...): disjoint dwt columns
    const oa_job *j = p;
    const outer_t *o = j->o;
    int8_t *tab = xmalloc((size_t)(o->groups * 32 * o->D));
    int64_t R = o->blocks * 64, c1 = (i + 1) * j->per < o->in ? (i + 1) * j->per : o->in;
    for (int64_t c = i * j->per; c < c1; c++) {
        outer_tables(o, c, tab);
        for (int64_t b = 0; b < o->blocks; b++) outer_tile(o, tab, b, j->dwt + c * R + b * 64);
    }
    free(tab);
}

// dWt[c][out padded to blocks*64] (int32)
static void outer_raw(const outer_t *o, int32_t *dwt) {
    oa_job j = {o, dwt, rt_kernel_part(o->in, 1, 64)};
    rt_kernel_par((o->in + j.per - 1) / j.per, o->in * OA_NS(o), &j, oa_item);
}

static int64_t *scales_of(const ints_t *s, int64_t T, const char *what) {
    if (s->len != T) FAIL("%s: %lld scales for %lld tokens", what, (long long)s->len, (long long)T);
    return s->v;
}

static void outer_from_args(outer_t *o, const trits_t *E, const ints_t *s, const ints_t *X, int64_t in,
                            const char *what) {
    int64_t T = E->rows;
    if (X->len != T * in)
        FAIL("%s: activations have length %lld, expected %lld tokens x %lld", what, (long long)X->len,
             (long long)T, (long long)in);
    if (T == 0) FAIL("%s: no tokens", what);
    int8_t *e = trits_dense(E), *x = ints_to_int8(X, what);
    outer_prepare(o, e, scales_of(s, T, what), x, T, E->cols, in, what);
    free(e), free(x);
}

ints_t *rt_outer_acc(const trits_t *E, const ints_t *s, const ints_t *X) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    if (E->rows == 0) rt_error("outer_acc: no tokens");
    int64_t in = X->len / E->rows;
    outer_t o;
    outer_from_args(&o, E, s, X, in, "outer_acc");
    int64_t R = o.blocks * 64;
    int32_t *dwt = xcalloc(sizeof(int32_t) * (size_t)(R * in));
    outer_raw(&o, dwt);
    ints_t *y = ints_new(o.out * in);
    for (int64_t r = 0; r < o.out; r++)
        for (int64_t c = 0; c < in; c++) y->v[r * in + c] = dwt[c * R + r];
    free(dwt);
    outer_free(&o);
    return y;
}

// ---------------------------------------------------------------- outer_acc8: SDOT (multiplies)

// dW[o][c] = sum_t E[t][o] X[t][c] with int8 E and X: both transposed to [row][T padded to 16],
// 4 x 4 output tiles of SDOT accumulators. This one multiplies (SDOT); it is the comparison point.
__attribute__((target("dotprod"))) static void outer8_rows(const int8_t *at, const int8_t *bt, int64_t o0,
                                                           int64_t o1, int64_t in4, int64_t Tp, int32_t *dw) {
    for (int64_t o = o0; o < o1; o += 4)
        for (int64_t c = 0; c < in4; c += 4) {
            int32x4_t acc[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] = vdupq_n_s32(0);
            for (int64_t t = 0; t < Tp; t += 16) {
                int8x16_t a[4], b[4];
                for (int i = 0; i < 4; i++) a[i] = vld1q_s8(at + (o + i) * Tp + t), b[i] = vld1q_s8(bt + (c + i) * Tp + t);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) acc[i][j] = vdotq_s32(acc[i][j], a[i], b[j]);
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) dw[(o + i) * in4 + c + j] = vaddvq_s32(acc[i][j]);
        }
}

typedef struct { const int8_t *at, *bt; int64_t out4, in4, Tp, per; int32_t *dw; } o8_job;

static void o8_item(void *p, int64_t i) {  // output rows [i * per, ...), per a multiple of 4
    const o8_job *j = p;
    int64_t o1 = (i + 1) * j->per < j->out4 ? (i + 1) * j->per : j->out4;
    outer8_rows(j->at, j->bt, i * j->per, o1, j->in4, j->Tp, j->dw);
}

static void outer8_raw(const int8_t *at, const int8_t *bt, int64_t out4, int64_t in4, int64_t Tp,
                       int32_t *dw /*[out4][in4]*/) {
    o8_job j = {at, bt, out4, in4, Tp, 4 * rt_kernel_part(out4 / 4, 1, 64), dw};
    rt_kernel_par((out4 + j.per - 1) / j.per, out4 * in4 * (Tp + 16) / 128, &j, o8_item);
}

typedef struct { int64_t out4, in4, Tp; int8_t *at, *bt; } outer8_t;

static void outer8_prepare(outer8_t *p, const int8_t *e, const int8_t *x, int64_t T, int64_t out, int64_t in) {
    p->out4 = (out + 3) / 4 * 4, p->in4 = (in + 3) / 4 * 4, p->Tp = (T + 15) / 16 * 16;
    p->at = xcalloc((size_t)(p->out4 * p->Tp));
    p->bt = xcalloc((size_t)(p->in4 * p->Tp));
    for (int64_t t = 0; t < T; t++) {
        for (int64_t r = 0; r < out; r++) p->at[r * p->Tp + t] = e[t * out + r];
        for (int64_t c = 0; c < in; c++) p->bt[c * p->Tp + t] = x[t * in + c];
    }
}

ints_t *rt_outer_acc8(const ints_t *E, const ints_t *X, int64_t out) {
    int64_t T = tokens_of(E, out, "outer_acc8");
    if (X->len % T) FAIL("outer_acc8: activations of length %lld for %lld tokens", (long long)X->len, (long long)T);
    int64_t in = X->len / T;
    if (rt_batch_on() && out && in) {  // queued (tern/rt_batch.h)
        ints_t *y = ints_new(out * in);
        rt_batch_op(1, "outer_acc8: values must be int8", 0, NULL, 0, NULL, 0, NULL);
        if (rt_i8mm_gpu(E->v, X->v, T, out, in, y->v) >= 0) {
            rt_batch_out(y->v, 0);
            return y;
        }
    }
    rt_batch_sync();
    if (out && in && rt_gpu_route(T * out * in, GPU_MIN_O8)) {
        // dW[o][c] = sum_t E[t][o] X[t][c]: int8 products, int32 sums (as SDOT)
        ints_t *y = ints_new(out * in);
        int f = rt_i8mm_gpu(E->v, X->v, T, out, in, y->v);  // the matrix units (tern/metal/imma.metal)
        if (f > 0) FAIL("outer_acc8: values must be int8");
        if (f >= 0) return y;
        check_int8(E, "outer_acc8");  // TERN_METAL_MMA=0: the older gemm_i8 kernel
        check_int8(X, "outer_acc8");
        rt_gemm_job g = {0, E->v, X->v, NULL, y->v, E->len, X->len, y->len, 0, out, in, T, 1, out, in, 1, in};
        rt_gemm_gpu(&g, 1);
        return y;
    }
    int8_t *e = ints_to_int8(E, "outer_acc8"), *x = ints_to_int8(X, "outer_acc8");
    outer8_t p;
    outer8_prepare(&p, e, x, T, out, in);
    int32_t *dw = xmalloc(sizeof(int32_t) * (size_t)(p.out4 * p.in4));
    outer8_raw(p.at, p.bt, p.out4, p.in4, p.Tp, dw);
    ints_t *y = ints_new(out * in);
    for (int64_t r = 0; r < out; r++)
        for (int64_t c = 0; c < in; c++) y->v[r * in + c] = dw[r * p.in4 + c];
    free(e), free(x), free(p.at), free(p.bt), free(dw);
    return y;
}

// ---------------------------------------------------------------- the integer trit update

typedef unsigned __int128 u128;

typedef struct {
    int64_t rows, cols, t, flips;  // shape, steps taken, total flips
    int64_t rms_q, K, S;           // normalizer of the last step: rms (Q8), multiplier, shift
    uint64_t seed, c;              // PRNG seed; bias weight (EMA of 2^32)
    uint64_t r2_lo, r2_hi;         // running mean square, Q8, EMA (u128)
    int8_t *acc;                   // levels -4..4, layout [block][col][64]
    ints_t *pend_cnt;              // trit_update_into queued in a GPU batch: its counter (until the sync)
} tstate_t;

#define LEVEL_ONE 65536  // Q16 level units
#define THRESH (2 * LEVEL_ONE)
#define LMAX 4
#define BETA_SHIFT 7  // beta = 1 - 2^-7

static inline uint32_t lowbias32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static inline int32_t sat32(int64_t v) { return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int32_t)v; }

tstate_t *rt_train_state(const trits_t *w, int64_t seed) {
    tstate_t *s = rt_alloc(sizeof *s);
    s->rows = w->rows, s->cols = w->cols, s->seed = (uint64_t)seed;
    s->acc = rt_alloc_atomic_zeroed((size_t)(w->blocks * 64 * w->cols ? w->blocks * 64 * w->cols : 1));
    return s;
}

static u128 r2_get(const tstate_t *s) { return (u128)s->r2_hi << 64 | s->r2_lo; }

static void ema_update(tstate_t *s, u128 sumsq) {
    u128 msq = (sumsq << 8) / (u128)(s->rows * s->cols);
    u128 r2 = r2_get(s);
    r2 = r2 - (r2 >> BETA_SHIFT) + (msq >> BETA_SHIFT);
    s->r2_lo = (uint64_t)r2, s->r2_hi = (uint64_t)(r2 >> 64);
    s->c = s->c - (s->c >> BETA_SHIFT) + (((uint64_t)1 << 32) >> BETA_SHIFT);
}

static uint64_t isqrt128(u128 n) {  // floor(sqrt(n)), n < 2^126
    u128 r = 0, bit = (u128)1 << 124;
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= r + bit) n -= r + bit, r = (r >> 1) + bit;
        else r >>= 1;
        bit >>= 2;
    }
    return (uint64_t)r;
}

typedef struct { int64_t K, S; uint32_t key; int32_t decay[2 * LMAX + 1]; } upd_t;

static void upd_params(tstate_t *s, int64_t eta, int64_t gamma, upd_t *u) {
    if (eta < 0 || eta >= (int64_t)1 << 31) rt_error("trit_update: eta must be in [0, 2^31)");
    if (gamma < 0 || gamma > LEVEL_ONE) rt_error("trit_update: gamma must be in [0, 65536]");
    u128 rhat = s->c ? (r2_get(s) << 32) / s->c : 0;
    int64_t rms = (int64_t)isqrt128(rhat << 8);
    int64_t K = 0, S = 0;
    if (rms && eta)
        for (S = 62; S >= 0; S--) {
            u128 k = ((u128)eta << (S + 8)) / (u128)rms;
            if (k < ((u128)1 << 31)) { K = (int64_t)k; break; }
        }
    if (S < 0) S = 0;
    s->rms_q = rms, s->K = K, s->S = S;
    u->K = K, u->S = S;
    u->key = lowbias32((uint32_t)s->seed ^ lowbias32((uint32_t)s->t)) ^ (uint32_t)(s->seed >> 32);
    for (int a = -LMAX; a <= LMAX; a++) u->decay[a + LMAX] = a * (LEVEL_ONE - (int32_t)gamma);
}

// Update the n valid rows of column c in row block b, given their gradients g[0..n).
static int64_t update_col(tstate_t *st, trits_t *w, const upd_t *u, int64_t b, int64_t c, const int32_t *g,
                          int n) {
    uint8_t *wb = w->idx + (b * w->groups + c / 3) * 64;
    int k = (int)(c % 3), p3 = POW3[k];
    int8_t *a = st->acc + (b * w->cols + c) * 64;
    uint32_t i0 = (uint32_t)(b * 64 * w->cols + c), di = (uint32_t)w->cols;
    int64_t flips = 0;
    for (int r = 0; r < n; r++) {
        int32_t uu = sat32((int64_t)u->decay[a[r] + LMAX] + sat32(((int64_t)g[r] * u->K) >> u->S));
        int t = DIG[wb[r]][k], d = (uu > THRESH) - (uu < -THRESH), nt = t - d;
        nt = nt > 1 ? 1 : nt < -1 ? -1 : nt;
        if (nt != t) wb[r] = (uint8_t)(wb[r] + (nt - t) * p3), uu = 0, flips++;
        int32_t rnd = (int32_t)(lowbias32(i0 + (uint32_t)r * di + u->key) >> 16);
        int32_t lvl = (uu >> 16) + (((uu & 0xFFFF) + rnd) >> 16);  // floor((u + rnd) / 2^16)
        a[r] = (int8_t)(lvl > LMAX ? LMAX : lvl < -LMAX ? -LMAX : lvl);
    }
    return flips;
}

// The same for a full block (64 rows), 16 rows at a time with NEON; bit-identical to update_col.
static int64_t update_col64(tstate_t *st, trits_t *w, const upd_t *u, int64_t b, int64_t c, const int32_t *g) {
    uint8_t *wb = w->idx + (b * w->groups + c / 3) * 64;
    int k = (int)(c % 3);
    int8_t *a = st->acc + (b * w->cols + c) * 64;
    const uint8x16x2_t dtab = vld1q_u8_x2(DIGT[k]);
    const int32x2_t K = vdup_n_s32((int32_t)u->K);
    const int64x2_t S = vdupq_n_s64(-u->S);
    const int32x4_t D = vdupq_n_s32(u->decay[LMAX + 1]), TH = vdupq_n_s32(THRESH), NTH = vdupq_n_s32(-THRESH);
    const int32x4_t LO = vdupq_n_s32(-LMAX), HI = vdupq_n_s32(LMAX), M16 = vdupq_n_s32(0xFFFF);
    const uint32_t di = (uint32_t)w->cols;
    uint32x4_t idx = vaddq_u32(vmulq_n_u32((uint32x4_t){0, 1, 2, 3}, di),
                               vdupq_n_u32((uint32_t)(b * 64 * w->cols + c) + u->key));
    const uint32x4_t step = vdupq_n_u32(4 * di);
    int64_t flips = 0;
    for (int s = 0; s < 4; s++) {
        int8x16_t A = vld1q_s8(a + 16 * s);
        int16x8_t A16[2] = {vmovl_s8(vget_low_s8(A)), vmovl_high_s8(A)};
        int32x4_t U[4];
        for (int q = 0; q < 4; q++) {
            int32x4_t G = vld1q_s32(g + 16 * s + 4 * q);
            int64x2_t lo = vshlq_s64(vmull_s32(vget_low_s32(G), K), S), hi = vshlq_s64(vmull_high_s32(G, vcombine_s32(K, K)), S);
            int32x4_t delta = vqmovn_high_s64(vqmovn_s64(lo), hi);
            int32x4_t A32 = q % 2 ? vmovl_high_s16(A16[q / 2]) : vmovl_s16(vget_low_s16(A16[q / 2]));
            U[q] = vqaddq_s32(vmulq_s32(A32, D), delta);  // decay[A] = A * (2^16 - gamma)
        }
        // d = [u > TH] - [u < -TH] as int8 (masks are -1)
        int16x8_t d16[2];
        for (int h = 0; h < 2; h++) {
            int32x4_t d0 = vsubq_s32(vreinterpretq_s32_u32(vcltq_s32(U[2 * h], NTH)), vreinterpretq_s32_u32(vcgtq_s32(U[2 * h], TH)));
            int32x4_t d1 = vsubq_s32(vreinterpretq_s32_u32(vcltq_s32(U[2 * h + 1], NTH)),
                                     vreinterpretq_s32_u32(vcgtq_s32(U[2 * h + 1], TH)));
            d16[h] = vmovn_high_s32(vmovn_s32(d0), d1);
        }
        int8x16_t d = vmovn_high_s16(vmovn_s16(d16[0]), d16[1]);
        uint8x16_t wv = vld1q_u8(wb + 16 * s);
        int8x16_t t = vreinterpretq_s8_u8(vqtbl2q_u8(dtab, wv));
        int8x16_t nt = vmaxq_s8(vminq_s8(vsubq_s8(t, d), vdupq_n_s8(1)), vdupq_n_s8(-1));
        int8x16_t dt = vsubq_s8(nt, t);  // -1, 0, 1
        int8x16_t step3 = k == 0 ? dt : k == 1 ? vaddq_s8(dt, vshlq_n_s8(dt, 1)) : vaddq_s8(dt, vshlq_n_s8(dt, 3));
        vst1q_u8(wb + 16 * s, vreinterpretq_u8_s8(vaddq_s8(vreinterpretq_s8_u8(wv), step3)));
        uint8x16_t moved = vmvnq_u8(vceqq_s8(nt, t));
        flips += vaddvq_u8(vandq_u8(moved, vdupq_n_u8(1)));
        int16x8_t m16[2] = {vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(moved))), vreinterpretq_s16_u16(vmovl_high_u8(moved))};
        int32x4_t L[4];
        for (int q = 0; q < 4; q++) {
            uint32x4_t keep = vceqq_s32(q % 2 ? vmovl_high_s16(m16[q / 2]) : vmovl_s16(vget_low_s16(m16[q / 2])), vdupq_n_s32(0));
            int32x4_t uu = vandq_s32(U[q], vreinterpretq_s32_u32(keep));
            uint32x4_t x = idx;  // lowbias32(i + key)
            x = veorq_u32(x, vshrq_n_u32(x, 16));
            x = vmulq_n_u32(x, 0x7feb352dU);
            x = veorq_u32(x, vshrq_n_u32(x, 15));
            x = vmulq_n_u32(x, 0x846ca68bU);
            x = veorq_u32(x, vshrq_n_u32(x, 16));
            idx = vaddq_u32(idx, step);
            int32x4_t rnd = vreinterpretq_s32_u32(vshrq_n_u32(x, 16));
            int32x4_t lvl = vaddq_s32(vshrq_n_s32(uu, 16), vshrq_n_s32(vaddq_s32(vandq_s32(uu, M16), rnd), 16));
            L[q] = vmaxq_s32(vminq_s32(lvl, HI), LO);
        }
        int16x8_t l16a = vmovn_high_s32(vmovn_s32(L[0]), L[1]), l16b = vmovn_high_s32(vmovn_s32(L[2]), L[3]);
        vst1q_s8(a + 16 * s, vmovn_high_s16(vmovn_s16(l16a), l16b));
    }
    return flips;
}

static void check_state(const tstate_t *s, const trits_t *w, const char *what) {
    if (s->rows != w->rows || s->cols != w->cols)
        FAIL("%s: state for %lldx%lld, weights %lldx%lld", what, (long long)s->rows, (long long)s->cols,
             (long long)w->rows, (long long)w->cols);
}

// Parallel update: items are ranges of whole column groups (3 columns share each index byte,
// so a group is never split between threads), at most UPD_PARTS of them, sized from the
// shape only. Statistics are exact integer sums (u128 sums of squares, flip counts) kept per
// item and added in item order: no saturation anywhere, so the result is the single-thread
// one for any thread count. The PRNG is a hash of (seed, step, weight index): order-free.
#define UPD_PARTS 64

static u128 sumsq64(const int32_t *g, int n) {  // exact sum of squares (each < 2^62)
    uint64x2_t hi = vdupq_n_u64(0), lo = vdupq_n_u64(0);
    const uint64x2_t m32 = vdupq_n_u64(0xFFFFFFFF);
    int r = 0;
    for (; r + 4 <= n; r += 4) {  // split squares into 32-bit halves: lane sums stay < 2^38
        int32x4_t v = vld1q_s32(g + r);
        uint64x2_t a = vreinterpretq_u64_s64(vmull_s32(vget_low_s32(v), vget_low_s32(v)));
        uint64x2_t b = vreinterpretq_u64_s64(vmull_high_s32(v, v));
        hi = vaddq_u64(hi, vaddq_u64(vshrq_n_u64(a, 32), vshrq_n_u64(b, 32)));
        lo = vaddq_u64(lo, vaddq_u64(vandq_u64(a, m32), vandq_u64(b, m32)));
    }
    u128 tot = ((u128)vaddvq_u64(hi) << 32) + vaddvq_u64(lo);
    for (; r < n; r++) tot += (uint64_t)((int64_t)g[r] * g[r]);
    return tot;
}

typedef struct {
    trits_t *w;
    tstate_t *st;
    const upd_t *u;
    const ints_t *G;    // trit_update: the materialized gradient (row-major)
    const outer_t *o;   // fused: tiles computed on the fly
    int64_t per;        // columns per item (a multiple of 3), or G elements per item (stats)
    u128 *sumsq;        // per item
    int64_t *flips;     // per item
    int64_t *bad;       // per item (trit_update stats: gradient outside int32)
} upd_job;

static void tu_stats(void *p, int64_t i) {  // trit_update: range check + sum of squares of G
    const upd_job *j = p;
    int64_t i0 = i * j->per, i1 = i0 + j->per < j->G->len ? i0 + j->per : j->G->len, bad = 0;
    u128 s = 0;
    for (int64_t k = i0; k < i1; k++) {
        int64_t v = j->G->v[k];
        bad |= v < INT32_MIN || v > INT32_MAX;
        s += (uint64_t)(v * v);
    }
    j->sumsq[i] = s, j->bad[i] = bad;
}

static void tu_item(void *p, int64_t i) {
    const upd_job *j = p;
    trits_t *w = j->w;
    int64_t c1 = (i + 1) * j->per < w->cols ? (i + 1) * j->per : w->cols, flips = 0;
    int32_t g[64];
    for (int64_t c = i * j->per; c < c1; c++)
        for (int64_t b = 0; b < w->blocks; b++) {
            int n = (int)(w->rows - b * 64 < 64 ? w->rows - b * 64 : 64);
            for (int r = 0; r < n; r++) g[r] = (int32_t)j->G->v[(b * 64 + r) * w->cols + c];
            flips += n == 64 ? update_col64(j->st, w, j->u, b, c, g) : update_col(j->st, w, j->u, b, c, g, n);
        }
    j->flips[i] = flips;
}

static int64_t upd_cols_per(int64_t cols) { return 3 * rt_kernel_part((cols + 2) / 3, 1, UPD_PARTS); }

int64_t rt_trit_update(trits_t *w, tstate_t *st, const ints_t *G, int64_t eta, int64_t gamma) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    init_dig();
    check_state(st, w, "trit_update");
    if (G->len != w->rows * w->cols) FAIL("trit_update: gradient length %lld, expected %lld", (long long)G->len,
                                          (long long)(w->rows * w->cols));
    u128 part[UPD_PARTS];
    int64_t flip[UPD_PARTS], bad[UPD_PARTS];
    upd_job j = {w, st, NULL, G, NULL, rt_kernel_part(G->len, 1, UPD_PARTS), part, flip, bad};
    int64_t n = G->len ? (G->len + j.per - 1) / j.per : 0;
    rt_kernel_par(n, G->len / 2, &j, tu_stats);
    u128 sumsq = 0;
    for (int64_t i = 0; i < n; i++) {
        if (bad[i]) rt_error("trit_update: gradient must fit int32");
        sumsq += part[i];
    }
    st->t++;
    if (st->t == 1) ema_update(st, sumsq);
    upd_t u;
    upd_params(st, eta, gamma, &u);
    j.u = &u, j.per = upd_cols_per(w->cols);
    n = (w->cols + j.per - 1) / j.per;
    rt_kernel_par(n, w->rows * w->cols * 2, &j, tu_item);
    int64_t flips = 0;
    for (int64_t i = 0; i < n; i++) flips += flip[i];
    if (st->t >= 2) ema_update(st, sumsq);
    st->flips += flips;
    return flips;
}

// trit_update_into(W, S, G, eta, gamma, cnt, k): trit_update, its flips added to cnt[k]; returns unit.
// In a GPU batch (tern/rt_batch.h) from the state's second step on, the update is queued: the gradient's
// check and sum of squares and the update itself on the GPU (tern/metal/iops.metal tu_*); the
// normalizer (K, S) depends only on earlier steps, so it is computed now; the flips and the running
// mean square are applied at the sync (tu_done). The first step needs this step's statistics first,
// and a state with a queued update waits for it: both run the CPU path.
static void tu_done(void *ctx, int64_t k, const uint32_t *slot) {
    tstate_t *st = ctx;
    u128 sumsq = (u128)slot[4] | (u128)slot[5] << 32 | (u128)slot[6] << 64 | (u128)slot[7] << 96;
    if (st->t >= 2) ema_update(st, sumsq);
    st->flips += slot[2];
    st->pend_cnt->v[k] += slot[2];
    st->pend_cnt = NULL;
}

int64_t rt_trit_update_into(trits_t *w, tstate_t *st, const ints_t *G, int64_t eta, int64_t gamma, ints_t *cnt,
                            int64_t k) {
    init_dig();
    if (k < 0 || k >= cnt->len) FAIL("trit_update_into: index %lld out of range (length %lld)", (long long)k,
                                     (long long)cnt->len);
    if (rt_batch_on() && st->t >= 1 && !st->pend_cnt && G->len < BATCH_MAX_N && w->rows && w->cols) {
        check_state(st, w, "trit_update");
        if (G->len != w->rows * w->cols) FAIL("trit_update: gradient length %lld, expected %lld", (long long)G->len,
                                              (long long)(w->rows * w->cols));
        rt_batch_op(1, "trit_update: gradient must fit int32", 0, NULL, 0, NULL, 0, NULL);
        rt_bq_tu_stats(G->v, G->len);
        st->t++;
        upd_t u;
        upd_params(st, eta, gamma, &u);
        rt_bq_tu_update(w->idx, w->blocks * w->groups * 64, st->acc, w->blocks * 64 * w->cols, G->v, w->rows, w->cols,
                        w->groups, u.K, u.S, u.key, u.decay[LMAX + 1], 0);
        st->pend_cnt = cnt;
        rt_batch_defer(tu_done, st, k);
        return 0;
    }
    rt_batch_sync();
    cnt->v[k] += rt_trit_update(w, st, G, eta, gamma);
    return 0;
}

// The fused step: outer_acc tiles (64 rows of one column) go straight into the update.
static void fu_stats(void *p, int64_t i) {  // first step: sum of squares only
    const upd_job *j = p;
    const outer_t *o = j->o;
    int8_t *tab = xmalloc((size_t)(o->groups * 32 * o->D));
    int32_t g[64];
    u128 s = 0;
    int64_t c1 = (i + 1) * j->per < o->in ? (i + 1) * j->per : o->in;
    for (int64_t c = i * j->per; c < c1; c++) {
        outer_tables(o, c, tab);
        for (int64_t b = 0; b < o->blocks; b++) {
            outer_tile(o, tab, b, g);
            s += sumsq64(g, (int)(o->out - b * 64 < 64 ? o->out - b * 64 : 64));
        }
    }
    free(tab);
    j->sumsq[i] = s;
}

static void fu_item(void *p, int64_t i) {
    const upd_job *j = p;
    const outer_t *o = j->o;
    int8_t *tab = xmalloc((size_t)(o->groups * 32 * o->D));
    int32_t g[64];
    u128 s = 0;
    int64_t flips = 0, c1 = (i + 1) * j->per < o->in ? (i + 1) * j->per : o->in;
    for (int64_t c = i * j->per; c < c1; c++) {
        outer_tables(o, c, tab);
        for (int64_t b = 0; b < o->blocks; b++) {
            outer_tile(o, tab, b, g);
            int n = (int)(o->out - b * 64 < 64 ? o->out - b * 64 : 64);
            s += sumsq64(g, n);
            flips += n == 64 ? update_col64(j->st, j->w, j->u, b, c, g) : update_col(j->st, j->w, j->u, b, c, g, n);
        }
    }
    free(tab);
    j->sumsq[i] = s, j->flips[i] = flips;
}

static int64_t fused_raw(trits_t *w, tstate_t *st, const outer_t *o, int64_t eta, int64_t gamma) {
    u128 part[UPD_PARTS];
    int64_t flip[UPD_PARTS];
    upd_job j = {w, st, NULL, NULL, o, upd_cols_per(o->in), part, flip, NULL};
    int64_t n = (o->in + j.per - 1) / j.per, work = o->in * OA_NS(o);
    st->t++;
    if (st->t == 1) {  // no running estimate yet: one stats-only pass
        rt_kernel_par(n, work, &j, fu_stats);
        u128 sumsq = 0;
        for (int64_t i = 0; i < n; i++) sumsq += part[i];
        ema_update(st, sumsq);
    }
    upd_t u;
    upd_params(st, eta, gamma, &u);
    j.u = &u;
    rt_kernel_par(n, work + o->in * o->out * 2, &j, fu_item);
    u128 sumsq = 0;
    int64_t flips = 0;
    for (int64_t i = 0; i < n; i++) sumsq += part[i], flips += flip[i];
    if (st->t >= 2) ema_update(st, sumsq);
    st->flips += flips;
    return flips;
}

int64_t rt_trit_update_fused(trits_t *w, tstate_t *st, const trits_t *E, const ints_t *s, const ints_t *X,
                             int64_t eta, int64_t gamma) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    init_dig();
    check_state(st, w, "trit_update_fused");
    if (E->cols != w->rows)
        FAIL("trit_update_fused: errors have %lld outputs, weights %lld rows", (long long)E->cols, (long long)w->rows);
    outer_t o;
    outer_from_args(&o, E, s, X, w->cols, "trit_update_fused");
    int64_t flips = fused_raw(w, st, &o, eta, gamma);
    outer_free(&o);
    return flips;
}

ints_t *rt_acc_ints(const tstate_t *s) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    ints_t *y = ints_new(s->rows * s->cols);
    for (int64_t r = 0; r < s->rows; r++)
        for (int64_t c = 0; c < s->cols; c++) y->v[r * s->cols + c] = s->acc[((r / 64) * s->cols + c) * 64 + r % 64];
    return y;
}

ints_t *rt_train_stats(const tstate_t *s) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    ints_t *y = ints_new(5);
    y->v[0] = s->t, y->v[1] = s->flips, y->v[2] = s->rms_q, y->v[3] = s->K, y->v[4] = s->S;
    return y;
}

void rt_print_tstate(const tstate_t *s) {
    printf("<tstate %lldx%lld step %lld>", (long long)s->rows, (long long)s->cols, (long long)s->t);
}

// ---------------------------------------------------------------- benchmark harness

static int64_t now_ns(void) { return (int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// train_bench(op, out, in, T, iters): best of iters batches (>= 1 ms each), ns per call of the raw kernel on random data (inputs
// prepared once, outside the timing; outputs left in the kernel's own format).
// op: 0 forward matvec_batch (W out x in, T tokens), 1 dx via transposed copy (matvec_batch on
// W^T), 2 dx via matvec_t (walk), 3 outer_acc (ternary E, int8 x, unit scale), 4 outer_acc
// with int16 s*x (4 digits), 5 outer_acc8 (SDOT), 6 fused update (ternary E), 7 unfused:
// outer_acc + materialized trit_update. Includes per-call table building, not packing.
int64_t rt_train_bench(int64_t op, int64_t out, int64_t in, int64_t T, int64_t iters) {
    init_dig();
    uint32_t seed = 12345;
#define RND() (seed = lowbias32(seed + 0x9e3779b9U))
    int8_t *wd = xmalloc((size_t)(out * in)), *x = xmalloc((size_t)(T * in)), *e = xmalloc((size_t)(T * out));
    int8_t *et = xmalloc((size_t)(T * out));
    for (int64_t i = 0; i < out * in; i++) wd[i] = (int8_t)(RND() % 3) - 1;
    for (int64_t i = 0; i < T * in; i++) x[i] = (int8_t)RND();
    for (int64_t i = 0; i < T * out; i++) e[i] = (int8_t)RND(), et[i] = (int8_t)(RND() % 3) - 1;
    int64_t *s = xmalloc(sizeof(int64_t) * (size_t)T);
    for (int64_t t = 0; t < T; t++) s[t] = op == 4 ? 200 : 1;
    trits_t *w = trits_new_dense(wd, out, in);
    trits_t *wt = op == 1 ? rt_transpose_trits(w) : NULL;
    int64_t *y = xmalloc(sizeof(int64_t) * (size_t)(T * (out > in ? out : in) + 64));
    outer_t o = {0};
    outer8_t p8 = {0};
    tstate_t *st = NULL;
    int32_t *dwt = NULL;
    ints_t *G = NULL;
    if (op >= 3 && op != 5) outer_prepare(&o, et, s, x, T, out, in, "train_bench");
    if (op == 5) outer8_prepare(&p8, e, x, T, out, in);
    if (op >= 3) dwt = xcalloc(sizeof(int32_t) * (size_t)((o.blocks + 1) * 64 * in + p8.out4 * p8.in4));
    if (op >= 6) st = rt_train_state(w, 1), G = ints_new(out * in);
    int64_t best = INT64_MAX, reps = 1;
    for (int64_t it = -1; it < iters; it++) {  // it = -1: warm-up, sizes batches to >= 1 ms
        int64_t t0 = now_ns();
        for (int64_t rep = 0; rep < reps; rep++) switch (op) {
            case 0: matvec_batch_raw(w, x, T, y); break;
            case 1: matvec_batch_raw(wt, e, T, y); break;
            case 2: matvec_t_raw(w, e, T, y); break;
            case 3: case 4: outer_raw(&o, dwt); break;
            case 5: outer8_raw(p8.at, p8.bt, p8.out4, p8.in4, p8.Tp, dwt); break;
            case 6: fused_raw(w, st, &o, 1 << 14, 200); break;
            case 7: {
                outer_raw(&o, dwt);
                int64_t R = o.blocks * 64;
                for (int64_t r = 0; r < out; r++)
                    for (int64_t c = 0; c < in; c++) G->v[r * in + c] = dwt[c * R + r];
                rt_trit_update(w, st, G, 1 << 14, 200);
                break;
            }
            default: rt_error("train_bench: unknown op");
        }
        int64_t dt = now_ns() - t0;
        if (it < 0) reps = dt >= 1000000 ? 1 : 1000000 / (dt + 1) + 1;
        else if (dt / reps < best) best = dt / reps;
    }
    free(wd), free(x), free(e), free(et), free(s), free(y), free(dwt);
    if (o.idx) outer_free(&o);
    if (p8.at) free(p8.at), free(p8.bt);
    return best;
#undef RND
}

// ---------------------------------------------------------------- hooks for tern/rt_dp.c
// Data parallelism (bitlinear_backward_dp) runs these from worker threads: each is
// single-threaded, allocates only with malloc (never the collector) and never fails (the
// caller validates everything first). Call rt_train_dp_init() on the calling thread before
// starting workers (lazy tables).

void rt_train_dp_init(void) {
    init_dig();
    build_luts(NULL, 0, NULL);
}

int8_t *rt_train_dense(const trits_t *w) { return trits_dense(w); }  // malloc'd rows x cols

void rt_train_matvec_t_raw(const trits_t *w, const int8_t *e8, int64_t T, int64_t *dx) { matvec_t_raw(w, e8, T, dx); }

void *rt_train_outer_new(const int8_t *E, const int64_t *s, const int8_t *x, int64_t T, int64_t out, int64_t in) {
    outer_t *o = xmalloc(sizeof *o);
    outer_prepare(o, E, s, x, T, out, in, "outer");
    return o;
}

void rt_train_outer_free(void *o) { outer_free(o), free(o); }

// dWt[(c - c0) * R + r] (int32, R = 64 * row blocks) for columns c0 <= c < c1
void rt_train_outer_cols(const void *op, int64_t c0, int64_t c1, int32_t *dwt) {
    const outer_t *o = op;
    int8_t *tab = xmalloc((size_t)(o->groups * 32 * o->D));
    for (int64_t c = c0; c < c1; c++) {
        outer_tables(o, c, tab);
        for (int64_t b = 0; b < o->blocks; b++) outer_tile(o, tab, b, dwt + (c - c0) * o->blocks * 64 + b * 64);
    }
    free(tab);
}

_Static_assert(sizeof(upd_t) <= 128, "rt_dp.c reserves 128 bytes for upd_t");
int64_t rt_train_step_begin(tstate_t *st) { return ++st->t; }
void rt_train_ema(tstate_t *st, u128 sumsq) { ema_update(st, sumsq); }
void rt_train_params(tstate_t *st, int64_t eta, int64_t gamma, void *u) { upd_params(st, eta, gamma, u); }
void rt_train_step_end(tstate_t *st, u128 sumsq, int64_t flips) {
    if (st->t >= 2) ema_update(st, sumsq);
    st->flips += flips;
}
u128 rt_train_sumsq(const int32_t *g, int64_t rows) {  // exact sum of squares of one gradient column
    u128 s = 0;
    for (int64_t b = 0; b * 64 < rows; b++) s += sumsq64(g + b * 64, (int)(rows - b * 64 < 64 ? rows - b * 64 : 64));
    return s;
}
// update column c (all row blocks) from its gradient g[R]; returns flips. Columns 3k..3k+2
// share index bytes: concurrent callers must own whole groups of 3 columns.
int64_t rt_train_update_col(trits_t *w, tstate_t *st, const void *u, int64_t c, const int32_t *g) {
    int64_t flips = 0;
    for (int64_t b = 0; b < w->blocks; b++) {
        int n = (int)(w->rows - b * 64 < 64 ? w->rows - b * 64 : 64);
        flips += n == 64 ? update_col64(st, w, u, b, c, g + b * 64) : update_col(st, w, u, b, c, g + b * 64, n);
    }
    return flips;
}
