// Integer, multiplication-free backward kernels for a BitLinear layer y = W x; linked next to rt.c.
// Reference semantics: tern/trainops.py (bit-exact; tests/test_train_kernels.py checks it). The trit
// update itself is tern code (examples/trit_update.tern, docs/integer_update.md); the data-parallel
// step (tern/rt_dp.c) runs these kernels per worker through the hooks at the end.
//
//   matvec_batch(W, X)  Y[t] = W X[t] for T tokens, forward table-lookup kernel per token
//   transpose_trits(W)  W^T as a new trits value (the "transposed copy" route to dx = W^T e)
//   matvec_t(W, E)      dx[t] = W^T e[t], walking W's forward layout transposed (no copy)
//   outer_acc(E, s, X)  dW = sum_t s_t e_t (x) x_t, E ternary (T x out): table lookups over tokens
//   outer_acc8(E, X)    dW = sum_t e_t (x) x_t, E int8 (T x out): SDOT, i.e. WITH multiplies
//
// outer_acc formulation: for an input column c, dW[:, c] = E^T (out x T, ternary) . v_c with
// v_c[t] = s_t x_t[c]. E^T is packed like a forward weight matrix (3 tokens per index byte,
// rows in blocks of 64) and v_c split into balanced base-16 digits (2 digits when every
// s_t x_t[c] is int8, else 4 for int16), so each column is the forward kernel over T/3 groups.

#include "rt_neon.h"
#include "rt_platform.h"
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
    uint8_t bytes[2][2][3][16];  // (lanes are loaded, not subscripted: x86's SIMDe vectors index 64-bit lanes)
    for (int e = 0; e < 32; e++)
        for (int k = 0; k < 3; k++) {
            int t = e < 27 ? (k == 0 ? e % 3 : k == 1 ? e / 3 % 3 : e / 9) - 1 : 0;
            for (int s = 0; s < 2; s++) bytes[s][e / 16][k][e % 16] = t == 0 ? 6 : (t < 0 ? 8 : 0) + 3 * s + k;
        }
    for (int s = 0; s < 2; s++)
        for (int h = 0; h < 2; h++)
            for (int k = 0; k < 3; k++) pick[s][h][k] = vld1q_u8(bytes[s][h][k]);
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

// ---------------------------------------------------------------- benchmark harness

static inline uint32_t lowbias32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static int64_t now_ns(void) { return rt_now_ns(); }

// train_bench(op, out, in, T, iters): best of iters batches (>= 1 ms each), ns per call of the raw kernel on random data (inputs
// prepared once, outside the timing; outputs left in the kernel's own format).
// op: 0 forward matvec_batch (W out x in, T tokens), 1 dx via transposed copy (matvec_batch on
// W^T), 2 dx via matvec_t (walk), 3 outer_acc (ternary E, int8 x, unit scale), 4 outer_acc
// with int16 s*x (4 digits), 5 outer_acc8 (SDOT). Includes per-call table building, not packing.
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
    int32_t *dwt = NULL;
    if (op >= 3 && op != 5) outer_prepare(&o, et, s, x, T, out, in, "train_bench");
    if (op == 5) outer8_prepare(&p8, e, x, T, out, in);
    if (op >= 3) dwt = xcalloc(sizeof(int32_t) * (size_t)((o.blocks + 1) * 64 * in + p8.out4 * p8.in4));
    int64_t best = INT64_MAX, reps = 1;
    for (int64_t it = -1; it < iters; it++) {  // it = -1: warm-up, sizes batches to >= 1 ms
        int64_t t0 = now_ns();
        for (int64_t rep = 0; rep < reps; rep++) switch (op) {
            case 0: matvec_batch_raw(w, x, T, y); break;
            case 1: matvec_batch_raw(wt, e, T, y); break;
            case 2: matvec_t_raw(w, e, T, y); break;
            case 3: case 4: outer_raw(&o, dwt); break;
            case 5: outer8_raw(p8.at, p8.bt, p8.out4, p8.in4, p8.Tp, dwt); break;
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
// Data parallelism (bitlinear_grad_dp) runs these from worker threads: each is
// single-threaded, allocates only with malloc (never the collector) and never fails (the
// caller validates everything first). Call rt_train_dp_init() on the calling thread before
// starting workers (lazy tables).

void rt_train_dp_init(void) {
    init_dig();
    build_luts(NULL, 0, NULL);
}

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
