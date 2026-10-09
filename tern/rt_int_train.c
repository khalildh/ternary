// Batched integer forward pass for training (examples/train_forward_int.tern); linked next to
// rt.c and rt_int.c. The specification is tern/intref_train.py (prose: docs/integer_training.md),
// built on the decode-path spec tern/intref.py; tern/intops_train.py is the interpreter's
// version. Every function gives the same integers bit for bit.
//
// Sequence tensors are flat ints of N = B*T rows (row b*T + t = token t of sequence b). The big
// products (BitLinear, attention, head, loss) run on all cores with GCD dispatch_apply_f; each
// output element is computed by exactly one worker with the same integer formula, so results
// do not depend on the scheduling. Workers never allocate collected memory or raise: outputs are
// allocated before the dispatch and range errors are flagged and raised afterwards.

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rt_ifast.h"

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void rt_error(const char *msg);
extern void tern_matvec_kernel(const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups,
                               int64_t *out);

// Layouts shared with tern/rt.c and tern/rt_int.c.
typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;

// GPU routing (tern/rt_metal.m, docs/gpu_training.md): with TERN_DEVICE=gpu / auto the big products
// run on the GPU with exact integer kernels and the CPU applies the same rescale: bit-identical.
int rt_gpu_route(int64_t work, int64_t min_work);
ints_t *rt_matmul_gpu(const trits_t *w, const ints_t *x);
int rt_tmm_gpu(const trits_t *w, const int64_t *x, int64_t T, int trans, int lo, int64_t *y, const void *rs);
// break-even work (multiply-adds) for TERN_DEVICE=auto (docs/gpu_training.md)
#define GPU_MIN_BL ((int64_t)1 << 27)  // matrix units vs multicore NEON: ~even at 2^27 (examples/bench_mma.tern)
#define GPU_MIN_HEAD ((int64_t)1 << 26)
#define GPU_MIN_HEAD_LOSS ((int64_t)1 << 26)  // ~even with the multicore CPU at 2^26 (N 64, V 8192, D 128)
typedef struct { int64_t len, cap; int64_t *items; } list_t;
typedef struct { int64_t rows, cols; int8_t *q; int64_t *scale; } i8mat_t;
typedef struct { trits_t *w; int64_t scale, shift, bits; } ibitlinear_t;
typedef struct { int64_t n_heads; list_t *layers; ints_t *norm, *rope, *silu; i8mat_t *embed; } imodel_t;
// Records; field order must match RECORDS in tern/compiler.py.
typedef struct { ints_t *q, *a, *rms; } inseq_t;
typedef struct { ints_t *out, *mx, *sum; } iattn_t;
typedef struct { ints_t *loss, *lmx, *lsum, *dlogits; } iloss_t;

// Formats (tern/intref.py FORMATS, tern/intref_train.py TRAIN_FORMATS)
enum {
    F_X = 16, F_A = 24, F_H = 11, F_G = 16, F_ROPE = 14, F_S = 16, F_P = 15, F_E = 32, F_L = 16, F_ISQ = 15,
    NORM_BITS = 24, RSQ_FRAC = 7, LN2_S = 45426, F_PL = 24, F_LN = 30, F_LOSS = 16,
};
static const int64_t EPS2 = 42950, LN2_30 = 744261118;
static const int64_t C_MAX = 1LL << 44, ACC_MAX = 1LL << 19;
static const int64_t EXP_COEFFS[4] = {127494503, 515997870, 1070942615, 1073682383};
static const int64_t LN_COEFFS[7] = {-18698223, 88789040, -204391413, 339031100, -534050424, 1073578290, 1581};

static char errbuf[512];

// TERN_PROF_INT_TRAIN=1: time per builtin, printed to stderr at exit
#include <time.h>
enum { P_NORM, P_BL, P_ROPE, P_ATT, P_HEAD, P_LOSS, P_HEADLOSS, P_N };
static const char *PROF_NAME[P_N] = {"inorm_seq", "ibitlinear_seq", "irope_seq", "iattend_seq", "ihead_seq", "iloss_seq", "ihead_loss"};
static int64_t prof_ns[P_N], prof_calls[P_N];
static int prof_on = -1;
static void prof_dump(void) {
    for (int i = 0; i < P_N; i++)
        if (prof_calls[i])
            fprintf(stderr, "%-16s %6lld calls %9.1f ms\n", PROF_NAME[i], (long long)prof_calls[i], prof_ns[i] / 1e6);
}
static int64_t prof_start(void) {
    if (prof_on < 0) {
        const char *e = getenv("TERN_PROF_INT_TRAIN");
        prof_on = e && *e == '1';
        if (prof_on) atexit(prof_dump);
    }
    if (!prof_on) return 0;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static void prof_end(int what, int64_t t0) {
    if (!prof_on) return;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    prof_ns[what] += ts.tv_sec * 1000000000LL + ts.tv_nsec - t0;
    prof_calls[what]++;
}
#define FAIL(...) (snprintf(errbuf, sizeof errbuf, __VA_ARGS__), rt_error(errbuf))
#include "rt_batch.h"

static inline int64_t rshr(int64_t v, int64_t s) { return s > 0 ? (v + (1LL << (s - 1))) >> s : v; }
static inline int64_t sat(int64_t v, int64_t bits) {
    int64_t hi = (1LL << (bits - 1)) - 1, lo = -hi - 1;
    return v < lo ? lo : v > hi ? hi : v;
}
static inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }
static inline int64_t bitlen(uint64_t a) { return a ? 64 - __builtin_clzll(a) : 0; }

static int64_t isqrt64(int64_t a) {  // floor(sqrt(a)), Newton from above (intref.isqrt)
    if (a <= 0) return 0;
    int64_t x = 1LL << ((bitlen(a) + 1) / 2);
    for (;;) {
        int64_t y = (x + a / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

static inline int64_t iexp(int64_t d) {  // exp(d / 2^16) in Q30, d <= 0 (intref.iexp)
    int64_t z = (-d) / LN2_S, r = d + z * LN2_S, y = EXP_COEFFS[0];
    for (int k = 1; k < 4; k++) y = rshr(y * r, F_S) + EXP_COEFFS[k];
    return z > 40 ? 0 : rshr(y, z);
}

static int64_t iln(int64_t S) {  // ln(S / 2^30) in Q16, 0 < S < 2^62 (intref_train.iln)
    int64_t k = bitlen((uint64_t)S) - 1, f = k >= F_LN ? S >> (k - F_LN) : S << (F_LN - k);
    int64_t u = f - (1LL << F_LN), y = LN_COEFFS[0];
    for (int i = 1; i < 7; i++) y = rshr(y * u, F_LN) + LN_COEFFS[i];
    return rshr((k - F_LN) * LN2_30 + y, F_LN - F_LOSS);
}

static ints_t *ints_alloc(int64_t len) {
    ints_t *x = rt_alloc_atomic(sizeof *x + sizeof(int64_t) * (len ? len : 1));
    x->len = len;
    x->v = (int64_t *)(x + 1);
    return x;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) rt_error("out of memory");
    return p;
}

static int64_t rows_of(const char *what, int64_t len, int64_t n) {
    if (n <= 0 || len == 0 || len % n) FAIL("%s: length %lld is not a positive multiple of %lld", what, (long long)len, (long long)n);
    return len / n;
}

static void parallel(size_t n, void *ctx, void (*f)(void *, size_t)) {
    if (n <= 1)
        for (size_t i = 0; i < n; i++) f(ctx, i);
    else
        dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ctx, f);
}

static void check_int8(const char *what, const ints_t *x) {  // to_int8's check, no copy (GPU paths)
    int64_t bad = 0;
    for (int64_t i = 0; i < x->len; i++) bad |= x->v[i] < -127 || x->v[i] > 127;
    if (bad) FAIL("%s: activations must be int8", what);
}

static int8_t *to_int8(const char *what, const ints_t *x) {
    int8_t *d = xmalloc((size_t)x->len);
    int64_t bad = 0;
    for (int64_t i = 0; i < x->len; i++) {
        int64_t v = x->v[i];
        bad |= v < -127 || v > 127;
        d[i] = (int8_t)v;
    }
    if (bad) {
        free(d);
        FAIL("%s: activations must be int8", what);
    }
    return d;
}

// ---------------------------------------------------------------- embedding

ints_t *rt_iembed_seq(const imodel_t *M, const ints_t *tokens) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    const i8mat_t *E = M->embed;
    int64_t N = tokens->len, D = E->cols;
    for (int64_t n = 0; n < N; n++)
        if (tokens->v[n] < 0 || tokens->v[n] >= E->rows) rt_error("iembed_seq: token out of range");
    ints_t *y = ints_alloc(N * D);
    for (int64_t n = 0; n < N; n++) {
        const int8_t *row = E->q + tokens->v[n] * D;
        int64_t e = E->scale[tokens->v[n]];
        for (int64_t i = 0; i < D; i++) y->v[n * D + i] = sat(rshr(row[i] * e, F_E - F_X), 32);
    }
    return y;
}

// ---------------------------------------------------------------- RMSNorm + int8 quantization per row

typedef struct { const int64_t *x, *g; int64_t n, *q, *a, *rms, N; } norm_job;
enum { ROWS = 16 };  // rows per worker item for the cheap row-wise builtins

static void norm_row(const norm_job *j, int64_t row) {
    int64_t n = j->n;
    const int64_t *x = j->x + row * n;
    int64_t *q = j->q + row * n;  // holds v = x * g first
    int64_t m = 0, mx = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t v = sat(rshr(x[i] * j->g[i], F_G), 32);
        q[i] = v;
        if (iabs(v) > m) m = iabs(v);
        if (iabs(x[i]) > mx) mx = iabs(x[i]);
    }
    int64_t s = bitlen(mx) - NORM_BITS;
    if (s < 0) s = 0;
    int64_t ss = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t z = rshr(x[i], s);
        ss += z * z;
    }
    int64_t ms = ss / n + (EPS2 >> (2 * s));
    int64_t rms = isqrt64(ms << (2 * RSQ_FRAC)) << s;
    j->rms[row] = rms;
    if (m == 0) {
        memset(q, 0, sizeof(int64_t) * n);
        j->a[row] = 0;
        return;
    }
    j->a[row] = (m << (F_A + RSQ_FRAC)) / (127 * rms);
    int64_t R = (127LL << 32) / m;
    for (int64_t i = 0; i < n; i++) {
        int64_t v = q[i], a = (iabs(v) * R + (1LL << 31)) >> 32;
        q[i] = v < 0 ? -a : a;
    }
}

static void norm_rows(void *ctx, size_t ci) {
    const norm_job *j = ctx;
    for (int64_t r = (int64_t)ci * ROWS; r < j->N && r < ((int64_t)ci + 1) * ROWS; r++) norm_row(j, r);
}

inseq_t *rt_inorm_seq(const ints_t *x, const ints_t *g) {
    int64_t prof_t0 = prof_start();
    int64_t n = g->len, N = rows_of("inorm_seq", x->len, n);
    inseq_t *r = rt_alloc(sizeof *r);
    r->q = ints_alloc(N * n);
    r->a = ints_alloc(N);
    r->rms = ints_alloc(N);
    if (rt_batch_on() && N < BATCH_MAX_N && n < BATCH_MAX_N) {  // tern/metal/iops.metal norm_fwd
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        rt_bq_norm(x->v, g->v, r->q->v, r->a->v, r->rms->v, N, n);
        rt_batch_out(r->q->v, 8);
        rt_batch_out(r->a->v, 0);
        rt_batch_out(r->rms->v, 0);
        prof_end(P_NORM, prof_t0);
        return r;
    }
    rt_batch_sync();
    norm_job j = {x->v, g->v, n, r->q->v, r->a->v, r->rms->v, N};
    parallel((size_t)((N + ROWS - 1) / ROWS), &j, norm_rows);
    prof_end(P_NORM, prof_t0);
    return r;
}

// ---------------------------------------------------------------- BitLinear over a batch of rows

// lh: 8 bytes per group (l0 l1 l2 h0 h1 h2 0 0), x = l + 16 h with l in [-8, 7] (as rt_train.c)
static void lh_int8(const int8_t *x, int64_t n, int64_t groups, int8_t *lh) {
    memset(lh, 0, (size_t)(groups * 8));
    for (int64_t i = 0; i < n; i++) {
        int32_t v = x[i], m = v & 15, l = m < 8 ? m : m - 16, h = (v >> 4) + (m >= 8);
        lh[8 * (i / 3) + i % 3] = (int8_t)l;
        lh[8 * (i / 3) + 3 + i % 3] = (int8_t)h;
    }
}

static uint8x16_t PICK[2][2][3];
static void init_pick(void) {
    static int ready;
    if (ready) return;
    for (int e = 0; e < 32; e++)
        for (int k = 0; k < 3; k++) {
            int t = e < 27 ? (k == 0 ? e % 3 : k == 1 ? e / 3 % 3 : e / 9) - 1 : 0;
            for (int s = 0; s < 2; s++) PICK[s][e / 16][k][e % 16] = t == 0 ? 6 : (t < 0 ? 8 : 0) + 3 * s + k;
        }
    ready = 1;
}

// per-group 64-byte tables: lo[e] = sum t_k l_k, hi[e] = sum t_k h_k for the 27 patterns e
static void build_luts(const int8_t *lh, int64_t groups, int8_t *luts) {
    for (int64_t g = 0; g < groups; g++, lh += 8, luts += 64) {
        int8x8_t d = vld1_s8(lh);
        int8x16_t v = vcombine_s8(d, vneg_s8(d));
        for (int s = 0; s < 2; s++)
            for (int h = 0; h < 2; h++)
                vst1q_s8(luts + 32 * s + 16 * h,
                         vaddq_s8(vaddq_s8(vqtbl1q_s8(v, PICK[s][h][0]), vqtbl1q_s8(v, PICK[s][h][1])),
                                  vqtbl1q_s8(v, PICK[s][h][2])));
    }
}

typedef struct {
    const trits_t *w;
    const int8_t *x8;
    const int64_t *a;
    int64_t scale, shift, bits, N, chunk, *y;
    int bad_acc;  // set by workers (benign race: only ever set to 1)
} bl_job;

static void bl_chunk(void *ctx, size_t ci) {
    bl_job *j = ctx;
    const trits_t *w = j->w;
    int64_t t0 = (int64_t)ci * j->chunk, t1 = t0 + j->chunk < j->N ? t0 + j->chunk : j->N;
    int8_t *lh = xmalloc((size_t)(w->groups * 8)), *luts = xmalloc((size_t)(w->groups * 64));
    int64_t *acc = xmalloc(sizeof(int64_t) * (size_t)(w->blocks * 64));
    int bad = 0;
    for (int64_t t = t0; t < t1; t++) {
        memset(acc, 0, sizeof(int64_t) * (size_t)(w->blocks * 64));
        lh_int8(j->x8 + t * w->cols, w->cols, w->groups, lh);
        build_luts(lh, w->groups, luts);
        tern_matvec_kernel(w->idx, luts, w->blocks, w->groups, acc);
        int64_t c = j->scale * j->a[t], *y = j->y + t * w->rows;
        for (int64_t r = 0; r < w->rows; r++) {
            bad |= iabs(acc[r]) >= ACC_MAX;
            y[r] = sat(rshr(acc[r] * c, j->shift), j->bits);
        }
    }
    if (bad) j->bad_acc = 1;
    free(lh), free(luts), free(acc);
}

typedef struct {
    int64_t *y;
    const int64_t *a;
    int64_t scale, shift, bits, rows, N, chunk;
    int bad_acc;  // benign race: only ever set to 1
} rescale_job;

static void rescale_rows(void *ctx, size_t ci) {  // the tail of bl_chunk, on GPU accumulators
    rescale_job *j = ctx;
    int bad = 0;
    for (int64_t t = (int64_t)ci * j->chunk; t < j->N && t < ((int64_t)ci + 1) * j->chunk; t++) {
        int64_t c = j->scale * j->a[t], *y = j->y + t * j->rows;
        for (int64_t r = 0; r < j->rows; r++) {
            bad |= iabs(y[r]) >= ACC_MAX;
            y[r] = sat(rshr(y[r] * c, j->shift), j->bits);
        }
    }
    if (bad) j->bad_acc = 1;
}

// ibitlinear_seq's argument checks (rows, units, rescale multipliers); returns N, or with `quiet` -1
// instead of raising
static int64_t bl_rows(const ibitlinear_t *L, const inseq_t *h, int quiet) {  // the shape checks
    const trits_t *w = L->w;
    if (quiet && (w->cols <= 0 || h->q->len == 0 || h->q->len % w->cols)) return -1;
    int64_t N = rows_of("ibitlinear_seq", h->q->len, w->cols);
    if (h->a->len != N) {
        if (quiet) return -1;
        rt_error("ibitlinear_seq: one unit per row expected");
    }
    return N;
}

#define MSG_MULT "irescale: multiplier out of range"
#define MSG_INT8 "ibitlinear_seq: activations must be int8"
#define MSG_ACC "irescale: accumulator out of range"
// In a GPU batch: queue the multipliers' check of L's rescale into the current op (flag bit 4)
static void bl_check_queued(const ibitlinear_t *L, const inseq_t *h, int64_t N) {
    rt_bq_check(h->a->v, N, L->scale, 0, C_MAX - 1, 4);
}

static int64_t bl_check(const ibitlinear_t *L, const inseq_t *h, int quiet) {
    int64_t N = bl_rows(L, h, quiet);
    if (N < 0) return -1;
    for (int64_t t = 0; t < N; t++) {
        int64_t c = L->scale * h->a->v[t];
        if (c < 0 || c >= C_MAX) {
            if (quiet) return -1;
            rt_error("irescale: multiplier out of range");
        }
    }
    return N;
}

ints_t *rt_ibitlinear_seq(const ibitlinear_t *L, const inseq_t *h) {
    int64_t prof_t0 = prof_start();
    const trits_t *w = L->w;
    if (rt_batch_on() && w->blocks && w->groups) {  // queued: the multipliers' check, then the product
        int64_t N = bl_rows(L, h, 0);
        ints_t *y = ints_alloc(N * w->rows);
        int64_t hi = (1LL << (L->bits - 1)) - 1;
        struct { const int64_t *a; int64_t scale, shift, lo, hi; } rs = {h->a->v, L->scale, L->shift, -hi - 1, hi};
        rt_batch_op(4, MSG_MULT, 1, MSG_INT8, 2, MSG_ACC, 0, NULL);
        bl_check_queued(L, h, N);
        if (rt_tmm_gpu(w, h->q->v, N, 0, -127, y->v, &rs) >= 0) {
            rt_batch_out(y->v, (int)L->bits);
            prof_end(P_BL, prof_t0);
            return y;
        }
    }
    rt_batch_sync();
    int64_t N = bl_check(L, h, 0);
    if (w->blocks && w->groups && rt_gpu_route(N * w->rows * w->cols, GPU_MIN_BL)) {
        // the matrix-unit kernel with the rescale in its epilogue (tern/metal/imma.metal)
        ints_t *y = ints_alloc(N * w->rows);
        int64_t hi = (1LL << (L->bits - 1)) - 1;
        struct { const int64_t *a; int64_t scale, shift, lo, hi; } rs = {h->a->v, L->scale, L->shift, -hi - 1, hi};
        int f = rt_tmm_gpu(w, h->q->v, N, 0, -127, y->v, &rs);
        if (f > 0 && (f & 1)) FAIL("%s: activations must be int8", "ibitlinear_seq");
        if (f > 0) rt_error("irescale: accumulator out of range");
        if (f >= 0) {
            prof_end(P_BL, prof_t0);
            return y;
        }
        check_int8("ibitlinear_seq", h->q);  // TERN_METAL_MMA=0: the older mm_* kernel, the rescale on the CPU
        ints_t *acc = rt_matmul_gpu(w, h->q);  // exact int sums, then the CPU's rescale, in place
        rescale_job r = {acc->v, h->a->v, L->scale, L->shift, L->bits, w->rows, N, 64, 0};
        parallel((size_t)((N + r.chunk - 1) / r.chunk), &r, rescale_rows);
        if (r.bad_acc) rt_error("irescale: accumulator out of range");
        prof_end(P_BL, prof_t0);
        return acc;
    }
    int8_t *x8 = to_int8("ibitlinear_seq", h->q);
    ints_t *y = ints_alloc(N * w->rows);
    init_pick();
    bl_job j = {w, x8, h->a->v, L->scale, L->shift, L->bits, N, 8, y->v, 0};
    if (w->blocks && w->groups)
        parallel((size_t)((N + j.chunk - 1) / j.chunk), &j, bl_chunk);
    else
        memset(y->v, 0, sizeof(int64_t) * (size_t)(N * w->rows));
    free(x8);
    if (j.bad_acc) rt_error("irescale: accumulator out of range");
    prof_end(P_BL, prof_t0);
    return y;
}

// ---------------------------------------------------------------- fused epilogues (docs/gpu_training.md)
//
// The BitLinear forward with what follows it in the trainer, in the product's GPU kernel (tern/rt_metal.m,
// tern/metal/imma.metal). Defined as the unfused builtins in order (tern/intops_fused.py), which is also
// the CPU path and the fallback (TERN_METAL_FUSE=0, sizes the kernels don't take, any argument error).

ints_t *rt_iadd(const ints_t *a, const ints_t *b);  // tern/rt_int.c
ints_t *rt_imul(const ints_t *a, const ints_t *b, int64_t shift);
ints_t *rt_isilu(const ints_t *x, const ints_t *table);
int rt_fuse_enabled(void);
int rt_bl_res_gpu(const trits_t *w, const int64_t *x, int64_t T, const void *rs, const int64_t *res, int64_t *y);
int rt_bl_glu_gpu(const trits_t *wg, const trits_t *wu, const int64_t *x, int64_t T, const void *rsg, const void *rsu,
                  const int64_t *tab, int64_t shift, int64_t *gate, int64_t *up, int64_t *g);
typedef struct { ints_t *a, *b, *c; } igrads_t;                                // as tern/rt_int_bwd.c
typedef struct { const int64_t *a; int64_t scale, shift, lo, hi; } bl_rescale;  // rt_metal.m rt_mma_rescale

static bl_rescale rescale_of(const ibitlinear_t *L, const inseq_t *h) {
    int64_t hi = (1LL << (L->bits - 1)) - 1;
    return (bl_rescale){h->a->v, L->scale, L->shift, -hi - 1, hi};
}

static int bl_fused_route(const ibitlinear_t *L, int64_t N) {
    const trits_t *w = L->w;
    return w->blocks && w->groups && rt_fuse_enabled() && rt_gpu_route(N * w->rows * w->cols, GPU_MIN_BL);
}

static void bl_flags(int f) {  // the GPU kernels' flags as ibitlinear_seq's errors (int8 first)
    if (f > 0 && (f & 1)) FAIL("%s: activations must be int8", "ibitlinear_seq");
    if (f > 0) rt_error("irescale: accumulator out of range");
}

// iadd(x, ibitlinear_seq(L, h)): the residual add in the product's epilogue
ints_t *rt_ibitlinear_res(const ibitlinear_t *L, const inseq_t *h, const ints_t *x) {
    int64_t prof_t0 = prof_start();
    if (rt_batch_on()) {  // queued; the composition below is batch-aware too
        int64_t N = bl_rows(L, h, 1);
        if (N > 0 && x->len == N * L->w->rows && L->w->blocks && L->w->groups && rt_fuse_enabled()) {
            ints_t *y = ints_alloc(x->len);
            bl_rescale rs = rescale_of(L, h);
            rt_batch_op(4, MSG_MULT, 1, MSG_INT8, 2, MSG_ACC, 0, NULL);
            bl_check_queued(L, h, N);
            if (rt_bl_res_gpu(L->w, h->q->v, N, &rs, x->v, y->v) >= 0) {
                rt_batch_out(y->v, 32);
                prof_end(P_BL, prof_t0);
                return y;
            }
        }
        return rt_iadd(x, rt_ibitlinear_seq(L, h));
    }
    int64_t N = bl_check(L, h, 1);
    if (N > 0 && x->len == N * L->w->rows && bl_fused_route(L, N)) {
        ints_t *y = ints_alloc(x->len);
        bl_rescale rs = rescale_of(L, h);
        int f = rt_bl_res_gpu(L->w, h->q->v, N, &rs, x->v, y->v);
        if (f >= 0) {
            bl_flags(f);
            prof_end(P_BL, prof_t0);
            return y;
        }
    }
    return rt_iadd(x, rt_ibitlinear_seq(L, h));
}

// {a: gate, b: up, c: imul(isilu(gate, table), up, shift)} with gate = ibitlinear_seq(Lg, h) and up =
// ibitlinear_seq(Lu, h): the SwiGLU product in up's epilogue, both products in one command buffer
igrads_t *rt_ibitlinear_glu(const ibitlinear_t *Lg, const ibitlinear_t *Lu, const inseq_t *h, const ints_t *table,
                            int64_t shift) {
    int64_t prof_t0 = prof_start();
    igrads_t *r = rt_alloc(sizeof *r);  // the record first (on the stack while the vectors are allocated)
    if (rt_batch_on()) {  // queued; the composition below is batch-aware too
        int64_t N = bl_rows(Lg, h, 1);
        if (N > 0 && bl_rows(Lu, h, 1) == N && table->len == 65536 && shift >= 0 && shift <= 62 &&
            Lu->w->rows == Lg->w->rows && Lu->w->cols == Lg->w->cols && Lg->w->blocks && Lg->w->groups &&
            rt_fuse_enabled()) {
            int64_t n = N * Lg->w->rows;
            r->a = ints_alloc(n);
            r->b = ints_alloc(n);
            r->c = ints_alloc(n);
            bl_rescale rg = rescale_of(Lg, h), ru = rescale_of(Lu, h);
            rt_batch_op(4, MSG_MULT, 1, MSG_INT8, 2, MSG_ACC, 0, NULL);
            bl_check_queued(Lg, h, N);
            bl_check_queued(Lu, h, N);
            if (rt_bl_glu_gpu(Lg->w, Lu->w, h->q->v, N, &rg, &ru, table->v, shift, r->a->v, r->b->v, r->c->v) >= 0) {
                rt_batch_out(r->a->v, (int)Lg->bits);
                rt_batch_out(r->b->v, (int)Lu->bits);
                rt_batch_out(r->c->v, 32);
                prof_end(P_BL, prof_t0);
                return r;
            }
        }
        r->a = rt_ibitlinear_seq(Lg, h);
        r->b = rt_ibitlinear_seq(Lu, h);
        r->c = rt_imul(rt_isilu(r->a, table), r->b, shift);
        return r;
    }
    int64_t N = bl_check(Lg, h, 1);
    if (N > 0 && bl_check(Lu, h, 1) == N && table->len == 65536 && shift >= 0 && shift <= 62 &&
        Lu->w->rows == Lg->w->rows && Lu->w->cols == Lg->w->cols && bl_fused_route(Lg, N)) {
        int64_t n = N * Lg->w->rows;
        r->a = ints_alloc(n);
        r->b = ints_alloc(n);
        r->c = ints_alloc(n);
        bl_rescale rg = rescale_of(Lg, h), ru = rescale_of(Lu, h);
        int f = rt_bl_glu_gpu(Lg->w, Lu->w, h->q->v, N, &rg, &ru, table->v, shift, r->a->v, r->b->v, r->c->v);
        if (f >= 0) {
            bl_flags(f);
            prof_end(P_BL, prof_t0);
            return r;
        }
    }
    r->a = rt_ibitlinear_seq(Lg, h);
    r->b = rt_ibitlinear_seq(Lu, h);
    r->c = rt_imul(rt_isilu(r->a, table), r->b, shift);
    return r;
}

// ---------------------------------------------------------------- RoPE: row r at position r mod T

// rows of width D, T per sequence: the number of sequences B
static int64_t seq_shape(const char *what, int64_t len, int64_t D, int64_t T, int64_t H) {
    if (D <= 0 || T <= 0 || H <= 0 || len == 0 || len % (D * T) || D % H)
        FAIL("%s: bad shape (length %lld, width %lld, T %lld, %lld heads)", what, (long long)len, (long long)D,
             (long long)T, (long long)H);
    return len / (D * T);
}

typedef struct { const int64_t *x, *table; int64_t *y, N, D, T, H; } rope_job;

static void rope_rows(void *ctx, size_t ci) {
    const rope_job *j = ctx;
    int64_t hd = j->D / j->H, half = hd / 2;
    for (int64_t n = (int64_t)ci * ROWS; n < j->N && n < ((int64_t)ci + 1) * ROWS; n++) {
        const int64_t *t = j->table + (n % j->T) * half * 2;
        for (int64_t h = 0; h < j->H; h++) {
            const int64_t *v = j->x + n * j->D + h * hd;
            int64_t *o = j->y + n * j->D + h * hd;
            for (int64_t i = 0; i < half; i++) {
                int64_t c = t[2 * i], s = t[2 * i + 1], x1 = v[i], x2 = v[i + half];
                o[i] = sat(rshr(x1 * c - x2 * s, F_ROPE), 16);
                o[i + half] = sat(rshr(x1 * s + x2 * c, F_ROPE), 16);
            }
        }
    }
}

ints_t *rt_irope_seq(const ints_t *x, int64_t D, int64_t T, int64_t n_heads, const ints_t *table) {
    int64_t prof_t0 = prof_start();
    int64_t N = seq_shape("irope_seq", x->len, D, T, n_heads) * T, half = D / n_heads / 2;
    if (T * half * 2 > table->len) rt_error("irope: position beyond the table");
    ints_t *y = ints_alloc(x->len);
    if (rt_batch_on() && x->len < BATCH_MAX_N) {
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        rt_bq_rope(x->v, table->v, table->len, y->v, x->len, D, T, D / n_heads, half, 0);
        rt_batch_out(y->v, 16);
        prof_end(P_ROPE, prof_t0);
        return y;
    }
    rt_batch_sync();
    memcpy(y->v, x->v, sizeof(int64_t) * x->len);  // ragged head tail (if any) unchanged
    rope_job j = {x->v, table->v, y->v, N, D, T, n_heads};
    parallel((size_t)((N + ROWS - 1) / ROWS), &j, rope_rows);
    prof_end(P_ROPE, prof_t0);
    return y;
}

// ---------------------------------------------------------------- causal attention

typedef struct {
    const int16_t *q, *k, *v;  // (N, D) int16 copies (values are saturated int16 by construction)
    int64_t T, D, H, hd, isq;
    int64_t *out, *mx, *sum, *probs;  // probs: (B, H, T, T) or NULL (iattn_probs mode)
    const int64_t *mx_in, *sum_in;    // iattn_probs: the tape's statistics
} att_job;

static inline int64_t dot16(const int16_t *a, const int16_t *b, int64_t n) {
    int64x2_t acc = vdupq_n_s64(0);
    int64_t d = 0;
    for (; d + 8 <= n; d += 8) {
        int16x8_t x = vld1q_s16(a + d), y = vld1q_s16(b + d);
        acc = vpadalq_s32(acc, vmull_s16(vget_low_s16(x), vget_low_s16(y)));  // |product| <= 2^30
        acc = vpadalq_s32(acc, vmull_high_s16(x, y));
    }
    int64_t s = vaddvq_s64(acc);
    for (; d < n; d++) s += (int64_t)a[d] * b[d];
    return s;
}

static void att_head(void *ctx, size_t bh) {  // one (sequence, head)
    const att_job *j = ctx;
    int64_t T = j->T, D = j->D, H = j->H, hd = j->hd, b = (int64_t)bh / H, h = (int64_t)bh % H;
    int64_t *s = xmalloc(sizeof(int64_t) * (size_t)T), *acc = xmalloc(sizeof(int64_t) * (size_t)hd);
    for (int64_t t = 0; t < T; t++) {
        int64_t n = b * T + t, m = INT64_MIN;
        const int16_t *qh = j->q + n * D + h * hd;
        for (int64_t u = 0; u <= t; u++) {
            s[u] = rshr(dot16(qh, j->k + (b * T + u) * D + h * hd, hd) * j->isq, 2 * F_H + F_ISQ - F_S);
            if (s[u] > m) m = s[u];
        }
        if (j->probs) {  // recompute from the tape's statistics
            int64_t mt = j->mx_in[n * H + h], S = j->sum_in[n * H + h];
            int64_t *p = j->probs + ((b * H + h) * T + t) * T;
            for (int64_t u = 0; u <= t; u++) p[u] = ((iexp(s[u] - mt) << F_P) + (S >> 1)) / S;
            continue;  // the rest of the row stays 0 (zeroed allocation)
        }
        int64_t S = 0;
        for (int64_t u = 0; u <= t; u++) S += (s[u] = iexp(s[u] - m));
        j->mx[n * H + h] = m;
        j->sum[n * H + h] = S;
        memset(acc, 0, sizeof(int64_t) * (size_t)hd);
        for (int64_t u = 0; u <= t; u++) {
            int64_t p = ((s[u] << F_P) + (S >> 1)) / S;
            if (!p) continue;
            const int16_t *v = j->v + (b * T + u) * D + h * hd;
            for (int64_t d = 0; d < hd; d++) acc[d] += p * v[d];
        }
        int64_t *o = j->out + n * D + h * hd;
        for (int64_t d = 0; d < hd; d++) o[d] = sat(rshr(acc[d], F_P + F_H - F_X), 32);
    }
    free(s), free(acc);
}

static int16_t *to_int16(const char *what, const ints_t *x) {
    int16_t *d = xmalloc(sizeof(int16_t) * (size_t)x->len);
    int64_t bad = 0;
    for (int64_t i = 0; i < x->len; i++) {
        int64_t v = x->v[i];
        bad |= v < -32768 || v > 32767;
        d[i] = (int16_t)v;
    }
    if (bad) {
        free(d);
        FAIL("%s: q, k, v must be int16 (Q11)", what);
    }
    return d;
}

static att_job att_setup(const char *what, const ints_t *Q, const ints_t *K, const ints_t *V, int64_t D, int64_t T,
                         int64_t H, int64_t *B) {
    if (Q->len != K->len || (V && V->len != Q->len)) FAIL("%s: q, k, v differ in length", what);
    *B = seq_shape(what, Q->len, D, T, H);
    att_job j = {0};
    j.T = T, j.H = H, j.D = D, j.hd = D / H;
    j.isq = isqrt64((1LL << (2 * F_ISQ)) / j.hd);
    j.q = to_int16(what, Q), j.k = to_int16(what, K), j.v = V ? to_int16(what, V) : NULL;
    return j;
}

// The fused attention kernels (tern/metal/iattn.metal); 1 done, 0 not taken, -1 an input out of range
int rt_iattn_gpu(const int64_t *Q, const int64_t *K, const int64_t *V, const int64_t *dO, int64_t B, int64_t T,
                 int64_t D, int64_t H, int64_t isq, int64_t *out, int64_t *mx, int64_t *sum, int64_t *dK,
                 int64_t *dV, int64_t *nsat);
#define GPU_MIN_ATT ((int64_t)1 << 22)  // multiply-adds of q.k over the causal pairs (measured: ~even at 2^21)

iattn_t *rt_iattend_seq(const ints_t *Q, const ints_t *K, const ints_t *V, int64_t D, int64_t T, int64_t H) {
    int64_t prof_t0 = prof_start();
    int64_t B;
    iattn_t *r = rt_alloc(sizeof *r);
    // the fused GPU kernels (shape errors: att_setup below; out of range inputs: the CPU raises)
    if (Q->len == K->len && V->len == Q->len && D > 0 && T > 0 && H > 0 && D % H == 0 && Q->len % (D * T) == 0 &&
        Q->len && (rt_batch_on() || rt_gpu_route(Q->len / D * H * (T + 1) / 2 * (D / H), GPU_MIN_ATT))) {
        B = Q->len / (D * T);
        r->out = ints_alloc(Q->len);
        r->mx = ints_alloc(B * T * H);
        r->sum = ints_alloc(B * T * H);
        if (rt_batch_on()) {
            rt_batch_op(1, "iattend_seq: q, k, v must be int16 (Q11)", 0, NULL, 0, NULL, 0, NULL);
            if (rt_iattn_gpu(Q->v, K->v, V->v, NULL, B, T, D, H, isqrt64((1LL << (2 * F_ISQ)) / (D / H)), r->out->v,
                             r->mx->v, r->sum->v, NULL, NULL, NULL) > 0) {
                rt_batch_out(r->out->v, 32);
                prof_end(P_ATT, prof_t0);
                return r;
            }
            rt_batch_sync();
        }
        if (rt_iattn_gpu(Q->v, K->v, V->v, NULL, B, T, D, H, isqrt64((1LL << (2 * F_ISQ)) / (D / H)), r->out->v,
                         r->mx->v, r->sum->v, NULL, NULL, NULL) > 0) {
            prof_end(P_ATT, prof_t0);
            return r;
        }
    }
    rt_batch_sync();
    att_job j = att_setup("iattend_seq", Q, K, V, D, T, H, &B);
    r->out = ints_alloc(Q->len);
    r->mx = ints_alloc(B * T * H);
    r->sum = ints_alloc(B * T * H);
    j.out = r->out->v, j.mx = r->mx->v, j.sum = r->sum->v;
    parallel((size_t)(B * H), &j, att_head);
    free((void *)j.q), free((void *)j.k), free((void *)j.v);
    prof_end(P_ATT, prof_t0);
    return r;
}

ints_t *rt_iattn_probs(const ints_t *Q, const ints_t *K, const iattn_t *A, int64_t D, int64_t T, int64_t H) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t B;
    att_job j = att_setup("iattn_probs", Q, K, NULL, D, T, H, &B);
    if (A->mx->len != B * T * H || A->sum->len != B * T * H) rt_error("iattn_probs: statistics do not match");
    for (int64_t i = 0; i < A->sum->len; i++)
        if (A->sum->v[i] <= 0) rt_error("iattn_probs: statistics do not match");
    ints_t *p = ints_alloc(B * H * T * T);
    memset(p->v, 0, sizeof(int64_t) * (size_t)p->len);
    j.probs = p->v, j.mx_in = A->mx->v, j.sum_in = A->sum->v;
    parallel((size_t)(B * H), &j, att_head);
    free((void *)j.q), free((void *)j.k);
    return p;
}

// ---------------------------------------------------------------- tied int8 head

typedef struct { const i8mat_t *E; const int8_t *q; const int64_t *a; int64_t N, chunk, *out; } head_job;

static void head_chunk(void *ctx, size_t ci) {  // a block of vocabulary rows against every token
    const head_job *j = ctx;
    int64_t V = j->E->rows, cols = j->E->cols;
    int64_t r0 = (int64_t)ci * j->chunk, r1 = r0 + j->chunk < V ? r0 + j->chunk : V;
    for (int64_t n = 0; n < j->N; n++) {
        const int8_t *x = j->q + n * cols;
        for (int64_t r = r0; r < r1; r++) {
            const int8_t *w = j->E->q + r * cols;
            int64_t c = 0;
            int32x4_t acc = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
            for (; c + 16 <= cols; c += 16) acc = vdotq_s32(acc, vld1q_s8(w + c), vld1q_s8(x + c));
#else
            for (; c + 16 <= cols; c += 16) {
                int8x16_t a = vld1q_s8(w + c), b = vld1q_s8(x + c);
                acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
                acc = vpadalq_s16(acc, vmull_high_s8(a, b));
            }
#endif
            int64_t dot = vaddvq_s32(acc);
            for (; c < cols; c++) dot += (int64_t)w[c] * x[c];
            int64_t k = rshr(j->E->scale[r] * j->a[n], F_A);
            j->out[n * V + r] = sat(rshr(dot * k, F_E - F_L), 32);
        }
    }
}

// The head and the loss on the GPU (tern/rt_metal.m, tern/metal/ihead.metal): 1 done, 0 not taken.
// With `logits`: ihead_seq's logits; otherwise ihead_loss's loss, lmx, lsum and dlogits.
int rt_ihead_gpu(const int64_t *Q, const int8_t *E, const int64_t *Es, const int64_t *a, int64_t N, int64_t V,
                 int64_t D, int64_t *logits, const int64_t *tg, int64_t *loss, int64_t *lmx, int64_t *lsum,
                 int64_t *dl);

ints_t *rt_ihead_seq(const imodel_t *M, const inseq_t *h) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t prof_t0 = prof_start();
    const i8mat_t *E = M->embed;
    int64_t N = rows_of("ihead_seq", h->q->len, E->cols);
    if (h->a->len != N) rt_error("ihead_seq: one unit per row expected");
    ints_t *y = ints_alloc(N * E->rows);
    // dot[n][r] = sum_c q[n][c] E[r][c] (int8, int32 sums as the SDOT kernel; cols < 2^17 keeps
    // them < 2^31) and the rescale, on the GPU
    if (E->cols < (1 << 17) && rt_gpu_route(N * E->rows * E->cols, GPU_MIN_HEAD)) {
        check_int8("ihead", h->q);
        if (rt_ihead_gpu(h->q->v, E->q, E->scale, h->a->v, N, E->rows, E->cols, y->v, NULL, NULL, NULL, NULL, NULL)) {
            prof_end(P_HEAD, prof_t0);
            return y;
        }
    }
    int8_t *q = to_int8("ihead", h->q);
    head_job j = {E, q, h->a->v, N, 64, y->v};
    parallel((size_t)((E->rows + j.chunk - 1) / j.chunk), &j, head_chunk);
    free(q);
    prof_end(P_HEAD, prof_t0);
    return y;
}

// ---------------------------------------------------------------- integer cross-entropy

typedef struct { const int64_t *lg, *tg; int64_t V, *loss, *lmx, *lsum, *d; } loss_job;

static void loss_row(void *ctx, size_t n) {
    const loss_job *j = ctx;
    int64_t V = j->V;
    const int64_t *l = j->lg + n * V;
    int64_t *d = j->d + n * V, m = l[0], mn = l[0];
    for (int64_t i = 1; i < V; i++) {
        m = l[i] > m ? l[i] : m;
        mn = l[i] < mn ? l[i] : mn;
    }
    int64_t S = 0, i = 0;
    if (m < (1LL << 62) && mn > -(1LL << 62)) {  // l - m cannot overflow: NEON iexp (tern/rt_ifast.h)
        int64x2_t Sv = vdupq_n_s64(0);
        for (; i + 4 <= V; i += 4) Sv = iexp4(l + i, m, d + i, Sv);
        S = vaddvq_s64(Sv);
    }
    for (; i < V; i++) S += (d[i] = iexp(l[i] - m));
    // p = ((e << F_PL) + S/2) / S by a per-row reciprocal (tern/rt_ifast.h, exact for every
    // numerator < 2^64): e = iexp(.) is in [0, 2^30) and S >= iexp(0) > 2^29, so the numerator is
    // in [0, 2^63) and the signed and unsigned quotients agree. The guard only fails for rows
    // whose l - m overflowed (int64 wrap: garbage either way), which keep the plain division.
    if (S >= 2 && S < (1LL << 62) && m < (1LL << 62) && mn > -(1LL << 62)) {
        rdiv_t r = rdiv_init((uint64_t)S);
        uint64_t h = (uint64_t)(S >> 1);
        for (i = 0; i < V; i++) d[i] = (int64_t)rdiv(r, ((uint64_t)d[i] << F_PL) + h);
    } else {
        for (i = 0; i < V; i++) d[i] = ((d[i] << F_PL) + (S >> 1)) / S;
    }
    int64_t t = j->tg[n];
    d[t] -= 1LL << F_PL;
    j->lmx[n] = m, j->lsum[n] = S;
    j->loss[n] = iln(S) - (l[t] - m);
}

iloss_t *rt_iloss_seq(const ints_t *logits, const ints_t *targets) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t prof_t0 = prof_start();
    int64_t N = targets->len;
    if (N == 0 || logits->len % N || logits->len == 0) rt_error("iloss_seq: logits are not a whole number of rows per target");
    int64_t V = logits->len / N;
    for (int64_t n = 0; n < N; n++)
        if (targets->v[n] < 0 || targets->v[n] >= V) rt_error("iloss_seq: target out of range");
    iloss_t *r = rt_alloc(sizeof *r);
    r->loss = ints_alloc(N);
    r->lmx = ints_alloc(N);
    r->lsum = ints_alloc(N);
    r->dlogits = ints_alloc(N * V);
    loss_job j = {logits->v, targets->v, V, r->loss->v, r->lmx->v, r->lsum->v, r->dlogits->v};
    parallel((size_t)N, &j, loss_row);
    prof_end(P_LOSS, prof_t0);
    return r;
}

// ihead_loss(M, h, targets) = iloss_seq(ihead_seq(M, h), targets), fused: on the GPU the logits
// stay in a GPU buffer and the loss kernel follows the head kernel in one command buffer.
iloss_t *rt_ihead_loss(const imodel_t *M, const inseq_t *h, const ints_t *targets) {
    int64_t prof_t0 = prof_start();
    const i8mat_t *E = M->embed;
    int64_t N = rows_of("ihead_loss", h->q->len, E->cols), V = E->rows;
    if (h->a->len != N) rt_error("ihead_loss: one unit per row expected");
    if (targets->len != N) rt_error("ihead_loss: one target per row expected");
    if (rt_batch_on() && E->cols < (1 << 17) && N < BATCH_MAX_N) {
        rt_batch_op(1, "ihead_loss: activations must be int8", 0, NULL, 0, NULL, 0, NULL);
        rt_bq_check(h->q->v, h->q->len, 1, -127, 127, 1);
        if (rt_batch_bound(targets->v) >= 0) rt_batch_sync();  // checked on the CPU
        for (int64_t n = 0; n < N; n++)
            if (targets->v[n] < 0 || targets->v[n] >= V) rt_error("ihead_loss: target out of range");
        iloss_t *r = rt_alloc(sizeof *r);
        r->loss = ints_alloc(N);
        r->lmx = ints_alloc(N);
        r->lsum = ints_alloc(N);
        r->dlogits = ints_alloc(N * V);
        if (rt_ihead_gpu(h->q->v, E->q, E->scale, h->a->v, N, V, E->cols, NULL, targets->v, r->loss->v, r->lmx->v,
                         r->lsum->v, r->dlogits->v)) {
            rt_batch_out(r->dlogits->v, 26);
            prof_end(P_HEADLOSS, prof_t0);
            return r;
        }
    }
    rt_batch_sync();
    check_int8("ihead_loss", h->q);
    for (int64_t n = 0; n < N; n++)
        if (targets->v[n] < 0 || targets->v[n] >= V) rt_error("ihead_loss: target out of range");
    if (E->cols < (1 << 17) && rt_gpu_route(N * V * E->cols, GPU_MIN_HEAD_LOSS)) {
        iloss_t *r = rt_alloc(sizeof *r);
        r->loss = ints_alloc(N);
        r->lmx = ints_alloc(N);
        r->lsum = ints_alloc(N);
        r->dlogits = ints_alloc(N * V);
        if (rt_ihead_gpu(h->q->v, E->q, E->scale, h->a->v, N, V, E->cols, NULL, targets->v, r->loss->v, r->lmx->v,
                         r->lsum->v, r->dlogits->v)) {
            prof_end(P_HEADLOSS, prof_t0);
            return r;
        }
    }
    iloss_t *r = rt_iloss_seq(rt_ihead_seq(M, h), targets);
    prof_end(P_HEADLOSS, prof_t0);
    return r;
}

// ---------------------------------------------------------------- saving a ragged list of ints

// 1-D int64 .npy: [n, len_0 .. len_{n-1}, data...] (tern/intops_train.py load_ragged)
void rt_save_ragged(const char *path, const list_t *rows) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t n = rows->len, total = 1 + n;
    for (int64_t i = 0; i < n; i++) total += ((const ints_t *)rows->items[i])->len;
    char header[128];
    int len = snprintf(header, sizeof header, "{'descr': '<i8', 'fortran_order': False, 'shape': (%lld,), }",
                       (long long)total);
    int hl = (10 + len + 1 + 63) / 64 * 64 - 10;
    memset(header + len, ' ', (size_t)(hl - len - 1));
    header[hl - 1] = '\n';
    FILE *f = fopen(path, "wb");
    if (!f) FAIL("cannot write %s", path);
    unsigned short h16 = (unsigned short)hl;
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&h16, 2, 1, f);
    fwrite(header, 1, (size_t)hl, f);
    fwrite(&n, sizeof n, 1, f);
    for (int64_t i = 0; i < n; i++) fwrite(&((const ints_t *)rows->items[i])->len, sizeof(int64_t), 1, f);
    for (int64_t i = 0; i < n; i++) {
        const ints_t *r = (const ints_t *)rows->items[i];
        fwrite(r->v, sizeof(int64_t), (size_t)r->len, f);
    }
    fclose(f);
}
