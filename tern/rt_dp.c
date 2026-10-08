// Data parallelism for the BitLinear training step, bit-identical to one worker.
// Reference semantics: tern/dp.py (= matvec_t then trit_update_fused). Design and memory:
// docs/data_parallel.md.
//
//   bitlinear_backward_dp(W, S, E, s, X, eta, gamma, workers)      -> dX (T x in)
//   bitlinear_backward_dp_gpu(W, S, E, s, X, eta, gamma, workers)  -> the same, GPU as one more worker
//   ints_trits(v, cols)                                             -> trits (inverse of trits_ints)
//
// The T tokens are split into contiguous shards, one per worker. Each CPU worker computes
// dX for its shard (W^T e, matvec_t kernel) and its shard's integer gradient
// dW_w = sum_{t in shard} s_t e_t (x) x_t with the outer_acc kernel, one panel of columns
// at a time into its own int32 buffer. After a barrier, the workers split the panel's
// columns (whole groups of 3: three columns share an index byte of W) and, per column, add
// the shards' contributions (exact int32: every partial sum is bounded by max|s x| * T,
// which is checked < 2^31 up front) and apply the fused integer trit update
// (tern/rt_train.c hooks; counter-based PRNG, so visiting order is irrelevant). The sum of
// squares for the normalizer is a u128 per worker, added at the end: exact. Step 1 needs the
// whole gradient's mean square before updating (docs/integer_update.md), so it runs a
// statistics pass first (recomputing the panels if there is more than one, like the fused
// kernel). Hence: same gradient, same K/S/key, same per-weight arithmetic -> same trits,
// accumulators and stats for every worker count.
//
// GPU worker (the _gpu variant): the last shard goes to the GPU via tern/rt_metal.m's public
// rt_matmul_t_gpu (its dX) and rt_matmul_gpu (its gradient: dW^T = X^T E as a matmul with
// E^T as the ternary matrix and the columns of s*x as int8 "tokens"; when s*x is not int8,
// three balanced base-32 digits, each one GPU matmul, recombined exactly). The GPU runs on
// the calling thread while the CPU workers run on GCD threads; the CPU waits for it only
// before the first reduction.
//
// Threads never allocate from the collector: everything they touch is malloc'd or was
// allocated (and is kept reachable, rooted in the stack-allocated dp_t) by the calling thread,
// which alone calls rt_alloc (GPU path). While it waits for the workers the calling thread is
// GC-safe (rt_gc_enter_safe / rt_gc_leave_safe, tern/rt_gc.c), so other tasks can collect;
// the objects the workers write hold no pointers, and the collector does not move objects. Kernels run single-threaded inside each worker (rt_train.c's raw entry
// points), so this composes with TERN_THREADS kernel threading without oversubscription:
// data parallelism uses the per-worker serial kernels, never the threaded ones.

#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;  // must match rt.c
typedef struct { int64_t len; int64_t *v; } ints_t;                           // must match rt.c
typedef struct { int64_t rows, cols, t; } tstate_head;                       // prefix of rt_train.c's tstate_t
typedef unsigned __int128 u128;

void rt_error(const char *msg);
void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void *rt_alloc_atomic_zeroed(size_t n);
ints_t *rt_matmul_gpu(const trits_t *w, const ints_t *x);
ints_t *rt_matmul_t_gpu(const trits_t *w, const ints_t *e);
void rt_gc_enter_safe(void);
void rt_gc_leave_safe(void);

// tern/rt_train.c hooks (single-threaded, malloc only)
void rt_train_dp_init(void);
int8_t *rt_train_dense(const trits_t *w);
void rt_train_matvec_t_raw(const trits_t *w, const int8_t *e8, int64_t T, int64_t *dx);
void *rt_train_outer_new(const int8_t *E, const int64_t *s, const int8_t *x, int64_t T, int64_t out, int64_t in);
void rt_train_outer_free(void *o);
void rt_train_outer_cols(const void *o, int64_t c0, int64_t c1, int32_t *dwt);
int64_t rt_train_step_begin(void *st);
void rt_train_ema(void *st, u128 sumsq);
void rt_train_params(void *st, int64_t eta, int64_t gamma, void *u);
void rt_train_step_end(void *st, u128 sumsq, int64_t flips);
u128 rt_train_sumsq(const int32_t *g, int64_t rows);
int64_t rt_train_update_col(trits_t *w, void *st, const void *u, int64_t c, const int32_t *g);

// Kernel threading (TERN_THREADS, tern/rt.c): rt_kernel_serial(1) makes this thread run the
// kernels inline. Weak no-op fallback for runtimes without it; rt.c's definition wins.
__attribute__((weak)) void rt_kernel_serial(int on) { (void)on; }

static char errbuf[256];
#define FAIL(...) (snprintf(errbuf, sizeof errbuf, __VA_ARGS__), rt_error(errbuf))
#define MAXW 256

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) rt_error("out of memory");
    return p;
}

static ints_t *ints_new(int64_t len) {
    ints_t *x = rt_alloc_atomic_zeroed(sizeof *x + sizeof(int64_t) * (len ? len : 1));
    x->len = len;
    x->v = (int64_t *)(x + 1);
    return x;
}

// dense rows x cols trits (row stride ld) into a new forward-layout trits value
static const int POW3[3] = {1, 3, 9};
static trits_t *trits_pack(const int8_t *d, int64_t ld, int64_t rows, int64_t cols, int transpose) {
    trits_t *w = rt_alloc(sizeof *w);
    w->rows = rows, w->cols = cols;
    w->blocks = (rows + 63) / 64;
    w->groups = (cols + 11) / 12 * 4;
    size_t size = (size_t)(w->blocks * w->groups * 64);
    w->idx = rt_alloc_atomic(size ? size : 1);
    memset(w->idx, 13, size);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++)
            w->idx[((r / 64) * w->groups + c / 3) * 64 + r % 64] +=
                (transpose ? d[c * ld + r] : d[r * ld + c]) * POW3[c % 3];
    return w;
}

trits_t *rt_ints_trits(const ints_t *v, int64_t cols) {
    if (cols <= 0 || v->len % cols) FAIL("ints_trits: length %lld is not a multiple of %lld", (long long)v->len, (long long)cols);
    int8_t *d = xmalloc((size_t)v->len);
    for (int64_t i = 0; i < v->len; i++) {
        if (v->v[i] < -1 || v->v[i] > 1) {
            free(d);
            FAIL("ints_trits: value %lld is not -1, 0 or 1", (long long)v->v[i]);
        }
        d[i] = (int8_t)v->v[i];
    }
    trits_t *w = trits_pack(d, cols, v->len / cols, cols, 0);
    free(d);
    return w;
}

// ---------------------------------------------------------------- the parallel step

enum { PH_PREP, PH_GRAD, PH_STATS, PH_UPDATE };

typedef struct {  // lives on the calling thread's stack: the collector sees its heap pointers
    trits_t *w;
    void *st;
    const void *E, *sv, *X, *dx_obj;  // roots (heap objects the workers read / write)
    int64_t T, out, in, R, eta, gamma;
    const int8_t *e8, *x8;
    const int64_t *s;
    int64_t *dx;
    int nw, phase;
    int64_t sh[MAXW + 2];  // CPU shard w: tokens [sh[w], sh[w + 1]); GPU: [sh[nw], T)
    void *outer[MAXW];
    int32_t *buf[MAXW], *col[MAXW];
    int64_t c0, c1;
    const int64_t *gpu_g;  // GPU shard's dW^T [in][out] (int64) or NULL
    dispatch_semaphore_t gpu_done;
    uint64_t u[16];  // rt_train.c upd_t
    u128 sumsq[MAXW];
    int64_t flips[MAXW];
} dp_t;

static void worker(void *ctx, size_t i) {
    dp_t *p = ctx;
    int64_t t0 = p->sh[i], n = p->sh[i + 1] - t0;
    rt_kernel_serial(1);
    switch (p->phase) {
    case PH_PREP:
        if (n) {
            rt_train_matvec_t_raw(p->w, p->e8 + t0 * p->out, n, p->dx + t0 * p->in);
            p->outer[i] = rt_train_outer_new(p->e8 + t0 * p->out, p->s + t0, p->x8 + t0 * p->in, n, p->out, p->in);
        }
        break;
    case PH_GRAD:
        if (p->outer[i]) rt_train_outer_cols(p->outer[i], p->c0, p->c1, p->buf[i]);
        break;
    default: {  // reduce the shards' panels and (PH_UPDATE) update, whole groups of 3 columns
        int64_t ng = (p->c1 - p->c0 + 2) / 3;
        int64_t g0 = ng * (int64_t)i / p->nw, g1 = ng * (int64_t)(i + 1) / p->nw;
        int64_t c1 = p->c0 + 3 * g1 < p->c1 ? p->c0 + 3 * g1 : p->c1;
        int32_t *g = p->col[i];
        for (int64_t c = p->c0 + 3 * g0; c < c1; c++) {
            int64_t off = (c - p->c0) * p->R;
            memset(g, 0, sizeof(int32_t) * (size_t)p->R);
            for (int k = 0; k < p->nw; k++)
                if (p->outer[k]) {
                    const int32_t *b = p->buf[k] + off;
                    for (int64_t r = 0; r < p->R; r++) g[r] += b[r];
                }
            if (p->gpu_g)
                for (int64_t r = 0; r < p->out; r++) g[r] += (int32_t)p->gpu_g[c * p->out + r];
            p->sumsq[i] += rt_train_sumsq(g, p->out);
            if (p->phase == PH_UPDATE) p->flips[i] += rt_train_update_col(p->w, p->st, p->u, c, g);
        }
    }
    }
    rt_kernel_serial(0);
}

static void run_phase(dp_t *p, int phase) {
    p->phase = phase;
    dispatch_apply_f((size_t)p->nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), p, worker);
}

static u128 collect_sumsq(dp_t *p) {
    u128 s = 0;
    for (int i = 0; i < p->nw; i++) s += p->sumsq[i], p->sumsq[i] = 0;
    return s;
}

// panels of columns (multiples of 3); reduce = PH_STATS or PH_UPDATE
static void panels(dp_t *p, int64_t width, int reduce, int recompute) {
    for (p->c0 = 0; p->c0 < p->in; p->c0 += width) {
        p->c1 = p->c0 + width < p->in ? p->c0 + width : p->in;
        if (recompute) run_phase(p, PH_GRAD);
        if (p->gpu_done) dispatch_semaphore_wait(p->gpu_done, DISPATCH_TIME_FOREVER), p->gpu_done = NULL;
        run_phase(p, reduce);
    }
}

static int64_t panel_width(const dp_t *p) {
    const char *env = getenv("TERN_DP_PANEL_MB");
    int64_t budget = (env && atoll(env) > 0 ? atoll(env) : 32) << 20;
    int64_t w = budget / (p->nw * p->R * 4) / 3 * 3;
    if (w < 3) w = 3;
    if (w >= p->in) w = (p->in + 2) / 3 * 3;
    return w;
}

static void driver(void *ctx) {
    dp_t *p = ctx;
    run_phase(p, PH_PREP);
    int64_t width = panel_width(p);
    int one = width >= p->in;  // the whole layer in one panel: buffers survive between passes
    for (int i = 0; i < p->nw; i++) p->buf[i] = p->outer[i] ? xmalloc(sizeof(int32_t) * (size_t)(p->R * width)) : NULL;
    if (rt_train_step_begin(p->st) == 1) {  // no running estimate yet: statistics pass first
        panels(p, width, PH_STATS, 1);
        rt_train_ema(p->st, collect_sumsq(p));
        rt_train_params(p->st, p->eta, p->gamma, p->u);
        panels(p, width, PH_UPDATE, !one);
    } else {
        rt_train_params(p->st, p->eta, p->gamma, p->u);
        panels(p, width, PH_UPDATE, 1);
    }
    int64_t flips = 0;
    for (int i = 0; i < p->nw; i++) flips += p->flips[i];
    rt_train_step_end(p->st, collect_sumsq(p), flips);
    for (int i = 0; i < p->nw; i++) {
        free(p->buf[i]);
        if (p->outer[i]) rt_train_outer_free(p->outer[i]);
    }
}

static int8_t *int8_of(const ints_t *x, const char *what) {
    int8_t *d = xmalloc((size_t)x->len);
    for (int64_t i = 0; i < x->len; i++) {
        if (x->v[i] < -128 || x->v[i] > 127) {
            free(d);
            FAIL("%s: activations must be int8", what);
        }
        d[i] = (int8_t)x->v[i];
    }
    return d;
}

// the GPU shard (calling thread): dX rows and the shard's dW^T [in][out] (malloc'd int64)
static int64_t *gpu_shard(dp_t *p, int64_t t0) {
    int64_t T = p->T - t0, out = p->out, in = p->in;
    ints_t *e = ints_new(T * out);
    for (int64_t i = 0; i < T * out; i++) e->v[i] = p->e8[t0 * out + i];
    ints_t *dx = rt_matmul_t_gpu(p->w, e);
    memcpy(p->dx + t0 * in, dx->v, sizeof(int64_t) * (size_t)(T * in));
    // dW^T[c] = E_shard^T (out x T, ternary) . v_c, v_c[t] = s_t x_t[c]: a matmul over in "tokens"
    trits_t *m = trits_pack(p->e8 + t0 * out, out, out, T, 1);
    int all8 = 1;
    for (int64_t t = t0; t < p->T && all8; t++)
        for (int64_t c = 0; c < in; c++) {
            int64_t v = p->s[t] * p->x8[t * in + c];
            if (v < -128 || v > 127) { all8 = 0; break; }
        }
    int D = all8 ? 1 : 3;  // else balanced base-32 digits (|v| <= 32768: top digit within int8)
    int64_t *g = calloc((size_t)(in * out) ? (size_t)(in * out) : 1, sizeof(int64_t));
    if (!g) rt_error("out of memory");
    ints_t *v = ints_new(in * T);
    for (int d = 0; d < D; d++) {
        for (int64_t t = 0; t < T; t++)
            for (int64_t c = 0; c < in; c++) {
                int64_t x = p->s[t0 + t] * p->x8[(t0 + t) * in + c], dig = x;
                for (int k = 0; k <= d && D > 1; k++) {
                    int64_t m32 = ((x % 32) + 32) % 32, lo = m32 < 16 ? m32 : m32 - 32;
                    dig = k == D - 1 ? x : lo;
                    x = (x - lo) / 32;
                }
                v->v[c * T + t] = dig;
            }
        ints_t *y = rt_matmul_gpu(m, v);
        for (int64_t i = 0; i < in * out; i++) g[i] += y->v[i] << (5 * d);
    }
    return g;
}

static ints_t *backward_dp(trits_t *w, void *st, const trits_t *E, const ints_t *s, const ints_t *X, int64_t eta,
                           int64_t gamma, int64_t workers, int gpu) {
    const char *what = gpu ? "bitlinear_backward_dp_gpu" : "bitlinear_backward_dp";
    const tstate_head *h = st;
    if (h->rows != w->rows || h->cols != w->cols)
        FAIL("%s: state for %lldx%lld, weights %lldx%lld", what, (long long)h->rows, (long long)h->cols,
             (long long)w->rows, (long long)w->cols);
    if (workers < 1 || workers > MAXW) FAIL("%s: workers must be in [1, %d]", what, MAXW);
    if (E->cols != w->rows)
        FAIL("%s: errors have %lld outputs, weights %lld rows", what, (long long)E->cols, (long long)w->rows);
    int64_t T = E->rows, out = w->rows, in = w->cols;
    if (T == 0) FAIL("%s: no tokens", what);
    if (s->len != T) FAIL("%s: %lld scales for %lld tokens", what, (long long)s->len, (long long)T);
    if (X->len != T * in)
        FAIL("%s: activations have length %lld, expected %lld tokens x %lld", what, (long long)X->len, (long long)T,
             (long long)in);
    if (eta < 0 || eta >= (int64_t)1 << 31) FAIL("%s: eta must be in [0, 2^31)", what);
    if (gamma < 0 || gamma > 65536) FAIL("%s: gamma must be in [0, 65536]", what);
    int8_t *x8 = int8_of(X, what);
    int64_t maxv = 0;
    for (int64_t t = 0; t < T; t++) {
        if (s->v[t] < -32768 || s->v[t] > 32768) {
            free(x8);
            FAIL("%s: scale too large (|s * x| must fit int16)", what);
        }
        for (int64_t c = 0; c < in; c++) {
            int64_t v = s->v[t] * x8[t * in + c];
            if (v < -32768 || v > 32767) {
                free(x8);
                FAIL("%s: s * x does not fit int16", what);
            }
            if ((v < 0 ? -v : v) > maxv) maxv = v < 0 ? -v : v;
        }
    }
    if (maxv * T >= (int64_t)1 << 31) {
        free(x8);
        FAIL("%s: gradient may overflow int32", what);
    }
    rt_train_dp_init();
    dp_t dp;
    memset(&dp, 0, sizeof dp);
    dp_t *p = &dp;
    p->E = E, p->sv = s, p->X = X;
    p->w = w, p->st = st, p->T = T, p->out = out, p->in = in, p->R = (out + 63) / 64 * 64;
    p->eta = eta, p->gamma = gamma, p->x8 = x8, p->s = s->v, p->nw = (int)workers;
    p->e8 = rt_train_dense(E);
    ints_t *dx = ints_new(T * in);
    p->dx = dx->v, p->dx_obj = dx;
    int64_t tcpu = gpu ? T * workers / (workers + 1) : T;  // the GPU is one more equal worker
    for (int i = 0; i <= p->nw; i++) p->sh[i] = tcpu * i / p->nw;
    for (int i = 0; i < p->nw; i++) p->col[i] = xmalloc(sizeof(int32_t) * (size_t)p->R);
    if (tcpu < T) {
        dispatch_group_t grp = dispatch_group_create();
        p->gpu_done = dispatch_semaphore_create(0);
        dispatch_semaphore_t done = p->gpu_done;
        dispatch_group_async_f(grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), p, driver);
        int64_t *g = gpu_shard(p, tcpu);  // meanwhile, on this thread (the only one that allocates)
        p->gpu_g = g;
        dispatch_semaphore_signal(done);
        rt_gc_enter_safe();  // blocking: other tasks may collect meanwhile (we hold no unscanned roots)
        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
        rt_gc_leave_safe();
        free(g);
    } else {  // the driver and the workers only use malloc'd memory and objects rooted in dp
        rt_gc_enter_safe();
        driver(p);
        rt_gc_leave_safe();
    }
    for (int i = 0; i < p->nw; i++) free(p->col[i]);
    free((void *)p->e8), free(x8);
    return dx;
}

ints_t *rt_bitlinear_backward_dp(trits_t *w, void *st, const trits_t *E, const ints_t *s, const ints_t *X,
                                 int64_t eta, int64_t gamma, int64_t workers) {
    return backward_dp(w, st, E, s, X, eta, gamma, workers, 0);
}

ints_t *rt_bitlinear_backward_dp_gpu(trits_t *w, void *st, const trits_t *E, const ints_t *s, const ints_t *X,
                                     int64_t eta, int64_t gamma, int64_t workers) {
    return backward_dp(w, st, E, s, X, eta, gamma, workers, 1);
}
