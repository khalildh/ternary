// Data parallelism for the BitLinear training step: the gradients, split across workers and reduced
// exactly. Reference semantics: tern/dp.py. Design and memory: docs/data_parallel.md.
//
//   bitlinear_grad_dp(W, E, s, X, workers)      -> {dx: E W (T x in), g: G = sum_t s_t E[t] (x) X[t] (out x in)}
//   bitlinear_grad_dp_gpu(W, E, s, X, workers)  -> the same, the GPU as one more worker
//   ints_trits(v, cols)                          -> trits (inverse of trits_ints)
//
// W: tensor[ptrit, 2] (out x in, the whole matrix: its storage is the kernels' trits_t), E: tensor[trit, 2]
// (T x out), s: tensor[int64, 1] (T), X: tensor[int8, 2] (T x in). The update is the caller's: tern code,
// examples/trit_update.tern `update(W, st, r.g, eta, gamma)` on the same ptrit W.
//
// The T tokens are split into contiguous shards, one per worker. Each CPU worker computes dX for its shard
// (W^T e, matvec_t kernel) and its shard's integer gradient dW_w = sum_{t in shard} s_t e_t (x) x_t with the
// outer_acc kernel, one panel of columns at a time into its own int32 buffer. After a barrier, the workers
// split the panel's columns (whole groups of 3) and, per column, add the shards' contributions (exact int32:
// every partial sum is bounded by max|s x| * T, which is checked < 2^31 up front) and store the column of G.
// Integer sums: the same G for every worker count.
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
// the objects the workers write hold no pointers, and the collector does not move objects. Kernels run
// single-threaded inside each worker (rt_train.c's raw entry points), so this composes with TERN_THREADS
// kernel threading without oversubscription: data parallelism uses the per-worker serial kernels, never the
// threaded ones.

#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;  // must match rt.c
typedef struct { int64_t len; int64_t *v; } ints_t;                           // must match rt.c
#define TMAX 6
typedef struct {  // must match rt_tensor.c
    int64_t dtype, rank, size;
    char *data;
    void *buf;
    int64_t shape[TMAX], stride[TMAX];
} tensor_t;
enum { D_TRIT, D_I8, D_I16, D_I32, D_I64 };
typedef struct { tensor_t *dx, *g; } tdpg_t;  // tern/compiler.py RECORDS "tdpg"

void rt_error(const char *msg);
void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void *rt_alloc_atomic_zeroed(size_t n);
ints_t *rt_matmul_gpu(const trits_t *w, const ints_t *x);
ints_t *rt_matmul_t_gpu(const trits_t *w, const ints_t *e);
void rt_gc_enter_safe(void);
void rt_gc_leave_safe(void);
void rt_batch_sync(void);
tensor_t *rt_t_new(int64_t dtype, int64_t rank, const int64_t *shape);  // tern/rt_tensor.c
tensor_t *rt_t_contiguous(const tensor_t *t);
void rt_t_ready(const tensor_t *t);
trits_t *rt_t_ptrits(const tensor_t *t);

// tern/rt_train.c hooks (single-threaded, malloc only)
void rt_train_dp_init(void);
void rt_train_matvec_t_raw(const trits_t *w, const int8_t *e8, int64_t T, int64_t *dx);
void *rt_train_outer_new(const int8_t *E, const int64_t *s, const int8_t *x, int64_t T, int64_t out, int64_t in);
void rt_train_outer_free(void *o);
void rt_train_outer_cols(const void *o, int64_t c0, int64_t c1, int32_t *dwt);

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

enum { PH_PREP, PH_GRAD, PH_REDUCE };

typedef struct {  // lives on the calling thread's stack: the collector sees its heap pointers
    const trits_t *w;
    const tensor_t *E, *sv, *X, *dx_obj, *g_obj;  // roots (heap objects the workers read / write)
    int64_t T, out, in, R;
    const int8_t *e8, *x8;
    const int64_t *s;
    int64_t *dx, *g;
    int nw, phase;
    int64_t sh[MAXW + 2];  // CPU shard w: tokens [sh[w], sh[w + 1]); GPU: [sh[nw], T)
    void *outer[MAXW];
    int32_t *buf[MAXW], *col[MAXW];  // per worker: its panel gradient, its reduced columns
    int64_t c0, c1;
    const int64_t *gpu_g;  // GPU shard's dW^T [in][out] (int64) or NULL
    dispatch_semaphore_t gpu_done;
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
    default: {  // reduce the shards' panels into G's columns, whole groups of 3 columns per worker
        int64_t ng = (p->c1 - p->c0 + 2) / 3;
        int64_t g0 = ng * (int64_t)i / p->nw, g1 = ng * (int64_t)(i + 1) / p->nw;
        int64_t cs = p->c0 + 3 * g0, c1 = p->c0 + 3 * g1 < p->c1 ? p->c0 + 3 * g1 : p->c1, R = p->R, in = p->in;
        int32_t *tile = p->col[i];  // this worker's columns cs .. c1 - 1, R rows each
        for (int64_t c = cs; c < c1; c++) {
            int64_t off = (c - p->c0) * R;
            int32_t *g = tile + (c - cs) * R;
            memset(g, 0, sizeof(int32_t) * (size_t)R);
            for (int k = 0; k < p->nw; k++)
                if (p->outer[k]) {
                    const int32_t *b = p->buf[k] + off;
                    for (int64_t r = 0; r < R; r++) g[r] += b[r];
                }
            if (p->gpu_g)
                for (int64_t r = 0; r < p->out; r++) g[r] += (int32_t)p->gpu_g[c * p->out + r];
        }
        // into G's rows (row-major): a run of c1 - cs values per row, 16 rows at a time, so the tile's
        // cache lines are reused across the 16 rows and every store is sequential
        for (int64_t r0 = 0; r0 < p->out; r0 += 16) {
            int64_t r1 = r0 + 16 < p->out ? r0 + 16 : p->out;
            for (int64_t r = r0; r < r1; r++) {
                int64_t *G = p->g + r * in + cs;
                for (int64_t k = 0; k < c1 - cs; k++) G[k] = tile[k * R + r];
            }
        }
    }
    }
    rt_kernel_serial(0);
}

static void run_phase(dp_t *p, int phase) {
    p->phase = phase;
    dispatch_apply_f((size_t)p->nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), p, worker);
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
    int64_t width = panel_width(p), cmax = 3 * (((width + 2) / 3 + p->nw - 1) / p->nw);  // a worker's columns
    for (int i = 0; i < p->nw; i++) {
        p->buf[i] = p->outer[i] ? xmalloc(sizeof(int32_t) * (size_t)(p->R * width)) : NULL;
        p->col[i] = xmalloc(sizeof(int32_t) * (size_t)(p->R * cmax));
    }
    for (p->c0 = 0; p->c0 < p->in; p->c0 += width) {  // panels of columns (multiples of 3)
        p->c1 = p->c0 + width < p->in ? p->c0 + width : p->in;
        run_phase(p, PH_GRAD);
        if (p->gpu_done) dispatch_semaphore_wait(p->gpu_done, DISPATCH_TIME_FOREVER), p->gpu_done = NULL;
        run_phase(p, PH_REDUCE);
    }
    for (int i = 0; i < p->nw; i++) {
        free(p->buf[i]), free(p->col[i]);
        if (p->outer[i]) rt_train_outer_free(p->outer[i]);
    }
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

static int dense(const tensor_t *t) {  // row-major contiguous
    for (int64_t i = t->rank - 1, st = 1; i >= 0; i--) {
        if (t->shape[i] != 1 && t->stride[i] != st) return 0;
        st *= t->shape[i];
    }
    return 1;
}
static const tensor_t *in_dense(const tensor_t *t) {  // (a pending GPU result written first)
    rt_t_ready(t);
    return dense(t) ? t : rt_t_contiguous(t);
}

static tdpg_t *grad_dp(const tensor_t *W, const tensor_t *Et, const tensor_t *st, const tensor_t *Xt, int64_t workers,
                       int gpu) {
    const char *what = gpu ? "bitlinear_grad_dp_gpu" : "bitlinear_grad_dp";
    rt_batch_sync();  // queued GPU work (it may write W) first
    const trits_t *w = rt_t_ptrits(W);
    if (!w) FAIL("%s: the weights must be a whole ptrit matrix (not a view)", what);
    if (workers < 1 || workers > MAXW) FAIL("%s: workers must be in [1, %d]", what, MAXW);
    int64_t T = Et->shape[0], out = w->rows, in = w->cols;
    if (Et->shape[1] != out)
        FAIL("%s: errors have %lld outputs, weights %lld rows", what, (long long)Et->shape[1], (long long)out);
    if (T == 0) FAIL("%s: no tokens", what);
    if (st->shape[0] != T) FAIL("%s: %lld scales for %lld tokens", what, (long long)st->shape[0], (long long)T);
    if (Xt->shape[0] != T || Xt->shape[1] != in)
        FAIL("%s: activations of shape [%lld, %lld], expected [%lld, %lld]", what, (long long)Xt->shape[0],
             (long long)Xt->shape[1], (long long)T, (long long)in);
    dp_t dp;
    memset(&dp, 0, sizeof dp);
    dp_t *p = &dp;
    p->E = in_dense(Et), p->sv = in_dense(st), p->X = in_dense(Xt);
    p->e8 = (const int8_t *)p->E->data, p->s = (const int64_t *)p->sv->data, p->x8 = (const int8_t *)p->X->data;
    int64_t maxv = 0;
    for (int64_t t = 0; t < T; t++) {
        if (p->s[t] < -32768 || p->s[t] > 32768) FAIL("%s: scale too large (|s * x| must fit int16)", what);
        for (int64_t c = 0; c < in; c++) {
            int64_t v = p->s[t] * p->x8[t * in + c];
            if (v < -32768 || v > 32767) FAIL("%s: s * x does not fit int16", what);
            if ((v < 0 ? -v : v) > maxv) maxv = v < 0 ? -v : v;
        }
    }
    if (maxv * T >= (int64_t)1 << 31) FAIL("%s: gradient may overflow int32", what);
    rt_train_dp_init();
    p->w = w, p->T = T, p->out = out, p->in = in, p->R = (out + 63) / 64 * 64, p->nw = (int)workers;
    tensor_t *dx = rt_t_new(D_I64, 2, (int64_t[]){T, in}), *G = rt_t_new(D_I64, 2, (int64_t[]){out, in});
    memset(dx->data, 0, sizeof(int64_t) * (size_t)(T * in));
    p->dx = (int64_t *)dx->data, p->dx_obj = dx, p->g = (int64_t *)G->data, p->g_obj = G;
    int64_t tcpu = gpu ? T * workers / (workers + 1) : T;  // the GPU is one more equal worker
    for (int i = 0; i <= p->nw; i++) p->sh[i] = tcpu * i / p->nw;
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
    tdpg_t *r = rt_alloc(sizeof *r);
    r->dx = dx, r->g = G;
    return r;
}

tdpg_t *rt_bitlinear_grad_dp(const tensor_t *W, const tensor_t *E, const tensor_t *s, const tensor_t *X,
                             int64_t workers) {
    return grad_dp(W, E, s, X, workers, 0);
}

tdpg_t *rt_bitlinear_grad_dp_gpu(const tensor_t *W, const tensor_t *E, const tensor_t *s, const tensor_t *X,
                                 int64_t workers) {
    return grad_dp(W, E, s, X, workers, 1);
}
