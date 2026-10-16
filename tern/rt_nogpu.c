// The GPU runtimes' entry points on a platform without Metal (Linux): linked instead of tern/rt_metal.m,
// rt_gpu_batch.m and rt_gpu_lang.m (tern/compiler.py RUNTIMES). Each behaves as its Metal version does on a
// Mac whose GPU is unavailable (metal_ready() / gpu_init() false): the routing functions say "CPU", the
// *_gpu kernels return their "not done" value so the caller runs its CPU path, GPU batches never open,
// `gpu parallel for` runs on the CPU, and the operations that need a GPU (TERN_DEVICE=gpu matmul, `gpu
// kernel` launches) report that there is none. The CPU matmul / matmul_t and the TERN_DEVICE parsing
// are copies of rt_metal.m's (keep them in step).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;
typedef void (*par_body)(int64_t *ctx, int64_t i);
typedef int64_t (*par_value)(int64_t *ctx, int64_t i);

void rt_error(const char *msg);
void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
ints_t *rt_matvec_cpu(const trits_t *w, const ints_t *x);
ints_t *rt_matvec_batch(const trits_t *w, const ints_t *x);  // tern/rt_train.c (multicore)
void rt_par_check_alias(const char *desc, int64_t *ctx);     // tern/rt_par.c
void rt_par_run_cpu(par_body fn, int64_t *ctx, int64_t lo, int64_t hi);
int64_t rt_par_reduce_cpu(par_value fn, int64_t *ctx, int64_t lo, int64_t hi, int64_t op);
int64_t rt_par_reduce_empty(int64_t op, int64_t lo, int64_t hi);

static char errbuf[256];

// ---- tern/rt_metal.m

enum { DEV_CPU, DEV_GPU, DEV_AUTO };

static int device_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *s = getenv("TERN_DEVICE");
        if (!s || !*s || !strcmp(s, "cpu")) mode = DEV_CPU;
        else if (!strcmp(s, "gpu")) mode = DEV_GPU;
        else if (!strcmp(s, "auto")) mode = DEV_AUTO;
        else rt_error("TERN_DEVICE must be cpu, gpu or auto");
    }
    return mode;
}

static void fail(const char *fmt, long long a, long long b, long long c) {
    snprintf(errbuf, sizeof errbuf, fmt, a, b, c);
    rt_error(errbuf);
}

static void need_gpu(const char *what) {
    snprintf(errbuf, sizeof errbuf, "%s: no Metal GPU available", what);
    rt_error(errbuf);
}

int rt_metal_ready(void) { return 0; }
int rt_metal_device_mode(void) { return device_mode(); }
void *rt_metal_heap_view(const void *p, size_t n, size_t *off) {
    (void)p, (void)n, (void)off;
    return NULL;
}
void rt_metal_views_reset(void) {}
int rt_gpu_route(int64_t work, int64_t min_work) {
    (void)work, (void)min_work;
    device_mode();  // (validates TERN_DEVICE)
    return 0;
}
int rt_fuse_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *s = getenv("TERN_METAL_FUSE");
        on = !(s && *s == '0');
    }
    return on;
}

static ints_t *ints_new(int64_t len) {
    ints_t *y = rt_alloc_atomic(sizeof *y + sizeof(int64_t) * (len ? len : 1));  // header and data
    y->len = len;
    y->v = (int64_t *)(y + 1);
    return y;
}

static int64_t tokens(const char *what, int64_t len, int64_t n, const trits_t *w) {
    if (n <= 0 || len % n) fail(what, w->rows, w->cols, len);
    if (n > ((int64_t)1 << 23)) rt_error("matmul: matrix too large for 32-bit accumulators");
    return len / n;
}

#define FWD_SHAPE "matmul: (%lld, %lld) matrix with ints of length %lld (need a multiple of the column count)"
#define BWD_SHAPE "matmul_t: (%lld, %lld) matrix with ints of length %lld (need a multiple of the row count)"

ints_t *rt_matmul_gpu(const trits_t *w, const ints_t *x) {
    tokens(FWD_SHAPE, x->len, w->cols, w);
    need_gpu("matmul");
    return NULL;
}
ints_t *rt_matmul_t_gpu(const trits_t *w, const ints_t *e) {
    tokens(BWD_SHAPE, e->len, w->rows, w);
    need_gpu("matmul_t");
    return NULL;
}
void rt_matmul_gpu_many(const trits_t **w, const ints_t **x, ints_t **y, int n) {
    (void)w, (void)x, (void)y, (void)n;
    need_gpu("matmul");
}

// the kernels a caller tries before its CPU path: 0 or -1 is "not done", as without a Metal device
int rt_take_wsum_gpu(void) { return 0; }
int rt_scatter_wadd_gpu(void) { return 0; }
int rt_gemm_gpu(void) { return 0; }
void rt_gemm_gpu_guarded(void) { rt_error("gemm: no Metal GPU available"); }
int rt_iattn_gpu(void) { return 0; }
int rt_ihead_gpu(void) { return 0; }
int rt_head_bwd_gpu(void) { return -1; }
int rt_tensor_mm_gpu(void) { return 0; }
int rt_tmm_gpu(void) { return -1; }
int rt_i8mm_gpu(void) { return -1; }
int rt_bl_res_gpu(void) { return -1; }
int rt_bl_glu_gpu(void) { return -1; }
int rt_bl_bwd_gpu(void) { return -1; }

static void check_int8(const char *what, const ints_t *x) {
    int64_t bad = 0;
    for (int64_t i = 0; i < x->len; i++) bad |= (x->v[i] + 128) >> 8;  // nonzero unless int8
    if (bad) {
        snprintf(errbuf, sizeof errbuf, "%s: activations must be int8", what);
        rt_error(errbuf);
    }
}

static ints_t *matmul_cpu(const trits_t *w, const ints_t *x, int64_t T) {
    if (T > 0 && w->cols > 0) return rt_matvec_batch(w, x);  // same sums, split across cores
    ints_t *y = ints_new(T * w->rows);
    for (int64_t t = 0; t < T; t++) {
        ints_t xt = {w->cols, x->v + t * w->cols};
        ints_t *yt = rt_matvec_cpu(w, &xt);
        memcpy(y->v + t * w->rows, yt->v, sizeof(int64_t) * w->rows);
    }
    return y;
}

ints_t *rt_matmul_cpu(const trits_t *w, const ints_t *x) {
    int64_t T = tokens(FWD_SHAPE, x->len, w->cols, w);
    check_int8("matmul", x);
    return matmul_cpu(w, x, T);
}

// W^T (cols x rows) in the kernel layout, built on the CPU from W's
static trits_t *transpose_cpu(const trits_t *w) {
    trits_t *t = rt_alloc(sizeof *t);
    t->rows = w->cols, t->cols = w->rows;
    t->blocks = (t->rows + 63) / 64, t->groups = (t->cols + 11) / 12 * 4;
    size_t size = (size_t)(t->blocks * t->groups * 64);
    t->idx = rt_alloc_atomic(size ? size : 1);
    memset(t->idx, 13, size);
    // contribution of each source pattern's digit k to the target pattern, per r % 3
    static int8_t add[27][3][3];
    for (int e = 0; e < 27; e++)
        for (int k = 0; k < 3; k++)
            for (int m = 0, p = 1; m < 3; m++, p *= 3) add[e][k][m] = (int8_t)((e / (k ? k == 1 ? 3 : 9 : 1) % 3 - 1) * p);
    for (int64_t r = 0; r < w->rows; r++) {
        const uint8_t *src = w->idx + (r / 64) * w->groups * 64 + r % 64;
        uint8_t *dst = t->idx + r / 3 * 64;
        int m = (int)(r % 3);
        for (int64_t g = 0; g * 3 < w->cols; g++) {
            int e = src[g * 64];
            for (int k = 0; k < 3 && 3 * g + k < w->cols; k++) {
                int64_t c = 3 * g + k;
                dst[(c / 64) * t->groups * 64 + c % 64] += add[e][k][m];
            }
        }
    }
    return t;
}

ints_t *rt_matmul_t_cpu(const trits_t *w, const ints_t *e) {
    int64_t T = tokens(BWD_SHAPE, e->len, w->rows, w);
    check_int8("matmul_t", e);
    return matmul_cpu(transpose_cpu(w), e, T);
}

ints_t *rt_matmul(const trits_t *w, const ints_t *x) {
    if (device_mode() == DEV_GPU) return rt_matmul_gpu(w, x);
    return rt_matmul_cpu(w, x);
}

ints_t *rt_matmul_t(const trits_t *w, const ints_t *e) {
    if (device_mode() == DEV_GPU) return rt_matmul_t_gpu(w, e);
    return rt_matmul_t_cpu(w, e);
}

// (rt_metal.m's matvec hook sends TERN_DEVICE=gpu matvecs to the GPU; without one, rt.c's CPU path
// reports a shape error first, then matmul_gpu's need_gpu)
extern ints_t *(*rt_matvec_hook)(const trits_t *w, const ints_t *x);  // tern/rt.c
static ints_t *matvec_hook(const trits_t *w, const ints_t *x) {
    if (device_mode() != DEV_GPU) return NULL;
    if (x->len != w->cols || !w->cols) return NULL;
    need_gpu("matvec");
    return NULL;
}
__attribute__((constructor)) static void install_hook(void) { rt_matvec_hook = matvec_hook; }

// ---- tern/rt_gpu_batch.m: a batch never opens, so every batch-aware builtin runs as outside one

int rt_batch_on(void) { return 0; }
int64_t rt_gpu_batch_begin(void) {
    device_mode();
    return 0;
}
int64_t rt_gpu_batch_end(void) { return 0; }
int rt_batch_armed(void) { return 0; }
void rt_batch_keep(const void *p) { (void)p; }
void rt_batch_out_n(const void *p, int bits, int64_t bytes) { (void)p, (void)bits, (void)bytes; }
void rt_batch_out_once(const void *p, int64_t bytes) { (void)p, (void)bytes; }
void rt_batch_out(const void *p, int bits) { (void)p, (void)bits; }
int rt_batch_writes(const void *lo, const void *hi) {
    (void)lo, (void)hi;
    return 0;
}
int rt_batch_bound(const void *p) {
    (void)p;
    return -1;
}
void rt_batch_defer(void (*fn)(void *, int64_t, const uint32_t *), void *ctx, int64_t arg) {
    (void)fn, (void)ctx, (void)arg;
    rt_error("gpu batch: no Metal GPU available");
}
int rt_batch_op(uint32_t b0, const char *m0, uint32_t b1, const char *m1, uint32_t b2, const char *m2, uint32_t b3,
                const char *m3) {
    (void)b0, (void)m0, (void)b1, (void)m1, (void)b2, (void)m2, (void)b3, (void)m3;
    return 0;
}
void rt_batch_prof_name(const char *name) { (void)name; }
void rt_batch_sync(void) {}
static void no_batch(void) { rt_error("gpu batch: no Metal GPU available"); }
void rt_bq_check(void) { no_batch(); }
void rt_bq_ew(void) { no_batch(); }
void rt_bq_rope(void) { no_batch(); }
void rt_bq_norm(void) { no_batch(); }
void rt_bq_norm_bwd(void) { no_batch(); }
void rt_bq_dot(void) { no_batch(); }
void rt_bq_tu_stats(void) { no_batch(); }
void rt_bq_tu_update(void) { no_batch(); }

// ---- tern/rt_gpu_lang.m: `gpu parallel for` on the CPU, `gpu kernel` launches report there is no GPU

int64_t rt_gpu_available(void) { return 0; }

void rt_gpu_par_for(const char *desc, int64_t *ctx, par_body fn, int64_t lo, int64_t hi, const char *msl) {
    (void)msl;
    rt_par_check_alias(desc, ctx);
    if (hi <= lo) return;
    rt_par_run_cpu(fn, ctx, lo, hi);
}

int64_t rt_gpu_par_reduce(const char *desc, int64_t *ctx, par_value fn, int64_t lo, int64_t hi, int64_t op,
                          const char *msl) {
    (void)msl;
    rt_par_check_alias(desc, ctx);
    if (hi <= lo) return rt_par_reduce_empty(op, lo, hi);
    return rt_par_reduce_cpu(fn, ctx, lo, hi, op);
}

void rt_gpuk_launch(const char *msl, const char *mname, const char *sig, const int64_t *argv, int64_t groups,
                    int64_t groups_list) {
    (void)msl, (void)mname, (void)argv, (void)groups, (void)groups_list;
    char msg[512];
    const char *semi = strchr(sig, ';');
    snprintf(msg, sizeof msg, "launch %.*s: no Metal device (gpu kernels need the GPU)",
             (int)(semi ? semi - sig : (long)strlen(sig)), sig);
    rt_error(msg);
}

int64_t rt_t_gpu_fused(void) { return 0; }  // the CPU runs the fused pass
