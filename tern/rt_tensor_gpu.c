// Tensor-typed entry points of the fused GPU primitives (docs/gpu_training.md), for the integer trainer
// written with tensors (examples/int_tensor.tern, examples/train_int_tensor.tern; tern/tgpu.py is the
// interpreter's version). Each takes the trainer's tensors (narrow dtypes) and, where the GPU is
// measured to win (TERN_DEVICE=gpu always; auto from the builtins' break-even sizes), runs the same
// Metal kernels as the builtin trainer's fused builtins (tern/rt_metal.m host functions; the kernels in
// tern/metal/ are unchanged) and returns the result in the trainer's dtypes. Otherwise (TERN_DEVICE=cpu
// or unset, auto below the break-even size, no Metal, TERN_METAL_FUSE=0 for the fused BitLinear ones,
// shapes the kernels don't take, an input a kernel flags as out of its range) it returns "not done":
// the result's first tensor has 0 rows, and the caller computes the same integers with tensor ops.
// Every result is bit-identical to those tensor ops (the kernels compute the spec's integers).
//
// The kernels read int64 operands, so narrow inputs are widened once per call (an int64 dense tensor is
// passed in place), and the int64 outputs are narrowed (saturating, as cast). Tensor
// data lives in the collector's heap, which the Metal runtime maps once (rt_metal.m heap windows), so
// no buffer is copied for the GPU. A new GPU primitive gets an entry here the same way: route, check
// the ranges the kernel needs, widen, call, narrow; return a 0-row tensor when not done.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);

// Layouts shared with tern/rt.c, tern/rt_int_train.c, tern/rt_tensor.c (field order: tern/compiler.py RECORDS)
typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;
typedef struct { trits_t *w; int64_t scale, shift, bits; } ibitlinear_t;
#define TMAX 6
typedef struct {
    int64_t dtype, rank, size;
    char *data;
    void *buf;
    int64_t shape[TMAX], stride[TMAX];
} tensor_t;
enum { D_TRIT, D_I8, D_I16, D_I32, D_I64 };

tensor_t *rt_t_new(int64_t dtype, int64_t rank, const int64_t *shape);  // tern/rt_tensor.c
tensor_t *rt_t_cast(const tensor_t *a, int64_t d);
void rt_kernel_par(int64_t n, int64_t work, void *ctx, void (*fn)(void *ctx, int64_t i));  // tern/rt.c

// tern/rt_metal.m: routing and the host functions of the kernels
int rt_gpu_route(int64_t work, int64_t min_work);
int rt_fuse_enabled(void);
typedef struct { const int64_t *a; int64_t scale, shift, lo, hi; } rescale_t;  // rt_metal.m rt_mma_rescale
int rt_tmm_gpu(const trits_t *w, const int64_t *x, int64_t T, int trans, int lo, int64_t *y, const void *rs);
int rt_bl_res_gpu(const trits_t *w, const int64_t *x, int64_t T, const void *rs, const int64_t *res, int64_t *y);
int rt_bl_glu_gpu(const trits_t *wg, const trits_t *wu, const int64_t *x, int64_t T, const void *rsg, const void *rsu,
                  const int64_t *tab, int64_t shift, int64_t *gate, int64_t *up, int64_t *g);
int rt_bl_bwd_gpu(const trits_t *w, const int64_t *dy, const int64_t *ha, const int64_t *hq, int64_t T, int64_t ws,
                  uint32_t key_dx, uint32_t key_dw, const int64_t *prev, int64_t *dx, int64_t *dW, int64_t *nsat);
int rt_iattn_gpu(const int64_t *Q, const int64_t *K, const int64_t *V, const int64_t *dO, int64_t B, int64_t T,
                 int64_t D, int64_t H, int64_t isq, int64_t *out, int64_t *mx, int64_t *sum, int64_t *dK,
                 int64_t *dV, int64_t *nsat);
int rt_ihead_gpu(const int64_t *Q, const int8_t *E, const int64_t *Es, const int64_t *a, int64_t N, int64_t V,
                 int64_t D, int64_t *logits, const int64_t *tg, int64_t *loss, int64_t *lmx, int64_t *lsum,
                 int64_t *dl);
typedef struct {  // must match tern/rt_metal.m rt_gemm_job
    int kind;
    const int64_t *A;
    const void *B;
    const int64_t *S;
    int64_t *C;
    int64_t a_n, b_n, c_n, s_n, M, N, K, sam, sak, sbk, sbn, ldc;
} gemm_job;
int rt_gemm_gpu(const gemm_job *jobs, int n);
int rt_head_bwd_gpu(const gemm_job *jobs, int n);

// TERN_DEVICE=auto break-even work (multiply-adds), as the builtins' (docs/gpu_training.md)
#define GPU_MIN_BL ((int64_t)1 << 27)        // BitLinear forward (rt_int_train.c), + residual / SwiGLU epilogues
#define GPU_MIN_BWD ((int64_t)1 << 24)       // fused BitLinear backward (rt_int_bwd.c)
#define GPU_MIN_ATT ((int64_t)1 << 22)       // attention forward, causal q.k multiply-adds (rt_int_train.c)
#define GPU_MIN_ATT_BWD ((int64_t)1 << 20)   // attention backward (rt_int_bwd.c)
#define GPU_MIN_HEAD_LOSS ((int64_t)1 << 26) // tied head + loss (rt_int_train.c)
#define GPU_MIN_HEAD_BWD ((int64_t)1 << 26)  // head backward (rt_int_bwd.c)
#define C_MAX ((int64_t)1 << 44)             // the BitLinear rescale's multiplier bound (rt_int_train.c)

// ---------------------------------------------------------------- helpers

// GPU batches (gpu_batch_begin / gpu_batch_end, a runtime that may not be linked yet): the host functions
// below must not be queued into an open batch, so every entry finishes it first (no-op without a batch)
__attribute__((weak)) void rt_batch_sync(void) {}  // (the batch runtime's definition replaces this one)

// rt_gpu_route, and TERN_TGPU_SKIP=k (tests): every k-th call the GPU would take is "not done", so the
// callers' tensor-op fallbacks run in the middle of a GPU run. Every entry calls it before a host function.
static int route(int64_t work, int64_t min_work) {
    rt_batch_sync();
    static int64_t skip = -1, n = 0;
    if (skip < 0) {
        const char *s = getenv("TERN_TGPU_SKIP");
        skip = s ? atoll(s) : 0;
        if (skip < 0) skip = 0;
    }
    if (!rt_gpu_route(work, min_work)) return 0;
    return !(skip && ++n % skip == 0);
}

static int dense(const tensor_t *t) {
    int64_t s = 1;
    for (int64_t i = t->rank - 1; i >= 0; i--) {
        if (t->shape[i] != 1 && t->stride[i] != s) return 0;
        s *= t->shape[i];
    }
    return 1;
}

// Dtype conversions of dense data around the kernels: plain loops the compiler vectorizes, split over
// threads only for large tensors (the generic rt_t_cast costs a thread dispatch per small tensor)
#define CONV_PART 262144
typedef struct { const char *src; char *dst; int64_t n, from, to; } conv_t;

static void conv_item(void *ctx, int64_t it) {
    const conv_t *c = ctx;
    int64_t lo = it * CONV_PART, hi = lo + CONV_PART < c->n ? lo + CONV_PART : c->n;
    if (c->to == D_I64) {  // widen
        int64_t *o = (int64_t *)c->dst;
        switch (c->from) {
            case D_TRIT: case D_I8: for (int64_t i = lo; i < hi; i++) o[i] = ((const int8_t *)c->src)[i]; break;
            case D_I16: for (int64_t i = lo; i < hi; i++) o[i] = ((const int16_t *)c->src)[i]; break;
            default: for (int64_t i = lo; i < hi; i++) o[i] = ((const int32_t *)c->src)[i]; break;
        }
        return;
    }
    const int64_t *s = (const int64_t *)c->src;  // narrow, saturating (as rt_t_cast)
    if (c->to == D_I16)
        for (int64_t i = lo; i < hi; i++) {
            int64_t v = s[i] < -32768 ? -32768 : s[i] > 32767 ? 32767 : s[i];
            ((int16_t *)c->dst)[i] = (int16_t)v;
        }
    else
        for (int64_t i = lo; i < hi; i++) {
            int64_t v = s[i] < INT32_MIN ? INT32_MIN : s[i] > INT32_MAX ? INT32_MAX : s[i];
            ((int32_t *)c->dst)[i] = (int32_t)v;
        }
}

static void convert(const void *src, void *dst, int64_t n, int64_t from, int64_t to) {
    conv_t c = {src, dst, n, from, to};
    rt_kernel_par((n + CONV_PART - 1) / CONV_PART, n, &c, conv_item);
}

// the elements of t as dense int64 (in place when they already are)
static const int64_t *i64(const tensor_t *t) {
    if (t->dtype == D_I64 && dense(t)) return (const int64_t *)t->data;
    if (!dense(t) || t->dtype > D_I64) return (const int64_t *)rt_t_cast(t, D_I64)->data;
    tensor_t *o = rt_t_new(D_I64, t->rank, t->shape);
    convert(t->data, o->data, t->size, t->dtype, D_I64);
    return (const int64_t *)o->data;
}

// a dense int64 result narrowed to d (int16 / int32), saturating
static tensor_t *narrow(const tensor_t *t, int64_t d) {
    tensor_t *o = rt_t_new(d, t->rank, t->shape);
    convert(t->data, o->data, t->size, D_I64, d);
    return o;
}

static tensor_t *t1(int64_t d, int64_t n) {
    int64_t s[1] = {n};
    return rt_t_new(d, 1, s);
}
static tensor_t *t2(int64_t d, int64_t r, int64_t c) {
    int64_t s[2] = {r, c};
    return rt_t_new(d, 2, s);
}
static tensor_t *none2(int64_t d) { return t2(d, 0, 0); }  // "not done"
static int64_t *data(tensor_t *t) { return (int64_t *)t->data; }

static int all_in(const int64_t *v, int64_t n, int64_t lo, int64_t hi) {
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++) bad |= (v[i] < lo) | (v[i] > hi);
    return !bad;
}

static inline uint32_t lowbias32(uint32_t x) {  // as tern/rt_tensor.c, tern/rt_int_bwd.c
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
static uint32_t prng_key(int64_t seed, int64_t ctr) {
    uint64_t s = (uint64_t)seed;
    return lowbias32((uint32_t)s ^ lowbias32((uint32_t)ctr)) ^ (uint32_t)(s >> 32);
}

static int64_t isqrt64(int64_t a) {  // floor(sqrt(a)) (as tern/rt_int_train.c)
    if (a <= 0) return 0;
    int64_t b = 0;
    for (uint64_t u = (uint64_t)a; u; u >>= 1) b++;
    int64_t x = 1LL << ((b + 1) / 2);
    for (;;) {
        int64_t y = (x + a / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

// the BitLinear forward's operands: N rows of q (int8, N x cols), units a (N); the rescale multipliers
// scale a[t] in [0, 2^44) (the builtin's bl_check). Returns N, or -1 when the kernels can't take them.
static int64_t bl_rows(const ibitlinear_t *L, const tensor_t *q, const tensor_t *a, const int64_t **av) {
    const trits_t *w = L->w;
    int64_t N = q->shape[0];
    if (N <= 0 || q->shape[1] != w->cols || a->shape[0] != N || !w->blocks || !w->groups || w->rows <= 0) return -1;
    const int64_t *A = i64(a);
    for (int64_t t = 0; t < N; t++) {
        int64_t c = L->scale * A[t];
        if (A[t] < 0 || L->scale < 0 || c < 0 || c >= C_MAX || (A[t] && c / A[t] != L->scale)) return -1;
    }
    *av = A;
    return N;
}

static rescale_t rescale_of(const ibitlinear_t *L, const int64_t *a) {
    int64_t hi = (1LL << (L->bits - 1)) - 1;
    return (rescale_t){a, L->scale, L->shift, -hi - 1, hi};
}

// ---------------------------------------------------------------- BitLinear forward

// tgpu_bitlinear(L, q, a) -> int16 (N, rows): the rescaled BitLinear forward of a 16-bit-output
// BitLinear: sat16(rshr(acc (scale a_t), shift)), acc = q W^T (as ibitlinear_seq)
tensor_t *rt_tgpu_bitlinear(const ibitlinear_t *L, const tensor_t *q, const tensor_t *a) {
    const int64_t *A;
    int64_t N = bl_rows(L, q, a, &A);
    if (N < 0 || L->bits != 16 || !route(N * L->w->rows * L->w->cols, GPU_MIN_BL)) return none2(D_I16);
    tensor_t *y = t2(D_I64, N, L->w->rows);
    rescale_t rs = rescale_of(L, A);
    if (rt_tmm_gpu(L->w, i64(q), N, 0, -127, data(y), &rs) != 0) return none2(D_I16);
    return narrow(y, D_I16);
}

// tgpu_bitlinear_res(L, q, a, x) -> int32: sat32(x + the rescaled BitLinear forward), the residual add in
// the product's epilogue (ibitlinear_res)
tensor_t *rt_tgpu_bitlinear_res(const ibitlinear_t *L, const tensor_t *q, const tensor_t *a, const tensor_t *x) {
    const int64_t *A;
    int64_t N = bl_rows(L, q, a, &A);
    if (N < 0 || L->bits != 32 || x->shape[0] != N || x->shape[1] != L->w->rows || !rt_fuse_enabled() ||
        !route(N * L->w->rows * L->w->cols, GPU_MIN_BL))
        return none2(D_I32);
    tensor_t *y = t2(D_I64, N, L->w->rows);
    rescale_t rs = rescale_of(L, A);
    if (rt_bl_res_gpu(L->w, i64(q), N, &rs, i64(x), data(y)) != 0) return none2(D_I32);
    return narrow(y, D_I32);
}

typedef struct { tensor_t *gate, *up, *g; } tglu_t;

// tgpu_bitlinear_glu(Lg, Lu, q, a, table, shift) -> {gate, up: int16, g: int32 = sat32(rshr(table[gate +
// 32768] up, shift))} (ibitlinear_glu: both products and the SwiGLU product in one command buffer)
tglu_t *rt_tgpu_bitlinear_glu(const ibitlinear_t *Lg, const ibitlinear_t *Lu, const tensor_t *q, const tensor_t *a,
                              const tensor_t *table, int64_t shift) {
    tglu_t *r = rt_alloc(sizeof *r);
    const int64_t *A;
    int64_t N = bl_rows(Lg, q, a, &A);
    const trits_t *wg = Lg->w, *wu = Lu->w;
    if (N < 0 || bl_rows(Lu, q, a, &A) != N || Lg->bits != 16 || Lu->bits != 16 || wu->rows != wg->rows ||
        table->rank != 1 || table->shape[0] != 65536 || shift < 0 || shift > 62 || !rt_fuse_enabled() ||
        !route(N * wg->rows * wg->cols, GPU_MIN_BL)) {
        r->gate = r->up = none2(D_I16);
        r->g = none2(D_I32);
        return r;
    }
    tensor_t *gate = t2(D_I64, N, wg->rows), *up = t2(D_I64, N, wg->rows), *g = t2(D_I64, N, wg->rows);
    rescale_t rg = rescale_of(Lg, A), ru = rescale_of(Lu, A);
    if (rt_bl_glu_gpu(wg, wu, i64(q), N, &rg, &ru, i64(table), shift, data(gate), data(up), data(g)) != 0) {
        r->gate = r->up = none2(D_I16);
        r->g = none2(D_I32);
        return r;
    }
    r->gate = narrow(gate, D_I16);
    r->up = narrow(up, D_I16);
    r->g = narrow(g, D_I32);
    return r;
}

// ---------------------------------------------------------------- BitLinear backward

typedef struct { tensor_t *dx; ints_t *dw; int64_t sat; } tlinb_t;

// tgpu_bitlinear_bwd(L, dy, q, a, seed, ctr, dw, prev) -> {dx: int64 (N, in), dw: ints (out x in), sat}
// (ibitlinear_bwd): (qe, m) = qerr8(dy, seed, ctr + 1); dx = err_rescale(qe W, m, scale) [+ prev, saturating,
// when prev has rows]; with dw != 0 the int8 weight gradient of qerr8w(dy, a, seed, ctr) and q (else empty);
// sat: the saturations of the rescale and the sum. The quantizers' PRNG draws are the CPU's. dx (saturated
// to int32's range) and prev stay int64, so the dx of BitLinears on one input are summed without
// conversions; q (int8 values) is passed int64 too, widened once per norm by the caller.
tlinb_t *rt_tgpu_bitlinear_bwd(const ibitlinear_t *L, const tensor_t *dy, const tensor_t *q, const tensor_t *a,
                               int64_t seed, int64_t ctr, int64_t dw, const tensor_t *prev) {
    tlinb_t *r = rt_alloc(sizeof *r);
    const trits_t *w = L->w;
    int64_t T = dy->shape[0], out = w->rows, in = w->cols;
    r->dw = rt_alloc_atomic(sizeof(ints_t) + 8);
    r->dw->len = 0;
    r->dw->v = (int64_t *)(r->dw + 1);
    int ok = T > 0 && out > 0 && in > 0 && dy->shape[1] == out && a->shape[0] == T && L->scale >= 0 &&
             L->scale < (1LL << 24) && (prev->shape[0] == 0 || (prev->shape[0] == T && prev->shape[1] == in)) &&
             (!dw || (q->shape[0] == T && q->shape[1] == in)) && rt_fuse_enabled() &&
             route(T * out * in, GPU_MIN_BWD);
    const int64_t *A = ok ? i64(a) : NULL;
    if (ok && dw) ok = all_in(A, T, 0, ((int64_t)1 << 31) - 1);
    if (!ok) {
        r->dx = none2(D_I64);
        return r;
    }
    tensor_t *dx = t2(D_I64, T, in);
    ints_t *dW = NULL;
    if (dw) {
        dW = rt_alloc_atomic(sizeof(ints_t) + sizeof(int64_t) * (size_t)(out * in));
        dW->len = out * in;
        dW->v = (int64_t *)(dW + 1);
    }
    int64_t ns = 0;
    int f = rt_bl_bwd_gpu(w, i64(dy), A, dw ? i64(q) : A, T, L->scale, prng_key(seed, ctr + 1), prng_key(seed, ctr),
                          prev->shape[0] ? i64(prev) : NULL, data(dx), dW ? dW->v : NULL, &ns);
    if (f != 0) {
        r->dx = none2(D_I64);
        return r;
    }
    r->dx = dx;
    if (dW) r->dw = dW;
    r->sat = ns;
    return r;
}

// ---------------------------------------------------------------- causal attention

typedef struct { tensor_t *out, *mx, *sum; } tattn_t;

// rows (N, D) of N / T sequences, H heads; the causal q.k multiply-adds
static int64_t att_work(const tensor_t *q, int64_t T, int64_t H) {
    int64_t N = q->shape[0], D = q->shape[1];
    if (N <= 0 || D <= 0 || T <= 0 || H <= 0 || D % H || N % T) return -1;
    return N * H * (T + 1) / 2 * (D / H);
}

// tgpu_attend(q, k, v, T, H) -> {out: int32 (N, D), mx: int32 (N, H), sum: int64 (N, H)} (iattend_seq: the
// fused tiled kernel; q, k after RoPE, int16 Q11)
tattn_t *rt_tgpu_attend(const tensor_t *q, const tensor_t *k, const tensor_t *v, int64_t T, int64_t H) {
    tattn_t *r = rt_alloc(sizeof *r);
    int64_t work = att_work(q, T, H), N = q->shape[0], D = q->shape[1];
    if (work < 0 || k->shape[0] != N || k->shape[1] != D || v->shape[0] != N || v->shape[1] != D ||
        !route(work, GPU_MIN_ATT)) {
        r->out = r->mx = none2(D_I32);
        r->sum = none2(D_I64);
        return r;
    }
    tensor_t *out = t2(D_I64, N, D), *mx = t2(D_I64, N, H), *sum = t2(D_I64, N, H);
    if (rt_iattn_gpu(i64(q), i64(k), i64(v), NULL, N / T, T, D, H, isqrt64(((int64_t)1 << 30) / (D / H)), data(out),
                     data(mx), data(sum), NULL, NULL, NULL) <= 0) {
        r->out = r->mx = none2(D_I32);
        r->sum = none2(D_I64);
        return r;
    }
    r->out = narrow(out, D_I32);
    r->mx = narrow(mx, D_I32);
    r->sum = sum;
    return r;
}

typedef struct { tensor_t *dq, *dk, *dv; int64_t sat; } tattnb_t;

// tgpu_attn_bwd(q, k, v, dO, T, H) -> {dq, dk, dv: int32 (N, D), sat} (iattn_bwd: probabilities recomputed)
tattnb_t *rt_tgpu_attn_bwd(const tensor_t *q, const tensor_t *k, const tensor_t *v, const tensor_t *dO, int64_t T,
                           int64_t H) {
    tattnb_t *r = rt_alloc(sizeof *r);
    int64_t work = att_work(q, T, H), N = q->shape[0], D = q->shape[1];
    if (work < 0 || k->shape[0] != N || k->shape[1] != D || v->shape[0] != N || v->shape[1] != D ||
        dO->shape[0] != N || dO->shape[1] != D || !route(work, GPU_MIN_ATT_BWD)) {
        r->dq = r->dk = r->dv = none2(D_I32);
        return r;
    }
    tensor_t *dq = t2(D_I64, N, D), *dk = t2(D_I64, N, D), *dv = t2(D_I64, N, D);
    int64_t ns = 0;
    if (rt_iattn_gpu(i64(q), i64(k), i64(v), i64(dO), N / T, T, D, H, isqrt64(((int64_t)1 << 30) / (D / H)), data(dq),
                     NULL, NULL, data(dk), data(dv), &ns) <= 0) {
        r->dq = r->dk = r->dv = none2(D_I32);
        return r;
    }
    r->dq = narrow(dq, D_I32);
    r->dk = narrow(dk, D_I32);
    r->dv = narrow(dv, D_I32);
    r->sat = ns;
    return r;
}

// ---------------------------------------------------------------- tied head

typedef struct { tensor_t *loss, *lmx, *lsum, *dlogits; } tloss_t;

// tgpu_head_loss(E, ES, q, a, tgt) -> {loss, lmx, lsum: int64 (N), dlogits: int64 (N, V) Q24} (ihead_loss: the
// int8 head and the cross-entropy in one command buffer; the logits never leave the GPU)
tloss_t *rt_tgpu_head_loss(const tensor_t *E, const tensor_t *ES, const tensor_t *q, const tensor_t *a,
                           const tensor_t *tgt) {
    tloss_t *r = rt_alloc(sizeof *r);
    int64_t N = q->shape[0], V = E->shape[0], D = E->shape[1];
    int ok = N > 0 && V > 0 && D > 0 && D < (1 << 17) && q->shape[1] == D && ES->shape[0] == V && a->shape[0] == N &&
             tgt->shape[0] == N && route(N * V * D, GPU_MIN_HEAD_LOSS);
    const int64_t *tg = ok ? i64(tgt) : NULL;
    if (ok) ok = all_in(tg, N, 0, V - 1);
    if (!ok) {
        r->loss = r->lmx = r->lsum = t1(D_I64, 0);
        r->dlogits = none2(D_I64);
        return r;
    }
    const tensor_t *E8 = E->dtype == D_I8 && dense(E) ? E : rt_t_cast(E, D_I8);
    tensor_t *loss = t1(D_I64, N), *lmx = t1(D_I64, N), *lsum = t1(D_I64, N), *dl = t2(D_I64, N, V);
    if (!rt_ihead_gpu(i64(q), (const int8_t *)E8->data, i64(ES), i64(a), N, V, D, NULL, tg, data(loss), data(lmx),
                      data(lsum), data(dl))) {
        r->loss = r->lmx = r->lsum = t1(D_I64, 0);
        r->dlogits = none2(D_I64);
        return r;
    }
    r->loss = loss, r->lmx = lmx, r->lsum = lsum, r->dlogits = dl;
    return r;
}

typedef struct { tensor_t *dh, *de; int64_t sat; } theadb_t;

// tgpu_head_bwd(E, ES, q, a, dl) -> {dh: int32 (N, D) = satc(rshr(rshr(dl ES, 16) E, 16)), de: int64 (V, D) =
// rshr(rshr(dl^T a, 16) q, 8), sat} (ihead_bwd: both products in one command buffer)
theadb_t *rt_tgpu_head_bwd(const tensor_t *E, const tensor_t *ES, const tensor_t *q, const tensor_t *a,
                           const tensor_t *dl) {
    theadb_t *r = rt_alloc(sizeof *r);
    int64_t T = q->shape[0], V = E->shape[0], D = E->shape[1];
    int ok = T > 0 && V > 0 && D > 0 && q->shape[1] == D && ES->shape[0] == V && a->shape[0] == T &&
             dl->shape[0] == T && dl->shape[1] == V && route(T * V * D, GPU_MIN_HEAD_BWD);
    const int64_t *A = ok ? i64(a) : NULL, *Q = ok ? i64(q) : NULL;
    if (ok) ok = all_in(A, T, 0, ((int64_t)1 << 24) - 1) && all_in(Q, T * D, -127, 127);
    if (!ok) {
        r->dh = none2(D_I32);
        r->de = none2(D_I64);
        return r;
    }
    const tensor_t *E8 = E->dtype == D_I8 && dense(E) ? E : rt_t_cast(E, D_I8);
    const int64_t *L = i64(dl);
    tensor_t *dh = t2(D_I64, T, D), *de = t2(D_I64, V, D);
    gemm_job jobs[2] = {
        {2, L, E8->data, i64(ES), data(dh), T * V, V * D, T * D, V, T, D, V, V, 1, D, 1, D},
        {3, L, Q, A, data(de), T * V, T * D, V * D, T, V, D, T, 1, V, D, 1, D},
    };
    int f = rt_head_bwd_gpu(jobs, 2);  // int32 multiply-adds, exact for terms below 2^37
    if (f < 0 || (f & 2)) {            // no GPU, or a dlogit outside int32
        r->dh = none2(D_I32);
        r->de = none2(D_I64);
        return r;
    }
    if (f & 1) rt_gemm_gpu(jobs, 2);  // wider terms: the int64 kernels
    int64_t ns = 0, *h = data(dh), *e = data(de);
    for (int64_t i = 0; i < T * D; i++) {
        int64_t v = (h[i] + (1LL << 15)) >> 16;  // rshr(., 16), then satc
        if (v > INT32_MAX) v = INT32_MAX, ns++;
        else if (v < -INT32_MAX) v = -INT32_MAX, ns++;
        h[i] = v;
    }
    for (int64_t i = 0; i < V * D; i++) e[i] = (e[i] + (1LL << 7)) >> 8;
    r->dh = narrow(dh, D_I32);
    r->de = de;
    r->sat = ns;
    return r;
}
