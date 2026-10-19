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
//
// GPU batches (gpu_batch_begin() .. gpu_batch_end(), tern/rt_gpu_batch.m, docs/gpu_training.md "Batches"):
// inside one, every entry queues its kernels like the builtin it mirrors and returns at once (sizes are
// not routed: a batch always uses the GPU); the results' elements are written when the batch runs, and
// every tensor op that reads elements finishes the batch first (tern/rt_tensor.c). The kernels read and
// write int64, so a narrow result (int8 / int16 / int32) is "pending": it carries the int64 result, which
// the entries here read, and a tensor op that reads its elements narrows them on the CPU first (so the
// training tape, read only by later kernels, is never narrowed or widened). The norms, RoPE, the SwiGLU
// backward, saturating adds, idot and int32 narrowing (tern/metal/iops.metal) are entry points only inside
// a batch ("not done" outside).
// Shapes the kernels don't take are "not done" (the batch is finished first, so the caller's tensor ops
// read final data); values a queued kernel flags (a rescale multiplier scale * a >= 2^44, head units
// >= 2^24, ...: none occur in the trainer's formats in practice) are a runtime error at the batch's end
// instead (TERN_GPU_BATCH=0 makes the trainer compute them with tensor ops). Saturations counted by
// queued kernels go to isat_count()'s counter instead of the result's `sat`.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rt_batch.h"

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);

// Layouts shared with tern/rt.c, tern/rt_int.c, tern/rt_tensor.c (field order: tern/compiler.py RECORDS)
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
void rt_gemm_gpu_guarded(const gemm_job *jobs, int n);  // in a batch: the int64 kernels if the split flags bit 0

// TERN_DEVICE=auto break-even work (multiply-adds), as the builtins' (docs/gpu_training.md)
#define GPU_MIN_BL ((int64_t)1 << 27)        // BitLinear forward, + residual / SwiGLU epilogues
#define GPU_MIN_BWD ((int64_t)1 << 24)       // fused BitLinear backward
#define GPU_MIN_ATT ((int64_t)1 << 22)       // attention forward, causal q.k multiply-adds
#define GPU_MIN_ATT_BWD ((int64_t)1 << 20)   // attention backward
#define ATT_HDMAX 128                        // the attention kernels' largest head dim (rt_metal.m ATTN_HDMAX)
#define GPU_MIN_HEAD_LOSS ((int64_t)1 << 26) // tied head + loss
#define GPU_MIN_HEAD_BWD ((int64_t)1 << 26)  // head backward
#define C_MAX ((int64_t)1 << 44)             // the BitLinear rescale's multiplier bound (tern/intref.py)
#define ACC_MAX ((int64_t)1 << 19)           // and its accumulator bound: |q W| < 2^19

// ---------------------------------------------------------------- helpers

// TERN_TGPU_SKIP=k (tests): every k-th call the GPU would take is "not done", so the callers' tensor-op
// fallbacks run in the middle of a GPU run (also in a batch, where it finishes the batch first)
static int skipped(void) {
    static int64_t skip = -1, n = 0;
    if (skip < 0) {
        const char *s = getenv("TERN_TGPU_SKIP");
        skip = s ? atoll(s) : 0;
        if (skip < 0) skip = 0;
    }
    return skip && ++n % skip == 0;
}

// Outside a batch: rt_gpu_route and TERN_TGPU_SKIP. An open batch that the call does not join is finished
// first (the host functions must not be queued without an op). Every entry calls it before a host function.
static int route(int64_t work, int64_t min_work) {
    rt_batch_sync();
    if (!rt_gpu_route(work, min_work)) return 0;
    return !skipped();
}

// In a batch: does the call join it? (TERN_TGPU_SKIP counts these calls too; a skipped one finishes the
// batch, so the caller's tensor ops read final data.)
static int queue_ok(void) {
    if (!rt_batch_on()) return 0;
    if (skipped()) {
        rt_batch_sync();
        return 0;
    }
    return 1;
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

void rt_t_ready(const tensor_t *t);  // tern/rt_tensor.c: pending narrow results (below)
void rt_t_set_pending(tensor_t *t, const int64_t *wide);
const int64_t *rt_t_pending(const tensor_t *t);

// the elements of t as dense int64: in place when they already are, the int64 values of a pending narrow
// result, else widened on the CPU. In a GPU batch the int64 data may be written by queued kernels (that
// precede the reader in the batch); elsewhere use i64.
static const int64_t *widen(const tensor_t *t) {
    if (t->dtype == D_I64 && dense(t)) return (const int64_t *)t->data;
    const int64_t *w = rt_t_pending(t);
    if (w) return w;
    rt_t_ready(t);  // (a view of part of a pending result)
    if (!dense(t) || t->dtype > D_I64) return (const int64_t *)rt_t_cast(t, D_I64)->data;
    tensor_t *o = rt_t_new(D_I64, t->rank, t->shape);
    convert(t->data, o->data, t->size, t->dtype, D_I64);
    return (const int64_t *)o->data;
}
// ... for the CPU or a host function outside a batch (an open batch is finished first)
static const int64_t *i64(const tensor_t *t) {
    rt_batch_sync();
    return widen(t);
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

static inline uint32_t lowbias32(uint32_t x) {  // as tern/rt_tensor.c, tern/intref_bwd.py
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

static int64_t isqrt64(int64_t a) {  // floor(sqrt(a)) (as tern/intref.py isqrt)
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

// ---------------------------------------------------------------- GPU batches: results

// a batch input as dense int64 (widen: int64 data and pending results are read by the GPU in batch order)
static const int64_t *bin(const tensor_t *t) { return widen(t); }

// a queued int64 result (bits: the signed bits its op guarantees, 0 unknown)
static tensor_t *bout(tensor_t *t, int bits) {
    rt_batch_out_n(t->data, bits, 8 * t->size);
    return t;
}

tensor_t *rt_t_new_on(int64_t dtype, int64_t rank, const int64_t *shape, void *data);  // tern/rt_tensor.c

// A narrow result (dtype d) of the int64 result w: "pending" (tern/rt_tensor.c), its elements written from
// w's on the CPU by the first tensor op that reads them; the entries here read w instead. In the trainer
// almost all of these are only read by later GPU kernels, so they are never narrowed. w is private to the
// result (no other tensor is made on it), so the narrow values take its buffer when they are written: no
// second allocation.
static tensor_t *bnarrow(const tensor_t *w, int64_t d, int bits) {
    (void)bits;
    tensor_t *o = rt_t_new_on(d, w->rank, w->shape, w->data);
    rt_t_set_pending(o, (const int64_t *)w->data);
    return o;
}
// ... of an int64 tensor w that is a result too (own storage for the narrow values)
static tensor_t *bnarrow_copy(const tensor_t *w, int64_t d) {
    tensor_t *o = rt_t_new(d, w->rank, w->shape);
    rt_t_set_pending(o, (const int64_t *)w->data);
    return o;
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

#define MSG_MULT "tgpu_bitlinear: rescale multiplier scale * a beyond the GPU kernel's 2^44 (TERN_GPU_BATCH=0 computes it)"
#define MSG_INT8 "tgpu_bitlinear: activations must be int8"
#define MSG_ACC "tgpu_bitlinear: accumulator beyond 2^19"

// In a batch: the BitLinear operands' shapes the queued kernels take (as bl_rows; the multipliers are
// checked by a queued kernel, the accumulator bound 127 cols < 2^19 here); N, or -1
static int64_t bl_rows_queued(const ibitlinear_t *L, const tensor_t *q, const tensor_t *a) {
    const trits_t *w = L->w;
    int64_t N = q->shape[0];
    if (N <= 0 || q->rank != 2 || q->shape[1] != w->cols || a->shape[0] != N || !w->blocks || !w->groups ||
        w->rows <= 0 || 127 * w->cols >= ACC_MAX || L->scale < 0 || L->scale >= ((int64_t)1 << 24) ||
        N * w->cols >= BATCH_MAX_N || N * w->rows >= BATCH_MAX_N)
        return -1;
    return N;
}

// open a BitLinear forward op: the multipliers' check of each BitLinear (flag 4), then the product's flags
static void bl_op(const ibitlinear_t *L1, const ibitlinear_t *L2, const int64_t *A, int64_t N) {
    rt_batch_op(4, MSG_MULT, 1, MSG_INT8, 2, MSG_ACC, 0, NULL);
    rt_bq_check(A, N, L1->scale, 0, C_MAX - 1, 4);
    if (L2) rt_bq_check(A, N, L2->scale, 0, C_MAX - 1, 4);
}

// ---------------------------------------------------------------- BitLinear forward

// tgpu_bitlinear(L, q, a) -> int16 (N, rows): the rescaled BitLinear forward of a 16-bit-output
// BitLinear: sat16(rshr(acc (scale a_t), shift)), acc = q W^T (tern/intref.py bitlinear)
tensor_t *rt_tgpu_bitlinear(const ibitlinear_t *L, const tensor_t *q, const tensor_t *a) {
    if (queue_ok()) {
        int64_t N = bl_rows_queued(L, q, a);
        if (N > 0 && L->bits == 16) {
            const int64_t *A = bin(a), *Q = bin(q);
            bl_op(L, NULL, A, N);
            tensor_t *y = t2(D_I64, N, L->w->rows);
            rescale_t rs = rescale_of(L, A);
            if (rt_tmm_gpu(L->w, Q, N, 0, -127, data(y), &rs) >= 0) return bnarrow(bout(y, 16), D_I16, 16);
        }
    }
    const int64_t *A;
    int64_t N = bl_rows(L, q, a, &A);
    if (N < 0 || L->bits != 16 || !route(N * L->w->rows * L->w->cols, GPU_MIN_BL)) return none2(D_I16);
    tensor_t *y = t2(D_I64, N, L->w->rows);
    rescale_t rs = rescale_of(L, A);
    if (rt_tmm_gpu(L->w, i64(q), N, 0, -127, data(y), &rs) != 0) return none2(D_I16);
    return narrow(y, D_I16);
}

// tgpu_bitlinear_res(L, q, a, x) -> int32: sat32(x + the rescaled BitLinear forward), the residual add in
// the product's epilogue
tensor_t *rt_tgpu_bitlinear_res(const ibitlinear_t *L, const tensor_t *q, const tensor_t *a, const tensor_t *x) {
    if (queue_ok()) {
        int64_t N = bl_rows_queued(L, q, a);
        if (N > 0 && L->bits == 32 && x->rank == 2 && x->shape[0] == N && x->shape[1] == L->w->rows &&
            rt_fuse_enabled()) {
            const int64_t *A = bin(a), *Q = bin(q), *X = bin(x);
            bl_op(L, NULL, A, N);
            tensor_t *y = t2(D_I64, N, L->w->rows);
            rescale_t rs = rescale_of(L, A);
            if (rt_bl_res_gpu(L->w, Q, N, &rs, X, data(y)) >= 0) return bnarrow(bout(y, 32), D_I32, 32);
        }
    }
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
// 32768] up, shift))} (both products and the SwiGLU product in one command buffer)
tglu_t *rt_tgpu_bitlinear_glu(const ibitlinear_t *Lg, const ibitlinear_t *Lu, const tensor_t *q, const tensor_t *a,
                              const tensor_t *table, int64_t shift) {
    tglu_t *r = rt_alloc(sizeof *r);
    if (queue_ok()) {
        int64_t N = bl_rows_queued(Lg, q, a);
        if (N > 0 && bl_rows_queued(Lu, q, a) == N && Lg->bits == 16 && Lu->bits == 16 &&
            Lu->w->rows == Lg->w->rows && table->rank == 1 && table->shape[0] == 65536 && shift >= 0 && shift <= 62 &&
            rt_fuse_enabled()) {
            const int64_t *A = bin(a), *Q = bin(q), *TB = bin(table);
            bl_op(Lg, Lu, A, N);
            int64_t F = Lg->w->rows;
            tensor_t *gate = t2(D_I64, N, F), *up = t2(D_I64, N, F), *g = t2(D_I64, N, F);
            rescale_t rg = rescale_of(Lg, A), ru = rescale_of(Lu, A);
            if (rt_bl_glu_gpu(Lg->w, Lu->w, Q, N, &rg, &ru, TB, shift, data(gate), data(up), data(g)) >= 0) {
                r->gate = bnarrow(bout(gate, 16), D_I16, 16);
                r->up = bnarrow(bout(up, 16), D_I16, 16);
                r->g = bnarrow(bout(g, 32), D_I32, 32);
                return r;
            }
        }
    }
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
// (tern/intref_bwd.py bitlinear_bwd): (qe, m) = qerr8(dy, seed, ctr + 1); dx = err_rescale(qe W, m, scale) [+ prev, saturating,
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
    if (T > 0 && out > 0 && in > 0 && dy->rank == 2 && dy->shape[1] == out && a->shape[0] == T && L->scale >= 0 &&
        L->scale < (1LL << 24) && (prev->shape[0] == 0 || (prev->shape[0] == T && prev->shape[1] == in)) &&
        (!dw || (q->shape[0] == T && q->shape[1] == in)) && T * in < BATCH_MAX_N && T * out < BATCH_MAX_N &&
        rt_fuse_enabled() && queue_ok()) {
        // queued; flags in the order of the CPU composition: the errors' range, the rescale's accumulator, the
        // units of the weight-gradient errors, int8 inputs
        const int64_t *DY = bin(dy), *A = bin(a), *Q = dw ? bin(q) : A, *P = prev->shape[0] ? bin(prev) : NULL;
        rt_batch_op(4, "tgpu_bitlinear_bwd: errors must fit int32", 2, "tgpu_bitlinear_bwd: accumulator out of range", 8,
                    "tgpu_bitlinear_bwd: units out of range", 1, "tgpu_bitlinear_bwd: values must be int8");
        if (dw) rt_bq_check(A, T, 1, 0, (1LL << 31) - 1, 8);
        tensor_t *dx = t2(D_I64, T, in);
        ints_t *dW = NULL;
        if (dw) {
            dW = rt_alloc_atomic(sizeof(ints_t) + sizeof(int64_t) * (size_t)(out * in));
            dW->len = out * in;
            dW->v = (int64_t *)(dW + 1);
        }
        int64_t ns = 0;
        if (rt_bl_bwd_gpu(w, DY, A, Q, T, L->scale, prng_key(seed, ctr + 1), prng_key(seed, ctr), P, data(dx),
                          dW ? dW->v : NULL, &ns) >= 0) {
            r->dx = bout(dx, 32);
            if (dW) {
                rt_batch_out(dW->v, 0);
                r->dw = dW;
            }
            return r;
        }
    }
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

// tgpu_attend(q, k, v, T, H) -> {out: int32 (N, D), mx: int32 (N, H), sum: int64 (N, H)} (tern/intref_train.py attend: the
// fused tiled kernel; q, k after RoPE, int16 Q11)
tattn_t *rt_tgpu_attend(const tensor_t *q, const tensor_t *k, const tensor_t *v, int64_t T, int64_t H) {
    tattn_t *r = rt_alloc(sizeof *r);
    int64_t work = att_work(q, T, H), N = q->shape[0], D = q->shape[1];
    if (work >= 0 && k->shape[0] == N && k->shape[1] == D && v->shape[0] == N && v->shape[1] == D &&
        D / H <= ATT_HDMAX && N * D < BATCH_MAX_N && queue_ok()) {
        const int64_t *Q = bin(q), *K = bin(k), *V = bin(v);
        rt_batch_op(1, "tgpu_attend: q, k, v must be int16 (Q11)", 0, NULL, 0, NULL, 0, NULL);
        tensor_t *out = t2(D_I64, N, D), *mx = t2(D_I64, N, H), *sum = t2(D_I64, N, H);
        if (rt_iattn_gpu(Q, K, V, NULL, N / T, T, D, H, isqrt64(((int64_t)1 << 30) / (D / H)), data(out), data(mx),
                         data(sum), NULL, NULL, NULL) > 0) {
            r->out = bnarrow(bout(out, 32), D_I32, 32);
            r->mx = bnarrow(bout(mx, 32), D_I32, 32);
            r->sum = bout(sum, 0);
            return r;
        }
    }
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

// tgpu_attn_bwd(q, k, v, dO, T, H) -> {dq, dk, dv: int32 (N, D), sat} (tern/intref_bwd.py iattn_bwd: probabilities recomputed)
tattnb_t *rt_tgpu_attn_bwd(const tensor_t *q, const tensor_t *k, const tensor_t *v, const tensor_t *dO, int64_t T,
                           int64_t H) {
    tattnb_t *r = rt_alloc(sizeof *r);
    int64_t work = att_work(q, T, H), N = q->shape[0], D = q->shape[1];
    if (work >= 0 && k->shape[0] == N && k->shape[1] == D && v->shape[0] == N && v->shape[1] == D &&
        dO->shape[0] == N && dO->shape[1] == D && D / H <= ATT_HDMAX && N * D < BATCH_MAX_N && queue_ok()) {
        const int64_t *Q = bin(q), *K = bin(k), *V = bin(v), *DO = bin(dO);  // int16 / int32 by their dtypes
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        tensor_t *dq = t2(D_I64, N, D), *dk = t2(D_I64, N, D), *dv = t2(D_I64, N, D);
        int64_t ns = 0;
        if (rt_iattn_gpu(Q, K, V, DO, N / T, T, D, H, isqrt64(((int64_t)1 << 30) / (D / H)), data(dq), NULL, NULL,
                         data(dk), data(dv), &ns) > 0) {
            r->dq = bnarrow(bout(dq, 32), D_I32, 32);
            r->dk = bnarrow(bout(dk, 32), D_I32, 32);
            r->dv = bnarrow(bout(dv, 32), D_I32, 32);
            return r;
        }
    }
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

// tgpu_head_loss(E, ES, q, a, tgt) -> {loss, lmx, lsum: int64 (N), dlogits: int64 (N, V) Q24} (the
// int8 head and the cross-entropy in one command buffer; the logits never leave the GPU)
tloss_t *rt_tgpu_head_loss(const tensor_t *E, const tensor_t *ES, const tensor_t *q, const tensor_t *a,
                           const tensor_t *tgt) {
    tloss_t *r = rt_alloc(sizeof *r);
    int64_t N = q->shape[0], V = E->shape[0], D = E->shape[1];
    if (N > 0 && V > 0 && D > 0 && D < (1 << 17) && q->shape[1] == D && ES->shape[0] == V && a->shape[0] == N &&
        tgt->shape[0] == N && E->dtype == D_I8 && dense(E) && N * D < BATCH_MAX_N && queue_ok()) {
        const int64_t *tg = widen(tgt);  // the targets are checked here
        if (rt_batch_bound(tg) >= 0 || tg != (const int64_t *)tgt->data) {
            rt_batch_sync();
            tg = widen(tgt);
        }
        if (all_in(tg, N, 0, V - 1)) {
            const int64_t *Q = bin(q), *A = bin(a), *S = bin(ES);
            rt_batch_op(1, "tgpu_head_loss: activations must be int8", 0, NULL, 0, NULL, 0, NULL);
            if (rt_batch_bound(Q) != 8) rt_bq_check(Q, N * D, 1, -127, 127, 1);  // (a queued norm's q: int8)
            tensor_t *loss = t1(D_I64, N), *lmx = t1(D_I64, N), *lsum = t1(D_I64, N), *dl = t2(D_I64, N, V);
            if (rt_ihead_gpu(Q, (const int8_t *)E->data, S, A, N, V, D, NULL, tg, data(loss), data(lmx), data(lsum),
                             data(dl))) {
                r->loss = bout(loss, 0), r->lmx = bout(lmx, 0), r->lsum = bout(lsum, 0), r->dlogits = bout(dl, 26);
                return r;
            }
        }
    }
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
// rshr(rshr(dl^T a, 16) q, 8), sat} (tern/intref_bwd.py ihead_bwd: both products in one command buffer)
theadb_t *rt_tgpu_head_bwd(const tensor_t *E, const tensor_t *ES, const tensor_t *q, const tensor_t *a,
                           const tensor_t *dl) {
    theadb_t *r = rt_alloc(sizeof *r);
    int64_t T = q->shape[0], V = E->shape[0], D = E->shape[1];
#define HEAD_BWD_RANGE "tgpu_head_bwd: unit a must be in [0, 2^24) and dlogits int32"
    if (T > 0 && V > 0 && D > 0 && q->shape[1] == D && ES->shape[0] == V && a->shape[0] == T && dl->shape[0] == T &&
        dl->shape[1] == V && E->dtype == D_I8 && dense(E) && T * D < BATCH_MAX_N && V * D < BATCH_MAX_N &&
        queue_ok()) {
        // queued: a's check, the float-split products (dlogits' check; bit 0: a term too wide),
        // q's check, the int64 products if bit 0 is set, then the rescales and saturations
        const int64_t *A = bin(a), *Q = bin(q), *L = bin(dl), *S = bin(ES);
        tensor_t *dh = t2(D_I64, T, D), *de = t2(D_I64, V, D);
        gemm_job jobs[2] = {
            {2, L, E->data, S, data(dh), T * V, V * D, T * D, V, T, D, V, V, 1, D, 1, D},
            {3, L, Q, A, data(de), T * V, T * D, V * D, T, V, D, T, 1, V, D, 1, D},
        };
        rt_batch_op(8, HEAD_BWD_RANGE, 2, HEAD_BWD_RANGE, 16, "tgpu_head_bwd: activations must be int8", 0, NULL);
        rt_bq_check(A, T, 1, 0, (1LL << 24) - 1, 8);
        if (rt_head_bwd_gpu(jobs, 2) >= 0) {
            if (rt_batch_bound(Q) != 8) rt_bq_check(Q, T * D, 1, -127, 127, 16);
            rt_gemm_gpu_guarded(jobs, 2);
            rt_bq_ew(EW_SATC_RSHR, data(dh), NULL, NULL, 0, data(dh), NULL, T * D, 16, 0);
            rt_bq_ew(EW_RSHR, data(de), NULL, NULL, 0, data(de), NULL, V * D, 8, 0);
            r->dh = bnarrow(bout(dh, 32), D_I32, 32);
            r->de = bout(de, 0);
            return r;
        }
    }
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

// ---------------------------------------------------------------- the batch-only entries (tern/metal/iops.metal)
//
// Elementwise and per-row ops that the tensor trainer runs as tensor ops on the CPU; inside a GPU batch these
// queue the builtin trainer's iops.metal kernels (same integers), outside one they are "not done".

static int rows2(const tensor_t *t, int64_t N, int64_t n) { return t->rank == 2 && t->shape[0] == N && t->shape[1] == n; }

typedef struct { tensor_t *q, *a, *rms, *q64; } tnorm_t;

// tgpu_norm(x, g) -> {q: int8 (N, n), a, rms: int64 (N), q64: int64 (N, n)}: RMSNorm with gains g + absmax
// int8 quantization of each row of x (tern/intref_train.py inorm; q64 = q as int64 for the BitLinear kernels)
tnorm_t *rt_tgpu_norm(const tensor_t *x, const tensor_t *g) {
    tnorm_t *r = rt_alloc(sizeof *r);
    int64_t N = x->shape[0], n = x->rank == 2 ? x->shape[1] : 0;
    if (N > 0 && n > 0 && g->rank == 1 && g->shape[0] == n && N * n < BATCH_MAX_N && queue_ok()) {
        const int64_t *X = bin(x), *G = bin(g);
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        tensor_t *q = t2(D_I64, N, n), *a = t1(D_I64, N), *rms = t1(D_I64, N);
        rt_bq_norm(X, G, data(q), data(a), data(rms), N, n);
        r->q64 = bout(q, 8), r->a = bout(a, 0), r->rms = bout(rms, 0);
        r->q = bnarrow_copy(r->q64, D_I8);
        return r;
    }
    r->q = none2(D_I8);
    r->q64 = none2(D_I64);
    r->a = r->rms = t1(D_I64, 0);
    return r;
}

typedef struct { tensor_t *dx, *dg; } tnormb_t;

// tgpu_norm_bwd(x, g, dy) -> {dx: int32 (N, n), dg: int64 (n)} (tern/intref_bwd.py inorm_bwd; saturations to isat_count)
tnormb_t *rt_tgpu_norm_bwd(const tensor_t *x, const tensor_t *g, const tensor_t *dy) {
    tnormb_t *r = rt_alloc(sizeof *r);
    int64_t N = x->shape[0], n = x->rank == 2 ? x->shape[1] : 0;
    if (N > 0 && n > 0 && g->rank == 1 && g->shape[0] == n && rows2(dy, N, n) && N * n < BATCH_MAX_N && queue_ok()) {
        const int64_t *X = bin(x), *G = bin(g), *DY = bin(dy);
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        tensor_t *dx = t2(D_I64, N, n), *dg = t1(D_I64, n);
        rt_bq_norm_bwd(X, G, DY, data(dx), data(dg), N, n);
        r->dx = bnarrow(bout(dx, 32), D_I32, 32);
        r->dg = bout(dg, 0);
        return r;
    }
    r->dx = none2(D_I32);
    r->dg = t1(D_I64, 0);
    return r;
}

// RoPE of rows (N, D) of N / T sequences, H heads, with the table tab (positions x half x (cos, sin), Q14)
static tensor_t *rope(const tensor_t *x, const tensor_t *tab, int64_t T, int64_t H, int bwd, int64_t d) {
    int64_t N = x->shape[0], D = x->rank == 2 ? x->shape[1] : 0;
    if (N > 0 && D > 0 && T > 0 && H > 0 && D % H == 0 && N % T == 0 && dense(tab) && tab->dtype == D_I64 &&
        T * (D / H / 2) * 2 <= tab->size && N * D < BATCH_MAX_N && queue_ok()) {
        const int64_t *X = bin(x);
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        tensor_t *y = t2(D_I64, N, D);
        rt_bq_rope(X, (const int64_t *)tab->data, tab->size, data(y), N * D, D, T, D / H, D / H / 2, bwd);
        return bnarrow(bout(y, bwd ? 32 : 16), d, bwd ? 32 : 16);
    }
    return none2(d);
}

// tgpu_rope(x, tab, T, H) -> int16 (tern/intref.py irope); tgpu_rope_bwd(dy, tab, T, H) -> int32 (intref_bwd.py irope_bwd)
tensor_t *rt_tgpu_rope(const tensor_t *x, const tensor_t *tab, int64_t T, int64_t H) { return rope(x, tab, T, H, 0, D_I16); }
tensor_t *rt_tgpu_rope_bwd(const tensor_t *dy, const tensor_t *tab, int64_t T, int64_t H) {
    return rope(dy, tab, T, H, 1, D_I32);
}

// tgpu_addc(a, b) -> int32: satc(a + b), symmetric int32 saturation, counted
tensor_t *rt_tgpu_addc(const tensor_t *a, const tensor_t *b) {
    int64_t N = a->shape[0], n = a->rank == 2 ? a->shape[1] : 0;
    if (N > 0 && n > 0 && rows2(b, N, n) && N * n < BATCH_MAX_N && queue_ok()) {
        const int64_t *A = bin(a), *B = bin(b);
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        tensor_t *y = t2(D_I64, N, n);
        rt_bq_ew(EW_ADDC, A, B, NULL, 0, data(y), NULL, N * n, 0, 0);
        return bnarrow(bout(y, 32), D_I32, 32);
    }
    return none2(D_I32);
}

typedef struct { tensor_t *dgate, *dup; } tglub_t;

// tgpu_glu_bwd(gate, up, dy, silu, dsilu, fa, fb) -> {dgate, dup: int32}: the SwiGLU backward,
// (da, dup) = imul_bwd(isilu(gate, silu), up, dy, fa, fb), dgate = isilu_bwd(gate, da, dsilu) (tern/intref_bwd.py)
tglub_t *rt_tgpu_glu_bwd(const tensor_t *gate, const tensor_t *up, const tensor_t *dy, const tensor_t *silu,
                         const tensor_t *dsilu, int64_t fa, int64_t fb) {
    tglub_t *r = rt_alloc(sizeof *r);
    int64_t N = gate->shape[0], n = gate->rank == 2 ? gate->shape[1] : 0;
    if (N > 0 && n > 0 && rows2(up, N, n) && rows2(dy, N, n) && silu->rank == 1 && silu->shape[0] == 65536 &&
        dsilu->rank == 1 && dsilu->shape[0] == 65536 && fa >= 0 && fa <= 63 && fb >= 0 && fb <= 63 &&
        N * n < BATCH_MAX_N && queue_ok()) {
        const int64_t *G = bin(gate), *U = bin(up), *DY = bin(dy), *S = bin(silu), *DS = bin(dsilu);
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        tensor_t *sg = t2(D_I64, N, n), *da = t2(D_I64, N, n), *dup = t2(D_I64, N, n), *dg = t2(D_I64, N, n);
        rt_bq_ew(EW_SILU, G, NULL, S, 65536, data(sg), NULL, N * n, 0, 0);
        rt_bq_ew(EW_MUL_BWD, data(sg), U, DY, N * n, data(da), data(dup), N * n, fa, fb);
        rt_bq_ew(EW_SILU_BWD, G, data(da), DS, 65536, data(dg), NULL, N * n, 0, 0);
        r->dgate = bnarrow(bout(dg, 32), D_I32, 32);
        r->dup = bnarrow(bout(dup, 32), D_I32, 32);
        return r;
    }
    r->dgate = r->dup = none2(D_I32);
    return r;
}

// tgpu_idot(dst, k, a, b, shift) / tgpu_idot16 (b int16) -> 1 when queued: dst[k] = idot of a and b (sum of
// rshr(a_i b_i, shift), exact, clamped to +-2^62), written when the batch runs; 0 "not done"
static int64_t dot_into(ints_t *dst, int64_t k, const tensor_t *a, const tensor_t *b, int64_t shift) {
    if (k < 0 || k >= dst->len || a->size != b->size || a->size <= 0 || shift < 0 || shift > 62 ||
        a->size >= BATCH_MAX_N || !queue_ok())
        return 0;
    const int64_t *A = bin(a), *B = bin(b);  // (int32 / int16 dtypes: within +-2^31)
    rt_batch_op(1, "tgpu_idot: values must be within +-2^31", 0, NULL, 0, NULL, 0, NULL);
    rt_bq_dot(A, B, a->size, shift, dst->v, dst->len, k);
    rt_batch_out_n(dst->v + k, 0, 8);  // (written in place)
    return 1;
}
int64_t rt_tgpu_idot(ints_t *dst, int64_t k, const tensor_t *a, const tensor_t *b, int64_t shift) {
    return dot_into(dst, k, a, b, shift);
}
int64_t rt_tgpu_idot16(ints_t *dst, int64_t k, const tensor_t *a, const tensor_t *b, int64_t shift) {
    return dot_into(dst, k, a, b, shift);
}

// tgpu_sat32(x) -> int32: x (int64, rank 2) saturated to int32 (cast(x, "int32")), queued
tensor_t *rt_tgpu_sat32(const tensor_t *x) {
    if (x->rank == 2 && x->size > 0 && x->size < BATCH_MAX_N && queue_ok()) {
        if (x->dtype == D_I64 && dense(x)) return bnarrow_copy(x, D_I32);  // (pending: no kernel)
    }
    return none2(D_I32);
}

// tgpu_trit_update(W, acc, G, P, D, k) -> 1 when queued: one step of the integer trit update
// (examples/trit_update.tern step, docs/integer_update.md) of the ptrit matrix W (in place: its storage is the
// trits_t the kernel updates) and its row-major int8 accumulators acc from the gradient G (ints, rows x cols),
// with P = [K, S, gamma, seed, t] or [K, S, gamma, seed, t, frac] (the normalizer the caller computed from its
// state, the step t >= 1; frac: the accumulators' fractional bits, 0..5, default 0, docs/integer_update.md "Finer
// accumulators"): the
// builtin trainer's kernels (iops.metal tu_part / tu_final: the exact 128-bit sum of squares, and a gradient
// outside int32 flagged; tu_update: trits, levels, the update's PRNG stream lowbias32(i + key(seed, t))). At the
// batch's end D[4k] = the flips and D[4k + 1 .. 4k + 3] = the sum of squares in 32-bit limbs. 0: not done.
static void tu_out(void *ctx, int64_t k, const uint32_t *slot) {
    int64_t *d = ctx;
    d[4 * k] = slot[2];
    d[4 * k + 1] = slot[4];
    d[4 * k + 2] = slot[5];
    d[4 * k + 3] = (int64_t)slot[6] | (int64_t)slot[7] << 32;
}
trits_t *rt_t_ptrits(const tensor_t *t);  // tern/rt_tensor.c
int64_t rt_tgpu_trit_update(const tensor_t *W, tensor_t *acc, const ints_t *G, const ints_t *P, ints_t *D, int64_t k) {
    const trits_t *w = rt_t_ptrits(W);
    if (!w || w->rows <= 0 || w->cols <= 0 || acc->dtype != D_I8 || !dense(acc) || acc->rank != 2 ||
        acc->shape[0] != w->rows || acc->shape[1] != w->cols || G->len != w->rows * w->cols || P->len < 5 || P->len > 6 || k < 0 ||
        4 * k + 3 >= D->len || G->len >= BATCH_MAX_N || !queue_ok())
        return 0;
    int64_t K = P->v[0], S = P->v[1], gamma = P->v[2], seed = P->v[3], t = P->v[4], frac = P->len > 5 ? P->v[5] : 0;
    if (K < 0 || K >= ((int64_t)1 << 31) || S < 0 || S > 62 || gamma < 0 || gamma > 65536 || t < 1 || frac < 0 ||
        frac > 5)
        return 0;
    rt_batch_op(1, "trit_update: gradient must fit int32", 0, NULL, 0, NULL, 0, NULL);
    rt_bq_tu_stats(G->v, G->len);
    rt_bq_tu_update(w->idx, w->blocks * w->groups * 64, (int8_t *)acc->data, acc->size, G->v, w->rows, w->cols,
                    w->groups, K, S, prng_key(seed, t), (int32_t)(65536 - gamma), 1, (int)frac);
    rt_batch_defer(tu_out, D->v, k);
    rt_batch_out_n(acc->data, 0, acc->size);  // written in place: the accumulators, the trits, D's four values
    rt_batch_out_n(w->idx, 0, w->blocks * w->groups * 64);
    rt_batch_out_n(D->v + 4 * k, 0, 32);
    return 1;
}
