// Tensors for compiled tern (`tensor[dtype, rank]`): the same semantics as tern/tensor.py, bit
// for bit (tests/test_tensors.py checks that differentially). See tern/tensor.py for the rules
// (dtypes, saturation / wrapping, rounding, fixed reduction orders) and tern/tensor_types.py for
// how the compiler lowers tensor expressions to the rt_t_* calls below.
//
// A tensor_t is a strided view: data points at element [0, ..., 0] inside a buffer (tbuf_t
// header + payload, both collected objects); shape / stride (in elements) per axis. Views
// (indexing, slices, transpose, reshape of contiguous data) share the buffer. Every new
// result is contiguous. Rank 0 tensors exist only as broadcast scalars (rt_t_scalar).
//
// Elementwise work is done in segments along the last axis: operands are converted into int64
// (integer dtypes) or double (float dtypes) scratch rows, computed, and stored back with the
// dtype's saturation / wrapping / rounding (a float32 op computed in double and rounded once is
// exactly the float32 op, for + - * /). Large calls are split into fixed 64K-element chunks over
// TERN_THREADS workers (rt_kernel_par), so results never depend on the thread count; reductions
// split only over rows, never inside one.

#pragma clang fp contract(off)

#include "rt_neon.h"
#include "rt_x86dot.h"  // x86-64: native int8 dot products (nothing elsewhere)
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifndef __APPLE__
#define st_mtimespec st_mtim  // (Linux spelling of the modification time)
#endif
#include <unistd.h>

#include "rt_ifast.h"  // rdiv (floor division by multiply-high), iexp4 (NEON integer exp)

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void *rt_alloc_atomic_zeroed(size_t n);
void rt_error(const char *msg);
void rt_kernel_par(int64_t n, int64_t work, void *ctx, void (*fn)(void *ctx, int64_t i));
int64_t rt_add(int64_t a, int64_t b);
void rt_print_float(int64_t bits);

typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;  // must match rt.c
typedef struct { int64_t len; int64_t *v; } ints_t;
typedef struct { int64_t len; double *v; } fvec_t;
typedef struct { int64_t len, cap; int64_t *items; } list_t;
typedef struct { int64_t len; uint64_t *p, *n; int64_t unique; } tvec_t;

list_t *rt_list_new(void);
void rt_list_push(list_t *l, int64_t v);
ints_t *rt_matvec(const trits_t *w, const ints_t *x);
ints_t *rt_matmul(const trits_t *w, const ints_t *x);
ints_t *rt_matmul_t(const trits_t *w, const ints_t *e);
ints_t *rt_trits_ints(const trits_t *w);
trits_t *rt_trits_from_i8(const int8_t *data, int64_t rows, int64_t cols);
int64_t rt_tvec_get(const tvec_t *v, int64_t i);
tvec_t *rt_tvec_zeros(int64_t len);

#define TMAX 6
enum { D_TRIT, D_I8, D_I16, D_I32, D_I64, D_F32, D_F64, D_I128, D_PTRIT, D_RAND };  // D_I128: exact wide sums (wide_* below); D_PTRIT: "packed trits" below;
// D_RAND: rand32 as a fused-pass input (rt_t_rand_lazy), never a value
#define QBASE 32  // qN is QBASE + N

typedef struct {
    int64_t version;  // bumped by every element / row assignment into the buffer
    trits_t *pk;      // packed copy of a trit matrix view for the matvec kernels (tern/kernels.py);
                      // of a ptrit tensor: its storage (the kernel-layout matrix itself)
    const char *pk_data;
    int64_t pk_rows, pk_cols, pk_rs, pk_cs, pk_version;
    // a narrow result of a GPU batch (tern/rt_tensor_gpu.c), not written yet: its elements are wide's (int64,
    // wide_n of them) saturated to wide_d, written into wide_dst by the first CPU access (t_ready)
    const int64_t *wide;
    char *wide_dst;
    int64_t wide_n, wide_d;
} tbuf_t;

typedef struct {
    int64_t dtype, rank, size;
    char *data;
    tbuf_t *buf;
    int64_t shape[TMAX], stride[TMAX];
} tensor_t;

// packed trits (ptrit): the section "packed trits" below
static int pk_whole(const tensor_t *t);
static tensor_t *pk_row(const tensor_t *t, int64_t i);
static tensor_t *pk_slice(const tensor_t *t, int64_t lo, int64_t hi);
static tensor_t *pk_pack(const tensor_t *a, const char *what);
static void pk_assign(tensor_t *t, const tensor_t *v, const char *what);
static tensor_t *pk_matmul(const tensor_t **pa, const tensor_t **pb);
static int64_t pk_elem(const tensor_t *t, int64_t i);
static void pk_set_elem(tensor_t *t, int64_t i, int64_t v);
tensor_t *rt_t_unpack(const tensor_t *t);

static char terr[512];
#define FAIL(...) (snprintf(terr, sizeof terr, __VA_ARGS__), rt_error(terr))

// int128 (exact wide integers): defined with the other elementwise ops below; ops: binary OP_*, W_*
enum { W_NEG = 16, W_ABS = 18, W_SIGN, W_ISQRT, W_BITLEN, W_RSHR = 32, W_SHL, W_WHERE = 41, W_CAST = 48, W_CMP = 56 };
static tensor_t *wide(int64_t op, int64_t d, const char *what, const tensor_t *a, const tensor_t *b, const tensor_t *c);
static tensor_t *wide_reduce(const tensor_t *a, int64_t op);
static void wide_check_cast(int64_t s, int64_t d);
static void w_str(__int128 v, char *out);
static __int128 w_min_value(const tensor_t *t);
static void for_each(const tensor_t *t, void (*f)(void *ctx, const char *p), void *ctx);

static int is_q(int64_t d) { return d >= QBASE; }
static int qn(int64_t d) { return d >= QBASE ? (int)(d - QBASE) : 0; }
static int is_f(int64_t d) { return d == D_F32 || d == D_F64; }
static int esize(int64_t d) {
    switch (d) {
        case D_TRIT: case D_I8: return 1;
        case D_I16: return 2;
        case D_I64: case D_F64: return 8;
        case D_I128: return 16;
        case D_RAND: return 1;  // (strides count elements of its index space)
        default: return 4;  // int32, float32, qN
    }
}
static int64_t dlo(int64_t d) {
    switch (d) {
        case D_TRIT: case D_PTRIT: return -1;
        case D_I8: return -128;
        case D_I16: return -32768;
        case D_I64: case D_I128: return INT64_MIN;
        case D_RAND: return 0;
        default: return INT32_MIN;
    }
}
static int64_t dhi(int64_t d) {
    switch (d) {
        case D_TRIT: case D_PTRIT: return 1;
        case D_I8: return 127;
        case D_I16: return 32767;
        case D_I64: case D_I128: return INT64_MAX;
        case D_RAND: return UINT32_MAX;
        default: return INT32_MAX;
    }
}

static void dname(int64_t d, char *out) {
    static const char *n[] = {"trit", "int8", "int16", "int32", "int64", "float32", "float64", "int128", "ptrit"};
    if (is_q(d)) sprintf(out, "q%d", qn(d));
    else strcpy(out, n[d]);
}

// ---------------------------------------------------------------- allocation

static tensor_t *t_new(int64_t dtype, int64_t rank, const int64_t *shape, int zero) {
    tensor_t *t = rt_alloc(sizeof *t);
    t->dtype = dtype;
    t->rank = rank;
    int64_t size = 1;
    for (int64_t i = rank - 1; i >= 0; i--) {
        t->shape[i] = shape[i];
        t->stride[i] = size;
        size *= shape[i];
    }
    t->size = size;
    size_t bytes = (size_t)size * esize(dtype);
    t->buf = rt_alloc(sizeof(tbuf_t));
    t->data = zero ? rt_alloc_atomic_zeroed(bytes ? bytes : 8) : rt_alloc_atomic(bytes ? bytes : 8);
    return t;
}

// GPU batches (tern/rt_gpu_batch.m): tensor results of queued GPU work (tern/rt_tensor_gpu.c) are written when
// the batch runs, so an op below that reads elements queued work writes, or writes any elements, finishes an
// open batch first (ready / ready_w; the other ops run at once, so the CPU works while the GPU does). Views (reshape, transpose, slices, rows), shapes and new tensors don't. A narrow result of
// the GPU kernels (which compute in int64) is "pending" (tbuf_t.wide): its int64 values are narrowed on the
// CPU by the first op that reads or writes its elements (t_ready), so the many that only the GPU reads
// (the training tape) are never narrowed; tern/rt_tensor_gpu.c hands the int64 values to the kernels.
void rt_batch_sync(void);
void rt_kernel_par(int64_t n, int64_t work, void *ctx, void (*fn)(void *ctx, int64_t i));  // tern/rt.c
int64_t rt_kernel_threads(void);

typedef struct { const int64_t *src; char *dst; int64_t n, d; } narrow_job;
#define NARROW_PART 262144
static void narrow_part(void *ctx, int64_t it) {
    const narrow_job *j = ctx;
    int64_t lo = it * NARROW_PART, hi = lo + NARROW_PART < j->n ? lo + NARROW_PART : j->n;
    const int64_t *s = j->src;
    switch (j->d) {
        case D_TRIT: case D_I8:
            for (int64_t i = lo; i < hi; i++) ((int8_t *)j->dst)[i] = (int8_t)(s[i] < -128 ? -128 : s[i] > 127 ? 127 : s[i]);
            break;
        case D_I16:
            for (int64_t i = lo; i < hi; i++)
                ((int16_t *)j->dst)[i] = (int16_t)(s[i] < -32768 ? -32768 : s[i] > 32767 ? 32767 : s[i]);
            break;
        default:
            for (int64_t i = lo; i < hi; i++)
                ((int32_t *)j->dst)[i] = (int32_t)(s[i] < INT32_MIN ? INT32_MIN : s[i] > INT32_MAX ? INT32_MAX : s[i]);
    }
}

// write a pending narrow result (after its batch ran); nothing for other tensors. A result stored in its
// own int64 buffer (wide_dst == wide: the narrow values overwrite the int64 ones) goes through a temporary.
static void t_ready(const tensor_t *t) {
    if (!t || !t->buf || !t->buf->wide) return;
    tbuf_t *b = t->buf;
    rt_batch_sync();
    int inplace = (const char *)b->wide == b->wide_dst;
    char *tmp = inplace ? malloc((size_t)(b->wide_n ? b->wide_n : 1) * (size_t)esize(b->wide_d)) : NULL;
    if (inplace && !tmp) rt_error("out of memory");
    narrow_job j = {b->wide, inplace ? tmp : b->wide_dst, b->wide_n, b->wide_d};
    rt_kernel_par((j.n + NARROW_PART - 1) / NARROW_PART, j.n, &j, narrow_part);
    if (inplace) {
        memcpy(b->wide_dst, tmp, (size_t)b->wide_n * (size_t)esize(b->wide_d));
        free(tmp);
    }
    b->wide = NULL;
    b->wide_dst = NULL;
}
int rt_batch_writes(const void *lo, const void *hi);  // tern/rt_gpu_batch.m
void rt_batch_sync_range(const void *lo, const void *hi);  // the same, limited to [lo, hi); NULL: everything

// may queued GPU work (an open batch) write elements of t? (a ptrit matrix: always, conservatively)
//
// *lo / *hi: the host bytes the answer is about, so the caller can sync just those (rt_batch_sync_range).
// NULL / NULL means "no range, sync everything": the ptrit case, whose packed layout and shared storage
// (packed(w), docs/LANGUAGE.md "Packed trits") give no contiguous extent to name. On Metal the range is
// ignored and the whole batch is synced as before; on Linux it is what keeps a read of a few kilobytes of
// statistics from dragging a resident embedding back over PCIe (tern/rt_cuda.c, TERN_GPU_RESIDENT).
static int queued(const tensor_t *t, const char **lo, const char **hi) {
    *lo = *hi = NULL;
    if (!t) return 0;
    if (t->dtype == D_PTRIT) return 1;
    int64_t last = 0;
    for (int64_t i = 0; i < t->rank; i++)
        if (t->shape[i] > 1) last += (t->shape[i] - 1) * (t->stride[i] < 0 ? -t->stride[i] : t->stride[i]);
    int64_t e = esize(t->dtype);
    for (int64_t i = 0; i < t->rank; i++)  // (a negative stride: the window starts below data)
        if (t->stride[i] < 0 && t->shape[i] > 1) {
            *lo = t->data - last * e, *hi = t->data + e;
            return rt_batch_writes(*lo, *hi);
        }
    *lo = t->data, *hi = t->data + (last + 1) * e;
    return rt_batch_writes(*lo, *hi);
}
// before an op reads a, b, c: an open GPU batch finished when it writes any of them, then pending results
static void ready(const tensor_t *a, const tensor_t *b, const tensor_t *c) {
    const char *lo, *hi;
    if (queued(a, &lo, &hi) || queued(b, &lo, &hi) || queued(c, &lo, &hi)) rt_batch_sync_range(lo, hi);
    t_ready(a), t_ready(b), t_ready(c);
}
// before an op writes elements of t (a queued kernel may read it): the batch first
void rt_batch_invalidate(const void *lo, const void *hi);  // tern/rt_cuda.c (no-op without residency)

// before an op WRITES t (and may read b): finish what the GPU has pending over either, then drop t's
// device copy -- the host is about to make it stale (tern/rt_cuda.c rt_batch_invalidate). A ptrit t
// gives no range, so it invalidates everything, as conservatively as it syncs.
static void ready_w(const tensor_t *t, const tensor_t *b) {
    const char *lo, *hi, *blo, *bhi;
    int qt = queued(t, &lo, &hi), qb = queued(b, &blo, &bhi);
    if (qt) rt_batch_sync_range(lo, hi);
    if (qb) rt_batch_sync_range(blo, bhi);
    if (t) rt_batch_invalidate(lo, hi);
    t_ready(t), t_ready(b);
}
void rt_t_ready(const tensor_t *t) { t_ready(t); }

// t (dense, int8 / int16 / int32, new) is pending: its elements are wide's saturated to its dtype
void rt_t_set_pending(tensor_t *t, const int64_t *wide) {
    t->buf->wide = wide, t->buf->wide_dst = t->data, t->buf->wide_n = t->size, t->buf->wide_d = t->dtype;
}
// the int64 values of t when t is a whole pending result (not a view of part of one), else NULL
const int64_t *rt_t_pending(const tensor_t *t) {
    const tbuf_t *b = t->buf;
    if (!b || !b->wide || t->data != b->wide_dst || t->size != b->wide_n) return NULL;
    for (int64_t i = t->rank - 1, st = 1; i >= 0; i--) {
        if (t->shape[i] != 1 && t->stride[i] != st) return NULL;
        st *= t->shape[i];
    }
    return b->wide;
}

// A fresh dense tensor (not zeroed), for the other runtimes (tern/rt_tensor_gpu.c)
tensor_t *rt_t_new(int64_t dtype, int64_t rank, const int64_t *shape) { return t_new(dtype, rank, shape, 0); }

// A dense tensor on given (collector-allocated) data: a pending narrow result stored in the int64 buffer it
// is narrowed from (tern/rt_tensor_gpu.c)
tensor_t *rt_t_new_on(int64_t dtype, int64_t rank, const int64_t *shape, void *data) {
    tensor_t *t = rt_alloc(sizeof *t);
    t->dtype = dtype;
    t->rank = rank;
    int64_t size = 1;
    for (int64_t i = rank - 1; i >= 0; i--) {
        t->shape[i] = shape[i];
        t->stride[i] = size;
        size *= shape[i];
    }
    t->size = size;
    t->buf = rt_alloc(sizeof(tbuf_t));
    t->data = data;
    return t;
}

static tensor_t *t_view(const tensor_t *s) {
    tensor_t *t = rt_alloc(sizeof *t);
    *t = *s;
    return t;
}

static int contiguous(const tensor_t *t) {
    int64_t s = 1;
    for (int64_t i = t->rank - 1; i >= 0; i--) {
        if (t->shape[i] != 1 && t->stride[i] != s) return 0;
        s *= t->shape[i];
    }
    return 1;
}

// ---------------------------------------------------------------- element conversion

typedef __int128 i128;
typedef unsigned __int128 u128;

static inline int64_t ld_i(int64_t d, const char *p) {  // (int128: saturated to int64, for scans and checks)
    switch (d) {
        case D_TRIT: case D_I8: return *(const int8_t *)p;
        case D_I16: return *(const int16_t *)p;
        case D_I64: return *(const int64_t *)p;
        case D_I128: {
            i128 v;
            memcpy(&v, p, 16);
            return v > INT64_MAX ? INT64_MAX : v < INT64_MIN ? INT64_MIN : (int64_t)v;
        }
        default: return *(const int32_t *)p;
    }
}
static inline double ld_f(int64_t d, const char *p) {
    return d == D_F32 ? (double)*(const float *)p : *(const double *)p;
}
static inline int64_t clampi(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline void st_i(int64_t d, char *p, int64_t v) {  // saturating (int64: as is)
    switch (d) {
        case D_TRIT: *(int8_t *)p = (int8_t)clampi(v, -1, 1); break;
        case D_I8: *(int8_t *)p = (int8_t)clampi(v, -128, 127); break;
        case D_I16: *(int16_t *)p = (int16_t)clampi(v, -32768, 32767); break;
        case D_I64: *(int64_t *)p = v; break;
        default: *(int32_t *)p = (int32_t)clampi(v, INT32_MIN, INT32_MAX); break;
    }
}
static inline void st_f(int64_t d, char *p, double v) {
    if (d == D_F32) *(float *)p = (float)v;
    else *(double *)p = v;
}

// round half to even, saturating into the dtype's range (NaN checked by the callers)
static inline int64_t f2i(double y, int64_t d) {
    if (y >= 9.223372036854775808e18) return dhi(d);
    if (y <= -9.223372036854775808e18) return dlo(d);
    return clampi((int64_t)y, dlo(d), dhi(d));
}

static inline int64_t rshr_i(int64_t v, int64_t s) {  // (v + 2^(s-1)) >> s without overflow; s >= 0
    if (s == 0) return v;
    if (s >= 64) return 0;
    return (v >> s) + ((v >> (s - 1)) & 1);
}

static inline int64_t shl_i(int64_t v, int64_t s, int64_t d) {  // v * 2^s, saturating (int64: wrapping)
    if (d == D_I64) return s >= 64 ? 0 : (int64_t)((uint64_t)v << s);
    if (s > 32) s = 32;
    return clampi(v << s, dlo(d), dhi(d));  // |v| < 2^31 here, so v << 32 fits
}

static inline int64_t bdiv_i(int64_t a, int64_t b) {  // round to nearest, ties toward zero (b != 0), wraps
    if (b != -1 && b != INT64_MIN && a != INT64_MIN) {  // |r| <= |b| / 2 test without overflow
        int64_t q = a / b, r = a - q * b, ar = r < 0 ? -r : r, ab = b < 0 ? -b : b;
        if (ar > ab - ar) q += ((r < 0) == (b < 0)) ? 1 : -1;
        return q;
    }
    i128 A = a, B = b, q = A / B, r = A - q * B;
    i128 r2 = 2 * (r < 0 ? -r : r), bb = B < 0 ? -B : B;
    if (r2 > bb) q += ((r < 0) == (B < 0)) ? 1 : -1;
    return (int64_t)(uint64_t)q;
}

static inline int64_t fdiv_i(int64_t a, int64_t b) {  // floor (b != 0), wraps
    if (b != -1) {
        int64_t q = a / b;
        if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1;
        return q;
    }
    i128 A = a, B = b, q = A / B;
    if ((A % B != 0) && ((A < 0) != (B < 0))) q -= 1;
    return (int64_t)(uint64_t)q;
}

static inline int64_t isqrt_i(int64_t v) {  // floor(sqrt(v)), v >= 0, exact
    uint64_t u = (uint64_t)v, r = (uint64_t)sqrt((double)v);
    while (r * r > u) r--;
    while ((r + 1) * (r + 1) <= u) r++;
    return (int64_t)r;
}

static inline int64_t bitlen_i(int64_t v) {  // bits of |v|: 0 for 0, 64 for INT64_MIN
    uint64_t u = v < 0 ? 0 - (uint64_t)v : (uint64_t)v;
    return u ? 64 - __builtin_clzll(u) : 0;
}

// iexp: exp(d / 2^16) in Q30 for d <= 0 (tern/intref.py iexp, docs/integer_spec.md); -d is capped at
// 41 ln2 (Q16), where the result is 0 either way. NEON on 4 lanes (rt_ifast.h iexp4), the same bits.
#define IEXP_CAP (41 * 45426LL)
static inline int64_t iexp_i(int64_t d) {
    static const int64_t C[4] = {127494503, 515997870, 1070942615, 1073682383};
    int64_t nd = d < -IEXP_CAP ? IEXP_CAP : -d, z = nd / 45426, r = z * 45426 - nd, y = C[0];
    for (int k = 1; k < 4; k++) y = rshr_i(y * r, 16) + C[k];
    return z > 40 ? 0 : rshr_i(y, z);
}
static void iexp_row(const int64_t *d, int64_t *o, int64_t m) {  // every d <= 0
    int64_t i = 0, c[4];
    for (; i + 4 <= m; i += 4) {
        for (int k = 0; k < 4; k++) c[k] = d[i + k] < -IEXP_CAP ? -IEXP_CAP : d[i + k];
        iexp4(c, 0, o + i, vdupq_n_s64(0));
    }
    for (; i < m; i++) o[i] = iexp_i(d[i]);
}

// floor(a / b) of a chunk whose divisor is one value >= 2 and whose numerators are >= 0 (a softmax row
// sum, a constant): by multiply-high (rt_ifast.h rdiv), exact. 0 if the chunk is not of that form.
static int fdiv_const(const int64_t *a, const int64_t *b, int64_t *o, int64_t m) {
    int64_t s = b[0], bad = s < 2;
    for (int64_t i = 0; i < m; i++) bad |= (b[i] != s) | (a[i] < 0);
    if (bad) return 0;
    rdiv_t r = rdiv_init((uint64_t)s);
    for (int64_t i = 0; i < m; i++) o[i] = (int64_t)rdiv(r, (uint64_t)a[i]);
    return 1;
}

// ---------------------------------------------------------------- scalars, construction

// A rank-0 tensor of dtype d holding a tern scalar v (raw float bits when is_float): the cast
// rules (an int into qN is the value v, i.e. raw v << N; saturating).
tensor_t *rt_t_scalar(int64_t v, int64_t d, int64_t is_float) {
    int64_t shape[1] = {1};
    tensor_t *t = t_new(d, 0, shape, 0);
    t->size = 1;
    if (is_float) {
        double x;
        memcpy(&x, &v, 8);
        if (is_f(d)) st_f(d, t->data, x);
        else {
            if (isnan(x)) FAIL("cannot convert nan to an integer dtype");
            st_i(d, t->data, f2i(nearbyint(x * ldexp(1.0, qn(d))), d));
        }
    } else if (d == D_F32) {
        *(float *)t->data = (float)v;
    } else if (d == D_F64) {
        *(double *)t->data = (double)v;
    } else if (d == D_I128) {
        i128 w = v;
        memcpy(t->data, &w, 16);
    } else {
        st_i(d, t->data, is_q(d) ? shl_i(clampi(v, INT32_MIN, INT32_MAX), qn(d), d) : v);
    }
    return t;
}

tensor_t *rt_t_zeros(int64_t d, const list_t *shape) {
    int64_t s[TMAX];
    if (shape->len < 1 || shape->len > TMAX) FAIL("zeros(): the shape must be a list of 1..%d ints", TMAX);
    for (int64_t i = 0; i < shape->len; i++) {
        s[i] = shape->items[i];
        if (s[i] < 0) FAIL("zeros(): bad dimension %lld", (long long)s[i]);
    }
    if (d == D_PTRIT) return pk_pack(t_new(D_TRIT, shape->len, s, 1), "zeros()");
    return t_new(d, shape->len, s, 1);
}

static void from_list_rec(const list_t *l, int depth, int64_t *shape, int level, int64_t isf, tensor_t *t, int64_t *k) {
    if (level == 0) shape[0] = l->len;
    else if (l->len != shape[level]) FAIL("tensor(): rows of different lengths");
    if (level == depth - 1) {
        for (int64_t i = 0; i < l->len; i++, (*k)++) {
            char *p = t->data + *k * esize(t->dtype);
            int64_t v = l->items[i];
            if (isf) {
                double x;
                memcpy(&x, &v, 8);
                if (is_f(t->dtype)) st_f(t->dtype, p, x);
                else {
                    if (isnan(x)) FAIL("tensor(): cannot convert nan to %s", "an integer dtype");
                    st_i(t->dtype, p, f2i(nearbyint(x * ldexp(1.0, qn(t->dtype))), t->dtype));
                }
            } else if (t->dtype == D_F32) *(float *)p = (float)v;
            else if (t->dtype == D_F64) *(double *)p = (double)v;
            else if (t->dtype == D_I128) { i128 w = v; memcpy(p, &w, 16); }
            else st_i(t->dtype, p, is_q(t->dtype) ? shl_i(clampi(v, INT32_MIN, INT32_MAX), qn(t->dtype), t->dtype) : v);
        }
        return;
    }
    for (int64_t i = 0; i < l->len; i++) from_list_rec((const list_t *)l->items[i], depth, shape, level + 1, isf, t, k);
}

static void list_shape(const list_t *l, int depth, int64_t *shape) {
    for (int i = 0; i < depth; i++) {
        shape[i] = l->len;
        if (i < depth - 1) {
            if (!l->len) { for (int j = i + 1; j < depth; j++) shape[j] = 0; return; }
            l = (const list_t *)l->items[0];
        }
    }
}

tensor_t *rt_t_from_list(const list_t *l, int64_t depth, int64_t d, int64_t isf) {
    if (d == D_PTRIT) return pk_pack(rt_t_from_list(l, depth, D_TRIT, isf), "tensor()");
    int64_t shape[TMAX];
    list_shape(l, (int)depth, shape);
    tensor_t *t = t_new(d, depth, shape, 1);
    int64_t k = 0;
    from_list_rec(l, (int)depth, shape, 0, isf, t, &k);
    return t;
}

// ---------------------------------------------------------------- iteration

// The view of an operand broadcast to an output shape: byte strides (0 on broadcast axes).
// key: D_RAND's. A ptrit operand (fused passes only) is read and written in place: pk is its matrix, p a
// *virtual* pointer (r << 32) | c to its first element and st[d] = (dr << 32) | dc its step in matrix rows /
// columns per axis, so the iteration's pointer arithmetic needs no special case (gather_pk / scatter_pk).
typedef struct { const char *p; int64_t st[TMAX]; int64_t d; uint32_t key; const trits_t *pk; } opnd_t;

static void broadcast_shape(const tensor_t *a, const tensor_t *b, const char *what, int64_t *rank, int64_t *shape) {
    int64_t r = a->rank > b->rank ? a->rank : b->rank;
    for (int64_t i = 0; i < r; i++) {
        int64_t ia = i - (r - a->rank), ib = i - (r - b->rank);
        int64_t na = ia >= 0 ? a->shape[ia] : 1, nb = ib >= 0 ? b->shape[ib] : 1;
        if (na != nb && na != 1 && nb != 1) {
            char sa[160] = "[", sb[160] = "[";
            for (int64_t j = 0; j < a->rank; j++) snprintf(sa + strlen(sa), 20, "%s%lld", j ? ", " : "", (long long)a->shape[j]);
            for (int64_t j = 0; j < b->rank; j++) snprintf(sb + strlen(sb), 20, "%s%lld", j ? ", " : "", (long long)b->shape[j]);
            FAIL("%s: shapes %s] and %s] do not broadcast", what, sa, sb);
        }
        shape[i] = na == 1 ? nb : na;
    }
    *rank = r;
}

static opnd_t pk_operand(const tensor_t *t, int64_t rank);

static opnd_t operand(const tensor_t *t, int64_t rank, const int64_t *shape) {
    if (t->dtype == D_PTRIT) return pk_operand(t, rank);
    opnd_t o = {t->data, {0}, t->dtype, t->dtype == D_RAND ? (uint32_t)t->buf->version : 0};
    int64_t es = esize(t->dtype);
    for (int64_t i = 0; i < rank; i++) {
        int64_t it = i - (rank - t->rank);
        o.st[i] = (it >= 0 && t->shape[it] != 1) ? t->stride[it] * es : 0;
    }
    return o;
}

// Elementwise job: up to 3 inputs, one output, over `shape`; seg() handles one run along the last axis.
typedef struct ew ew_t;
struct ew {
    int64_t rank, shape[TMAX], size, n_in, op, extra, chunk;  // chunk: elements per work item (0: CHUNK)
    opnd_t in[3], out;
    void (*seg)(const ew_t *j, const char **ip, char *op, int64_t n);
};

#define SEG 256
#define CHUNK 16384  // elements per work item (16K: a (1024, 128) step tensor is 8 items, not 2)

static void ew_range(const ew_t *j, int64_t lo, int64_t hi) {
    int64_t r = j->rank, last = r ? j->shape[r - 1] : 1;
    int64_t idx[TMAX] = {0};
    int64_t rest = lo / (last ? last : 1), j0 = lo % (last ? last : 1);
    for (int64_t d = r - 2; d >= 0; d--) {
        idx[d] = rest % j->shape[d];
        rest /= j->shape[d];
    }
    int64_t k = lo;
    while (k < hi) {
        const char *ip[3];
        char *opp = (char *)j->out.p;
        for (int64_t i = 0; i < j->n_in; i++) ip[i] = j->in[i].p;
        for (int64_t d = 0; d < r - 1; d++) {
            for (int64_t i = 0; i < j->n_in; i++) ip[i] += idx[d] * j->in[i].st[d];
            opp += idx[d] * j->out.st[d];
        }
        if (r) {
            for (int64_t i = 0; i < j->n_in; i++) ip[i] += j0 * j->in[i].st[r - 1];
            opp += j0 * j->out.st[r - 1];
        }
        int64_t n = last - j0 < hi - k ? last - j0 : hi - k;
        j->seg(j, ip, opp, n);
        k += n;
        j0 = 0;
        for (int64_t d = r - 2; d >= 0; d--) {
            if (++idx[d] < j->shape[d]) break;
            idx[d] = 0;
        }
    }
}

static void ew_item(void *ctx, int64_t i) {
    const ew_t *j = ctx;
    int64_t c = j->chunk ? j->chunk : CHUNK, lo = i * c, hi = lo + c < j->size ? lo + c : j->size;
    ew_range(j, lo, hi);
}

static void ew_run(ew_t *j) {
    j->size = 1;
    for (int64_t i = 0; i < j->rank; i++) j->size *= j->shape[i];
    if (!j->size) return;
    int64_t c = j->chunk ? j->chunk : CHUNK;
    rt_kernel_par((j->size + c - 1) / c, j->chunk ? j->size * 64 : j->size, j, ew_item);
}

// gather n elements of an operand into int64 / double scratch
// (contiguous and broadcast runs get their own loops, which the compiler vectorizes)
#define RUN(T, conv)                                                              \
    if (s == (int64_t)sizeof(T)) { const T *q = (const T *)p; for (int64_t i = 0; i < n; i++) v[i] = conv q[i]; return; } \
    if (s == 0) { T x = *(const T *)p; for (int64_t i = 0; i < n; i++) v[i] = conv x; return; }

// the counter-based PRNG's mixer (tern/intref_bwd.py rnd32)
static inline uint32_t lowbias32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
static char rand_base[16];  // D_RAND inputs: data = rand_base, so p - rand_base is the element index

static void gather_pk(const opnd_t *o, const char *p, int64_t s, int64_t n, int64_t *v);
static void scatter_pk(const opnd_t *o, char *p, int64_t s, int64_t n, const int64_t *v);

static inline void gather_i(const opnd_t *o, int64_t k, const char *p, int64_t n, int64_t *v) {
    int64_t s = o->st[k];
    if (o->d == D_PTRIT) { gather_pk(o, p, s, n, v); return; }
    if (o->d == D_RAND) {  // rand32: lowbias32((index + key) mod 2^32), the index from the strides
        uint32_t b = (uint32_t)(p - rand_base) + o->key, st = (uint32_t)s;
        for (int64_t i = 0; i < n; i++) v[i] = lowbias32(b + (uint32_t)i * st);
        return;
    }
    switch (o->d) {
        case D_TRIT: case D_I8: { RUN(int8_t, (int64_t)) break; }
        case D_I16: { RUN(int16_t, (int64_t)) break; }
        case D_I64: { RUN(int64_t, (int64_t)) break; }
        default: { RUN(int32_t, (int64_t)) break; }
    }
    switch (o->d) {
        case D_TRIT: case D_I8: for (int64_t i = 0; i < n; i++) v[i] = *(const int8_t *)(p + i * s); break;
        case D_I16: for (int64_t i = 0; i < n; i++) v[i] = *(const int16_t *)(p + i * s); break;
        case D_I64: for (int64_t i = 0; i < n; i++) v[i] = *(const int64_t *)(p + i * s); break;
        default: for (int64_t i = 0; i < n; i++) v[i] = *(const int32_t *)(p + i * s); break;
    }
}
static inline void gather_f(const opnd_t *o, int64_t k, const char *p, int64_t n, double *v) {
    int64_t s = o->st[k];
    if (o->d == D_F32) { RUN(float, (double)) } else { RUN(double, (double)) }
    if (o->d == D_F32) for (int64_t i = 0; i < n; i++) v[i] = *(const float *)(p + i * s);
    else for (int64_t i = 0; i < n; i++) v[i] = *(const double *)(p + i * s);
}
static inline void scatter_i(int64_t d, char *p, int64_t s, int64_t n, const int64_t *v) {
    if (s == esize(d)) {  // contiguous output
        switch (d) {
            case D_TRIT: { int8_t *q = (int8_t *)p; for (int64_t i = 0; i < n; i++) q[i] = (int8_t)clampi(v[i], -1, 1); return; }
            case D_I8: { int8_t *q = (int8_t *)p; for (int64_t i = 0; i < n; i++) q[i] = (int8_t)clampi(v[i], -128, 127); return; }
            case D_I16: { int16_t *q = (int16_t *)p; for (int64_t i = 0; i < n; i++) q[i] = (int16_t)clampi(v[i], -32768, 32767); return; }
            case D_I64: memcpy(p, v, sizeof(int64_t) * (size_t)n); return;
            default: { int32_t *q = (int32_t *)p; for (int64_t i = 0; i < n; i++) q[i] = (int32_t)clampi(v[i], INT32_MIN, INT32_MAX); return; }
        }
    }
    switch (d) {
        case D_TRIT: for (int64_t i = 0; i < n; i++) *(int8_t *)(p + i * s) = (int8_t)clampi(v[i], -1, 1); break;
        case D_I8: for (int64_t i = 0; i < n; i++) *(int8_t *)(p + i * s) = (int8_t)clampi(v[i], -128, 127); break;
        case D_I16: for (int64_t i = 0; i < n; i++) *(int16_t *)(p + i * s) = (int16_t)clampi(v[i], -32768, 32767); break;
        case D_I64: for (int64_t i = 0; i < n; i++) *(int64_t *)(p + i * s) = v[i]; break;
        default: for (int64_t i = 0; i < n; i++) *(int32_t *)(p + i * s) = (int32_t)clampi(v[i], INT32_MIN, INT32_MAX);
    }
}
// gather n elements into int32 lanes (fused passes: a slot whose values provably fit int32; int64 only for
// scalars that do)
#define RUN32(T)                                                                                          \
    if (s == (int64_t)sizeof(T)) { const T *q = (const T *)p; for (int64_t i = 0; i < n; i++) v[i] = (int32_t)q[i]; return; } \
    if (s == 0) { int32_t x = (int32_t) * (const T *)p; for (int64_t i = 0; i < n; i++) v[i] = x; return; } \
    for (int64_t i = 0; i < n; i++) v[i] = (int32_t) * (const T *)(p + i * s);                            \
    return;
static inline void gather_i32(const opnd_t *o, int64_t k, const char *p, int64_t n, int32_t *v) {
    int64_t s = o->st[k];
    if (o->d == D_PTRIT) {  // (runs of at most SEG)
        int64_t t[SEG];
        gather_pk(o, p, s, n, t);
        for (int64_t i = 0; i < n; i++) v[i] = (int32_t)t[i];
        return;
    }
    switch (o->d) {
        case D_TRIT: case D_I8: { RUN32(int8_t) }
        case D_I16: { RUN32(int16_t) }
        case D_I64: { RUN32(int64_t) }
        default: { RUN32(int32_t) }
    }
}
// store n int32 lane values into an operand's run, saturated to its dtype
static inline void store_i32(const opnd_t *o, int64_t k, char *p, int64_t n, const int32_t *v) {
    int64_t s = o->st[k], d = o->d;
    if (d == D_PTRIT) {  // (runs of at most SEG)
        int64_t t[SEG];
        for (int64_t i = 0; i < n; i++) t[i] = v[i];
        scatter_pk(o, p, s, n, t);
        return;
    }
    int32_t lo = d == D_I64 ? INT32_MIN : (int32_t)dlo(d), hi = d == D_I64 ? INT32_MAX : (int32_t)dhi(d);
#define ST32(T)                                                                                           \
    if (s == (int64_t)sizeof(T)) { T *q = (T *)p; for (int64_t i = 0; i < n; i++) q[i] = (T)(v[i] < lo ? lo : v[i] > hi ? hi : v[i]); } \
    else for (int64_t i = 0; i < n; i++) *(T *)(p + i * s) = (T)(v[i] < lo ? lo : v[i] > hi ? hi : v[i]);    \
    return;
    switch (d) {
        case D_TRIT: case D_I8: { ST32(int8_t) }
        case D_I16: { ST32(int16_t) }
        case D_I64: { ST32(int64_t) }
        default: { ST32(int32_t) }
    }
#undef ST32
}

// store n integers into an operand's run (the fused passes' stores: by operand, for layouts that need it)
static inline void store_i(const opnd_t *o, int64_t k, char *p, int64_t n, const int64_t *v) {
    if (o->d == D_PTRIT) { scatter_pk(o, p, o->st[k], n, v); return; }
    scatter_i(o->d, p, o->st[k], n, v);
}
static inline void scatter_f(int64_t d, char *p, int64_t s, int64_t n, const double *v) {
    if (s == esize(d)) {
        if (d == D_F32) { float *q = (float *)p; for (int64_t i = 0; i < n; i++) q[i] = (float)v[i]; }
        else memcpy(p, v, sizeof(double) * (size_t)n);
        return;
    }
    if (d == D_F32) for (int64_t i = 0; i < n; i++) *(float *)(p + i * s) = (float)v[i];
    else for (int64_t i = 0; i < n; i++) *(double *)(p + i * s) = v[i];
}

static tensor_t *new_like_shape(int64_t d, int64_t rank, const int64_t *shape) { return t_new(d, rank, shape, 0); }

// ---------------------------------------------------------------- binary ops

enum { OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_AND, OP_OR, OP_MIN, OP_MAX, OP_FDIV };

static void seg_binary(const ew_t *j, const char **ip, char *opp, int64_t n) {
    int64_t k = j->rank ? j->rank - 1 : 0, d = j->out.d, os = j->rank ? j->out.st[k] : 0;
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG;
        const char *pa = ip[0] + s0 * (j->rank ? j->in[0].st[k] : 0), *pb = ip[1] + s0 * (j->rank ? j->in[1].st[k] : 0);
        char *po = opp + s0 * os;
        if (is_f(d)) {
            double a[SEG], b[SEG], r[SEG];
            gather_f(&j->in[0], k, pa, m, a);
            gather_f(&j->in[1], k, pb, m, b);
            switch (j->op) {
                case OP_ADD: for (int64_t i = 0; i < m; i++) r[i] = a[i] + b[i]; break;
                case OP_SUB: for (int64_t i = 0; i < m; i++) r[i] = a[i] - b[i]; break;
                case OP_MUL: for (int64_t i = 0; i < m; i++) r[i] = a[i] * b[i]; break;
                case OP_DIV: for (int64_t i = 0; i < m; i++) r[i] = a[i] / b[i]; break;
                case OP_MIN: for (int64_t i = 0; i < m; i++) r[i] = b[i] < a[i] ? b[i] : a[i]; break;
                default: for (int64_t i = 0; i < m; i++) r[i] = b[i] > a[i] ? b[i] : a[i]; break;
            }
            if (d == D_F32) {  // + - * / of floats are exact in double, so one rounding to float32 is IEEE float32
                for (int64_t i = 0; i < m; i++) *(float *)(po + i * os) = (float)r[i];
            } else {
                for (int64_t i = 0; i < m; i++) *(double *)(po + i * os) = r[i];
            }
            continue;
        }
        int64_t a[SEG], b[SEG], r[SEG];
        gather_i(&j->in[0], k, pa, m, a);
        gather_i(&j->in[1], k, pb, m, b);
        int q = qn(d);
        switch (j->op) {
            case OP_ADD: for (int64_t i = 0; i < m; i++) r[i] = (int64_t)((uint64_t)a[i] + (uint64_t)b[i]); break;
            case OP_SUB: for (int64_t i = 0; i < m; i++) r[i] = (int64_t)((uint64_t)a[i] - (uint64_t)b[i]); break;
            case OP_MUL:
                if (q) for (int64_t i = 0; i < m; i++) r[i] = rshr_i(a[i] * b[i], q);
                else for (int64_t i = 0; i < m; i++) r[i] = (int64_t)((uint64_t)a[i] * (uint64_t)b[i]);
                break;
            case OP_DIV: for (int64_t i = 0; i < m; i++) r[i] = bdiv_i(q ? a[i] << q : a[i], b[i]); break;
            case OP_FDIV:
                if (!fdiv_const(a, b, r, m)) for (int64_t i = 0; i < m; i++) r[i] = fdiv_i(a[i], b[i]);
                break;
            case OP_AND: case OP_MIN: for (int64_t i = 0; i < m; i++) r[i] = b[i] < a[i] ? b[i] : a[i]; break;
            default: for (int64_t i = 0; i < m; i++) r[i] = b[i] > a[i] ? b[i] : a[i]; break;
        }
        scatter_i(d, po, os, m, r);
    }
}

static int any_zero(const tensor_t *t);

tensor_t *rt_t_binary(const tensor_t *a, const tensor_t *b, int64_t op) {
    ready(a, b, NULL);  // an open GPU batch, pending results first
    static const char *names[] = {"'+'", "'-'", "'*'", "'/'", "'&'", "'|'", "min()", "max()", "floordiv()"};
    ew_t j = {0};
    broadcast_shape(a, b, names[op], &j.rank, j.shape);
    if (a->dtype == D_I128 || b->dtype == D_I128) {
        if (op == OP_AND || op == OP_OR) FAIL("%s on tensors needs dtype trit, got int128", names[op]);
        if ((op == OP_DIV || op == OP_FDIV) && any_zero(b)) rt_error("division by zero");
        return wide(op, a->dtype, names[op], a, b, NULL);
    }
    if ((op == OP_DIV || op == OP_FDIV) && !is_f(a->dtype) && any_zero(b)) rt_error("division by zero");
    tensor_t *o = new_like_shape(a->dtype, j.rank, j.shape);
    j.n_in = 2;
    j.op = op;
    j.in[0] = operand(a, j.rank, j.shape);
    j.in[1] = operand(b, j.rank, j.shape);
    j.out = operand(o, j.rank, j.shape);
    j.seg = seg_binary;
    ew_run(&j);
    return o;
}

// ---------------------------------------------------------------- unary ops, casts

enum { U_NEG, U_ROT, U_ABS, U_SIGN, U_ISQRT, U_BITLEN, U_IEXP };

static void seg_unary(const ew_t *j, const char **ip, char *opp, int64_t n) {
    int64_t k = j->rank - 1, d = j->out.d, os = j->out.st[k], is = j->in[0].st[k];
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG;
        const char *pa = ip[0] + s0 * is;
        char *po = opp + s0 * os;
        if (is_f(d)) {
            double a[SEG];
            gather_f(&j->in[0], k, pa, m, a);
            for (int64_t i = 0; i < m; i++)
                a[i] = j->op == U_NEG ? -a[i] : j->op == U_ABS ? fabs(a[i]) : a[i] > 0 ? 1.0 : a[i] < 0 ? -1.0 : a[i];
            scatter_f(d, po, os, m, a);
            continue;
        }
        int64_t a[SEG];
        gather_i(&j->in[0], k, pa, m, a);
        switch (j->op) {
            case U_NEG: for (int64_t i = 0; i < m; i++) a[i] = (int64_t)(0 - (uint64_t)a[i]); break;
            case U_ROT: for (int64_t i = 0; i < m; i++) a[i] = (a[i] + 2) % 3 - 1; break;
            case U_ABS: for (int64_t i = 0; i < m; i++) a[i] = a[i] < 0 ? (int64_t)(0 - (uint64_t)a[i]) : a[i]; break;
            case U_ISQRT: for (int64_t i = 0; i < m; i++) a[i] = isqrt_i(a[i]); break;
            case U_BITLEN: for (int64_t i = 0; i < m; i++) a[i] = bitlen_i(a[i]); break;
            case U_IEXP: iexp_row(a, a, m); break;
            default: for (int64_t i = 0; i < m; i++) a[i] = (a[i] > 0) - (a[i] < 0); break;
        }
        scatter_i(d, po, os, m, a);
    }
}

static int64_t min_value(const tensor_t *t);
static int64_t max_value(const tensor_t *t);

tensor_t *rt_t_unary(const tensor_t *a, int64_t op) {
    ready(a, NULL, NULL);  // an open GPU batch, pending results first
    if (op == U_ROT && a->dtype != D_TRIT) FAIL("'rot' on tensors needs dtype trit");
    if (op == U_SIGN && is_q(a->dtype)) FAIL("sign() is not defined on q%d tensors", qn(a->dtype));
    if (op >= U_ISQRT && is_f(a->dtype))
        FAIL("%s() needs an integer tensor", op == U_ISQRT ? "isqrt" : op == U_BITLEN ? "bitlen" : "iexp");
    if (a->dtype == D_I128) {
        if (op == U_IEXP) FAIL("iexp() is not defined on int128 tensors");
        if (op == U_ISQRT && a->size && w_min_value(a) < 0) {
            char b[48];
            w_str(w_min_value(a), b);
            FAIL("isqrt: negative argument %s", b);
        }
        return wide(op + W_NEG, D_I128, "", a, NULL, NULL);
    }
    if (op == U_ISQRT && a->size && min_value(a) < 0) FAIL("isqrt: negative argument %lld", (long long)min_value(a));
    if (op == U_IEXP && a->size && max_value(a) > 0) FAIL("iexp: positive argument %lld", (long long)max_value(a));
    ew_t j = {0};
    j.rank = a->rank;
    memcpy(j.shape, a->shape, sizeof j.shape);
    tensor_t *o = new_like_shape(a->dtype, j.rank, j.shape);
    j.n_in = 1;
    j.op = op;
    j.in[0] = operand(a, j.rank, j.shape);
    j.out = operand(o, j.rank, j.shape);
    j.seg = seg_unary;
    ew_run(&j);
    return o;
}

static void seg_cast(const ew_t *j, const char **ip, char *opp, int64_t n) {
    int64_t k = j->rank - 1, d = j->out.d, s = j->in[0].d, os = j->out.st[k], is = j->in[0].st[k];
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG;
        const char *pa = ip[0] + s0 * is;
        char *po = opp + s0 * os;
        if (is_f(s)) {
            double a[SEG];
            gather_f(&j->in[0], k, pa, m, a);
            if (is_f(d)) { scatter_f(d, po, os, m, a); continue; }
            int64_t r[SEG];
            double sc = ldexp(1.0, qn(d));
            for (int64_t i = 0; i < m; i++) r[i] = f2i(nearbyint(a[i] * sc), d);
            scatter_i(d, po, os, m, r);
            continue;
        }
        int64_t a[SEG];
        gather_i(&j->in[0], k, pa, m, a);
        int ns = qn(s), nd = qn(d);
        if (is_f(d)) {
            if (d == D_F32 && !ns) for (int64_t i = 0; i < m; i++) *(float *)(po + i * os) = (float)a[i];  // one rounding
            else {
                double sc = ldexp(1.0, -ns);
                for (int64_t i = 0; i < m; i++) st_f(d, po + i * os, (double)a[i] * sc);
            }
            continue;
        }
        if (nd > ns) for (int64_t i = 0; i < m; i++) a[i] = shl_i(clampi(a[i], INT32_MIN, INT32_MAX), nd - ns, d);
        else if (nd < ns) for (int64_t i = 0; i < m; i++) a[i] = rshr_i(a[i], ns - nd);
        scatter_i(d, po, os, m, a);
    }
}

static int any_nan(const tensor_t *t);

tensor_t *rt_t_cast(const tensor_t *a, int64_t d) {
    ready(a, NULL, NULL);  // an open GPU batch, pending results first
    if (a->dtype == D_PTRIT) {  // decoded (a fresh trit tensor), then cast
        a = rt_t_unpack(a);
        if (d == D_TRIT) return (tensor_t *)a;
    }
    if (d == D_PTRIT) return pk_pack(a, "cast()");
    if (a->dtype == D_I128 || d == D_I128) {
        wide_check_cast(a->dtype, d);
        return wide(W_CAST, d, "cast()", a, NULL, NULL);
    }
    if (is_f(a->dtype) && !is_f(d) && any_nan(a)) FAIL("cast: cannot convert nan to an integer dtype");
    ew_t j = {0};
    j.rank = a->rank;
    memcpy(j.shape, a->shape, sizeof j.shape);
    tensor_t *o = new_like_shape(d, j.rank, j.shape);
    j.n_in = 1;
    j.in[0] = operand(a, j.rank, j.shape);
    j.out = operand(o, j.rank, j.shape);
    j.seg = seg_cast;
    ew_run(&j);
    return o;
}

// ---- counter-based PRNG (tern/intref_bwd.py prng_key / rnd32; lowbias32 above)
static uint32_t prng_key(int64_t seed, int64_t ctr) {
    uint64_t s = (uint64_t)seed;
    return lowbias32((uint32_t)s ^ lowbias32((uint32_t)ctr)) ^ (uint32_t)(s >> 32);
}

// Stochastic rounding is elementwise with the flat (row-major) output index, done serially here
// over a contiguous copy: the result does not depend on threads either way.
tensor_t *rt_t_cast_sr(const tensor_t *a, int64_t d, int64_t seed, int64_t ctr) {
    ready(a, NULL, NULL);  // an open GPU batch, pending results first
    if (!is_f(a->dtype) || is_f(d) || d == D_I128) FAIL("cast_sr() converts a float tensor to an integer dtype");
    if (any_nan(a)) FAIL("cast_sr: cannot convert nan to an integer dtype");
    tensor_t *c = rt_t_cast(a, D_F64);  // contiguous doubles (exact)
    tensor_t *o = new_like_shape(d, a->rank, a->shape);
    uint32_t key = prng_key(seed, ctr);
    double sc = ldexp(1.0, qn(d));
    const double *x = (const double *)c->data;
    for (int64_t i = 0; i < c->size; i++) {
        double y = x[i] * sc;
        if (!isinf(x[i])) {
            double f = floor(y);
            uint32_t r = lowbias32((uint32_t)i + key);
            y = f + ((double)r < (y - f) * 4294967296.0 ? 1.0 : 0.0);
        }
        st_i(d, o->data + i * esize(d), f2i(y, d));
    }
    return o;
}

tensor_t *rt_t_rshr_sr(const tensor_t *a, int64_t s, int64_t seed, int64_t ctr) {
    ready(a, NULL, NULL);  // an open GPU batch, pending results first
    if (is_f(a->dtype)) FAIL("rshr_sr() needs an integer tensor");
    if (a->dtype == D_I128) FAIL("rshr_sr() is not defined on int128 tensors");
    if (s < 0 || s > 32) FAIL("rshr_sr: shift %lld is not in 0..32", (long long)s);
    tensor_t *c = rt_t_cast(a, D_I64);
    tensor_t *o = new_like_shape(a->dtype, a->rank, a->shape);
    uint32_t key = prng_key(seed, ctr);
    const int64_t *v = (const int64_t *)c->data;
    for (int64_t i = 0; i < c->size; i++) {
        int64_t r = s ? (int64_t)(lowbias32((uint32_t)i + key) >> (32 - s)) : 0;
        int64_t x = s ? (int64_t)((uint64_t)v[i] + (uint64_t)r) >> s : v[i];
        st_i(a->dtype, o->data + i * esize(a->dtype), x);
    }
    return o;
}

// ---------------------------------------------------------------- shifts, clamp, take

static void seg_shift(const ew_t *j, const char **ip, char *opp, int64_t n) {
    int64_t k = j->rank - 1, d = j->out.d, os = j->out.st[k];
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG, a[SEG], s[SEG];
        gather_i(&j->in[0], k, ip[0] + s0 * j->in[0].st[k], m, a);
        gather_i(&j->in[1], k, ip[1] + s0 * j->in[1].st[k], m, s);
        if (j->op == 0) for (int64_t i = 0; i < m; i++) a[i] = rshr_i(a[i], s[i]);
        else for (int64_t i = 0; i < m; i++) a[i] = shl_i(a[i], s[i], d);
        scatter_i(d, opp + s0 * os, os, m, a);
    }
}

static int64_t min_value(const tensor_t *t);

static tensor_t *shift(const tensor_t *a, const tensor_t *s, int op) {
    const char *what = op ? "shl" : "rshr";
    if (is_f(a->dtype)) FAIL("%s() needs an integer tensor", what);
    if (s->size && min_value(s) < 0) FAIL("%s: negative shift %lld", what, (long long)min_value(s));
    if (s->dtype == D_I128) s = rt_t_cast(s, D_I64);  // (saturated: the same shifts)
    if (a->dtype == D_I128) return wide(op ? W_SHL : W_RSHR, D_I128, what, a, s, NULL);
    ew_t j = {0};
    broadcast_shape(a, s, what, &j.rank, j.shape);
    tensor_t *o = new_like_shape(a->dtype, j.rank, j.shape);
    j.n_in = 2;
    j.op = op;
    j.in[0] = operand(a, j.rank, j.shape);
    j.in[1] = operand(s, j.rank, j.shape);
    j.out = operand(o, j.rank, j.shape);
    j.seg = seg_shift;
    ew_run(&j);
    return o;
}

tensor_t *rt_t_rshr(const tensor_t *a, const tensor_t *s) { ready(a, s, NULL); return shift(a, s, 0); }
tensor_t *rt_t_shl(const tensor_t *a, const tensor_t *s) { ready(a, s, NULL); return shift(a, s, 1); }

tensor_t *rt_t_clamp(const tensor_t *a, const tensor_t *lo, const tensor_t *hi) {
    ready(a, lo, hi);  // an open GPU batch, pending results first
    tensor_t *t = rt_t_binary(a, lo, OP_MAX);
    return rt_t_binary(t, hi, OP_MIN);
}

// ---------------------------------------------------------------- comparisons, where

enum { C_LT, C_LE, C_GT, C_GE, C_EQ, C_NE };

#define CMP_LOOP(A, B, R, M)                                                                   \
    switch (op) {                                                                              \
        case C_LT: for (int64_t i = 0; i < M; i++) R[i] = A[i] < B[i]; break;                  \
        case C_LE: for (int64_t i = 0; i < M; i++) R[i] = A[i] <= B[i]; break;                 \
        case C_GT: for (int64_t i = 0; i < M; i++) R[i] = A[i] > B[i]; break;                  \
        case C_GE: for (int64_t i = 0; i < M; i++) R[i] = A[i] >= B[i]; break;                 \
        case C_EQ: for (int64_t i = 0; i < M; i++) R[i] = A[i] == B[i]; break;                 \
        default: for (int64_t i = 0; i < M; i++) R[i] = A[i] != B[i]; break;                   \
    }

static inline void cmp_f(int64_t op, const double *a, const double *b, int64_t *r, int64_t m) { CMP_LOOP(a, b, r, m) }
static inline void cmp_i(int64_t op, const int64_t *a, const int64_t *b, int64_t *r, int64_t m) { CMP_LOOP(a, b, r, m) }

static void seg_compare(const ew_t *j, const char **ip, char *opp, int64_t n) {
    int64_t k = j->rank - 1, os = j->out.st[k];
    int fl = is_f(j->in[0].d);
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG, r[SEG];
        const char *pa = ip[0] + s0 * j->in[0].st[k], *pb = ip[1] + s0 * j->in[1].st[k];
        if (fl) {
            double a[SEG], b[SEG];
            gather_f(&j->in[0], k, pa, m, a);
            gather_f(&j->in[1], k, pb, m, b);
            cmp_f(j->op, a, b, r, m);
        } else {
            int64_t a[SEG], b[SEG];
            gather_i(&j->in[0], k, pa, m, a);
            gather_i(&j->in[1], k, pb, m, b);
            cmp_i(j->op, a, b, r, m);
        }
        scatter_i(D_TRIT, opp + s0 * os, os, m, r);
    }
}

// lt / le / gt / ge / eq / ne: a trit tensor of 0 / 1. The operands may differ in dtype (a scalar
// operand is an int64 / float64 rank-0 tensor, compared exactly); both are integers or both floats.
tensor_t *rt_t_compare(const tensor_t *a, const tensor_t *b, int64_t op) {
    ready(a, b, NULL);  // an open GPU batch, pending results first
    static const char *names[] = {"lt()", "le()", "gt()", "ge()", "eq()", "ne()"};
    ew_t j = {0};
    broadcast_shape(a, b, names[op], &j.rank, j.shape);
    if (a->dtype == D_I128 || b->dtype == D_I128) return wide(W_CMP + op, D_TRIT, names[op], a, b, NULL);
    tensor_t *o = new_like_shape(D_TRIT, j.rank, j.shape);
    j.n_in = 2;
    j.op = op;
    j.in[0] = operand(a, j.rank, j.shape);
    j.in[1] = operand(b, j.rank, j.shape);
    j.out = operand(o, j.rank, j.shape);
    j.seg = seg_compare;
    ew_run(&j);
    return o;
}

static void seg_where(const ew_t *j, const char **ip, char *opp, int64_t n) {
    int64_t k = j->rank - 1, d = j->out.d, os = j->out.st[k];
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG, c[SEG];
        gather_i(&j->in[0], k, ip[0] + s0 * j->in[0].st[k], m, c);
        const char *pa = ip[1] + s0 * j->in[1].st[k], *pb = ip[2] + s0 * j->in[2].st[k];
        if (is_f(d)) {
            double a[SEG], b[SEG];
            gather_f(&j->in[1], k, pa, m, a);
            gather_f(&j->in[2], k, pb, m, b);
            for (int64_t i = 0; i < m; i++) a[i] = c[i] ? a[i] : b[i];
            scatter_f(d, opp + s0 * os, os, m, a);
        } else {
            int64_t a[SEG], b[SEG];
            gather_i(&j->in[1], k, pa, m, a);
            gather_i(&j->in[2], k, pb, m, b);
            for (int64_t i = 0; i < m; i++) a[i] = c[i] ? a[i] : b[i];
            scatter_i(d, opp + s0 * os, os, m, a);
        }
    }
}

// where(mask, a, b): a and b have the result's dtype (a scalar is a rank-0 tensor of it)
tensor_t *rt_t_where(const tensor_t *m, const tensor_t *a, const tensor_t *b) {
    ready(m, a, b);  // an open GPU batch, pending results first
    if (is_f(m->dtype)) FAIL("where(): the mask must be an integer tensor");
    if (m->dtype == D_I128 || a->dtype == D_I128) return wide(W_WHERE, a->dtype, "where()", m, a, b);
    ew_t j = {0};
    tensor_t mid = {0};
    broadcast_shape(m, a, "where()", &mid.rank, mid.shape);
    broadcast_shape(&mid, b, "where()", &j.rank, j.shape);
    tensor_t *o = new_like_shape(a->dtype, j.rank, j.shape);
    j.n_in = 3;
    j.in[0] = operand(m, j.rank, j.shape);
    j.in[1] = operand(a, j.rank, j.shape);
    j.in[2] = operand(b, j.rank, j.shape);
    j.out = operand(o, j.rank, j.shape);
    j.seg = seg_where;
    ew_run(&j);
    return o;
}

// ---------------------------------------------------------------- int128: exact wide integers

// int128 tensors hold exact wide sums (tsum(cast(x, "int128")): the wide reduction below) and the
// scalar-like arithmetic on them (the integer parameter rule's normalizers, examples/int_params.tern):
// + - * wrap mod 2^128, / rounds to nearest, floordiv floors, shl wraps, rshr rounds half up, isqrt,
// bitlen, min / max, comparisons, where, casts to and from the integer dtypes (saturating). They run
// here, op by op (never fused, never on the GPU): one element at a time through the elementwise
// engine's broadcasting and threading, each operand loaded in its own dtype.

static inline i128 ld_w(int64_t d, const char *p) {
    if (d == D_I128) {
        i128 v;
        memcpy(&v, p, 16);
        return v;
    }
    return ld_i(d, p);
}
static inline void st_w(int64_t d, char *p, i128 v) {  // int128 as is; narrower dtypes saturate
    if (d == D_I128) memcpy(p, &v, 16);
    else st_i(d, p, v > dhi(d) ? dhi(d) : v < dlo(d) ? dlo(d) : (int64_t)v);
}
static inline u128 w_mag(i128 a) { return a < 0 ? 0 - (u128)a : (u128)a; }
static inline u128 w_udiv(u128 a, u128 b, u128 *r) {  // (64-bit divisions where they fit; powers of two: shifts)
    if (!(b >> 64) && !(b & (b - 1))) {
        int k = __builtin_ctzll((uint64_t)b);
        *r = a & (b - 1);
        return a >> k;
    }
    if (!(a >> 64) && !(b >> 64)) {  // (both: a wide b truncated to 64 bits could be 0)
        uint64_t x = (uint64_t)a, y = (uint64_t)b;
        *r = x % y;
        return x / y;
    }
    *r = a % b;
    return a / b;
}
static inline i128 w_fdiv(i128 a, i128 b) {  // floor(a / b), b != 0, wrapping (MIN / -1 = MIN)
    u128 ua = w_mag(a), ub = w_mag(b), r, q = w_udiv(ua, ub, &r);
    return (a < 0) != (b < 0) ? (i128)(0 - (q + (r != 0))) : (i128)q;
}
static inline i128 w_bdiv(i128 a, i128 b) {  // round to nearest, ties toward zero
    u128 ua = w_mag(a), ub = w_mag(b), r, q = w_udiv(ua, ub, &r);
    if (r > ub - r) q++;
    return (a < 0) != (b < 0) ? (i128)(0 - q) : (i128)q;
}
static inline i128 w_isqrt(i128 v) {  // floor(sqrt(v)), 0 <= v < 2^127, exact
    u128 u = (u128)v;
    if (u < 2) return v;
    u128 r = (u128)sqrt((double)u);  // relative error ~2^-52: below 2^104 within a few units; above, one
    if (r == 0) r = 1;                // Newton step first
    if (u >> 104) r = (r + u / r) >> 1;
    while (r * r > u) r--;
    while ((r + 1) * (r + 1) <= u) r++;
    return (i128)r;
}
static inline i128 w_bitlen(i128 v) {
    u128 u = w_mag(v);
    uint64_t hi = (uint64_t)(u >> 64), lo = (uint64_t)u;
    return hi ? 128 - __builtin_clzll(hi) : lo ? 64 - __builtin_clzll(lo) : 0;
}
static inline i128 w_rshr(i128 v, i128 s) {
    if (s == 0) return v;
    if (s >= 128) return 0;
    return (v >> s) + ((v >> (s - 1)) & 1);
}
static int64_t w_wrap40(i128 x) {  // into the 40-trit int range, as tern ints wrap
    const i128 M = (i128)12157665459056928801ULL, H = 6078832729528464400LL;
    i128 r = x % M + H;
    r %= M;
    if (r < 0) r += M;
    return (int64_t)(r - H);
}
static void w_str(i128 v, char *out) {  // decimal
    char b[48];
    int k = 0;
    u128 u = w_mag(v);
    do b[k++] = (char)('0' + (int)(u % 10)), u /= 10;
    while (u);
    if (v < 0) *out++ = '-';
    while (k) *out++ = b[--k];
    *out = 0;
}

#define W_LOOP(E) for (int64_t i = 0; i < m; i++) { i128 a = A[i], b = B[i]; (void)b; R[i] = (E); } break;
static void w_ops(int64_t op, const i128 *A, const i128 *B, const i128 *C, i128 *R, int64_t m) {
    switch (op) {
        case OP_ADD: W_LOOP((i128)((u128)a + (u128)b))
        case OP_SUB: W_LOOP((i128)((u128)a - (u128)b))
        case OP_MUL: W_LOOP((i128)((u128)a * (u128)b))
        case OP_DIV: W_LOOP(w_bdiv(a, b))
        case OP_FDIV: W_LOOP(w_fdiv(a, b))
        case OP_MIN: W_LOOP(b < a ? b : a)
        case OP_MAX: W_LOOP(b > a ? b : a)
        case W_NEG: W_LOOP((i128)(0 - (u128)a))
        case W_ABS: W_LOOP(a < 0 ? (i128)(0 - (u128)a) : a)
        case W_SIGN: W_LOOP((a > 0) - (a < 0))
        case W_ISQRT: W_LOOP(w_isqrt(a))
        case W_BITLEN: W_LOOP(w_bitlen(a))
        case W_RSHR: W_LOOP(w_rshr(a, b))
        case W_SHL: W_LOOP(b >= 128 ? 0 : (i128)((u128)a << b))
        case W_WHERE: for (int64_t i = 0; i < m; i++) R[i] = A[i] ? B[i] : C[i]; break;
        case W_CAST: memcpy(R, A, sizeof(i128) * (size_t)m); break;
        case W_CMP + C_LT: W_LOOP(a < b)
        case W_CMP + C_LE: W_LOOP(a <= b)
        case W_CMP + C_GT: W_LOOP(a > b)
        case W_CMP + C_GE: W_LOOP(a >= b)
        case W_CMP + C_EQ: W_LOOP(a == b)
        default: W_LOOP(a != b)
    }
}
#undef W_LOOP

static void gather_w(int64_t d, const char *p, int64_t s, int64_t n, i128 *v) {  // n values, byte stride s
    switch (d) {
        case D_I128: if (s == 16) { memcpy(v, p, 16 * (size_t)n); return; } for (int64_t i = 0; i < n; i++) memcpy(v + i, p + i * s, 16); return;
        case D_I64: for (int64_t i = 0; i < n; i++) v[i] = *(const int64_t *)(p + i * s); return;
        case D_I32: for (int64_t i = 0; i < n; i++) v[i] = *(const int32_t *)(p + i * s); return;
        case D_I16: for (int64_t i = 0; i < n; i++) v[i] = *(const int16_t *)(p + i * s); return;
        default: for (int64_t i = 0; i < n; i++) v[i] = ld_w(d, p + i * s); return;
    }
}

static void seg_wide(const ew_t *j, const char **ip, char *opp, int64_t n) {
    int64_t k = j->rank ? j->rank - 1 : 0, os = j->rank ? j->out.st[k] : 0, st[3] = {0};
    for (int64_t x = 0; x < j->n_in; x++) st[x] = j->rank ? j->in[x].st[k] : 0;
    i128 v[3][SEG], r[SEG];
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG;
        for (int64_t x = 0; x < j->n_in; x++) gather_w(j->in[x].d, ip[x] + s0 * st[x], st[x], m, v[x]);
        for (int64_t x = j->n_in; x < 2; x++) memset(v[x], 0, sizeof(i128) * (size_t)m);
        w_ops(j->op, v[0], v[1], v[2], r, m);
        if (j->out.d == D_I128 && os == 16) memcpy(opp + s0 * os, r, 16 * (size_t)m);
        else for (int64_t i = 0; i < m; i++) st_w(j->out.d, opp + (s0 + i) * os, r[i]);
    }
}

// an op of up to three operands broadcast together, result dtype d
static tensor_t *wide(int64_t op, int64_t d, const char *what, const tensor_t *a, const tensor_t *b, const tensor_t *c) {
    ew_t j = {0};
    tensor_t mid = {0};
    const tensor_t *in[3] = {a, b, c};
    j.n_in = c ? 3 : b ? 2 : 1;
    mid.rank = a->rank;
    memcpy(mid.shape, a->shape, sizeof mid.shape);
    for (int64_t x = 1; x < j.n_in; x++) broadcast_shape(&mid, in[x], what, &mid.rank, mid.shape);
    j.rank = mid.rank;
    memcpy(j.shape, mid.shape, sizeof j.shape);
    tensor_t *o = new_like_shape(d, j.rank, j.shape);
    j.op = op;
    j.chunk = 512;  // (128-bit divisions and square roots: ~50 ns each)
    for (int64_t x = 0; x < j.n_in; x++) j.in[x] = operand(in[x], j.rank, j.shape);
    j.out = operand(o, j.rank, j.shape);
    j.seg = seg_wide;
    ew_run(&j);
    return o;
}

typedef struct { int64_t d; i128 v; int any; } wscan_t;
static void wscan_min(void *c, const char *p) { wscan_t *s = c; i128 v = ld_w(s->d, p); if (!s->any || v < s->v) s->v = v; s->any = 1; }
static i128 w_min_value(const tensor_t *t) { wscan_t s = {t->dtype, 0, 0}; for_each(t, wscan_min, &s); return s.v; }

static void wide_check_cast(int64_t s, int64_t d) {
    if ((s == D_I128 || d == D_I128) && (is_f(s) || is_f(d) || is_q(s) || is_q(d))) {
        char a[16], b[16];
        dname(s, a), dname(d, b);
        FAIL("cast(): int128 converts only to and from the integer dtypes (trit, int8 ... int64), got %s to %s", a, b);
    }
}

typedef struct { const tensor_t *a; tensor_t *o; int64_t op, n, rows, per; } wred_t;

static void wred_item(void *ctx, int64_t it) {  // rows [it * per, ...): each folded in index order
    const wred_t *j = ctx;
    const tensor_t *a = j->a;
    int64_t r0 = it * j->per, r1 = r0 + j->per < j->rows ? r0 + j->per : j->rows;
    int64_t es = esize(a->dtype), ls = a->stride[a->rank - 1] * es, oes = esize(j->o->dtype);
    for (int64_t row = r0; row < r1; row++) {
        const char *p = a->data;
        int64_t rest = row;
        for (int64_t d = a->rank - 2; d >= 0; d--) {
            p += (rest % a->shape[d]) * a->stride[d] * es;
            rest /= a->shape[d];
        }
        char *out = j->o->data + row * oes;
        if (j->op == 0 || j->op == 4) {
            u128 acc = 0;
            if (a->dtype == D_I64 && ls == 8) for (int64_t i = 0; i < j->n; i++) acc += (u128)(i128)((const int64_t *)p)[i];
            else for (int64_t i = 0; i < j->n; i++) acc += (u128)ld_w(a->dtype, p + i * ls);
            st_w(D_I128, out, (i128)acc);
        } else {
            i128 m = ld_w(a->dtype, p);
            int64_t k = 0;
            for (int64_t i = 1; i < j->n; i++) {
                i128 x = ld_w(a->dtype, p + i * ls);
                if (j->op == 2 ? x < m : x > m) m = x, k = i;
            }
            if (j->op == 3) *(int64_t *)out = k;
            else st_w(D_I128, out, m);
        }
    }
}

// tsum / tmax / tmin / targmax of an int128 tensor, and op 4: the exact sum of any integer tensor's rows
// into int128 (tsum(cast(x, "int128")) without the int128 copy)
static tensor_t *wide_reduce(const tensor_t *a, int64_t op) {
    int64_t n = a->shape[a->rank - 1];
    int64_t shape[TMAX] = {1}, rank = a->rank - 1;
    for (int64_t i = 0; i < rank; i++) shape[i] = a->shape[i];
    tensor_t *o = new_like_shape(op == 3 ? D_I64 : D_I128, rank ? rank : 1, shape);
    wred_t j = {a, o, op, n, o->size, 0};
    j.per = n ? (CHUNK + n - 1) / n : j.rows;
    if (j.per < 1) j.per = 1;
    if (j.rows) rt_kernel_par((j.rows + j.per - 1) / j.per, j.rows * (n + 1), &j, wred_item);
    return o;
}

// ---------------------------------------------------------------- scatter_add, rand32

typedef struct { char *o; const int64_t *idx; const char *src; int64_t k, w, d; } sc_t;

// columns [it * 256, ...) of every row, the indices in order (so float sums are a fixed left fold)
static void sc_item(void *ctx, int64_t it) {
    const sc_t *j = ctx;
    int64_t c0 = it * 256, c1 = c0 + 256 < j->w ? c0 + 256 : j->w;
    if (j->d == D_I64) {
        int64_t *o = (int64_t *)j->o;
        const int64_t *sv = (const int64_t *)j->src;
        for (int64_t i = 0; i < j->k; i++) {
            int64_t *row = o + j->idx[i] * j->w;
            const int64_t *x = sv + i * j->w;
            for (int64_t c = c0; c < c1; c++) row[c] = (int64_t)((uint64_t)row[c] + (uint64_t)x[c]);
        }
        return;
    }
    int64_t es = esize(j->d);
    for (int64_t i = 0; i < j->k; i++)
        for (int64_t c = c0; c < c1; c++) {
            char *p = j->o + (j->idx[i] * j->w + c) * es;
            st_f(j->d, p, ld_f(j->d, p) + ld_f(j->d, j->src + (i * j->w + c) * es));
        }
}

static void fmt_shape(char *out, size_t cap, const int64_t *s, int64_t r);
static const tensor_t *dense(const tensor_t *t);
static int64_t max_value(const tensor_t *t);

// scatter_add(t, idx, src): a copy of t with src's rows added at rows idx. Integers sum exactly in int64
// (wrapping) and are stored with the dtype's saturation once; floats add in index order.
tensor_t *rt_t_scatter_add(const tensor_t *t, const tensor_t *idx, const tensor_t *src) {
    ready(t, idx, src);  // an open GPU batch, pending results first
    if (is_f(idx->dtype)) FAIL("scatter_add(): indices must be an integer tensor");
    if (t->dtype == D_I128) FAIL("scatter_add() is not defined on int128 tensors");
    if (idx->dtype == D_I128) FAIL("scatter_add(): indices must be an integer tensor (not int128)");
    if (src->dtype != t->dtype) FAIL("scatter_add(): dtypes differ (convert with cast)");
    int64_t want[2 * TMAX], r = 0;
    for (int64_t i = 0; i < idx->rank; i++) want[r++] = idx->shape[i];
    for (int64_t i = 1; i < t->rank; i++) want[r++] = t->shape[i];
    if (r != src->rank || memcmp(want, src->shape, sizeof(int64_t) * (size_t)r)) {
        char a[160], b[160];
        fmt_shape(a, sizeof a, src->shape, src->rank);
        fmt_shape(b, sizeof b, want, r);
        FAIL("scatter_add(): src has shape %s, expected %s (shape(idx) + shape(t)[1..])", a, b);
    }
    int64_t n = t->shape[0];
    const tensor_t *ix = dense(rt_t_cast(idx, D_I64));
    if (ix->size) {
        int64_t lo = min_value(ix), hi = max_value(ix);
        if (lo < 0) FAIL("scatter_add(): index %lld out of range for length %lld", (long long)lo, (long long)n);
        if (hi >= n) FAIL("scatter_add(): index %lld out of range for length %lld", (long long)hi, (long long)n);
    }
    int64_t wd = is_f(t->dtype) ? t->dtype : D_I64;  // integers: exact int64 sums
    tensor_t *o = rt_t_cast(t, wd);                    // a fresh contiguous copy
    const tensor_t *sv = dense(wd == src->dtype ? src : rt_t_cast(src, wd));
    sc_t j = {o->data, (const int64_t *)ix->data, sv->data, ix->size, n ? o->size / n : 0, wd};
    if (j.w && j.k) rt_kernel_par((j.w + 255) / 256, j.k * j.w, &j, sc_item);
    return wd == t->dtype ? o : rt_t_cast(o, t->dtype);
}

// ---------------------------------------------------------------- take_wsum / scatter_wadd
// The sparse read and write of a triadic memory (examples/triadic_memory.tern): rows of a table weighted
// by integers, the table read in its own dtype in place (no gathered copy), sums exact in int64 (wrapping).

static void wsum_check(const char *name, const tensor_t *table, const tensor_t *idx, const tensor_t *w) {
    if (is_f(table->dtype) || table->dtype == D_I128 || table->rank != 2)
        FAIL("%s(): the table must be a rank-2 integer tensor (not int128)", name);
    if (is_f(idx->dtype) || idx->dtype == D_I128 || idx->rank != 2)
        FAIL("%s(): indices must be a rank-2 integer tensor (not int128)", name);
    if (is_f(w->dtype) || w->dtype == D_I128 || w->rank != 2)
        FAIL("%s(): weights must be a rank-2 integer tensor (not int128)", name);
    if (idx->shape[0] != w->shape[0] || idx->shape[1] != w->shape[1]) {
        char a[160], b[160];
        fmt_shape(a, sizeof a, idx->shape, idx->rank);
        fmt_shape(b, sizeof b, w->shape, w->rank);
        FAIL("%s(): indices %s and weights %s differ in shape", name, a, b);
    }
    int64_t n = table->shape[0];
    if (idx->size) {
        int64_t lo = min_value(idx), hi = max_value(idx);
        if (lo < 0) FAIL("%s(): index %lld out of range for length %lld", name, (long long)lo, (long long)n);
        if (hi >= n) FAIL("%s(): index %lld out of range for length %lld", name, (long long)hi, (long long)n);
    }
}

// TERN_DEVICE=gpu / auto: tern/metal/twsum.metal (tern/rt_metal.m), the same integers
int rt_gpu_route(int64_t work, int64_t min_work);
int rt_take_wsum_gpu(const void *tab, int64_t es, int64_t R, const int64_t *idx, const int64_t *w, int64_t B,
                     int64_t K, int64_t N, int64_t *out);
int rt_scatter_wadd_gpu(void *o, int64_t es, int64_t R, const int64_t *rows, const int64_t *start, const int64_t *pair,
                        int64_t U, const int64_t *w, const int64_t *src, int64_t B, int64_t K, int64_t N, int64_t lo,
                        int64_t hi);
#define GPU_MIN_WSUM ((int64_t)1 << 22)  // multiply-adds B * K * n under TERN_DEVICE=auto

typedef struct { int64_t *o; const char *tb; const int64_t *ix, *wv; int64_t k, n, d; } tw_t;

#define TW_ROW(T) { const T *x = (const T *)j->tb + r * j->n; \
    for (int64_t c = 0; c < j->n; c++) o[c] = (int64_t)((uint64_t)o[c] + uw * (uint64_t)(int64_t)x[c]); }

static void tw_item(void *ctx, int64_t b) {  // one output row: Σ_i w[b, i] · table[idx[b, i]]
    const tw_t *j = ctx;
    int64_t *o = j->o + b * j->n;
    for (int64_t i = 0; i < j->k; i++) {
        int64_t w = j->wv[b * j->k + i];
        if (!w) continue;
        int64_t r = j->ix[b * j->k + i];
        uint64_t uw = (uint64_t)w;
        switch (j->d) {
            case D_TRIT: case D_I8: TW_ROW(int8_t) break;
            case D_I16: TW_ROW(int16_t) break;
            case D_I64: TW_ROW(int64_t) break;
            default: TW_ROW(int32_t) break;
        }
    }
}

// take_wsum(table, idx, w): out[b] = Σ_i w[b, i] · table[idx[b, i]], an int64 (B, n) tensor
tensor_t *rt_t_take_wsum(const tensor_t *table, const tensor_t *idx, const tensor_t *w) {
    wsum_check("take_wsum", table, idx, w);
    int64_t b = idx->shape[0], k = idx->shape[1], n = table->shape[1], shape[2] = {b, n};
    tensor_t *o = t_new(D_I64, 2, shape, 1);
    const tensor_t *ix = dense(rt_t_cast(idx, D_I64)), *wv = dense(rt_t_cast(w, D_I64)), *tb = dense(table);
    if (b && n && k && rt_gpu_route(b * k * n, GPU_MIN_WSUM) &&
        rt_take_wsum_gpu(tb->data, esize(table->dtype), table->shape[0], (const int64_t *)ix->data,
                         (const int64_t *)wv->data, b, k, n, (int64_t *)o->data))
        return o;
    tw_t j = {(int64_t *)o->data, tb->data, (const int64_t *)ix->data, (const int64_t *)wv->data, k, n, table->dtype};
    if (b && n) rt_kernel_par(b, b * k * n + 1, &j, tw_item);
    return o;
}

typedef struct { char *o; const int64_t *rows, *start, *pair, *wv, *sv; int64_t n, k, d; } sw_t;

static void sw_item(void *ctx, int64_t u) {  // one touched row: t[r] + Σ w · src[b] over its (b, i), saturated once
    const sw_t *j = ctx;
    int64_t r = j->rows[u], es = esize(j->d), acc[256];
    char *orow = j->o + r * j->n * es;
    for (int64_t c0 = 0; c0 < j->n; c0 += 256) {
        int64_t m = j->n - c0 < 256 ? j->n - c0 : 256;
        for (int64_t c = 0; c < m; c++) acc[c] = ld_i(j->d, orow + (c0 + c) * es);
        for (int64_t q = j->start[u]; q < j->start[u + 1]; q++) {
            int64_t p = j->pair[q];
            uint64_t uw = (uint64_t)j->wv[p];
            const int64_t *x = j->sv + (p / j->k) * j->n + c0;
            for (int64_t c = 0; c < m; c++) acc[c] = (int64_t)((uint64_t)acc[c] + uw * (uint64_t)x[c]);
        }
        for (int64_t c = 0; c < m; c++) st_i(j->d, orow + (c0 + c) * es, acc[c]);
    }
}

// scatter_wadd(t, idx, w, src): a copy of t with w[b, i] · src[b] added to row idx[b, i] for every (b, i)
tensor_t *rt_t_scatter_wadd(const tensor_t *t, const tensor_t *idx, const tensor_t *w, const tensor_t *src) {
    wsum_check("scatter_wadd", t, idx, w);
    if (is_f(src->dtype) || src->dtype == D_I128 || src->rank != 2)
        FAIL("scatter_wadd(): src must be a rank-2 integer tensor (not int128)");
    int64_t b = idx->shape[0], k = idx->shape[1], n = t->shape[1], R = t->shape[0], want[2] = {b, n};
    if (src->shape[0] != b || src->shape[1] != n) {
        char a[160], c[160];
        fmt_shape(a, sizeof a, src->shape, src->rank);
        fmt_shape(c, sizeof c, want, 2);
        FAIL("scatter_wadd(): src has shape %s, expected %s (rows of idx, columns of t)", a, c);
    }
    tensor_t *o = rt_t_cast(t, t->dtype);  // a fresh contiguous copy
    int64_t np = b * k;
    if (!np || !n) return o;
    const tensor_t *ix = dense(rt_t_cast(idx, D_I64)), *wv = dense(rt_t_cast(w, D_I64)),
                   *sv = dense(rt_t_cast(src, D_I64));
    const int64_t *iv = (const int64_t *)ix->data;
    // group the (b, i) pairs by row (a stable counting sort), so rows are summed independently
    int64_t *cnt = calloc((size_t)R + 1, sizeof(int64_t)), *pair = malloc(sizeof(int64_t) * (size_t)np);
    int64_t *rows = malloc(sizeof(int64_t) * (size_t)np), *start = malloc(sizeof(int64_t) * ((size_t)np + 1));
    if (!cnt || !pair || !rows || !start) FAIL("scatter_wadd(): out of memory");
    for (int64_t p = 0; p < np; p++) cnt[iv[p] + 1]++;
    for (int64_t r = 0; r < R; r++) cnt[r + 1] += cnt[r];
    for (int64_t p = 0; p < np; p++) pair[cnt[iv[p]]++] = p;  // cnt[r] is now the end of row r
    int64_t u = 0, q = 0;
    for (int64_t r = 0; r < R; r++) {
        if (cnt[r] > q) { rows[u] = r; start[u++] = q; q = cnt[r]; }
    }
    start[u] = q;
    int64_t lo = t->dtype == D_TRIT ? -1 : t->dtype == D_I8 ? -128 : t->dtype == D_I16 ? -32768
               : t->dtype == D_I32 ? INT32_MIN : INT64_MIN;
    int64_t hi = t->dtype == D_TRIT ? 1 : t->dtype == D_I8 ? 127 : t->dtype == D_I16 ? 32767
               : t->dtype == D_I32 ? INT32_MAX : INT64_MAX;
    if (!(rt_gpu_route(np * n, GPU_MIN_WSUM) &&
          rt_scatter_wadd_gpu(o->data, esize(t->dtype), R, rows, start, pair, u, (const int64_t *)wv->data,
                              (const int64_t *)sv->data, b, k, n, lo, hi))) {
        sw_t j = {o->data, rows, start, pair, (const int64_t *)wv->data, (const int64_t *)sv->data, n, k, t->dtype};
        rt_kernel_par(u, np * n + 1, &j, sw_item);
    }
    free(cnt); free(pair); free(rows); free(start);
    return o;
}

// ---------------------------------------------------------------- topk
// topk(t, k): indices of the k largest elements of every last-axis row, largest first, equal values in index
// order (the top-p codes of examples/triadic_memory.tern: topk(abs(r), p)).

typedef struct { const char *a; int64_t *o; int64_t n, k, d; } tk_t;

typedef struct { int64_t v, i; } tk_pair;
static int tk_cmp(const void *x, const void *y) {
    const tk_pair *a = x, *b = y;
    if (a->v != b->v) return a->v > b->v ? -1 : 1;
    return a->i < b->i ? -1 : a->i > b->i;
}

static void tk_item(void *ctx, int64_t row) {
    const tk_t *j = ctx;
    int64_t es = esize(j->d), n = j->n, k = j->k;
    const char *p = j->a + row * n * es;
    int64_t *o = j->o + row * k;
    if (k <= 64) {  // a sorted list of the best k so far; an element enters only if strictly larger
        int64_t bv[64], bi[64], m = 0;
        for (int64_t c = 0; c < n; c++) {
            int64_t v = ld_i(j->d, p + c * es);
            if (m == k && v <= bv[m - 1]) continue;
            int64_t q = m < k ? m++ : k - 1;
            while (q > 0 && bv[q - 1] < v) { bv[q] = bv[q - 1]; bi[q] = bi[q - 1]; q--; }
            bv[q] = v;
            bi[q] = c;
        }
        for (int64_t q = 0; q < k; q++) o[q] = bi[q];
        return;
    }
    tk_pair *pr = malloc(sizeof(tk_pair) * (size_t)n);
    if (!pr) FAIL("topk(): out of memory");
    for (int64_t c = 0; c < n; c++) { pr[c].v = ld_i(j->d, p + c * es); pr[c].i = c; }
    qsort(pr, (size_t)n, sizeof(tk_pair), tk_cmp);
    for (int64_t q = 0; q < k; q++) o[q] = pr[q].i;
    free(pr);
}

tensor_t *rt_t_topk(const tensor_t *t, int64_t k) {
    if (is_f(t->dtype) || t->dtype == D_I128) FAIL("topk(): needs an integer tensor (not int128)");
    if (t->rank < 1) FAIL("topk(): needs a tensor of rank >= 1");
    int64_t n = t->shape[t->rank - 1], shape[TMAX];
    if (k < 0 || k > n) FAIL("topk(): k = %lld outside 0..%lld", (long long)k, (long long)n);
    memcpy(shape, t->shape, sizeof(int64_t) * (size_t)t->rank);
    shape[t->rank - 1] = k;
    tensor_t *o = t_new(D_I64, t->rank, shape, 0);
    int64_t rows = n ? t->size / n : 0;
    const tensor_t *a = dense(t);
    tk_t j = {a->data, (int64_t *)o->data, n, k, t->dtype};
    if (rows && k) rt_kernel_par(rows, rows * n * (k < 8 ? 1 : 2), &j, tk_item);
    return o;
}

typedef struct { int64_t *v, n; uint32_t key; } rnd_t;

static void rnd_item(void *ctx, int64_t it) {
    const rnd_t *j = ctx;
    int64_t lo = it * CHUNK, hi = lo + CHUNK < j->n ? lo + CHUNK : j->n;
    for (int64_t i = lo; i < hi; i++) j->v[i] = lowbias32((uint32_t)i + j->key);
}

// rand32(shape, seed, ctr): element i (row-major) = lowbias32((i + key) mod 2^32), key = prng_key(seed, ctr)
tensor_t *rt_t_rand32(const list_t *shape, int64_t seed, int64_t ctr) {
    int64_t s[TMAX];
    if (shape->len < 1 || shape->len > TMAX) FAIL("rand32(): the shape must be a list of 1..%d ints", TMAX);
    for (int64_t i = 0; i < shape->len; i++) {
        s[i] = shape->items[i];
        if (s[i] < 0) FAIL("rand32(): bad dimension %lld", (long long)s[i]);
    }
    tensor_t *o = t_new(D_I64, shape->len, s, 0);
    rnd_t j = {(int64_t *)o->data, o->size, prng_key(seed, ctr)};
    if (j.n) rt_kernel_par((j.n + CHUNK - 1) / CHUNK, j.n, &j, rnd_item);
    return o;
}

// rand32_at(idx, seed, ctr): rand32's stream at the given flat indices, element i = lowbias32((idx[i] + key) mod 2^32)
// (int64, idx's shape)
typedef struct { const char *a; int64_t *v, n, d; uint32_t key; } rnda_t;

static void rnda_item(void *ctx, int64_t it) {
    const rnda_t *j = ctx;
    int64_t lo = it * CHUNK, hi = lo + CHUNK < j->n ? lo + CHUNK : j->n, es = esize(j->d);
    for (int64_t i = lo; i < hi; i++) j->v[i] = lowbias32((uint32_t)ld_i(j->d, j->a + i * es) + j->key);
}

tensor_t *rt_t_rand32_at(const tensor_t *idx, int64_t seed, int64_t ctr) {
    ready(idx, NULL, NULL);
    if (is_f(idx->dtype) || idx->dtype == D_I128) FAIL("rand32_at(): indices must be an integer tensor (not int128)");
    if (idx->dtype == D_PTRIT) idx = rt_t_unpack(idx);
    tensor_t *o = t_new(D_I64, idx->rank, idx->shape, 0);
    const tensor_t *a = dense(idx);
    rnda_t j = {a->data, (int64_t *)o->data, o->size, a->dtype, prng_key(seed, ctr)};
    if (j.n) rt_kernel_par((j.n + CHUNK - 1) / CHUNK, j.n, &j, rnda_item);
    return o;
}

static void for_each(const tensor_t *t, void (*f)(void *ctx, const char *p), void *ctx) {
    int64_t idx[TMAX] = {0}, es = esize(t->dtype);
    if (!t->size) return;
    if (t->rank == 0) { f(ctx, t->data); return; }
    for (;;) {
        const char *p = t->data;
        for (int64_t d = 0; d < t->rank; d++) p += idx[d] * t->stride[d] * es;
        f(ctx, p);
        int64_t d = t->rank - 1;
        for (; d >= 0; d--) {
            if (++idx[d] < t->shape[d]) break;
            idx[d] = 0;
        }
        if (d < 0) return;
    }
}

typedef struct { int64_t d, v; int any; } scan_t;
static void scan_zero(void *c, const char *p) { scan_t *s = c; if (ld_i(s->d, p) == 0) s->any = 1; }
static void scan_nan(void *c, const char *p) { scan_t *s = c; if (isnan(ld_f(s->d, p))) s->any = 1; }
static void scan_min(void *c, const char *p) { scan_t *s = c; int64_t v = ld_i(s->d, p); if (!s->any || v < s->v) s->v = v; s->any = 1; }
static void scan_max(void *c, const char *p) { scan_t *s = c; int64_t v = ld_i(s->d, p); if (!s->any || v > s->v) s->v = v; s->any = 1; }
static int any_zero(const tensor_t *t) { scan_t s = {t->dtype, 0, 0}; for_each(t, scan_zero, &s); return s.any; }
static int any_nan(const tensor_t *t) { scan_t s = {t->dtype, 0, 0}; for_each(t, scan_nan, &s); return s.any; }
static int64_t min_value(const tensor_t *t) { scan_t s = {t->dtype, 0, 0}; for_each(t, scan_min, &s); return s.v; }
static int64_t max_value(const tensor_t *t) { scan_t s = {t->dtype, 0, 0}; for_each(t, scan_max, &s); return s.v; }

// a contiguous copy (or t itself if contiguous and not rank 0)
static const tensor_t *dense(const tensor_t *t) {
    if (contiguous(t)) return t;
    return rt_t_cast(t, t->dtype);
}

tensor_t *rt_t_contiguous(const tensor_t *t) { ready(t, NULL, NULL); return rt_t_cast(t, t->dtype); }

typedef struct { char *o; const tensor_t *idx, *tb; int64_t n, row, per; _Atomic int bad; } take_t;

static void take_item(void *ctx, int64_t it) {  // index elements [it * per, ...), in idx's row-major order
    take_t *j = ctx;
    const tensor_t *ix = j->idx;
    int64_t i0 = it * j->per, i1 = i0 + j->per < ix->size ? i0 + j->per : ix->size, row = j->row, n = j->n;
    int64_t r = ix->rank, last = ix->shape[r - 1], es = esize(ix->dtype), pos[TMAX] = {0}, rest = i0;
    for (int64_t d = r - 1; d >= 0; d--) pos[d] = rest % ix->shape[d], rest /= ix->shape[d];
    const char *tb = j->tb->data;
    char *o = j->o + i0 * row;
    for (int64_t i = i0; i < i1;) {
        const char *p = ix->data;
        for (int64_t d = 0; d < r; d++) p += pos[d] * ix->stride[d] * es;
        int64_t m = last - pos[r - 1] < i1 - i ? last - pos[r - 1] : i1 - i, st = ix->stride[r - 1] * es;
        for (int64_t k = 0; k < m; k++, o += row) {
            int64_t v = ld_i(ix->dtype, p + k * st);
            if (v < 0 || v >= n) { j->bad = 1; return; }
            if (row == 1) *o = tb[v];  // typed copies of small rows (lookup tables), memcpy of larger ones
            else if (row == 2) *(int16_t *)o = ((const int16_t *)tb)[v];
            else if (row == 4) *(int32_t *)o = ((const int32_t *)tb)[v];
            else if (row == 8) *(int64_t *)o = ((const int64_t *)tb)[v];
            else memcpy(o, tb + v * row, (size_t)row);
        }
        i += m;
        pos[r - 1] += m;
        for (int64_t d = r - 1; d > 0 && pos[d] >= ix->shape[d]; d--) pos[d] = 0, pos[d - 1]++;
    }
}

tensor_t *rt_t_take(const tensor_t *table, const tensor_t *idx) {
    ready(table, idx, NULL);  // an open GPU batch, pending results first
    if (is_f(idx->dtype) || idx->dtype == D_I128) FAIL("take(): indices must be an integer tensor (not int128)");
    if (idx->rank + table->rank - 1 > TMAX) FAIL("take(): result rank above %d", TMAX);
    int64_t n = table->shape[0];
    int64_t shape[TMAX], r = 0;
    for (int64_t i = 0; i < idx->rank; i++) shape[r++] = idx->shape[i];
    for (int64_t i = 1; i < table->rank; i++) shape[r++] = table->shape[i];
    tensor_t *o = new_like_shape(table->dtype, r, shape);
    const tensor_t *tb = dense(table);
    int64_t row = tb->size / (n ? n : 1) * esize(table->dtype);
    take_t j = {o->data, idx, tb, n, row, 0};
    j.per = 65536 / (row + 8) + 1;  // (work items from the shapes only; any split gives the same result)
    if (idx->size) rt_kernel_par((idx->size + j.per - 1) / j.per, idx->size * (row + 8), &j, take_item);
    if (j.bad) {  // the smallest index if one is negative, else the largest (the interpreter's message)
        int64_t lo = min_value(idx), hi = max_value(idx);
        FAIL("take(): index %lld out of range for length %lld", (long long)(lo < 0 ? lo : hi), (long long)n);
    }
    return o;
}

// ---------------------------------------------------------------- reductions over the last axis

typedef struct { const tensor_t *a; tensor_t *o; int64_t op, n, rows, per; } red_t;

static void red_item(void *ctx, int64_t it) {
    const red_t *j = ctx;
    const tensor_t *a = j->a;
    int64_t r0 = it * j->per, r1 = r0 + j->per < j->rows ? r0 + j->per : j->rows;
    int64_t es = esize(a->dtype), ls = a->stride[a->rank - 1] * es, oes = esize(j->o->dtype);
    for (int64_t row = r0; row < r1; row++) {
        const char *p = a->data;
        int64_t rest = row;
        for (int64_t d = a->rank - 2; d >= 0; d--) {
            p += (rest % a->shape[d]) * a->stride[d] * es;
            rest /= a->shape[d];
        }
        char *out = j->o->data + row * oes;
        if (is_f(a->dtype)) {
            if (j->op == 0) {  // left fold, rounded to the dtype at every step
                double acc = j->n ? ld_f(a->dtype, p) : 0.0;
                if (a->dtype == D_F32) for (int64_t i = 1; i < j->n; i++) acc = (float)(acc + ld_f(a->dtype, p + i * ls));
                else for (int64_t i = 1; i < j->n; i++) acc = acc + ld_f(a->dtype, p + i * ls);
                st_f(a->dtype, out, acc);
            } else {
                double m = ld_f(a->dtype, p);
                int64_t k = 0;
                for (int64_t i = 1; i < j->n; i++) {
                    double x = ld_f(a->dtype, p + i * ls);
                    if (j->op == 2 ? x < m : x > m) m = x, k = i;
                }
                if (j->op == 3) *(int64_t *)out = k;
                else st_f(a->dtype, out, m);
            }
        } else if (ls == es && j->n > 0 && j->op != 3 && a->dtype != D_TRIT && !is_q(a->dtype)) {
            // contiguous int8 .. int64 rows: typed loops (vectorized); the same sums / extremes
#define RED_ROW(T)                                                                                     \
    {                                                                                                  \
        const T *x = (const T *)p;                                                                     \
        if (j->op == 0) {                                                                              \
            uint64_t acc = 0;                                                                          \
            for (int64_t i = 0; i < j->n; i++) acc += (uint64_t)(int64_t)x[i];                         \
            *(int64_t *)out = (int64_t)acc;                                                            \
        } else {                                                                                       \
            T m = x[0];                                                                                \
            if (j->op == 1) for (int64_t i = 1; i < j->n; i++) m = x[i] > m ? x[i] : m;                \
            else for (int64_t i = 1; i < j->n; i++) m = x[i] < m ? x[i] : m;                           \
            st_i(a->dtype, out, (int64_t)m);                                                           \
        }                                                                                              \
    }
            switch (a->dtype) {
                case D_I8: RED_ROW(int8_t) break;
                case D_I16: RED_ROW(int16_t) break;
                case D_I32: RED_ROW(int32_t) break;
                default: RED_ROW(int64_t) break;
            }
#undef RED_ROW
        } else {
            if (j->op == 0) {
                uint64_t acc = 0;
                for (int64_t i = 0; i < j->n; i++) acc += (uint64_t)ld_i(a->dtype, p + i * ls);
                *(int64_t *)out = (int64_t)acc;
            } else {
                int64_t m = ld_i(a->dtype, p), k = 0;
                for (int64_t i = 1; i < j->n; i++) {
                    int64_t x = ld_i(a->dtype, p + i * ls);
                    if (j->op == 2 ? x < m : x > m) m = x, k = i;
                }
                if (j->op == 3) *(int64_t *)out = k;
                else st_i(a->dtype, out, m);
            }
        }
    }
}

static int64_t elem_slot(const tensor_t *t, const char *p);

// op: 0 sum, 1 max, 2 min, 3 argmax, 4 the sum into int128. Rank 1 returns the scalar slot; otherwise a tensor.
int64_t rt_t_reduce(const tensor_t *a, int64_t op) {
    ready(a, NULL, NULL);  // an open GPU batch, pending results first
    static const char *names[] = {"tsum", "tmax", "tmin", "targmax"};
    int64_t n = a->shape[a->rank - 1];
    if (op && op != 4 && n == 0) FAIL("%s() of an empty tensor", names[op]);
    if (a->dtype == D_I128 || op == 4) {  // int128, or the exact wide sum of an integer tensor
        tensor_t *o = wide_reduce(a, op);
        return a->rank == 1 ? elem_slot(o, o->data) : (int64_t)o;
    }
    int64_t od = op == 3 || (op == 0 && !is_f(a->dtype)) ? D_I64 : a->dtype;
    int64_t shape[TMAX] = {1}, rank = a->rank - 1;
    for (int64_t i = 0; i < rank; i++) shape[i] = a->shape[i];
    tensor_t *o = new_like_shape(od, rank ? rank : 1, shape);
    red_t j = {a, o, op, n, o->size, 0};
    j.per = n ? (CHUNK + n - 1) / n : j.rows;
    if (j.per < 1) j.per = 1;
    if (j.rows) rt_kernel_par((j.rows + j.per - 1) / j.per, j.rows * n, &j, red_item);
    if (rank == 0) return elem_slot(o, o->data);
    return (int64_t)o;
}

// ---------------------------------------------------------------- shape, views, elements

int64_t rt_t_len(const tensor_t *t) { return t->shape[0]; }

list_t *rt_t_shape(const tensor_t *t) {
    list_t *l = rt_list_new();
    for (int64_t i = 0; i < t->rank; i++) rt_list_push(l, t->shape[i]);
    return l;
}

static void fmt_shape(char *out, size_t cap, const int64_t *s, int64_t r) {
    size_t k = (size_t)snprintf(out, cap, "[");
    for (int64_t i = 0; i < r && k < cap; i++) k += (size_t)snprintf(out + k, cap - k, "%s%lld", i ? ", " : "", (long long)s[i]);
    if (k < cap) snprintf(out + k, cap - k, "]");
}

tensor_t *rt_t_reshape(const tensor_t *t, const list_t *dims) {
    int64_t s[TMAX], r = dims->len, known = 1, neg = -1;
    for (int64_t i = 0; i < r; i++) {
        s[i] = dims->items[i];
        if (s[i] == -1 && neg < 0) neg = i;
        else if (s[i] < 0) {
            char b[160];
            fmt_shape(b, sizeof b, s, i + 1);
            FAIL("reshape(): bad shape %s", b);
        } else known *= s[i];
    }
    if (neg >= 0) {
        if (known == 0 || t->size % known) goto bad;
        s[neg] = t->size / known;
        known *= s[neg];
    }
    if (known != t->size) goto bad;
    const tensor_t *c = dense(t);  // a view when contiguous
    tensor_t *v = t_view(c);
    v->rank = r;
    int64_t st = 1;
    for (int64_t i = r - 1; i >= 0; i--) {
        v->shape[i] = s[i];
        v->stride[i] = st;
        st *= s[i];
    }
    return v;
bad:;
    char a[160], b[160];
    fmt_shape(a, sizeof a, t->shape, t->rank);
    fmt_shape(b, sizeof b, (const int64_t *)dims->items, r);
    FAIL("reshape(): cannot reshape %s into %s", a, b);
    return NULL;
}

tensor_t *rt_t_transpose(const tensor_t *t, const list_t *perm) {
    tensor_t *v = t_view(t);
    for (int64_t i = 0; i < t->rank; i++) {
        int64_t p = perm ? -1 : t->rank - 1 - i;
        if (perm) {
            p = perm->items[i];
            int ok = p >= 0 && p < t->rank;
            for (int64_t k = 0; k < i && ok; k++) ok = perm->items[k] != p;
            if (!ok || perm->len != t->rank) FAIL("transpose(): not a permutation of the %lld axes", (long long)t->rank);
        }
        v->shape[i] = t->shape[p];
        v->stride[i] = t->stride[p];
    }
    return v;
}

static void check_index(int64_t i, int64_t n) {
    if (i < 0 || i >= n) FAIL("index %lld out of range for length %lld", (long long)i, (long long)n);
}

static int64_t w_wrap40(__int128 x);

static int64_t elem_slot(const tensor_t *t, const char *p) {
    if (is_f(t->dtype)) {
        double x = ld_f(t->dtype, p);
        int64_t b;
        memcpy(&b, &x, 8);
        return b;
    }
    if (t->dtype == D_I128) {
        i128 w;
        memcpy(&w, p, 16);
        return w_wrap40(w);
    }
    int64_t v = ld_i(t->dtype, p);
    return t->dtype == D_I64 ? rt_add(v, 0) : v;  // into the 40-trit range
}

int64_t rt_t_get(const tensor_t *t, int64_t i) {
    ready(t, NULL, NULL);  // an open GPU batch, pending results first
    check_index(i, t->shape[0]);
    if (t->dtype == D_PTRIT) return pk_elem(t, i);
    return elem_slot(t, t->data + i * t->stride[0] * esize(t->dtype));
}

tensor_t *rt_t_row(const tensor_t *t, int64_t i) {
    check_index(i, t->shape[0]);
    if (t->dtype == D_PTRIT) return pk_row(t, i);
    tensor_t *v = t_view(t);
    v->data = t->data + i * t->stride[0] * esize(t->dtype);
    v->rank = t->rank - 1;
    v->size = t->shape[0] ? t->size / t->shape[0] : 0;
    for (int64_t k = 0; k < v->rank; k++) v->shape[k] = t->shape[k + 1], v->stride[k] = t->stride[k + 1];
    return v;
}

tensor_t *rt_t_slice(const tensor_t *t, int64_t lo, int64_t hi) {
    if (lo < 0 || lo > hi || hi > t->shape[0])
        FAIL("slice %lld..%lld out of range for length %lld", (long long)lo, (long long)hi, (long long)t->shape[0]);
    if (t->dtype == D_PTRIT) return pk_slice(t, lo, hi);
    tensor_t *v = t_view(t);
    v->data = t->data + lo * t->stride[0] * esize(t->dtype);
    v->shape[0] = hi - lo;
    v->size = t->shape[0] ? t->size / t->shape[0] * (hi - lo) : 0;
    return v;
}

// t[i] = v (rank 1): v an int (a qN tensor stores it raw, saturating) or raw float bits
void rt_t_set(tensor_t *t, int64_t i, int64_t v, int64_t isf) {
    ready_w(t, NULL);  // an open GPU batch, pending results first
    check_index(i, t->shape[0]);
    if (t->dtype == D_PTRIT) return pk_set_elem(t, i, v);
    char *p = t->data + i * t->stride[0] * esize(t->dtype);
    if (isf) {
        double x;
        memcpy(&x, &v, 8);
        st_f(t->dtype, p, x);
    } else if (t->dtype == D_I128) {
        i128 w = v;
        memcpy(p, &w, 16);
    } else {
        st_i(t->dtype, p, v);
    }
    t->buf->version++;
}

void rt_t_setrow(tensor_t *t, int64_t i, const tensor_t *v) {
    ready_w(t, v);  // an open GPU batch, pending results first
    tensor_t *row = rt_t_row(t, i);
    if (t->dtype == D_PTRIT) return pk_assign(row, rt_t_unpack(v), "row assignment");
    ew_t j = {0};
    int64_t rank, shape[TMAX];
    broadcast_shape(row, v, "row assignment", &rank, shape);
    if (rank != row->rank || memcmp(shape, row->shape, sizeof(int64_t) * (size_t)rank)) {
        char a[160], b[160];
        fmt_shape(a, sizeof a, v->shape, v->rank);
        fmt_shape(b, sizeof b, row->shape, row->rank);
        FAIL("row assignment: shape %s does not fit %s", a, b);
    }
    const tensor_t *src = (v->buf == t->buf) ? rt_t_contiguous(v) : v;  // overlapping source: copy first
    if (t->dtype == D_I128) {
        j.rank = rank;
        memcpy(j.shape, shape, sizeof j.shape);
        j.n_in = 1;
        j.op = W_CAST;
        j.in[0] = operand(src, rank, shape);
        j.out = operand(row, rank, shape);
        j.seg = seg_wide;
        ew_run(&j);
        t->buf->version++;
        return;
    }
    j.rank = rank;
    memcpy(j.shape, shape, sizeof j.shape);
    j.n_in = 1;
    j.in[0] = operand(src, rank, shape);
    j.out = operand(row, rank, shape);
    j.seg = seg_cast;
    ew_run(&j);
    t->buf->version++;
}

int64_t rt_t_eq(const tensor_t *a, const tensor_t *b) {
    ready(a, b, NULL);  // an open GPU batch, pending results first
    if (a->rank != b->rank || memcmp(a->shape, b->shape, sizeof(int64_t) * (size_t)a->rank)) return -1;
    const tensor_t *x = dense(a), *y = dense(b);
    if (x->dtype == D_I128) return memcmp(x->data, y->data, 16 * (size_t)x->size) ? -1 : 1;
    for (int64_t i = 0; i < x->size; i++) {
        const char *p = x->data + i * esize(x->dtype), *q = y->data + i * esize(y->dtype);
        if (is_f(x->dtype) ? ld_f(x->dtype, p) != ld_f(y->dtype, q) : ld_i(x->dtype, p) != ld_i(y->dtype, q)) return -1;
    }
    return 1;
}

// ---------------------------------------------------------------- conversions with other values

// A packed trit matrix (tern/rt.c layout: idx[(block * groups + g) * 64 + row % 64] is the pattern
// (t0 + 1) + 3 (t1 + 1) + 9 (t2 + 1) of columns 3g .. 3g + 2) decoded into int8 rows
typedef struct { const trits_t *w; int8_t *o; int64_t per; } trit_dec_t;

static void trit_dec_item(void *ctx, int64_t it) {
    static const int8_t DIG[27][3] = {
        {-1, -1, -1}, {0, -1, -1}, {1, -1, -1}, {-1, 0, -1}, {0, 0, -1}, {1, 0, -1}, {-1, 1, -1}, {0, 1, -1}, {1, 1, -1},
        {-1, -1, 0},  {0, -1, 0},  {1, -1, 0},  {-1, 0, 0},  {0, 0, 0},  {1, 0, 0},  {-1, 1, 0},  {0, 1, 0},  {1, 1, 0},
        {-1, -1, 1},  {0, -1, 1},  {1, -1, 1},  {-1, 0, 1},  {0, 0, 1},  {1, 0, 1},  {-1, 1, 1},  {0, 1, 1},  {1, 1, 1}};
    const trit_dec_t *j = ctx;
    const trits_t *w = j->w;
    int64_t r0 = it * j->per, r1 = r0 + j->per < w->rows ? r0 + j->per : w->rows, cols = w->cols;
    for (int64_t r = r0; r < r1; r++) {
        const uint8_t *src = w->idx + (r / 64) * w->groups * 64 + r % 64;
        int8_t *o = j->o + r * cols;
        int64_t c = 0;
        for (; c + 3 <= cols; c += 3) {
            const int8_t *d = DIG[src[(c / 3) * 64]];
            o[c] = d[0], o[c + 1] = d[1], o[c + 2] = d[2];
        }
        for (; c < cols; c++) o[c] = DIG[src[(c / 3) * 64]][c % 3];
    }
}

// large int64 copies on all threads (tensor_of, to_ints: the trainer converts 1M-element vectors every step);
// returns whether some value is outside the 40-trit range (to_ints wraps those)
typedef struct { int64_t *dst; const int64_t *src; int64_t n; _Atomic int out; } copy_job;
#define COPY_PART ((int64_t)1 << 17)
static void copy_part(void *ctx, int64_t it) {
    copy_job *j = ctx;
    const int64_t M = 6078832729528464400LL;
    int64_t lo = it * COPY_PART, hi = lo + COPY_PART < j->n ? lo + COPY_PART : j->n, out = 0;
    for (int64_t i = lo; i < hi; i++) {
        j->dst[i] = j->src[i];
        out |= (j->src[i] > M) | (j->src[i] < -M);
    }
    if (out) j->out = 1;
}
static int par_copy(int64_t *dst, const int64_t *src, int64_t n) {
    copy_job j = {dst, src, n, 0};
    rt_kernel_par((n + COPY_PART - 1) / COPY_PART, n, &j, copy_part);
    return j.out;
}

tensor_t *rt_t_tensor_of(const void *v, int64_t kind) {
    if (kind == 0) {  // ints a queued op writes (an open GPU batch): finished first
        const ints_t *x = v;
        if (rt_batch_writes(x->v, x->v + (x->len ? x->len : 1)))
            rt_batch_sync_range(x->v, x->v + (x->len ? x->len : 1));
    } else {
        rt_batch_sync();
    }
    int64_t s[2];
    if (kind == 0) {  // ints
        const ints_t *x = v;
        s[0] = x->len;
        tensor_t *t = t_new(D_I64, 1, s, 0);
        par_copy((int64_t *)t->data, x->v, x->len);
        return t;
    }
    if (kind == 1) {  // floats
        const fvec_t *x = v;
        s[0] = x->len;
        tensor_t *t = t_new(D_F64, 1, s, 0);
        memcpy(t->data, x->v, sizeof(double) * (size_t)x->len);
        return t;
    }
    if (kind == 2) {  // trits: decoded straight from the packed layout, rows split over threads
        const trits_t *w = v;
        s[0] = w->rows, s[1] = w->cols;
        tensor_t *t = t_new(D_TRIT, 2, s, 0);
        trit_dec_t j = {w, (int8_t *)t->data, 64 * (1 + 65536 / (64 * (w->cols + 1)))};
        if (w->rows && w->cols) rt_kernel_par((w->rows + j.per - 1) / j.per, w->rows * w->cols, &j, trit_dec_item);
        return t;
    }
    const tvec_t *x = v;  // tvec
    s[0] = x->len;
    tensor_t *t = t_new(D_TRIT, 1, s, 0);
    for (int64_t i = 0; i < x->len; i++) ((int8_t *)t->data)[i] = (int8_t)rt_tvec_get(x, i);
    return t;
}

ints_t *rt_t_to_ints(const tensor_t *t) {
    ready(t, NULL, NULL);  // an open GPU batch, pending results first
    if (t->dtype == D_I128) FAIL("to_ints() is not defined on int128 tensors");
    const tensor_t *c = dense(t);  // t itself when contiguous
    ints_t *x = rt_alloc_atomic(sizeof *x + sizeof(int64_t) * (size_t)(c->size ? c->size : 1));
    x->len = c->size;
    x->v = (int64_t *)(x + 1);
    int64_t n = c->size, *o = x->v;
    switch (c->dtype) {  // widening loops the compiler vectorizes
        case D_TRIT: case D_I8: for (int64_t i = 0; i < n; i++) o[i] = ((const int8_t *)c->data)[i]; break;
        case D_I16: for (int64_t i = 0; i < n; i++) o[i] = ((const int16_t *)c->data)[i]; break;
        case D_I64: {  // int64 values beyond the 40-trit range wrap into it, as tern ints do
            const int64_t *s = (const int64_t *)c->data, M = 6078832729528464400LL;
            int64_t out = par_copy(o, s, n);
            if (out)
                for (int64_t i = 0; i < n; i++)
                    if (s[i] > M || s[i] < -M) o[i] = rt_add(s[i], 0);
            break;
        }
        default: for (int64_t i = 0; i < n; i++) o[i] = ((const int32_t *)c->data)[i]; break;  // int32, qN (raw)
    }
    return x;
}

fvec_t *rt_t_to_floats(const tensor_t *t) {
    ready(t, NULL, NULL);  // an open GPU batch, pending results first
    tensor_t *c = rt_t_cast(t, D_F64);
    fvec_t *x = rt_alloc_atomic(sizeof *x + sizeof(double) * (size_t)(c->size ? c->size : 1));
    x->len = c->size;
    x->v = (double *)(x + 1);
    memcpy(x->v, c->data, sizeof(double) * (size_t)c->size);
    return x;
}

// to_trits of a rank-1 trit / ptrit tensor: a new tvec (two bit planes, rt_tvec.c)
static tvec_t *to_tvec(const tensor_t *t) {
    if (t->dtype == D_PTRIT) t = rt_t_unpack(t);
    const tensor_t *c = dense(t);
    const int8_t *d = (const int8_t *)c->data;
    tvec_t *v = rt_tvec_zeros(c->size);
    for (int64_t i = 0; i < c->size; i++) {
        if (d[i] > 0) v->p[i >> 6] |= 1ULL << (i & 63);
        if (d[i] < 0) v->n[i >> 6] |= 1ULL << (i & 63);
    }
    return v;
}

void *rt_t_to_trits(const tensor_t *t) {  // a trits matrix (rank 2) or a tvec (rank 1)
    ready(t, NULL, NULL);  // an open GPU batch, pending results first
    if (t->rank == 1) return to_tvec(t);
    if (t->dtype == D_PTRIT) {
        if (pk_whole(t)) return t->buf->pk;  // the matrix itself: shared, as packed(w) is
        t = rt_t_unpack(t);
    }
    const tensor_t *c = dense(t);
    return rt_trits_from_i8((const int8_t *)c->data, c->shape[0], c->shape[1]);
}

// ---------------------------------------------------------------- printing

#define SHOW_MAX 64

static void print_rec(const tensor_t *t, const char *p, int64_t d) {
    int64_t es = esize(t->dtype);
    if (d == t->rank) {
        if (is_f(t->dtype)) {
            double x = ld_f(t->dtype, p);
            int64_t b;
            memcpy(&b, &x, 8);
            rt_print_float(b);
        } else if (t->dtype == D_I128) {
            char b[48];
            i128 w;
            memcpy(&w, p, 16);
            w_str(w, b);
            fputs(b, stdout);
        } else {
            printf("%lld", (long long)ld_i(t->dtype, p));
        }
        return;
    }
    putchar('[');
    for (int64_t i = 0; i < t->shape[d]; i++) {
        if (i) fputs(", ", stdout);
        print_rec(t, p + i * t->stride[d] * es, d + 1);
    }
    putchar(']');
}

void rt_t_print(const tensor_t *t) {
    ready(t, NULL, NULL);  // an open GPU batch, pending results first
    char name[16], shape[200];
    dname(t->dtype, name);
    t = rt_t_unpack(t);  // ptrit: its trits
    fmt_shape(shape, sizeof shape, t->shape, t->rank);
    if (t->size > SHOW_MAX) {
        printf("<tensor %s %s>", name, shape);
        return;
    }
    printf("<tensor %s %s: ", name, shape);
    print_rec(t, t->data, 0);
    putchar('>');
}

// ---------------------------------------------------------------- matmul

// The packed (kernel layout) copy of the 2-D trit view m, cached on its buffer.
static trits_t *packed(const tensor_t *m) {
    tbuf_t *b = m->buf;
    if (b->pk && b->pk_data == m->data && b->pk_rows == m->shape[0] && b->pk_cols == m->shape[1] &&
        b->pk_rs == m->stride[0] && b->pk_cs == m->stride[1] && b->pk_version == b->version)
        return b->pk;
    const tensor_t *c = dense(m);
    trits_t *w = rt_trits_from_i8((const int8_t *)c->data, m->shape[0], m->shape[1]);
    b->pk = w;
    b->pk_data = m->data;
    b->pk_rows = m->shape[0], b->pk_cols = m->shape[1], b->pk_rs = m->stride[0], b->pk_cs = m->stride[1];
    b->pk_version = b->version;
    return w;
}

static ints_t *as_ints(const tensor_t *x) {  // a rank-1 or rank-2 (rows back to back) int view as ints_t
    const tensor_t *c = dense(x);
    ints_t *v = rt_alloc_atomic(sizeof *v + sizeof(int64_t) * (size_t)(c->size ? c->size : 1));
    v->len = c->size;
    v->v = (int64_t *)(v + 1);
    for (int64_t i = 0; i < c->size; i++) v->v[i] = ld_i(c->dtype, c->data + i * esize(c->dtype));
    return v;
}

static tensor_t *from_ints(const ints_t *y, int64_t rank, const int64_t *shape) {  // wraps y's data (no copy)
    tensor_t *t = rt_alloc(sizeof *t);
    t->dtype = D_I64;
    t->rank = rank;
    t->buf = rt_alloc(sizeof(tbuf_t));
    t->data = (char *)y->v;
    int64_t s = 1;
    for (int64_t i = rank - 1; i >= 0; i--) t->shape[i] = shape[i], t->stride[i] = s, s *= shape[i];
    t->size = s;
    return t;
}

// ---------------------------------------------------------------- packed trits (ptrit)
//
// A ptrit tensor stores its trits in the matmul kernels' layout: a trits_t (tern/rt.c, built by the same
// rules as trits_from), byte idx[((r / 64) * groups + c / 3) * 64 + r % 64] = 13 + t[r][3g] + 3 t[r][3g + 1]
// + 9 t[r][3g + 2] (rows interleaved in blocks of 64, 3 trits per byte), held in buf->pk; data = pk->idx.
// So `@` hands the matrix to the T-MAC / NEON / Metal kernels as it is, and the builtins that take trits
// (to_trits, packed) share it. A tensor is a rank-1 or rank-2 window of that matrix: axis k runs along the
// matrix rows when stride[k] == PK_ROW, along its columns when PK_COL, starting at matrix element
// (PK_R0, PK_C0) (the last two stride slots, unused at rank <= 2). Index, slice and transpose are views
// (generic transpose permutes stride[0..1] and keeps the origin). Every operation that is not layout-aware
// gets the ptrit operand decoded into a fresh trit tensor first (rt_t_unpack, inserted by the compiler:
// tern/tensor_types.py PTRIT_AWARE).
#define PK_ROW 1
#define PK_COL 2
#define PK_R0(t) ((t)->stride[TMAX - 2])
#define PK_C0(t) ((t)->stride[TMAX - 1])

ints_t *rt_matvec_t(const trits_t *w, const ints_t *e);  // tern/rt_train.c: W^T e per token, no repacking

static const int PK_P3[3] = {1, 3, 9};
static inline uint8_t *pk_byte(const trits_t *w, int64_t r, int64_t c) {
    return w->idx + ((r >> 6) * w->groups + c / 3) * 64 + (r & 63);
}
static inline int pk_digit(const trits_t *w, int64_t r, int64_t c) { return *pk_byte(w, r, c) / PK_P3[c % 3] % 3 - 1; }
static inline void pk_put(const trits_t *w, int64_t r, int64_t c, int v) {
    uint8_t *b = pk_byte(w, r, c);
    *b = (uint8_t)(*b + (v - (*b / PK_P3[c % 3] % 3 - 1)) * PK_P3[c % 3]);
}
static inline void pk_at(const tensor_t *t, int64_t i, int64_t j, int64_t *r, int64_t *c) {  // element (i[, j])
    *r = PK_R0(t), *c = PK_C0(t);
    if (t->stride[0] == PK_ROW) *r += i;
    else *c += i;
    if (t->rank == 2) {
        if (t->stride[1] == PK_ROW) *r += j;
        else *c += j;
    }
}
static int pk_whole(const tensor_t *t) {  // the whole matrix, not transposed
    const trits_t *w = t->buf->pk;
    return t->rank == 2 && !PK_R0(t) && !PK_C0(t) && t->stride[0] == PK_ROW && t->shape[0] == w->rows &&
           t->shape[1] == w->cols;
}
// the trits_t storage of a whole (untransposed) ptrit matrix, else NULL (tern/rt_tensor_gpu.c)
trits_t *rt_t_ptrits(const tensor_t *t) { return t->dtype == D_PTRIT && pk_whole(t) ? t->buf->pk : NULL; }

static int pk_whole_t(const tensor_t *t) {  // the whole matrix transposed
    const trits_t *w = t->buf->pk;
    return t->rank == 2 && !PK_R0(t) && !PK_C0(t) && t->stride[0] == PK_COL && t->shape[0] == w->cols &&
           t->shape[1] == w->rows;
}

static trits_t *pk_new(int64_t rows, int64_t cols) {  // all zero trits
    trits_t *w = rt_alloc(sizeof *w);
    w->rows = rows, w->cols = cols, w->blocks = (rows + 63) / 64, w->groups = (cols + 11) / 12 * 4;
    size_t size = (size_t)(w->blocks * w->groups * 64);
    w->idx = rt_alloc_atomic(size ? size : 1);
    memset(w->idx, 13, size);
    return w;
}

static tensor_t *pk_wrap(trits_t *w) {
    tensor_t *t = rt_alloc(sizeof *t);
    t->dtype = D_PTRIT, t->rank = 2, t->size = w->rows * w->cols;
    t->shape[0] = w->rows, t->shape[1] = w->cols, t->stride[0] = PK_ROW, t->stride[1] = PK_COL;
    PK_R0(t) = PK_C0(t) = 0;
    t->buf = rt_alloc(sizeof(tbuf_t));
    t->buf->pk = w;
    t->data = (char *)w->idx;
    return t;
}

// packed(w): the ptrit tensor over w's own storage
tensor_t *rt_t_packed(trits_t *w) { return pk_wrap(w); }

// encode dense row-major trits s (rows x cols) into the whole matrix w, rows split over threads
typedef struct { const trits_t *w; const int8_t *s; int64_t per; } pk_enc_t;
static void pk_enc_item(void *ctx, int64_t it) {
    const pk_enc_t *j = ctx;
    const trits_t *w = j->w;
    int64_t r0 = it * j->per, r1 = r0 + j->per < w->rows ? r0 + j->per : w->rows, cols = w->cols;
    for (int64_t r = r0; r < r1; r++) {
        uint8_t *dst = w->idx + (r / 64) * w->groups * 64 + r % 64;
        const int8_t *s = j->s + r * cols;
        int64_t c = 0;
        for (; c + 3 <= cols; c += 3) dst[(c / 3) * 64] = (uint8_t)(13 + s[c] + 3 * s[c + 1] + 9 * s[c + 2]);
        if (c < cols) {
            int v = 13;
            for (int k = 0; c + k < cols; k++) v += s[c + k] * PK_P3[k];
            dst[(c / 3) * 64] = (uint8_t)v;
        }
    }
}
static void pk_encode(const trits_t *w, const int8_t *s) {
    pk_enc_t j = {w, s, 64 * (1 + 65536 / (64 * (w->cols + 1)))};
    if (w->rows && w->cols) rt_kernel_par((w->rows + j.per - 1) / j.per, w->rows * w->cols, &j, pk_enc_item);
}

// a ptrit operand as the trit tensor the other operations read (a fresh copy); any other tensor as it is
tensor_t *rt_t_unpack(const tensor_t *t) {
    ready(t, NULL, NULL);  // an open GPU batch, pending results first
    if (t->dtype != D_PTRIT) return (tensor_t *)t;
    const trits_t *w = t->buf->pk;
    if (pk_whole(t) || pk_whole_t(t)) {
        int64_t s[2] = {w->rows, w->cols};
        tensor_t *o = t_new(D_TRIT, 2, s, 0);
        trit_dec_t j = {w, (int8_t *)o->data, 64 * (1 + 65536 / (64 * (w->cols + 1)))};
        if (w->rows && w->cols) rt_kernel_par((w->rows + j.per - 1) / j.per, w->rows * w->cols, &j, trit_dec_item);
        return pk_whole(t) ? o : rt_t_contiguous(rt_t_transpose(o, NULL));
    }
    tensor_t *o = t_new(D_TRIT, t->rank, t->shape, 0);
    int8_t *d = (int8_t *)o->data;
    int64_t n0 = t->shape[0], n1 = t->rank == 2 ? t->shape[1] : 1, r, c;
    for (int64_t i = 0; i < n0; i++)
        for (int64_t k = 0; k < n1; k++) {
            pk_at(t, i, k, &r, &c);
            d[i * n1 + k] = (int8_t)pk_digit(w, r, c);
        }
    return o;
}

// cast(a, "ptrit"): a new packed matrix (rank 1: one row) of a's values saturated to trits
static int dense_i8_trits(const tensor_t *a) {
    if (a->dtype != D_I8 || !contiguous(a)) return 0;
    const int8_t *v = (const int8_t *)a->data;
    for (int64_t i = 0; i < a->size; i++)
        if ((unsigned)(v[i] + 1) > 2) return 0;
    return 1;
}

static tensor_t *pk_pack(const tensor_t *a, const char *what) {
    if (a->rank < 1 || a->rank > 2) FAIL("%s: a ptrit tensor has rank 1 or 2, got %lld", what, (long long)a->rank);
    // An already-ternary int8 checkpoint needs no full-size saturation copy.
    // Other values and strided inputs retain the existing cast path.
    const tensor_t *c = a->dtype == D_TRIT ? dense(a) : dense_i8_trits(a) ? a : rt_t_cast(a, D_TRIT);
    trits_t *w = pk_new(a->rank == 2 ? a->shape[0] : 1, a->shape[a->rank - 1]);
    pk_encode(w, (const int8_t *)c->data);
    tensor_t *t = pk_wrap(w);
    if (a->rank == 1) t->rank = 1, t->shape[0] = w->cols, t->stride[0] = PK_COL;
    return t;
}

static void fit_check(const tensor_t *dst, const tensor_t *v, const char *what) {  // v broadcasts to dst's shape
    int ok = v->rank <= dst->rank;
    for (int64_t i = 0; ok && i < v->rank; i++) {
        int64_t n = v->shape[v->rank - 1 - i];
        ok = n == 1 || n == dst->shape[dst->rank - 1 - i];
    }
    if (!ok) {
        char a[160], b[160];
        fmt_shape(a, sizeof a, v->shape, v->rank);
        fmt_shape(b, sizeof b, dst->shape, dst->rank);
        FAIL("%s: shape %s does not fit %s", what, a, b);
    }
}

// dst's elements = v (broadcast, cast to dst's dtype: saturating) in place; dst is not ptrit
static void copy_into(tensor_t *dst, const tensor_t *v, const char *what) {
    fit_check(dst, v, what);
    const tensor_t *src = (v->buf == dst->buf) ? rt_t_contiguous(v) : v;  // overlapping source: copy first
    ew_t j = {0};
    j.rank = dst->rank;
    memcpy(j.shape, dst->shape, sizeof j.shape);
    j.n_in = 1;
    j.in[0] = operand(src, j.rank, j.shape);
    j.out = operand(dst, j.rank, j.shape);
    j.seg = seg_cast;
    if (src->dtype == D_I128 || dst->dtype == D_I128) {
        wide_check_cast(src->dtype, dst->dtype);
        j.op = W_CAST;
        j.chunk = 512;
        j.seg = seg_wide;
    }
    ew_run(&j);
    dst->buf->version++;
}

// the same into a ptrit view (v: trit values, already decoded)
static void pk_assign(tensor_t *t, const tensor_t *v, const char *what) {
    fit_check(t, v, what);
    if (pk_whole(t) && v->dtype == D_TRIT && v->rank == 2 && v->shape[0] == t->shape[0] && v->shape[1] == t->shape[1] &&
        contiguous(v)) {  // the whole matrix from dense trits: encoded straight from them
        pk_encode(t->buf->pk, (const int8_t *)v->data);
        t->buf->version++;
        return;
    }
    tensor_t *full = t_new(D_TRIT, t->rank, t->shape, 0);
    copy_into(full, v, what);
    const trits_t *w = t->buf->pk;
    const int8_t *s = (const int8_t *)full->data;
    if (pk_whole(t)) {
        pk_encode(w, s);
    } else {
        int64_t n0 = t->shape[0], n1 = t->rank == 2 ? t->shape[1] : 1, r, c;
        for (int64_t i = 0; i < n0; i++)
            for (int64_t k = 0; k < n1; k++) {
                pk_at(t, i, k, &r, &c);
                pk_put(w, r, c, s[i * n1 + k]);
            }
    }
    t->buf->version++;
}

// assign(dst, src): src (a tensor, or a rank-0 one made from a scalar) written into dst in place
void rt_t_assign(tensor_t *dst, const tensor_t *src) {
    ready_w(dst, src);  // an open GPU batch, pending results first
    if (src->dtype == D_PTRIT) src = rt_t_unpack(src);
    if (dst->dtype == D_PTRIT) pk_assign(dst, src->dtype == D_TRIT ? src : rt_t_cast(src, D_TRIT), "assign()");
    else copy_into(dst, src, "assign()");
}

// views of a ptrit tensor (rt_t_row / rt_t_slice call these)
static tensor_t *pk_row(const tensor_t *t, int64_t i) {
    tensor_t *v = t_view(t);
    if (t->stride[0] == PK_ROW) PK_R0(v) += i;
    else PK_C0(v) += i;
    v->rank = 1, v->shape[0] = t->shape[1], v->stride[0] = t->stride[1], v->size = t->shape[1];
    return v;
}
static tensor_t *pk_slice(const tensor_t *t, int64_t lo, int64_t hi) {
    tensor_t *v = t_view(t);
    if (t->stride[0] == PK_ROW) PK_R0(v) += lo;
    else PK_C0(v) += lo;
    v->shape[0] = hi - lo;
    v->size = (hi - lo) * (t->rank == 2 ? t->shape[1] : 1);
    return v;
}

static int64_t pk_elem(const tensor_t *t, int64_t i) {  // element i of a rank-1 ptrit view
    int64_t r, c;
    pk_at(t, i, 0, &r, &c);
    return pk_digit(t->buf->pk, r, c);
}
static void pk_set_elem(tensor_t *t, int64_t i, int64_t v) {
    int64_t r, c;
    pk_at(t, i, 0, &r, &c);
    pk_put(t->buf->pk, r, c, (int)clampi(v, -1, 1));
    t->buf->version++;
}

// ptrit as an operand of a fused pass (opnd_t): read (gather_pk) and written (scatter_pk) in place
static int8_t PK_DIG[27][3];  // digit k of byte b (b = 13 + t0 + 3 t1 + 9 t2)
static uint32_t PK_DIG4[27];  // the three digits of byte b as int8 bytes 0..2
static void pk_dig_init(void) {  // (on the calling thread, before any pass reads the tables)
    static _Atomic int done;
    if (done) return;
    for (int b = 0; b < 27; b++) {
        PK_DIG[b][0] = (int8_t)(b % 3 - 1), PK_DIG[b][1] = (int8_t)(b / 3 % 3 - 1), PK_DIG[b][2] = (int8_t)(b / 9 - 1);
        PK_DIG4[b] = (uint32_t)(uint8_t)PK_DIG[b][0] | (uint32_t)(uint8_t)PK_DIG[b][1] << 8 | (uint32_t)(uint8_t)PK_DIG[b][2] << 16;
    }
    done = 1;
}

static opnd_t pk_operand(const tensor_t *t, int64_t rank) {
    pk_dig_init();
    opnd_t o = {(const char *)(uintptr_t)((uint64_t)PK_R0(t) << 32 | (uint64_t)PK_C0(t)), {0}, D_PTRIT, 0, t->buf->pk};
    for (int64_t d = 0; d < rank; d++) {
        int64_t it = d - (rank - t->rank);
        if (it >= 0 && t->shape[it] != 1) o.st[d] = t->stride[it] == PK_ROW ? (int64_t)1 << 32 : 1;
    }
    return o;
}

// n trits from the element at virtual pointer p, step s (0, 1: along a row, 2^32: along a column)
static void gather_pk(const opnd_t *o, const char *p, int64_t s, int64_t n, int64_t *v) {
    const trits_t *w = o->pk;
    int64_t r = (int64_t)((uintptr_t)p >> 32), c = (int64_t)((uintptr_t)p & 0xFFFFFFFFu);
    if (s == 0) {
        int64_t x = PK_DIG[*pk_byte(w, r, c)][c % 3];
        for (int64_t i = 0; i < n; i++) v[i] = x;
    } else if (s == 1) {  // along a row: one byte per 3 columns, 64 bytes apart
        const uint8_t *q = w->idx + (r >> 6) * w->groups * 64 + (r & 63);
        int64_t i = 0;
        for (; i < n && (c + i) % 3; i++) v[i] = PK_DIG[q[(c + i) / 3 * 64]][(c + i) % 3];
        const uint8_t *b = q + (c + i) / 3 * 64;
        for (; i + 3 <= n; i += 3, b += 64) {
            const int8_t *d = PK_DIG[*b];
            v[i] = d[0], v[i + 1] = d[1], v[i + 2] = d[2];
        }
        for (; i < n; i++) v[i] = PK_DIG[q[(c + i) / 3 * 64]][(c + i) % 3];
    } else {  // along a column: digit c % 3 of consecutive bytes in each block of 64 rows
        const uint8_t *q = w->idx + c / 3 * 64;
        const int8_t *dg = &PK_DIG[0][c % 3];
        int64_t bs = w->groups * 64;
        for (int64_t i = 0; i < n; i++) v[i] = dg[3 * q[((r + i) >> 6) * bs + ((r + i) & 63)]];
    }
}

// n trits (v, saturated to -1..1) written in place from the element at virtual pointer p, step s (as gather_pk).
// A byte holds 3 trits of one matrix row: callers give each byte to one thread (fused passes: whole rows of a
// view whose last axis runs along the matrix rows' columns, fz_needs_rows), and write a partly covered byte
// digit by digit (read-modify-write), so the other trits of it are kept.
static void scatter_pk(const opnd_t *o, char *p, int64_t s, int64_t n, const int64_t *v) {
    const trits_t *w = o->pk;
    int64_t r = (int64_t)((uintptr_t)p >> 32), c = (int64_t)((uintptr_t)p & 0xFFFFFFFFu);
#define PK_T(x) ((x) > 0 ? 1 : (x) < 0 ? -1 : 0)
    if (s == 1) {
        uint8_t *q = w->idx + (r >> 6) * w->groups * 64 + (r & 63);
        int64_t i = 0;
        for (; i < n && (c + i) % 3; i++) {
            uint8_t *b = q + (c + i) / 3 * 64;
            int k = (int)((c + i) % 3);
            *b = (uint8_t)(*b + (PK_T(v[i]) - PK_DIG[*b][k]) * PK_P3[k]);
        }
        uint8_t *b = q + (c + i) / 3 * 64;
        for (; i + 3 <= n; i += 3, b += 64) *b = (uint8_t)(13 + PK_T(v[i]) + 3 * PK_T(v[i + 1]) + 9 * PK_T(v[i + 2]));
        for (int k = 0; i < n; i++, k++) *b = (uint8_t)(*b + (PK_T(v[i]) - PK_DIG[*b][k]) * PK_P3[k]);
    } else {  // along a column (or one element): digit c % 3 of each byte
        for (int64_t i = 0; i < n; i++) {
            int64_t rr = r + (s ? i : 0);
            uint8_t *b = pk_byte(w, rr, c);
            int k = (int)(c % 3);
            *b = (uint8_t)(*b + (PK_T(v[i]) - PK_DIG[*b][k]) * PK_P3[k]);
        }
    }
#undef PK_T
}

// The same into / from int8 rows (the fused kernels' rows, fz_seg_k): along a row, a byte's three digits are
// one 4-byte write from PK_DIG4 (the row has room for the byte after the last element)
static void gather_pk8(const opnd_t *o, const char *p, int64_t s, int64_t n, int8_t *v) {
    const trits_t *w = o->pk;
    int64_t r = (int64_t)((uintptr_t)p >> 32), c = (int64_t)((uintptr_t)p & 0xFFFFFFFFu);
    if (s != 1) {
        int64_t t[SEG];
        gather_pk(o, p, s, n, t);
        for (int64_t i = 0; i < n; i++) v[i] = (int8_t)t[i];
        return;
    }
    const uint8_t *q = w->idx + (r >> 6) * w->groups * 64 + (r & 63);
    int64_t i = 0;
    for (; i < n && (c + i) % 3; i++) v[i] = PK_DIG[q[(c + i) / 3 * 64]][(c + i) % 3];
    const uint8_t *b = q + (c + i) / 3 * 64;
    for (; i + 3 <= n; i += 3, b += 64) memcpy(v + i, &PK_DIG4[*b], 4);
    for (; i < n; i++) v[i] = PK_DIG[q[(c + i) / 3 * 64]][(c + i) % 3];
}
static void scatter_pk8(const opnd_t *o, char *p, int64_t s, int64_t n, const int8_t *v) {  // v: trits
    const trits_t *w = o->pk;
    int64_t r = (int64_t)((uintptr_t)p >> 32), c = (int64_t)((uintptr_t)p & 0xFFFFFFFFu);
    if (s != 1) {
        int64_t t[SEG];
        for (int64_t i = 0; i < n; i++) t[i] = v[i];
        scatter_pk(o, p, s, n, t);
        return;
    }
    uint8_t *q = w->idx + (r >> 6) * w->groups * 64 + (r & 63);
    int64_t i = 0;
    for (; i < n && (c + i) % 3; i++) {
        uint8_t *b = q + (c + i) / 3 * 64;
        int k = (int)((c + i) % 3);
        *b = (uint8_t)(*b + (v[i] - PK_DIG[*b][k]) * PK_P3[k]);
    }
    uint8_t *b = q + (c + i) / 3 * 64;
    for (; i + 3 <= n; i += 3, b += 64) *b = (uint8_t)(13 + v[i] + 3 * v[i + 1] + 9 * v[i + 2]);
    for (int k = 0; i < n; i++, k++) *b = (uint8_t)(*b + (v[i] - PK_DIG[*b][k]) * PK_P3[k]);
}

// a @ b with a ptrit operand the kernels take as it is (the whole matrix W or its transpose, the other
// operand int8-valued): W x and x W^T per vector by the forward table-lookup kernel (rt_matmul: T-MAC NEON,
// or Metal per TERN_DEVICE), W^T e and e W by the transposed walk (rt_matvec_t: NEON or Metal). Those are
// matrix-vector kernels (tables built per vector): from PK_BATCH_Y / PK_BATCH_DX vectors on, unless the GPU
// takes the product, SDOT on the decoded trits is faster (examples measured at 128..768 square: 1024 vectors
// 3-4x), so the operand is decoded (one pass over the matrix, cheap against the product) into the layout SDOT
// reads, *pa / *pb replaced. NULL: not done here (the caller decodes any ptrit operand left and takes the
// general path). Shapes are checked already.
#define PK_BATCH_Y 32
#define PK_BATCH_DX 64
#define PK_GPU_MIN ((int64_t)1 << 27)  // TERN_DEVICE=auto: as GPU_MIN_TRIT below
int rt_gpu_route(int64_t work, int64_t min_work);
static tensor_t *pk_matmul(const tensor_t **pa, const tensor_t **pb) {
    const tensor_t *a = *pa, *b = *pb;
    const tensor_t *p = a->dtype == D_PTRIT ? a : b, *x = a->dtype == D_PTRIT ? b : a;
    if (x->dtype != D_I8 && x->dtype != D_TRIT) return NULL;
    if (!pk_whole(p) && !pk_whole_t(p)) return NULL;
    const trits_t *w = p->buf->pk;
    if (!w->rows || !w->cols || !x->size) return NULL;
    int dx = (p == a) == pk_whole_t(p);  // W^T e or e W: the transposed walk
    int64_t nvec = x->rank == 1 ? 1 : p == a ? x->shape[1] : x->shape[0];
    if (nvec >= (dx ? PK_BATCH_DX : PK_BATCH_Y) && !rt_gpu_route(nvec * w->rows * w->cols, PK_GPU_MIN)) {
        tensor_t *d = pk_wrap((trits_t *)w);  // the whole matrix, decoded
        d = rt_t_unpack(d);
        if (p == a) *pa = pk_whole(p) ? d : rt_t_contiguous(rt_t_transpose(d, NULL));
        else *pb = pk_whole_t(p) ? rt_t_transpose(d, NULL) : rt_t_transpose(rt_t_contiguous(rt_t_transpose(d, NULL)), NULL);
        return NULL;  // summed axis contiguous in both: SDOT
    }
    int64_t s[2];
    ints_t *y;
    if (p == a) {  // W (M, K) @ x, or W^T @ x: per column of x
        int tr = pk_whole_t(p);
        if (x->rank == 1) {
            y = tr ? rt_matvec_t(w, as_ints(x)) : rt_matvec(w, as_ints(x));
            s[0] = a->shape[0];
            return from_ints(y, 1, s);
        }
        int64_t N = x->shape[1];
        ints_t *xt = as_ints(rt_t_contiguous(rt_t_transpose(x, NULL)));  // the N columns back to back
        y = tr ? rt_matvec_t(w, xt) : rt_matmul(w, xt);
        s[0] = N, s[1] = a->shape[0];
        return rt_t_contiguous(rt_t_transpose(from_ints(y, 2, s), NULL));
    }
    // x (N, K) @ W^T: per row W x_n (the forward kernel); x @ W: per row W^T e_n (the transposed walk)
    y = pk_whole_t(p) ? rt_matmul(w, as_ints(x)) : rt_matvec_t(w, as_ints(x));
    if (x->rank == 1) {
        s[0] = b->shape[1];
        return from_ints(y, 1, s);
    }
    s[0] = x->shape[0], s[1] = b->shape[1];
    return from_ints(y, 2, s);
}

static int small_int(int64_t d) { return d == D_TRIT || d == D_I8; }

// a transposed view of a contiguous 2-D matrix: its base (rows / cols swapped back), else NULL
static int transposed_dense(const tensor_t *m) {
    return m->rank == 2 && m->stride[0] == 1 && m->stride[1] == m->shape[0];
}

typedef struct {
    const tensor_t *a, *b;
    tensor_t *o;
    int64_t M, K, N, batches, ra, rb;
    int64_t bsa[TMAX], bsb[TMAX], bshape[TMAX], nb;  // batch strides (elements) / shape
    const int8_t *yl;                                // limb path (mm_limbs): b's int8 limb rows, else NULL
    int64_t lb;                                      // limbs per b column
    const double *yd;                                // exact double path: b as doubles (K, N) per batch, or NULL
    uint64_t amax;                                   // ... for rows of a with max |a| <= amax
    int yin;                                         // (x86) yl is b itself: column n of a batch at n b's stride
} mm_t;

static void mm_row_limbs(const mm_t *j, int64_t it, int64_t *xv, int8_t *xl, int64_t *po, int64_t n0, int64_t n1);

// one output row (batch, i) into po (int64 for integer products; the output's dtype for floats)
static void mm_row(const mm_t *j, int64_t it, char *po) {
    int64_t batch = it / j->M, i = it % j->M, N = j->N, K = j->K;
    const tensor_t *a = j->a, *b = j->b;
    int64_t ea = esize(a->dtype), eb = esize(b->dtype);
    const char *pa = a->data, *pb = b->data;
    int64_t rest = batch;
    for (int64_t d = j->nb - 1; d >= 0; d--) {
        int64_t x = rest % j->bshape[d];
        rest /= j->bshape[d];
        pa += x * j->bsa[d] * ea;
        pb += x * j->bsb[d] * eb;
    }
    int64_t as_i = j->ra >= 2 ? a->stride[a->rank - 2] : 0, as_k = a->stride[a->rank - 1];
    int64_t bs_k = j->rb >= 2 ? b->stride[b->rank - 2] : b->stride[0], bs_n = j->rb >= 2 ? b->stride[b->rank - 1] : 0;
    pa += i * as_i * ea;
    double facc[1024];
    uint64_t iacc[1024];
    if (is_f(j->o->dtype)) {
        double *acc = N <= 1024 ? facc : malloc(sizeof(double) * (size_t)N);
        int f32 = j->o->dtype == D_F32;
        for (int64_t k = 0; k < K; k++) {
            double x = ld_f(a->dtype, pa + k * as_k * ea);
            const char *rb_ = pb + k * bs_k * eb;
            for (int64_t n = 0; n < N; n++) {
                double p = x * ld_f(b->dtype, rb_ + n * bs_n * eb);
                if (f32) p = (float)p;
                if (k == 0) acc[n] = p;
                else acc[n] = f32 ? (float)(acc[n] + p) : acc[n] + p;
            }
        }
        if (K == 0) for (int64_t n = 0; n < N; n++) acc[n] = 0.0;
        for (int64_t n = 0; n < N; n++) st_f(j->o->dtype, po + n * esize(j->o->dtype), acc[n]);
        if (acc != facc) free(acc);
        return;
    }
    uint64_t *acc = N <= 1024 ? iacc : malloc(sizeof(uint64_t) * (size_t)N);
    memset(acc, 0, sizeof(uint64_t) * (size_t)N);
    if (small_int(a->dtype) && small_int(b->dtype) && as_k == 1 && bs_k == 1) {  // int8 dots (SDOT), K contiguous
        const int8_t *x = (const int8_t *)pa;
        int64_t n = 0;
#if defined(__ARM_FEATURE_DOTPROD)
        for (; bs_n && n + 4 <= N; n += 4) {  // four outputs per pass: x loaded once, one pairwise reduction
            const int8_t *y0 = (const int8_t *)pb + n * bs_n, *y1 = y0 + bs_n, *y2 = y1 + bs_n, *y3 = y2 + bs_n;
            int64_t d[4] = {0, 0, 0, 0}, k = 0;
            while (k < K) {
                int64_t k1 = K - k > 65536 ? k + 65536 : K;
                int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
                for (; k + 16 <= k1; k += 16) {
                    int8x16_t xv = vld1q_s8(x + k);
                    s0 = vdotq_s32(s0, xv, vld1q_s8(y0 + k));
                    s1 = vdotq_s32(s1, xv, vld1q_s8(y1 + k));
                    s2 = vdotq_s32(s2, xv, vld1q_s8(y2 + k));
                    s3 = vdotq_s32(s3, xv, vld1q_s8(y3 + k));
                }
                int32x4_t s = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                d[0] += vgetq_lane_s32(s, 0), d[1] += vgetq_lane_s32(s, 1), d[2] += vgetq_lane_s32(s, 2), d[3] += vgetq_lane_s32(s, 3);
                for (; k < k1; k++) {
                    int64_t xk = x[k];
                    d[0] += xk * y0[k], d[1] += xk * y1[k], d[2] += xk * y2[k], d[3] += xk * y3[k];
                }
            }
            memcpy((int64_t *)po + n, d, sizeof d);
        }
#endif
        for (; n < N; n++) {
            const int8_t *y = (const int8_t *)pb + n * bs_n;
            int64_t k = 0, dot = 0;
            while (k < K) {  // int32 partial sums of at most 2^16 products (|x y| <= 2^14) cannot overflow
                int64_t k1 = K - k > 65536 ? k + 65536 : K;
                int32x4_t s = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
                for (; k + 16 <= k1; k += 16) s = vdotq_s32(s, vld1q_s8(x + k), vld1q_s8(y + k));
#else
                for (; k + 16 <= k1; k += 16) {
                    int8x16_t u = vld1q_s8(x + k), v = vld1q_s8(y + k);
                    s = vpadalq_s16(s, vmull_s8(vget_low_s8(u), vget_low_s8(v)));
                    s = vpadalq_s16(s, vmull_high_s8(u, v));
                }
#endif
                dot += vaddvq_s32(s);
                for (; k < k1; k++) dot += (int64_t)x[k] * y[k];
            }
            ((int64_t *)po)[n] = dot;
        }
        if (acc != iacc) free(acc);
        return;
    }
    if (a->dtype == D_I64 && small_int(b->dtype) && bs_n == 1) {  // int64 x int8 rows (no int64 copy of b)
        const int64_t *x = (const int64_t *)pa;
        for (int64_t k = 0; k < K; k++) {
            uint64_t xk = (uint64_t)x[k * as_k];
            const int8_t *yr = (const int8_t *)pb + k * bs_k;
            if (xk) for (int64_t n = 0; n < N; n++) acc[n] += xk * (uint64_t)(int64_t)yr[n];
        }
    } else if (a->dtype == D_I64 && b->dtype == D_I64 && (bs_n == 1 || N == 1)) {  // dense int64 (see rt_t_matmul)
        const int64_t *x = (const int64_t *)pa, *y = (const int64_t *)pb;
        if (N == 1) {
            uint64_t s = 0;
            for (int64_t k = 0; k < K; k++) s += (uint64_t)x[k * as_k] * (uint64_t)y[k * bs_k];
            acc[0] = s;
        } else {
            for (int64_t k = 0; k < K; k++) {
                uint64_t xk = (uint64_t)x[k * as_k];
                const int64_t *yr = y + k * bs_k;
                for (int64_t n = 0; n < N; n++) acc[n] += xk * (uint64_t)yr[n];
            }
        }
    } else {
        for (int64_t k = 0; k < K; k++) {
            uint64_t x = (uint64_t)ld_i(a->dtype, pa + k * as_k * ea);
            const char *rb_ = pb + k * bs_k * eb;
            if (x == 0) continue;
            for (int64_t n = 0; n < N; n++) acc[n] += x * (uint64_t)ld_i(b->dtype, rb_ + n * bs_n * eb);
        }
    }
    memcpy(po, acc, sizeof(int64_t) * (size_t)N);
    if (acc != iacc) free(acc);
}

// ---------------------------------------------------------------- integer @ by int8 limbs (SDOT)
//
// Any integer product other than the int8 / trit dot products above: both operands are split into
// int8 limbs, v = sum_j l_j 2^(7j) with l_j = (v >> 7j) & 127 for j < L-1 and the top limb
// v >> 7(L-1) (signed, in [-128, 127]), L the fewest limbs that hold the values (int8 / trit: 1;
// a row of int16 values: up to 3, int32: 5, int64: 9). Then a . b = sum_{j,l} 2^(7(j+l)) (a_j . b_l),
// each limb product an SDOT dot in int32 lanes (partial sums of at most 2^16 products of
// |.| <= 2^14) combined in uint64: the exact int64 (wrapping) result of the plain loop, with no
// int64 copy of either operand. b's limbs are built once per call (columns, K contiguous: any
// layout of b), a's per output row (its own limb count, from the row's range). Rows needing more
// than LIMB_WORK limb products fall back to the int64 loop.

#define LIMB_MAX 9
#define LIMB_WORK 24

static int mm_limbs_off(void) {  // TERN_MM_LIMBS=0: the int64 loops instead (to compare)
    static int off = -1;
    if (off < 0) {
        const char *e = getenv("TERN_MM_LIMBS");
        off = e && e[0] == '0';
    }
    return off;
}
static int mm_f64_off(void) {  // TERN_MM_F64=0: no exact-double rows (to compare)
    static int off = -1;
    if (off < 0) {
        const char *e = getenv("TERN_MM_F64");
        off = e && e[0] == '0';
    }
    return off;
}

static int limbs_for(int64_t lo, int64_t hi) {  // the fewest L with -2^(7L) <= lo, hi < 2^(7L)
    for (int L = 1; L < LIMB_MAX; L++)
        if (lo >= -((int64_t)1 << (7 * L)) && hi < ((int64_t)1 << (7 * L))) return L;
    return LIMB_MAX;
}

static void to_limbs(const int64_t *v, int64_t K, int L, int8_t *out) {  // L rows of K limbs
    for (int j = 0; j < L - 1; j++) {
        int8_t *o = out + j * K;
        for (int64_t k = 0; k < K; k++) o[k] = (int8_t)((v[k] >> (7 * j)) & 127);
    }
    int8_t *o = out + (int64_t)(L - 1) * K;
    for (int64_t k = 0; k < K; k++) o[k] = (int8_t)(v[k] >> (7 * (L - 1)));
}

static inline int32x4_t sdot16(int32x4_t s, int8x16_t u, int8x16_t v) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(s, u, v);
#else
    s = vpadalq_s16(s, vmull_s8(vget_low_s8(u), vget_low_s8(v)));
    return vpadalq_s16(s, vmull_high_s8(u, v));
#endif
}

// D[c * La + j] = dot(X_j, Y_c) over K for nc columns Y_c and La limb rows X_j (X_j = X + j K):
// each column chunk is loaded once for all limbs. nc and La are constants at the call sites.
#if defined(__wasm_simd128__)
// WebAssembly (docs/wasm.md): its own SIMD, not NEON's through SIMDe (which emulated vpadalq lane by lane and was a
// third of a training step's time): the int8 lanes widened to int16, multiplied and summed in pairs into int32 by
// i32x4.dot_i16x8, all exact. Per 16 bytes an int32 lane takes 4 products of at most 2^14, so the 65,536-element
// chunks keep it below 2^30, as the NEON version's. (No relaxed SIMD: its int8 dot may differ between machines.)
#include <wasm_simd128.h>
static inline __attribute__((always_inline)) void sdot_cols(const int8_t *X, int64_t K, const int La, const int nc,
                                                             const int8_t *const *Y, int64_t *D) {
    for (int i = 0; i < nc * La; i++) D[i] = 0;
    int64_t k = 0;
    while (k < K) {
        int64_t k1 = K - k > 65536 ? k + 65536 : K;
        v128_t s[4 * 6];
        for (int i = 0; i < nc * La; i++) s[i] = wasm_i32x4_splat(0);
        for (; k + 16 <= k1; k += 16) {
            v128_t ylo[4], yhi[4];
            for (int c = 0; c < nc; c++) {
                v128_t y = wasm_v128_load(Y[c] + k);
                ylo[c] = wasm_i16x8_extend_low_i8x16(y), yhi[c] = wasm_i16x8_extend_high_i8x16(y);
            }
            for (int jj = 0; jj < La; jj++) {
                v128_t x = wasm_v128_load(X + jj * K + k);
                v128_t xl = wasm_i16x8_extend_low_i8x16(x), xh = wasm_i16x8_extend_high_i8x16(x);
                for (int c = 0; c < nc; c++)
                    s[c * La + jj] = wasm_i32x4_add(s[c * La + jj], wasm_i32x4_add(wasm_i32x4_dot_i16x8(xl, ylo[c]),
                                                                                  wasm_i32x4_dot_i16x8(xh, yhi[c])));
            }
        }
        for (int i = 0; i < nc * La; i++)
            D[i] += (int64_t)wasm_i32x4_extract_lane(s[i], 0) + wasm_i32x4_extract_lane(s[i], 1) +
                    wasm_i32x4_extract_lane(s[i], 2) + wasm_i32x4_extract_lane(s[i], 3);
        for (; k < k1; k++)
            for (int c = 0; c < nc; c++)
                for (int jj = 0; jj < La; jj++) D[c * La + jj] += (int64_t)X[jj * K + k] * Y[c][k];
    }
}
#else
static inline __attribute__((always_inline)) void sdot_cols(const int8_t *X, int64_t K, const int La, const int nc,
                                                             const int8_t *const *Y, int64_t *D) {
    for (int i = 0; i < nc * La; i++) D[i] = 0;
    int64_t k = 0;
    while (k < K) {
        int64_t k1 = K - k > 65536 ? k + 65536 : K;
        int32x4_t s[4 * 6];
        for (int i = 0; i < nc * La; i++) s[i] = vdupq_n_s32(0);
        for (; k + 16 <= k1; k += 16) {
            int8x16_t y[4];
            for (int c = 0; c < nc; c++) y[c] = vld1q_s8(Y[c] + k);
            for (int jj = 0; jj < La; jj++) {
                int8x16_t x = vld1q_s8(X + jj * K + k);
                for (int c = 0; c < nc; c++) s[c * La + jj] = sdot16(s[c * La + jj], x, y[c]);
            }
        }
        for (int i = 0; i < nc * La; i++) D[i] += vaddvq_s32(s[i]);
        for (; k < k1; k++)
            for (int c = 0; c < nc; c++)
                for (int jj = 0; jj < La; jj++) D[c * La + jj] += (int64_t)X[jj * K + k] * Y[c][k];
    }
}

#endif

static void sdot_any(const int8_t *X, int64_t K, int La, int nc, const int8_t *const *Y, int64_t *D) {
#define SD(L, C) case L: sdot_cols(X, K, L, C, Y, D); return;
    if (nc == 4) switch (La) { SD(1, 4) SD(2, 4) SD(3, 4) SD(4, 4) SD(5, 4) SD(6, 4) }
    else if (nc == 1) switch (La) { SD(1, 1) SD(2, 1) SD(3, 1) SD(4, 1) SD(5, 1) SD(6, 1) }
#undef SD
    int64_t T[4 * 6];  // more limbs (or other column counts): groups of at most 6 limbs, 1 column at a time
    for (int c = 0; c < nc; c++)
        for (int j0 = 0; j0 < La; j0 += 6) {
            int g = La - j0 < 6 ? La - j0 : 6;
            sdot_any(X + j0 * K, K, g, 1, &Y[c], T);
            for (int jj = 0; jj < g; jj++) D[c * La + j0 + jj] = T[jj];
        }
}

// Integer products in doubles: when every |a_k b_k| sum of a row is below 2^53, all products and partial
// sums are exact integers in double, in any order (fused multiply-adds round nothing), so the row is the
// exact int64 result. b as doubles (K, N) row-major; one row of a at a time, 8 outputs per pass.
static inline int f64_cheaper(int limb_products, int64_t K) {  // cost model: SDOT limbs vs double FMAs
    return limb_products * K + 480 > 12 * K;
}

static int64_t mm_f64_nz(const int64_t *xv, int64_t K, double *xd) {  // the row's nonzeros into xd (causal rows: half)
    int64_t nz = 0;
    for (int64_t k = 0; k < K; k++)
        if (xv[k]) xd[nz] = (double)xv[k], ((int64_t *)xd)[K + nz] = k, nz++;
    return nz;
}

// columns [c0, c1) of a row whose nz nonzeros mm_f64_nz put in xd
static void mm_row_f64(int64_t K, int64_t N, const double *B, const double *xd, int64_t nz, int64_t *po, int64_t c0,
                       int64_t c1) {
    const int64_t *kk = (const int64_t *)xd + K;
#if defined(__x86_64__)
    if (rt_x86_level() > RT_X86_SIMDE) {  // (tern/rt_x86dot.h: AVX2 FMA)
        rt_x86_f64_cols(xd, kk, nz, B, N, c0, c1, po);
        return;
    }
#endif
    int64_t n0 = c0;
    for (; n0 + 8 <= c1; n0 += 8) {
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0;
        for (int64_t i = 0; i < nz; i++) {
            float64x2_t x = vdupq_n_f64(xd[i]);
            const double *r = B + kk[i] * N + n0;
            s0 = vfmaq_f64(s0, x, vld1q_f64(r));
            s1 = vfmaq_f64(s1, x, vld1q_f64(r + 2));
            s2 = vfmaq_f64(s2, x, vld1q_f64(r + 4));
            s3 = vfmaq_f64(s3, x, vld1q_f64(r + 6));
        }
        vst1q_s64(po + n0, vcvtq_s64_f64(s0));
        vst1q_s64(po + n0 + 2, vcvtq_s64_f64(s1));
        vst1q_s64(po + n0 + 4, vcvtq_s64_f64(s2));
        vst1q_s64(po + n0 + 6, vcvtq_s64_f64(s3));
    }
    for (; n0 < c1; n0++) {
        double t = 0.0;
        for (int64_t i = 0; i < nz; i++) t += xd[i] * B[kk[i] * N + n0];
        po[n0] = (int64_t)t;
    }
}

// A row of a for the limb path, prepared (mm_limbs_prep) into xv (the row as int64) and xl (its limbs, or the
// double path's nonzeros), then any range of columns computed from it (mm_limbs_cols): once per row and range in
// mm_row_limbs; on x86, a row split into chunks of columns is prepared once for all of them (mm_x86_plan).
enum { ROW_LIMBS, ROW_F64, ROW_I64 };
typedef struct { int64_t batch, bi, nz; int La, path; int64_t xsum[LIMB_MAX]; } mm_rowp;

static void mm_limbs_prep(const mm_t *j, int64_t it, int64_t *xv, int8_t *xl, mm_rowp *p) {
    int64_t batch = it / j->M, i = it % j->M, K = j->K, Lb = j->lb;
    const tensor_t *a = j->a, *b = j->b;
    int64_t ea = esize(a->dtype);
    const char *pa = a->data;
    int64_t rest = batch, bi = 0, bmul = 1;  // bi: b's batch index (row-major over its own batch axes)
    for (int64_t d = j->nb - 1; d >= 0; d--) {
        int64_t x = rest % j->bshape[d];
        rest /= j->bshape[d];
        pa += x * j->bsa[d] * ea;
        int64_t ib = d - (j->nb - (b->rank > 2 ? b->rank - 2 : 0));
        if (ib >= 0) {
            if (b->shape[ib] != 1) bi += x * bmul;
            bmul *= b->shape[ib];
        }
    }
    int64_t as_i = j->ra >= 2 ? a->stride[a->rank - 2] : 0, as_k = a->stride[a->rank - 1];
    pa += i * as_i * ea;
    opnd_t ao = {pa, {as_k * ea}, a->dtype};
    gather_i(&ao, 0, pa, K, xv);
    int64_t lo = 0, hi = 0;
    for (int64_t k = 0; k < K; k++) lo = xv[k] < lo ? xv[k] : lo, hi = xv[k] > hi ? xv[k] : hi;
    int La = a->dtype == D_TRIT || a->dtype == D_I8 ? 1 : limbs_for(lo, hi);
    uint64_t am = hi > -(lo + 1) ? (uint64_t)hi : (uint64_t)(-(lo + 1)) + 1;
    p->batch = batch, p->bi = bi, p->La = La;
    if (j->yd && am <= j->amax && f64_cheaper(La * Lb, K)) {  // exact in doubles (every partial sum < 2^53)
        p->path = ROW_F64, p->nz = mm_f64_nz(xv, K, (double *)xl);
        return;
    }
    if (La * Lb > LIMB_WORK) {  // wide values: the int64 loop (b read in place)
        p->path = ROW_I64;
        return;
    }
    p->path = ROW_LIMBS;
    to_limbs(xv, K, La, xl);
#if defined(__x86_64__)
    int lv = rt_x86_level();
    if (lv > RT_X86_SIMDE)
        for (int jj = 0; jj < La; jj++) p->xsum[jj] = rt_x86_sum(lv, xl + jj * K, K);
#endif
}

static void mm_limbs_cols(const mm_t *j, const mm_rowp *p, const int64_t *xv, const int8_t *xl, int64_t *po, int64_t n0,
                          int64_t n1) {
    int64_t batch = p->batch, bi = p->bi, N = j->N, K = j->K, Lb = j->lb, rest;
    int La = p->La;
    const tensor_t *b = j->b;
    if (p->path == ROW_F64) {
        mm_row_f64(K, N, j->yd + bi * K * N, (const double *)xl, p->nz, po, n0, n1);
        return;
    }
    if (p->path == ROW_I64) {
        int64_t eb = esize(b->dtype), bs_k = j->rb >= 2 ? b->stride[b->rank - 2] : b->stride[0];
        int64_t bs_n = j->rb >= 2 ? b->stride[b->rank - 1] : 0;
        const char *pb = b->data;
        rest = batch;
        for (int64_t d = j->nb - 1; d >= 0; d--) {
            int64_t x = rest % j->bshape[d];
            rest /= j->bshape[d];
            pb += x * j->bsb[d] * eb;
        }
        for (int64_t n = n0; n < n1; n++) {
            uint64_t s = 0;
            for (int64_t k = 0; k < K; k++) s += (uint64_t)xv[k] * (uint64_t)ld_i(b->dtype, pb + (k * bs_k + n * bs_n) * eb);
            po[n] = (int64_t)s;
        }
        return;
    }
    const int8_t *yb = j->yl + bi * N * Lb * K;  // column (n, l) at yb + (n Lb + l) ys
    int64_t C = n1 * Lb, D[4 * LIMB_MAX], ys = K;
    for (int64_t n = n0; n < n1; n++) po[n] = 0;
#if defined(__x86_64__)
    if (j->yin) {  // b's own columns (Lb = 1): this batch's, n at n times b's stride
        yb = (const int8_t *)b->data, ys = j->rb >= 2 ? b->stride[b->rank - 1] : 0;
        rest = batch;
        for (int64_t d = j->nb - 1; d >= 0; d--) {
            int64_t x = rest % j->bshape[d];
            rest /= j->bshape[d];
            yb += x * j->bsb[d];
        }
    }
    int lv = rt_x86_level();
#endif
    for (int64_t c0 = n0 * Lb; c0 < C; c0 += 4) {
        int nc = C - c0 >= 4 ? 4 : 1;
        const int8_t *Y[4];
        for (int c = 0; c < nc; c++) Y[c] = yb + (c0 + c) * ys;
#if defined(__x86_64__)
        if (lv > RT_X86_SIMDE) rt_x86_dots(lv, xl, K, La, Y, nc, K, p->xsum, D);  // (tern/rt_x86dot.h)
        else
#endif
        sdot_any(xl, K, La, nc, Y, D);
        for (int c = 0; c < nc; c++) {
            int64_t n = (c0 + c) / Lb, l = (c0 + c) % Lb;
            uint64_t s = (uint64_t)po[n];
            for (int jj = 0; jj < La; jj++) s += (uint64_t)D[c * La + jj] << (7 * (jj + l));
            po[n] = (int64_t)s;
        }
        if (nc == 1) c0 -= 3;  // (one column at a time at the tail)
    }
}

static void mm_row_limbs(const mm_t *j, int64_t it, int64_t *xv, int8_t *xl, int64_t *po, int64_t n0, int64_t n1) {
    mm_rowp p;
    mm_limbs_prep(j, it, xv, xl, &p);
    mm_limbs_cols(j, &p, xv, xl, po, n0, n1);
}

typedef struct { const tensor_t *b; int8_t *yl; double *yd; int64_t K, N, Lb, nbb, per; } yl_job;

static void yl_item(void *ctx, int64_t it) {  // b's limb columns [it * per, ...) over (b batch, n)
    const yl_job *y = ctx;
    const tensor_t *b = y->b;
    int64_t eb = esize(b->dtype), rb = b->rank, K = y->K;
    int64_t bs_k = rb >= 2 ? b->stride[rb - 2] : b->stride[0], bs_n = rb >= 2 ? b->stride[rb - 1] : 0;
    int64_t *v = malloc(sizeof(int64_t) * (size_t)(K ? K : 1));
    int64_t c1 = (it + 1) * y->per < y->nbb * y->N ? (it + 1) * y->per : y->nbb * y->N;
    for (int64_t c = it * y->per; c < c1; c++) {
        int64_t bi = c / y->N, n = c % y->N;
        const char *pb = b->data;
        for (int64_t d = rb - 3, r = bi; d >= 0; d--) {
            pb += (r % b->shape[d]) * b->stride[d] * eb;
            r /= b->shape[d];
        }
        for (int64_t k = 0; k < K; k++) v[k] = ld_i(b->dtype, pb + (k * bs_k + n * bs_n) * eb);
        to_limbs(v, K, (int)y->Lb, y->yl + c * y->Lb * K);
        if (y->yd)
            for (int64_t k = 0; k < K; k++) y->yd[(bi * K + k) * y->N + n] = (double)v[k];
    }
    free(v);
}

// min and max of an integer tensor: rows split over the workers, typed gathers
typedef struct { const tensor_t *a; int64_t n, rows, per, *lo, *hi; } rng_t;

static void rng_item(void *ctx, int64_t it) {
    const rng_t *j = ctx;
    const tensor_t *a = j->a;
    int64_t r0 = it * j->per, r1 = r0 + j->per < j->rows ? r0 + j->per : j->rows, es = esize(a->dtype);
    int64_t lo = INT64_MAX, hi = INT64_MIN, v[SEG];
    for (int64_t row = r0; row < r1; row++) {
        const char *p = a->data;
        for (int64_t d = a->rank - 2, rest = row; d >= 0; d--) {
            p += (rest % a->shape[d]) * a->stride[d] * es;
            rest /= a->shape[d];
        }
        opnd_t o = {p, {a->stride[a->rank - 1] * es}, a->dtype};
        for (int64_t s0 = 0; s0 < j->n; s0 += SEG) {
            int64_t m = j->n - s0 < SEG ? j->n - s0 : SEG;
            gather_i(&o, 0, p + s0 * o.st[0], m, v);
            for (int64_t i = 0; i < m; i++) lo = v[i] < lo ? v[i] : lo, hi = v[i] > hi ? v[i] : hi;
        }
    }
    j->lo[it] = lo, j->hi[it] = hi;
}

static void t_range(const tensor_t *a, int64_t *lo, int64_t *hi) {  // (0, 0) for an empty tensor
    int64_t n = a->shape[a->rank - 1], rows = n ? a->size / n : 0;
    *lo = 0, *hi = 0;
    if (!rows) return;
    rng_t j = {a, n, rows, (CHUNK + n - 1) / n};
    int64_t items = (rows + j.per - 1) / j.per;
    j.lo = malloc(sizeof(int64_t) * (size_t)items), j.hi = malloc(sizeof(int64_t) * (size_t)items);
    rt_kernel_par(items, a->size, &j, rng_item);
    *lo = j.lo[0], *hi = j.hi[0];
    for (int64_t i = 1; i < items; i++) *lo = j.lo[i] < *lo ? j.lo[i] : *lo, *hi = j.hi[i] > *hi ? j.hi[i] : *hi;
    free(j.lo);
    free(j.hi);
}

// the limb path for an integer a @ b (NULL yl: not worth it, b's values are too wide)
static void mm_limbs_prepare(mm_t *j) {
    const tensor_t *b = j->b;
    int64_t lo = -128, hi = 127;
    if (!small_int(b->dtype)) t_range(b, &lo, &hi);
    int64_t Lb = limbs_for(lo, hi), K = j->K;
    if (Lb > 5) return;
    // the double path: rows with max |a| <= amax have every partial sum below 2^53 (exact)
    uint64_t bm = hi > -(lo + 1) ? (uint64_t)hi : (uint64_t)(-(lo + 1)) + 1, lim = ((uint64_t)1 << 53) - 1;
    uint64_t amax = bm == 0 ? lim : (uint64_t)K > lim / bm ? 0 : lim / ((uint64_t)K * bm);
    int64_t nbb = 1;
    for (int64_t d = 0; d < b->rank - 2; d++) nbb *= b->shape[d];
    int64_t cols = nbb * j->N;
    int f64 = amax && !mm_f64_off() && f64_cheaper(LIMB_MAX * (int)Lb, K);
#if defined(__x86_64__)
    // an int8 / trit b with K contiguous (W^T of a contiguous W, a K cache's keys: a decoder's products): its
    // columns are read where they are, nothing copied (the x86 kernels, tern/rt_x86dot.h; mm_row_limbs)
    if (!f64 && small_int(b->dtype) && (b->rank == 1 ? b->stride[0] : b->stride[b->rank - 2]) == 1 &&
        rt_x86_level() > RT_X86_SIMDE) {
        j->yl = (const int8_t *)b->data;
        j->yin = 1;
        j->lb = 1;
        j->yd = NULL;
        j->amax = amax;
        return;
    }
#endif
    int8_t *yl = rt_alloc_atomic((size_t)(cols * Lb * j->K) + 16);
    double *yd = f64 ? rt_alloc_atomic(sizeof(double) * (size_t)(cols * K) + 16) : NULL;
    yl_job y = {b, yl, yd, j->K, j->N, Lb, nbb, 0};
    y.per = 65536 / (j->K * Lb + 1) + 1;
    if (cols) rt_kernel_par((cols + y.per - 1) / y.per, cols * j->K, &y, yl_item);
    j->yl = yl;
    j->lb = Lb;
    j->yd = yd;
    j->amax = amax;
}

// cs = 0: item it is rows [it * per, ...); cs > 0 (x86 only, mm_x86_plan): item it is the columns [c * cs, ...)
// of row it / nc, c = it % nc. Boundaries from the shapes only. x86: which x86 kernels take the rows (0: none,
// as on ARM; MM_X86_DOTS: mm_rows_x86; MM_X86_LIMBS: mm_row_limbs with them).
typedef struct {
    const mm_t *j;
    int64_t rows, per, cs, nc;
    int x86;
    mm_rowp *rp;    // (x86, cs > 0, the limb path) every row prepared once: rp[r], its xv and xl (mm_x86_plan)
    int64_t *pxv;   // ... at pxv + r K
    int8_t *pxl;    // ... at pxl + r XL(K)
} mm_job;
#define XL(K) (16 * (K) + 16)  // bytes of a row's xl: up to 9 limb rows, or K doubles + K indices

#if defined(__x86_64__)
enum { MM_X86_DOTS = 1, MM_X86_LIMBS = 2 };
#define MM_X86_ROWS 4  // rows of a per kernel call (each column of b loaded once for them)

// rows it .. it + nr - 1 of an int8 / trit a @ b with K contiguous (mm_row's dot path; consecutive i of one
// batch), columns [n0, n1), column n of row it + t into po[t ps + n - n0] (int64): the x86 kernels
// (tern/rt_x86dot.h), four columns per call
static void mm_rows_x86(const mm_t *j, int lv, int64_t it, int nr, int64_t *po, int64_t ps, int64_t n0, int64_t n1) {
    int64_t batch = it / j->M, i = it % j->M, K = j->K;
    const tensor_t *a = j->a, *b = j->b;
    const int8_t *pa = (const int8_t *)a->data, *pb = (const int8_t *)b->data;  // (one byte per element)
    int64_t rest = batch;
    for (int64_t d = j->nb - 1; d >= 0; d--) {
        int64_t x = rest % j->bshape[d];
        rest /= j->bshape[d];
        pa += x * j->bsa[d];
        pb += x * j->bsb[d];
    }
    int64_t as_i = j->ra >= 2 ? a->stride[a->rank - 2] : 0, bs_n = j->rb >= 2 ? b->stride[b->rank - 1] : 0;
    pa += i * as_i;
    int64_t xsum[MM_X86_ROWS], D[4 * MM_X86_ROWS];
    for (int t = 0; t < nr; t++) xsum[t] = rt_x86_sum(lv, pa + t * as_i, K);
    for (int64_t n = n0; n < n1; n += 4) {
        int nc = n1 - n >= 4 ? 4 : (int)(n1 - n);
        const int8_t *Y[4];
        for (int c = 0; c < nc; c++) Y[c] = pb + (n + c) * bs_n;
        rt_x86_dots(lv, pa, as_i, nr, Y, nc, K, xsum, D);
        for (int c = 0; c < nc; c++)
            for (int t = 0; t < nr; t++) po[t * ps + n - n0 + c] = D[c * nr + t];
    }
}

// The x86 kernels' plan for a @ b (an integer product): which rows they take (the limb path; int8 / trit
// operands with K contiguous), the work estimate (multiply-adds, as ns: the threads' threshold TERN_PAR_MIN is in
// estimated ns) scaled to their speed (measured on one core: 17-60 int8 multiply-adds per ns with VNNI, 11-22 with
// AVX2, 7 when the matrix streams from memory), items of whole MM_X86_ROWS-row blocks, and
// with fewer rows than threads (a decoder's matrix-vector products, a head's one row) each row split into 8
// chunks of columns, so that the threads share it. (The outputs are disjoint exact sums: no boundary changes a
// bit.)
static void mm_x86_plan(mm_job *m, int64_t *work, int64_t *items, int lv) {
    const mm_t *j = m->j;
    const tensor_t *a = j->a, *b = j->b;
    int64_t bs_k = j->rb >= 2 ? b->stride[b->rank - 2] : b->stride[0];
    m->x86 = j->yl ? MM_X86_LIMBS
             : small_int(a->dtype) && small_int(b->dtype) && a->stride[a->rank - 1] == 1 && bs_k == 1 ? MM_X86_DOTS
                                                                                                      : 0;
    if (!m->x86) return;
    *work /= lv >= RT_X86_VNNI ? 16 : 8;
    if (m->rows < rt_kernel_threads() && j->N >= 64) {  // 8 chunks of columns
        int64_t cs = (j->N + 7) / 8;
        cs = cs < 16 ? 16 : (cs + 3) / 4 * 4;
        if (cs < j->N) {
            m->cs = cs, m->nc = (j->N + cs - 1) / cs;
            *items = m->rows * m->nc;
            if (m->x86 == MM_X86_LIMBS) {  // each row's limbs made once, here, for all its chunks
                int64_t K = j->K;
                m->rp = malloc(sizeof(mm_rowp) * (size_t)m->rows);
                m->pxv = malloc(sizeof(int64_t) * (size_t)(m->rows * (K ? K : 1)));
                m->pxl = malloc((size_t)(m->rows * XL(K)));
                for (int64_t r = 0; r < m->rows; r++) mm_limbs_prep(j, r, m->pxv + r * K, m->pxl + r * XL(K), &m->rp[r]);
            }
        }
        return;
    }
    if (m->x86 == MM_X86_DOTS) {
        m->per = (m->per + MM_X86_ROWS - 1) / MM_X86_ROWS * MM_X86_ROWS;
        *items = (m->rows + m->per - 1) / m->per;
    }
}
#endif

static void mm_item(void *ctx, int64_t it) {
    const mm_job *m = ctx;
    int64_t r0 = m->cs ? it / m->nc : it * m->per, r1 = m->cs ? r0 + 1 : (it + 1) * m->per < m->rows ? (it + 1) * m->per : m->rows;
    const mm_t *j = m->j;
    int64_t K = j->K, N = j->N, d = j->o->dtype, es = esize(d);
    int64_t n0 = m->cs ? it % m->nc * m->cs : 0, n1 = m->cs && n0 + m->cs < N ? n0 + m->cs : N;
    int narrow = !is_f(d) && d != D_I64;  // cast(a @ b, d): rows computed in int64, stored saturated
#if defined(__x86_64__)
    if (m->rp) {  // prepared rows (mm_x86_plan): columns [n0, n1) of row r0
        int64_t *row = narrow ? malloc(sizeof(int64_t) * (size_t)N) : NULL, *dst = narrow ? row : (int64_t *)(j->o->data + r0 * N * es);
        mm_limbs_cols(j, &m->rp[r0], m->pxv + r0 * K, m->pxl + r0 * XL(K), dst, n0, n1);
        if (narrow) scatter_i(d, j->o->data + (r0 * N + n0) * es, es, n1 - n0, row + n0);
        free(row);
        return;
    }
#endif
    int64_t *xv = j->yl ? malloc(sizeof(int64_t) * (size_t)(K ? K : 1)) : NULL;
    int8_t *xl = j->yl ? malloc((size_t)XL(K)) : NULL;  // a's limb rows, or K doubles + K indices
#if defined(__x86_64__)
    int lv = rt_x86_level();
    if (m->x86 == MM_X86_DOTS) {  // blocks of up to MM_X86_ROWS rows (one batch), columns [n0, n1)
        int64_t w = n1 - n0, *blk = narrow ? malloc(sizeof(int64_t) * (size_t)(MM_X86_ROWS * w)) : NULL;
        for (int64_t r = r0, nr; r < r1; r += nr) {
            int64_t i = r % j->M;
            nr = r1 - r < MM_X86_ROWS ? r1 - r : MM_X86_ROWS;
            nr = j->M - i < nr ? j->M - i : nr;
            char *po = j->o->data + r * N * es;
            mm_rows_x86(j, lv, r, (int)nr, narrow ? blk : (int64_t *)po + n0, narrow ? w : N, n0, n1);
            if (narrow)
                for (int64_t t = 0; t < nr; t++) scatter_i(d, po + (t * N + n0) * es, es, w, blk + t * w);
        }
        free(blk);
        return;
    }
#endif
    int64_t *row = narrow ? malloc(sizeof(int64_t) * (size_t)N) : NULL;
    for (int64_t r = r0; r < r1; r++) {
        char *po = j->o->data + r * N * es, *dst = narrow ? (char *)row : po;
        if (j->yl) mm_row_limbs(j, r, xv, xl, (int64_t *)dst, n0, n1);
        else mm_row(j, r, dst);
        if (narrow) scatter_i(d, po + n0 * es, es, n1 - n0, row + n0);
    }
    free(xv);
    free(xl);
    free(row);
}

// ---------------------------------------------------------------- `@` on the GPU (TERN_DEVICE)
//
// Integer products go to Metal when rt_gpu_route says so (TERN_DEVICE=gpu: always; auto: from the
// break-even work below, multiply-adds M N K per call, measured on the smoke trainer's shapes). Every
// route computes the exact int64 sums of the CPU path (integer addition is associative, so the
// order cannot change a bit):
// - a 2-D trit matrix (dense or a transposed dense view) with an int8 matrix: the BitLinear kernels'
//   host entry points rt_matmul_gpu (`mm_*`) / rt_matmul_t_gpu (transposed weights), whose
//   activations are int64 vectors back to back (the int8 operand is widened once, O(size));
// - anything else (int8, trit or int64 operands, batched, any strides): tmm (tern/metal/tmm.metal),
//   exact float matrix-unit products of 13- / 12- / 8-bit pieces.
// rt_tensor_mm_gpu, rt_matmul_gpu and rt_matmul_t_gpu are tern/rt_metal.m's.

typedef struct rt_tensor_mm_job {
    int a8, b8;
    const void *A, *B;
    int64_t *C;
    int64_t a_n, b_n, M, N, K, sam, sak, sbk, sbn, nb, bshape[4], bsa[4], bsb[4];
} rt_tensor_mm_job;  // must match tern/rt_metal.m
int rt_tensor_mm_gpu(const rt_tensor_mm_job *j);
#if defined(__wasm__)
int rt_wasm_gpu_route(int64_t work);                  // tern/rt_wasm.c: WebGPU
int rt_wasm_mm_gpu(const rt_tensor_mm_job *j);
#endif
int rt_gpu_route(int64_t work, int64_t min_work);
ints_t *rt_matmul_gpu(const trits_t *w, const ints_t *x);
ints_t *rt_matmul_t_gpu(const trits_t *w, const ints_t *e);

#define GPU_MIN_TMM ((int64_t)1 << 24)   // int64 products (tmm): attention 32 x 128 x 128 x 32 0.26 vs 0.7 ms
#define GPU_MIN_TRIT ((int64_t)1 << 27)  // trit x int8 (as GPU_MIN_BL, tern/rt_tensor_gpu.c; smoke shapes: CPU 0.04-0.1 ms vs 0.2-0.35)
#define GPU_MIN_I8 ((int64_t)1 << 26)    // int8 x int8 (tmm): dW 128 x 1024 x 352 0.15 vs 0.26 ms; head 2^30 1.1 vs 1.7

static int64_t span(const tensor_t *t) {  // elements reachable from data (strides >= 0)
    int64_t s = 1;
    for (int64_t d = 0; d < t->rank; d++) s += (t->shape[d] - 1) * t->stride[d];
    return t->size ? s : 0;
}

static int dense2(const tensor_t *m) {  // a dense 2-D matrix or the transposed view of one
    return m->rank == 2 && ((m->stride[1] == 1 && m->stride[0] == m->shape[1]) || transposed_dense(m));
}

static tensor_t *transpose2(const tensor_t *t) {  // the transposed view of a 2-D tensor
    tensor_t *v = rt_alloc(sizeof *v);
    *v = *t;
    v->shape[0] = t->shape[1], v->shape[1] = t->shape[0], v->stride[0] = t->stride[1], v->stride[1] = t->stride[0];
    return v;
}

// trit (dense or transposed dense) with int8, both 2-D: the BitLinear kernels
static tensor_t *t_matmul_gpu_trit(const tensor_t *a, const tensor_t *b) {
    int64_t M = a->shape[0], K = a->shape[1], N = b->shape[1];
    if (!rt_gpu_route(M * N * K, GPU_MIN_TRIT)) return NULL;
    int64_t s[2];
    if (b->dtype == D_TRIT) {  // int8 (M, K) @ W: the rows of a are the activation vectors
        ints_t *x = as_ints(a), *y;
        if (transposed_dense(b)) y = rt_matmul_gpu(packed(transpose2(b)), x);  // W = base^T, base (N, K)
        else y = rt_matmul_t_gpu(packed(b), x);                                 // W (K, N) dense
        s[0] = M, s[1] = N;
        return from_ints(y, 2, s);
    }
    ints_t *x = as_ints(transpose2(b)), *y;  // trit (M, K) @ int8 (K, N): the columns of b
    if (transposed_dense(a)) y = rt_matmul_t_gpu(packed(transpose2(a)), x);
    else y = rt_matmul_gpu(packed(a), x);
    s[0] = N, s[1] = M;
    return rt_t_contiguous(transpose2(from_ints(y, 2, s)));
}

// a @ b on the GPU, or NULL (then the CPU computes it). Integer dtypes, shapes already checked.
static tensor_t *t_matmul_gpu(const tensor_t *a, const tensor_t *b) {
    int64_t K = a->shape[a->rank - 1];
    if (K == 0) return NULL;
    for (int64_t d = 0; d < a->rank; d++)
        if (a->stride[d] < 0) return NULL;
    for (int64_t d = 0; d < b->rank; d++)
        if (b->stride[d] < 0) return NULL;
#if !defined(__wasm__)  // (WebAssembly: the general job below, on WebGPU)
    if (a->rank == 2 && b->rank == 2 && small_int(a->dtype) && small_int(b->dtype) &&
        (a->dtype == D_TRIT) != (b->dtype == D_TRIT) && dense2(a->dtype == D_TRIT ? a : b))
        return t_matmul_gpu_trit(a, b);
#endif
    // the general kernel: batch axes as the CPU path (broadcast), rank-1 operands as a row / column
    int64_t M = a->rank >= 2 ? a->shape[a->rank - 2] : 1, N = b->rank >= 2 ? b->shape[b->rank - 1] : 1;
    int64_t la = a->rank > 2 ? a->rank - 2 : 0, lb = b->rank > 2 ? b->rank - 2 : 0, nb = la > lb ? la : lb;
    if (a->rank < 2 && b->rank < 2) return NULL;  // a scalar: the CPU's dot product
    rt_tensor_mm_job j = {0};
    int64_t batches = 1;
    j.nb = nb;
    for (int64_t d = 0; d < nb; d++) {
        int64_t ia = d - (nb - la), ib = d - (nb - lb);
        int64_t na = ia >= 0 ? a->shape[ia] : 1, nb_ = ib >= 0 ? b->shape[ib] : 1;
        if (na != nb_ && na != 1 && nb_ != 1) return NULL;  // the CPU path reports it
        j.bshape[d] = na == 1 ? nb_ : na;
        j.bsa[d] = ia >= 0 && na != 1 ? a->stride[ia] : 0;
        j.bsb[d] = ib >= 0 && nb_ != 1 ? b->stride[ib] : 0;
        batches *= j.bshape[d];
    }
    int i8 = small_int(a->dtype) && small_int(b->dtype);
#if defined(__wasm__)
    (void)i8;
    if (!rt_wasm_gpu_route(batches * M * N * K)) return NULL;  // WebGPU (tern/rt_wasm.c): int8 / trits, or int64 limbs
#else
    if (!rt_gpu_route(batches * M * N * K, i8 ? GPU_MIN_I8 : GPU_MIN_TMM)) return NULL;
#endif
    if (!small_int(a->dtype) && a->dtype != D_I64) a = rt_t_cast(a, D_I64);
    if (!small_int(b->dtype) && b->dtype != D_I64) b = rt_t_cast(b, D_I64);
    for (int64_t d = 0; d < nb; d++) {  // batch strides of the operands as passed (an int64 copy is dense)
        int64_t ia = d - (nb - la), ib = d - (nb - lb);
        j.bsa[d] = ia >= 0 && a->shape[ia] != 1 ? a->stride[ia] : 0;
        j.bsb[d] = ib >= 0 && b->shape[ib] != 1 ? b->stride[ib] : 0;
    }
    j.a8 = small_int(a->dtype), j.b8 = small_int(b->dtype);
    j.A = a->data, j.B = b->data, j.a_n = span(a), j.b_n = span(b);
    j.M = M, j.N = N, j.K = K;
    j.sam = a->rank >= 2 ? a->stride[a->rank - 2] : 0, j.sak = a->stride[a->rank - 1];
    j.sbk = b->rank >= 2 ? b->stride[b->rank - 2] : b->stride[0], j.sbn = b->rank >= 2 ? b->stride[b->rank - 1] : 0;
    int64_t shape[TMAX], r = 0;
    for (int64_t d = 0; d < nb; d++) shape[r++] = j.bshape[d];
    if (a->rank >= 2) shape[r++] = M;
    if (b->rank >= 2) shape[r++] = N;
    tensor_t *o = new_like_shape(D_I64, r, shape);
    j.C = (int64_t *)o->data;
#if defined(__wasm__)
    return rt_wasm_mm_gpu(&j) ? o : NULL;
#else
    return rt_tensor_mm_gpu(&j) ? o : NULL;
#endif
}

// a @ b. Integer dtypes give int64 (exact, wrapping), floats their dtype (left fold over k).
// trit (m, k) @ int8: the table-lookup NEON kernel (tern/kernels.py; TERN_DEVICE=gpu / auto may
// run it on Metal, same integers); a transposed trit view uses the transposed kernel.
static tensor_t *narrowed(tensor_t *t, int64_t to) { return to < 0 ? t : rt_t_cast(t, to); }

// a @ b; to >= 0 (an integer dtype): cast(a @ b, to) without the int64 result (rt_t_matmul_to)
static int64_t matmul(const tensor_t *a, const tensor_t *b, int64_t to) {
    int fa = is_f(a->dtype), fb = is_f(b->dtype);
    int64_t od = D_I64;
    if (a->dtype == D_I128 || b->dtype == D_I128) FAIL("'@' is not defined on int128 tensors");
    if (!fa && !fb && !is_q(a->dtype) && !is_q(b->dtype)) od = D_I64;
    else if (fa && a->dtype == b->dtype) od = a->dtype;
    else FAIL("'@': dtypes do not match (integer dtypes give int64; floats need the same dtype; cast qN first)");
    int64_t K = a->shape[a->rank - 1], Kb = b->rank == 1 ? b->shape[0] : b->shape[b->rank - 2];
    if (K != Kb) {
        char x[160], y[160];
        fmt_shape(x, sizeof x, a->shape, a->rank);
        fmt_shape(y, sizeof y, b->shape, b->rank);
        FAIL("'@': shapes %s and %s do not match", x, y);
    }
#if defined(__wasm__)
    if ((a->dtype == D_PTRIT || b->dtype == D_PTRIT) && !fa && !fb) {  // WebGPU (tern/rt_wasm.c): decoded trits
        int64_t N = b->rank >= 2 ? b->shape[b->rank - 1] : 1, work = (K ? a->size / K : 0) * K * N;
        if (rt_wasm_gpu_route(work)) a = rt_t_unpack(a), b = rt_t_unpack(b);
    }
#endif
    if (a->dtype == D_PTRIT || b->dtype == D_PTRIT) {  // the kernels on the packed matrix, else decoded
        tensor_t *k = pk_matmul(&a, &b);
        if (k) return (int64_t)narrowed(k, to);
        a = rt_t_unpack(a), b = rt_t_unpack(b);
    }
    if (od == D_I64) {
        tensor_t *g = t_matmul_gpu(a, b);
        if (g) return (int64_t)narrowed(g, to);
    }
    // ternary kernels
    if (a->dtype == D_TRIT && a->rank == 2 && b->dtype == D_I8 && (b->rank == 1 || b->rank == 2) && K > 0) {
        int64_t M = a->shape[0];
        if (b->rank == 1) {
            ints_t *x = as_ints(b), *y;
            if (transposed_dense(a)) {  // W^T x with W the contiguous base
                tensor_t base = *a;
                base.shape[0] = a->shape[1], base.shape[1] = a->shape[0];
                base.stride[0] = a->shape[0], base.stride[1] = 1;
                y = rt_matmul_t(packed(&base), x);
            } else {
                y = rt_matvec(packed(a), x);
            }
            int64_t s[1] = {M};
            return (int64_t)narrowed(from_ints(y, 1, s), to);
        }
        if (!transposed_dense(a)) {  // (M, K) @ (K, N): the kernel takes N vectors of K back to back
            int64_t N = b->shape[1];
            tensor_t *bt = rt_t_contiguous(rt_t_transpose(b, NULL));
            ints_t *y = rt_matmul(packed(a), as_ints(bt));  // (N, M)
            int64_t s[2] = {N, M};
            return (int64_t)rt_t_cast(rt_t_transpose(from_ints(y, 2, s), NULL), to < 0 ? D_I64 : to);
        }
    }
    // general: batched over leading axes (broadcast), rank-1 operands as a row / column. Integer
    // operands other than int8 / trit dot products are first made dense int64 (O(size) vs O(M N K)).
    int sdot = small_int(a->dtype) && small_int(b->dtype) &&
               (b->rank == 1 || (a->stride[a->rank - 1] == 1 && b->stride[b->rank - 2] == 1));
    mm_t lj = {.b = b, .N = b->rank >= 2 ? b->shape[b->rank - 1] : 1, .K = K};
    if (od == D_I64 && !sdot && K > 0 && !mm_limbs_off()) mm_limbs_prepare(&lj);  // int8 limbs + SDOT
    if (od == D_I64 && !sdot && !lj.yl) {
        int64_t nb_ = b->rank >= 2 ? b->shape[b->rank - 1] : 1;
        int rows8 = small_int(b->dtype) && b->rank >= 2 && nb_ != 1 && b->stride[b->rank - 1] == 1;  // int8 rows: as is
        if (a->dtype != D_I64) a = rt_t_cast(a, D_I64);
        if (!rows8 && (b->dtype != D_I64 || (nb_ != 1 && b->rank >= 2 && b->stride[b->rank - 1] != 1)))
            b = rt_t_cast(b, D_I64);
    }
    mm_t j = {a, b, NULL, a->rank >= 2 ? a->shape[a->rank - 2] : 1, K, b->rank >= 2 ? b->shape[b->rank - 1] : 1, 1,
              a->rank, b->rank};
    int64_t la = a->rank > 2 ? a->rank - 2 : 0, lb = b->rank > 2 ? b->rank - 2 : 0;
    j.nb = la > lb ? la : lb;
    for (int64_t d = 0; d < j.nb; d++) {
        int64_t ia = d - (j.nb - la), ib = d - (j.nb - lb);
        int64_t na = ia >= 0 ? a->shape[ia] : 1, nb = ib >= 0 ? b->shape[ib] : 1;
        if (na != nb && na != 1 && nb != 1) FAIL("'@': batch shapes do not broadcast");
        j.bshape[d] = na == 1 ? nb : na;
        j.bsa[d] = ia >= 0 && na != 1 ? a->stride[ia] : 0;
        j.bsb[d] = ib >= 0 && nb != 1 ? b->stride[ib] : 0;
        j.batches *= j.bshape[d];
    }
    int64_t shape[TMAX], r = 0;
    for (int64_t d = 0; d < j.nb; d++) shape[r++] = j.bshape[d];
    if (a->rank >= 2) shape[r++] = j.M;
    if (b->rank >= 2) shape[r++] = j.N;
    tensor_t *o = new_like_shape(r && to >= 0 ? to : od, r ? r : 1, r ? shape : (int64_t[]){1});
    if (!r) o->rank = 0;
    j.o = o;
    j.yl = lj.yl;
    j.lb = lj.lb;
    j.yd = lj.yd;
    j.amax = lj.amax;
    j.yin = lj.yin;
    int64_t rows = j.batches * j.M, work = rows * j.N * (K + 1), items;
    mm_job m = {&j, rows, 65536 / (j.N * (K + 1) + 1) + 1, 0, 1, 0};
    items = (rows + m.per - 1) / m.per;
#if defined(__x86_64__)
    if (od == D_I64 && rt_x86_level() > RT_X86_SIMDE) mm_x86_plan(&m, &work, &items, rt_x86_level());
#endif
    if (rows && j.N) rt_kernel_par(items, work, &m, mm_item);
    free(m.rp), free(m.pxv), free(m.pxl);
    if (!r) return elem_slot(o, o->data);
    return (int64_t)o;
}

int64_t rt_t_matmul(const tensor_t *a, const tensor_t *b) { ready(a, b, NULL); return matmul(a, b, -1); }

// cast(a @ b, d) for an integer product and d trit / int8 / int16 / int32 (tern/tensor_types.py): rows are
// computed exactly in int64 and stored saturated, so no (m, n) int64 tensor is made.
tensor_t *rt_t_matmul_to(const tensor_t *a, const tensor_t *b, int64_t d) {
    ready(a, b, NULL);  // an open GPU batch, pending results first
    if (is_f(a->dtype) || is_f(b->dtype) || d == D_I64 || is_f(d) || is_q(d) || a->rank + b->rank < 3)
        FAIL("internal: rt_t_matmul_to");
    return (tensor_t *)matmul(a, b, d);
}

// ---------------------------------------------------------------- files: .npy, .npz#name, .t5[#name]

// a mapping is reused only while the file is the same: device, inode, size and modification time (a file saved again
// or replaced by a rename is mapped anew, as the interpreter reads it anew)
typedef struct { char path[1024]; const unsigned char *data; size_t size; dev_t dev; ino_t ino; struct timespec mt; } mapping_t;
static mapping_t maps[8];
static int n_maps;

// keep = 0 (a plain .npy: one tensor, copied out): a mapping the cache does not hold is not added to it, *own = 1, and
// the caller unmaps it after the copy (release_file). Kept mappings are never unmapped, so loading many .npy files would
// otherwise leave all of them mapped: resident pages natively, and under WebAssembly (where mmap is a malloc'd copy of
// the file) memory that is never freed.
static const unsigned char *map_file_k(const char *path, size_t *size, int keep, int *own) {
    *own = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) FAIL("cannot open %s", path);
    struct stat st;
    fstat(fd, &st);
    for (int i = 0; i < n_maps; i++)
        if (!strcmp(maps[i].path, path) && maps[i].dev == st.st_dev && maps[i].ino == st.st_ino &&
            maps[i].size == (size_t)st.st_size && maps[i].mt.tv_sec == st.st_mtimespec.tv_sec &&
            maps[i].mt.tv_nsec == st.st_mtimespec.tv_nsec) {
            close(fd);
            *size = maps[i].size;
            return maps[i].data;
        }
    void *p = st.st_size ? mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : (void *)"";
    close(fd);
    if (p == MAP_FAILED) FAIL("cannot read %s", path);
    *size = (size_t)st.st_size;
    if (!keep) {
        *own = st.st_size != 0;
        return p;
    }
    if (strlen(path) < sizeof maps[0].path) {  // files stay mapped (model weights are loaded piece by piece)
        mapping_t *m = NULL;
        for (int i = 0; i < n_maps && !m; i++)
            if (!strcmp(maps[i].path, path)) m = &maps[i];  // (the stale mapping is left mapped: data may point into it)
        if (!m) m = &maps[n_maps < 8 ? n_maps++ : 7];
        strcpy(m->path, path);
        m->data = p;
        m->size = *size;
        m->dev = st.st_dev;
        m->ino = st.st_ino;
        m->mt = st.st_mtimespec;
    }
    return p;
}
static const unsigned char *map_file(const char *path, size_t *size) {
    int own;
    return map_file_k(path, size, 1, &own);
}

typedef struct { int64_t dtype; int64_t rank, shape[TMAX]; const unsigned char *data; char kind; int itemsize; } arr_t;

static void parse_npy(const unsigned char *b, size_t size, const char *what, arr_t *a) {
    if (size < 10 || memcmp(b, "\x93NUMPY", 6)) FAIL("%s: not a .npy array", what);
    long hl = b[6] == 1 ? b[8] | b[9] << 8 : b[8] | b[9] << 8 | b[10] << 16 | (long)b[11] << 24;
    long off = b[6] == 1 ? 10 : 12;
    char header[2048] = {0};
    memcpy(header, b + off, hl < 2047 ? hl : 2047);
    char *d = strstr(header, "'descr': '");
    if (!d || strstr(header, "'fortran_order': True")) FAIL("%s: unsupported .npy layout", what);
    d += 10;
    if (d[0] == '>') FAIL("%s: big-endian arrays are not supported", what);
    a->kind = d[1];
    a->itemsize = d[2] - '0';
    char *s = strstr(header, "'shape': (");
    if (!s) FAIL("%s: no shape", what);
    s += 10;
    a->rank = 0;
    while (*s && *s != ')') {
        char *end;
        long long v = strtoll(s, &end, 10);
        if (end == s) { s++; continue; }
        if (a->rank >= TMAX) FAIL("%s: rank above %d", what, TMAX);
        a->shape[a->rank++] = v;
        s = end;
    }
    a->data = b + off + hl;
}

static const unsigned char *npz_entry(const unsigned char *buf, size_t size, const char *name, const char *file, size_t *esz) {
    char want[300];
    snprintf(want, sizeof want, "%s.npy", name);
    size_t wl = strlen(want);
    for (size_t off = 0; off + 30 <= size && !memcmp(buf + off, "PK\x03\x04", 4);) {
        const unsigned char *h = buf + off;
        int method = h[8] | h[9] << 8, nlen = h[26] | h[27] << 8, xlen = h[28] | h[29] << 8;
        uint64_t csize = h[18] | h[19] << 8 | h[20] << 16 | (uint64_t)h[21] << 24;
        uint64_t usize = h[22] | h[23] << 8 | h[24] << 16 | (uint64_t)h[25] << 24;
        if (csize == 0xFFFFFFFFu) {  // zip64: sizes in extra field 0x0001
            const unsigned char *x = h + 30 + nlen, *end = x + xlen;
            while (x + 4 <= end && (x[0] | x[1] << 8) != 1) x += 4 + (x[2] | x[3] << 8);
            if (x + 4 > end) FAIL("%s: zip64 entry without sizes", file);
            x += 4;
            if (usize == 0xFFFFFFFFu) x += 8;
            memcpy(&csize, x, 8);
        }
        if ((size_t)nlen == wl && !memcmp(h + 30, want, wl)) {
            if (method != 0) FAIL("%s: compressed .npz is not supported", file);
            *esz = (size_t)csize;
            return h + 30 + nlen + xlen;
        }
        off += 30 + (size_t)nlen + (size_t)xlen + (size_t)csize;
    }
    FAIL("%s has no array '%s'", file, name);
    return NULL;
}

static tensor_t *t5_load(const unsigned char *b, size_t size, const char *file, const char *name, int64_t rank) {
    if (size < 12 || memcmp(b, "TRT5", 4)) FAIL("%s: not a .t5 file (bad magic)", file);
    uint32_t count;
    memcpy(&count, b + 8, 4);
    size_t pos = 12;
    for (uint32_t e = 0; e < count; e++) {
        uint16_t nl;
        memcpy(&nl, b + pos, 2);
        const char *nm = (const char *)b + pos + 2;
        pos += 2 + nl;
        int nd = b[pos], flags = b[pos + 1];
        pos += 2;
        int64_t shape[TMAX];
        for (int i = 0; i < nd; i++) {
            uint64_t v;
            memcpy(&v, b + pos + 8 * i, 8);
            if (i < TMAX) shape[i] = (int64_t)v;
        }
        pos += 8 * (size_t)nd + (flags & 1 ? 4 : 0);
        uint64_t nbytes;
        memcpy(&nbytes, b + pos, 8);
        pos += 8;
        int match = name ? (strlen(name) == nl && !memcmp(nm, name, nl)) : count == 1;
        if (match) {
            if (nd != rank) FAIL("load_tensor: %s has rank %d, expected %lld", file, nd, (long long)rank);
            tensor_t *t = t_new(D_TRIT, nd, shape, 0);
            for (int64_t i = 0; i < t->size; i++) {
                int byte = b[pos + i / 5], k = (int)(i % 5);
                static const int p3[5] = {1, 3, 9, 27, 81};
                ((int8_t *)t->data)[i] = (int8_t)(byte / p3[k] % 3 - 1);
            }
            return t;
        }
        pos += nbytes;
        if (pos > size) FAIL("%s: .t5 file truncated", file);
    }
    if (!name) FAIL("%s holds %u tensors; name one as %s#<name>", file, count, file);
    FAIL("%s has no tensor '%s'", file, name);
    return NULL;
}

// Standalone exact-dtype .npy files need only a bounded read buffer, instead of
// the file-sized malloc'd copy used by mmap under WASM. Conversions and archive
// formats retain the existing validated path.
static tensor_t *load_npy_stream(const char *path, int64_t d, int64_t rank) {
    const char *enabled = getenv("TERN_TENSOR_STREAM_LOAD");
    size_t plen = strlen(path);
    if (!enabled || strcmp(enabled, "1") || plen < 4 || strcmp(path + plen - 4, ".npy")) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char header[2060];
    struct stat st;
    if (fstat(fileno(f), &st) || fread(header, 1, 12, f) != 12 || memcmp(header, "\x93NUMPY", 6)) {
        fclose(f); return NULL;
    }
    size_t off = header[6] == 1 ? 10 : 12;
    uint32_t hl = (uint32_t)header[8] | (uint32_t)header[9] << 8;
    if (off == 12) hl |= (uint32_t)header[10] << 16 | (uint32_t)header[11] << 24;
    if (hl > 2047 || st.st_size < 0 || off + hl > (uint64_t)st.st_size) {
        fclose(f); return NULL;
    }
    if (fseek(f, 0, SEEK_SET) || fread(header, 1, off + hl, f) != off + hl) {
        fclose(f); FAIL("cannot read %s", path);
    }
    arr_t a;
    parse_npy(header, off + hl, path, &a);
    if (a.rank == 0) a.rank = 1, a.shape[0] = 1;
    if (a.rank != rank) { fclose(f); FAIL("load_tensor: %s has rank %lld, expected %lld", path, (long long)a.rank, (long long)rank); }
    int64_t sd = -1;
    if (a.kind == 'i') sd = a.itemsize == 1 ? D_I8 : a.itemsize == 2 ? D_I16 : a.itemsize == 4 ? D_I32 : a.itemsize == 8 ? D_I64 : -1;
    if (a.kind == 'f') sd = a.itemsize == 4 ? D_F32 : a.itemsize == 8 ? D_F64 : -1;
    if (sd != d) { fclose(f); return NULL; }
    size_t count = 1;
    for (int64_t i = 0; i < a.rank; i++) {
        if (a.shape[i] < 0 || (a.shape[i] && count > SIZE_MAX / (uint64_t)a.shape[i])) {
            fclose(f); FAIL("load_tensor: %s has an invalid shape", path);
        }
        count *= (size_t)a.shape[i];
    }
    if (count > SIZE_MAX / (size_t)a.itemsize || count * (size_t)a.itemsize > (uint64_t)st.st_size - off - hl) {
        fclose(f); FAIL("load_tensor: %s is truncated", path);
    }
    // Fresh zero tensor pages need no writes. Checkpoint momentum can contain
    // hundreds of MiB of zeros; writing them all needlessly commits RAM on a
    // memory-constrained browser. Recycled GC pages are zeroed by t_new.
    tensor_t *raw = t_new(sd, a.rank, a.shape, 1);
    size_t size = count * (size_t)a.itemsize;
    unsigned char *chunk = size ? malloc(size < 1048576 ? size : 1048576) : NULL;
    if (size && !chunk) { fclose(f); FAIL("cannot allocate read buffer for %s", path); }
    for (size_t pos = 0; pos < size;) {
        size_t n = size - pos;
        if (n > 1048576) n = 1048576;
        size_t got = fread(chunk, 1, n, f);
        if (!got) { free(chunk); fclose(f); FAIL("cannot read %s", path); }
        size_t first = 0;
        while (first < got && chunk[first] == 0) first++;
        if (first < got) memcpy(raw->data + pos, chunk, got);
        pos += got;
    }
    free(chunk);
    fclose(f);
    return raw;
}

// load_tensor(path, dtype, rank): integer data must fit the dtype (floats convert by the cast rules)
tensor_t *rt_t_load(const char *path, int64_t d, int64_t rank) {
    if (d == D_PTRIT) return pk_pack(rt_t_load(path, D_TRIT, rank), "load_tensor()");
    if (d == D_I128) FAIL("load_tensor() is not defined on int128 tensors");
    tensor_t *streamed = load_npy_stream(path, d, rank);
    if (streamed) return streamed;
    char file[1024];
    const char *name = NULL, *hash = strrchr(path, '#');
    snprintf(file, sizeof file, "%s", path);
    if (hash && (strstr(path, ".npz#") || strstr(path, ".t5#"))) {
        file[hash - path] = 0;
        name = hash + 1;
    }
    size_t size, esz, n = strlen(file);
    int own;  // (a plain .npy: mapped for this load only, unmapped after the copy)
    const unsigned char *b = map_file_k(file, &size, name || n < 4 || strcmp(file + n - 4, ".npy"), &own);
    const unsigned char *b0 = b;
    size_t size0 = size;
    if (size >= 4 && !memcmp(b, "TRT5", 4)) {
        tensor_t *t = t5_load(b, size, file, name, rank);
        if (own) munmap((void *)b0, size0);
        return d == D_TRIT ? t : rt_t_cast(t, d);
    }
    if (name) {
        b = npz_entry(b, size, name, file, &esz);
        size = esz;
    }
    arr_t a;
    parse_npy(b, size, path, &a);
    if (a.rank == 0) a.rank = 1, a.shape[0] = 1;
    if (a.rank != rank) FAIL("load_tensor: %s has rank %lld, expected %lld", path, (long long)a.rank, (long long)rank);
    int64_t sd = 0;
    if (a.kind == 'i' || a.kind == 'b' || a.kind == 'u') {
        if (a.kind == 'u' && a.itemsize == 8) FAIL("load_tensor: %s: uint64 is not supported", path);
        sd = a.itemsize == 1 ? D_I8 : a.itemsize == 2 ? D_I16 : a.itemsize == 4 ? D_I32 : D_I64;
        if (a.kind == 'u' || a.kind == 'b') sd = a.itemsize == 1 ? D_I16 : a.itemsize == 2 ? D_I32 : D_I64;
    } else if (a.kind == 'f' && (a.itemsize == 4 || a.itemsize == 8)) {
        sd = a.itemsize == 4 ? D_F32 : D_F64;
    } else {
        FAIL("load_tensor: %s: unsupported array dtype", path);
    }
    tensor_t *raw = t_new(sd, a.rank, a.shape, 0);
    if (a.kind == 'u' || a.kind == 'b') {  // widen unsigned
        for (int64_t i = 0; i < raw->size; i++) {
            uint64_t v = a.itemsize == 1 ? a.data[i] : a.itemsize == 2 ? ((const uint16_t *)a.data)[i] : ((const uint32_t *)a.data)[i];
            st_i(sd, raw->data + i * esize(sd), (int64_t)v);
        }
    } else {
        memcpy(raw->data, a.data, (size_t)raw->size * (size_t)a.itemsize);
    }
    if (own) munmap((void *)b0, size0);  // (copied out)
    if (!is_f(sd) && !is_f(d) && raw->size) {
        // The decoded storage already enforces its own integer range. Exact
        // dtype loads need no elementwise min/max scans (large checkpoints).
        // Different dtypes, including trit/fixed-point targets, keep validation.
        if (sd != d) {
            int64_t lo = min_value(raw), hi = max_value(raw);
            if (lo < dlo(d) || hi > dhi(d)) {
                char n[16];
                dname(d, n);
                FAIL("load_tensor: %s has values outside the %s range", path, n);
            }
        }
        if (is_q(d)) {  // integers load as raw values
            tensor_t *o = t_new(d, raw->rank, raw->shape, 0);
            for (int64_t i = 0; i < raw->size; i++) st_i(d, o->data + 4 * i, ld_i(sd, raw->data + i * esize(sd)));
            return o;
        }
    }
    if (!is_f(sd) && is_f(d) && d == D_F32 && sd == D_I64) {  // one rounding
        tensor_t *o = t_new(d, raw->rank, raw->shape, 0);
        for (int64_t i = 0; i < raw->size; i++) ((float *)o->data)[i] = (float)((int64_t *)raw->data)[i];
        return o;
    }
    return sd == d ? raw : rt_t_cast(raw, d);
}

void rt_t_save(const char *path, const tensor_t *t) {
    ready(t, NULL, NULL);  // an open GPU batch, pending results first
    if (t->dtype == D_I128) FAIL("save_tensor() is not defined on int128 tensors");
    const tensor_t *c = dense(t);
    static const char *descr[] = {"|i1", "|i1", "<i2", "<i4", "<i8", "<f4", "<f8"};
    char header[400], shape[300] = "";
    size_t k = 0;
    // the shape as Python's tuple repr (np.save's header): (7,) (3, 5)
    for (int64_t i = 0; i < c->rank; i++)
        k += (size_t)snprintf(shape + k, sizeof shape - k, "%s%lld%s", i ? ", " : "", (long long)c->shape[i], c->rank == 1 ? "," : "");
    int n = snprintf(header, sizeof header, "{'descr': '%s', 'fortran_order': False, 'shape': (%s), }",
                     is_q(c->dtype) ? "<i4" : descr[c->dtype], shape);
    int total = (10 + n + 1 + 63) / 64 * 64;
    memset(header + n, ' ', (size_t)(total - 10 - n - 1));
    header[total - 10 - 1] = '\n';
    FILE *f = fopen(path, "wb");
    if (!f) FAIL("cannot write %s", path);
    unsigned short hl = (unsigned short)(total - 10);
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(header, 1, hl, f);
    fwrite(c->data, (size_t)esize(c->dtype), (size_t)c->size, f);
    fclose(f);
}

// ---------------------------------------------------------------- fused elementwise expressions
//
// The compiler fuses a tree of elementwise tensor ops (tern/tensor_types.py, TensorGen.maybe_fuse), or
// the elementwise work of a whole `fused { ... }` block (TensorGen.fused_block), into one program:
// prog = [n_in, n_ins, dtype of each input..., then per instruction 6 words {op, dtype, a, b, c, src
// dtype}] with operands as slots (inputs 0..n_in-1, then one temp per instruction), followed for
// rt_t_fused_multi by an output table [n_out, then per output 4 words {kind, slot, arg, mark}]:
//   FO_NEW   a new tensor holding the slot (arg: its dtype),
//   FO_STORE the slot written in place into input `arg` (assign(dst, v) in a fused block; mark: the
//            number of instructions before the assign in source order, for the aliasing check),
//   FO_RED   a reduction of the slot over the last axis (arg: 0 sum, 1 max, 2 min, 4 exact int128 sum),
// all over one iteration shape. rt_t_fused / rt_t_fused_reduce are the one-output cases (the result is the
// last instruction). Per run of up to SEG elements every instruction is applied to scratch rows, with the
// same per-op rounding / saturation as the unfused calls, so the bits are identical. Inputs are on the
// caller's stack (16-byte slots, input i at sp[2 * (n_in - 1 - i)]). It returns NULL / 0 instead of
// failing (shapes that do not broadcast, a zero divisor, a negative shift, nan cast to an integer, an
// empty result, outputs of different shapes, a store aliasing what is read after it): the compiled code
// then runs the ops one by one, which reports the error at the right operator.
//
// Work split: fixed CHUNK-element items over the flat iteration space (boundaries from the shape only).
// Integer reductions are exact and associative (wrapping int64 / int128 sums, max, min), so a row split
// over items is folded per item and the item partials are combined afterwards in item order; float
// reductions (and whatever fz_needs_rows asks for) use items of whole rows, each row folded by one
// thread in index order, as rt_t_reduce. Either way the bits never depend on TERN_THREADS.
//
// rand32 is a virtual input (D_RAND, rt_t_rand_lazy): no data, element i of its own row-major index
// space is lowbias32(i + key), computed while gathering from the index its strides give.

enum { F_NEG = 16, F_ROT, F_ABS, F_SIGN, F_ISQRT, F_BITLEN, F_IEXP, F_RSHR = 32, F_SHL, F_CLAMP = 40, F_WHERE, F_CAST = 48,
       F_LT = 56, F_LE, F_GT, F_GE, F_EQ, F_NE };
enum { FO_NEW, FO_STORE, FO_RED };
#define FMAX 64
#define FOUT 16

typedef struct { u128 w; uint64_t i; double f; } facc_t;  // one reduction's running value (by kind)
typedef struct { char *at[FOUT]; facc_t v[FOUT]; int any; } fz_part_t;  // a row continued from an earlier item

typedef struct {
    const int64_t *prog, *outs;  // outs: n_out entries of 4 words
    int64_t n_in, n_ins, n_out, rank, shape[TMAX], size;
    opnd_t in[FMAX];
    opnd_t out[FOUT];      // NEW / STORE: the stored tensor; RED: the reduced tensor (st[rank - 1] = 0)
    int64_t od[FOUT];      // per output: the stored dtype
    int64_t sd[FOUT];      // per output: the slot's dtype
    _Atomic int failed;
    int rows, has_red;     // rows: work items of whole rows
    int64_t per;           // rows per item (rows mode)
    int64_t chunk;         // elements per item (fz_chunk)
    // the program's native kernel (tern/fzk.py; the compiler puts its address just before the program, 0 if
    // none): every instruction per element in registers, from the gathered input rows to the output slots'
    // rows; nonzero if an element failed
    int (*kern)(void *const *in, void *const *out, facc_t *acc, int64_t m);
    int64_t n_mov, mov[FMAX];  // the inputs that move with the iteration (any nonzero stride): fz_range
    int64_t ksc[FMAX];         // the native kernel's scalar inputs' values (fz_seg_k)
    fz_part_t *part;       // per item (flat mode with reductions)
    uint8_t cst[FMAX], alias[FMAX], w32[FMAX], src[FMAX], lane[FMAX];  // per slot, from fz_plan
    uint8_t c32[FMAX], in_rank0[FMAX];  // per instruction: on int32 lanes; per input: a scalar (rank 0)
} fz_t;

typedef union { int64_t i[SEG]; int32_t w[SEG]; double f[SEG]; } frow_t;  // w: a slot held in int32 lanes

static inline void fix_i(int64_t d, int64_t *v, int64_t m) {
    if (d == D_I64) return;
    int64_t lo = dlo(d), hi = dhi(d);
    for (int64_t i = 0; i < m; i++) v[i] = clampi(v[i], lo, hi);
}
static inline void fix_w(int64_t d, int32_t *v, int64_t m) {  // (int32 lanes: values proven within int32)
    if (d != D_TRIT && d != D_I8 && d != D_I16) return;
    int32_t lo = (int32_t)dlo(d), hi = (int32_t)dhi(d);
    for (int64_t i = 0; i < m; i++) v[i] = v[i] < lo ? lo : v[i] > hi ? hi : v[i];
}
static inline void fix_f(int64_t d, double *v, int64_t m) {
    if (d == D_F32) for (int64_t i = 0; i < m; i++) v[i] = (float)v[i];
}

static int64_t slot_dtype(const fz_t *j, int64_t sl) {
    return sl < j->n_in ? j->in[sl].d : j->prog[2 + j->n_in + 6 * (sl - j->n_in) + 1];
}

// Whole rows per work item: float reductions (folded in index order by one thread per row); hook for
// layouts whose stores must not split a row between threads.
static int fz_needs_rows(const fz_t *j) {
    for (int64_t o = 0; o < j->n_out; o++)
        if ((j->outs[4 * o] == FO_RED && is_f(j->sd[o])) || j->out[o].d == D_PTRIT) return 1;  // ptrit: below
    return 0;
}

static int fzk_off(void) {  // TERN_FZK=0: the engine instead of the programs' native kernels (to compare)
    static int off = -1;
    if (off < 0) off = getenv("TERN_FZK") && !strcmp(getenv("TERN_FZK"), "0");
    return off;
}

static int lanes_off(void) {  // TERN_LANES=0: every integer slot in int64 rows (to compare)
    static int off = -1;
    if (off < 0) off = getenv("TERN_LANES") && !strcmp(getenv("TERN_LANES"), "0");
    return off;
}

static inline i128 imin(i128 a, i128 b) { return a < b ? a : b; }
static inline i128 imax(i128 a, i128 b) { return a > b ? a : b; }
static inline i128 iabs(i128 a) { return a < 0 ? -a : a; }
static inline i128 rshr_w(i128 v, int64_t s) { return s == 0 ? v : s >= 100 ? (v < 0 ? -1 : 0) : (v + ((i128)1 << (s - 1))) >> s; }

// The exact value range of instruction c's result before its dtype's saturation / wrap, from its operands'
// ranges (L, H per slot); kv / known: the values of scalar inputs.
static void fz_exact(const int64_t *c, const i128 *L, const i128 *H, const uint8_t *known, const int64_t *kv,
                     i128 *lo, i128 *hi) {
    int64_t op = c[0], d = c[1], a = c[2], b = c[3], x = c[4];
    i128 al = L[a], ah = H[a], bl = b >= 0 ? L[b] : 0, bh = b >= 0 ? H[b] : 0;
    i128 fl = dlo(D_I64), fh = dhi(D_I64);  // unknown: any int64
    *lo = fl, *hi = fh;
    if (is_q(d) && op != F_CAST && op < F_LT) return;
    switch (op) {
        case OP_ADD: *lo = al + bl, *hi = ah + bh; return;
        case OP_SUB: *lo = al - bh, *hi = ah - bl; return;
        case OP_MUL: {
            i128 p[4] = {al * bl, al * bh, ah * bl, ah * bh};
            *lo = imin(imin(p[0], p[1]), imin(p[2], p[3])), *hi = imax(imax(p[0], p[1]), imax(p[2], p[3]));
            return;
        }
        case OP_DIV: case OP_FDIV: {
            i128 M = imax(iabs(al), iabs(ah));
            *lo = -M, *hi = M;
            return;
        }
        case OP_AND: case OP_MIN: *lo = imin(al, bl), *hi = imin(ah, bh); return;
        case OP_OR: case OP_MAX: *lo = imax(al, bl), *hi = imax(ah, bh); return;
        case F_NEG: *lo = -ah, *hi = -al; return;
        case F_ROT: case F_SIGN: *lo = -1, *hi = 1; return;
        case F_ABS: *lo = al <= 0 && ah >= 0 ? 0 : imin(iabs(al), iabs(ah)), *hi = imax(iabs(al), iabs(ah)); return;
        case F_ISQRT: *lo = 0, *hi = (i128)1 << 32; return;
        case F_BITLEN: *lo = 0, *hi = 64; return;
        case F_IEXP: *lo = 0, *hi = (i128)1 << 30; return;
        case F_WHERE: *lo = imin(bl, L[x]), *hi = imax(bh, H[x]); return;
        case F_CLAMP: {
            i128 xl = imax(al, bl), xh = imax(ah, bh);
            *lo = imin(xl, L[x]), *hi = imin(xh, H[x]);
            return;
        }
        case F_RSHR:
            if (known[b] && kv[b] >= 0) *lo = rshr_w(al, kv[b]), *hi = rshr_w(ah, kv[b]);
            else *lo = imin(al, 0), *hi = imax(ah, 1);
            return;
        case F_SHL:
            if (known[b] && kv[b] >= 0 && kv[b] < 64) *lo = al * ((i128)1 << kv[b]), *hi = ah * ((i128)1 << kv[b]);
            return;
        case F_CAST:
            if (!is_f(c[5]) && !is_q(c[5]) && !is_q(d)) *lo = al, *hi = ah;
            return;
        default:
            if (op >= F_LT) *lo = 0, *hi = 1;
            return;
    }
}

// Can instruction c run on int32 lanes (operands in lanes, the exact result within int32)?
static int fz_op32_ok(const int64_t *c, const uint8_t *lane, const uint8_t *known, const int64_t *kv, i128 lo, i128 hi) {
    int64_t op = c[0], d = c[1];
    if (lo < INT32_MIN || hi > INT32_MAX || is_f(d) || is_q(d)) return 0;
    for (int x = 2; x <= 4; x++)
        if (c[x] >= 0 && !lane[c[x]]) return 0;
    switch (op) {
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_MIN: case OP_MAX: case F_NEG: case F_ROT:
        case F_ABS: case F_SIGN: case F_WHERE: case F_CLAMP:
            return 1;
        case F_RSHR: case F_SHL: return known[c[3]] && kv[c[3]] >= 0;
        case F_CAST: return !is_f(c[5]) && !is_q(c[5]);
        default: return op >= F_LT && !is_f(c[5]);
    }
}

// Slot rows by pointer: a widening integer cast (int8 -> int64 ...) changes no value, so its slot is its
// operand's row (src). A slot is constant along a run when it is an input broadcast along the last axis
// (a scalar, a per-row column) or an op of constant slots: computed in a run's first chunk only. A
// narrowing integer cast read only by stores into dtypes no wider than its own is left to the stores'
// saturation. w32: the slot's values fit int32 (a narrow integer dtype), so a product of two such slots
// is one 32 x 32 -> 64 multiply.
// Lanes: every integer slot gets a value range (inputs: their dtype's, a scalar its value; instructions:
// interval arithmetic on the exact result, then the dtype's saturation or wrap); a slot whose range fits
// int32 is held in int32 rows (lane), and an instruction whose operands are lanes and whose exact result
// fits int32 is computed on them (op32: 4 NEON lanes instead of 2, half the scratch traffic); the others
// run on int64 rows, widening lane operands and narrowing a lane result. The same integers either way.
static void fz_plan(fz_t *j) {
    const int64_t *ins = j->prog + 2 + j->n_in;
    int64_t k = j->rank - 1, n_in = j->n_in;
    uint8_t read[FMAX] = {0}, stored[FMAX] = {0}, known[FMAX] = {0};
    int64_t kv[FMAX] = {0};
    i128 L[FMAX], H[FMAX], elo[FMAX], ehi[FMAX];
    int lanes = !lanes_off();
    for (int64_t q = 0; q < j->n_ins; q++)
        for (int x = 2; x <= 4; x++)
            if (ins[6 * q + x] >= 0) read[ins[6 * q + x]] = 1;
    for (int64_t o = 0; o < j->n_out; o++) {
        int64_t sl = j->outs[4 * o + 1];
        if (j->outs[4 * o] == FO_RED) read[sl] = 1;
        else stored[sl] = 1;
    }
    for (int64_t i = 0; i < n_in; i++) {
        int64_t d = j->in[i].d;
        j->src[i] = (uint8_t)i, j->alias[i] = 0, j->cst[i] = j->in[i].st[k] == 0, j->w32[i] = !is_f(d) && d != D_I64 && d != D_RAND;
        int scalar = j->cst[i] && j->in_rank0[i] && !is_f(d) && d != D_RAND && d != D_PTRIT;
        if (scalar) known[i] = 1, kv[i] = ld_i(d, j->in[i].p);
        L[i] = scalar ? kv[i] : d == D_RAND ? 0 : dlo(d), H[i] = scalar ? kv[i] : dhi(d);
        j->lane[i] = lanes && !is_f(d) && L[i] >= INT32_MIN && H[i] <= INT32_MAX;
    }
    for (int64_t q = 0; q < j->n_ins; q++) {
        const int64_t *c = ins + 6 * q;
        int64_t sl = n_in + q, s = c[5], d = c[1];
        int icast = c[0] == F_CAST && !is_f(s) && !is_f(d) && !is_q(s) && !is_q(d);
        int narrow_ok = !read[sl] && stored[sl];
        for (int64_t o = 0; o < j->n_out && narrow_ok; o++)
            if (j->outs[4 * o + 1] == sl && (dlo(j->od[o]) < dlo(d) || dhi(j->od[o]) > dhi(d))) narrow_ok = 0;
        j->cst[sl] = j->cst[c[2]] && (c[3] < 0 || j->cst[c[3]]) && (c[4] < 0 || j->cst[c[4]]);
        j->alias[sl] = icast && ((dlo(d) <= dlo(s) && dhi(s) <= dhi(d)) || narrow_ok);
        j->src[sl] = j->alias[sl] ? j->src[c[2]] : (uint8_t)sl;
        j->w32[sl] = j->alias[sl] ? j->w32[c[2]] : !is_f(d) && d != D_I64;
        i128 lo, hi;
        fz_exact(c, L, H, known, kv, &lo, &hi);
        elo[q] = lo, ehi[q] = hi;
        if (j->alias[sl]) {  // the source's row and values
            L[sl] = L[c[2]], H[sl] = H[c[2]], j->lane[sl] = j->lane[c[2]];
            continue;
        }
        if (is_f(d)) L[sl] = 0, H[sl] = 0;
        else if (d == D_I64) {
            if (lo < dlo(D_I64) || hi > dhi(D_I64)) lo = dlo(D_I64), hi = dhi(D_I64);  // (wraps)
            L[sl] = lo, H[sl] = hi;
        } else {
            i128 dl = dlo(d), dh = dhi(d);
            L[sl] = lo < dl ? dl : lo > dh ? dh : lo, H[sl] = hi < dl ? dl : hi > dh ? dh : hi;
        }
        j->lane[sl] = lanes && !is_f(d) && L[sl] >= INT32_MIN && H[sl] <= INT32_MAX;
    }
    // lane[] holds the slots that fit int32. A row is kept in lanes when at least as many of the instructions
    // reading it could run on lanes (their operands fit, their exact result fits) as could not (each of those
    // widens it: e.g. int32 data multiplied into int64 is gathered as int64 instead); an instruction runs on
    // lanes when its operands and its result are lanes.
    uint8_t fits[FMAX];
    int64_t n32[FMAX] = {0}, n64[FMAX] = {0};
    memcpy(fits, j->lane, sizeof fits);
    for (int64_t q = 0; q < j->n_ins; q++) {
        if (j->alias[n_in + q]) continue;
        int able = fz_op32_ok(ins + 6 * q, fits, known, kv, elo[q], ehi[q]);
        for (int x = 2; x <= 4; x++) {
            int64_t a = ins[6 * q + x];
            if (a >= 0) (able ? n32 : n64)[j->src[a]]++;
        }
    }
    for (int64_t sl = 0; sl < n_in + j->n_ins; sl++)
        if (j->src[sl] == sl) j->lane[sl] = fits[sl] && n32[sl] >= n64[sl];
    for (int64_t sl = 0; sl < n_in + j->n_ins; sl++) j->lane[sl] = j->lane[j->src[sl]];
    for (int64_t q = 0; q < j->n_ins; q++)
        j->c32[q] = lanes && !j->alias[n_in + q] && j->lane[n_in + q] &&
                    fz_op32_ok(ins + 6 * q, j->lane, known, kv, elo[q], ehi[q]);
}

static inline __attribute__((always_inline)) int fz_op64(fz_t *j, const int64_t *c, frow_t *r, frow_t *A, frow_t *B, frow_t *Cc, int64_t m);

static inline void cmp_w(int64_t op, const int32_t *a, const int32_t *b, int32_t *r, int64_t m) { CMP_LOOP(a, b, r, m) }

// instruction c on int32 lanes (fz_op32_ok): the exact result fits int32, then the dtype's saturation
static void fz_op32(const fz_t *j, const int64_t *c, int32_t *o, const int32_t *a, const int32_t *b,
                    const int32_t *h, int64_t m) {
    int64_t op = c[0], d = c[1];
    switch (op) {
        case OP_ADD: for (int64_t i = 0; i < m; i++) o[i] = a[i] + b[i]; break;
        case OP_SUB: for (int64_t i = 0; i < m; i++) o[i] = a[i] - b[i]; break;
        case OP_MUL: for (int64_t i = 0; i < m; i++) o[i] = a[i] * b[i]; break;
        case OP_AND: case OP_MIN: for (int64_t i = 0; i < m; i++) o[i] = b[i] < a[i] ? b[i] : a[i]; break;
        case OP_OR: case OP_MAX: for (int64_t i = 0; i < m; i++) o[i] = b[i] > a[i] ? b[i] : a[i]; break;
        case F_NEG: for (int64_t i = 0; i < m; i++) o[i] = -a[i]; break;
        case F_ROT: for (int64_t i = 0; i < m; i++) o[i] = (a[i] + 2) % 3 - 1; break;
        case F_ABS: for (int64_t i = 0; i < m; i++) o[i] = a[i] < 0 ? -a[i] : a[i]; break;
        case F_SIGN: for (int64_t i = 0; i < m; i++) o[i] = (a[i] > 0) - (a[i] < 0); break;
        case F_WHERE: for (int64_t i = 0; i < m; i++) o[i] = a[i] ? b[i] : h[i]; break;
        case F_CLAMP:
            for (int64_t i = 0; i < m; i++) {
                int32_t x = b[i] > a[i] ? b[i] : a[i];
                o[i] = h[i] < x ? h[i] : x;
            }
            break;
        case F_RSHR: {
            int32_t sh = b[0];
            if (sh == 0) memcpy(o, a, sizeof(int32_t) * (size_t)m);
            else if (sh >= 32) memset(o, 0, sizeof(int32_t) * (size_t)m);  // (|a| < 2^31: (a + 2^(s-1)) >> s = 0)
            else for (int64_t i = 0; i < m; i++) o[i] = (a[i] >> sh) + ((a[i] >> (sh - 1)) & 1);
            break;
        }
        case F_SHL: {
            int32_t sh = b[0];  // (the exact result fits: sh < 31 or a = 0)
            if (sh >= 31) memset(o, 0, sizeof(int32_t) * (size_t)m);
            else for (int64_t i = 0; i < m; i++) o[i] = (int32_t)((uint32_t)a[i] << sh);
            break;
        }
        case F_CAST: memcpy(o, a, sizeof(int32_t) * (size_t)m); break;
        default: cmp_w(op - F_LT, a, b, o, m); break;  // comparisons: 0 / 1
    }
    fix_w(d, o, m);
}

static inline void widen(const int32_t *w, int64_t *v, int64_t m) { for (int64_t i = 0; i < m; i++) v[i] = w[i]; }
static inline void narrow(const int64_t *v, int32_t *w, int64_t m) { for (int64_t i = 0; i < m; i++) w[i] = (int32_t)v[i]; }

// fold n values (index i0.. of a chunk) into a reduction's running value (order and rounding of rt_t_reduce)
#define FOLD_INT(V)                                                                                     \
    if (red == 0) { uint64_t s_ = a->i; for (int64_t i = i0; i < m; i++) s_ += (uint64_t)(int64_t)V[i]; a->i = s_; } \
    else if (red == 4) { u128 s_ = a->w; for (int64_t i = i0; i < m; i++) s_ += (u128)(i128)V[i]; a->w = s_; }      \
    else {                                                                                              \
        int64_t e_ = (int64_t)a->i;                                                                     \
        if (red == 1) for (int64_t i = i0; i < m; i++) e_ = V[i] > e_ ? V[i] : e_;                       \
        else for (int64_t i = i0; i < m; i++) e_ = V[i] < e_ ? V[i] : e_;                                \
        a->i = (uint64_t)e_;                                                                            \
    }

// one run: n elements starting at the given operand pointers (k = last axis), opp: per output, where its
// run starts (a reduction: its row's element). With reductions a run is a whole row or (flat mode) a
// piece of one: its values are folded in order (as rt_t_reduce does) and stored at opp, or, for a piece
// that continues a row begun in an earlier item, kept in part (combined after the parallel run).
static void fz_seg(fz_t *j, const char **ip, char **opp, int64_t n, fz_part_t *part) {
    const int64_t *prog = j->prog, *ins = prog + 2 + j->n_in;
    int64_t k = j->rank - 1, n_in = j->n_in;
    frow_t row[j->n_in + j->n_ins];  // (a VLA: only the slots in use)
    frow_t *rp[FMAX], tmp[4];         // tmp: int64 copies of lane operands / a lane result
    const uint8_t *cst = j->cst, *alias = j->alias + n_in, *lane = j->lane;
    for (int64_t sl = 0; sl < n_in + j->n_ins; sl++) rp[sl] = &row[j->src[sl]];
    facc_t acc[FOUT];
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG;
        for (int64_t i = 0; i < n_in; i++) {
            if (s0 && cst[i]) continue;
            const char *p = ip[i] + s0 * j->in[i].st[k];
            if (is_f(j->in[i].d)) gather_f(&j->in[i], k, p, m, row[i].f);
            else if (lane[i]) gather_i32(&j->in[i], k, p, m, row[i].w);
            else gather_i(&j->in[i], k, p, m, row[i].i);
        }
        for (int64_t q = 0; q < j->n_ins; q++) {
            const int64_t *c = ins + 6 * q;
            int64_t sl = n_in + q;
            if (alias[q] || (s0 && cst[sl])) continue;
            frow_t *r = rp[sl], *A = rp[c[2]], *B = c[3] >= 0 ? rp[c[3]] : NULL, *Cc = c[4] >= 0 ? rp[c[4]] : NULL;
            if (j->c32[q]) {
                fz_op32(j, c, r->w, A->w, B ? B->w : NULL, Cc ? Cc->w : NULL, m);
                continue;
            }
            if (lane[c[2]]) widen(A->w, tmp[0].i, m), A = &tmp[0];
            if (B && lane[c[3]]) widen(B->w, tmp[1].i, m), B = &tmp[1];
            if (Cc && lane[c[4]]) widen(Cc->w, tmp[2].i, m), Cc = &tmp[2];
            if (!fz_op64(j, c, lane[sl] ? &tmp[3] : r, A, B, Cc, m)) { j->failed = 1; return; }
            if (lane[sl]) narrow(tmp[3].i, r->w, m);
        }
        for (int64_t o = 0; o < j->n_out; o++) {
            const int64_t *w = j->outs + 4 * o;
            frow_t *res = rp[w[1]];
            int lw = lane[w[1]];
            if (w[0] != FO_RED) {
                int64_t os = j->out[o].st[k];
                if (is_f(j->od[o])) scatter_f(j->od[o], opp[o] + s0 * os, os, m, res->f);
                else if (lw) store_i32(&j->out[o], k, opp[o] + s0 * os, m, res->w);
                else store_i(&j->out[o], k, opp[o] + s0 * os, m, res->i);
                continue;
            }
            // fold this chunk into the row's accumulator (order and rounding of rt_t_reduce)
            int64_t red = w[2], rd = j->sd[o], i0 = 0;
            facc_t *a = &acc[o];
            if (s0 == 0) {
                if (is_f(rd)) a->f = res->f[0];
                else {
                    int64_t v0 = lw ? res->w[0] : res->i[0];
                    a->i = (uint64_t)v0, a->w = (u128)(i128)v0;
                }
                i0 = 1;
            }
            if (is_f(rd)) {
                double f = a->f;
                if (red == 0 && rd == D_F32) for (int64_t i = i0; i < m; i++) f = (float)(f + res->f[i]);
                else if (red == 0) for (int64_t i = i0; i < m; i++) f = f + res->f[i];
                else for (int64_t i = i0; i < m; i++) if (red == 2 ? res->f[i] < f : res->f[i] > f) f = res->f[i];
                a->f = f;
            } else if (lw) {
                const int32_t *v = res->w;
                FOLD_INT(v)
            } else {
                const int64_t *v = res->i;
                FOLD_INT(v)
            }
        }
    }
    if (!j->has_red) return;
    if (part) part->any = 1;
    for (int64_t o = 0; o < j->n_out; o++) {
        const int64_t *w = j->outs + 4 * o;
        if (w[0] != FO_RED) continue;
        if (part) {
            part->at[o] = opp[o], part->v[o] = acc[o];
            continue;
        }
        int64_t red = w[2];
        if (is_f(j->od[o])) st_f(j->od[o], opp[o], acc[o].f);
        else if (red == 0) *(int64_t *)opp[o] = (int64_t)acc[o].i;
        else if (red == 4) { i128 v = (i128)acc[o].w; memcpy(opp[o], &v, 16); }
        else st_i(j->od[o], opp[o], (int64_t)acc[o].i);
    }
}

// instruction c on int64 / double rows (operands and result as such); 0 on a failing element
static inline __attribute__((always_inline)) int fz_op64(fz_t *j, const int64_t *c, frow_t *r, frow_t *A, frow_t *B, frow_t *Cc, int64_t m) {
    const uint8_t *cst = j->cst, *w32 = j->w32;
    int64_t op = c[0], d = c[1];
    if (op == F_CAST) {
        int64_t s = c[5];
        if (is_f(s)) {
            if (is_f(d)) { memcpy(r->f, A->f, sizeof(double) * (size_t)m); fix_f(d, r->f, m); return 1; }
            double sc = ldexp(1.0, qn(d));
            for (int64_t i = 0; i < m; i++) {
                if (isnan(A->f[i])) return 0;
                r->i[i] = f2i(nearbyint(A->f[i] * sc), d);
            }
            return 1;
        }
        int ns = qn(s), nd = qn(d);
        if (is_f(d)) {
            if (d == D_F32 && !ns) for (int64_t i = 0; i < m; i++) r->f[i] = (float)A->i[i];
            else {
                double sc = ldexp(1.0, -ns);
                for (int64_t i = 0; i < m; i++) r->f[i] = (double)A->i[i] * sc;
                fix_f(d, r->f, m);
            }
            return 1;
        }
        if (nd > ns) for (int64_t i = 0; i < m; i++) r->i[i] = shl_i(clampi(A->i[i], INT32_MIN, INT32_MAX), nd - ns, d);
        else if (nd < ns) for (int64_t i = 0; i < m; i++) r->i[i] = rshr_i(A->i[i], ns - nd);
        else memcpy(r->i, A->i, sizeof(int64_t) * (size_t)m);
        fix_i(d, r->i, m);
        return 1;
    }
    if (op >= F_LT) {  // comparisons: operands of the source dtype, a 0 / 1 trit result
        if (is_f(c[5])) cmp_f(op - F_LT, A->f, B->f, r->i, m);
        else cmp_i(op - F_LT, A->i, B->i, r->i, m);
        return 1;
    }
    if (is_f(d)) {
        double *a = A->f, *b = B ? B->f : NULL, *o = r->f;
        if (op == F_WHERE) {  // (the mask is an integer row)
            for (int64_t i = 0; i < m; i++) o[i] = A->i[i] ? b[i] : Cc->f[i];
            fix_f(d, o, m);
            return 1;
        }
        switch (op) {
            case OP_ADD: for (int64_t i = 0; i < m; i++) o[i] = a[i] + b[i]; break;
            case OP_SUB: for (int64_t i = 0; i < m; i++) o[i] = a[i] - b[i]; break;
            case OP_MUL: for (int64_t i = 0; i < m; i++) o[i] = a[i] * b[i]; break;
            case OP_DIV: for (int64_t i = 0; i < m; i++) o[i] = a[i] / b[i]; break;
            case OP_MIN: for (int64_t i = 0; i < m; i++) o[i] = b[i] < a[i] ? b[i] : a[i]; break;
            case OP_MAX: for (int64_t i = 0; i < m; i++) o[i] = b[i] > a[i] ? b[i] : a[i]; break;
            case F_NEG: for (int64_t i = 0; i < m; i++) o[i] = -a[i]; break;
            case F_ABS: for (int64_t i = 0; i < m; i++) o[i] = fabs(a[i]); break;
            case F_SIGN: for (int64_t i = 0; i < m; i++) o[i] = a[i] > 0 ? 1.0 : a[i] < 0 ? -1.0 : a[i]; break;
            case F_CLAMP: {
                double *h = Cc->f;
                for (int64_t i = 0; i < m; i++) {
                    double x = b[i] > a[i] ? b[i] : a[i];
                    if (d == D_F32) x = (float)x;
                    o[i] = h[i] < x ? h[i] : x;
                }
                break;
            }
            default: return 0;
        }
        fix_f(d, o, m);
        return 1;
    }
    int64_t *a = A->i, *b = B ? B->i : NULL, *o = r->i;
    int qb = qn(d);
    switch (op) {
        case OP_ADD: for (int64_t i = 0; i < m; i++) o[i] = (int64_t)((uint64_t)a[i] + (uint64_t)b[i]); break;
        case OP_SUB: for (int64_t i = 0; i < m; i++) o[i] = (int64_t)((uint64_t)a[i] - (uint64_t)b[i]); break;
        case OP_MUL:
            if (qb) for (int64_t i = 0; i < m; i++) o[i] = rshr_i(a[i] * b[i], qb);
            else if ((w32[c[2]] || (cst[c[2]] && a[0] == (int32_t)a[0])) &&
                     (w32[c[3]] || (cst[c[3]] && b[0] == (int32_t)b[0])))  // (exact: |a b| < 2^62)
                for (int64_t i = 0; i < m; i++) o[i] = (int64_t)(int32_t)a[i] * (int32_t)b[i];
            else for (int64_t i = 0; i < m; i++) o[i] = (int64_t)((uint64_t)a[i] * (uint64_t)b[i]);
            break;
        case OP_DIV: case OP_FDIV:
            if (op == OP_FDIV && fdiv_const(a, b, o, m)) break;
            for (int64_t i = 0; i < m; i++) {
                if (b[i] == 0) return 0;
                o[i] = op == OP_DIV ? bdiv_i(qb ? a[i] << qb : a[i], b[i]) : fdiv_i(a[i], b[i]);
            }
            break;
        case OP_AND: case OP_MIN: for (int64_t i = 0; i < m; i++) o[i] = b[i] < a[i] ? b[i] : a[i]; break;
        case OP_OR: case OP_MAX: for (int64_t i = 0; i < m; i++) o[i] = b[i] > a[i] ? b[i] : a[i]; break;
        case F_NEG: for (int64_t i = 0; i < m; i++) o[i] = (int64_t)(0 - (uint64_t)a[i]); break;
        case F_ROT: for (int64_t i = 0; i < m; i++) o[i] = (a[i] + 2) % 3 - 1; break;
        case F_ABS: for (int64_t i = 0; i < m; i++) o[i] = a[i] < 0 ? (int64_t)(0 - (uint64_t)a[i]) : a[i]; break;
        case F_SIGN: for (int64_t i = 0; i < m; i++) o[i] = (a[i] > 0) - (a[i] < 0); break;
        case F_ISQRT:
            for (int64_t i = 0; i < m; i++) {
                if (a[i] < 0) return 0;
                o[i] = isqrt_i(a[i]);
            }
            break;
        case F_BITLEN: for (int64_t i = 0; i < m; i++) o[i] = bitlen_i(a[i]); break;
        case F_IEXP:
            for (int64_t i = 0; i < m; i++)
                if (a[i] > 0) return 0;
            iexp_row(a, o, m);
            break;
        case F_WHERE: for (int64_t i = 0; i < m; i++) o[i] = a[i] ? b[i] : Cc->i[i]; break;
        case F_RSHR: case F_SHL:
            if (cst[c[3]] && op == F_RSHR && b[0] >= 0) {  // one shift for the run
                int64_t sh = b[0];
                if (sh == 0) memcpy(o, a, sizeof(int64_t) * (size_t)m);
                else if (sh >= 64) memset(o, 0, sizeof(int64_t) * (size_t)m);
                else for (int64_t i = 0; i < m; i++) o[i] = (a[i] >> sh) + ((a[i] >> (sh - 1)) & 1);
                break;
            }
            if (cst[c[3]] && b[0] >= 0) {  // shl by one shift (shl_i; narrow: |a| < 2^31, saturated below)
                int64_t sh = b[0];
                if (d == D_I64 && sh >= 64) memset(o, 0, sizeof(int64_t) * (size_t)m);
                else if (d == D_I64) for (int64_t i = 0; i < m; i++) o[i] = (int64_t)((uint64_t)a[i] << sh);
                else for (int64_t i = 0; i < m; i++) o[i] = (int64_t)((uint64_t)a[i] << (sh > 32 ? 32 : sh));
                break;
            }
            for (int64_t i = 0; i < m; i++) {
                if (b[i] < 0) return 0;
                o[i] = op == F_RSHR ? rshr_i(a[i], b[i]) : shl_i(a[i], b[i], d);
            }
            break;
        case F_CLAMP: {
            int64_t *h = Cc->i;
            for (int64_t i = 0; i < m; i++) {
                int64_t x = b[i] > a[i] ? b[i] : a[i];
                o[i] = h[i] < x ? h[i] : x;
            }
            break;
        }
        default: return 0;
    }
    fix_i(d, o, m);
    return 1;
}

// The native kernel's element type by dtype (tern/fzk.py CTYPE): int8 for trits (also decoded ptrit), int16,
// int32, uint32 for rand32, int64
static int fzk_size(int64_t d) { return d == D_TRIT || d == D_I8 || d == D_PTRIT ? 1 : d == D_I16 ? 2 : d == D_I64 ? 8 : 4; }
static void fzk_pack(int64_t d, const int64_t *v, void *row, int64_t m) {  // int64 values -> the kernel's type
    switch (fzk_size(d)) {
        case 1: { int8_t *r = row; for (int64_t i = 0; i < m; i++) r[i] = (int8_t)v[i]; break; }
        case 2: { int16_t *r = row; for (int64_t i = 0; i < m; i++) r[i] = (int16_t)v[i]; break; }
        case 8: memcpy(row, v, sizeof(int64_t) * (size_t)m); break;
        default:
            if (d == D_RAND) { uint32_t *r = row; for (int64_t i = 0; i < m; i++) r[i] = (uint32_t)v[i]; }
            else { int32_t *r = row; for (int64_t i = 0; i < m; i++) r[i] = (int32_t)v[i]; }
    }
}
static void fzk_unpack(int64_t d, const void *row, int64_t *v, int64_t m) {
    switch (fzk_size(d)) {
        case 1: { const int8_t *r = row; for (int64_t i = 0; i < m; i++) v[i] = r[i]; break; }
        case 2: { const int16_t *r = row; for (int64_t i = 0; i < m; i++) v[i] = r[i]; break; }
        case 8: memcpy(v, row, sizeof(int64_t) * (size_t)m); break;
        default: { const int32_t *r = row; for (int64_t i = 0; i < m; i++) v[i] = r[i]; }
    }
}

// fz_seg with the program's native kernel: an input that is a contiguous run of the kernel's type is read where
// it is, any other (strided, broadcast, packed trits, rand32) gathered into a row of that type first; an output
// stored contiguously in its dtype is written where it goes, any other (strided, packed trits) through a row
// and store_i; reductions are folded by the kernel (exact integer folds: the same values as fz_seg's).
static void fz_seg_k(fz_t *j, const char **ip, char **opp, int64_t n, fz_part_t *part) {
    int64_t k = j->rank - 1, n_in = j->n_in;
    const int64_t *codes = j->prog + 2;
    int64_t tmp[SEG];
    static _Thread_local char rows[FMAX][SEG * 8], orows[FOUT][SEG * 8];  // (gathered inputs, stored outputs)
    void *kin[FMAX], *kout[FOUT];
    facc_t acc[FOUT];
    uint32_t rnd[FMAX][2];  // rand32: the first element's counter and the step (the kernel hashes them)
    // scalars: their values (the kernel reads its type's low bytes: little-endian); other inputs that never
    // move (a broadcast of one element) are gathered once
    for (int64_t i = 0; i < n_in; i++) kin[i] = j->in_rank0[i] && j->in[i].d != D_RAND ? (void *)&j->ksc[i] : rows[i];
    for (int64_t o = 0; o < j->n_out; o++) {  // the folds' identities
        int64_t red = j->outs[4 * o + 2];
        acc[o].w = 0, acc[o].f = 0;
        acc[o].i = red == 1 ? (uint64_t)INT64_MIN : red == 2 ? (uint64_t)INT64_MAX : 0;
    }
    for (int64_t s0 = 0; s0 < n; s0 += SEG) {
        int64_t m = n - s0 < SEG ? n - s0 : SEG;
        for (int64_t i = 0; i < n_in; i++) {
            const opnd_t *o = &j->in[i];
            const char *p = ip[i] + s0 * o->st[k];
            if (j->in_rank0[i] && o->d != D_RAND) continue;
            if (o->d == D_RAND) {  // (as gather_i)
                rnd[i][0] = (uint32_t)(p - rand_base) + o->key, rnd[i][1] = (uint32_t)o->st[k];
                kin[i] = rnd[i];
                continue;
            }
            if (!o->pk && o->d == codes[i] && o->d != D_RAND && o->st[k] == fzk_size(o->d)) {
                kin[i] = (void *)p;
                continue;
            }
            kin[i] = rows[i];
            if (s0 && j->cst[i]) continue;
            if (o->pk && fzk_size(codes[i]) == 1) gather_pk8(o, p, o->st[k], m, (int8_t *)rows[i]);
            else {
                gather_i(o, k, p, m, tmp);
                fzk_pack(codes[i], tmp, rows[i], m);
            }
        }
        for (int64_t o = 0; o < j->n_out; o++) {
            if (j->outs[4 * o] == FO_RED) { kout[o] = NULL; continue; }
            int64_t os = j->out[o].st[k];
            kout[o] = !j->out[o].pk && os == fzk_size(j->od[o]) ? opp[o] + s0 * os : orows[o];
        }
        if (j->kern(kin, kout, acc, m)) { j->failed = 1; return; }
        for (int64_t o = 0; o < j->n_out; o++) {
            if (kout[o] != orows[o]) continue;
            int64_t os = j->out[o].st[k];
            if (j->out[o].pk) {  // (the kernel stored trits: -1..1)
                scatter_pk8(&j->out[o], opp[o] + s0 * os, os, m, (const int8_t *)orows[o]);
                continue;
            }
            fzk_unpack(j->od[o], orows[o], tmp, m);
            store_i(&j->out[o], k, opp[o] + s0 * os, m, tmp);
        }
    }
    if (!j->has_red) return;
    if (part) part->any = 1;
    for (int64_t o = 0; o < j->n_out; o++) {
        const int64_t *w = j->outs + 4 * o;
        if (w[0] != FO_RED) continue;
        if (part) {
            part->at[o] = opp[o], part->v[o] = acc[o];
            continue;
        }
        int64_t red = w[2];
        if (red == 0) *(int64_t *)opp[o] = (int64_t)acc[o].i;
        else if (red == 4) { i128 v = (i128)acc[o].w; memcpy(opp[o], &v, 16); }
        else st_i(j->od[o], opp[o], (int64_t)acc[o].i);
    }
}

static void fz_range(fz_t *j, int64_t lo, int64_t hi, fz_part_t *part) {
    int64_t r = j->rank, last = j->shape[r - 1];
    int64_t idx[TMAX] = {0};
    int64_t rest = lo / last, j0 = lo % last;
    for (int64_t d = r - 2; d >= 0; d--) {
        idx[d] = rest % j->shape[d];
        rest /= j->shape[d];
    }
    for (int64_t k = lo; k < hi && !j->failed;) {
        const char *ip[FMAX];
        char *opp[FOUT];
        for (int64_t i = 0; i < j->n_in; i++) ip[i] = j->in[i].p;  // (inputs that never move stay there)
        for (int64_t o = 0; o < j->n_out; o++) opp[o] = (char *)j->out[o].p;
        for (int64_t d = 0; d < r - 1; d++) {
            for (int64_t x = 0; x < j->n_mov; x++) ip[j->mov[x]] += idx[d] * j->in[j->mov[x]].st[d];
            for (int64_t o = 0; o < j->n_out; o++) opp[o] += idx[d] * j->out[o].st[d];
        }
        for (int64_t x = 0; x < j->n_mov; x++) ip[j->mov[x]] += j0 * j->in[j->mov[x]].st[r - 1];
        for (int64_t o = 0; o < j->n_out; o++) opp[o] += j0 * j->out[o].st[r - 1];
        int64_t n = last - j0 < hi - k ? last - j0 : hi - k;
        (j->kern ? fz_seg_k : fz_seg)(j, ip, opp, n, j0 && j->has_red ? part : NULL);  // (only an item's first
                                                                                        // run can start mid-row)
        k += n;
        j0 = 0;
        for (int64_t d = r - 2; d >= 0; d--) {
            if (++idx[d] < j->shape[d]) break;
            idx[d] = 0;
        }
    }
}

// Elements per work item: CHUNK for a pass of a few ops, fewer for longer programs (a pass of 30 ops over a
// 128 x 128 tensor is 8 items, not 1), so the items' work stays about the same; from the program only.
static int64_t fz_chunk(const fz_t *j) {
    if (j->kern) return CHUNK / 4;  // (a native kernel: about n_ins / 8 ns per element, items of ~10-50 us)
    int64_t c =CHUNK * 4 / (j->n_ins + 2) / SEG * SEG;
    return c < 4 * SEG ? 4 * SEG : c > CHUNK ? CHUNK : c;
}

static void fz_item(void *ctx, int64_t i) {
    fz_t *j = ctx;
    int64_t lo = i * j->chunk, hi = lo + j->chunk < j->size ? lo + j->chunk : j->size;
    fz_range(j, lo, hi, j->part ? &j->part[i] : NULL);
}

static void fzr_item(void *ctx, int64_t i) {  // whole rows [i * per, ...): each folded by one thread, in order
    fz_t *j = ctx;
    int64_t n = j->shape[j->rank - 1], lo = i * j->per * n, hi = lo + j->per * n < j->size ? lo + j->per * n : j->size;
    fz_range(j, lo, hi, NULL);
}

// shape of a broadcast of two shapes, 0 if they do not broadcast
static int bshape(int64_t ra, const int64_t *a, int64_t rb, const int64_t *b, int64_t *rr, int64_t *out) {
    int64_t r = ra > rb ? ra : rb, tmp[TMAX];
    for (int64_t i = 0; i < r; i++) {
        int64_t ia = i - (r - ra), ib = i - (r - rb);
        int64_t na = ia >= 0 ? a[ia] : 1, nb = ib >= 0 ? b[ib] : 1;
        if (na != nb && na != 1 && nb != 1) return 0;
        tmp[i] = na == 1 ? nb : na;
    }
    memcpy(out, tmp, sizeof(int64_t) * (size_t)r);
    *rr = r;
    return 1;
}

// rt_gpu_lang.m: 1 if the GPU computed every output (NEW outputs: fresh contiguous tensors of the iteration
// shape; STORE outputs: written into their inputs; reductions: their reduced tensors), else 0
int64_t rt_t_gpu_fused(const int64_t *prog, const int64_t *outs, int64_t n_out, const tensor_t *const *in,
                       tensor_t *const *out, const int64_t *shape, int64_t rank);

static int same_view(const tensor_t *a, const tensor_t *b) {
    if (a->data != b->data || a->rank != b->rank || a->dtype != b->dtype) return 0;
    if (a->dtype == D_PTRIT && (PK_R0(a) != PK_R0(b) || PK_C0(a) != PK_C0(b))) return 0;  // (the views' origins)
    for (int64_t i = 0; i < a->rank; i++)
        if (a->shape[i] != b->shape[i] || (a->shape[i] > 1 && a->stride[i] != b->stride[i])) return 0;
    return 1;
}

// May the pass store into the STORE outputs' tensors while it reads its inputs? An input in the same
// buffer as a store's destination must be that very view (element i is read before it is written, by the
// same thread), read only by instructions placed before the assign in source order (mark) and by no
// output after it; two stores into one buffer must be the same view (the later one wins, as in order).
static int fallible(const fz_t *j, const tensor_t *const *in) {  // can an instruction fail on some element?
    const int64_t *ins = j->prog + 2 + j->n_in;
    for (int64_t q = 0; q < j->n_ins; q++) {
        const int64_t *c = ins + 6 * q;
        int64_t op = c[0];
        if ((op == OP_DIV || op == OP_FDIV) && !is_f(c[1]) && c[3] < j->n_in && in[c[3]]->rank == 0 &&
            ld_i(in[c[3]]->dtype, in[c[3]]->data) != 0)
            continue;  // (an integer division by a nonzero scalar cannot fail)
        if (op == OP_DIV || op == OP_FDIV || op == F_ISQRT || op == F_IEXP || (op == F_CAST && is_f(c[5]))) return 1;
        if (op == F_RSHR || op == F_SHL) {  // fine for a scalar shift >= 0
            if (c[3] >= j->n_in || in[c[3]]->rank != 0 || ld_i(in[c[3]]->dtype, in[c[3]]->data) < 0) return 1;
        }
    }
    return 0;
}

static int stores_ok(const fz_t *j, const tensor_t *const *in) {
    const int64_t *ins = j->prog + 2 + j->n_in;
    int aliased = 0;
    for (int64_t o = 0; o < j->n_out; o++) {
        const int64_t *w = j->outs + 4 * o;
        if (w[0] != FO_STORE) continue;
        const tensor_t *dst = in[w[2]];
        for (int64_t p = 0; p < o; p++)
            if (j->outs[4 * p] == FO_STORE && in[j->outs[4 * p + 2]]->buf == dst->buf && !same_view(in[j->outs[4 * p + 2]], dst))
                return 0;
        for (int64_t i = 0; i < j->n_in; i++) {
            if (i == w[2] || in[i]->dtype == D_RAND || in[i]->rank == 0 || in[i]->buf != dst->buf) continue;
            if (!same_view(in[i], dst)) return 0;
            aliased = 1;
            for (int64_t q = w[3]; q < j->n_ins; q++)
                for (int x = 2; x <= 4; x++)
                    if (ins[6 * q + x] == i) return 0;
            for (int64_t p = o + 1; p < j->n_out; p++)
                if (j->outs[4 * p + 1] == i || (j->outs[4 * p] == FO_STORE && j->outs[4 * p + 2] == i)) return 0;
        }
        for (int64_t p = o + 1; p < j->n_out; p++)  // a later output reading the destination itself
            if (j->outs[4 * p + 1] == w[2]) return 0;
        for (int64_t q = w[3]; q < j->n_ins; q++)
            for (int x = 2; x <= 4; x++)
                if (ins[6 * q + x] == w[2]) return 0;
        for (int64_t q = 0; q < w[3] && !aliased; q++)
            for (int x = 2; x <= 4; x++)
                if (ins[6 * q + x] == w[2]) aliased = 1;
        for (int64_t p = 0; p < o && !aliased; p++)
            if (j->outs[4 * p + 1] == w[2]) aliased = 1;
    }
    // a pass that failed part way through would leave a read input changed for the op-by-op fallback
    return !aliased || !fallible(j, in);
}

// The pass: outs[] receives the NEW and RED outputs' tensors (NULL for stores). 1, or 0 (nothing stored
// that the op-by-op fallback would not store again with the same values... see rt_t_fused_multi).
static int fused_run(const int64_t *prog, const int64_t *outs, int64_t n_out, const int64_t *sp, tensor_t **res) {
    fz_t j = {prog, outs, prog[0], prog[1], n_out};
    if (j.n_in + j.n_ins > FMAX || n_out > FOUT || n_out < 1) return 0;
    const tensor_t *in[FMAX];
    int64_t ranks[FMAX], shapes[FMAX][TMAX];
    for (int64_t i = 0; i < j.n_in; i++) {
        in[i] = (const tensor_t *)sp[2 * (j.n_in - 1 - i)];
        ready(in[i], NULL, NULL);  // an open GPU batch, pending results first
        if (in[i]->dtype == D_I128) return 0;  // (op by op)
        ranks[i] = in[i]->rank;
        memcpy(shapes[i], in[i]->shape, sizeof shapes[i]);
    }
    for (int64_t o = 0; o < n_out; o++)  // a store: a queued GPU kernel may read its destination
        if (outs[4 * o] == FO_STORE && outs[4 * o + 2] < j.n_in) ready_w((tensor_t *)in[outs[4 * o + 2]], NULL);
    const int64_t *ins = prog + 2 + j.n_in;
    for (int64_t q = 0; q < j.n_ins; q++) {  // shapes in program order: a mismatch fails like the unfused op
        const int64_t *c = ins + 6 * q;
        int64_t s = j.n_in + q, r = ranks[c[2]];
        memcpy(shapes[s], shapes[c[2]], sizeof shapes[s]);
        for (int x = 3; x <= 4; x++)
            if (c[x] >= 0 && !bshape(r, shapes[s], ranks[c[x]], shapes[c[x]], &r, shapes[s])) return 0;
        ranks[s] = r;
    }
    // one iteration shape: every output's slot has it (a store's destination too)
    int64_t s0 = outs[1];
    j.rank = ranks[s0];
    memcpy(j.shape, shapes[s0], sizeof j.shape);
    for (int64_t o = 0; o < n_out; o++) {
        const int64_t *w = outs + 4 * o;
        if (ranks[w[1]] != j.rank || memcmp(shapes[w[1]], j.shape, sizeof(int64_t) * (size_t)j.rank)) return 0;
        if (w[0] == FO_STORE &&
            (in[w[2]]->rank != j.rank || memcmp(in[w[2]]->shape, j.shape, sizeof(int64_t) * (size_t)j.rank)))
            return 0;
        if (w[0] == FO_STORE && (in[w[2]]->dtype == D_RAND || is_f(in[w[2]]->dtype) != is_f(slot_dtype(&j, w[1]))))
            return 0;
        // A ptrit store: a byte holds 3 trits of one matrix row, so every byte must belong to one work item
        // (whole iteration rows, fz_needs_rows): the iteration rows must be matrix rows (not a transposed
        // view's columns, which share bytes)
        if (w[0] == FO_STORE && in[w[2]]->dtype == D_PTRIT && in[w[2]]->rank == 2 && in[w[2]]->shape[0] > 1 &&
            in[w[2]]->stride[0] == PK_COL)
            return 0;
    }
    j.size = 1;
    for (int64_t i = 0; i < j.rank; i++) j.size *= j.shape[i];
    if (!j.size || !j.rank) return 0;
    for (int64_t i = 0; i < j.n_in; i++) {
        j.in[i] = operand(in[i], j.rank, j.shape), j.in_rank0[i] = in[i]->rank == 0;
        int mv = 0;
        for (int64_t d = 0; d < j.rank; d++) mv |= j.in[i].st[d] != 0;
        if (mv) j.mov[j.n_mov++] = i;
        if (j.in_rank0[i] && in[i]->dtype != D_RAND && !is_f(in[i]->dtype) && in[i]->dtype != D_PTRIT)
            j.ksc[i] = ld_i(in[i]->dtype, in[i]->data);
    }
    if (!stores_ok(&j, in)) return 0;
    tensor_t *made[FOUT];
    int64_t rr = j.rank - 1, rs[TMAX] = {1};
    for (int64_t i = 0; i < rr; i++) rs[i] = j.shape[i];
    for (int64_t o = 0; o < n_out; o++) {
        const int64_t *w = outs + 4 * o;
        int64_t sd = slot_dtype(&j, w[1]);
        if (sd == D_RAND) sd = D_I64;  // (rand32's values are int64)
        j.sd[o] = sd;
        if (w[0] == FO_NEW) {
            j.od[o] = w[2];
            made[o] = new_like_shape(w[2], j.rank, j.shape);
            j.out[o] = operand(made[o], j.rank, j.shape);
        } else if (w[0] == FO_STORE) {
            made[o] = NULL;
            j.od[o] = in[w[2]]->dtype;
            j.out[o] = operand(in[w[2]], j.rank, j.shape);
        } else {  // the reduced result: one element per row, laid out like rt_t_reduce's
            int64_t red = w[2], od = red == 4 ? D_I128 : red == 0 && !is_f(sd) ? D_I64 : sd;
            if ((red == 4 && is_f(sd)) || (red != 0 && red != 1 && red != 2 && red != 4)) return 0;
            j.has_red = 1;
            j.od[o] = od;
            made[o] = new_like_shape(od, rr ? rr : 1, rs);
            j.out[o] = (opnd_t){made[o]->data, {0}, od};
            for (int64_t i = 0; i < rr; i++) j.out[o].st[i] = made[o]->stride[i] * esize(od);
        }
    }
    fz_plan(&j);
    j.kern = fzk_off() ? NULL : (int (*)(void *const *, void *const *, facc_t *, int64_t))(uintptr_t)prog[-1];
    if (j.kern) {  // (the kernel reads and writes int64 rows)
        memset(j.lane, 0, sizeof j.lane);
        memset(j.c32, 0, sizeof j.c32);
    }
    int any_pk = 0;  // (packed trits are read and written in place on the CPU only)
    for (int64_t i = 0; i < j.n_in; i++) any_pk |= in[i]->dtype == D_PTRIT;
    if (!any_pk && rt_t_gpu_fused(prog, outs, n_out, in, made, j.shape, j.rank)) {
        memcpy(res, made, sizeof(tensor_t *) * (size_t)n_out);
        return 1;
    }
    j.rows = fz_needs_rows(&j);
    int64_t n = j.shape[j.rank - 1], items;
    if (j.rows) {
        j.chunk = fz_chunk(&j);
        j.per = (j.chunk + n - 1) / n;
        items = (j.size / n + j.per - 1) / j.per;
    } else {
        j.chunk = fz_chunk(&j);
        items = (j.size + j.chunk - 1) / j.chunk;
        if (j.has_red && j.chunk % n && items > 1) {  // rows that may straddle items: partials per item
            j.part = calloc((size_t)items, sizeof(fz_part_t));
            if (!j.part) return 0;
        }
    }
    rt_kernel_par(items, j.kern ? j.size * (1 + j.n_ins / 8) : j.size * j.n_ins, &j, j.rows ? fzr_item : fz_item);
    if (j.part) {  // the pieces of rows begun in earlier items, in item order (exact integer folds)
        for (int64_t it = 0; it < items && !j.failed; it++) {
            fz_part_t *p = &j.part[it];
            if (!p->any) continue;
            for (int64_t o = 0; o < n_out; o++) {
                const int64_t *w = outs + 4 * o;
                if (w[0] != FO_RED) continue;
                char *at = p->at[o];
                if (w[2] == 0) *(int64_t *)at = (int64_t)((uint64_t) * (int64_t *)at + p->v[o].i);
                else if (w[2] == 4) {
                    i128 v;
                    memcpy(&v, at, 16);
                    v = (i128)((u128)v + p->v[o].w);
                    memcpy(at, &v, 16);
                } else {
                    int64_t a = ld_i(j.od[o], at), b = (int64_t)p->v[o].i;
                    st_i(j.od[o], at, w[2] == 1 ? (b > a ? b : a) : (b < a ? b : a));
                }
            }
        }
        free(j.part);
    }
    if (j.failed) return 0;
    memcpy(res, made, sizeof(tensor_t *) * (size_t)n_out);
    return 1;
}

// Several outputs from one pass (a `fused { ... }` block): prog with its output table (above); res gets
// one tensor per output (NULL for stores; a reduction of a rank-1 iteration has shape [1]). 0 when the
// pass cannot run as one: the compiled code then runs the block's ops one by one. (A pass that fails part
// way may have stored some elements: the fallback stores the same values again, from inputs that the
// stores did not change, see stores_ok.)
int64_t rt_t_fused_multi(const int64_t *prog, const int64_t *sp, tensor_t **res) {
    const int64_t *outs = prog + 2 + prog[0] + 6 * prog[1];
    return fused_run(prog, outs + 1, outs[0], sp, res);
}

tensor_t *rt_t_fused(const int64_t *prog, const int64_t *sp) {
    int64_t n_ins = prog[1], out[4] = {FO_NEW, prog[0] + n_ins - 1, prog[2 + prog[0] + 6 * (n_ins - 1) + 1], 0};
    tensor_t *r;
    return fused_run(prog, out, 1, sp, &r) ? r : NULL;
}

// A fused elementwise program followed by a reduction over the last axis (red: 0 tsum, 1 tmax, 2 tmin, 4 the
// exact sum into int128 of an integer program: tsum(cast(x, "int128"))),
// without materializing the elementwise result: the same bits as rt_t_reduce of rt_t_fused. A rank-1
// result has shape [1] (rt_t_first gives its element). NULL where rt_t_fused fails, and for empty rows.
tensor_t *rt_t_fused_reduce(const int64_t *prog, const int64_t *sp, int64_t red) {
    int64_t out[4] = {FO_RED, prog[0] + prog[1] - 1, red, 0};
    tensor_t *r;
    return fused_run(prog, out, 1, sp, &r) ? r : NULL;
}

int64_t rt_t_first(const tensor_t *t) { ready(t, NULL, NULL); return elem_slot(t, t->data); }

// rand32 as a fused-pass input: a tensor header of dtype D_RAND with rand32's shape and no data (the key in
// its buffer header); the same errors as rt_t_rand32. rt_t_rand_mat makes the real tensor (the op-by-op
// fallback). Never seen by any other operation.
tensor_t *rt_t_rand_lazy(const list_t *shape, int64_t seed, int64_t ctr) {
    int64_t s[TMAX];
    if (shape->len < 1 || shape->len > TMAX) FAIL("rand32(): the shape must be a list of 1..%d ints", TMAX);
    tensor_t *t = rt_alloc(sizeof *t);
    t->dtype = D_RAND, t->rank = shape->len;
    int64_t size = 1;
    for (int64_t i = shape->len - 1; i >= 0; i--) {
        s[i] = shape->items[i];
        if (s[i] < 0) FAIL("rand32(): bad dimension %lld", (long long)s[i]);
        t->shape[i] = s[i], t->stride[i] = size;
        size *= s[i];
    }
    t->size = size;
    t->buf = rt_alloc(sizeof(tbuf_t));
    t->buf->version = prng_key(seed, ctr);
    t->data = rand_base;
    return t;
}

tensor_t *rt_t_rand_mat(const tensor_t *t) {
    if (t->dtype != D_RAND) return (tensor_t *)t;
    tensor_t *o = t_new(D_I64, t->rank, t->shape, 0);
    rnd_t j = {(int64_t *)o->data, o->size, (uint32_t)t->buf->version};
    if (j.n) rt_kernel_par((j.n + CHUNK - 1) / CHUNK, j.n, &j, rnd_item);
    return o;
}

// ---------------------------------------------------------------- tensor logic helpers
// The operations the tensor equations of `equations { ... }` lower to (tern/equations.py; tern/tensor.py is the
// reference): float functions, relu / step, widen, tmean, and the index functions shift / unfold / tconcat
// (pure data movement: elements are copied as bytes, a new element is all zero bytes, 0 in every dtype).

static const char *tl_at(const tensor_t *a, const int64_t *idx) {  // the element at a multi-index
    const char *p = a->data;
    int64_t es = esize(a->dtype);
    for (int64_t d = 0; d < a->rank; d++) p += idx[d] * a->stride[d] * es;
    return p;
}

static int tl_next(int64_t *idx, const int64_t *shape, int64_t rank) {  // row-major increment; 0 at the end
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (++idx[d] < shape[d]) return 1;
        idx[d] = 0;
    }
    return 0;
}

static void tl_axis(const tensor_t *a, int64_t axis, const char *what) {
    if (axis < 0 || axis >= a->rank)
        FAIL("%s: axis %lld out of range for a rank-%lld tensor", what, (long long)axis, (long long)a->rank);
}

// op: 0 texp, 1 tlog, 2 tsqrt, 3 ttanh, 4 sigmoid (1 / (1 + exp(-x))), 5 tsin, 6 tcos; computed in double, rounded
// to the dtype
tensor_t *rt_t_fmath(const tensor_t *a, int64_t op) {
    ready(a, NULL, NULL);
    tensor_t *o = t_new(a->dtype, a->rank, a->shape, 0);
    int64_t idx[TMAX] = {0}, es = esize(a->dtype);
    if (o->size)
        for (int64_t i = 0;; i++) {
            double x = ld_f(a->dtype, tl_at(a, idx)), y;
            switch (op) {
                case 0: y = exp(x); break;
                case 1: y = log(x); break;
                case 2: y = sqrt(x); break;
                case 3: y = tanh(x); break;
                case 5: y = sin(x); break;
                case 6: y = cos(x); break;
                default: {
                    volatile double e = exp(-x);  // (no contraction: the interpreter's 1.0 / (1.0 + e))
                    y = 1.0 / (1.0 + e);
                }
            }
            st_f(a->dtype, o->data + i * es, y);
            if (!tl_next(idx, a->shape, a->rank)) break;
        }
    return o;
}

tensor_t *rt_t_relu(const tensor_t *a) { return rt_t_binary(a, rt_t_scalar(0, a->dtype, 0), 7); }

tensor_t *rt_t_step(const tensor_t *a) {  // gt(a, 0): the scalar compared exactly, as rt_t_compare's callers make it
    int64_t sd = is_f(a->dtype) ? D_F64 : is_q(a->dtype) ? a->dtype : D_I64;
    return rt_t_compare(a, rt_t_scalar(0, sd, 0), 2);
}

tensor_t *rt_t_widen(const tensor_t *a) {
    if (is_f(a->dtype)) return (tensor_t *)a;
    if (a->dtype == D_I128 || is_q(a->dtype)) {
        char n[16];
        dname(a->dtype, n);
        FAIL("widen() is not defined on %s tensors", n);
    }
    return rt_t_cast(a, D_I64);
}

// the mean over the last axis: tsum / n with tensor '/' (rank 1: the scalar slot, as rt_t_reduce)
int64_t rt_t_tmean(const tensor_t *a) {
    int64_t n = a->shape[a->rank - 1];
    if (n == 0) FAIL("tmean() of an empty tensor");
    const tensor_t *b = a;
    if (a->rank == 1) {
        tensor_t *v = t_view(a);
        v->rank = 2, v->shape[0] = 1, v->shape[1] = n, v->stride[1] = a->stride[0], v->stride[0] = n * a->stride[0];
        b = v;
    }
    tensor_t *s = (tensor_t *)rt_t_reduce(b, 0);
    tensor_t *r = rt_t_binary(s, rt_t_scalar(n, s->dtype, 0), 3);
    return a->rank == 1 ? elem_slot(r, r->data) : (int64_t)r;
}

// out[.., v, ..] = a[.., v + k, ..] along axis; 0 where v + k is outside the axis
tensor_t *rt_t_shift(const tensor_t *a, int64_t axis, int64_t k) {
    ready(a, NULL, NULL);
    tl_axis(a, axis, "shift()");
    tensor_t *o = t_new(a->dtype, a->rank, a->shape, 1);
    int64_t idx[TMAX] = {0}, src[TMAX], es = esize(a->dtype), n = a->shape[axis];
    if (o->size)
        for (int64_t i = 0;; i++) {
            int64_t v = idx[axis] + k;
            if (v >= 0 && v < n) {
                memcpy(src, idx, sizeof src);
                src[axis] = v;
                memcpy(o->data + i * es, tl_at(a, src), (size_t)es);
            }
            if (!tl_next(idx, a->shape, a->rank)) break;
        }
    return o;
}

// a new axis of length k after axis: out[.., v, w, ..] = a[.., v + w, ..]; 0 where v + w is outside
tensor_t *rt_t_unfold(const tensor_t *a, int64_t axis, int64_t k) {
    ready(a, NULL, NULL);
    tl_axis(a, axis, "unfold()");
    if (k < 0) FAIL("unfold(): the window length must be >= 0, got %lld", (long long)k);
    if (a->rank + 1 > TMAX) FAIL("unfold(): result rank above %d", TMAX);
    int64_t shape[TMAX], r = a->rank + 1;
    for (int64_t d = 0, s = 0; d < r; d++) shape[d] = d == axis + 1 ? k : a->shape[s++];
    tensor_t *o = t_new(a->dtype, r, shape, 1);
    int64_t idx[TMAX] = {0}, src[TMAX], es = esize(a->dtype), n = a->shape[axis];
    if (o->size)
        for (int64_t i = 0;; i++) {
            for (int64_t d = 0; d < a->rank; d++) src[d] = idx[d < axis + 1 ? d : d + 1];
            src[axis] = idx[axis] + idx[axis + 1];
            if (src[axis] < n) memcpy(o->data + i * es, tl_at(a, src), (size_t)es);
            if (!tl_next(idx, shape, r)) break;
        }
    return o;
}

// x and y joined along axis (the checker makes the dtypes and ranks equal)
tensor_t *rt_t_tconcat(const tensor_t *x, const tensor_t *y, int64_t axis) {
    ready(x, y, NULL);
    tl_axis(x, axis, "tconcat()");
    for (int64_t d = 0; d < x->rank; d++)
        if (d != axis && x->shape[d] != y->shape[d]) {
            char a[160], b[160];
            fmt_shape(a, sizeof a, x->shape, x->rank);
            fmt_shape(b, sizeof b, y->shape, y->rank);
            FAIL("tconcat(): shapes %s and %s differ off axis %lld", a, b, (long long)axis);
        }
    int64_t shape[TMAX];
    for (int64_t d = 0; d < x->rank; d++) shape[d] = d == axis ? x->shape[d] + y->shape[d] : x->shape[d];
    tensor_t *o = t_new(x->dtype, x->rank, shape, 0);
    int64_t idx[TMAX] = {0}, src[TMAX], es = esize(x->dtype), nx = x->shape[axis];
    if (o->size)
        for (int64_t i = 0;; i++) {
            memcpy(src, idx, sizeof src);
            const tensor_t *s = x;
            if (idx[axis] >= nx) s = y, src[axis] -= nx;
            memcpy(o->data + i * es, tl_at(s, src), (size_t)es);
            if (!tl_next(idx, shape, x->rank)) break;
        }
    return o;
}

// zeros / ones of a tensor's dtype and shape (ones: the value 1, as rt_t_scalar converts it)
tensor_t *rt_t_zeros_like(const tensor_t *a) { return t_new(a->dtype, a->rank, a->shape, 1); }

tensor_t *rt_t_ones_like(const tensor_t *a) {
    tensor_t *o = t_new(a->dtype, a->rank, a->shape, 0);
    const tensor_t *one = rt_t_scalar(1, a->dtype, 0);
    int64_t es = esize(a->dtype);
    for (int64_t i = 0; i < o->size; i++) memcpy(o->data + i * es, one->data, (size_t)es);
    return o;
}

static int tl_bcastable(const tensor_t *t, const tensor_t *like) {
    if (t->rank > like->rank) return 0;
    int64_t extra = like->rank - t->rank;
    for (int64_t j = 0; j < t->rank; j++)
        if (t->shape[j] != 1 && t->shape[j] != like->shape[extra + j]) return 0;
    return 1;
}

// t broadcast to like's shape (numpy rules from the last axis)
tensor_t *rt_t_bcast(const tensor_t *t, const tensor_t *like) {
    ready(t, NULL, NULL);
    if (!tl_bcastable(t, like)) {
        char a[160], b[160];
        fmt_shape(a, sizeof a, t->shape, t->rank);
        fmt_shape(b, sizeof b, like->shape, like->rank);
        FAIL("bcast(): cannot broadcast %s to %s", a, b);
    }
    tensor_t *o = t_new(t->dtype, like->rank, like->shape, 0);
    int64_t idx[TMAX] = {0}, src[TMAX] = {0}, es = esize(t->dtype), extra = like->rank - t->rank;
    if (o->size)
        for (int64_t i = 0;; i++) {
            for (int64_t j = 0; j < t->rank; j++) src[j] = t->shape[j] == 1 ? 0 : idx[extra + j];
            memcpy(o->data + i * es, tl_at(t, src), (size_t)es);
            if (!tl_next(idx, like->shape, like->rank)) break;
        }
    return o;
}

// t summed down to like's shape (the adjoint of broadcasting): integers exactly in int64, saturated to the dtype
// once; floats added into each output element in t's row-major order, rounded to the dtype at every step
tensor_t *rt_t_sum_like(const tensor_t *t, const tensor_t *like) {
    ready(t, NULL, NULL);
    int64_t extra = t->rank - like->rank;
    int ok = extra >= 0;
    for (int64_t k = 0; ok && k < like->rank; k++)
        ok = like->shape[k] == 1 || like->shape[k] == t->shape[extra + k];
    if (!ok) {
        char a[160], b[160];
        fmt_shape(a, sizeof a, t->shape, t->rank);
        fmt_shape(b, sizeof b, like->shape, like->rank);
        FAIL("sum_like(): cannot sum %s down to %s", a, b);
    }
    tensor_t *o = t_new(t->dtype, like->rank, like->shape, 1);
    int f = is_f(t->dtype);
    uint64_t *acc = f ? NULL : rt_alloc_atomic_zeroed((size_t)(o->size ? o->size : 1) * 8);
    int64_t idx[TMAX] = {0}, es = esize(t->dtype);
    if (t->size)
        for (;;) {
            int64_t lin = 0;
            for (int64_t k = 0; k < like->rank; k++) lin = lin * like->shape[k] + (like->shape[k] == 1 ? 0 : idx[extra + k]);
            const char *p = tl_at(t, idx);
            if (f) {
                char *q = o->data + lin * es;
                st_f(t->dtype, q, ld_f(t->dtype, q) + ld_f(t->dtype, p));
            } else {
                acc[lin] += (uint64_t)ld_i(t->dtype, p);
            }
            if (!tl_next(idx, t->shape, t->rank)) break;
        }
    if (!f)
        for (int64_t i = 0; i < o->size; i++) st_i(t->dtype, o->data + i * es, (int64_t)acc[i]);
    return o;
}

// the adjoint of unfold(x, axis, k): out[.., v, ..] = sum over w (ascending) of t[.., v - w, w, ..], v - w >= 0
tensor_t *rt_t_tfold(const tensor_t *t, int64_t axis) {
    ready(t, NULL, NULL);
    if (axis < 0 || axis >= t->rank - 1)
        FAIL("tfold(): axis %lld out of range for a rank-%lld tensor (axes axis and axis + 1 are folded)",
             (long long)axis, (long long)t->rank);
    int64_t shape[TMAX], r = t->rank - 1;
    for (int64_t d = 0; d < r; d++) shape[d] = t->shape[d < axis + 1 ? d : d + 1];
    tensor_t *o = t_new(t->dtype, r, shape, 1);
    int64_t n = t->shape[axis], k = t->shape[axis + 1], idx[TMAX] = {0}, src[TMAX], es = esize(t->dtype);
    int64_t m = k < n ? k : n;
    if (o->size)
        for (int64_t i = 0;; i++) {
            for (int64_t d = 0; d < r; d++) src[d < axis + 1 ? d : d + 1] = idx[d];
            int64_t v = idx[axis];
            if (is_f(t->dtype)) {
                double acc = 0.0;
                for (int64_t w = 0; w < m && w <= v; w++) {
                    src[axis] = v - w, src[axis + 1] = w;
                    acc = acc + ld_f(t->dtype, tl_at(t, src));
                    if (t->dtype == D_F32) acc = (float)acc;
                }
                st_f(t->dtype, o->data + i * es, acc);
            } else {
                uint64_t acc = 0;
                for (int64_t w = 0; w < m && w <= v; w++) {
                    src[axis] = v - w, src[axis + 1] = w;
                    acc += (uint64_t)ld_i(t->dtype, tl_at(t, src));
                }
                st_i(t->dtype, o->data + i * es, (int64_t)acc);
            }
            if (!tl_next(idx, shape, r)) break;
        }
    return o;
}

tensor_t *rt_t_trange(int64_t n) {
    if (n < 0) FAIL("trange(): length %lld < 0", (long long)n);
    tensor_t *o = t_new(D_I64, 1, &n, 0);
    for (int64_t i = 0; i < n; i++) ((int64_t *)o->data)[i] = i;
    return o;
}

tensor_t *rt_t_tzeros(const tensor_t *t, const list_t *dims) {
    int64_t s[TMAX];
    if (dims->len < 1 || dims->len > TMAX) FAIL("tzeros(): the shape must be a list of 1..%d ints", TMAX);
    for (int64_t i = 0; i < dims->len; i++) s[i] = dims->items[i];
    for (int64_t i = 0; i < dims->len; i++)
        if (s[i] < 0) {
            char b[160];
            fmt_shape(b, sizeof b, s, dims->len);
            FAIL("tzeros(): bad shape %s", b);
        }
    return t_new(t->dtype, dims->len, s, 1);
}

// the diagonal of axes a < b (one length): axis b removed
tensor_t *rt_t_tdiag(const tensor_t *t, int64_t a, int64_t b) {
    ready(t, NULL, NULL);
    if (!(0 <= a && a < b && b < t->rank))
        FAIL("tdiag(): axes %lld and %lld must satisfy 0 <= a < b < %lld (the rank)", (long long)a, (long long)b,
             (long long)t->rank);
    if (t->shape[a] != t->shape[b])
        FAIL("tdiag(): axes %lld and %lld have lengths %lld and %lld", (long long)a, (long long)b,
             (long long)t->shape[a], (long long)t->shape[b]);
    int64_t shape[TMAX], r = t->rank - 1;
    for (int64_t d = 0; d < r; d++) shape[d] = t->shape[d < b ? d : d + 1];
    tensor_t *o = t_new(t->dtype, r, shape, 0);
    int64_t idx[TMAX] = {0}, src[TMAX], es = esize(t->dtype);
    if (o->size)
        for (int64_t i = 0;; i++) {
            for (int64_t d = 0; d < r; d++) src[d < b ? d : d + 1] = idx[d];
            src[b] = idx[a];
            memcpy(o->data + i * es, tl_at(t, src), (size_t)es);
            if (!tl_next(idx, shape, r)) break;
        }
    return o;
}

// the adjoint of tdiag: a new axis at b (a < b <= rank) of axis a's length, t on the diagonal, 0 elsewhere
tensor_t *rt_t_tdiag_embed(const tensor_t *t, int64_t a, int64_t b) {
    ready(t, NULL, NULL);
    if (!(0 <= a && a < b && b <= t->rank))
        FAIL("tdiag_embed(): axes %lld and %lld must satisfy 0 <= a < b <= %lld (the rank)", (long long)a,
             (long long)b, (long long)t->rank);
    if (t->rank + 1 > TMAX) FAIL("tdiag_embed(): result rank above %d", TMAX);
    int64_t shape[TMAX], r = t->rank + 1;
    for (int64_t d = 0, k = 0; d < r; d++) shape[d] = d == b ? t->shape[a] : t->shape[k++];
    tensor_t *o = t_new(t->dtype, r, shape, 1);
    int64_t idx[TMAX] = {0}, src[TMAX], es = esize(t->dtype);
    if (o->size)
        for (int64_t i = 0;; i++) {
            if (idx[a] == idx[b]) {
                for (int64_t d = 0, k = 0; d < r; d++)
                    if (d != b) src[k++] = idx[d];
                memcpy(o->data + i * es, tl_at(t, src), (size_t)es);
            }
            if (!tl_next(idx, shape, r)) break;
        }
    return o;
}

// t extended with zeros to a shape (each dimension at least t's): t at the origin
tensor_t *rt_t_tpad(const tensor_t *t, const list_t *dims) {
    ready(t, NULL, NULL);
    int64_t s[TMAX];
    if (dims->len != t->rank) FAIL("tpad(): the shape must be a list of %lld ints (the tensor's rank)", (long long)t->rank);
    for (int64_t d = 0; d < t->rank; d++) s[d] = dims->items[d];
    for (int64_t d = 0; d < t->rank; d++)
        if (s[d] < t->shape[d]) {
            char a[160], b[160];
            fmt_shape(a, sizeof a, t->shape, t->rank);
            fmt_shape(b, sizeof b, s, t->rank);
            FAIL("tpad(): cannot pad %s to %s", a, b);
        }
    tensor_t *o = t_new(t->dtype, t->rank, s, 1);
    int64_t idx[TMAX] = {0}, es = esize(t->dtype);
    if (t->size)
        for (;;) {
            int64_t lin = 0;
            for (int64_t d = 0; d < t->rank; d++) lin = lin * s[d] + idx[d];
            memcpy(o->data + lin * es, tl_at(t, idx), (size_t)es);
            if (!tl_next(idx, t->shape, t->rank)) break;
        }
    return o;
}

// the leading part of t (each dimension at most t's): the adjoint of tpad
tensor_t *rt_t_tcrop(const tensor_t *t, const list_t *dims) {
    ready(t, NULL, NULL);
    int64_t s[TMAX];
    if (dims->len != t->rank) FAIL("tcrop(): the shape must be a list of %lld ints (the tensor's rank)", (long long)t->rank);
    for (int64_t d = 0; d < t->rank; d++) s[d] = dims->items[d];
    for (int64_t d = 0; d < t->rank; d++)
        if (s[d] < 0 || s[d] > t->shape[d]) {
            char a[160], b[160];
            fmt_shape(a, sizeof a, t->shape, t->rank);
            fmt_shape(b, sizeof b, s, t->rank);
            FAIL("tcrop(): cannot crop %s to %s", a, b);
        }
    tensor_t *o = t_new(t->dtype, t->rank, s, 0);
    int64_t idx[TMAX] = {0}, es = esize(t->dtype);
    if (o->size)
        for (int64_t i = 0;; i++) {
            memcpy(o->data + i * es, tl_at(t, idx), (size_t)es);
            if (!tl_next(idx, s, t->rank)) break;
        }
    return o;
}

// the equi-join of two integer key vectors: the (i, j) with ka[i] == kb[j], by i then j, as an int64 (m, 2) tensor.
// ord (the positions 0..n-1) sorted by key with a stable merge sort (equal keys stay in ascending position)
static void sj_sort(int64_t *ord, int64_t *tmp, const int64_t *key, int64_t n) {
    for (int64_t w = 1; w < n; w *= 2) {
        for (int64_t lo = 0; lo < n; lo += 2 * w) {
            int64_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n, i = lo, j = mid, k = lo;
            while (i < mid && j < hi) tmp[k++] = key[ord[j]] < key[ord[i]] ? ord[j++] : ord[i++];
            while (i < mid) tmp[k++] = ord[i++];
            while (j < hi) tmp[k++] = ord[j++];
        }
        memcpy(ord, tmp, (size_t)n * sizeof *ord);
    }
}

tensor_t *rt_t_sjoin(const tensor_t *ka, const tensor_t *kb) {
    ready(ka, kb, NULL);
    const tensor_t *ks[2] = {ka, kb};
    for (int q = 0; q < 2; q++)
        if (ks[q]->rank != 1 || is_f(ks[q]->dtype) || ks[q]->dtype == D_I128) {
            char n[16];
            dname(ks[q]->dtype, n);
            FAIL("sjoin(): the keys must be rank-1 integer tensors, got tensor[%s, %lld]", n, (long long)ks[q]->rank);
        }
    int64_t na = ka->shape[0], nb = kb->shape[0];
    int64_t *a = rt_alloc_atomic((size_t)(na ? na : 1) * 8), *b = rt_alloc_atomic((size_t)(nb ? nb : 1) * 8);
    int64_t *ord = rt_alloc_atomic((size_t)(nb ? nb : 1) * 8);
    for (int64_t i = 0; i < na; i++) a[i] = ld_i(ka->dtype, ka->data + i * ka->stride[0] * esize(ka->dtype));
    for (int64_t j = 0; j < nb; j++) b[j] = ld_i(kb->dtype, kb->data + j * kb->stride[0] * esize(kb->dtype)), ord[j] = j;
    sj_sort(ord, rt_alloc_atomic((size_t)(nb ? nb : 1) * 8), b, nb);
    int64_t m = 0;
    for (int pass = 0; pass < 2; pass++) {
        tensor_t *o = NULL;
        if (pass) {
            int64_t shape[2] = {m, 2};
            o = t_new(D_I64, 2, shape, 0);
        }
        int64_t k = 0;
        for (int64_t i = 0; i < na; i++) {
            int64_t lo = 0, hi = nb;  // the first ord position whose key >= a[i]
            while (lo < hi) {
                int64_t mid = (lo + hi) / 2;
                if (b[ord[mid]] < a[i]) lo = mid + 1;
                else hi = mid;
            }
            for (int64_t p = lo; p < nb && b[ord[p]] == a[i]; p++, k++)
                if (pass) ((int64_t *)o->data)[2 * k] = i, ((int64_t *)o->data)[2 * k + 1] = ord[p];
        }
        if (!pass) m = k;
        else return o;
    }
    return NULL;
}
