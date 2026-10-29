// Integer-only forward pass builtins for compiled tern (examples/forward_int.tern).
//
// The specification is tern/intref.py (prose: docs/integer_spec.md); tern/intops.py is the
// interpreter's version. Every function here must give the same integers bit for bit, so
// each one follows the reference's formula and rounding exactly: rshr(v, s) is
// (v + 2^(s-1)) >> s (round half up, arithmetic shift), divisions are of non-negative
// numbers (floor), saturation clamps to the stated width. No floating point anywhere.

#include "rt_neon.h"
#include "rt_x86dot.h"  // x86-64: native int8 dot products (nothing elsewhere)
#include "rt_platform.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rt_batch.h"

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void *rt_alloc_atomic_zeroed(size_t n);
void rt_error(const char *msg);
// multicore helper (tern/rt.c): runs fn(ctx, i), 0 <= i < n, on TERN_THREADS workers when `work` (est. ns) is large
void rt_kernel_par(int64_t n, int64_t work, void *ctx, void (*fn)(void *ctx, int64_t i));

// Layouts shared with tern/rt.c.
typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;
typedef struct { int64_t len, cap; int64_t *items; } list_t;
list_t *rt_list_new(void);
void rt_list_push(list_t *l, int64_t v);

// Formats (tern/intref.py FORMATS)
enum {
    F_X = 16, F_A = 24, F_W = 24, F_H = 11, F_G = 16, F_ROPE = 14, F_S = 16, F_EXP = 30, F_P = 15,
    F_E = 32, F_L = 16, F_ISQ = 15, NORM_BITS = 24, RSQ_FRAC = 7, LN2_S = 45426,
};
static const int64_t EPS2 = 42950;
static const int64_t C_MAX = 1LL << 44, ACC_MAX = 1LL << 19;
static const int64_t EXP_COEFFS[4] = {127494503, 515997870, 1070942615, 1073682383};

// Records; field order must match RECORDS in tern/compiler.py.
typedef struct { int64_t rows, cols; int8_t *q; int64_t *scale; } i8mat_t;
typedef struct { ints_t *ints; int64_t scale; } iquant_t;
typedef struct { trits_t *w; int64_t scale, shift, bits; } ibitlinear_t;
typedef struct {
    ints_t *attn_norm;
    ibitlinear_t *q, *k, *v, *o;
    ints_t *attn_subln, *mlp_norm;
    ibitlinear_t *gate, *up, *down;
    ints_t *mlp_subln;
} ilayer_t;
typedef struct { int64_t n_heads; list_t *layers; ints_t *norm, *rope, *silu; i8mat_t *embed; } imodel_t;

static char errbuf[512];

static inline int64_t rshr(int64_t v, int64_t s) { return s > 0 ? (v + (1LL << (s - 1))) >> s : v; }
static inline int64_t sat(int64_t v, int64_t bits) {
    int64_t hi = (1LL << (bits - 1)) - 1, lo = -hi - 1;
    return v < lo ? lo : v > hi ? hi : v;
}
static inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }
static inline int64_t bitlen(uint64_t a) { return a ? 64 - __builtin_clzll(a) : 0; }

// floor(sqrt(a)), a < 2^62: Newton from above (as intref.isqrt)
static int64_t isqrt64(int64_t a) {
    if (a <= 0) return 0;
    int64_t x = 1LL << ((bitlen(a) + 1) / 2);
    for (;;) {
        int64_t y = (x + a / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

static ints_t *ints_alloc(int64_t len) {
    ints_t *x = rt_alloc_atomic(sizeof *x + sizeof(int64_t) * (len ? len : 1));
    x->len = len;
    x->v = (int64_t *)(x + 1);
    return x;
}

static void same_len(const char *what, const ints_t *a, const ints_t *b) {
    if (a->len != b->len) {
        snprintf(errbuf, sizeof errbuf, "%s: lengths %lld and %lld", what, (long long)a->len, (long long)b->len);
        rt_error(errbuf);
    }
}

// ---- elementwise

// In a GPU batch (tern/rt_batch.h): queue one elementwise kernel (tern/metal/iops.metal), bound `bits`
static ints_t *batch_ew(int op, const ints_t *a, const ints_t *b, const ints_t *c, int64_t s1, int bits) {
    ints_t *y = ints_alloc(a->len);
    rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
    rt_bq_ew(op, a->v, b ? b->v : NULL, c ? c->v : NULL, c ? c->len : 0, y->v, NULL, a->len, s1, 0);
    rt_batch_out(y->v, bits);
    return y;
}

ints_t *rt_iadd(const ints_t *a, const ints_t *b) {
    same_len("iadd", a, b);
    if (rt_batch_on() && a->len < BATCH_MAX_N) return batch_ew(EW_ADD, a, b, NULL, 0, 32);
    rt_batch_sync();
    ints_t *y = ints_alloc(a->len);
    for (int64_t i = 0; i < a->len; i++) y->v[i] = sat(a->v[i] + b->v[i], 32);
    return y;
}

ints_t *rt_imul(const ints_t *a, const ints_t *b, int64_t shift) {
    same_len("imul", a, b);
    if (rt_batch_on() && a->len < BATCH_MAX_N) return batch_ew(EW_MUL, a, b, NULL, shift, 32);
    rt_batch_sync();
    ints_t *y = ints_alloc(a->len);
    for (int64_t i = 0; i < a->len; i++) y->v[i] = sat(rshr(a->v[i] * b->v[i], shift), 32);
    return y;
}

ints_t *rt_isilu(const ints_t *x, const ints_t *table) {
    if (table->len != 65536) rt_error("isilu: table must have 65536 entries");
    if (rt_batch_on() && x->len < BATCH_MAX_N) return batch_ew(EW_SILU, x, NULL, table, 0, 0);
    rt_batch_sync();
    ints_t *y = ints_alloc(x->len);
    for (int64_t i = 0; i < x->len; i++) y->v[i] = table->v[sat(x->v[i], 16) + 32768];
    return y;
}

int64_t rt_iargmax(const ints_t *x) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t best = 0;
    for (int64_t i = 1; i < x->len; i++)
        if (x->v[i] > x->v[best]) best = i;
    return best;
}

// ---- fused RMSNorm + absmax int8 quantization -> {ints q, scale a (Q24)}

iquant_t *rt_inorm(const ints_t *x, const ints_t *g) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    same_len("inorm", x, g);
    int64_t n = x->len;
    iquant_t *r = rt_alloc_atomic(sizeof(iquant_t) + sizeof(ints_t) + sizeof(int64_t) * (n ? n : 1));
    r->ints = (ints_t *)(r + 1);
    r->ints->len = n;
    r->ints->v = (int64_t *)(r->ints + 1);
    int64_t *q = r->ints->v;  // holds v = x * g first
    int64_t m = 0, mx = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t v = sat(rshr(x->v[i] * g->v[i], F_G), 32);
        q[i] = v;
        if (iabs(v) > m) m = iabs(v);
        if (iabs(x->v[i]) > mx) mx = iabs(x->v[i]);
    }
    int64_t s = bitlen(mx) - NORM_BITS;
    if (s < 0) s = 0;
    int64_t ss = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t z = rshr(x->v[i], s);
        ss += z * z;
    }
    int64_t ms = (n ? ss / n : 0) + (EPS2 >> (2 * s));
    int64_t rr = isqrt64(ms << (2 * RSQ_FRAC));
    if (m == 0) {
        memset(q, 0, sizeof(int64_t) * n);
        r->scale = 0;
        return r;
    }
    r->scale = (m << (F_A + RSQ_FRAC)) / ((127 * rr) << s);
    int64_t R = (127LL << 32) / m;
    for (int64_t i = 0; i < n; i++) {
        int64_t v = q[i], a = (iabs(v) * R + (1LL << 31)) >> 32;
        q[i] = v < 0 ? -a : a;
    }
    return r;
}

// ---- BitLinear output: sat_bits(rshr(acc * c, shift)), 0 <= c < 2^44, |acc| < 2^19

ints_t *rt_irescale(const ints_t *acc, int64_t c, int64_t shift, int64_t bits) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    if (c < 0 || c >= C_MAX) rt_error("irescale: multiplier out of range");
    ints_t *y = ints_alloc(acc->len);
    int64_t bad = 0;
    for (int64_t i = 0; i < acc->len; i++) {
        int64_t a = acc->v[i];
        bad |= iabs(a) >= ACC_MAX;
        y->v[i] = sat(rshr(a * c, shift), bits);
    }
    if (bad) rt_error("irescale: accumulator out of range");
    return y;
}

// ---- RoPE on Q11 with a (P, hd/2, 2) Q14 cos/sin table

ints_t *rt_irope(const ints_t *x, int64_t pos, int64_t n_heads, const ints_t *table) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t hd = x->len / n_heads, half = hd / 2;
    if (pos < 0 || (pos + 1) * half * 2 > table->len) rt_error("irope: position beyond the table");
    const int64_t *t = table->v + pos * half * 2;
    ints_t *y = ints_alloc(x->len);
    memcpy(y->v, x->v, sizeof(int64_t) * x->len);  // ragged tail (if any) unchanged
    for (int64_t h = 0; h < n_heads; h++) {
        const int64_t *v = x->v + h * hd;
        int64_t *o = y->v + h * hd;
        for (int64_t i = 0; i < half; i++) {
            int64_t c = t[2 * i], s = t[2 * i + 1], x1 = v[i], x2 = v[i + half];
            o[i] = sat(rshr(x1 * c - x2 * s, F_ROPE), 16);
            o[i + half] = sat(rshr(x1 * s + x2 * c, F_ROPE), 16);
        }
    }
    return y;
}

// ---- attention: integer scores, exp by shifts + polynomial, integer normalization

static int64_t iexp(int64_t d) {  // exp(d / 2^16) in Q30, d <= 0
    int64_t z = (-d) / LN2_S, r = d + z * LN2_S, y = EXP_COEFFS[0];
    for (int k = 1; k < 4; k++) y = rshr(y * r, F_S) + EXP_COEFFS[k];
    return z > 40 ? 0 : rshr(y, z);
}

typedef struct { const int64_t *q; const list_t *keys, *values; int64_t T, hd, isq, *y; } iattn_job;

static void iattend_head(void *p, int64_t h) {  // one head: its own scores and output slice
    const iattn_job *j = p;
    int64_t T = j->T, hd = j->hd;
    int64_t buf[2048], *s = T <= 2048 ? buf : malloc(sizeof(int64_t) * T);
    const int64_t *qh = j->q + h * hd;
    int64_t mx = INT64_MIN;
    for (int64_t t = 0; t < T; t++) {
        const int64_t *k = ((const ints_t *)j->keys->items[t])->v + h * hd;
        int64_t dot = 0;
        for (int64_t d = 0; d < hd; d++) dot += qh[d] * k[d];
        s[t] = rshr(dot * j->isq, 2 * F_H + F_ISQ - F_S);
        if (s[t] > mx) mx = s[t];
    }
    int64_t S = 0;
    for (int64_t t = 0; t < T; t++) S += (s[t] = iexp(s[t] - mx));
    int64_t *yh = j->y + h * hd;
    for (int64_t t = 0; t < T; t++) {
        int64_t p = ((s[t] << F_P) + (S >> 1)) / S;
        const int64_t *v = ((const ints_t *)j->values->items[t])->v + h * hd;
        for (int64_t d = 0; d < hd; d++) yh[d] += p * v[d];
    }
    for (int64_t d = 0; d < hd; d++) yh[d] = sat(rshr(yh[d], F_P + F_H - F_X), 32);
    if (s != buf) free(s);
}

ints_t *rt_iattend(const ints_t *q, const list_t *keys, const list_t *values, int64_t n_heads) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t T = keys->len, D = q->len, hd = D / n_heads;
    if (values->len != T || T == 0) rt_error("iattend: need as many values as keys (at least one)");
    int64_t isq = isqrt64((1LL << (2 * F_ISQ)) / hd);
    ints_t *y = ints_alloc(D);
    memset(y->v, 0, sizeof(int64_t) * D);
    // heads are independent and each is computed exactly as before: bit-identical for any split
    iattn_job j = {q->v, keys, values, T, hd, isq, y->v};
    rt_kernel_par(n_heads, T * n_heads * hd, &j, iattend_head);
    return y;
}

// ---- embedding and tied int8 head

ints_t *rt_iembed(const imodel_t *M, int64_t token) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    const i8mat_t *E = M->embed;
    if (token < 0 || token >= E->rows) rt_error("iembed: token out of range");
    ints_t *y = ints_alloc(E->cols);
    const int8_t *row = E->q + token * E->cols;
    int64_t e = E->scale[token];
    for (int64_t i = 0; i < E->cols; i++) y->v[i] = sat(rshr(row[i] * e, F_E - F_X), 32);
    return y;
}

typedef struct { const i8mat_t *E; const int8_t *q; int64_t a; int64_t *out; int64_t chunk; } head_job;

static void head_chunk(void *ctx, int64_t ci) {
    const head_job *j = ctx;
    int64_t r0 = (int64_t)ci * j->chunk, r1 = r0 + j->chunk < j->E->rows ? r0 + j->chunk : j->E->rows;
    int64_t cols = j->E->cols;
#if defined(__x86_64__)
    int lv = rt_x86_level();
    if (lv > RT_X86_SIMDE) {  // native int8 dots, four rows of E per pass (tern/rt_x86dot.h)
        int64_t qsum = rt_x86_sum(lv, j->q, cols), D[4];
        for (int64_t r = r0; r < r1; r += 4) {
            int nc = r1 - r >= 4 ? 4 : (int)(r1 - r);
            const int8_t *Y[4];
            for (int c = 0; c < nc; c++) Y[c] = j->E->q + (r + c) * cols;
            rt_x86_dots(lv, j->q, 0, 1, Y, nc, cols, &qsum, D);
            for (int c = 0; c < nc; c++) {
                int64_t k = rshr(j->E->scale[r + c] * j->a, F_A);
                j->out[r + c] = sat(rshr(D[c] * k, F_E - F_L), 32);
            }
        }
        return;
    }
#endif
    for (int64_t r = r0; r < r1; r++) {
        const int8_t *w = j->E->q + r * cols;
        int64_t c = 0;
        int32x4_t acc = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
        for (; c + 16 <= cols; c += 16) acc = vdotq_s32(acc, vld1q_s8(w + c), vld1q_s8(j->q + c));
#else
        for (; c + 16 <= cols; c += 16) {
            int8x16_t a = vld1q_s8(w + c), b = vld1q_s8(j->q + c);
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
            acc = vpadalq_s16(acc, vmull_high_s8(a, b));
        }
#endif
        int64_t dot = vaddvq_s32(acc);
        for (; c < cols; c++) dot += (int64_t)w[c] * j->q[c];
        int64_t k = rshr(j->E->scale[r] * j->a, F_A);
        j->out[r] = sat(rshr(dot * k, F_E - F_L), 32);
    }
}

ints_t *rt_ihead(const imodel_t *M, const iquant_t *x) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    const i8mat_t *E = M->embed;
    if (x->ints->len != E->cols) rt_error("ihead: shape mismatch");
    int8_t qbuf[4096], *q = E->cols <= 4096 ? qbuf : malloc(E->cols);
    for (int64_t i = 0; i < E->cols; i++) {
        int64_t v = x->ints->v[i];
        if (v < -127 || v > 127) rt_error("ihead: activations must be int8");
        q[i] = (int8_t)v;
    }
    ints_t *y = ints_alloc(E->rows);
    head_job j = {E, q, x->scale, y->v, 256};
    // rows are independent (exact int dot products): any split is bit-identical
    rt_kernel_par((E->rows + j.chunk - 1) / j.chunk, E->rows * E->cols / 16, &j, head_chunk);
    if (q != qbuf) free(q);
    return y;
}

// ---- saving: a list of int vectors as a 2-D int64 .npy

void rt_save_int_rows(const char *path, const list_t *rows) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t n = rows->len, d = n ? ((const ints_t *)rows->items[0])->len : 0;
    for (int64_t i = 0; i < n; i++)
        if (((const ints_t *)rows->items[i])->len != d) rt_error("save_int_rows: rows differ in length");
    char header[128];
    int len = snprintf(header, sizeof header, "{'descr': '<i8', 'fortran_order': False, 'shape': (%lld, %lld), }",
                       (long long)n, (long long)d);
    int total = (10 + len + 1 + 63) / 64 * 64;
    memset(header + len, ' ', total - 10 - len - 1);
    header[total - 10 - 1] = '\n';
    FILE *f = fopen(path, "wb");
    if (!f) {
        snprintf(errbuf, sizeof errbuf, "cannot write %s", path);
        rt_error(errbuf);
    }
    unsigned short hl = total - 10;
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(header, 1, hl, f);
    for (int64_t i = 0; i < n; i++) fwrite(((const ints_t *)rows->items[i])->v, sizeof(int64_t), d, f);
    fclose(f);
}

// ---- model loader: an uncompressed .npz written by phase0/check_forward_int.py (integers only)

typedef struct { char name[128]; const unsigned char *data; } npz_entry;
static npz_entry *npz;
static int npz_count;

static const unsigned char *npz_array(const char *name, char *kind, int *itemsize, int64_t shape[2], int *ndim) {
    for (int i = 0; i < npz_count; i++) {
        if (strcmp(npz[i].name, name)) continue;
        const unsigned char *b = npz[i].data;
        long hl = b[6] == 1 ? b[8] | b[9] << 8 : b[8] | b[9] << 8 | b[10] << 16 | (long)b[11] << 24;
        long off = b[6] == 1 ? 10 : 12;
        char header[1024] = {0};
        memcpy(header, b + off, hl < 1023 ? hl : 1023);
        char *d = strstr(header, "'descr': '") + 10;
        *kind = d[1];
        *itemsize = d[2] - '0';
        char *s = strstr(header, "'shape': (") + 10;
        *ndim = 0;
        shape[0] = shape[1] = 1;
        while (*s && *s != ')') {
            char *end;
            long long v = strtoll(s, &end, 10);
            if (end == s) { s++; continue; }
            if (*ndim < 2) shape[*ndim] = v;
            (*ndim)++;
            s = end;
        }
        if (*kind != 'i' || (*itemsize != 1 && *itemsize != 2 && *itemsize != 4 && *itemsize != 8)) {
            snprintf(errbuf, sizeof errbuf, "model array %s is not a signed integer array", name);
            rt_error(errbuf);
        }
        return b + off + hl;
    }
    snprintf(errbuf, sizeof errbuf, "model file has no array %s", name);
    rt_error(errbuf);
    return NULL;
}

static int64_t item_at(const unsigned char *data, int itemsize, int64_t i) {
    switch (itemsize) {
        case 1: return ((const int8_t *)data)[i];
        case 2: return ((const int16_t *)data)[i];
        case 4: return ((const int32_t *)data)[i];
        default: return ((const int64_t *)data)[i];
    }
}

static ints_t *npz_ints(const char *name) {
    char kind; int itemsize, ndim; int64_t shape[2];
    const unsigned char *data = npz_array(name, &kind, &itemsize, shape, &ndim);
    if (ndim > 2) {
        snprintf(errbuf, sizeof errbuf, "model array %s: at most 2 dimensions", name);
        rt_error(errbuf);
    }
    int64_t len = ndim == 0 ? 1 : shape[0] * (ndim > 1 ? shape[1] : 1);
    ints_t *x = ints_alloc(len);
    for (int64_t i = 0; i < len; i++) x->v[i] = item_at(data, itemsize, i);
    return x;
}

static int64_t npz_scalar(const char *name) {
    char kind; int itemsize, ndim; int64_t shape[2];
    return item_at(npz_array(name, &kind, &itemsize, shape, &ndim), itemsize, 0);
}

// Same packing as trits_from in tern/rt.c (the layout the matvec kernel reads); permanent.
static trits_t *pack_trits(const int8_t *codes, int64_t rows, int64_t cols, const char *what) {
    trits_t *w = rt_alloc(sizeof *w);
    w->rows = rows;
    w->cols = cols;
    w->blocks = (rows + 63) / 64;
    w->groups = (cols + 11) / 12 * 4;
    size_t size = (size_t)(w->blocks * w->groups * 64);
    w->idx = malloc(size ? size : 1);
    memset(w->idx, 13, size);
    static const int pow3[3] = {1, 3, 9};
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++) {
            int t = codes[r * cols + c];
            if (t < -1 || t > 1) {
                snprintf(errbuf, sizeof errbuf, "%s: expected trits -1/0/+1", what);
                rt_error(errbuf);
            }
            w->idx[((r / 64) * w->groups + c / 3) * 64 + r % 64] += t * pow3[c % 3];
        }
    return w;
}

static ibitlinear_t *npz_ibitlinear(const char *prefix) {
    char name[160], kind; int itemsize, ndim; int64_t shape[2];
    snprintf(name, sizeof name, "%s.codes", prefix);
    const unsigned char *codes = npz_array(name, &kind, &itemsize, shape, &ndim);
    if (itemsize != 1 || ndim != 2) {
        snprintf(errbuf, sizeof errbuf, "%s: expected int8 trit codes", name);
        rt_error(errbuf);
    }
    ibitlinear_t *b = rt_alloc(sizeof *b);
    b->w = pack_trits((const int8_t *)codes, shape[0], shape[1], name);
    snprintf(name, sizeof name, "%s.scale", prefix);
    b->scale = npz_scalar(name);
    snprintf(name, sizeof name, "%s.shift", prefix);
    b->shift = npz_scalar(name);
    snprintf(name, sizeof name, "%s.bits", prefix);
    b->bits = npz_scalar(name);
    return b;
}

imodel_t *rt_load_imodel(const char *path) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(errbuf, sizeof errbuf, "cannot open %s", path);
        rt_error(errbuf);
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    unsigned char *buf = malloc(size);
    if (fread(buf, 1, size, f) != (size_t)size) rt_error("cannot read the model file");
    fclose(f);
    npz_count = 0;
    npz = NULL;
    for (long off = 0; off + 30 <= size && !memcmp(buf + off, "PK\x03\x04", 4);) {
        const unsigned char *h = buf + off;
        int method = h[8] | h[9] << 8, nlen = h[26] | h[27] << 8, xlen = h[28] | h[29] << 8;
        long csize = h[18] | h[19] << 8 | h[20] << 16 | (long)h[21] << 24;
        long usize = h[22] | h[23] << 8 | h[24] << 16 | (long)h[25] << 24;
        if (method != 0) rt_error("compressed .npz is not supported");
        if (csize == 0xFFFFFFFFL) {  // zip64: sizes in extra field 0x0001
            const unsigned char *x = h + 30 + nlen, *end = x + xlen;
            while (x + 4 <= end && (x[0] | x[1] << 8) != 1) x += 4 + (x[2] | x[3] << 8);
            if (x + 4 > end) rt_error("zip64 entry without sizes");
            x += 4;
            if (usize == 0xFFFFFFFFL) x += 8;
            memcpy(&csize, x, 8);
        }
        npz = realloc(npz, (npz_count + 1) * sizeof *npz);
        int keep = nlen - 4 < 127 ? nlen - 4 : 127;
        memcpy(npz[npz_count].name, h + 30, keep);
        npz[npz_count].name[keep] = 0;
        npz[npz_count].data = h + 30 + nlen + xlen;
        npz_count++;
        off += 30 + nlen + xlen + csize;
    }
    imodel_t *m = rt_alloc(sizeof *m);
    char kind; int itemsize, ndim; int64_t shape[2];
    const unsigned char *e = npz_array("embed.q", &kind, &itemsize, shape, &ndim);
    if (itemsize != 1 || ndim != 2) rt_error("embed.q: expected an int8 matrix");
    m->embed = rt_alloc(sizeof *m->embed);
    m->embed->rows = shape[0];
    m->embed->cols = shape[1];
    m->embed->q = malloc(shape[0] * shape[1]);  // weights stay malloc'd (loaded once)
    memcpy(m->embed->q, e, shape[0] * shape[1]);
    ints_t *es = npz_ints("embed.scale");
    if (es->len != shape[0]) rt_error("embed.scale: one scale per row expected");
    m->embed->scale = malloc(sizeof(int64_t) * shape[0]);
    memcpy(m->embed->scale, es->v, sizeof(int64_t) * shape[0]);
    m->norm = npz_ints("norm");
    m->rope = npz_ints("rope");
    m->silu = npz_ints("silu");
    m->n_heads = npz_scalar("n_heads");
    m->layers = rt_list_new();
    int64_t n_layers = npz_scalar("n_layers");
    for (int64_t i = 0; i < n_layers; i++) {
        char p[160];
        ilayer_t *L = rt_alloc(sizeof *L);
#define VEC(field) (snprintf(p, sizeof p, "layers.%lld." #field, (long long)i), L->field = npz_ints(p))
#define BIT(field) (snprintf(p, sizeof p, "layers.%lld." #field, (long long)i), L->field = npz_ibitlinear(p))
        VEC(attn_norm); BIT(q); BIT(k); BIT(v); BIT(o); VEC(attn_subln);
        VEC(mlp_norm); BIT(gate); BIT(up); BIT(down); VEC(mlp_subln);
#undef VEC
#undef BIT
        rt_list_push(m->layers, (int64_t)L);
    }
    free(npz);
    npz = NULL;
    npz_count = 0;
    free(buf);
    return m;
}
