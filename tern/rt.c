// Runtime support for compiled tern programs.
//
// The compiler inlines the common cases (results that stay inside the 40-trit
// range) and calls these for everything else: wrapping after overflow, balanced
// division, trit-wise logic on ints, and printing. Semantics must match
// tern/runtime.py exactly; tests/test_compiler.py checks that differentially.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef __int128 i128;

#define TRITS 40
static const i128 MODULUS = (i128)12157665459056928801ULL;  // 3^40
static const int64_t INT_MAX_T = 6078832729528464400LL;      // (3^40 - 1) / 2

static int64_t wrap(i128 x) {
    i128 r = (x + INT_MAX_T) % MODULUS;
    if (r < 0) r += MODULUS;
    return (int64_t)(r - INT_MAX_T);
}

int64_t rt_add(int64_t a, int64_t b) { return wrap((i128)a + b); }
int64_t rt_sub(int64_t a, int64_t b) { return wrap((i128)a - b); }
int64_t rt_mul(int64_t a, int64_t b) { return wrap((i128)a * b); }

void rt_error(const char *msg) {
    fflush(stdout);
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

// Quotient rounded to nearest, ties toward zero; remainder r = a - q*b, |r| <= |b|/2.
static int64_t bdiv(int64_t a, int64_t b) {
    if (b == 0) rt_error("division by zero");
    i128 A = a, B = b;
    i128 q = A / B;  // truncates toward zero
    i128 r = A - q * B;
    i128 r2 = 2 * (r < 0 ? -r : r), bb = B < 0 ? -B : B;
    if (r2 > bb) q += ((r < 0) == (B < 0)) ? 1 : -1;  // ties (r2 == bb) stay toward zero
    return (int64_t)q;
}

int64_t rt_div(int64_t a, int64_t b) { return wrap(bdiv(a, b)); }
int64_t rt_mod(int64_t a, int64_t b) { return a - bdiv(a, b) * b; }

int64_t rt_shl(int64_t a, int64_t k) {
    if (k < 0) rt_error("negative shift");
    i128 x = a;
    for (int64_t i = 0; i < k && x != 0; i++) x = wrap(x * 3);
    return (int64_t)x;
}

int64_t rt_shr(int64_t a, int64_t k) {
    if (k < 0) rt_error("negative shift");
    if (k >= TRITS) return 0;
    int64_t p = 1;
    for (int64_t i = 0; i < k; i++) p *= 3;
    return bdiv(a, p);
}

// ---- (p, n) bit planes: bit i of p is set where trit i is +, of n where it is -.

static void to_planes(int64_t x, uint64_t *p, uint64_t *n) {
    i128 v = x;
    *p = *n = 0;
    for (int i = 0; i < TRITS; i++) {
        int r = (int)(((v % 3) + 3) % 3);
        if (r == 2) r = -1;
        if (r == 1) *p |= 1ULL << i;
        if (r == -1) *n |= 1ULL << i;
        v = (v - r) / 3;
    }
}

static int64_t from_planes(uint64_t p, uint64_t n) {
    i128 v = 0;
    for (int i = TRITS - 1; i >= 0; i--) v = v * 3 + ((p >> i) & 1) - ((n >> i) & 1);
    return (int64_t)v;
}

// max = (p: OR, n: AND), min = (p: AND, n: OR), rotate - -> 0 -> + -> -.
int64_t rt_tmin(int64_t a, int64_t b) {
    uint64_t ap, an, bp, bn;
    to_planes(a, &ap, &an);
    to_planes(b, &bp, &bn);
    return from_planes(ap & bp, an | bn);
}

int64_t rt_tmax(int64_t a, int64_t b) {
    uint64_t ap, an, bp, bn;
    to_planes(a, &ap, &an);
    to_planes(b, &bp, &bn);
    return from_planes(ap | bp, an & bn);
}

int64_t rt_trot(int64_t a) {
    uint64_t p, n, mask = (1ULL << TRITS) - 1;
    to_planes(a, &p, &n);
    return from_planes(~(p | n) & mask, p);  // new + = old 0, new - = old +
}

const char *rt_tern(int64_t x) {
    uint64_t p, n;
    to_planes(x, &p, &n);
    char *s = malloc(TRITS + 3), *c = s;
    *c++ = '0';
    *c++ = 't';
    int top = TRITS - 1;
    while (top > 0 && !(((p | n) >> top) & 1)) top--;
    for (int i = top; i >= 0; i--) *c++ = (p >> i) & 1 ? '+' : (n >> i) & 1 ? '-' : '0';
    *c = 0;
    return s;
}

// ---- printing: one call per argument, separators and newline from the compiler.

void rt_print_int(int64_t x) { printf("%lld", (long long)x); }
void rt_print_trit(int64_t t) { printf("'%c'", t > 0 ? '+' : t < 0 ? '-' : '0'); }
void rt_print_str(const char *s) { fputs(s, stdout); }
void rt_print_space(void) { putchar(' '); }
void rt_print_newline(void) { putchar('\n'); }

// ---- packed trit matrices and int vectors (matvec kernel is emitted by the compiler)

#include <string.h>
#include <time.h>

typedef struct { int64_t rows, cols, rowbytes; uint8_t *p, *n; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;

// p rows, n rows, 8 activation bit-planes, rows, bytes per row (multiple of 16), out
extern void tern_matvec_kernel(const uint8_t *p, const uint8_t *n, const uint8_t *planes,
                               int64_t rows, int64_t rowbytes, int64_t *out);

static char errbuf[512];

static void fail(const char *fmt, const char *a, long long b, long long c, long long d) {
    snprintf(errbuf, sizeof errbuf, fmt, a, b, c, d);
    rt_error(errbuf);
}

// Minimal .npy reader: C order, int8/int16/int32/int64, 1-D or 2-D.
static void *load_npy(const char *path, int *itemsize, int64_t shape[2], int *ndim) {
    FILE *f = fopen(path, "rb");
    if (!f) fail("cannot open %s", path, 0, 0, 0);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    unsigned char *buf = malloc(size + 1);
    if (fread(buf, 1, size, f) != (size_t)size) fail("cannot read %s", path, 0, 0, 0);
    fclose(f);
    buf[size] = 0;
    if (size < 10 || memcmp(buf, "\x93NUMPY", 6)) fail("%s: not a .npy file", path, 0, 0, 0);
    long hl = buf[6] == 1 ? buf[8] | buf[9] << 8 : buf[8] | buf[9] << 8 | buf[10] << 16 | (long)buf[11] << 24;
    long start = (buf[6] == 1 ? 10 : 12) + hl;
    char header[1024] = {0};
    memcpy(header, buf + (buf[6] == 1 ? 10 : 12), hl < 1023 ? hl : 1023);
    char *d = strstr(header, "'descr': '");
    if (!d || strstr(header, "'fortran_order': True")) fail("%s: unsupported .npy layout", path, 0, 0, 0);
    d += 10;
    if (d[1] != 'i' || (d[0] != '<' && d[0] != '|')) fail("%s: expected a signed integer array", path, 0, 0, 0);
    *itemsize = d[2] - '0';
    char *s = strstr(header, "'shape': (");
    if (!s) fail("%s: no shape", path, 0, 0, 0);
    s += 10;
    *ndim = 0;
    while (*s && *s != ')') {
        char *end;
        long long v = strtoll(s, &end, 10);
        if (end == s) { s++; continue; }
        if (*ndim < 2) shape[*ndim] = v;
        (*ndim)++;
        s = end;
    }
    return buf + start;
}

static int64_t item(const void *data, int itemsize, int64_t i) {
    switch (itemsize) {
        case 1: return ((const int8_t *)data)[i];
        case 2: return ((const int16_t *)data)[i];
        case 4: return ((const int32_t *)data)[i];
        default: return ((const int64_t *)data)[i];
    }
}

trits_t *rt_load_trits(const char *path) {
    int itemsize, ndim;
    int64_t shape[2];
    const void *data = load_npy(path, &itemsize, shape, &ndim);
    if (ndim != 2) fail("%s: expected a 2-D array of -1/0/+1", path, 0, 0, 0);
    trits_t *w = malloc(sizeof *w);
    w->rows = shape[0];
    w->cols = shape[1];
    w->rowbytes = (w->cols + 127) / 128 * 16;
    w->p = calloc(w->rows, w->rowbytes);
    w->n = calloc(w->rows, w->rowbytes);
    for (int64_t r = 0; r < w->rows; r++)
        for (int64_t c = 0; c < w->cols; c++) {
            int64_t t = item(data, itemsize, r * w->cols + c);
            if (t < -1 || t > 1) fail("%s: expected a 2-D array of -1/0/+1", path, 0, 0, 0);
            uint8_t bit = 1 << (c & 7);
            if (t == 1) w->p[r * w->rowbytes + (c >> 3)] |= bit;
            if (t == -1) w->n[r * w->rowbytes + (c >> 3)] |= bit;
        }
    return w;
}

ints_t *rt_load_ints(const char *path) {
    int itemsize, ndim;
    int64_t shape[2] = {0, 1};
    const void *data = load_npy(path, &itemsize, shape, &ndim);
    ints_t *x = malloc(sizeof *x);
    x->len = ndim == 0 ? 1 : ndim == 1 ? shape[0] : shape[0] * shape[1];
    x->v = malloc(sizeof(int64_t) * (x->len ? x->len : 1));
    for (int64_t i = 0; i < x->len; i++) x->v[i] = item(data, itemsize, i);
    return x;
}

void rt_save_ints(const char *path, const ints_t *x) {
    char header[128];
    int n = snprintf(header, sizeof header, "{'descr': '<i8', 'fortran_order': False, 'shape': (%lld,), }",
                     (long long)x->len);
    int total = (10 + n + 1 + 63) / 64 * 64;  // magic + header + '\n', padded to 64 bytes
    memset(header + n, ' ', total - 10 - n - 1);
    header[total - 10 - 1] = '\n';
    FILE *f = fopen(path, "wb");
    if (!f) fail("cannot write %s", path, 0, 0, 0);
    unsigned short hl = total - 10;
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(header, 1, hl, f);
    fwrite(x->v, sizeof(int64_t), x->len, f);
    fclose(f);
}

ints_t *rt_matvec(const trits_t *w, const ints_t *x) {
    if (x->len != w->cols)
        fail("matvec: (%s%lld, %lld) matrix with length-%lld vector", "", w->rows, w->cols, x->len);
    uint8_t *planes = calloc(8, w->rowbytes);
    for (int64_t c = 0; c < x->len; c++) {
        if (x->v[c] < -128 || x->v[c] > 127) rt_error("matvec: activations must be int8");
        uint8_t byte = (uint8_t)(int8_t)x->v[c];
        for (int b = 0; b < 8; b++)
            if (byte >> b & 1) planes[b * w->rowbytes + (c >> 3)] |= 1 << (c & 7);
    }
    ints_t *y = malloc(sizeof *y);
    y->len = w->rows;
    y->v = malloc(sizeof(int64_t) * (w->rows ? w->rows : 1));
    tern_matvec_kernel(w->p, w->n, planes, w->rows, w->rowbytes, y->v);
    free(planes);
    return y;
}

int64_t rt_clock_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

void rt_print_trits(const trits_t *w) { printf("<trits %lldx%lld>", (long long)w->rows, (long long)w->cols); }

void rt_print_ints(const ints_t *x) {
    printf("<ints [");
    for (int64_t i = 0; i < x->len && i < 4; i++) printf("%s%lld", i ? ", " : "", (long long)x->v[i]);
    printf("%s] len %lld>", x->len > 4 ? ", ..." : "", (long long)x->len);
}

// ---- floats, float vectors, lists, records and the model loader (for forward.tern)
//
// Values are 64-bit slots: floats travel as raw IEEE bits; everything else here is
// a pointer. Float math is f64 like the interpreter's numpy-backed builtins.

#include <math.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <Accelerate/Accelerate.h>

typedef struct { int64_t len; double *v; } fvec_t;
typedef struct { int64_t rows, cols; double *v; float *f; } fmat_t;  // f: f32 storage (v NULL) when the file is f32
typedef struct { int64_t len, cap; int64_t *items; } list_t;
typedef struct { trits_t *w; double scale; } bitlinear_t;
typedef struct { ints_t *ints; double scale; } quant_t;
// Field order must match RECORDS in tern/compiler.py.
typedef struct {
    fvec_t *attn_norm;
    bitlinear_t *q, *k, *v, *o;
    fvec_t *attn_subln, *mlp_norm;
    bitlinear_t *gate, *up, *down;
    fvec_t *mlp_subln;
} layer_t;
typedef struct { fmat_t *embed; fvec_t *norm; int64_t n_heads; list_t *layers; } model_t;

static double bits_to_f(int64_t b) { double d; memcpy(&d, &b, 8); return d; }

// Header and data in one allocation (the data is 16-byte aligned after the 16-byte header).
static fvec_t *fvec_alloc(int64_t len) {  // uninitialized
    fvec_t *x = malloc(sizeof *x + sizeof(double) * (len ? len : 1));
    x->len = len;
    x->v = (double *)(x + 1);
    return x;
}

static fvec_t *fvec_new(int64_t len) {  // zeroed
    fvec_t *x = calloc(1, sizeof *x + sizeof(double) * (len ? len : 1));
    x->len = len;
    x->v = (double *)(x + 1);
    return x;
}

// -- lists (8-byte slots)

list_t *rt_list_new(void) { return calloc(1, sizeof(list_t)); }

void rt_list_push(list_t *l, int64_t v) {
    if (l->len == l->cap) {
        l->cap = l->cap ? 2 * l->cap : 8;
        l->items = realloc(l->items, l->cap * sizeof(int64_t));
    }
    l->items[l->len++] = v;
}

static void check_index(int64_t i, int64_t len) {
    if (i < 0 || i >= len) {
        snprintf(errbuf, sizeof errbuf, "index %lld out of range for length %lld", (long long)i, (long long)len);
        rt_error(errbuf);
    }
}

int64_t rt_list_get(const list_t *l, int64_t i) { check_index(i, l->len); return l->items[i]; }
int64_t rt_list_len(const list_t *l) { return l->len; }
int64_t rt_ints_get(const ints_t *x, int64_t i) { check_index(i, x->len); return x->v[i]; }
int64_t rt_ints_len(const ints_t *x) { return x->len; }
int64_t rt_fvec_len(const fvec_t *x) { return x->len; }

// -- scalar floats

int64_t rt_float_to_int(int64_t bits) {
    double d = nearbyint(bits_to_f(bits));  // round half to even, like Python's round()
    if (!isfinite(d)) rt_error("cannot convert a non-finite float to int");
    return wrap((i128)d);
}

// Python's repr(float): shortest round-trip digits, fixed notation for 1e-4 <= |x| < 1e16.
void rt_print_float(int64_t bits) {
    double x = bits_to_f(bits);
    if (isnan(x)) { fputs("nan", stdout); return; }
    if (isinf(x)) { fputs(x < 0 ? "-inf" : "inf", stdout); return; }
    char buf[64];
    int p;
    for (p = 1; p <= 17; p++) {
        snprintf(buf, sizeof buf, "%.*e", p - 1, x);
        if (strtod(buf, NULL) == x) break;
    }
    char digits[32], *d = digits;
    const char *s = buf;
    int neg = *s == '-';
    if (neg) s++;
    for (; *s && *s != 'e'; s++)
        if (*s != '.') *d++ = *s;
    *d = 0;
    int exp = atoi(s + 1), n = (int)strlen(digits);
    if (neg) putchar('-');
    if (exp >= -4 && exp < 16) {  // the range where Python's repr uses fixed notation
        if (exp < 0) {
            fputs("0.", stdout);
            for (int i = 0; i < -exp - 1; i++) putchar('0');
            fputs(digits, stdout);
        } else {
            for (int i = 0; i <= exp; i++) putchar(i < n ? digits[i] : '0');
            putchar('.');
            if (n > exp + 1) fputs(digits + exp + 1, stdout);
            else putchar('0');
        }
        return;
    }
    putchar(digits[0]);
    if (n > 1) printf(".%s", digits + 1);
    printf("e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
}

void rt_print_floats(const fvec_t *x) {
    printf("<floats [");
    for (int64_t i = 0; i < x->len && i < 4; i++) printf("%s%.4g", i ? ", " : "", x->v[i]);
    printf("%s] len %lld>", x->len > 4 ? ", ..." : "", (long long)x->len);
}

void rt_print_fmatrix(const fmat_t *m) { printf("<floats %lldx%lld>", (long long)m->rows, (long long)m->cols); }

// -- float vector builtins (same formulas as tern/tensors.py)
//
// Hot path of a decoder step. Loops are written with restrict pointers and several
// accumulators (or NEON) so they vectorize; the tied output head (fmatvec) reads the
// embedding as stored (f32), accumulates in f64 and runs on all cores via GCD. Summation order differs from numpy, so results agree
// to rounding (~1e-12), not bit for bit.

fvec_t *rt_fvec_binop(int64_t op, const fvec_t *a, const fvec_t *b) {
    if (a->len != b->len) {
        snprintf(errbuf, sizeof errbuf, "'%c' on vectors of length %lld and %lld", (int)op,
                 (long long)a->len, (long long)b->len);
        rt_error(errbuf);
    }
    fvec_t *y = fvec_alloc(a->len);
    const double *restrict x0 = a->v, *restrict x1 = b->v;
    double *restrict o = y->v;
    int64_t n = a->len;
    switch (op) {
    case '+': for (int64_t i = 0; i < n; i++) o[i] = x0[i] + x1[i]; break;
    case '-': for (int64_t i = 0; i < n; i++) o[i] = x0[i] - x1[i]; break;
    case '*': for (int64_t i = 0; i < n; i++) o[i] = x0[i] * x1[i]; break;
    default: for (int64_t i = 0; i < n; i++) o[i] = x0[i] / x1[i]; break;
    }
    return y;
}

fvec_t *rt_row(const fmat_t *m, int64_t i) {
    check_index(i, m->rows);
    fvec_t *y = fvec_alloc(m->cols);
    if (m->f)
        for (int64_t c = 0; c < m->cols; c++) y->v[c] = m->f[i * m->cols + c];
    else
        memcpy(y->v, m->v + i * m->cols, m->cols * sizeof(double));
    return y;
}

// Dot products of `n` consecutive rows with x, f64 accumulation. 8 independent chains.
static void dot_rows_f32(const float *restrict w, int64_t cols, const double *restrict x, double *restrict y,
                         int64_t n) {
    for (int64_t r = 0; r < n; r++, w += cols) {
        float64x2_t a0 = vdupq_n_f64(0), a1 = a0, a2 = a0, a3 = a0;
        int64_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            float32x4_t w0 = vld1q_f32(w + c), w1 = vld1q_f32(w + c + 4);
            a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(w0)), vld1q_f64(x + c));
            a1 = vfmaq_f64(a1, vcvt_high_f64_f32(w0), vld1q_f64(x + c + 2));
            a2 = vfmaq_f64(a2, vcvt_f64_f32(vget_low_f32(w1)), vld1q_f64(x + c + 4));
            a3 = vfmaq_f64(a3, vcvt_high_f64_f32(w1), vld1q_f64(x + c + 6));
        }
        double s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
        for (; c < cols; c++) s += (double)w[c] * x[c];
        y[r] = s;
    }
}

static void dot_rows_f64(const double *restrict w, int64_t cols, const double *restrict x, double *restrict y,
                         int64_t n) {
    for (int64_t r = 0; r < n; r++, w += cols) {
        float64x2_t a0 = vdupq_n_f64(0), a1 = a0, a2 = a0, a3 = a0;
        int64_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            a0 = vfmaq_f64(a0, vld1q_f64(w + c), vld1q_f64(x + c));
            a1 = vfmaq_f64(a1, vld1q_f64(w + c + 2), vld1q_f64(x + c + 2));
            a2 = vfmaq_f64(a2, vld1q_f64(w + c + 4), vld1q_f64(x + c + 4));
            a3 = vfmaq_f64(a3, vld1q_f64(w + c + 6), vld1q_f64(x + c + 6));
        }
        double s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
        for (; c < cols; c++) s += w[c] * x[c];
        y[r] = s;
    }
}

typedef struct { const fmat_t *m; const double *x; double *y; int64_t chunk; } fmatvec_job;

static void fmatvec_chunk(void *ctx, size_t i) {
    const fmatvec_job *j = ctx;
    int64_t r0 = (int64_t)i * j->chunk, n = j->m->rows - r0 < j->chunk ? j->m->rows - r0 : j->chunk;
    if (j->m->f) dot_rows_f32(j->m->f + r0 * j->m->cols, j->m->cols, j->x, j->y + r0, n);
    else dot_rows_f64(j->m->v + r0 * j->m->cols, j->m->cols, j->x, j->y + r0, n);
}

fvec_t *rt_fmatvec(const fmat_t *m, const fvec_t *x) {
    if (x->len != m->cols) rt_error("fmatvec: shape mismatch");
    fvec_t *y = fvec_alloc(m->rows);
    fmatvec_job j = {m, x->v, y->v, 256};
    size_t chunks = (size_t)((m->rows + j.chunk - 1) / j.chunk);
    if (m->rows * m->cols < (1 << 16)) {  // small: threads cost more than they save
        for (size_t i = 0; i < chunks; i++) fmatvec_chunk(&j, i);
    } else {
        dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, fmatvec_chunk);
    }
    return y;
}

static double dot(const double *restrict a, const double *restrict b, int64_t n);

static double dot(const double *restrict a, const double *restrict b, int64_t n) {
    float64x2_t a0 = vdupq_n_f64(0), a1 = a0, a2 = a0, a3 = a0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f64(a0, vld1q_f64(a + i), vld1q_f64(b + i));
        a1 = vfmaq_f64(a1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        a2 = vfmaq_f64(a2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        a3 = vfmaq_f64(a3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    double s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

fvec_t *rt_rmsnorm(const fvec_t *x, const fvec_t *w) {
    double inv = 1.0 / sqrt(dot(x->v, x->v, x->len) / x->len + 1e-5);
    fvec_t *y = fvec_alloc(x->len);
    const double *restrict xv = x->v, *restrict wv = w->v;
    double *restrict o = y->v;
    for (int64_t i = 0; i < x->len; i++) o[i] = xv[i] * inv * wv[i];
    return y;
}

quant_t *rt_quantize(const fvec_t *x) {
    int64_t n = x->len;
    const double *restrict xv = x->v;
    double mx = 0;
    for (int64_t i = 0; i < n; i++) mx = fmax(mx, fabs(xv[i]));
    // One allocation for the record, the ints header and its data.
    quant_t *q = malloc(sizeof(quant_t) + sizeof(ints_t) + sizeof(int64_t) * (n ? n : 1));
    q->ints = (ints_t *)(q + 1);
    q->ints->len = n;
    q->ints->v = (int64_t *)(q->ints + 1);
    double s = q->scale = 127.0 / fmax(mx, 1e-5);
    int64_t *restrict o = q->ints->v;
    for (int64_t i = 0; i < n; i++) o[i] = (int64_t)fmin(fmax(nearbyint(xv[i] * s), -128), 127);
    return q;
}

fvec_t *rt_rescale(const ints_t *x, int64_t s_bits) {
    double s = bits_to_f(s_bits);
    fvec_t *y = fvec_alloc(x->len);
    const int64_t *restrict xv = x->v;
    double *restrict o = y->v;
    for (int64_t i = 0; i < x->len; i++) o[i] = (double)xv[i] * s;
    return y;
}

// cos/sin of pos * 10000^(-2i/hd), cached for the last (pos, hd): q and k share it.
static double *rope_cos, *rope_sin;
static int64_t rope_pos = -1, rope_hd = -1;

fvec_t *rt_rope(const fvec_t *x, int64_t pos, int64_t n_heads) {
    int64_t hd = x->len / n_heads, half = hd / 2;
    if (pos != rope_pos || hd != rope_hd) {
        rope_cos = realloc(rope_cos, sizeof(double) * (half ? half : 1));
        rope_sin = realloc(rope_sin, sizeof(double) * (half ? half : 1));
        for (int64_t i = 0; i < half; i++) {
            double theta = pos * pow(10000.0, -(double)i * 2.0 / hd);
            rope_cos[i] = cos(theta);
            rope_sin[i] = sin(theta);
        }
        rope_pos = pos;
        rope_hd = hd;
    }
    fvec_t *y = fvec_alloc(x->len);
    if (y->len > n_heads * hd) memset(y->v, 0, sizeof(double) * y->len);  // ragged tail stays 0
    const double *restrict cs = rope_cos, *restrict sn = rope_sin;
    for (int64_t h = 0; h < n_heads; h++) {
        const double *restrict v = x->v + h * hd;
        double *restrict o = y->v + h * hd;
        for (int64_t i = 0; i < half; i++) {
            o[i] = v[i] * cs[i] - v[i + half] * sn[i];
            o[i + half] = v[i] * sn[i] + v[i + half] * cs[i];
        }
        if (hd & 1) o[hd - 1] = 0;
    }
    return y;
}

// Loops run over positions on the outside so each cached key/value vector is read
// front to back once (it is prefetch-friendly); the arithmetic per element is unchanged.
fvec_t *rt_attend(const fvec_t *q, const list_t *keys, const list_t *values, int64_t n_heads) {
    int64_t T = keys->len, hd = q->len / n_heads;
    fvec_t *y = fvec_new(q->len);
    double w_stack[4096], *w = n_heads * (T + 1) <= 4096 ? w_stack : malloc(sizeof(double) * n_heads * (T + 1));
    double *sum = w + n_heads * T, sq = sqrt((double)hd);
    for (int64_t t = 0; t < T; t++) {
        const double *k = ((const fvec_t *)keys->items[t])->v;
        for (int64_t h = 0; h < n_heads; h++) w[h * T + t] = dot(q->v + h * hd, k + h * hd, hd) / sq;
    }
    for (int64_t h = 0; h < n_heads; h++) {
        double *wh = w + h * T, mx = -INFINITY, s = 0;
        for (int64_t t = 0; t < T; t++) mx = fmax(mx, wh[t]);
        for (int64_t t = 0; t < T; t++) s += (wh[t] = exp(wh[t] - mx));
        sum[h] = s;
    }
    for (int64_t t = 0; t < T; t++) {
        const double *v = ((const fvec_t *)values->items[t])->v;
        for (int64_t h = 0; h < n_heads; h++) {
            const double *restrict vh = v + h * hd;
            double *restrict yh = y->v + h * hd;
            double c = w[h * T + t] / sum[h];
            for (int64_t d = 0; d < hd; d++) yh[d] += c * vh[d];
        }
    }
    if (w != w_stack) free(w);
    return y;
}

fvec_t *rt_silu(const fvec_t *x) {
    fvec_t *y = fvec_alloc(x->len);
    int n = (int)x->len;
    const double *restrict xv = x->v;
    double *restrict o = y->v;
    for (int i = 0; i < n; i++) o[i] = -xv[i];
    vvexp(o, o, &n);  // Accelerate's vectorized exp
    for (int i = 0; i < n; i++) o[i] = xv[i] / (1 + o[i]);
    return y;
}

int64_t rt_argmax(const fvec_t *x) {
    int64_t best = 0;
    for (int64_t i = 1; i < x->len; i++)
        if (x->v[i] > x->v[best]) best = i;
    return best;
}

void rt_save_int_list(const char *path, const list_t *l) {
    ints_t x = {l->len, l->items};
    rt_save_ints(path, &x);
}

void rt_save_floats(const char *path, const list_t *rows) {
    int64_t n = rows->len, d = n ? ((const fvec_t *)rows->items[0])->len : 0;
    char header[128];
    int len = snprintf(header, sizeof header, "{'descr': '<f8', 'fortran_order': False, 'shape': (%lld, %lld), }",
                       (long long)n, (long long)d);
    int total = (10 + len + 1 + 63) / 64 * 64;
    memset(header + len, ' ', total - 10 - len - 1);
    header[total - 10 - 1] = '\n';
    FILE *f = fopen(path, "wb");
    if (!f) fail("cannot write %s", path, 0, 0, 0);
    unsigned short hl = total - 10;
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(header, 1, hl, f);
    for (int64_t i = 0; i < n; i++) fwrite(((const fvec_t *)rows->items[i])->v, sizeof(double), d, f);
    fclose(f);
}

// -- model loader: an uncompressed .npz (np.savez) written by phase0/check_forward.py

typedef struct { char name[128]; const unsigned char *data; long size; } npz_entry;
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
        return b + off + hl;
    }
    fail("model file has no array %s", name, 0, 0, 0);
    return NULL;
}

static double npz_float_at(const unsigned char *data, char kind, int itemsize, int64_t i) {
    if (kind == 'f') return itemsize == 4 ? ((const float *)data)[i] : ((const double *)data)[i];
    return (double)item(data, itemsize, i);
}

static fvec_t *npz_fvec(const char *name) {
    char kind; int itemsize, ndim; int64_t shape[2];
    const unsigned char *data = npz_array(name, &kind, &itemsize, shape, &ndim);
    fvec_t *x = fvec_new(shape[0]);
    for (int64_t i = 0; i < x->len; i++) x->v[i] = npz_float_at(data, kind, itemsize, i);
    return x;
}

static double npz_scalar(const char *name) {
    char kind; int itemsize, ndim; int64_t shape[2];
    const unsigned char *data = npz_array(name, &kind, &itemsize, shape, &ndim);
    return npz_float_at(data, kind, itemsize, 0);
}

// Same layout as rt_load_trits. TODO: share one packer once the kernel layout settles.
static trits_t *pack_codes(const int8_t *codes, int64_t rows, int64_t cols) {
    trits_t *w = malloc(sizeof *w);
    w->rows = rows;
    w->cols = cols;
    w->rowbytes = (cols + 127) / 128 * 16;
    w->p = calloc(rows, w->rowbytes);
    w->n = calloc(rows, w->rowbytes);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++) {
            uint8_t bit = 1 << (c & 7);
            if (codes[r * cols + c] == 1) w->p[r * w->rowbytes + (c >> 3)] |= bit;
            if (codes[r * cols + c] == -1) w->n[r * w->rowbytes + (c >> 3)] |= bit;
        }
    return w;
}

static bitlinear_t *npz_bitlinear(const char *prefix) {
    char name[160], kind; int itemsize, ndim; int64_t shape[2];
    snprintf(name, sizeof name, "%s.codes", prefix);
    const unsigned char *codes = npz_array(name, &kind, &itemsize, shape, &ndim);
    if (kind != 'i' || itemsize != 1 || ndim != 2) fail("%s: expected int8 trit codes", name, 0, 0, 0);
    bitlinear_t *b = malloc(sizeof *b);
    b->w = pack_codes((const int8_t *)codes, shape[0], shape[1]);
    snprintf(name, sizeof name, "%s.scale", prefix);
    b->scale = npz_scalar(name);
    return b;
}

model_t *rt_load_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) fail("cannot open %s", path, 0, 0, 0);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    unsigned char *buf = malloc(size);
    if (fread(buf, 1, size, f) != (size_t)size) fail("cannot read %s", path, 0, 0, 0);
    fclose(f);
    npz_count = 0;
    npz = NULL;
    for (long off = 0; off + 30 <= size && !memcmp(buf + off, "PK\x03\x04", 4);) {
        const unsigned char *h = buf + off;
        int method = h[8] | h[9] << 8, nlen = h[26] | h[27] << 8, xlen = h[28] | h[29] << 8;
        long csize = h[18] | h[19] << 8 | h[20] << 16 | (long)h[21] << 24;
        long usize = h[22] | h[23] << 8 | h[24] << 16 | (long)h[25] << 24;
        if (method != 0) fail("%s: compressed .npz is not supported", path, 0, 0, 0);
        if (csize == 0xFFFFFFFFL) {  // zip64 (numpy uses it): real sizes are in extra field 0x0001
            const unsigned char *x = h + 30 + nlen, *end = x + xlen;
            while (x + 4 <= end && (x[0] | x[1] << 8) != 1) x += 4 + (x[2] | x[3] << 8);
            if (x + 4 > end) fail("%s: zip64 entry without sizes", path, 0, 0, 0);
            x += 4;
            if (usize == 0xFFFFFFFFL) x += 8;  // the uncompressed size comes first
            memcpy(&csize, x, 8);
        }
        npz = realloc(npz, (npz_count + 1) * sizeof *npz);
        int keep = nlen - 4 < 127 ? nlen - 4 : 127;  // drop ".npy"
        memcpy(npz[npz_count].name, h + 30, keep);
        npz[npz_count].name[keep] = 0;
        npz[npz_count].data = h + 30 + nlen + xlen;
        npz[npz_count].size = csize;
        npz_count++;
        off += 30 + nlen + xlen + csize;
    }
    model_t *m = malloc(sizeof *m);
    char kind; int itemsize, ndim; int64_t shape[2];
    const unsigned char *e = npz_array("embed.weight", &kind, &itemsize, shape, &ndim);
    m->embed = malloc(sizeof *m->embed);
    m->embed->rows = shape[0];
    m->embed->cols = shape[1];
    m->embed->v = NULL;
    m->embed->f = NULL;
    if (kind == 'f' && itemsize == 4) {  // keep f32 as f32: exact, and half the bytes for the output head
        m->embed->f = malloc(sizeof(float) * shape[0] * shape[1]);
        memcpy(m->embed->f, e, sizeof(float) * shape[0] * shape[1]);
    } else {
        m->embed->v = malloc(sizeof(double) * shape[0] * shape[1]);
        for (int64_t i = 0; i < shape[0] * shape[1]; i++) m->embed->v[i] = npz_float_at(e, kind, itemsize, i);
    }
    m->norm = npz_fvec("norm.weight");
    m->n_heads = (int64_t)npz_scalar("n_heads");
    m->layers = rt_list_new();
    int64_t n_layers = (int64_t)npz_scalar("n_layers");
    for (int64_t i = 0; i < n_layers; i++) {
        char p[160], q[160];
        layer_t *L = malloc(sizeof *L);
#define VEC(field, suffix) (snprintf(q, sizeof q, "layers.%lld.%s", (long long)i, suffix), L->field = npz_fvec(q))
#define BIT(field, suffix) (snprintf(p, sizeof p, "layers.%lld.%s", (long long)i, suffix), L->field = npz_bitlinear(p))
        VEC(attn_norm, "attn_norm.weight");
        BIT(q, "attn.q_proj"); BIT(k, "attn.k_proj"); BIT(v, "attn.v_proj"); BIT(o, "attn.o_proj");
        VEC(attn_subln, "attn.subln.weight");
        VEC(mlp_norm, "mlp_norm.weight");
        BIT(gate, "mlp.gate_proj"); BIT(up, "mlp.up_proj"); BIT(down, "mlp.down_proj");
        VEC(mlp_subln, "mlp.subln.weight");
#undef VEC
#undef BIT
        rt_list_push(m->layers, (int64_t)L);
    }
    return m;
}
