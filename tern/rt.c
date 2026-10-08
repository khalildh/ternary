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

#include <arm_neon.h>
#include <string.h>
#include <time.h>

// Trits are stored for the table-lookup matvec kernel (tern/kernels.py): columns in groups
// of 3, rows in blocks of 64; idx[(block * groups + g) * 64 + row % 64] is the group's
// pattern e = (t0+1) + 3(t1+1) + 9(t2+1). Padding uses 13 (all zero). groups is a multiple of 4.
typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;

// indices, per-group lo/hi tables, row blocks, groups, out (64 * blocks int64s, zeroed)
extern void tern_matvec_kernel(const uint8_t *idx, const int8_t *luts, int64_t blocks,
                               int64_t groups, int64_t *out);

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
    w->blocks = (w->rows + 63) / 64;
    w->groups = (w->cols + 11) / 12 * 4;
    size_t size = (size_t)(w->blocks * w->groups * 64);
    w->idx = malloc(size ? size : 1);
    memset(w->idx, 13, size);
    for (int64_t r = 0; r < w->rows; r++)
        for (int64_t c = 0; c < w->cols; c++) {
            int64_t t = item(data, itemsize, r * w->cols + c);
            if (t < -1 || t > 1) fail("%s: expected a 2-D array of -1/0/+1", path, 0, 0, 0);
            static const int pow3[3] = {1, 3, 9};
            w->idx[((r / 64) * w->groups + c / 3) * 64 + r % 64] += (int)t * pow3[c % 3];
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

// For each group of 3 activations, build the kernel's two 32-entry int8 tables:
// lo[e] = t0*l0 + t1*l1 + t2*l2 and hi[e] likewise with h, where x = 16h + l,
// l in [-8, 7], h in [-8, 8], and (t0, t1, t2) is pattern e (entries 27..31 are 0).
// Each table entry is a sum of TBL picks from {l, h, 0, -l, -h}: no multiplies.
static void matvec_luts(const int8_t *lh, int64_t groups, int8_t *luts) {
    static uint8x16_t pick[2][2][3];  // [lo/hi][entries 0-15/16-31][term]
    static int ready;
    if (!ready) {
        for (int e = 0; e < 32; e++)
            for (int k = 0; k < 3; k++) {
                int t = e < 27 ? (k == 0 ? e % 3 : k == 1 ? e / 3 % 3 : e / 9) - 1 : 0;
                for (int s = 0; s < 2; s++)  // lanes 0-2 l, 3-5 h, 6-7 zero, 8-15 negated
                    pick[s][e / 16][k][e % 16] = t == 0 ? 6 : (t < 0 ? 8 : 0) + 3 * s + k;
            }
        ready = 1;
    }
    const uint8x16_t p00 = pick[0][0][0], p01 = pick[0][0][1], p02 = pick[0][0][2];
    const uint8x16_t p10 = pick[0][1][0], p11 = pick[0][1][1], p12 = pick[0][1][2];
    const uint8x16_t q00 = pick[1][0][0], q01 = pick[1][0][1], q02 = pick[1][0][2];
    const uint8x16_t q10 = pick[1][1][0], q11 = pick[1][1][1], q12 = pick[1][1][2];
    for (int64_t g = 0; g < groups; g++, lh += 8, luts += 64) {
        int8x8_t d = vld1_s8(lh);
        int8x16_t v = vcombine_s8(d, vneg_s8(d));
        vst1q_s8(luts, vaddq_s8(vaddq_s8(vqtbl1q_s8(v, p00), vqtbl1q_s8(v, p01)), vqtbl1q_s8(v, p02)));
        vst1q_s8(luts + 16, vaddq_s8(vaddq_s8(vqtbl1q_s8(v, p10), vqtbl1q_s8(v, p11)), vqtbl1q_s8(v, p12)));
        vst1q_s8(luts + 32, vaddq_s8(vaddq_s8(vqtbl1q_s8(v, q00), vqtbl1q_s8(v, q01)), vqtbl1q_s8(v, q02)));
        vst1q_s8(luts + 48, vaddq_s8(vaddq_s8(vqtbl1q_s8(v, q10), vqtbl1q_s8(v, q11)), vqtbl1q_s8(v, q12)));
    }
}

ints_t *rt_matvec(const trits_t *w, const ints_t *x) {
    if (x->len != w->cols)
        fail("matvec: (%s%lld, %lld) matrix with length-%lld vector", "", w->rows, w->cols, x->len);
    // scratch: x8 (activations as int8, 48 per 16 groups), lh, then the tables; reused
    // across calls (grow-only)
    static int8_t *scratch;
    static int64_t scratch_groups = -1;
    int64_t g16 = (w->groups + 15) / 16 * 16;
    if (g16 > scratch_groups) {
        free(scratch);
        scratch = malloc(g16 * 75);
        scratch_groups = g16;
    }
    int8_t *x8 = scratch, *lh = scratch + g16 * 3, *luts = scratch + g16 * 11;
    int64_t bad = 0;
    for (int64_t c = 0; c < x->len; c++) {
        int64_t v = x->v[c];
        bad |= (v + 128) >> 8;  // nonzero unless -128 <= v <= 127
        x8[c] = (int8_t)v;
    }
    if (bad) rt_error("matvec: activations must be int8");
    memset(x8 + x->len, 0, g16 * 3 - x->len);
    // lh[8g .. 8g+7] = l0 l1 l2 h0 h1 h2 0 0 for group g, with x = 16h + l, l in [-8, 7]
    for (int64_t g = 0; g < g16; g += 16) {
        int8x16x3_t t = vld3q_s8(x8 + 3 * g);
        int8x16_t l[3], h[3];
        for (int k = 0; k < 3; k++) {
            l[k] = vsubq_s8(vandq_s8(vaddq_s8(t.val[k], vdupq_n_s8(8)), vdupq_n_s8(15)), vdupq_n_s8(8));
            int8x16_t carry = vshrq_n_s8(vaddq_s8(vandq_s8(t.val[k], vdupq_n_s8(15)), vdupq_n_s8(8)), 4);
            h[k] = vaddq_s8(vshrq_n_s8(t.val[k], 4), carry);  // (x - l) / 16 without overflow
        }
        int8x16_t z = vdupq_n_s8(0);
        int8x16x2_t a = vzipq_s8(l[0], l[1]), b = vzipq_s8(l[2], h[0]), c = vzipq_s8(h[1], h[2]);
        for (int half = 0; half < 2; half++) {
            int16x8x4_t r = {{vreinterpretq_s16_s8(a.val[half]), vreinterpretq_s16_s8(b.val[half]),
                              vreinterpretq_s16_s8(c.val[half]), vreinterpretq_s16_s8(z)}};
            vst4q_s16((int16_t *)(lh + 8 * (g + 8 * half)), r);
        }
    }
    ints_t *y = malloc(sizeof *y);
    y->len = w->rows;
    y->v = calloc(w->blocks * 64 + 1, sizeof(int64_t));
    if (w->blocks && w->groups) {
        matvec_luts(lh, w->groups, luts);
        tern_matvec_kernel(w->idx, luts, w->blocks, w->groups, y->v);
    }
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
