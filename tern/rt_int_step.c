// Float-free trainer support for compiled tern (examples/int_tensor_trainer.tern, docs/integer_trainer.md):
// token windows from a raw uint16 file, the placeholder update rule of the non-ternary parameters
// (spec: tern/intref_signsgd.py; interpreter: tern/intops_step.py), the builtin model's embedding and
// scales (iembed_get / iembed_put / iset_scale), writing the model back in the load_imodel .npz format,
// save_ragged, and the saturation counter of GPU batches (isat_count). Bit-exact with the interpreter. No
// floating point.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rt_batch.h"

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void rt_error(const char *msg);

// Layouts shared with tern/rt.c and tern/rt_int.c (field order = RECORDS in tern/compiler.py).
typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;
typedef struct { int64_t len, cap; int64_t *items; } list_t;
typedef struct { int64_t rows, cols; int8_t *q; int64_t *scale; } i8mat_t;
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
#define FAIL(...) (snprintf(errbuf, sizeof errbuf, __VA_ARGS__), rt_error(errbuf))

static inline int64_t rshr(int64_t v, int64_t s) { return s > 0 ? (v + (1LL << (s - 1))) >> s : v; }
static inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }
static inline int64_t sgn(int64_t v) { return (v > 0) - (v < 0); }
static inline int64_t clamp(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : v > hi ? hi : v; }

static inline uint32_t lowbias32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
static uint32_t prng_key(int64_t seed, int64_t ctr) {  // as tern/intref_bwd.py prng_key
    uint64_t s = (uint64_t)seed;
    return lowbias32((uint32_t)s ^ lowbias32((uint32_t)ctr)) ^ (uint32_t)(s >> 32);
}

// ---------------------------------------------------------------- data

static FILE *open_u16(const char *path, int64_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) FAIL("cannot open %s", path);
    fseeko(f, 0, SEEK_END);
    *n = (int64_t)ftello(f) / 2;
    return f;
}

// u16_len and load_u16 do not wait for an open GPU batch: they touch no memory a queued kernel uses (a file, a fresh
// result), so a trainer reads its next batch's tokens while the GPU runs the step (an error still waits first:
// rt_error_hook)
int64_t rt_u16_len(const char *path) {
    int64_t n;
    fclose(open_u16(path, &n));
    return n;
}

ints_t *rt_load_u16(const char *path, int64_t start, int64_t count) {
    int64_t n;
    FILE *f = open_u16(path, &n);
    if (start < 0 || count < 0 || start + count > n) {
        fclose(f);
        FAIL("load_u16: elements %lld..%lld outside the file (%lld)", (long long)start, (long long)(start + count),
             (long long)n);
    }
    uint16_t *buf = malloc(2 * (count ? count : 1));
    fseeko(f, (off_t)(2 * start), SEEK_SET);
    if (fread(buf, 2, (size_t)count, f) != (size_t)count) rt_error("load_u16: short read");
    fclose(f);
    ints_t *x = rt_alloc_atomic(sizeof *x + sizeof(int64_t) * (count ? count : 1));
    x->len = count;
    x->v = (int64_t *)(x + 1);
    for (int64_t i = 0; i < count; i++) x->v[i] = buf[i];  // little-endian host (Apple Silicon)
    free(buf);
    return x;
}

// ---------------------------------------------------------------- placeholder parameter rule

#define DOT_MAX (1LL << 62)
#define GAIN_MAX (1LL << 20)
#define SCALE_MAX ((1LL << 24) - 1)

// multicore: exact 128-bit partial sums per chunk, added in order (integer addition: the same sum)
void rt_kernel_par(int64_t n, int64_t work, void *ctx, void (*fn)(void *ctx, int64_t i));
typedef struct { const int64_t *a, *b; int64_t n, shift, per; __int128 *part; int *bad; } dot_job;

static void dot_item(void *ctx, int64_t c) {
    dot_job *j = ctx;
    __int128 s = 0;
    int bad = 0;
    for (int64_t i = c * j->per; i < j->n && i < (c + 1) * j->per; i++) {
        bad |= iabs(j->a[i]) > (1LL << 31) || iabs(j->b[i]) > (1LL << 31);
        s += rshr(j->a[i] * j->b[i], j->shift);
    }
    j->part[c] = s, j->bad[c] = bad;
}

int64_t rt_idot(const ints_t *a, const ints_t *b, int64_t shift) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    if (a->len != b->len) FAIL("idot: lengths differ");
    if (shift < 0 || shift > 62) rt_error("idot: shift must be in 0..62");
    __int128 s = 0, part[64];
    int bad[64];
    dot_job j = {a->v, b->v, a->len, shift, (a->len + 63) / 64, part, bad};
    int64_t items = a->len ? (a->len + j.per - 1) / j.per : 0;
    rt_kernel_par(items, a->len, &j, dot_item);
    for (int64_t c = 0; c < items; c++) {
        if (bad[c]) rt_error("idot: values must be within +-2^31");
        s += part[c];
    }
    return s > DOT_MAX ? DOT_MAX : s < -DOT_MAX ? -DOT_MAX : (int64_t)s;
}

int64_t rt_iupd_embed(imodel_t *M, const ints_t *dE, int64_t rate, int64_t seed, int64_t ctr) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    i8mat_t *E = M->embed;
    int64_t n = E->rows * E->cols, changed = 0;
    if (dE->len != n) FAIL("iupd_embed: gradient length %lld, embedding %lld", (long long)dE->len, (long long)n);
    if (rate < 0 || rate >= (1LL << 31)) rt_error("iupd_embed: rate must be in [0, 2^31)");
    uint32_t key = prng_key(seed, ctr);
    int64_t whole = rate >> 16, frac = rate & 0xFFFF;
    for (int64_t i = 0; i < n; i++) {
        int64_t r16 = lowbias32((uint32_t)i + key) >> 16;
        int64_t k = whole + (r16 < frac);
        int64_t old = E->q[i], v = clamp(old - sgn(dE->v[i]) * k, -127, 127);
        E->q[i] = (int8_t)v;
        changed += v != old;
    }
    return changed;
}

int64_t rt_iupd_gain(ints_t *g, const ints_t *dg, int64_t step) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    if (g->len != dg->len) FAIL("iupd_gain: lengths %lld and %lld", (long long)g->len, (long long)dg->len);
    if (step < 0 || step >= (1LL << 31)) rt_error("iupd_gain: step must be in [0, 2^31)");
    int64_t changed = 0;
    for (int64_t i = 0; i < g->len; i++) {
        int64_t v = clamp(g->v[i] - sgn(dg->v[i]) * step, -GAIN_MAX, GAIN_MAX);
        changed += v != g->v[i];
        g->v[i] = v;
    }
    return changed;
}

int64_t rt_iupd_scale(ibitlinear_t *L, int64_t dot, int64_t step) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    if (step < 0 || step >= (1LL << 31)) rt_error("iupd_scale: step must be in [0, 2^31)");
    L->scale = clamp(L->scale - sgn(dot) * step, 1, SCALE_MAX);
    return L->scale;
}

// ---------------------------------------------------------------- save_imodel: an uncompressed .npz

static uint32_t crc_table[256];

static uint32_t crc32(uint32_t crc, const unsigned char *p, size_t n) {
    if (!crc_table[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320U ^ (c >> 1) : c >> 1;
            crc_table[i] = c;
        }
    crc = ~crc;
    while (n--) crc = crc_table[(crc ^ *p++) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

typedef struct {
    FILE *f;
    long n;
    struct { char name[160]; uint32_t crc, size, off; } e[4096];
} npz_w;

static void put16(unsigned char *b, uint32_t v) { b[0] = v, b[1] = v >> 8; }
static void put32(unsigned char *b, uint32_t v) { b[0] = v, b[1] = v >> 8, b[2] = v >> 16, b[3] = v >> 24; }

// one array: dtype '<i1' (itemsize 1) or '<i8', shape (rows, cols) with ndim 0..2
static void npz_add(npz_w *z, const char *name, int itemsize, int ndim, int64_t rows, int64_t cols, const void *data) {
    if (z->n >= 4096) rt_error("save_imodel: too many arrays");
    char hdr[256], shape[64];
    if (ndim == 0) snprintf(shape, sizeof shape, "()");
    else if (ndim == 1) snprintf(shape, sizeof shape, "(%lld,)", (long long)rows);
    else snprintf(shape, sizeof shape, "(%lld, %lld)", (long long)rows, (long long)cols);
    int hl = snprintf(hdr + 10, sizeof hdr - 10, "{'descr': '%s', 'fortran_order': False, 'shape': %s, }",
                      itemsize == 1 ? "|i1" : "<i8", shape);
    while ((10 + hl + 1) % 64) hdr[10 + hl++] = ' ';
    hdr[10 + hl++] = '\n';
    memcpy(hdr, "\x93NUMPY\x01\x00", 8);
    put16((unsigned char *)hdr + 8, hl);
    size_t nd = (size_t)((ndim == 0 ? 1 : rows * (ndim > 1 ? cols : 1)) * itemsize), size = 10 + hl + nd;
    if (size >= 0xFFFFFFFFUL) rt_error("save_imodel: array too large");
    uint32_t crc = crc32(crc32(0, (unsigned char *)hdr, 10 + hl), data, nd);
    snprintf(z->e[z->n].name, sizeof z->e[z->n].name, "%s.npy", name);
    size_t nl = strlen(z->e[z->n].name);
    unsigned char lh[30] = {0};
    put32(lh, 0x04034b50), put16(lh + 4, 20), put32(lh + 14, crc), put32(lh + 18, size), put32(lh + 22, size);
    put16(lh + 26, nl);
    z->e[z->n].crc = crc, z->e[z->n].size = size, z->e[z->n].off = (uint32_t)ftell(z->f);
    fwrite(lh, 1, 30, z->f);
    fwrite(z->e[z->n].name, 1, nl, z->f);
    fwrite(hdr, 1, 10 + hl, z->f);
    fwrite(data, 1, nd, z->f);
    z->n++;
}

static void npz_ints(npz_w *z, const char *name, const ints_t *x) { npz_add(z, name, 8, 1, x->len, 1, x->v); }
static void npz_scalar(npz_w *z, const char *name, int64_t v) { npz_add(z, name, 8, 0, 1, 1, &v); }

static void npz_close(npz_w *z) {
    long cd = ftell(z->f);
    for (long i = 0; i < z->n; i++) {
        unsigned char ch[46] = {0};
        size_t nl = strlen(z->e[i].name);
        put32(ch, 0x02014b50), put16(ch + 4, 20), put16(ch + 6, 20), put32(ch + 16, z->e[i].crc);
        put32(ch + 20, z->e[i].size), put32(ch + 24, z->e[i].size), put16(ch + 28, nl), put32(ch + 42, z->e[i].off);
        fwrite(ch, 1, 46, z->f);
        fwrite(z->e[i].name, 1, nl, z->f);
    }
    long end = ftell(z->f);
    unsigned char eo[22] = {0};
    put32(eo, 0x06054b50), put16(eo + 8, z->n), put16(eo + 10, z->n), put32(eo + 12, end - cd), put32(eo + 16, cd);
    fwrite(eo, 1, 22, z->f);
    fclose(z->f);
}

// trits -> int8 codes (rows x cols), from the forward kernel layout (as tern/rt.c trits_from)
static int8_t *trit_codes(const trits_t *w) {
    int8_t *d = malloc(w->rows * w->cols ? w->rows * w->cols : 1);
    for (int64_t r = 0; r < w->rows; r++)
        for (int64_t c = 0; c < w->cols; c++) {
            int v = w->idx[((r / 64) * w->groups + c / 3) * 64 + r % 64] - 13;  // sum of digit * 3^k
            int dgt = 0;
            for (int k = 0; k <= c % 3; k++) {  // balanced digits, lowest first
                int m = ((v % 3) + 3) % 3;
                dgt = m == 2 ? -1 : m;
                v = (v - dgt) / 3;
            }
            d[r * w->cols + c] = (int8_t)dgt;
        }
    return d;
}

int64_t rt_save_imodel(const char *path, const imodel_t *M) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    npz_w *z = calloc(1, sizeof *z);
    if (!z) rt_error("out of memory");
    z->f = fopen(path, "wb");
    if (!z->f) FAIL("cannot write %s", path);
    char p[160];
    npz_scalar(z, "n_layers", M->layers->len);
    npz_scalar(z, "n_heads", M->n_heads);
    npz_add(z, "embed.q", 1, 2, M->embed->rows, M->embed->cols, M->embed->q);
    npz_add(z, "embed.scale", 8, 1, M->embed->rows, 1, M->embed->scale);
    npz_ints(z, "norm", M->norm);
    npz_ints(z, "rope", M->rope);
    npz_ints(z, "silu", M->silu);
    for (int64_t i = 0; i < M->layers->len; i++) {
        const ilayer_t *L = (const ilayer_t *)M->layers->items[i];
        const ints_t *norms[4] = {L->attn_norm, L->attn_subln, L->mlp_norm, L->mlp_subln};
        static const char *nn[4] = {"attn_norm", "attn_subln", "mlp_norm", "mlp_subln"};
        for (int k = 0; k < 4; k++) {
            snprintf(p, sizeof p, "layers.%lld.%s", (long long)i, nn[k]);
            npz_ints(z, p, norms[k]);
        }
        const ibitlinear_t *lin[7] = {L->q, L->k, L->v, L->o, L->gate, L->up, L->down};
        static const char *ln[7] = {"q", "k", "v", "o", "gate", "up", "down"};
        for (int k = 0; k < 7; k++) {
            int8_t *codes = trit_codes(lin[k]->w);
            snprintf(p, sizeof p, "layers.%lld.%s.codes", (long long)i, ln[k]);
            npz_add(z, p, 1, 2, lin[k]->w->rows, lin[k]->w->cols, codes);
            free(codes);
            snprintf(p, sizeof p, "layers.%lld.%s.scale", (long long)i, ln[k]);
            npz_scalar(z, p, lin[k]->scale);
            snprintf(p, sizeof p, "layers.%lld.%s.shift", (long long)i, ln[k]);
            npz_scalar(z, p, lin[k]->shift);
            snprintf(p, sizeof p, "layers.%lld.%s.bits", (long long)i, ln[k]);
            npz_scalar(z, p, lin[k]->bits);
        }
    }
    int64_t n = z->n;
    npz_close(z);
    free(z);
    return n;
}

// ---------------------------------------------------------------- the integer parameter rule's glue

typedef struct { ints_t *a, *b, *c; } igrads_t;

static ints_t *ints_new(int64_t len) {
    ints_t *x = rt_alloc_atomic(sizeof *x + sizeof(int64_t) * (len ? len : 1));
    x->len = len;
    x->v = (int64_t *)(x + 1);
    return x;
}

igrads_t *rt_iembed_get(const imodel_t *M) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    const i8mat_t *E = M->embed;
    igrads_t *g = rt_alloc(sizeof *g);
    g->a = ints_new(E->rows * E->cols);
    g->b = ints_new(E->rows);
    g->c = ints_new(0);
    for (int64_t i = 0; i < E->rows * E->cols; i++) g->a->v[i] = E->q[i];
    for (int64_t r = 0; r < E->rows; r++) g->b->v[r] = E->scale[r];
    return g;
}

int64_t rt_iembed_put(imodel_t *M, const ints_t *q, const ints_t *e) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    i8mat_t *E = M->embed;
    if (q->len != E->rows * E->cols || e->len != E->rows) rt_error("iembed_put: shapes do not match the embedding");
    for (int64_t i = 0; i < q->len; i++)
        if (iabs(q->v[i]) > 127) rt_error("iembed_put: values must be int8 and row scales in [1, 2^40)");
    for (int64_t r = 0; r < e->len; r++)
        if (e->v[r] < 1 || e->v[r] >= (1LL << 40)) rt_error("iembed_put: values must be int8 and row scales in [1, 2^40)");
    for (int64_t i = 0; i < q->len; i++) E->q[i] = (int8_t)q->v[i];
    for (int64_t r = 0; r < e->len; r++) E->scale[r] = e->v[r];
    return q->len;
}

int64_t rt_iset_scale(ibitlinear_t *L, int64_t v) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    L->scale = clamp(v, 1, SCALE_MAX);
    return L->scale;
}

// ---------------------------------------------------------------- saturations of GPU batches

static int64_t sat_count;  // saturations counted by queued kernels since the last isat_count()

void rt_isat_add(int64_t n) { sat_count += n; }  // at a GPU batch's sync (tern/rt_gpu_batch.m)

int64_t rt_isat_count(void) {
    rt_batch_wait();  // ordering only: sat_count is a host global, so no buffer needs to come back
    int64_t n = sat_count;
    sat_count = 0;
    return n;
}

// ---------------------------------------------------------------- saving a ragged list of ints

// 1-D int64 .npy: [n, len_0 .. len_{n-1}, data...] (tern/intops_step.py load_ragged)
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
