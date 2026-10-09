// Integer backward pass of the non-BitLinear ops and the BitLinear error quantizers, for
// compiled tern. The specification is tern/intref_bwd.py (prose: docs/integer_backward.md);
// tern/intops_bwd.py is the interpreter's version. Every function gives the same integers bit
// for bit: rshr(v, s) = (v + 2^(s-1)) >> s, rdivs = signed division rounding half away from
// zero, divisions of non-negative numbers, saturation to int32 counted in `sat_count`.
// Matrix products are exact int64 sums (bounded below 2^63), so summation order is free and
// the big ones (tied head, attention) run multi-core with libdispatch. No floating point.

#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rt_batch.h"

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void rt_error(const char *msg);

// Layouts shared with tern/rt.c and tern/rt_int.c.
typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;
typedef struct { int64_t len, cap; int64_t *items; } list_t;
typedef struct { int64_t rows, cols; int8_t *q; int64_t *scale; } i8mat_t;
typedef struct { int64_t n_heads; list_t *layers; ints_t *norm, *rope, *silu; i8mat_t *embed; } imodel_t;
// Records; field order must match RECORDS in tern/compiler.py.
typedef struct { ints_t *a, *b, *c; } igrads_t;

// GPU routing (tern/rt_metal.m, docs/gpu_training.md): TERN_DEVICE=gpu / auto runs the head's two
// products as exact int64 GEMMs on the GPU (one command buffer); the CPU applies the same rshr.
int rt_gpu_route(int64_t work, int64_t min_work);
typedef struct rt_gemm_job {  // must match tern/rt_metal.m
    int kind;
    const int64_t *A;
    const void *B;
    const int64_t *S;
    int64_t *C;
    int64_t a_n, b_n, c_n, s_n, M, N, K, sam, sak, sbk, sbn, ldc;
} rt_gemm_job;
int rt_gemm_gpu(const rt_gemm_job *jobs, int n);
int rt_head_bwd_gpu(const rt_gemm_job *jobs, int n);  // ihead_bwd's int32-split kernels (tern/metal/ihead.metal)
void rt_gemm_gpu_guarded(const rt_gemm_job *jobs, int n);  // in a batch: the int64 kernels if those flag bit 0
#define GPU_MIN_HEAD ((int64_t)1 << 26)
// The fused attention kernels (tern/metal/iattn.metal); 1 done, 0 not taken, -1 an input out of range
int rt_iattn_gpu(const int64_t *Q, const int64_t *K, const int64_t *V, const int64_t *dO, int64_t B, int64_t T,
                 int64_t D, int64_t H, int64_t isq, int64_t *out, int64_t *mx, int64_t *sum, int64_t *dK,
                 int64_t *dV, int64_t *nsat);
#define GPU_MIN_ATT ((int64_t)1 << 20)  // multiply-adds of q.k over the causal pairs (measured: CPU wins at 2^18)
typedef struct { trits_t *e; ints_t *s; int64_t scale; } iterr_t;

// Formats (tern/intref.py, tern/intref_bwd.py)
enum { F_X = 16, F_G = 16, F_H = 11, F_ROPE = 14, F_S = 16, F_P = 15, F_ISQ = 15, LN2_S = 45426,
       NORM_BITS = 24, RSQ_FRAC = 7, F_D = 24, F_DSILU = 14, S_MAX = 258 };
static const int64_t EPS2 = 42950;
static const int64_t EXP_COEFFS[4] = {127494503, 515997870, 1070942615, 1073682383};

static char errbuf[256];
#define FAIL(...) (snprintf(errbuf, sizeof errbuf, __VA_ARGS__), rt_error(errbuf))

static int64_t sat_count;  // saturations since the last isat_count()

static inline int64_t rshr(int64_t v, int64_t s) { return s > 0 ? (v + (1LL << (s - 1))) >> s : v; }
static inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }
static inline int64_t sgn(int64_t v) { return (v > 0) - (v < 0); }
static inline int64_t bitlen(uint64_t a) { return a ? 64 - __builtin_clzll(a) : 0; }
static inline int64_t sat16(int64_t v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
// symmetric sat32 (+-(2^31 - 1), so the error quantizers accept every saturated value), counting into *n
static inline int64_t satc(int64_t v, int64_t *n) {
    if (v > INT32_MAX) return ++*n, INT32_MAX;
    if (v < -INT32_MAX) return ++*n, -INT32_MAX;
    return v;
}
static inline int64_t rdivs(int64_t a, int64_t b) { return sgn(a) * ((iabs(a) + (b >> 1)) / b); }

static int64_t isqrt64(int64_t a) {  // floor(sqrt(a)), a < 2^62 (as intref.isqrt)
    if (a <= 0) return 0;
    int64_t x = 1LL << ((bitlen(a) + 1) / 2);
    for (;;) {
        int64_t y = (x + a / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

static int64_t iexp(int64_t d) {  // exp(d / 2^16) in Q30, d <= 0 (as rt_int.c / intref.iexp)
    int64_t z = (-d) / LN2_S, r = d + z * LN2_S, y = EXP_COEFFS[0];
    for (int k = 1; k < 4; k++) y = rshr(y * r, F_S) + EXP_COEFFS[k];
    return z > 40 ? 0 : rshr(y, z);
}

static inline uint32_t lowbias32(uint32_t x) {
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

static ints_t *ints_new(int64_t len) {
    ints_t *x = rt_alloc_atomic(sizeof *x + sizeof(int64_t) * (len ? len : 1));
    x->len = len;
    x->v = (int64_t *)(x + 1);
    return x;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) rt_error("out of memory");
    return p;
}

// Results: allocate the record first (it is on the stack while the vectors are allocated).
static igrads_t *grads_new(int64_t la, int64_t lb, int64_t lc) {
    igrads_t *g = rt_alloc(sizeof *g);
    g->a = ints_new(la);
    g->b = ints_new(lb);
    g->c = ints_new(lc);
    return g;
}

static int64_t tokens(const char *what, const ints_t *x, int64_t T) {
    if (T <= 0 || x->len % T) FAIL("%s: length %lld is not a multiple of %lld tokens", what, (long long)x->len, (long long)T);
    return x->len / T;
}

static void same(const char *what, const ints_t *a, const ints_t *b) {
    if (a->len != b->len) FAIL("%s: lengths %lld and %lld", what, (long long)a->len, (long long)b->len);
}

static int big(int64_t n) { return n >= (1 << 16); }  // worth spreading over cores

// ---------------------------------------------------------------- loss

ints_t *rt_ice_bwd(const ints_t *logits, const ints_t *targets, int64_t shift) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t T = targets->len, V = tokens("ice_bwd", logits, T);
    if (shift < 0 || shift > 16) rt_error("ice_bwd: shift must be in 0..16");
    for (int64_t t = 0; t < T; t++)
        if (targets->v[t] < 0 || targets->v[t] >= V) rt_error("ice_bwd: target out of range");
    ints_t *y = ints_new(logits->len);
    int64_t n = 0;
    for (int64_t t = 0; t < T; t++) {
        const int64_t *l = logits->v + t * V;
        int64_t *o = y->v + t * V, mx = INT64_MIN, S = 0;
        for (int64_t i = 0; i < V; i++) mx = l[i] > mx ? l[i] : mx;
        for (int64_t i = 0; i < V; i++) S += (o[i] = iexp(l[i] - mx));
        S <<= shift;
        for (int64_t i = 0; i < V; i++) {
            int64_t p = ((o[i] << F_D) + (S >> 1)) / S;
            if (i == targets->v[t]) p -= 1LL << (F_D - shift);
            o[i] = satc(p, &n);
        }
    }
    sat_count += n;
    return y;
}

// ---------------------------------------------------------------- tied head / embedding

typedef struct {
    const i8mat_t *E;
    const int64_t *q, *a, *dl;
    int64_t T, *dh, *dE, nsat;
    int64_t chunk;
} head_job;

static void head_dh(void *ctx, size_t ci) {  // dh rows [t0, t1): u = rshr(dl e, 16), dh = rshr(u E8, 16)
    head_job *j = ctx;
    int64_t V = j->E->rows, D = j->E->cols, t0 = (int64_t)ci * j->chunk, t1 = t0 + j->chunk < j->T ? t0 + j->chunk : j->T;
    int64_t *acc = xmalloc(sizeof(int64_t) * D), n = 0;
    for (int64_t t = t0; t < t1; t++) {
        memset(acc, 0, sizeof(int64_t) * D);
        const int64_t *dl = j->dl + t * V;
        for (int64_t r = 0; r < V; r++) {
            int64_t u = rshr(dl[r] * j->E->scale[r], 16);
            if (!u) continue;
            const int8_t *e = j->E->q + r * D;
            for (int64_t i = 0; i < D; i++) acc[i] += u * e[i];
        }
        for (int64_t i = 0; i < D; i++) j->dh[t * D + i] = satc(rshr(acc[i], 16), &n);
    }
    free(acc);
    __atomic_fetch_add(&j->nsat, n, __ATOMIC_RELAXED);
}

static void head_dE(void *ctx, size_t ci) {  // dE rows [r0, r1): w = rshr(dl a, 16), dE = rshr(w^T q, 8)
    head_job *j = ctx;
    int64_t V = j->E->rows, D = j->E->cols, r0 = (int64_t)ci * j->chunk, r1 = r0 + j->chunk < V ? r0 + j->chunk : V;
    for (int64_t r = r0; r < r1; r++) {
        int64_t *o = j->dE + r * D;
        memset(o, 0, sizeof(int64_t) * D);
        for (int64_t t = 0; t < j->T; t++) {
            int64_t w = rshr(j->dl[t * V + r] * j->a[t], 16);
            if (!w) continue;
            const int64_t *q = j->q + t * D;
            for (int64_t i = 0; i < D; i++) o[i] += w * q[i];
        }
        for (int64_t i = 0; i < D; i++) o[i] = rshr(o[i], 8);
    }
}

#define HEAD_BWD_RANGE "ihead_bwd: unit a must be in [0, 2^24) and dlogits int32"

static void check_dlogits(const ints_t *dl) {
    for (int64_t i = 0; i < dl->len; i++)
        if (iabs(dl->v[i]) >= (1LL << 31)) rt_error(HEAD_BWD_RANGE);
}

igrads_t *rt_ihead_bwd(const imodel_t *M, const ints_t *q, const ints_t *a, const ints_t *dlogits) {
    const i8mat_t *E = M->embed;
    int64_t T = a->len, D = tokens("ihead_bwd", q, T), V = tokens("ihead_bwd", dlogits, T);
    if (D != E->cols || V != E->rows) rt_error("ihead_bwd: shape mismatch");
    if (rt_batch_on() && T * D < BATCH_MAX_N && V * D < BATCH_MAX_N) {
        // queued: a's check, the float-split products (dlogits' check; bit 0: a term too wide), q's
        // check, the int64 products if bit 0 is set, then the rescales and saturations
        igrads_t *g = grads_new(T * D, V * D, 0);
        rt_gemm_job jobs[2] = {
            {2, dlogits->v, E->q, E->scale, g->a->v, dlogits->len, V * D, T * D, V, T, D, V, V, 1, D, 1, D},
            {3, dlogits->v, q->v, a->v, g->b->v, dlogits->len, q->len, V * D, T, V, D, T, 1, V, D, 1, D},
        };
        rt_batch_op(8, HEAD_BWD_RANGE, 2, HEAD_BWD_RANGE, 16, "ihead_bwd: activations must be int8", 0, NULL);
        rt_bq_check(a->v, T, 1, 0, (1LL << 24) - 1, 8);
        if (rt_head_bwd_gpu(jobs, 2) >= 0) {
            rt_bq_check(q->v, q->len, 1, -127, 127, 16);
            rt_gemm_gpu_guarded(jobs, 2);
            rt_bq_ew(EW_SATC_RSHR, g->a->v, NULL, NULL, 0, g->a->v, NULL, T * D, 16, 0);
            rt_bq_ew(EW_RSHR, g->b->v, NULL, NULL, 0, g->b->v, NULL, V * D, 8, 0);
            rt_batch_out(g->a->v, 32);
            rt_batch_out(g->b->v, 0);
            return g;
        }
    }
    rt_batch_sync();
    for (int64_t t = 0; t < T; t++)
        if (a->v[t] < 0 || a->v[t] >= (1LL << 24)) rt_error(HEAD_BWD_RANGE);
    // On the GPU the kernels check the dlogits while loading them (bit 1 of the flags); errors are
    // still raised in the CPU's order: a, dlogits, then q.
    int gpu = rt_gpu_route(T * V * D, GPU_MIN_HEAD);
    if (!gpu) check_dlogits(dlogits);
    for (int64_t i = 0; i < q->len; i++)
        if (q->v[i] < -127 || q->v[i] > 127) {
            if (gpu) check_dlogits(dlogits);
            rt_error("ihead_bwd: activations must be int8");
        }
    igrads_t *g = grads_new(T * D, V * D, 0);
    if (gpu) {
        // dh = sum_r rshr(dl[t][r] scale[r], 16) E[r]  and  dE[r] = sum_t rshr(dl[t][r] a[t], 16) q[t]
        rt_gemm_job jobs[2] = {
            {2, dlogits->v, E->q, E->scale, g->a->v, dlogits->len, V * D, T * D, V, T, D, V, V, 1, D, 1, D},
            {3, dlogits->v, q->v, a->v, g->b->v, dlogits->len, q->len, V * D, T, V, D, T, 1, V, D, 1, D},
        };
        int f = rt_head_bwd_gpu(jobs, 2);  // int32 multiply-adds, exact for terms below 2^37
        if (f >= 0) {
            if (f & 2) rt_error(HEAD_BWD_RANGE);
            if (f & 1) rt_gemm_gpu(jobs, 2);  // wider terms: the int64 kernels
            int64_t n = 0;
            for (int64_t i = 0; i < T * D; i++) g->a->v[i] = satc(rshr(g->a->v[i], 16), &n);
            for (int64_t i = 0; i < V * D; i++) g->b->v[i] = rshr(g->b->v[i], 8);
            sat_count += n;
            return g;
        }
        check_dlogits(dlogits);  // no GPU after all
    }
    head_job j = {E, q->v, a->v, dlogits->v, T, g->a->v, g->b->v, 0, 1};
    dispatch_queue_t qu = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    if (big(T * V * D)) dispatch_apply_f((size_t)T, qu, &j, head_dh);
    else for (int64_t t = 0; t < T; t++) head_dh(&j, (size_t)t);
    j.chunk = 16;
    size_t chunks = (size_t)((V + 15) / 16);
    if (big(T * V * D)) dispatch_apply_f(chunks, qu, &j, head_dE);
    else for (size_t c = 0; c < chunks; c++) head_dE(&j, c);
    sat_count += j.nsat;
    return g;
}

ints_t *rt_iembed_bwd(const ints_t *dE, const ints_t *tok, const ints_t *dx) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t T = tok->len, D = tokens("iembed_bwd", dx, T);
    if (D == 0 || dE->len % D) rt_error("iembed_bwd: token out of range");
    int64_t V = dE->len / D;
    for (int64_t t = 0; t < T; t++)
        if (tok->v[t] < 0 || tok->v[t] >= V) rt_error("iembed_bwd: token out of range");
    ints_t *y = ints_new(dE->len);
    memcpy(y->v, dE->v, sizeof(int64_t) * dE->len);
    for (int64_t t = 0; t < T; t++)
        for (int64_t i = 0; i < D; i++) y->v[tok->v[t] * D + i] += dx->v[t * D + i];
    return y;
}

// ---------------------------------------------------------------- RMSNorm with gain

igrads_t *rt_inorm_bwd(const ints_t *x, const ints_t *g, const ints_t *dy) {
    same("inorm_bwd", x, dy);
    int64_t n = g->len;
    if (n == 0 || x->len % n) rt_error("inorm_bwd: length is not a multiple of the gains'");
    int64_t T = x->len / n, ns = 0;
    igrads_t *G = grads_new(x->len, n, 0);
    if (rt_batch_on() && x->len < BATCH_MAX_N) {  // tern/metal/iops.metal norm_bwd, colsum
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        rt_bq_norm_bwd(x->v, g->v, dy->v, G->a->v, G->b->v, T, n);
        rt_batch_out(G->a->v, 32);
        rt_batch_out(G->b->v, 0);
        return G;
    }
    rt_batch_sync();
    int64_t *xh = xmalloc(sizeof(int64_t) * n), *gd = xmalloc(sizeof(int64_t) * n), *dg = G->b->v;
    memset(dg, 0, sizeof(int64_t) * n);
    for (int64_t t = 0; t < T; t++) {
        const int64_t *xv = x->v + t * n, *dv = dy->v + t * n;
        int64_t mx = 0, mg = 0;
        for (int64_t i = 0; i < n; i++) mx = iabs(xv[i]) > mx ? iabs(xv[i]) : mx;
        int64_t s = bitlen(mx) - NORM_BITS, ss = 0;
        if (s < 0) s = 0;
        for (int64_t i = 0; i < n; i++) {
            int64_t z = rshr(xv[i], s);
            ss += z * z;
        }
        int64_t ms = ss / n + (EPS2 >> (2 * s)), r = isqrt64(ms << (2 * RSQ_FRAC));
        int64_t R = (1LL << 62) / r, tt = bitlen(R) - 39;
        if (tt < 0) tt = 0;
        for (int64_t i = 0; i < n; i++) {
            xh[i] = rshr(rshr(xv[i], s) * (R >> tt), 39 - tt);  // xhat, Q16
            gd[i] = rshr(g->v[i] * dv[i], F_G);                 // g dy, Q24
            mg = iabs(gd[i]) > mg ? iabs(gd[i]) : mg;
            dg[i] += rshr(dv[i] * xh[i], 16);
        }
        int64_t k = bitlen(mg) - 24, c = 0, mu, mu_ = 0;
        if (k < 0) k = 0;
        for (int64_t i = 0; i < n; i++) c += xh[i] * rshr(gd[i], k);
        mu = k <= 16 ? rdivs(c, n << (16 - k)) : rdivs(c, n) * (1LL << (k - 16));
        for (int64_t i = 0; i < n; i++) {
            gd[i] -= rshr(xh[i] * mu, 16);  // u
            mu_ = iabs(gd[i]) > mu_ ? iabs(gd[i]) : mu_;
        }
        int64_t t2 = bitlen(mu_) + bitlen(R) - 62;
        if (t2 < 0) t2 = 0;
        int64_t Rs = R >> t2, sh = 39 + s - t2;
        int64_t *o = G->a->v + t * n;
        for (int64_t i = 0; i < n; i++) o[i] = satc(rshr(gd[i] * Rs, sh), &ns);
    }
    free(xh), free(gd);
    sat_count += ns;
    return G;
}

// ---------------------------------------------------------------- SwiGLU, residual adds

ints_t *rt_isilu_bwd(const ints_t *x, const ints_t *dy, const ints_t *table) {
    if (table->len != 65536) rt_error("isilu_bwd: table must have 65536 entries");
    same("isilu_bwd", x, dy);
    ints_t *y = ints_new(x->len);
    if (rt_batch_on() && x->len < BATCH_MAX_N) {
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        rt_bq_ew(EW_SILU_BWD, x->v, dy->v, table->v, table->len, y->v, NULL, x->len, 0, 0);
        rt_batch_out(y->v, 32);
        return y;
    }
    rt_batch_sync();
    int64_t n = 0;
    for (int64_t i = 0; i < x->len; i++) y->v[i] = satc(rshr(table->v[sat16(x->v[i]) + 32768] * dy->v[i], F_DSILU), &n);
    sat_count += n;
    return y;
}

igrads_t *rt_imul_bwd(const ints_t *a, const ints_t *b, const ints_t *dy, int64_t fa, int64_t fb) {
    if (fa < 0 || fa > 62 || fb < 0 || fb > 62) rt_error("imul_bwd: shifts must be in 0..62");
    same("imul_bwd", a, b);
    same("imul_bwd", a, dy);
    igrads_t *g = grads_new(a->len, a->len, 0);
    if (rt_batch_on() && a->len < BATCH_MAX_N) {
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        rt_bq_ew(EW_MUL_BWD, a->v, b->v, dy->v, dy->len, g->a->v, g->b->v, a->len, fa, fb);
        rt_batch_out(g->a->v, 32);
        rt_batch_out(g->b->v, 32);
        return g;
    }
    rt_batch_sync();
    int64_t n = 0;
    for (int64_t i = 0; i < a->len; i++) {
        g->a->v[i] = satc(rshr(dy->v[i] * b->v[i], fb), &n);
        g->b->v[i] = satc(rshr(dy->v[i] * a->v[i], fa), &n);
    }
    sat_count += n;
    return g;
}

ints_t *rt_iaddc(const ints_t *a, const ints_t *b) {
    same("iaddc", a, b);
    ints_t *y = ints_new(a->len);
    if (rt_batch_on() && a->len < BATCH_MAX_N) {
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        rt_bq_ew(EW_ADDC, a->v, b->v, NULL, 0, y->v, NULL, a->len, 0, 0);
        rt_batch_out(y->v, 32);
        return y;
    }
    rt_batch_sync();
    int64_t n = 0;
    for (int64_t i = 0; i < a->len; i++) y->v[i] = satc(a->v[i] + b->v[i], &n);
    sat_count += n;
    return y;
}

void rt_isat_add(int64_t n) { sat_count += n; }  // a GPU batch's saturations (tern/rt_gpu_batch.m)

int64_t rt_isat_count(void) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t n = sat_count;
    sat_count = 0;
    return n;
}

// ---------------------------------------------------------------- RoPE: rotate by -theta

static int64_t seq_rows(const char *what, const ints_t *x, int64_t D, int64_t T) {
    if (D <= 0 || T <= 0 || x->len % (D * T))
        FAIL("%s: length %lld is not a multiple of D * T = %lld * %lld", what, (long long)x->len, (long long)D, (long long)T);
    return x->len / D;
}

// rows of width D; row r is at position r mod T (N = B * T rows, as the training forward)
ints_t *rt_irope_bwd(const ints_t *dy, int64_t D, int64_t T, int64_t n_heads, const ints_t *table) {
    int64_t N = seq_rows("irope_bwd", dy, D, T);
    if (n_heads <= 0 || D % n_heads || (D / n_heads) % 2) rt_error("irope_bwd: heads must split the width into even head dims");
    int64_t hd = D / n_heads, half = hd / 2;
    if (T * half * 2 > table->len) rt_error("irope_bwd: position beyond the table");
    ints_t *y = ints_new(dy->len);
    if (rt_batch_on() && dy->len < BATCH_MAX_N) {
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        rt_bq_rope(dy->v, table->v, table->len, y->v, dy->len, D, T, hd, half, 1);
        rt_batch_out(y->v, 32);
        return y;
    }
    rt_batch_sync();
    int64_t n = 0;
    for (int64_t t = 0; t < N; t++) {
        const int64_t *tb = table->v + (t % T) * half * 2;
        for (int64_t h = 0; h < n_heads; h++) {
            const int64_t *v = dy->v + t * D + h * hd;
            int64_t *o = y->v + t * D + h * hd;
            for (int64_t i = 0; i < half; i++) {
                int64_t c = tb[2 * i], s = tb[2 * i + 1], d1 = v[i], d2 = v[i + half];
                o[i] = satc(rshr(d1 * c + d2 * s, F_ROPE), &n);
                o[i + half] = satc(rshr(d2 * c - d1 * s, F_ROPE), &n);
            }
        }
    }
    sat_count += n;
    return y;
}

// ---------------------------------------------------------------- causal attention

typedef struct {
    const int64_t *Q, *K, *V, *dO;
    int64_t T, D, hd, H, isq, *dQ, *dK, *dV, nsat;
} attn_job;

static void attn_head(void *ctx, size_t job) {  // job = sequence * H + head
    attn_job *j = ctx;
    int64_t T = j->T, D = j->D, hd = j->hd, off = ((int64_t)job % j->H) * hd + ((int64_t)job / j->H) * T * D, n = 0;
    // P (Q15, as the forward) and then dS, row t over u <= t; lower triangle stored densely
    int64_t *P = xmalloc(sizeof(int64_t) * T * T), *dS = xmalloc(sizeof(int64_t) * T * T);
    int64_t *acc = xmalloc(sizeof(int64_t) * hd);
#define AT(m, t, d) (j->m[(t) * D + off + (d)])
    for (int64_t t = 0; t < T; t++) {
        int64_t *p = P + t * T, mx = INT64_MIN, S = 0;
        for (int64_t u = 0; u <= t; u++) {
            int64_t dot = 0;
            for (int64_t d = 0; d < hd; d++) dot += AT(Q, t, d) * AT(K, u, d);
            p[u] = rshr(dot * j->isq, 2 * F_H + F_ISQ - F_S);
            mx = p[u] > mx ? p[u] : mx;
        }
        for (int64_t u = 0; u <= t; u++) S += (p[u] = iexp(p[u] - mx));
        for (int64_t u = 0; u <= t; u++) p[u] = ((p[u] << F_P) + (S >> 1)) / S;
        // dP, row dot, dS
        int64_t *ds = dS + t * T, rd = 0;
        for (int64_t u = 0; u <= t; u++) {
            int64_t dot = 0;
            for (int64_t d = 0; d < hd; d++) dot += AT(dO, t, d) * AT(V, u, d);
            ds[u] = satc(rshr(dot, F_H), &n);  // dP, Q24
            rd += p[u] * ds[u];
        }
        rd = rshr(rd, F_P);
        for (int64_t u = 0; u <= t; u++) ds[u] = rshr(rshr(p[u] * (ds[u] - rd), F_P) * j->isq, F_ISQ);
    }
    for (int64_t u = 0; u < T; u++) {  // dV[u] = P[:, u]^T dO, dK[u] = dS[:, u]^T Q
        memset(acc, 0, sizeof(int64_t) * hd);
        for (int64_t t = u; t < T; t++) {
            int64_t p = P[t * T + u];
            for (int64_t d = 0; d < hd; d++) acc[d] += p * AT(dO, t, d);
        }
        for (int64_t d = 0; d < hd; d++) j->dV[off + u * D + d] = satc(rshr(acc[d], F_P), &n);
        memset(acc, 0, sizeof(int64_t) * hd);
        for (int64_t t = u; t < T; t++) {
            int64_t s = dS[t * T + u];
            for (int64_t d = 0; d < hd; d++) acc[d] += s * AT(Q, t, d);
        }
        for (int64_t d = 0; d < hd; d++) j->dK[off + u * D + d] = satc(rshr(acc[d], F_H), &n);
    }
    for (int64_t t = 0; t < T; t++) {  // dQ[t] = dS[t] K
        memset(acc, 0, sizeof(int64_t) * hd);
        for (int64_t u = 0; u <= t; u++) {
            int64_t s = dS[t * T + u];
            for (int64_t d = 0; d < hd; d++) acc[d] += s * AT(K, u, d);
        }
        for (int64_t d = 0; d < hd; d++) j->dQ[off + t * D + d] = satc(rshr(acc[d], F_H), &n);
    }
#undef AT
    free(P), free(dS), free(acc);
    __atomic_fetch_add(&j->nsat, n, __ATOMIC_RELAXED);
}

static int attn_in_range(const ints_t *x, int bits) {  // every value fits `bits` signed bits
    int b = rt_batch_bound(x->v);
    if (b >= 0) return b > 0 && b <= bits;
    int64_t hi = (1LL << (bits - 1)) - 1;
    for (int64_t i = 0; i < x->len; i++)
        if (x->v[i] < -hi - 1 || x->v[i] > hi) return 0;
    return 1;
}

igrads_t *rt_iattn_bwd(const ints_t *Q, const ints_t *K, const ints_t *V, const ints_t *dO, int64_t D, int64_t T,
                       int64_t n_heads) {
    int64_t N = seq_rows("iattn_bwd", Q, D, T);
    if (K->len != Q->len || V->len != Q->len || dO->len != Q->len || n_heads <= 0 || D % n_heads)
        rt_error("iattn_bwd: shape mismatch");
    int64_t hd = D / n_heads, jobs = N / T * n_heads;
    igrads_t *g = grads_new(Q->len, Q->len, Q->len);
    attn_job j = {Q->v, K->v, V->v, dO->v, T, D, hd, n_heads, isqrt64((1LL << (2 * F_ISQ)) / hd),
                  g->a->v, g->b->v, g->c->v, 0};
    // queued when the kernels are exact for the inputs: q, k, v int16 and dO int32, by the bound of the
    // queued op that writes them or, for the others, checked here
    if (rt_batch_on() && attn_in_range(Q, 16) && attn_in_range(K, 16) && attn_in_range(V, 16) && attn_in_range(dO, 32)) {
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        if (rt_iattn_gpu(Q->v, K->v, V->v, dO->v, N / T, T, D, n_heads, j.isq, g->a->v, NULL, NULL, g->b->v, g->c->v,
                         &j.nsat) > 0) {
            rt_batch_out(g->a->v, 32);
            rt_batch_out(g->b->v, 32);
            rt_batch_out(g->c->v, 32);
            return g;
        }
    }
    rt_batch_sync();
    // the fused GPU kernels (tern/metal/iattn.metal); inputs outside int16 q, k, v / int32 dO: CPU
    if (rt_gpu_route(jobs * T * (T + 1) / 2 * hd, GPU_MIN_ATT) &&
        rt_iattn_gpu(Q->v, K->v, V->v, dO->v, N / T, T, D, n_heads, j.isq, g->a->v, NULL, NULL, g->b->v, g->c->v,
                     &j.nsat) > 0) {
        sat_count += j.nsat;
        return g;
    }
    if (big(N * T * D) && jobs > 1)
        dispatch_apply_f((size_t)jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, attn_head);
    else
        for (int64_t h = 0; h < jobs; h++) attn_head(&j, (size_t)h);
    sat_count += j.nsat;
    return g;
}

// ---------------------------------------------------------------- BitLinear error quantizers

static void check_err(const char *what, const ints_t *e) {
    for (int64_t i = 0; i < e->len; i++)
        if (iabs(e->v[i]) >= (1LL << 31)) FAIL("%s: errors must fit int32", what);
}

igrads_t *rt_iqerr8(const ints_t *e, int64_t T, int64_t seed, int64_t ctr) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t n = tokens("iqerr8", e, T);
    check_err("iqerr8", e);
    igrads_t *g = grads_new(e->len, T, 0);
    uint32_t key = prng_key(seed, ctr);
    for (int64_t t = 0; t < T; t++) {
        const int64_t *ev = e->v + t * n;
        int64_t m = 0;
        for (int64_t i = 0; i < n; i++) m = iabs(ev[i]) > m ? iabs(ev[i]) : m;
        g->b->v[t] = m;
        int64_t mm = m ? m : 1;
        for (int64_t i = 0; i < n; i++) {
            int64_t v = iabs(ev[i]) * 127, q0 = v / mm, rem = v - q0 * mm;
            int64_t r = lowbias32((uint32_t)(t * n + i) + key);
            g->a->v[t * n + i] = sgn(ev[i]) * (q0 + (r * mm < (rem << 32)));
        }
    }
    return g;
}

ints_t *rt_ierr_rescale(const ints_t *acc, const ints_t *m, int64_t wscale) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t T = m->len, n = tokens("ierr_rescale", acc, T), ns = 0;
    if (wscale < 0 || wscale >= (1LL << 24)) rt_error("ierr_rescale: scale out of range");
    for (int64_t t = 0; t < T; t++)
        if (m->v[t] < 0 || m->v[t] >= (1LL << 31)) rt_error("ierr_rescale: scale out of range");
    for (int64_t i = 0; i < acc->len; i++)
        if (iabs(acc->v[i]) >= (1LL << 22)) rt_error("ierr_rescale: accumulator out of range");
    ints_t *y = ints_new(acc->len);
    for (int64_t t = 0; t < T; t++) {
        int64_t c = (wscale * m->v[t] + 127 * 128) / (127 * 256);
        for (int64_t i = 0; i < n; i++) y->v[t * n + i] = satc(rshr(acc->v[t * n + i] * c, 16), &ns);
    }
    sat_count += ns;
    return y;
}

// ---------------------------------------------------------------- the fused BitLinear backward

// ibitlinear_bwd(L, dy, h, seed, ctr, dw, prev) (tern/intops_fused.py): for T = len(h.a) tokens
//   (q, m) = iqerr8(dy, T, seed, ctr + 1);  dx = ierr_rescale(matvec_t(L.w, q), m, L.scale)
//   dx = iaddc(prev, dx) when prev is not empty
//   dW = outer_acc8(iqerr8w(dy, h.a, seed, ctr), h.q, len(dy) / T) when dw != 0, else empty
// On the GPU (tern/rt_metal.m rt_bl_bwd_gpu) the quantizers, both products, the rescale and the
// addition run in one command buffer; the CPU path (and the fallback for TERN_METAL_FUSE=0, sizes the
// kernels don't take, or any argument error) is that composition of the builtins.
typedef struct { trits_t *w; int64_t scale, shift, bits; } ibitlinear_t;
typedef struct { ints_t *q, *a, *rms; } inseq_t;
ints_t *rt_matvec_t(const trits_t *w, const ints_t *e);  // tern/rt_train.c
ints_t *rt_outer_acc8(const ints_t *E, const ints_t *X, int64_t out);
ints_t *rt_iqerr8w(const ints_t *e, const ints_t *a, int64_t seed, int64_t ctr);  // tern/rt_int_step.c
int rt_fuse_enabled(void);
int rt_bl_bwd_gpu(const trits_t *w, const int64_t *dy, const int64_t *ha, const int64_t *hq, int64_t T, int64_t ws,
                  uint32_t key_dx, uint32_t key_dw, const int64_t *prev, int64_t *dx, int64_t *dW, int64_t *nsat);
#define GPU_MIN_BWD ((int64_t)1 << 24)  // T out in, as matvec_t's (tern/rt_train.c GPU_MIN_MT)

igrads_t *rt_ibitlinear_bwd(const ibitlinear_t *L, const ints_t *dy, const inseq_t *h, int64_t seed, int64_t ctr,
                            int64_t dw, const ints_t *prev) {
    const trits_t *w = L->w;
    int64_t T = h->a->len, out = w->rows, in = w->cols;
    igrads_t *g = grads_new(0, 0, 0);
    if (rt_batch_on() && T > 0 && out > 0 && in > 0 && dy->len == T * out && L->scale >= 0 && L->scale < (1LL << 24) &&
        (prev->len == 0 || prev->len == T * in) && (!dw || h->q->len == T * in) && rt_fuse_enabled()) {
        // queued; the errors in the order of the composition below: iqerr8's range, ierr_rescale's
        // accumulator, iqerr8w's units, outer_acc8's int8
        g->a = ints_new(T * in);
        if (dw) g->b = ints_new(out * in);
        rt_batch_op(4, "iqerr8: errors must fit int32", 2, "ierr_rescale: accumulator out of range", 8,
                    "iqerr8w: units out of range", 1, "outer_acc8: values must be int8");
        if (dw) rt_bq_check(h->a->v, T, 1, 0, (1LL << 31) - 1, 8);
        int64_t ns = 0;
        if (rt_bl_bwd_gpu(w, dy->v, h->a->v, h->q->v, T, L->scale, prng_key(seed, ctr + 1), prng_key(seed, ctr),
                          prev->len ? prev->v : NULL, g->a->v, dw ? g->b->v : NULL, &ns) >= 0) {
            rt_batch_out(g->a->v, 32);
            if (dw) rt_batch_out(g->b->v, 0);
            return g;
        }
    }
    if (rt_batch_on()) {  // the composition, queued op by op where it can be
        igrads_t *Q = rt_iqerr8(dy, T, seed, ctr + 1);
        g->a = rt_ierr_rescale(rt_matvec_t(w, Q->a), Q->b, L->scale);
        if (prev->len) g->a = rt_iaddc(prev, g->a);
        g->b = dw ? rt_outer_acc8(rt_iqerr8w(dy, h->a, seed, ctr), h->q, dy->len / T) : ints_new(0);
        return g;
    }
    int ok = T > 0 && out > 0 && in > 0 && dy->len == T * out && L->scale >= 0 && L->scale < (1LL << 24) &&
             (prev->len == 0 || prev->len == T * in) && (!dw || h->q->len == T * in) && rt_fuse_enabled() &&
             rt_gpu_route(T * out * in, GPU_MIN_BWD);
    for (int64_t t = 0; ok && dw && t < T; t++) ok = h->a->v[t] >= 0 && h->a->v[t] < (1LL << 31);
    if (ok) {
        g->a = ints_new(T * in);
        if (dw) g->b = ints_new(out * in);
        int64_t ns = 0;
        int f = rt_bl_bwd_gpu(w, dy->v, h->a->v, h->q->v, T, L->scale, prng_key(seed, ctr + 1), prng_key(seed, ctr),
                              prev->len ? prev->v : NULL, g->a->v, dw ? g->b->v : NULL, &ns);
        if (f >= 0) {  // the CPU's first error: iqerr8's range, ierr_rescale's accumulator, outer_acc8's int8
            if (f & 4) FAIL("%s: errors must fit int32", "iqerr8");
            if (f & 2) rt_error("ierr_rescale: accumulator out of range");
            if (f & 1) FAIL("%s: values must be int8", "outer_acc8");
            sat_count += ns;
            return g;
        }
    }
    igrads_t *Q = rt_iqerr8(dy, T, seed, ctr + 1);
    g->a = rt_ierr_rescale(rt_matvec_t(w, Q->a), Q->b, L->scale);
    if (prev->len) g->a = rt_iaddc(prev, g->a);
    g->b = dw ? rt_outer_acc8(rt_iqerr8w(dy, h->a, seed, ctr), h->q, dy->len / T) : ints_new(0);
    return g;
}

static const int POW3[3] = {1, 3, 9};

iterr_t *rt_iqerr3(const ints_t *e, const ints_t *a, int64_t seed, int64_t ctr) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    int64_t T = a->len, n = tokens("iqerr3", e, T);
    check_err("iqerr3", e);
    for (int64_t t = 0; t < T; t++)
        if (a->v[t] < 0 || a->v[t] >= (1LL << 31)) rt_error("iqerr3: units out of range");
    iterr_t *res = rt_alloc(sizeof *res);
    // the trits (T x n) in the forward kernel layout (as rt.c trits_from)
    trits_t *w = rt_alloc(sizeof *w);
    res->e = w;
    w->rows = T, w->cols = n, w->blocks = (T + 63) / 64, w->groups = (n + 11) / 12 * 4;
    size_t size = (size_t)(w->blocks * w->groups * 64);
    w->idx = rt_alloc_atomic(size ? size : 1);
    memset(w->idx, 13, size);
    res->s = ints_new(T);
    uint32_t key = prng_key(seed, ctr);
    int64_t P = 0, *p = xmalloc(sizeof(int64_t) * T);
    for (int64_t t = 0; t < T; t++) {
        const int64_t *ev = e->v + t * n;
        int64_t m = 0;
        for (int64_t i = 0; i < n; i++) m = iabs(ev[i]) > m ? iabs(ev[i]) : m;
        int64_t mm = m ? m : 1;
        for (int64_t i = 0; i < n; i++) {
            int64_t r = lowbias32((uint32_t)(t * n + i) + key);
            int64_t tau = sgn(ev[i]) * (r * mm < (iabs(ev[i]) << 32));
            w->idx[((t / 64) * w->groups + i / 3) * 64 + t % 64] += (int)tau * POW3[i % 3];
        }
        p[t] = rshr(m * a->v[t], 16);
        P = p[t] > P ? p[t] : P;
    }
    res->scale = P;
    for (int64_t t = 0; t < T; t++) {
        if (P == 0) {
            res->s->v[t] = 0;
            continue;
        }
        int64_t num = S_MAX * p[t], s0 = num / P, rem = num - s0 * P;
        int64_t r16 = lowbias32((uint32_t)(T * n + t) + key) >> 16;
        res->s->v[t] = s0 + (r16 * P < (rem << 16));
    }
    free(p);
    return res;
}
