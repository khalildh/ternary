// Integer update of the non-ternary parameters (embedding, norm gains, BitLinear scales).
//
// Compiled version of tern/intops_params.py; the specification is tern/intref_params.py
// (prose: docs/integer_params.md). Bit-exact with both (tests/test_int_params.py).
// No floating point.
//
//   pstate(groups, seed) -> ints                     [t, c, seed, n_clip, n_up, n_down, r2 (lo, hi) per group]
//   param_update(P, M, E, S, G, hp) -> clipped       hp = [rule (0 sr, 1 lion), f, lr, lrwd, eta, b1, b2]
//
// P, M, E and S are updated in place.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "rt_batch.h"

void *rt_alloc_atomic_zeroed(size_t n);
void rt_error(const char *msg);

typedef struct { int64_t len; int64_t *v; } ints_t;  // layout shared with tern/rt.c

static ints_t *ints_new(int64_t len) {
    ints_t *x = rt_alloc_atomic_zeroed(sizeof *x + sizeof(int64_t) * (len ? len : 1));
    x->len = len;
    x->v = (int64_t *)(x + 1);
    return x;
}

typedef unsigned __int128 u128;

#define ONE 65536
#define MLEV 4
#define QMAX8 127
#define HDR 6
#define BETA_SHIFT 7

static void fail(const char *msg) {
    static char buf[200];
    snprintf(buf, sizeof buf, "param_update: %s", msg);
    rt_error(buf);
}

static inline uint32_t lowbias32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static inline int64_t sat32(int64_t v) { return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : v; }
static inline int64_t clip(int64_t v, int64_t lim) { return v > lim ? lim : v < -lim ? -lim : v; }
static inline int64_t iabs(int64_t v) { return v < 0 ? -v : v; }

static uint64_t isqrt128(u128 n) {  // floor(sqrt(n)), n < 2^126
    u128 r = 0, bit = (u128)1 << 124;
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= r + bit) n -= r + bit, r = (r >> 1) + bit;
        else r >>= 1;
        bit >>= 2;
    }
    return (uint64_t)r;
}

ints_t *rt_pstate(int64_t groups, int64_t seed) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    if (groups < 1) rt_error("pstate(groups >= 1, seed)");
    ints_t *s = ints_new(HDR + 2 * groups);
    s->v[2] = seed;
    return s;
}

static u128 r2_get(const ints_t *s, int64_t k) {
    return (u128)(uint64_t)s->v[HDR + 2 * k + 1] << 64 | (uint64_t)s->v[HDR + 2 * k];
}

static void fold(ints_t *s, const u128 *msq, int64_t groups) {
    for (int64_t k = 0; k < groups; k++) {
        u128 r2 = r2_get(s, k);
        r2 = r2 - (r2 >> BETA_SHIFT) + (msq[k] >> BETA_SHIFT);
        s->v[HDR + 2 * k] = (int64_t)(uint64_t)r2, s->v[HDR + 2 * k + 1] = (int64_t)(uint64_t)(r2 >> 64);
    }
    uint64_t c = (uint64_t)s->v[1];
    s->v[1] = (int64_t)(c - (c >> BETA_SHIFT) + (((uint64_t)1 << 32) >> BETA_SHIFT));
}

static void mult(const ints_t *s, int64_t k, int64_t eta, int64_t *K, int64_t *S) {
    uint64_t c = (uint64_t)s->v[1];
    u128 rhat = c ? (r2_get(s, k) << 32) / c : 0;
    int64_t rms = (int64_t)isqrt128(rhat << 8);
    *K = 0, *S = 0;
    if (rms && eta)
        for (int64_t sh = 62; sh >= 0; sh--) {
            u128 q = ((u128)eta << (sh + 8)) / (u128)rms;
            if (q < ((u128)1 << 31)) { *K = (int64_t)q, *S = sh; return; }
        }
}

int64_t rt_param_update(ints_t *P, ints_t *M, ints_t *E, ints_t *S, const ints_t *G, const ints_t *hp) {
    rt_batch_sync();  // queued GPU work first (tern/rt_batch.h)
    if (hp->len != 7 && hp->len != 9) fail("hp = [rule, f, lr, lrwd, eta, b1, b2] or [..., nolag, gmul]");
    int64_t rule = hp->v[0], f = hp->v[1], lr = hp->v[2], lrwd = hp->v[3], eta = hp->v[4], b1 = hp->v[5],
            b2 = hp->v[6];
    // optional: nolag = 1 folds this step's mean square in before normalizing (no lag); gmul (Q16)
    // multiplies the gradient first (global gradient clipping, computed by the caller)
    int64_t nolag = hp->len == 9 ? hp->v[7] : 0, gmul = hp->len == 9 ? hp->v[8] : ONE;
    if (nolag != 0 && nolag != 1) fail("nolag must be 0 or 1");
    if (rule != 0 && rule != 1) fail("rule must be 0 (sr) or 1 (lion)");
    int64_t rows = E->len, groups = rows ? rows : 1, n = P->len;
    if (S->len != HDR + 2 * groups) fail("state has the wrong number of groups");
    if (G->len != n || n == 0) fail("gradient and values must have the same (non-zero) length");
    if (rule == 1 && M->len != n) fail("momentum must have the values' length");
    if (rows && n % rows) fail("values are not rows x cols");
    int64_t cols = rows ? n / rows : n;
    if (rows) {
        for (int64_t i = 0; i < n; i++)
            if (iabs(P->v[i]) > QMAX8) fail("embedding: int8 rows x cols");
        for (int64_t r = 0; r < rows; r++)
            if (E->v[r] <= 0) fail("embedding: one positive scale per row");
    } else if (f < 16 || f > 40) {
        fail("fixed point: 16 <= f <= 40");
    }
    if (rule == 1)
        for (int64_t i = 0; i < n; i++)
            if (iabs(M->v[i]) > MLEV) fail("momentum must be in -4..4");
    for (int64_t i = 0; i < n; i++)
        if (G->v[i] >= (int64_t)1 << 31 || G->v[i] <= -((int64_t)1 << 31)) fail("gradient must fit int32");
    if (!(lr >= 0 && lr < (int64_t)1 << 31 && lrwd >= 0 && lrwd < (int64_t)1 << 31 && eta > 0 &&
          eta < (int64_t)1 << 31 && b1 >= 0 && b1 <= ONE && b2 >= 0 && b2 <= ONE && gmul >= 0 && gmul <= ONE))
        fail("hyper-parameter out of range");
    const int64_t *Gv = G->v;
    int64_t *Gm = NULL;
    if (gmul != ONE) {  // rshr(G gmul, 16)
        Gm = malloc(sizeof(int64_t) * (size_t)n);
        for (int64_t i = 0; i < n; i++) Gm[i] = (G->v[i] * gmul + (1 << 15)) >> 16;
        Gv = Gm;
    }
    if (rule == 0) eta = ONE;

    u128 *msq = malloc(sizeof(u128) * (size_t)groups);
    for (int64_t k = 0; k < groups; k++) {
        u128 ss = 0;
        for (int64_t j = 0; j < cols; j++) {
            int64_t g = Gv[k * cols + j];
            ss += (u128)(g * g);
        }
        msq[k] = (ss << 8) / (u128)cols;
    }
    int64_t t = S->v[0] + 1;
    S->v[0] = t;
    if (t == 1 || nolag) fold(S, msq, groups);
    uint64_t seed = (uint64_t)S->v[2];
    uint32_t key = lowbias32((uint32_t)seed ^ lowbias32((uint32_t)t)) ^ (uint32_t)(seed >> 32);

    int64_t clips = 0, n_up = 0, n_down = 0;
    int64_t *v = malloc(sizeof(int64_t) * (size_t)cols);
    uint32_t *h = malloc(sizeof(uint32_t) * (size_t)cols);
    for (int64_t k = 0; k < groups; k++) {
        int64_t K, Sh, L;
        mult(S, k, eta, &K, &Sh);
        if (rows) L = (lr << 16) / E->v[k];
        else L = lr << (f - 16);
        if (L >= (int64_t)1 << 31) fail("step size too large: lr * 2^f (or lr / e) must be < 2^15 LSBs");
        int64_t vmax = 0;
        for (int64_t j = 0; j < cols; j++) {
            int64_t i = k * cols + j, p = P->v[i];
            int64_t z = sat32((Gv[i] * K) >> Sh);
            uint32_t hh = h[j] = lowbias32((uint32_t)i + key);
            int64_t d;
            if (rule == 1) {
                int64_t m = M->v[i];
                int64_t c = b1 * m * ONE + (ONE - b1) * z;
                int64_t vm = b2 * m * ONE + (ONE - b2) * z;
                M->v[i] = clip((vm + (int64_t)((hh >> 17) << 17)) >> 32, MLEV);
                d = (c > 0) - (c < 0);
                d *= L;
            } else {
                d = (z * L) >> 16;
            }
            v[j] = ((int64_t)((uint64_t)p << 16)) - d - ((p * lrwd) >> 16);
            if (iabs(v[j]) > vmax) vmax = iabs(v[j]);
        }
        int up = rows && vmax > ((int64_t)QMAX8 << 16);
        int64_t pmax = 0;
        for (int64_t j = 0; j < cols; j++) {
            v[j] = up ? (v[j] + (int64_t)(h[j] & 0x1FFFF)) >> 17 : (v[j] + (int64_t)(h[j] & 0xFFFF)) >> 16;
            if (iabs(v[j]) > pmax) pmax = iabs(v[j]);
        }
        int64_t lim = rows ? QMAX8 : INT32_MAX;
        if (rows) {
            int64_t e = up ? E->v[k] << 1 : E->v[k];
            int down = !up && pmax > 0 && pmax < QMAX8 / 4 + 1 && e > 1;
            if (down) {
                e >>= 1;
                for (int64_t j = 0; j < cols; j++) v[j] <<= 1;
            }
            if (e >= (int64_t)1 << 40) fail("embedding row scale overflow");
            E->v[k] = e, n_up += up, n_down += down;
        }
        for (int64_t j = 0; j < cols; j++) {
            if (iabs(v[j]) > lim) clips++;
            P->v[k * cols + j] = clip(v[j], lim);
        }
    }
    if (t >= 2 && !nolag) fold(S, msq, groups);
    S->v[3] += clips, S->v[4] += n_up, S->v[5] += n_down;
    free(msq), free(v), free(h), free(Gm);
    return clips;
}
