// The compiled tool nets in the browser (docs/hf_space.md "Tools in the browser"): tfs/circuit.py's runner in C, one
// position at a time beside decoder.c's hybrid, and tfs/tools.py's arbiter. A net is examples/wire/toolnet.tern's
// export (space/web/toolnets.py packs it): a token feature table, a position table, constants, ReGLU operations in
// levels (every coefficient a trit), and hard attention heads through the model's integer softmax (tern/intref.py
// iscores / isoftmax / iexp, the integers of tfs/net.py Net.attend). The arbiter: the first tool that fires (in
// priority order) forces the token its output code names; where none fires the readout's mask lowers every reserved
// or padding token's score by B nb (the two-level head's member scores: tfs/tools.py `bump`, docs/hf_space.md).
//
// Integers only, int64 arithmetic wrapping as numpy's (the reference computes in int64 too); the key / value caches
// are int32 (their ranges are a few thousand / a million: checked, and tn_err() reports an overflow).
// C, not tern: tern has no WebAssembly target. Built into decoder.wasm with decoder.c (build_wasm.sh), and natively
// for the checks (test_native.c).

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef TN_PROFILE
#include <time.h>
#endif
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT
#endif

typedef int64_t i64;
typedef int32_t i32;
typedef uint64_t u64;

#define TN_MAGIC 0x746F6F6C6E657431LL
#define TN_MAGIC_WIDE 0x746F6F6C6E657432LL
#define TN_MAXT 64
#define TN_MAXNB 32
#ifdef TN_PROFILE
static u64 tn_times[TN_MAXT][6];   // four time counters, then attention rows / nonzero rows
static u64 tn_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (u64)t.tv_sec * 1000000000 + t.tv_nsec;
}
#define TN_TICK(name) u64 name = tn_ns()
#define TN_TIME(t, phase, start) (tn_times[t][phase] += tn_ns() - (start))
#else
#define TN_TICK(name)
#define TN_TIME(t, phase, start)
#endif
EXPORT i64 tn_profile_stat(int t, int phase) {
#ifdef TN_PROFILE
    return t >= 0 && t < TN_MAXT && phase >= 0 && phase < 6 ? tn_times[t][phase] : 0;
#else
    return 0;
#endif
}
#define MUL(a, b) ((i64)((u64)(a) * (u64)(b)))       // wrapping, as numpy's int64
#define ADD(a, b) ((i64)((u64)(a) + (u64)(b)))
#define SUB(a, b) ((i64)((u64)(a) - (u64)(b)))

static inline i64 tn_rshr(i64 v, int s) { return s > 0 ? (i64)((u64)v + ((u64)1 << (s - 1))) >> s : v; }
static inline i64 tn_fdiv(i64 a, i64 b) { i64 q = a / b; return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q; }
static inline i64 tn_sat32(i64 v) { return v > 2147483647LL ? 2147483647LL : v < -2147483648LL ? -2147483648LL : v; }

static const i64 TN_EXP_C[4] = {127494503, 515997870, 1070942615, 1073682383};
#define TN_LN2 45426


typedef struct {
    i32 depth, m, nq, nqt, nkt, nv;
    const i32 *qc, *qw, *kc, *kw, *v, *o;
    const i64 *qa, *ka;
    i32 *K, *V;                                   // (tmax, nq), (tmax, nv)
    i64 *page_K, *page_V;                         // optional normalized virtual rows, full int64
    i64 page_capacity, page_count;
} Head;

typedef struct {
    i64 lo, S, n, nfeat, npos, nconst, nops, nopl, nopg, nheads, depth, fire_w, notfire_w, nrows;
    const i32 *out_w, *feat_w, *rows_id, *pos_w, *pos_off, *const_w, *op_w, *op_d, *lr, *lw, *gr, *gw;
    const int8_t *feat_code, *feat_def, *rows, *pos_kind, *lc, *gc;
    const i64 *const_v;
    const i64 *wide_feat_def, *wide_rows;
    int wide_features;
    Head *heads;
    i64 *vals, *left, *gate, *q;
    i32 *lvl_op, *lvl_l, *lvl_g, *lvl_h;          // the first op / left triple / gate triple / head of each level
    i64 fire, notfire, code[TN_MAXNB];
} Tool;

typedef struct TNState {
    int error;
    i64 V, v0, nb, NT, NM, tmax;
    const i32 *masked;
    uint8_t *mask;                                // a bit per token
    Tool T[TN_MAXT];
    int on;
    i64 forced, fired;
    i64 *e, *s;                                   // (score_capacity) scores and exps
    i64 score_capacity;
    struct TNReuse *reuse;                        // optional, owned by the caller
    i64 last_position, last_token;
    int live_only;                                // batched lanes need no prefix snapshots
} TNState;

// Exact per-net transition memoization. Only an explicitly selected pure net
// may use it. The key contains the complete input features and previous K/V;
// the value contains wires, outputs and the new K/V row. Scratch arrays are
// overwritten before use by tn_step/tn_attend and are not recurrent state.
// No Python tool implementation supplies the cached result.
#define TN_REUSE_SLOTS 256
typedef struct {
    u64 hash;
    size_t key_n, value_n;
    uint8_t *data;
} TNEntry;
typedef struct TNReuse {
    const i32 *identity;
    i64 tmax;
    u64 tools;
    size_t limit, bytes, peak;
    u64 hits, misses, bypasses;
    u64 live_hits;
    TNState *front[TN_MAXT];                       // non-owning, cleared on detach/destroy
    TNEntry slots[TN_REUSE_SLOTS];
} TNReuse;

static void tn_reuse_forget(TNState *state) {
    if (state->reuse) for (int t = 0; t < TN_MAXT; t++)
        if (state->reuse->front[t] == state) state->reuse->front[t] = NULL;
}

static TNState tn_default;
static TNState *tn_active = &tn_default;
#define N (*tn_active)
#define tn_error (N.error)

static i64 tn_iexp(i64 d) {                       // intref.iexp: exp(d / 2^16) in Q30, d <= 0
    if (d > 0) { tn_error = 1; d = 0; }           // (a wrapped score: never on the checked streams)
    if (d <= -41 * TN_LN2) return 0;             // the existing z > 40 branch, before polynomial work
    i64 z = tn_fdiv(-d, TN_LN2), r = ADD(d, MUL(z, TN_LN2)), y = TN_EXP_C[0];
    for (int i = 1; i < 4; i++) y = ADD(tn_rshr(MUL(y, r), 16), TN_EXP_C[i]);
    return z > 40 ? 0 : tn_rshr(y, (int)z);
}


static const uint8_t *tn_take(const uint8_t **p, size_t n) {
    const uint8_t *r = *p;
    *p += (n + 15) & ~(size_t)15;
    return r;
}

// the blob of toolnets.py: 0 on success
EXPORT int tn_init(const uint8_t *blob, i64 tmax) {
    const i64 *h = (const i64 *)blob;
    if (h[0] != TN_MAGIC && h[0] != TN_MAGIC_WIDE) return 1;
    int wide_features = h[0] == TN_MAGIC_WIDE;
    N.V = h[1]; N.v0 = h[2]; N.nb = h[3]; N.NT = h[4]; N.NM = h[5]; N.tmax = tmax;
    if (N.NT > TN_MAXT || N.nb > TN_MAXNB) return 2;
    const uint8_t *p = blob + 16 * 8;
    N.masked = (const i32 *)tn_take(&p, N.NM * 4);
    N.mask = calloc((N.V + 7) / 8, 1);
    if (!N.mask) return 3;
    for (i64 i = 0; i < N.NM; i++) N.mask[N.masked[i] >> 3] |= (uint8_t)(1 << (N.masked[i] & 7));
    N.score_capacity = tmax;
    N.e = malloc(tmax * 8); N.s = malloc(tmax * 8);
    if (!N.e || !N.s) return 3;
    for (int t = 0; t < N.NT; t++) {
        Tool *T = &N.T[t];
        const i64 *th = (const i64 *)tn_take(&p, 32 * 8);
        T->lo = th[0]; T->S = th[1]; T->n = th[2]; T->nfeat = th[3]; T->npos = th[4]; T->nconst = th[5];
        T->nops = th[6]; T->nopl = th[7]; T->nopg = th[8]; T->nheads = th[9]; T->depth = th[10];
        T->fire_w = th[11]; T->notfire_w = th[12]; T->nrows = th[13];
        i64 nqt = th[14], nkt = th[15], nvt = th[16];
        T->out_w = (const i32 *)tn_take(&p, N.nb * 4);
        T->feat_w = (const i32 *)tn_take(&p, T->nfeat * 4);
        T->feat_code = (const int8_t *)tn_take(&p, T->nfeat);
        T->wide_features = wide_features;
        if (wide_features) T->wide_feat_def = (const i64 *)tn_take(&p, T->nfeat * 8);
        else T->feat_def = (const int8_t *)tn_take(&p, T->nfeat);
        T->rows_id = (const i32 *)tn_take(&p, T->nrows * 4);
        if (wide_features) T->wide_rows = (const i64 *)tn_take(&p, T->nrows * T->nfeat * 8);
        else T->rows = (const int8_t *)tn_take(&p, T->nrows * T->nfeat);
        T->pos_w = (const i32 *)tn_take(&p, T->npos * 4);
        T->pos_kind = (const int8_t *)tn_take(&p, T->npos);
        T->pos_off = (const i32 *)tn_take(&p, T->npos * 4);
        T->const_w = (const i32 *)tn_take(&p, T->nconst * 4);
        T->const_v = (const i64 *)tn_take(&p, T->nconst * 8);
        T->op_w = (const i32 *)tn_take(&p, T->nops * 4);
        T->op_d = (const i32 *)tn_take(&p, T->nops * 4);
        T->lr = (const i32 *)tn_take(&p, T->nopl * 4);
        T->lw = (const i32 *)tn_take(&p, T->nopl * 4);
        T->lc = (const int8_t *)tn_take(&p, T->nopl);
        T->gr = (const i32 *)tn_take(&p, T->nopg * 4);
        T->gw = (const i32 *)tn_take(&p, T->nopg * 4);
        T->gc = (const int8_t *)tn_take(&p, T->nopg);
        const i32 *hh = (const i32 *)tn_take(&p, T->nheads * 6 * 4);
        const i32 *qc = (const i32 *)tn_take(&p, nqt * 4), *qw = (const i32 *)tn_take(&p, nqt * 4);
        const i64 *qa = (const i64 *)tn_take(&p, nqt * 8);
        const i32 *kc = (const i32 *)tn_take(&p, nkt * 4), *kw = (const i32 *)tn_take(&p, nkt * 4);
        const i64 *ka = (const i64 *)tn_take(&p, nkt * 8);
        const i32 *vw = (const i32 *)tn_take(&p, nvt * 4), *ow = (const i32 *)tn_take(&p, nvt * 4);
        T->heads = calloc(T->nheads, sizeof(Head));
        T->vals = calloc(T->n, 8); T->left = calloc(T->nops, 8); T->gate = calloc(T->nops, 8);
        T->lvl_op = calloc(T->depth + 2, 4); T->lvl_l = calloc(T->depth + 2, 4);
        T->lvl_g = calloc(T->depth + 2, 4); T->lvl_h = calloc(T->depth + 2, 4);
        if (!T->heads || !T->vals || !T->left || !T->gate || !T->lvl_op || !T->lvl_l || !T->lvl_g || !T->lvl_h) return 3;
        i64 oq = 0, ok = 0, ov = 0, maxq = 1;
        for (int i = 0; i < T->nheads; i++) {
            Head *H = &T->heads[i];
            H->depth = hh[6 * i]; H->m = hh[6 * i + 1]; H->nq = hh[6 * i + 2];
            H->nqt = hh[6 * i + 3]; H->nkt = hh[6 * i + 4]; H->nv = hh[6 * i + 5];
            H->qc = qc + oq; H->qw = qw + oq; H->qa = qa + oq; oq += H->nqt;
            H->kc = kc + ok; H->kw = kw + ok; H->ka = ka + ok; ok += H->nkt;
            H->v = vw + ov; H->o = ow + ov; ov += H->nv;
            H->K = calloc((size_t)tmax * H->nq, 4);
            H->V = calloc((size_t)tmax * H->nv, 4);
            if (!H->K || !H->V) return 3;
            if (H->nq > maxq) maxq = H->nq;
            if (H->nv > maxq) maxq = H->nv;        // q is reused as the value accumulator
            if (i && H->depth < T->heads[i - 1].depth) return 4;
        }
        T->q = malloc(maxq * 8);
        if (!T->q) return 3;
        // the levels: the ops (and their triples, sorted by row) and the heads are sorted by depth
        for (int d = 0, i = 0, l = 0, g = 0, hi = 0; d <= T->depth + 1; d++) {
            while (i < T->nops && T->op_d[i] < d) i++;
            while (l < T->nopl && T->lr[l] < i) l++;
            while (g < T->nopg && T->gr[g] < i) g++;
            while (hi < T->nheads && T->heads[hi].depth < d) hi++;
            T->lvl_op[d] = i; T->lvl_l[d] = l; T->lvl_g[d] = g; T->lvl_h[d] = hi;
        }
        for (int i = 1; i < T->nops; i++) if (T->op_d[i] < T->op_d[i - 1]) return 4;
        for (int i = 1; i < T->nopl; i++) if (T->lr[i] < T->lr[i - 1]) return 4;
        for (int i = 1; i < T->nopg; i++) if (T->gr[i] < T->gr[i - 1]) return 4;
    }
    N.on = 1;
    N.forced = -1; N.fired = 0;
    N.last_position = -1;
    tn_error = 0;
    return 0;
}

// Independent streams share immutable blob storage but own all mutable arrays.
// Selection is process-local and serialized by the host; not a thread-safe API.
EXPORT void tn_context_select(void *context) {
    tn_active = context ? (TNState *)context : &tn_default;
}

EXPORT void tn_context_live_only(void *context, int on) {
    if (context) ((TNState *)context)->live_only = on;
}
EXPORT void tn_context_destroy(void *context) {
    TNState *state = context;
    if (!state || state == &tn_default) return;
    tn_reuse_forget(state);
    if (tn_active == state) tn_active = &tn_default;
    for (int t = 0; t < state->NT && t < TN_MAXT; t++) {
        Tool *tool = &state->T[t];
        if (tool->heads) for (int h = 0; h < tool->nheads; h++) {
            free(tool->heads[h].K); free(tool->heads[h].V);
            free(tool->heads[h].page_K); free(tool->heads[h].page_V);
        }
        free(tool->heads); free(tool->vals); free(tool->left); free(tool->gate); free(tool->q);
        free(tool->lvl_op); free(tool->lvl_l); free(tool->lvl_g); free(tool->lvl_h);
    }
    free(state->mask); free(state->e); free(state->s); free(state);
}
EXPORT void *tn_context_create(const uint8_t *blob, i64 tmax) {
    TNState *saved = tn_active;
    TNState *state = calloc(1, sizeof(TNState));
    if (!state) return NULL;
    tn_active = state;
    int error = tn_init(blob, tmax);
    tn_active = saved;
    if (error) { tn_context_destroy(state); return NULL; }
    return state;
}

// Opt-in virtual-page storage for offline normalized-artifact evaluation.
// No blob-format change: legacy callers allocate no pages and retain their path.
// Head indices use this C blob's depth-sorted order. The Python bridge maps the
// normalized descriptor's original head index explicitly. All memory is private.
EXPORT int tn_page_reserve(int tool, int head, i64 capacity) {
    if (tool < 0 || tool >= N.NT || head < 0 || head >= N.T[tool].nheads ||
        capacity < 0 || capacity > 32768 || N.reuse || N.last_position >= 0) return 1;
    Head *H = &N.T[tool].heads[head];
    if (H->page_capacity) return 1;
    if (!capacity) return 0;
    i64 *keys = calloc((size_t)capacity * H->nq, sizeof(i64));
    i64 *values = calloc((size_t)capacity * H->nv, sizeof(i64));
    if (!keys || !values) { free(keys); free(values); return 2; }
    i64 need = N.tmax + capacity;
    if (need > N.score_capacity) {
        i64 *exps = malloc((size_t)need * sizeof(i64)), *scores = malloc((size_t)need * sizeof(i64));
        if (!exps || !scores) { free(keys); free(values); free(exps); free(scores); return 2; }
        free(N.e); free(N.s); N.e = exps; N.s = scores; N.score_capacity = need;
    }
    H->page_K = keys; H->page_V = values; H->page_capacity = capacity;
    return 0;
}

// Matches skill_runtime.commit_page: [head,slot,keyOffset,valueOffset,clear].
// All validation precedes mutation. Clear hides stale tail rows without exposing
// skipped/uninitialized slots; projected K/V values remain int64 like native.
EXPORT int tn_page_commit(int tool, const i64 *desc, const i64 *projected, i64 length) {
    if (tool < 0 || tool >= N.NT || !desc || !projected || length < 0) return 1;
    i64 head = desc[0], slot = desc[1], ko = desc[2], vo = desc[3];
    if (head < 0 || head >= N.T[tool].nheads) return 1;
    Head *H = &N.T[tool].heads[head];
    if (slot < 0 || slot >= H->page_capacity || ko < 0 || vo < 0 ||
        length < H->nq || length < H->nv || ko > length-H->nq || vo > length-H->nv ||
        (desc[4] && slot != 0) || (!desc[4] && slot > H->page_count)) return 1;
    memcpy(H->page_K + slot * H->nq, projected + ko, H->nq * sizeof(i64));
    memcpy(H->page_V + slot * H->nv, projected + vo, H->nv * sizeof(i64));
    if (desc[4]) H->page_count = 0;
    if (slot + 1 > H->page_count) H->page_count = slot + 1;
    return 0;
}
EXPORT i64 tn_page_count(int tool, int head) {
    if (tool < 0 || tool >= N.NT || head < 0 || head >= N.T[tool].nheads) return -1;
    return N.T[tool].heads[head].page_count;
}

EXPORT void *tn_reuse_create(void *context, u64 tools, i64 limit) {
    TNState *state = context;
    if (!state || !state->NT || limit <= 0) return NULL;
    TNReuse *c = calloc(1, sizeof(TNReuse));
    if (!c) return NULL;
    c->identity = state->T[0].feat_w;
    c->tmax = state->tmax;
    c->tools = tools;
    c->limit = (size_t)limit;
    return c;
}
EXPORT int tn_reuse_attach(void *context, void *cache) {
    TNState *state = context;
    TNReuse *c = cache;
    if (!state || (c && (c->identity != state->T[0].feat_w || c->tmax != state->tmax))) return 1;
    if (c) for (int t = 0; t < state->NT; t++)
        for (int h = 0; h < state->T[t].nheads; h++)
            if (state->T[t].heads[h].page_capacity) return 1; // reuse keys do not encode provider pages
    tn_reuse_forget(state);
    state->reuse = c;
    return 0;
}
EXPORT void tn_reuse_destroy(void *cache) {
    TNReuse *c = cache;
    if (!c) return;
    for (int i = 0; i < TN_REUSE_SLOTS; i++) free(c->slots[i].data);
    free(c);
}
EXPORT i64 tn_reuse_stat(void *cache, int what) {
    TNReuse *c = cache;
    if (!c) return 0;
    return what == 0 ? c->hits : what == 1 ? c->misses : what == 2 ? c->bypasses :
           what == 3 ? c->bytes : what == 5 ? c->live_hits : c->peak;
}

EXPORT void tn_enable(int on) { N.on = on && N.NT > 0; N.forced = -1; N.fired = 0; }
EXPORT int tn_enabled(void) { return N.on; }
EXPORT i64 tn_forced(void) { return N.on ? N.forced : -1; }   // the token forced after the last fed one, or -1
EXPORT int tn_err(void) { return tn_error; }
EXPORT void tn_reset(void) { N.forced = -1; N.fired = 0; N.last_position = -1; }

static inline int tn_masked(i64 id) { return (N.mask[id >> 3] >> (id & 7)) & 1; }

// the readout's mask on a member score where no tool fires: sat(score - B nb, 32) on reserved / padding tokens
EXPORT i64 tn_mask_score(i64 id, i64 score) {
    if (!N.on || N.fired || !tn_masked(id)) return score;
    return tn_sat32(score - ((i64)N.nb << 24));
}

// tfs/net.py Net.attend for one query at position p over the cached keys 0..p of head H (nv values -> vals[o])
static void tn_attend(Tool *T, Head *H, i64 p) {
    i64 *q = T->q, *vals = T->vals;
    int nq = H->nq, nv = H->nv;
    i64 scale = (i64)1 << (6 + H->m), isq = (i64)1 << (15 - H->m);      // isqrt(2^30 / 4^m)
    for (int c = 0; c < nq; c++) q[c] = 0;
    for (int i = 0; i < H->nqt; i++) q[H->qc[i]] = ADD(q[H->qc[i]], MUL(H->qa[i], vals[H->qw[i]]));
    if (!H->page_capacity) for (int c = 0; c < nq; c++) q[c] = MUL(q[c], scale);
    i64 rows = p + 1 + H->page_count;
    i64 mx = INT64_MIN;
    for (i64 j = 0; j < rows; j++) {
        i64 dot = 0;
        for (int c = 0; c < nq; c++) dot = ADD(dot, MUL(q[c], j <= p ? (i64)H->K[j * nq + c] : H->page_K[(j-p-1) * nq + c]));
        i64 sc = (i64)(((u64)MUL(dot, isq) + ((u64)1 << 20))) >> 21;    // rshr(dot isq, 2 F_H + F_ISQ - F_S)
        if (H->page_capacity) sc = dot; // query/inverse scales cancel exactly in native
        N.s[j] = sc;
        if (sc > mx) mx = sc;
    }
    i64 S = 0;
    for (i64 j = 0; j < rows; j++) { N.e[j] = tn_iexp(SUB(N.s[j], mx)); S += N.e[j]; }
    // Quantized hard-attention heads commonly assign exactly zero probability
    // to almost every position. Accumulate only nonzero rows, reading each V
    // row contiguously. Each component keeps the original increasing-j order
    // and wrapping arithmetic; skipping a zero product is exact, not pruning.
    // Query scores are finished, so the query scratch can hold nv accumulators.
    for (int i = 0; i < nv; i++) q[i] = 0;
    for (i64 j = 0; j < rows; j++) {
#ifdef TN_PROFILE
        tn_times[T - N.T][4]++;
#endif
        // Zero exponent implies exactly zero Q15 probability; no division.
        if (N.e[j]) N.e[j] = ((N.e[j] << 15) + (S >> 1)) / S;
        if (!N.e[j]) continue;
#ifdef TN_PROFILE
        tn_times[T - N.T][5]++;
#endif
        for (int i = 0; i < nv; i++) q[i] = ADD(q[i], MUL(N.e[j], j <= p ? (i64)H->V[j * nv + i] : H->page_V[(j-p-1) * nv + i]));
    }
    for (int i = 0; i < nv; i++) {
        i64 o = tn_sat32(tn_rshr(q[i], 10));                                  // rshr(p v, F_P + F_H - F_X), sat 32
        vals[H->o[i]] = tn_rshr(o, 5);
    }
}

static inline i32 tn_i32(i64 v) {
    if (v > 2147483647LL || v < -2147483648LL) { tn_error = 2; return (i32)tn_sat32(v); }
    return (i32)v;
}

static i64 tn_features(Tool *T, i64 tok) {
    // the token's features: its code bits, the flag columns' defaults or its exception row
    i64 row = -1;
    i64 lo = 0, hi = T->nrows - 1;
    while (lo <= hi) {
        i64 mid = (lo + hi) >> 1;
        if (T->rows_id[mid] == tok) { row = mid; break; }
        if (T->rows_id[mid] < tok) lo = mid + 1; else hi = mid - 1;
    }
    return row;
}
static i64 tn_feature(Tool *T, i64 row, i64 tok, int f) {
    int b = T->feat_code[f];
    if (b >= 0) return 2 * ((tok >> b) & 1) - 1;
    if (T->wide_features) return row >= 0 ? T->wide_rows[row*T->nfeat+f] : T->wide_feat_def[f];
    return row >= 0 ? T->rows[row*T->nfeat+f] : T->feat_def[f];
}
static void tn_step(Tool *T, i64 tok, i64 p) {
    TN_TICK(execute_start);
    i64 *vals = T->vals;
    memset(vals, 0, T->n * 8);
    i64 row = tn_features(T, tok);
    for (int f = 0; f < T->nfeat; f++) {
        vals[T->feat_w[f]] = tn_feature(T, row, tok, f);
    }
    for (int f = 0; f < T->npos; f++) {                                       // tfs/net.py pos_features
        i64 x = p + T->pos_off[f], v;
        if (x < 0) x = 0;
        i64 a = x >> 10, b = (x >> 5) & 31, c = x & 31;
        switch (T->pos_kind[f]) {
            case 0: v = p; break;
            case 1: v = p == 0; break;
            case 2: v = a; break;
            case 3: v = a * a; break;
            case 4: v = b; break;
            case 5: v = b * b; break;
            case 6: v = c; break;
            case 7: v = c * c; break;
            default: v = a * a + b * b + c * c;
        }
        vals[T->pos_w[f]] = v;
    }
    for (int i = 0; i < T->nconst; i++) vals[T->const_w[i]] = T->const_v[i];
    for (int d = 1; d <= T->depth; d++) {
        for (int hi2 = T->lvl_h[d]; hi2 < T->lvl_h[d + 1]; hi2++) {           // the heads of this level
            Head *H = &T->heads[hi2];
            i32 *k = H->K + p * H->nq;
            for (int c = 0; c < H->nq; c++) k[c] = 0;
            for (int i = 0; i < H->nkt; i++) {                                 // (int32: the keys' values are small)
                i64 kv = ADD((i64)k[H->kc[i]], MUL(H->ka[i], vals[H->kw[i]]));
                k[H->kc[i]] = tn_i32(kv);
            }
            for (int i = 0; i < H->nv; i++) H->V[p * H->nv + i] = tn_i32(vals[H->v[i]]);
            tn_attend(T, H, p);
        }
        int o0 = T->lvl_op[d], o1 = T->lvl_op[d + 1];                           // the ReGLUs of this level
        if (o0 == o1) continue;
        for (int i = o0; i < o1; i++) { T->left[i] = 0; T->gate[i] = 0; }
        for (int i = T->lvl_l[d]; i < T->lvl_l[d + 1]; i++)
            T->left[T->lr[i]] = ADD(T->left[T->lr[i]], MUL((i64)T->lc[i], vals[T->lw[i]]));
        for (int i = T->lvl_g[d]; i < T->lvl_g[d + 1]; i++)
            T->gate[T->gr[i]] = ADD(T->gate[T->gr[i]], MUL((i64)T->gc[i], vals[T->gw[i]]));
        for (int i = o0; i < o1; i++) vals[T->op_w[i]] = MUL(T->left[i], T->gate[i] > 0 ? T->gate[i] : 0);
    }
    T->fire = vals[T->fire_w];
    T->notfire = vals[T->notfire_w];
    for (int b = 0; b < N.nb; b++) T->code[b] = vals[T->out_w[b]];
    TN_TIME(T - N.T, 1, execute_start);
}

static void tn_reuse_value(Tool *T, i64 p, uint8_t *v, int restore) {
    // Restore every persistent state change, not just the next forced token.
#define TN_COPY(ptr, size) do { size_t z = (size); if (restore) memcpy((ptr), v, z); else memcpy(v, (ptr), z); v += z; } while (0)
    TN_COPY(T->vals, T->n * 8);
    TN_COPY(&T->fire, 8); TN_COPY(&T->notfire, 8); TN_COPY(T->code, N.nb * 8);
    for (int h = 0; h < T->nheads; h++) {
        Head *H = &T->heads[h];
        TN_COPY(H->K + p * H->nq, H->nq * 4);
        TN_COPY(H->V + p * H->nv, H->nv * 4);
    }
#undef TN_COPY
}
static void tn_step_shared(Tool *T, int t, i64 tok, i64 p) {
    TNReuse *c = N.reuse;
    if (!c || !(c->tools & ((u64)1 << t))) { tn_step(T, tok, p); return; }
    // In a live batch the previous lane often just computed this transition.
    // Compare against its ACTUAL current state, avoiding a snapshot allocation
    // or prefix copy. Its outputs are valid only at its last completed position;
    // reset/detach/destruction invalidate this route. No hash establishes equality.
    TNState *source = c->front[t];
    c->front[t] = tn_active;
    if (source && source != tn_active && source->last_position == p && !source->error && !tn_error) {
        TN_TICK(compare_start);
        Tool *S = &source->T[t];
        i64 a = tn_features(T, tok), b = tn_features(S, source->last_token);
        int equal = 1;
        for (int f = 0; equal && f < T->nfeat; f++)
            equal = tn_feature(T, a, tok, f) == tn_feature(S, b, source->last_token, f);
        for (int h = 0; equal && h < T->nheads; h++) {
            Head *H = &T->heads[h], *J = &S->heads[h];
            equal = !memcmp(H->K, J->K, p * H->nq * 4) && !memcmp(H->V, J->V, p * H->nv * 4);
        }
        TN_TIME(t, 2, compare_start);
        if (equal) {
            TN_TICK(copy_start);
            memcpy(T->vals, S->vals, T->n * 8);
            T->fire = S->fire; T->notfire = S->notfire;
            memcpy(T->code, S->code, N.nb * 8);
            for (int h = 0; h < T->nheads; h++) {
                Head *H = &T->heads[h], *J = &S->heads[h];
                memcpy(H->K + p * H->nq, J->K + p * H->nq, H->nq * 4);
                memcpy(H->V + p * H->nv, J->V + p * H->nv, H->nv * 4);
            }
            TN_TIME(t, 3, copy_start);
            c->hits++; c->live_hits++; return;
        }
    }
    if (N.live_only) { c->misses++; tn_step(T, tok, p); return; }
    size_t row_n = 0;
    for (int h = 0; h < T->nheads; h++) row_n += (T->heads[h].nq + T->heads[h].nv) * 4;
    size_t key_n = (3 + T->nfeat) * 8 + p * row_n;
    size_t value_n = (T->n + 2 + N.nb) * 8 + row_n;
    size_t total = key_n + value_n;
    if (total > c->limit / 2 || tn_error) { c->bypasses++; tn_step(T, tok, p); return; }
    i64 key[3 + T->nfeat];
    key[0] = t; key[1] = p; key[2] = N.tmax;
    i64 features = tn_features(T, tok);
    u64 hash = 14695981039346656037ULL;
    for (int f = 0; f < T->nfeat; f++) key[3 + f] = tn_feature(T, features, tok, f);
    for (int f = 0; f < 3 + T->nfeat; f++) hash = (hash ^ (u64)key[f]) * 1099511628211ULL;
    // Index only the small feature key; compare every previous K/V byte before
    // accepting a hit. No full-prefix hash, allocation or copy on a hit.
    TNEntry *e = &c->slots[hash % TN_REUSE_SLOTS];
    int equal = e->data && e->hash == hash && e->key_n == key_n && !memcmp(e->data, key, sizeof(key));
    const uint8_t *saved = equal ? e->data + sizeof(key) : NULL;
    for (int h = 0; equal && h < T->nheads; h++) {
        Head *H = &T->heads[h];
        size_t nk = p * H->nq * 4, nv = p * H->nv * 4;
        equal = !memcmp(saved, H->K, nk) && !memcmp(saved + nk, H->V, nv);
        saved += nk + nv;
    }
    if (equal) {
        tn_reuse_value(T, p, e->data + key_n, 1);
        c->hits++; return;
    }
    uint8_t *data = malloc(total);
    if (!data) { c->bypasses++; tn_step(T, tok, p); return; }
    size_t live_bytes = sizeof(*c) + c->bytes + total;
    if (live_bytes > c->peak) c->peak = live_bytes;
    memcpy(data, key, sizeof(key));
    uint8_t *v = data + sizeof(key);
    for (int h = 0; h < T->nheads; h++) {
        Head *H = &T->heads[h];
        size_t nk = p * H->nq * 4, nv = p * H->nv * 4;
        memcpy(v, H->K, nk); v += nk;
        memcpy(v, H->V, nv); v += nv;
    }
    c->misses++;
    tn_step(T, tok, p);
    if (tn_error) { free(data); return; }
    tn_reuse_value(T, p, data + key_n, 0);
    c->bytes -= e->key_n + e->value_n;
    free(e->data); memset(e, 0, sizeof(*e));
    for (int j = 0; c->bytes + total > c->limit && j < TN_REUSE_SLOTS; j++) {
        TNEntry *old = &c->slots[j];
        c->bytes -= old->key_n + old->value_n;
        free(old->data); memset(old, 0, sizeof(*old));
    }
    e->hash = hash; e->key_n = key_n; e->value_n = value_n; e->data = data;
    c->bytes += total;
}

// every net at position p on token tok, then the arbiter: 0 on success
EXPORT int tn_feed(i64 tok, i64 p) {
    if (!N.on) return 0;
    if (p < 0 || p >= N.tmax || tok < 0 || tok >= N.V) return 1;
    i64 before = 0, code[TN_MAXNB];
    for (int b = 0; b < N.nb; b++) code[b] = 0;
    N.fired = 0;
    for (int t = 0; t < N.NT; t++) {
        Tool *T = &N.T[t];
        TN_TICK(total_start);
        tn_step_shared(T, t, tok, p);
        TN_TIME(t, 0, total_start);
        i64 g = 1 - before > 0 ? 1 - before : 0;                              // tfs/tools.py Toolset.arbitrate
        for (int b = 0; b < N.nb; b++) code[b] += T->code[b] * g;
        N.fired += T->fire * g;
        before += T->fire;
    }
    N.forced = -1;
    if (N.fired) {
        i64 id = 0;
        for (int b = 0; b < N.nb; b++) if (code[b] > 0) id |= (i64)1 << b;    // tfs/net.py decode_code
        N.forced = id;
    }
    N.last_position = p; N.last_token = tok;
    return 0;
}

// Full normalized graph readout is independent of the <=32 token-code channels.
// Validate every wire before copying anything; this does not advance state.
EXPORT int tn_read_outputs(int tool, const i64 *wires, i64 count, i64 *output) {
    if (tool < 0 || tool >= N.NT || count < 0 || !wires || !output) return 1;
    Tool *T = &N.T[tool];
    for (i64 i = 0; i < count; i++) if (wires[i] < 0 || wires[i] >= T->n) return 1;
    for (i64 i = 0; i < count; i++) output[i] = T->vals[wires[i]];
    return 0;
}

// for the checks: tool t's last outputs (what 0: fire, 1: notfire, 2 + b: code bit b), the tool count
EXPORT i64 tn_out(int t, int what) {
    if (t < 0 || t >= N.NT) return 0;
    return what == 0 ? N.T[t].fire : what == 1 ? N.T[t].notfire : N.T[t].code[what - 2];
}
EXPORT i64 tn_count(void) { return N.NT; }
EXPORT i64 tn_nb(void) { return N.nb; }
EXPORT i64 tn_wire(int t, i64 w) { return (t < 0 || t >= N.NT || w < 0 || w >= N.T[t].n) ? 0 : N.T[t].vals[w]; }
EXPORT i64 tn_wires(int t) { return (t < 0 || t >= N.NT) ? 0 : N.T[t].n; }
