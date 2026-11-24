/* The ReGLU executor with addressed memory (docs/reglu_incircuit_learn.md, "Addressed memory"): one program, the same
 * every tick, over a register file and a flat int64 memory of regions.
 *
 * A tick: (1) every input port is filled: a register, or `len` cells of its region at the offset in its address
 * register (the previous tick computed it), or zeros when its zero-page register is 1, or the port's benign values
 * when its unit is disabled; reads see the memory as it was at the start of the tick. (2) The program runs (checked
 * int64, as reglu_cpu.c); with skip = 1 a disabled unit's gates are not evaluated and the wires it exports are 0.
 * (3) Every write port whose enable output is 1 writes its block at the offset in its write-address register, after
 * every read; (4) the next registers are the program's register outputs, and dom gains this tick's faults.
 *
 * Faults (counted into dom, never a wrap): a read or write outside its region (the read gets the benign values, the
 * write is dropped); a write into a protected range (dropped); a written cell outside the region's range (the block is
 * dropped); two writes overlapping in one region in one tick (the later one is dropped); a read cell outside the
 * port's domain (the port gets the benign values). A register outside its domain at the start of a tick, an int64
 * overflow in a gate or a non-bit write enable is an error: the tick stops and returns a code.
 *
 * Threads (nthreads > 1): every gate is still computed exactly once with the same checked arithmetic. The program is
 * cut into segments (the skippable units' op ranges and the ranges between them, in program order); within a segment
 * the ops are grouped by dependency level (computed at load), and a level of at least min_width ops is split across
 * the threads, a narrower one runs on the calling thread. A gate's value does not depend on the order, so the state is
 * the single-threaded one. The reported overflow is the single-threaded one too: the first overflowing op in program
 * order. Once a level overflows, the rest of the segment evaluates only ops before the smallest overflowing index found
 * so far (they cannot depend on it), and the smallest index wins; its code and index are reported. Reads, writes,
 * faults and dom are handled by the calling thread, as before.
 */
#include <mach/mach_time.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { IP_FA, IP_FB, IP_KIND, IP_REG, IP_REGION, IP_ADDR, IP_ZP, IP_UNIT, IP_BENIGN, IP_LO, IP_HI, IP_N };
enum { OP_YA, OP_YB, OP_KIND, OP_REG, OP_REGION, OP_WADDR, OP_WEN, OP_N };
enum { RG_OFF, RG_SIZE, RG_LO, RG_HI, RG_N };
enum { UN_OA, UN_OB, UN_EN, UN_XA, UN_XB, UN_N };
enum { F_READ_OOB, F_WRITE_OOB, F_PROTECTED, F_RANGE, F_OVERLAP, F_DOMAIN, F_N };

#define MAXT 16

typedef struct ctx ctx_t;

typedef struct {
    ctx_t *c;
    int64_t t;
} worker_t;

struct ctx {
    int64_t nw, nf, no, ny, nregs, npi, npo, nr, nprot, nu, dom, nthreads, min_width, min_chunk;
    const int64_t *initial, *fw, *ow, *lp, *li, *lc, *gp, *gi, *gc, *yw;
    const int64_t *reg_lo, *reg_hi, *reg_chk, *pi, *po, *rg, *prot, *un, *exports, *benign;
    int64_t *v, *next, *acc;
    int64_t err_op;                          /* the op of the last tick's overflow (-1: none) */
    uint64_t t_tick, t_eval, t_par, n_par, n_ser;   /* cumulative: ticks, the program, wide levels (mach ticks) */
    /* the level schedule (nthreads > 1): segments, their levels, the ops in level order */
    int64_t nseg, *seg_a, *seg_b, *seg_l0, *seg_l1;
    int64_t nlev, *lev_a, *lev_b;
    int64_t *perm;
    /* the gates packed in that order (wire indices as int32): each thread streams its slice */
    int64_t *plp, *pgp, *plc, *pgc;
    int32_t *pli, *pgi, *pow;
    int64_t *own_fw, *own_yw, *own_ex;      /* the ports' wires, renumbered (the threaded context's own) */
    /* the pool */
    pthread_t th[MAXT];
    worker_t wk[MAXT];
    _Atomic int64_t ticket;                  /* (generation << 16) | (chunks << 8) | the next chunk to take */
    _Atomic int64_t done, best, sleepers;    /* chunks finished; the smallest overflow (op * 4 + code) */
    pthread_mutex_t mu;
    pthread_cond_t cv;
    _Atomic int64_t stop;
    int64_t job_a, job_b, job_cs, job_nc, job_limit, started;
};

static inline int eval_op(ctx_t *c, int64_t op) {
    int64_t *v = c->v;
    int64_t l = 0, g = 0, term;
    for (int64_t j = c->lp[op]; j < c->lp[op + 1]; ++j)
        if (__builtin_mul_overflow(c->lc[j], v[c->li[j]], &term) || __builtin_add_overflow(l, term, &l)) return 1;
    for (int64_t j = c->gp[op]; j < c->gp[op + 1]; ++j)
        if (__builtin_mul_overflow(c->gc[j], v[c->gi[j]], &term) || __builtin_add_overflow(g, term, &g)) return 2;
    if (g < 0) g = 0;
    if (__builtin_mul_overflow(l, g, &v[c->ow[op]])) return 3;
    return 0;
}

static int eval_ops(ctx_t *c, int64_t o0, int64_t o1) {
    for (int64_t op = o0; op < o1; ++op) {
        int rc = eval_op(c, op);
        if (rc) { c->err_op = op; return rc; }
    }
    return 0;
}

/* the op at position k of the level order, from the packed arrays (the same arithmetic as eval_op) */
static inline int eval_packed(ctx_t *c, int64_t k) {
    int64_t *v = c->v;
    int64_t l = 0, g = 0, term;
    for (int64_t j = c->plp[k]; j < c->plp[k + 1]; ++j)
        if (__builtin_mul_overflow(c->plc[j], v[c->pli[j]], &term) || __builtin_add_overflow(l, term, &l)) return 1;
    for (int64_t j = c->pgp[k]; j < c->pgp[k + 1]; ++j)
        if (__builtin_mul_overflow(c->pgc[j], v[c->pgi[j]], &term) || __builtin_add_overflow(g, term, &g)) return 2;
    if (g < 0) g = 0;
    if (__builtin_mul_overflow(l, g, &v[c->pow[k]])) return 3;
    return 0;
}

/* the ops perm[a..b) with index < limit; the smallest overflowing op (and its code) into *op, *code */
static void eval_chunk(ctx_t *c, int64_t a, int64_t b, int64_t limit, int64_t *op, int64_t *code) {
    if (limit == INT64_MAX && *op == INT64_MAX) {          /* (no overflow yet: every op, until one overflows) */
        for (int64_t k = a; k < b; ++k) {
            int rc = eval_packed(c, k);
            if (rc) { *op = c->perm[k]; *code = rc; a = k + 1; goto rest; }
        }
        return;
    }
rest:
    for (int64_t k = a; k < b; ++k) {
        int64_t o = c->perm[k];
        if (o >= limit || o >= *op) continue;
        int rc = eval_packed(c, k);
        if (rc) { *op = o; *code = rc; }
    }
}

/* take and evaluate chunks of the current level until none is left (any thread, any number of chunks: the result is
   the same, every op evaluated once, the smallest overflowing op kept) */
static void take_chunks(ctx_t *c, int64_t gen) {
    for (;;) {
        /* (the chunk count is in the ticket: the job fields change only while the ticket is exhausted) */
        int64_t t = atomic_load_explicit(&c->ticket, memory_order_acquire);
        if ((t >> 16) != gen || (t & 0xff) >= ((t >> 8) & 0xff)) return;
        if (!atomic_compare_exchange_weak_explicit(&c->ticket, &t, t + 1, memory_order_acq_rel, memory_order_acquire))
            continue;
        int64_t i = t & 0xff, a = c->job_a + i * c->job_cs, b = a + c->job_cs;
        if (b > c->job_b) b = c->job_b;
        int64_t op = INT64_MAX, code = 0;
        eval_chunk(c, a, b, c->job_limit, &op, &code);
        if (code) {
            int64_t enc = op * 4 + code, cur = atomic_load_explicit(&c->best, memory_order_relaxed);
            while (enc < cur && !atomic_compare_exchange_weak_explicit(&c->best, &cur, enc, memory_order_acq_rel,
                                                                       memory_order_relaxed)) {}
        }
        atomic_fetch_add_explicit(&c->done, 1, memory_order_acq_rel);
    }
}

/* a worker: spin for the next level (up to ~2 ms since its last work: the narrow stretches between wide levels are
   short), then sleep until one is published */
static void *worker(void *arg) {
    worker_t *w = arg;
    ctx_t *c = w->c;
    int64_t seen = 0;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    uint64_t patience = 2000000ull * tb.denom / tb.numer;
    for (;;) {
        int64_t g;
        int spins = 0;
        uint64_t t0 = mach_absolute_time();
        while ((g = atomic_load(&c->ticket) >> 16) == seen && !c->stop) {
            /* wait for a store to the ticket in a low-power state (WFE on the exclusive monitor) */
            if (((uint64_t)__builtin_arm_ldaex((int64_t *)&c->ticket) >> 16) == (uint64_t)seen) __builtin_arm_wfe();
            else __builtin_arm_clrex();
            if ((++spins & 63) || mach_absolute_time() - t0 < patience) continue;
            pthread_mutex_lock(&c->mu);
            atomic_fetch_add(&c->sleepers, 1);
            while ((g = atomic_load(&c->ticket) >> 16) == seen && !c->stop) pthread_cond_wait(&c->cv, &c->mu);
            atomic_fetch_sub(&c->sleepers, 1);
            pthread_mutex_unlock(&c->mu);
            spins = 0;
        }
        if (c->stop) return NULL;
        seen = g;
        take_chunks(c, g);
    }
}

/* one level across the threads, in chunks taken dynamically; the smallest overflowing op index wins */
static void par_level(ctx_t *c, int64_t a, int64_t b, int64_t limit, int64_t *op, int64_t *code) {
    int64_t n = b - a, cs = n / (4 * c->nthreads);         /* (at most 8 T chunks: < 256) */
    if (cs < c->min_chunk) cs = c->min_chunk;
    c->job_a = a; c->job_b = b; c->job_cs = cs; c->job_nc = (n + cs - 1) / cs;
    c->job_limit = limit < *op ? limit : *op;
    atomic_store(&c->done, 0);
    atomic_store(&c->best, INT64_MAX);
    int64_t gen = ((atomic_load(&c->ticket) >> 16) + 1) & 0x3fffffffffff;    /* (wraps; workers only compare) */
    atomic_store(&c->ticket, (gen << 16) | (c->job_nc << 8));
    if (atomic_load(&c->sleepers)) {
        pthread_mutex_lock(&c->mu);
        pthread_cond_broadcast(&c->cv);
        pthread_mutex_unlock(&c->mu);
    }
    take_chunks(c, gen);
    while (atomic_load_explicit(&c->done, memory_order_acquire) < c->job_nc) {}
    int64_t best = atomic_load(&c->best);
    if (best != INT64_MAX && best / 4 < *op) { *op = best / 4; *code = best % 4; }
}

/* the ops [a, b) in level order (threads on wide levels); the first overflow in program order, as eval_ops */
static int eval_levels(ctx_t *c, int64_t s) {
    int64_t op = INT64_MAX, code = 0;
    for (int64_t l = c->seg_l0[s]; l < c->seg_l1[s]; ++l) {
        int64_t a = c->lev_a[l], b = c->lev_b[l];
        if (b - a >= c->min_width) {
            uint64_t t0 = mach_absolute_time();
            par_level(c, a, b, op, &op, &code);
            c->t_par += mach_absolute_time() - t0;
            c->n_par++;
        } else {
            eval_chunk(c, a, b, op, &op, &code);
            c->n_ser++;
        }
    }
    if (code) { c->err_op = op; return (int)code; }
    return 0;
}

static int64_t seg_of(ctx_t *c, int64_t a) {
    for (int64_t s = 0; s < c->nseg; ++s)
        if (c->seg_a[s] == a) return s;
    return -1;
}

static int run_range(ctx_t *c, int64_t a, int64_t b) {
    if (a >= b) return 0;
    uint64_t t0 = mach_absolute_time();
    int rc = c->nthreads == 1 ? eval_ops(c, a, b) : eval_levels(c, seg_of(c, a));
    c->t_eval += mach_absolute_time() - t0;
    return rc;
}

/* the cumulative timers (ns): the ticks, the program's evaluation, the wide levels; and the levels run wide, narrow */
void reglu_mem_stats(void *p, int64_t *out) {
    ctx_t *c = p;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    out[0] = (int64_t)(c->t_tick * tb.numer / tb.denom);
    out[1] = (int64_t)(c->t_eval * tb.numer / tb.denom);
    out[2] = (int64_t)(c->t_par * tb.numer / tb.denom);
    out[3] = (int64_t)c->n_par;
    out[4] = (int64_t)c->n_ser;
}

/* levels: an op's level is 1 + the largest level of the ops it reads (inputs and constants: 0); the segments are the
   units' op ranges and the ranges between them; each segment's ops sorted by level (stable: program order inside) */
static int build_schedule(ctx_t *c) {
    int64_t no = c->no, nu = c->nu;
    int32_t *lw = calloc((size_t)c->nw, sizeof(int32_t));
    int32_t *lv = malloc((size_t)(no ? no : 1) * sizeof(int32_t));
    c->seg_a = malloc((size_t)(2 * nu + 2) * sizeof(int64_t));
    c->seg_b = malloc((size_t)(2 * nu + 2) * sizeof(int64_t));
    c->seg_l0 = malloc((size_t)(2 * nu + 2) * sizeof(int64_t));
    c->seg_l1 = malloc((size_t)(2 * nu + 2) * sizeof(int64_t));
    c->perm = malloc((size_t)(no ? no : 1) * sizeof(int64_t));
    if (!lw || !lv || !c->seg_a || !c->seg_b || !c->seg_l0 || !c->seg_l1 || !c->perm) { free(lw); free(lv); return 1; }
    for (int64_t op = 0; op < no; ++op) {
        int32_t m = 0;
        for (int64_t j = c->lp[op]; j < c->lp[op + 1]; ++j) if (lw[c->li[j]] > m) m = lw[c->li[j]];
        for (int64_t j = c->gp[op]; j < c->gp[op + 1]; ++j) if (lw[c->gi[j]] > m) m = lw[c->gi[j]];
        lv[op] = m + 1;
        lw[c->ow[op]] = m + 1;
    }
    free(lw);
    int64_t at = 0, ns = 0;
    for (int64_t u = 0; u <= nu; ++u) {
        int64_t oa = u < nu ? c->un[u * UN_N + UN_OA] : no;
        if (oa > at) { c->seg_a[ns] = at; c->seg_b[ns] = oa; ns++; }
        if (u == nu) break;
        c->seg_a[ns] = c->un[u * UN_N + UN_OA]; c->seg_b[ns] = c->un[u * UN_N + UN_OB]; ns++;
        at = c->un[u * UN_N + UN_OB];
    }
    c->nseg = ns;
    int64_t cap = 1024, nl = 0;
    c->lev_a = malloc((size_t)cap * sizeof(int64_t));
    c->lev_b = malloc((size_t)cap * sizeof(int64_t));
    for (int64_t s = 0; s < ns; ++s) {
        int64_t a = c->seg_a[s], b = c->seg_b[s];
        int32_t lo = INT32_MAX, hi = 0;
        for (int64_t op = a; op < b; ++op) { if (lv[op] < lo) lo = lv[op]; if (lv[op] > hi) hi = lv[op]; }
        int64_t nb = hi - lo + 2;
        int64_t *cnt = calloc((size_t)nb, sizeof(int64_t));
        for (int64_t op = a; op < b; ++op) cnt[lv[op] - lo + 1]++;
        for (int64_t k = 1; k < nb; ++k) cnt[k] += cnt[k - 1];
        c->seg_l0[s] = nl;
        for (int64_t k = 0; k + 1 < nb; ++k) {
            if (cnt[k + 1] == cnt[k]) continue;
            if (nl == cap) {
                cap *= 2;
                c->lev_a = realloc(c->lev_a, (size_t)cap * sizeof(int64_t));
                c->lev_b = realloc(c->lev_b, (size_t)cap * sizeof(int64_t));
            }
            c->lev_a[nl] = a + cnt[k]; c->lev_b[nl] = a + cnt[k + 1]; nl++;
        }
        c->seg_l1[s] = nl;
        int64_t *pos = calloc((size_t)nb, sizeof(int64_t));
        memcpy(pos, cnt, (size_t)nb * sizeof(int64_t));
        for (int64_t op = a; op < b; ++op) c->perm[a + pos[lv[op] - lo]++] = op;
        free(pos); free(cnt);
    }
    c->nlev = nl;
    free(lv);
    if (c->nw > INT32_MAX) return 1;
    /* the wires renumbered: the ones no op writes (inputs, constants) first, then the ops' outputs in level order, so a
       level's outputs are contiguous (each thread writes its own lines). Only this context's view changes. */
    int32_t *wmap = malloc((size_t)c->nw * sizeof(int32_t));
    if (!wmap) return 1;
    for (int64_t w = 0; w < c->nw; ++w) wmap[w] = -1;
    int64_t nin = 0;
    for (int64_t k = 0; k < no; ++k) wmap[c->ow[c->perm[k]]] = -2;
    for (int64_t w = 0; w < c->nw; ++w) if (wmap[w] == -1) wmap[w] = (int32_t)nin++;
    for (int64_t k = 0, at = nin; k < no; ++k) {
        int64_t w = c->ow[c->perm[k]];
        if (wmap[w] == -2) wmap[w] = (int32_t)at++;
    }
    for (int64_t w = 0; w < c->nw; ++w) c->v[wmap[w]] = c->initial[w];
    int64_t nex = 0;
    for (int64_t u = 0; u < nu; ++u) if (c->un[u * UN_N + UN_XB] > nex) nex = c->un[u * UN_N + UN_XB];
    c->own_fw = malloc((size_t)(c->nf ? c->nf : 1) * sizeof(int64_t));
    c->own_yw = malloc((size_t)(c->ny ? c->ny : 1) * sizeof(int64_t));
    c->own_ex = malloc((size_t)(nex ? nex : 1) * sizeof(int64_t));
    if (!c->own_fw || !c->own_yw || !c->own_ex) { free(wmap); return 1; }
    for (int64_t j = 0; j < c->nf; ++j) c->own_fw[j] = wmap[c->fw[j]];
    for (int64_t j = 0; j < c->ny; ++j) c->own_yw[j] = wmap[c->yw[j]];
    for (int64_t j = 0; j < nex; ++j) c->own_ex[j] = wmap[c->exports[j]];
    c->fw = c->own_fw; c->yw = c->own_yw; c->exports = c->own_ex;
    int64_t nl_ = c->lp[no] - c->lp[0], ng = c->gp[no] - c->gp[0];
    c->plp = malloc((size_t)(no + 1) * sizeof(int64_t));
    c->pgp = malloc((size_t)(no + 1) * sizeof(int64_t));
    c->plc = malloc((size_t)(nl_ ? nl_ : 1) * sizeof(int64_t));
    c->pgc = malloc((size_t)(ng ? ng : 1) * sizeof(int64_t));
    c->pli = malloc((size_t)(nl_ ? nl_ : 1) * sizeof(int32_t));
    c->pgi = malloc((size_t)(ng ? ng : 1) * sizeof(int32_t));
    c->pow = malloc((size_t)(no ? no : 1) * sizeof(int32_t));
    if (!c->plp || !c->pgp || !c->plc || !c->pgc || !c->pli || !c->pgi || !c->pow) return 1;
    c->plp[0] = c->pgp[0] = 0;
    for (int64_t k = 0; k < no; ++k) {
        int64_t o = c->perm[k], x = c->plp[k], y = c->pgp[k];
        for (int64_t j = c->lp[o]; j < c->lp[o + 1]; ++j, ++x) { c->pli[x] = wmap[c->li[j]]; c->plc[x] = c->lc[j]; }
        for (int64_t j = c->gp[o]; j < c->gp[o + 1]; ++j, ++y) { c->pgi[y] = wmap[c->gi[j]]; c->pgc[y] = c->gc[j]; }
        c->plp[k + 1] = x; c->pgp[k + 1] = y;
        c->pow[k] = wmap[c->ow[o]];
    }
    free(wmap);
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv, NULL);
    for (int64_t t = 1; t < c->nthreads; ++t) {
        c->wk[t].c = c; c->wk[t].t = t;
        if (pthread_create(&c->th[t], NULL, worker, &c->wk[t])) { c->nthreads = t; break; }
        c->started = t;
    }
    return 0;
}

/* the schedule's levels: (segment start, segment end, level count, ops in levels of at least min_width) per segment,
   and every level's width, for the profile */
int64_t reglu_mem_levels(void *p, int64_t *seg, int64_t *width, int64_t cap) {
    ctx_t *c = p;
    if (c->nthreads == 1) return -1;
    for (int64_t s = 0; s < c->nseg; ++s) {
        int64_t wide = 0;
        for (int64_t l = c->seg_l0[s]; l < c->seg_l1[s]; ++l)
            if (c->lev_b[l] - c->lev_a[l] >= c->min_width) wide += c->lev_b[l] - c->lev_a[l];
        seg[4 * s] = c->seg_a[s]; seg[4 * s + 1] = c->seg_b[s];
        seg[4 * s + 2] = c->seg_l1[s] - c->seg_l0[s]; seg[4 * s + 3] = wide;
    }
    for (int64_t l = 0; l < c->nlev && l < cap; ++l) width[l] = c->lev_b[l] - c->lev_a[l];
    return c->nseg * 1000000 + c->nlev;
}

int64_t reglu_mem_err_op(void *p) {
    return ((ctx_t *)p)->err_op;
}

void reglu_mem_free(void *p);

void *reglu_mem_new(int64_t *dims, const int64_t **arr) {
    ctx_t *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->nw = dims[0]; c->nf = dims[1]; c->no = dims[2]; c->ny = dims[3]; c->nregs = dims[4]; c->npi = dims[5];
    c->npo = dims[6]; c->nr = dims[7]; c->nprot = dims[8]; c->nu = dims[9]; c->dom = dims[10];
    c->initial = arr[0]; c->fw = arr[1]; c->ow = arr[2]; c->lp = arr[3]; c->li = arr[4]; c->lc = arr[5];
    c->gp = arr[6]; c->gi = arr[7]; c->gc = arr[8]; c->yw = arr[9]; c->reg_lo = arr[10]; c->reg_hi = arr[11];
    c->reg_chk = arr[12]; c->pi = arr[13]; c->po = arr[14]; c->rg = arr[15]; c->prot = arr[16]; c->un = arr[17];
    c->exports = arr[18]; c->benign = arr[19];
    c->nthreads = dims[11] < 1 ? 1 : dims[11] > MAXT ? MAXT : dims[11];
    c->min_width = dims[12] < 1 ? 1 : dims[12];
    c->min_chunk = dims[13] < 1 ? 1 : dims[13];
    c->err_op = -1;
    c->v = malloc((size_t)c->nw * sizeof(int64_t));
    c->next = malloc((size_t)(c->nregs + 1) * sizeof(int64_t));
    c->acc = malloc((size_t)(3 * c->npo + 3) * sizeof(int64_t));
    if (!c->v || !c->next || !c->acc) { free(c->v); free(c->next); free(c->acc); free(c); return NULL; }
    memcpy(c->v, c->initial, (size_t)c->nw * sizeof(int64_t));
    if (c->nthreads > 1 && build_schedule(c)) { reglu_mem_free(c); return NULL; }
    return c;
}

static int unit_on(ctx_t *c, const int64_t *regs, int64_t u) {
    return u < 0 || regs[c->un[u * UN_N + UN_EN]] != 0;
}

/* one tick; faults[F_N] receives this tick's fault counts. Returns 0, or an error code. */
static int tick(ctx_t *c, int64_t *regs, int64_t *mem, int64_t skip, int64_t *faults);

int reglu_mem_tick(void *p, int64_t *regs, int64_t *mem, int64_t skip, int64_t *faults) {
    ctx_t *c = p;
    uint64_t t0 = mach_absolute_time();
    int rc = tick(c, regs, mem, skip, faults);
    c->t_tick += mach_absolute_time() - t0;
    return rc;
}

static int tick(ctx_t *c, int64_t *regs, int64_t *mem, int64_t skip, int64_t *faults) {
    int64_t *v = c->v;
    for (int64_t k = 0; k < F_N; ++k) faults[k] = 0;
    for (int64_t r = 0; r < c->nregs; ++r)
        if (c->reg_chk[r] && (regs[r] < c->reg_lo[r] || regs[r] > c->reg_hi[r])) return 10;
    /* (1) the input ports */
    for (int64_t k = 0; k < c->npi; ++k) {
        const int64_t *q = c->pi + k * IP_N;
        int64_t n = q[IP_FB] - q[IP_FA];
        const int64_t *fw = c->fw + q[IP_FA];
        if (q[IP_KIND] == 0) { for (int64_t j = 0; j < n; ++j) v[fw[j]] = regs[q[IP_REG] + j]; continue; }
        const int64_t *ben = c->benign + q[IP_BENIGN];
        const int64_t *src = ben;
        if (unit_on(c, regs, q[IP_UNIT])) {
            if (q[IP_ZP] >= 0 && regs[q[IP_ZP]]) {
                for (int64_t j = 0; j < n; ++j) v[fw[j]] = 0;
                continue;
            }
            const int64_t *rg = c->rg + q[IP_REGION] * RG_N;
            int64_t off = regs[q[IP_ADDR]];
            if (off < 0 || off > rg[RG_SIZE] - n) faults[F_READ_OOB]++;
            else {
                src = mem + rg[RG_OFF] + off;
                for (int64_t j = 0; j < n; ++j)
                    if (src[j] < q[IP_LO] || src[j] > q[IP_HI]) { faults[F_DOMAIN]++; src = ben; break; }
            }
        }
        for (int64_t j = 0; j < n; ++j) v[fw[j]] = src[j];
    }
    /* (2) the program, unit ranges skipped when asked and disabled */
    int64_t at = 0;
    c->err_op = -1;
    for (int64_t u = 0; u <= c->nu; ++u) {
        int64_t oa = u < c->nu ? c->un[u * UN_N + UN_OA] : c->no;
        int rc = run_range(c, at, oa);
        if (rc) return rc;
        if (u == c->nu) break;
        const int64_t *q = c->un + u * UN_N;
        if (skip && !regs[q[UN_EN]]) {
            for (int64_t j = q[UN_XA]; j < q[UN_XB]; ++j) v[c->exports[j]] = 0;
        } else if ((rc = run_range(c, q[UN_OA], q[UN_OB]))) return rc;
        at = q[UN_OB];
    }
    /* (3) the writes, after every read */
    int64_t nacc = 0;
    for (int64_t k = 0; k < c->npo; ++k) {
        const int64_t *q = c->po + k * OP_N;
        if (q[OP_KIND] != 1) continue;
        int64_t en = v[c->yw[q[OP_WEN]]];
        if (en != 0 && en != 1) return 11;
        if (!en) continue;
        int64_t n = q[OP_YB] - q[OP_YA];
        const int64_t *rg = c->rg + q[OP_REGION] * RG_N;
        int64_t off = regs[q[OP_WADDR]];
        if (off < 0 || off > rg[RG_SIZE] - n) { faults[F_WRITE_OOB]++; continue; }
        int bad = 0;
        for (int64_t j = 0; j < c->nprot && !bad; ++j) {
            const int64_t *pr = c->prot + 3 * j;
            if (pr[0] == q[OP_REGION] && off < pr[2] && off + n > pr[1]) bad = 1;
        }
        if (bad) { faults[F_PROTECTED]++; continue; }
        const int64_t *y = c->yw + q[OP_YA];
        for (int64_t j = 0; j < n && !bad; ++j)
            if (v[y[j]] < rg[RG_LO] || v[y[j]] > rg[RG_HI]) bad = 1;
        if (bad) { faults[F_RANGE]++; continue; }
        for (int64_t j = 0; j < nacc && !bad; ++j)
            if (c->acc[3 * j] == q[OP_REGION] && off < c->acc[3 * j + 2] && off + n > c->acc[3 * j + 1]) bad = 1;
        if (bad) { faults[F_OVERLAP]++; continue; }
        c->acc[3 * nacc] = q[OP_REGION]; c->acc[3 * nacc + 1] = off; c->acc[3 * nacc + 2] = off + n; nacc++;
        int64_t *dst = mem + rg[RG_OFF] + off;
        for (int64_t j = 0; j < n; ++j) dst[j] = v[y[j]];
    }
    /* (4) the next registers; dom gains the faults */
    memcpy(c->next, regs, (size_t)c->nregs * sizeof(int64_t));
    for (int64_t k = 0; k < c->npo; ++k) {
        const int64_t *q = c->po + k * OP_N;
        if (q[OP_KIND] == 0)
            for (int64_t j = 0; j < q[OP_YB] - q[OP_YA]; ++j) c->next[q[OP_REG] + j] = v[c->yw[q[OP_YA] + j]];
    }
    int64_t total = 0;
    for (int64_t k = 0; k < F_N; ++k) total += faults[k];
    if (__builtin_add_overflow(c->next[c->dom], total, &c->next[c->dom])) return 12;
    memcpy(regs, c->next, (size_t)c->nregs * sizeof(int64_t));
    return 0;
}

void reglu_mem_free(void *p) {
    ctx_t *c = p;
    if (!c) return;
    if (c->started) {
        pthread_mutex_lock(&c->mu);
        c->stop = 1;
        atomic_fetch_add(&c->ticket, (int64_t)1 << 16);   /* (wakes the waiters) */
        pthread_cond_broadcast(&c->cv);
        pthread_mutex_unlock(&c->mu);
        for (int64_t t = 1; t <= c->started; ++t) pthread_join(c->th[t], NULL);
    }
    free(c->seg_a); free(c->seg_b); free(c->seg_l0); free(c->seg_l1); free(c->lev_a); free(c->lev_b); free(c->perm);
    free(c->plp); free(c->pgp); free(c->plc); free(c->pgc); free(c->pli); free(c->pgi); free(c->pow);
    free(c->own_fw); free(c->own_yw); free(c->own_ex);
    free(c->v); free(c->next); free(c->acc); free(c);
}

/* the program's outputs of the last tick (observers included), by yw position */
void reglu_mem_outputs(void *p, int64_t *out) {
    ctx_t *c = p;
    for (int64_t j = 0; j < c->ny; ++j) out[j] = c->v[c->yw[j]];
}
