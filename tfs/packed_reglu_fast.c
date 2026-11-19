/* An incremental CPU executor for the packed recurrent ReGLU network, exact against packed_reglu.c's.
 *
 * (inc_*): the wires persist between calls. A call writes the inputs that changed and recomputes only
 * the gates downstream of a changed wire, in gate order (a gate reads only wires below its output, and outputs are
 * increasing, so a forward scan over a bitmap of dirty gates visits every gate after the gates it reads). A gate whose
 * inputs are unchanged keeps its value, which is the value the full executor would compute again. The first call, and
 * the first call after an error, evaluate every gate.
 *
 * Results, overflow checks and error codes (1 left sum, 2 gate sum, 3 product) are packed_reglu.c's: the first
 * gate that overflows is the same, since a gate that isn't recomputed didn't overflow on the same inputs before.
 *
 * Optional counters (inc_counters, for space/reglu_live): with a group id per gate, each call also counts per group
 * the gates evaluated, the gates whose value changed and the gates whose value is nonzero after the call. They only
 * read what the call computes; without them (the default) the executor is unchanged.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int affine(const uint32_t *idx, const uint8_t *sign, uint32_t start, uint32_t stop, const int64_t *v,
                  int64_t *result) {
    int64_t sum = 0, term;
    for (uint32_t j = start; j < stop; ++j) {
        term = v[idx[j]];
        if ((sign[j >> 3] >> (j & 7)) & 1) {
            if (__builtin_sub_overflow((int64_t)0, term, &term)) return 1;
        }
        if (__builtin_add_overflow(sum, term, &sum)) return 1;
    }
    *result = sum;
    return 0;
}

static int gate(const uint32_t *lp, const uint32_t *li, const uint8_t *ls, const uint32_t *gp, const uint32_t *gi,
                const uint8_t *gs, int64_t i, const int64_t *v, int64_t *out) {
    int64_t l, g;
    if (affine(li, ls, lp[i], lp[i + 1], v, &l)) return 1;
    if (affine(gi, gs, gp[i], gp[i + 1], v, &g)) return 2;
    if (g < 0) g = 0;
    if (__builtin_mul_overflow(l, g, out)) return 3;
    return 0;
}

/* ---- incremental */

typedef struct {
    int64_t nw, nf, no, nc;
    const uint32_t *ci, *fw, *ow, *lp, *li, *gp, *gi;
    const int64_t *cv;
    const uint8_t *ls, *gs;
    int64_t *v;
    uint32_t *cp, *cg;  /* consumers: the gates that read wire w are cg[cp[w] .. cp[w + 1]) */
    uint64_t *dirty;    /* one bit per gate */
    int64_t words, lo;  /* bitmap words; the lowest word that may hold a dirty bit */
    int valid;
    const uint16_t *grp;  /* optional: a group id per gate, and per group the counts of the last call */
    int64_t ngroups;
    uint32_t *nev, *nch, *nnz;
} inc_t;

/* group: a group id < ngroups per gate (0 turns the counters off); nev / nch / nnz: ngroups counts each, written by
 * every later call (evaluated, changed, nonzero after the call; a full evaluation counts as changed every gate whose
 * value is nonzero) */
void inc_counters(inc_t *h, const uint16_t *group, int64_t ngroups, uint32_t *nev, uint32_t *nch, uint32_t *nnz) {
    h->grp = group, h->ngroups = ngroups, h->nev = nev, h->nch = nch, h->nnz = nnz;
    h->valid = 0;  /* the nonzero counts start from a full evaluation */
}

void inc_free(inc_t *h) {
    if (!h) return;
    free(h->v);
    free(h->cp);
    free(h->cg);
    free(h->dirty);
    free(h);
}

inc_t *inc_new(int64_t nw, int64_t nf, int64_t no, int64_t nc, const uint32_t *ci, const int64_t *cv,
               const uint32_t *fw, const uint32_t *ow, const uint32_t *lp, const uint32_t *li, const uint8_t *ls,
               const uint32_t *gp, const uint32_t *gi, const uint8_t *gs) {
    inc_t *h = calloc(1, sizeof(inc_t));
    if (!h) return 0;
    h->nw = nw, h->nf = nf, h->no = no, h->nc = nc;
    h->ci = ci, h->cv = cv, h->fw = fw, h->ow = ow, h->lp = lp, h->li = li, h->ls = ls, h->gp = gp, h->gi = gi,
    h->gs = gs;
    h->words = (no + 63) / 64;
    h->v = calloc((size_t)nw, sizeof(int64_t));
    h->cp = calloc((size_t)nw + 1, sizeof(uint32_t));
    h->dirty = calloc((size_t)(h->words ? h->words : 1), sizeof(uint64_t));
    uint64_t edges = (uint64_t)lp[no] + gp[no];
    h->cg = malloc((size_t)(edges ? edges : 1) * sizeof(uint32_t));
    if (!h->v || !h->cp || !h->dirty || !h->cg) {
        inc_free(h);
        return 0;
    }
    /* counts, prefix sums, then the fill (a gate reading a wire on both sides is listed twice: harmless) */
    for (int64_t i = 0; i < no; i++) {
        for (uint32_t j = lp[i]; j < lp[i + 1]; j++) h->cp[li[j] + 1]++;
        for (uint32_t j = gp[i]; j < gp[i + 1]; j++) h->cp[gi[j] + 1]++;
    }
    for (int64_t w = 0; w < nw; w++) h->cp[w + 1] += h->cp[w];
    uint32_t *at = malloc((size_t)(nw ? nw : 1) * sizeof(uint32_t));
    if (!at) {
        inc_free(h);
        return 0;
    }
    memcpy(at, h->cp, (size_t)nw * sizeof(uint32_t));
    for (int64_t i = 0; i < no; i++) {
        for (uint32_t j = lp[i]; j < lp[i + 1]; j++) h->cg[at[li[j]]++] = (uint32_t)i;
        for (uint32_t j = gp[i]; j < gp[i + 1]; j++) h->cg[at[gi[j]]++] = (uint32_t)i;
    }
    free(at);
    return h;
}

static inline void mark(inc_t *h, uint32_t w) {
    for (uint32_t k = h->cp[w]; k < h->cp[w + 1]; k++) {
        uint32_t g = h->cg[k];
        h->dirty[g >> 6] |= (uint64_t)1 << (g & 63);
        if ((int64_t)(g >> 6) < h->lo) h->lo = g >> 6;
    }
}

/* one call: outputs = the network on inputs; stats[0] = the gates evaluated */
int inc_step(inc_t *h, int64_t ny, const uint32_t *yw, const int64_t *inputs, int64_t *outputs, int64_t *stats) {
    int64_t *v = h->v, evaluated = 0;
    const uint16_t *grp = h->grp;
    if (grp) {
        memset(h->nev, 0, (size_t)h->ngroups * sizeof(uint32_t));
        memset(h->nch, 0, (size_t)h->ngroups * sizeof(uint32_t));
    }
    if (!h->valid) {  /* everything, as packed_reglu.c does */
        memset(v, 0, (size_t)h->nw * sizeof(int64_t));
        memset(h->dirty, 0, (size_t)h->words * sizeof(uint64_t));
        for (int64_t i = 0; i < h->nc; ++i) v[h->ci[i]] = h->cv[i];
        for (int64_t i = 0; i < h->nf; ++i) v[h->fw[i]] = inputs[i];
        for (int64_t i = 0; i < h->no; ++i) {
            int r = gate(h->lp, h->li, h->ls, h->gp, h->gi, h->gs, i, v, &v[h->ow[i]]);
            if (r) {
                stats[0] = i + 1;
                return r;
            }
        }
        evaluated = h->no;
        h->valid = 1;
        if (grp) {
            memset(h->nnz, 0, (size_t)h->ngroups * sizeof(uint32_t));
            for (int64_t i = 0; i < h->no; ++i) {
                h->nev[grp[i]]++;
                if (v[h->ow[i]]) h->nch[grp[i]]++, h->nnz[grp[i]]++;
            }
        }
    } else {
        h->lo = h->words;
        for (int64_t i = 0; i < h->nf; ++i) {
            uint32_t w = h->fw[i];
            if (v[w] != inputs[i]) {
                v[w] = inputs[i];
                mark(h, w);
            }
        }
        for (int64_t k = h->lo; k < h->words; k++) {
            uint64_t bits;
            while ((bits = h->dirty[k]) != 0) {  /* (re-read: a recomputed gate can mark a later gate of this word) */
                int b = __builtin_ctzll(bits);
                h->dirty[k] = bits & (bits - 1);
                int64_t i = k * 64 + b, x;
                int r = gate(h->lp, h->li, h->ls, h->gp, h->gi, h->gs, i, v, &x);
                evaluated++;
                if (grp) h->nev[grp[i]]++;
                if (r) {
                    h->valid = 0;  /* the wires are partly stale: the next call starts over */
                    stats[0] = evaluated;
                    return r;
                }
                uint32_t w = h->ow[i];
                if (v[w] != x) {
                    if (grp) h->nch[grp[i]]++, h->nnz[grp[i]] += (uint32_t)((x != 0) - (v[w] != 0));
                    v[w] = x;
                    mark(h, w);
                }
            }
        }
    }
    for (int64_t i = 0; i < ny; ++i) outputs[i] = v[yw[i]];
    stats[0] = evaluated;
    return 0;
}
