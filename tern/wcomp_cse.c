// Greedy signed-pair common-subexpression elimination for y = W x, W a trit matrix
// (tern/wcomp.py; docs/weight_compiler.md). Built on first use by tern/wcomp.py with the
// system C compiler and called through ctypes; tern/wcomp.py has a pure-Python version of the
// same greedy (slower, for tiny matrices and the tests).
//
// Input: m rows, each a list of (node, sign) over nodes 0..n0-1 (CSR). Repeatedly:
//   pick the signed pair (a, b, s) (a < b, s = +-1) that occurs in the most rows, where a row
//   with a at sign sa and b at sign sb contains (a, b, sa*sb); make the node t = a + s*b;
//   in every such row replace sa*a + sb*b by sa*t.
// until no pair occurs in two rows. Every merge saves (count - 1) additions.
//
// A pair's count only goes down once it exists (pairs among old nodes only lose rows; the new
// node's pairs are created with their final count), so pairs seen in fewer than 2 rows are never
// stored, and the largest count never grows: a bucket queue with a falling max pointer.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t mix(uint64_t x) {
    x ^= x >> 31; x *= 0x7fb5d329728ea185ULL;
    x ^= x >> 27; x *= 0x81dadef4bc2dd44dULL;
    return x ^ (x >> 33);
}

// ---- open-addressing hash: uint64 key (never 0, never ~0) -> int32 value
typedef struct { uint64_t *k; int32_t *v; uint64_t cap, used; } hmap;
#define TOMB (~0ULL)

static int hinit(hmap *h, uint64_t want) {
    uint64_t cap = 1024;
    while (cap < want * 2) cap <<= 1;
    h->k = calloc(cap, sizeof *h->k);
    h->v = malloc(cap * sizeof *h->v);
    h->cap = cap;
    h->used = 0;
    return h->k && h->v;
}

static void hfree(hmap *h) { free(h->k); free(h->v); }

static int64_t hfind(const hmap *h, uint64_t key) {  // slot or -1
    uint64_t mask = h->cap - 1, i = mix(key) & mask;
    for (;;) {
        uint64_t k = h->k[i];
        if (k == key) return (int64_t)i;
        if (k == 0) return -1;
        i = (i + 1) & mask;
    }
}

static int hput(hmap *h, uint64_t key, int32_t val);

static int hgrow(hmap *h) {
    hmap n;
    if (!hinit(&n, h->cap)) return 0;  // doubles (cap >= 2 * old cap)
    for (uint64_t i = 0; i < h->cap; i++)
        if (h->k[i] != 0 && h->k[i] != TOMB) hput(&n, h->k[i], h->v[i]);
    hfree(h);
    *h = n;
    return 1;
}

// insert a key known to be absent
static int hput(hmap *h, uint64_t key, int32_t val) {
    if ((h->used + 1) * 2 > h->cap && !hgrow(h)) return 0;
    uint64_t mask = h->cap - 1, i = mix(key) & mask;
    while (h->k[i] != 0) i = (i + 1) & mask;
    h->k[i] = key;
    h->v[i] = val;
    h->used++;
    return 1;
}

// ---- growable int32 arrays
typedef struct { int32_t *p; int32_t n, cap; } ivec;

static int ipush(ivec *v, int32_t x) {
    if (v->n == v->cap) {
        int32_t cap = v->cap ? v->cap * 2 : 4;
        int32_t *p = realloc(v->p, (size_t)cap * sizeof *p);
        if (!p) return 0;
        v->p = p;
        v->cap = cap;
    }
    v->p[v->n++] = x;
    return 1;
}

// ---- pairs: pool entries in count buckets (doubly linked)
typedef struct { uint64_t key; int32_t count, prev, next; } pair_t;

typedef struct {
    pair_t *pool;
    int64_t n, cap;
    int32_t *head;  // per count
    int32_t maxc;
    hmap index;     // key -> pool index
} pairs_t;

static uint64_t pkey(int32_t a, int32_t b, int s) {  // a < b
    return ((uint64_t)(uint32_t)a << 33) | ((uint64_t)(uint32_t)b << 1) | (uint64_t)(s < 0);
}

static void unlink_pair(pairs_t *P, int32_t i) {
    pair_t *e = &P->pool[i];
    if (e->prev >= 0) P->pool[e->prev].next = e->next; else P->head[e->count] = e->next;
    if (e->next >= 0) P->pool[e->next].prev = e->prev;
}

static void link_pair(pairs_t *P, int32_t i) {
    pair_t *e = &P->pool[i];
    e->prev = -1;
    e->next = P->head[e->count];
    if (e->next >= 0) P->pool[e->next].prev = i;
    P->head[e->count] = i;
}

static int add_pair(pairs_t *P, uint64_t key, int32_t count) {  // count >= 2, key absent
    if (P->n == P->cap) {
        int64_t cap = P->cap * 2;
        pair_t *p = realloc(P->pool, (size_t)cap * sizeof *p);
        if (!p) return 0;
        P->pool = p;
        P->cap = cap;
    }
    int32_t i = (int32_t)P->n++;
    P->pool[i].key = key;
    P->pool[i].count = count;
    link_pair(P, i);
    if (count > P->maxc) P->maxc = count;
    return hput(&P->index, key, i);
}

static void dec_pair(pairs_t *P, uint64_t key) {
    int64_t s = hfind(&P->index, key);
    if (s < 0) return;  // never had 2 rows
    int32_t i = P->index.v[s];
    pair_t *e = &P->pool[i];
    if (e->count < 2) return;  // already out of the queue
    unlink_pair(P, i);
    e->count--;
    if (e->count >= 2) link_pair(P, i);
}

// Returns the number of new nodes (>= 0), or -1 on out-of-memory / bad input.
// rowptr[m+1], cols[nnz] (node ids < n0), signs[nnz] (+-1). Outputs: ta/tb/ts (new node
// n0 + j = ta[j] + ts[j] * tb[j]), and the final rows in orow/ocol/osgn (CSR, same capacity nnz).
// max_temps: stop after this many merges (nnz / 2 is always enough). min_count: merge only
// pairs seen in at least this many rows (2 = plain greedy).
int64_t wc_cse(int32_t m, int32_t n0, const int32_t *rowptr, const int32_t *cols, const int8_t *signs,
               int64_t max_temps, int32_t min_count, int32_t *ta, int32_t *tb, int8_t *ts,
               int32_t *orow, int32_t *ocol, int8_t *osgn) {
    int64_t nnz = rowptr[m], ntemp = 0, ret = -1;
    int32_t nn = n0;  // node count
    if (min_count < 2) min_count = 2;
    // rows: in place in rn/rs (they only shrink); entry map (row, node) -> position
    int32_t *rn = malloc((size_t)(nnz + 1) * sizeof *rn), *rl = calloc((size_t)m + 1, sizeof *rl);
    int8_t *rs = malloc((size_t)nnz + 1);
    int32_t *tmp_cnt = NULL, *touched = NULL;
    ivec *occ = NULL;
    int64_t ncap = n0 + max_temps + 1;
    hmap ent = {0};
    pairs_t P = {0};
    int32_t *R = malloc((size_t)m * sizeof *R);
    int32_t *pa = malloc((size_t)m * sizeof *pa), *pb = malloc((size_t)m * sizeof *pb);
    if (!rn || !rs || !rl || !R || !pa || !pb) goto done;
    memcpy(rn, cols, (size_t)nnz * sizeof *rn);
    memcpy(rs, signs, (size_t)nnz);
    for (int32_t r = 0; r < m; r++) rl[r] = rowptr[r + 1] - rowptr[r];
    occ = calloc((size_t)ncap, sizeof *occ);
    if (!occ || !hinit(&ent, (uint64_t)nnz * 2)) goto done;
    for (int32_t r = 0; r < m; r++)
        for (int32_t j = rowptr[r]; j < rowptr[r + 1]; j++) {
            if (cols[j] < 0 || cols[j] >= n0) goto done;
            if (!hput(&ent, (((uint64_t)r << 32) | (uint32_t)cols[j]) + 1, j - rowptr[r])) goto done;
            if (!ipush(&occ[cols[j]], r)) goto done;
        }
    // initial pair counts
    P.cap = 1 << 16;
    P.pool = malloc((size_t)P.cap * sizeof *P.pool);
    P.head = malloc(((size_t)m + 2) * sizeof *P.head);
    if (!P.pool || !P.head || !hinit(&P.index, 1 << 16)) goto done;
    for (int32_t c = 0; c <= m + 1; c++) P.head[c] = -1;
    if ((int64_t)n0 * n0 * 2 <= ((int64_t)1 << 27)) {  // dense counts (up to ~8k nodes)
        int32_t *cnt = calloc((size_t)n0 * n0 * 2, sizeof *cnt);
        if (!cnt) goto done;
        for (int32_t r = 0; r < m; r++) {
            const int32_t *n = cols + rowptr[r];
            const int8_t *s = signs + rowptr[r];
            int32_t L = rl[r];
            for (int32_t i = 0; i < L; i++)
                for (int32_t j = 0; j < L; j++) {
                    int32_t a = n[i], b = n[j];
                    if (a < b) cnt[((size_t)a * n0 + b) * 2 + (s[i] != s[j])]++;
                }
        }
        for (int32_t a = 0; a < n0; a++)
            for (int32_t b = a + 1; b < n0; b++)
                for (int k = 0; k < 2; k++) {
                    int32_t c = cnt[((size_t)a * n0 + b) * 2 + k];
                    if (c >= 2 && !add_pair(&P, pkey(a, b, k ? -1 : 1), c)) { free(cnt); goto done; }
                }
        free(cnt);
    } else {  // hash counts
        hmap all;
        if (!hinit(&all, 1 << 20)) goto done;
        for (int32_t r = 0; r < m; r++) {
            const int32_t *n = cols + rowptr[r];
            const int8_t *s = signs + rowptr[r];
            int32_t L = rl[r];
            for (int32_t i = 0; i < L; i++)
                for (int32_t j = 0; j < L; j++) {
                    if (n[i] >= n[j]) continue;
                    uint64_t key = pkey(n[i], n[j], s[i] * s[j]);
                    int64_t sl = hfind(&all, key);
                    if (sl >= 0) all.v[sl]++;
                    else if (!hput(&all, key, 1)) { hfree(&all); goto done; }
                }
        }
        for (uint64_t i = 0; i < all.cap; i++)
            if (all.k[i] && all.k[i] != TOMB && all.v[i] >= 2 && !add_pair(&P, all.k[i], all.v[i])) {
                hfree(&all);
                goto done;
            }
        hfree(&all);
    }
    tmp_cnt = calloc((size_t)ncap * 2, sizeof *tmp_cnt);
    touched = malloc((size_t)ncap * 2 * sizeof *touched);
    if (!tmp_cnt || !touched) goto done;

    while (ntemp < max_temps) {
        while (P.maxc >= min_count && P.head[P.maxc] < 0) P.maxc--;
        if (P.maxc < min_count) break;
        int32_t pi = P.head[P.maxc];
        uint64_t key = P.pool[pi].key;
        int32_t a = (int32_t)(key >> 33), b = (int32_t)((key >> 1) & 0xffffffffu), s = (key & 1) ? -1 : 1;
        unlink_pair(&P, pi);
        P.pool[pi].count = 0;
        // rows holding the pair
        int32_t x = occ[a].n <= occ[b].n ? a : b, nR = 0;
        for (int32_t q = 0; q < occ[x].n; q++) {
            int32_t r = occ[x].p[q];
            int64_t sa = hfind(&ent, (((uint64_t)r << 32) | (uint32_t)a) + 1);
            if (sa < 0) continue;
            int64_t sb = hfind(&ent, (((uint64_t)r << 32) | (uint32_t)b) + 1);
            if (sb < 0) continue;
            int32_t ia = ent.v[sa], ib = ent.v[sb];
            int64_t base = rowptr[r];
            if (rs[base + ia] * rs[base + ib] != s) continue;
            R[nR] = r; pa[nR] = ia; pb[nR] = ib; nR++;
        }
        if (nR < 2) continue;  // cannot happen if counts are exact; be safe
        int32_t t = nn++;
        ta[ntemp] = a; tb[ntemp] = b; ts[ntemp] = (int8_t)s;
        ntemp++;
        int32_t ntouch = 0;
        for (int32_t q = 0; q < nR; q++) {
            int32_t r = R[q];
            int64_t base = rowptr[r];
            int32_t *n = rn + base;
            int8_t *sg = rs + base;
            int8_t sa = sg[pa[q]], sb = sg[pb[q]];
            for (int32_t i = 0; i < rl[r]; i++) {
                int32_t c = n[i];
                if (c == a || c == b) continue;
                dec_pair(&P, a < c ? pkey(a, c, sa * sg[i]) : pkey(c, a, sa * sg[i]));
                dec_pair(&P, b < c ? pkey(b, c, sb * sg[i]) : pkey(c, b, sb * sg[i]));
                int32_t slot = c * 2 + (sa * sg[i] < 0);
                if (tmp_cnt[slot]++ == 0) touched[ntouch++] = slot;
            }
            // remove a and b (swap-remove, higher position first), append t
            int32_t hi = pa[q] > pb[q] ? pa[q] : pb[q], lo = pa[q] > pb[q] ? pb[q] : pa[q];
            int32_t gone[2] = {hi, lo};
            for (int g = 0; g < 2; g++) {
                int32_t p = gone[g], last = rl[r] - 1;
                int64_t sl = hfind(&ent, (((uint64_t)r << 32) | (uint32_t)n[p]) + 1);
                ent.k[sl] = TOMB;
                if (p != last) {
                    n[p] = n[last];
                    sg[p] = sg[last];
                    ent.v[hfind(&ent, (((uint64_t)r << 32) | (uint32_t)n[p]) + 1)] = p;
                }
                rl[r]--;
            }
            n[rl[r]] = t;
            sg[rl[r]] = sa;
            if (!hput(&ent, (((uint64_t)r << 32) | (uint32_t)t) + 1, rl[r])) goto done;
            rl[r]++;
            if (!ipush(&occ[t], r)) goto done;
        }
        for (int32_t q = 0; q < ntouch; q++) {
            int32_t slot = touched[q], c = slot / 2, cnt = tmp_cnt[slot];
            tmp_cnt[slot] = 0;
            if (cnt >= 2 && !add_pair(&P, pkey(c, t, (slot & 1) ? -1 : 1), cnt)) goto done;
        }
        if (ent.used > ent.cap / 2 + ent.cap / 4) {  // drop tombstones
            if (!hgrow(&ent)) goto done;
        }
    }
    {
        int64_t o = 0;
        for (int32_t r = 0; r < m; r++) {
            orow[r] = (int32_t)o;
            for (int32_t i = 0; i < rl[r]; i++, o++) {
                ocol[o] = rn[rowptr[r] + i];
                osgn[o] = rs[rowptr[r] + i];
            }
        }
        orow[m] = (int32_t)o;
    }
    ret = ntemp;
done:
    free(rn); free(rs); free(rl); free(R); free(pa); free(pb);
    free(tmp_cnt); free(touched);
    if (occ) { for (int64_t i = 0; i < ncap; i++) free(occ[i].p); free(occ); }
    hfree(&ent);
    free(P.pool); free(P.head); hfree(&P.index);
    return ret;
}
