// The Interaction Calculus reducer in C (docs/ic.md, "Speed"): the builtin ic_reduce_native, called by
// tern/std/ic.tern reduce_native. The same rules as ic.tern's _interact (the spec is tern/ic_ref.py), on flat int64
// tensors, with a stack of active pairs (the last made first) and nodes reused at once. The interpreter runs the same
// algorithm in Python (tern/ic_native.py), so interpreted and compiled runs agree on every count, peak included.
//
//   N  (3 per node)  kind, value, w (an OP1's first operand); a free node's value is the next free node
//   P  (4 per node)  the port each port is wired to (4 node + slot)
//   S  the stack of active pairs (a, b), flattened
//   TN / TP / TI     the lazy references' templates: nodes (3 per node), ports (template-local, -1 none), and per
//                    template its first node, its node count and its value port
//   ST control       0 interactions, 1 anni, 2 comm, 3 eras, 4 oper, 5 refs, 6 live, 7 peak, 8 top (nodes in
//                    use), 9 the free list's head (-1 none), 10 the stack's length, 11 the interaction limit,
//                    13 the nodes needed (status 1), 14 the most nodes one interaction makes
// Returns 0 done (no active pair), 1 more nodes needed (ST[13]), 2 a longer stack needed, 3 the limit, 4 a
// division by zero. On 1 and 2 nothing of the pending interaction has happened: grow and call again.

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TMAX 6
typedef struct {  // must match rt_tensor.c
    int64_t dtype, rank, size;
    char *data;
    void *buf;
    int64_t shape[TMAX], stride[TMAX];
} tensor_t;

void rt_error(const char *msg);
void rt_t_ready(const tensor_t *t);

enum { FREE, ROOT, ERA, NUM, CON, DUP2, DUP3, OP2, OP1, REF, SWI };

static const int ARITY[11] = {0, 1, 0, 0, 2, 2, 3, 2, 1, 0, 3};

typedef struct {
    int64_t *k3, *p, *s, *st;
    int64_t cap, scap;
    int64_t dead[2], ndead;
} ic_t;

#define K(n) (r->k3[3 * (n)])
#define V(n) (r->k3[3 * (n) + 1])
#define W(n) (r->k3[3 * (n) + 2])

// tern's 40-trit ints: balanced residues mod 3^40
static int64_t wrap40(__int128 x) {
    const __int128 M = (__int128)12157665459056928801ULL;
    const __int128 H = (M - 1) / 2;
    __int128 y = (x + H) % M;
    if (y < 0) y += M;
    return (int64_t)(y - H);
}

// tern's int /: the nearest integer, ties toward zero
static int64_t tern_div(int64_t a, int64_t b) {
    int64_t q = a / b, rem = a - q * b;
    __int128 r2 = 2 * (__int128)(rem < 0 ? -rem : rem), bb = b < 0 ? -(__int128)b : b;
    if (r2 > bb) q += ((a >= 0) == (b > 0)) ? 1 : -1;
    return q;
}

static int64_t apply_op(int64_t op, int64_t a, int64_t b) {
    switch (op) {
    case 0: return wrap40((__int128)a + b);
    case 1: return wrap40((__int128)a - b);
    case 2: return wrap40((__int128)a * b);
    case 3: return a == b;
    case 4: return a < b;
    case 5: return a > b;
    case 6: return a != b;
    case 7: return a <= b;
    case 8: return a >= b;
    default: {
        int64_t q = tern_div(a, b);
        return op == 9 ? wrap40(q) : wrap40((__int128)a - (__int128)b * q);
    }
    }
}

static int64_t alloc_node(ic_t *r, int64_t kind, int64_t v, int64_t w) {
    int64_t n = r->st[9];
    if (n >= 0) {
        r->st[9] = V(n);
    } else {
        n = r->st[8]++;
    }
    K(n) = kind;
    V(n) = v;
    W(n) = w;
    r->st[6]++;
    return n;
}

static void kill(ic_t *r, int64_t n) {
    K(n) = FREE;
    r->dead[r->ndead++] = n;
    r->st[6]--;
}

static void link_ports(ic_t *r, int64_t x, int64_t y) {
    r->p[x] = y;
    r->p[y] = x;
    if ((x & 3) == 0 && (y & 3) == 0 && x != y) {
        int64_t a = x >> 2, b = y >> 2;
        if (K(a) > ROOT && K(b) > ROOT) {
            int64_t n = r->st[10];
            r->s[n] = a < b ? a : b;
            r->s[n + 1] = a < b ? b : a;
            r->st[10] = n + 2;
        }
    }
}

// each old aux port keys[i] hands its wire to vals[i]; a wire between two old ports joins their replacements once
static void rewire(ic_t *r, const int64_t *keys, const int64_t *vals, int n) {
    for (int i = 0; i < n; i++) {
        int64_t d = keys[i], t = r->p[d];
        int j = -1;
        for (int m = 0; m < n; m++)
            if (keys[m] == t) j = m;
        if (j >= 0) {
            if (d < t) link_ports(r, vals[i], vals[j]);
        } else {
            link_ports(r, vals[i], t);
        }
    }
}

static int keeps_ref(int64_t k) { return k == ERA || k == NUM || k == REF || k == DUP2 || k == DUP3; }

// the nodes the pair (a, b) will make, to check the room first
static int64_t need_of(ic_t *r, const int64_t *ti, int64_t a, int64_t b) {
    int64_t ka = K(a), kb = K(b);
    if (ka == kb && (ka == CON || ka == DUP2 || ka == DUP3) && V(a) == V(b)) return 0;
    if ((ka == REF && !keeps_ref(kb)) || (kb == REF && !keeps_ref(ka))) return ti[3 * (ka == REF ? V(a) : V(b)) + 1];
    if (ka == NUM || kb == NUM) {
        int64_t o = ka == NUM ? kb : ka;
        if (o == SWI || o == OP2 || o == OP1) return 1;
    }
    return ARITY[ka] + ARITY[kb];
}

// returns 4 on a division by zero (after the interaction), else 0
static int interact(ic_t *r, const int64_t *tn, const int64_t *tp, const int64_t *ti, int64_t a, int64_t b) {
    int64_t ka = K(a), kb = K(b);
    int64_t *st = r->st, *p = r->p;
    int64_t keys[8], vals[8];
    int status = 0;
    st[0]++;
    if (ka == kb && (ka == CON || ka == DUP2 || ka == DUP3) && V(a) == V(b)) {
        st[1]++;
        kill(r, a);
        kill(r, b);
        link_ports(r, p[4 * a + 1], p[4 * b + 1]);
        link_ports(r, p[4 * a + 2], p[4 * b + 2]);
        if (ka == DUP3) link_ports(r, p[4 * a + 3], p[4 * b + 3]);
        return 0;
    }
    if ((ka == NUM && kb == SWI) || (kb == NUM && ka == SWI)) {
        if (ka == NUM) { int64_t t = a; a = b; b = t; }
        st[4]++;
        int64_t chosen = 4 * a + 1, other = 4 * a + 2;
        if (V(b) == 0) { chosen = 4 * a + 2; other = 4 * a + 1; }
        int64_t e = alloc_node(r, ERA, 0, 0);
        keys[0] = other;
        vals[0] = 4 * e;
        rewire(r, keys, vals, 1);
        kill(r, a);
        kill(r, b);
        link_ports(r, p[chosen], p[4 * a + 3]);
        return 0;
    }
    if ((ka == REF && !keeps_ref(kb)) || (kb == REF && !keeps_ref(ka))) {
        if (kb == REF) { int64_t t = a; a = b; b = t; }
        st[5]++;
        int64_t t = V(a), off = ti[3 * t], ln = ti[3 * t + 1], root = ti[3 * t + 2];
        int64_t local[256];
        int64_t *base = ln <= 256 ? local : 0;
        if (!base) rt_error("ic: a template of more than 256 nodes");
        for (int64_t i = 0; i < ln; i++) base[i] = alloc_node(r, tn[3 * (off + i)], tn[3 * (off + i) + 1], tn[3 * (off + i) + 2]);
        for (int64_t i = 0; i < ln; i++)
            for (int64_t sl = 0; sl < 4; sl++) {
                int64_t q = tp[4 * (off + i) + sl];
                if (q >= 0 && 4 * i + sl < q) link_ports(r, 4 * base[i] + sl, 4 * base[q >> 2] + (q & 3));
            }
        kill(r, a);
        link_ports(r, 4 * base[root >> 2] + (root & 3), 4 * b);
        return 0;
    }
    if ((ka == NUM && (kb == OP2 || kb == OP1)) || (kb == NUM && (ka == OP2 || ka == OP1))) {
        if (ka == NUM) { int64_t t = a; a = b; b = t; ka = K(a); }
        st[4]++;
        if (ka == OP2) {
            int64_t n = alloc_node(r, OP1, V(a), V(b));
            keys[0] = 4 * a + 1; keys[1] = 4 * a + 2;
            vals[0] = 4 * n; vals[1] = 4 * n + 1;
            rewire(r, keys, vals, 2);
        } else {
            int64_t op = V(a), x = 0;
            if ((op == 9 || op == 10) && V(b) == 0) status = 4;
            else x = apply_op(op, W(a), V(b));
            int64_t n = alloc_node(r, NUM, x, 0);
            keys[0] = 4 * a + 1;
            vals[0] = 4 * n;
            rewire(r, keys, vals, 1);
        }
        kill(r, a);
        kill(r, b);
        return status;
    }
    // commutation: arity(a) copies of b at a's aux ports, arity(b) copies of a at b's
    int m = ARITY[ka], k = ARITY[kb];
    if (m == 0 || k == 0) st[3]++;
    else st[2]++;
    int64_t ca[3], cb[3];
    for (int j = 0; j < k; j++) ca[j] = alloc_node(r, ka, V(a), W(a));
    for (int i = 0; i < m; i++) cb[i] = alloc_node(r, kb, V(b), W(b));
    for (int j = 0; j < k; j++)
        for (int i = 0; i < m; i++) link_ports(r, 4 * ca[j] + 1 + i, 4 * cb[i] + 1 + j);
    for (int i = 0; i < m; i++) { keys[i] = 4 * a + 1 + i; vals[i] = 4 * cb[i]; }
    for (int j = 0; j < k; j++) { keys[m + j] = 4 * b + 1 + j; vals[m + j] = 4 * ca[j]; }
    rewire(r, keys, vals, m + k);
    kill(r, a);
    kill(r, b);
    return 0;
}

int64_t rt_ic_reduce_native(tensor_t *N, tensor_t *P, tensor_t *S, tensor_t *TN, tensor_t *TP, tensor_t *TI,
                            tensor_t *ST) {
    tensor_t *all[7] = {N, P, S, TN, TP, TI, ST};
    for (int i = 0; i < 7; i++) {
        if (all[i]->dtype != 4 || all[i]->rank != 1) rt_error("ic_reduce_native: every argument is a tensor[int64, 1]");
        rt_t_ready(all[i]);
    }
    ic_t r = {(int64_t *)N->data, (int64_t *)P->data, (int64_t *)S->data, (int64_t *)ST->data, N->shape[0] / 3,
              S->shape[0], {0, 0}, 0};
    if (ST->shape[0] < 16 || P->shape[0] < 4 * r.cap) rt_error("ic_reduce_native: control or ports too short");
    const int64_t *tn = (const int64_t *)TN->data, *tp = (const int64_t *)TP->data, *ti = (const int64_t *)TI->data;
    int64_t *st = r.st;
    int64_t maxneed = st[14];
    while (st[10] > 0) {
        int64_t a = r.s[st[10] - 2], b = r.s[st[10] - 1];
        if (!(r.k3[3 * a] > ROOT && r.k3[3 * b] > ROOT && r.p[4 * a] == 4 * b)) {
            st[10] -= 2;
            continue;
        }
        int64_t need = need_of(&r, ti, a, b);
        if (st[8] + need > r.cap) {  // (the free list may hold enough, but the top is what can always be used)
            int64_t f = 0;
            for (int64_t n = st[9]; n >= 0 && f < need; n = r.k3[3 * n + 1]) f++;
            if (st[8] + need - f > r.cap) {
                st[13] = st[8] + need;
                return 1;
            }
        }
        if (st[10] + 2 * (maxneed + 8) > r.scap) return 2;
        st[10] -= 2;
        r.ndead = 0;
        int status = interact(&r, tn, tp, ti, a, b);
        for (int i = 0; i < r.ndead; i++) {  // freed after the interaction: reusable from the next one
            int64_t n = r.dead[i];
            r.k3[3 * n + 1] = st[9];
            st[9] = n;
        }
        if (st[6] > st[7]) st[7] = st[6];
        if (status) return status;
        if (st[0] > st[11]) return 3;
    }
    return 0;
}

// ---- collapse: the leaves of a normal form that is a tree of superpositions over numbers
//
// With ST[12] = 1 the leaves whose number is 0 are left out (sup find). OUT gets, per leaf left to right: its number, the count m of its choices, then m (label, branch) pairs: a label
// chosen once takes the same branch everywhere below. Returns the words written; -1 if the normal form is not such
// a tree (the caller reads it back the general way); -2 if OUT is too short (ST[13] = the words needed so far, at
// least): grow and call again.

typedef struct {
    const int64_t *k3, *p;
    int64_t *out, cap, len, need;
    int64_t lab[512], br[512];
    int depth, nonzero;
} col_t;

static int collapse_at(col_t *c, int64_t q) {
    int64_t n = q >> 2, s = q & 3, k = c->k3[3 * n];
    if (s != 0) return -1;
    if (k == NUM) {
        if (c->nonzero && c->k3[3 * n + 1] == 0) return 0;
        int64_t w = 2 + 2 * c->depth;
        if (c->len + w > c->cap) {
            c->need = c->len + w;
            c->len += w;  // keep counting what is needed
            return 0;
        }
        int64_t *o = c->out + c->len;
        o[0] = c->k3[3 * n + 1];
        o[1] = c->depth;
        for (int i = 0; i < c->depth; i++) {
            o[2 + 2 * i] = c->lab[i];
            o[3 + 2 * i] = c->br[i];
        }
        c->len += w;
        return 0;
    }
    if (k != DUP2 && k != DUP3) return -1;
    int64_t l = c->k3[3 * n + 1];
    for (int i = 0; i < c->depth; i++)
        if (c->lab[i] == l) return collapse_at(c, c->p[4 * n + 1 + c->br[i]]);
    if (c->depth >= 512) return -1;
    int ar = k == DUP3 ? 3 : 2;
    for (int b = 0; b < ar; b++) {
        c->lab[c->depth] = l;
        c->br[c->depth] = b;
        c->depth++;
        int e = collapse_at(c, c->p[4 * n + 1 + b]);
        c->depth--;
        if (e) return e;
    }
    return 0;
}

int64_t rt_ic_collapse_native(tensor_t *N, tensor_t *P, tensor_t *OUT, tensor_t *ST) {
    tensor_t *all[4] = {N, P, OUT, ST};
    for (int i = 0; i < 4; i++) {
        if (all[i]->dtype != 4 || all[i]->rank != 1) rt_error("ic_collapse_native: every argument is a tensor[int64, 1]");
        rt_t_ready(all[i]);
    }
    static col_t c;  // (the label stack is large: not on the stack of the caller's thread)
    c.k3 = (const int64_t *)N->data;
    c.p = (const int64_t *)P->data;
    c.out = (int64_t *)OUT->data;
    c.cap = OUT->shape[0];
    c.len = 0;
    c.need = 0;
    c.depth = 0;
    c.nonzero = ((int64_t *)ST->data)[12] == 1;
    int e = collapse_at(&c, c.p[0]);
    if (e) return -1;
    if (c.need) {
        ((int64_t *)ST->data)[13] = c.len;
        return -2;
    }
    return c.len;
}

// + - * with tern's 40-trit wrap: int64 arithmetic when it can't leave the range, else the exact path
#define H40 6078832729528464400LL
static inline int64_t lane_add(int64_t x, int64_t y) {
    int64_t r;
    if (!__builtin_add_overflow(x, y, &r) && r <= H40 && r >= -H40) return r;
    return wrap40((__int128)x + y);
}
static inline int64_t lane_sub(int64_t x, int64_t y) {
    int64_t r;
    if (!__builtin_sub_overflow(x, y, &r) && r <= H40 && r >= -H40) return r;
    return wrap40((__int128)x - y);
}
static inline int64_t lane_mul(int64_t x, int64_t y) {
    int64_t r;
    if (!__builtin_mul_overflow(x, y, &r) && r <= H40 && r >= -H40) return r;
    return wrap40((__int128)x * y);
}

// ---- fused lanes: a program of lane nodes evaluated in one call (tern/std/sup.tern)
//
// PROG holds 8 words per node: op, a, b, c (node ids), mask, offset (in ARENA), const, 0. op 0..10 as apply_op, 11 a && b, 12 a || b (1 / 0), 13 a copied out to the node's mask, 14 c ? a : b
// (a, b, c the operands), 16 a constant (const, mask 0), 17 a leaf (already in ARENA), 19 a select fused into the
// select that consumes it as its else value (not evaluated on its own: an if / else chain becomes one pass, every
// lane taking the value of its first true condition). HDR = [naxes, size_0 ..
// size_{naxes-1}, from, to, count]: nodes from..to-1 are evaluated, in order, each into ARENA at its offset (one
// int per combination of its mask's axes, row-major); returns the number of nonzero lanes of node count (or 0 when
// count < 0). Adjacent axes that are contiguous in every operand run as one loop.

static void lane_rows(int64_t op, int nu, const int64_t *sz, const int64_t *sa, const int64_t *sb, const int64_t *sc,
                      const int64_t *a, const int64_t *b, const int64_t *c, int64_t *o, int64_t total) {
    int64_t L = sz[nu - 1], la = sa[nu - 1], lb = sb[nu - 1], lc = sc[nu - 1];
    int64_t idx[64] = {0};
    int64_t ia = 0, ib = 0, ic = 0;
    for (int64_t n = 0; n < total; n += L) {
        const int64_t *x = a + ia, *y = b + ib;
        int64_t *w = o + n;
        switch (op) {
        case 0: for (int64_t j = 0; j < L; j++) w[j] = lane_add(x[j * la], y[j * lb]); break;
        case 1: for (int64_t j = 0; j < L; j++) w[j] = lane_sub(x[j * la], y[j * lb]); break;
        case 2: for (int64_t j = 0; j < L; j++) w[j] = lane_mul(x[j * la], y[j * lb]); break;
        case 3: for (int64_t j = 0; j < L; j++) w[j] = x[j * la] == y[j * lb]; break;
        case 4: for (int64_t j = 0; j < L; j++) w[j] = x[j * la] < y[j * lb]; break;
        case 5: for (int64_t j = 0; j < L; j++) w[j] = x[j * la] > y[j * lb]; break;
        case 6: for (int64_t j = 0; j < L; j++) w[j] = x[j * la] != y[j * lb]; break;
        case 7: for (int64_t j = 0; j < L; j++) w[j] = x[j * la] <= y[j * lb]; break;
        case 8: for (int64_t j = 0; j < L; j++) w[j] = x[j * la] >= y[j * lb]; break;
        case 9:
        case 10:
            for (int64_t j = 0; j < L; j++) {
                int64_t d = y[j * lb], v = x[j * la];
                if (d == 0) rt_error("division by zero");
                int64_t q = v / d, r = v - q * d;
                uint64_t ar = r < 0 ? -(uint64_t)r : (uint64_t)r, ad = d < 0 ? -(uint64_t)d : (uint64_t)d;
                if (ar > ad - ar) q += ((v >= 0) == (d > 0)) ? 1 : -1;
                w[j] = op == 9 ? q : v - d * q;
            }
            break;
        case 11: for (int64_t j = 0; j < L; j++) w[j] = x[j * la] != 0 && y[j * lb] != 0; break;
        case 12: for (int64_t j = 0; j < L; j++) w[j] = x[j * la] != 0 || y[j * lb] != 0; break;
        case 13: for (int64_t j = 0; j < L; j++) w[j] = x[j * la]; break;
        default: {
            const int64_t *z = c + ic;
            for (int64_t j = 0; j < L; j++) w[j] = z[j * lc] != 0 ? x[j * la] : y[j * lb];
        }
        }
        for (int i = nu - 2; i >= 0; i--) {
            idx[i]++;
            ia += sa[i];
            ib += sb[i];
            ic += sc[i];
            if (idx[i] < sz[i]) break;
            ia -= sa[i] * sz[i];
            ib -= sb[i] * sz[i];
            ic -= sc[i] * sz[i];
            idx[i] = 0;
        }
    }
}

// a chain of selects c0 ? v0 : (c1 ? v1 : ... : def) in one pass: K conditions, K values, the default (2K + 1
// operands), each with its strides along the node's (merged) axes
static void lane_chain(int K, int nu, const int64_t *sz, int64_t st[][64], const int64_t **ptr, int64_t *o,
                       int64_t total) {
    int nop = 2 * K + 1;
    int64_t L = sz[nu - 1];
    int64_t idx[64] = {0};
    int64_t base[17] = {0};
    for (int64_t n = 0; n < total; n += L) {
        int64_t *w = o + n;
        for (int64_t j = 0; j < L; j++) {
            int64_t v = ptr[2 * K][base[2 * K] + j * st[2 * K][nu - 1]];
            for (int t = 0; t < K; t++)
                if (ptr[t][base[t] + j * st[t][nu - 1]] != 0) {
                    v = ptr[K + t][base[K + t] + j * st[K + t][nu - 1]];
                    break;
                }
            w[j] = v;
        }
        for (int i = nu - 2; i >= 0; i--) {
            idx[i]++;
            for (int q = 0; q < nop; q++) base[q] += st[q][i];
            if (idx[i] < sz[i]) break;
            for (int q = 0; q < nop; q++) base[q] -= st[q][i] * sz[i];
            idx[i] = 0;
        }
    }
}

// a table read out of range: the message of an ordinary list index
static void table_range(int64_t v, int64_t tl) {
    char msg[96];
    snprintf(msg, sizeof msg, "index %lld out of range for length %lld", (long long)v, (long long)tl);
    rt_error(msg);
}

int64_t rt_ic_lane_run(tensor_t *PROG, tensor_t *ARENA, tensor_t *HDR) {
    tensor_t *all[3] = {PROG, ARENA, HDR};
    for (int i = 0; i < 3; i++) {
        if (all[i]->dtype != 4 || all[i]->rank != 1) rt_error("ic_lane_run: every argument is a tensor[int64, 1]");
        rt_t_ready(all[i]);
    }
    const int64_t *p = (const int64_t *)PROG->data, *h = (const int64_t *)HDR->data;
    int64_t *arena = (int64_t *)ARENA->data, cap = ARENA->shape[0], nprog = PROG->shape[0] / 8;
    int64_t naxes = h[0];
    if (naxes < 0 || naxes > 62 || HDR->shape[0] < naxes + 4) rt_error("ic_lane_run: bad header");
    const int64_t *sizes = h + 1;
    int64_t from = h[1 + naxes], to = h[2 + naxes], count = h[3 + naxes];
    if (from < 0 || to > nprog || count >= nprog) rt_error("ic_lane_run: node out of range");
    for (int64_t n = from; n < to; n++) {
        const int64_t *q = p + 8 * n;
        int64_t op = q[0], mo = q[4], off = q[5];
        if (op == 17 || op == 19) continue;
        if (op == 16) {
            if (off >= cap) rt_error("ic_lane_run: the arena is too short");
            arena[off] = q[6];
            continue;
        }
        if (op == 20) {  // a table read: table[index] per lane (the table: tl words at arena offset q[6])
            int64_t ia = q[1], toff = q[6], tl = q[7];
            if (ia < 0 || ia >= n) rt_error("ic_lane_run: an operand after its node");
            if (p[8 * ia + 4] != mo) rt_error("ic_lane_run: a table read's mask differs from its index's");
            int64_t L = 1;
            for (int64_t k = 0; k < naxes; k++)
                if (mo >> k & 1) L *= sizes[k];
            const int64_t *x = arena + p[8 * ia + 5];
            if (off + L > cap || p[8 * ia + 5] + L > cap || toff < 0 || toff + tl > cap)
                rt_error("ic_lane_run: the arena is too short");
            for (int64_t j = 0; j < L; j++) {
                int64_t v = x[j];
                if (v < 0 || v >= tl) table_range(v, tl);
                arena[off + j] = arena[toff + v];
            }
            continue;
        }
        if (op == 14 && p[8 * q[2]] == 19) {  // a fused chain of selects
            int64_t conds[8], vals[8], def = -1;
            int K = 0;
            int64_t node = n;
            while (1) {
                const int64_t *r = p + 8 * node;
                if (K >= 8) rt_error("ic_lane_run: a fused select chain longer than 8");  // (sup.tern stops at 8)
                conds[K] = r[3];
                vals[K] = r[1];
                K++;
                int64_t nx = r[2];
                if (p[8 * nx] == 19) {
                    node = nx;
                } else {
                    def = nx;
                    break;
                }
            }
            if (def >= n && def != n) rt_error("ic_lane_run: an operand after its node");
            int64_t ops[17];
            for (int t = 0; t < K; t++) {
                ops[t] = conds[t];
                ops[K + t] = vals[t];
            }
            ops[2 * K] = def;
            int nop = 2 * K + 1;
            int64_t sz[64], st[17][64], run[17];
            int nu = 0;
            for (int64_t k = 0; k < naxes; k++)
                if (mo >> k & 1) sz[nu++] = sizes[k];
            for (int t = 0; t < nop; t++) run[t] = 1;
            int64_t total = 1;
            int jj = nu;
            for (int64_t k = naxes - 1; k >= 0; k--) {
                if (!(mo >> k & 1)) continue;
                jj--;
                for (int t = 0; t < nop; t++) {
                    int64_t mt = p[8 * ops[t] + 4];
                    st[t][jj] = (mt >> k & 1) ? run[t] : 0;
                    if (mt >> k & 1) run[t] *= sz[jj];
                }
                total *= sz[jj];
            }
            if (off + total > cap) rt_error("ic_lane_run: the arena is too short");
            for (int t = 0; t < nop; t++)
                if (p[8 * ops[t] + 5] + run[t] > cap) rt_error("ic_lane_run: the arena is too short");
            if (nu == 0) {
                sz[0] = 1;
                for (int t = 0; t < nop; t++) st[t][0] = 0;
                nu = 1;
            }
            int m = 0;
            for (int i = 1; i < nu; i++) {
                int ok = 1;
                for (int t = 0; t < nop; t++) ok &= st[t][m] == st[t][i] * sz[i];
                if (ok) {
                    sz[m] *= sz[i];
                    for (int t = 0; t < nop; t++) st[t][m] = st[t][i];
                } else {
                    m++;
                    sz[m] = sz[i];
                    for (int t = 0; t < nop; t++) st[t][m] = st[t][i];
                }
            }
            const int64_t *ptr[17];
            for (int t = 0; t < nop; t++) ptr[t] = arena + p[8 * ops[t] + 5];
            lane_chain(K, m + 1, sz, st, ptr, arena + off, total);
            continue;
        }
        int64_t ia = q[1], ib = q[2], icn = op == 14 ? q[3] : q[1];
        if (ia < 0 || ia >= n || ib < 0 || ib >= n || icn < 0 || icn >= n) rt_error("ic_lane_run: an operand after its node");
        int64_t ma = p[8 * ia + 4], mb = p[8 * ib + 4], mc = p[8 * icn + 4];
        // the node's axes, sizes and the operands' strides along them, then contiguous axes merged
        int64_t sz[64], sa[64], sb[64], sc[64];
        int nu = 0;
        for (int64_t k = 0; k < naxes; k++)
            if (mo >> k & 1) sz[nu++] = sizes[k];
        int64_t total = 1, ra = 1, rb = 1, rc = 1;
        int j = nu;
        for (int64_t k = naxes - 1; k >= 0; k--) {
            if (!(mo >> k & 1)) continue;
            j--;
            sa[j] = (ma >> k & 1) ? ra : 0;
            sb[j] = (mb >> k & 1) ? rb : 0;
            sc[j] = (mc >> k & 1) ? rc : 0;
            if (ma >> k & 1) ra *= sz[j];
            if (mb >> k & 1) rb *= sz[j];
            if (mc >> k & 1) rc *= sz[j];
            total *= sz[j];
        }
        if (off + total > cap || p[8 * ia + 5] + ra > cap || p[8 * ib + 5] + rb > cap || p[8 * icn + 5] + rc > cap)
            rt_error("ic_lane_run: the arena is too short");
        if (nu == 0) {
            sz[0] = 1;
            sa[0] = sb[0] = sc[0] = 0;
            nu = 1;
        }
        int m = 0;  // merge axis i into the run so far when every operand is contiguous across them
        for (int i = 1; i < nu; i++) {
            if (sa[m] == sa[i] * sz[i] && sb[m] == sb[i] * sz[i] && sc[m] == sc[i] * sz[i]) {
                sz[m] *= sz[i];
                sa[m] = sa[i];
                sb[m] = sb[i];
                sc[m] = sc[i];
            } else {
                m++;
                sz[m] = sz[i];
                sa[m] = sa[i];
                sb[m] = sb[i];
                sc[m] = sc[i];
            }
        }
        lane_rows(op, m + 1, sz, sa, sb, sc, arena + p[8 * ia + 5], arena + p[8 * ib + 5], arena + p[8 * icn + 5],
                  arena + off, total);
    }
    if (count < 0) return 0;
    const int64_t *q = p + 8 * count;
    int64_t n = 1;
    for (int64_t k = 0; k < naxes; k++)
        if (q[4] >> k & 1) n *= sizes[k];
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) cnt += arena[q[5] + i] != 0;
    return cnt;
}

// ---- lanes as decision diagrams: sharing by value (tern/std/sup.tern, docs/ic.md "Sharing by value")
//
// The same lane programs as ic_lane_run, each value factored as a key and a table: the key is a multi-valued
// decision diagram over the superposed arguments (level k = argument k, its sizes[k] values as the children) whose
// terminals are ids 0..m-1, and the table holds the value of each id. Equal sub-diagrams are one node, so a chain of
// steps keeps one node per distinct intermediate state. An operation on values with the same key (everything derived
// from the same state), or with a constant, works on the tables alone; values with different keys are joined (one
// walk over the reachable pairs of ids); before a join, equal values are merged (their ids collapse: the dynamic
// programming). A select whose condition has one value takes that operand.
//
// HDR = [naxes, size_0 .. size_{naxes-1}, from, to, query, qnode, qoff, handle, 0]. handle 0: a new state, its
// handle written back. Nodes from..to-1 of PROG (ic_lane_run's layout; a leaf's values are in ARENA at its offset) are
// evaluated, then the query on node qnode: 0 none; 1 its uniformity (returns 1 every combination nonzero, 0 every
// one zero, 2 mixed); 2 its value for every combination, row-major, written into ARENA at qoff; 3 the number of
// nonzero combinations; 4 their row-major indices, ascending, written into ARENA at qoff; 9 free the state.

typedef struct { int64_t key, toff, m, merged; } mval_t;

typedef struct {
    int64_t naxes, sizes[62];
    int64_t *lvl, *data, nn, cap;  // nodes: level (naxes: a terminal, its id in data), children's start in pool
    int64_t *pool, np, pcap;
    int64_t *uniq, ucap;
    int64_t *tpool, tn, tcap;      // the tables
    mval_t *res;                   // the program's nodes
    int64_t rcap;
} mdd_t;

static uint64_t mix(uint64_t h, uint64_t x) {
    h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h * 0xff51afd7ed558ccdULL;
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) rt_error("ic_mdd_run: out of memory");
    return q;
}

static uint64_t node_hash(mdd_t *d, int64_t l, const int64_t *ch, int64_t v) {
    uint64_t h = mix(0x1234567ULL, (uint64_t)l);
    if (l == d->naxes) return mix(h, (uint64_t)v);
    for (int64_t i = 0; i < d->sizes[l]; i++) h = mix(h, (uint64_t)ch[i]);
    return h;
}

static int node_eq(mdd_t *d, int64_t n, int64_t l, const int64_t *ch, int64_t v) {
    if (d->lvl[n] != l) return 0;
    if (l == d->naxes) return d->data[n] == v;
    return memcmp(d->pool + d->data[n], ch, (size_t)d->sizes[l] * sizeof(int64_t)) == 0;
}

static void uniq_grow(mdd_t *d) {
    int64_t nc = d->ucap ? 2 * d->ucap : 1024;
    int64_t *t = malloc((size_t)nc * sizeof(int64_t));
    if (!t) rt_error("ic_mdd_run: out of memory");
    for (int64_t i = 0; i < nc; i++) t[i] = -1;
    for (int64_t n = 0; n < d->nn; n++) {
        int64_t l = d->lvl[n];
        uint64_t h = node_hash(d, l, l == d->naxes ? 0 : d->pool + d->data[n], d->data[n]);
        int64_t i = (int64_t)(h & (uint64_t)(nc - 1));
        while (t[i] >= 0) i = (i + 1) & (nc - 1);
        t[i] = n;
    }
    free(d->uniq);
    d->uniq = t;
    d->ucap = nc;
}

// the node (l, children) or the terminal v, made once; a node whose children are all equal is that child
static int64_t mk(mdd_t *d, int64_t l, const int64_t *ch, int64_t v) {
    if (l < d->naxes) {
        int same = 1;
        for (int64_t i = 1; i < d->sizes[l]; i++) same &= ch[i] == ch[0];
        if (same) return ch[0];
    }
    if (2 * (d->nn + 1) > d->ucap) uniq_grow(d);
    uint64_t h = node_hash(d, l, ch, v);
    int64_t i = (int64_t)(h & (uint64_t)(d->ucap - 1));
    while (d->uniq[i] >= 0) {
        if (node_eq(d, d->uniq[i], l, ch, v)) return d->uniq[i];
        i = (i + 1) & (d->ucap - 1);
    }
    if (d->nn == d->cap) {
        d->cap = d->cap ? 2 * d->cap : 1024;
        d->lvl = xrealloc(d->lvl, (size_t)d->cap * sizeof(int64_t));
        d->data = xrealloc(d->data, (size_t)d->cap * sizeof(int64_t));
    }
    int64_t n = d->nn++;
    d->lvl[n] = l;
    if (l == d->naxes) {
        d->data[n] = v;
    } else {
        int64_t s = d->sizes[l];
        if (d->np + s > d->pcap) {
            while (d->np + s > d->pcap) d->pcap = d->pcap ? 2 * d->pcap : 4096;
            d->pool = xrealloc(d->pool, (size_t)d->pcap * sizeof(int64_t));
        }
        memcpy(d->pool + d->np, ch, (size_t)s * sizeof(int64_t));
        d->data[n] = d->np;
        d->np += s;
    }
    d->uniq[i] = n;
    return n;
}

static int64_t term(mdd_t *d, int64_t id) { return mk(d, d->naxes, 0, id); }

static int64_t child_at(mdd_t *d, int64_t n, int64_t level, int64_t i) {
    return d->lvl[n] == level ? d->pool[d->data[n] + i] : n;
}

// a table of m words (its offset in tpool)
static int64_t talloc(mdd_t *d, int64_t m) {
    if (d->tn + m > d->tcap) {
        while (d->tn + m > d->tcap) d->tcap = d->tcap ? 2 * d->tcap : 4096;
        d->tpool = xrealloc(d->tpool, (size_t)d->tcap * sizeof(int64_t));
    }
    int64_t off = d->tn;
    d->tn += m;
    return off;
}

// a small hash map from up to 3 int64 keys to an int64, for one join or relabel
typedef struct { int64_t *e, cap, used; } hmap_t;

static int64_t *hm_slot(hmap_t *m, int64_t a, int64_t b, int64_t c, int *found) {
    if (2 * (m->used + 1) > m->cap) {
        int64_t oc = m->cap, *old = m->e;
        m->cap = oc ? 2 * oc : 1024;
        m->e = malloc((size_t)m->cap * 4 * sizeof(int64_t));
        if (!m->e) rt_error("ic_mdd_run: out of memory");
        for (int64_t i = 0; i < m->cap; i++) m->e[4 * i] = INT64_MIN;
        m->used = 0;
        for (int64_t j = 0; j < oc; j++) {
            int64_t *x = old + 4 * j;
            if (x[0] == INT64_MIN) continue;
            int f;
            int64_t *y = hm_slot(m, x[0], x[1], x[2], &f);
            memcpy(y, x, 4 * sizeof(int64_t));
            m->used++;
        }
        free(old);
    }
    uint64_t h = mix(mix(mix(7, (uint64_t)a), (uint64_t)b), (uint64_t)c);
    int64_t i = (int64_t)(h & (uint64_t)(m->cap - 1));
    while (m->e[4 * i] != INT64_MIN) {
        int64_t *x = m->e + 4 * i;
        if (x[0] == a && x[1] == b && x[2] == c) {
            *found = 1;
            return x;
        }
        i = (i + 1) & (m->cap - 1);
    }
    *found = 0;
    return m->e + 4 * i;
}

static int64_t hm_get(hmap_t *m, int64_t a, int64_t b, int64_t c, int64_t dflt) {
    int f;
    int64_t *x = hm_slot(m, a, b, c, &f);
    return f ? x[3] : dflt;
}

static void hm_put(hmap_t *m, int64_t a, int64_t b, int64_t c, int64_t v) {
    int f;
    int64_t *x = hm_slot(m, a, b, c, &f);
    if (!f) {
        x[0] = a;
        x[1] = b;
        x[2] = c;
        m->used++;
    }
    x[3] = v;
}

// ---- relabel: the key with its ids mapped (memo: node -> node)
static int64_t relabel(mdd_t *d, int64_t n, const int64_t *map, hmap_t *memo) {
    if (d->lvl[n] == d->naxes) return term(d, map[d->data[n]]);
    int64_t r = hm_get(memo, n, 0, 0, -1);
    if (r >= 0) return r;
    int64_t l = d->lvl[n], s = d->sizes[l];
    int64_t ch[64], *chp = s <= 64 ? ch : malloc((size_t)s * sizeof(int64_t));
    if (!chp) rt_error("ic_mdd_run: out of memory");
    for (int64_t i = 0; i < s; i++) chp[i] = relabel(d, d->pool[d->data[n] + i], map, memo);
    r = mk(d, l, chp, 0);
    if (chp != ch) free(chp);
    hm_put(memo, n, 0, 0, r);
    return r;
}

// merge equal values: the table without duplicates, the key relabeled
static void merge(mdd_t *d, mval_t *v) {
    if (v->merged) return;
    v->merged = 1;
    if (v->m <= 1) return;
    hmap_t seen = {0};
    int64_t *map = malloc((size_t)v->m * sizeof(int64_t));
    int64_t *nt = malloc((size_t)v->m * sizeof(int64_t));
    if (!map || !nt) rt_error("ic_mdd_run: out of memory");
    int64_t m2 = 0;
    for (int64_t i = 0; i < v->m; i++) {
        int64_t x = d->tpool[v->toff + i];
        int64_t id = hm_get(&seen, x, 0, 0, -1);
        if (id < 0) {
            id = m2++;
            hm_put(&seen, x, 0, 0, id);
            nt[id] = x;
        }
        map[i] = id;
    }
    free(seen.e);
    if (m2 < v->m) {
        hmap_t memo = {0};
        v->key = relabel(d, v->key, map, &memo);
        free(memo.e);
        int64_t off = talloc(d, m2);
        memcpy(d->tpool + off, nt, (size_t)m2 * sizeof(int64_t));
        v->toff = off;
        v->m = m2;
    }
    free(map);
    free(nt);
}

// ---- join: the key of the tuples of ids of up to 3 keys (its new ids in order of discovery), and the tuples
typedef struct { hmap_t memo, ids; int64_t *tup, nt, tcap; int k; } join_t;

static int64_t join_rec(mdd_t *d, join_t *j, const int64_t *n) {
    int64_t T = d->naxes;
    int all_term = 1;
    for (int q = 0; q < j->k; q++) all_term &= d->lvl[n[q]] == T;
    if (all_term) {
        int64_t a = d->data[n[0]], b = j->k > 1 ? d->data[n[1]] : 0, c = j->k > 2 ? d->data[n[2]] : 0;
        int64_t id = hm_get(&j->ids, a, b, c, -1);
        if (id < 0) {
            id = j->nt++;
            hm_put(&j->ids, a, b, c, id);
            if (j->nt * 3 > j->tcap) {
                j->tcap = j->tcap ? 2 * j->tcap : 3 * 1024;
                j->tup = xrealloc(j->tup, (size_t)j->tcap * sizeof(int64_t));
            }
            j->tup[3 * id] = a;
            j->tup[3 * id + 1] = b;
            j->tup[3 * id + 2] = c;
        }
        return term(d, id);
    }
    int64_t r = hm_get(&j->memo, n[0], j->k > 1 ? n[1] : 0, j->k > 2 ? n[2] : 0, -1);
    if (r >= 0) return r;
    int64_t l = T;
    for (int q = 0; q < j->k; q++)
        if (d->lvl[n[q]] < l) l = d->lvl[n[q]];
    int64_t s = d->sizes[l];
    int64_t ch[64], *chp = s <= 64 ? ch : malloc((size_t)s * sizeof(int64_t));
    if (!chp) rt_error("ic_mdd_run: out of memory");
    for (int64_t i = 0; i < s; i++) {
        int64_t m[3];
        for (int q = 0; q < j->k; q++) m[q] = child_at(d, n[q], l, i);
        chp[i] = join_rec(d, j, m);
    }
    r = mk(d, l, chp, 0);
    if (chp != ch) free(chp);
    hm_put(&j->memo, n[0], j->k > 1 ? n[1] : 0, j->k > 2 ? n[2] : 0, r);
    return r;
}

static int64_t lane_value(int64_t op, int64_t x, int64_t y, int64_t z) {
    switch (op) {
    case 0: return lane_add(x, y);
    case 1: return lane_sub(x, y);
    case 2: return lane_mul(x, y);
    case 11: return x != 0 && y != 0;
    case 12: return x != 0 || y != 0;
    case 13: return x;
    case 14: return z != 0 ? x : y;
    default:
        if ((op == 9 || op == 10) && y == 0) rt_error("division by zero");
        return apply_op(op, x, y);
    }
}

static int64_t T_(mdd_t *d, const mval_t *v, int64_t i) { return d->tpool[v->toff + (v->m == 1 ? 0 : i)]; }

// op on values a, b (and the condition c for a select): op 14 is c ? a : b
static mval_t op_mval(mdd_t *d, int64_t op, mval_t a, mval_t b, mval_t c) {
    mval_t r = {0, 0, 0, 0};
    if (op == 13) return a;
    if (op == 14 && c.m == 1) return d->tpool[c.toff] != 0 ? a : b;  // the condition has one value
    mval_t ops[3] = {a, b, c};
    int k = op == 14 ? 3 : 2;
    // the keys that aren't constants: one distinct key works on the tables, more are joined
    int64_t key = -1;
    int same = 1;
    for (int q = 0; q < k; q++) {
        if (ops[q].m == 1) continue;
        if (key < 0) key = ops[q].key;
        else if (ops[q].key != key) same = 0;
    }
    if (key < 0) {  // all constants
        r.key = term(d, 0);
        r.m = 1;
        r.toff = talloc(d, 1);
        d->tpool[r.toff] = lane_value(op, d->tpool[a.toff], d->tpool[b.toff], op == 14 ? d->tpool[c.toff] : 0);
        r.merged = 1;
        return r;
    }
    if (same) {
        int64_t m = 0;
        for (int q = 0; q < k; q++)
            if (ops[q].m > 1) m = ops[q].m;
        r.key = key;
        r.m = m;
        r.toff = talloc(d, m);
        mval_t *A = &ops[0], *B = &ops[1], *C = &ops[2];
        for (int64_t i = 0; i < m; i++)
            d->tpool[r.toff + i] = lane_value(op, T_(d, A, i), T_(d, B, i), op == 14 ? T_(d, C, i) : 0);
        return r;
    }
    // different keys: merge equal values first (the dynamic programming), then one walk over the reachable tuples
    for (int q = 0; q < k; q++) merge(d, &ops[q]);
    join_t j = {{0}, {0}, 0, 0, 0, k};
    int64_t n[3];
    for (int q = 0; q < k; q++) n[q] = ops[q].m == 1 ? term(d, 0) : ops[q].key;
    r.key = join_rec(d, &j, n);
    r.m = j.nt;
    r.toff = talloc(d, j.nt);
    for (int64_t t = 0; t < j.nt; t++) {
        int64_t x = T_(d, &ops[0], j.tup[3 * t]), y = T_(d, &ops[1], j.tup[3 * t + 1]);
        int64_t z = op == 14 ? T_(d, &ops[2], j.tup[3 * t + 2]) : 0;
        d->tpool[r.toff + t] = lane_value(op, x, y, z);
    }
    free(j.memo.e);
    free(j.ids.e);
    free(j.tup);
    return r;
}

// every combination's value, row-major (level k = argument k)
static void expand(mdd_t *d, int64_t n, int64_t level, const mval_t *v, int64_t *out, int64_t *pos) {
    if (level == d->naxes) {
        out[(*pos)++] = T_(d, v, d->data[n]);
        return;
    }
    for (int64_t i = 0; i < d->sizes[level]; i++) expand(d, child_at(d, n, level, i), level + 1, v, out, pos);
}

// the number of nonzero combinations under n from level on (memoized per node at its own level)
static int64_t count_nz(mdd_t *d, int64_t n, int64_t level, const mval_t *v, int64_t *cnt) {
    if (level == d->naxes) return T_(d, v, d->data[n]) != 0;
    if (d->lvl[n] > level) return d->sizes[level] * count_nz(d, n, level + 1, v, cnt);
    if (cnt[n] >= 0) return cnt[n];
    int64_t t = 0;
    for (int64_t i = 0; i < d->sizes[level]; i++) t += count_nz(d, d->pool[d->data[n] + i], level + 1, v, cnt);
    cnt[n] = t;
    return t;
}

static void list_nz(mdd_t *d, int64_t n, int64_t level, int64_t prefix, const mval_t *v, int64_t *cnt, int64_t *out,
                    int64_t *pos) {
    if (level == d->naxes) {
        if (T_(d, v, d->data[n]) != 0) out[(*pos)++] = prefix;
        return;
    }
    if (count_nz(d, n, level, v, cnt) == 0) return;
    int64_t s = d->sizes[level];
    for (int64_t i = 0; i < s; i++) list_nz(d, child_at(d, n, level, i), level + 1, prefix * s + i, v, cnt, out, pos);
}

int64_t rt_ic_mdd_run(tensor_t *PROG, tensor_t *ARENA, tensor_t *HDR) {
    tensor_t *all[3] = {PROG, ARENA, HDR};
    for (int i = 0; i < 3; i++) {
        if (all[i]->dtype != 4 || all[i]->rank != 1) rt_error("ic_mdd_run: every argument is a tensor[int64, 1]");
        rt_t_ready(all[i]);
    }
    const int64_t *p = (const int64_t *)PROG->data;
    int64_t *h = (int64_t *)HDR->data, *arena = (int64_t *)ARENA->data, cap = ARENA->shape[0];
    int64_t naxes = h[0];
    if (naxes < 0 || naxes > 62 || HDR->shape[0] < naxes + 8) rt_error("ic_mdd_run: bad header");
    int64_t *tail = h + 1 + naxes;
    int64_t from = tail[0], to = tail[1], query = tail[2], qnode = tail[3], qoff = tail[4];
    mdd_t *d = (mdd_t *)(intptr_t)tail[5];
    if (query == 9) {
        if (d) {
            free(d->lvl), free(d->data), free(d->pool), free(d->uniq), free(d->tpool), free(d->res);
            free(d);
        }
        tail[5] = 0;
        return 0;
    }
    if (!d) {
        d = calloc(1, sizeof(mdd_t));
        if (!d) rt_error("ic_mdd_run: out of memory");
        d->naxes = naxes;
        for (int64_t k = 0; k < naxes; k++) d->sizes[k] = h[1 + k];
        tail[5] = (int64_t)(intptr_t)d;
    }
    int64_t nprog = PROG->shape[0] / 8;
    if (from < 0 || to > nprog || (query && (qnode < 0 || qnode >= to))) rt_error("ic_mdd_run: node out of range");
    if (to > d->rcap) {
        d->rcap = to > 2 * d->rcap ? to : 2 * d->rcap;
        d->res = xrealloc(d->res, (size_t)d->rcap * sizeof(mval_t));
    }
    for (int64_t n = from; n < to; n++) {
        const int64_t *q = p + 8 * n;
        int64_t op = q[0];
        mval_t v = {0, 0, 0, 0};
        if (op == 16) {
            v.key = term(d, 0);
            v.m = 1;
            v.toff = talloc(d, 1);
            d->tpool[v.toff] = q[6];
            v.merged = 1;
        } else if (op == 17) {  // argument k: ids 0..size-1 at level k, its values as the table
            int64_t k = -1;
            for (int64_t j = 0; j < naxes; j++)
                if (q[4] == ((int64_t)1 << j)) k = j;
            if (k < 0 || q[5] + d->sizes[k] > cap) rt_error("ic_mdd_run: a bad leaf");
            int64_t s = d->sizes[k];
            int64_t ch[64], *chp = s <= 64 ? ch : malloc((size_t)s * sizeof(int64_t));
            if (!chp) rt_error("ic_mdd_run: out of memory");
            for (int64_t i = 0; i < s; i++) chp[i] = term(d, i);
            v.key = mk(d, k, chp, 0);
            if (chp != ch) free(chp);
            v.m = s;
            v.toff = talloc(d, s);
            memcpy(d->tpool + v.toff, arena + q[5], (size_t)s * sizeof(int64_t));
            if (s == 1) v.key = term(d, 0);
        } else if (op == 20) {  // a table read: the same key, each id's value looked up
            int64_t a = q[1], toff = q[6], tl = q[7];
            if (a < 0 || a >= n) rt_error("ic_mdd_run: an operand after its node");
            if (toff < 0 || toff + tl > cap) rt_error("ic_mdd_run: the arena is too short");
            mval_t x = d->res[a];
            v.key = x.key;
            v.m = x.m;
            v.toff = talloc(d, x.m);
            for (int64_t i = 0; i < x.m; i++) {
                int64_t ix = d->tpool[x.toff + i];
                if (ix < 0 || ix >= tl) table_range(ix, tl);
                d->tpool[v.toff + i] = arena[toff + ix];
            }
            v.merged = 0;  // (equal values now: merged before a join)
        } else {
            int64_t a = q[1], b = q[2], c = q[3];
            if (a < 0 || a >= n || b < 0 || b >= n || ((op == 14 || op == 19) && (c < 0 || c >= n)))
                rt_error("ic_mdd_run: an operand after its node");
            int64_t o = op == 19 ? 14 : op;
            mval_t z = {0, 0, 0, 0};
            v = op_mval(d, o, d->res[a], d->res[b], o == 14 ? d->res[c] : z);
        }
        d->res[n] = v;
    }
    if (query == 0) return 0;
    mval_t *v = &d->res[qnode];
    if (query == 1) {
        int nz = 0, z = 0;
        for (int64_t i = 0; i < v->m; i++) {
            if (d->tpool[v->toff + i] != 0) nz = 1;
            else z = 1;
        }
        return nz && z ? 2 : nz;
    }
    int64_t total = 1;
    for (int64_t k = 0; k < naxes; k++) total *= d->sizes[k];
    int64_t key = v->m == 1 ? term(d, 0) : v->key;
    int64_t pos = 0, ret = 0;
    int64_t *cnt = 0;
    if (query == 3 || query == 4) {
        cnt = malloc((size_t)(d->nn ? d->nn : 1) * sizeof(int64_t));
        if (!cnt) rt_error("ic_mdd_run: out of memory");
        for (int64_t i = 0; i < d->nn; i++) cnt[i] = -1;
    }
    if (query == 2) {
        if (qoff < 0 || qoff + total > cap) rt_error("ic_mdd_run: the arena is too short");
        expand(d, key, 0, v, arena + qoff, &pos);
        ret = total;
    } else if (query == 3) {
        ret = count_nz(d, key, 0, v, cnt);
    } else if (query == 4) {
        int64_t m = count_nz(d, key, 0, v, cnt);
        if (qoff < 0 || qoff + m > cap) rt_error("ic_mdd_run: the arena is too short");
        list_nz(d, key, 0, 0, v, cnt, arena + qoff, &pos);
        ret = m;
    } else {
        rt_error("ic_mdd_run: unknown query");
    }
    free(cnt);
    return ret;
}
