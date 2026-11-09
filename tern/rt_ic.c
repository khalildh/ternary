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

#include <stdint.h>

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
