// Packed trit vectors (tvec) for compiled tern programs; linked next to rt.c.
//
// (p, n) bit-pair encoding: bit i of p is set where trit i is +, of n where it
// is -; 0 is (0, 0) and (1, 1) is never produced. Each plane is words(len) = ceil(len / 64)
// 64-bit words (at least one), stored right after the header in the same allocation (see
// tvec_new): a vector of up to 64 trits is 48 bytes (64 with the collector's rounding; the old
// layout, two separate 128-trit-padded planes, took 112). Every op runs NEON over pairs of
// words (128 trits at a time) and handles an odd last word with scalar 64-bit code:
//   a & b (min): p = a.p & b.p, n = a.n | b.n
//   a | b (max): p = a.p | b.p, n = a.n & b.n
//   -a:          swap the plane pointers (the planes are shared, see "copy-on-write" below)
//   rot a:       p = ~(a.p | a.n) (tail bits cleared), n = a.p
//   a == b:      true (+1) iff (a.p ^ b.p) | (a.n ^ b.n) is zero over the live bits
//   a[lo..hi]:   shift each plane right by lo, two 64-bit words per NEON op (rt_tvec_slice)
//   GF(3) add / sub / mul, consensus, accept, matches: plane formulas, see "GF(3) and the trit algebra"
// Padding bits past len (in the last word) are always zero. Semantics and printing must match
// tern/tvec.py; tests/test_tvec.py and tests/test_tvec_slicing.py check that differentially.
//
// Copy-on-write. tvecs are values: `v[i] = t` changes only v, never another variable that holds
// (or shares planes with) the same tvec. rt_tvec_set copies the planes unless `unique` is set,
// sets it on the copy and returns it; the compiler stores the result back into v. `unique` means
// "v's variable cell is the only reference to this tvec and to its planes": every load of v that
// may keep a reference clears it (tern/compiler.py tvec_borrows), so a loop of writes copies
// once and then writes in place. Only rt_tvec_set sets it; every other tvec starts with 0.

#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int64_t len; uint64_t *p, *n; int64_t unique; } tvec_t;  // unique: offset 24 (compiler.py)
typedef struct { int64_t len, cap; int64_t *items; } list_t;  // must match rt.c

void rt_error(const char *msg);
void *rt_alloc(size_t n);                // tern/rt_gc.c: zeroed, scanned
void *rt_alloc_atomic_zeroed(size_t n);  // zeroed, never scanned
list_t *rt_list_new(void);
void rt_list_push(list_t *l, int64_t v);

static char errbuf[160];

static int64_t words(int64_t len) { return (len + 63) >> 6; }  // live 64-bit words per plane

static uint64_t tail_mask(int64_t len) {  // the live bits of the last word
    return len & 63 ? (1ULL << (len & 63)) - 1 : ~0ULL;
}

// One allocation: the header, then plane p, then plane n. Its only pointers point into itself,
// so it is atomic (never scanned: plane bits can't pose as pointers). A tvec sharing another's
// planes (rt_tvec_neg) has a separate, scanned header whose interior pointers keep them alive.
static tvec_t *tvec_new(int64_t len) {
    int64_t w = words(len) ? words(len) : 1;  // (an empty vector keeps valid plane pointers)
    tvec_t *v = rt_alloc_atomic_zeroed(sizeof *v + 2 * w * sizeof(uint64_t));
    v->len = len;
    v->p = (uint64_t *)(v + 1);
    v->n = v->p + w;
    return v;
}

static void set_trit(tvec_t *v, int64_t i, int64_t t) {
    if (t > 0) v->p[i >> 6] |= 1ULL << (i & 63);
    if (t < 0) v->n[i >> 6] |= 1ULL << (i & 63);
}

static int64_t get_trit(const tvec_t *v, int64_t i) {
    return (int64_t)((v->p[i >> 6] >> (i & 63)) & 1) - (int64_t)((v->n[i >> 6] >> (i & 63)) & 1);
}

tvec_t *rt_tvec(const list_t *l) {
    tvec_t *v = tvec_new(l->len);
    for (int64_t i = 0; i < l->len; i++) set_trit(v, i, l->items[i]);
    return v;
}

tvec_t *rt_tvec_of(int64_t x) {  // 40 balanced digits, least significant first
    tvec_t *v = tvec_new(40);
    __int128 a = x;
    for (int i = 0; i < 40; i++) {
        int r = (int)(((a % 3) + 3) % 3);
        if (r == 2) r = -1;
        set_trit(v, i, r);
        a = (a - r) / 3;
    }
    return v;
}

tvec_t *rt_tvec_zeros(int64_t len) {
    if (len < 0) {
        snprintf(errbuf, sizeof errbuf, "tvec_zeros() got a negative length %lld", (long long)len);
        rt_error(errbuf);
    }
    return tvec_new(len);
}

int64_t rt_tvec_len(const tvec_t *v) { return v->len; }

static void check_index(const tvec_t *v, int64_t i);

int64_t rt_tvec_get(const tvec_t *v, int64_t i) {
    check_index(v, i);
    return get_trit(v, i);
}

list_t *rt_tvec_list(const tvec_t *v) {
    list_t *l = rt_list_new();
    for (int64_t i = 0; i < v->len; i++) rt_list_push(l, get_trit(v, i));
    return l;
}

int64_t rt_tvec_int(const tvec_t *v) {  // trit i has weight 3^i; trits past the 40th are dropped
    int64_t top = v->len < 40 ? v->len : 40;
    __int128 x = 0;
    for (int64_t i = top - 1; i >= 0; i--) x = x * 3 + get_trit(v, i);
    return (int64_t)x;
}

// ---- element assignment (copy-on-write) and slicing

static void check_index(const tvec_t *v, int64_t i) {
    if (i < 0 || i >= v->len) {
        snprintf(errbuf, sizeof errbuf, "index %lld out of range for length %lld", (long long)i, (long long)v->len);
        rt_error(errbuf);
    }
}

tvec_t *rt_tvec_set(tvec_t *v, int64_t i, int64_t t) {  // v[i] = t; returns what to store into v
    check_index(v, i);
    if (!v->unique) {
        tvec_t *r = tvec_new(v->len);
        memcpy(r->p, v->p, words(v->len) * sizeof(uint64_t));
        memcpy(r->n, v->n, words(v->len) * sizeof(uint64_t));
        r->unique = 1;
        v = r;
    }
    uint64_t bit = 1ULL << (i & 63);
    int64_t w = i >> 6;
    v->p[w] = (v->p[w] & ~bit) | (t > 0 ? bit : 0);
    v->n[w] = (v->n[w] & ~bit) | (t < 0 ? bit : 0);
    return v;
}

// dst (len bits, words(len) words) = src bits lo .. lo + len - 1. Output word k is
// (src[w + k] >> sh) | (src[w + k + 1] << (64 - sh)) with w = lo / 64, sh = lo % 64: USHL by a
// negative amount shifts right, and by 64 gives 0, so sh = 0 needs no special case.
static void shift_plane(uint64_t *dst, const uint64_t *src, int64_t src_words, int64_t lo, int64_t len) {
    int64_t w = lo >> 6, sh = lo & 63, out_words = words(len), k = 0;
    int64x2_t right = vdupq_n_s64(-sh), left = vdupq_n_s64(64 - sh);
    for (; k + 2 <= out_words && w + k + 2 < src_words; k += 2) {
        uint64x2_t a = vld1q_u64(src + w + k), b = vld1q_u64(src + w + k + 1);
        vst1q_u64(dst + k, vorrq_u64(vshlq_u64(a, right), vshlq_u64(b, left)));
    }
    for (; k < out_words; k++) {  // the last words: don't read past the source planes
        uint64_t a = w + k < src_words ? src[w + k] : 0, b = w + k + 1 < src_words ? src[w + k + 1] : 0;
        dst[k] = sh ? (a >> sh) | (b << (64 - sh)) : a;
    }
    if (out_words) dst[out_words - 1] &= tail_mask(len);  // clear the bits past len (source bits past hi)
}

tvec_t *rt_tvec_slice(const tvec_t *v, int64_t lo, int64_t hi) {  // v[lo..hi], half-open
    if (lo < 0 || lo > hi || hi > v->len) {
        snprintf(errbuf, sizeof errbuf, "slice %lld..%lld out of range for length %lld", (long long)lo, (long long)hi,
                 (long long)v->len);
        rt_error(errbuf);
    }
    tvec_t *r = tvec_new(hi - lo);
    int64_t src_words = words(v->len);
    shift_plane(r->p, v->p, src_words, lo, hi - lo);
    shift_plane(r->n, v->n, src_words, lo, hi - lo);
    return r;
}

// ---- trit-wise logic, 128 trits per NEON op (pairs of words), then an odd last word

static void same_len(const char *op, const tvec_t *a, const tvec_t *b) {
    if (a->len != b->len) {
        snprintf(errbuf, sizeof errbuf, "'%s' on tvecs of lengths %lld and %lld", op, (long long)a->len,
                 (long long)b->len);
        rt_error(errbuf);
    }
}

tvec_t *rt_tvec_and(const tvec_t *a, const tvec_t *b) {  // Kleene AND = min
    same_len("&", a, b);
    tvec_t *r = tvec_new(a->len);
    int64_t w = words(a->len), k = 0;
    for (; k + 2 <= w; k += 2) {
        vst1q_u64(r->p + k, vandq_u64(vld1q_u64(a->p + k), vld1q_u64(b->p + k)));
        vst1q_u64(r->n + k, vorrq_u64(vld1q_u64(a->n + k), vld1q_u64(b->n + k)));
    }
    if (k < w) r->p[k] = a->p[k] & b->p[k], r->n[k] = a->n[k] | b->n[k];
    return r;
}

tvec_t *rt_tvec_or(const tvec_t *a, const tvec_t *b) {  // Kleene OR = max
    same_len("|", a, b);
    tvec_t *r = tvec_new(a->len);
    int64_t w = words(a->len), k = 0;
    for (; k + 2 <= w; k += 2) {
        vst1q_u64(r->p + k, vorrq_u64(vld1q_u64(a->p + k), vld1q_u64(b->p + k)));
        vst1q_u64(r->n + k, vandq_u64(vld1q_u64(a->n + k), vld1q_u64(b->n + k)));
    }
    if (k < w) r->p[k] = a->p[k] | b->p[k], r->n[k] = a->n[k] & b->n[k];
    return r;
}

tvec_t *rt_tvec_neg(const tvec_t *a) {  // swap planes: no per-trit work at all
    tvec_t *r = rt_alloc(sizeof *r);
    r->len = a->len, r->p = a->n, r->n = a->p;
    return r;
}

tvec_t *rt_tvec_rot(const tvec_t *a) {  // - -> 0 -> + -> -: new + = old 0, new - = old +
    tvec_t *r = tvec_new(a->len);
    int64_t w = words(a->len), k = 0;
    for (; k + 2 <= w; k += 2) {
        uint64x2_t p = vld1q_u64(a->p + k), n = vld1q_u64(a->n + k);
        vst1q_u64(r->p + k, veorq_u64(vorrq_u64(p, n), vdupq_n_u64(~0ULL)));
        vst1q_u64(r->n + k, p);
    }
    if (k < w) r->p[k] = ~(a->p[k] | a->n[k]), r->n[k] = a->p[k];
    if (w) r->p[w - 1] &= tail_mask(a->len);  // the padding of new + (old 0) must stay zero
    return r;
}

// ---- whole-vector equality: '+' iff both planes match; lengths must match (as for & |)

static int planes_equal(const tvec_t *a, const tvec_t *b) {
    // Per pair of words: (a.p ^ b.p) | (a.n ^ b.n); stop at the first difference. The last word
    // is compared on its own, masked to the live bits (padding is zero by invariant, but
    // equality must never depend on it).
    int64_t w = words(a->len), k = 0;
    for (; k + 2 < w; k += 2) {
        uint64x2_t d = vorrq_u64(veorq_u64(vld1q_u64(a->p + k), vld1q_u64(b->p + k)),
                                 veorq_u64(vld1q_u64(a->n + k), vld1q_u64(b->n + k)));
        if (vmaxvq_u32(vreinterpretq_u32_u64(d))) return 0;
    }
    for (; k < w; k++) {
        uint64_t d = (a->p[k] ^ b->p[k]) | (a->n[k] ^ b->n[k]);
        if (k == w - 1) d &= tail_mask(a->len);
        if (d) return 0;
    }
    return 1;
}

int64_t rt_tvec_eq(const tvec_t *a, const tvec_t *b) {
    same_len("==", a, b);
    return planes_equal(a, b) ? 1 : -1;
}

int64_t rt_tvec_ne(const tvec_t *a, const tvec_t *b) {
    same_len("!=", a, b);
    return planes_equal(a, b) ? -1 : 1;
}

// ---- GF(3) and the trit algebra, elementwise as plane formulas (tern/tvec.py has the derivation notes;
// tests/test_tvec_gf3.py checks them against the 9-pair trit tables). Each formula is written once with
// the operations as parameters (V_*: NEON on a pair of words, S_*: scalar on the odd last word); every one
// maps (0, 0) x (0, 0) to (0, 0), so the zero padding past len stays zero without a mask.

static void same_len_fn(const char *name, const tvec_t *a, const tvec_t *b) {
    if (a->len != b->len) {
        snprintf(errbuf, sizeof errbuf, "%s() on tvecs of lengths %lld and %lld", name, (long long)a->len,
                 (long long)b->len);
        rt_error(errbuf);
    }
}

#define V_AND(x, y) vandq_u64(x, y)
#define V_OR(x, y) vorrq_u64(x, y)
#define V_XOR(x, y) veorq_u64(x, y)
#define V_BIC(x, y) vbicq_u64(x, y)  // x & ~y
#define S_AND(x, y) ((x) & (y))
#define S_OR(x, y) ((x) | (y))
#define S_XOR(x, y) ((x) ^ (y))
#define S_BIC(x, y) ((x) & ~(y))

// a + b mod 3: u = a.p | b.n;  p = u ^ ((b.p | b.n) & ~a.n),  n = u ^ ((a.p | a.n) & ~b.p)
#define GF3_ADD_P(O) O##_XOR(O##_OR(ap, bn), O##_BIC(O##_OR(bp, bn), an))
#define GF3_ADD_N(O) O##_XOR(O##_OR(ap, bn), O##_BIC(O##_OR(ap, an), bp))
// a - b mod 3 (= a + (-b): b's planes swapped)
#define GF3_SUB_P(O) O##_XOR(O##_OR(ap, bp), O##_BIC(O##_OR(bp, bn), an))
#define GF3_SUB_N(O) O##_XOR(O##_OR(ap, bp), O##_BIC(O##_OR(ap, an), bn))
// a * b: same signs give +, opposite signs -
#define GF3_MUL_P(O) O##_OR(O##_AND(ap, bp), O##_AND(an, bn))
#define GF3_MUL_N(O) O##_OR(O##_AND(ap, bn), O##_AND(an, bp))
// consensus: a where a == b, else 0
#define CONS_P(O) O##_AND(ap, bp)
#define CONS_N(O) O##_AND(an, bn)
// accept (saturating a + b): + where some side is + and none is -, and vice versa
#define ACC_P(O) O##_BIC(O##_OR(ap, bp), O##_OR(an, bn))
#define ACC_N(O) O##_BIC(O##_OR(an, bn), O##_OR(ap, bp))

#define TVEC_PLANE_OP(fname, name, RP, RN)                                                   \
    tvec_t *fname(const tvec_t *a, const tvec_t *b) {                                         \
        same_len_fn(name, a, b);                                                              \
        tvec_t *r = tvec_new(a->len);                                                         \
        int64_t w = words(a->len), k = 0;                                                     \
        for (; k + 2 <= w; k += 2) {                                                          \
            uint64x2_t ap = vld1q_u64(a->p + k), an = vld1q_u64(a->n + k);                    \
            uint64x2_t bp = vld1q_u64(b->p + k), bn = vld1q_u64(b->n + k);                    \
            vst1q_u64(r->p + k, RP(V));                                                       \
            vst1q_u64(r->n + k, RN(V));                                                       \
        }                                                                                     \
        if (k < w) {                                                                          \
            uint64_t ap = a->p[k], an = a->n[k], bp = b->p[k], bn = b->n[k];                  \
            r->p[k] = RP(S);                                                                  \
            r->n[k] = RN(S);                                                                  \
        }                                                                                     \
        return r;                                                                             \
    }

TVEC_PLANE_OP(rt_tvec_gf3_add, "tvec_gf3_add", GF3_ADD_P, GF3_ADD_N)
TVEC_PLANE_OP(rt_tvec_gf3_sub, "tvec_gf3_sub", GF3_SUB_P, GF3_SUB_N)
TVEC_PLANE_OP(rt_tvec_gf3_mul, "tvec_gf3_mul", GF3_MUL_P, GF3_MUL_N)
TVEC_PLANE_OP(rt_tvec_consensus, "tvec_consensus", CONS_P, CONS_N)
TVEC_PLANE_OP(rt_tvec_accept, "tvec_accept", ACC_P, ACC_N)

// tvec_matches(rule, key): +1 (true) iff key equals rule wherever rule is nonzero ('0' = don't care, a TCAM
// row): no bit of (rule.p & ~key.p) | (rule.n & ~key.n); stops at the first mismatching pair of words.
// Doesn't allocate (usable in parallel bodies).
int64_t rt_tvec_matches(const tvec_t *rule, const tvec_t *key) {
    same_len_fn("tvec_matches", rule, key);
    int64_t w = words(rule->len), k = 0;
    for (; k + 2 <= w; k += 2) {
        uint64x2_t d = vorrq_u64(vbicq_u64(vld1q_u64(rule->p + k), vld1q_u64(key->p + k)),
                                 vbicq_u64(vld1q_u64(rule->n + k), vld1q_u64(key->n + k)));
        if (vmaxvq_u32(vreinterpretq_u32_u64(d))) return -1;
    }
    if (k < w && ((rule->p[k] & ~key->p[k]) | (rule->n[k] & ~key->n[k]))) return -1;
    return 1;
}

// ---- reductions

static int64_t popcount(const uint64_t *plane, int64_t len) {
    int64_t total = 0, w = words(len), k = 0;
    for (; k + 2 <= w; k += 2) total += vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(plane + k))));
    if (k < w) total += __builtin_popcountll(plane[k]);
    return total;
}

int64_t rt_tvec_count(const tvec_t *v, int64_t t) {
    int64_t pos = popcount(v->p, v->len), neg = popcount(v->n, v->len);
    return t > 0 ? pos : t < 0 ? neg : v->len - pos - neg;
}

int64_t rt_tvec_all(const tvec_t *v) {  // Kleene AND over the vector; '+' when empty
    if (popcount(v->n, v->len)) return -1;
    return popcount(v->p, v->len) == v->len ? 1 : 0;
}

int64_t rt_tvec_any(const tvec_t *v) {  // Kleene OR over the vector; '-' when empty
    if (popcount(v->p, v->len)) return 1;
    return popcount(v->n, v->len) == v->len ? -1 : 0;
}

// tvec_dot(a, b) = sum a[i] * b[i]: per 128-trit pair of words, same = (a.p & b.p) | (a.n & b.n) and
// opp = (a.p & b.n) | (a.n & b.p) (each OR is of disjoint bits: no (1, 1) trits), byte popcounts
// accumulated pairwise into u16 lanes (<= 16 per lane per chunk, so at most 2048 * 16 = 32768
// per batch); an odd last word is counted with scalar popcounts. Padding bits are zero, so the
// tail needs no mask.
int64_t rt_tvec_dot(const tvec_t *a, const tvec_t *b) {
    if (a->len != b->len) {
        snprintf(errbuf, sizeof errbuf, "tvec_dot() on tvecs of lengths %lld and %lld", (long long)a->len,
                 (long long)b->len);
        rt_error(errbuf);
    }
    int64_t total = 0, w = words(a->len), n = w / 2;
    for (int64_t c0 = 0; c0 < n; c0 += 2048) {
        uint16x8_t same = vdupq_n_u16(0), opp = vdupq_n_u16(0);
        int64_t end = c0 + 2048 < n ? c0 + 2048 : n;
        for (int64_t c = c0; c < end; c++) {
            uint64x2_t ap = vld1q_u64(a->p + 2 * c), an = vld1q_u64(a->n + 2 * c);
            uint64x2_t bp = vld1q_u64(b->p + 2 * c), bn = vld1q_u64(b->n + 2 * c);
            uint64x2_t s = vorrq_u64(vandq_u64(ap, bp), vandq_u64(an, bn));
            uint64x2_t o = vorrq_u64(vandq_u64(ap, bn), vandq_u64(an, bp));
            same = vpadalq_u8(same, vcntq_u8(vreinterpretq_u8_u64(s)));
            opp = vpadalq_u8(opp, vcntq_u8(vreinterpretq_u8_u64(o)));
        }
        total += (int64_t)vaddlvq_u16(same) - (int64_t)vaddlvq_u16(opp);
    }
    if (w & 1) {
        int64_t k = w - 1;
        total += __builtin_popcountll((a->p[k] & b->p[k]) | (a->n[k] & b->n[k]));
        total -= __builtin_popcountll((a->p[k] & b->n[k]) | (a->n[k] & b->p[k]));
    }
    return total;
}

// tvec_hamming(a, b) (positions that differ: (a.p ^ b.p) | (a.n ^ b.n)) and tvec_agree(a, b) (equal and
// nonzero: (a.p & b.p) | (a.n & b.n)): one popcount of a combined plane, accumulated like rt_tvec_dot.
static void fn_same_len(const char *name, const tvec_t *a, const tvec_t *b) {
    if (a->len != b->len) {
        snprintf(errbuf, sizeof errbuf, "%s() on tvecs of lengths %lld and %lld", name, (long long)a->len,
                 (long long)b->len);
        rt_error(errbuf);
    }
}

static int64_t pair_count(const tvec_t *a, const tvec_t *b, int differ) {
    int64_t total = 0, w = words(a->len), n = w / 2;
    for (int64_t c0 = 0; c0 < n; c0 += 2048) {
        uint16x8_t acc = vdupq_n_u16(0);
        int64_t end = c0 + 2048 < n ? c0 + 2048 : n;
        for (int64_t c = c0; c < end; c++) {
            uint64x2_t ap = vld1q_u64(a->p + 2 * c), an = vld1q_u64(a->n + 2 * c);
            uint64x2_t bp = vld1q_u64(b->p + 2 * c), bn = vld1q_u64(b->n + 2 * c);
            uint64x2_t x = differ ? vorrq_u64(veorq_u64(ap, bp), veorq_u64(an, bn))
                                  : vorrq_u64(vandq_u64(ap, bp), vandq_u64(an, bn));
            acc = vpadalq_u8(acc, vcntq_u8(vreinterpretq_u8_u64(x)));
        }
        total += (int64_t)vaddlvq_u16(acc);
    }
    if (w & 1) {
        int64_t k = w - 1;
        total += __builtin_popcountll(differ ? (a->p[k] ^ b->p[k]) | (a->n[k] ^ b->n[k])
                                             : (a->p[k] & b->p[k]) | (a->n[k] & b->n[k]));
    }
    return total;
}

int64_t rt_tvec_hamming(const tvec_t *a, const tvec_t *b) {
    fn_same_len("tvec_hamming", a, b);
    return pair_count(a, b, 1);
}

int64_t rt_tvec_agree(const tvec_t *a, const tvec_t *b) {
    fn_same_len("tvec_agree", a, b);
    return pair_count(a, b, 0);
}

int64_t rt_tvec_sum(const tvec_t *v) { return popcount(v->p, v->len) - popcount(v->n, v->len); }

int64_t rt_tvec_find(const tvec_t *v, int64_t t) {  // first index of trit t, or -1; a word at a time
    int64_t w = words(v->len);
    for (int64_t k = 0; k < w; k++) {
        uint64_t bits = t > 0 ? v->p[k] : t < 0 ? v->n[k] : ~(v->p[k] | v->n[k]);
        if (k == w - 1) bits &= tail_mask(v->len);
        if (bits) return k * 64 + __builtin_ctzll(bits);
    }
    return -1;
}

// ---- building: concatenation, repetition, reversal, cyclic rotation (whole words, no per-trit loops)

// dst bits off .. off + len - 1 |= src bits 0 .. len - 1 (dst has room; bits of src past len are ignored, so
// src may be dst itself as long as off >= len: rt_tvec_repeat doubles in place). Source word j lands in
// dst words off / 64 + j and the next one; the last source word is masked to its live bits *after* it is
// read, which for src == dst may be after earlier iterations ORed into it.
static void or_shifted(uint64_t *dst, int64_t dst_len, const uint64_t *src, int64_t len, int64_t off) {
    int64_t sw = words(len), dw = words(dst_len), w = off >> 6, sh = off & 63;
    for (int64_t j = 0; j < sw; j++) {
        uint64_t x = src[j];
        if (j == sw - 1) x &= tail_mask(len);
        dst[w + j] |= x << sh;
        if (sh && w + j + 1 < dw) dst[w + j + 1] |= x >> (64 - sh);
    }
}

tvec_t *rt_tvec_concat(const tvec_t *a, const tvec_t *b) {
    tvec_t *r = tvec_new(a->len + b->len);
    memcpy(r->p, a->p, words(a->len) * sizeof(uint64_t));
    memcpy(r->n, a->n, words(a->len) * sizeof(uint64_t));
    or_shifted(r->p, r->len, b->p, b->len, a->len);
    or_shifted(r->n, r->len, b->n, b->len, a->len);
    return r;
}

#define TVEC_MAX_LEN 6078832729528464400LL  // INT_MAX: tern ints are 40 trits

tvec_t *rt_tvec_repeat(const tvec_t *v, int64_t k) {  // v k times: one copy, then double the filled prefix
    if (k < 0) {
        snprintf(errbuf, sizeof errbuf, "tvec_repeat() got a negative count %lld", (long long)k);
        rt_error(errbuf);
    }
    if (v->len && k > TVEC_MAX_LEN / v->len) rt_error("tvec_repeat() result is too long");
    tvec_t *r = tvec_new(v->len * k);
    if (!r->len) return r;
    memcpy(r->p, v->p, words(v->len) * sizeof(uint64_t));
    memcpy(r->n, v->n, words(v->len) * sizeof(uint64_t));
    for (int64_t m = 1; m < k;) {  // m copies filled; add min(m, k - m) more
        int64_t c = m < k - m ? m : k - m;
        or_shifted(r->p, r->len, r->p, c * v->len, m * v->len);
        or_shifted(r->n, r->len, r->n, c * v->len, m * v->len);
        m += c;
    }
    return r;
}

// Reverse a plane: word k of the result is the bit-reversed word W-1-k, which puts the trits at the top of
// the W*64 bits; then shift right in place by the padding (shift_plane reads ahead of what it writes).
static inline uint64_t bit_reverse(uint64_t x) {
#if defined(__has_builtin) && __has_builtin(__builtin_bitreverse64)
    return __builtin_bitreverse64(x);  // one RBIT on ARM64
#else
    x = (x >> 1 & 0x5555555555555555ULL) | (x & 0x5555555555555555ULL) << 1;
    x = (x >> 2 & 0x3333333333333333ULL) | (x & 0x3333333333333333ULL) << 2;
    x = (x >> 4 & 0x0F0F0F0F0F0F0F0FULL) | (x & 0x0F0F0F0F0F0F0F0FULL) << 4;
    return __builtin_bswap64(x);
#endif
}

static void reverse_plane(uint64_t *dst, const uint64_t *src, int64_t len) {
    int64_t w = words(len);
    for (int64_t k = 0; k < w; k++) dst[k] = bit_reverse(src[w - 1 - k]);
    shift_plane(dst, dst, w, w * 64 - len, len);
}

tvec_t *rt_tvec_reverse(const tvec_t *v) {
    tvec_t *r = tvec_new(v->len);
    if (v->len) reverse_plane(r->p, v->p, v->len), reverse_plane(r->n, v->n, v->len);
    return r;
}

// result[i] = v[(i + k) mod len]: v[k..len] shifted down to 0, then v[0..k] ORed in at len - k.
static tvec_t *rotate_left(const tvec_t *v, int64_t k) {
    tvec_t *r = tvec_new(v->len);
    if (!v->len) return r;
    k %= v->len;
    if (k < 0) k += v->len;
    int64_t w = words(v->len);
    shift_plane(r->p, v->p, w, k, v->len - k);
    shift_plane(r->n, v->n, w, k, v->len - k);
    if (k) {
        or_shifted(r->p, v->len, v->p, k, v->len - k);
        or_shifted(r->n, v->len, v->n, k, v->len - k);
    }
    return r;
}

tvec_t *rt_tvec_rotl(const tvec_t *v, int64_t k) { return rotate_left(v, k); }

tvec_t *rt_tvec_rotr(const tvec_t *v, int64_t k) {
    if (!v->len) return tvec_new(0);
    k %= v->len;  // (before negating: k may be INT64_MIN)
    return rotate_left(v, -k);
}

// ---- printing: <tvec LEN:digits> with index 0 first, capped at 64 digits then "..."

void rt_print_tvec(const tvec_t *v) {
    int64_t shown = v->len < 64 ? v->len : 64;
    printf("<tvec %lld:", (long long)v->len);
    for (int64_t i = 0; i < shown; i++) {
        int64_t t = get_trit(v, i);
        putchar(t > 0 ? '+' : t < 0 ? '-' : '0');
    }
    printf("%s>", v->len > shown ? "..." : "");
}
