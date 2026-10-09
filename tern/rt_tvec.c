// Packed trit vectors (tvec) for compiled tern programs; linked next to rt.c.
//
// (p, n) bit-pair encoding: bit i of p is set where trit i is +, of n where it
// is -; 0 is (0, 0) and (1, 1) is never produced. Planes are allocated in whole
// 128-bit chunks so every op is a NEON loop over 128 trits at a time:
//   a & b (min): p = a.p & b.p, n = a.n | b.n
//   a | b (max): p = a.p | b.p, n = a.n & b.n
//   -a:          swap the plane pointers (the planes are shared, see "copy-on-write" below)
//   rot a:       p = ~(a.p | a.n) (tail bits cleared), n = a.p
//   a == b:      true (+1) iff (a.p ^ b.p) | (a.n ^ b.n) is zero over the live bits
//   a[lo..hi]:   shift each plane right by lo, two 64-bit words per NEON op (rt_tvec_slice)
// Padding bits past len are always zero. Semantics and printing must match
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

typedef struct { int64_t len; uint64_t *p, *n; int64_t unique; } tvec_t;  // unique: offset 24 (compiler.py)
typedef struct { int64_t len, cap; int64_t *items; } list_t;  // must match rt.c

void rt_error(const char *msg);
void *rt_alloc(size_t n);                // tern/rt_gc.c: zeroed, scanned
void *rt_alloc_atomic_zeroed(size_t n);  // zeroed, never scanned
list_t *rt_list_new(void);
void rt_list_push(list_t *l, int64_t v);

static char errbuf[160];

static int64_t chunks(int64_t len) { return (len + 127) / 128; }

static tvec_t *tvec_new(int64_t len) {
    tvec_t *v = rt_alloc(sizeof *v);
    int64_t words = 2 * (chunks(len) ? chunks(len) : 1);
    v->len = len;
    v->p = rt_alloc_atomic_zeroed(words * sizeof(uint64_t));
    v->n = rt_alloc_atomic_zeroed(words * sizeof(uint64_t));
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
        for (int64_t c = 0; c < chunks(v->len); c++) {
            vst1q_u64(r->p + 2 * c, vld1q_u64(v->p + 2 * c));
            vst1q_u64(r->n + 2 * c, vld1q_u64(v->n + 2 * c));
        }
        r->unique = 1;
        v = r;
    }
    uint64_t bit = 1ULL << (i & 63);
    int64_t w = i >> 6;
    v->p[w] = (v->p[w] & ~bit) | (t > 0 ? bit : 0);
    v->n[w] = (v->n[w] & ~bit) | (t < 0 ? bit : 0);
    return v;
}

static uint64x2_t chunk_mask(int64_t len, int64_t c);

// dst (len bits, 2 * chunks(len) words) = src bits lo .. lo + len - 1. Output word k is
// (src[w + k] >> sh) | (src[w + k + 1] << (64 - sh)) with w = lo / 64, sh = lo % 64: USHL by a
// negative amount shifts right, and by 64 gives 0, so sh = 0 needs no special case.
static void shift_plane(uint64_t *dst, const uint64_t *src, int64_t src_words, int64_t lo, int64_t len) {
    int64_t w = lo >> 6, sh = lo & 63, out_words = 2 * chunks(len), k = 0;
    int64x2_t right = vdupq_n_s64(-sh), left = vdupq_n_s64(64 - sh);
    for (; k + 2 <= out_words && w + k + 2 < src_words; k += 2) {
        uint64x2_t a = vld1q_u64(src + w + k), b = vld1q_u64(src + w + k + 1);
        vst1q_u64(dst + k, vorrq_u64(vshlq_u64(a, right), vshlq_u64(b, left)));
    }
    for (; k < out_words; k++) {  // the last words: don't read past the source planes
        uint64_t a = w + k < src_words ? src[w + k] : 0, b = w + k + 1 < src_words ? src[w + k + 1] : 0;
        dst[k] = sh ? (a >> sh) | (b << (64 - sh)) : a;
    }
    if (out_words) {  // clear the bits past len (live source bits past hi were shifted in)
        int64_t c = chunks(len) - 1;
        vst1q_u64(dst + 2 * c, vandq_u64(vld1q_u64(dst + 2 * c), chunk_mask(len, c)));
    }
}

tvec_t *rt_tvec_slice(const tvec_t *v, int64_t lo, int64_t hi) {  // v[lo..hi], half-open
    if (lo < 0 || lo > hi || hi > v->len) {
        snprintf(errbuf, sizeof errbuf, "slice %lld..%lld out of range for length %lld", (long long)lo, (long long)hi,
                 (long long)v->len);
        rt_error(errbuf);
    }
    tvec_t *r = tvec_new(hi - lo);
    int64_t src_words = 2 * chunks(v->len);
    shift_plane(r->p, v->p, src_words, lo, hi - lo);
    shift_plane(r->n, v->n, src_words, lo, hi - lo);
    return r;
}

// ---- trit-wise logic, 128 trits per NEON op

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
    for (int64_t c = 0; c < chunks(a->len); c++) {
        vst1q_u64(r->p + 2 * c, vandq_u64(vld1q_u64(a->p + 2 * c), vld1q_u64(b->p + 2 * c)));
        vst1q_u64(r->n + 2 * c, vorrq_u64(vld1q_u64(a->n + 2 * c), vld1q_u64(b->n + 2 * c)));
    }
    return r;
}

tvec_t *rt_tvec_or(const tvec_t *a, const tvec_t *b) {  // Kleene OR = max
    same_len("|", a, b);
    tvec_t *r = tvec_new(a->len);
    for (int64_t c = 0; c < chunks(a->len); c++) {
        vst1q_u64(r->p + 2 * c, vorrq_u64(vld1q_u64(a->p + 2 * c), vld1q_u64(b->p + 2 * c)));
        vst1q_u64(r->n + 2 * c, vandq_u64(vld1q_u64(a->n + 2 * c), vld1q_u64(b->n + 2 * c)));
    }
    return r;
}

tvec_t *rt_tvec_neg(const tvec_t *a) {  // swap planes: no per-trit work at all
    tvec_t *r = rt_alloc(sizeof *r);
    r->len = a->len, r->p = a->n, r->n = a->p;
    return r;
}

static uint64x2_t chunk_mask(int64_t len, int64_t c) {  // live bits of chunk c (clears the last chunk's padding)
    if (c != chunks(len) - 1 || len % 128 == 0) return vdupq_n_u64(~0ULL);
    int64_t bits = len % 128;
    uint64_t lo = bits >= 64 ? ~0ULL : (1ULL << bits) - 1;
    uint64_t hi = bits > 64 ? (1ULL << (bits - 64)) - 1 : 0;
    return vcombine_u64(vcreate_u64(lo), vcreate_u64(hi));
}

tvec_t *rt_tvec_rot(const tvec_t *a) {  // - -> 0 -> + -> -: new + = old 0, new - = old +
    tvec_t *r = tvec_new(a->len);
    for (int64_t c = 0; c < chunks(a->len); c++) {
        uint64x2_t p = vld1q_u64(a->p + 2 * c), n = vld1q_u64(a->n + 2 * c);
        uint64x2_t mask = chunk_mask(a->len, c);
        vst1q_u64(r->p + 2 * c, vbicq_u64(mask, vorrq_u64(p, n)));
        vst1q_u64(r->n + 2 * c, p);
    }
    return r;
}

// ---- whole-vector equality: '+' iff both planes match; lengths must match (as for & |)

static int planes_equal(const tvec_t *a, const tvec_t *b) {
    // Per chunk: (a.p ^ b.p) | (a.n ^ b.n), masked to the live bits (padding is zero by
    // invariant, but equality must never depend on it); stop at the first difference.
    for (int64_t c = 0; c < chunks(a->len); c++) {
        uint64x2_t d = vorrq_u64(veorq_u64(vld1q_u64(a->p + 2 * c), vld1q_u64(b->p + 2 * c)),
                                 veorq_u64(vld1q_u64(a->n + 2 * c), vld1q_u64(b->n + 2 * c)));
        d = vandq_u64(d, chunk_mask(a->len, c));
        if (vmaxvq_u32(vreinterpretq_u32_u64(d))) return 0;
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

// ---- reductions

static int64_t popcount(const uint64_t *plane, int64_t len) {
    int64_t total = 0;
    for (int64_t c = 0; c < chunks(len); c++)
        total += vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(plane + 2 * c))));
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

// tvec_dot(a, b) = sum a[i] * b[i]: per 128-trit chunk, same = (a.p & b.p) | (a.n & b.n) and
// opp = (a.p & b.n) | (a.n & b.p) (each OR is of disjoint bits: no (1, 1) trits), byte popcounts
// accumulated pairwise into u16 lanes (<= 16 per lane per chunk, so at most 2048 * 16 = 32768
// per batch). Padding bits are zero, so the tail needs no mask.
int64_t rt_tvec_dot(const tvec_t *a, const tvec_t *b) {
    if (a->len != b->len) {
        snprintf(errbuf, sizeof errbuf, "tvec_dot() on tvecs of lengths %lld and %lld", (long long)a->len,
                 (long long)b->len);
        rt_error(errbuf);
    }
    int64_t total = 0, n = chunks(a->len);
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
    return total;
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
