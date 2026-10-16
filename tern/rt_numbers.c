// Software numbers for compiled tern programs: tfloat (m x 3^e), rational (p/q)
// and decimal (m x 10^e); linked next to rt.c.
//
// Semantics and printing must match tern/numbers.py exactly; the differential
// tests in tests/test_compile_numbers.py check that. Like the interpreter, every
// operation computes the exact result as a fraction of arbitrary-precision
// integers and rounds it once into the result type. The bignum below is a small
// sign-magnitude integer with 32-bit limbs (schoolbook multiply, Knuth division);
// values are immutable and never freed, like the other boxed runtime values.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void rt_error(const char *msg);

static char errbuf[256];

// Garbage-collected allocation (tern/rt_gc.c).
void *rt_alloc(size_t);
void *rt_alloc_atomic(size_t);
void *rt_alloc_atomic_zeroed(size_t);

// ------------------------------------------------------------ bignum

typedef struct { uint32_t *d; int32_t len; int32_t neg; } big;  // |value| = d[0..len), no leading zero limbs

static big balloc(int n) {
    big r = { rt_alloc_atomic_zeroed((size_t)(n > 0 ? n : 1) * sizeof(uint32_t)), n, 0 };  // limbs hold no pointers
    if (!r.d) rt_error("out of memory");
    return r;
}

static void bnorm(big *a) {
    while (a->len && !a->d[a->len - 1]) a->len--;
    if (!a->len) a->neg = 0;
}

static big bu64(uint64_t v) {
    big r = balloc(2);
    r.d[0] = (uint32_t)v, r.d[1] = (uint32_t)(v >> 32);
    bnorm(&r);
    return r;
}

static big bi64(int64_t v) {
    big r = bu64(v < 0 ? -(uint64_t)v : (uint64_t)v);
    r.neg = v < 0 && r.len;
    return r;
}

static int biszero(const big *a) { return a->len == 0; }

static int mcmp(const big *a, const big *b) {  // compare magnitudes
    if (a->len != b->len) return a->len < b->len ? -1 : 1;
    for (int i = a->len - 1; i >= 0; i--)
        if (a->d[i] != b->d[i]) return a->d[i] < b->d[i] ? -1 : 1;
    return 0;
}

static big madd(const big *a, const big *b) {
    if (a->len < b->len) { const big *t = a; a = b; b = t; }
    big r = balloc(a->len + 1);
    uint64_t c = 0;
    for (int i = 0; i < a->len; i++) {
        c += (uint64_t)a->d[i] + (i < b->len ? b->d[i] : 0);
        r.d[i] = (uint32_t)c, c >>= 32;
    }
    r.d[a->len] = (uint32_t)c;
    bnorm(&r);
    return r;
}

static big msub(const big *a, const big *b) {  // |a| >= |b|
    big r = balloc(a->len);
    int64_t c = 0;
    for (int i = 0; i < a->len; i++) {
        c += (int64_t)a->d[i] - (i < b->len ? b->d[i] : 0);
        r.d[i] = (uint32_t)c, c >>= 32;
    }
    bnorm(&r);
    return r;
}

static big bneg(big a) { a.neg = !a.neg && a.len; return a; }
static big babs(big a) { a.neg = 0; return a; }

static big badd(const big *a, const big *b) {
    big r;
    if (a->neg == b->neg) {
        r = madd(a, b);
        r.neg = a->neg && r.len;
    } else if (mcmp(a, b) >= 0) {
        r = msub(a, b);
        r.neg = a->neg && r.len;
    } else {
        r = msub(b, a);
        r.neg = b->neg && r.len;
    }
    return r;
}

static big bsub(const big *a, const big *b) { big nb = bneg(*b); return badd(a, &nb); }

static big bmul(const big *a, const big *b) {
    if (!a->len || !b->len) return balloc(0);
    big r = balloc(a->len + b->len);
    for (int i = 0; i < a->len; i++) {
        uint64_t c = 0, x = a->d[i];
        for (int j = 0; j < b->len; j++) {
            c += x * b->d[j] + r.d[i + j];
            r.d[i + j] = (uint32_t)c, c >>= 32;
        }
        r.d[i + b->len] = (uint32_t)c;
    }
    r.neg = a->neg != b->neg;
    bnorm(&r);
    return r;
}

static big bmul_small(const big *a, uint32_t m) {
    big r = balloc(a->len + 1);
    uint64_t c = 0;
    for (int i = 0; i < a->len; i++) {
        c += (uint64_t)a->d[i] * m;
        r.d[i] = (uint32_t)c, c >>= 32;
    }
    r.d[a->len] = (uint32_t)c;
    r.neg = a->neg;
    bnorm(&r);
    return r;
}

static uint32_t mdiv_small(const big *a, uint32_t m, big *q) {  // q = |a| / m, returns |a| % m
    big r = balloc(a->len);
    uint64_t rem = 0;
    for (int i = a->len - 1; i >= 0; i--) {
        uint64_t cur = (rem << 32) | a->d[i];
        r.d[i] = (uint32_t)(cur / m), rem = cur % m;
    }
    bnorm(&r);
    if (q) *q = r;
    return (uint32_t)rem;
}

static int nlz32(uint32_t x) { return x ? __builtin_clz(x) : 32; }

static int64_t bbitlen(const big *a) {
    return a->len ? 32 * (int64_t)a->len - nlz32(a->d[a->len - 1]) : 0;
}

static big bshl(const big *a, int64_t k) {  // |a| << k
    if (!a->len) return balloc(0);
    int64_t w = k / 32, s = k % 32;
    big r = balloc((int)(a->len + w + 1));
    for (int i = 0; i < a->len; i++) {
        uint64_t v = (uint64_t)a->d[i] << s;
        r.d[i + w] |= (uint32_t)v;
        r.d[i + w + 1] |= (uint32_t)(v >> 32);
    }
    bnorm(&r);
    return r;
}

// Knuth algorithm D on magnitudes: q = |u| / |v|, r = |u| % |v| (v nonzero).
static void mdivmod(const big *u, const big *v, big *q, big *r) {
    if (mcmp(u, v) < 0) {
        if (q) *q = balloc(0);
        if (r) { *r = *u; r->neg = 0; }
        return;
    }
    if (v->len == 1) {
        uint32_t rem = mdiv_small(u, v->d[0], q);
        if (r) *r = bu64(rem);
        return;
    }
    int n = v->len, m = u->len - n, s = nlz32(v->d[n - 1]);
    uint32_t *vn = calloc(n, 4), *un = calloc(u->len + 1, 4);
    for (int i = n - 1; i > 0; i--) vn[i] = (v->d[i] << s) | (s ? (uint32_t)((uint64_t)v->d[i - 1] >> (32 - s)) : 0);
    vn[0] = v->d[0] << s;
    un[u->len] = s ? (uint32_t)((uint64_t)u->d[u->len - 1] >> (32 - s)) : 0;
    for (int i = u->len - 1; i > 0; i--) un[i] = (u->d[i] << s) | (s ? (uint32_t)((uint64_t)u->d[i - 1] >> (32 - s)) : 0);
    un[0] = u->d[0] << s;
    big qq = balloc(m + 1);
    const uint64_t B = 1ULL << 32;
    for (int j = m; j >= 0; j--) {
        uint64_t num = ((uint64_t)un[j + n] << 32) | un[j + n - 1];
        uint64_t qhat = num / vn[n - 1], rhat = num % vn[n - 1];
        while (qhat >= B || qhat * vn[n - 2] > ((rhat << 32) | un[j + n - 2])) {
            qhat--, rhat += vn[n - 1];
            if (rhat >= B) break;
        }
        int64_t borrow = 0, t;
        for (int i = 0; i < n; i++) {
            uint64_t p = qhat * vn[i];
            t = (int64_t)un[i + j] - borrow - (int64_t)(p & 0xFFFFFFFF);
            un[i + j] = (uint32_t)t;
            borrow = (int64_t)(p >> 32) - (t >> 32);
        }
        t = (int64_t)un[j + n] - borrow;
        un[j + n] = (uint32_t)t;
        if (t < 0) {  // qhat was one too large: add v back
            qhat--;
            uint64_t c = 0;
            for (int i = 0; i < n; i++) {
                c += (uint64_t)un[i + j] + vn[i];
                un[i + j] = (uint32_t)c, c >>= 32;
            }
            un[j + n] += (uint32_t)c;
        }
        qq.d[j] = (uint32_t)qhat;
    }
    bnorm(&qq);
    if (q) *q = qq;
    if (r) {
        big rr = balloc(n);
        for (int i = 0; i < n; i++) rr.d[i] = (un[i] >> s) | (s ? (uint32_t)((uint64_t)un[i + 1] << (32 - s)) : 0);
        bnorm(&rr);
        *r = rr;
    }
    free(vn), free(un);
}

// Bignums kept in C statics must not live in the collected heap: the collector only scans the
// stack and tern's globals, so copy their limbs into plain malloc'd memory (never freed).
static big pin(big a) {
    uint32_t *d = malloc((size_t)(a.len > 0 ? a.len : 1) * sizeof(uint32_t));
    if (!d) rt_error("out of memory");
    if (a.len) memcpy(d, a.d, (size_t)a.len * sizeof(uint32_t));
    a.d = d;
    return a;
}

static big bpow(uint32_t base, int64_t k) {  // base^k, k >= 0; cached for 3 and 10
    static big cache[2][64];
    static int have[2][64];
    int c = base == 3 ? 0 : base == 10 ? 1 : -1;
    if (c >= 0 && k < 64 && have[c][k]) return cache[c][k];
    big r = bu64(1), b = bu64(base);
    for (int64_t e = k; e; e >>= 1) {
        if (e & 1) r = bmul(&r, &b);
        if (e > 1) b = bmul(&b, &b);
    }
    if (c >= 0 && k < 64) cache[c][k] = pin(r), have[c][k] = 1;
    return r;
}

// Top 62 bits of |x| >> shift (shift >= 0), as an integer.
static int64_t top62(const uint32_t *x, int len, int64_t shift) {
    uint64_t v = 0;
    for (int64_t bit = 61; bit >= 0; bit--) {  // simple and only O(62) per Lehmer step
        int64_t k = shift + bit;
        int64_t limb = k / 32;
        if (limb < len && ((x[limb] >> (k % 32)) & 1)) v |= 1ULL << bit;
    }
    return (int64_t)v;
}

// out = |A*u + B*v| over n limbs (the caller knows the value is >= 0 and fits); returns its length.
static int lincomb(uint32_t *out, int64_t A, const uint32_t *u, int64_t B, const uint32_t *v, int n) {
    __int128 acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (__int128)A * u[i] + (__int128)B * v[i];
        out[i] = (uint32_t)acc;
        acc >>= 32;  // arithmetic shift: carries and borrows
    }
    while (n && !out[n - 1]) n--;
    return n;
}

// gcd(|a|, |b|): Lehmer's algorithm (Knuth 4.5.2, algorithm L) on the leading 62 bits, so most
// steps are word operations plus one linear pass instead of a full division (plain Euclid is
// quadratic in the number of steps times the length, which made big rationals slow).
static big bgcd(big a, big b) {
    a.neg = b.neg = 0;
    if (mcmp(&a, &b) < 0) { big t = a; a = b; b = t; }
    if (!b.len) return a;
    int n = a.len;
    uint32_t *u = calloc(n + 1, 4), *v = calloc(n + 1, 4), *t = calloc(n + 1, 4), *w = calloc(n + 1, 4);
    if (!u || !v || !t || !w) rt_error("out of memory");
    memcpy(u, a.d, (size_t)a.len * 4), memcpy(v, b.d, (size_t)b.len * 4);
    int ul = a.len, vl = b.len;
    while (vl > 2) {  // u >= v > 2^64
        big U = { u, ul, 0 };
        int64_t shift = bbitlen(&U) - 62;
        if (shift < 0) shift = 0;
        __int128 x = top62(u, ul, shift), y = top62(v, vl, shift), A = 1, B = 0, C = 0, D = 1;
        for (;;) {
            if (y + C == 0 || y + D == 0) break;
            __int128 q = (x + A) / (y + C);
            if (q != (x + B) / (y + D)) break;
            __int128 T = A - q * C; A = C; C = T;
            T = B - q * D; B = D; D = T;
            T = x - q * y; x = y; y = T;
        }
        if (B == 0) {  // no progress on the leading digits: one full division step
            big V = { v, vl, 0 }, r;
            mdivmod(&U, &V, NULL, &r);
            memcpy(u, v, (size_t)vl * 4);
            memset(u + vl, 0, (size_t)(n + 1 - vl) * 4);
            ul = vl;
            memset(v, 0, (size_t)(n + 1) * 4);
            memcpy(v, r.d, (size_t)r.len * 4);
            vl = r.len;
        } else {
            int tl = lincomb(t, (int64_t)A, u, (int64_t)B, v, ul);
            int wl = lincomb(w, (int64_t)C, u, (int64_t)D, v, ul);
            memset(u, 0, (size_t)(n + 1) * 4), memset(v, 0, (size_t)(n + 1) * 4);
            memcpy(u, t, (size_t)tl * 4), memcpy(v, w, (size_t)wl * 4);
            ul = tl, vl = wl;
            if (ul < vl || (ul == vl && ul && u[ul - 1] < v[vl - 1])) {  // keep u >= v
                big U2 = { u, ul, 0 }, V2 = { v, vl, 0 };
                if (mcmp(&U2, &V2) < 0) {
                    uint32_t *s = u; u = v; v = s;
                    int sl = ul; ul = vl; vl = sl;
                }
            }
        }
    }
    big U = { u, ul, 0 }, V = { v, vl, 0 }, r = balloc(0);
    if (vl) {  // finish in 64 bits: u mod v, then word Euclid
        mdivmod(&U, &V, NULL, &r);
        uint64_t x = 0, y = 0;
        for (int i = vl - 1; i >= 0; i--) x = (x << 32) | v[i];
        for (int i = r.len - 1; i >= 0; i--) y = (y << 32) | r.d[i];
        while (y) { uint64_t z = x % y; x = y; y = z; }
        r = bu64(x);
    } else {
        r = balloc(ul);
        memcpy(r.d, u, (size_t)ul * 4);
        bnorm(&r);
    }
    free(u), free(v), free(t), free(w);
    return r;
}

static char *bstr(const big *a) {  // decimal text
    if (!a->len) return "0";
    char *buf = rt_alloc_atomic(10 * (size_t)a->len + 3), *p = buf + 10 * (size_t)a->len + 2;
    *p = 0;
    big x = *a;
    x.neg = 0;
    while (x.len) {
        uint32_t chunk = mdiv_small(&x, 1000000000u, &x);
        for (int i = 0; i < 9; i++) {
            *--p = '0' + chunk % 10, chunk /= 10;
            if (!x.len && !chunk) break;
        }
    }
    if (a->neg) *--p = '-';
    return p;
}

static int64_t bto_i64(const big *a) {  // caller knows it fits
    uint64_t v = 0;
    for (int i = a->len - 1; i >= 0; i--) v = (v << 32) | a->d[i];
    return a->neg ? -(int64_t)v : (int64_t)v;
}

// ------------------------------------------------------------ fractions

typedef struct { big n, d; } frac;  // d > 0, not necessarily reduced

enum { TIE_ZERO, TIE_EVEN };

// n / d (d > 0) rounded to the nearest integer; ties go toward zero or to even.
static big round_div(const big *n, const big *d, int mode) {
    big q, r;
    mdivmod(n, d, &q, &r);
    big r2 = bshl(&r, 1);
    int c = mcmp(&r2, d);
    if (c > 0 || (c == 0 && mode == TIE_EVEN && q.len && (q.d[0] & 1))) {
        big one = bu64(1);
        q = madd(&q, &one);
    }
    q.neg = n->neg && q.len;
    return q;
}

static frac fadd(frac x, frac y, int sub) {
    big a = bmul(&x.n, &y.d), b = bmul(&y.n, &x.d);
    frac r = { sub ? bsub(&a, &b) : badd(&a, &b), bmul(&x.d, &y.d) };
    return r;
}

static frac fmul(frac x, frac y) {
    frac r = { bmul(&x.n, &y.n), bmul(&x.d, &y.d) };
    return r;
}

static frac fdiv(frac x, frac y) {  // y nonzero
    frac r = { bmul(&x.n, &y.d), bmul(&x.d, &y.n) };
    if (r.d.neg) r.n = bneg(r.n), r.d.neg = 0;
    return r;
}

static int fcmp(frac x, frac y) {
    big a = bmul(&x.n, &y.d), b = bmul(&y.n, &x.d), c = bsub(&a, &b);
    return c.len ? (c.neg ? -1 : 1) : 0;
}

static frac fint(big n) { frac r = { n, bu64(1) }; return r; }

static frac fdouble(double x) {  // exact value of a finite double
    if (x == 0) return fint(balloc(0));
    int ex;
    double m = frexp(fabs(x), &ex);
    uint64_t mi = (uint64_t)ldexp(m, 53);
    ex -= 53;
    while (!(mi & 1)) mi >>= 1, ex++;
    big n = bu64(mi);
    frac r;
    if (ex >= 0) r = fint(bshl(&n, ex));
    else { big one = bu64(1); r.n = n, r.d = bshl(&one, -ex); }
    r.n.neg = x < 0;
    return r;
}

// Nearest double, ties to even, like Python's int / int; overflow returns inf.
static double fto_double(frac f) {
    if (!f.n.len) return 0.0;
    big an = babs(f.n);
    int64_t k = bbitlen(&an) - bbitlen(&f.d);  // floor(log2 |f|) is k or k - 1
    {
        big a = k >= 0 ? an : bshl(&an, -k), b = k >= 0 ? bshl(&f.d, k) : f.d;
        if (mcmp(&a, &b) < 0) k--;
    }
    if (k > 1100) return f.n.neg ? -INFINITY : INFINITY;
    int64_t u = k - 52 < -1074 ? -1074 : k - 52;  // exponent of the last mantissa bit
    big num = u <= 0 ? bshl(&an, -u) : an, den = u > 0 ? bshl(&f.d, u) : f.d;
    big q = round_div(&num, &den, TIE_EVEN);  // at most 2^53
    double r = ldexp((double)bto_i64(&q), (int)u);
    return f.n.neg ? -r : r;
}

// ------------------------------------------------------------ number values

enum { TFLOAT, RATIONAL, DECIMAL };
static const char *NAMES[] = { "tfloat", "rational", "decimal" };

typedef struct { int64_t kind; big a, b; int64_t e; } num_t;  // rational: a / b; others: a x base^e

static num_t *num_new(int64_t kind) {
    num_t *x = rt_alloc(sizeof *x);  // scanned: points at its limbs
    x->kind = kind;
    return x;
}

static uint32_t base_of(int64_t kind) { return kind == TFLOAT ? 3 : 10; }

static frac exact(const num_t *x) {
    frac r;
    if (x->kind == RATIONAL) {
        r.n = x->a, r.d = x->b;
    } else if (x->e >= 0) {
        big p = bpow(base_of(x->kind), x->e);
        r = fint(bmul(&x->a, &p));
    } else {
        r.n = x->a, r.d = bpow(base_of(x->kind), -x->e);
    }
    return r;
}

// Canonical (m, e) with m = rnd(f / base^e) as in numbers._scaled_round: the smallest e with
// |m| <= limit (unique, since |rnd(f / base^e)| shrinks as e grows), then trailing zeros removed.
static num_t *from_frac(int64_t kind, frac f) {
    num_t *x = num_new(kind);
    if (kind == RATIONAL) {
        big g = bgcd(f.n, f.d);
        mdivmod(&f.n, &g, &x->a, NULL);
        mdivmod(&f.d, &g, &x->b, NULL);
        x->a.neg = f.n.neg && x->a.len;
        return x;
    }
    x->b = bu64(1);
    if (!f.n.len) { x->a = balloc(0); return x; }
    uint32_t base = base_of(kind);
    int precision = kind == TFLOAT ? 40 : 28, mode = kind == TFLOAT ? TIE_ZERO : TIE_EVEN;
    static big limits[2];
    static int have_limits;
    if (!have_limits) {
        big one = bu64(1), p3 = bpow(3, 40), p10 = bpow(10, 28);
        big t = msub(&p3, &one);
        mdiv_small(&t, 2, &limits[0]);
        limits[0] = pin(limits[0]);
        limits[1] = pin(msub(&p10, &one));
        have_limits = 1;
    }
    big *limit = &limits[kind == TFLOAT ? 0 : 1];
    big an = babs(f.n);
    double lg = (double)(bbitlen(&an) - bbitlen(&f.d));
    int64_t e = (int64_t)floor(lg / log2((double)base)) - precision;
#define AT(E, OUT) do { \
        int64_t e_ = (E); big p_ = bpow(base, e_ >= 0 ? e_ : -e_); \
        if (e_ >= 0) { big d_ = bmul(&f.d, &p_); OUT = round_div(&f.n, &d_, mode); } \
        else { big n_ = bmul(&f.n, &p_); OUT = round_div(&n_, &f.d, mode); } \
    } while (0)
    big m;
    AT(e, m);
    while (mcmp(&m, limit) > 0) { e++; AT(e, m); }
    for (;;) {
        big m1;
        AT(e - 1, m1);
        if (mcmp(&m1, limit) > 0) break;
        e--, m = m1;
    }
#undef AT
    for (;;) {
        big q;
        if (!m.len || mdiv_small(&m, base, &q)) break;
        q.neg = m.neg;
        m = q, e++;
    }
    x->a = m, x->e = m.len ? e : 0;
    return x;
}

// ------------------------------------------------------------ operators

num_t *rt_num_binop(int64_t op, const num_t *a, const num_t *b) {
    frac x = exact(a), y = exact(b), r;
    switch (op) {
    case '+': r = fadd(x, y, 0); break;
    case '-': r = fadd(x, y, 1); break;
    case '*': r = fmul(x, y); break;
    case '/':
        if (!y.n.len) rt_error("division by zero");
        r = fdiv(x, y);
        break;
    default:
        snprintf(errbuf, sizeof errbuf, "'%c' is not defined on %ss", (int)op, NAMES[a->kind]);
        rt_error(errbuf);
        return NULL;
    }
    return from_frac(a->kind, r);
}

int64_t rt_num_cmp(const num_t *a, const num_t *b) { return fcmp(exact(a), exact(b)); }

num_t *rt_num_neg(const num_t *a) {
    num_t *x = num_new(a->kind);
    *x = *a;
    x->a = bneg(a->a);
    return x;
}

// ------------------------------------------------------------ conversions

num_t *rt_num_from_int(int64_t kind, int64_t v) { return from_frac(kind, fint(bi64(v))); }

num_t *rt_num_from_num(int64_t kind, const num_t *x) { return from_frac(kind, exact(x)); }

num_t *rt_rational2(int64_t a, int64_t b) {
    if (!b) rt_error("division by zero");
    frac f = { bi64(a), bi64(b) };
    if (b < 0) f.n = bneg(f.n), f.d.neg = 0;
    return from_frac(RATIONAL, f);
}

static double bits_to_f(int64_t b) { double d; memcpy(&d, &b, 8); return d; }

static int parse_fraction(const char *s, frac *out);

// Shortest round-trip digits, as for repr(float): the fewest significant digits that read back
// as x, and among those the closest to x. The correctly rounded p-digit string is tried first; just
// below a power of two the rounding interval is lopsided, so a neighbour can win instead.
static void shortest(double x, char *buf, size_t size) {
    for (int p = 1; p <= 17; p++) {
        snprintf(buf, size, "%.*e", p - 1, x);
        if (strtod(buf, NULL) == x) return;
        char *ep = strchr(buf, 'e');
        int exp = atoi(ep + 1), neg = buf[0] == '-';
        uint64_t digits = 0, top = 1;
        for (char *c = buf + neg; c < ep; c++)
            if (*c != '.') digits = digits * 10 + (uint64_t)(*c - '0');
        for (int i = 1; i < p; i++) top *= 10;  // smallest p-digit mantissa
        char best[64] = "";
        frac fx = fdouble(x), bestdist = { balloc(0), bu64(1) };
        for (int s = -1; s <= 1; s += 2) {
            uint64_t d = digits + s;
            if (d < top || d >= top * 10) continue;  // shorter strings were already tried
            char cand[64];
            snprintf(cand, sizeof cand, "%s%llue%d", neg ? "-" : "", (unsigned long long)d, exp - (p - 1));
            if (strtod(cand, NULL) != x) continue;
            frac fc;
            parse_fraction(cand, &fc);
            frac dist = fadd(fc, fx, 1);
            dist.n = babs(dist.n);
            if (!best[0] || fcmp(dist, bestdist) < 0) memcpy(best, cand, sizeof best), bestdist = dist;
        }
        if (best[0]) {
            snprintf(buf, size, "%s", best);
            return;
        }
    }
}

num_t *rt_num_from_float(int64_t kind, int64_t bits) {
    double x = bits_to_f(bits);
    if (!isfinite(x)) {
        snprintf(errbuf, sizeof errbuf, "%s() got non-finite float %s", NAMES[kind],
                 isnan(x) ? "nan" : x < 0 ? "-inf" : "inf");
        rt_error(errbuf);
    }
    if (kind == DECIMAL) {  // decimal(0.1) is exactly 0.1
        char buf[64];
        frac f;
        shortest(x, buf, sizeof buf);
        parse_fraction(buf, &f);
        return from_frac(kind, f);
    }
    return from_frac(kind, fdouble(x));
}

// Python's str.strip() / regex \s on ASCII
static int is_space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f); }
static int is_digit(char c) { return c >= '0' && c <= '9'; }

// Digits with single underscores between them (Python int() / Fraction syntax); appends to n.
static const char *digit_run(const char *p, big *n, int *count) {
    *count = 0;
    if (!is_digit(*p)) return p;
    for (;;) {
        while (is_digit(*p)) {
            big t = bmul_small(n, 10), dg = bu64(*p - '0');
            *n = madd(&t, &dg);
            (*count)++, p++;
        }
        if (p[0] == '_' && is_digit(p[1])) { p++; continue; }
        return p;
    }
}

// Fraction(text) syntax: [sign] (num [/ denom] | [num] [. digits] [e exp]), whitespace around.
static int parse_fraction(const char *s, frac *out) {
    const char *p = s;
    while (is_space(*p)) p++;
    int neg = 0;
    if (*p == '+' || *p == '-') neg = *p++ == '-';
    if (!(is_digit(*p) || (*p == '.' && is_digit(p[1])))) return 0;
    big n = balloc(0), d = bu64(1);
    int cnt;
    p = digit_run(p, &n, &cnt);
    if (*p == '/') {
        d = balloc(0);
        p = digit_run(p + 1, &d, &cnt);
        if (!cnt || biszero(&d)) return 0;
    } else {
        if (*p == '.') {
            p = digit_run(p + 1, &n, &cnt);
            d = bpow(10, cnt);
        }
        if (*p == 'e' || *p == 'E') {
            p++;
            int eneg = 0;
            if (*p == '+' || *p == '-') eneg = *p++ == '-';
            big ex = balloc(0);
            p = digit_run(p, &ex, &cnt);
            if (!cnt) return 0;
            if (ex.len > 1 || (ex.len && ex.d[0] > 100000000)) return 0;  // Python would not finish either
            big pw = bpow(10, ex.len ? ex.d[0] : 0);
            if (eneg) d = bmul(&d, &pw);
            else n = bmul(&n, &pw);
        }
    }
    while (is_space(*p)) p++;
    if (*p) return 0;
    n.neg = neg && n.len;
    out->n = n, out->d = d;
    return 1;
}

num_t *rt_num_from_str(int64_t kind, const char *text) {
    const char *b = text, *e = text + strlen(text);
    while (b < e && is_space(*b)) b++;
    while (e > b && is_space(e[-1])) e--;
    int neg = e - b >= 3 && !strncmp(b, "-0t", 3);
    const char *t = b + neg;
    frac f;
    if (e - t >= 2 && !strncmp(t, "0t", 2)) {  // balanced ternary with an optional radix point
        big v = balloc(0);
        int64_t ndig = 0, nfrac = 0, seen_point = 0, ok = 1;
        for (const char *p = t + 2; p < e; p++) {
            if (*p == '.' && !seen_point) { seen_point = 1; continue; }
            if (*p != '+' && *p != '-' && *p != '0') { ok = 0; break; }
            big t3 = bmul_small(&v, 3), one = bu64(1);
            v = *p == '+' ? badd(&t3, &one) : *p == '-' ? bsub(&t3, &one) : t3;
            ndig++, nfrac += seen_point;
        }
        if (!ok || !ndig) {
            snprintf(errbuf, sizeof errbuf, "bad ternary number '%s'", text);
            rt_error(errbuf);
        }
        f.n = neg ? bneg(v) : v, f.d = bpow(3, nfrac);
    } else if (!parse_fraction(text, &f)) {
        snprintf(errbuf, sizeof errbuf, "%s() cannot parse '%s'", NAMES[kind], text);
        rt_error(errbuf);
    }
    return from_frac(kind, f);
}

static const int64_t INT_MAX_T = 6078832729528464400LL;  // (3^40 - 1) / 2

// Nearest int, ties to even, wrapped to 40 trits.
int64_t rt_num_to_int(const num_t *x) {
    frac f = exact(x);
    big q = round_div(&f.n, &f.d, TIE_EVEN), h = bu64(INT_MAX_T), m = bpow(3, 40), r;
    q = badd(&q, &h);
    mdivmod(&q, &m, NULL, &r);
    if (q.neg && r.len) r = msub(&m, &r);  // non-negative remainder
    return bto_i64(&r) - INT_MAX_T;
}

int64_t rt_num_to_float(const num_t *x) {
    double d = fto_double(exact(x));
    if (isinf(d)) {
        snprintf(errbuf, sizeof errbuf, "float() overflow converting %s", NAMES[x->kind]);
        rt_error(errbuf);
    }
    int64_t bits;
    memcpy(&bits, &d, 8);
    return bits;
}

// ------------------------------------------------------------ printing

void rt_print_rational(const num_t *x) { printf("%s/%s", bstr(&x->a), bstr(&x->b)); }

void rt_print_decimal(const num_t *x) {
    const char *s = bstr(&x->a);
    int neg = *s == '-';
    if (neg) s++;
    int64_t len = (int64_t)strlen(s), e = x->e, adjusted = e + len - 1;
    if (neg) putchar('-');
    if (e >= 0 && adjusted < 28) {
        fputs(s, stdout);
        for (int64_t i = 0; i < e; i++) putchar('0');
    } else if (e < 0 && adjusted >= -10) {
        int64_t pad = -e - len + 1 > 0 ? -e - len + 1 : 0, total = len + pad;
        for (int64_t i = 0; i < total; i++) {
            if (i == total + e) putchar('.');
            putchar(i < pad ? '0' : s[i - pad]);
        }
    } else {
        putchar(s[0]);
        if (len > 1) printf(".%s", s + 1);
        printf("e%+lld", (long long)adjusted);
    }
}

// Python's format(x, '.12g') for a finite x. Not printf("%.12g"): macOS libc keeps trailing
// zeros when an exact tie rounds down (3514213730905.0 -> "3.51421373090e+12").
static void print_g12(double x) {
    char buf[40], digits[16];
    snprintf(buf, sizeof buf, "%.11e", x);  // correctly rounded to 12 significant digits
    const char *s = buf;
    if (*s == '-') putchar(*s++);
    int n = 0;
    for (; *s != 'e'; s++)
        if (*s != '.') digits[n++] = *s;
    int exp = atoi(s + 1);
    while (n > 1 && digits[n - 1] == '0') n--;
    digits[n] = 0;
    if (exp >= -4 && exp < 12) {
        if (exp < 0) {
            fputs("0.", stdout);
            for (int i = 0; i < -exp - 1; i++) putchar('0');
            fputs(digits, stdout);
        } else {
            for (int i = 0; i <= exp; i++) putchar(i < n ? digits[i] : '0');
            if (n > exp + 1) printf(".%s", digits + exp + 1);
        }
    } else {
        putchar(digits[0]);
        if (n > 1) printf(".%s", digits + 1);
        printf("e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
    }
}

void rt_print_tfloat(const num_t *x) {
    // digits of m (|m| <= (3^40 - 1) / 2), most significant first, no leading zeros
    int64_t m = bto_i64(&x->a), e = x->e;
    char s[48];
    int n = 0;
    char rev[48];
    do {
        int64_t r = m % 3;
        if (r == 2 || r == -1) r = -1;
        else if (r == -2 || r == 1) r = 1;
        rev[n++] = r > 0 ? '+' : r < 0 ? '-' : '0';
        m = (m - r) / 3;
    } while (m);
    for (int i = 0; i < n; i++) s[i] = rev[n - 1 - i];
    s[n] = 0;
    fputs("0t", stdout);
    if (e >= -50 && e <= 20) {
        if (e >= 0) {
            fputs(s, stdout);
            for (int64_t i = 0; i < e; i++) putchar('0');
        } else {
            int64_t pad = -e - n + 1 > 0 ? -e - n + 1 : 0, total = n + pad;
            for (int64_t i = 0; i < total; i++) {
                if (i == total + e) putchar('.');
                putchar(i < pad ? '0' : s[i - pad]);
            }
        }
    } else {
        putchar(s[0]);
        if (n > 1) printf(".%s", s + 1);
        printf("*3^%lld", (long long)(e + n - 1));
    }
    frac f = exact(x);
    double approx = fto_double(f);
    if (isinf(approx)) return;  // float() overflows: digits only
    printf(" (%c", fcmp(fdouble(approx), f) == 0 ? '=' : '~');
    print_g12(approx);
    putchar(')');
}

// ------------------------------------------------------------ digits of ints and tfloats
//
// trit_at / with_trit / trit_weight / trit_len (tern/numbers.py is the reference). An int n is 40
// balanced trits; u = n + INT_MAX is in [0, 3^40) (< 2^64; computed modulo 2^64, so it never
// overflows) and its ordinary base-3 digits are the balanced digits of n plus one, with no carries.

static const uint64_t POW3_T[40] = {
    1ULL, 3ULL, 9ULL, 27ULL, 81ULL, 243ULL, 729ULL, 2187ULL, 6561ULL, 19683ULL, 59049ULL, 177147ULL,
    531441ULL, 1594323ULL, 4782969ULL, 14348907ULL, 43046721ULL, 129140163ULL, 387420489ULL,
    1162261467ULL, 3486784401ULL, 10460353203ULL, 31381059609ULL, 94143178827ULL, 282429536481ULL,
    847288609443ULL, 2541865828329ULL, 7625597484987ULL, 22876792454961ULL, 68630377364883ULL,
    205891132094649ULL, 617673396283947ULL, 1853020188851841ULL, 5559060566555523ULL,
    16677181699666569ULL, 50031545098999707ULL, 150094635296999121ULL, 450283905890997363ULL,
    1350851717672992089ULL, 4052555153018976267ULL,
};

static uint64_t digits_u(int64_t n) { return (uint64_t)n + (uint64_t)INT_MAX_T; }

static void check_digit(const char *name, int64_t i) {
    if (i < 0 || i >= 40) {
        snprintf(errbuf, sizeof errbuf, "%s(): digit %lld out of range 0..39", name, (long long)i);
        rt_error(errbuf);
    }
}

int64_t rt_trit_at(int64_t n, int64_t i) {
    check_digit("trit_at", i);
    return (int64_t)(digits_u(n) / POW3_T[i] % 3) - 1;
}

int64_t rt_with_trit(int64_t n, int64_t i, int64_t t) {  // t in -1..1; the result is always in range
    check_digit("with_trit", i);
    uint64_t u = digits_u(n), p = POW3_T[i];
    int64_t d = (int64_t)(u / p % 3) - 1;
    return (int64_t)(u + (uint64_t)((t - d) * (int64_t)p) - (uint64_t)INT_MAX_T);
}

static int64_t nonone_digits(uint32_t v) {  // how many of the 20 base-3 digits of v < 3^20 are not 1
    int64_t c = 0;
    for (int k = 0; k < 20; k++, v /= 3) c += v % 3 != 1;
    return c;
}

int64_t rt_trit_weight(int64_t n) {
    uint64_t u = digits_u(n);  // two 20-trit halves: 32-bit divisions by 3
    return nonone_digits((uint32_t)(u / POW3_T[20])) + nonone_digits((uint32_t)(u % POW3_T[20]));
}

int64_t rt_trit_len(int64_t n) {  // the least k with |n| <= (3^k - 1) / 2; |n| <= INT_MAX
    uint64_t a = n < 0 ? -(uint64_t)n : (uint64_t)n;
    int64_t k = 0;
    while (k < 40 && (POW3_T[k] - 1) / 2 < a) k++;
    return k;
}

// tfloat_parts / tfloat_from_parts: the canonical (m, e) of a tfloat, x = m * 3^e with m not a
// multiple of 3 (zero is (0, 0)); |m| <= INT_MAX, and every int is an exact mantissa.

int64_t *rt_tfloat_parts(const num_t *x) {
    if (x->e > INT_MAX_T || x->e < -INT_MAX_T) {
        snprintf(errbuf, sizeof errbuf, "tfloat_parts(): exponent %lld does not fit an int", (long long)x->e);
        rt_error(errbuf);
    }
    int64_t *r = rt_alloc(2 * sizeof(int64_t));  // the tuple (m, e)
    r[0] = bto_i64(&x->a), r[1] = x->e;
    return r;
}

num_t *rt_tfloat_from_parts(int64_t m, int64_t e) {  // |e| <= INT_MAX, so e + 39 doesn't overflow
    num_t *x = num_new(TFLOAT);
    x->b = bu64(1);
    if (!m) e = 0;
    while (m && m % 3 == 0) m /= 3, e++;
    if (e > INT_MAX_T) {
        snprintf(errbuf, sizeof errbuf,
                 "tfloat_from_parts(): exponent %lld (after normalizing the mantissa) is out of the int range",
                 (long long)e);
        rt_error(errbuf);
    }
    x->a = bi64(m), x->e = e;
    return x;
}
