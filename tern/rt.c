// Runtime support for compiled tern programs.
//
// The compiler inlines the common cases (results that stay inside the 40-trit
// range) and calls these for everything else: wrapping after overflow, balanced
// division, trit-wise logic on ints, and printing. Semantics must match
// tern/runtime.py exactly; tests/test_compiler.py checks that differentially.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef __int128 i128;

#define TRITS 40
static const i128 MODULUS = (i128)12157665459056928801ULL;  // 3^40
static const int64_t INT_MAX_T = 6078832729528464400LL;      // (3^40 - 1) / 2

static int64_t wrap(i128 x) {
    i128 r = (x + INT_MAX_T) % MODULUS;
    if (r < 0) r += MODULUS;
    return (int64_t)(r - INT_MAX_T);
}

int64_t rt_add(int64_t a, int64_t b) { return wrap((i128)a + b); }
int64_t rt_sub(int64_t a, int64_t b) { return wrap((i128)a - b); }
int64_t rt_mul(int64_t a, int64_t b) { return wrap((i128)a * b); }

void rt_error(const char *msg) {
    fflush(stdout);
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

// Quotient rounded to nearest, ties toward zero; remainder r = a - q*b, |r| <= |b|/2.
static int64_t bdiv(int64_t a, int64_t b) {
    if (b == 0) rt_error("division by zero");
    i128 A = a, B = b;
    i128 q = A / B;  // truncates toward zero
    i128 r = A - q * B;
    i128 r2 = 2 * (r < 0 ? -r : r), bb = B < 0 ? -B : B;
    if (r2 > bb) q += ((r < 0) == (B < 0)) ? 1 : -1;  // ties (r2 == bb) stay toward zero
    return (int64_t)q;
}

int64_t rt_div(int64_t a, int64_t b) { return wrap(bdiv(a, b)); }
int64_t rt_mod(int64_t a, int64_t b) { return a - bdiv(a, b) * b; }

int64_t rt_shl(int64_t a, int64_t k) {
    if (k < 0) rt_error("negative shift");
    i128 x = a;
    for (int64_t i = 0; i < k && x != 0; i++) x = wrap(x * 3);
    return (int64_t)x;
}

int64_t rt_shr(int64_t a, int64_t k) {
    if (k < 0) rt_error("negative shift");
    if (k >= TRITS) return 0;
    int64_t p = 1;
    for (int64_t i = 0; i < k; i++) p *= 3;
    return bdiv(a, p);
}

// ---- (p, n) bit planes: bit i of p is set where trit i is +, of n where it is -.

static void to_planes(int64_t x, uint64_t *p, uint64_t *n) {
    i128 v = x;
    *p = *n = 0;
    for (int i = 0; i < TRITS; i++) {
        int r = (int)(((v % 3) + 3) % 3);
        if (r == 2) r = -1;
        if (r == 1) *p |= 1ULL << i;
        if (r == -1) *n |= 1ULL << i;
        v = (v - r) / 3;
    }
}

static int64_t from_planes(uint64_t p, uint64_t n) {
    i128 v = 0;
    for (int i = TRITS - 1; i >= 0; i--) v = v * 3 + ((p >> i) & 1) - ((n >> i) & 1);
    return (int64_t)v;
}

// max = (p: OR, n: AND), min = (p: AND, n: OR), rotate - -> 0 -> + -> -.
int64_t rt_tmin(int64_t a, int64_t b) {
    uint64_t ap, an, bp, bn;
    to_planes(a, &ap, &an);
    to_planes(b, &bp, &bn);
    return from_planes(ap & bp, an | bn);
}

int64_t rt_tmax(int64_t a, int64_t b) {
    uint64_t ap, an, bp, bn;
    to_planes(a, &ap, &an);
    to_planes(b, &bp, &bn);
    return from_planes(ap | bp, an & bn);
}

int64_t rt_trot(int64_t a) {
    uint64_t p, n, mask = (1ULL << TRITS) - 1;
    to_planes(a, &p, &n);
    return from_planes(~(p | n) & mask, p);  // new + = old 0, new - = old +
}

const char *rt_tern(int64_t x) {
    uint64_t p, n;
    to_planes(x, &p, &n);
    char *s = malloc(TRITS + 3), *c = s;
    *c++ = '0';
    *c++ = 't';
    int top = TRITS - 1;
    while (top > 0 && !(((p | n) >> top) & 1)) top--;
    for (int i = top; i >= 0; i--) *c++ = (p >> i) & 1 ? '+' : (n >> i) & 1 ? '-' : '0';
    *c = 0;
    return s;
}

// ---- printing: one call per argument, separators and newline from the compiler.

void rt_print_int(int64_t x) { printf("%lld", (long long)x); }
void rt_print_trit(int64_t t) { printf("'%c'", t > 0 ? '+' : t < 0 ? '-' : '0'); }
void rt_print_str(const char *s) { fputs(s, stdout); }
void rt_print_space(void) { putchar(' '); }
void rt_print_newline(void) { putchar('\n'); }
