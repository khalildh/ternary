// Checks tern/rt_ifast.h (tests/test_ifast.py).
//   ifast_check rdiv           rdiv == the hardware division: extreme and random divisors S with
//                              numerators around multiples of S, and exhaustively over the loss's
//                              numerators (e << 24) + S/2, e in [0, 2^30), for the smallest and
//                              largest row sums (V = 1: S = iexp(0); V = 8192 or 2^20, all equal)
//   ifast_check iexp OUT       iexp4 on every d in [-41 * 45426 - 4096, 0] and on large negative d
//                              (and m != 0), written to OUT as int64 for comparison with intref.iexp
// Prints "ok <count>" or the first mismatch, exit status 1 on a mismatch.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../tern/rt_ifast.h"

static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static uint64_t next(void) {  // splitmix64
    uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static long long checked;
static int check(rdiv_t r, uint64_t n) {
    uint64_t want = n / r.S, got = rdiv(r, n);
    checked++;
    if (got != want) {
        printf("rdiv mismatch: S %llu n %llu: %llu != %llu\n", (unsigned long long)r.S, (unsigned long long)n,
               (unsigned long long)got, (unsigned long long)want);
        return 1;
    }
    return 0;
}

static int check_divisor(uint64_t S) {
    rdiv_t r = rdiv_init(S);
    int bad = 0;
    for (uint64_t n = 0; n < 300; n++) bad |= check(r, n) | check(r, ~n);
    for (int k = 0; k < 64; k++) {  // around multiples of S: q S - 1, q S, q S + 1
        uint64_t q = k < 20 ? (uint64_t)k : next() % (UINT64_MAX / S + 1);
        unsigned __int128 qs = (unsigned __int128)q * S;
        for (int dlt = -1; dlt <= 1; dlt++) {
            unsigned __int128 n = qs + (unsigned __int128)(__int128)dlt;
            if (n <= UINT64_MAX && !(dlt < 0 && qs == 0)) bad |= check(r, (uint64_t)n);
        }
    }
    for (int k = 0; k < 200; k++) bad |= check(r, next()) | check(r, next() >> (next() % 64));
    for (uint64_t e = 0; e < 4096; e++) bad |= check(r, (e << 24) + (S >> 1));
    return bad;
}

static int loss_numerators(uint64_t S) {  // every (e << 24) + S/2, e in [0, 2^30)
    rdiv_t r = rdiv_init(S);
    uint64_t h = S >> 1, bad = 0;
    for (uint64_t e = 0; e < (1ULL << 30); e++) {
        uint64_t n = (e << 24) + h;
        bad |= rdiv(r, n) ^ (n / S);
    }
    checked += 1LL << 30;
    if (bad) {
        printf("rdiv mismatch on the loss numerators of S %llu\n", (unsigned long long)S);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "rdiv")) {
        int bad = 0;
        const uint64_t IEXP0 = 1073682383;  // iexp(0): the smallest row sum
        uint64_t fixed[] = {2, 3, 5, 7, 10, 45426, IEXP0 - 1, IEXP0, IEXP0 + 1, 8192 * IEXP0, (1ULL << 20) * IEXP0,
                            (1ULL << 62) - 1, 1ULL << 62, (1ULL << 63) - 1, 1ULL << 63, (1ULL << 63) + 1,
                            UINT64_MAX - 1, UINT64_MAX};
        for (size_t i = 0; i < sizeof fixed / sizeof *fixed; i++) bad |= check_divisor(fixed[i]);
        for (int k = 1; k < 64; k++)
            for (int dlt = -1; dlt <= 1; dlt++) bad |= check_divisor((1ULL << k) + (uint64_t)(int64_t)dlt + (k == 1 && dlt < 0));
        for (int k = 0; k < 3000; k++) {  // log-uniform random divisors
            uint64_t S = next() >> (next() % 63);
            bad |= check_divisor(S < 2 ? 2 : S);
        }
        for (int k = 0; k < 3000; k++) bad |= check_divisor(IEXP0 + next() % ((1ULL << 33) * IEXP0));  // row sums
        bad |= loss_numerators(IEXP0) | loss_numerators(8192 * IEXP0) | loss_numerators((1ULL << 20) * IEXP0 - 12345);
        if (bad) return 1;
        printf("ok %lld\n", checked);
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "iexp")) {
        // the domain, then large negative d, as m - l with assorted m
        const int64_t lo = -(41 * 45426 + 4096);
        int64_t n_dom = -lo + 1, n_big = 4096, n = n_dom + n_big;
        n = (n + 3) / 4 * 4;
        int64_t *l = malloc(sizeof(int64_t) * (size_t)n), *d = malloc(sizeof(int64_t) * (size_t)n),
                *e = malloc(sizeof(int64_t) * (size_t)n);
        int64_t m = 123456789;
        for (int64_t i = 0; i < n; i++) {
            d[i] = i < n_dom ? lo + i : -(int64_t)(next() >> (2 + next() % 40)) - 1;
            if (i >= n_dom && i % 7 == 0) d[i] = -((1LL << 62) + (int64_t)(next() >> 3));  // still > -2^63
            l[i] = m + d[i];
        }
        // m and l within (-2^62, 2^62) except the last group, where l - m stays > -2^63
        int64x2_t S = vdupq_n_s64(0);
        for (int64_t i = 0; i < n; i += 4) S = iexp4(l + i, m, e + i, S);
        int64_t want = 0;
        for (int64_t i = 0; i < n; i++) want += e[i];
        if (vaddvq_s64(S) != want) {
            printf("iexp4 sum mismatch\n");
            return 1;
        }
        FILE *f = fopen(argv[2], "wb");
        fwrite(d, sizeof(int64_t), (size_t)n, f);
        fwrite(e, sizeof(int64_t), (size_t)n, f);
        fclose(f);
        printf("ok %lld\n", (long long)n);
        return 0;
    }
    fprintf(stderr, "usage: ifast_check rdiv | iexp OUT\n");
    return 2;
}
