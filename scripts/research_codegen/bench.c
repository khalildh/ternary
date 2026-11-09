/* bench.tern in C, for run.sh. tern's % is balanced: i % 7 is in -3..3, mirrored here. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

__attribute__((noinline)) static int64_t collatz(int64_t lim) {
    int64_t total = 0;
    for (int64_t n = 1; n < lim; n++) {
        int64_t x = n;
        while (x != 1) {
            if (x % 2 == 0) x = x / 2; else x = 3 * x + 1;
            total++;
        }
    }
    return total;
}

__attribute__((noinline)) static int64_t fib(int64_t n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

__attribute__((noinline)) static int64_t lsum(const int64_t *xs, int64_t n, int64_t reps) {
    int64_t s = 0;
    for (int64_t r = 0; r < reps; r++)
        for (int64_t i = 0; i < n; i++) s += xs[i] * 3 + 1;
    return s;
}

int main(void) {
    double t0 = ms();
    printf("%lld\n", (long long)collatz(1000000));
    double t1 = ms();
    printf("%lld\n", (long long)fib(35));
    double t2 = ms();
    int64_t n = 100000, *xs = malloc(8 * n);
    for (int64_t i = 0; i < n; i++) { int64_t m = i % 7; xs[i] = m > 3 ? m - 7 : m; }
    double t3 = ms();
    printf("%lld\n", (long long)lsum(xs, n, 1000));
    double t4 = ms();
    printf("collatz_ms %.0f fib_ms %.0f lsum_ms %.0f\n", t1 - t0, t2 - t1, t4 - t3);
    return 0;
}
