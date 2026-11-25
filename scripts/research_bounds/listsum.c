#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
/* tern's % is balanced: i % 7 in -3..3 */
static int64_t bmod(int64_t i, int64_t m) { int64_t r = i % m; if (2 * r > m) r -= m; if (2 * r < -m) r += m; return r; }
__attribute__((noinline)) static int64_t total(const int64_t *xs, int64_t n) {
    int64_t s = 0;
    for (int64_t i = 0; i < n; i++) s = s + xs[i] * 3 + 1;
    return s;
}
int main(void) {
    int64_t n = 100000;
    int64_t *xs = malloc(n * sizeof *xs);
    for (int64_t i = 0; i < n; i++) xs[i] = bmod(i, 7);
    int64_t s = 0;
    for (int r = 0; r < 1000; r++) {
        __asm__ volatile("" ::: "memory");  /* the list may have changed: no hoisting of the call */
        s = s + total(xs, n);
    }
    printf("%lld\n", (long long)s);
    return 0;
}
