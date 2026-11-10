#include <stdio.h>
#include <stdint.h>
int main(void) {
    int64_t total = 0;
    for (int64_t n = 1; n < 1000000; n++) {
        int64_t x = n;
        while (x != 1) {
            if (x % 2 == 0) x = x / 2; else x = 3 * x + 1;
            total = total + 1;
        }
    }
    printf("%lld\n", (long long)total);
    return 0;
}
