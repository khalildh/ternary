// tern/rt_matvec_c.h's x86 ternary matvec kernels (AVX-512BW vpermw, AVX2 vpshufb) against its plain C kernel
// (tests/test_x86_kernels.py): random and extreme tables (every entry +-408, the largest a group adds), group counts
// around the 64-group int16 flush, 1..5 row blocks, outputs that already hold values (the kernel adds to them).
// Prints "ok N" (N: the outputs checked) or the first mismatch, exit status 1; 3 if the CPU lacks the level.
#include "../tern/rt_x86dot.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int rt_x86_level(void) { return 0; }  // (the header's declaration; the level is passed explicitly here)
#include "../tern/rt_matvec_c.h"

static uint64_t rng = 88172645463325252ull;
static uint64_t rnd(void) { return rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17; }

int main(int argc, char **argv) {
    int level = !strcmp(argv[1], "vnni") ? RT_X86_VNNI : RT_X86_AVX2;
    __builtin_cpu_init();
    if (level == RT_X86_VNNI ? !__builtin_cpu_supports("avx512bw") : !__builtin_cpu_supports("avx2")) return 3;
    long checked = 0;
    const int64_t gs[] = {4, 8, 60, 64, 68, 128, 132, 1000};
    for (int fill = 0; fill < 3; fill++)
        for (unsigned gi = 0; gi < sizeof gs / sizeof *gs; gi++)
            for (int64_t blocks = 1; blocks <= 5; blocks++) {
                int64_t groups = gs[gi];
                uint8_t *idx = malloc(blocks * groups * 64);
                int8_t *luts = malloc(groups * 64);
                int64_t *ref = malloc(blocks * 64 * 8), *out = malloc(blocks * 64 * 8);
                for (int64_t i = 0; i < blocks * groups * 64; i++) idx[i] = fill ? rnd() % 2 * 26 : rnd() % 32;
                for (int64_t g = 0; g < groups; g++)  // fill 1: lo -24, hi -24 everywhere (-408); 2: +24 (+408)
                    for (int i = 0; i < 64; i++) luts[g * 64 + i] = fill == 1 ? -24 : fill == 2 ? 24 : (int8_t)(rnd() % 49) - 24;
                for (int64_t r = 0; r < blocks * 64; r++) ref[r] = out[r] = (int64_t)(rnd() % 2001) - 1000;
                tern_matvec_kernel_c(idx, luts, blocks, groups, ref);
                tern_matvec_kernel_level(level, idx, luts, blocks, groups, out);
                for (int64_t r = 0; r < blocks * 64; r++, checked++)
                    if (ref[r] != out[r]) {
                        printf("mismatch fill %d groups %lld blocks %lld row %lld: %lld vs %lld\n", fill, (long long)groups,
                               (long long)blocks, (long long)r, (long long)out[r], (long long)ref[r]);
                        return 1;
                    }
                free(idx), free(luts), free(ref), free(out);
            }
    printf("ok %ld\n", checked);
}
