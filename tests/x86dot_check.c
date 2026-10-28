// tern/rt_x86dot.h's native int8 dot products against plain C (tests/test_x86_kernels.py): every level the CPU
// has (or the one named on the command line), random and extreme values (-128 and 127 everywhere: the largest
// sums of either sign, and the VNNI offset's extremes), every K tail (0..130 and around the 65536-element
// int32 chunks), 1..9 rows (groups of 6), 1..4 columns, rows of X with a stride > K, unaligned pointers; and
// rt_x86_f64_cols (AVX2 FMA) on column ranges.
// Prints "ok N" (N: the dot products checked) or the first mismatch, exit status 1.
#include "../tern/rt_x86dot.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int rt_x86_level(void) { return 0; }  // (the header's declaration; the levels are passed explicitly here)

static uint64_t rng = 88172645463325252ull;
static int8_t rnd8(void) {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return (int8_t)(rng >> 24);
}

static long checked;

static int check(int level, int fill, int64_t K, int nx, int nc, int64_t xs, int off) {
    int8_t *xb = malloc((size_t)(xs * nx + 128)), *yb = malloc((size_t)(K * nc + 128));
    int8_t *X = xb + off, *Yc[4];
    for (int64_t i = 0; i < xs * nx + 128 - off; i++) X[i] = rnd8();
    for (int c = 0; c < nc; c++) Yc[c] = yb + off + c * K;
    for (int64_t i = 0; i < K * nc; i++) yb[off + i] = rnd8();
    if (fill) {  // 1: all -128; 2: x -128, y 127; 3: x 127, y -128; 4: all 127; 5: random +-128 / 127
        for (int j = 0; j < nx; j++)
            for (int64_t k = 0; k < K; k++)
                X[j * xs + k] = fill == 1 || fill == 2 ? -128 : fill == 5 ? (rnd8() < 0 ? -128 : 127) : 127;
        for (int64_t i = 0; i < K * nc; i++) yb[off + i] = fill == 1 || fill == 3 ? -128 : fill == 5 ? (rnd8() < 0 ? -128 : 127) : 127;
    }
    const int8_t *Y[4] = {Yc[0], Yc[1], Yc[2], Yc[3]};
    int64_t xsum[16], D[64], R[64];
    for (int j = 0; j < nx; j++) xsum[j] = rt_x86_sum(level, X + j * xs, K);
    for (int i = 0; i < 64; i++) D[i] = 0x5a5a5a5a5a5aLL;
    rt_x86_dots(level, X, xs, nx, Y, nc, K, xsum, D);
    int bad = 0;
    for (int c = 0; c < nc && !bad; c++)
        for (int j = 0; j < nx && !bad; j++) {
            int64_t s = 0;
            for (int64_t k = 0; k < K; k++) s += (int64_t)X[j * xs + k] * Y[c][k];
            R[c * nx + j] = s;
            if (level >= RT_X86_VNNI) {
                int64_t t = 0;
                for (int64_t k = 0; k < K; k++) t += X[j * xs + k];
                if (t != xsum[j]) {
                    printf("sum: level %d fill %d K %ld row %d: %ld, want %ld\n", level, fill, (long)K, j, (long)xsum[j], (long)t);
                    bad = 1;
                }
            }
            if (D[c * nx + j] != s) {
                printf("dot: level %d fill %d K %ld nx %d nc %d xs %ld off %d (row %d col %d): %ld, want %ld\n", level, fill,
                       (long)K, nx, nc, (long)xs, off, j, c, (long)D[c * nx + j], (long)s);
                bad = 1;
            }
            checked++;
        }
    free(xb);
    free(yb);
    return bad;
}

// rt_x86_f64_cols (the exact-double rows) against plain C: integer values whose sums stay below 2^53
static int check_f64(int64_t K, int64_t N, int64_t n0, int64_t n1) {
    double *B = malloc(sizeof(double) * (size_t)(K * N + 1)), *xd = malloc(sizeof(double) * (size_t)(2 * K + 1));
    int64_t *po = malloc(sizeof(int64_t) * (size_t)(N + 1)), nz = 0;
    for (int64_t i = 0; i < K * N; i++) B[i] = (double)(int8_t)rnd8() * (rnd8() & 1 ? 1 : 1000);
    for (int64_t k = 0; k < K; k++) {
        int8_t r = rnd8();
        if (r & 3) xd[nz] = (double)((int64_t)r * 123457), ((int64_t *)xd)[K + nz] = k, nz++;
    }
    const int64_t *kk = (const int64_t *)xd + K;
    for (int64_t n = 0; n < N; n++) po[n] = 77;
    rt_x86_f64_cols(xd, kk, nz, B, N, n0, n1, po);
    int bad = 0;
    for (int64_t n = 0; n < N && !bad; n++) {
        int64_t s = 0;
        for (int64_t i = 0; i < nz; i++) s += (int64_t)xd[i] * (int64_t)B[kk[i] * N + n];
        int64_t want = n >= n0 && n < n1 ? s : 77;
        if (po[n] != want) {
            printf("f64: K %ld N %ld [%ld, %ld) col %ld: %ld, want %ld\n", (long)K, (long)N, (long)n0, (long)n1, (long)n,
                   (long)po[n], (long)want);
            bad = 1;
        }
        checked++;
    }
    free(B), free(xd), free(po);
    return bad;
}

int main(int argc, char **argv) {
    __builtin_cpu_init();
    int have[3] = {1, __builtin_cpu_supports("avx2"),
                   __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw") &&
                       __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("bmi2")};
    int only = argc > 1 ? (!strcmp(argv[1], "vnni") ? RT_X86_VNNI : !strcmp(argv[1], "avx2") ? RT_X86_AVX2 : -1) : 0;
    if (only < 0) {
        printf("usage: x86dot_check [vnni|avx2]\n");
        return 2;
    }
    for (int level = RT_X86_AVX2; level <= RT_X86_VNNI; level++) {
        if (only && level != only) continue;
        if (!have[level]) {
            printf("skip level %d (the CPU lacks it)\n", level);
            if (only) return 3;
            continue;
        }
        for (int64_t K = 0; K <= 130; K++)
            for (int nx = 1; nx <= 9; nx += (K % 3) + 1)
                for (int nc = 1; nc <= 4; nc++)
                    for (int fill = 0; fill <= 5; fill++)
                        if (check(level, fill, K, nx, nc, K + (K % 5), (int)(K % 7))) return 1;
        int64_t big[] = {767, 768, 769, 6400, 65535, 65536, 65537, 65536 + 63, 2 * 65536 + 1, 200001};
        for (int i = 0; i < (int)(sizeof big / sizeof big[0]); i++)
            for (int fill = 0; fill <= 5; fill++)
                for (int nc = 1; nc <= 4; nc += 3)
                    for (int nx = 1; nx <= 7; nx += 3)
                        if (check(level, fill, big[i], nx, nc, big[i] + 3, 1)) return 1;
        if (level == RT_X86_AVX2)  // (rt_x86_f64_cols needs AVX2 + FMA: both levels run it)
            for (int64_t K = 1; K < 200; K += 37)
                for (int64_t N = 1; N <= 70; N++)
                    if (check_f64(K, N, 0, N) || check_f64(K, N, N / 3, N - N / 4)) return 1;
    }
    printf("ok %ld\n", checked);
    return 0;
}
