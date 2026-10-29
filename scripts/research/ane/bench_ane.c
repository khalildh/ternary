// Time Core ML predictions of a compiled model through the shim (examples/ane/ane_shim.m), inputs filled with
// small random integers, outputs into the shim's preallocated (IOSurface-backed) buffers.
//   clang -O2 -o build/ane/bench_ane scripts/research/ane/bench_ane.c build/ane/libane_shim.dylib
//   build/ane/bench_ane MODEL.mlmodelc [units 0] [runs 20] [surfaces 1]
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void *ane_open_ex(const char *path, int64_t units, int64_t surfaces);
const char *ane_error(void);
int64_t ane_n_inputs(void *h);
int64_t ane_in_count(void *h, int64_t i);
int64_t ane_in_write_i8(void *h, int64_t i, const int8_t *src, int64_t n);
int64_t ane_iosurface(void *h);
int64_t ane_out_backed(void *h);
double ane_bench(void *h, int64_t n);

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s MODEL.mlmodelc [units] [runs] [surfaces]\n", argv[0]); return 2; }
    int64_t units = argc > 2 ? atoll(argv[2]) : 0, runs = argc > 3 ? atoll(argv[3]) : 20;
    int64_t surf = argc > 4 ? atoll(argv[4]) : 1;
    void *h = ane_open_ex(argv[1], units, surf);
    if (!h) { fprintf(stderr, "open: %s\n", ane_error()); return 1; }
    srand(1);
    for (int64_t i = 0; i < ane_n_inputs(h); i++) {
        int64_t n = ane_in_count(h, i);
        int8_t *b = malloc(n);
        for (int64_t j = 0; j < n; j++) b[j] = (int8_t)(rand() % 9 - 4);
        ane_in_write_i8(h, i, b, n);
        free(b);
    }
    double t = ane_bench(h, runs);
    if (t < 0) { fprintf(stderr, "run: %s\n", ane_error()); return 1; }
    printf("%.6f s/run iosurface=%lld backed=%lld\n", t, (long long)ane_iosurface(h), (long long)ane_out_backed(h));
    return 0;
}
