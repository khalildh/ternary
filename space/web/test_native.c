// decoder.c natively, for the checks against examples/hybrid_int_gen.tern (docs/hf_space.md):
//   cc -O2 -fwrapv decoder.c test_native.c -lm -o test_native
//   ./test_native BLOB ids=0,2,1715 n=48 temp=52429 topk=40 seed=7      (temp in Q16; 0: greedy)
// prints the new ids as hybrid_int_gen out=ids does: "[0] id,id,..."
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int dec_init(const uint8_t *blob);
int dec_feed(int64_t tok);
int64_t dec_sample(int64_t temp, int64_t top_k, double seed);

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = aligned_alloc(16, (n + 15) & ~15L);
    if (fread(b, 1, n, f) != (size_t)n) return 1;
    fclose(f);
    if (dec_init(b)) { fprintf(stderr, "dec_init failed\n"); return 1; }
    char *ids = "0";
    long nn = 16, temp = 0, topk = 0;
    double seed = 0;
    for (int i = 2; i < argc; i++) {
        if (!strncmp(argv[i], "ids=", 4)) ids = argv[i] + 4;
        else if (!strncmp(argv[i], "n=", 2)) nn = atol(argv[i] + 2);
        else if (!strncmp(argv[i], "temp=", 5)) temp = atol(argv[i] + 5);
        else if (!strncmp(argv[i], "topk=", 5)) topk = atol(argv[i] + 5);
        else if (!strncmp(argv[i], "seed=", 5)) seed = atof(argv[i] + 5);
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (char *p = ids; *p;) {
        dec_feed(strtol(p, &p, 10));
        if (*p == ',') p++;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double pre = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    printf("[0] ");
    for (long i = 0; i < nn; i++) {
        int64_t t = dec_sample(temp, topk, seed);
        printf(i ? ",%lld" : "%lld", (long long)t);
        if (i < nn - 1) dec_feed(t);
    }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double gen = (t0.tv_sec - t1.tv_sec) + 1e-9 * (t0.tv_nsec - t1.tv_nsec);
    printf("\n");
    fprintf(stderr, "prefill %.3f s, %ld tokens in %.3f s: %.1f tokens/s\n", pre, nn, gen, nn / gen);
    return 0;
}
