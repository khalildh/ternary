// decoder.c (+ tool_nets.c) natively, for the checks against examples/hybrid_int_gen.tern and the tool nets'
// Python reference (docs/hf_space.md):
//   cc -O2 -fwrapv decoder.c tool_nets.c test_native.c -lm -o test_native
//   ./test_native BLOB ids=0,2,1715 n=48 temp=52429 topk=40 seed=7      (temp in Q16; 0: greedy)
//   ./test_native BLOB tools=TOOLS ids=... n=48                          with the tool nets (space/web/toolnets.py)
//   ./test_native BLOB tools=TOOLS ids=... trace=1                       the nets' outputs at every position
// prints the new ids as hybrid_int_gen out=ids does: "[0] id,id,..."; with tools also "[f] 0,1,..." (1: forced).
// trace=1 prints per position "p forced fire,notfire,c0,..,c17 ..." (one field per tool), toolnets.Reference.trace.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int dec_init(const uint8_t *blob);
int dec_feed(int64_t tok);
int64_t dec_sample(int64_t temp, int64_t top_k, double seed);
int64_t dec_tmax(void);
int tn_init(const uint8_t *blob, int64_t tmax);
void tn_enable(int on);
int64_t tn_forced(void);
int64_t tn_out(int t, int what);
int64_t tn_count(void);
int64_t tn_nb(void);
int tn_err(void);
int64_t tn_wire(int t, int64_t w);
int64_t tn_wires(int t);

static uint8_t *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = aligned_alloc(16, (n + 15) & ~15L);
    if (fread(b, 1, n, f) != (size_t)n) exit(1);
    fclose(f);
    return b;
}

static void trace_line(long p) {
    printf("%ld %lld", p, (long long)tn_forced());
    for (int t = 0; t < tn_count(); t++) {
        printf(" %lld,%lld", (long long)tn_out(t, 0), (long long)tn_out(t, 1));
        for (int b = 0; b < tn_nb(); b++) printf(",%lld", (long long)tn_out(t, 2 + b));
    }
    printf("\n");
}

int main(int argc, char **argv) {
    if (dec_init(slurp(argv[1]))) { fprintf(stderr, "dec_init failed\n"); return 1; }
    char *ids = "0", *tools = NULL;
    long nn = 16, temp = 0, topk = 0, trace = 0, dump = -1;
    double seed = 0;
    for (int i = 2; i < argc; i++) {
        if (!strncmp(argv[i], "ids=", 4)) ids = argv[i] + 4;
        else if (!strncmp(argv[i], "n=", 2)) nn = atol(argv[i] + 2);
        else if (!strncmp(argv[i], "temp=", 5)) temp = atol(argv[i] + 5);
        else if (!strncmp(argv[i], "topk=", 5)) topk = atol(argv[i] + 5);
        else if (!strncmp(argv[i], "seed=", 5)) seed = atof(argv[i] + 5);
        else if (!strncmp(argv[i], "tools=", 6)) tools = argv[i] + 6;
        else if (!strncmp(argv[i], "trace=", 6)) trace = atol(argv[i] + 6);
        else if (!strncmp(argv[i], "dump=", 5)) dump = atol(argv[i] + 5);      // tool dump's wires per position
    }
    if (tools) {
        int rc = tn_init(slurp(tools), dec_tmax());
        if (rc) { fprintf(stderr, "tn_init failed: %d\n", rc); return 1; }
    } else tn_enable(0);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    long p = 0;
    for (char *q = ids; *q;) {
        if (dec_feed(strtol(q, &q, 10))) { fprintf(stderr, "feed failed at %ld\n", p); return 1; }
        if (trace) trace_line(p);
        if (dump >= 0) {
            printf("%ld", p);
            for (int64_t w = 0; w < tn_wires((int)dump); w++) printf(" %lld", (long long)tn_wire((int)dump, w));
            printf("\n");
        }
        p++;
        if (*q == ',') q++;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double pre = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    if (dump >= 0) return 0;
    if (trace) { fprintf(stderr, "%ld positions in %.3f s, tn_err %d\n", p, pre, tn_err()); return tn_err() != 0; }
    static int forced[1 << 16];
    printf("[0] ");
    for (long i = 0; i < nn; i++) {
        forced[i] = tools && tn_forced() >= 0;
        int64_t t = dec_sample(temp, topk, seed);
        printf(i ? ",%lld" : "%lld", (long long)t);
        if (i < nn - 1) dec_feed(t);
    }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double gen = (t0.tv_sec - t1.tv_sec) + 1e-9 * (t0.tv_nsec - t1.tv_nsec);
    printf("\n");
    if (tools) {
        printf("[f] ");
        for (long i = 0; i < nn; i++) printf(i ? ",%d" : "%d", forced[i]);
        printf("\n");
    }
    fprintf(stderr, "prefill %.3f s, %ld tokens in %.3f s: %.1f tokens/s, tn_err %d\n", pre, nn, gen, nn / gen, tn_err());
    return 0;
}
