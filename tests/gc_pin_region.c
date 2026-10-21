// Exercises the collector's second heap region (tern/rt_gc.c "page-locked pages") without a GPU:
// it installs its own rt_gc_pin_hook, which returns an ordinary mmap -- deliberately small, so the
// heap fills the arena and spills back into the reserved range, and deliberately not page-aligned
// and not zeroed, so the alignment and zeroing the collector does are used. Then it builds a graph
// of objects of every shape (small and large, atomic and pointer-holding), churns enough garbage
// to force collections, and checks every object's contents and every pointer afterwards.
//
//   gc_pin_region [graph depth] [churn iterations]
//
// prints "nodes=N in_arena=K arena_mb=M calls=C" and exits nonzero on any damage. Driven by
// tests/test_gc.py::test_page_locked_region, with and without TERN_GC_STRESS.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void rt_gc_init(int64_t *lo, int64_t *hi);
void rt_gc_collect(void);

// the rest of the runtime, as far as rt_gc.c is concerned
void rt_error(const char *m) {
    fprintf(stderr, "rt_error: %s\n", m);
    exit(2);
}
int64_t rt_error_handler;
#if defined(__x86_64__)
static __thread int64_t xregs[32];
int64_t *rt_x86_regs(void) { return xregs; }
#endif

extern char *(*rt_gc_pin_hook)(size_t *bytes);
static char *arena_base;
static size_t arena_len;
static int arena_calls;

static char *fake_pin(size_t *bytes) {
    arena_calls++;
    size_t n = *bytes > (24u << 20) ? 24u << 20 : *bytes;  // small on purpose: the heap must outgrow it
    char *p = mmap(NULL, n + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) return NULL;
    memset(p, 0xa5, n + 4096);  // not zero: the collector must zero what it hands out as zeroed
    arena_base = p + 4096 - 64;  // 64-byte aligned, not page-aligned: the collector skips the rest
    arena_len = n;
    *bytes = n;
    return arena_base;
}

__attribute__((constructor)) static void install(void) { rt_gc_pin_hook = fake_pin; }

// ---- a graph the collector must keep intact
typedef struct node {
    struct node *left, *right;
    char *data;  // atomic, of `len` bytes, every byte equal to `tag`
    size_t len;
    unsigned tag, check;
} node_t;

// The roots, in slots registered with rt_gc_init as a compiled program registers its globals: the
// graph has to stay alive through those, not through a leftover stack word. globals[1] holds a
// 16 MB block, live for the whole run, so the heap stays past the size at which the collector asks
// for an arena even under TERN_GC_STRESS, where every allocation collects.
static int64_t globals[2];
#define ROOT ((node_t *)(uintptr_t)globals[0])

static unsigned long seed = 12345;
static unsigned rnd(unsigned n) {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    return (unsigned)((seed >> 33) % n);
}
static unsigned sum_of(const node_t *n) { return (unsigned)(n->len ^ (n->tag * 2654435761u)); }

static node_t *make(unsigned depth) {
    node_t *n = rt_alloc(sizeof *n);
    n->tag = rnd(251) + 1;
    n->len = rnd(16) == 0 ? (size_t)(1 + rnd(40)) * 8192 : (size_t)(1 + rnd(900));  // some are large
    n->data = rt_alloc_atomic(n->len);
    memset(n->data, (int)n->tag, n->len);
    n->check = sum_of(n);
    n->left = n->right = NULL;
    if (depth) {
        n->left = make(depth - 1);
        if (rnd(3)) n->right = make(depth - 1);
    }
    return n;
}

static size_t counted, in_arena;
static void check(const node_t *n) {
    if (!n) return;
    counted++;
    if (n->check != sum_of(n)) {
        fprintf(stderr, "FAIL: a node's header was overwritten\n");
        exit(1);
    }
    for (size_t i = 0; i < n->len; i++)
        if ((unsigned char)n->data[i] != (unsigned char)n->tag) {
            fprintf(stderr, "FAIL: payload byte %zu of %zu is %u, want %u\n", i, n->len,
                    (unsigned)(unsigned char)n->data[i], n->tag);
            exit(1);
        }
    if (arena_base && n->data >= arena_base && n->data < arena_base + arena_len) in_arena++;
    check(n->left);
    check(n->right);
}

int main(int argc, char **argv) {
    unsigned depth = argc > 1 ? (unsigned)atoi(argv[1]) : 8;
    int churn = argc > 2 ? atoi(argv[2]) : 5000;
    rt_gc_init(globals, globals + 2);
    // past the size at which the collector asks for an arena at all (rt_gc.c PIN_MIN_HEAP)
    globals[1] = (int64_t)(uintptr_t)rt_alloc_atomic(16 << 20);
    memset((void *)(uintptr_t)globals[1], 3, 16 << 20);
    globals[0] = (int64_t)(uintptr_t)make(depth);  // (held on the stack while it is built)
    for (int i = 0; i < churn; i++) {  // garbage of every shape, with the graph live throughout
        size_t k = rnd(64) == 0 ? (size_t)(1 + rnd(60)) * 8192 : (size_t)(1 + rnd(4000));
        char *q = rt_alloc_atomic(k);
        q[0] = q[k - 1] = 7;
        int64_t *z = rt_alloc(8 * (1 + rnd(40)));  // zeroed, and scanned for pointers
        if (z[0]) {
            fprintf(stderr, "FAIL: rt_alloc returned memory that was not zeroed\n");
            return 1;
        }
        z[0] = (int64_t)(uintptr_t)q;
    }
    rt_gc_collect();
    rt_gc_collect();
    check(ROOT);
    printf("nodes=%zu in_arena=%zu arena_mb=%zu calls=%d\n", counted, in_arena, arena_len >> 20, arena_calls);
    if (arena_calls > 1) {
        fprintf(stderr, "FAIL: the collector must ask for an arena at most once\n");
        return 1;
    }
    return 0;
}
