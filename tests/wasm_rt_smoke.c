// The C runtime built for WebAssembly (wasm64, docs/wasm.md) against the same runtime built natively: tests/test_wasm.py
// builds this file both ways and compares the output. It exercises the parts most likely to differ: the collector
// (objects held only by C locals across collections, the shadow-stack scan), the integer matmul kernels (SIMDe on
// WebAssembly SIMD), packed-trit products, casts and the counter-based PRNG. Not a tern program: compiled tern code
// on WebAssembly needs tern/wasm.py.
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { int64_t len, cap; int64_t *items; } list_t;
typedef struct tensor tensor_t;
void rt_gc_init(int64_t *globals_start, int64_t *globals_end);
void rt_gc_collect(void);
void *rt_alloc(size_t n);
list_t *rt_list_new(void);
void rt_list_push(list_t *l, int64_t v);
tensor_t *rt_t_new(int64_t dtype, int64_t rank, const int64_t *shape);
tensor_t *rt_t_rand32(const list_t *shape, int64_t seed, int64_t ctr);
tensor_t *rt_t_cast(const tensor_t *a, int64_t d);
int64_t rt_t_matmul(const tensor_t *a, const tensor_t *b);  // an int64 tensor for integer operands
enum { D_TRIT, D_I8, D_I16, D_I32, D_I64, D_F32, D_F64, D_I128, D_PTRIT };

// tensor_t's head (tern/rt_tensor.c): dtype, rank, size, data
static int64_t size_of(const tensor_t *t) { return ((const int64_t *)t)[2]; }
static char *data_of(const tensor_t *t) { return *(char *const *)((const char *)t + 24); }

// the tern code's own symbols the runtime refers to (compiled programs define them)
typedef struct { const char *pc; int32_t line; uint32_t col_file; } tern_pos_t;
const tern_pos_t tern_pos_table[1];
const int64_t tern_pos_count = 0;
const char *const tern_pos_files[1];
static int64_t globals[4];

// Where the chain's head is kept across collections: a C local natively (registers and the stack are scanned); on
// WebAssembly a register of the register file, as translated tern code keeps its values (C's locals are invisible
// to the collector there, so it runs only when the tern code polls: tern/rt_gc.c).
#if defined(__wasm__)
extern int64_t tern_wr[];
#define KEEP(p) (tern_wr[19] = (int64_t)(p))
#else
#define KEEP(p) ((void)(p))
#endif

static uint64_t mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3ull; }

static uint64_t sum_i64(const tensor_t *t) {
    uint64_t h = 0xcbf29ce484222325ull;
    const int64_t *p = (const int64_t *)data_of(t);
    for (int64_t i = 0; i < size_of(t); i++) h = mix(h, (uint64_t)p[i]);
    return h;
}

static tensor_t *ints_tensor(int64_t dtype, int64_t r, int64_t c, int64_t seed, int64_t lo, int64_t hi) {
    int64_t shape[2] = {r, c};
    tensor_t *t = rt_t_new(D_I64, 2, shape);
    int64_t *p = (int64_t *)data_of(t);
    uint64_t x = (uint64_t)seed * 0x9E3779B97F4A7C15ull + 1;
    for (int64_t i = 0; i < r * c; i++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        p[i] = lo + (int64_t)(x % (uint64_t)(hi - lo + 1));
    }
    return dtype == D_I64 ? t : rt_t_cast(t, dtype);
}

int main(void) {
    rt_gc_init(globals, globals + 4);
    // 1. the collector: a linked chain (head: KEEP), with garbage in between and collections
    int64_t *head = NULL;
    for (int64_t i = 0; i < 20000; i++) {
        int64_t *node = rt_alloc(3 * sizeof(int64_t));
        node[0] = (int64_t)head, node[1] = i, node[2] = i * i;
        head = node;
        KEEP(head);
        rt_alloc(200);  // garbage
        if (i % 4000 == 0) rt_gc_collect();
    }
    rt_gc_collect();
    uint64_t h = 0xcbf29ce484222325ull;
    int64_t n = 0;
    for (int64_t *p = head; p; p = (int64_t *)p[0], n++) h = mix(mix(h, (uint64_t)p[1]), (uint64_t)p[2]);
    printf("gc chain %" PRId64 " %016" PRIx64 "\n", n, h);

    // 2. integer products: int8 x int8 -> int64, trit (packed) x int8
    tensor_t *a = ints_tensor(D_I8, 37, 300, 1, -128, 127);
    tensor_t *b = ints_tensor(D_I8, 300, 53, 2, -128, 127);
    printf("matmul i8 %016" PRIx64 "\n", sum_i64((tensor_t *)rt_t_matmul(a, b)));
    tensor_t *w = rt_t_cast(ints_tensor(D_I64, 300, 129, 3, -1, 1), D_PTRIT);
    tensor_t *x = ints_tensor(D_I8, 64, 300, 4, -128, 127);
    printf("matmul ptrit %016" PRIx64 "\n", sum_i64((tensor_t *)rt_t_matmul(x, w)));
    tensor_t *x1 = ints_tensor(D_I8, 1, 300, 5, -128, 127);  // one row: the matvec kernel
    printf("matvec ptrit %016" PRIx64 "\n", sum_i64((tensor_t *)rt_t_matmul(x1, w)));
    tensor_t *a16 = ints_tensor(D_I16, 20, 700, 6, -30000, 30000);
    tensor_t *b16 = ints_tensor(D_I16, 700, 30, 7, -30000, 30000);
    printf("matmul i16 %016" PRIx64 "\n", sum_i64((tensor_t *)rt_t_matmul(a16, b16)));

    // 3. the PRNG and a saturating cast
    list_t *shape = rt_list_new();
    rt_list_push(shape, 50), rt_list_push(shape, 70);
    tensor_t *r = rt_t_rand32(shape, 1234, 5);
    printf("rand32 %016" PRIx64 "\n", sum_i64(rt_t_cast(r, D_I64)));
    printf("cast i8 %016" PRIx64 "\n", sum_i64(rt_t_cast(rt_t_cast(ints_tensor(D_I64, 9, 9, 8, -1000, 1000), D_I8), D_I64)));

    // 4. the chain is still intact after all that allocation
    rt_gc_collect();
    uint64_t h2 = 0xcbf29ce484222325ull;
    for (int64_t *p = head; p; p = (int64_t *)p[0]) h2 = mix(mix(h2, (uint64_t)p[1]), (uint64_t)p[2]);
    printf("gc chain again %s\n", h2 == h ? "ok" : "CORRUPT");
    return 0;
}
