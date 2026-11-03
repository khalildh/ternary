// Element access and `parallel for` on the CPU, for compiled tern programs.
//
// rt_par_for runs an outlined loop body fn(ctx, i) for lo <= i < hi on all cores with GCD
// (dispatch_apply over contiguous chunks). ctx is a snapshot of the outside variables the
// body reads (one 8-byte slot each, described by `desc`, see tern/compiler.py).
//
// Thread safety: the compiler only accepts bodies that never allocate (no lists, closures,
// tvec / number / vector results, no push or print), so worker threads never enter the
// garbage collector and never touch its state; they only read the snapshot, read arrays and
// write element i of written arrays. The calling thread is blocked in dispatch_apply (and
// runs chunks itself), so nothing else allocates while the loop runs. A future thread-safe
// GC does not change this. If an iteration fails (index out of range, division by zero...)
// rt_error ends the program; when several iterations fail, which message is printed is
// unspecified (the sequential interpreter reports the lowest i).
//
// Reductions (`parallel sum / min / max / all / any`): rt_par_reduce runs body(ctx, i) -> value
// over the same chunks; each chunk combines its values left to right, then the chunk results
// are combined in chunk order. The combination is tern's wrapping + (rt_add: addition modulo
// 3^40, associative and commutative) or min / max, so the result is bit-identical to the
// interpreter's left-to-right fold for any chunking (see tern/parallel.py).
//
// Nesting: a parallel loop or reduction started inside a parallel body (a reduction in the
// body, or in a function the body calls) runs sequentially on its thread (par_depth).
//
// TERN_PARALLEL=seq runs every parallel loop sequentially on the calling thread (for timing
// and debugging); TERN_PARALLEL=cpu makes `gpu parallel for` loops use this CPU path.

#include "rt_platform.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { int64_t len; int64_t *v; } ints_t;            // must match rt.c
typedef struct { int64_t len; double *v; } fvec_t;             // must match rt.c
typedef struct { int64_t len, cap; int64_t *items; } list_t;   // must match rt.c

void rt_error(const char *msg);
void *rt_alloc_atomic_zeroed(size_t n);
int64_t rt_add(int64_t a, int64_t b);

static char errbuf[256];

static void check_index(int64_t i, int64_t len) {
    if (i < 0 || i >= len) {
        snprintf(errbuf, sizeof errbuf, "index %lld out of range for length %lld", (long long)i, (long long)len);
        rt_error(errbuf);
    }
}

// -- slices a[lo..hi] (half-open, a new value; lists are copied shallowly). tvec: rt_tvec.c,
// str: rt_std.c

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);

static void check_slice(int64_t lo, int64_t hi, int64_t len) {
    if (lo < 0 || lo > hi || hi > len) {
        snprintf(errbuf, sizeof errbuf, "slice %lld..%lld out of range for length %lld", (long long)lo, (long long)hi,
                 (long long)len);
        rt_error(errbuf);
    }
}

list_t *rt_list_slice(const list_t *l, int64_t lo, int64_t hi) {
    check_slice(lo, hi, l->len);
    list_t *r = rt_alloc(sizeof *r);
    int64_t n = hi - lo;
    if (n) {
        int64_t *items = rt_alloc(n * sizeof(int64_t));
        memcpy(items, l->items + lo, n * sizeof(int64_t));
        r->items = items, r->len = r->cap = n;
    }
    return r;
}

ints_t *rt_ints_slice(const ints_t *x, int64_t lo, int64_t hi) {  // header and data in one allocation
    check_slice(lo, hi, x->len);
    int64_t n = hi - lo;
    ints_t *r = rt_alloc_atomic(sizeof *r + sizeof(int64_t) * (n ? n : 1));
    r->len = n, r->v = (int64_t *)(r + 1);
    memcpy(r->v, x->v + lo, n * sizeof(int64_t));
    return r;
}

fvec_t *rt_fvec_slice(const fvec_t *x, int64_t lo, int64_t hi) {
    check_slice(lo, hi, x->len);
    int64_t n = hi - lo;
    fvec_t *r = rt_alloc_atomic(sizeof *r + sizeof(double) * (n ? n : 1));
    r->len = n, r->v = (double *)(r + 1);
    memcpy(r->v, x->v + lo, n * sizeof(double));
    return r;
}

// -- element assignment (a[i] = v) and float-vector indexing

void rt_list_set(list_t *l, int64_t i, int64_t v) { check_index(i, l->len); l->items[i] = v; }
void rt_ints_set(ints_t *x, int64_t i, int64_t v) { check_index(i, x->len); x->v[i] = v; }
void rt_fvec_set(fvec_t *x, int64_t i, int64_t bits) { check_index(i, x->len); memcpy(&x->v[i], &bits, 8); }
int64_t rt_fvec_get(const fvec_t *x, int64_t i) {
    check_index(i, x->len);
    int64_t bits;
    memcpy(&bits, &x->v[i], 8);
    return bits;
}

static void check_len(const char *name, int64_t n) {
    if (n < 0) {
        snprintf(errbuf, sizeof errbuf, "%s() needs a non-negative int, got %lld", name, (long long)n);
        rt_error(errbuf);
    }
}

// Header and data in one allocation, like rt.c's vectors (data 16-byte aligned after the header).
ints_t *rt_ints_zeros(int64_t n) {
    check_len("ints_zeros", n);
    ints_t *x = rt_alloc_atomic_zeroed(sizeof *x + sizeof(int64_t) * (n ? n : 1));
    x->len = n;
    x->v = (int64_t *)(x + 1);
    return x;
}

fvec_t *rt_floats_zeros(int64_t n) {
    check_len("floats_zeros", n);
    fvec_t *x = rt_alloc_atomic_zeroed(sizeof *x + sizeof(double) * (n ? n : 1));
    x->len = n;
    x->v = (double *)(x + 1);
    return x;
}

// -- parallel for

typedef void (*par_body)(int64_t *ctx, int64_t i);

// desc: one entry per ctx slot, ';'-separated: kind, access, ':', name. kind: s scalar,
// I ints, F floats, L list, T tvec; access: w written in the body, r read, a passed whole
// (len, tvec_*). A written array must not be the same object as any other array slot.
void rt_par_check_alias(const char *desc, const int64_t *ctx) {
    char kinds[64], acc[64];
    const char *names[64];
    int k = 0;
    for (const char *p = desc; *p && k < 64; k++) {
        kinds[k] = p[0];
        acc[k] = p[1];
        names[k] = p + 3;
        p = strchr(p, ';');
        if (!p) { k++; break; }
        p++;
    }
    for (int w = 0; w < k; w++) {
        if (acc[w] != 'w') continue;
        for (int o = 0; o < k; o++) {
            if (o == w || kinds[o] == 's' || ctx[o] != ctx[w]) continue;
            int lw = (int)strcspn(names[w], ";"), lo = (int)strcspn(names[o], ";");
            snprintf(errbuf, sizeof errbuf,
                     "parallel for: '%.*s' and '%.*s' are the same array; an array written in the body "
                     "cannot also be used under another name", lw, names[w], lo, names[o]);
            rt_error(errbuf);
        }
    }
}

int rt_par_mode(void) {  // 0 default, 1 seq, 2 cpu
#if defined(__wasm__)
    return 1;  // WebAssembly: tern code (a loop body) runs on the one thread that owns the register file (rt_wasm.c)
#endif
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("TERN_PARALLEL");
        mode = e && !strcmp(e, "seq") ? 1 : e && !strcmp(e, "cpu") ? 2 : 0;
    }
    return mode;
}

void rt_thread_overflow_guard(void);  // tern/rt.c

static __thread int par_depth;  // > 0 while this thread runs a parallel body

int rt_par_nested(void) { return par_depth > 0; }

static uint64_t chunk_count(uint64_t n) {
    static long ncpu;
    if (!ncpu) ncpu = sysconf(_SC_NPROCESSORS_ONLN) > 0 ? sysconf(_SC_NPROCESSORS_ONLN) : 1;
    uint64_t chunks = (uint64_t)ncpu * 8;  // a few chunks per core balances uneven iterations
    return chunks > n ? n : chunks;
}

typedef int64_t (*par_value)(int64_t *ctx, int64_t i);

// A loop body or value (a translated tern function) called from C: on WebAssembly through the trampoline
// (tern/rt_wasm.c: an indirect call needs the callee's exact type), elsewhere directly.
#if defined(__wasm__)
int64_t rt_wasm_call(const void *fn, int64_t a, int64_t b);
#define CALL_BODY(f, ctx, i) ((void)rt_wasm_call((const void *)(f), (int64_t)(ctx), (i)))
#define CALL_VALUE(f, ctx, i) rt_wasm_call((const void *)(f), (int64_t)(ctx), (i))
#else
#define CALL_BODY(f, ctx, i) (f)((ctx), (i))
#define CALL_VALUE(f, ctx, i) (f)((ctx), (i))
#endif

// One parallel loop: iterations lo .. lo + n - 1 in `chunks` contiguous chunks (the first `extra` one longer).
typedef struct {
    par_body body;
    par_value value;
    int64_t *ctx, lo, op, *part;  // part: a reduction's per-chunk results
    uint64_t chunks, size, extra;
} par_job_t;

static void run_chunk(void *p, size_t c) {
    const par_job_t *j = p;
    uint64_t start = c * j->size + (c < j->extra ? c : j->extra);
    uint64_t end = start + j->size + (c < j->extra);
    rt_thread_overflow_guard();  // a worker thread: recursion in the body may overflow (tern/rt.c)
    par_depth++;
    for (uint64_t k = start; k < end; k++) CALL_BODY(j->body, j->ctx, j->lo + (int64_t)k);
    par_depth--;
}

void rt_par_run_cpu(par_body fn, int64_t *ctx, int64_t lo, int64_t hi) {
    if (hi <= lo) return;
    uint64_t n = (uint64_t)hi - (uint64_t)lo;
    if (n == 1 || rt_par_mode() == 1 || par_depth) {
        par_depth++;
        for (int64_t i = lo; i < hi; i++) CALL_BODY(fn, ctx, i);
        par_depth--;
        return;
    }
    par_job_t job = {.body = fn, .ctx = ctx, .lo = lo, .chunks = chunk_count(n)};
    job.size = n / job.chunks, job.extra = n % job.chunks;
    dispatch_apply_f(job.chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, run_chunk);
}

// -- reductions. op: 0 sum, 1 min, 2 max, 3 all (Kleene and = min), 4 any (or = max)

int64_t rt_par_combine(int64_t op, int64_t a, int64_t b) {
    if (op == 0) return rt_add(a, b);
    if (op == 1 || op == 3) return a < b ? a : b;
    return a > b ? a : b;
}

static void reduce_chunk(void *p, size_t c) {
    const par_job_t *j = p;
    uint64_t start = c * j->size + (c < j->extra ? c : j->extra);
    uint64_t end = start + j->size + (c < j->extra);
    rt_thread_overflow_guard();
    par_depth++;
    int64_t acc = CALL_VALUE(j->value, j->ctx, j->lo + (int64_t)start);
    for (uint64_t k = start + 1; k < end; k++) acc = rt_par_combine(j->op, acc, CALL_VALUE(j->value, j->ctx, j->lo + (int64_t)k));
    par_depth--;
    j->part[c] = acc;
}

static const char *const reduce_names[] = {"sum", "min", "max", "all", "any"};

// The result for an empty range (lo >= hi): 0, true, false, or the interpreter's error.
int64_t rt_par_reduce_empty(int64_t op, int64_t lo, int64_t hi) {
    if (op == 0) return 0;
    if (op == 3) return 1;
    if (op == 4) return -1;
    snprintf(errbuf, sizeof errbuf, "parallel %s over an empty range (%lld..%lld)", reduce_names[op],
             (long long)lo, (long long)hi);
    rt_error(errbuf);
    return 0;
}

int64_t rt_par_reduce_cpu(par_value fn, int64_t *ctx, int64_t lo, int64_t hi, int64_t op) {
    if (hi <= lo) return rt_par_reduce_empty(op, lo, hi);
    uint64_t n = (uint64_t)hi - (uint64_t)lo;
    if (n == 1 || rt_par_mode() == 1 || par_depth) {
        par_depth++;
        int64_t acc = CALL_VALUE(fn, ctx, lo);
        for (int64_t i = lo + 1; i < hi; i++) acc = rt_par_combine(op, acc, CALL_VALUE(fn, ctx, i));
        par_depth--;
        return acc;
    }
    par_job_t job = {.value = fn, .ctx = ctx, .lo = lo, .op = op, .chunks = chunk_count(n)};
    job.size = n / job.chunks, job.extra = n % job.chunks;
    int64_t *part = job.part = malloc(job.chunks * sizeof(int64_t));  // plain ints, so invisible to the GC is fine
    dispatch_apply_f(job.chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, reduce_chunk);
    int64_t acc = part[0];
    for (uint64_t c = 1; c < job.chunks; c++) acc = rt_par_combine(op, acc, part[c]);
    free(part);
    return acc;
}

int64_t rt_par_reduce(const char *desc, int64_t *ctx, par_value fn, int64_t lo, int64_t hi, int64_t op) {
    rt_par_check_alias(desc, ctx);
    return rt_par_reduce_cpu(fn, ctx, lo, hi, op);
}

void rt_par_for(const char *desc, int64_t *ctx, par_body fn, int64_t lo, int64_t hi) {
    rt_par_check_alias(desc, ctx);
    rt_par_run_cpu(fn, ctx, lo, hi);
}

// ---------------------------------------------------------------- binary bit operations
// bit_and / bit_or / bit_xor / bit_shl / bit_shr (docs/LANGUAGE.md section 13): the 64-bit two's
// complement operation on the ints (every tern int fits in 64 bits), the result reduced into the
// 40-trit range like + (tern/interp.py bit_builtins; tern/msl.py t_wrap64 on the GPU).

static int64_t wrap64(int64_t r) {
    const int64_t TM = 6078832729528464400LL;      // INT_MAX = (3^40 - 1) / 2
    const uint64_t MOD3 = 12157665459056928801ULL; // 3^40
    if (r > TM) return (int64_t)((uint64_t)r - MOD3);
    if (r < -TM) return (int64_t)((uint64_t)r + MOD3);
    return r;
}

static void bit_shift_check(const char *name, int64_t k) {
    if (k < 0 || k > 63) {
        char msg[96];
        snprintf(msg, sizeof msg, "%s: shift %lld out of range 0..63", name, (long long)k);
        rt_error(msg);
    }
}

int64_t rt_bit_and(int64_t a, int64_t b) { return wrap64(a & b); }
int64_t rt_bit_or(int64_t a, int64_t b) { return wrap64(a | b); }
int64_t rt_bit_xor(int64_t a, int64_t b) { return wrap64(a ^ b); }
int64_t rt_bit_shl(int64_t a, int64_t k) {
    bit_shift_check("bit_shl", k);
    return wrap64((int64_t)((uint64_t)a << k));
}
int64_t rt_bit_shr(int64_t a, int64_t k) {
    bit_shift_check("bit_shr", k);
    return a >> k;
}
