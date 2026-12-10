// Runtime support for compiled tern programs.
//
// The compiler inlines the common cases (results that stay inside the 40-trit
// range) and calls these for everything else: wrapping after overflow, balanced
// division, trit-wise logic on ints, and printing. Semantics must match
// tern/runtime.py exactly; tests/test_compiler.py checks that differentially.

#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <unistd.h>
#include <pthread.h>
#include <signal.h>
#include "rt_platform.h"

typedef __int128 i128;

// Allocation goes through the garbage collector (tern/rt_gc.c); malloc'd memory is not
// scanned, so it may hold collected objects only if something else keeps them alive.
void *rt_alloc(size_t n);                // zeroed, scanned for pointers
void *rt_alloc_atomic(size_t n);         // not zeroed, never scanned (pointer-free data)
void *rt_alloc_atomic_zeroed(size_t n);  // zeroed, never scanned

#define TRITS 40
static const i128 MODULUS = (i128)12157665459056928801ULL;  // 3^40
static const int64_t INT_MAX_T = 6078832729528464400LL;      // (3^40 - 1) / 2

static int64_t wrap(i128 x) {
    i128 r = (x + INT_MAX_T) % MODULUS;
    if (r < 0) r += MODULUS;
    return (int64_t)(r - INT_MAX_T);
}

int64_t rt_add(int64_t a, int64_t b) { return wrap((i128)a + b); }
int64_t rt_sub(int64_t a, int64_t b) { return wrap((i128)a - b); }
int64_t rt_mul(int64_t a, int64_t b) { return wrap((i128)a * b); }

// Runtime errors carry the source position of the tern code that failed, at no cost on the hot
// path: the compiler labels the return address of every call it emits for a positioned node and
// lists them in _tern_pos_table (CodeGen.position_table in tern/compiler.py). rt_error walks the
// frame-pointer chain (always kept on arm64 Darwin, and by the generated code) and reports the
// first return address in the table: the innermost tern call site, i.e. the builtin call, the
// operator, the index or the condition the interpreter would blame. Inline checks branch to
// per-site cold stubs that call rt_error, so they are found the same way. Works on any thread
// (parallel-for workers, tasks).
//
// Output: "error: line:col: msg" (an imported module's errors: "error: file:line:col: msg"), as
// the interpreter's TernError text. With TERN_ERROR_FILE set (`python -m tern.compiler --run`),
// the text goes to that file instead, as "file\nline:col: msg", for the CLI to render with the
// source line, caret and hint.
typedef struct { const char *pc; int32_t line; uint32_t col_file; } tern_pos_t;
extern const tern_pos_t tern_pos_table[];
extern const int64_t tern_pos_count;
extern const char *const tern_pos_files[];

static const tern_pos_t *pos_of(const void *pc) {
    for (int64_t i = 0; i < tern_pos_count; i++)
        if (tern_pos_table[i].pc == pc) return &tern_pos_table[i];
    return NULL;
}

// the tern source line of a call site's return address, -1 if pc is none (TERN_GPU_BATCH_PROF=3)
int rt_pos_line(const void *pc) {
    const tern_pos_t *p = pos_of(pc);
    return p ? p->line : -1;
}

static const tern_pos_t *error_pos(void **fp) {
    for (int depth = 0; fp && depth < 100000; depth++) {
        const tern_pos_t *p = pos_of(fp[1]);
        if (p) return p;
        void **next = fp[0];
        if (next <= fp || ((uintptr_t)next & 7)) break;  // the chain only goes up the stack
        fp = next;
    }
    return NULL;
}

// on_error(f) (docs/LANGUAGE.md §26): the closure called with the message of the program's first runtime error, after
// it is reported and before the program exits (status 1). An error inside the handler is reported too, then exits.
int64_t rt_error_handler;
static _Thread_local int in_handler;
int64_t rt_call_closure(int64_t closure, const int64_t *args);  // tern/rt_conc.c (rt_x86.c)

int64_t rt_on_error(int64_t closure) {
    rt_error_handler = closure;
    return 0;
}

static void report(const tern_pos_t *p, const char *msg) {
    static atomic_int failing;
    if (!in_handler && atomic_exchange(&failing, 1)) for (;;) pause();  // another thread is reporting (and exiting)
    fflush(stdout);
    char where[1100] = "";
    const char *file = NULL;
    if (p) {
        file = tern_pos_files[p->col_file >> 20];
        if (file) snprintf(where, sizeof where, "%s:%d:%d: ", file, p->line, (int)(p->col_file & 0xfffff));
        else snprintf(where, sizeof where, "%d:%d: ", p->line, (int)(p->col_file & 0xfffff));
    }
    const char *out = getenv("TERN_ERROR_FILE");
    FILE *f = out && *out ? fopen(out, "w") : NULL;
    if (f) {
        fprintf(f, "%s\n%s%s", file ? file : "", where, msg);
        fclose(f);
    } else {
        fprintf(stderr, "error: %s%s%s\n", in_handler ? "(in the on_error handler) " : "", where, msg);
    }
    if (rt_error_handler && !in_handler) {
        in_handler = 1;
        size_t n = strlen(msg);
        char *s = rt_alloc_atomic(n + 1);
        memcpy(s, msg, n + 1);
        int64_t args[8] = {(int64_t)s};
        rt_call_closure(rt_error_handler, args);
        fflush(stdout);
    }
    exit(1);
}

// A GPU batch (tern/rt_gpu_batch.m) waits for its queued work first: an error a queued op found
// precedes this one in program order and is reported instead (at that op's position).
void (*rt_error_hook)(void);

#if defined(__wasm__)
void **rt_wasm_frame(void);  // tern/rt_wasm.c: {the tern code's x29, x30}, as rt_error's frame record on ARM
#define RT_FRAME0() rt_wasm_frame()
#else
#define RT_FRAME0() ((void **)__builtin_frame_address(0))
#endif

__attribute__((noinline)) void rt_error(const char *msg) {
    if (rt_error_hook) rt_error_hook();
    report(error_pos(RT_FRAME0()), msg);
}

// The return addresses up the caller's frame chain (at most max): a call site to report an error at
// later (rt_error_traced), as rt_error would have now.
__attribute__((noinline)) int rt_error_trace(void **pcs, int max) {
    void **fp = RT_FRAME0();
    int n = 0;
    for (; fp && n < max; n++) {
        pcs[n] = fp[1];
        void **next = fp[0];
        if (next <= fp || ((uintptr_t)next & 7)) {
            n++;
            break;
        }
        fp = next;
    }
    return n;
}

void rt_error_traced(void *const *pcs, int n, const char *msg) {
    const tern_pos_t *p = NULL;
    for (int i = 0; i < n && !p; i++) p = pos_of(pcs[i]);
    report(p, msg);
}

// Stack overflow (deep recursion) on any thread: a SIGSEGV / SIGBUS just below the faulting
// thread's stack, handled on that thread's alternate stack, becomes the interpreter's error
// "stack overflow (recursion too deep)" instead of a bare crash. The main thread gets its
// alternate stack here; spawned tasks (tern/rt_conc.c) and parallel-loop workers (tern/rt_par.c)
// call rt_thread_overflow_guard() first (sigaltstack is per thread). Any other fault keeps the
// default action.
#define STACK_OVERFLOW_MSG "stack overflow (recursion too deep)"
#define ALT_STACK_SIZE ((size_t)64 << 10)

static void on_fault(int sig, siginfo_t *info, void *ctx) {
    (void)ctx;
    char *a = (char *)info->si_addr;
    pthread_t t = pthread_self();  // the faulting thread: its stack bounds
    char *lo = rt_stack_hi(t) - rt_stack_size(t);
    if (a >= lo - (1 << 20) && a < lo + (64 << 10)) report(NULL, STACK_OVERFLOW_MSG);
    signal(sig, SIG_DFL);  // not an overflow: fault again with the default action
}

static pthread_key_t alt_key;  // a thread's malloc'd alternate stack, freed when the thread exits

static void free_alt_stack(void *p) {
    stack_t ss = {.ss_flags = SS_DISABLE};
    sigaltstack(&ss, NULL);
    free(p);
}

// Give the calling thread an alternate signal stack, once, so on_fault can run when its own
// stack is exhausted.
void rt_thread_overflow_guard(void) {
    static __thread int guarded;
    if (guarded) return;
    guarded = 1;
    void *alt = malloc(ALT_STACK_SIZE);
    if (!alt) return;
    stack_t ss = {.ss_sp = alt, .ss_size = ALT_STACK_SIZE, .ss_flags = 0};
    if (sigaltstack(&ss, NULL)) {
        free(alt);
        return;
    }
    pthread_setspecific(alt_key, alt);
}

static void stdout_init(void);

__attribute__((constructor)) static void install_overflow_handler(void) {
    stdout_init();  // (below, with print)
    pthread_key_create(&alt_key, free_alt_stack);
    static char alt[ALT_STACK_SIZE];
    stack_t ss = {.ss_sp = alt, .ss_size = sizeof alt, .ss_flags = 0};
    sigaltstack(&ss, NULL);
    struct sigaction sa = {0};
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}

// For errors the interpreter reports without a position.
void rt_error_nopos(const char *msg) { report(NULL, msg); }

// Quotient rounded to nearest, ties toward zero; remainder r = a - q*b, |r| <= |b|/2.
static int64_t bdiv(int64_t a, int64_t b) {
    if (b == 0) rt_error("division by zero");
    i128 A = a, B = b;
    i128 q = A / B;  // truncates toward zero
    i128 r = A - q * B;
    i128 r2 = 2 * (r < 0 ? -r : r), bb = B < 0 ? -B : B;
    if (r2 > bb) q += ((r < 0) == (B < 0)) ? 1 : -1;  // ties (r2 == bb) stay toward zero
    return (int64_t)q;
}

int64_t rt_div(int64_t a, int64_t b) { return wrap(bdiv(a, b)); }
int64_t rt_mod(int64_t a, int64_t b) { return a - bdiv(a, b) * b; }

static void negative_shift(int64_t k) {
    char buf[64];
    snprintf(buf, sizeof buf, "negative shift %lld", (long long)k);
    rt_error(buf);
}

int64_t rt_shl(int64_t a, int64_t k) {
    if (k < 0) negative_shift(k);
    i128 x = a;
    for (int64_t i = 0; i < k && x != 0; i++) x = wrap(x * 3);
    return (int64_t)x;
}

int64_t rt_shr(int64_t a, int64_t k) {
    if (k < 0) negative_shift(k);
    if (k >= TRITS) return 0;
    int64_t p = 1;
    for (int64_t i = 0; i < k; i++) p *= 3;
    return bdiv(a, p);
}

// ---- (p, n) bit planes: bit i of p is set where trit i is +, of n where it is -.

static void to_planes(int64_t x, uint64_t *p, uint64_t *n) {
    i128 v = x;
    *p = *n = 0;
    for (int i = 0; i < TRITS; i++) {
        int r = (int)(((v % 3) + 3) % 3);
        if (r == 2) r = -1;
        if (r == 1) *p |= 1ULL << i;
        if (r == -1) *n |= 1ULL << i;
        v = (v - r) / 3;
    }
}

static int64_t from_planes(uint64_t p, uint64_t n) {
    i128 v = 0;
    for (int i = TRITS - 1; i >= 0; i--) v = v * 3 + ((p >> i) & 1) - ((n >> i) & 1);
    return (int64_t)v;
}

// max = (p: OR, n: AND), min = (p: AND, n: OR), rotate - -> 0 -> + -> -.
int64_t rt_tmin(int64_t a, int64_t b) {
    uint64_t ap, an, bp, bn;
    to_planes(a, &ap, &an);
    to_planes(b, &bp, &bn);
    return from_planes(ap & bp, an | bn);
}

int64_t rt_tmax(int64_t a, int64_t b) {
    uint64_t ap, an, bp, bn;
    to_planes(a, &ap, &an);
    to_planes(b, &bp, &bn);
    return from_planes(ap | bp, an & bn);
}

int64_t rt_trot(int64_t a) {
    uint64_t p, n, mask = (1ULL << TRITS) - 1;
    to_planes(a, &p, &n);
    return from_planes(~(p | n) & mask, p);  // new + = old 0, new - = old +
}

const char *rt_tern(int64_t x) {
    uint64_t p, n;
    to_planes(x, &p, &n);
    char *s = rt_alloc_atomic(TRITS + 3), *c = s;
    *c++ = '0';
    *c++ = 't';
    int top = TRITS - 1;
    while (top > 0 && !(((p | n) >> top) & 1)) top--;
    for (int i = top; i >= 0; i--) *c++ = (p >> i) & 1 ? '+' : (n >> i) & 1 ? '-' : '0';
    *c = 0;
    return s;
}

// ---- printing: one call per argument, separators and newline from the compiler.

void rt_print_int(int64_t x) { printf("%lld", (long long)x); }
void rt_print_trit(int64_t t) { printf("'%c'", t > 0 ? '+' : t < 0 ? '-' : '0'); }
void rt_print_logic(int64_t t) { fputs(t > 0 ? "true" : t < 0 ? "false" : "unknown", stdout); }
void rt_print_str(const char *s) { fputs(s, stdout); }
void rt_print_space(void) { putchar(' '); }

// stdout into a file or a pipe (docs/LANGUAGE.md §14, print): stdio buffers it in blocks, and a long run's progress
// lines would sit in the buffer for minutes, or until exit. A print flushes it when the last flush is STDOUT_FLUSH_NS
// old, so a lone line (a progress line after a long computation) goes out at once; a burst of lines within that time
// stays buffered (one write per block, as before: 1M short lines cost the same), and the flusher thread, started at
// the first such burst, writes the burst's tail once a tick passes without a new line. Output is unchanged, only
// when it reaches the file. A terminal keeps libc's line buffering; TERN_LINE_BUFFERED=1 flushes at every newline
// (setvbuf _IOLBF: one write per line), TERN_STDOUT_BUFFERED=1 keeps plain block buffering (output at exit or a full
// buffer). Set up in stdout_init below; tasks flush at every print anyway (rt_print_unlock, tern/rt_conc.c).
#define STDOUT_FLUSH_NS 50000000LL  // 50 ms
static int stdout_timed;            // the scheme above is on
static FILE *stdout_file;           // the process's stdout (rt_show_via points stdout at a memory stream for a while)
static _Atomic int64_t stdout_flushed;  // rt_now_ns() of the last flush
static _Atomic int64_t stdout_lines;    // prints so far
static _Atomic int stdout_pending;      // a print since the last flush
static pthread_once_t stdout_flusher_once = PTHREAD_ONCE_INIT;

static void *stdout_flusher(void *arg) {
    (void)arg;
    int64_t seen = -1;
    for (;;) {
        struct timespec ts = {0, STDOUT_FLUSH_NS};
        nanosleep(&ts, NULL);
        int64_t n = atomic_load_explicit(&stdout_lines, memory_order_relaxed);
        if (n == seen && atomic_exchange(&stdout_pending, 0)) {  // quiet for a tick, with output waiting
            fflush(stdout_file);
            atomic_store_explicit(&stdout_flushed, rt_now_ns(), memory_order_relaxed);
        }
        seen = n;
    }
    return NULL;
}

static void stdout_start_flusher(void) {
    pthread_t t;
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&a, 64 << 10);
    pthread_create(&t, &a, stdout_flusher, NULL);
    pthread_attr_destroy(&a);
}

static void stdout_line(void) {
    atomic_fetch_add_explicit(&stdout_lines, 1, memory_order_relaxed);
    int64_t now = rt_now_ns();
    if (now - atomic_load_explicit(&stdout_flushed, memory_order_relaxed) >= STDOUT_FLUSH_NS) {
        atomic_store_explicit(&stdout_flushed, now, memory_order_relaxed);
        atomic_store_explicit(&stdout_pending, 0, memory_order_relaxed);
        fflush(stdout);
    } else if (!atomic_load_explicit(&stdout_pending, memory_order_relaxed)) {
        atomic_store_explicit(&stdout_pending, 1, memory_order_relaxed);
        pthread_once(&stdout_flusher_once, stdout_start_flusher);
    }
}

static void stdout_init(void) {
    const char *b = getenv("TERN_STDOUT_BUFFERED"), *l = getenv("TERN_LINE_BUFFERED");
    if (l && *l && strcmp(l, "0")) setvbuf(stdout, NULL, _IOLBF, 0);
    else if (!(b && *b && strcmp(b, "0")) && !isatty(STDOUT_FILENO)) {
        stdout_file = stdout;
        atomic_store(&stdout_flushed, rt_now_ns() - STDOUT_FLUSH_NS);
        stdout_timed = 1;
    }
}

void rt_print_newline(void) {
    putchar('\n');
    if (stdout_timed) stdout_line();
}

// ---- packed trit matrices and int vectors (matvec kernel is emitted by the compiler)

#include "rt_neon.h"
#include <stdatomic.h>
#include <string.h>
#include <time.h>

// ---- multicore kernels (shared by rt.c, rt_train.c, rt_int.c and later runtimes)
//
// rt_kernel_par(n, work, ctx, fn) runs fn(ctx, i) for 0 <= i < n. Small calls (estimated
// single-thread time `work` ns < TERN_PAR_MIN, default 50000: waking GCD workers costs
// ~5-20 us on a loaded machine), TERN_THREADS=1 and nested calls run inline on the calling
// thread; others on up to TERN_THREADS GCD workers (the caller is one of them; about one per
// TERN_PAR_MIN / 2 of work, at least 2) that claim items with an atomic counter.
// Which thread runs an item never changes a result: callers make items independent
// (disjoint outputs, private scratch) and reduce per-item partials in item order afterwards,
// with reduction boundaries chosen from the shapes only (never from the thread count).
// Workers must not allocate from the GC heap or call rt_error (check inputs first): they are
// never GC-managed threads, so they never wait for a collection and always finish. The
// calling thread stays unsafe (not at a safepoint) for the call, like any serial kernel; a
// collection requested by another task waits until the kernel returns.
// TERN_THREADS: worker count; default the number of performance cores (hw.perflevel0).
// TERN_PAR_MIN: the threshold in estimated ns (0 = parallelize every call; for tests).
// rt_kernel_serial(1) makes the calling thread run every kernel call inline (for callers that
// run their own data-parallel threads); calls nested in an item always run inline.

int64_t rt_kernel_threads(void) {
    static int64_t n;
    if (!n) {
        const char *s = getenv("TERN_THREADS");
        int64_t v = s && *s ? strtoll(s, NULL, 10) : 0;
        if (v <= 0) v = rt_default_threads();  // (tern/rt_platform.h)
        n = v > 256 ? 256 : v;
    }
    return n;
}

static int64_t par_min_ns(void) {
    static int64_t m = -1;
    if (m < 0) {
        const char *s = getenv("TERN_PAR_MIN");
        m = s && *s ? strtoll(s, NULL, 10) : 50000;
        if (m < 0) m = 0;
    }
    return m;
}

typedef struct { int64_t n; _Atomic int64_t next; void *ctx; void (*fn)(void *, int64_t); } par_job_t;

// Set while a thread runs kernel items (and by rt_kernel_serial): nested calls run inline, so a
// kernel called from a data-parallel worker stays on that worker.
static _Thread_local int par_serial;

void rt_kernel_serial(int on) { par_serial = on; }

static void par_worker(void *p, size_t unused) {
    (void)unused;
    par_job_t *j = p;
    int old = par_serial;
    par_serial = 1;
    for (int64_t i; (i = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < j->n;) j->fn(j->ctx, i);
    par_serial = old;
}

void rt_kernel_par(int64_t n, int64_t work, void *ctx, void (*fn)(void *ctx, int64_t i)) {
    int64_t threads = rt_kernel_threads();
    if (n <= 1 || threads <= 1 || par_serial || work < par_min_ns()) {
        for (int64_t i = 0; i < n; i++) fn(ctx, i);
        return;
    }
    int64_t m = par_min_ns() / 2, workers = m ? work / m : threads;
    if (workers < 2) workers = 2;
    if (workers > threads) workers = threads;
    if (workers > n) workers = n;
    par_job_t j = {n, 0, ctx, fn};
    dispatch_apply_f((size_t)workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j,
                     par_worker);
}

#ifndef __APPLE__
// ---- dispatch_apply_f's persistent workers (Linux: tern/rt_platform.h; GCD keeps its own on macOS)
//
// Started on first use, one fewer than the call's thread count (the caller is one), and kept: they sleep on a
// condition variable between calls. One call owns them at a time (pool_owner, a trylock): a call from another
// thread meanwhile, or nested in one of their items, gets 0 and starts threads of its own, as before. Each item
// still runs exactly once (rt_apply_run's counter), whichever thread claims it.
static pthread_mutex_t pool_owner = PTHREAD_MUTEX_INITIALIZER, pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_go = PTHREAD_COND_INITIALIZER, pool_done = PTHREAD_COND_INITIALIZER;
static rt_apply_t *pool_job;
static _Atomic uint64_t pool_gen;                    // bumped per call
static size_t pool_slots, pool_active, pool_threads;  // workers still wanted / running the call / started
static inline void rt_cpu_relax(void) {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__wasm__)
#else
    __asm__ __volatile__("yield");
#endif
}
#define POOL_SPIN_NS 100000  // a worker polls this long for the next call before it sleeps (a wake-up can
                             // take longer than a kernel on a virtual machine)

static void *pool_worker(void *unused) {
    (void)unused;
    uint64_t seen = 0;
    pthread_mutex_lock(&pool_mu);
    for (;;) {
        if (pool_gen == seen) {
            pthread_mutex_unlock(&pool_mu);
            for (int64_t t0 = rt_now_ns(); atomic_load_explicit(&pool_gen, memory_order_relaxed) == seen &&
                                           rt_now_ns() - t0 < POOL_SPIN_NS;)
                for (int i = 0; i < 64; i++) rt_cpu_relax();
            pthread_mutex_lock(&pool_mu);
        }
        while (pool_gen == seen) pthread_cond_wait(&pool_go, &pool_mu);
        seen = pool_gen;
        if (!pool_slots) continue;
        pool_slots--, pool_active++;
        rt_apply_t *a = pool_job;
        pthread_mutex_unlock(&pool_mu);
        rt_apply_run(a);
        pthread_mutex_lock(&pool_mu);
        if (--pool_active == 0) pthread_cond_signal(&pool_done);
    }
    return NULL;
}

int rt_apply_pool(rt_apply_t *a, size_t k) {
    if (pthread_mutex_trylock(&pool_owner)) return 0;
    pthread_mutex_lock(&pool_mu);
    for (pthread_t t; pool_threads + 1 < k && !pthread_create(&t, NULL, pool_worker, NULL); pool_threads++) pthread_detach(t);
    pool_job = a, pool_slots = k - 1, pool_gen++;
    pthread_cond_broadcast(&pool_go);
    pthread_mutex_unlock(&pool_mu);
    rt_apply_run(a);
    pthread_mutex_lock(&pool_mu);
    pool_slots = 0;  // (a worker waking now finds nothing to join; every item is done or running)
    while (pool_active) pthread_cond_wait(&pool_done, &pool_mu);
    pool_job = NULL;
    pthread_mutex_unlock(&pool_mu);
    pthread_mutex_unlock(&pool_owner);
    return 1;
}
#endif

// Split n units into parts of at least `min` units, at most `max_parts` parts (for item
// boundaries that depend on the shape only). Returns the units per part.
int64_t rt_kernel_part(int64_t n, int64_t min, int64_t max_parts) {
    int64_t per = (n + max_parts - 1) / max_parts;
    if (per < min) per = min;
    return per < 1 ? 1 : per;
}

// Trits are stored for the table-lookup matvec kernel (tern/kernels.py): columns in groups
// of 3, rows in blocks of 64; idx[(block * groups + g) * 64 + row % 64] is the group's
// pattern e = (t0+1) + 3(t1+1) + 9(t2+1). Padding uses 13 (all zero). groups is a multiple of 4.
typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;

// indices, per-group lo/hi tables, row blocks, groups, out (64 * blocks int64s, zeroed)
extern void tern_matvec_kernel(const uint8_t *idx, const int8_t *luts, int64_t blocks,
                               int64_t groups, int64_t *out);

static char errbuf[512];

static void fail(const char *fmt, const char *a, long long b, long long c, long long d) {
    snprintf(errbuf, sizeof errbuf, fmt, a, b, c, d);
    rt_error(errbuf);
}

// Minimal .npy reader: C order, int8/int16/int32/int64, 1-D or 2-D.
static void *load_npy(const char *path, int *itemsize, int64_t shape[2], int *ndim) {
    FILE *f = fopen(path, "rb");
    if (!f) fail("cannot open %s", path, 0, 0, 0);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    unsigned char *buf = rt_alloc_atomic(size + 1);
    if (fread(buf, 1, size, f) != (size_t)size) fail("cannot read %s", path, 0, 0, 0);
    fclose(f);
    buf[size] = 0;
    if (size < 10 || memcmp(buf, "\x93NUMPY", 6)) fail("%s: not a .npy file", path, 0, 0, 0);
    long hl = buf[6] == 1 ? buf[8] | buf[9] << 8 : buf[8] | buf[9] << 8 | buf[10] << 16 | (long)buf[11] << 24;
    long start = (buf[6] == 1 ? 10 : 12) + hl;
    char header[1024] = {0};
    memcpy(header, buf + (buf[6] == 1 ? 10 : 12), hl < 1023 ? hl : 1023);
    char *d = strstr(header, "'descr': '");
    if (!d || strstr(header, "'fortran_order': True")) fail("%s: unsupported .npy layout", path, 0, 0, 0);
    d += 10;
    if (d[1] != 'i' || (d[0] != '<' && d[0] != '|')) fail("%s: expected a signed integer array", path, 0, 0, 0);
    *itemsize = d[2] - '0';
    char *s = strstr(header, "'shape': (");
    if (!s) fail("%s: no shape", path, 0, 0, 0);
    s += 10;
    *ndim = 0;
    while (*s && *s != ')') {
        char *end;
        long long v = strtoll(s, &end, 10);
        if (end == s) { s++; continue; }
        if (*ndim < 2) shape[*ndim] = v;
        (*ndim)++;
        s = end;
    }
    return buf + start;
}

static int64_t item(const void *data, int itemsize, int64_t i) {
    switch (itemsize) {
        case 1: return ((const int8_t *)data)[i];
        case 2: return ((const int16_t *)data)[i];
        case 4: return ((const int32_t *)data)[i];
        default: return ((const int64_t *)data)[i];
    }
}

// Pack a rows x cols array of -1/0/+1 (any integer itemsize) into the kernel layout.
// permanent: the index table is malloc'd and never freed (model weights, loaded once), so it
// does not count towards the collector's live bytes; otherwise it is a collected object.
static trits_t *trits_from(const void *data, int itemsize, int64_t rows, int64_t cols, const char *what,
                           int permanent) {
    trits_t *w = rt_alloc(sizeof *w);
    w->rows = rows;
    w->cols = cols;
    w->blocks = (w->rows + 63) / 64;
    w->groups = (w->cols + 11) / 12 * 4;
    size_t size = (size_t)(w->blocks * w->groups * 64);
    w->idx = permanent ? malloc(size ? size : 1) : rt_alloc_atomic(size ? size : 1);
    memset(w->idx, 13, size);
    for (int64_t r = 0; r < w->rows; r++)
        for (int64_t c = 0; c < w->cols; c++) {
            int64_t t = item(data, itemsize, r * w->cols + c);
            if (t < -1 || t > 1) fail("%s: expected a 2-D array of -1/0/+1", what, 0, 0, 0);
            static const int pow3[3] = {1, 3, 9};
            w->idx[((r / 64) * w->groups + c / 3) * 64 + r % 64] += (int)t * pow3[c % 3];
        }
    return w;
}

// A packed trit matrix from row-major int8 -1/0/+1 (tensors, tern/rt_tensor.c).
trits_t *rt_trits_from_i8(const int8_t *data, int64_t rows, int64_t cols) {
    return trits_from(data, 1, rows, cols, "trits", 0);
}

trits_t *rt_load_trits(const char *path) {
    int itemsize, ndim;
    int64_t shape[2];
    const void *data = load_npy(path, &itemsize, shape, &ndim);
    if (ndim != 2) fail("%s: expected a 2-D array of -1/0/+1", path, 0, 0, 0);
    return trits_from(data, itemsize, shape[0], shape[1], path, 0);
}

ints_t *rt_load_ints(const char *path) {
    int itemsize, ndim;
    int64_t shape[2] = {0, 1};
    const void *data = load_npy(path, &itemsize, shape, &ndim);
    int64_t len = ndim == 0 ? 1 : ndim == 1 ? shape[0] : shape[0] * shape[1];
    ints_t *x = rt_alloc_atomic(sizeof *x + sizeof(int64_t) * (len ? len : 1));  // header and data
    x->len = len;
    x->v = (int64_t *)(x + 1);
    for (int64_t i = 0; i < x->len; i++) x->v[i] = item(data, itemsize, i);
    return x;
}

void rt_save_ints(const char *path, const ints_t *x) {
    char header[128];
    int n = snprintf(header, sizeof header, "{'descr': '<i8', 'fortran_order': False, 'shape': (%lld,), }",
                     (long long)x->len);
    int total = (10 + n + 1 + 63) / 64 * 64;  // magic + header + '\n', padded to 64 bytes
    memset(header + n, ' ', total - 10 - n - 1);
    header[total - 10 - 1] = '\n';
    FILE *f = fopen(path, "wb");
    if (!f) fail("cannot write %s", path, 0, 0, 0);
    unsigned short hl = total - 10;
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(header, 1, hl, f);
    fwrite(x->v, sizeof(int64_t), x->len, f);
    fclose(f);
}

// For each group of 3 activations, build the kernel's two 32-entry int8 tables:
// lo[e] = t0*l0 + t1*l1 + t2*l2 and hi[e] likewise with h, where x = 16h + l,
// l in [-8, 7], h in [-8, 8], and (t0, t1, t2) is pattern e (entries 27..31 are 0).
// Each table entry is a sum of TBL picks from {l, h, 0, -l, -h}: no multiplies.
#if defined(__x86_64__)
#include "rt_x86dot.h"
// matvec_luts's NEON code with x86's own byte shuffle (every pick index is below 16: vqtbl1q_s8 and pshufb agree)
RT_TGT_AVX2 static void matvec_luts_x86(const int8_t *lh, int64_t groups, int8_t *luts, const uint8_t *bytes) {
    __m128i p[12];  // bytes[s][h][k]: [lo/hi][entries 0-15/16-31][term], 16 bytes each
    for (int i = 0; i < 12; i++) p[i] = _mm_loadu_si128((const __m128i *)(bytes + 16 * i));
    for (int64_t g = 0; g < groups; g++, lh += 8, luts += 64) {
        __m128i d = _mm_loadl_epi64((const __m128i *)lh);
        __m128i v = _mm_unpacklo_epi64(d, _mm_sub_epi8(_mm_setzero_si128(), d));
        for (int q = 0; q < 4; q++)
            _mm_storeu_si128((__m128i *)(luts + 16 * q),
                             _mm_add_epi8(_mm_add_epi8(_mm_shuffle_epi8(v, p[3 * q]), _mm_shuffle_epi8(v, p[3 * q + 1])),
                                          _mm_shuffle_epi8(v, p[3 * q + 2])));
    }
}
#endif

static void matvec_luts(const int8_t *lh, int64_t groups, int8_t *luts) {
    static uint8_t bytes[2][2][3][16];  // [lo/hi][entries 0-15/16-31][term]
    for (int e = 0; e < 32; e++)  // (cheap: rebuilt per call, so no data race between threads)
        for (int k = 0; k < 3; k++) {
            int t = e < 27 ? (k == 0 ? e % 3 : k == 1 ? e / 3 % 3 : e / 9) - 1 : 0;
            for (int s = 0; s < 2; s++)  // lanes 0-2 l, 3-5 h, 6-7 zero, 8-15 negated
                bytes[s][e / 16][k][e % 16] = t == 0 ? 6 : (t < 0 ? 8 : 0) + 3 * s + k;
        }
#if defined(__x86_64__)
    if (rt_x86_level() >= RT_X86_AVX2) {  // SIMDe's vqtbl1q_s8 is a scalar loop without SSSE3: pshufb is the same lookup
        matvec_luts_x86(lh, groups, luts, &bytes[0][0][0][0]);
        return;
    }
#endif
    uint8x16_t pick[2][2][3];  // (lanes are loaded, not subscripted: x86's SIMDe vectors index 64-bit lanes)
    for (int s = 0; s < 2; s++)
        for (int h = 0; h < 2; h++)
            for (int k = 0; k < 3; k++) pick[s][h][k] = vld1q_u8(bytes[s][h][k]);
    const uint8x16_t p00 = pick[0][0][0], p01 = pick[0][0][1], p02 = pick[0][0][2];
    const uint8x16_t p10 = pick[0][1][0], p11 = pick[0][1][1], p12 = pick[0][1][2];
    const uint8x16_t q00 = pick[1][0][0], q01 = pick[1][0][1], q02 = pick[1][0][2];
    const uint8x16_t q10 = pick[1][1][0], q11 = pick[1][1][1], q12 = pick[1][1][2];
    for (int64_t g = 0; g < groups; g++, lh += 8, luts += 64) {
        int8x8_t d = vld1_s8(lh);
        int8x16_t v = vcombine_s8(d, vneg_s8(d));
        vst1q_s8(luts, vaddq_s8(vaddq_s8(vqtbl1q_s8(v, p00), vqtbl1q_s8(v, p01)), vqtbl1q_s8(v, p02)));
        vst1q_s8(luts + 16, vaddq_s8(vaddq_s8(vqtbl1q_s8(v, p10), vqtbl1q_s8(v, p11)), vqtbl1q_s8(v, p12)));
        vst1q_s8(luts + 32, vaddq_s8(vaddq_s8(vqtbl1q_s8(v, q00), vqtbl1q_s8(v, q01)), vqtbl1q_s8(v, q02)));
        vst1q_s8(luts + 48, vaddq_s8(vaddq_s8(vqtbl1q_s8(v, q10), vqtbl1q_s8(v, q11)), vqtbl1q_s8(v, q12)));
    }
}

// Estimated single-thread ns of the forward kernel over `blocks` x `groups` (~16 index bytes / ns).
#define MV_NS(blocks, groups) ((blocks) * (groups) * 4)

typedef struct { const trits_t *w; const int8_t *luts; int64_t *y, per; } mv_job;

static void mv_item(void *p, int64_t i) {
    const mv_job *j = p;
    int64_t b0 = i * j->per, n = j->w->blocks - b0 < j->per ? j->w->blocks - b0 : j->per;
    tern_matvec_kernel(j->w->idx + b0 * j->w->groups * 64, j->luts, n, j->w->groups, j->y + b0 * 64);
}

ints_t *rt_matvec_cpu(const trits_t *w, const ints_t *x) {
    if (x->len != w->cols)
        fail("matvec: (%s%lld, %lld) matrix with length-%lld vector", "", w->rows, w->cols, x->len);
    // scratch: x8 (activations as int8, 48 per 16 groups), lh, then the tables; reused
    // across calls (grow-only)
    static int8_t *scratch;
    static int64_t scratch_groups = -1;
    int64_t g16 = (w->groups + 15) / 16 * 16;
    if (g16 > scratch_groups) {
        free(scratch);
        scratch = malloc(g16 * 75);
        scratch_groups = g16;
    }
    int8_t *x8 = scratch, *lh = scratch + g16 * 3, *luts = scratch + g16 * 11;
    int64_t bad = 0;
    for (int64_t c = 0; c < x->len; c++) {
        int64_t v = x->v[c];
        bad |= (v + 128) >> 8;  // nonzero unless -128 <= v <= 127
        x8[c] = (int8_t)v;
    }
    if (bad) rt_error("matvec: activations must be int8");
    memset(x8 + x->len, 0, g16 * 3 - x->len);
    // lh[8g .. 8g+7] = l0 l1 l2 h0 h1 h2 0 0 for group g, with x = 16h + l, l in [-8, 7]
    for (int64_t g = 0; g < g16; g += 16) {
        int8x16x3_t t = vld3q_s8(x8 + 3 * g);
        int8x16_t l[3], h[3];
        for (int k = 0; k < 3; k++) {
            l[k] = vsubq_s8(vandq_s8(vaddq_s8(t.val[k], vdupq_n_s8(8)), vdupq_n_s8(15)), vdupq_n_s8(8));
            int8x16_t carry = vshrq_n_s8(vaddq_s8(vandq_s8(t.val[k], vdupq_n_s8(15)), vdupq_n_s8(8)), 4);
            h[k] = vaddq_s8(vshrq_n_s8(t.val[k], 4), carry);  // (x - l) / 16 without overflow
        }
        int8x16_t z = vdupq_n_s8(0);
        int8x16x2_t a = vzipq_s8(l[0], l[1]), b = vzipq_s8(l[2], h[0]), c = vzipq_s8(h[1], h[2]);
        for (int half = 0; half < 2; half++) {
            int16x8x4_t r = {{vreinterpretq_s16_s8(a.val[half]), vreinterpretq_s16_s8(b.val[half]),
                              vreinterpretq_s16_s8(c.val[half]), vreinterpretq_s16_s8(z)}};
            vst4q_s16((int16_t *)(lh + 8 * (g + 8 * half)), r);
        }
    }
    ints_t *y = rt_alloc_atomic_zeroed(sizeof *y + sizeof(int64_t) * (w->blocks * 64 + 1));  // header and data
    y->len = w->rows;
    y->v = (int64_t *)(y + 1);
    if (w->blocks && w->groups) {
        matvec_luts(lh, w->groups, luts);
        // row blocks are independent: items of whole blocks, each writing its own 64 * n outputs
        mv_job j = {w, luts, y->v, rt_kernel_part(w->blocks, 1, 64)};
        rt_kernel_par((w->blocks + j.per - 1) / j.per, MV_NS(w->blocks, w->groups), &j, mv_item);
    }
    return y;
}

// Set by tern/rt_metal.m (at load, no Metal work): routes matvec to the GPU when
// TERN_DEVICE=gpu; returns NULL to keep the NEON kernel.
ints_t *(*rt_matvec_hook)(const trits_t *w, const ints_t *x);

ints_t *rt_matvec(const trits_t *w, const ints_t *x) {
    ints_t *y = rt_matvec_hook ? rt_matvec_hook(w, x) : NULL;
    return y ? y : rt_matvec_cpu(w, x);
}

int64_t rt_clock_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

void rt_print_trits(const trits_t *w) { printf("<trits %lldx%lld>", (long long)w->rows, (long long)w->cols); }

void rt_print_ints(const ints_t *x) {
    printf("<ints [");
    for (int64_t i = 0; i < x->len && i < 4; i++) printf("%s%lld", i ? ", " : "", (long long)x->v[i]);
    printf("%s] len %lld>", x->len > 4 ? ", ..." : "", (long long)x->len);
}

// ---- floats, float vectors, lists, records and the model loader (for forward.tern)
//
// Values are 64-bit slots: floats travel as raw IEEE bits; everything else here is
// a pointer. Float math is f64 like the interpreter's numpy-backed builtins.

#include <math.h>
#include "rt_neon.h"
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

typedef struct { int64_t len; double *v; } fvec_t;
typedef struct { int64_t rows, cols; double *v; float *f; } fmat_t;  // f: f32 storage (v NULL) when the file is f32
typedef struct { int64_t len, cap; int64_t *items; } list_t;

// Lists, maps and sets as print / str show them (the interpreter's runtime.show and
// maps.TMap): `[a, b]`, `{k: v, ...}`, `{k, ...}`, each item printed by the compiler's printer
// for its type (strings inside quoted). Printing never allocates.
typedef void (*printer_t)(int64_t);
#if defined(__wasm__)
void rt_wasm_print(printer_t p, int64_t x);  // tern/rt_wasm.c: a tern printer is an id, not a C function
#define PRINT_WITH(p, x) rt_wasm_print((p), (x))
#else
#define PRINT_WITH(p, x) (p)(x)
#endif

void rt_print_str_quoted(const char *s) {
    putchar('"');
    fputs(s, stdout);
    putchar('"');
}

void rt_print_list(const list_t *l, printer_t p) {
    putchar('[');
    for (int64_t i = 0; i < l->len; i++) {
        if (i) fputs(", ", stdout);
        PRINT_WITH(p, l->items[i]);
    }
    putchar(']');
}

// The std Map record's entries (tern/std/map.tern): parallel lists in insertion order, a dead
// (removed) entry has hash -1. pv NULL: a set (no values).
void rt_print_entries(const list_t *keys, const list_t *vals, const list_t *hashes, printer_t pk, printer_t pv) {
    putchar('{');
    int first = 1;
    for (int64_t i = 0; i < keys->len; i++) {
        if (hashes->items[i] < 0) continue;
        if (!first) fputs(", ", stdout);
        first = 0;
        PRINT_WITH(pk, keys->items[i]);
        if (pv) {
            fputs(": ", stdout);
            PRINT_WITH(pv, vals->items[i]);
        }
    }
    putchar('}');
}
typedef struct { trits_t *w; double scale; } bitlinear_t;
typedef struct { ints_t *ints; double scale; } quant_t;
// Field order must match RECORDS in tern/compiler.py.
typedef struct {
    fvec_t *attn_norm;
    bitlinear_t *q, *k, *v, *o;
    fvec_t *attn_subln, *mlp_norm;
    bitlinear_t *gate, *up, *down;
    fvec_t *mlp_subln;
} layer_t;
typedef struct { fmat_t *embed; fvec_t *norm; int64_t n_heads; list_t *layers; } model_t;

static double bits_to_f(int64_t b) { double d; memcpy(&d, &b, 8); return d; }

// Header and data in one allocation (the data is 16-byte aligned after the 16-byte header).
static fvec_t *fvec_alloc(int64_t len) {  // uninitialized
    fvec_t *x = rt_alloc_atomic(sizeof *x + sizeof(double) * (len ? len : 1));
    x->len = len;
    x->v = (double *)(x + 1);
    return x;
}

static fvec_t *fvec_new(int64_t len) {  // zeroed
    fvec_t *x = rt_alloc_atomic_zeroed(sizeof *x + sizeof(double) * (len ? len : 1));
    x->len = len;
    x->v = (double *)(x + 1);
    return x;
}

// -- lists (8-byte slots)

list_t *rt_list_new(void) { return rt_alloc(sizeof(list_t)); }

void rt_list_push(list_t *l, int64_t v) {
    if (l->len == l->cap) {
        l->cap = l->cap ? 2 * l->cap : 8;
        int64_t *items = rt_alloc(l->cap * sizeof(int64_t));  // the old array becomes garbage
        if (l->len) memcpy(items, l->items, l->len * sizeof(int64_t));
        l->items = items;
    }
    l->items[l->len++] = v;
}

// prim.list_truncate / prim.list_fill (tern/std/__init__.py): 0 <= n <= len, n >= 0 (not checked)
void rt_list_truncate(list_t *l, int64_t n) {
    if (n < l->len) memset(l->items + n, 0, (size_t)(l->len - n) * sizeof(int64_t));  // drop the references
    l->len = n;
}

// prim.reserve: room for n more elements (pushes up to there won't reallocate); a capacity
// grows to a power of two times 8, as by pushes.
void rt_list_reserve(list_t *l, int64_t n) {
    if (n > 0 && l->len + n > l->cap) {
        int64_t cap = l->cap ? l->cap : 8;
        while (cap < l->len + n) cap *= 2;
        int64_t *items = rt_alloc(cap * sizeof(int64_t));
        if (l->len) memcpy(items, l->items, l->len * sizeof(int64_t));
        l->items = items;
        l->cap = cap;
    }
}

// prim.int_zeros: the list[int] l becomes n zeros, in fresh zeroed pointer-free storage that the
// collector never scans (so l must only ever hold ints; pushes past n move it to normal storage).
void rt_list_int_zeros(list_t *l, int64_t n) {
    l->items = rt_alloc_atomic_zeroed((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    l->cap = n > 0 ? n : 1;
    l->len = n > 0 ? n : 0;
}

void rt_list_fill(list_t *l, int64_t n, int64_t v) {
    rt_list_reserve(l, n);
    for (int64_t i = 0; i < n; i++) l->items[l->len++] = v;
}

static void check_index(int64_t i, int64_t len) {
    if (i < 0 || i >= len) {
        snprintf(errbuf, sizeof errbuf, "index %lld out of range for length %lld", (long long)i, (long long)len);
        rt_error(errbuf);
    }
}

int64_t rt_list_get(const list_t *l, int64_t i) { check_index(i, l->len); return l->items[i]; }
int64_t rt_list_len(const list_t *l) { return l->len; }
int64_t rt_ints_get(const ints_t *x, int64_t i) { check_index(i, x->len); return x->v[i]; }
int64_t rt_ints_len(const ints_t *x) { return x->len; }
int64_t rt_fvec_len(const fvec_t *x) { return x->len; }

// -- scalar floats

int64_t rt_float_to_int(int64_t bits) {
    double d = nearbyint(bits_to_f(bits));  // round half to even, like Python's round()
    if (!isfinite(d)) rt_error("cannot convert a non-finite float to int");
    if (fabs(d) < 0x1p126) return wrap((i128)d);
    // Beyond the i128 range (an exact integer m * 2^e): reduce m and 2^e modulo 3^40, exactly.
    int e;
    double f = frexp(fabs(d), &e);  // |d| = f * 2^e, 0.5 <= f < 1
    unsigned __int128 mod = (unsigned __int128)MODULUS, r = (uint64_t)ldexp(f, 53) % mod, b = 2;
    for (int k = e - 53; k > 0; k >>= 1, b = b * b % mod)
        if (k & 1) r = r * b % mod;
    return wrap(d < 0 ? -(i128)r : (i128)r);
}

// Python's repr(float): shortest round-trip digits, fixed notation for 1e-4 <= |x| < 1e16.
void rt_print_float(int64_t bits) {
    double x = bits_to_f(bits);
    if (isnan(x)) { fputs("nan", stdout); return; }
    if (isinf(x)) { fputs(x < 0 ? "-inf" : "inf", stdout); return; }
    char buf[64];
    int p;
    for (p = 1; p <= 17; p++) {
        snprintf(buf, sizeof buf, "%.*e", p - 1, x);
        double r = strtod(buf, NULL);
        if (r == x) break;
        // Just below a power of two the rounding interval is lopsided, so a neighbouring
        // p-digit string can read back as x when the correctly rounded one doesn't.
        // Rounding is monotonic, so r < x means the decimal itself is below x and the
        // upper neighbour is the closer one; try it first, as repr() prefers the closest.
        char *ep = strchr(buf, 'e');
        int e10 = atoi(ep + 1), neg = buf[0] == '-', found = 0;
        unsigned long long m = 0, top = 1;
        for (char *c = buf + neg; c < ep; c++)
            if (*c != '.') m = m * 10 + (unsigned long long)(*c - '0');
        for (int i = 1; i < p; i++) top *= 10;
        int first = (r < x) != neg ? 1 : -1;  // direction in magnitude
        for (int k = 0; k < 2 && !found; k++) {
            unsigned long long d = m + (k == 0 ? first : -first);
            if (d < top || d >= top * 10) continue;  // shorter strings were already tried
            char cand[64];
            snprintf(cand, sizeof cand, "%s%llue%d", neg ? "-" : "", d, e10 - (p - 1));
            if (strtod(cand, NULL) == x) {  // rewrite as d.ddde+X so the digit parser below works
                char ds[32];
                snprintf(ds, sizeof ds, "%llu", d);
                snprintf(buf, sizeof buf, "%s%c%s%s%se%+03d", neg ? "-" : "", ds[0], p > 1 ? "." : "",
                         ds + 1, "", e10);
                found = 1;
            }
        }
        if (found) break;
    }
    char digits[32], *d = digits;
    const char *s = buf;
    int neg = *s == '-';
    if (neg) s++;
    for (; *s && *s != 'e'; s++)
        if (*s != '.') *d++ = *s;
    *d = 0;
    int exp = atoi(s + 1), n = (int)strlen(digits);
    if (neg) putchar('-');
    if (exp >= -4 && exp < 16) {  // the range where Python's repr uses fixed notation
        if (exp < 0) {
            fputs("0.", stdout);
            for (int i = 0; i < -exp - 1; i++) putchar('0');
            fputs(digits, stdout);
        } else {
            for (int i = 0; i <= exp; i++) putchar(i < n ? digits[i] : '0');
            putchar('.');
            if (n > exp + 1) fputs(digits + exp + 1, stdout);
            else putchar('0');
        }
        return;
    }
    putchar(digits[0]);
    if (n > 1) printf(".%s", digits + 1);
    printf("e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
}

void rt_print_floats(const fvec_t *x) {
    printf("<floats [");
    for (int64_t i = 0; i < x->len && i < 4; i++)  // (nan unsigned: x86's default nan has the sign bit set)
        printf(isnan(x->v[i]) ? "%snan" : "%s%.4g", i ? ", " : "", x->v[i]);
    printf("%s] len %lld>", x->len > 4 ? ", ..." : "", (long long)x->len);
}

void rt_print_fmatrix(const fmat_t *m) { printf("<floats %lldx%lld>", (long long)m->rows, (long long)m->cols); }

// -- float vector builtins (same formulas as tern/tensors.py)
//
// Hot path of a decoder step. Loops are written with restrict pointers and several
// accumulators (or NEON) so they vectorize; the tied output head (fmatvec) reads the
// embedding as stored (f32), accumulates in f64 and runs on all cores via GCD. Summation order differs from numpy, so results agree
// to rounding (~1e-12), not bit for bit.

fvec_t *rt_fvec_binop(int64_t op, const fvec_t *a, const fvec_t *b) {
    if (a->len != b->len) {
        snprintf(errbuf, sizeof errbuf, "'%c' on vectors of length %lld and %lld", (int)op,
                 (long long)a->len, (long long)b->len);
        rt_error(errbuf);
    }
    fvec_t *y = fvec_alloc(a->len);
    const double *restrict x0 = a->v, *restrict x1 = b->v;
    double *restrict o = y->v;
    int64_t n = a->len;
    switch (op) {
    case '+': for (int64_t i = 0; i < n; i++) o[i] = x0[i] + x1[i]; break;
    case '-': for (int64_t i = 0; i < n; i++) o[i] = x0[i] - x1[i]; break;
    case '*': for (int64_t i = 0; i < n; i++) o[i] = x0[i] * x1[i]; break;
    default: for (int64_t i = 0; i < n; i++) o[i] = x0[i] / x1[i]; break;
    }
    return y;
}

// A float vector with a float scalar (raw f64 bits) on either side: v op s, or s op v if scalar_left.
fvec_t *rt_fvec_scalar(int64_t op, int64_t a, int64_t b, int64_t scalar_left) {
    const fvec_t *v = (const fvec_t *)(scalar_left ? b : a);
    int64_t bits = scalar_left ? a : b;
    double s;
    memcpy(&s, &bits, sizeof s);
    fvec_t *y = fvec_alloc(v->len);
    const double *restrict x = v->v;
    double *restrict o = y->v;
    int64_t n = v->len;
    if (scalar_left) {
        switch (op) {
        case '+': for (int64_t i = 0; i < n; i++) o[i] = s + x[i]; break;
        case '-': for (int64_t i = 0; i < n; i++) o[i] = s - x[i]; break;
        case '*': for (int64_t i = 0; i < n; i++) o[i] = s * x[i]; break;
        default: for (int64_t i = 0; i < n; i++) o[i] = s / x[i]; break;
        }
    } else {
        switch (op) {
        case '+': for (int64_t i = 0; i < n; i++) o[i] = x[i] + s; break;
        case '-': for (int64_t i = 0; i < n; i++) o[i] = x[i] - s; break;
        case '*': for (int64_t i = 0; i < n; i++) o[i] = x[i] * s; break;
        default: for (int64_t i = 0; i < n; i++) o[i] = x[i] / s; break;
        }
    }
    return y;
}

fvec_t *rt_row(const fmat_t *m, int64_t i) {
    check_index(i, m->rows);
    fvec_t *y = fvec_alloc(m->cols);
    if (m->f)
        for (int64_t c = 0; c < m->cols; c++) y->v[c] = m->f[i * m->cols + c];
    else
        memcpy(y->v, m->v + i * m->cols, m->cols * sizeof(double));
    return y;
}

// Dot products of `n` consecutive rows with x, f64 accumulation. 8 independent chains.
static void dot_rows_f32(const float *restrict w, int64_t cols, const double *restrict x, double *restrict y,
                         int64_t n) {
    for (int64_t r = 0; r < n; r++, w += cols) {
        float64x2_t a0 = vdupq_n_f64(0), a1 = a0, a2 = a0, a3 = a0;
        int64_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            float32x4_t w0 = vld1q_f32(w + c), w1 = vld1q_f32(w + c + 4);
            a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(w0)), vld1q_f64(x + c));
            a1 = vfmaq_f64(a1, vcvt_high_f64_f32(w0), vld1q_f64(x + c + 2));
            a2 = vfmaq_f64(a2, vcvt_f64_f32(vget_low_f32(w1)), vld1q_f64(x + c + 4));
            a3 = vfmaq_f64(a3, vcvt_high_f64_f32(w1), vld1q_f64(x + c + 6));
        }
        double s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
        for (; c < cols; c++) s += (double)w[c] * x[c];
        y[r] = s;
    }
}

static void dot_rows_f64(const double *restrict w, int64_t cols, const double *restrict x, double *restrict y,
                         int64_t n) {
    for (int64_t r = 0; r < n; r++, w += cols) {
        float64x2_t a0 = vdupq_n_f64(0), a1 = a0, a2 = a0, a3 = a0;
        int64_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            a0 = vfmaq_f64(a0, vld1q_f64(w + c), vld1q_f64(x + c));
            a1 = vfmaq_f64(a1, vld1q_f64(w + c + 2), vld1q_f64(x + c + 2));
            a2 = vfmaq_f64(a2, vld1q_f64(w + c + 4), vld1q_f64(x + c + 4));
            a3 = vfmaq_f64(a3, vld1q_f64(w + c + 6), vld1q_f64(x + c + 6));
        }
        double s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
        for (; c < cols; c++) s += w[c] * x[c];
        y[r] = s;
    }
}

typedef struct { const fmat_t *m; const double *x; double *y; int64_t chunk; } fmatvec_job;

static void fmatvec_chunk(void *ctx, int64_t i) {
    const fmatvec_job *j = ctx;
    int64_t r0 = i * j->chunk, n = j->m->rows - r0 < j->chunk ? j->m->rows - r0 : j->chunk;
    if (j->m->f) dot_rows_f32(j->m->f + r0 * j->m->cols, j->m->cols, j->x, j->y + r0, n);
    else dot_rows_f64(j->m->v + r0 * j->m->cols, j->m->cols, j->x, j->y + r0, n);
}

fvec_t *rt_fmatvec(const fmat_t *m, const fvec_t *x) {
    if (x->len != m->cols) rt_error("fmatvec: shape mismatch");
    fvec_t *y = fvec_alloc(m->rows);
    fmatvec_job j = {m, x->v, y->v, 256};
    // rows are independent (each its own fixed-order dot product): any split is bit-identical
    rt_kernel_par((m->rows + j.chunk - 1) / j.chunk, m->rows * m->cols / 4, &j, fmatvec_chunk);
    return y;
}

static double dot(const double *restrict a, const double *restrict b, int64_t n);

static double dot(const double *restrict a, const double *restrict b, int64_t n) {
    float64x2_t a0 = vdupq_n_f64(0), a1 = a0, a2 = a0, a3 = a0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f64(a0, vld1q_f64(a + i), vld1q_f64(b + i));
        a1 = vfmaq_f64(a1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        a2 = vfmaq_f64(a2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        a3 = vfmaq_f64(a3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    double s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

fvec_t *rt_rmsnorm(const fvec_t *x, const fvec_t *w) {
    double inv = 1.0 / sqrt(dot(x->v, x->v, x->len) / x->len + 1e-5);
    fvec_t *y = fvec_alloc(x->len);
    const double *restrict xv = x->v, *restrict wv = w->v;
    double *restrict o = y->v;
    for (int64_t i = 0; i < x->len; i++) o[i] = xv[i] * inv * wv[i];
    return y;
}

quant_t *rt_quantize(const fvec_t *x) {
    int64_t n = x->len;
    const double *restrict xv = x->v;
    double mx = 0;
    for (int64_t i = 0; i < n; i++) mx = fmax(mx, fabs(xv[i]));
    // One allocation for the record, the ints header and its data.
    quant_t *q = rt_alloc_atomic(sizeof(quant_t) + sizeof(ints_t) + sizeof(int64_t) * (n ? n : 1));
    q->ints = (ints_t *)(q + 1);
    q->ints->len = n;
    q->ints->v = (int64_t *)(q->ints + 1);
    double s = q->scale = 127.0 / fmax(mx, 1e-5);
    int64_t *restrict o = q->ints->v;
    for (int64_t i = 0; i < n; i++) o[i] = (int64_t)fmin(fmax(nearbyint(xv[i] * s), -128), 127);
    return q;
}

fvec_t *rt_rescale(const ints_t *x, int64_t s_bits) {
    double s = bits_to_f(s_bits);
    fvec_t *y = fvec_alloc(x->len);
    const int64_t *restrict xv = x->v;
    double *restrict o = y->v;
    for (int64_t i = 0; i < x->len; i++) o[i] = (double)xv[i] * s;
    return y;
}

// cos/sin of pos * 10000^(-2i/hd), cached for the last (pos, hd): q and k share it.
static double *rope_cos, *rope_sin;
static int64_t rope_pos = -1, rope_hd = -1;

fvec_t *rt_rope(const fvec_t *x, int64_t pos, int64_t n_heads) {
    int64_t hd = x->len / n_heads, half = hd / 2;
    if (pos != rope_pos || hd != rope_hd) {
        rope_cos = realloc(rope_cos, sizeof(double) * (half ? half : 1));
        rope_sin = realloc(rope_sin, sizeof(double) * (half ? half : 1));
        for (int64_t i = 0; i < half; i++) {
            double theta = pos * pow(10000.0, -(double)i * 2.0 / hd);
            rope_cos[i] = cos(theta);
            rope_sin[i] = sin(theta);
        }
        rope_pos = pos;
        rope_hd = hd;
    }
    fvec_t *y = fvec_alloc(x->len);
    if (y->len > n_heads * hd) memset(y->v, 0, sizeof(double) * y->len);  // ragged tail stays 0
    const double *restrict cs = rope_cos, *restrict sn = rope_sin;
    for (int64_t h = 0; h < n_heads; h++) {
        const double *restrict v = x->v + h * hd;
        double *restrict o = y->v + h * hd;
        for (int64_t i = 0; i < half; i++) {
            o[i] = v[i] * cs[i] - v[i + half] * sn[i];
            o[i + half] = v[i] * sn[i] + v[i + half] * cs[i];
        }
        if (hd & 1) o[hd - 1] = 0;
    }
    return y;
}

// Loops run over positions on the outside so each cached key/value vector is read
// front to back once (it is prefetch-friendly); the arithmetic per element is unchanged.
fvec_t *rt_attend(const fvec_t *q, const list_t *keys, const list_t *values, int64_t n_heads) {
    int64_t T = keys->len, hd = q->len / n_heads;
    fvec_t *y = fvec_new(q->len);
    double w_stack[4096], *w = n_heads * (T + 1) <= 4096 ? w_stack : malloc(sizeof(double) * n_heads * (T + 1));
    double *sum = w + n_heads * T, sq = sqrt((double)hd);
    for (int64_t t = 0; t < T; t++) {
        const double *k = ((const fvec_t *)keys->items[t])->v;
        for (int64_t h = 0; h < n_heads; h++) w[h * T + t] = dot(q->v + h * hd, k + h * hd, hd) / sq;
    }
    for (int64_t h = 0; h < n_heads; h++) {
        double *wh = w + h * T, mx = -INFINITY, s = 0;
        for (int64_t t = 0; t < T; t++) mx = fmax(mx, wh[t]);
        for (int64_t t = 0; t < T; t++) s += (wh[t] = exp(wh[t] - mx));
        sum[h] = s;
    }
    for (int64_t t = 0; t < T; t++) {
        const double *v = ((const fvec_t *)values->items[t])->v;
        for (int64_t h = 0; h < n_heads; h++) {
            const double *restrict vh = v + h * hd;
            double *restrict yh = y->v + h * hd;
            double c = w[h * T + t] / sum[h];
            for (int64_t d = 0; d < hd; d++) yh[d] += c * vh[d];
        }
    }
    if (w != w_stack) free(w);
    return y;
}

fvec_t *rt_silu(const fvec_t *x) {
    fvec_t *y = fvec_alloc(x->len);
    int n = (int)x->len;
    const double *restrict xv = x->v;
    double *restrict o = y->v;
    for (int i = 0; i < n; i++) o[i] = -xv[i];
#ifdef __APPLE__
    vvexp(o, o, &n);  // Accelerate's vectorized exp
#else
    for (int i = 0; i < n; i++) o[i] = exp(o[i]);
#endif
    for (int i = 0; i < n; i++) o[i] = xv[i] / (1 + o[i]);
    return y;
}

int64_t rt_argmax(const fvec_t *x) {
    int64_t best = 0;
    for (int64_t i = 1; i < x->len; i++)
        if (x->v[i] > x->v[best]) best = i;
    return best;
}

void rt_save_int_list(const char *path, const list_t *l) {
    ints_t x = {l->len, l->items};
    rt_save_ints(path, &x);
}

void rt_save_floats(const char *path, const list_t *rows) {
    int64_t n = rows->len, d = n ? ((const fvec_t *)rows->items[0])->len : 0;
    char header[128];
    int len = snprintf(header, sizeof header, "{'descr': '<f8', 'fortran_order': False, 'shape': (%lld, %lld), }",
                       (long long)n, (long long)d);
    int total = (10 + len + 1 + 63) / 64 * 64;
    memset(header + len, ' ', total - 10 - len - 1);
    header[total - 10 - 1] = '\n';
    FILE *f = fopen(path, "wb");
    if (!f) fail("cannot write %s", path, 0, 0, 0);
    unsigned short hl = total - 10;
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(header, 1, hl, f);
    for (int64_t i = 0; i < n; i++) fwrite(((const fvec_t *)rows->items[i])->v, sizeof(double), d, f);
    fclose(f);
}

// -- model loader: an uncompressed .npz (np.savez) written by phase0/check_forward.py

typedef struct { char name[128]; const unsigned char *data; long size; } npz_entry;
static npz_entry *npz;
static int npz_count;

static const unsigned char *npz_array(const char *name, char *kind, int *itemsize, int64_t shape[2], int *ndim) {
    for (int i = 0; i < npz_count; i++) {
        if (strcmp(npz[i].name, name)) continue;
        const unsigned char *b = npz[i].data;
        long hl = b[6] == 1 ? b[8] | b[9] << 8 : b[8] | b[9] << 8 | b[10] << 16 | (long)b[11] << 24;
        long off = b[6] == 1 ? 10 : 12;
        char header[1024] = {0};
        memcpy(header, b + off, hl < 1023 ? hl : 1023);
        char *d = strstr(header, "'descr': '") + 10;
        *kind = d[1];
        *itemsize = d[2] - '0';
        char *s = strstr(header, "'shape': (") + 10;
        *ndim = 0;
        shape[0] = shape[1] = 1;
        while (*s && *s != ')') {
            char *end;
            long long v = strtoll(s, &end, 10);
            if (end == s) { s++; continue; }
            if (*ndim < 2) shape[*ndim] = v;
            (*ndim)++;
            s = end;
        }
        return b + off + hl;
    }
    fail("model file has no array %s", name, 0, 0, 0);
    return NULL;
}

static double npz_float_at(const unsigned char *data, char kind, int itemsize, int64_t i) {
    if (kind == 'f') return itemsize == 4 ? ((const float *)data)[i] : ((const double *)data)[i];
    return (double)item(data, itemsize, i);
}

static fvec_t *npz_fvec(const char *name) {
    char kind; int itemsize, ndim; int64_t shape[2];
    const unsigned char *data = npz_array(name, &kind, &itemsize, shape, &ndim);
    fvec_t *x = fvec_new(shape[0]);
    for (int64_t i = 0; i < x->len; i++) x->v[i] = npz_float_at(data, kind, itemsize, i);
    return x;
}

static double npz_scalar(const char *name) {
    char kind; int itemsize, ndim; int64_t shape[2];
    const unsigned char *data = npz_array(name, &kind, &itemsize, shape, &ndim);
    return npz_float_at(data, kind, itemsize, 0);
}

static bitlinear_t *npz_bitlinear(const char *prefix) {
    char name[160], kind; int itemsize, ndim; int64_t shape[2];
    snprintf(name, sizeof name, "%s.codes", prefix);
    const unsigned char *codes = npz_array(name, &kind, &itemsize, shape, &ndim);
    if (kind != 'i' || itemsize != 1 || ndim != 2) fail("%s: expected int8 trit codes", name, 0, 0, 0);
    bitlinear_t *b = rt_alloc(sizeof *b);
    b->w = trits_from(codes, 1, shape[0], shape[1], name, 1);
    snprintf(name, sizeof name, "%s.scale", prefix);
    b->scale = npz_scalar(name);
    return b;
}

model_t *rt_load_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) fail("cannot open %s", path, 0, 0, 0);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    unsigned char *buf = malloc(size);
    if (fread(buf, 1, size, f) != (size_t)size) fail("cannot read %s", path, 0, 0, 0);
    fclose(f);
    npz_count = 0;
    npz = NULL;
    for (long off = 0; off + 30 <= size && !memcmp(buf + off, "PK\x03\x04", 4);) {
        const unsigned char *h = buf + off;
        int method = h[8] | h[9] << 8, nlen = h[26] | h[27] << 8, xlen = h[28] | h[29] << 8;
        long csize = h[18] | h[19] << 8 | h[20] << 16 | (long)h[21] << 24;
        long usize = h[22] | h[23] << 8 | h[24] << 16 | (long)h[25] << 24;
        if (method != 0) fail("%s: compressed .npz is not supported", path, 0, 0, 0);
        if (csize == 0xFFFFFFFFL) {  // zip64 (numpy uses it): real sizes are in extra field 0x0001
            const unsigned char *x = h + 30 + nlen, *end = x + xlen;
            while (x + 4 <= end && (x[0] | x[1] << 8) != 1) x += 4 + (x[2] | x[3] << 8);
            if (x + 4 > end) fail("%s: zip64 entry without sizes", path, 0, 0, 0);
            x += 4;
            if (usize == 0xFFFFFFFFL) x += 8;  // the uncompressed size comes first
            memcpy(&csize, x, 8);
        }
        npz = realloc(npz, (npz_count + 1) * sizeof *npz);
        int keep = nlen - 4 < 127 ? nlen - 4 : 127;  // drop ".npy"
        memcpy(npz[npz_count].name, h + 30, keep);
        npz[npz_count].name[keep] = 0;
        npz[npz_count].data = h + 30 + nlen + xlen;
        npz[npz_count].size = csize;
        npz_count++;
        off += 30 + nlen + xlen + csize;
    }
    model_t *m = rt_alloc(sizeof *m);
    char kind; int itemsize, ndim; int64_t shape[2];
    const unsigned char *e = npz_array("embed.weight", &kind, &itemsize, shape, &ndim);
    m->embed = rt_alloc(sizeof *m->embed);  // the f32/f64 weights below stay malloc'd
    m->embed->rows = shape[0];
    m->embed->cols = shape[1];
    m->embed->v = NULL;
    m->embed->f = NULL;
    if (kind == 'f' && itemsize == 4) {  // keep f32 as f32: exact, and half the bytes for the output head
        m->embed->f = malloc(sizeof(float) * shape[0] * shape[1]);
        memcpy(m->embed->f, e, sizeof(float) * shape[0] * shape[1]);
    } else {
        m->embed->v = malloc(sizeof(double) * shape[0] * shape[1]);
        for (int64_t i = 0; i < shape[0] * shape[1]; i++) m->embed->v[i] = npz_float_at(e, kind, itemsize, i);
    }
    m->norm = npz_fvec("norm.weight");
    m->n_heads = (int64_t)npz_scalar("n_heads");
    m->layers = rt_list_new();
    int64_t n_layers = (int64_t)npz_scalar("n_layers");
    for (int64_t i = 0; i < n_layers; i++) {
        char p[160], q[160];
        layer_t *L = rt_alloc(sizeof *L);
#define VEC(field, suffix) (snprintf(q, sizeof q, "layers.%lld.%s", (long long)i, suffix), L->field = npz_fvec(q))
#define BIT(field, suffix) (snprintf(p, sizeof p, "layers.%lld.%s", (long long)i, suffix), L->field = npz_bitlinear(p))
        VEC(attn_norm, "attn_norm.weight");
        BIT(q, "attn.q_proj"); BIT(k, "attn.k_proj"); BIT(v, "attn.v_proj"); BIT(o, "attn.o_proj");
        VEC(attn_subln, "attn.subln.weight");
        VEC(mlp_norm, "mlp_norm.weight");
        BIT(gate, "mlp.gate_proj"); BIT(up, "mlp.up_proj"); BIT(down, "mlp.down_proj");
        VEC(mlp_subln, "mlp.subln.weight");
#undef VEC
#undef BIT
        rt_list_push(m->layers, (int64_t)L);
    }
    free(npz);  // everything was copied out of the file buffer
    npz = NULL;
    npz_count = 0;
    free(buf);
    return m;
}
