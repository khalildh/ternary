// The few OS services the runtime needs that macOS and Linux spell differently.
//
// macOS: Grand Central Dispatch (<dispatch/dispatch.h>), pthread_get_stackaddr_np, sysctl, arc4random,
// clock_gettime_nsec_np, as before. Linux (glibc): the subset of the GCD API the runtime uses
// (dispatch_apply_f, dispatch_once_f, semaphores, a group with async_f), on pthreads, and the
// equivalents of the rest. dispatch_apply_f runs each index exactly once, on up to the number of
// online CPUs threads (the caller is one), and returns when all are done, like GCD's: callers never
// depend on which thread runs an index. Like GCD's, its threads persist between calls (rt_apply_pool,
// tern/rt.c: starting threads per call cost more than most kernels).
#ifndef RT_PLATFORM_H
#define RT_PLATFORM_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <stdlib.h>
#include <sys/sysctl.h>

// The highest address of thread t's stack (it grows down) and its size.
static inline char *rt_stack_hi(pthread_t t) { return (char *)pthread_get_stackaddr_np(t); }
static inline size_t rt_stack_size(pthread_t t) { return pthread_get_stacksize_np(t); }

// Monotonic nanoseconds (excluding sleep), for timing.
static inline int64_t rt_now_ns(void) { return (int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// The default worker count: the performance cores (hw.perflevel0), else every active core.
static inline int rt_default_threads(void) {
    int c = 0;
    size_t len = sizeof c;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &c, &len, NULL, 0) || c <= 0) {
        len = sizeof c;
        if (sysctlbyname("hw.activecpu", &c, &len, NULL, 0) || c <= 0) c = 1;
    }
    return c;
}

static inline void rt_random_buf(void *buf, size_t n) { arc4random_buf(buf, n); }

#else  // Linux

#include <errno.h>
#include <sched.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/random.h>
#include <unistd.h>

int pthread_getattr_np(pthread_t, pthread_attr_t *);  // (glibc declares it only with _GNU_SOURCE)

#ifdef __EMSCRIPTEN__
// WebAssembly (docs/wasm.md): one thread, the Linux services below otherwise. The stack is Emscripten's
// shadow stack in linear memory, which compiled tern code shares (tern/wasm.py).
#include <emscripten/stack.h>
#include <emscripten/threading.h>
#ifndef RT_WASM_POOL
#define RT_WASM_POOL 8  // the threads tern/wasm.py starts with the program (-sPTHREAD_POOL_SIZE)
#endif
static inline char *rt_stack_hi(pthread_t t) {
    (void)t;
    return (char *)emscripten_stack_get_base();
}
static inline size_t rt_stack_size(pthread_t t) {
    (void)t;
    return emscripten_stack_get_base() - emscripten_stack_get_end();
}
#else
static inline void rt_platform_attr(pthread_t t, char **lo, size_t *size) {
    pthread_attr_t a;
    *lo = NULL, *size = 0;
    if (pthread_getattr_np(t, &a)) return;
    void *p;
    if (!pthread_attr_getstack(&a, &p, size)) *lo = p;
    pthread_attr_destroy(&a);
}
static inline char *rt_stack_hi(pthread_t t) {
    char *lo;
    size_t n;
    rt_platform_attr(t, &lo, &n);
    return lo + n;
}
static inline size_t rt_stack_size(pthread_t t) {
    char *lo;
    size_t n;
    rt_platform_attr(t, &lo, &n);
    return n;
}
#endif

static inline int64_t rt_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static inline int rt_default_threads(void) {
#if defined(__EMSCRIPTEN_PTHREADS__)
    // WebAssembly with threads (Web Workers; a page needs cross-origin isolation): the C kernels' workers, up to the
    // pool tern/wasm.py starts (RT_WASM_POOL). Tern code itself stays on one thread (tern/rt_par.c rt_par_mode).
    static int n;  // (asked once: under Node it is os.cpus(), and every parallel dispatch asks)
    if (!n) {
        int c = emscripten_num_logical_cores();
        n = c < 1 ? 1 : c > RT_WASM_POOL ? RT_WASM_POOL : c;
    }
    return n;
#elif defined(__EMSCRIPTEN__)
    return 1;  // (no threads: every parallel loop and kernel runs on the caller)
#else
    long c = sysconf(_SC_NPROCESSORS_ONLN);
    return c > 0 ? (int)c : 1;
#endif
}

// The OS's random bytes (getrandom blocks only until the pool is first initialized).
static inline void rt_random_buf(void *buf, size_t n) {
    char *p = buf;
    while (n) {
        ssize_t r = getrandom(p, n, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            abort();
        }
        p += r, n -= (size_t)r;
    }
}

// arc4random* (glibc has them only from 2.36)
static inline uint32_t rt_arc4random(void) {
    uint32_t x;
    rt_random_buf(&x, sizeof x);
    return x;
}
static inline uint32_t rt_arc4random_uniform(uint32_t bound) {  // rejection: no modulo bias
    if (bound < 2) return 0;
    uint32_t min = -bound % bound, x;
    do x = rt_arc4random(); while (x < min);
    return x % bound;
}
#define arc4random rt_arc4random
#define arc4random_buf rt_random_buf
#define arc4random_uniform rt_arc4random_uniform

// -- the GCD subset
typedef void *dispatch_queue_t;
#define QOS_CLASS_USER_INITIATED 0
#define DISPATCH_TIME_FOREVER (~0ull)
static inline dispatch_queue_t dispatch_get_global_queue(long qos, unsigned long flags) {
    (void)qos, (void)flags;
    return NULL;
}

typedef struct {
    size_t n;
    _Atomic size_t next;
    void *ctx;
    void (*fn)(void *, size_t);
} rt_apply_t;

static inline void rt_apply_run(rt_apply_t *a) {
    for (size_t i; (i = atomic_fetch_add_explicit(&a->next, 1, memory_order_relaxed)) < a->n;) a->fn(a->ctx, i);
}
static inline void *rt_apply_thread(void *p) {
    rt_apply_run(p);
    return NULL;
}

// The persistent workers of tern/rt.c: run a on k - 1 of them and the caller; 0 if they are busy (another
// thread's call, or a call nested in one), and then nothing ran.
int rt_apply_pool(rt_apply_t *a, size_t k);

static inline void dispatch_apply_f(size_t n, dispatch_queue_t q, void *ctx, void (*fn)(void *, size_t)) {
    (void)q;
    rt_apply_t a = {n, 0, ctx, fn};
    size_t k = (size_t)rt_default_threads();
    if (k > n) k = n;
    if (k > 256) k = 256;
    if (k > 1 && rt_apply_pool(&a, k)) return;
    pthread_t t[256];  // (the workers are busy: threads of this call's own, as GCD would add)
    size_t started = 0;
    for (size_t i = 1; i < k; i++)
        if (!pthread_create(&t[started], NULL, rt_apply_thread, &a)) started++;
    rt_apply_run(&a);  // (also every index, if no thread could start)
    for (size_t i = 0; i < started; i++) pthread_join(t[i], NULL);
}

typedef _Atomic int dispatch_once_t;  // 0: not run, 1: running, 2: done
static inline void dispatch_once_f(dispatch_once_t *once, void *ctx, void (*fn)(void *)) {
    if (atomic_load_explicit(once, memory_order_acquire) == 2) return;
    int expect = 0;
    if (atomic_compare_exchange_strong(once, &expect, 1)) {
        fn(ctx);
        atomic_store_explicit(once, 2, memory_order_release);
        return;
    }
    while (atomic_load_explicit(once, memory_order_acquire) != 2) sched_yield();
}

typedef sem_t *dispatch_semaphore_t;
static inline dispatch_semaphore_t dispatch_semaphore_create(long v) {
    sem_t *s = malloc(sizeof *s);
    if (!s || sem_init(s, 0, (unsigned)v)) abort();
    return s;
}
static inline long dispatch_semaphore_signal(dispatch_semaphore_t s) { return sem_post(s), 0; }
static inline long dispatch_semaphore_wait(dispatch_semaphore_t s, uint64_t timeout) {
    (void)timeout;  // (only DISPATCH_TIME_FOREVER is used)
    while (sem_wait(s) && errno == EINTR) {}
    return 0;
}

// A group of threads started with dispatch_group_async_f; dispatch_group_wait joins them all.
typedef struct rt_group_job {
    pthread_t t;
    void *ctx;
    void (*fn)(void *);
    struct rt_group_job *next;
} rt_group_job;
typedef struct { rt_group_job *jobs; } *dispatch_group_t;
static inline dispatch_group_t dispatch_group_create(void) {
    dispatch_group_t g = calloc(1, sizeof *g);
    if (!g) abort();
    return g;
}
static inline void *rt_group_thread(void *p) {
    rt_group_job *j = p;
    j->fn(j->ctx);
    return NULL;
}
static inline void dispatch_group_async_f(dispatch_group_t g, dispatch_queue_t q, void *ctx, void (*fn)(void *)) {
    (void)q;
    rt_group_job *j = malloc(sizeof *j);
    if (!j) abort();
    j->ctx = ctx, j->fn = fn, j->next = g->jobs;
    if (pthread_create(&j->t, NULL, rt_group_thread, j)) abort();
    g->jobs = j;
}
static inline long dispatch_group_wait(dispatch_group_t g, uint64_t timeout) {
    (void)timeout;
    while (g->jobs) {
        rt_group_job *j = g->jobs;
        pthread_join(j->t, NULL);
        g->jobs = j->next;
        free(j);
    }
    free(g);  // (each group is waited on once, then dropped: dispatch_release)
    return 0;
}
#endif
#endif
