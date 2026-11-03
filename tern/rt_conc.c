// Tasks and channels for compiled tern programs.
//
//   spawn f(a, b)      rt_spawn: a task object {mutex, condvar, closure, args, result, done}
//                      and one detached pthread that calls the closure with the arguments
//   join(t)            waits for done, returns the result
//   chan()             an unbounded FIFO: a mutex + condvar and a linked list of nodes
//   send(c, v)         appends (never blocks); recv(c) waits for a message
//   try_recv(c), recv_timeout(c, ms)
//                      return an opt {ok, value}: ok is true (+1, value set), unknown (0: no
//                      message yet) or false (-1: the channel is closed and drained)
//   close(c)           later sends are errors; receivers drain what is queued, then see false
//
// Mutable values crossing a task boundary (spawn arguments, messages, join results) are copied
// as the compiler's copy descriptor for their static type says: lists, int / float vectors, and
// maps / sets (records of lists, tern/std/map.tern), and records, sum values and tuples holding them (at any depth), so tasks never share mutable state.
//
// Every object here lives on the collected heap. Blocking follows the protocol of
// tern/rt_gc.c: before a thread blocks it becomes "safe" (rt_gc_enter_safe), and it leaves the
// safe state (rt_gc_leave_safe, which waits out a running collection) only after it has released
// the channel / task mutex, so no thread ever waits for a collection while holding a lock that
// a running thread may need. Mutexes are held only for a few instructions otherwise, and never
// across an allocation.

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>

void rt_error(const char *msg);
void *rt_alloc(size_t n);
void rt_gc_enter_safe(void);
void rt_gc_leave_safe(void);
void *rt_gc_thread_new(void *root);
void rt_gc_thread_start(void *rec);
void rt_gc_thread_exit(void);
void rt_thread_overflow_guard(void);
int64_t rt_rng_child(uint64_t *s);  // tern/rt_std.c: per-task random generators
void rt_rng_enter(void *r);

typedef struct { int64_t len, cap; int64_t *items; } list_t;  // as in tern/rt.c

#define TASK_STACK ((size_t)16 << 20)
#define TASK_GUARD ((size_t)64 << 10)  // below the stack: a deep recursion faults here (tern/rt.c on_fault)

// x0 = closure {code, captured boxes...}, x1 = the 8 argument slots. Calls code with the
// closure in x15 and the arguments in x0..x7, as compiled tern code calls a function value.
int64_t rt_call_closure(int64_t closure, const int64_t *args);
#if defined(__aarch64__) || defined(__arm64__)  // (x86-64: tern/rt_x86.c)
#define RT_STR2(x) #x
#define RT_STR(x) RT_STR2(x)
__asm__(
    ".text\n"
    ".p2align 2\n"
    ".globl " RT_STR(__USER_LABEL_PREFIX__) "rt_call_closure\n"  // (also tern/rt.c's on_error handler)
    RT_STR(__USER_LABEL_PREFIX__) "rt_call_closure:\n"
    "    stp x29, x30, [sp, #-16]!\n"
    "    mov x29, sp\n"
    "    mov x15, x0\n"
    "    mov x9, x1\n"
    "    ldp x0, x1, [x9]\n"
    "    ldp x2, x3, [x9, #16]\n"
    "    ldp x4, x5, [x9, #32]\n"
    "    ldp x6, x7, [x9, #48]\n"
    "    ldr x9, [x15]\n"
    "    blr x9\n"
    "    ldp x29, x30, [sp], #16\n"
    "    ret\n");
#endif

// ---- copying mutable values across task boundaries
//
// A copy descriptor (static data emitted by the compiler for each concrete type that holds
// something mutable; NULL for a type that is shared as is) says what to copy:
//   {1, elem}                 list: a new list, each item copied with elem
//   {2, n, f0, ..., fn-1}     record / tuple: n slots, slot i copied with fi
//   {3, k, c0, ..., ck-1}     sum type: word 0 is the tag t; ct = {n, f0, ...} for its n fields
//   {4}, {5}                  int vector (ints), float vector (floats): a fresh copy
// Descriptors of recursive types point at each other, so a tree of lists is copied node by node.
// A map / set is the record Map { keys, vals, hashes, index, meta } of tern/std/map.tern: {2, 5, ...}
// with a list descriptor per field (its keys are immutable, so only the key list itself is copied).

typedef struct { int64_t len; int64_t *v; } vec_t;  // ints_t and fvec_t (tern/rt.c, tern/rt_par.c)
void *rt_alloc_atomic(size_t n);

static int64_t copy(int64_t v, const int64_t *d) {
    if (!d || !v) return v;
    switch (d[0]) {
    case 1: {
        const list_t *l = (const list_t *)v;
        const int64_t *e = (const int64_t *)d[1];
        list_t *c = rt_alloc(sizeof *c);
        int64_t n = l->len;
        if (n) {
            c->items = rt_alloc(n * sizeof(int64_t));
            c->cap = n;
            for (int64_t i = 0; i < n; i++) c->items[i] = copy(l->items[i], e);
        }
        c->len = n;
        return (int64_t)c;
    }
    case 2: {
        const int64_t *o = (const int64_t *)v;
        int64_t n = d[1];
        int64_t *c = rt_alloc(n * sizeof(int64_t));
        for (int64_t i = 0; i < n; i++) c[i] = copy(o[i], (const int64_t *)d[2 + i]);
        return (int64_t)c;
    }
    case 3: {
        const int64_t *o = (const int64_t *)v;
        const int64_t *cd = (const int64_t *)d[2 + o[0]];
        int64_t n = cd[0];
        if (!n) return v;  // a constructor without fields (a static object)
        int64_t *c = rt_alloc((n + 1) * sizeof(int64_t));
        c[0] = o[0];
        for (int64_t i = 0; i < n; i++) c[i + 1] = copy(o[i + 1], (const int64_t *)cd[1 + i]);
        return (int64_t)c;
    }
    case 4:
    case 5: {
        const vec_t *x = (const vec_t *)v;
        vec_t *c = rt_alloc_atomic(sizeof *c + 8 * (x->len ? x->len : 1));
        c->len = x->len;
        c->v = (int64_t *)(c + 1);
        if (x->len) memcpy(c->v, x->v, 8 * x->len);
        return (int64_t)c;
    }
    }
    rt_error("internal error: bad copy descriptor");
    return 0;
}

// ---- tasks

typedef struct {
    pthread_mutex_t m;
    pthread_cond_t cv;
    int64_t closure, args[8], result, done;
    void *rec;  // the thread's record in the collector (while it runs)
    uint64_t rng[4];  // the task's random generator state, derived at spawn (rt_rng_child)
    int64_t rng_ready;
} task_t;

static void *task_main(void *arg) {
    task_t *t = arg;
    rt_thread_overflow_guard();  // a stack overflow reports "stack overflow (recursion too deep)"
    struct { uint64_t s[4]; int64_t ready, spawns; } rng = {{t->rng[0], t->rng[1], t->rng[2], t->rng[3]}, t->rng_ready, 0};
    rt_rng_enter(&rng);  // as rng_t in tern/rt_std.c
    rt_gc_thread_start(t->rec);
    int64_t r = rt_call_closure(t->closure, t->args);
    pthread_mutex_lock(&t->m);
    t->result = r;
    t->done = 1;
    pthread_cond_broadcast(&t->cv);
    pthread_mutex_unlock(&t->m);
    rt_gc_thread_exit();
    return NULL;
}

// The 9th and 10th arguments arrive on the stack. spec = {nargs, copy descriptor of each argument}.
task_t *rt_spawn(int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a5, int64_t a6, int64_t a7,
                 int64_t closure, const int64_t *spec) {
#if defined(__wasm__)
    (void)a0, (void)a1, (void)a2, (void)a3, (void)a4, (void)a5, (void)a6, (void)a7, (void)closure, (void)spec;
    rt_error("spawn: tasks are not supported in WebAssembly (one thread, docs/wasm.md)");
    return NULL;
#endif
    int64_t args[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    int n = (int)spec[0];
    task_t *t = rt_alloc(sizeof *t);
    t->closure = closure;
    t->rng_ready = rt_rng_child(t->rng);
    for (int i = 0; i < n; i++) t->args[i] = copy(args[i], (const int64_t *)spec[1 + i]);
    pthread_mutex_init(&t->m, NULL);
    pthread_cond_init(&t->cv, NULL);
    t->rec = rt_gc_thread_new(t);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&attr, TASK_STACK);
    pthread_attr_setguardsize(&attr, TASK_GUARD);
    pthread_t th;
    if (pthread_create(&th, &attr, task_main, t)) rt_error("spawn: cannot start a thread");
    pthread_attr_destroy(&attr);
    return t;
}

int64_t rt_task_join(task_t *t, const int64_t *desc) {
    for (;;) {
        pthread_mutex_lock(&t->m);
        if (t->done) {
            int64_t r = t->result;
            pthread_mutex_unlock(&t->m);
            return copy(r, desc);
        }
        rt_gc_enter_safe();
        pthread_cond_wait(&t->cv, &t->m);
        pthread_mutex_unlock(&t->m);
        rt_gc_leave_safe();
    }
}

// ---- channels

typedef struct node { int64_t v; struct node *next; } node_t;

typedef struct {
    pthread_mutex_t m;
    pthread_cond_t cv;
    node_t *head, *tail;
    int64_t closed;
} chan_t;

typedef struct { int64_t ok, value; } opt_t;  // ok: +1 true, 0 unknown, -1 false

chan_t *rt_chan_new(void) {
    chan_t *c = rt_alloc(sizeof *c);
    pthread_mutex_init(&c->m, NULL);
    pthread_cond_init(&c->cv, NULL);
    return c;
}

void rt_chan_send(chan_t *c, int64_t v, const int64_t *desc) {
    node_t *n = rt_alloc(sizeof *n);  // allocate (and copy) before taking the lock
    n->v = copy(v, desc);
    pthread_mutex_lock(&c->m);
    if (c->closed) {
        pthread_mutex_unlock(&c->m);
        rt_error("send on a closed channel");
    }
    if (c->tail) c->tail->next = n;
    else c->head = n;
    c->tail = n;
    pthread_cond_signal(&c->cv);
    pthread_mutex_unlock(&c->m);
}

void rt_chan_close(chan_t *c) {
    pthread_mutex_lock(&c->m);
    if (c->closed) {
        pthread_mutex_unlock(&c->m);
        rt_error("close of a closed channel");
    }
    c->closed = 1;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->m);
}

// With c->m held: take the first message, if any.
static int pop(chan_t *c, int64_t *v) {
    node_t *n = c->head;
    if (!n) return 0;
    c->head = n->next;
    if (!c->head) c->tail = NULL;
    *v = n->v;
    return 1;
}

int64_t rt_chan_recv(chan_t *c) {
    int64_t v;
    for (;;) {
        pthread_mutex_lock(&c->m);
        if (pop(c, &v)) {
            pthread_mutex_unlock(&c->m);
            return v;
        }
        if (c->closed) {
            pthread_mutex_unlock(&c->m);
            rt_error("recv on a closed channel");
        }
        rt_gc_enter_safe();
        pthread_cond_wait(&c->cv, &c->m);
        pthread_mutex_unlock(&c->m);
        rt_gc_leave_safe();
    }
}

static opt_t *result(int64_t ok, int64_t v) {
    opt_t *r = rt_alloc(sizeof *r);
    r->ok = ok;
    r->value = v;
    return r;
}

opt_t *rt_chan_try_recv(chan_t *c) {
    int64_t v = 0, ok;
    pthread_mutex_lock(&c->m);
    ok = pop(c, &v) ? 1 : c->closed ? -1 : 0;
    pthread_mutex_unlock(&c->m);
    return result(ok, v);
}

opt_t *rt_chan_recv_timeout(chan_t *c, int64_t ms) {
    struct timeval now;
    gettimeofday(&now, NULL);
    if (ms < 0) ms = 0;
    int64_t ns = (int64_t)now.tv_usec * 1000 + (ms % 1000) * 1000000;
    struct timespec deadline = {now.tv_sec + ms / 1000 + ns / 1000000000, ns % 1000000000};
    int64_t v = 0, ok;
    for (;;) {
        pthread_mutex_lock(&c->m);
        if (pop(c, &v)) {
            ok = 1;
            break;
        }
        if (c->closed) {
            ok = -1;
            break;
        }
        rt_gc_enter_safe();
        int e = pthread_cond_timedwait(&c->cv, &c->m, &deadline);
        if (e == ETIMEDOUT) {
            ok = pop(c, &v) ? 1 : c->closed ? -1 : 0;
            pthread_mutex_unlock(&c->m);
            rt_gc_leave_safe();
            return result(ok, v);
        }
        pthread_mutex_unlock(&c->m);
        rt_gc_leave_safe();
    }
    pthread_mutex_unlock(&c->m);
    return result(ok, v);
}

// ---- print: one print statement is one line, even with many tasks printing

static pthread_mutex_t print_m;
static pthread_once_t print_once = PTHREAD_ONCE_INIT;

static void print_init(void) {
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE);  // print(f(x)) where f prints
    pthread_mutex_init(&print_m, &a);
}

void rt_print_lock(void) {
    pthread_once(&print_once, print_init);
    if (pthread_mutex_trylock(&print_m) == 0) return;
    rt_gc_enter_safe();  // its holder may be waiting for a collection
    pthread_mutex_lock(&print_m);
    rt_gc_leave_safe();
}

void rt_print_unlock(void) {
    fflush(stdout);  // with tasks, output appears line by line (and survives a hang)
    pthread_mutex_unlock(&print_m);
}
