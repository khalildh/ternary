// Conservative mark-and-sweep garbage collector for compiled tern programs.
//
// Every language-visible object (lists and their item arrays, int/float vectors,
// records, closures, captured-variable boxes, strings, tvecs) is allocated here:
//   rt_alloc(n)        n zeroed bytes whose words are scanned for pointers
//   rt_alloc_atomic(n) n bytes, NOT zeroed and never scanned: for pointer-free data
//                      (float/int payloads, trit planes, strings). Pointers from an
//                      atomic object to itself (fvec_t.v) are fine.
// Memory from malloc is invisible to the collector: a malloc'd block must never be
// the only holder of a pointer to a collected object.
//
// Layout: one big reserved address range, cut into 16 KB pages. A page is free, a
// "small" page holding equal slots of one size class, or part of a "large" object
// (a run of whole pages). Page metadata lives in a side table, so mapping any word to
// "which object, if any, contains this address" is a range check plus a table lookup;
// interior pointers count (objects get one spare byte so a one-past-the-end pointer
// still belongs to its own object).
//
// Roots: the native stack from the current sp to the stack top (callee-saved
// registers are spilled first with setjmp), and the program's global slots, which the
// compiler registers with rt_gc_init() at the top of _main.
//
// A collection runs when the bytes in use (live after the last collection plus bytes
// allocated since) reach a target: max(GC_MIN_HEAP x min(threads, 8), 2 x live, live + 3 x scanned),
// where "scanned" is the live bytes of objects that are not atomic (GC_GROWTH). Swept pages are kept
// and reused (not returned to the OS), which avoids fresh-page faults in hot loops.
//
// Env vars: TERN_GC_STRESS=1 collects on every allocation (testing); TERN_GC_STATS=1
// prints a summary to stderr at exit (with the time spent marking and sweeping); TERN_GC_GROWTH=g
// (an integer >= 2, default 4) sets the target to max(2 x live, live + (g - 1) x scanned):
// 2 collects as often as before it existed, larger trades memory for fewer collections;
// TERN_GC_HUGEPAGES=1 (Linux) asks for transparent huge pages for the heap (see init()).
//
// Threads (tasks, tern/rt_conc.c): stop-the-world at safepoints. Every mutator thread has a
// record in `threads`; all heap state is guarded by gc_lock once a second thread exists
// (`multi`; a single-threaded program never locks). A thread is "safe" while it promises not
// to touch heap pointers: its callee-saved registers are spilled into its record (setjmp) and
// its stack below `sp` is dead to the collector. Threads become safe when they block: waiting
// for gc_lock in an allocation, waiting on a channel / join / the print lock (rt_gc_enter_safe /
// rt_gc_leave_safe), or polling rt_gc_stop at a loop back-edge (rt_gc_safepoint). A collection
// runs with gc_lock held: it raises rt_gc_stop, waits until every other thread is safe, and then
// scans each thread's stack range [sp, stack top), its spilled registers, and its root (the task
// object of a thread that is starting or running). Leaving a safe state takes gc_lock, so no
// thread resumes during a collection. Small allocations come from per-thread caches without the
// lock (see "allocation" below); a collection empties every thread's cache before marking.

#include <pthread.h>
#include <setjmp.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include "rt_platform.h"
#include <unistd.h>

void rt_error(const char *msg);

#define PAGE_SHIFT 14
#define PAGE_SIZE ((size_t)1 << PAGE_SHIFT)
#define HEAP_RESERVE ((size_t)64 << 30)  // address space only; pages are touched on use
#define MAX_PAGES (HEAP_RESERVE >> PAGE_SHIFT)
#define GC_MIN_HEAP ((size_t)8 << 20)
// Collect when the heap in use reaches max(2 x live, live + (GC_GROWTH - 1) x scanned live): marking
// costs time in proportion to the live bytes it scans, so those earn the headroom that spaces
// collections out; pointer-free (atomic) bytes cost nothing to mark and get the old 2 x live.
#define GC_GROWTH 4
#define SMALL_MAX 8192

enum { P_FREE, P_SMALL, P_LARGE, P_CONT };

typedef struct {
    uint8_t kind, cls, atomic, marked;  // marked: large objects only
    uint32_t head;                      // P_CONT: index of the object's first page
    uint64_t size;                      // P_LARGE: object size in bytes (incl. spare byte); P_FREE run head: pages
    uint64_t *bits;                     // P_SMALL: alloc bitmap, then mark bitmap (1024 bits each)
    void *free;                         // P_SMALL on a partial list: its free slots, linked
    uint32_t next;                      // P_SMALL on a partial list: the next page there
} page_t;

static const uint32_t class_size[] = {16,   32,   48,   64,   80,   96,   112,  128,  160,  192, 224,
                                      256,  320,  384,  448,  512,  640,  768,  896,  1024, 1280, 1536,
                                      1792, 2048, 2720, 3264, 4096, 5456, 8192};
#define NCLASSES (int)(sizeof class_size / sizeof class_size[0])
// Slot lookup without a division: for an offset x < PAGE_SIZE into a page of class c, the slot is
// (x * class_recip[c]) >> 32 with class_recip[c] = floor(2^32 / size) + 1. Exact: with
// class_recip[c] x size = 2^32 + e, 0 < e <= size, it is floor(x / size + x e / (size 2^32)), and
// x e <= PAGE_SIZE x SMALL_MAX = 2^27 < 2^32 keeps the extra term below 1 / size (checked for every
// class and offset by tests/test_gc.py). class_slots[c]: slots per page.
static uint32_t class_recip[NCLASSES], class_slots[NCLASSES];
static inline uint32_t slot_of(size_t x, int c) { return (uint32_t)((x * class_recip[c]) >> 32); }

static char *heap;        // reserved range
static size_t frontier;   // pages ever handed out
static page_t *pages;
static uint8_t size_to_class[SMALL_MAX / 16 + 1];
static void *freelist[NCLASSES][2];  // [class][atomic]: slots ready to hand out (alloc bit clear)
// [class][atomic]: pages with free slots (each with its own list in page_t.free), as left by the
// last sweep; linked through page_t.next, ascending, `partial_head` is page index + 1 (0: none)
static uint32_t partial_head[NCLASSES][2], partial_tail[NCLASSES][2];
static size_t live_bytes, scanned_bytes, since_gc, target = GC_MIN_HEAP;  // scanned: live and not atomic
static int stress, stats;
static size_t growth = GC_GROWTH;  // TERN_GC_GROWTH
static size_t n_collections, total_allocated, max_heap_pages;
static double mark_secs, sweep_secs;  // (measured with TERN_GC_STATS only)
static int64_t *globals_lo, *globals_hi;

// ---- threads
#define STRLEN_SLOTS 64
typedef struct thread_rec {
    struct thread_rec *next;
    uintptr_t stack_hi;  // top of the thread's stack; 0 until the thread starts running
    uintptr_t sp;        // while safe: the stack is scanned from here up
    void *root;          // kept alive while the thread starts and runs (its task)
    jmp_buf regs;        // callee-saved registers, spilled while safe
    int safe;  // (accessed with __atomic builtins)
    // Thread-local allocation cache (used once `multi`): per [class][atomic], a free list of slots
    // this thread took from the heap in a batch. Their alloc bits are already set, so nobody else
    // hands them out; the owner pops them without the lock. `pending`: bytes handed out from the
    // cache since they were last added to since_gc (merged at every slow-path allocation).
    void *cache[NCLASSES][2];
    size_t pending;
    int64_t *xregs;  // x86-64: the thread's ARM registers kept in memory (tern/rt_x86.c), scanned as roots
    // String lengths this thread looked up (rt_gc_strlen), direct-mapped by address; the owner reads
    // and writes it without the lock, a collection drops the entries of objects it freed.
    struct { const char *s; int64_t n; } lens[STRLEN_SLOTS];
} thread_rec;

#if defined(__x86_64__)
int64_t *rt_x86_regs(void);
#define XREGS() rt_x86_regs()
#define XREGS_WORDS 32
#else
#define XREGS() ((int64_t *)0)
#define XREGS_WORDS 0
#endif

static thread_rec main_rec, *threads;
static __thread thread_rec *self_rec;
static int multi;  // set (by the only thread) before the second thread starts
static size_t n_threads = 1;  // records in `threads` (under gc_lock)
static pthread_mutex_t gc_lock = PTHREAD_MUTEX_INITIALIZER;
_Atomic int rt_gc_stop;  // a collection wants every thread at a safepoint (compiled loops poll it)

// free page runs: bucket i < 64 holds runs of exactly i+1 pages; bucket 64 holds longer ones
#define NBUCKETS 65
static uint32_t *buckets[NBUCKETS];
static size_t bucket_len[NBUCKETS], bucket_cap[NBUCKETS];

static uintptr_t *mark_stack;  // pairs (start, words)
static size_t mark_len, mark_cap;

static void report(void) {
    fprintf(stderr, "gc: %zu collections, %zu MB allocated, %zu KB live, heap high-water %zu MB, mark %.3f s, sweep %.3f s\n",
            n_collections, total_allocated >> 20, live_bytes >> 10, (max_heap_pages * PAGE_SIZE) >> 20, mark_secs,
            sweep_secs);
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void init(void) {
    heap = mmap(NULL, HEAP_RESERVE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    pages = mmap(NULL, MAX_PAGES * sizeof(page_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE,
                 -1, 0);
    if (heap == MAP_FAILED || pages == MAP_FAILED) rt_error("gc: cannot reserve the heap");
#ifdef MADV_HUGEPAGE
    // Linux, TERN_GC_HUGEPAGES=1: back the heap with transparent huge pages (where THP is "madvise"
    // or "always"): fewer first-touch faults and TLB misses (tc compiling itself: ~3 s less user
    // time of ~20), but RSS grows in 2 MB steps and a fault can stall in direct compaction (seconds,
    // under THP defrag "madvise", when memory is fragmented), so it is opt-in.
    const char *huge = getenv("TERN_GC_HUGEPAGES");
    if (huge && *huge && *huge != '0') madvise(heap, HEAP_RESERVE, MADV_HUGEPAGE);
#endif
    for (int c = NCLASSES - 1; c >= 0; c--) {
        for (uint32_t s = 0; s <= class_size[c] / 16; s++) size_to_class[s] = (uint8_t)c;
        class_recip[c] = (uint32_t)(((uint64_t)1 << 32) / class_size[c] + 1);
        class_slots[c] = (uint32_t)(PAGE_SIZE / class_size[c]);
    }
    main_rec.stack_hi = (uintptr_t)rt_stack_hi(pthread_self());
    main_rec.xregs = XREGS();
    threads = self_rec = &main_rec;
    const char *e = getenv("TERN_GC_STRESS");
    stress = e && *e && *e != '0';
    e = getenv("TERN_GC_STATS");
    stats = e && *e && *e != '0';
    if (stats) atexit(report);
    e = getenv("TERN_GC_GROWTH");
    if (e && atoi(e) >= 2) growth = (size_t)atoi(e);
}

void rt_gc_init(int64_t *globals_start, int64_t *globals_end) {
    if (!heap) init();
    globals_lo = globals_start;
    globals_hi = globals_end;
}

// ---- page runs

static void bucket_push(uint32_t first, size_t n) {
    int b = n > 64 ? 64 : (int)n - 1;
    if (bucket_len[b] == bucket_cap[b]) {
        bucket_cap[b] = bucket_cap[b] ? 2 * bucket_cap[b] : 64;
        buckets[b] = realloc(buckets[b], bucket_cap[b] * sizeof(uint32_t));
    }
    buckets[b][bucket_len[b]++] = first;
    pages[first].size = n;
}

static uint32_t take_pages(size_t n, int *fresh) {
    for (int b = n > 64 ? 64 : (int)n - 1; b < NBUCKETS; b++)
        for (size_t i = bucket_len[b]; i-- > 0;) {
            uint32_t first = buckets[b][i];
            size_t have = pages[first].size;
            if (have < n) continue;
            buckets[b][i] = buckets[b][--bucket_len[b]];
            if (have > n) bucket_push(first + (uint32_t)n, have - n);
            *fresh = 0;
            return first;
        }
    if (frontier + n > MAX_PAGES) rt_error("out of memory");
    uint32_t first = (uint32_t)frontier;
    *fresh = frontier >= max_heap_pages;  // never touched since the mmap: still zero
    frontier += n;
    if (frontier > max_heap_pages) max_heap_pages = frontier;
    return first;
}

// ---- marking

static void __attribute__((noinline)) grow_mark_stack(void) {
    mark_cap = mark_cap ? 2 * mark_cap : 4096;
    mark_stack = realloc(mark_stack, mark_cap * sizeof(uintptr_t));
    if (!mark_stack) rt_error("out of memory");
}

static inline void push_object(uintptr_t start, size_t words) {
    scanned_bytes += words * 8;
    if (mark_len + 2 > mark_cap) grow_mark_stack();
    mark_stack[mark_len++] = start;
    mark_stack[mark_len++] = words;
}

static inline __attribute__((always_inline)) void mark_word(uintptr_t w) {
    uintptr_t off = w - (uintptr_t)heap;
    if (off >= (frontier << PAGE_SHIFT)) return;
    size_t pi = off >> PAGE_SHIFT;
    page_t *p = &pages[pi];
    if (p->kind == P_SMALL) {
        int c = p->cls;
        uint32_t slot = slot_of(off & (PAGE_SIZE - 1), c);
        if (slot >= class_slots[c]) return;  // past the page's last slot
        uint64_t bit = 1ULL << (slot & 63), *alloc = p->bits, *mark = p->bits + 16;
        if (!(alloc[slot >> 6] & bit) || (mark[slot >> 6] & bit)) return;
        mark[slot >> 6] |= bit;
        uint32_t size = class_size[c];
        live_bytes += size;
        if (!p->atomic) push_object((uintptr_t)heap + (pi << PAGE_SHIFT) + (size_t)slot * size, size / 8);
        return;
    }
    if (p->kind == P_CONT) pi = p->head, p = &pages[pi];
    else if (p->kind != P_LARGE) return;
    uintptr_t start = (uintptr_t)heap + (pi << PAGE_SHIFT);
    if (w >= start + p->size || p->marked) return;
    p->marked = 1;
    live_bytes += p->size;
    if (!p->atomic) push_object(start, p->size / 8);
}

static void mark_range(const void *lo, const void *hi) {
    for (const uintptr_t *w = lo; (const void *)(w + 1) <= hi; w++) mark_word(*w);
}

// Objects popped from the mark stack wait in a small FIFO while their first lines are fetched, so
// several cache misses are in flight at once instead of one per scanned object.
#define MARK_AHEAD 16
static void drain(void) {
    uintptr_t ahead[MARK_AHEAD][2];  // (start, words)
    unsigned head = 0, n = 0;
    for (;;) {
        while (n < MARK_AHEAD && mark_len) {
            unsigned k = (head + n++) % MARK_AHEAD;
            ahead[k][1] = mark_stack[--mark_len];
            ahead[k][0] = mark_stack[--mark_len];
            __builtin_prefetch((const void *)ahead[k][0]);
        }
        if (!n) break;
        const uintptr_t *start = (const uintptr_t *)ahead[head][0];
        size_t words = ahead[head][1];
        head = (head + 1) % MARK_AHEAD, n--;
        for (size_t i = 0; i < words; i++) mark_word(start[i]);
    }
}

// ---- thread-local caches

static inline void set_alloc_bit(char *obj, int c, int on) {
    size_t pi = (size_t)(obj - heap) >> PAGE_SHIFT, slot = slot_of((size_t)(obj - heap) & (PAGE_SIZE - 1), c);
    uint64_t bit = 1ULL << (slot & 63), *w = &pages[pi].bits[slot >> 6];
    *w = on ? *w | bit : *w & ~bit;
}

// With gc_lock held and `t` not running (it is us, or it is safe / stopped): empty t's cache. Its
// slots become free again (alloc bit cleared, so a stale pointer to one cannot keep it or the rest
// of the list alive); `give_back` also puts them on the global free lists (otherwise the coming
// sweep rebuilds those). Bytes it handed out are merged into the global counters.
static void flush_cache(thread_rec *t, int give_back) {
    since_gc += t->pending;
    total_allocated += t->pending;
    t->pending = 0;
    for (int c = 0; c < NCLASSES; c++)
        for (int a = 0; a < 2; a++) {
            char *obj = t->cache[c][a];
            t->cache[c][a] = NULL;
            while (obj) {
                char *next = *(char **)obj;
                set_alloc_bit(obj, c, 0);
                if (give_back) *(void **)obj = freelist[c][a], freelist[c][a] = obj;
                obj = next;
            }
        }
}

// ---- sweeping

static void sweep(void) {
    for (int c = 0; c < NCLASSES; c++)
        for (int a = 0; a < 2; a++) freelist[c][a] = NULL, partial_head[c][a] = 0;
    for (int b = 0; b < NBUCKETS; b++) bucket_len[b] = 0;
    size_t run_start = 0, run_len = 0;
    for (size_t i = 0; i < frontier; i++) {
        page_t *p = &pages[i];
        int free_now = 0;
        if (p->kind == P_SMALL) {
            uint64_t *alloc = p->bits, *mark = p->bits + 16, any = 0;
            for (int k = 0; k < 16; k++) any |= (alloc[k] = mark[k]), mark[k] = 0;
            if (!any) {
                p->kind = P_FREE;
                free_now = 1;
            } else {  // thread the page's dead slots into its own free list; queue it if it has any
                uint32_t size = class_size[p->cls];
                char *base = heap + (i << PAGE_SHIFT);
                void *fl = NULL;
                for (size_t s = PAGE_SIZE / size; s-- > 0;)
                    if (!(alloc[s >> 6] & (1ULL << (s & 63)))) {
                        *(void **)(base + s * size) = fl;
                        fl = base + s * size;
                    }
                p->free = fl;
                if (fl) {
                    uint32_t *head = &partial_head[p->cls][p->atomic], *tail = &partial_tail[p->cls][p->atomic];
                    p->next = 0;
                    if (*head) pages[*tail - 1].next = (uint32_t)i + 1;
                    else *head = (uint32_t)i + 1;
                    *tail = (uint32_t)i + 1;
                }
            }
        } else if (p->kind == P_LARGE) {
            size_t n = (p->size + PAGE_SIZE - 1) >> PAGE_SHIFT;
            if (p->marked) {
                p->marked = 0;
                if (run_len) bucket_push((uint32_t)run_start, run_len), run_len = 0;
                i += n - 1;
                continue;
            }
            for (size_t k = 0; k < n; k++) pages[i + k].kind = P_FREE;
            if (!run_len) run_start = i;
            run_len += n;
            i += n - 1;
            continue;
        } else if (p->kind == P_FREE) {
            free_now = 1;
        }
        if (free_now) {
            if (!run_len) run_start = i;
            run_len++;
        } else if (run_len) {
            bucket_push((uint32_t)run_start, run_len);
            run_len = 0;
        }
    }
    if (run_len) frontier = run_start;  // the trailing run goes back to the frontier (pages stay mapped)
}

// ---- string lengths
//
// Strings are NUL-terminated `char *` with no stored length (they cross the C boundary as they are:
// literals, FFI, the std primitives), so len(s), s[i], s[a..b] and substr would each take a strlen:
// quadratic for a loop walking a long string by index. rt_gc_strlen remembers the lengths of long
// strings in the collected heap, per thread, by address. That is exact because heap strings are
// immutable once built (nothing writes into a string after handing it out; C may not keep or write
// a passed string, LANGUAGE.md section 16) and an object's address is reused only after a sweep
// frees it, which drops its entries (prune_lens). Strings outside the heap (literals, a C caller's)
// are measured every time.

static thread_rec *me(void);

#define STRLEN_MIN 32  // shorter strings are measured: cheaper than an entry evicting a long one

static inline size_t lens_slot(const char *s) { return ((uintptr_t)s >> 4 ^ (uintptr_t)s >> 10) & (STRLEN_SLOTS - 1); }

// After a sweep: is address w inside an allocated object?
static int is_live(uintptr_t w) {
    uintptr_t off = w - (uintptr_t)heap;
    if (off >= (frontier << PAGE_SHIFT)) return 0;
    size_t pi = off >> PAGE_SHIFT;
    page_t *p = &pages[pi];
    if (p->kind == P_SMALL) {
        uint32_t size = class_size[p->cls];
        size_t slot = (off & (PAGE_SIZE - 1)) / size;
        return slot < PAGE_SIZE / size && (p->bits[slot >> 6] >> (slot & 63) & 1);
    }
    if (p->kind == P_CONT) pi = p->head, p = &pages[pi];
    else if (p->kind != P_LARGE) return 0;
    return w < (uintptr_t)heap + (pi << PAGE_SHIFT) + p->size;
}

static void prune_lens(thread_rec *t) {
    for (int k = 0; k < STRLEN_SLOTS; k++)
        if (t->lens[k].s && !is_live((uintptr_t)t->lens[k].s)) t->lens[k].s = NULL;
}

int64_t rt_gc_strlen(const char *s) {
    if ((uintptr_t)s - (uintptr_t)heap >= HEAP_RESERVE || !heap) return (int64_t)strlen(s);
    thread_rec *t = self_rec ? self_rec : me();
    size_t k = lens_slot(s);
    if (t->lens[k].s == s) return t->lens[k].n;
    int64_t n = (int64_t)strlen(s);
    if (n >= STRLEN_MIN) t->lens[k].s = s, t->lens[k].n = n;
    return n;
}

// One extra root range, registered by a runtime that keeps collected objects in malloc'd memory (the
// GPU batch of tern/rt_gpu_batch.m: every object its queued kernels read or write stays alive).
static const void *extra_lo, *extra_hi;
extern int64_t rt_error_handler;  // tern/rt.c: the closure on_error registered (a root)
void rt_gc_extra_roots(const void *lo, const void *hi) {
    extra_lo = lo;
    extra_hi = hi;
}

static void __attribute__((noinline)) collect_from(void *sp) {
    double t0 = stats ? now() : 0;
    live_bytes = scanned_bytes = 0;
    if (multi) {  // stop the world: every other thread must be safe (they cannot leave: we hold gc_lock)
        rt_gc_stop = 1;
        for (thread_rec *t = threads; t; t = t->next)
            for (int spins = 0; t != self_rec && !__atomic_load_n(&t->safe, __ATOMIC_ACQUIRE); spins++)
                if (spins > 100) usleep(50);
                else sched_yield();
        for (thread_rec *t = threads; t; t = t->next) flush_cache(t, 0);  // cached slots are free, not live
        for (thread_rec *t = threads; t; t = t->next) {
            mark_word((uintptr_t)t->root);
            if (t == self_rec || !t->stack_hi) continue;
            mark_range(&t->regs, (char *)&t->regs + sizeof t->regs);
            if (t->xregs) mark_range(t->xregs, t->xregs + XREGS_WORDS);
            mark_range((void *)t->sp, (void *)t->stack_hi);
        }
    }
    mark_range(sp, (void *)self_rec->stack_hi);
    if (XREGS_WORDS) mark_range(XREGS(), XREGS() + XREGS_WORDS);
    if (globals_lo) mark_range(globals_lo, globals_hi);
    if (extra_lo) mark_range(extra_lo, extra_hi);
    mark_word((uintptr_t)rt_error_handler);  // on_error's closure (tern/rt.c)
    drain();
    double t1 = stats ? now() : 0;
    sweep();
    for (thread_rec *t = threads; t; t = t->next) prune_lens(t);
    if (stats) mark_secs += t1 - t0, sweep_secs += now() - t1;
    since_gc = 0;
    // (each running thread gets GC_MIN_HEAP of headroom, up to 8: fewer stop-the-world pauses)
    size_t floor = GC_MIN_HEAP * (n_threads < 8 ? n_threads : 8);
    size_t want = live_bytes + (growth - 1) * scanned_bytes;
    if (want < 2 * live_bytes) want = 2 * live_bytes;
    target = want > floor ? want : floor;
    n_collections++;
    rt_gc_stop = 0;
}

static void lock_heap(void);
static void unlock_heap(void) {
    if (multi) pthread_mutex_unlock(&gc_lock);
}

static void __attribute__((noinline)) collect(void) {
    jmp_buf regs;  // spills callee-saved registers (x19-x28, d8-d15) into this frame
    __builtin_unwind_init();
    setjmp(regs);
    collect_from(&regs);
    __asm__ volatile("" ::"r"(&regs) : "memory");
}

void rt_gc_collect(void) {
    if (!heap) init();
    lock_heap();
    collect();
    unlock_heap();
}

// ---- safe states (blocking) and thread registration

static thread_rec *me(void) {
    if (!self_rec) {  // a thread rt_conc.c did not start (e.g. a C worker): adopt it, for good
        thread_rec *t = calloc(1, sizeof *t);
        t->stack_hi = (uintptr_t)rt_stack_hi(pthread_self());
        t->xregs = XREGS();
        self_rec = t;
        pthread_mutex_lock(&gc_lock);  // (not yet in `threads`, so no collection waits for us)
        t->next = threads, threads = t;
        n_threads++;
        pthread_mutex_unlock(&gc_lock);
    }
    return self_rec;
}

// Spill the caller's registers and publish the stack bound; then the thread may block.
void __attribute__((noinline)) rt_gc_enter_safe(void) {
    thread_rec *t = me();
    setjmp(t->regs);
    // The scan starts at the stack pointer: below everything this frame saved (x86-64 pushes the
    // callee-saved registers below the frame record, so the frame address would miss them).
    uintptr_t sp;
#if defined(__x86_64__)
    __asm__ volatile("movq %%rsp, %0" : "=r"(sp));
#else
    __asm__ volatile("mov %0, sp" : "=r"(sp));
#endif
    t->sp = sp;
    __atomic_store_n(&t->safe, 1, __ATOMIC_RELEASE);
}

// Back to running: waits while a collection is in progress.
void rt_gc_leave_safe(void) {
    thread_rec *t = me();
    pthread_mutex_lock(&gc_lock);
    __atomic_store_n(&t->safe, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&gc_lock);
}

static void __attribute__((noinline)) lock_heap(void) {
    if (!multi) return;
    if (pthread_mutex_trylock(&gc_lock) == 0) return;
    rt_gc_enter_safe();  // we may wait for a whole collection: be scannable meanwhile
    pthread_mutex_lock(&gc_lock);
    __atomic_store_n(&self_rec->safe, 0, __ATOMIC_RELEASE);
}

// Is a second thread running (so a blocking call should become safe first)?
int rt_gc_is_multi(void) { return multi; }

// Compiled loops call this when rt_gc_stop is set. A thread without a record is a worker of a `parallel for`
// (tern/rt_par.c): its body never allocates and holds no heap pointer of its own (the arrays it reads and writes
// are reachable from the calling thread's frame, and the collector does not move objects), so it goes on. Adopting
// it here (me()) deadlocked: it blocked on gc_lock while the collector held it, waiting for the loop's calling
// thread, which was waiting for its workers; and an adopted worker that went idle stayed "running" for good.
void rt_gc_safepoint(void) {
    if (!multi || !self_rec) return;
    lock_heap();
    unlock_heap();
}

// The spawning thread registers the new thread (root: its task) before it starts.
void *rt_gc_thread_new(void *root) {
    if (!heap) init();
    thread_rec *t = calloc(1, sizeof *t);
    if (!t) rt_error("out of memory");
    t->root = root;
    t->safe = 1;  // not running yet: nothing to scan but the root
    if (!multi) {
        me();
        multi = 1;
    }
    lock_heap();
    t->next = threads, threads = t;
    n_threads++;
    unlock_heap();
    return t;
}

// First thing a new thread does.
void rt_gc_thread_start(void *rec) {
    thread_rec *t = rec;
    self_rec = t;
    pthread_mutex_lock(&gc_lock);
    t->stack_hi = (uintptr_t)rt_stack_hi(pthread_self());
    t->xregs = XREGS();
    __atomic_store_n(&t->safe, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&gc_lock);
}

// Last thing a thread does.
void rt_gc_thread_exit(void) {
    thread_rec *t = self_rec;
    lock_heap();
    flush_cache(t, 1);
    for (thread_rec **p = &threads; *p; p = &(*p)->next)
        if (*p == t) {
            *p = t->next;
            n_threads--;
            break;
        }
    unlock_heap();
    self_rec = NULL;
    free(t);
}

// ---- allocation
//
// Single-threaded programs (!multi) allocate straight from the global free lists, unlocked, as
// before tasks existed. With threads, a small allocation pops the calling thread's own cache: no
// lock, no atomic, no bitmap write (a relaxed load of rt_gc_stop sends it to the slow path when a
// collection is waiting, so allocating code stays a safepoint). The slow path takes gc_lock,
// merges the thread's byte counter, collects when due, and refills the cache with a whole page's
// free slots (a page the sweep left partly free, or a fresh one), setting their alloc bits.
// Large objects always take the locked global path; with TERN_GC_STRESS every allocation takes
// the slow path and collects.

static void *alloc_locked(size_t n, int atomic, int zero);

static inline void *pop_cache(thread_rec *t, int c, int atomic, int zero) {
    void **fl = &t->cache[c][atomic];
    char *obj = *fl;
    if (!obj) return NULL;
    *fl = *(void **)obj;
    uint32_t size = class_size[c];
    t->pending += size;
    if (zero) memset(obj, 0, size);
    else *(void **)obj = NULL;
    return obj;
}

// With gc_lock held: a page's worth of free class-c slots, linked (alloc bits clear): those of the
// next partial page left by the sweep, else all of a fresh page. *page: the page's index.
static char *page_slots(int c, int atomic, uint32_t *page) {
    uint32_t *head = &partial_head[c][atomic];
    if (*head) {
        page_t *p = &pages[*page = *head - 1];
        *head = p->next;
        char *fl = p->free;
        p->free = NULL;
        return fl;
    }
    int fresh;
    uint32_t pi = *page = take_pages(1, &fresh);
    page_t *p = &pages[pi];
    p->kind = P_SMALL, p->cls = (uint8_t)c, p->atomic = (uint8_t)atomic;
    if (!p->bits) p->bits = malloc(32 * sizeof(uint64_t));
    memset(p->bits, 0, 32 * sizeof(uint64_t));
    uint32_t size = class_size[c];
    char *base = heap + ((size_t)pi << PAGE_SHIFT), *fl = NULL;
    for (size_t s = PAGE_SIZE / size; s-- > 0;) *(void **)(base + s * size) = fl, fl = base + s * size;
    return fl;
}

// With gc_lock held and t's class-c cache empty: refill it. Normally with one whole page (the
// next partial one, or a fresh one): its free list becomes the cache and all its alloc bits are
// set at once (every slot is either in use or on that list). Slot by slot from the global free
// list when that holds slots (put back by exiting threads, or left from single-threaded days),
// and under TERN_GC_STRESS: two slots, so the next collection (at the next allocation) finds one
// still cached, and emptying non-empty caches is exercised all the time.
static void refill(thread_rec *t, int c, int atomic) {
    uint32_t size = class_size[c], pi;
    void **fl = &freelist[c][atomic], **dst = &t->cache[c][atomic];
    if (!stress && !*fl) {
        *dst = page_slots(c, atomic, &pi);
        size_t ns = PAGE_SIZE / size;
        uint64_t *alloc = pages[pi].bits;
        for (size_t k = 0; k < ns / 64; k++) alloc[k] = ~0ULL;
        if (ns % 64) alloc[ns / 64] = (1ULL << (ns % 64)) - 1;
        return;
    }
    for (size_t got = 0, want = stress ? 2 : PAGE_SIZE / size; got < want; got++) {
        if (!*fl) {
            if (got) break;
            *fl = page_slots(c, atomic, &pi);
        }
        char *obj = *fl;
        *fl = *(void **)obj;
        set_alloc_bit(obj, c, 1);
        *(void **)obj = *dst, *dst = obj;
    }
}

static void *alloc_slow(thread_rec *t, size_t n, int atomic, int zero) {
    since_gc += t->pending;
    total_allocated += t->pending;
    t->pending = 0;
    if (n + 1 > SMALL_MAX) return alloc_locked(n, atomic, zero);
    int c = size_to_class[(n + 1 + 15) / 16];
    if (stress) collect();  // (which empties the cache: any slot still in it now is wrong)
    void *p = pop_cache(t, c, atomic, zero);  // (we came for the safepoint, or for the stress collection)
    if (p) return p;
    if (live_bytes + since_gc >= target) collect();
    refill(t, c, atomic);
    return pop_cache(t, c, atomic, zero);
}

static inline __attribute__((always_inline)) void *alloc(size_t n, int atomic, int zero) {
    if (!multi) {  // single-threaded: pop the global list (no lock), unless a collection is due
        if (n < SMALL_MAX) {
            int c = size_to_class[(n + 1 + 15) / 16];
            char *obj = freelist[c][atomic];
            if (obj && live_bytes + since_gc < target && !stress) {
                uint32_t size = class_size[c];
                freelist[c][atomic] = *(void **)obj;
                set_alloc_bit(obj, c, 1);
                since_gc += size;
                total_allocated += size;
                if (zero) memset(obj, 0, size);
                else *(void **)obj = NULL;
                return obj;
            }
        }
        if (!heap) init();
        return alloc_locked(n, atomic, zero);
    }
    thread_rec *t = self_rec ? self_rec : me();
    if (n < SMALL_MAX && !stress && !atomic_load_explicit(&rt_gc_stop, memory_order_relaxed)) {
        void *p = pop_cache(t, size_to_class[(n + 1 + 15) / 16], atomic, zero);
        if (p) return p;
    }
    lock_heap();
    void *p = alloc_slow(t, n, atomic, zero);
    unlock_heap();
    return p;
}

static void *alloc_locked(size_t n, int atomic, int zero) {
    n += 1;  // spare byte: a one-past-the-end pointer stays inside the object
    if (stress || live_bytes + since_gc >= target) collect();
    if (n <= SMALL_MAX) {
        int c = size_to_class[(n + 15) / 16];
        uint32_t size = class_size[c];
        void **fl = &freelist[c][atomic];
        if (!*fl) {  // the next partial page's free slots, or a fresh page's
            uint32_t pi;
            *fl = page_slots(c, atomic, &pi);
        }
        char *obj = *fl;
        *fl = *(void **)obj;
        set_alloc_bit(obj, c, 1);
        since_gc += size;
        total_allocated += size;
        if (zero) memset(obj, 0, size);
        else *(void **)obj = NULL;
        return obj;
    }
    size_t np = (n + PAGE_SIZE - 1) >> PAGE_SHIFT;
    int fresh;
    uint32_t pi = take_pages(np, &fresh);
    pages[pi].kind = P_LARGE, pages[pi].atomic = (uint8_t)atomic, pages[pi].marked = 0, pages[pi].size = n;
    for (size_t k = 1; k < np; k++) pages[pi + k].kind = P_CONT, pages[pi + k].head = pi;
    char *obj = heap + ((size_t)pi << PAGE_SHIFT);
    if (zero && !fresh) memset(obj, 0, n);
    since_gc += np * PAGE_SIZE;
    total_allocated += np * PAGE_SIZE;
    return obj;
}

// The reserved heap range (NULL before the first allocation): tern/rt_metal.m maps it into the GPU's
// address space in fixed windows, once each, instead of a buffer per call (pages are never unmapped).
void rt_gc_heap(char **base, size_t *len) {
    *base = heap;
    *len = HEAP_RESERVE;
}

void *rt_alloc(size_t n) { return alloc(n, 0, 1); }
void *rt_alloc_atomic(size_t n) { return alloc(n, 1, 0); }
void *rt_alloc_atomic_zeroed(size_t n) { return alloc(n, 1, 1); }
