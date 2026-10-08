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
// allocated since) reach a target: max(GC_MIN_HEAP, 2 x live). Swept pages are kept
// and reused (no madvise), which avoids fresh-page faults in hot loops.
//
// Env vars: TERN_GC_STRESS=1 collects on every allocation (testing); TERN_GC_STATS=1
// prints a summary to stderr at exit.

#include <pthread.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

void rt_error(const char *msg);

#define PAGE_SHIFT 14
#define PAGE_SIZE ((size_t)1 << PAGE_SHIFT)
#define HEAP_RESERVE ((size_t)64 << 30)  // address space only; pages are touched on use
#define MAX_PAGES (HEAP_RESERVE >> PAGE_SHIFT)
#define GC_MIN_HEAP ((size_t)8 << 20)
#define SMALL_MAX 8192

enum { P_FREE, P_SMALL, P_LARGE, P_CONT };

typedef struct {
    uint8_t kind, cls, atomic, marked;  // marked: large objects only
    uint32_t head;                      // P_CONT: index of the object's first page
    uint64_t size;                      // P_LARGE: object size in bytes (incl. spare byte); P_FREE run head: pages
    uint64_t *bits;                     // P_SMALL: alloc bitmap, then mark bitmap (1024 bits each)
} page_t;

static const uint32_t class_size[] = {16,   32,   48,   64,   80,   96,   112,  128,  160,  192, 224,
                                      256,  320,  384,  448,  512,  640,  768,  896,  1024, 1280, 1536,
                                      1792, 2048, 2720, 3264, 4096, 5456, 8192};
#define NCLASSES (int)(sizeof class_size / sizeof class_size[0])

static char *heap;        // reserved range
static size_t frontier;   // pages ever handed out
static page_t *pages;
static uint8_t size_to_class[SMALL_MAX / 16 + 1];
static void *freelist[NCLASSES][2];  // [class][atomic]
static size_t live_bytes, since_gc, target = GC_MIN_HEAP;
static int stress, stats;
static size_t n_collections, total_allocated, max_heap_pages;
static uintptr_t stack_top;
static int64_t *globals_lo, *globals_hi;

// free page runs: bucket i < 64 holds runs of exactly i+1 pages; bucket 64 holds longer ones
#define NBUCKETS 65
static uint32_t *buckets[NBUCKETS];
static size_t bucket_len[NBUCKETS], bucket_cap[NBUCKETS];

static uintptr_t *mark_stack;  // pairs (start, words)
static size_t mark_len, mark_cap;

static void report(void) {
    fprintf(stderr, "gc: %zu collections, %zu MB allocated, %zu KB live, heap high-water %zu MB\n", n_collections,
            total_allocated >> 20, live_bytes >> 10, (max_heap_pages * PAGE_SIZE) >> 20);
}

static void init(void) {
    heap = mmap(NULL, HEAP_RESERVE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    pages = mmap(NULL, MAX_PAGES * sizeof(page_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE,
                 -1, 0);
    if (heap == MAP_FAILED || pages == MAP_FAILED) rt_error("gc: cannot reserve the heap");
    for (int c = NCLASSES - 1; c >= 0; c--)
        for (uint32_t s = 0; s <= class_size[c] / 16; s++) size_to_class[s] = (uint8_t)c;
    stack_top = (uintptr_t)pthread_get_stackaddr_np(pthread_self());
    const char *e = getenv("TERN_GC_STRESS");
    stress = e && *e && *e != '0';
    e = getenv("TERN_GC_STATS");
    stats = e && *e && *e != '0';
    if (stats) atexit(report);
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

static inline void mark_word(uintptr_t w) {
    uintptr_t off = w - (uintptr_t)heap;
    if (off >= (frontier << PAGE_SHIFT)) return;
    size_t pi = off >> PAGE_SHIFT;
    page_t *p = &pages[pi];
    if (p->kind == P_SMALL) {
        uint32_t size = class_size[p->cls];
        size_t slot = (off & (PAGE_SIZE - 1)) / size;
        if (slot >= PAGE_SIZE / size) return;
        uint64_t bit = 1ULL << (slot & 63), *alloc = p->bits, *mark = p->bits + 16;
        if (!(alloc[slot >> 6] & bit) || (mark[slot >> 6] & bit)) return;
        mark[slot >> 6] |= bit;
        live_bytes += size;
        if (p->atomic) return;
        if (mark_len + 2 > mark_cap) {
            mark_cap = mark_cap ? 2 * mark_cap : 4096;
            mark_stack = realloc(mark_stack, mark_cap * sizeof(uintptr_t));
        }
        mark_stack[mark_len++] = (uintptr_t)heap + (pi << PAGE_SHIFT) + slot * size;
        mark_stack[mark_len++] = size / 8;
        return;
    }
    if (p->kind == P_CONT) pi = p->head, p = &pages[pi];
    else if (p->kind != P_LARGE) return;
    uintptr_t start = (uintptr_t)heap + (pi << PAGE_SHIFT);
    if (w >= start + p->size || p->marked) return;
    p->marked = 1;
    live_bytes += p->size;
    if (p->atomic) return;
    if (mark_len + 2 > mark_cap) {
        mark_cap = mark_cap ? 2 * mark_cap : 4096;
        mark_stack = realloc(mark_stack, mark_cap * sizeof(uintptr_t));
    }
    mark_stack[mark_len++] = start;
    mark_stack[mark_len++] = p->size / 8;
}

static void mark_range(const void *lo, const void *hi) {
    for (const uintptr_t *w = lo; (const void *)(w + 1) <= hi; w++) mark_word(*w);
}

static void drain(void) {
    while (mark_len) {
        size_t words = mark_stack[--mark_len];
        const uintptr_t *start = (const uintptr_t *)mark_stack[--mark_len];
        for (size_t i = 0; i < words; i++) mark_word(start[i]);
    }
}

// ---- sweeping

static void sweep(void) {
    for (int c = 0; c < NCLASSES; c++) freelist[c][0] = freelist[c][1] = NULL;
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
            } else {  // rebuild this class's free list from the page's dead slots
                uint32_t size = class_size[p->cls];
                char *base = heap + (i << PAGE_SHIFT);
                void **fl = &freelist[p->cls][p->atomic];
                for (size_t s = PAGE_SIZE / size; s-- > 0;)
                    if (!(alloc[s >> 6] & (1ULL << (s & 63)))) {
                        *(void **)(base + s * size) = *fl;
                        *fl = base + s * size;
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

static void __attribute__((noinline)) collect_from(void *sp) {
    live_bytes = 0;
    mark_range(sp, (void *)stack_top);
    if (globals_lo) mark_range(globals_lo, globals_hi);
    drain();
    sweep();
    since_gc = 0;
    target = 2 * live_bytes > GC_MIN_HEAP ? 2 * live_bytes : GC_MIN_HEAP;
    n_collections++;
}

void __attribute__((noinline)) rt_gc_collect(void) {
    if (!heap) init();
    jmp_buf regs;  // spills callee-saved registers (x19-x28, d8-d15) into this frame
    __builtin_unwind_init();
    setjmp(regs);
    collect_from(&regs);
    __asm__ volatile("" ::"r"(&regs) : "memory");
}

// ---- allocation

static void *alloc(size_t n, int atomic, int zero) {
    if (!heap) init();
    n += 1;  // spare byte: a one-past-the-end pointer stays inside the object
    if (stress || live_bytes + since_gc >= target) rt_gc_collect();
    if (n <= SMALL_MAX) {
        int c = size_to_class[(n + 15) / 16];
        uint32_t size = class_size[c];
        void **fl = &freelist[c][atomic];
        if (!*fl) {  // carve a fresh page into slots
            int fresh;
            uint32_t pi = take_pages(1, &fresh);
            page_t *p = &pages[pi];
            p->kind = P_SMALL, p->cls = (uint8_t)c, p->atomic = (uint8_t)atomic;
            if (!p->bits) p->bits = malloc(32 * sizeof(uint64_t));
            memset(p->bits, 0, 32 * sizeof(uint64_t));
            char *base = heap + ((size_t)pi << PAGE_SHIFT);
            for (size_t s = PAGE_SIZE / size; s-- > 0;) {
                *(void **)(base + s * size) = *fl;
                *fl = base + s * size;
            }
        }
        char *obj = *fl;
        *fl = *(void **)obj;
        size_t pi = (size_t)(obj - heap) >> PAGE_SHIFT, slot = (size_t)(obj - heap - (pi << PAGE_SHIFT)) / size;
        pages[pi].bits[slot >> 6] |= 1ULL << (slot & 63);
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

void *rt_alloc(size_t n) { return alloc(n, 0, 1); }
void *rt_alloc_atomic(size_t n) { return alloc(n, 1, 0); }
void *rt_alloc_atomic_zeroed(size_t n) { return alloc(n, 1, 1); }
