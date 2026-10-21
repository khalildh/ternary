// `gpu kernel` launches on Linux through the CUDA driver API (docs/cuda.md "Host runtime"): the compiled
// program passes the PTX of its gpu kernels (tern/gpuk_ptx.py); this file loads the driver (libcuda.so.1, or
// $TERN_LIBCUDA) with dlopen at the first use, so it builds and links without CUDA installed, and a program
// with no driver behaves as rt_nogpu.c's did: rt_gpu_available() is 0, a launch reports there is no device.
// The checks and their messages are those of tern/rt_gpu_lang.m's rt_gpuk_launch (keep them in step).
#include <dlfcn.h>
#include <unistd.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void rt_error(const char *msg);

typedef struct { int64_t len, cap; int64_t *items; } list_t;  // must match rt.c

typedef struct {
    int64_t dtype, rank, size;
    char *data;
    int64_t *buf;  // tbuf_t: its first field is the version, bumped when the data change (tern/rt_tensor.c)
    int64_t shape[6], stride[6];
} gk_tensor_t;  // must match tensor_t in tern/rt_tensor.c

static int gk_esize(int64_t d) { return d == 0 || d == 1 ? 1 : d == 2 ? 2 : d == 4 || d == 6 ? 8 : 4; }

// ---- the driver API, declared here (no CUDA headers)

typedef int CUresult;  // CUDA_SUCCESS = 0
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef unsigned long long CUdeviceptr;

static struct {
    CUresult (*Init)(unsigned);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*DevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*CtxSetCurrent)(CUcontext);
    CUresult (*ModuleLoadData)(CUmodule *, const void *);
    CUresult (*ModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*MemAlloc)(CUdeviceptr *, size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*MemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream,
                             void **, void **);
    CUresult (*CtxSynchronize)(void);
    CUresult (*GetErrorString)(CUresult, const char **);
    // optional (an older driver may lack them): the transfers fall back to the synchronous, pageable path
    CUresult (*MemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*MemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
} cu;

static pthread_mutex_t cu_lock = PTHREAD_MUTEX_INITIALIZER;
static int cu_state;  // 0 not tried, 1 ready, -1 no driver / no device
static CUcontext cu_ctx;
static int gpu_log;  // TERN_GPU_LOG=1: one line per launch on stderr

static int cu_load(void) {
    const char *path = getenv("TERN_LIBCUDA");
    void *h = dlopen(path && *path ? path : "libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    gpu_log = getenv("TERN_GPU_LOG") && !strcmp(getenv("TERN_GPU_LOG"), "1");
    if (!h) {
        if (gpu_log) fprintf(stderr, "gpu: no CUDA driver (%s)\n", dlerror());
        return -1;
    }
#define SYM(field, name) \
    if (!(*(void **)&cu.field = dlsym(h, name))) return -1;
    SYM(Init, "cuInit")
    SYM(DeviceGet, "cuDeviceGet")
    SYM(DevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain")
    SYM(CtxSetCurrent, "cuCtxSetCurrent")
    SYM(ModuleLoadData, "cuModuleLoadData")
    SYM(ModuleGetFunction, "cuModuleGetFunction")
    SYM(MemAlloc, "cuMemAlloc_v2")
    SYM(MemFree, "cuMemFree_v2")
    SYM(MemcpyHtoD, "cuMemcpyHtoD_v2")
    SYM(MemcpyDtoH, "cuMemcpyDtoH_v2")
    SYM(LaunchKernel, "cuLaunchKernel")
    SYM(CtxSynchronize, "cuCtxSynchronize")
    SYM(GetErrorString, "cuGetErrorString")
#undef SYM
#define OPT(field, name, alt)     if (!(*(void **)&cu.field = dlsym(h, name))) *(void **)&cu.field = dlsym(h, alt);
    OPT(MemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync")
    OPT(MemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync")
#undef OPT
    CUdevice dev;
    if (cu.Init(0) || cu.DeviceGet(&dev, 0) || cu.DevicePrimaryCtxRetain(&cu_ctx, dev) || cu.CtxSetCurrent(cu_ctx)) {
        if (gpu_log) fprintf(stderr, "gpu: the CUDA driver has no usable device\n");
        return -1;
    }
    if (gpu_log) fprintf(stderr, "gpu: CUDA device 0\n");
    return 1;
}

// whether a CUDA device is usable (the first call loads the driver); call with cu_lock held
static int cu_ready_locked(void) {
    if (!cu_state) cu_state = cu_load();
    return cu_state == 1;
}

int64_t rt_gpu_available(void) {
    pthread_mutex_lock(&cu_lock);
    int ok = cu_ready_locked();
    pthread_mutex_unlock(&cu_lock);
    return ok;
}

static const char *cu_errstr(CUresult r) {
    const char *s = NULL;
    if (cu.GetErrorString && cu.GetErrorString(r, &s) == 0 && s) return s;
    static __thread char buf[48];
    snprintf(buf, sizeof buf, "CUDA error %d", r);
    return buf;
}

// ---- modules (one per distinct PTX text) and their functions, cached

typedef struct { const char *src, *text; size_t len; CUmodule mod; } cu_module_t;  // src: the caller's address
typedef struct { CUmodule mod; char *name; CUfunction fn; } cu_function_t;
static cu_module_t *mods;
static int nmods, capmods;
static cu_function_t *fns;
static int nfns, capfns;

// the module of PTX text src: by the address of the (constant) string the compiled program passes, then by
// its contents (the same text at another address); 0 or the driver's error. Call with cu_lock held.
static CUresult cu_module(const char *src, CUmodule *out) {
    for (int i = 0; i < nmods; i++)
        if (mods[i].src == src) return *out = mods[i].mod, 0;
    size_t len = strlen(src);
    for (int i = 0; i < nmods; i++)
        if (mods[i].len == len && !memcmp(mods[i].text, src, len)) return *out = mods[i].mod, 0;
    CUmodule m;
    CUresult r = cu.ModuleLoadData(&m, src);
    if (r) return r;
    if (nmods == capmods) {
        capmods = capmods ? 2 * capmods : 8;
        mods = realloc(mods, sizeof *mods * capmods);
    }
    char *copy = malloc(len + 1);  // (the contents key: a caller's text need not outlive the call)
    memcpy(copy, src, len + 1);
    mods[nmods++] = (cu_module_t){src, copy, len, m};
    *out = m;
    return 0;
}

static CUresult cu_function(CUmodule m, const char *name, CUfunction *out) {
    for (int i = 0; i < nfns; i++)
        if (fns[i].mod == m && !strcmp(fns[i].name, name)) return *out = fns[i].fn, 0;
    CUfunction f;
    CUresult r = cu.ModuleGetFunction(&f, m, name);
    if (r) return r;
    if (nfns == capfns) {
        capfns = capfns ? 2 * capfns : 16;
        fns = realloc(fns, sizeof *fns * capfns);
    }
    fns[nfns++] = (cu_function_t){m, strdup(name), f};
    *out = f;
    return 0;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

// Page-locked host memory, and asynchronous copies.
//
// Measured on this machine: a bulk copy runs at 7.0 GB/s pageable and 12.4 GB/s page-locked, but the
// trainer was getting 3.3 -- it moves ~264 MB as ~190 buffers of ~1.4 MB, and each cuMemcpyDtoH at the
// flush blocked on its own. So two things: register the host pages so the driver can DMA out of them,
// and issue the copies asynchronously on the default stream, which the launches already use, so they
// queue back to back behind the kernels and one synchronise covers the lot.
//
// Registration is of the live buffer's own page-aligned extent, kept in a sorted non-overlapping list.
// Not of fixed chunks of the heap: it is a 64 GB reserved region, mostly uncommitted, and registering
// uncommitted pages is what broke an earlier attempt at this. CUDA rejects a registration overlapping
// an existing one, so a range that straddles a registered one is left pageable rather than split.
// Copies on the default stream, which the launches already use, so they are ordered with the kernels and
// one synchronise at the flush covers everything. That is the point: the flush was synchronising first and
// then blocking on ~190 copies of ~1.4 MB in turn.
//
// Not page-locked, and that is a measured dead end rather than an omission. On this machine a bulk copy
// runs at 7.0 GB/s pageable and 12.4 GB/s locked, so locking looks like 1.7x -- but the GC heap is one
// large mostly-uncommitted mapping, and registering it whole fails (out of memory) while registering parts
// of it leaves the driver rejecting copies elsewhere in the same mapping ("invalid argument", caught by
// tests/gpu_batch_check.tern). Staging through a cuMemAllocHost buffer is not a way round it either: a
// 12 GB/s DMA behind a 10 GB/s memcpy is ~5.5 GB/s, worse than the 7 GB/s pageable path. The way to get
// it would be for the GC to take its heap from cuMemHostAlloc, which is a change to rt_gc.c, not here.
static CUresult copy_to_dev(CUdeviceptr d, const void *p, size_t n) {
    if (cu.MemcpyHtoDAsync) return cu.MemcpyHtoDAsync(d, p, n, NULL);
    return cu.MemcpyHtoD(d, p, n);
}

static CUresult copy_to_host(void *p, CUdeviceptr d, size_t n) {
    if (cu.MemcpyDtoHAsync) return cu.MemcpyDtoHAsync(p, d, n, NULL);
    return cu.MemcpyDtoH(p, d, n);
}

// ---- GPU batches: device-resident buffers across the launches of one gpu_batch_begin / gpu_batch_end region
//
// Outside a batch every launch allocates its buffers, uploads them, runs, waits, downloads them and frees
// (rt_gpuk_launch below): correct, and the only behaviour before this. Inside a batch a buffer group's device
// copy is kept here and reused by the later launches of the same region -- nothing is uploaded that is already
// there, nothing waits, and nothing is downloaded until the batch ends. LANGUAGE.md 19: inside a batch a launch
// "is queued instead and the batch's next wait runs it", so a program that opens one has already accepted that
// its tensors are not readable on the host until it closes it (the trainer's step is one batch, as on Metal).
//
// Only `gpu kernel` launches batch. rt_batch_on() stays 0 (tern/rt_nogpu.c), so the runtime's own batch-routed
// builtins -- rt_bq_*, Metal's rt_gpu_batch.m -- are untouched and still report there is no Metal GPU.

// A pool of device allocations, reused by size. cuMemFree synchronises the device, and a step frees ~190
// buffers, so returning them here instead costs nothing and removes that. The contents are still uploaded and
// downloaded exactly as before: this changes only where the memory comes from, never what a kernel reads.
typedef struct { CUdeviceptr dev; size_t n; } block_t;

static block_t *pool;
static int npool, cappool;
static size_t pool_bytes, pool_cap;   // TERN_GPU_POOL_MB (default 1024): free rather than keep past this

// An exact size match only: the ranges repeat step after step, and a loose fit would waste device memory
// and make the reuse depend on allocation order.
static int pool_get(size_t n, CUdeviceptr *out) {
    for (int i = 0; i < npool; i++)
        if (pool[i].n == n) {
            *out = pool[i].dev;
            pool_bytes -= n;
            pool[i] = pool[--npool];
            return 1;
        }
    return 0;
}

static void pool_put(CUdeviceptr dev, size_t n) {
    if (!pool_cap) {   // also reached by a program that never opens a batch
        const char *s = getenv("TERN_GPU_POOL_MB");
        long mb = s && *s ? strtol(s, NULL, 10) : 1024;
        pool_cap = (size_t)(mb > 0 ? mb : 1024) << 20;
    }
    if (pool_bytes + n > pool_cap) {
        cu.MemFree(dev);
        return;
    }
    if (npool == cappool) {
        cappool = cappool ? 2 * cappool : 64;
        pool = realloc(pool, (size_t)cappool * sizeof *pool);
    }
    pool[npool++] = (block_t){dev, n};
    pool_bytes += n;
}

typedef struct {
    char *lo, *hi; CUdeviceptr dev; size_t n; int dirty;
    int arena;                // its device memory is the arena's, not the pool's: do not free it
    char tag[72]; int hits;   // what made the entry, and how many later launches reused it (TERN_GPU_DUMP)
} resident_t;

void rt_gc_extra_roots(const void *lo, const void *hi);  // tern/rt_gc.c
void rt_gc_heap(char **base, size_t *len);               // tern/rt_gc.c: the reserved heap range (rt_gpu_batch.m's on Metal)

// ---- the device arena: one allocation mirroring the low end of the GC heap
//
// A step's ~190 buffers each had their own cuMemAlloc, so their device addresses bore no relation to
// their host ones and every one had to come back in a copy of its own: ~190 of ~1.4 MB, which reached
// 3.3 GB/s where a bulk copy on this machine does 7.0 pageable and 12.4 page-locked. The arena is one
// cuMemAlloc over [heap, heap + arena_len) with host offset X at arena offset X, so a buffer's device
// address is arithmetic, neighbours in the heap are neighbours on the device, and the flush can merge
// runs of them into a few large copies (res_flush below). tern/rt_metal.m does the same with no-copy
// heap windows; here the copies are real, so the arena is device memory and has to be paid for.
//
// The heap is a 64 GB MAP_NORESERVE reservation, so the arena mirrors a prefix of it, not the whole:
// arena_len grows (at a batch boundary, never inside one -- the addresses handed to a running batch
// must not move) to the high-water of what the kernels have asked for, up to TERN_GPU_ARENA_MB. A
// buffer outside it, or outside the heap altogether, takes the pooled per-buffer path exactly as before,
// so the arena is an optimisation of where the device memory comes from and never a correctness term.
static CUdeviceptr arena_dev;
static char *arena_host;      // the heap base (rt_gc_heap), NULL until the first batch
static size_t arena_len;      // how much of it is mirrored
static size_t arena_want;     // the highest end a kernel has asked for: what to grow to
static size_t arena_cap;      // TERN_GPU_ARENA_MB (default 1536), 0 to switch the arena off
static size_t arena_start;    // TERN_GPU_ARENA_START_MB (default 1): the first batch's size, before
                              // anything is known about the heap -- see arena_grow
static int arena_dead;        // the device refused the allocation: stay on the pooled path

// [p, p + n) inside the mirrored prefix? *off is its arena (= heap) offset.
static int arena_has(const char *p, size_t n, size_t *off) {
    if (!arena_dev || !n) return 0;
    size_t d = (size_t)((uintptr_t)p - (uintptr_t)arena_host);   // wraps below the base: then d > arena_len
    if (d > arena_len || n > arena_len - d) return 0;
    *off = d;
    return 1;
}

// Note how much of the heap the kernels want mirrored. Called for every buffer, in or out of the arena.
static void arena_note(const char *p, size_t n) {
    if (!arena_host) return;
    size_t d = (size_t)((uintptr_t)p - (uintptr_t)arena_host), hl;
    char *hb;
    rt_gc_heap(&hb, &hl);
    if (hb != arena_host || d >= hl || n > hl - d) return;   // not in the heap
    if (d + n > arena_want) arena_want = d + n;
}

// Grow the arena to the high-water. Only between batches: nothing is resident, so no device address of
// the old allocation survives the swap and the contents need not be preserved.
static void arena_grow(void) {
    if (arena_dead) return;
    if (!arena_cap) {
        const char *s = getenv("TERN_GPU_ARENA_MB");
        long mb = s && *s ? strtol(s, NULL, 10) : 1536;
        if (mb <= 0) { arena_dead = 1; return; }
        arena_cap = (size_t)mb << 20;
        s = getenv("TERN_GPU_ARENA_START_MB");
        long sm = s && *s ? strtol(s, NULL, 10) : 1;
        arena_start = (size_t)(sm > 0 ? sm : 0) << 20;
        size_t hl;
        rt_gc_heap(&arena_host, &hl);
        if (!arena_host) { arena_cap = 0; return; }   // no heap yet: try again at the next batch
    }
    // Sized from what the batches so far have asked for, and from the second batch on that is the heap's
    // high-water with a quarter again for its growth. The first batch has nothing to go on, so it gets
    // arena_start: small, because a guess is device memory spent on nothing, but not zero, because a
    // program with only one batch (tests/gpu_batch_check.tern) would otherwise never use the arena at
    // all and the path would go untested.
    size_t want = arena_want ? arena_want + (arena_want >> 2) : arena_start;
    if (want <= arena_len) return;
    size_t gran = want >= (64 << 20) ? (size_t)64 << 20 : (size_t)1 << 20;   // coarse only once it is large
    if (want < gran) want = gran;
    want = (want + gran - 1) & ~(gran - 1);
    if (want > arena_cap) want = arena_cap;
    if (want <= arena_len) return;
    // Free the old one first: holding both would want twice the arena in VRAM at the moment of the swap,
    // and there is nothing in it to preserve (a grow happens only between batches, nothing is resident).
    size_t had = arena_len;
    if (arena_dev) cu.MemFree(arena_dev);
    arena_dev = 0;
    arena_len = 0;
    CUdeviceptr d;
    if (cu.MemAlloc(&d, want) && (!had || cu.MemAlloc(&d, want = had))) {
        if (gpu_log) fprintf(stderr, "gpu: no %zu MB device arena, staying on the per-buffer path\n", want >> 20);
        arena_dead = 1;
        return;
    }
    arena_dev = d;
    arena_len = want;
    if (gpu_log) fprintf(stderr, "gpu: device arena %zu MB over the GC heap at %p\n", want >> 20, (void *)arena_host);
}

static pthread_mutex_t res_lock = PTHREAD_MUTEX_INITIALIZER;
static resident_t *res;
static int nres, capres, batch_depth;
static pthread_t batch_owner;   // a batch is the opening thread's, as rt_gpu_batch.m:128 has it

// The tensors a batch holds device copies of, as GC roots. The collector cannot see `res` (it is realloc'd,
// and tern/rt_gc.c: "memory from malloc is invisible to the collector"), and an address is reused after a
// sweep (rt_gc.c), so without this a tensor dropped by the tern code mid-step can be collected, its page
// handed to something else, and res_flush then writes the device copy over whatever now lives there.
// rt_gpu_lang.m:429 does the same with rt_batch_keep(t); on Linux rt_gpu_batch.m is not linked, so the
// single rt_gc_extra_roots range is ours to own.
static const void **keep;
static int nkeep, capkeep;

static void keep_add(const void *t) {
    for (int i = 0; i < nkeep; i++)
        if (keep[i] == t) return;
    if (nkeep == capkeep) {
        capkeep = capkeep ? 2 * capkeep : 64;
        keep = realloc(keep, (size_t)capkeep * sizeof *keep);
    }
    keep[nkeep++] = t;
    rt_gc_extra_roots(keep, keep + nkeep);   // republished: realloc may have moved the array
}
static size_t res_bytes, res_cap;  // TERN_GPU_CACHE_MB (default 3072): flush the cache past this much device memory
static size_t res_gap;             // TERN_GPU_GAP_KB (default 256): merge arena ranges no further apart
static size_t res_up;              // bytes uploaded at a buffer's first touch in this batch (reported only)

// Download every dirty buffer and free them all. One CtxSynchronize covers the region's launches.
static CUresult res_flush(void) {
    CUresult r = 0;
    double t0 = gpu_log ? now_us() : 0;
    size_t down = 0;
    int n = nres;
    size_t up = 0;
    int ncopy = 0;
    // Queue every download on the default stream, behind the batch's launches, before waiting on any of
    // them: ~190 copies of ~1.4 MB, so blocking on each in turn cost far more than the bytes do.
    //
    // The arena-backed ones go first, merged: sorted by host address, a run of dirty ranges separated by
    // no more than GAP is one copy, because their device addresses are their host offsets and so are
    // contiguous too. The bytes in the gaps are not the batch's, and the arena's copy of them is stale --
    // so each gap is uploaded from the host first, on the same stream and therefore ahead of the download
    // that reads it back. That round trip leaves those host bytes exactly as they were (it is the only
    // thing that makes merging safe at all: nothing else may be written over live memory), and costs
    // 2 x GAP of traffic to save a copy boundary, which is why GAP is small.
    int *ix = NULL, m = 0;
    for (int i = 0; i < nres; i++)
        if (res[i].arena && res[i].dirty && res[i].hi > res[i].lo) m++;
    if (m) {
        ix = malloc((size_t)m * sizeof *ix);
        m = 0;
        for (int i = 0; i < nres; i++)
            if (res[i].arena && res[i].dirty && res[i].hi > res[i].lo) ix[m++] = i;
        for (int i = 1; i < m; i++)   // insertion sort by host address: m is ~200 and nearly sorted
            for (int j = i; j > 0 && res[ix[j]].lo < res[ix[j - 1]].lo; j--) {
                int t = ix[j]; ix[j] = ix[j - 1]; ix[j - 1] = t;
            }
    }
    for (int i = 0; i < m && !r;) {
        char *rlo = res[ix[i]].lo, *rhi = res[ix[i]].hi;
        int j = i + 1;
        for (; j < m; j++) {
            char *nlo = res[ix[j]].lo;
            if (nlo > rhi && (size_t)(nlo - rhi) > res_gap) break;
            if (nlo > rhi) {   // mirror the gap, so reading it back writes the host's own bytes
                r = copy_to_dev(arena_dev + (CUdeviceptr)(rhi - arena_host), rhi, (size_t)(nlo - rhi));
                up += (size_t)(nlo - rhi);
                if (r) break;
            }
            if (res[ix[j]].hi > rhi) rhi = res[ix[j]].hi;
        }
        if (!r) {
            r = copy_to_host(rlo, arena_dev + (CUdeviceptr)(rlo - arena_host), (size_t)(rhi - rlo));
            down += (size_t)(rhi - rlo);
            ncopy++;
        }
        i = j;
    }
    free(ix);
    for (int i = 0; i < nres && !r; i++)
        if (!res[i].arena && res[i].dirty && res[i].hi > res[i].lo) {
            r = copy_to_host(res[i].lo, res[i].dev, (size_t)(res[i].hi - res[i].lo));
            down += (size_t)(res[i].hi - res[i].lo);
            ncopy++;
        }
    double t1 = gpu_log ? now_us() : 0;
    if (nres && !r) r = cu.CtxSynchronize();   // the kernels and the downloads both land here
    double t2 = gpu_log ? now_us() : 0;
    // What the resident set is made of, for working out where a step's traffic goes: TERN_GPU_DUMP=N
    // prints the N largest entries of the first few flushes, each with the kernel and parameter that
    // put it there and its tensor's shape, and then how few copies the dirty ranges would merge into
    // at a range of gap thresholds (which is what TERN_GPU_GAP_KB chooses between). Off by default,
    // and it costs an n log n sort of ~200 entries only when it is on.
    {
        const char *ds = getenv("TERN_GPU_DUMP");
        static long dump_top = -1;
        static long dumped;
        if (dump_top < 0) dump_top = ds && *ds ? strtol(ds, NULL, 10) : 0;
        if (dump_top > 0 && n && dumped++ < 3) {
            int *ix = malloc((size_t)n * sizeof *ix);
            for (int i = 0; i < n; i++) ix[i] = i;
            for (int i = 1; i < n; i++)   // insertion sort by size, descending
                for (int j = i; j > 0 && res[ix[j]].n > res[ix[j - 1]].n; j--) {
                    int t = ix[j]; ix[j] = ix[j - 1]; ix[j - 1] = t;
                }
            size_t tot = 0, dtot = 0;
            for (int i = 0; i < n; i++) { tot += res[i].n; if (res[i].dirty) dtot += res[i].n; }
            fprintf(stderr, "gpu: DUMP flush #%ld: %d entries, %.2f MB resident, %.2f MB dirty\n",
                    dumped, n, tot / 1048576.0, dtot / 1048576.0);
            size_t cum = 0;
            for (int i = 0; i < n && i < dump_top; i++) {
                cum += res[ix[i]].n;
                fprintf(stderr, "gpu: DUMP %3d  %9.3f MB  cum %5.1f%%  %s  hits %d  %s\n", i,
                        res[ix[i]].n / 1048576.0, 100.0 * cum / (tot ? tot : 1),
                        res[ix[i]].dirty ? "DIRTY" : "clean", res[ix[i]].hits, res[ix[i]].tag);
            }
            // coalescing potential: sort by host address, merge runs separated by at most GAP
            for (int i = 1; i < n; i++)
                for (int j = i; j > 0 && res[ix[j]].lo < res[ix[j - 1]].lo; j--) {
                    int t = ix[j]; ix[j] = ix[j - 1]; ix[j - 1] = t;
                }
            char *hb = NULL; size_t hl = 0;
            rt_gc_heap(&hb, &hl);
            fprintf(stderr, "gpu: DUMP heap base %p len %zu MB; lowest off %.2f MB, highest end %.2f MB\n",
                    (void *)hb, hl >> 20, hb ? (res[ix[0]].lo - hb) / 1048576.0 : -1.0,
                    hb ? (res[ix[n - 1]].hi - hb) / 1048576.0 : -1.0);
            for (size_t gap = 0; gap <= (size_t)64 << 20; gap = gap ? gap * 8 : 65536) {
                int runs = 1; size_t span = res[ix[0]].n, dspan = res[ix[0]].dirty ? res[ix[0]].n : 0;
                char *rl = res[ix[0]].lo, *rh = res[ix[0]].hi;
                int rdirty = res[ix[0]].dirty;
                size_t druns_b = 0; int druns = 0;
                for (int i = 1; i < n; i++) {
                    if ((size_t)(res[ix[i]].lo - rh) <= gap) {
                        if (res[ix[i]].hi > rh) rh = res[ix[i]].hi;
                        rdirty |= res[ix[i]].dirty;
                    } else {
                        span += 0; if (rdirty) { druns++; druns_b += (size_t)(rh - rl); }
                        runs++; rl = res[ix[i]].lo; rh = res[ix[i]].hi; rdirty = res[ix[i]].dirty;
                    }
                }
                if (rdirty) { druns++; druns_b += (size_t)(rh - rl); }
                (void)span; (void)dspan;
                fprintf(stderr, "gpu: DUMP gap %6zu KB -> %4d runs, dirty runs %4d moving %.2f MB\n",
                        gap >> 10, runs, druns, druns_b / 1048576.0);
            }
            free(ix);
        }
    }
    for (int i = 0; i < nres; i++)
        if (!res[i].arena) pool_put(res[i].dev, res[i].n);
    if (gpu_log && n)
        // Issue and sync are reported apart but the rate is over their sum, because which of the two a
        // transfer lands in is not a property of the transfer: a cuMemcpyDtoHAsync out of *pageable*
        // memory blocks in the call, so it is paid at issue, while out of page-locked memory it is
        // truly asynchronous and is paid at the synchronise. Reading either alone compares runs by
        // where the driver chose to spend the time rather than by how much time it spent.
        fprintf(stderr, "gpu: batch flush, %d buffers, %.1f MB resident | down %.1f MB in %d copies (+%.1f MB gaps up) | issue %.1f + sync %.1f = %.1f ms, %.2f GB/s | step uploads %.1f MB\n",
                n, res_bytes / 1048576.0, down / 1048576.0, ncopy, up / 1048576.0,
                (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, (t2 - t0) / 1000.0,
                (down + up) / 1073.741824 / ((t2 - t0) > 0 ? (t2 - t0) : 1), res_up / 1048576.0);
    nres = 0;
    res_bytes = 0;
    res_up = 0;
    nkeep = 0;
    rt_gc_extra_roots(NULL, NULL);
    return r;
}

// The entry whose range contains [lo, hi), or -1. A group that only partly overlaps an entry would alias two
// device copies of the same host bytes, so those entries are flushed first (res_evict) and it allocates fresh.
static int res_find(const char *lo, const char *hi) {
    for (int i = 0; i < nres; i++)
        if (res[i].lo <= lo && hi <= res[i].hi) return i;
    return -1;
}

static int res_overlaps(const char *lo, const char *hi) {
    for (int i = 0; i < nres; i++)
        if (lo < res[i].hi && res[i].lo < hi) return 1;
    return 0;
}

static void res_add(char *lo, char *hi, CUdeviceptr dev, const char *tag) {
    if (nres == capres) {
        capres = capres ? 2 * capres : 32;
        res = realloc(res, (size_t)capres * sizeof *res);
    }
    res[nres++] = (resident_t){lo, hi, dev, (size_t)(hi - lo), 0, 0, {0}, 0};
    snprintf(res[nres - 1].tag, sizeof res[nres - 1].tag, "%s", tag ? tag : "?");
    res_bytes += (size_t)(hi - lo);
}

int64_t rt_gpu_batch_begin(void) {
    extern int rt_metal_device_mode(void);  // tern/rt_nogpu.c: validates TERN_DEVICE, as its own begin did
    rt_metal_device_mode();
    if (!res_cap) {
        const char *s = getenv("TERN_GPU_CACHE_MB");
        long mb = s && *s ? strtol(s, NULL, 10) : 3072;
        res_cap = (size_t)(mb > 0 ? mb : 3072) << 20;
        s = getenv("TERN_GPU_GAP_KB");
        long kb = s && *s ? strtol(s, NULL, 10) : 256;
        res_gap = (size_t)(kb > 0 ? kb : 0) << 10;
    }
    pthread_mutex_lock(&res_lock);
    if (batch_depth++ == 0) {
        batch_owner = pthread_self();
        pthread_mutex_lock(&cu_lock);          // the arena grows only here, between batches
        if (cu_ready_locked() && !cu.CtxSetCurrent(cu_ctx)) arena_grow();
        pthread_mutex_unlock(&cu_lock);
    }
    pthread_mutex_unlock(&res_lock);
    return 0;
}

int64_t rt_gpu_batch_end(void) {
    pthread_mutex_lock(&res_lock);
    CUresult r = 0;
    if (batch_depth > 0 && --batch_depth == 0) r = res_flush();
    pthread_mutex_unlock(&res_lock);
    if (r) {
        char msg[256];
        snprintf(msg, sizeof msg, "gpu batch: the GPU command failed: %s", cu_errstr(r));
        rt_error(msg);
    }
    return 0;
}

// ---- `gpu kernel`: launch(k, groups, args...) (tern/gpuk.py; PTX from tern/gpuk_ptx.py)
//
// src: the PTX module of every gpu kernel / fn of the program; mname: the kernel's entry name; sig as for
// tern/rt_gpu_lang.m: "<name>;tx,ty,tz", then per parameter ";b:<name>" (a buffer: a tensor) or ";s<c>:<name>"
// (a scalar, c: l int64, L uint64, i int32, I uint32, f float32). argv: per parameter the tensor pointer or the
// value (an int, or a float's double bits). groups: an int, or a list of 1 to 3 ints when groups_list. One PTX
// parameter per tern parameter (docs/cuda.md): a buffer is the .u64 address of a device copy of the tensor's
// elements (copied back after the launch), a scalar its own .s64 / .u64 / .s32 / .u32 / .f32. The launch waits
// for the GPU; the interpreter (tern/gpuk_sim.py) defines what it computes.

typedef struct { char kind, code; const char *name; int nlen; } gk_param_t;

void rt_gpuk_launch(const char *src, const char *mname, const char *sig, const int64_t *argv, int64_t groups,
                    int64_t groups_list) {
    char msg[512], name[128];
    snprintf(name, sizeof name, "%.*s", (int)(strchr(sig, ';') - sig), sig);
    sig = strchr(sig, ';') + 1;
    int64_t g[3] = {1, 1, 1};
    if (groups_list) {
        const list_t *l = (const list_t *)groups;
        int ok = l->len >= 1 && l->len <= 3;
        for (int64_t i = 0; ok && i < l->len; i++) ok = l->items[i] >= 0, g[i] = l->items[i];
        if (!ok) {
            snprintf(msg, sizeof msg, "launch %s: groups is an int or a list of 1 to 3 ints >= 0 (threadgroups per axis)",
                     name);
            rt_error(msg);
        }
    } else {
        if (groups < 0) {
            snprintf(msg, sizeof msg, "launch %s: groups is an int or a list of 1 to 3 ints >= 0 (threadgroups per axis)",
                     name);
            rt_error(msg);
        }
        g[0] = groups;
    }
    unsigned tx = 1, ty = 1, tz = 1;
    sscanf(sig, "%u,%u,%u", &tx, &ty, &tz);
    gk_param_t ps[64];
    int np = 0;
    for (const char *p = strchr(sig, ';'); p && np < 64; p = strchr(p + 1, ';')) {
        const char *q = p + 1, *c = strchr(q, ':'), *e = strchr(q, ';');
        ps[np].kind = q[0];
        ps[np].code = q[1];   // a scalar's type code, or 'c' for a buffer the kernel never writes (compiler.launch)
        ps[np].name = c + 1;
        ps[np].nlen = (int)((e ? e : c + 1 + strlen(c + 1)) - (c + 1));
        np++;
    }
    for (int k = 0; k < np; k++) {
        if (ps[k].kind == 'b') {
            const gk_tensor_t *t = (const gk_tensor_t *)argv[k];
            int64_t s = 1;
            for (int64_t i = t->rank - 1; i >= 0; i--) {
                if (t->shape[i] != 1 && t->stride[i] != s) {
                    snprintf(msg, sizeof msg, "launch %s: %.*s must be contiguous (contiguous(t) makes a copy)", name,
                             ps[k].nlen, ps[k].name);
                    rt_error(msg);
                }
                s *= t->shape[i];
            }
        } else {
            int64_t v = argv[k];
            int bad = ps[k].code == 'L' ? v < 0 : ps[k].code == 'i' ? v < INT32_MIN || v > INT32_MAX
                    : ps[k].code == 'I' ? v < 0 || v > UINT32_MAX : 0;
            if (bad) {
                const char *tn = ps[k].code == 'L' ? "uint64" : ps[k].code == 'i' ? "int32" : "uint32";
                snprintf(msg, sizeof msg, "launch %s: %.*s = %lld does not fit %s", name, ps[k].nlen, ps[k].name,
                         (long long)v, tn);
                rt_error(msg);
            }
        }
    }
    if (g[0] == 0 || g[1] == 0 || g[2] == 0) return;
    pthread_mutex_lock(&cu_lock);
    if (!cu_ready_locked()) {
        pthread_mutex_unlock(&cu_lock);
        snprintf(msg, sizeof msg, "launch %s: no CUDA device (gpu kernels need the GPU)", name);
        rt_error(msg);
    }
    CUmodule mod;
    CUfunction fn;
    CUresult r = cu.CtxSetCurrent(cu_ctx);  // (the context is current per thread: a task may launch too)
    if (!r) r = cu_module(src, &mod);
    if (!r) r = cu_function(mod, mname, &fn);
    pthread_mutex_unlock(&cu_lock);
    const char *fail = NULL;
    if (r) fail = cu_errstr(r);
    // The launch is one dimensional: g[0] g[1] g[2] blocks on axis 0, with the kernel deriving group_id and
    // grid_groups from the three logical extents passed after its own parameters (tern/gpuk_ptx.py). CUDA
    // takes only 65535 blocks on axes 1 and 2, and the embedding's w2h wants [1, 177147, 1] for the 3^11
    // vocabulary, so a grid mapped straight onto the axes cannot express it. Flattened, the limit is the
    // 2^31 - 1 of axis 0 on the product.
    else if (g[0] * g[1] * g[2] > 2147483647LL) {
        snprintf(msg, sizeof msg, "launch %s: %lld x %lld x %lld groups is more than CUDA's 2^31 - 1 blocks",
                 name, (long long)g[0], (long long)g[1], (long long)g[2]);
        rt_error(msg);
    }
    if (fail) {
        snprintf(msg, sizeof msg, "launch %s: the GPU command failed: %s", name, fail);
        rt_error(msg);
    }
    // one value per parameter, as the driver reads it: kernelParams[k] points at parameter k's bytes
    union { CUdeviceptr ptr; int64_t l; uint64_t L; int32_t i; uint32_t I; float f; } vals[67];
    void *params[67];   // 64 of the kernel's own, then the three grid extents
    // Buffers whose host bytes overlap (a tensor passed twice, views of one tensor) share one device allocation
    // over the union of their ranges, as they share memory on the host (and under Metal): owner[k] is the first
    // buffer of k's group, [lo, hi) the group's range (kept in its owner's slot).
    char *lo[64], *hi[64];
    int owner[64], grp_rw[64];
    for (int k = 0; k < np; k++) {
        owner[k] = -1;
        grp_rw[k] = 0;
        if (ps[k].kind != 'b') continue;
        const gk_tensor_t *t = (const gk_tensor_t *)argv[k];
        lo[k] = (char *)t->data;
        hi[k] = lo[k] + (size_t)t->size * gk_esize(t->dtype);
        owner[k] = k;
        grp_rw[k] = ps[k].code != 'c';   // written by the kernel, so its device copy has to come back
    }
    for (int changed = 1; changed;) {  // merge groups until no two overlap (np <= 64)
        changed = 0;
        for (int a = 0; a < np; a++)
            for (int b = a + 1; b < np; b++) {
                if (owner[a] != a || owner[b] != b || hi[a] == lo[a] || hi[b] == lo[b]) continue;
                if (lo[a] < hi[b] && lo[b] < hi[a]) {
                    lo[a] = lo[a] < lo[b] ? lo[a] : lo[b], hi[a] = hi[a] > hi[b] ? hi[a] : hi[b];
                    grp_rw[a] |= grp_rw[b];   // one written member makes the merged range written
                    for (int k = 0; k < np; k++)
                        if (owner[k] == b) owner[k] = a;
                    changed = 1;
                }
            }
    }
    CUdeviceptr dev[64];
    size_t dn[64];       // the device allocation's size, so it can go back to the pool
    char *base[64];      // the host address dev[k] holds, which is lo[k] unless a wider resident copy covers it
    int kept[64];        // this group's device copy is the batch's, so it is not freed or downloaded here
    int owned[64] = {0}; // dev[k] came from the pool (not the arena): it goes back there
    int nalloc = 0;
    // In a batch the buffers stay on the device between launches (res_*, above): this is where a step's ~900
    // launches stop paying an upload and a download of every tensor each. Held for the whole launch, because a
    // flush part way through would leave earlier parameters of this launch pointing at freed memory.
    int batched = 0;
    pthread_mutex_lock(&res_lock);
    batched = batch_depth > 0 && pthread_equal(batch_owner, pthread_self());
    if (!batched) pthread_mutex_unlock(&res_lock);
    for (int k = 0; k < np && !r; k++) {
        params[k] = &vals[k];
        kept[k] = 0;
        if (ps[k].kind == 'b') {
            if (owner[k] == k) {
                size_t n = (size_t)(hi[k] - lo[k]);
                int hit = -1;
                if (batched && n) {
                    hit = res_find(lo[k], hi[k]);
                    if (hit < 0) {
                        // a partial overlap would alias; and a cache past its cap is flushed before it grows
                        if (res_overlaps(lo[k], hi[k]) || res_bytes + n > res_cap) r = res_flush();
                    }
                }
                if (hit >= 0) {
                    dev[k] = res[hit].dev;
                    base[k] = res[hit].lo;
                    res[hit].dirty |= grp_rw[k];   // sticky: an earlier writer in this batch keeps it dirty
                    res[hit].hits++;
                    kept[k] = 1;
                    keep_add((const void *)(const gk_tensor_t *)argv[k]);             // this tensor must outlive the batch that caches its bytes
                } else if (!r) {
                    // The arena's own memory when the range is in the mirrored prefix of the heap, and
                    // then there is nothing to allocate or free: the device address is the host offset.
                    size_t aoff = 0;
                    int in_arena = batched && arena_has(lo[k], n, &aoff);
                    if (batched) arena_note(lo[k], n);
                    size_t an = n ? n : 1;
                    if (in_arena) dev[k] = arena_dev + (CUdeviceptr)aoff;
                    else {
                        if (!pool_get(an, &dev[k])) r = cu.MemAlloc(&dev[k], an);
                        if (r) break;
                        dn[k] = an;
                        owned[k] = 1;
                    }
                    nalloc = k + 1;
                    base[k] = lo[k];
                    if (n) {
                        r = copy_to_dev(dev[k], lo[k], n);
                        if (batched) res_up += n;
                    }
                    if (!r && batched && n) {
                        {
                            char tg[72];
                            const gk_tensor_t *tt = (const gk_tensor_t *)argv[k];
                            snprintf(tg, sizeof tg, "%s/%.*s d%d r%d [%lld,%lld,%lld]", name, ps[k].nlen, ps[k].name,
                                     (int)tt->dtype, (int)tt->rank, (long long)tt->shape[0],
                                     (long long)(tt->rank > 1 ? tt->shape[1] : 0),
                                     (long long)(tt->rank > 2 ? tt->shape[2] : 0));
                            res_add(lo[k], hi[k], dev[k], tg);
                            res[nres - 1].arena = in_arena;
                        }
                        res[nres - 1].dirty = grp_rw[k];
                        kept[k] = 1;
                        keep_add((const void *)(const gk_tensor_t *)argv[k]);
                    }
                }
            }
            int o = owner[k];
            kept[k] = kept[o];
            vals[k].ptr = dev[o] + (CUdeviceptr)((const char *)((const gk_tensor_t *)argv[k])->data - base[o]);
            continue;
        }
        switch (ps[k].code) {
            case 'f': {
                double d;
                memcpy(&d, &argv[k], 8);
                vals[k].f = (float)d;
                break;
            }
            case 'i': vals[k].i = (int32_t)argv[k]; break;
            case 'I': vals[k].I = (uint32_t)argv[k]; break;
            default: vals[k].l = argv[k]; break;  // l, L
        }
    }
    for (int a = 0; a < 3; a++) {   // the logical extents the kernel unpacks its group_id from
        vals[np + a].I = (uint32_t)g[a];
        params[np + a] = &vals[np + a];
    }
    double t0 = gpu_log ? now_us() : 0;
    if (!r) r = cu.LaunchKernel(fn, (unsigned)(g[0] * g[1] * g[2]), 1, 1, tx, ty, tz, 0, NULL, params, NULL);
    if (!r && !batched) r = cu.CtxSynchronize();   // in a batch the wait is the batch's, at gpu_batch_end
    double t1 = gpu_log ? now_us() : 0;
    for (int k = 0; k < np && !r && !batched; k++)   // a buffer the kernel never writes needs no copy back
        if (owner[k] == k && grp_rw[k] && hi[k] > lo[k]) r = cu.MemcpyDtoH(lo[k], dev[k], (size_t)(hi[k] - lo[k]));
    for (int k = 0; k < nalloc; k++)
        if (owner[k] == k && owned[k] && !kept[k]) pool_put(dev[k], dn[k]);
    if (batched) pthread_mutex_unlock(&res_lock);
    if (r) {
        snprintf(msg, sizeof msg, "launch %s: the GPU command failed: %s", name, cu_errstr(r));
        rt_error(msg);
    }
    for (int k = 0; k < np; k++)
        if (ps[k].kind == 'b' && grp_rw[k] && ((const gk_tensor_t *)argv[k])->buf)
            ((const gk_tensor_t *)argv[k])->buf[0]++;
    if (gpu_log)
        fprintf(stderr, "gpu: kernel %s, %lld x %lld x %lld groups of %u x %u x %u, GPU %.1f us\n", name,
                (long long)g[0], (long long)g[1], (long long)g[2], tx, ty, tz, t1 - t0);
}
