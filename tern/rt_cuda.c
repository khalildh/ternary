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
typedef struct CUevent_st *CUevent;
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
    CUresult (*EventCreate)(CUevent *, unsigned);
    CUresult (*EventRecord)(CUevent, CUstream);
    CUresult (*EventSynchronize)(CUevent);
    CUresult (*EventElapsedTime)(float *, CUevent, CUevent);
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
    OPT(EventCreate, "cuEventCreate", "cuEventCreate")
    OPT(EventRecord, "cuEventRecord", "cuEventRecord")
    OPT(EventSynchronize, "cuEventSynchronize", "cuEventSynchronize")
    OPT(EventElapsedTime, "cuEventElapsedTime", "cuEventElapsedTime")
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

// (WebAssembly: the batches, the read barrier and the launches are tern/rt_wasm.c's, on WebGPU)
#if !defined(__wasm__)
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
static size_t up_total, down_total;   // bytes actually crossing the bus, for TERN_GPU_LOG accounting

static CUresult copy_to_dev(CUdeviceptr d, const void *p, size_t n) {
    up_total += n;
    if (cu.MemcpyHtoDAsync) return cu.MemcpyHtoDAsync(d, p, n, NULL);
    return cu.MemcpyHtoD(d, p, n);
}

static CUresult copy_to_host(void *p, CUdeviceptr d, size_t n) {
    down_total += n;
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

typedef struct { char *lo, *hi; CUdeviceptr dev; size_t n; int dirty; unsigned used; const void *t; } resident_t;

void rt_gc_extra_roots(const void *lo, const void *hi);  // tern/rt_gc.c (rt_gpu_batch.m's on Metal)

static pthread_mutex_t res_lock = PTHREAD_MUTEX_INITIALIZER;
static resident_t *res;
static int nres, capres, batch_depth;
static unsigned batch_seq;   // which batch an entry was last used by (eviction, below)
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

// TERN_GPU_RESIDENT=1 (default off): keep a batch's device copies across gpu_batch_end, so the next batch
// finds them with res_find and pays neither the download at the end of this step nor the upload at the start
// of the next. Measured here those two are ~1.4 GB a step against ~17.7 ms of kernel time, and the embedding
// with its trit-update state is 78% of the bytes -- downloaded only to be uploaded again unchanged.
//
// Reads stay correct: a host read of a range a resident buffer holds goes through rt_batch_writes below,
// which tern/rt_tensor.c calls and tern/rt_nogpu.c used to stub to 0, and the caller syncs first.
//
// A host WRITE to such a range is NOT guarded -- nothing reports one, so the device copy would stay stale
// and win at the next launch. A program must not write a resident tensor on the host between batches: the
// promise LANGUAGE.md 19 already asks for inside a batch, held for longer. tests/test_hybrid_int.py's CUDA
// arm audits it by comparing every parameter array and accumulator, which is the only thing that can see a
// stale buffer -- the loss is computed from values that did cross the bus and stays right either way.
static int resident_mode(void) {
    static int m = -1;
    if (m < 0) {
        const char *s = getenv("TERN_GPU_RESIDENT");
        m = s && !strcmp(s, "1");
    }
    return m;
}

// Download every dirty buffer and free them all. One CtxSynchronize covers the region's launches.
//
// keep: leave the device copies in place and skip their downloads (resident_mode, above). The synchronise
// still happens -- the launches must finish before the host runs on -- so this changes what crosses the bus,
// never when the kernels are done.
static CUresult res_flush_mode(int keep) {
    CUresult r = 0;
    double t0 = gpu_log ? now_us() : 0;
    size_t down = 0;
    int n = nres;
    // Queue every download on the default stream, behind the batch's launches, before waiting on any of
    // them: ~190 copies of ~1.4 MB, so blocking on each in turn cost far more than the bytes do.
    for (int i = 0; i < nres && !r && !keep; i++)
        if (res[i].dirty && res[i].hi > res[i].lo) {
            r = copy_to_host(res[i].lo, res[i].dev, (size_t)(res[i].hi - res[i].lo));
            down += (size_t)(res[i].hi - res[i].lo);
        }
    double t1 = gpu_log ? now_us() : 0;
    if (nres && !r) r = cu.CtxSynchronize();   // the kernels and the downloads both land here
    double t2 = gpu_log ? now_us() : 0;
    if (!keep)
        for (int i = 0; i < nres; i++) pool_put(res[i].dev, res[i].n);
    if (gpu_log && n)
        fprintf(stderr, "gpu: batch %s, %d buffers, %.1f MB resident, queue %.1f ms, %.1f MB back in %.1f ms (%.1f GB/s); cumulative up %.1f MB, down %.1f MB\n",
                keep ? "kept" : "flush", n, res_bytes / 1048576.0, (t1 - t0) / 1000.0, down / 1048576.0, (t2 - t1) / 1000.0,
                down / 1073.741824 / ((t2 - t1) > 0 ? (t2 - t1) : 1), up_total / 1048576.0, down_total / 1048576.0);
    if (keep) {
        // Entries this batch used stay for the next one; the rest go back to the pool. Without this the set
        // only grows -- a step allocates buffers at fresh addresses (the collector), so res gained ~4 entries
        // a step and nothing ever removed them. A dirty one is still downloaded on the way out: it holds
        // results the host has not seen.
        int ev = 0;
        for (int i = 0; i < nres; i++) {
            if (res[i].used == batch_seq) continue;
            if (res[i].dirty && res[i].hi > res[i].lo && !r) {
                r = copy_to_host(res[i].lo, res[i].dev, (size_t)(res[i].hi - res[i].lo));
                ev++;
            }
            pool_put(res[i].dev, res[i].n);
            res_bytes -= res[i].n;
            res[i] = res[--nres];
            i--;
        }
        // only if something was actually queued: with TERN_DEVICE=cpu the driver is never loaded and
        // cu.CtxSynchronize is a null pointer, so calling it unconditionally segfaulted the CPU path
        if (!r && ev) r = cu.CtxSynchronize();   // the evictions' downloads
        // Rebuild the GC roots from the entries that survived. Without this nkeep only grew: a step's
        // tensors are fresh allocations, so every batch added new pointers that keep_add then had to
        // scan past, making it quadratic in steps and pinning every tensor the run ever touched. It
        // cost ~4.8 GB RSS and 71k -> 15k tok/s over 11k steps, which no short test could show.
        nkeep = 0;
        for (int i = 0; i < nres; i++)
            if (res[i].t) keep_add(res[i].t);
        if (!nkeep) rt_gc_extra_roots(NULL, NULL);
        batch_seq++;
        return r;
    }
    nres = 0;
    res_bytes = 0;
    nkeep = 0;
    rt_gc_extra_roots(NULL, NULL);
    return r;
}

static CUresult res_flush(void) { return res_flush_mode(resident_mode()); }

// ---- the read barrier: host reads of bytes a resident buffer holds (tern/rt_tensor.c calls both)
//
// Without TERN_GPU_RESIDENT nothing survives gpu_batch_end, so tern/rt_nogpu.c answering 0 was correct and
// these cost nothing. With it, they are what keeps a host read honest: rt_tensor.c asks whether the device
// has writes pending over the bytes it is about to read, and syncs first if so. This is the read half only;
// a host WRITE is still unguarded (resident_mode, above).
int rt_batch_writes(const void *lo, const void *hi) {
    if (!resident_mode()) return 0;
    int found = 0;
    pthread_mutex_lock(&res_lock);
    for (int i = 0; i < nres; i++)
        if (res[i].dirty && (const char *)lo < res[i].hi && res[i].lo < (const char *)hi) {
            found = 1;
            break;
        }
    pthread_mutex_unlock(&res_lock);
    return found;
}

// Bring the host bytes of every resident buffer up to date, keeping the device copies where they are: a
// step that reads nothing pays nothing, and one that reads (an evaluation, a checkpoint) pays one download
// of what the kernels wrote. Clearing dirty is what stops a second read paying again.
// Bring host bytes up to date, keeping the device copies where they are. [lo, hi) limits it to the buffers
// that overlap the bytes being read; NULL / NULL means every dirty one (the ptrit case, tern/rt_tensor.c).
//
// The limit is the whole point. The trainer reads only statistics between batches -- per-row gradient sums
// and a flip count, folded in by trit_update step_end (examples/hybrid_int_model.tern gpu_update) -- which
// are kilobytes, while the resident set is the model. Syncing everything for them moved the same bytes the
// flush used to move, and residency saved nothing at all.
static void res_sync_range(const char *lo, const char *hi) {
    if (!resident_mode()) return;
    pthread_mutex_lock(&res_lock);
    CUresult r = 0;
    size_t down = 0;
    int n = 0;
    for (int i = 0; i < nres && !r; i++) {
        if (!res[i].dirty || res[i].hi <= res[i].lo) continue;
        if (lo && hi && !(lo < res[i].hi && res[i].lo < hi)) continue;
        r = copy_to_host(res[i].lo, res[i].dev, (size_t)(res[i].hi - res[i].lo));
        down += (size_t)(res[i].hi - res[i].lo);
        res[i].dirty = 0;   // host and device agree again, so a second read pays nothing
        n++;
    }
    if (!r && n) r = cu.CtxSynchronize();
    pthread_mutex_unlock(&res_lock);
    if (gpu_log && n)
        fprintf(stderr, "gpu: read barrier, %d of %d buffers, %.1f MB back\n", n, nres, down / 1048576.0);
    if (r) {
        char msg[256];
        snprintf(msg, sizeof msg, "gpu read barrier: the GPU command failed: %s", cu_errstr(r));
        rt_error(msg);
    }
}

void rt_batch_sync(void) { res_sync_range(NULL, NULL); }

// Ordering without data: the caller is about to read something the GPU does not hold -- a host counter,
// a value the kernels only order against -- and needs the queued launches finished, not the buffers back.
// rt_batch_sync would download the whole resident set for it, which for rt_isat_count (a host global, read
// once a step by the trainer) was the single unbounded sync that made residency cost what it saved.
// The host is about to write [lo, hi) (tern/rt_tensor.c ready_w). Its device copy becomes stale the
// moment it does, and a resident buffer is reused by the next launch WITHOUT an upload -- so the copy
// has to go, and the launch will allocate and upload afresh. The caller has already brought the bytes
// back (rt_batch_sync_range), so nothing is downloaded here; dropping them is all that is owed.
//
// This is the write half of the barrier. Without it residency is wrong rather than slow: the kernel
// would read what the host overwrote, and the loss would stay plausible while the model quietly went
// wrong -- the failure tests/test_hybrid_int.py's CUDA arm exists to catch.
void rt_batch_invalidate(const void *lo, const void *hi) {
    if (!resident_mode()) return;
    pthread_mutex_lock(&res_lock);
    for (int i = 0; i < nres; i++) {
        if (lo && hi && !((const char *)lo < res[i].hi && res[i].lo < (const char *)hi)) continue;
        pool_put(res[i].dev, res[i].n);
        res_bytes -= res[i].n;
        res[i] = res[--nres];
        i--;
    }
    pthread_mutex_unlock(&res_lock);
}

void rt_batch_wait(void) {
    if (!resident_mode()) return;
    pthread_mutex_lock(&res_lock);
    CUresult r = nres ? cu.CtxSynchronize() : 0;
    pthread_mutex_unlock(&res_lock);
    if (r) {
        char msg[256];
        snprintf(msg, sizeof msg, "gpu wait: the GPU command failed: %s", cu_errstr(r));
        rt_error(msg);
    }
}

void rt_batch_sync_range(const void *lo, const void *hi) { res_sync_range((const char *)lo, (const char *)hi); }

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

static void res_add(char *lo, char *hi, CUdeviceptr dev) {
    if (nres == capres) {
        capres = capres ? 2 * capres : 32;
        res = realloc(res, (size_t)capres * sizeof *res);
    }
    res[nres++] = (resident_t){lo, hi, dev, (size_t)(hi - lo), 0, batch_seq, NULL};
    res_bytes += (size_t)(hi - lo);
}

int64_t rt_gpu_batch_begin(void) {
    extern int rt_metal_device_mode(void);  // tern/rt_nogpu.c: validates TERN_DEVICE, as its own begin did
    rt_metal_device_mode();
    if (!res_cap) {
        const char *s = getenv("TERN_GPU_CACHE_MB");
        long mb = s && *s ? strtol(s, NULL, 10) : 3072;
        res_cap = (size_t)(mb > 0 ? mb : 3072) << 20;
    }
    pthread_mutex_lock(&res_lock);
    if (batch_depth++ == 0) batch_owner = pthread_self();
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

// ---- TERN_GPU_BATCH_PROF: GPU time per gpu kernel, printed at exit (tern/rt_gpu_batch.m's, for Metal)
//
// 1: per kernel; 2: per kernel and grid, as NAME[gxxgyxgz]; 3: also the tern source lines of the three
// innermost call sites, as NAME[...]@1093<1247<1296 -- the same keys as the Metal profile, so the two
// machines' tables can be read side by side. A pair of CUDA events brackets the launch, so the figure is the
// kernel's own GPU time, not the host's enqueue time (which is all TERN_GPU_LOG measures inside a batch,
// where nothing waits). Reading the pair makes the host wait for the kernel, which serializes a batch: the
// per-kernel times are honest but their sum exceeds the wall clock of an unprofiled run, exactly as Metal's
// PROF=1 (one op per command buffer) does. Bytes are the host ranges of the launch's distinct buffers, so
// GB/s is the traffic only if the kernel reads and writes each once: a scale, not a hardware figure.
int rt_pos_line(const void *pc);  // tern/rt.c

typedef struct { char name[224]; double us, bytes; int64_t n; } prof_t;
static int prof_mode = -1;
static CUevent prof_e0, prof_e1;
static pthread_mutex_t prof_lock = PTHREAD_MUTEX_INITIALIZER;
static prof_t prof[256];
static int nprof;

static void prof_dump(void) {
    double tot = 0;
    for (int i = 0; i < nprof && i < 256; i++) tot += prof[i].us;
    int n = nprof < 256 ? nprof : 256;
    for (int i = 0; i < n; i++)            // most expensive first: the order a profile is read in
        for (int j = i + 1; j < n; j++)
            if (prof[j].us > prof[i].us) {
                prof_t t = prof[i];
                prof[i] = prof[j], prof[j] = t;
            }
    fprintf(stderr, "\n---- TERN_GPU_BATCH_PROF=%d: %d gpu kernels, %.1f ms of GPU time ----\n", prof_mode, n,
            tot / 1e3);
    fprintf(stderr, "%-44s %9s %12s %7s %9s %9s\n", "kernel", "launches", "GPU us", "share", "GB", "GB/s");
    for (int i = 0; i < n; i++) {
        double gb = prof[i].bytes / 1073741824.0;
        fprintf(stderr, "%-44s %9lld %12.1f %6.1f%% %9.3f %9.1f\n", prof[i].name, (long long)prof[i].n, prof[i].us,
                tot > 0 ? 100 * prof[i].us / tot : 0, gb, prof[i].us > 0 ? gb / (prof[i].us / 1e6) : 0);
    }
    fprintf(stderr, "---- the sum exceeds an unprofiled run's wall clock: every launch is waited for ----\n");
}

static void prof_add(const char *name, double us, double bytes) {
    pthread_mutex_lock(&prof_lock);
    for (int i = 0; i < nprof && i < 256; i++)
        if (!strcmp(prof[i].name, name)) {
            prof[i].us += us, prof[i].bytes += bytes, prof[i].n++;
            pthread_mutex_unlock(&prof_lock);
            return;
        }
    if (nprof < 256) {
        snprintf(prof[nprof].name, sizeof prof[nprof].name, "%s", name);
        prof[nprof].us = us, prof[nprof].bytes = bytes, prof[nprof].n = 1, nprof++;
    } else if (nprof++ == 256) {
        fprintf(stderr, "TERN_GPU_BATCH_PROF: more than 256 distinct keys; %s and later ones are dropped\n", name);
    }
    pthread_mutex_unlock(&prof_lock);
}

// the mode, 0 when off; the first call creates the event pair (the CUDA context is current by then)
static int prof_on(void) {
    pthread_mutex_lock(&prof_lock);
    if (prof_mode < 0) {
        const char *e = getenv("TERN_GPU_BATCH_PROF");
        prof_mode = e && *e >= '1' && *e <= '3' && !e[1] ? *e - '0' : 0;
        if (prof_mode && !(cu.EventCreate && cu.EventRecord && cu.EventSynchronize && cu.EventElapsedTime)) {
            fprintf(stderr, "TERN_GPU_BATCH_PROF: this CUDA driver has no event API; not profiling\n");
            prof_mode = 0;
        }
        if (prof_mode && (cu.EventCreate(&prof_e0, 0) || cu.EventCreate(&prof_e1, 0))) {
            fprintf(stderr, "TERN_GPU_BATCH_PROF: could not create the CUDA events; not profiling\n");
            prof_mode = 0;
        }
        if (prof_mode) atexit(prof_dump);
    }
    int m = prof_mode;
    pthread_mutex_unlock(&prof_lock);
    return m;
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
                    res[hit].used = batch_seq;   // still in use: it survives this batch's eviction
                    res[hit].t = (const void *)(const gk_tensor_t *)argv[k];
                    res[hit].dirty |= grp_rw[k];   // sticky: an earlier writer in this batch keeps it dirty
                    kept[k] = 1;
                    keep_add((const void *)(const gk_tensor_t *)argv[k]);             // this tensor must outlive the batch that caches its bytes
                } else if (!r) {
                    size_t an = n ? n : 1;
                    if (!pool_get(an, &dev[k])) r = cu.MemAlloc(&dev[k], an);
                    if (r) break;
                    dn[k] = an;
                    nalloc = k + 1;
                    base[k] = lo[k];
                    if (n) {
                        r = copy_to_dev(dev[k], lo[k], n);
                    }
                    if (!r && batched && n) {
                        res_add(lo[k], hi[k], dev[k]);
                        res[nres - 1].dirty = grp_rw[k];
                        res[nres - 1].t = (const void *)(const gk_tensor_t *)argv[k];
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
    int pm = r ? 0 : prof_on();
    if (pm) r = cu.EventRecord(prof_e0, NULL);
    if (!r) r = cu.LaunchKernel(fn, (unsigned)(g[0] * g[1] * g[2]), 1, 1, tx, ty, tz, 0, NULL, params, NULL);
    if (!r && pm) {
        float ms = 0;
        if (!(r = cu.EventRecord(prof_e1, NULL)) && !(r = cu.EventSynchronize(prof_e1))
                && !cu.EventElapsedTime(&ms, prof_e0, prof_e1)) {
            double bytes = 0;
            for (int k = 0; k < np; k++)     // the distinct buffers' host ranges: one entry per overlap group
                if (ps[k].kind == 'b' && owner[k] == k && hi[k] > lo[k]) bytes += (double)(hi[k] - lo[k]);
            char pn[256];
            int o = snprintf(pn, sizeof pn, "%s", name);
            if (pm >= 2)
                o += snprintf(pn + o, sizeof pn - o, "[%lldx%lldx%lld]", (long long)g[0], (long long)g[1],
                              (long long)g[2]);
            if (pm == 3) {                   // the innermost tern call sites (rt_gpu_lang.m's walk)
                void **fp = __builtin_frame_address(0);
                int got = 0;
                for (int d = 0; fp && d < 64 && got < 3; d++) {
                    int line = rt_pos_line(fp[1]);
                    if (line >= 0 && o < (int)sizeof pn - 1)
                        o += snprintf(pn + o, sizeof pn - o, "%s%d", got ? "<" : "@", line), got++;
                    void **next = fp[0];
                    if (next <= fp || ((uintptr_t)next & 7)) break;   // the chain only goes up the stack
                    fp = next;
                }
            }
            prof_add(pn, ms * 1e3, bytes);
        }
    }
    if (!r && !batched) r = cu.CtxSynchronize();   // in a batch the wait is the batch's, at gpu_batch_end
    double t1 = gpu_log ? now_us() : 0;
    for (int k = 0; k < np && !r && !batched; k++)   // a buffer the kernel never writes needs no copy back
        if (owner[k] == k && grp_rw[k] && hi[k] > lo[k]) {
            down_total += (size_t)(hi[k] - lo[k]);
            r = cu.MemcpyDtoH(lo[k], dev[k], (size_t)(hi[k] - lo[k]));
        }
    for (int k = 0; k < nalloc; k++)
        if (owner[k] == k && !kept[k]) pool_put(dev[k], dn[k]);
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
#endif
