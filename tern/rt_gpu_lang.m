// `gpu parallel for` on the Apple GPU (Metal), for compiled tern programs.
//
// The compiler translates an eligible loop body to a Metal Shading Language kernel
// (tern/msl.py) and calls rt_gpu_par_for with its source, the context snapshot and the
// outlined CPU body. Here:
//
// - Lazy init: the Metal device and queue are created at the first GPU loop. No device
//   (or TERN_PARALLEL=cpu / seq) means the loop runs on the CPU path (tern/rt_par.c).
// - Kernels are compiled from source at first use and cached per process by a 64-bit
//   FNV-1a hash of the source (the first GPU loop pays the Metal compile, ~tens of ms).
// - Arrays are passed without copying when possible: unified memory lets the GPU read the
//   pages that hold a tern array, so the page-aligned range around its data is wrapped with
//   newBufferWithBytesNoCopy (the GC heap is mmap'd in 16 KB pages, the VM page size), and
//   the kernel gets the data's offset. If Metal refuses (or TERN_GPU_COPY=1), the data is
//   copied into a shared buffer and written arrays are copied back after the dispatch.
// - n threads are dispatched (non-uniform threadgroups), then the CPU waits.
// - Errors: each failing thread records its iteration with atomic_min and commits nothing
//   (writes are buffered per thread). Afterwards the lowest failing iteration is re-run on the
//   CPU with the outlined body, which stops the program with the exact error message the
//   sequential semantics give.
//
// - Reductions (rt_gpu_par_reduce): one partial per threadgroup of REDUCE_TG threads, folded on
//   the host with rt_par_combine (see tern/msl.py). Inside a running parallel body (rt_par_nested)
//   GPU loops and reductions run on the calling thread instead.
//
// The other Metal runtime (tern/rt_metal.m, builtins) duplicates the small device setup;
// the two are meant to be unified later.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { int64_t len; int64_t *v; } ints_t;            // must match rt.c
typedef struct { int64_t len, cap; int64_t *items; } list_t;   // must match rt.c
typedef struct { int64_t len; uint64_t *p, *n; } tvec_t;       // must match rt_tvec.c
typedef void (*par_body)(int64_t *ctx, int64_t i);

void rt_error(const char *msg);
void rt_par_check_alias(const char *desc, const int64_t *ctx);
void rt_par_run_cpu(par_body fn, int64_t *ctx, int64_t lo, int64_t hi);
int rt_par_mode(void);
int rt_par_nested(void);
typedef int64_t (*par_value)(int64_t *ctx, int64_t i);
int64_t rt_par_combine(int64_t op, int64_t a, int64_t b);
int64_t rt_par_reduce_empty(int64_t op, int64_t lo, int64_t hi);
int64_t rt_par_reduce_cpu(par_value fn, int64_t *ctx, int64_t lo, int64_t hi, int64_t op);

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *pipelines;
static int gpu_state;  // 0 not tried, 1 ready, -1 unavailable
static int gpu_log;    // TERN_GPU_LOG=1: one line per GPU loop on stderr

static int gpu_init(void) {
    if (gpu_state == 0) {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            queue = device ? [device newCommandQueue] : nil;
            pipelines = [NSMutableDictionary new];
            gpu_state = queue ? 1 : -1;
            gpu_log = getenv("TERN_GPU_LOG") && !strcmp(getenv("TERN_GPU_LOG"), "1");
            if (gpu_log) fprintf(stderr, "gpu: %s\n", queue ? device.name.UTF8String : "no Metal device, using the CPU");
        }
    }
    return gpu_state > 0;
}

int64_t rt_gpu_available(void) { return gpu_init(); }

static uint64_t fnv1a(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
    return h;
}

static id<MTLComputePipelineState> pipeline_for(const char *msl) {
    NSNumber *key = @(fnv1a(msl));
    id<MTLComputePipelineState> p = pipelines[key];
    if (p) return p;
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [device newLibraryWithSource:@(msl) options:opts error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"tern_par"] : nil;
    p = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) {
        fprintf(stderr, "%s\n", msl);
        char buf[1024];
        snprintf(buf, sizeof buf, "gpu parallel for: Metal could not compile the kernel: %s",
                 err ? err.localizedDescription.UTF8String : "unknown error");
        rt_error(buf);
    }
    pipelines[key] = p;
    return p;
}

typedef struct { id<MTLBuffer> buf; NSUInteger offset; void *host; size_t bytes; int copied; } wrapped;

static wrapped wrap(void *ptr, size_t bytes) {
    static int force_copy = -1;
    if (force_copy < 0) force_copy = getenv("TERN_GPU_COPY") && !strcmp(getenv("TERN_GPU_COPY"), "1");
    wrapped w = {nil, 0, ptr, bytes, 0};
    if (bytes == 0 || ptr == NULL) {
        w.buf = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        return w;
    }
    if (!force_copy) {
        uintptr_t page = (uintptr_t)getpagesize();
        uintptr_t base = (uintptr_t)ptr & ~(page - 1);
        uintptr_t end = ((uintptr_t)ptr + bytes + page - 1) & ~(page - 1);
        w.buf = [device newBufferWithBytesNoCopy:(void *)base length:end - base
                                         options:MTLResourceStorageModeShared deallocator:nil];
        w.offset = (uintptr_t)ptr - base;
    }
    if (!w.buf) {
        w.buf = [device newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
        w.offset = 0;
        w.copied = 1;
    }
    return w;
}


// Run the kernel for n iterations starting at lo. part: for a reduction, a buffer for one partial
// result per threadgroup of tg threads (dispatched as whole threadgroups); nil for a loop.
// Returns the lowest failing iteration (relative to lo), or 0xFFFFFFFF.
static uint32_t run_kernel(const char *desc, int64_t *ctx, int64_t lo, uint64_t n, id<MTLComputePipelineState> pipe,
                           id<MTLBuffer> part, NSUInteger tg) {
    uint32_t failed;
    // slots from desc: "<kind><access>:<name>;..."
    int nslots = 0;
    char kinds[256], access[256];
    for (const char *p = desc; *p && nslots < 256;) {
        kinds[nslots] = p[0];
        access[nslots++] = p[1];
        p = strchr(p, ';');
        if (!p) break;
        p++;
    }
    int64_t *u = calloc(2 + nslots, sizeof(int64_t));
    u[0] = lo;
    u[1] = (int64_t)n;
    wrapped bufs[512];
    int nbufs = 0, written[512];
    for (int k = 0; k < nslots; k++) {
        switch (kinds[k]) {
        case 'I': {
            ints_t *x = (ints_t *)ctx[k];
            u[2 + k] = x->len;
            written[nbufs] = access[k] == 'w';
            bufs[nbufs++] = wrap(x->v, x->len * sizeof(int64_t));
            break;
        }
        case 'L': {
            list_t *x = (list_t *)ctx[k];
            u[2 + k] = x->len;
            written[nbufs] = access[k] == 'w';
            bufs[nbufs++] = wrap(x->items, x->len * sizeof(int64_t));
            break;
        }
        case 'T': {
            tvec_t *x = (tvec_t *)ctx[k];
            u[2 + k] = x->len;
            size_t words = (x->len + 63) / 64 ? (x->len + 63) / 64 : 1;  // per plane (rt_tvec.c words())
            written[nbufs] = 0;
            bufs[nbufs++] = wrap(x->p, words * sizeof(uint64_t));
            written[nbufs] = 0;
            bufs[nbufs++] = wrap(x->n, words * sizeof(uint64_t));
            break;
        }
        case 's':
            u[2 + k] = ctx[k];
            break;
        default:
            rt_error("gpu parallel for: unsupported variable kind (compiler bug)");
        }
    }
    id<MTLBuffer> ubuf = [device newBufferWithBytes:u length:(2 + nslots) * sizeof(int64_t)
                                            options:MTLResourceStorageModeShared];
    free(u);
    id<MTLBuffer> ebuf = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    *(uint32_t *)ebuf.contents = 0xFFFFFFFFu;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:ubuf offset:0 atIndex:0];
    [enc setBuffer:ebuf offset:0 atIndex:1];
    for (int b = 0; b < nbufs; b++) [enc setBuffer:bufs[b].buf offset:bufs[b].offset atIndex:2 + b];
    if (part) {
        [enc setBuffer:part offset:0 atIndex:2 + nbufs];
        [enc dispatchThreadgroups:MTLSizeMake((n + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        NSUInteger t = pipe.maxTotalThreadsPerThreadgroup < 256 ? pipe.maxTotalThreadsPerThreadgroup : 256;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(t, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        char buf[512];
        snprintf(buf, sizeof buf, "gpu parallel for: the GPU command failed: %s",
                 cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
        rt_error(buf);
    }
    for (int b = 0; b < nbufs; b++)
        if (bufs[b].copied && written[b]) memcpy(bufs[b].host, bufs[b].buf.contents, bufs[b].bytes);
    failed = *(uint32_t *)ebuf.contents;
    if (gpu_log) {
        int copies = 0;
        for (int b = 0; b < nbufs; b++) copies += bufs[b].copied;
        fprintf(stderr, "gpu: %llu threads, %d buffers, %d copied%s\n", (unsigned long long)n, nbufs, copies,
                part ? ", reduction" : "");
    }
    return failed;
}

void rt_gpu_par_for(const char *desc, int64_t *ctx, par_body fn, int64_t lo, int64_t hi, const char *msl) {
    rt_par_check_alias(desc, ctx);
    if (hi <= lo) return;
    uint64_t n = (uint64_t)hi - (uint64_t)lo;
    if (rt_par_mode() != 0 || rt_par_nested() || n >= 0xFFFFFFFFULL || !gpu_init()) {
        rt_par_run_cpu(fn, ctx, lo, hi);
        return;
    }
    uint32_t failed;
    @autoreleasepool {
        failed = run_kernel(desc, ctx, lo, n, pipeline_for(msl), nil, 0);
    }
    if (failed != 0xFFFFFFFFu) {
        fn(ctx, lo + (int64_t)failed);  // reports the error and exits
        rt_error("gpu parallel for: an iteration failed on the GPU but not on the CPU (compiler bug)");
    }
}

// A reduction: each threadgroup of REDUCE_TG threads (a power of two, = msl.REDUCE_TG) combines
// its values in a tree in threadgroup memory and writes one partial; the host combines the
// partials in order with rt_par_combine. Ints wrap exactly (t_add), so the grouping does not
// change the result.
#define REDUCE_TG 256

int64_t rt_gpu_par_reduce(const char *desc, int64_t *ctx, par_value fn, int64_t lo, int64_t hi, int64_t op,
                          const char *msl) {
    rt_par_check_alias(desc, ctx);
    if (hi <= lo) return rt_par_reduce_empty(op, lo, hi);
    uint64_t n = (uint64_t)hi - (uint64_t)lo;
    if (rt_par_mode() != 0 || rt_par_nested() || n >= 0xFFFFFFFFULL || !gpu_init())
        return rt_par_reduce_cpu(fn, ctx, lo, hi, op);
    uint32_t failed;
    int64_t acc = 0;
    int cpu = 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = pipeline_for(msl);
        if (pipe.maxTotalThreadsPerThreadgroup < REDUCE_TG) {
            cpu = 1;
            failed = 0xFFFFFFFFu;
        } else {
            uint64_t groups = (n + REDUCE_TG - 1) / REDUCE_TG;
            id<MTLBuffer> part = [device newBufferWithLength:groups * sizeof(int64_t)
                                                     options:MTLResourceStorageModeShared];
            failed = run_kernel(desc, ctx, lo, n, pipe, part, REDUCE_TG);
            if (failed == 0xFFFFFFFFu) {
                const int64_t *p = part.contents;
                acc = p[0];
                for (uint64_t g = 1; g < groups; g++) acc = rt_par_combine(op, acc, p[g]);
            }
        }
    }
    if (cpu) return rt_par_reduce_cpu(fn, ctx, lo, hi, op);
    if (failed != 0xFFFFFFFFu) {
        fn(ctx, lo + (int64_t)failed);  // reports the error and exits
        rt_error("gpu parallel reduction: an iteration failed on the GPU but not on the CPU (compiler bug)");
    }
    return acc;
}
