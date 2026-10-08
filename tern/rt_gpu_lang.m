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

void rt_gpu_par_for(const char *desc, int64_t *ctx, par_body fn, int64_t lo, int64_t hi, const char *msl) {
    rt_par_check_alias(desc, ctx);
    if (hi <= lo) return;
    uint64_t n = (uint64_t)hi - (uint64_t)lo;
    if (rt_par_mode() != 0 || n >= 0xFFFFFFFFULL || !gpu_init()) {
        rt_par_run_cpu(fn, ctx, lo, hi);
        return;
    }
    uint32_t failed;
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = pipeline_for(msl);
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
                size_t words = 2 * ((x->len + 127) / 128 ? (x->len + 127) / 128 : 1);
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
        NSUInteger tg = pipe.maxTotalThreadsPerThreadgroup < 256 ? pipe.maxTotalThreadsPerThreadgroup : 256;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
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
            fprintf(stderr, "gpu: %llu threads, %d buffers, %d copied\n", (unsigned long long)n, nbufs, copies);
        }
    }
    if (failed != 0xFFFFFFFFu) {
        fn(ctx, lo + (int64_t)failed);  // reports the error and exits
        rt_error("gpu parallel for: an iteration failed on the GPU but not on the CPU (compiler bug)");
    }
}
