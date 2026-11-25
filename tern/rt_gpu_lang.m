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
void *rt_metal_heap_view(const void *p, size_t n, size_t *off);  // tern/rt_metal.m
void rt_metal_wait(id<MTLCommandBuffer> cb);

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *pipelines;
static int gpu_state;  // 0 not tried, 1 ready, -1 unavailable
static int gpu_log;    // TERN_GPU_LOG=1: one line per GPU loop on stderr
static long gpu_log_left = -1;  // optional count of named kernel dispatch lines

static int log_kernel_dispatch(void) {
    if (!gpu_log || gpu_log_left == 0) return 0;
    if (gpu_log_left > 0) gpu_log_left--;
    return 1;
}

int rt_no_gpu(void);  // tern/rt_metal.m: TERN_NO_GPU=1

static int gpu_init(void) {
    if (gpu_state == 0) {
        @autoreleasepool {
            device = rt_no_gpu() ? nil : MTLCreateSystemDefaultDevice();
            queue = device ? [device newCommandQueue] : nil;
            pipelines = [NSMutableDictionary new];
            gpu_state = queue ? 1 : -1;
            gpu_log = getenv("TERN_GPU_LOG") && !strcmp(getenv("TERN_GPU_LOG"), "1");
            const char *limit = getenv("TERN_GPU_LOG_LIMIT");
            if (limit && *limit) {
                char *end = NULL;
                long count = strtol(limit, &end, 10);
                if (!*end && count >= 0) gpu_log_left = count;
            }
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
    if (!force_copy) {  // a persistent window of the collector's heap (tern/rt_metal.m)
        size_t off = 0;
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)rt_metal_heap_view(ptr, bytes, &off);
        if (hb && hb.device == device) {
            w.buf = hb, w.offset = off;
            return w;
        }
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
    rt_metal_wait(cb);
    if (cb.status != MTLCommandBufferStatusCompleted) {
        char buf[512];
        snprintf(buf, sizeof buf, "gpu parallel for: the GPU command failed: %s",
                 cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
        rt_error(buf);
    }
    for (int b = 0; b < nbufs; b++)
        if (bufs[b].copied && written[b]) memcpy(bufs[b].host, bufs[b].buf.contents, bufs[b].bytes);
    failed = *(uint32_t *)ebuf.contents;
    if (gpu_log && gpu_log_left < 0) {
        int copies = 0;
        for (int b = 0; b < nbufs; b++) copies += bufs[b].copied;
        fprintf(stderr, "gpu: %llu threads, %d buffers, %d copied%s\n", (unsigned long long)n, nbufs, copies,
                part ? ", reduction" : "");
    }
    return failed;
}

void rt_batch_sync(void);  // tern/rt_gpu_batch.m: a GPU batch's queued work first
int rt_batch_on(void);
int rt_batch_op(uint32_t b0, const char *m0, uint32_t b1, const char *m1, uint32_t b2, const char *m2, uint32_t b3,
                const char *m3);
id<MTLComputeCommandEncoder> rt_batch_encoder(void);
void rt_batch_keep(const void *p);
void rt_batch_out_n(const void *p, int bits, int64_t bytes);
id<MTLBuffer> rt_metal_view(const void *p, size_t n, NSUInteger *off);  // tern/rt_metal.m
id<MTLBuffer> rt_metal_view_named(const void *p, size_t n, NSUInteger *off, const char *kernel,
                                const char *argument, int argument_length, int rank, const int64_t *shape);

void rt_gpu_par_for(const char *desc, int64_t *ctx, par_body fn, int64_t lo, int64_t hi, const char *msl) {
    rt_batch_sync();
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

// ---- `gpu kernel`: launch(k, groups, args...) (tern/gpuk.py; MSL from tern/gpuk_msl.py)
//
// msl: every gpu kernel / fn of the program; mname: the kernel's Metal name; sig describes it:
// "<name>;tx,ty,tz" (its tern name and threadgroup size), then per parameter ";b:<name>" (a buffer: a tensor, bound in place)
// or ";s<c>:<name>" (a scalar, c: l int64, L uint64, i int32, I uint32, f float32). argv: per parameter
// the tensor pointer or the value (an int, or a float's double bits). groups: an int, or a list of
// 1 to 3 ints when groups_list. Each run of consecutive scalars is one struct of C layout bound at the
// run's index, as tern/gpuk_msl.py declares it. The launch waits for the GPU (the tensors are then
// written); the interpreter (tern/gpuk_sim.py) defines what it computes.

typedef struct {
    int64_t dtype, rank, size;
    char *data;
    int64_t *buf;  // tbuf_t: its first field is the version, bumped when the data change (tern/rt_tensor.c)
    int64_t shape[6], stride[6];
} gk_tensor_t;

static int gk_esize(int64_t d) { return d == 0 || d == 1 ? 1 : d == 2 ? 2 : d == 4 || d == 6 ? 8 : 4; }

static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *gk_pipes;

static id<MTLComputePipelineState> gk_pipeline_new(const char *msl, const char *mname, const char *name);

// TERN_GPU_MSL_DUMP=path writes the program's MSL there; TERN_GPU_MSL_LOAD=path compiles that file instead: a
// hand-edited copy of the dump (the same kernels and bindings), for timing generated against edited Metal. With
// TERN_GPU_MSL_VARIANT=0 (read at every launch: a program may setenv it) launches use the program's own MSL again, so a
// benchmark can alternate the two within one process (examples/hybrid_int_attn_bench.tern; docs/gpu_training.md
// "What the generated Metal costs")
static const char *gk_load_path(void) {
    const char *load = getenv("TERN_GPU_MSL_LOAD");
    return load && *load ? load : NULL;
}
static int gk_use_file(void) {
    if (!gk_load_path()) return 0;
    const char *v = getenv("TERN_GPU_MSL_VARIANT");
    return !(v && v[0] == '0');
}

// the pipelines by the addresses of the (constant) source and name strings the compiled program passes,
// before hashing the source: a launch then costs no pass over the whole program's MSL (per variant)
static struct { const char *msl, *mname; void *pipe; } gk_recent[2][64];

static id<MTLComputePipelineState> gk_pipeline(const char *msl, const char *mname, const char *name) {
    int f = gk_use_file();
    for (int i = 0; i < 64 && gk_recent[f][i].msl; i++)
        if (gk_recent[f][i].msl == msl && gk_recent[f][i].mname == mname)
            return (__bridge id<MTLComputePipelineState>)gk_recent[f][i].pipe;
    id<MTLComputePipelineState> p = gk_pipeline_new(msl, mname, name);
    for (int i = 0; i < 64; i++)
        if (!gk_recent[f][i].msl) {
            gk_recent[f][i].msl = msl, gk_recent[f][i].mname = mname;
            gk_recent[f][i].pipe = (__bridge void *)p;   // also held by gk_pipes
            break;
        }
    return p;
}

static id<MTLComputePipelineState> gk_pipeline_new(const char *msl, const char *mname, const char *name) {
    if (!gk_pipes) gk_pipes = [NSMutableDictionary new];
    int f = gk_use_file();
    NSString *key = [NSString stringWithFormat:@"%llx:%d:%s", (unsigned long long)fnv1a(msl), f, mname];
    id<MTLComputePipelineState> p = gk_pipes[key];
    if (p) return p;
    NSError *err = nil;
    // one library per program source (all its kernels) and variant, compiled once
    static NSMutableDictionary<NSString *, id<MTLLibrary>> *gk_libs;
    if (!gk_libs) gk_libs = [NSMutableDictionary new];
    NSString *lkey = [NSString stringWithFormat:@"%llx:%d", (unsigned long long)fnv1a(msl), f];
    id<MTLLibrary> lib = gk_libs[lkey];
    if (!lib) {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        const char *dump = getenv("TERN_GPU_MSL_DUMP");
        NSString *src = @(msl);
        if (dump && *dump) [src writeToFile:@(dump) atomically:YES encoding:NSUTF8StringEncoding error:nil];
        if (f) {
            NSString *s = [NSString stringWithContentsOfFile:@(gk_load_path()) encoding:NSUTF8StringEncoding error:nil];
            if (!s) rt_error("TERN_GPU_MSL_LOAD: cannot read the file");
            src = s;
        }
        lib = [device newLibraryWithSource:src options:opts error:&err];
        if (lib) gk_libs[lkey] = lib;
    }
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@(mname)] : nil;
    p = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) {
        if (getenv("TERN_GPU_LOG")) fprintf(stderr, "%s\n", msl);
        char buf[2048];
        const char *d = err ? err.localizedDescription.UTF8String : "unknown error", *e = strstr(d, "error:");
        snprintf(buf, sizeof buf, "launch %s: Metal could not compile the kernel: %s", name, e ? e : d);
        rt_error(buf);
    }
    gk_pipes[key] = p;
    return p;
}

typedef struct { char kind, code; const char *name; int nlen; } gk_param_t;

#include "rt_gpu_batch.h"
int rt_pos_line(const void *pc);  // tern/rt.c
void rt_batch_gk(const char *sig);  // tern/rt_gpu_batch.m

// gpu_fail (docs/LANGUAGE.md §32): every launch binds status words at buffer index 30 (tern/gpuk.py FAIL_INDEX; a
// kernel that cannot call gpu_fail does not read it): in a GPU batch the op's status slot (the batch reports it at
// its sync), else gk_fail_words, read after the wait. Bit 31 of word 0: some thread called gpu_fail; word 3: the
// largest code. The error is tern/gpuk_sim.py fail_message's.
#define GK_FAIL_INDEX 30
static id<MTLBuffer> gk_fail_words;

// A launch inside a GPU batch (gpu_batch_begin .. gpu_batch_end, tern/rt_gpu_batch.m): encoded into the batch's
// command buffer after a buffer barrier (so it sees every earlier queued kernel's writes), not waited for. Every
// buffer is bound in place (a heap window or a no-copy view, kept alive until the sync) and recorded as possibly
// written, so a CPU op that touches it before the batch ends waits for the GPU first.
static void gk_launch_batched(const char *msl, const char *mname, const char *name, const char *sig,
                              const int64_t *argv, const gk_param_t *ps, int np, const int64_t *g, unsigned tx,
                              unsigned ty, unsigned tz) {
    char msg[512];
    if (!gpu_init()) {
        snprintf(msg, sizeof msg, "launch %s: no Metal device (gpu kernels need the GPU)", name);
        rt_error(msg);
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = gk_pipeline(msl, mname, name);
        rt_batch_op(0, NULL, 0, NULL, 0, NULL, 0, NULL);
        rt_batch_gk(sig);
        // TERN_GPU_BATCH_PROF=2: the profile per kernel and grid; 3: per kernel, grid and the tern functions
        // calling launch (the source lines of the three innermost tern call sites), e.g. immh[12x64x1]@1093<1247<1296
        // (with TERN_GPU_MSL_LOAD the variant is part of the name: NAME#generated, NAME#edited)
        char vn[200];
        const char *pname = name;
        if (gk_load_path()) snprintf(vn, sizeof vn, "%s#%s", name, gk_use_file() ? "edited" : "generated"), pname = vn;
        static int prof_grid = -1;
        if (prof_grid < 0) {
            const char *e = getenv("TERN_GPU_BATCH_PROF");
            prof_grid = e && !strcmp(e, "2") ? 1 : e && !strcmp(e, "3") ? 2 : 0;
        }
        if (prof_grid == 2) {
            char pn[256];
            int o = snprintf(pn, sizeof pn, "%s[%lldx%lldx%lld]", pname, (long long)g[0], (long long)g[1],
                             (long long)g[2]);
            void **fp = __builtin_frame_address(0);
            int got = 0;
            for (int d = 0; fp && d < 64 && got < 3; d++) {
                int line = rt_pos_line(fp[1]);
                if (line >= 0 && o < (int)sizeof pn - 1)
                    o += snprintf(pn + o, sizeof pn - o, "%s%d", got ? "<" : "@", line), got++;
                void **next = fp[0];
                if (next <= fp || ((uintptr_t)next & 7)) break;
                fp = next;
            }
            rt_batch_prof_name(pn);
        } else if (prof_grid) {
            char pn[160];
            snprintf(pn, sizeof pn, "%s[%lldx%lldx%lld]", pname, (long long)g[0], (long long)g[1], (long long)g[2]);
            rt_batch_prof_name(pn);
        } else {
            rt_batch_prof_name(pname);
        }
        id<MTLComputeCommandEncoder> enc = rt_batch_encoder();
        [enc setComputePipelineState:pipe];
        NSUInteger so = 0;
        id<MTLBuffer> sb = rt_batch_slot(&so);
        [enc setBuffer:sb offset:so atIndex:GK_FAIL_INDEX];
        int index = 0;
        unsigned char blob[512];
        for (int k = 0; k < np;) {
            if (ps[k].kind == 'b') {
                const gk_tensor_t *t = (const gk_tensor_t *)argv[k];
                size_t bytes = (size_t)t->size * gk_esize(t->dtype);
                NSUInteger off = 0;
                id<MTLBuffer> b = rt_metal_view_named(t->data, bytes ? bytes : 1, &off, name,
                                                    ps[k].name, ps[k].nlen, (int)t->rank, t->shape);
                [enc setBuffer:b offset:off atIndex:index++];
                rt_batch_keep(t);
                rt_batch_out_once(t->data, (int64_t)bytes);
                if (t->buf) t->buf[0]++;
                k++;
                continue;
            }
            size_t o = 0, align = 1;
            for (; k < np && ps[k].kind == 's'; k++) {
                char c = ps[k].code;
                size_t sz = c == 'l' || c == 'L' ? 8 : 4;
                o = (o + sz - 1) / sz * sz;
                if (o + sz > sizeof blob) rt_error("launch: too many scalar parameters");
                if (c == 'f') {
                    double d;
                    memcpy(&d, &argv[k], 8);
                    float f = (float)d;
                    memcpy(blob + o, &f, 4);
                } else if (sz == 8) {
                    memcpy(blob + o, &argv[k], 8);
                } else {
                    uint32_t u = (uint32_t)argv[k];
                    memcpy(blob + o, &u, 4);
                }
                o += sz;
                align = sz > align ? sz : align;
            }
            o = (o + align - 1) / align * align;
            [enc setBytes:blob length:o atIndex:index++];
        }
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)g[0], (NSUInteger)g[1], (NSUInteger)g[2])
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        if (log_kernel_dispatch())
            fprintf(stderr, "gpu: kernel %s, %lld x %lld x %lld groups of %u x %u x %u, queued\n", name, (long long)g[0],
                    (long long)g[1], (long long)g[2], tx, ty, tz);
    }
}

void rt_gpuk_launch(const char *msl, const char *mname, const char *sig, const int64_t *argv, int64_t groups,
                    int64_t groups_list) {
    char msg[512], name[128];
    const char *sig0 = sig;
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
    // parameters: check them, then bind (scalar runs packed into structs)
    gk_param_t ps[64];
    int np = 0;
    for (const char *p = strchr(sig, ';'); p && np < 64; p = strchr(p + 1, ';')) {
        const char *q = p + 1, *c = strchr(q, ':'), *e = strchr(q, ';');
        ps[np].kind = q[0];
        ps[np].code = q[0] == 's' ? q[1] : 0;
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
    if (rt_batch_on()) {  // inside gpu_batch_begin .. gpu_batch_end: queued, not waited for
        gk_launch_batched(msl, mname, name, sig0, argv, ps, np, g, tx, ty, tz);
        return;
    }
    rt_batch_sync();
    if (!gpu_init()) {
        snprintf(msg, sizeof msg, "launch %s: no Metal device (gpu kernels need the GPU)", name);
        rt_error(msg);
    }
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = gk_pipeline(msl, mname, name);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        if (!gk_fail_words) gk_fail_words = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        memset(gk_fail_words.contents, 0, 16);
        [enc setBuffer:gk_fail_words offset:0 atIndex:GK_FAIL_INDEX];
        wrapped bufs[64];
        int written[64], nb = 0, index = 0;
        unsigned char blob[512];
        for (int k = 0; k < np;) {
            if (ps[k].kind == 'b') {
                const gk_tensor_t *t = (const gk_tensor_t *)argv[k];
                written[nb] = 1;
                bufs[nb] = wrap(t->data, (size_t)t->size * gk_esize(t->dtype));
                [enc setBuffer:bufs[nb].buf offset:bufs[nb].offset atIndex:index++];
                nb++;
                k++;
                continue;
            }
            size_t off = 0, align = 1;
            for (; k < np && ps[k].kind == 's'; k++) {
                char c = ps[k].code;
                size_t sz = c == 'l' || c == 'L' ? 8 : 4;
                off = (off + sz - 1) / sz * sz;
                if (off + sz > sizeof blob) rt_error("launch: too many scalar parameters");
                if (c == 'f') {
                    double d;
                    memcpy(&d, &argv[k], 8);
                    float f = (float)d;
                    memcpy(blob + off, &f, 4);
                } else if (sz == 8) {
                    memcpy(blob + off, &argv[k], 8);
                } else {
                    uint32_t u = (uint32_t)argv[k];
                    memcpy(blob + off, &u, 4);
                }
                off += sz;
                align = sz > align ? sz : align;
            }
            off = (off + align - 1) / align * align;
            [enc setBytes:blob length:off atIndex:index++];
        }
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)g[0], (NSUInteger)g[1], (NSUInteger)g[2])
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        [enc endEncoding];
        [cb commit];
        rt_metal_wait(cb);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(msg, sizeof msg, "launch %s: the GPU command failed: %s", name,
                     cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
            rt_error(msg);
        }
        for (int b = 0; b < nb; b++)
            if (bufs[b].copied && written[b]) memcpy(bufs[b].host, bufs[b].buf.contents, bufs[b].bytes);
        for (int k = 0; k < np; k++)
            if (ps[k].kind == 'b' && ((const gk_tensor_t *)argv[k])->buf) ((const gk_tensor_t *)argv[k])->buf[0]++;
        const uint32_t *fw = gk_fail_words.contents;
        if (fw[0] & 0x80000000u) {
            snprintf(msg, sizeof msg, "gpu kernel %s: gpu_fail(%u) (a broken precondition: no exact result)", name, fw[3]);
            rt_error(msg);
        }
        if (log_kernel_dispatch())
            fprintf(stderr, "gpu: kernel %s, %lld x %lld x %lld groups of %u x %u x %u, GPU %.1f us\n", name,
                    (long long)g[0], (long long)g[1], (long long)g[2], tx, ty, tz, (cb.GPUEndTime - cb.GPUStartTime) * 1e6);
    }
}

// ---- fused tensor expressions on the GPU (tern/rt_tensor.c rt_t_fused)
//
// A fused elementwise program of integer dtypes (no division) runs as one Metal kernel, one
// thread per output element: the MSL source is generated from the program at its first use
// (cached per program), inputs are read in place with their strides (broadcast axes have stride
// 0), and every op saturates / wraps exactly as on the CPU, so the bits are identical. TERN_DEVICE
// picks it: `gpu` for every fused call of at least TERN_GPU_FUSED_MIN elements (default 4096),
// `auto` above 2^22 element-ops; otherwise (and without a Metal device) the CPU runs it. A failing
// element (a negative shift) makes the call return 0 and the CPU path reports the error.

typedef struct {
    int64_t dtype, rank, size;
    char *data;
    void *buf;
    int64_t shape[6], stride[6];
} gtensor_t;  // must match tensor_t in rt_tensor.c

enum { GD_TRIT, GD_I8, GD_I16, GD_I32, GD_I64, GD_F32, GD_F64, GD_I128, GD_PTRIT, GD_RAND };
#define GMAX_IN 32                     // inputs + stores of one kernel
#define GU_ST 8                        // u[]: size, rank, the shape at 2..; per input / store 6 strides from GU_ST,
#define GU_LIN (GU_ST + 6 * GMAX_IN)   // 3 words of its contiguous run (see fused_msl) from GU_LIN,
#define GU_KEY (GU_LIN + 3 * GMAX_IN)  // a rand32 input's key at GU_KEY + i
#define GU_RED (GU_KEY + GMAX_IN)  // a reduction kernel's row length, tiles per row, TG, V
#define GU_N (GU_RED + 4)
#define GRED_MAX 6                    // accumulator words of one kernel's reductions (threadgroup memory)

static const char *g_ctype(int64_t d) {
    switch (d) {
        case GD_TRIT: case GD_I8: return "char";
        case GD_I16: return "short";
        case GD_I64: return "long";
        default: return "int";  // int32, qN
    }
}
static int g_esize(int64_t d) { return d == GD_TRIT || d == GD_I8 ? 1 : d == GD_I16 ? 2 : d == GD_I64 ? 8 : 4; }

static void g_bounds(int64_t d, char *lo, char *hi) {
    switch (d) {
        case GD_TRIT: strcpy(lo, "-1L"), strcpy(hi, "1L"); break;
        case GD_I8: strcpy(lo, "-128L"), strcpy(hi, "127L"); break;
        case GD_I16: strcpy(lo, "-32768L"), strcpy(hi, "32767L"); break;
        default: strcpy(lo, "-2147483648L"), strcpy(hi, "2147483647L"); break;
    }
}

// MSL source of program prog, or NULL if it cannot run on the GPU (floats, division, too large)
static char *fused_msl(const int64_t *prog, const int64_t *outs, int64_t n_out, const int64_t *od) {
    int64_t n_in = prog[0], n_ins = prog[1], n_st = 0, n_red = 0, n_acc = 0;
    const int64_t *ins = prog + 2 + n_in;
    for (int64_t o = 0; o < n_out; o++) {
        if (outs[4 * o] == 2) {  // reductions: sum (wrapping), max, min, the int128 sum (two words)
            if (od[o] == GD_F32 || od[o] == GD_F64 || !(outs[4 * o + 2] <= 2 || outs[4 * o + 2] == 4)) return NULL;
            n_red++, n_acc += outs[4 * o + 2] == 4 ? 2 : 1;
            continue;
        }
        if (outs[4 * o] != 0 && outs[4 * o] != 1) return NULL;
        if (od[o] == GD_F32 || od[o] == GD_F64 || od[o] >= GD_I128) return NULL;
        n_st += outs[4 * o] == 1;
    }
    if (n_acc > GRED_MAX) return NULL;
    const char *fail = n_red ? "continue" : "return";  // (a reduction kernel has barriers after its element loop)
    if (n_in + n_st > GMAX_IN) return NULL;
    for (int64_t i = 0; i < n_in; i++)
        if (prog[2 + i] == GD_F32 || prog[2 + i] == GD_F64 || prog[2 + i] == GD_I128 || prog[2 + i] == GD_PTRIT)
            return NULL;
    for (int64_t q = 0; q < n_ins; q++) {
        const int64_t *c = ins + 6 * q;
        if (c[1] == GD_F32 || c[1] == GD_F64 || c[0] == 3 || c[0] == 8) return NULL;  // floats, / and floordiv
    }
    NSMutableString *s = [NSMutableString stringWithString:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        "static long rshr_i(long v, long s) { if (s == 0) return v; if (s >= 64) return 0; "
        "return (v >> s) + ((v >> (s - 1)) & 1L); }\n"
        "static long cl(long v, long lo, long hi) { return v < lo ? lo : v > hi ? hi : v; }\n"
        "static long iexp_l(long d) { long nd = d < -1862466L ? 1862466L : -d, z = nd / 45426L, r = z * 45426L - nd; "
        "long y = rshr_i(127494503L * r, 16) + 515997870L; y = rshr_i(y * r, 16) + 1070942615L; "
        "y = rshr_i(y * r, 16) + 1073682383L; return z > 40 ? 0L : rshr_i(y, z); }\n"
        "static uint lowbias32(uint x) { x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; "
        "x ^= x >> 16; return x; }\n"
        "kernel void tern_par(device const long *u [[buffer(0)]], device atomic_uint *err [[buffer(1)]]"];
    for (int64_t i = 0; i < n_in; i++)
        [s appendFormat:@", device const %s *in%lld [[buffer(%lld)]]", g_ctype(prog[2 + i]), i, i + 2];
    for (int64_t o = 0; o < n_out; o++)
        if (outs[4 * o] != 2) [s appendFormat:@", device %s *out%lld [[buffer(%lld)]]", g_ctype(od[o]), o, n_in + 2 + o];
    if (!n_red) [s appendString:@", uint gid [[thread_position_in_grid]]) {\n"];
    else {
        // a reduction kernel: threadgroup g handles tile g % T of row g / T, TG x V elements, thread t the elements
        // t, t + TG, ... of it (coalesced); per thread a running value per reduction, then a tree over the
        // threadgroup, one partial per (row, tile) in part[] (combined by the host in tile order: exact)
        [s appendFormat:@", device long *part [[buffer(%lld)]], uint tgx [[threadgroup_position_in_grid]], "
                         "uint tid [[thread_index_in_threadgroup]]) {\n", n_in + 2 + n_out];
        for (int64_t a = 0; a < n_acc; a++) [s appendFormat:@"    threadgroup long sh%lld[256];\n", a];
        [s appendFormat:@"    uint rn = (uint)u[%d], T = (uint)u[%d], TG = (uint)u[%d], V = (uint)u[%d];\n"
                         "    uint row = tgx / T, tile = tgx %% T;\n", GU_RED, GU_RED + 1, GU_RED + 2, GU_RED + 3];
        for (int64_t o = 0, a = 0; o < n_out; o++) {
            if (outs[4 * o] != 2) continue;
            int64_t red = outs[4 * o + 2];
            if (red == 4) [s appendFormat:@"    long r%lld = 0, r%lld = 0;\n", a, a + 1], a += 2;  // lo, hi
            else [s appendFormat:@"    long r%lld = %s;\n", a++, red == 0 ? "0L" : red == 1 ? "(long)0x8000000000000000UL" : "0x7FFFFFFFFFFFFFFFL"];
        }
        [s appendString:@"    for (uint e = 0; e < V; e++) {\n    uint col = tile * TG * V + e * TG + tid;\n"
                         "    if (col >= rn) continue;\n    uint gid = row * rn + col;\n"];
    }
    // Offsets in 32-bit index arithmetic (size < 2^32; the GPU's 64-bit division is slow): an input
    // whose strides are one contiguous run over the output's axes (dense, a row or column broadcast,
    // a scalar) has offset ((gid / div) % mod) * st (u[152 + 3 i ..], div > 0, set by the host); any
    // other layout decodes the output index axis by axis.
    [s appendString:@"    long size = u[0]; int rank = (int)u[1];\n"];
    if (!n_red) [s appendString:@"    if ((long)gid >= size) return;\n"];
    for (int64_t i = 0; i < n_in + n_st; i++) {  // inputs, then the stores' destinations
        int lin = GU_LIN + 3 * (int)i;
        [s appendFormat:@"    long o%lld = 0;\n    if (u[%d] > 0) o%lld = (long)((gid / (uint)u[%d]) %% (uint)u[%d]) * u[%d];\n"
                         "    else { uint rest = gid; for (int d = rank - 1; d >= 0; d--) { uint n = (uint)u[2 + d]; "
                         "o%lld += (long)(rest %% n) * u[%d + d]; rest /= n; } }\n",
         i, lin, i, lin, lin + 1, lin + 2, i, GU_ST + 6 * (int)i];
        if (i >= n_in) continue;
        if (prog[2 + i] == GD_RAND)  // rand32: lowbias32 of the element index in its own index space + key
            [s appendFormat:@"    long v%lld = (long)lowbias32((uint)o%lld + (uint)u[%d]);\n", i, i, GU_KEY + (int)i];
        else [s appendFormat:@"    long v%lld = (long)in%lld[o%lld];\n", i, i, i];
    }
    for (int64_t q = 0; q < n_ins; q++) {
        const int64_t *c = ins + 6 * q;
        int64_t op = c[0], d = c[1], r = n_in + q;
        char a[32], b[32], cc[32], lo[24], hi[24];
        snprintf(a, sizeof a, "v%lld", (long long)c[2]);
        snprintf(b, sizeof b, "v%lld", (long long)c[3]);
        snprintf(cc, sizeof cc, "v%lld", (long long)c[4]);
        g_bounds(d, lo, hi);
        int qb = d >= 32 ? (int)(d - 32) : 0;
        NSString *e;
        switch (op) {
            case 0: e = [NSString stringWithFormat:@"(long)((ulong)%s + (ulong)%s)", a, b]; break;
            case 1: e = [NSString stringWithFormat:@"(long)((ulong)%s - (ulong)%s)", a, b]; break;
            case 2: e = qb ? [NSString stringWithFormat:@"rshr_i(%s * %s, %d)", a, b, qb]
                           : [NSString stringWithFormat:@"(long)((ulong)%s * (ulong)%s)", a, b]; break;
            case 4: case 6: e = [NSString stringWithFormat:@"(%s < %s ? %s : %s)", b, a, b, a]; break;
            case 5: case 7: e = [NSString stringWithFormat:@"(%s > %s ? %s : %s)", b, a, b, a]; break;
            case 16: e = [NSString stringWithFormat:@"(long)(0UL - (ulong)%s)", a]; break;
            case 17: e = [NSString stringWithFormat:@"((%s + 2L) %% 3L - 1L)", a]; break;
            case 18: e = [NSString stringWithFormat:@"(%s < 0 ? (long)(0UL - (ulong)%s) : %s)", a, a, a]; break;
            case 19: e = [NSString stringWithFormat:@"(long)((%s > 0) - (%s < 0))", a, a]; break;
            case 21:  // bitlen: bits of |v|
                e = [NSString stringWithFormat:@"(%s == 0 ? 0L : 64L - (long)clz(%s < 0 ? 0UL - (ulong)%s : (ulong)%s))",
                     a, a, a, a];
                break;
            case 22:  // iexp (d <= 0): the integer exp of tern/intref.py, -d capped at 41 ln2
                [s appendFormat:@"    if (%s > 0) { atomic_store_explicit(err, 1u, memory_order_relaxed); %s; }\n", a, fail];
                e = [NSString stringWithFormat:@"iexp_l(%s)", a];
                break;
            case 41: e = [NSString stringWithFormat:@"(%s != 0 ? %s : %s)", a, b, cc]; break;  // where
            case 56: e = [NSString stringWithFormat:@"(long)(%s < %s)", a, b]; break;  // comparisons: 0 / 1
            case 57: e = [NSString stringWithFormat:@"(long)(%s <= %s)", a, b]; break;
            case 58: e = [NSString stringWithFormat:@"(long)(%s > %s)", a, b]; break;
            case 59: e = [NSString stringWithFormat:@"(long)(%s >= %s)", a, b]; break;
            case 60: e = [NSString stringWithFormat:@"(long)(%s == %s)", a, b]; break;
            case 61: e = [NSString stringWithFormat:@"(long)(%s != %s)", a, b]; break;
            case 32: case 33:
                [s appendFormat:@"    if (%s < 0) { atomic_store_explicit(err, 1u, memory_order_relaxed); %s; }\n", b, fail];
                if (op == 32) e = [NSString stringWithFormat:@"rshr_i(%s, %s)", a, b];
                else if (d == GD_I64) e = [NSString stringWithFormat:@"(%s >= 64 ? 0L : (long)((ulong)%s << %s))", b, a, b];
                else e = [NSString stringWithFormat:@"cl(%s << min(%s, 32L), %s, %s)", a, b, lo, hi];
                break;
            case 40:
                e = [NSString stringWithFormat:@"(%s < (%s > %s ? %s : %s) ? %s : (%s > %s ? %s : %s))", cc, b, a, b, a, cc, b, a, b, a];
                break;
            case 48: {
                int ns = c[5] >= 32 ? (int)(c[5] - 32) : 0;
                if (qb > ns) e = [NSString stringWithFormat:@"cl(cl(%s, -2147483648L, 2147483647L) << %d, %s, %s)", a, qb - ns, lo, hi];
                else if (qb < ns) e = [NSString stringWithFormat:@"rshr_i(%s, %d)", a, ns - qb];
                else e = [NSString stringWithUTF8String:a];
                break;
            }
            default: return NULL;
        }
        if (d == GD_I64) [s appendFormat:@"    long v%lld = %@;\n", r, e];
        else [s appendFormat:@"    long v%lld = cl(%@, %s, %s);\n", r, e, lo, hi];
    }
    for (int64_t o = 0, k = n_in, a = 0; o < n_out; o++) {  // the outputs, in order (a later store wins)
        char lo[24], hi[24];
        if (outs[4 * o] == 2) {
            int64_t red = outs[4 * o + 2], v = outs[4 * o + 1];
            if (red == 0) [s appendFormat:@"    r%lld = (long)((ulong)r%lld + (ulong)v%lld);\n", a, a, v];
            else if (red == 1) [s appendFormat:@"    r%lld = v%lld > r%lld ? v%lld : r%lld;\n", a, v, a, v, a];
            else if (red == 2) [s appendFormat:@"    r%lld = v%lld < r%lld ? v%lld : r%lld;\n", a, v, a, v, a];
            else [s appendFormat:@"    { ulong lo = (ulong)r%lld + (ulong)v%lld; r%lld = (long)((ulong)r%lld + (lo < (ulong)r%lld) "
                                  "+ (v%lld < 0 ? ~0UL : 0UL)); r%lld = (long)lo; }\n", a, v, a + 1, a + 1, a, v, a];
            a += red == 4 ? 2 : 1;
            continue;
        }
        g_bounds(od[o], lo, hi);
        NSString *v = od[o] == GD_I64 ? [NSString stringWithFormat:@"v%lld", outs[4 * o + 1]]
                                      : [NSString stringWithFormat:@"cl(v%lld, %s, %s)", outs[4 * o + 1], lo, hi];
        if (outs[4 * o] == 0) [s appendFormat:@"    out%lld[gid] = (%s)%@;\n", o, g_ctype(od[o]), v];
        else [s appendFormat:@"    out%lld[o%lld] = (%s)%@;\n", o, k++, g_ctype(od[o]), v];
    }
    if (n_red) {  // the threadgroup's tree (TG a power of two), then its partials
        [s appendString:@"    }\n"];
        for (int64_t a = 0; a < n_acc; a++) [s appendFormat:@"    sh%lld[tid] = r%lld;\n", a, a];
        [s appendString:@"    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (uint w = TG / 2; w > 0; w >>= 1) {\n"
                         "        if (tid < w) {\n"];
        for (int64_t o = 0, a = 0; o < n_out; o++) {
            if (outs[4 * o] != 2) continue;
            int64_t red = outs[4 * o + 2];
            if (red == 0) [s appendFormat:@"            sh%lld[tid] = (long)((ulong)sh%lld[tid] + (ulong)sh%lld[tid + w]);\n", a, a, a];
            else if (red == 1) [s appendFormat:@"            sh%lld[tid] = sh%lld[tid + w] > sh%lld[tid] ? sh%lld[tid + w] : sh%lld[tid];\n", a, a, a, a, a];
            else if (red == 2) [s appendFormat:@"            sh%lld[tid] = sh%lld[tid + w] < sh%lld[tid] ? sh%lld[tid + w] : sh%lld[tid];\n", a, a, a, a, a];
            else [s appendFormat:@"            { ulong lo = (ulong)sh%lld[tid] + (ulong)sh%lld[tid + w]; "
                                  "sh%lld[tid] = (long)((ulong)sh%lld[tid] + (ulong)sh%lld[tid + w] + (lo < (ulong)sh%lld[tid])); "
                                  "sh%lld[tid] = (long)lo; }\n", a, a, a + 1, a + 1, a + 1, a, a];
            a += red == 4 ? 2 : 1;
        }
        [s appendString:@"        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    if (tid == 0) {\n"];
        for (int64_t a = 0; a < n_acc; a++) [s appendFormat:@"        part[(ulong)tgx * %lld + %lld] = sh%lld[0];\n", n_acc, a, a];
        [s appendString:@"    }\n"];
    }
    [s appendString:@"}\n"];
    return strdup(s.UTF8String);
}

static int64_t fused_min(void) {
    static int64_t m = -1;
    if (m < 0) {
        const char *e = getenv("TERN_GPU_FUSED_MIN");
        m = e && *e ? strtoll(e, NULL, 10) : 4096;
    }
    return m;
}

// TERN_DEVICE=auto: the GPU when the result has at least 2^18 elements and elements x cost reaches
// TERN_GPU_FUSED_AUTO (default 2^23), cost = the program's CPU cost per element in add units: a
// multiply 3 (int64 products in the CPU's scratch rows), iexp 8, every other op 1, plus 2 when an
// input or the result is narrower than int64 (the CPU widens and narrows them; the GPU loads them as
// they are). Measured (examples/bench_tensor_gpu.tern, M4 Pro, 14 cores): with the offsets in 32-bit
// arithmetic the GPU costs ~0.12 ms + ~0.13 ns per element whatever the ops (its emulated 64-bit
// multiplies are cheap next to the memory traffic), while the CPU's multicore pass grows with the ops:
// at 2^20 elements 0.16 ms (4 adds) to 0.34 ms (2 multiplies + 2 shifts) against the GPU's 0.25-0.27;
// at 2^22 the GPU ties the adds and wins the multiplies by 1.4-1.9x; below 2^18 the CPU always wins.
// On a busy machine the CPU's side doubles or worse, so a lower TERN_GPU_FUSED_AUTO can pay.
static int64_t fused_auto_min(void) {
    static int64_t m = -1;
    if (m < 0) {
        const char *e = getenv("TERN_GPU_FUSED_AUTO");
        m = e && *e ? strtoll(e, NULL, 10) : (int64_t)1 << 23;
    }
    return m;
}

static int64_t fused_cost(const int64_t *prog, const int64_t *od, int64_t n_out) {
    int64_t n_in = prog[0], n_ins = prog[1], c = 0, narrow = 0;
    for (int64_t o = 0; o < n_out; o++) narrow |= od[o] != GD_I64;
    for (int64_t i = 0; i < n_in; i++) {
        narrow |= prog[2 + i] != GD_I64 && prog[2 + i] != GD_RAND;
        c += prog[2 + i] == GD_RAND ? 6 : 0;  // lowbias32: 2 multiplies, 3 xor-shifts
    }
    for (int64_t q = 0; q < n_ins; q++) {
        int64_t op = prog[2 + n_in + 6 * q];
        c += op == 2 ? 3 : op == 22 ? 8 : 1;
    }
    return c + 2 * narrow + (n_out - 1);
}

// 1 if the GPU computed the outputs of a fused pass (tern/rt_tensor.c fused_run): outs[o] = {kind, slot, arg,
// mark}, kind 0 a new tensor out[o] (fresh, contiguous, of the iteration shape), 1 a store into input arg
// (strided, of the iteration shape; out[o] NULL); else 0 (the CPU runs it).
int64_t rt_t_gpu_fused(const int64_t *prog, const int64_t *outs, int64_t n_out, const gtensor_t *const *in,
                       gtensor_t *const *out, const int64_t *shape, int64_t rank) {
    static int mode = -1;  // 0 cpu, 1 gpu, 2 auto
    if (mode < 0) {
        const char *d = getenv("TERN_DEVICE");
        mode = d && !strcmp(d, "gpu") ? 1 : d && !strcmp(d, "auto") ? 2 : 0;
    }
    int64_t n_in = prog[0], n_ins = prog[1], size = 1, od[16];
    if (!mode || n_out > 16) return 0;
    for (int64_t d = 0; d < rank; d++) size *= shape[d];
    int64_t n_red = 0, n_acc = 0;
    for (int64_t o = 0; o < n_out; o++) {
        od[o] = outs[4 * o] == 1 ? in[outs[4 * o + 2]]->dtype : out[o]->dtype;
        if (outs[4 * o] == 2) n_red++, n_acc += outs[4 * o + 2] == 4 ? 2 : 1;
    }
    if (size < (mode == 1 ? fused_min() : 1) ||
        (mode == 2 && (size < ((int64_t)1 << 18) || size * fused_cost(prog, od, n_out) < fused_auto_min())) ||
        size >= 0xFFFFFFFFLL || rt_par_nested() || !gpu_init())
        return 0;
    static NSMutableDictionary<NSString *, NSValue *> *sources;
    int ok = 0;
    @autoreleasepool {
        if (!sources) sources = [NSMutableDictionary new];
        NSMutableString *key = [NSMutableString stringWithFormat:@"%p", prog];  // the program and its outputs
        for (int64_t o = 0; o < n_out; o++)
            [key appendFormat:@":%lld,%lld,%lld", outs[4 * o], outs[4 * o + 1], od[o]];
        NSValue *v = sources[key];
        const char *msl;
        if (v) msl = v.pointerValue;
        else {
            msl = fused_msl(prog, outs, n_out, od);
            sources[key] = [NSValue valueWithPointer:msl];
        }
        if (!msl) return 0;
        id<MTLComputePipelineState> pipe = pipeline_for(msl);
        int64_t u[GU_N] = {size, rank};
        for (int64_t d = 0; d < rank; d++) u[2 + d] = shape[d];
        int64_t rn = shape[rank - 1], rows = size / rn, TG = 32, V, T, groups = 0;
        if (n_red) {  // tiles of TG x V elements of a row (TG a power of two, V <= 16), one threadgroup each
            while (TG < 256 && TG < rn) TG *= 2;
            V = (rn + TG - 1) / TG;
            if (V > 16) V = 16;
            T = (rn + TG * V - 1) / (TG * V);
            groups = rows * T;
            u[GU_RED] = rn, u[GU_RED + 1] = T, u[GU_RED + 2] = TG, u[GU_RED + 3] = V;
            if (groups >= 0xFFFFFFFFLL) return 0;
        }
        const gtensor_t *at[GMAX_IN];  // inputs, then the stores' destinations: offsets from their strides
        int64_t n_at = 0;
        for (int64_t i = 0; i < n_in; i++) at[n_at++] = in[i];
        for (int64_t o = 0; o < n_out; o++)
            if (outs[4 * o] == 1) at[n_at++] = in[outs[4 * o + 2]];
        for (int64_t i = 0; i < n_at; i++) {
            int64_t *st = u + GU_ST + 6 * i, d0 = -1, d1 = -1;
            for (int64_t d = 0; d < rank; d++) {
                int64_t it = d - (rank - at[i]->rank);
                st[d] = it >= 0 && at[i]->shape[it] != 1 ? at[i]->stride[it] : 0;
                if (st[d] && shape[d] > 1) d1 = d + 1, d0 = d0 < 0 ? d : d0;
            }
            int64_t *lin = u + GU_LIN + 3 * i, div = 1, mod = 1, ok1 = 1;  // the run [d0, d1), see fused_msl
            for (int64_t d = rank - 1; d >= 0; d--) {
                if (d >= d1) div *= shape[d];
                else if (d >= d0 && shape[d] > 1) {
                    if (st[d] != st[d1 - 1] * mod) ok1 = 0;
                    mod *= shape[d];
                }
            }
            if (d0 < 0) lin[0] = 1, lin[1] = 1, lin[2] = 0;
            else if (ok1) lin[0] = div, lin[1] = mod, lin[2] = st[d1 - 1];
            if (i < n_in && at[i]->dtype == GD_RAND) u[GU_KEY + i] = *(const int64_t *)at[i]->buf;  // tbuf_t.version
        }
        double t0 = CFAbsoluteTimeGetCurrent();
        id<MTLBuffer> ubuf = [device newBufferWithBytes:u length:sizeof u options:MTLResourceStorageModeShared];
        id<MTLBuffer> ebuf = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t *)ebuf.contents = 0;
        wrapped bufs[GMAX_IN + 16];
        for (int64_t i = 0; i < n_in; i++) {  // the elements a strided view can reach
            int64_t span = 1;
            for (int64_t d = 0; d < in[i]->rank; d++) span += (in[i]->shape[d] - 1) * in[i]->stride[d];
            bufs[i] = in[i]->dtype == GD_RAND ? wrap(NULL, 0)
                                              : wrap(in[i]->data, (size_t)(in[i]->size ? span : 0) * g_esize(in[i]->dtype));
        }
        id<MTLBuffer> pbuf = n_red ? [device newBufferWithLength:(NSUInteger)(groups * n_acc * 8)
                                                         options:MTLResourceStorageModeShared] : nil;
        for (int64_t o = 0; o < n_out; o++) {
            const gtensor_t *t = outs[4 * o] == 1 ? in[outs[4 * o + 2]] : out[o];
            if (outs[4 * o] == 2) {  // (reductions: written from the partials below)
                bufs[n_in + o] = (wrapped){nil, 0, NULL, 0, 0};
                continue;
            }
            int64_t span = 1;
            for (int64_t d = 0; d < t->rank; d++) span += (t->shape[d] - 1) * t->stride[d];
            bufs[n_in + o] = wrap(t->data, (size_t)span * g_esize(t->dtype));
        }
        double t1 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setBuffer:ubuf offset:0 atIndex:0];
        [enc setBuffer:ebuf offset:0 atIndex:1];
        for (int64_t b = 0; b < n_in + n_out; b++)
            if (bufs[b].buf) [enc setBuffer:bufs[b].buf offset:bufs[b].offset atIndex:2 + b];
        if (n_red) {
            if ((int64_t)pipe.maxTotalThreadsPerThreadgroup < TG) {
                [enc endEncoding];
                return 0;
            }
            [enc setBuffer:pbuf offset:0 atIndex:2 + n_in + n_out];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)TG, 1, 1)];
        } else {
            NSUInteger t = pipe.maxTotalThreadsPerThreadgroup < 256 ? pipe.maxTotalThreadsPerThreadgroup : 256;
            [enc dispatchThreads:MTLSizeMake((NSUInteger)size, 1, 1) threadsPerThreadgroup:MTLSizeMake(t, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        rt_metal_wait(cb);
        if (cb.status == MTLCommandBufferStatusCompleted && *(uint32_t *)ebuf.contents == 0) {
            for (int64_t o = 0; o < n_out; o++)
                if (bufs[n_in + o].copied) memcpy(bufs[n_in + o].host, bufs[n_in + o].buf.contents, bufs[n_in + o].bytes);
            const int64_t *pp = n_red ? (const int64_t *)pbuf.contents : NULL;
            for (int64_t o = 0, a = 0; o < n_out; o++) {  // each row's partials in tile order (exact integer folds)
                if (outs[4 * o] != 2) continue;
                int64_t red = outs[4 * o + 2];
                for (int64_t r = 0; r < rows; r++) {
                    const int64_t *q = pp + r * T * n_acc + a;
                    if (red == 4) {
                        unsigned __int128 w = 0;
                        for (int64_t t = 0; t < T; t++, q += n_acc)
                            w += ((unsigned __int128)(uint64_t)q[1] << 64) | (uint64_t)q[0];
                        memcpy(out[o]->data + 16 * r, &w, 16);
                        continue;
                    }
                    int64_t v = q[0];
                    for (int64_t t = 1; t < T; t++) {
                        q += n_acc;
                        v = red == 0 ? (int64_t)((uint64_t)v + (uint64_t)q[0]) : red == 1 ? (q[0] > v ? q[0] : v)
                                                                                          : (q[0] < v ? q[0] : v);
                    }
                    switch (g_esize(od[o])) {  // (max / min of a narrow dtype: within its range)
                        case 1: ((int8_t *)out[o]->data)[r] = (int8_t)v; break;
                        case 2: ((int16_t *)out[o]->data)[r] = (int16_t)v; break;
                        case 4: ((int32_t *)out[o]->data)[r] = (int32_t)v; break;
                        default: ((int64_t *)out[o]->data)[r] = v; break;
                    }
                }
                a += red == 4 ? 2 : 1;
            }
            ok = 1;
        }
        if (gpu_log && gpu_log_left < 0)
            fprintf(stderr, "gpu: fused tensor op, %lld elements, %lld ops, %lld outputs%s (wrap %.0f us, total %.0f us, GPU %.0f us)\n",
                    (long long)size, (long long)n_ins, (long long)n_out, ok ? "" : " (failed: CPU)", (t1 - t0) * 1e6,
                    (CFAbsoluteTimeGetCurrent() - t0) * 1e6, (cb.GPUEndTime - cb.GPUStartTime) * 1e6);
    }
    return ok;
}
