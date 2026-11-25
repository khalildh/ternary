// Apple GPU (Metal) backend for tern's heavy builtins: batched ternary matmul.
//
// Compiled with -fobjc-arc and linked into every program (with -framework Metal
// -framework Foundation), but nothing Metal-related happens until the first GPU call:
// the device, queue, kernel library (tern/metal/matmul.metal, embedded below and
// compiled from source) and pipelines are created then. Programs that never touch the
// GPU pay one pointer store at load time (the matvec hook). TERN_METAL_LOG=1 reports
// initialization and per-call timings on stderr.
//
// Zero-copy buffers: Apple Silicon has unified memory, and newBufferWithBytesNoCopy
// maps existing memory into the GPU's address space if pointer and length are
// page-aligned. Rather than requiring page-aligned objects, every buffer is a view of
// the whole pages enclosing an object (pointer rounded down, end rounded up, the
// object's offset passed to the kernel). The memory involved is the collector's heap
// (one mmap'd range, never unmapped) or never-freed malloc blocks (model weights), so
// those pages stay mapped; the GPU reads / writes only the object's own bytes, and the
// CPU waits for the command buffer, so neighbours on a shared page are untouched.
// Weights (trits_t.idx), activations (ints data, int64) and results (ints data,
// int64) are all used in place: no staging copies. Views are created per call (they
// are cheap, see TERN_METAL_LOG) and not cached, since an object's memory may be
// reused for something else once it is collected.
//
// Device choice: TERN_DEVICE=cpu (default) | gpu | auto, read once.
//   matmul(W, X) / matmul_t(W, E): gpu always uses the GPU; auto uses it when the
//   product is large enough to win (see AUTO_MIN_WORK); cpu never does.
//   matvec(W, x): gpu routes it to the GPU too (T = 1); cpu and auto keep the NEON kernel.
//   matmul_cpu / matmul_gpu / matmul_t_cpu / matmul_t_gpu ignore TERN_DEVICE.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>

// must match tern/rt.c
typedef struct { int64_t rows, cols, blocks, groups; uint8_t *idx; } trits_t;
typedef struct { int64_t len; int64_t *v; } ints_t;

void rt_error(const char *msg);
void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
ints_t *rt_matvec_cpu(const trits_t *w, const ints_t *x);
extern ints_t *(*rt_matvec_hook)(const trits_t *w, const ints_t *x);

#pragma clang diagnostic ignored "-Wc23-extensions"
static const char msl_source[] = {
#embed "metal/matmul.metal"
    , 0};
static const char gemm_source[] = {
#embed "metal/igemm.metal"
    , 0};
static const char attn_source[] = {
#embed "metal/iattn.metal"
    , 0};
static const char head_source[] = {
#embed "metal/ihead.metal"
    , 0};
static const char tmm_source[] = {
#embed "metal/tmm.metal"
    , 0};
static const char mma_source[] = {
#embed "metal/imma.metal"
    , 0};
// the matrix-unit kernels written in tern (tern/gpu/imma.tern, compiled by tern/gpuk_msl.py)
static const char mma_tern_source[] = {
#embed "metal/imma_tern.metal"
    , 0};
// the head kernels written in tern (tern/gpu/ihead.tern)
static const char head_tern_source[] = {
#embed "metal/ihead_tern.metal"
    , 0};
// the attention kernels written in tern (tern/gpu/iattn.tern)
static const char attn_tern_source[] = {
#embed "metal/iattn_tern.metal"
    , 0};
// the tensor @ kernels written in tern (tern/gpu/tmm.tern)
static const char tmm_tern_source[] = {
#embed "metal/tmm_tern.metal"
    , 0};
// the integer GEMM kernels written in tern (tern/gpu/igemm.tern)
static const char gemm_tern_source[] = {
#embed "metal/igemm_tern.metal"
    , 0};
static const char twsum_source[] = {
#embed "metal/twsum.metal"
    , 0};

// ---- device choice

enum { DEV_CPU, DEV_GPU, DEV_AUTO };
// auto: the GPU when rows * cols * T reaches this (see the benchmark in tern/README.md)
#define AUTO_MIN_WORK ((int64_t)1 << 25)

static int device_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *s = getenv("TERN_DEVICE");
        if (!s || !*s || !strcmp(s, "cpu")) mode = DEV_CPU;
        else if (!strcmp(s, "gpu")) mode = DEV_GPU;
        else if (!strcmp(s, "auto")) mode = DEV_AUTO;
        else rt_error("TERN_DEVICE must be cpu, gpu or auto");
    }
    return mode;
}

static char errbuf[256];
static void fail(const char *fmt, long long a, long long b, long long c) {
    snprintf(errbuf, sizeof errbuf, fmt, a, b, c);
    rt_error(errbuf);
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

// Waiting for a command buffer: poll its status (up to TERN_GPU_SPIN_US, default 20000 us) before
// blocking. A blocked thread is woken by the OS when the GPU finishes, which on a machine whose cores
// are all busy can take a scheduling quantum or more, often longer than the GPU work itself; polling
// keeps the (otherwise idle) thread on its core. TERN_GPU_SPIN_US=0 blocks at once.
void rt_gpu_fail_check(void);

void rt_metal_wait(id<MTLCommandBuffer> cb) {
    static int64_t spin_ns = -1;
    if (spin_ns < 0) {
        const char *e = getenv("TERN_GPU_SPIN_US");
        spin_ns = (e && *e ? strtoll(e, NULL, 10) : 20000) * 1000;
    }
    if (spin_ns > 0) {
        int64_t t0 = now_ns();
        while (cb.status < MTLCommandBufferStatusCompleted)
            if (now_ns() - t0 > spin_ns) break;
    }
    [cb waitUntilCompleted];
    rt_gpu_fail_check();
}

// gpu_fail in the runtime's kernels written in tern (tern/gpu/*.tern; docs/LANGUAGE.md §32): their status words
// (bit 31 of word 0: some thread called gpu_fail, word 3: the largest code), bound at buffer index 30 of every
// dispatch of those kernels and read after every wait. A broken precondition there is an error, never a fallback.
static id<MTLBuffer> fail_words;
static id<MTLDevice> device;

void rt_gpu_fail_bind(id<MTLComputeCommandEncoder> enc) {
    if (!fail_words) fail_words = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    [enc setBuffer:fail_words offset:0 atIndex:30];
}

void rt_gpu_fail_check(void) {
    if (!fail_words) return;
    uint32_t *w = fail_words.contents;
    if (!(w[0] & 0x80000000u)) return;
    char msg[192];
    snprintf(msg, sizeof msg, "gpu kernel of the runtime (tern/gpu/*.tern): gpu_fail(%u) (a broken precondition: no exact "
             "result)", w[3]);
    w[0] = w[3] = 0;
    rt_error(msg);
}

// ---- lazy Metal setup

// kernel instances (tern/metal/matmul.metal): tokens per thread, token slices, row blocks
// per threadgroup, K slices per threadgroup
typedef struct { const char *name; int tt, ts, rb, ks; } mm_config;
static const mm_config CONFIGS[] = {
    {"mm_1_1_1_16", 1, 1, 1, 16}, {"mm_1_4_1_4", 1, 4, 1, 4}, {"mm_2_8_1_2", 2, 8, 1, 2},
    {"mm_4_8_1_1", 4, 8, 1, 1},   {"mm_8_4_4_1", 8, 4, 4, 1}, {"mm_8_4_2_1", 8, 4, 2, 1},
    {"mm_16_2_4_1", 16, 2, 4, 1}, {"mm_4_4_1_2", 4, 4, 1, 2}, {"mm_8_4_1_1", 8, 4, 1, 1},
};
#define NCONFIGS (int)(sizeof CONFIGS / sizeof CONFIGS[0])

static int metal_state;  // 0 not tried, 1 ready, -1 unavailable
static int metal_log;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> mm_pso[NCONFIGS], transpose_pso, gemm_pso[6], attn_pso[2][3],
    head_pso[6], mma_pso[13], tmm_pso[5], tw_pso[8];  // tw: take_wsum, scatter_wadd for 1 / 2 / 4 / 8-byte tables  // tmm: [a int8 / int64][b int8 / int64], then the split sum; mma: to_half, trits, i64, rs, i64_km, part_km, sum, rs_res, rs_glu, er, qe_rows, qe_global, qe_quant; head: logits int32, logits int64, loss, backward (int8 B, int64 B), split sums  // attention: [hd <= 64, hd <= 128][fwd, rows, cols]
static id<MTLBuffer> bad_flag, idx_t_scratch;  // int8 check flag; transposed weights (grow-only)
static size_t page_size;

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) {
        snprintf(errbuf, sizeof errbuf, "metal: cannot build pipeline %s: %s", name,
                 err ? err.localizedDescription.UTF8String : "no such function");
        rt_error(errbuf);
    }
    return p;
}

// TERN_NO_GPU=1: act as if there were no Metal device (every GPU path takes its CPU fallback), so test runs leave
// the GPU to other jobs (tests/conftest.py). Also read by tern/rt_gpu_lang.m.
int rt_no_gpu(void) {
    const char *e = getenv("TERN_NO_GPU");
    return e && !strcmp(e, "1");
}

static int metal_ready(void) {
    if (metal_state) return metal_state > 0;
    @autoreleasepool {
        int64_t t0 = now_ns();
        metal_log = getenv("TERN_METAL_LOG") && *getenv("TERN_METAL_LOG") == '1';
        page_size = (size_t)getpagesize();
        device = rt_no_gpu() ? nil : MTLCreateSystemDefaultDevice();
        if (!device) {
            metal_state = -1;
            return 0;
        }
        queue = [device newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:msl_source]
                                                  options:opts
                                                    error:&err];
        if (!lib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            rt_error("metal: cannot compile tern/metal/matmul.metal");
        }
        for (int i = 0; i < NCONFIGS; i++) mm_pso[i] = pipeline(lib, CONFIGS[i].name);
        transpose_pso = pipeline(lib, "transpose_idx");
        id<MTLLibrary> glib = [device newLibraryWithSource:[NSString stringWithUTF8String:gemm_source]
                                                   options:opts
                                                     error:&err];
        if (!glib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            rt_error("metal: cannot compile tern/metal/igemm.metal");
        }
        gemm_pso[0] = pipeline(glib, "gemm_i8");
        gemm_pso[1] = pipeline(glib, "gemm_i8_b8");
        gemm_pso[2] = pipeline(glib, "gemm_s_b8");
        gemm_pso[3] = pipeline(glib, "gemm_s");
        gemm_pso[4] = pipeline(glib, "gemm_s_b8_g");
        gemm_pso[5] = pipeline(glib, "gemm_s_g");
        const char *gwhich = getenv("TERN_GPU_KERNELS");
        if (!(gwhich && !strcmp(gwhich, "metal"))) {  // the same kernels written in tern (tern/gpu/igemm.tern)
            MTLCompileOptions *topts = [MTLCompileOptions new];
            topts.mathMode = MTLMathModeSafe;
            id<MTLLibrary> tl = [device newLibraryWithSource:[NSString stringWithUTF8String:gemm_tern_source]
                                                     options:topts
                                                       error:&err];
            if (!tl) {
                fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
                rt_error("metal: cannot compile tern/metal/igemm_tern.metal");
            }
            static const char *gnames[6] = {"gemm_i8", "gemm_i8_b8", "gemm_s_b8", "gemm_s", "gemm_s_b8_g", "gemm_s_g"};
            for (int k = 0; k < 6; k++) gemm_pso[k] = pipeline(tl, gnames[k]);
            if (metal_log) fprintf(stderr, "tern: the integer GEMM kernels from tern/gpu/igemm.tern\n");
        }
        id<MTLLibrary> alib = [device newLibraryWithSource:[NSString stringWithUTF8String:attn_source]
                                                   options:opts
                                                     error:&err];
        if (!alib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            rt_error("metal: cannot compile tern/metal/iattn.metal");
        }
        for (int i = 0; i < 2; i++) {
            static const char *names[2][3] = {{"attn_fwd_64", "attn_rows_64", "attn_cols_64"},
                                              {"attn_fwd_128", "attn_rows_128", "attn_cols_128"}};
            for (int k = 0; k < 3; k++) attn_pso[i][k] = pipeline(alib, names[i][k]);
        }
        const char *awhich = getenv("TERN_GPU_KERNELS");
        if (!(awhich && !strcmp(awhich, "metal"))) {  // the same kernels written in tern (tern/gpu/iattn.tern)
            MTLCompileOptions *topts = [MTLCompileOptions new];
            topts.mathMode = MTLMathModeSafe;
            id<MTLLibrary> tl = [device newLibraryWithSource:[NSString stringWithUTF8String:attn_tern_source]
                                                     options:topts
                                                       error:&err];
            if (!tl) {
                fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
                rt_error("metal: cannot compile tern/metal/iattn_tern.metal");
            }
            static const char *tnames[2][3] = {{"attn_fwd_64", "attn_rows_64", "attn_cols_64"},
                                               {"attn_fwd_128", "attn_rows_128", "attn_cols_128"}};
            for (int i = 0; i < 2; i++)
                for (int k = 0; k < 3; k++) attn_pso[i][k] = pipeline(tl, tnames[i][k]);
            if (metal_log) fprintf(stderr, "tern: the attention kernels from tern/gpu/iattn.tern\n");
        }
        id<MTLLibrary> hlib = [device newLibraryWithSource:[NSString stringWithUTF8String:head_source]
                                                   options:opts
                                                     error:&err];
        if (!hlib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            rt_error("metal: cannot compile tern/metal/ihead.metal");
        }
        head_pso[0] = pipeline(hlib, "head_logits_i32");
        head_pso[1] = pipeline(hlib, "head_logits_i64");
        head_pso[2] = pipeline(hlib, "head_loss");
        head_pso[3] = pipeline(hlib, "head_bwd_b8");
        head_pso[4] = pipeline(hlib, "head_bwd_b64");
        head_pso[5] = pipeline(hlib, "head_sum");
        const char *hwhich = getenv("TERN_GPU_KERNELS");
        // the same kernels written in tern (tern/gpu/ihead.tern): with TERN_GPU_KERNELS=tern only, for now (the
        // head backward is ~10% slower than the hand-written one: docs/gpu_training.md "Kernels written in tern")
        if (hwhich && !strcmp(hwhich, "tern")) {
            MTLCompileOptions *topts = [MTLCompileOptions new];
            topts.mathMode = MTLMathModeSafe;
            id<MTLLibrary> tl = [device newLibraryWithSource:[NSString stringWithUTF8String:head_tern_source]
                                                     options:topts
                                                       error:&err];
            if (!tl) {
                fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
                rt_error("metal: cannot compile tern/metal/ihead_tern.metal");
            }
            static const char *hnames[6] = {"head_logits_i32", "head_logits_i64", "head_loss", "head_bwd_b8",
                                            "head_bwd_b64", "head_sum"};
            for (int k = 0; k < 6; k++) head_pso[k] = pipeline(tl, hnames[k]);
            if (metal_log) fprintf(stderr, "tern: the head kernels from tern/gpu/ihead.tern\n");
        }
        id<MTLLibrary> tlib = [device newLibraryWithSource:[NSString stringWithUTF8String:tmm_source]
                                                   options:opts
                                                     error:&err];
        if (!tlib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            rt_error("metal: cannot compile tern/metal/tmm.metal");
        }
        tmm_pso[0] = pipeline(tlib, "tmm_8_8");
        tmm_pso[1] = pipeline(tlib, "tmm_8_64");
        tmm_pso[2] = pipeline(tlib, "tmm_64_8");
        tmm_pso[3] = pipeline(tlib, "tmm_64_64");
        tmm_pso[4] = pipeline(tlib, "tmm_sum");
        const char *mwhich = getenv("TERN_GPU_KERNELS");
        if (!(mwhich && !strcmp(mwhich, "metal"))) {  // the same kernels written in tern (tern/gpu/tmm.tern)
            MTLCompileOptions *topts = [MTLCompileOptions new];
            topts.mathMode = MTLMathModeSafe;
            id<MTLLibrary> tl = [device newLibraryWithSource:[NSString stringWithUTF8String:tmm_tern_source]
                                                     options:topts
                                                       error:&err];
            if (!tl) {
                fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
                rt_error("metal: cannot compile tern/metal/tmm_tern.metal");
            }
            static const char *mnames[5] = {"tmm_8_8", "tmm_8_64", "tmm_64_8", "tmm_64_64", "tmm_sum"};
            for (int k = 0; k < 5; k++) tmm_pso[k] = pipeline(tl, mnames[k]);
            if (metal_log) fprintf(stderr, "tern: the tensor @ kernels from tern/gpu/tmm.tern\n");
        }
        id<MTLLibrary> mlib = [device newLibraryWithSource:[NSString stringWithUTF8String:mma_source]
                                                   options:opts
                                                     error:&err];
        if (!mlib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            rt_error("metal: cannot compile tern/metal/imma.metal");
        }
        static const char *mma_names[13] = {"mma_to_half", "mma_trits", "mma_i64", "mma_rs", "mma_i64_km",
                                            "mma_part_km", "mma_sum", "mma_rs_res", "mma_rs_glu", "mma_er",
                                            "qe_rows", "qe_global", "qe_quant"};
        for (int i = 0; i < 13; i++) mma_pso[i] = pipeline(mlib, mma_names[i]);
        // the same kernels written in tern (tern/gpu/imma.tern): the default;
        // TERN_GPU_KERNELS=metal keeps the hand-written ones (same names, bindings and bits)
        const char *which = getenv("TERN_GPU_KERNELS");
        if (!(which && !strcmp(which, "metal"))) {
            MTLCompileOptions *topts = [MTLCompileOptions new];
            topts.mathMode = MTLMathModeSafe;
            id<MTLLibrary> tl = [device newLibraryWithSource:[NSString stringWithUTF8String:mma_tern_source]
                                                     options:topts
                                                       error:&err];
            if (!tl) {
                fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
                rt_error("metal: cannot compile tern/metal/imma_tern.metal");
            }
            for (int i = 0; i < 13; i++) mma_pso[i] = pipeline(tl, mma_names[i]);
            if (metal_log) fprintf(stderr, "tern: the matrix-unit kernels from tern/gpu/imma.tern\n");
        }
        id<MTLLibrary> wlib = [device newLibraryWithSource:[NSString stringWithUTF8String:twsum_source]
                                                   options:opts
                                                     error:&err];
        if (!wlib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            rt_error("metal: cannot compile tern/metal/twsum.metal");
        }
        static const char *tw_names[8] = {"take_wsum_8", "take_wsum_16", "take_wsum_32", "take_wsum_64",
                                          "scatter_wadd_8", "scatter_wadd_16", "scatter_wadd_32", "scatter_wadd_64"};
        for (int i = 0; i < 8; i++) tw_pso[i] = pipeline(wlib, tw_names[i]);
        bad_flag = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        metal_state = 1;
        if (metal_log)
            fprintf(stderr, "tern: metal ready on %s in %.1f ms\n", device.name.UTF8String,
                    (now_ns() - t0) / 1e6);
    }
    return 1;
}

#include "rt_gpu_batch.h"
id<MTLCommandBuffer> rt_batch_cb_peek(void);
id<MTLComputeCommandEncoder> rt_batch_encoder(void);
id<MTLComputeCommandEncoder> rt_batch_enc_peek(void);
void rt_batch_sync(void);

int rt_metal_ready(void) { return metal_ready(); }
id<MTLDevice> rt_metal_device(void) { return device; }
id<MTLCommandQueue> rt_metal_queue(void) { return queue; }
int rt_metal_device_mode(void) { return device_mode(); }

// GPU batches (tern/rt_gpu_batch.m): the batch-aware entry points (ihead, head_bwd, attention, the
// matrix-unit products and the fused epilogues) take the batch's command buffer and encoder when a batch
// is open, bind the current op's status slot for their flags and saturations, and return without
// waiting (flags 0: errors are raised at the sync). Every other GPU call finishes the batch first.
int rt_batch_armed(void);
static id<MTLCommandBuffer> cb_new(void) {  // batch-aware: queued when the caller opened a batch op
    if (rt_batch_armed()) return rt_batch_cb();
    rt_batch_sync();
    return [queue commandBuffer];
}
static id<MTLCommandBuffer> cb_plain(void) {  // not batch-aware: queued work first
    rt_batch_sync();
    return [queue commandBuffer];
}
static int batched(id<MTLCommandBuffer> cb) { return cb && cb == rt_batch_cb_peek(); }
static id<MTLComputeCommandEncoder> enc_new(id<MTLCommandBuffer> cb) {
    return batched(cb) ? rt_batch_encoder() : [cb computeCommandEncoder];
}
static void enc_done(id<MTLComputeCommandEncoder> enc) {
    if (enc != rt_batch_enc_peek()) [enc endEncoding];
}
// a flag (word 0) or saturation counter (word 1) at index i: the op's slot in a batch, else `own`
static void bind_flag(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> own, NSUInteger i, int word) {
    if (enc && rt_batch_enc_peek() == enc) {
        NSUInteger o;
        id<MTLBuffer> b = rt_batch_slot(&o);
        [enc setBuffer:b offset:o + 4 * (NSUInteger)word atIndex:i];
    } else {
        [enc setBuffer:own offset:0 atIndex:i];
    }
}

static void need_gpu(const char *what) {
    if (!metal_ready()) {
        snprintf(errbuf, sizeof errbuf, "%s: no Metal GPU available", what);
        rt_error(errbuf);
    }
}

// Persistent views of the collector's heap (tern/rt_gc.c, one mmap'd range whose pages are never
// unmapped): window i is a no-copy buffer over [base + i W, base + (i + 2) W), made at its first use
// and kept, so any object of at most W bytes lies inside one window. Making a no-copy buffer costs
// time in proportion to its length (~25 us per MB here: 3-4 ms for a 64 MB tensor and its result,
// per call), more than many of the products themselves; a window costs that once (~15 ms).
void rt_gc_heap(char **base, size_t *len);
#define HEAP_WIN_DEFAULT ((size_t)256 << 20)
static id<MTLBuffer> heap_win[4096];  // covers the 64GiB reserved heap at a 16MiB stride
static pthread_mutex_t heap_win_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t heap_win_once = PTHREAD_ONCE_INIT;
static size_t heap_win_stride = HEAP_WIN_DEFAULT;
static size_t heap_win_bytes, heap_win_count;
static int heap_win_trace;

static void init_heap_window(void) {
    const char *option = getenv("TERN_METAL_HEAP_WINDOW_MB");
    if (option && *option) {
        char *end = NULL;
        long mb = strtol(option, &end, 10);
        if (*end || mb < 16 || mb > 256 || (mb & (mb - 1)))
            rt_error("TERN_METAL_HEAP_WINDOW_MB must be a power of two from 16 through 256");
        heap_win_stride = (size_t)mb << 20;
    }
    const char *trace = getenv("TERN_METAL_HEAP_TRACE");
    heap_win_trace = trace && !strcmp(trace, "1");
}

static size_t heap_window_stride(void) {
    pthread_once(&heap_win_once, init_heap_window);
    return heap_win_stride;
}

static id<MTLBuffer> heap_view(const void *p, size_t n, NSUInteger *off) {
    char *base;
    size_t len;
    rt_gc_heap(&base, &len);
    uintptr_t q = (uintptr_t)p, hb = (uintptr_t)base;
    size_t stride = heap_window_stride();
    if (!base || q < hb || q - hb > len || n > stride || n > len - (q - hb)) return nil;
    size_t offset = q - hb, i = offset / stride, start = i * stride;
    if (i >= sizeof heap_win / sizeof heap_win[0]) return nil;
    size_t wl = len - start;
    if (wl > 2 * stride) wl = 2 * stride;
    if (offset - start > wl || n > wl - (offset - start)) return nil;
    pthread_mutex_lock(&heap_win_lock);
    id<MTLBuffer> b = heap_win[i];
    if (!b) {
        int64_t t0 = now_ns();
        b = heap_win[i] = [device newBufferWithBytesNoCopy:base + start
                                                    length:wl
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
        if (metal_log) fprintf(stderr, "tern: GPU view of heap window %zu in %.1f ms\n", i, (now_ns() - t0) / 1e6);
        if (heap_win_trace && b) {
            heap_win_count++;
            heap_win_bytes += wl;
            if (heap_win_count <= 128)
                fprintf(stderr, "tern: Metal heap window stride=%zu index=%zu length=%zu retained_windows=%zu retained_window_bytes=%zu device_allocated_bytes=%llu\n",
                        stride, i, wl, heap_win_count, heap_win_bytes,
                        [device respondsToSelector:@selector(currentAllocatedSize)] ? (unsigned long long)device.currentAllocatedSize : 0);
        }
    }
    pthread_mutex_unlock(&heap_win_lock);
    if (!b) return nil;
    *off = (NSUInteger)(offset - start);
    return b;
}

typedef struct {
    const char *kernel, *argument;
    int argument_length, rank;
    const int64_t *shape;
} mapping_diagnostic_t;
static id<MTLBuffer> view_described(const void *p, size_t n, NSUInteger *off, const mapping_diagnostic_t *diagnostic);
static id<MTLBuffer> view(const void *p, size_t n, NSUInteger *off);
id<MTLBuffer> rt_metal_view(const void *p, size_t n, NSUInteger *off) { return view(p, n, off); }
// Only enrich a mapping failure; binding/allocation and successful execution are unchanged.
id<MTLBuffer> rt_metal_view_named(const void *p, size_t n, NSUInteger *off, const char *kernel,
                                const char *argument, int argument_length, int rank, const int64_t *shape) {
    mapping_diagnostic_t diagnostic = {kernel, argument, argument_length, rank, shape};
    return view_described(p, n, off, &diagnostic);
}

// for tern/rt_gpu_lang.m (the same system device): a heap window holding [p, p + n), or NULL
void *rt_metal_heap_view(const void *p, size_t n, size_t *off) {
    if (!device && metal_state >= 0 && !rt_no_gpu()) device = MTLCreateSystemDefaultDevice();  // no kernel libraries needed
    if (!device) return NULL;
    NSUInteger o = 0;
    id<MTLBuffer> b = heap_view(p, n, &o);
    *off = o;
    return (__bridge void *)b;
}

// A no-copy view of the whole pages around [p, p + n); *off = p's offset in it.
// In a GPU batch, views of memory outside the heap (model weights) are reused for the same range until
// the sync: one buffer object per range, so Metal's tracking orders the queued kernels that use it
// across command buffers (an update of the weights after a product that reads them).
static uintptr_t vc_base[256], vc_end[256];
static NSMutableArray *vc_bufs;
static int vc_n;
void rt_metal_views_reset(void) {
    vc_n = 0;
    [vc_bufs removeAllObjects];
}

static id<MTLBuffer> view(const void *p, size_t n, NSUInteger *off) {
    return view_described(p, n, off, NULL);
}
static id<MTLBuffer> view_described(const void *p, size_t n, NSUInteger *off, const mapping_diagnostic_t *diagnostic) {
    rt_batch_keep(p);
    id<MTLBuffer> w = heap_view(p, n, off);
    if (w) return w;
    uintptr_t base = (uintptr_t)p & ~(uintptr_t)(page_size - 1);
    uintptr_t end = ((uintptr_t)p + (n ? n : 1) + page_size - 1) & ~(uintptr_t)(page_size - 1);
    *off = (uintptr_t)p - base;
    int cache = rt_batch_on();
    if (cache)
        for (int i = 0; i < vc_n; i++)
            if (vc_base[i] == base && vc_end[i] == end) return vc_bufs[(NSUInteger)i];
    id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)base
                                                length:end - base
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    if (!b) {
        char *heap_base; size_t heap_length;
        rt_gc_heap(&heap_base, &heap_length);
        uintptr_t q = (uintptr_t)p, hb = (uintptr_t)heap_base;
        int resident = heap_base && q >= hb && q - hb <= heap_length && n <= heap_length - (q - hb);
        size_t stride = heap_window_stride();
        int crosses = resident && n && (q - hb) / stride != (q - hb + n - 1) / stride;
        fprintf(stderr, "metal: mapping failure tensor kernel=%s argument=%.*s shape=[",
                diagnostic ? diagnostic->kernel : "unknown", diagnostic ? diagnostic->argument_length : 7,
                diagnostic ? diagnostic->argument : "unknown");
        if (diagnostic) for (int i = 0; i < diagnostic->rank && i < 6; i++)
            fprintf(stderr, "%s%lld", i ? "," : "", (long long)diagnostic->shape[i]);
        fprintf(stderr, "] base=%p end=%p bytes=%zu map_length=%zu offset=%zu heap_resident=%d cross_window=%d heap_window=%zu max_buffer_length=%llu",
                (void *)base, (void *)end, n, (size_t)(end - base), (size_t)*off, resident, crosses,
                stride, (unsigned long long)device.maxBufferLength);
        if ([device respondsToSelector:@selector(currentAllocatedSize)])
            fprintf(stderr, " current_allocated_size=%llu", (unsigned long long)device.currentAllocatedSize);
        if ([device respondsToSelector:@selector(recommendedMaxWorkingSetSize)])
            fprintf(stderr, " recommended_max_working_set_size=%llu", (unsigned long long)device.recommendedMaxWorkingSetSize);
        fputc('\n', stderr);
        rt_error("metal: cannot map memory for the GPU");
    }
    if (cache && vc_n < 256) {
        if (!vc_bufs) vc_bufs = [NSMutableArray new];
        vc_base[vc_n] = base, vc_end[vc_n] = end, vc_n++;
        [vc_bufs addObject:b];
    }
    return b;
}

// ---- shapes and results

static ints_t *ints_new(int64_t len) {
    ints_t *y = rt_alloc_atomic(sizeof *y + sizeof(int64_t) * (len ? len : 1));  // header and data
    y->len = len;
    y->v = (int64_t *)(y + 1);
    return y;
}

// tokens in an ints of length len that holds T vectors of n values each
static int64_t tokens(const char *what, int64_t len, int64_t n, const trits_t *w) {
    if (n <= 0 || len % n)
        fail(what, w->rows, w->cols, len);
    // int32 accumulators: |sum| <= n * 128
    if (n > ((int64_t)1 << 23)) rt_error("matmul: matrix too large for 32-bit accumulators");
    return len / n;
}

#define MMA_MIN_T 32  // matmul / matmul_t: fewer tokens keep the mm_* kernels (built for small T)

#define FWD_SHAPE "matmul: (%lld, %lld) matrix with ints of length %lld (need a multiple of the column count)"
#define BWD_SHAPE "matmul_t: (%lld, %lld) matrix with ints of length %lld (need a multiple of the row count)"

// by sweeping TERN_METAL_CONFIG over 768x768, 2048x768, 768x2048 at T = 1, 16, 512: few
// tokens want a K split inside the threadgroup (more threads per row), many want 8 tokens
// per thread (each table lookup reads 16 contiguous bytes)
static int pick_config(int64_t T) {
    if (T <= 1) return 0;
    if (T <= 4) return 1;
    if (T <= 16) return 7;
    return 8;
}

// Y (T x rows) = idx (rows x cols, in the CPU layout) applied to X (T x cols); idx_buf
// may already hold the weights (transposed product). Enqueued on cb.
static void encode_mm(id<MTLCommandBuffer> cb, id<MTLBuffer> idx_buf, NSUInteger idx_off, int64_t rows,
                      int64_t cols, int64_t blocks, int64_t groups, const ints_t *x, ints_t *y, int64_t T) {
    NSUInteger x_off, y_off;
    id<MTLBuffer> xb = view(x->v, sizeof(int64_t) * x->len, &x_off);
    id<MTLBuffer> yb = view(y->v, sizeof(int64_t) * y->len, &y_off);
    int ci = getenv("TERN_METAL_CONFIG") ? atoi(getenv("TERN_METAL_CONFIG")) : pick_config(T);
    if (ci < 0 || ci >= NCONFIGS) ci = pick_config(T);
    const mm_config *c = &CONFIGS[ci];
    struct { uint32_t rows, cols, blocks, groups, T; } p = {
        (uint32_t)rows, (uint32_t)cols, (uint32_t)blocks, (uint32_t)groups, (uint32_t)T};
    id<MTLComputeCommandEncoder> enc = enc_new(cb);
    [enc setComputePipelineState:mm_pso[ci]];
    rt_gpu_fail_bind(enc);
    [enc setBuffer:idx_buf offset:idx_off atIndex:0];
    [enc setBuffer:xb offset:x_off atIndex:1];
    [enc setBuffer:yb offset:y_off atIndex:2];
    [enc setBuffer:bad_flag offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    int64_t tok = (int64_t)c->tt * c->ts;
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((blocks + c->rb - 1) / c->rb), (NSUInteger)((T + tok - 1) / tok), 1)
        threadsPerThreadgroup:MTLSizeMake(64 * (NSUInteger)(c->ts * c->ks), 1, 1)];
    enc_done(enc);
}

static void run(id<MTLCommandBuffer> cb, const char *what, int64_t t0) {
    if (batched(cb)) return;
    *(volatile uint32_t *)bad_flag.contents = 0;
    int64_t t1 = now_ns();
    [cb commit];
    rt_metal_wait(cb);
    if (cb.status != MTLCommandBufferStatusCompleted) {
        snprintf(errbuf, sizeof errbuf, "%s: GPU command failed: %s", what, cb.error.localizedDescription.UTF8String);
        rt_error(errbuf);
    }
    if (*(volatile uint32_t *)bad_flag.contents) {
        snprintf(errbuf, sizeof errbuf, "%s: activations must be int8", what);
        rt_error(errbuf);
    }
    if (metal_log)
        fprintf(stderr, "tern: %s %.1f us (encode %.1f us, GPU %.1f us)\n", what, (now_ns() - t0) / 1e3,
                (t1 - t0) / 1e3, (cb.GPUEndTime - cb.GPUStartTime) * 1e6);
}

// ---- take_wsum / scatter_wadd (tern/metal/twsum.metal): the triadic memory's sparse read and write,
// called by tern/rt_tensor.c with dense operands (es: the table's element size, 1 / 2 / 4 / 8 bytes).
// 0 when not taken (no Metal, sizes past the kernels' 32-bit grid); then the CPU computes them.

static int tw_slot(int64_t es) { return es == 1 ? 0 : es == 2 ? 1 : es == 4 ? 2 : 3; }

int rt_take_wsum_gpu(const void *tab, int64_t es, int64_t R, const int64_t *idx, const int64_t *w, int64_t B,
                     int64_t K, int64_t N, int64_t *out) {
    const int64_t lim = (int64_t)1 << 31;
    if (B >= lim || K >= lim || N >= lim || !metal_ready()) return 0;
    @autoreleasepool {
        int64_t t0 = now_ns();
        struct { uint32_t B, K, N, pad; } p = {(uint32_t)B, (uint32_t)K, (uint32_t)N, 0};
        NSUInteger o0, o1, o2, o3;
        id<MTLBuffer> tb = view(tab, (size_t)(es * R * N), &o0), ib = view(idx, sizeof(int64_t) * (size_t)(B * K), &o1);
        id<MTLBuffer> wb = view(w, sizeof(int64_t) * (size_t)(B * K), &o2), ob = view(out, sizeof(int64_t) * (size_t)(B * N), &o3);
        id<MTLCommandBuffer> cb = cb_plain();
        id<MTLComputeCommandEncoder> enc = enc_new(cb);
        [enc setComputePipelineState:tw_pso[tw_slot(es)]];
        rt_gpu_fail_bind(enc);
        [enc setBuffer:tb offset:o0 atIndex:0];
        [enc setBuffer:ib offset:o1 atIndex:1];
        [enc setBuffer:wb offset:o2 atIndex:2];
        [enc setBuffer:ob offset:o3 atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)B, 1)
            threadsPerThreadgroup:MTLSizeMake(N < 256 ? (NSUInteger)N : 256, 1, 1)];
        enc_done(enc);
        char what[96] = "take_wsum";
        if (metal_log) snprintf(what, sizeof what, "take_wsum (%lld, %lld) x %lld", (long long)B, (long long)K, (long long)N);
        run(cb, what, t0);
    }
    return 1;
}

int rt_scatter_wadd_gpu(void *o, int64_t es, int64_t R, const int64_t *rows, const int64_t *start, const int64_t *pair,
                        int64_t U, const int64_t *w, const int64_t *src, int64_t B, int64_t K, int64_t N, int64_t lo,
                        int64_t hi) {
    const int64_t lim = (int64_t)1 << 31;
    if (U >= lim || K >= lim || N >= lim || !metal_ready()) return 0;
    @autoreleasepool {
        int64_t t0 = now_ns();
        struct { uint32_t U, K, N, pad; int64_t lo, hi; } p = {(uint32_t)U, (uint32_t)K, (uint32_t)N, 0, lo, hi};
        NSUInteger o0, o1, o2, o3, o4, o5;
        id<MTLBuffer> ob = view(o, (size_t)(es * R * N), &o0), rb = view(rows, sizeof(int64_t) * (size_t)U, &o1);
        id<MTLBuffer> sb = view(start, sizeof(int64_t) * (size_t)(U + 1), &o2), pb = view(pair, sizeof(int64_t) * (size_t)(B * K), &o3);
        id<MTLBuffer> wb = view(w, sizeof(int64_t) * (size_t)(B * K), &o4), xb = view(src, sizeof(int64_t) * (size_t)(B * N), &o5);
        id<MTLCommandBuffer> cb = cb_plain();
        id<MTLComputeCommandEncoder> enc = enc_new(cb);
        [enc setComputePipelineState:tw_pso[4 + tw_slot(es)]];
        rt_gpu_fail_bind(enc);
        [enc setBuffer:ob offset:o0 atIndex:0];
        [enc setBuffer:rb offset:o1 atIndex:1];
        [enc setBuffer:sb offset:o2 atIndex:2];
        [enc setBuffer:pb offset:o3 atIndex:3];
        [enc setBuffer:wb offset:o4 atIndex:4];
        [enc setBuffer:xb offset:o5 atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)U, 1)
            threadsPerThreadgroup:MTLSizeMake(N < 256 ? (NSUInteger)N : 256, 1, 1)];
        enc_done(enc);
        char what[96] = "scatter_wadd";
        if (metal_log) snprintf(what, sizeof what, "scatter_wadd %lld rows x %lld", (long long)U, (long long)N);
        run(cb, what, t0);
    }
    return 1;
}

// ---- GPU builtins

int rt_tmm_gpu(const trits_t *w, const int64_t *x, int64_t T, int trans, int lo, int64_t *y, const void *rs);

// the matrix-unit kernels for T >= MMA_MIN_T; 0 when not taken
static int matmul_mma(const trits_t *w, const ints_t *x, int64_t T, int trans, ints_t *y, const char *what) {
    if (T < MMA_MIN_T) return 0;
    int f = rt_tmm_gpu(w, x->v, T, trans, -128, y->v, NULL);
    if (f < 0) return 0;
    if (f & 1) {
        snprintf(errbuf, sizeof errbuf, "%s: activations must be int8", what);
        rt_error(errbuf);
    }
    return 1;
}

static ints_t *matmul_gpu(const trits_t *w, const ints_t *x, const char *what) {
    int64_t T = tokens(FWD_SHAPE, x->len, w->cols, w);
    need_gpu(what);
    ints_t *y = ints_new(T * w->rows);
    if (!y->len || matmul_mma(w, x, T, 0, y, what)) return y;
    @autoreleasepool {
        int64_t t0 = now_ns();
        NSUInteger off;
        id<MTLBuffer> wb = view(w->idx, (size_t)(w->blocks * w->groups * 64), &off);
        id<MTLCommandBuffer> cb = cb_plain();
        encode_mm(cb, wb, off, w->rows, w->cols, w->blocks, w->groups, x, y, T);
        run(cb, what, t0);
    }
    return y;
}

ints_t *rt_matmul_gpu(const trits_t *w, const ints_t *x) { return matmul_gpu(w, x, "matmul"); }

ints_t *rt_matmul_t_gpu(const trits_t *w, const ints_t *e) {
    int64_t T = tokens(BWD_SHAPE, e->len, w->rows, w);
    need_gpu("matmul_t");
    ints_t *y = ints_new(T * w->cols);
    if (!y->len || matmul_mma(w, e, T, 1, y, "matmul_t")) return y;
    @autoreleasepool {
        int64_t t0 = now_ns();
        // W^T in the same layout, built on the GPU into a scratch buffer, then the forward kernel
        int64_t blocks_t = (w->cols + 63) / 64, groups_t = (w->rows + 11) / 12 * 4;
        size_t need = (size_t)(blocks_t * groups_t * 64);
        if (!idx_t_scratch || idx_t_scratch.length < need)
            idx_t_scratch = [device newBufferWithLength:need options:MTLResourceStorageModePrivate];
        NSUInteger off;
        id<MTLBuffer> wb = view(w->idx, (size_t)(w->blocks * w->groups * 64), &off);
        id<MTLCommandBuffer> cb = cb_plain();
        id<MTLComputeCommandEncoder> enc = enc_new(cb);
        struct { uint32_t rows, cols, groups, blocks_t, groups_t; } p = {
            (uint32_t)w->rows, (uint32_t)w->cols, (uint32_t)w->groups, (uint32_t)blocks_t, (uint32_t)groups_t};
        [enc setComputePipelineState:transpose_pso];
        rt_gpu_fail_bind(enc);
        [enc setBuffer:wb offset:off atIndex:0];
        [enc setBuffer:idx_t_scratch offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreads:MTLSizeMake(64, (NSUInteger)(blocks_t * groups_t), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        enc_done(enc);
        encode_mm(cb, idx_t_scratch, 0, w->cols, w->rows, blocks_t, groups_t, e, y, T);
        run(cb, "matmul_t", t0);
    }
    return y;
}

// ---- exact integer GEMM (tern/metal/igemm.metal) for the integer trainer's runtimes

// One product C[m * ldc + n] = sum_k a(m, k) * B[k * sbk + n * sbn], a(m, k) = A[m * sam + k * sak]
// or, with S, rshr(A[...] * S[k], 16). a_n / b_n / c_n / s_n: element counts of the arrays (for
// the buffer views). kind (tern/metal/igemm.metal): 0 gemm_i8 (int8-valued int64 A and B, int32
// accumulation), 1 gemm_i8_b8 (B int8), 2 gemm_s_b8 (scaled A, B int8, int64 accumulation),
// 3 gemm_s (scaled A, int64 B).
typedef struct rt_gemm_job {
    int kind;
    const int64_t *A;
    const void *B;
    const int64_t *S;
    int64_t *C;
    int64_t a_n, b_n, c_n, s_n, M, N, K, sam, sak, sbk, sbn, ldc;
} rt_gemm_job;

static void encode_gemm_pso(id<MTLCommandBuffer> cb, const rt_gemm_job *j, id<MTLComputePipelineState> pso,
                            id<MTLBuffer> flag);
static void encode_gemm(id<MTLCommandBuffer> cb, const rt_gemm_job *j) { encode_gemm_pso(cb, j, gemm_pso[j->kind], nil); }

// a product of tern/metal/igemm.metal's layout with pipeline `pso`; `flag` (if any) at index 5
static void encode_gemm_pso(id<MTLCommandBuffer> cb, const rt_gemm_job *j, id<MTLComputePipelineState> pso,
                            id<MTLBuffer> flag) {
    NSUInteger ao, bo, co;
    id<MTLBuffer> ab = view(j->A, sizeof(int64_t) * (size_t)j->a_n, &ao);
    int b8 = j->kind == 1 || j->kind == 2;
    id<MTLBuffer> bb = view(j->B, (b8 ? 1 : sizeof(int64_t)) * (size_t)j->b_n, &bo);
    id<MTLBuffer> cbuf = view(j->C, sizeof(int64_t) * (size_t)j->c_n, &co);
    struct { uint32_t M, N, K, pad; uint64_t sam, sak, sbk, sbn, ldc; } p = {
        (uint32_t)j->M, (uint32_t)j->N, (uint32_t)j->K, 0,
        (uint64_t)j->sam, (uint64_t)j->sak, (uint64_t)j->sbk, (uint64_t)j->sbn, (uint64_t)j->ldc};
    id<MTLComputeCommandEncoder> enc = enc_new(cb);
    [enc setComputePipelineState:pso];
    rt_gpu_fail_bind(enc);
    if (flag) [enc setBuffer:flag offset:0 atIndex:5];
    else if (batched(cb)) bind_flag(enc, nil, 5, 0);  // the guard of the batched kernels
    else [enc setBuffer:ab offset:ao atIndex:5];      // unused
    [enc setBuffer:ab offset:ao atIndex:0];
    [enc setBuffer:bb offset:bo atIndex:1];
    [enc setBuffer:cbuf offset:co atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    if (j->S) {
        NSUInteger so;
        id<MTLBuffer> sb = view(j->S, sizeof(int64_t) * (size_t)j->s_n, &so);
        [enc setBuffer:sb offset:so atIndex:4];
    } else {
        [enc setBuffer:ab offset:ao atIndex:4];  // unused
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((j->N + 63) / 64), (NSUInteger)((j->M + 63) / 64), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_done(enc);
}

// Run n products in ONE command buffer (one submission, one wait). Returns 0 (and does
// nothing) without a Metal device. Dimensions must fit in 32 bits.
int rt_gemm_gpu(const rt_gemm_job *jobs, int n) {
    if (!metal_ready()) return 0;
    for (int i = 0; i < n; i++)
        if (jobs[i].M >= ((int64_t)1 << 31) || jobs[i].N >= ((int64_t)1 << 31) || jobs[i].K >= ((int64_t)1 << 31))
            rt_error("gemm: matrix too large for the GPU kernel");
    @autoreleasepool {
        int64_t t0 = now_ns();
        id<MTLCommandBuffer> cb = cb_plain();
        for (int i = 0; i < n; i++)
            if (jobs[i].M && jobs[i].N) encode_gemm(cb, &jobs[i]);
        run(cb, n > 1 ? "gemm (batched)" : "gemm", t0);
    }
    return 1;
}

// In a GPU batch: ihead_bwd's int64 products (kinds 2, 3), queued to run only if the float-split kernels
// queued before them in the same op flagged a term too wide (bit 0 of the op's slot).
void rt_gemm_gpu_guarded(const rt_gemm_job *jobs, int n) {
    id<MTLCommandBuffer> cb = rt_batch_cb();
    for (int i = 0; i < n; i++)
        if (jobs[i].M && jobs[i].N) encode_gemm_pso(cb, &jobs[i], gemm_pso[jobs[i].kind + 2], nil);
}

// Several ternary forward products Y_i = W_i X_i (the matmul kernel) in one command buffer.
// Each X_i must be int8-valued (checked by the GPU, as matmul). Y_i are allocated here.
void rt_matmul_gpu_many(const trits_t **w, const ints_t **x, ints_t **y, int n) {
    need_gpu("matmul");
    for (int i = 0; i < n; i++) y[i] = ints_new(tokens(FWD_SHAPE, x[i]->len, w[i]->cols, w[i]) * w[i]->rows);
    @autoreleasepool {
        int64_t t0 = now_ns();
        id<MTLCommandBuffer> cb = cb_plain();
        for (int i = 0; i < n; i++) {
            if (!y[i]->len) continue;
            NSUInteger off;
            id<MTLBuffer> wb = view(w[i]->idx, (size_t)(w[i]->blocks * w[i]->groups * 64), &off);
            encode_mm(cb, wb, off, w[i]->rows, w[i]->cols, w[i]->blocks, w[i]->groups, x[i], y[i],
                      y[i]->len / w[i]->rows);
        }
        run(cb, n > 1 ? "matmul (batched)" : "matmul", t0);
    }
}

// ---- fused causal attention of the integer trainer (tern/metal/iattn.metal)

static id<MTLBuffer> attn_flag, attn_stats, attn_sat;  // range-check flag; (m, S, rd) per row; saturation counts

static id<MTLBuffer> grow(id<MTLBuffer> b, size_t need, MTLResourceOptions opt) {
    return b && b.length >= need ? b : [device newBufferWithLength:(need ? need : 8) options:opt];
}

// Forward (dO == NULL; outputs out, mx, sum) or backward (outputs out = dQ, dK, dV; *nsat += the
// saturations) of B sequences of T rows of width D = H * hd, hd <= ATTN_HDMAX. The ints are used in
// place. Returns 1 when done, 0 without a GPU (or a shape the kernels don't take), -1 when an input
// is outside the range the kernels handle exactly (q, k, v int16, dO int32): the caller then runs
// the CPU code, which raises the forward's error or computes the backward in int64. One command
// buffer for the backward's two kernels.
#define ATTN_HDMAX 128
int rt_iattn_gpu(const int64_t *Q, const int64_t *K, const int64_t *V, const int64_t *dO, int64_t B, int64_t T,
                 int64_t D, int64_t H, int64_t isq, int64_t *out, int64_t *mx, int64_t *sum, int64_t *dK,
                 int64_t *dV, int64_t *nsat) {
    int64_t hd = D / H, N = B * T, len = N * D, nt = (T + 15) / 16;
    if (hd > ATTN_HDMAX || hd <= 0 || len >= ((int64_t)1 << 40) || T >= ((int64_t)1 << 31) || nt * H * B >= ((int64_t)1 << 31) ||
        !metal_ready())
        return 0;
    if (!len) return 1;
    @autoreleasepool {
        int64_t t0 = now_ns();
        int bwd = dO != NULL;
        attn_flag = grow(attn_flag, 4, MTLResourceStorageModeShared);
        *(volatile uint32_t *)attn_flag.contents = 0;
        size_t ntg = (size_t)(nt * H * B);
        id<MTLBuffer> sat = nil;
        if (bwd) {
            attn_stats = grow(attn_stats, sizeof(int64_t) * 3 * (size_t)(N * H), MTLResourceStorageModePrivate);
            if (rt_batch_armed())  // one buffer per queued op: its counts are added at the sync
                sat = [device newBufferWithLength:sizeof(uint32_t) * 2 * ntg options:MTLResourceStorageModeShared];
            else
                sat = attn_sat = grow(attn_sat, sizeof(uint32_t) * 2 * ntg, MTLResourceStorageModeShared);
        }
        size_t bytes = sizeof(int64_t) * (size_t)len;
        NSUInteger qo, ko, vo, oo, o2, o3;
        id<MTLBuffer> qb = view(Q, bytes, &qo), kb = view(K, bytes, &ko), vb = view(V, bytes, &vo);
        id<MTLBuffer> ob = view(out, bytes, &oo);
        struct { uint32_t T, D, H, hd, nt, pad; int64_t isq; } p = {
            (uint32_t)T, (uint32_t)D, (uint32_t)H, (uint32_t)hd, (uint32_t)nt, 0, isq};
        MTLSize grid = MTLSizeMake((NSUInteger)nt, (NSUInteger)H, (NSUInteger)B), tpg = MTLSizeMake(256, 1, 1);
        id<MTLCommandBuffer> cb = cb_new();
        id<MTLComputeCommandEncoder> enc = enc_new(cb);
        [enc setBuffer:qb offset:qo atIndex:0];
        [enc setBuffer:kb offset:ko atIndex:1];
        [enc setBuffer:vb offset:vo atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:7];
        if (!bwd) {
            id<MTLBuffer> mb = view(mx, sizeof(int64_t) * (size_t)(N * H), &o2);
            id<MTLBuffer> sb = view(sum, sizeof(int64_t) * (size_t)(N * H), &o3);
            [enc setComputePipelineState:attn_pso[hd > 64][0]];
            rt_gpu_fail_bind(enc);
            [enc setBuffer:ob offset:oo atIndex:3];
            [enc setBuffer:mb offset:o2 atIndex:4];
            [enc setBuffer:sb offset:o3 atIndex:5];
            bind_flag(enc, attn_flag, 6, 0);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
            enc_done(enc);
        } else {
            NSUInteger go;
            id<MTLBuffer> gb = view(dO, bytes, &go);
            id<MTLBuffer> kgb = view(dK, bytes, &o2), vgb = view(dV, bytes, &o3);
            [enc setComputePipelineState:attn_pso[hd > 64][1]];
            rt_gpu_fail_bind(enc);
            [enc setBuffer:gb offset:go atIndex:3];
            [enc setBuffer:ob offset:oo atIndex:4];
            [enc setBuffer:attn_stats offset:0 atIndex:5];
            bind_flag(enc, attn_flag, 6, 0);
            [enc setBuffer:sat offset:0 atIndex:8];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
            enc_done(enc);
            enc = enc_new(cb);  // runs after the row statistics are written
            [enc setComputePipelineState:attn_pso[hd > 64][2]];
            rt_gpu_fail_bind(enc);
            [enc setBuffer:qb offset:qo atIndex:0];
            [enc setBuffer:kb offset:ko atIndex:1];
            [enc setBuffer:vb offset:vo atIndex:2];
            [enc setBuffer:gb offset:go atIndex:3];
            [enc setBuffer:kgb offset:o2 atIndex:4];
            [enc setBuffer:vgb offset:o3 atIndex:5];
            [enc setBuffer:attn_stats offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof p atIndex:7];
            [enc setBuffer:sat offset:sizeof(uint32_t) * ntg atIndex:8];
            bind_flag(enc, attn_flag, 9, 0);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
            enc_done(enc);
        }
        if (batched(cb)) {
            if (bwd) rt_batch_sat_buffer(sat, 2 * ntg);
            return 1;
        }
        int64_t t1 = now_ns();
        [cb commit];
        rt_metal_wait(cb);
        const char *what = bwd ? "attn_bwd" : "attend";
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(errbuf, sizeof errbuf, "%s: GPU command failed: %s", what, cb.error.localizedDescription.UTF8String);
            rt_error(errbuf);
        }
        int bad = *(volatile uint32_t *)attn_flag.contents != 0;
        if (bwd && !bad) {
            const uint32_t *c = attn_sat.contents;
            int64_t n = 0;
            for (size_t i = 0; i < 2 * ntg; i++) n += c[i];
            *nsat += n;
        }
        if (metal_log)
            fprintf(stderr, "tern: %s %.1f us (encode %.1f us, GPU %.1f us)%s\n", what, (now_ns() - t0) / 1e3,
                    (t1 - t0) / 1e3, (cb.GPUEndTime - cb.GPUStartTime) * 1e6, bad ? " input out of range: CPU" : "");
        return bad ? -1 : 1;
    }
}

// ---- the tied int8 head and the cross-entropy of the integer trainer (tern/metal/ihead.metal)

static id<MTLBuffer> head_scratch, head_flag;  // ihead_loss: int32 logits (grow-only, private); ihead_bwd: flags

// Q (N x D int8-valued int64), E (V x D int8), Es (V), a (N). With `logits`: the int64 logits of
// ihead_seq. Otherwise ihead_loss: the int32 logits stay in a GPU scratch buffer, and the loss
// kernel writes loss, lmx, lsum (N) and dlogits (N x V) for the targets tg (in range, checked by
// the caller); one command buffer. The caller checks Q's int8 range and D < 2^17 (int32 sums).
// Returns 1 when done, 0 without a GPU or for shapes beyond the kernels' 32-bit indices.
int rt_ihead_gpu(const int64_t *Q, const int8_t *E, const int64_t *Es, const int64_t *a, int64_t N, int64_t V,
                 int64_t D, int64_t *logits, const int64_t *tg, int64_t *loss, int64_t *lmx, int64_t *lsum,
                 int64_t *dl) {
    if (N >= ((int64_t)1 << 31) || V >= ((int64_t)1 << 31) || D >= ((int64_t)1 << 17) || V <= 0 || D <= 0 ||
        !metal_ready())
        return 0;
    if (!N) return 1;
    @autoreleasepool {
        int64_t t0 = now_ns();
        NSUInteger qo, eo, so, ao, lo;
        id<MTLBuffer> qb = view(Q, sizeof(int64_t) * (size_t)(N * D), &qo);
        id<MTLBuffer> eb = view(E, (size_t)(V * D), &eo);
        id<MTLBuffer> sb = view(Es, sizeof(int64_t) * (size_t)V, &so);
        id<MTLBuffer> ab = view(a, sizeof(int64_t) * (size_t)N, &ao);
        id<MTLBuffer> lb;
        if (logits) {
            lb = view(logits, sizeof(int64_t) * (size_t)(N * V), &lo);
        } else {
            head_scratch = grow(head_scratch, sizeof(int32_t) * (size_t)(N * V), MTLResourceStorageModePrivate);
            lb = head_scratch, lo = 0;
        }
        struct { uint32_t N, V, D, pad; } p = {(uint32_t)N, (uint32_t)V, (uint32_t)D, 0};
        id<MTLCommandBuffer> cb = cb_new();
        id<MTLComputeCommandEncoder> enc = enc_new(cb);
        [enc setComputePipelineState:head_pso[logits ? 1 : 0]];
        rt_gpu_fail_bind(enc);
        [enc setBuffer:qb offset:qo atIndex:0];
        [enc setBuffer:eb offset:eo atIndex:1];
        [enc setBuffer:sb offset:so atIndex:2];
        [enc setBuffer:ab offset:ao atIndex:3];
        [enc setBuffer:lb offset:lo atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((V + 63) / 64), (NSUInteger)((N + 63) / 64), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_done(enc);
        if (!logits) {
            NSUInteger to, o1, o2, o3, o4;
            size_t nb = sizeof(int64_t) * (size_t)N;
            id<MTLBuffer> tb = view(tg, nb, &to), b1 = view(loss, nb, &o1), b2 = view(lmx, nb, &o2),
                          b3 = view(lsum, nb, &o3), b4 = view(dl, nb * (size_t)V, &o4);
            enc = enc_new(cb);  // after the logits are written
            [enc setComputePipelineState:head_pso[2]];
            rt_gpu_fail_bind(enc);
            [enc setBuffer:lb offset:0 atIndex:0];
            [enc setBuffer:tb offset:to atIndex:1];
            [enc setBuffer:b1 offset:o1 atIndex:2];
            [enc setBuffer:b2 offset:o2 atIndex:3];
            [enc setBuffer:b3 offset:o3 atIndex:4];
            [enc setBuffer:b4 offset:o4 atIndex:5];
            [enc setBytes:&p length:sizeof p atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_done(enc);
        }
        run(cb, logits ? "head_logits" : "head_loss", t0);
    }
    return 1;
}

// ihead_bwd's two products (kinds 2 and 3 of rt_gemm_job: scaled int64 A, int8 / int64 B; C dense,
// ldc = N) with the float-split kernels of tern/metal/ihead.metal, in one command buffer. K is split
// over threadgroups when the output alone has too few tiles to fill the GPU (dh: T x D with D ~ 128),
// the partial sums going to a scratch buffer and summed by head_sum. Returns -1 without a GPU, else
// the kernels' flags: 0 done; bit 0: a scaled term was too wide for the split (the caller reruns the
// int64 kernels, rt_gemm_gpu); bit 1: a dlogit outside int32 (the caller raises).
static id<MTLBuffer> head_parts;
int rt_head_bwd_gpu(const rt_gemm_job *jobs, int n) {
    if (!metal_ready()) return -1;
    for (int i = 0; i < n; i++)
        if (jobs[i].M >= ((int64_t)1 << 31) || jobs[i].N >= ((int64_t)1 << 31) || jobs[i].K >= ((int64_t)1 << 31) ||
            jobs[i].ldc != jobs[i].N || n > 8)
            rt_error("gemm: matrix too large for the GPU kernel");
    @autoreleasepool {
        int64_t t0 = now_ns();
        head_flag = grow(head_flag, 4, MTLResourceStorageModeShared);
        *(volatile uint32_t *)head_flag.contents = 0;
        int64_t splits[8], part_off[8], parts = 0;
        for (int i = 0; i < n; i++) {
            const rt_gemm_job *j = &jobs[i];
            int64_t tiles = ((j->M + 31) / 32) * ((j->N + 127) / 128), slices = (j->K + 15) / 16;
            int64_t z = (1024 + tiles - 1) / tiles;  // ~1024 threadgroups, at least 32 slices each
            if (z > slices / 32) z = slices / 32;
            if (j->M * j->N >= ((int64_t)1 << 31)) z = 1;
            splits[i] = z < 1 ? 1 : z;
            part_off[i] = parts;
            if (splits[i] > 1) parts += splits[i] * j->M * j->N;
        }
        if (parts) head_parts = grow(head_parts, sizeof(int64_t) * (size_t)parts, MTLResourceStorageModePrivate);
        id<MTLCommandBuffer> cb = cb_new();
        for (int i = 0; i < n; i++) {
            const rt_gemm_job *j = &jobs[i];
            if (!j->M || !j->N) continue;
            NSUInteger ao, bo, co, so;
            id<MTLBuffer> ab = view(j->A, sizeof(int64_t) * (size_t)j->a_n, &ao);
            id<MTLBuffer> bb = view(j->B, (j->kind == 2 ? 1 : sizeof(int64_t)) * (size_t)j->b_n, &bo);
            id<MTLBuffer> cbuf = view(j->C, sizeof(int64_t) * (size_t)j->c_n, &co);
            id<MTLBuffer> sb = view(j->S, sizeof(int64_t) * (size_t)j->s_n, &so);
            int64_t z = splits[i], kc = ((j->K + 15) / 16 + z - 1) / z * 16;
            struct { uint32_t M, N, K, kc; uint64_t sam, sak, sbk, sbn, ldc, cz; } p = {
                (uint32_t)j->M, (uint32_t)j->N, (uint32_t)j->K, (uint32_t)kc,
                (uint64_t)j->sam, (uint64_t)j->sak, (uint64_t)j->sbk, (uint64_t)j->sbn, (uint64_t)j->ldc,
                z > 1 ? (uint64_t)(j->M * j->N) : 0};
            id<MTLComputeCommandEncoder> enc = enc_new(cb);
            [enc setComputePipelineState:head_pso[j->kind == 2 ? 3 : 4]];
            rt_gpu_fail_bind(enc);
            [enc setBuffer:ab offset:ao atIndex:0];
            [enc setBuffer:bb offset:bo atIndex:1];
            if (z > 1) [enc setBuffer:head_parts offset:sizeof(int64_t) * (size_t)part_off[i] atIndex:2];
            else [enc setBuffer:cbuf offset:co atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc setBuffer:sb offset:so atIndex:4];
            bind_flag(enc, head_flag, 5, 0);
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((j->N + 127) / 128), (NSUInteger)((j->M + 31) / 32), (NSUInteger)z)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_done(enc);
            if (z > 1) {
                uint32_t q[2] = {(uint32_t)(j->M * j->N), (uint32_t)z};
                enc = enc_new(cb);
                [enc setComputePipelineState:head_pso[5]];
                rt_gpu_fail_bind(enc);
                [enc setBuffer:head_parts offset:sizeof(int64_t) * (size_t)part_off[i] atIndex:0];
                [enc setBuffer:cbuf offset:co atIndex:1];
                [enc setBytes:q length:sizeof q atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(j->M * j->N), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_done(enc);
            }
        }
        if (batched(cb)) return 0;
        run(cb, "head_bwd", t0);
        return (int)*(volatile uint32_t *)head_flag.contents;
    }
}

// ---- tensor `@` (tern/metal/tmm.metal), called by tern/rt_tensor.c t_matmul_gpu

// C (batches x M x N int64, dense) = A @ B with A(z, m, k) = A[offA(z) + m sam + k sak] and B(z, k, n)
// = B[offB(z) + k sbk + n sbn]; a8 / b8: the operand holds int8 (else int64); a_n / b_n: the elements
// each spans (for the buffer views); batch axes bshape (outer first) with strides bsa / bsb.
typedef struct rt_tensor_mm_job {
    int a8, b8;
    const void *A, *B;
    int64_t *C;
    int64_t a_n, b_n, M, N, K, sam, sak, sbk, sbn, nb, bshape[4], bsa[4], bsb[4];
} rt_tensor_mm_job;

static id<MTLBuffer> tmm_parts;

// 1 when done; 0 without a GPU or for sizes beyond the kernel's 32-bit indices (the caller computes it)
int rt_tensor_mm_gpu(const rt_tensor_mm_job *j) {
    int64_t batches = 1;
    for (int64_t d = 0; d < j->nb; d++) batches *= j->bshape[d];
    const int64_t lim = (int64_t)1 << 31;
    if (j->M >= lim || j->N >= lim || j->K >= lim || batches >= lim || j->nb > 4 || !metal_ready()) return 0;
    if (!j->M || !j->N || !batches) return 1;
    @autoreleasepool {
        int64_t t0 = now_ns();
        // split K when the output alone has too few tiles to fill the GPU (>= 32 slices of 16 per split)
        int64_t tiles = (j->M + 63) / 64 * ((j->N + 63) / 64) * batches, slices = (j->K + 15) / 16;
        int64_t z = (512 + tiles - 1) / tiles;
        if (z > slices / 32) z = slices / 32;
        if (z < 1 || j->M * j->N * batches * z >= ((int64_t)1 << 32)) z = 1;
        int64_t kc = (slices + z - 1) / z * 16;
        struct {
            uint32_t M, N, K, kc, splits, nb, pad0, pad1;
            uint64_t sam, sak, sbk, sbn, bshape[4], bsa[4], bsb[4];
        } p = {(uint32_t)j->M, (uint32_t)j->N, (uint32_t)j->K, (uint32_t)kc, (uint32_t)z, (uint32_t)j->nb, 0, 0,
               (uint64_t)j->sam, (uint64_t)j->sak, (uint64_t)j->sbk, (uint64_t)j->sbn, {0}, {0}, {0}};
        for (int64_t d = 0; d < j->nb; d++)
            p.bshape[d] = (uint64_t)j->bshape[d], p.bsa[d] = (uint64_t)j->bsa[d], p.bsb[d] = (uint64_t)j->bsb[d];
        NSUInteger ao, bo, co;
        id<MTLBuffer> ab = view(j->A, (j->a8 ? 1 : 8) * (size_t)j->a_n, &ao);
        id<MTLBuffer> bb = view(j->B, (j->b8 ? 1 : 8) * (size_t)j->b_n, &bo);
        id<MTLBuffer> cbuf = view(j->C, sizeof(int64_t) * (size_t)(j->M * j->N * batches), &co);
        if (z > 1) tmm_parts = grow(tmm_parts, sizeof(int64_t) * (size_t)(j->M * j->N * batches * z), MTLResourceStorageModePrivate);
        id<MTLCommandBuffer> cb = cb_plain();
        id<MTLComputeCommandEncoder> enc = enc_new(cb);
        [enc setComputePipelineState:tmm_pso[(j->a8 ? 0 : 2) + (j->b8 ? 0 : 1)]];
        rt_gpu_fail_bind(enc);
        [enc setBuffer:ab offset:ao atIndex:0];
        [enc setBuffer:bb offset:bo atIndex:1];
        if (z > 1) [enc setBuffer:tmm_parts offset:0 atIndex:2];
        else [enc setBuffer:cbuf offset:co atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((j->N + 63) / 64), (NSUInteger)((j->M + 63) / 64),
                                              (NSUInteger)(batches * z))
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_done(enc);
        if (z > 1) {
            uint32_t q[3] = {(uint32_t)(j->M * j->N), (uint32_t)z, (uint32_t)batches};
            enc = enc_new(cb);
            [enc setComputePipelineState:tmm_pso[4]];
            rt_gpu_fail_bind(enc);
            [enc setBuffer:tmm_parts offset:0 atIndex:0];
            [enc setBuffer:cbuf offset:co atIndex:1];
            [enc setBytes:q length:sizeof q atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(j->M * j->N), (NSUInteger)batches, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_done(enc);
        }
        char what[128] = "tensor @";
        if (metal_log)
            snprintf(what, sizeof what, "tensor @ %s x %s: %lld x (%lld, %lld) x (%lld, %lld)%s", j->a8 ? "int8" : "int64",
                     j->b8 ? "int8" : "int64", (long long)batches, (long long)j->M, (long long)j->K, (long long)j->K,
                     (long long)j->N, z > 1 ? " (K split)" : "");
        run(cb, what, t0);
    }
    return 1;
}

// ---- exact integer products on the simdgroup matrix units (tern/metal/imma.metal)
//
// The ternary products (BitLinear forward, dx = W^T e) and the int8 weight gradient as half x half
// -> float matrix multiply-adds, flushed into int32 before any float partial sum can pass 2^24
// (exactness argument in imma.metal). The operands are first converted into zero-padded half
// scratch buffers (GPU-only) in the same command buffer, so the GEMM needs no bounds checks.

enum { MMA_TO_HALF, MMA_TRITS, MMA_I64, MMA_RS, MMA_I64_KM, MMA_PART_KM, MMA_SUM, MMA_RS_RES, MMA_RS_GLU, MMA_ER,
       QE_ROWS, QE_GLOBAL, QE_QUANT };
#define MMA_TILE 64
#define MMA_BK 32
#define MMA_FLUSH_T 4096  // K slices of 32 per flush, ternary x int8: 4096 * 32 * 128 = 2^24
#define MMA_FLUSH_8 32    // int8 x int8: 32 * 32 * 2^14 = 2^24
static id<MTLBuffer> mma_a, mma_b, mma_parts, mma_flag, mma_a2, qe_st, qe_g, mma_sat;

// TERN_METAL_MMA=0: the older integer kernels (mm_*, gemm_i8) instead (A/B timing, their tests)
static int mma_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *s = getenv("TERN_METAL_MMA");
        on = !(s && *s == '0');
    }
    return on;
}

static int64_t round_up(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

// src (R x L int64) -> dst (Rp x Lp half, zero padding); mma_flag bit 0 if a value is outside [lo, 127]
static void enc_to_half(id<MTLCommandBuffer> cb, const int64_t *src, int64_t R, int64_t L, int64_t Rp, int64_t Lp,
                        int lo, id<MTLBuffer> dst) {
    NSUInteger so;
    id<MTLBuffer> sb = view(src, sizeof(int64_t) * (size_t)(R * L), &so);
    struct { uint32_t R, L, Rp, Lp; int32_t lo, pad; } p = {(uint32_t)R, (uint32_t)L, (uint32_t)Rp, (uint32_t)Lp, lo, 0};
    id<MTLComputeCommandEncoder> enc = enc_new(cb);
    [enc setComputePipelineState:mma_pso[MMA_TO_HALF]];
    rt_gpu_fail_bind(enc);
    [enc setBuffer:sb offset:so atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    bind_flag(enc, mma_flag, 2, 0);
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)(Lp / 4), (NSUInteger)Rp, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    enc_done(enc);
}

// W (trans_out 0) or W^T (trans_out 1) as a zero-padded Kp x Np half matrix
static void enc_trits(id<MTLCommandBuffer> cb, const trits_t *w, int trans_out, int64_t Kp, int64_t Np, id<MTLBuffer> dst) {
    NSUInteger wo;
    id<MTLBuffer> wb = view(w->idx, (size_t)(w->blocks * w->groups * 64), &wo);
    struct { uint32_t rows, cols, groups, trans, Kp, Np, pad0, pad1; } p = {
        (uint32_t)w->rows, (uint32_t)w->cols, (uint32_t)w->groups, (uint32_t)trans_out, (uint32_t)Kp, (uint32_t)Np, 0, 0};
    id<MTLComputeCommandEncoder> enc = enc_new(cb);
    [enc setComputePipelineState:mma_pso[MMA_TRITS]];
    rt_gpu_fail_bind(enc);
    [enc setBuffer:wb offset:wo atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)Np, (NSUInteger)Kp, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    enc_done(enc);
}

typedef struct {
    uint32_t M, N, slices, flush, lda, ldb, kc, shift;
    uint64_t ldc, cz;
    int64_t scale, lo, hi;
    uint32_t shift2, has_x;  // the fused epilogues (mma_rs_glu: imul's shift; mma_er: X holds a dx to add)
} mma_params;

// A buffer and its offset (a view of a tern object, or a scratch buffer at 0); nil binds a dummy.
typedef struct { id<MTLBuffer> b; NSUInteger o; } bref;

// The GEMM C = A B with the epilogue `kind`; X, TAB, C2, SAT: the fused epilogues' extra operands
static void enc_mma_x(id<MTLCommandBuffer> cb, int kind, const mma_params *p, int64_t z, id<MTLBuffer> A,
                      id<MTLBuffer> B, bref C, bref U, bref X, bref TAB, bref C2) {
    id<MTLComputeCommandEncoder> enc = enc_new(cb);
    [enc setComputePipelineState:mma_pso[kind]];
    rt_gpu_fail_bind(enc);
    [enc setBuffer:A offset:0 atIndex:0];
    [enc setBuffer:B offset:0 atIndex:1];
    [enc setBuffer:C.b offset:C.o atIndex:2];
    [enc setBytes:p length:sizeof *p atIndex:3];
    const bref *opt[5] = {&U, NULL, &X, &TAB, &C2};
    for (int i = 0; i < 5; i++)
        if (opt[i]) [enc setBuffer:(opt[i]->b ? opt[i]->b : mma_flag) offset:(opt[i]->b ? opt[i]->o : 0) atIndex:(NSUInteger)(4 + i)];
    bind_flag(enc, mma_flag, 5, 0);
    bind_flag(enc, mma_sat ? mma_sat : mma_flag, 9, 1);
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(round_up(p->N, MMA_TILE) / MMA_TILE),
                                          (NSUInteger)(round_up(p->M, MMA_TILE) / MMA_TILE), (NSUInteger)z)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_done(enc);
}

static void enc_mma(id<MTLCommandBuffer> cb, int kind, const mma_params *p, int64_t z, id<MTLBuffer> C, NSUInteger co,
                    id<MTLBuffer> U, NSUInteger uo) {
    bref none = {nil, 0};
    enc_mma_x(cb, kind, p, z, mma_a, mma_b, (bref){C, co}, (bref){U, uo}, none, none, none);
}

// commit, wait, log; returns the kernels' flags
static uint32_t mma_run(id<MTLCommandBuffer> cb, const char *what, int64_t t0) {
    if (batched(cb)) return 0;
    int64_t t1 = now_ns();
    double up0 = metal_log ? [[NSProcessInfo processInfo] systemUptime] : 0;
    [cb commit];
    rt_metal_wait(cb);
    if (cb.status != MTLCommandBufferStatusCompleted) {
        snprintf(errbuf, sizeof errbuf, "%s: GPU command failed: %s", what, cb.error.localizedDescription.UTF8String);
        rt_error(errbuf);
    }
    uint32_t f = *(volatile uint32_t *)mma_flag.contents;
    if (metal_log) {
        double up1 = [[NSProcessInfo processInfo] systemUptime];
        fprintf(stderr, "tern: %s (mma) %.1f us (encode %.1f us, GPU %.1f us, to start %.1f us, after end %.1f us)\n", what,
                (now_ns() - t0) / 1e3, (t1 - t0) / 1e3, (cb.GPUEndTime - cb.GPUStartTime) * 1e6,
                (cb.GPUStartTime - up0) * 1e6, (up1 - cb.GPUEndTime) * 1e6);
    }
    return f;
}

static int mma_prepare(int64_t a_halfs, int64_t b_halfs) {
    if (!mma_enabled() || !metal_ready()) return 0;
    mma_a = grow(mma_a, sizeof(uint16_t) * (size_t)a_halfs, MTLResourceStorageModePrivate);
    mma_b = grow(mma_b, sizeof(uint16_t) * (size_t)b_halfs, MTLResourceStorageModePrivate);
    mma_flag = grow(mma_flag, 4, MTLResourceStorageModeShared);
    mma_sat = grow(mma_sat, 4, MTLResourceStorageModeShared);
    *(volatile uint32_t *)mma_flag.contents = 0;
    *(volatile uint32_t *)mma_sat.contents = 0;
    return 1;
}

// The BitLinear forward's rescale (examples/int_tensor.tern bitlinear16 / residual): y = clamp(rshr(acc scale a[t],
// shift), lo, hi); |acc| >= 2^19 sets flag bit 1.
typedef struct { const int64_t *a; int64_t scale, shift, lo, hi; } rt_mma_rescale;

// Y (T x rows) = W X (X: T x cols) or, trans, Y (T x cols) = W^T X (X: T x rows), int64 sums, or with
// rs the BitLinear rescale of them. X must be in [lo, 127] (flag bit 0 otherwise; the caller raises).
// Returns the flags, or -1 when not done (no GPU, TERN_METAL_MMA=0, sizes beyond 32-bit indices).
int rt_tmm_gpu(const trits_t *w, const int64_t *x, int64_t T, int trans, int lo, int64_t *y, const void *rs_) {
    const rt_mma_rescale *rs = rs_;
    int64_t N = trans ? w->cols : w->rows, K = trans ? w->rows : w->cols;
    int64_t Mp = round_up(T, MMA_TILE), Np = round_up(N, MMA_TILE), Kp = round_up(K, MMA_BK);
    if (T <= 0 || N <= 0 || K <= 0 || Mp >= ((int64_t)1 << 31) || Np >= ((int64_t)1 << 31) || Kp >= ((int64_t)1 << 31) ||
        Mp * Kp >= ((int64_t)1 << 40) || Np * Kp >= ((int64_t)1 << 40) || !mma_prepare(Mp * Kp, Kp * Np))
        return -1;
    @autoreleasepool {
        int64_t t0 = now_ns();
        id<MTLCommandBuffer> cb = cb_new();
        enc_to_half(cb, x, T, K, Mp, Kp, lo, mma_a);
        enc_trits(cb, w, !trans, Kp, Np, mma_b);
        NSUInteger yo, uo = 0;
        id<MTLBuffer> yb = view(y, sizeof(int64_t) * (size_t)(T * N), &yo), ub = nil;
        if (rs) ub = view(rs->a, sizeof(int64_t) * (size_t)T, &uo);
        mma_params p = {(uint32_t)T, (uint32_t)N, (uint32_t)(Kp / MMA_BK), MMA_FLUSH_T, (uint32_t)Kp, (uint32_t)Np,
                        (uint32_t)(Kp / MMA_BK), rs ? (uint32_t)rs->shift : 0, (uint64_t)N, 0,
                        rs ? rs->scale : 0, rs ? rs->lo : 0, rs ? rs->hi : 0};
        enc_mma(cb, rs ? MMA_RS : MMA_I64, &p, 1, yb, yo, ub, uo);
        return (int)mma_run(cb, rs ? "bitlinear" : trans ? "matmul_t" : "matmul", t0);
    }
}

// dW (out x in) = A^T B from the padded half operands A (k-major, rows of Mp) and B (rows of Np), K in
// `slices` slices of 32; split over threadgroups when the output has few tiles (int32 partial sums added
// by mma_sum), into the int64 C (cbuf at co).
static void enc_dw(id<MTLCommandBuffer> cb, id<MTLBuffer> A, id<MTLBuffer> B, int64_t out, int64_t in, int64_t slices,
                   int64_t Mp, int64_t Np, id<MTLBuffer> cbuf, NSUInteger co) {
    int64_t tiles = (Mp / MMA_TILE) * (Np / MMA_TILE);
    int64_t z = (512 + tiles - 1) / tiles;  // ~512 threadgroups, at least 8 slices (256 tokens) each
    if (z > slices / 8) z = slices / 8;
    const char *zs = getenv("TERN_METAL_MMA_SPLIT");  // at most this many parts (tests: 1, no split)
    if (zs && atoi(zs) > 0 && z > atoi(zs)) z = atoi(zs);
    if (z < 1) z = 1;
    int64_t kc = (slices + z - 1) / z;
    z = (slices + kc - 1) / kc;
    mma_params p = {(uint32_t)out, (uint32_t)in, (uint32_t)slices, MMA_FLUSH_8, (uint32_t)Mp, (uint32_t)Np,
                    (uint32_t)kc, 0, (uint64_t)in, (uint64_t)(out * in), 0, 0, 0, 0, 0};
    bref none = {nil, 0};
    if (z == 1) {
        enc_mma_x(cb, MMA_I64_KM, &p, 1, A, B, (bref){cbuf, co}, none, none, none, none);
        return;
    }
    mma_parts = grow(mma_parts, sizeof(uint32_t) * (size_t)(z * out * in), MTLResourceStorageModePrivate);
    enc_mma_x(cb, MMA_PART_KM, &p, z, A, B, (bref){mma_parts, 0}, none, none, none, none);
    uint32_t q[2] = {(uint32_t)(out * in), (uint32_t)z};
    id<MTLComputeCommandEncoder> enc = enc_new(cb);
    [enc setComputePipelineState:mma_pso[MMA_SUM]];
    rt_gpu_fail_bind(enc);
    [enc setBuffer:mma_parts offset:0 atIndex:0];
    [enc setBuffer:cbuf offset:co atIndex:1];
    [enc setBytes:q length:sizeof q atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)(out * in), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_done(enc);
}

// dW (out x in) = sum_t E[t] (x) X[t]: int8 x int8, int32 sums (wrapping) sign-extended to int64, as
// tern/rt_train.c outer8_rows. E: T x out, X: T x in, both in [-128, 127] (flag bit 0 otherwise).
// K (= T) is split over threadgroups when the output has few tiles; the int32 partial sums are added
// by mma_sum. Returns the flags, or -1 when not done.
int rt_i8mm_gpu(const int64_t *E, const int64_t *X, int64_t T, int64_t out, int64_t in, int64_t *dw) {
    int64_t Mp = round_up(out, MMA_TILE), Np = round_up(in, MMA_TILE), Kp = round_up(T, MMA_BK);
    if (T <= 0 || out <= 0 || in <= 0 || Mp >= ((int64_t)1 << 31) || Np >= ((int64_t)1 << 31) ||
        Kp >= ((int64_t)1 << 31) || Mp * Kp >= ((int64_t)1 << 40) || Np * Kp >= ((int64_t)1 << 40) ||
        out * in >= ((int64_t)1 << 31) || !mma_prepare(Kp * Mp, Kp * Np))
        return -1;
    @autoreleasepool {
        int64_t t0 = now_ns();
        id<MTLCommandBuffer> cb = cb_new();
        enc_to_half(cb, E, T, out, Kp, Mp, -128, mma_a);  // E^T as A, stored k-major
        enc_to_half(cb, X, T, in, Kp, Np, -128, mma_b);
        NSUInteger co;
        id<MTLBuffer> cbuf = view(dw, sizeof(int64_t) * (size_t)(out * in), &co);
        enc_dw(cb, mma_a, mma_b, out, in, Kp / MMA_BK, Mp, Np, cbuf, co);
        return (int)mma_run(cb, "outer_acc8", t0);
    }
}

// ---- fused epilogues: what follows a BitLinear product, in the product's kernel or command buffer
// (tern/rt_tensor_gpu.c tgpu_bitlinear_res / _glu / _bwd; the spec: tern/intref.py, intref_bwd.py). Each returns
// the kernels' flags (bit 0: an int8 operand out of range, bit 1: an accumulator beyond the rescale's
// bound, bit 2: an error beyond int32), or -1 when not done (no GPU, TERN_METAL_MMA=0, sizes).

// TERN_METAL_FUSE=0: the fused builtins run their unfused composition instead (A/B timing, tests)
int rt_fuse_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *s = getenv("TERN_METAL_FUSE");
        on = !(s && *s == '0');
    }
    return on;
}

static int mma_dims_ok(int64_t a, int64_t b, int64_t c) {  // padded dims: 32-bit indices, operands < 2^40 halfs
    const int64_t L31 = (int64_t)1 << 31, L40 = (int64_t)1 << 40;
    return a > 0 && b > 0 && c > 0 && a < L31 && b < L31 && c < L31 && a * b < L40 && b * c < L40 && a * c < L40;
}

static bref vref(const void *p, size_t n) {
    bref r;
    r.b = view(p, n, &r.o);
    return r;
}

// y (T x rows) = sat32(res + the rescaled BitLinear forward W x): ibitlinear_seq then iadd(res, .)
int rt_bl_res_gpu(const trits_t *w, const int64_t *x, int64_t T, const void *rs_, const int64_t *res, int64_t *y) {
    const rt_mma_rescale *rs = rs_;
    int64_t N = w->rows, K = w->cols, Mp = round_up(T, MMA_TILE), Np = round_up(N, MMA_TILE), Kp = round_up(K, MMA_BK);
    if (!mma_dims_ok(Mp, Np, Kp) || !mma_prepare(Mp * Kp, Kp * Np)) return -1;
    @autoreleasepool {
        int64_t t0 = now_ns();
        id<MTLCommandBuffer> cb = cb_new();
        enc_to_half(cb, x, T, K, Mp, Kp, -127, mma_a);
        enc_trits(cb, w, 1, Kp, Np, mma_b);
        size_t n = sizeof(int64_t) * (size_t)(T * N);
        bref none = {nil, 0};
        mma_params p = {(uint32_t)T, (uint32_t)N, (uint32_t)(Kp / MMA_BK), MMA_FLUSH_T, (uint32_t)Kp, (uint32_t)Np,
                        (uint32_t)(Kp / MMA_BK), (uint32_t)rs->shift, (uint64_t)N, 0, rs->scale, rs->lo, rs->hi, 0, 0};
        enc_mma_x(cb, MMA_RS_RES, &p, 1, mma_a, mma_b, vref(y, n), vref(rs->a, sizeof(int64_t) * (size_t)T),
                  vref(res, n), none, none);
        return (int)mma_run(cb, "bitlinear_res", t0);
    }
}

// The SwiGLU input pair on one activation x (converted once): gate = the rescaled BitLinear wg x, up = wu x,
// and g = imul(isilu(gate, tab), up, shift) in up's epilogue; one command buffer.
int rt_bl_glu_gpu(const trits_t *wg, const trits_t *wu, const int64_t *x, int64_t T, const void *rsg_, const void *rsu_,
                  const int64_t *tab, int64_t shift, int64_t *gate, int64_t *up, int64_t *g) {
    const rt_mma_rescale *rsg = rsg_, *rsu = rsu_;
    int64_t N = wg->rows, K = wg->cols, Mp = round_up(T, MMA_TILE), Np = round_up(N, MMA_TILE), Kp = round_up(K, MMA_BK);
    if (wu->rows != N || wu->cols != K || !mma_dims_ok(Mp, Np, Kp) || !mma_prepare(Mp * Kp, Kp * Np)) return -1;
    @autoreleasepool {
        int64_t t0 = now_ns();
        id<MTLCommandBuffer> cb = cb_new();
        enc_to_half(cb, x, T, K, Mp, Kp, -127, mma_a);
        enc_trits(cb, wg, 1, Kp, Np, mma_b);
        size_t n = sizeof(int64_t) * (size_t)(T * N);
        bref none = {nil, 0}, gb = vref(gate, n), ub = vref(rsg->a, sizeof(int64_t) * (size_t)T);
        mma_params p = {(uint32_t)T, (uint32_t)N, (uint32_t)(Kp / MMA_BK), MMA_FLUSH_T, (uint32_t)Kp, (uint32_t)Np,
                        (uint32_t)(Kp / MMA_BK), (uint32_t)rsg->shift, (uint64_t)N, 0, rsg->scale, rsg->lo, rsg->hi, 0, 0};
        enc_mma_x(cb, MMA_RS, &p, 1, mma_a, mma_b, gb, ub, none, none, none);
        enc_trits(cb, wu, 1, Kp, Np, mma_b);  // after the gate's product (tracked buffers: ordered)
        p.shift = (uint32_t)rsu->shift, p.scale = rsu->scale, p.lo = rsu->lo, p.hi = rsu->hi, p.shift2 = (uint32_t)shift;
        enc_mma_x(cb, MMA_RS_GLU, &p, 1, mma_a, mma_b, vref(up, n), vref(rsu->a, sizeof(int64_t) * (size_t)T), gb,
                  vref(tab, sizeof(int64_t) * 65536), vref(g, n));
        return (int)mma_run(cb, "bitlinear_glu", t0);
    }
}

// The BitLinear backward for T tokens (W: out x in): dx (T x in) = [prev +] ierr_rescale(W^T q, m, ws)
// with (q, m) = iqerr8(dy, T, key_dx) and, when dW is given, dW (out x in) = outer_acc8(iqerr8w(dy, ha,
// key_dw), hq); the quantizers (PRNG draws included), both products and the rescale in one command
// buffer. *nsat: the rescale's (and the addition's) saturations. Flags as above (bit 0: hq not int8).
int rt_bl_bwd_gpu(const trits_t *w, const int64_t *dy, const int64_t *ha, const int64_t *hq, int64_t T, int64_t ws,
                  uint32_t key_dx, uint32_t key_dw, const int64_t *prev, int64_t *dx, int64_t *dW, int64_t *nsat) {
    int64_t out = w->rows, in = w->cols, dw = dW != NULL;
    int64_t Rp = round_up(T, MMA_TILE), Lp = round_up(out, MMA_TILE), Np = round_up(in, MMA_TILE);
    if (!mma_dims_ok(Rp, Lp, Np) || out * in >= ((int64_t)1 << 31) || T * out >= ((int64_t)1 << 40) ||
        !mma_prepare(Rp * Lp, (Lp > Rp ? Lp : Rp) * Np))
        return -1;
    @autoreleasepool {
        int64_t t0 = now_ns();
        mma_a2 = grow(mma_a2, sizeof(uint16_t) * (size_t)(Rp * Lp), MTLResourceStorageModePrivate);
        qe_st = grow(qe_st, sizeof(int64_t) * (size_t)(4 * T), MTLResourceStorageModePrivate);
        qe_g = grow(qe_g, sizeof(int64_t) * 2, MTLResourceStorageModePrivate);
        id<MTLCommandBuffer> cb = cb_new();
        struct { uint32_t T, n, Lp, Rp, key_dx, key_dw, dw, pad; int64_t ws; } q = {
            (uint32_t)T, (uint32_t)out, (uint32_t)Lp, (uint32_t)Rp, key_dx, key_dw, (uint32_t)dw, 0, ws};
        bref none = {nil, 0}, eb = vref(dy, sizeof(int64_t) * (size_t)(T * out));
        bref ab = dw ? vref(ha, sizeof(int64_t) * (size_t)T) : (bref){mma_flag, 0};
        id<MTLComputeCommandEncoder> enc = enc_new(cb);  // per-token scales (and dW's maxima)
        [enc setComputePipelineState:mma_pso[QE_ROWS]];
        rt_gpu_fail_bind(enc);
        [enc setBuffer:eb.b offset:eb.o atIndex:0];
        [enc setBuffer:ab.b offset:ab.o atIndex:1];
        [enc setBuffer:qe_st offset:0 atIndex:2];
        bind_flag(enc, mma_flag, 3, 0);
        [enc setBytes:&q length:sizeof q atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((T + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_done(enc);
        if (dw) {  // iqerr8w's global shift and scale
            enc = enc_new(cb);
            [enc setComputePipelineState:mma_pso[QE_GLOBAL]];
            rt_gpu_fail_bind(enc);
            [enc setBuffer:qe_st offset:0 atIndex:0];
            [enc setBuffer:qe_g offset:0 atIndex:1];
            [enc setBytes:&q length:sizeof q atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_done(enc);
        }
        enc = enc_new(cb);  // the quantized errors, as the products' A operands
        [enc setComputePipelineState:mma_pso[QE_QUANT]];
        rt_gpu_fail_bind(enc);
        [enc setBuffer:eb.b offset:eb.o atIndex:0];
        [enc setBuffer:ab.b offset:ab.o atIndex:1];
        [enc setBuffer:qe_st offset:0 atIndex:2];
        [enc setBuffer:qe_g offset:0 atIndex:3];
        [enc setBuffer:mma_a offset:0 atIndex:4];
        [enc setBuffer:(dw ? mma_a2 : mma_flag) offset:0 atIndex:5];
        [enc setBytes:&q length:sizeof q atIndex:6];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(Lp / 4), (NSUInteger)Rp, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        enc_done(enc);
        enc_trits(cb, w, 0, Lp, Np, mma_b);  // W as B: k = row r, n = column c
        size_t nx = sizeof(int64_t) * (size_t)(T * in);
        mma_params p = {(uint32_t)T, (uint32_t)in, (uint32_t)(Lp / MMA_BK), MMA_FLUSH_T, (uint32_t)Lp, (uint32_t)Np,
                        (uint32_t)(Lp / MMA_BK), 0, (uint64_t)in, 0, 0, 0, 0, 0, prev ? 1u : 0u};
        enc_mma_x(cb, MMA_ER, &p, 1, mma_a, mma_b, vref(dx, nx), (bref){qe_st, sizeof(int64_t) * (NSUInteger)T},
                  prev ? vref(prev, nx) : none, none, none);
        if (dw) {
            enc_to_half(cb, hq, T, in, Rp, Np, -128, mma_b);  // after dx's product (ordered)
            bref cw = vref(dW, sizeof(int64_t) * (size_t)(out * in));
            enc_dw(cb, mma_a2, mma_b, out, in, Rp / MMA_BK, Lp, Np, cw.b, cw.o);
        }
        if (batched(cb)) return 0;  // saturations: in the op's slot
        uint32_t f = mma_run(cb, "bitlinear_bwd", t0);
        *nsat = *(volatile uint32_t *)mma_sat.contents;
        return (int)f;
    }
}

// ---- CPU builtins (the NEON matvec kernel per token: the reference for the GPU)

static void check_int8(const char *what, const ints_t *x) {
    int64_t bad = 0;
    for (int64_t i = 0; i < x->len; i++) bad |= (x->v[i] + 128) >> 8;  // nonzero unless int8
    if (bad) {
        snprintf(errbuf, sizeof errbuf, "%s: activations must be int8", what);
        rt_error(errbuf);
    }
}

ints_t *rt_matvec_batch(const trits_t *w, const ints_t *x);  // tern/rt_train.c (multicore)

static ints_t *matmul_cpu(const trits_t *w, const ints_t *x, int64_t T) {
    if (T > 0 && w->cols > 0) return rt_matvec_batch(w, x);  // same sums, split across cores
    ints_t *y = ints_new(T * w->rows);
    for (int64_t t = 0; t < T; t++) {
        ints_t xt = {w->cols, x->v + t * w->cols};
        ints_t *yt = rt_matvec_cpu(w, &xt);
        memcpy(y->v + t * w->rows, yt->v, sizeof(int64_t) * w->rows);
    }
    return y;
}

ints_t *rt_matmul_cpu(const trits_t *w, const ints_t *x) {
    int64_t T = tokens(FWD_SHAPE, x->len, w->cols, w);
    check_int8("matmul", x);
    return matmul_cpu(w, x, T);
}

// W^T (cols x rows) in the kernel layout, built on the CPU from W's
static trits_t *transpose_cpu(const trits_t *w) {
    trits_t *t = rt_alloc(sizeof *t);
    t->rows = w->cols, t->cols = w->rows;
    t->blocks = (t->rows + 63) / 64, t->groups = (t->cols + 11) / 12 * 4;
    size_t size = (size_t)(t->blocks * t->groups * 64);
    t->idx = rt_alloc_atomic(size ? size : 1);
    memset(t->idx, 13, size);
    // contribution of each source pattern's digit k to the target pattern, per r % 3
    static int8_t add[27][3][3];
    for (int e = 0; e < 27; e++)
        for (int k = 0; k < 3; k++)
            for (int m = 0, p = 1; m < 3; m++, p *= 3) add[e][k][m] = (int8_t)((e / (k ? k == 1 ? 3 : 9 : 1) % 3 - 1) * p);
    for (int64_t r = 0; r < w->rows; r++) {
        const uint8_t *src = w->idx + (r / 64) * w->groups * 64 + r % 64;
        uint8_t *dst = t->idx + r / 3 * 64;
        int m = (int)(r % 3);
        for (int64_t g = 0; g * 3 < w->cols; g++) {
            int e = src[g * 64];
            for (int k = 0; k < 3 && 3 * g + k < w->cols; k++) {
                int64_t c = 3 * g + k;
                dst[(c / 64) * t->groups * 64 + c % 64] += add[e][k][m];
            }
        }
    }
    return t;
}

ints_t *rt_matmul_t_cpu(const trits_t *w, const ints_t *e) {
    int64_t T = tokens(BWD_SHAPE, e->len, w->rows, w);
    check_int8("matmul_t", e);
    return matmul_cpu(transpose_cpu(w), e, T);
}

// ---- TERN_DEVICE dispatch

static int use_gpu(int64_t work) {
    int mode = device_mode();
    return mode == DEV_GPU || (mode == DEV_AUTO && work >= AUTO_MIN_WORK && metal_ready());
}

// For the other runtimes (tern/rt_tensor_gpu.c, rt_tensor.c, rt_train.c): should a product of
// `work` multiply-adds go to the GPU? TERN_DEVICE=gpu: always (if there is a GPU); auto: when
// work >= min_work (each caller's measured break-even, docs/gpu_training.md); cpu: never.
int rt_gpu_route(int64_t work, int64_t min_work) {
    int mode = device_mode();
    if (mode == DEV_CPU) return 0;
    if (mode == DEV_AUTO && work < min_work) return 0;
    return metal_ready();
}

ints_t *rt_matmul(const trits_t *w, const ints_t *x) {
    int64_t work = w->rows * x->len;  // rows * cols * T
    return use_gpu(work) ? rt_matmul_gpu(w, x) : rt_matmul_cpu(w, x);
}

ints_t *rt_matmul_t(const trits_t *w, const ints_t *e) {
    int64_t work = w->cols * e->len;
    return use_gpu(work) ? rt_matmul_t_gpu(w, e) : rt_matmul_t_cpu(w, e);
}

static ints_t *matvec_hook(const trits_t *w, const ints_t *x) {
    if (device_mode() != DEV_GPU) return NULL;
    if (x->len != w->cols || !w->cols) return NULL;  // the CPU path reports the error
    return matmul_gpu(w, x, "matvec");
}

__attribute__((constructor)) static void install_hook(void) { rt_matvec_hook = matvec_hook; }
