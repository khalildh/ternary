// GPU batches: gpu_batch_begin() ... gpu_batch_end() (docs/gpu_training.md "Batches", LANGUAGE.md §19).
//
// Inside a batch, with TERN_DEVICE=gpu or auto, the batch-aware entry points (tern/rt_tensor_gpu.c's tgpu_*:
// the integer trainer's step: RMSNorm, BitLinear and its fused epilogues, RoPE, attention, residual adds, the
// head and loss, their backward, idot, the trit update; also matvec_t, outer_acc8) do not
// run: they encode their GPU kernels into ONE shared command buffer (one compute encoder, a buffer barrier
// between dispatches, so every kernel sees the previous ones' writes) and return results whose contents are
// written later. The work is committed and waited for only when the CPU needs it: gpu_batch_end, isat_count,
// any other builtin of the trainer runtimes (they call rt_batch_sync first), a tensor op on data the batch
// writes (rt_batch_writes, tern/rt_tensor.c), an error, or a full status table. Without a GPU, with
// TERN_DEVICE=cpu (the default) or on another thread, a batch does nothing.
//
// The program must not read or write the elements of a value a queued op reads or writes before the
// batch ends (the compiled code reads memory directly; the builtins wait by themselves).
//
// Errors: every queued op gets a status slot (8 uint32 words: flags, saturations, a count, a spare word,
// a 128-bit value) and its call site (the return addresses at encode time). Its kernels set flag bits
// where the CPU builtin would raise; at the sync the first op (in program order) with an error bit gets
// the CPU's message for its first bit in the CPU's order of checks, reported at that op's position. Any
// other runtime error first syncs (rt_error_hook), so an earlier queued op's error wins, as on the CPU.
// Output printed between the failing op and the sync is not taken back.
//
// Objects queued kernels use are GC roots until the sync (rt_gc_extra_roots); saturation counts are
// added to isat_count's counter at the sync; CPU work that needs a kernel's result (the trit update's
// statistics and flip counts) is deferred to the sync, in order.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rt_gpu_batch.h"

void rt_error(const char *msg);
int rt_error_trace(void **pcs, int max);
void rt_error_traced(void *const *pcs, int n, const char *msg);
extern void (*rt_error_hook)(void);
void rt_gc_extra_roots(const void *lo, const void *hi);
void rt_isat_add(int64_t n);  // tern/rt_int_step.c
int rt_metal_device_mode(void);  // 0 cpu, 1 gpu, 2 auto
int rt_pos_line(const void *pc);  // tern/rt.c
void rt_gpu_fail_bind(id<MTLComputeCommandEncoder> enc);  // tern/rt_metal.m

#pragma clang diagnostic ignored "-Wc23-extensions"
static const char iops_source[] = {
#embed "metal/iops.metal"
    , 0};
// the same kernels written in tern (tern/gpu/iops.tern, compiled by tern/gpuk_msl.py): the default;
// TERN_GPU_KERNELS=metal takes the hand-written ones above (same names, bindings and bits)
static const char iops_tern_source[] = {
#embed "metal/iops_tern.metal"
    , 0};

// ---- state

#define SLOTS 4096
#define SLOT_WORDS 8
#define TRACE 24

typedef struct {
    uint32_t bit[4];
    const char *msg[4];
    void *pcs[TRACE];
    int npc;
    const char *gk;  // a gpu kernel's launch (its signature "NAME;..."): bit 31 of its slot is gpu_fail, word 3 the code
} op_t;

typedef struct {
    void (*fn)(void *ctx, int64_t arg, const uint32_t *slot);
    void *ctx;
    int64_t arg;
    int slot;
} defer_t;

static int depth;  // nesting of gpu_batch_begin
static pthread_t owner;
static id<MTLCommandBuffer> cb;
static id<MTLComputeCommandEncoder> enc;
static int dispatched;  // dispatches on enc since the last barrier
static id<MTLBuffer> slots;
static op_t ops[SLOTS];
static int nops, in_sync;
static const void **keep;  // GC roots (malloc'd, registered with the collector)
static size_t nkeep, capkeep;
static struct out_t { const void *p; int bits; int64_t bytes; } *outs;
static size_t nouts, capouts;
static defer_t *defers;
static size_t ndefers, capdefers;
static NSMutableArray *sat_bufs;  // pairs: buffer, count
static NSMutableArray *pending;   // command buffers committed before the sync (not waited for)
static int cb_ops;                // ops queued in the current command buffer
static int64_t out_bytes, max_bytes = (int64_t)1 << 30;  // results queued since the sync; TERN_GPU_BATCH_MB
static int chunk_ops = 8;         // ops per command buffer: the GPU starts while the rest is encoded
static int first_chunk = 2;       // ... in the first one of a batch (TERN_GPU_BATCH_FIRST)
static int enc_mode;              // (experiments) 0 concurrent + barriers, 1 serial encoder, 2 encoder per dispatch
static int batch_log, batch_prof;
static const char *prof_name;
static double t_begin;            // TERN_METAL_LOG: when the batch began

// TERN_GPU_BATCH_PROF=1: GPU time per builtin, printed at exit (2: per gpu kernel and grid)
static struct { const char *name; double us; int64_t n; } prof[256];
static void prof_dump(void) {
    for (int i = 0; i < 256 && prof[i].name; i++)
        fprintf(stderr, "%-24s %6lld ops %10.1f us\n", prof[i].name, (long long)prof[i].n, prof[i].us);
}
static void prof_op(const char *name, double us) {
    for (int i = 0; i < 256; i++) {
        if (!prof[i].name) prof[i].name = name;
        if (!strcmp(prof[i].name, name)) {
            prof[i].us += us, prof[i].n++;
            return;
        }
    }
}

static void *grow_arr(void *p, size_t *cap, size_t need, size_t item) {
    if (need <= *cap) return p;
    size_t c = *cap ? *cap * 2 : 256;
    while (c < need) c *= 2;
    p = realloc(p, c * item);
    if (!p) rt_error("out of memory");
    *cap = c;
    return p;
}

int rt_batch_on(void) { return depth > 0 && pthread_equal(owner, pthread_self()); }

static void error_hook(void) {
    if ((cb || pending.count) && !in_sync && pthread_equal(owner, pthread_self())) rt_batch_sync();
}

int64_t rt_gpu_batch_begin(void) {
    if (depth > 0) {
        if (pthread_equal(owner, pthread_self())) depth++;
        return 0;
    }
    if (rt_metal_device_mode() == 0 || !rt_metal_ready()) return 0;
    if (!slots) {
        slots = [rt_metal_device() newBufferWithLength:SLOTS * SLOT_WORDS * 4 options:MTLResourceStorageModeShared];
        memset(slots.contents, 0, SLOTS * SLOT_WORDS * 4);
        sat_bufs = [NSMutableArray new];
        pending = [NSMutableArray new];
        batch_log = getenv("TERN_METAL_LOG") && *getenv("TERN_METAL_LOG") == '1';
        batch_prof = getenv("TERN_GPU_BATCH_PROF") && *getenv("TERN_GPU_BATCH_PROF") >= '1';
        if (batch_prof) atexit(prof_dump);
        if (getenv("TERN_GPU_BATCH_MB")) max_bytes = (int64_t)atoi(getenv("TERN_GPU_BATCH_MB")) << 20;
        if (getenv("TERN_GPU_BATCH_CHUNK")) chunk_ops = atoi(getenv("TERN_GPU_BATCH_CHUNK"));
        if (getenv("TERN_GPU_BATCH_FIRST")) first_chunk = atoi(getenv("TERN_GPU_BATCH_FIRST"));
        if (getenv("TERN_GPU_BATCH_ENC")) enc_mode = atoi(getenv("TERN_GPU_BATCH_ENC"));
    }
    owner = pthread_self();
    depth = 1;
    if (batch_log) t_begin = [[NSProcessInfo processInfo] systemUptime];
    rt_error_hook = error_hook;
    return 0;
}

int64_t rt_gpu_batch_end(void) {
    if (!rt_batch_on()) return 0;
    if (depth == 1) rt_batch_sync();
    depth--;
    return 0;
}

id<MTLCommandBuffer> rt_batch_cb(void) {
    if (!rt_batch_on()) return nil;
    if (!cb) {
        cb = [rt_metal_queue() commandBuffer];
        enc = nil;
        cb_ops = 0;
    }
    return cb;
}

// an op is open (rt_batch_op since the last sync): the rt_metal.m entry points queue into the batch
int rt_batch_armed(void) { return rt_batch_on() && nops > 0; }

id<MTLCommandBuffer> rt_batch_cb_peek(void) { return rt_batch_on() ? cb : nil; }

// The batch's encoder (concurrent dispatch, a buffer barrier before every dispatch after the first:
// each kernel sees every earlier kernel's writes, whatever buffer objects alias the memory)
id<MTLComputeCommandEncoder> rt_batch_encoder(void) {
    rt_batch_cb();
    if (!enc) {
        if (enc_mode == 0) enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        else enc = [cb computeCommandEncoder];
        dispatched = 0;
    } else if (dispatched) {
        if (enc_mode == 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        else if (enc_mode == 2) {
            [enc endEncoding];
            enc = [cb computeCommandEncoder];
        }
    }
    dispatched = 1;
    return enc;
}

id<MTLComputeCommandEncoder> rt_batch_enc_peek(void) { return enc; }

void rt_batch_keep(const void *p) {
    if (!rt_batch_on() || !p) return;
    keep = grow_arr(keep, &capkeep, nkeep + 1, sizeof *keep);
    keep[nkeep++] = p;
    rt_gc_extra_roots(keep, keep + nkeep);
}

// a queued result of `bytes` bytes at p and the signed bits its op guarantees (0: unknown)
void rt_batch_out_n(const void *p, int bits, int64_t bytes) {
    if (!rt_batch_on()) return;
    outs = grow_arr(outs, &capouts, nouts + 1, sizeof *outs);
    outs[nouts++] = (struct out_t){p, bits, bytes};
    if (bytes > 0) out_bytes += bytes;
}

// the same for a buffer a queued gpu kernel may write (tern/rt_gpu_lang.m launch): recorded once per batch, so
// buffers used by many launches (a model's parameters, activations) count once against TERN_GPU_BATCH_MB
void rt_batch_out_once(const void *p, int64_t bytes) {
    if (!rt_batch_on()) return;
    for (size_t i = nouts; i-- > 0;)
        if (outs[i].p == p && outs[i].bytes == bytes) return;
    rt_batch_out_n(p, 0, bytes);
}

void rt_batch_out(const void *p, int bits) {  // an ints result: its header {len, v} precedes the data
    int64_t len = rt_batch_on() ? ((const int64_t *)p)[-2] : 0;
    rt_batch_out_n(p, bits, 8 * len);
}

// whether queued work writes some byte of [lo, hi) (its results, and memory it updates in place)
// The range form (tern/rt_tensor.c). Metal syncs the whole batch as it always has: its buffers are
// the heap itself (rt_metal.m heap windows), so there is nothing per-range to save here.
// Ordering only (tern/rt_cuda.c). Metal finishes the batch as it always has.
void rt_batch_wait(void) { rt_batch_sync(); }

// Nothing to invalidate: a Metal buffer IS the heap page (rt_metal.m heap windows), so a host write is
// already visible to the GPU and there is no second copy to drop.
void rt_batch_invalidate(const void *lo, const void *hi) { (void)lo, (void)hi; }

void rt_batch_sync_range(const void *lo, const void *hi) {
    (void)lo, (void)hi;
    rt_batch_sync();
}

int rt_batch_writes(const void *lo, const void *hi) {
    if (!rt_batch_on()) return 0;
    for (size_t i = nouts; i-- > 0;) {
        const char *p = outs[i].p;
        if (p < (const char *)hi && (const char *)lo < p + (outs[i].bytes > 0 ? outs[i].bytes : 1)) return 1;
    }
    return 0;
}

// -1: p is not written by a queued op; else the bound its op guarantees (signed bits, 0 unknown)
int rt_batch_bound(const void *p) {
    if (!rt_batch_on()) return -1;
    for (size_t i = nouts; i-- > 0;)
        if (outs[i].p == p) return outs[i].bits;
    return -1;
}

void rt_batch_sat_buffer(id<MTLBuffer> b, size_t n) {
    [sat_bufs addObject:b];
    [sat_bufs addObject:@(n)];
}

void rt_batch_defer(void (*fn)(void *, int64_t, const uint32_t *), void *ctx, int64_t arg) {
    defers = grow_arr(defers, &capdefers, ndefers + 1, sizeof *defers);
    defers[ndefers++] = (defer_t){fn, ctx, arg, nops - 1};
    rt_batch_keep(ctx);
}

// A new op: its status slot becomes the current one. Up to four (flag bit, message) pairs in the
// CPU's order of checks; a bit with a NULL message (or not listed) is not an error.
__attribute__((noinline)) int rt_batch_op(uint32_t b0, const char *m0, uint32_t b1, const char *m1, uint32_t b2,
                                          const char *m2, uint32_t b3, const char *m3) {
    // a full status table, or more than max_bytes of results queued: everything the queued kernels use is
    // kept alive until the sync, so a long batch would hold every temporary of, say, a 91M step at once
    if (nops == SLOTS || out_bytes > max_bytes || batch_prof) rt_batch_sync();  // TERN_GPU_BATCH_PROF=1: one op per command buffer, timed
    // commit what is queued (the GPU starts on it), go on in a new one; the first command buffer of a batch
    // after 2 ops, so the GPU starts early
    if (cb && ++cb_ops > (pending.count ? chunk_ops : first_chunk)) {
        if (enc) [enc endEncoding];
        enc = nil;
        [cb commit];
        [pending addObject:cb];
        cb = nil;
    }
    if (batch_prof) {
        Dl_info di;
        prof_name = dladdr(__builtin_return_address(0), &di) && di.dli_sname ? di.dli_sname : "?";
    }
    op_t *o = &ops[nops];
    o->bit[0] = b0, o->bit[1] = b1, o->bit[2] = b2, o->bit[3] = b3;
    o->msg[0] = m0, o->msg[1] = m1, o->msg[2] = m2, o->msg[3] = m3;
    o->gk = NULL;
    o->npc = rt_error_trace(o->pcs, TRACE);
    return nops++;
}

// TERN_GPU_BATCH_PROF=1: the current op's name for the profile (a gpu kernel's, tern/rt_gpu_lang.m), kept
void rt_batch_prof_name(const char *name) {
    if (!batch_prof) return;
    for (int i = 0; i < 256 && prof[i].name; i++)
        if (!strcmp(prof[i].name, name)) {
            prof_name = prof[i].name;
            return;
        }
    prof_name = strdup(name);
}

// the current op is a launch of gpu kernel sig ("NAME;..."): its slot holds the kernel's gpu_fail status words
void rt_batch_gk(const char *sig) {
    if (nops) ops[nops - 1].gk = sig;
}

id<MTLBuffer> rt_batch_slot(NSUInteger *off) {
    *off = (NSUInteger)(nops ? nops - 1 : 0) * SLOT_WORDS * 4;
    return slots;
}

void rt_metal_views_reset(void);

static void reset(void) {
    cb = nil;
    [pending removeAllObjects];
    rt_metal_views_reset();
    enc = nil;
    if (nops) memset(slots.contents, 0, (size_t)nops * SLOT_WORDS * 4);
    nops = 0;
    nkeep = nouts = ndefers = 0;
    out_bytes = 0;
    rt_gc_extra_roots(NULL, NULL);
    [sat_bufs removeAllObjects];
}

void rt_batch_sync(void) {
    if (!rt_batch_on() || in_sync) return;
    if (!cb && pending.count) cb = [rt_metal_queue() commandBuffer];  // (empty) to wait on the rest
    if (!cb) {  // nothing encoded: ops opened by builtins whose kernels did not take the call end here
        if (nops) reset();
        return;
    }
    in_sync = 1;
    static int why = -1;  // TERN_GPU_BATCH_WHY=1: each wait's tern call site (and the queued ops, the bytes)
    if (why < 0) why = getenv("TERN_GPU_BATCH_WHY") && *getenv("TERN_GPU_BATCH_WHY") == '1';
    if (why) {
        void *pcs[64];
        int n = rt_error_trace(pcs, 64), got = 0;
        char at[128] = "";
        for (int i = 0, o = 0; i < n && got < 3; i++) {
            int line = rt_pos_line(pcs[i]);
            if (line >= 0 && o < (int)sizeof at - 1) o += snprintf(at + o, sizeof at - o, "%s%d", got++ ? "<" : "", line);
        }
        fprintf(stderr, "tern: batch wait at line %s (%d ops, %lld MB of results)\n", at[0] ? at : "?", nops,
                (long long)(out_bytes >> 20));
    }
    @autoreleasepool {
        if (enc) [enc endEncoding];
        double t0 = batch_log ? [[NSProcessInfo processInfo] systemUptime] : 0;
        [cb commit];
        for (id<MTLCommandBuffer> c in pending) {
            rt_metal_wait(c);
            if (c.status != MTLCommandBufferStatusCompleted) cb = c;  // reported below
        }
        rt_metal_wait(cb);
        if (batch_prof) {
            prof_op(prof_name, (cb.GPUEndTime - cb.GPUStartTime) * 1e6);
        } else if (batch_log) {  // the wait; the GPU's busy time over all command buffers, and their span
            double t1 = [[NSProcessInfo processInfo] systemUptime], busy = cb.GPUEndTime - cb.GPUStartTime;
            double first = cb.GPUStartTime;
            for (id<MTLCommandBuffer> c in pending) {
                busy += c.GPUEndTime - c.GPUStartTime;
                if (c.GPUStartTime < first) first = c.GPUStartTime;
            }
            fprintf(stderr,
                    "tern: GPU batch of %d ops in %d command buffers: encoded in %.1f us, wait %.1f us; GPU busy %.1f us "
                    "from %.1f us to %.1f us\n",
                    nops, (int)pending.count + 1, (t0 - t_begin) * 1e6, (t1 - t0) * 1e6, busy * 1e6,
                    (first - t_begin) * 1e6, (cb.GPUEndTime - t_begin) * 1e6);
            t_begin = t1;
        }
        if (cb.status != MTLCommandBufferStatusCompleted) {
            char buf[512];
            snprintf(buf, sizeof buf, "GPU batch: command failed: %s", cb.error.localizedDescription.UTF8String);
            reset();
            in_sync = 0;
            rt_error(buf);
        }
        const uint32_t *w = slots.contents;
        for (int i = 0; i < nops; i++) {
            uint32_t f = w[i * SLOT_WORDS];
            if (!f) continue;
            if (ops[i].gk && (f & 0x80000000u)) {  // gpu_fail (tern/gpuk_sim.py fail_message: the same text)
                char buf[256];
                const char *e = strchr(ops[i].gk, ';');
                snprintf(buf, sizeof buf, "gpu kernel %.*s: gpu_fail(%u) (a broken precondition: no exact result)",
                         (int)(e ? e - ops[i].gk : (long)strlen(ops[i].gk)), ops[i].gk, w[i * SLOT_WORDS + 3]);
                op_t o = ops[i];
                reset();
                in_sync = 0;
                depth = 0;  // the program ends here
                rt_error_traced(o.pcs, o.npc, buf);
            }
            for (int k = 0; k < 4; k++)
                if (ops[i].bit[k] && (f & ops[i].bit[k]) && ops[i].msg[k]) {
                    op_t o = ops[i];
                    reset();
                    in_sync = 0;
                    depth = 0;  // the program ends here
                    rt_error_traced(o.pcs, o.npc, o.msg[k]);
                }
        }
        int64_t sat = 0;
        for (int i = 0; i < nops; i++) sat += w[i * SLOT_WORDS + 1];
        for (NSUInteger i = 0; i < sat_bufs.count; i += 2) {
            id<MTLBuffer> b = sat_bufs[i];
            size_t n = [sat_bufs[i + 1] unsignedLongValue];
            const uint32_t *c = b.contents;
            for (size_t j = 0; j < n; j++) sat += c[j];
        }
        rt_isat_add(sat);
        for (size_t i = 0; i < ndefers; i++) defers[i].fn(defers[i].ctx, defers[i].arg, w + defers[i].slot * SLOT_WORDS);
        reset();
    }
    in_sync = 0;
}

// ---- the kernels of tern/metal/iops.metal

enum { K_CHECK, K_EW, K_ROPE, K_NORM, K_NORM_BWD, K_COLSUM_PART, K_COLSUM, K_DOT_PART, K_DOT_FINAL, K_TU_PART,
       K_TU_FINAL, K_TU_UPDATE, K_N };
static id<MTLComputePipelineState> pso[K_N];
static id<MTLBuffer> scratch_c, scratch_p, scratch_d;  // norm_bwd terms, their column partials; reduction partials

static void ready(void) {
    if (pso[0]) return;
    NSError *err = nil;
    id<MTLDevice> dev = rt_metal_device();
    const char *which = getenv("TERN_GPU_KERNELS");
    int hand = which && !strcmp(which, "metal");
    MTLCompileOptions *opts = [MTLCompileOptions new];
    if (!hand) opts.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:hand ? iops_source : iops_tern_source]
                                           options:opts
                                             error:&err];
    if (!lib) {
        fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
        rt_error(hand ? "metal: cannot compile tern/metal/iops.metal" : "metal: cannot compile tern/metal/iops_tern.metal");
    }
    static const char *names[K_N] = {"check_range", "ew", "rope", "norm_fwd", "norm_bwd", "colsum_part", "colsum",
                                     "dot_part", "dot_final", "tu_part", "tu_final", "tu_update"};
    for (int i = 0; i < K_N; i++) {
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
        pso[i] = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
        if (!pso[i]) rt_error("metal: cannot build an iops.metal pipeline");
    }
    if (batch_log) fprintf(stderr, "tern: GPU batch kernels from %s\n", hand ? "tern/metal/iops.metal (hand-written)"
                                                                      : "tern/gpu/iops.tern");
}

static id<MTLBuffer> grow(id<MTLBuffer> b, size_t need) {
    return b && b.length >= need ? b : [rt_metal_device() newBufferWithLength:(need ? need : 8)
                                                                     options:MTLResourceStorageModePrivate];
}

static id<MTLComputeCommandEncoder> begin(int k) {
    ready();
    id<MTLComputeCommandEncoder> e = rt_batch_encoder();
    [e setComputePipelineState:pso[k]];
    rt_gpu_fail_bind(e);  // (the status words of the kernels' gpu_fail, tern/rt_metal.m)
    return e;
}

static void bind(id<MTLComputeCommandEncoder> e, int i, const void *p, size_t bytes) {
    NSUInteger o;
    id<MTLBuffer> b = rt_metal_view(p, bytes ? bytes : 8, &o);
    [e setBuffer:b offset:o atIndex:(NSUInteger)i];
}

static void bind_slot(id<MTLComputeCommandEncoder> e, int i) {
    NSUInteger o;
    id<MTLBuffer> b = rt_batch_slot(&o);
    [e setBuffer:b offset:o atIndex:(NSUInteger)i];
}

static void grid1(id<MTLComputeCommandEncoder> e, int64_t n) {
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void rows_grid(id<MTLComputeCommandEncoder> e, int64_t rows) {  // one simdgroup per row, 8 per threadgroup
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

#define B8(n) (sizeof(int64_t) * (size_t)(n))

// flag `bit` of the current slot when some src[i] * mul is outside [lo, hi]
void rt_bq_check(const int64_t *src, int64_t n, int64_t mul, int64_t lo, int64_t hi, uint32_t bit) {
    if (n <= 0) return;
    id<MTLComputeCommandEncoder> e = begin(K_CHECK);
    struct { uint64_t n; int64_t mul, lo, hi; uint32_t bit, pad; } p = {(uint64_t)n, mul, lo, hi, bit, 0};
    bind(e, 0, src, B8(n));
    [e setBytes:&p length:sizeof p atIndex:1];
    bind_slot(e, 2);
    grid1(e, n);
}

// elementwise op (iops.metal EW_*); c / y2 may be NULL, c_n: c's length
void rt_bq_ew(int op, const int64_t *a, const int64_t *b, const int64_t *c, int64_t c_n, int64_t *y, int64_t *y2,
              int64_t n, int64_t s1, int64_t s2) {
    if (n <= 0) return;
    id<MTLComputeCommandEncoder> e = begin(K_EW);
    struct { uint64_t n; uint32_t op, pad; int64_t s1, s2; } p = {(uint64_t)n, (uint32_t)op, 0, s1, s2};
    bind(e, 0, a, B8(n));
    bind(e, 1, b ? b : a, B8(n));
    bind(e, 2, c ? c : a, c ? B8(c_n) : B8(n));
    bind(e, 3, y, B8(n));
    bind(e, 4, y2 ? y2 : y, B8(n));
    [e setBytes:&p length:sizeof p atIndex:5];
    bind_slot(e, 6);
    grid1(e, n);
}

void rt_bq_rope(const int64_t *x, const int64_t *tab, int64_t tab_n, int64_t *y, int64_t n, int64_t D, int64_t T,
                int64_t hd, int64_t half, int bwd) {
    if (n <= 0) return;
    id<MTLComputeCommandEncoder> e = begin(K_ROPE);
    uint32_t p[8] = {(uint32_t)n, (uint32_t)D, (uint32_t)T, (uint32_t)hd, (uint32_t)half, (uint32_t)bwd, 0, 0};
    bind(e, 0, x, B8(n));
    bind(e, 1, tab, B8(tab_n));
    bind(e, 2, y, B8(n));
    [e setBytes:p length:sizeof p atIndex:3];
    bind_slot(e, 4);
    grid1(e, n);
}

void rt_bq_norm(const int64_t *x, const int64_t *g, int64_t *q, int64_t *a, int64_t *rms, int64_t rows, int64_t n) {
    if (rows <= 0) return;
    id<MTLComputeCommandEncoder> e = begin(K_NORM);
    uint32_t p[2] = {(uint32_t)n, (uint32_t)rows};
    bind(e, 0, x, B8(rows * n));
    bind(e, 1, g, B8(n));
    bind(e, 2, q, B8(rows * n));
    bind(e, 3, a, B8(rows));
    bind(e, 4, rms, B8(rows));
    [e setBytes:p length:sizeof p atIndex:5];
    rows_grid(e, rows);
}

void rt_bq_norm_bwd(const int64_t *x, const int64_t *g, const int64_t *dy, int64_t *dx, int64_t *dg, int64_t rows,
                    int64_t n) {
    if (n <= 0) return;
    int64_t chunks = (rows + 63) / 64;
    scratch_c = grow(scratch_c, B8(rows * n));
    scratch_p = grow(scratch_p, B8(chunks * n));
    id<MTLComputeCommandEncoder> e = begin(K_NORM_BWD);
    uint32_t p[2] = {(uint32_t)n, (uint32_t)rows};
    bind(e, 0, x, B8(rows * n));
    bind(e, 1, g, B8(n));
    bind(e, 2, dy, B8(rows * n));
    bind(e, 3, dx, B8(rows * n));
    [e setBuffer:scratch_c offset:0 atIndex:4];
    [e setBytes:p length:sizeof p atIndex:5];
    bind_slot(e, 6);
    if (rows) rows_grid(e, rows);
    uint32_t q[4] = {(uint32_t)rows, (uint32_t)n, (uint32_t)chunks, 0};
    e = begin(K_COLSUM_PART);
    [e setBuffer:scratch_c offset:0 atIndex:0];
    [e setBuffer:scratch_p offset:0 atIndex:1];
    [e setBytes:q length:sizeof q atIndex:2];
    [e dispatchThreads:MTLSizeMake((NSUInteger)n, (NSUInteger)(chunks ? chunks : 1), 1)
        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    e = begin(K_COLSUM);
    [e setBuffer:scratch_p offset:0 atIndex:0];
    bind(e, 1, dg, B8(n));
    [e setBytes:q length:sizeof q atIndex:2];
    grid1(e, n);
}

static int64_t parts_for(int64_t n) {
    int64_t p = (n + 4095) / 4096;
    return p < 1 ? 1 : p > 512 ? 512 : p;
}

// dst[k] = idot(a, b, shift)
void rt_bq_dot(const int64_t *a, const int64_t *b, int64_t n, int64_t shift, int64_t *dst, int64_t dst_n, int64_t k) {
    int64_t parts = parts_for(n);
    scratch_d = grow(scratch_d, B8(2 * parts));
    struct { uint64_t n, k; int64_t shift; uint32_t parts, pad; } p = {(uint64_t)n, (uint64_t)k, shift, (uint32_t)parts, 0};
    id<MTLComputeCommandEncoder> e = begin(K_DOT_PART);
    bind(e, 0, a, B8(n));
    bind(e, 1, b, B8(n));
    [e setBuffer:scratch_d offset:0 atIndex:2];
    [e setBytes:&p length:sizeof p atIndex:3];
    bind_slot(e, 4);
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    e = begin(K_DOT_FINAL);
    [e setBuffer:scratch_d offset:0 atIndex:0];
    bind(e, 1, dst, B8(dst_n));
    [e setBytes:&p length:sizeof p atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// the trit update's statistics: flag bit 1 for a gradient outside int32, the u128 sum of squares into
// the slot's words 4..7
void rt_bq_tu_stats(const int64_t *G, int64_t n) {
    int64_t parts = parts_for(n);
    scratch_d = grow(scratch_d, B8(2 * parts));
    struct { uint64_t n, k; int64_t shift; uint32_t parts, pad; } p = {(uint64_t)n, 0, 0, (uint32_t)parts, 0};
    id<MTLComputeCommandEncoder> e = begin(K_TU_PART);
    bind(e, 0, G, B8(n));
    [e setBuffer:scratch_d offset:0 atIndex:1];
    [e setBytes:&p length:sizeof p atIndex:2];
    bind_slot(e, 3);
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    e = begin(K_TU_FINAL);
    [e setBuffer:scratch_d offset:0 atIndex:0];
    bind_slot(e, 1);
    [e setBytes:&p length:sizeof p atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// the trit update of W (idx: its index bytes) and its levels acc (at frac fractional bits, 0..5) from G; flips
// into the slot's word 2
void rt_bq_tu_update(uint8_t *idx, int64_t idx_n, int8_t *acc, int64_t acc_n, const int64_t *G, int64_t rows,
                     int64_t cols, int64_t groups, int64_t K, int64_t S, uint32_t key, int32_t decay, int rowmajor,
                     int frac) {
    int64_t ng = (cols + 2) / 3;
    if (rows <= 0 || ng <= 0) return;
    struct { uint32_t rows, cols, groups, ngroups; int64_t K, S; uint32_t key; int32_t decay; uint32_t rowmajor, frac; } p = {
        (uint32_t)rows, (uint32_t)cols, (uint32_t)groups, (uint32_t)ng, K, S, key, decay, (uint32_t)rowmajor,
        (uint32_t)frac};
    id<MTLComputeCommandEncoder> e = begin(K_TU_UPDATE);
    bind(e, 0, idx, (size_t)idx_n);
    bind(e, 1, acc, (size_t)acc_n);
    bind(e, 2, G, B8(rows * cols));
    [e setBytes:&p length:sizeof p atIndex:3];
    bind_slot(e, 4);
    [e dispatchThreads:MTLSizeMake((NSUInteger)ng, (NSUInteger)rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}
