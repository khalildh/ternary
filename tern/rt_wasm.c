// WebAssembly support for compiled tern programs (docs/wasm.md, tern/wasm.py).
//
// The compiler writes ARM64 assembly; for WebAssembly (wasm64: 64-bit memory, so the runtime's structs have the
// layout the compiled code expects), tern/wasm.py translates it. The ARM registers live here, in memory: x0..x30 in
// tern_wr (the collector scans it like a thread's registers, tern/rt_gc.c) and the SIMD / float registers v0..v31
// in tern_wv (16 bytes each; d registers are their low 8 bytes). sp is Emscripten's stack pointer, shared with C,
// so the shadow stack in linear memory holds both C's and the tern code's frames, and the collector scans it.
//
// The translated tern code is one C function per tern function, driven by a loop (tern_run in the program's generated
// main.c): a function returns to it where the tern code goes next (a call's callee, a return point), so WebAssembly's
// call stack stays flat and tern frames live only on the tern stack. A function's address is an id, TERN_FN_TAG | its
// index (never a valid C function pointer, which is a small table index). Arguments and results are in the register file, as on ARM. C
// calls tern code through the trampolines here, which enter tern_run by id: rt_wasm_call for the loop bodies of
// tern/rt_par.c, rt_wasm_print for printers (a printer is a tern function or a C one: rt_print_int), rt_call_closure
// for function values. A call site's return address is a small integer the translator assigns (also in tern_pos_table), stored
// in x30 before every call, so rt_error finds the tern source position from {x29, x30} (rt_wasm_frame) as on ARM.
// One thread: no tasks, the parallel loops run on the caller (tern/rt_platform.h).
#if defined(__wasm__)
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// x0..x30 (slot 31 unused), then the root stack: the trampolines below keep the heap pointers they pass to tern code
// here while it runs (in C locals they would be invisible to the collector, which runs only at the tern code's
// safepoints, tern/rt_gc.c). The collector scans all of it.
#define ROOTS 256
int64_t tern_wr[32 + ROOTS] __attribute__((aligned(16)));
uint64_t tern_wv[64] __attribute__((aligned(16)));
static int nroots;

int64_t *rt_wasm_regs(void) { return tern_wr; }

void rt_error(const char *msg);
static void push_root(int64_t v) {
    if (nroots == ROOTS) rt_error("calls from C into tern code nested too deeply (WebAssembly)");
    tern_wr[32 + nroots++] = v;
}
static void pop_roots(int n) {
    for (int i = 0; i < n; i++) tern_wr[32 + --nroots] = 0;
}

#define TERN_FN_TAG ((uint64_t)0x7e57 << 48)

int rt_wasm_is_tern(const void *f) { return ((uint64_t)(uintptr_t)f >> 48) == 0x7e57; }

void rt_wasm_bad_call(int64_t target) {
    char msg[96];
    snprintf(msg, sizeof msg, "internal: a call to %#llx, not a tern function (WebAssembly)", (unsigned long long)target);
    rt_error(msg);
}

// Entered with a tern function's id; the generated program defines it (this default is for C-only programs).
__attribute__((weak)) void tern_enter(int64_t fid) { rt_wasm_bad_call(fid); }

// fn(a, b) for a translated tern function fn: the result is its x0.
int64_t rt_wasm_call(const void *fn, int64_t a, int64_t b) {
    int64_t save29 = tern_wr[29], save30 = tern_wr[30];
    push_root(a), push_root(b);
    tern_wr[0] = a, tern_wr[1] = b, tern_wr[30] = 0;  // (x30 = 0: tern_run returns to C; the frame walk ends here)
    if (!rt_wasm_is_tern(fn)) rt_wasm_bad_call((int64_t)(uintptr_t)fn);
    tern_enter((int64_t)(uintptr_t)fn);
    int64_t r = tern_wr[0];
    pop_roots(2);
    tern_wr[29] = save29, tern_wr[30] = save30;
    return r;
}

// closure {code, captured boxes...}, the 8 argument slots: code called with the closure in x15 and the arguments in
// x0..x7, as compiled tern code calls a function value; the result is x0.
int64_t rt_call_closure(int64_t closure, const int64_t *args) {
    int64_t save29 = tern_wr[29], save30 = tern_wr[30];
    push_root(closure);
    for (int i = 0; i < 8; i++) push_root(args[i]), tern_wr[i] = args[i];
    tern_wr[15] = closure, tern_wr[30] = 0;
    tern_enter(*(const int64_t *)(uintptr_t)closure);
    int64_t r = tern_wr[0];
    pop_roots(9);
    tern_wr[29] = save29, tern_wr[30] = save30;
    return r;
}

// A printer (rt_print_list's element printer, rt_show_via's): a tern function's id, or a C function.
void rt_wasm_print(void (*p)(int64_t), int64_t x) {
    if (rt_wasm_is_tern((const void *)p)) rt_wasm_call((const void *)p, x, 0);
    else p(x);
}

// The tern code's stack (sp is x31 of the register file): its own block of linear memory, so its frame records
// (x29 chains, scanned for error positions) and spilled values (scanned by the collector: rt_wasm_stack) stay apart
// from C's shadow stack. A function's entry checks the bound: deep recursion reports what the native guard page does.
#define TERN_STACK_BYTES ((size_t)16 << 20)
#define TERN_STACK_MARGIN ((size_t)256 << 10)  // left for rt_error (and an on_error handler) after an overflow
static int64_t tern_stack[TERN_STACK_BYTES / 8] __attribute__((aligned(16)));
const char *tern_stack_limit = (const char *)tern_stack + TERN_STACK_MARGIN;

int64_t rt_wasm_stack_top(void) { return (int64_t)(uintptr_t)(tern_stack + TERN_STACK_BYTES / 8); }

// the live part of the tern stack: [sp, top)
void rt_wasm_stack(void **lo, void **hi) {
    *lo = (void *)(uintptr_t)tern_wr[31];
    *hi = (void *)(tern_stack + TERN_STACK_BYTES / 8);
}

void rt_wasm_overflow(void) {
    tern_stack_limit = (const char *)tern_stack;  // (the handler may recurse a little)
    rt_error("stack overflow (recursion too deep)");
}

// The frame record rt_error's frame would have on ARM: {the caller's frame pointer, the return address}.
void **rt_wasm_frame(void) {
    static void *rec[2];
    rec[0] = (void *)(uintptr_t)tern_wr[29];
    rec[1] = (void *)(uintptr_t)tern_wr[30];
    return rec;
}

// ---- WebGPU (tern/wasm_webgpu.js): integer matmuls (int8, trits, int64), exact

#include <emscripten.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int a8, b8;
    const void *A, *B;
    int64_t *C;
    int64_t a_n, b_n, M, N, K, sam, sak, sbk, sbn, nb, bshape[4], bsa[4], bsb[4];
} mm_job;  // tern/rt_tensor.c rt_tensor_mm_job

#ifdef TERN_WASM_NO_JSPI
// the 32-bit build (tern/wasm.py bits=32: Safari has no JSPI, so WebAssembly can't wait for the GPU): no GPU, the
// matmuls stay on the CPU and a gpu kernel's launch fails
static int wgpu_ready_js(void) { return 0; }
static int wgpu_mm_js(const void *A, const void *B, int64_t batches, int64_t M, int64_t N, int64_t K4, int64_t la,
                      int64_t lb, void *C) {
    (void)A, (void)B, (void)batches, (void)M, (void)N, (void)K4, (void)la, (void)lb, (void)C;
    return 0;
}
#else
EM_JS(int, wgpu_ready_js, (void), { return Module["ternGPU"] && Module["ternGPU"].device ? 1 : 0; });
EM_ASYNC_JS(int, wgpu_mm_js, (const void *A, const void *B, int64_t batches, int64_t M, int64_t N, int64_t K4,
                              int64_t la, int64_t lb, void *C), {
    return await Module["ternGPU"].mm(A, B, batches, M, N, K4, la, lb, C);
});
#endif

// a product of `work` multiply-adds goes to the GPU: a page turned it on (Module.ternGPU.init) and it is big enough
// (TERN_WEBGPU_MIN, default 2^22: below it the copies cost more than the CPU's kernels)
int rt_wasm_gpu_route(int64_t work) {
    static int64_t min_work = -1;
    if (min_work < 0) {
        const char *e = getenv("TERN_WEBGPU_MIN");
        min_work = e && *e ? atoll(e) : (int64_t)1 << 22;
    }
    return work >= min_work && wgpu_ready_js();
}

// The limbs of a matmul operand: a 1-byte operand (int8, trits) is one plane of its raw values; an int64 operand is
// split into balanced base-128 digits, v = sum_i d_i 128^i with d_i in [-64, 63], as few as its largest |v| needs (up
// to 10, which hold any int64). Every digit fits int8, so each limb pair's dot product is exact in int32 on the GPU.
static int64_t limbs_needed(const int64_t *v, int64_t n) {
    uint64_t m = 0;
    for (int64_t i = 0; i < n; i++) {
        uint64_t a = v[i] < 0 ? (uint64_t)0 - (uint64_t)v[i] : (uint64_t)v[i];
        if (a > m) m = a;
    }
    int64_t L = 1;
    for (__int128 cap = 63; (__int128)m > cap && L < 10; L++) cap = cap * 128 + 63;  // L digits reach 63 (128^L - 1)/127
    return L;
}

static void put_digits(int8_t *dst, int64_t plane, int64_t L, int64_t v) {  // plane: bytes between planes
    __int128 x = v;
    for (int64_t i = 0; i < L; i++) {
        int64_t d = (int64_t)(((x + 64) & 127)) - 64;
        dst[i * plane] = (int8_t)d;
        x = (x - d) >> 7;
    }
}

// C = A @ B for integer operands (int8 / trits, or int64; any strides, batch axes as the job's) on WebGPU: the limbs
// packed into contiguous int8 rows (B transposed, k padded to a multiple of 4); the GPU sums each limb pair's products
// in int32 (exact: |d_a d_b| <= 2^14, K < 2^17) and adds them, shifted by 7 (i + j), into a 64-bit sum (two u32
// words, wrapping as int64 does). 0: not done (the CPU computes it).
int rt_wasm_mm_gpu(const mm_job *j) {
    if (j->K <= 0 || j->K >= ((int64_t)1 << 17)) return 0;
    int64_t batches = 1, M = j->M, N = j->N, K = j->K, K4 = (K + 3) / 4, K4b = K4 * 4;
    for (int64_t d = 0; d < j->nb; d++) batches *= j->bshape[d];
    // the batch offsets of A and B, once
    int64_t *offa = malloc(sizeof(int64_t) * (size_t)batches), *offb = malloc(sizeof(int64_t) * (size_t)batches);
    if (!offa || !offb) return free(offa), free(offb), 0;
    for (int64_t t = 0; t < batches; t++) {
        int64_t oa = 0, ob = 0, rest = t;
        for (int64_t d = j->nb - 1; d >= 0; d--) {  // t in mixed radix over the batch shape
            int64_t i = rest % j->bshape[d];
            rest /= j->bshape[d];
            oa += i * j->bsa[d], ob += i * j->bsb[d];
        }
        offa[t] = oa, offb[t] = ob;
    }
    int64_t la = 1, lb = 1;
    if (!j->a8) la = limbs_needed(j->A, j->a_n);
    if (!j->b8) lb = limbs_needed(j->B, j->b_n);
    int64_t pa = batches * M * K4b, pb = batches * N * K4b;  // bytes per plane
    int8_t *A = calloc((size_t)(la * pa), 1), *B = calloc((size_t)(lb * pb), 1);
    uint32_t *C = malloc(sizeof(uint32_t) * 2 * (size_t)(batches * M * N));
    int ok = 0;
    if (A && B && C) {
        for (int64_t t = 0; t < batches; t++) {
            for (int64_t m = 0; m < M; m++)
                for (int64_t k = 0; k < K; k++) {
                    int64_t src = offa[t] + m * j->sam + k * j->sak, dst = (t * M + m) * K4b + k;
                    if (j->a8) A[dst] = ((const int8_t *)j->A)[src];
                    else put_digits(A + dst, pa, la, ((const int64_t *)j->A)[src]);
                }
            for (int64_t n = 0; n < N; n++)
                for (int64_t k = 0; k < K; k++) {
                    int64_t src = offb[t] + k * j->sbk + n * j->sbn, dst = (t * N + n) * K4b + k;
                    if (j->b8) B[dst] = ((const int8_t *)j->B)[src];
                    else put_digits(B + dst, pb, lb, ((const int64_t *)j->B)[src]);
                }
        }
        ok = wgpu_mm_js(A, B, batches, M, N, K4, la, lb, C);
        if (ok)
            for (int64_t i = 0; i < batches * M * N; i++) j->C[i] = (int64_t)((uint64_t)C[2 * i] | (uint64_t)C[2 * i + 1] << 32);
    }
    free(A), free(B), free(C), free(offa), free(offb);
    return ok;
}

// ---- `gpu kernel`s on WebGPU: launch(k, groups, args...) (tern/gpuk_wgsl.py's WGSL, tern/wasm_webgpu.js)
//
// src: the program's kernels, one WGSL module each; sig, argv, groups as for tern/rt_cuda.c's rt_gpuk_launch (the
// same checks and messages); scalars go as 32-bit words (64-bit ones as two, low first; a float as its float32 bits).
// The interpreter (tern/gpuk_sim.py) defines what a kernel computes.
//
// Batches (docs/wasm.md "Training on WebGPU"): between gpu_batch_begin and gpu_batch_end a launch is only queued
// (wasm_webgpu.js gpu.queue: no wait, so no JSPI suspension); the tensors' device copies stay in GPU buffers across
// the batch's launches, keyed by their host bytes, and the end waits once and copies back what the kernels wrote.
// TERN_GPU_RESIDENT=1 keeps the copies on the GPU across batches as well (tern/rt_cuda.c's mode, with its read and
// write barrier: rt_batch_writes / rt_batch_sync_range / rt_batch_invalidate, called by tern/rt_tensor.c). A
// launch outside a batch is a batch of one: its results are back on the host when it returns.

typedef struct { int64_t len, cap; int64_t *items; } list_t;  // as in tern/rt.c

typedef struct {
    int64_t dtype, rank, size;
    char *data;
    int64_t *buf;  // (tbuf_t: its first field is the version, bumped when the data change)
    int64_t shape[6], stride[6];
} gk_tensor_t;  // tern/rt_tensor.c tensor_t

static int gk_esize(int64_t d) { return d == 0 || d == 1 ? 1 : d == 2 ? 2 : d == 4 || d == 6 ? 8 : 4; }

EM_JS(int, wgpu_queue_js, (const char *src, const char *name, const char *tname, int64_t nb, const int64_t *bufs,
                           const uint32_t *words, int64_t nwords, const int64_t *g, char *err, int64_t errlen), {
    return Module["ternGPU"].queue(src, name, tname, nb, bufs, words, nwords, g, err, errlen);
});
#ifdef TERN_WASM_NO_JSPI
// the 32-bit build (tern/wasm.py bits=32: Safari has no JSPI, so WebAssembly can't wait for the GPU): no GPU; a gpu
// kernel's launch fails before anything is queued (rt_gpuk_launch), so these are never reached
static int wgpu_prepare_js(const char *src, const char *name, char *err, int64_t errlen) {
    (void)src, (void)name, (void)err, (void)errlen;
    return 2;
}
static int wgpu_flush_js(int keep, char *err, int64_t errlen) {
    (void)keep, (void)err, (void)errlen;
    return 0;
}
static int wgpu_sync_js(const void *lo, const void *hi, char *err, int64_t errlen) {
    (void)lo, (void)hi, (void)err, (void)errlen;
    return 0;
}
#else
EM_ASYNC_JS(int, wgpu_prepare_js, (const char *src, const char *name, char *err, int64_t errlen), {
    return await Module["ternGPU"].prepare(src, name, err, errlen);
});
EM_ASYNC_JS(int, wgpu_flush_js, (int keep, char *err, int64_t errlen), {
    return await Module["ternGPU"].flush(keep, err, errlen);
});
EM_ASYNC_JS(int, wgpu_sync_js, (const void *lo, const void *hi, char *err, int64_t errlen), {
    return await Module["ternGPU"].sync(lo, hi, err, errlen);
});
#endif
EM_JS(int, wgpu_dirty_js, (const void *lo, const void *hi), { return Module["ternGPU"].dirty(lo, hi); });
EM_JS(void, wgpu_invalidate_js, (const void *lo, const void *hi), { Module["ternGPU"].invalidate(lo, hi); });
EM_JS(int, wgpu_held_js, (const void *lo), { return Module["ternGPU"].held(lo); });

static int batch_depth, gpu_used;  // (gpu_used: a launch ran, so device copies may exist)

// TERN_GPU_RESIDENT=1: device copies stay across batches (tern/rt_cuda.c resident_mode)
static int resident_mode(void) {
    static int m = -1;
    if (m < 0) {
        const char *s = getenv("TERN_GPU_RESIDENT");
        m = s && !strcmp(s, "1");
    }
    return m;
}

// The tensors whose bytes have device copies, as GC roots: a tensor the tern code drops mid-batch must not be
// collected while a device copy of its bytes may still be written back over them (tern/rt_cuda.c keep_add).
void rt_gc_extra_roots(const void *lo, const void *hi);  // tern/rt_gc.c
static const void **keep;
static int nkeep, capkeep;

static void keep_add(const void *t) {
    for (int i = 0; i < nkeep; i++)
        if (keep[i] == t) return;
    if (nkeep == capkeep) {
        capkeep = capkeep ? 2 * capkeep : 64;
        keep = realloc(keep, (size_t)capkeep * sizeof *keep);
        if (!keep) rt_error("out of memory");
    }
    keep[nkeep++] = t;
    rt_gc_extra_roots(keep, keep + nkeep);  // (republished: realloc may have moved the array)
}

// after a flush: keep only the tensors whose bytes still have a device copy
static void keep_prune(void) {
    int n = 0;
    for (int i = 0; i < nkeep; i++)
        if (wgpu_held_js(((const gk_tensor_t *)keep[i])->data)) keep[n++] = keep[i];
    nkeep = n;
    rt_gc_extra_roots(n ? keep : NULL, n ? keep + n : NULL);
}

// a failed flush or sync (r: 1 gpu_fail, err "NAME CODE"; 2 a message)
static void gpu_failed(int r, const char *what, const char *err) {
    char msg[600];
    if (r == 1) {
        char name[128] = "";
        long long code = 0;
        sscanf(err, "%127s %lld", name, &code);
        snprintf(msg, sizeof msg, "gpu kernel %s: gpu_fail(%lld) (a broken precondition: no exact result)", name, code);
    } else {
        snprintf(msg, sizeof msg, "%s: %s", what, err);
    }
    rt_error(msg);
}

static void flush(int keepcopies) {
    char err[400] = "";
    int r = wgpu_flush_js(keepcopies, err, (int64_t)sizeof err);
    if (keepcopies) keep_prune();
    else {
        nkeep = 0;
        rt_gc_extra_roots(NULL, NULL);
    }
    if (r) gpu_failed(r, "gpu batch", err);
}

int64_t rt_gpu_batch_begin(void) {
    extern int rt_metal_device_mode(void);  // tern/rt_nogpu.c: validates TERN_DEVICE, as the others' begin does
    rt_metal_device_mode();
    batch_depth++;
    return 0;
}

int64_t rt_gpu_batch_end(void) {
    if (batch_depth > 0 && --batch_depth == 0 && gpu_used) flush(resident_mode());
    return 0;
}

// the read barrier (tern/rt_tensor.c): may device copies hold newer bytes of [lo, hi)? Then sync them first.
int rt_batch_writes(const void *lo, const void *hi) { return gpu_used && wgpu_dirty_js(lo, hi); }

void rt_batch_sync_range(const void *lo, const void *hi) {
    if (!gpu_used) return;
    char err[400] = "";
    int r = wgpu_sync_js(lo, hi, err, (int64_t)sizeof err);
    if (r) gpu_failed(r, "gpu read barrier", err);
}

void rt_batch_sync(void) { rt_batch_sync_range(NULL, NULL); }

// the host is about to write [lo, hi): its device copies go (the caller synced them first)
void rt_batch_invalidate(const void *lo, const void *hi) {
    if (gpu_used) wgpu_invalidate_js(lo, hi);
}

void rt_batch_wait(void) { rt_batch_sync_range(NULL, NULL); }  // (the queued work done, and its results back)

void rt_gpuk_launch(const char *src, const char *mname, const char *sig, const int64_t *argv, int64_t groups,
                    int64_t groups_list) {
    char msg[600], name[128];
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
    struct { char kind, code; const char *name; int nlen; } ps[64];
    int np = 0;
    for (const char *p = strchr(sig, ';'); p && np < 64; p = strchr(p + 1, ';')) {
        const char *q = p + 1, *c = strchr(q, ':'), *e = strchr(q, ';');
        ps[np].kind = q[0];
        ps[np].code = q[1];  // a scalar's type code, or 'c' for a buffer the kernel never writes
        ps[np].name = c + 1;
        ps[np].nlen = (int)((e ? e : c + 1 + strlen(c + 1)) - (c + 1));
        np++;
    }
    int64_t bufs[4 * 64], nb = 0, nw = 0;
    uint32_t words[128];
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
            bufs[4 * nb] = (int64_t)(uintptr_t)t->data, bufs[4 * nb + 1] = t->size * gk_esize(t->dtype);
            bufs[4 * nb + 2] = ps[k].code != 'c', bufs[4 * nb + 3] = gk_esize(t->dtype), nb++;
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
            if (ps[k].code == 'l' || ps[k].code == 'L') {
                words[nw++] = (uint32_t)(uint64_t)v, words[nw++] = (uint32_t)((uint64_t)v >> 32);
            } else if (ps[k].code == 'f') {  // a float32: its bits (the kernels' soft floats read them)
                double d;
                memcpy(&d, &v, 8);
                float f = (float)d;
                memcpy(&words[nw++], &f, 4);
            } else {
                words[nw++] = (uint32_t)v;
            }
        }
    }
    if (g[0] == 0 || g[1] == 0 || g[2] == 0) return;
#ifdef TERN_WASM_NO_JSPI
    snprintf(msg, sizeof msg, "launch %s: no GPU in the 32-bit WebAssembly build (it has no JSPI to wait for WebGPU)", name);
    rt_error(msg);
#endif
    char err[400] = "";
    int r;
    gpu_used = 1;
    int flushes = 0, budget_flushes = 0;
    for (;;) {
        r = wgpu_queue_js(src, mname, name, nb, bufs, words, nw, g, err, (int64_t)sizeof err);
        if (r == 4) {  // its module isn't compiled yet: compile it (the browser's messages if it rejects it)
            r = wgpu_prepare_js(src, mname, err, (int64_t)sizeof err);
            if (r) break;
            continue;
        }
        if (r == 5) {  // bounded device working set: exact readback, release copies/GC roots, then retry
            if (++budget_flushes > 1) {
                snprintf(err, sizeof err, "device working-set flush did not make progress");
                r = 2;
                break;
            }
            flush(0);
            continue;
        }
        if (r == 3) {  // a buffer partly overlapping device copies: every copy back to the host, then again
            if (++flushes > 1) {
                snprintf(err, sizeof err, "its buffers overlap in a way WebGPU can't bind (views of one tensor)");
                r = 2;
                break;
            }
            flush(0);
            continue;
        }
        break;
    }
    if (r) {
        snprintf(msg, sizeof msg, "launch %s: %s", name, err);
        rt_error(msg);
    }
    for (int k = 0; k < np; k++)
        if (ps[k].kind == 'b') keep_add((const void *)argv[k]);
    if (!batch_depth) {  // a batch of one: the results back on the host now
        char e2[400] = "";
        r = wgpu_sync_js(NULL, NULL, e2, (int64_t)sizeof e2);
        if (!resident_mode()) flush(0);
        else keep_prune();
        if (r) gpu_failed(r, "launch", e2);
    }
    for (int k = 0, b = 0; k < np; k++)  // written tensors: their data changed (their cached views are stale)
        if (ps[k].kind == 'b') {
            const gk_tensor_t *t = (const gk_tensor_t *)argv[k];
            if (bufs[4 * b++ + 2] && t->buf) t->buf[0]++;
        }
}

#include "rt_matvec_c.h"
#endif
