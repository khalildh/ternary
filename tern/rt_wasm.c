// WebAssembly support for compiled tern programs (docs/wasm.md, tern/wasm.py).
//
// The compiler writes ARM64 assembly; for WebAssembly (wasm64: 64-bit memory, so the runtime's structs have the
// layout the compiled code expects), tern/wasm.py translates it. The ARM registers live here, in memory: x0..x30 in
// tern_wr (the collector scans it like a thread's registers, tern/rt_gc.c) and the SIMD / float registers v0..v31
// in tern_wv (16 bytes each; d registers are their low 8 bytes). sp is Emscripten's stack pointer, shared with C,
// so the shadow stack in linear memory holds both C's and the tern code's frames, and the collector scans it.
//
// The translated tern code is one C function (tern_run in the program's generated C): a tern call is a jump, so tern
// frames live only on the tern stack, and a function's address is an id, TERN_FN_TAG | its index (never a valid C
// function pointer, which is a small table index). Arguments and results are in the register file, as on ARM. C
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

EM_JS(int, wgpu_ready_js, (void), { return Module["ternGPU"] && Module["ternGPU"].device ? 1 : 0; });
EM_ASYNC_JS(int, wgpu_mm_js, (const void *A, const void *B, int64_t batches, int64_t M, int64_t N, int64_t K4,
                              int64_t la, int64_t lb, void *C), {
    return await Module["ternGPU"].mm(A, B, batches, M, N, K4, la, lb, C);
});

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

#include "rt_matvec_c.h"
#endif
