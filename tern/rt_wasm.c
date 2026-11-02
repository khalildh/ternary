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

#include "rt_matvec_c.h"
#endif
