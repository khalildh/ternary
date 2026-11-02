// WebAssembly support for compiled tern programs (docs/wasm.md, tern/wasm.py).
//
// The compiler writes ARM64 assembly; for WebAssembly (wasm64: 64-bit memory, so the runtime's structs have the
// layout the compiled code expects), tern/wasm.py translates it. The ARM registers live here, in memory: x0..x30 in
// tern_wr (the collector scans it like a thread's registers, tern/rt_gc.c) and the SIMD / float registers v0..v31
// in tern_wv (16 bytes each; d registers are their low 8 bytes). sp is Emscripten's stack pointer, shared with C,
// so the shadow stack in linear memory holds both C's and the tern code's frames, and the collector scans it.
//
// Every translated function has the WebAssembly type () -> (): its arguments and results are in the register file,
// as on ARM. Calls from C into tern code go through the trampolines here (an indirect call needs the callee's exact
// type): rt_wasm_call for the loop bodies of tern/rt_par.c and rt_show_via's printers, rt_call_closure for function
// values. A call site's return address is a small integer the translator assigns (also in tern_pos_table), stored
// in x30 before every call, so rt_error finds the tern source position from {x29, x30} (rt_wasm_frame) as on ARM.
// One thread: no tasks, the parallel loops run on the caller (tern/rt_platform.h).
#if defined(__wasm__)
#include <stdint.h>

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

typedef void (*tern_fn)(void);

// fn(a, b) for a translated tern function fn: the result is its x0.
int64_t rt_wasm_call(const void *fn, int64_t a, int64_t b) {
    int64_t save29 = tern_wr[29], save30 = tern_wr[30];
    push_root(a), push_root(b);
    tern_wr[0] = a, tern_wr[1] = b, tern_wr[30] = 0;  // (x30 = 0: the frame walk ends at C)
    ((tern_fn)fn)();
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
    ((tern_fn)(uintptr_t) * (const int64_t *)(uintptr_t)closure)();
    int64_t r = tern_wr[0];
    pop_roots(9);
    tern_wr[29] = save29, tern_wr[30] = save30;
    return r;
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
