// x86-64 support for compiled tern programs (docs/linux.md, tern/x86.py).
//
// The compiler writes ARM64 assembly; on x86-64, tern/x86.py translates it instruction by
// instruction. ARM registers x0-x5 live in the SysV argument registers (rdi, rsi, rdx, rcx, r8, r9),
// x9 in r10, x19-x23 in the callee-saved rbx, r12-r15, x29 (the frame pointer) in rbp and sp in rsp.
// The remaining ones the generated code uses (x6, x7, x10, x15, x24-x28) live here, in a per-thread
// array indexed by register number: the translated code addresses them %fs-relative. C never touches
// them, so they keep their ARM meaning (x24-x28 callee-saved by the tern code's own prologues), and
// the collector scans each thread's array like its registers (tern/rt_gc.c).
//
// Also here: rt_x86_level (which native int8 kernels run, tern/rt_x86dot.h), rt_call_closure (tern/rt_conc.c has the ARM64 one) and tern_matvec_kernel, which the
// compiler emits as hand-scheduled NEON (tern/kernels.py) and the translator drops.
#if defined(__x86_64__)
#include "rt_x86dot.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The native int8 kernels' level (tern/rt_x86dot.h): the best the CPU (and the OS: AVX-512 state) supports,
// capped by TERN_X86_KERNELS=vnni|avx2|simde. Read once; every thread sees the same value.
static int x86_level = -1;

int rt_x86_level(void) {
    int l = __atomic_load_n(&x86_level, __ATOMIC_RELAXED);
    if (l >= 0) return l;
    __builtin_cpu_init();
    int best = __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw") &&
                       __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("bmi2") &&
                       __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
                   ? RT_X86_VNNI
               : __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? RT_X86_AVX2
                                                : RT_X86_SIMDE;
    l = best;
    const char *e = getenv("TERN_X86_KERNELS");
    if (e && *e) {
        int want = !strcmp(e, "vnni") ? RT_X86_VNNI : !strcmp(e, "avx2") ? RT_X86_AVX2 : !strcmp(e, "simde") ? RT_X86_SIMDE : -1;
        if (want < 0) {
            fprintf(stderr, "TERN_X86_KERNELS=%s: expected vnni, avx2 or simde\n", e);
            exit(2);
        }
        l = want < best ? want : best;
    }
    __atomic_store_n(&x86_level, l, __ATOMIC_RELAXED);
    return l;
}

__thread int64_t tern_xr[32] __attribute__((aligned(64)));

int64_t *rt_x86_regs(void) { return tern_xr; }

// rdi = closure {code, captured boxes...}, rsi = the 8 argument slots: calls code with the closure in
// x15 and the arguments in x0..x7, as translated tern code calls a function value; the result (x0)
// comes back in rax.
int64_t rt_call_closure(int64_t closure, const int64_t *args);
__asm__(
    ".text\n"
    ".p2align 4\n"
    ".globl rt_call_closure\n"
    "rt_call_closure:\n"
    "    pushq %rbp\n"
    "    movq %rsp, %rbp\n"
    "    movq %rdi, %fs:tern_xr@tpoff+120\n"
    "    movq %rsi, %rax\n"
    "    movq 48(%rax), %r11\n"
    "    movq %r11, %fs:tern_xr@tpoff+48\n"
    "    movq 56(%rax), %r11\n"
    "    movq %r11, %fs:tern_xr@tpoff+56\n"
    "    movq (%rax), %rdi\n"
    "    movq 8(%rax), %rsi\n"
    "    movq 16(%rax), %rdx\n"
    "    movq 24(%rax), %rcx\n"
    "    movq 32(%rax), %r8\n"
    "    movq 40(%rax), %r9\n"
    "    movq %fs:tern_xr@tpoff+120, %r10\n"
    "    movq (%r10), %r10\n"
    "    call *%r10\n"
    "    popq %rbp\n"
    "    ret\n");

// The BitLinear table-lookup matvec of tern/kernels.py, in C: for each block of 64 rows and each group
// g of 3 columns, row r adds lo[e] + 16 * hi[e] of the group's tables, e = idx[(block * groups + g) * 64
// + r]. Exact (integer sums), so the result is the NEON kernel's.
void tern_matvec_kernel(const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups, int64_t *out) {
    for (int64_t b = 0; b < blocks; b++) {
        int32_t acc[64];
        memset(acc, 0, sizeof acc);
        for (int64_t g = 0; g < groups; g++) {
            const uint8_t *e = idx + (b * groups + g) * 64;
            const int8_t *t = luts + g * 64;
            int16_t tab[32];
            for (int i = 0; i < 32; i++) tab[i] = (int16_t)(t[i] + 16 * t[32 + i]);
            for (int r = 0; r < 64; r++) acc[r] += tab[e[r] & 31];
            if ((g & 0xfffff) == 0xfffff) {  // (|acc| grows by <= 408 per group)
                for (int r = 0; r < 64; r++) out[b * 64 + r] += acc[r];
                memset(acc, 0, sizeof acc);
            }
        }
        for (int r = 0; r < 64; r++) out[b * 64 + r] += acc[r];
    }
}
#endif
