// tern_matvec_kernel in C, for the targets whose compiled code can't run the hand-scheduled NEON kernel the compiler
// emits (tern/kernels.py): x86-64 (tern/rt_x86.c) and WebAssembly (tern/rt_wasm.c). Included by one of them.
#include <stdint.h>
#include <string.h>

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
