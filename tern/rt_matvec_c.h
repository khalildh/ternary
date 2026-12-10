// tern_matvec_kernel in C, for the targets whose compiled code can't run the hand-scheduled NEON kernel the compiler
// emits (tern/kernels.py): x86-64 (tern/rt_x86.c) and WebAssembly (tern/rt_wasm.c). Included by one of them.
#include <stdint.h>
#include <string.h>

// The BitLinear table-lookup matvec of tern/kernels.py, in C: for each block of 64 rows and each group
// g of 3 columns, row r adds lo[e] + 16 * hi[e] of the group's tables, e = idx[(block * groups + g) * 64
// + r]. Exact (integer sums), so the result is the NEON kernel's.
static void tern_matvec_kernel_c(const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups, int64_t *out) {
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

#if defined(__x86_64__)
// The same sums with x86's in-register table lookups (the T-MAC / "byte-permute register LUT" pattern), picked by
// rt_x86_level (tern/rt_x86.c; TERN_X86_KERNELS caps it). Each group's table t[e] = lo[e] + 16 hi[e] is at most 408
// in magnitude (|l|, |h| <= 8, three terms each), so 64 groups sum exactly in int16 lanes before moving to int32,
// and int32 never overflows below 2^20 groups (2^20 * 408 < 2^29). Bit-identical to tern_matvec_kernel_c
// (tests/test_x86_kernels.py, test_matvec_levels).
#include <immintrin.h>
#include <stdlib.h>

// AVX-512BW: the group's 32 int16 table entries fill one register; vpermw looks up 32 rows at once (the pattern
// e <= 31 is the permutation's 5-bit index as is).
RT_TGT_VNNI static void tern_matvec_kernel_512(const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups,
                                               int64_t *out) {
    int16_t *tab = aligned_alloc(64, (size_t)groups * 64 + 64);
    if (!tab) abort();
    for (int64_t g = 0; g < groups; g++) {
        __m512i lo = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(luts + g * 64)));
        __m512i hi = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(luts + g * 64 + 32)));
        _mm512_store_si512(tab + g * 32, _mm512_add_epi16(lo, _mm512_slli_epi16(hi, 4)));
    }
    for (int64_t b = 0; b < blocks; b++) {
        __m512i a[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
        const uint8_t *e = idx + b * groups * 64;
        for (int64_t g0 = 0; g0 < groups; g0 += 64) {
            int64_t g1 = g0 + 64 < groups ? g0 + 64 : groups;
            __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
            for (int64_t g = g0; g < g1; g++) {
                __m512i t = _mm512_load_si512(tab + g * 32), i = _mm512_loadu_si512(e + g * 64);
                s0 = _mm512_add_epi16(s0, _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(i)), t));
                s1 = _mm512_add_epi16(s1, _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(i, 1)), t));
            }
            a[0] = _mm512_add_epi32(a[0], _mm512_cvtepi16_epi32(_mm512_castsi512_si256(s0)));
            a[1] = _mm512_add_epi32(a[1], _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s0, 1)));
            a[2] = _mm512_add_epi32(a[2], _mm512_cvtepi16_epi32(_mm512_castsi512_si256(s1)));
            a[3] = _mm512_add_epi32(a[3], _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s1, 1)));
        }
        for (int q = 0; q < 4; q++) {
            int64_t *o = out + b * 64 + q * 16;
            _mm512_storeu_si512(o, _mm512_add_epi64(_mm512_loadu_si512(o), _mm512_cvtepi32_epi64(_mm512_castsi512_si256(a[q]))));
            _mm512_storeu_si512(o + 8, _mm512_add_epi64(_mm512_loadu_si512(o + 8),
                                                        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a[q], 1))));
        }
    }
    free(tab);
}

// AVX2: the int8 tables as two 16-entry halves, vpshufb on e & 15 in each, blended on bit 4 of e (NEON's two-register
// TBL); lo + 16 hi widened to int16.
RT_TGT_AVX2 static void tern_matvec_kernel_avx2(const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups,
                                                int64_t *out) {
    const __m256i m15 = _mm256_set1_epi8(15), b4 = _mm256_set1_epi8(16);
    for (int64_t b = 0; b < blocks; b++) {
        __m256i a[8];
        for (int q = 0; q < 8; q++) a[q] = _mm256_setzero_si256();
        const uint8_t *e = idx + b * groups * 64;
        for (int64_t g0 = 0; g0 < groups; g0 += 64) {
            int64_t g1 = g0 + 64 < groups ? g0 + 64 : groups;
            __m256i s[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
            for (int64_t g = g0; g < g1; g++) {
                const int8_t *t = luts + g * 64;
                __m256i lA = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)t));
                __m256i lB = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(t + 16)));
                __m256i hA = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(t + 32)));
                __m256i hB = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(t + 48)));
                for (int h = 0; h < 2; h++) {
                    __m256i i = _mm256_loadu_si256((const __m256i *)(e + g * 64 + 32 * h)), il = _mm256_and_si256(i, m15);
                    __m256i sel = _mm256_cmpeq_epi8(_mm256_and_si256(i, b4), b4);
                    __m256i lo = _mm256_blendv_epi8(_mm256_shuffle_epi8(lA, il), _mm256_shuffle_epi8(lB, il), sel);
                    __m256i hi = _mm256_blendv_epi8(_mm256_shuffle_epi8(hA, il), _mm256_shuffle_epi8(hB, il), sel);
                    s[2 * h] = _mm256_add_epi16(s[2 * h], _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(lo)),
                        _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(hi)), 4)));
                    s[2 * h + 1] = _mm256_add_epi16(s[2 * h + 1], _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(lo, 1)),
                        _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(hi, 1)), 4)));
                }
            }
            for (int q = 0; q < 4; q++) {
                a[2 * q] = _mm256_add_epi32(a[2 * q], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s[q])));
                a[2 * q + 1] = _mm256_add_epi32(a[2 * q + 1], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s[q], 1)));
            }
        }
        for (int q = 0; q < 8; q++) {
            int64_t *o = out + b * 64 + q * 8;
            _mm256_storeu_si256((__m256i *)o, _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)o),
                                                               _mm256_cvtepi32_epi64(_mm256_castsi256_si128(a[q]))));
            _mm256_storeu_si256((__m256i *)(o + 4), _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(o + 4)),
                                                                     _mm256_cvtepi32_epi64(_mm256_extracti128_si256(a[q], 1))));
        }
    }
}

static void tern_matvec_kernel_level(int level, const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups,
                                     int64_t *out) {
    if (level >= RT_X86_VNNI) tern_matvec_kernel_512(idx, luts, blocks, groups, out);
    else if (level >= RT_X86_AVX2) tern_matvec_kernel_avx2(idx, luts, blocks, groups, out);
    else tern_matvec_kernel_c(idx, luts, blocks, groups, out);
}

void tern_matvec_kernel(const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups, int64_t *out) {
    tern_matvec_kernel_level(rt_x86_level(), idx, luts, blocks, groups, out);
}
#else
void tern_matvec_kernel(const uint8_t *idx, const int8_t *luts, int64_t blocks, int64_t groups, int64_t *out) {
    tern_matvec_kernel_c(idx, luts, blocks, groups, out);
}
#endif
