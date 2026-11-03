// Native x86-64 int8 dot products for the runtime's integer matrix products (docs/linux.md, "x86 kernels").
//
// On x86-64 the runtime's NEON kernels compile through SIMDe (tern/rt_neon.h): an int8 dot product becomes
// SIMDe's vmull_s8 / vpadalq_s16, several SSE instructions per NEON one. These kernels compute the same dot
// products with the CPU's own instructions, chosen at run time (rt_x86_level, tern/rt_x86.c):
//   - RT_X86_VNNI: AVX-512 VNNI, vpdpbusd (64 int8 products per instruction, summed by fours into int32 lanes);
//   - RT_X86_AVX2: AVX2 (and FMA), int8 widened to int16 (vpmovsxbw) and vpmaddwd (16 products per instruction);
//   - RT_X86_SIMDE: none of these (the callers keep their NEON code, through SIMDe).
// TERN_X86_KERNELS=vnni|avx2|simde caps the level (the best the CPU has, by default).
//
// Every result is the exact integer sum, as the NEON kernels' (SDOT, or vmull_s8 + vpadalq_s16): integer
// addition is associative, so only the widths matter.
//   - vpdpbusd multiplies unsigned by signed bytes. The signed y is offset, u = y + 128 in [0, 255] (y xor
//     0x80), so sum u x = sum x y + 128 sum x, and sum x comes from the caller or vpsadbw (exact in int64).
//     Each int32 lane gains at most 4 * 255 * 128 < 2^17 per instruction, and lanes are moved to int64
//     every RT_X86_CHUNK = 65536 elements (1024 instructions: < 2^27 per lane).
//   - vpmaddwd sums two int16 products (|.| <= 2^14) into int32 lanes: at most 2^15 per instruction, 2048
//     instructions per chunk (< 2^26).
// The K tail is a masked load (VNNI: masked bytes are 0 in x, so their products vanish) or plain C (AVX2).
// Both levels also run the exact-double rows of tern/rt_tensor.c (rt_x86_f64_cols: AVX2 FMA, where SIMDe's
// vfmaq_f64 is a libm call per element).
#ifndef RT_X86DOT_H
#define RT_X86DOT_H
#if defined(__x86_64__)
#include <immintrin.h>
#include <stdint.h>

enum { RT_X86_SIMDE = 0, RT_X86_AVX2 = 1, RT_X86_VNNI = 2 };
int rt_x86_level(void);  // tern/rt_x86.c (tests/x86dot_check.c has its own)

#define RT_X86_CHUNK 65536
#define RT_X86_MAXR 6  // rows (nx) per kernel call; more are done in groups
#define RT_TGT_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,bmi2")))
#define RT_TGT_AVX2 __attribute__((target("avx2")))
#define RT_TGT_AVX2_FMA __attribute__((target("avx2,fma")))

// ---- AVX-512 VNNI

RT_TGT_VNNI static inline int64_t rt_x86_hsum32_512(__m512i s) {  // the 16 int32 lanes, summed in int64
    __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s));
    __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(s, 1));
    return _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi));
}

RT_TGT_VNNI static int64_t rt_x86_sum_vnni(const int8_t *x, int64_t K) {  // sum_k x[k], exact
    const __m512i f = _mm512_set1_epi8((char)0x80), z = _mm512_setzero_si512();
    __m512i s = z;  // vpsadbw: sums of (x + 128) in 64-bit lanes
    int64_t k = 0;
    for (; k + 64 <= K; k += 64) s = _mm512_add_epi64(s, _mm512_sad_epu8(_mm512_xor_si512(_mm512_loadu_si512(x + k), f), z));
    int64_t t = _mm512_reduce_add_epi64(s) - 128 * k;
    for (; k < K; k++) t += x[k];
    return t;
}

// D[c * NX + j] = sum_k X[j * xs + k] Y[c][k] for NX rows of X and NC columns Y[c], each loaded once per step;
// xsum[j] = sum_k X[j * xs + k]
RT_TGT_VNNI static inline __attribute__((always_inline)) void rt_x86_dots_vnni_t(
    const int8_t *X, int64_t xs, const int NX, const int8_t *const *Y, const int NC, int64_t K, const int64_t *xsum,
    int64_t *D) {
    const __m512i f = _mm512_set1_epi8((char)0x80);
    for (int i = 0; i < NX * NC; i++) D[i] = 0;
    int64_t k = 0;
    while (k < K) {
        int64_t k1 = K - k > RT_X86_CHUNK ? k + RT_X86_CHUNK : K;
        __m512i s[RT_X86_MAXR * 4];
        for (int i = 0; i < NX * NC; i++) s[i] = _mm512_setzero_si512();
        for (; k + 64 <= k1; k += 64) {
            __m512i y[4];
            for (int c = 0; c < NC; c++) y[c] = _mm512_xor_si512(_mm512_loadu_si512(Y[c] + k), f);
            for (int jj = 0; jj < NX; jj++) {
                __m512i x = _mm512_loadu_si512(X + jj * xs + k);
                for (int c = 0; c < NC; c++) s[c * NX + jj] = _mm512_dpbusd_epi32(s[c * NX + jj], y[c], x);
            }
        }
        if (k < k1) {  // the last < 64 elements: masked loads (x's masked bytes are 0)
            __mmask64 m = (__mmask64)_bzhi_u64(~0ull, (unsigned)(k1 - k));
            __m512i y[4];
            for (int c = 0; c < NC; c++) y[c] = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, Y[c] + k), f);
            for (int jj = 0; jj < NX; jj++) {
                __m512i x = _mm512_maskz_loadu_epi8(m, X + jj * xs + k);
                for (int c = 0; c < NC; c++) s[c * NX + jj] = _mm512_dpbusd_epi32(s[c * NX + jj], y[c], x);
            }
            k = k1;
        }
        for (int i = 0; i < NX * NC; i++) D[i] += rt_x86_hsum32_512(s[i]);
    }
    for (int c = 0; c < NC; c++)
        for (int jj = 0; jj < NX; jj++) D[c * NX + jj] -= 128 * xsum[jj];
}

RT_TGT_VNNI static void rt_x86_dots_vnni(const int8_t *X, int64_t xs, int nx, const int8_t *const *Y, int nc, int64_t K,
                                         const int64_t *xsum, int64_t *D) {
#define RT_X(R, C) case R: rt_x86_dots_vnni_t(X, xs, R, Y, C, K, xsum, D); return;
#define RT_XS(C) switch (nx) { RT_X(1, C) RT_X(2, C) RT_X(3, C) RT_X(4, C) RT_X(5, C) RT_X(6, C) } break;
    switch (nc) {
        case 1: RT_XS(1)
        case 2: RT_XS(2)
        case 3: RT_XS(3)
        case 4: RT_XS(4)
    }
#undef RT_XS
#undef RT_X
}

// ---- AVX2

RT_TGT_AVX2 static inline int64_t rt_x86_hsum32_256(__m256i s) {
    __m256i w = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(s)),
                                 _mm256_cvtepi32_epi64(_mm256_extracti128_si256(s, 1)));
    __m128i h = _mm_add_epi64(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
    return _mm_cvtsi128_si64(h) + _mm_extract_epi64(h, 1);
}

RT_TGT_AVX2 static inline __attribute__((always_inline)) void rt_x86_dots_avx2_t(
    const int8_t *X, int64_t xs, const int NX, const int8_t *const *Y, const int NC, int64_t K, int64_t *D) {
    for (int i = 0; i < NX * NC; i++) D[i] = 0;
    int64_t k = 0;
    while (k < K) {
        int64_t k1 = K - k > RT_X86_CHUNK ? k + RT_X86_CHUNK : K;
        __m256i s[RT_X86_MAXR * 4];
        for (int i = 0; i < NX * NC; i++) s[i] = _mm256_setzero_si256();
        for (; k + 16 <= k1; k += 16) {
            __m256i y[4];
            for (int c = 0; c < NC; c++) y[c] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(Y[c] + k)));
            for (int jj = 0; jj < NX; jj++) {
                __m256i x = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(X + jj * xs + k)));
                for (int c = 0; c < NC; c++) s[c * NX + jj] = _mm256_add_epi32(s[c * NX + jj], _mm256_madd_epi16(x, y[c]));
            }
        }
        for (int i = 0; i < NX * NC; i++) D[i] += rt_x86_hsum32_256(s[i]);
        for (; k < k1; k++)
            for (int c = 0; c < NC; c++)
                for (int jj = 0; jj < NX; jj++) D[c * NX + jj] += (int64_t)X[jj * xs + k] * Y[c][k];
    }
}

RT_TGT_AVX2 static void rt_x86_dots_avx2(const int8_t *X, int64_t xs, int nx, const int8_t *const *Y, int nc, int64_t K,
                                         int64_t *D) {
#define RT_X(R, C) case R: rt_x86_dots_avx2_t(X, xs, R, Y, C, K, D); return;
#define RT_XS(C) switch (nx) { RT_X(1, C) RT_X(2, C) RT_X(3, C) RT_X(4, C) RT_X(5, C) RT_X(6, C) } break;
    switch (nc) {
        case 1: RT_XS(1)
        case 2: RT_XS(2)
        case 3: RT_XS(3)
        case 4: RT_XS(4)
    }
#undef RT_XS
#undef RT_X
}

// ---- exact integer products in doubles (tern/rt_tensor.c mm_row_f64: every product and partial sum an integer
// below 2^53, so exact in any order, fused or not): po[n] = sum_i xd[i] B[kk[i] N + n] for n in [n0, n1)

RT_TGT_AVX2_FMA static void rt_x86_f64_cols(const double *xd, const int64_t *kk, int64_t nz, const double *B, int64_t N,
                                            int64_t n0, int64_t n1, int64_t *po) {
    int64_t n = n0;
    for (; n + 16 <= n1; n += 16) {
        __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
        for (int64_t i = 0; i < nz; i++) {
            __m256d x = _mm256_broadcast_sd(xd + i);
            const double *r = B + kk[i] * N + n;
            s0 = _mm256_fmadd_pd(x, _mm256_loadu_pd(r), s0);
            s1 = _mm256_fmadd_pd(x, _mm256_loadu_pd(r + 4), s1);
            s2 = _mm256_fmadd_pd(x, _mm256_loadu_pd(r + 8), s2);
            s3 = _mm256_fmadd_pd(x, _mm256_loadu_pd(r + 12), s3);
        }
        double t[16];
        _mm256_storeu_pd(t, s0), _mm256_storeu_pd(t + 4, s1), _mm256_storeu_pd(t + 8, s2), _mm256_storeu_pd(t + 12, s3);
        for (int c = 0; c < 16; c++) po[n + c] = (int64_t)t[c];
    }
    for (; n + 4 <= n1; n += 4) {
        __m256d s = _mm256_setzero_pd();
        for (int64_t i = 0; i < nz; i++) s = _mm256_fmadd_pd(_mm256_broadcast_sd(xd + i), _mm256_loadu_pd(B + kk[i] * N + n), s);
        double t[4];
        _mm256_storeu_pd(t, s);
        for (int c = 0; c < 4; c++) po[n + c] = (int64_t)t[c];
    }
    for (; n < n1; n++) {
        double t = 0.0;
        for (int64_t i = 0; i < nz; i++) t += xd[i] * B[kk[i] * N + n];
        po[n] = (int64_t)t;
    }
}

// ---- dispatch

// sum_k x[k] (the VNNI kernels' correction; 0 at the other levels, which don't use it)
static inline int64_t rt_x86_sum(int level, const int8_t *x, int64_t K) {
    return level >= RT_X86_VNNI ? rt_x86_sum_vnni(x, K) : 0;
}

// D[c * nx + j] = sum_{k < K} X[j * xs + k] Y[c][k] (exact) for nx >= 1 rows of X and 1 <= nc <= 4 columns,
// at level >= RT_X86_AVX2; xsum[j] = rt_x86_sum(level, X + j * xs, K). The ARM kernels' sdot_cols layout.
static inline void rt_x86_dots(int level, const int8_t *X, int64_t xs, int nx, const int8_t *const *Y, int nc,
                               int64_t K, const int64_t *xsum, int64_t *D) {
    int64_t T[RT_X86_MAXR * 4];
    for (int j0 = 0; j0 < nx; j0 += RT_X86_MAXR) {
        int g = nx - j0 < RT_X86_MAXR ? nx - j0 : RT_X86_MAXR;
        int64_t *o = g == nx ? D : T;
        if (level >= RT_X86_VNNI) rt_x86_dots_vnni(X + j0 * xs, xs, g, Y, nc, K, xsum + j0, o);
        else rt_x86_dots_avx2(X + j0 * xs, xs, g, Y, nc, K, o);
        if (o == T)
            for (int c = 0; c < nc; c++)
                for (int jj = 0; jj < g; jj++) D[c * nx + j0 + jj] = T[c * g + jj];
    }
}
#endif
#endif
