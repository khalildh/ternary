// Native kernel comparison for similarity_search.tern: one query scored against N vectors of DIM
// dims, single thread, best of 3, four ways on the same random data:
//   ternary: (p, n) bit planes, 4 popcounts per 128 trits (what tvec_dot does in rt_tvec.c)
//   binary:  one sign-bit plane, Hamming distance = popcount(a ^ b) (docs/ternary_search.md)
//   int8:    NEON sdot (vdotq_s32), 16 multiply-adds per instruction
//   float32: NEON fma, 4 lanes per instruction
// The tern-level timings in the example compare a native builtin with scalar tern loops; this
// shows the kernels on equal footing.
//   clang -O3 -mcpu=apple-m1 examples/algorithms/dot_bench.c -o /tmp/dot_bench && /tmp/dot_bench
//   (-DDIM=384 for the sentence-embedding size; DIM must be a multiple of 128)
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifndef DIM
#define DIM 256
#endif
enum { N = 100000, W = DIM / 64 };

static uint64_t rng = 88172645463325252ULL;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static uint64_t tp[N][W], tn[N][W], qp[W], qn[W];
static int8_t i8[N][DIM], q8[DIM];
static float f32[N][DIM], qf[DIM];
static int32_t out_i[N];
static float out_f[N];
static volatile double sink;

static void tern_scores(void) {
    for (int i = 0; i < N; i++) {
        uint16x8_t same = vdupq_n_u16(0), opp = vdupq_n_u16(0);
        for (int c = 0; c < W; c += 2) {
            uint64x2_t ap = vld1q_u64(tp[i] + c), an = vld1q_u64(tn[i] + c);
            uint64x2_t bp = vld1q_u64(qp + c), bn = vld1q_u64(qn + c);
            uint64x2_t s = vorrq_u64(vandq_u64(ap, bp), vandq_u64(an, bn));
            uint64x2_t o = vorrq_u64(vandq_u64(ap, bn), vandq_u64(an, bp));
            same = vpadalq_u8(same, vcntq_u8(vreinterpretq_u8_u64(s)));
            opp = vpadalq_u8(opp, vcntq_u8(vreinterpretq_u8_u64(o)));
        }
        out_i[i] = (int32_t)vaddvq_u16(same) - (int32_t)vaddvq_u16(opp);
    }
}

static void bin_scores(void) {  // Hamming distance of the + planes used as sign bits
    for (int i = 0; i < N; i++) {
        uint16x8_t d = vdupq_n_u16(0);
        for (int c = 0; c < W; c += 2)
            d = vpadalq_u8(d, vcntq_u8(vreinterpretq_u8_u64(veorq_u64(vld1q_u64(tp[i] + c), vld1q_u64(qp + c)))));
        out_i[i] = (int32_t)vaddvq_u16(d);
    }
}

static void int8_scores(void) {
    for (int i = 0; i < N; i++) {
        int32x4_t acc = vdupq_n_s32(0);
        for (int j = 0; j < DIM; j += 16) acc = vdotq_s32(acc, vld1q_s8(i8[i] + j), vld1q_s8(q8 + j));
        out_i[i] = vaddvq_s32(acc);
    }
}

static void f32_scores(void) {
    for (int i = 0; i < N; i++) {
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int j = 0; j < DIM; j += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(f32[i] + j), vld1q_f32(qf + j));
            a1 = vfmaq_f32(a1, vld1q_f32(f32[i] + j + 4), vld1q_f32(qf + j + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(f32[i] + j + 8), vld1q_f32(qf + j + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(f32[i] + j + 12), vld1q_f32(qf + j + 12));
        }
        out_f[i] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    }
}

static double best3(void (*f)(void)) {
    double best = 1e9;
    for (int r = 0; r < 3; r++) {
        double t = now();
        for (int q = 0; q < 10; q++) {
            f();
            sink += out_i[q * 7] + out_f[q * 11];
        }
        t = (now() - t) / 10;
        if (t < best) best = t;
    }
    return best;
}

int main(void) {
    for (int i = 0; i <= N; i++) {
        for (int j = 0; j < DIM; j++) {
            int t = (int)(next() % 3) - 1;
            int8_t v = (int8_t)((int)(next() % 255) - 127);
            float x = (float)v / 127.0f;
            if (i == N) { q8[j] = v, qf[j] = x; if (t) (t > 0 ? qp : qn)[j / 64] |= 1ULL << (j % 64); continue; }
            i8[i][j] = v, f32[i][j] = x;
            if (t) (t > 0 ? tp[i] : tn[i])[j / 64] |= 1ULL << (j % 64);
        }
    }
    // check the popcount kernel against a plain trit product
    tern_scores();
    for (int i = 0; i < 1000; i++) {
        int ref = 0;
        for (int j = 0; j < DIM; j++) {
            int a = (int)((tp[i][j / 64] >> (j % 64)) & 1) - (int)((tn[i][j / 64] >> (j % 64)) & 1);
            int b = (int)((qp[j / 64] >> (j % 64)) & 1) - (int)((qn[j / 64] >> (j % 64)) & 1);
            ref += a * b;
        }
        if (ref != out_i[i]) { printf("MISMATCH at %d\n", i); return 1; }
    }
    double tt = best3(tern_scores), tb = best3(bin_scores), ti = best3(int8_scores), tf = best3(f32_scores);
    printf("%d x %d dims, one query, single thread, best of 3\n", N, DIM);
    printf("bytes per vector: ternary %d, binary %d, int8 %d, float32 %d\n", 2 * DIM / 8, DIM / 8, DIM, 4 * DIM);
    printf("ternary popcount: %7.1f us/query  %5.2f ns/vector\n", tt * 1e6, tt * 1e9 / N);
    printf("binary hamming:   %7.1f us/query  %5.2f ns/vector\n", tb * 1e6, tb * 1e9 / N);
    printf("int8 sdot:        %7.1f us/query  %5.2f ns/vector\n", ti * 1e6, ti * 1e9 / N);
    printf("float32 fma:      %7.1f us/query  %5.2f ns/vector\n", tf * 1e6, tf * 1e9 / N);
    return 0;
}
