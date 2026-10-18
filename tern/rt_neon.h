// NEON intrinsics for the runtime's SIMD kernels: arm_neon.h on ARM64 (macOS, Linux), and SIMDe's
// portable implementation of the same intrinsics on x86-64 (libsimde-dev; SSE / AVX underneath,
// docs/linux.md).
#ifndef RT_NEON_H
#define RT_NEON_H
#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#else
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <math.h>
#include <simde/arm/neon.h>
// The intrinsics the runtime uses that SIMDe 0.7 lacks, with NEON's exact results (vfmaq_f64 fused).
#ifndef vfmaq_f64
static inline float64x2_t rt_vfmaq_f64(float64x2_t a, float64x2_t b, float64x2_t c) {
    double x[2], y[2], z[2];
    vst1q_f64(x, a);
    vst1q_f64(y, b);
    vst1q_f64(z, c);
    x[0] = fma(y[0], z[0], x[0]);
    x[1] = fma(y[1], z[1], x[1]);
    return vld1q_f64(x);
}
#define vfmaq_f64 rt_vfmaq_f64
#endif
#ifndef vcvt_f64_f32
static inline float64x2_t rt_vcvt_f64_f32(float32x2_t a) {
    float f[2];
    vst1_f32(f, a);
    double d[2] = {f[0], f[1]};
    return vld1q_f64(d);
}
#define vcvt_f64_f32 rt_vcvt_f64_f32
#endif
#ifndef vcvt_high_f64_f32
#define vcvt_high_f64_f32(a) vcvt_f64_f32(vget_high_f32(a))
#endif
#ifndef vld1q_s8_x2
static inline int8x16x2_t rt_vld1q_s8_x2(const int8_t *p) {
    int8x16x2_t r = {{vld1q_s8(p), vld1q_s8(p + 16)}};
    return r;
}
#define vld1q_s8_x2 rt_vld1q_s8_x2
#endif
#ifndef vld1q_u8_x2
static inline uint8x16x2_t rt_vld1q_u8_x2(const uint8_t *p) {
    uint8x16x2_t r = {{vld1q_u8(p), vld1q_u8(p + 16)}};
    return r;
}
#define vld1q_u8_x2 rt_vld1q_u8_x2
#endif
#ifndef vshrn_n_u64
#define vshrn_n_u64(a, n) vmovn_u64(vshrq_n_u64((a), (n)))
#endif
#ifndef vsubl_high_s8
#define vsubl_high_s8(a, b) vsubl_s8(vget_high_s8(a), vget_high_s8(b))
#endif
#endif
#endif
