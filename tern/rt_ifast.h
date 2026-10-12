// Fast exact versions of two integer primitives of the trainer's cross-entropy (tern/rt_tensor.c: the
// fused iexp and division passes): the same bits as the plain C (and as tern/intref.py), checked by tests/test_ifast.py
// (tests/ifast_check.c): rdiv against the hardware division on extreme and random divisors,
// exhaustively over the loss's numerators for the smallest and largest row sums; iexp4 against
// intref.iexp on its whole domain.
#pragma once
#include <arm_neon.h>
#include <stdint.h>

// ---- floor(n / S) for many n and one S, by multiply-high: no divide instruction
//
// Exact for 2 <= S < 2^64 and every 0 <= n < 2^64: let M = floor(2^64 / S) (< 2^64 as S >= 2),
// q = floor(n / S) and q0 = floor(n M / 2^64).
//   - M <= 2^64 / S, so n M / 2^64 <= n / S and q0 <= q;
//   - M > 2^64 / S - 1, so n M / 2^64 > n / S - n / 2^64 > n / S - 1 >= q - 1, hence q0 >= q - 1.
// So q0 is q or q - 1, and r = n - q0 S is in [0, 2S) and exact in uint64 (0 <= r <= n): r >= S
// exactly when q0 = q - 1, so q = q0 + (r >= S).

typedef struct { uint64_t S, M; } rdiv_t;

static inline rdiv_t rdiv_init(uint64_t S) {  // S >= 2
    return (rdiv_t){S, (uint64_t)(((unsigned __int128)1 << 64) / S)};
}

static inline uint64_t rdiv(rdiv_t d, uint64_t n) {  // floor(n / d.S), any n
    uint64_t q = (uint64_t)(((unsigned __int128)n * d.M) >> 64);
    return q + (n - q * d.S >= d.S);
}

// ---- iexp on four lanes: e[i] = iexp(l[i] - m) (exp(d / 2^16) in Q30), and S += the four values
//
// The formula of intref.iexp: d = r - z ln2 with z = (-d) // LN2_S (45426) and r in (-LN2_S, 0],
// y = poly(r) by y = rshr(y r, 16) + c (rshr(v, s) = (v + 2^(s-1)) >> s), e = rshr(y, z), 0 for
// z > 40. Requires l[i] - m in (-2^63, 0] (no int64 overflow; the caller checks). In int32 lanes:
//   - nd = -d is clamped to 41 LN2_S: beyond it z > 40 and the result is 0 either way (the clamped
//     value gives z = 41, r = 0, y = 1073682383 and rshr(y, 31) = 0 as y < 2^30);
//   - z = nd // 45426 = (nd 1512779) >> 36 for 0 <= nd <= 41 LN2_S (checked for every nd);
//   - every y is in [0, 2^30] and |y r| < 2^46 (checked for every r), so the products are exact in
//     the int32 x int32 -> int64 multiply, the rounding shift SRSHR #16 is rshr(., 16), and the
//     results fit in int32;
//   - rshr(y, z) is SRSHL by -min(z, 31) (exact rounding shift; z >= 31 gives 0 like z > 40,
//     since y < 2^30).
static inline int64x2_t iexp4(const int64_t *l, int64_t m, int64_t *e, int64x2_t S) {
    const int64x2_t cap = vdupq_n_s64(41 * 45426), mv = vdupq_n_s64(m);
    int64x2_t n0 = vsubq_s64(mv, vld1q_s64(l)), n1 = vsubq_s64(mv, vld1q_s64(l + 2));
    n0 = vbslq_s64(vcgtq_s64(n0, cap), cap, n0);
    n1 = vbslq_s64(vcgtq_s64(n1, cap), cap, n1);
    uint32x4_t nd = vcombine_u32(vmovn_u64(vreinterpretq_u64_s64(n0)), vmovn_u64(vreinterpretq_u64_s64(n1)));
    const uint32x4_t mg = vdupq_n_u32(1512779);
    uint32x4_t z = vcombine_u32(vshrn_n_u64(vmull_u32(vget_low_u32(nd), vget_low_u32(mg)), 32),
                                vshrn_n_u64(vmull_high_u32(nd, mg), 32));
    z = vshrq_n_u32(z, 4);
    int32x4_t r = vsubq_s32(vreinterpretq_s32_u32(vmulq_n_u32(z, 45426)), vreinterpretq_s32_u32(nd));
    int32x4_t y = vdupq_n_s32(127494503);
    static const int32_t C[3] = {515997870, 1070942615, 1073682383};
    for (int k = 0; k < 3; k++) {
        int64x2_t lo = vrshrq_n_s64(vmull_s32(vget_low_s32(y), vget_low_s32(r)), 16);
        int64x2_t hi = vrshrq_n_s64(vmull_high_s32(y, r), 16);
        y = vaddq_s32(vcombine_s32(vmovn_s64(lo), vmovn_s64(hi)), vdupq_n_s32(C[k]));
    }
    z = vminq_u32(z, vdupq_n_u32(31));
    y = vrshlq_s32(y, vnegq_s32(vreinterpretq_s32_u32(z)));
    int64x2_t e0 = vmovl_s32(vget_low_s32(y)), e1 = vmovl_high_s32(y);
    vst1q_s64(e, e0);
    vst1q_s64(e + 2, e1);
    return vaddq_s64(S, vaddq_s64(e0, e1));
}
