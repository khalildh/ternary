"""The integer-only (float-free) trainer of the recommended hybrid: the exact reference (the spec).

The model is triadic/README.md section 36's hybrid (attention whose keys and values are ternary, trained
straight-through, plus triadic FFNs), as the float32 tern trainer examples/hybrid_train.tern computes it;
here every value of a training step is an integer in a fixed-point format (docs/integer_hybrid.md has the
format table and the bounds). examples/hybrid_int_train.tern computes exactly these integers, on the CPU
(tensor ops) and on the GPU (gpu kernels): the tests compare all of them bit for bit.

Notation: Qf = value * 2^f; rshr(v, s) = (v + 2^(s-1)) >> s (floor shift, round half up); satc = symmetric
saturation to +-(2^31 - 1), counted. N = B T token rows (row b T + t is token t of window b).

Parameters (every trainable tensor uses the integer SR rule of tern/intref_params.py, docs/integer_params.md):
    matrices   E (V, D) tied embedding / head, per layer Wqkv (3D, D), Wo (D, D), Wxy (2F, D), C (D, F^2)
               (the cube stored transposed: one row per output column d): an int16 master P (|P| <= 32512)
               and a per-row scale e (Q32, < 2^29): real = P e / 2^40; the forward and backward products use
               the int8 copy W8 = rshr(P, 8) (|W8| <= 127, real = W8 e / 2^32)
    gains      attn_norm, mlp_norm, final norm: int32 Q16
The rule ("srm"): per-row normalizer (per tensor for gains) without lag, momentum 7/8 on the normalized gradient
(int16 Q11 per parameter), global gradient-norm clipping, decoupled weight decay lr / 10 on the matrices (not on
the gains: Trainer(gain_wd=1) decays them too, as MLX's AdamW and this rule did before), stochastic rounding; peak lr
2e-3.

Forward (per layer l; formats in brackets):
    x0    = rshr(E8[tok] e[tok], 16)                                     [Q16 int32]
    h     = inorm(x, g_attn)            int8 q, unit a (Q24)              (intref_train.inorm, mean square over D0)
    qkv   = lin(h, Wqkv) -> Q12, clamped to +-(2^20 - 1)                 (lin: below)
    q, k  = rope(q), rope(k)            Q14 table, Q12, clamped +-(2^20 - 1)
    k^, v^ = ternary(k), ternary(v)     per head vector: S1 = sum |z|, keep 2 dh |z| > S1,
                                        s = (2 S1 + dh) // (2 dh), z^ = sign(z) keep s       [Q12]
                                        (KVQ = L > 1: levels(z, L), integers -L..L times M / L, below)
    attention: d = q . k^ (int64), S = rshr(d isq, 23) [Q16], causal integer softmax p [Q15],
               O = rshr(p @ v^, 11)                                       [Q16]
    o8, a_o = quant(O)                  absmax int8 per row, a_o = (max << 8) // 127 [Q24]
    xm    = satc(x + lin(o8, Wo) -> Q16)
    hm    = inorm(xm, g_mlp)
    p     = lin(hm, Wxy) -> Q16, clamped +-(2^24 - 1)                     (x | y projections)
    codes: per half (x, y): c8 = absmax of p on the levels -CQ..CQ (CQ = 127: int8; cfg's 9th entry, default 127),
           n = isqrt(sum p^2 + 4295) [Q16: sqrt(sum p^2 + 1e-6)],
           unit ac = (max |p| << 32) // (CQ n) [Q32]: the l2-normalized code is c8 ac / 2^32
    xy16  = c8x (x) c8y  (int16, |.| <= CQ^2, N x F^2), a_xy = rshr(ac_x ac_y, 24) [Q40]
    out   = sqrt(D) xy16 C8^T: acc (int64), a' = rshr(a_xy SQD, 14), SQD = isqrt(D0 << 28) [Q14 sqrt(D0); D0 = D but
            for a grown model, Cfg]
            y = rshr(acc rshr(a' e_d, 34), 22)                            [Q16]
    x'    = satc(xm + y)
    final: hf = inorm(x, g_final), logits = lin(hf, E) -> Q16, integer cross-entropy (intref_train.loss:
           per-token loss Q16, dlogits = p - onehot Q24); a target < 0 (IGNORE: masked, SFT) has loss 0 and
           dlogits 0, so the sum loss and every gradient are over the other targets (clipping still in units of N)
    lin(q8, a, W8, e) = clamp(rshr(acc rshr(a e, 24), s2)), acc = q8 @ W8^T exact (s2 = 20 to Q12, 16 to Q16)

Backward (sum loss; every activation gradient Q24 int32, satc):
    dX through a weight (dY (N, out) Q24, W8, e):   w = dY e (exact, < 2^60), per row k = max(0, bitlen(max|w|)
        - 30), w' = rshr(w, k), q8 = SR-int8 of w' against m' = max|w'| (intref_bwd.iqerr8), acc = q8 @ W8,
        c = ((m' << 8) + 63) // 127 (for the cube: (m' SQD + 127 2^5) // (127 2^6)), dX = satc(rshr(acc c, 40 - k))
    dW (the rule's gradient: sum loss wrt the real weight, Q20 int32):   u = dY a (exact); per output channel r
        (column of u): k_r = max(0, bitlen(max_t |u_tr|) - 22), u' = rshr(u, k_r), q8 = SR-int8 against M_r =
        max_t |u'_tr| (one scale per channel), G = q8^T @ X8 (exact; X8 = h q / o8 / xy16), M'_r = M_r (cube:
        rshr(M_r SQD, 14)), z = G M'_r, s_r = k_r + 20 - A - 24 (A = 24 for h / o8, 40 for xy16),
        Gf = satc(rdivs(shift(z, s_r), 127)) with shift(z, s) = clamp(z, +-2^50) << s for s >= 0, rshr(z, -s)
        otherwise
    head: dh_f = dX(dlogits, E), dE_head = dW(dlogits, hf)
    norms: intref_bwd.inorm_bwd (dx Q24, gain gradient Q24 int64 -> satc)
    cube: dXY = dX(dx, C) with sqrt(D) [Q24], dC = dW(dx, xy16)
    codes: dcx_i = satc(rshr(rshr(sum_j dXY_ij c8y_j, 8) ac_y, 24)), dcy likewise; l2norm backward per half
        (Rn = 2^62 // n, xh = rshr(p Rn, 34) [Q28], k = max(0, bitlen(max|dc|) - 24), mu = rshr(sum xh rshr(dc, k),
        28 - k), u = dc - rshr(xh mu, 28), t2 = max(0, bitlen(max|u|) + bitlen(Rn) - 62),
        dp = satc(rshr(u (Rn >> t2), 46 - t2)))
    attention: dV^ = rshr(p^T dO, 15), dP = satc(rshr(dO v^T, 12)), rd = rshr(sum p dP, 15),
        dS = rshr(p (dP - rd), 15), dS' = rshr(dS isq, 15), dQ = satc(rshr(dS' k^, 12)),
        dK^ = satc(rshr(dS'^T q, 12)); straight-through: dk = dK^, dv = dV^; rope_bwd (intref_bwd.irope_bwd)
    embedding: dE = satc(dE_head + rshr(scatter_add(dx0), 4))

PRNG streams (every draw lowbias32((i + key) mod 2^32), key = prng_key(seed, ctr)):
    error quantizers: seed + 2^32, ctr = 256 t + 2 j (dX) / 2 j + 1 (dW), j = 4 l + site (Wqkv 0, Wo 1, Wxy 2,
                      C 3), the head j = 4 L, the image projector's dW j = 4 L + 1, the two-level head's group
                      scorer j = 4 L + 2
    the rule:         seed + (1000 + k) 2^32 keyed on its own step: k = 0 E, 1 + 6 l + (g_attn 0, Wqkv 1, Wo 2,
                      g_mlp 3, Wxy 4, C 5), 1 + 6 L the final norm, 2 + 6 L the projector, 3 + 6 L the group scorer
"""

import functools
import math
import os
import re

import numpy as np

from . import intref as R
from . import intref_bwd as B
from . import intref_params as PR
from . import intref_train as RT
from . import intref_update as TU
from .intref_trainstep import lcg, sched

I64 = np.int64
I32MAX = (1 << 31) - 1
QMAX16 = 32512          # int16 master bound: 127 * 256, so rshr(P, 8) is in [-127, 127]
E_MAX = 1 << 29         # row scale bound (rowmax < 16 real): keeps every product of the step below 2^63
QKV_MAX = (1 << 20) - 1  # q, k, v (Q12): +-256 real
P_MAX = (1 << 24) - 1   # code projections (Q16): +-256 real
EPS_CODE = 4295         # 1e-6 in Q32 (l2norm's epsilon)
F_GW = 20               # weight gradients handed to the rule: Q20
F_GG = 24               # gain gradients: Q24
W_BITS = 22             # dW error quantizer: u shifted to 22 bits
CLIP_F = 8              # clipping norm unit (sum loss, Q8), as tern/intref_trainstep.py
CTR_STRIDE = 256
T_MAX = 32768           # the window (Cfg's bounds); T <= 1024 is the trained d768 window, longer ones fine-tune YaRN
COL_BLOCK = 1024        # dK^'s column sums over the queries in exact blocks of at most this many rows (rshr_sum)
PBITS = 15              # the attention probabilities' fraction bits (QN: p = ((e << N) + Ss / 2) // Ss), as trained
PBITS_MAX = 26          # the decoders' pbits=N (global heads, inference; the bounds: docs/integer_hybrid.md "Long contexts")
SITES = ("qkv", "o", "xy", "C")
LR = 8589935            # 2e-3 in Q32 (the rule's peak lr; the float trainer's AdamW peaks at 1e-3)
WD_DIV = 10


def rshr(v, s):
    return R.rshr(v, s)


def satc(v):
    return B.satc(v)


SAT = {"fwd": 0}


def clampc(v, lim):
    """clamp to +-lim, counting clipped elements (forward saturations)."""
    v = np.asarray(v, dtype=I64)
    SAT["fwd"] += int(np.count_nonzero(np.abs(v) > lim))
    return np.clip(v, -lim, lim)


def bitlen(a):
    return R.bitlen(a)


def mm(a, b):
    """Exact integer matrix product: in float64 (BLAS) when max|a| max|b| K < 2^53 bounds every partial sum,
    else in int64."""
    a, b = np.asarray(a, I64), np.asarray(b, I64)
    if a.size == 0 or b.size == 0:
        return B._mm(a, b)
    if int(np.abs(a).max()) * int(np.abs(b).max()) * a.shape[-1] < 1 << 53:
        return np.matmul(a.astype(np.float64), b.astype(np.float64)).astype(I64)
    return B._mm(a, b)


def shift(z, s):
    """z * 2^s for s >= 0 (z first clamped to +-2^50; the caller saturates), rshr(z, -s) otherwise."""
    z = np.asarray(z, dtype=I64)
    if s >= 0:
        return np.clip(z, -(1 << 50), 1 << 50) << s
    return rshr(z, -s)


def sqd(D):
    return math.isqrt(D << 28)  # sqrt(D) in Q14


def isq(dh):
    return math.isqrt((1 << 30) // dh)  # 2^15 / sqrt(dh)


# ------------------------------------------------------------------ the model

class Cfg:
    """The shape [V, D, NL, H, F, KVQ, B, T] and optionally CQ (cfg.npy's 9th entry; absent = 127): the codes' levels,
    DI (10th: image feature width, 0: none) and D0 (11th; absent or 0: D): the base width, the RMSNorms' mean-square
    divisor (forward and the backward's mean) and the cube's sqrt(D0) in place of D (a model grown from width D0 with
    zero-padded residual dims, docs/grow.md; 1 <= D0 <= D, the bounds below hold with D: |x^| <= sqrt(D0)),
    |c8| <= CQ. CQ <= 45 keeps the pair code |c8x c8y| <= 2025 exact in half precision, so the GPU's cube products read
    it in one pass instead of two int8 limbs (the integers are the same either way). Its bounds (asserted;
    examples/hybrid_int_model.tern ctx checks the same) keep every integer of the step exact: D <= 1024, F <= 90,
    T <= 32768 (T_MAX), N = B T <= 2^15, V <= 2^17 (the two-level head, NG > 0: V = NG S <= 2^20, e.g. 3^11 = 243 x 729;
    the flat head: N V <= 2^31, its (N, V) logits' flat indices),
    DH <= 128, KVQ <= 13, NL <= 31, and CQ >= 30 / 39 / 43 / 46 at D = 192 /
    512 / 768 / 1024 (the cube's a' e below: so codeq = 45 is allowed up to D = 1023, e.g. d768 F80).

    Proofs (|.| bounds; e < 2^29, gains |g| < 2^4 real, h / o8 / q8 int8 <= 127, codes c8 <= 127, xy16 <= 127^2):
      matrix-unit partial sums: every int8 x int8 GEMM flushes its float accumulators every 1024 terms
          (127^2 1024 < 2^24, exact); the int32 accumulators hold 127^2 K: K = V <= 2^17 (the flat head's dX) ->
          2^30.98, K = S <= 1024 (the two-level head's gathered dX; its forward and dW: K = D, N) -> 2^24, K = N (dW)
          -> 2^29, K = F^2 = 8100 per limb (cube) -> 2^27 < 2^31.
      lin: a = (m << 31) / (127 rms) <= sqrt(D) |g| 2^24 / 127 (m / rms <= sqrt(D) |g|); acc rshr(a e, 24) <=
          127^2 D sqrt(D) |g| 2^29 / 127 <= 2^55 at D = 1024.
      cube: |acc| <= 127^3 F^2 < 2^34 (F <= 90); a' = rshr(a_xy sqrt(D), 14) < 2^26 sqrt(D) <= 2^31 (ac < 2^32 / 127),
          a' e < 2^60, acc rshr(a' e, 34) < 2^60. With CQ levels: ac <= 2^32 / CQ (|code| = c8 ac / 2^32 <= 1), a_xy <=
          2^40 / CQ^2, a' e < 2^63 asserted exactly (CQ = 45: 2^62.8 at D = 768); acc <= CQ^2 127 F^2 shrinks as the
          units grow, so acc rshr(a' e, 34), u = dY a_xy (< 2^71 / CQ^2: 2^60 at CQ 45) and dc below keep
          their bounds. The GPU's one-pass pair code (CQ <= 45): terms <= 2025 127 < 2^18, flushed every 64 terms
          (< 2^24); int32 sums of <= 8192 terms (< 2^31): F^2 <= 8100 (d768 F80: 6400), dC's K splits <= 8192 tokens.
          dX: c = m' sqrt(D) / 2^6 / 127 <= 2^36, acc c <= 127^2 D 2^36 <= 2^60.
          dW: G <= 127 127^2 N <= 2^36, z = G M' <= 127^3 2^15 rshr(2^22 sqrt(D), 14) <= 2^62.97 (exactly 9.008e18 <
          2^63 at N = 2^15, D = 1024: the cube's xy16 <= 127^2 and M' <= 2^27).
      codes: sum p^2 <= 2^48 F < 2^55; dc: sum_b dXY c8 <= 2^31 127 F < 2^44.5, >> 8, times ac < 2^25.1: < 2^61.6;
          l2norm backward: sum xh rshr(dc, k) <= 2^28 2^24 F < 2^58.5.
      norms: |x^| <= sqrt(D) (Q16: < 2^21), sum x^ g dy <= D 2^40 = 2^50; gain terms over N rows <= 2^36 N <= 2^51.
      head: dX acc c <= 127^2 V 2^31 <= 2^62 (V <= 2^17; two-level: 127^2 S 2^31 <= 2^55); xent: sum of iexp over V
          keys <= 2^30 V <= 2^47, p = (ex << 24) / S < 2^55 (two-level: over S and NG <= 1024 keys). The error
          quantizers' draws index the (N, V) stream: n V + v < 2^34, taken mod 2^32 (distinct while N V <= 2^32: 3^11
          x 16384 = 2^31.4; at N = 2^15 the two-level head's 2^32.4 wrap: a few (n, v) pairs share a draw, the same
          integers in every path).
      attention (per head; |q|, |k^|, |v^| <= 2^20, k^ = s m with levels |m| <= KVQ; isq = 2^15 / sqrt(DH)); the T
      dependence, every bound at T = 32768: scores q . k^ isq <= 2^40 DH 2^15 / sqrt(DH) <= 2^58.5 (DH <= 128, any T);
          the probabilities (Q15): sum_j e_j <= 2^30 T <= 2^45, (e << 15) < 2^45, sum_j p_j <= 2^15 + T / 2 <= 2^15.59
          (rounding); O = sum_j p_j v^_j <= (2^15 + T / 2) 2^20 < 2^36 (the row's mass); dP = dO . v^ <= 2^31 2^20 DH
          <= 2^58 (any T); rd <= 2^31 (2^15 + T / 2) < 2^47; dS <= 2^32.1, dS' = rshr(dS isq, 15) <= 2^32.1 / sqrt(DH)
          and sum_j |dS'_ij| <= that + T (the row's mass again), so dQ = sum_j dS'_ij k^_j <= 2^53; dV^ = sum_i p_ij dO_i
          <= 2^15 2^31 T <= 2^61. dK^ = sum_{i >= j} dS'_ij q_i has no mass bound (a column): <= 2^52.1 T / sqrt(DH),
          2^62 at T = 1024 for any DH >= 2, but past 2^63 at T = 8192 for DH < 19. So it is summed exactly in blocks
          (attn_bwd, rshr_sum): rows i in blocks of at most COL_BLOCK = 1024 (each block's partial P_b < 2^62 in
          int64), combined as rshr(sum_b P_b, 12) = sum_b (P_b >> 12) + ((sum_b (P_b & 4095) + 2048) >> 12) (exact,
          the true rshr of the sum; one block: rshr(P, 12), so T <= 1024 computes what it did); the GPU kernels fold
          their int64 sums the same way every 1024 rows, and the recomputed attention's query chunks each add one
          partial. The counted clamps (q / k after RoPE, O, the satc of dP, dQ, dK^, dV^) count elements, not T.
      On the matrix units the attention products split their wide operand into 11-bit pieces against the levels
      (|.| <= KVQ): every 32-term slice sums to <= 32 2^11 13 < 2^20 and is added into int64 (any T); attn_r's int32
      slices are chosen per slice of 32 terms by their own values (any T). The Q15 probabilities: a uniform row over T
      keys is p = 2^15 / T +- 1/2 per key (32 at 1024, 8 at 4096, 4 at 8192, 1 at 32768), and a key below 2^-16 rounds to 0
      (the row's mass is 2^15 +- T / 2); that rounding moves O by about 2^-15 sqrt(T / 12) |v|: ~0.9% of a uniform row's
      |O| ~ |v| / sqrt(T) at 1024 (the size of the int8 quantization of O that follows), ~3.6% at 4096, ~7% at 8192, ~14%
      at 32768.
      Peaked rows (most heads) lose far less; the decoder computes the same Q15 integers at any length (its YaRN
      runs at 8192 positions hold the trained-range loss), so the format is kept: a finer probability for long T
      would change the decoder's integers too."""

    def __init__(self, V, D, NL, H, F, KVQ, B, T, CQ=127, DI=0, D0=0, NG=0, NE=0, GATE=0, KV=0, FK=0):
        self.V, self.D, self.NL, self.H, self.F, self.KVQ, self.B, self.T = V, D, NL, H, F, KVQ, B, T
        self.CQ = CQ
        # the Llama block (cfg.npy's 15th and 16th entries; docs/smollm_conversion.md "Stage 3"): KV key / value heads
        # (0 or absent: H; GQA: query head h reads key / value head h // (H / KV)) and FK the FFN (0 or absent: the
        # triadic codes and cube; 1: SwiGLU, xy = [gate; up] (2F x D), C = W_down (D x F);
        # 2: experiment-only normalized elementwise bilinear codes, C = D x F;
        # 3: experiment-only 9x9 outer core plus 23 elementwise pairs (F = 32, C = D x 104);
        # 4: experiment-only dense trilinear codes (3F x D, C = D x F^3);
        # 5: experiment-only nearly dense bilinear control (F = 11, 15, or 25; selected C columns);
        # 6/7/8: experiment-only rank-F products of 2/3/4 normalized code branches;
        # 9: experiment-only full outer product of four normalized code branches;
        # 10: experiment-only F=23 bilinear core plus four-way F=3 component.
        self.KV = KV or H
        assert H % self.KV == 0, f"KV = {KV}: the query heads H = {H} in groups of equal size"
        assert FK in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
        assert FK != 3 or F == 32
        assert FK != 5 or F in (11, 15, 25)
        assert FK not in (6, 7, 8) or F == {6: 60, 7: 45, 8: 36}[FK]
        assert FK != 9 or 2 <= F <= 12
        assert FK != 10 or F == 23
        self.FK = FK
        # experts per layer (cfg.npy's 13th entry; 0 or absent: the dense FFN): a mixture of experts is the tern
        # trainer's (examples/hybrid_int_model.tern, moe/); the spec runs dense models only
        assert NE in (0, 1), f"cfg NE = {NE}: a mixture of experts (moe/), which the spec does not run"
        self.NE = NE
        # per-head output gates (cfg.npy's 14th entry, after NE; 0 or absent: none): per layer the matrix "L.g"
        # (H x D), the attention output of head h times 2 sigma(z_h) (gate_mul; docs/integer_hybrid.md "Per-head
        # output gate")
        assert GATE in (0, 1)
        self.GATE = GATE
        # the two-level head's groups (cfg.npy's 12th entry; 0 or absent: the flat head): the group scorer "grp" (NG x
        # D), the map RUN/groups.npy (tern/intref_head2.py, docs/integer_hybrid.md "Two-level head")
        self.NG = NG
        assert NG == 0 or (2 <= NG <= 1024 and V % NG == 0 and V // NG <= 1024)
        self.DI = DI            # image features per row (cfg.npy's 10th entry; 0: no images): the projector "proj"
        # the base width (cfg.npy's 11th entry; 0 or absent: D): the RMSNorms' mean-square divisor and the cube's sqrt
        # in place of D, so a residual stream zero-padded from D0 to D computes the same integers (docs/grow.md)
        self.D0 = D0 or D
        # the attention mask (mask_block; not stored in cfg.npy): "causal" (the AR model), "full" (bidirectional),
        # "block" (block-causal, blocks of `block`), "bd3" (block diffusion's doubled window: L clean positions, then
        # their L noisy copies; L = T / 2); docs/diffusion.md
        self.mask, self.block, self.L = "causal", 1, 0
        self.N = B * T
        self.DH = D // H
        assert D % H == 0 and self.DH % 2 == 0 and self.DH <= 128 and 1 <= KVQ <= 13
        # (SwiGLU, FK = 1: W_down's lin acc rshr(a e, 24) < 127^2 F 2^37 < 2^63, glu_fwd's notes)
        assert T <= T_MAX and D <= 1024 and (F <= 4160 if FK == 1 else F <= 90)
        assert self.N <= 1 << 15 and V <= (1 << 20 if NG else 1 << 17) and NL <= 31
        assert NG or self.N * V <= 1 << 31           # (the flat head's (N, V) logits)
        # the cube's row factor: a_xy <= 2^40 / CQ^2 (|code| <= 1), a' = rshr(a_xy sqd, 14), a' e < 2^63 (e < 2^29)
        assert 1 <= self.D0 <= D
        assert 1 <= CQ <= 127 and (FK == 1 or ((((1 << 40) // (CQ * CQ) + 1) * sqd(self.D0)) >> 14) * E_MAX < 1 << 63)
        assert 0 <= DI <= 1024          # the projector is a lin of int8 rows like h (D <= 1024's bounds)

    @property
    def llama(self):
        """A Llama block's shape (GQA or SwiGLU): cfg.npy carries KV and FK."""
        return getattr(self, "KV", self.H) != self.H or getattr(self, "FK", 0) != 0

    @property
    def KVD(self):
        """The width of k (and of v): KV DH."""
        return getattr(self, "KV", self.H) * self.DH

    @property
    def causal(self):
        return self.mask == "causal"

    @causal.setter
    def causal(self, on):
        self.mask = "causal" if on else "full"

    def with_mask(self, mask, block=1, B=None, T=None):
        """A copy of this shape with another mask (and batch / window): "bd3" takes T = 2 L, block | L."""
        c = Cfg(self.V, self.D, self.NL, self.H, self.F, self.KVQ, B or self.B, T or self.T, self.CQ, self.DI, self.D0,
                self.NG, self.NE, self.GATE, self.KV, self.FK)
        c.mask, c.block = mask, block
        assert mask in ("causal", "full", "block", "bd3") and block >= 1
        if mask == "bd3":
            assert c.T % 2 == 0 and (c.T // 2) % block == 0, "bd3: T = 2 L with the block size dividing L"
            c.L = c.T // 2
        return c

    def pos(self):
        """The RoPE position of each row of a window: t, or for "bd3" t mod L (a noisy copy at its clean twin's)."""
        t = np.arange(self.T)
        return t % self.L if self.mask == "bd3" else t

    @staticmethod
    def load(d):
        return Cfg(*[int(x) for x in np.load(os.path.join(d, "cfg.npy"))])

    def vec(self):
        v = [self.V, self.D, self.NL, self.H, self.F, self.KVQ, self.B, self.T]
        if self.llama:
            v += [self.CQ, self.DI, self.D0, self.NG, self.NE, getattr(self, "GATE", 0), self.KV, self.FK]
        elif getattr(self, "GATE", 0):
            v += [self.CQ, self.DI, self.D0, self.NG, self.NE, self.GATE]
        elif self.NG:
            v += [self.CQ, self.DI, self.D0, self.NG]
        elif self.D0 != self.D:
            v += [self.CQ, self.DI, self.D0]
        else:
            v += [self.CQ, self.DI] if self.DI else [self.CQ] if self.CQ != 127 else []
        return np.array(v, dtype=I64)


def code_branches(cfg):
    """Number of independently normalized FFN code projections."""
    if cfg.FK == 10:
        return 6
    if cfg.FK == 9:
        return 4
    if cfg.FK in (6, 7, 8):
        return cfg.FK - 4
    return 3 if cfg.FK == 4 else 2


def code_widths(cfg):
    """The normalized width of each FFN code branch."""
    return [cfg.F, cfg.F, 3, 3, 3, 3] if cfg.FK == 10 else [cfg.F] * code_branches(cfg)


def mat_names(cfg):
    """(name, rows, cols) of every matrix in the rule's order (E first, then per layer qkv o xy C)."""
    D, F = cfg.D, cfg.F
    out = [("E", cfg.V, D)]
    for l in range(cfg.NL):
        if getattr(cfg, "llama", False):    # (GQA: q | k | v of D + 2 KV DH rows; SwiGLU: C is W_down, D x F)
            width = (F if cfg.FK in (1, 2, 6, 7, 8) else 9 * 9 + F - 9 if cfg.FK == 3 else
                     F ** 3 if cfg.FK == 4 else F ** 4 if cfg.FK == 9 else
                     len(mixed_pair_columns(F)) + 3 ** 4 if cfg.FK == 10 else
                     len(pair_columns(cfg)) if cfg.FK == 5 else F * F)
            out += [(f"{l}.qkv", D + 2 * cfg.KVD, D), (f"{l}.o", D, D),
                    (f"{l}.xy", sum(code_widths(cfg)), D),
                    (f"{l}.C", D, width)]
            continue
        out += [(f"{l}.qkv", 3 * D, D), (f"{l}.o", D, D), (f"{l}.xy", 2 * F, D), (f"{l}.C", D, F * F)]
    if cfg.DI:
        out.append(("proj", D, cfg.DI))     # the image projector (docs/vlm.md): features (DI) -> residual rows (D)
    if getattr(cfg, "NG", 0):
        out.append(("grp", cfg.NG, D))      # the two-level head's group scorer (tern/intref_head2.py)
    if getattr(cfg, "GATE", 0):
        out += gate_names(cfg)
    return out


def gate_names(cfg):
    """(name, rows, cols) of the per-head output gates (cfg.GATE): "L.g" (H x D) per layer, after every other matrix."""
    return [(f"{l}.g", cfg.H, cfg.D) for l in range(cfg.NL)]


def gain_names(cfg):
    return [f"{l}.{g}" for l in range(cfg.NL) for g in ("ga", "gm")] + ["gf"]


LR_KEYS = ("layers", "E", "grp", "proj", "gains")


def lr_q(v):
    """A multiplier F as Q16: round(F 2^16) (the trainer's qround(parse_float(v) 65536.0))."""
    f = float(v)
    assert f >= 0.0, f"lr multiplier {v}: >= 0"
    return math.floor(f * 65536.0 + 0.5)


def lr_cleared(v):
    return v in (None, "", "none", "1", "1.0")


def lr_mults(cfg, layers="", E="", grp="", proj="", gains=""):
    """Per-tensor lr multipliers (Q16) of the trainer's lr_layers= / lr_E= / lr_grp= / lr_proj= / lr_gains= options
    (strings as given; docs/integer_hybrid.md "Per-layer learning rates"): a dict name -> m for every matrix and gain.
    lr_layers=KEY:F,... with KEY a layer L (every tensor named L.*) or a tensor's name; each factor q = lr_q(F) naming
    a tensor folds into its m (from 2^16) as m = m q >> 16, in the order lr_layers (items in order), E, grp, proj, gains
    (every gain, gf too). The update steps tensor n with lr_n = lr m_n >> 16 and weight decay lr_n // 10 (trit E: eta,
    gamma, escale x lr_E / the peak lr)."""
    names = [n for n, _, _ in mat_names(cfg)] + gain_names(cfg)
    m = {n: 1 << 16 for n in names}
    if not lr_cleared(layers):
        for item in layers.split(","):
            key, v = item.split(":")
            q = lr_q(v)
            hit = [n for n in names if n == key or n.startswith(key + ".")]
            assert hit, f"lr_layers: no layer or tensor {key}"
            for n in hit:
                m[n] = (m[n] * q) >> 16
    for name, v in (("E", E), ("grp", grp), ("proj", proj)):
        if not lr_cleared(v):
            assert name in m, f"lr_{name}: the model has no {name}"
            m[name] = (m[name] * lr_q(v)) >> 16
    if not lr_cleared(gains):
        q = lr_q(gains)
        for n in gain_names(cfg):
            m[n] = (m[n] * q) >> 16
    return m


def rule_index(cfg, name):
    """k of the rule's PRNG seed seed + (1000 + k) 2^32."""
    if name.count(".") == 2:
        return lora_rule_index(cfg, name)
    if name == "E":
        return 0
    if name == "gf":
        return 1 + 6 * cfg.NL
    if name == "proj":
        return 2 + 6 * cfg.NL
    if name == "grp":
        return 3 + 6 * cfg.NL
    l, kind = name.split(".")
    if kind == "g":                     # the output gates (cfg.GATE): after the group scorer
        return 4 + 6 * cfg.NL + int(l)
    return 1 + 6 * int(l) + {"ga": 0, "qkv": 1, "o": 2, "gm": 3, "xy": 4, "C": 5}[kind]


def quantize_rows(w):
    """A float matrix (rows, cols) as the int16 master and the Q32 row scale (initialization only):
    e = max(round(rowmax / 127 2^32), 1), P = clip(round(w 2^40 / e), +-32512)."""
    w = np.asarray(w, dtype=np.float64)
    rmax = np.abs(w).max(axis=1)
    e = np.maximum(np.round(rmax / 127.0 * 2.0**32), 1).astype(I64)
    P = np.clip(np.round(w / (e[:, None] / 2.0**40)), -QMAX16, QMAX16).astype(I64)
    return P, e


def from_float(cfg, flat, seed=0, groups=None):
    """Integer parameters from the float trainer's flat float32 parameters (examples/hybrid_model.tern layout,
    MLX's initialization or any checkpoint): {name: P (int16 values), name.e: scales, gains Q16}; a two-level head
    (cfg.NG > 0) gets its group scorer from E and the map groups (intref_head2.init_grp)."""
    flat = np.asarray(flat, dtype=np.float32).astype(np.float64)
    V, D, NL, F = cfg.V, cfg.D, cfg.NL, cfg.F
    o = 0

    def take(n):
        nonlocal o
        a = flat[o:o + n]
        o += n
        return a

    par = {}
    par["E"], par["E.e"] = quantize_rows(take(V * D).reshape(V, D))
    WQ = D + 2 * cfg.KVD if getattr(cfg, "llama", False) else 3 * D
    for l in range(NL):
        par[f"{l}.ga"] = np.round(take(D) * 65536).astype(I64)
        par[f"{l}.qkv"], par[f"{l}.qkv.e"] = quantize_rows(take(WQ * D).reshape(WQ, D))
        par[f"{l}.o"], par[f"{l}.o.e"] = quantize_rows(take(D * D).reshape(D, D))
        par[f"{l}.gm"] = np.round(take(D) * 65536).astype(I64)
        code_rows = sum(code_widths(cfg))
        par[f"{l}.xy"], par[f"{l}.xy.e"] = quantize_rows(take(code_rows * D).reshape(code_rows, D))
        if getattr(cfg, "FK", 0):       # (SwiGLU / experimental structured bilinear: D x active pairs)
            width = (F if cfg.FK in (1, 2, 6, 7, 8) else 9 * 9 + F - 9 if cfg.FK == 3 else
                     F ** 3 if cfg.FK == 4 else F ** 4 if cfg.FK == 9 else
                     len(mixed_pair_columns(F)) + 3 ** 4 if cfg.FK == 10 else len(pair_columns(cfg)))
            par[f"{l}.C"], par[f"{l}.C.e"] = quantize_rows(take(D * width).reshape(D, width))
        else:
            par[f"{l}.C"], par[f"{l}.C.e"] = quantize_rows(take(F * F * D).reshape(F * F, D).T)
    par["gf"] = np.round(take(D) * 65536).astype(I64)
    assert o == len(flat)
    if cfg.DI:
        par["proj"], par["proj.e"] = init_proj(cfg, par["E"], par["E.e"], seed)
    if getattr(cfg, "NG", 0):
        from . import intref_head2 as H2
        assert groups is not None, "a two-level head (cfg NG > 0) needs its groups"
        par["grp"], par["grp.e"] = H2.init_grp(par["E"], par["E.e"], groups)
    if getattr(cfg, "GATE", 0):
        par.update(init_gates(cfg))
    return par


# ------------------------------------------------------------------ per-head output gates (gate=1)
#
# LFM3's gate: z = lin(h, L.g) per token and head (h: the attention's normed input, as qkv's; Q16, clamped to +-(2^24 -
# 1), counted), the multiplier m = 2 sigma(z) in Q15 (gate_mul: m(0) = 2^15 exactly, monotone, 0 <= m <= 2^16), the
# head's attention output O_h <- clamp(rshr(O_h m_h, 15)) (Q16, counted) before o's quantization. L.g = 0 gives z = 0, m
# = 2^15, rshr(O 2^15, 15) = O: a gated model with zero gates is the ungated one bit for bit (init_gates; the retrofit
# from=CKPT gate=1). Backward (gate_bwd): dO = satc(rshr(dO' m, 15)), dm = satc(sum_head rshr(dO' O, 16)) (Q24),
# dz = satc(rshr(dm m (2^16 - m), 31)) (Q24: dm 2 sigma (1 - sigma)), then dz through L.g like any lin (lin_dx into the
# attention input's gradient, lin_dw for L.g's) on the error quantizers' stream seed + GATE_STREAM 2^32, ctr = 256 t +
# 2 l (+ 1 for dW). Bounds: |dO' O| < 2^62, the head's sum of DH <= 128 terms < 2^53 before its satc, dm m (2^16 - m)
# < 2^31 2^30 = 2^61, dO' m < 2^47.
GATE_STREAM = 5
Z_MAX = (1 << 24) - 1


def gate_e(D):
    """The gates' initial row scale (Q32): an int8 copy of 127 is a weight of 1 / sqrt(D) (2^36 // (127 isqrt(D 2^8)))."""
    return max(1, (1 << 36) // (127 * math.isqrt(D << 8)))


def init_gates(cfg):
    """Zero gate matrices (int16 master 0, row scale gate_e(D)) for every layer: z = 0, the ungated model exactly."""
    out = {}
    for n, r, c in gate_names(cfg):
        out[n], out[n + ".e"] = np.zeros((r, c), I64), np.full(r, gate_e(cfg.D), I64)
    return out


E0 = 1073682383         # iexp(0) (Q30; the polynomial's value at 0, 2^30 (1 - 5.6e-5))


def gate_mul(z):
    """m = 2 sigma(z) in Q15 of z (Q16), with e^-|z| as iexp(-|z|) / iexp(0): e = iexp(-|z|) (Q30), den = E0 + e,
    z >= 0: m = round(2^16 E0 / den), z < 0: m = round(2^16 e / den) (round half up: (num + den / 2) // den). m(0) =
    2^15 exactly (e = E0), monotone (iexp is), 0 <= m <= 2^16 (2^16 for z >= 2^20.6, 0 for z <= -2^20.6)."""
    z = np.asarray(z, I64)
    e = R.iexp(-np.abs(z))
    den = E0 + e
    num = np.where(z >= 0, I64(E0) << 16, e << 16)
    return (num + (den >> 1)) // den


def gate_apply(O, m, H):
    """O (N, D) Q16 with head h's columns times m[:, h] (Q15): clamp(rshr(O m, 15)) (counted)."""
    N, D = O.shape
    v = np.asarray(O, I64).reshape(N, H, D // H)
    return clampc(rshr(v * np.asarray(m, I64)[:, :, None], 15).reshape(N, D), I32MAX)


def gate_of(w8, e, hq, ha, O, H):
    """O (N, D) gated by an output gate (its int8 copy w8 (H, D) and row scales e; the normed input hq, ha), or O as
    it is when w8 is None (an ungated model): for tools that rebuild the forward (lens/)."""
    if w8 is None:
        return O
    return gate_apply(O, gate_mul(lin(hq, ha, w8, e, 16, Z_MAX)), H)


def gate_par(par, l, hq, ha, O, H):
    """gate_of with layer l's gate from a checkpoint's parameters (par["L.g"], its masters; none: O as it is)."""
    n = f"{l}.g"
    return gate_of(w8(par[n]) if n in par else None, par.get(n + ".e"), hq, ha, O, H)


def gate_bwd(dOg, O, m, H):
    """(dO, dz): the gradient (Q24) of the ungated O and of z from dOg (the gated O's, Q24), O (Q16), m (Q15)."""
    N, D = O.shape
    dv = np.asarray(dOg, I64).reshape(N, H, D // H)
    mm_ = np.asarray(m, I64)
    dO = satc(rshr(dv * mm_[:, :, None], 15)).reshape(N, D)
    dm = satc(rshr(dv * np.asarray(O, I64).reshape(N, H, D // H), 16).sum(axis=-1))
    dz = satc(rshr(dm * (mm_ * ((1 << 16) - mm_)), 31))
    return dO, dz


# ------------------------------------------------------------------ images (docs/vlm.md)

PROJ_STREAM = 2         # the projector's initialization draws: seed + 2 2^32, ctr 0


def init_proj(cfg, PE, eE, seed):
    """The image projector's initialization (integers): an int16 master uniform on +-32512 and one row scale e for all
    rows, so that its output on features of RMS 1 has about the RMS of the embedding rows (real E8 e / 2^32):
    rms = isqrt(sum (E8 e)^2 // (V D)) (Q32), e = max(1, rms 1774 // (127 isqrt(DI 2^20))) (1774 / 1024 ~ sqrt 3, the
    int8 copy's uniform RMS 127 / sqrt 3); P = ((r >> 16) 65025 >> 16) - 32512 of r = lowbias32 draws."""
    E8 = w8(PE)
    S = sum(int(e) ** 2 * int(s) for e, s in zip(eE, (E8 * E8).sum(axis=1)))
    rms = math.isqrt(S // (cfg.V * cfg.D))
    e = max(1, rms * 1774 // (127 * math.isqrt(cfg.DI << 20)))
    r = B.rnd32(np.arange(cfg.D * cfg.DI), B.prng_key(seed + (PROJ_STREAM << 32), 0))
    P = (((r >> 16) * 65025) >> 16) - QMAX16
    return P.reshape(cfg.D, cfg.DI), np.full(cfg.D, e, I64)


def image_rows(rows, f8, fa):
    """A batch's image inputs from its tokens' feature rows (rows[j] >= 0: the token's embedding input gets the
    projection of feature row rows[j]; -1: none) and the feature store (f8 (R, DI) int8 rows, fa (R) Q24 units):
    (F8 (N, DI), FA (N)), zero where rows < 0."""
    rows = np.asarray(rows, I64).reshape(-1)
    has = rows >= 0
    r = np.where(has, rows, 0)
    return (np.where(has[:, None], np.asarray(f8, I64)[r], 0), np.where(has, np.asarray(fa, I64)[r], 0))


# ------------------------------------------------------------------ low-rank adapters (docs/lora.md)

LORA_STREAM = 4         # the adapters' error quantizers: seed + 4 2^32, ctr = 16 (NL t + l) + 4 site + w
LORA_INIT = 5           # A's initialization draws: seed + 5 2^32, ctr = 4 l + site
LORA_EB = 1 << 23       # B's initial row scale (Q32; its master is 0: the rule's row renormalization adapts it)


def lora_names(cfg, r, sites):
    """(name, rows, cols) of the adapters of rank r on the given sites of every layer, in the rule's order: per layer,
    per site in SITES order, A (r, in) then B (out, r); in / out are the site's (Cfg's matrices: qkv (3D, D), o (D, D),
    xy (2F, D), C (D, F^2))."""
    if not r:
        return []
    D, F = cfg.D, cfg.F
    shp = {"qkv": (3 * D, D), "o": (D, D), "xy": (2 * F, D), "C": (D, F * F)}
    out = []
    for l in range(cfg.NL):
        for s in SITES:
            if s in sites:
                o, i = shp[s]
                out += [(f"{l}.{s}.la", r, i), (f"{l}.{s}.lb", o, r)]
    return out


def lora_rule_index(cfg, name):
    """k of an adapter's rule seed seed + (1000 + k) 2^32: 4 + 6 NL + 8 l + 2 site + (0 A, 1 B)."""
    l, s, w = name.split(".")
    return 4 + 6 * cfg.NL + 8 * int(l) + 2 * SITES.index(s) + (w == "lb")


def lora_init(cfg, r, sites, seed):
    """The adapters' initial integers: A an int16 master uniform on +-16256 (half the range: an outward step does not
    halve the row's resolution at once; W8 on +-64) with one row scale e for every row, the real bound a = 16256 e /
    2^40 = 1 / sqrt(in) (PEFT's kaiming_uniform(a = sqrt 5) bound) for the sites that read a norm or attention output,
    1 for the cube's (its input, the pair code, has l2 norm 1): e = isqrt((2^80 // 16256^2) // in) and 2^40 // 16256;
    draws P = ((r >> 16) 32513 >> 16) - 16256 of r = rnd32(i, prng_key(seed + 5 2^32, 4 l + site)). B is 0 with row
    scales LORA_EB (so the adapted model starts as the base, exactly)."""
    par = {}
    for n, rows, cols in lora_names(cfg, r, sites):
        l, s, w = n.split(".")
        if w == "lb":
            par[n], par[n + ".e"] = np.zeros((rows, cols), I64), np.full(rows, LORA_EB, I64)
            continue
        e = (1 << 40) // 16256 if s == "C" else math.isqrt(((1 << 80) // (16256 * 16256)) // cols)
        key = B.prng_key(seed + (LORA_INIT << 32), 4 * int(l) + SITES.index(s))
        rr = B.rnd32(np.arange(rows * cols), key)
        par[n] = ((((rr >> 16) * 32513) >> 16) - QMAX16 // 2).reshape(rows, cols)
        par[n + ".e"] = np.full(rows, e, I64)
    return par


def bake_lora(cfg, par, lora_par, r, sites):
    """The base parameters with the adapters merged into the int16 masters (integers only): per adapted matrix, row
    values S in units of 2^-64 (the cube's times sqrt(D0), as its forward: the adapter adds B A xy, the cube sqrt(D) C
    xy) S = P e 2^24 sqd' + (B8 eB) (A8 eA) 2^14 sqd'' (sqd' = SQD, sqd'' = 2^14 for the cube; 1 and 1 otherwise:
    S = P e 2^24 + B8 eB A8 eA), then P' = round(S / (e' 2^24 sqd')) with e' = e, doubled until |P'| <= 32512 (the
    rule's row renormalization). Without adapters (B = 0) every master is kept. The forward reads rshr(P', 8): a delta
    below half an int8 level moves W8 only where it crosses a level (P's low byte dithers it)."""
    out = {k: np.array(v) for k, v in par.items()}
    S_ = sqd(cfg.D0)
    for n, _, _ in lora_names(cfg, r, sites):
        if not n.endswith(".la"):
            continue
        W = n[:-3]
        A8, eA = w8(lora_par[n]), lora_par[n + ".e"]
        B8, eB = w8(lora_par[W + ".lb"]), lora_par[W + ".lb.e"]
        BA = (B8 * eB[:, None]).astype(object) @ (A8 * eA[:, None]).astype(object)    # exact: Python ints
        P, e = par[W].astype(object), par[W + ".e"].astype(object)
        cube_site = W.endswith(".C")
        k1, k2 = (S_, 1 << 14) if cube_site else (1, 1)
        S = P * (e[:, None] << 24) * k1 + BA * k2
        e2 = np.array([int(v) for v in e], dtype=object)
        while True:
            den = (e2[:, None] << 24) * k1
            P2 = np.vectorize(lambda s, d: (2 * s + d) // (2 * d), otypes=[object])(S, den)    # round half up
            big = np.array([max(abs(int(v)) for v in row) > QMAX16 for row in P2])
            if not big.any():
                break
            e2 = np.where(big, e2 * 2, e2)
        out[W], out[W + ".e"] = P2.astype(I64), e2.astype(I64)
        assert (out[W + ".e"] < E_MAX).all(), f"{W}: a row scale beyond 2^29"
    return out


def lin_pair(xy, axy, W8, e):
    """A matrix on the pair codes (the cube's input without its sqrt(D)): rshr(acc rshr(a_xy e, 34), 22) [Q16],
    acc = xy16 W8^T (|acc| < CQ^2 127 F^2 < 2^34; a_xy e / 2^34 < 2^25: the product < 2^59)."""
    acc = mm(xy, np.asarray(W8).T)
    mult = rshr(np.asarray(axy, I64)[:, None] * np.asarray(e, I64)[None, :], 34)
    return clampc(rshr(acc * mult, 22), I32MAX)


def to_float(cfg, par):
    """The integer parameters as the float trainer's flat layout (real values; for MLX evaluation only)."""
    out = [real_mat(par, "E").reshape(-1)]
    for l in range(cfg.NL):
        out += [par[f"{l}.ga"] / 65536.0, real_mat(par, f"{l}.qkv").reshape(-1), real_mat(par, f"{l}.o").reshape(-1),
                par[f"{l}.gm"] / 65536.0, real_mat(par, f"{l}.xy").reshape(-1), real_mat(par, f"{l}.C").T.reshape(-1)]
    out.append(par["gf"] / 65536.0)
    return np.concatenate(out).astype(np.float32)


def real_mat(par, n):
    return w8(par[n]) * (par[n + ".e"][:, None] / 2.0**32)


def w8(P):
    """The forward's int8 copy of an int16 master."""
    return rshr(P, 8)


def rope_table(T, DH, ropeint=1):
    """(T, DH / 2, 2) Q14 cos / sin of p 10000^(-2j / DH): the integer table (tern/intref_rope.py, the default: the same
    on every machine); ropeint = 0: rope_table_libm."""
    if ropeint:
        from . import intref_rope as RI
        return RI.rope_tables(T, DH)[0]
    return rope_table_libm(T, DH)


def rope_table_libm(T, DH):
    """rope_table in float64 with libm (the escape hatch rope_int=0 and the reference of tests / research scripts:
    MACHINE-DEPENDENT, another libm may round an entry differently). Equal to the integer table at every length an
    existing checkpoint uses (scripts/research/ropeint_diff.py --checkpoints)."""
    hd = DH // 2
    t = np.zeros((T, hd, 2), dtype=I64)
    for p in range(T):
        for j in range(hd):
            f = math.exp(-float(2 * j) / float(DH) * math.log(10000.0))
            a = float(p) * f
            t[p, j, 0] = round(math.cos(a) * 16384.0)
            t[p, j, 1] = round(math.sin(a) * 16384.0)
    return t


def yarn_at(yl, T):
    """A checkpoint's YaRN (L, T0) (rope.npy; (0, 0): the plain table) for a context of T positions: past L, YaRN's
    tables for L = T over the same T0 (the tables for L break past L: docs/long_context.md); within L, (L, T0) as it
    is. The plain table stays plain."""
    L, t0 = yl
    return (T, t0) if L > 0 and T > L else (L, t0)


def ckpt_tables(cfg, T):
    """The RoPE tables (k's, q's) of T positions for a checkpoint's Cfg: YaRN's for L over T0 when it carries
    cfg.yarn = (L, T0) (intref_hybrid_decode.load_params of a YaRN fine-tune: its rope.npy; L = T past L: yarn_at),
    else the plain table twice; the integer tables (intref_rope) unless cfg.ropeint = 0 (a run's ropeint.npy = [0])."""
    L, t0 = yarn_at(getattr(cfg, "yarn", (0, 0)), T)
    return rope_tables(T, cfg.DH, t0, L, getattr(cfg, "ropeint", 1))


def ckpt_kw(cfg, T=None):
    """Trainer's keywords for a loaded checkpoint's Cfg (intref_hybrid_decode.load_params): its YaRN tables (T: the
    window, yarn_kw), a two-level head's groups, its quantized queries, its windows (local / global attention)."""
    kw = dict(yarn_kw(cfg, T))
    if getattr(cfg, "NG", 0):
        kw["groups"] = cfg.groups
    if getattr(cfg, "qlevels", 0):
        kw["qlevels"] = cfg.qlevels
    if getattr(cfg, "window", None) is not None:
        kw["window"] = cfg.window
    if tuple(getattr(cfg, "rope_glob", ROPE_GLOB_DEFAULT)) != ROPE_GLOB_DEFAULT:
        kw["rope_glob"] = tuple(cfg.rope_glob)
    return kw


def ckpt_lcfg(cfg, c, l):
    """c (a Cfg made for a loaded checkpoint's cfg, e.g. of another T) for layer l's attention: with the layer's
    windows when the checkpoint has local heads (cfg.window: intref_hybrid_decode.load_params, its window.npy), as
    Trainer.lcfg; c itself without."""
    win = window_split(getattr(cfg, "window", None), c.NL, c.H)
    return c if win is None else with_window(c, win[0][l], win[1])


def yarn_kw(cfg, T=None):
    """Trainer's yarn / yarn_t0 (and ropeint) for a checkpoint's Cfg (cfg.yarn, cfg.ropeint, as ckpt_tables; T: the
    window, past the checkpoint's L YaRN for L = T, yarn_at)."""
    L, t0 = getattr(cfg, "yarn", (0, 0))
    if T is not None:
        L, t0 = yarn_at((L, t0), T)
    kw = {"yarn": L, "yarn_t0": t0}
    kw["ropeint"] = getattr(cfg, "ropeint", 1)
    return kw


def rope_tables(tmax, DH, T0, yarn=0, ropeint=1):
    """The RoPE tables (tmax, DH / 2, 2) Q14 of k and of q: the integer tables of the definition below (ropeint = 1, the
    default: tern/intref_rope.py, no float, the same on every machine); ropeint = 0 (rope_int=0, a run's ropeint.npy =
    [0]): libm's below, MACHINE-DEPENDENT (rope_tables_libm).
    yarn = 0 both H.rope_table; yarn = L (the target length)
    YaRN for a model trained on T0 positions: theta_j = 10000^(-2j / DH), s = L / T0, r_j = T0 / (2 pi / theta_j),
    g_j = clip((r_j - 1) / 31, 0, 1), theta'_j = (1 - g_j) theta_j / s + g_j theta_j (the high frequencies kept, the
    low ones interpolated); k: round(cos / sin(p theta'_j) 16384), q: the same angles with magnitude 16384 (0.1 ln s
    + 1)^2 (the attention temperature, on q only: k is quantized per head vector). In float64 with libm, in this order
    (examples/hybrid_int_decode.tern rope_tab computes the same floats)."""
    if ropeint:
        from . import intref_rope as RI
        return RI.rope_tables(tmax, DH, T0, yarn)
    return rope_tables_libm(tmax, DH, T0, yarn)


def rope_tables_libm(tmax, DH, T0, yarn=0):
    """rope_tables in float64 with libm (machine-dependent; rope_int=0 and the tests' / research scripts' reference)."""
    if yarn <= 0:
        t = rope_table_libm(tmax, DH)
        return t, t
    hd = DH // 2
    s = float(yarn) / float(T0)
    th = []
    for j in range(hd):
        f = math.exp(-float(2 * j) / float(DH) * math.log(10000.0))
        r = float(T0) / (2.0 * math.pi / f)
        g = min(max((r - 1.0) / 31.0, 0.0), 1.0)
        th.append((1.0 - g) * f / s + g * f)
    u = 0.1 * math.log(s) + 1.0
    mag = u * u
    tk = np.zeros((tmax, hd, 2), dtype=I64)
    tq = np.zeros((tmax, hd, 2), dtype=I64)
    for p in range(tmax):
        for j in range(hd):
            a = float(p) * th[j]
            c, sn = math.cos(a) * 16384.0, math.sin(a) * 16384.0
            tk[p, j] = round(c), round(sn)
            tq[p, j] = round(c * mag), round(sn * mag)
    return tk, tq


# ------------------------------------------------------------------ positions on the global heads (rope_glob)
#
# rope_glob = (mode, theta) (docs/integer_hybrid.md "Positions on the global heads"; LFM3's global layers): the heads
# with window 0 in the run's layout (window.npy; without one every head) rotate q and k by tables of their own, the local
# heads keep the run's tables. mode 0 "full": every pair with the base theta (theta 10000: today's tables, nothing
# changes); 1 "partial": the first DH / 4 pairs (floor(hd / 2), the highest frequencies of the full head-dim
# progression with base theta) rotate, the others are the identity (Q14 cos 16384, sin 0: rshr(x 16384, 14) = x
# exactly); 2 "none": the identity on every pair (NoPE). YaRN (yarn = L over T0) applies to the rotated pairs as to
# today's (the identity pairs stay the identity: frequency 0); its q temperature only to tables that rotate every pair
# (full): under partial / none the global heads' q table is their k table (no temperature; LFM3 has none). A run keeps
# [mode, theta] in RUN/rope_glob.npy (absent: [0, 10000]). The integer tables only (rope_int=1).
ROPE_GLOB_MODES = ("full", "partial", "none")
ROPE_GLOB_DEFAULT = (0, 10000)


def rope_glob_of(mode="full", theta=10000):
    """(mode, theta) of the options rope_glob=full|partial|none rope_glob_theta=N."""
    m = ROPE_GLOB_MODES.index(mode) if isinstance(mode, str) else int(mode)
    assert m in (0, 1, 2) and 2 <= int(theta) < 1 << 40, f"rope_glob=({mode}, {theta})"
    return (m, int(theta))


def glob_tables(tmax, DH, T0, yarn=0, ropeint=1, rg=ROPE_GLOB_DEFAULT):
    """The global heads' RoPE tables (k's, q's) (tmax, DH / 2, 2) Q14 for rope_glob rg = (mode, theta), or None when
    they are the run's own (full, 10000). (Cached: the same arrays for the same arguments; read only.)"""
    mode, theta = rg
    if mode == 0 and theta == 10000:
        return None
    assert ropeint, "rope_glob: the integer RoPE tables only (rope_int=1)"
    return _glob_tables(int(tmax), int(DH), int(T0), int(yarn), int(mode), int(theta))


@functools.lru_cache(maxsize=16)
def _glob_tables(tmax, DH, T0, yarn, mode, theta):
    from . import intref_rope as RI
    hd = DH // 2
    nrot = hd if mode == 0 else hd // 2 if mode == 1 else 0
    tk, tq = RI.rope_tables(tmax, DH, T0, yarn, base=theta, nrot=nrot)
    return (tk, tq) if mode == 0 else (tk, tk)


def glob_heads(win, l, H):
    """(H,) bool: layer l's global heads (window 0; win = window_split's (W, S) or None: every head)."""
    if win is None:
        return np.ones(H, bool)
    return np.asarray(win[0][l]) == 0


def layer_table(base, glob, gm):
    """A layer's table: base (T, hd, 2) where no head is global (gm (H,) bool), glob where all are, else the per-head
    tables (T, H, hd, 2) (rope / rope_bwd read either)."""
    if glob is None or not gm.any():
        return base
    if gm.all():
        return glob
    return np.where(gm[None, :, None, None], glob[:, None], base[:, None])


def ckpt_layer_tables(cfg, T, l, tabs=None):
    """Layer l's RoPE tables (k's, q's) for a loaded checkpoint's Cfg (ckpt_tables: its YaRN, its rope_glob on its
    global heads, cfg.window); tabs: ckpt_tables(cfg, T) already made."""
    tk, tq = tabs if tabs is not None else ckpt_tables(cfg, T)
    L, t0 = yarn_at(getattr(cfg, "yarn", (0, 0)), T)
    g = glob_tables(len(tk), cfg.DH, t0, L, getattr(cfg, "ropeint", 1), getattr(cfg, "rope_glob", ROPE_GLOB_DEFAULT))
    if g is None:
        return tk, tq
    gm = glob_heads(window_split(getattr(cfg, "window", None), cfg.NL, cfg.H), l, cfg.H)
    return layer_table(tk, g[0], gm), layer_table(tq, g[1], gm)


# ------------------------------------------------------------------ forward ops

def embed(E8, e, tok):
    return clampc(rshr(E8[tok] * e[tok][:, None], 16), I32MAX)


def quant(v):
    """Absmax int8 of the rows of a Q16 tensor: q, unit a (Q24: real = q a / 2^24)."""
    v = np.asarray(v, dtype=I64)
    m = np.abs(v).max(axis=-1)
    Rq = np.where(m > 0, (I64(127) << 32) // np.maximum(m, 1), 0)
    q = np.sign(v) * ((np.abs(v) * Rq[:, None] + (I64(1) << 31)) >> 32)
    return q, (m << 8) // 127


def lin(q8, a, W8, e, s2, lim, res=None):
    """rshr(acc rshr(a e, 24), s2) clamped to +-lim; with res: satc(res + .)."""
    acc = mm(q8, np.asarray(W8).T)
    mult = rshr(np.asarray(a, I64)[:, None] * np.asarray(e, I64)[None, :], 24)
    y = clampc(rshr(acc * mult, s2), lim)
    if res is not None:
        y = clampc(np.asarray(res, I64) + y, I32MAX)
    return y


def rope(x, cfg, table):
    """RoPE on Q12 rows (N, D) (halves of every head), clamped to +-(2^20 - 1)."""
    N, D = x.shape
    H, DH, T = cfg.H, cfg.DH, cfg.T
    hd = DH // 2
    v = x.reshape(N, H, DH)
    tb = table[np.tile(cfg.pos(), N // T)] if hasattr(cfg, "pos") else table[np.arange(N) % T]  # (N, hd, 2)
    if tb.ndim == 4:                    # (a layer's per-head tables (T, H, hd, 2): rope_glob, Trainer.ltab)
        c, s = tb[..., 0], tb[..., 1]
    else:
        c, s = tb[:, None, :, 0], tb[:, None, :, 1]
    x1, x2 = v[..., :hd], v[..., hd:]
    o = np.concatenate([rshr(x1 * c - x2 * s, 14), rshr(x1 * s + x2 * c, 14)], axis=-1)
    return clampc(o, QKV_MAX).reshape(N, D)


def ternary(z, cfg):
    """quantize_vec(z, 2) per head vector: S1 = sum |z|, z^ = sign(z) [2 dh |z| > S1] s, s = round(S1 / dh)."""
    N, D = z.shape
    DH = cfg.DH
    v = z.reshape(N, cfg.H, DH)
    S1 = np.abs(v).sum(axis=-1, keepdims=True)
    keep = 2 * DH * np.abs(v) > S1
    s = (2 * S1 + DH) // (2 * DH)
    return (np.sign(v) * keep * s).reshape(N, D)


def levels(z, cfg):
    """KVQ = L > 1 (L = 4: two balanced trits per entry): per head vector M = max |z|, n = sign(z) round(L |z| / M)
    (half up: (2 L |z| + M) // (2 M), in 0..L), z^ = n s with s = round(M / L) = (2 M + L) // (2 L); M = 0 gives 0.
    MLX: train_memory.py --kv-levels L --kv-scale max."""
    N, D = z.shape
    L, DH = cfg.KVQ, cfg.DH
    v = z.reshape(N, cfg.H, DH)
    M = np.abs(v).max(axis=-1, keepdims=True)
    n = (2 * L * np.abs(v) + M) // np.maximum(2 * M, 1)
    s = (2 * M + L) // (2 * L)
    return (np.sign(v) * n * s).reshape(N, D)


def kv_quant(z, cfg):
    return ternary(z, cfg) if cfg.KVQ == 1 else levels(z, cfg)


class _QL:
    def __init__(self, cfg, L):
        self.H, self.DH, self.KVQ = cfg.H, cfg.DH, L


def q_quant(q, cfg, L):
    """Quantized queries (inference; docs/integer_hybrid.md "Trit queries"): q after RoPE (and its clamp) quantized
    per head vector exactly as K and V are with KVQ = L (L = 1: ternary, the absmean rule; L > 1: levels -L..L, L = 4
    two balanced trits); L = 0: q unchanged. Then q^ = s_q n_q, so every score q^ . k^_j = s_q s_j (n_q . n_j)."""
    if L == 0:
        return q
    c = _QL(cfg, L)
    return ternary(q, c) if L == 1 else levels(q, c)


def heads(x, cfg):
    return x.reshape(cfg.B, cfg.T, cfg.H, cfg.DH).transpose(0, 2, 1, 3)


def unheads(x, cfg):
    return x.transpose(0, 2, 1, 3).reshape(cfg.N, cfg.D)


# ------------------------------------------------------------------ local / global attention (windows)
#
# A window per (layer, head): W = 0 global (every key of the mask), W > 0 local: query i attends to the keys j of the
# mask with |pos(i) - pos(j)| < W (causal: i - j < W, the last W positions including its own) plus the sinks, the keys
# at positions pos(j) < S (the first S tokens of the sequence; StreamingLLM's attention sinks; S = 0: none). pos is
# the RoPE position (Cfg.pos: t, or bd3's t mod L). The integer softmax over the kept keys is unchanged (a mask on the
# keys): with no local head every integer is what it was. A run keeps the layout in RUN/window.npy, an int64 vector
# [S, W(0, 0), .., W(0, H - 1), W(1, 0), .., W(NL - 1, H - 1)] (1 + NL H entries; docs/integer_hybrid.md "Local /
# global attention"). A Cfg carries the windows of the layer at hand as cfg.hw ((H,) int64, None: all global) and
# cfg.sinks (S): Trainer.lcfg(l).
SINKS = 1               # the default S of a layout with local heads (window_layout)


def window_layout(NL, H, window=0, glob=(), heads=None, sinks=SINKS):
    """The window vector (1 + NL H,) of the options: every head W = window (0: none local) but the layers in glob
    (global); heads: an (NL, H) array of windows instead (window_heads=FILE). sinks: S."""
    if heads is not None:
        w = np.asarray(heads, I64).reshape(NL, H)
    else:
        w = np.full((NL, H), int(window), I64)
        for l in glob:
            assert 0 <= l < NL, f"global layer {l}: 0..{NL - 1}"
            w[l] = 0
    assert (w >= 0).all() and sinks >= 0
    return np.concatenate([[int(sinks)], w.reshape(-1)]).astype(I64)


def window_split(vec, NL, H):
    """(W (NL, H), S) of a window vector, or None when no head is local (vec None or all W = 0)."""
    if vec is None:
        return None
    v = np.asarray(vec, I64).reshape(-1)
    assert len(v) == 1 + NL * H, f"window: {len(v)} entries, the model needs 1 + NL H = {1 + NL * H}"
    assert (v >= 0).all()
    W = v[1:].reshape(NL, H)
    if not W.any():
        return None
    return W, int(v[0])


def with_window(cfg, hw, sinks):
    """cfg for one layer: its heads' windows hw ((H,), None or all 0: all global) and the sinks S."""
    import copy
    c = copy.copy(cfg)
    c.hw = None if hw is None or not np.any(hw) else np.asarray(hw, I64).reshape(-1)
    c.sinks = int(sinks)
    return c


def _pos(cfg, t):
    return t % cfg.L if getattr(cfg, "mask", "causal") == "bd3" else t


def window_keep(cfg, i0, i1, j0, j1):
    """(H, i1 - i0, j1 - j0) bool: the keys each head's window keeps (cfg.hw, cfg.sinks), None when all heads are
    global."""
    hw = getattr(cfg, "hw", None)
    if hw is None:
        return None
    pi = _pos(cfg, np.arange(i0, i1))[:, None]
    pj = _pos(cfg, np.arange(j0, j1))[None, :]
    w = hw[:, None, None]
    return (w == 0) | (np.abs(pi - pj)[None] < w) | (pj < cfg.sinks)[None]


def mask_block(cfg, i0, i1, j0, j1):
    """(i1 - i0, j1 - j0) bool: whether query i attends to key j, by cfg.mask (b = cfg.block, L = cfg.L):
    causal j <= i; full every j; block j // b <= i // b; bd3 (rows 0..L-1 the clean window, L..2L-1 its noisy copy):
    a clean i the clean j <= i (ordinary causal), a noisy i the noisy j of its own block ((j - L) // b == (i - L) // b)
    and the clean j of the blocks before it (j // b < (i - L) // b). Every row has a key: its own position.
    With local heads (cfg.hw: window_keep) the mask of every head, (H, i1 - i0, j1 - j0)."""
    m = _mask_base(cfg, i0, i1, j0, j1)
    keep = window_keep(cfg, i0, i1, j0, j1)
    return m if keep is None else m[None] & keep


def _mask_base(cfg, i0, i1, j0, j1):
    i = np.arange(i0, i1)[:, None]
    j = np.arange(j0, j1)[None, :]
    m, b = getattr(cfg, "mask", "causal"), cfg.block if hasattr(cfg, "block") else 1
    if m == "causal":
        return j <= i
    if m == "full":
        return np.ones((i1 - i0, j1 - j0), dtype=bool)
    if m == "block":
        return j // b <= i // b
    L = cfg.L
    bi = (i - L) // b
    return ((i < L) & (j <= i)) | ((i >= L) & (((j >= L) & ((j - L) // b == bi)) | ((j < L) & (j // b < bi))))


def attn_mask(cfg):
    """(T, T): mask_block over the whole window."""
    return mask_block(cfg, 0, cfg.T, 0, cfg.T)


def key_end(cfg, i1):
    """The keys rows ..i1 - 1 can attend to lie below this: i1 for the causal mask, T otherwise."""
    return i1 if getattr(cfg, "mask", "causal") == "causal" else cfg.T


def pbits_auto(T):
    """The decoders' pbits=auto for a context of T positions: 15 + max(0, ceil(log2(T / 1024))), at most 24 (Q23 at
    256K; a uniform row then keeps 2^N / T >= 2^5 per key, as Q15 does at 1024)."""
    n = 0
    while (1024 << n) < T:
        n += 1
    return min(PBITS + n, 24)


def with_pbits(cfg, n):
    """A copy of cfg whose global heads' probabilities are QN (pbits; local heads, cfg.hw > 0, stay Q15)."""
    import copy
    assert PBITS <= n <= PBITS_MAX, f"pbits={n}: {PBITS}..{PBITS_MAX}"
    c = copy.copy(cfg)
    c.pbits = int(n)
    return c


def head_bits(cfg):
    """(1, H, 1, 1) the probabilities' fraction bits per head: cfg.pbits (default 15) on the global heads, 15 on the
    local ones (cfg.hw > 0: a window of a few hundred keys gains nothing). With N = 15 everywhere every integer is
    the trained attention's."""
    nb = np.full(cfg.H, getattr(cfg, "pbits", PBITS), I64)
    hw = getattr(cfg, "hw", None)
    if hw is not None:
        nb = np.where(np.asarray(hw) > 0, PBITS, nb)
    return nb.reshape(1, cfg.H, 1, 1)


def qprobs(e, Ss, nb):
    """The probabilities ((e << N) + (Ss >> 1)) // Ss, N = nb (broadcast; head_bits)."""
    return ((e << nb) + (Ss >> 1)) // Ss


def no_pbits(cfg):
    assert getattr(cfg, "pbits", PBITS) == PBITS, "pbits != 15 is inference only (the backward reads Q15 probabilities)"


def probs(q, k, cfg):
    """Q15 attention probabilities (B, H, T, T) from q, k^ (Q12) over the keys of cfg's mask (mask_block); QN on the
    global heads with cfg.pbits = N (head_bits)."""
    qh, kh = heads(q, cfg), heads(k, cfg)
    d = mm(qh, kh.transpose(0, 1, 3, 2))
    S = rshr(d * isq(cfg.DH), 23)
    mask = attn_mask(cfg)
    S = np.where(mask, S, np.iinfo(I64).min // 4)
    mx = S.max(axis=-1, keepdims=True)
    e = np.where(mask, R.iexp(np.where(mask, S - mx, 0)), 0)
    Ss = e.sum(axis=-1, keepdims=True)
    return qprobs(e, Ss, head_bits(cfg))


# ------------------------------------------------------------------ depth attention (dattn=s)
#
# Depth-Attention (Hao et al. 2026, arXiv 2606.05014; the mechanism of Nanbeige's Depth-Hybrid-Attention): before
# layer l attends over the sequence, its query attends along depth over the keys of the same token in layers
# l - s, l - 2s, .. (>= 0) and its own, and mixes their values: v~_l = p_l v_l + sum_j p_j v~^_j, the sources' values
# being their layers' depth-mixed, quantized values v~^_j (what the K / V cache holds), then v~^_l = kv_quant(v~_l)
# replaces v^_l in the attention (and the cache): no parameters, the same cache. In integers: q, k before RoPE (Q12,
# the clamped qkv slices: the same position in every layer, so no table enters), scores S_m = rshr((q . k_m) isq, 23)
# as the attention's, Q15 probabilities over the M = 1 + len(sources) keys by the attention's iexp / qprobs
# (dmix="uniform": p = round(2^15 / M) each, no scores), v~ = clamp(rshr(sum_m p_m V_m, 15)). The backward mirrors
# attn_bwd's shifts with dO := dv~ (straight through the quantizer): dV_m = rshr(p_m dv~, 15), dP = rshr(dv~ . V_m, 12),
# dS = rshr(p (dP - rshr(sum p dP, 15)), 15), dS' = rshr(dS isq, 15), dq = rshr(sum_m dS'_m k_m, 12), dk_m =
# rshr(dS'_m q, 12). A source's dV and dk are added to its layer's (the backward runs the layers in reverse).
def dattn_sources(l, s):
    """The depth sources of layer l with stride s (0: none): l - s, l - 2s, .. >= 0, nearest first."""
    return [] if s <= 0 else list(range(l - s, -1, -s))


def depth_mix(q, k, v, srcs, cfg, mode="softmax"):
    """v~ (N, D) and the depth probabilities p (M, N, H), M = 1 + len(srcs): q, k, v (N, D) layer l's pre-RoPE q,
    k and raw v (Q12), srcs [(k_j, v~^_j)]."""
    N, H, DH = q.shape[0], cfg.H, cfg.DH
    M = 1 + len(srcs)
    Ks = np.stack([k] + [a for a, _ in srcs]).reshape(M, N, H, DH)
    Vs = np.stack([v] + [b for _, b in srcs]).reshape(M, N, H, DH)
    if mode == "uniform":
        p = np.full((M, N, H), ((1 << 15) + M // 2) // M, I64)
    else:
        d = (q.reshape(1, N, H, DH) * Ks).sum(axis=-1)
        S = rshr(d * isq(DH), 23)
        e = R.iexp(S - S.max(axis=0, keepdims=True))
        p = qprobs(e, e.sum(axis=0, keepdims=True), PBITS)
    vm = clampc(rshr((p[..., None] * Vs).sum(axis=0), 15), QKV_MAX)
    return vm.reshape(N, -1), p


def depth_mix_bwd(dvm, q, k, v, srcs, p, cfg, mode="softmax"):
    """(dv, [dv~^_j], dq, dk, [dk_j]) from dv~ (N, D), depth_mix's inputs and p."""
    N, H, DH = q.shape[0], cfg.H, cfg.DH
    M = p.shape[0]
    dh = dvm.reshape(1, N, H, DH)
    dV = satc(rshr(p[..., None] * dh, 15)).reshape(M, N, -1)
    if mode == "uniform":
        z = np.zeros_like(q)
        return dV[0], list(dV[1:]), z, z, [z] * (M - 1)
    Ks = np.stack([k] + [a for a, _ in srcs]).reshape(M, N, H, DH)
    Vs = np.stack([v] + [b for _, b in srcs]).reshape(M, N, H, DH)
    dP = satc(rshr((dh * Vs).sum(axis=-1), 12))
    rd = rshr((p * dP).sum(axis=0, keepdims=True), 15)
    dS = rshr(p * (dP - rd), 15)
    dS = rshr(dS * isq(DH), 15)
    dq = satc(rshr((dS[..., None] * Ks).sum(axis=0), 12)).reshape(N, -1)
    dK = satc(rshr(dS[..., None] * q.reshape(1, N, H, DH), 12)).reshape(M, N, -1)
    return dV[0], list(dV[1:]), dq, dK[0], list(dK[1:])


def attend(q, k, v, cfg):
    """O = rshr(sum_j p_j v^_j, 11 + N - 15) (N = 15: Q15 probabilities, the trained rshr 11; head_bits)."""
    p = probs(q, k, cfg)
    return clampc(unheads(rshr(mm(p, heads(v, cfg)), head_bits(cfg) - 4), cfg), I32MAX)


def _scores_block(qh, kh, j0, j1, cfg):
    """The scores S of keys j0..j1 (B, H, T, j1 - j0) and their causal mask, as probs computes them."""
    d = mm(qh, kh[:, :, j0:j1].transpose(0, 1, 3, 2))
    S = rshr(d * isq(cfg.DH), 23)
    return S, mask_block(cfg, 0, cfg.T, j0, j1)


def attend_3pass(q, k, v, cfg, block=256, probs_out=None, stats=False):
    """attend recomputed in three passes over blocks of keys, the scores never stored (the decoder's attn=recompute,
    docs/integer_hybrid.md "Recomputed attention"): pass 1 the running row maximum m of S, pass 2 S again and the sum
    Ss of iexp(S - m), pass 3 S again, p = ((iexp(S - m) << 15) + (Ss >> 1)) // Ss and the int64 sum of p v^, then
    rshr 11 and the clamp. The maximum and the sums are order-free integers, so the result is attend's bit for bit.
    probs_out: an int64 array (B, H, T, T) that receives the p of pass 3 (for tests: == probs). stats: also return
    each row's m and Ss ((B, H, T, 1) int64: what the training backward's recomputation needs, attn_bwd_recompute)."""
    qh, kh, vh = heads(q, cfg), heads(k, cfg), heads(v, cfg)
    T = cfg.T
    blocks = [(j0, min(j0 + block, T)) for j0 in range(0, T, block)]
    mx = np.full(qh.shape[:3] + (1,), np.iinfo(I64).min // 4, I64)
    for j0, j1 in blocks:                                   # pass 1: the maximum
        S, mask = _scores_block(qh, kh, j0, j1, cfg)
        mx = np.maximum(mx, np.where(mask, S, np.iinfo(I64).min // 4).max(axis=-1, keepdims=True))
    Ss = np.zeros_like(mx)
    for j0, j1 in blocks:                                   # pass 2: the sum of iexp(S - m)
        S, mask = _scores_block(qh, kh, j0, j1, cfg)
        Ss += np.where(mask, R.iexp(np.where(mask, S - mx, 0)), 0).sum(axis=-1, keepdims=True)
    acc = np.zeros(qh.shape[:3] + (vh.shape[-1],), I64)
    for j0, j1 in blocks:                                   # pass 3: p and the sum of p v^
        S, mask = _scores_block(qh, kh, j0, j1, cfg)
        e = np.where(mask, R.iexp(np.where(mask, S - mx, 0)), 0)
        p = qprobs(e, Ss, head_bits(cfg))
        if probs_out is not None:
            probs_out[..., j0:j1] = p
        acc += mm(p, vh[:, :, j0:j1])
    O = clampc(unheads(rshr(acc, head_bits(cfg) - 4), cfg), I32MAX)
    return (O, mx, Ss) if stats else O


def rshr_sum(parts, s):
    """rshr(sum of parts, s) exactly, the parts int64 arrays each below 2^62 in magnitude (their sum need not fit):
    sum_b (P_b >> s) + ((sum_b (P_b & (2^s - 1)) + 2^(s - 1)) >> s). One part: rshr(P, s)."""
    hi = lo = 0
    for p in parts:
        p = np.asarray(p, I64)
        hi = hi + (p >> s)
        lo = lo + (p & ((1 << s) - 1))
    return hi + ((lo + (1 << (s - 1))) >> s)


def colsum_dk(dS, qh):
    """dK^ = rshr(sum_{i} dS'_ij q_i, 12) per head: the rows i in blocks of COL_BLOCK (exact; Cfg's proof)."""
    T = dS.shape[2]
    return rshr_sum([mm(dS[:, :, i0:i0 + COL_BLOCK].transpose(0, 1, 3, 2), qh[:, :, i0:i0 + COL_BLOCK])
                     for i0 in range(0, T, COL_BLOCK)], 12)


def codes(p, cfg):
    """Normalized integer codes of each FFN branch."""
    widths = code_widths(cfg)
    c8 = np.zeros(p.shape, I64)
    ac = np.zeros((p.shape[0], len(widths)), I64)
    n = np.zeros((p.shape[0], len(widths)), I64)
    offset = 0
    for h, width in enumerate(widths):
        P = p[:, offset:offset + width]
        m = np.abs(P).max(axis=-1)
        Rq = np.where(m > 0, (I64(cfg.CQ) << 32) // np.maximum(m, 1), 0)
        c8[:, offset:offset + width] = np.sign(P) * ((np.abs(P) * Rq[:, None] + (I64(1) << 31)) >> 32)
        nn = R.isqrt((P * P).sum(axis=-1) + EPS_CODE)
        n[:, h] = nn
        ac[:, h] = (m << 32) // (cfg.CQ * nn)
        offset += width
    return c8, ac, n


# The sparse gate on the codes (the trainer's codegate=; docs/next_pretraining.md "Sparse gate on the FFN codes"): a
# vector [mode, K, pos] (RUN/codegate.npy; None or mode 0: off, today's integers). mode 1 "topk:K": per half-row of
# the projections p keep the K largest |p| (equal values in index order, as tern's topk); mode 2 "relu": keep p > 0.
# pos 0 "post": the codes as without the gate (the l2norm over the whole half), then c8 := 0 off the kept coordinates;
# pos 1 "pre": p := 0 off the kept coordinates, then the codes of the gated p (its l2norm over the kept ones).
# Backward: the gradient only through the coordinates the gate keeps, read from the tape: post: dc := 0 where c8 = 0
# (before the l2norm's backward), pre: dp := 0 where the gated p = 0 (after it). (A kept coordinate whose c8 rounds to 0
# (post) or whose p is 0 (pre) passes no gradient either: it does not reach the cube.)
# mode 3 "poly:A" (K = A8 = round(256 A), the curvature a = A8 / 256): the degree-2 polynomial g(p) = p + a p^2 / s per
# coordinate, s = n0 / sqrt(F) the half's RMS (n0 = isqrt(sum p^2 + EPS_CODE), the l2 norm the codes take): scale-free
# (g(l p) = l g(p)), so a means the same at every magnitude of p. In integers (poly_g): c = p / n0 in Q28 (as
# _l2_bwd's xh), t = a sqrt(F) c in Q20, g = clampc(p + rshr(p t, 20), P_MAX). pre: the codes of g (its own l2norm);
# post: c8 / ac of g over the raw norm n0 (codes_n0: the code is g / n0 = c + a sqrt(F) c^2, no longer a unit vector).
# Backward (poly_bwd), exact through s: post dc' = dc (1 + 2t) before the l2norm's backward at p; pre after the l2norm's
# backward at g: dp_j = dg_j (1 + 2 t_j) - t_j sum_i dg_i c_i^2 (the term of s's dependence on p). The clamp passes the
# gradient straight through.
# mode 4 "leaky" (pre only): g = p for p > 0, (1 - tau) p else, tau = U / 2^16: g = p - rshr(p U, 16) where p <= 0; the
# backward after the l2norm's: dg where g > 0, dg - rshr(dg U, 16) else. tau = 1 (U = 2^16) is relu pre bit for bit.
# The strength U (Q16, the gate vector's 4th entry; absent: 2^16): poly's curvature a U / 2^16 (kf := rshr(kf U, 16)),
# leaky's tau. U = 0 is the identity, bit for bit no gate. The ramp (the trainer's codegate_ramp=TOKENS: R steps from
# step t0) sets U per step: ramp_u. RUN/codegate.npy: [mode, K, pos] or, with a ramp, [mode, K, pos, U, R, t0] (a
# checkpoint's own codegate.npy: U its step's, what the decoders read).
GATE_MODES = {"topk": 1, "relu": 2, "poly": 3, "leaky": 4}
U_ONE = 1 << 16
GATE_POS = {"post": 0, "pre": 1}
POLY_A8 = 128           # poly with no A: a = 0.5
POLY_MAX = 2048         # |A8| <= 2048 (|a| <= 8): xh kf, p t, dg t and t mu stay below 2^62 (F < 2^14)


def parse_q8(s):
    """round(256 x) of a decimal string x ("0.5", "-1.25", "2"), ties away from 0 (the trainer's parse, in integers)."""
    m = re.fullmatch(r"([+-]?)(\d*)(?:\.(\d*))?", s)
    assert m and (m.group(2) or m.group(3)), f"poly:{s}: a decimal number"
    fr = m.group(3) or ""
    num = int(m.group(2) or "0") * 10 ** len(fr) + int(fr or "0")
    q = (num * 512 + 10 ** len(fr)) // (2 * 10 ** len(fr))
    return -q if m.group(1) == "-" else q


def parse_codegate(spec, pos=None):
    """[mode, K, pos] of the trainer's codegate=SPEC (topk:K, relu, poly[:A], leaky, off / "") and
    codegate_pos=post|pre (None: pre for poly and leaky, else post)."""
    if spec in ("", "off", "0", None):
        return [0, 0, 0]
    name, _, k = spec.partition(":")
    assert name in GATE_MODES, f"codegate={spec}: topk:K, relu, poly:A, leaky or off"
    K = int(k) if name == "topk" else (parse_q8(k) if k else POLY_A8) if name == "poly" else 0
    if pos is None:
        pos = "pre" if name in ("poly", "leaky") else "post"
    assert pos in GATE_POS, f"codegate_pos={pos}: post or pre"
    assert name != "poly" or 0 < abs(K) <= POLY_MAX, f"codegate={spec}: a nonzero, |a| <= 8"
    assert name != "leaky" or pos == "pre", "codegate=leaky: pre only"
    return [GATE_MODES[name], K, GATE_POS[pos]]


def gate_u(gate):
    """The gate's strength U (Q16): its 4th entry, 2^16 without one."""
    return int(gate[3]) if gate is not None and len(gate) > 3 else U_ONE


def ramp_u(t, R, t0):
    """The ramp's strength at step t (1-based) of R steps from step t0: 2^16 min(max(t - t0 - 1, 0), R) // R (step t0 +
    1: 0, the identity; from step t0 + 1 + R on: 2^16); R = 0: 2^16 (no ramp)."""
    if R <= 0:
        return U_ONE
    return U_ONE * min(max(t - t0 - 1, 0), R) // R


def poly_kf(F, a8, u=U_ONE):
    """a sqrt(F) in Q24 at strength u: rshr(A8 (Q8) isqrt(F << 32) (Q16) u, 16) (u = 2^16: A8 isqrt(F << 32))."""
    return I64((int(a8) * math.isqrt(int(F) << 32) * int(u) + (1 << 15)) >> 16)


def poly_t(P, kf):
    """(t (N, F) Q20 = a sqrt(F) p / n0, xh = p / n0 Q28, n0) of one half P (N, F) of the projections."""
    n0 = R.isqrt((P * P).sum(axis=-1) + EPS_CODE)
    Rn = (I64(1) << 62) // n0
    xh = rshr(P * Rn[:, None], 34)
    return rshr(xh * kf, 32), xh, n0


def poly_g(p, cfg, a8, u=U_ONE):
    """(g, n0 (N, 2)): the polynomial gate g = clampc(p + rshr(p t, 20), P_MAX) of the projections p (N, 2F)."""
    F = cfg.F
    kf = poly_kf(F, a8, u)
    g = np.zeros(p.shape, I64)
    n0 = np.zeros((p.shape[0], 2), I64)
    for h in range(2):
        P = np.asarray(p[:, h * F:(h + 1) * F], I64)
        t, _, n0[:, h] = poly_t(P, kf)
        g[:, h * F:(h + 1) * F] = clampc(P + rshr(P * t, 20), P_MAX)
    return g, n0


def codes_n0(g, n0, cfg):
    """(c8, ac, n0): the codes' levels and units of g over the norms n0 (N, 2) (codes with n := n0)."""
    F = cfg.F
    c8 = np.zeros(g.shape, I64)
    ac = np.zeros((g.shape[0], 2), I64)
    for h in range(2):
        P = g[:, h * F:(h + 1) * F]
        m = np.abs(P).max(axis=-1)
        Rq = np.where(m > 0, (I64(cfg.CQ) << 32) // np.maximum(m, 1), 0)
        c8[:, h * F:(h + 1) * F] = np.sign(P) * ((np.abs(P) * Rq[:, None] + (I64(1) << 31)) >> 32)
        ac[:, h] = (m << 32) // (cfg.CQ * n0[:, h])
    return c8, ac, np.asarray(n0, I64)


def poly_bwd(dg, p0, F, a8, full, u=U_ONE):
    """dp of dg (N, 2F) through g = poly_g(p0): dg (1 + 2t), and with full (pre) minus t sum_i dg_i c_i^2 (exact)."""
    kf = poly_kf(F, a8, u)
    dg = np.asarray(dg, I64)
    dp = np.zeros(dg.shape, I64)
    for h in range(2):
        P = np.asarray(p0[:, h * F:(h + 1) * F], I64)
        t, xh, _ = poly_t(P, kf)
        d = dg[:, h * F:(h + 1) * F]
        v = d + rshr(d * (2 * t), 20)
        if full:
            kk = np.maximum(bitlen(np.abs(d).max(axis=-1)) - 24, 0)
            S = (rshr(d, kk[:, None]) * rshr(xh * xh, 28)).sum(axis=-1)
            mu = rshr(S, 28 - kk)
            v = v - rshr(t * mu[:, None], 20)
        dp[:, h * F:(h + 1) * F] = v
    return satc(dp)


def leaky_g(p, u):
    """leaky's g = p where p > 0, p - rshr(p u, 16) else (u = 2^16: relu's p > 0 kept)."""
    p = np.asarray(p, I64)
    return np.where(p > 0, p, p - rshr(p * int(u), 16))


def leaky_bwd(dg, g, u):
    """leaky's dp: dg where g > 0, dg - rshr(dg u, 16) else."""
    dg = np.asarray(dg, I64)
    return np.where(np.asarray(g) > 0, dg, dg - rshr(dg * int(u), 16))


def gate_on(gate):
    return gate is not None and int(gate[0]) != 0


def gate_keep(p, F, gate):
    """The gate's keep mask (N, 2F) bool of the projections p (N, 2F), per half."""
    mode, K = int(gate[0]), int(gate[1])
    assert mode in (1, 2), "poly / leaky: no keep mask (poly_g, leaky_g)"
    if mode == 2:
        return p > 0
    assert mode == 1 and 1 <= K <= F, f"codegate topk:{K}: K in 1..F ({F})"
    keep = np.zeros(p.shape, bool)
    rows = np.arange(p.shape[0])[:, None]
    for h in range(2):
        a = np.abs(p[:, h * F:(h + 1) * F])
        idx = np.argsort(-a, axis=-1, kind="stable")[:, :K]
        keep[rows, h * F + idx] = True
    return keep


def gated_codes(p, cfg, gate=None):
    """(p', c8, ac, n): the codes of p (N, 2F) through the gate (None / off: p' = p, codes(p, cfg)); p' is the gated p
    (pos pre) or p (post), the projections the backward reads."""
    if not gate_on(gate):
        return (p,) + codes(p, cfg)
    if int(gate[0]) == 4:
        assert int(gate[2]) == 1, "codegate leaky: pre only"
        g = leaky_g(p, gate_u(gate))
        return (g,) + codes(g, cfg)
    if int(gate[0]) == 3:
        g, n0 = poly_g(np.asarray(p, I64), cfg, int(gate[1]), gate_u(gate))
        if int(gate[2]) == 1:
            return (g,) + codes(g, cfg)
        return (p,) + codes_n0(g, n0, cfg)
    keep = gate_keep(np.asarray(p, I64), cfg.F, gate)
    if int(gate[2]) == 1:
        p = np.where(keep, p, 0)
        return (p,) + codes(p, cfg)
    c8, ac, n = codes(p, cfg)
    return (p, np.where(keep, c8, 0), ac, n)


def pair(c8, ac, cfg):
    F = cfg.F
    xy = (c8[:, :F, None] * c8[:, None, F:]).reshape(-1, F * F)
    return xy, rshr(ac[:, 0] * ac[:, 1], 24)


def pair_diag(c8, ac, cfg):
    """The integer pair code restricted to matching x_i, y_i (FK=2)."""
    F = cfg.F
    return c8[:, :F] * c8[:, F:], rshr(ac[:, 0] * ac[:, 1], 24)


def pair_hybrid(c8, ac, cfg):
    """The 9x9 outer core and 23 separate elementwise pairs (FK=3)."""
    F, core = cfg.F, 9
    x, y = c8[:, :F], c8[:, F:]
    cross = (x[:, :core, None] * y[:, None, :core]).reshape(-1, core * core)
    diag = x[:, core:] * y[:, core:]
    return np.concatenate([cross, diag], axis=-1), rshr(ac[:, 0] * ac[:, 1], 24)


def triple_dense(c8, ac, cfg):
    """Full trilinear features from three separately normalized code branches (FK=4)."""
    F = cfg.F
    xyz = (c8[:, :F, None, None] * c8[:, None, F:2 * F, None] *
           c8[:, None, None, 2 * F:]).reshape(-1, F ** 3)
    axyz = rshr(rshr(ac[:, 0] * ac[:, 1], 24) * ac[:, 2], 32)
    return xyz, axyz


def rank_product(c8, ac, cfg):
    """Rank-F product of matching coordinates across n normalized branches (FK=6..8).

    FK=8 gives the feature an extra 3 bits of scale, offset by its smaller C
    weights, to keep the C-to-feature activation gradient inside int32.
    """
    F, branches = cfg.F, code_branches(cfg)
    values = np.ones((c8.shape[0], F), I64)
    for b in range(branches):
        values *= c8[:, b * F:(b + 1) * F]
    scale = rshr(ac[:, 0] * ac[:, 1], 24)
    for b in range(2, branches):
        scale = rshr(scale * ac[:, b], 32)
    if cfg.FK == 8:
        scale = scale << 3
    return values, scale


def outer4(c8, ac, cfg):
    """Full F^4 tensor of four normalized code branches (FK=9).

    The scale carries 8 guard bits through cube's per-row multiplier rounding.
    cube and lin_dw remove them after that multiplication.
    """
    F = cfg.F
    values = (c8[:, :F, None, None, None] * c8[:, None, F:2 * F, None, None] *
              c8[:, None, None, 2 * F:3 * F, None] *
              c8[:, None, None, None, 3 * F:]).reshape(-1, F ** 4)
    scale = rshr(ac[:, 0] * ac[:, 1], 16)
    scale = rshr(scale * ac[:, 2], 32)
    scale = rshr(scale * ac[:, 3], 32)
    return values, scale


def mixed_pair_columns(F):
    """A symmetric 506-of-529 bilinear mask for the FK=10 budget."""
    assert F == 23
    keep = np.ones(F * F, dtype=bool)
    keep[0] = False
    for i in range(1, 22, 2):
        keep[i * F + i + 1] = False
        keep[(i + 1) * F + i] = False
    return np.flatnonzero(keep)


def mixed_features(c8, ac, cfg):
    """Nearly full bilinear core and full 3^4 component from six code branches."""
    F = cfg.F
    columns = mixed_pair_columns(F)
    bi = c8[:, columns // F] * c8[:, F + columns % F]
    abi = rshr(ac[:, 0] * ac[:, 1], 24)
    q = c8[:, 2 * F:]
    quad = (q[:, :3, None, None, None] * q[:, None, 3:6, None, None] *
            q[:, None, None, 6:9, None] * q[:, None, None, None, 9:12]).reshape(-1, 3 ** 4)
    aq = rshr(ac[:, 2] * ac[:, 3], 16)
    aq = rshr(aq * ac[:, 4], 32)
    aq = rshr(aq * ac[:, 5], 32)
    return bi, abi, quad, aq


def pair_budget(c8, ac, cfg):
    """Nearly dense bilinear features with an exact FFN parameter budget (FK=5)."""
    F = cfg.F
    columns = pair_columns(cfg)
    xy = c8[:, columns // F] * c8[:, F + columns % F]
    return xy, rshr(ac[:, 0] * ac[:, 1], 24)


def pair_columns(cfg):
    """Locations of the structured pairs in the full F x F code matrix."""
    F = cfg.F
    if cfg.FK == 2:
        return np.arange(F) * (F + 1)
    if cfg.FK == 3:
        return np.array([i * F + j for i in range(9) for j in range(9)] +
                        [i * (F + 1) for i in range(9, F)])
    if cfg.FK == 5:
        keep = np.ones(F * F, dtype=bool)
        if F == 11:
            for i in (0, 5, 10):
                keep[i * F + i] = False
        elif F == 15:
            for i in range(0, 14, 2):
                keep[i * F + i] = False
                keep[i * F + i + 1] = False
                keep[(i + 1) * F + i] = False
        else:
            for i in range(0, 20, 2):
                keep[i * F + i] = False
                keep[i * F + i + 1] = False
                keep[(i + 1) * F + i] = False
        return np.flatnonzero(keep)
    raise ValueError(f"no structured pair layout for FK={cfg.FK}")


def sparse_pairs(xy, axy, thr):
    """Activation sparsity of the cube (docs/integer_hybrid.md "Sparse pairs"): pair k of row n is kept iff
    |xy[n, k]| a_xy[n] >= thr[k] (int64: |xy| <= CQ^2, a_xy <= 2^40 / CQ^2), else xy[n, k] := 0. thr (F^2) int64, one
    layer's row of the (NL, F^2) thresholds; all zeros keep every pair (the dense cube)."""
    keep = np.abs(xy) * np.asarray(axy, I64)[:, None] >= np.asarray(thr, I64)[None, :]
    return np.where(keep, xy, 0)


def load_thr(path, cfg):
    """The cube's pair thresholds (NL, F^2) int64 of a .npy file (sparse_pairs)."""
    thr = np.load(path)
    assert thr.shape == (cfg.NL, cfg.F * cfg.F), f"{path}: thresholds of shape {thr.shape}, want {(cfg.NL, cfg.F ** 2)}"
    assert np.issubdtype(thr.dtype, np.integer), f"{path}: integer thresholds expected, not {thr.dtype}"
    return thr.astype(I64)


def cube(xy, axy, C8, eC, xm, cfg, thr=None, output_shift=None):
    if thr is not None:
        xy = sparse_pairs(xy, axy, thr)
    acc = mm(xy, np.asarray(C8).T)
    a2 = rshr(axy * sqd(cfg.D0), 14)
    mult = rshr(a2[:, None] * np.asarray(eC, I64)[None, :], 34)
    y = clampc(rshr(acc * mult, output_shift if output_shift is not None else 30 if cfg.FK == 9 else 22), I32MAX)
    return clampc(np.asarray(xm, I64) + y, I32MAX)


# ------------------------------------------------------------------ the Llama block (cfg KV, FK)
#
# GQA (KV < H key / value heads): the projection qkv (N, D + 2 KV DH) is expanded to the H-head layout (N, 3D) by
# copying key / value head j to the query heads j R .. j R + R - 1 (R = H / KV: head h reads h // R), and everything
# after it (RoPE, the levels, the attention and their backward) runs on the expanded rows unchanged; the copies'
# gradients (after rope_bwd) are summed back per group, satc (gqa_reduce). Exact: the copies of a head get the same
# integers in every op, and the sum of R int32 gradients is exact in int64 before its one saturation.
#
# SwiGLU (FK = 1): gate, up = the two halves of lin(hm, Wxy) -> Q12, clamped to +-(2^20 - 1) (as q, k, v);
#     s = silu(g) = rshr(g sig[clamp(rshr(g, 4), +-4096) + 4096], 16)      [Q12]
#     h = satc(rshr(s u, 8))                                                [Q16]
#     h8, a_h = quant(h); x' = satc(xm + lin(h8, W_down) -> Q16)
# sig: a Q16 sigmoid over Q8 inputs i / 256, i in -4096..4096 (|x| <= 16; beyond, the sigmoid is 0 or 1 to 1e-7), from
# the integer iexp only (the same table on every machine): e = iexp(-|x| in Q16), den = E0 + e (E0 = iexp(0)),
# x >= 0: (E0 2^16 + den // 2) // den, else (e 2^16 + den // 2) // den. Its derivative's table dsig (Q14):
# silu'(x) = sig (1 + x (1 - sig)): rshr(sig (2^24 + i (2^16 - sig)), 26).
# Backward: dh (Q24, from dX through W_down), du = satc(rshr(dh s, 12)), dg = satc(rshr(rshr(dh u, 12) dsig, 14)).
# Bounds: g sig < 2^36, s u < 2^40, dh u < 2^51, rshr(dh u, 12) dsig < 2^53.2. W_down's lin: acc <= 127^2 F (int32 for
# F < 2^17), a = (m << 8) // 127 <= 2^32 and e < 2^29, so rshr(a e, 24) < 2^37 and acc rshr(a e, 24) < 2^63 for
# F <= 4160 (F = 1536: 2^61.6; Cfg asserts it). gate / up's dX GEMM sums 127^2 2F terms (< 2^31 for F < 2^16).

SIG_IN = 8              # the sigmoid table's input fraction bits (Q8): the index rshr(g, 12 - SIG_IN)
SIG_N = 16 << SIG_IN    # 4096: entries -4096..4096
E0 = 1073682383         # iexp(0) (Q30), as gate_mul's


@functools.lru_cache(maxsize=1)
def sig_tables():
    """(sig Q16, dsig Q14), int64 arrays of 2 SIG_N + 1 entries over the Q8 inputs -SIG_N..SIG_N."""
    i = np.arange(-SIG_N, SIG_N + 1, dtype=I64)
    e = R.iexp(-(np.abs(i) << (16 - SIG_IN)))
    den = E0 + e
    sig = np.where(i >= 0, ((E0 << 16) + den // 2) // den, ((e << 16) + den // 2) // den)
    dsig = rshr(sig * ((1 << 24) + i * ((1 << 16) - sig)), 26)
    return sig, dsig


def sig_index(g):
    return np.clip(rshr(np.asarray(g, I64), 12 - SIG_IN), -SIG_N, SIG_N) + SIG_N


def glu_fwd(p, F):
    """h (N, F) Q16 from p = [gate | up] (N, 2F) Q12: satc(rshr(silu(g) u, 8))."""
    sig, _ = sig_tables()
    g, u = np.asarray(p[:, :F], I64), np.asarray(p[:, F:], I64)
    s = rshr(g * sig[sig_index(g)], 16)
    return clampc(rshr(s * u, 8), I32MAX)


def glu_bwd(dh, p, F):
    """[dg | du] (N, 2F) Q24 from dh (N, F) Q24."""
    sig, dsig = sig_tables()
    g, u = np.asarray(p[:, :F], I64), np.asarray(p[:, F:], I64)
    dh = np.asarray(dh, I64)
    ix = sig_index(g)
    s = rshr(g * sig[ix], 16)
    du = satc(rshr(dh * s, 12))
    dg = satc(rshr(rshr(dh * u, 12) * dsig[ix], 14))
    return np.concatenate([dg, du], axis=-1)


# ------------------------------------------------------------------ online Hadamard rotations (rot; the Llama block)
#
# QuaRot / QuIP#'s randomized Hadamard rotations before the quantizers (docs/smollm_conversion.md "Stage 3"), with
# additions only: H_n is the +-1 Hadamard matrix kron(Paley-12, ..., Paley-12, Sylvester 2^k) (n = 12^a 2^k: 576 =
# 12 12 4, 1536 = 12 128, 64), s_n a +-1 sign vector (the run's rot.npy: [s_D | s_F]). A rotated row is
#     u = clamp(rshr(s (.) (H v), r)),  r = rot_shift(n) = bitlen(n) // 2   (5 at 576 and 1536, 3 at 64)
# (Q16 in, Q16 out; counted as a forward clamp): u = (sqrt(n) / 2^r) R v with R = diag(s) H / sqrt(n) orthogonal, so
# |u| <= sqrt(n) |v|_2 / 2^r, and a weight W of the unrotated model is stored as W R^T 2^r / sqrt(n) (the conversion's
# rotate_float). Sites (smol.py's rot forward): the attention and mlp norms' outputs, as y = x^ g in Q16 (norm_y: the
# row divided by its rms, so |y|_2 <= sqrt(D) max|g| 2^16 and |u| < 2^31 for every input when max|g| < 2^31 2^r /
# (D 2^16): 1820 at D = 576, no clamp possible), the attention output O before W_o and SwiGLU's h before W_down (their
# Q16 values; a clamp needs |v|_2 >= 2^(31 + r) / sqrt(n)); each u then to absmax int8 (quant). q and k after RoPE per
# head: rshr(H_64 q, 3) (no signs: B = H_64 / 8 symmetric and orthogonal, q' . k' = q . k; v's B is folded into W_v
# and W_o). The final norm is not rotated. Backward (straight through the quantizers): dv = satc(rshr(H^T (s (.)
# du), r)) (dy for the norms: inorm_bwd's gradient of x^ g). Integer sums: the order of the factors is free.

def paley12():
    """The 12 x 12 Paley Hadamard matrix (smol.py _paley12)."""
    q = 11
    res = {(i * i) % q for i in range(1, q)}
    chi = [[0 if (j - i) % q == 0 else (1 if (j - i) % q in res else -1) for j in range(q)] for i in range(q)]
    S = np.zeros((12, 12), I64)
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = np.array(chi, I64)
    return np.eye(12, dtype=I64) + S


def sylvester(m):
    S = np.ones((1, 1), I64)
    while S.shape[0] < m:
        S = np.block([[S, S], [S, -S]])
    assert S.shape[0] == m, m
    return S


def had_blocks(n):
    """H_n's kron factors, outermost first: Paley-12 while 12 divides n, then Sylvester 2^k."""
    out = []
    while n % 12 == 0:
        out.append(paley12())
        n //= 12
    assert n & (n - 1) == 0, f"Hadamard size: 12^a 2^k, not {n}"
    if n > 1:
        out.append(sylvester(n))
    return out


def hmul(v, n, transpose=False):
    """H_n v (H_n^T v) for every row of v (..., n), exact int64."""
    v = np.asarray(v, I64)
    bl = had_blocks(n)
    sh = v.shape[:-1]
    z = v.reshape(sh + tuple(b.shape[0] for b in bl))
    k = len(sh)
    for i, b in enumerate(bl):
        z = np.moveaxis(np.tensordot(z, b.T if not transpose else b, axes=([k + i], [0])), -1, k + i)
    return z.reshape(sh + (n,))


def rot_shift(n):
    return n.bit_length() // 2


def rot_in(v, sg):
    """u = clamp(rshr(s (.) H v, r)) per row (counted)."""
    sg = np.asarray(sg, I64)
    return clampc(rshr(sg * hmul(v, len(sg)), rot_shift(len(sg))), I32MAX)


def rot_bwd(du, sg):
    """dv = satc(rshr(H^T (s (.) du), r)) per row."""
    sg = np.asarray(sg, I64)
    return satc(rshr(hmul(sg * np.asarray(du, I64), len(sg), transpose=True), rot_shift(len(sg))))


def norm_y(x, g, n):
    """y = x^ g in Q16 per row: sign(x g) ((|x g| << 8) + rms) // (2 rms), rms inorm's (Q23); |x g| < 2^51."""
    _, _, rms = RT.inorm(x, g, n)
    xg = np.asarray(x, I64) * np.asarray(g, I64)
    r = np.asarray(rms, I64)[..., None]
    return np.sign(xg) * (((np.abs(xg) << 8) + r) // (2 * r))


def inorm_rot(x, g, n, sg):
    """The rotated norm output's int8 levels and unit: quant(rot_in(norm_y(x, g)))."""
    return quant(rot_in(norm_y(x, g, n), sg))


def head_shift(DH):
    k = DH.bit_length() - 1
    assert DH == 1 << k and k % 2 == 0, f"rot: the per-head rotation needs DH = 4^k, not {DH}"
    return k // 2


def rot_heads(z, nh, DH):
    """q' = clamp(rshr(H_DH q, log2(DH) / 2)) per head vector (counted)."""
    N = z.shape[0]
    y = rshr(hmul(np.asarray(z, I64).reshape(N, nh, DH), DH), head_shift(DH))
    return clampc(y.reshape(N, nh * DH), QKV_MAX)


def rot_heads_bwd(dz, nh, DH):
    N = dz.shape[0]
    return satc(rshr(hmul(np.asarray(dz, I64).reshape(N, nh, DH), DH), head_shift(DH)).reshape(N, nh * DH))


def rot_signs(n, seed):
    """A +-1 sign vector for the rotations (the conversion's; any is exact): splitmix-style integer hash bits."""
    i = np.arange(n, dtype=np.uint64) + np.uint64((seed * 0x9E3779B97F4A7C15) % (1 << 64))
    z = (i ^ (i >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.where((z & np.uint64(1)) == 1, 1, -1).astype(I64)


def gqa_expand(qkv, cfg):
    """(N, D + 2 KV DH) -> (N, 3D): k's and v's head j copied to the query heads j R .. j R + R - 1."""
    if cfg.KV == cfg.H:
        return qkv
    N, D, KVD, R_ = qkv.shape[0], cfg.D, cfg.KVD, cfg.H // cfg.KV
    k = np.repeat(qkv[:, D:D + KVD].reshape(N, cfg.KV, cfg.DH), R_, axis=1).reshape(N, D)
    v = np.repeat(qkv[:, D + KVD:].reshape(N, cfg.KV, cfg.DH), R_, axis=1).reshape(N, D)
    return np.concatenate([qkv[:, :D], k, v], axis=-1)


def gqa_reduce(dqkv, cfg):
    """(N, 3D) -> (N, D + 2 KV DH): the copies' gradients summed per key / value head, satc."""
    if cfg.KV == cfg.H:
        return dqkv
    N, D, R_ = dqkv.shape[0], cfg.D, cfg.H // cfg.KV
    dk = np.asarray(dqkv[:, D:2 * D], I64).reshape(N, cfg.KV, R_, cfg.DH).sum(axis=2).reshape(N, -1)
    dv = np.asarray(dqkv[:, 2 * D:], I64).reshape(N, cfg.KV, R_, cfg.DH).sum(axis=2).reshape(N, -1)
    return np.concatenate([np.asarray(dqkv[:, :D], I64), satc(dk), satc(dv)], axis=-1)

# ------------------------------------------------------------------ backward ops

def rows_q8(w, seed, ctr):
    """Per-row int8 SR of w (|w| < 2^62): (q8, m', k)."""
    m = np.abs(w).max(axis=-1)
    k = np.maximum(bitlen(m) - 30, 0)
    w2 = rshr(w, k[:, None])
    q, m2 = B.iqerr8(w2, seed, ctr)
    return q, m2, k


def lin_dx(dY, e, W8, seed, ctr, cube_sqd=0):
    w = np.asarray(dY, I64) * np.asarray(e, I64)[None, :]
    q, m2, k = rows_q8(w, seed, ctr)
    if cube_sqd:
        c = (m2 * cube_sqd + 127 * 32) // (127 * 64)
    else:
        c = ((m2 << 8) + 63) // 127
    acc = mm(q, W8)
    return satc(rshr(acc * c[:, None], (40 - k)[:, None]))


SAT_G = {"n": 0}


def lin_dw(dY, a, X8, A, seed, ctr, cube_sqd=0):
    """The rule's gradient (Q20 int32) of a weight from dY (N, out) Q24 and its input X8 (N, in) with units a: the
    errors u = dY a quantized to int8 with one scale per output channel (column r of u, row r of the gradient)."""
    u = np.asarray(dY, I64) * np.asarray(a, I64)[:, None]
    T, n = u.shape
    k = np.maximum(bitlen(np.abs(u).max(axis=0)) - W_BITS, 0)
    u = rshr(u, k[None, :])
    M = np.maximum(np.abs(u).max(axis=0), 1)
    v = np.abs(u) * 127
    q0 = v // M[None, :]
    rem = v - q0 * M[None, :]
    r = B.rnd32(np.arange(T * n).reshape(T, n), B.prng_key(seed, ctr))
    q = np.sign(u) * (q0 + (r * M[None, :] < (rem << 32)))
    G = mm(q.T, X8)
    Mc = rshr(M * cube_sqd, 14) if cube_sqd else M
    z = G * Mc[:, None]
    sh = k + F_GW - A - 24
    z = np.where(sh[:, None] >= 0, np.clip(z, -(1 << 50), 1 << 50) << np.maximum(sh, 0)[:, None],
                 rshr(z, np.maximum(-sh, 0)[:, None]))
    out = B.rdivs(z, 127)
    SAT_G["n"] += int(np.count_nonzero(np.abs(out) > I32MAX))
    return np.clip(out, -I32MAX, I32MAX)


def attn_bwd(q, k, v, dO, cfg):
    no_pbits(cfg)
    p = probs(q, k, cfg)
    qh, kh, vh, dh = heads(q, cfg), heads(k, cfg), heads(v, cfg), heads(dO, cfg)
    mask = attn_mask(cfg)
    dV = satc(rshr(mm(p.transpose(0, 1, 3, 2), dh), 15))
    dP = satc(np.where(mask, rshr(mm(dh, vh.transpose(0, 1, 3, 2)), 12), 0))
    rd = rshr((p * dP).sum(axis=-1, keepdims=True), 15)
    dS = rshr(p * (dP - rd), 15)
    dS = rshr(dS * isq(cfg.DH), 15)
    dQ = satc(rshr(mm(dS, kh), 12))
    dK = satc(colsum_dk(dS, qh))
    return unheads(dQ, cfg), unheads(dK, cfg), unheads(dV, cfg)


def attn_bwd_recompute(q, k, v, dO, mx, Ss, cfg, chunk=256):
    """attn_bwd with the probabilities recomputed from each row's m and Ss (the forward's attend_3pass stats; the
    trainer's attn=recompute: no T x T tensor kept between the forward and the backward), by chunks of `chunk` query
    rows (<= COL_BLOCK): rows i0..i1 against keys 0..i1, S = rshr((q . k^) isq, 23) recomputed, p = ((iexp(S - m) << 15)
    + (Ss >> 1)) // Ss (the forward's integers), dP, rd, dS' as attn_bwd; dQ of the chunk's rows complete, dK^ and dV^
    the chunks' partial column sums added exactly (rshr_sum). Equal to attn_bwd bit for bit."""
    assert 1 <= chunk <= COL_BLOCK
    no_pbits(cfg)
    qh, kh, vh, dh = heads(q, cfg), heads(k, cfg), heads(v, cfg), heads(dO, cfg)
    T = cfg.T
    dQ = np.zeros(qh.shape, I64)
    pk, pv = [], []
    for i0 in range(0, T, chunk):
        i1 = min(i0 + chunk, T)
        je = key_end(cfg, i1)
        d = mm(qh[:, :, i0:i1], kh[:, :, :je].transpose(0, 1, 3, 2))
        S = rshr(d * isq(cfg.DH), 23)
        mask = mask_block(cfg, i0, i1, 0, je)
        m, s = mx[:, :, i0:i1], Ss[:, :, i0:i1]
        e = np.where(mask, R.iexp(np.where(mask, S - m, 0)), 0)
        p = ((e << 15) + (s >> 1)) // s
        dP = satc(np.where(mask, rshr(mm(dh[:, :, i0:i1], vh[:, :, :je].transpose(0, 1, 3, 2)), 12), 0))
        rd = rshr((p * dP).sum(axis=-1, keepdims=True), 15)
        dS = rshr(rshr(p * (dP - rd), 15) * isq(cfg.DH), 15)
        dQ[:, :, i0:i1] = rshr(mm(dS, kh[:, :, :je]), 12)
        z = np.zeros(qh.shape, I64)
        z[:, :, :je] = mm(dS.transpose(0, 1, 3, 2), qh[:, :, i0:i1])
        pk.append(z)
        z = np.zeros(qh.shape, I64)
        z[:, :, :je] = mm(p.transpose(0, 1, 3, 2), dh[:, :, i0:i1])
        pv.append(z)
    dK = satc(rshr_sum(pk, 12))
    dV = satc(rshr_sum(pv, 15))
    return unheads(satc(dQ), cfg), unheads(dK, cfg), unheads(dV, cfg)


def rope_bwd(dy, cfg, table):
    pos = (cfg.pos() if hasattr(cfg, "pos") else np.arange(cfg.T))[None, :]
    if np.ndim(table) == 4:             # per-head tables (T, H, hd, 2) (rope_glob): irope_bwd's integers per head
        hd = cfg.DH // 2
        v = np.asarray(dy, I64).reshape(cfg.B, cfg.T, cfg.H, cfg.DH)
        tb = np.asarray(table, I64)[pos]                    # (1, T, H, hd, 2)
        c, s = tb[..., 0], tb[..., 1]
        d1, d2 = v[..., :hd], v[..., hd:2 * hd]
        o = np.concatenate([rshr(d1 * c + d2 * s, 14), rshr(d2 * c - d1 * s, 14)], axis=-1)
        return satc(o).reshape(cfg.N, cfg.D)
    return B.irope_bwd(np.asarray(dy).reshape(cfg.B, cfg.T, cfg.D), pos, cfg.H, table).reshape(cfg.N, cfg.D)


def mixed_codes_bwd(dbi, dquad, c8, ac, p, n, cfg):
    """Code gradients of the bilinear core plus full four-way component (FK=10)."""
    F = cfg.F
    d3 = np.zeros((dbi.shape[0], F * F), I64)
    d3[:, mixed_pair_columns(F)] = dbi
    d3 = d3.reshape(-1, F, F)
    x, y = c8[:, :F], c8[:, F:2 * F]
    sx = (d3 * y[:, None, :]).sum(axis=-1)
    sy = (d3 * x[:, :, None]).sum(axis=-2)
    dc = [satc(rshr(rshr(sx, 8) * ac[:, 1:2], 24)),
          satc(rshr(rshr(sy, 8) * ac[:, 0:1], 24))]

    q = c8[:, 2 * F:]
    d5 = np.asarray(dquad, I64).reshape(-1, 3, 3, 3, 3)
    for b in range(4):
        product = d5
        other_scale = None
        for j in range(4):
            if j == b:
                continue
            shape = [c8.shape[0], 1, 1, 1, 1]
            shape[j + 1] = 3
            product = product * q[:, j * 3:(j + 1) * 3].reshape(shape)
            other_scale = ac[:, j + 2] if other_scale is None else rshr(other_scale * ac[:, j + 2], 32)
        axes = tuple(j + 1 for j in range(4) if j != b)
        summed = product.sum(axis=axes)
        dc.append(satc(rshr(rshr(summed, 8) * other_scale[:, None], 24)))
    return _l2_bwd(np.concatenate(dc, axis=-1), p, n, F, widths=code_widths(cfg))


def codes_bwd(dXY, c8, ac, p, n, cfg, gate=None, p0=None):
    """dp (N, 2F) Q24 from dXY; with a gate (gated_codes) only through its kept coordinates: post dc := 0 where c8 =
    0, pre dp := 0 where p (the gated p) = 0. poly (mode 3): post dc through the polynomial at p (the raw p), pre
    through it at p0 (the raw p before the gate; p is g) after the l2norm's backward (poly_bwd)."""
    F = cfg.F
    if cfg.FK == 9:
        assert not gate_on(gate), "experimental 4-way outer FFN does not support code gates"
        d5 = np.asarray(dXY, I64).reshape(-1, F, F, F, F)
        dc = []
        for b in range(4):
            product = d5
            other_scale = None
            for j in range(4):
                if j == b:
                    continue
                shape = [c8.shape[0], 1, 1, 1, 1]
                shape[j + 1] = F
                product = product * c8[:, j * F:(j + 1) * F].reshape(shape)
                other_scale = ac[:, j] if other_scale is None else rshr(other_scale * ac[:, j], 32)
            axes = tuple(j + 1 for j in range(4) if j != b)
            summed = product.sum(axis=axes)
            dc.append(satc(rshr(rshr(summed, 8) * other_scale[:, None], 24)))
        return _l2_bwd(np.concatenate(dc, axis=-1), p, n, F)
    if cfg.FK in (6, 7, 8):
        assert not gate_on(gate), "experimental rank-product FFN does not support code gates"
        branches = code_branches(cfg)
        dc = []
        for b in range(branches):
            product = np.asarray(dXY, I64).copy()
            other_scale = None
            for j in range(branches):
                if j == b:
                    continue
                product *= c8[:, j * F:(j + 1) * F]
                other_scale = ac[:, j] if other_scale is None else rshr(other_scale * ac[:, j], 32)
            if cfg.FK == 8:
                other_scale = other_scale << 3
            dc.append(satc(rshr(rshr(product, 8) * other_scale[:, None], 24)))
        return _l2_bwd(np.concatenate(dc, axis=-1), p, n, F)
    if cfg.FK == 4:
        assert not gate_on(gate), "experimental trilinear FFN does not support code gates"
        x, y, z = c8[:, :F], c8[:, F:2 * F], c8[:, 2 * F:]
        d4 = np.asarray(dXY, I64).reshape(-1, F, F, F)
        xy = rshr(ac[:, 0] * ac[:, 1], 32)
        xz = rshr(ac[:, 0] * ac[:, 2], 32)
        yz = rshr(ac[:, 1] * ac[:, 2], 32)
        sx = (d4 * y[:, None, :, None] * z[:, None, None, :]).sum(axis=(2, 3))
        sy = (d4 * x[:, :, None, None] * z[:, None, None, :]).sum(axis=(1, 3))
        sz = (d4 * x[:, :, None, None] * y[:, None, :, None]).sum(axis=(1, 2))
        dc = np.concatenate([
            satc(rshr(rshr(sx, 8) * yz[:, None], 24)),
            satc(rshr(rshr(sy, 8) * xz[:, None], 24)),
            satc(rshr(rshr(sz, 8) * xy[:, None], 24)),
        ], axis=-1)
        return _l2_bwd(dc, p, n, F)
    d3 = np.asarray(dXY, I64).reshape(-1, F, F)
    cx, cy = c8[:, :F], c8[:, F:]
    sx = (d3 * cy[:, None, :]).sum(axis=-1)
    sy = (d3 * cx[:, :, None]).sum(axis=-2)
    dc = np.concatenate([satc(rshr(rshr(sx, 8) * ac[:, 1:2], 24)), satc(rshr(rshr(sy, 8) * ac[:, 0:1], 24))], axis=-1)
    poly = gate_on(gate) and int(gate[0]) == 3
    if gate_on(gate) and int(gate[0]) == 4:
        return leaky_bwd(_l2_bwd(dc, p, n, F), p, gate_u(gate))
    if poly and int(gate[2]) == 0:
        dc = poly_bwd(dc, p, F, int(gate[1]), False, gate_u(gate))
    elif gate_on(gate) and int(gate[2]) == 0:
        dc = np.where(np.asarray(c8) != 0, dc, 0)
    dp = _l2_bwd(dc, p, n, F)
    if poly and int(gate[2]) == 1:
        assert p0 is not None, "codegate poly pre: codes_bwd needs p0 (the projections before the gate)"
        dp = poly_bwd(dp, p0, F, int(gate[1]), True, gate_u(gate))
    elif gate_on(gate) and int(gate[2]) == 1:
        dp = np.where(np.asarray(p) != 0, dp, 0)
    return dp


def _l2_bwd(dc, p, n, F, widths=None):
    dp = np.zeros(dc.shape, I64)
    offset = 0
    for h, width in enumerate(widths if widths is not None else [F] * n.shape[1]):
        P = p[:, offset:offset + width]
        g = dc[:, offset:offset + width]
        Rn = (I64(1) << 62) // n[:, h]
        xh = rshr(P * Rn[:, None], 34)
        kk = np.maximum(bitlen(np.abs(g).max(axis=-1)) - 24, 0)
        s = (xh * rshr(g, kk[:, None])).sum(axis=-1)
        mu = rshr(s, 28 - kk)
        u = g - rshr(xh * mu[:, None], 28)
        t2 = np.maximum(bitlen(np.abs(u).max(axis=-1)) + bitlen(Rn) - 62, 0)
        dp[:, offset:offset + width] = satc(rshr(u * (Rn >> t2)[:, None], (46 - t2)[:, None]))
        offset += width
    return dp


# ------------------------------------------------------------------ the loss with a mask (SFT)

IGNORE = -1     # a target that does not count (masked): loss 0, dlogits 0


def masked_targets(tgt, mask):
    """The targets with the masked ones (mask 0) replaced by IGNORE."""
    return np.where(np.asarray(mask) != 0, np.asarray(tgt, I64), IGNORE).astype(I64)


def masked_loss(logits, tgt):
    """intref_train.loss at the targets >= 0; a negative target (IGNORE) has loss 0 and a zero dlogits row (so it
    adds nothing to any gradient). All targets >= 0: exactly intref_train.loss."""
    t = np.asarray(tgt, I64)
    keep = t >= 0
    lv, _, _, dl = RT.loss(logits, np.where(keep, t, 0))
    if keep.all():
        return lv, dl
    return np.where(keep, lv, 0), np.where(keep[:, None], dl, 0)


# ------------------------------------------------------------------ distillation (teacher=)

def kl_loss(logits, tlogits, tgt):
    """KL(teacher || student) of the next-token distributions, per token (docs/integer_hybrid.md "Trit E and
    distillation"): from the student's logits ls and the teacher's lt (Q16), m = max, S = sum iexp(l - m) (Q30),
    p = ((iexp(l - m) << 24) + S / 2) // S (Q24, as intref_train.loss), log p = (l - m) - iln(S) (Q16);
    loss = rshr(sum_v rshr(pt_v (log pt_v - log ps_v), 16), 8) (Q16), dlogits = ps - pt (Q24). A target < 0 (masked):
    loss 0, dlogits 0 (the targets are used for the mask only)."""
    ls, lt = np.asarray(logits, I64), np.asarray(tlogits, I64)

    def soft(lg):
        m = lg.max(axis=-1, keepdims=True)
        e = R.iexp(lg - m)
        S = e.sum(axis=-1, keepdims=True)
        return ((e << RT.F_PL) + (S >> 1)) // S, (lg - m) - RT.iln(S[..., 0])[..., None]

    ps, lps = soft(ls)
    pt, lpt = soft(lt)
    lv = rshr(rshr(pt * (lpt - lps), 16).sum(axis=-1), 8)
    dl = ps - pt
    keep = np.asarray(tgt, I64) >= 0
    return np.where(keep, lv, 0), np.where(keep[:, None], dl, 0)


def teacher_topk(tlogits, k):
    """The teacher's part of kl_topk_loss, per position (all a cache would need to keep): the k largest logits'
    indices (ties: the lower index first; ascending index order), their a = l - m (Q16, <= 0) and S = sum_v iexp(l - m)
    (Q30) over the whole vocabulary."""
    lt = np.asarray(tlogits, I64)
    m = lt.max(axis=-1, keepdims=True)
    S = R.iexp(lt - m).sum(axis=-1)
    cols = np.broadcast_to(np.arange(lt.shape[-1], dtype=I64), lt.shape)
    idx = np.sort(np.lexsort((cols, ~lt), axis=-1)[..., :k], axis=-1)
    return idx, np.take_along_axis(lt, idx, -1) - m, S


def kl_topk_loss(logits, tlogits, tgt, k):
    """KL(teacher || student) on the teacher's top k tokens and one tail bucket (teacher_topk=K; docs/integer_hybrid.md
    "Trit E and distillation"). The teacher's k largest logits (set T: teacher_topk) with pt = ((iexp(a) << 24) + S/2)
    // S and log pt = a - iln(S) as in kl_loss; its tail Pr = max(2^24 - sum_T pt, 0), log Pr = iln(Pr << 6). The
    student's ps, log ps over the whole vocabulary as in kl_loss, its tail Qr = sum_{v not in T} ps_v, log Qr =
    iln(max(Qr, 1) << 6). loss = rshr(sum_T rshr(pt (log pt - log ps), 16) + rshr(Pr (log Pr - log Qr), 16), 8) (the
    tail term 0 when Pr = 0) (Q16): the KL of the two distributions coarsened to T and the tail. Its gradient:
    dlogits_v = ps_v - pt_v on T, ps_v - (Pr ps_v + Q/2) // Q off T (Q = max(Qr, 1)) (the tail's mass spread as the
    student's). A target < 0: loss 0, dlogits 0."""
    ls = np.asarray(logits, I64)
    idx, a, St = teacher_topk(tlogits, k)
    ms = ls.max(axis=-1, keepdims=True)
    e = R.iexp(ls - ms)
    Ss = e.sum(axis=-1, keepdims=True)
    ps = ((e << RT.F_PL) + (Ss >> 1)) // Ss
    lps = (ls - ms) - RT.iln(Ss[..., 0])[..., None]
    pt = ((R.iexp(a) << RT.F_PL) + (St[:, None] >> 1)) // St[:, None]
    lpt = a - RT.iln(St)[:, None]
    psT = np.take_along_axis(ps, idx, -1)
    lpsT = np.take_along_axis(lps, idx, -1)
    Pr = np.maximum((1 << RT.F_PL) - pt.sum(-1), 0)
    Qr = ps.sum(-1) - psT.sum(-1)
    Qr1 = np.maximum(Qr, 1)
    lPr = RT.iln(np.maximum(Pr, 1) << 6)
    lQr = RT.iln(Qr1 << 6)
    tail = np.where(Pr > 0, rshr(Pr * (lPr - lQr), 16), 0)
    lv = rshr(rshr(pt * (lpt - lpsT), 16).sum(-1) + tail, 8)
    dl = ps - (Pr[:, None] * ps + (Qr1[:, None] >> 1)) // Qr1[:, None]
    np.put_along_axis(dl, idx, psT - pt, -1)
    keep = np.asarray(tgt, I64) >= 0
    return np.where(keep, lv, 0), np.where(keep[:, None], dl, 0)


# ------------------------------------------------------------------ trit E (etrit=)

def ternarize_rows(P, e):
    """A matrix (int16 master P, Q32 row scales e) as trits with per-row scales, integers only: on the int8 copy W8 =
    rshr(P, 8) of each row, keep t = sign(W8) where 10 cols |W8| > 7 sum |W8| (|w| > 0.7 mean |w|, the absmean rule),
    and the least-squares scale e' = (e A + cnt / 2) // cnt (A = sum of the kept |W8|, cnt their number; a row with
    none keeps e). Returns (t << 8 (the int16 master: rshr(P, 8) = t), e'). e' must be in 1 .. 2^29 - 1 (E_MAX: the
    row scales' bound); ternarize_rows_unchecked returns it without the check."""
    T, e2 = ternarize_rows_unchecked(P, e)
    assert (e2 < E_MAX).all() and (e2 > 0).all(), "ternarize_rows: a row scale outside 1 .. 2^29"
    return T, e2


def ternarize_rows_k(P, e):
    """ternarize_rows with a power of two per row (ttrit's trit_rows form): a row whose scale e' reaches E_MAX keeps
    W8 = t 2^k and e' = rshr(e', k) with the smallest k (<= 6) that brings it below E_MAX."""
    T, e2 = ternarize_rows_unchecked(P, e)
    k = np.zeros(len(e2), I64)
    while ((e2 >> k) >= E_MAX).any():
        k = np.where((e2 >> k) >= E_MAX, k + 1, k)
    assert (k <= 6).all() and (e2 > 0).all(), "ternarize_rows_k: a row scale past 2^35"
    return (T >> 8 << k[:, None]) << 8, rshr(e2, k)


def ternarize_rows_unchecked(P, e):
    W = w8(np.asarray(P, I64))
    e = np.asarray(e, I64)
    S = np.abs(W).sum(axis=1, keepdims=True)
    keep = 10 * W.shape[1] * np.abs(W) > 7 * S
    t = np.sign(W) * keep
    cnt = keep.sum(axis=1)
    A = (np.abs(W) * keep).sum(axis=1)
    e2 = np.where(cnt > 0, (e * A + cnt // 2) // np.maximum(cnt, 1), e)
    return t << 8, e2


def is_trit_master(P):
    P = np.asarray(P, I64)
    return bool(np.isin(P, (-256, 0, 256)).all())


def trit_rows(P):
    """A ternary matrix with a power of two per row (ttrit): the master's int8 copy W8 = t 2^k_r (t in -1..1, k_r in
    0..6: a row whose trit scale passes E_MAX keeps e / 2^k_r, e.g. a converted SmolLM2's q / k / gate / up rows):
    (t, k), or None when P is not of that form. An all-zero row has k = 0."""
    W = w8(np.asarray(P, I64))
    if (np.asarray(P, I64) != W << 8).any():
        return None
    m = np.abs(W).max(axis=1)
    k = np.where(m > 0, np.maximum(np.frexp(np.maximum(m, 1).astype(np.float64))[1] - 1, 0), 0).astype(I64)
    t = W >> k[:, None]
    if not ((t << k[:, None]) == W).all() or np.abs(t).max(initial=0) > 1 or (k > 6).any():
        return None
    return t, k


# ------------------------------------------------------------------ mixed training: AR and masked diffusion steps

MASK_ID = 7             # the MASK input token: <|reserved_0|> of the data/mix tokenizer (phase0/mix_data.py SPECIALS)
DIFF_STREAM = 3         # the masking draws: seed + 3 2^32, ctr = the step (evaluate_diff: 2^31 + its batch)
DIFF_CAP = 8            # a window's weight T / k is capped at 8 (uncapped, windows of 1-2 masked tokens saturate)


def _ranks(r, G, n):
    """Each position's rank within its group of n (G groups) by (r, position): the inverse of np.lexsort's order."""
    r = r.reshape(G, n)
    return np.stack([np.argsort(np.lexsort((np.arange(n), r[g]))) for g in range(G)])


def diffusion_batch(tok, cfg, seed, ctr, mask_id=MASK_ID, cap=DIFF_CAP):
    """A full-window diffusion step's inputs from B clean windows tok (N), integers only. Draws r_i = rnd32(i, key),
    key = prng_key(seed + DIFF_STREAM 2^32, ctr). Window b masks k_b = max(1, ((b 2^32 + r_0) T + B 2^32 - 1) //
    (B 2^32)) of its T positions (k stratified over the batch: one u = r_0 / 2^32 for all), the k_b positions j of
    smallest (r_{1 + bT + j}, j). Returns tok' (tok with mask_id there), tgt' (tok there, IGNORE elsewhere), the rows'
    Q16 weights w (N) = min((T 2^16 + k // 2) // k, cap 2^16) of their window's k (the any-order bound weights each
    window's masked loss by T / k; the dlogits are scaled by rshr(dl w, 16)) and the rows' k (N)."""
    B_, T = cfg.B, cfg.T
    tok = np.asarray(tok, I64).reshape(B_, T)
    assert 0 <= mask_id < cfg.V
    key = B.prng_key(seed + (DIFF_STREAM << 32), ctr)
    r = B.rnd32(np.arange(1 + B_ * T), key)
    k = np.maximum(1, ((np.arange(B_, dtype=I64) << 32) + r[0]) * T + (B_ << 32) - 1) // (B_ << 32)
    k = np.minimum(k, T)
    m = _ranks(r[1:], B_, T) < k[:, None]
    wq = np.minimum(((T << 16) + k // 2) // k, cap << 16)
    return (np.where(m, mask_id, tok).reshape(-1), np.where(m, tok, IGNORE).reshape(-1),
            np.repeat(wq, T).astype(I64), np.repeat(k, T).astype(I64))


def diff_eligible(mask=None, rows=None, n=None):
    """The positions a diffusion step may mask (1) or must keep clean (0), per token of the clean windows: mask[j] != 0
    (a trained target of a data dir with loss masks; all of them without) and rows[j] < 0 (not an image placeholder:
    the diffusion steps run without image rows). None when every position is eligible (no mask, no rows)."""
    if mask is None and rows is None:
        return None
    e = np.ones(n if mask is None else len(mask), I64)
    if mask is not None:
        e &= (np.asarray(mask) != 0).astype(I64)
    if rows is not None:
        e &= (np.asarray(rows) < 0).astype(I64)
    return e


def bd3_batch(tok, dcfg, seed, ctr, mask_id=MASK_ID, cap=DIFF_CAP, elig=None, with_n=False):
    """A block-diffusion step's inputs (BD3-LM's doubled window, dcfg.mask "bd3", L = dcfg.L, b = dcfg.block) from B
    clean windows tok (B L). Draws as diffusion_batch (r_i = rnd32(i, key)): block g (B L / b of them, in order) of
    n_g eligible positions (elig: 0/1 per position of tok, diff_eligible; None: all, n_g = b) masks k_g = 1 + ((r_g
    n_g) >> 32) of them, the k_g eligible of smallest (r_{G + gb + j}, j) (G = B L / b; a block with n_g = 0 masks
    none). Window b's rows: its L clean tokens (targets IGNORE: the clean copy is context), then the noisy copy (mask_id
    at the masked positions, targets the clean token there, IGNORE elsewhere: the ineligible positions stay clean,
    context). Returns tok', tgt', the rows' Q16 weights min((n_g 2^16 + k // 2) // k, cap 2^16) of their block (the
    clean rows 2^16) and the rows' k (clean rows 1); with_n also the rows' n_g (clean rows 0)."""
    B_, L, b = dcfg.B, dcfg.L, dcfg.block
    tok = np.asarray(tok, I64).reshape(B_, L)
    assert 0 <= mask_id < dcfg.V
    G = B_ * L // b
    key = B.prng_key(seed + (DIFF_STREAM << 32), ctr)
    r = B.rnd32(np.arange(G + B_ * L), key)
    e = np.ones(B_ * L, I64) if elig is None else np.asarray(elig, I64).reshape(-1)
    assert len(e) == B_ * L and np.isin(e, (0, 1)).all()
    n = e.reshape(G, b).sum(axis=1)
    k = 1 + ((r[:G] * n) >> 32)
    rr = np.where(e == 1, r[G:], 1 << 32)                 # (the ineligible rank after every eligible position)
    m = ((_ranks(rr, G, b) < k[:, None]) & (e.reshape(G, b) == 1)).reshape(B_, L)
    kr = np.repeat(k, b).reshape(B_, L)
    nr = np.repeat(n, b).reshape(B_, L)
    noisy = np.where(m, mask_id, tok)
    tgt = np.where(m, tok, IGNORE)
    w = np.minimum(((nr << 16) + kr // 2) // kr, cap << 16)
    one = np.ones((B_, L), I64)
    cat = lambda a, c: np.concatenate([a, c], axis=1).reshape(-1).astype(I64)  # noqa: E731
    out = cat(tok, noisy), cat(np.full((B_, L), IGNORE), tgt), cat(one << 16, w), cat(one, kr)
    return out + (cat(0 * one, nr),) if with_n else out


ETRIT_GAMMA = 33        # gamma = 5e-4 in Q16 (phase0/optim.LatentFree(gamma=5e-4, tau=0.05, acc_frac=5))
ETRIT_ETA = 1311        # the pressure gain gamma T / tau = 5e-4 2 / 0.05 = 0.02 in Q16
ETRIT_FRAC = 5


# ------------------------------------------------------------------ the trainer

def clip_of(S2, N):
    """(gmul, S2): the clipping factor (Q16) of a sum of squares S2 (Q8 units) over N rows."""
    nt = N << CLIP_F
    if S2 <= nt * nt:
        return 1 << 16, S2
    return (nt << 16) // math.isqrt(S2), S2


def latent_inject(x, ledger, layer, tape):
    """Opt-in per-position residual steering; zero subgradient at clamp boundaries.

    Earlier positions must contain their own committed steering, not the current
    actor's z broadcast over history. The ledger is an explicit constant for
    this forward; its current-row gradient is captured by backward.
    """
    if ledger is None or layer not in ledger:
        return x
    shift = np.asarray(ledger[layer], I64)
    if shift.shape != x.shape:
        raise ValueError(f"latent ledger shape {shift.shape}, want {x.shape}")
    raw = np.asarray(x, I64) + shift
    tape["latent_mask"] = (raw > -I32MAX) & (raw < I32MAX)
    return clampc(raw, I32MAX)


class Trainer:
    """Integer parameters and rule states, data, one step at a time (the spec of examples/hybrid_int_train.tern)."""

    def __init__(self, cfg, par, seed=0, steps=1, warmup=1, lr=LR, clip=1, rule="srm", freeze=False, gain_wd=0,
                 attn="stored", attn_chunk=256, yarn=0, yarn_t0=0, etrit=0, eeta=ETRIT_ETA, egamma=ETRIT_GAMMA,
                 efrac=ETRIT_FRAC, escale=0, teacher=None, teacher_topk=0, mixed=0, mask_id=MASK_ID, dcap=DIFF_CAP,
                 dmode="full", dblock=16, dlen=0, dbatch=0, qlevels=0, groups=None, teacher_flat=False,
                 elazy=0, lr_mult=None, window=None, ropeint=1, pbits=PBITS, rope_glob=ROPE_GLOB_DEFAULT,
                 codegate=None, lora=0, lora_sites=SITES, lora_par=None, codegate_ramp=None, rot=None, ttrit=0,
                 teta=ETRIT_ETA, tgamma=ETRIT_GAMMA, tfrac=ETRIT_FRAC, tscale=0, dattn=0, dmix="softmax"):
        """gain_wd=1: weight decay on the RMSNorm gains as on the matrices (the rule before the gains were exempted;
        the trainer's gain_wd=1). attn="recompute": the forward keeps each attention row's m and Ss instead of its
        probabilities and the backward recomputes them by chunks of attn_chunk query rows (attn_bwd_recompute; the
        same integers as "stored", the trainer's attn=recompute). yarn = L > 0: YaRN's RoPE tables for the target
        length L of a model trained on yarn_t0 positions (rope_tables; the decoder's rope=yarn yarn=L for that model):
        q's table (with the attention temperature) for q in the forward and dq in the backward, k's for k and dk.
        etrit=1: E stays ternary (its master t << 8, |t| <= 1, row scales e): E is stepped by the trit update
        (intref_update.apply_update, accumulators at efrac fractional bits) on its clipped gradient (rshr(G gmul, 16))
        with eta = eeta lr // self.lr and gamma = egamma lr // self.lr (Q16: the lr schedule's factor), instead of srm;
        its srm state stays untouched; escale > 0 (Q24) also steps the row scales by sign: e -= sign(sum_c G t)
        rshr(e es, 24), es = escale lr // self.lr (0: frozen). teacher: the parameters of a teacher (the same Cfg):
        the step's loss is KL(teacher || student) (kl_loss) on the teacher's logits of the same windows;
        teacher_topk = K > 0: on its top K tokens and a tail bucket (kl_topk_loss). mixed = M > 0: every step t with t % M
        == 0 is a masked-diffusion step (M = 1: all of them, M = 2: every other one), the others AR steps of the same
        weights: the window's tokens masked by diffusion_batch (mask_id, the weight cap dcap), bidirectional attention,
        the loss on the masked positions with each window's dlogits scaled by its weight, and no teacher (the KL is
        the AR steps' loss only). dmode = "full": the diffusion step masks the step's own windows (diffusion_batch,
        full attention); "bd3": block diffusion (bd3_batch) on dbatch windows of dlen tokens doubled to 2 dlen rows
        (clean + noisy copies, the "bd3" mask, blocks of dblock; RoPE at each copy's clean position, so dlen <= T): the
        step's tok are then those dbatch dlen clean tokens (the AR steps keep the cfg's B windows of T). qlevels = L
        > 0: queries quantized per head vector after RoPE as K is with KVQ = L (q_quant; 4: two trits), trained
        straight through (the trainer's qlevels=L; docs/integer_hybrid.md "Trit queries").
        groups: the token -> group map (V,) of a two-level head (cfg.NG > 0; tern/intref_head2.py): the loss is the
        two-level loss (loss2 on the target groups' logits: gathered_logits, loss2g), the group scorer "grp" trains as
        a matrix. A diffusion step (mixed) scores its masked positions the same way, -log p(group) - log p(token |
        group), and weights both levels' dlogits by the row's weight. With a teacher the AR steps' loss is
        intref_head2.kl2_loss (with teacher_topk: kl2_topk_loss on the teacher's top K, teacher_topk2 for a two-level
        teacher), KL to the teacher's distribution over all tokens through the student's full two-level
        product: the dense head (every logit; the diffusion steps' loss2 too); teacher_flat: the teacher is the flat
        model of the same shape (cfg NG 0; e.g. the model the two-level student was made from), else a two-level model
        with the same map. elazy=1 (a two-level head training on the gathered logits; the trainer's elazy=1): the lazy
        rule on E, a semantic change: a row of E the step does not touch (neither an input token's nor in a target
        group of a kept row) is not stepped at all (intref_params.update lazy=: no momentum step, no weight decay; its
        normalizer still folds). lr_mult: per-tensor lr multipliers (Q16, lr_mults; None: all 2^16): tensor n's lr
        of a step is lr m_n >> 16, its weight decay that // 10 (trit E: its eta, gamma, escale follow lr_E). window:
        local / global attention, the window vector [S, W(l, h)...] (window_layout; RUN/window.npy; None or all W = 0:
        every head global, the default): every layer's attention, forward and backward, stored and recomputed, the AR
        and the diffusion steps (the window on top of their mask) and the teacher's forward. ropeint = 1 (default): the
        integer RoPE tables (rope_tables); 0: libm's (a run's ropeint.npy = [0]). pbits = N > 15: the forward's global heads' probabilities in
        QN (attend; inference only: the backward asserts N = 15). rope_glob = (mode, theta): the global heads' RoPE
        (glob_tables; (0, 10000), the default: the run's tables on every head), every layer's q / k and their
        backward (ltab). codegate: the sparse gate
        on the codes [mode, K, pos(, U)] (gated_codes, codes_bwd; RUN/codegate.npy; None or mode 0: off; codegate_ramp
        (R, t0): U = ramp_u(t, R, t0) at step t, poly / leaky), every forward and
        backward of the step (the teacher's forward too).
        lora = r > 0: low-rank adapters of rank r on lora_sites of every layer (docs/lora.md; lora_names, lora_init or
        lora_par: the adapters' integers, e.g. a checkpoint's): a site's output gets B quant(A x) (x its input: the
        norm output for qkv and xy, the attention output for o, the pair code for C, lin_pair; added as lin's
        residual: satc(out + clamp(B z)), for qkv and xy to W's output clamped only to 2^31 - 1, then clamped to the
        site's bound), A (r, in) and B (out, r) int16 masters with row scales as every matrix; only the adapters train (the base's matrices and gains stay
        as they are, as freeze; the clipping norm is the adapters'); lr_mult["lora"] scales every adapter's lr (an
        adapter's own name wins)."""
        assert dmix in ("softmax", "uniform")
        self.dattn, self.dmix = dattn, dmix         # depth attention: stride s (0: off), the mixing rule (depth_mix)
        self.win = window_split(window, cfg.NL, cfg.H)
        # rot = (s_D, s_F): the online Hadamard rotations (inorm_rot, rot_in, rot_heads; the run's rot.npy), a Llama
        # block only (SwiGLU: s_F rotates h before W_down)
        self.rot = None
        if rot is not None:
            assert getattr(cfg, "FK", 0) and len(rot[0]) == cfg.D and len(rot[1]) == cfg.F, "rot: (s_D, s_F) of SwiGLU"
            self.rot = (np.asarray(rot[0], I64), np.asarray(rot[1], I64))
        self.cfg, self.seed, self.steps, self.warmup, self.lr, self.clip = cfg, seed, steps, warmup, lr, clip
        self.rule, self.gain_wd = rule, gain_wd
        # freeze: the LM's parameters stay as they are (no gradients of its matrices, no update of any of its
        # tensors; the gains' gradients are still computed, as the trainer's norm backward does): only the image
        # projector trains (docs/vlm.md stage 1); the clipping norm is the projector's
        assert not freeze or cfg.DI, "freeze: only the projector trains, so the model needs one (cfg DI > 0)"
        self.freeze = freeze
        assert attn in ("stored", "recompute")
        self.attn, self.attn_chunk = attn, attn_chunk
        self.yarn, self.yarn_t0, self.ropeint = yarn, yarn_t0, ropeint
        self.pbits = pbits
        if pbits != PBITS:
            self.cfg = cfg = with_pbits(cfg, pbits)
        if yarn > 0:
            assert yarn_t0 > 0, "yarn: give the trained length yarn_t0"
            self.table, self.tableq = rope_tables(cfg.T, cfg.DH, yarn_t0, yarn, ropeint)
        else:
            self.table = rope_table(cfg.T, cfg.DH, ropeint)
            self.tableq = self.table
        self.rope_glob = rope_glob = tuple(rope_glob)
        self.gtab = glob_tables(cfg.T, cfg.DH, yarn_t0, yarn, ropeint, rope_glob)
        self.st = {}
        # per-head output gates: cfg.GATE, or the gate matrices in par (a Cfg rebuilt without GATE for a gated
        # checkpoint still runs its gates)
        self.gate = int(bool(getattr(cfg, "GATE", 0)) or "0.g" in par)
        for n, rows, cols in self.mat_list():
            assert par[n].shape == (rows, cols)
            self.st[n] = PR.ParamState(par[n], self.rseed(n), rule, e=par[n + ".e"], qmax=QMAX16, ebits=40)
        for n in gain_names(cfg):
            self.st[n] = PR.ParamState(par[n].reshape(1, -1), self.rseed(n), rule, f=16)
        assert not (lora and freeze), "lora: the base is frozen already (freeze trains the projector)"
        self.lora, self.lora_sites = lora, tuple(s for s in SITES if s in lora_sites)
        self.lnames = lora_names(cfg, lora, self.lora_sites)
        if lora:
            assert 1 <= lora <= 256 and self.lora_sites, "lora: rank 1..256 on at least one site"
            lp = lora_par if lora_par is not None else lora_init(cfg, lora, self.lora_sites, seed)
            for n, rows, cols in self.lnames:
                assert lp[n].shape == (rows, cols), f"{n}: shape {lp[n].shape}, want {(rows, cols)}"
                self.st[n] = PR.ParamState(lp[n], self.rseed(n), rule, e=lp[n + ".e"], qmax=QMAX16, ebits=40)
        self.etrit, self.eeta, self.egamma, self.escale = etrit, eeta, egamma, escale
        # ttrit=1: every matrix but E ternary (its master t << 8, row scales e), stepped by the trit update as E is by
        # etrit (trit_step: per tensor normalizer, int8 accumulators at tfrac fractional bits, eta = teta lr // self.lr,
        # gamma = tgamma lr // self.lr; tscale > 0 (Q24) also steps the row scales by sign) instead of srm; the
        # gains keep srm. (docs/smollm_conversion.md "Stage 3": ternary matrices.)
        self.ttrit, self.teta, self.tgamma, self.tscale = ttrit, teta, tgamma, tscale
        self.tts, self.tk = {}, {}
        if ttrit:
            for n, rows, cols in self.mat_list():
                if n == "E":
                    continue
                tk = trit_rows(par[n])
                assert tk is not None, f"ttrit: {n} is not ternary (its master t 2^k << 8, trit_rows)"
                self.tts[n] = TU.TrainState(rows, cols, self.rseed(n), frac=tfrac)
                self.tk[n] = tk[1]
        self.tst = None
        if etrit:
            assert is_trit_master(par["E"]), "etrit: E is not ternary (ternarize_rows, scripts/trit_e_ckpt.py)"
            self.tst = TU.TrainState(cfg.V, cfg.D, self.rseed("E"), frac=efrac)
        self.teacher = None
        if teacher is not None:
            tc, tg = cfg, groups
            if teacher_flat:
                assert getattr(cfg, "NG", 0), "teacher_flat: a two-level student"
                tc, tg = Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, cfg.B, cfg.T, cfg.CQ, cfg.DI, cfg.D0), None
            if self.gate and "0.g" not in teacher:     # an ungated teacher of a gated student: zero gates are it
                teacher = dict(teacher, **init_gates(cfg))
            self.teacher = Trainer(tc, teacher, seed, attn=attn, attn_chunk=attn_chunk, yarn=yarn, yarn_t0=yarn_t0,
                                   qlevels=qlevels, groups=tg, window=window, ropeint=ropeint, rope_glob=rope_glob,
                                   codegate=codegate, rot=rot)  # (its forward as the student's: the trainer's)
        assert 0 <= teacher_topk <= min(cfg.V, 256), "teacher_topk: K in 0..min(V, 256)"
        self.teacher_topk = teacher_topk
        assert mixed >= 0 and dmode in ("full", "bd3")
        self.mixed, self.mask_id, self.dcap, self.dmode = mixed, mask_id, dcap, dmode
        if dmode == "bd3":
            assert 1 <= dlen <= cfg.T and dbatch >= 1, "bd3: dlen in 1..T (the RoPE table's rows), dbatch >= 1"
            self.dcfg = cfg.with_mask("bd3", dblock, B=dbatch, T=2 * dlen)
        else:
            self.dcfg = cfg.with_mask("full")
        self.groups = None
        if getattr(cfg, "NG", 0):
            from . import intref_head2 as H2
            assert groups is not None, "a two-level head (cfg NG > 0) needs its groups"
            assert H2.check_groups(groups, cfg.V)[0] == cfg.NG, "groups: the map's group count is not cfg's NG"
            self.groups = np.asarray(groups, I64)
        self.dense_head = self.groups is not None and teacher is not None   # (KL over every token: all the logits)
        assert not elazy or (self.groups is not None and not self.dense_head and not etrit), \
            "elazy: a two-level head without distillation, E not ternary"
        self.elazy = elazy
        self.lr_mult = dict(lr_mult or {})
        self.t = 0
        self.last = {}
        self.thr = None         # (NL, F^2) pair thresholds of the forward's cube (sparse_pairs; inference), or None
        # quantized queries (q_quant; docs/integer_hybrid.md "Trit queries"), 0: none. Trained straight through: the
        # forward's q is q^ = q_quant(rope(q)) (so the attention, its tape and its backward read q^), and dq^ (the
        # attention backward's) is taken as dq, passed through the quantizer unmasked: q^'s levels never clip (M = max
        # |q|: n in -L..L covers every entry; the absmean rule's zeros pass their gradient too, as K's and V's do); the
        # clamp before it is RoPE's, whose backward (rope_bwd) is the plain one, as without qlevels.
        assert 0 <= qlevels <= 13, "qlevels: 0..13 (4: two trits, 1: ternary)"
        self.qlevels = qlevels
        self.codegate = [int(v) for v in codegate] if gate_on(codegate) else None
        self.codegate_ramp = tuple(codegate_ramp) if codegate_ramp is not None else None
        if self.codegate is not None:
            assert self.codegate[0] in (1, 2, 3, 4) and self.codegate[2] in (0, 1), f"codegate {codegate}"
            assert self.codegate[0] != 4 or self.codegate[2] == 1, "codegate leaky: pre only"
            assert codegate_ramp is None or self.codegate[0] in (3, 4), "codegate_ramp: poly or leaky"
            assert self.codegate[0] != 3 or 0 < abs(self.codegate[1]) <= POLY_MAX, f"codegate poly: A8 {codegate[1]}"
            assert self.codegate[0] != 1 or 1 <= self.codegate[1] <= cfg.F, f"codegate topk:K: K in 1..F ({cfg.F})"

    def lcfg(self, l):
        """The cfg of layer l's attention: self.cfg with its heads' windows (with_window), self.cfg without any."""
        win = getattr(self, "win", None)
        if win is None:
            return self.cfg
        return with_window(self.cfg, win[0][l], win[1])

    def depth_sources(self, l):
        """Earlier layer states available to learned depth attention."""
        return dattn_sources(l, getattr(self, "dattn", 0))

    def mat_list(self):
        """mat_names with the output gates when the trainer has them (self.gate)."""
        out = mat_names(self.cfg)
        if getattr(self, "gate", 0) and not getattr(self.cfg, "GATE", 0):
            out = out + gate_names(self.cfg)
        return out

    def ltab(self, l, q=False):
        """Layer l's RoPE table (k's; q: q's): the run's, or with rope_glob the global heads' own (layer_table)."""
        base = getattr(self, "tableq", self.table) if q else self.table
        gt = getattr(self, "gtab", None)
        if gt is None:
            return base
        return layer_table(base, gt[1] if q else gt[0], glob_heads(getattr(self, "win", None), l, self.cfg.H))

    def set_gain(self, name, value):
        """The trainer's set_gain=NAME:VALUE: every entry of gain `name` = round(value 2^16), fresh rule state."""
        q = math.floor(value * 65536.0 + 0.5)
        self.st[name] = PR.ParamState(np.full((1, self.cfg.D), q, I64), self.rseed(name), self.rule, f=16)

    def rseed(self, name):
        return self.seed + ((1000 + rule_index(self.cfg, name)) << 32)

    def W8(self, n):
        return w8(self.st[n].P)

    def e(self, n):
        return self.st[n].e

    def g(self, n):
        return self.st[n].P.reshape(-1)

    def trains(self, n):
        if n in getattr(self, "shared", ()):     # (stepped by another trainer: an MTP block's E is the trunk's)
            return False
        if getattr(self, "lora", 0):
            return n.endswith((".la", ".lb"))
        return not self.freeze or n == "proj"

    def all_mats(self):
        """Every trained matrix: mat_list (the output gates too) and the adapters (lnames)."""
        return self.mat_list() + getattr(self, "lnames", [])

    def has_lora(self, l, s):
        return getattr(self, "lora", 0) and s in self.lora_sites

    def lora_z(self, L, l, s, x8, a, pair=False):
        """The adapter's rank-r activations quant(A x) of site s (kept on the tape as z8 / az)."""
        A = f"{l}.{s}.la"
        z = lin_pair(x8, a, self.W8(A), self.e(A)) if pair else lin(x8, a, self.W8(A), self.e(A), 16, I32MAX)
        L[s + ".z8"], L[s + ".az"] = quant(z)

    def lora_y(self, L, l, s, s2, res=None):
        Bn = f"{l}.{s}.lb"
        return lin(L[s + ".z8"], L[s + ".az"], self.W8(Bn), self.e(Bn), s2, I32MAX, res=res)

    def lora_bwd(self, G, L, l, s, dY, x8, a, A_, seed, t):
        """The adapter's gradients from its output's dY (Q24): dB = dW(dY, z8), dz = dX(dY, B) (straight through the
        quantizer), dA = dW(dz, x8) (A_ = x8's unit format: 24, or 40 for the pair code); returns the input's part
        dX(dz, A)."""
        ctr = 16 * (self.cfg.NL * t + l) + 4 * SITES.index(s)
        Bn, An = f"{l}.{s}.lb", f"{l}.{s}.la"
        G[Bn] = lin_dw(dY, L[s + ".az"], L[s + ".z8"], 24, seed, ctr)
        dz = lin_dx(dY, self.e(Bn), self.W8(Bn), seed, ctr + 1)
        G[An] = lin_dw(dz, a, x8, A_, seed, ctr + 2)
        return lin_dx(dz, self.e(An), self.W8(An), seed, ctr + 3)

    def params(self):
        out = {}
        for n, _, _ in self.all_mats():
            out[n], out[n + ".e"] = self.st[n].P.copy(), self.st[n].e.copy()
        for n in gain_names(self.cfg):
            out[n] = self.st[n].P.reshape(-1).copy()
        return out

    # -------------------------------------------------------------- forward with the tape
    def forward(self, tok, tgt, img=None, x_in=None, latent=None):
        """img = (F8 (N, DI) int8 values, FA (N) Q24 units) of a model with images (image_rows; None: no image rows):
        x0 = satc(embed(tok) + lin(F8, FA, proj) -> Q16), the projected features added to the embedding of the
        rows' placeholder token (zero where FA = 0). x_in (N, D) Q16: x0 = satc(embed(tok) + x_in) (a multi-token
        prediction block on the trunk's residual stream, tern/intref_mtp.py)."""
        cfg = self.cfg
        D, F = cfg.D, cfg.F
        x = embed(self.W8("E"), self.e("E"), tok)
        if x_in is not None:
            x = satc(x + np.asarray(x_in, I64))
        if cfg.DI:
            F8, FA = img if img is not None else (np.zeros((cfg.N, cfg.DI), I64), np.zeros(cfg.N, I64))
            x = lin(F8, FA, self.W8("proj"), self.e("proj"), 16, I32MAX, res=x)
        tape = []
        rot = getattr(self, "rot", None)          # (rot: the online rotations, (s_D, s_F); None: none)
        bank = {}                                   # depth attention: layer -> (pre-RoPE k, v~^)
        for l in range(cfg.NL):
            L = {"x": x}
            if rot is not None:
                hq, ha = inorm_rot(x, self.g(f"{l}.ga"), cfg.D0, rot[0])
            else:
                hq, ha, _ = RT.inorm(x, self.g(f"{l}.ga"), cfg.D0)
            L["hq"], L["ha"] = hq, ha
            if self.has_lora(l, "qkv"):
                self.lora_z(L, l, "qkv", hq, ha)
                qkv = clampc(self.lora_y(L, l, "qkv", 20, res=lin(hq, ha, self.W8(f"{l}.qkv"), self.e(f"{l}.qkv"),
                                                                    20, I32MAX)), QKV_MAX)
            else:
                qkv = lin(hq, ha, self.W8(f"{l}.qkv"), self.e(f"{l}.qkv"), 20, QKV_MAX)
            qkv = gqa_expand(qkv, cfg)
            q, k = rope(qkv[:, :D], cfg, self.ltab(l, True)), rope(qkv[:, D:2 * D], cfg, self.ltab(l))
            if rot is not None:
                q, k = rot_heads(q, cfg.H, cfg.DH), rot_heads(k, cfg.H, cfg.DH)
            q = q_quant(q, cfg, getattr(self, "qlevels", 0))
            k = kv_quant(k, cfg)
            da = getattr(self, "dattn", 0)
            srcs = self.depth_sources(l)
            if srcs:                                # depth attention: v~ over the sources' (k, v~^) (depth_mix)
                L["dsrc"] = [(bank[js][0], bank[js][1]) for js in srcs]
                L["dq"], L["dk"], L["dv"] = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
                vm, L["dp"] = depth_mix(L["dq"], L["dk"], L["dv"], L["dsrc"], cfg, self.dmix)
                v = kv_quant(vm, cfg) if getattr(self, "dquant", 1) else vm   # (dquant=0: unquantized, a diagnostic)
            else:
                v = kv_quant(qkv[:, 2 * D:], cfg)
            if da:
                bank[l] = (qkv[:, D:2 * D], v)
            L["q"], L["k"], L["v"] = q, k, v
            lc = self.lcfg(l)
            if getattr(self, "attn", "stored") == "recompute":
                O, L["mx"], L["Ss"] = attend_3pass(q, k, v, lc, stats=True)
            else:
                O = attend(q, k, v, lc)
            if getattr(self, "gate", 0):            # the per-head output gate: O_h m_h, m = 2 sigma(lin(h, L.g))
                L["gz"] = lin(hq, ha, self.W8(f"{l}.g"), self.e(f"{l}.g"), 16, Z_MAX)
                L["gm"], L["O"] = gate_mul(L["gz"]), O
                O = gate_apply(O, L["gm"], cfg.H)
            o8, ao = quant(O if rot is None else rot_in(O, rot[0]))
            L["o8"], L["ao"] = o8, ao
            xm = lin(o8, ao, self.W8(f"{l}.o"), self.e(f"{l}.o"), 16, I32MAX, res=x)
            if self.has_lora(l, "o"):
                self.lora_z(L, l, "o", o8, ao)
                xm = self.lora_y(L, l, "o", 16, res=xm)
            x = self._ffn_forward(L, l, xm)
            x = latent_inject(x, latent, l, L)
            tape.append(L)
        fq, fa, _ = RT.inorm(x, self.g("gf"), cfg.D0)
        if getattr(self, "groups", None) is not None and getattr(self, "dense_head", False):
            # the two-level head with every logit (distillation): loss2 on the full logits (the dense path)
            from . import intref_head2 as H2
            gl = H2.group_logits(fq, fa, self.W8("grp"), self.e("grp"))
            logits = lin(fq, fa, self.W8("E"), self.e("E"), 16, I32MAX)
            lv, dl, dgl = H2.loss2(logits, gl, tgt, self.groups)
            return dict(layers=tape, x=x, fq=fq, fa=fa, logits=logits, gl=gl, loss=lv, dlogits=dl, dgl=dgl, img=img)
        if getattr(self, "groups", None) is not None:
            # the two-level head: group scores, the target groups' token scores only (intref_head2 gathered_logits),
            # then the loss (loss2g: loss2's integers)
            from . import intref_head2 as H2
            gl = H2.group_logits(fq, fa, self.W8("grp"), self.e("grp"))
            lg, idx = H2.gathered_logits(fq, fa, self.W8("E"), self.e("E"), tgt, self.groups)
            lv, dlg, dgl = H2.loss2g(lg, gl, tgt, self.groups)
            s0 = SAT["fwd"]             # (the full logits for callers that read them: not the step's, not counted)
            logits = lin(fq, fa, self.W8("E"), self.e("E"), 16, I32MAX)
            SAT["fwd"] = s0
            return dict(layers=tape, x=x, fq=fq, fa=fa, logits=logits, lg=lg, idx=idx, gl=gl, loss=lv, dlg=dlg, dgl=dgl,
                        img=img)
        logits = lin(fq, fa, self.W8("E"), self.e("E"), 16, I32MAX)
        lv, dl = masked_loss(logits, tgt)
        return dict(layers=tape, x=x, fq=fq, fa=fa, logits=logits, loss=lv, dlogits=dl, img=img)

    # -------------------------------------------------------------- backward: the rule's gradients
    def backward(self, f, tok, t):
        cfg = self.cfg
        D = cfg.D
        se = self.seed + (1 << 32)
        ctr = lambda j, w: CTR_STRIDE * t + 2 * j + w  # noqa: E731
        G = {}
        jh = 4 * cfg.NL
        tr = not self.freeze and not getattr(self, "lora", 0)   # (frozen: no matrix gradients but the projector's
        sl = self.seed + (LORA_STREAM << 32)                      # or the adapters')
        if "dlg" in f:                  # the two-level head's gathered dlogits (intref_head2 head_dx / head_dw)
            from . import intref_head2 as H2
            dh = H2.head_dx(f["dlg"], f["idx"], self.e("E"), self.W8("E"), cfg.V, se, ctr(jh, 0))
            if tr:
                G["E"] = H2.head_dw(f["dlg"], f["idx"], f["fa"], f["fq"], cfg.V, se, ctr(jh, 1))
        else:                           # (f["dlx"]: another dlogits for h's gradient than E's, Soft-MTP: intref_mtp)
            dh = lin_dx(f.get("dlx", f["dlogits"]), self.e("E"), self.W8("E"), se, ctr(jh, 0))
            if tr:
                G["E"] = lin_dw(f["dlogits"], f["fa"], f["fq"], 24, se, ctr(jh, 1))
        if "dgl" in f:                  # the two-level head: h's gradient through the group scorer too, its gradient
            dh = satc(dh + lin_dx(f["dgl"], self.e("grp"), self.W8("grp"), se, ctr(jh + 2, 0)))
            if tr:
                G["grp"] = lin_dw(f["dgl"], f["fa"], f["fq"], 24, se, ctr(jh + 2, 1))
        dx, dg = B.inorm_bwd(f["x"], self.g("gf"), dh, cfg.D0)
        G["gf"] = satc(dg)
        if f.get("dxin") is not None:   # the final residual stream's gradient from a later reader (an MTP block)
            dx = satc(dx + f["dxin"])
        S = sqd(cfg.D0)
        rot = getattr(self, "rot", None)
        dvt, dkt = {}, {}                           # depth attention: a source layer's dv~^, dk from later layers
        for l in reversed(range(cfg.NL)):
            L = f["layers"][l]
            if "latent_mask" in L:
                dx = dx * L["latent_mask"]
                f.setdefault("latent_grad", {})[l] = dx.copy()
            j = 4 * l
            dx = self._ffn_backward(G, L, l, dx, se, ctr, tr, sl, t, S)
            # attention: xm = x + O Wo^T
            dO = lin_dx(dx, self.e(f"{l}.o"), self.W8(f"{l}.o"), se, ctr(j + 1, 0))
            if self.has_lora(l, "o"):
                dO = satc(dO + self.lora_bwd(G, L, l, "o", dx, L["o8"], L["ao"], 24, sl, t))
            if tr:
                G[f"{l}.o"] = lin_dw(dx, L["ao"], L["o8"], 24, se, ctr(j + 1, 1))
            if rot is not None:
                dO = rot_bwd(dO, rot[0])
            dz = None
            if getattr(self, "gate", 0):            # through the gate: dO of the ungated O, dz of z
                dO, dz = gate_bwd(dO, L["O"], L["gm"], cfg.H)
            if getattr(self, "attn", "stored") == "recompute":
                dq, dk, dv = attn_bwd_recompute(L["q"], L["k"], L["v"], dO, L["mx"], L["Ss"], self.lcfg(l),
                                                self.attn_chunk)
            else:
                dq, dk, dv = attn_bwd(L["q"], L["k"], L["v"], dO, self.lcfg(l))
            if rot is not None:
                dq, dk = rot_heads_bwd(dq, cfg.H, cfg.DH), rot_heads_bwd(dk, cfg.H, cfg.DH)
            dq, dk = rope_bwd(dq, cfg, self.ltab(l, True)), rope_bwd(dk, cfg, self.ltab(l))
            if getattr(self, "dattn", 0):           # depth attention: the later layers' parts, then the mix's
                if l in dvt:
                    dv = satc(dv + dvt.pop(l))
                if l in dkt:
                    dk = satc(dk + dkt.pop(l))
                if "dp" in L:
                    dv, dvs, dqd, dkd, dks = depth_mix_bwd(dv, L["dq"], L["dk"], L["dv"], L["dsrc"], L["dp"], cfg,
                                                           self.dmix)
                    dq, dk = satc(dq + dqd), satc(dk + dkd)
                    for js, a, b in zip(self.depth_sources(l), dvs, dks):
                        dvt[js] = satc(dvt.get(js, 0) + a)
                        dkt[js] = satc(dkt.get(js, 0) + b)
            dqkv = gqa_reduce(np.concatenate([dq, dk, dv], axis=-1), cfg)
            dha = lin_dx(dqkv, self.e(f"{l}.qkv"), self.W8(f"{l}.qkv"), se, ctr(j, 0))
            if self.has_lora(l, "qkv"):
                dha = satc(dha + self.lora_bwd(G, L, l, "qkv", dqkv, L["hq"], L["ha"], 24, sl, t))
            if tr:
                G[f"{l}.qkv"] = lin_dw(dqkv, L["ha"], L["hq"], 24, se, ctr(j, 1))
            if dz is not None:                      # the gate's lin: h's gradient through L.g, L.g's gradient
                sg = self.seed + (GATE_STREAM << 32)
                dha = satc(dha + lin_dx(dz, self.e(f"{l}.g"), self.W8(f"{l}.g"), sg, CTR_STRIDE * t + 2 * l))
                if tr:
                    G[f"{l}.g"] = lin_dw(dz, L["ha"], L["hq"], 24, sg, CTR_STRIDE * t + 2 * l + 1)
            if rot is not None:
                dha = rot_bwd(dha, rot[0])
            dxb, dg = B.inorm_bwd(L["x"], self.g(f"{l}.ga"), dha, cfg.D0)
            G[f"{l}.ga"] = satc(dg)
            dx = satc(dx + dxb)
        if tr:
            dEin = np.zeros((cfg.V, D), I64)
            np.add.at(dEin, tok, dx)
            G["E"] = satc(G["E"] + rshr(dEin, 4))
        f["dx0"] = dx                   # (the gradient of the layers' input x0: an MTP block's x_in)
        if cfg.DI:      # the projector: dx0 through x0 = embed + lin(F8, FA, proj) (zero where FA = 0)
            F8, FA = f["img"] if f["img"] is not None else (np.zeros((cfg.N, cfg.DI), I64), np.zeros(cfg.N, I64))
            G["proj"] = lin_dw(dx, FA, F8, 24, se, ctr(jh + 1, 1))
        return G

    def _ffn_forward(self, L, l, xm):
        """One integer FFN residual update, including the experimental FK variants."""
        cfg = self.cfg
        F = cfg.F
        rot = getattr(self, "rot", None)
        L["xm"] = xm
        if rot is not None:
            mq, ma = inorm_rot(xm, self.g(f"{l}.gm"), cfg.D0, rot[0])
        else:
            mq, ma, _ = RT.inorm(xm, self.g(f"{l}.gm"), cfg.D0)
        L["mq"], L["ma"] = mq, ma
        if getattr(cfg, "FK", 0) == 1:      # SwiGLU (glu_fwd): x' = satc(xm + lin(quant(h), W_down))
            assert not self.has_lora(l, "xy") and not self.has_lora(l, "C") and self.codegate is None
            p = lin(mq, ma, self.W8(f"{l}.xy"), self.e(f"{l}.xy"), 20, QKV_MAX)
            h = glu_fwd(p, F)
            h8, ah = quant(h if rot is None else rot_in(h, rot[1]))
            L.update(p=p, h8=h8, ah=ah)
            x = lin(h8, ah, self.W8(f"{l}.C"), self.e(f"{l}.C"), 16, I32MAX, res=xm)
            return x
        if self.has_lora(l, "xy"):
            self.lora_z(L, l, "xy", mq, ma)
            p = clampc(self.lora_y(L, l, "xy", 16, res=lin(mq, ma, self.W8(f"{l}.xy"), self.e(f"{l}.xy"), 16,
                                                            I32MAX)), P_MAX)
        else:
            p = lin(mq, ma, self.W8(f"{l}.xy"), self.e(f"{l}.xy"), 16, P_MAX)
        p0 = p
        p, c8, ac, nn = gated_codes(p, cfg, getattr(self, "codegate", None))
        if cfg.FK == 10:
            assert not gate_on(self.codegate) and self.thr is None
            assert not self.has_lora(l, "xy") and not self.has_lora(l, "C")
            bi, abi, quad, aq = mixed_features(c8, ac, cfg)
            L.update(p=p, p0=p0, c8=c8, ac=ac, n=nn, bi=bi, abi=abi, quad=quad, aq=aq)
            cut = bi.shape[1]
            C8, eC = self.W8(f"{l}.C"), self.e(f"{l}.C")
            x = cube(bi, abi, C8[:, :cut], eC, xm, cfg, output_shift=22)
            x = cube(quad, aq, C8[:, cut:], eC, x, cfg, output_shift=30)
            return x
        pair_fn = (pair_diag if cfg.FK == 2 else pair_hybrid if cfg.FK == 3 else
                   triple_dense if cfg.FK == 4 else pair_budget if cfg.FK == 5 else
                   rank_product if cfg.FK in (6, 7, 8) else outer4 if cfg.FK == 9 else pair)
        xy, axy = pair_fn(c8, ac, cfg)
        L.update(p=p, p0=p0, c8=c8, ac=ac, n=nn, xy=xy, axy=axy)
        x = cube(xy, axy, self.W8(f"{l}.C"), self.e(f"{l}.C"), xm, cfg, None if self.thr is None else self.thr[l])
        if self.has_lora(l, "C"):
            self.lora_z(L, l, "C", xy if self.thr is None else sparse_pairs(xy, axy, self.thr[l]), axy, pair=True)
            x = self.lora_y(L, l, "C", 16, res=x)
        return x

    def _ffn_backward(self, G, L, l, dx, se, ctr, tr, sl, t, S):
        """Backpropagate one FFN residual update, including its normalization."""
        cfg = self.cfg
        j = 4 * l
        rot = getattr(self, "rot", None)
        if getattr(cfg, "FK", 0) == 1:           # SwiGLU: dh through W_down, [dg | du] (glu_bwd), dhm through Wxy
            dh = lin_dx(dx, self.e(f"{l}.C"), self.W8(f"{l}.C"), se, ctr(j + 3, 0))
            if tr:
                G[f"{l}.C"] = lin_dw(dx, L["ah"], L["h8"], 24, se, ctr(j + 3, 1))
            if rot is not None:
                dh = rot_bwd(dh, rot[1])
            dp = glu_bwd(dh, L["p"], cfg.F)
            dhm = lin_dx(dp, self.e(f"{l}.xy"), self.W8(f"{l}.xy"), se, ctr(j + 2, 0))
            if tr:
                G[f"{l}.xy"] = lin_dw(dp, L["ma"], L["mq"], 24, se, ctr(j + 2, 1))
        else:
            dhm = self._tri_bwd(G, L, l, dx, se, ctr, tr, sl, t, S)
        if rot is not None:
            dhm = rot_bwd(dhm, rot[0])
        dxb, dg = B.inorm_bwd(L["xm"], self.g(f"{l}.gm"), dhm, cfg.D0)
        G[f"{l}.gm"] = satc(dg)
        dx = satc(dx + dxb)
        return dx

    def _tri_bwd(self, G, L, l, dx, se, ctr, tr, sl, t, S):
        """The triadic FFN's backward (x' = xm + sqrt(D) xy C): dhm, the gradient of the mlp norm's output."""
        cfg = self.cfg
        j = 4 * l
        if cfg.FK == 10:
            cut = L["bi"].shape[1]
            C8, eC = self.W8(f"{l}.C"), self.e(f"{l}.C")
            dbi = lin_dx(dx, eC, C8[:, :cut], se, ctr(j + 3, 0), cube_sqd=S)
            dquad = lin_dx(dx, eC, C8[:, cut:], se, ctr(j + 3, 0), cube_sqd=S)
            if tr:
                G[f"{l}.C"] = np.concatenate([
                    lin_dw(dx, L["abi"], L["bi"], 40, se, ctr(j + 3, 1), cube_sqd=S),
                    lin_dw(dx, L["aq"], L["quad"], 48, se, ctr(j + 3, 1), cube_sqd=S),
                ], axis=-1)
            dp = mixed_codes_bwd(dbi, dquad, L["c8"], L["ac"], L["p"], L["n"], cfg)
            dhm = lin_dx(dp, self.e(f"{l}.xy"), self.W8(f"{l}.xy"), se, ctr(j + 2, 0))
            if tr:
                G[f"{l}.xy"] = lin_dw(dp, L["ma"], L["mq"], 24, se, ctr(j + 2, 1))
            return dhm
        # FFN: x' = xm + sqrt(D) xy C
        dxy = lin_dx(dx, self.e(f"{l}.C"), self.W8(f"{l}.C"), se, ctr(j + 3, 0), cube_sqd=S)
        if self.has_lora(l, "C"):
            xyl = L["xy"] if self.thr is None else sparse_pairs(L["xy"], L["axy"], self.thr[l])
            dxy = satc(dxy + self.lora_bwd(G, L, l, "C", dx, xyl, L["axy"], 40, sl, t))
        if tr:
            G[f"{l}.C"] = lin_dw(dx, L["axy"], L["xy"], 48 if cfg.FK == 9 else 40,
                                  se, ctr(j + 3, 1), cube_sqd=S)
        if cfg.FK in (2, 3, 5):
            dxy_codes = np.zeros((dxy.shape[0], cfg.F * cfg.F), I64)
            dxy_codes[:, pair_columns(cfg)] = dxy
        else:
            dxy_codes = dxy
        dp = codes_bwd(dxy_codes, L["c8"], L["ac"], L["p"], L["n"], cfg, getattr(self, "codegate", None), L.get("p0"))
        dhm = lin_dx(dp, self.e(f"{l}.xy"), self.W8(f"{l}.xy"), se, ctr(j + 2, 0))
        if self.has_lora(l, "xy"):
            dhm = satc(dhm + self.lora_bwd(G, L, l, "xy", dp, L["mq"], L["ma"], 24, sl, t))
        if tr:
            G[f"{l}.xy"] = lin_dw(dp, L["ma"], L["mq"], 24, se, ctr(j + 2, 1))
        return dhm

    # -------------------------------------------------------------- the rule
    def clip_gmul(self, G):
        """MLX's clip_grad_norm(1.0) of the mean-loss gradients, in integers: S2 = sum over the weights of
        (sum G^2) >> 24 plus over the gains of (sum G^2) >> 32 (Q8 units), exact."""
        return clip_of(self.clip_s2(G), self.cfg.N)

    def clip_s2(self, G):
        """clip_gmul's S2 of the tensors this trainer steps."""
        S2 = 0
        for n, _, _ in self.all_mats():
            if self.trains(n):
                S2 += int((G[n].astype(object) ** 2).sum()) >> (2 * F_GW - 2 * CLIP_F)
        for n in gain_names(self.cfg):
            if self.trains(n):
                S2 += int((G[n].astype(object) ** 2).sum()) >> (2 * F_GG - 2 * CLIP_F)
        return S2

    def touched(self, tok, tgt):
        """The rows of E a step touches (elazy): the input tokens' and every token of a kept row's target group."""
        tgt = np.asarray(tgt, I64).reshape(-1)
        rows = np.isin(self.groups, self.groups[tgt[tgt >= 0]])
        rows[np.asarray(tok, I64).reshape(-1)] = True
        return rows

    def update(self, G, t, erows=None, clip=None):
        """clip: (gmul, S2) given (a clipping norm over more tensors than this trainer's: intref_mtp), else its own."""
        sc = sched(t - 1, self.steps, self.warmup)
        lr = (self.lr * sc) >> 16
        lrwd = lr // WD_DIV
        if clip is not None:
            gmul, S2 = clip
        else:
            gmul, S2 = self.clip_gmul(G) if self.clip else (1 << 16, 0)
        clips = 0
        def lr_n(n):        # (the tensor's lr and weight decay: lr_mult; "lora": every adapter's)
            dflt = self.lr_mult.get("lora", 1 << 16) if n.endswith((".la", ".lb")) else 1 << 16
            ln = (lr * self.lr_mult.get(n, dflt)) >> 16
            return ln, ln // WD_DIV
        for n, _, _ in self.all_mats():
            if not self.trains(n):
                continue
            st = self.st[n]
            ln, wd = lr_n(n)
            if n == "E" and self.etrit:
                self.etrit_step(G[n], ln, gmul)
                continue
            if n in self.tts:
                self.trit_step(n, G[n], ln, gmul)
                continue
            clips += PR.update(st, G[n], ln, wd, lag=False, gmul=gmul, lazy=erows if n == "E" else None)
            if (st.e >= E_MAX).any():
                raise ValueError(f"{n}: row scale beyond 2^29 (a row of |w| >= 16)")
        for n in gain_names(self.cfg):
            if not self.trains(n):
                continue
            st = self.st[n]
            ln, wd = lr_n(n)
            clips += PR.update(st, G[n].reshape(1, -1), ln, wd if self.gain_wd else 0, lag=False, gmul=gmul)
        return dict(lr=lr, gmul=gmul, S2=S2, clips=clips)

    def etrit_step(self, G, lr, gmul):
        """E's trit step (etrit=1): the trit update on rshr(G gmul, 16), then (escale > 0) the row scales."""
        st = self.st["E"]
        G = np.asarray(G, I64)
        if gmul != 1 << 16:
            G = (G * gmul + (1 << 15)) >> 16
        frac = (lambda v: (v * lr) // self.lr) if self.lr > 0 else (lambda v: 0)
        t = (st.P >> 8).astype(np.int8)
        g = (G * t).sum(axis=1)                       # d loss / d e_r in units: sum_c G t (the old trits)
        TU.apply_update(t, self.tst, G, frac(self.eeta), frac(self.egamma))
        st.P = t.astype(I64) << 8
        es = frac(self.escale)
        if es > 0:
            st.e = np.maximum(st.e - np.sign(g) * rshr(st.e * es, 24), 1)
            if (st.e >= E_MAX).any():
                raise ValueError("E: row scale beyond 2^29")

    def trit_step(self, n, G, lr, gmul):
        """Matrix n's trit step (ttrit=1): etrit_step's integers with its own state, teta / tgamma / tscale, on the
        trits t of W8 = t 2^k (the row's k fixed: trit_rows)."""
        st, ts, k = self.st[n], self.tts[n], self.tk[n][:, None]
        G = np.asarray(G, I64)
        if gmul != 1 << 16:
            G = (G * gmul + (1 << 15)) >> 16
        frac = (lambda v: (v * lr) // self.lr) if self.lr > 0 else (lambda v: 0)
        t = ((st.P >> 8) >> k).astype(np.int8)
        g = (G * t).sum(axis=1)
        TU.apply_update(t, ts, G, frac(self.teta), frac(self.tgamma))
        st.P = (t.astype(I64) << k) << 8
        es = frac(self.tscale)
        if es > 0:
            st.e = np.maximum(st.e - np.sign(g) * rshr(st.e * es, 24), 1)
            if (st.e >= E_MAX).any():
                raise ValueError(f"{n}: row scale beyond 2^29")

    def is_diff(self, t):
        return self.mixed > 0 and t % self.mixed == 0

    def step(self, tok, tgt, img=None, elig=None):
        """One step: an AR step on (tok, tgt), or (mixed, is_diff(t)) a diffusion step on the clean tokens tok (tgt
        then unused: without elig it is checked to have no loss mask), with the diffusion shape dcfg for the step.
        elig (dmode "bd3"): the positions of tok the diffusion step may mask (diff_eligible: a data dir's loss masks,
        its image placeholders), None: all."""
        self.t += 1
        t = self.t
        if not self.is_diff(t):
            return self._step(tok, tgt, img, t, None)
        assert img is None, "mixed: a diffusion step runs without image rows"
        assert elig is not None or (np.asarray(tgt) >= 0).all(), "mixed: loss masks are given as elig"
        if self.dmode == "bd3":
            tok, tgt, w, _ = bd3_batch(tok, self.dcfg, self.seed, t, self.mask_id, self.dcap, elig=elig)
        else:
            assert elig is None, "dmode full: no eligibility masks"
            tok, tgt, w, _ = diffusion_batch(tok, self.dcfg, self.seed, t, self.mask_id, self.dcap)
        cfg, self.cfg = self.cfg, self.dcfg
        try:
            return self._step(tok, tgt, None, t, w)
        finally:
            self.cfg = cfg

    def _step(self, tok, tgt, img, t, wq):
        if getattr(self, "codegate_ramp", None) is not None and self.codegate is not None:
            self.codegate = self.codegate[:3] + [ramp_u(t, *self.codegate_ramp)]
        B.sat_count()
        SAT["fwd"] = 0
        SAT_G["n"] = 0
        f = self.forward(tok, tgt, img)
        if wq is not None:                            # a diffusion step: each window's dlogits times its weight
            w = np.asarray(wq, I64)[:, None]
            if "dlg" in f:                            # (the two-level head: both levels' dlogits)
                f["dlg"] = rshr(f["dlg"] * w, 16)
            else:
                f["dlogits"] = rshr(f["dlogits"] * w, 16)
            if "dgl" in f:
                f["dgl"] = rshr(f["dgl"] * w, 16)
        elif self.teacher is not None:                # (the teacher's clamps are not counted)
            n0, s0, g0 = B.SAT["n"], SAT["fwd"], SAT_G["n"]
            ft = self.teacher.forward(tok, tgt, img)
            lt = ft["logits"]
            B.SAT["n"], SAT["fwd"], SAT_G["n"] = n0, s0, g0
            if getattr(self, "groups", None) is not None:      # a two-level student: KL through its full product
                from . import intref_head2 as H2
                if self.teacher_topk:                    # (the top-k KL: intref_head2.kl2_topk_loss)
                    k = self.teacher_topk
                    if ft.get("gl") is not None:
                        idx, lpt, pt = H2.teacher_topk2(lt, ft["gl"], self.groups, k)
                    else:
                        idx, a, St = teacher_topk(lt, k)
                        pt, lpt = H2.teacher_part_flat(idx, a, St)
                    f["loss"], f["dlogits"], f["dgl"] = H2.kl2_topk_loss(f["logits"], f["gl"], idx, pt, lpt, tgt,
                                                                         self.groups)
                else:
                    f["loss"], f["dlogits"], f["dgl"] = H2.kl2_loss(f["logits"], f["gl"], lt, ft.get("gl"), tgt,
                                                                    self.groups)
            elif self.teacher_topk:
                f["loss"], f["dlogits"] = kl_topk_loss(f["logits"], lt, tgt, self.teacher_topk)
            else:
                f["loss"], f["dlogits"] = kl_loss(f["logits"], lt, tgt)
        G = self.backward(f, tok, t)
        info = self.update(G, t, self.touched(tok, tgt) if self.elazy else None)
        info.update(loss=int(f["loss"].sum()), n=int((np.asarray(tgt) >= 0).sum()), sat=B.sat_count(), sat_fwd=SAT["fwd"], sat_g=SAT_G["n"],
                    diff=int(wq is not None))
        self.last = dict(f=f, G=G)
        return info

    def evaluate(self, valid, eval_tokens, mask=None, rows=None, feats=None):
        """train_memory.py's val: the first eval_tokens of valid as batches of B consecutive windows; the sum
        of per-token losses (Q16) and the token count (with a mask, mask[j] per token j: only the targets j with
        mask[j] != 0, and their count). Images: rows (per token of valid, its feature row or -1) and feats = (f8, fa)
        the feature store (image_rows)."""
        cfg = self.cfg
        nb = max(1, eval_tokens // cfg.N)
        tot = n = 0
        for b in range(nb):
            st = [b * cfg.N + i * cfg.T for i in range(cfg.B)]
            w = np.stack([np.asarray(valid[s:s + cfg.T + 1], I64) for s in st])
            tgt = w[:, 1:]
            if mask is not None:
                tgt = masked_targets(tgt, np.stack([np.asarray(mask[s + 1:s + cfg.T + 1]) for s in st]))
            img = None
            if rows is not None:
                img = image_rows(np.concatenate([np.asarray(rows[s:s + cfg.T]) for s in st]), *feats)
            f = self.forward(w[:, :-1].reshape(-1), tgt.reshape(-1), img)
            tot += int(f["loss"].sum())
            n += int((tgt >= 0).sum())
        return tot, n

    def evaluate_diff(self, valid, eval_tokens, reps=1, mask=None, rows=None):
        """The diffusion bound per token on consecutive windows of valid (dmode "full": evaluate's windows, the T
        inputs of each; "bd3": dbatch windows of dlen per batch), batch b's repetition i masked with ctr 2^31 + reps b
        + i and weighted without the cap (T / k per window, n_g / k per block): sum of rdiv(n L, k) over the masked
        rows (L their loss, Q16; n = T or n_g, the block's eligible positions). mask, rows (bd3; per token of valid:
        its loss mask, its image row): only the eligible positions (diff_eligible) are masked and counted. Returns
        (sum, tokens): sum / tokens / 2^16 nats per (eligible) token."""
        dc = self.dcfg
        bd3 = self.dmode == "bd3"
        n_tok = dc.B * (dc.L if bd3 else dc.T)
        mk = bd3_batch if bd3 else diffusion_batch
        tot = n = 0
        cfg, self.cfg = self.cfg, dc
        try:
            for b in range(max(1, eval_tokens // n_tok)):
                sl = slice(b * n_tok, (b + 1) * n_tok)
                w = np.asarray(valid[sl], I64)
                e = diff_eligible(None if mask is None else mask[sl], None if rows is None else rows[sl], n_tok)
                assert bd3 or e is None, "dmode full: no eligibility masks"
                for i in range(reps):
                    ctr = (1 << 31) + reps * b + i
                    if bd3:
                        tok, tgt, _, k, nn = bd3_batch(w, dc, self.seed, ctr, self.mask_id, elig=e, with_n=True)
                    else:
                        (tok, tgt, _, k), nn = mk(w, dc, self.seed, ctr, self.mask_id), dc.T
                    L = self.forward(tok, tgt)["loss"]
                    tot += int(np.where(tgt >= 0, (nn * L + k // 2) // k, 0).sum())
                    n += n_tok if e is None else int(e.sum())
        finally:
            self.cfg = cfg
        return tot, n

    # -------------------------------------------------------------- state for comparisons
    def state(self):
        """Every integer of the training state: parameters and rule states (r2 split into hi / lo at 2^62)."""
        out = self.params()
        for n, st in self.st.items():
            r2 = st.norm.r2
            out[n + ".r2hi"] = np.array([r >> 62 for r in r2], I64)
            out[n + ".r2lo"] = np.array([r - ((r >> 62) << 62) for r in r2], I64)
            out[n + ".ct"] = np.array([st.norm.c, st.t], I64)
            if st.rule == "srm":
                out[n + ".m"] = st.m.reshape(-1).astype(I64)
        tss = dict(self.tts)
        if self.tst is not None:                     # E's trit update (etrit): accumulators, [t flips rms K S c frac], r2
            tss["E"] = self.tst
        for n, k in self.tk.items():                 # (ttrit: the rows' powers of two)
            out[n + ".tk"] = k.astype(I64)
        for n, ts in tss.items():                    # (ttrit: every matrix's, the same files)
            out[n + ".tacc"] = ts.acc.reshape(-1).astype(I64)
            out[n + ".tst"] = np.array([ts.t, ts.flips, ts.rms_q, ts.K, ts.S, ts.c, ts.frac], I64)
            out[n + ".tr2hi"] = np.array([ts.r2 >> 62], I64)
            out[n + ".tr2lo"] = np.array([ts.r2 - ((ts.r2 >> 62) << 62)], I64)
        return out


def batches_from(path_tok, path_tgt):
    return np.load(path_tok), np.load(path_tgt)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="the integer hybrid trainer's reference: S steps on DIR's batches")
    ap.add_argument("cmd", choices=["steps", "rope"])
    ap.add_argument("dir")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--total", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=int, default=LR)
    ap.add_argument("--out", default="ref_state.npz")
    a = ap.parse_args()
    cfg = Cfg.load(a.dir)
    if a.cmd == "rope":
        np.save(os.path.join(a.dir, a.out), rope_table(cfg.T, cfg.DH))
        return
    par = from_float(cfg, np.load(os.path.join(a.dir, "params.npy")))
    tr = Trainer(cfg, par, seed=a.seed, steps=a.total, warmup=a.warmup, lr=a.lr)
    toks, tgts = np.load(os.path.join(a.dir, "tok.npy")), np.load(os.path.join(a.dir, "tgt.npy"))
    lines = []
    for s in range(a.steps):
        info = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {info['loss']} sat {info['sat']} {info['sat_fwd']} {info['sat_g']} "
                     f"gmul {info['gmul']} clips {info['clips']}")
        print(lines[-1])
    np.savez(os.path.join(a.dir, a.out), **tr.state())


if __name__ == "__main__":
    main()
