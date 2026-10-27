/-
T3. Accumulator and headroom bounds of the integer matrix products and reductions, at the shapes of runs/next6
(d768 L12 H8 (DH 96) F80, codeq CQ = 45, KVQ 4, qlevels 4, V = 3^11 = 177147 with the two-level head 243 x 729,
batch 4 x 1024 tokens: N = 4096). Sources: tern/intref_hybrid.py:162-280 (Cfg and its proofs), the GEMM `immh`
(examples/hybrid_int_kernels.tern:266-336), the dW rescale `dw_conv` / `dw_convg` (examples/hybrid_int_kernels.tern:
1953-1980, 2380-2408), the error quantizer `lin_dw` (tern/intref_hybrid.py:863-884).

Two's-complement sums: `wrapping_sum` shows that a sum accumulated with wrap-around in any width equals the wrap of the
exact sum, so only the *final* value has to fit (intermediate overflow is harmless): every int32 / int64 accumulator
below is exact as soon as its total is bounded.
-/
import TernaryProofs.Rshr

namespace Ternary

open Finset BigOperators

/-! ### Sums in fixed width -/

/-- A sum accumulated left to right with `w`-bit wrap-around. -/
def wsum (w : ℕ) (l : List ℤ) : ℤ := l.foldl (fun acc x => wrap w (acc + x)) 0

theorem wrap_wrap {w : ℕ} (hw : 1 ≤ w) (x : ℤ) : wrap w (wrap w x) = wrap w x :=
  wrap_eq_self hw (wrap_inW hw x)

theorem foldl_wrap {w : ℕ} (hw : 1 ≤ w) : ∀ (l : List ℤ) (c : ℤ),
    l.foldl (fun acc x => wrap w (acc + x)) (wrap w c) = wrap w (c + l.sum) := by
  intro l; induction l with
  | nil => intro c; simp
  | cons x l ih =>
    intro c; simp only [List.foldl_cons, List.sum_cons]
    rw [wrap_add_wrap, show wrap w (c + x) = wrap w (wrap w (c + x)) from (wrap_wrap hw _).symm, ih]
    rw [show wrap w (c + x) + l.sum = wrap w (c + x) + l.sum from rfl]
    have := wrap_add_wrap (w := w) (c + x) l.sum
    rw [this]; ring_nf

/-- **wrapping_sum** (paper Theorem 5.2 core): a `w`-bit wrapping accumulation is the wrap of the exact sum, in any
order of the terms; it is the exact sum whenever the total fits `w` bits (no condition on partial sums). -/
theorem wrapping_sum {w : ℕ} (hw : 1 ≤ w) (l : List ℤ) : wsum w l = wrap w l.sum := by
  unfold wsum
  have := foldl_wrap hw l 0
  rw [show wrap w 0 = 0 from wrap_eq_self hw ⟨by have := two_pow_pos' (w - 1); linarith,
    two_pow_pos' (w - 1)⟩, zero_add] at this
  exact this

theorem wrapping_sum_exact {w : ℕ} (hw : 1 ≤ w) (l : List ℤ) (h : InW w l.sum) : wsum w l = l.sum := by
  rw [wrapping_sum hw, wrap_eq_self hw h]

/-- Order independence: any permutation of the terms gives the same wrapping sum (paper Theorem 5.2). -/
theorem wsum_perm {w : ℕ} (hw : 1 ≤ w) {l l' : List ℤ} (h : l.Perm l') : wsum w l = wsum w l' := by
  rw [wrapping_sum hw, wrapping_sum hw, h.sum_eq]

/-! ### Dot products -/

/-- **dot_bound**: `|Σ_k a_k b_k| ≤ K A B` for `|a_k| ≤ A`, `|b_k| ≤ B` over `K` terms. -/
theorem dot_bound {ι : Type*} (s : Finset ι) (a b : ι → ℤ) (A B : ℤ) (ha : ∀ k ∈ s, |a k| ≤ A)
    (hb : ∀ k ∈ s, |b k| ≤ B) : |∑ k ∈ s, a k * b k| ≤ s.card * (A * B) := by
  calc |∑ k ∈ s, a k * b k| ≤ ∑ k ∈ s, |a k * b k| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ k ∈ s, A * B := sum_le_sum fun k hk => by
        rw [abs_mul]; exact mul_le_mul (ha k hk) (hb k hk) (abs_nonneg _) (le_trans (abs_nonneg _) (ha k hk))
    _ = s.card * (A * B) := by simp

/-- Every partial sum is bounded the same way (for the float accumulators of the matrix units). -/
theorem dot_partial_bound {ι : Type*} [DecidableEq ι] (s t : Finset ι) (hts : t ⊆ s) (a b : ι → ℤ) (A B : ℤ)
    (ha : ∀ k ∈ s, |a k| ≤ A) (hb : ∀ k ∈ s, |b k| ≤ B) : |∑ k ∈ t, a k * b k| ≤ s.card * (A * B) := by
  have h1 := dot_bound t a b A B (fun k hk => ha k (hts hk)) (fun k hk => hb k (hts hk))
  rcases s.eq_empty_or_nonempty with h | ⟨k, hk⟩
  · subst h; simp at hts; subst hts; simp
  · have hA := le_trans (abs_nonneg _) (ha k hk)
    have hB := le_trans (abs_nonneg _) (hb k hk)
    have : (t.card : ℤ) ≤ s.card := by exact_mod_cast card_le_card hts
    have : 0 ≤ A * B := mul_nonneg hA hB
    nlinarith

/-! ### The GEMMs at next6's shapes: which fit what

`immh` holds the products of int8 values (|.| ≤ 127) or the one-pass pair code (|.| ≤ CQ² = 2025) in float32
accumulators, flushed into int32 every `fl · 8` terms; a float32 accumulation of integers is exact while every partial
sum stays within `2^24`. The bounds: -/

/-- int8 × int8 terms: one float32 accumulation is exact for `K ≤ 1040` (`127² · 1040 < 2^24 ≤ 127² · 1041`). So the
GEMMs with `K = D = 768` (qkv / o / xy forward, o / cube dX), `K = 2F = 160` (xy dX), `K = S = 729` (the two-level
head's gathered dX) and `K = NG = 243` (the group scorer's dX) need no int32 flush at all. -/
theorem int8_f32_exact : 127 * 127 * 1040 < 2 ^ 24 ∧ 2 ^ 24 < 127 * 127 * 1041 := by norm_num

/-- int8 × int8 int32 accumulation is exact for `K ≤ 133144`: K = N = 4096 (dW), K = 3D = 2304 (qkv dX) fit; the flat
head's dX at V = 177147 does **not** (`127² · 177147 > 2^31`): the two-level head's gathered path is needed. -/
theorem int8_i32_exact : 127 * 127 * 133144 < 2 ^ 31 ∧ 2 ^ 31 < 127 * 127 * 133145 ∧
    2 ^ 31 < 127 * 127 * 177147 := by norm_num

/-- The cube's one-pass pair code (CQ = 45): terms `≤ 2025 · 127`; a float32 flush every 64 terms is exact, 65 is the
largest exact count (`fl = 8` steps of 8 is the largest multiple of 8); the forward's int32 sum over `F² = 6400`
terms fits, and so does dC's K split of up to 8192 tokens. -/
theorem cube_bounds : 2025 * 127 * 65 < 2 ^ 24 ∧ 2 ^ 24 < 2025 * 127 * 66 ∧
    2025 * 127 * 6400 < 2 ^ 31 ∧ 2025 * 127 * 8192 < 2 ^ 31 := by norm_num

/-! ### The dW rescale (dw_conv, dw_convg): int32 operands -/

/-- `lin_dw`'s per-channel shift (tern/intref_hybrid.py:868-869): with `k` such that `|u| < 2^(22 + k)`
(`k = max(0, bitlen(max |u|) - 22)`), `|rshr(u, k)| ≤ 2^22`; so the channel maximum `M ≤ 2^22` fits int32. -/
theorem lin_dw_shift_bound {u : ℤ} (k : ℕ) (h : |u| < 2 ^ (22 + k)) : |rshr u k| ≤ 2 ^ 22 := by
  have h' : |u| ≤ 2 ^ (22 + k) - 1 := by linarith [show |u| + 1 ≤ 2 ^ (22 + k) from h]
  have := abs_rshr_le k h'
  rcases Nat.eq_zero_or_pos k with h0 | hk
  · subst h0; simp [rshr] at *; linarith
  · have e : ((2 : ℤ) ^ (22 + k) - 1) / 2 ^ k = 2 ^ 22 - 1 := by
      rw [pow_add]
      have hp := two_pow_pos' k
      rw [show (2:ℤ) ^ 22 * 2 ^ k - 1 = (2 ^ k - 1) + (2 ^ 22 - 1) * 2 ^ k by ring,
        Int.add_mul_ediv_right _ _ hp.ne', Int.ediv_eq_zero_of_lt (by linarith) (by linarith), zero_add]
    rw [e] at this; linarith

/-- The cube's channel factor `M' = rshr(M · SQD, 14)` with `M ≤ 2^22` and `SQD = isqrt(D0 << 28) ≤ 2^19`
(`D0 ≤ 1024`; next6: SQD = 454046) is below `2^27`: int32. -/
theorem cube_mc_bound {M SQD : ℤ} (hM0 : 0 ≤ M) (hM : M ≤ 2 ^ 22) (hS0 : 0 ≤ SQD) (hS : SQD ≤ 2 ^ 19) :
    0 ≤ rshr (M * SQD) 14 ∧ rshr (M * SQD) 14 ≤ 2 ^ 27 := by
  constructor
  · have := rshr_mono (show (0:ℤ) ≤ M * SQD by positivity) 14; rwa [rshr_zero] at this
  · have := rshr_mono (show M * SQD ≤ 2 ^ 13 * 2 ^ 14 * 2 ^ 14 by nlinarith) 14
    rw [show (2:ℤ) ^ 13 * 2 ^ 14 * 2 ^ 14 = 2 ^ 27 * 2 ^ 14 by norm_num, rshr_mul_pow] at this; exact this

/-- The weight gradient's integer GEMM `G = q8^T X8` over the N = 4096 token rows of a next6 step: with int8 inputs
(h, o8: `|X8| ≤ 127`) `|G| ≤ 127² · 4096`, with the cube's pair code (`|xy| ≤ CQ² = 2025`) `|G| ≤ 127 · 2025 · 4096`;
both below `2^31`. So `dw_conv`'s `G * KM[3 r + 2]` and `dw_convg`'s `int64(PG) * KM[...]` multiply two int32 values
(`M' ≤ 2^27`): a widening 32 × 32 → 64 product instead of a 64 × 64 one; and `|G M'| < 2^58`. -/
theorem dw_operands_int32 :
    127 * 127 * 4096 < 2 ^ 31 ∧ 127 * 2025 * 4096 < 2 ^ 31 ∧ (2 : ℤ) ^ 31 * 2 ^ 27 = 2 ^ 58 := by norm_num

/-- The dW GEMM bound as a statement on the sums: `|Σ_t q_t x_t| < 2^31` for `|q_t| ≤ 127`, `|x_t| ≤ 2025` over at
most 8192 rows (next6: N = 4096, AR and diffusion steps alike); then an int32 accumulation, and the sum of the K
splits, are exact by `wrapping_sum_exact`. -/
theorem dw_G_int32 {ι : Type*} (s : Finset ι) (hs : s.card ≤ 8192) (q x : ι → ℤ) (hq : ∀ t ∈ s, |q t| ≤ 127)
    (hx : ∀ t ∈ s, |x t| ≤ 2025) : InI32 (∑ t ∈ s, q t * x t) := by
  have := dot_bound s q x 127 2025 hq hx
  have hc : (s.card : ℤ) ≤ 8192 := by exact_mod_cast hs
  apply inW_of_abs_le (127 * 2025 * 8192) (by nlinarith) (by norm_num)

end Ternary
