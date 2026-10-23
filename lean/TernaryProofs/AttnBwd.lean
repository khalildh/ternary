/-
T3 / T4. The softmax backward's per-key value `dS'` fits int32, so the T × T buffer `DS` that `dsoft` writes and
`attn_r` reads (examples/hybrid_int_kernels.tern:2541-2571 and 1033-1071, `DS: buf[int64]`) can be int32.

Spec (tern/intref_hybrid.py:887-898, attn_bwd; the recomputed path 901-933 computes the same integers):

    dP_j = satc(rshr(dO . v^_j, 12))                  |dP_j| ≤ 2^31 - 1
    rd   = rshr(Σ_j p_j dP_j, 15)
    dS_j = rshr(p_j (dP_j - rd), 15)
    dS'_j = rshr(dS_j isq, 15),  isq = isqrt(2^30 // DH)   (3344 at DH = 96)

With `0 ≤ p_j ≤ 2^15` and the row's mass `Σ_j p_j ≤ 2^15 + n / 2` (`softmax_mass`), for `n ≤ 8192` keys and
`isq ≤ 14654` (any DH ≥ 5): `|dS'_j| ≤ 2040774656 < 2^31`. (dS itself needs 33 bits: only the stored dS' narrows.)
-/
import TernaryProofs.Softmax

namespace Ternary

open Finset BigOperators

theorem abs_rshr_le' {v B : ℤ} (s : ℕ) (h : |v| ≤ B) (C : ℤ) (hC : B / 2 ^ s + 1 ≤ C) : |rshr v s| ≤ C :=
  le_trans (abs_rshr_le s h) hC

/-- **dS_prime_int32**: the stored softmax-backward value fits int32 (`|dS'| ≤ 2040774656`). -/
theorem dS_prime_int32 {ι : Type*} (s : Finset ι) (p dP : ι → ℤ) (isq : ℤ)
    (hp0 : ∀ j ∈ s, 0 ≤ p j) (hp1 : ∀ j ∈ s, p j ≤ 2 ^ 15) (hmass : ∑ j ∈ s, p j ≤ 2 ^ 15 + 4096)
    (hdP : ∀ j ∈ s, |dP j| ≤ 2 ^ 31 - 1) (hi0 : 0 ≤ isq) (hi : isq ≤ 14654) :
    ∀ j ∈ s, |rshr (rshr (p j * (dP j - rshr (∑ i ∈ s, p i * dP i) 15)) 15 * isq) 15| ≤ 2040774656 := by
  intro j hj
  -- the row term rd
  have hsum : |∑ i ∈ s, p i * dP i| ≤ (2 ^ 31 - 1) * (2 ^ 15 + 4096) := by
    calc |∑ i ∈ s, p i * dP i| ≤ ∑ i ∈ s, |p i * dP i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ i ∈ s, p i * (2 ^ 31 - 1) := sum_le_sum fun i hi => by
          rw [abs_mul, abs_of_nonneg (hp0 i hi)]; exact mul_le_mul_of_nonneg_left (hdP i hi) (hp0 i hi)
      _ = (∑ i ∈ s, p i) * (2 ^ 31 - 1) := by rw [sum_mul]
      _ ≤ (2 ^ 15 + 4096) * (2 ^ 31 - 1) := by
          apply mul_le_mul_of_nonneg_right hmass (by norm_num)
      _ = (2 ^ 31 - 1) * (2 ^ 15 + 4096) := by ring
  have hrd : |rshr (∑ i ∈ s, p i * dP i) 15| ≤ 2415919103 := abs_rshr_le' 15 hsum _ (by norm_num)
  set rd := rshr (∑ i ∈ s, p i * dP i) 15
  have hdiff : |dP j - rd| ≤ 4563402750 := by
    have := abs_sub (dP j) rd; have := hdP j hj; linarith
  have hprod : |p j * (dP j - rd)| ≤ 2 ^ 15 * 4563402750 := by
    rw [abs_mul, abs_of_nonneg (hp0 j hj)]
    exact mul_le_mul (hp1 j hj) hdiff (abs_nonneg _) (by norm_num)
  have hdS : |rshr (p j * (dP j - rd)) 15| ≤ 4563402751 := abs_rshr_le' 15 hprod _ (by norm_num)
  have hdS2 : |rshr (p j * (dP j - rd)) 15 * isq| ≤ 4563402751 * 14654 := by
    rw [abs_mul, abs_of_nonneg hi0]; exact mul_le_mul hdS hi hi0 (by norm_num)
  exact abs_rshr_le' 15 hdS2 _ (by norm_num)

theorem dS_prime_lt_int32 : (2040774656 : ℤ) < 2 ^ 31 - 1 := by norm_num

/-- At DH = 96 (isq = 3344) the bound is 4.66e8 (< 2^29). -/
theorem isq_dh96 : Nat.sqrt (2 ^ 30 / 96) = 3344 := by
  exact (Nat.eq_sqrt.2 ⟨by norm_num, by norm_num⟩).symm

/-- The row's mass bound used above follows from `softmax_mass` for `n ≤ 8192` keys (T ≤ 8192 = T_MAX). -/
theorem mass_le_of_keys {ι : Type*} (s : Finset ι) (e : ι → ℤ) (hS : 0 < ∑ j ∈ s, e j) (hn : s.card ≤ 8192) :
    ∑ j ∈ s, rdivp (e j) (∑ i ∈ s, e i) 15 ≤ 2 ^ 15 + 4096 := by
  have := (softmax_mass s e 15 hS).2
  have hc : (s.card : ℤ) ≤ 8192 := by exact_mod_cast hn
  norm_num at this ⊢; linarith

end Ternary
