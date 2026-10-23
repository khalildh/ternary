/-
Stochastic rounding and the int8 error quantizer (paper Lemmas 2.14 / 2.16), and the ReLU gate (paper Lemma 9.9).

* Stochastic rounding `floor((v + U) / m)` with `U` uniform on `0..m-1` is unbiased: `Σ_{u<m} (v + u) / m = v`
  (Hermite's identity), so `E = v / m` exactly (the trit update's `(u + rnd) >> (16 - F)`, tern/intref_update.py:125;
  the rule's SR, tern/intref_params.py).
* The int8 quantizer (tern/intref_bwd.py:251-264, tern/intref_hybrid.py:870-876): `q = q0 + [r m < rem 2^32]`
  with `r` uniform on `0..2^32-1`; the number of draws that round up is `⌈rem 2^32 / m⌉`, so the expected round-up is
  `rem / m` plus a bias in `[0, 2^-32)`.
-/
import TernaryProofs.Rshr

namespace Ternary

open Finset BigOperators

/-- **sr_unbiased** (Hermite): `Σ_{u=0}^{m-1} ⌊(v + u) / m⌋ = v` for every integer `v` and `m ≥ 1`. -/
theorem sr_unbiased (m : ℕ) (hm : 1 ≤ m) (v : ℤ) : ∑ u ∈ range m, (v + u) / (m : ℤ) = v := by
  have hM : (0 : ℤ) < m := by exact_mod_cast hm
  -- shifting v by one moves the window by one: the sum grows by (v + m)/m - v/m = 1
  have step : ∀ v : ℤ, ∑ u ∈ range m, (v + 1 + u) / (m : ℤ) = ∑ u ∈ range m, (v + u) / (m : ℤ) + 1 := by
    intro v
    set f : ℕ → ℤ := fun u => (v + u) / (m : ℤ)
    have h1 := sum_range_succ' f m
    have h2 := sum_range_succ f m
    have e : ∑ u ∈ range m, (v + 1 + u) / (m : ℤ) = ∑ u ∈ range m, f (u + 1) :=
      sum_congr rfl fun u _ => by simp only [f]; push_cast; ring_nf
    have fm : f m = v / (m : ℤ) + 1 := by
      simp only [f]; rw [show v + (m : ℤ) = v + 1 * m by ring, Int.add_mul_ediv_right _ _ hM.ne']
    have f0 : f 0 = v / (m : ℤ) := by simp [f]
    rw [e]; show ∑ u ∈ range m, f (u + 1) = ∑ u ∈ range m, f u + 1
    linarith
  have base : ∑ u ∈ range m, ((0 : ℤ) + u) / (m : ℤ) = 0 := by
    apply sum_eq_zero; intro u hu
    rw [mem_range] at hu
    exact Int.ediv_eq_zero_of_lt (by positivity) (by simp; exact_mod_cast hu)
  induction v using Int.induction_on with
  | zero => exact base
  | succ n ih => rw [step, ih]
  | pred n ih =>
    have := step (-(n : ℤ) - 1)
    rw [show -(n : ℤ) - 1 + 1 = -(n : ℤ) by ring, ih] at this; linarith

/-- The same as an expectation: `E[⌊(v + U) / 2^k⌋] = v / 2^k` for `U` uniform on `0..2^k-1`. -/
theorem sr_expectation (k : ℕ) (v : ℤ) :
    ((∑ u ∈ range (2 ^ k), (v + u) / ((2 ^ k : ℕ) : ℤ) : ℤ) : ℚ) / (2 ^ k : ℕ) = (v : ℚ) / (2 ^ k : ℕ) := by
  rw [sr_unbiased (2 ^ k) Nat.one_le_two_pow v]

/-- **quantizer_count**: `#{r < N : r m < X} = ⌈X / m⌉ = (X + m - 1) / m` when that is at most `N` (`m ≥ 1`). For
the int8 quantizer `X = rem 2^32` with `rem < m`, so `⌈X / m⌉ ≤ 2^32 = N`. -/
theorem quantizer_count (N m X : ℕ) (hm : 1 ≤ m) (hN : (X + m - 1) / m ≤ N) :
    ((range N).filter (fun r => r * m < X)).card = (X + m - 1) / m := by
  have key : ∀ r, r * m < X ↔ r < (X + m - 1) / m := by
    intro r
    rw [Nat.lt_iff_add_one_le (m := r), Nat.le_div_iff_mul_le (by omega : 0 < m), Nat.add_mul, one_mul]
    omega
  rw [show (range N).filter (fun r => r * m < X) = range ((X + m - 1) / m) by
    ext r; simp only [mem_filter, mem_range, key]; omega]
  exact card_range _

theorem ceil_bounds (m X : ℕ) (hm : 1 ≤ m) : X ≤ m * ((X + m - 1) / m) ∧ m * ((X + m - 1) / m) < X + m := by
  have h1 := Nat.div_add_mod (X + m - 1) m
  have h2 := Nat.mod_lt (X + m - 1) (show 0 < m by omega)
  constructor <;> omega

/-- The quantizer's round-up probability `⌈rem 2^32 / m⌉ / 2^32` exceeds `rem / m` by less than `2^-32`. -/
theorem quantizer_bias (m rem : ℕ) (hm : 1 ≤ m) :
    ((rem : ℚ) / m ≤ (((rem * 2 ^ 32 + m - 1) / m : ℕ) : ℚ) / 2 ^ 32) ∧
      ((((rem * 2 ^ 32 + m - 1) / m : ℕ) : ℚ) / 2 ^ 32 < (rem : ℚ) / m + 1 / 2 ^ 32) := by
  obtain ⟨h1, h2⟩ := ceil_bounds m (rem * 2 ^ 32) hm
  set c := (rem * 2 ^ 32 + m - 1) / m
  have hM : (0 : ℚ) < m := by exact_mod_cast (show 0 < m by omega)
  have q1 : ((rem * 2 ^ 32 : ℕ) : ℚ) ≤ m * c := by exact_mod_cast h1
  have q2 : (m : ℚ) * c < (rem * 2 ^ 32 : ℕ) + m := by exact_mod_cast h2
  push_cast at q1 q2
  constructor
  · rw [div_le_div_iff₀ hM (by positivity)]; linarith
  · rw [div_add_div _ _ hM.ne' (by positivity), div_lt_div_iff₀ (by positivity) (by positivity)]; nlinarith

/-- **relu_gate** (paper Lemma 9.9): for a gate `g ∈ {0, 1}` and `|y| ≤ B`,
`g y = relu(y + B (g - 1)) - relu(-y + B (g - 1))`. -/
theorem relu_gate {g y B : ℤ} (hg : g = 0 ∨ g = 1) (hy : |y| ≤ B) :
    g * y = max (y + B * (g - 1)) 0 - max (-y + B * (g - 1)) 0 := by
  rw [abs_le] at hy
  rcases hg with rfl | rfl
  · simp only [zero_mul, zero_sub, mul_neg, mul_one]
    rw [max_eq_right (by linarith), max_eq_right (by linarith)]; ring
  · simp only [one_mul, sub_self, mul_zero, add_zero]
    rcases le_total 0 y with h | h
    · rw [max_eq_left h, max_eq_right (by linarith)]; ring
    · rw [max_eq_right h, max_eq_left (by linarith)]; ring

end Ternary
