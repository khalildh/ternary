/-
T2 (part 2). Integer square roots.

* The spec's `isqrt` (tern/intref.py:112-122): integer Newton from above, started at `2^ceil(bitlen(a)/2)`, stopping
  at the first step that does not decrease. It returns `floor(sqrt a)` (paper Lemma 2.9), and so does the iteration
  from any start `x ≥ floor(sqrt a)` (the GPU's tern/gpu/iops.tern:39-52, started at a raised float estimate).
* The trainer kernels' `isqrt64` (examples/hybrid_int_kernels.tern:87-106): a float estimate `x0`, one Newton step
  `x1 = (x0 + a / x0) >> 1`, then a capped loop down while `x^2 > a` and a capped loop up while `(x+1)^2 ≤ a`.
  We prove `x1 ≥ floor(sqrt a)` for every `x0 ≥ 1` (the up loop never runs) and `x1 ≤ floor(sqrt a) + 1` when
  `(x0 - floor(sqrt a) - 1)^2 < 2 x0` (the down loop runs at most once), so both loops can be replaced by
  `x1 - [x1^2 > a]`.
-/
import TernaryProofs.Rshr

namespace Ternary

/-- One Newton step `(x + a // x) >> 1` (`a // 0 = 0`, as numpy's `a // max(x, 1)` never sees 0 here). -/
def newton (a x : ℕ) : ℕ := (x + a / x) / 2

/-- Newton's iteration from above, stopping when a step does not decrease (tern/intref.py:117-122). -/
def nloop (a x : ℕ) : ℕ := if newton a x < x then nloop a (newton a x) else x
termination_by x

/-- The Newton step never goes below `floor(sqrt a)` (AM-GM in integers), from any `x ≥ 1`. -/
theorem sqrt_le_newton (a : ℕ) {x : ℕ} (hx : 0 < x) : Nat.sqrt a ≤ newton a x := by
  unfold newton
  set s := Nat.sqrt a
  have hs : s * s ≤ a := Nat.sqrt_le a
  have hq : a < (a / x + 1) * x := by
    have := Nat.lt_div_mul_add (a := a) hx; nlinarith [Nat.div_add_mod a x, Nat.mod_lt a hx]
  have key : 2 * s * x < (x + a / x + 1) * x := by nlinarith [sq_nonneg ((x:ℤ) - s)]
  have : 2 * s < x + a / x + 1 := lt_of_mul_lt_mul_right key (Nat.zero_le _)
  omega

/-- Above `floor(sqrt a)` the step strictly decreases. -/
theorem newton_lt {a x : ℕ} (hx : Nat.sqrt a < x) : newton a x < x := by
  unfold newton
  have h1 : a < x * x := by
    have := Nat.lt_succ_sqrt a; nlinarith
  have : a / x < x := (Nat.div_lt_iff_lt_mul (by omega)).2 h1
  omega

/-- **nloop_eq_sqrt**: Newton's iteration from any `x ≥ floor(sqrt a)` returns exactly `floor(sqrt a)`. -/
theorem nloop_eq_sqrt (a : ℕ) : ∀ x, Nat.sqrt a ≤ x → nloop a x = Nat.sqrt a := by
  intro x
  induction x using Nat.strong_induction_on with
  | _ x ih =>
    intro hx
    rw [nloop]
    split_ifs with hlt
    · rcases Nat.eq_zero_or_pos x with h0 | hx0
      · subst h0; simp [newton] at hlt
      · exact ih _ hlt (sqrt_le_newton a hx0)
    · by_contra hne
      exact hlt (newton_lt (lt_of_le_of_ne hx (Ne.symm hne)))

/-- `bitlen a` (tern/intref.py:101-109): the number of bits of `a`, 0 for 0. -/
def bitlen (a : ℕ) : ℕ := if a = 0 then 0 else Nat.log2 a + 1

theorem lt_two_pow_bitlen (a : ℕ) : a < 2 ^ bitlen a := by
  unfold bitlen; split_ifs with h
  · simp [h]
  · exact Nat.lt_log2_self

/-- The spec's `isqrt` (tern/intref.py:112-122): start `2^((bitlen a + 1) // 2)`, 0 for `a = 0`. -/
def isqrtSpec (a : ℕ) : ℕ := if a = 0 then 0 else nloop a (2 ^ ((bitlen a + 1) / 2))

/-- **isqrtSpec_eq** (paper Lemma 2.9): the spec's integer square root is `floor(sqrt a)`, i.e. its result `r`
satisfies `r^2 ≤ a < (r + 1)^2`. -/
theorem isqrtSpec_eq (a : ℕ) : isqrtSpec a = Nat.sqrt a := by
  unfold isqrtSpec; split_ifs with h
  · simp [h]
  · apply nloop_eq_sqrt
    apply le_of_lt; rw [Nat.sqrt_lt']
    calc a < 2 ^ bitlen a := lt_two_pow_bitlen a
      _ ≤ 2 ^ (2 * ((bitlen a + 1) / 2)) := Nat.pow_le_pow_right (by norm_num) (by omega)
      _ = (2 ^ ((bitlen a + 1) / 2)) ^ 2 := by rw [← pow_mul, mul_comm]

theorem isqrtSpec_spec (a : ℕ) : isqrtSpec a * isqrtSpec a ≤ a ∧ a < (isqrtSpec a + 1) * (isqrtSpec a + 1) := by
  rw [isqrtSpec_eq]; exact ⟨Nat.sqrt_le a, Nat.lt_succ_sqrt a⟩

/-! ### The trainer kernels' one-step isqrt64 -/

/-- **newton_one_step_le**: after one Newton step from an estimate `x0` with `(x0 - s - 1)^2 < 2 x0`
(`s = floor(sqrt a)`), `x1 ≤ s + 1`. -/
theorem newton_one_step_le (a : ℕ) {x0 : ℕ} (hx : 0 < x0)
    (hH : ((x0 : ℤ) - (Nat.sqrt a + 1)) ^ 2 < 2 * x0) : newton a x0 ≤ Nat.sqrt a + 1 := by
  unfold newton
  set s := Nat.sqrt a
  have hs : a < (s + 1) * (s + 1) := Nat.lt_succ_sqrt a
  have hq : (a / x0) * x0 ≤ a := Nat.div_mul_le_self a x0
  have hz : ((a / x0 : ℕ) : ℤ) * x0 ≤ a := by exact_mod_cast hq
  have hz2 : (a : ℤ) < (s + 1) * (s + 1) := by exact_mod_cast hs
  have : ((x0 : ℤ) + (a / x0 : ℕ)) * x0 < 2 * (s + 2) * x0 := by nlinarith
  have : (x0 : ℤ) + (a / x0 : ℕ) < 2 * (s + 2) := lt_of_mul_lt_mul_right this (by positivity)
  omega

/-- **isqrt64_straight**: with an estimate as above, `x1 = newton a x0` is `s` or `s + 1`, the kernel's up loop
(`(x+1)^2 ≤ a`) never runs, its down loop (`x^2 > a`) runs at most once, and `x1 - [x1^2 > a] = s`: the two capped
loops are one compare and one subtract. -/
theorem isqrt64_straight (a : ℕ) {x0 : ℕ} (hx : 0 < x0)
    (hH : ((x0 : ℤ) - (Nat.sqrt a + 1)) ^ 2 < 2 * x0) :
    let x1 := newton a x0
    (x1 = Nat.sqrt a ∨ x1 = Nat.sqrt a + 1) ∧ (if x1 * x1 > a then x1 - 1 else x1) = Nat.sqrt a := by
  intro x1
  have lo := sqrt_le_newton a hx
  have hi := newton_one_step_le a hx hH
  have hs := Nat.sqrt_le a
  have hs2 := Nat.lt_succ_sqrt a
  have hor : x1 = Nat.sqrt a ∨ x1 = Nat.sqrt a + 1 := by omega
  refine ⟨hor, ?_⟩
  rcases hor with h | h
  · rw [if_neg (by rw [h]; omega), h]
  · rw [if_pos (by rw [h]; nlinarith), h]; rfl

/-- The estimate condition from a real error bound: if `|x0 - √a| ≤ E` and `(E + 1)^2 < 2 x0` then
`(x0 - s - 1)^2 < 2 x0`. (A float32 `sqrt` of `float32(a)` has `E ≤ 2^-22 √a + 2`; for `a < 2^62`,
`(2^-22 √a + 3)^2 < 2 √a` once `√a ≥ 5`, and the small cases are exact.) -/
theorem estimate_cond (a x0 : ℕ) (E : ℝ) (hE : |(x0 : ℝ) - Real.sqrt a| ≤ E) (h : (E + 1) ^ 2 < 2 * x0) :
    ((x0 : ℤ) - (Nat.sqrt a + 1)) ^ 2 < 2 * x0 := by
  have s1 : (Nat.sqrt a : ℝ) ≤ Real.sqrt a := Real.nat_sqrt_le_real_sqrt
  have s2 : Real.sqrt a < Nat.sqrt a + 1 := Real.real_sqrt_lt_nat_sqrt_succ
  have hE0 : 0 ≤ E := le_trans (abs_nonneg _) hE
  have : |(x0 : ℝ) - (Nat.sqrt a + 1)| ≤ E + 1 := by
    rw [abs_le] at hE ⊢; constructor <;> linarith
  have h2 : ((x0 : ℝ) - (Nat.sqrt a + 1)) ^ 2 < 2 * x0 := by
    calc ((x0 : ℝ) - (Nat.sqrt a + 1)) ^ 2 = |(x0 : ℝ) - (Nat.sqrt a + 1)| ^ 2 := (sq_abs _).symm
      _ ≤ (E + 1) ^ 2 := by gcongr
      _ < 2 * x0 := h
  exact_mod_cast h2

end Ternary
