/-
T2 (part 1). `div127`: floor division by 127 without a division (examples/hybrid_int_kernels.tern:73-82), used by
the dW rescale `rdivs(z, 127)` of `dw_conv` / `dw_convg` (examples/hybrid_int_kernels.tern:1953-1978, 2380-2408;
the spec: tern/intref_hybrid.py:882 `B.rdivs(z, 127)`, tern/intref_bwd.py:54-58).

    q = sum_{k=1..9} floor(a / 2^(7k));  r = a - 127 q;  div127 a = q + ((4129 r) >> 19)

We prove `div127 a = a / 127` for `0 ≤ a < 2^63`: `r` is the sum of the base-128 digits of `a` below the top one,
so `0 ≤ r ≤ 9 · 127 = 1143`, and `(4129 r) >> 19 = r / 127` for `0 ≤ r < 4096`. And a cheaper variant that keeps the
int32 saturation of `dw_conv`'s output: 5 terms suffice when the result is clamped to `2^31 - 1`.
-/
import TernaryProofs.Rshr

namespace Ternary

open Finset BigOperators

/-- The sum of the first `n` floor shifts by multiples of 7: `Σ_{k=1}^{n} a / 2^(7k)`. -/
def q127 (a : ℤ) (n : ℕ) : ℤ := ∑ k ∈ range n, a / 2 ^ (7 * (k + 1))

/-- examples/hybrid_int_kernels.tern:73-82 (`s` from 7 while `s < 64`: k = 1..9). -/
def div127 (a : ℤ) : ℤ := q127 a 9 + (a - 127 * q127 a 9) * 4129 / 2 ^ 19

/-- Telescoping: `a = 127 Σ_{k=1}^{n} ⌊a/128^k⌋ + Σ_{k<n} (⌊a/128^k⌋ mod 128) + ⌊a/128^n⌋`. -/
theorem div127_telescope (a : ℤ) (n : ℕ) :
    a = 127 * q127 a n + (∑ k ∈ range n, (a / 2 ^ (7 * k)) % 128) + a / 2 ^ (7 * n) := by
  induction n with
  | zero => simp [q127]
  | succ n ih =>
    unfold q127 at *
    rw [sum_range_succ, sum_range_succ]
    have e : a / 2 ^ (7 * (n + 1)) = a / 2 ^ (7 * n) / 128 := by
      rw [Int.ediv_ediv_of_nonneg (by positivity)]; congr 1; rw [mul_add, pow_add]; norm_num
    have := Int.emod_add_mul_ediv (a / 2 ^ (7 * n)) 128
    rw [show 7 * (n + 1) = 7 * (n + 1) from rfl, e]
    linarith

theorem digit_sum_bounds (a : ℤ) (n : ℕ) :
    0 ≤ ∑ k ∈ range n, (a / 2 ^ (7 * k)) % 128 ∧ ∑ k ∈ range n, (a / 2 ^ (7 * k)) % 128 ≤ 127 * n := by
  constructor
  · exact sum_nonneg fun k _ => Int.emod_nonneg _ (by norm_num)
  · have := sum_le_sum (s := range n) (fun k _ => (show (a / 2 ^ (7 * k)) % 128 ≤ 127 by
      have := Int.emod_lt_of_pos (a / 2 ^ (7 * k)) (by norm_num : (0:ℤ) < 128); omega))
    simpa [mul_comm] using this

/-- The remainder after the 9 shifts: `0 ≤ a - 127 q ≤ 1143` for `0 ≤ a < 2^63`. -/
theorem div127_rem {a : ℤ} (h0 : 0 ≤ a) (h1 : a < 2 ^ 63) :
    0 ≤ a - 127 * q127 a 9 ∧ a - 127 * q127 a 9 ≤ 1143 := by
  have t := div127_telescope a 9
  have d := digit_sum_bounds a 9
  have : a / 2 ^ (7 * 9) = 0 := Int.ediv_eq_zero_of_lt h0 (by norm_num; linarith)
  constructor <;> push_cast at d <;> linarith

/-- `(4129 r) >> 19 = r / 127` for `0 ≤ r < 4096` (checked over all 4096 values). -/
theorem mul4129_shift : ∀ r : ℕ, r < 4096 → r * 4129 / 2 ^ 19 = r / 127 := by decide +kernel

theorem mul4129_shift_int {r : ℤ} (h0 : 0 ≤ r) (h1 : r < 4096) : r * 4129 / 2 ^ 19 = r / 127 := by
  obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le h0
  have := mul4129_shift n (by omega)
  exact_mod_cast this

/-- **div127_eq**: `div127 a = a / 127` for every `0 ≤ a < 2^63` (the kernel's precondition; `a < 0` is its
gpu_fail(3)). -/
theorem div127_eq {a : ℤ} (h0 : 0 ≤ a) (h1 : a < 2 ^ 63) : div127 a = a / 127 := by
  obtain ⟨r0, r1⟩ := div127_rem h0 h1
  unfold div127
  rw [mul4129_shift_int r0 (by linarith)]
  have : a = (a - 127 * q127 a 9) + q127 a 9 * 127 := by ring
  conv_rhs => rw [this, Int.add_mul_ediv_right _ _ (by norm_num)]
  ring

/-! ### Fewer terms under the int32 saturation -/

/-- The 5-term variant: `q5 = Σ_{k=1}^{5} a / 2^(7k)` and the same final step, with an explicit cap. -/
def div127c (a : ℤ) : ℤ :=
  if a ≥ 127 * 2 ^ 31 then 2 ^ 31 - 1 else q127 a 5 + (a - 127 * q127 a 5) * 4129 / 2 ^ 19

/-- **div127c_clamp**: for every `a ≥ 0`, `min(div127c a, 2^31 - 1) = min(a / 127, 2^31 - 1)`: under the int32
clamp of `dw_conv` / `dw_convg` (`clamp(q, ±(2^31 - 1))`, q ≥ 0 here) five shift-adds and one compare replace nine
shift-adds, with every output integer unchanged. -/
theorem div127c_clamp {a : ℤ} (h0 : 0 ≤ a) :
    min (div127c a) (2 ^ 31 - 1) = min (a / 127) (2 ^ 31 - 1) := by
  unfold div127c
  split_ifs with hbig
  · have : 2 ^ 31 ≤ a / 127 := by rw [Int.le_ediv_iff_mul_le (by norm_num)]; linarith
    simp only [min_self]; rw [min_eq_right (by linarith)]
  · push_neg at hbig
    have t := div127_telescope a 5
    have d := digit_sum_bounds a 5
    have : a / 2 ^ (7 * 5) < 8 := by
      rw [Int.ediv_lt_iff_lt_mul (by norm_num)]; norm_num at hbig ⊢; linarith
    have : 0 ≤ a / 2 ^ (7 * 5) := Int.ediv_nonneg h0 (by norm_num)
    have r0 : 0 ≤ a - 127 * q127 a 5 := by push_cast at d; linarith
    have r1 : a - 127 * q127 a 5 < 4096 := by push_cast at d; linarith
    rw [mul4129_shift_int r0 r1]
    have : a = (a - 127 * q127 a 5) + q127 a 5 * 127 := by ring
    conv_rhs => rw [this, Int.add_mul_ediv_right _ _ (by norm_num)]
    ring_nf

/-- The spec's `rdivs(z, 127) = sign(z) ((|z| + 63) // 127)` (tern/intref_bwd.py:54-58) as the kernels compute it:
`sgn(z) div127(|z| + 63)`, exact for `|z| < 2^63 - 63`. -/
theorem rdivs127_eq {z : ℤ} (h : |z| < 2 ^ 63 - 63) :
    SignType.sign z * div127 (|z| + 63) = SignType.sign z * ((|z| + 63) / 127) := by
  rw [div127_eq (by positivity) (by linarith)]

end Ternary
