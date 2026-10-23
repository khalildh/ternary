/-
T1. The rounding shift `rshr` (round half up): bounds, monotonicity, its value as a rounding, composition, the
exact split shift of a sum (`rshr_sum`), the int8 copy of an int16 master, and its int64 transcription.

Sources: tern/intref.py:88-93 (`rshr`), tern/intref_hybrid.py:771-779 (`rshr_sum`), tern/intref_hybrid.py:443-445
(`w8`), examples/hybrid_int_kernels.tern:21-24 (the GPU `rshr`).
-/
import TernaryProofs.Basic

namespace Ternary

theorem two_pow_pos' (s : ℕ) : (0 : ℤ) < 2 ^ s := pow_pos (by norm_num) s

theorem rshr_zero_shift (v : ℤ) : rshr v 0 = v := by simp [rshr]

theorem rshr_pos {s : ℕ} (hs : 1 ≤ s) (v : ℤ) : rshr v s = (v + 2 ^ (s - 1)) / 2 ^ s := by
  simp [rshr, show s ≠ 0 by omega]

/-- The shift form used by the code: `(v + 2^(s-1)) >>> s`. -/
theorem rshr_eq_shiftRight {s : ℕ} (hs : 1 ≤ s) (v : ℤ) : rshr v s = (v + 2 ^ (s - 1)) >>> s := by
  rw [rshr_pos hs, Int.shiftRight_eq_div_pow]; norm_cast

/-- `2^s = 2 * 2^(s-1)` for `s ≥ 1`. -/
theorem two_pow_eq_two_mul {s : ℕ} (hs : 1 ≤ s) : (2 : ℤ) ^ s = 2 * 2 ^ (s - 1) := by
  rw [← pow_succ']; congr 1; omega

/-- **rshr_spec**: `r = rshr v s` is the unique integer with `2^s r - 2^(s-1) ≤ v < 2^s r + 2^(s-1)`. -/
theorem rshr_spec {s : ℕ} (hs : 1 ≤ s) (v : ℤ) :
    2 ^ s * rshr v s ≤ v + 2 ^ (s - 1) ∧ v + 2 ^ (s - 1) < 2 ^ s * (rshr v s + 1) := by
  rw [rshr_pos hs]
  have hp := two_pow_pos' s
  constructor
  · exact Int.mul_ediv_self_le hp.ne'
  · have := Int.lt_ediv_add_one_mul_self (v + 2 ^ (s - 1)) hp; linarith

/-- The error of the rounding: `-2^(s-1) < 2^s rshr v s - v ≤ 2^(s-1)`, i.e. `|rshr v s - v / 2^s| ≤ 1/2`. -/
theorem rshr_err {s : ℕ} (hs : 1 ≤ s) (v : ℤ) :
    -2 ^ (s - 1) < 2 ^ s * rshr v s - v ∧ 2 ^ s * rshr v s - v ≤ 2 ^ (s - 1) := by
  have h := rshr_spec hs v; have h2 := two_pow_eq_two_mul hs
  constructor <;> nlinarith [h.1, h.2]

/-- **rshr_eq_round** (paper item 1): `rshr v s = ⌊v / 2^s + 1/2⌋` over the reals. -/
theorem rshr_eq_round (v : ℤ) (s : ℕ) : (rshr v s : ℤ) = ⌊(v : ℝ) / 2 ^ s + 1 / 2⌋ := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · simp only [rshr_zero_shift, pow_zero, div_one]
    rw [eq_comm, Int.floor_eq_iff]; constructor <;> linarith
  · have h := rshr_spec hs v
    have h2 := two_pow_eq_two_mul hs
    rw [eq_comm, Int.floor_eq_iff]
    have hp : (0 : ℝ) < 2 ^ s := by positivity
    have h2r : (2 : ℝ) ^ s = 2 * 2 ^ (s - 1) := by exact_mod_cast h2
    have a1 : ((2 ^ s * rshr v s : ℤ) : ℝ) ≤ ((v + 2 ^ (s - 1) : ℤ) : ℝ) := by exact_mod_cast h.1
    have a2 : ((v + 2 ^ (s - 1) : ℤ) : ℝ) < ((2 ^ s * (rshr v s + 1) : ℤ) : ℝ) := by exact_mod_cast h.2
    push_cast at a1 a2
    have e : (v : ℝ) / 2 ^ s + 1 / 2 = ((v : ℝ) + 2 ^ (s - 1)) / 2 ^ s := by
      rw [h2r]; field_simp
    rw [e]
    constructor
    · rw [le_div_iff₀ hp]; linarith
    · rw [div_lt_iff₀ hp]; linarith

/-- `|rshr v s - v / 2^s| ≤ 1/2`. -/
theorem rshr_abs_err_real (v : ℤ) (s : ℕ) : |(rshr v s : ℝ) - (v : ℝ) / 2 ^ s| ≤ 1 / 2 := by
  have := rshr_eq_round v s
  have hf := Int.floor_le ((v : ℝ) / 2 ^ s + 1 / 2)
  have hl := Int.lt_floor_add_one ((v : ℝ) / 2 ^ s + 1 / 2)
  rw [← this] at hf hl
  rw [abs_le]; constructor <;> linarith

/-- **rshr_mono**: `rshr` is monotone in `v`. -/
theorem rshr_mono {v w : ℤ} (h : v ≤ w) (s : ℕ) : rshr v s ≤ rshr w s := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · simpa [rshr_zero_shift] using h
  · rw [rshr_pos hs, rshr_pos hs]; exact Int.ediv_le_ediv (two_pow_pos' s) (by linarith)

theorem rshr_zero (s : ℕ) : rshr 0 s = 0 := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · simp [rshr]
  · rw [rshr_pos hs, zero_add]
    exact Int.ediv_eq_zero_of_lt (by positivity) (by
      have := two_pow_eq_two_mul hs; have := two_pow_pos' (s - 1); linarith)

/-- Shifting an exact multiple: `rshr (k 2^s) s = k`. -/
theorem rshr_mul_pow (k : ℤ) (s : ℕ) : rshr (k * 2 ^ s) s = k := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · simp [rshr]
  · rw [rshr_pos hs, add_comm, Int.add_mul_ediv_right _ _ (two_pow_pos' s).ne']
    rw [Int.ediv_eq_zero_of_lt (by positivity) (by
      have := two_pow_eq_two_mul hs; have := two_pow_pos' (s - 1); linarith), zero_add]

/-- Size of the result: `|v| ≤ B → |rshr v s| ≤ B / 2^s + 1` (floor division). -/
theorem abs_rshr_le {v B : ℤ} (s : ℕ) (h : |v| ≤ B) : |rshr v s| ≤ B / 2 ^ s + 1 := by
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · simp [rshr]; linarith
  · obtain ⟨h1, h2⟩ := rshr_spec hs v
    have hM := two_pow_pos' s
    have hh := two_pow_eq_two_mul hs
    have hh0 := two_pow_pos' (s - 1)
    set M : ℤ := 2 ^ s
    set r := rshr v s
    set q := B / M
    have q1 : M * q ≤ B := Int.mul_ediv_self_le hM.ne'
    have q2 : B < M * (q + 1) := by have := Int.lt_ediv_add_one_mul_self B hM; linarith
    rw [abs_le] at h ⊢
    constructor
    · have : M * (-(q + 1)) < M * (r + 1) := by nlinarith
      have := lt_of_mul_lt_mul_left this hM.le; linarith
    · have : M * r < M * (q + 2) := by nlinarith
      have := lt_of_mul_lt_mul_left this hM.le; linarith

/-! ### Composition -/

/-- **rshr_rshr**: two rounding shifts are one rounding shift of a biased value:
`rshr (rshr x a) b = rshr (x + 2^(a-1)) (a + b)` (`a, b ≥ 1`). So they can always be fused into one add of the
constant `2^(a-1) + 2^(a+b-1)` and one shift by `a + b`. -/
theorem rshr_rshr {a b : ℕ} (ha : 1 ≤ a) (hb : 1 ≤ b) (x : ℤ) :
    rshr (rshr x a) b = rshr (x + 2 ^ (a - 1)) (a + b) := by
  rw [rshr_pos ha, rshr_pos hb, rshr_pos (by omega)]
  have hA := two_pow_pos' a
  rw [← Int.add_mul_ediv_right _ _ hA.ne', Int.ediv_ediv_of_nonneg hA.le, ← pow_add]
  congr 1
  · rw [show b - 1 + a = a + b - 1 by omega]
  · rw [← pow_add]

/-- Floor division with a small bias: `(y + h) / M = y / M ↔ y % M + h < M` (`0 ≤ h`, `0 < M`). -/
theorem ediv_add_eq_iff {y h M : ℤ} (hM : 0 < M) (hh : 0 ≤ h) :
    (y + h) / M = y / M ↔ y % M + h < M := by
  have e := Int.emod_add_mul_ediv y M
  have r0 := Int.emod_nonneg y hM.ne'
  have r1 := Int.emod_lt_of_pos y hM
  have key : y + h = (y % M + h) + (y / M) * M := by linarith
  rw [key, Int.add_mul_ediv_right _ _ hM.ne']
  constructor
  · intro hq
    have : (y % M + h) / M = 0 := by linarith
    by_contra hc; push_neg at hc
    have : 1 ≤ (y % M + h) / M := by
      rw [Int.le_ediv_iff_mul_le hM]; linarith
    linarith
  · intro hl; rw [Int.ediv_eq_zero_of_lt (by linarith) hl]; ring

/-- **rshr_rshr_eq_iff**: double rounding equals single rounding exactly when the first rounding's bias does not
carry into the next multiple: `rshr (rshr x a) b = rshr x (a+b) ↔ (x + 2^(a+b-1)) % 2^(a+b) + 2^(a-1) < 2^(a+b)`. -/
theorem rshr_rshr_eq_iff {a b : ℕ} (ha : 1 ≤ a) (hb : 1 ≤ b) (x : ℤ) :
    rshr (rshr x a) b = rshr x (a + b) ↔
      (x + 2 ^ (a + b - 1)) % 2 ^ (a + b) + 2 ^ (a - 1) < 2 ^ (a + b) := by
  rw [rshr_rshr ha hb, rshr_pos (by omega), rshr_pos (by omega)]
  rw [show x + 2 ^ (a - 1) + 2 ^ (a + b - 1) = (x + 2 ^ (a + b - 1)) + 2 ^ (a - 1) by ring]
  exact ediv_add_eq_iff (two_pow_pos' _) (two_pow_pos' _).le

/-- Double rounding is never below single rounding and at most one above. -/
theorem rshr_rshr_bounds {a b : ℕ} (ha : 1 ≤ a) (hb : 1 ≤ b) (x : ℤ) :
    rshr x (a + b) ≤ rshr (rshr x a) b ∧ rshr (rshr x a) b ≤ rshr x (a + b) + 1 := by
  rw [rshr_rshr ha hb, rshr_pos (by omega), rshr_pos (by omega)]
  have hM := two_pow_pos' (a + b)
  have hle : (2:ℤ) ^ (a - 1) ≤ 2 ^ (a + b) := pow_le_pow_right₀ (by norm_num) (by omega)
  set y := x + 2 ^ (a + b - 1)
  rw [show x + 2 ^ (a - 1) + 2 ^ (a + b - 1) = y + 2 ^ (a - 1) by simp [y]; ring]
  constructor
  · exact Int.ediv_le_ediv hM (by linarith [two_pow_pos' (a - 1)])
  · have : (y + 2 ^ (a - 1)) / 2 ^ (a + b) ≤ (y + 2 ^ (a + b)) / 2 ^ (a + b) :=
      Int.ediv_le_ediv hM (by linarith)
    rw [show y + 2 ^ (a + b) = y + 1 * 2 ^ (a + b) by ring, Int.add_mul_ediv_right _ _ hM.ne'] at this
    exact this

/-- Two shifts that never fuse: `rshr (rshr 1 1) 1 = 1` but `rshr 1 2 = 0`. -/
theorem rshr_rshr_ne_example : rshr (rshr 1 1) 1 = 1 ∧ rshr 1 2 = 0 := by decide

/-- Floor shifts compose exactly (what `rshr_sum`'s high parts use): `(x / 2^a) / 2^b = x / 2^(a+b)`. -/
theorem floor_shift_shift (x : ℤ) (a b : ℕ) : x / 2 ^ a / 2 ^ b = x / 2 ^ (a + b) := by
  rw [Int.ediv_ediv_of_nonneg (two_pow_pos' a).le, ← pow_add]

/-! ### The exact split shift of a sum -/

theorem sum_split (s : ℕ) (P : List ℤ) :
    P.sum = 2 ^ s * (P.map (· / 2 ^ s)).sum + (P.map (· % 2 ^ s)).sum := by
  induction P with
  | nil => simp
  | cons p P ih =>
    simp only [List.sum_cons, List.map_cons]
    have := Int.emod_add_mul_ediv p (2 ^ s)
    rw [ih]; linarith

/-- **rshr_sum** (tern/intref_hybrid.py:771-779, paper Lemma 2.7): the rounding shift of a sum of parts, computed from
the parts' floor shifts and their low bits:
`rshr (Σ P_b) s = Σ (P_b >> s) + (Σ (P_b mod 2^s) + 2^(s-1)) >> s`. Exact for any parts (no bound on the sum).
(Python's `p & (2^s - 1)` on two's complement is the non-negative remainder `p mod 2^s`.) -/
theorem rshr_sum {s : ℕ} (hs : 1 ≤ s) (P : List ℤ) :
    rshr P.sum s = (P.map (· / 2 ^ s)).sum + ((P.map (· % 2 ^ s)).sum + 2 ^ (s - 1)) / 2 ^ s := by
  rw [rshr_pos hs, sum_split s P]
  rw [show 2 ^ s * (P.map (· / 2 ^ s)).sum + (P.map (· % 2 ^ s)).sum + 2 ^ (s - 1)
      = ((P.map (· % 2 ^ s)).sum + 2 ^ (s - 1)) + (P.map (· / 2 ^ s)).sum * 2 ^ s by ring]
  rw [Int.add_mul_ediv_right _ _ (two_pow_pos' s).ne', add_comm]

/-- int64 headroom of `rshr_sum` with `n` parts of `|P_b| < 2^62`: each high part is below `2^(62-s)` in
magnitude and each low part in `[0, 2^s)`, so both running sums fit int64 when `n 2^(62-s) ≤ 2^62` and
`n 2^s + 2^(s-1) < 2^63` (colsum_dk: s = 12, n ≤ 8 blocks at T = 8192). -/
theorem rshr_sum_parts_bound {s : ℕ} (hs : 1 ≤ s) (hs2 : s ≤ 62) (p : ℤ) (hp : |p| < 2 ^ 62) :
    |p / 2 ^ s| ≤ 2 ^ (62 - s) ∧ 0 ≤ p % 2 ^ s ∧ p % 2 ^ s < 2 ^ s := by
  have hM := two_pow_pos' s
  refine ⟨?_, Int.emod_nonneg _ hM.ne', Int.emod_lt_of_pos _ hM⟩
  have e : (2 : ℤ) ^ 62 = 2 ^ (62 - s) * 2 ^ s := by rw [← pow_add]; congr 1; omega
  rw [abs_le]; rw [abs_lt] at hp
  constructor
  · rw [Int.le_ediv_iff_mul_le hM]; nlinarith
  · have := Int.ediv_le_ediv hM (le_of_lt hp.2)
    rw [e, Int.mul_ediv_cancel _ hM.ne'] at this; linarith

/-! ### The int8 copy of an int16 master -/

/-- `w8 = rshr(P, 8)` of a master with `|P| ≤ 32512` (QMAX16 = 127 · 256) is in `[-127, 127]`
(tern/intref_hybrid.py:443-445, 112). -/
theorem w8_bound {P : ℤ} (h : |P| ≤ 32512) : |rshr P 8| ≤ 127 := by
  rw [rshr_pos (by norm_num)]; norm_num; rw [abs_le] at h ⊢; omega

/-- The bound is attained: `rshr(±32512, 8) = ±127`. -/
theorem w8_extreme : rshr 32512 8 = 127 ∧ rshr (-32512) 8 = -127 := by decide

/-! ### int64 transcription -/

/-- The GPU's `rshr` on int64 (`bit_shr(v + bit_shl(1, s - 1), s)`, examples/hybrid_int_kernels.tern:21-24) wraps
the biased value to 64 bits before the arithmetic shift; whenever `v + 2^(s-1)` fits int64 it equals the spec. -/
def rshr64 (v : ℤ) (s : ℕ) : ℤ := if s = 0 then v else wrap 64 (v + 2 ^ (s - 1)) / 2 ^ s

theorem rshr64_eq {v : ℤ} {s : ℕ} (h : InI64 (v + 2 ^ (s - 1))) : rshr64 v s = rshr v s := by
  unfold rshr64 rshr; split_ifs
  · rfl
  · rw [wrap_eq_self (by norm_num) h]

end Ternary
