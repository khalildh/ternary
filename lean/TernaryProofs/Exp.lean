/-
T4 (part 1). The integer exponential `iexp` (tern/intref.py:190-198) and its GPU transcription in 32-bit arithmetic
(examples/hybrid_int_kernels.tern:168-178): output range, the exact zero threshold, and bit-equality of the GPU
version with the spec for every input.
-/
import TernaryProofs.Rshr

namespace Ternary

/-- `LN2_S = round(ln 2 · 2^16)` (tern/intref.py:62). -/
def LN2_S : ℤ := 45426
/-- `EXP_COEFFS` (tern/intref.py:83), highest degree first. -/
def C0 : ℤ := 127494503
def C1 : ℤ := 515997870
def C2 : ℤ := 1070942615
def C3 : ℤ := 1073682383

/-- The cubic in Horner form on the reduced argument `r ∈ (-ln 2, 0]` (Q16), tern/intref.py:195-197. -/
def ipoly (r : ℤ) : ℤ :=
  let y1 := rshr (C0 * r) 16 + C1
  let y2 := rshr (y1 * r) 16 + C2
  rshr (y2 * r) 16 + C3

/-- `iexp(d)` for `d ≤ 0`: `z = (-d) // LN2_S`, `r = d + z LN2_S`, `poly(r) >> z` rounded, and 0 for `z > 40`
(tern/intref.py:190-198). -/
def iexp (d : ℤ) : ℤ :=
  let z := (-d) / LN2_S
  let r := d + z * LN2_S
  if z > 40 then 0 else rshr (ipoly r) z.toNat

/-- The reduced argument is in `(-LN2_S, 0]`. -/
theorem iexp_r_range {d : ℤ} (_hd : d ≤ 0) :
    -LN2_S < d + (-d) / LN2_S * LN2_S ∧ d + (-d) / LN2_S * LN2_S ≤ 0 := by
  unfold LN2_S; omega

/-- Bounds of the Horner steps on `r ∈ [-45425, 0]`: all three stay positive and below `2^31` (int32). -/
theorem ipoly_steps {r : ℤ} (h1 : -45425 ≤ r) (h2 : r ≤ 0) :
    let y1 := rshr (C0 * r) 16 + C1
    let y2 := rshr (y1 * r) 16 + C2
    let y3 := rshr (y2 * r) 16 + C3
    (427627542 ≤ y1 ∧ y1 ≤ C1) ∧ (713288757 ≤ y2 ∧ y2 ≤ C2) ∧ (331379400 ≤ y3 ∧ y3 ≤ C3) := by
  intro y1 y2 y3
  have m1 : rshr (C0 * -45425) 16 ≤ rshr (C0 * r) 16 := rshr_mono (by unfold C0; nlinarith) _
  have m1' : rshr (C0 * r) 16 ≤ rshr 0 16 := rshr_mono (by unfold C0; nlinarith) _
  rw [rshr_zero] at m1'
  have e1 : rshr (C0 * -45425) 16 = -88370328 := by unfold C0; decide
  have hy1 : 427627542 ≤ y1 ∧ y1 ≤ C1 := by unfold C1 at *; simp only [y1]; unfold C1; omega
  have m2 : rshr (C1 * -45425) 16 ≤ rshr (y1 * r) 16 := rshr_mono (by unfold C1 at hy1 ⊢; nlinarith) _
  have m2' : rshr (y1 * r) 16 ≤ rshr 0 16 := rshr_mono (by nlinarith) _
  rw [rshr_zero] at m2'
  have e2 : rshr (C1 * -45425) 16 = -357653858 := by unfold C1; decide
  have hy2 : 713288757 ≤ y2 ∧ y2 ≤ C2 := by simp only [y2]; unfold C2; omega
  have m3 : rshr (C2 * -45425) 16 ≤ rshr (y2 * r) 16 := rshr_mono (by unfold C2 at hy2 ⊢; nlinarith) _
  have m3' : rshr (y2 * r) 16 ≤ rshr 0 16 := rshr_mono (by nlinarith) _
  rw [rshr_zero] at m3'
  have e3 : rshr (C2 * -45425) 16 = -742302983 := by unfold C2; decide
  have hy3 : 331379400 ≤ y3 ∧ y3 ≤ C3 := by simp only [y3]; unfold C3; omega
  exact ⟨hy1, hy2, hy3⟩

theorem ipoly_range {r : ℤ} (h1 : -45425 ≤ r) (h2 : r ≤ 0) : 331379400 ≤ ipoly r ∧ ipoly r ≤ C3 :=
  (ipoly_steps h1 h2).2.2

/-- A rounding shift of a non-negative value does not exceed it. -/
theorem rshr_le_self {y : ℤ} (hy : 0 ≤ y) (z : ℕ) : rshr y z ≤ y := by
  rcases Nat.eq_zero_or_pos z with h0 | hz
  · rw [h0, rshr_zero_shift]
  · obtain ⟨_, h2⟩ := rshr_spec hz y
    have hh := two_pow_eq_two_mul hz
    have hp := two_pow_pos' (z - 1)
    by_contra hc; push_neg at hc
    have : (2:ℤ) ^ z * (y + 1) ≤ 2 ^ z * rshr y z := by nlinarith
    nlinarith

/-- `iexp(0) = 1073682383 = 2^30 - 59441` (not `2^30`): a softmax row's sum is at least this, not `2^30`
(the comment "S >= 2^30" at tern/intref.py:210 is off by 59441). -/
theorem iexp_zero : iexp 0 = 1073682383 := by decide

/-- **iexp_range**: for `d ≤ 0`, `0 ≤ iexp d ≤ 1073682383 < 2^30`. So an exp fits int32 (the softmax kernel keeps
them in its int32 `P`, examples/hybrid_int_kernels.tern:738-745) and `e << 15 < 2^45`. -/
theorem iexp_range {d : ℤ} (hd : d ≤ 0) : 0 ≤ iexp d ∧ iexp d ≤ C3 := by
  obtain ⟨hr1, hr2⟩ := iexp_r_range hd
  obtain ⟨hp1, hp2⟩ := ipoly_range (r := d + (-d) / LN2_S * LN2_S) (by unfold LN2_S at *; omega) hr2
  unfold iexp
  simp only
  split_ifs with hz
  · exact ⟨le_refl 0, by unfold C3; norm_num⟩
  · set z := ((-d) / LN2_S).toNat
    set y := ipoly (d + (-d) / LN2_S * LN2_S)
    constructor
    · have := rshr_mono (show (0:ℤ) ≤ y by unfold C3 at *; omega) z
      rwa [rshr_zero] at this
    · rcases Nat.eq_zero_or_pos z with h0 | hz0
      · rw [h0, rshr_zero_shift]; exact hp2
      · exact rshr_le_self (by unfold C3 at *; omega) z |>.trans hp2

/-- `rshr y z = 0` when `0 ≤ y < 2^(z-1)`. -/
theorem rshr_eq_zero_of_lt {y : ℤ} {z : ℕ} (hz : 1 ≤ z) (h0 : 0 ≤ y) (h1 : y < 2 ^ (z - 1)) : rshr y z = 0 := by
  rw [rshr_pos hz]; apply Int.ediv_eq_zero_of_lt (by positivity)
  have := two_pow_eq_two_mul hz; linarith

/-- **iexp_eq_zero**: `iexp d = 0` once `-d ≥ 31 LN2_S = 1408206` (Q16: a score more than 21.49 below the row max).
The GPU's early exit at `-d ≥ 1862466 = 41 LN2_S` (z > 40) may be lowered to 1408206 without changing a value. -/
theorem iexp_eq_zero {d : ℤ} (h : d ≤ -1408206) : iexp d = 0 := by
  have hd : d ≤ 0 := by omega
  obtain ⟨hr1, hr2⟩ := iexp_r_range hd
  obtain ⟨hp1, hp2⟩ := ipoly_range (r := d + (-d) / LN2_S * LN2_S) (by unfold LN2_S at *; omega) hr2
  unfold iexp; simp only
  split_ifs with hz
  · rfl
  · have hz31 : 31 ≤ (-d) / LN2_S := by unfold LN2_S; omega
    have hzn : 31 ≤ ((-d) / LN2_S).toNat := by omega
    apply rshr_eq_zero_of_lt (by omega) (by unfold C3 at *; omega)
    have : (2:ℤ) ^ 30 ≤ 2 ^ (((-d) / LN2_S).toNat - 1) := pow_le_pow_right₀ (by norm_num) (by omega)
    unfold C3 at hp2; linarith

/-- iexp is positive while `-d < 30 LN2_S` (z ≤ 29): the polynomial is at least `331379400 ≥ 2^28`. -/
theorem iexp_pos {d : ℤ} (hd : d ≤ 0) (h : -d < 1362780) : 0 < iexp d := by
  obtain ⟨hr1, hr2⟩ := iexp_r_range hd
  obtain ⟨hp1, hp2⟩ := ipoly_range (r := d + (-d) / LN2_S * LN2_S) (by unfold LN2_S at *; omega) hr2
  unfold iexp; simp only
  have hz : (-d) / LN2_S ≤ 29 := by unfold LN2_S; omega
  rw [if_neg (by omega)]
  set z := ((-d) / LN2_S).toNat
  have hz' : z ≤ 29 := by omega
  rcases Nat.eq_zero_or_pos z with h0 | hz0
  · rw [h0, rshr_zero_shift]; linarith
  · obtain ⟨h1, _⟩ := rshr_err hz0 (ipoly (d + (-d) / LN2_S * LN2_S))
    have : (2:ℤ) ^ z ≤ 2 ^ 29 := pow_le_pow_right₀ (by norm_num) hz'
    have : (2:ℤ) ^ (z - 1) ≤ 2 ^ 28 := pow_le_pow_right₀ (by norm_num) (by omega)
    by_contra hc; push_neg at hc
    have : (2:ℤ) ^ z * rshr (ipoly (d + (-d) / LN2_S * LN2_S)) z ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (by positivity) hc
    linarith

/-! ### The GPU's 32-bit iexp -/

/-- examples/hybrid_int_kernels.tern:168-178, transcribed with its widths: `nd`, `z`, `r` and the `y`'s int32
(`int32(.)` casts and int32 adds wrap: `wrap 32`), the products `C r`, `y r` int64 (`wrap 64`), the shifts the
int64 `rshr` (`rshr64`). The early exit `-d >= 1862466` and `d > 0` (gpu_fail) as in the code. -/
def iexpGpu (d : ℤ) : ℤ :=
  if 1862466 ≤ -d then 0 else
  let nd := wrap 32 (-d)
  let z := nd / 45426
  let r := wrap 32 (z * 45426 - nd)
  let y1 := wrap 32 (wrap 32 (rshr64 (wrap 64 (C0 * r)) 16) + C1)
  let y2 := wrap 32 (wrap 32 (rshr64 (wrap 64 (y1 * r)) 16) + C2)
  let y3 := wrap 32 (wrap 32 (rshr64 (wrap 64 (y2 * r)) 16) + C3)
  rshr64 y3 z.toNat

theorem inW_of_bounds {w : ℕ} {x lo hi : ℤ} (h1 : lo ≤ x) (h2 : x ≤ hi) (hl : -2 ^ (w - 1) ≤ lo)
    (hh : hi < 2 ^ (w - 1)) : InW w x := ⟨by linarith, by linarith⟩

/-- **iexpGpu_eq**: the GPU's 32-bit `iexp` equals the spec on every `d ≤ 0`: no int32 cast or add wraps, no int64
product or shift overflows. (This verifies the kernel comment "every intermediate fits in int32".) -/
theorem iexpGpu_eq {d : ℤ} (hd : d ≤ 0) : iexpGpu d = iexp d := by
  unfold iexpGpu
  split_ifs with hbig
  · rw [iexp_eq_zero (by omega)]
  · simp only
    have hnd : wrap 32 (-d) = -d := wrap_eq_self (by norm_num) (inW_of_bounds (lo := 0) (hi := 1862466)
      (by omega) (by omega) (by norm_num) (by norm_num))
    rw [hnd]
    obtain ⟨hr1, hr2⟩ := iexp_r_range hd
    have hzr : (-d) / 45426 * 45426 - -d = d + (-d) / LN2_S * LN2_S := by unfold LN2_S; ring
    have hr : wrap 32 ((-d) / 45426 * 45426 - -d) = d + (-d) / LN2_S * LN2_S := by
      rw [hzr]; exact wrap_eq_self (by norm_num) (inW_of_bounds (lo := -45426) (hi := 0)
        (by unfold LN2_S at *; omega) hr2 (by norm_num) (by norm_num))
    rw [hr]
    set r := d + (-d) / LN2_S * LN2_S with hrdef
    have hr1' : -45425 ≤ r := by unfold LN2_S at hr1; omega
    have i64 : ∀ x : ℤ, -2 ^ 50 ≤ x → x ≤ 2 ^ 50 → wrap 64 x = x := fun x a b =>
      wrap_eq_self (by norm_num) (inW_of_bounds a b (by norm_num) (by norm_num))
    have r64 : ∀ x : ℤ, -2 ^ 50 ≤ x → x ≤ 2 ^ 50 → rshr64 x 16 = rshr x 16 := fun x a b =>
      rshr64_eq (inW_of_bounds (lo := -2 ^ 50) (hi := 2 ^ 50 + 2 ^ 15) (by norm_num; linarith) (by norm_num; linarith)
        (by norm_num) (by norm_num))
    have i32 : ∀ x : ℤ, -2 ^ 31 ≤ x → x < 2 ^ 31 → wrap 32 x = x := fun x a b =>
      wrap_eq_self (by norm_num) ⟨by norm_num at a ⊢; linarith, by norm_num at b ⊢; linarith⟩
    -- step 1
    have p1a : -2 ^ 50 ≤ C0 * r := by unfold C0; nlinarith
    have p1b : C0 * r ≤ 2 ^ 50 := by unfold C0; nlinarith
    have m1 : rshr (C0 * -45425) 16 ≤ rshr (C0 * r) 16 := rshr_mono (by unfold C0; nlinarith) _
    have m1' : rshr (C0 * r) 16 ≤ rshr 0 16 := rshr_mono (by unfold C0; nlinarith) _
    rw [rshr_zero] at m1'
    have e1 : rshr (C0 * -45425) 16 = -88370328 := by unfold C0; decide
    rw [i64 _ p1a p1b, r64 _ p1a p1b, i32 (rshr (C0 * r) 16) (by omega) (by omega),
      i32 (rshr (C0 * r) 16 + C1) (by unfold C1; omega) (by unfold C1; omega)]
    set y1 := rshr (C0 * r) 16 + C1
    have hy1 : 427627542 ≤ y1 ∧ y1 ≤ C1 := by simp only [y1]; unfold C1; omega
    -- step 2
    have p2a : -2 ^ 50 ≤ y1 * r := by unfold C1 at hy1; nlinarith
    have p2b : y1 * r ≤ 2 ^ 50 := by unfold C1 at hy1; nlinarith
    have m2 : rshr (C1 * -45425) 16 ≤ rshr (y1 * r) 16 := rshr_mono (by unfold C1 at hy1 ⊢; nlinarith) _
    have m2' : rshr (y1 * r) 16 ≤ rshr 0 16 := rshr_mono (by nlinarith) _
    rw [rshr_zero] at m2'
    have e2 : rshr (C1 * -45425) 16 = -357653858 := by unfold C1; decide
    rw [i64 _ p2a p2b, r64 _ p2a p2b, i32 (rshr (y1 * r) 16) (by omega) (by omega),
      i32 (rshr (y1 * r) 16 + C2) (by unfold C2; omega) (by unfold C2; omega)]
    set y2 := rshr (y1 * r) 16 + C2
    have hy2 : 713288757 ≤ y2 ∧ y2 ≤ C2 := by simp only [y2]; unfold C2; omega
    -- step 3
    have p3a : -2 ^ 50 ≤ y2 * r := by unfold C2 at hy2; nlinarith
    have p3b : y2 * r ≤ 2 ^ 50 := by unfold C2 at hy2; nlinarith
    have m3 : rshr (C2 * -45425) 16 ≤ rshr (y2 * r) 16 := rshr_mono (by unfold C2 at hy2 ⊢; nlinarith) _
    have m3' : rshr (y2 * r) 16 ≤ rshr 0 16 := rshr_mono (by nlinarith) _
    rw [rshr_zero] at m3'
    have e3 : rshr (C2 * -45425) 16 = -742302983 := by unfold C2; decide
    rw [i64 _ p3a p3b, r64 _ p3a p3b, i32 (rshr (y2 * r) 16) (by omega) (by omega),
      i32 (rshr (y2 * r) 16 + C3) (by unfold C3; omega) (by unfold C3; omega)]
    set y3 := rshr (y2 * r) 16 + C3
    have hy3 : 331379400 ≤ y3 ∧ y3 ≤ C3 := by simp only [y3]; unfold C3; omega
    -- the final shift and the spec's branch
    have hz : (-d) / 45426 ≤ 40 := by omega
    have hzl : (-d) / LN2_S = (-d) / 45426 := rfl
    unfold iexp; simp only
    rw [if_neg (by rw [hzl]; omega)]
    have hy3eq : ipoly r = y3 := rfl
    rw [hy3eq, hzl]
    rcases Nat.eq_zero_or_pos ((-d) / 45426).toNat with h0 | hz0
    · rw [h0]; simp [rshr64, rshr]
    · apply rshr64_eq
      have : (2:ℤ) ^ (((-d) / 45426).toNat - 1) ≤ 2 ^ 39 := pow_le_pow_right₀ (by norm_num) (by omega)
      exact inW_of_bounds (lo := 0) (hi := 2 ^ 40) (by unfold C3 at hy3; have := two_pow_pos' (((-d) / 45426).toNat - 1); linarith)
        (by unfold C3 at hy3; norm_num; linarith) (by norm_num) (by norm_num)

end Ternary
