/-
T8. The integer latent-free trit update (tern/intref_update.py:104-132 `apply_update`; examples/trit_update.tern;
the GPU's `tu_update` / `etrit_row`), per element:

    delta = sat32((G K) >> S)
    u     = sat32(((A (2^16 - γ)) >> F) + delta)          A: the int8 accumulator, in units of 2^-F levels
    d     = [u > 2^17] - [u < -2^17]                       (THRESH = level 2)
    t'    = clip(t - d, -1, 1);  moved = t' ≠ t;  u := 0 if moved
    lvl   = (u + rnd) >> (16 - F),  rnd = lowbias32(.) >> (16 + F) ∈ [0, 2^(16-F))
    A'    = clip(lvl, -4 2^F, min(4 2^F, 127))

Proved: the accumulator stays int8 (`trit_acc_int8`), a trit moves by at most one level and only past the threshold
(`trit_flip_iff`), a flip resets the accumulator to exactly 0 (`trit_flip_resets`), the clip is inactive unless the
trit is saturated (`trit_noclip`), and both `sat32` clamps can be dropped without changing `t'` or `A'`
(`trit_nosat_eq`).
-/
import TernaryProofs.Rshr

namespace Ternary

/-- The update of one element from its accumulator term `P = (A (2^16 - γ)) >> F` and the scaled gradient
`D = (G K) >> S` (spec, with both saturations). Returns `(t', A')`. -/
def tritStep (P D t rnd : ℤ) (F : ℕ) : ℤ × ℤ :=
  let u := sat (P + sat D 32) 32
  let d := (if u > 2 ^ 17 then 1 else 0) - (if u < -2 ^ 17 then 1 else 0)
  let nt := clamp (t - d) (-1) 1
  let u2 := if nt ≠ t then 0 else u
  (nt, clamp ((u2 + rnd) / 2 ^ (16 - F)) (-(4 * 2 ^ F)) (min (4 * 2 ^ F) 127))

/-- The same without the two `sat32` (in int64: `|D| < 2^62`, `|P| ≤ 2^18`). -/
def tritStepNoSat (P D t rnd : ℤ) (F : ℕ) : ℤ × ℤ :=
  let u := P + D
  let d := (if u > 2 ^ 17 then 1 else 0) - (if u < -2 ^ 17 then 1 else 0)
  let nt := clamp (t - d) (-1) 1
  let u2 := if nt ≠ t then 0 else u
  (nt, clamp ((u2 + rnd) / 2 ^ (16 - F)) (-(4 * 2 ^ F)) (min (4 * 2 ^ F) 127))

/-- The accumulator term is in `[-2^18, 2^18]` for a stored accumulator `A ∈ [-4 2^F, 4 2^F]` and `0 ≤ γ ≤ 2^16`. -/
theorem trit_P_bound {A γ : ℤ} {F : ℕ} (hA : |A| ≤ 4 * 2 ^ F) (hg0 : 0 ≤ γ) (hg1 : γ ≤ 2 ^ 16) :
    |A * (2 ^ 16 - γ) / 2 ^ F| ≤ 2 ^ 18 := by
  have hp := two_pow_pos' F
  have h1 : |A * (2 ^ 16 - γ)| ≤ 2 ^ 18 * 2 ^ F := by
    rw [abs_mul, abs_of_nonneg (show (0:ℤ) ≤ 2 ^ 16 - γ by linarith)]
    have : |A| * (2 ^ 16 - γ) ≤ (4 * 2 ^ F) * 2 ^ 16 :=
      mul_le_mul hA (by linarith) (by linarith) (by positivity)
    nlinarith
  rw [abs_le] at h1 ⊢
  constructor
  · rw [Int.le_ediv_iff_mul_le hp]; linarith
  · have := Int.ediv_le_ediv hp h1.2
    rwa [Int.mul_ediv_cancel _ hp.ne'] at this

/-- `G K` fits int64 for `|G| < 2^31` (checked by the update) and `0 ≤ K < 2^31` (`upd_params`). -/
theorem trit_GK_fits {G K : ℤ} (hG : |G| < 2 ^ 31) (hK0 : 0 ≤ K) (hK : K < 2 ^ 31) : |G * K| < 2 ^ 62 := by
  rw [abs_mul, abs_of_nonneg hK0]
  calc |G| * K ≤ |G| * 2 ^ 31 := by nlinarith [abs_nonneg G]
    _ < 2 ^ 31 * 2 ^ 31 := by nlinarith
    _ = 2 ^ 62 := by norm_num

/-- **trit_acc_int8**: the new accumulator is an int8 (`F ≤ 5`). -/
theorem trit_acc_int8 (P D t rnd : ℤ) {F : ℕ} (hF : F ≤ 5) :
    -128 ≤ (tritStep P D t rnd F).2 ∧ (tritStep P D t rnd F).2 ≤ 127 := by
  have : (2:ℤ) ^ F ≤ 32 := by
    calc (2:ℤ) ^ F ≤ 2 ^ 5 := pow_le_pow_right₀ (by norm_num) hF
      _ = 32 := by norm_num
  have hp := two_pow_pos' F
  simp only [tritStep, clamp]
  constructor
  · apply le_max_of_le_left; linarith
  · apply max_le (by linarith) (le_trans (min_le_right _ _) (min_le_right _ _))

theorem clamp_trit {x : ℤ} : -1 ≤ clamp x (-1) 1 ∧ clamp x (-1) 1 ≤ 1 := by
  unfold clamp; constructor
  · exact le_max_left _ _
  · exact max_le (by norm_num) (min_le_right _ _)

/-- **trit_flip_iff**: a trit `t ∈ {-1, 0, 1}` stays a trit, moves by at most one level, and moves iff `u` is past
the threshold in a direction it can still go (`u > 2^17` and `t > -1`, or `u < -2^17` and `t < 1`); `u` here is the
spec's saturated value. -/
theorem trit_flip_iff (P D t rnd : ℤ) (F : ℕ) (ht : -1 ≤ t ∧ t ≤ 1) :
    let u := sat (P + sat D 32) 32
    let nt := (tritStep P D t rnd F).1
    (-1 ≤ nt ∧ nt ≤ 1) ∧ |nt - t| ≤ 1 ∧ (nt ≠ t ↔ (u > 2 ^ 17 ∧ t > -1) ∨ (u < -2 ^ 17 ∧ t < 1)) := by
  intro u nt
  simp only [nt, tritStep]
  refine ⟨clamp_trit, ?_, ?_⟩
  · unfold clamp; split_ifs <;> (rw [abs_le]; constructor <;> omega)
  · unfold clamp; split_ifs <;> omega

/-- **trit_flip_resets**: after a flip the accumulator is exactly 0 (`0 ≤ rnd < 2^(16-F)`). -/
theorem trit_flip_resets (P D t rnd : ℤ) {F : ℕ} (hF : F ≤ 5) (hr0 : 0 ≤ rnd) (hr1 : rnd < 2 ^ (16 - F))
    (hmove : (tritStep P D t rnd F).1 ≠ t) : (tritStep P D t rnd F).2 = 0 := by
  simp only [tritStep] at hmove ⊢
  rw [if_pos hmove, zero_add, Int.ediv_eq_zero_of_lt hr0 hr1]
  have hp := two_pow_pos' F
  unfold clamp
  rw [min_eq_left (by apply le_min (by linarith); norm_num), max_eq_right (by linarith)]

/-- **trit_noclip**: for `|u| ≤ 2^17` the clip of the accumulator is inactive (`lvl ∈ [-2^(F+1), 2^(F+1)]`,
`F ≤ 5`): only a saturated trit pushed further past the threshold is clipped. -/
theorem trit_noclip {u rnd : ℤ} {F : ℕ} (hF : F ≤ 5) (hr0 : 0 ≤ rnd) (hr1 : rnd < 2 ^ (16 - F))
    (hu : |u| ≤ 2 ^ 17) :
    clamp ((u + rnd) / 2 ^ (16 - F)) (-(4 * 2 ^ F)) (min (4 * 2 ^ F) 127) = (u + rnd) / 2 ^ (16 - F) := by
  rw [abs_le] at hu
  unfold clamp
  interval_cases F <;> norm_num at hr1 ⊢ <;>
    (rw [min_eq_left (by omega), max_eq_right (by omega)])

theorem clamp_big {v lo hi : ℤ} (hle : lo ≤ hi) (h : hi ≤ v) : clamp v lo hi = hi := by
  unfold clamp; rw [min_eq_right h, max_eq_right hle]

theorem clamp_small {v lo hi : ℤ} (hle : lo ≤ hi) (h : v ≤ lo) : clamp v lo hi = lo := by
  unfold clamp; rw [max_eq_left (le_trans (min_le_left _ _) h)]

/-- The saturated and the raw `u` agree, or are both beyond `±2^30`. -/
theorem sat_u_cases {P D : ℤ} (hP : |P| ≤ 2 ^ 18) :
    sat (P + sat D 32) 32 = P + D ∨ (2 ^ 30 ≤ sat (P + sat D 32) 32 ∧ 2 ^ 30 ≤ P + D) ∨
      (sat (P + sat D 32) 32 ≤ -2 ^ 30 ∧ P + D ≤ -2 ^ 30) := by
  rw [abs_le] at hP
  simp only [sat, clamp, max_def, min_def]
  norm_num
  split_ifs <;> omega

/-- **trit_nosat_eq**: both `sat32` clamps of the update are redundant: computing `u = P + D` unclamped (int64) gives
the same trit and the same accumulator for every `D`, given `|P| ≤ 2^18`, `F ≤ 5`, `0 ≤ rnd < 2^(16-F)`. (When a
clamp acts, `u` is beyond `±2^30`: past the threshold either way and clipped either way.) -/
theorem trit_nosat_eq (P D t rnd : ℤ) {F : ℕ} (hF : F ≤ 5) (hP : |P| ≤ 2 ^ 18) (hr0 : 0 ≤ rnd)
    (hr1 : rnd < 2 ^ (16 - F)) :
    tritStep P D t rnd F = tritStepNoSat P D t rnd F := by
  have hk : 11 ≤ 16 - F := by omega
  have hp : (2:ℤ) ^ F ≤ 32 := by
    calc (2:ℤ) ^ F ≤ 2 ^ 5 := pow_le_pow_right₀ (by norm_num) hF
      _ = 32 := by norm_num
  have hpk : (2:ℤ) ^ (16 - F) ≤ 2 ^ 16 := pow_le_pow_right₀ (by norm_num) (by omega)
  have hpk0 := two_pow_pos' (16 - F)
  have hp0 := two_pow_pos' F
  have hlh : -(4 * 2 ^ F) ≤ min (4 * 2 ^ F) (127 : ℤ) := by
    apply le_min <;> linarith
  -- big values clamp to the top, small ones to the bottom
  have top : ∀ u : ℤ, 2 ^ 30 ≤ u →
      clamp ((u + rnd) / 2 ^ (16 - F)) (-(4 * 2 ^ F)) (min (4 * 2 ^ F) 127) = min (4 * 2 ^ F) 127 := by
    intro u hu; apply clamp_big hlh
    apply le_trans (min_le_right _ _)
    rw [Int.le_ediv_iff_mul_le hpk0]; nlinarith
  have bot : ∀ u : ℤ, u ≤ -2 ^ 30 →
      clamp ((u + rnd) / 2 ^ (16 - F)) (-(4 * 2 ^ F)) (min (4 * 2 ^ F) 127) = -(4 * 2 ^ F) := by
    intro u hu; apply clamp_small hlh
    have : (u + rnd) / 2 ^ (16 - F) < -(4 * 2 ^ F) + 1 := by
      rw [Int.ediv_lt_iff_lt_mul hpk0]; nlinarith
    linarith
  simp only [tritStep, tritStepNoSat]
  rcases sat_u_cases (D := D) hP with h | ⟨h1, h2⟩ | ⟨h1, h2⟩
  · rw [h]
  · have a1 : sat (P + sat D 32) 32 > 2 ^ 17 := by linarith
    have a2 : ¬ sat (P + sat D 32) 32 < -2 ^ 17 := by linarith
    have b1 : P + D > 2 ^ 17 := by linarith
    have b2 : ¬ P + D < -2 ^ 17 := by linarith
    rw [if_pos a1, if_neg a2, if_pos b1, if_neg b2]
    by_cases hm : clamp (t - (1 - 0)) (-1) 1 ≠ t
    · rw [if_pos hm, if_pos hm]
    · rw [if_neg hm, if_neg hm, top _ h1, top _ h2]
  · have a1 : ¬ sat (P + sat D 32) 32 > 2 ^ 17 := by linarith
    have a2 : sat (P + sat D 32) 32 < -2 ^ 17 := by linarith
    have b1 : ¬ P + D > 2 ^ 17 := by linarith
    have b2 : P + D < -2 ^ 17 := by linarith
    rw [if_neg a1, if_pos a2, if_neg b1, if_pos b2]
    by_cases hm : clamp (t - (0 - 1)) (-1) 1 ≠ t
    · rw [if_pos hm, if_pos hm]
    · rw [if_neg hm, if_neg hm, bot _ h1, bot _ h2]

/-- The step as `etrit_row` computes it (examples/hybrid_int_kernels.tern:3390-3403): one clamp of the raw sum to
`±2^30` in place of the spec's two `sat32`. -/
def tritStepClamp30 (P D t rnd : ℤ) (F : ℕ) : ℤ × ℤ :=
  let u := clamp (P + D) (-2 ^ 30) (2 ^ 30)
  let d := (if u > 2 ^ 17 then 1 else 0) - (if u < -2 ^ 17 then 1 else 0)
  let nt := clamp (t - d) (-1) 1
  let u2 := if nt ≠ t then 0 else u
  (nt, clamp ((u2 + rnd) / 2 ^ (16 - F)) (-(4 * 2 ^ F)) (min (4 * 2 ^ F) 127))

/-- **trit_clamp30_eq**: `etrit_row`'s single `±2^30` clamp computes the spec's update, and so does no clamp at all
(`trit_nosat_eq`): the kernel's clamp can be dropped too. -/
theorem trit_clamp30_eq (P D t rnd : ℤ) {F : ℕ} (hF : F ≤ 5) (hP : |P| ≤ 2 ^ 18) (hr0 : 0 ≤ rnd)
    (hr1 : rnd < 2 ^ (16 - F)) :
    tritStepClamp30 P D t rnd F = tritStepNoSat P D t rnd F := by
  have hpk : (2:ℤ) ^ (16 - F) ≤ 2 ^ 16 := pow_le_pow_right₀ (by norm_num) (by omega)
  have hpk0 := two_pow_pos' (16 - F)
  have hp : (2:ℤ) ^ F ≤ 32 := by
    calc (2:ℤ) ^ F ≤ 2 ^ 5 := pow_le_pow_right₀ (by norm_num) hF
      _ = 32 := by norm_num
  have hp0 := two_pow_pos' F
  have hlh : -(4 * 2 ^ F) ≤ min (4 * 2 ^ F) (127 : ℤ) := by apply le_min <;> linarith
  have top : ∀ u : ℤ, 2 ^ 29 ≤ u →
      clamp ((u + rnd) / 2 ^ (16 - F)) (-(4 * 2 ^ F)) (min (4 * 2 ^ F) 127) = min (4 * 2 ^ F) 127 := by
    intro u hu; apply clamp_big hlh
    apply le_trans (min_le_right _ _)
    rw [Int.le_ediv_iff_mul_le hpk0]; nlinarith
  have bot : ∀ u : ℤ, u ≤ -2 ^ 29 →
      clamp ((u + rnd) / 2 ^ (16 - F)) (-(4 * 2 ^ F)) (min (4 * 2 ^ F) 127) = -(4 * 2 ^ F) := by
    intro u hu; apply clamp_small hlh
    have : (u + rnd) / 2 ^ (16 - F) < -(4 * 2 ^ F) + 1 := by
      rw [Int.ediv_lt_iff_lt_mul hpk0]; nlinarith
    linarith
  rw [abs_le] at hP
  simp only [tritStepClamp30, tritStepNoSat]
  have hc : clamp (P + D) (-2 ^ 30) (2 ^ 30) = P + D ∨
      (2 ^ 29 ≤ clamp (P + D) (-2 ^ 30) (2 ^ 30) ∧ 2 ^ 29 ≤ P + D) ∨
      (clamp (P + D) (-2 ^ 30) (2 ^ 30) ≤ -2 ^ 29 ∧ P + D ≤ -2 ^ 29) := by
    simp only [clamp, max_def, min_def]; split_ifs <;> omega
  rcases hc with h | ⟨h1, h2⟩ | ⟨h1, h2⟩
  · rw [h]
  · rw [if_pos (by linarith : clamp (P + D) (-2 ^ 30) (2 ^ 30) > 2 ^ 17),
      if_neg (by linarith : ¬ clamp (P + D) (-2 ^ 30) (2 ^ 30) < -2 ^ 17),
      if_pos (by linarith : P + D > 2 ^ 17), if_neg (by linarith : ¬ P + D < -2 ^ 17)]
    by_cases hm : clamp (t - (1 - 0)) (-1) 1 ≠ t
    · rw [if_pos hm, if_pos hm]
    · rw [if_neg hm, if_neg hm, top _ h1, top _ h2]
  · rw [if_neg (by linarith : ¬ clamp (P + D) (-2 ^ 30) (2 ^ 30) > 2 ^ 17),
      if_pos (by linarith : clamp (P + D) (-2 ^ 30) (2 ^ 30) < -2 ^ 17),
      if_neg (by linarith : ¬ P + D > 2 ^ 17), if_pos (by linarith : P + D < -2 ^ 17)]
    by_cases hm : clamp (t - (0 - 1)) (-1) 1 ≠ t
    · rw [if_pos hm, if_pos hm]
    · rw [if_neg hm, if_neg hm, bot _ h1, bot _ h2]

/-- `etrit_row`'s accumulator product `A · decay` (`|A| ≤ 128`, `decay = 2^16 - γ ∈ [0, 2^16]`) is below `2^23`:
a 32-bit multiply, not a 64-bit one. -/
theorem trit_A_decay_int32 {A dec : ℤ} (hA : |A| ≤ 128) (h0 : 0 ≤ dec) (h1 : dec ≤ 2 ^ 16) :
    |A * dec| ≤ 2 ^ 23 := by
  rw [abs_mul, abs_of_nonneg h0]; nlinarith [abs_nonneg A]

/-- The clipped gradient `rshr(G gmul, 16)` with `|G| ≤ 2^31 - 1` (satc) and `0 ≤ gmul ≤ 2^16` stays within
`±(2^31 - 1)`: int32. So `etrit_row`'s `g * g`, `g * wt` and `g * K` (`0 ≤ K < 2^31`) are 32 × 32-bit products. -/
theorem gmul_rescale_int32 {G gm : ℤ} (hG : |G| ≤ 2 ^ 31 - 1) (h0 : 0 ≤ gm) (h1 : gm ≤ 2 ^ 16) :
    |rshr (G * gm) 16| ≤ 2 ^ 31 - 1 := by
  rw [abs_le] at hG ⊢
  constructor
  · have := rshr_mono (show -(2 ^ 31 - 1) * 2 ^ 16 ≤ G * gm by nlinarith) 16
    rwa [rshr_mul_pow] at this
  · have := rshr_mono (show G * gm ≤ (2 ^ 31 - 1) * 2 ^ 16 by nlinarith) 16
    rwa [rshr_mul_pow] at this

end Ternary
