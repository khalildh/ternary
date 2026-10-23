/-
T2 (part 3). Floor division by a float estimate plus integer corrections.

* `udiv(a, b)` (examples/hybrid_int_kernels.tern:51-69): `q = 0, r = a`; while `r ∉ [0, b)` (at most 16 rounds):
  `d = trunc(clamp(float32(r) / float32(b)))`, `d = ±1` if it is 0 (the sign of r), `q += d, r -= d b`; a remainder
  still out of range is gpu_fail(1).
* `divr(num, den, rinv)` (examples/hybrid_int_kernels.tern:152-164): one float estimate `trunc(num · rinv)`, one
  correction each way, else the `udiv` fallback.
* `levq(a, M, L, den)` (examples/hybrid_int_kernels.tern:456-465): the K / V level quotient, one correction each way.

The float error is a hypothesis on the estimate: the value the code truncates, `x̂`, is within a relative `δ` of the
true quotient (`GoodEst`). float32 conversions round to nearest (relative `2^-24` each); Metal's fast-math division
is within a few ulp; `δ = 2^-21` (the kernel comment's bound) covers up to 8 ulp in all. The clamp to `±2^62` keeps
the hypothesis for `|r / b| ≤ 2^62` (`clamp_keeps`).
-/
import TernaryProofs.Rshr

namespace Ternary

/-- Float → integer conversion: truncation toward zero. -/
noncomputable def truncR (x : ℝ) : ℤ := if 0 ≤ x then ⌊x⌋ else ⌈x⌉

theorem truncR_spec (x : ℝ) : |x - truncR x| < 1 := by
  unfold truncR; split_ifs with h
  · rw [abs_lt]; constructor <;> linarith [Int.floor_le x, Int.lt_floor_add_one x]
  · rw [abs_lt]; constructor <;> linarith [Int.le_ceil x, Int.ceil_lt_add_one x]

/-- The estimator hypothesis: for every remainder `r` the truncated value is `trunc(x̂)` of some real `x̂` within a
relative `δ` of `r / b`. -/
def GoodEst (b : ℤ) (δ : ℝ) (est : ℤ → ℤ) : Prop :=
  ∀ r : ℤ, ∃ x : ℝ, |x - (r : ℝ) / b| ≤ δ * |(r : ℝ) / b| ∧ est r = truncR x

/-- The clamp of the code (`min(max(., -lim), lim)`, lim = 2^62) keeps the hypothesis whenever `|r / b| ≤ lim`. -/
theorem clamp_keeps {x X δ L : ℝ} (hδ : 0 ≤ δ) (hδ1 : δ ≤ 1) (h : |x - X| ≤ δ * |X|) (hX : |X| ≤ L) :
    |max (-L) (min x L) - X| ≤ δ * |X| := by
  rw [abs_le] at h ⊢ hX
  rcases abs_cases X with ⟨hX1, _⟩ | ⟨hX1, _⟩ <;> rw [hX1] at h ⊢ <;>
    constructor <;>
    (first
      | (simp only [max_def, min_def]; split_ifs <;> nlinarith)
      | nlinarith)

/-- One round of `udiv`: the correction `d` (forced to `±1` when the estimate truncates to 0). -/
def udivStep (b : ℤ) (est : ℤ → ℤ) (s : ℤ × ℤ) : ℤ × ℤ :=
  let d0 := est s.2
  let d := if d0 = 0 then (if s.2 < 0 then -1 else 1) else d0
  (s.1 + d, s.2 - d * b)

def inRange (b r : ℤ) : Prop := 0 ≤ r ∧ r < b

instance (b r : ℤ) : Decidable (inRange b r) := by unfold inRange; infer_instance

/-- The loop with a cap of `n` rounds (the code: `n = 16`). -/
def udivIter (b : ℤ) (est : ℤ → ℤ) : ℕ → ℤ × ℤ → ℤ × ℤ
  | 0, s => s
  | n + 1, s => if inRange b s.2 then s else udivIter b est n (udivStep b est s)

theorem udivIter_inv (b : ℤ) (est : ℤ → ℤ) (a : ℤ) :
    ∀ n s, s.1 * b + s.2 = a → (udivIter b est n s).1 * b + (udivIter b est n s).2 = a := by
  intro n; induction n with
  | zero => intro s h; exact h
  | succ n ih =>
    intro s h; simp only [udivIter]; split_ifs
    · exact h
    · apply ih; simp only [udivStep]; linarith

theorem udivIter_stable (b : ℤ) (est : ℤ → ℤ) : ∀ n s, inRange b s.2 → udivIter b est n s = s := by
  intro n; induction n with
  | zero => intro s _; rfl
  | succ n _ => intro s h; simp [udivIter, h]

theorem udivIter_add (b : ℤ) (est : ℤ → ℤ) :
    ∀ m n s, inRange b (udivIter b est m s).2 → udivIter b est (m + n) s = udivIter b est m s := by
  intro m; induction m with
  | zero => intro n s h; simp [udivIter] at h ⊢; exact udivIter_stable b est n s h
  | succ m ih =>
    intro n s h
    rw [show m + 1 + n = (m + n) + 1 by omega]
    simp only [udivIter] at h ⊢; split_ifs with hs
    · rfl
    · rw [if_neg hs] at h; exact ih n _ h

section rounds
variable {b : ℤ} {δ : ℝ} {est : ℤ → ℤ}

/-- Facts of one round from the hypothesis, in terms of `y = x̂ b` (within `δ |r|` of `r`). -/
theorem step_facts (hb : 1 ≤ b) (hδ : 0 ≤ δ) (he : GoodEst b δ est) (r : ℤ) :
    ∃ y : ℝ, |y - r| ≤ δ * |(r : ℝ)| ∧ |y - est r * b| < b ∧
      ((0 ≤ y → (est r : ℝ) * b ≤ y) ∧ (y < 0 → y ≤ (est r : ℝ) * b)) := by
  obtain ⟨x, hx, hd⟩ := he r
  have hB : (0 : ℝ) < b := by exact_mod_cast (show (0:ℤ) < b by omega)
  refine ⟨x * b, ?_, ?_, ?_⟩
  · have : x * b - r = (x - r / b) * b := by field_simp
    rw [this, abs_mul, abs_of_pos hB]
    have h2 : |(r : ℝ) / b| * b = |(r:ℝ)| := by rw [abs_div, abs_of_pos hB]; field_simp
    calc |x - r / b| * b ≤ δ * |(r : ℝ) / b| * b := by gcongr
      _ = δ * |(r : ℝ)| := by rw [mul_assoc, h2]
  · rw [hd]
    have := truncR_spec x
    have : x * b - (truncR x : ℝ) * b = (x - truncR x) * b := by ring
    rw [this, abs_mul, abs_of_pos hB]; nlinarith [truncR_spec x]
  · rw [hd]; unfold truncR
    constructor
    · intro hy
      have hx0 : 0 ≤ x := by
        by_contra hc; push_neg at hc; nlinarith
      rw [if_pos hx0]; nlinarith [Int.floor_le x]
    · intro hy
      have hx0 : ¬ 0 ≤ x := by intro hc; nlinarith
      rw [if_neg hx0]; nlinarith [Int.le_ceil x]

/-- **udiv_contract**: a round on an out-of-range remainder leaves `|r'| ≤ δ |r| + b`. -/
theorem udiv_contract (hb : 1 ≤ b) (hδ : 0 ≤ δ) (hδ1 : δ < 1) (he : GoodEst b δ est) (s : ℤ × ℤ)
    (hs : ¬ inRange b s.2) : |((udivStep b est s).2 : ℝ)| ≤ δ * |(s.2 : ℝ)| + b := by
  obtain ⟨y, hy, hyd, hsg⟩ := step_facts hb hδ he s.2
  have hB : (1 : ℝ) ≤ b := by exact_mod_cast hb
  unfold inRange at hs
  simp only [udivStep]
  split_ifs with h0 hneg
  · -- estimate 0, r < 0: d = -1
    rw [h0] at hyd; push_cast at hyd ⊢
    rw [abs_lt] at hyd; rw [abs_le] at hy ⊢
    have hr : (s.2 : ℝ) < 0 := by exact_mod_cast hneg
    rw [abs_of_neg hr] at hy ⊢; constructor <;> nlinarith
  · -- estimate 0, r ≥ b: d = 1
    rw [h0] at hyd; push_cast at hyd ⊢
    have hr : (b : ℝ) ≤ s.2 := by push_neg at hneg; exact_mod_cast (show b ≤ s.2 by omega)
    rw [abs_lt] at hyd; rw [abs_le] at hy ⊢
    rw [abs_of_pos (by linarith)] at hy ⊢; constructor <;> nlinarith
  · push_cast
    have : (s.2 : ℝ) - est s.2 * b = (s.2 - y) + (y - est s.2 * b) := by ring
    rw [this]
    calc |((s.2 : ℝ) - y) + (y - est s.2 * b)| ≤ |(s.2 : ℝ) - y| + |y - est s.2 * b| := abs_add_le _ _
      _ ≤ δ * |(s.2 : ℝ)| + b := by rw [abs_sub_comm]; linarith

/-- Endgame, `b ≤ r < 2b / (1 + δ)`: the round subtracts exactly `b`. -/
theorem udiv_end_pos (hb : 1 ≤ b) (hδ : 0 ≤ δ) (hδ1 : δ < 1) (he : GoodEst b δ est) (s : ℤ × ℤ)
    (h1 : b ≤ s.2) (h2 : (s.2 : ℝ) * (1 + δ) < 2 * b) : (udivStep b est s).2 = s.2 - b := by
  obtain ⟨y, hy, hyd, hsg, _⟩ := step_facts hb hδ he s.2
  have hr : (b : ℝ) ≤ s.2 := by exact_mod_cast h1
  have hB : (1 : ℝ) ≤ b := by exact_mod_cast hb
  rw [abs_le, abs_of_pos (by linarith)] at hy
  have hy0 : 0 ≤ y := by nlinarith
  have hd1 := hsg hy0
  rw [abs_lt] at hyd
  have up : (est s.2 : ℝ) < 2 := by
    by_contra hc; push_neg at hc; nlinarith
  have lo : (-1 : ℝ) < est s.2 := by
    have : (est s.2 : ℝ) * b > -b := by linarith [hyd.1]
    by_contra hc; push_neg at hc; nlinarith
  have : est s.2 = 0 ∨ est s.2 = 1 := by
    have u : est s.2 < 2 := by exact_mod_cast up
    have l : -1 < est s.2 := by exact_mod_cast lo
    omega
  simp only [udivStep]
  rcases this with h | h <;> simp [h] <;> omega

/-- Endgame, `-2b / (1 + δ) < r < 0`: the round adds exactly `b`. -/
theorem udiv_end_neg (hb : 1 ≤ b) (hδ : 0 ≤ δ) (hδ1 : δ < 1) (he : GoodEst b δ est) (s : ℤ × ℤ)
    (h1 : s.2 < 0) (h2 : -2 * (b : ℝ) < (s.2 : ℝ) * (1 + δ)) : (udivStep b est s).2 = s.2 + b := by
  obtain ⟨y, hy, hyd, _, hsg⟩ := step_facts hb hδ he s.2
  have hr : (s.2 : ℝ) < 0 := by exact_mod_cast h1
  have hB : (1 : ℝ) ≤ b := by exact_mod_cast hb
  rw [abs_le, abs_of_neg hr] at hy
  have hy0 : y < 0 := by nlinarith
  have hd1 := hsg hy0
  rw [abs_lt] at hyd
  have lo : (-2 : ℝ) < est s.2 := by
    by_contra hc; push_neg at hc; nlinarith
  have up : (est s.2 : ℝ) < 1 := by
    have : (est s.2 : ℝ) * b < b := by linarith [hyd.1]
    by_contra hc; push_neg at hc; nlinarith
  have : est s.2 = 0 ∨ est s.2 = -1 := by
    have u : est s.2 < 1 := by exact_mod_cast up
    have l : -2 < est s.2 := by exact_mod_cast lo
    omega
  simp only [udivStep]
  rcases this with h | h <;> simp [h, h1] <;> ring

theorem udivIter_succ_not {b : ℤ} {est : ℤ → ℤ} {n : ℕ} {s : ℤ × ℤ} (h : ¬ inRange b s.2) :
    udivIter b est (n + 1) s = udivIter b est n (udivStep b est s) := by simp [udivIter, h]

theorem inRange_iter_of {b : ℤ} {est : ℤ → ℤ} {n : ℕ} {s : ℤ × ℤ} (h : inRange b s.2) :
    inRange b (udivIter b est n s).2 := by rw [udivIter_stable b est n s h]; exact h

/-- Within `(-2b, 2b) / (1 + δ)` two rounds finish. -/
theorem udiv_end2 (hb : 1 ≤ b) (hδ : 0 ≤ δ) (hδ1 : δ < 1) (he : GoodEst b δ est) (s : ℤ × ℤ)
    (h1 : -2 * (b : ℝ) < (s.2 : ℝ) * (1 + δ)) (h2 : (s.2 : ℝ) * (1 + δ) < 2 * b) :
    inRange b (udivIter b est 2 s).2 := by
  have hB : (1 : ℝ) ≤ b := by exact_mod_cast hb
  by_cases hs : inRange b s.2
  · exact inRange_iter_of hs
  rw [udivIter_succ_not hs]
  have hs' := hs
  unfold inRange at hs'; push_neg at hs'
  by_cases hneg : s.2 < 0
  · have e := udiv_end_neg hb hδ hδ1 he s hneg h1
    have hR : (s.2 : ℝ) < 0 := by exact_mod_cast hneg
    have hlo : -(2 * b : ℝ) < s.2 := by nlinarith
    have hlo' : -(2 * b) < s.2 := by exact_mod_cast hlo
    by_cases hp : 0 ≤ s.2 + b
    · apply inRange_iter_of; rw [e]; exact ⟨hp, by omega⟩
    · push_neg at hp
      have hn1 : ¬ inRange b (udivStep b est s).2 := by rw [e]; unfold inRange; omega
      rw [udivIter_succ_not hn1]
      simp only [udivIter]
      have e2 := udiv_end_neg hb hδ hδ1 he (udivStep b est s) (by rw [e]; exact hp) (by
        rw [e]; push_cast
        have : (s.2 : ℝ) + b < 0 := by exact_mod_cast hp
        have : -(b : ℝ) < s.2 + b := by linarith
        nlinarith)
      rw [e2, e]; unfold inRange; omega
  · push_neg at hneg
    have hge : b ≤ s.2 := hs' hneg
    have e := udiv_end_pos hb hδ hδ1 he s hge h2
    apply inRange_iter_of; rw [e]; unfold inRange
    constructor
    · omega
    · have : (s.2 : ℝ) ≤ s.2 * (1 + δ) := by
        have : (0:ℝ) ≤ s.2 := by exact_mod_cast hneg
        nlinarith
      have : (s.2 : ℝ) < 2 * b := by linarith
      have : s.2 < 2 * b := by exact_mod_cast this
      omega

/-- **udiv_rounds**: from `|a| < 2^62` with `b ≥ 1` and an estimate within `δ ≤ 2^-21`, the remainder is in range
after at most 5 rounds (3 contracting, 2 finishing). -/
theorem udiv_rounds (hb : 1 ≤ b) (hδ : 0 ≤ δ) (hδ21 : δ ≤ 1 / 2 ^ 21) (he : GoodEst b δ est) (a : ℤ)
    (ha : |a| < 2 ^ 62) : inRange b (udivIter b est 5 (0, a)).2 := by
  have hδ1 : δ < 1 := by linarith [show (1:ℝ) / 2 ^ 21 < 1 by norm_num]
  have hB : (1 : ℝ) ≤ b := by exact_mod_cast hb
  have haR : |(a : ℝ)| < 2 ^ 62 := by exact_mod_cast ha
  -- a contracting round, or already in range
  have round : ∀ (n : ℕ) (s : ℤ × ℤ) (X : ℝ), |(s.2 : ℝ)| ≤ X →
      (∀ s' : ℤ × ℤ, |(s'.2 : ℝ)| ≤ δ * X + b → inRange b (udivIter b est n s').2) →
      inRange b (udivIter b est (n + 1) s).2 := by
    intro n s X hX k
    simp only [udivIter]; split_ifs with hs
    · exact hs
    · apply k; have := udiv_contract hb hδ hδ1 he s hs
      have : δ * |(s.2 : ℝ)| ≤ δ * X := mul_le_mul_of_nonneg_left hX hδ
      linarith
  have fin : ∀ s : ℤ × ℤ, |(s.2 : ℝ)| * (1 + δ) < 2 * b → inRange b (udivIter b est 2 s).2 := by
    intro s h
    apply udiv_end2 hb hδ hδ1 he s
    · have := neg_abs_le (s.2 : ℝ); nlinarith
    · have := le_abs_self (s.2 : ℝ); nlinarith
  show inRange b (udivIter b est (2 + 1 + 1 + 1) (0, a)).2
  apply round _ _ (2 ^ 62) haR.le; intro s1 h1
  apply round _ _ _ h1; intro s2 h2
  apply round _ _ _ h2; intro s3 h3
  apply fin
  have hpoly : δ * (δ * (δ * 2 ^ 62 + b) + b) + b = δ ^ 3 * 2 ^ 62 + δ ^ 2 * b + δ * b + b := by ring
  have d3 : δ ^ 3 * 2 ^ 62 ≤ 1 / 2 := by
    have : δ ^ 3 ≤ (1 / 2 ^ 21) ^ 3 := pow_le_pow_left₀ hδ hδ21 3
    have : δ ^ 3 * 2 ^ 62 ≤ (1 / 2 ^ 21) ^ 3 * 2 ^ 62 := by nlinarith
    norm_num at this ⊢; linarith
  have dd : δ ≤ 1 / 1000 := by linarith [show (1:ℝ) / 2 ^ 21 ≤ 1 / 1000 by norm_num]
  have db : δ * b ≤ b / 1000 := by nlinarith
  have d2b : δ ^ 2 * b ≤ b / 1000 := by
    have : δ ^ 2 ≤ δ := by nlinarith
    nlinarith
  have hs3 : |(s3.2 : ℝ)| ≤ 1 / 2 + b / 500 + b := by linarith
  have : |(s3.2 : ℝ)| * (1 + δ) ≤ (1 / 2 + b / 500 + b) * (1 + 1 / 1000) := by
    apply mul_le_mul hs3 (by linarith) (by linarith) (by positivity)
  nlinarith

/-- **udiv_eq**: under the hypotheses of `udiv_rounds`, the capped loop (16 rounds) ends in range (so the
gpu_fail(1) check never fires) with the floor quotient: `udiv a b = a / b`. -/
theorem udiv_eq (hb : 1 ≤ b) (hδ : 0 ≤ δ) (hδ21 : δ ≤ 1 / 2 ^ 21) (he : GoodEst b δ est) (a : ℤ)
    (ha : |a| < 2 ^ 62) :
    inRange b (udivIter b est 16 (0, a)).2 ∧ (udivIter b est 16 (0, a)).1 = a / b := by
  have h5 := udiv_rounds hb hδ hδ21 he a ha
  have e : udivIter b est 16 (0, a) = udivIter b est 5 (0, a) := udivIter_add b est 5 11 _ h5
  rw [e]
  refine ⟨h5, ?_⟩
  have inv := udivIter_inv b est a 5 (0, a) (by simp)
  obtain ⟨h0, h1⟩ := h5
  set q := (udivIter b est 5 (0, a)).1
  set r := (udivIter b est 5 (0, a)).2
  have : a = r + q * b := by linarith
  rw [this, Int.add_mul_ediv_right _ _ (by omega), Int.ediv_eq_zero_of_lt h0 h1, zero_add]

end rounds

/-! ### divr: one estimate, one correction -/

/-- examples/hybrid_int_kernels.tern:152-164: `none` is the `udiv` fallback. -/
def divrFix (num den q0 : ℤ) : ℤ × ℤ :=
  if num - q0 * den < 0 then (q0 - 1, num - q0 * den + den)
  else if num - q0 * den ≥ den then (q0 + 1, num - q0 * den - den) else (q0, num - q0 * den)

def divrO (num den q0 : ℤ) : Option ℤ :=
  if (divrFix num den q0).2 < 0 ∨ (divrFix num den q0).2 ≥ den ∨ (divrFix num den q0).1 ≥ 1048576 then none
  else some (divrFix num den q0).1

/-- **divr_exact**: if the truncated estimate is `trunc(x̂)` with `|x̂ - num / den| < 1` and the quotient is below
`2^20 - 1`, `divr` returns `num / den` and never takes the fallback. For the softmax (`num ≤ 2^15 S + S / 2`,
quotient `≤ 2^15`) a relative error `4 · 2^-24` gives `|x̂ - X| < 2^-7`. So the kernel's `udiv` fallback
(examples/hybrid_int_kernels.tern:162) is dead code for every call in `softmax`. -/
theorem truncR_bounds {x : ℝ} (hx : -1 < x) : x - 1 < truncR x ∧ (truncR x : ℝ) ≤ max x 0 := by
  unfold truncR; split_ifs with h
  · exact ⟨by linarith [Int.lt_floor_add_one x], le_trans (Int.floor_le x) (le_max_left _ _)⟩
  · push_neg at h
    have : ⌈x⌉ = 0 := by rw [Int.ceil_eq_iff]; norm_num; exact ⟨hx, h.le⟩
    rw [this]; push_cast; exact ⟨by linarith, le_max_right _ _⟩

/-- The estimate `trunc(x̂)` with `|x̂ - num / den| < 1` (`num ≥ 0`) is within one of the floor quotient. -/
theorem trunc_near_floor {num den : ℤ} {x : ℝ} (hn : 0 ≤ num) (hd : 0 < den) (hx : |x - (num : ℝ) / den| < 1) :
    num / den - 1 ≤ truncR x ∧ truncR x ≤ num / den + 1 := by
  have hD : (0 : ℝ) < den := by exact_mod_cast hd
  set f := num / den
  have f1 : f * den ≤ num := Int.ediv_mul_le num hd.ne'
  have f2 : num < (f + 1) * den := by have := Int.lt_ediv_add_one_mul_self num hd; linarith
  have hX1 : (f : ℝ) ≤ (num : ℝ) / den := by rw [le_div_iff₀ hD]; exact_mod_cast f1
  have hX2 : (num : ℝ) / den < f + 1 := by rw [div_lt_iff₀ hD]; exact_mod_cast f2
  have hX0 : (0 : ℝ) ≤ (num : ℝ) / den := by positivity
  rw [abs_lt] at hx
  obtain ⟨t1, t2⟩ := truncR_bounds (x := x) (by linarith)
  have f0 : (0 : ℝ) ≤ f := by
    have : 0 ≤ f := Int.ediv_nonneg hn hd.le
    exact_mod_cast this
  constructor
  · have : (f : ℝ) - 2 < truncR x := by linarith
    have : f - 2 < truncR x := by exact_mod_cast this
    omega
  · have : (truncR x : ℝ) < f + 2 := by
      rcases le_total x 0 with h | h
      · rw [max_eq_right h] at t2; linarith
      · rw [max_eq_left h] at t2; linarith
    have : truncR x < f + 2 := by exact_mod_cast this
    omega

theorem divr_exact {num den : ℤ} {x : ℝ} (hn : 0 ≤ num) (hd : 0 < den) (hx : |x - (num : ℝ) / den| < 1)
    (hq : num / den < 1048575) : divrO num den (truncR x) = some (num / den) := by
  obtain ⟨c4, c3⟩ := trunc_near_floor hn hd hx
  set f := num / den
  set q0 := truncR x
  have f1 : f * den ≤ num := Int.ediv_mul_le num hd.ne'
  have f2 : num < (f + 1) * den := by have := Int.lt_ediv_add_one_mul_self num hd; linarith
  set R := num - f * den with hR
  have r0 : 0 ≤ R := by linarith
  have r1 : R < den := by linarith
  have f0 : 0 ≤ f := Int.ediv_nonneg hn hd.le
  have hfix : divrFix num den q0 = (f, R) := by
    unfold divrFix
    have : q0 = f - 1 ∨ q0 = f ∨ q0 = f + 1 := by omega
    rcases this with h | h | h <;> rw [h]
    · rw [show num - (f - 1) * den = R + den by rw [hR]; ring]
      rw [if_neg (by linarith), if_pos (by linarith)]; ext <;> simp
    · rw [show num - f * den = R by rw [hR]]
      rw [if_neg (by linarith), if_neg (by linarith)]
    · rw [show num - (f + 1) * den = R - den by rw [hR]; ring]
      rw [if_pos (by linarith)]; ext <;> simp
  unfold divrO; rw [hfix]
  rw [if_neg (by push_neg; exact ⟨by simpa using r0, by simpa using r1, by simp; omega⟩)]

/-- The softmax's divisions meet `divr_exact`'s quotient bound: `(e 2^15 + S/2) / S ≤ 2^15` for `0 ≤ e ≤ S`. -/
theorem softmax_quot_small {e S : ℤ} (he : e ≤ S) (hS : 0 < S) : (e * 2 ^ 15 + S / 2) / S < 1048575 := by
  have : (e * 2 ^ 15 + S / 2) / S ≤ 2 ^ 15 := by
    rw [Int.ediv_le_iff_le_mul hS]; nlinarith [show S / 2 < S by omega]
  linarith

/-! ### levq: the K / V levels -/

/-- examples/hybrid_int_kernels.tern:456-465 for `1 ≤ M < 2^20`, `1 ≤ L ≤ 127`: `none` is the `udiv` fallback. -/
def levqFix (x d q0 : ℤ) : ℤ :=
  if ((if q0 * d > x then q0 - 1 else q0) + 1) * d ≤ x then (if q0 * d > x then q0 - 1 else q0) + 1
  else (if q0 * d > x then q0 - 1 else q0)

def levqO (x d q0 : ℤ) : Option ℤ :=
  if levqFix x d q0 < 0 ∨ levqFix x d q0 > 128 ∨ levqFix x d q0 * d > x ∨ (levqFix x d q0 + 1) * d ≤ x then none
  else some (levqFix x d q0)

/-- **levq_exact**: with `x = 2 L a + M`, `d = 2 M` (`0 ≤ a ≤ M`), the quotient is at most `L`, and an estimate
`trunc(xh)` with `|xh - x / d| < 1` is corrected to `x / d` by the two one-step corrections; the fallback ("not
reached") is unreachable. All values are below `2^28` and all products below `129 · 2^21 < 2^31` (int32). -/
theorem levq_exact {a M L : ℤ} {xh : ℝ} (ha0 : 0 ≤ a) (haM : a ≤ M) (hM : 1 ≤ M) (hM2 : M < 2 ^ 20)
    (hL : 1 ≤ L) (hL2 : L ≤ 127)
    (hx : |xh - ((2 * L * a + M : ℤ) : ℝ) / ((2 * M : ℤ) : ℝ)| < 1) :
    levqO (2 * L * a + M) (2 * M) (truncR xh) = some ((2 * L * a + M) / (2 * M)) ∧
      (2 * L * a + M) / (2 * M) ≤ L ∧ 2 * L * a + M < 2 ^ 28 ∧ (L + 2) * (2 * M) < 2 ^ 31 := by
  set x := 2 * L * a + M
  set d := 2 * M
  have hd : 0 < d := by omega
  have hx0 : 0 ≤ x := by positivity
  obtain ⟨c4, c3⟩ := trunc_near_floor hx0 hd hx
  set f := x / d
  set q0 := truncR xh
  have f1 : f * d ≤ x := Int.ediv_mul_le x hd.ne'
  have f2 : x < (f + 1) * d := by have := Int.lt_ediv_add_one_mul_self x hd; linarith
  have fL : f ≤ L := by
    rw [Int.ediv_le_iff_le_mul hd]; nlinarith
  have f0 : 0 ≤ f := Int.ediv_nonneg hx0 hd.le
  refine ⟨?_, fL, by nlinarith, by nlinarith⟩
  set R := x - f * d with hR
  have r0 : 0 ≤ R := by linarith
  have r1 : R < d := by linarith
  have hfix : levqFix x d q0 = f := by
    unfold levqFix
    have : q0 = f - 1 ∨ q0 = f ∨ q0 = f + 1 := by omega
    rcases this with h | h | h <;> rw [h]
    · rw [if_neg (show ¬ (f - 1) * d > x by nlinarith)]
      rw [if_pos (show (f - 1 + 1) * d ≤ x by ring_nf; nlinarith)]; ring
    · rw [if_neg (show ¬ f * d > x by nlinarith), if_neg (show ¬ (f + 1) * d ≤ x by nlinarith)]
    · rw [if_pos (show (f + 1) * d > x by nlinarith)]
      rw [if_neg (show ¬ (f + 1 - 1 + 1) * d ≤ x by ring_nf; nlinarith)]; ring
  unfold levqO; rw [hfix]
  rw [if_neg (by push_neg; exact ⟨f0, by omega, by nlinarith, by nlinarith⟩)]

end Ternary
