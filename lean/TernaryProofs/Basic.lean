/-
The primitives of the integer spec, transcribed from the reference (tern/intref.py, tern/intref_bwd.py,
tern/intref_hybrid.py, examples/hybrid_int_kernels.tern), and a model of fixed-width two's-complement integers.

Conventions.
* Every value is an `Int`. Python's `//` and numpy's `>>` on int64 are floor division / floor shift, which is
  Lean's `Int` `/` (Euclidean division = floor division for a positive divisor) and `Int` `>>>`
  (`Int.shiftRight_eq_div_pow`).
* Fixed width: `wrap w x` is the two's-complement value of the low `w` bits of `x` (what int64 / int32 hardware
  arithmetic produces, and what numpy int64 and Metal compute on overflow). A theorem about code that "relies on
  bounds" proves that the unbounded result is in range, so `wrap` is the identity (`wrap_eq_self`).
-/
import Mathlib

namespace Ternary

/-! ### Round-half-up arithmetic shift -/

/-- `rshr v s = (v + 2^(s-1)) >> s`, and `v` for `s = 0`.
Source: tern/intref.py:88-93 (`rshr`); examples/hybrid_int_kernels.tern:21-24; tern/gpu/iops.tern:20-23. -/
def rshr (v : ℤ) (s : ℕ) : ℤ := if s = 0 then v else (v + 2 ^ (s - 1)) / 2 ^ s

/-! ### Saturation -/

/-- `clamp v lo hi` (numpy `np.clip`, Metal `clamp`). -/
def clamp (v lo hi : ℤ) : ℤ := max lo (min v hi)

/-- `sat(v, bits)`: clip to `[-2^(bits-1), 2^(bits-1) - 1]`. Source: tern/intref.py:96-98. -/
def sat (v : ℤ) (bits : ℕ) : ℤ := clamp v (-2 ^ (bits - 1)) (2 ^ (bits - 1) - 1)

/-- `satc(v)`: symmetric saturation to `±(2^31 - 1)`. Source: tern/intref_bwd.py:38-45, examples/... `clamp(v,
-2147483647, 2147483647)`. -/
def satc (v : ℤ) : ℤ := clamp v (-(2 ^ 31 - 1)) (2 ^ 31 - 1)

/-- The forward's counted clamp `clampc(v, lim)` = clip to `±lim`. Source: tern/intref_hybrid.py:126-130. -/
def clampc (v lim : ℤ) : ℤ := clamp v (-lim) lim

/-! ### Fixed-width integers -/

/-- `x` is representable in `w`-bit two's complement. -/
def InW (w : ℕ) (x : ℤ) : Prop := -2 ^ (w - 1) ≤ x ∧ x < 2 ^ (w - 1)

abbrev InI64 := InW 64
abbrev InI32 := InW 32
abbrev InI16 := InW 16
abbrev InI8 := InW 8

/-- Two's-complement wrap of `x` to `w` bits (`w ≥ 1`): the value hardware / numpy int64 produce. -/
def wrap (w : ℕ) (x : ℤ) : ℤ := (x + 2 ^ (w - 1)) % 2 ^ w - 2 ^ (w - 1)

theorem two_pow_pred_mul_two {w : ℕ} (hw : 1 ≤ w) : (2 : ℤ) ^ w = 2 ^ (w - 1) * 2 := by
  rw [← pow_succ]; congr 1; omega

/-- On representable values the wrap is the identity: arithmetic that provably stays in range is exact. -/
theorem wrap_eq_self {w : ℕ} (hw : 1 ≤ w) {x : ℤ} (h : InW w x) : wrap w x = x := by
  unfold wrap; obtain ⟨h1, h2⟩ := h
  have hp := two_pow_pred_mul_two hw
  have : (x + 2 ^ (w - 1)) % 2 ^ w = x + 2 ^ (w - 1) := by
    apply Int.emod_eq_of_lt <;> nlinarith [pow_pos (show (0:ℤ) < 2 by norm_num) (w - 1)]
  omega

/-- The wrap always lands in range. -/
theorem wrap_inW {w : ℕ} (hw : 1 ≤ w) (x : ℤ) : InW w (wrap w x) := by
  unfold wrap InW
  have hp := two_pow_pred_mul_two hw
  have hpos : (0:ℤ) < 2 ^ w := pow_pos (by norm_num) w
  have h1 := Int.emod_nonneg (x + 2 ^ (w - 1)) hpos.ne'
  have h2 := Int.emod_lt_of_pos (x + 2 ^ (w - 1)) hpos
  constructor <;> linarith

/-- The wrap is the identity exactly on the representable values. -/
theorem wrap_eq_self_iff {w : ℕ} (hw : 1 ≤ w) (x : ℤ) : wrap w x = x ↔ InW w x :=
  ⟨fun h => h ▸ wrap_inW hw x, wrap_eq_self hw⟩

/-- Wrapped arithmetic agrees with exact arithmetic modulo `2^w` (so sums in any order wrap to the same value). -/
theorem wrap_add_wrap {w : ℕ} (x y : ℤ) : wrap w (wrap w x + y) = wrap w (x + y) := by
  unfold wrap
  have : wrap w x + y + 2 ^ (w - 1) = (x + y + 2 ^ (w - 1)) + 2 ^ w * (-( (x + 2 ^ (w - 1)) / 2 ^ w)) := by
    unfold wrap; have := Int.emod_add_mul_ediv (x + 2 ^ (w - 1)) (2 ^ w); linarith
  unfold wrap at this
  rw [this, Int.add_mul_emod_self_left]

theorem InW.mono {w w' : ℕ} (hw : 1 ≤ w) (hle : w ≤ w') {x : ℤ} (h : InW w x) : InW w' x := by
  obtain ⟨h1, h2⟩ := h
  have : (2:ℤ) ^ (w - 1) ≤ 2 ^ (w' - 1) := pow_le_pow_right₀ (by norm_num) (by omega)
  exact ⟨by linarith, by linarith⟩

/-- `|x| < 2^(w-1)` is enough to fit `w` bits. -/
theorem inW_of_abs_lt {w : ℕ} {x : ℤ} (h : |x| < 2 ^ (w - 1)) : InW w x := by
  rw [abs_lt] at h; exact ⟨by linarith [h.1], h.2⟩

theorem inW_of_abs_le {w : ℕ} {x : ℤ} (B : ℤ) (h : |x| ≤ B) (hB : B < 2 ^ (w - 1)) : InW w x :=
  inW_of_abs_lt (lt_of_le_of_lt h hB)

/-! ### Saturation facts -/

theorem clamp_of_mem {v lo hi : ℤ} (h1 : lo ≤ v) (h2 : v ≤ hi) : clamp v lo hi = v := by
  unfold clamp; rw [min_eq_left h2, max_eq_right h1]

theorem satc_of_abs_le {v : ℤ} (h : |v| ≤ 2 ^ 31 - 1) : satc v = v := by
  rw [abs_le] at h; exact clamp_of_mem h.1 h.2

theorem clampc_of_abs_le {v lim : ℤ} (h : |v| ≤ lim) : clampc v lim = v := by
  rw [abs_le] at h; exact clamp_of_mem h.1 h.2

theorem abs_clampc_le {v lim : ℤ} (h : 0 ≤ lim) : |clampc v lim| ≤ lim := by
  unfold clampc clamp; rw [abs_le]; constructor
  · exact le_max_left _ _
  · exact max_le (by linarith) (min_le_right _ _)

theorem abs_satc_le (v : ℤ) : |satc v| ≤ 2 ^ 31 - 1 := abs_clampc_le (by norm_num)

end Ternary
