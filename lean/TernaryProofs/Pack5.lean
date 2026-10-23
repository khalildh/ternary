/-
T9. Five trits per byte (tern/storage.py:1-16, 49-83): `byte = Σ_i (t_i + 1) 3^i`, `t_i = (byte // 3^i) % 3 - 1`
(`_UNPACK`, line 51). The packing is a bijection between trit 5-tuples and the bytes 0..242, and
`byte - 121` is the balanced-ternary value `Σ t_i 3^i`.
-/
import Mathlib

namespace Ternary

open Finset BigOperators

/-- `pack` of one group (tern/storage.py:66-68). -/
def pack5 (t : Fin 5 → ℤ) : ℤ := ∑ i : Fin 5, (t i + 1) * 3 ^ (i : ℕ)

/-- `_UNPACK[b]` (tern/storage.py:51). -/
def unpack5 (b : ℤ) (i : Fin 5) : ℤ := b / 3 ^ (i : ℕ) % 3 - 1

/-- A trit: `-1, 0` or `1` (for integers, `-1 ≤ x ≤ 1`). -/
def IsTrit (x : ℤ) : Prop := -1 ≤ x ∧ x ≤ 1

theorem pack5_expand (t : Fin 5 → ℤ) :
    pack5 t = (t 0 + 1) + (t 1 + 1) * 3 + (t 2 + 1) * 9 + (t 3 + 1) * 27 + (t 4 + 1) * 81 := by
  simp [pack5, Fin.sum_univ_five]

/-- **pack5_range**: a packed group is a byte in `0..242` (no uint8 overflow). -/
theorem pack5_range (t : Fin 5 → ℤ) (ht : ∀ i, IsTrit (t i)) : 0 ≤ pack5 t ∧ pack5 t ≤ 242 := by
  rw [pack5_expand]; have := ht 0; have := ht 1; have := ht 2; have := ht 3; have := ht 4
  unfold IsTrit at *; omega

/-- **unpack_pack**: unpacking a packed group returns its trits. -/
theorem unpack_pack (t : Fin 5 → ℤ) (ht : ∀ i, IsTrit (t i)) : unpack5 (pack5 t) = t := by
  funext i
  rw [pack5_expand]; have := ht 0; have := ht 1; have := ht 2; have := ht 3; have := ht 4
  unfold IsTrit at *
  fin_cases i <;> simp [unpack5] <;> omega

/-- **pack_unpack**: every byte `0..242` is the packing of its unpacked trits, which are trits. -/
theorem pack_unpack {b : ℤ} (h0 : 0 ≤ b) (h1 : b ≤ 242) :
    (∀ i, IsTrit (unpack5 b i)) ∧ pack5 (unpack5 b) = b := by
  constructor
  · intro i; unfold IsTrit; fin_cases i <;> simp [unpack5] <;> omega
  · rw [pack5_expand]; simp [unpack5]; omega

/-- **pack5_balanced**: `byte - 121 = Σ t_i 3^i` (tern/storage.py:12-13). -/
theorem pack5_balanced (t : Fin 5 → ℤ) : pack5 t - 121 = ∑ i : Fin 5, t i * 3 ^ (i : ℕ) := by
  rw [pack5_expand]; simp [Fin.sum_univ_five]; ring

/-- The bijection, as an equivalence between trit tuples (`Fin 3` digits `t + 1`) and `Fin 243`. -/
def tritsEquiv : (Fin 5 → Fin 3) ≃ Fin 243 :=
  (finFunctionFinEquiv : (Fin 5 → Fin 3) ≃ Fin (3 ^ 5))

/-- `tritsEquiv` is this packing: digit `i` of the byte is `t_i + 1`, little-endian. -/
theorem tritsEquiv_val (d : Fin 5 → Fin 3) :
    ((tritsEquiv d : ℕ) : ℤ) = pack5 (fun i => (d i : ℤ) - 1) := by
  unfold tritsEquiv; rw [finFunctionFinEquiv_apply]
  simp [pack5, Fin.sum_univ_five]

end Ternary
