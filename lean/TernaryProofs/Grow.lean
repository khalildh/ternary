/-
T6. Function-preserving growth (grow/core.py, docs/grow.md).

* Depth: a layer whose output masters are zero is the identity on the residual stream (`zero_layer_identity`).
* FFN width: the codes of a half padded with zero projections are the old codes padded with zeros, with the same
  unit `ac` and norm `n` (`codes_pad`).
* Residual width: the fused RMSNorm + int8 quantization `inorm` (tern/intref_train.py:136-152) of a row padded with
  zero dims, with the mean-square divisor kept at the base width D0, is the old row's output padded with zeros, and
  its unit `a` is unchanged (`inorm_pad`), whatever the new gains are.
* Row scales: a row's absmax (which its scale is computed from) is unchanged by a permutation of the row
  (`--init shuffle`) and by new entries sampled from the row (`absmax_append_le`).
-/
import TernaryProofs.Isqrt
import TernaryProofs.Experts

namespace Ternary

open List

/-! ### Row maxima -/

/-- `max |l_i|` (0 for an empty row), as numpy's `np.abs(v).max(axis=-1)` on non-empty rows. -/
def absmax (l : List ℤ) : ℤ := (l.map abs).foldr max 0

theorem absmax_nonneg (l : List ℤ) : 0 ≤ absmax l := by
  unfold absmax; induction l with
  | nil => simp
  | cons x l ih => simp only [map_cons, foldr_cons]; exact le_max_of_le_right ih

theorem absmax_append (l l' : List ℤ) : absmax (l ++ l') = max (absmax l) (absmax l') := by
  unfold absmax; induction l with
  | nil =>
    simp only [nil_append, map_nil, foldr_nil]
    rw [max_eq_right]; exact absmax_nonneg l'
  | cons x l ih => simp only [cons_append, map_cons, foldr_cons, ih, max_assoc]

theorem absmax_replicate_zero (k : ℕ) : absmax (replicate k 0) = 0 := by
  unfold absmax; induction k with
  | zero => simp
  | succ k ih => simp only [replicate_succ, map_cons, foldr_cons, abs_zero, ih, max_self]

theorem absmax_pad (l : List ℤ) (k : ℕ) : absmax (l ++ replicate k 0) = absmax l := by
  rw [absmax_append, absmax_replicate_zero, max_eq_left (absmax_nonneg l)]

theorem le_absmax {l : List ℤ} {x : ℤ} (h : x ∈ l) : |x| ≤ absmax l := by
  unfold absmax; induction l with
  | nil => simp at h
  | cons y l ih =>
    simp only [map_cons, foldr_cons]
    rcases mem_cons.1 h with rfl | h'
    · exact le_max_left _ _
    · exact le_max_of_le_right (ih h')

/-- New entries no larger than the row's max leave the max (and the scale computed from it) unchanged. -/
theorem absmax_append_le (l extra : List ℤ) (h : ∀ e ∈ extra, |e| ≤ absmax l) :
    absmax (l ++ extra) = absmax l := by
  rw [absmax_append, max_eq_left]
  unfold absmax; induction extra with
  | nil => exact absmax_nonneg l
  | cons e extra ih =>
    simp only [map_cons, foldr_cons]
    exact max_le (h e mem_cons_self) (ih fun e' he' => h e' (mem_cons_of_mem _ he'))

/-- A permuted row has the same max (`--init shuffle`: the same row scales). -/
theorem absmax_le {l : List ℤ} {B : ℤ} (hB : 0 ≤ B) (h : ∀ x ∈ l, |x| ≤ B) : absmax l ≤ B := by
  unfold absmax; induction l with
  | nil => simpa using hB
  | cons y l ih =>
    simp only [map_cons, foldr_cons]
    exact max_le (h y mem_cons_self) (ih fun x hx => h x (mem_cons_of_mem _ hx))

theorem absmax_perm {l l' : List ℤ} (h : l.Perm l') : absmax l = absmax l' :=
  le_antisymm (absmax_le (absmax_nonneg _) fun x hx => le_absmax (h.subset hx))
    (absmax_le (absmax_nonneg _) fun x hx => le_absmax (h.symm.subset hx))

/-! ### Depth: zero output weights -/

/-- **zero_layer_identity** (paper Theorem 9.1): with an all-zero int16 master the int8 copy is 0, every product
`acc = Σ q8_k · 0` is 0, and `satc(x + clamp(rshr(0 · mult, s)))` is `x` for every residual value `x` (itself a
`satc` output). So a new layer with zero W_o and C computes x_m = x and x' = x_m. -/
theorem zero_layer_identity {x : ℤ} (hx : |x| ≤ 2 ^ 31 - 1) (mult : ℤ) (s : ℕ) {lim : ℤ} (hl : 0 ≤ lim)
    (q8 : List ℤ) :
    rshr 0 8 = 0 ∧ (q8.map (· * rshr 0 8)).sum = 0 ∧
      satc (x + clampc (rshr ((q8.map (· * rshr 0 8)).sum * mult) s) lim) = x ∧
      cubeOut ((q8.map (· * rshr 0 8)).sum) mult x = x := by
  have h0 : rshr 0 8 = 0 := rshr_zero 8
  have hs : (q8.map (· * rshr 0 8)).sum = 0 := by
    rw [h0]; induction q8 with
    | nil => simp
    | cons a l ih => simpa using ih
  refine ⟨h0, hs, ?_, ?_⟩
  · rw [hs, zero_mul, rshr_zero]; unfold clampc clamp
    rw [min_eq_left hl, max_eq_right (by linarith), add_zero]; exact satc_of_abs_le hx
  · unfold cubeOut; rw [hs, zero_mul, rshr_zero]
    rw [clampc_of_abs_le (by norm_num), add_zero]; exact satc_of_abs_le hx

/-! ### The norm with a base-width divisor -/

/-- `sign(v) ((|v| R + 2^31) >> 32)`: the absmax int8 quantizer's element (tern/intref_train.py:151). -/
def q8elem (R v : ℤ) : ℤ := Int.sign v * ((|v| * R + 2 ^ 31) / 2 ^ 32)

/-- `inorm(x, g, n)` (tern/intref_train.py:136-152): `(q, a)`; `n` is the mean square's divisor (the base width D0
for a grown model). EPS2 = 42950, NORM_BITS = 24, RSQ_FRAC = 7, F_A = 24. `isqrt` is `Nat.sqrt` (= the spec's
Newton, `isqrtSpec_eq`). -/
def inormL (x g : List ℤ) (n : ℤ) : List ℤ × ℤ :=
  let v := zipWith (fun xi gi => sat (rshr (xi * gi) 16) 32) x g
  let m := absmax v
  let s := (((bitlen (absmax x).toNat : ℕ) : ℤ) - 24).toNat
  let ms := ((x.map (fun xi => rshr xi s ^ 2)).sum) / n + 42950 / 2 ^ (2 * s)
  let r : ℤ := (Nat.sqrt (ms * 2 ^ 14).toNat : ℕ)
  let rms := r * 2 ^ s
  let a := if m > 0 then m * 2 ^ 31 / (127 * rms) else 0
  let R := if m > 0 then 127 * 2 ^ 32 / m else 0
  (v.map (q8elem R), a)

theorem sum_map_pad (f : ℤ → ℤ) (hf : f 0 = 0) (l : List ℤ) (k : ℕ) :
    ((l ++ replicate k 0).map f).sum = (l.map f).sum := by
  simp [map_append, sum_append, map_replicate, hf]

theorem zipWith_pad (f : ℤ → ℤ → ℤ) (hf : ∀ g, f 0 g = 0) (x g g' : List ℤ) (k : ℕ)
    (hl : x.length = g.length) (hk : g'.length = k) :
    zipWith f (x ++ replicate k 0) (g ++ g') = zipWith f x g ++ replicate k 0 := by
  rw [zipWith_append (by simpa using hl)]
  congr 1
  apply List.ext_getElem (by simp [hk])
  intro i h1 h2; simp [hf]

theorem q8elem_zero (R : ℤ) : q8elem R 0 = 0 := by simp [q8elem]

/-- **inorm_pad** (docs/grow.md "Residual width"): zero-padding a row (any gains on the new dims), with the divisor
kept at the base width, leaves `q` on the old dims and the unit `a` unchanged, and gives `q = 0` on the new dims. -/
theorem inorm_pad (x g g' : List ℤ) (k : ℕ) (n : ℤ) (hl : x.length = g.length) (hk : g'.length = k) :
    inormL (x ++ replicate k 0) (g ++ g') n = ((inormL x g n).1 ++ replicate k 0, (inormL x g n).2) := by
  have hv := zipWith_pad (fun xi gi => sat (rshr (xi * gi) 16) 32)
    (fun gi => by simp [rshr_zero, sat, clamp]) x g g' k hl hk
  unfold inormL
  simp only [hv, absmax_pad]
  rw [sum_map_pad (fun xi => rshr xi _ ^ 2) (by simp [rshr_zero])]
  simp [map_append, map_replicate, q8elem_zero]

/-! ### The codes of a half -/

/-- One half's codes (tern/intref_hybrid.py:793-805): `(c8, ac, n)` with `CQ` levels and `EPS_CODE = 4295`. -/
def codesL (P : List ℤ) (CQ : ℤ) : List ℤ × ℤ × ℤ :=
  let m := absmax P
  let Rq := if m > 0 then CQ * 2 ^ 32 / m else 0
  let n : ℤ := (Nat.sqrt ((P.map (· ^ 2)).sum + 4295).toNat : ℕ)
  (P.map (q8elem Rq), m * 2 ^ 32 / (CQ * n), n)

/-- **codes_pad** (docs/grow.md "FFN width"): new zero projections leave the half's absmax, its l2 norm `n` and
unit `ac` and the old codes unchanged; the new codes are 0, so every pair code reading a new unit is 0. -/
theorem codes_pad (P : List ℤ) (k : ℕ) (CQ : ℤ) :
    codesL (P ++ replicate k 0) CQ = ((codesL P CQ).1 ++ replicate k 0, (codesL P CQ).2) := by
  unfold codesL
  simp only [absmax_pad]
  rw [sum_map_pad (· ^ 2) (by norm_num)]
  simp [map_append, map_replicate, q8elem_zero]

/-- A new unit's pair codes are 0: `xy_ij = c8x_i c8y_j` with `c8x_i = 0`. -/
theorem pair_new_zero (cy : ℤ) : (0 : ℤ) * cy = 0 := zero_mul cy

end Ternary
