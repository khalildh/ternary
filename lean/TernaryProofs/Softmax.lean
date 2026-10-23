/-
T4 (part 2). The integer softmax's normalization `p = ((e << f) + (S >> 1)) // S` (tern/intref.py:211,
tern/intref_hybrid.py:725 (`probs`, f = 15), tern/intref_train.py:215 (`loss`, f = 24), tern/intref_head2.py:35
(inference, f = 30)): ranges, the row's mass, exact zeros; masked / dead keys and skipped tiles contribute exactly 0;
the attention backward is zero wherever p is; and the two-level inference product.
-/
import TernaryProofs.Exp

namespace Ternary

open Finset BigOperators

/-- The rounded division of the softmax: `((e << f) + (S >> 1)) // S`. -/
def rdivp (e S : ℤ) (f : ℕ) : ℤ := (e * 2 ^ f + S / 2) / S

theorem rdivp_spec {e S : ℤ} (f : ℕ) (hS : 0 < S) :
    S * rdivp e S f ≤ e * 2 ^ f + S / 2 ∧ e * 2 ^ f + S / 2 < S * (rdivp e S f + 1) := by
  unfold rdivp
  refine ⟨Int.mul_ediv_self_le hS.ne', ?_⟩
  have := Int.lt_ediv_add_one_mul_self (e * 2 ^ f + S / 2) hS; linarith

theorem half_bounds (S : ℤ) (hS : 0 < S) : 0 ≤ S / 2 ∧ 2 * (S / 2) ≤ S ∧ S ≤ 2 * (S / 2) + 1 := by omega

theorem rdivp_nonneg {e S : ℤ} (f : ℕ) (he : 0 ≤ e) (hS : 0 < S) : 0 ≤ rdivp e S f := by
  unfold rdivp; apply Int.ediv_nonneg _ hS.le
  have := half_bounds S hS; positivity

/-- **rdivp_le_one**: a probability is at most `2^f` (one) when `e ≤ S` (paper Lemma 2.5): Q15 attention
probabilities are in `[0, 2^15]` and fit uint16 (not int16: `2^15` is attained by a row with one live key). -/
theorem rdivp_le {e S : ℤ} (f : ℕ) (he : e ≤ S) (hS : 0 < S) : rdivp e S f ≤ 2 ^ f := by
  obtain ⟨h1, _⟩ := rdivp_spec (e := e) f hS
  have hb := half_bounds S hS
  have hp : (0:ℤ) < 2 ^ f := two_pow_pos' f
  have : S * rdivp e S f < S * (2 ^ f + 1) := by nlinarith
  have := lt_of_mul_lt_mul_left this hS.le; omega

/-- The rounding error: `|p S - e 2^f| ≤ S / 2` (paper Lemma 2.5). -/
theorem rdivp_err {e S : ℤ} (f : ℕ) (hS : 0 < S) :
    S * rdivp e S f - e * 2 ^ f ≤ S / 2 ∧ -(S / 2) - 1 ≤ S * rdivp e S f - e * 2 ^ f := by
  obtain ⟨h1, h2⟩ := rdivp_spec (e := e) f hS
  have := half_bounds S hS; constructor <;> linarith

/-- **rdivp_eq_zero_iff**: a key's probability is exactly 0 iff `e 2^f + S/2 < S` (for `e ≥ 0`); in particular
iff `e < (S - S/2) / 2^f` rounded up: in Q15, roughly `e < S / 2^16`. -/
theorem rdivp_eq_zero_iff {e S : ℤ} (f : ℕ) (he : 0 ≤ e) (hS : 0 < S) :
    rdivp e S f = 0 ↔ e * 2 ^ f + S / 2 < S := by
  unfold rdivp
  have hb := half_bounds S hS
  have hn : 0 ≤ e * 2 ^ f + S / 2 := by have := two_pow_pos' f; positivity
  constructor
  · intro h; by_contra hc; push_neg at hc
    have : 1 ≤ (e * 2 ^ f + S / 2) / S := by rw [Int.le_ediv_iff_mul_le hS]; linarith
    omega
  · intro h; exact Int.ediv_eq_zero_of_lt hn h

/-- A zero exp has probability exactly 0. -/
theorem rdivp_zero {S : ℤ} (f : ℕ) (hS : 0 < S) : rdivp 0 S f = 0 :=
  (rdivp_eq_zero_iff f le_rfl hS).2 (by have := half_bounds S hS; simp; omega)

/-- **softmax_mass** (paper Corollary 2.6): over `n` keys with any integer exps `e_j` and `S = Σ e_j > 0`,
`2^(f+1) - n ≤ 2 Σ p_j ≤ 2^(f+1) + n`, i.e. `|Σ_j p_j - 2^f| ≤ n / 2`. No condition relating `n` and `S`.
(Q15 attention over T = 1024 keys: the row's mass is within `2^15 ± 512`.) -/
theorem softmax_mass {ι : Type*} (s : Finset ι) (e : ι → ℤ) (f : ℕ)
    (hS : 0 < ∑ j ∈ s, e j) :
    2 ^ (f + 1) - (s.card : ℤ) ≤ 2 * ∑ j ∈ s, rdivp (e j) (∑ i ∈ s, e i) f ∧
      2 * ∑ j ∈ s, rdivp (e j) (∑ i ∈ s, e i) f ≤ 2 ^ (f + 1) + s.card := by
  set S := ∑ i ∈ s, e i
  have hb := half_bounds S hS
  have up : S * ∑ j ∈ s, rdivp (e j) S f ≤ S * 2 ^ f + s.card * (S / 2) := by
    rw [mul_sum]
    calc ∑ j ∈ s, S * rdivp (e j) S f ≤ ∑ j ∈ s, (e j * 2 ^ f + S / 2) :=
          sum_le_sum fun j _ => (rdivp_spec f hS).1
      _ = S * 2 ^ f + s.card * (S / 2) := by rw [sum_add_distrib, ← sum_mul]; simp; ring
  have lo : S * 2 ^ f + s.card * (S / 2) + s.card ≤ S * ∑ j ∈ s, rdivp (e j) S f + s.card * S := by
    have : ∑ j ∈ s, (e j * 2 ^ f + S / 2 + 1) ≤ ∑ j ∈ s, S * (rdivp (e j) S f + 1) :=
      sum_le_sum fun j _ => by have := (rdivp_spec (e := e j) f hS).2; linarith
    rw [sum_add_distrib, sum_add_distrib, ← sum_mul] at this
    simp only [sum_const, nsmul_eq_mul, mul_one, mul_add, sum_add_distrib] at this
    rw [mul_sum]; linarith
  have h2 : (2:ℤ) ^ (f + 1) = 2 * 2 ^ f := by ring
  constructor
  · have : S * (2 ^ (f + 1) - s.card) ≤ S * (2 * ∑ j ∈ s, rdivp (e j) S f) := by nlinarith
    exact le_of_mul_le_mul_left this hS
  · have : S * (2 * ∑ j ∈ s, rdivp (e j) S f) ≤ S * (2 ^ (f + 1) + s.card) := by nlinarith
    exact le_of_mul_le_mul_left this hS

/-! ### Masked keys, dead keys, skipped tiles -/

/-- **masked_sum**: the masked exps (`e_j = 0` off the mask, tern/intref_hybrid.py:721-724) sum to the sum over the
allowed keys only (paper Lemma 8.1). -/
theorem masked_sum {ι : Type*} [DecidableEq ι] (s : Finset ι) (allow : ι → Prop) [DecidablePred allow]
    (g : ι → ℤ) : ∑ j ∈ s, (if allow j then g j else 0) = ∑ j ∈ s.filter allow, g j :=
  (sum_filter allow g).symm

/-- **zero_terms_sum**: dropping terms that are exactly 0 does not change a sum: skipping every key (or tile of keys)
whose contribution is 0 (masked, a dead exp, a zero probability) leaves the integer unchanged. -/
theorem zero_terms_sum {ι : Type*} [DecidableEq ι] (s : Finset ι) (F : ι → ℤ) (live : ι → Prop)
    [DecidablePred live] (h : ∀ j ∈ s, ¬ live j → F j = 0) : ∑ j ∈ s, F j = ∑ j ∈ s.filter live, F j := by
  rw [sum_filter]; apply sum_congr rfl; intro j hj; split_ifs with hl
  · rfl
  · exact h j hj hl

/-- **tile_skip** (paper Theorem 8.2): keys split into disjoint tiles; a tile all of whose terms are 0 can be
skipped: the sum over the live tiles equals the sum over all keys. (Window / diffusion block skipping, PRs #101,
#111, #115: masked tiles; and tiles whose probabilities are all 0.) -/
theorem tile_skip {ι κ : Type*} [DecidableEq ι] [DecidableEq κ] (tiles : Finset κ) (t : κ → Finset ι)
    (hd : (tiles : Set κ).PairwiseDisjoint t) (F : ι → ℤ) :
    ∑ j ∈ tiles.biUnion t, F j = ∑ b ∈ tiles.filter (fun b => ∃ j ∈ t b, F j ≠ 0), ∑ j ∈ t b, F j := by
  rw [sum_biUnion hd]
  apply (sum_filter_of_ne _).symm
  intro b _ hb; by_contra hc; push_neg at hc
  exact hb (sum_eq_zero hc)

/-- Blockwise passes (attend_3pass, the recomputed attention, tern/intref_hybrid.py:741-768): the row sum over
disjoint key blocks is the sum of the blocks' sums, in any order. -/
theorem blocks_sum {ι κ : Type*} [DecidableEq ι] (tiles : Finset κ) (t : κ → Finset ι)
    (hd : (tiles : Set κ).PairwiseDisjoint t) (F : ι → ℤ) :
    ∑ j ∈ tiles.biUnion t, F j = ∑ b ∈ tiles, ∑ j ∈ t b, F j := sum_biUnion hd

/-- The running maximum over blocks is the maximum over their union (pass 1 of attend_3pass). -/
theorem blocks_max {ι κ : Type*} [DecidableEq ι] (tiles : Finset κ) (t : κ → Finset ι)
    (h : (tiles.biUnion t).Nonempty) (h' : tiles.Nonempty) (hne : ∀ b, (t b).Nonempty) (S : ι → ℤ) :
    (tiles.biUnion t).sup' h S = tiles.sup' h' (fun b => (t b).sup' (hne b) S) := by
  apply le_antisymm
  · apply sup'_le; intro j hj
    obtain ⟨b, hb, hjb⟩ := mem_biUnion.1 hj
    exact le_sup'_of_le _ hb (le_sup' S hjb)
  · apply sup'_le; intro b hb; apply sup'_le; intro j hj
    exact le_sup' S (mem_biUnion.2 ⟨b, hb, hj⟩)

/-- A dead key: a score at least `1408206` (Q16, 21.49 nats) below the row maximum has exp 0, hence probability 0. -/
theorem dead_key_prob {s m S : ℤ} (f : ℕ) (hS : 0 < S) (h : s - m ≤ -1408206) :
    rdivp (iexp (s - m)) S f = 0 := by
  rw [iexp_eq_zero h]; exact rdivp_zero f hS

/-- **attn_bwd_zero**: the attention backward is zero wherever the probability is: `dS = rshr(p (dP - rd), 15)`
and `dS' = rshr(dS isq, 15)` vanish for `p = 0` (tern/intref_hybrid.py:893-894), so dQ, dK^ (sums of dS' terms)
and dV^ (sums of p dO terms) may skip every key (tile) with `p = 0`. -/
theorem attn_bwd_zero (dP rd isq : ℤ) : rshr (rshr (0 * (dP - rd)) 15 * isq) 15 = 0 := by
  simp [rshr_zero]

/-! ### Row sums: ranges -/

/-- The row sum of the exps is at least `iexp 0 = 2^30 - 59441` (the maximum contributes it) and at most
`n · 1073682383`. -/
theorem row_sum_bounds {ι : Type*} (s : Finset ι) (d : ι → ℤ) (hd : ∀ j ∈ s, d j ≤ 0) (j0 : ι) (hj0 : j0 ∈ s)
    (h0 : d j0 = 0) :
    1073682383 ≤ ∑ j ∈ s, iexp (d j) ∧ ∑ j ∈ s, iexp (d j) ≤ s.card * 1073682383 := by
  constructor
  · have := single_le_sum (f := fun j => iexp (d j)) (fun j hj => (iexp_range (hd j hj)).1) hj0
    simp only [h0, iexp_zero] at this; exact this
  · have := sum_le_sum (fun j hj => (iexp_range (hd j hj)).2) (s := s) (f := fun j => iexp (d j))
    simp only [sum_const, nsmul_eq_mul] at this; unfold C3 at this; exact this

/-! ### The two-level head's inference product -/

/-- **head2_prod_le_group** (paper Proposition 6.2): with `pt ≤ 2^30` and `pg ≥ 0`,
`p(v) = rshr(pg pt, 30) ≤ pg`, and the product fits int64 when `pg ≤ 2^30`. -/
theorem head2_prod_le_group {pg pt : ℤ} (hg : 0 ≤ pg) (ht : pt ≤ 2 ^ 30) :
    rshr (pg * pt) 30 ≤ pg := by
  have := rshr_mono (show pg * pt ≤ pg * 2 ^ 30 by nlinarith) 30
  rwa [rshr_mul_pow] at this

theorem head2_prod_fits {pg pt : ℤ} (hg0 : 0 ≤ pg) (hg : pg ≤ 2 ^ 30) (ht0 : 0 ≤ pt) (ht : pt ≤ 2 ^ 30) :
    InI64 (pg * pt) := inW_of_bounds (lo := 0) (hi := 2 ^ 60) (by positivity) (by nlinarith) (by norm_num)
      (by norm_num)

end Ternary
