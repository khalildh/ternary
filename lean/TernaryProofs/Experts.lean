/-
T5. The triadic FFN's cube as a sum of experts (scripts/research/moe_split.py; tern/intref_hybrid.py:476-484 `cube`).

    acc_d = Σ_{k < F²} xy_k C8_{d,k};   y_d = clampc(rshr(acc_d mult_d, 22), 2^31 - 1);   x'_d = satc(xm_d + y_d)

Splitting the F² pairs into disjoint groups (experts), summing each expert's int64 partial and applying the one
scale / round / clamp / residual after the sum gives the dense output exactly (`experts_exact`); rounding each expert
separately does not (`experts_round_each_ne`). Also the upcycling identity (paper Theorem 9.8).
-/
import TernaryProofs.Rshr

namespace Ternary

open Finset BigOperators

/-- The cube's epilogue on an accumulator (tern/intref_hybrid.py:480-484). -/
def cubeOut (acc mult xm : ℤ) : ℤ := satc (xm + clampc (rshr (acc * mult) 22) (2 ^ 31 - 1))

/-- **partition_sum** (paper Theorem 9.6): over a partition of the pairs into disjoint groups, the sum of the
groups' partial sums is the full sum. -/
theorem partition_sum {ι κ : Type*} [DecidableEq ι] (experts : Finset κ) (grp : κ → Finset ι)
    (hd : (experts : Set κ).PairwiseDisjoint grp) (F : ι → ℤ) :
    ∑ e ∈ experts, ∑ k ∈ grp e, F k = ∑ k ∈ experts.biUnion grp, F k := (sum_biUnion hd).symm

/-- **experts_exact**: dense = experts with one rounding after the sum, for every output column. -/
theorem experts_exact {ι κ : Type*} [DecidableEq ι] (experts : Finset κ) (grp : κ → Finset ι)
    (hd : (experts : Set κ).PairwiseDisjoint grp) (xy c : ι → ℤ) (mult xm : ℤ) :
    cubeOut (∑ e ∈ experts, ∑ k ∈ grp e, xy k * c k) mult xm =
      cubeOut (∑ k ∈ experts.biUnion grp, xy k * c k) mult xm := by
  rw [partition_sum experts grp hd]

/-- **experts_round_each_ne**: rounding every expert's output separately is not the dense output: two experts with
partial sums 1 and 1 at `mult = 2^21` round to 1 each (sum 2), the dense sum 2 rounds to 1. -/
theorem experts_round_each_ne :
    rshr (1 * 2 ^ 21) 22 + rshr (1 * 2 ^ 21) 22 = 2 ∧ rshr ((1 + 1) * 2 ^ 21) 22 = 1 := by decide

/-- **upcycle_exact** (paper Theorem 9.8): experts that are copies of one FFN (`y_e = y`) with integer gate weights
summing to `2^f` reproduce it exactly: `rshr(Σ_e g_e y, f) = y`. -/
theorem upcycle_exact {κ : Type*} (experts : Finset κ) (g : κ → ℤ) (f : ℕ) (y : ℤ)
    (hg : ∑ e ∈ experts, g e = 2 ^ f) : rshr (∑ e ∈ experts, g e * y) f = y := by
  rw [← sum_mul, hg, mul_comm, rshr_mul_pow]

end Ternary
