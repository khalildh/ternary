/-
T7. The two-level (class-factored) head (tern/intref_head2.py:1-47).

Over the reals: with token scores `l_v`, groups `g(v)`, `p(g) = softmax over groups of the group scores` and
`p(v | g) = softmax of l over g's members`, the product `p(g(v)) p(v | g(v))` is a distribution over all tokens
(`head2_normalized`), log p(v) = log p(g) + log p(v | g) (`head2_log`), and when the group scores are the log group
sums of the flat exps, the product is exactly the flat softmax (`head2_flat`).

Over the integers (inference, Q30): the certified greedy argmax (paper Theorem 6.3): if every unscored group has
`pg < best`, no unscored token can beat `best` (`greedy_certified`), using `p(v) = rshr(pg pt, 30) ≤ pg`.
-/
import TernaryProofs.Softmax

namespace Ternary

open Finset BigOperators Real

section reals
variable {V G : Type*} [Fintype V] [Fintype G] [DecidableEq G]

/-- The members of group `g`. -/
def members (grp : V → G) (g : G) : Finset V := univ.filter (fun v => grp v = g)

/-- `p(v | g(v)) = exp(l_v) / Σ_{u ∈ g(v)} exp(l_u)`. -/
noncomputable def pIn (grp : V → G) (l : V → ℝ) (v : V) : ℝ :=
  exp (l v) / ∑ u ∈ members grp (grp v), exp (l u)

/-- `p(g) = exp(s_g) / Σ_h exp(s_h)`. -/
noncomputable def pGrp (s : G → ℝ) (g : G) : ℝ := exp (s g) / ∑ h, exp (s h)

theorem sum_members (grp : V → G) (F : V → ℝ) : ∑ g, ∑ v ∈ members grp g, F v = ∑ v, F v := by
  unfold members
  rw [← Finset.sum_fiberwise (s := univ) (g := grp) (f := F)]

omit [Fintype G] in
theorem members_sum_pos (grp : V → G) (l : V → ℝ) (v : V) : 0 < ∑ u ∈ members grp (grp v), exp (l u) :=
  sum_pos (fun u _ => exp_pos _) ⟨v, by simp [members]⟩

/-- **head2_normalized**: `Σ_v p(g(v)) p(v | g(v)) = 1` for any group scores `s` and token scores `l`, when every
group has a member (`check_groups`: every group has S = V / NG ≥ 1 tokens). -/
theorem head2_normalized [Nonempty V] (grp : V → G) (hsurj : ∀ g, ∃ v, grp v = g) (s : G → ℝ) (l : V → ℝ) :
    ∑ v, pGrp s (grp v) * pIn grp l v = 1 := by
  rw [← sum_members grp]
  have : ∀ g, ∑ v ∈ members grp g, pGrp s (grp v) * pIn grp l v = pGrp s g := by
    intro g
    obtain ⟨v0, hv0⟩ := hsurj g
    have hne : (members grp g).Nonempty := ⟨v0, by simp [members, hv0]⟩
    have hv : ∀ v ∈ members grp g, grp v = g := fun v hv => by simpa [members] using hv
    rw [sum_congr rfl (fun v hv' => by rw [pIn, hv v hv'])]
    rw [← mul_sum, ← sum_div]
    have : 0 < ∑ u ∈ members grp g, exp (l u) := sum_pos (fun u _ => exp_pos _) hne
    rw [div_self this.ne', mul_one]
  rw [sum_congr rfl (fun g _ => this g)]
  unfold pGrp; rw [← sum_div, div_self]
  exact (sum_pos (fun h _ => exp_pos _) ⟨grp (Classical.arbitrary V), mem_univ _⟩).ne'

/-- **head2_log**: `log p(v) = log p(g(v)) + log p(v | g(v))` (the two-level loss is the sum of the two levels'
cross-entropies). -/
theorem head2_log (grp : V → G) (s : G → ℝ) (l : V → ℝ) (v : V) :
    log (pGrp s (grp v) * pIn grp l v) = log (pGrp s (grp v)) + log (pIn grp l v) := by
  have h1 : 0 < pGrp s (grp v) :=
    div_pos (exp_pos _) (sum_pos (fun h _ => exp_pos _) ⟨grp v, mem_univ _⟩)
  have h2 : 0 < pIn grp l v := div_pos (exp_pos _) (members_sum_pos grp l v)
  exact log_mul h1.ne' h2.ne'

/-- **head2_flat**: with the group scores `s_g = log Σ_{v ∈ g} exp(l_v)` (the group sums of the flat softmax's
exps), the two-level product is exactly the flat softmax `exp(l_v) / Σ_u exp(l_u)`. -/
theorem head2_flat (grp : V → G) (hsurj : ∀ g, ∃ v, grp v = g) (l : V → ℝ) (v : V) :
    pGrp (fun g => log (∑ u ∈ members grp g, exp (l u))) (grp v) * pIn grp l v = exp (l v) / ∑ u, exp (l u) := by
  have hpos : ∀ g, 0 < ∑ u ∈ members grp g, exp (l u) := fun g => by
    obtain ⟨v0, hv0⟩ := hsurj g
    exact sum_pos (fun u _ => exp_pos _) ⟨v0, by simp [members, hv0]⟩
  unfold pGrp pIn
  simp only [exp_log (hpos _)]
  rw [sum_members grp (fun u => exp (l u))]
  have := hpos (grp v)
  have hZ : 0 < ∑ u, exp (l u) := sum_pos (fun u _ => exp_pos _) ⟨v, mem_univ _⟩
  field_simp

end reals

/-! ### Certified greedy (integers) -/

/-- **greedy_certified** (paper Theorem 6.3): tokens `v` in groups `g(v)` with `p(v) = rshr(pg(g(v)) pt(v), 30)`,
`pg ≥ 0`, `pt ≤ 2^30`. If `best` is attained by a scored token and every token of an unscored group has
`pg(g) < best`, then `best` is the maximum of `p` over all tokens. -/
theorem greedy_certified {V G : Type*} (toks : Finset V) (grp : V → G) (pg : G → ℤ) (pt : V → ℤ)
    (scored : Finset G) (best : ℤ) (hpg : ∀ g, 0 ≤ pg g) (hpt : ∀ v, pt v ≤ 2 ^ 30)
    (hbest : ∀ v ∈ toks, grp v ∈ scored → rshr (pg (grp v) * pt v) 30 ≤ best)
    (hstop : ∀ v ∈ toks, grp v ∉ scored → pg (grp v) < best) :
    ∀ v ∈ toks, rshr (pg (grp v) * pt v) 30 ≤ best := by
  intro v hv
  by_cases h : grp v ∈ scored
  · exact hbest v hv h
  · exact le_trans (head2_prod_le_group (hpg _) (hpt v)) (hstop v hv h).le

end Ternary
