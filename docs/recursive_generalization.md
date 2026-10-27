# Recursive generalization in the integer hybrid: a pilot

**Status: pilot (2026-10-27).** Goodfire's "Neural Networks Are Already Clean" (Cammarata 2026,
https://already-clean.goodfire.com/) argues that apparent polysemanticity is mostly *recursive generalization*: a
neuron generalizes along one axis, then sprouts outward in ways that are easy to follow locally ("iy" -> "diy" -> "do
it yourself"). Generalization predicts that a unit's several jobs are locally related (they share a surface or
semantic feature); superposition predicts unrelated jobs. They report ~90% of Qwen3-32B neurons with one main job, ~7%
with two related jobs, 2-4% unexplained. This pilot asks the same question of `runs/next6/step_317449` (d768, 12
layers, F 80, the two-level head; docs/next_pretraining.md), whose FFN has no elementwise nonlinearity.

## Hypothesis (written before any unit was looked at)

The triadic FFN (docs/integer_hybrid.md, tern/intref_hybrid.py; docs/bilinear.md) l2-normalizes two code
projections a = p_x / |p_x|, b = p_y / |p_y| (each half of p = Wxy h) and writes y = sqrt(D0) C (a (x) b). The l2
norm is rotation-invariant and the cube is bilinear, so any rotations a -> R a, b -> S b with C -> C (R^T (x) S^T)
give the same function: nothing in the architecture makes the raw code coordinates a privileged basis (only the
int8 absmax rounding of the codes and the ternary / int8 weights are coordinate-wise). Prediction:

- (a) raw code coordinates a_i look mixed (more multi-job and unexplained units than Goodfire's ~10%);
- (b) the bilinear directions the weights single out (bilinear/: the top singular pair of M_u for the cube's top
  output directions u) look cleaner (one job, or related jobs);
- (c) attention heads in between.

If (a) is clean anyway, something else privileges the coordinates (the coordinate-wise int8 rounding, the ternary
weights).

## Pre-registered protocol and rubric (written before any unit was looked at)

**Units** (layers 2, 6, 10; seeds fixed in scripts/research_recgen/units.py):

- (a) *raw code coordinates*: 15 per layer drawn at random from the 160 (x and y halves), each with a random pole
  (+: its large positive values; -: its large negative ones). Activation: a^_i (the l2-normalized code, as
  lens/develop.py and lens/weak.py's scaled codes).
- (b) *bilinear SVD units*: per layer the top 15 output directions u_k of the cube (left singular vectors of C_real,
  D x F^2), and for each the top singular pair (a_1, b_1, sigma_1) of M_u = reshape(u^T C_real, F, F)
  (bilinear.core.svd_pairs). Activation: sqrt(D0) sigma_1 (a^ . a_1)(b^ . b_1), that component's exact write along
  u_k; the pole is random (u's sign is arbitrary).
- (c) *attention heads*: all 8 heads of each of the three layers (24). Activation: |O_h| (the head's output norm before
  the output projection); one pole.

**Data.** 4096 windows of 64 tokens (BOS + 63) at random offsets of data/mix-next/valid.bin (held out: never
trained on), 258,048 scored tokens; split by window into A (70%: the judge reads it) and B (30%: held out, used only
to score). Activations are the exact integer forward (checked bit for bit against lens/patching.py's HybridRef: the
codes c8 and the heads' outputs).

**What the judge sees** (one LLM: the author of this doc): per unit, its 16 top contexts in A (one per window, the
token marked, 12 tokens before and 3 after) and 8 more drawn from ranks 17-200 (the upper tail, where second jobs
show), with the most frequent current tokens among the top 200. For heads, also the most-attended key token of each
top context (attention probabilities of that layer, exact).

**Explanation and score** (lens/explain.py's rule, "an explanation must be specific enough to lose", made
mechanical): each job gets a one-line description and an executable predicate on the token and its left context
(scripts/research_recgen/explanations.py), written from A only. On B: positives = the 50 top contexts (one per
window), negatives = 1000 random scored positions. recall = share of positives the predicate (the union of the
unit's jobs) accepts, fpr = share of negatives it accepts, balanced accuracy BA = (recall + 1 - fpr) / 2. The
explanation **wins** if BA >= 0.75 and recall >= 0.5, **loses** if BA < 0.6, ties in between. Each job's coverage is
its share of B's positives.

**Classes** (by the judge on A, then checked on B):

1. **one job**: one description covers >= ~80% of the top contexts (no second job covers >= 15%).
2. **related jobs** (recursive branching): two or more jobs, each covering >= 15% of the top contexts, together
   >= ~80%, that share a feature the judge can name; the axis is recorded: *surface* (the same string / sub-word /
   token family), *semantic* (the same topic or category), *syntactic* (the same grammatical role / position), or
   *format* (code, markup, numbers).
3. **unrelated jobs** (superposition): two or more jobs, each >= 15%, with no shared feature the judge can name.
4. **unexplained**: no description covers >= 50% of the top contexts.

A unit placed in 1-3 whose explanation *loses* on B is moved to 4 (unexplained) in the final counts; a tie keeps its
class and is flagged. Counts are reported per kind with 95% Wilson intervals.

**Development** (part 2). For about 10 multi-job units of kind (b) (or (a)), the judge names before looking at the
traces which job is the *root* (the narrower / more central one the others share a feature with). Activations at
the 13 kept checkpoints (step_31744 ... step_317449) on 1024 fixed B windows; a coordinate keeps its index across
checkpoints (lens/develop.py: the trainer never permutes units); a bilinear unit keeps the final checkpoint's
directions (u_k, a_1, b_1), and its match is checked by the correlation of its activations with the final's. A job's
strength at a step is the mean pole activation on the positions its predicate accepts minus the mean over all
positions, in units of the step's standard deviation; its rise is the first step at which it reaches half its final
strength. Recursive generalization predicts the root rises no later than its branches; a branch rising first
contradicts it (ties at the first kept checkpoint, 10% into training, are uninformative).

## Results

(to be filled)
