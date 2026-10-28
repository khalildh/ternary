# Recursive generalization in the integer hybrid: a pilot

**Status: pilot and follow-up done (2026-10-27).** Follow-up, under a protocol comparable to Goodfire's (blind
simulation on held-out documents, strict thresholds; [results](#follow-up-results-2026-10-27)): sparse-dictionary
features of the codes are 87% one main job / 3% related / 3% unrelated / 8% unexplained, close to Goodfire's neurons;
the FFN's own units are not (raw codes 10 / 0 / 25 / 65, top bilinear units 15 / 10 / 10 / 65, bilinear units across
the spectrum 5 / 8 / 18 / 70); heads 40 / 20 / 5 / 35. Pilot short answer: the raw code coordinates are mostly *not* clean (29 of 45
unexplained) and no cleaner than random rotations of the code space, so the code basis is not privileged; the bilinear SVD
units are cleaner (23 of 45 with one job or related jobs, vs 13 of 45), and the attention heads are the cleanest
(17 of 24), the reverse of the predicted order for (b) vs (c). Related multi-job units outnumber unrelated ones in
every kind, but the development traces cannot tell root from branch: in 13 of 16 related units every job is already there
at the first kept checkpoint (10% of training). Goodfire's "Neural Networks Are Already Clean" (Cammarata 2026,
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

### What was run

All on the CPU (`TERN_DEVICE=cpu TERN_NO_GPU=1`, 2 threads, `nice`), beside the L8 training run; peak RSS 1.7 GB
(3.0 GB once, for the bit-for-bit check against lens/patching.py). scripts/research_recgen/:

| step | script | time |
|---|---|---|
| check the forward (codes c8 and heads' O equal to HybridRef's, 8 windows) | check_forward.py | ~1 min |
| activations of the final checkpoint, 4096 windows (1.06 ms / token) | collect.py | 3.6 min |
| units, judge files (A only), judge-free proxies | units.py | ~3 min |
| the judge's explanations as predicates, committed before scoring | explanations.py | (reading) |
| scoring on B | score.py | ~1 min |
| 13 checkpoints x 1024 B windows | dev_collect.sh | 14 min |
| development traces | dev.py | ~2 min |

Outputs in runs/recgen/ (judge_{a,b,c}.md are what the judge read; scores.json, summary.json, dev.json, proxies.json).

### Deviations from the protocol

- **The coverage thresholds were applied to the 24 contexts shown** (16 top + 8 from ranks 17-200), with a main job
  at >= 2/3 of them (not ~80%) for "one job": the tail sample is more varied than the top, and many units sat at
  60-75%. Units near the line are listed below as borderline; the B scores are the check.
- **One predicate reads the next token** (b.L10.u5+: "the next token is an -ing verb"). Its activation is a
  prediction of what follows, and no left-context description fits.
- **Near-duplicate windows.** Windows are random offsets, so a long document can give several top contexts
  (a tkinter `jan22=Button(text=` file, a `traj.phases` numeric log, one 19th-century novel). They inflate a few top
  lists (a.L2.x70+, a.L2.x3+, b.L10.u10-); the B split is by window, not by document, so B can share documents with A.

### Counts

Pre-registered class: the judge's class on A, moved to unexplained when its explanation loses on B (BA < 0.6). 95%
Wilson intervals in brackets.

| kind | n | one job | related jobs | unrelated jobs | unexplained | B verdicts win / tie / lose | median BA |
|---|---|---|---|---|---|---|---|
| (a) raw code coordinates | 45 | 7 (16%) [8-29%] | 6 (13%) [6-26%] | 3 (7%) [2-18%] | 29 (64%) [50-77%] | 7 / 24 / 14 | 0.64 |
| (b) bilinear SVD units | 45 | 13 (29%) [18-43%] | 10 (22%) [13-36%] | 6 (13%) [6-26%] | 16 (36%) [23-50%] | 10 / 27 / 8 | 0.68 |
| (b) without the 5 boundary-token units | 40 | 8 (20%) | 10 (25%) | 6 (15%) | 16 (40%) | | |
| (c) attention heads | 24 | 12 (50%) [31-69%] | 5 (21%) [9-40%] | 1 (4%) [1-20%] | 6 (25%) [12-45%] | 8 / 10 / 6 | 0.67 |
| Goodfire, Qwen3-32B neurons | | ~90% | ~7% | | 2-4% | | |

The judge's own classes on A, before B: (a) 7 / 6 / 5 / 27, (b) 14 / 11 / 6 / 14, (c) 16 / 6 / 2 / 0. B moved 2 + 2 + 6
units to unexplained (and no unit the judge called unexplained was promoted: the pre-registration does not allow it).

By layer (pre-registered; one / related / unrelated / unexplained): (a) L2 3 / 4 / 2 / 6, L6 1 / 2 / 1 / 11, L10 3 / 0 / 0
/ 12; (b) L2 6 / 4 / 2 / 3, L6 2 / 2 / 2 / 9, L10 5 / 4 / 2 / 4; (c) L2 5 / 2 / 0 / 1, L6 5 / 1 / 1 / 1, L10 2 / 2 / 0 / 4.
Layer 6 is the least readable for both FFN kinds; layer 2 the most.

"Explained" (one + related): (a) 13 / 45 vs (b) 23 / 45, Fisher two-sided p = 0.052 (0.18 without the boundary-token
units); (a) vs (c) 13 / 45 vs 17 / 24, p = 0.001; (b) vs (c) p = 0.13. Unrelated (superposition) is rare in every kind
and not different between (a) and (b) (3 vs 6, p = 0.48).

An exploratory B-only class (the jobs whose predicates cover >= 15% of B's 50 top contexts) gives (a) 23 / 4 / 3 / 15,
(b) 31 / 3 / 2 / 9, (c) 14 / 4 / 0 / 6: the judge's predicates are narrow (median recall 0.34 at a median fpr of 0.01), so
on B second jobs often fall under 15% and units read as one job. It is reported for completeness; it is not the
pre-registered count.

**The scores are low against Goodfire's.** Most explanations tie: they are specific (false positives ~1-5% of random
positions) but recall only a third of the held-out top contexts, because they are keyword lists and token families
written from 24 contexts. The "unexplained" share is therefore an upper bound for what an explanation of this form can
capture, more than a measure of the unit's mess; the comparison between kinds (same judge, same predicate language) is
the result, the absolute rates are not comparable with Goodfire's.

### Raw coordinates are not a privileged basis (judge-free)

Over many more units, the share of a unit's 100 top A contexts taken by its single most common current token (and the
median effective number of distinct tokens there), for every raw coordinate (both poles), 160 random unit directions
per layer in the same code halves (both poles), the top 20 eigen-directions of each half's unfolding of C (both poles),
and the top 40 bilinear units (both poles):

| layer | raw (320) | random directions (320) | C's mode eigen-directions (80) | bilinear units (80) |
|---|---|---|---|---|
| 2 | 0.20 / 31 tokens | 0.20 / 33 | 0.25 / 32 | 0.36 / 12 |
| 6 | 0.16 / 40 | 0.17 / 39 | 0.22 / 30 | 0.22 / 34 |
| 10 | 0.15 / 47 | 0.14 / 45 | 0.19 / 32 | 0.20 / 45 |

Share of units whose top token holds >= 50% of the top 100: raw 6.9 / 2.5 / 1.3%, random 5.9 / 3.1 / 0.9%, bilinear 25 /
7.5 / 10% (layers 2 / 6 / 10). **A raw code coordinate is exactly as token-selective as a random direction in its code
half**: the int8 absmax rounding and the ternary weights do not privilege the coordinates enough to show. The
directions the weights single out (C's unfoldings, and more so the bilinear pairs) are more selective. This is the
hypothesis's part (a), and it does not depend on the judge.

### Examples (raw contexts in runs/recgen/judge_*.md; scores on B)

**Clean, one job.** *b.L2.u10-* (layer 2, the 11th output direction of C, its top singular pair): the list ' and'
after a comma, "A, B, and C". 188 of its 200 top A contexts are ' and'; on B recall 0.98, fpr 0.00, BA 0.99.

    their heritage, culture, language, beliefs,[[ and]] experiences - all
    the Mississippi River. Thousands of Creeks, Chickasaws,[[ and]] Choctaws fought
    George Washington, Thomas Jefferson, Benjamin Franklin,[[ and]] Alexander Hamilton.

A raw coordinate that is clean: *a.L10.y33+*, the preposition governed by the preceding verb or adjective ("map[[ to]]",
"aware[[ of]]", "given[[ on]]", "compared[[ to]]"), BA 0.81. A head: *c.L2.h6*, the second conjunct after "and" / "or"
(attends the conjunction, p ~0.95), BA 0.99.

**Recursive branch, with its axis.** *b.L2.u3+*: the copula ' is' after a subject noun phrase ("Atopic dermatitis[[ is]] a
chronic", "Alabama[[ is]] one of the"; 132 of the top 200) and the assignment ' =' in code ("delta_weights_h_o[[ =]]
np.zeros", "self.knn_classifier[[ =]] KNeighbors"; 45 of 200). Axis: syntactic, the predication / definition operator
after a subject; the same pair recurs at layer 6 (*b.L6.u7+*: ' is' / ' was' after a subject and the operand of a code
'==' comparison). B: BA 0.96, the ' is' job covers 0.84 and the '=' job 0.10 of the held-out top 50.
A head with a branch: *c.L10.h5*, tokens inside a quotation attend its opening quote ("'Nothing is decided[[ yet]],'"
attends "'", p 1.00; "the ‘[[size]]’" attends "‘"), and the tail extends to other delimited spans: `_Henry_` italics
(attends "_"), "$$W = X^2 + 3XY^[[2]]" (attends "$$"), a table cell (attends "|"). Axis: format, the opening delimiter of
the current span. B: BA 0.80, the quote job 0.48 and the other-delimiter job 0.16.

**Superposition (unrelated jobs).** *a.L2.x56-* (raw x code 56, negative pole): forms of "come" ("A grim look of
amusement[[ came]] over", "out[[ came]] a tiny kitten", "a deep and loud voice[[ coming]] from above") and ' the' in
technical / math prose ("Since we have defined[[ the]] direction", "as written,[[ the]] integral is just"), plus math
variables ("u(x) = x^2 and[[ v]](x)"). No shared feature the judge could name. B: BA 0.86, the two jobs cover 0.42 and
0.32 of the held-out top 50 at false-positive rates 0.00 and 0.03, so both are real. Also *a.L6.x30+* (the digit '0',
"[[0]].79", "[[[0]]]", and "issued" / "wrote" / "written": "John Kerry[[ issued]] a striking statement"; BA 0.83) and
*b.L6.u1-* (infinitival ' to', "I fail[[ to]] see", and ' =' in equations, "variable X[[ =]] a + (", 0.22 / 0.22 on B).

**Typical unexplained raw coordinate.** *a.L6.x67-*: "examining", "Reptiles", "Password", "assess", "valid",
"analyze", "Validate", "speaker", "obtener", "Analyzing", "Ceramics", "Describes", "Neighbor": 157 distinct tokens in its
top 200; the best predicate (analysis verbs) recalls 0.12 on B.

**Boundary-token units.** Five of the 45 bilinear units (b.L2.u0+, u5-, b.L6.u3-, u6+, b.L10.u1-) fire on <BOS> (and
<|end|>), perfectly (BA 0.90-1.00): the cube writes a large, fixed output at a segment boundary (an attention-sink
partner, docs/integer_hybrid.md). They are clean but trivial, hence the row without them.

### Development

25 multi-job units (every (a) and (b) unit classed related or unrelated), at the 13 kept checkpoints, on 1024 fixed B
windows (runs/recgen/dev.json; a job needs >= 5 contexts in the final's top 1% to be traced).

- **Matching.** A raw coordinate's activations correlate 0.73-0.80 with the final's at step 31744 and rise smoothly to 1.
  A bilinear unit held at the final's directions correlates 0.62-0.85 at 31744; but the best of the step's *own* top-20
  bilinear units of that layer correlates only 0.13-0.78 at 31744 (median ~0.4) and reaches 0.9 around step 269824-
  293632: the bilinear units are not stable units early in training. The output directions of C (and so which pairs
  are "top") rotate late; the code directions they read exist earlier.
- **Rise.** In 13 of the 16 related units every job is already at more than half its final strength at step
  31744 (10% of training): uninformative. Two support recursive generalization weakly: *b.L6.u7+* (' is' after a subject
  at 31744, the code '==' operand at 39680) and *b.L10.u2+* (participle after an auxiliary at 31744, the verb-prefix
  piece re- / out- / mis- at 39680). One contradicts it: *b.L6.u9+*, whose named root (inner pieces of proper names)
  rises at 39680, after the digit-inside-a-number branch (31744). One checkpoint apart, with z-scores that move by
  ~0.5 between neighbouring checkpoints, none of the three is more than suggestive.
- **A late job in a superposition unit.** *b.L6.u1-*: infinitival ' to' is at full strength from 31744 (z 1.8-2.0); the '='
  / ':' in equations job stays at z 0.4-1.0 until step 158720 and jumps to 2.1 at 190464 (between the two checkpoints, still in the stable lr
  phase: the decay began at step 190,470, docs/long_context_phase.md). That is the clearest "second job appears later" trace in the pilot, and it is in a unit
  whose jobs the judge found unrelated.
- The z-scores mostly grow slowly over training for every job (sharpening rather than sprouting), e.g. b.L10.u2+'s
  prefix job 2.2 -> 4.9, b.L10.u7+'s motion words 4.8 -> 6.1.

### What supports and what contradicts the hypothesis

Supports:
- (a) Raw code coordinates look mixed: 64% unexplained, against Goodfire's 2-4% for Qwen3 neurons, and they are no more
  token-selective than random rotations of the code space (the judge-free proxy). The l2-normalized, bilinear code
  space has no privileged basis.
- (b) The weight-chosen bilinear units are cleaner than the raw coordinates (51% vs 29% explained, p = 0.05; more
  token-selective in the proxy at every layer), and their multi-job units are more often related (10) than unrelated
  (6).
- Related multi-job units outnumber unrelated ones in all three kinds (6 vs 3, 10 vs 6, 5 vs 1), with nameable axes
  (copula -> assignment, quote -> other delimiters, name pieces -> number digits).

Contradicts or qualifies:
- (c) The heads are not in between: they are the cleanest kind (71% explained, 50% one job; six layer-2 / layer-6 heads
  are textbook previous-token / construction heads). The prediction ranked them below the bilinear units.
- Even the bilinear units are far from Goodfire's 90% one-job: 36% unexplained (40% without the boundary units), most
  of it at layer 6. A bilinear "unit" (one singular pair for one output direction) may not be the model's unit
  either: the FFN's write along u is a sum over 80 pairs, and the top pair's identity is unstable until late training.
- Development: no evidence either way. At the kept checkpoints the jobs of related units are already there at 10% of
  training; the one clear late-appearing job is in an "unrelated" unit.

### Caveats

- **One judge** (an LLM, the author of this doc), who also wrote the hypothesis; the predicates were committed before
  scoring (git history: explanations.py precedes score.py's results), but the A-side classes are judgment calls, and
  borderline units (main job at 55-65% of the shown contexts: a.L2.y63+, a.L6.x1-, a.L10.x33-, a.L10.x70+, b.L2.u1+,
  b.L2.u8+, b.L6.u0-, b.L6.u8-) would flip between unexplained and one job under a looser rule.
- **Pilot size**: 45 / 45 / 24 units, 50 held-out positives each; the intervals are wide (+-12-15 points).
- **Predicate language**: keyword / regex predicates on a few tokens of context are weaker explainers than an LLM
  simulator; they favour units whose job is a token family (heads, list ' and') over units whose job is semantic or
  positional. Kinds are compared under the same handicap.
- **Held-out data**: data/mix-next/valid.bin (never trained on), split by window, not by document.
- **Unit choice**: (a) are random coordinates, (b) are the *top* output directions of C, (c) are all heads; part of (b)'s
  advantage may be selection by weight energy (C's mode eigen-directions, also selected, sit between raw and bilinear
  in the proxy).
- **Development**: the earliest kept checkpoint is 10% into training; the strengths are measured on contexts chosen at
  the final checkpoint, which biases every job toward looking present early; the rise criterion (half the final
  strength) is coarse.
- lens/explain.py's own audit (positives / near misses written from the explanation) was not run: with no Claude
  calls or server here, the predicate scoring stands in for it.

## Follow-up: a protocol comparable to Goodfire's (pre-registered 2026-10-27, before any v2 unit was looked at)

The pilot's explanations were keyword rules scored by detection, its split was by window, and its thresholds were
loosened while judging. The follow-up redoes the classification under one protocol for every kind, closer to Goodfire's
and OpenAI's automated interpretability (Bills et al. 2023: explain, then *simulate*). Scripts: scripts/research_recgen/
v2_*.py; outputs under runs/recgen/v2/.

**Split by document.** valid.bin's documents end with <|endoftext|> (id 0). Each document goes to A (70%) or B (30%) by a
fixed hash of its index; a window is kept only if every document it touches is in the same split.

**Units** (fixed seeds, layers 2 / 6 / 10):
- (a) raw code coordinates: 20 of the pilot's 45 (random subset);
- (b) top bilinear units: 20 of the pilot's 40 non-boundary top-15 units (random subset);
- (c) attention heads: 20 of the 24 (random subset);
- (d) sparse-dictionary features: no dictionary trained on next6 exists (sae/ and runs/ hold MLX-trained SAEs of older
  checkpoints, and MLX is off-limits beside the training run), so a small TopK SAE is trained here on the CPU, in numpy,
  per layer, on the 160-dimensional codes a^ (x | y) of split-A documents only: 640 latents, k = 8, Adam, unit-norm
  decoder columns. 40 features drawn at random from the alive ones (firing on >= 0.1% of A tokens), ~13 per layer;
- (e) bilinear units across the spectrum: 40 output directions u_k of C drawn uniformly at random from ranks 15..767
  (stratified: ~13 per layer), each with its M_u's top singular pair, activation as (b). Clean rate is reported by rank
  bin (15-99, 100-299, 300-767).

**Boundary units.** A unit whose top 20 A contexts are >= 50% <BOS> / <|end|> is a boundary unit: reported separately,
left out of every count.

**Judging (A only).** Per unit the judge sees its 20 top A contexts (one per window, the token marked, 12 tokens before,
3 after; for heads also the most-attended key), writes a natural-language explanation as one to three jobs, and labels
each of the 20 contexts with the job that covers it (or none). Classes, applied as written:
1. **one job**: one job covers >= 16 of the 20 (>= 80%) and no other job covers >= 3;
2. **related jobs**: two or more jobs each cover >= 3 (>= 15%), together >= 16, and the judge names the shared feature
   (axis: surface / semantic / syntactic / format);
3. **unrelated jobs**: the same coverage, no shared feature named;
4. **unexplained**: the jobs together cover fewer than 16.

**Simulation (B only, blind).** Per unit, 8 snippets of 14 tokens from B, in a shuffled order: 4 around the maximum of
4 windows drawn from the unit's 20 top B windows (the maximum at a random offset 4..13 of the snippet) and 4 at random B
positions. The judge, seeing only the explanation and the tokens, writes a predicted activation 0-10 for every token
(unlisted tokens: 0) in runs/recgen/v2/pred_<kind>.txt *before* the true activations are read (they are in a separate
key file, opened only by v2_score.py). Scores: the Pearson correlation of predicted and true activations over the unit's
112 tokens (true: the pole-signed activation clipped at 0; for heads |O_h| as is), and the detection AUROC of each
snippet's maximum prediction (top snippets vs random ones). **An explanation fails if its detection AUROC is below 0.75**;
a failing unit is counted unexplained, whatever its class on A. Correlation is reported, not used as a gate.

**Audit.** On a subset (2 units of each kind, chosen after judging, before testing), lens/explain.py's protocol: 4
positives and 4 near misses written from the explanation alone, plus 2 distant controls, committed before they are run;
shares against the unit's maximum over all 4096 windows, scored with lens/explain.py's `report` (STRONG 0.30, the
win / lose separation rule). The texts run through scripts/research_recgen/common.py's exact forward (lens/explain.py's
server path computes the full 177,147-wide head at every position, beyond the memory budget here).

**The Goodfire-comparable table** maps one job -> "one main job", related -> "two related jobs", and reports unrelated and
unexplained separately (Goodfire's unexplained 2-4% would include both), with 95% Wilson intervals.

## Follow-up results (2026-10-27)

**What ran** (CPU, 2 threads, `nice`; peak RSS 1.6 GB): `v2_units.py` (the document split: 2748 A / 1171 B windows, 177
dropped for straddling both; the TopK SAEs: 3000 Adam steps per layer on ~173k A rows, fraction of variance unexplained
0.29 / 0.36 / 0.39 at layers 2 / 6 / 10, all 640 latents alive at >= 0.1%; the units; the judge and simulation files),
the judge's labelled explanations (`explanations_v2.py`, committed before any simulation), the blind predictions
(`v2_pred/pred_<kind>.txt`, committed before the key was read), `v2_score.py`, and the audit (`v2_audit.py` on the texts
of `v2_audit_tests.py`, committed before running). About 2 h, most of it reading and predicting.

### The table comparable to Goodfire's

95% Wilson intervals. Boundary units (>= 50% of the top contexts on <BOS> / <|end|>) are left out and counted apart.
"Fails simulation": units moved to unexplained because the blind detection AUROC was below 0.75.

| kind | n | one main job | two+ related jobs | unrelated jobs | unexplained | sim. corr (mean) | sim. AUROC (mean) | fails simulation |
|---|---|---|---|---|---|---|---|---|
| (a) raw code coordinates | 20 | 2 (10%) [3-30] | 0 (0%) [0-16] | 5 (25%) [11-47] | 13 (65%) [43-82] | 0.44 | 0.80 | 5 |
| (b) top bilinear units (ranks 0-14) | 20 | 3 (15%) [5-36] | 2 (10%) [3-30] | 2 (10%) [3-30] | 13 (65%) [43-82] | 0.47 | 0.78 | 8 |
| (c) attention heads | 20 | 8 (40%) [22-61] | 4 (20%) [8-42] | 1 (5%) [1-24] | 7 (35%) [18-57] | 0.38 | 0.81 | 7 |
| (d) TopK SAE features (codes, 640 latents, k 8) | 39 | 34 (87%) [73-94] | 1 (3%) [0-13] | 1 (3%) [0-13] | 3 (8%) [3-20] | 0.76 | 0.90 | 3 |
| (e) bilinear units, ranks 15-767 | 40 | 2 (5%) [1-17] | 3 (8%) [3-20] | 7 (18%) [9-32] | 28 (70%) [55-82] | 0.33 | 0.72 | 17 |
| Goodfire, Qwen3-32B neurons | | ~90% | ~7% | (in unexplained) | 2-4% | | | |

Boundary units: one of the 40 SAE features (d.L10.f350: <BOS> inside a window); none of the v2 (a) / (c) / (e) units
(the pilot's 5 boundary units were excluded from (b)'s sampling). Two SAE features fire on the first token after a
window's BOS whatever it is (d.L10.f181 ' a', d.L10.f570 ' '): position artifacts of the windowing, counted as one job
above (without them, 32 of 37).

Classes from the labels alone, before the simulation gate: (a) 2 / 0 / 5 / 13, (b) 4 / 4 / 3 / 9, (c) 12 / 7 / 1 / 0,
(d) 36 / 1 / 1 / 1, (e) 2 / 3 / 9 / 26.

**Clean rate (one + related) vs bilinear rank** ((b) and (e) together; the output direction's rank among C's 768):

| ranks | n | one + related | mean sim. corr |
|---|---|---|---|
| 0-14 | 20 | 5 (25%) [11-47] | 0.47 |
| 15-99 | 4 | 0 [0-49] | 0.17 |
| 100-299 | 12 | 2 (17%) [5-45] | 0.33 |
| 300-767 | 24 | 3 (13%) [4-31] | 0.35 |

The clean rate falls from the top ranks but not to zero far down the spectrum (u227 at rank 227: ' is' after a subject;
u541 at rank 541: ' and' / ',' after a predicate adjective). The (e) units that are not unexplained are more often
*unrelated* (9 of 14 by labels) than in any other kind.

**Audit** (lens/explain.py's `report`, test texts written from the explanation). Wins: d.L2.f547 (' just'), d.L6.f314
(create / build / design), e.L2.u227 (' is'), e.L2.u428 (' of' / ' ='), c.L10.h5 (inside a quotation). Loses: a.L2.x56,
a.L6.x30, b.L2.u3, b.L6.u9, c.L2.h5. In every loss the positives beat their near misses (separation 0.69-1.00; e.g.
b.L2.u3 positives 0.43-0.79 of the unit's maximum, near misses 0.30-0.46; c.L2.h5 0.64-0.88 vs 0.35-0.37); they lose on
"positives no more often strong than the near misses", because ordinary text already reaches STRONG = 30% of the
maximum for these dense units (a raw code is a coordinate of a unit vector; a head's output norm never falls near zero).
The sparse SAE features and the two (e) units, near zero off their job, win.

### Examples

- **SAE, one job, simulated almost perfectly:** d.L2.f547, ' just' (20 of 20 top contexts: "the speed v of the
  ball[[ just]] before it strikes", "I'll[[ just]] go with the"); simulation correlation 1.00, AUROC 1.00; audit wins
  (positives 0.78-0.84 of max; "only / merely / simply" near misses 0.00-0.61). Most SAE features are like it: 'more',
  'place', 'word(s)', '^', 'New' (New York / Orleans), the pointer names `current` / `.next`, exception names after
  `raise`, money amounts.
- **SAE, related jobs:** d.L6.f146, a hyphen joining a compound ("non[[-]]secure", "high[[-]]availability",
  "window[[-f]]raming"), and on 3 of 20 a capital F starting a word at a line start ("⏎[[F]]oothills", "⏎[[F]]ulfilled"),
  linked by the '-f' / '-F' pieces (axis: surface).
- **SAE, the one unrelated pair:** d.L2.f162, ' until' ("remained in office[[ until]] 1781") and the token after '(' or
  '@' in Python ("@[[classmethod]]", "class Cat[[(Animal]]").
- **Raw coordinate, unrelated:** a.L6.x1-, single capital letters / name initials ("William[[ G]]. Quirk", "[[Z]]aanstad"),
  12 of 20, and general content words after 'various' / 'consider', 6 of 20.
- **Head, one job:** c.L2.h5, the word after 'in' in fixed phrases (in fact / order / addition / terms / turn), attending
  'in' at p ~0.99; simulation correlation 0.93.

### Old protocol vs new

| | pilot (v1) | follow-up (v2) |
|---|---|---|
| split | by window | by document (hash of the document index) |
| what the judge reads | 16 top + 8 tail contexts | 20 top contexts, each labelled with its job |
| explanation | keyword / regex predicates | natural-language jobs |
| score | predicate recall / fpr: 50 B tops vs 1000 random (BA) | blind token-level simulation of 8 B snippets: correlation, detection AUROC |
| thresholds | ~80% pre-registered, applied at 2/3 (a deviation) | 16 / 20 and 3 / 20, applied as written |
| (a) one + related | 13 / 45 (29%) | 2 / 20 (10%) |
| (b) one + related | 23 / 45 (51%) | 5 / 20 (25%) |
| (c) one + related | 17 / 24 (71%) | 12 / 20 (60%) |
| (d), (e) one + related | - | 35 / 39 (90%); 5 / 40 (13%) |

The strict thresholds lower every kind, the FFN units most, but keep the order: heads above top bilinear units above raw
coordinates; the SAE features are far above all three.

### Comparison with Goodfire

Under a protocol close to theirs (explain from top activations, simulate blind on held-out documents), **the units of
this model that look like Goodfire's neurons are sparse-dictionary features, not any basis of the FFN itself**: 87% one
main job, 3% related, 3% unrelated, 8% unexplained, against Goodfire's ~90 / 7 / 2-4 for Qwen3-32B neurons. The FFN's own
units are the opposite: 10% one job and 65% unexplained for the raw codes, no better (15% / 65%) for the weight-chosen
top bilinear units, and worse (5% / 70%) deeper in the spectrum. "How clean are this model's neurons" has no single
answer, because the triadic FFN has no privileged basis to ask it of (the pilot's proxy: raw coordinates are exactly as
selective as random rotations), while a learned sparse basis of the same 160-dimensional code space is about as clean as
Goodfire's neurons. Two limits: a TopK SAE with k = 8 is *trained* to be sparse, so its one-job rate is partly by
construction (it leaves 29-39% of the code variance unexplained, which may be the mixed part), unlike a SwiGLU neuron;
and monosemantic dictionary features are the standard finding of dictionary learning, whose necessity is what Goodfire
dispute.

On recursive generalization itself: among multi-job units, related ones are not more common than unrelated ones here
(v2 classes over all kinds: 10 related, 16 unrelated; by labels 15 vs 19), whereas Goodfire find related second jobs
(~7%) more common than everything unexplained (2-4%). The spectrum bilinear units carry most of the unrelated pairs. The
pilot's development traces gave no evidence for or against root-before-branch (13 of 16 related units had every job at
10% of training). In this model, the native FFN units look like superposition plus noise; whether a basis is privileged
(or learned to be sparse) decides how clean the units look, more than generalization does.

### Caveats (follow-up)

- **One LLM is judge, explainer and simulator.** The simulator predicted from the explanation alone and without the key,
  but it had read the A contexts the explanation came from, unlike a separate simulator model. The predictions are
  committed (`scripts/research_recgen/v2_pred/`) and can be checked against runs/recgen/v2/key.json.
- **Small samples**: 20 / 20 / 20 / 39 / 40 units, 8 snippets each (4 top, 4 random): a unit's AUROC moves in steps of
  1/16 and its correlation rests on 112 tokens. The intervals above are wide.
- **The SAE is small and quick** (3000 steps, k = 8, 4x, FVU 0.29-0.39), trained on the codes rather than the residual
  stream, on the same valid.bin sample (its A documents) that the units are judged on; a dictionary trained on train.bin
  would be the cleaner test. MLX (sae/) was off-limits beside the training run.
- **Thresholds applied as written**, also where they bite: b.L10.u3+ (20 of 20 contexts in one job) fails on simulation
  AUROC 0.59; c.L2.h2 (the chat-transcript head) fails because none of its B snippets showed a transcript; the
  long-range lookup heads (c.L10.h0 / h1 / h4) cannot be simulated from 14-token snippets.
- Heads are simulated on |O_h|, which is never near zero, so their correlations are low even when the job is right.
