# Native separate, joint and rescue experiment — 2026-11-19

**The first shared arithmetic interaction is real, but it does not explain most
of the final score interaction.** Book/context contributions first couple in the
shared attention quantizer. Fixing its maximum eliminates quantizer non-additivity,
yet preserves 89–145% of the final book-score interaction, with the same sign, in
all six fresh requests. A separate downstream-path crossing is exactly additive
at block-1 output and becomes non-additive inside block 2's input normalizer.

These are bounded causal results in one full d128/L4 recurrent toy, not a unique
learned algorithm or a production-model claim. The six fresh requests are **three
new task templates, each paired across books**, not six independent training
runs. The predictions were frozen before their intervention outcomes.

## What was run

- **218 complete native experimental continuations**, including separate and
  joint source removals, matched-value rescue/reproduction, and sham controls.
- **10 natural full conversations**, checked against the original native library
  on 2,506 ticks and **430,410,512 raw scalar comparisons**, all exact and all with
  the expected baseline behavior.
- **74 intervention-query comparisons**: native and lowered outputs agree in all;
  structured outputs also agree in the 72 within-domain checks. Two explicitly
  detected out-of-domain scalar transplants disagree with the high-level formula.
- **160 four-block probe checks** across 40 existing trajectories, with exact
  structured/lowered/native output equality on **27,480,320 scalars**, unchanged
  original output hashes, and checked native normalization captures.
- **18 tests passed**, including source replacement ordering, downstream consumers,
  shared and explicit arithmetic, capture precision/bounds, checked overflow before
  replacement, cleanup, and existing exporter/selector checks.

All 44 natural-to-natural shams and all 52 complete-quantizer rescue/reproduction
controls match their target full outcomes exactly: final state, records, skill
events and every decision-logit vector. Five diagnostic scalar reproductions
violate the compiled rounding contract; they remain in the archive and support
no mechanism claim. No runs raised a native execution exception, which is a
separate issue from remaining inside the lowering's mathematical domain.

## 1. The shared maximum is the first measured coupling

At the root's child-question BOS, remove head 0's weighted BOOK value (**B0**),
head 3's weighted current-BOS value (**C0**), or both (**BC0**). N keeps both.
For every measured quantity, `I = N − B0 − C0 + BC0`.

In the diagnostic book twins, the attended head vectors have exactly zero
interaction. Their shared absolute maximum does not:

| Request | Maximum in N | B0 | C0 | BC0 | Maximum interaction |
|---|---:|---:|---:|---:|---:|
| Book A, 11+15 | 221,994 | 187,292 | 221,994 | 74,284 | −113,008 |
| Book B, 11+15 | 187,578 | 187,578 | 75,713 | 74,332 | −1,381 |

The quantizer uses that maximum to choose codes and scale across all heads.
A different head can therefore change how the book contribution is represented
before output projection. This locates the first **measured operation boundary**
with non-additivity, not an individual minimal C branch or an independently learned
semantic feature. Some quantizer coupling follows directly from this architecture.

The critical intervention fixes the maximum to its own natural value in all four
conditions. On the six fresh requests, interaction in the quantizer tuple becomes
**exactly zero**. Attention projection then introduces only ±1-unit rounding
interaction per affected coordinate. Nevertheless, most of the final score
interaction remains:

| Fresh request | Original score I | I with fixed maximum | Retained signed ratio | Frozen P2 |
|---|---:|---:|---:|---|
| `['delegate', 9, 1, 0]` | -9,900 | -12,173 | 1.230 | pass |
| `['delegate', 9, 1, 1]` | -171,063 | -152,637 | 0.892 | pass |
| `['chain', 4, 2, 0, 3]` | -47,576 | -49,243 | 1.035 | pass |
| `['chain', 4, 2, 1, 3]` | 52,560 | 76,311 | 1.452 | pass |
| `['siblings', 10, 14, 0, 9, 1]` | -445,211 | -438,741 | 0.985 | pass |
| `['siblings', 10, 14, 1, 9, 1]` | -551,609 | -571,293 | 1.036 | pass |

The score is `logit(BOOK_B) − logit(BOOK_A)`, not a probability or a guarantee that
either book token is selected. Retention above 1 means fixing the maximum
increased the interaction. These ratios are intervention outcomes, not an additive
percentage attribution to operations. This does **not** make the quantizer irrelevant: its
complete representation remains on the causal path. It shows that the earliest
shared scalar is not sufficient to explain the large final non-additivity.

## 2. A complete representation rescues; a scalar or one branch may not

The diagnostic book-B example makes the distinction concrete. Both contributions
are still removed in each rescue below; only the listed intermediate is restored
to its same-request baseline value.

| Intervention | B−A margin | Token emitted at the expected book position | Final answer |
|---|---:|---|---|
| Natural | 729,507 | BOOK_B | label27 |
| Both contributions removed | −10,695 | NEST | UNKNOWN |
| Restore shared maximum | 9,212 | NEST | UNKNOWN |
| Restore quantizer codes only | 554,623 | BOOK_B | label27 |
| Restore quantizer scale only | −382,216 | BOOK_A | label1 |
| Restore codes **and** scale | 729,507 | BOOK_B | label27 |
| Restore FFN normalization tuple only | 117,920 | BOOK_B | label27 |
| Restore complete block output | 729,507 | BOOK_B | label27 |

Complete-quantizer restoration gives the full natural state/behavior, and inserting
the joint-ablation tuple into an intact run reproduces the joint-ablation state/
behavior. The same complete controls hold for the separately removed contributions
and across fresh requests. They validate the bottleneck and value intervention;
they are not a novel semantic explanation on their own.

Codes and scale work together. Restoring a scalar alone can alter task format or
choose the wrong book. Restoring the FFN normalization tuple recovers the book
and answer in this diagnostic example but does not restore the exact baseline
state or margin: a changed residual vector still bypasses that branch. The prior
chain exception remains an exception to a simple “partial rescue fixes behavior”
claim; its normalization-only rescue does not recover the natural answer.

## 3. The next block introduces a later nonlinear combination

Cross the downstream residual and FFN paths using four matched trajectories:
N; changed normalization in N; natural normalization in BC0; and BC0. These
variables are **whole downstream paths**, not pure book and context channels.
The comparison is distinct from the original head-removal factorial.

For both diagnostic twins and all six fresh requests:

1. Their crossed block-1 outputs are exactly additive, coordinate by coordinate.
2. The input vector to block 2 is therefore also exactly additive.
3. Its input normalizer produces a non-additive effective codes-times-scale vector.
4. The crossed final book scores are non-additive.

| Fresh request | Block-1 output interaction | Block-2 normalized coordinates with interaction | Crossed final score I | Frozen P3 |
|---|---:|---:|---:|---|
| `['delegate', 9, 1, 0]` | 0 | 128/128 | 533,060 | pass |
| `['delegate', 9, 1, 1]` | 0 | 128/128 | -443,740 | pass |
| `['chain', 4, 2, 0, 3]` | 0 | 128/128 | 165,755 | pass |
| `['chain', 4, 2, 1, 3]` | 0 | 128/128 | -201,464 | pass |
| `['siblings', 10, 14, 0, 9, 1]` | 0 | 128/128 | 267,170 | pass |
| `['siblings', 10, 14, 1, 9, 1]` | 0 | 128/128 | -691,795 | pass |

This is an observed later nonlinear combination with a final decision effect,
not merely the first addition of two numbers. The normalizer includes both
normalization and quantized representation; this study does not isolate every
internal operation within it. There is **no claim that block-2 normalization is
the sole or necessary mediator** of the final score, and no block-2-normalizer
rescue was performed. The result combines exact local value comparisons with
upstream branch-crossing interventions; further causal partitioning remains open.

## 4. The behavioral effect includes task construction

Reading the complete question changes the interpretation of the joint ablation.
For book B and 11+15:

```text
Natural: ASK BOS      BOOK_B 11 + 15 EQ   GO
Joint:   ASK BOS NEST BOOK_B 11 + 15 QEND GO
```

The second question is a **valid nested request of the wrong type**, not malformed
syntax and not a binary book swap. It retains the book and operands later in the
question, creates extra delegation, and reaches the compiled depth limit. The run
has three actors, no numerical skill event, and returns UNKNOWN. The book-A twin
shows the same task-type change. Compiled actor handling follows the changed
request; this is a learned task-construction change.

Fresh cases also show other outcomes. These are the actual tokens at the
baseline's expected book position:

| Fresh request | Natural | B0 | C0 | BC0 |
|---|---|---|---|---|
| `['delegate', 9, 1, 0]` | BOOK_A | BOOK_A | BOOK_A | NEST |
| `['delegate', 9, 1, 1]` | BOOK_B | BOOK_B | BOOK_B | BOOK_A |
| `['chain', 4, 2, 0, 3]` | BOOK_A | BOOK_B | BOOK_A | number 2 |
| `['chain', 4, 2, 1, 3]` | BOOK_B | BOOK_B | BOOK_B | number 2 |
| `['siblings', 10, 14, 0, 9, 1]` | BOOK_A | BOOK_A | number 9 | number 14 |
| `['siblings', 10, 14, 1, 9, 1]` | BOOK_B | BOOK_B | BOOK_B | number 9 |

A numeric token in that slot is not a valid book header. Scores alone cannot tell
whether the agent chose the wrong book, changed the delegated program type, or
failed to construct the expected request. The complete questions, actor records,
skill events and answers remain in the raw archive.

## Confirmation, invalid cases and scope

All three frozen predictions pass **6/6** fresh requests:

- P1: zero interaction before shared quantization, nonzero quantizer/projection interaction.
- P2: fixing the shared maximum retains the final score interaction's sign and at
  least half its magnitude; all original effects exceed the declared 1,000-unit
  informative threshold.
- P3: additive crossed block-1 output, non-additive block-2 normalization and final score.

This is a small, paired confirmation set on one checkpoint. It is not an estimate
of population-wide mechanism prevalence. The two previous exception contexts were
included diagnostically, not silently dropped or relabeled as fresh successes.

Five scalar reproductions are outside the 40-bit `round32` input bound, including
two checked explicitly against the structured reference. Lowered and native agree
there while the high-level formula differs. These expose the limits of arbitrary
intermediate replacement and are **excluded from semantic mechanism claims**.
Within-bound value patches can also be off the normal representation manifold;
rescue is evidence of scoped causal dependence, not proof that the model normally
uses that transplanted representation.

[Protocol](protocol.json), [follow-up](followup_plan.json),
[frozen confirmation](confirmation_plan.json), [summary](summary.json),
[query validation](query_validation.json), and [test output](tests.txt) record the
method and checks. [runs.json.gz](runs.json.gz) contains all 218 outcomes;
[query_probes.json.gz](query_probes.json.gz) contains the downstream captures;
[baselines.json.gz](baselines.json.gz) contains natural results and trace hashes.
See [reproduction and implementation](../../native_interaction_rescue.md).
