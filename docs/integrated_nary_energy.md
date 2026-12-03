# Continuous n-ary energy with sparse tensor cells in Tern

The earlier [integration probe](integrated_nary_memory.md) used a discrete affine-parity learner. This follow-up uses the **continuous categorical product energy** from the earlier [factorized n-way experiment](https://github.com/khalildh/ternary/blob/codex/sparse-associative-memory/experiments/sparse_associative_memory/factorized_nway_energy_report.md) and trains it **from random initialization in Tern**. The [program](../examples/integrated_nary_energy.tern) also builds materialized signed sparse tensor cells from the **same training tuples**. It evaluates energy alone, tensor alone, and their union on identical candidate sets. The [raw run](../examples/integrated_nary_energy_results.txt) records every seed and condition.

## Model and protocol

The energy is `E(x) = −sum_r gain[r] × product_i factor[i,r,x_i]`, with `factor[i,r,0] = sqrt(2) cos(theta[i,r])` and `factor[i,r,1] = sqrt(2) sin(theta[i,r])`. Tern trains angles and gains with Adam and single-role-flip pseudolikelihood on complete positive associations. All tasks use **rank 4, 200 steps, and three seeded starts**, with one start per split. This fixes capacity and budget in advance; it does **not** reproduce the earlier Python experiment's rank/restart selection or 500-step fitting. The energy cutoff is the highest energy among the training positives, with no test labels used to tune it.

The tensor is the same width-8, sparsity-2 signed-code store as in the discrete probe. Each stored tuple makes 32 random matching writes into aggregated cells. Its cutoff is the lowest stored-tuple score, recalibrated from training tuples after the separate ~20% cell-deletion condition. Both models see exactly the same stored half of the valid tuples. The remaining half is withheld. The fixed random-rule table is seeded in Tern; neither model sees it, except through positive training tuples.

For a cue with missing roles and error budget `e`, the true set is **all rule-valid tuples within `e` mismatches on observed roles**. A bounded exhaustive search enumerates every candidate in that cue ball before either readout. Thus the energy can produce withheld completions even when the tensor has no matching cell. The union accepts either readout, without mixing rankings. Exact training-set membership is consulted only to label returned answers `observed` or `predicted but unrecorded`; it does not generate or filter answers.

The run covers parity at arity 5 and 8, two independent four-role parity rules, eight-role copy, and an eight-role random-table control. Each of three seeds contributes eight held-out source tuples. Every source produces cues with one or multiple erased roles, with zero or one wrong observed bit, at 0% and ~20% cell loss. The code checks one angle and one gain derivative against finite differences, then verifies that the source tuple falls within its cue-error ball, that tensor proposals cannot suppress an energy answer, and that observed/unrecorded labels partition returned answers. Training loss fell from roughly 0.69–0.78 initially to 0.0004–0.0011 on the parity tasks; copy and random losses fell less, as the raw model lines show.

## Result: more recall, too many false answers

The table pools 24 cues per row in the harder condition: two missing roles for parity 5 or three for eight-role tasks, **one corrupted observed bit**, and no cell deletion. Each entry is `TP / FP / FN`; F1 is computed from those pooled counts. A valid answer can occur in more than one cue.

| Task | Energy alone | Tensor alone | Union | Energy F1 → union F1 |
|---|---:|---:|---:|---:|
| Parity 5 | 110 / 0 / 82 | 90 / 66 / 102 | 110 / 66 / 82 | 0.728 → 0.598 |
| Parity 8 | 566 / 0 / 10 | 525 / 516 / 51 | 575 / 516 / 1 | 0.991 → 0.690 |
| Two four-role rules | 291 / 82 / 21 | 204 / 518 / 108 | 295 / 536 / 17 | 0.850 → 0.516 |
| Copy 8 | 540 / 158 / 68 | 556 / 233 / 52 | 602 / 318 / 6 | 0.827 → 0.788 |
| Random 8 | 479 / 298 / 98 | 514 / 516 / 63 | 565 / 555 / 12 | 0.708 → 0.666 |

The tensor rescues **9** energy misses on parity 8 and **62** on copy 8, but also adds many invalid tuples. The union's F1 falls on every task. With ~20% of tensor cells deleted, the same pattern remains: parity-8 union is `573 / 513 / 3`, copy-8 union `605 / 363 / 3`, and random-8 union `568 / 557 / 9`. The recalibrated tensor cutoff can lower after cell deletion, so this condition is not guaranteed to have lower recall or fewer false positives.

The energy model itself generated withheld valid completions. On the selected zero-loss cues it returned **311 of 321 valid unrecorded parity-8 answer occurrences** and **241 of 309 copy-8 occurrences**. The union raised those to 320 and 303, respectively, while increasing false answers. On random 8, the energy recovered 186 of 284 valid unrecorded occurrences; this includes candidate sets that also contain stored positives and is not evidence that the random mapping was learned for new inputs.

The lower parity-5 F1 despite near-zero training loss reflects the positive-only cutoff: it accepted only 110 of 192 valid cue completions. A low pseudolikelihood loss is not by itself a calibrated return-all boundary. Copy also found a weaker local solution under the fixed single-start budget. These runs are not a direct accuracy comparison with the earlier Python checkpoint or its validation-tuned threshold.

## Cost and limits

The inference energy has `rank × (roles + 1)` floating parameters: **24** at arity 5 or **36** at arity 8, about **192 or 288 bytes** as float64 values before Tern list overhead. The tensor averaged about **121 occupied cells** at arity 5 and **834–1,476** at arity 8 across tasks. A packed cell address plus 32-bit counter would take roughly **0.7–10.3 KB** at these sizes. Exact-membership bitsets would require 4 bytes for five roles or 32 bytes for eight roles. These are logical packed lower bounds, **not measured Tern process memory**; the program's maps, sets, lists, and training optimizer state use more.

The query scores every candidate in the bounded error ball and every `2^N` tensor code-coordinate combination for a candidate. It therefore does not yet offer efficient arbitrary-`N` retrieval. The saved run includes component and total query timings, but local timing changed between runs; the key conclusion is the answer-set comparison, not a speed claim.

This test corrects the integration scope: the combined model now includes an energy **trained in Tern**, not only quantized masks or a parity-only learner. Its simple union still fails the precision test. A future combined readout needs a learned acceptance rule or better calibrated tensor evidence, evaluated on held-out valid and invalid tuples without using unrecorded tuples as automatic negatives.

## Reproduce

```bash
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_energy.tern --run \
  > examples/integrated_nary_energy_results.txt
```

The `TERN_COMPILER=python` setting selects the compiler frontend; all fitting, tensor writes, query scoring, and evaluation run in the Tern program. The output prints the 15 fitted models and 120 query-condition summaries.
