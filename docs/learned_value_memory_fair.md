# Shared-cue comparison with the earlier factor memory

**Scope correction:** this comparison uses a learner restricted to pair rules. It is a pair-rule baseline, not a port of the earlier higher-order factor model. The [higher-order Tern experiment](learned_value_memory_higher_order.md) directly tests signed versions of the saved learned factors on these same cues.

The [16-role Tern experiment](learned_value_memory.md) gave the discrete pair learner its own pair-rule task. This follow-up tests it on the **earlier experiment's task families and exact saved test cues**. The comparison program, dataset extraction, learner, and metric calculation are Tern programs; no Python training or evaluation was rerun.

## Protocol

[The Tern data-preparation program](../examples/prepare_value_memory_fair_cases.tern) reads the earlier experiment's saved `raw.csv` and retains the middle-clue, partial-cue `factorized` rows. The original random-eight-role table was not separately saved, so [a second Tern program](../examples/recover_prior_random8_table.tern) reconstructs its 128 bits from 90 distinct held-out target contexts and 474 original answer-count equations. Propagation resolved every bit; all equations were checked after recovery. [The replay program](../examples/learned_value_memory_fair.tern) computes **both models'** held-out last-role accuracy and per-query all-answer F1 on those same targets and cues. The prior model is rescored from its saved angles, gains, and cutoff in Tern; its training is not rerun.

For each task and seed, the Tern learner receives the **same number** of positive training states as the earlier model, sampled from that task's valid states with every saved test target excluded. The original training and validation state IDs were not saved, so the two models did **not** see identical training associations. The old model also used validation negatives to select its cutoff and rank, while this learner uses only training positives. The evaluation cases and F1 definition are identical; the training procedure and exact training split are not.

For this comparison, the pair learner admits any signed pair constraint that has zero violations in its training positives. It may learn zero, one, or several clauses. That prevents forcing eight spurious clauses onto a task that has no pair rule. The eight-pair task from the preceding experiment remains a positive control for the architecture.

## Results

Numbers below pool five seeds and the original middle-clue queries. The original F1 column comes from the saved per-query results. The next column independently rescores the saved floating factor model in Tern. All new pair-model results are computed in Tern. Target accuracy is the last-role choice on each unique held-out target, with pair-model ties assigned to bit 0.

| Task | Old target accuracy | Original F1 | Tern rescore F1 | Tern pair target accuracy | Tern pair F1 | Clauses learned |
|---|---:|---:|---:|---:|---:|---:|
| Eight-role parity | 100% | 0.991 | 0.989 | 48.5% | 0.667 | 0 |
| Two four-role parity rules | 100% | 0.960 | 0.960 | 58.5% | 0.439 | 0 |
| Eight-role copy (first = last) | 99.2% | 0.969 | 0.966 | 100% | 1.000 | 1 |
| Sixteen-role parity | 100% | 0.995 | 0.995 | 47.3% | 0.667 | 0 |
| Random eight-role rule | 44.6% | 0.498 | 0.496 | 56.9% | 0.695 | 0 |

Tern's rescore reproduced the old per-query F1 on **3,459 of 3,470** cases and reproduced every old target-accuracy total. Eleven query F1 values differed; the likely cause is small differences in trigonometric and floating point evaluation between runtimes near the saved cutoff. The largest displayed mean F1 change is 0.003. The published original F1 values remain the reference for the earlier model; these numerical differences do not affect the comparison's pattern.

The pair learner wins on the pairwise copy rule and fails to learn parity. For both global parity rows, F1 0.667 is the **accept-everything baseline**: precision is 0.5, recall is 1, and the learner includes every held-out target without knowing the missing bit. Its near-chance target accuracy exposes that limitation. On the two-four-role task, accepting everything gives F1 0.439 for the saved cue distribution. The earlier floating factor model captured those higher-order relations.

On the random rule, the pair learner's F1 **0.695 exceeds the old 0.498**, but it learned **zero clauses** and accepted every candidate. Its 56.9% last-role accuracy is a test-split tie outcome from always choosing bit 0, not a learned prediction. That row illustrates why F1 alone is a poor signal of useful recovery when a broad output set gets substantial recall. It does not mean the pair learner generalized to the random table. The reconstructed table is used by the benchmark's data generator and evaluator; the pair learner receives only the sampled training positives.

The new learner's own 16-role pair task still achieved exact recovery of 192 unseen valid states from 64 examples, and Tern's value-sharing mode sped up its all-open return-all query by about 3×. The shared-cue test narrows the conclusion: that result comes from learning reusable **pair constraints**, not from a general replacement for the earlier factorized energy.

## Reproduce

The committed [case file](../examples/learned_value_memory_fair_cases.tsv) and [random-rule table](../examples/learned_value_memory_random8_table.txt) were extracted from the prior branch's `factorized_nway_energy_results/raw.csv` using Tern. The saved prior models are included as extracted `.npy` arrays in [value_memory_prior_models](../examples/value_memory_prior_models); `unzip -p` extracted the arrays from the original `.npz` files without retraining or scoring. To recreate the cases and table from the prior raw file:

```bash
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/prepare_value_memory_fair_cases.tern --run -- \
  /path/to/old/raw.csv \
  examples/learned_value_memory_fair_cases.tsv \
  examples/learned_value_memory_noisy_cases.tsv
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/recover_prior_random8_table.tern --run -- \
  /path/to/old/raw.csv examples/learned_value_memory_random8_table.txt
```

To rerun the comparison on this branch:

```bash
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/learned_value_memory_fair.tern --run -- \
  examples/learned_value_memory_fair_cases.tsv \
  examples/learned_value_memory_random8_table.txt \
  examples/value_memory_prior_models \
  examples/learned_affine_models.tsv \
  examples/learned_quantized_models.tsv \
  examples/learned_value_memory_noisy_cases.tsv
```

The [full results](../examples/learned_value_memory_fair_results.txt) include each seed's learned clauses, query count, F1, target accuracy, and target inclusion. The file contains **3,470 saved queries**, all scored in the five rows above.
