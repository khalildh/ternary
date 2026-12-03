# Higher-order learned factors in Tern

The earlier [pair-rule comparison](learned_value_memory_fair.md) changed the model class and could not answer whether Tern can learn higher-order recovery. This experiment includes a **Tern-only affine parity learner** trained on positive examples, with no Python checkpoint used in its learning or retrieval. It also separately quantizes factors from the earlier Python checkpoint to test whether that model's learned structure survives Tern's reusable discrete values. Both are signed-product models. The Python entry point only compiles the Tern programs.

## Tern-only learning from examples

The [Tern learner](../examples/learned_value_memory_fair.tern) takes positive training associations. It XORs each association with an anchor, uses binary Gaussian elimination to find parity constraints shared by every training example, and retains a basis of those constraints as signed-product factors. It then checks each factor against all training examples. The generated [affine models](../examples/learned_affine_models.tsv) contain the learned masks and signs; they do not come from the saved Python weights.

The original training IDs were unavailable, so Tern sampled fresh positive examples at the original training counts, excluding the original held-out targets. It used five controlled seeds. Evaluation used the **same 3,470 held-out middle-clue queries** and **3,470 one-erasure, one-observed-error cues** as the earlier experiment.

| Task | Tern-learned factors | Held-out target accuracy | Partial-cue F1 | Noisy-cue F1 |
|---|---|---:|---:|---:|
| Eight-role parity | `255` | 100% | 1.000 | 1.000 |
| Two four-role parity rules | `15`, `240` | 100% | 1.000 | 1.000 |
| Eight-role copy | `129` | 100% | 1.000 | 1.000 |
| Sixteen-role parity | `65535` | 100% | 1.000 | 1.000 |
| Random eight-role rule | none | 56.9% | 0.695 | 0.695 |

The structured tasks have exact recovery on these cues because their rules are affine parity constraints. The random-rule learner found no such constraint and returned every candidate. Its F1 reflects recall from that trivial answer set; its target accuracy is the result of breaking ties toward bit 0. This model did **not** learn the random mapping. Tern learned a restricted discrete factor family here; it did not train the earlier general real-valued CP energy model.

## What was ported

The earlier model scores `E(x) = -sum_r gain[r] * product_i factor[i,r,x_i]`, where each role has learned real-valued factors for bits 0 and 1. For each saved product term, Tern reads those factor values and records a role in a binary mask when its two values have opposite signs. That term then becomes a signed product character, equivalent to a parity constraint over the selected roles. Magnitudes are discarded, so each intermediate factor value is exactly `-1` or `+1` and can be shared by Tern's decision diagrams.

Tern uses newly sampled positive training states, with the original training count and all saved test targets excluded, to set each mask's required sign. It drops duplicate masks, empty masks, and masks that are inconsistent across the positives. This is **not a bit-for-bit quantization of the full continuous energy**: it discards magnitudes and uses an explicit positive-consistency filter. It tests whether the higher-order structure that the saved model learned survives a discrete, reusable-state representation. The independent learner above discovers its masks directly from the examples.

The saved model's sign masks reveal the relevant higher-order factors. All five eight-role parity fits contain mask `255` (all eight roles). All five sixteen-role parity fits contain `65535` (all sixteen). The two-four-role fits contain masks `15` and `240`; the copy fits contain `129`. Additional masks in some fits were removed by the consistency filter. The random-rule fits had no consistent nonempty mask.

## Recovery on the original cues

[The Tern replay](../examples/learned_value_memory_fair.tern) also scored the quantized model and the saved floating model on the same **3,470 original middle-clue queries**. It scored both Tern discrete models on **3,470 original noisy cues**, each with one erased role and tolerance for one observed-bit error. The original F1 values below are the previously saved results; Tern's independent float rescore agreed on 3,459 of 3,470 individual partial-query F1 values. Target accuracy is held-out last-role prediction.

| Task | Original target / F1 | Quantized Tern target / F1 | Retained masks |
|---|---:|---:|---:|
| Eight-role parity | 100% / 0.991 | **100% / 1.000** | `255` |
| Two four-role parity rules | 100% / 0.960 | **100% / 1.000** | `15`, `240` |
| Eight-role copy | 99.2% / 0.969 | **100% / 1.000** | `129` |
| Sixteen-role parity | 100% / 0.995 | **100% / 1.000** | `65535` |
| Random eight-role rule | 44.6% / 0.498 | 56.9% / 0.695 | none |

The structured rows recovered every valid completion with no false answer on these cues. For random-eight, the quantized model retained no mask and returned **every** candidate. Its F1 0.695 reflects high recall from that trivial output, and its 56.9% target accuracy is a tie outcome from always choosing bit 0. It did not learn the random mapping.

The noisy-cue check reached F1 **1.000** on all four structured tasks. The earlier saved F1 values on those same noisy queries were 0.995 for parity8, 0.971 for the two-four-role rule, 0.978 for copy8, and 0.994 for parity16. On random8, the quantized model again accepted everything (F1 0.695); the earlier model's saved noisy F1 was 0.569. The structured result therefore covers damaged cues as well as clean partial cues, within the stated one-error budget.

The earlier train and validation state IDs were not saved, so the discrete calibration uses different positive examples. The test targets and cues are identical. This is a stronger structural comparison than the pair-rule test, but it is still not a paired training run of the original optimizer in Tern.

## Native value-sharing retrieval

[The native `sup find` probe](../examples/learned_affine_sup.tern) also loads the **independently Tern-learned codes**. For seed 0 it enumerates all assignments with both forced diagram and forced dense modes. Both modes exactly matched an independent ordinary Tern evaluator, with no missing or duplicate answers:

| Task | Assignments | Returned answers | Diagram median | Dense median |
|---|---:|---:|---:|---:|
| Eight-role parity | 256 | 128 | 127 µs | 91 µs |
| Two four-role rules | 256 | 64 | 179 µs | 158 µs |
| Eight-role copy | 256 | 128 | 97 µs | 86 µs |
| Sixteen-role parity | 65,536 | 32,768 | 2.75 ms | 2.75 ms |

The same probe run on **quantized Python-support codes** gave:

| Task | Assignments | Returned answers | Diagram median | Dense median |
|---|---:|---:|---:|---:|
| Eight-role parity | 256 | 128 | 209 µs | 141 µs |
| Two four-role rules | 256 | 64 | 291 µs | 256 µs |
| Eight-role copy | 256 | 128 | 158 µs | 141 µs |
| Sixteen-role parity | 65,536 | 32,768 | 4.03 ms | 4.55 ms |

These are one local invocation with 21 calls per mode and vary between invocations. Another parity16 invocation measured 2.97 ms for diagrams and 2.82 ms for dense lanes. The discrete factors **do** have exact repeated values, and Tern's diagram mode preserves the full answer set, but this probe does **not** establish a reliable speedup on parity. Returning 32,768 parity16 answers dominates query cost. The earlier 16-role pair-rule task returned only 256 answers and showed about a 3× diagram speedup; output size changes the result.

## Reproduce

The [partial cases](../examples/learned_value_memory_fair_cases.tsv), [noisy cases](../examples/learned_value_memory_noisy_cases.tsv), [recovered random table](../examples/learned_value_memory_random8_table.txt), and [saved float arrays](../examples/value_memory_prior_models/README.md) are committed. From the repository root on this branch:

```bash
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/learned_value_memory_fair.tern --run -- \
  examples/learned_value_memory_fair_cases.tsv \
  examples/learned_value_memory_random8_table.txt \
  examples/value_memory_prior_models \
  examples/learned_affine_models.tsv \
  examples/learned_quantized_models.tsv \
  examples/learned_value_memory_noisy_cases.tsv

TERN_COMPILER=python uv run python -m tern.compiler \
  examples/learned_affine_sup.tern --run -- \
  examples/learned_affine_models.tsv

TERN_COMPILER=python uv run python -m tern.compiler \
  examples/learned_affine_sup.tern --run -- \
  examples/learned_quantized_models.tsv
```

The [per-seed accuracy output](../examples/learned_value_memory_fair_results.txt), [Tern-learned codes](../examples/learned_affine_models.tsv), [Tern-learned native retrieval output](../examples/learned_affine_sup_results.txt), [quantized codes](../examples/learned_quantized_models.tsv), and [quantized native retrieval output](../examples/learned_quantized_sup_results.txt) record the runs. The result is specific to rules with compact signed-product structure. It does not establish accurate or faster retrieval for arbitrary learned factors or natural language associations.
