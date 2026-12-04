# Integer bilinear entity-code pilot on M-FB15K

The [full M-FB15K error analysis](mfb15k_full_benchmark.md) suggested learning reusable entity representations across relations. This pilot tested one inexpensive integer-only learning rule in Tern. **It failed on validation**, so it was not evaluated on test and is not a replacement for the sparse memory.

## Model and data

Each of the 10,314 entities has one shared signed integer vector. For target role (p) and cue role (q), the model learns a diagonal vector (W_{pq}). It scores candidate (e) by the dot product of its entity vector with the sum of (W_{pq}\odot E_{cue}) over all supplied cue roles. Entity vectors are shared across relations; role-pair weights distinguish how they interact. The [Tern program](../examples/mfb15k_integer_bilinear_probe.tern) updates the positive and one negative entity vector and the role-pair weights when the integer margin is violated, clipping entity and weight values to the stated limits. This is a sign-perceptron rule, not gradient softmax training.

The [negative adapter](../examples/prepare_mfb15k_contrastive.py) uses only the pinned M-FB15K **training** split. For each masked training cue, it samples a negative from values observed in the target role, rejecting every alternative that is an exact training-positive completion. It skips cues for which every candidate in that role domain is positive. Seed 20261125 yields 1,163,123 training examples and skips 32,661 fully ambiguous masks. The adapter retains a seeded 2,048-query validation probe and its exact filtered answer sets; no test facts or labels enter negative sampling or model fitting. SHA-256 values and counts are in the [negative manifest](../examples/mfb15k_bilinear_negative_manifest.json).
An independent pass checked all 1,163,123 emitted negatives against the exact training-positive cue sets and found no collisions.

## Result

All runs train on the full 1,163,123 examples with width 64, margin 32, and integer clips ±2 for both entity and role-pair weights. They differ only in entity-code initialization seed. Every validation rank considers all 10,314 entities.

| Initialization seed | Filtered validation MRR | Raw validation MRR |
| ---: | ---: | ---: |
| 20 | 0.00800 | 0.00799 |
| 21 | 0.00736 | 0.00694 |
| 22 | 0.00747 | 0.00736 |
| Matched sparse `f0` control | **0.53801** | — |

The [summary script](../examples/summarize_mfb15k_bilinear_probe.py) matched the probe indices and roles to the committed full-run validation log. The three [seed logs](../examples/mfb15k_bilinear_seed20.txt.gz), [21](../examples/mfb15k_bilinear_seed21.txt.gz), and [22](../examples/mfb15k_bilinear_seed22.txt.gz) and [summary JSON](../examples/mfb15k_bilinear_probe_summary.json) are retained. A width-16 and several alternative clip pilots were also weak and are not needed for this conclusion.

The outcome is specific to this sign-perceptron update and its single-negative objective. The representations do not learn enough structure to identify an answer among 10,314 entities. A stronger objective should train against multiple plausible competitors and preserve the useful sparse evidence, while keeping the ranker as one learned energy rather than merging ranked lists.

## Reproduce

Prepare the pinned full corpus as in the [benchmark report](mfb15k_full_benchmark.md#reproduce), then run:

```sh
python3 examples/prepare_mfb15k_contrastive.py /tmp/tern_mfb15k_full /tmp/tern_mfb15k_contrastive_seed20261125 --seed 20261125 --validation-probe 2048
python3 examples/verify_mfb15k_contrastive.py /tmp/tern_mfb15k_full/train.facts.txt /tmp/tern_mfb15k_contrastive_seed20261125/contrastive.train.txt
for seed in 20 21 22; do
  TERN_COMPILER=python uv run python -m tern.compiler examples/mfb15k_integer_bilinear_probe.tern --run -- /tmp/tern_mfb15k_contrastive_seed20261125 10314 167 1163123 64 "$seed" 32 2 2 > "/tmp/mfb15k_bilinear_seed${seed}.txt"
done
uv run python examples/summarize_mfb15k_bilinear_probe.py /tmp/tern_mfb15k_contrastive_seed20261125 examples/mfb15k_full_dual_results.txt.gz /tmp/mfb15k_bilinear_seed20.txt /tmp/mfb15k_bilinear_seed21.txt /tmp/mfb15k_bilinear_seed22.txt --output examples/mfb15k_bilinear_probe_summary.json
```
