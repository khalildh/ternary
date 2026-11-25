# Coordinate-trained sparse candidate energy

The previous integer perceptron changed its ranking sharply across seeds.
This pilot replaces that update with a deterministic, regularized integer
pairwise objective. The data split, six sparse features, full entity ranking,
filtering, and validation-only role selection are the same as in
[the candidate-energy pilot](mfb15k_sparse_candidate_energy.md).

For each of the first 3,000 fit queries, the Tern program samples 32 first-cue
neighbors and 32 target-role entities. It keeps unique negatives whose fixed
baseline score is within four units of the positive. The objective is the sum
of `max(0, 4 - (score(positive) - score(negative)))`, plus 20 times the squared
distance of each integer weight from the baseline weight. Greedy coordinate
descent makes at most 16 one-unit moves per role; weights stay between 0 and
16. The next 3,000 fit queries choose the complete score per role. All 4,530
held-out queries rank the full 10,314-entity vocabulary.

| Split seed | Baseline MRR | Learned alone MRR | Calibrated MRR |
| --- | ---: | ---: | ---: |
| 20261125 | 0.2482 | 0.2496 | 0.2697 |
| 20261126 | 0.2490 | 0.2380 | 0.2644 |
| 20261127 | 0.2458 | 0.2311 | 0.2580 |

Calibration chose the learned score for role 104 in every run and the fixed
baseline for roles 103 and 105. This is more consistent than the perceptron
pilot, although its mean calibrated MRR is lower. The learned weights for exact
pair evidence remained zero in every run. The result is a narrow improvement
on one validation relation, not a full benchmark result or evidence of learned
higher-order generalization.

Reproduce with the same prepared directories from the prior pilot:

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/mfb15k_sparse_coordinate_energy.tern --run -- \
  /tmp/tern_mfb15k_full /tmp/tern_mfb15k_ranker_pilot \
  10314 167 3000 3000 4530 16
```

The compressed per-query logs and derived summary JSON are in `examples/`.
