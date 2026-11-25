# Sparse candidate energy pilot on M-FB15K

This is an exploratory validation-only test of a learned candidate score for the
existing n-ary sparse memory. It is not a new full M-FB15K test score. The
model ranks all 10,314 entities with one integer energy per candidate. It
does not combine rank lists or use test facts during fitting.

## Protocol

- Use the pinned HypE M-FB15K source and the full training memory from
  [mfb15k_full_benchmark.md](mfb15k_full_benchmark.md).
- Select the 7,547 `music*artist` validation statements, shuffle statement
  IDs with seeds 20261125, 20261126, and 20261127, and split 80/20. All
  masked queries from a statement stay in the same part.
- The first 3,000 fit queries train the score; the next 3,000 calibrate a
  role-specific choice between the learned score and the fixed sparse-count
  baseline. The remaining fit queries are unused. Each holdout contains 4,530
  masked queries from 1,510 statements.
- Training negatives exclude answers found in source training and those first
  3,000 fit queries. Calibration filters use source training plus all fit
  statements. Holdout filters use source training plus all validation
  statements. Test facts never enter a training or filtering mask.
- For each fit query, compare the true entity against up to 32 sampled
  first-cue neighbors and 32 sampled target-role entities. Apply a clipped
  integer pairwise-perceptron update against the hardest sampled negative for
  three epochs. The energy has six sparse features: candidate prior count,
  first-cue count, other-cue count sum, pair count sum, largest pair count,
  and number of other cues with a matching one-cue count. Counts use the same
  log-style integer bucket as the existing sparse model.
- The fixed baseline energy is `prior + 8*first_cue + 2*other_cues`.
  Calibration selects one of these two complete energies per target role.
  Holdout ranks use average ties and are filtered over the full entity
  vocabulary. Candidate features come from the source training memory only;
  validation facts are never inserted into that memory.

## Held-out validation results

| Split seed | Fixed baseline MRR | Learned alone MRR | Calibrated choice MRR | Chosen learned roles |
| --- | ---: | ---: | ---: | --- |
| 20261125 | 0.2482 | 0.1731 | 0.2872 | 104 |
| 20261126 | 0.2490 | 0.2790 | 0.2881 | 104, 105 |
| 20261127 | 0.2458 | 0.0905 | 0.2458 | none |
| Mean | 0.2477 | 0.1809 | 0.2737 | — |

The seed-20261125 role-104 score increased from 0.2767 to 0.3935 MRR on
1,510 holdout queries. The learned score for the other roles was far worse,
and seed 20261127 failed calibration for every role. The calibrated choice
never reduces MRR on these three holdouts, but one seed makes no progress.
The score is sensitive to which examples are used for fitting, so this is not
yet a reliable advance or a benchmark win. The learned pair-count feature
weights ended at zero in all three runs; the observed gains come from simpler
sparse cue evidence, not learned higher-order pair evidence.

This slice also cannot be compared directly to the published HypE full-dataset
MRR of 0.777. The existing full M-FB15K Tern model remains at 0.5891 filtered
test MRR. The next useful change is a more stable learned energy and a full
validation sweep before another full test run.

## Reproduce

Prepare the complete dataset as described in the full benchmark report, then
for each seed:

```sh
python3 examples/prepare_mfb15k_ranker_pilot.py \
  /tmp/tern_hype_benchmark/data/M-FB15K /tmp/tern_mfb15k_full \
  /tmp/tern_mfb15k_ranker_pilot --seed 20261125 --train-queries 3000
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/mfb15k_sparse_candidate_energy.tern --run -- \
  /tmp/tern_mfb15k_full /tmp/tern_mfb15k_ranker_pilot \
  10314 167 3000 3000 4530 3
```

Replace the seed and output directory for the other runs. Compressed per-query
logs are in `examples/mfb15k_sparse_candidate_energy_seed_*.log.gz`; the
derived values are in `examples/mfb15k_sparse_candidate_energy_summary.json`.
