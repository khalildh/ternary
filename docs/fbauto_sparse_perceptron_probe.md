# Integer sparse-factor learning probe on FB-AUTO resplits

This experiment asks whether **training the sparse cue factors** improves on
counting them. It is exploratory and separate from the preregistered frozen
Tern-versus-RAM comparison in
[fbauto_resplit_preregistration.md](fbauto_resplit_preregistration.md).
The same three resplits are used, so their test sets are not an untouched
external benchmark. No RAM result was consulted to build this probe.

## Method

[`nary_sparse_perceptron_probe.tern`](../examples/nary_sparse_perceptron_probe.tern)
reads the training associations and makes one integer feature for each
`(target role, cue role/value, candidate value)` triple. The cue list has
variable length, so the same energy works for any represented arity. Its
score is the sum of a candidate prior and all active cue weights. The count
baseline uses log-bucket counts for those same features: `prior + 2 × sum(cue)`.
The learned model starts from those exact baseline weights. For each training
query and epoch, it samples 16 candidate values from the observed domain of
the target role, chooses the highest-scoring sampled competitor, and updates
the positive and negative feature weights by `+1` and `−1` if the positive
does not score higher. The candidate sampling formula is deterministic; all
weights and updates are Tern integers. There is no embedding, floating-point
training, or combination of separately ranked lists.

The program ranks against the full 3,388-entity answer space, treating values
outside a role's observed training domain as zero-energy candidates. It uses
the same exact known-answer filters as the other FB-AUTO probes and average
tie ranks. The 8,895 validation and 8,564 test queries mask every position
of their respective statements. We tested cold starts first, then the count
warm start. The cold start beat counts on only one of three validation splits.
The warm start improved validation MRR on all three. We fixed **10 epochs**
from split 903101 validation, then ran one test evaluation after epoch 10 on
each split. Test curves were not used to choose the epoch or change the model.

Reproduce after preparing the splits and adapters as in the preregistration:

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_sparse_perceptron_probe.tern --run -- \
  /tmp/tern_fbauto_resplit_903101_nary 3388 21 3388 8895 12 1 valid 0
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_sparse_perceptron_probe.tern --run -- \
  /tmp/tern_fbauto_resplit_903101_nary 3388 21 3388 8564 10 1 test 0
```

Replace `903101` with `903102` or `903103` for the other splits. The exact
validation and test logs for all three seeds and the parsed
[`summary`](../examples/fbauto_resplit_perceptron_probe_summary.json) are
committed. The summary is produced by
[`summarize_fbauto_perceptron_probe.py`](../examples/summarize_fbauto_perceptron_probe.py).

## Results

Full filtered all-position MRR at the fixed epoch 10:

| Split seed | Validation count | Validation learned | Test count | Test learned | Test gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 903101 | 0.700410 | 0.740825 | 0.704967 | 0.743695 | +0.038728 |
| 903102 | 0.705187 | 0.744984 | 0.700839 | 0.740187 | +0.039348 |
| 903103 | 0.706023 | 0.744607 | 0.703690 | 0.743791 | +0.040101 |

Test Hits@1 also rose on all three splits: `0.6604 → 0.7101`,
`0.6551 → 0.6977`, and `0.6579 → 0.7080`. The trained maps at epoch 10 had
about 35,000 feature entries, versus about 28,000 observed cue-count entries;
these are entry counts, not a measured resident-memory footprint.

The stronger frozen pair-and-walk model reached worst-tie MRR `0.863674`,
`0.855521`, and `0.863318` on these same test splits. This simple learned
factor energy therefore **does not beat that model**. It shows that sparse
integer cue weights can learn a useful correction over counts, but the
missing relational path evidence remains important. The warm start also
means this test does not show whether a pure cold-start learned memory can
reach the same quality. The update rule may push down an alternative valid
answer when it appears as a sampled negative; training does not filter those
negatives. Fixing that is a sensible follow-up before scaling this learner.

## Training-only negative filter follow-up

We added an optional exact training-only check for sampled negatives that
already occur with the same target role and cue list. At epoch 10, this
**lowered** validation MRR from `0.740825 → 0.735825`,
`0.744984 → 0.743240`, and `0.744607 → 0.742850` on the three splits.
The [three logs](../examples/fbauto_resplit_903101_perceptron_filtered_valid.log)
are saved; no test run was made for this variant. It removes one possible
source of wrong negative labels but does not improve this ranking measure.
