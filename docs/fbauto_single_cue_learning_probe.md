# Sparse single-cue residual: validation-only negative result

The learned pair factor cannot score a binary query with just one cue. This
pilot tests a direct learned single-cue residual on the three existing
FB-AUTO resplits. It is an alternative experiment, not a change to the frozen
Tern or RAM comparison. The [Tern program](../examples/fbauto_single_cue_learning_probe.tern)
builds the same role/cue/candidate count map as the count baseline. On each
of 10 passes through 4,482 binary training facts, it considers 16
deterministic wrong candidates and makes a signed integer update when the
highest-scoring negative meets or exceeds the true target's score. The
energy is `bucket(target frequency) + 8*bucket(exact cue link count) +
learned residual`. It ranks all 3,388 entities for binary validation queries
and applies the exact filtered answer sets. There is no test evaluation.

| Resplit | Learned residual entries | Subject baseline/learned MRR | Object baseline/learned MRR | Validation targets with nonzero residual | Changed ranks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 903101 | 3,392 | 0.011050 / 0.011050 | 0.169097 / 0.169097 | 0 / 1,562 | 0 / 1,562 |
| 903102 | 3,431 | 0.009190 / 0.009190 | 0.151543 / 0.151543 | 0 / 1,562 | 0 / 1,562 |
| 903103 | 3,376 | 0.006149 / 0.006149 | 0.158919 / 0.158919 | 0 / 1,562 | 0 / 1,562 |

The target's exact single-cue key is unseen on every validation query. The
updates attach to exact keys, so they cannot create a positive score for a
new link. Negative residuals on training-linked wrong candidates were too
small to change any validation rank against the `8*bucket` count term. This
is evidence that this sparse residual has no binary generalization in this
setting, despite thousands of training updates. It does **not** test shared
entity states or a factorized decoder, which could transfer across keys.
The baseline here is the *count-only binary energy*, not the stronger frozen
graph/walk system; comparing these numbers with its selected MRR would be
misleading.

Reproduce with the pinned resplit adapters:

```sh
for seed in 903101 903102 903103; do
  TERN_COMPILER=python uv run python -m tern.compiler \
    examples/fbauto_single_cue_learning_probe.tern --run -- \
    "/tmp/tern_fbauto_resplit_${seed}_nary" 3388 21 \
    > "examples/fbauto_resplit_${seed}_single_cue_valid.log"
done
```

The validation logs for [903101](../examples/fbauto_resplit_903101_single_cue_valid.log),
[903102](../examples/fbauto_resplit_903102_single_cue_valid.log), and
[903103](../examples/fbauto_resplit_903103_single_cue_valid.log) are committed
alongside the source.
