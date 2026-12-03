# Integer shared-state bilinear transfer: validation-only result

The [single-cue residual](fbauto_single_cue_learning_probe.md) cannot score
an unseen cue link. This pilot uses an existing Tern integer diagonal
bilinear learner, [source](../examples/jf17k_integer_distmult_probe.tern),
whose entity vectors are reused across links. Its score for a principal
triple is `sum_d head[d] * relation[d] * tail[d]`. It trains from all 6,778
FB-AUTO resplit training statements using eight sampled, training-excluded
negatives per update, a margin of 32, signed component updates, and values
clipped to ±8. The learning seed is 20261125. Each run ranks all 3,388
entities on the first 256 binary **validation** queries with exact filtered
alternatives and average tie rank. No test queries were used.

| Resplit | Width × epochs | Integer bilinear MRR | Frozen sparse `qw1` MRR | Frozen sparse `w2` MRR |
| --- | ---: | ---: | ---: | ---: |
| 903101 | 32 × 100 | 0.1259 | 0.4616 | 0.4976 |
| 903102 | 32 × 100 | 0.0930 | 0.5320 | 0.5648 |
| 903103 | 32 × 100 | 0.0626 | 0.4585 | 0.4857 |
| 903101 | 32 × 500 | 0.0928 | 0.4616 | 0.4976 |
| 903101 | 64 × 500 | 0.0765 | 0.4616 | 0.4976 |

This shared-state learner can assign scores to links absent from its exact
training table, but it is far below the sparse graph energies on matched
queries. Five times as many epochs and twice the width did not help the first
split. This rules out *this integer sign-update bilinear pilot* as a useful
replacement for the sparse path score. It does not rule out other embedding
objectives or a joint graph and learned-factor model. The last two rows were
chosen after inspecting the 32 × 100 validation result, so they are
diagnostics rather than prespecified model selection.

The [matched summary](../examples/fbauto_distmult_validation_summary.json)
and [checker](../examples/analyze_fbauto_distmult_validation.py) verify query
index and kind against frozen Tern validation ranks. The five compressed
logs are in `examples/fbauto_resplit_*_distmult_valid_*.log.gz`. Reproduce:

```sh
for seed in 903101 903102 903103; do
  TERN_COMPILER=python uv run python -m tern.compiler \
    examples/jf17k_integer_distmult_probe.tern --run -- \
    "/tmp/tern_fbauto_resplit_${seed}_nary" 3388 32 100 6778 256 20261125 32 8 \
    > "/tmp/fbauto_resplit_${seed}_distmult_valid_32x100.log"
done
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/jf17k_integer_distmult_probe.tern --run -- \
  /tmp/tern_fbauto_resplit_903101_nary 3388 32 500 6778 256 20261125 32 8 \
  > /tmp/fbauto_resplit_903101_distmult_valid_32x500.log
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/jf17k_integer_distmult_probe.tern --run -- \
  /tmp/tern_fbauto_resplit_903101_nary 3388 64 500 6778 256 20261125 32 8 \
  > /tmp/fbauto_resplit_903101_distmult_valid_64x500.log
```

Compress the five logs with `gzip -n -c` into `examples/` and run
`python3 examples/analyze_fbauto_distmult_validation.py`.
