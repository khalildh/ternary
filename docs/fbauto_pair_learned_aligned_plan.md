# Aligned pair-factor update: pre-test plan

The first learned-pair probe improved all three FB-AUTO resplit test sets,
but its training score included the first cue count while its inference
energy omitted that cue count. The [aligned variant](../examples/nary_pair_learned_aligned_probe.tern)
changes only the training score to use the same `q0 + learned_pair` energy
used at inference. It retains 10 epochs, 16 deterministic negative samples,
integer updates, the same validation kind/role selection, and exact filtered
all-entity ranking. The original 15 energies remain unchanged.

The aligned variant has only been run on validation. Its role-15 MRR versus
the frozen model's `p4` energy is:

| Split | Original `p4` | Aligned learned pair |
| --- | ---: | ---: |
| 903101 | 0.864893 | 0.876825 |
| 903102 | 0.869016 | 0.881198 |
| 903103 | 0.870759 | 0.882395 |

We froze this code and the validation logs before running test. The
primary check was whether validation-selected worst-tie MRR improved over the
frozen 15-mode model on **each** resplit. Average-tie MRR, role-15 MRR, exact
rank-column identity for the original 15 modes, added pair entries, and a
statement-level paired bootstrap were secondary. This is an exploratory
follow-up on the same previously inspected corpus, not an independent
external benchmark.

## Held-out result

The pre-test commit was `55260d83`. The [summary](../examples/fbauto_resplit_pair_aligned_summary.json)
checks all 8,564 test queries per split and verifies that every one of the
original 15 rank columns is unchanged. Its 95% intervals resample whole test
statements 2,000 times within each split.

| Split | Frozen worst-tie MRR | Aligned worst-tie MRR | Delta | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 903101 | 0.863674 | 0.866551 | +0.002876 | +0.001960 to +0.003790 |
| 903102 | 0.855521 | 0.858628 | +0.003107 | +0.002136 to +0.004071 |
| 903103 | 0.863318 | 0.865187 | +0.001869 | +0.001046 to +0.002811 |

Average-tie MRR became `0.870101`, `0.862455`, and `0.868793`. The aligned
model gives approximately the same result as the initial pair learner, while
using the inference energy during training. Its epoch-10 sparse pair maps
contained 61,389, 61,112, and 61,578 entries. The
[independent rank verifier](../examples/verify_fbauto_pair_learned_ranks.py)
replayed training and matched full-vocabulary scores and ranks on 36 sampled
queries per split, including 18 learned-mode selections each. The local
resplit comparison shows a consistent but small gain; it does not establish
an improvement on an independent benchmark corpus.

The [arity audit](../examples/fbauto_pair_aligned_arity_audit.json) explains
the scale of the gain. Each split has 1,528 binary, 176 four-role, and 6,860
five-role masked queries. **No binary selected rank changed**, because a
one-cue query has no cue pair to train. Average-tie MRR gain on five-role
queries was `+0.00342`, `+0.00369`, and `+0.00204` across the splits; their
frozen MRR was already about `0.95`. The four-role gains were `+0.00152`,
`+0.00299`, and `+0.01010` on a much smaller slice. This learner strengthens
higher-order cue interactions but leaves the weaker binary portion of the
benchmark unchanged.
