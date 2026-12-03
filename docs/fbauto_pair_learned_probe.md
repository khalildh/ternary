# Learned sparse pair factors inside the graph memory

This is an exploratory follow-up to the frozen FB-AUTO resplit comparison.
It uses the same three relation-stratified splits and exact filtered
all-position evaluator, but it is **not** part of the preregistered
Tern-versus-RAM result. These are new assignments of the previously inspected
FB-AUTO corpus, not an untouched external benchmark.

The [Tern program](../examples/nary_pair_learned_energy_probe.tern) preserves
all 15 candidate energies of `nary_pair_walk_energy.tern` and adds one:
`q0 + learned_pair`. Here `q0` is the integer cue-count and prior energy.
Each pair weight begins at `4 × bucket(training count)`; a deterministic
16-negative perceptron update adjusts the pair weights for 10 training
epochs. Only training associations supply updates. Validation chooses among
the original 15 energies and this new energy by the same kind/role rule as the
frozen model. It combines energy features before ranking; no ranking lists
are merged. The new factor map is sparse and integer-valued.

We selected 10 epochs from the preceding sparse-factor validation probe and
kept it fixed for this pair learner. On the **validation** splits, the new
energy improves the weakest 5-role target position (role 15) consistently:

| Split seed | Best original energy, role 15 MRR | Learned pair energy, role 15 MRR |
| --- | ---: | ---: |
| 903101 | 0.86489 | 0.87744 |
| 903102 | 0.86902 | 0.88145 |
| 903103 | 0.87076 | 0.88204 |

Those are average-tie validation ranks. Other roles mostly select an
original energy. The pre-test commit `1bf609d1` froze the model and plan.

## Held-out result

The [test summary](../examples/fbauto_resplit_pair_learned_summary.json)
audits that all 15 original rank columns are identical query by query. Its
statement-level paired bootstrap uses 2,180 statement blocks per split and
2,000 resamples per split. Results:

| Split | Frozen worst-tie MRR | Learned-pair worst-tie MRR | Delta | 95% paired bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| 903101 | 0.863674 | 0.866626 | +0.002952 | +0.002019 to +0.003872 |
| 903102 | 0.855521 | 0.858750 | +0.003229 | +0.002249 to +0.004272 |
| 903103 | 0.863318 | 0.865103 | +0.001785 | +0.000932 to +0.002729 |

Average-tie MRR also increased by `+0.002878`, `+0.003169`, and `+0.001815`.
The new mode was selected for 2,788, 5,576, and 4,204 test queries. The
learned map held 61,471, 61,256, and 61,663 pair entries at epoch 10, versus
about 61,000 fixed pair-count entries. The
[independent verifier](../examples/verify_fbauto_pair_learned_ranks.py) replays the
integer training updates and checks 36 full-entity query ranks per split,
half of them using the learned mode; all matched. This is a small consistent
gain on overlapping resplits, not an independent external benchmark result.

The independent check exposed a design wrinkle: training used all cue counts
in its base energy, while inference's `q0` energy omits the first cue count.
The rank verifier reproduces that difference exactly. We therefore tested a
separate aligned-training variant on validation before deciding whether to
use it on test.
