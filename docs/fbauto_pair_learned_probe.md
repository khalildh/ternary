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
original energy. This comparison uses validation for model selection, so the
decision will be assessed on test only once. The planned full-test check is
whether validation-selected **worst-tie MRR** improves over the original
frozen model on each of the three splits. We will also report average-tie
MRR, role 15 MRR, and any added factor storage. The test result is not yet
part of this pre-test record.
