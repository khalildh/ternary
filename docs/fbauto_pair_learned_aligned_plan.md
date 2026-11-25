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

We will freeze this code and the validation logs before running test. The
primary check is whether validation-selected worst-tie MRR improves over the
frozen 15-mode model on **each** resplit. Average-tie MRR, role-15 MRR, exact
rank-column identity for the original 15 modes, added pair entries, and a
statement-level paired bootstrap are secondary. This is an exploratory
follow-up on the same previously inspected corpus, not an independent
external benchmark.
