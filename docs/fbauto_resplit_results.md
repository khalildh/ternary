# Matched FB-AUTO resplit comparison: frozen Tern versus RAM

The [preregistered plan](fbauto_resplit_preregistration.md) compared the
frozen 15-energy [Tern n-ary scorer](../examples/nary_pair_walk_energy.tern)
with RAM at pinned upstream commit
`fb4de01ef1a8d26ce372e9c73b932b9928b6876b`. Both used the same three
relation-stratified train/validation/test partitions of FB-AUTO, the same
3,388 entity candidates, every masked role, and the same exact filtered
answer sets. Each split contained 6,778 training, 2,255 validation, and
2,180 test statements, yielding 8,564 test queries. The split and protocol
audits are committed beside the logs.

The fixed primary criterion was **Tern worst-tie filtered test MRR greater
than RAM final filtered test MRR on each split**. RAM trained with its README
hyperparameters and selected checkpoints using validation MRR only. The
original RAM evaluator assigns an order to tied scores through `torch.sort`;
Tern's worst-tie rank gives its answer the last position in any tied group.
That is a deliberately conservative Tern comparison.

| Resplit seed | Frozen Tern worst-tie MRR | Tern average-tie MRR | RAM final MRR | Conservative margin | RAM best/stopped epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 903101 | **0.8637** | 0.8673 | 0.8307 | +0.0330 | 110 / 120 |
| 903102 | **0.8555** | 0.8594 | 0.8227 | +0.0329 | 84 / 94 |
| 903103 | **0.8633** | 0.8670 | 0.8363 | +0.0270 | 99 / 109 |

The mean conservative margin is **+0.0310 MRR**. All three runs passed the
fixed criterion. The [machine-readable summary](../examples/fbauto_resplit_comparison.json)
checks that every RAM training epoch and finite loss is present, the best
epoch equals the last validation improvement, and stopping occurred under
patience 10. The full [Tern](../examples/fbauto_resplit_903101_tern.log.gz)
and [RAM](../examples/fbauto_resplit_903101_ram.log.gz) logs for each seed are
committed, along with the [plot](../examples/fbauto_resplit_comparison.png).
The Tern test-scoring loop took 30.8–35.6 seconds per split for all 8,564
queries and all 15 energies; that excludes training-map construction and
input parsing. RAM wall time was not recorded as a reliable comparable
measure, so no speed claim follows from this comparison.

## Interpretation and limits

This is a **matched local resplit win**, not a fresh independent published
benchmark win. The three splits overlap in their source statements and
each contains 424–439 statements from the previously examined official
test partition. The split assignments were frozen before the new test runs,
but the FB-AUTO source corpus had been explored repeatedly in this PR.
After the models and run settings were frozen, a progress check accidentally
exposed interim RAM test MRR for two still-running seeds. The exact incident
and timestamps are recorded in the [protocol deviation
section](fbauto_resplit_preregistration.md#protocol-deviation-recorded-during-the-runs).
No Tern code, RAM hyperparameter, seed, or training process was changed in
response. The comparison must still be labelled **protocol-deviated**, not
fully blinded.

RAM's upstream script hard-coded CUDA, so the local runner changed only the
device to Apple MPS. The [device audit](../examples/fbauto_resplit_live_ram_input_audit.json)
checks the live split symlinks, hashes, and runner source; a deterministic
[forward check](../examples/fbauto_resplit_ram_forward_check.json) and
[one-step training check](../examples/fbauto_resplit_ram_train_step_check.json)
compared CPU and MPS calculations. These support the port but do not prove
equivalence of full stochastic training trajectories to upstream CUDA.
RAM's per-arity printout reports `nan` for the tiny arity-four slice because
of its indexing/reporting path; the final aggregate MRR above is finite and
parsed from its terminal evaluator. No per-arity RAM claim is made here.

Later learned pair and three-link rule models improved Tern scores on these
same resplits, as documented separately. They were developed after the
frozen comparison and are **not** substituted into this preregistered table.
This result demonstrates a useful sparse n-ary retrieval system on FB-AUTO
under the local matched protocol. It does not establish arbitrary-role
factor learning, language generalization, or constant-time retrieval.

![Matched filtered MRR on all three resplits](../examples/fbauto_resplit_comparison.png)
