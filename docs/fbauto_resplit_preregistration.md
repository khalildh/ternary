# Preregistered FB-AUTO resplit comparison

The official FB-AUTO test set has already been inspected during this project.
This plan freezes the Tern model and comparison protocol **before evaluating
new random splits** of the pinned FB-AUTO corpus. The goal is a fair local
comparison with RAM on the same train/validation/test statements, rather than
another comparison to a published number on an examined test set.

## Fixed data and model

The source is RAM commit `fb4de01ef1a8d26ce372e9c73b932b9928b6876b`.
The [splitter](../examples/prepare_fbauto_fresh_split.py) verifies the three
official source SHA-256 hashes, pools all 11,213 unique statements, shuffles
**within each relation**, and preserves that relation's original number of
train, validation, and test statements. The committed split seeds are
**903101, 903102, and 903103**. Each has 6,778 training, 2,255 validation,
and 2,180 test statements. No score on these new test splits was seen when
this protocol was written.

The [independent split audit](../examples/audit_fbauto_resplits.py) verifies
disjoint partitions, exact source-union preservation, and identical
per-relation split counts. Its [counts](../examples/fbauto_resplit_statement_audit.json)
show that each resplit test set contains 424–439 statements from the
previously examined official test set; the rest were in the old training or
validation partitions. The new *assignments* were unseen when this plan was
frozen, but this is not an untouched external corpus. A result here will be
reported as a local resplit comparison, not an independent published
benchmark claim.

The Tern model is the frozen
[`nary_pair_walk_energy.tern`](../examples/nary_pair_walk_energy.tern)
(Git blob `a5853b28a5fee3fa0ef0a9674a3f905868f06e1f`), with the unchanged
15 integer candidate energies and validation-only kind/role mode selection.
The adapter is
[`prepare_fbauto_nary.py`](../examples/prepare_fbauto_nary.py)
(Git blob `36b2e3299dfa0293744ad2764a9003d599bf9ad2`). It ranks the full
3,388-entity vocabulary for every masked position. The exact filtered set
comes from all three partitions, matching RAM's evaluator. Both average and
worst tied ranks will be reported.

The baseline is the pinned RAM PyTorch model and its README hyperparameters:
200 maximum epochs, batch size 64, learning rate 0.005, decay 0.995, K=10,
role dimension 50, entity multiplicity 2, dropout 0.2/0.4, evaluation each
epoch, and early-stopping patience 10. RAM's own seed is 1. The
[device helper](../examples/prepare_ram_mps_runner.py) changes only the
hard-coded CUDA device to MPS (or CPU fallback); the original `main.py`
SHA-256 is checked first. RAM's original loop prints test scores each epoch,
but chooses the returned checkpoint solely by validation MRR. We will not
inspect the new split's test logs until each run ends.
The [forward device check](../examples/check_ram_mps_forward.py) copied one
small CPU model's weights to MPS and found a maximum score difference of
`1.11e-16` on 900 outputs; its
[record](../examples/fbauto_resplit_ram_forward_check.json) is committed.
This checks one inference calculation, not training reproducibility.
The later [one-step CPU/MPS check](../examples/fbauto_resplit_ram_train_step_check.json)
matched the loss exactly on a small arity-5 batch; maximum absolute gradient
and post-Adam parameter differences were `3.33e-16` and `7.45e-9`.
Dropout was disabled for this deterministic check. It is evidence for one
training calculation, not a proof that full stochastic CPU, MPS, and CUDA
training trajectories coincide.

The primary criterion is full filtered all-position test MRR. A decisive
result for the Tern model requires its **worst-tie MRR to exceed RAM's MRR on
each of the three splits**. Validation MRR, Hits@1/10, cost, and per-arity
scores are secondary. The result is a new resplit benchmark variant; it
cannot retroactively make the earlier official-test result independent.

## Planned commands

For each seed, make the split and Tern adapter, run the frozen Tern program,
and run RAM's device-only runner with that split placed at
`data/FB-AUTO/` under a separate temporary working directory. The reference
Tern commands are:

```sh
python3 examples/prepare_fbauto_fresh_split.py \
  /tmp/tern_fbauto_source /tmp/tern_fbauto_resplit_903101 --seed 903101
python3 examples/prepare_fbauto_nary.py \
  /tmp/tern_fbauto_resplit_903101 /tmp/tern_fbauto_resplit_903101_nary \
  --dataset-name FB-AUTO-resplit-903101
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_pair_walk_energy.tern --run -- \
  /tmp/tern_fbauto_resplit_903101_nary 3388 21 3388 \
  > /tmp/fbauto_resplit_903101_tern.log
```

The same commands apply to seeds 903102 and 903103. The RAM runner is prepared
with `python3 examples/prepare_ram_mps_runner.py /tmp/tern_ram_reference`.
The pinned README command is run from a temporary directory containing the
new split at `data/FB-AUTO/`, with `main_mps.py` as the script. Split hashes,
model hashes, full logs, protocol checks, and summary code will be committed
with the results.

## Protocol deviation recorded during the runs

At approximately **2026-11-25 14:14 UTC**, a progress check searched RAM's
live logs for validation-improvement lines. RAM's line labeled
`Valid MRR didnt increase` also prints `Best_MRR`, but its source code fills
that field with the **test MRR at the best-validation epoch**. The check
exposed interim values `0.828284` for seed 903101 and `0.829728` for seed
903103, at around epochs 69 and 57 respectively. No interim test value for
903102 was read in that check. This broke the planned condition that RAM
test scores would remain unseen until each run ended.

The original Tern model and adapter were frozen before these resplits; the
RAM code, hyperparameters, and three running processes were not changed in
response. The comparison can still report the predetermined per-seed
criterion, but it must be labeled a **protocol-deviated local resplit
comparison**, not a fully blinded preregistered test. No subsequent model
choice should use these interim RAM values.

The [live-input audit](../examples/fbauto_resplit_live_ram_input_audit.json)
on 2026-11-25 checked that each running RAM job's `data/FB-AUTO` symlink
resolved to its intended resplit. All train, validation, test, entity, and
relation file hashes matched the committed split manifests, and the
device-only runner hash matched its recorded provenance. The audit did not
inspect model predictions or scores.
