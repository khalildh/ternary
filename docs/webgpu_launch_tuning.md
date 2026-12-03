# M5c launch configuration study — 2026-12-03

The best tested setting was **144 updates per donor**, at the existing learning
rate and a 1:1 skill/language replay schedule. It improved all 11 validation
families, passed the unchanged frozen heldout gate, and improved a separate
512-window language audit. An independent confirmation with the prospective
public round's data and seeds failed only SHA retention (+0.0512% loss).
Consequently, this is a promising configuration, **not a reliably passing
launch qualification**. The public campaign, model, and gates were not changed.

## Full model on the Mac GPU

These experiments used the Apple M4 Pro's Metal GPU, the pinned native integer
trainer, the full M5c checkpoint, the existing masks, and two independent donor
shards merged with the production equal-weight integer merge. Compiled skill
weights remain protected. These are teacher-forced policy losses, not generated
tool-use success rates or browser performance measurements.

Every experiment started from the same checkpoint. Configuration selection used
only the validation split. The primary comparison used data offset 8. No
validation or heldout record was added to training.

| Updates per donor | LR Q32 | Skill:language | Mean family validation loss change | Regressed validation families |
|---:|---:|---:|---:|---|
| 9 | 67109 | 1:1 | -1.511% | language, SHA |
| 36 | 67109 | 1:1 | -12.843% | SHA |
| 36 | 16777 | 1:1 | -3.188% | filesystem, SHA |
| 36 | 67109 | 1:3 | -6.135% | SHA |
| **144** | **67109** | **1:1** | **-41.578%** | **none** |

The 144-update setting uses 16 examples from each of the nine training skill
families and 144 language windows across both donors: 288 updates and 22,417
supervised tokens in the primary run. It is 16 times the original per-round
budget. The mean above gives each family equal weight; it is not pooled loss
over all tokens.

The primary 144-update run took 136.2 seconds including preparation, both shard
training runs, merging, and validation. Training alone took 42.0 and 43.5 seconds
for the two shards. This does not predict iPhone/WebGPU timing. The native guard
recorded exit 0, no stop reason, no leftover processes, and a minimum 30% free
system memory. Metal heap windows were bounded at 16 MiB; an earlier default
window run stopped at the memory reserve guard. That stopped run is excluded
from the results above.

## Independent checks and the remaining rejection

The selected primary candidate passed the existing heldout rule: no family may
increase loss, and mean family loss must improve at least 100 ppm (0.01%). All
11 heldout families improved.

A separate language audit excluded the original validation/heldout windows and
used 512 nonoverlapping windows, with 63,535 scored tokens:

- Base loss: 3.5173432 nats/token.
- Candidate loss: 3.5092286 nats/token.
- Change: -0.2307%.
- Paired block-bootstrap 95% interval for the absolute loss change:
  [-0.01049, -0.00605] nats/token (16 blocks of 32 windows).

Next, the **same 144-update configuration** was retrained from the original
checkpoint using the exact proposed public round 2 schedule: data offset 32 and
seeds 5/6. Ten heldout families improved, including language (-0.1996%), but SHA
retention increased 0.0512%. The unchanged gate correctly rejected that
candidate under its stated rule. This failed confirmation is not omitted or
relabelled as a pass.

SHA retention has four heldout examples (695 supervised tokens) and no training
examples in the current mix. Its tiny drift is enough to reject a round. That
identifies both a coverage gap and a very strict acceptance policy; it does not
prove that relaxing the threshold would be harmless. Do not repeatedly tune
against these heldout results or claim that selecting a different seed solves
retention. Further work should add separately generated SHA training coverage
and a larger, fresh retention audit before deciding whether a nonzero margin
is justified.

## Reproduction and implementation

`scripts/webgpu_train/local_tuning.py` runs guarded full-model experiments on
the Mac with the pinned campaign native binaries. Use a fresh output directory:

```sh
python -m scripts.webgpu_train.local_tuning CAMPAIGN OUTPUT
python -m scripts.webgpu_train.local_tuning CAMPAIGN CONFIRM_OUTPUT \
  --arms extended --offset 32 --seed-index 2 --evaluation heldout
```

`launch_audit.py` prepares independent language windows and `launch_finalize.py`
evaluates both checkpoints against the frozen gate and that audit.

The campaign now supports a pinned `examples_per_family` budget (default 1,
range 1–64). Both local and cloud round preparation use the same schedule.
The optional idle-journal migration permits only an explicitly selected budget
change and preserves completed-round history; model bytes, data, learning rate,
and quality policy must still match. No migration was applied to production.

A Linux image with budget 16 was built and its unchanged model-content pin was
checked, but it was not deployed or GPU-qualified for this longer round.
Production verification continues to be a cloud responsibility; these Mac
experiments do not turn the Mac into the public verification server.

All 38 focused campaign/service tests pass, including production/experiment
schedule equivalence, train/validation separation, mask preservation, and
rejection of unauthorized migration changes.

Machine-readable measurements and full-result hashes are in
[the result summary](reports/webgpu_launch_tuning_20261203.json). Full logs,
guard records, checkpoints, and native GPU evidence are retained locally under
`build/public-gpu-pilot/launch-tuning-mac/`.
