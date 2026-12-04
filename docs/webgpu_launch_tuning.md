# M5c launch configuration study — 2026-12-03

## Selected launch configuration

Use **40 updates per donor**, four examples/windows from each of ten training
skill families, and 1:1 language replay. Keep the original learning rate
(`lr=67109` Q32), integer merge, and all quality thresholds.

After the SHA coverage fix below, a 10-update setting still regressed language
and big-text filesystem validation. The 40-update setting improved every
validation family and reduced mean family validation loss by **16.748%**. The
exact prospective public round 2 schedule passed the frozen heldout gate and
the larger audits: **0.150% lower language loss** (512 windows, 63,535 scored
tokens) and **1.570% lower SHA loss** (32 fresh complete histories, 3,866 scored
tokens). Both paired bootstrap intervals excluded zero.

A second consecutive 40-update round, starting from that candidate, also passed
all 11 families. By contrast, the second consecutive 160-update round regressed
three filesystem-related families and was rejected. A resource-guarded Mac
continuation attempt stopped at its free-memory reserve; it was rerun only
after the process had exited and system memory recovered. Its incomplete
outputs were not treated as a result.

The 40-update configuration is selected for shorter volunteer sessions and
two consecutive successful rounds, rather than the largest single-round loss
reduction. The longer 160-update cloud stress test matched **435 mutable files
per shard** against the Mac and passed the frozen gate, with 751,000 CUDA kernel
launches in 1,023.2 seconds. The learned-model/runtime content pin stayed fixed.
Browser upload, cloud promotion, and preparation from the promoted checkpoint
are separate end-to-end launch checks.

## Browser memory qualification

The 40-update workload exposed fragmentation inside the fixed 768 MiB browser
heap. The original browser build failed at updates 6 and 30 on the two shards.
Counting saturation in 64-row blocks reduced temporaries, but the first shard
still failed at update 24: its largest free span was smaller than the next
clamp allocation despite free space elsewhere.

The final runtime pages compact embedding gradients into OPFS during layer
backward, restores them before input embedding backward, and releases them
after the embedding update. This changes storage lifetime, not integer
arithmetic. The heap limit remains 768 MiB and maximum Wasm memory 1 GiB.
The site now asks for 4 GB of free browser storage to include scratch space.
Eight native checkpoint/save/resume cases remained byte-exact, including
partial gradient blocks and embedding-learning-rate variants.

Two concurrent full-model WebGPU donors on the M4 Pro completed all 40 updates,
validation, checkpoint serialization, and real public-cloud uploads. Their
trainer runs took 882.3 and 891.1 seconds, with 71,216 and 71,222 GPU matrix
multiplications. These runs used a local diagnostic asset proxy for the final
browser build, with actual cloud jobs and uploads. They are two tabs on one Mac,
not a new physical-iPhone qualification. The final Linux runtime independently
matched all 435 mutable files per shard against the Mac and passed all 11
heldout families on a T4.

[Browser evidence](reports/webgpu_launch_browser_20261203.json) records the
failed attempts as well as the completed donors. The real cloud replay subsequently matched 435 mutable files per donor. The
merged checkpoint passed all 11 heldout families, reducing mean family loss
from 3.088648 to 2.579137 nats/token (16.496%). The approved 3.6 GB checkpoint
was saved to the private cloud artifact store. This heldout measurement is
separate from the selection-set percentage above.

## Follow-up: fix SHA training coverage

Adding separately generated SHA training coverage resolved the observed
retention failure on the Mac. The first SHA-balanced trial used **160 updates
per donor**, 16 examples/windows from each of ten skill families, and a 1:1
language replay ratio. The later 40-update comparison above selected the launch
budget. Learning rate and quality thresholds remained unchanged.

Both the selection run and the exact prospective public round 2 schedule
improved all 11 validation families. The latter passed the unchanged frozen
heldout gate. It also improved language loss by **0.308%** on the 512-window
audit, and SHA loss by **8.473%** on **32 fresh complete SHA histories**. The
paired bootstrap intervals were below zero for both audits.

The SHA fuzzer generated 32 new training cases and 32 new final-audit cases.
All 64 passed the exact compiled artifact verifier, including request/result
and call-ledger checks. Full requested programs were disjoint from each other
and the original train/development/final sets. The training cases yield 96
contiguous policy windows, at most 201 tokens each. Every supervised source
token occurs once; tokens, runtime masks, and origin labels are unchanged.
The audit uses complete histories, not those shortened contexts. Windowing
does not claim equivalence of short-context and full-history model states.

This provides evidence of learning and retention, rather than a lower gate
threshold. Cloud replay and browser qualification remain separate checks.
Measurements and result hashes are in
[the SHA follow-up report](reports/webgpu_launch_sha_coverage_20261203.json).

## Initial comparison without SHA training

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

Every arm in the initial comparison started from the same checkpoint. Configuration selection used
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

At this stage, SHA retention had four heldout examples (695 supervised tokens)
and no training examples in the initial mix. Its tiny drift is enough to reject a round. That
identifies both a coverage gap and a very strict acceptance policy; it does not
prove that relaxing the threshold would be harmless. Do not repeatedly tune
against these heldout results or claim that selecting a different seed solves
retention. The follow-up above added separately generated SHA training coverage and a
larger, fresh retention audit; the zero-regression margin remained unchanged.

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

The campaign supports a pinned `examples_per_family` budget (default 1,
range 1–64). Both local and cloud round preparation use the same schedule.
The optional idle-journal migration permits only an explicitly selected budget
change and preserves completed-round history. A curriculum change additionally
requires an explicit matching input pin. Model bytes, learning rate, and frozen
quality policy must still match. No migration was applied in the initial study.

A Linux image with budget 16 was built and its unchanged model-content pin was
checked, but it was not deployed or GPU-qualified for this longer round.
Production verification continues to be a cloud responsibility; these Mac
experiments do not turn the Mac into the public verification server.

All 46 focused campaign/service/window tests pass, including production/experiment
schedule equivalence, train/validation separation, mask preservation, and
rejection of unauthorized migration changes.

Machine-readable measurements and full-result hashes are in
[the result summary](reports/webgpu_launch_tuning_20261203.json). Full logs,
guard records, checkpoints, and native GPU evidence are retained locally under
`build/public-gpu-pilot/launch-tuning-mac/`.
