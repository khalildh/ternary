# M5c learning diagnosis and numerical fixes — November 16, 2026

Two training defects were found: resetting the optimizer also rebased the tied
ternary embedding's reference learning rate, making its eta/gamma about eight
times too large for this continuation; and signed policy gradients saturated
inside backward before the optimizer's clipping diagnostics. Both paths are
corrected. These fixes reduce regression but **do not yet demonstrate improved
general tool use**. Original M5c remains the recommended checkpoint.

All production trials use the complete original M5c checkpoint
`runs/tools-unified-m5c/step_05860`. Transformer decoding and integer training
execute on Metal. The six immutable compiled skill networks execute in C on CPU.
This graph curriculum exercises arithmetic/VM compositions and references; it
is not a test of the complete actor, filesystem, or browser skill set.

## What was wrong

The Python RL driver passed `from_opt=0` at initialization without a separate
`peak` argument. Native initialization therefore rebased the trit rule from the
checkpoint's saved peak 67109 to the new learning rate 8389. These rates use Q32,
not Q16. Its effective embedding eta/gamma became 328/8 instead of 41/1. The
other parameter families still used the lower requested learning rate.

`optimizer_options` now inherits the reference rate independently of resetting
moments. It reads `E.tset.txt`, then the saved schedule, with an explicit
`--trit-peak` override. `--initial-optimizer preserve` is a separate option;
resetting moments remains the default. Existing runs retain their own saved
reference on resume.

A full-model diagnostic on four previously failed training graphs confirmed
that gradients can fit examples. Sixteen repeated graph-teacher-only updates
changed exact success from 0/4 to 4/4 in every arm:

| Initialization | Teacher CE, initial → final | Changed E trits | Development success |
| --- | ---: | ---: | ---: |
| Old reference reset | .207626 → .000831 | 2,014 | 10/64 |
| Preserve reference, reset moments | .207626 → .008570 | 24 | 17/64 |
| Preserve reference and optimizer | .207626 → .041390 | 63 | 17/64 |

Original development success was 19/64. This is a fitting diagnostic, not an RL
result or evidence of generalization. It exposes collateral regression from
aggressive embedding changes.

## Backward saturation

On the first actual production batch, trainer and decoder decision losses
matched exactly at all 25 probed positions. The failure was not a loss-scoring
mismatch in that probe. The combined backward pass recorded 405 activation/gain
saturations despite the separate optimizer clipping counter reporting zero.
RL-only backward recorded 269, replay-only 135, and teacher-only zero. Component
cosines do not show systematically reversed gradients: RL/teacher was .29247;
replay/teacher was approximately -.00174.

The new default `--gradient-divisor 16` reduces signed Q16 row weights before
backward, restores gradients in int64 accumulators, then averages, clips and
updates. It preserves intended scale subject to integer rounding; it is not
bit-identical to an unscaled backward pass. On the probe, divisor 16 removed all
405 saturations (gradient cosine .99772 versus the saturated reference).
Divisor 32 versus 16 had cosine .999474 and 3.24% relative gradient difference.

A fixed divisor was insufficient for every later batch. The final implementation
therefore discards a saturated backward pass and retries with twice the divisor,
using the same inputs and seeds, before any optimizer update. It rejects
continued saturation at 256 and restored matrix gradients outside int32. It logs
accepted and discarded counters separately. A capability check rejects old
trainer binaries that would silently ignore scaling. Divisor 1 retains the
legacy backward path and is needed explicitly to resume older unscaled runs.

Full-production-batch verification, with doubled signed weights still within the
64-Q16 bound, needed three retries (2 → 4 → 8 → 16), discarded 503 saturation
events and finished with zero. All 77 gradient/loss arrays matched a direct
static-divisor-16 reference **bit for bit**. This verifies retry isolation, not
quality equivalence to floating-point training.

## Training comparisons

Same original model, first training graphs, rollout seeds and four-attempt
reward groups; four graphs per update and two-row GPU microbatches. Baseline
language CE is 3.674947 on 30,898 scored targets. This language panel is a
regression screen, not a comprehensive language benchmark.

| Run | Updates | Hint / replay weight | Development exact | Stops | Language CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original M5c | 0 | — | 19/64 | 63/64 | 3.674947 |
| Previous uncorrected run | 32 | .1 / .2 | 10/64 | 58/64 | See prior report |
| Preserve reference, reset moments | 32 | .1 / .2 | 18/64 | 64/64 | 3.665666 |
| Preserve full optimizer | 32 | .1 / .2 | 17/64 | 64/64 | 3.672912 |
| Fixed reference, static divisor 16 | 32 | .5 / .2 | 19/64 | 64/64 | 3.667488 |
| Same run, continued | 64 | .5 / .2 | 18/64 | 64/64 | 3.660415 |
| Adaptive divisor + prefix curriculum | 32 | .5 / .2 | 18/64 | 64/64 | 3.666424 |
| Same curriculum, continued | 64 | .5 / .2 | 16/64 | 62/64 | 3.662230 |

The two 32-update reference-rate controls isolate optimizer initialization. The
later trials change multiple factors and do not isolate RL-specific gains. All
use a combined policy/teacher/replay objective; there is no matched auxiliary-only
control for the new .5/.2 mix.

The static-divisor run accumulated 26 activation/gain saturation events over its
64 updates. The adaptive curriculum run accepted zero, discarding 34 events
across five retries. No compiled/spec mismatches occurred in those two runs.

## Sparse multi-step experience and tested curriculum

In the static-divisor 64-update run, actual call counts gave:

| Required calls | Graphs | Successful sampled attempts |
| --- | ---: | ---: |
| 0 | 7 | 12/28 |
| 1 | 84 | 224/336 |
| 2 | 73 | 74/292 |
| 3 | 53 | 30/212 |
| 4 | 39 | 6/156 |

34 of 39 four-call groups contained no successful attempt; 27 never reached the
last call with the preceding call sequence correct. This supports sparse useful
long-chain experience as a remaining obstacle, but does not prove it is the only
cause of poor generalization.

The optional `--prefix-curriculum .5` supplies verified completed calls as
context for half of eligible multi-call groups, leaving at least one call for
the model. Supplied tokens have no direct loss and earn no partial reward.
Independent RNG preserves replay sampling. Evaluation always starts from the
original prompt. The 64-update trial scaffolded 83 of 256 groups; its reported
training successes must not be read as unassisted full-task accuracy. Since it
failed to improve development accuracy, this curriculum remains off by default.

A separate temperature-1 development probe (four attempts for each of 64 cases)
also failed to show average gains: base 50/256 exact versus balanced update-32
48/256. Pass@4 rose 16/64 → 20/64, but that does not overturn the lower per-attempt
success and reward. Both stopped 222/256 times.

## Reserved evaluation and validation

A fresh 512-case set was reserved before scoring, with duplicate operand keys
and exact prompts removed against earlier data, including prior M5b/M5c keys.
It uses the generator's held-out shapes and phrasing. SHA-256:
`1daa6ff04871136a2458f53fa895e76de1ebd20076c082de274e9736c4036442`.

The selection rule was recorded before final evaluation: language CE within
+.03 of baseline, then maximum development exact success, stops, lower language
CE, earlier iteration and label. Among six candidates it selected balanced
update 32. The reserved result rejects that candidate:

| Metric | Original M5c | Selected update 32 |
| --- | ---: | ---: |
| Exact task success | 139/512 (27.15%) | 122/512 (23.83%) |
| Correct answer | 203/512 | 195/512 |
| Exact call sequence | 140/512 | 122/512 |
| Explicit stop | 505/512 | 511/512 |
| Invalid completion | 1/512 | 0/512 |
| Compiled/spec mismatch | 0 | 0 |

There were 13 gained and 30 lost cases. The paired change is -3.32 percentage
points; a case-resampling 95% bootstrap interval is [-5.86, -.78] points
(20,000 resamples), with exact paired binomial p=.01372. These statistics describe
this generated panel, not independent real-world task families or repeated
training seeds. No training parameters were changed after inspecting this set.
The unchanged original checkpoint remains recommended.

An initial single-process evaluation stopped progressing after 103 cases; its
captured stack was in native fault handling around Metal synchronization, and
the process session exited 138 without a score. This infrastructure failure is
not a model score. The full same 512 cases were then rerun in 32-case independent
process blocks for both checkpoints, with all outputs retained and aggregated
in original order. Greedy sampling, budgets, checkpoints and scoring were
unchanged. The underlying native fault has not been diagnosed or repaired here.

**51 graph-RL tests pass**, covering signed CPU/Metal gradients, grouped and flat
heads, trit updates, divisors 1/16, one/multiple microbatches, resident versus
restarted optimizer state, source/mismatch isolation, reference-rate inheritance,
and curriculum reward/mask boundaries. The adaptive retry also has the full-model
77-array numerical comparison described above.

[Raw diagnosis, configurations, hashes and results](learning_fix_20261116.json)
retain all trial summaries, including failed trials. Large checkpoints, rollout
tapes, batch arrays and logs remain in the referenced local `runs/` directories.
The [previous 128-update trial](learning_20261116.md) remains historical evidence.
No checkpoint is automatically promoted.
