# Batched rollouts and reuse of computed prefixes

Completed on full M5c (`tools-unified-m5c/step_05860`) on Metal, with four
updates, 16 graph prompts, and 64 attempts per configuration. Training settings
and seeds are unchanged; each update still has 24 conversation rows and two-row
training microbatches. The resident trainer is enabled for every configuration.

| Rollout mode | Rollout time, seconds | Whole training loop, seconds |
| --- | ---: | ---: |
| Sequential reset/prefill | 28.82 | 72.32 |
| Sequential prompt-cache reuse | 25.83 | 68.99 |
| Batched, four attempts per graph | 23.11 | 59.10 |
| Sequential trajectory-cache reuse | 20.30 | 61.64 |

Batched decoding had the lowest measured whole-loop time, an 18.3% reduction,
and is now the default. Trajectory reuse had the lowest measured rollout time,
a 29.6% reduction, and is available with `--rollout-mode trajectory`.
Different prompts are still processed in separate groups. The decoder still
reloads updated weights between optimizer steps.

These are individual sequential runs on the same Mac, not repeated statistical
timing estimates. Startup, save, and training-stage times also vary with system
load and caches. Baseline and final evaluations are outside the training-loop
interval. The measurements do not establish a universal ranking for other
models, prompt lengths, or branch divergence rates.

A separate reversed-order check kept all decoders loaded and used the same
four graphs / 16 attempts at a fixed checkpoint, with no training updates.
Two measurements per mode averaged 5.03 seconds for the pre-change decoder,
4.97 for the new sequential decoder, 4.72 for batching, and 4.62 for trajectory
reuse. All tokens matched. The smaller warm-run gains and variation between
measurements reinforce that the timing improvements depend on workload and
system conditions; the new ordinary sampler did not show a large regression
against the old decoder in this check.

## Exactness

All four modes produced identical rollout token tapes, model-written/forced
flags, rewards, and training input/target/weight arrays. All **442 final
checkpoint arrays**, including optimizer state, matched the sequential
reference exactly. Every compiled circuit output was checked against its
independent specification in every attempt.

All final checkpoints scored 6/24 exact evaluation tasks and language CE
3.8607375972916733. The starting model scored 7/24. This is a performance
experiment, not an improved-policy claim; no checkpoint was promoted.

Validation: **33 graph-RL tests passed**, including eight rollout tests, and
**12 existing compiled grouped-decoder tests passed**. Coverage includes CPU and
Metal row isolation, per-row random streams, greedy/stochastic selection,
forced inputs, inactive lanes, compiled-circuit context interleaving, prompt
changes, and cached continuations that diverge into different branches.

## What is shared and what stays private

The batched decoder shares model weights across its four rows. Each row has
private attention history. Compiled-circuit contexts share one immutable weight
blob but own their mutable wires, attention caches, pending outputs, and errors.
Host circuit selection is serialized. Circuit execution remains on CPU; model
decoding and training run on Metal.

Each row uses the same seed and token-position counter as its corresponding
one-row attempt. The grouped sampler uses draw indices 0 and 1 for every row;
using the ordinary batched sampler's row-dependent indices would change the
rollouts. Finished or forced-output lanes skip sampling. Finished-lane padding
never enters returned tapes or training targets. Forced-only stretches are
prefilled together when a model decision is next needed.

The trajectory cache keeps the previous attempt's KV history and the small
normalized inputs to the output head at decision positions. For an identical
input prefix, it restores those inputs and samples with the new attempt's seed.
At the first differing input token, the cached tail is invalidated. Prompts and
continuations are reused; sampled actions, rewards, and tool execution are not.
Changing model weights starts a fresh decoder and cache.

In this run, trajectory mode skipped **2,112 prompt-prefix positions** plus
**2,959 additional supplied positions** whose model encodings were already
cached. The circuits and their specification checkers still executed every
attempt independently. This cache retains the previous path, not all branches.
It currently requires unsteered, raw-policy grouped GPU sampling, one requested
token at a time.

## Reproduction

Use the [runner commands](../../graph_rl.md) with `--updates 4 --group 4
--graphs-per-update 4 --microbatch 2 --trainer-mode resident
--checkpoint-every 4`. Run each `--rollout-mode sequential`, `prefix`, `batched`,
or `trajectory` from the same starting checkpoint and dataset in a separate
output directory. Rebuild the decoder from this PR; the batched and trajectory
protocols are new.

[rollout_optimization.json](rollout_optimization.json) records exact configs,
phase timings, update metrics, decoder binary hashes, and rollout-tape hashes.
Counters that were not recorded by an earlier benchmark invocation are null.
The local run directories retain the complete tapes, batches, and checkpoints.
