# Resident graph-RL training

The matched full-M5c run took **49.70 seconds instead of 87.02 seconds** for
four updates: **1.75× measured throughput**, with identical rollouts and final
numerical state. This optimizes the training runner; it does not demonstrate
better learned tool use.

## What changed

- `policy_serve` loads parameters and optimizer state once. Per-batch activation
  workspaces still follow the actual sequence length.
- The runner saves inference weights after each update for the decoder, and
  saves the full optimizer every four updates and at the end. Inference-only
  snapshots are marked and rejected for training restart.
- Resume replays updates after the last complete optimizer checkpoint using the
  original graph order, seeds, and language replay positions. Progress JSON is
  replaced atomically. A zero-gradient final batch can save state without taking
  another optimizer step.
- Per-phase wall times and native setup/compute/save times are recorded.

Two-row microbatches remain the default. A first isolated saved-batch measurement
favored six rows (3.22 seconds of compute versus 8.11), but that advantage was not
consistent in the warm resident trainer. Its first four full on-policy updates
took 52.48 seconds, compared with 49.70 for two rows. Changing microbatch size also
changes integer rounding/quantization and hence later sampled rollouts; it is
not a bit-exact replacement. The resident/process comparison below keeps the
microbatch size fixed.

## Matched four-update comparison

Both runs start from `tools-unified-m5c/step_05860`, use the same first 16 graph
prompts, four attempts per graph, auxiliary graph and language losses, seed 31,
and two-row GPU microbatches. Each update has 24 separate conversation rows.

| Measurement | Process per update | Resident trainer |
| --- | ---: | ---: |
| Training loop wall time, seconds | 87.02 | 49.70 |
| Trainer startup + training/save, seconds | 49.24 | 21.48 |
| Decoder loading, seconds | 13.34 | 8.98 |
| Rollout generation, seconds | 24.41 | 19.20 |
| Checkpoint bytes written | 4,264,066,576 | 2,476,027,205 |
| Final exact tasks / 24 | 6 | 6 |
| Final language CE | 3.8607375973 | 3.8607375973 |

Training-loop time includes resident startup, rollouts, updates, and saves;
baseline/final evaluation is outside that interval. Each configuration was timed
once, sequentially on the same Mac. Cache and system-load variation also affect
the unchanged decoder/rollout stages, so 1.75× is an observed end-to-end result,
not a hardware-independent speed guarantee. Checkpoint byte counts exclude
rollout logs and batch inputs.

All four rollout tapes and all token/target/weight batch files matched. All
**442 final checkpoint arrays (1,054,023,440 payload bytes)** matched exactly,
including optimizer state. CPU and Metal tests additionally cover changing
sequence lengths and checkpoint-only exports; all 25 tests passed. The starting model scored 7/24;
neither four-update result is promoted.

The longer six-row run completed 16 updates over 64 graphs / 256 attempts in
196.16 seconds. It scored 6/24 exact tasks and language CE 3.8570517511. It is
included as an additional completed workload, not evidence that larger
microbatches improve learning or preserve the two-row integer trajectory.

## Remaining costs and reproduction

The decoder still reloads updated inference weights each iteration, and attempts
are generated sequentially. Compiled circuit execution remains on CPU; the full
language model's decoding and training run on Metal. Batched rollouts and direct
weight transfer to a persistent decoder remain possible future work.

Use the [runner commands](../../graph_rl.md), with `--updates 4 --microbatch 2`.
Compare `--trainer-mode process` against `--trainer-mode resident
--checkpoint-every 4`, using different output directories and the same starting
checkpoint, data, and seeds. The original process path remains available for
regression comparisons. Full configurations, phase timings, and the longer
six-row run's results are in [pipeline_optimization.json](pipeline_optimization.json).
