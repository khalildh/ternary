# Decoder overhead during graph RL

This report records the earlier investigation. See [profiled reuse fixes](reuse_profile.md)
for the subsequent controlled measurements and kernel changes.

The overhead fixes preserve the full M5c computation, but **combined reuse still
has no demonstrated end-to-end training speedup**. Keep ordinary batched rollouts
and process-scoped decoders as defaults. Resident decoding and combined reuse
remain opt-in experiments.

## What caused extra work

A fixed-checkpoint rollout benchmark does not include the full training cycle.
After each optimizer update, transformer activations are stale: sharing old KV
would change the policy. Reloading weights, rebuilding packed representations,
backpropagation and saving snapshots still cost time. Reuse also adds state
comparison, copying, routing and extra decoder workspaces. Less mathematical
work need not mean lower wall time.

Profiling found concrete waste: inference retained matrix masters, gradients and
momentum; identical-dtype integer file loads scanned every element for an
impossible range overflow; reload converted large arrays on CPU; and the skill
cache copied full prefixes into snapshots even between adjacent batch lanes.
The original decoder tree also retained several row-count workspaces. Its first
lazy allocation took only about 55 ms in one profile, so it was not sufficient to
explain the slowdown by itself.

## Changes

- Batched inference uses frozen matrices and forward-only workspaces. Removing
  master/gradient/momentum allocations saves **1,818,206,208 bytes (1.69 GiB)**
  across 227,275,776 matrix elements. This is allocation arithmetic, not a peak
  RSS measurement; packed weights and inference workspaces still exist.
- Exact integer-dtype loads skip redundant min/max scans. Conversions still
  validate range, including unsigned inputs, narrowing, trit and fixed point.
- Optional resident reload converts checkpoint masters into existing int8 weights
  on Metal, refreshes packed/half forms and invalidates all KV and head caches.
  Changed tokenizer/tool/attention metadata is rejected. No old activations are
  reused across changed weights. Packed ternary embeddings are checked.
- Combined decoding shares one common prefix, then switches once to full-width
  batching when attempts diverge. It avoids intermediate two/three-row contexts.
  Extra KV capacity falls from **117 MiB to 19.5 MiB** for this four-attempt M5c
  configuration. Prefill chunks default to 64 tokens without truncating context.
- Eligible pure skill transitions compare against a preceding live lane's exact
  features, position and prior K/V. Hits copy all result wires and the new KV row;
  mismatches recompute without allocating a snapshot. Sequential attempts retain
  the bounded snapshot cache. Reset/detach/destruction invalidate live sources.
  Reference resolution, arbitration, RNG and specification checks stay private.

## Full-model measurements

Full M5c `tools-unified-m5c/step_05860`, integer transformer/trainer on Metal,
compiled skill circuits on CPU. Four updates, 16 graphs, 64 attempts, group four,
microbatch two, checkpoint interval four, identical curriculum/seeds/objective.
The training loop includes decoder load, rollout, batch writing and train/save;
baseline/final evaluations are excluded.

| Run | Decoder load (s) | Rollouts (s) | Train/save (s) | Whole loop (s) |
| --- | ---: | ---: | ---: | ---: |
| Batched, process decoder | 4.10 | 17.05 | 22.60 | 45.61 |
| Combined, live + snapshot prototype | 5.89 | 23.08 | 29.76 | 60.96 |
| Combined, final live-only batch path | 7.51 | 31.69 | 35.55 | 77.45 |
| Earlier batched resident control | 3.40 | 17.54 | 29.28 | 52.26 |

The final combined run was slower, not faster. These were sequential measurements
on a shared interactive Mac; a virtualization process around 200% CPU and active
iOS Simulator extensions were observed during the final run. Even the unchanged
trainer phase varied substantially. This limits causal attribution and does not
justify discarding the slow result or claiming a speedup. Earlier exploratory
runs and all phase timings are retained in the JSON rather than selecting the
best run. Residency lowered load time in some comparisons but did not consistently
lower total time, so it is not enabled by default.

## Correctness and scope

**78 tests passed:** 69 graph-RL/grouped-decoder tests and nine tensor-loader tests.
Coverage includes CPU/Metal sampling and gradients, independent RNG, branch
isolation, inactive lanes, metadata rejection, old/new/old weight reloads, packed
ternary validation, long prompts across prefill chunks, exact circuit wires,
changed operands, source destruction, and snapshot-free live reuse.

Current batched, final direct combined and resident-control runs match the
sequential reference exactly for every rollout tape, reward, forced/written flag,
training input/target/weight array, and **all 442 final checkpoint arrays including
optimizer state**. Final screen remains 6/24 and language CE 3.8607375972916733.
No learning gain is claimed and no checkpoint is promoted. This curriculum
exercises calc/sort/big/VM/bind/echo, not filesystem or actor behavior.

Rebuild `examples/hybrid_int_gen.tern`; run the commands in
[graph_rl.md](../../graph_rl.md). Compare `--rollout-mode batched` with
`--rollout-mode combined --skill-cache-mb 32`; both default to
`--decoder-mode process --rollout-prefill 64`. Residency is separately selectable.
[resident_decoder.json](resident_decoder.json) records full configurations,
progress, exploratory timings, source/binary hashes, allocation calculations and
exactness results. Local tapes/checkpoints remain in the run paths recorded there.
