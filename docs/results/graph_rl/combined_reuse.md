# Combining batched rollouts with decoder and skill-state reuse

This report records the original tree/snapshot implementation. See
[decoder overhead follow-up](resident_decoder.md) for the current single-switch,
live-state path and subsequent measurements.

Implemented and tested on full M5c `tools-unified-m5c/step_05860`, with the
integer transformer on Metal and six compiled skill nets on CPU. **Exactness
passes; a consistent end-to-end training speedup is not established.** Ordinary
batching remains the default. Both optimizations are opt-in.

## Matched training runs

Four updates, 16 graphs, 64 attempts, four attempts per graph, resident trainer,
two-row training microbatches. These runs use the same current decoder binary,
checkpoint, data, seeds and objective. Combined ran first, batching second.

| Configuration | Rollouts (s) | Whole training loop (s) |
| --- | ---: | ---: |
| Batched | 17.97 | 47.41 |
| Combined decoder reuse + 32 MiB skill cache | 20.53 | 49.09 |

Combined is **14.3% slower for rollouts and 3.6% slower overall** in this matched
run. Baseline/final evaluations are outside the training-loop interval.
Comparing against older measurements from another session would overstate gains.

All rollout tapes, written/forced flags, rewards, training input/target/weight
arrays, and **442 final checkpoint arrays including optimizer state match
exactly**, both against the matched batching run and the earlier sequential
reference. Final evaluation remains 6/24 exact tasks and language CE
3.8607375972916733. This validates computation reuse, not improved learning;
no checkpoint is promoted.

Combined avoided 5,725 of 13,892 padded-batch input-position computations
(41.2%), computing 8,167 instead. This denominator includes finished-lane
padding and differs from the shorter sequential workload. Copying KV prefixes,
maintaining row ownership and allocating contexts can outweigh the reduction.

## Fixed-checkpoint measurements

Four graphs / 16 attempts per measurement, no updates. All four modes were loaded;
the script records cold measurements separately and then runs each workload in
forward and reverse mode order. Table entries are means of the two warm passes.
"Repeated" uses greedy decisions, so all four attempts have the same trajectory;
"sampled" uses independent fixed seeds at temperature 1.

| Mode | Sampled seconds | Attempts/s | Repeated seconds | Attempts/s |
| --- | ---: | ---: | ---: | ---: |
| Batched | 5.140 | 3.11 | 2.517 | 6.36 |
| Combined decoder | 4.672 | 3.42 | 2.669 | 6.00 |
| Batched + skill cache | 4.189 | 3.82 | 2.712 | 5.90 |
| Combined decoder + skill cache | 4.277 | 3.74 | 2.040 | 7.84 |

The combination is 16.8% faster on sampled attempts and 19.0% faster on repeated
attempts in these warm means, but timings vary substantially: sampled batching
ranges from 4.51–5.77 seconds; combined plus skills from 3.63–4.92. The training
comparison above reverses the ranking. Two warm measurements are insufficient
to establish a reliable general speedup on this shared Mac.

Pure-skill transition cache hit rate is 28.4% on warm sampled attempts versus
53.6–54.4% on repeated attempts. Native circuit time for combined plus skills is
1.28 seconds sampled and 0.82 seconds repeated, compared with batching's 1.29
and 1.00 seconds. Thus the lower-hit workload shows essentially no native skill
time saving; repeated inputs show about 18%. Rates count **per-net transitions**,
not completed semantic tool calls. The unchanged binder, echo, independent spec
checks and host orchestration also consume time. Cold measurements include the
first lazy context allocations and are retained in the JSON report.

## Equivalence and isolation

The decoder computes one row per distinct complete token history and samples
each logical attempt independently. At divergence it copies the KV prefix on
device into private rows. Previously diverged histories never merge merely
because a later token matches. Prompts and new model snapshots reset ownership.

The optional C cache is separate from decoder sharing. Each attempt resolves
references through its own compiled bind net. Only calc/sort/big/VM transitions
are eligible. Reuse requires matching immutable weight-blob identity, net index,
execution limit, position, input features and every prior attention K/V byte.
This is deliberately stricter than equal resolved arguments. Each hit restores
wires, outputs and new K/V into the consumer; arbitration and spec checks remain
independent. Filesystem, actors, transport and external effects are excluded.

Validation: **54 tests passed**: 42 graph-RL tests and 12 existing compiled
grouped-decoder tests. They cover CPU/Metal sampling, divergence inside prefill,
inactive lanes, resets, independent RNG, interleaved circuit contexts, changed
operands, and reference expansion. Different ordinary-text histories with
equivalent calculator state reuse computation. The same skeleton resolving to
27+13 versus 28+13 produces 40 versus 41. Different context limits and separately
allocated weight blobs cannot attach to the same cache. All-wire comparisons
and continued execution verify state restoration, not just the first output.

## Memory and limitations

The C cache caps stored entries at 32 MiB. Including metadata and its temporary
entry, measured peak cache allocation was 35.22 MiB in the fixed-checkpoint test
and 36.98 MiB across the four-update run. This excludes the already-required
private circuit contexts. The general bound is the configured stored-entry
limit plus one temporary entry of at most half that limit and small metadata.

Decoder contexts for encountered row counts are pooled. For four attempts,
allocating all widths 1/2/3/4 reserves ten rows of KV capacity instead of four.
For this model (D=768, 12 layers, 8 heads, 4-bit KV, tmax=2048), the six extra
rows add **117 MiB of KV capacity**, plus inference/prefill workspaces. Model
weights and RoPE tables are shared. This implementation is not a RAM-saving
paged-KV allocator. JSON includes `ps` RSS snapshots, but those are neither peak
process memory nor a full accounting of Metal allocations.

No arbitrary semantic equivalence across different positions is assumed.
Memory checks and state copies are real costs, even when a mathematical result
is identical. The previous-trajectory sequential cache remains a separate mode;
combined mode shares within the live batch and does not retain a cross-batch
decoder trie.

## Reproduction

Rebuild `examples/hybrid_int_gen.tern`, then use the runner commands in
[graph_rl.md](../../graph_rl.md) with `--updates 4 --graphs-per-update 4 --group 4
--microbatch 2 --checkpoint-every 4`. Compare `--rollout-mode batched` against
`--rollout-mode combined --skill-cache-mb 32`, using separate output directories.

For the fixed-checkpoint comparison:

```sh
python -m tfs.benchmark_graph_reuse --step STEP --data DATA/train.json \
  --decoder BIN --out RESULTS
```

[combined_reuse.json](combined_reuse.json) retains raw timing repetitions,
configurations, native execution time, memory counters, input-position counts,
checkpoint equality and rollout hashes. Complete tapes and checkpoints remain
in the local run directories named in the configurations.
