# Profiling and fixing combined rollout reuse

The final matched full-M5c run favors combined reuse: **11.25 vs 13.26 seconds
for rollouts (15.1% less time)** and **35.90 vs 37.14 seconds for the entire
training loop (3.3% less time)**. This is a measured result on this workload,
not a universal speed guarantee. Ordinary batching remains the default.

The earlier 77.45-versus-45.61-second gap was not reproduced consistently.
Even unchanged controls ranged from 39.86 to 49.89 seconds in this session;
VM, Xcode and simulator activity were observed. It would be misleading to call
77.45 → 35.90 an optimization speedup.

## What the profiles showed

The investigation separated decoder requests, circuit execution, per-tool
execution, live-state comparisons and copies. Modes were alternated graph by
graph within one resident model, with identical workspace residency, inputs
and random streams. This avoids conflating different checkpoint loads with
algorithm costs. All modes produced identical tapes.

- The original live skill cache helped: native circuit work fell from about
  1.27 to 1.06 seconds on the four-graph screen. State comparisons and copying
  cost tens of milliseconds, not the seconds needed to explain the old gap.
- Reference binding still consumed about 0.40 seconds, roughly 40% of remaining
  native work, because it was excluded from reuse.
- Decoder feed, prefix copying and sampling ended separate GPU batches. A
  traced real graph performed **96 waits for 7,316 operations**. Fusion performs
  the same operations with **48 waits**, reducing command buffers from 895 to
  848. This logging probe establishes dispatch counts, not a timing speedup.
- Skill attention evaluated zero contributions repeatedly. Quantized hard
  attention assigns exactly zero probability to most prior rows, but the old
  value loop read every row separately for every output component. It also
  evaluated the exponent polynomial before applying its existing zero cutoff
  and divided zero exponents by the softmax sum.

## Changes and exactness

One outer GPU command batch now covers decoder feed, prefix copies and sampling.
Kernel order is preserved and results are read after synchronization. The
unfused path remains available for tests and profiling.

Reference binding and ordinary result echo can reuse computation only when their
features, position and every prior K/V byte match. Each attempt retains private
state, outputs, RNG, arbitration and specification checks. Equal call syntax with
different referenced values does not establish equality. Port-enabled echo,
filesystem, actors and external effects remain excluded. M5c's port-enabled echo
is therefore still independent; its expanded reuse set contains five nets.

The attention kernel applies its existing exponent cutoff early, avoids division
when an exponent is exactly zero, and accumulates nonzero-probability value rows
contiguously. It reuses query scratch after scoring, sized for the larger of query
and value width. Each output component preserves the original summation order,
wrapping arithmetic, rounding and saturation. No approximation or probability
threshold was introduced.

Alternating CPU replays of real full-model trajectories, with timers inside the
kernel disabled, isolate the numerical change:

| Configuration | Old native kernel (s) | New native kernel (s) | Reduction |
| --- | ---: | ---: | ---: |
| Reuse disabled | 1.185 | 0.943 | 20.4% |
| Same safe reuse allowlist enabled | 0.890 | 0.709 | 20.3% |

These are means of four repetitions of four graphs. Both kernels used the same
current allowlist; this table isolates the numerical kernel, not expanded reuse
eligibility. Every feed was checked against independent Python specifications.

## Final alternating rollout profile

With the final attention kernel in every mode, four rounds alternating modes
inside one loaded model produced these mean times per four-graph workload:

| Mode | Total rollout (s) | Decoder requests (s) | Native circuits (s) |
| --- | ---: | ---: | ---: |
| Ordinary, unfused | 2.969 | 1.943 | 0.966 |
| Combined, unfused, old four-net allowlist | 2.726 | 1.871 | 0.796 |
| Ordinary, fused | 2.711 | 1.686 | 0.966 |
| Combined, fused, expanded safe allowlist | 2.469 | 1.674 | 0.736 |

Combined is **9.0% faster than current ordinary batching** in this controlled
rollout profile. All four rounds are included, startup is excluded, and native
profiling counters are enabled in every mode. This supplements the full training
comparison; it does not replace it.

## Full training comparison

Full M5c `tools-unified-m5c/step_05860`, transformer/trainer on Metal, compiled
skill circuits on CPU. Four updates, 16 graphs, 64 attempts, four attempts per
graph, microbatch two, checkpoint interval four. Both final runs use identical
current source and decoder/trainer binaries, without profiling timers.

| Final configuration | Load (s) | Rollouts (s) | Train/save (s) | Whole loop (s) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary batching | 3.12 | 13.26 | 18.91 | 37.14 |
| Combined + exact skill reuse | 3.23 | 11.25 | 19.62 | 35.90 |

Whole-loop timing also includes trainer startup and batch writing; initial/final
evaluation is excluded. Training/save remains the largest component, so faster
rollouts translate into a smaller total gain. Current combined also took 39.39
seconds in an earlier repetition. All runs, including an intermediate version
before the attention changes and the drifting old controls, are retained in the
JSON. They are not all equivalent ablations and are explicitly version-labeled.

## Validation and reproduction

**92 tests passed**, including CPU/Metal fused/unfused sampling, private RNG,
branching and reset behavior, weight reloads, metadata rejection, reference
isolation, all-wire equality during live binding/echo, and native attention
against the independent integer reference. Numerical cases cover dense,
one-hot and mixed attention, wide value vectors, signed int32 limits, and
exponent cutoff boundaries.

The final ordinary and combined runs and the earlier final-kernel combined run
match the sequential reference for all rollout tapes, rewards, forced/written
flags, training batches, and **all 442 checkpoint arrays including optimizer
state**. Final screen remains 6/24 and language CE 3.8607375972916733. This is an
execution optimization, not a learning gain; no checkpoint is promoted.

Rebuild `examples/hybrid_int_gen.tern`, then run:

```sh
python -m tfs.profile_graph_reuse --step STEP --data DATA/train.json \
  --decoder BIN --out RESULTS --graphs 4 --rounds 4
```

The profiling mode alternates dispatch and allowlist ablations on the same
current attention kernel. Fused phase times measure enqueue/final synchronization,
not independent GPU kernel times. Training reproduction uses the commands in
[graph_rl.md](../../graph_rl.md), comparing `--rollout-mode batched` with
`--rollout-mode combined --skill-cache-mb 32` in distinct output directories.

[reuse_profile.json](reuse_profile.json) contains raw profiles, control and final
training configurations/timings, version labels, source and binary hashes,
attention density counts, wait counts and exactness audits. Local tapes and
checkpoints remain in the recorded run directories.
