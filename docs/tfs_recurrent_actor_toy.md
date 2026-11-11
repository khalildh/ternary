# A single recurrent graph for compiled actors and mid-layer skills

The [compiled clock experiment](tfs_compiled_clock_toy.md) still invoked an
imperative decoder to execute each enabled token. This experiment exports the
clock, actor controller, skill, transformer arithmetic, phase control and cache
updates into **one serialized state-to-state integer tensor graph**. Loading
that artifact needs neither a decoder object nor actor/skill callbacks, the
source checkpoint, or the original circuit directories.

The same trained four-block, width-128 checkpoint is reused without training.
The architecture is bounded to 160 physical token slots, depth-2 serial actors,
and the same addition skill. This does not extend the skill set or correct the
learned policy's existing out-of-range errors.

## What moved into the graph

The recurrent state contains actor registers, token/owner/position memories,
per-owner counts, logits, pending results, the execution phase, current residual,
latched token/skill ports, final residual/token, and every layer's K/V levels and
scales. Nothing about a suspended forward pass is hidden in a decoder object.

Each token takes six microticks:

| Phase | State update selected by compiled gates |
|---|---|
| 0 | Choose token; update token memory; latch actor transition, private mask and skill input; load embedding |
| 1 | Apply block 1; write only block 1's addressed K/V row |
| 2 | Apply block 2; write its K/V row; inject the compiled skill result |
| 3 | Apply block 3 to the skill-modified residual |
| 4 | Apply block 4 |
| 5 | Compute logits; commit actor registers, completed-token count, final residual and pending result |

The phase controller is exported from `recurrent_phase_net.tern` as ReGLU
weights. Its one-hot outputs select a block's fixed weight bank, RoPE position,
cache bank and write address. A shared block arithmetic graph executes the
selected weights. Cache writes use arithmetic gates over the full bounded
cache; there is no host `cache[layer, address] = value` operation. In token
mode the skill runs at completion and its result becomes the next forced token.

The original actor, clock, skill, phase and result-port circuits are flattened
into sparse ReGLU levels inside the enclosing graph. The artifact consists of
`graph.json`, `constants.npz`, and `initial.npz`. The inline graph has 606 tensor
nodes; token mode has 601. Both carry 42 recurrent tensors totaling 195,600 bytes. Its opcodes are numerical
operations, including matrix products, integer normalization and quantization,
rounding, tensor reshapes, and sparse ReGLU levels. There is no opcode for a
transformer block, decoder call, actor dispatch, skill callback or conditional
execution.

This is a compiled **integer tensor graph with ReGLU control networks**. It does
not lower every integer division, normalization or matrix product into scalar
ReGLUs. The learned transformer's existing mixed integer representation is
preserved; the whole artifact is not a matrix containing only ternary values.

## What remains outside

A generic evaluator executes the fixed node list, using CPU NumPy integer
kernels. Every node runs on every microtick; it does not inspect phase, halt,
actor state, or operator enable bits to decide what to execute. The feedback
loop can be exactly:

```python
state = graph.fresh()
# Populate external inputs before beginning the experiment.
for _ in range(tick_budget):
    state, diagnostics = graph(state)
```

Compiled gates decide which candidate results become state. After halt or the
token budget, the complete recurrent state is absorbing: additional graph
invocations leave every tensor unchanged. **Arithmetic still executes on those
idle ticks.** This differs from the previous clock's gated decoder, which skips
transformer computation when disabled.

An optional observation shell records events, accepts the graph's stop
handshake, and makes the experiment convenient to inspect. It never chooses
blocks, writes caches, supplies skill answers or changes future graph inputs.
Tests also run raw fixed feedback without that shell.

Mutable state is carried in tensors. Fixed weights describe how to transform
it. Physical arithmetic and the feedback mechanism remain necessary.

## Validation

Comparison uses the same prompt, checkpoint, skill, capacity and delivery mode.
Every completed token must match the prior compiled clock's token, owner,
position, actor registers and logit hash. Final logits, pending state, all token
memory/counters, final residual/token, and every K/V level and scale must match
exactly. Selected full conversations compare every block's residual too.
Registry audit is disabled equally; actor control and all numerical attention
isolation remain enabled in both systems.

Structural tests cover:

- Full nested, dependent, sibling, leaf and depth-limit-refusal executions in
  both delivery modes.
- Fixed budget cuts, empty budget, a full cache, rejected forced input and
  absorbing halt/fault state, including an invalid result intervention mid-forward.
- Cache writes limited to the compiled layer and address on each microtick.
- Immutable input state and serialization/restoration during a forward pass,
  including immediately after a live mid-layer skill.
- Quoted control-looking tokens and private scratch of different lengths.
- A loaded artifact running with decoder construction, old clock execution,
  actor callbacks, skill callbacks and host argmax replaced by failing stubs.
- Native Tern exports of the new phase and intervention-port circuits, requiring
  byte-identical files to interpreted export.

Counterfactual tests set an explicit graph input that adds one to actor 1's
skill result. The bounded result port applies this through compiled weights;
no host callback supplies the recurrent graph's answer. Zero offset is the
ordinary run. A separate zero-port mode checks that the trained model depends
on skill injection.

## Measured results

The full CPU run produced **968/968 exact compiled-clock/recurrent pairs**:
484 tasks in each delivery mode. In-range accuracy remains **424/424 per mode**;
the existing out-of-range nested failure remains **0/60 per mode**. No training
updates were performed.

All **64/64 counterfactual comparisons** match and propagate the altered first
child result through the second child's operand to the final answer. All 32
zero-port controls match, with 0/32 correct. Two raw fixed feedback runs execute
974 microticks each, including idle ticks, and preserve exactly the same final
state as the stop-handshake path. The mid-forward fault test also preserves
every tensor after the error.

The warm benchmark used 24 paired free-generation runs per delivery mode:

| Delivery | Compiled clock | Recurrent graph | Recurrent / clock |
|---|---:|---:|---:|
| inline | 8.234 s | 35.957 s | 4.37× |
| token | 10.923 s | 44.491 s | 4.07× |

The recurrent evaluator performs six full graph evaluations per token. That
includes repeated controller work, weight-bank selection, full bounded cache
selection/write arithmetic, and unused numerical candidates on each phase.
This prototype pays that cost to remove semantic scheduling from its executor.
Machine load and all raw timings are recorded; these are CPU reference results.

**33 CPU regression tests passed**, and the nine new tests also passed with the
default random-checkpoint fixture. Both new native Tern exporters reproduce all
44 exported files exactly. The loaded graph's numerical execution is tested on
CPU NumPy, not as a native end-to-end executable.

Evidence: [report](results/recurrent_actor_cpu/report.json),
[all paired episodes](results/recurrent_actor_cpu/episodes.jsonl),
[phase/event/token traces](results/recurrent_actor_cpu/traces.jsonl),
[regression tests](results/recurrent_actor_cpu/tests.log), and
[default fixture tests](results/recurrent_actor_cpu/default-fixture-tests.log).

## Reproduce

Use the checkpoint and dataset from the
[combined actor/skill toy](tfs_actor_mid_toy.md). Set `ACTOR_CHECKPOINT` and
`ACTOR_DATA` to their paths. From the repository root:

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m tfs.recurrent_actor_eval "$ACTOR_CHECKPOINT" \
  --data "$ACTOR_DATA" --out build/recurrent_actor/evaluation
TERN_CLOCK_DATA="$ACTOR_DATA" TERN_CLOCK_CHECKPOINT="$ACTOR_CHECKPOINT" \
  TERN_CLOCK_NETS=build/recurrent_actor/evaluation/clock \
  python -m pytest -n0 -q -rs tests/test_recurrent_actor.py
```

An existing exported clock can be supplied with `--clock`. Tests without the
checkpoint environment variables create a random checkpoint for structural
checks; learned accuracy is measured only with the trained checkpoint.

The CPU benchmark uses warm paired free generation, randomized old/new order,
equal diagnostics, and construction excluded. It measures the stop-handshake
path; fixed-budget idle-state tests are separate. These measurements concern
the reference tensor evaluator, not an optimized native or GPU runner.
