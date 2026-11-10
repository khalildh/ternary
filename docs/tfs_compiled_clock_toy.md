# Compiled recurrent clock for actors and mid-layer skills

This experiment moves the remaining bounded clock policy into exported integer
ReGLU networks and compares it with the previous Python loop. It reuses the
trained [combined actor/skill toy](tfs_actor_mid_toy.md) from PR #377 without
updating any model weights.
The actor controller, transformer, skill circuit, and mid-layer projection stay
unchanged. This is a clock experiment, not another training run.

## What executes in the weights

`examples/wire/clock_net.tern` exports a head-free circuit that computes:

- Greedy argmax over all 85 signed integer logits. A balanced tournament preserves
  the first-token tie rule, including signed int32 extremes.
- Prompt, actor copy/literal, pending skill result, and model-token priority.
  Supplied prompt tokens must match any forced token at that position.
- Active/stop and sticky fault signals, bounded by a supplied token budget and
  physical capacity. Invalid copy addresses and forced prompt mismatches stop
  the clock before a transformer call or architectural state write.
- Token, owner, and local-position memory writes, the next physical address, and
  per-owner position counters.
- The actor-private causal attention mask and the seven most recent local token
  IDs presented to the skill. Python does not filter tokens or count positions
  to construct that skill input.

`examples/wire/clock_commit_net.tern` exports an elementwise state-commit gate.
Actor registers, logits, and pending-result state retain their previous values
when the clock is inactive. All circuit coefficients are ternary; activations,
addresses and accumulations use integers. This does not make every transformer
parameter or activation a trit.

The default decision graph has 20,323 wires, 19,091 operations, 58 levels and
62,823 nonzero trits. The commit graph has 18 wires, four operations, three
levels and nine trits. The fixed memory capacity is 160 tokens. Memory selection
and skill-tail gathering expand into bounded gates, so increasing capacity grows
the graph; this is not an unbounded random-access machine.

## The recurrent architecture

```text
previous state, token memory, logits, pending skill output
    |
    +--> compiled actor readout
    |          |
    +----------+--> compiled clock decision
                       | token, enable, address, owner-local position
                       | private attention mask, skill-input tail
                       v
                 compiled actor transition
                       |
                 gated integer transformer
                       | blocks 1 and 2
                       | compiled skill + fixed result projection
                       | blocks 3 and 4
                       v
                 compiled state commit
                       |
                       +--> next tick's state and logits
```

The Python/NumPy executor still evaluates operators, stores tensors and K/V
caches, and drives recurrence. It reads an **enable port computed by weights**
to invoke or skip the transformer. Disabled operators perform no cache writes.
It does not implement argmax, actor-copy precedence, counters, or stopping
policy. Cache write suppression remains an executor primitive, rather than
running a full decoder speculatively and restoring its cache.

Two drivers exercise exactly the same circuits:

- The normal driver accepts the compiled inactive signal as a stop handshake.
- `fixed_ticks=True` issues a fixed budget of ticks, including ticks after halt.
  These extra invocations leave tokens, actor state, logits, pending state and
  every layer's K/V cache unchanged. They incur circuit-evaluation time but no
  transformer calls.

Weights do not execute themselves. There remains a physical executor and a
feedback mechanism. This experiment does not turn repeated transformer passes
into one ordinary acyclic forward pass. A skill still executes between layers
within each enabled pass, and actors can carry that result into subsequent
passes. The alternative token-delivery mode is retained for parity testing.

## Verification and CPU comparison

The comparison uses the existing `step_06000` integer checkpoint (width 128,
four layers, four heads, vocabulary 85). Each old/new pair has identical inputs,
weights, capacity and diagnostics. Tests compare full token streams, actor
registers, control records including per-step logit hashes, skill and registry
events, final logits, cache positions, every K/V cache element, and final
residuals. Compiled counters must equal the observed owner counts.

The evaluator runs all held-out families in both inline and token delivery,
then first-child result interventions, disabled-skill controls and fixed-clock
idle tests. Existing model failures are preserved and reported. The clock does
not improve the actor's language policy or its out-of-range arithmetic requests.

Native CPU tests compile both exporters, require byte-identical exported files,
and execute the decision weights through a generic sparse ReGLU evaluator
written in Tern. That probe contains no actor or argmax implementation. This
verifies native execution of clock weights; the full paired model evaluation
uses the existing Python/NumPy integer reference decoder.

Warm timings randomize old/new order, exclude construction equally and use the
same auditing. They measure the stop-handshake driver, with equal transformer
work; fixed-budget timings are recorded separately. These are CPU reference
measurements, not production or GPU kernel throughput.

## Measured results

The complete held-out run produced **968/968 bit-exact old/new pairs**:
484 tasks evaluated in each of the two delivery modes. The 424 in-range tasks
remain 424/424 exact executions in each mode; the 60 out-of-range nested tasks
remain 0/60 correct in each mode. Both correct and incorrect trajectories agree
in full architectural state, not merely their final answers.

| Family | Tasks per mode | Correct per mode | Old/new parity, both modes |
|---|---:|---:|---:|
| Leaf | 72 | 72 | 144/144 |
| Delegate | 72 | 72 | 144/144 |
| Nested | 72 | 72 | 144/144 |
| Depth-limit refusal | 72 | 72 | 144/144 |
| Dependent chain | 64 | 64 | 128/128 |
| Siblings | 72 | 72 | 144/144 |
| Out-of-range nested | 60 | 0 | 120/120 |

The 32 first-child interventions in each mode give **64/64 matching pairs**:
the altered published result becomes the second child's operand and determines
the final answer. Disabling the inline skill port preserves parity on all 64
controls and leaves **0/64 correct**, as with the old loop. Eight fixed-clock
runs execute 161 ticks followed by eight additional idle ticks; all preserve
architectural state, with no extra transformer calls after halt. Budget-cut,
invalid-copy, quoted/private-scratch, and full-cache cases are unit-tested too.

The warm comparison used 48 paired free-generation runs per delivery mode:

| Delivery | Previous loop total | Compiled clock total | CPU time increase |
|---|---:|---:|---:|
| Mid-layer inline skill | 15.195 s | 15.631 s | 2.9% |
| Token-mediated skill | 14.921 s | 15.987 s | 7.1% |

The compiled clock adds sparse circuit work each tick. In this CPU reference
run, moving control into weights costs a modest amount of time. Fixed padding
costs more because it still evaluates clock nets after the transformer halts;
those measurements are separate from the table. The machine had other load,
recorded in the report, so these differences are observations from this run,
not a stable performance guarantee.

Validation passed **24 CPU regression tests** with the trained actor checkpoint,
plus all **eight new clock tests** independently with the default random fixture.
Native exporter parity covers 44 files across the two graphs, and the native
weight evaluator matches all named decision outputs on 12 input vectors.

Evidence: [report](results/compiled_clock_cpu/report.json),
[all paired episodes](results/compiled_clock_cpu/episodes.jsonl),
[example clock traces](results/compiled_clock_cpu/traces.json), and
[test log](results/compiled_clock_cpu/tests.log).

## Reproduce

Use the trained checkpoint and dataset from the combined actor/skill experiment.
Set `ACTOR_DATA` and `ACTOR_CHECKPOINT` to their paths; no new training is needed.
From the repository root:

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m tfs.compiled_clock_eval "$ACTOR_CHECKPOINT" \
  --data "$ACTOR_DATA" --out build/compiled_clock/evaluation
TERN_CLOCK_DATA="$ACTOR_DATA" TERN_CLOCK_CHECKPOINT="$ACTOR_CHECKPOINT" \
  TERN_CLOCK_NETS=build/compiled_clock/evaluation/nets \
  python -m pytest -n0 -q -rs tests/test_compiled_clock.py
```

Without checkpoint environment variables, the unit tests construct a random
small checkpoint for structural checks. They do not claim learned accuracy from
that fixture. The [combined toy instructions](tfs_actor_mid_toy.md) describe how to regenerate
the dataset and train the source checkpoint. The archived evaluation records the trained checkpoint hash,
dataset manifest hash, full per-episode outcomes, raw timings and example traces.
