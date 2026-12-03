# A Trained Transformer, Its Agent Runtime and a Compiled Skill as One Clocked ±1 ReGLU Circuit

*Draft, updated 2026-11-19. A working paper on the recurrent ReGLU toy of this repository (PR #395, the squash of #374 → #394), with the exact native export of PR #421 and the native intervention studies of PRs #423 and #425.
**Status: a toy.** One d128 / 4-layer model, one addition skill, serial actors of depth ≤ 2, a 160-token cache. Every
model was trained once (one seed); no result here is a speed or accuracy improvement. Every number is cited to a file
in the repository; see [the prior-art survey](../prior_art_reglu.md) for the related work.*

**Artifact versions.** Unless a result is explicitly identified as a 63-bit rerun, the gate counts,
timings, GPU/browser comparisons, scaling fits and STARK proofs below describe the original 40-bit-rounding
program, pinned by `manifest-round40.json`. The current default uses 63-bit rounding with regenerated archives
and provenance; its inline program has **6,017,537 gates**, 109,296 more (1.85%). The five formerly out-of-domain
interventions now have separate valid CPU reruns (Section 5.5). Historical proof and performance results are
not transferred to the new program hash; no new GPU, browser, timing or STARK result is claimed.

## Abstract

We take a small trained integer transformer language model, the runtime that lets it call itself as isolated
"actors", and an exact addition skill that runs between its layers, and we compile **all of it** into one synchronous
sequential circuit. In the original 40-bit-rounding build, the combinational part is a single program of 5,908,241 scalar gates of one kind,
`v = (Σ ±1·a) · ReLU(Σ ±1·b)`, whose nonzero edge coefficients are all −1 or +1 (integer constants, including the
learned weights, sit in constant cells). The sequential part is a state vector of 42 tensors (195,600 bytes in their
typed form): actor registers, token / owner / position memories, logits, the current residual, a phase counter, and
every layer's K/V cache. One evaluation of the program is one **microtick**; six microticks make one token (choose the
token, four transformer blocks with the skill injected after block 2, finish). The host's only job is to copy the
first part of the output back into the state, narrowing each port to its dtype. Greedy decoding, cache writes,
owner allocation, region isolation, copying a question into a child and its answer back, the depth limit and halting
are all gates.

The circuit preserves the source system exactly. Every lowering step (compiled clock → one recurrent tensor graph →
compiled division / square root / normalization → scalar ReGLU → packed one-bit signs) was checked against the previous
one by comparing every architectural state tensor, on 968 held-out paired runs for the tensor stages and on a sample
of 224 for the scalar stage, and at **every microtick** on full conversations. The packed program runs bit-identically
on a CPU executor, an incremental (event-driven) CPU executor, Apple Metal, and WebAssembly in a browser. The model's
behavior is unchanged by all of this: 424/424 held-out in-range tasks with exact execution traces, and **0/60** on
nested tasks with operands outside the training range (the learned caller writes the wrong child question).

We also export the complete inline circuit, including its actors and mid-forward skill, as ordinary checked C
instructions without a graph interpreter. It matches the packed circuit over 19 trajectories and 4,689 microticks,
including all state and observer scalars, and runs in an isolated process without the archive or repository. This
literal export retains the learned constants; it does not recover high-level symbolic rules. On a shared M4 Pro it
uses 2.04× the CPU time of packed evaluation with comparable peak process memory (272 versus 274 MB).

The exported program also permits interventions on its executed source assignments. Separate and joint removals of
book and context contributions locate their first measured coupling in shared attention quantization. Fixing its
maximum removes that local interaction but retains 89.2-145.2% of the final book-score interaction on six fresh
requests. A separate residual/feed-forward path crossing is additive at block-1 output and non-additive after
block-2 input normalization. Full question traces show a change in delegated task type as well as book selection.
These are local causal measurements in one checkpoint, with rescue controls and numerical-domain exclusions, not
a recovered symbolic policy or a proof that one operation uniquely mediates the decision (Section 5.5).

The price is speed and memory: each lowering step was slower than the one before (2.5–4.4× per step on CPU), the GPU
port is 1.4–1.5× slower than the packed CPU executor, and the incremental executor recovers 2.4× by recomputing only
the ~28 % of gates whose inputs changed. We argue the circuit form is interesting for what it makes *possible*
(snapshot, migration and replay at microtick granularity; per-tick verification; in principle, hardware) and say
which of these are not shown. The components are all known (Section 7); the composition is what we did not find.

## Contents

1. Introduction
2. The machine view
3. The system
4. Exactness
5. Results
6. Limitations
7. Related work
8. Conclusion and reproduction

---

## 1. Introduction

An LLM agent today is three things in three places: a trained network on an accelerator, a decoding loop and K/V
cache manager in an inference server, and an agent runtime (who calls whom, what each call may see, when it returns)
in host code. Tools are a fourth place. The network is a fixed function; everything around it is ordinary software,
with its own state, scheduling and failure modes.

This paper asks a narrow question: **can all four be one fixed circuit?** Not "can a transformer simulate a
computer" (it can: Section 7.2), but can a *trained* model, the loop that runs it, the runtime that lets it delegate to
isolated copies of itself, and a compiled tool be lowered together into one program of identical gates with ±1 edges
and a register file, such that executing the agent is nothing but clocking the circuit? And can that be done *exactly*,
so that the circuit's run equals the original software system's run in every bit of state?

The answer for a toy is yes. The construction and execution stages, followed by exact native export, are:

```text
#374 region toy        compiled ownership mask + actor controller; one flat K/V cache; trained d128/L4
#375 mid-layer skill   compiled addition executed between blocks 2 and 3; trained to read the result
#377 actors + skill    the two combined; trained d128/L4, vocabulary 85      ← the checkpoint used from here on
#378 compiled clock    argmax, token priority, stop, cache addressing as ReGLU weights
#379 recurrent graph   everything as one state-to-state integer tensor graph, six microticks per token
#381 arithmetic        division, isqrt, normalization lowered to ReGLU programs
#382 flat ReGLU        every remaining tensor op lowered: one scalar ReGLU program (5.9 M gates)
#383 packed            uint32 wiring + one-bit signs, 38.7 MB archives, CPU executor
#384 Metal             the packed program on Apple GPUs
#393 incremental       event-driven CPU executor: recompute only gates whose inputs changed
#394 browser           the incremental executor in WebAssembly (the Hugging Face Space)
#421 native export     the complete inline circuit as literal checked C, including actors and the mid-layer skill
```

**Contributions.**

1. A complete lowering of a trained integer transformer *plus* its decoding loop, K/V cache, actor runtime and a
   compiled skill into one synchronous sequential circuit of a single gate type with ±1 edges (Sections 2–3).
2. An exactness discipline: whole-state equality at every microtick between each lowering and its predecessor, and
   across four circuit executors and a native export, with negative controls for isolation (Section 4).
3. Measurements of the cost: gates, bytes, levels, and time on CPU, incremental CPU, Metal and WebAssembly (Section 5).
4. Exact native program extraction for the full inline toy, including actor control and learned computation,
   with per-tick validation and a three-backend CPU cost comparison (Sections 3.10 and 5.4).
5. Source-level interventions on that native program, with separate/joint removals, matched rescues and reverse
   reproductions, distinguishing the earliest measured coupling from later nonlinear combination and changes in
   the delegated task (Section 5.5).

**What we do not claim.** No speedup: every lowering step is slower than the tensor version it replaces. No accuracy
gain: the circuit reproduces the trained policy's failures exactly. No hardware: the circuit has not been synthesized,
and as is (int64 multiply gates, 12,414 levels per microtick) it would be a poor hardware design. No proof of compiler
correctness: the circuit execution proofs in Section 2 do not establish translation equivalence for all inputs or
certify the native binary. No scale: d128, four layers, one skill.

---

## 2. The machine view

The framing of this paper is that the artifact is a **clocked digital machine**, in the ordinary sense of
synchronous logic: combinational logic between registers, one clock edge per microtick.

```text
          ┌──────────────────────────────────────────────────────────────┐
          │  combinational program: 5,908,241 gates                      │
 state ──►│  v[o] = (Σ ±1 · v[l_i]) · ReLU(Σ ±1 · v[g_j])                │──► next state (first nf outputs)
 (42      │  constants (incl. learned weights) in constant cells         │──► observers (logits, events)
 tensors) │  12,414 dependency levels                                    │
          └──────────────────────────────────────────────────────────────┘
               ▲                                                       │
               └─────────── host: state = narrow(output[:nf]) ─────────┘
                            (int8 / int32 wrap, bool = x != 0)
```

What is *inside* the combinational program, from Sections 3.2–3.6:

| function | in conventional systems | here |
|---|---|---|
| transformer forward (4 blocks, attention, triadic FFN, norms) | accelerator kernels | gates |
| greedy argmax over 85 logits, first-index ties | sampler in the server | gates (a balanced tournament) |
| K/V cache write at (layer, address) | cache manager | gates (one-hot phase/slot selectors over the full bounded cache) |
| which block runs this microtick, RoPE position | the loop | gates (a phase counter in the state) |
| spawn a child, allocate an owner, copy the question | agent framework | gates (actor controller) |
| region isolation (owner-equal, causal) | separate contexts / processes | gates (mask computed per query) + region-local positions |
| return the child's public answer, decode it afresh in the parent | agent framework | gates |
| depth limit, refusal, halting, faults | host code | gates; halted and faulted states are absorbing |
| the addition tool | host tool call | gates, injected after block 2 |

What is *outside*: the host stores the state vector, writes the prompt's external inputs before the first tick,
invokes the program, and copies the state back. An optional observation shell records events and honors the stop
handshake; it chooses nothing ([tfs_recurrent_actor_toy.md](../tfs_recurrent_actor_toy.md)). Tests also run the raw
feedback loop without that shell; after halt, further ticks leave every state value unchanged (974-microtick fixed runs
in [results/recurrent_actor_cpu/report.json](../results/recurrent_actor_cpu/report.json); 17 extra microticks in the
scalar versions, [results/flat_reglu_cpu/report.json](../results/flat_reglu_cpu/report.json)). The per-port narrowing
is part of the state ABI. The raw-feedback tests of the scalar program compare values before any narrowing and found
them identical ([tfs_flat_reglu_toy.md](../tfs_flat_reglu_toy.md)), i.e. in the tested runs the narrowing changed no
value; it is not a proof that it never does.

**Consequences, stated honestly.**

- **The whole agent is its state.** All architectural state is 195,600 bytes in typed form (1,362,960 bytes as the raw
  int64 feedback vector; [results/flat_reglu_cpu/report.json](../results/flat_reglu_cpu/report.json)). A run can
  therefore be paused, serialized, moved and resumed between any two microticks, including in the middle of a
  transformer forward pass, right after the skill fires. Serialization and restoration mid-forward are tested
  ([tfs_recurrent_actor_toy.md](../tfs_recurrent_actor_toy.md)); migration between machines and backends is implied by
  the cross-executor equality (Section 4) but was not exercised as a feature. The executors' *workspaces* are larger
  (49 MB of activations per step for the packed CPU executor, 136 MB for the incremental one), but they are derived and
  can be recomputed from the state.
- **Replay is exact by construction.** Given the state at tick *t*, ticks *t+1…* are a deterministic function of the
  fixed program; there is no scheduler, thread interleaving or float reduction order to reproduce.
- **Per-tick verification fits the shape.** Every tick is the same circuit applied to (state, constants). A STARK in the
  style of a zkVM (one block of trace rows per tick) or of the repository's [wire_stark](../wire_stark.md) applies.
  **Done for a whole conversation** ([wire_stark.md](../wire_stark.md), "Per-tick proofs"): a segmented STARK over
  Goldilocks proves "program H applied to the state committed by r_t gives the state committed by r_t+1", with static
  bounds that make every field value the exact integer and rule out int64 overflow. All 55 microticks of a real leaf
  conversation are proved and verified as one chain from the public prompt to a final state that has halted and whose
  answer is the public one: 4.71 h of prover time on 6 threads of the shared M4 Pro (283 s per tick when the machine is
  quiet, 6.4 GB peak), 276 MB of proofs (5.0 MB per tick), 11 s to verify. The 313-tick chain task is extrapolated, not
  run (≈ 25 h).
- **In principle synthesizable, but not shown.** The program is a netlist of one gate type. But each gate is a checked
  int64 product of two int64 sums, and a microtick is 12,414 levels deep; a literal synthesis would be enormous and slow
  per clock. No synthesis, area or timing estimate exists. A real hardware path would need narrow datapaths derived from
  the proven bounds and time-multiplexing, neither of which is done.

---

## 3. The system

### 3.1 The model and the tasks

The model in the circuit is the integer hybrid of [the integer training paper](integer_ternary_training.md) at toy
size: width 128, four blocks, four heads, F8 triadic FFN, 2-trit K/V (KVQ4), vocabulary 85, trained by the native
integer trainer (seed 0, 6,000 updates, batch 16, length 40; 965,818 supervised tokens in 699.6 s on an Apple M4 Pro
with two CPU threads; [tfs_actor_mid_toy.md](../tfs_actor_mid_toy.md),
[results/actor_mid_cpu/training.json](../results/actor_mid_cpu/training.json)). Checkpoint SHA-256 `1d8e9ace…74b9d`
([examples/weights/recurrent_reglu/manifest.json](../../examples/weights/recurrent_reglu/manifest-round40.json)). Nothing after
PR #377 changes a weight.

A leaf task is `BOS BOOK a + b =`. The skill computes `a+b` exactly for operands and sums in 0..30. The model must
publish the label of the sum in one of two random codebooks (unknown to the circuit), or for a third book the number
itself so another actor can use it. Families: direct leaves, one child, child + grandchild (nested), depth-limit
refusals, dependent two-child chains (the first child's returned number is the second child's operand), and two
siblings. Training operands are 0..15 with held-out unordered pairs; chain test cases hold out whole `(a,b,c,book)`
requests. The out-of-range set is 60 nested tasks with an operand above 15 (sums still ≤ 30).

### 3.2 Actors in one flat cache (PR #374)

A parent writes `ASK question GO`. At `GO` the compiled controller allocates a fresh owner and forces a **copy of the
question's token IDs** into the child's region; the child re-encodes them through every layer, attending only to its
own owner. Reusing the parent's K/V for the question would leak parent context even if the parent's tokens were
masked. The child's public answer (between `PUBLISH` and `RET`) is copied back as token IDs and decoded afresh in the
parent, bracketed by forced `RESULT … DONE`; reusing the child's K/V would leak its scratch. Both leaky variants are
kept as negative controls, and both are detected ([tfs_region_toy.md](../tfs_region_toy.md)).

```text
parent: … ASK q GO ─────────────────────────────→ RESULT answer DONE …
                  │ fresh child K/V                  ↑ fresh parent K/V
                  ↓                                  │
child:          copied q → scratch → [skill] → PUBLISH answer RET
```

The mask is `(query_owner == key_owner) AND (key_position <= query_position)`, applied at every layer, with RoPE on
region-local positions so that a private prefix's *length* does not leak either. Quoted or copied control tokens
cannot dispatch calls or forge registry entries. Depth is bounded at two levels below the root.

### 3.3 The skill between blocks (PRs #375, #377)

The skill circuit (`examples/wire/mid_add_net.tern`) parses the last visible tokens, checks bounds, adds, and emits 31
one-hot result wires; a frozen 31×128 signed matrix (Q16) adds the result's encoding to the residual after block 2. The
backbone is trained to read it (training uses precomputed input-only shifts through the native hook; inference runs
the live circuit; every residual and logit is bit-identical between the two;
[tfs_mid_skill_toy.md](../tfs_mid_skill_toy.md)). In the actor version the skill fires inside the forward pass of the
child's learned `PUBLISH` token, so blocks 3–4 predict the answer directly. A token-mediated baseline instead forces
one numeric result token after `EQ`. Permission gates silence the skill everywhere else: parent request text, quoted
text, an already-open or copied publication.

### 3.4 The compiled clock (PR #378)

The remaining loop policy became ReGLU weights (`examples/wire/clock_net.tern`): greedy argmax over 85 int32 logits
(first-index ties, signed extremes), priority between prompt tokens, actor copies and model tokens, the active / stop /
fault signals, token / owner / position memory writes, the next address, per-owner counters, the actor-private mask,
and the seven-token skill input tail. Graph: 20,323 wires, 19,091 operations, 58 levels, 62,823 nonzero trits; a
separate 4-operation commit gate holds state when inactive ([tfs_compiled_clock_toy.md](../tfs_compiled_clock_toy.md)).

### 3.5 One recurrent graph, six microticks (PR #379)

Clock, actor controller, skill, transformer arithmetic, phase control and cache updates became one serialized
state-to-state integer tensor graph with no decoder object, no callbacks and no conditional execution: every node runs
every microtick, and compiled gates decide which candidates become state.

| phase | state update |
|---|---|
| 0 | choose token; write token memory; latch actor transition, private mask, skill input; load embedding |
| 1 | block 1; write only block 1's addressed K/V row |
| 2 | block 2; write its K/V row; inject the compiled skill result |
| 3 | block 3 on the skill-modified residual |
| 4 | block 4 |
| 5 | logits; commit actor registers, token count, final residual, pending result |

The inline graph had 606 tensor nodes and 42 recurrent tensors totaling 195,600 bytes
([results/recurrent_actor_cpu/report.json](../results/recurrent_actor_cpu/report.json)). PR #381 then replaced its
division, integer square root, normalization, quantization, attention-probability and exponential range-reduction
opcodes by exported ReGLU programs with ±1 coefficients (signed floor division: 1,183 operations, 3,153 trits; isqrt:
889 operations, 2,381 trits), reproducing the reference's rounding and saturation exactly; 878 nodes
([tfs_recurrent_arithmetic_toy.md](../tfs_recurrent_arithmetic_toy.md)). Primitive tests: all 65,536 8-bit
numerator/denominator pairs, signed 63-bit boundaries, 12,000 random full-width pairs; all radicands 0..65,535 plus
boundaries; 379 normalization rows.

### 3.6 Lowering to scalar ReGLU (PR #382)

Every remaining tensor operation was resolved at compile time into one scalar program
([tfs_flat_reglu_toy.md](../tfs_flat_reglu_toy.md)): reshapes and static gathers become wiring; sums and matrix
products become sparse affine forms (the learned matrices participate as constant cells); products of two changing
values, max / sign / abs / clip, dynamic selection and cache writes, rounded shifts and narrowing casts become gates.
There is one executable operation type. All gate arithmetic is checked int64; overflow raises an error rather than
wrapping. The loader checks ternary coefficients and causal single-assignment wiring.

| inline program | value | source |
|---|---:|---|
| scalar gates | 5,908,241 | [historical manifest](../../examples/weights/recurrent_reglu/manifest-round40.json) |
| nonzero ±1 edge coefficients | 15,593,046 | same |
| activation wires | 6,091,150 | [tfs_flat_reglu_toy.md](../tfs_flat_reglu_toy.md) |
| dependency levels per microtick | 12,414 | [tfs_packed_reglu_gpu_toy.md](../tfs_packed_reglu_gpu_toy.md) |
| typed recurrent state | 195,600 B | [results/flat_reglu_cpu/report.json](../results/flat_reglu_cpu/report.json) |
| raw int64 feedback state | 1,362,960 B | same |

The token-mode program has 5,906,754 gates and the disabled-skill control 5,907,508 (manifest).

### 3.7 Packing (PR #383)

`packed-recurrent-reglu-v1`: uint32 wire addresses and offsets, one sign bit per nonzero edge, sparse constant cells
(int64), sparse initial state, JSON port layout. All three archives round-trip exactly to the original arrays; the
manifest pins archive and decoded-program hashes.

| inline storage | bytes | source |
|---|---:|---|
| original program arrays | 442,752,712 | [historical manifest](../../examples/weights/recurrent_reglu/manifest-round40.json) |
| resident packed arrays | 136,745,556 | same |
| ZIP archive | 38,679,082 | same |
| activation workspace per step | 48,729,200 | same |

The packed CPU kernel reads connections and sign bits directly and never rebuilds the int64 program.

### 3.8 The incremental executor (PR #393)

Most gates compute the same value as one microtick earlier. On a full chain conversation (313 microticks) 28–30 % of
gates have a changed input (median 35.9 %, max 42.1 %) ([tfs_packed_reglu_fast.md](../tfs_packed_reglu_fast.md)). The
executor keeps all wires between calls, writes changed inputs, marks their readers in a bitmap, and scans forward in
topological order; a recomputed gate marks its readers only if its value changed. Because a gate is re-evaluated
exactly when an input changed, the outputs, the overflow semantics and the first failing gate equal the full
evaluator's. This is event-driven logic simulation (Section 7.4). The executor adds 136 MB of per-wire state (wires,
reader lists, offsets, bitmap). The measured fraction of gates evaluated was 28.4 % (inline) and 28.5 % (token)
([results/packed_reglu_fast/report.json](../results/packed_reglu_fast/report.json)).

### 3.9 Metal and WebAssembly (PRs #384, #394)

**Metal.** Each microtick clears the activation bank, scatters constants then inputs, executes gates level by level,
and gathers outputs. Wide levels dispatch across threadgroups; runs of narrow levels (≤ 512 gates) execute in one
threadgroup with barriers. Checked int64 arithmetic is implemented through unsigned bit patterns and a 128-bit product
from 32-bit limbs; no float; no CPU fallback. One command buffer per microtick: 313 submissions per conversation
([tfs_packed_reglu_gpu_toy.md](../tfs_packed_reglu_gpu_toy.md)).

**WebAssembly.** `space/reglu/host.c` includes the incremental executor unchanged and adds the state feedback with
per-port narrowing; a page reads the `.npz` archives in the browser, checks their SHA-256, and runs the circuit in a Web
Worker (the Hugging Face Space `loveofdoing/ternary-reglu`; [hf_space.md](../hf_space.md)). The wasm module is 12 KB.

### 3.10 Exact native program extraction (PR #421)

The packed circuit can be exported in the other direction, from a weighted graph to an ordinary program.
`tfs.reglu_export` emits all 5,908,241 gates of the inline toy as fixed C call sites or explicit arithmetic.
Wire addresses are literal arguments, and small affine forms share fixed-arity functions with fixed signs;
larger forms are emitted directly. Constants, input scatter, output gather and initial state also become
assignments. The generated program needs neither graph tables nor a graph interpreter at inference time
([tfs_reglu_export.md](../tfs_reglu_export.md)).

The primitive is arithmetic with a conditional gate: for affine values $l$ and $g$, the output is $lg$ if $g>0$
and zero otherwise. A positive $g$ is an integer multiplier, not just a Boolean choice. The exporter retains ordered
checked int64 negation and accumulation, evaluates the left form before the gate form, then checks the product.
In particular, a zero gate does not suppress a left-form overflow. Each tick starts with a fresh wire bank;
feedback uses the same bool/int8/int32/int64 port casts as the packed executor.

Because the whole transition function is exported, the native program includes owner allocation, parent/child
call and return, question and answer copying, private actor state, attention isolation, the depth bound, faults
and halting, as well as the learned transformer, compiled phase clock and skill between blocks. The host supplies
inputs, invokes ticks and feeds state back. This preserves the bounded, depth-two serial actors; it does not add
parallel actors or external I/O.

Equal initial wire banks and equal ordered gate arithmetic give a gate-by-gate equivalence argument, including
the same first numerical error or successful output, and equal feedback extends it to recurrent ticks. This is
not a machine-checked proof of either the exporter or Clang. Nor is it semantic rule discovery: learned values
remain encoded as program constants, and no human-readable policy is recovered. The new observation is executable
representation equivalence for the combined learned-and-compiled system, with measured costs in Section 5.4.

---

## 4. Exactness

**Criterion.** Two runs are equal when their token / control / logit records, skill events, and every final state
tensor (with dtype) are equal; for the "every microtick" checks, every state and observer scalar is compared after
every microtick, before dtype narrowing. Every stage below was compared against its predecessor, not only against task
answers, so incorrect trajectories (the 0/60 failures) must match too.

| comparison | what was compared | count | source |
|---|---|---:|---|
| region runner vs independent recursive decoders | complete token streams | 38/38 | [results/region_toy_cpu/evaluation.json](../results/region_toy_cpu/evaluation.json) |
| region isolation | forbidden nonzero attention probabilities | 0 in 5,220 + 292 layer checks | same |
| skill training forward vs live inference | every block residual and logit | bit-identical (random and trained weights) | [tfs_mid_skill_toy.md](../tfs_mid_skill_toy.md) |
| compiled clock vs Python loop | all held-out tasks × 2 modes, full state | 968/968 | [results/compiled_clock_cpu/report.json](../results/compiled_clock_cpu/report.json) |
| recurrent graph vs compiled clock | same | 968/968 | [results/recurrent_actor_cpu/report.json](../results/recurrent_actor_cpu/report.json) |
| compiled arithmetic vs recurrent graph | same; all 42 tensors at every microtick on one dependent conversation per mode | 968/968 | [results/recurrent_arithmetic_cpu/report.json](../results/recurrent_arithmetic_cpu/report.json) |
| scalar ReGLU vs arithmetic graph | 16 evenly spaced cases per family × 7 × 2 modes; every microtick on a dependent conversation per mode | **224/224 of 968** | [results/flat_reglu_cpu/report.json](../results/flat_reglu_cpu/report.json) |
| packed archive vs scalar program | decoded arrays | exact round trip (3 archives) | [historical manifest](../../examples/weights/recurrent_reglu/manifest-round40.json) |
| packed CPU vs unpacked CPU | first + last case of each family × 2 modes × 2 orders | 56/56 | [results/packed_reglu_cpu/report.json](../results/packed_reglu_cpu/report.json) |
| Metal vs packed CPU | last case per family × 2 modes × 2 orders | 28/28 | [results/packed_reglu_gpu/report.json](../results/packed_reglu_gpu/report.json) |
| incremental vs packed CPU | same cases (x86-64 Linux) | 28/28 | [results/packed_reglu_fast/report.json](../results/packed_reglu_fast/report.json) |
| wasm (node) vs packed vs incremental | the 14 held-out case/mode pairs above plus the README counterfactual (16 conversations); records, final state and per-microtick phase trace | 16/16 | [hf_space.md](../hf_space.md) |
| headless Chrome page | microtick counts and answers on the 14 cases | equal | same |
| direct C vs packed CPU | every raw state and observer scalar, before narrowing; 14 task cases plus 5 control trajectories | 19/19; 4,689 ticks | [reglu_export_cpu/validation.json](../results/reglu_export_cpu/validation.json) |
| direct C vs packed vs incremental CPU | first + last case of each family, inline only, two reversed executor orders; records and final state | 28/28 groups | [reglu_export_cpu/pairs.jsonl](../results/reglu_export_cpu/pairs.jsonl) |

**Negative and causal controls.** Leaky K/V reuse in either direction changes logits (detected). Changing a parent's
secret and its length leaves every child logit and K/V cell equal, and vice versa. Adding +1 to the first child's skill
result changes the second child's operand and the final answer in 32/32 cases per mode, at every stage (64/64 in the
clock, recurrent and arithmetic reports; 32/32 in the flat sample). Zeroing the skill port leaves the model at 0/64
(actor-mid), 0/32 (recurrent), 0/16 (arithmetic) and 0/8 (flat sample) correct, with old/new parity. Stub tests replace
the decoder, old clock, actor and skill callbacks, host argmax, tensor-dispatch entries, NumPy matrix functions, and
(for Metal) CPU gate execution by failing functions and still run
([tfs_recurrent_actor_toy.md](../tfs_recurrent_actor_toy.md), [tfs_flat_reglu_toy.md](../tfs_flat_reglu_toy.md),
[tfs_packed_reglu_gpu_toy.md](../tfs_packed_reglu_gpu_toy.md)).

**Scope of the guarantee.** The tensor stages are compared on the full held-out corpus (968 pairs); the scalar lowering
on a 224-pair sample; the executors on 16–56 runs. The equality chain is transitive *per tested run*, not for all
inputs. The arithmetic circuits are exhaustively tested on 8-bit and 16-bit domains and sampled beyond. Isolation is
tested, with an unequal-owner gate lemma in the mask source, not proved end to end.

---

## 5. Results

### 5.1 Task accuracy

Accuracy is a property of the trained policy, and every lowering preserves it exactly. Free generation, greedy, exact
execution trace required (child questions, publications, number of calls, halting).

| held-out family | inline skill | token-mediated |
|---|---:|---:|
| direct leaves | 72/72 | 72/72 |
| one child | 72/72 | 72/72 |
| nested child + grandchild | 72/72 | 72/72 |
| depth-limit refusals | 72/72 | 72/72 |
| dependent two-child chains | 64/64 | 64/64 |
| two siblings | 72/72 | 72/72 |
| **total, training operand range** | **424/424** | **424/424** |
| **nested, operands outside the training range** | **0/60** | **0/60** |

Source: [results/actor_mid_cpu/report.json](../results/actor_mid_cpu/report.json); unchanged in every later report.

**The 0/60 failure.** It starts before any arithmetic. For `nested(0 + 16, book A)` the root writes a child question
with 4 instead of 16; the circuit then correctly computes 0+4. In all 60 cases neither mode sends the intended operands
to the leaf ([results/actor_mid_cpu/ood_counterexample.json](../results/actor_mid_cpu/ood_counterexample.json)). A
post-evaluation diagnostic without delegation gives 35/60 inline and 60/60 token-mediated, so the inline readout also
generalizes worse ([results/actor_mid_cpu/ood_leaf_diagnostic_summary.json](../results/actor_mid_cpu/ood_leaf_diagnostic_summary.json)).
An exact skill does not repair a learned caller. This was also a development experiment: two earlier training layouts
failed (0/72 and 17/72 inline leaves) and informed the final one, so the held-out split is not a blind benchmark
([tfs_actor_mid_toy.md](../tfs_actor_mid_toy.md)).

The precursors, with their own checkpoints: the region toy got 20/20 one-hop, 6/6 two-hop, 5/6 three-hop and 6/6
depth refusals, identical under the recursive baseline ([tfs_region_toy.md](../tfs_region_toy.md)); the mid-layer skill
toy got 72/72 held-out and 480/480 out-of-range-operand tasks through either delivery, 4/72 with the skill disabled,
and followed a deliberately wrong result in 72/72 + 480/480 cases ([results/mid_skill_cpu/report.json](../results/mid_skill_cpu/report.json)).

### 5.2 The cost of each lowering

Each row is a separate paired, warm, order-randomized benchmark against the previous stage on an Apple M4 Pro
(`macOS-26.1-arm64` in each report; a shared workstation with other load), except the incremental row (x86-64 Linux
cloud container, 4 CPUs, load ≈ 1.3).

| stage vs previous | runs/mode | inline | token | source |
|---|---:|---:|---:|---|
| compiled clock vs Python loop | 48 | 1.029× (15.195 → 15.631 s) | 1.071× | [compiled_clock_cpu/report.json](../results/compiled_clock_cpu/report.json) |
| recurrent graph vs compiled clock | 24 | 4.37× (8.234 → 35.957 s) | 4.07× | [recurrent_actor_cpu/report.json](../results/recurrent_actor_cpu/report.json) |
| compiled arithmetic vs recurrent graph | 24 | 2.51× (24.159 → 60.710 s) | 2.19× | [recurrent_arithmetic_cpu/report.json](../results/recurrent_arithmetic_cpu/report.json) |
| scalar ReGLU vs arithmetic graph | 8 | 3.09× (19.929 → 61.621 s) | 3.66× | [flat_reglu_cpu/report.json](../results/flat_reglu_cpu/report.json) |
| packed vs unpacked scalar | 28 | 0.67× (264.475 → 177.098 s) | 0.61× | [packed_reglu_cpu/report.json](../results/packed_reglu_cpu/report.json) |
| Metal vs packed CPU | 14 | 1.46× (93.514 → 136.252 s) | 1.38× | [packed_reglu_gpu/report.json](../results/packed_reglu_gpu/report.json) |
| incremental vs packed CPU (x86) | 14 | 0.42× (185.9 → 78.5 s) | 0.42× | [packed_reglu_fast/report.json](../results/packed_reglu_fast/report.json) |
| 4 threads × incremental vs packed (x86) | 14 | 0.145× (185.9 → 26.9 s) | 0.142× | same |

Multiplying the inline ratios from the clock onward gives about 4.37 × 2.51 × 3.09 / 1.49 ≈ **23× slower than the
compiled clock** for the packed circuit, and ≈ 10× after the incremental executor's 2.37×. This product chains
benchmarks on different case samples, and the last factor on a different machine; read it as an order of magnitude,
not a measurement.

Per conversation (the GPU benchmark's cases, 14 per mode, run to the capacity limit), the packed CPU executor averaged
6.7 s inline on the M4 Pro and Metal 9.7 s ([packed_reglu_gpu/report.json](../results/packed_reglu_gpu/report.json));
on the x86 container packed was 13.3 s and incremental 5.6 s ([packed_reglu_fast/report.json](../results/packed_reglu_fast/report.json)).
The GPU is slower because a microtick is 12,414 dependent levels with a barrier between them, and the scalar gate
program offers little width per level.

**In the browser** (M4 Pro, shared; [hf_space.md](../hf_space.md), measured for the Space and not archived under
`docs/results/`):

| case | node 26 (wasm) | Chrome page (wasm) | native incremental |
|---|---:|---:|---:|
| leaf (55–61 microticks) | 1.2–1.4 s | 1.2–1.3 s | 0.7 s |
| nested / chain (313–325 microticks) | 6.8–7.4 s | 7.0–7.4 s | 3.9 s |
| deep (385 microticks) | 8.6 s | 8.6 s | 4.9 s |

About 22 ms per microtick, single-threaded; loading decodes a 38.7 MB archive into about 273 MB of wasm memory in 0.5 s.

### 5.3 Memory

| configuration | peak RSS | source |
|---|---:|---|
| unpacked scalar, inline, 2 conversations | 618,987,520 B | [packed_reglu_cpu/report.json](../results/packed_reglu_cpu/report.json) |
| packed CPU, inline | 269,533,184 B | same |
| packed CPU, inline (GPU benchmark's probe) | 263,782,400 B | [packed_reglu_gpu/memory-cpu.json](../results/packed_reglu_gpu/memory-cpu.json) |
| Metal, inline | 451,936,256 B (211,887,964 B in Metal buffers) | [packed_reglu_gpu/memory-gpu.json](../results/packed_reglu_gpu/memory-gpu.json) |

For contrast, the architectural state that defines the run is 195,600 bytes.

### 5.4 Native export: exact behavior, higher CPU cost

The export was tested on the first and last held-out case in each of the seven families (14 of 484 inline cases),
plus five trajectories covering an ordinary and changed skill result, a rejected result, and budgets of zero and
17 tokens. Each control trajectory also checks seven frozen stopped-state ticks. All **805,345,128 raw scalar
comparisons over 4,689 ticks** matched. A complete 313-tick changed-result conversation additionally matched in
an isolated process with site packages disabled, no repository imports and no weight archive. Eight exporter tests
passed, including overflow ordering, state narrowing and generated-function partitioning
([validation](../results/reglu_export_cpu/validation.json), [tests](../results/reglu_export_cpu/unit-tests.json)).

The timed experiment runs the 14 cases twice on all three backends: 28 matched groups, 84 complete conversations.
Case order is randomized and each case's executor order is reversed on repetition. Warm inference uses the same
observation shell; loading, compilation and equality checks are excluded. Each group matches token/control/logit
records, skill events, attention isolation and every final state tensor. All backends retain 12/14 correct distinct
cases and the same two out-of-range failures. The experiment uses one thread per executor on a shared 14-core
M4 Pro with 24 GiB RAM; process CPU time is recorded separately from wall time. Peak RSS comes from three fresh
processes, each loading one backend and completing two conversations
([report](../results/reglu_export_cpu/report.json), [all timed groups](../results/reglu_export_cpu/pairs.jsonl)).

| backend, 28 conversations each | process CPU time | wall time | peak process RSS, decimal MB |
|---|---:|---:|---:|
| packed full evaluation | 170.39 s | 187.53 s | 274.48 |
| direct exported C | 347.31 s | 361.29 s | 272.01 |
| incremental packed evaluation | 141.88 s | 153.55 s | 372.42 |

Direct C uses **2.04×** the CPU time of packed full evaluation and **2.45×** that of incremental evaluation;
the wall-time ratios are 1.93× and 2.35×. Its peak RSS is comparable to packed full evaluation. Removing the graph
interpreter has not produced a speedup or an established RAM advantage. These measurements are distinct from the
earlier x86 incremental benchmark: background load changed substantially, and neither table establishes a universal
speed ratio. An initial external-drive attempt stopped with an instruction-fetch `SIGBUS` matching the packed
baseline's code page; the underlying OS/storage cause is unresolved. The completed run used checksum-identical
sources, dependencies and native libraries staged on internal storage. The interrupted evidence is kept separately
([staging](../results/reglu_export_cpu/internal-staging.json), [crash summary](../results/reglu_export_cpu/aborted-external-drive-run/crash-summary.json)).

The emitted C source is 347,999,165 bytes and its native library 173,166,832 bytes, compared with 136,745,556 bytes
of resident packed arrays and the 38,679,082-byte archive. Both full evaluators use the same 48,729,200-byte wire
workspace. The recorded final build took 1,519.41 s with 374 unchanged object files reused from partial attempts;
this is not a clean-build timing. Source hashes, compiler flags and build history are archived with the report.
The exported build uses Clang `-O1` without function inlining; both existing packed backends use their production
`-O3` configuration. The experiment measures these implementations, not an optimal native compilation strategy.

### 5.5 Native source interventions: from first coupling to the delegated question

**Evidence.** [PR #425](https://github.com/khalildh/ternary/pull/425),
[methods](../native_interaction_rescue.md), [report](../results/native_interaction_rescue/report.md),
[summary](../results/native_interaction_rescue/summary.json),
[initial protocol](../results/native_interaction_rescue/protocol.json), and
[frozen confirmation predictions](../results/native_interaction_rescue/confirmation_plan.json).
All numbers below come from that committed evidence. No new training was performed.

**From discovery to intervention.** The earlier [native discovery study](../native_agent_discovery.md) replayed
source branch decisions and identified contributions from block-1 head 0 at the original BOOK token and head 3 at
the current question-start BOS. The follow-up intervenes on **values**, not only branch decisions: it replaces
selected native assignments after their original checked arithmetic completes and before consumers execute.
Provenance maps each assignment to the lowered circuit and source tensor operation. The full d128/L4 toy, compiled
actors and mid-forward addition skill continue on CPU through the exported C program. These are runs of a modified
program; the existing circuit STARK does not certify them.

The selector finds the first root-written BOOK_A/B in an ASK question, excluding prompt tokens and forced copies;
in a chain it is the second child question. Both contributions are removed at the immediately preceding BOS
forward's block-1 microtick. N leaves both intact, B0 zeros the head-0 BOOK contribution, C0 zeros the head-3 BOS
contribution, and BC0 zeros both. For the margin `M = logit(BOOK_B) - logit(BOOK_A)`, define
`I = M_N - M_B0 - M_C0 + M_BC0`; use the same elementwise contrast for intermediates. Earlier tokens, owners and
control prefixes must match before comparing scores. We record probabilities, value vectors and scales, quantizer
codes and scale, projection, residual, FFN intermediates, later normalization, and complete generated conversations.

Four diagnostic requests include the original book twins and both prior exception contexts. Six fresh requests are
**three new task templates paired across books**, separate from discovery but not claimed unseen in model training.
Predictions were frozen before their intervention outcomes. The archive retains all 218 experimental continuations,
including controls and failures; these are not 218 independent tasks.

**The first measured coupling is not the whole decision mechanism.** Before shared attention quantization, the
attended head vectors have exactly zero factorial interaction. Their shared absolute maximum, which sets quantizer
codes and scale across heads, is non-additive. For the diagnostic 11+15 book twins its interaction is -113,008 for A
and -1,381 for B. This is the first *measured operation boundary*, not a minimal individual C branch or a newly
learned semantic feature: shared scaling already follows from the architecture.

The decisive test fixes that maximum to its own natural value in all four conditions. Quantizer codes and scale
then have exactly zero interaction on all six fresh requests; output projection introduces only +/-1-unit rounding
interaction per affected coordinate. The final book-score interaction nevertheless persists:

| Fresh request | Original score I | I with natural maximum fixed | Signed ratio |
|---|---:|---:|---:|
| delegate 9,1,A | -9,900 | -12,173 | 1.230 |
| delegate 9,1,B | -171,063 | -152,637 | 0.892 |
| chain 4,2,A,3 | -47,576 | -49,243 | 1.035 |
| chain 4,2,B,3 | 52,560 | 76,311 | 1.452 |
| siblings 10,14,A,9,1 | -445,211 | -438,741 | 0.985 |
| siblings 10,14,B,9,1 | -551,609 | -571,293 | 1.036 |

All retain the sign and 89.2-145.2% of the original magnitude. A ratio above one means the intervention increased
non-additivity. These are intervention outcomes, **not additive percentages of causal attribution**. The complete
quantized representation remains on the causal path; the earliest shared scalar does not account for most of the
final interaction by itself.

**Complete and partial rescues.** A rescue restores a same-request natural intermediate while the source removal
remains active; reproduction inserts the matched ablated intermediate into an otherwise natural run. Full
quantizer codes-plus-scale rescue/reproduction matches its target final state, records, skill events and every
decision-logit vector in **52/52 controls**; natural-to-natural shams match in **44/44**. The complete quantizer is
a bottleneck for the source changes, so restoring it is a routing/intervention control, not by itself a novel
semantic explanation.

For book B, 11+15, the natural margin is 729,507, the question begins with BOOK_B and the final answer is label27.
Joint removal gives -10,695, NEST and UNKNOWN. Restoring only the shared maximum gives 9,212 but still NEST and
UNKNOWN; codes alone give 554,623 and the correct book/answer; scale alone gives -382,216, BOOK_A and label1.
Codes plus scale restore the exact natural outcome. Restoring only the FFN normalization tuple gives the correct
book/answer with margin 117,920, but not the natural state: the changed residual still bypasses that branch. The
prior chain exception also remains an exception to behavioral repair by normalization-only rescue. No unsuccessful
case was removed from the report.

**A separate downstream-path crossing.** Cross the whole residual and FFN paths using N, normalization reproduction
in N, normalization rescue in BC0, and BC0. These are whole downstream paths, not pure book and context channels.
Their factorial interaction is exactly zero coordinate by coordinate at block-1 output and block-2 input. Inside
block-2 input normalization, the effective codes-times-scale vector becomes non-additive in **128/128 coordinates**
on every fresh request, and the final score interaction is nonzero. The fresh crossed score interactions are
533,060, -443,740, 165,755, -201,464, 267,170 and -691,795, in table order.

This locates a later nonlinear combination after an additive residual join. Codes times scale is a derived
representation with a common fixed-point unit factor, not an additional captured native variable. The measured
normalizer includes normalization and quantization; the experiment does not separate all internal operations.
**No block-2-normalizer rescue was performed**, so this is not a demonstration that it is the sole or necessary
mediator of the final decision.

**The learned effect includes task construction.** The actual questions for the diagnostic book-B case are:

```text
Natural: ASK BOS      BOOK_B 11 + 15 EQ   GO
Joint:   ASK BOS NEST BOOK_B 11 + 15 QEND GO
```

The joint-removal question is a valid nested request of the wrong type. It preserves book and operands later in the
question, creates extra delegation, hits the compiled depth limit and returns UNKNOWN with three actors and no
numerical skill event. The actor runtime follows the changed learned request; the addition skill did not fail.
The book-A twin and fresh delegate-A case also change task type. Other fresh cases emit numeric tokens where a book
header is expected. A book-logit margin alone cannot distinguish these from a book swap; complete questions,
actor records and skill events are required.

**Validation and limits.** All three frozen predictions pass 6/6: zero attended-vector interaction followed by
quantizer/projection interaction; same-sign final interaction retaining at least half its magnitude under the
maximum clamp; and an additive crossed block-1 output followed by non-additive block-2 normalization and final
scores. Every original score interaction exceeds the protocol's 1,000-unit informative threshold. Six paired
requests in one checkpoint do not estimate population-wide mechanism prevalence.

Ten full natural baselines match the plain native library on 2,506 ticks and **430,410,512 raw scalar comparisons**.
All 74 intervention-query checks match native to lowered execution; structured execution also matches in the 72
within-domain checks. Five diagnostic scalar reproductions exceed the compiled `round32` 40-bit input contract;
two were explicitly checked against the structured reference and disagree with it despite native/lowered agreement.
Those original five runs remain archived and excluded from semantic claims: no native exception was raised,
which is distinct from satisfying the mathematical lowering bounds. A subsequent 63-bit rebuild reruns exactly
these five substitutions within range. All five finish correctly, and the structured graph, ReGLU executor and
generated C agree on all 1,516 checked ticks (260,376,032 raw scalar outputs, including four natural controls).
Natural controls match the original 40-bit trajectories exactly; the five intervention answers stay correct,
but their scores and final-state hashes change. The valid reruns supersede the excluded numerical outcomes,
not the archived records or the frozen confirmation protocol. Even within-bound interventions can be outside
the normal representation distribution. [Full reruns and limits](../round63_interventions.md).

The later probes reproduce the original output hashes and agree across structured, lowered and native execution
on 160 query-block ticks across 40 trajectories (**27,480,320 scalar comparisons**). The supporting suite passes
18 tests. [All outcomes](../results/native_interaction_rescue/runs.json.gz),
[natural baselines](../results/native_interaction_rescue/baselines.json.gz),
[query validation](../results/native_interaction_rescue/query_validation.json) and
[downstream probes](../results/native_interaction_rescue/query_probes.json.gz) are retained. This is evidence of
scoped causal dependence, not unique algorithm recovery, a production-model result, or a proof of native execution.

---

## 6. Limitations

- **Toy scale.** d128, four blocks, vocabulary 85, a 160-token cache, one addition skill on 0..30, depth ≤ 2. The
  memory selection and skill-tail gathering are bounded muxes, so the gate count grows with capacity; we have not
  measured how it scales with width, depth or cache size. This is not a random-access machine.
- **One skill, invoked by protocol.** The skill reads visible token IDs and fires on a fixed marker; it is not invoked
  from an arbitrary hidden state, and there is no skill selection.
- **Serial actors.** Actors interleave in one cache, one token at a time. No parallel actors, no K/V reclamation, no I/O.
- **Literal extraction, not learned-rule recovery.** The C export includes the actors and learned transformer, but
  retains learned values as constants. It establishes tested executable equivalence, not a high-level symbolic policy,
  a production-model conversion, or a proof of exporter/native-compiler correctness. The existing circuit STARK does
  not certify execution of the native binary.
- **Slower than tensors.** Every lowering step is slower than its predecessor (Section 5.2); the circuit is roughly an
  order of magnitude slower than the compiled clock with tensor kernels even with the incremental executor. Metal is
  slower than the CPU. The tensor version remains the practical way to run this model.
- **More memory than the state suggests.** 38.7 MB on disk, ~137 MB packed in memory, 49 MB workspace (136 MB more for
  the incremental executor), ~450 MB on Metal.
- **Sampling, not exhaustive equivalence.** The scalar lowering was checked on 224 of 968 held-out pairs; executors on
  16–56 runs; every-microtick checks on a handful of full conversations. Equality is shown per tested run; there is no
  translation-validation proof that the lowering preserves semantics for all inputs, and isolation is tested, not proved.
- **The learned policy's failures remain.** 0/60 out of range; 35/60 for inline direct leaves in that range. Exact
  circuits do not fix a learned caller.
- **Single runs.** One training seed; one development run whose held-out split informed the design; each timing table
  is one benchmark on a shared machine. The original incremental speedup is from x86; Section 5.4 reports a separate
  M4 Pro comparison under changing background load.
- **Hardware and migration are not shown; proofs for one conversation.** Section 2's consequences are properties of the
  form. Per-tick STARK proofs were run for one whole leaf conversation (55 ticks, verified as a chain from the public
  prompt to the halted final state and its answer; tampered answers, states, wires, prompts, tick orders and proof bytes
  rejected), not for the longer tasks (313 ticks: ≈ 25 h, extrapolated). The proofs are per tick (5 MB each, no
  aggregation), not zero-knowledge, not audited; their range widths are calibrated on the proved runs; the halt check
  shows the final state has halted, not that no earlier one had.
- **Interpretability: exact, but only as deep as the tools.** Every gate is labeled with its source tensor op (100 %
  of 5,908,241, recovered by rebuilding the lowering with recorders; the rebuilt programs hash to the manifest), and
  patches and replays from any microtick are exact ([reglu_lens.md](../reglu_lens.md)). On one clean/corrupted pair
  they localize the 0/60 failure to block 2's cached value vector at the operand position: all four heads attend to
  the operand exactly (weight 32768/32768), and transplanting that one cache entry from any in-range operand 0–15 makes
  the root write that operand (16/16). No in-range source restores 16. Gate-level attribution is an exact integer
  identity, but through rounding and division circuits it ends in constant cells, so it explains accumulators, not
  rounded outputs. One pair, one seed.
- **Native interventions have a limited domain.** Section 5.5 uses one checkpoint and three fresh templates paired
  across books. Five original 40-bit scalar reproductions exceed a lowering bound; their separate 63-bit reruns
  now agree across all three forms, while the original invalid records remain excluded. Full
  bottleneck rescues validate the intervention; they do not identify a unique learned algorithm. Later normalization
  shows a nonlinear combination but was not tested for necessity with a direct rescue.
- **Ternary edges ≠ ternary model.** Edge coefficients are ±1, but constant cells hold int64 values, including the
  learned weights; activations are int64.

---

## 7. Related work

Full survey with verification status: [docs/prior_art_reglu.md](../prior_art_reglu.md). **[V]**: page or paper opened;
**[S]**: search snippet only.

### 7.1 Networks as circuits

FINN (Umuroglu et al., FPGA 2017) **[V]**, LogicNets (Umuroglu et al., 2020) **[V]** and NullaNet (Nazemi et al., 2018)
**[V]** realize quantized networks as LUT or Boolean netlists; hls4ml (Duarte et al., JINST 2018) **[V]** synthesizes
them to FPGAs. Differentiable logic gate networks (Petersen et al., NeurIPS 2022) **[V]** train gate networks directly,
and recurrent DLGNs (Bührer et al., 2025) **[V]** apply them to translation. zkCNN (Liu et al., CCS 2021) **[V]**,
zkLLM (Sun et al., CCS 2024) **[V]** and EZKL **[V]** express networks as arithmetic circuits for zero-knowledge
proofs; TFHE programmable bootstrapping (Chillotti et al., 2021) **[V]** and Concrete ML **[V]** run quantized networks
under FHE. These are larger and more practical than ours. They lower one forward pass; the loop and any runtime stay
outside.

### 7.2 Programs in weights

RASP (Weiss et al., ICML 2021) **[V]**, Tracr (Lindner et al., NeurIPS 2023) **[V]** and ALTA (Shaw et al., TMLR 2025)
**[V]** compile programs into transformers; Learning Transformer Programs (Friedman et al., NeurIPS 2023) **[V]** goes
the other way. Looped Transformers as Programmable Computers (Giannou et al., 2023) **[V]** and Percepta's WebAssembly
interpreter in a transformer (Tzamos et al., 2026) **[V-mirror]** put a computer inside a transformer's loop; ours
puts a trained transformer and its loop inside a circuit. handwired **[V]** (JavaScript to matmul + ReLU) inspired the
repository's [wire](../wire.md). For exact computation inside an LM's forward pass, IGC (Dietz & Klakow, 2025) **[V]**
inserts a fixed calculator after layer 1 of a frozen LLM, with learned input and output mappings, and Neural
Comprehension (Weng et al., ICLR 2024) **[V]** gates Tracr-compiled modules at the output; our mid-layer skill is a
small instance of IGC's idea with the parsing compiled as well.

### 7.3 Agents and isolation

THREAD (Schroeder et al., 2024) **[V]**, APR (Pan et al., COLM 2025) **[V]** and Recursive Language Models (Zhang et
al., 2025) **[V]** let an LM spawn calls to itself. APR's children see only the tokens the parent passes and return
only a message: the protocol of our actors, run by SGLang batching rather than in weights. Hogwild! Inference
(Rodionov et al., NeurIPS 2025) **[V]** shares a cache between workers instead. Block-Attention (Ma et al., ICLR 2025)
**[V]** and Parallel Context Windows (Ratner et al., ACL 2023) **[V]** use block masks with re-encoded positions, the
mechanism of our region mask. CaMeL (Debenedetti et al., 2025) **[V]** isolates untrusted data by a system design around
the model. We found no runtime compiled into a model's weights.

### 7.4 Sequential machines, event-driven simulation, verification

Synchronous nets as computers go back to McCulloch–Pitts and Siegelmann & Sontag (JCSS 1995) **[S]**; Omlin & Giles
(JACM 1996) **[S]** construct finite automata in recurrent nets. Our controller is such an automaton, and the whole
circuit is a synchronous machine. The incremental executor is event-driven ("selective trace") logic simulation,
Ulrich (CACM 1969) **[S]**, in contrast to levelized compiled-code simulation (e.g. Barzilai et al., 1987) **[S]**;
Chandy–Misra–Bryant **[S]** is the classic for distributing it. In neural networks, Delta Networks (Neil et al., 2016)
**[V]** and DeltaCNN (Parger et al., CVPR 2022) **[V]** propagate changes approximately, ours exactly. Deterministic
hardware (Groq TSP, ISCA 2020 **[S]**) and batch-invariant kernels (He, Thinking Machines, 2025 **[V]**) give
reproducibility with control outside the model. Per-step proofs of machine traces are standard in zkVMs (Cairo,
Goldberg et al., 2021 **[V]**); llm-provable-computer **[V]** proves the VM relation of a transformer-shaped runtime and
not its activations.

### 7.5 Novelty, stated conservatively

Every component is known. The thing we did not find is the composition: a trained LM, its decoding loop, cache
management, a multi-actor runtime and a compiled skill as **one fixed combinational program plus registers**, run by
a host that invokes ticks and copies state, and checked bit-exactly per microtick across circuit executors and a native export. That is an integration
result at toy scale, appropriate for a technical report or a workshop / demo track, not a main-conference contribution
without a payoff the form uniquely enables (a per-tick proof of a whole real run, a synthesis study, or a scaled model; the first is now done for one 55-tick conversation, Section 2).

---

## 8. Conclusion and reproduction

A small trained transformer and everything that turns it into an agent can be one clocked circuit of identical ±1
ReGLU gates, and it can be made to agree with the ordinary software system in every bit of state at every microtick,
on CPUs, a GPU and a browser. It is slower than the software it replaces, and it reproduces that software's mistakes
exactly. What the form buys is a machine whose entire state is 195,600 bytes and whose every step is the same fixed
function, which is the shape that per-step proofs, exact replay and hardware need. Per-step proofs are now shown for one whole real conversation (Section 2); replay across machines and hardware remain to be shown.

The complete transition function also exports to ordinary checked C, with the actor machinery and mid-forward skill
preserved. This demonstrates an executable representation change for the combined system. The literal export is
slower than the packed evaluators and exposes no recovered high-level policy; optimizing or abstracting that program
is a separate problem. Source-level interventions do, however, separate the first measured coupling from later
nonlinear combination and reveal changes in the task the caller constructs. Complete-question traces and matched
rescue controls are essential: a changed book margin can accompany a different delegation type, and exact execution
of a patched program does not guarantee the patch respects the lowering's numerical domain.

**Reproduce.** The archives live on Hugging Face (`loveofdoing/ternary-recurrent-reglu`) and are fetched and checked
against the current 63-bit `manifest.json` by the commands below. Use `python -m tfs.reglu_weights --legacy40`
to fetch the original pinned programs into `build/reglu_round40`; use those paths to reproduce the historical
timings and proofs. `--provenance` fetches the regenerated sidecars for the current default. The 63-bit CPU
reruns and numerical limits are documented in [the widening report](../round63_interventions.md).

```sh
uv run python -m tfs.reglu_weights                                         # fetch + SHA-256 check
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2
python -m tfs.packed_reglu run examples/weights/recurrent_reglu/inline.npz             # answer token 72 (result 9)
python -m tfs.packed_reglu run examples/weights/recurrent_reglu/inline.npz --delta 1   # token 59 (result 10)
python -m pytest -n0 -q -rs tests/test_packed_reglu.py
python -m tfs.packed_reglu_fast_eval --out build/packed_reglu_fast --repeats 2 --threads 4
unset TERN_NO_GPU; python -m tfs.packed_reglu_gpu_eval --out build/packed_gpu_comparison  # Apple Metal
uv run python space/reglu/check_exact.py                                   # wasm vs native executors
```

Exact native export and the full CPU comparison (use a fresh export destination):

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m tfs.reglu_export examples/weights/recurrent_reglu/inline.npz build/exact-inline
python build/exact-inline/build.py --jobs 8
python -m pytest -n0 -q tests/test_reglu_export.py
python -m tfs.reglu_export_eval --source examples/weights/recurrent_reglu/inline.npz \
  --exported build/exact-inline --out build/exact-inline-results
```

The native library is platform-specific. Standalone distribution needs `program.py`, `program.so`,
`manifest.json` and `build.json`; [tfs_reglu_export.md](../tfs_reglu_export.md) documents the state ABI and isolated run.

Native intervention protocols, pinned source identities, capture/export setup and CPU commands are in
[native_interaction_rescue.md](../native_interaction_rescue.md). The full 218-job archive includes matched values and
assignment identities; the reproduction guide explains local path changes and why recorded values must not be reused
with another checkpoint. No training or experiment rerun is part of this paper-only update.

Earlier stages (training, clock, recurrent graph, arithmetic and flat lowering) have their commands in
[tfs_actor_mid_toy.md](../tfs_actor_mid_toy.md), [tfs_compiled_clock_toy.md](../tfs_compiled_clock_toy.md),
[tfs_recurrent_actor_toy.md](../tfs_recurrent_actor_toy.md),
[tfs_recurrent_arithmetic_toy.md](../tfs_recurrent_arithmetic_toy.md) and [tfs_flat_reglu_toy.md](../tfs_flat_reglu_toy.md);
the browser version is the Space `loveofdoing/ternary-reglu` ([hf_space.md](../hf_space.md)).
