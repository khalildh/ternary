# The recurrent ReGLU agent improving itself in its own circuit

Status: done. **The pre-registered criterion failed.** Seeds 10 and 11 repaired the paper's 60 failing tasks
(59/60 and 57/60 inline, from 0/60). In seed 12 the in-range guard never let a candidate through, so it stayed at
0/60. The results are in [the pre-registered runs](#the-pre-registered-runs-results). Phase 1 (sizing, the decision,
the pre-registration) was committed before any learning run; amendments 1–2 were committed before the runs.

The goal is the complete version of PRs #408–#417: the paper's real agent
([recurrent_reglu.md](paper/recurrent_reglu.md), d128, four blocks, actors plus the compiled addition skill) improves
itself inside its own exact circuit. A fuzzer draws tasks, the compiled skill labels them, the examples go into a buffer,
and the agent's own integer trainer steps its own weights, all as gates. A frozen judge outside adopts improvements. The
concrete target is the agent's known failure: nested tasks with an operand above the training range score 0/60
([main.tex](paper/reglu_ticks/main.tex) §8, "The out-of-range failure, localized" and "The number code"). Exact only:
every tick must equal the reference trainer and agent bit for bit. There are no STARK proofs (the user's decision).

The baseline is main's shipped 40-bit program (`examples/weights/recurrent_reglu/manifest.json`, inline program
`403804a7…`). PR #433, the 63-bit default, is open and not merged, so it is not used. The self-improving circuit
is built with PR #429's 63-bit `round32` width and a new checked decomposition instead ([below](#the-rounding-domain-63-bit-round32-checked-decompositions)).

## The model and its trainer

The agent was trained by `examples/actor_mid_train.tern` (`docs/results/actor_mid_cpu/training.json`). That driver is
`examples/hybrid_int_train.tern`'s `step` on the integer hybrid `[V 85, D 128, NL 4, H 4, F 8, KVQ 4, B 16, T 40]`.
It used seed 0, peak lr 12,884,902 (0.003 in Q32), a 10% warmup and the trainer's cosine, the rule `srm`, and
`gain_wd = 0`. The skill's result shifts go into the residual after block 2 through the latent hook
(`HM.set_latent(X, 1, …)`), and prompt and forced tokens are IGNORE targets. It ran 6,000 updates of 8 paired rows
(16 windows of 40 tokens). Checkpoint `step_06000`: SHA-256 `1d8e9ace…74b9d`, recomputed here from the files. It has
313,984 matrix parameters in 2,709 rows (E, and per block qkv 384 × 128, o 128 × 128, xy 16 × 128, C 128 × 64) and
9 gain vectors of 128.

**The reference, checked.** The spec of that trainer is `tern/intref_hybrid.py`'s `Trainer`. `tfs/reglu_selfimprove_ref.py`
loads it from the native checkpoint with the whole optimizer state: int16 masters, row scales, int16 momenta, every
rule's r2 and c, and the step counter. It takes a step as the native driver does, with the latent shifts after block 2,
IGNORE targets and an explicit learning rate. Started from `step_06000` on the batches the native fine-tuning driver
used (dumped by it), the spec equals the native checkpoints after steps 1, 2 and 3 in **every file**, with no
difference. A spec step takes 0.1–0.2 s and a native step 0.18 s. Every exactness claim of Phase 2 is measured against
this reference.

## Sizing: the agent's training step in gates

The hybrid's whole training step is already lowered (`tfs/reglu_hybrid.py`, PR #413). The lowered step has one layer,
one window, KVQ 1 and no latent. It was built at 9 shapes
(`scripts/research_reglu_selfimprove/size_step.py`, `docs/results/reglu_selfimprove/sizing_steps.jsonl`), and every
built step was exact against `Trainer.step`:

| V, D, H, F, T | gates | build | builder peak | packed program | C tick |
|---|---:|---:|---:|---:|---:|
| 5, 4, 2, 2, 3 (#413) | 998,990 | 11 s | 0.78 GB | 80 MiB | 4.4 ms (#413) |
| 5, 8, 2, 2, 3 | 2,057,779 | 15 s | 1.18 GB | 166 MiB | 8.6 ms |
| 5, 4, 2, 2, 12 | 2,564,506 | 13 s | 1.27 GB | 207 MiB | 10.4 ms |
| 5, 8, 2, 4, 6 | 3,309,953 | 16 s | 1.54 GB | 267 MiB | 13.4 ms |
| 12, 12, 2, 4, 6 | 5,607,980 | 18 s | 2.38 GB | 453 MiB | 22.4 ms |

(The table shows five of the nine; the others are in the file.) The builder needs about 420 B per gate at these sizes,
and the C executor runs about 2.5 × 10⁸ gates/s.

The components were then built alone at sizes up to D = 128 and fitted, because the step has too few independent
shapes for a joint fit (`size_parts.py`, `fit_parts.py`, `sizing_parts.jsonl`). Each fit is least squares in sample;
the "largest held out" column is the largest shape predicted from a fit made without it:

| component (spec) | built sizes | fit | largest held out |
|---|---|---|---:|
| a matrix: quant, lin, lin_dx, lin_dw (N tokens, out, in) | 9 sizes, up to (2, 128, 128) = 8.58 M | 20.3 N·out·in + 429 out·in + 2,740 N·out + 263 N·in + … | +0.25% |
| RMSNorm fwd + bwd (N, D) | 5, up to (2, 128) | 1,986 N·D + 4,512 N | −0.05% |
| attention: qkv lin, RoPE, ternary K/V, softmax, fwd + bwd (T, D, H) | 7, up to (4, 128, 4) = 3.90 M | 1,657 per causal score·head + 2,313 T·D + 21.6 T·D² + … | +2.5% |
| head + loss + dh + dE (N, D, V) | 6, up to (2, 128, 85) = 5.27 M | 6.2 N·D·V + 410 D·V + 3,716 N·V + … | +0.02% |
| srm rule (from the steps) | 9 | 2,163 per parameter + 4,664 per row | −0.07% |
| triadic FFN (N, D, F) | 5, F ≤ 4 | (the two lins by the matrix fit, the codes per token) | **F = 8 does not build** |

The FFN at the agent's F = 8 **does not build**. `reglu_hybrid_parts.l2_bwd`'s interval bound passes 2⁶², the same
blocker step 2c reported. Its cost below is the two matrices' fit plus the codes' measured per-token cost at F ≤ 4.

**The agent's step, extrapolated** (B 16 windows of T 40 = 640 tokens, NL 4):

| part | gates |
|---|---:|
| qkv (4 layers: quant, lin, lin_dx, lin_dw) | 5.42 G |
| attention (64 windows·layers) | 2.09 G |
| o | 1.87 G |
| triadic FFN (lins 1.69 G, codes 0.26 G) | 1.95 G |
| RMSNorms (9 × 640 rows) | 1.49 G |
| srm rule (315k parameters, 2,718 groups) | 0.69 G |
| head and loss | 0.26 G |
| **total** | **≈ 14 G** (18 G with the cruder joint FFN fit) |

That is about 21 M gates per token plus 0.85 G per step that does not depend on the batch: the srm rule's PRNG draw
and arithmetic on every parameter, and the per-weight int8 copy and gradient scaling. At one window (B = 1, 40 tokens)
the step would still be ≈ 1.6–1.9 G gates, because the per-parameter part stays. As one program the B = 16 step
would need, at the measured rates:

| | one program for the whole step |
|---|---:|
| gates | ≈ 14 G |
| Python builder (420 B/gate) | ≈ 6 TB |
| packed program (≈ 23 B/gate, the shipped artifact's ratio) | ≈ 320 GB |
| executor workspace (8 B/wire) | ≈ 110 GB |
| one tick at 2.5 × 10⁸ gates/s | ≈ 56 s |

The largest program the Python lowering can build here, within the ~8 GB a single process may use on this shared
24 GB Mac, is about 10 M gates. **The step as one tick is about 1,400× too large.** The agent's weights are constant cells today. Making them state
(the brief's requirement) adds the int8 copy and the dynamic products, which the per-weight terms above already
count.

## The rounding domain (63-bit round32, checked decompositions)

The inference program's rounded shifts run through the compiled `round32` circuit (`examples/wire/arithmetic_net.tern`,
used by `tfs/lower_arithmetic.py`). On main its input domain is 40 bits: x = a + 2³¹ < 2⁴⁰. Five intervention runs
exceeded it, and the circuit returned wrong quotients silently (PR #429). Training pushes new activations through the
same arithmetic, so this work builds with the wider circuit and closes the silent hole:

- **Width.** The `round32` width option is PR #429's change, taken unchanged (branch `codex/round63-interventions`):
  `n` in the tern program, `export(round_bits=)` in `tfs/arithmetic_circuits.py`. The circuit must satisfy
  0 ≤ a + 2³¹ < 2^width, and this work uses width **63**. The repo-wide default stays 40, and the shipped
  artifacts, manifest and paper are untouched: flipping them is PR #433's open decision.
- **The check.** `down()` dropped the remainder its bit loop leaves, so an input of 2^n or more gave a wrong quotient
  with no signal. The new `down_fault` (opt-in: `checked` as the program's 4th argument, `export(checked=True)`)
  adds an output `fault` = [remainder ≥ 2^shift after the loop, or input < 0]. It applies to `round32` and to `gain`.
  The defaults are unchanged: the round32 and gain programs exported without the option hash exactly as main's do
  (`a7782d93…`, `d80abf11…`, pinned in `tests/test_round_domain.py`). The self-improving circuit's inference mode is
  built with `round_bits=63, checked=True`, and every `fault` is summed into the state's `dom`. The runner stops on
  `dom` > 0, as for the training tiles.
- **Tests** (`tests/test_round_domain.py`, 5 passed; `tests/test_recurrent_arithmetic.py` still 9 passed):
  - the defaults are unchanged;
  - the 63-bit circuit is exact up to INT64_MAX − 2³¹ (1,008 points) and refuses the next input with an overflow;
  - in-range inputs give the same quotient checked and unchecked, with `fault` = 0;
  - #429's archived over-range inputs and other inputs ≥ 2⁴⁰ − 2³¹ trip `fault` at width 40, where the unchecked
    circuit gives wrong values;
  - inputs below −2³¹ trip it at both widths;
  - gain's clamped input never faults.

**Sizing with 63-bit rounding.** The training step's sizing above does not change. Its lowering
(`tfs/reglu_block_ops.py`) does not use these circuits: every decomposition is sized from build-time intervals, a
bound past 2⁶² refuses to build, the spec's limits are `assume`s counted in `dom`, and the tiles' ports reject
out-of-domain values. The 63-bit `round32` is 280 operations against 73 at 40 bits, and `checked` adds 13. PR #429
measured the agent's whole inference program rebuilt at 63 bits: 6,017,537 gates against 5,908,241 (+1.85%). That
implies ≈ 528 round32 sites, so the check adds ≈ 6.9k gates (+0.11%). That last figure is an estimate. Stage 4 builds
the inference mode and reports the measured count.

## Feasibility: the options and the decision

| option | fits as one program? | why |
|---|---|---|
| A. the whole step as one tick | no (≈ 14 G gates) | 1,400× over the builder, 40× over memory even if built |
| B. a pre-registered subset (e.g. block 2's value rows and E's number rows) | no | the forward of all four blocks and the backward from the loss down to the deepest trained parameter remain per token; training blocks 2–4 and E is ≥ 10 G |
| C. a smaller batch (one window) | no (≈ 1.7 G) | the per-parameter rule (0.7 G) and per-weight work stay |
| D. a cheaper PRNG or committed random bits | — | changes the trainer; the task is *that* trainer |
| **E. a tiled program family over one shared state** | **yes, per tick** | each tile is a program of ≤ 4 M gates; a fixed schedule runs them in turn |

**Decision: E.** The full trainer, every parameter, the agent's own batch (B 16, T 40) and the agent's own options.
The training step becomes a fixed, data-independent schedule of tile programs. Every tile is one ReGLU program of the
single gate kind and reads and writes slices of one state vector. That vector holds the weights (int16 masters, the
int8 copies the inference mode reads), the optimizer state, the trainer's tape (activations, errors, partial gradient
sums), the buffer, the fuzzer counters and `dom`. The host's only work is the schedule's copies of fixed slices
between the state and a tile's ports. It is the same kind of copy the paper's executor does between microticks, and
the "addressed memory" the paper's §9 names as the way to scale. Subsets (B) and smaller batches (C) are rejected
because they do not fit either, and B would also need a choice of parameters that could be read as picked for the
result. The paper's localization (block 2's value code at the operand) explains the failure, but it does not tell which
parameters a repair needs: "a repair has to change the readout downstream" (§8).

Why E fits:

- **Memory.** A ≤ 4 M-gate tile takes ≤ 2 GB to build, ~100 MB packed and ~30 MB of workspace. The state is about
  315k parameters × (master, int8 copy, momentum) plus the rows' r2, c and scales, plus a tape of about 640 × 128
  values × some tens of intermediates × 4 layers: ≈ 10–20 M int64, under 200 MB.
- **Time.** A tiled step does the same ≈ 14 G gate evaluations, plus the reductions that cross tiles (below):
  ≈ 60–90 s per step at the measured executor rate. Plain fine-tuning (next section) repairs DEV in ≈ 200 steps, so
  one trajectory is ≈ 3.5–5 h. A seed with the judge's confirmation replicates (at most 2 × the candidate's steps)
  is ≤ 15 h, and 3 seeds are ≈ 1.5–2 days of one heavy job at a time.
- **Exactness.** Tiling changes where the integers are computed, not what they are. Each cross-token reduction of the
  trainer is a fixed multi-pass reduction over tiles: `lin_dw`'s per-channel scales (the max over 640 tokens before
  any error is quantized), the summed G = q8ᵀ X8, the clipping norm over every gradient, and the loss rows. Integer
  sums are associative, so a pass computes the same integers in any tile order.

What has to be built (each step checked bit for bit before the next):

1. **The agent's options in the single-program lowering**, exact against `Trainer` at tiny shapes (e.g. V 12, D 8,
   NL 2, H 2, F 4/8, KVQ 4, B 2, T 6). Needed: NL > 1, B > 1 windows, KVQ 4 (`levels` and its straight-through
   backward), the latent shift after block 2 with its clamp mask, dynamic IGNORE targets, and a tighter, proved bound for
   `l2_bwd` at F = 8 that leaves #413's and #416's programs unchanged.
2. **The tiling**: tile programs, the schedule, and the multi-pass reductions. It must equal the single program and
   `Trainer.step` at tiny and mid shapes.
3. **The agent's shape**: the tile family at d128, a lockstep against `reglu_selfimprove_ref` from `step_06000`, and
   the measured seconds per step.
4. **Inference mode**: the shipped program rebuilt (63-bit checked `round32`, faults into `dom`) with the int8 weights
   and row scales as state ports. With the
   checkpoint's weights in the state it must reproduce the shipped agent bit for bit (every state and output of the
   paper's recorded conversations). The training family writes those ports.
5. **The loop in gates**: the fuzzer, the labeler and the buffer, below.
6. **The judge and ledger** outside, then the pre-registered runs.

If a stage cannot be made exact, Phase 2 stops there and reports it. A partial or non-exact run is not a result.

## Plain training outside the loop (seen before this pre-registration)

To size the run, plain fine-tuning was tried before this document, on DEV only (never SEALED):
`examples/reglu_selfimprove_train.tern` resumed `step_06000` with its whole optimizer state, and the step counter
continued from 6,000. Each step drew 2 of the agent's leaf pairs, 4 repair TRAIN pairs and 2 pairs of the agent's
corpus (`docs/results/reglu_selfimprove/probe.json`). The unchanged agent scores 0/48 on DEV in both modes and
424/424 on its in-range held-out tasks.

| run (seed 0 unless noted) | DEV inline, every 50 steps | in-range (inline / token) |
|---|---|---|
| lr 0.003, 400 steps | 7, 7, 31, 37, 41, 46, 47, 47 | |
| lr 0.001, 400 steps | 17, 41, 40, 48, 48, 48, 48, 48 | step 200: 416 / 416; step 400: 420 / 420 |
| lr 0.001, a 100-step schedule, seeds 0 / 1 / 2 | end: 37, 42, 44 | |
| lr 0.001, a 200-step schedule, seeds 0 / 1 / 2 | end: 41, 48, 48 | |

Plain training on the right data fixes the failure quickly, at a small in-range cost (4–8 of 424). The schedule, the
lr and the mix below were chosen from these DEV numbers. The question of Phase 2 is therefore not whether the repair
can be learned. It is whether the agent can do it to itself, in its own exact circuit, with the judge keeping only
confirmed wins, and at what in-range cost.

## Pre-registration

Committed before any learning run of the loop and before any SEALED score of a trained model. The only SEALED numbers
known are the unchanged agent's (the paper: 0/60 in each mode).

**Tasks and split** (`tfs/reglu_selfimprove_spec.py`, split SHA-256 `a8401bf9076b52aa…`). The universe is the paper's
out-of-range set: (a, b, book) with a + b ≤ 30, max(a, b) ≥ 16 and books 0, 1, which is 480 tasks over 120 unordered
pairs. Pairs are held out as pairs, in every order and book.

- **SEALED**: the 48 pairs of the paper's 60 failing nested tasks, plus 12 fresh pairs (rank by SHA-256 of
  `reglu-selfimprove-split-v1:a:b`). The primary set is **the paper's 60** nested tasks; the secondary set is the 48
  nested tasks of the 12 fresh pairs.
- **DEV**: the next 12 pairs by rank (48 nested tasks).
- **TRAIN**: the remaining 48 pairs. A pair is skipped for SEALED or DEV if it is the last TRAIN pair left for one of
  its operands ≥ 16, so every operand 16..30 has a TRAIN pair (only {1, 28} was moved).

Nothing SEALED is ever drawn, labeled, trained on or judged by the loop.

**Training data.** Each step is the agent's batch: 8 inline/token row pairs, 16 windows of 40.

- Slots 0–1: the agent's leaf pairs.
- Slots 2–5: **repair rows**. The fuzzer draws a TRAIN task: family ∈ {leaf, delegate, nested, deep}, an ordered TRAIN
  pair and a book. The labeler writes its actor-local rows: the root, the child and the grandchild, each as its own row
  as the agent was trained.
- Slots 6–7: the agent's own training rows (its corpus as a constant table, SHA-256 pinned), against forgetting.

**Fuzzer v1** (in gates): u = lowbias32(prng_key(FUZZ_SEED, n)), where n is the stream position (8 draws per step,
and `inst` × 2²⁰ for replicate streams). A slot's index is u mod its table's size. The native plain-training driver is
switched to the same draws before any final run, so "plain training of the same seed on the same stream" is exactly
the loop's candidate.

**Labeler** (in gates): the teacher's templates (`actor_mid_data.teacher`) for the four families. The answer comes
from the compiled skill (`examples/wire/actor_mid_add_net.tern`, lowered unchanged), the codebook label from the
constant 2 × 31 table, and the latent shift from the skill's one-hot times the frozen 31 × 128 projection. It is
checked every tick against `build_rows` (the Python teacher).

**Buffer**: the step's 16 rows (tokens, targets, shifts) in the state, pipelined. The tiles of step k train on the
buffer that step k − 1's fuzz and label tiles wrote.

**Schedule**: 200 candidate steps from `step_06000` (t from 6,001), peak lr 4,294,967 (0.001), a 20-step warmup, then
the trainer's cosine (the driver's `sched`). Every other trainer option is the agent's.

**Seeds**: fine-tuning seeds **10, 11, 12**, which set the trainer's seed and the fuzz stream. The probes above used 0–2.

**Judge** (outside the circuit, the code SHA-256 pinned and checked every round, as in step 2c). The candidate `cand`
trains continuously. Every R = 50 steps, at 4 checkpoints, it is judged against `cur`:

- **Selection**: per DEV run i (48 nested tasks × 2 delivery modes = 96), d_i = ok_i(cand) − ok_i(cur), where ok is the
  exact public answer and halting under greedy decoding with the reference decoder (`tfs/actor_mid.py`). Pass if
  mean(d) − 2·sem(d) > 0. **And** no in-range regression beyond noise on a fixed in-range DEV set: 96 tasks drawn by
  SHA-256 rank from the agent's training cases (all families, both modes), requiring mean(e) + 2·sem(e) ≥ 0 for
  e_i = ok_i(cand) − ok_i(cur).
- **Confirmation**: on a pass, 2 replicates start from `cur` on fresh fuzz streams (`inst` = 1024 + 2k, 1025 + 2k).
  Each trains as many steps as `cand` has since `cur`, through the same tile family, and is scored on DEV. Adopt if
  both replicate gains are > 0 and the 3 trajectories' gains satisfy mean − 2·sem > 0 (step 2c's rule, unchanged).
- **The write**: `cur.* := cand.*`, the only host write, logged in a hash-chained ledger with the state hashes. The
  judge never sees SEALED.

**Budgets**: per seed ≤ 200 candidate steps and ≤ 400 replicate steps, and a 20 h wall cap. One heavy job at a time,
`nice`, `TERN_THREADS=2`. Runs checkpoint at every judged round and can resume.

**Metric and baselines.** The metric is the final `cur`'s SEALED primary score: correct out of 60, exact public answer
and halting, **inline** mode (the paper's headline), with token mode reported beside it. Baselines: the unchanged
agent (0/60 per the paper; re-scored once as the baseline), and plain training of the same seed on the same stream
for 200 steps, outside the loop (the final candidate).

**Criterion**: the loop repaired the failure if **every seed's** final `cur` scores > 0/60 inline **and** the
**pooled** Wilson 95% lower bound over the 3 × 60 trials is above 50%. Reported beside it, not part of the criterion:
the per-seed Wilson intervals, a t interval over the 3 seeds, token mode, SEALED-fresh (48), and the judge's cost
(plain training − loop).

**Regression checks** (reported per seed, both modes):

- **In-range.** The agent's 424 in-range held-out tasks (`actor_mid_data.cases()` tests), never used by the judge. A
  regression is a pooled loss of more than 2% of 3 × 424 in either mode against the unchanged agent's 424/424. The
  plain-training probes lost 1–2% here, so the threshold was set after seeing them.
- **Actor isolation.** `forbidden_attention_nonzero` = 0 in every judged and reported run. The paper's gate-level check
  (no learned gate differs while a child processes agreeing tokens) is re-run with the final weights on the paper's
  12-versus-16 pair.
- The paper's other controls with the final weights: the dependent-call interventions (32/32) and the zeroed port.

**Exactness gates** (non-negotiable; a divergence is a bug to fix, never a result):

- `dom` = 0 in every tile, every tick; the runner stops on > 0.
- Lockstep against `reglu_selfimprove_ref` (the spec Trainer) and the Python labeler at every step of short runs: the
  first 5 steps of every seed, and 20 steps of one.
- Per-step state hashes against the reference backend over every long run, every candidate and replicate step.
- Inference mode with the initial weights reproduces the shipped agent bit for bit, and with any trained weights
  equals the reference decoder on every judged task's tokens.
- A pytest guard on a fast subset (the tiny-shape tiles and schedule against `Trainer`; the labeler; one d128 tile
  against the spec).

## Reproduce (Phase 1)

```sh
export TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=.
for s in "5 4 2 2 3" "5 8 2 2 3" "5 4 2 2 6" "5 4 2 2 12" "5 4 2 4 3" "12 4 2 2 3" "5 8 4 2 3" "5 8 2 4 6" "12 12 2 4 6"; do
  nice uv run python scripts/research_reglu_selfimprove/size_step.py $s; done          # sizing_steps.jsonl
nice uv run python scripts/research_reglu_selfimprove/size_parts.py lin norm attn ffn head  # sizing_parts.jsonl
python scripts/research_reglu_selfimprove/fit_parts.py docs/results/reglu_selfimprove/sizing_parts.jsonl
# the probes (B = the agent's data dir with the skill, OOD = build_rows of TRAIN, FROM = step_06000)
uv run python -m tern.compiler examples/reglu_selfimprove_train.tern -o build/reglu_selfimprove/train
TERN_DEVICE=cpu build/reglu_selfimprove/train reglu-selfimprove-train B OOD FROM OUT 200 lr=4294967 seed=0
uv run python scripts/research_reglu_selfimprove/probe_score.py B OUT/step_06200 --inrange
```

## Amendment 1 (2026-11-19): the training step runs natively

Committed before any learning run of the loop. **The change:** the training step is not lowered into gates. It runs
in the native exact integer trainer: `examples/reglu_selfimprove_train.tern`, which is `hybrid_int_train`'s step.
Every step's full trainer state is hashed and logged, spot-checked in lockstep against `tfs/reglu_selfimprove_ref.py`
(the spec `Trainer`), and every run can be replayed from the ledger.

**Why:** Phase 1's sizing. The step is ≈ 14 G gates, which as one program is 1,400× what can be built here. The only
gate-level option that fits, a tiled family of many programs, is set aside by the user's choice to keep the agent one
uniform program.

**What stays in circuits:**

- **Inference.** The agent's program is rebuilt once, with its weights (the int8 copies and row scales the forward
  reads) as state ports and the 63-bit checked `round32` summed into `dom`. Adopting new weights is a state write,
  never a re-lowering.
- **Judging.** Every judged DEV / in-range evaluation, and the final SEALED evaluation, runs in that circuit with the
  candidate's weights in the state. Each evaluated conversation is checked against the tensor reference every
  microtick (raw state and observers equal, `dom` = 0).
- **Labels.** They come from the compiled skill circuit, not from Python arithmetic. The rows are built from those
  labels with the teacher templates, and every generated example's hash is logged.

**What changes as a consequence:**

- The fuzzer draws with the pre-registered lowbias32 stream in the native driver. It is not a gate circuit.
- The gate-level exactness gates for the training step become: per-step full-state hashes; lockstep against the spec on
  the first 5 steps of every seed and 20 steps of one, plus every step whose state the judge evaluates; and replay
  from the ledger.

Everything else is as pre-registered above: split `a8401bf9…`, seeds 10 / 11 / 12, 200 steps at lr 0.001, the
judge's rules, the criterion and the regression checks. Results are reported exactly as pre-registered, including
failures.

## Amendment 2 (2026-11-19): implementation details fixed before the runs

Committed before any learning run, after a smoke run of the loop (seed 99, which is not a pre-registered seed, 3-step
rounds, 2 DEV and 2 in-range tasks, selection forced to pass to exercise the confirmation path). No score of it is
used anywhere. Implementation details that the pre-registration left open:

- **Fuzzer v1, exactly.** Step s draws `rand32([8], F, s + 1)`: draw j is lowbias32((j + prng_key(F, s + 1)) mod
  2³²), with F = seed + 131 for the candidate and F = seed + 131 + inst·2²⁰ for a replicate. These are the
  driver's draws (`tfs/reglu_selfimprove_loop.py` `fuzz_draws`, which the driver checks against the buffer). A
  repair slot's task is draw mod 1,152 into the table of actor-local conversations under the TRAIN tasks, in
  `build_rows`'s order.
- **Labeler.** `Labeler` runs the compiled skill circuit (`actor_mid_add_net.tern`, as in `actor_mid.Skill`) on each
  leaf's visible question. Its sum gives the published label (codebook table) or the number (book 2). In token mode
  the skill's own token is the forced result token. In inline mode its one-hot through the projection is the shift.
  For all 1,152 table conversations, both modes, the rows equal the Python teacher's (`build_rows`) exactly, and
  `write_buffer` re-checks every buffered row against them. Every example's SHA-256 is logged in the round's
  `buffer/examples.jsonl`, and the file's hash goes in the ledger.
- **Training.** The native driver runs each judged round's 50 steps as one segment (`start=`, `stop=`, `buffer=`)
  from the previous segment's checkpoint. Chunked runs equal one continuous run in all 147 checkpoint files (checked
  on 6 steps). The spec is in lockstep on the first 5 steps of every seed, the first 20 of seed 10, and the last step
  of every segment (every judged state, every replicate's end). Every step's state hash is in the ledger.
  `replay` reruns every segment from its source state and checks every hash (the smoke run replayed 18 of 18 steps).
- **Evaluation.** Both delivery modes; a budget of 80 tokens per conversation. A run is correct if its public answer
  equals the teacher's, it halted, and the compiled runtime reported no fault. Each run is in lockstep with the
  tensor reference (all state values and observers at every microtick) with `dom` = 0 and no forbidden attention, or
  the judge stops. 3 worker processes.
- **Pins** (SHA-256, the first 16 hex digits; the full hashes are in each ledger's start entry and are checked every
  round): judge `06a356ad28d371ff`, inference `84e7a2b7f2577f2c`, spec `1ac2ad8f7967c2d9`, loop
  `221412916b89e935`, programs inline `b5a49eb15e6811e6` and token `aeeb7e27ff1ae34b`, and the split.
- **Order.** Seeds 10, 11 and 12 run one after another (one heavy job at a time). The final evaluations (SEALED primary,
  SEALED fresh, and the 424 in-range held-out tasks, for the final `cur`, the final candidate and the unchanged agent)
  run only after all three seeds have finished their rounds.

## Phase 2: built

### Inference with weights as state

`tfs/reglu_selfimprove_infer.py` rebuilds the agent's program with the paper's pipeline (`compile_graph` →
`lower_arithmetic` → `lower_reglu`), changed in two ways:

- **`compile_graph(weights_as_state=True)`.** Every learned value the forward reads is a recurrent state port `w_*`
  that each tick passes through unchanged: the blocks' int8 matrices, row scales and gains stacked by layer, E's int8
  rows, its row scales and its embedded table, and the final gain. That is 328,725 values. One program then serves
  every weight version, and adopting weights is a state write.
- **The rounding.** `round32` is at 63 bits with the checked decompositions, and `lower_arithmetic` sums every
  `fault` into a new state `dom`.

Both options default off, and the shipped graph is unchanged. Building takes 25 s and 2.0 GB.

| | gates | wires | nonzero trits | shipped gates |
|---|---:|---:|---:|---:|
| inline | 6,988,900 | 7,492,021 | 18,157,449 | 5,908,241 |
| token | 6,987,413 | 7,490,533 | 18,149,855 | 5,906,754 |

That is 18.3% more gates. The 63-bit width alone is +1.85% (PR #429's rebuild); the rest is the weights becoming
dynamic. The embedding table, the head's tied E and the row-scale products were constant-folded before and are now
products of wires. Program SHA-256 (the unpacked program's digest): inline `42ea83ac…`, token `2fbc9868…`.

**The gate, passed.** With `step_06000`'s weights in the ports, each program ran in lockstep with the shipped one,
microtick by microtick (`check`), on 13 conversations per mode. They were the paper's recorded nested and chain traces,
its `nested(0 + 16)` counterexample, and the first two held-out tasks of every family. Every state value the two
programs share and every observer was equal at every microtick: inline 3,469 microticks, token 3,559. `dom` stayed 0
and the `w_*` ports never changed (`docs/results/reglu_selfimprove/infer_check_{inline,token}.json`). With other
weights written into the ports, the same program runs in lockstep with the tensor reference graph built with the same
ports. The judge uses exactly that.

### The pre-registered runs: results

Seeds 10, 11 and 12 ran as pre-registered and amended: 200 candidate steps, judged every 50, the program and judge
pins unchanged throughout, and the final evaluations after all three had finished. All of it took 8.2 h of wall time
(2026-11-19 19:45 to 2026-11-20 03:56), almost all of it circuit evaluation. Every evaluation ran in the
inference circuit, in lockstep with the tensor reference. Ledgers and finals:
`docs/results/reglu_selfimprove/seed{10,11,12}_{ledger.jsonl,final.json}`.

**The pre-registered criterion failed.** It required every seed's final `cur` to score > 0/60 inline on the paper's
60 SEALED tasks, *and* a pooled Wilson 95% lower bound above 50%. Seed 12 adopted no round, so its final `cur` is the
unchanged agent at 0/60. The pooled bound passed. The loop did not repair the failure in every seed.

| SEALED primary (the paper's 60), final `cur` | inline | Wilson 95% | token | Wilson 95% |
|---|---:|---|---:|---|
| seed 10 (adopted at steps 100, 150) | 59 / 60 | 91.1–99.7% | 60 / 60 | 94.0–100% |
| seed 11 (adopted at step 150) | 57 / 60 | 86.3–98.3% | 59 / 60 | 91.1–99.7% |
| seed 12 (nothing adopted) | **0 / 60** | 0–6.0% | 0 / 60 | 0–6.0% |
| pooled | 116 / 180 | **57.2–71.1%** (> 50%: passes) | 119 / 180 | 58.9–72.6% |
| t interval over the 3 seeds (reported) | mean 64.4% | −74% to 203% | mean 66.1% | −76% to 208% |
| unchanged agent (baseline, re-scored in the circuit) | 0 / 60 | | 0 / 60 | |

| criterion (pre-registered) | result |
|---|---|
| every seed's final `cur` > 0/60 inline | **no**: seed 12 is 0/60 |
| pooled Wilson 95% lower bound > 50% | yes: 57.2% |
| **the loop repaired the failure** | **not shown** (the criterion failed) |

Reported beside it, as pre-registered:

| | seed 10 | seed 11 | seed 12 |
|---|---:|---:|---:|
| SEALED fresh (48), final `cur`, inline / token | 48 / 48 | 48 / 48 | 0 / 0 |
| plain training (the final candidate), SEALED primary, inline / token | 59 / 59 | 57 / 59 | 55 / 56 |
| plain training, SEALED fresh, inline / token | 48 / 48 | 48 / 48 | 48 / 46 |
| the judge's cost, SEALED primary inline (plain − loop) | 0 | 0 | +55 |
| in-range held-out (424), final `cur`, inline / token | 423 / 423 | 422 / 422 | 424 / 424 |
| in-range held-out, plain training, inline / token | 424 / 424 | 422 / 422 | 418 / 418 |

**Regression check.** The pooled in-range loss of the final `cur`s is 3 of 1,272 per mode (0.24%), well under the
pre-registered 2%: no regression. Plain training lost 8 of 1,272 (0.63%). Seed 12's 424 is the unchanged agent's.

**The judge, round by round** (DEV: 48 tasks × 2 modes = 96 runs; the in-range guard: 96 tasks × 2 modes = 192 runs;
pass = DEV mean(d) − 2 sem > 0 and in-range mean(e) + 2 sem ≥ 0):

| seed | step | DEV cand / cur | in-range cand / cur | in-range mean(e) ± sem | selection | confirmation gains (cand, rep 1, rep 2) | adopted |
|---|---:|---|---|---|---|---|---|
| 10 | 50 | 58 / 0 | 184 / 192 | −4.17 ± 1.45% | no (guard) | | |
| 10 | 100 | 90 / 0 | 191 / 192 | −0.52 ± 0.52% | pass | 90, 88, 96 | **yes** |
| 10 | 150 | 96 / 90 | 192 / 191 | +0.52 ± 0.52% | pass | 6, 6, 4 | **yes** |
| 10 | 200 | 96 / 96 | 192 / 192 | 0 | no (no gain) | | |
| 11 | 50 | 59 / 0 | 184 / 192 | −4.17 ± 1.45% | no (guard) | | |
| 11 | 100 | 92 / 0 | 188 / 192 | −2.08 ± 1.03% | no (guard) | | |
| 11 | 150 | 94 / 0 | 192 / 192 | 0 | pass | 94, 95, 93 | **yes** |
| 11 | 200 | 96 / 94 | 192 / 192 | 0 | no (2 of 96, < 2 sem) | | |
| 12 | 50 | 57 / 0 | 178 / 192 | −7.29 ± 1.88% | no (guard) | | |
| 12 | 100 | 92 / 0 | **137** / 192 | −28.65 ± 3.27% | no (guard) | | |
| 12 | 150 | 96 / 0 | 188 / 192 | −2.08 ± 1.03% | no (guard) | | |
| 12 | 200 | 96 / 0 | 188 / 192 | −2.08 ± 1.03% | no (guard) | | |

Seed 12's candidate repaired DEV completely by step 150 (96/96). It ended at 55/60 SEALED inline, but 4 of the 192
in-range guard runs got worse. The guard's bar is mean + 2·sem ≥ 0, and with 4 losses and no wins it is −2.08% +
2.06% = −0.02%: rejected by a hair at steps 150 and 200. At step 100 the candidate had a real in-range collapse
(137/192) that the guard rightly stopped. Every confirmation that ran adopted, and every replicate gained (88–96 DEV
runs at step 100 for seed 10, 93–95 for seed 11).

**Exactness gates, all passed.**

- `dom` = 0 and no forbidden attention in every evaluated conversation. The judge asserts both, and every
  conversation ran in lockstep with the tensor reference (all state values and observers at every microtick).
- The spec trainer was in lockstep with the native step at 68 (seed 10), 21 (seed 11) and 9 (seed 12) steps: the
  first 5, the first 20 for seed 10, and the last step of every segment. No difference.
- Every step's state hash is in the ledgers: 500, 500 and 200 steps (candidates plus replicates). **Replayed:**
  `replay` reran every segment of the three ledgers from its source state and rebuilt every buffer from the fuzzer
  and the compiled skill. Every example-log hash and every one of the 1,200 step-state hashes was equal.
- The labeler's every buffered row equals the Python teacher's (`write_buffer`'s check never fired).
- The pins (judge, inference, spec, loop, programs, binary, split) were checked at every round and never changed.

**Not run.** The actor-isolation checks of the pre-registration's regression list were not run with the final
weights: the paper's gate-level isolation comparison and its dependent-call interventions and zeroed-port controls.
Only the judge's per-conversation counter of attention outside the actor mask ran; it was 0 in every evaluation.
These are open items, not passes.

### What this shows, and what it does not

- **The agent repairs its own failure in its own circuit when the judge lets it.** In seeds 10 and 11 the loop
  adopted candidates that score 59/60 and 57/60 on the paper's sealed failing tasks (from 0/60) and 48/48 on fresh
  sealed pairs, at an in-range cost of 1–2 of 424.
  - The labels came from the compiled skill.
  - Training was the agent's own exact trainer, every step hashed and replayable.
  - Every judged conversation ran in the weights-as-state circuit, bit-exact with the reference.
- **The criterion failed, and that stands.** In seed 12 the candidate learned the repair (55/60 sealed when trained
  without the loop) but never passed the in-range guard. The guard's raw threshold on 192 runs is noisy: 4 losses
  out of 192 sit right at the 2-sem bar. The loop kept a strictly in-range-safe agent (424/424) and lost the repair.
  Plain training was as good as the loop or better in every seed (judge's cost 0, 0, +55 inline).
- **Not shown:** the training step in gates (amendment 1: it is native, exact and replayable; Phase 1's sizing says
  why), the actor-isolation regression checks with the final weights (not run), and anything beyond this one failure
  of this one toy agent.

**Next, for a new pre-registration** (not a reinterpretation of this one): a guard with a power analysis behind it
(a larger in-range set, or a non-inferiority margin fixed in advance, e.g. −1% at 5% α); confirmation replicates that
can override a marginal guard rejection; and the isolation checks run as part of the final evaluation.

### Reproduce (Phase 2)

```sh
export PYTHONPATH=. TERN_NO_GPU=1 TERN_THREADS=1
uv run python -m tern.compiler examples/reglu_selfimprove_train.tern -o build/reglu_selfimprove/train
uv run python -m tfs.reglu_selfimprove_infer build build/reglu_selfimprove/infer63 --mode inline   # and --mode token
uv run python -m tfs.reglu_selfimprove_infer check build/reglu_selfimprove/infer63 --mode inline   # the bit-exact gate
for s in 10 11 12; do uv run python -m tfs.reglu_selfimprove_loop run --seed $s --out build/reglu_selfimprove/seed$s; done
for s in 10 11 12; do uv run python -m tfs.reglu_selfimprove_loop final --seed $s --out build/reglu_selfimprove/seed$s; done
uv run python -m tfs.reglu_selfimprove_loop replay --out build/reglu_selfimprove/seed10
```
