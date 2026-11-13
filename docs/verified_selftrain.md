# Verified self-training in the clocked circuit: design

Status: step 1 (the tiny loop, no filesystem) is built and measured: [Step 1: built](#step-1-built). Step 2b (the
integer hybrid's training step in the loop, a held-out split, a two-tier judge) is built, exact and proved, but the
loop did not learn to generalize (pre-registered null): [Step 2b](#step-2b-the-hybrid-in-the-loop). Step 2c (a
persistent candidate judged at checkpoints, digit-column tasks 0..99) learns and generalizes to held-out pairs, run
bit-exactly in the circuit: sealed 69.1, 54.3, 62.8% against a best baseline of 41.1% (pre-registered; not blind
after an exactness fix): [Step 2c](#step-2c-a-loop-that-learns). Steps 3–4 are proposals.

## Goal

A model that trains on data its own compiled tools produced, inside one clocked ReGLU circuit, so that one chain of
per-tick proofs can say: *this example was produced by this compiled tool from this fuzzed input, written to this
compiled file, and this weight update came from training on it.* It is one concrete form of the recursive
self-improvement loop of [rsi.md](rsi.md), with its boundaries kept: the judge stays outside the circuit, budgets are
fixed, and a person approves the loop itself and any tool compiled into it.

## The loop

Every step is ticks of one circuit (state → state); the host only copies outputs back, as in the paper's toy.

1. **Fuzz.** A counter-driven PRNG in gates draws a tool task (inputs and, where the target is behaviour rather than
   the tool's output, the task's form). Fixed and versioned: the fuzzer program is part of the program hash.
2. **Run the tool.** A compiled tool circuit (calc first; later sort, bignum, vm, spell: `examples/wire/*_net.tern`)
   computes the exact answer.
3. **Write a file.** The example goes into a buffer in the state; later, into the filesystem (`tfs/`) lowered into the
   circuit, files as state.
4. **Train.** A training step in gates (`docs/reglu_learn.md`: one layer, PR #408; a whole tiny block with the
   `intref_trainstep` trainer, PR #411) reads examples from the buffer and updates a **candidate** copy of the weights
   held in state.
5. **Judge (outside).** A frozen judge outside the circuit scores the candidate against the current weights on a fixed
   eval set over seeds; only a win beyond seed noise is adopted, as in rsi.md. The circuit never adopts its own
   weights.

## What is built

| piece | where |
|---|---|
| exact tools as circuits | `examples/wire/*_net.tern`, `docs/tfs_tools.md` |
| fuzzers over nets (host side) | `tfs/fetch2_fuzz.py`, `tfs/fetch3_fuzz.py`, `tfs/dns_fuzz.py`, `tern.fuzz` |
| compiled filesystem (integer model, not this circuit) | `tfs/`, retrieval proofs `docs/tfs_proofs.md` |
| files into weights (outside the circuit) | `tfs/sleep.py`, `docs/sleep.md` |
| tool-checked training data (outside the circuit) | `docs/unified_training.md`, `examples/puzzles.tern` |
| training step in gates, bit-exact, proved | `docs/reglu_learn.md` (PRs #408, #411) |
| per-tick STARK proofs | `wire_stark/`, `docs/wire_stark.md` |
| interpretability and intervention kit | `tfs/reglu_kit/`, `docs/reglu_kit.md` |
| **step 1: the tiny loop in one circuit, proved over 3 chained ticks** | `tfs/selftrain.py`, `selftrain_judge.py`, `selftrain_eval.py`, below |
| **step 2b: the hybrid's step in the loop, held-out split, two-tier judge, proved over 3 chained ticks** | `tfs/selftrain2*.py`, below |
| **step 2c: a persistent candidate judged at checkpoints, digit-column tasks 0..99; the loop learns in the circuit** | `tfs/selftrain3*.py`, below |

## Missing, in build order

1. **Tiny loop, no filesystem** (built: [below](#step-1-built)). Calc tool + counter fuzzer + example buffer + the PR #411 training step, a candidate
   weight copy, and an outside judge. Bit-exact against a reference loop; a few ticks proved end to end (fuzz → tool →
   buffer → update) with no host writes in between, so the chain does not break.
2. **The hybrid's trainer in gates** (built: PR #413, [reglu_learn.md](reglu_learn.md) "The integer hybrid's training
   step"), and **in the loop** (built: [step 2b](#step-2b-the-hybrid-in-the-loop); bit-exact, 3 chained ticks proved).
2b. **Judge and loop gaps from step 1:** a held-out split the fuzzer cannot cross, a sealed tier and confirmation on
   fresh streams and fresh model seeds are built (step 2b). **A loop that learns** is built (step 2c): the candidate
   trains continuously and the judge adopts confirmed checkpoints; on digit-column tasks 0..99 the D = 8 hybrid beats
   the best baseline on sealed held-out pairs in every seed of two pre-registered designs, exactly in the circuit.
   Still open: **proofs of the step-2c program** (4.75 M gates; not attempted), **the adoption write inside a proof**
   (ledger only), the rest of the task (about 40% of held-out pairs are still wrong), and a run that is blind for the
   circuit backend after step 2c's exactness fix (the gains' domain).
3. **Filesystem in the circuit**, files as state, replacing the buffer.
4. **Real tools and task mix** on the integer model.

## Design cautions

- **What is learned.** Training on a tool's output teaches the model to imitate a tool that already runs exactly in its
  weights. Useful targets: when to call a tool, how to compose calls, answering without the tool (sleep). The fuzzer
  should draw those tasks, not only raw tool inputs.
- **Distribution.** The model learns the fuzzer's distribution. A versioned fuzzer makes that choice explicit; check
  against real use.
- **What "verifiable" covers.** The proof shows a label is what the compiled tool computed, not that the tool meets
  its specification; that rests on the tools' differential tests and fuzzing, as the paper's lowering does.
- **Correct data is not improvement.** Forgetting and drift still happen; hence the candidate copy and the outside
  judge. Exactness holds only while the state stays in the trainer's declared domain (`reglu_learn.md`); the `dom`
  counter is part of the proved state and must stay 0.
- **Cost.** Proving the loop is far costlier than running it: prove short stretches end to end, replay the rest
  exactly.

## Step 1: built

One ReGLU program (`tfs/selftrain.py`) runs the whole tiny loop. Each tick it fuzzes a calc task, computes the answer,
writes the example into a buffer in the state, and takes one training step of the PR #411 block on the example the
previous tick wrote. The step updates a candidate copy of the weights. A frozen judge outside the circuit
(`tfs/selftrain_judge.py`) decides between rounds whether to adopt the candidate. Code: `tfs/selftrain.py` (circuit,
reference loop), `tfs/selftrain_judge.py` (judge, ledger), `tfs/selftrain_eval.py` (runs, export for the prover),
`examples/selftrain_fuzz.tern` (the fuzzer, tool and serializer again, in tern), `tests/test_verified_selftrain.py`.
Results: `docs/results/verified_selftrain/`.

### What one tick computes

| Stage | In gates | Gates |
|---|---|---:|
| fuzz (v1) | u = lowbias32(prng_key(FUZZ_SEED, n + inst·2²⁰)) mod 2¹⁶; a = u mod 3, b = ⌊u/3⌋ mod 3, op = ⌊u/9⌋ mod 2 (add / sub); for sub, a and b are ordered so that a ≥ b | 2,017 |
| tool | reads the three tokens: sub = [op token = SUB]; r = sub ? a − b : a + b; `assume(r, 0, 4)`: calc's response must be one digit, else `dom` counts it | 13 |
| buffer | tok = [a, OP, b], tgt = [OP, b, r] into the state's batch slot; n + 1; phase + 1 mod R | 12 |
| select | base = (phase = 0) ? cur : cand: the round's reset of the candidate to the current weights | 686 |
| train | `tfs/reglu_block.step_fn` unchanged (schedule, forward, loss, backward, 7 trit updates, SR rule) on base and the buffer | 1,001,428 |
| commit | cand′ = full ? trained : base (`full` is 0 only in S₀, whose buffer is empty); cur′ = cur | 682 |

The tool is **a minimal exact add/sub circuit with calc's semantics** (`tfs/calc.py` `respond`) for single-digit
operands with a one-digit answer. It is not a lowering of `examples/wire/calc_net.tern`. The reference tool *is*
`calc.respond`, so the circuit is checked against calc's spec on every tick. The fuzzer's constants (FUZZ_VERSION = 1)
are gate constants, so they are part of the program hash.

**Model.** The PR #411 block with V = 7 (digits 0–4, ADD, SUB), D = 4, H = 2, F = 4 and T = 3, and the schedule
`steps = 200, warmup = 8`. Every other setting is the `HP` default. One window per step: input a OP b, targets OP b r,
so the answer is the target at position 2.

**State** (693 int64 values): n, phase, full, inst (the fuzz stream), `dom`, the buffer, and two full trainer states
`cand.*` and `cur.*` (weights, accumulators, normalizers, SR state, step counter). **Program**: 1,004,838 gates
(affine 227,734 / relu 390,707 / constant product 332,786 / product 53,611), 3.42 M edges, all of them in the next
state's cone. wire_stark id `d0c1b7f48df2311a…`. Build 12.8 s, 850 MB. One C-executor tick takes 6.7–6.9 ms.

**Rounds.** R = 8 ticks. At phase 0 the circuit resets the candidate to the current copy and then trains, so a round is
8 training steps from the current weights (7 in round 0). At the end of a round the host reads every instance's state.
The judge scores the candidates against the current weights. On a win the host writes `cur.*` := instance 0's
`cand.*` into every instance's state. **That write is the only host action.** It is logged in a hash-chained ledger
with the hash of the new weights, and `test_adoption_and_reset` checks that it touches only `cur.*`.

**Why phases are not separate ticks.** The task suggested phases on a step counter: fuzz on one tick, the tool on the
next, then the buffer, then the training step. Every tick evaluates, and has to prove, the whole program whatever the
phase, so separate phases would multiply the prover's work by the number of phases at the same gate count. The loop is
pipelined instead. Tick k trains on the buffer tick k − 1 wrote and fuzzes the buffer tick k + 1 trains on. Any chain
of two or more proved ticks therefore covers fuzz → tool → buffer → update end to end. The phase counter only drives the
round's candidate reset.

### Exactness

The reference loop (`RefInstance`) composes `fuzz`, `calc.respond`, `serialize` and `intref_trainstep.Trainer.step`.
It deep-copies the Trainer for the candidate reset and the adoption. Every state value of every instance is compared
with it after every tick, and again after every judge write.

| Run | Result |
|---|---|
| model seed 0, fuzz streams 0–4, 100 rounds × 8 ticks (`loop.json`) | **4,000 / 4,000** ticks equal in all 693 values, 18 adoption writes mirrored, `dom` = 0 throughout |
| model seed 1, fuzz streams 0–2, 20 rounds (`loop_model_seed1.json`) | **480 / 480**, 3 adoptions, `dom` = 0 |
| tests (a smaller block: F = 2, R = 3) | lockstep with the judge; adoption, then the reset; the buffer is the previous tick's fuzz → tool → serialize; a counter past its domain is counted in `dom` |
| fuzzer, tool and serializer in tern | the same examples as the Python spec (test: interpreted, 2 streams × 24 ticks; compiled checked by hand) |
| packed executor (the prover's) vs the flat one | equal on all 72 exported ticks |

**`dom` stayed 0** in every run: no trainer assumption, tool-answer bound or counter bound was violated.

### Proof of a chained stretch

`tfs/selftrain_eval.py export` writes the program and the states of 3 instances × 3 rounds. Each file covers one round
of one instance: 9 consecutive states with no host write between them. Widths were calibrated with
`reglu-calibrate --slack 4` on those 72 ticks: 0 failing gates, 1,192,991 gate rows and 893,048 range rows, 6 segments,
**2,623,488 padded rows** (#411's step: 2.49 M). The stretch proved is round 1 of instance 0, S₈ → S₁₁. S₈ is the state
just after round 0's adoption write. Its three ticks are phase 0 (reset, then a step on the example tick 7 wrote),
phase 1 and phase 2. Each tick fuzzes the next example.

| | 3 chained ticks |
|---|---|
| setup | 11.3 s, 1.95 GB peak RSS |
| prove | **96.2 / 96.1 / 96.7 s** per tick on 2 threads (main commitments 12.5 s, gate segments 36.9 + 9.3 s, range 31.0 s, table 6.4 s); 289 s in all; **4.22 GB** peak RSS (5.59 GB footprint) |
| proofs | **1,897,676 bytes** per tick, 5,693,028 in all |
| verify the chain | **0.37 s**, 206 MB: `ACCEPT: program d0c1b7f48df2311a (3 ticks, 5693028 proof bytes) maps S_0 604fb193251d97fd to S_T 924c3fdf692be464` |
| final state with one candidate weight + 1 | REJECT: the final state is not the last proved state |
| round 0's S₀ as the initial state; ticks 0 and 1 swapped; tick 1 missing | REJECT (input commitment ≠ previous state) |
| **a host write inside the stretch**: S₉'s buffer replaced by another valid example (2 − 0 = 2 for the fuzzer's 2 − 1 = 1). That tick is honestly proved from the edited state (119.9 s; alone it verifies: ACCEPT, `5a72cef2… → 1996fcd4…`) | chained after tick 0: **REJECT: tick 1: its input state is not the previous state** (`5a72cef22d5db733 != f561e9e329604b8b`) |

The statement of the chain: *the program with hash H (fuzzer v1, the calc circuit, the serializer, the training step)
under widths H_w takes the committed S₈ through three ticks to the committed S₁₁*. Each tick's example was drawn by the
fuzzer from (n, inst), labelled by the compiled tool, written to the buffer, and consumed by the next tick's training
step on the candidate. The host could not have edited any of it without breaking the chain. A label-only edit (S₉'s
answer 1 → 2) could not even be proved alone: it leaves the calibrated widths in 40 places, so its proof does not
verify. That limits completeness, not soundness. Recalibrated on it, the edited tick would prove alone and still not
chain. Numbers: `docs/results/verified_selftrain/proof.json`.

### Did it learn? The judge's log

Model seed 0, 5 instances (fuzz streams 0–4), 100 rounds. The judge's set is the fuzzer's whole support: the 15 tasks,
scored by the integer model's own loss on the answer token (`intref_train.forward`, exact, Q16) and by argmax accuracy.
Gain per instance = loss(cur) − loss(cand_s). The rule is to adopt only if mean(gain) − 2 · sem(gain) > 0 over the 5
instances **and** instance 0's gain is positive. The weights adopted are instance 0's candidate, fixed in advance and not
the best of the five, so no candidate is selected on the judge's set. The judge's SHA-256 is pinned at the start and
checked every round (`0170fa4e…`, in every ledger entry).

| | start | end (after 100 rounds) | for reference |
|---|---:|---:|---:|
| answer loss, nats per task | 6.65 | **2.88** | uniform over 7 tokens 1.95; the answers' marginal 1.51 |
| answer accuracy | 5 / 15 | **5 / 15** | always "the most common answer": 4 / 15 |
| adoptions | | **18 of 100 rounds** (9 in rounds 0–49, 9 in 50–66, none after 66) | |
| current step counter | 0 | 143 (of 3,995 candidate steps taken across the 5 instances) | |

The ledger has 100 entries in a hash chain (`ledger_ok`, head `251ea71e…`). Each entry holds the current and candidate
scores, the gains, the bar 2·sem, the decision and, on adoption, the hash of the new current weights. 51 of the 100
rounds had a positive mean gain. 33 of those were rejected, within seed noise or because instance 0 did not improve,
and 18 were adopted. Rounds 67–99 all failed: the loss had plateaued.

**Honest reading: a null on the arithmetic.** The measurable improvement is real and beyond the judge's seed noise:
held-out answer loss fell from 6.65 to 2.88 nats in 18 kept rounds. But it is mostly the training step undoing an
overconfident random initialization. The end state is still worse than a uniform guess (1.95 nats). Accuracy never
moved past 5 / 15. The final predictions on the 15 tasks (`2 1 2 2 1 2 2 1 3 2 2 1 2 1 3`) follow b, not a OP b.
Model seed 1 is the same: 4.02 → 2.68 nats over 20 rounds, 3 adoptions, 3 / 15 at the end. A one-layer, D = 4 block
trained on 8-step rounds of one window each does not learn single-digit addition here. The loop, its exactness and its
proof do not depend on that. Neither does the judge, which kept only the rounds that beat noise.

### What is and isn't shown

Shown:

- one fixed ReGLU program in which a fuzzer, a calc-semantics tool, a serializer and the full PR #411 training step on
  a candidate weight copy run every tick, with no host write between rounds;
- exact to the bit against a reference loop composed from calc's spec and `intref_trainstep.Trainer` over 4,480
  ticks, two model seeds and 5 fuzz streams, including the judge's 21 adoption writes; `dom` = 0 throughout;
- a STARK proof of 3 chained ticks (fuzz → tool → buffer → update), state commitments linking them. A host write
  inside the stretch, a wrong final state, a wrong start, swapped or missing ticks are all rejected;
- a frozen, hash-pinned judge outside the circuit whose only action, the adoption write, is logged in a hash chain.

Not shown:

- **learning the task**: the loss improvement is calibration, not arithmetic (above);
- **a held-out split**: the judge's 15 tasks are the training distribution's whole support. The circuit never sees
  the judge, but nothing here tests generalization to unseen tasks. rsi.md's two-tier judge (a sealed test set) and
  confirmation on fresh seeds are not built;
- **the judge or the adoption in the proof**: the proof covers ticks inside a round. The host's write between rounds
  is outside it, and only the ledger records it. A proof of a whole run would chain the rounds' proofs with the
  logged writes between them;
- **calc_net itself**: the tool is a 13-gate add/sub with calc's semantics on one digit, not the compiled calculator
  net. Its domain bound is enforced through `dom`, and the fuzzer never leaves it;
- **longer stretches and other runs under the same widths**: 3 ticks were proved. Widths calibrated with slack 4 on
  72 ticks did not cover a mislabelled tick, and may not cover other honest ones;
- **cost at scale**: proving takes ~97 s and 4.2 GB per tick, against ~7 ms to run one. Steps 2–4 (the hybrid's
  trainer, the filesystem, real tools) are not started here.

### Reproduce

```sh
export TERN_NO_GPU=1 TERN_THREADS=2
uv run pytest -q -n 2 tests/test_verified_selftrain.py
uv run python -m tfs.selftrain_eval loop --inst 5 --rounds 100 --out docs/results/verified_selftrain/loop.json
uv run python -m tfs.selftrain_eval loop --inst 3 --rounds 20 --model-seed 1 --out docs/results/verified_selftrain/loop_model_seed1.json
uv run python -m tern examples/selftrain_fuzz.tern 0 8           # the first 8 examples of stream 0, in tern
uv run python -m tfs.selftrain_eval export --inst 3 --rounds 3 --out build/selftrain/st
cd wire_stark && cargo build --release && cd ../build/selftrain && W=../../wire_stark/target/release/wire_stark
$W reglu-calibrate st.rprog st/r*_i*.states --out st.widths --slack 4
$W reglu-setup st.rprog st.widths --out st.setup
WIRE_STARK_THREADS=2 $W reglu-prove st.rprog st.widths st.setup st/r1_i0.states --from 0 --to 3 --dir proof
$W reglu-verify st.rprog st.widths st.setup proof/tick_000{0,1,2}.proof --initial st/r1_i0.states:0 --final st/r1_i0.states:3
WIRE_STARK_THREADS=2 $W reglu-prove st.rprog st.widths st.setup st/hostwrite.states --from 0 --to 1 --dir hw
$W reglu-verify st.rprog st.widths st.setup proof/tick_0000.proof hw/tick_0000.proof \
   --initial st/r1_i0.states:0 --final st/hostwrite.states:1                     # REJECT: the chain breaks
```

## Step 2b: the hybrid in the loop

Step 1's loop with **the integer hybrid's training step** (PR #413, `tfs/reglu_hybrid.py`) in place of #411's block,
at a shape found to learn, on a wider calc task set with a split the fuzzer never crosses, and a two-tier judge. Code:
`tfs/selftrain2_spec.py` (tasks, split, fuzzer v2, tool, serializer, baselines), `tfs/selftrain2.py` (the circuit and
the reference loop), `tfs/selftrain2_judge.py`, `tfs/selftrain2_eval.py` (lockstep, run, compare, export),
`examples/selftrain2_fuzz.tern` (split, fuzzer and tool in tern), `scripts/research_selftrain2/` (the sweep and the
analysis), `tests/test_selftrain2.py`. Results: `docs/results/verified_selftrain/step2b/`.

### Pre-registration

Written and committed after the exploratory sweep and one tuning run (both below, dev only), **before** the final
loop runs and before any sealed score was computed for any trained model.

**Tasks and split.** a OP b with a, b ∈ 0..K−1, OP add or sub (sub: a ≥ b). Every task is ranked by
SHA-256(`selftrain-v2-split:K:a:op:b`). The first round(0.15 n) are DEV, the next as many SEALED, the rest TRAIN.
At K = 16: 392 tasks, **274 TRAIN, 59 DEV, 59 SEALED** (split SHA-256 `fe74e6ad…`). Fuzzer v2 draws
TRAIN[u mod 274], u = lowbias32(prng_key(FUZZ_SEED, n + inst·2²⁰)) mod 2¹⁶. It never draws a dev or sealed task. Tokens:
one per value 0..30, ADD = 31, SUB = 32 (V = 33). Window tok = [a, OP, b], tgt = [OP, b, r]. The answer is the target
at position 2. Held-out pairs are held out as pairs: their operands all occur in TRAIN tasks.

**Shape choice criterion.** Among the shapes swept (one layer, H = 2, T = 3, every `Trainer` option at its default),
take the smallest by gate count whose dev accuracy over 4 sweep seeds is clearly above the best dev baseline (3 / 59),
and which fits this Mac's build and proof budget. One reading of "clearly" is mean − 2·sem above the best baseline.
On that reading K16 D4 F2 also qualifies (mean 5.5 over its 2 seeds), but its margin is under 3 tasks, so the choice
is **K = 16, D = 4, F = 4**: 7, 5, 15, 9 / 59 over 4 seeds, mean 9.0, a 2-sem lower bound of 4.7. It is 2.02 M gates,
1.14× D4 F2. The D = 8 shapes learn more (D8 F4: 13, 11, 15, 10 / 59), but D8 F4 is 3.58 M gates. By step 1's
proof cost (4.2 GB per 1 M gates) its proof does not fit in 24 GB beside the shared load.

**The loop.** R = 2000 ticks per round. The candidate's schedule is steps = 40000 with warmup = 2000, so it keeps its
step counter across adoptions. 3 selection instances (fuzz streams 0, 1, 2) and 40 rounds. In the tuning run (model
seed 0), rounds of 250 and 1000 ticks stalled: no round won after the second adoption. At 2000 ticks, 10 of 25 rounds
were adopted, cur.t reached 20,000 and dev reached 11 / 59, still improving.

**Judge** (`selftrain2_judge.py`, pinned by SHA-256 with the split, checked every round). Selection: for each
instance, gain_s = dev_loss(cur) − dev_loss(cand_s), the answer loss in Q16 summed over the 59 dev tasks. Pass if
mean − 2·sem > 0 and gain₀ > 0. **Confirmation on fresh seeds**: on a pass, the same round is run from cur on 2 fresh
fuzz streams (1024 + 2·round + c) that are never selection streams. Adopt instance 0's candidate only if both
confirmation gains are > 0. The sealed set is scored every 10 rounds into the run log and never passed to the
decision functions.

**Final runs**: fresh model seeds **10, 11, 12**, not used by the sweep (0–3) or the tuning (0), in the circuit.
**Metrics**: the final current weights' SEALED answer accuracy and answer loss, against the sealed baselines: uniform
1.79 / 59 (3.50 nats), the TRAIN answers' majority 1 / 59 (3.36 nats), copy-the-second-operand 5 / 59 and
copy-the-first-operand 7 / 59. Intervals: Wilson 95% per seed (59 tasks) and pooled (177 trials, not independent
across seeds), and a t interval over the seeds' accuracies. **Criterion** (`scripts/research_selftrain2/analyze.py`):
the model learned to generalize if (1) every seed's sealed accuracy is above the best sealed baseline (7 / 59), (2) the
pooled Wilson lower bound is above 7 / 59, and (3) the mean sealed loss is below uniform. Any other outcome is
reported as it is.

**Exactness**: the reference backend runs the same loop for seeds 10 and 11, and every per-round state hash (3
selection instances and the confirmation instances) must match the circuit's. A lockstep run compares every state
after every tick and every host write, at the final shape, for model seeds 0 and 1.

### The sweep, outside the circuit

`scripts/research_selftrain2/sweep.py` runs `intref_hybrid.Trainer`, the spec the circuit is exact to, on fuzzer v2's
TRAIN stream with no judge and no rounds. It scores TRAIN and DEV only, never the sealed set. One window per step.
Dev answer accuracy at the end, per seed (`docs/results/verified_selftrain/step2b/sweep*.json`):

| K (tasks, dev) | shapes, steps | train acc | dev acc | best dev baseline |
|---|---|---|---|---|
| 4, 5, 8 (32–100, 4–15) | D 4 / 8 / 16 × F 2 / 4, 1k and 4k steps, 3 seeds | up to 28 / 28 at K = 5, D = 16 | at or below chance in all 54 runs | 1 / 4, 2 / 6, 2 / 15 |
| 5 and 8 | D8 F2 / F4, 40k steps, lr ×1 / ×4, 2 seeds | 24–28 / 28 (K5), 33–65 / 70 (K8) | 0–1 / 6, 0–3 / 15; dev loss 4–8 nats | 2 / 6, 2 / 15 |
| 10 (155, 23) | D8 F4, 40k steps, 2 seeds × lr ×1 / ×4 | 60–91 / 109 | 1–5 / 23 | 4 / 23 |
| **16 (392, 59)** | D4 F2, 40k steps | 55, 65 / 274 | **5, 6** / 59 (2.5 nats) | 3 / 59 (uniform 3.50 nats) |
| | **D4 F4**, 40k steps, 4 seeds | 70–101 / 274 | **7, 5, 15, 9** / 59 (2.18–2.40 nats) | |
| | D8 F2, 40k steps | 81, 110 / 274 | 12, 12 / 59 | |
| | D8 F4, 40k steps, 4 seeds | 119–137 / 274 | 13, 11, 15, 10 / 59 (1.82–2.02 nats) | |

The small task sets are **memorized, not generalized**. At K ≤ 10 the model fits most TRAIN tasks and stays at or
below chance on held-out pairs, and its dev loss rises as train accuracy rises. Generalization appears only at K = 16,
where 274 training tasks are more than these shapes memorize in 40k steps: dev accuracy is 3–5× the best dev baseline
and dev loss is 1–1.7 nats below uniform. Two runs of the same seed gave the same numbers, as exactness says they must.

### Exactness

| Check | Result |
|---|---|
| lockstep at the final shape (`lockstep.json`): every state of every instance after every tick, and after every host write; 4 rounds × 3 instances × 2000 ticks per model seed, plus confirmation instances; writes on judge passes and forced on others | model seed 0: **30,012 / 30,012** ticks equal in all 1,623 values; seed 1: **32,013 / 32,013**; 6 adoption writes, 14,007 confirmation ticks; `dom` = 0 |
| the final runs, reference backend vs circuit, per-round SHA-256 of every instance's whole state (`compare_s1{0,1}.json`) | seed 10: 40 rounds, 120 state hashes equal, same ledger head; seed 11: 40 rounds, **138** hashes equal (9 rounds with confirmations), same ledger head. 516,018 circuit ticks behind them |
| tests (`tests/test_selftrain2.py`; a smaller loop: K = 3, D = 4, F = 2, R = 3) | lockstep through confirmations and writes; the buffer is the previous tick's fuzz → tool → serialize; adoption touches only `cur.*`; the loop counter past its domain is counted in `dom`; the split is disjoint and fuzzer v2 never draws a dev or sealed task; the tern reference prints the spec's examples (K = 5, 16) |
| the split, fuzzer, tool and serializer in tern (`examples/selftrain2_fuzz.tern`, SHA-256 ranking by `import sha256`) | the same examples as the Python spec |
| `dom` | 0 in every run: 784,032 ticks of the final runs plus the lockstep |

**Program.** K = 16, D = 4, H = 2, F = 4, T = 3, R = 2000: **2,022,175 gates** (affine 574,983 / relu 732,915 /
constant product 587,706 / product 126,571), 6.58 M edges, every gate in the next state's cone. By stage: fuzz 2,574,
tool 13, buffer 12, select 1,616, the hybrid's step 2,016,348 (forward 131,079, loss 89,712, backward 794,774, clip
26,300, srm rule 972,625), commit 1,612. State: **1,623 values** (two hybrid trainer states of 806 values, the
counters, the buffer). Program SHA-256 `727876893cd46ce9…`. Build 18–26 s, about 1 GB. One C-executor tick takes
8.3 ms on a quiet machine and 13–20 ms beside the other runs. Only new files were added (and this doc), so the
programs of #411, #413, #414 and the shipped toy are unchanged.

### Did it learn? The pre-registered result

Three fresh model seeds, 40 rounds each, in the circuit, 3,300–3,600 s per run
(`final_circuit_s1{0,1,2}.json`, `final_summary.json`):

| model seed | rounds passing selection | adopted (rounds) | confirmation vetoes | cur.t | train | dev | **sealed** |
|---|---:|---|---:|---:|---:|---:|---:|
| 10 | 0 / 40 | **0** | 0 | 0 | 9 / 274 | 2 / 59, 3.78 nats | **1 / 59**, 3.74 nats |
| 11 | 9 / 40 | 6 (0, 1, 2, 6, 25, 37) | 3 | 11,999 | 41 / 274 | 4 / 59, 2.73 nats | **9 / 59**, 2.58 nats |
| 12 | 7 / 40 | 5 (3, 4, 5, 6, 8) | 2 | 10,000 | 47 / 274 | 3 / 59, 2.81 nats | **2 / 59**, 2.89 nats |

Sealed baselines: uniform 1.79 / 59 (3.50 nats), majority 1 / 59 (3.36 nats), copy-b 5 / 59, **copy-a 7 / 59**.

| criterion (pre-registered) | result |
|---|---|
| every seed's sealed accuracy > 7 / 59 | **no**: 1, 9, 2 |
| pooled Wilson 95% lower bound > 7 / 59 (11.9%) | **no**: 12 / 177 = 6.8%, [3.9%, 11.5%] |
| mean sealed loss < uniform (3.50 nats) | yes: 3.07 nats, but the t interval over 3 seeds is [1.58, 4.57] |
| **met** | **no** |

**The loop did not learn to generalize.** The cause is the loop, not the model or the circuit. The same shape reaches
5–15 / 59 dev in 40k plain steps, and the loop's adopted weights stopped at 10k–12k steps, and at 0 steps for
seed 10. The judge's greedy rule stalls:

- **Seed 10 never left its initialization.** Every round restarts the candidate from cur at t = 0, and the first
  2000 steps of warmup raise the dev loss: all 120 candidates scored 3.79–4.13 nats, against 3.78 for the initial weights before the generalizing phase
  the sweep saw after ~10k steps. A rule that keeps only rounds that win on dev cannot cross that hump. 0 of 40
  rounds had a positive mean gain.
- **Seeds 11 and 12 stalled near 10k steps.** From round 10 on, the candidates' dev gains ran from −1.5 M to +0.68 M
  (seed 11) and from −3.5 M to +0.58 M (seed 12), Q16 summed over the 59 tasks: a 2000-step round at the schedule's
  high lr moves the dev loss more than it improves it. 25 and 16 rounds had a positive mean gain, but most fell within
  2·sem. The fresh-stream confirmation vetoed 3 and 2 of the selected rounds, which is its job. Seed 12 adopted
  nothing after round 8.
- The tuning run (seed 0, 25 rounds) had progressed: 10 adoptions, dev 11 / 59. That was seed luck, and the
  pre-registered fresh seeds show it.

What did hold: the judge kept nothing that hurt dev. Seed 11's sealed accuracy, 9 / 59 (2.58 nats, against
2 / 59 and 3.79 at the start), is above every baseline, but one seed in three is not the pre-registered claim. Its
dev score fell from 7 / 59 to 4 / 59 while its dev loss improved: the judge selects on loss, not on accuracy. For
the next attempt, untested here: rounds that continue the candidate's own trajectory, not restart it, and are judged
at checkpoints; or an lr schedule that is short within a round; or a judge on a lower-variance score, such as more
dev tasks or a smoothed loss.

### Proof of a chained stretch

`selftrain2_eval.py export` (model seed 0) runs round 0 of 3 instances with the judge between rounds, then 12 ticks
of round 1. The judge adopted round 0, so round 1 starts from the host's write. Widths were calibrated with
`reglu-calibrate --slack 4` on 75 ticks: the last 13 of round 0 and the first 12 of round 1, for each instance. That
gave 0 failing gates, 2,263,571 gate rows, 1,524,930 range rows and 8 segments, **4,198,400 padded rows** (step 1:
2.62 M). The stretch proved is round 1 of instance 0, S₀ → S₃. S₀ is the state just after the adoption write. Tick 0
is phase 0: reset cand := cur, then a step of the hybrid on the example the last tick of round 0 wrote. Ticks 1 and 2
follow, and each tick fuzzes the next example. Before proving, the estimate from #411's 10 M-row tick (5.3 GB RSS)
and step 1 was 5–6.5 GB. The prover ran under a watchdog that would stop it below 25% free memory. Free memory stayed
at 33% or more. Numbers: `docs/results/verified_selftrain/step2b/proof.json`.

| | 3 chained ticks |
|---|---|
| program | 2,022,175 gates, program id `af05da2e556ea194`, widths `e8f6d9d6…` |
| setup | 17.8 s, 2.4 GB |
| prove | **152.5 / 151.2 / 152.0 s** per tick on 2 threads (main commitments 20.1 s, gate segments 35.7 + 35.1 + 9.0 s, range 30.9 + 15.0 s, table 6.0 s); 456 s in all; **4.53 GB** max RSS (5.76 GB footprint) |
| proofs | **2,782,284 bytes** per tick, 8,346,852 in all |
| verify the chain | **0.64 s**, 400 MB: `ACCEPT: program af05da2e556ea194 (3 ticks, 8346852 proof bytes) maps S_0 d13c89ff575669da to S_T 301023c77e72258f` |
| S₃ with one candidate weight + 1 as the final state | REJECT: the final state is not the last proved state |
| round 0's state as the initial state; ticks 0 and 1 swapped; tick 1 missing | REJECT (input commitment ≠ previous state) |
| **a host write inside the stretch**: S₁'s buffer replaced by another TRAIN example (1 + 10 = 11 for the fuzzer's 9 + 0 = 9), and the honest tick from there proved (152.5 s) | chained after tick 0: **REJECT: tick 1: its input state is not the previous state** (`4caa0f5128224430 != 33b8081a5ce828a1`) |

The edited tick's proof does not verify even alone (`the LogUp sums of the segments do not balance`). The prover
reported its constraints satisfied, so the likely cause is the same as step 1's label-only edit: the edited example
takes some value outside the widths calibrated on the honest ticks, and the range lookup misses. That limits
completeness for inputs the calibration never saw. It does not touch soundness, and the chain rejects the edit at the
state commitment regardless.

The statement of the chain is the same as step 1's, with the hybrid: *the program with hash H (fuzzer v2 with the
TRAIN list as constants, the calc-semantics tool, the serializer, the integer hybrid's training step on the
candidate) under widths H_w takes the committed S₀ through three ticks to the committed S₃.*

### What is and isn't shown

Shown:

- the integer hybrid's complete training step (#413: ternary K / V attention, the triadic FFN, the hybrid's error
  quantizers, clipping, the `srm` rule) running inside the self-training loop as one fixed ReGLU program, with fuzzer
  v2, the tool, the buffer, the candidate copy and its round reset, at K = 16, D = 4, F = 4 (2.02 M gates);
- exact to the bit against the reference loop composed from calc's spec and `intref_hybrid.Trainer`: 62,025 ticks
  compared value by value (2 model seeds, through 6 adoption writes and the confirmation instances), and 80 rounds
  of the final runs compared by state hash (258 hashes over 516k circuit ticks). `dom` = 0 throughout;
- a held-out test of generalization: a TRAIN / DEV / SEALED split by hash, which the fuzzer cannot cross (in its
  program hash). In the spec sweep, the hybrid at this shape generalizes to unseen operand pairs (7, 5, 15, 9 / 59 dev
  over 4 seeds, against a best baseline of 3), at K = 16 only. At K ≤ 10 it memorizes;
- a two-tier, hash-pinned judge with confirmation on fresh fuzz streams. The sealed tier is never read by the
  decision. The pre-registered final runs were on fresh model seeds;
- a STARK proof of 3 chained ticks of the new loop (152 s and 4.5 GB per tick). A host write inside the stretch, a
  wrong final state, a wrong start, swapped or missing ticks are all rejected.

Not shown:

- **that the loop learns the task**: the pre-registered criterion failed. Sealed accuracy was 1, 9, 2 / 59 against
  a best baseline of 7. The judge's restart-from-cur rounds stall: at initialization (seed 10, 0 adoptions) or near
  10k steps (seeds 11, 12). The model can generalize at this shape (the sweep), but this loop does not get it there;
- **the judge or the adoption in the proof**: unchanged from step 1, the write between rounds is in the ledger only;
- **calc_net itself**: the tool is a 13-gate add/sub with calc's semantics on 0..15, checked against `calc.respond`;
- **larger shapes in the proof**: D8 F4 (3.58 M gates) learns more in the sweep but was not built into a proof here;
- **more than one layer, B > 1, masked targets**: as in #413.

### Reproduce

```sh
export PYTHONPATH=. TERN_NO_GPU=1 TERN_THREADS=2
uv run pytest -q -n 2 tests/test_selftrain2.py
uv run python scripts/research_selftrain2/sweep.py --K 16 --D 4 --F 4 --steps 40000 --seeds 4 --out sweep.json
A="--K 16 --D 4 --F 4 --R 2000 --steps 40000 --warmup 2000 --rounds 40"
uv run python -m tfs.selftrain2_eval lockstep $A --rounds 4 --model-seeds 0,1 --out lockstep.json
uv run python -m tfs.selftrain2_eval run --backend circuit $A --model-seed 10 --out final_circuit_s10.json   # 11, 12
uv run python -m tfs.selftrain2_eval run --backend ref $A --model-seed 10 --out final_ref_s10.json           # 11
uv run python -m tfs.selftrain2_eval compare final_ref_s10.json final_circuit_s10.json
uv run python scripts/research_selftrain2/analyze.py final_circuit_s1{0,1,2}.json
uv run python -m tern examples/selftrain2_fuzz.tern 16 0 8        # the first 8 examples of stream 0, in tern
uv run python -m tfs.selftrain2_eval export $A --model-seed 0 --window 12 --out build/st2/ex/st
cd build/st2/ex && W=../../../wire_stark/target/release/wire_stark
$W reglu-calibrate st.rprog st/r*_i*.states --out st.widths --slack 4
$W reglu-setup st.rprog st.widths --out st.setup
WIRE_STARK_THREADS=2 $W reglu-prove st.rprog st.widths st.setup st/r1_i0.states --from 0 --to 3 --dir proof
$W reglu-verify st.rprog st.widths st.setup proof/tick_000{0,1,2}.proof --initial st/r1_i0.states:0 --final st/r1_i0.states:3
```

## Step 2c: a loop that learns

Step 2b's null had two causes: the loop (every round restarted the candidate from the current weights, so the judge
saw only 2000-step trajectories, which never crossed the early hump in the dev loss) and the model (at D = 4 with one
token per number, plain training reached only 5–15 / 59 dev). Step 2c changes both: the candidate trains
continuously and the judge ratchets the current weights up to its checkpoints, and the task is written in digit tokens
whose every column reads the same relative positions, so a one-layer D = 8 hybrid can learn addition and subtraction
with carries from 0..99 and generalize to held-out pairs. Proving is out of scope: no wire_stark runs here. Code:
`tfs/selftrain3_spec.py` (tasks, split, fuzzer v3, formats, baselines), `tfs/selftrain3.py` (the circuit and the
reference loop), `tfs/selftrain3_judge.py`, `tfs/selftrain3_eval.py` (run, compare, lockstep),
`examples/selftrain3_fuzz.tern` (split, fuzzer, tool and serializer in tern), `scripts/research_selftrain3/` (sweep,
analysis), `tests/test_selftrain3.py`. Results: `docs/results/verified_selftrain/step2c/`.

### The design change: a persistent candidate, judged at checkpoints

The circuit holds two weight copies, as before: `cand` and `cur`. Per tick, with no host write: fuzz v3 draws a TRAIN
task, the tool computes the answer, the serializer writes the window into the buffer, and the hybrid's training step
updates `cand` on the window the previous tick wrote. `cur` passes through unchanged. There is no round reset: the
step-2b `phase` counter and `select(phase = 0, cur, cand)` are gone, so `cand` is one uninterrupted training run of the
model seed on fuzz stream 0, bit for bit what `intref_hybrid.Trainer` computes on that stream.

Every R = 2000 ticks the host reads the state and the frozen judge (`selftrain3_judge.py`, SHA-256 pinned with the
split and checked every round) compares the checkpoint `cand` with `cur` on DEV:

- **Selection, paired over the dev tasks.** Per dev task, d_i = ok_i(cand) − ok_i(cur) ∈ {−1, 0, 1}, the exact match
  of the whole answer. Pass if mean(d) − 2·sem(d) > 0, sem over the 2258 dev tasks.
- **Confirmation on fresh seeds.** On a pass, two replicate trajectories start from `cur` (its whole trainer state:
  weights, momenta, step counter) on fresh fuzz streams 1024 + 2k, 1025 + 2k (k counts the replicate sets: one per
  adoption epoch). Each is trained exactly as many steps as `cand` has taken since `cur`, through the same circuit, and
  scored on dev. With G = (gain of cand, gains of the replicates) in exact matches over `cur`: adopt only if both
  replicate gains are > 0 and mean(G) − 2·sem(G) > 0. The replicates persist until the next adoption; they are
  ticked only when a confirmation needs them (lazily: their states are the same as if they ran beside `cand`).
- **The write.** On adoption the host writes `cur.* := cand.*`, the only host write, logged with the state hashes in
  the hash-chained ledger. The weights adopted are always `cand`'s, never a replicate's, and never a choice among past
  checkpoints: a checkpoint is judged once, when it is reached.

**Why the noise bar is over the dev tasks for selection, and over trajectories for confirmation.** rsi.md asks for
wins "beyond the spread over several seeds or data orders, fixed in advance", confirmed on fresh seeds. A checkpoint
is a fixed weight set, and whether it beats `cur` on the task distribution is uncertain only through which tasks are
in DEV: the paired per-task SEM measures exactly that, and with 2258 dev tasks the bar is about 2.5% of the set (it
was 56–65 tasks in the tuning run). It is not seed noise, and it is not used as such: whether *training from cur*
improves beyond data-order noise is what the replicates test, as step 2b's selection instances did, with the same
mean − 2 sem rule over three trajectories (step 2b: 3 selection streams, then 2 fresh). Here every trajectory but the
candidate is fresh, and the per-task bar is added on top. Neither bar was tuned on results: the 2-sem rule and the 2
replicates are step 2b's, carried over unchanged. A noise bar over eval sampling alone (dropping the replicates)
would be looser, and was not considered.

The tuning run (dev only, sweep model seed 0, 40k steps; `tune_ref_seed0.json`) shows the rule working: the first
7 rounds were adopted (dev 0 → 629 / 2258), rounds 7–9 passed selection but a replicate disagreed (gains 59, −75,
−49; 99, −10, 110; 68, 56, 299 with too wide a spread), round 11 was adopted at 943, round 13 at 1122, and the late
checkpoints that passed selection (1236 at round 16) were vetoed by both replicates. The run ended with `cur` at
1122 dev (step 28k) and the plain candidate at 1171 (step 40k).

### Number tokenization and format

Sweep in the Python spec (`scripts/research_selftrain3/sweep.py`: `intref_hybrid.Trainer` on fuzzer v3's TRAIN
stream, plain training, one window per step, every option at its default; scored on DEV and a 2000-task TRAIN sample,
never on SEALED). Tasks: a OP b with a, b ∈ 0..99, add or sub (a ≥ b): 15,050 tasks, 10,534 TRAIN / 2258 DEV / 2258
SEALED. At this size a D = 8 model (about 660 parameters) cannot memorize the training set, so what it gets right on
held-out pairs it has to compute: train and dev accuracy were within a few points of each other in every run below.
Every format is least significant digit first with the loss on the answer positions only (`mask = 1`: the targets
predicting operand digits are IGNORE, intref_hybrid's masked loss); the score is the exact match of every output
position (teacher forced, which equals greedy decoding's exact match).

| format | sequence (57 + 68 = 125) | V |
|---|---|---:|
| `lsb` | 7 5 + 8 6 → 5 2 1 | 12 |
| `msb` | 5 7 + 6 8 → 1 2 5 | 12 |
| `col` | + 7 8 5 · 5 6 2 · 1 (one column per digit: a_i b_i r_i) | 12 |
| `colc` | + 7 8 5 1 · 5 6 2 1 (each column's carry after its digit) | 12 |
| `colx` | + 7 8 5 +¹ · 5 6 2 +¹ (the carry token restates the op: +⁰ +¹ −⁰ −¹) | 14 |
| `colr` | colx with the result digits as their own tokens: + 7 8 =5 +¹ · 5 6 =2 +¹ | 24 |
| `colr2` | colr with b's digits as their own tokens too | 34 |

The step from `col` to `colr` is about what one attention layer can read. In `col` and `colc` the digits of a, b and
the answer are the same tokens and the op sits at a column-dependent offset, so a position cannot tell from its token
whether it is predicting an answer digit, and column 1 has to look farther back than column 0. In `colx` every
answer digit r_i is a function of (a_i, b_i, X_{i−1}) at fixed offsets (−1, 0, −2) and every carry token X_i of
(b_i, r_i, X_{i−1}), the same in every column. `colr` also gives the result digits their own tokens, so the position
predicting X_i knows it is a result position. Every token remains one readable unit: a digit, a result digit, or the op
with its carry. Dev exact match after the schedule (D = 8, F = 4, H = 2 unless noted; best simple baseline on dev:
no-carry, 921 / 2258):

| format, shape | steps | dev exact match per seed | mean |
|---|---|---|---:|
| `lsb`, `msb`; D 8 / 16 | 20k | 24–72 (8 runs) | |
| `col` D8 F4 H2 / F8 H2 / F4 H4 | 40k | 742, 273 / 931, 661 / 465, 571 | |
| `col` D16 F4 H4 | 40k | 1168, 1110 | 1139 |
| `colc` D8 F4 H2 / F8 H2 / F4 H4; D16 F4 H4 | 40k | 194, 721 / 486, 792 / 485, 298; 1199, 817 | |
| `colx` D8 F4 H2 | 40k | 624, 762, 365, 626 | 594 |
| **`colr` D8 F4 H2** | 40k | **1071, 1516, 1368, 1209, 1160, 1290, 843** (seeds 0–6) | **1208** |
| `colr` D8 F4 H2 | 80k | 1311, 1609, 965 (seeds 4–6; at 40k: 1160, 1290, 843) | 1295 |
| `colr` D8 F8 H2 | 40k | 1445, 1405, 1291 (seeds 4–6) | 1380 |
| `colr` D8 F4 H4; lr ×4 | 40k | 677, 914; 667, 717 | |
| `colr` D8 F4 H2, lr ×0.5 / ×2 | 40k | 953, 767, 874 / 821, 1422, 579 | |
| `colr` D16 F4 H2 | 40k | 1036, 1165, 1541 (seeds 4–6) | 1247 |
| `colr2` D8 F4 H2 | 40k | 681, 1117, 1017, 784, 1314, 1254, 1224 (seeds 0–6) | 1056 |

(`docs/results/verified_selftrain/step2c/sweep{1..7}.json`. Sweeps 1 and 2a drew tasks with a 24-bit draft of fuzz
v3's u, all later runs with the 32-bit draw below.) The orders `lsb` and `msb` stay near zero: one layer cannot
gather a column's operands from positions that move with the column. Per-digit columns learn, and the format matters
more than width: `colr` at D = 8 beats `col` and `colc` at D = 16. Seed spread is large (843–1516 at the chosen
shape), and dev accuracy moves by ±10% between checkpoints late in a run, which a checkpoint judge can use and a
single end-of-run number cannot. In a D8 F8 `colr` model with 1405 / 2258 dev, the carry tokens are 96% and 99%
right and the answer digits 84% (r₀) and 77% (r₁): what is left is the digit tables themselves.

**Shape.** D = 8, F = 4, H = 2, one layer, `colr`, mask = 1, every `Trainer` option at its default. F = 8 is a little
better but does not build: the lowering's interval bound for the codes' backward (`reglu_hybrid_parts.l2_bwd`'s
x̂·μ) passes 2⁶² at F = 8, although the spec's proof bounds it, and tightening it would touch the parts #413 and #416
share. D = 16 is no better on average and about 3× the gates. H = 4 at D = 8 (head width 2) is worse. In the loop
(the tuning runs on the reference backend, dev only, sweep seeds 0 and 1), 80k steps ended with `cur` at 1479 and
1408 dev, against 1122 at 40k (seed 0).

**The circuit at that shape.** 4,700,982 gates: fuzz 29,951 (the three 10,534-entry TRAIN tables), tool 10,
serialize 104, the hybrid's step 4.67 M (forward 452,216, loss 87,160, backward 2,270,098, clip 55,882, srm rule
1,800,269), commit 3,118. Build 21 s and 2.2 GB; one C-executor tick 32 ms beside three sweep workers. That is 2.3×
step 2b's program; the C executor runs it without change. (With the gains' domain widened after run 1, below:
4,752,041 gates.)

### Pre-registration

Written and committed after the sweeps and the tuning runs above (dev only), **before** the final runs and before any
sealed score of any trained model was computed. The only sealed numbers seen are the baselines' (fixed predictors).

**Tasks and split.** a OP b, a, b ∈ 0..99, OP add or sub (sub: a ≥ b): 15,050 tasks. Every task is ranked by
SHA-256(`selftrain-v3-split:100:a:op:b`); the first round(0.15 n) = 2258 are DEV, the next 2258 SEALED, the remaining
10,534 TRAIN (split SHA-256 `e61d6f22…`). Fuzzer v3: TRAIN[u mod 10,534], u = lowbias32(prng_key(FUZZ_SEED, n +
inst·2²⁰)), 32 bits (FUZZ_SEED = 0x5E1F7A11 + 3·2³²). It never draws a dev or sealed task. Held-out pairs are held out
as pairs; every digit pair, carry and op occurs in TRAIN.

**Format and shape.** `colr`: [X(op, 0), a₀, b₀, =r₀, X(op, c₀), a₁, b₁, =r₁, X(op, c₁)], T = 8, V = 24; the loss on
the 4 output positions only. One-layer integer hybrid D = 8, F = 4, H = 2, run seed 1, `Trainer` defaults, schedule
steps = 80,000, warmup = 4000 (the trainer's cosine). R = 2000 ticks per checkpoint, 40 checkpoints (80,000 ticks).
Score: exact match of all 4 output positions.

**Judge** (`selftrain3_judge.py` version 3, SHA-256 `c20058eb…`, pinned with the split and checked every round), as
described above: selection by the paired 2-sem bar over the 2258 dev tasks; confirmation by 2 fresh-stream replicates
from `cur`, each > 0 and the 3 trajectories' mean − 2·sem > 0; adopt `cand`. The sealed set is scored only in the
reports (every 5 rounds) and never passed to `select` or `confirm`.

**Final runs**: fresh model seeds **20, 21, 22** (the sweeps used 0–6, the tuning runs 0 and 1), in the circuit (C
executor), 3 in parallel.

**Metric and baselines.** The final `cur`'s SEALED exact-match count out of 2258. Sealed baselines: digitwise sum /
difference with no carry **929** (the best), the TRAIN answers' majority 10, copy-a 25, copy-b 23, uniform ≈ 0.

**Criterion** (`scripts/research_selftrain3/analyze.py`): the loop learned to generalize if (1) **every seed's** sealed
count is above 929, and (2) the **pooled** Wilson 95% lower bound (3 × 2258 trials) is above 929 / 2258 = 41.1%.
Reported beside it, not part of the criterion: Wilson intervals per seed, a t interval over the 3 seeds' accuracies
(the honest interval for seed variation: the pooled one treats the seeds' trials as independent), and the judge's
cost: the final candidate (= plain training of the same seed on the same stream for 80k steps, the outside-the-loop
run) scored on sealed against the final `cur`. Any other outcome is reported as it is.

**Exactness.** The reference backend runs the same loop for seeds 20 and 21: every per-round state hash (the
instance, and the replicates at every confirmation) and the ledger head must equal the circuit's. A lockstep run at
the final shape compares every state after every tick, replicate tick and host write, for model seeds 0 and 1.
`dom` = 0 throughout.

**Compute.** About 230k circuit ticks per seed (80k for the candidate, 130–150k for the replicates in the tuning
runs) at 30–40 ms: about 2–2.5 h wall with the 3 seeds in parallel, plus about 15 min per reference run.

### Run 1: the circuit left its domain, so it is not a result

The three pre-registered circuit runs (seeds 20, 21, 22, 80k ticks, program `90065688…`) did **not** stay exact:
`dom` ended at 28,946, 20,905 and 25,996, and their ledgers, adoptions and scores differ from the reference runs'
from round 25 (seed 20) and round 31 (seed 21) on. They are kept only as evidence of the failure
(`nonexact_circuit_s2{0,1,2}.json`, `nonexact_summary.json`, `nonexact_compare_s2{0,1}.json`), and **their scores are not
reported as results**.

**The first divergent tick and its cause.** `scripts/research_selftrain3/locate.py` starts the circuit from the
reference's state at a tick where both agree and steps them in lockstep. For seed 20, from tick 50,000, the first
differing state is tick 50,846, and only two values differ: `dom` (0 → 1) and `cand.gf.P[1]`, the final RMSNorm's gain,
which the spec makes 1,048,590 and the circuit 1,048,576. That is `tfs/reglu_hybrid.py`'s declared state domain for
gains, |g| ≤ 2²⁰ (16.0 real). The circuit clamped the gain there and counted it. A spec-only scan of each seed's
candidate trajectory (`domain_scan_g20_s2{0,1,2}.json`) finds the first value outside any declared bound at candidate
step 50,846, 62,950 and 51,919: always `gf.P`, nothing else first. The gain grows almost linearly through the whole
run (seed 20: 78k after 2000 steps, 1.04 M after 50k, 1.28 M after 80k), because the rule exempts gains from weight
decay (`gain_wd = 0`, the default). Before the exit, every per-round hash matched: seed 20 in rounds 0–24 (41 state
hashes, 6 adoptions), seed 21 in rounds 0–30 (59 hashes, 8 adoptions). The lockstep runs and the tests never reached
step 50k, and the reference backend computed no `dom`, so none of them could see it.

**Which side assumed what.** The 2²⁰ bound was #413's choice, taken from `intref_hybrid.Cfg`'s proofs ("gains |g| <
2⁴ real"). Those proofs bound the spec's int64 arithmetic for any D ≤ 1024. The trainer does not keep gains below
16: nothing clamps or decays them. So the spec relies on an assumption the trainer does not guarantee. At D = 8 the
spec's arithmetic stays exact far past it. Taking the proofs' own bounds with |g| ≤ 256 real (2²⁴): `lin`'s
a = (m ≪ 31)/(127 rms) ≤ √8 · 256 · 2²⁴/127 < 2²⁷, a·e < 2⁵⁶, the accumulator 127·8·√8·256·2²⁹ < 2⁴⁹; the norms'
backward Σ x̂ g dy ≤ D·2⁴⁴ = 2⁴⁷; all below 2⁶³. So the spec is left unchanged, and the circuit's exact domain is
widened to match.

### The fix: a wider exact domain for the gains, `dom` = 0 enforced

- `reglu_hybrid.HybridConfig.g_max` (an additive option; the default stays 2²⁰, so #413's, #416's and the earlier
  step 2c programs are unchanged: step 2b's loop still builds to `727876893cd4…`). Step 2c's loop sets **g_max = 2²⁴**
  (256 real, the domain #411's block uses). The norms' interval bound `amax` follows it. The lowering checks every
  interval at build (anything past 2⁶² raises), and the program builds: **4,752,086 gates** (+51k in the norms and their
  backward), 2.0 GB to build. Nothing about the model, format, judge, split, seeds or schedule changed. The spec is the
  same, so the reference runs of seeds 20 and 21 stand as they are.
- With g_max = 2²⁴, seed 20's whole 80k candidate trajectory stays inside every declared bound (largest gain
  1,284,208 = 19.6 real; `domain_scan_g24_s20.json`).
- `dom` > 0 is a hard failure: `selftrain3_eval run` stops with `DomainExit` at any checkpoint or confirmation where
  the circuit's `dom` is not 0. On the reference backend, which computes no `dom`, it stops when any value is outside
  the ports' bounds (`selftrain3.domain_exits`).
- `tests/test_selftrain3.py::test_gains_past_2_20_stay_exact` sets every gain to 20–200 real (both signs) and steps
  circuit and spec in lockstep: equal, `dom` = 0. With run 1's 2²⁰ domain the same state diverges on its first tick
  (`dom` 4, E, its scales and momenta differ), so this test would have caught run 1.

### Run 1 rerun, exact: the pre-registered result

The pre-registered runs again (seeds 20, 21, 22; 40 checkpoints, 80k ticks; same split, format, shape, schedule,
judge `c20058eb…`), with the gains' exact domain fixed: program `3eb6ac80…`, 4,752,041 gates, 106–110 min each, 3 in
parallel (`final_circuit_s2{0,1,2}.json`, `final_summary.json`). **These sealed numbers are not blind for the circuit
backend**: run 1's non-exact circuit scores and the reference runs' scores for seeds 20 and 21 were seen before the
fix. No pre-registered choice changed, and an exact rerun has to reproduce the reference runs bit for bit, so what was
seen could not steer it.

**Exactness, over every tick of every run.** `dom` = 0 in all three (the runner would have stopped otherwise). Every
round's state hash (the candidate instance at all 40 checkpoints, the replicates at every confirmation), every
decision and the ledger head equal the reference backend's: seed 20: 40 / 40 rounds, 62 state hashes; seed 21: 80;
seed 22: 88 (`compare_s2{0,1,2}.json`; the reference run of seed 22 was added for this). Behind them: 232–240k circuit
ticks per seed (80k for the candidate, 152–160k for the replicates). A lockstep run at this program compares every
state value after every tick, replicate tick and host write: 2810 / 2810 for each of model seeds 0 and 1
(`lockstep.json`).

| model seed | passing selection | adopted | vetoes | cur.t | dev | **sealed** (Wilson 95%) | plain training, same seed: sealed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | 11 / 40 | 8 | 3 | 73,999 | 1556 | **1560 / 2258** (67.2–71.0%) | 934 |
| 21 | 20 / 40 | 10 | 10 | 73,999 | 1156 | **1225 / 2258** (52.2–56.3%) | 914 |
| 22 | 24 / 40 | 9 | 15 | 77,999 | 1422 | **1418 / 2258** (60.8–64.8%) | 1523 |

| criterion (pre-registered) | result |
|---|---|
| every seed's sealed count > 929 | **yes**: 1560, 1225, 1418 |
| pooled Wilson 95% lower bound > 41.1% | **yes**: 4203 / 6774 = 62.0%, [60.9%, 63.2%] |
| exactness: `dom` = 0, per-round hashes equal to the reference over the whole run | **yes** (above) |
| (reported) t interval over the 3 seeds | [43.5%, 80.5%], above 41.1% |
| (reported) the judge's cost: plain training − loop, sealed | −626, −311, +105 (mean −277) |

Adoptions (checkpoint: dev): seed 20: 1, 3, 4, 5, 10, 12 (995), 28 (1296), 36 (1556); seed 21: 1, 5, 6, 11, 16, 19,
25 (773), 30 (874), 32 (964), 36 (1156); seed 22: 1, 2, 3, 5, 8, 13 (758), 24 (1050), 32 (1317), 38 (1422). Sealed
answer loss 0.91, 1.59, 1.38 nats per task. Train (first 2000 TRAIN tasks): 1361, 1075, 1246 / 2000.

**Does the judge cost anything?** Against plain training of the same seed on the same stream (the final candidate,
which is exactly that run), the loop's `cur` is better on seeds 20 and 21 (by 626 and 311 sealed) and 105 worse on
seed 22. Late in the schedule single checkpoints swing by hundreds of tasks (seed 20's candidate: 1556 at step 74k,
1845 dev at 76k, 973 at 80k). The ratchet keeps a confirmed good checkpoint and the plain run ends wherever it
ends. The price is the confirmation: on seed 22 the replicates vetoed 15 checkpoints, and `cur` trailed the
candidate's late rise. In run 2 the loop's mean cost was −43 (also better).

### Run 2: the in-domain schedule (pre-registered after run 1)

Written and committed after run 1 and its domain scans, before run 2 started, and before the fix above (run 2 runs
the 2²⁰ program and avoids the exit by its schedule). Run 1's non-exact sealed scores, and the reference runs' for
seeds 20 and 21, were seen at this point; the change below is chosen for the domain, not for them. Run 2 is secondary
to the exact rerun of run 1 below, and both are reported in full.

**Change.** Schedule steps = 40,000, warmup = 2000 (the trainer's cosine), R = 2000, **20 checkpoints** (40k ticks).
In run 1's scans the largest gain at step 40k was 865k, 770k and 841k (0.73–0.83 of the bound), and in step 2c's
tuning run this schedule ended at 1122 dev. Everything else is run 1's: split, format, shape, judge (`c20058eb…`,
unchanged), metric, baselines, criterion. The program differs only in the schedule's constants.

**Final runs**: fresh model seeds **23, 24, 25**, in the circuit; reference runs for 23 and 24.

**Criterion**: as run 1 (every seed's sealed > 929; pooled Wilson lower bound > 41.1%), **and** exactness as run 1:
`dom` = 0 in every circuit run and every per-round state hash equal to the reference's over the whole run. If a seed
leaves the domain, the run is reported as it is.


**Run 2's result: exact, and it learned.** Three fresh seeds, 20 checkpoints (40k ticks) each, in the circuit
(program `5e4f7acd…`, 4,700,942 gates: the 2²⁰ program with the 40k schedule), 50–51 min each, 3 in parallel
(`run2_circuit_s2{3,4,5}.json`, `run2_summary.json`):

| model seed | passing selection | adopted | vetoes | cur.t | dev | **sealed** (Wilson 95%) | plain training, same seed: sealed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 23 | 15 / 20 | 10 | 5 | 37,999 | 1225 | **1184 / 2258** (50.4–54.5%) | 1025 |
| 24 | 11 / 20 | 7 | 4 | 37,999 | 1133 | **1148 / 2258** (48.8–52.9%) | 1179 |
| 25 | 12 / 20 | 10 | 2 | 39,999 | 1041 | **1054 / 2258** (44.6–48.7%) | 1054 |

| criterion (pre-registered) | result |
|---|---|
| every seed's sealed count > 929 | **yes**: 1184, 1148, 1054 |
| pooled Wilson 95% lower bound > 41.1% | **yes**: 3386 / 6774 = 50.0%, [48.8%, 51.2%] |
| exactness: `dom` = 0; per-round hashes equal to the reference | **yes**: `dom` = 0 in all three; seeds 23 and 24: 20 / 20 rounds, 50 and 42 state hashes (checkpoints and replicates) equal, the same ledger heads (`run2_compare_s2{3,4}.json`) |
| (reported) t interval over the 3 seeds | [42.6%, 57.4%], above 41.1% |
| (reported) the judge's cost: plain training − loop, sealed | −159, +31, 0 (mean −43: the loop's `cur` is on average better than the run's end) |

Adoptions (checkpoint: dev): seed 23: 0, 2, 3, 5, 7, 9, 11 (892), 15 (1043), 16 (1166), 18 (1225); seed 24: 1, 3, 4, 7,
12 (783), 14 (899), 18 (1133); seed 25: 0, 1, 3, 4, 5, 7, 10, 14 (722), 16 (928), 19 (1041). Sealed answer loss 1.41,
1.73, 2.06 nats per task (uniform over the 4 output tokens: 12.7). Train (the first 2000 TRAIN tasks) 1075, 1003, 898 /
2000: as on held-out pairs, so the model computes rather than memorizes. 76–80k replicate ticks per seed beside the
40k of the candidate.

### What is and isn't shown

Shown:

- **a loop that learns the task and generalizes to held-out pairs, run exactly in the circuit**: with a persistent
  candidate judged at checkpoints, the one-layer D = 8 integer hybrid learns two-digit addition and subtraction with
  carries from fuzzed TRAIN tasks it labels itself, and the judge's current weights beat the strongest simple baseline
  (no-carry, 41.1%) on 2258 sealed pairs in every seed of both pre-registered designs (the exact rerun of run 1:
  69.1, 54.3, 62.8%, pooled 62.0% [60.9, 63.2]; run 2: 52.4, 50.8, 46.7%). All of it in the ReGLU circuit on the C
  executor, with `dom` = 0 and every per-round state hash equal to the spec's over the whole runs;
- the judge's design change: no restart per round; selection with a paired noise bar over the dev tasks; confirmation
  by fresh-stream replicates from `cur` with step 2b's 2-sem rule over trajectories; one host write, logged. The
  ratchet does better than plain training of the same seed on average (sealed, plain − loop: −626, −311, +105; run 2:
  −43 on average), because it keeps confirmed checkpoints through the large late swings of single ones;
- what makes the task learnable at this size: digit columns read at fixed relative offsets, a carry token that also
  carries the op, and result digits with their own tokens (`colr`: from ~600 to ~1200 / 2258 dev at D = 8, more than
  D = 16 bought for `col`);
- the circuit at 4.75 M gates (2.3× step 2b) on the unchanged C executor, about 20 ms a tick;
- a found and fixed exactness failure: the final norm's gain leaves #413's |g| ≤ 2²⁰ near step 51–63k of an 80k run,
  which the spec allows. The fix widens the circuit's exact domain to 2²⁴ (an additive option), and the runner now
  stops on `dom` > 0. The first divergent tick was located exactly.

Not shown:

- **blind circuit results for the rerun**: run 1's non-exact circuit scores and the reference runs' scores for seeds
  20 and 21 were seen before the exact rerun. The rerun changes no pre-registered choice and must reproduce the
  reference runs bit for bit (it did), so seeing them could not steer it. But its sealed numbers were not blind;
- **proofs**: no wire_stark run here. By step 2b's cost (4.2 M padded rows and 4.5 GB per tick at 2.0 M gates), a
  tick of this 4.75 M-gate program would need roughly 10 M rows and 10 GB, not tried. The adoption write is still
  outside any proof (ledger only);
- **learning the whole task**: about half of the held-out pairs are right. The answer digits' tables are the
  remaining errors (carries are 96–99% right), and seed spread is large (sweep: 843–1516 dev at the chosen shape);
- **generalization beyond 0..99**: held-out pairs of the same length only; longer numbers (more columns) are
  untested, though every column reads the same offsets;
- **calc_net itself**: the tool is a 10-gate add/sub with calc's semantics, checked against `calc.respond`; the
  carry scratchpad is derived by the serializer from the operands' and the tool's digits;
- **more than one layer, B > 1, F > 4** in the circuit: F = 8 learns a little more but trips the lowering's interval
  bound in the codes' backward.

### Reproduce

```sh
export PYTHONPATH=. TERN_NO_GPU=1 TERN_THREADS=2
uv run pytest -q -n 2 tests/test_selftrain3.py
uv run python scripts/research_selftrain3/sweep.py --kind colr --D 8 --F 4 --steps 40000 --seeds 4 --out sweep3a.json
A="--kind colr --D 8 --F 4 --R 2000 --steps 80000 --warmup 4000 --rounds 40"        # run 1 (rerun); run 2: 40000 2000 20
uv run python -m tfs.selftrain3_eval lockstep $A --R 500 --rounds 4 --model-seeds 0,1 --out lockstep.json
uv run python -m tfs.selftrain3_eval run --backend circuit $A --model-seed 20 --out final_circuit_s20.json   # 21, 22
uv run python -m tfs.selftrain3_eval run --backend ref $A --model-seed 20 --out final_ref_s20.json           # 21, 22
uv run python -m tfs.selftrain3_eval compare final_ref_s20.json final_circuit_s20.json
uv run python scripts/research_selftrain3/analyze.py final_circuit_s2{0,1,2}.json
uv run python scripts/research_selftrain3/locate.py --model-seed 20 --n0 50000 --ticks 2001 --g-max 1048576  # run 1's divergence
uv run python -m tern examples/selftrain3_fuzz.tern 100 colr 0 8   # the first 8 windows of stream 0, in tern
```
