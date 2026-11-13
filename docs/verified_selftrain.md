# Verified self-training in the clocked circuit: design

Status: step 1 (the tiny loop, no filesystem) is built and measured: [Step 1: built](#step-1-built). Steps 2–4 are
proposals.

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
| **step 1: the tiny loop in one circuit, proved over 3 chained ticks** | `tfs/selftrain*.py`, below |

## Missing, in build order

1. **Tiny loop, no filesystem** (built: [below](#step-1-built)). Calc tool + counter fuzzer + example buffer + the PR #411 training step, a candidate
   weight copy, and an outside judge. Bit-exact against a reference loop; a few ticks proved end to end (fuzz → tool →
   buffer → update) with no host writes in between, so the chain does not break.
2. **The hybrid's trainer in gates** (built: PR #413, [reglu_learn.md](reglu_learn.md) "The integer hybrid's training
   step"; one step bit-exact and proved, not yet in the loop). Next: swap it into the step-1 loop.
2b. **Judge and loop gaps from step 1:** the adoption write is outside the proof (ledger only); no sealed test set or
   fresh-seed confirmation; the tiny model learned calibration, not arithmetic (larger shape, more tasks, a held-out
   split of the fuzzer's support).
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
