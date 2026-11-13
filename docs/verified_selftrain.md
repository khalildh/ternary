# Verified self-training in the clocked circuit: design

Status: proposal. The pieces listed as built are built; the loop is not.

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

## Missing, in build order

1. **Tiny loop, no filesystem.** Calc tool + counter fuzzer + example buffer + the PR #411 training step, a candidate
   weight copy, and an outside judge. Bit-exact against a reference loop; a few ticks proved end to end (fuzz → tool →
   buffer → update) with no host writes in between, so the chain does not break.
2. **The hybrid's trainer in gates** (`tern/intref_hybrid.py`: int16 masters with momentum, triadic FFN), so the model
   that is trained is the agent's model family, not only `intref_trainstep`'s.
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
