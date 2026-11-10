---
title: Ternary ReGLU
emoji: 🧮
colorFrom: indigo
colorTo: gray
sdk: static
pinned: false
short_description: A trained toy model + compiled actors + compiled addition as one ReGLU program
---

# Ternary ReGLU

This Space runs one whole model step in your browser. The step is a trained tiny integer transformer, its compiled
actor controller and a compiled addition skill. All three are lowered into **one program of 5.9 million scalar ReGLU
gates**. Each gate computes `(Σ ±xᵢ) · max(0, Σ ±xⱼ)`, and every coefficient is +1 or −1. The program is executed
exactly, with checked int64 arithmetic, by a C executor compiled to WebAssembly. Nothing runs on a server.

- **The model** is a d128, 4-layer integer hybrid transformer with an 85-token structured vocabulary: control words,
  the numbers 0..30, and 31 codebook labels. It was trained on small arithmetic tasks that are delegated between
  *actors*.
- **The actors** are compiled. They are not learned. Each actor owns a region of one serial token stream, and the
  attention mask keeps each actor inside its own region. A parent writes `ASK question GO`. The controller copies the
  question into a new child region, and the child answers with `PUBLISH answer RET`. The controller copies that answer
  back to the parent after `RESULT`. The model learned *which* child questions to ask, how to combine their answers,
  and when to stop.
- **The addition skill** is a compiled circuit. It is exact for sums up to 30, and it fires inside the network. In
  *inline* delivery, the sum is added to the residual stream between transformer blocks 2 and 3 of the token being
  computed. In *token* delivery, the sum is forced as the next token.
- **The executor** runs six microticks per token: begin, the four blocks, finish. The network keeps its state
  between microticks: the token stream, the K/V cache and the actor registers. The incremental executor recomputes
  only the gates that have an input that changed since the previous microtick, which is about 28 % of them per
  microtick. It gives bit for bit the results of evaluating every gate.

## How to use it

**Task builder (the default).** Pick one of the task shapes the model was trained on:

| shape | what the actors do |
|---|---|
| direct leaf | the root computes `a + b` itself (the skill fires) |
| one child | the root asks a child for `a + b` |
| child → grandchild | the root asks a child, which asks a grandchild |
| two siblings | two children, `a + b` and `c + d`; the root publishes both |
| dependent call | child 1 computes `a + b` as a number; its returned number goes into child 2's question `… + c` |
| depth-limit refusal | three levels of delegation; past depth 2 the controller answers `ERROR`, and the root publishes `UNKNOWN` |

Then choose the operands, the codebook the answer is written in (A or B are permuted label sets; number writes the
plain number), and the skill delivery mode. Each delivery mode is a separate 39 MB archive, downloaded on first use.
Press **Run**. The page builds the root question exactly as the training data did. It shows the answer, whether it
equals the expected one, and the actor trace:
- each actor's region;
- the copied questions and results;
- where the compiled addition fired and its value;
- `PUBLISH … RET`.

It also shows the runtime and the gates recomputed per microtick. **Held-out example** picks one of the evaluation's
held-out tasks. The flags next to a task say whether its operand pair was seen in training, held out, or outside the
trained range.

**Advanced panel.** It shows the root question as token names. You can edit them and run the edited stream: its
tokens are forced, and everything after them is the network's own. You can also add Δ to actor 1's skill result,
which is a counterfactual wired into the circuit. Streams outside the training distribution may fail.

## Honest limits

- **Tiny and narrow.** The model was trained on operands 0..15 (sums up to 30) and on these six task shapes. It has
  no English. On larger operands, such as `28 + 2` in a nested call, it scored **0 of 60**. The compiled addition is
  exact, but the trained model does not ask for it correctly there.
- **One skill.** The only skill is addition, for sums up to 30.
- **Serial and bounded.** One actor runs at a time, there are at most two levels of children, and the stream has at
  most 160 tokens.
- **Slow by design.** Every token is 6 passes over the gate program, 5.9 M gates for a 128-wide model. Expect
  several seconds per conversation on a laptop. It is single-threaded, because a static Space can't enable the
  cross-origin isolation that WebAssembly threads need.
- **Memory.** One archive occupies ~137 MB of packed arrays plus ~136 MB of executor state in the WebAssembly
  memory, about 300 MB. Phones may refuse it.

## Exactness

The archives in `weights/` are the repository's `examples/weights/recurrent_reglu/{inline,token}.npz`, unchanged. The
page checks their SHA-256 against `weights/manifest.json` before it decodes them. The WebAssembly executor is
`tfs/packed_reglu_fast.c`, compiled with emscripten. The page's JavaScript shell (`toy.js`) is a port of the
repository's `Run` shell. Both were checked against the native CPU executors (`packed_reglu_cpu.c` and
`packed_reglu_fast.c`) conversation by conversation, on the evaluator's held-out cases in both delivery modes. Every
token record, skill event, counter and final state tensor was equal (`space/reglu/check_exact.py`).

Source: [github.com/khalildh/ternary](https://github.com/khalildh/ternary). See `space/reglu/`, and
`docs/tfs_packed_reglu_toy.md` and `docs/tfs_packed_reglu_fast.md` for the format and the executors.
