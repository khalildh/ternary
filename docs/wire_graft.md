# Grafting exact wire modules into a ternary transformer

For the separate full next6-l8 Metal experiment, see [compiled attention inside
the actual forward](attention_graft.md). It demonstrates exact dedicated reads
and causal downstream attention changes, with disabled-path bit parity; its
untrained bridge does not solve the held-out answer task.

Experiment #2 for [wire](wire.md): a compiled wire module (an integer program as an exact net of trit-weight
ReGLU layers) lives inside a ternary transformer's forward pass and gives it an exact skill, and the project's
trit training learns to route through it.

| part | file |
|---|---|
| the grafted model (hand-set), the factored form for training | `examples/wire/graft.tern` |
| demo: the answers on every input | `examples/wire/graft_demo.tern` |
| tests (exactness of the grafted forward pass) | `examples/wire/test_graft.tern`, `tests/test_wire_graft.py` |
| training the read-in / read-out with the trit update, baselines | `examples/wire_graft_train.tern` |

```sh
uv run python -m tern examples/wire/graft_demo.tern                   # 256 / 256 exact
uv run python -m tern.test examples/wire/test_graft.tern
uv run python -m tern examples/wire_graft_train.tern readin 300        # mode steps [eta seed J]
```

## Which model

The small tern models, for grafting and training at toy scale in the interpreter:

- `examples/attn_model.tern` / `attn_lm.tern`, `examples/hybrid_model.tern`: float32 attention models whose
  every op is a gpu kernel (Metal; the interpreter simulates them), trained in float (AdamW). Floats and
  softmax-scaled residuals are the opposite of what an exact integer module needs.
- `examples/forward_int.tern` / `forward_int_tensor.tern`: the integer decode of the trained ternary model,
  inference only, and they need the exported 91M model.
- `examples/int_tensor.tern` + `int_tensor_trainer.tern`: the integer trainer (forward, backward, trit update).
  The right home in the end, but every BitLinear input goes through `inorm` (RMSNorm, then absmax int8 with a
  per-vector unit), so a value in the residual reaches a linear layer only in units that change per token, and
  its training tests run compiled (ARM64) only.

So the experiment uses the smallest transformer built from the same parts, with nothing else: an int64
residual stream, trit weight matrices (with a per-tensor scale only for the attention scores), the integer
softmax of [integer_spec.md](integer_spec.md) (`iexp`, Q30), GLU feed-forward blocks, a trit head, and for
training the project's latent-free trit update (`examples/trit_update.tern`, [integer_update.md](integer_update.md))
on `ptrit` weights. No norm: the residual is in exact integer units. One forward pass of the 256 toy sequences
takes milliseconds in the interpreter.

## The task

`[a, PLUS, b, EQ]` with a, b in 0..15; the next token after EQ is the number token a + b (31 answers, vocabulary 33).
A tiny trit model fails at it (below: ≤ 25% of the training pairs, held-out at chance), and the answer
needs a nonlinear map of two values at other positions into a one-hot over 31 tokens. The module: `s = a + b`, then
`[s == j]` for j in 0..30 (`w_onehot`: `R(j) - 2R(j+1) + R(j+2)`, `R(m) = relu(s - m + 1)`): 133 wires, 3 layers.
The same graft gives `max(a, b)` and `|a - b|` (in the tests).

## Design

Residual dims (D = 195 for N = 16, 8 code trits per token):

    ONE | VAL | CODE (8) | POS (4) | SA (9) | SB (9) | RES (31) | CST | WIRE      (CST + WIRE = 132 wires)

- **Embedding.** A number token's VAL is its value minus 8 (an exact integer feature, centered as a normalized
  model's features are; the module takes centered inputs and adds the 2 · 8 back); CODE is 8 pseudo-random trits
  per token, the rest of an embedding that the read-in has to ignore; ONE is 1 on every token. POS is the
  positional one-hot.

- **The wire vector is a slice of the residual stream.** Wire 0 (the constant 1 that gates every plain sum) is
  the ONE dim; the circuit's other constant cells are CST dims set by the embedding on every token; every input and
  operation wire owns one WIRE dim. A wire dim is 0 until its block writes it, so wire's `v[idx] = out` is exactly
  the residual add `X += Wd · out` with `Wd` the trit placement matrix. Each wire layer becomes one GLU block

      X += Wd · ((Wl X) ⊙ relu(Wg X))

  (Wl, Wg: the layer's trit rows remapped from wires to residual dims), the shape of the model's feed-forward
  block with ReLU in place of SiLU. A d-layer circuit is d blocks: in a real model, d consecutive layers' FFNs,
  each with a few extra hidden units, or one block with a deeper FFN.

- **Cross-position reads: attention as an index read.** At the EQ position the values are at positions 0 and 2.
  Head i has query `Wq = ONE` and key `Wk = POS[src_i]`, scores times a per-head scale of 64, and the integer
  softmax: `p = iexp((s - max s) · 2^16)`. A score gap of 64 is beyond iexp's underflow (−30.5), so
  every other position gets probability exactly 0 and the output `(p · V) / Σ p` is exactly the source
  position's value vector: hard attention as the zero-temperature limit, exact in integers (the test checks
  the probabilities are `[iexp(0), 0, 0, 0]` and the copied values bit for bit). This is the RASP / Tracr
  `select(key == src) / aggregate` pattern, with handwired's "index read" being the same thing on a list.

- **Read-in: a value row of the index-read head.** The module's input i is `r_i · x_src`, a trit row over the
  attended token's embedding (VAL and CODE; bias-free, like every BitLinear): one more value row of head i,
  whose output projection writes it to the input wire's dim. Hand-set, `r_i = e_VAL` (so u = (a − 8, b − 8)).
  Reading at the source position and moving the number with the head keeps the read-in per token (the same token, the same value)
  instead of making one projection disentangle two tokens' features at the query position.

- **Read-out: the down projection of the last block.** `RES += Rout · y` for the 31 output wires y, with Rout
  (31, 31) a trit matrix (hand-set: the identity), and the head `logits = H X` (hand-set: `H[k, RES_k] = 1`), so the
  correct token's logit is 1 and every other 0.

Everything after the embedding is trit weights (the attention's score scale is a per-tensor integer, like
BitLinear's scale). The module runs at every position, like any FFN; only the EQ position's output is read.

## Verified (hand-set)

`examples/wire/test_graft.tern` (8 tests, ~16 s in the interpreter): on all 256 inputs

- the argmax after EQ is a + b, and the logits are exactly the one-hot of a + b;
- every module wire, read back from the residual stream at EQ, equals the reference evaluator `w_ref` on
  (a − 8, b − 8);
- the attention probabilities at EQ are exactly one-hot on positions 0 / 2, the slots hold a − 8 and b − 8 and their code
  trits bit for bit;
- the factored form used for training (`G.factored`: read-in, module, read-out, head) gives the residual
  forward's logits exactly;
- `max(a, b)` and `|a - b|` grafted the same way are exact, and the addition graft stays exact for a, b in 0..24.

## Learning to use it (trit training)

`examples/wire_graft_train.tern`: the embedding and the attention's keys / queries frozen, the module frozen, the
rest from random sparse trits (2/9 nonzero), full-batch steps over 191 training pairs (75%, every sum
present), 65 held out; the integer trit update (`U.update`, gamma 100, eta 26000 unless noted), integer softmax
gradients (Q15). Accuracy is the argmax after EQ.

**Gradient through the frozen module.** Its outputs are step functions of its inputs (zero derivative almost
everywhere), so the read-in gets a box-smoothed discrete derivative through everything downstream (module,
read-out, head; frozen, run exactly as a black box on shifted inputs):

    g_i = Σ_{j=1..J} Φ(u + j e_i) − Φ(u − j e_i)
    Φ(u') = −[argmax(Hr · Rout · M(u')) is the answer]     (all-equal logits: no answer)

the module's answer as the read-out and head read it, without the head's direct path. J = 32 (the answer range), so a step costs
2 · 2J extra evaluations of the (tiny) module, read-out and head per example; `G_rin[i] = Σ_b g_i(b) · x_i(b)`
then goes to the trit update like any gradient. At the exact read-in g = 0, so the read-in stays put once
found. Read-out and head get the ordinary softmax cross-entropy gradient.

What did not work first, and why (each a property of trit weights moving in steps of 1 or of one-hot answers):

- **Cross-entropy through the module.** Its linearization `g_y · M(u')` says every wrong in-range answer
  costs the same, and the softmax normalizer's part points u *out* of the module's range (all outputs 0 is
  cheaper than a confident wrong answer): read-in accuracy stayed at 0-15%. The correctness indicator (or the
  target logit alone, which is the same with the hand-set read-out) points toward the answer whenever it is
  within J.
- **The whole model's correctness, with a learned read-out.** The trained head also has a direct path (Hq, from
  the slots): it answers some examples alone (then every u' that silences the module counts as right, up to 32
  times per example, pushing u out of the module's range), and it learns to combine with the module's output, so
  a wrong module answer plus the direct path can come out right. Through a learned read-out the read-in's
  gradient then had the wrong sign on half the examples and the read-in was not found in 150 steps. Φ now scores
  the module's answer through the read-out alone.
- **One read-in at the query position over both slots.** The module sees only u0 + u1, so both rows got the same
  gradient and flipped together (the weight on a jumps by 2): 0-15%. Reading at the source position, one row per
  head, each sees one token, removes the symmetry.
- **Bias dims and an uncentered value.** With ONE / POS visible to the read-in (collinear at a fixed position) and
  VAL in 0..15, a bias error has its largest gradient on the VAL weight, so it got "fixed" by flipping VAL; and
  code trits have nonzero means over the 16 number tokens, so they act as biases too. The read-in is now bias-free
  (VAL and CODE only) and VAL is centered; a float simulation of the update on the same features went from ~50%
  of seeds converging (uncentered) to 15 of 16 (centered).

Results (N = 16, 191 train / 65 held-out pairs, chance ≈ 3%):

| mode | trained (trits) | result |
|---|---|---|
| `handset` | none | 191 / 191 train, 65 / 65 held-out (exact) |
| `readin`: read-in only, hand-set read-out / head | 18 | **100% train and held-out** on 4 / 4 seeds, by step 50, 75, 50, 125; the learned read-in is exactly `e_VAL` for both heads (every code weight 0), then the gradient is 0 and nothing moves |
| `readout`: read-out + head, hand-set read-in | 3040 | 100% train by step 25, 97-98% held-out (63-64 / 65: the head's direct path guesses a few held-out pairs) |
| `staged`: `readout` 125 steps, then the read-in re-randomized and trained alone through the *learned* read-out / head | 3040, then 18 | read-in found in < 50 steps: 100% train, 97% held-out (= the read-out's) |
| `route`: read-in, read-out, head (no direct path) all from random | 2002 | 16-31% train, 11-22% held-out in steps 25-300: not solved |
| `module`: as `route` plus the head's direct path | 3058 | ≤ 26% train, ≤ 2% held-out in 200 steps (the direct path memorizes): not solved |
| `ffn`: no module, a trainable 32-unit ReGLU layer + read-out + head | 5119 | ≤ 25% train (max 47 / 191), ≤ 9% held-out (max 6 / 65) in 600 steps (eta 6000 or 26000) |
| `linear`: no module, head only | 1056 | ≤ 24% train, ≤ 9% held-out in 600 steps |

So with the module grafted, the trit update finds the routing into it (18 trits) and what its outputs mean (the
read-out), separately or one after the other, and the model is exact on held-out pairs, which the baselines
without the module do not approach (their held-out accuracy is chance: they can only memorize). Learning both
at once from scratch (`route`, `module`) does not work yet: the read-in's signal comes through the read-out
(Φ is "the read-out says the answer"), so with a random read-out it is noise, and the read-out's own gradient is
noise while the module's inputs are garbage.

Caveats: one split, one embedding seed, full-batch steps; the baselines are untuned tiny trit models trained with
the same update (a larger model could fit the 191 training pairs, but nothing in them teaches the held-out
sums except addition itself). Timings (interpreter, x86 container): a module step takes ~0.3 s with J = 8 and ~2 s with
J = 32 (the surrogate's 4 · 32 shifted module runs dominate); 5-10× more while other jobs shared the machine.

## What remains for the real model

- **A number feature to read.** Here VAL is an exact integer in the embedding. In the trained LM, number tokens
  have no such dim; either add one (extra embedding columns for number tokens, frozen, a graft into the embedding
  too), or put a small wire table lookup (`w_index` on a token-id feature, or a `take` over the vocabulary) in front
  of the module. BPE splits multi-digit numbers into several tokens, so the read-in becomes a digit-sequence
  parser: several index reads plus `Σ 10^k d_k` (`w_lin`, exact).
- **Norms.** The real blocks read `inorm(x)`: RMSNorm + absmax int8 with a per-vector unit, so a residual dim is
  not in fixed units at a block's input. The module's blocks must read the raw residual (a side path that skips the
  norm, as here), or the read-in must multiply by the unit; its outputs should be written at a scale the
  residual's norm tolerates (the wire dims can be kept out of the norms' statistics, or written small).
- **Routing (the attention).** Here the keys / queries of the index reads are frozen and hand-set by position. In
  a real model the query has to find "the operands of this question": content-based keys (a NUM feature) and
  learned queries, trained with the same trit update; the softmax then has to become sharp (score gap > 31) for
  the read to be exact, which a per-head score scale gives.
- **Where to put it.** Every wire layer is a GLU block over the residual: either d consecutive layers' FFNs
  each get a few extra hidden units (a 3-layer module in layers L..L+2), or one layer gets a deeper side network.
  The module's dims cost residual width (here 98 + 33 constant dims; a sparse / gathered layout or computing
  the constants from ONE would shrink it).
- **Training at scale.** The read-in surrogate costs 2·J module evaluations per input per step (cheap: the module
  is tiny next to the model), and it needs a meaningful read-out first (with read-out and head random, the
  surrogate gradient is noise: `route` / `module` above; `staged` works). A schedule that trains the read-out on a hand-set or
  previously found read-in, or a module output the head already understands (e.g. writing into the answer tokens'
  unembedding directions), is the next step. Tokens other than EQ also run the module (harmless here; a gate on
  an "is a question" feature, `w_select`, would make it inert elsewhere).
