# Grafting exact wire modules into a ternary transformer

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
A tiny trit model fails at it (below: ≤ 19% of the training pairs, ≤ 3% of held-out pairs), and the answer
needs a nonlinear map of two values at other positions into a one-hot over 31 tokens. The module: `s = a + b`, then
`[s == j]` for j in 0..30 (`w_onehot`: `R(j) - 2R(j+1) + R(j+2)`, `R(m) = relu(s - m + 1)`): 132 wires, 3 layers.
The same graft gives `max(a, b)` and `|a - b|` (in the tests).

## Design

Residual dims (D = 194 for N = 16, 8 code trits per token):

    ONE | VAL | CODE (8) | POS (4) | SA (9) | SB (9) | RES (31) | CST (33) | WIRE (98)

- **Embedding.** A number token's VAL is its value (an exact integer feature, as a number token's embedding could
  carry one); CODE is 8 pseudo-random trits per token, the rest of an embedding that the read-in has to ignore;
  ONE is 1 on every token. POS is the positional one-hot.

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
  whose output projection writes it to the input wire's dim. Hand-set, `r_i = e_VAL`. Reading at the source
  position and moving the number with the head keeps the read-in per token (the same token, the same value)
  instead of making one projection disentangle two tokens' features at the query position.

- **Read-out: the down projection of the last block.** `RES += Rout · y` for the 31 output wires y, with Rout
  (31, 31) a trit matrix (hand-set: the identity), and the head `logits = H X` (hand-set: `H[k, RES_k] = 1`), so the
  correct token's logit is 1 and every other 0.

Everything after the embedding is trit weights (the attention's score scale is a per-tensor integer, like
BitLinear's scale). The module runs at every position, like any FFN; only the EQ position's output is read.

## Verified (hand-set)

`examples/wire/test_graft.tern` (8 tests, ~16 s in the interpreter): on all 256 inputs

- the argmax after EQ is a + b, and the logits are exactly the one-hot of a + b;
- every module wire, read back from the residual stream at EQ, equals the reference evaluator `w_ref` on (a, b);
- the attention probabilities at EQ are exactly one-hot on positions 0 / 2, the slots hold a and b and their code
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
everywhere), so the read-in gets a box-smoothed discrete derivative of the module, run as a black box on
shifted inputs: `g_i = Σ_{j=1..J} Φ(u + j e_i) − Φ(u − j e_i)`, J = 32 (the answer range), with
`Φ(u') = −(target logit given y = M(u'))`, linear in y through the read-out and head. It uses the target logit,
not the cross-entropy: with a one-hot answer every wrong in-range output is equally bad, and the softmax
normalizer's part of the gradient points u *out* of the module's range (all outputs 0 costs less than a
confident wrong answer), which is what the first version did (read-in accuracy stuck at 0-15%). With the
target term the derivative is "move s toward the answer when it is within J", and at the exact read-in it is 0.

Two more things the first versions got wrong, both from trit weights moving in steps of 1:

- The read-in at the EQ position (one projection over both slots) failed: the module sees only u0 + u1, so both
  rows get the same gradient and flip together (the weight on a jumps by 2), and an uncentered feature (VAL, 0..15)
  takes the largest gradient whenever the bias is off, so bias errors get "fixed" by flipping VAL. Reading at the
  source position (one row per head, each sees one token) and bias-free (no ONE / POS dims) removed both; a
  float simulation of the update converged on 15 of 16 seeds in 7-450 steps that way.

Results (N = 16, 191 train / 65 held-out pairs, chance ≈ 3%):

RESULTS_TABLE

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
  surrogate gradient is noise: see `module` above). A schedule that trains the read-out on a hand-set or
  previously found read-in, or a module output the head already understands (e.g. writing into the answer tokens'
  unembedding directions), is the next step. Tokens other than EQ also run the module (harmless here; a gate on
  an "is a question" feature, `w_select`, would make it inert elsewhere).
