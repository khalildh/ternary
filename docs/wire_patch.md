# A proved patch inside the integer ternary model

A feasibility test of "a software patch for a neural network, with a proof that it changes nothing else". It
runs on tern/intref.py's integer transformer: the format and bit-exact arithmetic of the exported model that
`chat/` serves, here with random weights because the trained weights are not in this checkout. A 3-digit adder
written in tern is compiled to trit weights and grafted in. Then:

1. **The patch is right.** `ddd+ddd=` is followed by the 4 digits of the sum (`987+654=1641`), checked on all
   1,000,000 problems at every one of the 4 answer steps.
2. **The patch is silent everywhere else.** At every position whose context is not a problem, the patched
   model's logits are the base model's, bit for bit. This is proved for the circuit, and checked in the model on
   random text full of near misses (`1234+567=`, `12+345=`, digits and `+ =` in every order).
3. **Everything is in the model's own formats.** Trit matrices, ReGLU layers, an int8-style embedding table, and
   attention through the model's own integer softmax (`intref.iattend`). No floats and no external program.

| part | file |
|---|---|
| the patch circuit (tern + wire builders), its theorems, export | `examples/wire/patch_adder.tern` |
| the patched model and the checks | `wire_patch/patch.py` |
| tests | `tests/test_wire_patch.py` |

```sh
uv run python -m tern examples/wire/patch_adder.tern build/wire_patch/net    # theorems, stats, export
uv run python -m wire_patch.patch                                            # all checks (about 8 min)
```

## The patch

**Format.** `a+b=` with a and b written as exactly 3 digits (zero padded), followed by the 4 digits of the sum,
one token at a time: `007+045=0052`. A digit directly before a (a 4-digit first operand) makes it not a problem.

**Three parts, all integer:**

- **Patch embedding.** 6 features per token: is a digit, its value times 1, 10 and 100, is `+`, is `=`. This is an
  extra embedding table (vocab x 6). The scaled copies let every weight of the net be a trit with no ladders.
- **Patch attention.** One head per slot of a 12-token window. Head h reads the token at position pos - (11 - h).
  Keys are a one-hot of the position, scaled by 2^16. Queries are the one-hot of pos - (11 - h), a trit shift of
  the position features. The score gap (about 4 · 10^6 in Q16) makes `iexp` underflow to exactly 0 for every
  other key, so each head's probability is exactly 2^15 on one token and the read is exact: the output is 32 x
  the feature, which is checked at every position. A constant dimension answers slots before the start of the
  context with BOS (position 0), whose features are 0.
- **Patch net.** 5 layers, 1576 wires, 4335 nonzero trit weights, compiled by `w_compile`. For each answer step j
  (0..3 digits already emitted):
  - a gate: all n conditions hold, `relu(s - n + 1)`, one ReGLU;
  - the sum a + b: one linear layer;
  - digit j of the sum straight from threshold bits, `k·relu(s - t + 1) - k·relu(s - t)`, with the constant k on
    a constant cell. For example, the tens digit is `Σ_t [s ≥ 10t] − 10 Σ_t [s ≥ 100t]`. The first version
    computed remainders in sequence and was 49 layers deep; this one is 5, which fits in a 6-layer model's FFNs;
  - the output bit (j, v) = gate AND [digit = v], folded into one ReGLU.

  A trit readout (vocab x 40, scale B = 2^28) adds B to the logit of digit token v for each fired bit (j, v).

The model's own weights are not changed, and its activations never read the patch dims. So the patched logits are
`sat(base + B · readout · bits)`, and wherever the bits are 0 they equal `base`.

## Why it is silent: the proof

`patch_adder.tern` carries these theorems, proved when the file loads (tern/std/prove.tern):

| theorem | statement |
|---|---|
| `gate(s, n)` | for 0 ≤ s ≤ n: `relu(s − n + 1)` is 1 when s = n, else 0 |
| `eq_bit(d, v)` | `relu(d−v+1) − relu(d−v) + relu(v−d+1) − relu(v−d) − 1` is [d = v] (bounded inputs) |
| `and2(g, e)` | for g, e ∈ {0, 1}: `relu(g + e − 1) = g · e` |

Each condition bit is 0 or 1: the patch embedding's is-digit, is-`+` and is-`=` features, checked over the whole
table, or 1 − is-digit. So s, the sum of a step's n condition bits, is between 0 and n. If a condition fails,
s < n and the gate is 0 (`gate`). The step's output bits are relu(g + e − 1) with e an eq bit (`eq_bit`), so they
are g · e = 0 (`and2`). A context that is not a problem fails some condition of every step, so all 40 bits are 0,
the readout adds 0, and the logits are the base model's. The patch attention's exactness is the remaining link.
It holds by the score gap and is asserted at every position the checks run.

Correctness on problems is proved by exhaustion: the net is run on all 4,000,000 (a, b, answer step) inputs and
must give exactly the one-hot of the right digit.

## Results

`uv run python -m wire_patch.patch --seqs 40 --length 128` (6-layer model, dim 64, vocab 512, random init, seed 0):

```text
net: 5 layers, 1576 wires, 4335 nonzero trits
exhaustive: all 4000000 (a, b, answer step) cases right (420 s)
model: 6 layers, dim 64, vocab 512; 40 random texts x 128 tokens: 4615 positions bit-identical to the base model,
  505 problem positions answered right (max |base logit| 52473 vs B = 268435456; 47 s)
  1 2 3 + 4 5 6 =  ->  0 5 7 9 #163 #473
  9 8 7 + 6 5 4 =  ->  1 6 4 1 #163 #163
  9 9 9 + 9 9 9 =  ->  1 9 9 8 #267 #267
  0 0 0 + 0 0 0 =  ->  0 0 0 0 7 #301
```

The random texts are 35% digits, `+` and `=` (near misses everywhere), with real problems inserted. At all 4615
other positions the patch's 40 bits were 0 and the logits equal to the base model's. At all 505 positions inside a
problem the argmax was the right digit, and every patch attention read was exact. In generation, the 4 answer
digits come from the patch, and after them the base model continues on its own (`#163 ...`, the random model's
tokens), with the patch silent again. The answer margin is 2^28 against a largest base logit of 52473: about 5000x.

## What this does and does not show

- **Shown:** the mechanics work in the real integer arithmetic. The operands are read through the model's own
  attention code exactly, the patch is a 5-layer trit net, the answer wins the argmax, and non-interference is
  bit-exact and proved for the circuit.
- **Random weights.** The base model is random, so its own continuations are noise. The test is about the patch,
  and the base model's logits would play the same role if they came from the trained model. The margin is the
  one thing that depends on the weights: B = 2^28 against the base model's largest logit (Q16), measured above.
  A trained model's logits of tens of nats are about 10^6 to 10^7 in Q16, still far below 2^28 (not measured
  here).
- **The sidecar is block-structured.** The patch reads its own dims and writes only to the logits. That is what
  makes non-interference provable, and why it is easy. A patch that writes into the shared residual stream (so
  the model talks about the answer: "the sum is 1641") would need the norms to leave the patch dims out of
  their statistics, and proofs that the model's later layers are unaffected outside the trigger.
- **The tokenizer.** Here every digit is one token. The trained model's BPE has multi-digit number tokens; the
  patch embedding would then give each number token its value and digit count, and the window reads stay the same.
- **Not done here:** the patch inside the trained 91M model and served in the chat UI. That needs the model
  export (`data/`, on the Mac) and builds there.
